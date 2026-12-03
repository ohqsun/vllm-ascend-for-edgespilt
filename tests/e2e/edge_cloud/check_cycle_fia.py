# SPDX-License-Identifier: Apache-2.0
"""On-device check that a captured paged decode can change its visible KV lengths."""
import json

import torch
import torch_npu


@torch.inference_mode()
def main():
    torch.manual_seed(123)
    n, block, width, heads, kv_heads = 3, 128, 128, 4, 2
    extent = 2 * block
    query = torch.randn(n, heads, 1, width, dtype=torch.float16).npu()
    key, value = [torch.randn(6, block, kv_heads * width, dtype=torch.float16).npu() for _ in range(2)]
    tables = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32).npu()
    lengths = torch.full((n,), extent, dtype=torch.int32).npu()
    index = torch.arange(extent, dtype=torch.int32, device="npu")

    def attention(lens, mask=None):
        return torch_npu.npu_fused_infer_attention_score(
            query, key, value, num_heads=heads, num_key_value_heads=kv_heads,
            input_layout="BNSD", block_table=tables, block_size=block,
            actual_seq_lengths_kv=lens, atten_mask=mask, scale=width ** -0.5)[0]

    def masked():
        mask = (index[None, :] >= lengths[:, None]).view(n, 1, 1, extent)
        return attention([extent] * n, mask)

    masked()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = masked()
    for sizes in ([1, 7, 127], [2, 8, 128], [3, 9, 129], [251, 33, 1]):
        lengths.copy_(torch.tensor(sizes, dtype=torch.int32))
        graph.replay()
        actual = output.float().cpu()
        expected = attention(sizes).float().cpu()
        # Use independent dense attention too. Two FIA layouts could otherwise
        # agree while both interpret a paged KV tensor in the wrong order.
        dense = []
        for i, size in enumerate(sizes):
            def gather(tensor):
                return tensor[2*i:2*i+2].reshape(-1,kv_heads,width)[:size].float().cpu().repeat_interleave(
                    heads//kv_heads, dim=1).transpose(0,1)
            q = query[i].float().cpu()
            k, v = gather(key), gather(value)
            dense.append(((q @ k.transpose(-2,-1))*width**-0.5).softmax(-1) @ v)
        torch.testing.assert_close(actual, torch.stack(dense), atol=0.003, rtol=0.005)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.003)
        print(json.dumps(dict(lengths=sizes, max_abs=(actual-expected).abs().max().item())), flush=True)


if __name__ == "__main__":
    main()
