# SPDX-License-Identifier: Apache-2.0
"""Run the edge decode slots against the eager worker, including partial bins."""
import pytest
import torch

from vllm_ascend.edge_cloud.protocol import Layout, Work

from .test_npu_path import role


@pytest.mark.parametrize("preissue", [False, True])
def test_edge_decode_reuse_and_short_final_batch(edge_cloud_target, edge_cloud_dtype, preissue):
    checkpoint, cards = edge_cloud_target
    cfg = Layout((2, 4, 6, 8), (512, 1024, 1536, 2048), (16, 32, 48, 64),
                 max_model_len=2048, blocks=33, edge_prefix_graph=True, edge_tail_graph=True,
                 edge_linked_decode=True, edge_submit_successor=preissue)
    entry = cfg.b
    tables = [tuple(range(1 + 2 * i, 3 + 2 * i)) for i in range(16)]
    offsets = [126] * 16
    dtype = getattr(torch, edge_cloud_dtype)

    def item(i, step, pos, count):
        unit = Work(str(i), step, entry, pos, count, "decode" if step else "prefill", bool(step))
        tokens = tuple(100 + (p + 7 * i) % 137 for p in range(pos, pos + count))
        return unit, tokens, {s: tables[i] for s in range(-1, entry)}

    def tail(rows, pairs):
        return [(row[0], pair, tables[int(row[0].request)], 0.0, None)
                for row, pair in zip(rows, pairs, strict=True)]

    def relative(pair, ref):
        errors = []
        for frame, expected in zip(pair, ref, strict=True):
            x = torch.frombuffer(bytearray(frame), dtype=dtype).float()
            y = torch.frombuffer(bytearray(expected), dtype=dtype).float()
            errors.append(float((x - y).norm() / y.norm().clamp_min(1e-6)))
        return max(errors)

    with role(cfg, (entry,), cards[:1], checkpoint, edge_cloud_dtype) as rpc:
        initial = [item(i, 0, 0, offsets[i]) for i in range(16)]
        pairs = rpc("edge_prefix_batch", initial)[0]
        assert rpc("edge_tail_batch", tail(initial, pairs))[0] == [None] * 16
        for step, n in enumerate((16, 15, 8, 7, 4, 3, 1, 16, 1), 1):
            size = next(k for k in cfg.edge_graph_sizes if k >= n)
            rows = [item(i, step, offsets[i], 1) for i in range(n)]
            eager = rpc("edge_prefix_batch", rows)[0]
            graph, prefix_info = rpc("edge_replay", entry, size, rows)[0]
            assert len(graph) == n
            errors = [relative(x, y) for x, y in zip(graph, eager, strict=True)]
            # Reuse identical boundary tensors for the final layer test,
            # independent of BF16 drift earlier in the prefix.
            args = tail(rows, eager)
            expected = rpc("edge_tail_batch", args)[0]
            sampled, tail_info = rpc("edge_replay", None, size, args)[0]
            for info in (prefix_info, tail_info):
                assert info["mode"] == "acl/edge" and info["graph_rows"] == size
                assert info["device_end_ns"] > info["device_start_ns"]
            print("EDGE_GRAPH", step, n, size, max(errors), sampled == expected)
            assert all(error < 0.08 for error in errors)
            assert sampled == expected
            if n == 1:
                unit, _, mapping = rows[0]
                successor = Work(unit.request, unit.step + 1, entry, unit.end, 1, "decode", True)
                pages = {**mapping, cfg.b + 1: tables[0]}
                linked, activations, _, left, right = rpc(
                    "edge_linked_step", unit, successor, eager[0], pages)[0]
                ref, _ = rpc("edge_replay", entry, 1, [(successor, (sampled[0],), pages)])[0]
                assert linked == sampled[0] and activations == ref[0]
                assert left["device_end_ns"] <= right["device_start_ns"]
                if preissue:
                    assert left["linked_host_handoff_ns"] <= right["linked_submit_ns"] <= left["host_result_ns"]
                print("LINKED_EDGE", unit.start, linked, "exact", preissue)
            for i in range(n):
                offsets[i] += 1
