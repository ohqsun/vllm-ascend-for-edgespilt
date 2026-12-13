# SPDX-License-Identifier: Apache-2.0
"""Compare model-boundary tensors from a reused ACL graph to variable-size eager decode."""
import argparse
import json
import os

import torch
from vllm.config import set_current_vllm_config
from vllm_ascend.edge_cloud.protocol import Action, Layout, Work


@torch.inference_mode()
def probe(w, positions=(126, 128, 139)):
    rows = []
    with torch.npu.stream(w.compute), set_current_vllm_config(w.vllm_config):
        gen = torch.Generator().manual_seed(17)
        for first in (3, 0, 2, 1):
            cap = w.cycles[first]
            pages = (max(positions) + 3) // w.layout.block_size + 1
            assert 4 * pages < w.layout.blocks
            for step, pos in enumerate(positions):
                commands, units, pairs = [], [], {}
                for s in range(first, 4):
                    inherited = len(units)
                    name = str(s)
                    u = Work(name, step, s, pos+s, 1, "decode", True)
                    units.append(u)
                    pairs[name] = tuple((torch.randn(1, w.width, generator=gen)*0.03).to(
                        w.device, dtype=w.dtype) for _ in range(2))
                    tables = tuple(tuple(range(pages*v.entry+1, pages*(v.entry+1)+1)) for v in units)
                    commands.append((Action(step, s, tuple(units), inherited), tables))
                def stage():
                    for name, pair in pairs.items():
                        ready = torch.npu.Event()
                        ready.record()
                        w.inputs[name] = (pair, ready)
                    return cap.stage(w, commands)
                layers = w.vllm_config.compilation_config.static_forward_context
                caches = [layers[name].kv_cache for attn in w.attn.values() for name in attn.names]

                def reset_kv():
                    # Same history before every path, with nonzero, page-distinct values.
                    for cache in caches:
                        for page in range(4 * pages + 1):
                            cache[:, page].fill_((page % 9 - 4) / 128)
                    torch.npu.synchronize(w.device)

                def snapshot(pair):
                    return [t[:len(units)].float().cpu() for t in pair]

                def variable():
                    prefix = None
                    for a, tables in commands:
                        pieces = ([prefix] if prefix else []) + [pairs[u.request] for u in a.members[a.inherited:]]
                        h, r = (torch.cat(ts) for ts in zip(*pieces, strict=True))
                        attn = w.attn[a.stage]
                        batch = attn.prepare(w._rows(a.members, tables))
                        prefix = attn.forward(w.model, batch, h, r)
                    return snapshot(prefix)

                def padded_eager():
                    refs = stage()
                    for bank, (a, _) in zip(cap.banks, commands, strict=True):
                        mask = (cap.kv_index[None, :] > bank.batch.positions[:, None]).view(
                            -1, 1, 1, w.layout.max_model_len)
                        next(iter(bank.batch.metadata.values())).cycle_kv_mask = mask
                        h, r = w.attn[a.stage].forward(w.model, bank.batch, *bank.inputs.unbind())
                        if a.stage < 3:
                            next_bank = cap.banks[a.stage-first+1]
                            for dest, src in zip(next_bank.inputs.unbind(), (h, r), strict=True):
                                dest[:a.rows].copy_(src[:a.rows])
                    return snapshot((h, r))

                def replay():
                    refs = stage()
                    cap.graph.replay()
                    return snapshot(cap.output)

                def relative(a, b):
                    return max(float((x-y).norm()/y.norm().clamp_min(1e-6)) for x,y in zip(a,b,strict=True))

                outputs = []
                for run in (variable, padded_eager, padded_eager, replay, replay):
                    reset_kv()
                    outputs.append(run())
                ref, padded, padded2, actual, actual2 = outputs
                rows.append(dict(first=first, pos=pos, graph=relative(actual, ref),
                                 padded_eager=relative(padded, ref), replay_vs_padded=relative(actual,padded),
                                 eager_repeat=relative(padded2,padded), graph_repeat=relative(actual2,actual)))
    return rows


if __name__ == "__main__":
    from vllm_ascend.edge_cloud.executor import SegmentExecutor
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--production-shapes", action="store_true")
    args = p.parse_args()
    cfg = Layout((2,4,6,8), (8,16,32,64), (2,3,4,5), max_model_len=256, blocks=16,
                 frozen_cycle_graph=True)
    positions = (126, 128, 139)
    if args.production_shapes:
        cfg = Layout((2, 4, 6, 8), (512, 1024, 1536, 2048), (16, 32, 48, 64),
                     decode_tokens=(16, 32, 48, 64), max_model_len=2048, blocks=65,
                     frozen_cycle_graph=True)
        positions = (1022, 1024, 2043)
    # Control reduction order when comparing intermediate FP16 tensors across TP ranks.
    os.environ['HCCL_DETERMINISTIC'] = 'strict'
    os.environ['LCCL_DETERMINISTIC'] = '1'
    engine = SegmentExecutor(args.model, cfg, None, args.tp, dtype=args.dtype)
    try:
        result = engine.engine.collective_rpc(probe, args=(positions,))
        print("CYCLE_NUMERICS", json.dumps(result), flush=True)
        for rank in result:
            assert len(rank) == 12
            for record in rank:
                assert record["eager_repeat"] == record["graph_repeat"] == 0
                assert record["replay_vs_padded"] == 0
                assert record["graph"] == record["padded_eager"] < 0.08
    finally:
        engine.close()
