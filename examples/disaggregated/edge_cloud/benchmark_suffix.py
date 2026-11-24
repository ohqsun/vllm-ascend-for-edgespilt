# SPDX-License-Identifier: Apache-2.0
"""Measure event envelopes for B on its real TP group, including activation packing."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from vllm_ascend.edge_cloud.protocol import Action, Layout, Work


def cases(layout):
    stage = layout.b
    for size in (1, 4, 8, 12, 16):
        for prefill in ((0,) if size < 8 else (0, 16, 24)):
            if size > layout.sequences[stage] or size + max(0, prefill - 1) > layout.tokens[stage]:
                continue
            members = []
            tables = []
            first_page = 1
            for index in range(size):
                count = prefill if prefill and index == size - 1 else 1
                phase = "prefill" if count > 1 else "decode"
                end = 96 + count if phase == "prefill" else 129 + round(126 * index / max(1, size - 1))
                unit = Work(f"row-{index}", 0, stage, end - count, count, phase, True)
                pages = (end + layout.block_size - 1) // layout.block_size
                tables.append(tuple(range(first_page, first_page + pages)))
                first_page += pages
                members.append(unit)
            if first_page > layout.blocks:
                raise ValueError("suffix benchmark does not fit the configured KV pool")
            for inherited in sorted({0, 3 * size // 4}):
                yield (size, prefill, inherited), tuple(members), tuple(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layout", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 2:
        parser.error("each case needs a warm-up and at least two samples")
    from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
    from vllm_ascend.edge_cloud.executor import SegmentExecutor

    cli_env_setup()
    layout = Layout.load(args.layout)
    engine = SegmentExecutor(args.model, layout, None, args.tp, "float16", memory=.9)
    try:
        scenarios = list(cases(layout))
        samples = {key: [] for key, _, _ in scenarios}
        cycle = 0
        for iteration in range(args.warmup + args.repeats):
            shift = iteration % len(scenarios)
            for key, members, tables in scenarios[shift:] + scenarios[:shift]:
                action = Action(cycle, layout.b, members, key[2])
                cycle += 1
                ranks = engine.rpc("profile_action", action, tables, True)
                assert len(ranks) == args.tp
                if iteration >= args.warmup:
                    ms = (max(r["e_ns"] for r in ranks) - min(r["s_ns"] for r in ranks)) / 1e6
                    samples[key].append({"group_ms": ms, "ranks": ranks})
        result = {"model": args.model, "tp": args.tp, "dtype": "float16", "hardware": engine.rpc("hardware"),
                  "warmup_per_shape": args.warmup, "samples_per_shape": args.repeats, "cases": []}
        for key, members, tables in scenarios:
            values = [row["group_ms"] for row in samples[key]]
            result["cases"].append({"members": key[0], "prefill_tokens": key[1], "inherited": key[2],
                                    "end_positions": [u.end for u in members], "tables": tables,
                                    "mean_ms": mean(values), "median_ms": median(values), "samples": samples[key]})
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, ensure_ascii=False, allow_nan=False)
        print(f"DONE suffix: {len(scenarios)} shapes, {args.repeats} samples per shape", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
