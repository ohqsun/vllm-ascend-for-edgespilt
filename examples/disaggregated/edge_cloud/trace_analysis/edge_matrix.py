# SPDX-License-Identifier: Apache-2.0
"""Compare the per-cut prefix and shared tail experiments against serial edge and native TP."""

import argparse
import json
from pathlib import Path

from .chunk_matrix import case_summary, distribution


def check_rpc_time(worker, groups, part):
    if abs(worker[part + "_rpc_union_ms"] - groups["rpc_ms"]) > 1e-4:
        raise ValueError(f"{part} host intervals do not match the timed edge calls")


def choose_rounds(runs, required):
    chosen, attempts = [], []
    for source, rows in runs:
        for row in rows:
            lateness = row["workload_and_client"]["all"]["submission_lateness_ms"]
            eligible = row["arrival_within_tolerance"]
            use = eligible and len(chosen) < required
            attempts.append({"source": source, "round": row["round"], "eligible": eligible, "selected": use,
                             "submission_p95_ms": lateness["p95"], "submission_max_ms": lateness["max"],
                             "cloud_s": row["cloud_time"]["meter_ms"] / 1000})
            if use:
                chosen.append(row)
    if len(chosen) != required:
        raise ValueError("insufficient replays inside the arrival tolerance")
    return chosen, attempts


def compare(directory, qualified=False):
    cases = {}
    baseline = json.loads((directory / "serial.json").read_bytes())
    for name, limits in (("native", (1, 1)), ("serial", (1, 1)), ("combined", (16, 16)),
                         ("prefix", (16, 1)), ("tail", (1, 16)), ("native-end", (1, 1))):
        result = json.loads((directory / (name + ".json")).read_bytes())
        design = result["design"]
        if result["trace_sha256"] != baseline["trace_sha256"] or any(
            design[k] != baseline["design"][k]
            for k in ("model", "dtype", "tp", "layout", "visible_cards", "delays_ms", "memory_fraction", "repeats")
        ):
            raise ValueError(f"workload or resources differ in {name}")
        rounds = result["rounds"]
        if [r["round"] for r in rounds] != list(range(1, design["repeats"] + 1)):
            raise ValueError(f"missing repeats in {name}")
        native = name.startswith("native")
        if (result["case"] != ("native" if native else "batch-24")
                or (design.get("edge_prefix_batch", 1), design.get("edge_tail_batch", 1)) != limits):
            raise ValueError(f"unexpected runtime settings for {name}")
        if not native and (design["prefill_chunk"], design["ingress_batch"]) != (24, 16):
            raise ValueError(f"cloud receive policy or chunk size changed in {name}")
        attempts = []
        if qualified:
            runs = [(name, rounds)]
            extra_paths = directory.glob(name + "-extra[0-9]*.json")
            for path in sorted(extra_paths, key=lambda p: int(p.stem.rsplit("-extra", 1)[1])):
                extra = json.loads(path.read_bytes())
                if any(extra[key] != result[key] for key in ("design", "trace_sha256", "case")):
                    raise ValueError(f"repeat workload changed in {path.stem}")
                if [r["round"] for r in extra["rounds"]] != [r["round"] for r in rounds]:
                    raise ValueError(f"incomplete additional run in {path.stem}")
                runs.append((path.stem, extra["rounds"]))
            rounds, attempts = choose_rounds(runs, design["repeats"])
        row = case_summary(rounds, design["layout"]["cuts"])
        if qualified:
            row["arrival_attempts"] = attempts
        if not native:
            for method in ("edge_prefix", "edge_tail"):
                groups = [r["edge_groups"][method] for r in rounds]
                part = method.removeprefix("edge_")
                for r, group in zip(rounds, groups, strict=True):
                    check_rpc_time(r["edge_host_worker"], group, part)
                queue_key = f"{part}_queue_to_{part}_start"
                for label, values in (("calls", [g["calls"] for g in groups]),
                                      ("size", [g["size"]["mean"] for g in groups]),
                                      ("busy_s", [g["rpc_ms"]/1000 for g in groups]),
                                      ("queue_ms", [r["step_path_ms"]["decode"][queue_key]["mean"] for r in rounds])):
                    row["metrics"][method+"_"+label] = distribution(values)
        cases[name] = row
    for case in cases.values():
        mean_cloud = case["metrics"]["cloud_s"]["mean"]
        case["cloud_over_native"] = mean_cloud / cases["native"]["metrics"]["cloud_s"]["mean"]
        case["cloud_change_vs_serial_pct"] = 100 * (mean_cloud / cases["serial"]["metrics"]["cloud_s"]["mean"] - 1)
    return {"trace_sha256": baseline["trace_sha256"], "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qualified", action="store_true", help="Select the first arrival-valid repeats in run order")
    args = parser.parse_args()
    summary = compare(args.directory, args.qualified)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
