# SPDX-License-Identifier: Apache-2.0
"""Compare the per-cut prefix and shared tail experiments against serial edge and native TP."""

import argparse
import json
from pathlib import Path

from .chunk_matrix import case_summary, distribution


def compare(directory):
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
        row = case_summary(rounds, design["layout"]["cuts"])
        if not native:
            for method in ("edge_prefix", "edge_tail"):
                groups = [r["edge_groups"][method] for r in rounds]
                for label, values in (("calls", [g["calls"] for g in groups]),
                                      ("size", [g["size"]["mean"] for g in groups]),
                                      ("busy_s", [g["rpc_ms"]/1000 for g in groups]),
                                      ("queue_ms", [r["step_path_ms"]["decode"][method[5:]+"_queue_to_"+
                                                  method[5:]+"_start"]["mean"] for r in rounds])):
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
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.directory), indent=2, allow_nan=False) + "\n", encoding="utf-8")
