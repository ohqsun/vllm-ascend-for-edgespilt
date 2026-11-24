# SPDX-License-Identifier: Apache-2.0
"""Aggregate paired chunk/ingress trials; report repeated-run ranges and per-entry latency."""

import argparse
import json
from pathlib import Path
from statistics import mean

CASES = ("native", "one-default", "one-24", "one-16", "batch-default", "batch-24", "batch-16", "native-end")


def distribution(values):
    return {"mean": mean(values), "min": min(values), "max": max(values), "rounds": values}


def metrics(row):
    split = "B" in row["stages"]
    stage = row["stages"]["B" if split else "forward"]
    cloud = row["cloud_time"]
    work = row["workload_and_client"]["all"]
    values = {
        "cloud_s": cloud["meter_ms"] / 1000,
        "wall_s": cloud["client_window_ms"] / 1000,
        "internal_gap_s": cloud["client_window_internal_gap_ms"] / 1000,
        "output_tokens_per_s": row["client_output_tokens_per_s"],
        "ttft_p95_s": work["ttft_ms"]["p95"] / 1000,
        "itl_p95_ms": work["itl_ms"]["p95"],
        "itl_max_ms": work["itl_ms"]["max"],
        "prefill_units": work["prefill_steps"],
        "b_or_native_batches": stage["all"]["calls"],
        "pure_decode_mean_sequences": stage["decode"]["mean_sequences"],
        "pure_decode_max_sequences": stage["decode"]["max_sequences"],
        "submission_p95_ms": work["submission_lateness_ms"]["p95"],
        "submission_max_ms": work["submission_lateness_ms"]["max"],
    }
    if split:
        times = row["step_path_ms"]["decode"]
        groups = row["upload_groups"]
        edge = row["edge_host_worker"]
        values.update(
            a_s=sum(row["stages"][s]["all"]["ms"] for s in ("A1", "A2", "A3")) / 1000,
            b_s=stage["all"]["ms"] / 1000,
            b_mean_ms=stage["all"]["ms_per_call"],
            upload_to_ingress_mean_ms=times["upload_to_ingress"]["mean"],
            ingress_to_enqueued_mean_ms=times["ingress_to_enqueued"]["mean"],
            entry_queue_mean_ms=times["enqueued_to_pick"]["mean"],
            roundtrip_mean_ms=times["upload_to_tail_queue"]["mean"],
            in_transit_at_b_median=row["at_pure_decode_b_freeze"]["edge_marked_upload_before_cloud_ingress"]["all"]["p50"],
            upload_rpcs=groups["calls"],
            units_per_upload_rpc=groups["size"]["mean"],
            grouped_upload_pct=100*groups["units_in_multi_request_calls"]/groups["work_units"],
            edge_prefix_s=edge.get("prefix_rpc_union_ms", edge["prefix_rpc_sum_ms"])/1000,
            edge_tail_s=edge.get("tail_rpc_union_ms", edge["tail_rpc_sum_ms"])/1000,
        )
    return values


def case_summary(rows, cuts):
    by_round = [metrics(r) for r in rows]
    measured = {name: distribution([v[name] for v in by_round]) for name in by_round[0]}
    by_cut = {}
    for cut in cuts:
        works = [r["workload_and_client"][str(cut)] for r in rows]
        by_cut[str(cut)] = {
            f"{metric}_p{p}": distribution([work[metric][f"p{p}"] for work in works])
            for metric in ("ttft_ms", "itl_ms") for p in (50, 95, 99)
        }
    accuracy = {field: sum(r["accuracy"][field] for r in rows)
                for field in ("requests", "matching_requests", "output_tokens", "matching_tokens", "correct_tasks")}
    return {"metrics": measured, "by_cut": by_cut, "accuracy": accuracy,
            "arrival_pass": [r["arrival_within_tolerance"] for r in rows]}


def summarize(directory):
    configs = {}
    trace = None
    trials = None
    for case in CASES:
        data = json.loads((directory / f"{case}.json").read_bytes())
        if data["case"] != ("native" if case == "native-end" else case):
            raise ValueError(f"wrong condition: {case}")
        repeats = [r["round"] for r in data["rounds"]]
        if not repeats or repeats != list(range(1, data["design"]["repeats"]+1)):
            raise ValueError("missing trial")
        if trace is not None and (trace != data["trace_sha256"] or trials != repeats):
            raise ValueError("different trace or repeat IDs")
        trace, trials = data["trace_sha256"], repeats
        configs[case] = case_summary(data["rounds"], data["design"]["layout"]["cuts"])
    for row in configs.values():
        row["cloud_over_native"] = row["metrics"]["cloud_s"]["mean"] / configs["native"]["metrics"]["cloud_s"]["mean"]
        row["paired_cloud_ratios"] = [s/n for s,n in zip(row["metrics"]["cloud_s"]["rounds"],
                                                        configs["native"]["metrics"]["cloud_s"]["rounds"], strict=True)]
        row["cloud_change_vs_original_pct"] = 100*(row["metrics"]["cloud_s"]["mean"] /
                                                     configs["one-default"]["metrics"]["cloud_s"]["mean"]-1)
    ingress_effect = {}
    for chunk in ("default", "24", "16"):
        base = configs["one-"+chunk]["metrics"]
        grouped = configs["batch-"+chunk]["metrics"]
        names = ("cloud_s", "wall_s", "b_or_native_batches", "pure_decode_mean_sequences", "upload_rpcs",
                 "upload_to_ingress_mean_ms", "ttft_p95_s", "itl_p95_ms")
        ingress_effect[chunk] = {n: 100*(grouped[n]["mean"]/base[n]["mean"]-1) for n in names}
    return {"trace_sha256": trace, "round_ids": trials, "cases": configs, "grouping_change_pct": ingress_effect,
            "definitions": {"paired_cloud_ratios": "Each split repeat divided by the same initial native repeat.",
                            "cloud_over_native": "Ratio of mean TP4 event times across formal repeats.",
                            "by_cut": "Mean and range of per-repeat per-entry percentiles, in milliseconds.",
                            "native-end": "Fresh service on the same cards after every split condition."}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with the eight verified case JSON files")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
