# SPDX-License-Identifier: Apache-2.0
"""Summarize paired arrival-trace replays, excluding round zero from estimates."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from vllm_ascend.edge_cloud.replay import compare, distribution, latency


def read(path):
    return json.loads(path.read_bytes())


def submission_lateness(rows):
    return distribution([(r["submitted_ns"] - r["scheduled_ns"]) / 1e6 for r in rows])


def edge_queue_times(path):
    pending = {}
    waits = defaultdict(lambda: {"prefix": [], "tail": []})
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            kind = event["kind"]
            if kind not in ("prefix_queue", "tail_queue", "edge_prefix", "edge_tail"):
                continue
            unit = event["unit"]
            side = "prefix" if "prefix" in kind else "tail"
            key = (unit["request"], unit["step"], side)
            if kind.endswith("_queue"):
                pending[key] = event["ns"]
            else:
                waits[unit["request"]][side].append((event["start_ns"] - pending.pop(key)) / 1e6)
    if pending:
        raise ValueError("incomplete edge queue timing records")
    return dict(waits)


def summarize_backend(results, links, cuts):
    rows = [row for run in results for row in run["requests"]]
    devices = [run["device"] for run in results]
    lengths = [len(row["tokens"]) for row in rows]
    wall_s = [(max(row["received_ns"][-1] for row in run["requests"]) -
               min(row["submitted_ns"] for row in run["requests"])) / 1e9 for run in results]
    # Use the same nearest-rank implementation for all percentiles. Pool
    # requests for TTFT and individual adjacent-token intervals for ITL.
    all_latency = latency([dict(row, cut="all") for row in rows])["all"]
    summary = {
        "requests": len(rows), "outputs": sum(lengths), "by_cut": latency(rows), **all_latency,
        "input_tokens": sum(row["prompt_tokens"] for row in rows),
        "correct_next_integer": sum(row["first_integer"] == row["expected_integer"] for row in rows),
        "cloud_ms_per_trace": mean(d["cloud_npu_ms"] for d in devices),
        "actions_per_trace": mean(d["actions"] for d in devices),
        "wall_s_per_trace": mean(wall_s), "output_tokens_per_s": sum(lengths) / sum(wall_s),
        "submission_lateness_ms": submission_lateness(rows),
    }
    wire = {"connections": sum(link["connections"] for link in links),
            "resets": sum(link["resets"] for link in links),
            "forced_closes": sum(link["forced_closes"] for link in links)}
    for direction in ("upload", "download"):
        samples = [link[direction] for link in links]
        chunks = sum(s["chunks"] for s in samples)
        wire[direction] = {
            "bytes_per_trace": mean(s["bytes"] for s in samples), "chunks": chunks,
            "min_ms": min(s["min_ms"] for s in samples), "max_ms": max(s["max_ms"] for s in samples),
            "mean_ms": sum(s["mean_ms"] * s["chunks"] for s in samples) / chunks,
        }
    summary["link"] = wire
    if results[0]["backend"] == "fixed-ab":
        by_entry, by_stage = {}, {}
        for index, cut in enumerate(cuts):
            entries = [d["by_entry"][str(index)] for d in devices]
            by_entry[str(cut)] = {
                metric: distribution([v for e in entries for v in e[metric]])
                for metric in ("queue_ms", "ready_to_first_ms", "after_pick_ms")
            }
            stages = [d["by_stage"][str(index)] for d in devices]
            tokens = [t for stage in stages for t in stage["tokens"]]
            by_stage[str(index)] = {
                "actions": len(tokens), "singleton_token_actions": tokens.count(1),
                "mean_tokens": mean(tokens), "tokens": distribution(tokens),
                "ms_per_trace": mean(s["npu_ms"] for s in stages),
            }
        summary.update(by_entry=by_entry, by_stage=by_stage)
    return summary


def paired_round(split, native, tp):
    paired = compare(split, native)
    split_device = split["device"]
    native_device = native["device"]
    ranks = {r["rank"] for r in native_device["configuration"]}
    if split_device["configuration"]["tp"] != tp or ranks != set(range(tp)):
        raise ValueError("incomplete configured TP group")
    observed = native_device["processed_positions"]
    for row in native["requests"]:
        if observed[row["wire_id"]] != row["prompt_tokens"] + len(row["tokens"]) - 1:
            raise ValueError("native and fixed A→B must execute the same input positions")
    native_ids = {r["request"]: r["tokens"] for r in native["requests"]}
    matches = sum(sum(x == y for x, y in zip(row["tokens"], native_ids[row["request"]], strict=True))
                  for row in split["requests"])
    return {
        "split_ms": split_device["cloud_npu_ms"], "native_ms": native_device["cloud_npu_ms"],
        "split_actions": split_device["actions"], "native_batches": native_device["actions"],
        "matching_tokens": matches, "matching_requests": len(native_ids) - len(paired["token_mismatch_requests"]),
        "split_lateness_ms": submission_lateness(split["requests"]),
        "native_lateness_ms": submission_lateness(native["requests"]),
        **paired,
    }


def summarize(root):
    design = read(root / "design.json")
    edge_waits = edge_queue_times(root / "edge.jsonl")
    summary = {"design": design, "conditions": {}}
    for rate in design["rates"]:
        trace_digest = hashlib.sha256((root / f"trace-{rate}.jsonl").read_bytes()).hexdigest()
        for delay in design["delays_ms"]:
            key = f"{rate}-d{delay:g}"
            runs = {"fixed-ab": [], "native": []}
            links = {"fixed-ab": [], "native": []}
            rounds = []
            for repeat in range(design["repeats"] + 1):
                pair = {}
                for backend in runs:
                    directory = root / "trials" / backend / f"{key}-r{repeat}"
                    result = read(directory / "result.json")
                    link = read(directory / "link.json")
                    if result["backend"] != backend or link["one_way_ms"] != delay or link["errors"]:
                        raise ValueError(f"incorrect backend or link for {directory}")
                    if result["trace_sha256"] != trace_digest:
                        raise ValueError(f"arrival trace changed for {directory}")
                    pair[backend] = result
                    if repeat:
                        runs[backend].append(result)
                        links[backend].append(link)
                checked = paired_round(pair["fixed-ab"], pair["native"], design["tp"])
                if repeat:
                    rounds.append({"repeat": repeat, **checked})
            split = summarize_backend(runs["fixed-ab"], links["fixed-ab"], design["layout"]["cuts"])
            native = summarize_backend(runs["native"], links["native"], design["layout"]["cuts"])
            requests = [row["wire_id"] for run in runs["fixed-ab"] for row in run["requests"]]
            split["edge_queue_ms"] = {
                side: distribution([wait for rid in requests for wait in edge_waits[rid][side]])
                for side in ("prefix", "tail")
            }
            summary["conditions"][key] = {
                "split": split, "native": native, "rounds": rounds, "trace_sha256": trace_digest,
                "cloud_change_pct": 100 * (split["cloud_ms_per_trace"] / native["cloud_ms_per_trace"] - 1),
                "matching_requests": sum(r["matching_requests"] for r in rounds),
                "matching_tokens": sum(r["matching_tokens"] for r in rounds),
            }
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    summarize(parser.parse_args().result_directory)
