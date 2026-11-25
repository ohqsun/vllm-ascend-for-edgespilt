# SPDX-License-Identifier: Apache-2.0
"""Audit the prefill-width experiments against an equal-peak native TP4 reference."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from .capacity_matrix import STAGES, archived_plans
from .chunk_matrix import case_summary, distribution
from .edge_matrix import choose_rounds
from .suffix_audit import audit, require


# The profiles describe the physical resources. Chunk is the effective upload limit.
CASES = {
    "baseline": ("original", 24), "restore": ("original", 24), "native-192": ("original", None),
    "wide24": ("large", 24), "half64": ("large", 64), "full128": ("large", 128),
    "native1024": ("large", None), "compact48": ("compact", 48), "native-compact": ("compact", None),
    "native64": ("large", None),
}
ORIGINAL_TOKENS = [48, 96, 144, 192]
SEQUENCES = [12, 24, 36, 48]
SHARED = ("model", "dtype", "tp", "visible_cards", "memory_fraction", "delays_ms", "rates",
          "repeats", "input_tokens_per_request", "output_tokens_per_request", "warmup_round", "arrival_tolerance_ms")


def check_design(data, reference, profile, chunk, *, native_64=False):
    design = data["design"]
    require(data["trace_sha256"] == reference["trace_sha256"] and
            all(design[k] == reference["design"][k] for k in SHARED), "changed trace, hardware or workload")
    large = profile == "large"
    peak = [256, 512, 768, 1024] if large else ORIGINAL_TOKENS
    edge_tokens, uploads = {
        "large": ([128, 160, 192, 256], [128] * 4), "compact": ([48, 49, 50, 64], [48] * 4),
        "original": ([24, 32, 48, 64], [24, 32, 48, 64]),
    }[profile]
    cloud, edge = design["layout"], design["edge_layout"]
    sequences = [*SEQUENCES[:-1], 64] if native_64 else SEQUENCES
    require(not native_64 or (chunk is None and profile == "large"), "64-sequence reference must be native")
    require((cloud["tokens"], cloud["sequences"]) == (peak, sequences)
            and (edge["tokens"], edge["sequences"]) == (edge_tokens, [4, 8, 12, 16]), "wrong stage capacity")
    for layout, decode in ((cloud, ORIGINAL_TOKENS), (edge, [24, 32, 48, 64])):
        require(layout["cuts"] == [2, 4, 6, 8] and layout["upload_tokens"] == uploads, "wrong upload agreement")
        require((layout["max_model_len"], layout["block_size"], layout["inflight"], layout["reserve_tokens"],
                 layout["graph_shapes"]) == (256, 128, 2, 4, []), "changed execution resources")
        require(layout.get("decode_tokens") == (decode if large else None), "wrong pure-decode budget")
    if chunk is None:
        require(design["condition"] == "native", "expected a native reference")
        return
    require(edge["blocks"] == cloud["blocks"] == 129 and design["kv_resident_sessions"] == 64, "changed KV pool")
    require((design["edge_prefix_batch"], design["edge_tail_batch"], design["ingress_batch"]) == (16, 16, 16),
            "changed edge or ingress batching")
    require([min(x, design["prefill_chunk"] or x) for x in uploads] == [chunk] * 4, "wrong effective chunk")


def first_token_witness(row, chunk):
    paths = row["first_token_requests"]
    require(len(paths) == len({p["request"] for p in paths}) == 64, "incomplete first-token traces")
    require(all(p["chunks"] == math.ceil(128 / chunk)
                and math.isclose(sum(p["parts_ms"].values()), p["ttft_ms"], abs_tol=1e-5)
                for p in paths), "inconsistent prefill path")
    ordered = sorted(paths, key=lambda p: (p["ttft_ms"], p["request"]))
    witness = ordered[math.ceil(len(ordered) * .95) - 1]
    require(math.isclose(witness["ttft_ms"], row["workload_and_client"]["all"]["ttft_ms"]["p95"], abs_tol=1e-5),
            "nearest-rank witness disagrees with client P95")
    return witness


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(directory):
    reference = json.loads((directory / "baseline.json").read_bytes())
    result, runs_csv, paths_csv = {}, [], []
    for name, (profile, chunk) in CASES.items():
        repeats, verified, witnesses, stage_peaks = [], {}, {}, {}
        extras = sorted(directory.glob(name + "-extra[0-9]*.json"), key=lambda p: int(p.stem.rsplit("-extra", 1)[1]))
        for path in [directory / (name + ".json"), *extras]:
            data = json.loads(path.read_bytes())
            check_design(data, reference, profile, chunk, native_64=name == "native64")
            source, rows = path.stem, data["rounds"]
            require([r["round"] for r in rows] == list(range(1, data["design"]["repeats"]+1)), "missing replay")
            repeats.append((source, rows))
            plans = archived_plans(directory / "raw" / (source + ".tar.gz"), data["design"]["layout"]) if chunk else {}
            for row, work in zip(rows, audit(directory, source), strict=True):
                rep = row["round"]
                require((work["requests"], work["positions"], work["prompt_positions"], work["decode_positions"])
                        == (64, 16320, 8192, 8128), "missing model positions")
                require(all(row["relay"][side]["min_ms"] >= 10 for side in ("upload", "download")), "short link delay")
                verified[source, rep] = row
                if chunk is None:
                    continue
                units = math.ceil(128 / chunk) * 64
                require(work["unique_B_steps"] == work["unique_upload_steps"] == units + 8128
                        and row["workload_and_client"]["all"]["prefill_steps"] == units, "incorrect work-unit coverage")
                for i, stage in enumerate(STAGES):
                    total = row["stages"][stage]["all"]
                    require(total["token_positions"] == (i+1) * 4080 and plans[rep][stage]["plans"] == total["calls"],
                            "missing or duplicated stage work")
                stage_peaks[source, rep] = {s: plans[rep][s]["max_tokens"] for s in STAGES}
                require(row["kv"]["shared_last_layer_theoretical_session_limit"] == 64, "wrong session limit")
                witnesses[source, rep] = first_token_witness(row, chunk)
        chosen, attempts = choose_rounds(repeats, 3)
        item = case_summary(chosen, [2, 4, 6, 8])
        item["profile"] = profile
        item["effective_chunk"] = chunk
        item["arrival_attempts"] = attempts
        for stat, field, quantile, factor in (("itl_p99_ms", "itl_ms", "p99", 1), ("ttft_p50_s", "ttft_ms", "p50", .001)):
            item["metrics"][stat] = distribution([r["workload_and_client"]["all"][field][quantile] * factor for r in chosen])
        item["accuracy_all_formal"] = {key: sum(r["accuracy"][key] for r in verified.values())
                                       for key in ("matching_requests", "requests", "matching_tokens", "output_tokens")}
        for attempt in attempts:
            key = attempt["source"], attempt["round"]
            row = verified[key]
            client = row["workload_and_client"]["all"]
            runs_csv.append(dict(condition=name, **attempt, ttft_p95_s=client["ttft_ms"]["p95"]/1000,
                                 itl_p95_ms=client["itl_ms"]["p95"], output_tps=row["client_output_tokens_per_s"],
                                 exact_requests=row["accuracy"]["matching_requests"], exact_tokens=row["accuracy"]["matching_tokens"]))
            if chunk:
                for p in row["first_token_requests"]:
                    paths_csv.append(dict(condition=name, source=key[0], round=key[1], selected=attempt["selected"],
                                          request=p["request"], cut=p["cut"], chunks=p["chunks"], ttft_ms=p["ttft_ms"],
                                          **p["parts_ms"]))
        if chunk:
            keys = [(a["source"], a["round"]) for a in attempts if a["selected"]]
            selected_witnesses = [dict(source=k[0], round=k[1], **witnesses[k]) for k in keys]
            item["p95_witnesses"] = selected_witnesses
            item["witness_ms"] = {k: mean(w["parts_ms"][k] for w in selected_witnesses)
                                  for k in selected_witnesses[0]["parts_ms"]}
            item["kv_cache_bytes_by_rank"] = chosen[0]["kv_cache_bytes_by_rank"]
            require(all(r["kv_cache_bytes_by_rank"] == item["kv_cache_bytes_by_rank"] for r in chosen),
                    "KV dimensions changed")
            item["prefill_stages"] = {}
            for stage in STAGES:
                measures = [r["stages"][stage] for r in chosen]
                item["prefill_stages"][stage] = {
                    field: distribution([sum(m[phase][field] for phase in ("prefill", "mixed")) for m in measures])
                    for field in ("calls", "ms", "token_positions")}
                item["prefill_stages"][stage]["peak_rows_any_batch"] = distribution([stage_peaks[k][stage] for k in keys])
        result[name] = item
    write_csv(directory / "runs.csv", runs_csv)
    write_csv(directory / "first-token-requests.csv", paths_csv)
    return {"trace_sha256": reference["trace_sha256"], "cases": result,
            "formal_rounds": len(runs_csv), "arrival_valid": sum(a["eligible"] for a in runs_csv),
            "selected_rounds": sum(a["selected"] for a in runs_csv), "reconciled_first_tokens": len(paths_csv)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    output = summarize(args.directory)
    (args.directory / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
