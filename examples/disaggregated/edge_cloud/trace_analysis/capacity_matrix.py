# SPDX-License-Identifier: Apache-2.0
"""Audit the four cloud capacities against their matched native controls."""
import argparse
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from .chunk_matrix import case_summary, distribution
from .edge_matrix import choose_rounds
from .suffix_audit import audit, require


SCALES = {"1": 1, "15": 1.5, "2": 2, "3": 3}
STAGES = ("A1", "A2", "A3", "B")
ORIGINAL_TOKENS = (16, 32, 48, 64)
ORIGINAL_SEQUENCES = (4, 8, 12, 16)
FORMAL_CLOUD = re.compile(r"trials/fixed-ab/40rps-d10-r(\d+)/cloud\.jsonl")


def checked_design(data, reference, native, scale):
    design = data["design"]
    fixed = ("dtype", "tp", "delays_ms", "repeats", "warmup_round", "rates", "model", "memory_fraction",
             "visible_cards", "input_tokens_per_request", "output_tokens_per_request", "arrival_tolerance_ms")
    require(data["trace_sha256"] == reference["trace_sha256"] and
            all(design[k] == reference["design"][k] for k in fixed), "different workload or hardware")
    require(data["case"] == design["condition"] == ("native" if native else "batch-24"), "wrong backend")
    edge = design.get("edge_layout", design["layout"])
    base = reference["design"].get("edge_layout", reference["design"]["layout"])
    require(edge == base and tuple(edge["tokens"]) == ORIGINAL_TOKENS and
            tuple(edge["sequences"]) == ORIGINAL_SEQUENCES, "edge layout changed")
    cloud = design["layout"]
    uploads = cloud.get("upload_tokens")
    if uploads is None:
        uploads = cloud["tokens"]
    budgets = ("tokens", "sequences", "upload_tokens")
    require({k: v for k, v in cloud.items() if k not in budgets} ==
            {k: v for k, v in base.items() if k not in budgets}, "changed non-batch cloud resources")
    require(cloud["tokens"] == [int(scale*t) for t in ORIGINAL_TOKENS] and
            cloud["sequences"] == [int(scale*s) for s in ORIGINAL_SEQUENCES] and
            uploads == edge["tokens"], "wrong batch or upload limits")
    if not native:
        require((design["prefill_chunk"], design["ingress_batch"], design["edge_prefix_batch"],
                 design["edge_tail_batch"]) == (24, 16, 16, 16), "changed chunk, ingress, or edge batch size")
    require([r["round"] for r in data["rounds"]] == list(range(1, design["repeats"] + 1)), "missing formal repeat")


def count_plans(events, layout):
    counts = defaultdict(Counter)
    peak_tokens = defaultdict(int)
    for event in events:
        if event["kind"] != "plan":
            continue
        action = event["action"]
        stage, members = action["stage"], action["members"]
        seq, tokens = len(members), sum(m["count"] for m in members)
        pure_decode = all(m["phase"] == "decode" for m in members)
        limits = (layout.get("decode_tokens") or layout["tokens"]) if pure_decode else layout["tokens"]
        seq_cap, tok_cap = layout["sequences"][stage], limits[stage]
        require(1 <= seq <= seq_cap and 1 <= tokens <= tok_cap, "frozen batch exceeds stage limits")
        bucket = counts[STAGES[stage]]
        bucket["plans"] += 1
        bucket["at_sequence_cap"] += seq == seq_cap
        bucket["at_token_cap"] += tokens == tok_cap
        peak_tokens[stage] = max(peak_tokens[stage], tokens)
        head = event["waiting_head"]
        if head is not None:
            reason = event.get("blocked_by", {}).get("reason", "unspecified")
            bucket["decisions_leaving_head"] += 1
            bucket["head_reason_" + reason] += 1
        if pure_decode:
            bucket["decode_plans"] += 1
            bucket["decode_at_sequence_cap"] += seq == seq_cap
            bucket["decode_below_cap_empty_entry"] += seq < seq_cap and head is None
            bucket["decode_below_cap_waiting_head"] += seq < seq_cap and head is not None
    require(set(counts) == set(STAGES), "incomplete stage decisions")
    for i, stage in enumerate(STAGES):
        counts[stage]["max_tokens"] = peak_tokens[i]
    return counts


def archived_plans(path, layout):
    plans = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            match = FORMAL_CLOUD.fullmatch(member.name)
            if match and member.isfile():
                number = int(match[1])
                require(number not in plans, "duplicate trial plan log")
                plans[number] = count_plans(map(json.loads, archive.extractfile(member)), layout)
    return plans


def case(directory, name, reference, scale, native):
    inputs = [directory / (name + ".json")]
    inputs += sorted(directory.glob(name + "-extra[0-9]*.json"), key=lambda p: int(p.stem.rsplit("-extra", 1)[1]))
    runs, checks, evidence = [], {}, {}
    for path in inputs:
        data = json.loads(path.read_bytes())
        checked_design(data, reference, native, scale)
        source = path.stem
        rows = data["rounds"]
        runs.append((source, rows))
        raw = audit(directory, source)
        layout = data["design"]["layout"]
        plans = {} if native else archived_plans(directory / "raw" / (source + ".tar.gz"), layout)
        for row, control in zip(rows, raw, strict=True):
            rep = row["round"]
            client = row["workload_and_client"]["all"]
            require(rep == control["round"] and control["requests"] == 64 and
                    (control["positions"], control["prompt_positions"], control["decode_positions"]) ==
                    (16320, 8192, 8128), "different processed positions")
            if not native:
                require(client["prefill_steps"] == 416 and client["decode_steps"] == 8128 and
                        control["unique_upload_steps"] == control["unique_B_steps"] == 8544, "changed split work")
                require(row["kv"]["shared_last_layer_theoretical_session_limit"] == 32, "changed KV capacity")
                for i, stage in enumerate(STAGES):
                    stats = row["stages"][stage]["all"]
                    require(stats["token_positions"] == (i+1)*4080 and
                            plans[rep][stage]["plans"] == stats["calls"], "stage plan or position mismatch")
                evidence[(source, rep)] = plans[rep]
            checks[(source, rep)] = control
    selected, attempts = choose_rounds(runs, 3)
    result = case_summary(selected, reference["design"]["layout"]["cuts"])
    result["arrival_attempts"] = attempts
    result["cloud_token_limits"] = layout["tokens"]
    result["cloud_sequence_limits"] = layout["sequences"]
    result["stages"] = {}
    chosen_keys = [(a["source"], a["round"]) for a in attempts if a["selected"]]
    for stage in (("forward", "sample") if native else STAGES):
        measures = [row["stages"][stage] for row in selected]
        result["stages"][stage] = {
            "time_s": distribution([m["all"]["ms"]/1000 for m in measures]),
            "calls": distribution([m["all"]["calls"] for m in measures]),
            "ms_per_call": distribution([m["all"]["ms_per_call"] for m in measures]),
            "mean_decode_sequences": distribution([m["decode"]["mean_sequences"] for m in measures]),
            "max_decode_sequences": distribution([m["decode"]["max_sequences"] for m in measures]),
        }
        if not native:
            counts = [evidence[key][stage] for key in chosen_keys]
            result["stages"][stage]["plan_counts"] = {
                k: distribution([count[k] for count in counts]) for k in sorted(set().union(*counts))}
    selected_checks = [checks[key] for key in chosen_keys]
    result["validated_work_per_round"] = {
        key: sorted({r[key] for r in selected_checks})
        for key in ("requests", "positions", "prompt_positions", "decode_positions")}
    if not native:
        result["kv_peak_admitted_sessions_lower_bound"] = distribution([
            r["kv"]["edge_admission_to_final_token_send_peak_lower_bound"]["count"] for r in selected])
        result["kv_wait_over_1s_requests"] = distribution([r["kv"]["edge_wait_over_1s"] for r in selected])
        result["output_differences"] = [dict(source=a["source"], round=a["round"], details=r["accuracy"]["differences"])
                                        for a, r in zip((a for a in attempts if a["selected"]), selected, strict=True)
                                        if r["accuracy"]["differences"]]
    return result


def compare(directory):
    reference = json.loads((directory / "split-1.json").read_bytes())
    cases = {}
    for tag, scale in SCALES.items():
        for backend in ("native", "split"):
            name = f"{backend}-{tag}"
            cases[name] = case(directory, name, reference, scale, backend == "native")
    cases["split-1-end"] = case(directory, "split-1-end", reference, 1, False)
    pairs = {}

    def cloud(name):
        return cases[name]["metrics"]["cloud_s"]["mean"]

    for tag in SCALES:
        split, native = cloud("split-" + tag), cloud("native-" + tag)
        pairs[tag] = {"split_cloud_reduction_pct": 100*(1-split/cloud("split-1")),
                      "split_cloud_speedup": cloud("split-1")/split,
                      "native_cloud_reduction_pct": 100*(1-native/cloud("native-1")),
                      "split_over_matched_native": split/native,
                      "split_over_original_native": split/cloud("native-1")}
    return {"trace_sha256": reference["trace_sha256"], "cases": cases, "comparisons": pairs,
            "split_baseline_end_change_pct": 100*(cloud("split-1-end")/cloud("split-1")-1),
            "definitions": {"selection": "First three in acquisition order meeting submission P95 <=10 ms, max <=50 ms.",
                            "cloud_s": "Sum of per-region TP4 min-start/max-end envelopes; native forward plus sampling.",
                            "by_cut": "Mean and range of each repeat's per-entry client percentiles, milliseconds.",
                            "pure_decode": "Every member of the frozen stage batch is a decode step."}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.directory)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
