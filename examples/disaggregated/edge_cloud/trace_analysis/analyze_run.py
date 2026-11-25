# SPDX-License-Identifier: Apache-2.0
"""Pair the four compact TP4 timeline exports, preserving real intervals and output IDs."""

import argparse
import gzip
import hashlib
import json
import math
import tarfile
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
CONDITIONS = ("40rps-d0", "40rps-d10")
PHASES = ("prefill", "decode", "mixed")


def require(test, message):
    if not test:
        raise ValueError(message)


def stats(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": mean(values),
        "max": values[-1],
        **{f"p{q}": values[math.ceil(len(values) * q / 100) - 1] for q in (50, 95, 99)},
    }


def merged_time(spans):
    union = 0.0
    cursor = float("-inf")
    for start, end in sorted(spans):
        require(end >= start, "event interval runs backwards")
        union += max(0.0, end - max(start, cursor))
        cursor = max(end, cursor)
    return union


def sampled_count(values):
    return {**stats(values), "nonzero": sum(x > 0 for x in values)}


def peak(spans):
    if not spans:
        return {"count": None, "at_ms": None, "observed_sessions": 0}
    changes = []
    for start, end in spans:
        require(end >= start, "session interval runs backwards")
        changes.extend(((start, 1), (end, -1)))
    active = top = 0
    first = None
    for time, tied in groupby(sorted(changes), key=lambda item: item[0]):
        active += sum(delta for _, delta in tied)
        if active > top:
            top, first = active, time
    require(active == 0, "unbalanced session intervals")
    return {"count": top, "at_ms": first, "observed_sessions": len(spans)}


def intervals_at(spans, timestamps):
    starts = sorted(a for a, _ in spans)
    ends = sorted(b for _, b in spans)
    return [bisect_right(starts, t) - bisect_right(ends, t) for t in timestamps]


def workload_and_latency(trace):
    out = {}
    for cut in [None, *trace["cuts"]]:
        rows = [r for r in trace["requests"] if cut is None or r["cut"] == cut]
        pf_sizes, pf_chunks, output = Counter(), Counter(), 0
        pf_positions = decode_positions = decode_steps = 0
        for r in rows:
            count = 0
            for step in r["steps"]:
                length, start = step["count"], step["pos"]
                pf = min(length, max(0, r["prompt"] - start))
                if pf:
                    count += 1
                    pf_sizes[pf] += 1
                if length > pf:
                    decode_steps += 1
                pf_positions += pf
                decode_positions += length - pf
            pf_chunks[count] += 1
            output += len(r["tokens"])
        require(
            sum(r["prompt"] for r in rows) == pf_positions and decode_positions + len(rows) == output,
            "prompt positions and decode steps do not cover output",
        )
        first, gaps, latency = [], [], []
        for r in rows:
            rx = r["received"]
            first.append(rx[0] - r["submitted"])
            gaps.extend(b - a for a, b in zip(rx, rx[1:]))
            latency.append(rx[-1] - r["submitted"])
        out["all" if cut is None else str(cut)] = {
            "requests": len(rows),
            "prompt_positions": pf_positions,
            "decode_positions": decode_positions,
            "output_tokens": output,
            "prefill_steps": sum(pf_sizes.values()),
            "decode_steps": decode_steps,
            "prefill_chunk_size_histogram": dict(sorted(pf_sizes.items())),
            "prefill_steps_per_request_histogram": dict(sorted(pf_chunks.items())),
            "ttft_ms": stats(first),
            "itl_ms": stats(gaps),
            "e2e_ms": stats(latency),
            "submission_lateness_ms": stats(r["submitted"] - r["scheduled"] for r in rows),
        }
    return out


def stage_statistics(trace):
    by_stage = defaultdict(list)
    for a in trace["actions"]:
        by_stage[a["stage"]].append(a)
    result = {}
    layout_index = trace["rank_columns"].index("layout_ms")
    split = trace["backend"] == "fixed-ab"
    for name, calls in by_stage.items():
        groups = {"all": calls, **{p: [a for a in calls if a["phase"] == p] for p in PHASES}}
        result[name] = {}
        for phase, group in groups.items():
            amounts = [a["end"] - a["start"] for a in group]
            sizes = [len(a["members"]) for a in group]
            phase_stats = {
                "calls": len(group),
                "ms": sum(amounts),
                "ms_per_call": mean(amounts) if amounts else None,
                "member_appearances": sum(sizes),
                "token_positions": sum(a["tokens"] for a in group),
                "mean_sequences": mean(sizes) if sizes else None,
                "max_sequences": max(sizes, default=None),
                "singleton_calls": sizes.count(1),
            }
            if split:
                phase_stats.update(
                    rank_max_layout_ms_sum=sum(max(r[layout_index] for r in a["ranks"]) for a in group),
                    join_with_inheritance_calls=sum(0 < a["inherited"] < len(a["members"]) for a in group),
                )
            result[name][phase] = phase_stats
        if split:
            result[name]["boundary_ms"] = {
                a + "_to_" + b: stats(event[b] - event[a] for event in calls)
                for a, b in (
                    ("prep", "freeze"),
                    ("freeze", "submit"),
                    ("submit", "start"),
                    ("end", "available"),
                    ("available", "retire"),
                )
            }
            result[name]["layout_bytes"] = sum(v["layout_bytes"] for v in calls)
    return result


def bubbles(trace):
    a, s = trace["actions"], trace["summary"]
    begin, end = min(x["start"] for x in a), max(x["end"] for x in a)
    union = merged_time((x["start"], x["end"]) for x in a)
    ranked = merged_time((r[0], r[1]) for x in a for r in x["ranks"])
    summed = sum(x["end"] - x["start"] for x in a)
    require(math.isclose(summed, s["cloud_ms"], abs_tol=0.002), "wrong accumulated cloud meter")
    internal = [g for g in trace["gaps"] if g["kind"] == "internal"]
    transitions = defaultdict(list)
    for gap in internal:
        transitions[a[gap["left"]]["stage"] + "_to_" + a[gap["right"]]["stage"]].append(gap)
    top = sorted(internal, key=lambda g: g["end"] - g["start"], reverse=True)[:5]
    return {
        "meter_ms": summed,
        "first_device_start_ms": begin,
        "last_device_end_ms": end,
        "device_span_ms": end - begin,
        "device_union_ms": union,
        "device_inner_gap_ms": end - begin - union,
        "summed_envelope_overlap_ms": max(0.0, summed - union),
        "device_span_uncovered_by_any_rank_region_ms": end - begin - ranked,
        "clock_anchor_error_max_us": s["clock_error_us_max"],
        "client_window_ms": trace["duration_ms"],
        "client_window_device_union_ms": s["busy_union_ms"],
        "client_window_leading_gap_ms": s["leading_ms"],
        "client_window_trailing_gap_ms": s["trailing_ms"],
        "client_window_internal_gap_ms": s["internal_gap_ms"],
        "client_window_uncovered_ms": s["uncovered_ms"],
        "internal_gap_with_enqueued_unpicked_ms": s["ready_in_internal_gap_ms"],
        "internal_gap_concurrent_evidence_ms": s.get("internal_gap_evidence_ms"),
        "internal_gap_sizes_ms": stats(g["end"] - g["start"] for g in internal),
        "gap_by_adjacent_recorded_stage": {
            k: {
                "count": len(group),
                "total_ms": sum(g["end"] - g["start"] for g in group),
                "sizes_ms": stats(g["end"] - g["start"] for g in group),
                "with_enqueued_unpicked_ms": sum(g["ready_ms"] for g in group)
                if trace["backend"] == "fixed-ab"
                else None,
            }
            for k, group in sorted(transitions.items())
        },
        "largest_internal_gaps": [
            {
                "start_ms": g["start"],
                "end_ms": g["end"],
                "ms": g["end"] - g["start"],
                "previous": a[g["left"]]["stage"],
                "following": a[g["right"]]["stage"],
                "enqueued_unpicked_ms": g["ready_ms"],
            }
            for g in top
        ],
    }


def network(trace):
    cols = trace["link_chunk_columns"]
    direction = cols.index("direction")
    start, end = cols.index("start"), cols.index("end")
    return {
        name: {
            **trace["link"][name],
            "actual_chunk_hold_ms": stats(c[end] - c[start] for c in trace["link_chunks"] if c[direction] == name),
        }
        for name in ("upload", "download")
    }


def longest_itl(trace, layout, raw):
    actions = trace["actions"]
    requests = trace["requests"]
    gaps = (
        (b - a, rid, j)
        for rid, r in enumerate(requests)
        for j, (a, b) in enumerate(zip(r["received"], r["received"][1:]), start=1)
    )
    itl, rid, token_index = max(gaps, key=lambda item: item[0])
    r = requests[rid]
    emitting = [(i, s) for i, s in enumerate(r["steps"]) if s["emit"]]
    step_index, s = emitting[token_index]
    stage = actions[s["actions"][0]]["stage"]
    cuts = trace["cuts"]
    cut_index = cuts.index(r["cut"])
    lo, hi = s["enqueued"], s["pick"]
    window = [a for a in actions if lo <= a["freeze"] < hi]
    selected = [a for a in window if a["stage"] == stage]
    pool = [
        (q["id"], i, u)
        for q in requests
        if q["cut"] == r["cut"]
        for i, u in enumerate(q["steps"])
        if u["enqueued"] <= hi and u["pick"] >= lo
    ]
    # FCFS is ordered by the event's calibrated ready timestamp. The host
    # enqueue order breaks ties. A raw waiting_head overrides a tie or a
    # candidate whose insertion order cannot be recovered from timestamps.
    pool.sort(key=lambda row: (row[2]["ready"], row[2]["enqueued"]))
    limits = layout["tokens"] if layout else None
    decode_limits = (layout.get("decode_tokens") or limits) if layout else None
    seqs = layout["sequences"] if layout else None
    cases, examples = {}, []
    verified = disagreements = nonfit = full_prefill = full_prefill_with_inherited = 0
    raw_reasons, also, sizes, inherited_cap, post_cap = Counter(), Counter(), [], [], []
    raw_plans = raw.get("plans", {}) if raw else {}
    for a in selected:
        t = a["freeze"]
        candidates = [(name, i, u) for name, i, u in pool if u["enqueued"] <= t < u["pick"]]
        head = candidates[0] if candidates else None
        raw_plan = raw_plans.get((a["cycle"], cut_index))
        recorded = None
        if raw_plan is not None:
            actual, recorded = raw_plan
            expected = raw["wire_to_name"][actual] if actual is not None else None
            if expected != (head[0] if head else None):
                disagreements += 1
            head = next((q for q in candidates if q[0] == expected), None) if expected is not None else None
            require(head is not None or expected is None, "raw queue head missing from the request timeline")
            verified += 1
            if recorded:
                raw_reasons[f"{recorded['reason']}@{recorded['stage']}"] += 1
        if head is None:
            continue
        name, i, u = head
        n = a["inherited"]
        inh = sum(requests[q]["steps"][j]["count"] for q, j in a["members"][:n])
        occupied = a["tokens"]
        pure_decode = a.get("phase") == u["phase"] == "decode"
        candidate_limits = decode_limits if pure_decode else limits
        suffix_limits = limits if a.get("protected_prefill") else candidate_limits
        remain_inh = candidate_limits[cut_index] - inh if limits else None
        remain = candidate_limits[cut_index] - occupied if limits else None
        flags = []
        if limits:
            if u["count"] > remain:
                nonfit += 1
                flags.append("local_token_limit")
            if len(a["members"]) + 1 > seqs[cut_index]:
                flags.append("local_sequence_limit")
            if stage != "B" and occupied + u["count"] + a["reserved_tokens"] > suffix_limits[-1]:
                flags.append("B_token_reservation")
            for downstream in range(cut_index + 1, len(limits)):
                target_limits = suffix_limits if downstream == len(limits) - 1 else candidate_limits
                if occupied + u["count"] > target_limits[downstream]:
                    flags.append(f"downstream_token_limit_at_cut_{cuts[downstream]}")
                if len(a["members"]) + 1 > seqs[downstream]:
                    flags.append(f"downstream_sequence_limit_at_cut_{cuts[downstream]}")
            if u["phase"] == "prefill" and u["count"] == limits[cut_index]:
                full_prefill += 1
                full_prefill_with_inherited += inh > 0
            inherited_cap.append(remain_inh)
            post_cap.append(remain)
        sizes.append(u["count"])
        also.update(flags)
        item = cases.setdefault(
            (name, i),
            {
                "request_id": name,
                "step_index": i,
                "phase": u["phase"],
                "tokens": u["count"],
                "decisions": 0,
                "spare_after_inherited": [],
                "spare_after_selection": [],
                "first_freeze_ms": t,
            },
        )
        item["decisions"] += 1
        item["last_freeze_ms"] = t
        if remain is not None:
            item["spare_after_inherited"].append(remain_inh)
            item["spare_after_selection"].append(remain)
        if item["decisions"] == 1:
            examples.append(
                {
                    "cycle": a["cycle"],
                    "freeze_ms": t,
                    "head_request": name,
                    "head_step": i,
                    "head_phase": u["phase"],
                    "head_tokens": u["count"],
                    "inherited_members": n,
                    "inherited_tokens": inh,
                    "new_tokens": occupied - inh,
                    "remaining_tokens_after_inherited": remain_inh,
                    "remaining_tokens_after_selection": remain,
                    "numeric_limits_exceeded_if_head_added": flags,
                    "recorded_block": recorded,
                }
            )
    for item in cases.values():
        for key in ("spare_after_inherited", "spare_after_selection"):
            vals = item.pop(key)
            item[key + "_minmax"] = [min(vals), max(vals)] if vals else None
    first, last = actions[s["actions"][0]], actions[s["actions"][-1]]
    points = [
        ("previous_received", r["received"][token_index - 1]),
        ("prefix_queue", s["prefix_queue"]),
        ("prefix_start", s["prefix_start"]),
        ("prefix_end", s["prefix_end"]),
        ("upload", s["upload"]),
        ("ingress", s["ingress"]),
        ("enqueued", lo),
        ("pick", hi),
        ("first_device", first["start"]),
        ("B_end", last["end"]),
        ("egress", s["egress"]),
        ("tail_queue", s["tail_queue"]),
        ("tail_start", s["tail_start"]),
        ("tail_end", s["tail_end"]),
        ("received", r["received"][token_index]),
    ]
    return {
        "request_id": r["id"],
        "cut": r["cut"],
        "step_index": step_index,
        "from_output_1based": token_index,
        "to_output_1based": token_index + 1,
        "client_start_ms": points[0][1],
        "client_end_ms": points[-1][1],
        "itl_ms": itl,
        "enqueued_ms": lo,
        "pick_ms": hi,
        "entry_wait_ms": hi - lo,
        "stage": stage,
        "stage_token_limit": limits[cut_index] if limits else None,
        "stage_decode_token_limit": decode_limits[cut_index] if limits else None,
        "stage_sequence_limit": seqs[cut_index] if seqs else None,
        "cloud_actions_during_wait": dict(Counter(a["stage"] for a in window)),
        "stage_decisions": len(selected),
        "decisions_with_postselection_head": len(sizes),
        "full_size_prefill_as_postpick_head": full_prefill if limits else None,
        "full_size_prefill_as_postpick_head_with_inherited_tokens": full_prefill_with_inherited if limits else None,
        "nonfit_if_added": nonfit if limits else None,
        "numeric_limits_exceeded_if_head_added": dict(also) if limits else None,
        "spare_tokens_after_inherited": stats(inherited_cap),
        "spare_tokens_after_selection": stats(post_cap),
        "head_cases": sorted(cases.values(), key=lambda item: -item["decisions"]),
        "representative_decisions": examples,
        "recorded_block_reasons": dict(raw_reasons) if verified else None,
        "decisions_verified_against_raw_waiting_head": verified,
        "timestamp_vs_raw_head_disagreements": disagreements if verified else None,
        "path_consecutive_ms": {a + "_to_" + b: y - x for (a, x), (b, y) in zip(points, points[1:])},
    }


def split_diagnostics(trace, layout):
    rtt_labels = ["upload", "ingress", "enqueued", "pick", "first", "b_end", "egress", "tail_queue"]
    components = [*zip(rtt_labels, rtt_labels[1:]), ("upload", "tail_queue")]
    edge_intervals = [
        ("prefix_queue", "prefix_start"),
        ("prefix_start", "prefix_end"),
        ("tail_queue", "tail_start"),
        ("tail_start", "tail_end"),
    ]
    session_intervals = [
        ("edge_received", "edge_kv_admitted"),
        ("edge_kv_admitted", "cloud_open"),
        ("cloud_open", "cloud_admitted"),
        ("cloud_admitted", "edge_session_accepted"),
    ]
    phase_times = defaultdict(lambda: defaultdict(list))
    cut_times = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    session_times = defaultdict(lambda: defaultdict(list))
    inflight, sessions, witness = defaultdict(list), [], []
    edge_lane = defaultdict(list)
    for r in trace["requests"]:
        cut = str(r["cut"])
        session = r["session"]
        for left, right in session_intervals:
            if session.get(left) is not None and session.get(right) is not None:
                for group in ("all", cut):
                    session_times[group][left + "_to_" + right].append(session[right] - session[left])
        for step in r["steps"]:
            phase = step["phase"]
            refs = step["actions"]
            obs = {**step, "first": trace["actions"][refs[0]]["start"], "b_end": trace["actions"][refs[-1]]["end"]}
            require(0 <= obs["ingress"] - obs["upload"], "negative upload-to-ingress time")
            inflight[cut].append((obs["upload"], obs["ingress"]))
            for side in ("prefix", "tail"):
                edge_lane[side].append((obs[side + "_start"], obs[side + "_end"]))
            for a, b in components + edge_intervals:
                phase_times[phase][a + "_to_" + b].append(obs[b] - obs[a])
            for a, b in (("enqueued", "pick"), ("ready", "first"), ("upload", "ingress")):
                cut_times[cut][phase][a + "_to_" + b].append(obs[b] - obs[a])
        # Both endpoints are inside the actual reservation. The ledger's
        # release timestamp is not exported so this yields a lower bound.
        admitted = session.get("edge_kv_admitted")
        sent = r["token_sent"][-1]
        if admitted is not None and sent is not None:
            sessions.append((admitted, sent))
        witness.append((r["steps"][0]["prefix_start"], r["steps"][-1]["tail_end"]))
    freeze = [a["freeze"] for a in trace["actions"] if a["stage"] == "B" and a["phase"] == "decode"]
    times = [row[0] for row in trace["queue"]]
    snapshots = [
        [0] * len(trace["cuts"]) if (i := bisect_right(times, t) - 1) < 0 else trace["queue"][i][1:] for t in freeze
    ]
    up, queued = {}, {}
    for i, cut in enumerate(trace["cuts"]):
        up[str(cut)] = intervals_at(inflight[str(cut)], freeze)
        queued[str(cut)] = [row[i] for row in snapshots]
    up["all"] = list(map(sum, zip(*up.values())))
    queued["all"] = [sum(row) for row in snapshots]
    all_intervals = [span for v in inflight.values() for span in v]
    kv = {
        "by_cut_ms": {c: {k: stats(v) for k, v in group.items()} for c, group in session_times.items()},
        "edge_admission_to_final_token_send_peak_lower_bound": peak(sessions),
        "first_prefix_start_to_last_tail_end_peak_lower_bound": peak(witness),
        "measured_release_timestamps": False,
    }
    wait_key = "edge_received_to_edge_kv_admitted"
    all_waits = session_times.get("all", {}).get(wait_key, [])
    kv["edge_wait_over_100ms"] = sum(v > 100 for v in all_waits) if all_waits else None
    kv["edge_wait_over_1s"] = sum(v > 1000 for v in all_waits) if all_waits else None
    if layout:
        requests = trace["requests"]
        claims = [math.ceil((r["prompt"] + len(r["tokens"]) - 1) / layout["block_size"]) for r in requests]
        kv["kv_claim_pages_per_session_histogram"] = dict(sorted(Counter(claims).items()))
        kv["allocatable_pages_per_layer"] = layout["blocks"] - 1
        if len(set(claims)) == 1:
            limit = (layout["blocks"] - 1) // claims[0]
            kv["shared_last_layer_theoretical_session_limit"] = limit
            if len(all_waits) == len(requests) and len(requests) > limit:
                ordered = sorted(requests, key=lambda r: r["submitted"])
                kv["arrival_order_cohorts"] = {}
                for label, group in (("first_up_to_limit", ordered[:limit]), ("later", ordered[limit:])):
                    kv["arrival_order_cohorts"][label] = {
                        "requests": len(group),
                        "edge_kv_wait_ms": stats(
                            r["session"]["edge_kv_admitted"] - r["session"]["edge_received"] for r in group
                        ),
                        "client_ttft_ms": stats(r["received"][0] - r["submitted"] for r in group),
                        "edge_kv_admitted_to_client_first_token_ms": stats(
                            r["received"][0] - r["session"]["edge_kv_admitted"] for r in group
                        ),
                    }
    # The edge RPC worker is serial and timestamps are host-side. Combine its
    # intervals with cloud TP envelopes solely to estimate temporal overlap.
    edge_spans = edge_lane["prefix"] + edge_lane["tail"]
    cloud_spans = [(a["start"], a["end"]) for a in trace["actions"]]
    edge_union, cloud_union = merged_time(edge_spans), merged_time(cloud_spans)
    overlap = edge_union + cloud_union - merged_time(edge_spans + cloud_spans)
    return {
        "step_path_ms": {p: {k: stats(v) for k, v in group.items()} for p, group in phase_times.items()},
        "entry_waits_ms": {
            c: {p: {k: stats(v) for k, v in group.items()} for p, group in groups.items()}
            for c, groups in cut_times.items()
        },
        "kv": kv,
        "at_pure_decode_b_freeze": {
            "observations": len(freeze),
            "edge_marked_upload_before_cloud_ingress": {c: sampled_count(v) for c, v in up.items()},
            "cloud_enqueued_unpicked_after_same_timestamp": {c: sampled_count(v) for c, v in queued.items()},
        },
        "edge_marked_upload_before_cloud_ingress_peak": peak(all_intervals),
        "edge_host_worker": {
            "prefix_rpc_sum_ms": sum(b - a for a, b in edge_lane["prefix"]),
            "tail_rpc_sum_ms": sum(b - a for a, b in edge_lane["tail"]),
            "prefix_rpc_union_ms": merged_time(edge_lane["prefix"]),
            "tail_rpc_union_ms": merged_time(edge_lane["tail"]),
            "rpc_union_ms": edge_union,
            "concurrent_with_cloud_tp_union_ms": overlap,
            "outside_cloud_tp_union_ms": edge_union - overlap,
        },
    }


def raw_scores(file):
    result = json.load(file)
    return {
        "trace_sha256": result["trace_sha256"],
        "backend": result["backend"],
        "wire_to_name": {r["wire_id"]: r["request"] for r in result["requests"]},
        "rows": {
            r["request"]: (r["expected_integer"], r["first_integer"], r["tokens"], r["text"])
            for r in result["requests"]
        },
    }


def raw_heads(file):
    decisions = {}
    for line in file:
        row = json.loads(line)
        if row["kind"] == "plan" and "waiting_head" in row:
            a = row["action"]
            decisions[a["cycle"], a["stage"]] = (row["waiting_head"], row.get("blocked_by"))
    return decisions


def first_text_difference(a, b):
    index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return {
        "first_different_character_1based": index + 1,
        "common_preceding_text": a[max(0, index - 16) : index],
        "split_continuation": a[index : index + 24],
        "native_continuation": b[index : index + 24],
    }


def score_sources(raw_root, raw_archive):
    scores, plans = {}, {}
    if raw_root:
        for condition in CONDITIONS:
            for backend in ("fixed-ab", "native"):
                path = raw_root / "trials" / backend / (condition + "-r1") / "result.json"
                with path.open("rb") as f:
                    scores[condition, backend] = raw_scores(f)
                if backend == "fixed-ab" and path.with_name("cloud.jsonl").is_file():
                    with path.with_name("cloud.jsonl").open("rb") as f:
                        plans[condition] = raw_heads(f)
    elif raw_archive:
        with tarfile.open(raw_archive, "r|*") as tar:
            for m in tar:
                parts = Path(m.name).as_posix().split("/")
                if len(parts) < 4 or parts[-4] != "trials" or parts[-1] not in ("result.json", "cloud.jsonl"):
                    continue
                b, trial = parts[-3:-1]
                if b not in ("fixed-ab", "native") or trial not in [c + "-r1" for c in CONDITIONS]:
                    continue
                if parts[-1] == "result.json":
                    scores[trial[:-3], b] = raw_scores(tar.extractfile(m))
                elif b == "fixed-ab":
                    plans[trial[:-3]] = raw_heads(tar.extractfile(m))
    if raw_root or raw_archive:
        require(len(scores) == 2 * len(CONDITIONS), "no complete set of original scored result.json files")
    for c, decisions in plans.items():
        scores[c, "fixed-ab"]["plans"] = decisions
    return scores


def compare_outputs(split, native, condition, scores):
    nat = {r["id"]: r for r in native["requests"]}
    split_names = [r["id"] for r in split["requests"]]
    require(
        len(nat) == len(native["requests"]) and len(set(split_names)) == len(split_names),
        "duplicate request ID in paired timeline",
    )
    require(set(nat) == set(split_names), "request IDs differ between backends")
    details, matched, count, first_diff_hist = [], 0, 0, Counter()
    correct = Counter()
    cuts = defaultdict(Counter)
    if scores:
        for t in (split, native):
            raw = scores[condition, t["backend"]]
            require(
                raw["trace_sha256"] == t["trace_sha256"] and raw["backend"] == t["backend"],
                "semantic scoring file belongs to a different replay",
            )
            require(set(raw["rows"]) == set(nat), "semantic scoring requests do not match timeline")
    for r in split["requests"]:
        n = nat[r["id"]]
        require(
            r["cut"] == n["cut"] and r["prompt"] == n["prompt"] and len(r["tokens"]) == len(n["tokens"]),
            "unmatched workload for " + r["id"],
        )
        # The same byte-identical arrival trace supplies prompt IDs and deadlines.
        a, b = r["tokens"], n["tokens"]
        equal = sum(i == j for i, j in zip(a, b, strict=True))
        bad = next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)
        item = {
            "id": r["id"],
            "cut": r["cut"],
            "matching_positions": equal,
            "first_different_output_1based": None if bad is None else bad + 1,
        }
        if bad is not None:
            first_diff_hist[bad + 1] += 1
            item.update(split_token_id=a[bad], native_token_id=b[bad])
        if scores:
            exp, x, split_ids, split_text = scores[condition, "fixed-ab"]["rows"][r["id"]]
            expected, y, native_ids, native_text = scores[condition, "native"]["rows"][r["id"]]
            require(exp == expected, "different task key between runs")
            require(a == split_ids and b == native_ids, "scoring and timeline token IDs differ")
            item.update(
                expected_integer=exp,
                split_first_integer=x,
                native_first_integer=y,
                same_decoded_text=split_text == native_text,
            )
            if split_text != native_text:
                item["text_difference"] = first_text_difference(split_text, native_text)
            both_parsed = x is not None and y is not None
            correct.update(
                {
                    "split_correct": x == exp,
                    "native_correct": y == exp,
                    "both_parsed": both_parsed,
                    "both_unparsed": x is None and y is None,
                    "same_parsed_first_integer": both_parsed and x == y,
                    "same_exact_decoded_text": split_text == native_text,
                }
            )
        cuts[str(r["cut"])].update(
            {"requests": 1, "matching_requests": bad is None, "compared_positions": len(a), "matching_positions": equal}
        )
        matched += equal
        count += len(a)
        details.append(item)
    return {
        "requests": len(nat),
        "matching_requests": len(nat) - sum(first_diff_hist.values()),
        "compared_positions": count,
        "matching_positions": matched,
        "first_difference_histogram_1based": dict(sorted(first_diff_hist.items())),
        "next_integer_scores": dict(correct) if scores else None,
        "by_cut": dict(cuts),
        "per_request": details,
    }


def load_run(path, backend):
    if not path.is_file():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        trace = json.load(stream)
    require(
        trace["schema"] == 1 and trace["time_unit"] == "ms" and trace["backend"] == backend, "unexpected trace schema"
    )
    cols = trace["step_columns"]
    for r in trace["requests"]:
        r["steps"] = [dict(zip(cols, values, strict=True)) for values in r["steps"]]
    return trace


def backend_summary(trace):
    workload = workload_and_latency(trace)
    return {
        "workload_and_client": workload,
        "stages": stage_statistics(trace),
        "client_output_tokens_per_s": workload["all"]["output_tokens"] * 1000 / trace["duration_ms"],
        "cloud_time": bubbles(trace),
        "relay": network(trace),
    }


def process(source, reference, design, scores):
    report = {}
    layout = design.get("layout")
    for condition in CONDITIONS:
        name = condition + "-r1"
        split, native = (load_run(source / f"{b}-{name}.json", b) for b in ("fixed-ab", "native"))
        require(split["trial"] == native["trial"] == name and split["tp"] == native["tp"] == 4, "different TP or trial")
        require(
            split["trace_sha256"] == native["trace_sha256"] and split["cuts"] == native["cuts"],
            "different traces or cuts",
        )
        for t in (split, native):
            require(
                Counter(r["cut"] for r in t["requests"]) == {c: 16 for c in (2, 4, 6, 8)},
                "unbalanced four-edge workload",
            )
            for field, measure in (
                ("input_tokens_per_request", lambda r: r["prompt"]),
                ("output_tokens_per_request", lambda r: len(r["tokens"])),
            ):
                if design.get(field) is not None:
                    require(all(measure(r) == design[field] for r in t["requests"]), "trace violates " + field)
        old = reference["conditions"][condition]
        stages = reference["layers_per_cloud_action"]
        detail = {b: backend_summary(t) for b, t in (("split", split), ("native", native))}
        l, r = detail["split"], detail["native"]
        l.update(split_diagnostics(split, layout))
        l["longest_itl"] = longest_itl(split, layout, scores.get((condition, "fixed-ab")))
        cloud, nat = l["cloud_time"]["meter_ms"], r["cloud_time"]["meter_ms"]
        b = l["stages"]["B"]["all"]
        b_time = b["ms"]
        native_n = r["stages"]["forward"]["all"]["calls"]
        native_time = nat / native_n
        newratio = cloud / nat
        calls = {s: v["all"]["calls"] for s, v in l["stages"].items()}
        positions = {s: v["all"]["token_positions"] for s, v in l["stages"].items()}
        old_ratio = old["ratio"]
        finding = (
            f"40 请求/秒，单向 {condition.split('-d')[1]} ms，短请求为 {old_ratio:.2f} 倍，"
            f"本轮为 {newratio:.2f} 倍。分段 A 合计 {(cloud - b_time) / 1000:.3f} s，"
            f"B 共 {b['calls']} 次、每次平均 {b['ms_per_call']:.2f} ms，合计 {b_time / 1000:.3f} s。"
            f"原生共 {native_n} 批、每批平均 {native_time:.2f} ms。"
        )
        report[condition] = {
            "finding_zh": finding,
            "trace_sha256": split["trace_sha256"],
            "old_short_prompt_three_round_ratio": old_ratio,
            "ratio": newratio,
            "extra_cloud_ms": cloud - nat,
            "b_over_native": b_time / nat,
            "a_over_native": (cloud - b_time) / nat,
            "b_calls_per_native_batch": b["calls"] / native_n,
            "b_ms_per_call_over_native_ms_per_batch": b["ms_per_call"] / native_time,
            "cloud_transformer_layer_calls": {
                "split": sum(calls[s] * depth for s, depth in stages.items()),
                "native": native_n * reference["model_layers"],
            },
            "cloud_transformer_layer_positions": {
                "split": sum(positions[s] * depth for s, depth in stages.items()),
                "native": r["stages"]["forward"]["all"]["token_positions"] * reference["model_layers"],
            },
            "output_comparison": compare_outputs(split, native, condition, scores),
            **detail,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path, help="directory with four .json or .json.gz files from trace_export.py")
    parser.add_argument("--reference", type=Path, default=HERE / "previous-analysis.json")
    parser.add_argument("--design", type=Path, help="the effective design.json for this replay")
    score_source = parser.add_mutually_exclusive_group()
    score_source.add_argument(
        "--raw-root", type=Path, help="root with trials/{backend}/{trial}/result.json for next-integer scores"
    )
    score_source.add_argument(
        "--raw-archive", type=Path, help="tar archive containing the four scored result.json files"
    )
    parser.add_argument("--output", type=Path, default=HERE / "current-analysis.json")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_bytes())
    require(reference["model_layers"] == 28, "unexpected reference backbone")
    design_path = args.design or next(
        (p for p in (args.trace_dir / "design.json", args.trace_dir.parent / "design.json") if p.is_file()), None
    )
    design = json.loads(design_path.read_bytes()) if design_path else {}
    scores = score_sources(args.raw_root, args.raw_archive)
    conditions = process(args.trace_dir, reference, design, scores)
    report = {
        "schema": 1,
        "repeat": 1,
        "time_unit": "ms",
        "design_filename": design_path.name if design_path else None,
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "definitions": {
            "compute": "TP4 group envelopes, one per split action or separately per native forward/sample. Shared actions count once. Native batch counts use forward records.",
            "edge_service": "Prefix and tail RPCs on the serial edge executor use host-side start/end stamps. Their service intervals contain dispatch, execution and copies. Overlap with cloud device envelopes means simultaneity only.",
            "gap": "First-to-last device region gaps are the complement of the union of recorded TP envelopes. Other streams and host work may overlap. Top gaps and leading/trailing values use the client observation window. Concurrent evidence fields need not be disjoint.",
            "delays": "The link is measured per TCP chunk at proxy read→write. Per-step upload→ingress spans edge send initiation through cloud application receive/validation and includes transport, socket and application queueing. The step's end-to-end round trip is upload→tail_queue. Means over the same paired step population are additive; quantiles are not.",
            "kv": "Session releases are not logged. Concurrency based on edge KV admission→final token sent, or first prefix work→final tail completion, is a lower bound on simultaneous reservations. The theoretical bound uses actual configured spare pages and full-session page claims on the shared last layer.",
            "b_freeze": "All phase units from the same trial that were marked for upload on the edge but not yet marked ingress at the cloud when a pure decode B froze. Ready-unpicked is counted after all enqueue/pick events at the same timestamp. A waiting unit can have eligibility constraints.",
            "longest_itl": "Pick the largest adjacent client token interval, then inspect the unit's [enqueue, first-pick) interval. For every freeze of its entry stage in that window, report the next unselected FCFS head in ready timestamp order. Raw cloud plans, when provided, directly identify the head and the first rejection reason. Several numerical limits may fail simultaneously; counts for these limits can overlap. Numeric checks use the actual inherited and newly admitted tokens. A signed previous receive to next prefix offset permits client/edge overlap.",
            "accuracy": "Each request is paired by stable request name and matching arrival-trace SHA-256. First mismatch positions are 1-based and matching positions cover the entire output. Parsed task scores require the original client result JSON; token mismatch alone does not establish semantic disagreement.",
            "comparison": "The earlier short-prompt number is a ratio of three round means. Each 128/128 condition here is one measured paired round. Stage call counts times depths are logical layer invocations, not kernel or FLOP counts.",
        },
        "conditions": conditions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(report, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            f.write("\n")
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(args.output)
    for c in conditions.values():
        print(c["finding_zh"])


if __name__ == "__main__":
    main()
