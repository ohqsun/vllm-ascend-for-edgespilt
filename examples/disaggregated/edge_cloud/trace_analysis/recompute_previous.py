# SPDX-License-Identifier: Apache-2.0
"""Recompute the short-prompt attribution from the original, matched TP4 events.

Run with stock Python 3.11+ from any directory. The legacy experiment directory
and the output path can be overridden with the two positional arguments.
"""

import argparse
import hashlib
import json
import math
import tarfile
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
STAGES = {"A1": 2, "A2": 2, "A3": 2, "B": 19}
NS_PER_MS = 1_000_000


def quantile95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1] if values else 0


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def intersect_length(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def distribution(window, client, ranks, error_ns, queues=None):
    """Keep the published additive meter separate from temporal coverage."""
    window.sort()
    first, last, previous = window[0]
    holes = []
    boundaries = Counter()
    for start, end, label in window[1:]:
        if start > last:
            holes.append((last, start))
            boundaries[f"{previous}->{label}"] += start - last
        if end > last:
            last, previous = end, label
    combined = merge((a, b) for a, b, _ in window)
    union = sum(b - a for a, b in combined)
    total = sum(b - a for a, b, _ in window)
    gap = sum(b - a for a, b in holes)
    assert union + gap == last - first
    client_union = intersect_length(combined, [client])
    any_rank = sum(b - a for a, b in merge(ranks))
    row = {
        "first_to_last_cloud_ms": (last - first) / NS_PER_MS,
        "summed_region_ms": total / NS_PER_MS,
        "union_region_ms": union / NS_PER_MS,
        "summed_minus_union_ms": (total - union) / NS_PER_MS,
        "union_minus_any_individual_rank_region_ms": (union - any_rank) / NS_PER_MS,
        "inter_region_gap_ms": gap / NS_PER_MS,
        "gaps_above_1ms_ms": sum(b - a for a, b in holes if b - a > NS_PER_MS) / NS_PER_MS,
        "gaps_below_twice_max_anchor_error_ms": sum(b - a for a, b in holes if b - a <= 2 * error_ns) / NS_PER_MS,
        "max_gap_ms": max((b - a for a, b in holes), default=0) / NS_PER_MS,
        "max_anchor_error_us": error_ns / 1000,
        "client_window_ms": (client[1] - client[0]) / NS_PER_MS,
        "client_window_outside_cloud_union_ms": (client[1] - client[0] - client_union) / NS_PER_MS,
        "cloud_union_outside_client_window_ms": (union - client_union) / NS_PER_MS,
        "gap_by_adjacent_phase_ms": {k: v / NS_PER_MS for k, v in sorted(boundaries.items())},
    }
    if queues is not None:
        waiting = intersect_length(holes, merge(queues))
        row["gap_with_any_enqueued_unpicked_unit_ms"] = waiting / NS_PER_MS
        row["gap_without_enqueued_unpicked_unit_ms"] = (gap - waiting) / NS_PER_MS
    return row


def req_id(raw):
    return raw.removeprefix("cmpl-").split("-", 1)[0]


def client_window(run):
    rows = run["requests"]
    return min(r["submitted_ns"] for r in rows), max(r["received_ns"][-1] for r in rows)


def request_paths(events, edge_times):
    paths = defaultdict(dict)
    b_picks = []

    def path(unit):
        return paths[unit["request"], unit["step"]]

    for row in events:
        kind = row["kind"]
        if kind in ("ingress", "ready", "egress"):
            u = row["unit"]
            p = path(u)
            p[kind] = row[{"ingress": "received_ns", "ready": "enq_ns", "egress": "sent_ns"}[kind]]
            p.update(entry=u["entry"], phase=u["phase"])
        elif kind in ("plan", "completed"):
            a = row["action"]
            for u in a["members"][a["inherited"] :]:
                if kind == "plan":
                    path(u)["pick"] = row["pick_ns"]
                else:
                    path(u)["first"] = row["s_ns"]
            if a["stage"] == 3:
                if kind == "completed":
                    for u in a["members"]:
                        path(u)["b_end"] = row["e_ns"]
                elif all(u["phase"] == "decode" for u in a["members"]):
                    b_picks.append(row["pick_ns"])
    timeline = ["upload", "ingress", "ready", "pick", "first", "b_end", "egress", "tail_queue"]
    portions = defaultdict(list)
    inflight = defaultdict(list)
    for key, p in paths.items():
        p.update(edge_times[key])
        inflight[p["entry"]].append((p["upload"], p["ingress"]))
        if p["phase"] == "decode":
            for a, b in zip(timeline, timeline[1:]):
                portions[f"{a}_to_{b}"].append((p[b] - p[a]) / NS_PER_MS)
            portions["round_trip"].append((p["tail_queue"] - p["upload"]) / NS_PER_MS)
    # Count all prefill and decode work already marked for upload on the edge
    # but not yet observed at cloud ingress, at each pure-decode B decision.
    backlog = [0] * len(b_picks)
    at_freeze = {}
    for cut, spans in sorted(inflight.items()):
        assert all(a <= b for a, b in spans)
        starts, ends = sorted(a for a, _ in spans), sorted(b for _, b in spans)
        counts = [bisect_right(starts, t) - bisect_right(ends, t) for t in b_picks]
        backlog = [x + y for x, y in zip(backlog, counts, strict=True)]
        at_freeze[str(2 + 2 * cut)] = counts
    at_freeze["all"] = backlog
    return portions, at_freeze


def sample_summary(values):
    values = sorted(values)
    return {
        "count": len(values),
        "mean": mean(values),
        "p50": values[math.ceil(0.5 * len(values)) - 1],
        "p95": quantile95(values),
        "max": values[-1],
    }


def split_actions(events, client):
    stages = defaultdict(list)
    enqueued, plans = {}, {}
    waits, group_intervals, rank_intervals = [], [], []
    error = 0
    for row in events:
        kind = row["kind"]
        if kind == "ready":
            u = row["unit"]
            enqueued[u["request"], u["step"]] = row["enq_ns"]
        if kind not in ("plan", "completed"):
            continue
        a = row["action"]
        index = a["stage"]
        members = a["members"]
        key = (a["cycle"], index)
        if kind == "plan":
            plans[key] = row
            for u in members[a["inherited"] :]:
                waits.append((enqueued.pop((u["request"], u["step"])), row["pick_ns"]))
            continue
        name = list(STAGES)[index]
        ranks = row["ranks"]
        start, end = min(r["s_ns"] for r in ranks), max(r["e_ns"] for r in ranks)
        assert (start, end) == (row["s_ns"], row["e_ns"]) and len(ranks) == 4
        assert math.isclose((end - start) / NS_PER_MS, row["npu_ms"])
        group_intervals.append((start, end, name))
        rank_intervals.extend((r["s_ns"], r["e_ns"]) for r in ranks)
        error = max(error, *(r["clock_error_ns"] for r in ranks))
        phases = {u["phase"] for u in members}
        plan = plans.pop(key)
        stages[name].append(
            {
                "phase": next(iter(phases)) if len(phases) == 1 else "mixed",
                "members": len(members),
                "positions": sum(u["count"] for u in members),
                "ms": row["npu_ms"],
                "inherited": a["inherited"],
                "rank_max_layout_ms": max(r["layout_ms"] for r in ranks),
                "added": len(members) - a["inherited"],
                "head_waiting": bool(plan["waiting_head"]),
                "blocked": plan.get("blocked_by", {}).get("reason"),
            }
        )
    assert not plans and not enqueued
    return stages, distribution(group_intervals, client, rank_intervals, error, waits)


def native_actions(records, run):
    batches = defaultdict(dict)
    for row in records:
        if row["kind"] == "native_batch":
            part = batches[row["batch"]]
            assert row["rank"] not in part
            part[row["rank"]] = row
    lengths = {r["wire_id"]: r["prompt_tokens"] for r in run["requests"]}
    processed = Counter()
    actions, intervals, ranks = [], [], []
    error = 0
    for _, parts in sorted(batches.items()):
        assert set(parts) == set(range(4))
        positions = {req_id(k): v for k, v in parts[0]["scheduled_tokens"].items()}
        assert all(parts[i]["scheduled_tokens"] == parts[0]["scheduled_tokens"] for i in parts)
        pf = sum(min(n, max(0, lengths[r] - processed[r])) for r, n in positions.items())
        n = sum(positions.values())
        phases = "prefill" if pf == n else "decode" if pf == 0 else "mixed"
        action = {"phase": phases, "members": len(positions), "positions": n}
        for phase in ("forward", "sample"):
            spans = [(r[phase + "_start"], r[phase + "_end"]) for r in parts.values()]
            start, end = min(s for s, _ in spans), max(e for _, e in spans)
            intervals.append((start, end, phase))
            ranks.extend(spans)
            action[phase + "_ms"] = (end - start) / NS_PER_MS
        action["ms"] = action["forward_ms"] + action["sample_ms"]
        actions.append(action)
        error = max(error, *(r["clock_error_ns"] for r in parts.values()))
        processed.update(positions)
    assert all(processed[r["wire_id"]] == r["prompt_tokens"] + len(r["tokens"]) - 1 for r in run["requests"])
    return actions, distribution(intervals, client_window(run), ranks, error)


def summarize_calls(actions, repeats, split):
    decode = [a for a in actions if a["phase"] == "decode"]
    row = {
        "calls_per_trace": len(actions) / repeats,
        "ms_per_trace": sum(a["ms"] for a in actions) / repeats,
        "ms_per_call": mean(a["ms"] for a in actions),
        "mean_sequences": mean(a["members"] for a in actions),
        "positions_per_trace": sum(a["positions"] for a in actions) / repeats,
        "mean_token_positions": mean(a["positions"] for a in actions),
        "pure_decode_calls_all_repeats": len(decode),
        "pure_decode_mean_sequences": mean(a["members"] for a in decode),
        "pure_decode_singletons_all_repeats": sum(a["members"] == 1 for a in decode),
        "pure_decode_max_sequences": max(a["members"] for a in decode),
        "phase_ms_per_trace": {
            p: sum(a["ms"] for a in actions if a["phase"] == p) / repeats for p in ("prefill", "decode", "mixed")
        },
    }
    if split:
        row.update(
            sum_of_rank_max_layout_ms_per_trace=sum(a["rank_max_layout_ms"] for a in actions) / repeats,
            rank_max_layout_p95_ms=quantile95([a["rank_max_layout_ms"] for a in actions]),
            pure_decode_calls_leaving_entry_head_all_repeats=sum(a["head_waiting"] for a in decode),
            pure_decode_frozen_both_inherited_and_new=sum(bool(a["inherited"] and a["added"]) for a in decode),
            blocked_reasons_all_repeats=dict(Counter(a["blocked"] for a in actions if a["blocked"])),
        )
    else:
        row.update({p + "_ms_per_trace": sum(a[p + "_ms"] for a in actions) / repeats for p in ("forward", "sample")})
    return row


def load_archive(path):
    runs = defaultdict(dict)
    edge_times = defaultdict(dict)
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            if member.name == "edge.jsonl":
                for line in tar.extractfile(member):
                    e = json.loads(line)
                    if e["kind"] in ("upload", "tail_queue"):
                        u = e["unit"]
                        edge_times[u["request"], u["step"]][e["kind"]] = e["ns"]
                continue
            parts = member.name.split("/")
            if len(parts) != 4 or parts[0] != "trials" or parts[2].endswith("-r0") or parts[3] == "link.json":
                continue
            file = tar.extractfile(member)
            runs[tuple(parts[1:3])][parts[3]] = (
                json.load(file) if parts[3] == "result.json" else [json.loads(s) for s in file]
            )
    return runs, edge_times


def analyze(directory):
    ref = json.loads((directory / "summary.json").read_bytes())
    decode_ref = json.loads((directory / "decode-batches.json").read_bytes())
    source = directory / "raw-trials.tar.gz"
    runs, edge_times = load_archive(source)
    repeats = ref["design"]["repeats"]
    report = {
        "dataset": directory.name,
        "archive_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "model_layers": 28,
        "layers_per_cloud_action": STAGES,
        "repeats": repeats,
        "counts": "Each condition is three measured rounds of 64 requests. Per-trace values are arithmetic means.",
        "timing": "Split uses one TP4 envelope per stage. Native uses one envelope each for forward and sample per batch. Sum matches the original instrumented cloud time. Envelope unions and gaps are computed independently for each replay, never across different clocks or backends.",
        "gap_definition": "Inside first recorded cloud start to last recorded cloud end, outside the union of cloud compute envelopes. Other streams, copies, controller work or device waiting can occupy these intervals. An enqueued-but-unpicked unit does not establish immediate eligibility.",
        "layer_invocations": "One recorded call per transformer block per batch at its actual depth. Layer-position counts weight depth by scheduled input positions. Neither is a kernel launch count or a FLOP count.",
        "packing": "Sum of the largest recorded layout interval among four ranks on every action. Layout includes activation copies on the compute stream and lies inside that rank's measured span. Other ranks may overlap it with forward.",
        "clock": "Same host monotonic, per-rank anchors mapped using NPU events. max_anchor_error_us is the synchronization half-width at the anchor, not a certified bound on drift. Gaps below this scale have limited resolution.",
        "request_path": "Per matching (request, step). upload is logged immediately before the edge sends an activation. ingress is logged when the cloud application handles that message after recv, decoding and validation. ready is the host enq_ns timestamp, pick is first admission, first is its first cloud device start, b_end the last device event in B, egress is the cloud application's send timestamp, tail_queue is when the edge enqueues its tail. Segment means add to the average round trip. Quantiles do not add. The first interval includes protocol and socket queueing, cloud servicing and propagation together.",
        "inflight": "At each pure decode B freeze, count prefill or decode units from this replay already marked for upload by the edge, whose cloud application ingress timestamp is later. A unit in that interval may be buffered at several locations.",
        "conditions": {},
    }
    for condition, reference in ref["conditions"].items():
        split, native, paired = defaultdict(list), [], []
        portions, inflight = defaultdict(list), defaultdict(list)
        for i in range(1, repeats + 1):
            name = f"{condition}-r{i}"
            sd, nd = runs["fixed-ab", name], runs["native", name]
            sr, nr = sd["result.json"], nd["result.json"]
            assert sr["trace_sha256"] == nr["trace_sha256"] == reference["trace_sha256"]
            stages, split_time = split_actions(sd["cloud.jsonl"], client_window(sr))
            part_intervals, part_backlog = request_paths(sd["cloud.jsonl"], edge_times)
            for key, vals in part_intervals.items():
                portions[key].extend(vals)
            for key, vals in part_backlog.items():
                inflight[key].extend(vals)
            for s, calls in stages.items():
                split[s].extend(calls)
            native_calls, native_time = native_actions((r for rank in range(4) for r in nd[f"rank-{rank}.jsonl"]), nr)
            native.extend(native_calls)
            p = reference["rounds"][i - 1]
            assert math.isclose(p["split_ms"], split_time["summed_region_ms"])
            assert math.isclose(p["native_ms"], native_time["summed_region_ms"])
            paired.append({"repeat": i, "split": split_time, "native": native_time})
        stages = {s: summarize_calls(split[s], repeats, True) for s in STAGES}
        whole = summarize_calls(native, repeats, False)
        for s, expected in zip(STAGES, decode_ref["conditions"][condition], strict=True):
            assert math.isclose(stages[s]["ms_per_trace"], expected["all_npu_ms_per_trace"])
            assert math.isclose(stages[s]["pure_decode_mean_sequences"], expected["pure_decode_mean_sequences"])
        assert math.isclose(
            whole["pure_decode_mean_sequences"], decode_ref["native"][condition]["pure_decode_mean_sequences"]
        )
        split_total = sum(a["ms_per_trace"] for a in stages.values())
        native_total = whole["ms_per_trace"]
        layer_calls = sum(stages[s]["calls_per_trace"] * STAGES[s] for s in STAGES)
        native_layer_calls = whole["calls_per_trace"] * 28
        bubbles = {
            b: {
                k: mean(r[b][k] for r in paired)
                for k in paired[0][b]
                if k != "gap_by_adjacent_phase_ms" and not k.startswith("max_")
            }
            for b in ("split", "native")
        }
        for b in bubbles:
            bubbles[b]["max_anchor_error_us"] = max(r[b]["max_anchor_error_us"] for r in paired)
            bubbles[b]["max_gap_ms"] = max(r[b]["max_gap_ms"] for r in paired)
        report["conditions"][condition] = {
            "stages": stages,
            "native": whole,
            "clock_and_gaps_ms_per_trace": bubbles,
            "rounds": paired,
            "decode_request_path_ms": {k: sample_summary(v) for k, v in portions.items()},
            "uploaded_not_yet_at_ingress_at_pure_decode_b_freeze": {
                k: {**sample_summary(v), "nonzero_freezes": sum(n > 0 for n in v)} for k, v in inflight.items()
            },
            "ratio": split_total / native_total,
            "split_ms_per_trace": split_total,
            "native_ms_per_trace": native_total,
            "additional_ms_per_trace": split_total - native_total,
            "b_share_of_split": stages["B"]["ms_per_trace"] / split_total,
            "b_over_native_ratio": stages["B"]["ms_per_trace"] / native_total,
            "a_sum_over_native_ratio": (split_total - stages["B"]["ms_per_trace"]) / native_total,
            "b_calls_per_native_batch": stages["B"]["calls_per_trace"] / whole["calls_per_trace"],
            "b_ms_per_call_over_native_ms_per_batch": stages["B"]["ms_per_call"] / whole["ms_per_call"],
            "cloud_transformer_layer_invocations_per_trace": {"split": layer_calls, "native": native_layer_calls},
            "cloud_transformer_layer_positions_per_trace": {
                "split": sum(stages[s]["positions_per_trace"] * STAGES[s] for s in STAGES),
                "native": whole["positions_per_trace"] * 28,
            },
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=HERE.parent / "ascend-network-cuts2468-20261124")
    parser.add_argument("output", nargs="?", type=Path, default=HERE / "previous-analysis.json")
    args = parser.parse_args()
    with args.output.open("w", encoding="utf-8") as out:
        json.dump(analyze(args.source), out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
