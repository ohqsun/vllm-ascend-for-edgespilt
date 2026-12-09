# SPDX-License-Identifier: Apache-2.0
"""Export real single-host Ascend replay events as compact, joinable timelines.

Usage: python trace_export.py RUN OUTPUT --trial 40rps-d10-r1
Only the Python standard library is required on the machine reading the logs.
"""

import argparse
import json
import math
from bisect import bisect_right
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile


STEP_COLUMNS = (
    "phase", "pos", "count", "emit", "prefix_queue", "prefix_start", "prefix_end",
    "upload", "ingress", "activation", "kv", "ready", "enqueued", "pick", "egress",
    "tail_queue", "tail_start", "tail_end", "done", "token_time", "actions",
)
RANK_COLUMNS = ("start", "end", "clock_error_us", "layout_ms", "graph_staging_ms", "available", "mode")
LINK_COLUMNS = ("connection", "direction", "bytes", "start", "end")
SESSION_FIELDS = ("edge_received", "edge_kv_admitted", "cloud_open", "cloud_admitted", "edge_session_accepted")
SPLIT_HOST_FIELDS = (
    "prefix_queue", "prefix_start", "prefix_end", "upload", "ingress", "activation",
    "kv", "ready", "enqueued", "pick", "egress", "tail_queue", "tail_start", "tail_end", "done",
)


def read_json(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def percentiles(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {"count": len(values), "max": values[-1], **{
        f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)
    }}


def phase_name(phases):
    unique = set(phases)
    return next(iter(unique)) if len(unique) == 1 else "mixed"


def write_once(row, key, value):
    if row.get(key) is not None:
        raise ValueError(f"duplicate {key} timestamp")
    row[key] = value


def count_curve(changes, size):
    """Build a right-continuous count curve, applying exact ties together."""
    counts = [0] * size
    curve = []
    for timestamp, tied in groupby(sorted(changes), key=lambda event: event[0]):
        for _, index, delta in tied:
            counts[index] += delta
        if min(counts) < 0:
            raise ValueError("item selected before entering its queue")
        curve.append([timestamp, *counts])
    if any(counts):
        raise ValueError("unfinished items on count curve")
    return curve


def interval_coverage(intervals, duration, queue=None):
    """Union and complement in the client observation window; never sum rank times."""
    # A TP stream's measured envelope may slightly cross the client window when
    # host and device clocks are correlated. Preserve the original events.
    spans = []
    total_ms = clipped_ms = 0.0
    for left, right, index in intervals:
        if right < left:
            raise ValueError("reversed device interval")
        total_ms += right - left
        left, right = max(0.0, left), min(duration, right)
        if right > left:
            spans.append((left, right, index))
            clipped_ms += right - left
    times = [row[0] for row in queue or ()]
    areas = [0.0] * len(times)
    for i in range(1, len(times)):
        areas[i] = areas[i - 1] + (times[i] - times[i - 1]) * bool(sum(queue[i - 1][1:]))

    def ready_area(timestamp):
        pos = bisect_right(times, timestamp) - 1
        if pos < 0:
            return 0.0
        return areas[pos] + (timestamp - times[pos]) * bool(sum(queue[pos][1:]))

    gaps = []

    def gap(left, right, kind, previous, following):
        if right > left:
            gaps.append({"start": left, "end": right, "kind": kind, "left": previous, "right": following,
                         "ready_ms": ready_area(right) - ready_area(left) if queue is not None else None})

    cursor, previous, busy = 0.0, None, 0.0
    for left, right, index in sorted(spans):
        gap(cursor, left, "leading" if previous is None else "internal", previous, index)
        if right > cursor:
            busy += right - max(cursor, left)
            cursor, previous = right, index
    gap(cursor, duration, "trailing" if spans else "unobserved", previous, None)
    amounts = defaultdict(float)
    for item in gaps:
        amounts[item["kind"]] += item["end"] - item["start"]
    return gaps, {
        "wall_ms": duration, "busy_union_ms": busy, "internal_gap_ms": amounts["internal"],
        "leading_ms": amounts["leading"], "trailing_ms": amounts["trailing"], "uncovered_ms": duration - busy,
        "ready_in_internal_gap_ms": (sum(g["ready_ms"] for g in gaps if g["kind"] == "internal")
                                     if queue is not None else None),
        "overlap_ms": max(0.0, clipped_ms - busy), "outside_window_ms": total_ms - clipped_ms,
    }


class Trace:
    def __init__(self, result):
        rows = result["requests"]
        self.origin = min(r["submitted_ns"] for r in rows)
        self.duration = self.ms(max(r["received_ns"][-1] for r in rows))
        self.wires = {r["wire_id"]: i for i, r in enumerate(rows)}
        if len(self.wires) != len(rows):
            raise ValueError("duplicate client request IDs")
        self.requests = []
        self.actions = []
        for row in rows:
            received = list(map(self.ms, row["received_ns"]))
            if not received or len(received) != len(row["tokens"]) or received != sorted(received):
                raise ValueError("incomplete or unordered client tokens")
            self.requests.append({
                "id": row["request"], "edge": row["edge"], "cut": row["cut"], "prompt": row["prompt_tokens"],
                "scheduled": self.ms(row["scheduled_ns"]), "submitted": self.ms(row["submitted_ns"]),
                "received": received, "tokens": row["tokens"], "steps": {},
                "session": dict.fromkeys(SESSION_FIELDS), "token_sent": [None] * len(received),
            })

    def ms(self, ns):
        # Subtract in integer nanoseconds before converting for the browser.
        return (ns - self.origin) / 1_000_000

    def split_step(self, unit):
        rid, index = self.wires[unit["request"]], unit["step"]
        steps = self.requests[rid]["steps"]
        if index not in steps:
            steps[index] = {"phase": unit["phase"], "pos": unit["start"], "count": unit["count"],
                            "emit": unit["emit"], "actions": []}
        step = steps[index]
        if (step["pos"], step["count"], step["phase"], step["emit"]) != (
                unit["start"], unit["count"], unit["phase"], unit["emit"]):
            raise ValueError("inconsistent work unit for the same request and step")
        return rid, index, step

    def session(self, event):
        rid = self.wires.get(event.get("request"))
        if rid is None:
            return
        request = self.requests[rid]
        kind = event["kind"]
        if kind in SESSION_FIELDS:
            write_once(request["session"], kind, self.ms(event["ns"]))
        elif kind == "edge_token_sent":
            index = event["index"]
            if not 0 <= index < len(request["token_sent"]) or request["token_sent"][index] is not None:
                raise ValueError("invalid or repeated edge token send index")
            request["token_sent"][index] = self.ms(event["ns"])

    def edge_events(self, path):
        fields = {"edge_prefix": ("prefix_start", "prefix_end"), "edge_tail": ("tail_start", "tail_end")}
        for event in records(path):
            unit = event.get("unit")
            if not unit:
                self.session(event)
                continue
            if unit["request"] not in self.wires:
                continue
            kind = event["kind"]
            _, _, step = self.split_step(unit)
            if kind in fields:
                start, end = fields[kind]
                write_once(step, start, self.ms(event["start_ns"]))
                write_once(step, end, self.ms(event["end_ns"]))
            elif kind in ("prefix_queue", "tail_queue", "upload", "edge_done"):
                name = "done" if kind == "edge_done" else kind
                write_once(step, name, self.ms(event["ns"]))
                if kind == "edge_done":
                    step["edge_token"] = event["token"]

    def split_events(self, path, cuts, tp):
        plans, completed = {}, {}
        for event in records(path):
            kind = event["kind"]
            unit = event.get("unit")
            if unit:
                if unit["request"] not in self.wires:
                    continue
                _, _, step = self.split_step(unit)
                if kind == "ingress":
                    write_once(step, "ingress", self.ms(event["received_ns"]))
                elif kind == "egress":
                    write_once(step, "egress", self.ms(event["sent_ns"]))
                elif kind == "ready":
                    for name, field in (("activation", "activation_ns"), ("kv", "kv_ns"),
                                        ("ready", "ready_ns"), ("enqueued", "enq_ns")):
                        write_once(step, name, self.ms(event[field]))
            elif kind in ("plan", "completed"):
                action = event["action"]
                included = [u["request"] in self.wires for u in action["members"]]
                if not any(included):
                    continue
                if not all(included):
                    raise ValueError("cloud action mixes this run with unrelated requests")
                group = plans if kind == "plan" else completed
                key = (action["cycle"], action["stage"])
                if key in group:
                    raise ValueError(f"duplicate {kind} event for {key}")
                group[key] = event
            else:
                self.session(event)
        if not completed or plans.keys() != completed.keys():
            raise ValueError("unmatched split plans and completions")
        for key in sorted(completed):
            record, plan = completed[key], plans[key]
            action = record["action"]
            if action != plan["action"] or len(record["ranks"]) != tp:
                raise ValueError("split membership or TP rank count changed")
            stage = "B" if key[1] == len(cuts) - 1 else f"A{key[1] + 1}"
            members, phases = [], []
            for i, unit in enumerate(action["members"]):
                rid, index, step = self.split_step(unit)
                if self.requests[rid]["cut"] != cuts[unit["entry"]]:
                    raise ValueError("work routed to the wrong entry")
                step["actions"].append(len(self.actions))
                if i >= action["inherited"]:
                    write_once(step, "pick", self.ms(plan["pick_ns"]))
                members.append([rid, index])
                phases.append(step["phase"])
            ranks = [[self.ms(r["s_ns"]), self.ms(r["e_ns"]), r["clock_error_ns"] / 1000,
                      r["layout_ms"], r["graph_staging_ms"], self.ms(r["f_ns"]), r["mode"]]
                     for r in record["ranks"]]
            protected = set(plan.get("protected", ()))
            protected_prefill = bool(protected) and any(
                u["request"] in protected and u["phase"] == "prefill"
                for u in plans[key[0], len(cuts) - 1]["action"]["members"])
            self.actions.append({
                "cycle": key[0], "stage": stage, "phase": phase_name(phases), "start": self.ms(record["s_ns"]),
                "end": self.ms(record["e_ns"]), "tokens": sum(u["count"] for u in action["members"]),
                "inherited": action["inherited"], "members": members, "ranks": ranks,
                "prep": self.ms(plan["prep_ns"]), "freeze": self.ms(plan["freeze_ns"]),
                "submit": self.ms(plan["v_ns"]), "available": self.ms(record["f_ns"]),
                "group_submit": bool(plan.get("cycle_graph")),
                "replay_start": [self.ms(r["replay_start_ns"]) for r in record["ranks"]]
                if all(r.get("replay_start_ns") is not None for r in record["ranks"]) else None,
                "serial": [r.get("graph_serial") for r in record["ranks"]] if plan.get("cycle_graph") else None,
                "returned": self.ms(plan["launch_return_ns"]) if plan.get("launch_return_ns") is not None else None,
                "retire": self.ms(record["omega_ns"]), "reserved_tokens": plan.get("reserved_tokens"),
                "protected_prefill": protected_prefill,
                "kv_pages": plan.get("kv_pages"), "layout_bytes": record.get("layout_bytes"),
            })

    def native_events(self, directory, tp):
        batches = defaultdict(dict)
        for rank in range(tp):
            config_seen = False
            for event in records(directory / f"rank-{rank}.jsonl"):
                if event["rank"] != rank:
                    raise ValueError("native rank trace routed to the wrong file")
                if event["kind"] == "native_config":
                    if config_seen or event["tp"] != tp:
                        raise ValueError("invalid native rank configuration")
                    config_seen = True
                    continue
                if event["kind"] != "native_batch":
                    continue
                scheduled = {name.removeprefix("cmpl-").split("-", 1)[0]: count
                             for name, count in event["scheduled_tokens"].items()}
                if not scheduled.keys() & self.wires.keys():
                    continue
                if not scheduled.keys() <= self.wires.keys():
                    raise ValueError("native batch mixes requests from different replays")
                if len(scheduled) != len(event["members"]) or set(event["members"]) != set(event["scheduled_tokens"]):
                    raise ValueError("native scheduled tokens do not match batch membership")
                part = batches[event["batch"]]
                if rank in part:
                    raise ValueError("duplicate native rank batch")
                part[rank] = (scheduled, event)
            if not config_seen:
                raise ValueError(f"missing native configuration for rank {rank}")
        positions = [0] * len(self.requests)
        for batch, part in sorted(batches.items()):
            if set(part) != set(range(tp)):
                raise ValueError("missing native TP batch rank")
            scheduled = part[0][0]
            if any(data[0] != scheduled for data in part.values()):
                raise ValueError("native scheduled membership or work differs between ranks")
            members, phases = [], []
            for wire, count in scheduled.items():
                rid = self.wires[wire]
                request = self.requests[rid]
                start = positions[rid]
                end = start + count
                prefill = min(count, max(0, request["prompt"] - start))
                phase = "prefill" if prefill == count else "decode" if prefill == 0 else "mixed"
                emits = max(0, end - request["prompt"] + 1) - max(0, start - request["prompt"] + 1)
                if count < 1 or emits > 1:
                    raise ValueError("expected positive work and non-speculative native sampling")
                index = len(request["steps"])
                request["steps"][index] = {"phase": phase, "pos": start, "count": count, "emit": bool(emits),
                                           "actions": [len(self.actions), len(self.actions) + 1]}
                positions[rid] = end
                members.append([rid, index])
                phases.append(phase)
            for region in ("forward", "sample"):
                ranks = []
                for rank in range(tp):
                    event = part[rank][1]
                    ranks.append([self.ms(event[f"{region}_start"]), self.ms(event[f"{region}_end"]),
                                  event["clock_error_ns"] / 1000, None, None, None, None])
                self.actions.append({
                    "cycle": batch, "stage": region, "phase": phase_name(phases), "start": min(r[0] for r in ranks),
                    "end": max(r[1] for r in ranks), "tokens": sum(scheduled.values()), "members": members,
                    "ranks": ranks, "inherited": None, "prep": None, "freeze": None, "submit": None,
                    "available": None, "retire": None,
                })

    def finish_steps(self, cuts, split):
        changes = []
        for request in self.requests:
            pos = emitted = 0
            cut = cuts.index(request["cut"])
            steps = request["steps"]
            compact = []
            for expected, (index, step) in enumerate(sorted(steps.items())):
                if expected != index or pos != step["pos"] or step["count"] < 1:
                    raise ValueError("request steps or input positions are incomplete")
                pos += step["count"]
                if split:
                    missing = [name for name in SPLIT_HOST_FIELDS if step.get(name) is None]
                    if missing:
                        raise ValueError(f"{request['id']} step {index} missing times: {missing}")
                    stages = [self.actions[i]["stage"] for i in step["actions"]]
                    if stages != [*(f"A{i + 1}" for i in range(cut, len(cuts) - 1)), "B"]:
                        raise ValueError("missing or repeated split layer segment")
                    changes.extend([(step["enqueued"], cut, 1), (step["pick"], cut, -1)])
                if step["emit"]:
                    if emitted >= len(request["tokens"]):
                        raise ValueError("too many samples for a request")
                    if split and step["edge_token"] != request["tokens"][emitted]:
                        raise ValueError("edge and client token IDs disagree")
                    step["token_time"] = request["received"][emitted]
                    emitted += 1
                compact.append([step.get(name) for name in STEP_COLUMNS])
            if emitted != len(request["tokens"]) or pos != request["prompt"] + emitted - 1:
                raise ValueError("client outputs and traced input positions disagree")
            request["steps"] = compact
        return count_curve(changes, len(cuts))


def statistics(trace, queue, recorded, split, batch_count):
    actions = trace.actions
    intervals = [(a["start"], a["end"], i) for i, a in enumerate(actions)]
    gaps, summary = interval_coverage(intervals, trace.duration, queue if split else None)
    measured = sum(right - left for left, right, _ in intervals)
    if not math.isclose(measured, recorded, rel_tol=1e-10, abs_tol=0.001):
        raise ValueError(f"cloud meter {recorded} ms disagrees with timeline {measured} ms")
    by_stage = {}
    for a in actions:
        stage = by_stage.setdefault(a["stage"], {
            "count": 0, "ms": 0.0, "members": 0, "tokens": 0, "pure_decode_count": 0,
            "pure_decode_members": 0, "singletons": 0,
        })
        n = len(a["members"])
        stage["count"] += 1
        stage["ms"] += a["end"] - a["start"]
        stage["members"] += n
        stage["tokens"] += a["tokens"]
        stage["singletons"] += n == 1
        if a["phase"] == "decode":
            stage["pure_decode_count"] += 1
            stage["pure_decode_members"] += n
    summary.update({
        "cloud_ms": recorded, "batch_count": batch_count, "action_records": len(actions), "by_stage": by_stage,
        "clock_error_us_max": max(rank[2] for a in actions for rank in a["ranks"]),
        "ttft_ms": percentiles(r["received"][0] - r["submitted"] for r in trace.requests),
        "itl_ms": percentiles(b - a for r in trace.requests for a, b in zip(r["received"], r["received"][1:])),
        "e2e_ms": percentiles(r["received"][-1] - r["submitted"] for r in trace.requests),
    })
    rank_busy = []
    for rank in range(len(actions[0]["ranks"])):
        spans = [(a["ranks"][rank][0], a["ranks"][rank][1], i) for i, a in enumerate(actions)]
        _, coverage = interval_coverage(spans, trace.duration)
        rank_busy.append(coverage["busy_union_ms"])
    summary["rank_busy_union_ms"] = rank_busy
    if split:
        step_ms, session_ms, evidence_ms = split_observations(trace, gaps)
        summary.update(step_ms=step_ms, session_ms=session_ms, internal_gap_evidence_ms=evidence_ms)
    return gaps, summary


def intersect_gaps(gaps, spans, field):
    """Intersect a union with disjoint gaps. Different evidence fields may overlap."""
    union = []
    for left, right in sorted(spans):
        if right <= left:
            continue
        if union and left <= union[-1][1]:
            union[-1][1] = max(right, union[-1][1])
        else:
            union.append([left, right])
    i = 0
    internal = 0.0
    for gap in gaps:
        while i < len(union) and union[i][1] <= gap["start"]:
            i += 1
        j = i
        overlap = 0.0
        while j < len(union) and union[j][0] < gap["end"]:
            left, right = union[j]
            overlap += min(right, gap["end"]) - max(left, gap["start"])
            j += 1
        gap[field] = overlap
        if gap["kind"] == "internal":
            internal += overlap
    return internal


def split_observations(trace, gaps):
    phases = defaultdict(lambda: defaultdict(list))
    sessions = defaultdict(list)
    worker_spans, unpack_spans = [], []
    for request in trace.requests:
        session = request["session"]
        for name, begin, end in (("edge_before_kv", "edge_received", "edge_kv_admitted"),
                                 ("cloud_admission", "cloud_open", "cloud_admitted"),
                                 ("after_kv_to_ack", "edge_kv_admitted", "edge_session_accepted")):
            if session[begin] is not None and session[end] is not None:
                sessions[name].append(session[end] - session[begin])
        for values in request["steps"]:
            step = dict(zip(STEP_COLUMNS, values))
            samples = phases[step["phase"]]
            for name, begin, end in (
                ("prefix_queue", "prefix_queue", "prefix_start"), ("prefix_rpc", "prefix_start", "prefix_end"),
                ("upload_to_ingress", "upload", "ingress"), ("ingress_to_enqueue", "ingress", "enqueued"),
                ("entry_queue", "enqueued", "pick"), ("egress_to_edge", "egress", "tail_queue"),
                ("tail_queue", "tail_queue", "tail_start"), ("tail_rpc", "tail_start", "tail_end"),
                ("cloud_roundtrip", "upload", "tail_queue"),
            ):
                samples[name].append(step[end] - step[begin])
            worker_spans.extend([(step["prefix_start"], step["prefix_end"]), (step["tail_start"], step["tail_end"])])
            unpack_spans.append((step["ingress"], step["enqueued"]))
    actions = trace.actions
    # A submit timestamp is just before the controller's launch RPC. A client
    # waiting for an RPC can coexist with active work on other ranks/streams.
    evidence = {
        "plan_ms": [(a["prep"], a["submit"]) for a in actions],
        "rpc_to_start_ms": [(a["submit"], a["start"]) for a in actions],
        "ingress_to_enqueue_ms": unpack_spans,
        "edge_worker_ms": worker_spans,
    }
    return (
        {p: {name: percentiles(samples) for name, samples in group.items()} for p, group in phases.items()},
        {name: percentiles(samples) for name, samples in sessions.items()},
        {field: intersect_gaps(gaps, spans, field) for field, spans in evidence.items()},
    )


def export_trial(root, directory, design, *, edge_paths=None):
    result = read_json(directory / "result.json")
    backend = result["backend"]
    if backend != directory.parent.name or backend not in ("fixed-ab", "native"):
        raise ValueError("backend and trial directory must match")
    split = backend == "fixed-ab"
    cuts, tp = design["layout"]["cuts"], design["tp"]
    trace = Trace(result)
    if split:
        for path in edge_paths or [root / "edge.jsonl"]:
            trace.edge_events(path)
        trace.split_events(directory / "cloud.jsonl", cuts, tp)
    else:
        trace.native_events(directory, tp)
    queue = trace.finish_steps(cuts, split)
    meter = result["device"]
    gaps, summary = statistics(trace, queue, meter["cloud_npu_ms"], split, meter["actions"])
    if len(trace.actions) != meter["actions"] * (1 if split else 2):
        raise ValueError("recorded and reconstructed action counts differ")
    client_changes = []
    for request in trace.requests:
        client_changes.extend([(request["submitted"], 0, 1), (request["received"][-1], 0, -1)])
    link = read_json(directory / "link.json")
    wire = directory / "link-chunks.jsonl"
    chunks = []
    if wire.exists():
        for row in records(wire):
            if row["write_ns"] < row["read_ns"] or row["direction"] not in ("upload", "download"):
                raise ValueError("invalid link sample")
            chunks.append([row["connection"], row["direction"], row["bytes"],
                           trace.ms(row["read_ns"]), trace.ms(row["write_ns"])])
        for direction in ("upload", "download"):
            matching = [c for c in chunks if c[1] == direction]
            if sum(c[2] for c in matching) != link[direction]["bytes"] or len(matching) != link[direction]["chunks"]:
                raise ValueError("relay chunks do not reconcile with wire counters")
    return {
        "schema": 1, "backend": backend, "trial": directory.name, "origin_ns": str(trace.origin), "time_unit": "ms",
        "duration_ms": trace.duration, "cuts": cuts, "tp": tp, "trace_sha256": result["trace_sha256"],
        "step_columns": STEP_COLUMNS, "rank_columns": RANK_COLUMNS, "link_chunk_columns": LINK_COLUMNS,
        "requests": trace.requests, "actions": trace.actions, "queue": queue, "client_pending": count_curve(client_changes, 1),
        "gaps": gaps, "summary": summary, "link": link, "link_chunks": chunks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="replay output directory containing design.json and trials/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", action="append", required=True, help="e.g. 40rps-d10-r1, repeatable")
    args = parser.parse_args()
    design = read_json(args.root / "design.json")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.trial:
        for backend in ("fixed-ab", "native"):
            data = export_trial(args.root, args.root / "trials" / backend / name, design)
            target = args.output / f"{backend}-{name}.json"
            file = NamedTemporaryFile(dir=target.parent, delete=False, mode="w", encoding="utf-8")
            temporary = Path(file.name)
            try:
                with file:
                    json.dump(data, file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"{target}: {len(data['actions'])} TP intervals, {len(data['requests'])} requests")


if __name__ == "__main__":
    main()
