# SPDX-License-Identifier: Apache-2.0
"""Audit B work and four-rank timings directly from the trial archives."""

import argparse
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def group_interval(starts, ends):
    require(len(starts) == len(ends) > 0 and all(b >= a for a, b in zip(starts, ends)), "invalid rank interval")
    return min(starts), max(ends), max(b - a for a, b in zip(starts, ends))


def coverage(receipts):
    return {r["wire_id"]: (r["prompt_tokens"], len(r["tokens"])) for r in receipts}


class BatchTimes:
    def __init__(self):
        self.intervals = []
        self.max_rank_ns = 0
        self.calls = 0
        self.by_size = defaultdict(lambda: [0, 0])

    def add(self, intervals, size, pure_decode):
        self.calls += 1
        for start, end, rank_length in intervals:
            self.intervals.append((start, end))
            self.max_rank_ns += rank_length
        if pure_decode:
            row = self.by_size[size]
            row[0] += 1
            row[1] += sum(end - start for start, end, _ in intervals)

    def result(self):
        total_ns = sum(end - start for start, end in self.intervals)
        union_ns = 0
        previous = 0
        for start, end in sorted(self.intervals):
            union_ns += max(0, end - max(previous, start))
            previous = max(previous, end)
        require(self.calls > 0, "no device batches")
        return {"calls": self.calls, "cumulative_s": total_ns / 1e9, "envelope_union_s": union_ns / 1e9,
                "sum_max_rank_s": self.max_rank_ns / 1e9, "mean_batch_ms": total_ns / self.calls / 1e6,
                "pure_decode_by_batch_size": {size: {"calls": n, "mean_ms": ns / n / 1e6}
                                              for size, (n, ns) in sorted(self.by_size.items())}}


def split_events(events, tp, b, sequence_limit):
    uploaded, executed = {}, {}
    plans = {}
    cycles = set()
    partial = Counter()
    blocked = Counter()
    timing = BatchTimes()
    for event in events:
        if event["kind"] == "ingress":
            unit = event["unit"]
            key = (unit["request"], unit["step"])
            require(key not in uploaded, "duplicate upload for request and step")
            uploaded[key] = unit
        elif event["kind"] == "plan" and event["action"]["stage"] == b:
            action = event["action"]
            cycle, members = action["cycle"], action["members"]
            require(cycle not in plans and cycle not in cycles, "repeated B plan")
            plans[cycle] = members
            if len(members) < sequence_limit and all(u["phase"] == "decode" for u in members):
                if event["waiting_head"] is None:
                    partial["empty_deep_entry"] += 1
                else:
                    partial["waiting_deep_entry"] += 1
                    blocked[event.get("blocked_by", {}).get("reason", "unspecified")] += 1
        elif event["kind"] == "completed" and event["action"]["stage"] == b:
            action, ranks = event["action"], event["ranks"]
            require(action["cycle"] not in cycles and len(ranks) == tp, "repeated B cycle or incomplete TP group")
            cycles.add(action["cycle"])
            members = action["members"]
            require(bool(members), "empty B")
            require(plans.pop(action["cycle"], None) == members, "B execution differs from its frozen plan")
            for unit in members:
                key = (unit["request"], unit["step"])
                require(key not in executed and uploaded.get(key) == unit, "repeated or unpaired B work")
                executed[key] = unit
            interval = group_interval([r["s_ns"] for r in ranks], [r["e_ns"] for r in ranks])
            timing.add([interval], len(members), all(u["phase"] == "decode" for u in members))
    require(uploaded.keys() == executed.keys() and not plans, "uploaded work missing from B")
    headroom = {"empty_deep_entry": partial["empty_deep_entry"], "waiting_deep_entry": partial["waiting_deep_entry"],
                "waiting_head_reasons": dict(blocked)}
    return executed, timing, headroom


def split_coverage(executed, requests):
    steps = defaultdict(list)
    for (wire, index), unit in executed.items():
        steps[wire].append((index, unit))
    require(steps.keys() == requests.keys(), "B sessions differ from client sessions")
    prefill = decode = 0
    for wire, work in steps.items():
        prompt, output = requests[wire]
        pos = 0
        for expected, (index, unit) in enumerate(sorted(work)):
            count = unit["count"]
            require(index == expected and unit["start"] == pos and count > 0, "overlapping or missing B positions")
            if pos < prompt:
                require(unit["phase"] == "prefill" and pos + count <= prompt, "invalid prefill chunk at B")
                prefill += count
            else:
                require(unit["phase"] == "decode" and count == 1, "invalid decode step at B")
                decode += 1
            pos += count
        require(pos == prompt + output - 1, "B did not cover the expected request length")
    return {"positions": prefill + decode, "prompt_positions": prefill, "decode_positions": decode,
            "unique_upload_steps": len(executed), "unique_B_steps": len(executed)}


def native_events(batches, requests, tp):
    positions = Counter()
    timing = BatchTimes()
    for _, ranks in sorted(batches.items()):
        require(set(ranks) == set(range(tp)), "incomplete native TP group")
        schedule = ranks[0]["scheduled_tokens"]
        require(all(r["scheduled_tokens"] == schedule for r in ranks.values()), "native TP work differs by rank")
        work = {key.removeprefix("cmpl-").split("-", 1)[0]: count for key, count in schedule.items()}
        require(len(work) == len(schedule) and bool(work) and work.keys() <= requests.keys(), "invalid native batch")
        require(all(count > 0 for count in work.values()), "nonpositive native work")
        pure = all(positions[wire] >= requests[wire][0] for wire in work)
        positions.update(work)
        intervals = [group_interval([r[region + "_start"] for r in ranks.values()],
                                    [r[region + "_end"] for r in ranks.values()]) for region in ("forward", "sample")]
        timing.add(intervals, len(work), pure)
    require(positions == {wire: p + o - 1 for wire, (p, o) in requests.items()}, "native positions differ from client")
    return {"positions": sum(positions.values()), "prompt_positions": sum(p for p, _ in requests.values()),
            "decode_positions": sum(o - 1 for _, o in requests.values()), **timing.result()}


def audit(directory, name):
    expected = json.loads((directory / f"{name}.json").read_bytes())
    native = expected["case"] == "native"
    tp = expected["design"]["tp"]
    b = len(expected["design"]["layout"]["cuts"]) - 1
    ranks = defaultdict(lambda: defaultdict(dict))
    splits, clients = {}, {}
    delays = expected["design"]["delays_ms"]
    require(len(delays) == 1, "expected one delay per archived condition")
    trial = "40rps-d" + re.escape(format(delays[0], "g"))
    case_path = re.compile(r"trials/(native|fixed-ab)/" + trial + r"-r(\d+)/(rank-(\d+)\.jsonl|cloud\.jsonl|result\.json)")
    with tarfile.open(directory / "raw" / f"{name}.tar.gz", mode="r|gz") as archive:
        for member in archive:
            matched = case_path.fullmatch(member.name)
            if not member.isfile() or matched is None:
                continue
            backend, rep, filename, rank = matched.groups()
            require((backend == "native") == native, "wrong backend")
            rep = int(rep)
            stream = archive.extractfile(member)
            if filename == "result.json":
                result = json.load(stream)
                require(result["trace_sha256"] == expected["trace_sha256"], "different client trace")
                clients[rep] = coverage(result["requests"])
                require(len(clients[rep]) == len(result["requests"]), "duplicate client wire ID")
            elif filename == "cloud.jsonl":
                splits[rep] = split_events(map(json.loads, stream), tp, b, expected["design"]["layout"]["sequences"][b])
            else:
                for event in map(json.loads, stream):
                    if event["kind"] == "native_batch":
                        part = ranks[rep][event["batch"]]
                        require(event["rank"] == int(rank) and int(rank) not in part, "repeated or misplaced native rank")
                        part[int(rank)] = event
    rows = []
    for row in expected["rounds"]:
        rep = row["round"]
        if native:
            measured = native_events(ranks[rep], clients[rep], tp)
            reported_s = row["cloud_time"]["meter_ms"] / 1000
            stage = "forward"
        else:
            executed, timing, headroom = splits[rep]
            measured = {**split_coverage(executed, clients[rep]), **timing.result(),
                        "pure_decode_B_below_sequence_limit": headroom}
            reported_s = row["stages"]["B"]["all"]["ms"] / 1000
            stage = "B"
        require(measured["calls"] == row["stages"][stage]["all"]["calls"] and
                abs(measured["cumulative_s"] - reported_s) < 1e-6, "raw events differ from reported time or calls")
        rows.append({"round": rep, "requests": len(clients[rep]), **measured})
    require(set(clients) == {r["round"] for r in rows}, "unexpected or missing formal trials")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    data = {case: audit(args.directory, case) for case in args.cases}
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
