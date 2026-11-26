# SPDX-License-Identifier: Apache-2.0
"""Reconstruct each arrival-qualified edge-batching replay from its archived events."""

import argparse
import gzip
import hashlib
import json
import math
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..trace_export import STEP_COLUMNS, export_trial, phase_name, read_json, records

CASES = ("native", "serial", "prefix", "tail", "combined", "native-end")
PARTS = ("prefix", "tail")


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def selected_trials(summary):
    trials = defaultdict(list)
    for case in CASES:
        attempts = summary["cases"][case]["arrival_attempts"]
        eligible = [r for r in attempts if r["eligible"]][:3]
        selected = [r for r in attempts if r["selected"]]
        if len(selected) != 3 or selected != eligible:
            raise ValueError(f"invalid arrival selection in {case}")
        for ordinal, row in enumerate(selected, 1):
            if row["submission_p95_ms"] > 10 or row["submission_max_ms"] > 50:
                raise ValueError(f"late submission was admitted in {case}")
            source = row["source"]
            if source != case and not (source.startswith(case + "-extra") and
                                       source.removeprefix(case + "-extra").isdigit()):
                raise ValueError(f"unrelated replay source {source}")
            if row["round"] not in (1, 2, 3):
                raise ValueError("unexpected repeat number")
            trials[source].append((case, ordinal, row))
    return trials


def unpack_selected(archive, destination, trials, split):
    backend = "fixed-ab" if split else "native"
    required = {"design.json", "trace-40rps.jsonl"}
    if split:
        required.add("edge.jsonl")
    files = ["result.json", "link.json", "link-chunks.jsonl"]
    files.extend(["cloud.jsonl"] if split else [f"rank-{i}.jsonl" for i in range(4)])
    for _, _, row in trials:
        trial = f"trials/{backend}/40rps-d10-r{row['round']}"
        required.update(f"{trial}/{name}" for name in files)
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name not in required or not member.isfile():
                continue
            target = destination / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                shutil.copyfileobj(stream.extractfile(member), output)
            required.remove(member.name)
    if required:
        raise ValueError(f"missing archived record {min(required)}")


def edge_calls(trace, measured, edge_log, wire_ids, uses_batch_queue):
    """Join each real host call to all its members, including the legacy serial path."""
    ci = {name: STEP_COLUMNS.index(name) for name in ("phase", "count", "prefix_start", "prefix_end",
                                                        "tail_start", "tail_end")}
    calls = []
    seen = {part: set() for part in PARTS}
    requests = trace["requests"]

    def append(part, start, end, members):
        if not members or end < start or len({ri for ri, _ in members}) != len(members):
            raise ValueError("invalid edge call membership or duration")
        phases, cuts, tokens = [], set(), 0
        for ri, si in members:
            request = requests[ri]
            step = request["steps"][si]
            if ((ri, si) in seen[part] or step[ci[part + "_start"]] != start
                    or step[ci[part + "_end"]] != end):
                raise ValueError("edge call differs from its request intervals")
            seen[part].add((ri, si))
            phases.append(step[ci["phase"]])
            tokens += step[ci["count"]]
            cuts.add(request["cut"])
        if part == "prefix" and len(cuts) != 1:
            raise ValueError("edge prefix crosses cuts")
        calls.append({"method": part, "start": start, "end": end, "members": members,
                      "phase": phase_name(phases), "tokens": tokens})

    if uses_batch_queue:
        origin = int(trace["origin_ns"])
        for event in records(edge_log):
            if event["kind"] != "edge_batch":
                continue
            units = event["members"]
            if not any(u["request"] in wire_ids for u in units):
                continue
            if not all(u["request"] in wire_ids for u in units):
                raise ValueError("edge call crosses replays")
            members = [(wire_ids[u["request"]], u["step"]) for u in units]
            append(event["method"].removeprefix("edge_"), (event["start_ns"] - origin) / 1e6,
                   (event["end_ns"] - origin) / 1e6, members)
    else:
        for ri, request in enumerate(requests):
            for si, step in enumerate(request["steps"]):
                for part in PARTS:
                    append(part, step[ci[part + "_start"]], step[ci[part + "_end"]], [(ri, si)])

    calls.sort(key=lambda call: call["start"])
    if any(a["end"] > b["start"] for a, b in zip(calls, calls[1:])):
        raise ValueError("edge calls overlap on one device executor")
    for part in PARTS:
        part_calls = [c for c in calls if c["method"] == part]
        ref = measured["edge_" + part]
        elapsed = sum(c["end"] - c["start"] for c in part_calls)
        histogram = Counter(len(c["members"]) for c in part_calls)
        audited_sizes = {int(size): count for size, count in ref["size_histogram"].items()}
        if (histogram != audited_sizes or len(seen[part]) != ref["work_units"]
                or len(part_calls) != ref["calls"] or abs(elapsed - ref["rpc_ms"]) > 0.001):
            raise ValueError(f"{part} trace disagrees with audited calls")
    return calls


def native_outputs(archive):
    matches = {f"trials/native/40rps-d10-r{i}/result.json": i for i in (1, 2, 3)}
    by_round = {}
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name in matches:
                result = json.load(stream.extractfile(member))
                by_round[matches[member.name]] = {r["request"]: r["tokens"] for r in result["requests"]}
    if len(by_round) != 3:
        raise ValueError("incomplete native reference outputs")
    return by_round


def encode_trace(trace, path):
    raw = json.dumps(trace, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))
    return file_digest(path)


def prepare(evidence, output):
    summary = read_json(evidence / "qualified-summary.json")
    verification = read_json(evidence / "verification.json")
    checksums = (evidence / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    archive_hashes = {name: digest for digest, name in (line.split("  ", 1) for line in checksums)}
    sources = selected_trials(summary)
    for source in sources:
        archive = evidence / "raw" / (source + ".tar.gz")
        if file_digest(archive) != archive_hashes["./raw/" + archive.name]:
            raise ValueError(f"archive checksum mismatch for {source}")
    reference = native_outputs(evidence / "raw/native.tar.gz")
    output.mkdir(parents=True, exist_ok=True)
    runs = {}
    for source, trials in sources.items():
        case = trials[0][0]
        split = not case.startswith("native")
        backend = "fixed-ab" if split else "native"
        measured = {r["round"]: r for r in read_json(evidence / (source + ".json"))["rounds"]}
        proofs = {r["round"]: r for r in verification["raw_trials"][source]}
        with TemporaryDirectory(prefix="ascend-batch-trial-") as directory:
            root = Path(directory)
            unpack_selected(evidence / "raw" / (source + ".tar.gz"), root, trials, split)
            design = read_json(root / "design.json")
            fingerprint = file_digest(root / "trace-40rps.jsonl")
            if fingerprint != summary["trace_sha256"]:
                raise ValueError(f"different request trace in {source}")
            for _, ordinal, row in trials:
                rep = row["round"]
                trial_path = root / "trials" / backend / f"40rps-d10-r{rep}"
                trace = export_trial(root, trial_path, design)
                req = trace["requests"]
                if (trace["trace_sha256"] != fingerprint or trace["tp"] != 4 or trace["cuts"] != [2, 4, 6, 8]
                        or Counter(r["cut"] for r in req) != {2: 16, 4: 16, 6: 16, 8: 16}
                        or any(r["prompt"] != 128 or len(r["tokens"]) != 128 for r in req)
                        or {r["id"]: r["tokens"] for r in req} != reference[rep]):
                    raise ValueError(f"workload or output mismatch in {source} r{rep}")
                if not math.isclose(trace["summary"]["cloud_ms"] / 1000, row["cloud_s"], abs_tol=1e-6):
                    raise ValueError("device intervals disagree with qualified round")
                if not math.isclose(row["cloud_s"], proofs[rep]["cloud_s"], abs_tol=1e-6):
                    raise ValueError("independent rank audit disagrees")
                if split:
                    result = read_json(trial_path / "result.json")
                    wire_ids = {r["wire_id"]: i for i, r in enumerate(result["requests"])}
                    grouped = max(design.get("edge_prefix_batch", 1), design.get("edge_tail_batch", 1)) > 1
                    trace["edge_calls"] = edge_calls(trace, measured[rep]["edge_groups"], root / "edge.jsonl",
                                                     wire_ids, grouped)
                key = f"{case}-{ordinal}"
                trace["report_run"] = key
                digest = encode_trace(trace, output / (key + ".gz"))
                runs[key] = {"case": case, "source": source, "round": rep, "ordinal": ordinal,
                             "sha256": digest, "cloud_ms": trace["summary"]["cloud_ms"],
                             "actions": len(trace["actions"]), "edge_calls": len(trace.get("edge_calls", ())),
                             "link_chunks": len(trace["link_chunks"])}
                print(f"{key} <- {source} r{rep}: {len(trace['actions'])} TP intervals", flush=True)
    index = {"trace_sha256": summary["trace_sha256"], "runs": runs}
    (output / "runs.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.evidence, args.output)
