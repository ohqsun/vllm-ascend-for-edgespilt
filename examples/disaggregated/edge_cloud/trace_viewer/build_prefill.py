# SPDX-License-Identifier: Apache-2.0
"""Build the offline TTFT comparison from sealed Ascend prefill replays."""

import argparse
import csv
import json
import math
import tarfile
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from ..trace_analysis.first_token import first_token_path
from ..trace_analysis.suffix_audit import require
from ..trace_export import SESSION_FIELDS, STEP_COLUMNS, export_trial, read_json
from .batching_data import file_digest
from .prefill_resources import encode_resources, resource_run

# Each consecutive pair of boundaries below belongs to one request, on a shared host clock.
BLOCK_FIELDS = ("prefix_queue", "prefix_start", "prefix_end", "upload", "ingress", "enqueued",
                "pick", "egress", "tail_queue", "tail_start", "tail_end", "done")
STAGES = ("A1", "A2", "A3", "B", "forward", "sample")
PHASES = ("prefill", "decode", "mixed")
ORDER = ("baseline", "compact48", "wide24", "half64", "full128", "restore",
         "native-192", "native-compact", "native1024", "native64")


def ns(relative_ms):
    return round(relative_ms * 1_000_000)


def close(measured, verified, label):
    require(math.isclose(measured, verified, rel_tol=1e-10, abs_tol=1e-5), f"{label}: {measured} != {verified}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pack_run(trace, raw, audited, run, paths):
    split = trace["backend"] == "fixed-ab"
    source, rep = run["source"], int(run["round"])
    requests, actions = trace["requests"], trace["actions"]
    first_end = max(r["received"][0] for r in requests)
    wires = {r["request"]: r["wire_id"] for r in raw["requests"]}
    indices, packed = {}, []
    queue = trace["queue"]
    queue_times = [row[0] for row in queue]
    for old, a in enumerate(actions):
        if a["end"] < 0 or a["start"] > first_end:
            continue
        indices[old] = len(packed)
        ranks = [[ns(rank[0]), ns(rank[1])] for rank in a["ranks"]]
        require(len(ranks) == 4, "missing TP rank")
        wait = None
        if split:
            index = bisect_right(queue_times, a["freeze"]) - 1
            wait = queue[index][1:] if index >= 0 else [0] * len(trace["cuts"])
        packed.append([ns(a["start"]), ns(a["end"]), a["cycle"], STAGES.index(a["stage"]), PHASES.index(a["phase"]),
                       a["tokens"], a["inherited"], a["members"], ranks, wait])
    gaps = [[ns(g["start"]), ns(g["end"]), indices[g["left"]], indices[g["right"]],
             ns(g["ready_ms"]) if g["ready_ms"] is not None else None] for g in trace["gaps"]
            if g["kind"] == "internal" and g["left"] in indices and g["right"] in indices]
    clients = []
    for request in requests:
        blocks, steps = [], []
        for row in request["steps"]:
            step = dict(zip(STEP_COLUMNS, row, strict=True))
            steps.append(step)
            edges = [ns(step[key]) for key in BLOCK_FIELDS] if split else []
            blocks.append([step["pos"], step["count"], edges, [indices[k] for k in step["actions"]]])
            if step["emit"]:
                break
        require(sum(b[1] for b in blocks) == request["prompt"], "first output does not cover prompt")
        times = [ns(request["submitted"]), ns(request["received"][0]), ns(request["received"][-1])]
        if split:
            path = first_token_path({**request, "steps": steps})
            expected = paths[source, rep, request["id"]]
            require(int(expected["cut"]) == request["cut"] and int(expected["chunks"]) == len(blocks),
                    "first-token path identity differs")
            for key, value in path["parts_ms"].items():
                close(value, float(expected[key]), f"{source} r{rep} {request['id']} {key}")
            close((times[1] - times[0]) / 1e6, float(expected["ttft_ms"]), "client TTFT")
        clients.append({"id": request["id"], "wire": wires[request["id"]], "cut": request["cut"], "times": times,
                        "session": [ns(request["session"][key]) for key in SESSION_FIELDS] if split else [],
                        "blocks": blocks})
    ranked = sorted(clients, key=lambda r: (r["times"][1] - r["times"][0], r["id"]))
    witness = ranked[math.ceil(len(ranked) * .95) - 1]
    close((witness["times"][1] - witness["times"][0]) / 1e9, float(run["ttft_p95_s"]), "nearest-rank P95")
    close(trace["summary"]["itl_ms"]["p95"], float(run["itl_p95_ms"]), "all decode intervals")
    close(trace["summary"]["cloud_ms"] / 1000, float(run["cloud_s"]), "full-round TP4 time")
    first_finish = min(q["times"][2] for q in clients)
    picked = sum(r["times"][1] < first_finish for r in clients)
    if audited is not None:
        require(audited == picked, "native admission witness differs")
    return {"origin": trace["origin_ns"], "trial": trace["trial"], "backend": trace["backend"],
            "clients": clients, "actions": packed, "gaps": gaps, "p95": witness["id"], "admitted": picked,
            "clockErrorUs": trace["summary"]["clock_error_us_max"]}


def collect(evidence):
    checksums = {name: digest for digest, name in (row.split("  ", 1) for row in
                 (evidence / "SHA256SUMS").read_text(encoding="utf-8").splitlines())}
    for name in ("summary.json", "verification.json", "runs.csv", "first-token-requests.csv"):
        require(file_digest(evidence / name) == checksums[name], f"modified evidence file: {name}")
    summary = read_json(evidence / "summary.json")
    proof = read_json(evidence / "verification.json")
    cases = summary["cases"]
    require(set(cases) == set(ORDER) and summary["trace_sha256"] == proof["trace_sha256"], "unexpected study")
    rows = read_csv(evidence / "runs.csv")
    paths = {(p["source"], int(p["round"]), p["request"]): p
             for p in read_csv(evidence / "first-token-requests.csv")}
    sources = defaultdict(list)
    for row in rows:
        sources[row["source"]].append(row)
    output = {}
    for source, attempts in sources.items():
        archive = evidence / "raw" / (source + ".tar.gz")
        require(file_digest(archive) == proof["raw_sha256"][archive.name], f"archive mismatch for {source}")
        measure_file = evidence / (source + ".json")
        require(file_digest(measure_file) == checksums[measure_file.name], f"modified metrics for {source}")
        measured = {entry["round"]: entry for entry in read_json(measure_file)["rounds"]}
        with TemporaryDirectory(prefix="prefill-report-") as directory:
            root = Path(directory)
            with tarfile.open(archive) as data:
                data.extractall(root, filter="data")
            design = read_json(root / "design.json")
            for row in attempts:
                case, rep = row["condition"], int(row["round"])
                backend = "native" if cases[case]["effective_chunk"] is None else "fixed-ab"
                trial = root / "trials" / backend / f"40rps-d10-r{rep}"
                traced = export_trial(root, trial, design)
                require(traced["trace_sha256"] == summary["trace_sha256"], "input trace differs")
                chosen = [a for a in cases[case]["arrival_attempts"] if a["selected"]]
                ordinal = next((i for i, a in enumerate(chosen) if (a["source"], a["round"]) == (source, rep)), None)
                require((ordinal is not None) == (row["selected"] == "True"), "round selection changed")
                admitted = proof["receiving_first_token_before_first_request_finishes"][case][ordinal] if ordinal is not None else None
                raw = read_json(trial / "result.json")
                packed = pack_run(traced, raw, admitted, row, paths)
                if ordinal is not None and backend == "fixed-ab":
                    require(packed["p95"] == cases[case]["p95_witnesses"][ordinal]["request"], "wrong P95 witness")
                key = f"{source}/r{rep}"
                require(key not in output, "duplicated run")
                packed["resource_blob"] = encode_resources(resource_run(traced, raw, measured[rep], trial, root, key))
                output[key] = packed
                print(f"{key}: {len(packed['clients'])} requests, {len(traced['actions'])} full-round cloud intervals", flush=True)
    require(len(output) == proof["formal_rounds"] and
            sum(len(v["clients"]) for v in output.values() if v["backend"] == "fixed-ab") ==
            len(paths) == proof["reconciled_first_tokens"], "incomplete first-token traces")
    return {"cases": cases, "rows": rows, "proof": proof, "order": ORDER, "stages": STAGES, "phases": PHASES,
            "session": SESSION_FIELDS, "edges": BLOCK_FIELDS}, output


def inline(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def render(metadata, runs, destination):
    here = Path(__file__).parent
    html = (here / "prefill.html").read_text(encoding="utf-8")
    for marker, filename in (("/*__STYLE__*/", "prefill.css"), ("/*__TIMELINE__*/", "timeline.js"),
                             ("/*__RESOURCES__*/", "prefill_resources.js"), ("/*__APP__*/", "prefill.js")):
        require(html.count(marker) == 1, f"missing template slot {marker}")
        html = html.replace(marker, (here / filename).read_text(encoding="utf-8"))
    require(html.count("<!--__RUNS__-->") == 1, "missing data slot")
    before, after = html.split("<!--__RUNS__-->")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(before)
            f.write('<script type="application/json" id="study">' + inline(metadata) + '</script>\n')
            for i, row in enumerate(metadata["rows"]):
                run = runs[f"{row['source']}/r{row['round']}"]
                request_view = {key: value for key, value in run.items() if key != "resource_blob"}
                f.write(f'<script type="application/json" id="trial-{i}">' + inline(request_view) + '</script>\n')
                f.write(f'<script type="application/octet-stream" id="resource-{i}">' + run["resource_blob"] + '</script>\n')
            f.write(after)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure", type=Path, help="also render the standalone TTFT figure using Matplotlib")
    args = parser.parse_args()
    metadata, runs = collect(args.evidence)
    render(metadata, runs, args.output)
    if args.figure:
        from .prefill_figure import save_overview
        save_overview(metadata["cases"], args.figure)


if __name__ == "__main__":
    main()
