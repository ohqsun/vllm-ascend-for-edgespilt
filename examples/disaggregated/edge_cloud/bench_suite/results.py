# SPDX-License-Identifier: Apache-2.0
"""One portable JSON/GZip per observed replay, plus a small metrics CSV."""

import csv
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..trace_export import export_trial, percentiles, read_json, records


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def publish(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def find_trace(root, run, digest):
    candidates = [root.parent.parent / "trace.jsonl", root / "trace.jsonl", *root.glob("trace-*.jsonl")]
    for path in candidates:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            return path
    if (root.parent.parent / "config.json").exists() and root.parent.name == "cases":
        raise ValueError(f"{run}: measured workload differs from saved trace")
    return None


def portable(root, directory, design):
    paths = [root / f"edge{card}.jsonl" for card, _ in design.get("groups", [])]
    if not all(p.is_file() for p in paths):
        paths = []
    data = export_trial(root, directory, design, edge_paths=paths)
    config_log = directory / ("cloud.jsonl" if data["backend"] == "fixed-ab" else "rank-0.jsonl")
    with config_log.open(encoding="utf-8") as stream:
        config = json.loads(stream.readline())
    if config.get("kind") in ("configuration", "native_config"):
        data["service_config"] = config
    trace = find_trace(root, directory, data["trace_sha256"])
    # Retain a second fingerprint for comparisons where only cut placement differs.
    if trace:
        h = hashlib.sha256()
        for row in records(trace):
            row.pop("cut", None)
            h.update((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())
        data["workload_sha256"] = h.hexdigest()
    data["design"] = design
    data["groups"] = design.get("groups", [])
    data["experiment"] = design.get("suite") or root.name
    data["condition"] = design.get("condition") or data["backend"]
    data["model_depth"] = design.get("model_depth")
    data["label"] = " / ".join([data["experiment"], data["condition"], directory.name])
    by_cut = {cut: card for card, cuts in data["groups"] for cut in cuts}
    for q in data["requests"]:
        q["card"] = by_cut.get(q["cut"]) if data["backend"] == "fixed-ab" else None
    return data


def summary_rows(data):
    s = data["summary"]
    for edge in dict.fromkeys(q["edge"] for q in data["requests"]):
        group = [q for q in data["requests"] if q["edge"] == edge]
        adjacent = [b-a for q in group for a, b in zip(q["received"], q["received"][1:])]
        p95 = percentiles(adjacent).get("p95")
        yield {"experiment": data["experiment"], "condition": data["condition"], "backend": data["backend"],
               "trial": data["trial"], "one_way_ms": data["link"]["one_way_ms"], "trace_sha256": data["trace_sha256"],
               "elapsed_ms": data["duration_ms"], "cloud_ms": s["cloud_ms"], "internal_gap_ms": s["internal_gap_ms"],
               "edge": edge, "cut": group[0]["cut"], "requests": len(group), "itl_samples": len(adjacent),
               "ttft_p95_ms": percentiles(q["received"][0]-q["submitted"] for q in group)["p95"], "itl_p95_ms": p95}


def export_case(root, output):
    design = read_json(root / "design.json")
    directories = sorted(p for p in (root / "trials").glob("*/*") if p.is_dir() and p.name != "warmup"
                         and not (design.get("warmup_round") == 0 and p.name.endswith("-r0")))
    if not directories:
        raise ValueError(f"no measured trials in {root}")
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for directory in directories:
        data = portable(root, directory, design)
        name = "-".join((root.name, data["backend"], directory.name))
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        target = output / (name + ".timeline.json.gz")

        def write(path):
            with gzip.open(path, "wt", compresslevel=3, encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

        publish(target, write)
        summaries.extend(summary_rows(data))
        print(f"EXPORTED {target.name}: {len(data['requests'])} requests, {len(data['actions'])} intervals", flush=True)
    def write_csv(path):
        with path.open("w", newline="", encoding="utf-8-sig") as out:
            writer = csv.DictWriter(out, fieldnames=summaries[0])
            writer.writeheader()
            writer.writerows(summaries)
    publish(output / (root.name + "-metrics.csv"), write_csv)
