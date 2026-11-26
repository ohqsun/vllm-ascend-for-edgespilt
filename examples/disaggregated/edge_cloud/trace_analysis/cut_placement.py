# SPDX-License-Identifier: Apache-2.0
"""Audit four-client cut-placement replays and compare matched arrival-qualified rounds."""

import argparse
import csv
import hashlib
import json
import math
import os
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from ..trace_export import STEP_COLUMNS, export_trial, read_json, records
from ..trace_viewer.batching_data import file_digest
from ..trace_viewer.prefill_resources import encode_resources, resource_run
from .analyze_run import bubbles, stats
from .chunk_case import upload_groups
from .edge_groups import audit_edge_calls
from .first_token import first_token_path
from .suffix_audit import require

CONDITIONS = ("hetero", "single", "routed")
EDGES = ("edge1", "edge2", "edge3", "edge4")
HETERO = (2, 4, 6, 8)
METRICS = (
    "ttft_p50_ms",
    "ttft_p95_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "itl_p99_ms",
    "e2e_p95_ms",
    "cloud_s",
    "cloud_union_s",
    "internal_gap_s",
    "wall_s",
    "output_tps",
    "actions",
    "cloud_layer_positions",
)


def normalized_workload(rows):
    return [{k: v for k, v in r.items() if k != "cut"} for r in rows]


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def verify_workload(rows, reference, condition):
    cuts = HETERO if condition == "hetero" else (2,) * 4
    require(normalized_workload(rows) == normalized_workload(reference), "non-placement trace fields differ")
    require(
        len(rows) == len({r["request"] for r in rows}) == 64
        and Counter(r["edge"] for r in rows) == {e: 16 for e in EDGES},
        "incomplete four-client workload",
    )
    require(
        all(r["cut"] == cuts[EDGES.index(r["edge"])] and len(r["prompt_ids"]) == r["max_tokens"] == 128 for r in rows),
        "wrong placement or workload length",
    )
    return fingerprint(normalized_workload(rows))


def verify_runtime(root, directory, design, condition, checkpoint):
    cuts = [2] if condition == "single" else list(HETERO)
    require(design["client_cuts"] == (list(HETERO) if condition == "hetero" else [2] * 4), "wrong client mapping")
    cfgs = [next(records(root / "edge.jsonl")), next(records(directory / "cloud.jsonl"))]
    for cfg, role, profile, tp in zip(cfgs, ("edge", "cloud"), ("edge_layout", "layout"), (1, 4), strict=True):
        layout = design[profile]
        require(
            cfg["role"] == role
            and cfg["tp"] == tp
            and cfg["checkpoint"] == checkpoint
            and cfg["dtype"] == "torch.float16"
            and cfg["kv_full_context_capacity"] == 64
            and not cfg["graph_keys"]
            and cfg["memory_fraction"] == 0.9,
            "different serving configuration",
        )
        require(all(cfg["layout"][k] == v for k, v in layout.items()), "runtime layout differs from design")
        caps = (
            ([256, 512, 768, 1024], [48, 96, 144, 192], [12, 24, 36, 48])
            if role == "cloud"
            else ([128, 160, 192, 256], [24, 32, 48, 64], [4, 8, 12, 16])
        )
        for k, expected in zip(("tokens", "decode_tokens", "sequences"), caps, strict=True):
            require(layout[k] == (expected[-1:] if condition == "single" else expected), "unexpected " + k)
        require(
            layout["cuts"] == cuts
            and layout["upload_tokens"] == [128] * len(cuts)
            and (
                layout["blocks"],
                layout["block_size"],
                layout["max_model_len"],
                layout["inflight"],
                layout["reserve_tokens"],
            )
            == (129, 128, 256, 2, 4),
            "changed capacity",
        )
    require(
        cfgs[0]["edge_prefix_batch"] == cfgs[0]["edge_tail_batch"] == cfgs[1]["ingress_batch"] == 16,
        "changed RPC coalescing limits",
    )
    require(
        design["visible_cards"] == ["0", "1", "2", "3", "4"]
        and design["delays_ms"] == [10]
        and design["arrival_tolerance_ms"] == {"p95": 10, "max": 50},
        "different hardware, network or arrival rule",
    )
    return [cfg["kv_cache_bytes_by_rank"] for cfg in cfgs]


def stage_work(trace, layout, depth):
    cuts, actions = layout["cuts"], trace["actions"]
    bounds = [*cuts, depth - 1]
    stages = {}
    for i, cut in enumerate(cuts):
        name = "B" if i == len(cuts) - 1 else f"A{i + 1}"
        batch = [a for a in actions if a["stage"] == name]
        work = sum(r["prompt"] + len(r["tokens"]) - 1 for r in trace["requests"] if r["cut"] <= cut)
        require(sum(a["tokens"] for a in batch) == work, f"lost or repeated positions in {name}")
        for a in batch:
            limit = layout["decode_tokens"] if a["phase"] == "decode" else layout["tokens"]
            require(len(a["members"]) <= layout["sequences"][i] and a["tokens"] <= limit[i], "batch exceeds limits")
        decode = [a for a in batch if a["phase"] == "decode"]
        stages[name] = {
            "layers": [cut + 1, bounds[i + 1]],
            "calls": len(batch),
            "positions": work,
            "layer_positions": work * (bounds[i + 1] - cut),
            "ms": sum(a["end"] - a["start"] for a in batch),
            "decode_calls": len(decode),
            "decode_members": sum(len(a["members"]) for a in decode),
            "join_calls": sum(0 < a["inherited"] < len(a["members"]) for a in batch),
        }
    return stages


def request_times(rows):
    ttft = stats(q["received"][0] - q["submitted"] for q in rows)
    itl = stats(b - a for q in rows for a, b in zip(q["received"], q["received"][1:]))
    e2e = stats(q["received"][-1] - q["submitted"] for q in rows)
    return {
        "ttft_p50_ms": ttft["p50"],
        "ttft_p95_ms": ttft["p95"],
        "itl_p50_ms": itl["p50"],
        "itl_p95_ms": itl["p95"],
        "itl_p99_ms": itl["p99"],
        "e2e_p95_ms": e2e["p95"],
    }


def native_reference(root):
    rows = list(records(root / "trace-40rps.jsonl"))
    trials = root / "trials/native"
    checkpoint = next(records(trials / "40rps-d10-r1/rank-0.jsonl"))["checkpoint"]
    outputs = {}
    for rep in range(1, 5):
        raw = read_json(trials / f"40rps-d10-r{rep}/result.json")
        outputs[rep] = {r["request"]: r["tokens"] for r in raw["requests"]}
    return rows, outputs, checkpoint


def check_outputs(requests, expected):
    require(len(requests) == len(expected) and {q["id"] for q in requests} == set(expected), "unmatched reference IDs")
    exact = tokens = 0
    differences = []
    for q in requests:
        observed, reference = q["tokens"], expected[q["id"]]
        require(len(observed) == len(reference) == 128, "unequal output lengths")
        mismatches = [i for i, (a, b) in enumerate(zip(observed, reference, strict=True)) if a != b]
        exact += not mismatches
        tokens += len(reference) - len(mismatches)
        if mismatches:
            idx = mismatches[0]
            differences.append([q["id"], idx, observed[idx], reference[idx]])
    return {"exact_sequences": exact, "matching_tokens": tokens, "differences": differences}


def inspect_round(root, directory, design, trace_rows, reference, condition, block, rep, pair, depth, cache):
    native = condition == "native"
    raw = read_json(directory / "result.json")
    d = export_trial(root, directory, design)
    require(d["trace_sha256"] == file_digest(root / "trace-40rps.jsonl"), "wrong trace digest")
    jobs = {j["request"]: j for j in trace_rows}
    first = min(q["scheduled_ns"] for q in raw["requests"])
    for q in raw["requests"]:
        job = jobs[q["request"]]
        require(
            (q["scheduled_ns"] - first, q["edge"], q["cut"], q["prompt_tokens"])
            == (int(job["at_ms"] * 1e6), job["edge"], job["cut"], len(job["prompt_ids"])),
            "trace or schedule changed",
        )
    requests = d["requests"]
    s, link = d["summary"], d["link"]
    require(len(requests) == 64 and s["itl_ms"]["count"] == 8128, "missing client observations")
    require(
        link["one_way_ms"] == 10
        and not link["errors"]
        and all(link[side]["min_ms"] >= 10 for side in ("upload", "download")),
        "incorrect measured relay or delay",
    )
    require(
        all(
            len(a["ranks"]) == 4
            and a["start"] == min(r[0] for r in a["ranks"])
            and a["end"] == max(r[1] for r in a["ranks"])
            for a in d["actions"]
        ),
        "TP4 envelope mismatch",
    )
    cloud = bubbles(d)
    late = stats(q["submitted"] - q["scheduled"] for q in requests)
    source = "native1024" if native else f"{condition}-{block}"
    run = f"{source}/r{rep}"
    result = {
        "condition": condition,
        "source": source,
        "block": block,
        "rep": rep,
        "pair": pair,
        "run": run,
        "sha256": d["trace_sha256"],
        "origin_ns": d["origin_ns"],
        "arrival_p95_ms": late["p95"],
        "arrival_max_ms": late["max"],
        "eligible": late["p95"] <= 10 and late["max"] <= 50,
        **request_times(requests),
        "cloud_s": s["cloud_ms"] / 1000,
        "cloud_union_s": s["busy_union_ms"] / 1000,
        "internal_gap_s": s["internal_gap_ms"] / 1000,
        "wall_s": d["duration_ms"] / 1000,
        "output_tps": 8192_000 / d["duration_ms"],
        "actions": len(d["actions"]),
        "stage": {},
        "edge": {},
        "by_edge": {e: request_times([q for q in requests if q["edge"] == e]) for e in EDGES},
        "link_bytes": [link[name]["bytes"] for name in ("upload", "download")],
        "output_sha256": fingerprint({q["id"]: q["tokens"] for q in requests}),
        "accuracy": check_outputs(requests, reference[1][(pair - 1) % 4 + 1]),
    }
    measured = {"cloud_time": cloud}
    paths = {}
    if not native:
        result["kv_bytes"] = verify_runtime(root, directory, design, condition, reference[2])
        result["stage"] = stage_work(d, design["layout"], depth)
        result["cloud_layer_positions"] = sum(x["layer_positions"] for x in result["stage"].values())
        wires = {q["request"]: q["wire_id"] for q in raw["requests"]}
        steps = {(wires[q["id"]], i) for q in requests for i in range(len(q["steps"]))}
        require(len(steps) == 8192, "expected one full prompt and 127 decode steps per request")
        measured["edge_groups"] = audit_edge_calls(
            records(root / "edge.jsonl"),
            steps,
            {"edge_prefix": 16, "edge_tail": 16},
            design["edge_layout"]["tokens"][-1],
            design["edge_layout"]["decode_tokens"][-1],
        )
        measured["upload_groups"] = upload_groups(
            records(directory / "cloud.jsonl"), set(wires.values()), len(steps), 16
        )
        result["edge"] = {
            name: {k: v for k, v in group.items() if k in ("calls", "work_units", "rpc_ms")}
            for name, group in measured["edge_groups"].items()
        }
        waits = defaultdict(list)
        for q in requests:
            decoded = [dict(zip(STEP_COLUMNS, row, strict=True)) for row in q["steps"]]
            paths[q["id"]] = first_token_path({**q, "steps": decoded})["parts_ms"]
            for step in decoded:
                waits[q["edge"], step["phase"]].append(step["pick"] - step["enqueued"])
        for edge in EDGES:
            for phase in ("prefill", "decode"):
                result["by_edge"][edge][f"{phase}_queue_p95_ms"] = stats(waits[edge, phase])["p95"]
    else:
        result["cloud_layer_positions"] = depth * 16320
    ranked = sorted(requests, key=lambda q: (q["received"][0] - q["submitted"], q["id"]))
    result["p95_request"] = ranked[math.ceil(0.95 * len(ranked)) - 1]["id"]
    result["p95_parts_ms"] = paths.get(result["p95_request"])
    if cache is not None:
        resource = resource_run(d, raw, measured, directory, root, run)
        resource.update(first_paths=paths, model_depth=depth, p95_request=result["p95_request"])
        for small, q in zip(resource["requests"], requests, strict=True):
            small["edge"] = q["edge"]
        (cache / f"{source}-r{rep}.b64").write_text(encode_resources(resource), encoding="ascii")
    return result


def collect_archive(root, condition, block, reference, depth, cache):
    design = read_json(root / "design.json")
    rows = list(records(root / "trace-40rps.jsonl"))
    if condition != "native":
        verify_workload(rows, reference[0], condition)
    dirs = root / "trials" / ("native" if condition == "native" else "fixed-ab")
    results = []
    for rep in range(1, design["repeats"] + 1):
        pair = rep if condition == "native" else (ord(block) - ord("a")) * 2 + rep
        results.append(
            inspect_round(
                root, dirs / f"40rps-d10-r{rep}", design, rows, reference, condition, block, rep, pair, depth, cache
            )
        )
    return results


def summarize(rows, minimum_pairs=4):
    groups = defaultdict(dict)
    for r in rows:
        if r["condition"] in CONDITIONS:
            require(r["condition"] not in groups[r["pair"]], "duplicate condition in a slot")
            groups[r["pair"]][r["condition"]] = r
    require(all(set(g) == set(CONDITIONS) for g in groups.values()), "an unpaired condition is missing")
    included = sorted(i for i, group in groups.items() if all(row["eligible"] for row in group.values()))
    require(len(included) >= minimum_pairs, f"only {len(included)} qualified pairs")
    summary = {}
    for condition in CONDITIONS:
        subset = [groups[i][condition] for i in included]
        summary[condition] = {name: mean(r[name] for r in subset) for name in METRICS}
        summary[condition]["by_edge"] = {
            edge: {k: mean(r["by_edge"][edge][k] for r in subset) for k in subset[0]["by_edge"][edge]} for edge in EDGES
        }
        summary[condition]["by_stage"] = {}
        for name in subset[0]["stage"]:
            vals = [r["stage"][name] for r in subset]
            summary[condition]["by_stage"][name] = {
                "layers": vals[0]["layers"],
                "calls": mean(v["calls"] for v in vals),
                "cloud_s": mean(v["ms"] for v in vals) / 1000,
                "join_calls": mean(v["join_calls"] for v in vals),
                "decode_seq_per_call": sum(v["decode_members"] for v in vals) / sum(v["decode_calls"] for v in vals),
            }
        summary[condition]["edge_rpc"] = {
            part: {
                "calls": mean(r["edge"][part]["calls"] for r in subset),
                "s": mean(r["edge"][part]["rpc_ms"] for r in subset) / 1000,
            }
            for part in subset[0]["edge"]
        }
    return {"included_pairs": included, "cases": summary}


def write_outputs(evidence, rows, summary):
    with (evidence / "rounds.csv").open("w", newline="", encoding="utf-8-sig") as out:
        fields = [
            "condition",
            "source",
            "rep",
            "pair",
            "eligible",
            "selected",
            "arrival_p95_ms",
            "arrival_max_ms",
            *METRICS,
            "exact_sequences",
            "matching_tokens",
        ]
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    **r,
                    **r["accuracy"],
                    "selected": r["condition"] in CONDITIONS and r["pair"] in summary["included_pairs"],
                }
            )
    (evidence / "summary.json").write_text(
        json.dumps({**summary, "rounds": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def analyze(evidence, native, cache):
    depth = read_json(evidence / "runtime.json")["model_layers"]
    require(depth == 28, "unexpected model depth")
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(native) as f:
            f.extractall(root, filter="data")
        reference = native_reference(root)
        rows = collect_archive(root, "native", "history", reference, depth, cache)
    hashes = {native.name: file_digest(native)}
    proof = native.parent.parent / "verification.json"
    if proof.is_file():
        require(read_json(proof)["raw_sha256"][native.name] == hashes[native.name], "historical archive digest changed")
    for path in sorted((evidence / "raw").glob("*.tar.gz")):
        condition, block = path.name.removesuffix(".tar.gz").split("-")
        require(condition in CONDITIONS and len(block) == 1 and block.islower(), "unrecognized archive")
        hashes[path.name] = file_digest(path)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with tarfile.open(path) as f:
                f.extractall(root, filter="data")
            rows.extend(collect_archive(root, condition, block, reference, depth, cache))
        print(f"{path.name}: verified", flush=True)
    result = {
        **summarize(rows),
        "normalized_trace_sha256": fingerprint(normalized_workload(reference[0])),
        "checkpoint": reference[2],
        "archives": hashes,
        "native_archive": Path(os.path.relpath(native, evidence)).as_posix(),
    }
    write_outputs(evidence, rows, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument(
        "--native", type=Path, required=True, help="archived equal-peak native accuracy and timeline reference"
    )
    parser.add_argument("--cache", type=Path, help="write per-replay payloads for the offline resource report")
    args = parser.parse_args()
    analyze(args.evidence, args.native, args.cache)
