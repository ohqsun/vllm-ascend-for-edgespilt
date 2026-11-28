# SPDX-License-Identifier: Apache-2.0
"""Reconcile one measured chunk/ingress case with the matching native repeats."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.disaggregated.edge_cloud.trace_analysis.analyze_run import backend_summary, split_diagnostics, stats
from examples.disaggregated.edge_cloud.trace_analysis.edge_groups import audit_edge_calls
from examples.disaggregated.edge_cloud.trace_analysis.first_token import first_token_path
from examples.disaggregated.edge_cloud.trace_export import export_trial, records


def upload_groups(events, wire_ids, expected, limit):
    """Audit one submission per step, including the legacy single-call path."""
    groups = []
    for event in events:
        if event["kind"] not in ("ingress_batch", "progress_rpc"):
            continue
        requests = event["requests"]
        if not wire_ids.intersection(requests):
            continue
        if not set(requests).issubset(wire_ids) or len(requests) != len(set(requests)):
            raise ValueError("an ingress group straddles trials or duplicates a session")
        if not 1 <= len(requests) <= limit or event["submitted_ns"] < event["start_ns"]:
            raise ValueError("invalid ingress group size or timing")
        groups.append(len(requests))
    if limit == 1 and not groups:
        groups = [1] * expected
    if sum(groups) != expected:
        raise ValueError("ingress groups do not cover every measured step")
    return {"calls": len(groups), "work_units": sum(groups), "size": stats(groups),
            "histogram": dict(sorted(Counter(groups).items())),
            "units_in_multi_request_calls": sum(size for size in groups if size > 1)}


def correctness(result, native):
    other = {row["request"]: row for row in native["requests"]}
    rows = result["requests"]
    if len(rows) != len(other) or {r["request"] for r in rows} != set(other):
        raise ValueError("unpaired request IDs")
    summary = Counter()
    discrepancies = []
    for row in rows:
        name = row["request"]
        ref = other[name]
        if row["expected_integer"] != ref["expected_integer"] or row["cut"] != ref["cut"]:
            raise ValueError("unpaired request or task")
        differences = [i for i, (a, b) in enumerate(zip(row["tokens"], ref["tokens"], strict=True), 1) if a != b]
        summary.update(requests=1, matching_requests=int(not differences), output_tokens=len(row["tokens"]),
                       matching_tokens=len(row["tokens"])-len(differences),
                       correct_tasks=int(row["expected_integer"] == row["first_integer"]),
                       native_correct_tasks=int(ref["expected_integer"] == ref["first_integer"]))
        if differences:
            first = differences[0]
            discrepancies.append({"request": name, "cut": row["cut"], "first_output_1based": first,
                                  "mismatches": len(differences), "split_id": row["tokens"][first-1],
                                  "native_id": ref["tokens"][first-1]})
    return {**summary, "differences": discrepancies}


def comparable_layout(layout, vary_split_kv, *, vary_edge_width=False):
    # The native engine allocates its own KV cache and never reads split page counts.
    result = {key: value for key, value in layout.items() if not (vary_split_kv and key == "blocks")}
    if vary_edge_width:
        result["sequences"] = result["sequences"][:-1]
    return result


def analyze(root, native_root, *, vary_split_kv=False, first_token_paths=False, vary_edge_width=False):
    from examples.disaggregated.edge_cloud.network_summary import paired_round

    design = json.loads((root/"design.json").read_bytes())
    native_design = json.loads((native_root/"design.json").read_bytes())
    if native_design["condition"] != "native":
        raise ValueError("comparison requires a native reference")
    vary_split_kv = vary_split_kv and design["condition"] != "native"
    for key in ("model", "dtype", "tp", "visible_cards", "memory_fraction", "delays_ms", "repeats"):
        if design[key] != native_design[key]:
            raise ValueError(f"different comparison configuration for {key}")
    if comparable_layout(design["layout"], vary_split_kv) != comparable_layout(native_design["layout"], vary_split_kv):
        raise ValueError("different cloud layouts for paired replays")
    edge_layout = design.get("edge_layout", design["layout"])
    native_edge_layout = native_design.get("edge_layout", native_design["layout"])
    width = vary_edge_width and design["condition"] != "native"
    if comparable_layout(edge_layout, vary_split_kv, vary_edge_width=width) != comparable_layout(
        native_edge_layout, vary_split_kv, vary_edge_width=width
    ):
        raise ValueError("different edge layouts for paired replays")
    trace_hash = hashlib.sha256((root/"trace-40rps.jsonl").read_bytes()).hexdigest()
    if trace_hash != hashlib.sha256((native_root/"trace-40rps.jsonl").read_bytes()).hexdigest():
        raise ValueError("different arrival trace")
    case = design["condition"]
    split = case != "native"
    backend = "fixed-ab" if split else "native"
    rounds = []
    for repeat in range(1, design["repeats"]+1):
        name = f"40rps-d{design['delays_ms'][0]:g}-r{repeat}"
        directory = root/"trials"/backend/name
        result = json.loads((directory/"result.json").read_bytes())
        native = json.loads((native_root/"trials"/"native"/name/"result.json").read_bytes())
        if not (trace_hash == result["trace_sha256"] == native["trace_sha256"]):
            raise ValueError("result belongs to another trace")
        trace = export_trial(root, directory, design)
        for r in trace["requests"]:
            r["steps"] = [dict(zip(trace["step_columns"], row, strict=True)) for row in r["steps"]]
        counts = Counter(r["cut"] for r in trace["requests"])
        if counts != {c: 16 for c in design["layout"]["cuts"]} or any(
            r["prompt"] != 128 or len(r["tokens"]) != 128 for r in trace["requests"]
        ):
            raise ValueError("incomplete balanced 128/128 workload")
        detail = backend_summary(trace)
        work = detail["workload_and_client"]["all"]
        late = work["submission_lateness_ms"]
        detail.update(round=repeat, accuracy=correctness(result, native),
                      arrival_within_tolerance=all(late[p] <= v for p,v in design["arrival_tolerance_ms"].items()))
        if split:
            detail["comparison"] = paired_round(result, native, design["tp"])
            config = result["device"]["configuration"]
            edge_config = next(records(root/"edge.jsonl"))
            if first_token_paths:
                detail["first_token_requests"] = [first_token_path(request) for request in trace["requests"]]
                detail["kv_cache_bytes_by_rank"] = {"edge": edge_config.get("kv_cache_bytes_by_rank"),
                                                    "cloud": config.get("kv_cache_bytes_by_rank")}
            for measured, intended in ((config["layout"], design["layout"]), (edge_config["layout"], edge_layout)):
                if any(measured.get(key) != value for key, value in intended.items()):
                    raise ValueError("measured stage capacities or layout differ from the design")
            if config["ingress_batch"] != design["ingress_batch"] or edge_config["prefill_chunk"] != design["prefill_chunk"]:
                raise ValueError("configured cloud or edge differs from experimental condition")
            limits = {method: design.get(method + "_batch", 1) for method in ("edge_prefix", "edge_tail")}
            if any(edge_config.get(method + "_batch", 1) != cap for method, cap in limits.items()):
                raise ValueError("configured edge batching differs from experimental condition")
            wires = {r["request"]: r["wire_id"] for r in result["requests"]}
            step_keys = {(wires[r["id"]], index) for r in trace["requests"] for index in range(len(r["steps"]))}
            sequence_limit = edge_layout["sequences"][-1]
            decode_tokens = edge_layout.get("decode_tokens")
            detail["edge_groups"] = audit_edge_calls(records(root/"edge.jsonl"), step_keys,
                {k: min(v, sequence_limit) for k, v in limits.items()}, edge_layout["tokens"][-1],
                decode_tokens[-1] if decode_tokens is not None else None)
            detail.update(split_diagnostics(trace, design["layout"]))
            expected = sum(len(r["steps"]) for r in trace["requests"])
            detail["upload_groups"] = upload_groups(records(directory/"cloud.jsonl"),
                {r["wire_id"] for r in result["requests"]}, expected, design["ingress_batch"])
        rounds.append(detail)
    return {"case": case, "trace_sha256": trace_hash, "design": design, "rounds": rounds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vary-split-kv", action="store_true",
                        help="Allow split-only KV page counts to vary against the same native run")
    parser.add_argument("--first-token-paths", action="store_true",
                        help="Reconcile every split TTFT with its edge, admission, transport and cloud timings")
    parser.add_argument("--vary-edge-width", action="store_true",
                        help="Allow a different last edge sequence cap against a native run with no edge executor")
    args = parser.parse_args()
    result = analyze(args.root, args.native, vary_split_kv=args.vary_split_kv, first_token_paths=args.first_token_paths,
                     vary_edge_width=args.vary_edge_width)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=args.output.parent) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(args.output)
    print(result["case"], [round(r["cloud_time"]["meter_ms"]/1000, 3) for r in result["rounds"]], flush=True)


if __name__ == "__main__":
    main()
