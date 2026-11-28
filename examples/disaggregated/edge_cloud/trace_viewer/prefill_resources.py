# SPDX-License-Identifier: Apache-2.0
"""Collect resource intervals through the last client token of one measured replay."""

import base64
import gzip
import json
import math

from ..trace_analysis.suffix_audit import require
from ..trace_export import STEP_COLUMNS, records
from .batching_data import edge_calls


def resource_run(trace, raw, measured, trial, root, key):
    split = trace["backend"] == "fixed-ab"
    indexed = {r["wire_id"]: i for i, r in enumerate(raw["requests"])}
    origin = int(trace["origin_ns"])
    compact = {name: trace[name] for name in (
        "backend", "trial", "origin_ns", "duration_ms", "cuts", "tp", "trace_sha256",
        "actions", "gaps", "summary", "queue", "client_pending", "link_chunks", "link_chunk_columns",
    )}
    compact.update(run=key, step_columns=["upload", "ingress"], requests=[])
    cols = [STEP_COLUMNS.index(name) for name in compact["step_columns"]]
    for request, source in zip(trace["requests"], raw["requests"], strict=True):
        require(request["id"] == source["request"], "client identity changed")
        compact["requests"].append({
            "id": request["id"], "wire": source["wire_id"], "cut": request["cut"],
            "submitted": request["submitted"], "received": request["received"],
            "session": request["session"],
            "steps": [[row[i] for i in cols] for row in request["steps"]] if split else [],
        })
    require(len(trace["link_chunks"]) == sum(trace["link"][side]["chunks"] for side in ("upload", "download")),
            "missing TCP relay intervals")
    if split:
        compact["edge_calls"] = edge_calls(trace, measured["edge_groups"], root / "edge.jsonl", indexed, True)
        uploads = []
        for event in records(trial / "cloud.jsonl"):
            if event["kind"] not in ("ingress_batch", "progress_rpc"):
                continue
            members = event["requests"]
            if not any(wire in indexed for wire in members):
                continue
            require(all(wire in indexed for wire in members), "ingress batch crosses replays")
            require(event["submitted_ns"] >= event["start_ns"], "reversed input RPC")
            uploads.append([(event["start_ns"] - origin) / 1e6, (event["submitted_ns"] - origin) / 1e6,
                            [indexed[wire] for wire in members], event["kind"]])
        require(len(uploads) == measured["upload_groups"]["calls"] and
                sum(len(row[2]) for row in uploads) == measured["upload_groups"]["work_units"],
                "input RPC counts disagree with source")
        compact["input_calls"] = uploads
    cloud = measured["cloud_time"]
    for field, source in (("wall_ms", "client_window_ms"), ("busy_union_ms", "client_window_device_union_ms"),
                          ("internal_gap_ms", "client_window_internal_gap_ms")):
        require(math.isclose(trace["summary"][field], cloud[source], abs_tol=0.001),
                f"{key}: resource coverage differs for {field}")
    return compact


def encode_resources(resource):
    raw = json.dumps(resource, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=4, mtime=0)).decode("ascii")
