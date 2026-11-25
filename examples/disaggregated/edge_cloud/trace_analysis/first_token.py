# SPDX-License-Identifier: Apache-2.0
"""Attribute each client's time to first token to consecutive same-host events."""
import math


def first_token_path(request):
    session = request["session"]
    prefill = [step for step in request["steps"] if step["phase"] == "prefill"]
    if not prefill or sum(step["count"] for step in prefill) != request["prompt"] or [
        i for i, step in enumerate(prefill) if step["emit"]
    ] != [len(prefill) - 1]:
        raise ValueError("incomplete first-token prefill")
    cursor = request["submitted"]
    parts = {}

    def advance(name, end):
        nonlocal cursor
        if end is None or not math.isfinite(end) or end < cursor:
            raise ValueError(f"unordered or missing first-token event for {request['id']} at {name}")
        parts[name] = parts.get(name, 0.0) + (end - cursor)
        cursor = end

    for label, key in (("client_to_edge", "edge_received"), ("edge_kv_wait", "edge_kv_admitted"),
                       ("open_uplink", "cloud_open"), ("cloud_kv_wait", "cloud_admitted"),
                       ("accept_downlink", "edge_session_accepted")):
        advance(label, session[key])
    for step in prefill:
        for label, key in (("handoffs", "prefix_queue"), ("edge_dispatch_wait", "prefix_start"),
                           ("edge_rpc", "prefix_end"), ("handoffs", "upload"),
                           ("upload_to_ingress", "ingress"), ("cloud_input_ready", "enqueued"),
                           ("entry_fcfs", "pick"), ("picked_to_egress", "egress"),
                           ("egress_to_tail", "tail_queue"), ("edge_dispatch_wait", "tail_start"),
                           ("edge_rpc", "tail_end"), ("handoffs", "done")):
            advance(label, step[key])
    advance("first_token_delivery", request["received"][0])
    ttft = cursor - request["submitted"]
    if not math.isclose(sum(parts.values()), ttft, abs_tol=1e-6):
        raise ValueError("first-token components do not reconcile")
    return {"request": request["id"], "cut": request["cut"], "scheduled_ms": request["scheduled"],
            "ttft_ms": ttft, "chunks": len(prefill), "parts_ms": parts}
