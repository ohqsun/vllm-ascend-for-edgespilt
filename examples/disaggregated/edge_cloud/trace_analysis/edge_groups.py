# SPDX-License-Identifier: Apache-2.0
"""Reconcile per-request edge intervals against the actual serialized RPCs."""

from collections import Counter, defaultdict

from .analyze_run import stats


def audit_edge_calls(events, expected_steps, limits, token_limit, decode_limit=None):
    traces = {method: {} for method in limits}
    batches = {}
    wire_ids = {wire for wire, _ in expected_steps}
    for event in events:
        method = event["kind"]
        if method == "edge_batch":
            members = event["members"]
            if not any(u["request"] in wire_ids for u in members):
                continue
            method = event["method"]
        elif method in traces and event["unit"]["request"] in wire_ids:
            members = [event["unit"]]
        else:
            continue
        span = (event["start_ns"], event["end_ns"])
        keys = [(u["request"], u["step"]) for u in members]
        if not set(keys) <= expected_steps or span[1] < span[0]:
            raise ValueError("invalid edge group interval or work")
        if event["kind"] == "edge_batch":
            cap = token_limit
            if decode_limit is not None and all(u["phase"] == "decode" for u in members):
                cap = decode_limit
            if (span in batches or not 1 <= len(keys) <= limits[method]
                    or len({k[0] for k in keys}) != len(keys)
                    or sum(u["count"] for u in members) > cap
                    or (method == "edge_prefix" and len({u["entry"] for u in members}) != 1)):
                raise ValueError("invalid edge batch membership")
            batches[span] = (method, members)
        else:
            if keys[0] in traces[method]:
                raise ValueError("repeated edge step")
            traces[method][keys[0]] = (span, members[0])

    grouped = bool(batches) or max(limits.values()) > 1
    for method, steps in traces.items():
        if steps.keys() != expected_steps:
            raise ValueError("edge calls do not cover every request step")
        if not grouped:
            for span, unit in steps.values():
                if span in batches:
                    raise ValueError("two legacy calls share an interval")
                batches[span] = (method, [unit])

    sizes, times = defaultdict(list), defaultdict(list)
    prior_end = None
    for (start, end), (method, members) in sorted(batches.items()):
        if prior_end is not None and start < prior_end:
            raise ValueError("edge calls overlap on the serial device executor")
        prior_end = end
        for unit in members:
            key = (unit["request"], unit["step"])
            if traces[method].pop(key, None) != ((start, end), unit):
                raise ValueError("edge RPC differs from its member trace")
        sizes[method].append(len(members))
        times[method].append((end - start) / 1e6)
    if any(traces.values()):
        raise ValueError("missing edge group for a measured step")
    return {method: {"calls": len(sizes[method]), "work_units": sum(sizes[method]),
                     "size": stats(sizes[method]), "size_histogram": dict(sorted(Counter(sizes[method]).items())),
                     "rpc_ms": sum(times[method]), "duration_ms": stats(times[method])}
            for method in limits}
