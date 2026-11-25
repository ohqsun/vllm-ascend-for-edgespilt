# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.edge_groups import audit_edge_calls
from examples.disaggregated.edge_cloud.trace_analysis.edge_matrix import check_rpc_time, choose_rounds


def test_shared_interval_is_charged_once_and_missing_member_is_rejected():
    units = [dict(request=name, step=0, entry=0, count=2) for name in ("a", "b")]
    events = []
    for index, method in enumerate(("edge_prefix", "edge_tail")):
        span = {"start_ns": 100 + 10 * index, "end_ns": 110 + 10 * index}
        events.append(dict(kind="edge_batch", method=method, members=units, **span))
        events.extend(dict(kind=method, unit=u, **span) for u in units)
    expected = {("a", 0), ("b", 0)}
    limits = {"edge_prefix": 2, "edge_tail": 2}
    data = audit_edge_calls(events, expected, limits, 4)
    assert data["edge_prefix"]["calls"] == 1 and data["edge_prefix"]["work_units"] == 2
    assert data["edge_prefix"]["rpc_ms"] == 10 / 1e6
    with pytest.raises(ValueError, match="cover"):
        audit_edge_calls(events[:-1], expected, limits, 4)
    with pytest.raises(ValueError, match="membership"):
        audit_edge_calls(events, expected, limits, 3)


def test_arrival_filter_keeps_first_valid_rounds_even_when_later_replays_are_faster():
    def row(i, valid, ms):
        return {"round": i, "arrival_within_tolerance": valid, "cloud_time": {"meter_ms": ms},
                "workload_and_client": {"all": {"submission_lateness_ms": {"p95": 1, "max": 2 if valid else 60}}}}
    runs = [("base", [row(1, False, 5), row(2, True, 50)]),
            ("base-extra1", [row(1, True, 100), row(2, True, 1)])]
    chosen, attempts = choose_rounds(runs, 2)
    assert [r["cloud_time"]["meter_ms"] for r in chosen] == [50, 100]
    assert [a["selected"] for a in attempts] == [False, True, True, False]
    with pytest.raises(ValueError, match="insufficient"):
        choose_rounds(runs, 4)


def test_audit_detects_an_edge_batch_over_its_pure_decode_ceiling():
    units = [dict(request=name, step=0, entry=0, count=1, phase="decode") for name in ("a", "b")]
    span = {"start_ns": 1, "end_ns": 2}
    events = [dict(kind="edge_batch", method="edge_tail", members=units, **span)]
    with pytest.raises(ValueError, match="invalid edge batch membership"):
        audit_edge_calls(events, {("a", 0), ("b", 0)}, {"edge_tail": 2}, 8, 1)


def test_rpc_audit_uses_busy_time_once_for_shared_intervals():
    worker = {"prefix_rpc_sum_ms": 20, "prefix_rpc_union_ms": 10}
    check_rpc_time(worker, {"rpc_ms": 10}, "prefix")
    with pytest.raises(ValueError, match="timed edge calls"):
        check_rpc_time(worker, {"rpc_ms": 20}, "prefix")
