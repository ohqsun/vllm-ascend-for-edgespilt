# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.edge_groups import audit_edge_calls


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
