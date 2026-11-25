# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.capacity_matrix import count_plans


def plan(stage, phases, counts, blocked=None):
    members = [{"phase": p, "count": n} for p, n in zip(phases, counts, strict=True)]
    return {"kind": "plan", "action": {"stage": stage, "members": members},
            "waiting_head": "waiting" if blocked else None,
            **({"blocked_by": {"reason": blocked}} if blocked else {})}


def test_capacity_counts_distinguish_absent_work_and_frozen_limits():
    layout = {"tokens": [2, 4, 6, 8], "sequences": [1, 2, 3, 4]}
    events = [plan(stage, ["decode"], [1]) for stage in range(4)]
    events.extend([plan(3, ["decode"] * 4, [1] * 4, "sequence_limit"),
                   plan(3, ["prefill", "decode"], [7, 1], "token_limit")])
    counts = count_plans(events, layout)
    assert counts["B"]["plans"] == 3
    assert counts["B"]["decode_at_sequence_cap"] == counts["B"]["decode_below_cap_empty_entry"] == 1
    assert counts["B"]["at_token_cap"] == counts["B"]["head_reason_token_limit"] == 1
    assert counts["B"]["decode_below_cap_waiting_head"] == 0


def test_capacity_counts_reject_an_oversized_frozen_batch():
    with pytest.raises(ValueError, match="exceeds"):
        count_plans([plan(0, ["prefill"], [3])], {"tokens": [2], "sequences": [1]})
