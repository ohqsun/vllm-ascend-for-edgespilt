# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.suffix_audit import native_events, split_coverage, split_events


def split_trace():
    prefill = {"request": "r", "step": 0, "start": 0, "count": 2, "phase": "prefill"}
    decode = {"request": "r", "step": 1, "start": 2, "count": 1, "phase": "decode"}
    trace = []
    for cycle, unit in enumerate((prefill, decode)):
        trace.append({"kind": "ingress", "unit": unit})
        action = {"stage": 3, "cycle": cycle, "members": [unit]}
        trace.append({"kind": "plan", "action": action, "waiting_head": None})
        trace.append({"kind": "completed", "action": action,
                      "ranks": [{"s_ns": 11 + cycle * 30, "e_ns": 22 + cycle * 30},
                                {"s_ns": 10 + cycle * 30, "e_ns": 21 + cycle * 30}]})
    return trace


def test_split_coverage_and_group_timer():
    work, timing, headroom = split_events(split_trace(), 2, 3, 16)
    assert split_coverage(work, {"r": (2, 2)}) == {
        "positions": 3, "prompt_positions": 2, "decode_positions": 1, "unique_upload_steps": 2, "unique_B_steps": 2,
    }
    result = timing.result()
    assert result["calls"] == 2
    assert result["cumulative_s"] == result["envelope_union_s"] == 24 / 1e9
    assert result["sum_max_rank_s"] == 22 / 1e9
    assert result["pure_decode_by_batch_size"] == {1: {"calls": 1, "mean_ms": 12 / 1e6}}
    assert headroom == {"empty_deep_entry": 1, "waiting_deep_entry": 0, "waiting_head_reasons": {}}


def test_duplicate_execution_even_in_a_new_cycle_fails():
    trace = split_trace()
    duplicate = {**trace[-1], "action": {**trace[-1]["action"], "cycle": 9}}
    plan = {"kind": "plan", "action": duplicate["action"], "waiting_head": None}
    with pytest.raises(ValueError, match="repeated or unpaired B"):
        split_events([*trace, plan, duplicate], 2, 3, 16)


def test_missing_work_and_position_holes_fail():
    with pytest.raises(ValueError, match="work missing"):
        split_events(split_trace()[:-1], 2, 3, 16)
    work, _, _ = split_events(split_trace(), 2, 3, 16)
    work["r", 1] = {**work["r", 1], "start": 3}
    with pytest.raises(ValueError, match="overlapping or missing B positions"):
        split_coverage(work, {"r": (2, 2)})


def test_native_batch_counts_forward_and_sample_once_over_all_ranks():
    event = {"scheduled_tokens": {"cmpl-r-0": 2}, "forward_start": 10, "forward_end": 28,
             "sample_start": 26, "sample_end": 33}
    rank1 = {**event, "forward_end": 30}
    batches = {7: {0: event, 1: rank1}}
    result = native_events(batches, {"r": (2, 1)}, 2)
    assert result["calls"] == 1 and result["cumulative_s"] == 27 / 1e9
    assert result["positions"] == 2 and result["envelope_union_s"] == 23 / 1e9
    with pytest.raises(ValueError, match="incomplete native TP"):
        native_events({7: {0: event}}, {"r": (2, 1)}, 2)
