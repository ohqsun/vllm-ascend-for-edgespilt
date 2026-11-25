# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.capacity_matrix import checked_design, count_plans
from examples.disaggregated.edge_cloud.trace_analysis.chunk_case import comparable_layout


def test_native_comparison_only_relaxes_the_split_page_count_on_request():
    base = {"blocks": 65, "block_size": 128, "sequences": [12, 24, 36, 48]}
    grown = {**base, "blocks": 129}
    assert comparable_layout(base, False) != comparable_layout(grown, False)
    assert comparable_layout(base, True) == comparable_layout(grown, True)
    assert comparable_layout(base, True) != comparable_layout({**grown, "block_size": 64}, True)
    wider = {**grown, "sequences": [12, 24, 36, 64]}
    assert comparable_layout(base, True) != comparable_layout(wider, True)
    assert comparable_layout(base, True, vary_edge_width=True) == comparable_layout(wider, True, vary_edge_width=True)
    assert comparable_layout(base, True, vary_edge_width=True) != comparable_layout(
        {**wider, "sequences": [13, 24, 36, 64]}, True, vary_edge_width=True)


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


def test_frozen_pure_decode_obeys_its_own_ceiling_inside_the_larger_envelope():
    layout = {"tokens": [4, 8, 12, 16], "sequences": [3, 4, 5, 6], "decode_tokens": [1, 2, 3, 4]}
    others = [plan(stage, ["decode"], [1]) for stage in (1, 2, 3)]
    mixed = plan(0, ["decode", "prefill"], [1, 3])
    assert count_plans([mixed, *others], layout)["A1"]["max_tokens"] == 4
    with pytest.raises(ValueError, match="exceeds stage limits"):
        count_plans([plan(0, ["decode", "decode"], [1, 1]), *others], layout)


def test_explicit_baseline_uses_the_physical_edge_layout():
    edge = {"tokens": [16, 32, 48, 64], "sequences": [4, 8, 12, 16], "blocks": 65}
    cloud = {**edge, "upload_tokens": list(edge["tokens"])}
    design = dict(dtype="float16", tp=4, delays_ms=[10], repeats=1, warmup_round="warmup", rates=["40rps"],
                  model="qwen", memory_fraction=0.9, visible_cards=list(range(5)), input_tokens_per_request=128,
                  output_tokens_per_request=128, arrival_tolerance_ms={"p95": 10, "max": 50}, condition="native",
                  edge_layout=edge, layout=cloud)
    ref = {"design": design, "case": "native", "trace_sha256": "trace", "rounds": [{"round": 1}]}
    checked_design(ref, ref, True, 1)
    grown = {**cloud, "tokens": [32, 64, 96, 128], "sequences": [8, 16, 24, 32]}
    checked_design({**ref, "design": {**design, "layout": grown}}, ref, True, 2)
    with pytest.raises(ValueError, match="non-batch cloud resources"):
        checked_design({**ref, "design": {**design, "layout": {**grown, "blocks": 129}}}, ref, True, 2)
