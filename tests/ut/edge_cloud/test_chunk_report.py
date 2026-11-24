# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.chunk_case import correctness, upload_groups


def test_group_counts_include_singletons_and_check_coverage():
    def event(names):
        return {"kind": "ingress_batch", "requests": names, "start_ns": 1, "submitted_ns": 2}

    events = [event(["a", "b"]), event(["a"]), event(["unrelated"])]
    groups = upload_groups(events, {"a", "b"}, 3, 16)
    assert groups["histogram"] == {1: 1, 2: 1} and groups["units_in_multi_request_calls"] == 2
    assert upload_groups([], {"a"}, 5, 1)["calls"] == 5
    with pytest.raises(ValueError, match="cover"):
        upload_groups(events, {"a", "b"}, 4, 16)
    with pytest.raises(ValueError, match="straddles"):
        upload_groups(events, {"a"}, 2, 16)


def test_reports_actual_generated_token_differences_apart_from_task_score():
    row = {"request": "a", "cut": 2, "tokens": [2, 4], "first_integer": 7, "expected_integer": 7}
    native = {"requests": [row]}
    observed = {"requests": [{**row, "tokens": [2, 5]}]}
    result = correctness(observed, native)
    assert result["matching_requests"] == 0
    assert result["matching_tokens"] == result["correct_tasks"] == 1
    assert result["differences"] == [{"request": "a", "cut": 2, "first_output_1based": 2,
                                      "mismatches": 1, "split_id": 5, "native_id": 4}]
