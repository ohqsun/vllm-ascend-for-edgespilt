# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.chunk_case import correctness, upload_groups
from examples.disaggregated.edge_cloud.trace_analysis.chunk_matrix import case_summary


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


def test_joint_progress_reports_uploads_in_the_same_step_accounting():
    event = {"kind": "progress_rpc", "requests": ["a", "b"], "start_ns": 10, "submitted_ns": 20}
    assert upload_groups([event], {"a", "b"}, 2, 16)["work_units"] == 2


def test_reports_actual_generated_token_differences_apart_from_task_score():
    row = {"request": "a", "cut": 2, "tokens": [2, 4], "first_integer": 7, "expected_integer": 7}
    native = {"requests": [row]}
    observed = {"requests": [{**row, "tokens": [2, 5]}]}
    result = correctness(observed, native)
    assert result["matching_requests"] == 0
    assert result["matching_tokens"] == result["correct_tasks"] == 1
    assert result["differences"] == [{"request": "a", "cut": 2, "first_output_1based": 2,
                                      "mismatches": 1, "split_id": 5, "native_id": 4}]


def test_matrix_keeps_the_range_and_mean_of_per_round_percentiles():
    def round_data(scale):
        latency = {"p50": scale, "p95": 2*scale, "p99": 3*scale, "max": 4*scale}
        work = {"ttft_ms": latency, "itl_ms": latency, "prefill_steps": 1}
        return {"workload_and_client": {"all": {**work, "submission_lateness_ms": latency}, "2": work},
                "stages": {"forward": {"all": {"calls": 10}, "decode": {"mean_sequences": 3, "max_sequences": 4}}},
                "cloud_time": {"meter_ms": 1000*scale, "client_window_ms": 1010*scale,
                               "client_window_internal_gap_ms": 10*scale},
                "client_output_tokens_per_s": 100, "arrival_within_tolerance": True,
                "accuracy": {"requests": 1, "matching_requests": 1, "output_tokens": 2,
                             "matching_tokens": 2, "correct_tasks": 1}}

    result = case_summary([round_data(2), round_data(6)], [2])
    assert result["metrics"]["cloud_s"]["rounds"] == [2, 6]
    assert result["by_cut"]["2"]["itl_ms_p95"] == {"mean": 8, "min": 4, "max": 12, "rounds": [4, 12]}
    assert result["accuracy"]["matching_tokens"] == 4
