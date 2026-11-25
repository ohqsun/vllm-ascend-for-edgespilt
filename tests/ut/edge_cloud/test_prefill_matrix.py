# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from examples.disaggregated.edge_cloud.trace_analysis.prefill_matrix import check_design, first_token_witness


def test_first_token_witness_uses_one_request_and_checks_all_chunk_paths():
    paths = [dict(request=str(i), chunks=2, ttft_ms=i, parts_ms={"entry_fcfs": i}) for i in range(64)]
    row = {"first_token_requests": list(reversed(paths)),
           "workload_and_client": {"all": {"ttft_ms": {"p95": 60}}}}
    assert first_token_witness(row, 64)["request"] == "60"
    paths[1]["chunks"] = 1
    with pytest.raises(ValueError, match="inconsistent prefill path"):
        first_token_witness(row, 64)


def test_equal_session_native_reference_changes_only_the_last_sequence_limit():
    configs = Path(__file__).resolve().parents[3] / "examples/disaggregated/edge_cloud/prefill-layouts"
    design = dict(dtype="float16", tp=4, model="qwen", visible_cards=list(range(5)), memory_fraction=.9,
                  delays_ms=[10], rates=["40rps"], repeats=4, warmup_round="warmup",
                  input_tokens_per_request=128, output_tokens_per_request=128, arrival_tolerance_ms={},
                  condition="native", layout=json.loads((configs/"cloud.json").read_bytes()),
                  edge_layout=json.loads((configs/"edge.json").read_bytes()))
    record = {"trace_sha256": "trace", "design": design}
    design["layout"]["sequences"][-1] = 64
    check_design(record, record, "large", None, native_64=True)
    with pytest.raises(ValueError, match="stage capacity"):
        check_design(record, record, "large", None)
    with pytest.raises(ValueError, match="must be native"):
        check_design(record, record, "large", 128, native_64=True)
