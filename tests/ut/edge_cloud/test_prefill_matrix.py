# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.prefill_matrix import first_token_witness


def test_first_token_witness_uses_one_request_and_checks_all_chunk_paths():
    paths = [dict(request=str(i), chunks=2, ttft_ms=i, parts_ms={"entry_fcfs": i}) for i in range(64)]
    row = {"first_token_requests": list(reversed(paths)),
           "workload_and_client": {"all": {"ttft_ms": {"p95": 60}}}}
    assert first_token_witness(row, 64)["request"] == "60"
    paths[1]["chunks"] = 1
    with pytest.raises(ValueError, match="inconsistent prefill path"):
        first_token_witness(row, 64)
