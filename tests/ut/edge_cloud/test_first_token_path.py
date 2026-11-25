# SPDX-License-Identifier: Apache-2.0
import pytest

from examples.disaggregated.edge_cloud.trace_analysis.first_token import first_token_path


def example():
    session = dict(edge_received=1, edge_kv_admitted=21, cloud_open=25,
                   cloud_admitted=26, edge_session_accepted=30)
    fields = ("prefix_queue", "prefix_start", "prefix_end", "upload", "ingress", "enqueued",
              "pick", "egress", "tail_queue", "tail_start", "tail_end", "done")
    steps = [dict(phase="prefill", count=2, emit=(i == 1), **dict(zip(fields, range(start, start+12), strict=True)))
             for i, start in enumerate((31, 45))]
    return dict(id="r", cut=2, scheduled=0, submitted=0, prompt=4, session=session,
                steps=[*steps, {"phase": "decode"}], received=[59, 90])


def test_first_token_segments_are_additive_for_chunked_prefill():
    r = first_token_path(example())
    assert r["ttft_ms"] == sum(r["parts_ms"].values()) == 59
    assert r["chunks"] == 2
    assert r["parts_ms"]["edge_kv_wait"] == 20
    assert r["parts_ms"]["edge_dispatch_wait"] == r["parts_ms"]["edge_rpc"] == 4
    assert r["parts_ms"]["first_token_delivery"] == 3


def test_unordered_or_incomplete_first_token_path_is_rejected():
    r = example()
    r["session"]["edge_kv_admitted"] = None
    with pytest.raises(ValueError, match="unordered or missing"):
        first_token_path(r)
    r = example()
    r["steps"][0]["emit"] = True
    with pytest.raises(ValueError, match="incomplete"):
        first_token_path(r)
