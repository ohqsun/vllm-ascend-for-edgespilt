# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest

from examples.disaggregated.edge_cloud.network_summary import summarize
from vllm_ascend.edge_cloud.replay import latency


def test_warmup_exclusion_trace_identity_and_token_comparison(tmp_path):
    layout = {"cuts": [2], "tokens": [4], "sequences": [4]}
    design = {"tp": 1, "rates": ["one"], "delays_ms": [0], "layout": layout, "repeats": 2}
    (tmp_path / "design.json").write_text(json.dumps(design))
    trace = tmp_path / "trace-one.jsonl"
    trace.write_bytes(b"test trace\n")
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    common = {"tp": 1, "dtype": "float16", "checkpoint": "test", "max_model_len": 16, "memory_fraction": 0.9}
    wire = {"chunks": 1, "bytes": 128, "min_ms": 0, "mean_ms": 0, "max_ms": 0}
    link = {"one_way_ms": 0, "errors": [], "upload": wire, "download": wire,
            "resets": 0, "forced_closes": 0, "connections": 1}

    edge_events = []
    for repeat in range(3):
        wire_id = f"id{repeat}"
        unit = {"request": wire_id, "step": 0}
        for side in ("prefix", "tail"):
            edge_events.extend([{"kind": f"{side}_queue", "unit": unit, "ns": 7},
                                {"kind": f"edge_{side}", "unit": unit, "start_ns": 1000007}])
        for backend in ("fixed-ab", "native"):
            times = [1000000, 3000000] if repeat else [9000000, 99000000]
            row = {"request": "one", "wire_id": wire_id, "cut": 2, "prompt_tokens": 2, "submitted_ns": 0,
                   "scheduled_ns": 0, "received_ns": times, "ttft_ms": None, "itl_ms": None,
                   "first_integer": 5, "expected_integer": 5, "tokens": [1, 2]}
            device = {"actions": 1}
            if backend == "fixed-ab":
                device.update(configuration={**common, "layout": layout, "hardware": [["test"]]},
                              cloud_npu_ms=[5000, 10, 30][repeat],
                              by_stage={"0": {"tokens": [1], "npu_ms": 1}},
                              by_entry={"0": {"queue_ms": [1], "ready_to_first_ms": [2], "after_pick_ms": [1]}})
            else:
                if repeat == 2:
                    row["tokens"] = [1, 3]
                device.update(configuration=[{**common, "rank": 0, "npu": "test", "prefix_caching": False,
                                              "sequence_limit": 4, "token_limit": 4}],
                              cloud_npu_ms=40, processed_positions={wire_id: 3})
            trial = tmp_path / "trials" / backend / f"one-d0-r{repeat}"
            trial.mkdir(parents=True)
            result = {"backend": backend, "trace_sha256": digest, "requests": [row],
                      "by_cut": latency([row]), "device": device}
            (trial / "result.json").write_text(json.dumps(result))
            (trial / "link.json").write_text(json.dumps(link))

    (tmp_path / "edge.jsonl").write_text("\n".join(map(json.dumps, edge_events)))
    condition = summarize(tmp_path)["conditions"]["one-d0"]
    assert condition["cloud_change_pct"] == -50
    assert condition["split"]["ttft_ms"]["count"] == 2 and condition["split"]["ttft_ms"]["max"] == 1
    assert condition["split"]["itl_ms"]["max"] == 2 and condition["matching_tokens"] == 3
    assert condition["matching_requests"] == 1
    assert condition["split"]["edge_queue_ms"]["tail"]["p95"] == 1
    assert condition["rounds"][1]["token_mismatch_requests"] == ["one"]
    assert condition["rounds"][0]["all_split_slos_met"] is None
    assert condition["rounds"][0]["native_lateness_ms"]["max"] == 0
    trace.write_bytes(b"changed")
    with pytest.raises(ValueError, match="arrival trace changed"):
        summarize(tmp_path)
