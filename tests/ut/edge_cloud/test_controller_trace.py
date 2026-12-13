# SPDX-License-Identifier: Apache-2.0
import gc
import json
from types import SimpleNamespace

import pytest

from vllm_ascend.edge_cloud.metrics import ControllerEventLog, serving_heap


def test_controller_pauses_keep_records_and_unhook_on_exit(tmp_path):
    path = tmp_path / "timeline.jsonl"
    before = gc.callbacks.copy()
    with pytest.raises(RuntimeError, match="stop"):
        with ControllerEventLog(path) as log:
            assert log._collection in gc.callbacks
            log.threshold_ns = 0
            log._collection("start", {"generation": 2})
            log._collection("stop", {"generation": 2, "collected": 41})
            log("egress", request="r")
            raise RuntimeError("stop")
    assert before == gc.callbacks
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[0] == {"kind": "egress", "request": "r"}
    writes = [r for r in records if r.get("source") == "event_log"]
    assert len(writes) == 1 and writes[0]["event"] == "egress"
    assert writes[0]["start_ns"] <= writes[0]["encoded_ns"] <= writes[0]["end_ns"]
    assert any(r.get("collected") == 41 for r in records)
    assert all(r["end_ns"] >= r["start_ns"] for r in records[1:])


def test_disabled_event_log_does_not_add_collection_callbacks():
    before = gc.callbacks.copy()
    with ControllerEventLog(None) as log:
        assert gc.callbacks == before
        log("ignored")
    assert gc.callbacks == before


@pytest.mark.parametrize("enabled,prior,expected", [(False, 0, []), (True, 17, []),
                                                   (True, 0, ["collect", "freeze", "unfreeze"])])
def test_serve_heap_only_thaws_its_own_generation(monkeypatch, enabled, prior, expected):
    events, actions = [], []
    stub = SimpleNamespace(get_freeze_count=lambda: prior, isenabled=lambda: True,
                           collect=lambda: actions.append("collect"), freeze=lambda: actions.append("freeze"),
                           unfreeze=lambda: actions.append("unfreeze"))
    monkeypatch.setattr("vllm_ascend.edge_cloud.metrics.gc", stub)
    with pytest.raises(RuntimeError, match="stop"):
        with serving_heap(enabled, lambda kind, **info: events.append((kind, info))):
            raise RuntimeError("stop")
    assert actions == expected
    assert len(events) == int(enabled)
    if enabled:
        assert events[0][1]["owned"] is bool(expected)
