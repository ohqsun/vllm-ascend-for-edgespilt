# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.edge_cloud.cloud import Cloud
from vllm_ascend.edge_cloud.protocol import Layout, Message, Work


@pytest.mark.parametrize("enabled", [False, True])
def test_freeze_rechecks_latest_unoffered_steps_once(enabled):
    layout = Layout((2, 4), (4, 8), (4, 8), frozen_cycle_graph=True, recheck_before_freeze=enabled)
    model = SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=1), dtype=SimpleNamespace(itemsize=2))
    engine = SimpleNamespace(layout=layout, config=SimpleNamespace(model_config=model), rpc=Mock(return_value=[1024]*4))
    log = Mock()
    cloud = Cloud(engine, "weights", observe=log)
    units = []
    for rid in ("older", "early", "late", "missing"):
        cloud.open(b"edge", Message("open", rid, model_key="weights", entry=0, length=2))
        cloud.admit(Mock())
        unit = Work(rid, 0, 0, 0, 1, "decode", True)
        cloud.ledger.begin(unit)
        units.append((unit, ()))
    cloud.submit_inputs(units[:1])
    cloud.submit_inputs(units[1:])
    engine.rpc.return_value = [{"early": 1} for _ in range(4)]
    cloud.ready()
    engine.rpc.reset_mock()
    engine.rpc.return_value = [{"late": 2, "missing": 2}] * 3 + [{"late": 2}]
    cloud.dispatch()
    calls = [c.args for c in engine.rpc.call_args_list if c.args[0] == "input_ready"]
    assert calls == ([("input_ready", ["late", "missing"])] if enabled else [])
    batch = list(cloud.inflight.values())[-1].members
    assert {u.request for u in batch} == ({"early","late"} if enabled else {"early"})
    checks = [c.kwargs for c in log.call_args_list if c.args[0] == "freeze_recheck"]
    if enabled:
        assert checks[0]["offered"] == [("late", 0)]
        assert checks[0]["cycle"] == list(cloud.inflight)[-1][0]
        assert cloud.recheck_latest_batch() is None
    else:
        assert not checks
