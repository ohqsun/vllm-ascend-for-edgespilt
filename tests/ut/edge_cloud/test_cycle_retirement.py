# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.edge_cloud.cloud import Cloud
from vllm_ascend.edge_cloud.protocol import Layout, Message, Work
from vllm_ascend.edge_cloud.transport import unpack


@pytest.mark.parametrize("entry", [0, 1, 2, 3])
def test_one_retirement_rpc_returns_ordered_stages_and_rank_zero_output(entry):
    layout = Layout((2, 4, 6, 8), (1, 2, 3, 4), (1, 2, 3, 4),
                    frozen_cycle_graph=True, retire_cycle_together=True)
    model = SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=1),
                            dtype=SimpleNamespace(itemsize=2))
    engine = SimpleNamespace(layout=layout, config=SimpleNamespace(model_config=model),
                             rpc=Mock(return_value=[1024] * 4))
    observe, sock = Mock(), Mock()
    cloud = Cloud(engine, "weights", observe=observe)
    cloud.open(b"edge", Message("open", "q", model_key="weights", entry=entry, length=2))
    cloud.admit(sock)
    unit = Work("q", 0, entry, 0, 1, "decode", True)
    cloud.ledger.begin(unit)
    cloud.plan.offer(unit, 0)
    cloud.dispatch()
    assert engine.rpc.call_args.args[0] == "launch_cycle"
    keys = tuple(cloud.inflight)
    assert [stage for _, stage in keys] == list(range(entry, 4))
    output = (b"ab", b"cd")
    engine.rpc.reset_mock()
    engine.rpc.return_value = [
        [dict(s_ns=stage * 10, e_ns=stage * 10 + rank, f_ns=stage * 10 + rank + 1,
              frames=output if stage == 3 and rank == 0 else None)
         for _, stage in keys] for rank in range(4)
    ]
    sock.reset_mock()
    cloud.retire(sock)
    cloud.retire(sock)
    engine.rpc.assert_called_once_with("retire_cycle", keys)
    events = [call.kwargs for call in observe.call_args_list if call.args == ("completed",)]
    assert [e["action"].stage for e in events] == list(range(entry, 4))
    assert all([r["e_ns"] for r in e["ranks"]] == [e["s_ns"] + i for i in range(4)] for e in events)
    sock.send_multipart.assert_called_once()
    peer, *wire = sock.send_multipart.call_args.args[0]
    msg, frames = unpack(wire)
    assert peer == b"edge" and msg.work == unit and tuple(frames) == output
    assert not cloud.inflight and cloud.ledger.sessions["q"].next_step == 1

    # A later prefill still uses stage progress even after a graph has retired.
    cloud.open(b"edge", Message("open", "p", model_key="weights", entry=entry, length=2))
    cloud.admit(sock)
    prefill = Work("p", 0, entry, 0, 1, "prefill", True)
    cloud.ledger.begin(prefill)
    cloud.plan.offer(prefill, 1)
    cloud.dispatch()
    assert engine.rpc.call_args.args[0] == "launch"
    pending = list(cloud.inflight)
    engine.rpc.reset_mock()
    engine.rpc.return_value = [[] for _ in range(4)]
    cloud.retire(sock)
    engine.rpc.assert_called_once_with("poll", pending)
    assert list(cloud.inflight) == pending
