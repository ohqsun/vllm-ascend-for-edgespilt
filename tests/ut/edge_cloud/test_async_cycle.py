# SPDX-License-Identifier: Apache-2.0
"""Rank-local graph completion must not change the user-visible phase order."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.edge_cloud.cloud import Cloud
from vllm_ascend.edge_cloud.protocol import Layout, Message, Work


def controller(**options):
    layout = Layout((2, 4, 6, 8), (4, 8, 12, 16), (4, 8, 12, 16),
                    frozen_cycle_graph=True, retire_cycle_together=True,
                    overlap_uploads=True, async_cycle=True, **options)
    model = SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=1),
                            dtype=SimpleNamespace(itemsize=2))
    engine = SimpleNamespace(layout=layout, config=SimpleNamespace(model_config=model),
                             rpc=Mock(return_value=[4096] * 4))
    return Cloud(engine, "weights", observe=Mock()), Mock()


def admit(cloud, sock, name, entry=0, phase="decode"):
    cloud.open(name.encode(), Message("open", name, model_key="weights", entry=entry, length=2))
    cloud.admit(sock)
    unit = Work(name, 0, entry, 0, 1, phase, True)
    cloud.ledger.begin(unit)
    cloud.plan.offer(unit, 0)
    sock.reset_mock()
    return unit


def completion(keys, rank):
    return [dict(s_ns=10 * stage, e_ns=10 * stage + rank, f_ns=10 * stage + rank + 1,
                 frames=(b"ab", b"cd") if stage == 3 and rank == 0 else None)
            for _, stage in keys]


def test_partial_group_does_not_advance_or_publish_tokens():
    cloud, sock = controller()
    admit(cloud, sock, "one")
    cloud.dispatch()
    keys = tuple(cloud.inflight)
    cloud.engine.rpc.return_value = [completion(keys, 0), None, completion(keys, 2), None]
    cloud.retire(sock)
    cloud.engine.rpc.assert_called_with("poll_cycle", keys)
    assert tuple(cloud.inflight) == keys and cloud.ledger.sessions["one"].next_step == 0
    sock.send_multipart.assert_not_called()
    cloud.engine.rpc.return_value = [None, completion(keys, 1), None, completion(keys, 3)]
    cloud.retire(sock)
    assert not cloud.inflight and not cloud.cycle_reports
    assert cloud.ledger.sessions["one"].next_step == 1
    sock.send_multipart.assert_called_once()
    reports = [call.kwargs for call in cloud.observe.call_args_list if call.args == ("completed",)]
    assert len(reports) == 4 and reports[-1]["e_ns"] == 33


def test_partial_group_cancellation_retains_kv_until_final_fence():
    cloud, sock = controller()
    admit(cloud, sock, "one", 3)
    cloud.dispatch()
    keys = tuple(cloud.inflight)
    cloud.engine.rpc.return_value = [completion(keys, 0), None, None, None]
    cloud.retire(sock)
    cloud.receive(sock, b"one", Message("cancel", "one"), ())
    assert "one" in cloud.ledger.sessions
    cloud.engine.rpc.return_value = [None, *(completion(keys, i) for i in (1, 2, 3))]
    cloud.retire(sock)
    assert "one" not in cloud.ledger.sessions
    sock.send_multipart.assert_not_called()


def test_partial_group_detects_duplicate_rank():
    cloud, sock = controller()
    admit(cloud, sock, "one", 2)
    cloud.dispatch()
    keys = tuple(cloud.inflight)
    cloud.engine.rpc.return_value = [completion(keys, 0), None, None, None]
    cloud.retire(sock)
    with pytest.raises(RuntimeError, match="inconsistent"):
        cloud.retire(sock)


@pytest.mark.parametrize("overlap,joint", [(False, False), (True, False), (False, True)])
def test_async_requires_stream_safe_uploads_and_one_fence(overlap, joint):
    with pytest.raises(ValueError, match="async_cycle"):
        Layout((2,), (8,), (8,), frozen_cycle_graph=True, overlap_uploads=overlap,
               retire_cycle_together=joint, async_cycle=True)
