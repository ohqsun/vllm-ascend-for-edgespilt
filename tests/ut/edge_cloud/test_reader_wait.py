# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.edge_cloud.protocol import Layout
from vllm_ascend.edge_cloud.reader_wait import ReaderWait, buffer_command_notices, install_once


@pytest.mark.parametrize("previous,current", [(1, 32), (32, 32), (64, 64), (0, 0)])
def test_only_local_command_notifications_are_buffered(previous, current):
    import zmq

    with zmq.Context() as ctx, ctx.socket(zmq.PUB) as hints, ctx.socket(zmq.XPUB) as data:
        hints.setsockopt(zmq.SNDHWM, previous)
        hints.bind("inproc://test_command_hints")
        data.setsockopt(zmq.SNDHWM, 9)
        condition = SimpleNamespace(is_reader=False, local_notify_socket=hints)
        queue = SimpleNamespace(_is_writer=True, n_local_reader=4, n_remote_reader=0,
                                _spin_condition=condition, local_socket=data)
        assert buffer_command_notices(queue, 4) == {"previous": previous, "current": current}
        assert hints.getsockopt(zmq.SNDHWM) == current
        assert data.getsockopt(zmq.SNDHWM) == 9
        with pytest.raises(ValueError, match="command writer"):
            buffer_command_notices(queue, 3)
        queue.n_remote_reader = 1
        with pytest.raises(ValueError, match="command writer"):
            buffer_command_notices(queue, 4)
    with pytest.raises(ValueError, match="idle_rpc_reader"):
        Layout((2,), (8,), (8,), buffer_rpc_notices=True)


def test_bounded_wait_respects_timeout_and_cancel():
    native = Mock()
    condition = SimpleNamespace(wait=native, is_reader=True, poller=object(), busy_loop_s=1)
    state = ReaderWait(condition)
    assert condition.busy_loop_s == 0
    for deadline, expect in ((None, 2), (5000, 2), (1, 1), (0, 0)):
        condition.wait(timeout_ms=deadline)
        native.assert_called_with(timeout_ms=expect)
    native.side_effect = RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        condition.wait()
    assert state.calls == 5 and state.elapsed_ns >= 0
    with pytest.raises(ValueError, match="reader"):
        ReaderWait(SimpleNamespace(is_reader=False))
    with pytest.raises(ValueError, match="cycle_notify"):
        Layout((2,), (8,), (8,), idle_rpc_reader=True)


def test_only_one_worker_command_queue_changes_and_hook_is_restored_on_failure():
    class Proc:
        def _init_message_queues(self, handle, config):
            assert Proc._init_message_queues is original
            self.rpc_broadcast_mq = SimpleNamespace(_is_local_reader=True, _spin_condition=handle)
            return config

    original = Proc._init_message_queues
    worker = SimpleNamespace(reader_wait=None, layout=SimpleNamespace(burst_rpc_reader=False))
    owner = Proc()
    owner.worker = SimpleNamespace(worker=worker)
    condition = SimpleNamespace(wait=Mock(), is_reader=True, poller=object(), busy_loop_s=1)
    install_once(worker, Proc)
    assert owner._init_message_queues(condition, 42) == 42
    assert worker.reader_wait is not None and condition.busy_loop_s == 0
    assert Proc._init_message_queues is original
    install_once(SimpleNamespace(), Proc)
    with pytest.raises(RuntimeError, match="owner"):
        owner._init_message_queues(condition, 1)
    assert Proc._init_message_queues is original


def test_burst_rechecks_once_per_command_without_competing_with_eager(monkeypatch):
    from vllm_ascend.edge_cloud import reader_wait

    now = 100
    monkeypatch.setattr(reader_wait, "time", SimpleNamespace(monotonic_ns=lambda: now))
    owner = SimpleNamespace(forward_task=None)
    native = Mock()
    condition = SimpleNamespace(wait=native, is_reader=True, poller=object(), last_read=1)
    state = ReaderWait(condition, owner)
    condition.wait()
    native.assert_called_with(timeout_ms=2)
    condition.last_read = 2
    condition.wait()
    native.assert_called_with(timeout_ms=0)
    now += 749_999
    condition.wait()
    native.assert_called_with(timeout_ms=0)
    now += 1
    condition.wait()
    native.assert_called_with(timeout_ms=2)
    owner.forward_task = object()
    condition.last_read = 3
    condition.wait(timeout_ms=1)
    native.assert_called_with(timeout_ms=1)
    assert state.bursts == 1
    with pytest.raises(ValueError, match="idle_rpc_reader"):
        Layout((2,), (8,), (8,), burst_rpc_reader=True)
