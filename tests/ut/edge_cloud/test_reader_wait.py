# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.edge_cloud.protocol import Layout
from vllm_ascend.edge_cloud.reader_wait import ReaderWait, install_once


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
    worker = SimpleNamespace(reader_wait=None)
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
