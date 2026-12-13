# SPDX-License-Identifier: Apache-2.0
from collections import deque
from contextlib import contextmanager
from threading import Event
from unittest.mock import Mock

import pytest
import zmq

from vllm_ascend.edge_cloud.cycle_progress import CycleWaiter, FenceNotifier
from vllm_ascend.edge_cloud.protocol import Layout


@contextmanager
def queue(*, cooperative=False):
    context = zmq.Context()
    reader = context.socket(zmq.PAIR)
    writer = context.socket(zmq.PAIR)
    reader.bind("inproc://cycles")
    writer.connect("inproc://cycles")
    wait = CycleWaiter(reader, probe_ms=1000)
    notifier = FenceNotifier(wait.wake.getsockname(), lambda n: None, 0, cooperative=cooperative)
    wait.peer = notifier.sock.getsockname()
    try:
        yield wait, notifier, writer, deque([((3, 1), (3, 2)), ((4, 2),)])
    finally:
        notifier.close()
        wait.close()
        reader.close(0)
        writer.close(0)
        context.term()


def test_no_completion_hint_before_safe_download_and_socket_can_wake():
    with queue() as (wait, notifier, writer, cycles):
        gate = Event()
        event = Mock()
        event.synchronize.side_effect = lambda: gate.wait(2)
        notifier.notify(3, event)
        try:
            writer.send(b"arrival")
            assert wait.poll(cycles, busy=False, partial=False) == (True, False)
            assert wait.data.recv() == b"arrival"
            assert wait.poll(cycles, busy=True, partial=False) == (False, False)
        finally:
            gate.set()
        assert wait.poll(cycles, busy=False, partial=False) == (False, True)
        assert wait.notifications == 1 and not wait.fallbacks
        event.synchronize.assert_called_once()
        cycles.popleft()
        assert wait.poll(cycles, busy=True, partial=False) == (False, False)
        assert wait.poll(cycles, busy=False, partial=True) == (False, True)


def test_old_or_invalid_notification_does_not_retire_next_cycle():
    with queue() as (wait, notifier, _, cycles):
        notifier.sock.send(b"x")
        notifier.sock.send((1).to_bytes(8, "big"))
        notifier.sock.send((9999).to_bytes(8, "big"))
        assert wait.poll(cycles, busy=False, partial=False) == (False, False)
        assert not wait.notifications
        notifier.sock.send((4).to_bytes(8, "big"))
        assert wait.poll(cycles, busy=False, partial=False) == (False, True)
        cycles.popleft()
        assert wait.poll(cycles, busy=False, partial=False) == (False, True)


def test_lost_notification_falls_back_to_tp_status():
    with queue() as (wait, _, _, cycles):
        wait.probe_ms = 1
        assert wait.poll(cycles, busy=False, partial=False) == (False, True)
        assert wait.fallbacks == 1


def test_pressure_only_shortens_a_full_queue_and_never_fakes_a_hint():
    with queue() as (wait, notifier, _, cycles):
        wait.poll(cycles, busy=True, partial=False)
        long_deadline = wait.deadline
        assert wait.poll(cycles, busy=False, partial=False, pressure=True) == (False, True)
        assert wait.fallbacks == wait.counters()["cycle_pressure_probes"] == 1
        assert wait.deadline < long_deadline and wait.hint == -1
        cycles.popleft()
        assert wait.poll(cycles, busy=True, partial=False, pressure=True) == (False, False)
        assert wait.deadline > long_deadline
        notifier.signal(4)
        assert wait.poll(cycles, busy=False, partial=False, pressure=True) == (False, True)
        assert wait.notifications == 1 and wait.pressure_probes == 1


def test_fence_trace_includes_late_packets_without_releasing_a_new_slot():
    with queue(cooperative=True) as (wait, notifier, _, cycles):
        wait.observe = Mock()
        notifier.trace = True
        notifier.notify(3, Mock(query=Mock(return_value=True)))
        assert wait.poll(cycles, busy=False, partial=False) == (False, True)
        report = wait.observe.call_args.kwargs
        assert report["cycle"] == 3
        assert 0 < report["fence_queued_ns"] <= report["fence_entered_ns"] <= report["signal_ns"]
        assert report["signal_ns"] <= report["received_ns"]
        cycles.popleft()
        notifier.signal(3)
        assert wait.poll(cycles, busy=False, partial=False) == (False, False)
        assert wait.observe.call_args.kwargs["waiting_for"] == 4 and wait.notifications == 1
        notifier.signal(4)
        assert wait.poll(cycles, busy=False, partial=False) == (False, True)
        assert wait.observe.call_args.kwargs["fence_entered_ns"] == 0
    with pytest.raises(ValueError, match="trace_cycle_wake"):
        Layout((2,), (8,), (8,), trace_cycle_wake=True)


def test_cooperative_notifier_waits_for_download_without_blocking_synchronize():
    with queue(cooperative=True) as (wait, notifier, _, cycles):
        event = Mock()
        event.query.side_effect = [False, False, True]
        notifier.notify(3, event)
        assert wait.poll(cycles, busy=False, partial=False) == (False, True)
        assert wait.notifications == 1 and wait.fallbacks == 0
        assert event.query.call_count == 3
        event.synchronize.assert_not_called()


def test_fence_failure_is_reported_to_caller():
    with queue() as (_, notifier, _, _):
        event = Mock()
        event.synchronize.side_effect = RuntimeError("event failed")
        notifier.notify(3, event)
        notifier.pool.shutdown(wait=True)
        with pytest.raises(RuntimeError, match="event failed"):
            notifier.check()


def test_wakeup_is_opt_in_and_requires_asynchronous_graphs():
    with pytest.raises(ValueError, match="cycle_notify"):
        Layout((2,), (8,), (8,), cycle_notify=True)
    with pytest.raises(ValueError, match="requires cycle_notify"):
        Layout((2,), (8,), (8,), cooperative_cycle_notify=True)
    with pytest.raises(ValueError, match="probe_on_pressure"):
        Layout((2,), (8,), (8,), probe_on_pressure=True)
