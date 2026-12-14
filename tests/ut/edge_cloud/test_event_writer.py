# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import json
from threading import Event

import pytest

from vllm_ascend.edge_cloud.metrics import AsyncEventWriter, ControllerEventLog, EventLog


@pytest.mark.parametrize("logger", [EventLog, ControllerEventLog])
def test_async_trace_snapshots_mutable_data_and_flushes_idle_boundaries(tmp_path, logger):
    path = tmp_path / "events.jsonl"
    with logger(path, async_writer=True) as log:
        log.threshold_ns = 10**12
        log.stream.threshold_ns = 10**12
        members = ["r"]
        log("plan", members=members)
        members.clear()
        log.flush()
        log.flush()
        assert len(path.read_bytes().splitlines()) == 2
        log("completed", members=members)
    assert not log.stream.thread.is_alive()
    assert [json.loads(b) for b in path.read_bytes().splitlines()] == [
        {"kind": "plan", "members": ["r"]}, {"kind": "event_writer_flush", "records": 1},
        {"kind": "completed", "members": []}, {"kind": "event_writer_flush", "records": 2}]


def test_writer_keeps_order_across_blocked_short_writes_and_records_worker_delays():
    writing, resume = Event(), Event()

    class Slow(io.BytesIO):
        def write(self, data):
            writing.set()
            assert resume.wait(10)
            return super().write(data[:7])

    f = Slow()
    writer = AsyncEventWriter(f)
    writer.batch_bytes = 1
    writer.threshold_ns = 0
    try:
        writer.write(b"0\n")
        assert writing.wait(5)
        for i in range(1, 60):
            writer.write(f"{i}\n".encode())
        resume.set()
        writer.flush()
        events = list(map(json.loads, f.getvalue().splitlines()))
        assert events[:-1:2] == list(range(60))
        assert all(e["kind"] == "writer_io_pause" for e in events[1::2])
        assert events[-1] == {"kind": "event_writer_flush", "records": 60}
    finally:
        resume.set()
        writer.close()


@pytest.mark.parametrize("fail_write", [False, True])
def test_writer_propagates_failures_and_closes(fail_write):
    class Broken(io.BytesIO):
        def write(self, data):
            if fail_write:
                return 0
            return super().write(data)

        def flush(self):
            raise OSError("no space left")

    f = Broken()
    writer = AsyncEventWriter(f)
    writer.write(b"1\n")
    for operation in [writer.flush, lambda: writer.write(b"2\n"), writer.close]:
        with pytest.raises(OSError, match="writer failed") as info:
            operation()
        assert isinstance(info.value.__cause__, OSError)
    assert f.closed and not writer.thread.is_alive()


def test_absent_file_does_not_start_a_thread():
    with EventLog(None, async_writer=True) as log:
        assert log.stream is None
        log("ignored")
        log.flush()
