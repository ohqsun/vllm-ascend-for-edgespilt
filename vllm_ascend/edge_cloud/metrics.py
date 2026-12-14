# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""JSONL uses host-monotonic nanoseconds and calibrated per-device event times."""

import gc
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from threading import Thread, get_ident

import msgspec


@contextmanager
def serving_heap(enabled, observe):
    """Exclude the initialized controller heap from later cyclic collections.

    Leave runtime collections enabled. Do not thaw a heap owned by another
    component, including when a controller is embedded in another service.
    """
    if not enabled:
        yield
        return
    start = time.monotonic_ns()
    already = gc.get_freeze_count()
    own = not already and gc.isenabled()
    if own:
        gc.collect()
        gc.freeze()
    try:
        observe("controller_heap", start_ns=start, end_ns=time.monotonic_ns(), owned=own,
                previously_frozen=already, frozen=gc.get_freeze_count(), enabled=gc.isenabled())
        yield
    finally:
        if own:
            gc.unfreeze()


class AsyncEventWriter:
    """One controller submits immutable JSONL batches to one bounded writer.

    The producer still takes timestamps and encodes fields before they can
    change. A slow disk eventually applies backpressure; no records are shed.
    Drain when the controller becomes idle and on orderly shutdown.
    """

    batch_bytes = 64 * 1024
    threshold_ns = 500_000

    def __init__(self, file):
        self.file = file
        self.batches = Queue(maxsize=64)
        self.error = None
        self.pending = []
        self.size = self.records = self.flushed = 0
        self.thread = Thread(target=self._run, name="cloud-event-writer", daemon=True)
        self.thread.start()

    def _write_all(self, payload):
        while payload:
            n = self.file.write(payload)
            if not n:
                raise OSError("event log made no write progress")
            payload = payload[n:]

    def _run(self):
        while True:
            batch = self.batches.get()
            try:
                if batch is None:
                    return
                if self.error is not None:
                    continue  # Keep unblocking the producer on failure.
                if isinstance(batch, int):
                    self._write_all(msgspec.json.encode(dict(kind="event_writer_flush", records=batch)) + b"\n")
                    self.file.flush()
                    continue
                payload = b"".join(batch)
                start = time.monotonic_ns()
                self._write_all(payload)
                end = time.monotonic_ns()
                if end - start >= self.threshold_ns:
                    self._write_all(msgspec.json.encode(dict(kind="writer_io_pause", records=len(batch),
                                                             bytes=len(payload), start_ns=start, end_ns=end)) + b"\n")
            except BaseException as exc:
                self.error = exc
            finally:
                self.batches.task_done()

    def _submit(self):
        if self.pending:
            self.batches.put(self.pending)
            self.pending = []
            self.size = 0

    def _check(self):
        if self.error is not None:
            raise OSError("cloud event writer failed") from self.error

    def write(self, payload: bytes):
        self._check()
        self.pending.append(payload)
        self.size += len(payload)
        self.records += 1
        if self.size >= self.batch_bytes:
            self._submit()

    def flush(self):
        self._check()
        if self.records != self.flushed:
            self._submit()
            self.batches.put(self.records)
            self.batches.join()
            self._check()
            self.flushed = self.records

    def close(self):
        try:
            self.flush()
        finally:
            self.batches.put(None)
            self.thread.join()
            self.file.close()


class EventLog:
    def __init__(self, path, *, async_writer=False):
        self.path = path
        self.async_writer = async_writer
        self.stream = None

    def __enter__(self):
        if self.path:
            self.stream = Path(self.path).open("xb", buffering=0)
            if self.async_writer:
                try:
                    self.stream = AsyncEventWriter(self.stream)
                except BaseException:
                    self.stream.close()
                    raise
        return self

    def __call__(self, kind, **fields):
        if self.stream is not None:
            self.stream.write(msgspec.json.encode({"kind": kind, **fields}) + b"\n")

    def flush(self):
        if self.stream is not None:
            self.stream.flush()

    def __exit__(self, *_):
        if self.stream:
            self.stream.close()


class ControllerEventLog(EventLog):
    """Optional attribution for long cyclic GC, serialization and file writes.

    The collector callback never writes to the file. A GIL-owning background
    thread may collect, so the controller drains observations on its next log.
    """

    threshold_ns = 500_000

    def __enter__(self):
        super().__enter__()
        self.pending = deque()
        self.started = None
        if self.stream is not None:
            gc.callbacks.append(self._collection)
        return self

    def _collection(self, phase, info):
        if phase == "start":
            self.started = time.monotonic_ns(), time.thread_time_ns(), get_ident()
            return
        if self.started is None:
            return
        start, cpu, tid = self.started
        self.started = None
        end = time.monotonic_ns()
        if end - start >= self.threshold_ns or info["generation"] == 2:
            self.pending.append(dict(source="gc", generation=info["generation"], start_ns=start,
                                     end_ns=end, collected=info["collected"], thread_id=tid,
                                     thread_cpu_ns=time.thread_time_ns() - cpu))

    def _drain(self):
        while self.pending:
            super().__call__("controller_pause", **self.pending.popleft())

    def __call__(self, kind, **fields):
        if self.stream is None:
            return
        start = time.monotonic_ns()
        payload = msgspec.json.encode({"kind": kind, **fields}) + b"\n"
        encoded = time.monotonic_ns()
        self.stream.write(payload)
        end = time.monotonic_ns()
        if end - start >= self.threshold_ns:
            super().__call__("controller_pause", source="event_log", event=kind, bytes=len(payload),
                             start_ns=start, encoded_ns=encoded, end_ns=end)
        if self.pending:
            self._drain()

    def __exit__(self, *args):
        try:
            if self.stream is not None:
                gc.callbacks.remove(self._collection)
                self._drain()
        finally:
            super().__exit__(*args)


def cloud_accounting(events):
    """Join records after a completed trace; charge a shared action once."""
    ready, picked, first, actions = {}, {}, {}, {}
    for row in events:
        if row["kind"] == "ready":
            u = row["unit"]
            ready[u["request"], u["step"]] = row
        elif row["kind"] in ("plan", "completed"):
            a = row["action"]
            aid = (a["cycle"], a["stage"])
            if row["kind"] == "completed":
                if aid in actions:
                    raise ValueError(f"duplicate action completion {aid}")
                actions[aid] = row
            else:
                for u in a["members"][a["inherited"]:]:
                    rid = (u["request"], u["step"])
                    picked[rid] = row["pick_ns"]
                    first[rid] = aid
    by_entry = {}
    for rid, row in ready.items():
        bucket = by_entry.setdefault(row["unit"]["entry"], {
            "queue_ms": [], "ready_to_first_ms": [], "after_pick_ms": [], "pending": 0})
        if rid not in first or first[rid] not in actions:
            bucket["pending"] += 1
            continue
        s = actions[first[rid]]["s_ns"]
        bucket["queue_ms"].append((picked[rid] - row["enq_ns"]) / 1e6)
        bucket["ready_to_first_ms"].append((s - row["ready_ns"]) / 1e6)
        bucket["after_pick_ms"].append((s - picked[rid]) / 1e6)
    by_stage, previous = {}, {}
    for (_, stage), row in sorted(actions.items()):
        a = row["action"]
        bucket = by_stage.setdefault(stage, {"actions": 0, "npu_ms": 0, "tokens": [],
                                             "between_stages_ms": [], "rank_layout_ms": [],
                                             "rank_graph_staging_ms": []})
        bucket["actions"] += 1
        bucket["npu_ms"] += row["npu_ms"]
        bucket["tokens"].append(sum(u.get("count", 1) for u in a["members"]))
        bucket["rank_layout_ms"].append([r["layout_ms"] for r in row.get("ranks", ())])
        bucket["rank_graph_staging_ms"].append(
            [r["graph_staging_ms"] for r in row.get("ranks", ())])
        for index, unit in enumerate(a["members"]):
            rid = (unit["request"], unit["step"])
            if index < a["inherited"] and rid in previous:
                bucket["between_stages_ms"].append((row["s_ns"] - previous[rid]) / 1e6)
            previous[rid] = row.get("f_ns", row["s_ns"] + row["npu_ms"] * 1e6)
    return {"cloud_npu_ms": sum(r["npu_ms"] for r in actions.values()),
            "actions": len(actions), "by_entry": by_entry, "by_stage": by_stage}
