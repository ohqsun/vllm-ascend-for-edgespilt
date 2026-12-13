# SPDX-License-Identifier: Apache-2.0
"""Opt-in idle waiting for the local vLLM 0.23.0 MP command reader."""

import time


class ReaderWait:
    """Keep the native SHM flags and cancel socket. Bound recovery from a lost ping."""

    def __init__(self, condition, burst_owner=None):
        if not condition.is_reader or condition.poller is None:
            raise ValueError("expected a local MP reader")
        self.original = condition.wait
        self.calls = 0
        self.elapsed_ns = 0
        self.burst_owner = burst_owner
        self.condition = condition
        self.observed = condition.last_read if burst_owner is not None else None
        self.until_ns = 0
        self.bursts = 0
        self.burst_ns = 0
        condition.busy_loop_s = 0
        condition.wait = self.wait

    def wait(self, timeout_ms=None):
        # The writer already publishes a ping for every committed message.
        # MessageQueue rechecks the SHM flags after this call, on timeout as
        # well as on normal wakeup. Do not relax a shorter caller deadline.
        start = time.monotonic_ns()
        burst = False
        try:
            if self.burst_owner is not None:
                # PUB pings can coalesce when an upload is immediately followed
                # by a dispatch. Recheck native flags during one short window
                # after the handler returns. Never extend the window on misses.
                # A busy eager producer needs the interpreter for submission.
                if self.condition.last_read != self.observed:
                    self.observed = self.condition.last_read
                    self.until_ns = start + 750_000 if self.burst_owner.forward_task is None else 0
                    self.bursts += int(bool(self.until_ns))
                if start < self.until_ns:
                    burst = True
                    return self.original(timeout_ms=0)
            return self.original(timeout_ms=2 if timeout_ms is None else min(2, timeout_ms))
        finally:
            self.calls += 1
            elapsed = time.monotonic_ns() - start
            self.elapsed_ns += elapsed
            if burst:
                self.burst_ns += elapsed


def install_once(worker, proc_class):
    """Configure only this rank's command queue when WorkerProc finishes setup.

    vLLM builds the queue after load_model and owns the dequeue loop. In a
    spawned worker the setup method is reached exactly once. Restore it before
    it runs, leaving all response queues and other executors untouched.
    """
    original = proc_class._init_message_queues

    def create(proc, *args, **kwargs):
        proc_class._init_message_queues = original
        if proc.worker.worker is not worker:
            raise RuntimeError("unexpected MP queue owner")
        result = original(proc, *args, **kwargs)
        queue = proc.rpc_broadcast_mq
        if not queue._is_local_reader:
            raise RuntimeError("sleeping command readers require a local TP group")
        worker.reader_wait = ReaderWait(queue._spin_condition, worker if worker.layout.burst_rpc_reader else None)
        return result

    proc_class._init_message_queues = create
