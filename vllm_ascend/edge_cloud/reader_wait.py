# SPDX-License-Identifier: Apache-2.0
"""Opt-in idle waiting for the local vLLM 0.23.0 MP command reader."""

import time


class ReaderWait:
    """Keep the native SHM flags and cancel socket. Bound recovery from a lost ping."""

    def __init__(self, condition):
        if not condition.is_reader or condition.poller is None:
            raise ValueError("expected a local MP reader")
        self.original = condition.wait
        self.calls = 0
        self.elapsed_ns = 0
        condition.busy_loop_s = 0
        condition.wait = self.wait

    def wait(self, timeout_ms=None):
        # The writer already publishes a ping for every committed message.
        # MessageQueue rechecks the SHM flags after this call, on timeout as
        # well as on normal wakeup. Do not relax a shorter caller deadline.
        start = time.monotonic_ns()
        try:
            return self.original(timeout_ms=2 if timeout_ms is None else min(2, timeout_ms))
        finally:
            self.calls += 1
            self.elapsed_ns += time.monotonic_ns() - start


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
        worker.reader_wait = ReaderWait(queue._spin_condition)
        return result

    proc_class._init_message_queues = create
