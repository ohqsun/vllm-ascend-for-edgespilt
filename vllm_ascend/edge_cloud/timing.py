# SPDX-License-Identifier: Apache-2.0
"""Correlate same-host monotonic time across ranks using timing-enabled NPU events."""

import time

import torch


class EventClock:
    def __init__(self, stream):
        self.stamp = torch.npu.Event(enable_timing=True)
        stream.synchronize()
        before = time.monotonic_ns()
        self.stamp.record(stream)
        self.stamp.synchronize()
        after = time.monotonic_ns()
        self.ns = (before + after) // 2
        self.error_ns = (after - before) // 2

    def time_ns(self, event):
        return self.ns + round(self.stamp.elapsed_time(event) * 1e6)

    def refresh_if_idle(self, stream):
        if time.monotonic_ns() - self.ns > 30_000_000_000 and stream.query():
            return EventClock(stream)
        return self
