# SPDX-License-Identifier: Apache-2.0
"""Correlate same-host monotonic time across ranks using timing-enabled NPU events."""

import time

import torch


def graph_end_anchor(begin_ns, end_ns, first_tick, last_tick):
    """Bound the last in-graph stamp by the replay events on the same stream.

    A 910B device tick is 20 ns. Work before the first or after the final
    in-graph stamp is not attributed to either stage. Preserve the whole
    uncertainty window rather than assuming all of it is replay startup.
    """
    if first_tick <= 0 or last_tick <= first_tick or end_ns <= begin_ns:
        raise RuntimeError("invalid graph clock markers")
    lower = begin_ns + (last_tick - first_tick) * 20
    slack = end_ns - lower
    if slack < -200_000:
        raise RuntimeError("device counters exceed replay event interval")
    return (lower + end_ns) // 2, abs(slack)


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
