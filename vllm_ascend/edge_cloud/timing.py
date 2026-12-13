# SPDX-License-Identifier: Apache-2.0
"""Correlate same-host monotonic time across ranks using timing-enabled NPU events."""

import time
from dataclasses import dataclass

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


@dataclass(frozen=True)
class ReplayTiming:
    """One device event interval and all in-graph markers of a *finished* graph."""

    start_ns: int
    end_ns: int
    layout_ms: float
    stamps: list[int]
    anchor_ns: int
    anchor_tick: int
    uncertainty_ns: int

    @classmethod
    def read(cls, clock, entries):
        first = entries[0]
        _, ticks, anchor, serial, _, sizes, _ = first.cycle_timing
        if len(entries) != len(sizes):
            raise RuntimeError("incomplete graph completion group")
        for i, item in enumerate(entries):
            if (item.start is not first.start or item.end is not first.end or item.start is not item.packed
                    or not item.cycle_timing or item.cycle_timing[0] != i or item.cycle_timing[1] is not ticks
                    or item.cycle_timing[2] is not anchor or item.cycle_timing[3] != serial):
                raise RuntimeError("timer group mixes different replays")
        start = clock(first.start)
        end = start + round(first.start.elapsed_time(first.end) * 1e6)
        stamps = ticks[:, 0].tolist()
        if anchor is first.end:
            ref = stamps[-2]
            at, margin = graph_end_anchor(start, end, stamps[0], ref)
        else:
            ref = stamps[-1]
            margin = round(first.end.elapsed_time(anchor) * 1e6)
            at = end + margin // 2
        return cls(start, end, first.start.elapsed_time(first.packed), stamps, at, ref, margin)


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
