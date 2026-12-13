# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.edge_cloud.protocol import Layout
from vllm_ascend.edge_cloud.timing import graph_end_anchor


def test_anchor_uses_the_midpoint_without_altering_tick_deltas():
    # 20 ms of graph work, 30 us slack shared by the two endpoints.
    ref, slack = graph_end_anchor(1_000_000_000, 1_020_030_000, 5, 1_000_005)
    assert (ref, slack) == (1_020_015_000, 30_000)
    assert ref - 1_000_000 * 20 == 1_000_015_000
    assert graph_end_anchor(0, 20_000_000, 1, 1_000_001) == (20_000_000, 0)


def test_anchor_accounts_for_event_precision():
    ref, slack = graph_end_anchor(0, 19_999_980, 1, 1_000_001)
    assert (ref, slack) == (19_999_990, 20)


@pytest.mark.parametrize("args", [(1, 2, 0, 9), (1, 2, 1, 1), (9, 8, 1, 2), (0, 100, 1, 100_000)])
def test_invalid_anchor_is_not_reported_as_zero_gap(args):
    with pytest.raises(RuntimeError):
        graph_end_anchor(*args)


def test_anchor_needs_a_safe_completion_path():
    with pytest.raises(ValueError, match="inline_cycle_anchor"):
        Layout((2,), (8,), (8,), inline_cycle_anchor=True)


@pytest.mark.parametrize("inline", [False, True])
def test_grouped_read_preserves_markers_and_device_intervals(inline):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_ascend.edge_cloud.timing import ReplayTiming
    from vllm_ascend.edge_cloud.worker import Running, SegmentWorker

    with pytest.raises(ValueError, match="reuse_cycle_timing"):
        Layout((2,), (8,), (8,), reuse_cycle_timing=True)

    def point(ns):
        return SimpleNamespace(value=ns, elapsed_time=lambda b: (b.value - ns) / 1e6)

    start, end, downloaded = point(5000), point(9000), point(14000)
    anchor = end if inline else point(11000)
    ticks = torch.tensor([100, 150, 170, 300, 400])[:, None]
    items = [Running(start, start, end, end if i == 0 else downloaded, None, (), -1, "acl/cycle",
                     graph_copies=((point(100), point(400)),) if not i else (),
                     cycle_timing=(i, ticks, anchor, 7, "masked", (16, 32), {})) for i in range(2)]
    rank = SimpleNamespace(running=dict(enumerate(items)), clock=Mock(side_effect=lambda e: e.value),
                           timer=SimpleNamespace(error_ns=19))
    rank.retire = lambda key, **kw: SegmentWorker.retire(rank, key, **kw)
    plain = [rank.retire(i) for i in range(2)]
    assert rank.clock.call_count == 4
    rank.clock.reset_mock()
    rank.running = dict(enumerate(items))
    joined = SegmentWorker._read_graph_group(rank, (0, 1))
    assert rank.clock.call_count == 3 and not rank.running
    assert joined[0].pop("shared_cycle_timing") and not plain[0].pop("shared_cycle_timing")
    for group in (joined, plain):
        group[0].pop("worker_cpu_ns")
        assert group[-1]["f_ns"] == downloaded.value
    assert joined == plain
    with pytest.raises(RuntimeError, match="incomplete"):
        ReplayTiming.read(rank.clock, items[:1])
    with pytest.raises(RuntimeError, match="different replays"):
        ReplayTiming.read(rank.clock, items[::-1])
