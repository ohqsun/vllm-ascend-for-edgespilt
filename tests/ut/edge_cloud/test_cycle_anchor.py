# SPDX-License-Identifier: Apache-2.0
import pytest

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
