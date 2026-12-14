# SPDX-License-Identifier: Apache-2.0
"""Check logical compute order independent of ACL capture timings."""
from unittest.mock import Mock

import pytest

from vllm_ascend.edge_cloud.cycle_graph import CycleHandoff
from vllm_ascend.edge_cloud.protocol import Layout


@pytest.mark.parametrize("slots", [2, 3])
def test_device_gate_preserves_order_through_eager_and_slot_wrap(slots):
    a, b = object(), object()
    gates = [Mock() for _ in range(slots)]
    handoff = CycleHandoff(a, b, gates)
    for index in range(slots):
        assert handoff.links(index) == (gates[index], gates[(index + 1) % slots])
    with pytest.raises(RuntimeError, match="out-of-order"):
        handoff.advance(0)
    handoff.prime()
    gates[0].record.assert_called_once_with(a)
    with pytest.raises(RuntimeError, match="primed"):
        handoff.prime()
    for serial, expected in enumerate((a, b, a, b, b, a, a, b, a, b)):
        if serial in (4, 6):
            for _ in range(4):
                handoff.after_eager()
        with pytest.raises(RuntimeError, match="out-of-order"):
            handoff.advance(serial + 1)
        assert handoff.advance(serial) is expected
        with pytest.raises(RuntimeError, match="out-of-order"):
            handoff.advance(serial)
    assert handoff.serial == 10


def test_handoff_uses_a_post_replay_anchor_and_distinct_streams():
    with pytest.raises(ValueError, match="distinct"):
        stream = object()
        CycleHandoff(stream, stream, [Mock(), Mock()])
    with pytest.raises(ValueError, match="distinct"):
        CycleHandoff(object(), object(), [Mock()])
    settings = dict(frozen_cycle_graph=True, retire_cycle_together=True, overlap_uploads=True,
                    async_cycle=True, cycle_device_handoff=True)
    args = (2, 4), (4, 8), (4, 8)
    with pytest.raises(ValueError, match="cycle_lookahead"):
        Layout(*args, **settings)
    with pytest.raises(ValueError, match="post-graph"):
        Layout(*args, cycle_lookahead=True, inline_cycle_anchor=True, **settings)
    assert Layout(*args, cycle_lookahead=True, **settings).graph_slots == 2
