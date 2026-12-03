# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_ascend.edge_cloud.protocol import Layout, Work
from vllm_ascend.edge_cloud.scheduler import FixedAB


def test_cycle_cutoff_preserves_late_and_overflow_fcfs():
    layout = Layout((2, 4, 6, 8), (1, 2, 3, 4), (1, 2, 3, 4), frozen_cycle_graph=True)
    planner = FixedAB(layout)
    def offer(name, entry, ready):
        planner.offer(Work(name, 0, entry, 0, 1, "decode", True), ready)
    for entry in range(4):
        offer(str(entry), entry, 1)
    offer("overflow", 0, 2)
    first = planner.freeze_cycle()
    offer("late", 3, 3)
    assert [a.inherited for a, _ in first] == [0, 1, 2, 3]
    assert [u.request for u in first[-1][0].members] == ["0", "1", "2", "3"]
    assert planner.queued == {"overflow", "late"}
    assert [u.request for u in planner.freeze_cycle()[-1][0].members] == ["overflow", "late"]
    offer("b", 3, 4)
    assert [a.stage for a, _ in planner.freeze_cycle()] == [3]


def test_four_independent_freezes():
    scheduler = FixedAB(Layout((4, 8, 16, 24), (2, 4, 6, 7), (2, 4, 6, 7), 2))
    arrivals = [(8,"1a"), (30,"1b"), (13,"2a"), (36,"2b"), (46,"2c"),
                (11,"3a"), (56,"3b"), (60,"3c"), (2,"4a"), (12,"4b"), (80,"4c")]
    previous = 0
    for freeze, inherited, added in [
        (20, 0, ["1a"]), (40, 1, ["2a","2b"]), (70, 3, ["3a","3b"]),
        (100, 5, ["4a","4b"]),
    ]:
        for t, name in arrivals:
            if previous < t <= freeze:
                scheduler.offer(Work(name, 0, int(name[0])-1, 0, 1, "decode", True), t)
        action = scheduler.next_action()
        assert action.inherited == inherited
        assert [u.request for u in action.members[inherited:]] == added
        previous = freeze
    assert scheduler.queued == {"1b", "2c", "3c", "4c"}


def test_deep_reservation_forces_b_only():
    p = FixedAB(Layout((2, 4), (2, 3), (2, 3), 3))
    for name, entry in [("deep", 1), ("shallow", 0)]:
        p.offer(Work(name, 0, entry, 0, 1, "decode", True), 0)
    assert [p.next_action().stage for _ in range(3)] == [1, 0, 1]


def test_prefill_capacity_preserves_fcfs_decode_limits_and_deep_reservations():
    layout = Layout((2, 4), (6, 10), (5, 8), decode_tokens=(2, 3))

    def plan(shallow, deep):
        planner = FixedAB(layout)
        for entry, lengths in enumerate((shallow, deep)):
            for i, count in enumerate(lengths):
                unit = Work(f"{entry}-{i}", 0, entry, 0, count, "decode" if count == 1 else "prefill", True)
                planner.offer(unit, i)
        first, suffix = planner.next_action(), planner.next_action()
        assert (first.stage, suffix.stage, suffix.inherited) == (0, 1, len(first.members))
        assert suffix.members[:suffix.inherited] == first.members
        return [u.request for u in suffix.members], planner.queued

    # The third decode head blocks the later prefill until the next cycle.
    assert plan([1, 1, 1, 4], [1, 1]) == (["0-0", "0-1", "1-0"], {"0-2", "0-3", "1-1"})
    # A pure-decode A may join a protected prefill at B.
    assert plan([1, 1], [4]) == (["0-0", "0-1", "1-0"], set())
    # A mixed batch fills the physical row budget at both stages.
    assert plan([1, 4, 1, 1], [4]) == (["0-0", "0-1", "0-2", "1-0"], {"0-3"})


def test_late_readiness_report_cannot_displace_a_reserved_b_member():
    planner = FixedAB(Layout((2, 4), (1, 2), (1, 2)))
    for name, entry, ready in (("a", 0, 1), ("reserved", 1, 10)):
        planner.offer(Work(name, 0, entry, 0, 1, "decode", True), ready)
    assert planner.next_action().stage == 0
    planner.offer(Work("newly-observed", 0, 1, 0, 1, "decode", True), 9)
    assert [u.request for u in planner.next_action().members] == ["a", "reserved"]
    assert [u.request for u in planner.next_action().members] == ["newly-observed"]


def test_can_start_at_later_entries_and_reject_a_head_by_cost():
    cfg = Layout((2, 4, 6, 8), (1, 2, 3, 4), (1, 2, 3, 4), gamma_a_ms=2)
    for entry in (1, 2):
        p = FixedAB(cfg, lambda s, batch: 1.0)
        for label, idx in [("blocked", 0), ("chosen", entry)]:
            p.offer(Work(label, 0, idx, 0, 1, "decode", True), 1)
        assert p.next_action().stage == entry
        assert "blocked" in p.queued
