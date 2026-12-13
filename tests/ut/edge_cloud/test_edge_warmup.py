# SPDX-License-Identifier: Apache-2.0
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from vllm_ascend.edge_cloud.edge import Edge
from vllm_ascend.edge_cloud.pages import BatchRows
from vllm_ascend.edge_cloud.protocol import Layout, Work


def test_linked_successor_only_uses_an_already_reserved_page():
    e = Edge.__new__(Edge)
    e.layout = Layout((2, 4), (8, 16), (4, 8), edge_prefix_graph=True, edge_tail_graph=True,
                      edge_linked_decode=True)
    e.ledger = SimpleNamespace(sessions={"a": object()})
    unit = Work("a", 9, 1, 126, 1, "decode", True)
    successor = Work("a", 10, 1, 127, 1, "decode", True)
    assert e.linked_successor(unit, 300, True, True) == successor
    assert e.linked_successor(successor, 300, True, True) is None
    assert e.linked_successor(unit, 127, True, True) is None
    assert e.linked_successor(unit, 300, False, True) is None
    assert e.linked_successor(unit, 300, True, False) is None
    assert e.linked_successor(Work("a", 0, 1, 0, 7, "prefill", True), 300, True, True) is None
    e.ledger.sessions["b"] = object()
    assert e.linked_successor(unit, 300, True, True) is None
    with pytest.raises(ValueError, match="both edge graph"):
        Layout((2,), (4,), (2,), edge_linked_decode=True, edge_prefix_graph=True)
    with pytest.raises(ValueError, match="requires edge_linked_decode"):
        Layout((2,), (4,), (2,), edge_submit_successor=True)


def test_edge_prefetch_does_not_publish_token_at_submission():
    edge = Edge.__new__(Edge)
    edge.observe = Mock()

    def submit(*args):
        handoff = time.monotonic_ns()
        ready = time.monotonic_ns()
        return [(11, (b"left", b"right"), handoff, {"host_result_ns": ready},
                 {"linked_host_handoff_ns": handoff})]

    edge.engine = SimpleNamespace(rpc=Mock(side_effect=submit))
    a = Work("x", 1, 0, 15, 1, "decode", True)
    b = Work("x", 2, 0, 16, 1, "decode", True)
    with ThreadPoolExecutor(max_workers=1) as edge.device_queue:
        token, _, result = asyncio.run(edge.linked_step(a, b, (), {}))
    left, right = [c.kwargs for c in edge.observe.call_args_list if c.args == ("edge_batch",)]
    assert token == 11 and result == left["host_result_ns"]
    assert left["end_ns"] == right["start_ns"] == right["linked_host_handoff_ns"]
    assert right["start_ns"] <= result <= right["end_ns"]


def test_linked_host_intervals_share_a_real_sampling_boundary():
    e = Edge.__new__(Edge)
    e.observe = Mock()
    e.engine = SimpleNamespace(rpc=Mock(side_effect=lambda *args: [
        (42, (b"a", b"b"), time.monotonic_ns(), {}, {})]))
    a = Work("a", 1, 0, 34, 1, "decode", True)
    b = Work("a", 2, 0, 35, 1, "decode", True)
    with ThreadPoolExecutor(max_workers=1) as e.device_queue:
        token, data, mid = asyncio.run(e.linked_step(a, b, (), {}))
    assert token == 42 and data == (b"a", b"b")
    e.engine.rpc.assert_called_once_with("edge_linked_step", a, b, (), {})
    x, y = [c.kwargs for c in e.observe.call_args_list if c.args == ("edge_batch",)]
    assert x["end_ns"] == mid == y["start_ns"]
    assert x["start_ns"] == y["linked_start_ns"] and x["linked_end_ns"] == y["end_ns"]
    assert x["members"] == [a] and y["members"] == [b]


def make_edge():
    e = Edge.__new__(Edge)
    e.layout = Layout((2, 4), (8, 16), (4, 8), warm_edge_batches=True)
    e.entries = (1,)
    e.batches = object()
    e.observe = Mock()
    e.rpc = AsyncMock(side_effect=[[("h", "r")] * 2, [3, 4]])
    return e


def test_only_scratch_page_is_used_for_prebind_warmup():
    e = make_edge()
    asyncio.run(e.warm_batches())
    prefix, tail = e.rpc.call_args_list
    assert prefix.args[0] == "edge_prefix_batch" and tail.args[0] == "edge_tail_batch"
    assert all(t == {-1: (0,), 0: (0,)} for _, _, t in prefix.args[1])
    rows = tail.args[1]
    assert all(t == (0,) and temp == 0 for _, _, t, temp, _ in rows)
    metadata = BatchRows.pack(tuple(x[0] for x in rows), tuple(x[2] for x in rows),
                              e.layout.block_size, e.layout.pages_per_full_context)
    assert metadata.slots == [0, 1]
    assert e.observe.call_args.args == ("edge_warm_batches",)


def test_small_edge_can_skip_warmup():
    e = make_edge()
    e.layout = Layout((2,), (1,), (1,), warm_edge_batches=True)
    asyncio.run(e.warm_batches())
    e.rpc.assert_not_called()


def test_partial_warmup_fails_before_serving():
    e = make_edge()
    e.rpc = AsyncMock(side_effect=[[("h", "r")] * 2, [3]])
    with pytest.raises(RuntimeError, match="incomplete edge"):
        asyncio.run(e.warm_batches())
