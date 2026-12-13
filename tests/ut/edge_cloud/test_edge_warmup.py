# SPDX-License-Identifier: Apache-2.0
import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from vllm_ascend.edge_cloud.edge import Edge
from vllm_ascend.edge_cloud.pages import BatchRows
from vllm_ascend.edge_cloud.protocol import Layout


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
