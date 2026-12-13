# SPDX-License-Identifier: Apache-2.0
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.edge_cloud.edge_batch import EdgeBatchQueue, Pending
from vllm_ascend.edge_cloud.protocol import Layout, Work
from vllm_ascend.edge_cloud.worker import SegmentWorker


def unit(name, entry=0, count=1):
    return Work(name, 0, entry, 0, count, "prefill", True)


def engine(rpc):
    return SimpleNamespace(rpc=rpc, layout=Layout((2, 4), (2, 5), (2, 4)))


def test_edge_graphs_use_smallest_fitting_bucket_only_for_decode():
    cfg = Layout((2, 4), (16, 64), (16, 32), edge_prefix_graph=True, edge_tail_graph=True)
    queue = EdgeBatchQueue(SimpleNamespace(layout=cfg), None, None, 32, 32)
    assert cfg.edge_graph_sizes == (1, 4, 8, 16)
    decode = Work("a", 1, 1, 126, 1, "decode", True)
    prefix = Pending("edge_prefix", decode, ((3,), {0: (1,)}), Mock())
    tail = Pending("edge_tail", decode, ((), (1,), 0.0, None), Mock())
    assert queue._graph_key([prefix]) == (1, 1)
    assert queue._graph_key([prefix] * 3) == (1, 4)
    assert queue._graph_key([tail] * 9) == (None, 16)
    assert queue._graph_key([tail] * 17) is None
    assert queue._graph_key([prefix, Pending("edge_prefix", unit("b"), (), Mock())]) is None
    assert queue._graph_key([Pending("edge_tail", decode, ((), (1,), 0.5, 9), Mock())]) is None


def test_edge_graph_worker_metrics_reach_the_physical_batch():
    cfg = Layout((2,), (4,), (3,), edge_tail_graph=True)
    assert cfg.edge_graph_sizes == (1, 3)
    rpc = Mock(return_value=[([5], {"mode": "acl/edge", "device_start_ns": 111, "device_end_ns": 222})])
    observe = Mock()

    async def run():
        with ThreadPoolExecutor(1) as executor:
            q = EdgeBatchQueue(SimpleNamespace(layout=cfg, rpc=rpc), executor, observe, 1, 1)
            row = Work("x", 1, 0, 128, 1, "decode", True)
            result, start, end = await q.submit("edge_tail", row, ((b"ab", b"cd"), (1, 2), 0.0, None))
            await q.join()
            assert start <= end and result == 5
            assert rpc.call_args.args[:3] == ("edge_replay", None, 1)
            assert observe.call_args.kwargs["device_end_ns"] == 222
            assert observe.call_args.kwargs["members"] == [row]
    asyncio.run(run())


def test_edge_selects_the_row_budget_from_the_ready_members():
    layout = Layout((2,), (6,), (6,), decode_tokens=(2,))
    queue = EdgeBatchQueue(SimpleNamespace(layout=layout), None, None, 6, 6)
    for i, size in enumerate([1, 1, 1, 4, 1]):
        work = Work(str(i), 0, 0, 0, size, "decode" if size == 1 else "prefill", True)
        queue.pending.append(Pending("edge_tail", work, (), Mock(cancelled=lambda: False)))
    groups = [[item.unit.count for item in queue._take()] for _ in range(2)]
    assert groups == [[1, 1], [1, 4, 1]]


def test_tail_rejects_shifted_member_boundaries_even_when_total_size_matches():
    worker = SimpleNamespace(layout=Layout((2,), (4,), (2,)), width=1, dtype=torch.float16)
    worker._edge_units = lambda items: SegmentWorker._edge_units(worker, items)
    items = [(unit("a"), (bytes(1), bytes(1)), (1,), 0, None),
             (unit("b"), (bytes(3), bytes(3)), (2,), 0, None)]
    with pytest.raises(ValueError, match="boundary tensor"):
        SegmentWorker.edge_tail_batch(worker, items)


def test_ready_groups_preserve_cut_order_capacity_and_result_ownership():
    calls = []

    def rpc(method, first):
        units = [u for u, in first] if method.endswith("_batch") else [first]
        names = [u.request for u in units]
        calls.append((method, names))
        return [names if method.endswith("_batch") else names[0]]

    async def run():
        with ThreadPoolExecutor(1) as executor:
            observe = Mock()
            queue = EdgeBatchQueue(engine(rpc), executor, observe, 8, 3)
            specs = [("edge_prefix", unit("a", count=2)), ("edge_tail", unit("b")),
                     ("edge_prefix", unit("c", 1)), ("edge_prefix", unit("d", count=2)),
                     ("edge_prefix", unit("e", count=2)), ("edge_prefix", unit("f")),
                     ("edge_tail", unit("g", 1)), ("edge_prefix", unit("h", 1))]
            results = await asyncio.gather(*(queue.submit(m, u, ()) for m, u in specs))
            assert [value for value, _, _ in results] == [u.request for _, u in specs]
            assert results[0][1:] == results[3][1:]
            await queue.join()
            assert observe.call_count == 4
    asyncio.run(run())
    assert calls == [("edge_prefix_batch", ["a", "d"]), ("edge_tail_batch", ["b", "g"]),
                     ("edge_prefix_batch", ["c", "h"]), ("edge_prefix_batch", ["e", "f"])]


def test_cancelled_and_failed_members_release_waiters_and_keep_the_queue_live():
    async def run():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        seen = []

        def rpc(method, arg):
            if method.endswith("_batch"):
                seen.extend(u.request for u, in arg)
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
                raise ValueError("worker failed")
            seen.append(arg.request)
            return [arg.request]

        with ThreadPoolExecutor(1) as executor:
            queue = EdgeBatchQueue(engine(rpc), executor, Mock(), 4, 4)
            first, live = [asyncio.create_task(queue.submit("edge_prefix", unit(n), ())) for n in ("first", "live")]
            await asyncio.wait_for(entered.wait(), 5)
            queued = asyncio.create_task(queue.submit("edge_tail", unit("cancel"), ()))
            last = asyncio.create_task(queue.submit("edge_tail", unit("last"), ()))
            await asyncio.sleep(0)
            first.cancel()
            queued.cancel()
            release.set()
            for task in (first, queued):
                with pytest.raises(asyncio.CancelledError):
                    await task
            with pytest.raises(ValueError, match="worker failed"):
                await live
            assert (await last)[0] == "last"
            await queue.join()
            assert seen == ["first", "live", "last"]
    asyncio.run(run())
