# SPDX-License-Identifier: Apache-2.0
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.edge_cloud.edge_batch import EdgeBatchQueue
from vllm_ascend.edge_cloud.protocol import Work
from vllm_ascend.edge_cloud.worker import SegmentWorker


def unit(name, entry=0, count=1):
    return Work(name, 0, entry, 0, count, "prefill", True)


def engine(rpc):
    return SimpleNamespace(rpc=rpc, layout=SimpleNamespace(tokens=(2, 5), sequences=(2, 4)))


def test_tail_rejects_shifted_member_boundaries_even_when_total_size_matches():
    worker = SimpleNamespace(layout=SimpleNamespace(tokens=(4,), sequences=(2,)), width=1, dtype=torch.float16)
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
