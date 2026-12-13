# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Concurrent edge sessions with one serial device queue for prefix and tail."""

import asyncio
import functools
import math
import time
from concurrent.futures import ThreadPoolExecutor

from vllm.sampling_params import SamplingParams

import msgspec
import zmq
import zmq.asyncio

from .edge_batch import EdgeBatchQueue
from .model import local_stages
from .pages import PageLedger
from .protocol import Generate, Message, Work
from .transport import check_frames, pack, unpack


def steps(req: Generate, entry: int, chunk: int):
    start = step = 0
    while start < len(req.prompt_ids):
        ids = req.prompt_ids[start:start + chunk]
        emit = start + len(ids) == len(req.prompt_ids)
        yield Work(req.request, step, entry, start, len(ids), "prefill", emit), ids
        start += len(ids)
        step += 1


class Edge:
    def __init__(self, engine, key, entries, endpoint, chunk=None, observe=None, heartbeat_seconds=10,
                 prefix_batch=1, tail_batch=1):
        self.engine, self.key, self.entries = engine, key, entries
        self.endpoint, self.chunk = endpoint, chunk
        if not math.isfinite(heartbeat_seconds) or heartbeat_seconds <= 0:
            raise ValueError("heartbeat interval must be finite and positive")
        self.heartbeat_seconds = heartbeat_seconds
        if chunk is not None and chunk < 1:
            raise ValueError("prefill chunk must be positive")
        self.layout = engine.layout
        self.ledger = PageLedger(self.layout, local_stages(self.layout, entries))
        self.cond = asyncio.Condition()
        self.device_queue = ThreadPoolExecutor(max_workers=1)
        self.observe = observe or (lambda *a, **kw: None)
        self.batches = (EdgeBatchQueue(engine, self.device_queue, self.observe, prefix_batch, tail_batch)
                        if (prefix_batch, tail_batch) != (1, 1) or self.layout.edge_graph_sizes else None)
        eos = engine.config.model_config.hf_text_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        extra_eos = engine.config.model_config.try_get_generation_config().get("eos_token_id")
        if extra_eos is not None:
            self.eos.update(extra_eos if isinstance(extra_eos, list) else [extra_eos])

    async def rpc(self, method, *args):
        call = functools.partial(self.engine.rpc, method, *args)
        return (await asyncio.get_running_loop().run_in_executor(self.device_queue, call))[0]

    async def device_step(self, method, unit, *args):
        def run():
            start = time.monotonic_ns()
            value = self.engine.rpc(method, unit, *args)[0]
            return value, start, time.monotonic_ns()
        if self.batches is None:
            value, start, end = await asyncio.get_running_loop().run_in_executor(self.device_queue, run)
        else:
            value, start, end = await self.batches.submit(method, unit, args)
        self.observe(method, unit=unit, start_ns=start, end_ns=end)
        return value

    def linked_successor(self, unit, length, greedy, ignore_eos):
        if (not self.layout.edge_linked_decode or len(self.ledger.sessions) != 1
                or not greedy or not ignore_eos or unit.phase != "decode" or unit.end >= length
                or unit.end % self.layout.block_size == 0):
            return None
        # The current reservation already covers the successor at every
        # layer. At a page boundary use the ordinary begin/allocate path.
        return Work(unit.request, unit.step + 1, unit.entry, unit.end, 1, "decode", True)

    async def linked_step(self, unit, successor, pair, tables):
        def run():
            start = time.monotonic_ns()
            result = self.engine.rpc("edge_linked_step", unit, successor, pair, tables)[0]
            return start, time.monotonic_ns(), result

        start, end, (token, frames, boundary, tail, prefix) = await asyncio.get_running_loop().run_in_executor(
            self.device_queue, run)
        sampled = tail.get("host_result_ns", boundary)
        if not start <= boundary <= sampled <= end:
            raise RuntimeError("invalid local linked step clock")
        # The boundary is a worker CPU timestamp. With a pre-submitted
        # successor, its preparation overlaps the tail NPU interval. The
        # sampled token is visible to the host only after the final fence.
        for method, member, begin, finish, details in (
            ("edge_tail", unit, start, boundary, tail), ("edge_prefix", successor, boundary, end, prefix)
        ):
            if method == "edge_prefix":
                self.observe("prefix_queue", unit=member, ns=boundary)
            self.observe("edge_batch", method=method, members=[member], start_ns=begin, end_ns=finish,
                         linked=True, linked_start_ns=start, linked_end_ns=end, **details)
            self.observe(method, unit=member, start_ns=begin, end_ns=finish, linked=True)
        return token, frames, sampled

    async def generate(self, ctx, frontend, peer, req):
        r = req.request
        self.observe("edge_received", request=r, ns=time.monotonic_ns())
        entry = self.layout.cuts.index(req.cut)
        if entry not in self.entries:
            raise ValueError("cut is not hosted by this edge")
        if min(req.prompt_ids) < 0 or max(req.prompt_ids) >= self.engine.config.model_config.hf_text_config.vocab_size:
            raise ValueError("prompt ID outside the checkpoint vocabulary")
        length = len(req.prompt_ids) + req.max_tokens - 1
        if length + 1 > self.layout.max_model_len:
            raise ValueError("prompt plus requested outputs exceed max_model_len")
        sampling = SamplingParams(temperature=req.temperature, seed=req.seed)
        path = (*range(-1, entry), self.layout.b + 1)
        cloud = ctx.socket(zmq.DEALER)
        claimed = opened = normal = False
        pulse = None

        async def heartbeat():
            while True:
                await asyncio.sleep(self.heartbeat_seconds)
                await cloud.send_multipart(pack(Message("heartbeat", r)))

        async def exchange(message, frames=()):
            await cloud.send_multipart(pack(message, frames))
            result, tensors = unpack(await cloud.recv_multipart())
            if result.request != r or result.kind == "error":
                raise ValueError(result.detail or "cloud response ID mismatch")
            return result, tensors

        pending_prefix = None

        async def run_step(unit, ids):
            nonlocal pending_prefix
            self.ledger.begin(unit)
            if pending_prefix is None:
                self.observe("prefix_queue", unit=unit, ns=time.monotonic_ns())
            tables = {s: self.ledger.table(unit, s) for s in path}
            if pending_prefix is None:
                frames = await self.device_step("edge_prefix", unit, ids, tables)
            else:
                expected, token_id, frames = pending_prefix
                pending_prefix = None
                if unit != expected or ids != (token_id,):
                    raise RuntimeError("linked edge result does not match the sampled successor")
            self.observe("upload", unit=unit, ns=time.monotonic_ns())
            result, pair = await exchange(Message("work", r, work=unit), frames)
            if result.kind != "result" or result.work != unit:
                raise ValueError("out-of-order cloud result")
            if self.batches is not None:
                model = self.engine.config.model_config
                check_frames(pair, unit.count, model.hf_text_config.hidden_size, model.dtype.itemsize)
            self.observe("tail_queue", unit=unit, ns=time.monotonic_ns())
            successor = self.linked_successor(unit, length, sampling.temperature == 0, req.ignore_eos)
            if successor is None:
                token = await self.device_step("edge_tail", unit, pair, tables[path[-1]],
                                               sampling.temperature, sampling.seed)
                sampled = None
            else:
                token, frames, sampled = await self.linked_step(unit, successor, pair, tables)
                pending_prefix = successor, token, frames
            self.ledger.finish(unit)
            self.observe("edge_done", unit=unit, ns=sampled if sampled is not None else time.monotonic_ns(),
                         token=token)
            return token

        try:
            cloud.connect(self.endpoint)
            async with self.cond:
                await self.cond.wait_for(lambda: self.ledger.open(r, entry, length, path))
                claimed = True
                self.observe("edge_kv_admitted", request=r, ns=time.monotonic_ns())
            pulse = asyncio.create_task(heartbeat())
            opened = True
            accepted, _ = await exchange(Message("open", r, model_key=self.key,
                                                 entry=entry, length=length))
            if accepted.kind != "accepted":
                raise ValueError("missing cloud session admission")
            self.observe("edge_session_accepted", request=r, ns=time.monotonic_ns())
            upload_limit = self.layout.entry_upload_limits[entry]
            cap = min(self.chunk or upload_limit, upload_limit)
            for unit, ids in steps(req, entry, cap):
                token = await run_step(unit, ids)
            for index in range(req.max_tokens):
                await frontend.send_multipart([peer, *pack(Message("token", r, token=token))])
                self.observe("edge_token_sent", request=r, index=index, ns=time.monotonic_ns())
                if index + 1 == req.max_tokens or (not req.ignore_eos and token in self.eos):
                    break
                unit = Work(r, unit.step + 1, entry, unit.end, 1, "decode", True)
                token = await run_step(unit, (token,))
            await frontend.send_multipart([peer, *pack(Message("done", r))])
            normal = True
        finally:
            try:
                if pulse is not None:
                    pulse.cancel()
                    await asyncio.gather(pulse, return_exceptions=True)
                if opened:
                    await cloud.send_multipart(pack(Message("close" if normal else "cancel", r)))
            finally:
                cloud.close(linger=1000)
                if claimed:
                    # The serial device queue retires earlier work before page reuse.
                    await self.rpc("drop_input", r)
                    async with self.cond:
                        self.ledger.release(r)
                        self.cond.notify_all()

    async def warm_batches(self):
        """Exercise multi-row eager kernels on the serving thread before bind.

        A single request per edge never takes these paths during ordinary
        warmup. No live pages exist yet. Both rows have distinct write slots
        in page zero, which the ledger excludes from all user allocations.
        """
        if self.batches is None or min(self.layout.max_model_len, self.layout.block_size,
                                       self.layout.sequences[-1], self.layout.decode_limits[-1]) < 2:
            return
        for entry in self.entries:
            rows = tuple(Work(f"warmup-{i}", 1, entry, i, 1, "decode", True) for i in range(2))
            tables = {s: (0,) for s in range(-1, entry)}
            items = tuple((row, (0,), tables) for row in rows)
            start = time.monotonic_ns()
            pairs = await self.rpc("edge_prefix_batch", items)
            mid = time.monotonic_ns()
            tail = tuple((row, pair, (0,), 0.0, None) for row, pair in zip(rows, pairs, strict=True))
            tokens = await self.rpc("edge_tail_batch", tail)
            end = time.monotonic_ns()
            if len(tokens) != len(rows) or any(token is None for token in tokens):
                raise RuntimeError("incomplete edge batch warmup")
            self.observe("edge_warm_batches", entry=entry, start_ns=start, prefix_end_ns=mid, end_ns=end)

    async def serve(self, endpoint):
        ctx = zmq.asyncio.Context()
        sock = ctx.socket(zmq.ROUTER)
        tasks = {}

        async def handle(peer, req):
            try:
                await self.generate(ctx, sock, peer, req)
            except Exception as exc:
                await sock.send_multipart([peer, *pack(Message("error", req.request, detail=str(exc)))])
            finally:
                tasks.pop(req.request, None)

        try:
            if self.layout.warm_edge_batches:
                await self.warm_batches()
            sock.bind(endpoint)
            while True:
                peer, *frames = await sock.recv_multipart()
                msg = None
                try:
                    msg, _ = unpack(frames)
                    if msg.kind == "cancel" and msg.request in tasks:
                        owner, task = tasks[msg.request]
                        if owner == peer:
                            task.cancel()
                        continue
                    if msg.kind != "generate" or not msg.generate or msg.generate.request != msg.request:
                        raise ValueError("expected a matching generation request")
                    if msg.request in tasks:
                        raise ValueError("duplicate request ID")
                    tasks[msg.request] = (peer, asyncio.create_task(handle(peer, msg.generate)))
                except (ValueError, msgspec.DecodeError) as exc:
                    await sock.send_multipart([peer, *pack(Message("error", msg.request if msg else "invalid",
                                                                  detail=str(exc)))])
        finally:
            pending = [task for _, task in tasks.values()]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if self.batches is not None:
                await self.batches.join()
            self.device_queue.shutdown()
            sock.close(linger=0)
            ctx.term()
