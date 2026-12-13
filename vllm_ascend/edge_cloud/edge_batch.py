# SPDX-License-Identifier: Apache-2.0
"""Coalesce ready edge calls on the existing serial device executor."""

import asyncio
import time
from dataclasses import dataclass

from .protocol import Work


@dataclass
class Pending:
    method: str
    unit: Work
    args: tuple
    future: asyncio.Future

    @property
    def key(self):
        return self.method, self.unit.entry if self.method == "edge_prefix" else None


class EdgeBatchQueue:
    def __init__(self, engine, executor, observe, prefix_limit, tail_limit):
        if min(prefix_limit, tail_limit) < 1:
            raise ValueError("edge batch limits must be positive")
        sequences = engine.layout.sequences[-1]
        self.limits = {"edge_prefix": min(sequences, prefix_limit), "edge_tail": min(sequences, tail_limit)}
        self.token_limit = engine.layout.tokens[-1]
        self.decode_limit = engine.layout.decode_limits[-1]
        self.engine, self.executor, self.observe = engine, executor, observe
        self.pending = []
        self.runner = None

    async def submit(self, method, unit, args):
        future = asyncio.get_running_loop().create_future()
        self.pending.append(Pending(method, unit, args, future))
        if self.runner is None:
            self.runner = asyncio.create_task(self._drain())
        return await future

    def _take(self):
        self.pending = [item for item in self.pending if not item.future.cancelled()]
        if not self.pending:
            return []
        first = self.pending.pop(0)
        group = [first]
        rows = first.unit.count
        has_prefill = first.unit.phase == "prefill"
        keep = []
        limit = self.limits[first.method]
        for item in self.pending:
            if len(group) < limit and item.key == first.key:
                mixed = has_prefill or item.unit.phase == "prefill"
                if rows + item.unit.count <= (self.token_limit if mixed else self.decode_limit):
                    group.append(item)
                    rows += item.unit.count
                    has_prefill = mixed
                    continue
                # A newer member of this cut cannot jump the oversized head.
                limit = len(group)
            keep.append(item)
        self.pending = keep
        return group

    def _execute(self, group):
        start = time.monotonic_ns()
        first = group[0]
        graph = self._graph_key(group) if self.engine.layout.edge_graph_sizes else None
        timing = {}
        if graph is not None:
            items = tuple((item.unit, *item.args) for item in group)
            values, timing = self.engine.rpc("edge_replay", *graph, items)[0]
        elif len(group) == 1:
            values = [self.engine.rpc(first.method, first.unit, *first.args)[0]]
        else:
            items = tuple((item.unit, *item.args) for item in group)
            values = self.engine.rpc(first.method + "_batch", items)[0]
        if len(values) != len(group):
            raise RuntimeError("edge worker returned the wrong number of results")
        return values, start, time.monotonic_ns(), timing

    def _graph_key(self, group):
        layout = self.engine.layout
        if any(item.unit.phase != "decode" for item in group):
            return None
        if group[0].method == "edge_prefix":
            if not layout.edge_prefix_graph:
                return None
            entry = group[0].unit.entry
        else:
            if not layout.edge_tail_graph or any(item.args[2] != 0 for item in group):
                return None
            entry = None
        return next(((entry, n) for n in layout.edge_graph_sizes if n >= len(group)), None)

    async def _drain(self):
        try:
            while group := self._take():
                try:
                    values, start, end, timing = await asyncio.get_running_loop().run_in_executor(
                        self.executor, self._execute, group)
                    self.observe("edge_batch", method=group[0].method, members=[item.unit for item in group],
                                 start_ns=start, end_ns=end, **timing)
                except Exception as exc:
                    for item in group:
                        if not item.future.done():
                            item.future.set_exception(exc)
                    continue
                for item, value in zip(group, values, strict=True):
                    if not item.future.done():
                        item.future.set_result((value, start, end))
        finally:
            self.runner = None

    async def join(self):
        if self.runner is not None:
            await self.runner
