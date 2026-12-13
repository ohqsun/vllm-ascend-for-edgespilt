# SPDX-License-Identifier: Apache-2.0
"""Greedy decode-only edge replays. Prefixes and tails keep separate KV and inputs."""

import torch

from .graph_inputs import GraphRows
from .transport import check_frames


class EdgeGraph:
    def __init__(self, worker, entry, size):
        self.entry = entry
        self.size = size
        self.stages = (worker.layout.b + 1,) if entry is None else tuple(range(-1, entry))
        self.rows = GraphRows(worker.layout, worker.device, [size] * len(self.stages))
        self.batches = [self.rows.batch(i, worker.attn[s]) for i, s in enumerate(self.stages)]
        self.kv_index = torch.arange(worker.layout.max_model_len, dtype=torch.int32, device=worker.device)
        self.inputs = (worker.scratch.new_zeros((2, size, worker.width)) if entry is None
                       else torch.zeros(size, dtype=torch.long, device=worker.device))
        self.host = torch.empty_like(self.inputs, device="cpu", pin_memory=True)
        self.data = (memoryview(self.host.view(torch.uint8).numpy()).cast("B") if entry is None
                     else self.host.numpy())
        self.replays = 0
        stream = torch.npu.Stream(device=worker.device)
        stream.wait_stream(torch.npu.current_stream(worker.device))
        with torch.npu.stream(stream):
            self._forward(worker)
            stream.synchronize()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, stream=stream):
                self.output = self._forward(worker)
        stream.synchronize()
        self.host_output = (torch.empty_like(self.output, device="cpu", pin_memory=True) if entry is None
                            else torch.empty((2, size, worker.width), dtype=worker.dtype, pin_memory=True))

    def _forward(self, worker):
        first = self.batches[0]
        # All prefix layers see the same positions, but page numbers can differ.
        mask = (self.kv_index[None, :] > first.positions[:, None]).view(self.size, 1, 1, -1)
        if self.entry is None:
            hidden, residual = self.inputs.unbind()
        else:
            with worker.attn[-1].context(first):
                hidden, residual = worker.model.embed_input_ids(self.inputs), None
        for stage, batch in zip(self.stages, self.batches, strict=True):
            next(iter(batch.metadata.values())).cycle_kv_mask = mask
            hidden, residual = worker.attn[stage].forward(worker.model, batch, hidden, residual)
        if self.entry is not None:
            return hidden, residual
        with worker.attn[self.stages[0]].context(first):
            return worker.model.last_logits(hidden, residual).argmax(dim=-1)

    def _stage(self, worker, units, items, device_token=None):
        n = len(units)
        if n > self.size or any(u.phase != "decode" or u.count != 1 for u in units):
            raise ValueError("edge graph requires one token per live decode row")
        if self.entry is None:
            width = worker.width * worker.dtype.itemsize
            for unit, frames, _, temperature, _ in items:
                if temperature != 0:
                    raise ValueError("tail graph supports greedy sampling only")
                check_frames(frames, 1, worker.width, worker.dtype.itemsize)
            self.rows.fill(0, worker._rows(units, tuple(item[2] for item in items)))
            self.host.zero_()
            for plane in (0, 1):
                offset = plane * self.size * width
                self.data[offset:offset + n * width] = b"".join(item[1][plane] for item in items)
        else:
            if any(u.entry != self.entry or (len(ids) != 1 and device_token is None) for u, ids, _ in items):
                raise ValueError("prefix graph requires one matching cut and one token ID")
            if device_token is None:
                self.data[:n] = [ids[0] for _, ids, _ in items]
                self.data[n:] = 0
            for i, s in enumerate(self.stages):
                self.rows.fill(i, worker._rows(units, tuple(item[2][s] for item in items)))
        self.rows.upload()
        if device_token is not None and (self.entry is None or n != 1 or self.size != 1
                or device_token.shape != self.inputs.shape or device_token.dtype != self.inputs.dtype
                or device_token.device != self.inputs.device):
            raise ValueError("invalid predecessor token for the edge prefix graph")
        self.inputs.copy_(self.host if device_token is None else device_token, non_blocking=True)

    def enqueue(self, worker, items, *, device_token=None):
        units = worker._edge_units(items)
        n = len(units)
        self._stage(worker, units, items, device_token)
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        self.graph.replay()
        end.record()
        if self.entry is None:
            self.host_output[:n].copy_(self.output[:n], non_blocking=True)
        else:
            for dst, src in zip(self.host_output.unbind(), self.output, strict=True):
                dst[:n].copy_(src[:n], non_blocking=True)
        return n, start, end

    def collect(self, worker, pending):
        """Read one slot after the owner has synchronized the compute stream."""
        n, start, end = pending
        self.replays += 1
        values = (self.host_output[:n].tolist() if self.entry is None else
                  [worker.frames(self.host_output[:, i:i+1]) for i in range(n)])
        s_ns = worker.clock(start)
        elapsed = start.elapsed_time(end)
        return values, dict(mode="acl/edge", graph_rows=self.size, graph_replay=self.replays,
                            device_start_ns=s_ns, device_end_ns=s_ns + round(elapsed * 1e6),
                            clock_error_ns=worker.timer.error_ns)

    def replay(self, worker, items, *, device_token=None):
        # The single edge device queue owns the slot until bytes or tokens
        # have been materialized. No request retains a view into this slot.
        pending = self.enqueue(worker, items, device_token=device_token)
        worker.compute.synchronize()
        return self.collect(worker, pending)
