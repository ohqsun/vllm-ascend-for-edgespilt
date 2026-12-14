# SPDX-License-Identifier: Apache-2.0
"""Reusable ACL suffix graphs with dynamic KV positions and fixed physical row layouts."""

import ctypes
from dataclasses import dataclass
from pathlib import Path

import torch

from .graph_inputs import GraphRows, copy_additions
from .pages import BatchRows


@dataclass
class Bank:
    inputs: torch.Tensor
    batch: object
    hosts: tuple
    devices: tuple
    scratch: range


class CycleHandoff:
    """Pass one device token between *physical* slots, independent of suffix.

    Every capture at slot k consumes the same external event and signals
    k+1 after the final B stamp. Only the ordered rank producer chooses a
    stream. A graph following eager work stays on the eager stream. The
    token alone cannot order those non-graph commands.
    """

    def __init__(self, first, second, gates):
        if len(gates) < 2 or first is second:
            raise ValueError("expected distinct streams and at least two graph slots")
        self.streams = first, second
        self.gates = tuple(gates)
        self.lane = 0
        self.previous_graph = False
        self.serial = 0
        self.active = False

    def links(self, slot):
        return self.gates[slot], self.gates[(slot + 1) % len(self.gates)]

    def prime(self):
        if self.active:
            raise RuntimeError("graph handoff already primed")
        self.gates[0].record(self.streams[0])
        self.active = True

    def after_eager(self):
        self.previous_graph = False

    def advance(self, serial):
        if not self.active or serial != self.serial:
            raise RuntimeError("out-of-order graph handoff")
        if self.previous_graph:
            self.lane = 1 - self.lane
        self.previous_graph = True
        self.serial += 1
        return self.streams[self.lane]


def expanded_capacities(capacities):
    # At least one inherited row at every subsequent entrance.
    sizes = [capacities[0]]
    for size in capacities[1:]:
        sizes.append(sizes[-1] + size - 1)
    return tuple(sizes)


def fits_reserved(counts, capacities):
    """Each entrance may append only after all physical rows of its predecessor."""
    return all(current - inherited <= capacity - previous_capacity
               for inherited, current, previous_capacity, capacity
               in zip(counts, counts[1:], capacities, capacities[1:]))


class CycleGraph:
    def __init__(self, worker, first, sizes=None, boundary="masked", *, gates=None):
        layout = worker.layout
        self.boundary = boundary
        self.sizes = sizes or tuple(min(layout.sequences[s], layout.decode_limits[s])
                                    for s in range(first, layout.b + 1))
        self.banks = []
        self.replays = 0
        self.ticks = torch.zeros((2 * (layout.b + 1 - first) + 1, 8),
                                 dtype=torch.int64, device=worker.device)
        self.host_ticks = torch.empty_like(self.ticks, device="cpu", pin_memory=True)
        # Prebuilt wheels can use the standalone build of the same kernel.
        path = Path(__file__).with_name("libedge_cloud_cycle_stamp.so")
        if not path.exists():
            path = Path(__file__).parents[1] / "libvllm_ascend_kernels.so"
        self.kernel = ctypes.CDLL(str(path)).edge_cloud_cycle_stamp
        self.kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.kernel.restype = None
        extent = layout.max_model_len
        # This tensor is allocated outside the graph pool. Retain its storage
        # for every replay, including after other suffix graphs are captured.
        self.kv_index = torch.arange(extent, dtype=torch.int32, device=worker.device)
        self.metadata = GraphRows(layout, worker.device, self.sizes) if layout.compact_cycle_inputs else None
        for s, n in enumerate(self.sizes, first):
            if n > min(layout.block_size, layout.tokens[-1]):
                raise ValueError("physical cycle rows exceed rotary workspace or scratch page capacity")
            scratch = range(n)  # Page zero is reserved on every layer.
            rows = BatchRows(list(range(n + 1)), [0] * n, [1] * n, list(scratch),
                             [[0] * layout.pages_per_full_context for _ in scratch])
            batch = (self.metadata.batch(s - first, worker.attn[s]) if self.metadata is not None
                     else worker.attn[s].prepare(rows))
            devices = (batch.positions, batch.tables, batch.slots)
            hosts = (() if self.metadata is not None else
                     tuple(torch.empty_like(t, device="cpu", pin_memory=True) for t in devices))
            self.banks.append(Bank(worker.scratch.new_zeros((2, n, worker.width)), batch,
                                   hosts, devices, scratch))

        def body():
            for i, bank in enumerate(self.banks):
                self.mark(2 * i)
                # One query per row. FIA's host tiling length is constant; the
                # device mask admits exactly the KV prefix through this position.
                mask = (self.kv_index[None, :] > bank.batch.positions[:, None]).view(-1, 1, 1, extent)
                next(iter(bank.batch.metadata.values())).cycle_kv_mask = mask
                attention = worker.attn[first + i]
                if self.boundary != "masked" and i + 1 < len(self.banks):
                    target = self.banks[i + 1].inputs[:, :self.sizes[i]]
                    h, r = attention.forward_out(worker.model, bank.batch, *bank.inputs.unbind(), target)
                    if h.data_ptr() != target[0].data_ptr() or r.data_ptr() != target[1].data_ptr():
                        raise RuntimeError("boundary producer must return the consumer's input storage")
                else:
                    h, r = attention.forward(worker.model, bank.batch, *bank.inputs.unbind())
                if self.boundary == "masked" and i + 1 < len(self.banks):
                    n = bank.inputs.shape[1]
                    live = (bank.batch.slots >= layout.block_size).view(n, 1)
                    for dst, src in zip(self.banks[i + 1].inputs[:, :n].unbind(), (h, r), strict=True):
                        dst.copy_(torch.where(live, src, dst))
                self.mark(2 * i + 1)
            return h, r

        stream = torch.npu.Stream(device=worker.device)
        stream.wait_stream(torch.npu.current_stream(worker.device))
        with torch.npu.stream(stream):
            body()
            stream.synchronize()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, stream=stream):
                if gates is not None:
                    gates[0].wait(stream)
                    gates[0].reset(stream)
                self.output = body()
                if gates is not None:
                    gates[1].record(stream)
        stream.synchronize()

    def mark(self, index):
        self.kernel(torch.npu.current_stream().npu_stream, self.ticks[index].data_ptr())

    def stage(self, worker, commands, stream=None, *, preplaced=False):
        if stream is None:
            stream = worker.compute
        refs = []
        self.input_groups = 0
        if preplaced and (self.metadata is None or len(commands[-1][0].members) != 1):
            raise ValueError("preplaced inputs require a single compact graph row")
        if getattr(self, "metadata", None) is not None:
            waited = {}
            for i, (bank, (action, tables)) in enumerate(zip(self.banks, commands, strict=True)):
                self.metadata.fill(i, worker._rows(action.members, tables))
                if not preplaced:
                    self.input_groups += copy_additions(worker, bank.inputs, action, stream, waited, refs)
            self.metadata.upload()
            self.output_rows = None
            return refs
        physical = []
        previous_capacity = 0
        for bank, (action, tables) in zip(self.banks, commands, strict=True):
            rows = worker._rows(action.members, tables)
            n = action.rows
            if self.boundary == "reserved":
                physical.extend(range(previous_capacity, previous_capacity + n - action.inherited))
            else:
                physical = list(range(n))
            sparse = physical[-1] != n - 1
            for host, device, values, pad in zip(bank.hosts, bank.devices,
                                                 (rows.positions, rows.tables, rows.slots),
                                                 (0, 0, bank.scratch[n:]), strict=True):
                array = host.numpy()
                if sparse:
                    array[:] = bank.scratch if device is bank.batch.slots else 0
                    array[physical] = values
                else:
                    array[:n] = values
                    array[n:] = pad
                device.copy_(host, non_blocking=True)
            for i, unit in zip(physical[action.inherited:], action.members[action.inherited:], strict=True):
                pair, ready = worker.inputs.pop(unit.request)
                worker.upload_traces.pop(unit.request, None)
                stream.wait_event(ready)
                self.input_groups += 1
                for dst, src in zip(bank.inputs[:, i:i + 1].unbind(), pair, strict=True):
                    dst.copy_(src)
                refs.append(pair)
            previous_capacity = len(bank.scratch)
        self.output_rows = physical if sparse else None
        return refs
