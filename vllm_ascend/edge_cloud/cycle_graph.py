# SPDX-License-Identifier: Apache-2.0
"""One fixed-capacity ACL capture per starting entrance; all KV lengths remain dynamic."""

import ctypes
from dataclasses import dataclass
from pathlib import Path

import torch

from .pages import BatchRows


@dataclass
class Bank:
    inputs: torch.Tensor
    batch: object
    hosts: tuple
    devices: tuple
    scratch: range


class CycleGraph:
    def __init__(self, worker, first):
        layout = worker.layout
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
        for s in range(first, layout.b + 1):
            n = min(layout.sequences[s], layout.decode_limits[s])
            scratch = range(n)  # Page zero is reserved on every layer.
            rows = BatchRows(list(range(n + 1)), [0] * n, [1] * n, list(scratch),
                             [[0] * layout.pages_per_full_context for _ in scratch])
            batch = worker.attn[s].prepare(rows)
            devices = (batch.positions, batch.tables, batch.slots)
            hosts = tuple(torch.empty_like(t, device="cpu", pin_memory=True) for t in devices)
            self.banks.append(Bank(worker.scratch.new_zeros((2, n, worker.width)), batch,
                                   hosts, devices, scratch))

        def body():
            for i, bank in enumerate(self.banks):
                self.mark(2 * i)
                # One query per row. FIA's host tiling length is constant; the
                # device mask admits exactly the KV prefix through this position.
                mask = (self.kv_index[None, :] > bank.batch.positions[:, None]).view(-1, 1, 1, extent)
                next(iter(bank.batch.metadata.values())).cycle_kv_mask = mask
                h, r = worker.attn[first + i].forward(worker.model, bank.batch, *bank.inputs.unbind())
                if i + 1 < len(self.banks):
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
                self.output = body()
        stream.synchronize()

    def mark(self, index):
        self.kernel(torch.npu.current_stream().npu_stream, self.ticks[index].data_ptr())

    def stage(self, worker, commands):
        refs = []
        for bank, (action, tables) in zip(self.banks, commands, strict=True):
            rows = worker._rows(action.members, tables)
            n = action.rows
            for host, device, values, pad in zip(bank.hosts, bank.devices,
                                                 (rows.positions, rows.tables, rows.slots),
                                                 (0, 0, bank.scratch[n:]), strict=True):
                array = host.numpy()
                array[:n] = values
                array[n:] = pad
                device.copy_(host, non_blocking=True)
            for i, unit in enumerate(action.members[action.inherited:], action.inherited):
                pair, ready = worker.inputs.pop(unit.request)
                worker.upload_traces.pop(unit.request, None)
                worker.compute.wait_event(ready)
                for dst, src in zip(bank.inputs[:, i:i + 1].unbind(), pair, strict=True):
                    dst.copy_(src)
                refs.append(pair)
        return refs
