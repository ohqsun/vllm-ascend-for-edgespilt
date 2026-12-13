# SPDX-License-Identifier: Apache-2.0
"""Stable decode metadata for one replay slot, grouped by native tensor dtype."""

import torch


class SingleRow:
    """One pinned pair for the idle, single-session graph input path."""

    def __init__(self, width, dtype, *, pinned=True):
        self.host = torch.empty((2, width), dtype=dtype, device="cpu", pin_memory=pinned)
        self.planes = [memoryview(t.view(torch.uint8).numpy()).cast("B") for t in self.host.unbind()]

    def copy(self, frames, bank):
        # The two planes of row zero are not adjacent in a wide capture.
        # Copy each contiguous row directly and leave the padding untouched.
        for raw, view, src, dst in zip(frames, self.planes, self.host.unbind(), bank.inputs.unbind(), strict=True):
            view[:] = raw
            dst[0].copy_(src, non_blocking=True)


class GraphRows:
    """All stages share two transfers but retain distinct page tables and slots."""

    def __init__(self, layout, device, sizes, *, pinned=True):
        self.sizes = tuple(sizes)
        self.width = layout.pages_per_full_context
        count = sum(self.sizes)
        self.positions = torch.zeros(count, dtype=torch.int64, device="cpu", pin_memory=pinned)
        self.mapping = torch.zeros(count * (1 + self.width), dtype=torch.int32, device="cpu", pin_memory=pinned)
        self.dev_positions = torch.empty_like(self.positions, device=device)
        self.dev_mapping = torch.empty_like(self.mapping, device=device)
        self.banks = []
        self.arrays = []
        offset = 0
        for size in self.sizes:
            if size < 1 or size > layout.block_size:
                raise ValueError("graph rows must fit the reserved scratch page")
            extent = slice(offset, offset + size)
            self.banks.append((self.dev_positions[extent], self.dev_mapping[count:].view(count, self.width)[extent],
                               self.dev_mapping[extent]))
            arrays = (self.positions[extent].numpy(), self.mapping[count:].view(count, self.width)[extent].numpy(),
                      self.mapping[extent].numpy())
            arrays[2][:] = range(size)
            self.arrays.append(arrays)
            offset += size
        self.upload()

    def batch(self, index, attention):
        positions, tables, slots = self.banks[index]
        n = self.sizes[index]
        offsets = torch.arange(n + 1, dtype=torch.int32, device=positions.device)
        lengths = torch.ones(n, dtype=torch.int32, device="cpu", pin_memory=self.positions.is_pinned())
        return attention.device_batch(positions, tables, slots, offsets, lengths, [1] * n, list(range(1, n + 1)), 1)

    def fill(self, index, rows):
        n = len(rows.positions)
        size = self.sizes[index]
        if not 0 < n <= size:
            raise ValueError("invalid number of live graph rows")
        positions, tables, slots = self.arrays[index]
        positions[:n] = rows.positions
        tables[:n] = rows.tables
        slots[:n] = rows.slots
        if n < size:
            positions[n:] = 0
            tables[n:] = 0
            slots[n:] = range(n, size)

    def upload(self):
        self.dev_positions.copy_(self.positions, non_blocking=True)
        self.dev_mapping.copy_(self.mapping, non_blocking=True)


def copy_additions(worker, target, action, stream, waited, refs):
    """Copy adjacent rows from the same rank-local upload using one pair of slices."""
    groups = []
    for i, unit in enumerate(action.members[action.inherited:], action.inherited):
        request = unit.request
        pair, ready = worker.inputs.pop(request)
        worker.upload_traces.pop(request, None)
        slab, src = worker.input_groups.pop(request, (None, 0))
        # Keep the event alive until the final wait has been enqueued.
        if id(ready) not in waited:
            stream.wait_event(ready)
            waited[id(ready)] = ready
        refs.append(pair)
        if slab is not None and groups and slab is groups[-1][1] and src == groups[-1][3] + groups[-1][4]:
            groups[-1][4] += 1
        else:
            groups.append([i, slab, pair, src, 1])
    for dst, slab, pair, src, size in groups:
        source = pair if slab is None else slab[:, src:src + size].unbind()
        for out, inp in zip(target[:, dst:dst + size].unbind(), source, strict=True):
            out.copy_(inp)
    return len(groups)
