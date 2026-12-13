# SPDX-License-Identifier: Apache-2.0
"""Shared, append-only prefill payloads for local TP workers.

The ROUTER owner writes one receive pass. Each rank makes its own pinned
copy before it acknowledges the upload command. Only those acknowledgements
allow the controller to recycle the region. H2D and FCFS still use the
ordinary per-request events.
"""

import mmap
import tempfile
from pathlib import Path

from .transport import check_frames


def map_input(path, capacity):
    with open(path, "rb") as handle:
        return mmap.mmap(handle.fileno(), capacity, access=mmap.ACCESS_READ)


def create_input(rpc, ranks, capacity):
    with tempfile.NamedTemporaryFile(dir=Path.home(), prefix=".edge-cloud-input-") as handle:
        handle.truncate(capacity)
        region = mmap.mmap(handle.fileno(), capacity, access=mmap.ACCESS_WRITE)
        try:
            if rpc("map_eager_input", handle.name, capacity) != [capacity] * ranks:
                raise RuntimeError("not all TP ranks mapped the shared input")
        except BaseException:
            region.close()
            raise
    return region


def write_group(region, offset, items, row_bytes):
    size = sum(u.count for u, _ in items) * 2 * row_bytes
    if offset < 0 or not size or offset + size > len(region):
        raise ValueError("input group exceeds the shared region")
    for unit, frames in items:
        check_frames(frames, unit.count, row_bytes, 1)
        for frame in frames:
            end = offset + len(frame)
            region[offset:end] = frame
            offset = end
    return size


def read_group(region, offset, units, row_bytes):
    size = sum(u.count for u in units) * 2 * row_bytes
    if region is None or offset < 0 or not size or offset + size > len(region):
        raise ValueError("input group exceeds the shared region")
    data = memoryview(region).toreadonly()
    items = []
    for unit in units:
        n = unit.count * row_bytes
        items.append((unit, (data[offset:offset + n], data[offset + n:offset + 2 * n])))
        offset += 2 * n
    return items
