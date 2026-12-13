# SPDX-License-Identifier: Apache-2.0
"""One local B result shared by the synchronous ROUTER owner and rank zero."""

import mmap
import tempfile
from pathlib import Path


def map_output(path, size):
    with open(path, "r+b") as handle:
        return mmap.mmap(handle.fileno(), size, access=mmap.ACCESS_WRITE)


def create_output(rpc, capacity):
    # Both processes belong to the same local MP executor. Remove the name
    # immediately after the synchronous RPC. The mappings own the storage.
    with tempfile.NamedTemporaryFile(dir=Path.home(), prefix=".edge-cloud-output-") as handle:
        handle.truncate(capacity)
        region = mmap.mmap(handle.fileno(), capacity, access=mmap.ACCESS_READ)
        try:
            if rpc("map_eager_output", handle.name, capacity)[0] != capacity:
                raise RuntimeError("rank zero did not map the B output")
        except BaseException:
            region.close()
            raise
    return region


def publish(region, data):
    source = memoryview(data).cast("B")
    n = len(source)
    if not n or n % 2 or n > len(region):
        raise ValueError("invalid shared B output size")
    region[:n] = source
    return n


def planes(region, size, expected):
    if region is None or expected <= 0 or size != 2 * expected or size > len(region):
        raise ValueError("shared output does not cover both B planes")
    buf = memoryview(region).toreadonly()
    return buf[:expected], buf[expected:size]
