# SPDX-License-Identifier: Apache-2.0
"""Delay and trace a TCP link to a local or remote experiment service."""

import argparse
import asyncio
import json
import math
import time
from contextlib import suppress
from dataclasses import dataclass


@dataclass
class Direction:
    chunks: int = 0
    size: int = 0
    total_ns: int = 0
    minimum_ns: int | None = None
    maximum_ns: int = 0

    def record(self, size, ns):
        self.chunks += 1
        self.size += size
        self.total_ns += ns
        self.minimum_ns = ns if self.minimum_ns is None else min(ns, self.minimum_ns)
        self.maximum_ns = max(ns, self.maximum_ns)

    def report(self):
        return {"chunks": self.chunks, "bytes": self.size,
                "min_ms": None if self.minimum_ns is None else self.minimum_ns / 1e6,
                "mean_ms": self.total_ns / (1e6 * self.chunks) if self.chunks else None,
                "max_ms": self.maximum_ns / 1e6 if self.chunks else None}


async def together(*coroutines):
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class DelayLink:
    """One fixed propagation delay per direction, with independent TCP flows."""

    def __init__(self, target_port, one_way_ms, listen_port=0, trace_path=None, *, target_host="127.0.0.1"):
        if not math.isfinite(one_way_ms) or one_way_ms < 0:
            raise ValueError("one-way delay must be finite and non-negative")
        self.target_port = target_port
        self.target_host = target_host
        self.listen_port = listen_port
        self.delay_ns = round(one_way_ms * 1e6)
        self.upload, self.download = Direction(), Direction()
        self.connections = self.resets = self.forced_closes = 0
        self.tasks = set()
        self.errors = []
        self.trace_path = trace_path
        self.chunks = [] if trace_path is not None else None

    async def __aenter__(self):
        self.server = await asyncio.start_server(self.accept, "127.0.0.1", self.listen_port)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_):
        self.server.close()
        await self.server.wait_closed()
        if self.tasks:
            _, pending = await asyncio.wait(list(self.tasks), timeout=5)
            self.forced_closes += len(pending)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        if self.chunks is not None:
            # Flush after the replay so serialization stays outside the timed path.
            with self.trace_path.open("x", encoding="utf-8") as trace:
                for conn, direction, size, start, end in self.chunks:
                    trace.write(json.dumps(dict(connection=conn, direction=direction, bytes=size,
                                                read_ns=start, write_ns=end)) + "\n")

    def accept(self, reader, writer):
        task = asyncio.create_task(self.connection(reader, writer))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def forward(self, source, destination, stats, connection, direction):
        # Timestamp on ingress. Reading the next chunk overlaps the current
        # propagation delay so a stream is not rate-limited to one chunk per RTT.
        queue = asyncio.Queue(maxsize=32)

        async def read():
            while True:
                data = await source.read(64 * 1024)
                await queue.put((time.monotonic_ns(), data))
                if not data:
                    return

        async def write():
            while True:
                received, data = await queue.get()
                deadline = received + self.delay_ns
                while (remaining := deadline - time.monotonic_ns()) > 0:
                    await asyncio.sleep(remaining / 1e9)
                if not data:
                    destination.write_eof()
                    await destination.drain()
                    return
                destination.write(data)
                sent = time.monotonic_ns()
                stats.record(len(data), sent - received)
                if self.chunks is not None:
                    self.chunks.append((connection, direction, len(data), received, sent))
                await destination.drain()

        await together(read(), write())

    async def connection(self, client, to_client):
        to_target = None
        try:
            target, to_target = await asyncio.open_connection(self.target_host, self.target_port)
            self.connections += 1
            connection = self.connections
            await together(self.forward(client, to_target, self.upload, connection, "upload"),
                           self.forward(target, to_client, self.download, connection, "download"))
        except (ConnectionResetError, BrokenPipeError):
            self.resets += 1
        except Exception as exc:
            self.errors.append(repr(exc))
        finally:
            for stream in (to_target, to_client):
                if stream is not None:
                    stream.close()
                    with suppress(OSError):
                        await stream.wait_closed()

    def report(self):
        return {"one_way_ms": self.delay_ns / 1e6, "connections": self.connections,
                "upload": self.upload.report(), "download": self.download.report(),
                "resets": self.resets, "forced_closes": self.forced_closes, "errors": self.errors}


async def serve(args):
    link = DelayLink(args.target_port, args.one_way_ms, args.listen_port, target_host=args.target_host)
    try:
        async with link:
            print(f"Listening on 127.0.0.1:{link.port}", flush=True)
            await link.server.serve_forever()
    finally:
        print(json.dumps(link.report()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--target-port", type=int, required=True)
    parser.add_argument("--target-host", default="127.0.0.1")
    parser.add_argument("--one-way-ms", type=float, required=True)
    asyncio.run(serve(parser.parse_args()))
