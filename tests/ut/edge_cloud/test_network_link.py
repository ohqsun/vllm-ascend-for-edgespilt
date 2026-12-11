# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import time

import pytest

from examples.disaggregated.edge_cloud.network_link import DelayLink


@pytest.mark.parametrize("delay", [-1, float("inf"), float("nan")])
def test_invalid_link_delay(delay):
    with pytest.raises(ValueError):
        DelayLink(1234, delay)


@pytest.mark.parametrize(("delay", "target"), [(0, None), (10, None), (0, "127.0.0.2")])
def test_bidirectional_delay_payload_and_half_close(delay, target, tmp_path):
    async def check():
        async def echo(reader, writer):
            body = await reader.read()
            writer.write(body[::-1])
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(echo, target or "127.0.0.1", 0) as server:
            trace = tmp_path / "chunks.jsonl"
            destination = {"target_host": target} if target else {}
            async with DelayLink(server.sockets[0].getsockname()[1], delay, trace_path=trace, **destination) as link:
                data = bytes(range(251)) * 1100
                reader, writer = await asyncio.open_connection("127.0.0.1", link.port)
                start = time.monotonic_ns()
                writer.write(data)
                writer.write_eof()
                await writer.drain()
                assert await asyncio.wait_for(reader.read(), 5) == data[::-1]
                assert time.monotonic_ns() - start >= 2 * delay * 1e6
                writer.close()
                await writer.wait_closed()
            report = link.report()
            chunks = [json.loads(line) for line in trace.read_text().splitlines()]
            for direction in ("upload", "download"):
                recorded = [r for r in chunks if r["direction"] == direction]
                assert sum(r["bytes"] for r in recorded) == len(data)
                assert all(r["write_ns"] - r["read_ns"] >= delay * 1e6 for r in recorded)
                assert report[direction]["bytes"] == len(data)
                assert report[direction]["chunks"] > 1
                assert report[direction]["min_ms"] >= delay
            assert report["connections"] == 1 and not report["errors"]
            assert report["resets"] == report["forced_closes"] == 0

    asyncio.run(check())
