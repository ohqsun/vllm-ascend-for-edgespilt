# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import zmq

from vllm_ascend.edge_cloud.output_region import create_output, map_output, planes, publish
from vllm_ascend.edge_cloud.protocol import Layout
from vllm_ascend.edge_cloud.transport import split_frames


def test_shared_output_detaches_name_and_network_messages(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    rank = []

    def rpc(name, path, size):
        assert name == "map_eager_output"
        rank.append(map_output(path, size))
        return [size, None, None, None]

    with create_output(rpc, 32) as reader, rank[0] as writer, zmq.Context() as ctx:
        assert not list(tmp_path.iterdir())
        with ctx.socket(zmq.PAIR) as output, ctx.socket(zmq.PAIR) as incoming:
            output.bind("inproc://output")
            incoming.connect("inproc://output")
            n = publish(writer, b"abcdefABCDEF")
            batches = list(split_frames(planes(reader, n, 6), [2, 1], 2))
            assert all(view.readonly for pair in batches for view in pair)
            output.send_multipart(batches[0])
            output.send_multipart(batches[1])
            del batches
            # Reuse storage before the downstream edge consumes either result.
            publish(writer, b"123456654321")
            assert incoming.recv_multipart() == [b"abcd", b"ABCD"]
            assert incoming.recv_multipart() == [b"ef", b"EF"]
            assert tuple(map(bytes, planes(reader, 12, 6))) == (b"123456", b"654321")


@pytest.mark.parametrize("size", [0, 3, 8])
def test_invalid_output_does_not_overwrite_storage(size):
    region = bytearray(b"4567")
    with pytest.raises(ValueError):
        publish(region, bytes(size))
    with pytest.raises(ValueError):
        planes(region, size, 2)
    assert region == b"4567"


@pytest.mark.parametrize("ordering", [{}, dict(frozen_cycle_graph=True, retire_cycle_together=True,
                                               overlap_uploads=True, async_cycle=True, dispatch_before_egress=True)])
def test_shared_output_requires_strictly_synchronous_send(ordering):
    with pytest.raises(ValueError, match="shared_eager_output"):
        Layout((2,), (16,), (16,), shared_eager_output=True, **ordering)
