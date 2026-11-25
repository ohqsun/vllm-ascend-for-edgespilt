# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import pytest

from vllm_ascend.edge_cloud.protocol import Layout, Message, Work


def test_half_open_layer_ranges():
    layout = Layout((4, 8, 16, 24), (2, 4, 6, 7), (2, 4, 6, 7))
    assert [layout.layers(i, 32) for i in range(-1, 5)] == [
        (0, 4), (4, 8), (8, 16), (16, 24), (24, 31), (31, 32)
    ]
    with pytest.raises(ValueError):
        layout.layers(0, 25)


def test_work_round_trip():
    work = Work("r", 2, 1, 9, 1, "decode", True)
    msg = Message("work", "r", work=work)
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(msg), type=Message) == msg
    with pytest.raises(ValueError):
        Work("r", 2, 1, 9, 2, "decode", True)


def test_cloud_aggregate_limits_preserve_the_negotiated_upload_size():
    from types import SimpleNamespace

    from vllm_ascend.edge_cloud.transport import checkpoint_key

    edge = Layout((2, 4), (4, 8), (1, 2))
    cloud = Layout(edge.cuts, (8, 16), (2, 4), upload_tokens=edge.tokens)
    cfg = SimpleNamespace(model_config=SimpleNamespace(dtype="float16"))

    def key(layout):
        return checkpoint_key(SimpleNamespace(config=cfg, layout=layout), "weights")

    assert edge.entry_upload_limits == cloud.entry_upload_limits == (4, 8)
    assert key(edge) == key(cloud)
    assert key(edge) != key(Layout(edge.cuts, cloud.tokens, cloud.sequences))
    for invalid in ((), (0, 8), (4, 17), (4, 8, 12)):
        with pytest.raises(ValueError, match="upload limit"):
            Layout(edge.cuts, cloud.tokens, cloud.sequences, upload_tokens=invalid)
