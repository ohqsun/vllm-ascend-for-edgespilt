# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import pytest

from vllm_ascend.edge_cloud.pages import PageLedger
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


@pytest.mark.parametrize(("length", "sessions", "blocks"), [(256, 64, 129), (257, 3, 10)])
def test_resident_pool_reserves_the_full_growth_of_each_session(length, sessions, blocks):
    base = Layout((2, 4), (4, 8), (1, 2), max_model_len=length, block_size=128, blocks=2)
    sized = base.with_resident_sessions(sessions)
    assert base.blocks == 2 and sized.blocks == blocks
    assert sized.with_resident_sessions(1) is sized
    ledger = PageLedger(sized, (0, 1))
    for i in range(sessions):
        assert ledger.open(str(i), 0, length, (0, 1))
    assert not ledger.open("next", 1, length, (1,))
    ledger.release("0")
    assert ledger.open("next", 1, length, (1,))


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_invalid_resident_pool_target(invalid):
    with pytest.raises(ValueError, match="positive integer"):
        Layout((2,), (4,), (1,)).with_resident_sessions(invalid)


@pytest.mark.parametrize("caps", [(), (0, 3), (3, 2), (2, 9)])
def test_decode_budgets_fit_each_physical_stage(caps):
    with pytest.raises(ValueError, match="decode token limits"):
        Layout((2, 4), (4, 8), (4, 8), decode_tokens=caps)


def test_graph_shape_must_fit_the_decode_budget():
    with pytest.raises(ValueError, match="decode graph"):
        Layout((2,), (8,), (8,), decode_tokens=(2,), graph_shapes=((1, 1, 1),))
