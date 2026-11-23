# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm_ascend.edge_cloud.protocol import Message, Work
from vllm_ascend.edge_cloud.transport import check_frames, pack, split_frames, unpack


def test_variable_length_prefill_rows_return_to_their_owner():
    unit = Work("r", 0, 0, 0, 3, "prefill", False)
    message = Message("result", "r", work=unit)
    payload = (b"abcdef", b"ABCDEF")
    header, frames = unpack(pack(message, payload))
    assert header == message
    check_frames(frames, 3, 1, 2)
    assert list(split_frames(frames, [2, 1], 2)) == [(b"abcd", b"ABCD"), (b"ef", b"EF")]
    with pytest.raises(ValueError):
        unpack(pack(message, payload[:1]))


def test_local_checkpoint_identity_tracks_weight_contents(tmp_path):
    from types import SimpleNamespace
    from vllm_ascend.edge_cloud.transport import checkpoint_digest

    config = SimpleNamespace(model=str(tmp_path))
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"one")
    first = checkpoint_digest(config)
    weights.write_bytes(b"two")
    assert checkpoint_digest(config) != first
