# SPDX-License-Identifier: Apache-2.0
"""A segment does not start at the first expert owned by this process."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.edge_cloud import device


def test_suffix_selects_operator_by_name_not_model_wide_cursor():
    layers = ["model.layers.0.mlp.experts", "model.layers.47.mlp.experts"]
    ctx = SimpleNamespace(all_moe_layers=layers, moe_layer_index=0)
    batch = SimpleNamespace(positions=SimpleNamespace(numel=lambda: 1), metadata={}, layer_slots={"tail": [0]})
    attention = SimpleNamespace(cfg=object())
    with (patch.object(device, "set_ascend_forward_context", return_value=nullcontext()),
          patch.object(device, "get_forward_context", return_value=ctx)):
        with device.SegmentAttention.context(attention, batch):
            assert ctx.all_moe_layers is None
            assert ctx.slot_mapping is batch.layer_slots
    assert layers == ["model.layers.0.mlp.experts", "model.layers.47.mlp.experts"]
