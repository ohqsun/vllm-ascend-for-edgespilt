# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm_ascend.edge_cloud.model import OwnedBackbone, OwnedMoeBackbone, backbone_type, local_stages
from vllm_ascend.edge_cloud.protocol import Layout


def test_owned_layers_cover_each_request_once():
    layout = Layout((4, 8, 16, 24), (2, 4, 6, 7), (2, 4, 6, 7))
    for entry in range(4):
        edge = local_stages(layout, [entry])
        cloud = local_stages(layout, None)[entry:]
        path = (*edge[:-1], *cloud, edge[-1])
        assert [i for s in path for i in range(*layout.layers(s, 32))] == list(range(32))


def test_moe_partition_retains_checkpoint_indices_including_last_layer():
    layout = Layout((2, 4, 6, 8), (512, 1024, 1536, 2048), (16, 32, 48, 64))
    assert backbone_type("qwen3", None, layout) is OwnedBackbone
    assert backbone_type("qwen3_moe", None, layout) is OwnedMoeBackbone
    for entry, cut in enumerate(layout.cuts):
        edge = local_stages(layout, [entry])
        cloud = local_stages(layout, None)[entry:]
        assert [i for s in edge for i in range(*layout.layers(s, 48))] == [*range(cut), 47]
        assert [i for s in cloud for i in range(*layout.layers(s, 48))] == list(range(cut, 47))


@pytest.mark.parametrize("model,quant", [("qwen3_moe", "awq"), ("qwen3", "int8"), ("llama", None)])
def test_reject_unsupported_partition_types(model, quant):
    with pytest.raises(ValueError, match="requires an unquantized"):
        backbone_type(model, quant, Layout((2, 4), (8, 16), (4, 8)))


def test_moe_rejects_dense_only_boundary_fusions():
    layout = Layout((2, 4), (8, 16), (4, 8), frozen_cycle_graph=True, cycle_boundary="reserved")
    with pytest.raises(ValueError, match="masked"):
        backbone_type("qwen3_moe", None, layout)
