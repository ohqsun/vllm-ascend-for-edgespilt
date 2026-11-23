# SPDX-License-Identifier: Apache-2.0
import os

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("Ascend edge/cloud target")
    group.addoption("--edge-cloud-model", help="Local dense Qwen3 safetensors checkpoint on the target")
    group.addoption("--edge-cloud-devices", help="Physical card IDs in order: edge, cloud rank 0, ...")


@pytest.fixture(scope="session")
def edge_cloud_target(request):
    model = request.config.getoption("--edge-cloud-model")
    if not model:
        pytest.skip("supply --edge-cloud-model on an Ascend A2/A3 test host")
    selected = request.config.getoption("--edge-cloud-devices") or os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if selected:
        cards = [s.strip() for s in selected.split(",")]
    else:
        import torch
        import torch_npu  # noqa: F401
        cards = list(map(str, range(torch.npu.device_count())))
    if len(set(cards)) != len(cards) or any(not card.isdecimal() for card in cards):
        pytest.fail("supply distinct physical card IDs")
    return model, cards
