# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest


@pytest.mark.parametrize("rows", [1, 9, 12])
def test_residual_written_into_reserved_prefix(rows):
    import torch
    import torch_npu

    from vllm_ascend.edge_cloud import worker
    from vllm_ascend.utils import enable_custom_op

    lib = Path(worker.__file__).with_name("edge_cloud_norm_out.so")
    if not lib.exists():
        pytest.skip("build and install the optional boundary benchmark extension")
    torch.ops.load_library(str(lib))
    torch.manual_seed(4800 + rows)
    x, residual = (torch.randn(rows, 1024, dtype=torch.float16, device="npu") for _ in range(2))
    gamma = torch.ones_like(x[0])
    slab = torch.full((2, 48, 1024), -7, dtype=x.dtype, device=x.device)
    target = slab[1, :rows]
    custom = enable_custom_op()
    if custom:
        y, _, expected = torch.ops._C_ascend.npu_add_rms_norm_bias(x, residual, gamma, None, 1e-6)
    else:
        y, _, expected = torch_npu.npu_add_rms_norm(x, residual, gamma, 1e-6)
    result = torch.ops.edge_cloud_boundary.norm_into(x, residual, gamma, 1e-6, custom, target)
    assert torch.equal(y, result) and torch.equal(expected, target)
    assert (slab[0] == -7).all().item() and (slab[1, rows:] == -7).all().item()
