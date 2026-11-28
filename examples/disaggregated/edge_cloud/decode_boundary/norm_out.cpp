// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include "aclnn_torch_adapter/op_api_common.h"

thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;

namespace {
at::Tensor norm_into(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight,
                     double epsilon, bool custom, at::Tensor destination) {
    TORCH_CHECK(x.dim() == 2 && destination.sizes() == x.sizes() && residual.sizes() == x.sizes(),
                "expected matching [tokens, hidden] tensors");
    TORCH_CHECK(x.scalar_type() == destination.scalar_type() && x.device() == destination.device()
                && destination.is_contiguous(), "invalid residual output buffer");
    auto normalized = at::empty_like(x);
    auto inv_rms = at::empty({x.size(0), 1}, x.options().dtype(at::kFloat));
    if (custom) {
        c10::optional<at::Tensor> bias;
        EXEC_NPU_CMD(aclnnAddRmsNormBias, x, residual, weight, bias, epsilon, normalized, inv_rms, destination);
    } else {
        EXEC_NPU_CMD(aclnnAddRmsNorm, x, residual, weight, epsilon, normalized, inv_rms, destination);
    }
    return normalized;
}
} // namespace

TORCH_LIBRARY(edge_cloud_boundary, m) {
    m.def("norm_into(Tensor x, Tensor residual, Tensor weight, float epsilon, bool custom, Tensor(a!) destination) -> Tensor");
    m.impl("norm_into", c10::DispatchKey::PrivateUse1, TORCH_FN(norm_into));
}
