// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void edge_cloud_stamp_kernel(GM_ADDR address) {
    AscendC::GlobalTensor<int64_t> slot;
    slot.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(address), 8);
    slot.SetValue(0, static_cast<int64_t>(AscendC::GetSystemCycle()));
    AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(slot);
}

extern "C" void edge_cloud_cycle_stamp(void* stream, void* address) {
    edge_cloud_stamp_kernel<<<1, nullptr, stream>>>(static_cast<uint8_t*>(address));
}
