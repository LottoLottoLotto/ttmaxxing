// SPDX-License-Identifier: Apache-2.0
// D3-MoE: Fused 1-Launch FP32 Clamped Squared-ReLU -> RNE BF16 Writer (BRISC).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;
}

void kernel_main() {
    constexpr uint32_t kTilesPerCore = get_compile_time_arg_val(0);
    constexpr bool out_dram = get_compile_time_arg_val(1) == 1;
    constexpr bool kOutFp32 = get_compile_time_arg_val(2) == 1;
    constexpr uint32_t kOutTileBytes = kOutFp32 ? kFp32TileBytes : kBf16TileBytes;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_tile_offset = get_arg_val<uint32_t>(2);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out_dram>(), out_addr, kOutTileBytes);
    const uint32_t tile0 = out_tile_offset + cid * kTilesPerCore;

    cb_wait_front(16, kTilesPerCore);
    const uint32_t src = get_read_ptr(16);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_write(src + i * kOutTileBytes, get_noc_addr(tile0 + i, out_acc), kOutTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(16, kTilesPerCore);
}
