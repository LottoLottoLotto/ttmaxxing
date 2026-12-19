// SPDX-License-Identifier: Apache-2.0
// S6-MoE: Fused Router (sigmoid + bias + top-k) + Latent FP32->BF16 Reader (NCRISC).
// 8 cores: each core cid in 0..7 reads:
//   - 2 FP32 gate logit tiles (cid*2, cid*2+1) from gd [1,1,M,1280] -> CB 0
//   - 2 FP32 bias tiles (cid*2, cid*2+1) from bias32 [1,1,32,512]   -> CB 1
//   - 3 FP32 latent tiles (16+cid*3 .. 16+cid*3+2) from gd          -> CB 2
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
}

void kernel_main() {
    constexpr uint32_t kGateTilesPerCore = get_compile_time_arg_val(0);  // 2
    constexpr uint32_t kLatTilesPerCore = get_compile_time_arg_val(1);   // 3
    constexpr uint32_t kLatTileOffset = get_compile_time_arg_val(2);     // 16
    constexpr bool gd_dram = get_compile_time_arg_val(3) == 1;
    constexpr bool bias_dram = get_compile_time_arg_val(4) == 1;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t gd_addr = get_arg_val<uint32_t>(1);
    const uint32_t bias_addr = get_arg_val<uint32_t>(2);

    const auto gd_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<gd_dram>(), gd_addr, kFp32TileBytes);
    const auto bias_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<bias_dram>(), bias_addr, kFp32TileBytes);

    // 1. Read gate logits + biases
    cb_reserve_back(0, kGateTilesPerCore);
    cb_reserve_back(1, kGateTilesPerCore);
    const uint32_t g_dst = get_write_ptr(0);
    const uint32_t b_dst = get_write_ptr(1);
    const uint32_t g0 = cid * kGateTilesPerCore;
    for (uint32_t i = 0; i < kGateTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(g0 + i, gd_acc), g_dst + i * kFp32TileBytes, kFp32TileBytes);
        noc_async_read(get_noc_addr(g0 + i, bias_acc), b_dst + i * kFp32TileBytes, kFp32TileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(0, kGateTilesPerCore);
    cb_push_back(1, kGateTilesPerCore);

    // 2. Read latent tiles
    cb_reserve_back(2, kLatTilesPerCore);
    const uint32_t l_dst = get_write_ptr(2);
    const uint32_t l0 = kLatTileOffset + cid * kLatTilesPerCore;
    for (uint32_t j = 0; j < kLatTilesPerCore; ++j) {
        noc_async_read(get_noc_addr(l0 + j, gd_acc), l_dst + j * kFp32TileBytes, kFp32TileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(2, kLatTilesPerCore);
}
