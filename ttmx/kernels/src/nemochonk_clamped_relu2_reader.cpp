// SPDX-License-Identifier: Apache-2.0
// D3-MoE: Fused 1-Launch FP32 Clamped Squared-ReLU -> RNE BF16 Reader (NCRISC).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;

inline void fill_fp32_tile(uint32_t addr, uint32_t bits) {
    auto* p = reinterpret_cast<volatile uint32_t*>(addr);
    for (uint32_t i = 0; i < 1024u; ++i) p[i] = bits;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kTilesPerCore = get_compile_time_arg_val(0);
    constexpr bool in_dram = get_compile_time_arg_val(1) == 1;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t in_addr = get_arg_val<uint32_t>(1);
    const uint32_t inv_clamp_bits = get_arg_val<uint32_t>(2);
    const uint32_t clamp_bits = get_arg_val<uint32_t>(3);

    const auto in_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<in_dram>(), in_addr, kFp32TileBytes);
    const uint32_t tile0 = cid * kTilesPerCore;

    // CB 1: 2 scalar tiles [inv_clamp, clamp]
    cb_reserve_back(1, 2);
    const uint32_t sc_ptr = get_write_ptr(1);
    fill_fp32_tile(sc_ptr, inv_clamp_bits);
    fill_fp32_tile(sc_ptr + kFp32TileBytes, clamp_bits);
    cb_push_back(1, 2);

    // CB 0: kTilesPerCore input FP32 tiles
    cb_reserve_back(0, kTilesPerCore);
    const uint32_t p0 = get_write_ptr(0);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(tile0 + i, in_acc), p0 + i * kFp32TileBytes, kFp32TileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(0, kTilesPerCore);
}
