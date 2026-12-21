// SPDX-License-Identifier: Apache-2.0
// LC1 Tiny 1-core BRISC bit-copy: packs iw_pad [1, 1, B, 32] FP32 TILE into block-diagonal
// W_iw [1, 1, 32, 32] FP32 TILE where row b has iw[b, 0..3] at columns b*4 .. b*4+3 (0 elsewhere).
// Pure uint32 bit-copy, ZERO float ops, ~2 us!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;

static inline uint32_t fp32_tile_idx(uint32_t r, uint32_t c) {
    const uint32_t face = ((r >= 16u) ? 2u : 0u) + ((c >= 16u) ? 1u : 0u);
    return face * 256u + (r & 15u) * 16u + (c & 15u);
}
}  // namespace

void kernel_main() {
    constexpr bool iw_is_dram   = get_compile_time_arg_val(0) == 1;
    constexpr bool wout_is_dram = get_compile_time_arg_val(1) == 1;

    const uint32_t iw_addr   = get_arg_val<uint32_t>(0);
    const uint32_t wout_addr = get_arg_val<uint32_t>(1);
    const uint32_t raw_B     = get_arg_val<uint32_t>(2);
    const uint32_t B         = (raw_B <= 8u) ? raw_B : 8u;

    const auto iw_acc   = TensorAccessor(tensor_accessor::make_interleaved_dspec<iw_is_dram>(),   iw_addr,   kFp32TileBytes);
    const auto wout_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<wout_is_dram>(), wout_addr, kFp32TileBytes);

    const uint32_t in_base  = get_write_ptr(tt::CBIndex::c_0);  // 4096 B
    const uint32_t out_base = get_write_ptr(tt::CBIndex::c_1);  // 4096 B

    noc_async_read(get_noc_addr(0, iw_acc), in_base, kFp32TileBytes);
    noc_async_read_barrier();

    const uint32_t* src = reinterpret_cast<const uint32_t*>(in_base);
    uint32_t* dst = reinterpret_cast<uint32_t*>(out_base);
    for (uint32_t i = 0; i < 1024u; ++i) dst[i] = 0u;

    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t h = 0; h < 4u; ++h) {
            dst[fp32_tile_idx(b, b * 4u + h)] = src[fp32_tile_idx(b, h)];
        }
    }

    noc_async_write(out_base, get_noc_addr(0, wout_acc), kFp32TileBytes);
    noc_async_write_barrier();
}
