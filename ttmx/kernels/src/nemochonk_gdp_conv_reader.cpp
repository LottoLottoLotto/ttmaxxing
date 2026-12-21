// SPDX-License-Identifier: Apache-2.0
// K2/K3 NemoChonk FP32 Causal Conv1d (k=4) + SiLU Reader (NCRISC):
// Packs head h's (q, k[0..2], v[0..2]) into ONE 32x32 FP32 tile (rows 0..21 for real dims) per step t,
// reads conv_w (4 tiles) and initial conv_state (3 tiles) ONCE before t=0.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kTileBytes = 4096;

inline void zero_l1(uint32_t addr, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t chunk = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), addr + off, chunk);
    }
}

inline uint32_t fp32_row_off(uint32_t r) {
    return (r >= 16u) ? (2048u + (r - 16u) * 64u) : (r * 64u);
}

// Copy row `src_r` of a 32x32 FP32 tile at `src_noc` into row `dst_r` of `dst_l1`.
inline void read_row_to_row(uint64_t src_noc, uint32_t src_r, uint32_t dst_l1, uint32_t dst_r) {
    const uint32_t s_off = fp32_row_off(src_r);
    const uint32_t d_off = fp32_row_off(dst_r);
    noc_async_read(src_noc + s_off, dst_l1 + d_off, 64);
    noc_async_read(src_noc + s_off + 1024u, dst_l1 + d_off + 1024u, 64);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t Nh = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr uint32_t qkvg_nt = get_compile_time_arg_val(5);
    constexpr bool qkvg_is_dram = get_compile_time_arg_val(6) == 1;
    constexpr bool w_is_dram = get_compile_time_arg_val(7) == 1;
    constexpr bool st_is_dram = get_compile_time_arg_val(8) == 1;

    const uint32_t head = get_arg_val<uint32_t>(0);
    const auto qkvg_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<qkvg_is_dram>(), get_arg_val<uint32_t>(1), kTileBytes);
    const auto w_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<w_is_dram>(), get_arg_val<uint32_t>(2), kTileBytes);
    const auto st_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<st_is_dram>(), get_arg_val<uint32_t>(3), kTileBytes);

    // 1. Read conv weights (4 tiles) and initial rolling conv state (3 tiles) ONCE
    cb_reserve_back(0, 4);
    const uint32_t w_l1 = get_write_ptr(0);
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_read(get_noc_addr(head * 4 + i, w_acc), w_l1 + i * kTileBytes, kTileBytes);
    }
    cb_reserve_back(1, 3);
    const uint32_t st_l1 = get_write_ptr(1);
    for (uint32_t i = 0; i < 3; ++i) {
        noc_async_read(get_noc_addr(head * 3 + i, st_acc), st_l1 + i * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(0, 4);
    cb_push_back(1, 3);

    const uint32_t q_col0 = head * Dk_tiles;
    const uint32_t k_col0 = H * Dk_tiles + head * Nh * Dk_tiles;
    const uint32_t v_col0 = H * (1u + Nh) * Dk_tiles + head * Nh * Dv_tiles;

    // 2. For each step t, pack (q, k[0..2], v[0..2]) into ONE 32x32 FP32 tile -> CB 2
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t tr = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t row_base = tr * qkvg_nt;

        cb_reserve_back(2, 1);
        const uint32_t x_l1 = get_write_ptr(2);
        zero_l1(x_l1, kTileBytes);
        noc_async_read_barrier();

        uint32_t dst_r = 0;
        for (uint32_t d = 0; d < Dk_tiles; ++d) {
            read_row_to_row(get_noc_addr(row_base + q_col0 + d, qkvg_acc), r, x_l1, dst_r++);
        }
        for (uint32_t d = 0; d < Nh * Dk_tiles; ++d) {
            read_row_to_row(get_noc_addr(row_base + k_col0 + d, qkvg_acc), r, x_l1, dst_r++);
        }
        for (uint32_t d = 0; d < Nh * Dv_tiles; ++d) {
            read_row_to_row(get_noc_addr(row_base + v_col0 + d, qkvg_acc), r, x_l1, dst_r++);
        }
        noc_async_read_barrier();
        cb_push_back(2, 1);
    }
}
