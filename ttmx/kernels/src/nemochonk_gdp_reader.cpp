// SPDX-License-Identifier: Apache-2.0
// K2/K3 NemoChonk FP32 GDP Recurrence Reader (NCRISC):
// Reads per-head FP32 state S ONCE before t=0, then streams per-step (q, k[0..2], v[0..2], exp_g, beta[0..2])
// from standard FP32 TILE_LAYOUT tensors into row-0-canonical L1 tiles so T=1, T=2/4, and T=C execute identically.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kTileBytes = 4096;  // FP32 32x32 tile

inline void zero_l1(uint32_t addr, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t chunk = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), addr + off, chunk);
    }
}

// Copy row `r` (0..31) of a 32x32 FP32 tile from `src_tile_noc` into row 0 of `dst_tile_l1` (already zeroed).
// In FP32 TILE layout: face 0 (rows 0..15, cols 0..15) at 0; face 1 (rows 0..15, cols 16..31) at 1024;
// face 2 (rows 16..31, cols 0..15) at 2048; face 3 (rows 16..31, cols 16..31) at 3072. Each face row is 64 B.
inline void read_fp32_row_to_row0(uint64_t src_tile_noc, uint32_t r, uint32_t dst_tile_l1) {
    const uint32_t src_off = (r >= 16) ? (2048u + (r - 16u) * 64u) : (r * 64u);
    noc_async_read(src_tile_noc + src_off, dst_tile_l1, 64);
    noc_async_read(src_tile_noc + src_off + 1024u, dst_tile_l1 + 1024u, 64);
}
// Fill an entire 32x32 FP32 tile (1024 uint32 words) in L1 with one exact 32-bit IEEE FP32 word.
inline void fill_fp32_tile(uint32_t dst_tile_l1, uint32_t word) {
    auto* p = reinterpret_cast<volatile uint32_t*>(dst_tile_l1);
    for (uint32_t i = 0; i < 1024u; ++i) {
        p[i] = word;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Nh = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr bool q_is_dram = get_compile_time_arg_val(4) == 1;
    constexpr bool k_is_dram = get_compile_time_arg_val(5) == 1;
    constexpr bool v_is_dram = get_compile_time_arg_val(6) == 1;
    constexpr bool g_is_dram = get_compile_time_arg_val(7) == 1;
    constexpr bool b_is_dram = get_compile_time_arg_val(8) == 1;
    constexpr bool s_is_dram = get_compile_time_arg_val(9) == 1;

    constexpr uint32_t S_tiles = Dk_tiles * Dv_tiles;
    constexpr uint32_t T_tiles = (T + 31u) / 32u;
    constexpr uint32_t T3_tiles = (T * Nh + 31u) / 32u;

    const uint32_t head = get_arg_val<uint32_t>(0);
    const auto q_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<q_is_dram>(), get_arg_val<uint32_t>(1), kTileBytes);
    const auto k_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<k_is_dram>(), get_arg_val<uint32_t>(2), kTileBytes);
    const auto v_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<v_is_dram>(), get_arg_val<uint32_t>(3), kTileBytes);
    const auto g_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<g_is_dram>(), get_arg_val<uint32_t>(4), kTileBytes);
    const auto b_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<b_is_dram>(), get_arg_val<uint32_t>(5), kTileBytes);
    const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s_is_dram>(), get_arg_val<uint32_t>(6), kTileBytes);

    // 1. Read head's FP32 state S ONCE before t=0
    cb_reserve_back(0, S_tiles);
    const uint32_t s_l1 = get_write_ptr(0);
    const uint32_t s_base_tile = head * S_tiles;
    for (uint32_t i = 0; i < S_tiles; ++i) {
        noc_async_read(get_noc_addr(s_base_tile + i, s_acc), s_l1 + i * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(0, S_tiles);

    // Base tile indices for this head in [1, H, rows, cols]
    const uint32_t q_head_base = head * T_tiles * Dk_tiles;
    const uint32_t k_head_base = head * T3_tiles * Dk_tiles;
    const uint32_t v_head_base = head * T3_tiles * Dv_tiles;
    const uint32_t g_head_base = head * T_tiles;      // [1, H, T, 32] -> 1 col tile
    const uint32_t b_head_base = head * T3_tiles;     // [1, H, T*3, 32] -> 1 col tile

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t qt_tr = t >> 5;
        const uint32_t qt_r = t & 31u;

        // exp_g scalar at (row=t, col=0) -> broadcast exact 32-bit FP32 word across all 1024 elements of cb_g (CB 4)
        cb_reserve_back(4, 1);
        const uint32_t g_l1 = get_write_ptr(4);
        const uint32_t g_src_off = (qt_r >= 16u) ? (2048u + (qt_r - 16u) * 64u) : (qt_r * 64u);
        noc_async_read(get_noc_addr(g_head_base + qt_tr, g_acc) + g_src_off, g_l1, 16);
        noc_async_read_barrier();
        fill_fp32_tile(g_l1, *reinterpret_cast<volatile uint32_t*>(g_l1));
        cb_push_back(4, 1);

        // k[t, hh], v[t, hh], beta[t, hh] for hh = 0..Nh-1
        cb_reserve_back(2, Nh * Dk_tiles);
        cb_reserve_back(3, Nh * Dv_tiles);
        cb_reserve_back(5, Nh);
        const uint32_t k_l1 = get_write_ptr(2);
        const uint32_t v_l1 = get_write_ptr(3);
        const uint32_t b_l1 = get_write_ptr(5);
        zero_l1(k_l1, Nh * Dk_tiles * kTileBytes);
        zero_l1(v_l1, Nh * Dv_tiles * kTileBytes);
        zero_l1(b_l1, Nh * kTileBytes);
        noc_async_read_barrier();

        for (uint32_t hh = 0; hh < Nh; ++hh) {
            const uint32_t row3 = t * Nh + hh;
            const uint32_t tr3 = row3 >> 5;
            const uint32_t r3 = row3 & 31u;
            for (uint32_t d = 0; d < Dk_tiles; ++d) {
                read_fp32_row_to_row0(
                    get_noc_addr(k_head_base + tr3 * Dk_tiles + d, k_acc),
                    r3,
                    k_l1 + (hh * Dk_tiles + d) * kTileBytes);
            }
            for (uint32_t d = 0; d < Dv_tiles; ++d) {
                read_fp32_row_to_row0(
                    get_noc_addr(v_head_base + tr3 * Dv_tiles + d, v_acc),
                    r3,
                    v_l1 + (hh * Dv_tiles + d) * kTileBytes);
            }
            const uint32_t b_src_off = (r3 >= 16u) ? (2048u + (r3 - 16u) * 64u) : (r3 * 64u);
            noc_async_read(get_noc_addr(b_head_base + tr3, b_acc) + b_src_off, b_l1 + hh * kTileBytes, 16);
        }
        noc_async_read_barrier();
        for (uint32_t hh = 0; hh < Nh; ++hh) {
            const uint32_t b_tile = b_l1 + hh * kTileBytes;
            fill_fp32_tile(b_tile, *reinterpret_cast<volatile uint32_t*>(b_tile));
        }
        cb_push_back(2, Nh * Dk_tiles);
        cb_push_back(3, Nh * Dv_tiles);
        cb_push_back(5, Nh);

        // q[t] -> cb_q (CB 1)
        cb_reserve_back(1, Dk_tiles);
        const uint32_t q_l1 = get_write_ptr(1);
        zero_l1(q_l1, Dk_tiles * kTileBytes);
        noc_async_read_barrier();
        for (uint32_t d = 0; d < Dk_tiles; ++d) {
            read_fp32_row_to_row0(
                get_noc_addr(q_head_base + qt_tr * Dk_tiles + d, q_acc),
                qt_r,
                q_l1 + d * kTileBytes);
        }
        noc_async_read_barrier();
        cb_push_back(1, Dk_tiles);
    }
}
