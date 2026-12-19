// SPDX-License-Identifier: Apache-2.0
// K2/K3 NemoChonk FP32 GDP Recurrence Writer (BRISC):
// Accumulates row 0 of cb_out (Dv_tiles FP32 tiles) into an L1 staging buffer and flushes each
// completed 32-row FP32 output tile to out[1, H, T, Dv] in DRAM/L1.
// Writes optional snapshots snaps_S[t, h] (t < T-1) and final state S[h] back to DRAM.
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

// Copy row 0 of `src_tile_l1` into row `r` (0..31) of `dst_tile_l1` (both in local L1).
inline void copy_row0_to_row_l1(uint32_t src_tile_l1, uint32_t dst_tile_l1, uint32_t r) {
    const uint32_t dst_off = (r >= 16u) ? (2048u + (r - 16u) * 64u) : (r * 64u);
    auto* s0 = reinterpret_cast<volatile uint32_t*>(src_tile_l1);
    auto* s1 = reinterpret_cast<volatile uint32_t*>(src_tile_l1 + 1024u);
    auto* d0 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + dst_off);
    auto* d1 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + dst_off + 1024u);
    for (uint32_t i = 0; i < 16u; ++i) {
        d0[i] = s0[i];
        d1[i] = s1[i];
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr bool save_snaps = get_compile_time_arg_val(3) == 1;
    constexpr bool out_is_dram = get_compile_time_arg_val(4) == 1;
    constexpr bool s_is_dram = get_compile_time_arg_val(5) == 1;
    constexpr bool snap_is_dram = get_compile_time_arg_val(6) == 1;

    constexpr uint32_t S_tiles = Dk_tiles * Dv_tiles;
    constexpr uint32_t T_tiles = (T + 31u) / 32u;

    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t num_heads = get_arg_val<uint32_t>(1);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out_is_dram>(), get_arg_val<uint32_t>(2), kTileBytes);
    const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s_is_dram>(), get_arg_val<uint32_t>(3), kTileBytes);
    const auto snap_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<snap_is_dram>(), get_arg_val<uint32_t>(4), kTileBytes);

    const uint32_t out_head_base = head * T_tiles * Dv_tiles;
    const uint32_t s_base_tile = head * S_tiles;

    // L1 output tile staging buffer (CB 26, Dv_tiles tiles)
    cb_reserve_back(26, Dv_tiles);
    const uint32_t ostage_l1 = get_write_ptr(26);
    zero_l1(ostage_l1, Dv_tiles * kTileBytes);
    noc_async_read_barrier();

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t tr = t >> 5;
        const uint32_t r = t & 31u;

        cb_wait_front(24, Dv_tiles);
        const uint32_t o_src = get_read_ptr(24);
        for (uint32_t d = 0; d < Dv_tiles; ++d) {
            copy_row0_to_row_l1(o_src + d * kTileBytes, ostage_l1 + d * kTileBytes, r);
        }
        cb_pop_front(24, Dv_tiles);

        // Flush completed 32-row tile (or final partial tile) to DRAM/L1 output
        if (r == 31u || t + 1 == T) {
            for (uint32_t d = 0; d < Dv_tiles; ++d) {
                noc_async_write(ostage_l1 + d * kTileBytes, get_noc_addr(out_head_base + tr * Dv_tiles + d, out_acc), kTileBytes);
            }
            noc_async_write_barrier();
            if (t + 1 < T) {
                zero_l1(ostage_l1, Dv_tiles * kTileBytes);
                noc_async_read_barrier();
            }
        }

        // Write optional snapshot (t < T-1) or final state (t == T-1)
        if (save_snaps && t + 1 < T) {
            cb_wait_front(25, S_tiles);
            const uint32_t s_src = get_read_ptr(25);
            const uint32_t snap_base = (t * num_heads + head) * S_tiles;
            for (uint32_t i = 0; i < S_tiles; ++i) {
                noc_async_write(s_src + i * kTileBytes, get_noc_addr(snap_base + i, snap_acc), kTileBytes);
            }
            noc_async_write_barrier();
            cb_pop_front(25, S_tiles);
        } else if (t + 1 == T) {
            cb_wait_front(25, S_tiles);
            const uint32_t s_src = get_read_ptr(25);
            for (uint32_t i = 0; i < S_tiles; ++i) {
                noc_async_write(s_src + i * kTileBytes, get_noc_addr(s_base_tile + i, s_acc), kTileBytes);
            }
            noc_async_write_barrier();
            cb_pop_front(25, S_tiles);
        }
    }
    cb_push_back(26, Dv_tiles);
}
