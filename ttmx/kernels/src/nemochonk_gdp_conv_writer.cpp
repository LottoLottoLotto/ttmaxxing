// SPDX-License-Identifier: Apache-2.0
// K2/K3 NemoChonk FP32 Causal Conv1d (k=4) + SiLU Writer (BRISC):
// Unpacks each step's packed 32x32 FP32 tile (cb_y) into standard FP32 TILE tensors:
//   q_c [1, H, T, Dk], k_c [1, H, T*3, Dk], v_c [1, H, T*3, Dv]
// using L1 32-row staging buffers, and writes optional snapshots + final conv_state back to DRAM.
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

inline void copy_row_to_row_l1(uint32_t src_tile_l1, uint32_t src_r, uint32_t dst_tile_l1, uint32_t dst_r) {
    const uint32_t s_off = fp32_row_off(src_r);
    const uint32_t d_off = fp32_row_off(dst_r);
    auto* s0 = reinterpret_cast<volatile uint32_t*>(src_tile_l1 + s_off);
    auto* s1 = reinterpret_cast<volatile uint32_t*>(src_tile_l1 + s_off + 1024u);
    auto* d0 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + d_off);
    auto* d1 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + d_off + 1024u);
    for (uint32_t i = 0; i < 16u; ++i) {
        d0[i] = s0[i];
        d1[i] = s1[i];
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Nh = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr bool save_snaps = get_compile_time_arg_val(4) == 1;
    constexpr bool qc_is_dram = get_compile_time_arg_val(5) == 1;
    constexpr bool kc_is_dram = get_compile_time_arg_val(6) == 1;
    constexpr bool vc_is_dram = get_compile_time_arg_val(7) == 1;
    constexpr bool st_is_dram = get_compile_time_arg_val(8) == 1;
    constexpr bool snap_is_dram = get_compile_time_arg_val(9) == 1;

    constexpr uint32_t T_tiles = (T + 31u) / 32u;
    constexpr uint32_t T3_tiles = (T * Nh + 31u) / 32u;

    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t num_heads = get_arg_val<uint32_t>(1);
    const auto qc_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<qc_is_dram>(), get_arg_val<uint32_t>(2), kTileBytes);
    const auto kc_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<kc_is_dram>(), get_arg_val<uint32_t>(3), kTileBytes);
    const auto vc_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<vc_is_dram>(), get_arg_val<uint32_t>(4), kTileBytes);
    const auto st_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<st_is_dram>(), get_arg_val<uint32_t>(5), kTileBytes);
    const auto snap_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<snap_is_dram>(), get_arg_val<uint32_t>(6), kTileBytes);

    const uint32_t q_head_base = head * T_tiles * Dk_tiles;
    const uint32_t k_head_base = head * T3_tiles * Dk_tiles;
    const uint32_t v_head_base = head * T3_tiles * Dv_tiles;

    // L1 32-row staging buffers: CB 26 (q), CB 27 (k), CB 28 (v)
    cb_reserve_back(26, Dk_tiles);
    cb_reserve_back(27, Dk_tiles);
    cb_reserve_back(28, Dv_tiles);
    const uint32_t q_stg = get_write_ptr(26);
    const uint32_t k_stg = get_write_ptr(27);
    const uint32_t v_stg = get_write_ptr(28);
    zero_l1(q_stg, Dk_tiles * kTileBytes);
    zero_l1(k_stg, Dk_tiles * kTileBytes);
    zero_l1(v_stg, Dv_tiles * kTileBytes);
    noc_async_read_barrier();

    for (uint32_t t = 0; t < T; ++t) {
        cb_wait_front(24, 1);
        const uint32_t y_l1 = get_read_ptr(24);

        // Unpack q (rows 0..Dk_tiles-1) -> row t of q_c
        const uint32_t q_tr = t >> 5;
        const uint32_t q_r = t & 31u;
        uint32_t src_r = 0;
        for (uint32_t d = 0; d < Dk_tiles; ++d) {
            copy_row_to_row_l1(y_l1, src_r++, q_stg + d * kTileBytes, q_r);
        }
        if (q_r == 31u || t + 1 == T) {
            for (uint32_t d = 0; d < Dk_tiles; ++d) {
                noc_async_write(q_stg + d * kTileBytes, get_noc_addr(q_head_base + q_tr * Dk_tiles + d, qc_acc), kTileBytes);
            }
            noc_async_write_barrier();
            if (t + 1 < T) {
                zero_l1(q_stg, Dk_tiles * kTileBytes);
                noc_async_read_barrier();
            }
        }

        // Unpack k[0..2] -> rows t*3+hh of k_c
        for (uint32_t hh = 0; hh < Nh; ++hh) {
            const uint32_t row3 = t * Nh + hh;
            const uint32_t tr3 = row3 >> 5;
            const uint32_t r3 = row3 & 31u;
            for (uint32_t d = 0; d < Dk_tiles; ++d) {
                copy_row_to_row_l1(y_l1, src_r++, k_stg + d * kTileBytes, r3);
            }
            if (r3 == 31u || (t + 1 == T && hh + 1 == Nh)) {
                for (uint32_t d = 0; d < Dk_tiles; ++d) {
                    noc_async_write(k_stg + d * kTileBytes, get_noc_addr(k_head_base + tr3 * Dk_tiles + d, kc_acc), kTileBytes);
                }
                noc_async_write_barrier();
                if (!(t + 1 == T && hh + 1 == Nh)) {
                    zero_l1(k_stg, Dk_tiles * kTileBytes);
                    noc_async_read_barrier();
                }
            }
        }

        // Unpack v[0..2] -> rows t*3+hh of v_c
        for (uint32_t hh = 0; hh < Nh; ++hh) {
            const uint32_t row3 = t * Nh + hh;
            const uint32_t tr3 = row3 >> 5;
            const uint32_t r3 = row3 & 31u;
            for (uint32_t d = 0; d < Dv_tiles; ++d) {
                copy_row_to_row_l1(y_l1, src_r++, v_stg + d * kTileBytes, r3);
            }
            if (r3 == 31u || (t + 1 == T && hh + 1 == Nh)) {
                for (uint32_t d = 0; d < Dv_tiles; ++d) {
                    noc_async_write(v_stg + d * kTileBytes, get_noc_addr(v_head_base + tr3 * Dv_tiles + d, vc_acc), kTileBytes);
                }
                noc_async_write_barrier();
                if (!(t + 1 == T && hh + 1 == Nh)) {
                    zero_l1(v_stg, Dv_tiles * kTileBytes);
                    noc_async_read_barrier();
                }
            }
        }

        cb_pop_front(24, 1);

        // Emit snapshot or final rolling state (3 tiles)
        if (save_snaps && t + 1 < T) {
            cb_wait_front(25, 3);
            const uint32_t s_src = get_read_ptr(25);
            const uint32_t snap_base = (t * num_heads + head) * 3u;
            for (uint32_t i = 0; i < 3; ++i) {
                noc_async_write(s_src + i * kTileBytes, get_noc_addr(snap_base + i, snap_acc), kTileBytes);
            }
            noc_async_write_barrier();
            cb_pop_front(25, 3);
        } else if (t + 1 == T) {
            cb_wait_front(25, 3);
            const uint32_t s_src = get_read_ptr(25);
            for (uint32_t i = 0; i < 3; ++i) {
                noc_async_write(s_src + i * kTileBytes, get_noc_addr(head * 3u + i, st_acc), kTileBytes);
            }
            noc_async_write_barrier();
            cb_pop_front(25, 3);
        }
    }

    cb_push_back(26, Dk_tiles);
    cb_push_back(27, Dk_tiles);
    cb_push_back(28, Dv_tiles);
}
