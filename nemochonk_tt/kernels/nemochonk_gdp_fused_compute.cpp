// SPDX-License-Identifier: Apache-2.0
// D3-GDP: Fused FP32 GDP Recurrence + Hardware-SFPU SiLU(gate)*o + Exact RMSNorm -> RNE BF16 Compute (TRISC).
// Zero soft-float expf/mul on BRISC! BRISC only sums 32 floats + 1 sqrtf per step.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"

namespace {
constexpr uint32_t cb_S_in = 0;
constexpr uint32_t cb_q = 1;
constexpr uint32_t cb_k = 2;
constexpr uint32_t cb_v = 3;
constexpr uint32_t cb_g = 4;
constexpr uint32_t cb_beta = 5;
constexpr uint32_t cb_gate = 7;
constexpr uint32_t cb_wnorm = 8;

constexpr uint32_t cb_S_a = 16;
constexpr uint32_t cb_S_b = 17;
constexpr uint32_t cb_vpred = 18;
constexpr uint32_t cb_delta = 19;
constexpr uint32_t cb_kt = 20;
constexpr uint32_t cb_upd = 21;
constexpr uint32_t cb_o_raw = 22;
constexpr uint32_t cb_S_mm = 23;

constexpr uint32_t cb_out = 24;      // BF16 output -> writer
constexpr uint32_t cb_S_out = 25;
constexpr uint32_t cb_gated = 29;    // FP32 o * silu(gate)
constexpr uint32_t cb_sq = 30;       // FP32 sum_d gated[d]^2 -> writer
constexpr uint32_t cb_inv = 31;      // FP32 inv_rms <- writer

inline void copy_tiles_fp32(uint32_t in_cb, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    copy_tile_to_dst_init_short(in_cb);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        copy_tile(in_cb, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}

inline void mul_sfpu_scalar_tile(uint32_t s_cb, uint32_t scalar_cb, uint32_t scalar_idx, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    for (uint32_t i = 0; i < count; i += 2u) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(s_cb);
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) copy_tile(s_cb, i + j, j);
        copy_tile_to_dst_init_short(scalar_cb);
        copy_tile(scalar_cb, scalar_idx, 2);
        mul_binary_tile_init();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) mul_binary_tile(j, 2, j);
        tile_regs_commit();
        tile_regs_wait();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) pack_tile(j, out_cb, i + j);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}

inline void add_sfpu_tiles(uint32_t a_cb, uint32_t b_cb, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    for (uint32_t i = 0; i < count; i += 2u) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(a_cb);
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) copy_tile(a_cb, i + j, j);
        copy_tile_to_dst_init_short(b_cb);
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) copy_tile(b_cb, i + j, 2u + j);
        add_binary_tile_init();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) add_binary_tile(j, 2u + j, j);
        tile_regs_commit();
        tile_regs_wait();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) pack_tile(j, out_cb, i + j);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}

inline void sub_mul_sfpu_tiles(
    uint32_t v_cb, uint32_t v_off, uint32_t vpred_cb, uint32_t beta_cb, uint32_t beta_idx, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(v_cb);     copy_tile(v_cb, v_off + i, 0);
        copy_tile_to_dst_init_short(vpred_cb); copy_tile(vpred_cb, i, 1);
        copy_tile_to_dst_init_short(beta_cb);  copy_tile(beta_cb, beta_idx, 2);
        sub_binary_tile_init();                sub_binary_tile(0, 1, 0);
        mul_binary_tile_init();                mul_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}

inline void transpose_row_tiles(uint32_t in_cb, uint32_t in_off, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    transpose_wh_init(in_cb, out_cb);
    for (uint32_t i = 0; i < count; i += 2u) {
        tile_regs_acquire();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) transpose_wh_tile(in_cb, in_off + i + j, j);
        tile_regs_commit();
        tile_regs_wait();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) pack_tile(j, out_cb, i + j);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}

inline void mm_1_k_n(uint32_t a_cb, uint32_t a_off, uint32_t b_cb, uint32_t out_cb, uint32_t Kt, uint32_t Nt) {
    cb_reserve_back(out_cb, Nt);
    mm_init(a_cb, b_cb, out_cb);
    tile_regs_acquire();
    for (uint32_t n = 0; n < Nt; ++n) {
        for (uint32_t k = 0; k < Kt; ++k) {
            matmul_tiles(a_cb, b_cb, a_off + k, k * Nt + n, n);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t n = 0; n < Nt; ++n) pack_tile(n, out_cb, n);
    tile_regs_release();
    cb_push_back(out_cb, Nt);
}

inline void mm_m_1_n(uint32_t a_cb, uint32_t b_cb, uint32_t out_cb, uint32_t Mt, uint32_t Nt) {
    cb_reserve_back(out_cb, Mt * Nt);
    mm_init(a_cb, b_cb, out_cb);
    for (uint32_t m = 0; m < Mt; ++m) {
        tile_regs_acquire();
        for (uint32_t n = 0; n < Nt; ++n) {
            matmul_tiles(a_cb, b_cb, m, n, n);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < Nt; ++n) pack_tile(n, out_cb, m * Nt + n);
        tile_regs_release();
    }
    cb_push_back(out_cb, Mt * Nt);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Nh = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr bool save_snaps = get_compile_time_arg_val(4) == 1;
    constexpr uint32_t S_tiles = Dk_tiles * Dv_tiles;

    init_sfpu(cb_S_in, cb_S_a);

    cb_wait_front(cb_S_in, S_tiles);
    copy_tiles_fp32(cb_S_in, cb_S_a, S_tiles);
    cb_pop_front(cb_S_in, S_tiles);

    cb_wait_front(cb_wnorm, Dv_tiles);

    for (uint32_t t = 0; t < T; ++t) {
        // 1. Decay: S = S * exp_g[t]
        cb_wait_front(cb_S_a, S_tiles);
        cb_wait_front(cb_g, 1);
        mul_sfpu_scalar_tile(cb_S_a, cb_g, 0, cb_S_b, S_tiles);
        cb_pop_front(cb_S_a, S_tiles);
        cb_pop_front(cb_g, 1);

        // 2. 3x Householder updates
        cb_wait_front(cb_k, Nh * Dk_tiles);
        cb_wait_front(cb_v, Nh * Dv_tiles);
        cb_wait_front(cb_beta, Nh);

        uint32_t cur_S = cb_S_b;
        uint32_t nxt_S = cb_S_a;

        for (uint32_t hh = 0; hh < Nh; ++hh) {
            cb_wait_front(cur_S, S_tiles);
            copy_tiles_fp32(cur_S, cb_S_mm, S_tiles);
            cb_wait_front(cb_S_mm, S_tiles);
            mm_1_k_n(cb_k, hh * Dk_tiles, cb_S_mm, cb_vpred, Dk_tiles, Dv_tiles);
            cb_pop_front(cb_S_mm, S_tiles);

            cb_wait_front(cb_vpred, Dv_tiles);
            sub_mul_sfpu_tiles(cb_v, hh * Dv_tiles, cb_vpred, cb_beta, hh, cb_delta, Dv_tiles);
            cb_pop_front(cb_vpred, Dv_tiles);

            transpose_row_tiles(cb_k, hh * Dk_tiles, cb_kt, Dk_tiles);
            cb_wait_front(cb_kt, Dk_tiles);
            cb_wait_front(cb_delta, Dv_tiles);
            mm_m_1_n(cb_kt, cb_delta, cb_upd, Dk_tiles, Dv_tiles);
            cb_pop_front(cb_kt, Dk_tiles);
            cb_pop_front(cb_delta, Dv_tiles);

            cb_wait_front(cb_upd, S_tiles);
            add_sfpu_tiles(cur_S, cb_upd, nxt_S, S_tiles);
            cb_pop_front(cur_S, S_tiles);
            cb_pop_front(cb_upd, S_tiles);

            uint32_t tmp = cur_S; cur_S = nxt_S; nxt_S = tmp;
        }
        cb_pop_front(cb_k, Nh * Dk_tiles);
        cb_pop_front(cb_v, Nh * Dv_tiles);
        cb_pop_front(cb_beta, Nh);

        // 3. Readout: o_raw = q[t] @ S -> cb_o_raw (FP32)
        cb_wait_front(cb_q, Dk_tiles);
        cb_wait_front(cur_S, S_tiles);
        copy_tiles_fp32(cur_S, cb_S_mm, S_tiles);
        cb_wait_front(cb_S_mm, S_tiles);
        mm_1_k_n(cb_q, 0, cb_S_mm, cb_o_raw, Dk_tiles, Dv_tiles);
        cb_pop_front(cb_q, Dk_tiles);
        cb_pop_front(cb_S_mm, S_tiles);

        // 4. Hardware-SFPU gated = o_raw * silu(gate) -> cb_gated, AND sum_d gated^2 -> cb_sq
        cb_wait_front(cb_o_raw, Dv_tiles);
        cb_wait_front(cb_gate, Dv_tiles);
        cb_reserve_back(cb_gated, Dv_tiles);
        for (uint32_t d = 0; d < Dv_tiles; ++d) {
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_gate);  copy_tile(cb_gate, d, 0);
            silu_tile_init();                      silu_tile(0);
            copy_tile_to_dst_init_short(cb_o_raw); copy_tile(cb_o_raw, d, 1);
            mul_binary_tile_init();                mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_gated, d);
            tile_regs_release();
        }
        cb_push_back(cb_gated, Dv_tiles);
        cb_pop_front(cb_o_raw, Dv_tiles);
        cb_pop_front(cb_gate, Dv_tiles);

        cb_wait_front(cb_gated, Dv_tiles);
        cb_reserve_back(cb_sq, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_gated);
        copy_tile(cb_gated, 0, 0);
        copy_tile(cb_gated, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        for (uint32_t d = 1; d < Dv_tiles; ++d) {
            copy_tile_to_dst_init_short(cb_gated);
            copy_tile(cb_gated, d, 1);
            copy_tile(cb_gated, d, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq, 0);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        // 5. Wait for BRISC's 1-sqrtf inv_rms -> scale * wnorm -> RNE BF16 -> cb_out!
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_out, Dv_tiles);
        pack_reconfig_data_format(cb_gated, cb_out);
        for (uint32_t d = 0; d < Dv_tiles; ++d) {
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_gated); copy_tile(cb_gated, d, 0);
            copy_tile_to_dst_init_short(cb_inv);   copy_tile(cb_inv, 0, 1);
            mul_binary_tile_init();                mul_binary_tile(0, 1, 0);
            copy_tile_to_dst_init_short(cb_wnorm); copy_tile(cb_wnorm, d, 1);
            mul_binary_tile_init();                mul_binary_tile(0, 1, 0);
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out, d);
            tile_regs_release();
        }
        pack_reconfig_data_format(cb_out, cb_gated);
        cb_push_back(cb_out, Dv_tiles);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_gated, Dv_tiles);

        // 6. Emit snapshot or final state
        if ((save_snaps && t + 1 < T) || (t + 1 == T)) {
            copy_tiles_fp32(cur_S, cb_S_out, S_tiles);
        }
        if (cur_S != cb_S_a) {
            copy_tiles_fp32(cur_S, cb_S_a, S_tiles);
            cb_pop_front(cur_S, S_tiles);
        }
    }

    cb_pop_front(cb_S_a, S_tiles);
    cb_pop_front(cb_wnorm, Dv_tiles);
}
