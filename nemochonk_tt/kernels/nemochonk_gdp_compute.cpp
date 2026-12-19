// SPDX-License-Identifier: Apache-2.0
// K2/K3 NemoChonk FP32 GDP Recurrence Compute (TRISC):
// True 32-bit IEEE FP32 state S resident in L1 across all T steps (T=1 decode, T=2/4 verify, T=C prefill).
// Exact math from nemochonk_ref.py:258-274 (num_householder=3):
//   1. S = S * exp_g[t]                              (FP32 SFPU mul_binary_tile)
//   2. For hh in 0..2:
//        v_pred = k[t, hh] @ S                       (HiFi4 + FP32 DEST matmul_tiles)
//        delta  = beta[t, hh] * (v[t, hh] - v_pred)  (FP32 SFPU sub + mul)
//        upd    = k[t, hh]^T @ delta                 (transpose_wh + HiFi4 FP32 matmul_tiles)
//        S      = S + upd                            (FP32 SFPU add_binary_tile)
//   3. o[t] = q[t] @ S                               (HiFi4 + FP32 DEST matmul_tiles)
// Zero FPU BF16 add rounding; identical arithmetic order for T=1, T=2/4, and T=C.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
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

constexpr uint32_t cb_S_a = 16;
constexpr uint32_t cb_S_b = 17;
constexpr uint32_t cb_vpred = 18;
constexpr uint32_t cb_delta = 19;
constexpr uint32_t cb_kt = 20;
constexpr uint32_t cb_upd = 21;
constexpr uint32_t cb_S_mm = 23;

constexpr uint32_t cb_out = 24;
constexpr uint32_t cb_S_out = 25;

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
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(s_cb);
        copy_tile(s_cb, i, 0);
        copy_tile_to_dst_init_short(scalar_cb);
        copy_tile(scalar_cb, scalar_idx, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}

inline void add_sfpu_tiles(uint32_t a_cb, uint32_t b_cb, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(a_cb);
        copy_tile(a_cb, i, 0);
        copy_tile_to_dst_init_short(b_cb);
        copy_tile(b_cb, i, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}

inline void sub_mul_sfpu_tiles(
    uint32_t v_cb, uint32_t v_off, uint32_t vpred_cb, uint32_t beta_cb, uint32_t beta_idx, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(v_cb);
        copy_tile(v_cb, v_off + i, 0);
        copy_tile_to_dst_init_short(vpred_cb);
        copy_tile(vpred_cb, i, 1);
        copy_tile_to_dst_init_short(beta_cb);
        copy_tile(beta_cb, beta_idx, 2);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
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
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        transpose_wh_tile(in_cb, in_off + i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}

// [1, Kt] (starting at a_off) @ [Kt, Nt] -> [1, Nt]
inline void mm_1_k_n(uint32_t a_cb, uint32_t a_off, uint32_t b_cb, uint32_t out_cb, uint32_t Kt, uint32_t Nt) {
    cb_reserve_back(out_cb, Nt);
    mm_init(a_cb, b_cb, out_cb);
    for (uint32_t n = 0; n < Nt; ++n) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < Kt; ++k) {
            matmul_tiles(a_cb, b_cb, a_off + k, k * Nt + n, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, n);
        tile_regs_release();
    }
    cb_push_back(out_cb, Nt);
}

// [Mt, 1] @ [1, Nt] -> [Mt, Nt]
inline void mm_m_1_n(uint32_t a_cb, uint32_t b_cb, uint32_t out_cb, uint32_t Mt, uint32_t Nt) {
    cb_reserve_back(out_cb, Mt * Nt);
    mm_init(a_cb, b_cb, out_cb);
    for (uint32_t m = 0; m < Mt; ++m) {
        for (uint32_t n = 0; n < Nt; ++n) {
            tile_regs_acquire();
            matmul_tiles(a_cb, b_cb, m, n, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, out_cb, m * Nt + n);
            tile_regs_release();
        }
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

    // All CBs are Float32; initialize unpack/math/pack once.
    init_sfpu(cb_S_in, cb_S_a);

    // Load initial state S into cb_S_a
    cb_wait_front(cb_S_in, S_tiles);
    copy_tiles_fp32(cb_S_in, cb_S_a, S_tiles);
    cb_pop_front(cb_S_in, S_tiles);

    for (uint32_t t = 0; t < T; ++t) {
        // 1. Decay: S = S * exp_g[t] (cb_S_a -> cb_S_b), exact 32-bit FP32 SFPU
        cb_wait_front(cb_g, 1);
        cb_wait_front(cb_S_a, S_tiles);
        mul_sfpu_scalar_tile(cb_S_a, cb_g, 0, cb_S_b, S_tiles);
        cb_pop_front(cb_S_a, S_tiles);
        cb_pop_front(cb_g, 1);

        // 2. Nh=3 Householder updates (ping-pong: cb_S_b -> cb_S_a -> cb_S_b -> cb_S_a)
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

            const uint32_t tmp = cur_S;
            cur_S = nxt_S;
            nxt_S = tmp;
        }
        cb_pop_front(cb_k, Nh * Dk_tiles);
        cb_pop_front(cb_v, Nh * Dv_tiles);
        cb_pop_front(cb_beta, Nh);

        // Note: for Nh=3, cur_S is cb_S_a again!
        cb_wait_front(cur_S, S_tiles);

        // 3. Readout: o[t] = q[t] @ S -> cb_out
        cb_wait_front(cb_q, Dk_tiles);
        copy_tiles_fp32(cur_S, cb_S_mm, S_tiles);
        cb_wait_front(cb_S_mm, S_tiles);
        mm_1_k_n(cb_q, 0, cb_S_mm, cb_out, Dk_tiles, Dv_tiles);
        cb_pop_front(cb_S_mm, S_tiles);
        cb_pop_front(cb_q, Dk_tiles);

        // 4. Emit state snapshot (if save_snaps and t < T-1) or final state (t == T-1)
        if ((save_snaps && t + 1 < T) || (t + 1 == T)) {
            copy_tiles_fp32(cur_S, cb_S_out, S_tiles);
        }
    }

    // Drain final L1 state
    cb_pop_front(cb_S_a, S_tiles);
}
