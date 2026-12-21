// SPDX-License-Identifier: Apache-2.0
// S6-GDP Super-Kernel Compute (TRISC):
// Stage A: Causal Conv1d (k=4) + SiLU + Hardware-SFPU L2-Norm -> cb_y (in-core handoff to BRISC)
// Stage B: Decay + 3x Householder + Readout + SiLU(gate)*o + Exact RMSNorm -> RNE BF16 cb_out
// Batched 4-tile copy_tiles_fp32, 2-row mm_m_1_n, 2-tile sub_mul_sfpu_tiles, compact noinline helpers.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#define TTMX_NEED_MATMUL 1
#define TTMX_NEED_TRANSPOSE 1
#include "tt_compute_compat.h"

namespace {
constexpr uint32_t cb_S_in = 0;
constexpr uint32_t cb_conv_w = 1;
constexpr uint32_t cb_conv_st_in = 2;
constexpr uint32_t cb_x = 3;
constexpr uint32_t cb_g = 4;
constexpr uint32_t cb_beta = 5;
constexpr uint32_t cb_gate = 7;
constexpr uint32_t cb_wnorm = 8;
constexpr uint32_t cb_q = 9;
constexpr uint32_t cb_k = 10;
constexpr uint32_t cb_v = 11;

constexpr uint32_t cb_b0 = 12;
constexpr uint32_t cb_b1 = 13;
constexpr uint32_t cb_b2 = 14;
constexpr uint32_t cb_conv_tmp = 15;
constexpr uint32_t cb_S_a = 16;
constexpr uint32_t cb_S_b = 17;
constexpr uint32_t cb_vpred = 18;
constexpr uint32_t cb_delta = 19;
constexpr uint32_t cb_kt = 20;
constexpr uint32_t cb_upd = 21;
constexpr uint32_t cb_o_raw = 22;   // also reused as cb_y_raw in Stage A!
constexpr uint32_t cb_S_mm = 23;

constexpr uint32_t cb_out = 24;          // BF16 output -> writer
constexpr uint32_t cb_S_out = 25;        // FP32 S snap/final -> writer
constexpr uint32_t cb_y = 27;            // FP32 L2-normed [q, k, v] -> writer
constexpr uint32_t cb_conv_st_out = 28;  // FP32 conv snap/final -> writer
constexpr uint32_t cb_gated = 29;        // FP32 o * silu(gate)
constexpr uint32_t cb_sq = 30;           // FP32 y^2 (Stage A) / gated^2 (Stage B) -> writer
constexpr uint32_t cb_inv = 31;          // FP32 inv_norm (Stage A) / inv_rms (Stage B) <- writer

__attribute__((noinline)) void do_acq() { tile_regs_acquire(); }
__attribute__((noinline)) void do_cw() { tile_regs_commit(); tile_regs_wait(); }
__attribute__((noinline)) void do_rel() { tile_regs_release(); }

__attribute__((noinline)) void do_copy_init(uint32_t cb) { ttmx_copy_init(cb); }
__attribute__((noinline)) void do_mul_init() { mul_binary_tile_init(); }
__attribute__((noinline)) void do_add_init() { add_binary_tile_init(); }

__attribute__((noinline)) void do_copy(uint32_t cb, uint32_t idx, uint32_t dst) {
    do_copy_init(cb);
    copy_tile(cb, idx, dst);
}

__attribute__((noinline)) void do_mul(uint32_t a, uint32_t b, uint32_t dst) {
    do_mul_init();
    mul_binary_tile(a, b, dst);
}

__attribute__((noinline)) void do_add(uint32_t a, uint32_t b, uint32_t dst) {
    do_add_init();
    add_binary_tile(a, b, dst);
}

__attribute__((noinline)) void do_sub(uint32_t a, uint32_t b, uint32_t dst) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, dst);
}

__attribute__((noinline)) void do_silu(uint32_t dst) {
    silu_tile_init();
    silu_tile(dst);
}

__attribute__((noinline)) void do_pack(uint32_t reg, uint32_t cb, uint32_t idx) {
    pack_tile(reg, cb, idx);
}

__attribute__((noinline)) void copy_one(uint32_t src_cb, uint32_t src_idx, uint32_t dst_cb, uint32_t dst_idx) {
    do_acq();
    do_copy(src_cb, src_idx, 0);
    do_cw();
    do_pack(0, dst_cb, dst_idx);
    do_rel();
}

__attribute__((noinline)) void copy_tiles_fp32(uint32_t in_cb, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    ttmx_copy_init(in_cb);
    for (uint32_t i = 0; i < count; i += 4u) {
        const uint32_t n = (count - i < 4u) ? (count - i) : 4u;
        do_acq();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < n; ++j) copy_tile(in_cb, i + j, j);
        do_cw();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < n; ++j) do_pack(j, out_cb, i + j);
        do_rel();
    }
    cb_push_back(out_cb, count);
}

__attribute__((noinline)) void mul_sfpu_scalar_tile_dual(
    uint32_t s_cb, uint32_t scalar_cb, uint32_t scalar_idx, uint32_t out_cb, uint32_t mm_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    cb_reserve_back(mm_cb, count);
    for (uint32_t i = 0; i < count; i += 2u) {
        do_acq();
        do_copy_init(s_cb);
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) copy_tile(s_cb, i + j, j);
        do_copy(scalar_cb, scalar_idx, 2);
        do_mul_init();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) mul_binary_tile(j, 2, j);
        do_cw();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) {
            do_pack(j, out_cb, i + j);
            do_pack(j, mm_cb, i + j);
        }
        do_rel();
    }
    cb_push_back(out_cb, count);
    cb_push_back(mm_cb, count);
}

__attribute__((noinline)) void add_sfpu_tiles_dual(
    uint32_t a_cb, uint32_t b_cb, uint32_t out_cb, uint32_t mm_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    cb_reserve_back(mm_cb, count);
    for (uint32_t i = 0; i < count; i += 2u) {
        do_acq();
        do_copy_init(a_cb);
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) copy_tile(a_cb, i + j, j);
        do_copy_init(b_cb);
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) copy_tile(b_cb, i + j, 2u + j);
        do_add_init();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) add_binary_tile(j, 2u + j, j);
        do_cw();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) {
            do_pack(j, out_cb, i + j);
            do_pack(j, mm_cb, i + j);
        }
        do_rel();
    }
    cb_push_back(out_cb, count);
    cb_push_back(mm_cb, count);
}

__attribute__((noinline)) void sub_mul_sfpu_tiles(
    uint32_t v_cb, uint32_t v_off, uint32_t vpred_cb, uint32_t beta_cb, uint32_t beta_idx, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    for (uint32_t i = 0; i < count; ++i) {
        do_acq();
        do_copy(v_cb, v_off + i, 0);
        do_copy(vpred_cb, i, 1);
        do_copy(beta_cb, beta_idx, 2);
        do_sub(0, 1, 0);
        do_mul(0, 2, 0);
        do_cw();
        do_pack(0, out_cb, i);
        do_rel();
    }
    cb_push_back(out_cb, count);
}

__attribute__((noinline)) void transpose_row_tiles(uint32_t in_cb, uint32_t in_off, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    ttmx_transpose_init(in_cb, out_cb);
    for (uint32_t i = 0; i < count; i += 2u) {
        do_acq();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) ttmx_transpose_tile(in_cb, in_off + i + j, j);
        do_cw();
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2u; ++j) do_pack(j, out_cb, i + j);
        do_rel();
    }
    cb_push_back(out_cb, count);
}

__attribute__((noinline)) void mm_1_k_n(uint32_t a_cb, uint32_t a_off, uint32_t b_cb, uint32_t out_cb, uint32_t Kt, uint32_t Nt) {
    cb_reserve_back(out_cb, Nt);
    ttmx_matmul_init(a_cb, b_cb, out_cb);
    do_acq();
#pragma GCC unroll 1
    for (uint32_t n = 0; n < Nt; ++n) {
#pragma GCC unroll 1
        for (uint32_t k = 0; k < Kt; ++k) {
            matmul_tiles(a_cb, b_cb, a_off + k, k * Nt + n, n);
        }
    }
    do_cw();
#pragma GCC unroll 1
    for (uint32_t n = 0; n < Nt; ++n) do_pack(n, out_cb, n);
    do_rel();
    cb_push_back(out_cb, Nt);
}

__attribute__((noinline)) void mm_m_1_n(uint32_t a_cb, uint32_t b_cb, uint32_t out_cb, uint32_t Mt, uint32_t Nt) {
    cb_reserve_back(out_cb, Mt * Nt);
    ttmx_matmul_init(a_cb, b_cb, out_cb);
    // Batch 4 rows per acquire when Nt == 1, 2 rows when Nt == 2 (4 DEST slots!)
    const uint32_t step = (Nt == 1u) ? 4u : ((Nt <= 2u) ? 2u : 1u);
    for (uint32_t m = 0; m < Mt; m += step) {
        const uint32_t rows = (Mt - m < step) ? (Mt - m) : step;
        do_acq();
#pragma GCC unroll 1
        for (uint32_t r = 0; r < rows; ++r) {
#pragma GCC unroll 1
            for (uint32_t n = 0; n < Nt; ++n) {
                matmul_tiles(a_cb, b_cb, m + r, n, r * Nt + n);
            }
        }
        do_cw();
#pragma GCC unroll 1
        for (uint32_t r = 0; r < rows; ++r) {
#pragma GCC unroll 1
            for (uint32_t n = 0; n < Nt; ++n) {
                do_pack(r * Nt + n, out_cb, (m + r) * Nt + n);
            }
        }
        do_rel();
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

    ttmx_compute_hw_startup(cb_S_in, cb_S_a);

    // Load initial S -> cb_S_a, conv_st -> cb_b0/b1/b2, wait for conv_w & wnorm
    cb_wait_front(cb_S_in, S_tiles);
    copy_tiles_fp32(cb_S_in, cb_S_a, S_tiles);
    cb_pop_front(cb_S_in, S_tiles);

    cb_wait_front(cb_conv_w, 4);
    cb_wait_front(cb_conv_st_in, 3);
    cb_reserve_back(cb_b0, 1); copy_one(cb_conv_st_in, 0, cb_b0, 0); cb_push_back(cb_b0, 1);
    cb_reserve_back(cb_b1, 1); copy_one(cb_conv_st_in, 1, cb_b1, 0); cb_push_back(cb_b1, 1);
    cb_reserve_back(cb_b2, 1); copy_one(cb_conv_st_in, 2, cb_b2, 0); cb_push_back(cb_b2, 1);
    cb_pop_front(cb_conv_st_in, 3);

    cb_wait_front(cb_wnorm, Dv_tiles);

    uint32_t b0 = cb_b0, b1 = cb_b1, b2 = cb_b2;

    for (uint32_t t = 0; t < T; ++t) {
        // ============================================================
        // STAGE A: Conv1d (k=4) + SiLU + Hardware-SFPU L2-Norm
        // ============================================================
        cb_wait_front(cb_x, 1);
        cb_wait_front(b0, 1);
        cb_wait_front(b1, 1);
        cb_wait_front(b2, 1);

        // s01 = b0 * w0 + b1 * w1 -> cb_conv_tmp
        cb_reserve_back(cb_conv_tmp, 1);
        do_acq();
        do_copy(b0, 0, 0);
        do_copy(cb_conv_w, 0, 1);
        do_mul(0, 1, 0);
        do_copy(b1, 0, 1);
        do_copy(cb_conv_w, 1, 2);
        do_mul(1, 2, 1);
        do_add(0, 1, 0);
        do_cw();
        do_pack(0, cb_conv_tmp, 0);
        do_rel();
        cb_push_back(cb_conv_tmp, 1);

        // s23 = b2 * w2 + x * w3; y_raw = silu(s01 + s23) -> cb_o_raw (reused as y_raw!)
        cb_wait_front(cb_conv_tmp, 1);
        cb_reserve_back(cb_o_raw, 1);
        cb_reserve_back(cb_sq, 1);
        do_acq();
        do_copy(b2, 0, 0);
        do_copy(cb_conv_w, 2, 1);
        do_mul(0, 1, 0);
        do_copy(cb_x, 0, 1);
        do_copy(cb_conv_w, 3, 2);
        do_mul(1, 2, 1);
        do_add(0, 1, 0);
        do_copy(cb_conv_tmp, 0, 1);
        do_add(1, 0, 0);
        do_silu(0);
        do_cw();
        do_pack(0, cb_o_raw, 0);
        do_rel();
        cb_push_back(cb_o_raw, 1);
        cb_pop_front(cb_conv_tmp, 1);

        // y_raw^2 -> cb_sq (BRISC computes 4 scalar inv_norms)
        cb_wait_front(cb_o_raw, 1);
        do_acq();
        do_copy(cb_o_raw, 0, 0);
        do_copy(cb_o_raw, 0, 1);
        do_mul(0, 1, 0);
        do_cw();
        do_pack(0, cb_sq, 0);
        do_rel();
        cb_push_back(cb_sq, 1);

        // Shift rolling conv buffer while BRISC computes inv_norms!
        cb_pop_front(b0, 1);
        cb_reserve_back(b0, 1);
        copy_one(cb_x, 0, b0, 0);
        cb_push_back(b0, 1);
        cb_pop_front(cb_x, 1);
        const uint32_t new_b0 = b1, new_b1 = b2, new_b2 = b0;
        b0 = new_b0; b1 = new_b1; b2 = new_b2;

        if ((save_snaps && t + 1 < T) || (t + 1 == T)) {
            cb_wait_front(b2, 1);
            cb_reserve_back(cb_conv_st_out, 3);
            copy_one(b0, 0, cb_conv_st_out, 0);
            copy_one(b1, 0, cb_conv_st_out, 1);
            copy_one(b2, 0, cb_conv_st_out, 2);
            cb_push_back(cb_conv_st_out, 3);
        }

        // Wait for BRISC's inv_norms -> cb_y = y_raw * inv_norm -> BRISC unpacks into cb_q/k/v!
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_y, 1);
        do_acq();
        do_copy(cb_o_raw, 0, 0);
        do_copy(cb_inv, 0, 1);
        do_mul(0, 1, 0);
        do_cw();
        do_pack(0, cb_y, 0);
        do_rel();
        cb_push_back(cb_y, 1);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_o_raw, 1);

        // ============================================================
        // STAGE B: GDP Recurrence + Gated RMSNorm -> RNE BF16
        // ============================================================
        // 1. Decay: S = S * exp_g[t] -> packs BOTH cb_S_b AND cb_S_mm (zero copy_tiles_fp32!)
        cb_wait_front(cb_S_a, S_tiles);
        cb_wait_front(cb_g, 1);
        mul_sfpu_scalar_tile_dual(cb_S_a, cb_g, 0, cb_S_b, cb_S_mm, S_tiles);
        cb_pop_front(cb_S_a, S_tiles);
        cb_pop_front(cb_g, 1);

        // 2. 3x Householder updates (cb_S_mm already populated!)
        cb_wait_front(cb_k, Nh * Dk_tiles);
        cb_wait_front(cb_v, Nh * Dv_tiles);
        cb_wait_front(cb_beta, Nh);

        uint32_t cur_S = cb_S_b;
        uint32_t nxt_S = cb_S_a;

        for (uint32_t hh = 0; hh < Nh; ++hh) {
            cb_wait_front(cur_S, S_tiles);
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
            add_sfpu_tiles_dual(cur_S, cb_upd, nxt_S, cb_S_mm, S_tiles);
            cb_pop_front(cur_S, S_tiles);
            cb_pop_front(cb_upd, S_tiles);

            uint32_t tmp = cur_S; cur_S = nxt_S; nxt_S = tmp;
        }
        cb_pop_front(cb_k, Nh * Dk_tiles);
        cb_pop_front(cb_v, Nh * Dv_tiles);
        cb_pop_front(cb_beta, Nh);

        // 3. Readout: o_raw = q[t] @ S -> cb_o_raw (cb_S_mm already populated!)
        cb_wait_front(cb_q, Dk_tiles);
        cb_wait_front(cur_S, S_tiles);
        cb_wait_front(cb_S_mm, S_tiles);
        mm_1_k_n(cb_q, 0, cb_S_mm, cb_o_raw, Dk_tiles, Dv_tiles);
        cb_pop_front(cb_q, Dk_tiles);
        cb_pop_front(cb_S_mm, S_tiles);

        // 4. Hardware-SFPU gated = o_raw * silu(gate) -> cb_gated, AND sum_d gated^2 -> cb_sq
        cb_wait_front(cb_o_raw, Dv_tiles);
        cb_wait_front(cb_gate, Dv_tiles);
        cb_reserve_back(cb_gated, Dv_tiles);
#pragma GCC unroll 1
        for (uint32_t d = 0; d < Dv_tiles; ++d) {
            do_acq();
            do_copy(cb_gate, d, 0);
            do_silu(0);
            do_copy(cb_o_raw, d, 1);
            do_mul(0, 1, 0);
            do_cw();
            do_pack(0, cb_gated, d);
            do_rel();
        }
        cb_push_back(cb_gated, Dv_tiles);
        cb_pop_front(cb_o_raw, Dv_tiles);
        cb_pop_front(cb_gate, Dv_tiles);

        cb_wait_front(cb_gated, Dv_tiles);
        cb_reserve_back(cb_sq, 1);
        do_acq();
        do_copy(cb_gated, 0, 0);
        do_copy(cb_gated, 0, 1);
        do_mul(0, 1, 0);
#pragma GCC unroll 1
        for (uint32_t d = 1; d < Dv_tiles; ++d) {
            do_copy(cb_gated, d, 1);
            do_copy(cb_gated, d, 2);
            do_mul(1, 2, 1);
            do_add(0, 1, 0);
        }
        do_cw();
        do_pack(0, cb_sq, 0);
        do_rel();
        cb_push_back(cb_sq, 1);

        // 5. Wait for BRISC's inv_rms -> scale * wnorm -> RNE BF16 -> cb_out!
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_out, Dv_tiles);
        pack_reconfig_data_format(cb_gated, cb_out);
#pragma GCC unroll 1
        for (uint32_t d = 0; d < Dv_tiles; ++d) {
            do_acq();
            do_copy(cb_gated, d, 0);
            do_copy(cb_inv, 0, 1);
            do_mul(0, 1, 0);
            do_copy(cb_wnorm, d, 1);
            do_mul(0, 1, 0);
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
            do_cw();
            do_pack(0, cb_out, d);
            do_rel();
        }
        pack_reconfig_data_format(cb_out, cb_gated);
        cb_push_back(cb_out, Dv_tiles);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_gated, Dv_tiles);

        // 6. Emit S snapshot or final state
        if ((save_snaps && t + 1 < T) || (t + 1 == T)) {
            copy_tiles_fp32(cur_S, cb_S_out, S_tiles);
        }
        if (cur_S != cb_S_a) {
            copy_tiles_fp32(cur_S, cb_S_a, S_tiles);
            cb_pop_front(cur_S, S_tiles);
        }
    }

    cb_pop_front(b0, 1);
    cb_pop_front(b1, 1);
    cb_pop_front(b2, 1);
    cb_pop_front(cb_conv_w, 4);
    cb_pop_front(cb_S_a, S_tiles);
    cb_pop_front(cb_wnorm, Dv_tiles);
}
