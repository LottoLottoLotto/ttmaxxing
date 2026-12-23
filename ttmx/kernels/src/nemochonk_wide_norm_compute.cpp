// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Fused wide-residual write + read-mix + RMSNorm (TTMX_FAST_NORMS), compute. The protocol is described in the writer.
// All sums are done by the SFPU in FP32, in the order in which nemochonk_wide_rmsnorm_* does them in soft floats. SFPU
// adds and multiplies round to nearest even, so the result is the same bit for bit.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "tt_compute_compat.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"
#endif

namespace {
constexpr uint32_t cb_s0 = 0;
constexpr uint32_t cb_s1 = 1;
constexpr uint32_t cb_s2 = 2;
constexpr uint32_t cb_delta = 3;
constexpr uint32_t cb_w0 = 4;
constexpr uint32_t cb_w1 = 5;
constexpr uint32_t cb_sc = 6;
constexpr uint32_t cb_inv = 7;

constexpr uint32_t cb_s0_out = 16;  // updated S0 (FP32)
constexpr uint32_t cb_s1_out = 17;  // updated S1 (FP32)
constexpr uint32_t cb_s2_out = 18;  // updated S2 (FP32)
constexpr uint32_t cb_x = 19;       // read-mixed x (FP32, kTilesPerCore tiles)
constexpr uint32_t cb_sq = 20;      // sum of x^2 over this core's columns, in column 14 (FP32, 1 tile -> BRISC)
constexpr uint32_t cb_partial = 21;  // on the first core: row c holds what core c has summed for each user
constexpr uint32_t cb_mean = 23;     // on the first core: row 0 holds mean + eps of each user
constexpr uint32_t cb_out0 = 24;    // BF16 output 0
constexpr uint32_t cb_out1 = 25;    // BF16 output 1

constexpr uint32_t kRows = get_compile_time_arg_val(4);
constexpr uint32_t kCores = get_compile_time_arg_val(5);
static_assert(kRows >= 1 && kRows <= 32 && kCores % 4 == 0 && kCores <= 32);

// The SFPU works on 4 rows of 16 columns in 2 steps. Rows that no user has are left out.
constexpr VectorMode kFaces = kRows <= 16 ? VectorMode::R : VectorMode::RC;
constexpr int kSteps = kRows > 12 ? 8 : 2 * ((kRows + 3) / 4);
inline void mul_rows(uint32_t a, uint32_t b, uint32_t out) {
    mul_binary_tile_init();
    mul_binary_tile<DST_ACCUM_MODE, kSteps>(a, b, out, kFaces);
}
inline void add_rows(uint32_t a, uint32_t b, uint32_t out) {
    add_binary_tile_init();
    add_binary_tile<DstRoundingMode::Default, DST_ACCUM_MODE, kSteps>(a, b, out, kFaces);
}

#ifdef TRISC_MATH
// DEST in units of 4 rows of the 8 even or odd columns of a face, as `sfpi::dst_reg` counts it.
constexpr uint32_t at(uint32_t row, uint32_t right_face) {
    return (row < 16 ? row / 2 : 16 + (row - 16) / 2) + 8 * right_face;
}

// Tile 0: sums each row, both faces of a column first, then the columns from left to right:
//     s = 0;  for c in 0..15:  s += x[c] + x[16 + c]
// The even and the odd columns are one vector each, and the sum moves right through the lanes: the one that starts in
// lane 0 is in lane 7 at the end and has met all columns in order. The result is in column 14.
inline void sum_columns() {
#pragma GCC unroll 8
    for (uint32_t row = 0; row < kRows; row += 4) {
        sfpi::vFloat even = sfpi::dst_reg[at(row, 0)], odd = sfpi::dst_reg[at(row, 0) + 1];
        const sfpi::vFloat right_even = sfpi::dst_reg[at(row, 1)], right_odd = sfpi::dst_reg[at(row, 1) + 1];
        even = even + right_even;
        odd = odd + right_odd;
        sfpi::vFloat sum = even + odd;
#pragma GCC unroll 8
        for (uint32_t i = 1; i < 8; ++i) {
            sum = sfpi::subvec_shflror1(sum);
            sum = sum + even;
            sum = sum + odd;
        }
        sfpi::dst_reg[at(row, 0)] = sum;
    }
}

// Tile 0: row c holds what core c has summed for the user of each column. Sums the cores in ascending order and writes
//     total * inv_dim + eps
// to row 0. Tile 1 is scratch. The product goes through DEST: the compiler would fuse it with the addition, which rounds
// once instead of twice.
inline void sum_cores(uint32_t inv_dim, uint32_t eps) {
    constexpr uint32_t kScratch = 32;
#pragma GCC unroll 2
    for (uint32_t right = 0; right < (kRows > 16 ? 2u : 1u); ++right) {
#pragma GCC unroll 8
        for (uint32_t core = 0; core < kCores; core += 4) {
            sfpi::vFloat a = sfpi::dst_reg[at(core, right)], b = sfpi::dst_reg[at(core, right) + 1];
            sfpi::vFloat c = 0.0f, d = 0.0f, e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
            sfpi::subvec_transp(a, b, c, d, e, f, g, h);  // now each vector is one core: even users, then odd users
            if (core != 0) {
                const sfpi::vFloat before = sfpi::dst_reg[kScratch];
                a = before + a;
            }
            a = a + b;
            a = a + c;
            a = a + d;
            sfpi::dst_reg[kScratch] = a;
        }
        sfpi::vFloat mean = sfpi::dst_reg[kScratch];
        mean = mean * ckernel::sfpu::Converter::as_float(inv_dim);
        sfpi::dst_reg[kScratch] = mean;
        sfpi::vFloat a = sfpi::dst_reg[kScratch];
        a = a + ckernel::sfpu::Converter::as_float(eps);
        sfpi::vFloat b = 0.0f, c = 0.0f, d = 0.0f, e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        sfpi::dst_reg[at(0, right)] = a;
        sfpi::dst_reg[at(0, right) + 1] = b;
    }
}
#endif

// On the first core: the partial sums of all cores -> mean + eps of each user, for the writer.
inline void reduce_cores(uint32_t inv_dim, uint32_t eps) {
    cb_wait_front(cb_partial, 1);
    cb_reserve_back(cb_mean, 1);
    tile_regs_acquire();
    ttmx_copy_init(cb_partial);
    copy_tile(cb_partial, 0, 0);
    add_binary_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(sum_cores, 0, VectorMode::None, inv_dim, eps)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_mean, 0);
    tile_regs_release();
    cb_pop_front(cb_partial, 1);
    cb_push_back(cb_mean, 1);
}

// Update one stream: out_cb[i] = in_cb[i] * sc[ret_idx] + delta[i] * sc[ws_idx]
inline void update_stream_fp32(
    uint32_t in_cb, uint32_t delta_cb, uint32_t ret_idx, uint32_t ws_idx, uint32_t out_cb, uint32_t n_tiles) {
    cb_reserve_back(out_cb, n_tiles);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        tile_regs_acquire();
        ttmx_copy_init(in_cb);    copy_tile(in_cb, i, 0);
        ttmx_copy_init(cb_sc);    copy_tile(cb_sc, ret_idx, 1);
        mul_rows(0, 1, 0);
        ttmx_copy_init(delta_cb); copy_tile(delta_cb, i, 1);
        ttmx_copy_init(cb_sc);    copy_tile(cb_sc, ws_idx, 2);
        mul_rows(1, 2, 1);
        add_rows(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_push_back(out_cb, n_tiles);
}

// Mix 3 streams into cb_x (n_tiles), and sum its squares into column 14 of cb_sq (1 tile)
inline void read_mix_and_sq(
    uint32_t s0_cb, uint32_t s1_cb, uint32_t s2_cb, uint32_t r_base_idx, uint32_t n_tiles) {
    cb_reserve_back(cb_x, n_tiles);
    cb_reserve_back(cb_sq, 1);

    for (uint32_t i = 0; i < n_tiles; ++i) {
        tile_regs_acquire();
        ttmx_copy_init(s0_cb); copy_tile(s0_cb, i, 0);
        ttmx_copy_init(cb_sc); copy_tile(cb_sc, r_base_idx + 0, 1);
        mul_rows(0, 1, 0);
        ttmx_copy_init(s1_cb); copy_tile(s1_cb, i, 1);
        ttmx_copy_init(cb_sc); copy_tile(cb_sc, r_base_idx + 1, 2);
        mul_rows(1, 2, 1);
        add_rows(0, 1, 0);
        ttmx_copy_init(s2_cb); copy_tile(s2_cb, i, 1);
        ttmx_copy_init(cb_sc); copy_tile(cb_sc, r_base_idx + 2, 2);
        mul_rows(1, 2, 1);
        add_rows(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x, i);
        tile_regs_release();
    }
    cb_push_back(cb_x, n_tiles);

    // sum_{i=0..n_tiles-1} x[i]^2, then the sum of its columns
    cb_wait_front(cb_x, n_tiles);
    tile_regs_acquire();
    ttmx_copy_init(cb_x);
    copy_tile(cb_x, 0, 0);
    copy_tile(cb_x, 0, 1);
    mul_rows(0, 1, 0);
    for (uint32_t i = 1; i < n_tiles; ++i) {
        ttmx_copy_init(cb_x);
        copy_tile(cb_x, i, 1);
        copy_tile(cb_x, i, 2);
        mul_rows(1, 2, 1);
        add_rows(0, 1, 0);
    }
    add_binary_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(sum_columns, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sq, 0);
    tile_regs_release();
    cb_push_back(cb_sq, 1);
}

// Scale cb_x by cb_inv (1 tile) and norm_w (w_cb) -> pack BF16 into out_cb
template <bool kOutFp32>
inline void apply_inv_and_w(uint32_t w_cb, uint32_t out_cb, uint32_t n_tiles) {
    cb_wait_front(cb_inv, 1);
    cb_wait_front(w_cb, n_tiles);
    cb_reserve_back(out_cb, n_tiles);
    if constexpr (!kOutFp32) {
        pack_reconfig_data_format(cb_x, out_cb);
    }
    for (uint32_t i = 0; i < n_tiles; ++i) {
        tile_regs_acquire();
        ttmx_copy_init(cb_x);   copy_tile(cb_x, i, 0);
        ttmx_copy_init(cb_inv); copy_tile(cb_inv, 0, 1);
        mul_rows(0, 1, 0);
        ttmx_copy_init(w_cb);   copy_tile(w_cb, i, 1);
        mul_rows(0, 1, 0);
        if constexpr (!kOutFp32) {
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    if constexpr (!kOutFp32) {
        pack_reconfig_data_format(out_cb, cb_x);
    }
    cb_push_back(out_cb, n_tiles);
    cb_pop_front(cb_inv, 1);
    cb_pop_front(w_cb, n_tiles);
    cb_pop_front(cb_x, n_tiles);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kTilesPerCore = get_compile_time_arg_val(0);
    constexpr uint32_t kDoWrite = get_compile_time_arg_val(1);
    constexpr uint32_t kNumOuts = get_compile_time_arg_val(2);
    constexpr bool kOutFp32 = get_compile_time_arg_val(3) == 1;
    constexpr uint32_t kNumScalars = (kDoWrite ? 6u : 0u) + (kNumOuts == 2u ? 6u : 3u);

    const bool first_core = get_arg_val<uint32_t>(0) == 0;
    const uint32_t inv_dim = get_arg_val<uint32_t>(1);
    const uint32_t eps = get_arg_val<uint32_t>(2);

    ttmx_compute_hw_startup(cb_s0, cb_x);

    cb_wait_front(cb_sc, kNumScalars);
    cb_wait_front(cb_s0, kTilesPerCore);
    cb_wait_front(cb_s1, kTilesPerCore);
    cb_wait_front(cb_s2, kTilesPerCore);

    uint32_t cur_s0 = cb_s0, cur_s1 = cb_s1, cur_s2 = cb_s2;
    uint32_t r0_base = 0;

    if constexpr (kDoWrite == 1u) {
        cb_wait_front(cb_delta, kTilesPerCore);
        update_stream_fp32(cb_s0, cb_delta, 0, 3, cb_s0_out, kTilesPerCore);
        update_stream_fp32(cb_s1, cb_delta, 1, 4, cb_s1_out, kTilesPerCore);
        update_stream_fp32(cb_s2, cb_delta, 2, 5, cb_s2_out, kTilesPerCore);
        cb_pop_front(cb_delta, kTilesPerCore);
        cb_pop_front(cb_s0, kTilesPerCore);
        cb_pop_front(cb_s1, kTilesPerCore);
        cb_pop_front(cb_s2, kTilesPerCore);
        // Wait on updated streams (BRISC writes them out AND we read them for mix!)
        cb_wait_front(cb_s0_out, kTilesPerCore);
        cb_wait_front(cb_s1_out, kTilesPerCore);
        cb_wait_front(cb_s2_out, kTilesPerCore);
        cur_s0 = cb_s0_out; cur_s1 = cb_s1_out; cur_s2 = cb_s2_out;
        r0_base = 6;
    }

    // Output 0: read-mix + sq_sum -> wait inv_rms -> scale*w0 -> out0
    read_mix_and_sq(cur_s0, cur_s1, cur_s2, r0_base, kTilesPerCore);
    if (first_core) {
        reduce_cores(inv_dim, eps);
    }
    apply_inv_and_w<kOutFp32>(cb_w0, cb_out0, kTilesPerCore);

    // Optional Output 1 (shortcut_in): read-mix + sq_sum -> wait inv_rms -> scale*w1 -> out1
    if constexpr (kNumOuts == 2u) {
        read_mix_and_sq(cur_s0, cur_s1, cur_s2, r0_base + 3, kTilesPerCore);
        if (first_core) {
            reduce_cores(inv_dim, eps);
        }
        apply_inv_and_w<kOutFp32>(cb_w1, cb_out1, kTilesPerCore);
    }

    if constexpr (kDoWrite == 0u) {
        cb_pop_front(cb_s0, kTilesPerCore);
        cb_pop_front(cb_s1, kTilesPerCore);
        cb_pop_front(cb_s2, kTilesPerCore);
    }
    cb_pop_front(cb_sc, kNumScalars);
}
