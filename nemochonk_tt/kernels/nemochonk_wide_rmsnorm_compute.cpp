// SPDX-License-Identifier: Apache-2.0
// D2: Fused Wide-Residual Write + Read-Mix + Exact FP32 RMSNorm -> BF16 (Compute / TRISC).
// 100% 32-bit IEEE FP32 SFPU (UnpackToDestFp32 on all FP32 CBs), packing BF16 only at the final output!
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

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
constexpr uint32_t cb_sq = 20;      // sum_t x[t]^2 (FP32, 1 tile -> BRISC)
constexpr uint32_t cb_out0 = 24;    // BF16 output 0
constexpr uint32_t cb_out1 = 25;    // BF16 output 1

// Update one stream: out_cb[i] = in_cb[i] * sc[ret_idx] + delta[i] * sc[ws_idx]
inline void update_stream_fp32(
    uint32_t in_cb, uint32_t delta_cb, uint32_t ret_idx, uint32_t ws_idx, uint32_t out_cb, uint32_t n_tiles) {
    cb_reserve_back(out_cb, n_tiles);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(in_cb);    copy_tile(in_cb, i, 0);
        copy_tile_to_dst_init_short(cb_sc);    copy_tile(cb_sc, ret_idx, 1);
        mul_binary_tile_init();                mul_binary_tile(0, 1, 0);
        copy_tile_to_dst_init_short(delta_cb); copy_tile(delta_cb, i, 1);
        copy_tile_to_dst_init_short(cb_sc);    copy_tile(cb_sc, ws_idx, 2);
        mul_binary_tile_init();                mul_binary_tile(1, 2, 1);
        add_binary_tile_init();                add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_push_back(out_cb, n_tiles);
}

// Mix 3 streams into cb_x (n_tiles) AND accumulate sum_t(x[t]^2) into cb_sq (1 tile)
inline void read_mix_and_sq(
    uint32_t s0_cb, uint32_t s1_cb, uint32_t s2_cb, uint32_t r_base_idx, uint32_t n_tiles) {
    cb_reserve_back(cb_x, n_tiles);
    cb_reserve_back(cb_sq, 1);

    // Reg 3 holds running sum_t(x[t]^2) across tiles? No, tile_regs_acquire resets DEST per tile,
    // so accumulate x[i]^2 into cb_sq via ping-pong or pack x[i] then sum x[i]^2 in a single acquire!
    for (uint32_t i = 0; i < n_tiles; ++i) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(s0_cb); copy_tile(s0_cb, i, 0);
        copy_tile_to_dst_init_short(cb_sc); copy_tile(cb_sc, r_base_idx + 0, 1);
        mul_binary_tile_init();             mul_binary_tile(0, 1, 0);
        copy_tile_to_dst_init_short(s1_cb); copy_tile(s1_cb, i, 1);
        copy_tile_to_dst_init_short(cb_sc); copy_tile(cb_sc, r_base_idx + 1, 2);
        mul_binary_tile_init();             mul_binary_tile(1, 2, 1);
        add_binary_tile_init();             add_binary_tile(0, 1, 0);
        copy_tile_to_dst_init_short(s2_cb); copy_tile(s2_cb, i, 1);
        copy_tile_to_dst_init_short(cb_sc); copy_tile(cb_sc, r_base_idx + 2, 2);
        mul_binary_tile_init();             mul_binary_tile(1, 2, 1);
        add_binary_tile_init();             add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x, i);
        tile_regs_release();
    }
    cb_push_back(cb_x, n_tiles);

    // Accumulate sum_{i=0..n_tiles-1} x[i]^2 into DEST reg 0 in a single acquire!
    cb_wait_front(cb_x, n_tiles);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_x);
    copy_tile(cb_x, 0, 0);
    copy_tile(cb_x, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    for (uint32_t i = 1; i < n_tiles; ++i) {
        copy_tile_to_dst_init_short(cb_x);
        copy_tile(cb_x, i, 1);
        copy_tile(cb_x, i, 2);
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
        copy_tile_to_dst_init_short(cb_x);   copy_tile(cb_x, i, 0);
        copy_tile_to_dst_init_short(cb_inv); copy_tile(cb_inv, 0, 1);
        mul_binary_tile_init();              mul_binary_tile(0, 1, 0);
        copy_tile_to_dst_init_short(w_cb);   copy_tile(w_cb, i, 1);
        mul_binary_tile_init();              mul_binary_tile(0, 1, 0);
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

    init_sfpu(cb_s0, cb_x);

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
    apply_inv_and_w<kOutFp32>(cb_w0, cb_out0, kTilesPerCore);

    // Optional Output 1 (shortcut_in): read-mix + sq_sum -> wait inv_rms -> scale*w1 -> out1
    if constexpr (kNumOuts == 2u) {
        read_mix_and_sq(cur_s0, cur_s1, cur_s2, r0_base + 3, kTilesPerCore);
        apply_inv_and_w<kOutFp32>(cb_w1, cb_out1, kTilesPerCore);
    }

    if constexpr (kDoWrite == 0u) {
        cb_pop_front(cb_s0, kTilesPerCore);
        cb_pop_front(cb_s1, kTilesPerCore);
        cb_pop_front(cb_s2, kTilesPerCore);
    }
    cb_pop_front(cb_sc, kNumScalars);
}
