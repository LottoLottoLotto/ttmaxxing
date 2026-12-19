// SPDX-License-Identifier: Apache-2.0
// D3-GDP: Fused FP32 Causal Conv1d (k=4) + SiLU + Hardware-SFPU L2-Norm Compute (TRISC).
// Produces y = silu(conv) and y_sq = y*y on hardware SFPU; BRISC computes 4 scalar inv_norms;
// TRISC multiplies y * inv_norm in 1 SFPU tile op -> ZERO soft-float multiplies on BRISC!
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t cb_w = 0;        // 4 tiles: w0, w1, w2, w3
constexpr uint32_t cb_st_in = 1;  // 3 tiles: initial buf0, buf1, buf2
constexpr uint32_t cb_x = 2;      // 1 tile/step: packed [q, k, v]

constexpr uint32_t cb_b0 = 16;    // 1 tile: rolling buf0
constexpr uint32_t cb_b1 = 17;    // 1 tile: rolling buf1
constexpr uint32_t cb_b2 = 18;    // 1 tile: rolling buf2
constexpr uint32_t cb_tmp = 19;   // 1 tile: s01 temp
constexpr uint32_t cb_y_raw = 20; // 1 tile: unnormalized silu(conv)

constexpr uint32_t cb_y = 24;      // 1 tile/step: L2-normalized [q_n, k_n, v] -> writer
constexpr uint32_t cb_st_out = 25; // 3 tiles: snapshot or final rolling state -> writer
constexpr uint32_t cb_ysq = 29;    // 1 tile: y_raw * y_raw -> writer
constexpr uint32_t cb_inv = 30;    // 1 tile: per-row scale/inv_norm <- writer

inline void copy_one(uint32_t src_cb, uint32_t src_idx, uint32_t dst_cb, uint32_t dst_idx) {
    tile_regs_acquire();
    copy_tile_to_dst_init_short(src_cb);
    copy_tile(src_cb, src_idx, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, dst_cb, dst_idx);
    tile_regs_release();
}
}  // namespace

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr bool save_snaps = get_compile_time_arg_val(1) == 1;

    init_sfpu(cb_w, cb_y);

    cb_wait_front(cb_w, 4);
    cb_wait_front(cb_st_in, 3);

    cb_reserve_back(cb_b0, 1); copy_one(cb_st_in, 0, cb_b0, 0); cb_push_back(cb_b0, 1);
    cb_reserve_back(cb_b1, 1); copy_one(cb_st_in, 1, cb_b1, 0); cb_push_back(cb_b1, 1);
    cb_reserve_back(cb_b2, 1); copy_one(cb_st_in, 2, cb_b2, 0); cb_push_back(cb_b2, 1);
    cb_pop_front(cb_st_in, 3);

    uint32_t b0 = cb_b0, b1 = cb_b1, b2 = cb_b2;

    for (uint32_t t = 0; t < T; ++t) {
        cb_wait_front(cb_x, 1);
        cb_wait_front(b0, 1);
        cb_wait_front(b1, 1);
        cb_wait_front(b2, 1);

        // s01 = b0 * w0 + b1 * w1 -> cb_tmp
        cb_reserve_back(cb_tmp, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(b0);   copy_tile(b0, 0, 0);
        copy_tile_to_dst_init_short(cb_w); copy_tile(cb_w, 0, 1);
        mul_binary_tile_init();            mul_binary_tile(0, 1, 0);
        copy_tile_to_dst_init_short(b1);   copy_tile(b1, 0, 1);
        copy_tile_to_dst_init_short(cb_w); copy_tile(cb_w, 1, 2);
        mul_binary_tile_init();            mul_binary_tile(1, 2, 1);
        add_binary_tile_init();            add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp, 0);
        tile_regs_release();
        cb_push_back(cb_tmp, 1);

        // s23 = b2 * w2 + x * w3; acc = s01 + s23; y_raw = silu(acc) -> cb_y_raw, y_raw^2 -> cb_ysq
        cb_wait_front(cb_tmp, 1);
        cb_reserve_back(cb_y_raw, 1);
        cb_reserve_back(cb_ysq, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(b2);     copy_tile(b2, 0, 0);
        copy_tile_to_dst_init_short(cb_w);   copy_tile(cb_w, 2, 1);
        mul_binary_tile_init();              mul_binary_tile(0, 1, 0);
        copy_tile_to_dst_init_short(cb_x);   copy_tile(cb_x, 0, 1);
        copy_tile_to_dst_init_short(cb_w);   copy_tile(cb_w, 3, 2);
        mul_binary_tile_init();              mul_binary_tile(1, 2, 1);
        add_binary_tile_init();              add_binary_tile(0, 1, 0);
        copy_tile_to_dst_init_short(cb_tmp); copy_tile(cb_tmp, 0, 1);
        add_binary_tile_init();              add_binary_tile(1, 0, 0);
        silu_tile_init();                    silu_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_y_raw, 0);
        tile_regs_release();
        cb_push_back(cb_y_raw, 1);
        cb_pop_front(cb_tmp, 1);

        // y_raw^2 -> cb_ysq
        cb_wait_front(cb_y_raw, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_y_raw); copy_tile(cb_y_raw, 0, 0);
        copy_tile(cb_y_raw, 0, 1);
        mul_binary_tile_init();                mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ysq, 0);
        tile_regs_release();
        cb_push_back(cb_ysq, 1);

        // Shift rolling buffer in-place while BRISC computes the 4 scalar inv_norms!
        cb_pop_front(b0, 1);
        cb_reserve_back(b0, 1);
        copy_one(cb_x, 0, b0, 0);
        cb_push_back(b0, 1);
        cb_pop_front(cb_x, 1);

        const uint32_t new_b0 = b1;
        const uint32_t new_b1 = b2;
        const uint32_t new_b2 = b0;
        b0 = new_b0; b1 = new_b1; b2 = new_b2;

        // Wait for BRISC's per-row inv_norm tile -> 1 SFPU multiply -> cb_y!
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_y, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_y_raw); copy_tile(cb_y_raw, 0, 0);
        copy_tile_to_dst_init_short(cb_inv);   copy_tile(cb_inv, 0, 1);
        mul_binary_tile_init();                mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_y, 0);
        tile_regs_release();
        cb_push_back(cb_y, 1);
        cb_pop_front(cb_y_raw, 1);
        cb_pop_front(cb_inv, 1);

        // Emit snapshot (t < T-1) or final state (t == T-1)
        if ((save_snaps && t + 1 < T) || (t + 1 == T)) {
            cb_wait_front(b0, 1);
            cb_wait_front(b1, 1);
            cb_wait_front(b2, 1);
            cb_reserve_back(cb_st_out, 3);
            copy_one(b0, 0, cb_st_out, 0);
            copy_one(b1, 0, cb_st_out, 1);
            copy_one(b2, 0, cb_st_out, 2);
            cb_push_back(cb_st_out, 3);
        }
    }

    cb_pop_front(b0, 1);
    cb_pop_front(b1, 1);
    cb_pop_front(b2, 1);
    cb_pop_front(cb_w, 4);
}
