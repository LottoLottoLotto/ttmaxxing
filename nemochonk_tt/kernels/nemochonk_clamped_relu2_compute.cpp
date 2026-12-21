// SPDX-License-Identifier: Apache-2.0
// D3-MoE: Fused 1-Launch FP32 Clamped Squared-ReLU -> RNE BF16 Compute (TRISC).
// Exact: relu(clamp * tanh(x / clamp))^2 -> RNE BF16 in 1 single hardware-SFPU pass!
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "tt_compute_compat.h"

void kernel_main() {
    constexpr uint32_t kTilesPerCore = get_compile_time_arg_val(0);
    constexpr bool kOutFp32 = get_compile_time_arg_val(1) == 1;
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_sc = 1;
    constexpr uint32_t cb_out = 16;

    ttmx_compute_hw_startup(cb_in, cb_out);
    cb_wait_front(cb_sc, 2);
    cb_wait_front(cb_in, kTilesPerCore);
    cb_reserve_back(cb_out, kTilesPerCore);

    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        tile_regs_acquire();
        ttmx_copy_init(cb_in); copy_tile(cb_in, i, 0);
        ttmx_copy_init(cb_sc); copy_tile(cb_sc, 0, 1);  // 1 / clamp
        mul_binary_tile_init();             mul_binary_tile(0, 1, 0);
        tanh_tile_init();                   tanh_tile(0);
        ttmx_copy_init(cb_sc); copy_tile(cb_sc, 1, 1);  // clamp
        mul_binary_tile_init();             mul_binary_tile(0, 1, 0);
        relu_tile_init();                   relu_tile(0);
        mul_binary_tile_init();             mul_binary_tile(0, 0, 0);
        if constexpr (!kOutFp32) {
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out, i);
        tile_regs_release();
    }
    cb_push_back(cb_out, kTilesPerCore);
    cb_pop_front(cb_in, kTilesPerCore);
    cb_pop_front(cb_sc, 2);
}
