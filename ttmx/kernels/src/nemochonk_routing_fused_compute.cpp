// SPDX-License-Identifier: Apache-2.0
// S6-MoE: Fused Router (sigmoid + bias) + Latent FP32->RNE BF16 Compute (TRISC).
// Per core:
//   - Gate tiles (2): scores = sigmoid(gd_gate) [CB 16 FP32], keys = scores + bias [CB 17 FP32]
//   - Latent tiles (3): lat_bf16 = typecast_rne(gd_lat) [CB 18 BF16]
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "tt_compute_compat.h"

void kernel_main() {
    constexpr uint32_t kGateTilesPerCore = get_compile_time_arg_val(0);  // 2
    constexpr uint32_t kLatTilesPerCore = get_compile_time_arg_val(1);   // 3

    constexpr uint32_t cb_gd_gate = 0;
    constexpr uint32_t cb_bias = 1;
    constexpr uint32_t cb_gd_lat = 2;
    constexpr uint32_t cb_scores = 16;
    constexpr uint32_t cb_keys = 17;
    constexpr uint32_t cb_lat_bf16 = 18;

    ttmx_compute_hw_startup(cb_gd_gate, cb_scores);

    // 1. Gate sigmoid + bias -> FP32 scores & keys
    cb_wait_front(cb_gd_gate, kGateTilesPerCore);
    cb_wait_front(cb_bias, kGateTilesPerCore);
    cb_reserve_back(cb_scores, kGateTilesPerCore);
    cb_reserve_back(cb_keys, kGateTilesPerCore);
    for (uint32_t i = 0; i < kGateTilesPerCore; ++i) {
        tile_regs_acquire();
        ttmx_copy_init(cb_gd_gate);
        copy_tile(cb_gd_gate, i, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        ttmx_copy_init(cb_bias);
        copy_tile(cb_bias, i, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 1);  // reg 0 = scores, reg 1 = keys
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scores, i);
        pack_tile(1, cb_keys, i);
        tile_regs_release();
    }
    cb_push_back(cb_scores, kGateTilesPerCore);
    cb_push_back(cb_keys, kGateTilesPerCore);
    cb_pop_front(cb_gd_gate, kGateTilesPerCore);
    cb_pop_front(cb_bias, kGateTilesPerCore);

    // 2. Latent FP32 -> RNE BF16
    cb_wait_front(cb_gd_lat, kLatTilesPerCore);
    cb_reserve_back(cb_lat_bf16, kLatTilesPerCore);
    pack_reconfig_data_format(cb_scores, cb_lat_bf16);
    for (uint32_t j = 0; j < kLatTilesPerCore; ++j) {
        tile_regs_acquire();
        ttmx_copy_init(cb_gd_lat);
        copy_tile(cb_gd_lat, j, 0);
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
        typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_lat_bf16, j);
        tile_regs_release();
    }
    cb_push_back(cb_lat_bf16, kLatTilesPerCore);
    cb_pop_front(cb_gd_lat, kLatTilesPerCore);
}
