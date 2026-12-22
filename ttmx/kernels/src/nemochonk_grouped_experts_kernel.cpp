// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// NemoChonk S3 GroupedExperts prefill kernel (adapted from P150 grouped_experts_kernel.cpp).
// Streams bank-shuffled BFP8_B resident weights (w1_bank / w2_bank) ONCE per 32-token group.
// Stage 1 (fused=1): w1 [768, 1024] + fused SFPU clamped_relu2(x) * route_weight -> BF16.
// Stage 2 (fused=0): w2 [1024, 768] -> FP32 assignment outputs.
#include "vendor/llk_helpers/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#elif defined(COMPILE_FOR_TRISC)
#include <cstdint>
#include "vendor/llk_helpers/deepseek_compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#define TTMX_NEED_MATMUL 1
#include "tt_compute_compat.h"
#endif
#if defined(COMPILE_FOR_TRISC) && defined(TRISC_PACK)
#include "ckernel_sfpu_silu.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {
inline void calculate_grouped_clamped_relu2(const uint dst_x, const uint dst_w, const uint dst_out) {
#pragma GCC unroll 8
    for (int slot = 0; slot < 8; ++slot) {
        const sfpi::vFloat x = sfpi::dst_reg[dst_x * 32];
        const sfpi::vFloat w = sfpi::dst_reg[dst_w * 32];
        sfpi::vFloat out = 0.0f;
        v_if(x > 0.0f) {
            sfpi::vFloat y = 32.0f * _sfpu_sigmoid_<true>(x * 0.125f) - 16.0f;
            out = y * y * w;
        }
        v_endif;
        sfpi::dst_reg[dst_out * 32] = out;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_x = 0, cb_w = 1, cb_count = 2, cb_index = 3, cb_out = 4, cb_route = 5;

void kernel_main() {
    constexpr uint32_t kt = get_named_compile_time_arg_val("num_tiles_k");
    constexpr uint32_t nt = get_named_compile_time_arg_val("out_tiles");
    constexpr uint32_t per_bank_out = get_named_compile_time_arg_val("per_bank_out");
    constexpr uint32_t block_k = get_named_compile_time_arg_val("subblock_k");
    constexpr bool fused = get_named_compile_time_arg_val("fused_act") != 0;
    constexpr uint32_t splits = get_named_compile_time_arg_val("splits");
    constexpr uint32_t columns = per_bank_out;
    constexpr uint32_t k_blocks = kt / block_k;

#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t block_bytes = get_named_compile_time_arg_val("weight_block_bytes");
    constexpr uint32_t page_bytes = get_named_compile_time_arg_val("weight_page_bytes");
    constexpr uint32_t pages = get_named_compile_time_arg_val("weight_pages");
    constexpr uint32_t expert_bytes = columns * k_blocks * block_bytes;
    const uint32_t part = get_arg_val<uint32_t>(2);
    const uint64_t bank_base = get_noc_addr_from_bank_id<true>(
        get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(3));
    constexpr uint32_t max_groups_ct = get_named_compile_time_arg_val("max_groups_ct");
    const uint32_t rt_max_groups = get_arg_val<uint32_t>(4);
    const uint32_t max_groups = rt_max_groups <= max_groups_ct ? rt_max_groups : max_groups_ct;
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    cb_wait_front(cb_count, 1);
    const uint32_t raw_count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_count))[0];
    const uint32_t count = raw_count <= max_groups ? raw_count : max_groups;
    for (uint32_t group = part; group < count; group += splits) {
        cb_wait_front(cb_index, 1);
        const uint32_t raw_e =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_index))[(group + 1) % 16];
        const uint32_t expert = raw_e < num_experts ? raw_e : 0u;
        cb_pop_front(cb_index, 1);
        for (uint32_t column = 0; column < columns; ++column) {
            uint32_t read_offset = expert * expert_bytes + column * k_blocks * block_bytes;
            for (uint32_t kb = 0; kb < k_blocks; ++kb) {
                cb_reserve_back(cb_w, block_k);
                uint32_t write_addr = get_write_ptr(cb_w);
                noc_async_read(bank_base + read_offset, write_addr, block_bytes);
                noc_async_read_barrier();
                cb_push_back(cb_w, block_k);
                read_offset += block_bytes;
            }
        }
    }

#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t output_bytes = fused ? 2048 : 4096;
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto experts_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<experts_args.next_compile_time_args_offset()>();
    constexpr uint32_t max_groups_ct = get_named_compile_time_arg_val("max_groups_ct");
    constexpr uint32_t max_metadata_bytes_ct = get_named_compile_time_arg_val("max_metadata_bytes_ct");
    const uint32_t rt_max_groups = get_arg_val<uint32_t>(6);
    const uint32_t rt_metadata_bytes = get_arg_val<uint32_t>(7);
    const uint32_t max_groups = rt_max_groups <= max_groups_ct ? rt_max_groups : max_groups_ct;
    const uint32_t metadata_bytes = rt_metadata_bytes <= max_metadata_bytes_ct ? rt_metadata_bytes : max_metadata_bytes_ct;
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), 2048);
    const auto experts = TensorAccessor(
        experts_args, get_arg_val<uint32_t>(1), metadata_bytes);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2), output_bytes);
    const uint32_t bank = get_arg_val<uint32_t>(4);
    const uint32_t part = get_arg_val<uint32_t>(5);
    const uint64_t metadata = get_noc_addr(0, experts);
    cb_reserve_back(cb_count, 1);
    noc_async_read(metadata, get_write_ptr(cb_count), 64);
    noc_async_read_barrier();
    const uint32_t raw_count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_count))[0];
    const uint32_t count = raw_count <= max_groups ? raw_count : max_groups;
    cb_push_back(cb_count, 1);
    for (uint32_t group = part; group < count; group += splits) {
        cb_reserve_back(cb_index, 1);
        noc_async_read(metadata + ((group + 1) / 16) * 64, get_write_ptr(cb_index), 64);
        noc_async_read_barrier();
        cb_push_back(cb_index, 1);
        cb_reserve_back(cb_x, kt);
        for (uint32_t k = 0; k < kt; ++k) {
            noc_async_read(get_noc_addr(group * kt + k, x), get_write_ptr(cb_x) + k * 2048, 2048);
        }
        if constexpr (fused) {
            constexpr auto route_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
            const auto route = TensorAccessor(route_args, get_arg_val<uint32_t>(3), 2048);
            cb_reserve_back(cb_route, 1);
            noc_async_read(get_noc_addr(group, route), get_write_ptr(cb_route), 2048);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, kt);
        if constexpr (fused) {
            cb_push_back(cb_route, 1);
        }
        for (uint32_t n = 0; n < per_bank_out; ++n) {
            cb_wait_front(cb_out, 1);
            noc_async_write(get_read_ptr(cb_out), get_noc_addr(group * nt + bank * per_bank_out + n, out), output_bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_TRISC)
    static_assert(DST_ACCUM_MODE, "grouped expert matmuls require FP32 accumulation");
#if defined(TTMX_TT_METAL_V86) || (defined(__has_include) && __has_include("api/compute/transpose.h"))
    compute_kernel_hw_startup(cb_x, cb_w, cb_out);
#else
    deepseek_compute_kernel_init();
#endif
    pack_reconfig_data_format<true>(cb_out);
    if constexpr (fused) {
        PACK(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::silu_init<false>));
    }
    const uint32_t part = get_arg_val<uint32_t>(0);
    constexpr uint32_t max_groups_ct = get_named_compile_time_arg_val("max_groups_ct");
    const uint32_t rt_max_groups = get_arg_val<uint32_t>(1);
    const uint32_t max_groups = rt_max_groups <= max_groups_ct ? rt_max_groups : max_groups_ct;
    cb_wait_front(cb_count, 1);
    const uint32_t raw_count = read_tile_value(cb_count, 0, 0);
    const uint32_t count = raw_count <= max_groups ? raw_count : max_groups;
    for (uint32_t group = part; group < count; group += splits) {
        cb_wait_front(cb_x, kt);
        if constexpr (fused) {
            cb_wait_front(cb_route, 1);
        }
        for (uint32_t n = 0; n < per_bank_out; ++n) {
            cb_reserve_back(cb_out, 1);
            reconfig_data_format(cb_x, cb_w);
            ttmx_matmul_init(cb_x, cb_w, cb_out);
            tile_regs_acquire();
            for (uint32_t kb = 0; kb < k_blocks; ++kb) {
                cb_wait_front(cb_w, block_k);
                for (uint32_t k = 0; k < block_k; ++k) {
                    matmul_tiles(cb_x, cb_w, kb * block_k + k, k, 0);
                }
                cb_pop_front(cb_w, block_k);
            }
            if constexpr (fused) {
                reconfig_data_format(cb_route, cb_route);
                ttmx_copy_init(cb_route);
                copy_tile(cb_route, 0, 1);
            }
            tile_regs_commit();
            if constexpr (fused) {
                PACK(TTI_SEMWAIT(
                    p_stall::STALL_TDMA | p_stall::STALL_CFG,
                    semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                PACK((_llk_math_eltwise_binary_sfpu_params_(
                    ckernel::sfpu::calculate_grouped_clamped_relu2, 0, 1, 0, VectorMode::RC)));
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            } else {
                tile_regs_wait();
            }
            pack_tile(0, cb_out, 0);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_x, kt);
        if constexpr (fused) {
            cb_pop_front(cb_route, 1);
        }
    }
#endif
}
