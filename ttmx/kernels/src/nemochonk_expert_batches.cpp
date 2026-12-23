// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Routed experts for prefill: one weight read per batch of token groups (TTMX_EXPERT_BATCH).
//
// A batch is up to `cap` consecutive groups (32 packed rows each) of one expert. One core does a whole batch:
//   w1 [latent, hidden] + clamped_relu2 * route weight -> BF16, kept in L1 -> w2 [hidden, latent] -> FP32 output.
// So a batch reads its input and its expert's weights once, and the hidden activations never go to DRAM.
// Every output tile runs the same FPU/SFPU sequence as nemochonk_grouped_experts_kernel.cpp: LoFi, k ascending into
// one FP32 DEST tile, one pack to BF16 (w1) or FP32 (w2). The results are therefore the same bits.
//
// Cores never talk to each other. BRISC finds this core's batches in the metadata and hands each one to NCRISC and
// TRISC; a batch of 0 groups ends the program. All CB pushes and pops have a fixed size: a short batch pushes full
// pages and leaves the unused tiles unwritten and unread. The number of groups only changes loops between CB calls.
//
// Per batch (L = latent tiles, H = hidden tiles, B = cap):
//   CB       pushed by          popped by           capacity
//   x        BRISC  B*L         TRISC  B*L          B*L
//   route    BRISC  B           TRISC  B            B
//   w        NCRISC H*L + L*H   TRISC  H*L + L*H    multiple of L and of H that divides H*L
//   h        TRISC  B*H         TRISC  B*H          B*H
//   y        TRISC  L*B         BRISC  L*B          2*B
//   batch_n  BRISC  1           NCRISC 1            1     (plus one end marker per program)
//   batch_t  BRISC  1           TRISC  1            1     (plus one end marker per program)
//
// With `rows_out` (TTMX_EXPERT_ROWS) the output is row-major, so that `combine` can read token rows without a separate
// untilize: one page per group and block of 4 columns, 32 rows of 4 * 32 FP32 values. Compute packs a block of all
// groups to `block` and untilizes it to y:
//   block    TRISC  L*B         TRISC  L*B          same memory as x
//   y        TRISC  L*B         BRISC  L*B          4*B
// x and block never hold data at the same time: compute pops x before w2 starts, and BRISC fetches the next x only
// after it has drained y, which compute fills after it has popped the block.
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
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#endif
#if defined(COMPILE_FOR_TRISC) && defined(TRISC_PACK)
#include "ckernel_sfpu_silu.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {
// Same as in nemochonk_grouped_experts_kernel.cpp.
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

constexpr uint32_t cb_x = 0, cb_w = 1, cb_batch_n = 2, cb_batch_t = 3, cb_y = 4, cb_route = 5, cb_h = 6, cb_meta = 7,
                   cb_block = 8;

constexpr uint32_t latent = get_named_compile_time_arg_val("latent_tiles");
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t banks = get_named_compile_time_arg_val("banks");
constexpr uint32_t cap = get_named_compile_time_arg_val("max_batch_groups");
constexpr uint32_t max_groups_ct = get_named_compile_time_arg_val("max_groups_ct");
constexpr bool rows_out = get_named_compile_time_arg_val("rows_out") != 0;
constexpr uint32_t block_columns = 4;  // as many FP32 tiles as DEST holds, and `chunk` of grouped_combine
static_assert(!rows_out || latent % block_columns == 0);

// The i-th output column a core computes. Neighbouring cores and consecutive columns use different DRAM banks.
constexpr uint32_t column_of(uint32_t i, uint32_t worker, uint32_t columns) {
    return (i + worker) % banks * (columns / banks) + i / banks;
}
constexpr uint32_t w1_column(uint32_t i, uint32_t worker) { return column_of(i, worker, hidden); }
// Row-major output needs the columns of a block one after the other; cores then start at different blocks.
constexpr uint32_t w2_column(uint32_t i, uint32_t worker) {
    return rows_out ? (i / block_columns + worker) % (latent / block_columns) * block_columns + i % block_columns
                    : column_of(i, worker, latent);
}

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t meta_bytes_ct = get_named_compile_time_arg_val("max_metadata_bytes_ct");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto meta_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto route_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const uint32_t worker = get_arg_val<uint32_t>(4);
    const uint32_t workers = get_arg_val<uint32_t>(5);
    const uint32_t rt_max_groups = get_arg_val<uint32_t>(6);
    const uint32_t rt_meta_bytes = get_arg_val<uint32_t>(7);
    const uint32_t max_groups = rt_max_groups <= max_groups_ct ? rt_max_groups : max_groups_ct;
    const uint32_t meta_bytes = rt_meta_bytes <= meta_bytes_ct ? rt_meta_bytes : meta_bytes_ct;
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), 2048);
    const auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(1), rt_meta_bytes);
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(2), rows_out ? block_columns * 4096 : 4096);
    const auto route = TensorAccessor(route_args, get_arg_val<uint32_t>(3), 2048);

    // Metadata: [G, expert of group 0, expert of group 1, ...]; the groups of one expert are consecutive.
    const uint32_t meta_l1 = get_write_ptr(cb_meta);
    noc_async_read(get_noc_addr(0, meta), meta_l1, meta_bytes);
    noc_async_read_barrier();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
    const uint32_t raw_count = words[0];
    const uint32_t count = raw_count <= max_groups ? raw_count : max_groups;
    auto* experts = words + 1;

    // Groups in the batch that starts at `first` (1..cap).
    const auto batch_size = [&](uint32_t first) {
        uint32_t n = 1;
        while (n < cap && first + n < count && experts[first + n] == experts[first]) ++n;
        return n;
    };
    // Rank batches by size, largest first, and deal them out back and forth over the cores. Every core computes the
    // same ranks from the same metadata, so each batch belongs to exactly one core.
    uint32_t next_rank[cap + 1] = {};
    for (uint32_t g = 0; g < count;) {
        const uint32_t n = batch_size(g);
        ++next_rank[n];
        g += n;
    }
    for (uint32_t n = cap, rank = 0; n > 0; --n) {
        const uint32_t batches = next_rank[n];
        next_rank[n] = rank;
        rank += batches;
    }

    const auto send_batch = [](uint32_t cb, uint32_t n, uint32_t expert) {
        cb_reserve_back(cb, 1);
        auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
        page[0] = n;
        page[1] = expert;
        cb_push_back(cb, 1);
    };

    for (uint32_t g = 0; g < count;) {
        const uint32_t first = g;
        const uint32_t n = batch_size(first);
        g += n;
        const uint32_t rank = next_rank[n]++;
        const uint32_t round = rank / workers, slot = rank % workers;
        if (((round & 1) ? workers - 1 - slot : slot) != worker) continue;

        const uint32_t expert = experts[first] < num_experts ? experts[first] : 0;
        send_batch(cb_batch_n, n, expert);
        send_batch(cb_batch_t, n, expert);

        cb_reserve_back(cb_x, cap * latent);
        cb_reserve_back(cb_route, cap);
        const uint32_t x_l1 = get_write_ptr(cb_x), route_l1 = get_write_ptr(cb_route);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t k = 0; k < latent; ++k) {
                noc_async_read(get_noc_addr((first + i) * latent + k, x), x_l1 + (i * latent + k) * 2048, 2048);
            }
            noc_async_read(get_noc_addr(first + i, route), route_l1 + i * 2048, 2048);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, cap * latent);
        cb_push_back(cb_route, cap);

        if constexpr (rows_out) {
            constexpr uint32_t blocks = latent / block_columns;
            for (uint32_t i = 0; i < blocks; ++i) {
                const uint32_t block = w2_column(i * block_columns, worker) / block_columns;
                for (uint32_t r = 0; r < cap; ++r) {
                    cb_wait_front(cb_y, block_columns);
                    if (r < n) {
                        noc_async_write(get_read_ptr(cb_y), get_noc_addr((first + r) * blocks + block, y),
                                        block_columns * 4096);
                        noc_async_writes_flushed();
                    }
                    cb_pop_front(cb_y, block_columns);
                }
            }
            continue;
        }
        for (uint32_t i = 0; i < latent; ++i) {
            const uint32_t column = w2_column(i, worker);
            cb_wait_front(cb_y, cap);
            const uint32_t y_l1 = get_read_ptr(cb_y);
            for (uint32_t r = 0; r < n; ++r) {
                noc_async_write(y_l1 + r * 4096, get_noc_addr((first + r) * latent + column, y), 4096);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_y, cap);
        }
    }
    send_batch(cb_batch_n, 0, 0);
    send_batch(cb_batch_t, 0, 0);
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
    const uint32_t w1_addr = get_arg_val<uint32_t>(0);
    const uint32_t w2_addr = get_arg_val<uint32_t>(1);
    const uint32_t worker = get_arg_val<uint32_t>(2);

    // Each bank holds, per expert, its share of the output columns; a column is `rows` consecutive tiles.
    const auto stream = [&](uint32_t base, uint32_t expert, uint32_t rows, uint32_t columns, auto column_at) {
        const uint32_t column_bytes = rows * tile_bytes;
        const uint32_t per_bank = columns / banks;
        for (uint32_t i = 0; i < columns; ++i) {
            cb_reserve_back(cb_w, rows);
            const uint32_t column = column_at(i, worker);
            const uint32_t offset = (expert * per_bank + column % per_bank) * column_bytes;
            noc_async_read(get_noc_addr_from_bank_id<true>(column / per_bank, base + offset), get_write_ptr(cb_w),
                           column_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_w, rows);
        }
    };
    for (uint32_t b = 0; b <= max_groups_ct; ++b) {  // at most one batch per group, then the end marker
        cb_wait_front(cb_batch_n, 1);
        auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_batch_n));
        const uint32_t n = page[0], expert = page[1];
        cb_pop_front(cb_batch_n, 1);
        if (n == 0) break;
        stream(w1_addr, expert, latent, hidden, w1_column);
        stream(w2_addr, expert, hidden, latent, w2_column);
    }

#elif defined(COMPILE_FOR_TRISC)
    static_assert(DST_ACCUM_MODE, "grouped expert matmuls require FP32 accumulation");
    const uint32_t worker = get_arg_val<uint32_t>(0);
#if defined(TTMX_TT_METAL_V86) || (defined(__has_include) && __has_include("api/compute/transpose.h"))
    compute_kernel_hw_startup(cb_x, cb_w, cb_h);
#else
    deepseek_compute_kernel_init();
#endif
    pack_reconfig_data_format<true>(cb_h);
    // Again before every batch with rows_out: untilize reprograms the pack thread.
    if constexpr (!rows_out) {
        PACK(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::silu_init<false>));
    }

    for (uint32_t b = 0; b <= max_groups_ct; ++b) {
        cb_wait_front(cb_batch_t, 1);
        const uint32_t n = read_tile_value(cb_batch_t, 0, 0);
        cb_pop_front(cb_batch_t, 1);
        if (n == 0) break;

        // w1 + activation: all hidden tiles of all groups, stored as [group][column].
        cb_wait_front(cb_x, cap * latent);
        cb_wait_front(cb_route, cap);
        cb_reserve_back(cb_h, cap * hidden);
        if constexpr (rows_out) {
            PACK(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::silu_init<false>));
        }
        for (uint32_t i = 0; i < hidden; ++i) {
            const uint32_t column = w1_column(i, worker);
            cb_wait_front(cb_w, latent);
            for (uint32_t g = 0; g < n; ++g) {
                ttmx_matmul_init(cb_x, cb_w, cb_h);
                tile_regs_acquire();
                for (uint32_t k = 0; k < latent; ++k) {
                    matmul_tiles(cb_x, cb_w, g * latent + k, k, 0);
                }
                reconfig_data_format(cb_route, cb_route);
                ttmx_copy_init(cb_route);
                copy_tile(cb_route, g, 1);
                tile_regs_commit();
                // The activation runs on the pack thread's SFPU, after waiting for math like tile_regs_wait().
                PACK(TTI_SEMWAIT(
                    p_stall::STALL_TDMA | p_stall::STALL_CFG,
                    semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                PACK((_llk_math_eltwise_binary_sfpu_params_(
                    ckernel::sfpu::calculate_grouped_clamped_relu2, 0, 1, 0, VectorMode::RC)));
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                pack_tile<true>(0, cb_h, g * hidden + column);
                tile_regs_release();
            }
            cb_pop_front(cb_w, latent);
        }
        cb_push_back(cb_h, cap * hidden);
        cb_pop_front(cb_x, cap * latent);
        cb_pop_front(cb_route, cap);

        // w2: one output column at a time, for all groups.
        cb_wait_front(cb_h, cap * hidden);
        constexpr uint32_t cb_w2 = rows_out ? cb_block : cb_y;
        constexpr uint32_t step = rows_out ? block_columns : 1;  // columns between pushes
        if constexpr (!rows_out) ttmx_matmul_init(cb_h, cb_w, cb_w2);
        for (uint32_t i = 0; i < latent; ++i) {
            cb_wait_front(cb_w, hidden);
            if (i % step == 0) {
                if constexpr (rows_out) ttmx_matmul_init(cb_h, cb_w, cb_w2);  // untilize ran since the last block
                cb_reserve_back(cb_w2, cap * step);
            }
            for (uint32_t g = 0; g < n; ++g) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < hidden; ++k) {
                    matmul_tiles(cb_h, cb_w, g * hidden + k, k, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_w2, g * step + i % step);
                tile_regs_release();
            }
            cb_pop_front(cb_w, hidden);
            if (i % step == step - 1) {
                cb_push_back(cb_w2, cap * step);
                if constexpr (rows_out) compute_kernel_lib::untilize<block_columns, cb_block, cb_y>(cap);
            }
        }
        cb_pop_front(cb_h, cap * hidden);
    }
#endif
}
