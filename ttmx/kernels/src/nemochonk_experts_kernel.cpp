// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// NemoChonk K1 streamed union-expert decode kernel (non-gated clamped_relu2 + BFP8_B).
// Adapted from P150 BatchedExperts for NemoChonk's TP=4 shortcut MoE:
//   - Stage 1 (fused=1): w1 [latent, inter_local] + fused SFPU clamped_relu2(x) * weight_r
//     where clamped_relu2(x) = relu(16 * tanh(x / 16))^2 = relu(32 * sigmoid(x / 8) - 16)^2
//     using Blackhole's exact non-approx FP32 _sfpu_sigmoid_<true>.
//   - Stage 2 (fused=0): w2 [inter_local, latent] + fused sum over all selected experts in FP32 DEST.
#include "vendor/llk_helpers/kernel_op_api.hpp"

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#elif defined(COMPILE_FOR_TRISC)
#include <cstdint>
#if defined(__has_include) && __has_include("api/compute/experimental/custom_mm.h")
#define TTMX_PUBLIC_CUSTOM_MM 1
#include "api/compute/experimental/custom_mm.h"
#else
#include "vendor/llk_helpers/deepseek_compute_kernel_hw_startup.h"
#include "vendor/llk_helpers/custom_mm.h"
#endif
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#if defined(TRISC_PACK)
#include "ckernel_sfpu_silu.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {
template <uint32_t tile_rows>
inline void calculate_batched_clamped_relu2(const uint32_t* weights) {
    // One SFPU slot covers 4 rows x 8 columns. VectorMode::R invokes this once per upper face;
    // the two slots per 4 rows cover all 16 columns in the face.
    for (uint32_t block = 0; block < (tile_rows + 3) / 4; ++block) {
        const sfpi::vFloat w0 = Converter::as_float(weights[block * 4]);
        const sfpi::vFloat w1 = Converter::as_float(weights[block * 4 + 1]);
        const sfpi::vFloat w2 = Converter::as_float(weights[block * 4 + 2]);
        sfpi::vFloat weight = Converter::as_float(weights[block * 4 + 3]);
        v_if(sfpi::vConstTileId < 16) { weight = w0; }
        v_elseif(sfpi::vConstTileId < 32) { weight = w1; }
        v_elseif(sfpi::vConstTileId < 48) { weight = w2; }
        v_endif;
#pragma GCC unroll 2
        for (uint32_t d = 0; d < 2; ++d) {
            const sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat out = 0.0f;
            v_if(x > 0.0f) {
                // 16 * tanh(x / 16) = 32 * sigmoid(x / 8) - 16
                sfpi::vFloat y = 32.0f * _sfpu_sigmoid_<true>(x * 0.125f) - 16.0f;
                out = y * y * weight;
            }
            v_endif;
            sfpi::dst_reg[0] = out;
            sfpi::dst_reg++;
        }
    }
}
}  // namespace ckernel::sfpu
#endif
#endif

constexpr uint32_t cb_x = 0, cb_w = 1, cb_index = 2, cb_scratch = 3, cb_out = 4, cb_route = 5;

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
template <uint32_t cb, uint32_t buffers, uint32_t ahead, uint32_t block_tiles, uint32_t block_bytes>
struct TridRing {
    static_assert(ahead >= 1 && ahead + 1 < buffers && buffers <= 15);
    uint32_t begin, end, write, free = buffers, trid = 1, wait = 1, pending = 0;

    void start() {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        cb_reserve_back(cb, block_tiles * (ahead + 1));
        begin = write = get_write_ptr(cb);
        end = begin + buffers * block_bytes;
    }
    void push_oldest() {
        noc_async_read_barrier_with_trid(wait);
        cb_push_back(cb, block_tiles);
        wait = wait == buffers ? 1 : wait + 1;
        --pending;
    }
    void next() {
        ++pending;
        write += block_bytes;
        if (write >= end) {
            write = begin;
        }
        if (free == buffers - ahead) {
            push_oldest();
            cb_reserve_back(cb, block_tiles * (ahead + 1));
        } else {
            --free;
        }
        trid = trid == buffers ? 1 : trid + 1;
    }
    void finish() {
        while (pending) {
            push_oldest();
        }
    }
};
#endif

void kernel_main() {
    constexpr uint32_t kt = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t per_core_n = get_named_compile_time_arg_val("per_core_n");
    constexpr uint32_t cols = get_named_compile_time_arg_val("core_cols");
    constexpr uint32_t splits = get_named_compile_time_arg_val("splits");
    constexpr uint32_t banks = get_named_compile_time_arg_val("banks");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t tile_rows = get_named_compile_time_arg_val("tile_rows");
    constexpr uint32_t groups = get_named_compile_time_arg_val("row_groups");
    constexpr uint32_t selected = get_named_compile_time_arg_val("selected");
    constexpr uint32_t width = get_named_compile_time_arg_val("metadata_width");
    constexpr bool fused = get_named_compile_time_arg_val("fused_act") != 0;
    constexpr bool out_fp32 = get_named_compile_time_arg_val("out_fp32") != 0;
    constexpr uint32_t inter_per_bank = get_named_compile_time_arg_val("inter_tiles") / banks;
    constexpr uint32_t row_bytes = tile_rows * 64;
    constexpr uint32_t act_page_bytes = inter_per_bank * row_bytes;
    constexpr uint32_t out_tile_bytes = out_fp32 ? 4096 : 2048;
    constexpr uint32_t out_row_bytes = out_fp32 ? (tile_rows * 128) : (tile_rows * 64);
    constexpr uint32_t out_face_stride = out_fp32 ? 1024 : 512;
    constexpr uint32_t out_row_stride = out_fp32 ? (tile_rows * 64) : (tile_rows * 32);

    static_assert(tile_rows == 1 || tile_rows == 2 || tile_rows == 4 || tile_rows == 8);
    static_assert(rows == groups * tile_rows && groups <= 2);
    static_assert(width > selected && width % 32 == 0);
    static_assert(fused ? (cols == per_core_n && per_core_n == inter_per_bank) : (cols * splits == per_core_n));
    static_assert(cols * (fused ? 1 : groups) <= 4, "accumulators must fit four FP32 DEST slots");
    constexpr bool transposed = cols > 1;

#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t weight_addr = get_named_compile_time_arg_val("weight_addr");
    constexpr uint32_t page_bytes = get_named_compile_time_arg_val("weight_page_bytes");
    constexpr uint32_t pages = get_named_compile_time_arg_val("weight_pages");
    constexpr uint32_t block_bytes = get_named_compile_time_arg_val("weight_block_bytes");
    constexpr uint32_t expert_bytes = get_named_compile_time_arg_val("weight_expert_bytes");
    constexpr uint32_t w_buffers = get_named_compile_time_arg_val("weight_buffers");
    constexpr uint32_t w_ahead = w_buffers - 2;
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t vc = get_arg_val<uint32_t>(1);
    const uint32_t part = get_arg_val<uint32_t>(2);
    const uint64_t base = get_noc_addr_from_bank_id<true>(bank, weight_addr);

    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    cb_wait_front(cb_index, 1);
    auto* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(cb_index));
    const uint32_t raw_count = ids[width - 1];
    const uint32_t count = raw_count <= selected ? raw_count : selected;

    TridRing<cb_w, w_buffers, w_ahead, kt * cols, block_bytes> ring;
    ring.start();
    constexpr bool use_static_vc = get_named_compile_time_arg_val("use_static_vc") != 0;
    noc_async_read_one_packet_set_state<use_static_vc>(base, page_bytes, use_static_vc ? vc : 0);
    const uint32_t first = fused ? part : 0;
    const uint32_t stride = fused ? splits : 1;
    const uint32_t column_offset = fused ? 0 : part * block_bytes;
    for (uint32_t s = first; s < count; s += stride) {
        const uint32_t raw_e = static_cast<uint32_t>(ids[s]);
        const uint32_t eid = raw_e < num_experts ? raw_e : 0u;
        uint32_t src = eid * expert_bytes + column_offset;
        uint32_t dst = ring.write;
        noc_async_read_set_trid(ring.trid);
        for (uint32_t p = 0; p < pages; ++p) {
            noc_async_read_one_packet_with_state_with_trid(static_cast<uint32_t>(base), src, dst, ring.trid);
            src += page_bytes;
            dst += page_bytes;
        }
        ring.next();
    }
    ring.finish();
    noc_async_read_set_trid(0);

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t bank = get_arg_val<uint32_t>(4);
    const uint32_t part = get_arg_val<uint32_t>(5);
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto ids_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto route_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<route_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), fused ? 2048 : act_page_bytes);
    const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(1), width * 2);
    const auto route = TensorAccessor(route_args, get_arg_val<uint32_t>(2), width * 2);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3), fused ? act_page_bytes : out_tile_bytes);

    cb_reserve_back(cb_index, 1);
    noc_async_read(get_noc_addr(0, ids), get_write_ptr(cb_index), width * 2);
    noc_async_read_barrier();
    const uint32_t raw_count = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_index))[width - 1];
    const uint32_t count = raw_count <= selected ? raw_count : selected;
    cb_push_back(cb_index, 1);

    const uint32_t scratch = get_write_ptr(cb_scratch);
    if constexpr (fused) {
        cb_reserve_back(cb_route, 1);
        for (uint32_t r = 0; r < rows; ++r) {
            noc_async_read(get_noc_addr(r, route), get_write_ptr(cb_route) + r * width * 2, width * 2);
        }
        constexpr uint32_t read_face_bytes = (rows < 2 ? 2 : rows) * 32;
        for (uint32_t t = 0; t < kt; ++t) {
            const uint64_t src = get_noc_addr(t, x);
            noc_async_read(src, scratch + t * 2 * read_face_bytes, read_face_bytes);
            noc_async_read(src + 512, scratch + (t * 2 + 1) * read_face_bytes, read_face_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_route, 1);

        cb_reserve_back(cb_x, groups * kt);
        const uint32_t input = get_write_ptr(cb_x);
        for (uint32_t g = 0; g < groups; ++g) {
            for (uint32_t t = 0; t < kt; ++t) {
                const uint32_t src = scratch + t * 2 * read_face_bytes + g * tile_rows * 32;
                const uint64_t dst = get_noc_addr(input + (g * kt + t) * row_bytes);
                noc_async_write(src, dst, row_bytes / 2);
                noc_async_write(src + read_face_bytes, dst + row_bytes / 2, row_bytes / 2);
            }
        }
        noc_async_write_barrier();
        cb_push_back(cb_x, groups * kt);

        for (uint32_t s = part; s < count; s += splits) {
            for (uint32_t g = 0; g < groups; ++g) {
                cb_wait_front(cb_out, cols);
                noc_async_write(
                    get_read_ptr(cb_out), get_noc_addr((s * groups + g) * banks + bank, out), act_page_bytes);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, cols);
            }
        }
    } else {
        for (uint32_t off = 0; off < cols * out_tile_bytes; off += MEM_ZEROS_SIZE) {
            const uint32_t chunk = (cols * out_tile_bytes - off < MEM_ZEROS_SIZE) ? (cols * out_tile_bytes - off) : MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), scratch + off, chunk);
        }
        noc_async_read_barrier();

        TridRing<cb_x, 4, 2, groups * kt, groups * kt * row_bytes> ring;
        ring.start();
        for (uint32_t s = 0; s < count; ++s) {
            noc_async_read_set_trid(ring.trid);
            for (uint32_t g = 0; g < groups; ++g) {
                for (uint32_t b = 0; b < banks; ++b) {
                    noc_async_read(
                        get_noc_addr((s * groups + g) * banks + b, x),
                        ring.write + (g * kt + b * inter_per_bank) * row_bytes,
                        act_page_bytes);
                }
            }
            ring.next();
        }
        ring.finish();
        noc_async_read_set_trid(0);

        cb_wait_front(cb_out, cols * groups);
        const uint32_t results = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < cols; ++c) {
            for (uint32_t g = 0; g < groups; ++g) {
                const uint32_t src = results + (c * groups + g) * out_row_bytes;
                const uint64_t dst = get_noc_addr(scratch + c * out_tile_bytes + g * out_row_stride);
                noc_async_write(src, dst, out_row_bytes / 2);
                noc_async_write(src + out_row_bytes / 2, dst + out_face_stride, out_row_bytes / 2);
            }
        }
        noc_async_write_barrier();
        for (uint32_t c = 0; c < cols; ++c) {
            noc_async_write(scratch + c * out_tile_bytes, get_noc_addr(bank * per_core_n + part * cols + c, out), out_tile_bytes);
        }
        cb_pop_front(cb_out, cols * groups);
    }
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_TRISC)
    static_assert(DST_ACCUM_MODE, "K1 batched experts require FP32 destination accumulation");
    const uint32_t part = get_arg_val<uint32_t>(0);
#if defined(TTMX_PUBLIC_CUSTOM_MM)
    custom_mm_block_init<false, CustomMmDestLayout::DefaultSplitAcc, true, true>(cb_x, cb_w, cb_out, cols);
#else
    custom_mm_block_init<false, true, false, true>(cb_x, cb_w, cb_out, cols);
#endif

    cb_wait_front(cb_index, 1);
    const uint32_t raw_count = read_tile_value(cb_index, 0, (width - 1) / 2) >> 16;
    const uint32_t count = raw_count <= selected ? raw_count : selected;

    if constexpr (fused) {
        PACK(llk_math_eltwise_unary_sfpu_init<SfpuType::silu>(sfpu::silu_init<false>));
        cb_wait_front(cb_x, groups * kt);
        cb_wait_front(cb_route, 1);
        for (uint32_t s = part; s < count; s += splits) {
            cb_wait_front(cb_w, kt * cols);
            for (uint32_t g = 0; g < groups; ++g) {
                uint32_t weight_bits[tile_rows < 4 ? 4 : tile_rows] = {};
                for (uint32_t r = 0; r < tile_rows; ++r) {
                    const uint32_t pair = read_tile_value(cb_route, 0, (g * tile_rows + r) * width / 2 + s / 2);
                    weight_bits[r] = (s % 2) ? (pair & 0xffff0000u) : (pair << 16);
                }
                cb_reserve_back(cb_out, cols);
                tile_regs_acquire();
#if defined(TTMX_PUBLIC_CUSTOM_MM)
                custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true, transposed>(cb_x, cb_w, g * kt, 0, 0, kt, cols);
#else
                custom_mm_block<true, transposed>(cb_x, cb_w, g * kt, 0, 0, kt, cols);
#endif
                tile_regs_commit();
                PACK(TTI_SEMWAIT(
                    p_stall::STALL_TDMA | p_stall::STALL_CFG,
                    semaphore::t6_sem(semaphore::MATH_PACK),
                    p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(
                    DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                for (uint32_t j = 0; j < cols; ++j) {
                    PACK((_llk_math_eltwise_unary_sfpu_params_(
                        ckernel::sfpu::calculate_batched_clamped_relu2<tile_rows>, j, VectorMode::R, weight_bits)));
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                for (uint32_t j = 0; j < cols; ++j) {
                    pack_tile(j, cb_out, j);
                }
                tile_regs_release();
                cb_push_back(cb_out, cols);
            }
            cb_pop_front(cb_w, kt * cols);
        }
        cb_pop_front(cb_x, groups * kt);
    } else {
        tile_regs_acquire();
        for (uint32_t s = 0; s < count; ++s) {
            cb_wait_front(cb_x, groups * kt);
            cb_wait_front(cb_w, kt * cols);
            for (uint32_t g = 0; g < groups; ++g) {
                if (s + 1 == count) {
#if defined(TTMX_PUBLIC_CUSTOM_MM)
                    custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, true, transposed>(cb_x, cb_w, g * kt, 0, g * cols, kt, cols);
#else
                    custom_mm_block<true, transposed>(cb_x, cb_w, g * kt, 0, g * cols, kt, cols);
#endif
                } else {
#if defined(TTMX_PUBLIC_CUSTOM_MM)
                    custom_mm_block<CustomMmDestLayout::DefaultSplitAcc, false, transposed>(cb_x, cb_w, g * kt, 0, g * cols, kt, cols);
#else
                    custom_mm_block<false, transposed>(cb_x, cb_w, g * kt, 0, g * cols, kt, cols);
#endif
                }
            }
            cb_pop_front(cb_x, groups * kt);
            cb_pop_front(cb_w, kt * cols);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, cols * groups);
        for (uint32_t c = 0; c < cols; ++c) {
            for (uint32_t g = 0; g < groups; ++g) {
                pack_tile(g * cols + c, cb_out);
            }
        }
        tile_regs_release();
        cb_push_back(cb_out, cols * groups);
    }
#if defined(TTMX_PUBLIC_CUSTOM_MM)
    custom_mm_block_uninit<CustomMmDestLayout::DefaultSplitAcc>(cb_out);
#else
    custom_mm_block_uninit<false>();
#endif
#endif
}
