// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Fused wide-residual write + read-mix + RMSNorm (TTMX_FAST_NORMS), writer. Bit for bit what nemochonk_wide_rmsnorm_*
// computes, but the RISC cores no longer add in soft floats, which took about 4,400 instructions per row and norm.
//
// For each output, with M rows (users) and N cores that hold 96 / N tiles of columns each:
//   1. compute   x = r0 * s0 + r1 * s1 + r2 * s2;  the sum of x^2 over the core's columns -> cb_sq, column 14 of each row
//   2. writer    sends these M values to row `core` of cb_partial on the first core, then raises its semaphore
//   3. first core, writer    when all N are there, hands cb_partial to its compute
//      compute   adds the cores in ascending order, * 1 / dim, + eps -> cb_mean, row 0
//      writer    1 / sqrt of each value with integers (nemochonk_inv_sqrt.h), spread over the columns, multicast -> cb_inv
//   4. compute   x * inv * weight -> out;  writer sends it to DRAM or L1
// A core sends the values of its second output only after it has got cb_inv of the first, so cb_partial is free by then.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "nemochonk_inv_sqrt.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;

inline uint32_t fp32_row_off(uint32_t r) {
    return (r >= 16u) ? (2048u + (r - 16u) * 64u) : (r * 64u);
}

constexpr uint32_t cb_sq = 20;
constexpr uint32_t cb_partial = 21;
constexpr uint32_t cb_scratch = 22;
constexpr uint32_t cb_mean = 23;
constexpr uint32_t kSumColumn = 14;  // where the compute kernel leaves the sum of a row
}  // namespace

void kernel_main() {
    constexpr uint32_t kTilesPerCore = get_compile_time_arg_val(0);
    constexpr uint32_t kDoWrite = get_compile_time_arg_val(1);
    constexpr uint32_t kNumOuts = get_compile_time_arg_val(2);
    constexpr uint32_t kM = get_compile_time_arg_val(3);
    constexpr uint32_t kNumCores = get_compile_time_arg_val(4);
    constexpr bool s0_dram = get_compile_time_arg_val(5) == 1;
    constexpr bool s1_dram = get_compile_time_arg_val(6) == 1;
    constexpr bool s2_dram = get_compile_time_arg_val(7) == 1;
    constexpr bool out0_dram = get_compile_time_arg_val(8) == 1;
    constexpr bool out1_dram = get_compile_time_arg_val(9) == 1;
    constexpr bool kOutFp32 = get_compile_time_arg_val(10) == 1;
    constexpr uint32_t kOutTileBytes = kOutFp32 ? kFp32TileBytes : kBf16TileBytes;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t red_x = get_arg_val<uint32_t>(1);
    const uint32_t red_y = get_arg_val<uint32_t>(2);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(3);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(4);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(5);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(6);
    const uint32_t s0_addr = get_arg_val<uint32_t>(7);
    const uint32_t s1_addr = get_arg_val<uint32_t>(8);
    const uint32_t s2_addr = get_arg_val<uint32_t>(9);
    const uint32_t out0_addr = get_arg_val<uint32_t>(10);
    const uint32_t out1_addr = get_arg_val<uint32_t>(11);
    const uint32_t out0_tile_offset = get_arg_val<uint32_t>(12);

    const uint32_t tile0 = cid * kTilesPerCore;
    const auto s0_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s0_dram>(), s0_addr, kFp32TileBytes);
    const auto s1_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s1_dram>(), s1_addr, kFp32TileBytes);
    const auto s2_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s2_dram>(), s2_addr, kFp32TileBytes);
    const auto o0_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out0_dram>(), out0_addr, kOutTileBytes);
    const auto o1_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out1_dram>(), out1_addr, kOutTileBytes);

    const uint32_t sem_reduce_addr = get_semaphore(0);
    const uint32_t sem_bcast_addr = get_semaphore(1);
    const uint32_t sem_one_addr = get_semaphore(2);
    volatile tt_l1_ptr uint32_t* sem_reduce_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_reduce_addr);

    // Both are at the same address on every core.
    const uint32_t partial_l1 = get_write_ptr(cb_partial);
    const uint32_t inv_dst_l1 = get_write_ptr(7);
    cb_reserve_back(cb_scratch, 1);
    const uint32_t scratch_l1 = get_write_ptr(cb_scratch);

    // 1. If kDoWrite: write updated S0, S1, S2 back (don't pop until TRISC finishes reading them!)
    if constexpr (kDoWrite == 1u) {
        cb_wait_front(16, kTilesPerCore);
        const uint32_t p0 = get_read_ptr(16);
        for (uint32_t i = 0; i < kTilesPerCore; ++i) {
            noc_async_write(p0 + i * kFp32TileBytes, get_noc_addr(tile0 + i, s0_acc), kFp32TileBytes);
        }
        cb_wait_front(17, kTilesPerCore);
        const uint32_t p1 = get_read_ptr(17);
        for (uint32_t i = 0; i < kTilesPerCore; ++i) {
            noc_async_write(p1 + i * kFp32TileBytes, get_noc_addr(tile0 + i, s1_acc), kFp32TileBytes);
        }
        cb_wait_front(18, kTilesPerCore);
        const uint32_t p2 = get_read_ptr(18);
        for (uint32_t i = 0; i < kTilesPerCore; ++i) {
            noc_async_write(p2 + i * kFp32TileBytes, get_noc_addr(tile0 + i, s2_acc), kFp32TileBytes);
        }
        noc_async_write_barrier();
    }

    for (uint32_t o = 0; o < kNumOuts; ++o) {
        // 2. This core's sums to the first core
        cb_wait_front(cb_sq, 1);
        invalidate_l1_cache();
        const uint32_t sq_l1 = get_read_ptr(cb_sq);
        auto* sums = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_l1);
        for (uint32_t r = 0; r < kM; ++r) {
            sums[r] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sq_l1 + fp32_row_off(r) + kSumColumn * 4u);
        }
        cb_pop_front(cb_sq, 1);

        constexpr uint32_t kLeft = kM < 16u ? kM : 16u;  // users in the left faces
        const uint32_t row_l1 = partial_l1 + fp32_row_off(cid);
        noc_async_write(scratch_l1, get_noc_addr(red_x, red_y, row_l1), (kLeft * 4u + 15u) & ~15u);
        if constexpr (kM > 16u) {
            noc_async_write(scratch_l1 + 64u, get_noc_addr(red_x, red_y, row_l1 + 1024u), ((kM - 16u) * 4u + 15u) & ~15u);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_reduce_addr), 1);
        noc_async_atomic_barrier();

        if (cid == 0) {
            // 3. All cores' sums -> mean + eps -> 1 / sqrt
            noc_semaphore_wait(sem_reduce_ptr, kNumCores);
            noc_semaphore_set(sem_reduce_ptr, 0);
            cb_reserve_back(cb_partial, 1);
            cb_push_back(cb_partial, 1);
            cb_wait_front(cb_mean, 1);
            invalidate_l1_cache();
            const uint32_t mean_l1 = get_read_ptr(cb_mean);
            for (uint32_t r = 0; r < kM; ++r) {
                const uint32_t column = (r < 16u ? 0u : 1024u) + (r & 15u) * 4u;
                const uint32_t inv_bits = nemochonk::inv_sqrt_bits(*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mean_l1 + column));
                auto* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_l1 + fp32_row_off(r));
                auto* d1 = d0 + 256;
                for (uint32_t c = 0; c < 16u; ++c) {
                    d0[c] = inv_bits;
                    d1[c] = inv_bits;
                }
            }
            cb_pop_front(cb_mean, 1);

            // Multicast scratch_l1 -> inv_dst_l1 (CB 7) on all kNumCores cores (including self via loopback!)
#if NOC_INDEX == 0
            const uint64_t mcast_inv = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, inv_dst_l1);
            const uint64_t mcast_sem = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, sem_bcast_addr);
#else
            const uint64_t mcast_inv = get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, inv_dst_l1);
            const uint64_t mcast_sem = get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, sem_bcast_addr);
#endif
            const uint32_t mcast_bytes = (kM > 16u) ? kFp32TileBytes : 2048u;
            noc_async_write_multicast_loopback_src(scratch_l1, mcast_inv, mcast_bytes, kNumCores);
            noc_semaphore_set_multicast_loopback_src(sem_one_addr, mcast_sem, kNumCores);
            noc_async_write_barrier();
        }

        // 4. Write output tiles (FP32 or BF16)
        const uint32_t out_cb = (o == 0) ? 24u : 25u;
        cb_wait_front(out_cb, kTilesPerCore);
        const uint32_t out_src = get_read_ptr(out_cb);
        for (uint32_t i = 0; i < kTilesPerCore; ++i) {
            if (o == 0) {
                noc_async_write(out_src + i * kOutTileBytes, get_noc_addr(out0_tile_offset + tile0 + i, o0_acc), kOutTileBytes);
            } else {
                noc_async_write(out_src + i * kOutTileBytes, get_noc_addr(tile0 + i, o1_acc), kOutTileBytes);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(out_cb, kTilesPerCore);
    }

    if constexpr (kDoWrite == 1u) {
        cb_pop_front(16, kTilesPerCore);
        cb_pop_front(17, kTilesPerCore);
        cb_pop_front(18, kTilesPerCore);
    }
}
