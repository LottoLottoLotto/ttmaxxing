// SPDX-License-Identifier: Apache-2.0
// D2: Fused Wide-Residual Write + Read-Mix + Exact FP32 RMSNorm -> BF16 (Writer / BRISC).
// Handles:
//   1. Writing updated S0, S1, S2 back to L1/DRAM when DO_WRITE=1 (overlapped with TRISC mix!)
//   2. Exact IEEE-754 FP32 row sum over 32 cols of cb_sq + 16-core NOC gather to core (0,0)
//   3. Exact IEEE-754 FP32 inv_rms = 1/sqrt(sum * inv_dim + eps) on core (0,0) + NOC multicast to all cores
//   4. Writing BF16 out0 (and optional out1) to L1/DRAM.
#include <cmath>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;

inline uint32_t fp32_row_off(uint32_t r) {
    return (r >= 16u) ? (2048u + (r - 16u) * 64u) : (r * 64u);
}

inline float bits_to_f32(uint32_t b) {
    union { uint32_t u; float f; } x;
    x.u = b;
    return x.f;
}

inline uint32_t f32_to_bits(float f) {
    union { uint32_t u; float f; } x;
    x.f = f;
    return x.u;
}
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
    const float inv_dim = bits_to_f32(get_arg_val<uint32_t>(12));
    const float eps = bits_to_f32(get_arg_val<uint32_t>(13));
    const uint32_t out0_tile_offset = get_arg_val<uint32_t>(14);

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

    // Reserve scratch CBs for partial gather (CB 21: 1 tile) and inv_rms source (CB 22: 1 tile)
    // CB 21 holds: [cid=0..kNumCores-1][r=0..31] -> kNumCores * 128 bytes <= 2048 bytes (fits in 1 tile!)
    cb_reserve_back(21, 1);
    cb_reserve_back(22, 1);
    const uint32_t gather_l1 = get_write_ptr(21);
    const uint32_t inv_src_l1 = get_write_ptr(22);
    const uint32_t inv_dst_l1 = get_write_ptr(7);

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

    // 2. For each output o in 0..kNumOuts-1:
    //    - Sum 32 cols of cb_sq (CB 20) per row r in 0..kM-1 in exact IEEE-754 FP32
    //    - Gather to reducer core (0,0) -> compute exact inv_rms -> multicast to all cores
    //    - Write BF16 output tiles
    for (uint32_t o = 0; o < kNumOuts; ++o) {
        cb_wait_front(20, 1);
        const uint32_t sq_l1 = get_read_ptr(20);
        auto* local_part = reinterpret_cast<volatile float*>(inv_src_l1);  // temp scratch for our kM floats
        for (uint32_t r = 0; r < kM; ++r) {
            const uint32_t off = fp32_row_off(r);
            auto* f0 = reinterpret_cast<volatile float*>(sq_l1 + off);
            auto* f1 = reinterpret_cast<volatile float*>(sq_l1 + off + 1024u);
            float acc = 0.0f;
            for (uint32_t c = 0; c < 16u; ++c) {
                acc += f0[c] + f1[c];
            }
            local_part[r] = acc;
        }
        cb_pop_front(20, 1);

        // Send kM floats (padded to 128B slot per core) to reducer's gather_l1
        const uint32_t slot_off = cid * 128u;
        const uint64_t dst_noc = get_noc_addr(red_x, red_y, gather_l1 + slot_off);
        const uint32_t send_bytes = (kM * 4u + 15u) & ~15u;
        noc_async_write(inv_src_l1, dst_noc, send_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_reduce_addr), 1);
        noc_async_atomic_barrier();

        if (cid == 0) {
            noc_semaphore_wait(sem_reduce_ptr, kNumCores);
            noc_semaphore_set(sem_reduce_ptr, 0);

            // Sum across kNumCores in deterministic ascending core order -> exact IEEE-754 inv_rms!
            for (uint32_t r = 0; r < kM; ++r) {
                float total = 0.0f;
                for (uint32_t c = 0; c < kNumCores; ++c) {
                    auto* slot = reinterpret_cast<volatile float*>(gather_l1 + c * 128u);
                    total += slot[r];
                }
                const float inv_r = 1.0f / sqrtf(total * inv_dim + eps);
                const uint32_t inv_bits = f32_to_bits(inv_r);
                const uint32_t off = fp32_row_off(r);
                auto* d0 = reinterpret_cast<volatile uint32_t*>(inv_src_l1 + off);
                auto* d1 = reinterpret_cast<volatile uint32_t*>(inv_src_l1 + off + 1024u);
                for (uint32_t c = 0; c < 16u; ++c) {
                    d0[c] = inv_bits;
                    d1[c] = inv_bits;
                }
            }

            // Multicast inv_src_l1 -> inv_dst_l1 (CB 7) on all kNumCores cores (including self via loopback!)
#if NOC_INDEX == 0
            const uint64_t mcast_inv = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, inv_dst_l1);
            const uint64_t mcast_sem = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, sem_bcast_addr);
#else
            const uint64_t mcast_inv = get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, inv_dst_l1);
            const uint64_t mcast_sem = get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, sem_bcast_addr);
#endif
            const uint32_t mcast_bytes = (kM > 16u) ? kFp32TileBytes : 2048u;
            noc_async_write_multicast_loopback_src(inv_src_l1, mcast_inv, mcast_bytes, kNumCores);
            noc_semaphore_set_multicast_loopback_src(sem_one_addr, mcast_sem, kNumCores);
            noc_async_write_barrier();
        }

        // Write output tiles (FP32 or BF16)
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
