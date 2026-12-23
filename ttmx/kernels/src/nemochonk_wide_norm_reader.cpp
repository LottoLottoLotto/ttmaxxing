// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Fused wide-residual write + read-mix + RMSNorm (TTMX_FAST_NORMS), reader. The protocol is described in the writer.
// Supports:
//   DO_WRITE = 0 or 1: if 1, reads delta and scalar (ret0..2, ws0..2) so TRISC updates S0..S2 in-place.
//   NUM_OUTS = 1 or 2: computes out0 (and optional shortcut out1) in a single pass over S0..S2.
//   M = 1..32 rows in a single tile row (bit-exact across M=1, 2, 4).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;

inline uint32_t fp32_row_off(uint32_t r) {
    return (r >= 16u) ? (2048u + (r - 16u) * 64u) : (r * 64u);
}

inline void fill_fp32_tile(uint32_t addr, uint32_t word_bits, uint32_t M) {
    // Only fill rows 0..M-1 (16-col face 0 + face 1 per row) -> 8x faster for M <= 4!
    for (uint32_t r = 0; r < M; ++r) {
        const uint32_t off = fp32_row_off(r);
        auto* p0 = reinterpret_cast<volatile uint32_t*>(addr + off);
        auto* p1 = reinterpret_cast<volatile uint32_t*>(addr + off + 1024u);
        for (uint32_t c = 0; c < 16u; ++c) {
            p0[c] = word_bits;
            p1[c] = word_bits;
        }
    }
}

// Broadcast row 0 of a 32x32 FP32 tile (norm_w) into rows 1..M-1 so M=2/4 match M=1 bit-for-bit.
inline void broadcast_row0_fp32(uint32_t tile_l1, uint32_t M) {
    if (M <= 1u) return;
    auto* s0 = reinterpret_cast<volatile uint32_t*>(tile_l1);
    auto* s1 = reinterpret_cast<volatile uint32_t*>(tile_l1 + 1024u);
    for (uint32_t r = 1u; r < M; ++r) {
        const uint32_t off = fp32_row_off(r);
        auto* d0 = reinterpret_cast<volatile uint32_t*>(tile_l1 + off);
        auto* d1 = reinterpret_cast<volatile uint32_t*>(tile_l1 + off + 1024u);
        for (uint32_t c = 0; c < 16u; ++c) {
            d0[c] = s0[c];
            d1[c] = s1[c];
        }
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kTilesPerCore = get_compile_time_arg_val(0);
    constexpr uint32_t kDoWrite = get_compile_time_arg_val(1);
    constexpr uint32_t kNumOuts = get_compile_time_arg_val(2);
    constexpr uint32_t kM = get_compile_time_arg_val(3);
    constexpr bool s0_dram = get_compile_time_arg_val(4) == 1;
    constexpr bool s1_dram = get_compile_time_arg_val(5) == 1;
    constexpr bool s2_dram = get_compile_time_arg_val(6) == 1;
    constexpr bool delta_dram = get_compile_time_arg_val(7) == 1;
    constexpr bool w0_dram = get_compile_time_arg_val(8) == 1;
    constexpr bool w1_dram = get_compile_time_arg_val(9) == 1;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t s0_addr = get_arg_val<uint32_t>(1);
    const uint32_t s1_addr = get_arg_val<uint32_t>(2);
    const uint32_t s2_addr = get_arg_val<uint32_t>(3);
    const uint32_t delta_addr = get_arg_val<uint32_t>(4);
    const uint32_t w0_addr = get_arg_val<uint32_t>(5);
    const uint32_t w1_addr = get_arg_val<uint32_t>(6);

    // Scalar IEEE-754 FP32 bits
    const uint32_t ret0 = get_arg_val<uint32_t>(7);
    const uint32_t ret1 = get_arg_val<uint32_t>(8);
    const uint32_t ret2 = get_arg_val<uint32_t>(9);
    const uint32_t ws0 = get_arg_val<uint32_t>(10);
    const uint32_t ws1 = get_arg_val<uint32_t>(11);
    const uint32_t ws2 = get_arg_val<uint32_t>(12);
    const uint32_t r0_0 = get_arg_val<uint32_t>(13);
    const uint32_t r0_1 = get_arg_val<uint32_t>(14);
    const uint32_t r0_2 = get_arg_val<uint32_t>(15);
    const uint32_t r1_0 = get_arg_val<uint32_t>(16);
    const uint32_t r1_1 = get_arg_val<uint32_t>(17);
    const uint32_t r1_2 = get_arg_val<uint32_t>(18);

    const uint32_t tile0 = cid * kTilesPerCore;
    const auto s0_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s0_dram>(), s0_addr, kFp32TileBytes);
    const auto s1_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s1_dram>(), s1_addr, kFp32TileBytes);
    const auto s2_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s2_dram>(), s2_addr, kFp32TileBytes);
    const auto d_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<delta_dram>(), delta_addr, kFp32TileBytes);
    const auto w0_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<w0_dram>(), w0_addr, kFp32TileBytes);
    const auto w1_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<w1_dram>(), w1_addr, kFp32TileBytes);

    // 1. Read S0 (CB 0), S1 (CB 1), S2 (CB 2), and optional delta (CB 3)
    cb_reserve_back(0, kTilesPerCore);
    cb_reserve_back(1, kTilesPerCore);
    cb_reserve_back(2, kTilesPerCore);
    const uint32_t p0 = get_write_ptr(0);
    const uint32_t p1 = get_write_ptr(1);
    const uint32_t p2 = get_write_ptr(2);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(tile0 + i, s0_acc), p0 + i * kFp32TileBytes, kFp32TileBytes);
        noc_async_read(get_noc_addr(tile0 + i, s1_acc), p1 + i * kFp32TileBytes, kFp32TileBytes);
        noc_async_read(get_noc_addr(tile0 + i, s2_acc), p2 + i * kFp32TileBytes, kFp32TileBytes);
    }
    if constexpr (kDoWrite == 1u) {
        cb_reserve_back(3, kTilesPerCore);
        const uint32_t pd = get_write_ptr(3);
        for (uint32_t i = 0; i < kTilesPerCore; ++i) {
            noc_async_read(get_noc_addr(tile0 + i, d_acc), pd + i * kFp32TileBytes, kFp32TileBytes);
        }
    }

    // 2. Meanwhile, fill scalar tiles into CB 6:
    //    If kDoWrite: [ret0, ret1, ret2, ws0, ws1, ws2] (6 tiles)
    //    Always:      [r0_0, r0_1, r0_2] (3 tiles)
    //    If kNumOuts==2: [r1_0, r1_1, r1_2] (3 tiles)
    constexpr uint32_t kNumScalars = (kDoWrite ? 6u : 0u) + (kNumOuts == 2u ? 6u : 3u);
    cb_reserve_back(6, kNumScalars);
    uint32_t sc_ptr = get_write_ptr(6);
    if constexpr (kDoWrite == 1u) {
        fill_fp32_tile(sc_ptr, ret0, kM); sc_ptr += kFp32TileBytes;
        fill_fp32_tile(sc_ptr, ret1, kM); sc_ptr += kFp32TileBytes;
        fill_fp32_tile(sc_ptr, ret2, kM); sc_ptr += kFp32TileBytes;
        fill_fp32_tile(sc_ptr, ws0,  kM); sc_ptr += kFp32TileBytes;
        fill_fp32_tile(sc_ptr, ws1,  kM); sc_ptr += kFp32TileBytes;
        fill_fp32_tile(sc_ptr, ws2,  kM); sc_ptr += kFp32TileBytes;
    }
    fill_fp32_tile(sc_ptr, r0_0, kM); sc_ptr += kFp32TileBytes;
    fill_fp32_tile(sc_ptr, r0_1, kM); sc_ptr += kFp32TileBytes;
    fill_fp32_tile(sc_ptr, r0_2, kM); sc_ptr += kFp32TileBytes;
    if constexpr (kNumOuts == 2u) {
        fill_fp32_tile(sc_ptr, r1_0, kM); sc_ptr += kFp32TileBytes;
        fill_fp32_tile(sc_ptr, r1_1, kM); sc_ptr += kFp32TileBytes;
        fill_fp32_tile(sc_ptr, r1_2, kM); sc_ptr += kFp32TileBytes;
    }
    cb_push_back(6, kNumScalars);

    noc_async_read_barrier();
    cb_push_back(0, kTilesPerCore);
    cb_push_back(1, kTilesPerCore);
    cb_push_back(2, kTilesPerCore);
    if constexpr (kDoWrite == 1u) {
        cb_push_back(3, kTilesPerCore);
    }

    // 3. Read norm weights w0 (CB 4) and optional w1 (CB 5) while TRISC computes write + read-mix!
    cb_reserve_back(4, kTilesPerCore);
    const uint32_t pw0 = get_write_ptr(4);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(tile0 + i, w0_acc), pw0 + i * kFp32TileBytes, kFp32TileBytes);
    }
    if constexpr (kNumOuts == 2u) {
        cb_reserve_back(5, kTilesPerCore);
        const uint32_t pw1 = get_write_ptr(5);
        for (uint32_t i = 0; i < kTilesPerCore; ++i) {
            noc_async_read(get_noc_addr(tile0 + i, w1_acc), pw1 + i * kFp32TileBytes, kFp32TileBytes);
        }
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        broadcast_row0_fp32(pw0 + i * kFp32TileBytes, kM);
    }
    cb_push_back(4, kTilesPerCore);
    if constexpr (kNumOuts == 2u) {
        const uint32_t pw1 = get_write_ptr(5);
        for (uint32_t i = 0; i < kTilesPerCore; ++i) {
            broadcast_row0_fp32(pw1 + i * kFp32TileBytes, kM);
        }
        cb_push_back(5, kTilesPerCore);
    }

    // 4. Wait for BRISC multicast of inv_rms for out0 (and out1 if kNumOuts==2)
    const uint32_t sem_bcast_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_bcast_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);

    for (uint32_t o = 0; o < kNumOuts; ++o) {
        cb_reserve_back(7, 1);
        noc_semaphore_wait(sem_bcast_ptr, 1);
        noc_semaphore_set(sem_bcast_ptr, 0);
        cb_push_back(7, 1);
    }
}
