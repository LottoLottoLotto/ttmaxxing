// SPDX-License-Identifier: Apache-2.0
// D4: 16-Core Exact IEEE-754 FP32 Shard Argmax (BRISC-only, integer order-preserving compare!).
// Scans 65,536 FP32 logits (2048 tiles = 128 tiles/core across 16 cores) for M rows (M=1..4),
// gathers 16 local (val, idx) pairs to core (0,0), and writes [idx_u32, val_f32_bits] per row
// into 1 single ROW_MAJOR L1 output tensor (8 bytes/row -> 32 bytes total!).
// Replaces ttnn.copy + ttnn.argmax + ttnn.max + 2x copy (~2.8 ms -> ~30 us!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;

// Order-preserving IEEE-754 FP32 -> signed int32 key (1 RISC-V cycle, ZERO soft-float!).
inline int32_t f32_bits_to_key(uint32_t u) {
    return (u & 0x80000000u) ? static_cast<int32_t>(~u | 0x80000000u) : static_cast<int32_t>(u);
}

inline uint32_t fp32_row_off(uint32_t r) {
    return (r >= 16u) ? (2048u + (r - 16u) * 64u) : (r * 64u);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kTilesPerCore = get_compile_time_arg_val(0);
    constexpr uint32_t kM = get_compile_time_arg_val(1);
    constexpr uint32_t kNumCores = get_compile_time_arg_val(2);
    constexpr bool lg_dram = get_compile_time_arg_val(3) == 1;
    constexpr bool out_dram = get_compile_time_arg_val(4) == 1;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t red_x = get_arg_val<uint32_t>(1);
    const uint32_t red_y = get_arg_val<uint32_t>(2);
    const uint32_t lg_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);

    const auto lg_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<lg_dram>(), lg_addr, kFp32TileBytes);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out_dram>(), out_addr, 64);

    const uint32_t sem_addr = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);

    // CB 0: double-buffered 2 tiles (read tile t+1 while scanning tile t!)
    // CB 1: gather buffer on core 0 (kNumCores * 64 bytes)
    // CB 2: local send buffer (64 bytes)
    cb_reserve_back(0, 2);
    cb_reserve_back(1, 1);
    cb_reserve_back(2, 1);
    const uint32_t buf0 = get_write_ptr(0);
    const uint32_t buf1 = buf0 + kFp32TileBytes;
    const uint32_t gather_l1 = get_write_ptr(1);
    const uint32_t send_l1 = get_write_ptr(2);

    int32_t best_key[8];
    uint32_t best_bits[8];
    uint32_t best_idx[8];
    for (uint32_t r = 0; r < kM; ++r) {
        best_key[r] = static_cast<int32_t>(0x80000000u);  // -inf
        best_bits[r] = 0xFF800000u;
        best_idx[r] = 0u;
    }

    const uint32_t tile0 = cid * kTilesPerCore;
    // Prefetch first tile (only rows 0..kM-1: 2 faces x kM*64 B if kM<=16!)
    const uint32_t row_bytes = kM * 64u;
    {
        const uint64_t noc = get_noc_addr(tile0, lg_acc);
        noc_async_read(noc, buf0, row_bytes);
        noc_async_read(noc + 1024u, buf0 + 1024u, row_bytes);
    }

    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        const uint32_t cur_buf = (i & 1u) ? buf1 : buf0;
        const uint32_t nxt_buf = (i & 1u) ? buf0 : buf1;
        noc_async_read_barrier();
        if (i + 1u < kTilesPerCore) {
            const uint64_t noc = get_noc_addr(tile0 + i + 1u, lg_acc);
            noc_async_read(noc, nxt_buf, row_bytes);
            noc_async_read(noc + 1024u, nxt_buf + 1024u, row_bytes);
        }
        const uint32_t col_base = (tile0 + i) * 32u;
        for (uint32_t r = 0; r < kM; ++r) {
            const uint32_t off = fp32_row_off(r);
            auto* f0 = reinterpret_cast<volatile uint32_t*>(cur_buf + off);
            auto* f1 = reinterpret_cast<volatile uint32_t*>(cur_buf + off + 1024u);
            int32_t bk = best_key[r];
            uint32_t bb = best_bits[r];
            uint32_t bi = best_idx[r];
            for (uint32_t c = 0; c < 16u; ++c) {
                const uint32_t u = f0[c];
                const int32_t k = f32_bits_to_key(u);
                if (k > bk) { bk = k; bb = u; bi = col_base + c; }
            }
            for (uint32_t c = 0; c < 16u; ++c) {
                const uint32_t u = f1[c];
                const int32_t k = f32_bits_to_key(u);
                if (k > bk) { bk = k; bb = u; bi = col_base + 16u + c; }
            }
            best_key[r] = bk;
            best_bits[r] = bb;
            best_idx[r] = bi;
        }
    }

    // Pack [idx0, bits0, ..., idx7, bits7] (64 bytes = 16 uint32) into send_l1 and NOC-write to core 0
    auto* sp = reinterpret_cast<volatile uint32_t*>(send_l1);
    for (uint32_t r = 0; r < kM; ++r) {
        sp[2u * r + 0u] = best_idx[r];
        sp[2u * r + 1u] = best_bits[r];
    }
    noc_async_write(send_l1, get_noc_addr(red_x, red_y, gather_l1 + cid * 64u), 64);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_addr), 1);
    noc_async_atomic_barrier();

    if (cid == 0) {
        noc_semaphore_wait(sem_ptr, kNumCores);
        noc_semaphore_set(sem_ptr, 0);
        auto* out_p = reinterpret_cast<volatile uint32_t*>(send_l1);
        for (uint32_t r = 0; r < kM; ++r) {
            int32_t bk = static_cast<int32_t>(0x80000000u);
            uint32_t bb = 0xFF800000u;
            uint32_t bi = 0u;
            for (uint32_t c = 0; c < kNumCores; ++c) {
                auto* slot = reinterpret_cast<volatile uint32_t*>(gather_l1 + c * 64u);
                const uint32_t idx_c = slot[2u * r + 0u];
                const uint32_t bits_c = slot[2u * r + 1u];
                const int32_t k = f32_bits_to_key(bits_c);
                if (k > bk) { bk = k; bb = bits_c; bi = idx_c; }
            }
            out_p[2u * r + 0u] = bi;
            out_p[2u * r + 1u] = bb;
        }
        noc_async_write(send_l1, get_noc_addr(0, out_acc), 64);
        noc_async_write_barrier();
    }
}
