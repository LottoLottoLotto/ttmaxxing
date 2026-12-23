// SPDX-License-Identifier: Apache-2.0
// D4b: 16-Core Exact IEEE-754 FP32 Shard Argmax + min_p Candidate Filter (BRISC-only).
// Pass 1: Scans 65,536 FP32 logits (split evenly over the cores) for M rows (M=1..16),
//         reduces shard-global (max_idx, max_bits) on core 0, computes thresh = max - margin,
//         and broadcasts thresh_key[0..M-1] to all cores.
// Pass 2: Scans 128 tiles/core and collects all (idx, bits) with val >= shard_max - margin
//         (guaranteed superset of global min_p survivors since shard_max <= global_max!).
// Output: [1, 1, M, 256] uint32 ROW_MAJOR L1 (1024 bytes/row):
//   row[0] = shard_max_idx, row[1] = shard_max_bits, row[2] = count (<=126), row[3] = overflow (0/1),
//   row[4 + 2*j] = cand_idx[j], row[4 + 2*j + 1] = cand_bits[j].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kRowU32 = 256;
constexpr uint32_t kRowBytes = kRowU32 * 4;  // 1024 B
constexpr uint32_t kMaxCands = 126;

inline int32_t f32_bits_to_key(uint32_t u) {
    return (u & 0x80000000u) ? static_cast<int32_t>(~u | 0x80000000u) : static_cast<int32_t>(u);
}

inline uint32_t fp32_row_off(uint32_t r) {
    return (r >= 16u) ? (2048u + (r - 16u) * 64u) : (r * 64u);
}

inline uint32_t f32_sub_bits(uint32_t a_bits, uint32_t b_bits) {
    float a, b;
    __builtin_memcpy(&a, &a_bits, 4);
    __builtin_memcpy(&b, &b_bits, 4);
    float c = a - b;
    uint32_t out;
    __builtin_memcpy(&out, &c, 4);
    return out;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kTilesPerCore = get_compile_time_arg_val(0);
    constexpr uint32_t kM = get_compile_time_arg_val(1);
    constexpr uint32_t kNumCores = get_compile_time_arg_val(2);
    constexpr bool lg_dram = get_compile_time_arg_val(3) == 1;
    constexpr bool out_dram = get_compile_time_arg_val(4) == 1;
    constexpr uint32_t kMarginBits = get_compile_time_arg_val(5);
    // Layout of CB 1, from the host: one kSlotBytes slot of (idx, bits) pairs per core, then thresholds.
    constexpr uint32_t kSlotBytes = get_compile_time_arg_val(6);
    constexpr uint32_t kThreshOffset = get_compile_time_arg_val(7);
    constexpr uint32_t kThreshBytes = (kM * 4u + 15u) & ~15u;
    static_assert(kM >= 1u && kM <= 16u && kSlotBytes >= kM * 8u && kThreshOffset >= kNumCores * kSlotBytes);

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t red_x = get_arg_val<uint32_t>(1);
    const uint32_t red_y = get_arg_val<uint32_t>(2);
    const uint32_t lg_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    // Args 5 .. 5 + 2*kNumCores - 1: (noc_x, noc_y) of each worker core (used by cid==0 for broadcast)

    const auto lg_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<lg_dram>(), lg_addr, kFp32TileBytes);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out_dram>(), out_addr, kRowBytes);

    const uint32_t sem0_addr = get_semaphore(0);
    const uint32_t sem1_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem0_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
    volatile tt_l1_ptr uint32_t* sem1_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);

    // CB 0: 2 tiles double-buffer (8 KB)
    // CB 1: gather_l1 for Pass 1, thresh_l1 (64 B), then shard maxima on core 0 (128 B)
    // CB 2: send_l1 (kM * 1024 B)
    // CB 3: cand_gather_l1 on core 0 (kNumCores * kM * 1024 B)
    cb_reserve_back(0, 2);
    cb_reserve_back(1, 1);
    cb_reserve_back(2, 1);
    cb_reserve_back(3, 1);
    const uint32_t buf0 = get_write_ptr(0);
    const uint32_t buf1 = buf0 + kFp32TileBytes;
    const uint32_t gather_l1 = get_write_ptr(1);
    const uint32_t thresh_l1 = gather_l1 + kThreshOffset;
    const uint32_t send_l1 = get_write_ptr(2);
    const uint32_t cand_gather_l1 = get_write_ptr(3);

    int32_t best_key[kM];
    uint32_t best_bits[kM];
    uint32_t best_idx[kM];
    for (uint32_t r = 0; r < kM; ++r) {
        best_key[r] = static_cast<int32_t>(0x80000000u);
        best_bits[r] = 0xFF800000u;
        best_idx[r] = 0u;
    }

    const uint32_t tile0 = cid * kTilesPerCore;
    const uint32_t row_bytes = kM * 64u;

    // --- PASS 1: shard-global argmax ---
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

    auto* sp = reinterpret_cast<volatile uint32_t*>(send_l1);
    for (uint32_t r = 0; r < kM; ++r) {
        sp[2u * r + 0u] = best_idx[r];
        sp[2u * r + 1u] = best_bits[r];
    }
    noc_async_write(send_l1, get_noc_addr(red_x, red_y, gather_l1 + cid * kSlotBytes), (kM * 8u + 31u) & ~31u);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(red_x, red_y, sem0_addr), 1);
    noc_async_atomic_barrier();

    auto* shard_max = reinterpret_cast<volatile uint32_t*>(thresh_l1 + 64u);  // (idx, bits) per row, core 0 only
    if (cid == 0) {
        noc_semaphore_wait(sem0_ptr, kNumCores);
        noc_semaphore_set(sem0_ptr, 0);
        auto* tp = reinterpret_cast<volatile uint32_t*>(thresh_l1);
        for (uint32_t r = 0; r < kM; ++r) {
            int32_t bk = static_cast<int32_t>(0x80000000u);
            uint32_t bb = 0xFF800000u;
            uint32_t bi = 0u;
            for (uint32_t c = 0; c < kNumCores; ++c) {
                auto* slot = reinterpret_cast<volatile uint32_t*>(gather_l1 + c * kSlotBytes);
                const uint32_t idx_c = slot[2u * r + 0u];
                const uint32_t bits_c = slot[2u * r + 1u];
                const int32_t k = f32_bits_to_key(bits_c);
                if (k > bk) { bk = k; bb = bits_c; bi = idx_c; }
            }
            shard_max[2u * r] = bi;
            shard_max[2u * r + 1u] = bb;
            const uint32_t tb = f32_sub_bits(bb, kMarginBits);
            tp[r] = static_cast<uint32_t>(f32_bits_to_key(tb));
        }
        // Broadcast thresh_key[0..kM-1] to all worker cores and release sem1
        for (uint32_t c = 0; c < kNumCores; ++c) {
            const uint32_t wx = get_arg_val<uint32_t>(5u + 2u * c);
            const uint32_t wy = get_arg_val<uint32_t>(5u + 2u * c + 1u);
            if (c != 0) {
                noc_async_write(thresh_l1, get_noc_addr(wx, wy, thresh_l1), kThreshBytes);
            }
        }
        noc_async_write_barrier();
        for (uint32_t c = 0; c < kNumCores; ++c) {
            const uint32_t wx = get_arg_val<uint32_t>(5u + 2u * c);
            const uint32_t wy = get_arg_val<uint32_t>(5u + 2u * c + 1u);
            noc_semaphore_inc(get_noc_addr(wx, wy, sem1_addr), 1);
        }
        noc_async_atomic_barrier();
    }

    noc_semaphore_wait(sem1_ptr, 1);
    noc_semaphore_set(sem1_ptr, 0);

    int32_t thresh_key[kM];
    {
        auto* tp = reinterpret_cast<volatile uint32_t*>(thresh_l1);
        for (uint32_t r = 0; r < kM; ++r) {
            thresh_key[r] = static_cast<int32_t>(tp[r]);
        }
    }

    // --- PASS 2: collect all (idx, bits) with key >= thresh_key[r] ---
    // Counts and overflow flags live in words 2 and 3 of each row's send page.
    for (uint32_t r = 0; r < kM; ++r) {
        auto* dst = reinterpret_cast<volatile uint32_t*>(send_l1 + r * kRowBytes);
        dst[2u] = 0u;
        dst[3u] = 0u;
    }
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
            auto* dst = reinterpret_cast<volatile uint32_t*>(send_l1 + r * kRowBytes);
            const int32_t tk = thresh_key[r];
            uint32_t cnt = dst[2u];
            uint32_t ovf = dst[3u];
            for (uint32_t c = 0; c < 16u; ++c) {
                const uint32_t u = f0[c];
                if (f32_bits_to_key(u) >= tk) {
                    if (cnt < kMaxCands) {
                        dst[4u + 2u * cnt] = col_base + c;
                        dst[4u + 2u * cnt + 1u] = u;
                        ++cnt;
                    } else {
                        ovf = 1u;
                    }
                }
            }
            for (uint32_t c = 0; c < 16u; ++c) {
                const uint32_t u = f1[c];
                if (f32_bits_to_key(u) >= tk) {
                    if (cnt < kMaxCands) {
                        dst[4u + 2u * cnt] = col_base + 16u + c;
                        dst[4u + 2u * cnt + 1u] = u;
                        ++cnt;
                    } else {
                        ovf = 1u;
                    }
                }
            }
            dst[2u] = cnt;
            dst[3u] = ovf;
        }
    }

    for (uint32_t r = 0; r < kM; ++r) {
        auto* dst = reinterpret_cast<volatile uint32_t*>(send_l1 + r * kRowBytes);
        const uint32_t send_bytes = ((16u + dst[2u] * 8u) + 15u) & ~15u;
        noc_async_write(
            send_l1 + r * kRowBytes,
            get_noc_addr(red_x, red_y, cand_gather_l1 + (cid * kM + r) * kRowBytes),
            send_bytes);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(red_x, red_y, sem0_addr), 1);
    noc_async_atomic_barrier();

    if (cid == 0) {
        noc_semaphore_wait(sem0_ptr, kNumCores);
        noc_semaphore_set(sem0_ptr, 0);
        for (uint32_t r = 0; r < kM; ++r) {
            auto* out_p = reinterpret_cast<volatile uint32_t*>(send_l1 + r * kRowBytes);
            uint32_t tot = 0u;
            uint32_t ovf = 0u;
            for (uint32_t c = 0; c < kNumCores; ++c) {
                auto* src = reinterpret_cast<volatile uint32_t*>(cand_gather_l1 + (c * kM + r) * kRowBytes);
                const uint32_t cnt = src[2u];
                ovf |= src[3u];
                for (uint32_t j = 0; j < cnt; ++j) {
                    if (tot < kMaxCands) {
                        out_p[4u + 2u * tot] = src[4u + 2u * j];
                        out_p[4u + 2u * tot + 1u] = src[4u + 2u * j + 1u];
                        ++tot;
                    } else {
                        ovf = 1u;
                    }
                }
            }
            out_p[0u] = shard_max[2u * r];
            out_p[1u] = shard_max[2u * r + 1u];
            out_p[2u] = tot;
            out_p[3u] = ovf;
            noc_async_write(send_l1 + r * kRowBytes, get_noc_addr(r, out_acc), kRowBytes);
        }
        noc_async_write_barrier();
    }
}
