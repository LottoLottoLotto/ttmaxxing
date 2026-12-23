// SPDX-License-Identifier: Apache-2.0
// LC1 Dual-RISC Multi-Core Speculative-Pivot Top-K Worker Kernel (BRISC + NCRISC, ZERO soft-float, ZERO semaphores).
//
// STAGE == 1: Reads prev_hi from meta_buf[lane_b][3] (conservative lower bound from previous token).
//             In ONE single DRAM pass over tot_sc, builds 1024-bin coarse histogram AND speculatively
//             emits all (pos, ord32) with (ord32 >> 22) >= prev_hi into cand_buf + counts_buf!
// STAGE == 3: Checks hit flag meta_buf[lane_b][2]. If hit == 1 (99%+ of consecutive tokens),
//             IMMEDIATELY RETURNS in ~2 us (ZERO DRAM score reads!). On miss, rescans with exact target_hi.
//
// Exactness on a miss: a worker can have more than kMaxWorkerCand = K scores in or above the coarse bin target_hi. It
// then emits its own best K (larger ord32 >> 6 first, then lower position, the order the coordinator uses). A score that
// is not among them has K better ones in this worker alone, so it cannot be in the global top K. Nothing is dropped
// that could matter, and the result does not depend on the threshold left by the previous step.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kCoarseBins    = 1024;  // 10-bit coarse radix (ord32 >> 22)
constexpr uint32_t kMaxWorkerCand = 2048;

static inline uint32_t f32_bits_to_ord32(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline uint32_t fp32_row_f0_byte_off(uint32_t r) {
    return (((r >= 16u) ? 512u : 0u) + (r & 15u) * 16u) * 4u;
}
static inline uint32_t fp32_row_f1_byte_off(uint32_t r) {
    return (((r >= 16u) ? 768u : 256u) + (r & 15u) * 16u) * 4u;
}
}  // namespace

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t kStage      = get_compile_time_arg_val(0);  // 1 or 3
    constexpr uint32_t kMaxK       = get_compile_time_arg_val(1);  // 2048
    constexpr uint32_t kMaxBlocks  = get_compile_time_arg_val(2);  // physical blocks
    constexpr uint32_t kPtStride   = get_compile_time_arg_val(3);  // blocks per lane
    constexpr uint32_t kMaxS       = get_compile_time_arg_val(4);  // max_seq_len
    constexpr uint32_t kNumWorkers = get_compile_time_arg_val(5);  // total workers per lane
    constexpr bool sc_is_dram      = get_compile_time_arg_val(6) == 1;
    constexpr bool pos_is_dram     = get_compile_time_arg_val(7) == 1;
    constexpr bool pt_is_dram      = get_compile_time_arg_val(8) == 1;
    constexpr bool out1_is_dram    = get_compile_time_arg_val(9) == 1;  // s1: coarse_hist; s3: meta_in
    constexpr bool out2_is_dram    = get_compile_time_arg_val(10) == 1; // s1/s3: cand_buf
    constexpr bool out3_is_dram    = get_compile_time_arg_val(11) == 1; // s1/s3: counts_buf
    constexpr bool meta_is_dram    = get_compile_time_arg_val(12) == 1; // s1: meta_in (prev_hi)

    const uint32_t sc_addr     = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr    = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr     = get_arg_val<uint32_t>(2);
    const uint32_t out1_addr   = get_arg_val<uint32_t>(3);
    const uint32_t out2_addr   = get_arg_val<uint32_t>(4);
    const uint32_t out3_addr   = get_arg_val<uint32_t>(5);
    const uint32_t lane_b      = get_arg_val<uint32_t>(6);
    const uint32_t core_idx    = get_arg_val<uint32_t>(7);
    const uint32_t B_total     = get_arg_val<uint32_t>(8);
    const uint32_t raw_pool_wt = get_arg_val<uint32_t>(9);
    const uint32_t meta_addr   = get_arg_val<uint32_t>(10);

#if defined(COMPILE_FOR_BRISC)
    const uint32_t worker_w  = core_idx * 2u;
    const uint32_t in_base   = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t work_base = get_write_ptr(tt::CBIndex::c_1);
    const uint32_t pt_base   = get_write_ptr(tt::CBIndex::c_2);
    const uint32_t meta_base = get_write_ptr(tt::CBIndex::c_3);
    const uint32_t pair_base = get_write_ptr(tt::CBIndex::c_8);
#else
    const uint32_t worker_w  = core_idx * 2u + 1u;
    const uint32_t in_base   = get_write_ptr(tt::CBIndex::c_4);
    const uint32_t work_base = get_write_ptr(tt::CBIndex::c_5);
    const uint32_t pt_base   = get_write_ptr(tt::CBIndex::c_6);
    const uint32_t meta_base = get_write_ptr(tt::CBIndex::c_7);
    const uint32_t pair_base = get_write_ptr(tt::CBIndex::c_9);
#endif
    if (worker_w >= kNumWorkers) return;

    const uint32_t pool_wt = (raw_pool_wt <= kMaxBlocks * 2u) ? raw_pool_wt : (kMaxBlocks * 2u);

    const auto sc_acc   = TensorAccessor(tensor_accessor::make_interleaved_dspec<sc_is_dram>(),   sc_addr,   kFp32TileBytes);
    const auto pos_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<pos_is_dram>(),  pos_addr,  B_total * 4u);
    const auto pt_acc   = TensorAccessor(tensor_accessor::make_interleaved_dspec<pt_is_dram>(),   pt_addr,   kPtStride * 4u);
    const auto cand_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out2_is_dram>(), out2_addr, kMaxWorkerCand * 8u);
    const auto cnt_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<out3_is_dram>(), out3_addr, 64u);

    noc_async_read(get_noc_addr(0, pos_acc), meta_base, B_total * 4u);
    noc_async_read_barrier();
    const int32_t raw_pos = reinterpret_cast<volatile int32_t*>(meta_base)[lane_b];
    if (raw_pos < 0) return;

    uint32_t cur_len = static_cast<uint32_t>(raw_pos) + 1u;
    if (cur_len > kMaxS) cur_len = kMaxS;
    if (cur_len <= kMaxK) return;

    if constexpr (kStage == 3) {
        const auto m_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out1_is_dram>(), out1_addr, 64u);
        noc_async_read(get_noc_addr(lane_b, m_acc), meta_base + 128u, 64u);
        noc_async_read_barrier();
        const uint32_t hit = reinterpret_cast<volatile uint32_t*>(meta_base + 128u)[2];
        if (hit == 1u) return;  // Speculative pivot HIT in Stage 1 -> ZERO DRAM score reads!
    }

    noc_async_read(get_noc_addr(lane_b, pt_acc), pt_base, kPtStride * 4u);
    if constexpr (kStage == 1) {
        const auto m_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<meta_is_dram>(), meta_addr, 64u);
        noc_async_read(get_noc_addr(lane_b, m_acc), meta_base + 128u, 64u);
    }
    noc_async_read_barrier();
    const uint32_t* pt_arr = reinterpret_cast<const uint32_t*>(pt_base);

    const uint32_t active_wt = (cur_len + 31u) >> 5;
    const uint32_t wt_per_w  = (active_wt + kNumWorkers - 1u) / kNumWorkers;
    const uint32_t wt_beg    = worker_w * wt_per_w;
    uint32_t wt_end          = wt_beg + wt_per_w;
    if (wt_end > active_wt) wt_end = active_wt;

    const uint32_t r = lane_b & 31u;
    const uint32_t f0_off = fp32_row_f0_byte_off(r);
    const uint32_t f1_off = fp32_row_f1_byte_off(r);
    const uint32_t row_id = lane_b * kNumWorkers + worker_w;

    // Calls fn(position, ord32) for every score of this worker, in position order.
    const auto scan = [&](auto&& fn) {
        for (uint32_t wt0 = wt_beg; wt0 < wt_end; wt0 += 16u) {
            const uint32_t batch = (wt0 + 16u <= wt_end) ? 16u : (wt_end - wt0);
            for (uint32_t i = 0; i < batch; ++i) {
                const uint32_t wt = wt0 + i;
                uint32_t log_blk = wt >> 1;
                if (log_blk >= kPtStride) log_blk = kPtStride - 1u;
                uint32_t phys_blk = pt_arr[log_blk];
                if (phys_blk >= kMaxBlocks) phys_blk = 0u;
                uint32_t src_tile = phys_blk * 2u + (wt & 1u);
                if (src_tile >= pool_wt) src_tile = 0u;
                const uint64_t tnoc = get_noc_addr(src_tile, sc_acc);
                noc_async_read(tnoc + f0_off, in_base + i * 128u,       64u);
                noc_async_read(tnoc + f1_off, in_base + i * 128u + 64u, 64u);
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < batch; ++i) {
                const uint32_t col0 = (wt0 + i) * 32u;
                const uint32_t lim  = (col0 + 32u <= cur_len) ? 32u : (cur_len - col0);
                const uint32_t* row = reinterpret_cast<const uint32_t*>(in_base + i * 128u);
                for (uint32_t c = 0; c < lim; ++c) fn(col0 + c, f32_bits_to_ord32(row[c]));
            }
        }
    };

    if constexpr (kStage == 1) {
        const auto hist_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out1_is_dram>(), out1_addr, kCoarseBins * 4u);
        const uint32_t raw_prev_tau = reinterpret_cast<volatile uint32_t*>(meta_base + 128u)[3];
        const bool do_spec = (raw_prev_tau > 0u && raw_prev_tau < (1u << 17));
        const uint32_t prev_tau = do_spec ? raw_prev_tau : (1u << 17);

        uint32_t* coarse = reinterpret_cast<uint32_t*>(work_base);
        for (uint32_t i = 0; i < kCoarseBins; ++i) coarse[i] = 0u;
        uint32_t* pairs = reinterpret_cast<uint32_t*>(pair_base);
        uint32_t n_pairs = 0u;
        uint32_t ovf = 0u;

        scan([&](uint32_t pos, uint32_t ord) {
            coarse[ord >> 22]++;
            if ((ord >> 15) >= prev_tau) {
                if (n_pairs < kMaxWorkerCand) {
                    pairs[n_pairs * 2u]      = pos;
                    pairs[n_pairs * 2u + 1u] = ord;
                    n_pairs++;
                } else {
                    ovf = 1u;
                }
            }
        });
        noc_async_write(work_base, get_noc_addr(row_id, hist_acc), kCoarseBins * 4u);
        if (do_spec && n_pairs > 0u && ovf == 0u) {
            const uint32_t wr_bytes = ((n_pairs * 8u) + 63u) & ~63u;
            noc_async_write(pair_base, get_noc_addr(row_id, cand_acc), wr_bytes);
        }
        volatile uint32_t* cnt_buf = reinterpret_cast<volatile uint32_t*>(meta_base + 192u);
        cnt_buf[0] = n_pairs;
        cnt_buf[1] = ovf;
        noc_async_write(meta_base + 192u, get_noc_addr(row_id, cnt_acc), 64u);
        noc_async_write_barrier();
    } else {
        // STAGE == 3 (fallback on pivot miss only!)
        const uint32_t target_hi = reinterpret_cast<volatile uint32_t*>(meta_base + 128u)[0];
        uint32_t* pairs = reinterpret_cast<uint32_t*>(work_base);
        uint32_t n_pairs = 0u;
        const auto keep = [&](uint32_t pos, uint32_t ord) {
            pairs[n_pairs * 2u]      = pos;
            pairs[n_pairs * 2u + 1u] = ord;
            n_pairs++;
        };
        uint32_t found = 0u;
        scan([&](uint32_t pos, uint32_t ord) {
            if ((ord >> 22) < target_hi) return;
            if (found++ < kMaxWorkerCand) keep(pos, ord);
        });
        if (found > kMaxWorkerCand) {
            // Too many: find the key of the kMaxWorkerCand-th best score, 10 + 8 + 8 bits at a time, and start again.
            uint32_t* hist = pairs;
            uint32_t tau = 0u, left = kMaxWorkerCand;
            for (uint32_t shift = 22u, bits = 10u;; shift -= 8u, bits = 8u) {
                const uint32_t bins = 1u << bits;
                for (uint32_t i = 0; i < bins; ++i) hist[i] = 0u;
                scan([&](uint32_t, uint32_t ord) {
                    if (shift == 22u || (ord >> (shift + bits)) == tau) hist[(ord >> shift) & (bins - 1u)]++;
                });
                uint32_t bin = bins - 1u;
                while (bin > 0u && hist[bin] < left) left -= hist[bin--];
                tau = (tau << bits) | bin;
                if (shift == 6u) break;
            }
            n_pairs = 0u;  // `left` scores with exactly the key tau still fit: the first ones by position
            scan([&](uint32_t pos, uint32_t ord) {
                const uint32_t key = ord >> 6;
                if (key > tau) {
                    keep(pos, ord);
                } else if (key == tau && left > 0u) {
                    keep(pos, ord);
                    left--;
                }
            });
        }

        if (n_pairs > 0u) {
            const uint32_t wr_bytes = ((n_pairs * 8u) + 63u) & ~63u;
            noc_async_write(work_base, get_noc_addr(row_id, cand_acc), wr_bytes);
        }
        volatile uint32_t* cnt_buf = reinterpret_cast<volatile uint32_t*>(meta_base + 192u);
        cnt_buf[0] = n_pairs;
        cnt_buf[1] = 0u;
        noc_async_write(meta_base + 192u, get_noc_addr(row_id, cnt_acc), 64u);
        noc_async_write_barrier();
    }
#endif
}
