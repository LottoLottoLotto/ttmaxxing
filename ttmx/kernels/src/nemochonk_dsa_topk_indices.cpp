// SPDX-License-Identifier: Apache-2.0
// LC1 1-Core-Per-Lane Pipelined Top-K Coordinator Kernel (BRISC-only, ZERO soft-float, ZERO semaphores).
//
// STAGE == 2: Pipelined 4x read of N_w worker 1024-bin (10-bit) coarse histograms -> target_hi & rem_k.
// STAGE == 4: Pipelined 4x read of N_w worker candidate lists into 64B-aligned staging, resolves
//             exact 26-bit FP32 threshold (10-bit + 8-bit + 8-bit) in L1, writes strictly ascending top-K.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kCoarseBins    = 1024;  // 10-bit coarse radix (ord32 >> 22)
constexpr uint32_t kMaxWorkerCand = 2048;
constexpr uint32_t kMaxTotalCand  = 32768;
}  // namespace

void kernel_main() {
    constexpr uint32_t kStage      = get_compile_time_arg_val(0);  // 2 or 4
    constexpr uint32_t kMaxK       = get_compile_time_arg_val(1);  // 2048
    constexpr uint32_t kMaxS       = get_compile_time_arg_val(2);  // max_seq_len
    constexpr uint32_t kNumWorkers = get_compile_time_arg_val(3);
    constexpr bool pos_is_dram     = get_compile_time_arg_val(4) == 1;
    constexpr bool in1_is_dram     = get_compile_time_arg_val(5) == 1;
    constexpr bool in2_is_dram     = get_compile_time_arg_val(6) == 1;
    constexpr bool in3_is_dram     = get_compile_time_arg_val(7) == 1;
    constexpr bool idx_is_dram     = get_compile_time_arg_val(8) == 1;
    constexpr bool len_is_dram     = get_compile_time_arg_val(9) == 1;

    const uint32_t pos_addr  = get_arg_val<uint32_t>(0);
    const uint32_t in1_addr  = get_arg_val<uint32_t>(1);
    const uint32_t in2_addr  = get_arg_val<uint32_t>(2);
    const uint32_t in3_addr  = get_arg_val<uint32_t>(3);
    const uint32_t idx_addr  = get_arg_val<uint32_t>(4);
    const uint32_t len_addr  = get_arg_val<uint32_t>(5);
    const uint32_t lane_b    = get_arg_val<uint32_t>(6);
    const uint32_t raw_K     = get_arg_val<uint32_t>(7);
    const uint32_t B_total   = get_arg_val<uint32_t>(8);

    const uint32_t K = (raw_K <= kMaxK) ? raw_K : kMaxK;
    const auto pos_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<pos_is_dram>(), pos_addr, B_total * 4u);

    const uint32_t meta_base = get_write_ptr(tt::CBIndex::c_0);
    noc_async_read(get_noc_addr(0, pos_acc), meta_base, B_total * 4u);
    noc_async_read_barrier();
    const int32_t raw_pos = reinterpret_cast<volatile int32_t*>(meta_base)[lane_b];

    if constexpr (kStage == 2) {
        if (raw_pos < 0) return;
        uint32_t cur_len = static_cast<uint32_t>(raw_pos) + 1u;
        if (cur_len > kMaxS) cur_len = kMaxS;
        if (cur_len <= K) return;

        const auto hist_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<in1_is_dram>(), in1_addr, kCoarseBins * 4u);
        const auto mout_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<in2_is_dram>(), in2_addr, 64u);

        // c_1: 5 x 4 KB = 20 KB (coarse_sum[1024] + 4 pipelined worker hists[4 x 1024])
        const uint32_t sum_base = get_write_ptr(tt::CBIndex::c_1);
        const uint32_t tmp_base = sum_base + kCoarseBins * 4u;
        uint32_t* coarse = reinterpret_cast<uint32_t*>(sum_base);
        for (uint32_t i = 0; i < kCoarseBins; ++i) coarse[i] = 0u;

        for (uint32_t w0 = 0; w0 < kNumWorkers; w0 += 4u) {
            const uint32_t batch = (w0 + 4u <= kNumWorkers) ? 4u : (kNumWorkers - w0);
            for (uint32_t b = 0; b < batch; ++b) {
                noc_async_read(get_noc_addr(lane_b * kNumWorkers + w0 + b, hist_acc),
                               tmp_base + b * kCoarseBins * 4u, kCoarseBins * 4u);
            }
            noc_async_read_barrier();
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t* tmp = reinterpret_cast<const uint32_t*>(tmp_base + b * kCoarseBins * 4u);
                for (uint32_t i = 0; i < kCoarseBins; ++i) coarse[i] += tmp[i];
            }
        }

        uint32_t target_hi = 0u;
        uint32_t rem_k = K;
        uint32_t acc = 0u;
        for (int b = static_cast<int>(kCoarseBins) - 1; b >= 0; --b) {
            const uint32_t cnt = coarse[b];
            if (acc + cnt >= K) {
                target_hi = static_cast<uint32_t>(b);
                rem_k = K - acc;
                break;
            }
            acc += cnt;
        }
        volatile uint32_t* mout = reinterpret_cast<volatile uint32_t*>(meta_base + 128u);
        mout[0] = target_hi;
        mout[1] = rem_k;
        mout[2] = acc;
        noc_async_write(meta_base + 128u, get_noc_addr(lane_b, mout_acc), 64u);
        noc_async_write_barrier();
    } else {
        const auto idx_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<idx_is_dram>(), idx_addr, kMaxK * 4u);
        const auto len_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<len_is_dram>(), len_addr, 64u);

        const uint32_t out_base = get_write_ptr(tt::CBIndex::c_1);
        uint32_t* out_idx = reinterpret_cast<uint32_t*>(out_base);
        uint32_t k_eff = 0u;

        if (raw_pos >= 0) {
            uint32_t cur_len = static_cast<uint32_t>(raw_pos) + 1u;
            if (cur_len > kMaxS) cur_len = kMaxS;

            if (cur_len <= K) {
                for (uint32_t j = 0; j < cur_len; ++j) out_idx[j] = j;
                k_eff = cur_len;
            } else {
                const auto meta_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<in1_is_dram>(), in1_addr, 64u);
                const auto cand_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<in2_is_dram>(), in2_addr, kMaxWorkerCand * 8u);
                const auto cnt_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<in3_is_dram>(), in3_addr, 64u);

                const uint32_t pairs_base = get_write_ptr(tt::CBIndex::c_2);  // kMaxTotalCand x 8 B = 256 KB
                const uint32_t stg_base   = get_write_ptr(tt::CBIndex::c_3);  // 4 x kMaxWorkerCand x 8 B = 64 KB
                const uint32_t hist_base  = get_write_ptr(tt::CBIndex::c_4);  // 512 x 4 B = 2 KB

                noc_async_read(get_noc_addr(lane_b, meta_acc), meta_base + 128u, 64u);
                for (uint32_t w = 0; w < kNumWorkers; ++w) {
                    noc_async_read(get_noc_addr(lane_b * kNumWorkers + w, cnt_acc),
                                   meta_base + 192u + w * 64u, 64u);
                }
                noc_async_read_barrier();
                const uint32_t target_hi = reinterpret_cast<volatile uint32_t*>(meta_base + 128u)[0];
                const uint32_t rem_k     = reinterpret_cast<volatile uint32_t*>(meta_base + 128u)[1];

                // Pipelined 4-worker reads into 64B-aligned staging, then compact into pairs_base!
                uint32_t* pairs = reinterpret_cast<uint32_t*>(pairs_base);
                uint32_t total_pairs = 0u;
                for (uint32_t w0 = 0; w0 < kNumWorkers && total_pairs < kMaxTotalCand; w0 += 4u) {
                    const uint32_t batch = (w0 + 4u <= kNumWorkers) ? 4u : (kNumWorkers - w0);
                    uint32_t nws[4];
                    uint32_t any_rd = 0u;
                    for (uint32_t b = 0; b < batch; ++b) {
                        uint32_t nw = reinterpret_cast<volatile uint32_t*>(meta_base + 192u + (w0 + b) * 64u)[0];
                        if (nw > kMaxWorkerCand) nw = kMaxWorkerCand;
                        nws[b] = nw;
                        if (nw > 0u) {
                            const uint32_t rd_bytes = ((nw * 8u) + 63u) & ~63u;
                            noc_async_read(get_noc_addr(lane_b * kNumWorkers + w0 + b, cand_acc),
                                           stg_base + b * kMaxWorkerCand * 8u, rd_bytes);
                            any_rd = 1u;
                        }
                    }
                    if (any_rd) noc_async_read_barrier();
                    for (uint32_t b = 0; b < batch && total_pairs < kMaxTotalCand; ++b) {
                        const uint32_t nw = nws[b];
                        if (nw == 0u) continue;
                        const uint32_t* stg = reinterpret_cast<const uint32_t*>(stg_base + b * kMaxWorkerCand * 8u);
                        const uint32_t copy_n = (total_pairs + nw <= kMaxTotalCand) ? nw : (kMaxTotalCand - total_pairs);
                        for (uint32_t i = 0; i < copy_n * 2u; ++i) {
                            pairs[total_pairs * 2u + i] = stg[i];
                        }
                        total_pairs += copy_n;
                    }
                }

                uint32_t* fine2 = reinterpret_cast<uint32_t*>(hist_base);
                uint32_t* fine3 = fine2 + 256u;
                for (uint32_t i = 0; i < 256u; ++i) {
                    fine2[i] = 0u;
                    fine3[i] = 0u;
                }

                // Pass A in L1: 8-bit fine histogram on bits [21:14] for (ord >> 22) == target_hi
                for (uint32_t i = 0; i < total_pairs; ++i) {
                    const uint32_t ord = pairs[i * 2u + 1u];
                    if ((ord >> 22) == target_hi) {
                        fine2[(ord >> 14) & 0xFFu]++;
                    }
                }
                uint32_t target_lo = 0u;
                uint32_t rem_k2 = rem_k;
                {
                    uint32_t acc = 0u;
                    for (int lo = 255; lo >= 0; --lo) {
                        const uint32_t cnt = fine2[lo];
                        if (acc + cnt >= rem_k) {
                            target_lo = static_cast<uint32_t>(lo);
                            rem_k2 = rem_k - acc;
                            break;
                        }
                        acc += cnt;
                    }
                }
                const uint32_t tau18 = (target_hi << 8) | target_lo;

                // Pass B in L1: 8-bit fine histogram on bits [13:6] for (ord >> 14) == tau18 (26-bit FP32 precision!)
                for (uint32_t i = 0; i < total_pairs; ++i) {
                    const uint32_t ord = pairs[i * 2u + 1u];
                    if ((ord >> 14) == tau18) {
                        fine3[(ord >> 6) & 0xFFu]++;
                    }
                }
                uint32_t target_b3 = 0u;
                uint32_t tie_budget = rem_k2;
                {
                    uint32_t acc = 0u;
                    for (int b3 = 255; b3 >= 0; --b3) {
                        const uint32_t cnt = fine3[b3];
                        if (acc + cnt >= rem_k2) {
                            target_b3 = static_cast<uint32_t>(b3);
                            tie_budget = rem_k2 - acc;
                            break;
                        }
                        acc += cnt;
                    }
                }
                const uint32_t tau26 = (tau18 << 8) | target_b3;

                // Pass C in L1: left-to-right emit -> strictly ascending pos!
                uint32_t emitted = 0u;
                uint32_t ties_left = tie_budget;
                for (uint32_t i = 0; i < total_pairs && emitted < K; ++i) {
                    const uint32_t o26 = pairs[i * 2u + 1u] >> 6;
                    if (o26 > tau26) {
                        out_idx[emitted++] = pairs[i * 2u];
                    } else if (o26 == tau26 && ties_left > 0u) {
                        out_idx[emitted++] = pairs[i * 2u];
                        ties_left--;
                    }
                }
                k_eff = emitted;
            }
        }

        if (k_eff > 0u) {
            noc_async_write(out_base, get_noc_addr(lane_b, idx_acc), k_eff * 4u);
        }
        volatile uint32_t* len_buf = reinterpret_cast<volatile uint32_t*>(meta_base + 64u);
        len_buf[0] = k_eff;
        noc_async_write(meta_base + 64u, get_noc_addr(lane_b, len_acc), 64u);
        noc_async_write_barrier();
    }
}
