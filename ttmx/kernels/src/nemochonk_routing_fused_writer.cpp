// SPDX-License-Identifier: Apache-2.0
// S6-MoE: Fused Router (gather + exact FP32 top-k + union) + Latent BF16 Writer (BRISC).
// All 8 cores write their 3 BF16 latent tiles to lat_bf16 AND send their 2 tiles of
// scores/keys (for rows 0..M-1) to core 0's L1 scratch (CB 19).
// Core 0 runs exact IEEE-754 route_row_fp32 for each row, builds union selection/weights,
// and writes selection + weights to L1.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;

inline uint32_t f32_order_key(uint32_t bits) {
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t bits;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

template <uint32_t num_experts, uint32_t top_k>
inline void route_row_fp32(
    uint32_t keys_addr,
    uint32_t scores_addr,
    float routed_scale,
    uint32_t* out_ids,
    uint16_t* out_weights) {
    auto* key_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(keys_addr);
    auto* score_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scores_addr);

    uint32_t best_key[top_k];
    uint32_t best_id[top_k];
    uint32_t count = 0;
    uint32_t threshold = 0;

    for (uint32_t e = 0; e < num_experts; ++e) {
        const uint32_t key = f32_order_key(key_words[e]);
        if (count == top_k && key <= threshold) {
            continue;
        }
        uint32_t pos = count < top_k ? count++ : top_k - 1;
        while (pos > 0 && best_key[pos - 1] < key) {
            best_key[pos] = best_key[pos - 1];
            best_id[pos] = best_id[pos - 1];
            --pos;
        }
        best_key[pos] = key;
        best_id[pos] = e;
        threshold = best_key[top_k - 1];
    }

    float sel_scores[top_k];
    float total = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        uint32_t sb = score_words[best_id[k]];
        float sv;
        __builtin_memcpy(&sv, &sb, sizeof(sv));
        sel_scores[k] = sv;
        total += sv;
    }
    const float inv_total = routed_scale / total;

    for (uint32_t k = 0; k < top_k; ++k) {
        const uint16_t w_bf16 = f32_to_bf16_rne(sel_scores[k] * inv_total);
        const uint32_t eid = best_id[k];
        uint32_t pos = k;
        while (pos > 0 && out_ids[pos - 1] > eid) {
            out_ids[pos] = out_ids[pos - 1];
            out_weights[pos] = out_weights[pos - 1];
            --pos;
        }
        out_ids[pos] = eid;
        out_weights[pos] = w_bf16;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kExperts = get_compile_time_arg_val(0);          // 512
    constexpr uint32_t kTopK = get_compile_time_arg_val(1);             // 10
    constexpr uint32_t kRows = get_compile_time_arg_val(2);             // 1, 2, 4
    constexpr uint32_t kWidth = get_compile_time_arg_val(3);            // 32, 64
    constexpr uint32_t kScaleBits = get_compile_time_arg_val(4);
    constexpr uint32_t kNumCores = get_compile_time_arg_val(5);         // 8
    constexpr uint32_t kGateTilesPerCore = get_compile_time_arg_val(6); // 2
    constexpr uint32_t kLatTilesPerCore = get_compile_time_arg_val(7);  // 3
    constexpr bool lat_dram = get_compile_time_arg_val(8) == 1;
    constexpr auto sel_args = TensorAccessorArgs<9>();
    constexpr auto wt_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();

    constexpr uint32_t kRowFp32Bytes = ((kExperts + 31) / 32) * 128;  // 2048 B
    constexpr uint32_t kKeysOff = 0;
    constexpr uint32_t kScoresOff = kRowFp32Bytes;
    constexpr uint32_t kRecSelfOff = 2 * kRowFp32Bytes;
    constexpr uint32_t kRecordsOff = kRecSelfOff + 128;
    constexpr uint32_t kIdsOff = kRecordsOff + kRows * 128;
    constexpr uint32_t kWeightsOff = kIdsOff + kWidth * 2;
    constexpr uint32_t kPosOff = kWeightsOff + kRows * kWidth * 2;

    float routed_scale;
    __builtin_memcpy(&routed_scale, &kScaleBits, sizeof(routed_scale));

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t merge_x = get_arg_val<uint32_t>(1);
    const uint32_t merge_y = get_arg_val<uint32_t>(2);
    const uint32_t sel_addr = get_arg_val<uint32_t>(3);
    const uint32_t wt_addr = get_arg_val<uint32_t>(4);
    const uint32_t lat_addr = get_arg_val<uint32_t>(5);
    uint32_t row_x[kRows], row_y[kRows];
    for (uint32_t r = 0; r < kRows; ++r) {
        row_x[r] = get_arg_val<uint32_t>(6 + 2 * r);
        row_y[r] = get_arg_val<uint32_t>(6 + 2 * r + 1);
    }

    const uint32_t scratch = get_write_ptr(19);
    const auto lat_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<lat_dram>(), lat_addr, kBf16TileBytes);

    // 1. Wait for scores (CB 16) and keys (CB 17) from TRISC, send row r's slice directly to core r!
    cb_wait_front(16, kGateTilesPerCore);
    cb_wait_front(17, kGateTilesPerCore);
    const uint32_t sc_l1 = get_read_ptr(16);
    const uint32_t ky_l1 = get_read_ptr(17);
    const uint32_t g0 = cid * kGateTilesPerCore;
    for (uint32_t r = 0; r < kRows; ++r) {
        const uint32_t row_off = r * 64;
        const uint32_t rx = row_x[r], ry = row_y[r];
        for (uint32_t i = 0; i < kGateTilesPerCore; ++i) {
            const uint32_t t = g0 + i;
            const uint32_t ky_tile = ky_l1 + i * kFp32TileBytes;
            const uint32_t sc_tile = sc_l1 + i * kFp32TileBytes;
            const uint32_t dst_ky = scratch + kKeysOff + t * 128;
            const uint32_t dst_sc = scratch + kScoresOff + t * 128;
            noc_async_write(ky_tile + row_off, get_noc_addr(rx, ry, dst_ky), 64);
            noc_async_write(ky_tile + 1024 + row_off, get_noc_addr(rx, ry, dst_ky + 64), 64);
            noc_async_write(sc_tile + row_off, get_noc_addr(rx, ry, dst_sc), 64);
            noc_async_write(sc_tile + 1024 + row_off, get_noc_addr(rx, ry, dst_sc + 64), 64);
        }
    }
    noc_async_write_barrier();
    for (uint32_t r = 0; r < kRows; ++r) {
        noc_semaphore_inc(get_noc_addr(row_x[r], row_y[r], get_semaphore(0)), 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(16, kGateTilesPerCore);
    cb_pop_front(17, kGateTilesPerCore);

    // 2. Write our 3 BF16 latent tiles (overlaps with parallel routing!)
    cb_wait_front(18, kLatTilesPerCore);
    const uint32_t lat_l1 = get_read_ptr(18);
    const uint32_t l0 = cid * kLatTilesPerCore;
    for (uint32_t j = 0; j < kLatTilesPerCore; ++j) {
        noc_async_write(lat_l1 + j * kBf16TileBytes, get_noc_addr(l0 + j, lat_acc), kBf16TileBytes);
    }

    // 3. Parallel per-row routing on cores 0..kRows-1, then merge on core 0!
    if (cid < kRows) {
        auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(arrived, kNumCores);
        noc_semaphore_set(arrived, 0);

        uint32_t ids[kTopK];
        uint16_t wts[kTopK];
        route_row_fp32<kExperts, kTopK>(scratch + kKeysOff, scratch + kScoresOff, routed_scale, ids, wts);

        if constexpr (kRows == 1) {
            constexpr uint32_t clear_bytes = (kRows + 1) * kWidth * 2;
            for (uint32_t off = 0; off < clear_bytes; off += MEM_ZEROS_SIZE) {
                const uint32_t bytes = clear_bytes - off < MEM_ZEROS_SIZE ? clear_bytes - off : MEM_ZEROS_SIZE;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), scratch + kIdsOff + off, bytes);
            }
            noc_async_read_barrier();
            auto* union_ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + kIdsOff);
            auto* union_weights = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + kWeightsOff);
            const auto selection = TensorAccessor(sel_args, sel_addr, kWidth * 2);
            const auto routing = TensorAccessor(wt_args, wt_addr, kWidth * 2);
            for (uint32_t k = 0; k < kTopK; ++k) {
                union_ids[k] = static_cast<uint16_t>(ids[k]);
                union_weights[k] = wts[k];
            }
            union_ids[kWidth - 1] = static_cast<uint16_t>(kTopK);
            noc_async_write(scratch + kIdsOff, get_noc_addr(0, selection), kWidth * 2);
            noc_async_write(scratch + kWeightsOff, get_noc_addr(0, routing), kWidth * 2);
        } else {
            // Pack record and send to core 0
            auto* rec_vals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + kRecSelfOff);
            for (uint32_t k = 0; k < kTopK; ++k) {
                rec_vals[k] = (static_cast<uint32_t>(wts[k]) << 16) | ids[k];
            }
            constexpr uint32_t rec_bytes = ((kTopK * 4) + 15u) & ~15u;
            noc_async_write(scratch + kRecSelfOff, get_noc_addr(merge_x, merge_y, scratch + kRecordsOff + cid * 128), rec_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(merge_x, merge_y, get_semaphore(1)), 1);
            noc_async_atomic_barrier();

            if (cid == 0) {
                auto* merged_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
                noc_semaphore_wait(merged_arr, kRows);
                noc_semaphore_set(merged_arr, 0);

                constexpr uint32_t clear_bytes = (kRows + 1) * kWidth * 2;
                for (uint32_t off = 0; off < clear_bytes; off += MEM_ZEROS_SIZE) {
                    const uint32_t bytes = clear_bytes - off < MEM_ZEROS_SIZE ? clear_bytes - off : MEM_ZEROS_SIZE;
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), scratch + kIdsOff + off, bytes);
                }
                noc_async_read_barrier();

                auto* records = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + kRecordsOff);
                auto* union_ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + kIdsOff);
                auto* union_weights = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + kWeightsOff);
                auto* position = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scratch + kPosOff);

                constexpr uint32_t bit_words = (kExperts + 31) / 32;
                uint32_t present[bit_words] = {};
                for (uint32_t r = 0; r < kRows; ++r) {
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        const uint32_t id = records[r * 32 + k] & 0xffffu;
                        present[id / 32] |= 1u << (id % 32);
                    }
                }
                uint32_t count = 0;
                for (uint32_t word = 0; word < bit_words; ++word) {
                    for (uint32_t bits = present[word], id = word * 32; bits; bits >>= 1, ++id) {
                        if (bits & 1u) {
                            position[id] = static_cast<uint8_t>(count);
                            union_ids[count++] = static_cast<uint16_t>(id);
                        }
                    }
                }
                for (uint32_t r = 0; r < kRows; ++r) {
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        const uint32_t rec = records[r * 32 + k];
                        union_weights[r * kWidth + position[rec & 0xffffu]] = static_cast<uint16_t>(rec >> 16);
                    }
                }
                union_ids[kWidth - 1] = static_cast<uint16_t>(count);
                const auto selection = TensorAccessor(sel_args, sel_addr, kWidth * 2);
                const auto routing = TensorAccessor(wt_args, wt_addr, kWidth * 2);
                noc_async_write(scratch + kIdsOff, get_noc_addr(0, selection), kWidth * 2);
                for (uint32_t r = 0; r < kRows; ++r) {
                    noc_async_write(scratch + kWeightsOff + r * kWidth * 2, get_noc_addr(r, routing), kWidth * 2);
                }
            }
        }
    }

    noc_async_write_barrier();
    cb_pop_front(18, kLatTilesPerCore);
}
