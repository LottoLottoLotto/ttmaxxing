// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// NemoChonk on-device score-space sigmoid + bias top-k routing (1/2/4/8/16 rows).
// Inputs (interleaved L1 FP32 tiles [1, 1, rows, E]):
//   keys   = sigmoid(logits_fp32) + router_biases_fp32
//   scores = sigmoid(logits_fp32)
// Outputs (interleaved L1 ROW_MAJOR):
//   selection [1, 1, 1, width]    UINT16: ascending union of expert IDs, selection[width-1] = count
//   weights   [1, 1, rows, width] BF16:   per-row normalized weights * routed_scale (0 if unselected)
//
// Exact IEEE-754 FP32 ordering via integer bit-order (ties keep lower expert ID, matching torch.topk).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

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

    // Sort ascending by expert id (insertion sort, top_k <= 31).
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
    constexpr uint32_t experts = get_compile_time_arg_val(0);
    constexpr uint32_t top_k = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t width = get_compile_time_arg_val(3);
    constexpr uint32_t routed_scale_bits = get_compile_time_arg_val(4);
    constexpr auto keys_args = TensorAccessorArgs<5>();
    constexpr auto scores_args = TensorAccessorArgs<keys_args.next_compile_time_args_offset()>();
    constexpr auto selection_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto weights_args = TensorAccessorArgs<selection_args.next_compile_time_args_offset()>();

    static_assert(rows >= 1 && rows <= 16);
    static_assert(top_k >= 1 && top_k < 32);
    static_assert(experts % 32 == 0 || experts == 16);
    static_assert(width > rows * top_k && width % 32 == 0);

    constexpr uint32_t tiles = (experts + 31) / 32;
    constexpr uint32_t fp32_tile_bytes = 4096;
    constexpr uint32_t row_fp32_bytes = tiles * 128;  // 32 floats per tile = 128 B
    constexpr uint32_t record_stride = 128;           // up to 32 x 4B entries per row (16B aligned)

    // Scratch layout (same on every worker core):
    //   [0, row_fp32_bytes)                      : this row's keys (FP32)
    //   [row_fp32_bytes, 2*row_fp32_bytes)       : this row's scores (FP32)
    //   [rec_self_off, rec_self_off + 128)       : this row's packed (weight_bf16<<16 | id) record
    //   [records_off, records_off + rows*128)    : merge core's record inbox
    //   [ids_off, ids_off + width*2)             : union selection ids (UINT16)
    //   [weights_off, weights_off + rows*width*2): per-row union weights (BF16)
    //   [pos_off, pos_off + experts_aligned)     : expert_id -> union_pos (UINT8)
    constexpr uint32_t scores_off = row_fp32_bytes;
    constexpr uint32_t rec_self_off = 2 * row_fp32_bytes;
    constexpr uint32_t records_off = rec_self_off + record_stride;
    constexpr uint32_t ids_off = records_off + rows * record_stride;
    constexpr uint32_t weights_off = ids_off + width * 2;
    constexpr uint32_t pos_off = weights_off + rows * width * 2;

    float routed_scale;
    __builtin_memcpy(&routed_scale, &routed_scale_bits, sizeof(routed_scale));

    const uint32_t base = get_write_ptr(0);
    const auto keys = TensorAccessor(keys_args, get_arg_val<uint32_t>(0), fp32_tile_bytes);
    const auto scores = TensorAccessor(scores_args, get_arg_val<uint32_t>(1), fp32_tile_bytes);
    const uint32_t row = get_arg_val<uint32_t>(4);
    const uint32_t merge_x = get_arg_val<uint32_t>(5);
    const uint32_t merge_y = get_arg_val<uint32_t>(6);
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));

    // Read row r (< 16) from FP32 tiles: face 0 at r*64 (64 B), face 1 at 1024 + r*64 (64 B).
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint64_t k_src = get_noc_addr(t, keys) + row * 64;
        noc_async_read(k_src, base + t * 128, 64);
        noc_async_read(k_src + 1024, base + t * 128 + 64, 64);

        const uint64_t s_src = get_noc_addr(t, scores) + row * 64;
        noc_async_read(s_src, base + scores_off + t * 128, 64);
        noc_async_read(s_src + 1024, base + scores_off + t * 128 + 64, 64);
    }
    if (row == 0) {
        constexpr uint32_t clear_bytes = (rows + 1) * width * 2;
        for (uint32_t off = 0; off < clear_bytes; off += MEM_ZEROS_SIZE) {
            const uint32_t bytes = clear_bytes - off < MEM_ZEROS_SIZE ? clear_bytes - off : MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), base + ids_off + off, bytes);
        }
    }
    noc_async_read_barrier();

    uint32_t ids[top_k];
    uint16_t weights[top_k];
    route_row_fp32<experts, top_k>(base, base + scores_off, routed_scale, ids, weights);

    const auto selection = TensorAccessor(selection_args, get_arg_val<uint32_t>(2), width * 2);
    const auto routing = TensorAccessor(weights_args, get_arg_val<uint32_t>(3), width * 2);

    if constexpr (rows == 1) {
        auto* union_ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + ids_off);
        auto* union_weights = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + weights_off);
        for (uint32_t k = 0; k < top_k; ++k) {
            union_ids[k] = static_cast<uint16_t>(ids[k]);
            union_weights[k] = weights[k];
        }
        union_ids[width - 1] = static_cast<uint16_t>(top_k);
        noc_async_write(base + ids_off, get_noc_addr(0, selection), width * 2);
        noc_async_write(base + weights_off, get_noc_addr(0, routing), width * 2);
        noc_async_write_barrier();
        return;
    }

    // Multi-row: pack record and send to merge core (row 0).
    const uint32_t rec_addr = base + rec_self_off;
    auto* rec_vals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr);
    for (uint32_t k = 0; k < top_k; ++k) {
        rec_vals[k] = (static_cast<uint32_t>(weights[k]) << 16) | ids[k];
    }
    const uint32_t rec_bytes = ((top_k * 4) + 15u) & ~15u;
    noc_async_write(rec_addr, get_noc_addr(merge_x, merge_y, base + records_off + row * record_stride), rec_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(merge_x, merge_y, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
    if (row != 0) {
        return;
    }

    noc_semaphore_wait(arrived, rows);
    auto* records = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + records_off);
    auto* union_ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + ids_off);
    auto* union_weights = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + weights_off);
    auto* position = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base + pos_off);

    constexpr uint32_t bit_words = (experts + 31) / 32;
    uint32_t present[bit_words] = {};
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t id = records[r * (record_stride / 4) + k] & 0xffffu;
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
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t rec = records[r * (record_stride / 4) + k];
            union_weights[r * width + position[rec & 0xffffu]] = static_cast<uint16_t>(rec >> 16);
        }
    }
    union_ids[width - 1] = static_cast<uint16_t>(count);
    noc_async_write(base + ids_off, get_noc_addr(0, selection), width * 2);
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_write(base + weights_off + r * width * 2, get_noc_addr(r, routing), width * 2);
    }
    noc_async_write_barrier();
}
