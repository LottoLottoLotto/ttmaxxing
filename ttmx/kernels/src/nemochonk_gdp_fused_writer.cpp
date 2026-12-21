// SPDX-License-Identifier: Apache-2.0
// D3-GDP: Fused FP32 GDP Recurrence Writer (BRISC) — ZERO soft-float expf/mul!
// Only sums 32 floats of cb_sq + 1 sqrtf -> cb_inv, then copies TRISC's RNE BF16 cb_out to normed_all!
#include <cmath>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;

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

inline void zero_l1(uint32_t addr, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t chunk = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), addr + off, chunk);
    }
}

inline uint32_t bf16_row_off(uint32_t r) {
    return (r >= 16u) ? (1024u + (r - 16u) * 32u) : (r * 32u);
}

inline void copy_bf16_row0_to_row_l1(uint32_t src_tile_l1, uint32_t dst_tile_l1, uint32_t r) {
    const uint32_t d_off = bf16_row_off(r);
    auto* s0 = reinterpret_cast<volatile uint32_t*>(src_tile_l1);
    auto* s1 = reinterpret_cast<volatile uint32_t*>(src_tile_l1 + 512u);
    auto* d0 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + d_off);
    auto* d1 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + d_off + 512u);
    for (uint32_t i = 0; i < 8u; ++i) {
        d0[i] = s0[i];
        d1[i] = s1[i];
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr bool save_snaps = get_compile_time_arg_val(3) == 1;
    constexpr bool out_is_dram = get_compile_time_arg_val(4) == 1;
    constexpr bool s_is_dram = get_compile_time_arg_val(5) == 1;
    constexpr bool snap_is_dram = get_compile_time_arg_val(6) == 1;

    constexpr uint32_t S_tiles = Dk_tiles * Dv_tiles;

    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t num_heads = get_arg_val<uint32_t>(1);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out_is_dram>(), get_arg_val<uint32_t>(2), kBf16TileBytes);
    const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s_is_dram>(), get_arg_val<uint32_t>(3), kFp32TileBytes);
    const auto snap_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<snap_is_dram>(), get_arg_val<uint32_t>(4), kFp32TileBytes);
    const float inv_dv = bits_to_f32(get_arg_val<uint32_t>(5));
    const float norm_eps = bits_to_f32(get_arg_val<uint32_t>(6));

    const uint32_t s_base_tile = head * S_tiles;
    const uint32_t out_col_tiles = num_heads * Dv_tiles;

    cb_reserve_back(26, Dv_tiles);
    const uint32_t ostage_l1 = get_write_ptr(26);
    zero_l1(ostage_l1, Dv_tiles * kBf16TileBytes);
    noc_async_read_barrier();

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t tr = t >> 5;
        const uint32_t r = t & 31u;

        // 1. Wait for TRISC cb_sq (CB 30) -> sum 32 floats of row 0 + 1 sqrtf -> cb_inv (CB 31)
        cb_wait_front(30, 1);
        cb_reserve_back(31, 1);
        const uint32_t sq_l1 = get_read_ptr(30);
        const uint32_t inv_l1 = get_write_ptr(31);
        auto* f0 = reinterpret_cast<volatile float*>(sq_l1);
        auto* f1 = reinterpret_cast<volatile float*>(sq_l1 + 1024u);
        float sum_sq = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) {
            sum_sq += f0[i] + f1[i];
        }
        const uint32_t inv_bits = f32_to_bits(1.0f / sqrtf(sum_sq * inv_dv + norm_eps));
        auto* p0 = reinterpret_cast<volatile uint32_t*>(inv_l1);
        auto* p1 = reinterpret_cast<volatile uint32_t*>(inv_l1 + 1024u);
        for (uint32_t i = 0; i < 16u; ++i) {
            p0[i] = inv_bits;
            p1[i] = inv_bits;
        }
        cb_pop_front(30, 1);
        cb_push_back(31, 1);

        // 2. Wait for TRISC RNE BF16 cb_out (CB 24) -> pure uint32_t copy into ostage_l1!
        cb_wait_front(24, Dv_tiles);
        const uint32_t o_src = get_read_ptr(24);
        for (uint32_t d = 0; d < Dv_tiles; ++d) {
            copy_bf16_row0_to_row_l1(o_src + d * kBf16TileBytes, ostage_l1 + d * kBf16TileBytes, r);
        }
        cb_pop_front(24, Dv_tiles);

        if (r == 31u || t + 1 == T) {
            const uint32_t dst_tile_base = tr * out_col_tiles + head * Dv_tiles;
            for (uint32_t d = 0; d < Dv_tiles; ++d) {
                noc_async_write(ostage_l1 + d * kBf16TileBytes, get_noc_addr(dst_tile_base + d, out_acc), kBf16TileBytes);
            }
            noc_async_write_barrier();
            if (t + 1 < T) {
                zero_l1(ostage_l1, Dv_tiles * kBf16TileBytes);
                noc_async_read_barrier();
            }
        }

        if (save_snaps && t + 1 < T) {
            cb_wait_front(25, S_tiles);
            const uint32_t s_src = get_read_ptr(25);
            const uint32_t snap_base = (t * num_heads + head) * S_tiles;
            for (uint32_t i = 0; i < S_tiles; ++i) {
                noc_async_write(s_src + i * kFp32TileBytes, get_noc_addr(snap_base + i, snap_acc), kFp32TileBytes);
            }
            noc_async_write_barrier();
            cb_pop_front(25, S_tiles);
        } else if (t + 1 == T) {
            cb_wait_front(25, S_tiles);
            const uint32_t s_src = get_read_ptr(25);
            for (uint32_t i = 0; i < S_tiles; ++i) {
                noc_async_write(s_src + i * kFp32TileBytes, get_noc_addr(s_base_tile + i, s_acc), kFp32TileBytes);
            }
            noc_async_write_barrier();
            cb_pop_front(25, S_tiles);
        }
    }

    cb_push_back(26, Dv_tiles);
}
