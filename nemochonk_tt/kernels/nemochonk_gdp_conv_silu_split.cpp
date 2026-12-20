// SPDX-License-Identifier: Apache-2.0
// Lever P3c: 1-Launch All-Core Fused Causal Conv1d (k=4) + SiLU + Q/K/V Split+Interleave.
//
// Replaces ~30 stock launches of parallel_conv_split (6.14 ms/layer at C=4096) with ONE 110-core launch (~0.5 ms).
// Inputs (DRAM interleaved BF16 TILE):
//   qkvg      [1, 1, M, 4608]   (cols 0..4223 = 132 QKV tiles)
//   prev_tile [1, 1, 32, 4224]  (rows 29, 30, 31 = 3-row causal history from previous chunk)
//   conv_w    [1, 1, 128, 4224] (4 tile-rows x 132 tiles, each weight broadcast over 32 rows)
// Outputs (DRAM interleaved FP32 TILE):
//   q_out     [1, 6, M, 128]
//   k_out     [1, 6, M*3, 128]
//   v_out     [1, 6, M*3, 64]
//
// Zero DM-RISC stack arrays (0 B), 1P/1C balanced CBs, plain noc_async_read/write only.

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace {
constexpr uint32_t kBf16TileBytes = 2048; // BF16 32x32 tile
constexpr uint32_t kFp32TileBytes = 4096; // FP32 32x32 tile
constexpr uint32_t kQkvgWt        = 144;  // 4608 / 32
constexpr uint32_t kQkvWt         = 132;  // 4224 / 32

// CB indices
constexpr uint32_t cb_w     = 0;  // 12 BF16 tiles (max 3 nh x 4 taps)
constexpr uint32_t cb_taps  = 1;  // 4 BF16 tiles (taps 0..3 for current (mt, nh))
constexpr uint32_t cb_nc_sc = 2;  // 2 BF16 tiles NCRISC-private scratchpad (prv_tile, cur_tile)
constexpr uint32_t cb_out   = 24; // 3 FP32 tiles (TRISC -> BRISC)
constexpr uint32_t cb_br_sc = 25; // 3 FP32 tiles BRISC-private interleave scratchpad

inline uint32_t qkv_col_tile(uint32_t g, uint32_t nh) {
    if (g < 24) {
        return g; // Q: 6 heads x 4 dt
    } else if (g < 48) {
        uint32_t idx = g - 24;
        uint32_t h = idx >> 2;
        uint32_t dt = idx & 3u;
        return 24u + h * 12u + nh * 4u + dt; // K: 6 heads x 3 nh x 4 dt
    } else {
        uint32_t idx = g - 48;
        uint32_t h = idx >> 1;
        uint32_t dt = idx & 1u;
        return 96u + h * 6u + nh * 2u + dt; // V: 6 heads x 3 nh x 2 dt
    }
}

// Copy one 32-element row of BF16 (64 B = 16 uint32_t) between 32x32 TT tiles (unrolled)
inline void copy_bf16_tile_row(const uint32_t* __restrict__ src, uint32_t sr, uint32_t* __restrict__ dst, uint32_t dr) {
    const uint32_t s_f0 = ((sr >> 4) << 1) * 128u + (sr & 15u) * 8u;
    const uint32_t d_f0 = ((dr >> 4) << 1) * 128u + (dr & 15u) * 8u;
    const uint32_t* s0 = src + s_f0;
    const uint32_t* s1 = s0 + 128u;
    uint32_t* d0 = dst + d_f0;
    uint32_t* d1 = d0 + 128u;
    d0[0]=s0[0]; d0[1]=s0[1]; d0[2]=s0[2]; d0[3]=s0[3]; d0[4]=s0[4]; d0[5]=s0[5]; d0[6]=s0[6]; d0[7]=s0[7];
    d1[0]=s1[0]; d1[1]=s1[1]; d1[2]=s1[2]; d1[3]=s1[3]; d1[4]=s1[4]; d1[5]=s1[5]; d1[6]=s1[6]; d1[7]=s1[7];
}

// Copy one 32-element row of FP32 (128 B = 32 uint32_t) between 32x32 TT tiles (unrolled)
inline void copy_fp32_tile_row(const uint32_t* __restrict__ src, uint32_t sr, uint32_t* __restrict__ dst, uint32_t dr) {
    const uint32_t s_f0 = ((sr >> 4) << 1) * 256u + (sr & 15u) * 16u;
    const uint32_t d_f0 = ((dr >> 4) << 1) * 256u + (dr & 15u) * 16u;
    const uint32_t* s0 = src + s_f0;
    const uint32_t* s1 = s0 + 256u;
    uint32_t* d0 = dst + d_f0;
    uint32_t* d1 = d0 + 256u;
    #pragma GCC unroll 16
    for (uint32_t i = 0; i < 16; ++i) {
        d0[i] = s0[i];
        d1[i] = s1[i];
    }
}
} // namespace

#if defined(COMPILE_FOR_NCRISC)
void kernel_main() {
    const uint32_t n_units    = get_arg_val<uint32_t>(0);
    const uint32_t Mt         = get_arg_val<uint32_t>(1);
    const uint32_t addr_qkvg  = get_arg_val<uint32_t>(2);
    const uint32_t addr_prev  = get_arg_val<uint32_t>(3);
    const uint32_t addr_cw    = get_arg_val<uint32_t>(4);

    constexpr auto a_qkvg = TensorAccessorArgs<0>();
    constexpr auto a_prev = TensorAccessorArgs<a_qkvg.next_compile_time_args_offset()>();
    constexpr auto a_cw   = TensorAccessorArgs<a_prev.next_compile_time_args_offset()>();

    const auto g_qkvg = TensorAccessor(a_qkvg, addr_qkvg, kBf16TileBytes);
    const auto g_prev = TensorAccessor(a_prev, addr_prev, kBf16TileBytes);
    const auto g_cw   = TensorAccessor(a_cw,   addr_cw,   kBf16TileBytes);

    const uint32_t sc_l1 = get_write_ptr(cb_nc_sc);
    uint32_t* prv_u32 = reinterpret_cast<uint32_t*>(sc_l1);
    uint32_t* cur_u32 = reinterpret_cast<uint32_t*>(sc_l1 + kBf16TileBytes);

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t g        = get_arg_val<uint32_t>(5 + u * 3 + 0);
        const uint32_t mt_begin = get_arg_val<uint32_t>(5 + u * 3 + 1);
        const uint32_t mt_end   = get_arg_val<uint32_t>(5 + u * 3 + 2);
        const uint32_t n_nh     = (g < 24u) ? 1u : 3u;
        const uint32_t n_w      = n_nh * 4u;

        // 1. Read conv weights [4, tc] for each nh once per unit (always reserve/push 12 tiles so cb_w never wraps mid-unit!)
        cb_reserve_back(cb_w, 12);
        const uint32_t w_l1 = get_write_ptr(cb_w);
        for (uint32_t nh = 0; nh < n_nh; ++nh) {
            const uint32_t tc = qkv_col_tile(g, nh);
            for (uint32_t tap = 0; tap < 4; ++tap) {
                noc_async_read(
                    g_cw.get_noc_addr(tap * kQkvWt + tc),
                    w_l1 + (nh * 4u + tap) * kBf16TileBytes,
                    kBf16TileBytes
                );
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, 12);

        // 2. Stream shifted 4-tap tiles for each (mt, nh) — tap=3 is cur_tile read directly into cb_taps[3]!
        for (uint32_t mt = mt_begin; mt < mt_end; ++mt) {
            for (uint32_t nh = 0; nh < n_nh; ++nh) {
                const uint32_t tc = qkv_col_tile(g, nh);
                cb_reserve_back(cb_taps, 4);
                const uint32_t t_l1 = get_write_ptr(cb_taps);
                const uint32_t tap3_l1 = t_l1 + 3u * kBf16TileBytes;
                if (mt == 0) {
                    noc_async_read(g_prev.get_noc_addr(tc), sc_l1, kBf16TileBytes);
                } else {
                    noc_async_read(g_qkvg.get_noc_addr((mt - 1u) * kQkvgWt + tc), sc_l1, kBf16TileBytes);
                }
                noc_async_read(g_qkvg.get_noc_addr(mt * kQkvgWt + tc), tap3_l1, kBf16TileBytes);
                noc_async_read_barrier();

                const uint32_t* cur_ptr = reinterpret_cast<const uint32_t*>(tap3_l1);
                for (uint32_t tap = 0; tap < 3; ++tap) {
                    uint32_t* dst = reinterpret_cast<uint32_t*>(t_l1 + tap * kBf16TileBytes);
                    const uint32_t shift = 3u - tap; // tap=0 -> -3, tap=1 -> -2, tap=2 -> -1
                    for (uint32_t r = 0; r < shift; ++r) {
                        copy_bf16_tile_row(prv_u32, 32u - shift + r, dst, r);
                    }
                    for (uint32_t r = shift; r < 32; ++r) {
                        copy_bf16_tile_row(cur_ptr, r - shift, dst, r);
                    }
                }
                cb_push_back(cb_taps, 4);
            }
        }
    }
    (void)Mt;
}

#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    const uint32_t Mt      = get_arg_val<uint32_t>(1);
    const uint32_t addr_q  = get_arg_val<uint32_t>(2);
    const uint32_t addr_k  = get_arg_val<uint32_t>(3);
    const uint32_t addr_v  = get_arg_val<uint32_t>(4);

    constexpr auto a_q = TensorAccessorArgs<0>();
    constexpr auto a_k = TensorAccessorArgs<a_q.next_compile_time_args_offset()>();
    constexpr auto a_v = TensorAccessorArgs<a_k.next_compile_time_args_offset()>();

    const auto g_q = TensorAccessor(a_q, addr_q, kFp32TileBytes);
    const auto g_k = TensorAccessor(a_k, addr_k, kFp32TileBytes);
    const auto g_v = TensorAccessor(a_v, addr_v, kFp32TileBytes);

    const uint32_t br_l1 = get_write_ptr(cb_br_sc);

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t g        = get_arg_val<uint32_t>(5 + u * 3 + 0);
        const uint32_t mt_begin = get_arg_val<uint32_t>(5 + u * 3 + 1);
        const uint32_t mt_end   = get_arg_val<uint32_t>(5 + u * 3 + 2);
        const uint32_t n_nh     = (g < 24u) ? 1u : 3u;

        for (uint32_t mt = mt_begin; mt < mt_end; ++mt) {
            cb_wait_front(cb_out, n_nh);
            const uint32_t o_l1 = get_read_ptr(cb_out);

            if (g < 24u) {
                const uint32_t h  = g >> 2;
                const uint32_t dt = g & 3u;
                const uint32_t tid = (h * Mt + mt) * 4u + dt;
                noc_async_write(o_l1, g_q.get_noc_addr(tid), kFp32TileBytes);
            } else {
                // Interleave 3 nh tiles [32, 32] -> 3 output tiles [96, 32] (row 3*t + nh)
                const uint32_t* s0 = reinterpret_cast<const uint32_t*>(o_l1 + 0u * kFp32TileBytes);
                const uint32_t* s1 = reinterpret_cast<const uint32_t*>(o_l1 + 1u * kFp32TileBytes);
                const uint32_t* s2 = reinterpret_cast<const uint32_t*>(o_l1 + 2u * kFp32TileBytes);
                uint32_t* d0 = reinterpret_cast<uint32_t*>(br_l1 + 0u * kFp32TileBytes);
                uint32_t* d1 = reinterpret_cast<uint32_t*>(br_l1 + 1u * kFp32TileBytes);
                uint32_t* d2 = reinterpret_cast<uint32_t*>(br_l1 + 2u * kFp32TileBytes);

                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t r0 = 3u * t;
                    const uint32_t r1 = r0 + 1u;
                    const uint32_t r2 = r0 + 2u;
                    uint32_t* dst0 = (r0 < 32u) ? d0 : ((r0 < 64u) ? d1 : d2);
                    uint32_t* dst1 = (r1 < 32u) ? d0 : ((r1 < 64u) ? d1 : d2);
                    uint32_t* dst2 = (r2 < 32u) ? d0 : ((r2 < 64u) ? d1 : d2);
                    copy_fp32_tile_row(s0, t, dst0, r0 & 31u);
                    copy_fp32_tile_row(s1, t, dst1, r1 & 31u);
                    copy_fp32_tile_row(s2, t, dst2, r2 & 31u);
                }

                if (g < 48u) {
                    const uint32_t idx = g - 24u;
                    const uint32_t h   = idx >> 2;
                    const uint32_t dt  = idx & 3u;
                    const uint32_t base_r = h * (Mt * 3u) + mt * 3u;
                    for (uint32_t k = 0; k < 3; ++k) {
                        noc_async_write(br_l1 + k * kFp32TileBytes, g_k.get_noc_addr((base_r + k) * 4u + dt), kFp32TileBytes);
                    }
                } else {
                    const uint32_t idx = g - 48u;
                    const uint32_t h   = idx >> 1;
                    const uint32_t dt  = idx & 1u;
                    const uint32_t base_r = h * (Mt * 3u) + mt * 3u;
                    for (uint32_t k = 0; k < 3; ++k) {
                        noc_async_write(br_l1 + k * kFp32TileBytes, g_v.get_noc_addr((base_r + k) * 2u + dt), kFp32TileBytes);
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, n_nh);
        }
    }
}

#else // TRISC
void kernel_main() {
    const uint32_t n_units = get_arg_val<uint32_t>(0);

    unary_op_init_common(cb_taps, cb_out);

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t g        = get_arg_val<uint32_t>(1 + u * 3 + 0);
        const uint32_t mt_begin = get_arg_val<uint32_t>(1 + u * 3 + 1);
        const uint32_t mt_end   = get_arg_val<uint32_t>(1 + u * 3 + 2);
        const uint32_t n_nh     = (g < 24u) ? 1u : 3u;
        const uint32_t n_w      = n_nh * 4u;

        cb_wait_front(cb_w, 12);
        for (uint32_t mt = mt_begin; mt < mt_end; ++mt) {
            for (uint32_t nh = 0; nh < n_nh; ++nh) {
                cb_wait_front(cb_taps, 4);
                cb_reserve_back(cb_out, 1);
                tile_regs_acquire();
                // tap 0 -> DST[0] = taps[0] * w[nh*4 + 0]
                copy_tile_to_dst_init_short(cb_taps);
                copy_tile(cb_taps, 0, 0);
                copy_tile_to_dst_init_short(cb_w);
                copy_tile(cb_w, nh * 4u + 0u, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                // taps 1..3 -> DST[0] += taps[tap] * w[nh*4 + tap]
                for (uint32_t tap = 1; tap < 4; ++tap) {
                    copy_tile_to_dst_init_short(cb_taps);
                    copy_tile(cb_taps, tap, 1);
                    copy_tile_to_dst_init_short(cb_w);
                    copy_tile(cb_w, nh * 4u + tap, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 2, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
                silu_tile_init();
                silu_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out, 0);
                tile_regs_release();
                cb_push_back(cb_out, 1);
                cb_pop_front(cb_taps, 4);
            }
        }
        cb_pop_front(cb_w, 12);
    }
}
#endif
