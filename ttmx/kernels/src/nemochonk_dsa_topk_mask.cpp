// SPDX-License-Identifier: Apache-2.0
// Exact On-Device BF16 Top-K Causal Attention Mask Kernel for NemoChonk DSA Prefill (110-Core Dual-RISC v3).
//
// Input:  tot_sc   [1, 1, C, pos1] BF16 TILE_LAYOUT (interleaved DRAM)
// Output: mask_out [1, 1, C, pos1] BF16 TILE_LAYOUT (interleaved DRAM)
//         0.0 (0x0000) for selected top-K causal keys (col <= pos0 + row), -1e4 (0xC61C) otherwise.
//
// 110-Core Dual-RISC parallelism (ZERO shared state, disjoint 64B-aligned row-pair slices):
//   - Each work unit u = tr * 8 + g (g in 0..7) owns 4 rows of tile-row `tr`:
//       * BRISC  handles rows 2*g, 2*g+1      in Face 0 (g*64, 64B) & Face 1 (512+g*64, 64B).
//       * NCRISC handles rows 16+2*g, 16+2*g+1 in Face 2 (1024+g*64, 64B) & Face 3 (1536+g*64, 64B).
//   - For q_sub=512 (Ht=16), Ht*8 = 128 units -> all 110 cores active (~6.9x faster than 16 cores!).
//   - All dimensions (unit_begin, unit_end, Wt, pos0, K) are runtime args -> 1 binary for all shapes.
//   - Uses plain noc_async_read / noc_async_write only (zero static VC, zero trid state latched).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint16_t BF16_ZERO   = 0x0000;
static constexpr uint16_t BF16_NEG1E4 = 0xC61C; // -9984.0f (closest BF16 to -1e4)
static constexpr uint32_t kBatchTiles = 16;

static inline uint16_t bf16_to_ord(uint16_t b) {
    return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
}

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
    const uint32_t src_addr   = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr   = get_arg_val<uint32_t>(1);
    const uint32_t unit_begin = get_arg_val<uint32_t>(2);
    const uint32_t unit_end   = get_arg_val<uint32_t>(3);
    const uint32_t Wt         = get_arg_val<uint32_t>(4);
    const uint32_t pos0       = get_arg_val<uint32_t>(5);
    const uint32_t K          = get_arg_val<uint32_t>(6);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_gen = TensorAccessor(src_args, src_addr, 2048);
    const auto dst_gen = TensorAccessor(dst_args, dst_addr, 2048);

#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t ROW_OFF     = 0;
    constexpr uint32_t HALF_OFFSET = 0;
    constexpr uint32_t cb_in       = tt::CBIndex::c_0; // 16 * 128 B = 2 KB
    constexpr uint32_t cb_out      = tt::CBIndex::c_1; // 16 * 128 B = 2 KB
    constexpr uint32_t cb_hist     = tt::CBIndex::c_2; // 4 KB: coarse[2][256] + fine[2][256] (uint32)
    constexpr uint32_t cb_neg      = tt::CBIndex::c_3; // 64 B pre-filled BF16_NEG1E4
#else
    constexpr uint32_t ROW_OFF     = 16;
    constexpr uint32_t HALF_OFFSET = 1024;
    constexpr uint32_t cb_in       = tt::CBIndex::c_4;
    constexpr uint32_t cb_out      = tt::CBIndex::c_5;
    constexpr uint32_t cb_hist     = tt::CBIndex::c_6;
    constexpr uint32_t cb_neg      = tt::CBIndex::c_7;
#endif

    const uint32_t in_base   = get_write_ptr(cb_in);
    const uint32_t out_base  = get_write_ptr(cb_out);
    const uint32_t hist_base = get_write_ptr(cb_hist);
    const uint32_t neg_base  = get_write_ptr(cb_neg);

    // Pre-fill constant -1e4 64B row-pair slice
    volatile uint32_t* neg32 = reinterpret_cast<volatile uint32_t*>(neg_base);
    const uint32_t neg_pair = (static_cast<uint32_t>(BF16_NEG1E4) << 16) | BF16_NEG1E4;
    for (uint32_t i = 0; i < 16; ++i) neg32[i] = neg_pair;

    uint32_t* coarse = reinterpret_cast<uint32_t*>(hist_base);
    uint32_t* fine   = reinterpret_cast<uint32_t*>(hist_base + 2 * 256 * sizeof(uint32_t));

    uint32_t valid_len[2];
    uint8_t  need_sel[2];
    uint8_t  target_hi[2];
    uint16_t rem_k[2];
    uint16_t tau[2];
    uint16_t tie_budget[2];

    for (uint32_t u = unit_begin; u < unit_end; ++u) {
        const uint32_t tr = u >> 3;
        const uint32_t g  = u & 7u;
        const uint32_t f0_off = HALF_OFFSET + g * 64u;
        const uint32_t f1_off = HALF_OFFSET + 512u + g * 64u;

        uint32_t any_sel = 0;
        uint32_t max_valid = 0;
        for (uint32_t r = 0; r < 2; ++r) {
            uint32_t vl = pos0 + tr * 32u + ROW_OFF + g * 2u + r + 1u;
            if (vl > Wt * 32u) vl = Wt * 32u;
            valid_len[r] = vl;
            if (vl > max_valid) max_valid = vl;
            if (vl > K) {
                need_sel[r] = 1;
                any_sel = 1;
            } else {
                need_sel[r] = 0;
            }
        }
        const uint32_t active_wt = (max_valid + 31u) >> 5;
        const uint32_t row_tile_base = tr * Wt;

        if (any_sel) {
            for (uint32_t i = 0; i < 512; ++i) coarse[i] = 0;

            // --- Pass 1: 8-bit coarse histogram ---
            for (uint32_t tc0 = 0; tc0 < active_wt; tc0 += kBatchTiles) {
                const uint32_t batch = (tc0 + kBatchTiles <= active_wt) ? kBatchTiles : (active_wt - tc0);
                for (uint32_t b = 0; b < batch; ++b) {
                    const uint64_t tnoc = src_gen.get_noc_addr(row_tile_base + tc0 + b);
                    noc_async_read(tnoc + f0_off, in_base + b * 128u,       64u);
                    noc_async_read(tnoc + f1_off, in_base + b * 128u + 64u, 64u);
                }
                noc_async_read_barrier();

                for (uint32_t b = 0; b < batch; ++b) {
                    const uint32_t col0 = (tc0 + b) * 32u;
                    const uint16_t* buf = reinterpret_cast<const uint16_t*>(in_base + b * 128u);
                    for (uint32_t r = 0; r < 2; ++r) {
                        if (!need_sel[r]) continue;
                        const uint32_t vl = valid_len[r];
                        uint32_t* hrow = coarse + r * 256u;
                        if (col0 + 32u <= vl) {
                            const uint32_t* f0 = reinterpret_cast<const uint32_t*>(buf + r * 16u);
                            const uint32_t* f1 = reinterpret_cast<const uint32_t*>(buf + 32u + r * 16u);
                            for (uint32_t c = 0; c < 8; ++c) {
                                uint32_t p0 = f0[c];
                                hrow[bf16_to_ord(p0 & 0xFFFFu) >> 8]++;
                                hrow[bf16_to_ord(p0 >> 16) >> 8]++;
                                uint32_t p1 = f1[c];
                                hrow[bf16_to_ord(p1 & 0xFFFFu) >> 8]++;
                                hrow[bf16_to_ord(p1 >> 16) >> 8]++;
                            }
                        } else if (col0 < vl) {
                            const uint32_t lim0 = (col0 + 16u <= vl) ? 16u : (vl - col0);
                            const uint16_t* f0 = buf + r * 16u;
                            for (uint32_t c = 0; c < lim0; ++c) hrow[bf16_to_ord(f0[c]) >> 8]++;
                            if (col0 + 16u < vl) {
                                const uint32_t lim1 = vl - (col0 + 16u);
                                const uint16_t* f1 = buf + 32u + r * 16u;
                                for (uint32_t c = 0; c < lim1; ++c) hrow[bf16_to_ord(f1[c]) >> 8]++;
                            }
                        }
                    }
                }
            }

            for (uint32_t r = 0; r < 2; ++r) {
                if (!need_sel[r]) continue;
                const uint32_t* hrow = coarse + r * 256u;
                uint32_t acc = 0;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t cnt = hrow[b];
                    if (acc + cnt >= K) {
                        target_hi[r] = static_cast<uint8_t>(b);
                        rem_k[r] = static_cast<uint16_t>(K - acc);
                        break;
                    }
                    acc += cnt;
                }
            }

            for (uint32_t i = 0; i < 512; ++i) fine[i] = 0;

            // --- Pass 2: 8-bit fine histogram ---
            for (uint32_t tc0 = 0; tc0 < active_wt; tc0 += kBatchTiles) {
                const uint32_t batch = (tc0 + kBatchTiles <= active_wt) ? kBatchTiles : (active_wt - tc0);
                for (uint32_t b = 0; b < batch; ++b) {
                    const uint64_t tnoc = src_gen.get_noc_addr(row_tile_base + tc0 + b);
                    noc_async_read(tnoc + f0_off, in_base + b * 128u,       64u);
                    noc_async_read(tnoc + f1_off, in_base + b * 128u + 64u, 64u);
                }
                noc_async_read_barrier();

                for (uint32_t b = 0; b < batch; ++b) {
                    const uint32_t col0 = (tc0 + b) * 32u;
                    const uint16_t* buf = reinterpret_cast<const uint16_t*>(in_base + b * 128u);
                    for (uint32_t r = 0; r < 2; ++r) {
                        if (!need_sel[r]) continue;
                        const uint32_t vl = valid_len[r];
                        const uint8_t thi = target_hi[r];
                        uint32_t* frow = fine + r * 256u;
                        if (col0 + 32u <= vl) {
                            const uint32_t* f0 = reinterpret_cast<const uint32_t*>(buf + r * 16u);
                            const uint32_t* f1 = reinterpret_cast<const uint32_t*>(buf + 32u + r * 16u);
                            for (uint32_t c = 0; c < 8; ++c) {
                                uint32_t p0 = f0[c];
                                uint16_t o0 = bf16_to_ord(p0 & 0xFFFFu);
                                if ((o0 >> 8) == thi) frow[o0 & 0xFFu]++;
                                uint16_t o1 = bf16_to_ord(p0 >> 16);
                                if ((o1 >> 8) == thi) frow[o1 & 0xFFu]++;
                                uint32_t p1 = f1[c];
                                uint16_t o2 = bf16_to_ord(p1 & 0xFFFFu);
                                if ((o2 >> 8) == thi) frow[o2 & 0xFFu]++;
                                uint16_t o3 = bf16_to_ord(p1 >> 16);
                                if ((o3 >> 8) == thi) frow[o3 & 0xFFu]++;
                            }
                        } else if (col0 < vl) {
                            const uint32_t lim0 = (col0 + 16u <= vl) ? 16u : (vl - col0);
                            const uint16_t* f0 = buf + r * 16u;
                            for (uint32_t c = 0; c < lim0; ++c) {
                                uint16_t o = bf16_to_ord(f0[c]);
                                if ((o >> 8) == thi) frow[o & 0xFFu]++;
                            }
                            if (col0 + 16u < vl) {
                                const uint32_t lim1 = vl - (col0 + 16u);
                                const uint16_t* f1 = buf + 32u + r * 16u;
                                for (uint32_t c = 0; c < lim1; ++c) {
                                    uint16_t o = bf16_to_ord(f1[c]);
                                    if ((o >> 8) == thi) frow[o & 0xFFu]++;
                                }
                            }
                        }
                    }
                }
            }

            for (uint32_t r = 0; r < 2; ++r) {
                if (!need_sel[r]) continue;
                const uint32_t* frow = fine + r * 256u;
                uint32_t acc = 0;
                const uint32_t rk = rem_k[r];
                for (int lo = 255; lo >= 0; --lo) {
                    const uint32_t cnt = frow[lo];
                    if (acc + cnt >= rk) {
                        tau[r] = static_cast<uint16_t>((static_cast<uint32_t>(target_hi[r]) << 8) | lo);
                        tie_budget[r] = static_cast<uint16_t>(rk - acc);
                        break;
                    }
                    acc += cnt;
                }
            }
        }

        // --- Pass 3: Emit mask row-pair slices ---
        for (uint32_t tc0 = 0; tc0 < active_wt; tc0 += kBatchTiles) {
            const uint32_t batch = (tc0 + kBatchTiles <= active_wt) ? kBatchTiles : (active_wt - tc0);
            if (any_sel) {
                for (uint32_t b = 0; b < batch; ++b) {
                    const uint64_t tnoc = src_gen.get_noc_addr(row_tile_base + tc0 + b);
                    noc_async_read(tnoc + f0_off, in_base + b * 128u,       64u);
                    noc_async_read(tnoc + f1_off, in_base + b * 128u + 64u, 64u);
                }
                noc_async_read_barrier();
            }

            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t col0 = (tc0 + b) * 32u;
                const uint16_t* in_h = reinterpret_cast<const uint16_t*>(in_base + b * 128u);
                uint16_t* out_h = reinterpret_cast<uint16_t*>(out_base + b * 128u);

                for (uint32_t r = 0; r < 2; ++r) {
                    const uint32_t vl = valid_len[r];
                    const uint8_t ns = need_sel[r];
                    const uint16_t tr_val = tau[r];
                    uint16_t tb = tie_budget[r];
                    const uint16_t* if0 = in_h + r * 16u;
                    const uint16_t* if1 = in_h + 32u + r * 16u;
                    uint16_t* of0 = out_h + r * 16u;
                    uint16_t* of1 = out_h + 32u + r * 16u;

                    if (!ns) {
                        for (uint32_t c = 0; c < 16; ++c) {
                            of0[c] = (col0 + c < vl) ? BF16_ZERO : BF16_NEG1E4;
                            of1[c] = (col0 + 16u + c < vl) ? BF16_ZERO : BF16_NEG1E4;
                        }
                    } else if (col0 + 32u <= vl) {
                        for (uint32_t c = 0; c < 16; ++c) {
                            uint16_t o = bf16_to_ord(if0[c]);
                            if (o > tr_val) {
                                of0[c] = BF16_ZERO;
                            } else if (o == tr_val && tb > 0) {
                                --tb;
                                of0[c] = BF16_ZERO;
                            } else {
                                of0[c] = BF16_NEG1E4;
                            }
                        }
                        for (uint32_t c = 0; c < 16; ++c) {
                            uint16_t o = bf16_to_ord(if1[c]);
                            if (o > tr_val) {
                                of1[c] = BF16_ZERO;
                            } else if (o == tr_val && tb > 0) {
                                --tb;
                                of1[c] = BF16_ZERO;
                            } else {
                                of1[c] = BF16_NEG1E4;
                            }
                        }
                        tie_budget[r] = tb;
                    } else {
                        for (uint32_t c = 0; c < 16; ++c) {
                            if (col0 + c >= vl) {
                                of0[c] = BF16_NEG1E4;
                            } else {
                                uint16_t o = bf16_to_ord(if0[c]);
                                if (o > tr_val) {
                                    of0[c] = BF16_ZERO;
                                } else if (o == tr_val && tb > 0) {
                                    --tb;
                                    of0[c] = BF16_ZERO;
                                } else {
                                    of0[c] = BF16_NEG1E4;
                                }
                            }
                        }
                        for (uint32_t c = 0; c < 16; ++c) {
                            if (col0 + 16u + c >= vl) {
                                of1[c] = BF16_NEG1E4;
                            } else {
                                uint16_t o = bf16_to_ord(if1[c]);
                                if (o > tr_val) {
                                    of1[c] = BF16_ZERO;
                                } else if (o == tr_val && tb > 0) {
                                    --tb;
                                    of1[c] = BF16_ZERO;
                                } else {
                                    of1[c] = BF16_NEG1E4;
                                }
                            }
                        }
                        tie_budget[r] = tb;
                    }
                }
                const uint64_t dnoc = dst_gen.get_noc_addr(row_tile_base + tc0 + b);
                noc_async_write(out_base + b * 128u,       dnoc + f0_off, 64u);
                noc_async_write(out_base + b * 128u + 64u, dnoc + f1_off, 64u);
            }
            noc_async_write_barrier();
        }

        // Write pre-filled -1e4 64B slices to strictly-future columns
        if (active_wt < Wt) {
            for (uint32_t tc = active_wt; tc < Wt; ++tc) {
                const uint64_t dnoc = dst_gen.get_noc_addr(row_tile_base + tc);
                noc_async_write(neg_base, dnoc + f0_off, 64u);
                noc_async_write(neg_base, dnoc + f1_off, 64u);
            }
            noc_async_write_barrier();
        }
    }
#endif
}
