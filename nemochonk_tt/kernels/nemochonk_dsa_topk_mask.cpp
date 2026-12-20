// Exact On-Device BF16 Top-K Causal Attention Mask Kernel for NemoChonk DSA Prefill (Dual-RISC v2).
//
// Input:  tot_sc   [1, 1, C, pos1] BF16 TILE_LAYOUT (interleaved DRAM)
// Output: mask_out [1, 1, C, pos1] BF16 TILE_LAYOUT (interleaved DRAM)
//         0.0 (0x0000) for selected top-K causal keys (col <= pos0 + row), -1e4 (0xC61C) otherwise.
//
// Dual-RISC parallelism (ZERO shared state, disjoint 1024B tile halves):
//   - BRISC  handles rows  0..15 (Faces 0 & 1, tile byte offset    0, size 1024B) via CBs 0..3.
//   - NCRISC handles rows 16..31 (Faces 2 & 3, tile byte offset 1024, size 1024B) via CBs 4..7.
// All dimensions (tile_row_begin, tile_row_end, Wt, pos0, K) are runtime args -> 1 binary for all shapes.
// Uses plain noc_async_read / noc_async_write only (zero static VC, zero trid state latched).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint16_t BF16_ZERO   = 0x0000;
static constexpr uint16_t BF16_NEG1E4 = 0xC61C; // -9984.0f (closest BF16 to -1e4)

static inline uint16_t bf16_to_ord(uint16_t b) {
    return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
}

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
    const uint32_t src_addr       = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr       = get_arg_val<uint32_t>(1);
    const uint32_t tile_row_begin = get_arg_val<uint32_t>(2);
    const uint32_t tile_row_end   = get_arg_val<uint32_t>(3);
    const uint32_t Wt             = get_arg_val<uint32_t>(4);
    const uint32_t pos0           = get_arg_val<uint32_t>(5);
    const uint32_t K              = get_arg_val<uint32_t>(6);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_gen = TensorAccessor(src_args, src_addr, 2048);
    const auto dst_gen = TensorAccessor(dst_args, dst_addr, 2048);

#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t ROW_OFF     = 0;
    constexpr uint32_t HALF_OFFSET = 0;
    constexpr uint32_t cb_in       = tt::CBIndex::c_0; // 4 half-tiles (4 KB)
    constexpr uint32_t cb_out      = tt::CBIndex::c_1; // 4 half-tiles (4 KB)
    constexpr uint32_t cb_hist     = tt::CBIndex::c_2; // 16 KB: coarse[16][256] + fine[16][256]
    constexpr uint32_t cb_neg      = tt::CBIndex::c_3; // 1 KB pre-filled BF16_NEG1E4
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

    // Pre-fill constant -1e4 half-tile (1024 bytes)
    volatile uint32_t* neg32 = reinterpret_cast<volatile uint32_t*>(neg_base);
    const uint32_t neg_pair = (static_cast<uint32_t>(BF16_NEG1E4) << 16) | BF16_NEG1E4;
    for (uint32_t i = 0; i < 256; ++i) {
        neg32[i] = neg_pair;
    }

    uint16_t* coarse = reinterpret_cast<uint16_t*>(hist_base);
    uint16_t* fine   = reinterpret_cast<uint16_t*>(hist_base + 16 * 256 * sizeof(uint16_t));

    uint32_t valid_len[16];
    uint8_t  need_sel[16];
    uint8_t  target_hi[16];
    uint16_t rem_k[16];
    uint16_t tau[16];
    uint16_t tie_budget[16];

    for (uint32_t tr = tile_row_begin; tr < tile_row_end; ++tr) {
        uint32_t any_sel = 0;
        uint32_t max_valid = 0;
        for (uint32_t r = 0; r < 16; ++r) {
            uint32_t vl = pos0 + tr * 32 + ROW_OFF + r + 1;
            if (vl > Wt * 32) vl = Wt * 32;
            valid_len[r] = vl;
            if (vl > max_valid) max_valid = vl;
            if (vl > K) {
                need_sel[r] = 1;
                any_sel = 1;
            } else {
                need_sel[r] = 0;
            }
        }
        const uint32_t active_wt = (max_valid + 31) >> 5;
        const uint32_t row_tile_base = tr * Wt;

        if (any_sel) {
            // Zero coarse histogram (8 KB)
            uint32_t* c32 = reinterpret_cast<uint32_t*>(coarse);
            for (uint32_t i = 0; i < 2048; ++i) c32[i] = 0;

            // --- Pass 1: 8-bit coarse histogram ---
            for (uint32_t tc0 = 0; tc0 < active_wt; tc0 += 4) {
                const uint32_t batch = (tc0 + 4 <= active_wt) ? 4 : (active_wt - tc0);
                for (uint32_t b = 0; b < batch; ++b) {
                    noc_async_read(src_gen.get_noc_addr(row_tile_base + tc0 + b) + HALF_OFFSET, in_base + b * 1024, 1024);
                }
                noc_async_read_barrier();

                for (uint32_t b = 0; b < batch; ++b) {
                    const uint32_t col0 = (tc0 + b) * 32;
                    const uint16_t* half = reinterpret_cast<const uint16_t*>(in_base + b * 1024);
                    for (uint32_t r = 0; r < 16; ++r) {
                        if (!need_sel[r]) continue;
                        const uint32_t vl = valid_len[r];
                        uint16_t* hrow = coarse + r * 256;
                        if (col0 + 32 <= vl) {
                            // Fast path: full 32 elements (Face A + Face B) via 32-bit loads
                            const uint32_t* f0 = reinterpret_cast<const uint32_t*>(half + r * 16);
                            const uint32_t* f1 = reinterpret_cast<const uint32_t*>(half + 256 + r * 16);
                            for (uint32_t c = 0; c < 8; ++c) {
                                uint32_t p0 = f0[c];
                                hrow[bf16_to_ord(p0 & 0xFFFFu) >> 8]++;
                                hrow[bf16_to_ord(p0 >> 16) >> 8]++;
                                uint32_t p1 = f1[c];
                                hrow[bf16_to_ord(p1 & 0xFFFFu) >> 8]++;
                                hrow[bf16_to_ord(p1 >> 16) >> 8]++;
                            }
                        } else if (col0 < vl) {
                            uint32_t lim0 = (col0 + 16 <= vl) ? 16 : (vl - col0);
                            const uint16_t* f0 = half + r * 16;
                            for (uint32_t c = 0; c < lim0; ++c) {
                                hrow[bf16_to_ord(f0[c]) >> 8]++;
                            }
                            if (col0 + 16 < vl) {
                                uint32_t lim1 = vl - (col0 + 16);
                                const uint16_t* f1 = half + 256 + r * 16;
                                for (uint32_t c = 0; c < lim1; ++c) {
                                    hrow[bf16_to_ord(f1[c]) >> 8]++;
                                }
                            }
                        }
                    }
                }
            }

            // Find coarse target bucket per row
            for (uint32_t r = 0; r < 16; ++r) {
                if (!need_sel[r]) continue;
                const uint16_t* hrow = coarse + r * 256;
                uint32_t acc = 0;
                for (int b = 255; b >= 0; --b) {
                    uint32_t cnt = hrow[b];
                    if (acc + cnt >= K) {
                        target_hi[r] = static_cast<uint8_t>(b);
                        rem_k[r] = static_cast<uint16_t>(K - acc);
                        break;
                    }
                    acc += cnt;
                }
            }

            // Zero fine histogram (8 KB)
            uint32_t* f32 = reinterpret_cast<uint32_t*>(fine);
            for (uint32_t i = 0; i < 2048; ++i) f32[i] = 0;

            // --- Pass 2: 8-bit fine histogram within target_hi[r] ---
            for (uint32_t tc0 = 0; tc0 < active_wt; tc0 += 4) {
                const uint32_t batch = (tc0 + 4 <= active_wt) ? 4 : (active_wt - tc0);
                for (uint32_t b = 0; b < batch; ++b) {
                    noc_async_read(src_gen.get_noc_addr(row_tile_base + tc0 + b) + HALF_OFFSET, in_base + b * 1024, 1024);
                }
                noc_async_read_barrier();

                for (uint32_t b = 0; b < batch; ++b) {
                    const uint32_t col0 = (tc0 + b) * 32;
                    const uint16_t* half = reinterpret_cast<const uint16_t*>(in_base + b * 1024);
                    for (uint32_t r = 0; r < 16; ++r) {
                        if (!need_sel[r]) continue;
                        const uint32_t vl = valid_len[r];
                        const uint8_t thi = target_hi[r];
                        uint16_t* frow = fine + r * 256;
                        if (col0 + 32 <= vl) {
                            const uint32_t* f0 = reinterpret_cast<const uint32_t*>(half + r * 16);
                            const uint32_t* f1 = reinterpret_cast<const uint32_t*>(half + 256 + r * 16);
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
                            uint32_t lim0 = (col0 + 16 <= vl) ? 16 : (vl - col0);
                            const uint16_t* f0 = half + r * 16;
                            for (uint32_t c = 0; c < lim0; ++c) {
                                uint16_t o = bf16_to_ord(f0[c]);
                                if ((o >> 8) == thi) frow[o & 0xFFu]++;
                            }
                            if (col0 + 16 < vl) {
                                uint32_t lim1 = vl - (col0 + 16);
                                const uint16_t* f1 = half + 256 + r * 16;
                                for (uint32_t c = 0; c < lim1; ++c) {
                                    uint16_t o = bf16_to_ord(f1[c]);
                                    if ((o >> 8) == thi) frow[o & 0xFFu]++;
                                }
                            }
                        }
                    }
                }
            }

            // Find exact 16-bit threshold tau[r] and tie_budget[r]
            for (uint32_t r = 0; r < 16; ++r) {
                if (!need_sel[r]) continue;
                const uint16_t* frow = fine + r * 256;
                uint32_t acc = 0;
                const uint32_t rk = rem_k[r];
                for (int lo = 255; lo >= 0; --lo) {
                    uint32_t cnt = frow[lo];
                    if (acc + cnt >= rk) {
                        tau[r] = static_cast<uint16_t>((static_cast<uint32_t>(target_hi[r]) << 8) | lo);
                        tie_budget[r] = static_cast<uint16_t>(rk - acc);
                        break;
                    }
                    acc += cnt;
                }
            }
        }

        // --- Pass 3: Emit mask half-tiles ---
        for (uint32_t tc0 = 0; tc0 < active_wt; tc0 += 4) {
            const uint32_t batch = (tc0 + 4 <= active_wt) ? 4 : (active_wt - tc0);
            if (any_sel) {
                for (uint32_t b = 0; b < batch; ++b) {
                    noc_async_read(src_gen.get_noc_addr(row_tile_base + tc0 + b) + HALF_OFFSET, in_base + b * 1024, 1024);
                }
                noc_async_read_barrier();
            }

            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t col0 = (tc0 + b) * 32;
                const uint16_t* in_h = reinterpret_cast<const uint16_t*>(in_base + b * 1024);
                uint16_t* out_h = reinterpret_cast<uint16_t*>(out_base + b * 1024);

                for (uint32_t r = 0; r < 16; ++r) {
                    const uint32_t vl = valid_len[r];
                    const uint8_t ns = need_sel[r];
                    const uint16_t tr_val = tau[r];
                    uint16_t tb = tie_budget[r];

                    if (!ns) {
                        uint16_t* of0 = out_h + r * 16;
                        uint16_t* of1 = out_h + 256 + r * 16;
                        for (uint32_t c = 0; c < 16; ++c) {
                            of0[c] = (col0 + c < vl) ? BF16_ZERO : BF16_NEG1E4;
                            of1[c] = (col0 + 16 + c < vl) ? BF16_ZERO : BF16_NEG1E4;
                        }
                    } else if (col0 + 32 <= vl) {
                        // Fast path: all 32 cols valid
                        const uint16_t* if0 = in_h + r * 16;
                        uint16_t* of0 = out_h + r * 16;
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
                        const uint16_t* if1 = in_h + 256 + r * 16;
                        uint16_t* of1 = out_h + 256 + r * 16;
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
                        const uint16_t* if0 = in_h + r * 16;
                        uint16_t* of0 = out_h + r * 16;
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
                        const uint16_t* if1 = in_h + 256 + r * 16;
                        uint16_t* of1 = out_h + 256 + r * 16;
                        for (uint32_t c = 0; c < 16; ++c) {
                            if (col0 + 16 + c >= vl) {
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

                noc_async_write(out_base + b * 1024, dst_gen.get_noc_addr(row_tile_base + tc0 + b) + HALF_OFFSET, 1024);
            }
            noc_async_write_barrier();
        }

        // Write pre-filled -1e4 half-tile to strictly-future columns
        if (active_wt < Wt) {
            for (uint32_t tc = active_wt; tc < Wt; ++tc) {
                noc_async_write(neg_base, dst_gen.get_noc_addr(row_tile_base + tc) + HALF_OFFSET, 1024);
            }
            noc_async_write_barrier();
        }
    }
#endif
}
