// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Prefill-only 3-TRISC descriptors, command IDs, and kernels for NemoChonk-Nano Stage 5B overlay_prefill.
// Included ONLY by prefill TUs (src/trisc_nc_pf.cpp, src/ncrisc_nc_pf.cpp, src/nc_pf_noc.h, src/nc_pf_ops.h,
// src/brisc_nc_pf.cpp) — NEVER by worker_nc_dec* or any decode/ERISC TU, so all 6 frozen ELFs stay bit-identical.
#pragma once

#include <stdint.h>

#include "nc_fw_common.h"

// Prefill-only 3-TRISC descriptor address (0x03A700..0x03A7FF: 256 B unused by decode & sync!)
#define NC_PF_OP_ADDR 0x03A700u

// Co-resident prefill NCRISC worker mailbox (0x03AC00..0x03ACFF: clean gap between NC_PROF_ADDR and SYNC_GO!)
#define NC_PF_NCRISC_MB_ADDR 0x03AC00u
#define NC_PF_NCRISC_BOOT_MAGIC 0xB0079C00u
#define NC_PF_NC_OP_STOP 1u
#define NC_PF_NC_OP_Z_TRANSPOSE 2u
#define NC_PF_NC_OP_Y_SCATTER 3u
#define NC_PF_NC_OP_DSA_HIST 4u
#define NC_PF_NC_OP_DSA_STREAM 5u
#define NC_PF_NC_OP_Z_TRANSPOSE_MT 6u
#define NC_PF_NC_OP_Y_SCATTER_MT 7u
#define NC_PF_NC_OP_GDP_DEFACE 8u
#define NC_PF_NC_OP_GDP_ONRM_REFACE 9u
#define NC_PF_NC_OP_DSA_RADIX_M1 10u
#define NC_PF_NC_OP_DSA_PACK_S5 11u
#define NC_PF_NC_OP_GDP_WY_VTILE 12u

struct alignas(64) NcPfNcriscMb {
    volatile uint32_t go;
    volatile uint32_t done;
    volatile uint32_t op;
    volatile uint32_t z_ready; // BRISC bumps as each z_lat row lands in src_l1
    uint32_t bs;
    uint32_t rg;
    uint32_t src_l1;
    uint32_t dst_l1;
    uint32_t items_l1;
    uint32_t exp_out_dram;
    uint32_t vc;
    uint32_t _pad0;
    uint32_t dram_noc1[8];
};
static_assert(sizeof(NcPfNcriscMb) <= 256u);
static_assert(NC_PF_NCRISC_MB_ADDR + sizeof(NcPfNcriscMb) <= NC_DEC_SYNC_GO_ADDR);

// High-resolution monotonic 2048-bin FP32 mapper for Mode 2 DSA top-2048 selection (100% branchless RV32IM+Zbb!):
//   - Positive floats: 6 mantissa bits (1.56% width) across exp [121..136] (0.015625 .. 1024.0) -> bins [1024..2047]
//   - Negative floats: symmetric 6 mantissa bits across exp [121..136] -> bins [0..1023]
// Strictly order-preserving for ALL finite/inf IEEE-754 floats: bin(a) < bin(b) ==> a < b.
static inline uint32_t pf_dsa_bin11_u32(uint32_t u) {
    constexpr int32_t kBias = 1024 - (121 << 6); // -6720
    int32_t t = int32_t((u << 1) >> 18) + kBias;
    t = (t < 1024) ? 1024 : t;
    t = (t > 2047) ? 2047 : t;
    const uint32_t flip = uint32_t(int32_t(u) >> 31) & 2047u;
    return uint32_t(t) ^ flip;
}

// Exact contiguous ordered-u32 interval [ord_lo, ord_hi] corresponding to bin11 c in [0..2047].
static inline void pf_dsa_bin11_ord_range(uint32_t c, uint32_t &ord_lo, uint32_t &ord_hi) {
    constexpr uint32_t kExpMinSh6 = 121u << 6; // 7744
    if (c >= 1024u) {
        const uint32_t v = c - 1024u;
        ord_lo = (v == 0u) ? 0x80000000u : (0x80000000u | ((kExpMinSh6 + v) << 17));
        ord_hi = (v == 1023u) ? 0xFFFFFFFFu : ((0x80000000u | ((kExpMinSh6 + v + 1u) << 17)) - 1u);
    } else {
        const uint32_t v = 1023u - c;
        ord_hi = (v == 0u) ? 0x7FFFFFFFu : (0x80000000u - ((kExpMinSh6 + v) << 17) - 1u);
        ord_lo = (v == 1023u) ? 0x00000000u : (0x80000000u - ((kExpMinSh6 + v + 1u) << 17));
    }
}

#if defined(__riscv) && !defined(TT_TRISC_INDEX)
struct PfDsaTopkQ {
    uint32_t tau_ord;     // current 2048-th largest ord (0 until >= 2048 entries seen)
    uint32_t tau_max_pos; // max pos among kept entries with ord == tau_ord (0xFFFFFFFFu until >= 2048)
    uint32_t cnt;         // current candidate count in [0 .. cand_cap]
    uint32_t nav;         // causal valid key count for this query (start_pos + t0 + q + 1)
};
static_assert(sizeof(PfDsaTopkQ) == 16u);

// Ultra-fast 100%-exact in-place Top-2048 compaction with 1-cycle stack LDM histogram!
// Partitions after 2-pass BF16 radix (ord >> 16) so Passes 2, 3, and pos tie-breaking run ONLY on the tiny
// tie bucket eq1 (typically ~5..80 elements instead of 2,700+), with instant skip when all eq1 share identical ord!
[[gnu::noinline, gnu::optimize("O3,no-tree-loop-distribute-patterns")]] static void
pf_dsa_compact_top2048(uint32_t *__restrict__ ord, uint32_t *__restrict__ pos, uint32_t cnt,
                       uint32_t &out_tau_ord, uint32_t &out_tau_max_pos) {
    alignas(4) uint16_t h16[256];
    auto *__restrict__ h32 = (uint32_t *)h16;
    // Pass 0: bits 24..31
    for (uint32_t b = 0u; b < 128u; ++b) {
        h32[b] = 0u;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        ++h16[ord[i] >> 24];
    }
    uint32_t acc0 = 0u, b0 = 0u;
    for (int32_t b = 255; b >= 0; --b) {
        const uint32_t cb = h16[b];
        if (acc0 + cb >= NC_DSA_TOPK) {
            b0 = uint32_t(b);
            break;
        }
        acc0 += cb;
    }
    const uint32_t rem0 = NC_DSA_TOPK - acc0;
    const uint32_t pref0 = b0 << 24;

    // Pass 1: bits 16..23 inside bucket b0
    for (uint32_t b = 0u; b < 128u; ++b) {
        h32[b] = 0u;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t o = ord[i];
        if ((o & 0xFF000000u) == pref0) {
            ++h16[(o >> 16) & 0xFFu];
        }
    }
    uint32_t acc1 = 0u, b1 = 0u, eq1 = 0u;
    for (int32_t b = 255; b >= 0; --b) {
        const uint32_t cb = h16[b];
        if (acc1 + cb >= rem0) {
            b1 = uint32_t(b);
            eq1 = cb;
            break;
        }
        acc1 += cb;
    }
    const uint32_t gt_tot = acc0 + acc1;
    const uint32_t rem1 = NC_DSA_TOPK - gt_tot;
    const uint32_t th16 = pref0 | (b1 << 16);

    // Fast path: ALL eq1 elements in bucket th16 belong in Top-2048 -> 1 linear pass!
    if (eq1 == rem1) {
        uint32_t w = 0u;
        uint32_t min_o = 0xFFFFFFFFu;
        uint32_t max_p = 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t o = ord[i];
            if (o >= th16) {
                const uint32_t p = pos[i];
                ord[w] = o;
                pos[w] = p;
                ++w;
                if ((o & 0xFFFF0000u) == th16) {
                    if (o < min_o) {
                        min_o = o;
                        max_p = p;
                    } else if (o == min_o && p > max_p) {
                        max_p = p;
                    }
                }
            }
        }
        out_tau_ord = min_o;
        out_tau_max_pos = max_p;
        return;
    }

    // Compact all >= th16 to [0 .. w - 1] (w == gt_tot + eq1) while tracking min/max ord inside bucket th16
    uint32_t w = 0u;
    uint32_t lo_min = 0xFFFFFFFFu;
    uint32_t lo_max = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t o = ord[i];
        if (o >= th16) {
            ord[w] = o;
            pos[w] = pos[i];
            ++w;
            if ((o & 0xFFFF0000u) == th16) {
                if (o < lo_min) {
                    lo_min = o;
                }
                if (o > lo_max) {
                    lo_max = o;
                }
            }
        }
    }

    // Two-pointer in-place partition: [0 .. gt_tot - 1] are > th16, [gt_tot .. w - 1] are == th16!
    if (gt_tot > 0u) {
        uint32_t lo = 0u;
        uint32_t hi = w - 1u;
        while (lo < gt_tot) {
            if ((ord[lo] & 0xFFFF0000u) > th16) {
                ++lo;
            } else {
                while ((ord[hi] & 0xFFFF0000u) == th16) {
                    --hi;
                }
                const uint32_t to = ord[lo];
                const uint32_t tp = pos[lo];
                ord[lo] = ord[hi];
                pos[lo] = pos[hi];
                ord[hi] = to;
                pos[hi] = tp;
                ++lo;
                --hi;
            }
        }
    }

    // Refine ONLY the eq1 elements in [gt_tot .. w - 1] to pick exact rem1 winners!
    uint32_t *__restrict__ e_ord = ord + gt_tot;
    uint32_t *__restrict__ e_pos = pos + gt_tot;
    const uint32_t e_cnt = eq1;
    uint32_t th = lo_min;
    uint32_t tie_rem = rem1;

    if (lo_min != lo_max) {
        uint32_t prefix = th16;
        uint32_t rk = rem1;
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t shift = 8u - pass * 8u;
            const uint32_t pmask = (pass == 0u) ? 0xFFFF0000u : 0xFFFFFF00u;
            for (uint32_t b = 0u; b < 128u; ++b) {
                h32[b] = 0u;
            }
            for (uint32_t i = 0u; i < e_cnt; ++i) {
                const uint32_t o = e_ord[i];
                if ((o & pmask) == prefix) {
                    ++h16[(o >> shift) & 0xFFu];
                }
            }
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int32_t b = 255; b >= 0; --b) {
                const uint32_t cb = h16[b];
                if (acc + cb >= rk) {
                    chosen = uint32_t(b);
                    rk -= acc;
                    break;
                }
                acc += cb;
            }
            prefix |= (chosen << shift);
        }
        th = prefix;
        tie_rem = rk;
    }

    uint32_t eq_cnt = 0u;
    uint32_t max_eq_pos = 0u;
    for (uint32_t i = 0u; i < e_cnt; ++i) {
        if (e_ord[i] == th) {
            ++eq_cnt;
            if (e_pos[i] > max_eq_pos) {
                max_eq_pos = e_pos[i];
            }
        }
    }

    uint32_t pos_th = max_eq_pos;
    if (eq_cnt > tie_rem) {
        // Ascending pos radix (3 passes: 16, 8, 0) ONLY over e_cnt elements!
        uint32_t ppref = 0u;
        uint32_t rk = tie_rem;
        for (uint32_t pass = 0u; pass < 3u; ++pass) {
            const uint32_t shift = 16u - pass * 8u;
            const uint32_t pmask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
            for (uint32_t b = 0u; b < 128u; ++b) {
                h32[b] = 0u;
            }
            for (uint32_t i = 0u; i < e_cnt; ++i) {
                if (e_ord[i] == th) {
                    const uint32_t p = e_pos[i];
                    if ((p & pmask) == ppref) {
                        ++h16[(p >> shift) & 0xFFu];
                    }
                }
            }
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (uint32_t b = 0u; b < 256u; ++b) {
                const uint32_t cb = h16[b];
                if (acc + cb >= rk) {
                    chosen = b;
                    rk -= acc;
                    break;
                }
                acc += cb;
            }
            ppref |= (chosen << shift);
        }
        pos_th = ppref;
    }

    uint32_t ew = 0u;
    for (uint32_t i = 0u; i < e_cnt; ++i) {
        const uint32_t o = e_ord[i];
        const uint32_t p = e_pos[i];
        if (o > th || (o == th && p <= pos_th)) {
            e_ord[ew] = o;
            e_pos[ew] = p;
            ++ew;
        }
    }
    out_tau_ord = th;
    out_tau_max_pos = pos_th;
}

// Pass 1 Exact 11-bit Histogram + 12-bit Packed Block-Max Builder (8 blocks -> 3 uint32_t = 12 B, lossless!).
// Supports raw16 (flags&(1|8)==0), hmax2 (flags&1: sp[0],sp[1]), and hmax4 (flags&8: sp[0],sp[1],sp[8],sp[9]).
// Shared by BRISC [0..q_mid) and NCRISC [q_mid..n_tok). b0 MUST be a multiple of 8 (kP1Batch=32 guarantees this!).
// flags: bit0=hmax2, bit1=clamp_hist, bit2=commit, bit3=hmax4.
[[gnu::noinline, gnu::optimize("O2")]] static void
pf_dsa_p1_max_hist_slice(const uint32_t *__restrict__ sc_u32, uint32_t blk_stride_f, uint32_t b0, uint32_t cnt,
                         uint32_t q_beg, uint32_t q_end, uint32_t hist_all_l1, uint32_t bmax_base_l1,
                         uint32_t n_u32_stride, uint32_t flags, uint32_t start_pos_t0, uint32_t start_blk) {
    const bool use_h4 = (flags & 8u) != 0u;
    const bool use_h2 = (flags & 1u) != 0u;
    const bool clamp_hist = (flags & 2u) != 0u;
    const bool commit_f = (flags & 4u) != 0u;
    const uint32_t b0_w3 = (b0 >> 3) * 3u;
    for (uint32_t q = q_beg; q < q_end; ++q) {
        const uint32_t q_pe = commit_f ? ((start_pos_t0 + q) >> 4) : start_blk;
        const uint32_t q_cnt = (b0 < q_pe) ? (((b0 + cnt) <= q_pe) ? cnt : (q_pe - b0)) : 0u;
        if (q_cnt == 0u) {
            continue;
        }
        auto *__restrict__ hq = (uint16_t *)(hist_all_l1 + q * 4096u);
        auto *__restrict__ bm32 = (uint32_t *)bmax_base_l1 + q * n_u32_stride + b0_w3;
        const uint32_t *__restrict__ sp = sc_u32 + q * 16u;
        for (uint32_t lb0 = 0u; lb0 < q_cnt; lb0 += 8u) {
            const uint32_t sub = (q_cnt - lb0 < 8u) ? (q_cnt - lb0) : 8u;
            uint32_t mv[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (use_h4) {
                for (uint32_t j = 0u; j < sub; ++j) {
                    uint32_t s0 = sp[0u];
                    uint32_t s1 = sp[1u];
                    uint32_t s2 = sp[8u];
                    uint32_t s3 = sp[9u];
                    __asm__ volatile("" : "+r"(s0), "+r"(s1), "+r"(s2), "+r"(s3));
                    const uint32_t b0v = pf_dsa_bin11_u32(s0);
                    uint16_t *p0 = hq + b0v;
                    uint32_t c0 = *p0;
                    __asm__ volatile("" : "+r"(s1), "+r"(c0));
                    const uint32_t b1v = pf_dsa_bin11_u32(s1);
                    __asm__ volatile("" : "+r"(c0) : "r"(b1v));
                    *p0 = uint16_t(c0 + 1u);
                    uint16_t *p1 = hq + b1v;
                    uint32_t c1 = *p1;
                    __asm__ volatile("" : "+r"(s2), "+r"(c1));
                    const uint32_t b2v = pf_dsa_bin11_u32(s2);
                    const uint32_t m01 = (b0v > b1v) ? b0v : b1v;
                    __asm__ volatile("" : "+r"(c1) : "r"(b2v));
                    *p1 = uint16_t(c1 + 1u);
                    uint16_t *p2 = hq + b2v;
                    uint32_t c2 = *p2;
                    __asm__ volatile("" : "+r"(s3), "+r"(c2));
                    const uint32_t b3v = pf_dsa_bin11_u32(s3);
                    const uint32_t m012 = (m01 > b2v) ? m01 : b2v;
                    __asm__ volatile("" : "+r"(c2) : "r"(b3v));
                    *p2 = uint16_t(c2 + 1u);
                    uint16_t *p3 = hq + b3v;
                    uint32_t c3 = *p3;
                    const uint32_t m0123 = (m012 > b3v) ? m012 : b3v;
                    mv[j] = m0123;
                    sp += blk_stride_f;
                    __asm__ volatile("" : "+r"(c3) : "r"(m0123), "r"(sp));
                    *p3 = uint16_t(c3 + 1u);
                }
            } else if (use_h2) {
                for (uint32_t j = 0u; j < sub; ++j) {
                    const uint32_t b0v = pf_dsa_bin11_u32(sp[0u]);
                    const uint32_t b1v = pf_dsa_bin11_u32(sp[1u]);
                    ++hq[b0v];
                    ++hq[b1v];
                    mv[j] = (b0v > b1v) ? b0v : b1v;
                    sp += blk_stride_f;
                }
            } else {
                for (uint32_t j = 0u; j < sub; ++j) {
                    uint32_t mx = 0u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t bv = pf_dsa_bin11_u32(sp[k]);
                        ++hq[bv];
                        if (bv > mx) {
                            mx = bv;
                        }
                    }
                    mv[j] = mx;
                    sp += blk_stride_f;
                }
            }
            bm32[0] = mv[0] | (mv[1] << 12) | ((mv[2] & 0xFFu) << 24);
            bm32[1] = (mv[2] >> 8) | (mv[3] << 4) | (mv[4] << 16) | ((mv[5] & 0xFu) << 28);
            bm32[2] = (mv[5] >> 4) | (mv[6] << 8) | (mv[7] << 20);
            bm32 += 3u;
        }
        if (clamp_hist) {
            for (uint32_t b = 0u; b < 2048u; ++b) {
                if (hq[b] > NC_DSA_TOPK) {
                    hq[b] = NC_DSA_TOPK;
                }
            }
        }
    }
}

// Fast exact flat 10-bit MSB (1024-bin on 1-cycle LDM stack!) + branchless mask emit + compacted 8+7+7 radix
// for Mode 1 (nav <= 4,096). Uses 24 KiB at scratch_l1: ord[4096] (16 KiB) + pos[4096] (8 KiB).
[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void
pf_radix_select_flat_4096(const float *scores_base, uint32_t blk_stride_f, uint32_t n_blks, uint32_t q, uint32_t nav,
                          uint32_t rem_k, uint32_t scratch_l1, uint16_t *mask16_q) {
    alignas(4) uint16_t hist[1024];
    auto *__restrict__ h32 = (uint32_t *)hist;
    auto *__restrict__ ord_buf = (uint32_t *)scratch_l1;              // 16 KiB (up to 4,096)
    auto *__restrict__ cand_pos = (uint16_t *)(scratch_l1 + 0x4000u); // 8 KiB (up to 4,096)
    for (uint32_t i = 0u; i < 512u; i += 4u) {
        h32[i + 0u] = 0u;
        h32[i + 1u] = 0u;
        h32[i + 2u] = 0u;
        h32[i + 3u] = 0u;
    }

    // Pass 1: branchless ordered-float + 10-bit MSB histogram into 1-cycle LDM (4x unrolled full blocks!)
    const uint32_t n_full = nav >> 4;
    const auto *__restrict__ sq_ptr = (const uint32_t *)(scores_base + q * 16u);
    uint32_t *__restrict__ od_ptr = ord_buf;
    for (uint32_t blk = 0u; blk < n_full; ++blk) {
        for (uint32_t k = 0u; k < 16u; k += 4u) {
            const uint32_t u0 = sq_ptr[k + 0u];
            const uint32_t u1 = sq_ptr[k + 1u];
            const uint32_t u2 = sq_ptr[k + 2u];
            const uint32_t u3 = sq_ptr[k + 3u];
            const uint32_t o0 = u0 ^ (uint32_t(int32_t(u0) >> 31) | 0x80000000u);
            const uint32_t o1 = u1 ^ (uint32_t(int32_t(u1) >> 31) | 0x80000000u);
            const uint32_t o2 = u2 ^ (uint32_t(int32_t(u2) >> 31) | 0x80000000u);
            const uint32_t o3 = u3 ^ (uint32_t(int32_t(u3) >> 31) | 0x80000000u);
            od_ptr[k + 0u] = o0;
            od_ptr[k + 1u] = o1;
            od_ptr[k + 2u] = o2;
            od_ptr[k + 3u] = o3;
            ++hist[o0 >> 22];
            ++hist[o1 >> 22];
            ++hist[o2 >> 22];
            ++hist[o3 >> 22];
        }
        sq_ptr += blk_stride_f;
        od_ptr += 16u;
    }
    const uint32_t rem_tail = nav & 15u;
    if (rem_tail != 0u) {
        for (uint32_t k = 0u; k < rem_tail; ++k) {
            const uint32_t u = sq_ptr[k];
            const uint32_t o = u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u);
            od_ptr[k] = o;
            ++hist[o >> 22];
        }
    }

    // Word-pair zero-skipping descending scan over 1024 bins in 1-cycle LDM!
    uint32_t acc = 0u, ch0 = 0u;
    for (int32_t wi = 511; wi >= 0; --wi) {
        const uint32_t p = h32[wi];
        if (p == 0u) {
            continue;
        }
        const uint32_t hi = p >> 16;
        if (hi != 0u) {
            if (acc + hi >= rem_k) {
                ch0 = uint32_t(wi * 2 + 1);
                rem_k -= acc;
                break;
            }
            acc += hi;
        }
        const uint32_t lo = p & 0xFFFFu;
        if (lo != 0u) {
            if (acc + lo >= rem_k) {
                ch0 = uint32_t(wi * 2);
                rem_k -= acc;
                break;
            }
            acc += lo;
        }
    }

    // Pass 2: 100% branchless mask16_q emit + rare (~2%) boundary bucket compaction!
    const uint32_t eq_lo = ch0 << 22;
    const uint32_t hi_mask = (ch0 == 1023u) ? 0xFFFFFFFFu : (((ch0 + 1u) << 22) - 1u);
    uint32_t n_cand = 0u;
    od_ptr = ord_buf;
    for (uint32_t blk = 0u; blk < n_full; ++blk) {
        const uint32_t j0 = blk << 4;
        uint32_t mk = 0u;
        for (uint32_t k = 0u; k < 16u; k += 4u) {
            const uint32_t o0 = od_ptr[k + 0u];
            const uint32_t o1 = od_ptr[k + 1u];
            const uint32_t o2 = od_ptr[k + 2u];
            const uint32_t o3 = od_ptr[k + 3u];
            mk |= (uint32_t(o0 > hi_mask) << (k + 0u)) | (uint32_t(o1 > hi_mask) << (k + 1u)) |
                  (uint32_t(o2 > hi_mask) << (k + 2u)) | (uint32_t(o3 > hi_mask) << (k + 3u));
            if (__builtin_expect(((o0 - eq_lo) < 0x00400000u) | ((o1 - eq_lo) < 0x00400000u) |
                                     ((o2 - eq_lo) < 0x00400000u) | ((o3 - eq_lo) < 0x00400000u),
                                 0)) {
                if ((o0 - eq_lo) < 0x00400000u) {
                    ord_buf[n_cand] = o0;
                    cand_pos[n_cand++] = uint16_t(j0 + k + 0u);
                }
                if ((o1 - eq_lo) < 0x00400000u) {
                    ord_buf[n_cand] = o1;
                    cand_pos[n_cand++] = uint16_t(j0 + k + 1u);
                }
                if ((o2 - eq_lo) < 0x00400000u) {
                    ord_buf[n_cand] = o2;
                    cand_pos[n_cand++] = uint16_t(j0 + k + 2u);
                }
                if ((o3 - eq_lo) < 0x00400000u) {
                    ord_buf[n_cand] = o3;
                    cand_pos[n_cand++] = uint16_t(j0 + k + 3u);
                }
            }
        }
        mask16_q[blk] = uint16_t(mk);
        od_ptr += 16u;
    }
    if (rem_tail != 0u) {
        const uint32_t j0 = n_full << 4;
        uint32_t mk = 0u;
        for (uint32_t k = 0u; k < rem_tail; ++k) {
            const uint32_t o = od_ptr[k];
            mk |= uint32_t(o > hi_mask) << k;
            if ((o - eq_lo) < 0x00400000u) {
                ord_buf[n_cand] = o;
                cand_pos[n_cand++] = uint16_t(j0 + k);
            }
        }
        mask16_q[n_full] = uint16_t(mk);
    }
    for (uint32_t blk = (nav + 15u) >> 4; blk < n_blks; ++blk) {
        mask16_q[blk] = 0u;
    }

    // Refine ONLY the few tokens in bucket ch0 (8 + 7 + 7 = 22 remaining bits!)
    static constexpr uint32_t kSh[3] = {14u, 7u, 0u};
    static constexpr uint32_t kMask[3] = {255u, 127u, 127u};
    static constexpr uint32_t kWords[3] = {128u, 64u, 64u};
    for (uint32_t st = 0u; st < 3u && rem_k > 0u && n_cand > rem_k; ++st) {
        const uint32_t sh = kSh[st];
        const uint32_t bm = kMask[st];
        const uint32_t nw = kWords[st];
        for (uint32_t i = 0u; i < nw; ++i) {
            h32[i] = 0u;
        }
        for (uint32_t i = 0u; i < n_cand; ++i) {
            ++hist[(ord_buf[i] >> sh) & bm];
        }
        uint32_t a2 = 0u, ch = 0u;
        for (int32_t b = int32_t(bm); b >= 0; --b) {
            const uint32_t cnt = hist[b];
            if (a2 + cnt >= rem_k) {
                ch = uint32_t(b);
                rem_k -= a2;
                break;
            }
            a2 += cnt;
        }
        uint32_t nxt = 0u;
        for (uint32_t i = 0u; i < n_cand; ++i) {
            const uint32_t o = ord_buf[i];
            const uint32_t bv = (o >> sh) & bm;
            const uint32_t jp = cand_pos[i];
            if (bv > ch) {
                mask16_q[jp >> 4] |= uint16_t(1u << (jp & 15u));
            } else if (bv == ch) {
                ord_buf[nxt] = o;
                cand_pos[nxt] = uint16_t(jp);
                ++nxt;
            }
        }
        n_cand = nxt;
    }
    const uint32_t take = (rem_k < n_cand) ? rem_k : n_cand;
    for (uint32_t i = 0u; i < take; ++i) {
        const uint32_t jp = cand_pos[i];
        mask16_q[jp >> 4] |= uint16_t(1u << (jp & 15u));
    }
}

// Mode-1 exact Top-2048 radix slice over queries [q_beg .. q_end), shared by BRISC and NCRISC!
[[gnu::noinline, gnu::optimize("Os")]] static void
pf_dsa_radix_m1_slice(const float *scores_base, uint32_t blk_stride_f, uint32_t n_blks, uint32_t pos0, uint32_t q_beg,
                      uint32_t q_end, uint32_t scratch_l1, uint16_t *mask16_all) {
    for (uint32_t q = q_beg; q < q_end; ++q) {
        uint16_t *mq = mask16_all + q * n_blks;
        const uint32_t nav = pos0 + q + 1u;
        if (nav <= NC_DSA_TOPK) {
            for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                const uint32_t j0 = blk << 4;
                const uint32_t cnt = (j0 + 16u <= nav) ? 16u : ((j0 < nav) ? (nav - j0) : 0u);
                mq[blk] = uint16_t((1u << cnt) - 1u);
            }
            continue;
        }
        pf_radix_select_flat_4096(scores_base, blk_stride_f, n_blks, q, nav, NC_DSA_TOPK, scratch_l1, mq);
    }
}

// Bit-exact SW RNE BFP8 packing for face range [face_beg .. face_end) of a 16-token KV+Idx block (40 faces total):
//   0..15 = K (blk_out+0), 16..31 = V (blk_out+4352), 32..39 = K_idx (blk_out+8704).
[[gnu::noinline, gnu::optimize("Os,no-tree-loop-distribute-patterns")]] static void
pf_dsa_pack_s5_range(const uint16_t *k_tail, const uint16_t *v_tail, const uint16_t *ki_tail, uint8_t *blk_out,
                     uint32_t face_beg, uint32_t face_end) {
    for (uint32_t ti = face_beg; ti < face_end; ++ti) {
        const uint16_t *src = k_tail;
        uint32_t dim = 256u;
        uint32_t f = ti;
        uint8_t *e_ptr = blk_out + ti * 16u;
        uint8_t *d_ptr = blk_out + 256u + ti * 256u;
        if (ti >= 32u) {
            src = ki_tail;
            dim = 128u;
            f = ti - 32u;
            e_ptr = blk_out + 8704u + f * 16u;
            d_ptr = blk_out + 8832u + f * 256u;
        } else if (ti >= 16u) {
            src = v_tail;
            dim = 256u;
            f = ti - 16u;
            e_ptr = blk_out + 4352u + f * 16u;
            d_ptr = blk_out + 4608u + f * 256u;
        }
        for (uint32_t t = 0u; t < 16u; ++t) {
            uint8_t exp = 0u;
            nc_math::pack_bfp8_section_bf16_int(src + t * dim + (f << 4), &exp, d_ptr + t * 16u);
            e_ptr[t] = exp;
        }
    }
}

// Pass 2 Core-Local 5-RISC Exact Top-2048 streaming filter over ONLY Pass-1 surviving blocks (ZERO sync_chip!).
// Shared by BRISC [0..q_mid) and NCRISC [q_mid..n_tok). Skips any (q, blk) with (p2_qmask[lb] & (1u << q)) == 0.
// Seeded with exact Pigeonhole lower bound tau_o = ord_lo(c_lb[q]) -> fast raw int32 comparison + 1-cycle LDM compact!
[[gnu::noinline, gnu::optimize("O2")]] static void
pf_dsa_p2_stream_slice(const uint32_t *__restrict__ scores_u32, const uint32_t *__restrict__ p2_blks,
                       const uint32_t *__restrict__ p2_qmask, uint32_t blk_stride_f, uint32_t cnt, uint32_t q_beg,
                       uint32_t q_end, uint32_t cand_pos_l1, uint32_t cand_ord_base_l1, uint32_t cand_cap,
                       PfDsaTopkQ *__restrict__ state, uint32_t flags) {
    const bool do_compact = (flags & 1u) != 0u;
    for (uint32_t q = q_beg; q < q_end; ++q) {
        PfDsaTopkQ &qs = state[q];
        if (qs.nav <= NC_DSA_TOPK) {
            continue;
        }
        auto *__restrict__ cpos = (uint32_t *)cand_pos_l1 + q * cand_cap;
        auto *__restrict__ cord = (uint32_t *)cand_ord_base_l1 + (q - q_beg) * cand_cap;
        uint32_t q_cnt = qs.cnt;
        uint32_t tau_o = qs.tau_ord;
        uint32_t tau_p = qs.tau_max_pos;
        const uint32_t qbit = 1u << q;
        const uint32_t *__restrict__ sp = scores_u32 + q * 16u;

        if (tau_o >= 0x80000000u) {
            int32_t tau_i = int32_t(tau_o ^ 0x80000000u);
            for (uint32_t lb = 0u; lb < cnt; ++lb) {
                if ((p2_qmask[lb] & qbit) == 0u) {
                    sp += blk_stride_f;
                    continue;
                }
                if (q_cnt + 16u > cand_cap) {
                    pf_dsa_compact_top2048(cord, cpos, q_cnt, tau_o, tau_p);
                    q_cnt = NC_DSA_TOPK;
                    tau_i = int32_t(tau_o ^ 0x80000000u);
                }
                const uint32_t j0 = uint32_t(p2_blks[lb]) << 4;
                const auto *__restrict__ si = (const int32_t *)sp;
                if (j0 >= tau_p) {
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        const int32_t v0 = si[k + 0u];
                        const int32_t v1 = si[k + 1u];
                        const int32_t v2 = si[k + 2u];
                        const int32_t v3 = si[k + 3u];
                        if (v0 > tau_i) {
                            cord[q_cnt] = uint32_t(v0) ^ 0x80000000u;
                            cpos[q_cnt++] = j0 + k + 0u;
                        }
                        if (v1 > tau_i) {
                            cord[q_cnt] = uint32_t(v1) ^ 0x80000000u;
                            cpos[q_cnt++] = j0 + k + 1u;
                        }
                        if (v2 > tau_i) {
                            cord[q_cnt] = uint32_t(v2) ^ 0x80000000u;
                            cpos[q_cnt++] = j0 + k + 2u;
                        }
                        if (v3 > tau_i) {
                            cord[q_cnt] = uint32_t(v3) ^ 0x80000000u;
                            cpos[q_cnt++] = j0 + k + 3u;
                        }
                    }
                } else if (j0 + 16u <= tau_p) {
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        const int32_t v0 = si[k + 0u];
                        const int32_t v1 = si[k + 1u];
                        const int32_t v2 = si[k + 2u];
                        const int32_t v3 = si[k + 3u];
                        if (v0 >= tau_i) {
                            cord[q_cnt] = uint32_t(v0) ^ 0x80000000u;
                            cpos[q_cnt++] = j0 + k + 0u;
                        }
                        if (v1 >= tau_i) {
                            cord[q_cnt] = uint32_t(v1) ^ 0x80000000u;
                            cpos[q_cnt++] = j0 + k + 1u;
                        }
                        if (v2 >= tau_i) {
                            cord[q_cnt] = uint32_t(v2) ^ 0x80000000u;
                            cpos[q_cnt++] = j0 + k + 2u;
                        }
                        if (v3 >= tau_i) {
                            cord[q_cnt] = uint32_t(v3) ^ 0x80000000u;
                            cpos[q_cnt++] = j0 + k + 3u;
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const int32_t v = si[k];
                        const uint32_t p = j0 + k;
                        if (v > tau_i || (v == tau_i && p < tau_p)) {
                            cord[q_cnt] = uint32_t(v) ^ 0x80000000u;
                            cpos[q_cnt++] = p;
                        }
                    }
                }
                sp += blk_stride_f;
            }
        } else {
            for (uint32_t lb = 0u; lb < cnt; ++lb) {
                if ((p2_qmask[lb] & qbit) == 0u) {
                    sp += blk_stride_f;
                    continue;
                }
                if (q_cnt + 16u > cand_cap) {
                    pf_dsa_compact_top2048(cord, cpos, q_cnt, tau_o, tau_p);
                    q_cnt = NC_DSA_TOPK;
                }
                const uint32_t j0 = uint32_t(p2_blks[lb]) << 4;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint32_t u = sp[k];
                    const uint32_t o = u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u);
                    const uint32_t p = j0 + k;
                    if (o > tau_o || (o == tau_o && p < tau_p)) {
                        cord[q_cnt] = o;
                        cpos[q_cnt++] = p;
                    }
                }
                sp += blk_stride_f;
            }
        }

        if (do_compact && q_cnt >= NC_DSA_TOPK) {
            pf_dsa_compact_top2048(cord, cpos, q_cnt, tau_o, tau_p);
            q_cnt = NC_DSA_TOPK;
        }
        qs.cnt = q_cnt;
        qs.tau_ord = tau_o;
        qs.tau_max_pos = tau_p;
    }
}
#endif // !defined(TT_TRISC_INDEX)

// Prefill-only TRISC command IDs (Track A strictly owns 40..49; Track B owns 50..59; S5B v2 owns 70..89)
#define NC_PF_TRISC_MOE_GEMM 40u
#define NC_PF_TRISC_SP_RS_WW 41u
#define NC_PF_TRISC_SP_WR_BLK 42u
#define NC_PF_TRISC_MOE_EXP_RED 43u
#define NC_PF_TRISC_PF_WR_MATCH 70u
#define NC_PF_TRISC_PF_DSA_LN_WPROJ 71u
#define NC_PF_TRISC_MOE_GEMM_MT 72u
#define NC_PF_TRISC_SP_WW_WR 73u
#define NC_PF_TRISC_SP_WW_WR2 74u
#define NC_PF_TRISC_GDP_DB_ABLK 77u

// Descriptor at NC_PF_OP_ADDR for NC_PF_TRISC_MOE_GEMM:
//   Single-unpack-W SrcA reuse across ALL rg (<= 16, m_rows <= 128) row-groups + direct-pack w1/w2!
//   X input layout: [q = 0..k_tiles/4 - 1][g = 0..rg - 1][4 K-tiles of 8x16 BF16] (1,024 B per (q, g)).
struct alignas(64) NcPfMoeGemmDesc {
    uint32_t go;
    uint32_t num_strips;   // e.g. 64 (w1), 48 (w2)
    uint32_t k_tiles;      // multiple of 4 (48 w1, 64 w2, 192 gate)
    uint32_t wfmt;         // NC_WFMT_BFP8 or NC_WFMT_BFP4
    uint32_t m_rows;       // 1..128
    uint32_t rg;           // (m_rows + 7) >> 3  (1..16)
    uint32_t act_mode;     // 0=FP32, 1=clamped_relu2->BF16, 2=row_scale->FP32, 3=RNE BF16, 4=row_scale->RNE BF16
    uint32_t x_l1_base;    // tiled X base in shared L1
    uint32_t out_l1_base;  // direct-pack destination base in shared L1
    uint32_t out_mode;     // 0=g_major: out_base + (g*out_s_stride + s)*tile_b;
                           // 1=w1_to_w2: out_base + ((s>>2)*rg + g)*1024 + (s&3)*256
    uint32_t out_s_stride; // for out_mode==0: strip stride per g (e.g. 48 for w2)
    uint32_t scales_l1;    // for act_mode==2|4: L1 address of float row_scales[rg*8] (0-padded)
    uint32_t w_ring_base;  // W_RING base in shared L1
    volatile uint32_t sem_init_done;
    volatile uint32_t w_ready;
    volatile uint32_t w_free;
    uint32_t w_ring_stride; // 0 => default NC_DEC_W_RING_STRIDE; else custom 16B-aligned slot stride (e.g. 0x4800)
};
static_assert(sizeof(NcPfMoeGemmDesc) <= 256u);
static_assert(NC_PF_OP_ADDR + sizeof(NcPfMoeGemmDesc) <= NC_DEC_SYNC_GO_ADDR);

// Descriptor at NC_PF_OP_ADDR (aliased disjointly per command) for Sequence-Parallel 64x64 blocked SFPU ops
// and MoE reduction ops:
//   NC_PF_TRISC_SP_RS_WW    : 4-way BF16 AR sum + 3-stream Wide-Write (single or batched `count` blocks!)
//   NC_PF_TRISC_SP_WR_BLK   : mode=0 Pass 1 (3-stream wide-read -> h + 64-row FP32 sum_sq, single or batched)
//                             mode=1 Pass 3 (h * inv_rms[64] * nw_4r[4] -> RNE BF16 A_blk, single or batched)
//                             mode=2 Pass 2 (reduce p[2] <= 48 blocks of 64 FP32 sum_sq -> rsqrt inv_rms[64] FP32)
//   NC_PF_TRISC_MOE_EXP_RED : mode=0 Batched 10-way BF16 ExpOut (48 rows) -> exact FP32 sum -> RNE BF16
//                             mode=1 Batched 2-way BF16 O_blk + u_shared_blk (256 rows) -> RNE BF16
struct alignas(64) NcPfSpDesc {
    uint32_t op;
    uint32_t mode;
    uint32_t u_l1[4]; // SP_RS_WW: 4 chip O_blk shards; SP_WR_BLK m1 batched: u_l1[0] = inv_rms_ptrs_l1[count]
    uint32_t r_l1[3]; // SP_RS_WW / SP_WR_BLK m0: 3 stream blocks (batched stride: +0x6000 per slot!)
    uint32_t out0_l1; // SP_WR_BLK: m0 h_blk, m1 a_blk, m2 inv_rms[64]; MOE_EXP_RED: out ring
    uint32_t src0_l1; // SP_WR_BLK m1: h_blk, m2: sum_sq[n_in, 64]; MOE_EXP_RED: in ring
    uint32_t src1_l1; // SP_WR_BLK m1: nw_4r[4] (1,024 B per block)
    uint32_t aux_l1;  // SP_WR_BLK: m0 sum_sq_64x16 out (4,096 B, 2-slot ring when batched), m1 single inv_rms[64]
    uint32_t p[6];    // SP_RS_WW: {rf0,wf0,rf1,wf1,rf2,wf2}; SP_WR_BLK m0:{a0,a1,a2}, m2:{inv_dim,eps,n_in}
    volatile uint32_t sem_init_done;
    uint32_t count; // <= 1 => legacy single-block mode; > 1 => batched ring mode!
    volatile uint32_t w_ready;
    volatile uint32_t w_free;
    volatile uint32_t o_ready;
    volatile uint32_t o_free;
    uint32_t a[3];    // SP_WW_WR / SP_WW_WR2: readout 0 {alpha0, alpha1, alpha2}
    uint32_t out1_l1; // SP_WW_WR2: readout 1 h_blk base (batched stride +8192)
    uint32_t aux1_l1; // SP_WW_WR2: readout 1 sum_sq_64x16 out (2-slot ring when batched)
    uint32_t a1[3];   // SP_WW_WR2: readout 1 {alpha0, alpha1, alpha2} (sizeof == 192 B <= 256 B)
};
static_assert(sizeof(NcPfSpDesc) <= 256u);
static_assert(NC_PF_OP_ADDR + sizeof(NcPfSpDesc) <= NC_DEC_SYNC_GO_ADDR);

#ifdef NC_TRISC_IDX

#include "ckernel_ops.h"
#include "fw.h"
#include "mm_bench.h"

namespace nc_pf_trisc {

static inline volatile NcPfMoeGemmDesc &moe_desc() {
    return *(volatile NcPfMoeGemmDesc *)NC_PF_OP_ADDR;
}

static inline volatile NcPfSpDesc &sp_desc() {
    return *(volatile NcPfSpDesc *)NC_PF_OP_ADDR;
}

static inline void set_dma_reg(uint32_t value) {
    constexpr uint32_t kGpr = (NC_TRISC_IDX == 0) ? 4u : ((NC_TRISC_IDX == 1) ? 5u : 6u);
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, kGpr * 2u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, kGpr * 2u + 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    constexpr uint32_t kGpr = (NC_TRISC_IDX == 0) ? 4u : ((NC_TRISC_IDX == 1) ? 5u : 6u);
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(kGpr, 0u, uint32_t(base)));
}

static inline void wrcfg_reg(uint32_t reg, uint32_t val) {
    constexpr uint32_t kGpr = (NC_TRISC_IDX == 0) ? 4u : ((NC_TRISC_IDX == 1) ? 5u : 6u);
    set_dma_reg(val);
    tensix_instruction(TT_OP_WRCFG(kGpr, 0u, reg));
}

static inline void wait_tensix(uint32_t wait_mask) {
    constexpr uint32_t kDoneGpr = (NC_TRISC_IDX == 0) ? 60u : ((NC_TRISC_IDX == 1) ? 61u : 62u);
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + kDoneGpr * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, kDoneGpr * 2u));
    while (!*done) {
    }
}

#if NC_TRISC_IDX == 0

// ============================================================================
// 40: NC_PF_TRISC_MOE_GEMM - TRISC0 (Pipelined single-unpack-W SrcA reuse across ALL rg <= 16!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_gemm_trisc0() {
    volatile NcPfMoeGemmDesc &d = moe_desc();
    const uint32_t go = d.go;
    const uint32_t total = d.num_strips;
    const uint32_t k_tiles = d.k_tiles;
    const uint32_t tile_bytes = (d.wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t rg = d.rg;
    const uint32_t x_base = d.x_l1_base;
    const uint32_t w_ring = d.w_ring_base;
    const uint32_t w_stride = (d.w_ring_stride != 0u) ? d.w_ring_stride : NC_DEC_W_RING_STRIDE;
    // Unpack0 BFP chunks are 128 tiles (MUST NOT split a chunk's exponent header on Unpack0!).
    // Unpack1 Z-counter is 10-bit (max 1023): re-base Unpack1 every u1_chunk K-tiles so u1_chunk * rg <= 1023!
    const uint32_t u1_chunk = (rg > 12u) ? 32u : ((rg > 6u) ? 64u : 128u);

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SETDMAREG(0u, 0u, 0u, TT_MM_UNPACKED_GPR * 2u));
    tensix_instruction(TT_OP_SETDMAREG(0u, 0u, 0u, TT_MM_UNPACKED_GPR * 2u + 1u));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    d.sem_init_done = go;
    FENCE();

    for (uint32_t s = 0u; s < total; ++s) {
        while (d.w_ready <= s) {
            FENCE();
        }
        const uint32_t slot = s & (NC_DEC_W_RING_SLOTS - 1u);
        const uint32_t w_addr = w_ring + slot * w_stride;

        for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
            const uint32_t rem = k_tiles - first_t;
            const uint32_t ct = (rem < 128u) ? rem : 128u;
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
            wrcfg_reg(65u, (ct << 16) | 16u);
            set_base_pipelined(L1Base::Unpack0, w_addr + first_t * tile_bytes);
            set_base_pipelined(L1Base::Unpack1, x_base + (first_t >> 2) * rg * 1024u);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);

            for (uint32_t k = 0u; k < ct; k += 4u) {
                if (k > 0u && (k & (u1_chunk - 1u)) == 0u) {
                    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1));
                    set_base_pipelined(L1Base::Unpack1, x_base + ((first_t + k) >> 2) * rg * 1024u);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 10u);
                    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
                }
                // Unpack W[k..k+3] ONCE into SrcA, then stream ALL rg row-groups of X[q][g] into SrcB!
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                for (uint32_t g = 0u; g < rg; ++g) {
                    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                }
            }
        }
        // Pipelined zero-stall W_RING slot release via THCON GPR (no CPU wait_tensix flush per strip!)
        tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, WAIT_UNPACK0));
        tensix_instruction(TT_OP_SETDMAREG(0u, (s + 1u) & 0xFFFFu, 0u, TT_MM_UNPACKED_GPR * 2u));
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    d.w_free = total;
    FENCE();
}

static inline void sp_init_sems(uint32_t seq) {
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    sp_desc().sem_init_done = seq;
    FENCE();
}

// ============================================================================
// 41 / 73 / 75: Shared SP Wide-Write TRISC0 (2x128-row RS_WW or 4x64-row WW_WR / WW_WR2)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_sp_ww_common_trisc0(bool four_face) {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_u = (d.mode == 1u) ? 1u : ((d.mode == 2u) ? 2u : 4u);
    const bool has_u5 = (d.mode == 3u);
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    const bool batched = (d.count > 1u);
    const uint32_t u0[4] = {d.u_l1[0], d.u_l1[1], d.u_l1[2], d.u_l1[3]};
    const uint32_t u5_0 = d.src0_l1;
    const uint32_t r0[3] = {d.r_l1[0], d.r_l1[1], d.r_l1[2]};
    const uint32_t n_parts = four_face ? 4u : 2u;
    const uint32_t p_rows = four_face ? 64u : 128u;
    const uint32_t p_bytes = four_face ? 2048u : 4096u;

    sp_init_sems(seq);
    nc_vec_trisc::unpack0_cfg_bf16_srca();

    for (uint32_t b = 0u; b < count; ++b) {
        if (batched) {
            while (d.w_ready <= b) {
                FENCE();
            }
        }
        const uint32_t u_off = batched ? ((b & 1u) * 0x8000u) : 0u;
        const uint32_t u5_off = batched ? ((b & 1u) * 0x2000u) : 0u;
        const uint32_t r_off = batched ? ((b % 3u) * 0x6000u) : 0u;
        for (uint32_t p = 0u; p < n_parts; ++p) {
            const uint32_t off = p * p_bytes;
            for (uint32_t w = 0u; w < n_u; ++w) {
                nc_vec_trisc::unpack0_bf16_rows(u0[w] + u_off + off, p_rows);
            }
            if (has_u5) {
                nc_vec_trisc::unpack0_bf16_rows(u5_0 + u5_off + off, p_rows);
            }
            for (uint32_t s = 0u; s < 3u; ++s) {
                nc_vec_trisc::unpack0_bf16_rows(r0[s] + r_off + off, p_rows);
            }
        }
        if (batched) {
            wait_tensix(WAIT_UNPACK0);
            d.w_free = b + 1u;
            FENCE();
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

static inline void run_sp_rs_ww_trisc0() {
    run_sp_ww_common_trisc0(false);
}

static inline void run_sp_ww_wr_trisc0() {
    run_sp_ww_common_trisc0(true);
}

// ============================================================================
// 42: NC_PF_TRISC_SP_WR_BLK - TRISC0
//   mode=0: Pass 1 (single or batched R0..R2 -> h + sum_sq[64])
//   mode=1: Pass 3 (single or batched nw_4r + h -> A_blk)
//   mode=2: Pass 2 (unpack n_in <= 48 FP32 64-float blocks -> Dst[0..n_in*4-1])
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_sp_wr_blk_trisc0() {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    const bool batched = (d.count > 1u);

    sp_init_sems(seq);
    if (mode == 0u) {
        const uint32_t r0[3] = {d.r_l1[0], d.r_l1[1], d.r_l1[2]};
        nc_vec_trisc::unpack0_cfg_bf16_srca();
        for (uint32_t b = 0u; b < count; ++b) {
            if (batched) {
                while (d.w_ready <= b) {
                    FENCE();
                }
            }
            const uint32_t r_off = batched ? ((b & 1u) * 0x6000u) : 0u;
            for (uint32_t f = 0u; f < 4u; ++f) {
                const uint32_t foff = r_off + f * 2048u; // 64 BF16 rows = 2,048 B
                nc_vec_trisc::unpack0_bf16_rows(r0[0] + foff, 64u);
                nc_vec_trisc::unpack0_bf16_rows(r0[1] + foff, 64u);
                nc_vec_trisc::unpack0_bf16_rows(r0[2] + foff, 64u);
            }
            if (batched) {
                wait_tensix(WAIT_UNPACK0);
                d.w_free = b + 1u;
                FENCE();
            }
        }
    } else if (mode == 1u) {
        const uint32_t src0_base = d.src0_l1;
        const uint32_t src1_base = d.src1_l1;
        const uint32_t nw_ptrs_addr = d.u_l1[1];
        const auto *nw_ptrs = (const volatile uint32_t *)nw_ptrs_addr;
        for (uint32_t b = 0u; b < count; ++b) {
            if (b > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE,
                                                 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
            }
            nc_vec_trisc::unpack0_cfg_f32_direct(true);
            if (nw_ptrs_addr != 0u) {
                // Direct 1-block unpack of 4 faces x 16 FP32 from nw_l1 into Dst[192..195] (TRISC1 expands 4x!)
                const uint32_t nw_ptr = batched ? nw_ptrs[b] : src1_base;
                nc_vec_trisc::unpack0_f32_to_dst(nw_ptr, 1u, 192u);
            } else {
                nc_vec_trisc::unpack0_f32_to_dst(src1_base + b * 1024u, 4u, 192u);
            }
            nc_vec_trisc::unpack0_cfg_bf16_srca();
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            nc_vec_trisc::unpack0_bf16_rows(src0_base + b * 8192u, 256u);
        }
    } else {
        // mode == 2: Pass 2 RMSNorm reduction across n_in <= 48 64-float blocks in Dst[0..n_in*4-1]
        const uint32_t n_in = d.p[2];
        nc_vec_trisc::unpack0_cfg_f32_direct(true);
        nc_vec_trisc::unpack0_f32_to_dst(d.src0_l1, n_in, 0u);
        nc_vec_trisc::unpack0_cfg_bf16_srca();
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

// ============================================================================
// 43: NC_PF_TRISC_MOE_EXP_RED - TRISC0
//   mode=0: Batched 10-way BF16 ExpOut (48 rows x 10) -> RNE BF16
//   mode=1: Batched 2-way BF16 O_blk + u_shared_blk (256 rows x 2) -> RNE BF16
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_exp_red_trisc0() {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    const bool batched = (d.count > 1u);
    const uint32_t src_base = d.src0_l1;

    sp_init_sems(seq);
    nc_vec_trisc::unpack0_cfg_bf16_srca();

    for (uint32_t b = 0u; b < count; ++b) {
        if (batched) {
            while (d.w_ready <= b) {
                FENCE();
            }
        }
        const uint32_t in_b = src_base + (batched ? ((b & 1u) * 0x4000u) : 0u);
        if (mode == 0u) {
            for (uint32_t ks = 0u; ks < NC_TOP_K; ++ks) {
                nc_vec_trisc::unpack0_bf16_rows(in_b + ks * 1536u, 48u);
            }
        } else {
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t off = half * 4096u;
                nc_vec_trisc::unpack0_bf16_rows(in_b + off, 128u);
                nc_vec_trisc::unpack0_bf16_rows(in_b + 0x2000u + off, 128u);
            }
        }
        if (batched) {
            wait_tensix(WAIT_UNPACK0);
            d.w_free = b + 1u;
            FENCE();
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

// ============================================================================
// 72: NC_PF_TRISC_MOE_GEMM_MT - TRISC0 (4-strip x 64-row 64x64 outer-product!)
//   Unpacks 1 BFP4/BFP8 16x16 face from each of 4 strips (s0..s3) into SrcA[0,16,32,48]
//   and 1 64x16 BF16 slice (or m_rg*8x16 for partial M-block) into SrcB (8-slot W_RING).
//   For bs > 64 (m_blks == 2), SrcA is reused across BOTH mb=0 and mb=1!
// ============================================================================
[[gnu::always_inline]] static inline void mt_ten_emit(uint32_t op) {
    PHYS_WR32(TENSIX_INST_BASE, op);
}

static inline void mt_set_base_unp0(uint32_t lo_op, uint32_t hi_op) {
    mt_ten_emit(lo_op);
    mt_ten_emit(hi_op);
    TTI_WRCFG(0u, 0u, uint32_t(L1Base::Unpack0));
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_moe_gemm_mt_trisc0() {
    volatile NcPfMoeGemmDesc &d = moe_desc();
    const uint32_t go = d.go;
    const uint32_t total = d.num_strips;
    const uint32_t n_blks = total >> 2;
    const uint32_t k_tiles = d.k_tiles;
    const uint32_t rg = d.rg;
    const uint32_t m_blks = (rg > 8u) ? 2u : 1u;
    const uint32_t m_rg0 = (rg > 8u) ? 8u : rg;
    const uint32_t x_base = d.x_l1_base;
    const uint32_t w_ring = d.w_ring_base;
    const uint32_t w_stride = (d.w_ring_stride != 0u) ? d.w_ring_stride : NC_DEC_W_RING_STRIDE;
    const uint32_t ring_slots = (d.out_mode >= 8u) ? d.out_mode : 8u;
    const uint32_t ring_mask = ring_slots - 1u;

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    mt_ten_emit(TT_OP_SETADCXX(2u, m_rg0 * 128u - 1u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    TTI_SEMINIT(15u, 2u, NC_SEM_EMPTY);
    TTI_SEMINIT(15u, 0u, NC_SEM_FILLED);
    mt_ten_emit(TT_OP_SETDMAREG(0u, 0u, 0u, TT_MM_UNPACKED_GPR * 2u));
    mt_ten_emit(TT_OP_SETDMAREG(0u, 0u, 0u, TT_MM_UNPACKED_GPR * 2u + 1u));
    wrcfg_reg(65u, (k_tiles << 16) | 16u);
    set_base_pipelined(L1Base::Unpack1, x_base);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    d.sem_init_done = go;
    FENCE();

    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t s_end = (nb + 1u) * 4u;
        while (d.w_ready < s_end) {
            FENCE();
        }
        // Preload 4 strip L1 bases into Tensix GPR 8..11 ONCE per N-block (0 SETDMAREG inside k-loop!)
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t b = (w_ring + ((nb * 4u + s) & ring_mask) * w_stride) / 16u - 1u;
            const uint32_t r16 = (8u + s) * 2u;
            mt_ten_emit(TT_OP_SETDMAREG(0u, b & 0xFFFFu, 0u, r16));
            mt_ten_emit(TT_OP_SETDMAREG(0u, b >> 16, 0u, r16 + 1u));
        }

        TTI_STALLWAIT(1u, WAIT_UNPACK0 | WAIT_UNPACK1);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 1u);

        if (m_blks == 1u) {
            TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 2u);
            for (uint32_t k = 0u; k < k_tiles; ++k) {
                // Strip 0: SETADC + UNPACR(1) + INCADCXY fill WRCFG->UNPACR(0) 3-cyc delay (0 NOPs!)
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 0u);
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                // Strip 1 -> SrcA[16..31]
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 16u);
                TTI_NOP;
                TTI_NOP;
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                // Strip 2 -> SrcA[32..47]
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 32u);
                TTI_NOP;
                TTI_NOP;
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                // Strip 3 -> SrcA[48..63] (SetDatValid=1 commits SrcA[0..63], then ch0_z += 1!)
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                TTI_WRCFG(11u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 48u);
                TTI_NOP;
                TTI_NOP;
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
            }
        } else {
            for (uint32_t k = 0u; k < k_tiles; ++k) {
                // Strip 0 -> SrcA[0..15]
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 0u);
                TTI_NOP;
                TTI_NOP;
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                // Launch Unpack1(mb=0, k) in parallel with Strips 0..3
                TTI_STALLWAIT(1u, WAIT_UNPACK1);
                mt_ten_emit(TT_OP_SETADC(2u, 0u, 1u, k));
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

                // Strip 1 -> SrcA[16..31]
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 16u);
                TTI_NOP;
                TTI_NOP;
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                // Strip 2 -> SrcA[32..47]
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 32u);
                TTI_NOP;
                TTI_NOP;
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                // Strip 3 -> SrcA[48..63] (SetDatValid=1 commits SrcA[0..63], then ch0_z += 1!)
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                TTI_WRCFG(11u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 48u);
                TTI_NOP;
                TTI_NOP;
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);

                // Launch Unpack1(mb=1, k) while FPU runs mb=0 (SrcA reused!)
                TTI_STALLWAIT(1u, WAIT_UNPACK1);
                mt_ten_emit(TT_OP_SETADC(2u, 0u, 1u, k_tiles + k));
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
        // Release all 4 W_RING slots of N-block nb via THCON GPR (zero CPU stall!)
        TTI_STALLWAIT(STALL_THCON, WAIT_UNPACK0);
        mt_ten_emit(TT_OP_SETDMAREG(0u, s_end & 0xFFFFu, 0u, TT_MM_UNPACKED_GPR * 2u));
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    d.w_free = total;
    FENCE();
}

// ============================================================================
// 77: NC_PF_TRISC_GDP_DB_ABLK - TRISC0 (Direct 64-tok A_blk HiFi4 MVMUL for w_decay + w_beta!)
//   Reads 2 BF16 W strips (192x16x16 each) into SrcA[0..31] and 64x16 BF16 A_blk faces directly
//   into SrcB[0..63] with streaming d.w_ready overlap (ZERO BRISC copy, 64x fewer DRAM reads!).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_ablk_trisc0() {
    volatile NcGdpOpDesc &d = *(volatile NcGdpOpDesc *)NC_GDP_OP_ADDR;
    const uint32_t seq = d.op;
    const uint32_t w_base = d.addr0;
    const uint32_t x_base = d.addr1;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);

    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (16u << 16) | 0x10u | bf16);
    wrcfg_reg(65u, (32u << 16) | 16u);
    wrcfg_reg(72u, bf16 | (1u << 8));
    wrcfg_reg(73u, 0x03u);
    wrcfg_reg(86u, (16u << 16) | 16u);
    wrcfg_reg(112u, (1024u << 16) | 0x10u | bf16);
    wrcfg_reg(113u, 0x08u);
    wrcfg_reg(120u, bf16);
    wrcfg_reg(121u, 0x03u);
    TTI_SETC16(5u, 4u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    TTI_SETADCXX(2u, 1023u, 0u);
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    mt_ten_emit(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    mt_ten_emit(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    d.sem_init_done = seq;
    FENCE();

    // Chunk by 32 K-tiles (16 KiB W, 64 KiB X) so Unpack0/Unpack1 ADC offsets stay strictly < 64 KiB!
    // Unpack0 ch1_y uses 16-byte units (= 8 BF16 elements), so 16 SrcA rows of BF16 (512 B) = ch1_y 32!
    for (uint32_t k0 = 0u; k0 < 192u; k0 += 32u) {
        while (d.w_ready < k0 + 32u) {
            FENCE();
        }
        const uint32_t b0 = (w_base + k0 * 512u) / 16u - 1u;
        const uint32_t b1 = (w_base + (192u + k0) * 512u) / 16u - 1u;
        const uint32_t lo0 = TT_OP_SETDMAREG(0u, b0 & 0xFFFFu, 0u, 0u);
        const uint32_t hi0 = TT_OP_SETDMAREG(0u, b0 >> 16, 0u, 1u);
        const uint32_t lo1 = TT_OP_SETDMAREG(0u, b1 & 0xFFFFu, 0u, 0u);
        const uint32_t hi1 = TT_OP_SETDMAREG(0u, b1 >> 16, 0u, 1u);

        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
        set_base_pipelined(L1Base::Unpack1, x_base + k0 * 2048u);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;

        for (uint32_t lk = 0u; lk < 32u; ++lk) {
            const uint32_t adc_k = TT_OP_SETADC(1u, 0u, 2u, lk);

            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            mt_set_base_unp0(lo0, hi0);
            mt_ten_emit(adc_k);
            TTI_SETADC(1u, 1u, 1u, 0u);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

            mt_ten_emit(TT_OP_SETADC(2u, 0u, 1u, lk));
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            mt_set_base_unp0(lo1, hi1);
            mt_ten_emit(adc_k);
            TTI_SETADC(1u, 1u, 1u, 32u);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
}

#elif NC_TRISC_IDX == 1

// Preload RelMinimax[5/4] rational clamped_relu2 constants ONCE per GEMM into L6, L7, L11..L14:
//   c(x) = 16 * tanh(max(x, 0) / 16) on xc = min(max(x, 0), 80.0f), v = xc * xc:
//   c(x) = xc * (A0 + v * (A1 + v)) / (A0 + v * (B1 + B2 * v))   (max rel err 5.7e-5 exact, 1.2e-4 w/ 7b rcp + 1-NR!)
static inline void sfpu_init_relu2_minimax54_consts() {
    nc_vec_trisc::sfpu_load_imm32(0u, 0x4CB86528u); // L11 = A0 = 96676160.0f
    TTI_SFPCONFIG(0u, 11u, 0u);
    nc_vec_trisc::sfpu_load_imm32(0u, 0x47178D34u); // L12 = A1 = 38797.203125f
    TTI_SFPCONFIG(0u, 12u, 0u);
    nc_vec_trisc::sfpu_load_imm32(0u, 0x4820BC83u); // L13 = B1 = 164594.046875f
    TTI_SFPCONFIG(0u, 13u, 0u);
    nc_vec_trisc::sfpu_load_imm32(0u, 0x419847FBu); // L14 = B2 = 19.0351467f
    TTI_SFPCONFIG(0u, 14u, 0u);
    TTI_SFPLOADI(6u, 0u, 0x4000u); // L6 = 2.0f
    TTI_SFPLOADI(7u, 0u, 0x42A0u); // L7 = 80.0f
}

// 2-vector interleaved 36-op (18.0 ops/vec!) RelMinimax[5/4] clamped_relu2 on (L0, L3) -> (L0, L3).
// ZERO SFPLOADI inside loop, ZERO RAW stalls (2-cycle interleaved), exact 2-cycle Blackhole SFPSWAP spacing!
// Assumes L6=2.0f, L7=80.0f, L11..L14 preloaded via sfpu_init_relu2_minimax54_consts(). Clobbers L0..L5.
static inline void sfpu_relu2_minimax54_pair_l0_l3() {
    // 1. xc = min(max(x, 0.0f), 80.0f) -> L1 (A), L4 (B)
    TTI_SFPMOV(0u, 9u, 1u, 0u);
    TTI_SFPMOV(0u, 9u, 4u, 0u);
    TTI_SFPSWAP(0u, 1u, 0u, 9u); // L0 = max(A, 0) [2-cyc SFPSWAP hazard]
    TTI_SFPSWAP(0u, 4u, 3u, 9u); // L3 = max(B, 0) [2-cyc SFPSWAP hazard]
    TTI_SFPNOP;                  // drain A (2 cyc before L1 write), B (2 cyc before L4 write)
    TTI_SFPMOV(0u, 7u, 1u, 0u);  // L1 = 80.0f
    TTI_SFPMOV(0u, 7u, 4u, 0u);  // L4 = 80.0f
    TTI_SFPSWAP(0u, 1u, 0u, 9u); // L1 = xc_A = min(max(A, 0), 80) [2-cyc SFPSWAP hazard]
    TTI_SFPSWAP(0u, 4u, 3u, 9u); // L4 = xc_B = min(max(B, 0), 80) [2-cyc SFPSWAP hazard]
    TTI_SFPNOP;                  // drain A (2 cyc before L1 read), B (2 cyc before L4 read)
    // 2. v = xc * xc -> L0 (A), L3 (B)
    TTI_SFPMUL(1u, 1u, 9u, 0u, 0u);
    TTI_SFPMUL(4u, 4u, 9u, 3u, 0u);
    // 3. num = xc * (A0 + v * (A1 + v)) -> L1 (A), L4 (B)
    TTI_SFPADD(10u, 0u, 12u, 2u, 0u);
    TTI_SFPADD(10u, 3u, 12u, 5u, 0u);
    TTI_SFPMAD(0u, 2u, 11u, 2u, 0u);
    TTI_SFPMAD(3u, 5u, 11u, 5u, 0u);
    TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);
    TTI_SFPMUL(4u, 5u, 9u, 4u, 0u);
    // 4. den = A0 + v * (B1 + B2 * v) -> L0 (A), L3 (B)
    TTI_SFPMAD(0u, 14u, 13u, 2u, 0u);
    TTI_SFPMAD(3u, 14u, 13u, 5u, 0u);
    TTI_SFPMAD(0u, 2u, 11u, 0u, 0u);
    TTI_SFPMAD(3u, 5u, 11u, 3u, 0u);
    // 5. rcp = 1-step NR(SFPARECIP(den)) -> L2 (A), L5 (B) (L0/L3 overwritten -> keep den? No, save err via 2-step if needed; first fix arg2=3u!)
    TTI_SFPARECIP(0u, 0u, 2u, 0u);
    TTI_SFPARECIP(0u, 3u, 5u, 0u);
    TTI_SFPMAD(0u, 2u, 6u, 0u, 1u); // L0 = 2.0f - den_A * r0_A
    TTI_SFPMAD(3u, 5u, 6u, 3u, 1u); // L3 = 2.0f - den_B * r0_B
    TTI_SFPMUL(2u, 0u, 9u, 2u, 0u);
    TTI_SFPMUL(5u, 3u, 9u, 5u, 0u);
    // 6. c = RNE_BF16(num * rcp), y = RNE_BF16(c * c) -> L0 (A), L3 (B)
    TTI_SFPMUL(1u, 2u, 9u, 0u, 0u);
    TTI_SFPMUL(4u, 5u, 9u, 3u, 0u);
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
    TTI_SFP_STOCH_RND(0u, 0u, 3u, 3u, 3u, 1u);
    TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
    TTI_SFPMUL(3u, 3u, 9u, 3u, 0u);
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
    TTI_SFP_STOCH_RND(0u, 0u, 3u, 3u, 3u, 1u);
}

// ============================================================================
// 40: NC_PF_TRISC_MOE_GEMM - TRISC1 (4 REPLAY slots, SrcA W-reuse, 1..16 rg, act_mode 0..4!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_gemm_trisc1() {
    volatile NcPfMoeGemmDesc &d = moe_desc();
    const uint32_t go = d.go;
    const uint32_t total = d.num_strips;
    const uint32_t quads = d.k_tiles >> 2;
    const uint32_t rg = d.rg;
    const uint32_t act_mode = d.act_mode;
    const bool has_scale = (act_mode == 2u || act_mode == 4u);
    const bool use_dst_scales = has_scale && (rg <= 12u);
    const uint32_t n_ph = (d.wfmt == NC_WFMT_BFP4) ? 1u : 2u;
    const uint32_t rep_len = n_ph * 4u;

    TTI_SETC16(14u, 0x0810u);
    TTI_SETC16(30u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    // Record 4 REPLAY programs across slots 0..31:
    //   half 0 (db=0):   slot 0 = clear_dvalid 2 (keep SrcA, clear SrcB), slot 8  = clear_dvalid 3 (clear both)
    //   half 1 (db=256): slot 16 = clear_dvalid 2 (keep SrcA, clear SrcB), slot 24 = clear_dvalid 3 (clear both)
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t db = h ? 256u : 0u;
        for (uint32_t cl = 0u; cl < 2u; ++cl) {
            const uint32_t slot = h * 16u + cl * 8u;
            const uint32_t clr = cl ? 3u : 2u;
            tensix_instruction(TT_OP_REPLAY(slot, rep_len, 0u, 1u));
            for (uint32_t p = 0u; p < n_ph; ++p) {
                const bool last = (p + 1u == n_ph);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, db + 0u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, db + 8u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, db + 0u));
                tensix_instruction(TT_OP_MVMUL(last ? clr : 0u, 0u, last ? 7u : 4u, db + 8u));
            }
        }
    }

    TTI_SFPENCC(0u, 0u, 0u, 10u);
    const auto *sc = (const volatile uint32_t *)d.scales_l1;
    if (act_mode == 1u) {
        sfpu_init_relu2_minimax54_consts();
    } else if (use_dst_scales) {
        // Pre-transpose row_scales[0..rg*8-1] into disjoint free Dst rows:
        //   g = 0..7 -> Dst[192..255], g = 8..11 -> Dst[448..479]
        for (uint32_t g = 0u; g < rg; ++g) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                nc_vec_trisc::sfpu_load_imm32(k, sc[g * 8u + k]);
            }
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            const uint32_t sdb = (g < 8u) ? (192u + g * 8u) : (448u + (g - 8u) * 8u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, sdb));
            tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, sdb + 4u));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (d.sem_init_done != go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t s = 0u; s < total; ++s) {
        const uint32_t db = half ? 256u : 0u;
        const uint32_t zb_base = half ? 16u : 0u;
        const uint32_t slot_keep = half ? 16u : 0u;
        const uint32_t slot_clr = slot_keep + 8u;

        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        if (use_dst_scales) {
            for (uint32_t g = 0u; g < rg; ++g) {
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb_base + g));
            }
        } else {
            tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, half));
        }

        for (uint32_t q = 0u; q < quads; ++q) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t g = 0u; g + 1u < rg; ++g) {
                tensix_instruction(TT_OP_REPLAY(slot_keep, rep_len, 0u, 0u));
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            tensix_instruction(TT_OP_REPLAY(slot_clr, rep_len, 0u, 0u));
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);

        for (uint32_t g = 0u; g < rg; ++g) {
            const uint32_t gdb = db + g * 16u;
            const uint32_t sdb = (g < 8u) ? (192u + g * 8u) : (448u + (g - 8u) * 8u);
            if (has_scale && !use_dst_scales) {
                // rg > 12: inline SFPTRANSP of 8 row scales -> L3 (rows 0..3), L5 (rows 4..7)
                for (uint32_t k = 0u; k < 8u; ++k) {
                    nc_vec_trisc::sfpu_load_imm32(k, sc[g * 8u + k]);
                }
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                TTI_SFPMOV(0u, 0u, 3u, 2u);
                TTI_SFPMOV(0u, 4u, 5u, 2u);
            }
            if (act_mode == 1u) {
                for (uint32_t eo = 0u; eo < 8u; eo += 4u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, gdb + eo));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, gdb + 8u + eo));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, gdb + eo + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, gdb + 8u + eo + 2u));
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    TTI_SFPADD(10u, 3u, 5u, 3u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 3u, 3u, 3u, 1u);
                    sfpu_relu2_minimax54_pair_l0_l3();
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, gdb + eo));
                    tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, gdb + eo + 2u));
                }
            } else {
                for (uint32_t eo = 0u; eo < 8u; eo += 2u) {
                    if (use_dst_scales && (eo == 0u || eo == 4u)) {
                        tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, sdb + eo));
                    }
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, gdb + eo));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, gdb + 8u + eo));
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    if (has_scale) {
                        if (use_dst_scales || eo >= 4u) {
                            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                        } else {
                            TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
                        }
                        if (act_mode == 4u) {
                            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        }
                    } else if (act_mode == 3u) {
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    }
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, gdb + eo));
                }
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        half ^= 1u;
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 41: NC_PF_TRISC_SP_RS_WW - TRISC1 (Single or batched 4-way BF16 AR + 3-stream Wide-Write)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_sp_rs_ww_trisc1() {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_u = (d.mode == 1u) ? 1u : ((d.mode == 2u) ? 2u : 4u);
    const bool has_u5 = (d.mode == 3u);
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    uint32_t rf[3], wf[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        rf[s] = d.p[s * 2u + 0u];
        wf[s] = d.p[s * 2u + 1u];
    }

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    // Pre-record all 3 REPLAY programs across slots 0..31 once for the entire batch!
    //   slot 0  (8 instr):  Dst[0..127] += Dst[128..255]
    //   slot 8  (10 instr): Dst[0..127] = rne_bf16(Dst[0..127] + Dst[128..255])
    //   slot 18 (12 instr): Dst[128..255] = rne_bf16(L4 * Dst[128..255] + L5 * Dst[0..127])
    TTI_REPLAY(0u, 8u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 128u);
    TTI_SFPLOAD(3u, 3u, 0u, 130u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);

    TTI_REPLAY(8u, 10u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 128u);
    TTI_SFPLOAD(3u, 3u, 0u, 130u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);

    TTI_REPLAY(18u, 12u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 128u);
    TTI_SFPLOAD(2u, 3u, 0u, 2u);
    TTI_SFPLOAD(3u, 3u, 0u, 130u);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
    TTI_SFPMAD(0u, 5u, 1u, 1u, 0u);
    TTI_SFPMAD(2u, 5u, 3u, 3u, 0u);
    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
    TTI_SFP_STOCH_RND(0u, 0u, 3u, 3u, 3u, 1u);
    TTI_SFPSTORE(1u, 3u, 0u, 128u);
    TTI_SFPSTORE(3u, 3u, 0u, 130u);

    for (uint32_t b = 0u; b < count; ++b) {
        for (uint32_t half = 0u; half < 2u; ++half) {
            // 1. n_u-way BF16 sum (1=local, 2=u_up+u_shared, 4=AR) -> u_bf in Dst[0..127]
            nc_vec_trisc::mova2d_chunks(128u, 0u);
            for (uint32_t w = 1u; w < n_u; ++w) {
                nc_vec_trisc::mova2d_chunks(128u, 128u);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                const uint32_t rslot = (w + 1u == n_u) ? 8u : 0u;
                const uint32_t rlen = (w + 1u == n_u) ? 10u : 8u;
                tensix_instruction(TT_OP_REPLAY(rslot, rlen, 0u, 0u));
                for (uint32_t k = 1u; k < 32u; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    tensix_instruction(TT_OP_REPLAY(rslot, rlen, 0u, 0u));
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }
            if (has_u5) {
                nc_vec_trisc::mova2d_chunks(128u, 128u);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_REPLAY(8u, 10u, 0u, 0u);
                for (uint32_t k = 1u; k < 32u; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(8u, 10u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }

            // 2. 3-stream Wide-Write: R_new[s] = bf16(r_f[s] * R[s] + w_f[s] * u_bf) in Dst[128..255]
            for (uint32_t s = 0u; s < 3u; ++s) {
                nc_vec_trisc::mova2d_chunks(128u, 128u);
                nc_vec_trisc::sfpu_load_imm32(4u, rf[s]);
                nc_vec_trisc::sfpu_load_imm32(5u, wf[s]);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_REPLAY(18u, 12u, 0u, 0u);
                for (uint32_t k = 1u; k < 32u; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(18u, 12u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
            }
        }
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 73 / 74: NC_PF_TRISC_SP_WW_WR (dual=false) & NC_PF_TRISC_SP_WW_WR2 (dual=true) - TRISC1
//   Fused Single-Pass SP Wide-Write + 1 or 2 Wide-Read Pass-1 Readouts (100% bit-exact!).
//   Dst map: [0..63]=u_acc, [64..127]=R0/R2, [128..191]=H0, [192..255]=R1/u_tmp,
//            [256..319]=ssq0_acc, [320..383]=H1 (then ssq0_out), [384..447]=ssq1_acc, [448..511]=ssq1_out.
//   Putting u_tmp in Dst[192..255] overlaps ALL next-face u_add with TRISC2's s=2 (and ssq) pack!
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static void run_sp_ww_wr_trisc1(bool dual = false) {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_u = (d.mode == 1u) ? 1u : ((d.mode == 2u) ? 2u : 4u);
    const bool has_u5 = (d.mode == 3u);
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    uint32_t rf[3], wf[3], af0[3], af1[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        rf[s] = d.p[s * 2u + 0u];
        wf[s] = d.p[s * 2u + 1u];
        af0[s] = d.a[s];
        af1[s] = dual ? d.a1[s] : 0u;
    }

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    auto run_u_add = [](bool do_rnd) {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        const uint32_t rlen = do_rnd ? 10u : 8u;
        const uint32_t op_rep = TT_OP_REPLAY(0u, rlen, 0u, 0u);
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(0u, rlen, 1u, 1u));
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        TTI_SFPLOAD(2u, 3u, 0u, 192u);
        TTI_SFPLOAD(3u, 3u, 0u, 194u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        if (do_rnd) {
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
        }
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(1u, 3u, 0u, 2u);
        for (uint32_t k = 1u; k < 16u; ++k) {
            TTI_INCRWC(0u, 4u, 0u, 0u);
            PHYS_WR32(TENSIX_INST_BASE, op_rep);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    };

    for (uint32_t b = 0u; b < count; ++b) {
        for (uint32_t f = 0u; f < 4u; ++f) {
            // u_add touches ONLY Dst[0..63] and Dst[192..255]: runs 100% overlapped with prev s=2 (or ssq) pack!
            nc_vec_trisc::mova2d_chunks(64u, 0u);
            for (uint32_t w = 1u; w < n_u; ++w) {
                nc_vec_trisc::mova2d_chunks(64u, 192u);
                run_u_add(w + 1u == n_u);
            }
            if (has_u5) {
                nc_vec_trisc::mova2d_chunks(64u, 192u);
                run_u_add(true);
            }

            // Wait for prev face's s=2 pack (f > 0) or prev block's ssq pack (f == 0 && b > 0) before writing R0/H0/H1!
            if (b > 0u || f > 0u) {
                TTI_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u);
                TTI_SEMGET(NC_SEM_P_PACKED);
            }

            for (uint32_t s = 0u; s < 3u; ++s) {
                const uint32_t r_dst = (s == 1u) ? 192u : 64u;
                nc_vec_trisc::mova2d_chunks(64u, r_dst);
                PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(4u, 8u, rf[s] >> 16));
                PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(4u, 10u, rf[s] & 0xFFFFu));
                PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(5u, 8u, wf[s] >> 16));
                PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(5u, 10u, wf[s] & 0xFFFFu));
                PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(6u, 8u, af0[s] >> 16));
                PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(6u, 10u, af0[s] & 0xFFFFu));
                if (dual) {
                    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(0u, 8u, af1[s] >> 16));
                    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(0u, 10u, af1[s] & 0xFFFFu));
                    TTI_SFPCONFIG(0u, 11u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                const uint32_t rlen =
                    (s == 0u) ? (dual ? 20u : 16u) : ((s == 1u) ? (dual ? 24u : 18u) : ((f == 0u) ? 24u : 26u));
                const uint32_t op_rep = TT_OP_REPLAY(0u, rlen, 0u, 0u);
                PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(0u, rlen, 1u, 1u));
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                if (s == 1u) {
                    TTI_SFPLOAD(1u, 3u, 0u, 192u);
                    TTI_SFPLOAD(2u, 3u, 0u, 2u);
                    TTI_SFPLOAD(3u, 3u, 0u, 194u);
                } else {
                    TTI_SFPLOAD(1u, 3u, 0u, 64u);
                    TTI_SFPLOAD(2u, 3u, 0u, 2u);
                    TTI_SFPLOAD(3u, 3u, 0u, 66u);
                }
                TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
                TTI_SFPMAD(0u, 5u, 1u, 1u, 0u);
                TTI_SFPMAD(2u, 5u, 3u, 3u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 3u, 3u, 3u, 1u);
                if (s == 1u) {
                    TTI_SFPSTORE(1u, 3u, 0u, 192u);
                    TTI_SFPSTORE(3u, 3u, 0u, 194u);
                } else {
                    TTI_SFPSTORE(1u, 3u, 0u, 64u);
                    TTI_SFPSTORE(3u, 3u, 0u, 66u);
                }
                if (s == 0u) {
                    TTI_SFPMUL(1u, 6u, 9u, 0u, 0u);
                    TTI_SFPMUL(3u, 6u, 9u, 2u, 0u);
                    TTI_SFPSTORE(0u, 3u, 0u, 128u);
                    TTI_SFPSTORE(2u, 3u, 0u, 130u);
                    if (dual) {
                        TTI_SFPMUL(1u, 11u, 9u, 1u, 0u);
                        TTI_SFPMUL(3u, 11u, 9u, 3u, 0u);
                        TTI_SFPSTORE(1u, 3u, 0u, 320u);
                        TTI_SFPSTORE(3u, 3u, 0u, 322u);
                    }
                } else if (s == 1u) {
                    TTI_SFPLOAD(0u, 3u, 0u, 128u);
                    TTI_SFPLOAD(2u, 3u, 0u, 130u);
                    TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
                    TTI_SFPMAD(3u, 6u, 2u, 2u, 0u);
                    TTI_SFPSTORE(0u, 3u, 0u, 128u);
                    TTI_SFPSTORE(2u, 3u, 0u, 130u);
                    if (dual) {
                        TTI_SFPLOAD(0u, 3u, 0u, 320u);
                        TTI_SFPLOAD(2u, 3u, 0u, 322u);
                        TTI_SFPMAD(1u, 11u, 0u, 0u, 0u);
                        TTI_SFPMAD(3u, 11u, 2u, 2u, 0u);
                        TTI_SFPSTORE(0u, 3u, 0u, 320u);
                        TTI_SFPSTORE(2u, 3u, 0u, 322u);
                    }
                } else {
                    TTI_SFPLOAD(0u, 3u, 0u, 128u);
                    TTI_SFPLOAD(2u, 3u, 0u, 130u);
                    TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
                    TTI_SFPMAD(3u, 6u, 2u, 2u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 128u);
                    TTI_SFPSTORE(2u, 3u, 0u, 130u);
                    if (f == 0u) {
                        TTI_SFPMUL(0u, 0u, 9u, 7u, 0u);
                        TTI_SFPMUL(2u, 2u, 9u, 1u, 0u);
                    } else {
                        TTI_SFPLOAD(7u, 3u, 0u, 256u);
                        TTI_SFPLOAD(1u, 3u, 0u, 258u);
                        TTI_SFPMAD(0u, 0u, 7u, 7u, 0u);
                        TTI_SFPMAD(2u, 2u, 1u, 1u, 0u);
                    }
                    TTI_SFPSTORE(7u, 3u, 0u, 256u);
                    TTI_SFPSTORE(1u, 3u, 0u, 258u);
                }
                for (uint32_t k = 1u; k < 16u; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    PHYS_WR32(TENSIX_INST_BASE, op_rep);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

                // Dual-readout s=2 Pass B: H1 = RNE(H1 + af1[2]*R[2]) + ssq1 += H1^2 (14/16 insns <= 32 REPLAY!)
                if (dual && s == 2u) {
                    const uint32_t rlen2 = (f == 0u) ? 14u : 16u;
                    const uint32_t op_rep2 = TT_OP_REPLAY(0u, rlen2, 0u, 0u);
                    PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(0u, rlen2, 1u, 1u));
                    TTI_SFPLOAD(1u, 3u, 0u, 64u);
                    TTI_SFPLOAD(3u, 3u, 0u, 66u);
                    TTI_SFPLOAD(0u, 3u, 0u, 320u);
                    TTI_SFPLOAD(2u, 3u, 0u, 322u);
                    TTI_SFPMAD(1u, 11u, 0u, 0u, 0u);
                    TTI_SFPMAD(3u, 11u, 2u, 2u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 320u);
                    TTI_SFPSTORE(2u, 3u, 0u, 322u);
                    if (f == 0u) {
                        TTI_SFPMUL(0u, 0u, 9u, 7u, 0u);
                        TTI_SFPMUL(2u, 2u, 9u, 1u, 0u);
                    } else {
                        TTI_SFPLOAD(7u, 3u, 0u, 384u);
                        TTI_SFPLOAD(1u, 3u, 0u, 386u);
                        TTI_SFPMAD(0u, 0u, 7u, 7u, 0u);
                        TTI_SFPMAD(2u, 2u, 1u, 1u, 0u);
                    }
                    TTI_SFPSTORE(7u, 3u, 0u, 384u);
                    TTI_SFPSTORE(1u, 3u, 0u, 386u);
                    for (uint32_t k = 1u; k < 16u; ++k) {
                        TTI_INCRWC(0u, 4u, 0u, 0u);
                        PHYS_WR32(TENSIX_INST_BASE, op_rep2);
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                }

                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                TTI_SEMPOST(NC_SEM_FILLED);
                // s=1 waits s=0 pack (frees Dst[64..127]); s=2 waits s=1 pack (frees Dst[192..255] for next u_add)!
                if (s >= 1u) {
                    TTI_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u);
                    TTI_SEMGET(NC_SEM_P_PACKED);
                }
            }
        }

        // Overlap ssq reduction with f=3 s=2 pack!
        // - dual=false: Dst[320..383] is unused by f=3 s=2 pack -> reduce ssq0 BEFORE waiting P_PACKED!
        // - dual=true:  Dst[448..511] is unused by f=3 s=2 pack -> reduce ssq1 FIRST, wait P_PACKED, then ssq0!
        if (dual) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t g = 0u; g < 16u; ++g) {
                TTI_SFPLOAD(0u, 3u, 0u, 384u);
                TTI_SFPLOAD(1u, 3u, 0u, 386u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                nc_vec_trisc::sfpu_hsum8_l0();
                TTI_SFPSTORE(0u, 3u, 0u, 448u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u);
            TTI_SEMGET(NC_SEM_P_PACKED);
            for (uint32_t g = 0u; g < 16u; ++g) {
                TTI_SFPLOAD(0u, 3u, 0u, 256u);
                TTI_SFPLOAD(1u, 3u, 0u, 258u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                nc_vec_trisc::sfpu_hsum8_l0();
                TTI_SFPSTORE(0u, 3u, 0u, 320u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        } else {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t g = 0u; g < 16u; ++g) {
                TTI_SFPLOAD(0u, 3u, 0u, 256u);
                TTI_SFPLOAD(1u, 3u, 0u, 258u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                nc_vec_trisc::sfpu_hsum8_l0();
                TTI_SFPSTORE(0u, 3u, 0u, 320u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u);
            TTI_SEMGET(NC_SEM_P_PACKED);
        }

        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        TTI_SEMPOST(NC_SEM_FILLED);
        if (b + 1u == count) {
            TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u);
            TTI_SEMGET(NC_SEM_P_PACKED);
        }
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 42: NC_PF_TRISC_SP_WR_BLK - TRISC1
//   mode=0: Pass 1 (single or batched h + sum_sq[64])
//   mode=1: Pass 3 (single or batched norm -> A_blk)
//   mode=2: Pass 2 (48-block sum_sq reduction + sfpu_rsqrt_l0 -> inv_rms[64])
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_sp_wr_blk_trisc1() {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    const bool batched = (d.count > 1u);

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 0u) {
        nc_vec_trisc::sfpu_load_imm32(0u, d.p[2]);
        TTI_SFPCONFIG(0u, 11u, 0u); // L11 = alpha[2]
        nc_vec_trisc::sfpu_load_imm32(4u, d.p[0]);
        nc_vec_trisc::sfpu_load_imm32(5u, d.p[1]);

        for (uint32_t b = 0u; b < count; ++b) {
            for (uint32_t f = 0u; f < 4u; ++f) {
                TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
                nc_vec_trisc::mova2d_64_nostall(0u);
                nc_vec_trisc::mova2d_64_nostall(64u);
                nc_vec_trisc::mova2d_64_nostall(128u);
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);

                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                const uint32_t rlen = (f == 0u) ? 20u : 22u;
                if (f <= 1u) {
                    tensix_instruction(TT_OP_REPLAY(0u, rlen, 1u, 1u));
                    TTI_SFPLOAD(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(1u, 3u, 0u, 64u);
                    TTI_SFPLOAD(2u, 3u, 0u, 2u);
                    TTI_SFPLOAD(3u, 3u, 0u, 66u);
                    TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                    TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
                    TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
                    TTI_SFPMAD(3u, 5u, 2u, 2u, 0u);
                    TTI_SFPLOAD(1u, 3u, 0u, 128u);
                    TTI_SFPLOAD(3u, 3u, 0u, 130u);
                    TTI_SFPMAD(1u, 11u, 0u, 0u, 0u);
                    TTI_SFPMAD(3u, 11u, 2u, 2u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 0u);
                    TTI_SFPSTORE(2u, 3u, 0u, 2u);
                    if (f == 0u) {
                        TTI_SFPMUL(0u, 0u, 9u, 6u, 0u);
                        TTI_SFPMUL(2u, 2u, 9u, 7u, 0u);
                    } else {
                        TTI_SFPLOAD(6u, 3u, 0u, 256u);
                        TTI_SFPLOAD(7u, 3u, 0u, 258u);
                        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                        TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
                    }
                    TTI_SFPSTORE(6u, 3u, 0u, 256u);
                    TTI_SFPSTORE(7u, 3u, 0u, 258u);
                } else {
                    tensix_instruction(TT_OP_REPLAY(0u, rlen, 0u, 0u));
                }
                for (uint32_t k = 1u; k < 16u; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    tensix_instruction(TT_OP_REPLAY(0u, rlen, 0u, 0u));
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
            }

            // Reduce 16 cols/row across Dst[256..319] -> per-row FP32 sum_sq in Dst[320..383]
            for (uint32_t g = 0u; g < 64u; g += 4u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 256u + g));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 258u + g));
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                nc_vec_trisc::sfpu_hsum8_l0();
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 320u + g));
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
    } else if (mode == 1u) {
        uint32_t prev_ir_addr = 0u;
        const auto *ir_ptrs = (const volatile uint32_t *)d.u_l1[0];
        for (uint32_t b = 0u; b < count; ++b) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
            const uint32_t ir_addr = batched ? ir_ptrs[b] : d.aux_l1;
            if (b == 0u || ir_addr != prev_ir_addr) {
                prev_ir_addr = ir_addr;
                const auto *ir = (const volatile uint32_t *)ir_addr;
                for (uint32_t g = 0u; g < 16u; ++g) {
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        nc_vec_trisc::sfpu_load_imm32(k, ir[g * 4u + k]);
                    }
                    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + g * 4u));
                }
            }
            if (d.u_l1[1] != 0u) {
                // Expand 1 unpacked block Dst[192..195] (4 faces x 16 FP32) -> 4x replicated Dst[192..207]!
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_SFPLOAD(0u, 3u, 0u, 192u);
                TTI_SFPLOAD(4u, 3u, 0u, 194u);
                TTI_SFPMOV(0u, 0u, 1u, 2u);
                TTI_SFPMOV(0u, 0u, 2u, 2u);
                TTI_SFPMOV(0u, 0u, 3u, 2u);
                TTI_SFPMOV(0u, 4u, 5u, 2u);
                TTI_SFPMOV(0u, 4u, 6u, 2u);
                TTI_SFPMOV(0u, 4u, 7u, 2u);
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 192u);
                TTI_SFPSTORE(4u, 3u, 0u, 194u);
                TTI_SFPSTORE(1u, 3u, 0u, 196u);
                TTI_SFPSTORE(5u, 3u, 0u, 198u);
                TTI_SFPSTORE(2u, 3u, 0u, 200u);
                TTI_SFPSTORE(6u, 3u, 0u, 202u);
                TTI_SFPSTORE(3u, 3u, 0u, 204u);
                TTI_SFPSTORE(7u, 3u, 0u, 206u);
            }

            for (uint32_t f = 0u; f < 4u; ++f) {
                TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
                nc_vec_trisc::mova2d_64_nostall(0u);
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 192u + f * 4u));
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 194u + f * 4u));
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                if (b == 0u && f == 0u) {
                    TTI_REPLAY(0u, 11u, 1u, 1u);
                    TTI_SFPLOAD(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(1u, 3u, 0u, 2u);
                    TTI_SFPLOAD(2u, 3u, 0u, 256u);
                    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 7u, 9u, 1u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 2u);
                } else {
                    TTI_REPLAY(0u, 11u, 0u, 0u);
                }
                for (uint32_t k = 1u; k < 16u; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(0u, 11u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
            }
            if (b + 1u < count) {
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            }
        }
    } else {
        // mode == 2: Pass 2 SFPU sum of n_in (<= 48) 64-float FP32 blocks + inv_rms = rsqrt(sum * inv_dim + eps)
        const uint32_t n_in = d.p[2];
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        nc_vec_trisc::sfpu_load_imm32(6u, d.p[0]); // L6 = inv_dim
        nc_vec_trisc::sfpu_load_imm32(7u, d.p[1]); // L7 = eps
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        if (n_in > 1u) {
            TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_REPLAY(0u, 4u, 1u, 1u);
            TTI_SFPLOAD(2u, 3u, 0u, 0u);
            TTI_SFPLOAD(3u, 3u, 0u, 2u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
            for (uint32_t k = 2u; k < n_in; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 4u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_SFPMOV(0u, 1u, 5u, 2u);        // L5 = odd-pair sum (preserved across rsqrt!)
        auto rsqrt3_l0 = []() {
            // Exact 3-NR FP32 rsqrt (< 1e-7, matches nc_math::fast_rsqrt in non-SP WIDE_READ!)
            TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
            TTI_SFPLOADI(2u, 8u, 0x5F37u);
            TTI_SFPLOADI(2u, 10u, 0x5A86u);
            TTI_SFPIADD(0u, 2u, 1u, 6u);
            TTI_SFPLOADI(2u, 0u, 0x3F00u);
            TTI_SFPMUL(0u, 2u, 9u, 2u, 0u);
            TTI_SFPLOADI(3u, 0u, 0x3FC0u);
            for (uint32_t it = 0u; it < 3u; ++it) {
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                if (it < 2u) {
                    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                } else {
                    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
                }
            }
        };
        TTI_SFPMAD(0u, 6u, 7u, 0u, 0u);    // L0 = sum0 * inv_dim + eps
        rsqrt3_l0();                       // L0 = rsqrt(L0)
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPMAD(5u, 6u, 7u, 0u, 0u);    // L0 = sum1 * inv_dim + eps
        rsqrt3_l0();                       // L0 = rsqrt(L0)
        TTI_SFPSTORE(0u, 3u, 0u, 2u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 43: NC_PF_TRISC_MOE_EXP_RED - TRISC1
//   mode=0: Batched 10-way BF16 ExpOut (48 rows) -> exact FP32 sum -> RNE BF16
//   mode=1: Batched 2-way BF16 O_blk + u_shared_blk (256 rows) -> RNE BF16
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_exp_red_trisc1() {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t count = (d.count > 1u) ? d.count : 1u;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 0u) {
        // Record REPLAY slot 0 (8 instr: FP32 add) and slot 16 (10 instr: final FP32 add + RNE BF16) once!
        TTI_REPLAY(0u, 8u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        TTI_SFPLOAD(2u, 3u, 0u, 64u);
        TTI_SFPLOAD(3u, 3u, 0u, 66u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(1u, 3u, 0u, 2u);

        TTI_REPLAY(16u, 10u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        TTI_SFPLOAD(2u, 3u, 0u, 64u);
        TTI_SFPLOAD(3u, 3u, 0u, 66u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(1u, 3u, 0u, 2u);

        for (uint32_t b = 0u; b < count; ++b) {
            nc_vec_trisc::mova2d_chunks(48u, 0u);
            for (uint32_t ks = 1u; ks < NC_TOP_K; ++ks) {
                nc_vec_trisc::mova2d_chunks(48u, 64u);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                const uint32_t rslot = (ks + 1u == NC_TOP_K) ? 16u : 0u;
                const uint32_t rlen = (ks + 1u == NC_TOP_K) ? 10u : 8u;
                tensix_instruction(TT_OP_REPLAY(rslot, rlen, 0u, 0u));
                for (uint32_t k = 1u; k < 12u; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    tensix_instruction(TT_OP_REPLAY(rslot, rlen, 0u, 0u));
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
    } else {
        TTI_REPLAY(0u, 10u, 0u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        TTI_SFPLOAD(2u, 3u, 0u, 128u);
        TTI_SFPLOAD(3u, 3u, 0u, 130u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(1u, 3u, 0u, 2u);

        for (uint32_t b = 0u; b < count; ++b) {
            for (uint32_t half = 0u; half < 2u; ++half) {
                nc_vec_trisc::mova2d_chunks(128u, 0u);
                nc_vec_trisc::mova2d_chunks(128u, 128u);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_REPLAY(0u, 10u, 0u, 0u);
                for (uint32_t k = 1u; k < 32u; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(0u, 10u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
            }
        }
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 70: NC_PF_TRISC_PF_WR_MATCH - TRISC1
//   1-core full-row Wide-Read + RMSNorm (n_rows <= 192, multiple of 4) that is
//   100% BIT-FOR-BIT IDENTICAL to SP_WR_BLK (4-face FMA + hsum8 + sequential
//   48-block sum + 3-NR rsqrt3_l0 + RNE BF16 -> ZERO SP vs non-SP rounding diff!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_pf_wr_match_trisc1() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t n_rows = d.n_rows;
    const uint32_t n_blks = n_rows >> 2;
    const uint32_t aux_l1 = d.aux_l1;
    const uint32_t p0 = d.p0_bits;
    const uint32_t p1 = d.p1_bits;
    const uint32_t p2 = d.p2_bits;
    const uint32_t p3 = d.p3_bits;
    const uint32_t p4 = d.p4_bits;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    // Pass 1a: Mix 3 streams -> RNE BF16 h in Dst[0..n_rows-1] (identical to SP_WR_BLK mode=0!)
    nc_vec_trisc::sfpu_load_imm32(0u, p2);
    TTI_SFPCONFIG(0u, 11u, 0u); // L11 = alpha[2]
    nc_vec_trisc::sfpu_load_imm32(4u, p0);
    nc_vec_trisc::sfpu_load_imm32(5u, p1);
    for (uint32_t c0 = 0u; c0 < n_rows; c0 += 64u) {
        const uint32_t nr = (n_rows - c0 < 64u) ? (n_rows - c0) : 64u;
        const uint32_t c_it = nr >> 2;
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        nc_vec_trisc::mova2d_nr_nostall(nr, c0);
        nc_vec_trisc::mova2d_nr_nostall(nr, 192u);
        nc_vec_trisc::mova2d_nr_nostall(nr, 256u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        if (c_it > 0u) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 16u, 1u, 1u);
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, c0 + 0u));
            TTI_SFPLOAD(1u, 3u, 0u, 192u);
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, c0 + 2u));
            TTI_SFPLOAD(3u, 3u, 0u, 194u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 5u, 2u, 2u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u);
            TTI_SFPLOAD(3u, 3u, 0u, 258u);
            TTI_SFPMAD(1u, 11u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 11u, 2u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, c0 + 2u));
            for (uint32_t k = 1u; k < c_it; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 16u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }
    }
    // Release TRISC0 to unpack norm_w into Dst[192..383] WHILE we compute exact SP-matched sum_sq + rsqrt3!
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

    // Pass 1b: Exact SP_WR_BLK 4-face FMA + hsum8 + sequential ks=0..n_blks-1 sum into Dst[400]!
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t ks = 0u; ks < n_blks; ++ks) {
        const uint32_t r = ks << 2;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, r + 2u));
        TTI_SFPMOV(0u, 0u, 1u, 2u);
        TTI_SFPMOV(0u, 0u, 2u, 2u);
        TTI_SFPMOV(0u, 0u, 3u, 2u);
        TTI_SFPMOV(0u, 4u, 5u, 2u);
        TTI_SFPMOV(0u, 4u, 6u, 2u);
        TTI_SFPMOV(0u, 4u, 7u, 2u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
        TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
        TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
        TTI_SFPMAD(3u, 3u, 0u, 0u, 0u);
        TTI_SFPMUL(4u, 4u, 9u, 4u, 0u);
        TTI_SFPMAD(5u, 5u, 4u, 4u, 0u);
        TTI_SFPMAD(6u, 6u, 4u, 4u, 0u);
        TTI_SFPMAD(7u, 7u, 4u, 4u, 0u);
        TTI_SFPADD(10u, 0u, 4u, 0u, 0u);
        nc_vec_trisc::sfpu_hsum8_l0();
        if (ks > 0u) {
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 400u));
            TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
        }
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 400u));
    }

    // Exact same 3-NR rsqrt3_l0(sum * inv_dim + eps) as SP_WR_BLK mode=2 -> L5!
    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 400u));
    nc_vec_trisc::sfpu_load_imm32(6u, p3);
    nc_vec_trisc::sfpu_load_imm32(7u, p4);
    TTI_SFPMAD(0u, 6u, 7u, 0u, 0u);
    TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
    TTI_SFPLOADI(2u, 8u, 0x5F37u);
    TTI_SFPLOADI(2u, 10u, 0x5A86u);
    TTI_SFPIADD(0u, 2u, 1u, 6u);
    TTI_SFPLOADI(2u, 0u, 0x3F00u);
    TTI_SFPMUL(0u, 2u, 9u, 2u, 0u);
    TTI_SFPLOADI(3u, 0u, 0x3FC0u);
    for (uint32_t it = 0u; it < 3u; ++it) {
        TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
        TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
        if (it < 2u) {
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
        } else {
            TTI_SFPMUL(1u, 4u, 9u, 5u, 0u);
        }
    }
    // Broadcast lane-0 3-NR inv_rms (the true hsum8 result) to all 32 lanes via Dst[400] -> aux_l1!
    tensix_instruction(TT_OP_SFPSTORE(5u, 3u, 0u, 400u));
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

    tensix_instruction(TT_OP_SEMWAIT(STALL_THCON | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    wait_tensix(WAIT_SFPU);
    FENCE();
    const uint32_t ir_bits = *(const volatile uint32_t *)aux_l1;
    nc_vec_trisc::sfpu_load_imm32(5u, ir_bits);

    // Wait for norm_w in Dst[192..383], then apply RNE_BF16((h * inv_rms) * nw)!
    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
    if (n_blks > 0u) {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_REPLAY(0u, 12u, 1u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 192u);
        TTI_SFPLOAD(2u, 3u, 0u, 2u);
        TTI_SFPLOAD(3u, 3u, 0u, 194u);
        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
        TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(2u, 3u, 0u, 2u);
        for (uint32_t k = 1u; k < n_blks; ++k) {
            TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_REPLAY(0u, 12u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// Fast BF16-accurate clamped_relu2(L0) -> L0 (deg-3 minimax exp_neg + 1-step NR: < 2e-4 rel err vs 3.9e-3 BF16 ULP!).
// Saves 13 SFPU cycles per 32 elements (~28% faster w1 SFPU epilogue) while matching BF16 output to <= 1 ULP!
// ============================================================================
// 72: NC_PF_TRISC_MOE_GEMM_MT - TRISC1 (64x64 4-strip x 8-rg FPU + 2-vec interleaved RelMinimax[5/4] SFPU!)
// ============================================================================
[[gnu::always_inline]] static inline void mt_tr1_emit(uint32_t op) {
    PHYS_WR32(TENSIX_INST_BASE, op);
}

static inline void mt_set_rwc_dst(uint32_t half) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (half) {
        // INCRWC rwc_d is 4-bit (0..15): 17*15 + 1 = 256!
        for (uint32_t i = 0u; i < 17u; ++i) {
            TTI_INCRWC(0u, 15u, 0u, 0u);
        }
        TTI_INCRWC(0u, 1u, 0u, 0u);
    }
}

template<uint32_t Base, bool DoRne, bool Adv8> static inline void mt_scale_strip_tti() {
    TTI_SFPLOAD(0u, 3u, 0u, Base + 0u);
    TTI_SFPLOAD(1u, 3u, 0u, Base + 2u);
    TTI_SFPLOAD(2u, 3u, 0u, Base + 4u);
    TTI_SFPLOAD(4u, 3u, 0u, Base + 6u);
    TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
    TTI_SFPMUL(1u, 3u, 9u, 1u, 0u);
    TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
    TTI_SFPMUL(4u, 5u, 9u, 4u, 0u);
    if constexpr (DoRne) {
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 4u, 4u, 4u, 1u);
    }
    TTI_SFPSTORE(0u, 3u, 0u, Base + 0u);
    TTI_SFPSTORE(1u, 3u, 0u, Base + 2u);
    if constexpr (Adv8) {
        TTI_SFPSTORE(2u, 3u, 2u, Base + 4u); // RWC_Dst += 4
        TTI_SFPSTORE(4u, 3u, 2u, Base + 2u); // writes (RWC_Dst+4)+(Base+2)=Base+6, then RWC_Dst += 4 (total +8!)
    } else {
        TTI_SFPSTORE(2u, 3u, 0u, Base + 4u);
        TTI_SFPSTORE(4u, 3u, 0u, Base + 6u);
    }
}

template<uint32_t Base, bool Adv8> static inline void mt_relu2_strip_tti() {
    TTI_SFPLOAD(0u, 3u, 0u, Base + 0u);
    TTI_SFPLOAD(3u, 3u, 0u, Base + 2u);
    sfpu_relu2_minimax54_pair_l0_l3();
    TTI_SFPSTORE(0u, 3u, 0u, Base + 0u);
    TTI_SFPSTORE(3u, 3u, 0u, Base + 2u);

    TTI_SFPLOAD(0u, 3u, 0u, Base + 4u);
    TTI_SFPLOAD(3u, 3u, 0u, Base + 6u);
    sfpu_relu2_minimax54_pair_l0_l3();
    if constexpr (Adv8) {
        TTI_SFPSTORE(0u, 3u, 2u, Base + 4u);
        TTI_SFPSTORE(3u, 3u, 2u, Base + 2u);
    } else {
        TTI_SFPSTORE(0u, 3u, 0u, Base + 4u);
        TTI_SFPSTORE(3u, 3u, 0u, Base + 6u);
    }
}

template<uint32_t Base, bool Adv8> static inline void mt_rne_strip_tti() {
    TTI_SFPLOAD(0u, 3u, 0u, Base + 0u);
    TTI_SFPLOAD(1u, 3u, 0u, Base + 2u);
    TTI_SFPLOAD(2u, 3u, 0u, Base + 4u);
    TTI_SFPLOAD(4u, 3u, 0u, Base + 6u);
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
    TTI_SFP_STOCH_RND(0u, 0u, 4u, 4u, 4u, 1u);
    TTI_SFPSTORE(0u, 3u, 0u, Base + 0u);
    TTI_SFPSTORE(1u, 3u, 0u, Base + 2u);
    if constexpr (Adv8) {
        TTI_SFPSTORE(2u, 3u, 2u, Base + 4u);
        TTI_SFPSTORE(4u, 3u, 2u, Base + 2u);
    } else {
        TTI_SFPSTORE(2u, 3u, 0u, Base + 4u);
        TTI_SFPSTORE(4u, 3u, 0u, Base + 6u);
    }
}

template<uint32_t HalfBase>
static inline void mt_run_epilogue_half(uint32_t act_mode, uint32_t m_rg, uint32_t row_off, const uint32_t *sc) {
    // Reset both RWC_Dst and RWC_Dst_CR to 0; HalfBase (0 or 256) selects the Dst half via compile-time TTI_* imm!
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (act_mode == 1u) {
        for (uint32_t g = 0u; g < m_rg; ++g) {
            mt_relu2_strip_tti<HalfBase + 0u, false>();
            mt_relu2_strip_tti<HalfBase + 64u, false>();
            mt_relu2_strip_tti<HalfBase + 128u, false>();
            mt_relu2_strip_tti<HalfBase + 192u, true>();
        }
    } else if (act_mode == 4u) {
        for (uint32_t g = 0u; g < m_rg; ++g) {
            const uint32_t *sg = sc + row_off + g * 8u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t bits = sg[k];
                mt_tr1_emit(TT_OP_SFPLOADI(k, 8u, bits >> 16));
                mt_tr1_emit(TT_OP_SFPLOADI(k, 10u, bits & 0xFFFFu));
            }
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            TTI_SFPMOV(0u, 0u, 3u, 2u);
            TTI_SFPMOV(0u, 4u, 5u, 2u);
            mt_scale_strip_tti<HalfBase + 0u, true, false>();
            mt_scale_strip_tti<HalfBase + 64u, true, false>();
            mt_scale_strip_tti<HalfBase + 128u, true, false>();
            mt_scale_strip_tti<HalfBase + 192u, true, true>();
        }
    } else if (act_mode == 2u) {
        for (uint32_t g = 0u; g < m_rg; ++g) {
            const uint32_t *sg = sc + row_off + g * 8u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t bits = sg[k];
                mt_tr1_emit(TT_OP_SFPLOADI(k, 8u, bits >> 16));
                mt_tr1_emit(TT_OP_SFPLOADI(k, 10u, bits & 0xFFFFu));
            }
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            TTI_SFPMOV(0u, 0u, 3u, 2u);
            TTI_SFPMOV(0u, 4u, 5u, 2u);
            mt_scale_strip_tti<HalfBase + 0u, false, false>();
            mt_scale_strip_tti<HalfBase + 64u, false, false>();
            mt_scale_strip_tti<HalfBase + 128u, false, false>();
            mt_scale_strip_tti<HalfBase + 192u, false, true>();
        }
    } else if (act_mode == 3u) {
        for (uint32_t g = 0u; g < m_rg; ++g) {
            mt_rne_strip_tti<HalfBase + 0u, false>();
            mt_rne_strip_tti<HalfBase + 64u, false>();
            mt_rne_strip_tti<HalfBase + 128u, false>();
            mt_rne_strip_tti<HalfBase + 192u, true>();
        }
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_moe_gemm_mt_trisc1() {
    volatile NcPfMoeGemmDesc &d = moe_desc();
    const uint32_t go = d.go;
    const uint32_t n_blks = d.num_strips >> 2;
    const uint32_t k_tiles = d.k_tiles;
    const uint32_t rg = d.rg;
    const uint32_t m_blks = (rg > 8u) ? 2u : 1u;
    const uint32_t m_rg0 = (rg > 8u) ? 8u : rg;
    const uint32_t m_rg1 = (rg > 8u) ? (rg - 8u) : 0u;
    const uint32_t act_mode = d.act_mode;
    const uint32_t n_ph = (d.wfmt == NC_WFMT_BFP4) ? 1u : 2u;
    const uint32_t rep0_len = 4u * m_rg0 - 1u;
    const uint32_t tail0_dst = 192u + (m_rg0 - 1u) * 8u;

    // Cache row scales in 1-cycle TRISC1 LDM stack ONCE (eliminates 1,536 uncached L1 reads on w2!)
    uint32_t sc_ldm[128];
    if (act_mode == 2u || act_mode == 4u) {
        const auto *sc_l1 = (const volatile uint32_t *)d.scales_l1;
        const uint32_t n_sc = rg * 8u;
        for (uint32_t i = 0u; i < n_sc; ++i) {
            sc_ldm[i] = sc_l1[i];
        }
    }

    // Ensure Mode-A C16 AddrMods (C16[14]=0x0000, C16[30]=0x0404; am 1=half0, 2=Dst+4, 3=SrcB+8, 4=Fid+1, 5=half1, 6=SrcA+16/B=0, 7=stay)
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    if (act_mode == 1u) {
        sfpu_init_relu2_minimax54_consts();
    }

    // Record REPLAY(0, 4*m_rg0 - 1) for mb=0 (and mb=1 whenever m_blks == 2)
    mt_tr1_emit(TT_OP_REPLAY(0u, rep0_len, 0u, 1u));
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t g = 0u; g < m_rg0; ++g) {
            if (j == 3u && g + 1u == m_rg0) {
                break;
            }
            const uint32_t am = (g + 1u < m_rg0) ? 3u : 6u;
            mt_tr1_emit(TT_OP_MVMUL(0u, 0u, am, j * 64u + g * 8u));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (d.sem_init_done != go) {
        FENCE();
    }

    const uint32_t rep0_op = TT_OP_REPLAY(0u, rep0_len, 0u, 0u);
    const uint32_t tail_fid_op = TT_OP_MVMUL(0u, 0u, 4u, tail0_dst);

    auto emit_replay0 = [&](uint32_t clr, uint32_t end_am) {
        const uint32_t tail_end_op = TT_OP_MVMUL(clr, 0u, end_am, tail0_dst);
        if (n_ph == 1u) {
            mt_tr1_emit(rep0_op);
            mt_tr1_emit(tail_end_op);
        } else {
            mt_tr1_emit(rep0_op);
            mt_tr1_emit(tail_fid_op);
            mt_tr1_emit(rep0_op);
            mt_tr1_emit(tail_end_op);
        }
    };

    if (m_blks == 1u) {
        uint32_t half = 0u;
        for (uint32_t nb = 0u; nb < n_blks; ++nb) {
            TTI_SEMWAIT(STALL_MATH | STALL_SYNC, NC_SEM_EMPTY, 1u);
            TTI_SEMGET(NC_SEM_EMPTY);
            if (half) {
                TTI_ZEROACC(2u, 0u, 0u, 0u, 1u);
            } else {
                TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            }
            mt_set_rwc_dst(half);
            for (uint32_t k = 0u; k < k_tiles; ++k) {
                emit_replay0(3u, 7u);
            }
            if (act_mode != 0u) {
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                if (half == 0u) {
                    mt_run_epilogue_half<0u>(act_mode, m_rg0, 0u, sc_ldm);
                } else {
                    mt_run_epilogue_half<256u>(act_mode, m_rg0, 0u, sc_ldm);
                }
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            } else {
                TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
            }
            TTI_SEMPOST(NC_SEM_FILLED);
            half ^= 1u;
        }
    } else {
        for (uint32_t nb = 0u; nb < n_blks; ++nb) {
            TTI_SEMWAIT(STALL_MATH | STALL_SYNC, NC_SEM_EMPTY, 1u);
            TTI_SEMGET(NC_SEM_EMPTY);
            TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            TTI_SEMWAIT(STALL_MATH | STALL_SYNC, NC_SEM_EMPTY, 1u);
            TTI_SEMGET(NC_SEM_EMPTY);
            TTI_ZEROACC(2u, 0u, 0u, 0u, 1u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

            for (uint32_t k = 0u; k < k_tiles; ++k) {
                // mb=0 -> Half 0 (keep SrcA, clear SrcB, advance RWC_Dst -> 256!)
                emit_replay0(2u, 5u);
                // mb=1 -> Half 1 (clear both SrcA & SrcB, reset RWC_Dst -> 0!)
                emit_replay0(3u, 1u);
            }
            if (act_mode != 0u) {
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                mt_run_epilogue_half<0u>(act_mode, 8u, 0u, sc_ldm);
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                TTI_SEMPOST(NC_SEM_FILLED);
                mt_run_epilogue_half<256u>(act_mode, m_rg1, 64u, sc_ldm);
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                TTI_SEMPOST(NC_SEM_FILLED);
            } else {
                TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
                TTI_SEMPOST(NC_SEM_FILLED);
                TTI_SEMPOST(NC_SEM_FILLED);
            }
        }
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 77: NC_PF_TRISC_GDP_DB_ABLK - TRISC1 (Exact 4-phase HiFi4 BF16xBF16 -> FP32, 64 tok x 2 strips!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_ablk_trisc1() {
    volatile NcGdpOpDesc &d = *(volatile NcGdpOpDesc *)NC_GDP_OP_ADDR;
    const uint32_t seq = d.op;

    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    TTI_REPLAY(0u, 15u, 0u, 1u);
    for (uint32_t j = 0u; j < 2u; ++j) {
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (j == 1u && g == 7u) {
                break;
            }
            const uint32_t am = (g < 7u) ? 3u : 6u;
            mt_tr1_emit(TT_OP_MVMUL(0u, 0u, am, j * 64u + g * 8u));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (d.sem_init_done != seq) {
        FENCE();
    }

    mt_tr1_emit(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, NC_SEM_EMPTY, 1u));
    mt_tr1_emit(TT_OP_SEMGET(NC_SEM_EMPTY));
    TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    for (uint32_t k = 0u; k < 192u; ++k) {
        TTI_REPLAY(0u, 15u, 0u, 0u);
        TTI_MVMUL(0u, 0u, 4u, 120u);
        TTI_REPLAY(0u, 15u, 0u, 0u);
        TTI_MVMUL(0u, 0u, 4u, 120u);
        TTI_REPLAY(0u, 15u, 0u, 0u);
        TTI_MVMUL(0u, 0u, 4u, 120u);
        TTI_REPLAY(0u, 15u, 0u, 0u);
        TTI_MVMUL(3u, 0u, 7u, 120u);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
    mt_tr1_emit(TT_OP_SEMPOST(NC_SEM_FILLED));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif NC_TRISC_IDX == 2

// ============================================================================
// 40: NC_PF_TRISC_MOE_GEMM - TRISC2 (Direct-pack w1->h1_tiled, w2->y_tiled BF16/FP32!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_gemm_trisc2() {
    volatile NcPfMoeGemmDesc &d = moe_desc();
    const uint32_t go = d.go;
    const uint32_t total = d.num_strips;
    const uint32_t rg = d.rg;
    const uint32_t act_mode = d.act_mode;
    const bool bf16_out = (act_mode == 1u || act_mode == 3u || act_mode == 4u);
    const uint32_t tile_b = bf16_out ? 256u : 512u;
    const uint32_t out_base = d.out_l1_base;
    const uint32_t out_mode = d.out_mode;
    const uint32_t out_s_stride = d.out_s_stride;

    while (d.sem_init_done != go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t s = 0u; s < total; ++s) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        const uint32_t db = half ? 256u : 0u;

        for (uint32_t g = 0u; g < rg; ++g) {
            const uint32_t dst_addr = (out_mode == 1u) ? (out_base + ((s >> 2) * rg + g) * 1024u + (s & 3u) * 256u)
                                                       : (out_base + (g * out_s_stride + s) * tile_b);
            tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
            set_base_pipelined(L1Base::Pack, dst_addr);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, db + g * 16u));
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        half ^= 1u;
    }
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 41: NC_PF_TRISC_SP_RS_WW - TRISC2 (Single or batched 3-slot r_l1 ring)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_sp_rs_ww_trisc2() {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    const bool batched = (d.count > 1u);
    const uint32_t outs0[3] = {d.r_l1[0], d.r_l1[1], d.r_l1[2]};

    while (d.sem_init_done != seq) {
        FENCE();
    }

    nc_vec_trisc::pack_set_fmt(true);
    for (uint32_t b = 0u; b < count; ++b) {
        const uint32_t r_off = batched ? ((b % 3u) * 0x6000u) : 0u;
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t off = r_off + half * 4096u;
            for (uint32_t s = 0u; s < 3u; ++s) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
                nc_vec_trisc::pack_n_blocks(128u, 32u, outs0[s] + off);
                TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
            }
        }
        if (batched) {
            wait_tensix(WAIT_PACK);
            d.o_ready = b + 1u;
            FENCE();
        }
    }
    nc_vec_trisc::pack_set_fmt(false);
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 73 / 74: NC_PF_TRISC_SP_WW_WR (dual=false) & NC_PF_TRISC_SP_WW_WR2 (dual=true) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_sp_ww_wr_trisc2(bool dual = false) {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    const bool batched = (d.count > 1u);
    const uint32_t outs0[3] = {d.r_l1[0], d.r_l1[1], d.r_l1[2]};
    const uint32_t out0 = d.out0_l1;
    const uint32_t aux0 = d.aux_l1;
    const uint32_t out1 = dual ? d.out1_l1 : 0u;
    const uint32_t aux1 = dual ? d.aux1_l1 : 0u;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    for (uint32_t b = 0u; b < count; ++b) {
        const uint32_t r_off = batched ? ((b % 3u) * 0x6000u) : 0u;
        const uint32_t h0_base = out0 + b * 8192u;
        const uint32_t h1_base = out1 + b * 8192u;
        for (uint32_t f = 0u; f < 4u; ++f) {
            const uint32_t foff = f * 2048u;
            for (uint32_t s = 0u; s < 3u; ++s) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
                if (f == 0u && s == 0u) {
                    nc_vec_trisc::pack_set_fmt(true);
                }
                nc_vec_trisc::pack_n_blocks((s == 1u) ? 192u : 64u, 16u, outs0[s] + r_off + foff);
                if (s == 2u) {
                    nc_vec_trisc::pack_n_blocks(128u, 16u, h0_base + foff);
                    if (dual) {
                        nc_vec_trisc::pack_n_blocks(320u, 16u, h1_base + foff);
                    }
                }
                TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
            }
        }
        nc_vec_trisc::pack_set_fmt(false);
        if (batched) {
            while (d.o_free <= b) {
                FENCE();
            }
        }
        const uint32_t aux_off = batched ? ((b & 1u) * 4096u) : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        nc_vec_trisc::pack_n_blocks(320u, 16u, aux0 + aux_off);
        if (dual) {
            nc_vec_trisc::pack_n_blocks(448u, 16u, aux1 + aux_off);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        if (batched) {
            wait_tensix(WAIT_PACK);
            d.o_ready = b + 1u;
            FENCE();
        }
    }
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 42: NC_PF_TRISC_SP_WR_BLK - TRISC2 (mode=0 Pass 1, mode=1 Pass 3, mode=2 Pass 2)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_sp_wr_blk_trisc2() {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    const bool batched = (d.count > 1u);
    const uint32_t out0 = d.out0_l1;
    const uint32_t aux = d.aux_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    if (mode == 2u) {
        nc_vec_trisc::pack_set_fmt(false);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        nc_vec_trisc::pack_n_blocks(0u, 1u, out0); // 4 FP32 rows = 64 floats (256 B)
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        wait_tensix(WAIT_PACK);
        return;
    }

    for (uint32_t b = 0u; b < count; ++b) {
        if (batched && mode == 1u) {
            while (d.o_free <= b) {
                FENCE();
            }
        }
        const uint32_t o_base =
            (mode == 0u) ? (out0 + b * 8192u) : (out0 + (batched ? ((b & 3u) * 8192u) : 0u));
        for (uint32_t f = 0u; f < 4u; ++f) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            if (f == 0u) {
                nc_vec_trisc::pack_set_fmt(true);
            }
            nc_vec_trisc::pack_n_blocks(0u, 16u, o_base + f * 2048u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }
        nc_vec_trisc::pack_set_fmt(false);
        if (mode == 0u) {
            if (batched) {
                while (d.o_free <= b) {
                    FENCE();
                }
            }
            const uint32_t aux_b = aux + (batched ? ((b & 1u) * 4096u) : 0u);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            nc_vec_trisc::pack_n_blocks(320u, 16u, aux_b);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }
        if (batched) {
            wait_tensix(WAIT_PACK);
            d.o_ready = b + 1u;
            FENCE();
        }
    }
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 43: NC_PF_TRISC_MOE_EXP_RED - TRISC2 (mode=0 48-row BF16, mode=1 256-row BF16)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_exp_red_trisc2() {
    volatile NcPfSpDesc &d = sp_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t count = (d.count > 1u) ? d.count : 1u;
    const bool batched = (d.count > 1u);
    const uint32_t out0 = d.out0_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    nc_vec_trisc::pack_set_fmt(true);
    for (uint32_t b = 0u; b < count; ++b) {
        if (batched) {
            while (d.o_free <= b) {
                FENCE();
            }
        }
        if (mode == 0u) {
            const uint32_t o_b = out0 + (batched ? ((b & 3u) * 0x600u) : 0u);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            nc_vec_trisc::pack_n_blocks(0u, 12u, o_b);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        } else {
            const uint32_t o_b = out0 + (batched ? ((b & 3u) * 0x2000u) : 0u);
            for (uint32_t half = 0u; half < 2u; ++half) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
                nc_vec_trisc::pack_n_blocks(0u, 32u, o_b + half * 4096u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
            }
        }
        if (batched) {
            wait_tensix(WAIT_PACK);
            d.o_ready = b + 1u;
            FENCE();
        }
    }
    nc_vec_trisc::pack_set_fmt(false);
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 72: NC_PF_TRISC_MOE_GEMM_MT - TRISC2 (1-shot 64x64 pack_block or partial m_rg!)
//   Outputs face-contiguous [mb][s = 0..num_strips-1][64 x 16 BF16/FP32] directly:
//   - w1 output into kH1TileL1 is 100% EXACT Unpack1 input layout for w2 (ZERO transpose!)
//   - w2 output into kYTiledL1 is 100% direct-indexed by NCRISC OP_Y_SCATTER!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_gemm_mt_trisc2() {
    volatile NcPfMoeGemmDesc &d = moe_desc();
    const uint32_t go = d.go;
    const uint32_t total = d.num_strips;
    const uint32_t n_blks = total >> 2;
    const uint32_t rg = d.rg;
    const uint32_t m_blks = (rg > 8u) ? 2u : 1u;
    const uint32_t m_rg0 = (rg > 8u) ? 8u : rg;
    const uint32_t m_rg1 = (rg > 8u) ? (rg - 8u) : 0u;
    const uint32_t act_mode = d.act_mode;
    const bool bf16_out = (act_mode == 1u || act_mode == 3u || act_mode == 4u);
    const uint32_t face_b = bf16_out ? 2048u : 4096u;
    const uint32_t out_base = d.out_l1_base;
    bool rec_pacr = true;

    while (d.sem_init_done != go) {
        FENCE();
    }

    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        for (uint32_t mb = 0u; mb < m_blks; ++mb) {
            const uint32_t half = (m_blks == 2u) ? mb : (nb & 1u);
            const uint32_t m_rg = (mb == 0u) ? m_rg0 : m_rg1;
            const uint32_t db = half ? 256u : 0u;
            const uint32_t base_addr = out_base + (mb * total + nb * 4u) * face_b;

            TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u);
            TTI_SEMGET(NC_SEM_FILLED);

            if (m_rg == 8u) {
                TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
                set_base_pipelined(L1Base::Pack, base_addr);
                if (half) {
                    TTI_SETADC(4u, 0u, 1u, 256u);
                } else {
                    TTI_SETADC(4u, 0u, 1u, 0u);
                }
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
                if (rec_pacr) {
                    TTI_REPLAY(0u, 31u, 1u, 1u);
                    for (uint32_t i = 0u; i < 31u; ++i) {
                        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                    }
                    rec_pacr = false;
                } else {
                    TTI_REPLAY(0u, 31u, 0u, 0u);
                }
                TTI_REPLAY(0u, 31u, 0u, 0u);
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            } else {
                const uint32_t np = m_rg * 2u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
                    set_base_pipelined(L1Base::Pack, base_addr + j * face_b);
                    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, db + j * 64u));
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    for (uint32_t i = 0u; i + 1u < np; ++i) {
                        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                    }
                    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_EMPTY);
        }
    }
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 77: NC_PF_TRISC_GDP_DB_ABLK - TRISC2 (Pack 32 FP32 blocks = 2 strips x 64 tok x 16 cols)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_ablk_trisc2() {
    volatile NcGdpOpDesc &d = *(volatile NcGdpOpDesc *)NC_GDP_OP_ADDR;
    const uint32_t seq = d.op;
    const uint32_t out_base = d.addr2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    // Run pack_set_fmt AFTER SEMGET(NC_SEM_FILLED) so TRISC0 has completely finished using shared THCON GPR[0]
    // and TRISC1 has drained WAIT_FPU before writing CFG_REG[1]/[18]/[70]/[68]/[71]/[12]!
    nc_vec_trisc::pack_set_fmt(false);
    nc_vec_trisc::pack_n_blocks(0u, 32u, out_base);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace nc_pf_trisc

#endif // NC_TRISC_IDX
