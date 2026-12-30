// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full 40-block NemoChonk-Nano-95B-A7B overlay_prefill operators (chunk 1 <= C <= 512):
//   - 3-TRISC + BRISC 2D-mcast 64x64 dense GEMM (HiFi2 BFP8) for all dense/mixer/shared/router/down/up projections
//   - Barrier-free 120-core single-copy 512-expert MoE (reuses 22.312 GiB decode expert strips with ZERO extra GDDR6!)
//   - Exact Wide Residual (3 streams), GDP (conv1d + 3-step Householder FP32 SSM + RMSNormGated),
//     DSA (UE8M0 FP8 Lightning Indexer + unified 10,880 B BFP8 KV+Idx pages + token-parallel topk=2048 FlashAttn),
//     Dense Clamped-ReLU^2 FFN, and optional last-token LM Head.
// 100% bit-compatible state layouts with overlay_decode (Hard Law #6 cross-overlay parity)!
#pragma once

#include <stdint.h>

#include "nc_pf_noc.h"

namespace nc_pf {

// Opt-in detailed profiling state (strictly gated on NC_LMH_FLAG_PROF_DETAIL -> zero overhead in default serving).
static uint32_t g_pf_prof_detail = 0u;
static uint32_t g_pf_dsa_layer_idx = 0u;

static inline volatile NcPfDetailProf &pf_detail_prof() {
    return *(volatile NcPfDetailProf *)NC_PF_PROF_DETAIL_ADDR;
}

static inline void pf_detail_clear(uint32_t rank) {
    if (rank == 0u) {
        auto *p = (volatile uint32_t *)NC_PF_PROF_DETAIL_ADDR;
        for (uint32_t i = 0u; i < sizeof(NcPfDetailProf) / 4u; ++i) {
            p[i] = 0u;
        }
        pf_detail_prof().dsa_u16_min = ~0ull;
    }
}

static inline uint64_t pf_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct alignas(16) PfDsaCoreStat {
    uint64_t groups;
    uint64_t g16_groups;
    uint64_t toks;
    uint64_t surv_union;
    uint64_t surv_perq;
    uint64_t u16_sum;
    uint64_t u16_min;
    uint64_t u16_max;
    uint64_t u8_sum;
    uint64_t u8_cnt;
    uint64_t u4_sum;
    uint64_t u4_cnt;
    uint64_t u1_sum;
    uint64_t u1_cnt;
    uint64_t attn_blks_read;
    uint64_t topk_set_hash;
};
static_assert(sizeof(PfDsaCoreStat) == 128u);

[[gnu::noinline]] static void pf_dsa_reduce_core_stats(const PfDsaCoreStat &my_st, uint32_t p1_blks, uint32_t n_waves) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    *(PfDsaCoreStat *)NC_PF_SCRATCH_ADDR = my_st;
    FENCE();
    sync_chip();
    if (rank == 0u) {
        volatile NcPfDetailProf &dp = pf_detail_prof();
        const uint32_t li = g_pf_dsa_layer_idx & 7u;
        dp.dsa_p1_blks_scanned += uint64_t(p1_blks);
        dp.dsa_p1_blks_waves += uint64_t(p1_blks) * uint64_t(n_waves);
        dp.layer_p1_blks[li] = p1_blks;
        auto *tmp = (PfDsaCoreStat *)(NC_PF_SCRATCH_ADDR + 0x100u);
        for (uint32_t r = 0u; r < nc; ++r) {
            const PfDsaCoreStat *st = &my_st;
            if (r > 0u) {
                noc0_read_sync(c.all_coords[r], NC_PF_SCRATCH_ADDR, (uint32_t)(uintptr_t)tmp, sizeof(PfDsaCoreStat));
                st = tmp;
            }
            dp.dsa_p2_groups += st->groups;
            dp.dsa_p2_g16_groups += st->g16_groups;
            dp.dsa_p2_toks += st->toks;
            dp.dsa_p2_surv_union += st->surv_union;
            dp.dsa_p2_surv_perq += st->surv_perq;
            dp.dsa_u16_sum += st->u16_sum;
            if (st->u16_min < dp.dsa_u16_min) {
                dp.dsa_u16_min = st->u16_min;
            }
            if (st->u16_max > dp.dsa_u16_max) {
                dp.dsa_u16_max = st->u16_max;
            }
            dp.dsa_u8_sum += st->u8_sum;
            dp.dsa_u8_cnt += st->u8_cnt;
            dp.dsa_u4_sum += st->u4_sum;
            dp.dsa_u4_cnt += st->u4_cnt;
            dp.dsa_u1_sum += st->u1_sum;
            dp.dsa_u1_cnt += st->u1_cnt;
            dp.dsa_attn_blks_read += st->attn_blks_read;
            dp.dsa_topk_set_hash += st->topk_set_hash;
            dp.layer_p2_surv[li] += uint32_t(st->surv_union);
            dp.layer_u16_sum[li] += uint32_t(st->u16_sum);
            dp.layer_g16_cnt[li] += uint32_t(st->g16_groups);
        }
        FENCE();
    }
    sync_chip();
}

// Dedicated persistent MoE pre->post buffers inside kPfScrMoePersist (1.5 MiB/ch, NEVER clobbered by GDP/DSA/ERISC!)
// Inverted expert buckets are striped across all 8 DRAM channels by (e & 7u) with 64B-aligned byte offsets (uint32_t).
struct PfMoeRouteItem {
    uint16_t tok;
    uint8_t ks;
    uint8_t pad;
    float wt;
};
static_assert(sizeof(PfMoeRouteItem) == 8u);

constexpr uint32_t kPfMoeZLatOff = kPfScrMoePersist + 0x000000u;     // [C, 768] BF16 striped by t&7 (768 KiB/ch)
constexpr uint32_t kPfMoeZLatBytes = kPfMaxSlots * 768u * 2u;
constexpr uint32_t kPfMoeTokRouteOff = kPfMoeZLatOff + kPfMoeZLatBytes; // [C, 64 B] raw routes striped by t&7 (32 KiB/ch)
constexpr uint32_t kPfMoeTokRouteBytes = kPfMaxSlots * 64u;
constexpr uint32_t kPfMoeExpMetaOff = kPfMoeTokRouteOff + kPfMoeTokRouteBytes; // ch0: exp_cnt[512] u16 + exp_off[512] u32 (3 KiB)
constexpr uint32_t kPfMoeBucketsOff = (kPfMoeExpMetaOff + 0x1000u + 0x3FFFu) & ~0x3FFFu; // ch = e&7: 64B-aligned PfMoeRouteItem[]
constexpr uint32_t kPfMoeWorstBucketBytes = NC_PF_MAX_CHUNK * NC_TOP_K * sizeof(PfMoeRouteItem) + 64u * 64u;
static_assert(kPfMoeBucketsOff + kPfMoeWorstBucketBytes <= kPfScrMoePersist + kPfScrMoePersistBytes,
              "kPfScrMoePersist overflow at NC_PF_MAX_CHUNK");

// Compile-time L1 bounds verification for both 12-col (nc=120) and harvested 10-col (nc=100) grids at C = NC_PF_MAX_CHUNK
static_assert(NC_PF_X_ACT_ADDR + 0x6000u + ((kPfMaxMBlks * 48u + 99u) / 100u) * TT_MM_BF16_BLOCK_BYTES <=
                  NC_PF_SCRATCH_ADDR,
              "pf_rm_to_ablk / pf_wide_read_norm kBlkRowBuf overflows into NC_PF_SCRATCH_ADDR on 10-col");
static_assert(NC_PF_X_ACT_ADDR + 0x4000u + ((NC_PF_MAX_CHUNK + 99u) / 100u) * (4608u * 2u) <= 0x157000u,
              "pf_oblk_to_rm kTokBuf overflows L1 data ceiling on 10-col");

// ============================================================================
// 0. 120-Core L1-to-L1 Mesh Transpose: Row-Major <-> 64x64 Blocked Layout
//    ZERO 128 B DRAM transactions: every DRAM read/write is a full token row
//    (384 B..9,216 B) or a full 64x64 block (8,192 B); 128 B scatter happens
//    purely over the on-chip ~3 TB/s NOC0 L1-to-L1 mesh!
// ============================================================================
// Helper: Phase 2 of rm->ablk — repack local L1 row-major 64x64 blocks at blk_row_buf -> 4-face A_blk in DRAM!
// Block index bidx = ks * m_blocks + mb strips mb&7 across ALL 8 DRAM channels uniformly (15 cores/channel)!
static inline void pf_repack_l1_rows_to_ablk(uint32_t blk_row_buf, uint32_t ablk_dram, uint32_t C, uint32_t k_steps) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const uint32_t total = m_blocks * k_steps;

    const uint32_t out_l1[2] = {NC_PF_X_ACT_ADDR, NC_PF_X_ACT_ADDR + 0x2000u};
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t obuf_tgt[2] = {wr1, wr1};

    uint32_t s = 0u;
    for (uint32_t bidx = rank; bidx < total; bidx += nc, ++s) {
        const uint32_t cur = s & 1u;
        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - obuf_tgt[cur]) < 0) {
        }
        const uint32_t ks = bidx / m_blocks;
        const uint32_t mb = bidx - ks * m_blocks;
        const uint32_t t_base = mb << 6;
        const uint32_t rows = (t_base + 64u <= C) ? 64u : (C - t_base);

        const auto *src = (const uint32_t *)(blk_row_buf + s * 8192u);
        auto *dst = (uint32_t *)out_l1[cur];
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t *sr = src + r * 32u;
            uint32_t *d0 = dst + (0u * 64u + r) * 8u;
            uint32_t *d1 = dst + (1u * 64u + r) * 8u;
            uint32_t *d2 = dst + (2u * 64u + r) * 8u;
            uint32_t *d3 = dst + (3u * 64u + r) * 8u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                d0[i] = sr[i];
                d1[i] = sr[8u + i];
                d2[i] = sr[16u + i];
                d3[i] = sr[24u + i];
            }
        }
        if (rows < 64u) {
            for (uint32_t f = 0u; f < 4u; ++f) {
                for (uint32_t r = rows; r < 64u; ++r) {
                    uint32_t *df = dst + (f * 64u + r) * 8u;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        df[i] = 0u;
                    }
                }
            }
        }
        FENCE();
        const uint32_t ch = mb & 7u;
        const uint32_t slot = (mb >> 3) * k_steps + ks;
        gdp_noc1_write_chunked(c.dram_noc1[ch], ablk_dram + slot * TT_MM_BF16_BLOCK_BYTES, out_l1[cur],
                               TT_MM_BF16_BLOCK_BYTES, vc, wr1);
        obuf_tgt[cur] = wr1;
    }
    gdp_noc1_drain(wr1);
    sync_chip();
}

// Row-major token-striped [C, K] BF16 (ch = t&7, slot = t>>3, stride = rm_stride_b)
//   -> 64x64 blocked A_blk [M_blocks, k_steps] (ch = mb&7, slot = (mb>>3)*k_steps + ks, 8,192 B/blk).
[[gnu::noinline]] static void pf_rm_to_ablk(uint32_t rm_dram, uint32_t ablk_dram, uint32_t C, uint32_t K,
                                            uint32_t rm_stride_b, uint32_t col_byte_off = 0u,
                                            uint32_t cyc128_shard = 0u) {
    const uint32_t t_prof = wall_clock();
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const uint32_t k_steps = K >> 6;
    const uint32_t row_b = K * 2u;

    const uint32_t tok_l1[2] = {NC_PF_X_ACT_ADDR, NC_PF_X_ACT_ADDR + 0x2400u}; // 2 x 9,216 B
    constexpr uint32_t kBlkRowBuf = NC_PF_X_ACT_ADDR + 0x6000u;                // up to 48 x 8 KiB = 384 KiB (ttsim)
    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
    uint32_t tbuf_tgt[2] = {wr0, wr0};

    uint32_t it = 0u;
    for (uint32_t t = rank; t < C; t += nc, ++it) {
        const uint32_t cur = it & 1u;
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - tbuf_tgt[cur]) < 0) {
        }
        const uint32_t src_dram =
            (cyc128_shard != 0u)
                ? (rm_dram + ((t >> 7) & 3u) * cyc128_shard + ((((t >> 9) << 7) | (t & 127u)) >> 3) * rm_stride_b)
                : (rm_dram + (t >> 3) * rm_stride_b);
        noc0_read_sync(c.dram_noc0[t & 7u], src_dram + col_byte_off, tok_l1[cur], row_b);
        const uint32_t mb = t >> 6;
        const uint32_t r = t & 63u;
        uint32_t ks = r % k_steps;
        const uint32_t b0 = ks * m_blocks + mb;
        uint32_t dst_rank = b0 % nc;
        uint32_t slot = b0 / nc;
        for (uint32_t ki = 0u; ki < k_steps; ++ki) {
            const uint32_t src_addr = tok_l1[cur] + ks * 128u;
            const uint32_t dst_addr = kBlkRowBuf + slot * 8192u + r * 128u;
            if (dst_rank == rank) {
                const auto *s32 = (const uint32_t *)src_addr;
                auto *d32 = (uint32_t *)dst_addr;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    d32[i] = s32[i];
                }
            } else {
                noc0_l1_write_async(self_coord, c.all_coords[dst_rank], dst_addr, src_addr, 128u, vc, wr0);
            }
            if (++ks == k_steps) {
                ks = 0u;
                dst_rank = mb % nc;
                slot = mb / nc;
            } else {
                dst_rank += m_blocks;
                if (dst_rank >= nc) {
                    dst_rank -= nc;
                    ++slot;
                }
            }
        }
        tbuf_tgt[cur] = wr0;
    }
    noc0_l1_drain(wr0);
    sync_chip();

    pf_repack_l1_rows_to_ablk(kBlkRowBuf, ablk_dram, C, k_steps);
    nc_prof_add(rank, 14u, wall_clock() - t_prof);
}

// Exact pure-integer BF16 in-place UE8M0 E4M3FN quantization (128 dims, 100% bit-exact to ue8m0_quant_deq_128!).
static inline void pf_ue8m0_bf16_128_inplace(uint16_t *bf) {
    uint32_t u_amax = 0x2EDBE6FFu; // f2u(1e-10f)
    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint32_t ua = (uint32_t(bf[i]) << 16) & 0x7FFFFFFFu;
        if (ua > u_amax) {
            u_amax = ua;
        }
    }
    const uint32_t s_exp = ((u_amax + 0x001FFFFFu) >> 23) - 8u;
    const uint32_t max_u = (s_exp < 247u) ? (((s_exp + 8u) << 23) | 0x00600000u) : 0x7F800000u;
    for (uint32_t i = 0u; i < 128u; ++i) {
        bf[i] = uint16_t(nc_math::ue8m0_quant_elem_bits(uint32_t(bf[i]) << 16, s_exp, max_u) >> 16);
    }
}

// 64x64 blocked Out_blk [M_blocks, n_blocks] (ch = out_idx&7, slot = out_idx>>3)
//   or A_blk (is_ablk=true: ch = gm&7, slot = (gm>>3)*n_blocks + gn)
//   -> row-major token-striped [C, N] BF16 (ch = t&7, slot = t>>3, stride = rm_stride_b).
//   Optional ue8m0_qidx=true fuses 4x128 UE8M0 E4M3FN quantization in-place in L1 (deletes q_idx_raw DRAM pass!).
[[gnu::noinline]] static void pf_oblk_to_rm(uint32_t oblk_dram, uint32_t rm_dram, uint32_t C, uint32_t N,
                                            uint32_t rm_stride_b, bool is_ablk = false, bool ue8m0_qidx = false) {
    const uint32_t t_prof = wall_clock();
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const uint32_t n_blocks = N >> 6;
    const uint32_t total = m_blocks * n_blocks;
    const uint32_t row_b = N * 2u;

    auto *blk = (uint16_t *)NC_PF_X_ACT_ADDR;                     // 8,192 B
    auto *row_ring = (uint32_t *)(NC_PF_X_ACT_ADDR + 0x2000u);    // 8 x 128 B = 1,024 B
    constexpr uint32_t kTokBuf = NC_PF_X_ACT_ADDR + 0x4000u;      // up to 64 x 9,216 B = 576 KiB (ttsim)
    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);

    for (uint32_t out_idx = rank; out_idx < total; out_idx += nc) {
        const uint32_t gm = out_idx / n_blocks;
        const uint32_t gn = out_idx - gm * n_blocks;
        const uint32_t bch = is_ablk ? (gm & 7u) : (out_idx & 7u);
        const uint32_t bslot = is_ablk ? ((gm >> 3) * n_blocks + gn) : (out_idx >> 3);
        noc0_read_sync(c.dram_noc0[bch], oblk_dram + bslot * TT_MM_BF16_BLOCK_BYTES, (uint32_t)(uintptr_t)blk,
                       TT_MM_BF16_BLOCK_BYTES);

        const uint32_t t_base = gm << 6;
        const uint32_t rows = (t_base + 64u <= C) ? 64u : (C - t_base);
        const uint32_t gn_off = gn * 128u;
        uint32_t r = (rows == 64u) ? (gn & 63u) : (gn % rows);
        const uint32_t t_start = t_base + r;
        uint32_t dst_rank = t_start % nc;
        uint32_t slot = t_start / nc;

        const auto *b32 = (const uint32_t *)blk;
        for (uint32_t ri = 0u; ri < rows; ++ri) {
            const uint32_t *s0 = b32 + (0u * 64u + r) * 8u;
            const uint32_t *s1 = b32 + (1u * 64u + r) * 8u;
            const uint32_t *s2 = b32 + (2u * 64u + r) * 8u;
            const uint32_t *s3 = b32 + (3u * 64u + r) * 8u;
            const uint32_t dst_addr = kTokBuf + slot * row_b + gn_off;
            if (dst_rank == rank) {
                auto *d32 = (uint32_t *)dst_addr;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    d32[i] = s0[i];
                    d32[8u + i] = s1[i];
                    d32[16u + i] = s2[i];
                    d32[24u + i] = s3[i];
                }
            } else {
                uint32_t *rb = row_ring + (ri & 7u) * 32u;
                while ((uint32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 7u) {
                }
                for (uint32_t i = 0u; i < 8u; ++i) {
                    rb[i] = s0[i];
                    rb[8u + i] = s1[i];
                    rb[16u + i] = s2[i];
                    rb[24u + i] = s3[i];
                }
                FENCE();
                noc0_l1_write_async(self_coord, c.all_coords[dst_rank], dst_addr, (uint32_t)(uintptr_t)rb, 128u, vc, wr0);
            }
            if (++r == rows) {
                r = 0u;
                dst_rank = t_base % nc;
                slot = t_base / nc;
            } else if (++dst_rank == nc) {
                dst_rank = 0u;
                ++slot;
            }
        }
    }
    noc0_l1_drain(wr0);
    sync_chip();

    // Phase 2: Optional fused UE8M0 in L1 + full-row burst NOC1 DRAM writes (1 single DRAM write per token!)
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t s = 0u;
    for (uint32_t t = rank; t < C; t += nc, ++s) {
        const uint32_t tok_addr = kTokBuf + s * row_b;
        if (ue8m0_qidx) {
            auto *tb = (uint16_t *)tok_addr;
            for (uint32_t h = 0u; h < 4u; ++h) {
                pf_ue8m0_bf16_128_inplace(tb + h * 128u);
            }
            FENCE();
        }
        gdp_noc1_write_chunked(c.dram_noc1[t & 7u], rm_dram + (t >> 3) * rm_stride_b, tok_addr, row_b, vc, wr1);
    }
    gdp_noc1_drain(wr1);
    sync_chip();
    nc_prof_add(rank, 14u, wall_clock() - t_prof);
}

// Fused Out_blk -> TRISC1 SFPU clamped_relu2 -> A_blk directly in 64x64 blocks (ZERO scalar fast_tanh!)
[[gnu::noinline, maybe_unused]] static void pf_oblk_relu2_to_ablk(uint32_t oblk_dram, uint32_t ablk_dram, uint32_t C,
                                                                  uint32_t N) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const uint32_t n_blocks = N >> 6;
    const uint32_t total = m_blocks * n_blocks;
    auto *blk = (uint16_t *)NC_PF_SCRATCH_ADDR; // 8,192 B = 256 Dst rows!

    for (uint32_t out_idx = rank; out_idx < total; out_idx += nc) {
        const uint32_t gm = out_idx / n_blocks;
        const uint32_t gn = out_idx - gm * n_blocks;
        noc0_read_sync(c.dram_noc0[out_idx & 7u], oblk_dram + (out_idx >> 3) * TT_MM_BF16_BLOCK_BYTES,
                       (uint32_t)(uintptr_t)blk, TT_MM_BF16_BLOCK_BYTES);

        volatile NcVecOpDesc &vd = pf_vec_desc();
        vd.mode = 0u;
        vd.n_rows = 256u; // full 64x64 BF16 block in ONE TRISC1 SFPU pass!
        vd.src0_l1 = (uint32_t)(uintptr_t)blk;
        vd.out0_l1 = (uint32_t)(uintptr_t)blk;
        pf_run_vec_op(NC_PF_TRISC_SFPU_RELU2_BLK);

        const uint32_t t_base = gm << 6;
        const uint32_t rows = (t_base + 64u <= C) ? 64u : (C - t_base);
        if (rows < 64u) {
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                for (uint32_t r = rows; r < 64u; ++r) {
                    auto *p32 = (uint32_t *)(blk + (fc * 64u + r) * 16u);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        p32[i] = 0u;
                    }
                }
            }
            FENCE();
        }
        const uint32_t ch = gm & 7u;
        const uint32_t slot = (gm >> 3) * n_blocks + gn;
        noc1_write_sync(c.dram_noc1[ch], ablk_dram + slot * TT_MM_BF16_BLOCK_BYTES, (uint32_t)(uintptr_t)blk,
                        TT_MM_BF16_BLOCK_BYTES, rank & 3u);
    }
    sync_chip();
}

// ============================================================================
// 1. Wide Residual Streams (R_streams[3][C][3072]) + Exact RMSNorm
// ============================================================================
// Initialize R_streams[0..2][0..C-1] from either ch0 or 8-ch striped row-major BF16 [C, 3072].
[[gnu::noinline]] static void pf_init_streams_from_rm(uint32_t src_dram, uint32_t C, bool ch0_only,
                                                      bool single_stream) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;

    auto *emb = (uint16_t *)NC_PF_SCRATCH_ADDR; // 6,144 B
    auto *zbuf = (uint32_t *)(NC_PF_SCRATCH_ADDR + 0x2000u);
    if (single_stream) {
        for (uint32_t i = 0u; i < (NC_DIM >> 1); ++i) {
            zbuf[i] = 0u;
        }
        FENCE();
    }

    for (uint32_t t = rank; t < C; t += nc) {
        const uint32_t sch = ch0_only ? 0u : (t & 7u);
        const uint32_t soff = ch0_only ? (t * NC_DIM * 2u) : ((t >> 3) * NC_DIM * 2u);
        noc0_read_sync(c.dram_noc0[sch], src_dram + soff, (uint32_t)(uintptr_t)emb, NC_DIM * 2u);
        const uint32_t ch = t & 7u;
        const uint32_t base = streams_dram + (t >> 3) * (3u * NC_DIM * 2u);
        noc1_write_sync(c.dram_noc1[ch], base + 0u * (NC_DIM * 2u), (uint32_t)(uintptr_t)emb, NC_DIM * 2u, rank & 3u);
        const uint32_t s12_src = single_stream ? (uint32_t)(uintptr_t)zbuf : (uint32_t)(uintptr_t)emb;
        noc1_write_sync(c.dram_noc1[ch], base + 1u * (NC_DIM * 2u), s12_src, NC_DIM * 2u, rank & 3u);
        noc1_write_sync(c.dram_noc1[ch], base + 2u * (NC_DIM * 2u), s12_src, NC_DIM * 2u, rank & 3u);
    }
    sync_chip();
}

// Initialize ALL 3 wide-residual streams R_streams[0..2][0..C-1] from 8-ch striped pf_embed_dram_addr!
[[gnu::noinline]] static void pf_init_streams_from_embed(uint32_t C) {
    pf_init_streams_from_rm(cfg_ro().pf_embed_dram_addr, C, false, false);
}

// Extract [col_off .. col_off + sub_k) from 8-ch striped row-major BF16 [C, full_k] -> 8-ch [C, sub_k].
[[gnu::noinline]] static void pf_slice_rm_cols(uint32_t src_rm, uint32_t dst_rm, uint32_t C, uint32_t full_k,
                                               uint32_t col_off, uint32_t sub_k) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    auto *tmp = (uint16_t *)NC_PF_SCRATCH_ADDR;
    for (uint32_t t = rank; t < C; t += nc) {
        const uint32_t ch = t & 7u;
        const uint32_t slot = t >> 3;
        noc0_read_sync(c.dram_noc0[ch], src_rm + slot * (full_k * 2u) + col_off * 2u, (uint32_t)(uintptr_t)tmp,
                       sub_k * 2u);
        noc1_write_sync(c.dram_noc1[ch], dst_rm + slot * (sub_k * 2u), (uint32_t)(uintptr_t)tmp, sub_k * 2u, vc);
    }
    sync_chip();
}

// Compute x_norm[t] = RMSNorm(bf16(sum_s bf16(sigmoid(read_logit[s])) * R[s][t]), norm_w, eps=1e-5) via TRISC1 SFPU
// -> DIRECTLY scatters into 120-core L1-to-L1 mesh transpose -> kPfScrABlk (ZERO rm_a DRAM reads!)
// and optionally writes kPfScrRmA only when write_rm == true (DSA & MoE pre-mixer).
[[gnu::noinline]] static void pf_wide_read_norm(const float read_logit[3], uint32_t norm_dram_addr, uint32_t C,
                                                bool write_rm = true) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;
    const uint32_t rm_a = c.pf_scratch_dram_addr + kPfScrRmA;
    const uint32_t ablk = c.pf_scratch_dram_addr + kPfScrABlk;
    constexpr uint32_t kSteps = NC_DIM >> 6; // 48

    float alpha[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(read_logit[s])));
    }

    auto *nw = (float *)NC_PF_SCRATCH_ADDR; // 12,288 B (+0x0000)
    const uint32_t r_l1[2][3] = {
        {NC_PF_SCRATCH_ADDR + 0x3000u, NC_PF_SCRATCH_ADDR + 0x5000u, NC_PF_SCRATCH_ADDR + 0x7000u},
        {NC_PF_SCRATCH_ADDR + 0x9000u, NC_PF_SCRATCH_ADDR + 0xB000u, NC_PF_SCRATCH_ADDR + 0xD000u},
    };
    const uint32_t x_l1[2] = {NC_PF_SCRATCH_ADDR + 0xF000u, NC_PF_SCRATCH_ADDR + 0x11000u}; // 2 x 6,144 B
    const uint32_t aux_l1 = NC_PF_SCRATCH_ADDR + 0x13000u;                                 // 64 B scratch
    constexpr uint32_t kBlkRowBuf = NC_PF_X_ACT_ADDR + 0x6000u; // up to 48 x 8 KiB (ttsim) / 32 KiB (silicon)

    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], norm_dram_addr, (uint32_t)(uintptr_t)nw, NC_DIM * 4u);
        noc0_mcast_all((uint32_t)(uintptr_t)nw, (uint32_t)(uintptr_t)nw, NC_DIM * 4u);
    }
    sync_chip();

    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t m_blocks = (C + 63u) >> 6;
    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t buf_wr0[2] = {wr0, wr0};
    uint32_t buf_wr1[2] = {wr1, wr1};

    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    auto issue_read_tok = [&](uint32_t tok, uint32_t b) {
        const uint32_t ch = tok & 7u;
        const uint32_t base = streams_dram + (tok >> 3) * (3u * NC_DIM * 2u);
        noc0_read_chunked(c.dram_noc0[ch], base + 0u * (NC_DIM * 2u), r_l1[b][0], NC_DIM * 2u, 0u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], base + 1u * (NC_DIM * 2u), r_l1[b][1], NC_DIM * 2u, 1u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], base + 2u * (NC_DIM * 2u), r_l1[b][2], NC_DIM * 2u, 2u, vc, rd_t);
    };
    if (rank < C) {
        issue_read_tok(rank, 0u);
    }

    uint32_t it = 0u;
    for (uint32_t t = rank; t < C; t += nc, ++it) {
        const uint32_t cur = it & 1u;
        const uint32_t ch = t & 7u;
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u)) {}

        // Prefetch next token's 18 KiB streams on NOC0 cmd_buf 0 while SFPU + NOC0 cmd_buf 1 L1 scatter run!
        if (t + nc < C) {
            issue_read_tok(t + nc, cur ^ 1u);
        }

        // Ensure prior reads/writes from x_l1[cur] finished before SFPU overwrites x_l1[cur]!
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - buf_wr0[cur]) < 0) {
        }
        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - buf_wr1[cur]) < 0) {
        }

        volatile NcVecOpDesc &vd = pf_vec_desc();
        vd.mode = 0u;
        vd.n_rows = NC_DIM >> 4; // 192 Dst rows = 3,072 elems
        vd.src0_l1 = r_l1[cur][0];
        vd.src1_l1 = r_l1[cur][1];
        vd.src2_l1 = r_l1[cur][2];
        vd.src3_l1 = (uint32_t)(uintptr_t)nw;
        vd.out0_l1 = x_l1[cur];
        vd.aux_l1 = aux_l1;
        vd.p0_bits = nc_math::f2u(alpha[0]);
        vd.p1_bits = nc_math::f2u(alpha[1]);
        vd.p2_bits = nc_math::f2u(alpha[2]);
        vd.p3_bits = nc_math::f2u(1.0f / float(NC_DIM));
        vd.p4_bits = nc_math::f2u(1e-5f);
        pf_run_vec_op(NC_PF_TRISC_PF_WR_MATCH);

        if (write_rm) {
            gdp_noc1_write_chunked(c.dram_noc1[ch], rm_a + (t >> 3) * (NC_DIM * 2u), x_l1[cur], NC_DIM * 2u, vc, wr1);
            buf_wr1[cur] = wr1;
        }

        // Direct on-chip NOC0 L1-to-L1 scatter into kBlkRowBuf (staggered ks, bidx = ks*m_blocks+mb -> ZERO incast!)
        const uint32_t mb = t >> 6;
        const uint32_t r = t & 63u;
        uint32_t ks = r % kSteps;
        const uint32_t b0 = ks * m_blocks + mb;
        uint32_t dst_rank = b0 % nc;
        uint32_t slot = b0 / nc;
        for (uint32_t ki = 0u; ki < kSteps; ++ki) {
            const uint32_t src_addr = x_l1[cur] + ks * 128u;
            const uint32_t dst_addr = kBlkRowBuf + slot * 8192u + r * 128u;
            if (dst_rank == rank) {
                const auto *s32 = (const uint32_t *)src_addr;
                auto *d32 = (uint32_t *)dst_addr;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    d32[i] = s32[i];
                }
            } else {
                noc0_l1_write_async(self_coord, c.all_coords[dst_rank], dst_addr, src_addr, 128u, vc, wr0);
            }
            if (++ks == kSteps) {
                ks = 0u;
                dst_rank = mb % nc;
                slot = mb / nc;
            } else {
                dst_rank += m_blocks;
                if (dst_rank >= nc) {
                    dst_rank -= nc;
                    ++slot;
                }
            }
        }
        buf_wr0[cur] = wr0;
    }
    noc0_l1_drain(wr0);
    gdp_noc1_drain(wr1);
    sync_chip();

    const uint32_t t_repack = wall_clock();
    pf_repack_l1_rows_to_ablk(kBlkRowBuf, ablk, C, kSteps);
    nc_prof_add(rank, 14u, wall_clock() - t_repack);
}

// Wide Residual Write: R[s][t] = bf16(r_f[s] * R[s][t] + w_f[s] * u[t]) via TRISC1 SFPU
// 3-stage pipeline: NOC0 prefetch(t+nc) || SFPU_WIDE_WRITE(t) || NOC1 write(t-nc)!
[[gnu::noinline]] static void pf_wide_write(const float write_logit[3], const float ret_logit[3], uint32_t u_rm,
                                            uint32_t C) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;

    float w_f[3], r_f[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        w_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(2.0f * nc_math::fast_sigmoid(write_logit[s])));
        r_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(1.0f - 0.1f * nc_math::fast_sigmoid(-ret_logit[s])));
    }

    const uint32_t u_l1[2] = {NC_PF_SCRATCH_ADDR + 0x0000u, NC_PF_SCRATCH_ADDR + 0x2000u};
    const uint32_t r_l1[3][3] = {
        {NC_PF_SCRATCH_ADDR + 0x4000u, NC_PF_SCRATCH_ADDR + 0x6000u, NC_PF_SCRATCH_ADDR + 0x8000u},
        {NC_PF_SCRATCH_ADDR + 0xA000u, NC_PF_SCRATCH_ADDR + 0xC000u, NC_PF_SCRATCH_ADDR + 0xE000u},
        {NC_PF_SCRATCH_ADDR + 0x10000u, NC_PF_SCRATCH_ADDR + 0x12000u, NC_PF_SCRATCH_ADDR + 0x14000u},
    };
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t buf_wr1[3] = {wr1, wr1, wr1};
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);

    auto issue_read_ww = [&](uint32_t tok, uint32_t ub, uint32_t rb) {
        const uint32_t ch = tok & 7u;
        const uint32_t base = streams_dram + (tok >> 3) * (3u * NC_DIM * 2u);
        noc0_read_chunked(c.dram_noc0[ch], u_rm + (tok >> 3) * (NC_DIM * 2u), u_l1[ub], NC_DIM * 2u, 0u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], base + 0u * (NC_DIM * 2u), r_l1[rb][0], NC_DIM * 2u, 1u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], base + 1u * (NC_DIM * 2u), r_l1[rb][1], NC_DIM * 2u, 2u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], base + 2u * (NC_DIM * 2u), r_l1[rb][2], NC_DIM * 2u, 3u, vc, rd_t);
    };
    if (rank < C) {
        issue_read_ww(rank, 0u, 0u);
    }

    uint32_t it = 0u;
    uint32_t rb = 0u;
    for (uint32_t t = rank; t < C; t += nc, ++it) {
        const uint32_t ub = it & 1u;
        const uint32_t nxt_rb = (rb == 2u) ? 0u : (rb + 1u);
        const uint32_t ch = t & 7u;
        const uint32_t base = streams_dram + (t >> 3) * (3u * NC_DIM * 2u);
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {}

        // Prefetch next token into (ub^1, nxt_rb) while SFPU runs on (ub, rb)!
        if (t + nc < C) {
            while ((int32_t)(PHYS_RD32(kNoc1WrAck) - buf_wr1[nxt_rb]) < 0) {
            }
            issue_read_ww(t + nc, ub ^ 1u, nxt_rb);
        }

        volatile NcVecOpDesc &vd = pf_vec_desc();
        vd.mode = 0u;
        vd.n_rows = NC_DIM >> 4;
        vd.src0_l1 = u_l1[ub];
        vd.src1_l1 = r_l1[rb][0];
        vd.src2_l1 = r_l1[rb][1];
        vd.src3_l1 = r_l1[rb][2];
        vd.p0_bits = nc_math::f2u(r_f[0]);
        vd.p1_bits = nc_math::f2u(w_f[0]);
        vd.p2_bits = nc_math::f2u(r_f[1]);
        vd.p3_bits = nc_math::f2u(w_f[1]);
        vd.p4_bits = nc_math::f2u(r_f[2]);
        vd.p5_bits = nc_math::f2u(w_f[2]);
        pf_run_vec_op(NC_PF_TRISC_SFPU_WIDE_WRITE);

        gdp_noc1_write_chunked(c.dram_noc1[ch], base + 0u * (NC_DIM * 2u), r_l1[rb][0], NC_DIM * 2u, vc, wr1);
        gdp_noc1_write_chunked(c.dram_noc1[ch], base + 1u * (NC_DIM * 2u), r_l1[rb][1], NC_DIM * 2u, vc, wr1);
        gdp_noc1_write_chunked(c.dram_noc1[ch], base + 2u * (NC_DIM * 2u), r_l1[rb][2], NC_DIM * 2u, vc, wr1);
        buf_wr1[rb] = wr1;
        rb = nxt_rb;
    }
    gdp_noc1_drain(wr1);
    sync_chip();
}

// Optional hidden-state snapshot dump for LAST token (t = C - 1): writes [3, 3072] FP32 to cfg.snap_dram_addr
// (bit-identical layout to overlay_decode::dump_stream_snap)!
static inline bool pf_is_sp_mode(uint32_t C) {
    return (cfg_ro().num_chips == 4u) && (C >= 256u) && ((C & 255u) == 0u);
}

// Gather last real token (t = C_eff - 1, on owner_chip in sp_mode) 3 streams [3, 3072] BF16 (18,432 B) to
// dst_l1 + owner_chip * 0x5000 on rank 0 of ALL 4 chips via 18 KiB L1-to-L1 ERISC All-Gather (<15 us).
[[gnu::noinline]] static uint32_t pf_gather_last_tok_streams_sp(uint32_t dst_l1, uint32_t C, uint32_t C_real = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t C_eff = (C_real > 0u && C_real < C) ? C_real : C;
    const uint32_t C_loc = C >> 2;
    const uint32_t t_last = C_eff - 1u;
    const uint32_t owner_chip = t_last / C_loc;
    sync_chip();
    if (c.core_rank == 0u) {
        const uint32_t m_loc_cnt = C_loc >> 6;
        const uint32_t ch_shard = m_loc_cnt * 6u * TT_MM_BF16_BLOCK_BYTES;
        const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;
        const uint32_t blk_tmp = dst_l1 + 4u * 0x5000u; // 8,192 B above 4 x 20 KiB AG slots
        if (c.chip_rank == owner_chip) {
            const uint32_t tl = t_last - owner_chip * C_loc;
            const uint32_t ml = tl >> 6;
            const uint32_t row = tl & 63u;
            auto *my_dst = (uint16_t *)(dst_l1 + c.chip_rank * 0x5000u);
            for (uint32_t s = 0u; s < NC_STREAMS; ++s) {
                uint16_t *sd = my_dst + s * NC_DIM;
                for (uint32_t ks = 0u; ks < (NC_DIM >> 6); ++ks) {
                    const uint32_t blk_idx = ml * (NC_DIM >> 6) + ks;
                    noc0_read_sync(c.dram_noc0[blk_idx & 7u],
                                   streams_dram + s * ch_shard + (blk_idx >> 3) * TT_MM_BF16_BLOCK_BYTES, blk_tmp,
                                   TT_MM_BF16_BLOCK_BYTES);
                    for (uint32_t f = 0u; f < 4u; ++f) {
                        const auto *s32 = (const uint32_t *)(blk_tmp + f * 2048u + row * 32u);
                        auto *d32 = (uint32_t *)(sd + ks * 64u + f * 16u);
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            d32[i] = s32[i];
                        }
                    }
                }
            }
        }
        FENCE();
        erisc_all_gather_lead(dst_l1, 0x5000u, NC_STREAMS * NC_DIM * 2u);
    }
    sync_chip();
    return owner_chip;
}

// Sequence-Parallel (C/4) Wide-Residual Initialization: chip r initializes ONLY its local C/4 tokens
// into 4-face 64x64 blocked R_streams_blk[3][m_loc][ks] (O_blk ordering: ch = blk_idx&7, slot = blk_idx>>3).
[[gnu::noinline]] static void pf_init_streams_from_embed_sp(uint32_t C) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t C_loc = C >> 2;
    const uint32_t m_loc_cnt = C_loc >> 6;
    constexpr uint32_t kSteps = NC_DIM >> 6; // 48
    const uint32_t total = m_loc_cnt * kSteps;
    const uint32_t ch_shard = m_loc_cnt * 6u * TT_MM_BF16_BLOCK_BYTES;
    const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;

    const uint32_t tok_l1[2] = {NC_PF_X_ACT_ADDR, NC_PF_X_ACT_ADDR + 0x2000u};
    constexpr uint32_t kBlkRowBuf = NC_PF_X_ACT_ADDR + 0x6000u; // <= 8 * 8 KiB = 64 KiB on 10-col
    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
    uint32_t tbuf_tgt[2] = {wr0, wr0};

    uint32_t it = 0u;
    for (uint32_t tl = rank; tl < C_loc; tl += nc, ++it) {
        const uint32_t cur = it & 1u;
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - tbuf_tgt[cur]) < 0) {
        }
        const uint32_t t = c.chip_rank * C_loc + tl;
        noc0_read_sync(c.dram_noc0[t & 7u], c.pf_embed_dram_addr + (t >> 3) * (NC_DIM * 2u), tok_l1[cur], NC_DIM * 2u);
        const uint32_t ml = tl >> 6;
        const uint32_t r = tl & 63u;
        uint32_t ks = r % kSteps;
        for (uint32_t ki = 0u; ki < kSteps; ++ki) {
            const uint32_t blk_idx = ml * kSteps + ks;
            const uint32_t dst_rank = blk_idx % nc;
            const uint32_t slot = blk_idx / nc;
            const uint32_t src_addr = tok_l1[cur] + ks * 128u;
            const uint32_t dst_addr = kBlkRowBuf + slot * 8192u + r * 128u;
            if (dst_rank == rank) {
                const auto *s32 = (const uint32_t *)src_addr;
                auto *d32 = (uint32_t *)dst_addr;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    d32[i] = s32[i];
                }
            } else {
                noc0_l1_write_async(self_coord, c.all_coords[dst_rank], dst_addr, src_addr, 128u, vc, wr0);
            }
            if (++ks == kSteps) {
                ks = 0u;
            }
        }
        tbuf_tgt[cur] = wr0;
    }
    noc0_l1_drain(wr0);
    sync_chip();

    const uint32_t out_blk[2] = {NC_PF_SCRATCH_ADDR, NC_PF_SCRATCH_ADDR + 0x2000u};
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t out_tgt[2] = {wr1, wr1};
    uint32_t s_idx = 0u;
    for (uint32_t blk_idx = rank; blk_idx < total; blk_idx += nc, ++s_idx) {
        const uint32_t cur = s_idx & 1u;
        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - out_tgt[cur]) < 0) {
        }
        const auto *src_rm = (const uint32_t *)(kBlkRowBuf + s_idx * 8192u);
        auto *dst_4f = (uint32_t *)out_blk[cur];
        for (uint32_t r = 0u; r < 64u; ++r) {
            const uint32_t *sr = src_rm + r * 32u;
            uint32_t *d0 = dst_4f + (0u * 64u + r) * 8u;
            uint32_t *d1 = dst_4f + (1u * 64u + r) * 8u;
            uint32_t *d2 = dst_4f + (2u * 64u + r) * 8u;
            uint32_t *d3 = dst_4f + (3u * 64u + r) * 8u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                d0[i] = sr[i];
                d1[i] = sr[8u + i];
                d2[i] = sr[16u + i];
                d3[i] = sr[24u + i];
            }
        }
        FENCE();
        const uint32_t ch = blk_idx & 7u;
        const uint32_t slot = blk_idx >> 3;
        for (uint32_t st = 0u; st < NC_STREAMS; ++st) {
            gdp_noc1_write_chunked(c.dram_noc1[ch], streams_dram + st * ch_shard + slot * TT_MM_BF16_BLOCK_BYTES,
                                   out_blk[cur], TT_MM_BF16_BLOCK_BYTES, vc, wr1);
        }
        out_tgt[cur] = wr1;
    }
    gdp_noc1_drain(wr1);
    sync_chip();
}

static inline void pf_copy_u32_x4(uint32_t *__restrict__ dst, const uint32_t *__restrict__ src, uint32_t n_words) {
    // 8-word load-before-store blocking hides Blackhole RV32 uncached L1 load latency (~3.5x faster than 4-word)!
    uint32_t i = 0u;
    for (; i + 8u <= n_words; i += 8u) {
        uint32_t v0 = src[i + 0u], v1 = src[i + 1u], v2 = src[i + 2u], v3 = src[i + 3u];
        uint32_t v4 = src[i + 4u], v5 = src[i + 5u], v6 = src[i + 6u], v7 = src[i + 7u];
        asm volatile("" : "+r"(v0), "+r"(v1), "+r"(v2), "+r"(v3), "+r"(v4), "+r"(v5), "+r"(v6), "+r"(v7));
        dst[i + 0u] = v0;
        dst[i + 1u] = v1;
        dst[i + 2u] = v2;
        dst[i + 3u] = v3;
        dst[i + 4u] = v4;
        dst[i + 5u] = v5;
        dst[i + 6u] = v6;
        dst[i + 7u] = v7;
    }
    for (; i + 4u <= n_words; i += 4u) {
        uint32_t a = src[i + 0u], b = src[i + 1u], c0 = src[i + 2u], d0 = src[i + 3u];
        asm volatile("" : "+r"(a), "+r"(b), "+r"(c0), "+r"(d0));
        dst[i + 0u] = a;
        dst[i + 1u] = b;
        dst[i + 2u] = c0;
        dst[i + 3u] = d0;
    }
    for (; i < n_words; ++i) {
        dst[i] = src[i];
    }
}

// Core Pass 3: 1 batched SP_WR_BLK(mode=1) reading nw_l1 directly (ZERO nw_4r_all BRISC copy!)
// -> writes local shard into ablk_dram (+ chip_rank * ch_shard if do_ag); oblk_order=true writes O_blk-ordered shard
// (ch = blk_idx & 7, slot = blk_idx >> 3) for exact 8-ch ERISC AG when m_loc_cnt % 8 != 0!
[[gnu::noinline]] static void pf_wr_norm_sp_pass3_write(uint32_t C, uint32_t ablk_dram, bool do_ag, bool oblk_order,
                                                        uint32_t h_keep_base, uint32_t nw_l1, uint32_t inv_rms_all,
                                                        uint32_t nw_ptrs_l1, uint32_t ir_ptrs_l1, uint32_t a_out_base,
                                                        uint32_t &wr1) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t m_loc_cnt = (C >> 6) >> 2;
    constexpr uint32_t kSteps = NC_DIM >> 6; // 48
    const uint32_t total = m_loc_cnt * kSteps;
    const uint32_t ch_shard = m_loc_cnt * 6u * TT_MM_BF16_BLOCK_BYTES;
    const uint32_t n_blks = (rank < total) ? ((total - 1u - rank) / nc + 1u) : 0u;
    const uint32_t ablk_dst_base = ablk_dram + (do_ag ? (c.chip_rank * ch_shard) : 0u);
    if (n_blks == 0u) {
        return;
    }

    if (n_blks == 1u) {
        const uint32_t ml = rank / kSteps;
        const uint32_t ks = rank - ml * kSteps;
        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = 1u;
        sd.src0_l1 = h_keep_base;
        sd.src1_l1 = nw_l1 + ks * 256u;
        sd.u_l1[1] = 1u; // direct nw_l1 4x replicate in TRISC0 (ZERO nw_4r_all copy!)
        sd.aux_l1 = inv_rms_all + ml * 256u;
        sd.out0_l1 = a_out_base;
        pf_run_sp_op(NC_PF_TRISC_SP_WR_BLK);
        const uint32_t ch_a = oblk_order ? (rank & 7u) : (ml & 7u);
        const uint32_t slot_loc = oblk_order ? (rank >> 3) : ((ml >> 3) * kSteps + ks);
        gdp_noc1_write_chunked(c.dram_noc1[ch_a], ablk_dst_base + slot_loc * TT_MM_BF16_BLOCK_BYTES, a_out_base,
                               TT_MM_BF16_BLOCK_BYTES, vc, wr1);
    } else {
        auto *ir_ptrs = (uint32_t *)ir_ptrs_l1;
        auto *nw_ptrs = (uint32_t *)nw_ptrs_l1;
        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const uint32_t blk_idx = rank + bi * nc;
            const uint32_t ml = blk_idx / kSteps;
            const uint32_t ks = blk_idx - ml * kSteps;
            ir_ptrs[bi] = inv_rms_all + ml * 256u;
            nw_ptrs[bi] = nw_l1 + ks * 256u;
        }
        FENCE();

        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = 1u;
        sd.count = n_blks;
        sd.u_l1[0] = ir_ptrs_l1;
        sd.u_l1[1] = nw_ptrs_l1;
        sd.src0_l1 = h_keep_base;
        sd.src1_l1 = nw_l1;
        sd.out0_l1 = a_out_base;
        sd.o_ready = 0u;
        sd.o_free = 4u;
        const PfSpHandle h3 = pf_launch_sp_op(NC_PF_TRISC_SP_WR_BLK);

        uint32_t slot_tgt[4] = {wr1, wr1, wr1, wr1};
        uint32_t wr_done = 0u;
        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            while (sd.o_ready <= bi) {
                while (wr_done < bi && (int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                    ++wr_done;
                    sd.o_free = wr_done + 4u;
                    FENCE();
                }
                FENCE();
            }
            const uint32_t blk_idx = rank + bi * nc;
            const uint32_t ml = blk_idx / kSteps;
            const uint32_t ks = blk_idx - ml * kSteps;
            const uint32_t ch_a = oblk_order ? (blk_idx & 7u) : (ml & 7u);
            const uint32_t slot_loc = oblk_order ? (blk_idx >> 3) : ((ml >> 3) * kSteps + ks);
            gdp_noc1_write_chunked(c.dram_noc1[ch_a], ablk_dst_base + slot_loc * TT_MM_BF16_BLOCK_BYTES,
                                   a_out_base + (bi & 3u) * TT_MM_BF16_BLOCK_BYTES, TT_MM_BF16_BLOCK_BYTES, vc, wr1);
            slot_tgt[bi & 3u] = wr1;
            while (wr_done <= bi && (int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                ++wr_done;
                sd.o_free = wr_done + 4u;
                FENCE();
            }
        }
        while (wr_done < n_blks) {
            if ((int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                ++wr_done;
                sd.o_free = wr_done + 4u;
                FENCE();
            }
        }
        pf_wait_sp_op(h3);
    }
}

// Shared Pass-3 write + optional 4-chip ERISC All-Gather into A_blk layout (ch = global_mb & 7):
//   - !need_ag || (m_loc_cnt & 7) == 0 (C = 2048/4096): zero-copy in-place fast path untouched!
//   - need_ag && (m_loc_cnt & 7) != 0 (C = 256*k, k % 8 != 0): O_blk-ordered stage in kPfScrExpOut -> AG -> 120c re-stripe!
[[gnu::noinline]] static void pf_sp_pass3_write_and_ag(uint32_t C, uint32_t ablk_dram, bool do_ag, bool sync_if_no_ag,
                                                       uint32_t h_keep_base, uint32_t nw_l1, uint32_t inv_rms_all,
                                                       uint32_t nw_ptrs_l1, uint32_t ir_ptrs_l1, uint32_t a_out_base) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t m_loc_cnt = (C >> 6) >> 2;
    constexpr uint32_t kSteps = NC_DIM >> 6; // 48
    const uint32_t total = m_loc_cnt * kSteps;
    const uint32_t ch_shard = m_loc_cnt * 6u * TT_MM_BF16_BLOCK_BYTES;
    const bool need_ag = do_ag && (c.num_chips > 1u);
    const bool restripe_ag = need_ag && ((m_loc_cnt & 7u) != 0u);
    const uint32_t stage = restripe_ag ? (c.pf_scratch_dram_addr + kPfScrExpOut) : ablk_dram;

    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    pf_wr_norm_sp_pass3_write(C, stage, need_ag, restripe_ag, h_keep_base, nw_l1, inv_rms_all, nw_ptrs_l1, ir_ptrs_l1,
                              a_out_base, wr1);
    gdp_noc1_drain(wr1);

    if (need_ag) {
        const uint32_t t_coll = wall_clock();
        erisc_dram8_all_gather(stage + c.chip_rank * ch_shard, stage, ch_shard);
        const uint32_t d_coll = wall_clock() - t_coll;
        nc_prof_add(rank, 15u, d_coll);
        if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
            pf_detail_prof().wrww_cyc_erisc_ag += uint64_t(d_coll);
        }
        if (restripe_ag) {
            const uint32_t g_total = c.num_chips * total;
            const uint32_t buf0 = a_out_base;
            const uint32_t buf1 = a_out_base + TT_MM_BF16_BLOCK_BYTES;
            uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
            uint32_t wr_t = PHYS_RD32(kNoc1WrAck);
            uint32_t b_wr[2] = {wr_t, wr_t};
            uint32_t it = 0u;
            for (uint32_t g = rank; g < g_total; g += nc, ++it) {
                const uint32_t cur = it & 1u;
                const uint32_t lbuf = cur ? buf1 : buf0;
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - b_wr[cur]) < 0) {
                }
                const uint32_t p = g / total;
                const uint32_t blk_idx = g - p * total;
                const uint32_t ml = blk_idx / kSteps;
                const uint32_t ks = blk_idx - ml * kSteps;
                noc0_read_chunked(c.dram_noc0[blk_idx & 7u],
                                  stage + p * ch_shard + (blk_idx >> 3) * TT_MM_BF16_BLOCK_BYTES, lbuf,
                                  TT_MM_BF16_BLOCK_BYTES, cur, vc, rd_t);
                gdp_noc0_drain(rd_t);
                const uint32_t global_mb = p * m_loc_cnt + ml;
                const uint32_t dst_slot = (global_mb >> 3) * kSteps + ks;
                gdp_noc1_write_chunked(c.dram_noc1[global_mb & 7u], ablk_dram + dst_slot * TT_MM_BF16_BLOCK_BYTES,
                                       lbuf, TT_MM_BF16_BLOCK_BYTES, vc, wr_t);
                b_wr[cur] = wr_t;
            }
            gdp_noc1_drain(wr_t);
            sync_chip();
        }
    } else if (sync_if_no_ag) {
        sync_chip(); // Ensure all cores' local A_blk DRAM writes land before run_gemm64 reads A_blk!
    }
}

// Shared Pass 2 (inv_rms reduction + nw_l1/inv_rms mcast) & Pass 3 (SP_WR_BLK mode=1 -> A_blk + optional AG/rm)
// used identically by both pf_wide_read_norm_sp and fused pf_rs_ww_wr_norm_sp!
[[gnu::noinline]] static void pf_wr_norm_sp_pass23(uint32_t norm_dram_addr, uint32_t C, bool write_rm, bool do_ag,
                                                   uint32_t nw_l1, uint32_t ssq_recv, uint32_t inv_rms_all,
                                                   uint32_t nw_ptrs_l1, uint32_t ir_ptrs_l1, uint32_t a_out_base,
                                                   uint32_t ablk_dram_override = 0u,
                                                   uint32_t h_keep_base = NC_PF_X_ACT_ADDR) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t vc = rank & 3u;
    const uint32_t m_loc_cnt = (C >> 6) >> 2;
    constexpr uint32_t kSteps = NC_DIM >> 6; // 48
    const uint32_t ablk_dram = (ablk_dram_override != 0u) ? ablk_dram_override : (c.pf_scratch_dram_addr + kPfScrABlk);

    // Pass 2: m_loc owners reduce 48 partial sum_sq[64] -> inv_rms[64] on TRISC1 SFPU; Core 0 overlaps nw_l1 DRAM read!
    uint32_t rd_nw = PHYS_RD32(kNoc0RdResp);
    if (rank == 0u) {
        noc0_read_chunked(c.dram_noc0[0], norm_dram_addr, nw_l1, NC_DIM * 4u, 7u, vc, rd_nw);
    }
    if (rank < m_loc_cnt) {
        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = 2u;
        sd.src0_l1 = ssq_recv;
        sd.out0_l1 = inv_rms_all + rank * 256u;
        sd.p[0] = nc_math::f2u(1.0f / float(NC_DIM));
        sd.p[1] = nc_math::f2u(1e-5f);
        sd.p[2] = kSteps;
        pf_run_sp_op(NC_PF_TRISC_SP_WR_BLK);
        if (rank != 0u) {
            noc0_write_sync(c.lead_coord, inv_rms_all + rank * 256u, inv_rms_all + rank * 256u, 256u);
        }
    }
    if (rank == 0u) {
        gdp_noc0_drain(rd_nw);
    }
    sync_chip();
    if (rank == 0u) {
        noc0_mcast_all(nw_l1, nw_l1, NC_DIM * 4u);
        noc0_mcast_all(inv_rms_all, inv_rms_all, m_loc_cnt * 256u);
    }
    sync_chip();

    // Pass 3: 1 batched SP_WR_BLK(mode=1) on L1-resident h_blk -> write into A_blk (+ optional 4-chip AG)!
    pf_sp_pass3_write_and_ag(C, ablk_dram, do_ag, true, h_keep_base, nw_l1, inv_rms_all, nw_ptrs_l1, ir_ptrs_l1,
                             a_out_base);

    if (write_rm) {
        pf_oblk_to_rm(ablk_dram, c.pf_scratch_dram_addr + kPfScrRmA, C, NC_DIM, NC_DIM * 2u, true);
    }
}

// Sequence-Parallel (C/4) 3-Pass Blocked Wide-Read + RMSNorm -> IN-PLACE ZERO-COPY ERISC AG into kPfScrABlk!
// Pass 1: Read local R_streams_blk[0..2] -> SP_WR_BLK(mode=0) -> keep h_blk in L1 + send 64-row sum_sq to owner m_loc.
// Pass 2: m_loc owners reduce 48 blocks -> inv_rms[64] -> Core 0 mcast (nw_l1 + inv_rms).
// Pass 3: SP_WR_BLK(mode=1) on L1-resident h_blk -> write directly to A_blk (+ chip_rank*ch_shard if AG) -> in-place AG!
[[gnu::noinline]] static void pf_wide_read_norm_sp(const float read_logit[3], uint32_t norm_dram_addr, uint32_t C,
                                                   bool write_rm = false, bool do_ag = true) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t m_loc_cnt = (C >> 6) >> 2; // 8 (C=2048) or 16 (C=4096)
    constexpr uint32_t kSteps = NC_DIM >> 6;  // 48
    const uint32_t total = m_loc_cnt * kSteps;
    const uint32_t ch_shard = m_loc_cnt * 6u * TT_MM_BF16_BLOCK_BYTES;
    const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;

    float alpha[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(read_logit[s])));
    }

    constexpr uint32_t kHKeepBase = NC_PF_X_ACT_ADDR; // <= 8 * 8 KiB = 64 KiB on 10-col (<< 656 KiB window)
    static_assert(kHKeepBase + ((16u * 48u + 99u) / 100u) * 8192u <= NC_PF_SCRATCH_ADDR,
                  "pf_wide_read_norm_sp h_keep overflow");
    const uint32_t nw_l1 = NC_PF_SCRATCH_ADDR + 0x00000u;     // 12,288 B
    const uint32_t r_l1[2][3] = {
        {NC_PF_SCRATCH_ADDR + 0x04000u, NC_PF_SCRATCH_ADDR + 0x06000u, NC_PF_SCRATCH_ADDR + 0x08000u},
        {NC_PF_SCRATCH_ADDR + 0x0A000u, NC_PF_SCRATCH_ADDR + 0x0C000u, NC_PF_SCRATCH_ADDR + 0x0E000u},
    };
    const uint32_t aux_l1 = NC_PF_SCRATCH_ADDR + 0x10000u; // 2 x 4,096 B (64x16 FP32 sum_sq ring)
    const uint32_t ssq_send[2] = {NC_PF_SCRATCH_ADDR + 0x12000u, NC_PF_SCRATCH_ADDR + 0x12100u}; // 2 x 256 B
    const uint32_t ssq_recv = NC_PF_SCRATCH_ADDR + 0x13000u;    // 48 x 256 B = 12,288 B
    const uint32_t inv_rms_all = NC_PF_SCRATCH_ADDR + 0x16000u; // 16 x 256 B = 4,096 B
    const uint32_t nw_4r_all = NC_PF_SCRATCH_ADDR + 0x17000u;   // <= 16 x 1,024 B = 16 KiB
    const uint32_t ir_ptrs_l1 = NC_PF_SCRATCH_ADDR + 0x1B000u;  // <= 16 x 4 B
    const uint32_t a_out_base = NC_PF_SCRATCH_ADDR + 0x1C000u;  // 4 x 8 KiB = 32 KiB
    static_assert(NC_PF_SCRATCH_ADDR + 0x24000u <= 0x157000u, "pf_wide_read_norm_sp scratch overflow");

    const uint32_t n_blks = (rank < total) ? ((total - 1u - rank) / nc + 1u) : 0u;

    // Pass 1: Read R[0..2] -> 1 batched SP_WR_BLK(mode=0) -> keep h_blk in kHKeepBase[bi] + send sum_sq[64]!
    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
    uint32_t ssq_tgt[2] = {wr0, wr0};
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    auto issue_read_r3 = [&](uint32_t blk_idx, uint32_t b) {
        const uint32_t ch = blk_idx & 7u;
        const uint32_t slot = blk_idx >> 3;
        noc0_read_chunked(c.dram_noc0[ch], streams_dram + 0u * ch_shard + slot * TT_MM_BF16_BLOCK_BYTES, r_l1[b][0],
                          TT_MM_BF16_BLOCK_BYTES, 0u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], streams_dram + 1u * ch_shard + slot * TT_MM_BF16_BLOCK_BYTES, r_l1[b][1],
                          TT_MM_BF16_BLOCK_BYTES, 1u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], streams_dram + 2u * ch_shard + slot * TT_MM_BF16_BLOCK_BYTES, r_l1[b][2],
                          TT_MM_BF16_BLOCK_BYTES, 2u, vc, rd_t);
    };
    auto wait_read_r3 = [&](uint32_t tgt) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u)) {
        }
    };
    auto send_ssq = [&](uint32_t blk_idx, uint32_t aux_src, uint32_t cur) {
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - ssq_tgt[cur]) < 0) {
        }
        const uint32_t ml = blk_idx / kSteps;
        const uint32_t ks = blk_idx - ml * kSteps;
        const auto *aux_f = (const uint32_t *)aux_src;
        if (ml == rank) {
            auto *dst32 = (uint32_t *)(ssq_recv + ks * 256u);
            for (uint32_t r = 0u; r < 64u; ++r) {
                dst32[r] = aux_f[r * 16u];
            }
        } else {
            auto *sbuf = (uint32_t *)ssq_send[cur];
            for (uint32_t r = 0u; r < 64u; ++r) {
                sbuf[r] = aux_f[r * 16u];
            }
            FENCE();
            noc0_l1_write_async(self_coord, c.all_coords[ml], ssq_recv + ks * 256u, ssq_send[cur], 256u, vc, wr0);
            ssq_tgt[cur] = wr0;
        }
    };

    if (n_blks == 1u) {
        issue_read_r3(rank, 0u);
        wait_read_r3(rd_t);
        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = 0u;
        sd.r_l1[0] = r_l1[0][0];
        sd.r_l1[1] = r_l1[0][1];
        sd.r_l1[2] = r_l1[0][2];
        sd.out0_l1 = kHKeepBase;
        sd.aux_l1 = aux_l1;
        sd.p[0] = nc_math::f2u(alpha[0]);
        sd.p[1] = nc_math::f2u(alpha[1]);
        sd.p[2] = nc_math::f2u(alpha[2]);
        pf_run_sp_op(NC_PF_TRISC_SP_WR_BLK);
        send_ssq(rank, aux_l1, 0u);
    } else if (n_blks > 1u) {
        issue_read_r3(rank, 0u);
        wait_read_r3(rd_t);

        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = 0u;
        sd.count = n_blks;
        sd.r_l1[0] = r_l1[0][0];
        sd.r_l1[1] = r_l1[0][1];
        sd.r_l1[2] = r_l1[0][2];
        sd.out0_l1 = kHKeepBase;
        sd.aux_l1 = aux_l1;
        sd.p[0] = nc_math::f2u(alpha[0]);
        sd.p[1] = nc_math::f2u(alpha[1]);
        sd.p[2] = nc_math::f2u(alpha[2]);
        sd.w_ready = 1u;
        sd.w_free = 0u;
        sd.o_ready = 0u;
        sd.o_free = 2u;
        const PfSpHandle h1 = pf_launch_sp_op(NC_PF_TRISC_SP_WR_BLK);

        issue_read_r3(rank + nc, 1u);
        uint32_t nxt_rd_t = rd_t;

        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const uint32_t blk_idx = rank + bi * nc;
            const uint32_t cur = bi & 1u;
            if (bi + 1u < n_blks) {
                wait_read_r3(nxt_rd_t);
                sd.w_ready = bi + 2u;
                FENCE();
            }
            while (sd.o_ready <= bi) {
                FENCE();
            }
            send_ssq(blk_idx, aux_l1 + cur * 4096u, cur);
            sd.o_free = bi + 3u;
            FENCE();
            if (bi + 2u < n_blks) {
                while (sd.w_free <= bi) {
                    FENCE();
                }
                issue_read_r3(blk_idx + 2u * nc, cur);
                nxt_rd_t = rd_t;
            }
        }
        pf_wait_sp_op(h1);
    }
    noc0_l1_drain(wr0);
    sync_chip();

    pf_wr_norm_sp_pass23(norm_dram_addr, C, write_rm, do_ag, nw_l1, ssq_recv, inv_rms_all, nw_4r_all, ir_ptrs_l1,
                         a_out_base);
}

// Sequence-Parallel (C/4) Wide-Write directly on 64x64 O_blk -> R_streams_blk:
//   ww_mode == 0: Reduce-Scatter + Fused 4-chip BF16 AR Sum + 3-stream Wide-Write
//   ww_mode == 1: SP-local 1-way (oblk_dram only, ZERO ERISC RS, ZERO 4-way AR!)
//   ww_mode == 2: SP-local 2-way (oblk_dram + oblk1_dram, ZERO ERISC RS, ZERO add_shared_to_oblk!)
[[gnu::noinline]] static void pf_rs_wide_write_blk(const float write_logit[3], const float ret_logit[3],
                                                   uint32_t oblk_dram, uint32_t C, uint32_t ww_mode = 0u,
                                                   uint32_t oblk1_dram = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t m_loc_cnt = (C >> 6) >> 2;
    constexpr uint32_t kSteps = NC_DIM >> 6; // 48
    const uint32_t total = m_loc_cnt * kSteps;
    const uint32_t ch_shard = m_loc_cnt * 6u * TT_MM_BF16_BLOCK_BYTES;
    const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;
    const uint32_t stage_dram = c.pf_scratch_dram_addr + kPfScrExpOut;

    if (ww_mode == 0u || ww_mode == 3u) {
        const uint32_t t_coll = wall_clock();
        erisc_dram8_reduce_scatter(oblk_dram, stage_dram, ch_shard);
        nc_prof_add(rank, 15u, wall_clock() - t_coll);
    }

    float w_f[3], r_f[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        w_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(2.0f * nc_math::fast_sigmoid(write_logit[s])));
        r_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(1.0f - 0.1f * nc_math::fast_sigmoid(-ret_logit[s])));
    }

    const uint32_t u_l1[2][4] = {
        {NC_PF_SCRATCH_ADDR + 0x00000u, NC_PF_SCRATCH_ADDR + 0x02000u, NC_PF_SCRATCH_ADDR + 0x04000u,
         NC_PF_SCRATCH_ADDR + 0x06000u},
        {NC_PF_SCRATCH_ADDR + 0x08000u, NC_PF_SCRATCH_ADDR + 0x0A000u, NC_PF_SCRATCH_ADDR + 0x0C000u,
         NC_PF_SCRATCH_ADDR + 0x0E000u},
    };
    const uint32_t r_l1[3][3] = {
        {NC_PF_SCRATCH_ADDR + 0x10000u, NC_PF_SCRATCH_ADDR + 0x12000u, NC_PF_SCRATCH_ADDR + 0x14000u},
        {NC_PF_SCRATCH_ADDR + 0x16000u, NC_PF_SCRATCH_ADDR + 0x18000u, NC_PF_SCRATCH_ADDR + 0x1A000u},
        {NC_PF_SCRATCH_ADDR + 0x1C000u, NC_PF_SCRATCH_ADDR + 0x1E000u, NC_PF_SCRATCH_ADDR + 0x20000u},
    };
    const uint32_t u5_l1[2] = {NC_PF_SCRATCH_ADDR + 0x22000u, NC_PF_SCRATCH_ADDR + 0x24000u};
    static_assert(NC_PF_SCRATCH_ADDR + 0x26000u <= 0x157000u, "pf_rs_wide_write_blk scratch overflow");

    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t buf_wr1[3] = {wr1, wr1, wr1};
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    const uint32_t n_blks = (rank < total) ? ((total - 1u - rank) / nc + 1u) : 0u;

    // Issue async NOC0 reads (1/2/4 u blocks + optional u5 + 3 residual streams; strictly < 8 in-flight Hard Law #1!)
    auto issue_read_7 = [&](uint32_t blk_idx, uint32_t ub, uint32_t rb) {
        const uint32_t ch = blk_idx & 7u;
        const uint32_t slot_off = (blk_idx >> 3) * TT_MM_BF16_BLOCK_BYTES;
        if (ww_mode == 0u || ww_mode == 3u) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t src = (p == c.chip_rank) ? (oblk_dram + c.chip_rank * ch_shard + slot_off)
                                                        : (stage_dram + p * ch_shard + slot_off);
                noc0_read_chunked(c.dram_noc0[ch], src, u_l1[ub][p], TT_MM_BF16_BLOCK_BYTES, p, vc, rd_t);
            }
            if (ww_mode == 3u) {
                // Drain 4 u_shared reads before issuing u5 + R[0..2] so in-flight DRAM txns <= 4 (< 8 Hard Law #1!)
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       !noc_id_idle(kNoc0, 1u) || !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
                }
                noc0_read_chunked(c.dram_noc0[ch], oblk1_dram + slot_off, u5_l1[ub], TT_MM_BF16_BLOCK_BYTES, 0u, vc,
                                  rd_t);
            }
        } else {
            noc0_read_chunked(c.dram_noc0[ch], oblk_dram + slot_off, u_l1[ub][0], TT_MM_BF16_BLOCK_BYTES, 0u, vc, rd_t);
            if (ww_mode == 2u) {
                noc0_read_chunked(c.dram_noc0[ch], oblk1_dram + slot_off, u_l1[ub][1], TT_MM_BF16_BLOCK_BYTES, 1u, vc,
                                  rd_t);
            }
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            noc0_read_chunked(c.dram_noc0[ch], streams_dram + s * ch_shard + slot_off, r_l1[rb][s],
                              TT_MM_BF16_BLOCK_BYTES, 4u + s, vc, rd_t);
        }
    };
    auto wait_read_7 = [&](uint32_t tgt) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u) || !noc_id_idle(kNoc0, 4u) ||
               !noc_id_idle(kNoc0, 5u) || !noc_id_idle(kNoc0, 6u)) {
        }
    };

    if (n_blks == 1u) {
        issue_read_7(rank, 0u, 0u);
        wait_read_7(rd_t);
        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = ww_mode;
        sd.src0_l1 = u5_l1[0];
        for (uint32_t p = 0u; p < 4u; ++p) {
            sd.u_l1[p] = u_l1[0][p];
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            sd.r_l1[s] = r_l1[0][s];
            sd.p[s * 2u + 0u] = nc_math::f2u(r_f[s]);
            sd.p[s * 2u + 1u] = nc_math::f2u(w_f[s]);
        }
        pf_run_sp_op(NC_PF_TRISC_SP_RS_WW);
        const uint32_t ch = rank & 7u;
        const uint32_t slot_off = (rank >> 3) * TT_MM_BF16_BLOCK_BYTES;
        for (uint32_t s = 0u; s < 3u; ++s) {
            gdp_noc1_write_chunked(c.dram_noc1[ch], streams_dram + s * ch_shard + slot_off, r_l1[0][s],
                                   TT_MM_BF16_BLOCK_BYTES, vc, wr1);
        }
    } else if (n_blks > 1u) {
        issue_read_7(rank, 0u, 0u);
        wait_read_7(rd_t);

        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = ww_mode;
        sd.count = n_blks;
        sd.src0_l1 = u5_l1[0];
        for (uint32_t p = 0u; p < 4u; ++p) {
            sd.u_l1[p] = u_l1[0][p];
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            sd.r_l1[s] = r_l1[0][s];
            sd.p[s * 2u + 0u] = nc_math::f2u(r_f[s]);
            sd.p[s * 2u + 1u] = nc_math::f2u(w_f[s]);
        }
        sd.w_ready = 1u;
        sd.w_free = 0u;
        sd.o_ready = 0u;
        sd.o_free = 3u;
        const PfSpHandle hww = pf_launch_sp_op(NC_PF_TRISC_SP_RS_WW);

        // Immediately overlap block 1's 7 NOC0 reads while TRISC0/1/2 compute block 0!
        issue_read_7(rank + nc, 1u, 1u);
        uint32_t nxt_rd_t = rd_t;

        for (uint32_t it = 0u; it < n_blks; ++it) {
            const uint32_t blk_idx = rank + it * nc;
            const uint32_t rb = it % 3u;
            if (it + 1u < n_blks) {
                wait_read_7(nxt_rd_t);
                sd.w_ready = it + 2u;
                FENCE();
            }
            while (sd.o_ready <= it) {
                FENCE();
            }
            const uint32_t ch = blk_idx & 7u;
            const uint32_t slot_off = (blk_idx >> 3) * TT_MM_BF16_BLOCK_BYTES;
            for (uint32_t s = 0u; s < 3u; ++s) {
                gdp_noc1_write_chunked(c.dram_noc1[ch], streams_dram + s * ch_shard + slot_off, r_l1[rb][s],
                                       TT_MM_BF16_BLOCK_BYTES, vc, wr1);
            }
            buf_wr1[rb] = wr1;

            if (it + 2u < n_blks) {
                const uint32_t rb2 = (it + 2u) % 3u;
                while (sd.w_free <= it) {
                    FENCE();
                }
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - buf_wr1[rb2]) < 0) {
                }
                issue_read_7(blk_idx + 2u * nc, it & 1u, rb2);
                nxt_rd_t = rd_t;
            }
        }
        pf_wait_sp_op(hww);
    }
    gdp_noc1_drain(wr1);
    sync_chip();
}

// Fused Single-Pass Sequence-Parallel Wide-Write + Wide-Read + RMSNorm (+ optional in-place ERISC AG & rm)!
// Eliminates the 18.9 MB/chip DRAM re-read of R[0..2] and 1 sync_chip() at every Mixer->FFN & FFN->NextBlock boundary.
// 100% BIT-EXACT to pf_rs_wide_write_blk(...) followed by pf_wide_read_norm_sp(...).
[[gnu::noinline]] static void pf_rs_ww_wr_norm_sp(const float write_logit[3], const float ret_logit[3],
                                                  uint32_t oblk_dram, const float read_logit[3],
                                                  uint32_t norm_dram_addr, uint32_t C, uint32_t ww_mode = 0u,
                                                  uint32_t oblk1_dram = 0u, bool write_rm = false, bool do_ag = true) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t m_loc_cnt = (C >> 6) >> 2;
    constexpr uint32_t kSteps = NC_DIM >> 6; // 48
    const uint32_t total = m_loc_cnt * kSteps;
    const uint32_t ch_shard = m_loc_cnt * 6u * TT_MM_BF16_BLOCK_BYTES;
    const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;
    const uint32_t stage_dram = c.pf_scratch_dram_addr + kPfScrExpOut;

    const uint32_t t_p1 = wall_clock();
    uint32_t d_rs = 0u;
    if (ww_mode == 0u || ww_mode == 3u) {
        const uint32_t t_coll = wall_clock();
        erisc_dram8_reduce_scatter(oblk_dram, stage_dram, ch_shard);
        d_rs = wall_clock() - t_coll;
        nc_prof_add(rank, 15u, d_rs);
        if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
            pf_detail_prof().wrww_cyc_erisc_rs += uint64_t(d_rs);
        }
    }

    float w_f[3], r_f[3], alpha[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        w_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(2.0f * nc_math::fast_sigmoid(write_logit[s])));
        r_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(1.0f - 0.1f * nc_math::fast_sigmoid(-ret_logit[s])));
        alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(read_logit[s])));
    }

    constexpr uint32_t kHKeepBase = NC_PF_X_ACT_ADDR; // <= 8 * 8 KiB = 64 KiB on 10-col (<< 656 KiB window)
    static_assert(kHKeepBase + ((16u * 48u + 99u) / 100u) * 8192u <= NC_PF_SCRATCH_ADDR,
                  "pf_rs_ww_wr_norm_sp h_keep overflow");
    const uint32_t u_l1[2][4] = {
        {NC_PF_SCRATCH_ADDR + 0x00000u, NC_PF_SCRATCH_ADDR + 0x02000u, NC_PF_SCRATCH_ADDR + 0x04000u,
         NC_PF_SCRATCH_ADDR + 0x06000u},
        {NC_PF_SCRATCH_ADDR + 0x08000u, NC_PF_SCRATCH_ADDR + 0x0A000u, NC_PF_SCRATCH_ADDR + 0x0C000u,
         NC_PF_SCRATCH_ADDR + 0x0E000u},
    };
    const uint32_t r_l1[3][3] = {
        {NC_PF_SCRATCH_ADDR + 0x10000u, NC_PF_SCRATCH_ADDR + 0x12000u, NC_PF_SCRATCH_ADDR + 0x14000u},
        {NC_PF_SCRATCH_ADDR + 0x16000u, NC_PF_SCRATCH_ADDR + 0x18000u, NC_PF_SCRATCH_ADDR + 0x1A000u},
        {NC_PF_SCRATCH_ADDR + 0x1C000u, NC_PF_SCRATCH_ADDR + 0x1E000u, NC_PF_SCRATCH_ADDR + 0x20000u},
    };
    const uint32_t u5_l1[2] = {NC_PF_SCRATCH_ADDR + 0x22000u, NC_PF_SCRATCH_ADDR + 0x24000u};
    const uint32_t aux_l1 = NC_PF_SCRATCH_ADDR + 0x26000u; // 2 x 4,096 B
    const uint32_t ssq_send[2] = {NC_PF_SCRATCH_ADDR + 0x28000u, NC_PF_SCRATCH_ADDR + 0x28100u}; // 2 x 256 B
    const uint32_t ssq_recv = NC_PF_SCRATCH_ADDR + 0x29000u;    // 48 x 256 B = 12 KiB
    const uint32_t inv_rms_all = NC_PF_SCRATCH_ADDR + 0x2C000u; // 16 x 256 B = 4 KiB
    const uint32_t nw_l1 = NC_PF_SCRATCH_ADDR + 0x2D000u;       // 3072 x 4 B = 12 KiB
    const uint32_t nw_4r_all = NC_PF_SCRATCH_ADDR + 0x30000u;   // <= 16 x 1,024 B = 16 KiB
    const uint32_t ir_ptrs_l1 = NC_PF_SCRATCH_ADDR + 0x34000u;  // <= 16 x 4 B
    const uint32_t a_out_base = NC_PF_SCRATCH_ADDR + 0x35000u;  // 4 x 8 KiB = 32 KiB
    static_assert(NC_PF_SCRATCH_ADDR + 0x3D000u <= 0x157000u, "pf_rs_ww_wr_norm_sp scratch overflow");

    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
    uint32_t ssq_tgt[2] = {wr0, wr0};
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t buf_wr1[3] = {wr1, wr1, wr1};
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    const uint32_t n_blks = (rank < total) ? ((total - 1u - rank) / nc + 1u) : 0u;

    auto issue_read_7 = [&](uint32_t blk_idx, uint32_t ub, uint32_t rb) {
        const uint32_t ch = blk_idx & 7u;
        const uint32_t slot_off = (blk_idx >> 3) * TT_MM_BF16_BLOCK_BYTES;
        if (ww_mode == 0u || ww_mode == 3u) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t src = (p == c.chip_rank) ? (oblk_dram + c.chip_rank * ch_shard + slot_off)
                                                        : (stage_dram + p * ch_shard + slot_off);
                noc0_read_chunked(c.dram_noc0[ch], src, u_l1[ub][p], TT_MM_BF16_BLOCK_BYTES, p, vc, rd_t);
            }
            if (ww_mode == 3u) {
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       !noc_id_idle(kNoc0, 1u) || !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
                }
                noc0_read_chunked(c.dram_noc0[ch], oblk1_dram + slot_off, u5_l1[ub], TT_MM_BF16_BLOCK_BYTES, 0u, vc,
                                  rd_t);
            }
        } else {
            noc0_read_chunked(c.dram_noc0[ch], oblk_dram + slot_off, u_l1[ub][0], TT_MM_BF16_BLOCK_BYTES, 0u, vc, rd_t);
            if (ww_mode == 2u) {
                noc0_read_chunked(c.dram_noc0[ch], oblk1_dram + slot_off, u_l1[ub][1], TT_MM_BF16_BLOCK_BYTES, 1u, vc,
                                  rd_t);
            }
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            noc0_read_chunked(c.dram_noc0[ch], streams_dram + s * ch_shard + slot_off, r_l1[rb][s],
                              TT_MM_BF16_BLOCK_BYTES, 4u + s, vc, rd_t);
        }
    };
    auto wait_read_7 = [&](uint32_t tgt) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u) || !noc_id_idle(kNoc0, 4u) ||
               !noc_id_idle(kNoc0, 5u) || !noc_id_idle(kNoc0, 6u)) {
        }
    };
    auto send_ssq = [&](uint32_t blk_idx, uint32_t aux_src, uint32_t cur) {
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - ssq_tgt[cur]) < 0) {
        }
        const uint32_t ml = blk_idx / kSteps;
        const uint32_t ks = blk_idx - ml * kSteps;
        const auto *aux_f = (const uint32_t *)aux_src;
        if (ml == rank) {
            auto *dst32 = (uint32_t *)(ssq_recv + ks * 256u);
            for (uint32_t r = 0u; r < 64u; ++r) {
                dst32[r] = aux_f[r * 16u];
            }
        } else {
            auto *sbuf = (uint32_t *)ssq_send[cur];
            for (uint32_t r = 0u; r < 64u; ++r) {
                sbuf[r] = aux_f[r * 16u];
            }
            FENCE();
            noc0_l1_write_async(self_coord, c.all_coords[ml], ssq_recv + ks * 256u, ssq_send[cur], 256u, vc, wr0);
            ssq_tgt[cur] = wr0;
        }
    };

    if (n_blks == 1u) {
        issue_read_7(rank, 0u, 0u);
        wait_read_7(rd_t);
        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = ww_mode;
        sd.src0_l1 = u5_l1[0];
        sd.out0_l1 = kHKeepBase;
        sd.aux_l1 = aux_l1;
        for (uint32_t p = 0u; p < 4u; ++p) {
            sd.u_l1[p] = u_l1[0][p];
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            sd.r_l1[s] = r_l1[0][s];
            sd.p[s * 2u + 0u] = nc_math::f2u(r_f[s]);
            sd.p[s * 2u + 1u] = nc_math::f2u(w_f[s]);
            sd.a[s] = nc_math::f2u(alpha[s]);
        }
        pf_run_sp_op(NC_PF_TRISC_SP_WW_WR);
        const uint32_t ch = rank & 7u;
        const uint32_t slot_off = (rank >> 3) * TT_MM_BF16_BLOCK_BYTES;
        for (uint32_t s = 0u; s < 3u; ++s) {
            gdp_noc1_write_chunked(c.dram_noc1[ch], streams_dram + s * ch_shard + slot_off, r_l1[0][s],
                                   TT_MM_BF16_BLOCK_BYTES, vc, wr1);
        }
        send_ssq(rank, aux_l1, 0u);
    } else if (n_blks > 1u) {
        issue_read_7(rank, 0u, 0u);
        wait_read_7(rd_t);

        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = ww_mode;
        sd.count = n_blks;
        sd.src0_l1 = u5_l1[0];
        sd.out0_l1 = kHKeepBase;
        sd.aux_l1 = aux_l1;
        for (uint32_t p = 0u; p < 4u; ++p) {
            sd.u_l1[p] = u_l1[0][p];
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            sd.r_l1[s] = r_l1[0][s];
            sd.p[s * 2u + 0u] = nc_math::f2u(r_f[s]);
            sd.p[s * 2u + 1u] = nc_math::f2u(w_f[s]);
            sd.a[s] = nc_math::f2u(alpha[s]);
        }
        sd.w_ready = 1u;
        sd.w_free = 0u;
        sd.o_ready = 0u;
        sd.o_free = 2u;
        const PfSpHandle h = pf_launch_sp_op(NC_PF_TRISC_SP_WW_WR);

        issue_read_7(rank + nc, 1u, 1u);
        uint32_t nxt_rd_t = rd_t;

        for (uint32_t it = 0u; it < n_blks; ++it) {
            const uint32_t blk_idx = rank + it * nc;
            const uint32_t cur = it & 1u;
            const uint32_t rb = it % 3u;
            if (it + 1u < n_blks) {
                wait_read_7(nxt_rd_t);
                sd.w_ready = it + 2u;
                FENCE();
            }
            while (sd.o_ready <= it) {
                FENCE();
            }
            const uint32_t ch = blk_idx & 7u;
            const uint32_t slot_off = (blk_idx >> 3) * TT_MM_BF16_BLOCK_BYTES;
            for (uint32_t s = 0u; s < 3u; ++s) {
                gdp_noc1_write_chunked(c.dram_noc1[ch], streams_dram + s * ch_shard + slot_off, r_l1[rb][s],
                                       TT_MM_BF16_BLOCK_BYTES, vc, wr1);
            }
            buf_wr1[rb] = wr1;
            send_ssq(blk_idx, aux_l1 + cur * 4096u, cur);
            sd.o_free = it + 3u;
            FENCE();

            if (it + 2u < n_blks) {
                const uint32_t rb2 = (it + 2u) % 3u;
                while (sd.w_free <= it) {
                    FENCE();
                }
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - buf_wr1[rb2]) < 0) {
                }
                issue_read_7(blk_idx + 2u * nc, cur, rb2);
                nxt_rd_t = rd_t;
            }
        }
        pf_wait_sp_op(h);
    }
    gdp_noc1_drain(wr1);
    noc0_l1_drain(wr0);
    sync_chip();
    const uint32_t d_p1 = wall_clock() - t_p1;
    nc_prof_add(rank, 13u, d_p1);
    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
        pf_detail_prof().wrww_cyc_p1_local += uint64_t(d_p1 - d_rs);
    }

    const uint32_t t_p23 = wall_clock();
    const uint64_t ag_before =
        (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) ? pf_detail_prof().wrww_cyc_erisc_ag : 0ull;
    pf_wr_norm_sp_pass23(norm_dram_addr, C, write_rm, do_ag, nw_l1, ssq_recv, inv_rms_all, nw_4r_all, ir_ptrs_l1,
                         a_out_base);
    const uint32_t d_p23 = wall_clock() - t_p23;
    nc_prof_add(rank, 12u, d_p23);
    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
        const uint64_t d_ag = pf_detail_prof().wrww_cyc_erisc_ag - ag_before;
        pf_detail_prof().wrww_cyc_p23_local += (uint64_t(d_p23) > d_ag) ? (uint64_t(d_p23) - d_ag) : 0ull;
    }
}

// Fused Dual-Readout Sequence-Parallel Wide-Write + Dual Wide-Read + Dual RMSNorm (74u = NC_PF_TRISC_SP_WW_WR2)!
// Reads R[0..2] ONCE, updates R[0..2], computes BOTH sc_norm -> sc_ablk_dram (kPfScrRmA) AND
// attn_norm -> attn_ablk_dram (kPfScrABlk, all-gathered), eliminating 28 full SP_WR_BLK passes (-528 MB DRAM)!
// 100% BIT-EXACT to pf_rs_ww_wr_norm_sp(sc_read) followed by pf_wide_read_norm_sp(attn_read).
[[gnu::noinline]] static void pf_rs_ww_wr_norm_sp_dual(
    const float write_logit[3], const float ret_logit[3], uint32_t oblk_dram, const float sc_read_logit[3],
    uint32_t sc_norm_dram, uint32_t sc_ablk_dram, bool sc_do_ag, const float attn_read_logit[3],
    uint32_t attn_norm_dram, uint32_t attn_ablk_dram, bool attn_do_ag, uint32_t C, uint32_t ww_mode = 0u,
    uint32_t oblk1_dram = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t m_loc_cnt = (C >> 6) >> 2;
    constexpr uint32_t kSteps = NC_DIM >> 6; // 48
    const uint32_t total = m_loc_cnt * kSteps;
    const uint32_t ch_shard = m_loc_cnt * 6u * TT_MM_BF16_BLOCK_BYTES;
    const uint32_t streams_dram = c.pf_scratch_dram_addr + kPfScrStreams;
    const uint32_t stage_dram = c.pf_scratch_dram_addr + kPfScrExpOut;

    const uint32_t t_p1 = wall_clock();
    uint32_t d_rs = 0u;
    if (ww_mode == 0u || ww_mode == 3u) {
        const uint32_t t_coll = wall_clock();
        erisc_dram8_reduce_scatter(oblk_dram, stage_dram, ch_shard);
        d_rs = wall_clock() - t_coll;
        nc_prof_add(rank, 15u, d_rs);
        if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
            pf_detail_prof().wrww_cyc_erisc_rs += uint64_t(d_rs);
        }
    }

    float w_f[3], r_f[3], a0[3], a1[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        w_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(2.0f * nc_math::fast_sigmoid(write_logit[s])));
        r_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(1.0f - 0.1f * nc_math::fast_sigmoid(-ret_logit[s])));
        a0[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(sc_read_logit[s])));
        a1[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(attn_read_logit[s])));
    }

    constexpr uint32_t kHKeep0 = NC_PF_X_ACT_ADDR;
    constexpr uint32_t kHKeep1 = NC_PF_X_ACT_ADDR + 0x14000u; // >= 10 * 8 KiB each on 10c/12c (max 8 blks/core!)
    static_assert(((16u * 48u + 99u) / 100u) * 8192u <= 0x14000u, "dual h_keep0 overflow");
    static_assert(kHKeep1 + ((16u * 48u + 99u) / 100u) * 8192u <= NC_PF_SCRATCH_ADDR, "dual h_keep1 overflow");
    static_assert(kPfScrRmABytes >= kPfScrABlkBytes, "kPfScrRmA must hold full kPfScrABlk shard");

    const uint32_t u_l1[2][4] = {
        {NC_PF_SCRATCH_ADDR + 0x00000u, NC_PF_SCRATCH_ADDR + 0x02000u, NC_PF_SCRATCH_ADDR + 0x04000u,
         NC_PF_SCRATCH_ADDR + 0x06000u},
        {NC_PF_SCRATCH_ADDR + 0x08000u, NC_PF_SCRATCH_ADDR + 0x0A000u, NC_PF_SCRATCH_ADDR + 0x0C000u,
         NC_PF_SCRATCH_ADDR + 0x0E000u},
    };
    const uint32_t r_l1[3][3] = {
        {NC_PF_SCRATCH_ADDR + 0x10000u, NC_PF_SCRATCH_ADDR + 0x12000u, NC_PF_SCRATCH_ADDR + 0x14000u},
        {NC_PF_SCRATCH_ADDR + 0x16000u, NC_PF_SCRATCH_ADDR + 0x18000u, NC_PF_SCRATCH_ADDR + 0x1A000u},
        {NC_PF_SCRATCH_ADDR + 0x1C000u, NC_PF_SCRATCH_ADDR + 0x1E000u, NC_PF_SCRATCH_ADDR + 0x20000u},
    };
    const uint32_t u5_l1[2] = {NC_PF_SCRATCH_ADDR + 0x22000u, NC_PF_SCRATCH_ADDR + 0x24000u};
    const uint32_t aux0_l1 = NC_PF_SCRATCH_ADDR + 0x26000u; // 2 x 4,096 B
    const uint32_t aux1_l1 = NC_PF_SCRATCH_ADDR + 0x28000u; // 2 x 4,096 B
    const uint32_t ssq0_send[2] = {NC_PF_SCRATCH_ADDR + 0x2A000u, NC_PF_SCRATCH_ADDR + 0x2A100u};
    const uint32_t ssq1_send[2] = {NC_PF_SCRATCH_ADDR + 0x2A200u, NC_PF_SCRATCH_ADDR + 0x2A300u};
    const uint32_t ssq0_recv = NC_PF_SCRATCH_ADDR + 0x2B000u;    // 48 x 256 B = 12 KiB
    const uint32_t ssq1_recv = NC_PF_SCRATCH_ADDR + 0x2E000u;    // 48 x 256 B = 12 KiB
    // Contiguous 32 KiB mcast block: [nw0 (12K), nw1 (12K), inv_rms0 (4K), inv_rms1 (4K)]!
    const uint32_t nw0_l1 = NC_PF_SCRATCH_ADDR + 0x31000u;       // 12 KiB
    const uint32_t nw1_l1 = NC_PF_SCRATCH_ADDR + 0x34000u;       // 12 KiB
    const uint32_t inv_rms0_all = NC_PF_SCRATCH_ADDR + 0x37000u; // 4 KiB
    const uint32_t inv_rms1_all = NC_PF_SCRATCH_ADDR + 0x38000u; // 4 KiB
    const uint32_t ir0_ptrs_l1 = NC_PF_SCRATCH_ADDR + 0x39000u;  // 256 B
    const uint32_t ir1_ptrs_l1 = NC_PF_SCRATCH_ADDR + 0x39100u;  // 256 B
    const uint32_t nw0_ptrs_l1 = NC_PF_SCRATCH_ADDR + 0x39200u;  // 256 B
    const uint32_t nw1_ptrs_l1 = NC_PF_SCRATCH_ADDR + 0x39300u;  // 256 B
    const uint32_t a_out_base = NC_PF_SCRATCH_ADDR + 0x3A000u;   // 4 x 8 KiB = 32 KiB
    static_assert(NC_PF_SCRATCH_ADDR + 0x42000u <= 0x157000u, "pf_rs_ww_wr_norm_sp_dual scratch overflow");

    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
    uint32_t ssq_tgt[2] = {wr0, wr0};
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t buf_wr1[3] = {wr1, wr1, wr1};
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    const uint32_t n_blks = (rank < total) ? ((total - 1u - rank) / nc + 1u) : 0u;

    auto issue_read_7 = [&](uint32_t blk_idx, uint32_t ub, uint32_t rb) {
        const uint32_t ch = blk_idx & 7u;
        const uint32_t slot_off = (blk_idx >> 3) * TT_MM_BF16_BLOCK_BYTES;
        if (ww_mode == 0u || ww_mode == 3u) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t src = (p == c.chip_rank) ? (oblk_dram + c.chip_rank * ch_shard + slot_off)
                                                        : (stage_dram + p * ch_shard + slot_off);
                noc0_read_chunked(c.dram_noc0[ch], src, u_l1[ub][p], TT_MM_BF16_BLOCK_BYTES, p, vc, rd_t);
            }
            if (ww_mode == 3u) {
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       !noc_id_idle(kNoc0, 1u) || !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
                }
                noc0_read_chunked(c.dram_noc0[ch], oblk1_dram + slot_off, u5_l1[ub], TT_MM_BF16_BLOCK_BYTES, 0u, vc,
                                  rd_t);
            }
        } else {
            noc0_read_chunked(c.dram_noc0[ch], oblk_dram + slot_off, u_l1[ub][0], TT_MM_BF16_BLOCK_BYTES, 0u, vc, rd_t);
            if (ww_mode == 2u) {
                noc0_read_chunked(c.dram_noc0[ch], oblk1_dram + slot_off, u_l1[ub][1], TT_MM_BF16_BLOCK_BYTES, 1u, vc,
                                  rd_t);
            }
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            noc0_read_chunked(c.dram_noc0[ch], streams_dram + s * ch_shard + slot_off, r_l1[rb][s],
                              TT_MM_BF16_BLOCK_BYTES, 4u + s, vc, rd_t);
        }
    };
    auto wait_read_7 = [&](uint32_t tgt) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u) || !noc_id_idle(kNoc0, 4u) ||
               !noc_id_idle(kNoc0, 5u) || !noc_id_idle(kNoc0, 6u)) {
        }
    };
    auto send_ssq_dual = [&](uint32_t blk_idx, uint32_t a0_src, uint32_t a1_src, uint32_t cur) {
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - ssq_tgt[cur]) < 0) {
        }
        const uint32_t ml = blk_idx / kSteps;
        const uint32_t ks = blk_idx - ml * kSteps;
        const auto *f0 = (const uint32_t *)a0_src;
        const auto *f1 = (const uint32_t *)a1_src;
        if (ml == rank) {
            auto *d0 = (uint32_t *)(ssq0_recv + ks * 256u);
            auto *d1 = (uint32_t *)(ssq1_recv + ks * 256u);
            for (uint32_t r = 0u; r < 64u; ++r) {
                d0[r] = f0[r * 16u];
                d1[r] = f1[r * 16u];
            }
        } else {
            auto *s0 = (uint32_t *)ssq0_send[cur];
            auto *s1 = (uint32_t *)ssq1_send[cur];
            for (uint32_t r = 0u; r < 64u; ++r) {
                s0[r] = f0[r * 16u];
                s1[r] = f1[r * 16u];
            }
            FENCE();
            noc0_l1_write_async(self_coord, c.all_coords[ml], ssq0_recv + ks * 256u, ssq0_send[cur], 256u, vc, wr0);
            noc0_l1_write_async(self_coord, c.all_coords[ml], ssq1_recv + ks * 256u, ssq1_send[cur], 256u, vc, wr0);
            ssq_tgt[cur] = wr0;
        }
    };

    if (n_blks == 1u) {
        issue_read_7(rank, 0u, 0u);
        wait_read_7(rd_t);
        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = ww_mode;
        sd.src0_l1 = u5_l1[0];
        sd.out0_l1 = kHKeep0;
        sd.aux_l1 = aux0_l1;
        sd.out1_l1 = kHKeep1;
        sd.aux1_l1 = aux1_l1;
        for (uint32_t p = 0u; p < 4u; ++p) {
            sd.u_l1[p] = u_l1[0][p];
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            sd.r_l1[s] = r_l1[0][s];
            sd.p[s * 2u + 0u] = nc_math::f2u(r_f[s]);
            sd.p[s * 2u + 1u] = nc_math::f2u(w_f[s]);
            sd.a[s] = nc_math::f2u(a0[s]);
            sd.a1[s] = nc_math::f2u(a1[s]);
        }
        pf_run_sp_op(NC_PF_TRISC_SP_WW_WR2);
        const uint32_t ch = rank & 7u;
        const uint32_t slot_off = (rank >> 3) * TT_MM_BF16_BLOCK_BYTES;
        for (uint32_t s = 0u; s < 3u; ++s) {
            gdp_noc1_write_chunked(c.dram_noc1[ch], streams_dram + s * ch_shard + slot_off, r_l1[0][s],
                                   TT_MM_BF16_BLOCK_BYTES, vc, wr1);
        }
        send_ssq_dual(rank, aux0_l1, aux1_l1, 0u);
    } else if (n_blks > 1u) {
        issue_read_7(rank, 0u, 0u);
        wait_read_7(rd_t);

        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = ww_mode;
        sd.count = n_blks;
        sd.src0_l1 = u5_l1[0];
        sd.out0_l1 = kHKeep0;
        sd.aux_l1 = aux0_l1;
        sd.out1_l1 = kHKeep1;
        sd.aux1_l1 = aux1_l1;
        for (uint32_t p = 0u; p < 4u; ++p) {
            sd.u_l1[p] = u_l1[0][p];
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            sd.r_l1[s] = r_l1[0][s];
            sd.p[s * 2u + 0u] = nc_math::f2u(r_f[s]);
            sd.p[s * 2u + 1u] = nc_math::f2u(w_f[s]);
            sd.a[s] = nc_math::f2u(a0[s]);
            sd.a1[s] = nc_math::f2u(a1[s]);
        }
        sd.w_ready = 1u;
        sd.w_free = 0u;
        sd.o_ready = 0u;
        sd.o_free = 2u;
        const PfSpHandle h = pf_launch_sp_op(NC_PF_TRISC_SP_WW_WR2);

        issue_read_7(rank + nc, 1u, 1u);
        uint32_t nxt_rd_t = rd_t;

        for (uint32_t it = 0u; it < n_blks; ++it) {
            const uint32_t blk_idx = rank + it * nc;
            const uint32_t cur = it & 1u;
            const uint32_t rb = it % 3u;
            if (it + 1u < n_blks) {
                wait_read_7(nxt_rd_t);
                sd.w_ready = it + 2u;
                FENCE();
            }
            while (sd.o_ready <= it) {
                FENCE();
            }
            const uint32_t ch = blk_idx & 7u;
            const uint32_t slot_off = (blk_idx >> 3) * TT_MM_BF16_BLOCK_BYTES;
            for (uint32_t s = 0u; s < 3u; ++s) {
                gdp_noc1_write_chunked(c.dram_noc1[ch], streams_dram + s * ch_shard + slot_off, r_l1[rb][s],
                                       TT_MM_BF16_BLOCK_BYTES, vc, wr1);
            }
            buf_wr1[rb] = wr1;
            send_ssq_dual(blk_idx, aux0_l1 + cur * 4096u, aux1_l1 + cur * 4096u, cur);
            sd.o_free = it + 3u;
            FENCE();

            if (it + 2u < n_blks) {
                const uint32_t rb2 = (it + 2u) % 3u;
                while (sd.w_free <= it) {
                    FENCE();
                }
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - buf_wr1[rb2]) < 0) {
                }
                issue_read_7(blk_idx + 2u * nc, cur, rb2);
                nxt_rd_t = rd_t;
            }
        }
        pf_wait_sp_op(h);
    }
    gdp_noc1_drain(wr1);
    noc0_l1_drain(wr0);
    sync_chip();
    const uint32_t d_p1 = wall_clock() - t_p1;
    nc_prof_add(rank, 13u, d_p1);
    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
        pf_detail_prof().wrww_cyc_p1_local += uint64_t(d_p1 - d_rs);
    }

    // Fused Dual Pass 2 + Pass 3: 1 contiguous 32 KiB mcast, 2 sync_chips saved vs 2 separate passes!
    const uint32_t t_p23 = wall_clock();
    const uint64_t ag_before =
        (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) ? pf_detail_prof().wrww_cyc_erisc_ag : 0ull;
    uint32_t rd_nw = PHYS_RD32(kNoc0RdResp);
    if (rank == 0u) {
        noc0_read_chunked(c.dram_noc0[0], sc_norm_dram, nw0_l1, NC_DIM * 4u, 7u, vc, rd_nw);
        noc0_read_chunked(c.dram_noc0[0], attn_norm_dram, nw1_l1, NC_DIM * 4u, 7u, vc, rd_nw);
    }
    if (rank < m_loc_cnt) {
        volatile NcPfSpDesc &sd = pf_sp_desc();
        sd.mode = 2u;
        sd.src0_l1 = ssq0_recv;
        sd.out0_l1 = inv_rms0_all + rank * 256u;
        sd.p[0] = nc_math::f2u(1.0f / float(NC_DIM));
        sd.p[1] = nc_math::f2u(1e-5f);
        sd.p[2] = kSteps;
        pf_run_sp_op(NC_PF_TRISC_SP_WR_BLK);

        sd.mode = 2u;
        sd.src0_l1 = ssq1_recv;
        sd.out0_l1 = inv_rms1_all + rank * 256u;
        sd.p[0] = nc_math::f2u(1.0f / float(NC_DIM));
        sd.p[1] = nc_math::f2u(1e-5f);
        sd.p[2] = kSteps;
        pf_run_sp_op(NC_PF_TRISC_SP_WR_BLK);

        if (rank != 0u) {
            noc0_write_sync(c.lead_coord, inv_rms0_all + rank * 256u, inv_rms0_all + rank * 256u, 256u);
            noc0_write_sync(c.lead_coord, inv_rms1_all + rank * 256u, inv_rms1_all + rank * 256u, 256u);
        }
    }
    if (rank == 0u) {
        gdp_noc0_drain(rd_nw);
    }
    sync_chip();
    if (rank == 0u) {
        // Single 32 KiB contiguous mcast for [nw0, nw1, inv_rms0, inv_rms1]!
        noc0_mcast_all(nw0_l1, nw0_l1, 0x8000u);
    }
    sync_chip();

    // Pass 3a: sc_norm -> sc_ablk_dram (+ optional AG if !sp_lat)
    pf_sp_pass3_write_and_ag(C, sc_ablk_dram, sc_do_ag, false, kHKeep0, nw0_l1, inv_rms0_all, nw0_ptrs_l1, ir0_ptrs_l1,
                             a_out_base);

    // Pass 3b: attn_norm -> attn_ablk_dram (+ optional AG, whose entry sync_chip also drains Pass 3a writes!)
    pf_sp_pass3_write_and_ag(C, attn_ablk_dram, attn_do_ag, true, kHKeep1, nw1_l1, inv_rms1_all, nw1_ptrs_l1,
                             ir1_ptrs_l1, a_out_base);
    const uint32_t d_p23 = wall_clock() - t_p23;
    nc_prof_add(rank, 12u, d_p23);
    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
        const uint64_t d_ag = pf_detail_prof().wrww_cyc_erisc_ag - ag_before;
        pf_detail_prof().wrww_cyc_p23_local += (uint64_t(d_p23) > d_ag) ? (uint64_t(d_p23) - d_ag) : 0ull;
    }
}

[[gnu::noinline]] static void pf_dump_last_stream_snap(uint32_t snap_idx, uint32_t C, uint32_t C_real = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.snap_dram_addr == 0u) {
        return;
    }
    const uint32_t C_eff = (C_real > 0u && C_real < C) ? C_real : C;
    if (pf_is_sp_mode(C)) {
        const uint32_t owner = pf_gather_last_tok_streams_sp(NC_PF_SCRATCH_ADDR, C, C_eff);
        if (c.core_rank == 0u) {
            const uint32_t dst_base = c.snap_dram_addr + snap_idx * (NC_STREAMS * NC_DIM * 4u);
            const auto *src_bf = (const uint16_t *)(NC_PF_SCRATCH_ADDR + owner * 0x5000u);
            auto *r_f = (float *)(NC_PF_SCRATCH_ADDR + 4u * 0x5000u);
            for (uint32_t s = 0u; s < NC_STREAMS; ++s) {
                for (uint32_t i = 0u; i < NC_DIM; ++i) {
                    r_f[i] = nc_math::bf16_to_f32(src_bf[s * NC_DIM + i]);
                }
                FENCE();
                noc1_write_sync(c.dram_noc1[0], dst_base + s * (NC_DIM * 4u), (uint32_t)(uintptr_t)r_f, NC_DIM * 4u, 0u);
            }
        }
        sync_chip();
        return;
    }
    if (c.core_rank == 0u) {
        const uint32_t t = C_eff - 1u;
        const uint32_t ch = t & 7u;
        const uint32_t base = c.pf_scratch_dram_addr + kPfScrStreams + (t >> 3) * (3u * NC_DIM * 2u);
        const uint32_t dst_base = c.snap_dram_addr + snap_idx * (NC_STREAMS * NC_DIM * 4u);
        auto *r_bf = (uint16_t *)NC_PF_SCRATCH_ADDR;
        auto *r_f = (float *)(NC_PF_SCRATCH_ADDR + 0x2000u);
        for (uint32_t s = 0u; s < NC_STREAMS; ++s) {
            noc0_read_sync(c.dram_noc0[ch], base + s * (NC_DIM * 2u), (uint32_t)(uintptr_t)r_bf, NC_DIM * 2u);
            for (uint32_t i = 0u; i < NC_DIM; ++i) {
                r_f[i] = nc_math::bf16_to_f32(r_bf[i]);
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], dst_base + s * (NC_DIM * 4u), (uint32_t)(uintptr_t)r_f, NC_DIM * 4u, 0u);
        }
    }
    sync_chip();
}

// ============================================================================
// 2. GDP Prefill Mixer (32 blocks: 6 local heads/chip, chunk-boundary invariant!)
//    All 5 non-GEMM sub-stages accelerated via shared 3-TRISC Tensix FPU/SFPU!
// ============================================================================
// On entry: x_mixer is in kPfScrRmA AND kPfScrABlk!
// On exit: AllReduced u_mixer [C, 3072] BF16 is in kPfScrRmB (token-striped ch = t&7), or local O_blk if leave_oblk!
} // namespace nc_pf
#include "nc_pf_mixer_trisc.h"
namespace nc_pf {

static uint32_t g_mixer_op_seq = 0u;

static inline volatile NcPfMixerDesc &mixer_op_desc() {
    return *(volatile NcPfMixerDesc *)NC_PF_MIXER_OP_ADDR;
}

static inline void pf_launch_mixer_op(uint32_t trisc_cmd, uint32_t &s0, uint32_t &s1, uint32_t &s2) {
    if (g_trisc_mode != 3u) {
        ensure_trisc_mode(2u);
        g_trisc_mode = 3u;
    }
    volatile NcPfMixerDesc &d = mixer_op_desc();
    d.sem_init_done = 0u;
    d.out_ready = 0u;
    d.op = ++g_mixer_op_seq;
    d.w_ready = 0u;
    d.w_free = 0u;
    FENCE();
    s0 = trisc_issue(0u, trisc_cmd);
    s1 = trisc_issue(1u, trisc_cmd);
    s2 = trisc_issue(2u, trisc_cmd);
}

static inline void pf_wait_mixer_op(uint32_t s0, uint32_t s1, uint32_t s2) {
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
}

// STRICTLY 1-to-1 unicast L1-to-L1 NOC1 read on CMD_BUF 0 ONLY (NIU_CFG_0 bit-16=0 safe, zero DRAM R+W!).
// Used exclusively during WY-GDP Phase 2 when ZERO DRAM accesses are active, then fully drained before exit.
constexpr uint32_t kNoc1RdResp = kNoc1 + 0x208u;

static inline void noc1_read_raw(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                 uint32_t vc) {
    const uint32_t base = kNoc1 + 0u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
}

static inline void noc1_read_chunked(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                     uint32_t id, uint32_t vc, uint32_t &rd_issued) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((uint32_t)(rd_issued - PHYS_RD32(kNoc1RdResp)) >= 6u) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc1_read_raw(src_coord, src_addr + off, dst_l1 + off, ch, id, vc);
        ++rd_issued;
        off += ch;
    }
}

static inline void gdp_noc1_rd_drain(uint32_t rd_issued, uint32_t id = 8u) {
    while ((int32_t)(PHYS_RD32(kNoc1RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc1, id)) {
    }
    FENCE();
}

// Build harvest-agnostic NOC0 VC4 multicast rect list covering grid box [r0..r1] x [c0..c1].
// Caller MUST be at top-left corner (c.col_x[c0], c.row_y[r0]) so every NOC0 (+X,+Y) multicast stays
// 100% inside [col_x[c0]..col_x[c1]] x [row_y[r0]..row_y[r1]] with ZERO torus wraparound and ZERO
// link overlap across all 6 disjoint head boxes H0..H5 on any 10c/12c/14c harvested grid.
// NOC_CMD_BRCST_SRC_INCLUDE=0 hardware-excludes sender (self_x, self_y).
// NOC0 rect encoding: start=(x0,y0) in bits 12..23, end=(x1,y1) in bits 0..11.
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t pf_build_box_mcast_rects(uint32_t r0, uint32_t r1, uint32_t c0,
                                                                                uint32_t c1, uint32_t self_x,
                                                                                uint32_t self_y, uint32_t *rects,
                                                                                uint32_t max_rects) {
    const volatile NcDecCfg &c = cfg_ro();
    uint32_t nr = 0u;
    for (uint32_t ri = r0; ri <= r1 && nr < max_rects;) {
        const uint32_t y0 = c.row_y[ri];
        uint32_t y1 = y0;
        ++ri;
        while (ri <= r1 && c.row_y[ri] == y1 + 1u) {
            y1 = c.row_y[ri];
            ++ri;
        }
        for (uint32_t ci = c0; ci <= c1 && nr < max_rects;) {
            const uint32_t x0 = c.col_x[ci];
            uint32_t x1 = x0;
            ++ci;
            while (ci <= c1 && c.col_x[ci] == x1 + 1u) {
                x1 = c.col_x[ci];
                ++ci;
            }
            if (!(x0 == x1 && y0 == y1 && x0 == self_x && y0 == self_y)) {
                rects[nr++] = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
            }
        }
    }
    return nr;
}

[[gnu::noinline]] static void run_pf_gdp_mixer(const NcLayerDesc &ld, const NcBlockMetaHdr &mh, const NcDecCmd &cmd,
                                               uint32_t C, bool leave_oblk = false, uint32_t C_real = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.pf_scratch_dram_addr;
    const uint32_t C_eff = (C_real > 0u && C_real < C) ? C_real : C;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const uint32_t m_blocks_eff = (C_eff + 63u) >> 6;
    const uint32_t u = cmd.tok_user[0];
    const uint32_t commit = cmd.user_commit_state[u];
    const uint32_t vc = rank & 3u;

    // 8-channel striped GDP Steps 2..5 intermediates inside kPfScrExpOut (15.0 MiB/ch, dead before Step 6 AR!):
    // Zero-DRAM-spill WY-GDP eliminates qknorm_out and wy_dram completely (only db_dram + conv_out + ssm_o = 5 MiB/ch)!
    constexpr uint32_t kGdpDbRowBytes = NC_PF_MAX_CHUNK * 4u;                // 16 KiB/row (3 rows/ch = 48 KiB/ch)
    constexpr uint32_t kGdpConvSlotBytes = NC_PF_MAX_CHUNK * 128u;           // 512 KiB/slot (9 slots/ch = 4.5 MiB/ch)
    constexpr uint32_t kGdpSsmOSlotBytes = NC_PF_MAX_CHUNK * 8u;             // 32 KiB/slot (12 slots/ch = 384 KiB/ch)
    constexpr uint32_t kGdpDbOff = 0x000000u;                                // 64 KiB/ch reserved
    constexpr uint32_t kGdpConvOff = kGdpDbOff + 0x010000u;                  // 4.5 MiB/ch (9 * 512 KiB)
    constexpr uint32_t kGdpQkOff = kGdpConvOff + 9u * kGdpConvSlotBytes;     // 6.1875 MiB/ch (fallback C < 64 only)
    constexpr uint32_t kGdpQkChBytes = ((6u * kPfMaxTChunks + 7u) >> 3) * 0x8400u;
    constexpr uint32_t kGdpSsmOOff = (kGdpQkOff + kGdpQkChBytes + 0xFFFFu) & ~0xFFFFu; // 384 KiB/ch (12 * 32 KiB)
    static_assert(kGdpSsmOOff + 12u * kGdpSsmOSlotBytes <= kPfScrExpOutBytes, "GDP scratch overflows kPfScrExpOut");

    const uint32_t db_dram = scr + kPfScrExpOut + kGdpDbOff;
    const uint32_t conv_out = scr + kPfScrExpOut + kGdpConvOff;
    const uint32_t qknorm_out = scr + kPfScrExpOut + kGdpQkOff;
    const uint32_t ssm_o = scr + kPfScrExpOut + kGdpSsmOOff;

    // Step 1: 64x64 GEMM qkvg (N_local = 4608 = 72*64, K = 3072 = 48*64) -> stays in kPfScrOBlk (ZERO pf_oblk_to_rm!)
    const uint32_t tp0 = wall_clock();
    run_gemm64(scr + kPfScrABlk, ld.pf_qkv_addr, scr + kPfScrOBlk, m_blocks, 72u, 48u,
               nc_ld_wfmt_dense(ld, NC_WFMT_BIT_QKV));
    nc_prof_add(rank, 0u, wall_clock() - tp0);

    // Step 2: 3-TRISC HiFi4 BF16xBF16 FPU MVMUL -> FP32 for w_decay[6, 3072] + w_beta[18, 3072]
    // Balanced 8-token group partition (<= 2 batched jobs of <= 3 groups = max 40 tok/core on 120c, down from 48!)
    // + persistent NOC0 CMD_BUF 0 regs in read_db_job (3x fewer MMIO writes!) + async parallel weight load.
    const uint32_t tp1 = wall_clock();
    const uint32_t t_chunks = (C_eff + 15u) >> 4;
    {
        const uint32_t l_w = NC_PF_SCRATCH_ADDR + 0x00000u; // 192 KiB (2 strips x 96 KiB)
        const uint32_t l_o[2] = {NC_PF_SCRATCH_ADDR + 0x30000u, NC_PF_SCRATCH_ADDR + 0x31000u};
        const uint32_t l_res[2] = {NC_PF_SCRATCH_ADDR + 0x32000u, NC_PF_SCRATCH_ADDR + 0x33000u};
        const uint32_t l_x[2] = {NC_PF_X_ACT_ADDR, NC_PF_X_ACT_ADDR + 0x24000u}; // 2 x 144 KiB (<= 3 grp x 48 KiB)

        if (rank == 0u) {
            uint32_t wrd = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_w_decay, l_w, 98304u, 7u, vc, wrd);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_w_beta, l_w + 98304u, 98304u, 7u, vc, wrd);
            gdp_noc0_drain(wrd);
            noc0_mcast_all(l_w, l_w, 196608u);
        }
        sync_chip();

        const uint32_t total_grp = (C_eff + 7u) >> 3;
        const uint32_t g_beg = (rank * total_grp) / nc;
        const uint32_t g_end = ((rank + 1u) * total_grp) / nc;
        const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;

        auto next_db_step = [](uint32_t rem) -> uint32_t {
            if (rem == 4u) {
                return 2u;
            }
            return (rem < 3u) ? rem : 3u;
        };

        auto read_db_job = [&](uint32_t g_base, uint32_t n_grp, uint32_t buf_idx) __attribute__((noinline)) {
            const uint32_t x_base = l_x[buf_idx];
            const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t g_off = 0u; g_off < n_grp;) {
                const uint32_t g_cur = g_base + g_off;
                const uint32_t mb = g_cur >> 3;
                const uint32_t sub8 = g_cur & 7u;
                const uint32_t mb_rem = 8u - sub8;
                const uint32_t cnt_g = (n_grp - g_off < mb_rem) ? (n_grp - g_off) : mb_rem;
                const uint32_t ab_ch = mb & 7u;
                const uint32_t ab_row_base = (mb >> 3) * 48u;
                while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
                }
                PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
                PHYS_WR32(base + NOC_TARG_ADDR_HI, c.dram_noc0[ab_ch]);
                PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
                PHYS_WR32(base + NOC_RET_ADDR_HI, self_coord);
                PHYS_WR32(base + NOC_PACKET_TAG, 7u << 10);
                PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | ((vc & 3u) << 13));
                PHYS_WR32(base + NOC_AT_LEN_BE, 256u);
                for (uint32_t ks = 0u; ks < 48u; ++ks) {
                    const uint32_t blk_addr = scr + kPfScrABlk + (ab_row_base + ks) * TT_MM_BF16_BLOCK_BYTES;
                    for (uint32_t f = 0u; f < 4u; ++f) {
                        const uint32_t kt = (ks << 2) + f;
                        const uint32_t face_off = ((f << 6) + (sub8 << 3)) * 32u;
                        for (uint32_t dg = 0u; dg < cnt_g; ++dg) {
                            while ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6u) {
                            }
                            while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
                            }
                            PHYS_WR32(base + NOC_TARG_ADDR_LO, blk_addr + face_off + dg * 256u);
                            PHYS_WR32(base + NOC_RET_ADDR_LO, x_base + (g_off + dg) * 49152u + kt * 256u);
                            PHYS_WR32(base + NOC_CMD_CTRL, 1u);
                            ++rd_issued;
                        }
                    }
                }
                g_off += cnt_g;
            }
            while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
            }
            gdp_noc0_drain(rd_issued);
        };

        auto launch_db_job = [&](uint32_t n_grp, uint32_t buf_idx, uint32_t &s0, uint32_t &s1, uint32_t &s2) {
            volatile NcGdpOpDesc &d = gdp_op_desc();
            d.p0 = NC_DIM >> 4;
            d.p1 = n_grp;
            d.p2 = 0u;
            d.p3 = 2u;
            d.addr0 = l_w;
            d.addr1 = l_x[buf_idx];
            d.addr2 = l_o[buf_idx];
            pf_launch_gdp_op(NC_PF_TRISC_GDP_DB, s0, s1, s2);
        };

        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        bool wr_pending = false;
        auto scatter_write_db_job = [&](uint32_t g_base, uint32_t n_grp, uint32_t buf_idx) __attribute__((noinline)) {
            if (wr_pending) {
                gdp_noc1_drain(wr_issued);
                wr_pending = false;
            }
            const uint32_t t0 = g_base << 3;
            const uint32_t cap_t = n_grp << 3;
            const uint32_t nt = (t0 + cap_t <= C_eff) ? cap_t : (C_eff - t0);
            const auto *of = (const float *)l_o[buf_idx];
            auto *rf = (float *)l_res[buf_idx];
            wr_issued = PHYS_RD32(kNoc1WrAck);
            for (uint32_t row = 0u; row < 24u; ++row) {
                const uint32_t strip = row >> 4;
                const uint32_t lr = row & 15u;
                float *dst = rf + row * 24u;
                for (uint32_t k = 0u; k < nt; ++k) {
                    dst[k] = of[(strip * n_grp + (k >> 3)) * 128u + (k & 7u) * 16u + lr];
                }
                for (uint32_t k = nt; k < cap_t; ++k) {
                    dst[k] = 0.0f;
                }
            }
            FENCE();
            const uint32_t wr_b = n_grp * 32u;
            for (uint32_t row = 0u; row < 24u; ++row) {
                gdp_noc1_write_chunked(c.dram_noc1[row & 7u], db_dram + (row >> 3) * kGdpDbRowBytes + t0 * 4u,
                                       l_res[buf_idx] + row * 96u, wr_b, vc, wr_issued);
            }
            wr_pending = true;
        };

        if (g_beg < g_end) {
            uint32_t cur_g = g_beg;
            uint32_t cur_n = next_db_step(g_end - cur_g);
            uint32_t cur_buf = 0u;
            read_db_job(cur_g, cur_n, cur_buf);
            FENCE();
            uint32_t s0, s1, s2;
            launch_db_job(cur_n, cur_buf, s0, s1, s2);
            for (uint32_t next_g = cur_g + cur_n; next_g < g_end;) {
                const uint32_t next_n = next_db_step(g_end - next_g);
                const uint32_t next_buf = cur_buf ^ 1u;
                read_db_job(next_g, next_n, next_buf);
                FENCE();
                pf_wait_gdp_op(s0, s1, s2);
                launch_db_job(next_n, next_buf, s0, s1, s2);
                scatter_write_db_job(cur_g, cur_n, cur_buf);
                cur_g = next_g;
                cur_n = next_n;
                cur_buf = next_buf;
                next_g += next_n;
            }
            pf_wait_gdp_op(s0, s1, s2);
            scatter_write_db_job(cur_g, cur_n, cur_buf);
            if (wr_pending) {
                gdp_noc1_drain(wr_issued);
            }
        }
    }
    sync_chip();
    const uint32_t t_conv0 = wall_clock();
    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
        pf_detail_prof().gdp_cyc_db += uint64_t(t_conv0 - tp1);
    }

    // Step 3: 5-RISC All-Core Linearized SFPU causal conv1d reading qkv directly from kPfScrOBlk (ZERO qkvg_rm!)
    // Linearizes all 66*m_blocks windows evenly across nc cores (35-36 win/core on 120c, 42-43 on 100c; <=2 jobs/core!)
    // + offloads 8-word load-before-store de-face & 3-tap carry to NCRISC (OP 8) 100% overlapped with BRISC + 3-TRISC!
    {
        const uint32_t l_cw = NC_PF_SCRATCH_ADDR + 0x0000u;    // 1,024 B [4 taps][64 ch] FP32
        const uint32_t l_in = NC_PF_SCRATCH_ADDR + 0x1000u;    // 2 x 0x2400 B double-buffered in_ring
        const uint32_t l_out = NC_PF_SCRATCH_ADDR + 0x6000u;   // 2 x 0x2000 B double-buffered out_ring
        const uint32_t l_cst = NC_PF_SCRATCH_ADDR + 0xA000u;   // 512 B [4 taps][64 ch] BF16
        const uint32_t l_prev3 = NC_PF_SCRATCH_ADDR + 0xA400u; // 384 B rolling 3-tap carry
        const uint32_t l_oblk[2] = {NC_PF_SCRATCH_ADDR + 0xB000u, NC_PF_SCRATCH_ADDR + 0xD000u};
        const uint32_t l_cst_save = NC_PF_SCRATCH_ADDR + 0xF000u; // 512 B/entry deferred state_aux writes (0..1 on >=66c)
        uint8_t saved_cbs[66];
        uint32_t n_saved_cst = 0u;

        const uint32_t total_win = 66u * m_blocks_eff;
        const uint32_t g_beg = (rank * total_win) / nc;
        const uint32_t g_end = ((rank + 1u) * total_win) / nc;
        const uint32_t last_global_toks = C_eff - (m_blocks_eff - 1u) * 64u;

        for (uint32_t cur = g_beg; cur < g_end;) {
            const uint32_t cb = cur / m_blocks_eff;
            const uint32_t w_beg = cur - cb * m_blocks_eff;
            const uint32_t cb_rem = m_blocks_eff - w_beg;
            const uint32_t core_rem = g_end - cur;
            const uint32_t n_win = (cb_rem < core_rem) ? cb_rem : core_rem;
            const uint32_t w_end = w_beg + n_win;
            const bool is_last_split = (w_end == m_blocks_eff);
            const uint32_t last_toks = is_last_split ? last_global_toks : 64u;
            cur += n_win;

            uint32_t init_rd = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_conv_w + cb * 1024u, l_cw, 1024u, 7u, vc,
                              init_rd);
            if (w_beg == 0u) {
                noc0_read_chunked(c.dram_noc0[cb & 7u], ld.state_aux_addr + u * ld.state_aux_stride + (cb >> 3) * 512u,
                                  l_cst, 512u, 7u, vc, init_rd);
                gdp_noc0_drain(init_rd);
                pf_copy_u32_x4((uint32_t *)l_prev3, (const uint32_t *)l_cst, 96u);
            } else {
                // Read ONLY 64B-aligned rows 60..63 (4 x 128 B = 512 B instead of 8 KiB!) for exact 3-tap carry!
                const uint32_t prev_idx = (w_beg - 1u) * 72u + cb;
                const uint32_t prev_base = scr + kPfScrOBlk + (prev_idx >> 3) * TT_MM_BF16_BLOCK_BYTES;
                const uint32_t prev_xy = c.dram_noc0[prev_idx & 7u];
                for (uint32_t f = 0u; f < 4u; ++f) {
                    noc0_read_chunked(prev_xy, prev_base + f * 2048u + 1920u, l_oblk[0] + f * 128u, 128u, 7u, vc,
                                      init_rd);
                }
                gdp_noc0_drain(init_rd);
                const auto *b32 = (const uint32_t *)l_oblk[0];
                auto *p32 = (uint32_t *)l_prev3;
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const uint32_t k = 1u + r; // rows 61, 62, 63 inside 4-row slice 60..63
                    const uint32_t *f0 = b32 + (0u * 4u + k) * 8u;
                    const uint32_t *f1 = b32 + (1u * 4u + k) * 8u;
                    const uint32_t *f2 = b32 + (2u * 4u + k) * 8u;
                    const uint32_t *f3 = b32 + (3u * 4u + k) * 8u;
                    uint32_t *dr = p32 + r * 32u;
                    pf_copy_u32_x4(dr + 0u, f0, 8u);
                    pf_copy_u32_x4(dr + 8u, f1, 8u);
                    pf_copy_u32_x4(dr + 16u, f2, 8u);
                    pf_copy_u32_x4(dr + 24u, f3, 8u);
                }
            }
            FENCE();

            // Issue async prefetch of wi=0 while launching 3-TRISC GDP_CONV + NCRISC streaming de-face!
            uint32_t ob_rd = PHYS_RD32(kNoc0RdResp);
            {
                const uint32_t out_idx0 = w_beg * 72u + cb;
                noc0_read_chunked(c.dram_noc0[out_idx0 & 7u],
                                  scr + kPfScrOBlk + (out_idx0 >> 3) * TT_MM_BF16_BLOCK_BYTES, l_oblk[0],
                                  TT_MM_BF16_BLOCK_BYTES, 7u, vc, ob_rd);
            }

            volatile NcGdpOpDesc &d = gdp_op_desc();
            d.p0 = n_win;
            d.p1 = 64u;
            d.p2 = last_toks;
            d.p3 = 0x2400u;
            d.p4 = 0x2000u;
            d.p5 = 0u;
            d.addr0 = l_cw;
            d.addr1 = l_in;
            d.addr2 = l_out;
            uint32_t s0, s1, s2;
            pf_launch_gdp_op(NC_PF_TRISC_GDP_CONV, s0, s1, s2);

            volatile NcPfNcriscMb &ncm = pf_ncrisc_mb();
            ncm.bs = n_win;
            ncm.rg = last_toks;
            ncm.src_l1 = l_oblk[0];
            ncm.dst_l1 = l_in;
            ncm.items_l1 = l_prev3;
            ncm.z_ready = 0u;
            ncm._pad0 = 0u;
            const uint32_t nc_seq = pf_ncrisc_issue(NC_PF_NC_OP_GDP_DEFACE);

            const uint32_t ch_out = cb & 7u;
            const uint32_t slot_out = cb >> 3;
            uint32_t drained = 0u;
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            uint32_t wr_drained = 0u;
            bool wr_pending = false;
            auto finish_wr = [&]() {
                if (wr_pending) {
                    gdp_noc1_drain(wr_issued);
                    d.o_free = wr_drained;
                    FENCE();
                    wr_pending = false;
                }
            };
            auto drain_ready_conv = [&]() {
                while (drained < d.o_ready) {
                    FENCE();
                    finish_wr();
                    const uint32_t d_wt = (drained + 1u < n_win) ? 64u : last_toks;
                    wr_issued = PHYS_RD32(kNoc1WrAck);
                    gdp_noc1_write_chunked(c.dram_noc1[ch_out],
                                           conv_out + slot_out * kGdpConvSlotBytes + (w_beg + drained) * 8192u,
                                           l_out + (drained & 1u) * 0x2000u, d_wt * 128u, vc, wr_issued);
                    ++drained;
                    wr_drained = drained;
                    wr_pending = true;
                }
            };

            for (uint32_t wi = 0u; wi < n_win; ++wi) {
                while (PHYS_RD32(kNoc0RdResp) != ob_rd) {
                    drain_ready_conv();
                    if (wr_pending && int32_t(PHYS_RD32(kNoc1WrAck) - wr_issued) >= 0) {
                        finish_wr();
                    }
                    FENCE();
                }
                FENCE();
                // Overlap DRAM prefetch of wi+1 (l_oblk[(wi+1)&1] already consumed on wi-1!) with de-face(wi)!
                if (wi + 1u < n_win) {
                    const uint32_t next_idx = (w_beg + wi + 1u) * 72u + cb;
                    ob_rd = PHYS_RD32(kNoc0RdResp);
                    noc0_read_chunked(c.dram_noc0[next_idx & 7u],
                                      scr + kPfScrOBlk + (next_idx >> 3) * TT_MM_BF16_BLOCK_BYTES,
                                      l_oblk[(wi + 1u) & 1u], TT_MM_BF16_BLOCK_BYTES, 7u, vc, ob_rd);
                }
                while (wi >= 2u && d.w_free <= (wi - 2u)) {
                    drain_ready_conv();
                    if (wr_pending && int32_t(PHYS_RD32(kNoc1WrAck) - wr_issued) >= 0) {
                        finish_wr();
                    }
                    FENCE();
                }
                // 50/50 BRISC + NCRISC parallel de-face: NCRISC does carry + [0..k_mid), BRISC does [k_mid..wt)!
                ncm.z_ready = wi + 1u;
                FENCE();
                const uint32_t wt = (wi + 1u < n_win) ? 64u : last_toks;
                const uint32_t k_mid = wt >> 1;
                const uint32_t slot_addr = l_in + (wi & 1u) * 0x2400u;
                const auto *__restrict__ b32 = (const uint32_t *)(l_oblk[wi & 1u]);
                auto *__restrict__ dst32 = (uint32_t *)(slot_addr + 3u * 128u);
                for (uint32_t k = k_mid; k < wt; ++k) {
                    uint32_t *__restrict__ dk = dst32 + k * 32u;
                    pf_copy_u32_x4(dk + 0u, b32 + (0u * 64u + k) * 8u, 8u);
                    pf_copy_u32_x4(dk + 8u, b32 + (1u * 64u + k) * 8u, 8u);
                    pf_copy_u32_x4(dk + 16u, b32 + (2u * 64u + k) * 8u, 8u);
                    pf_copy_u32_x4(dk + 24u, b32 + (3u * 64u + k) * 8u, 8u);
                }
                while (ncm._pad0 <= wi) {
                    drain_ready_conv();
                    if (wr_pending && int32_t(PHYS_RD32(kNoc1WrAck) - wr_issued) >= 0) {
                        finish_wr();
                    }
                    FENCE();
                }
                FENCE();
                d.w_ready = wi + 1u;
                FENCE();
                drain_ready_conv();
            }
            while (drained < n_win) {
                drain_ready_conv();
                if (wr_pending && int32_t(PHYS_RD32(kNoc1WrAck) - wr_issued) >= 0) {
                    finish_wr();
                }
                FENCE();
            }
            finish_wr();
            pf_ncrisc_wait(nc_seq);
            pf_wait_gdp_op(s0, s1, s2);

            if (is_last_split) {
                // Defer state_aux DRAM write until after sync_chip() so a core finishing cb's tail
                // cannot overwrite ld.state_aux_addr[cb] before another core reads w_beg==0 of the same cb!
                // Final 3-tap carry sits directly at last in_ring slot + last_toks * 128 B!
                const uint32_t last_carry = l_in + ((n_win - 1u) & 1u) * 0x2400u + last_toks * 128u;
                auto *cst_out = (uint32_t *)(l_cst_save + n_saved_cst * 512u);
                pf_copy_u32_x4(cst_out, (const uint32_t *)last_carry, 96u);
                for (uint32_t w = 96u; w < 128u; ++w) {
                    cst_out[w] = 0u;
                }
                saved_cbs[n_saved_cst++] = uint8_t(cb);
            }
        }
        FENCE();
        sync_chip();
        if (n_saved_cst > 0u) {
            const uint32_t dst_slot = commit ? u : (u + NC_MAX_BATCH);
            uint32_t wr_cst = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < n_saved_cst; ++i) {
                const uint32_t cb = uint32_t(saved_cbs[i]);
                gdp_noc1_write_chunked(c.dram_noc1[cb & 7u],
                                       ld.state_aux_addr + dst_slot * ld.state_aux_stride + (cb >> 3) * 512u,
                                       l_cst_save + i * 512u, 512u, vc, wr_cst);
            }
            gdp_noc1_drain(wr_cst);
        }
    }
    sync_chip();
    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
        pf_detail_prof().gdp_cyc_conv += uint64_t(wall_clock() - t_conv0);
    }

    // Step 4: Choose Zero-DRAM-Spill 96-Core In-L1 Super-Batched WY-GDP (C >= 64 on >= 10x10 silicon/harvested grid)
    //         vs bit-exact fallback nc_gdp_trisc SSM (C < 64 -> preserves 0.00000 chunk invariance on P=58 multi_turn!)
    const bool use_wy = (c.grid_rows >= 10u && c.grid_cols >= 10u && C_eff >= 64u);
    if (!use_wy) {
        // Fallback Step 4a: 120-core Q/K L2-Norm + d/beta
        {
            const uint32_t total_jobs = 6u * t_chunks;
            auto *a_log = (float *)(NC_PF_SCRATCH_ADDR + 0x0000u);
            auto *dt_b = (float *)(NC_PF_SCRATCH_ADDR + 0x0040u);
            const uint32_t l_qk = NC_PF_SCRATCH_ADDR + 0x1000u;
            const uint32_t l_db = NC_PF_SCRATCH_ADDR + 0x5000u;
            const uint32_t l_pkt = NC_PF_SCRATCH_ADDR + 0x6000u;

            uint32_t neg_exp_a_bits[6]{};
            if (rank < total_jobs) {
                uint32_t rd_init = PHYS_RD32(kNoc0RdResp);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_a_log, (uint32_t)(uintptr_t)a_log, 32u,
                                  8u, vc, rd_init);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_dt_bias, (uint32_t)(uintptr_t)dt_b,
                                  32u, 8u, vc, rd_init);
                gdp_noc0_drain(rd_init);
                for (uint32_t h = 0u; h < 6u; ++h) {
                    neg_exp_a_bits[h] = nc_math::f2u(-nc_math::fast_exp(a_log[h]));
                }
                auto *db_z = (uint32_t *)l_db;
                for (uint32_t i = 0u; i < 128u; ++i) {
                    db_z[i] = 0u;
                }
            }

            for (uint32_t job = rank; job < total_jobs; job += nc) {
                const uint32_t h = job / t_chunks;
                const uint32_t tc = job - h * t_chunks;
                const uint32_t t0 = tc << 4;
                const uint32_t nt = (t0 + 16u <= C_eff) ? 16u : (C_eff - t0);
                const uint32_t rd_b = nt * 128u;

                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                const uint32_t q_cb = h * 2u;
                noc0_read_chunked(c.dram_noc0[q_cb & 7u], conv_out + (q_cb >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                  l_qk + 0x0000u, rd_b, 8u, vc, rd_issued);
                noc0_read_chunked(c.dram_noc0[(q_cb + 1u) & 7u],
                                  conv_out + ((q_cb + 1u) >> 3) * kGdpConvSlotBytes + t0 * 128u, l_qk + 0x0800u, rd_b,
                                  8u, vc, rd_issued);
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const uint32_t k_cb = 12u + (h * 3u + hh) * 2u;
                    const uint32_t vbase = l_qk + (1u + hh) * 4096u;
                    noc0_read_chunked(c.dram_noc0[k_cb & 7u], conv_out + (k_cb >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                      vbase, rd_b, 8u, vc, rd_issued);
                    noc0_read_chunked(c.dram_noc0[(k_cb + 1u) & 7u],
                                      conv_out + ((k_cb + 1u) >> 3) * kGdpConvSlotBytes + t0 * 128u, vbase + 0x0800u,
                                      rd_b, 8u, vc, rd_issued);
                }
                noc0_read_chunked(c.dram_noc0[h & 7u], db_dram + (h >> 3) * kGdpDbRowBytes + t0 * 4u, l_db + 0x0000u,
                                  64u, 8u, vc, rd_issued);
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const uint32_t br = 6u + h * 3u + hh;
                    noc0_read_chunked(c.dram_noc0[br & 7u], db_dram + (br >> 3) * kGdpDbRowBytes + t0 * 4u,
                                      l_db + 0x0100u + hh * 64u, 64u, 8u, vc, rd_issued);
                }
                gdp_noc0_drain(rd_issued);

                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = nt;
                d.p1 = neg_exp_a_bits[h];
                d.p2 = nc_math::f2u(dt_b[h]);
                d.addr0 = l_qk;
                d.addr1 = l_db;
                d.addr2 = l_pkt;
                uint32_t s0, s1, s2;
                pf_launch_gdp_op(NC_PF_TRISC_GDP_QKNORM, s0, s1, s2);
                pf_wait_gdp_op(s0, s1, s2);

                const uint32_t pkt_id = h * t_chunks + tc;
                noc1_write_sync(c.dram_noc1[pkt_id & 7u], qknorm_out + (pkt_id >> 3) * 0x8400u, l_pkt, 0x8200u, vc);
            }
        }
        sync_chip();
        nc_prof_add(rank, 1u, wall_clock() - tp1);

        // Fallback Step 4b: 96-core exact FP32 SSM
        const uint32_t tp2 = wall_clock();
        {
            const uint32_t l_st = NC_PF_SCRATCH_ADDR + 0x00000u;
            const uint32_t l_in = NC_PF_SCRATCH_ADDR + 0x01000u;
            const uint32_t l_out = NC_PF_SCRATCH_ADDR + 0x15000u;
            const uint32_t l_oall = NC_PF_SCRATCH_ADDR + 0x17000u;
            const uint32_t n_win = t_chunks;
            const uint32_t last_wt = C_eff - (n_win - 1u) * 16u;

            for (uint32_t sl = rank; sl < 96u; sl += nc) {
                const uint32_t h = sl >> 4;
                const uint32_t g = sl & 15u;
                const uint32_t dv0 = g << 2;
                const uint32_t st_ch = sl & 7u;
                const uint32_t st_slot = sl >> 3;

                noc0_read_sync(c.dram_noc0[st_ch],
                               ld.state_primary_addr + u * ld.state_primary_stride + st_slot * 2048u, l_st, 2048u);

                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = 4u;
                d.p1 = n_win;
                d.p2 = 16u;
                d.p3 = last_wt;
                d.p4 = 0xA000u;
                d.p5 = 0x1000u;
                d.p6 = dv0;
                d.addr0 = l_st;
                d.addr1 = l_in;
                d.addr2 = l_out;
                d.addr3 = 0u;
                uint32_t s0, s1, s2;
                pf_launch_gdp_op(NC_PF_TRISC_GDP_SSM, s0, s1, s2);

                auto *o_all = (uint16_t *)l_oall;
                uint32_t drained = 0u;
                auto drain_ready_ssm = [&]() {
                    while (drained < d.o_ready) {
                        FENCE();
                        const uint32_t wt_d = (drained + 1u < n_win) ? 16u : last_wt;
                        const auto *op = (const uint16_t *)(l_out + (drained & 1u) * 0x1000u);
                        uint16_t *odst = o_all + (drained << 6);
                        for (uint32_t t = 0u; t < wt_d; ++t) {
                            const uint16_t *ot = op + t * 64u;
                            uint16_t *dt = odst + t * 4u;
                            dt[0] = ot[0u];
                            dt[1] = ot[16u];
                            dt[2] = ot[32u];
                            dt[3] = ot[48u];
                        }
                        ++drained;
                        d.o_free = drained;
                        FENCE();
                    }
                };

                for (uint32_t wi = 0u; wi < n_win; ++wi) {
                    while (wi >= 2u && d.w_free <= (wi - 2u)) {
                        drain_ready_ssm();
                        FENCE();
                    }
                    const uint32_t wt = (wi + 1u < n_win) ? 16u : last_wt;
                    const uint32_t t0 = wi << 4;
                    const uint32_t sbase = l_in + (wi & 1u) * 0xA000u;

                    uint32_t w_rd = PHYS_RD32(kNoc0RdResp);
                    const uint32_t pkt_id = h * t_chunks + wi;
                    noc0_read_chunked(c.dram_noc0[pkt_id & 7u], qknorm_out + (pkt_id >> 3) * 0x8400u, sbase, 0x8200u, 8u,
                                      vc, w_rd);
                    for (uint32_t hh = 0u; hh < 3u; ++hh) {
                        const uint32_t v_cb = 48u + h * 3u + hh;
                        noc0_read_chunked(c.dram_noc0[v_cb & 7u], conv_out + (v_cb >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                          sbase + 0x8200u + hh * 2048u, wt * 128u, 8u, vc, w_rd);
                    }
                    gdp_noc0_drain(w_rd);
                    d.w_ready = wi + 1u;
                    FENCE();
                    drain_ready_ssm();
                }
                while (drained < n_win) {
                    drain_ready_ssm();
                    FENCE();
                }
                pf_wait_gdp_op(s0, s1, s2);

                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                const uint32_t o_wr_b = ((C_eff * 8u) + 63u) & ~63u;
                gdp_noc1_write_chunked(c.dram_noc1[st_ch], ssm_o + st_slot * kGdpSsmOSlotBytes, l_oall, o_wr_b, vc,
                                       wr_issued);
                const uint32_t dst_slot = commit ? u : (u + NC_MAX_BATCH);
                gdp_noc1_write_chunked(c.dram_noc1[st_ch],
                                       ld.state_primary_addr + dst_slot * ld.state_primary_stride + st_slot * 2048u,
                                       l_st, 2048u, vc, wr_issued);
                gdp_noc1_drain(wr_issued);
            }
        }
        sync_chip();
        nc_prof_add(rank, 2u, wall_clock() - tp2);
    } else {
        // Fast Path Step 4: Zero-DRAM-Spill 96-Core In-L1 Super-Batched WY-GDP (50u + 51u)!
        // 6 link-disjoint 16-core boxes inside [0..9]x[0..9] (works identically on 10x12 AND harvested 10x10 grids!):
        //   H0: r[0..3]xc[0..3], H1: r[0..3]xc[4..7], H2: r[4..7]xc[0..3],
        //   H3: r[4..7]xc[4..7], H4: r[0..7]xc[8..9], H5: r[8..9]xc[0..7]
        nc_prof_add(rank, 1u, wall_clock() - tp1);
        const uint32_t tp2 = wall_clock();

        const uint32_t mr = c.grid_row;
        const uint32_t mc = c.grid_col;
        uint32_t my_h = 6u, my_sl4 = 0u;
        uint32_t hr0 = 0u, hr1 = 0u, hc0 = 0u, hc1 = 0u, h_cols = 4u;
        if (c.grid_cols >= 12u) {
            // Optimal 12-col harvest-aware 6-head tiling (100% link-disjoint on NOC0, zero wraparound):
            // Compare independent Left-6 + Right-6 (4+2 vs 2+4 per half -> 1-rect on 16/49 p300c masks,
            // <=2 rects on ALL 49/49 p300c masks!) vs 6x 4x4 squares (mc 0..3, 4..7, 8..11 x mr 0..3, 4..7),
            // picking the minimum (max_rects, sum_rects) deterministically across all cores.
            struct WyBox {
                uint8_t r0, r1, c0, c1;
            };
            auto count_rects = [&](const WyBox &b) -> uint32_t {
                uint32_t dummy[8];
                return pf_build_box_mcast_rects(b.r0, b.r1, b.c0, b.c1, c.col_x[b.c0], c.row_y[b.r0], dummy, 8u);
            };
            auto score_half = [&](const WyBox bs[3]) -> uint32_t {
                uint32_t mx = 0u, sm = 0u;
                for (uint32_t i = 0u; i < 3u; ++i) {
                    const uint32_t r = count_rects(bs[i]);
                    if (r > mx) {
                        mx = r;
                    }
                    sm += r;
                }
                return (mx << 8) | sm;
            };
            auto score_six = [&](const WyBox bs[6]) -> uint32_t {
                uint32_t mx = 0u, sm = 0u;
                for (uint32_t i = 0u; i < 6u; ++i) {
                    const uint32_t r = count_rects(bs[i]);
                    if (r > mx) {
                        mx = r;
                    }
                    sm += r;
                }
                return (mx << 8) | sm;
            };
            const WyBox la[3] = {{0u, 3u, 0u, 3u}, {4u, 7u, 0u, 3u}, {0u, 7u, 4u, 5u}};
            const WyBox lb[3] = {{0u, 7u, 0u, 1u}, {0u, 3u, 2u, 5u}, {4u, 7u, 2u, 5u}};
            const WyBox ra[3] = {{0u, 3u, 6u, 9u}, {4u, 7u, 6u, 9u}, {0u, 7u, 10u, 11u}};
            const WyBox rb[3] = {{0u, 7u, 6u, 7u}, {0u, 3u, 8u, 11u}, {4u, 7u, 8u, 11u}};
            const WyBox *lbest = (score_half(la) <= score_half(lb)) ? la : lb;
            const WyBox *rbest = (score_half(ra) <= score_half(rb)) ? ra : rb;
            const WyBox c_lr[6] = {lbest[0], lbest[1], lbest[2], rbest[0], rbest[1], rbest[2]};
            const WyBox c_sq[6] = {{0u, 3u, 0u, 3u}, {0u, 3u, 4u, 7u}, {4u, 7u, 0u, 3u},
                                   {4u, 7u, 4u, 7u}, {0u, 3u, 8u, 11u}, {4u, 7u, 8u, 11u}};
            const WyBox *best = (score_six(c_lr) <= score_six(c_sq)) ? c_lr : c_sq;
            for (uint32_t h = 0u; h < 6u; ++h) {
                if (mr >= best[h].r0 && mr <= best[h].r1 && mc >= best[h].c0 && mc <= best[h].c1) {
                    my_h = h;
                    hr0 = best[h].r0;
                    hr1 = best[h].r1;
                    hc0 = best[h].c0;
                    hc1 = best[h].c1;
                    h_cols = hc1 - hc0 + 1u;
                    break;
                }
            }
        } else {
            // Harvested 10-col fallback (TT_LAB_MAX_COLS=10): 4x 4x4 + H4(8x2) + H5(2x8)
            if (mr < 4u && mc < 4u) {
                my_h = 0u;
                hr0 = 0u;
                hr1 = 3u;
                hc0 = 0u;
                hc1 = 3u;
                h_cols = 4u;
            } else if (mr < 4u && mc >= 4u && mc < 8u) {
                my_h = 1u;
                hr0 = 0u;
                hr1 = 3u;
                hc0 = 4u;
                hc1 = 7u;
                h_cols = 4u;
            } else if (mr >= 4u && mr < 8u && mc < 4u) {
                my_h = 2u;
                hr0 = 4u;
                hr1 = 7u;
                hc0 = 0u;
                hc1 = 3u;
                h_cols = 4u;
            } else if (mr >= 4u && mr < 8u && mc >= 4u && mc < 8u) {
                my_h = 3u;
                hr0 = 4u;
                hr1 = 7u;
                hc0 = 4u;
                hc1 = 7u;
                h_cols = 4u;
            } else if (mr < 8u && mc >= 8u && mc < 10u) {
                my_h = 4u;
                hr0 = 0u;
                hr1 = 7u;
                hc0 = 8u;
                hc1 = 9u;
                h_cols = 2u;
            } else if (mr >= 8u && mr < 10u && mc < 8u) {
                my_h = 5u;
                hr0 = 8u;
                hr1 = 9u;
                hc0 = 0u;
                hc1 = 7u;
                h_cols = 8u;
            }
        }
        if (my_h < 6u) {
            my_sl4 = (mr - hr0) * h_cols + (mc - hc0);
        }

        constexpr uint32_t kWyRingStride = 0x0F000u; // 61,440 B = 60,672 B shared + 768 B own U^T[my_sl4]!
        constexpr uint32_t l_bundle_buf[2] = {0x050000u, 0x110000u}; // 2 x 72,960 B double-buffered Phase 1 output!
        constexpr uint32_t l_qk_buf[2] = {0x090000u, 0x062000u};     // 2 x 16 KiB double-buffered Q/K inputs
        constexpr uint32_t l_vtiles_buf[2] = {0x096000u, 0x066000u}; // 2 x 6 KiB double-buffered V-tiles
        constexpr uint32_t l_in_buf[2] = {0x099000u, 0x068000u};     // 2 x 5,120 B double-buffered scalar WY inputs
        constexpr uint32_t l_ring = 0x0D0000u;                       // 4 x 60 KiB = 240 KiB (0x0D0000..0x10C000)
        constexpr uint32_t l_kraw = 0x080000u;                       // 12 KiB (6 x 2048 B contiguous K burst read)
        constexpr uint32_t l_ws = 0x0B0000u;                         // 106,240 B (0x0B0000..0x0C9F00, Phase 1 scratch)
        constexpr uint32_t l_vraw = 0x094000u;                       // 6 KiB (3 x 2048 B)
        constexpr uint32_t l_db = 0x098000u;                         // 512 B
        static_assert(l_bundle_buf[0] + nc_pf_mixer::kW2WyBundleBytes <= l_qk_buf[1], "l_bundle[0] overlaps l_qk[1]");
        static_assert(l_in_buf[1] + nc_pf_mixer::kW2InTotalBytes <= l_kraw, "l_in[1] overlaps l_kraw");
        static_assert(l_ring + 4u * kWyRingStride <= l_bundle_buf[1], "l_ring overlaps l_bundle[1]");
        static_assert(l_bundle_buf[1] + nc_pf_mixer::kW2WyBundleBytes <= 0x157000u, "l_bundle[1] overflows L1");
        constexpr uint32_t l_st = 0x0A0000u;            // 4,096 B tiled FP32 S_s[8 cb][8][16]
        constexpr uint32_t l_st_rm = 0x0A1000u;         // 2,048 B row-major FP32 S_s[4][128]
        constexpr uint32_t l_st_bf16 = 0x0A1800u;       // 2,048 B BF16 shadow S_s
        constexpr uint32_t l_delta = 0x0A2000u;         // 1,024 B Delta^T (768 B)
        constexpr uint32_t l_oall = 0x0A3000u;          // 32,768 B (256 chunks x 128 B = ALL O_s^T in L1!)
        constexpr uint32_t l_p2_rdy = 0x0AC000u;        // 16 B (mcast dst on peers: ready chunk count)
        constexpr uint32_t l_p2_ack = 0x0AC100u;        // 16 x 16 B = 256 B (leader polls peer acks)
        constexpr uint32_t l_p2_rdy_src = 0x0AC200u;    // 16 x 16 B = 256 B (per-wi ready tx words on leader)
        constexpr uint32_t l_p2_ack_tx = 0x0AC400u;     // 16 x 16 B = 256 B (per-acked unicast ack tx words)
        constexpr uint32_t l_box_arr = 0x0AC600u;       // 16 x 16 B = 256 B (16-core box barrier arrivals)
        constexpr uint32_t l_box_rel = 0x0AC700u;       // 16 B (16-core box barrier release mcast dst)
        constexpr uint32_t l_box_tx = 0x0AC720u;        // 2 x 16 B (alternating box barrier tx words)
        constexpr uint32_t l_meta_h = 0x0AD000u;        // 128 B (64B-aligned: a_log[6] @ +0, dt_b[6] @ +64)

        float my_neg_exp_a = 0.0f;
        float my_dt_b = 0.0f;
        uint32_t head_coords[16]{};
        uint32_t box_rects[8]{};
        uint32_t n_box_rects = 0u;
        uint32_t my_rect = 0u;
        uint32_t my_leader_sl4 = 0u;
        uint32_t my_followers_mask = 0u;

        if (my_h < 6u) {
            // 1. Zero handshake flags, pre-build Schur masks, load a_log/dt_b & initial S_s[4,128] ONCE!
            *(volatile uint32_t *)l_p2_rdy = 0u;
            *(volatile uint32_t *)l_box_rel = 0u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                *(volatile uint32_t *)(l_p2_ack + i * 16u) = 0u;
                *(volatile uint32_t *)(l_box_arr + i * 16u) = 0u;
            }
            for (uint32_t s = 0u; s < 16u; ++s) {
                const uint32_t sr = hr0 + (s / h_cols);
                const uint32_t sc = hc0 + (s % h_cols);
                head_coords[s] = c.col_x[sc] | (c.row_y[sr] << 6);
            }
            // Partition [hr0..hr1] x [hc0..hc1] into contiguous physical NOC0 rectangles R_0..R_{n-1}.
            // Every rect R_k has its own top-left leader (lowest sl4 in R_k) that multicasts 1x (60,672 B)
            // strictly inside R_k on link-disjoint NOC0 paths (eliminates 2x/3x/4x straggler boxes on ALL
            // 12-col and harvested 10-col harvest masks!).
            const uint32_t my_px = c.col_x[mc];
            const uint32_t my_py = c.row_y[mr];
            for (uint32_t ri = hr0; ri <= hr1;) {
                const uint32_t y0 = c.row_y[ri];
                uint32_t y1 = y0;
                ++ri;
                while (ri <= hr1 && c.row_y[ri] == y1 + 1u) {
                    y1 = c.row_y[ri];
                    ++ri;
                }
                for (uint32_t ci = hc0; ci <= hc1;) {
                    const uint32_t x0 = c.col_x[ci];
                    uint32_t x1 = x0;
                    ++ci;
                    while (ci <= hc1 && c.col_x[ci] == x1 + 1u) {
                        x1 = c.col_x[ci];
                        ++ci;
                    }
                    const uint32_t rect = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
                    if (my_sl4 == 0u && !(x0 == x1 && y0 == y1 && x0 == my_px && y0 == my_py) && n_box_rects < 8u) {
                        box_rects[n_box_rects++] = rect;
                    }
                    if (my_px >= x0 && my_px <= x1 && my_py >= y0 && my_py <= y1) {
                        my_rect = rect;
                        uint32_t rmask = 0u;
                        for (uint32_t s = 0u; s < 16u; ++s) {
                            const uint32_t sx = head_coords[s] & 0x3Fu;
                            const uint32_t sy = (head_coords[s] >> 6) & 0x3Fu;
                            if (sx >= x0 && sx <= x1 && sy >= y0 && sy <= y1) {
                                rmask |= (1u << s);
                            }
                        }
                        my_leader_sl4 = uint32_t(__builtin_ctz(rmask));
                        my_followers_mask = rmask & ~(1u << my_leader_sl4);
                    }
                }
            }

            const uint32_t sl = my_h * 16u + my_sl4;
            uint32_t rd_init = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_a_log, l_meta_h, 32u, 8u, vc, rd_init);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_dt_bias, l_meta_h + 64u, 32u, 8u, vc,
                              rd_init);
            noc0_read_chunked(c.dram_noc0[sl & 7u],
                              ld.state_primary_addr + u * ld.state_primary_stride + (sl >> 3) * 2048u, l_st_rm, 2048u,
                              8u, vc, rd_init);
            gdp_noc0_drain(rd_init);

            my_neg_exp_a = -nc_math::fast_exp(((const float *)l_meta_h)[my_h]);
            my_dt_b = ((const float *)(l_meta_h + 64u))[my_h];

            // Pre-initialize 5 constant BF16 Schur masks (2,560 B) ONCE!
            nc_pf_mixer::fill_wy_schur_masks((uint16_t *)(l_ws + nc_pf_mixer::kW2WsI16Off));

            // Tile initial row-major S_s[4][128] -> l_st[8 cb][8 rows (4 valid + 4 zero)][16] FP32!
            const auto *s_rm = (const uint32_t *)l_st_rm;
            auto *s_ti = (uint32_t *)l_st;
            for (uint32_t cb = 0u; cb < 8u; ++cb) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    pf_copy_u32_x4(s_ti + (cb * 8u + r) * 16u, s_rm + r * 128u + cb * 16u, 16u);
                }
                for (uint32_t r = 4u; r < 8u; ++r) {
                    uint32_t *zd = s_ti + (cb * 8u + r) * 16u;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        zd[i] = 0u;
                    }
                }
            }
            FENCE();
        }
        sync_chip();

        // Super-batch loop runs INDEPENDENTLY per head box (ZERO chip-wide sync_chip inside loop!):
        //   - All 6 heads H0..H5 multicast strictly on NOC0 from top-left corner my_sl4==0 (ZERO torus
        //     wraparound, 100% pairwise link-disjoint across H0..H5, ZERO NOC1 L1 mcast / bit-16 hazard!)
        //   - 16-core per-head NOC0 box_sync() replaces all 576 chip-wide sync_chip() barriers!
        if (my_h < 6u) {
            constexpr uint32_t mbase = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
            const bool is_rect_leader = (my_sl4 == my_leader_sl4);
            const bool has_followers = (my_followers_mask != 0u);
            uint32_t mcast_posted = 0u;
            uint32_t slot_posted[4]{};
            if (my_sl4 == 0u || (is_rect_leader && has_followers)) {
                noc_mcast_setup(kNoc0, c.is_silicon ? 0u : 0x100u);
                mcast_posted = PHYS_RD32(kNoc0PostedSent);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    slot_posted[i] = mcast_posted;
                }
            }
            uint32_t box_ep = 0u;

            auto box_sync = [&]() {
                ++box_ep;
                const uint32_t tx = l_box_tx + (box_ep & 1u) * 16u;
                *(volatile uint32_t *)tx = box_ep;
                FENCE();
                if (my_sl4 == 0u) {
                    for (uint32_t f = 1u; f < 16u; ++f) {
                        volatile uint32_t *ap = (volatile uint32_t *)(l_box_arr + f * 16u);
                        while (*ap < box_ep) {
                            FENCE();
                        }
                    }
                    for (uint32_t ri = 0u; ri < n_box_rects; ++ri) {
                        while (PHYS_RD32(mbase + NOC_CMD_CTRL) != 0u) {
                        }
                        PHYS_WR32(mbase + NOC_TARG_ADDR_LO, tx);
                        PHYS_WR32(mbase + NOC_RET_ADDR_LO, l_box_rel);
                        PHYS_WR32(mbase + NOC_RET_ADDR_HI, box_rects[ri]);
                        PHYS_WR32(mbase + NOC_AT_LEN_BE, 16u);
                        PHYS_WR32(mbase + NOC_CMD_CTRL, 1u);
                        ++mcast_posted;
                    }
                    while (PHYS_RD32(kNoc0PostedSent) != mcast_posted) {
                    }
                } else {
                    noc0_write_sync(head_coords[0], l_box_arr + my_sl4 * 16u, tx, 16u);
                    volatile uint32_t *rp = (volatile uint32_t *)l_box_rel;
                    while (*rp < box_ep) {
                        FENCE();
                    }
                }
                FENCE();
            };

            auto prep_p1_chunk = [&](uint32_t tc, uint32_t bslot) __attribute__((noinline)) {
                const uint32_t t0 = tc << 4;
                const uint32_t nt = (t0 + 16u <= C_eff) ? 16u : (C_eff - t0);
                const uint32_t rd_b = nt * 128u;
                const uint32_t l_qk = l_qk_buf[bslot];
                const uint32_t l_vtiles = l_vtiles_buf[bslot];
                const uint32_t l_in = l_in_buf[bslot];

                // Issue 4x 64B db_dram (id=5) + first 3 Batch-1 bursts (Q0, Q1, K0_0, id=6) = 7 < 8 in-flight!
                uint32_t rd_c = PHYS_RD32(kNoc0RdResp);
                noc0_read_chunked(c.dram_noc0[my_h & 7u], db_dram + (my_h >> 3) * kGdpDbRowBytes + t0 * 4u,
                                  l_db + 0x0000u, 64u, 5u, vc, rd_c);
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const uint32_t br = 6u + my_h * 3u + hh;
                    noc0_read_chunked(c.dram_noc0[br & 7u], db_dram + (br >> 3) * kGdpDbRowBytes + t0 * 4u,
                                      l_db + 0x0040u + hh * 64u, 64u, 5u, vc, rd_c);
                }
                const uint32_t rd_db_tgt = rd_c;

                const uint32_t q_cb = my_h * 2u;
                const uint32_t k0_cb = 12u + my_h * 6u;
                noc0_read_chunked(c.dram_noc0[q_cb & 7u], conv_out + (q_cb >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                  l_qk + 0x0000u, rd_b, 6u, vc, rd_c);
                noc0_read_chunked(c.dram_noc0[(q_cb + 1u) & 7u],
                                  conv_out + ((q_cb + 1u) >> 3) * kGdpConvSlotBytes + t0 * 128u, l_qk + 0x0800u, rd_b,
                                  6u, vc, rd_c);
                noc0_read_chunked(c.dram_noc0[k0_cb & 7u], conv_out + (k0_cb >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                  l_kraw + 0u * 2048u, rd_b, 6u, vc, rd_c);

                // Drain ONLY id=5 (db_dram), then issue K0_1 + K1_0 + K1_1 (<= 6 < 8 in-flight!)
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_db_tgt) < 0 || !noc_id_idle(kNoc0, 5u)) {
                }
                noc0_read_chunked(c.dram_noc0[(k0_cb + 1u) & 7u],
                                  conv_out + ((k0_cb + 1u) >> 3) * kGdpConvSlotBytes + t0 * 128u, l_kraw + 1u * 2048u,
                                  rd_b, 6u, vc, rd_c);
                const uint32_t k1_cb = k0_cb + 2u;
                noc0_read_chunked(c.dram_noc0[k1_cb & 7u], conv_out + (k1_cb >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                  l_kraw + 2u * 2048u, rd_b, 6u, vc, rd_c);
                noc0_read_chunked(c.dram_noc0[(k1_cb + 1u) & 7u],
                                  conv_out + ((k1_cb + 1u) >> 3) * kGdpConvSlotBytes + t0 * 128u, l_kraw + 3u * 2048u,
                                  rd_b, 6u, vc, rd_c);
                const uint32_t rd_b1_tgt = rd_c;

                // Build compact WY input block l_in (overlapped with Batch 1 DRAM bursts!)
                const auto *dec_in = (const float *)(l_db + 0x0000u);
                const auto *b0_in = (const float *)(l_db + 0x0040u);
                const auto *b1_in = (const float *)(l_db + 0x0080u);
                const auto *b2_in = (const float *)(l_db + 0x00C0u);
                float g_tok[16], beta48[48];
                float g_acc = 0.0f;
                for (uint32_t t = 0u; t < 16u; ++t) {
                    if (t < nt) {
                        g_acc += my_neg_exp_a * nc_math::fast_softplus(dec_in[t] + my_dt_b);
                        beta48[t * 3u + 0u] = nc_math::fast_sigmoid(b0_in[t]);
                        beta48[t * 3u + 1u] = nc_math::fast_sigmoid(b1_in[t]);
                        beta48[t * 3u + 2u] = nc_math::fast_sigmoid(b2_in[t]);
                    } else {
                        beta48[t * 3u + 0u] = 0.0f;
                        beta48[t * 3u + 1u] = 0.0f;
                        beta48[t * 3u + 2u] = 0.0f;
                    }
                    g_tok[t] = g_acc;
                }
                const float g_end = g_tok[15];
                auto *dg = (float *)(l_in + nc_pf_mixer::kW2InDGOff);
                for (uint32_t ti = 0u; ti < 16u; ++ti) {
                    float *row = dg + ti * 16u;
                    const float gi = g_tok[ti];
                    for (uint32_t tj = 0u; tj <= ti; ++tj) {
                        row[tj] = gi - g_tok[tj]; // <= 0.0f exact!
                    }
                    for (uint32_t tj = ti + 1u; tj < 16u; ++tj) {
                        row[tj] = 0.0f;
                    }
                }
                auto *gaux = (float *)(l_in + nc_pf_mixer::kW2InGAuxOff);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    gaux[0u * 16u + t] = g_tok[t];
                    gaux[1u * 16u + t] = g_end - g_tok[t];
                    gaux[2u * 16u + t] = g_end;
                    gaux[3u * 16u + t] = 0.0f;
                }

                // Drain Batch 1 (id=6, already landed behind fast_softplus/sigmoid -> ~0 cyc wait, strictly <8 in-flight!),
                // then issue Batch 2 (K2 + V0..V2 = 5 txns, id=7) + launch NCRISC K1 scatter (vc=1) concurrently with
                // BRISC btile/brow + K0 scatter!
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_b1_tgt) < 0 || !noc_id_idle(kNoc0, 6u)) {
                }
                {
                    const uint32_t k2_cb = k0_cb + 4u;
                    noc0_read_chunked(c.dram_noc0[k2_cb & 7u], conv_out + (k2_cb >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                      l_kraw + 4u * 2048u, rd_b, 7u, vc, rd_c);
                    noc0_read_chunked(c.dram_noc0[(k2_cb + 1u) & 7u],
                                      conv_out + ((k2_cb + 1u) >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                      l_kraw + 5u * 2048u, rd_b, 7u, vc, rd_c);
                }
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const uint32_t v_cb = 48u + my_h * 3u + hh;
                    noc0_read_chunked(c.dram_noc0[v_cb & 7u], conv_out + (v_cb >> 3) * kGdpConvSlotBytes + t0 * 128u,
                                      l_vraw + hh * 2048u, rd_b, 7u, vc, rd_c);
                }
                volatile NcPfNcriscMb &nm = pf_ncrisc_mb();
                nm.bs = nt;
                nm.vc = 1u;
                nm.src_l1 = l_kraw + 2u * 2048u;
                nm.dst_l1 = l_qk;
                const uint32_t k1_seq = pf_ncrisc_issue(NC_PF_NC_OP_GDP_WY_VTILE);

                // Fill btile & brow + scatter K0 (hh=0) overlapped with Batch 2 DRAM + NCRISC K1 scatter!
                auto *btile = (uint32_t *)(l_in + nc_pf_mixer::kW2InBetaTileOff);
                auto *brow = (uint32_t *)(l_in + nc_pf_mixer::kW2InBetaRowOff);
                const auto *b48u = (const uint32_t *)beta48;
                for (uint32_t rb = 0u; rb < 3u; ++rb) {
                    const uint32_t *bsrc = b48u + rb * 16u;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        pf_copy_u32_x4(btile + (rb * 4u + r) * 16u, bsrc, 16u);
                    }
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        const uint32_t brv = bsrc[r];
                        uint32_t *dst = brow + (rb * 16u + r) * 16u;
                        for (uint32_t col = 0u; col < 16u; col += 4u) {
                            dst[col + 0u] = brv;
                            dst[col + 1u] = brv;
                            dst[col + 2u] = brv;
                            dst[col + 3u] = brv;
                        }
                    }
                }
                for (uint32_t t = 0u; t < nt; ++t) {
                    const uint32_t s = t * 3u;
                    const uint32_t dst_lo = l_qk + (1u + (s >> 4)) * 4096u + (s & 15u) * 128u;
                    pf_copy_u32_x4((uint32_t *)dst_lo, (const uint32_t *)(l_kraw + 0u * 2048u + t * 128u), 32u);
                    pf_copy_u32_x4((uint32_t *)(dst_lo + 0x0800u), (const uint32_t *)(l_kraw + 1u * 2048u + t * 128u),
                                   32u);
                }

                // Wait NCRISC K1 + drain Batch 2, then offload V-tiling (vc=0) to NCRISC while BRISC scatters K2!
                pf_ncrisc_wait(k1_seq);
                gdp_noc0_drain(rd_c);
                nm.bs = nt;
                nm.vc = 0u;
                nm.src_l1 = l_vraw;
                nm.dst_l1 = l_vtiles;
                const uint32_t v_seq = pf_ncrisc_issue(NC_PF_NC_OP_GDP_WY_VTILE);

                for (uint32_t t = 0u; t < nt; ++t) {
                    const uint32_t s = t * 3u + 2u;
                    const uint32_t dst_lo = l_qk + (1u + (s >> 4)) * 4096u + (s & 15u) * 128u;
                    pf_copy_u32_x4((uint32_t *)dst_lo, (const uint32_t *)(l_kraw + 4u * 2048u + t * 128u), 32u);
                    pf_copy_u32_x4((uint32_t *)(dst_lo + 0x0800u), (const uint32_t *)(l_kraw + 5u * 2048u + t * 128u),
                                   32u);
                }
                pf_ncrisc_wait(v_seq);
                FENCE();
            };

            if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                pf_detail_prof().gdp_ssm_cyc_init += uint64_t(wall_clock() - tp2);
            }
            // Prime super-batch 0 inputs into buffer 0 before loop; all subsequent super-batches prep
            // into buffer nxt_b CONCURRENTLY with 3-TRISC WY_P1(cur_b) (100% hidden behind p1_trisc)!
            if (my_sl4 < t_chunks) {
                const uint32_t t_wy_p0 = wall_clock();
                prep_p1_chunk(my_sl4, 0u);
                if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                    pf_detail_prof().gdp_ssm_cyc_p1_prep += uint64_t(wall_clock() - t_wy_p0);
                }
            }
            for (uint32_t sb_beg = 0u; sb_beg < t_chunks; sb_beg += 16u) {
                const uint32_t n_sb = (t_chunks - sb_beg < 16u) ? (t_chunks - sb_beg) : 16u;
                const uint32_t cur_b = (sb_beg >> 4) & 1u;
                const uint32_t nxt_b = cur_b ^ 1u;
                const uint32_t l_bundle = l_bundle_buf[cur_b];
                const uint32_t t_wy_p1t = wall_clock();

                // Phase 1 (50u): 3-TRISC computes chunk tc = sb_beg + my_sl4 from buf[cur_b] -> l_bundle_buf[cur_b]
                // WHILE BRISC + NCRISC + NOC0 prepare chunk (sb_beg + 16 + my_sl4) into buf[nxt_b]!
                if (my_sl4 < n_sb) {
                    const uint32_t tc = sb_beg + my_sl4;
                    const uint32_t t0 = tc << 4;
                    const uint32_t nt = (t0 + 16u <= C_eff) ? 16u : (C_eff - t0);
                    volatile NcPfMixerDesc &d = mixer_op_desc();
                    d.p0 = nt;
                    d.addr0 = l_qk_buf[cur_b];
                    d.addr1 = l_vtiles_buf[cur_b];
                    d.addr2 = l_in_buf[cur_b];
                    d.addr3 = l_bundle;
                    d.addr4 = l_ws;
                    uint32_t s0, s1, s2;
                    pf_launch_mixer_op(NC_PF_TRISC_GDP_WY_P1, s0, s1, s2);
                    if (sb_beg + 16u + my_sl4 < t_chunks) {
                        prep_p1_chunk(sb_beg + 16u + my_sl4, nxt_b);
                    }
                    pf_wait_mixer_op(s0, s1, s2);
                    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                        pf_detail_prof().gdp_ssm_cyc_p1_trisc += uint64_t(wall_clock() - t_wy_p1t);
                    }
                }
                const uint32_t t_wy_bs0 = wall_clock();
                box_sync();
                if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                    pf_detail_prof().gdp_ssm_cyc_box_sync += uint64_t(wall_clock() - t_wy_bs0);
                }

                // Phase 2 (51u): Full-Duplex NOC1 Unicast Pull (CMD_BUF 0 ONLY) + NOC0 Corner Mcast (60,672 B)!
                //   - ZERO DRAM accesses run during Phase 2; NOC1 runs strictly 1-to-1 unicast reads on CMD_BUF 0.
                //   - my_sl4==0 pulls chunk wi+1 (61,440 B = shared + U^T[0]) on NOC1 CONCURRENTLY with multicasting
                //     chunk wi's 60,672 B shared prefix (W+Q_sc+K_end+M+Meta) on NOC0 over non-wrapping box_rects[]!
                //   - Followers f=1..15 prefetch ONLY their own 768 B U^T[f] directly from head_coords[wi] on NOC1
                //     into disjoint [slot + 0x0ED00 .. 0x0F000) overlapped with NOC0 mcast; on wi==my_sl4 all cores
                //     read their own local l_bundle directly (zero NOC1 read!).
                volatile NcPfMixerDesc &d = mixer_op_desc();
                d.mode = 1u; // Compact per-sl4 ring: U^T[my_sl4] at sbase + kW2WyUTOff (offset 0!)
                d.p0 = n_sb;
                d.p1 = my_sl4;
                d.p2 = kWyRingStride;
                d.p3 = 3u; // 4-slot ring mask
                d.addr0 = l_st;
                d.addr1 = l_ring;
                d.addr2 = l_oall + sb_beg * 128u;
                d.addr3 = l_st_bf16;
                d.addr4 = l_delta;
                d.addr5 = l_bundle;
                const uint32_t t_wy_p2 = wall_clock();
                uint32_t s0, s1, s2;
                pf_launch_mixer_op(NC_PF_TRISC_GDP_WY_P2, s0, s1, s2);

                if (is_rect_leader) {
                    constexpr uint32_t kLeaderPullBytes = nc_pf_mixer::kW2WySharedBytes + 768u; // 61,440 B
                    const uint32_t my_ut_off = nc_pf_mixer::kW2WyUTOff + my_sl4 * 768u;
                    auto pull_leader = [&](uint32_t w, uint32_t &rd1_ref) {
                        if (w == my_sl4) {
                            return;
                        }
                        const uint32_t dst_slot = l_ring + (w & 3u) * kWyRingStride;
                        if (my_sl4 == 0u) {
                            noc1_read_chunked(head_coords[w], l_bundle, dst_slot, kLeaderPullBytes, 8u, 0u, rd1_ref);
                        } else {
                            noc1_read_chunked(head_coords[w], l_bundle, dst_slot, nc_pf_mixer::kW2WySharedBytes, 8u, 0u,
                                              rd1_ref);
                            noc1_read_chunked(head_coords[w], l_bundle + my_ut_off,
                                              dst_slot + nc_pf_mixer::kW2WyUTOff, 768u, 8u, 0u, rd1_ref);
                        }
                    };
                    uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                    pull_leader(0u, rd1);
                    for (uint32_t wi = 0u; wi < n_sb; ++wi) {
                        if (wi != my_sl4) {
                            gdp_noc1_rd_drain(rd1);
                        }
                        d.w_ready = wi + 1u;
                        FENCE();
                        if (wi + 1u < n_sb && (wi + 1u) != my_sl4) {
                            if (wi + 1u >= 4u) {
                                const uint32_t need_local_nxt = wi - 2u;
                                while (d.w_free < need_local_nxt) {
                                    FENCE();
                                }
                                if (has_followers) {
                                    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - slot_posted[(wi + 1u) & 3u]) < 0) {
                                    }
                                }
                            }
                            pull_leader(wi + 1u, rd1);
                        }
                        if (has_followers) {
                            if (wi >= 4u) {
                                const uint32_t need_ep = sb_beg + (wi - 3u);
                                uint32_t fm = my_followers_mask;
                                while (fm != 0u) {
                                    const uint32_t f = uint32_t(__builtin_ctz(fm));
                                    fm &= fm - 1u;
                                    volatile uint32_t *ap = (volatile uint32_t *)(l_p2_ack + f * 16u);
                                    while (*ap < need_ep) {
                                        FENCE();
                                    }
                                }
                            }
                            const uint32_t slot_l1 = l_ring + (wi & 3u) * kWyRingStride;
                            const uint32_t src_l1 = (wi == my_sl4) ? l_bundle : slot_l1;
                            for (uint32_t off = 0u; off < nc_pf_mixer::kW2WySharedBytes; off += 16384u) {
                                const uint32_t rem = nc_pf_mixer::kW2WySharedBytes - off;
                                const uint32_t ch = (rem < 16384u) ? rem : 16384u;
                                while (PHYS_RD32(mbase + NOC_CMD_CTRL) != 0u) {
                                }
                                PHYS_WR32(mbase + NOC_TARG_ADDR_LO, src_l1 + off);
                                PHYS_WR32(mbase + NOC_RET_ADDR_LO, slot_l1 + off);
                                PHYS_WR32(mbase + NOC_RET_ADDR_HI, my_rect);
                                PHYS_WR32(mbase + NOC_AT_LEN_BE, ch);
                                PHYS_WR32(mbase + NOC_CMD_CTRL, 1u);
                                ++mcast_posted;
                            }
                            slot_posted[wi & 3u] = mcast_posted;
                            const uint32_t rdy_src = l_p2_rdy_src + wi * 16u;
                            *(volatile uint32_t *)rdy_src = sb_beg + wi + 1u;
                            FENCE();
                            while (PHYS_RD32(mbase + NOC_CMD_CTRL) != 0u) {
                            }
                            PHYS_WR32(mbase + NOC_TARG_ADDR_LO, rdy_src);
                            PHYS_WR32(mbase + NOC_RET_ADDR_LO, l_p2_rdy);
                            PHYS_WR32(mbase + NOC_RET_ADDR_HI, my_rect);
                            PHYS_WR32(mbase + NOC_AT_LEN_BE, 16u);
                            PHYS_WR32(mbase + NOC_CMD_CTRL, 1u);
                            ++mcast_posted;
                        }
                    }
                    gdp_noc1_rd_drain(rd1);
                    noc_wait_cmd_all(kNoc1);
                    if (has_followers) {
                        while (PHYS_RD32(kNoc0PostedSent) != mcast_posted) {
                        }
                        noc_wait_cmd_all(kNoc0);
                    }
                } else {
                    const uint32_t max_ack = (n_sb > 4u) ? (n_sb - 4u) : 0u;
                    const uint32_t my_ut_off = nc_pf_mixer::kW2WyUTOff + my_sl4 * 768u;
                    uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                    uint32_t ut_tgt[4] = {rd1, rd1, rd1, rd1};
                    uint32_t ut_iss = 0u;
                    uint32_t ut_done = 0u;
                    uint32_t fed = 0u;
                    uint32_t acked = 0u;
                    while (fed < n_sb || acked < max_ack) {
                        while (ut_iss < n_sb && (ut_iss < 4u || d.w_free >= ut_iss - 3u)) {
                            const uint32_t sl = ut_iss & 3u;
                            if (ut_iss != my_sl4) {
                                noc1_read_chunked(head_coords[ut_iss], l_bundle + my_ut_off,
                                                  l_ring + sl * kWyRingStride + nc_pf_mixer::kW2WyUTOff, 768u, 4u + sl,
                                                  vc, rd1);
                            }
                            ut_tgt[sl] = rd1;
                            ++ut_iss;
                        }
                        while (ut_done < ut_iss) {
                            const uint32_t sl = ut_done & 3u;
                            if ((int32_t)(PHYS_RD32(kNoc1RdResp) - ut_tgt[sl]) < 0 || !noc_id_idle(kNoc1, 4u + sl)) {
                                break;
                            }
                            ++ut_done;
                        }
                        const uint32_t rdy = *(volatile uint32_t *)l_p2_rdy;
                        uint32_t m_rdy = (rdy > sb_beg) ? (rdy - sb_beg) : 0u;
                        if (m_rdy > n_sb) {
                            m_rdy = n_sb;
                        }
                        const uint32_t avail = (m_rdy < ut_done) ? m_rdy : ut_done;
                        if (avail > fed) {
                            fed = avail;
                            d.w_ready = fed;
                            FENCE();
                        }
                        if (acked < max_ack) {
                            const uint32_t fr = d.w_free;
                            if (fr > acked) {
                                acked = (fr > max_ack) ? max_ack : fr;
                                const uint32_t tx_l1 = l_p2_ack_tx + acked * 16u;
                                *(volatile uint32_t *)tx_l1 = sb_beg + acked;
                                FENCE();
                                noc0_write_sync(head_coords[my_leader_sl4], l_p2_ack + my_sl4 * 16u, tx_l1, 16u);
                            }
                        }
                    }
                    while ((int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 4u) ||
                           !noc_id_idle(kNoc1, 5u) || !noc_id_idle(kNoc1, 6u) || !noc_id_idle(kNoc1, 7u)) {
                    }
                    FENCE();
                    noc_wait_cmd_all(kNoc1);
                }
                const uint32_t t_wy_p2w = wall_clock();
                if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                    pf_detail_prof().gdp_ssm_cyc_p2_xfer += uint64_t(t_wy_p2w - t_wy_p2);
                }
                pf_wait_mixer_op(s0, s1, s2);
                if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                    pf_detail_prof().gdp_ssm_cyc_p2_wait += uint64_t(wall_clock() - t_wy_p2w);
                }
                // Trailing box_sync() eliminated: l_bundle_buf[2] double-buffering guarantees WY_P1(sb+16)
                // writes l_bundle_buf[nxt_b] disjointly from WY_P2(sb) reading l_bundle_buf[cur_b], and
                // sb+16's pre-Phase-2 box_sync() guarantees all peers exited WY_P2(sb) before sb+32 reuses cur_b!
            }
        }
        // Global sync drains all NOC0 L1 traffic before DRAM NOC1 writes below!
        const uint32_t t_wy_wb = wall_clock();
        sync_chip();

        // Write ALL O_s^T (t_chunks * 128 B) + final untiled FP32 S_s (2,048 B) ONCE to DRAM!
        if (my_h < 6u) {
            const auto *s_ti = (const uint32_t *)l_st;
            auto *s_rm = (uint32_t *)l_st_rm;
            for (uint32_t cb = 0u; cb < 8u; ++cb) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    pf_copy_u32_x4(s_rm + r * 128u + cb * 16u, s_ti + (cb * 8u + r) * 16u, 16u);
                }
            }
            FENCE();
            const uint32_t sl = my_h * 16u + my_sl4;
            const uint32_t dst_slot = commit ? u : (u + NC_MAX_BATCH);
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            gdp_noc1_write_chunked(c.dram_noc1[sl & 7u], ssm_o + (sl >> 3) * kGdpSsmOSlotBytes, l_oall,
                                   t_chunks * 128u, vc, wr_issued);
            gdp_noc1_write_chunked(c.dram_noc1[sl & 7u],
                                   ld.state_primary_addr + dst_slot * ld.state_primary_stride + (sl >> 3) * 2048u,
                                   l_st_rm, 2048u, vc, wr_issued);
            gdp_noc1_drain(wr_issued);
        }
        sync_chip();
        if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
            pf_detail_prof().gdp_ssm_cyc_wb += uint64_t(wall_clock() - t_wy_wb);
        }
        nc_prof_add(rank, 2u, wall_clock() - tp2);
    }


    // Step 5: 5-RISC Batched SFPU RMSNormGated(64-tok windows) with double-buffered async NOC0/NOC1,
    //         32-bit 2-tok O_s^T transpose, 8-word blocked de-face, and NCRISC (OP 9) overlapped re-face!
    const uint32_t tp3 = wall_clock();
    {
        const uint32_t total_jobs = 6u * m_blocks_eff;
        const uint32_t l_onw = NC_PF_SCRATCH_ADDR + 0x0000u; // 1,536 B (6 heads x 64 FP32)
        const uint32_t l_os[2] = {NC_PF_SCRATCH_ADDR + 0x1000u, NC_PF_SCRATCH_ADDR + 0x3000u};
        const uint32_t l_gblk[2] = {NC_PF_SCRATCH_ADDR + 0x5000u, NC_PF_SCRATCH_ADDR + 0x7000u};
        const uint32_t l_o = NC_PF_SCRATCH_ADDR + 0x9000u; // 8,192 B [nt][64] BF16
        const uint32_t l_g = NC_PF_SCRATCH_ADDR + 0xB000u; // 8,192 B [nt][64] BF16
        const uint32_t l_y[2] = {NC_PF_SCRATCH_ADDR + 0xD000u, NC_PF_SCRATCH_ADDR + 0xF000u};
        const uint32_t l_ablk[2] = {NC_PF_SCRATCH_ADDR + 0x11000u, NC_PF_SCRATCH_ADDR + 0x13000u};

        auto issue_onrm_rd = [&](uint32_t j, uint32_t bidx, uint32_t &rd_c) {
            const uint32_t h = j % 6u;
            const uint32_t gm = j / 6u;
            const uint32_t t0 = gm << 6;
            const uint32_t nt = (t0 + 64u <= C_eff) ? 64u : (C_eff - t0);
            const uint32_t tc0 = gm << 2;
            const uint32_t n_tc = (tc0 + 4u <= t_chunks) ? 4u : (t_chunks - tc0);
            const uint32_t os_off = use_wy ? (tc0 * 128u) : (t0 * 8u);
            const uint32_t os_rd_b = use_wy ? (n_tc * 128u) : (((nt * 8u) + 63u) & ~63u);
            const uint32_t out_idx = gm * 72u + (66u + h);
            for (uint32_t g = 0u; g < 16u; ++g) {
                const uint32_t sl = h * 16u + g;
                noc0_read_chunked(c.dram_noc0[sl & 7u], ssm_o + (sl >> 3) * kGdpSsmOSlotBytes + os_off,
                                  l_os[bidx] + g * 512u, os_rd_b, 7u, vc, rd_c);
            }
            noc0_read_chunked(c.dram_noc0[out_idx & 7u], scr + kPfScrOBlk + (out_idx >> 3) * TT_MM_BF16_BLOCK_BYTES,
                              l_gblk[bidx], TT_MM_BF16_BLOCK_BYTES, 7u, vc, rd_c);
        };

        auto prep_onrm_half = [&](uint32_t bidx, uint32_t nt, uint32_t k_beg, uint32_t k_end) {
            if (k_beg >= k_end) {
                return;
            }
            if (use_wy) {
                // 32-bit 2-tok O_s^T transpose: [16 sl4][sub][4 r][16 t] -> [k_beg..k_end][64] BF16
                const auto *os16 = (const uint16_t *)l_os[bidx];
                auto *o16 = (uint16_t *)l_o;
                const uint32_t sub_beg = k_beg >> 4;
                const uint32_t sub_end = (k_end + 15u) >> 4;
                for (uint32_t sub = sub_beg; sub < sub_end; ++sub) {
                    const uint32_t t_sub_end = ((sub + 1u) * 16u <= nt) ? 16u : (nt - sub * 16u);
                    const uint32_t t_pairs = t_sub_end >> 1;
                    for (uint32_t g = 0u; g < 16u; ++g) {
                        const uint16_t *src = os16 + g * 256u + sub * 64u;
                        const auto *s32 = (const uint32_t *)src;
                        for (uint32_t p = 0u; p < t_pairs; ++p) {
                            const uint32_t w0 = s32[0u * 8u + p];
                            const uint32_t w1 = s32[1u * 8u + p];
                            const uint32_t w2 = s32[2u * 8u + p];
                            const uint32_t w3 = s32[3u * 8u + p];
                            auto *d0 = (uint32_t *)(o16 + (sub * 16u + p * 2u) * 64u + g * 4u);
                            auto *d1 = (uint32_t *)(o16 + (sub * 16u + p * 2u + 1u) * 64u + g * 4u);
                            d0[0] = (w0 & 0xFFFFu) | ((w1 & 0xFFFFu) << 16);
                            d0[1] = (w2 & 0xFFFFu) | ((w3 & 0xFFFFu) << 16);
                            d1[0] = (w0 >> 16) | (w1 & 0xFFFF0000u);
                            d1[1] = (w2 >> 16) | (w3 & 0xFFFF0000u);
                        }
                        if ((t_sub_end & 1u) != 0u) {
                            const uint32_t t16 = t_sub_end - 1u;
                            uint16_t *dst = o16 + (sub * 16u + t16) * 64u + g * 4u;
                            dst[0] = src[0u * 16u + t16];
                            dst[1] = src[1u * 16u + t16];
                            dst[2] = src[2u * 16u + t16];
                            dst[3] = src[3u * 16u + t16];
                        }
                    }
                }
            } else {
                for (uint32_t g = 0u; g < 16u; ++g) {
                    const auto *src_g = (const uint32_t *)(l_os[bidx] + g * 512u);
                    for (uint32_t k = k_beg; k < k_end; ++k) {
                        auto *dk = (uint32_t *)(l_o + k * 128u + g * 8u);
                        dk[0] = src_g[k * 2u + 0u];
                        dk[1] = src_g[k * 2u + 1u];
                    }
                }
            }
            const auto *gb32 = (const uint32_t *)l_gblk[bidx];
            auto *g32 = (uint32_t *)l_g;
            for (uint32_t k = k_beg; k < k_end; ++k) {
                const uint32_t *f0 = gb32 + (0u * 64u + k) * 8u;
                const uint32_t *f1 = gb32 + (1u * 64u + k) * 8u;
                const uint32_t *f2 = gb32 + (2u * 64u + k) * 8u;
                const uint32_t *f3 = gb32 + (3u * 64u + k) * 8u;
                uint32_t *dk = g32 + k * 32u;
                pf_copy_u32_x4(dk + 0u, f0, 8u);
                pf_copy_u32_x4(dk + 8u, f1, 8u);
                pf_copy_u32_x4(dk + 16u, f2, 8u);
                pf_copy_u32_x4(dk + 24u, f3, 8u);
            }
        };

        if (rank < total_jobs) {
            uint32_t rd_c = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_o_norm, l_onw, 384u * 4u, 7u, vc, rd_c);
            issue_onrm_rd(rank, 0u, rd_c);
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            bool wr_pending = false;
            bool nc_pending = false;
            uint32_t nc_seq = 0u, nc_b = 0u, nc_gm = 0u, nc_h = 0u;
            uint32_t cur_b = 0u;

            auto flush_prev_reface_to_dram = [&]() {
                if (nc_pending) {
                    pf_ncrisc_wait(nc_seq);
                    nc_pending = false;
                    if (wr_pending) {
                        gdp_noc1_drain(wr_issued);
                        wr_pending = false;
                    }
                    wr_issued = PHYS_RD32(kNoc1WrAck);
                    gdp_noc1_write_chunked(c.dram_noc1[nc_gm & 7u],
                                           scr + kPfScrABlk + ((nc_gm >> 3) * 6u + nc_h) * TT_MM_BF16_BLOCK_BYTES,
                                           l_ablk[nc_b], TT_MM_BF16_BLOCK_BYTES, vc, wr_issued);
                    wr_pending = true;
                }
            };

            for (uint32_t job = rank; job < total_jobs; job += nc) {
                gdp_noc0_drain(rd_c);
                const uint32_t next_job = job + nc;
                const uint32_t next_b = cur_b ^ 1u;

                const uint32_t h = job % 6u;
                const uint32_t gm = job / 6u;
                const uint32_t t0 = gm << 6;
                const uint32_t nt = (t0 + 64u <= C_eff) ? 64u : (C_eff - t0);
                const uint32_t sub0_nt = (nt < 32u) ? nt : 32u;

                // Prep sub=0 (0..sub0_nt) -> launch ONORM(sub=0) into l_y[cur_b] -> overlap with sub=1 prep + prev flush!
                prep_onrm_half(cur_b, nt, 0u, sub0_nt);
                FENCE();
                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = sub0_nt;
                d.addr0 = l_onw + h * 256u;
                d.addr1 = l_o;
                d.addr2 = l_g;
                d.addr3 = l_y[cur_b];
                uint32_t s0, s1, s2;
                pf_launch_gdp_op(NC_PF_TRISC_GDP_ONORM, s0, s1, s2);
                if (nt > 32u) {
                    prep_onrm_half(cur_b, nt, 32u, nt);
                }
                flush_prev_reface_to_dram();
                if (nt <= 32u && next_job < total_jobs) {
                    rd_c = PHYS_RD32(kNoc0RdResp);
                    issue_onrm_rd(next_job, next_b, rd_c);
                }
                pf_wait_gdp_op(s0, s1, s2);

                if (nt > 32u) {
                    FENCE();
                    d.p0 = nt - 32u;
                    d.addr0 = l_onw + h * 256u;
                    d.addr1 = l_o + 32u * 128u;
                    d.addr2 = l_g + 32u * 128u;
                    d.addr3 = l_y[cur_b] + 32u * 128u;
                    pf_launch_gdp_op(NC_PF_TRISC_GDP_ONORM, s0, s1, s2);
                    // Overlap all 17 NOC0 DRAM reads of next_job with TRISC0/1/2 ONORM(sub=1)!
                    if (next_job < total_jobs) {
                        rd_c = PHYS_RD32(kNoc0RdResp);
                        issue_onrm_rd(next_job, next_b, rd_c);
                    }
                    pf_wait_gdp_op(s0, s1, s2);
                }
                // Offload full 64-row re-face (+ tail zero-pad) to NCRISC (OP 9) overlapped with next job!
                volatile NcPfNcriscMb &ncm = pf_ncrisc_mb();
                ncm.bs = nt;
                ncm.src_l1 = l_y[cur_b];
                ncm.dst_l1 = l_ablk[cur_b];
                nc_seq = pf_ncrisc_issue(NC_PF_NC_OP_GDP_ONRM_REFACE);
                nc_pending = true;
                nc_b = cur_b;
                nc_gm = gm;
                nc_h = h;
                cur_b = next_b;
            }
            flush_prev_reface_to_dram();
            if (wr_pending) {
                gdp_noc1_drain(wr_issued);
            }
        }
    }
    sync_chip();
    if (m_blocks > m_blocks_eff) {
        const uint32_t n_pad_jobs = (m_blocks - m_blocks_eff) * 6u;
        if (rank < n_pad_jobs) {
            auto *z32 = (uint32_t *)NC_PF_SCRATCH_ADDR;
            for (uint32_t i = 0u; i < TT_MM_BF16_BLOCK_BYTES / 4u; ++i) {
                z32[i] = 0u;
            }
            FENCE();
            uint32_t wr_z = PHYS_RD32(kNoc1WrAck);
            for (uint32_t pj = rank; pj < n_pad_jobs; pj += nc) {
                const uint32_t gm = m_blocks_eff + (pj / 6u);
                const uint32_t h = pj % 6u;
                gdp_noc1_write_chunked(c.dram_noc1[gm & 7u],
                                       scr + kPfScrABlk + ((gm >> 3) * 6u + h) * TT_MM_BF16_BLOCK_BYTES,
                                       NC_PF_SCRATCH_ADDR, TT_MM_BF16_BLOCK_BYTES, vc, wr_z);
            }
            gdp_noc1_drain(wr_z);
        }
        sync_chip();
    }
    nc_prof_add(rank, 3u, wall_clock() - tp3);


    // Step 6: A_blk [C, 384] already ready from Step 5! -> 64x64 GEMM wo (N = 3072, K = 384) -> kPfScrRmB -> AllReduce!
    const uint32_t tp4 = wall_clock();
    run_gemm64(scr + kPfScrABlk, ld.pf_wo_addr, scr + kPfScrOBlk, m_blocks, 48u, 6u,
               nc_ld_wfmt_dense(ld, NC_WFMT_BIT_WO));
    if (leave_oblk) {
        nc_prof_add(rank, 0u, wall_clock() - tp4);
        return;
    }
    pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
    nc_prof_add(rank, 0u, wall_clock() - tp4);
    const uint32_t tp5 = wall_clock();
    pf_all_reduce_bf16_rm(scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
    nc_prof_add(rank, 4u, wall_clock() - tp5);
}

// ============================================================================
// 3. DSA Prefill Mixer (8 blocks: UE8M0 FP8 Lightning Indexer + Sparse MQA)
// ============================================================================
static inline void pack_bfp8_16tok_kv_idx(const uint16_t *k_tail, const uint16_t *v_tail, const uint16_t *ki_tail,
                                          uint8_t *blk_out) {
    nc_dsa_util::pack_bfp8_16tok_kv_idx_int(k_tail, v_tail, ki_tail, blk_out);
}

// Fast 4-pass L1 radix top-2048 directly on strided 4-token block scores across 2 L1 regions (up to 3,072 blks = 49K!)
static inline void pf_radix_top2048_strided(const float *scores_lo, const float *scores_hi, uint32_t split_blks,
                                            uint32_t q, uint32_t n_avail, uint32_t *hist256, uint32_t &thresh_ord,
                                            uint32_t &tie_rem) {
    uint32_t prefix = 0u;
    uint32_t rem_k = NC_DSA_TOPK;
    const uint32_t n_blks = (n_avail + 15u) >> 4;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - pass * 8u;
        const uint32_t pmask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        for (uint32_t b = 0u; b < 256u; ++b) {
            hist256[b] = 0u;
        }
        for (uint32_t blk = 0u; blk < n_blks; ++blk) {
            const uint32_t j0 = blk << 4;
            const uint32_t cnt = (j0 + 16u <= n_avail) ? 16u : (n_avail - j0);
            const float *sq =
                ((blk < split_blks) ? (scores_lo + blk * 64u) : (scores_hi + (blk - split_blks) * 64u)) + q * 16u;
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint32_t o = nc_dsa_util::f32_to_ord(sq[k]);
                if ((o & pmask) == prefix) {
                    ++hist256[(o >> shift) & 0xFFu];
                }
            }
        }
        uint32_t acc = 0u;
        uint32_t chosen = 0u;
        for (int32_t b = 255; b >= 0; --b) {
            const uint32_t cnt = hist256[b];
            if (acc + cnt >= rem_k) {
                chosen = uint32_t(b);
                rem_k -= acc;
                break;
            }
            acc += cnt;
        }
        prefix |= (chosen << shift);
    }
    thresh_ord = prefix;
    tie_rem = rem_k;
}

// Exact 4-pass 8-bit MSB radix merge of running Top-2048 (prev_ord/prev_pos, strictly earlier positions)
// with a streaming window of up to 1,536 blocks (24,576 tokens) in scores_win -> updated Top-2048 (100% bit-exact
// ascending-position tie-breaking, works for ANY context length up to 786K with ZERO DRAM spill!).
static inline void pf_radix_top2048_merge_window(const float *scores_win, uint32_t w_beg, uint32_t w_cnt, uint32_t q,
                                                 uint32_t nav, uint32_t *hist256, uint32_t *top_ord, uint32_t *top_pos,
                                                 uint32_t &top_cnt, uint32_t *new_ord, uint32_t *new_pos) {
    const uint32_t tok_beg = w_beg << 4;
    if (tok_beg >= nav) {
        return;
    }
    const uint32_t w_toks_max = w_cnt << 4;
    const uint32_t w_toks = ((nav - tok_beg) < w_toks_max) ? (nav - tok_beg) : w_toks_max;
    const uint32_t w_blks = (w_toks + 15u) >> 4;
    if (top_cnt + w_toks <= NC_DSA_TOPK) {
        for (uint32_t lb = 0u; lb < w_blks; ++lb) {
            const uint32_t j0 = (w_beg + lb) << 4;
            const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
            const float *sq = scores_win + lb * 64u + q * 16u;
            for (uint32_t k = 0u; k < cnt; ++k) {
                top_ord[top_cnt] = nc_dsa_util::f32_to_ord(sq[k]);
                top_pos[top_cnt] = j0 + k;
                ++top_cnt;
            }
        }
        return;
    }
    uint32_t prefix = 0u;
    uint32_t rem_k = NC_DSA_TOPK;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - pass * 8u;
        const uint32_t pmask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        for (uint32_t b = 0u; b < 256u; ++b) {
            hist256[b] = 0u;
        }
        for (uint32_t i = 0u; i < top_cnt; ++i) {
            const uint32_t o = top_ord[i];
            if ((o & pmask) == prefix) {
                ++hist256[(o >> shift) & 0xFFu];
            }
        }
        for (uint32_t lb = 0u; lb < w_blks; ++lb) {
            const uint32_t j0 = (w_beg + lb) << 4;
            const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
            const float *sq = scores_win + lb * 64u + q * 16u;
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint32_t o = nc_dsa_util::f32_to_ord(sq[k]);
                if ((o & pmask) == prefix) {
                    ++hist256[(o >> shift) & 0xFFu];
                }
            }
        }
        uint32_t acc = 0u;
        uint32_t chosen = 0u;
        for (int32_t b = 255; b >= 0; --b) {
            const uint32_t cnt = hist256[b];
            if (acc + cnt >= rem_k) {
                chosen = uint32_t(b);
                rem_k -= acc;
                break;
            }
            acc += cnt;
        }
        prefix |= (chosen << shift);
    }
    const uint32_t th = prefix;
    uint32_t tie_rem = rem_k;
    uint32_t out_n = 0u;
    for (uint32_t i = 0u; i < top_cnt; ++i) {
        const uint32_t o = top_ord[i];
        if (o > th) {
            new_ord[out_n] = o;
            new_pos[out_n] = top_pos[i];
            ++out_n;
        } else if (o == th && tie_rem > 0u) {
            new_ord[out_n] = o;
            new_pos[out_n] = top_pos[i];
            ++out_n;
            --tie_rem;
        }
    }
    for (uint32_t lb = 0u; lb < w_blks; ++lb) {
        const uint32_t j0 = (w_beg + lb) << 4;
        const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
        const float *sq = scores_win + lb * 64u + q * 16u;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t o = nc_dsa_util::f32_to_ord(sq[k]);
            if (o > th) {
                new_ord[out_n] = o;
                new_pos[out_n] = j0 + k;
                ++out_n;
            } else if (o == th && tie_rem > 0u) {
                new_ord[out_n] = o;
                new_pos[out_n] = j0 + k;
                ++out_n;
                --tie_rem;
            }
        }
    }
    for (uint32_t i = 0u; i < out_n; ++i) {
        top_ord[i] = new_ord[i];
        top_pos[i] = new_pos[i];
    }
    top_cnt = out_n;
}

// Pack Q_idx[n_tok*4, 128] BF16 -> [q=0..1][g=0..n_grp-1][4 faces of 8x16] for NC_PF_TRISC_DSA_IDX_BMM!
[[gnu::noinline, gnu::optimize("Os")]] static void pf_tile_q_idx_bmm(const uint16_t *qi_rm, uint32_t n_tok,
                                                                     uint32_t n_grp, uint16_t *q_tiled) {
    const uint32_t n_rows = n_tok * 4u;
    const auto *s32 = (const uint32_t *)qi_rm;
    auto *d32 = (uint32_t *)q_tiled;
    for (uint32_t q = 0u; q < 2u; ++q) {
        for (uint32_t g = 0u; g < n_grp; ++g) {
            uint32_t *gd = d32 + (q * n_grp + g) * 256u; // 4 faces x 64 u32 = 1,024 B
            const uint32_t r0 = g * 8u;
            for (uint32_t f = 0u; f < 4u; ++f) {
                uint32_t *fd = gd + f * 64u;
                const uint32_t col_u32 = q * 32u + f * 8u;
                for (uint32_t r = 0u; r < 8u; ++r) {
                    if (r0 + r < n_rows) {
                        pf_copy_u32_x4(fd + r * 8u, s32 + (r0 + r) * 64u + col_u32, 8u);
                    } else {
                        uint32_t *zr = fd + r * 8u;
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            zr[k] = 0u;
                        }
                    }
                }
            }
        }
    }
}

// Pack Q_idx[n_tok, 4, 128] BF16 -> k-outer HEAD-MAJOR [k=0..7][r=0..n_grp*8-1][16] BF16 for 75u!
// Full 4-token quads pk=0..n_full_q-1 (16 rows): dst_row = pk*16 + h*4 + sq (h=0..3, sq=0..3).
// Tail group (n_grp odd, 8 rows): dst_row = n_full_q*16 + sq*4 + h (interleaved for 1..2 tail tokens).
[[gnu::noinline, gnu::optimize("Os")]] static void pf_tile_q_idx75_bf16(const uint16_t *q_rm, uint32_t n_tok,
                                                                        uint32_t n_grp, uint16_t *q_tiled) {
    const uint32_t n_full_q = n_grp >> 1;
    const uint32_t has_tail = n_grp & 1u;
    const uint32_t tot_rows = n_grp * 8u;
    const auto *s32 = (const uint32_t *)q_rm;
    auto *d32 = (uint32_t *)q_tiled;
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t *kd = d32 + k * tot_rows * 8u;
        const uint32_t col_u32 = k * 8u;
        for (uint32_t pk = 0u; pk < n_full_q; ++pk) {
            for (uint32_t h = 0u; h < 4u; ++h) {
                for (uint32_t sq = 0u; sq < 4u; ++sq) {
                    const uint32_t q = pk * 4u + sq;
                    uint32_t *dr = kd + (pk * 16u + h * 4u + sq) * 8u;
                    if (q < n_tok) {
                        pf_copy_u32_x4(dr, s32 + (q * 4u + h) * 64u + col_u32, 8u);
                    } else {
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            dr[j] = 0u;
                        }
                    }
                }
            }
        }
        if (has_tail != 0u) {
            const uint32_t q_base = n_full_q * 4u;
            for (uint32_t sq = 0u; sq < 2u; ++sq) {
                const uint32_t q = q_base + sq;
                for (uint32_t h = 0u; h < 4u; ++h) {
                    uint32_t *dr = kd + (n_full_q * 16u + sq * 4u + h) * 8u;
                    if (q < n_tok) {
                        pf_copy_u32_x4(dr, s32 + (q * 4u + h) * 64u + col_u32, 8u);
                    } else {
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            dr[j] = 0u;
                        }
                    }
                }
            }
        }
    }
}

// Pack w_idx[n_tok, 4] (stride 16 floats/tok) -> W_75[n_packs * 8, 16] FP32 (n_packs * 512 B <= 2,560 B)!
// Full quad pk: rows pk*8+sq have even cols = 0.5*w[q,h0], odd = 0.5*w[q,h1]; +4+sq: even = 0.5*w[q,h2], odd = 0.5*w[q,h3].
// Tail group (n_grp odd): rows pk*8+sq*4+h = raw w[q,h] across all 16 cols (for SFPTRANSP tail).
[[gnu::noinline, gnu::optimize("Os")]] static void pf_pack_w_idx75(const float *wi_tmp, uint32_t n_tok,
                                                                   uint32_t n_grp, float *w_dst) {
    const uint32_t n_full_q = n_grp >> 1;
    const uint32_t has_tail = n_grp & 1u;
    for (uint32_t pk = 0u; pk < n_full_q; ++pk) {
        for (uint32_t sq = 0u; sq < 4u; ++sq) {
            const uint32_t q = pk * 4u + sq;
            const float w0 = (q < n_tok) ? (0.5f * wi_tmp[q * 16u + 0u]) : 0.0f;
            const float w1 = (q < n_tok) ? (0.5f * wi_tmp[q * 16u + 1u]) : 0.0f;
            const float w2 = (q < n_tok) ? (0.5f * wi_tmp[q * 16u + 2u]) : 0.0f;
            const float w3 = (q < n_tok) ? (0.5f * wi_tmp[q * 16u + 3u]) : 0.0f;
            float *r01 = w_dst + (pk * 8u + sq) * 16u;
            float *r23 = w_dst + (pk * 8u + 4u + sq) * 16u;
            for (uint32_t c = 0u; c < 16u; c += 2u) {
                r01[c + 0u] = w0;
                r01[c + 1u] = w1;
                r23[c + 0u] = w2;
                r23[c + 1u] = w3;
            }
        }
    }
    if (has_tail != 0u) {
        const uint32_t q_base = n_full_q * 4u;
        for (uint32_t sq = 0u; sq < 2u; ++sq) {
            const uint32_t q = q_base + sq;
            for (uint32_t h = 0u; h < 4u; ++h) {
                const float wh = (q < n_tok) ? wi_tmp[q * 16u + h] : 0.0f;
                float *wr = w_dst + (n_full_q * 8u + sq * 4u + h) * 16u;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    wr[c] = wh;
                }
            }
        }
    }
}

// Pack Q[n_rows, dim] BF16 -> k-outer [k=0..dim/16-1][r=0..n_rg*8-1][16] BF16
// for NC_PF_TRISC_DSA_MQA_G16 (76u, dim=256)!
[[gnu::noinline, gnu::optimize("Os")]] static void pf_tile_q_kouter_bf16(const uint16_t *q_rm, uint32_t n_rows,
                                                                         uint32_t dim, uint32_t n_rg,
                                                                         uint16_t *q_tiled) {
    const uint32_t k_slices = dim >> 4;
    const uint32_t row_u32 = dim >> 1;
    const uint32_t tot_rows = n_rg * 8u;
    const auto *s32 = (const uint32_t *)q_rm;
    auto *d32 = (uint32_t *)q_tiled;
    for (uint32_t k = 0u; k < k_slices; ++k) {
        uint32_t *kd = d32 + k * tot_rows * 8u;
        const uint32_t col_u32 = k * 8u;
        for (uint32_t r = 0u; r < n_rows; ++r) {
            pf_copy_u32_x4(kd + r * 8u, s32 + r * row_u32 + col_u32, 8u);
        }
        for (uint32_t r = n_rows; r < tot_rows; ++r) {
            uint32_t *zr = kd + r * 8u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                zr[j] = 0u;
            }
        }
    }
}

// On entry: x_mixer is in kPfScrRmA AND kPfScrABlk!
// On exit: AllReduced u_mixer [C, 3072] BF16 is in kPfScrRmB!
[[gnu::noinline, gnu::optimize("Os")]] static void run_pf_dsa_mixer(const NcLayerDesc &ld, const NcBlockMetaHdr &mh,
                                                                   const NcDecCmd &cmd, uint32_t C,
                                                                   bool kv_only = false, bool leave_oblk = false,
                                                                   uint32_t C_real = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.pf_scratch_dram_addr;
    const uint32_t C_eff = (C_real > 0u && C_real < C) ? C_real : C;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const uint32_t u = cmd.tok_user[0];
    const uint32_t start_pos = cmd.tok_pos[0];
    const uint32_t end_pos = start_pos + C_eff;
    const uint32_t commit = cmd.user_commit_state[u];

    constexpr uint32_t kDsaKIdxRawOff = 0x000000u;                                  // [C, 128] BF16 (128 KiB/ch)
    constexpr uint32_t kDsaKIdxRmOff = kDsaKIdxRawOff + kPfMaxSlots * 256u;         // [C, 128] BF16 (128 KiB/ch)
    constexpr uint32_t kDsaWIdxRmOff = kDsaKIdxRmOff + kPfMaxSlots * 256u;          // [C, 16] FP32 (32 KiB/ch)
    constexpr uint32_t kDsaQIdxRawOff = kDsaWIdxRmOff + kPfMaxSlots * 64u;          // [C, 512] BF16 (512 KiB/ch)
    constexpr uint32_t kDsaQIdxRmOff = kDsaQIdxRawOff + kPfMaxSlots * 1024u;        // [C, 512] BF16 (512 KiB/ch)
    constexpr uint32_t kDsaAttnORmOff = kDsaQIdxRmOff + kPfMaxSlots * 1024u;        // [C, 1024] BF16 (1 MiB/ch)
    constexpr uint32_t kDsaLeadTailOff = kDsaAttnORmOff + kPfMaxSlots * 2048u;      // 20,480 B ch0 copy (32 KiB)
    static_assert(kDsaLeadTailOff + 0x8000u <= kPfScrMiscBytes, "DSA scratch overflows kPfScrMisc");

    const uint32_t x_rm = scr + kPfScrRmA;                        // [C, 3072] BF16 (6,144 B/tok, ch = t&7)
    const uint32_t qkv_rm = scr + kPfScrRmB;                      // [C, 1536] BF16 (3,072 B/tok, ch = t&7)
    const uint32_t k_idx_raw = scr + kPfScrMisc + kDsaKIdxRawOff; // [C, 128] BF16 (256 B/tok, ch = t&7)
    const uint32_t k_idx_rm = scr + kPfScrMisc + kDsaKIdxRmOff;   // [C, 128] BF16 (256 B/tok, ch = t&7)
    const uint32_t w_idx_rm = scr + kPfScrMisc + kDsaWIdxRmOff;   // [C, 16] FP32 (64 B/tok, ch = t&7)
    const uint32_t q_idx_rm = scr + kPfScrMisc + kDsaQIdxRmOff;   // [C, 512] BF16 (1,024 B/tok, ch = t&7, exact E4M3FN)
    const uint32_t attn_o_rm = scr + kPfScrMisc + kDsaAttnORmOff; // [C, 1024] BF16 (2,048 B/tok, ch = t&7)
    const uint32_t lead_tail_dram = scr + kPfScrMisc + kDsaLeadTailOff; // 20,480 B BF16 copy of leading partial block (ch0)

    // Step 1: 64x64 GEMM QKV (N = 1536 = 24*64, K = 3072 = 48*64) -> qkv_rm
    const uint32_t td0 = wall_clock();
    const uint32_t wf_qkv = nc_ld_wfmt_dense(ld, NC_WFMT_BIT_QKV);
    const uint32_t wf_idx = nc_ld_wfmt_dense(ld, NC_WFMT_BIT_IDX);
    run_gemm64(scr + kPfScrABlk, ld.pf_qkv_addr, scr + kPfScrOBlk, m_blocks, 24u, 48u, wf_qkv);
    pf_oblk_to_rm(scr + kPfScrOBlk, qkv_rm, C, 1536u, 1536u * 2u);

    // Step 2: 64x64 GEMM indexer wk (N = 128 = 2*64, K = 3072 = 48*64) -> k_idx_raw
    const uint32_t wq_b_ch_b = 48u * ((wf_idx == NC_WFMT_BFP4) ? 2304u : 4352u);
    run_gemm64(scr + kPfScrABlk, ld.pf_idx_addr + wq_b_ch_b, scr + kPfScrOBlk, m_blocks, 2u, 48u, wf_idx);
    pf_oblk_to_rm(scr + kPfScrOBlk, k_idx_raw, C, 128u, 256u);
    nc_prof_add(rank, 16u, wall_clock() - td0);

    // Step 3: Batched 2-slot ring REPLAY 3-TRISC SFPU LayerNorm(3072)+w_proj[4,3072] + direct kBlkRowBuf scatter
    //         (deletes q_in_rm DRAM round-trip!) + pipelined k_idx LN + pure-int BF16 UE8M0!
    const uint32_t td1 = wall_clock();
    {
        auto *kn_w = (float *)NC_PF_SCRATCH_ADDR;                  // 512 B
        auto *kn_b = (float *)(NC_PF_SCRATCH_ADDR + 0x400u);       // 512 B
        auto *qw = (float *)(NC_PF_SCRATCH_ADDR + 0x800u);         // 12,288 B
        auto *qb = (float *)(NC_PF_SCRATCH_ADDR + 0x3800u);        // 12,288 B
        auto *wp = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x6800u);     // 24,576 B
        constexpr uint32_t kXmRing = NC_PF_SCRATCH_ADDR + 0xD000u;    // 2 x 6,144 B (0x3000)
        constexpr uint32_t kQOutRing = NC_PF_SCRATCH_ADDR + 0x10000u; // 2 x 6,144 B (0x3000)
        constexpr uint32_t kWOutRing = NC_PF_SCRATCH_ADDR + 0x13000u; // 2 x 512 B   (0x0400)
        constexpr uint32_t kWiRing = NC_PF_SCRATCH_ADDR + 0x13400u;   // 2 x 128 B   (0x0100)
        constexpr uint32_t kKrRing = NC_PF_SCRATCH_ADDR + 0x13600u;   // 2 x 256 B   (0x0200)
        constexpr uint32_t kKoRing = NC_PF_SCRATCH_ADDR + 0x13800u;   // 2 x 256 B   (0x0200)
        constexpr uint32_t kBlkRowBuf = NC_PF_X_ACT_ADDR + 0x6000u;   // 0x0B6000..0x0F4000 (disjoint from SCRATCH!)
        static_assert(NC_PF_SCRATCH_ADDR + 0x13C00u <= 0x157000u, "DSA Step 3 scratch overflow");

        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_k_norm_w, (uint32_t)(uintptr_t)kn_w, 512u);
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_k_norm_b, (uint32_t)(uintptr_t)kn_b, 512u);
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_q_in_w, (uint32_t)(uintptr_t)qw, NC_DIM * 4u);
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_q_in_b, (uint32_t)(uintptr_t)qb, NC_DIM * 4u);
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_w_proj, (uint32_t)(uintptr_t)wp,
                           4u * NC_DIM * 2u);
            // Single contiguous multicast of all 50.5 KiB (0x0000..0xC800) to all 120 cores!
            noc0_mcast_all(NC_PF_SCRATCH_ADDR, NC_PF_SCRATCH_ADDR, 0xC800u);
        }
        sync_chip();

        constexpr uint32_t kWeightsScaleBits = 0x3D3504F3u;
        constexpr uint32_t kSteps = NC_DIM >> 6; // 48
        const uint32_t vc = rank & 3u;
        const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
        const uint32_t n_tok = (rank < C) ? ((C - 1u - rank) / nc + 1u) : 0u;

        // 3a. Single-launch batched PF_DSA_LN_WPROJ + direct on-chip NOC0 scatter into kBlkRowBuf!
        if (!kv_only && n_tok > 0u) {
            volatile NcTensixOpDesc &d = dsa_op_desc();
            d.num_blks = n_tok;
            d.ln_x_l1 = kXmRing;
            d.ln_w_l1 = (uint32_t)(uintptr_t)qw;
            d.ln_b_l1 = (uint32_t)(uintptr_t)qb;
            d.ln_wp_l1 = (uint32_t)(uintptr_t)wp;
            d.ln_wout_l1 = kWOutRing;
            d.out_l1 = kQOutRing;
            d.ln_dim = NC_DIM;
            d.ln_scale_bits = kWeightsScaleBits;
            d.pack_done = 0u;
            uint32_t s0, s1, s2;
            pf_launch_dsa_op(NC_PF_TRISC_PF_DSA_LN_WPROJ, s0, s1, s2);

            // Prime 2-slot double buffer with tokens 0 and 1!
            noc0_read_sync(c.dram_noc0[rank & 7u], x_rm + (rank >> 3) * (NC_DIM * 2u), kXmRing, NC_DIM * 2u);
            FENCE();
            d.w_ready = 1u;
            FENCE();
            if (n_tok > 1u) {
                const uint32_t t1 = rank + nc;
                noc0_read_sync(c.dram_noc0[t1 & 7u], x_rm + (t1 >> 3) * (NC_DIM * 2u), kXmRing + 0x1800u, NC_DIM * 2u);
                FENCE();
                d.w_ready = 2u;
                FENCE();
            }

            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            uint32_t q_wr0_tgt[2] = {wr0, wr0};
            uint32_t wi_wr1_tgt[2] = {wr1, wr1};

            for (uint32_t k = 0u; k < n_tok; ++k) {
                while (d.pack_done <= k) {
                    FENCE();
                }
                const uint32_t sl = k & 1u;
                const uint32_t t = rank + k * nc;
                const uint32_t ch = t & 7u;
                const uint32_t slot_t = t >> 3;

                // Extract 4 head weights_proj scalars & stream 64 B to DRAM w_idx_rm
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wi_wr1_tgt[sl]) < 0) {
                }
                const auto *wout = (const float *)(kWOutRing + sl * 0x200u);
                auto *wi_out = (float *)(kWiRing + sl * 0x80u);
                for (uint32_t h = 0u; h < 4u; ++h) {
                    wi_out[h] = wout[h * 16u];
                }
                for (uint32_t h = 4u; h < 16u; ++h) {
                    wi_out[h] = 0.0f;
                }
                FENCE();
                gdp_noc1_write_chunked(c.dram_noc1[ch], w_idx_rm + slot_t * 64u, (uint32_t)(uintptr_t)wi_out, 64u, vc,
                                       wr1);
                wi_wr1_tgt[sl] = wr1;

                // Direct on-chip NOC0 scatter of q_out[t] into kBlkRowBuf (staggered ks -> ZERO incast!)
                const uint32_t q_src = kQOutRing + sl * 0x1800u;
                const uint32_t mb = t >> 6;
                const uint32_t r = t & 63u;
                uint32_t ks = r % kSteps;
                const uint32_t b0 = ks * m_blocks + mb;
                uint32_t dst_rank = b0 % nc;
                uint32_t bslot = b0 / nc;
                for (uint32_t ki = 0u; ki < kSteps; ++ki) {
                    const uint32_t src_addr = q_src + ks * 128u;
                    const uint32_t dst_addr = kBlkRowBuf + bslot * 8192u + r * 128u;
                    if (dst_rank == rank) {
                        const auto *s32 = (const uint32_t *)src_addr;
                        auto *d32 = (uint32_t *)dst_addr;
                        for (uint32_t i = 0u; i < 32u; ++i) {
                            d32[i] = s32[i];
                        }
                    } else {
                        noc0_l1_write_async(self_coord, c.all_coords[dst_rank], dst_addr, src_addr, 128u, vc, wr0);
                    }
                    if (++ks == kSteps) {
                        ks = 0u;
                        dst_rank = mb % nc;
                        bslot = mb / nc;
                    } else {
                        dst_rank += m_blocks;
                        if (dst_rank >= nc) {
                            dst_rank -= nc;
                            ++bslot;
                        }
                    }
                }
                q_wr0_tgt[sl] = wr0;

                if (k + 2u < n_tok) {
                    while ((int32_t)(PHYS_RD32(kNoc0WrAck) - q_wr0_tgt[sl]) < 0) {
                    }
                    const uint32_t tn = rank + (k + 2u) * nc;
                    noc0_read_sync(c.dram_noc0[tn & 7u], x_rm + (tn >> 3) * (NC_DIM * 2u), kXmRing + sl * 0x1800u,
                                   NC_DIM * 2u);
                    FENCE();
                    d.w_ready = k + 3u;
                    FENCE();
                }
            }
            pf_wait_dsa_op(s0, s1, s2);
            noc0_l1_drain(wr0);
            gdp_noc1_drain(wr1);
        }

        // 3b. Double-buffered async k_idx[t, 128] LayerNorm + pure-integer BF16 UE8M0!
        if (n_tok > 0u) {
            uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            uint32_t rd_tgt[2] = {rd0, rd0};
            uint32_t wr_tgt[2] = {wr1, wr1};

            noc0_read_chunked(c.dram_noc0[rank & 7u], k_idx_raw + (rank >> 3) * 256u, kKrRing, 256u, 0u, vc, rd0);
            rd_tgt[0] = rd0;
            for (uint32_t k = 0u; k < n_tok; ++k) {
                const uint32_t cur = k & 1u;
                const uint32_t nxt = cur ^ 1u;
                if (k + 1u < n_tok) {
                    const uint32_t tn = rank + (k + 1u) * nc;
                    noc0_read_chunked(c.dram_noc0[tn & 7u], k_idx_raw + (tn >> 3) * 256u, kKrRing + nxt * 256u, 256u,
                                      nxt, vc, rd0);
                    rd_tgt[nxt] = rd0;
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[cur]) < 0 || !noc_id_idle(kNoc0, cur)) {
                }
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_tgt[cur]) < 0) {
                }
                const auto *kr = (const uint16_t *)(kKrRing + cur * 256u);
                auto *ko = (uint16_t *)(kKoRing + cur * 256u);
                float k_mean = 0.0f;
                for (uint32_t i = 0u; i < 128u; ++i) {
                    k_mean += nc_math::bf16_to_f32(kr[i]);
                }
                k_mean *= (1.0f / 128.0f);
                float k_var = 0.0f;
                for (uint32_t i = 0u; i < 128u; ++i) {
                    const float dv = nc_math::bf16_to_f32(kr[i]) - k_mean;
                    k_var += dv * dv;
                }
                const float k_inv = nc_math::fast_rsqrt(k_var * (1.0f / 128.0f) + 1e-6f);
                for (uint32_t i = 0u; i < 128u; ++i) {
                    const float v = (nc_math::bf16_to_f32(kr[i]) - k_mean) * k_inv * kn_w[i] + kn_b[i];
                    ko[i] = nc_math::f32_to_bf16(v);
                }
                pf_ue8m0_bf16_128_inplace(ko);
                FENCE();
                const uint32_t t = rank + k * nc;
                gdp_noc1_write_chunked(c.dram_noc1[t & 7u], k_idx_rm + (t >> 3) * 256u, (uint32_t)(uintptr_t)ko, 256u,
                                       vc, wr1);
                wr_tgt[cur] = wr1;
            }
            gdp_noc1_drain(wr1);
        }
    }
    sync_chip();

    // Step 4: Direct kBlkRowBuf -> A_blk -> 64x64 GEMM indexer wq_b -> fused Out_blk UE8M0 -> q_idx_rm!
    if (!kv_only) {
        constexpr uint32_t kBlkRowBuf = NC_PF_X_ACT_ADDR + 0x6000u;
        pf_repack_l1_rows_to_ablk(kBlkRowBuf, scr + kPfScrABlk, C, NC_DIM >> 6);
        run_gemm64(scr + kPfScrABlk, ld.pf_idx_addr, scr + kPfScrOBlk, m_blocks, 8u, 48u, wf_idx);
        pf_oblk_to_rm(scr + kPfScrOBlk, q_idx_rm, C, 512u, 1024u, false, true);
    }
    nc_prof_add(rank, 17u, wall_clock() - td1);

    // Step 5: Append K, V, K_idx to unified 10,880 B BFP8 pages + DsaTail (100% chunk-boundary invariant!)
    const uint32_t td2 = wall_clock();
    const uint32_t tail_slot = commit ? u : (u + NC_MAX_BATCH);
    const uint32_t tail_dram = ld.state_aux_addr + tail_slot * ld.state_aux_stride;
    const uint32_t full_blk_begin = (start_pos + 15u) >> 4;
    const uint32_t full_blk_end = end_pos >> 4;
    const uint32_t pt_bytes = c.max_pages_per_user * 4u;
    auto *pt_row = (uint32_t *)(NC_PF_W_RING_ADDR + 0x2C000u); // 0x0DC000..0x0E4000: 32 KiB (up to 8,192 pages)
    noc0_read_sync(c.dram_noc0[0], c.page_table_addr + u * pt_bytes, (uint32_t)(uintptr_t)pt_row, pt_bytes);

    if (rank == 0u) {
        auto *tail_buf = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x2000u);
        auto *blk_out = (uint8_t *)(NC_PF_SCRATCH_ADDR + 0x8000u);
        auto *kv_tmp = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0xB000u);

        if ((start_pos & 15u) != 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.state_aux_addr + u * ld.state_aux_stride, (uint32_t)(uintptr_t)tail_buf,
                           20480u);
            const uint32_t blk0 = start_pos >> 4;
            const uint32_t blk0_end = (blk0 + 1u) << 4;
            const uint32_t fill_end = (end_pos < blk0_end) ? end_pos : blk0_end;
            for (uint32_t pos = start_pos; pos < fill_end; ++pos) {
                const uint32_t t = pos - start_pos;
                const uint32_t tib = pos & 15u;
                noc0_read_sync(c.dram_noc0[t & 7u], qkv_rm + (t >> 3) * 3072u + 2048u, (uint32_t)(uintptr_t)kv_tmp,
                               1024u);
                noc0_read_sync(c.dram_noc0[t & 7u], k_idx_rm + (t >> 3) * 256u, (uint32_t)(uintptr_t)(kv_tmp + 512u),
                               256u);
                for (uint32_t i = 0u; i < 256u; ++i) {
                    tail_buf[tib * 256u + i] = kv_tmp[i];
                    tail_buf[4096u + tib * 256u + i] = kv_tmp[256u + i];
                }
                for (uint32_t i = 0u; i < 128u; ++i) {
                    tail_buf[8192u + tib * 128u + i] = kv_tmp[512u + i];
                }
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], lead_tail_dram, (uint32_t)(uintptr_t)tail_buf, 20480u, 0u);
            if (fill_end == blk0_end && commit) {
                pack_bfp8_16tok_kv_idx(tail_buf, tail_buf + 4096u, tail_buf + 8192u, blk_out);
                FENCE();
                const uint32_t page_id = pt_row[blk0 >> 4];
                const uint32_t bip = blk0 & 15u;
                const uint32_t dst_addr =
                    ld.state_primary_addr + page_id * ld.state_primary_stride + (bip >> 3) * NC_DSA_BLK_BYTES;
                noc1_write_sync(c.dram_noc1[bip & 7u], dst_addr, (uint32_t)(uintptr_t)blk_out, NC_DSA_BLK_BYTES, 0u);
            } else {
                noc1_write_sync(c.dram_noc1[0], tail_dram, (uint32_t)(uintptr_t)tail_buf, 20480u, 0u);
            }
        }

        const uint32_t rem_tail = end_pos & 15u;
        if (rem_tail != 0u && (end_pos >> 4) >= full_blk_begin) {
            const uint32_t tail_start = end_pos - rem_tail;
            for (uint32_t i = 0u; i < 10240u; ++i) {
                tail_buf[i] = 0u;
            }
            for (uint32_t pos = tail_start; pos < end_pos; ++pos) {
                const uint32_t t = pos - start_pos;
                const uint32_t tib = pos & 15u;
                noc0_read_sync(c.dram_noc0[t & 7u], qkv_rm + (t >> 3) * 3072u + 2048u, (uint32_t)(uintptr_t)kv_tmp,
                               1024u);
                noc0_read_sync(c.dram_noc0[t & 7u], k_idx_rm + (t >> 3) * 256u, (uint32_t)(uintptr_t)(kv_tmp + 512u),
                               256u);
                for (uint32_t i = 0u; i < 256u; ++i) {
                    tail_buf[tib * 256u + i] = kv_tmp[i];
                    tail_buf[4096u + tib * 256u + i] = kv_tmp[256u + i];
                }
                for (uint32_t i = 0u; i < 128u; ++i) {
                    tail_buf[8192u + tib * 128u + i] = kv_tmp[512u + i];
                }
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], tail_dram, (uint32_t)(uintptr_t)tail_buf, 20480u, 0u);
        }
    }

    // 5b: ALL 120 cores pack all full interior 16-token BFP8 blocks in parallel using 50/50 BRISC+NCRISC
    //     bit-exact SW RNE (faces 0..19 on BRISC, 20..39 on NCRISC -> 100% byte-identical to pack_bfp8_16tok_kv_idx!)
    //     with double-buffered async static-VC NOC1 writes (<= 2 in-flight, drained before sync_chip!).
    if (commit && full_blk_end > full_blk_begin) {
        auto *tail_buf = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x0000u); // 20,480 B: K[4096] + V[4096] + K_idx[2048] BF16
        auto *blk_out0 = (uint8_t *)(NC_PF_SCRATCH_ADDR + 0x6000u);  // 10,880 B (64B-aligned): ping-pong slot 0
        auto *blk_out1 = (uint8_t *)(NC_PF_SCRATCH_ADDR + 0x9000u);  // 10,880 B (64B-aligned): ping-pong slot 1
        auto *kv_ring = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0xC000u);  // 4 x 1,280 B = 5,120 B (4-in-flight pair!)
        const uint32_t n_full = full_blk_end - full_blk_begin;
        const uint32_t vc = rank & 3u;
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        uint32_t wr_tgt[2] = {wr_issued, wr_issued};
        uint32_t iter = 0u;
        for (uint32_t bi = rank; bi < n_full; bi += nc, ++iter) {
            const uint32_t blk = full_blk_begin + bi;
            const uint32_t pos0 = blk << 4;
            uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
            uint32_t iss = 0u, dn = 0u;
            uint32_t tgt[4]{};
            while (dn < 16u) {
                while (iss < 16u && (iss - dn) < 3u) {
                    const uint32_t t = (pos0 + iss) - start_pos;
                    const uint32_t sl = iss & 3u;
                    const uint32_t dst_kv = (uint32_t)(uintptr_t)(kv_ring + sl * 640u);
                    noc0_read_chunked(c.dram_noc0[t & 7u], qkv_rm + (t >> 3) * 3072u + 2048u, dst_kv, 1024u, sl * 2u,
                                      vc, rd_t);
                    noc0_read_chunked(c.dram_noc0[t & 7u], k_idx_rm + (t >> 3) * 256u, dst_kv + 1024u, 256u,
                                      sl * 2u + 1u, vc, rd_t);
                    tgt[sl] = rd_t;
                    ++iss;
                }
                const uint32_t ds = dn & 3u;
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt[ds]) < 0 || !noc_id_idle(kNoc0, ds * 2u) ||
                       !noc_id_idle(kNoc0, ds * 2u + 1u)) {
                }
                const auto *kv_s32 = (const uint32_t *)(kv_ring + ds * 640u);
                pf_copy_u32_x4((uint32_t *)(tail_buf + dn * 256u), kv_s32, 128u);
                pf_copy_u32_x4((uint32_t *)(tail_buf + 4096u + dn * 256u), kv_s32 + 128u, 128u);
                pf_copy_u32_x4((uint32_t *)(tail_buf + 8192u + dn * 128u), kv_s32 + 256u, 64u);
                ++dn;
            }
            const uint32_t p = iter & 1u;
            uint8_t *blk_out = p ? blk_out1 : blk_out0;
            if (iter >= 2u) {
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_tgt[p]) < 0) {
                }
            }
            FENCE();
            volatile NcPfNcriscMb &ncm = pf_ncrisc_mb();
            ncm.src_l1 = (uint32_t)(uintptr_t)tail_buf;
            ncm.dst_l1 = (uint32_t)(uintptr_t)blk_out;
            ncm.bs = 20u;
            ncm.rg = 40u;
            const uint32_t nc_seq = pf_ncrisc_issue(NC_PF_NC_OP_DSA_PACK_S5);
            pf_dsa_pack_s5_range(tail_buf, tail_buf + 4096u, tail_buf + 8192u, blk_out, 0u, 20u);
            pf_ncrisc_wait(nc_seq);
            FENCE();
            const uint32_t page_id = pt_row[blk >> 4];
            const uint32_t bip = blk & 15u;
            const uint32_t dst_addr =
                ld.state_primary_addr + page_id * ld.state_primary_stride + (bip >> 3) * NC_DSA_BLK_BYTES;
            gdp_noc1_write_chunked(c.dram_noc1[bip & 7u], dst_addr, (uint32_t)(uintptr_t)blk_out, NC_DSA_BLK_BYTES, vc,
                                   wr_issued);
            wr_tgt[p] = wr_issued;
        }
        gdp_noc1_drain(wr_issued);
    }
    sync_chip();
    nc_prof_add(rank, 18u, wall_clock() - td2);
    if (kv_only) {
        return;
    }

    // Step 6: 2-Pass Query-Tiled LoFi DSA_IDX_BMM + Core-0 NOC0 Mcast K_idx (>4K) + Exact bmax/bmin Pruning +
    //         HiFi2 BF16-P Dead-RG-Skipping DSA_MQA_FAST (norm_bf16=1)!
    uint32_t attn_o_cyc128_shard = 0u;
    {
        const uint32_t td_s6 = wall_clock();
        struct PfDsaTile {
            uint16_t t0;
            uint16_t n_tok;
        };

        // L1 layout inside X_ACT (384 KiB) + W_RING (208 KiB) + OUT_RING (64 KiB) + SCRATCH (396 KiB):
        // Note: pt_row lives at NC_PF_W_RING_ADDR + 0x2C000u (0x0DC000..0x0E4000, 32 KiB) — strictly untouched!
        constexpr uint32_t kKvRingL1 = NC_PF_W_RING_ADDR;               // 0x0B0000: 72 KiB (4x18K ring / MQA state)
        constexpr uint32_t kQTiledL1 = NC_PF_W_RING_ADDR + 0x12000u;    // 0x0C2000: 32 KiB (Q_idx <= 16K / MQA Q 32K)
        constexpr uint32_t kMqaOutL1 = NC_PF_W_RING_ADDR + 0x1A000u;    // 0x0CA000: 32 KiB (MQA out / kAuxL1+kBf16Tmp)
        constexpr uint32_t kAuxL1 = kMqaOutL1;                          // 0x0CA000:  4 KiB (16 tok w_idx, disjoint MQA)
        constexpr uint32_t kBf16TmpL1 = kMqaOutL1 + 0x01000u;           // 0x0CB000: 28 KiB (16 tok Q_idx+w_idx / nonpg)
        constexpr uint32_t kTilesL1 = NC_PF_W_RING_ADDR + 0x22000u;     // 0x0D2000:  8 KiB (up to 2,048 PfDsaTile)
        constexpr uint32_t kMqaFlushTmp = NC_PF_W_RING_ADDR + 0x24400u; // 0x0D4400:  4 KiB (2x2K async attn_o write)
        constexpr uint32_t kWsCtrL1 = NC_PF_W_RING_ADDR + 0x25800u;     // 0x0D5800:     64 B (16B-aligned atomic ctr)
        constexpr uint32_t kWsRetL1 = NC_PF_W_RING_ADDR + 0x25840u;     // 0x0D5840:     64 B (16B-aligned atomic ret)
        constexpr uint32_t kMcastDone = NC_PF_W_RING_ADDR + 0x25900u;   // 0x0D5900: 8 x 16 B = 128 B (reader flags)
        constexpr uint32_t kP1BsTmpL1 = NC_PF_W_RING_ADDR + 0x25A00u;   // 0x0D5A00: 26,112 B (Phase 1 survival bitset)
        constexpr uint32_t kMask16L1 = NC_PF_OUT_RING_ADDR;             // 0x0E4000: 64 KiB (union_blks + blk_to_u)
        constexpr uint32_t kScoresLoL1 = NC_PF_X_ACT_ADDR;              // 0x050000: 384 KiB (Mode 1 scores / MQA Kv1+Um)
        constexpr uint32_t kScoresHiL1 = NC_PF_SCRATCH_ADDR;            // 0x0F4000: 396 KiB (up to 0x157000)
        constexpr uint32_t kP1BsCapBytes = (NC_PF_W_RING_ADDR + 0x2C000u) - kP1BsTmpL1; // 26,112 B
        constexpr uint32_t kMaxTokBsBytes = (((((6144u * 16u + 31u) >> 5) + 1u) * 4u) + 63u) & ~63u; // 12,352 B (1.57M)
        static_assert(kMqaFlushTmp + 4096u <= kWsCtrL1, "kMqaFlushTmp overlaps kWsCtrL1");
        static_assert(kMcastDone + 128u <= kP1BsTmpL1, "kMcastDone overlaps kP1BsTmpL1");
        static_assert(kMaxTokBsBytes * 2u <= kP1BsCapBytes, "kP1BsTmpL1 double-buffer overflows pt_row at 6,144 pages");
        static_assert(kPfScrOBlk == kPfScrABlk + kPfScrABlkBytes, "kPfScrABlk and kPfScrOBlk must be contiguous");
        static_assert(kPfScrABlkBytes + kPfScrOBlkBytes >= kPfMaxSlots * kMaxTokBsBytes,
                      "kPfScrABlk+kPfScrOBlk too small for 6,144-page survival bitsets");
        static_assert(0x4000u + 16u * 64u <= 0x7000u, "load_tile_q_w_idx overflows kBf16TmpL1");

        const bool has_lead_partial = ((start_pos & 15u) != 0u);
        const uint32_t start_blk = start_pos >> 4;
        const uint32_t vc = rank & 3u;
        const bool long_ctx = (end_pos > 4096u); // > 256 blks -> Mode 2 (2-pass + Core-0 NOC0 mcast of K_idx!)

        auto load_nonpaged_kidx_bf16 = [&](uint32_t blk, uint32_t max_nav, uint16_t *dst_faces) {
            auto *tmp = (uint16_t *)kBf16TmpL1;
            const uint32_t j0 = blk << 4;
            const uint32_t cnt = (j0 + 16u <= max_nav) ? 16u : (max_nav - j0);
            if (has_lead_partial && blk == start_blk) {
                noc0_read_sync(c.dram_noc0[0], lead_tail_dram + 16384u, kBf16TmpL1, 4096u);
            } else {
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    tmp[i] = 0u;
                }
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t tt = (j0 + k) - start_pos;
                    noc0_read_sync(c.dram_noc0[tt & 7u], k_idx_rm + (tt >> 3) * 256u,
                                   (uint32_t)(uintptr_t)(tmp + k * 128u), 256u);
                }
            }
            nc_dsa_util::repack_bf16_16row_to_faces(tmp, 128u, dst_faces);
        };

        auto load_nonpaged_kv_bf16 = [&](uint32_t blk, uint32_t max_nav, uint16_t *dst_k_faces, uint16_t *dst_v_faces,
                                         uint32_t tmp_l1) {
            auto *tmp = (uint16_t *)tmp_l1;
            const uint32_t j0 = blk << 4;
            const uint32_t cnt = (j0 + 16u <= max_nav) ? 16u : (max_nav - j0);
            if (has_lead_partial && blk == start_blk) {
                noc0_read_sync(c.dram_noc0[0], lead_tail_dram, tmp_l1, 16384u);
            } else {
                for (uint32_t i = 0u; i < 8192u; ++i) {
                    tmp[i] = 0u;
                }
                auto *kv1 = (uint16_t *)(tmp_l1 + 16384u); // 1,024 B
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t tt = (j0 + k) - start_pos;
                    noc0_read_sync(c.dram_noc0[tt & 7u], qkv_rm + (tt >> 3) * 3072u + 2048u, (uint32_t)(uintptr_t)kv1,
                                   1024u);
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        tmp[k * 256u + d] = kv1[d];
                        tmp[4096u + k * 256u + d] = kv1[256u + d];
                    }
                }
            }
            nc_dsa_util::repack_bf16_16row_to_faces(tmp, 256u, dst_k_faces);
            nc_dsa_util::repack_bf16_16row_to_faces(tmp + 4096u, 256u, dst_v_faces);
        };

        // Helper: load Q_idx[n_tok*4, 128] + w_idx for 75u (Head-Major Q_75 + packed W_75) and/or 52u!
        auto load_tile_q_w_idx = [&](uint32_t t0, uint32_t n_tok, uint32_t n_grp, uint32_t q_dst_l1, uint32_t w_dst_l1,
                                     uint32_t tmp_l1, bool use_75 = false, uint32_t q52_dst_l1 = 0u,
                                     uint32_t w75_dst_l1 = 0u) {
            auto *qi_rm = (uint16_t *)tmp_l1;                 // n_tok x 1,024 B
            auto *wi_tmp = (float *)(tmp_l1 + n_tok * 1024u); // n_tok x 64 B
            uint32_t rd_q = PHYS_RD32(kNoc0RdResp);
            for (uint32_t q0 = 0u; q0 < n_tok; q0 += 3u) {
                const uint32_t q1 = (q0 + 3u <= n_tok) ? (q0 + 3u) : n_tok;
                for (uint32_t q = q0; q < q1; ++q) {
                    const uint32_t tt = t0 + q;
                    noc0_read_chunked(c.dram_noc0[tt & 7u], q_idx_rm + (tt >> 3) * 1024u,
                                      (uint32_t)(uintptr_t)(qi_rm + q * 512u), 1024u, 8u, vc, rd_q);
                    noc0_read_chunked(c.dram_noc0[tt & 7u], w_idx_rm + (tt >> 3) * 64u,
                                      (uint32_t)(uintptr_t)(wi_tmp + q * 16u), 64u, 8u, vc, rd_q);
                }
                gdp_noc0_drain(rd_q);
            }
            if (!use_75 || q52_dst_l1 != 0u) {
                auto *wi_bcast = (float *)w_dst_l1; // n_grp x 512 B (52u interleaved W)
                const uint32_t wi_words = n_grp * 8u * 16u;
                for (uint32_t i = 0u; i < wi_words; ++i) {
                    wi_bcast[i] = 0.0f;
                }
                for (uint32_t q = 0u; q < n_tok; ++q) {
                    const float *wq = wi_tmp + q * 16u;
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const float wh = wq[h];
                        float *wr = wi_bcast + (q * 4u + h) * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            wr[k] = wh;
                        }
                    }
                }
            }
            if (use_75) {
                pf_pack_w_idx75(wi_tmp, n_tok, n_grp, (float *)((w75_dst_l1 != 0u) ? w75_dst_l1 : w_dst_l1));
                pf_tile_q_idx75_bf16(qi_rm, n_tok, n_grp, (uint16_t *)q_dst_l1);
                if (q52_dst_l1 != 0u) {
                    pf_tile_q_idx_bmm(qi_rm, n_tok, n_grp, (uint16_t *)q52_dst_l1);
                }
            } else {
                pf_tile_q_idx_bmm(qi_rm, n_tok, n_grp, (uint16_t *)q_dst_l1);
            }
            FENCE();
        };

        // Helper: stream an arbitrary list of blocks through DSA_IDX_BMM (ring_mode=1, scores-only, mixed=1)!
        // If blk_list == nullptr, streams contiguous [b_beg .. b_beg + b_cnt - 1].
        auto run_idx_bmm_ring = [&](const uint32_t *blk_list, uint32_t b_beg, uint32_t b_cnt, uint32_t self_blk,
                                    uint32_t max_nav, uint32_t n_grp, uint32_t scores_l1, uint32_t q_l1 = 0u) {
            if (b_cnt == 0u) {
                return;
            }
            const uint32_t n_packs = (n_grp + 1u) >> 1;
            volatile NcPfMixerDesc &d = mixer_op_desc();
            d.mode = 1u | 2u | 8u; // ring_mode=1, scores-only, mixed_fmt=1
            d.p0 = b_cnt;
            d.p1 = n_grp;
            d.p2 = 4096u;
            d.p3 = n_packs * 256u;
            d.addr0 = (q_l1 != 0u) ? q_l1 : kQTiledL1;
            d.addr1 = kKvRingL1;
            d.addr2 = scores_l1;
            d.addr3 = 0u;
            d.addr4 = kAuxL1;
            d.addr5 = 0u;
            uint32_t s0, s1, s2;
            pf_launch_mixer_op(NC_PF_TRISC_DSA_IDX_BMM, s0, s1, s2);

            uint32_t issued = 0u, landed = 0u;
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            uint32_t rd_tgt[4]{};
            while (landed < b_cnt) {
                while (issued < b_cnt && (issued - landed) < 3u && (issued - d.w_free) < 4u) {
                    const uint32_t blk = blk_list ? uint32_t(blk_list[issued]) : (b_beg + issued);
                    const uint32_t slot = issued & 3u;
                    const uint32_t saddr = kKvRingL1 + slot * 4096u;
                    const bool is_paged = (blk < self_blk) && (commit || blk < start_blk);
                    if (is_paged) {
                        d.slot_flags[slot] = 0u;
                        const uint32_t page_id = pt_row[blk >> 4];
                        const uint32_t bip = blk & 15u;
                        const uint32_t addr = ld.state_primary_addr + page_id * ld.state_primary_stride +
                                              (bip >> 3) * NC_DSA_BLK_BYTES + 8704u;
                        noc0_read_chunked(c.dram_noc0[bip & 7u], addr, saddr, 2176u, slot, vc, rd_issued);
                        rd_tgt[slot] = rd_issued;
                        ++issued;
                    } else {
                        while (landed < issued) {
                            const uint32_t ls = landed & 3u;
                            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[ls]) >= 0 && noc_id_idle(kNoc0, ls)) {
                                ++landed;
                                d.w_ready = landed;
                                FENCE();
                            }
                        }
                        load_nonpaged_kidx_bf16(blk, max_nav, (uint16_t *)saddr);
                        rd_issued = PHYS_RD32(kNoc0RdResp);
                        d.slot_flags[slot] = 1u;
                        FENCE();
                        ++issued;
                        ++landed;
                        d.w_ready = landed;
                        FENCE();
                    }
                }
                while (landed < issued) {
                    const uint32_t ls = landed & 3u;
                    if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[ls]) < 0 || !noc_id_idle(kNoc0, ls)) {
                        break;
                    }
                    ++landed;
                    d.w_ready = landed;
                    FENCE();
                }
            }
            pf_wait_mixer_op(s0, s1, s2);
            FENCE();
        };

        // Shared-KV Single-Unpack G=16 Batched Sparse MQA (NC_PF_TRISC_DSA_MQA_G16 = 76u, B_kv = 24 double-buffered!)
        // 1x K unpack + 1x V unpack across ALL g_nt <= 16 queries, 1x O rescale/batch, ZERO BRISC FP32 mask expansion!
        constexpr uint32_t kMqaBkv = 24u;
        constexpr uint32_t kMqaBndBkv = 8u;                             // 8 x 16,384 B = 128 KiB <= kMqaKvBuf0 (208K)
        constexpr uint32_t kMqaUnionBlks = kMask16L1;                   // 0x0E4000: 16,384 x 2 B = 32 KiB
        constexpr uint32_t kMqaBlkToU = kMask16L1 + 0x8000u;            // 0x0EC000: 16,384 x 2 B = 32 KiB
        constexpr uint32_t kMqaStateAll = kKvRingL1;                    // 0x0B0000: O[64K] + m[4K] + l[4K] = 73,728 B
        constexpr uint32_t kMqaQAll = kQTiledL1;                        // 0x0C2000: Q[16][64][16] BF16 <= 32 KiB
        constexpr uint32_t kMqaKvBuf1 = kScoresLoL1;                    // 0x050000: 24 x 8,704 B = 208,896 B (0x33000)
        constexpr uint32_t kMqaUm16 = kScoresLoL1 + 0x33000u;           // 0x083000..0x0B0000: 180 KiB (0x2D000)
        constexpr uint32_t kMqaUm16Bytes = 0x2D000u;
        constexpr uint32_t kMqaUm16U8Bytes = 0x25000u;                  // 0x083000..0x0A8000: 148 KiB (9,472 blks @ G=8!)
        constexpr uint32_t kMqaQ1 = kMqaUm16 + kMqaUm16U8Bytes;         // 0x0A8000..0x0B0000:  32 KiB (Ulysses hp=1 Q!)
        constexpr uint32_t kMqaKvBuf0 = kScoresHiL1 + 0x00000u;         // 0x0F4000: 24 x 8,704 B = 208,896 B (0x33000)
        constexpr uint32_t kMqaSbuf = kScoresHiL1 + 0x33000u;           // 0x127000: 24 x 4,096 B = 98,304 B (0x18000)
        constexpr uint32_t kMqaUmBatch0 = kScoresHiL1 + 0x4B000u;       // 0x13F000: 24 x 32 B = 768 B (<= 1 KiB)
        constexpr uint32_t kMqaUmBatch1 = kScoresHiL1 + 0x4B400u;       // 0x13F400: 24 x 32 B = 768 B (<= 1 KiB)
        constexpr uint32_t kMqaTailSave = kScoresHiL1 + 0x4B800u;       // 0x13F800..0x155200: 88.5 KiB (>= 8 x 8 KiB)
        constexpr uint32_t kMqaState1 = kMqaTailSave;                   // 0x13F800..0x151800:  72 KiB (Ulysses hp=1 State!)
        constexpr uint32_t kMqaBlkUsed = kScoresHiL1 + 0x61200u;        // 0x155200..0x155A00: 2 KiB (<= 16,384 blks)
        static_assert(kMqaStateAll + 73728u <= kMqaQAll, "kMqaStateAll overlaps kMqaQAll");
        static_assert(kMqaQAll + 32768u <= kMqaOutL1, "kMqaQAll overlaps kMqaOutL1");
        static_assert(kMqaUm16 + kMqaUm16Bytes <= NC_PF_X_ACT_ADDR + 393216u, "kMqaUm16 overflows kScoresLoL1");
        static_assert(kMqaQ1 + 32768u <= NC_PF_X_ACT_ADDR + 393216u, "kMqaQ1 overflows kScoresLoL1");
        static_assert(kMqaUmBatch1 + 1024u <= kMqaTailSave, "kMqaUmBatch1 overlaps kMqaTailSave");
        static_assert(kMqaState1 + 73728u <= kMqaBlkUsed, "kMqaState1 overlaps kMqaBlkUsed");
        static_assert(kMqaBlkUsed + 2048u <= 0x157000u, "kMqa layout overflows kScoresHiL1");

        auto flush_g16_out = [&](uint32_t g_t0, uint32_t g_nt,
                                 uint32_t n_rg) __attribute__((noinline)) {
            const auto *out32 = (const uint32_t *)kMqaOutL1;
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            uint32_t wr_tgt[2] = {wr_issued, wr_issued};
            for (uint32_t q = 0u; q < g_nt; ++q) {
                const uint32_t sl = q & 1u;
                if (q >= 2u) {
                    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_tgt[sl]) < 0) {
                    }
                }
                const uint32_t obf_l1 = kMqaFlushTmp + sl * 2048u;
                auto *obf32 = (uint32_t *)obf_l1;
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const uint32_t r = q * 4u + h;
                    uint32_t *hd = obf32 + h * 128u;
                    for (uint32_t f = 0u; f < 16u; ++f) {
                        pf_copy_u32_x4(hd + f * 8u, out32 + (f * n_rg * 8u + r) * 8u, 8u);
                    }
                }
                FENCE();
                const uint32_t tt = g_t0 + q;
                gdp_noc1_write_chunked(c.dram_noc1[tt & 7u], attn_o_rm + (tt >> 3) * 2048u, obf_l1, 2048u, vc,
                                       wr_issued);
                wr_tgt[sl] = wr_issued;
            }
            gdp_noc1_drain(wr_issued);
        };

        // Ulysses SP=4 G=8 (2x8Q) direct-shard output flush:
        //   - Local chip shard (p == c.chip_rank) writes directly into final attn_o_rm + r * qo_ch_shard (zero copy!)
        //   - Remote peer shards (p != c.chip_rank) write into o_send_dram + p * qo_ch_shard for O RS-as-AllToAll!
        auto flush_g8_out = [&](uint32_t tl0, uint32_t g_nt, uint32_t n_rg, uint32_t hp, uint32_t o_send_dram,
                                uint32_t qo_ch_shard) __attribute__((noinline, optimize("Os"))) {
            const auto *out32 = (const uint32_t *)kMqaOutL1;
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            uint32_t wr_tgt[2] = {wr_issued, wr_issued};
            uint32_t w_idx = 0u;
            for (uint32_t q = 0u; q < g_nt; ++q) {
                const uint32_t tl = tl0 + q;
                const uint32_t ch = tl & 7u;
                const uint32_t slot_off = (tl >> 3) * 2048u;
                for (uint32_t hb = 0u; hb < 2u; ++hb) {
                    const uint32_t sl = w_idx & 1u;
                    if (w_idx >= 2u) {
                        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_tgt[sl]) < 0) {
                        }
                    }
                    const uint32_t obf_l1 = kMqaFlushTmp + sl * 2048u;
                    auto *obf32 = (uint32_t *)obf_l1;
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const uint32_t r = q * 8u + hb * 4u + h;
                        uint32_t *hd = obf32 + h * 128u;
                        for (uint32_t f = 0u; f < 16u; ++f) {
                            pf_copy_u32_x4(hd + f * 8u, out32 + (f * n_rg * 8u + r) * 8u, 8u);
                        }
                    }
                    FENCE();
                    const uint32_t p = hp * 2u + hb;
                    const uint32_t dst_addr =
                        ((p == c.chip_rank) ? attn_o_rm : o_send_dram) + p * qo_ch_shard + slot_off;
                    gdp_noc1_write_chunked(c.dram_noc1[ch], dst_addr, obf_l1, 2048u, vc, wr_issued);
                    wr_tgt[sl] = wr_issued;
                    ++w_idx;
                }
            }
            gdp_noc1_drain(wr_issued);
        };

        auto run_mqa_group = [&](uint32_t g_t0, uint32_t g_nt, uint32_t n_union, const void *union_blks,
                                 const uint16_t *um16, uint32_t partial_dram_ch = 8u,
                                 uint32_t partial_dram_addr = 0u, bool ublk_u32 = false, bool u8_mode = false,
                                 uint32_t u8_tl0 = 0u, uint32_t q_all_dram = 0u, uint32_t o_send_dram = 0u,
                                 uint32_t qo_ch_shard = 0u, uint32_t partial_dram_ch1 = 8u,
                                 uint32_t partial_dram_addr1 = 0u)
            __attribute__((noinline, optimize("Os,no-tree-loop-distribute-patterns"))) {
            auto get_ublk = [&](uint32_t idx) -> uint32_t {
                return ublk_u32 ? ((const uint32_t *)union_blks)[idx] : uint32_t(((const uint16_t *)union_blks)[idx]);
            };
            const bool save_partial = (partial_dram_addr != 0u);
            if (g_nt == 0u || (!save_partial && n_union == 0u)) {
                return;
            }
            const bool prof_mqa = (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0));
            const uint32_t t_setup0 = prof_mqa ? wall_clock() : 0u;
            const uint32_t g_nt_eff = u8_mode ? (g_nt << 1) : g_nt;
            const uint32_t n_rg = (g_nt_eff + 1u) >> 1;
            const uint32_t n_hp = u8_mode ? 2u : 1u;
            const uint32_t tl0 = u8_tl0;
            uint32_t rg_inited = 0u;
            if (n_union > 0u) {
                const uint32_t self_blk = (start_pos + g_t0) >> 4;
                const uint32_t paged_end = commit ? self_blk : start_blk;
                uint32_t n_paged = 0u;
                while (n_paged < n_union && get_ublk(n_paged) < paged_end) {
                    ++n_paged;
                }
                const uint32_t n_bnd = n_union - n_paged;
                const uint32_t n_bnd_batches = (n_bnd + kMqaBndBkv - 1u) / kMqaBndBkv;
                const uint32_t g_max_nav = start_pos + g_t0 + g_nt;

                // Pipelined Q DRAM loader (up to 6 in-flight reads into kMqaOutL1, overlapped with bucket setup!)
                // For u8_mode: loads hp=0 (heads 0..7) here, then hp=1 (heads 8..15) after Q0 tiling!
                auto *q_rm = (uint16_t *)kMqaOutL1;
                const uint32_t q_total = u8_mode ? (g_nt << 1) : g_nt;
                uint32_t q_issued = 0u, q_landed = 0u;
                uint32_t q_rd_cur = PHYS_RD32(kNoc0RdResp);
                uint32_t q_rd_tgt[8]{};
                auto pump_q = [&](bool drain_all) {
                    while (q_landed < q_issued) {
                        const uint32_t ls = q_landed & 7u;
                        if ((int32_t)(PHYS_RD32(kNoc0RdResp) - q_rd_tgt[ls]) >= 0 && noc_id_idle(kNoc0, 8u + ls)) {
                            ++q_landed;
                        } else if (drain_all) {
                            continue;
                        } else {
                            break;
                        }
                    }
                    while (q_issued < q_total && (q_issued - q_landed) < 6u) {
                        const uint32_t slot = q_issued & 7u;
                        if (u8_mode) {
                            const uint32_t tl = tl0 + (q_issued >> 1);
                            const uint32_t hb = q_issued & 1u;
                            noc0_read_chunked(c.dram_noc0[tl & 7u], q_all_dram + hb * qo_ch_shard + (tl >> 3) * 2048u,
                                              (uint32_t)(uintptr_t)(q_rm + q_issued * 1024u), 2048u, 8u + slot, vc,
                                              q_rd_cur);
                        } else {
                            const uint32_t tt = g_t0 + q_issued;
                            noc0_read_chunked(c.dram_noc0[tt & 7u], qkv_rm + (tt >> 3) * 3072u,
                                              (uint32_t)(uintptr_t)(q_rm + q_issued * 1024u), 2048u, 8u + slot, vc,
                                              q_rd_cur);
                        }
                        q_rd_tgt[slot] = q_rd_cur;
                        ++q_issued;
                    }
                };
                auto load_u8_q1_rm = [&]() {
                    uint32_t iss = 0u, lnd = 0u;
                    uint32_t rc = PHYS_RD32(kNoc0RdResp);
                    uint32_t rt[8]{};
                    while (lnd < q_total) {
                        while (lnd < iss) {
                            const uint32_t ls = lnd & 7u;
                            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rt[ls]) >= 0 && noc_id_idle(kNoc0, 8u + ls)) {
                                ++lnd;
                            } else {
                                break;
                            }
                        }
                        while (iss < q_total && (iss - lnd) < 6u) {
                            const uint32_t sl = iss & 7u;
                            const uint32_t tl = tl0 + (iss >> 1);
                            const uint32_t p = 2u + (iss & 1u);
                            noc0_read_chunked(c.dram_noc0[tl & 7u], q_all_dram + p * qo_ch_shard + (tl >> 3) * 2048u,
                                              (uint32_t)(uintptr_t)(q_rm + iss * 1024u), 2048u, 8u + sl, vc, rc);
                            rt[sl] = rc;
                            ++iss;
                        }
                    }
                    FENCE();
                };
                pump_q(false); // Kick off Q[0..5] IMMEDIATELY before any CPU setup!

                auto pack_um16_row = [&](const uint16_t *src, uint16_t *row) {
                    if (u8_mode) {
                        for (uint32_t q = 0u; q < g_nt; ++q) {
                            const uint16_t m = src[q];
                            row[q * 2u + 0u] = m;
                            row[q * 2u + 1u] = m;
                        }
                        for (uint32_t q = g_nt << 1; q < 16u; ++q) {
                            row[q] = 0u;
                        }
                    } else if (g_nt == 16u) {
                        pf_copy_u32_x4((uint32_t *)row, (const uint32_t *)src, 8u);
                    } else {
                        for (uint32_t q = 0u; q < g_nt; ++q) {
                            row[q] = src[q];
                        }
                        for (uint32_t q = g_nt; q < 16u; ++q) {
                            row[q] = 0u;
                        }
                    }
                };
                auto pack_um16_ord = [&](const uint16_t *u_ord, uint32_t ord_off, uint32_t cnt, uint32_t dst_l1) {
                    auto *dst = (uint16_t *)dst_l1;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t u = uint32_t(u_ord[ord_off + i]);
                        pack_um16_row(um16 + u * g_nt, dst + i * 16u);
                    }
                    FENCE();
                };
                auto pack_um16_batch = [&](uint32_t u0, uint32_t cnt, uint32_t dst_l1) {
                    auto *dst = (uint16_t *)dst_l1;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        pack_um16_row(um16 + (u0 + i) * g_nt, dst + i * 16u);
                    }
                    FENCE();
                };

                bool flushed = false;
                bool q_tiled = false;

            // Phase 1: Sparsity-bucketed double-buffered B_kv=24 paged BFP8 batches!
            // Partition u=0..n_paged-1 into 7 buckets: solo[0..3] (4x faster), pair_lo/hi (2x faster), shared!
            // 1-pass branchless uint32_t classify_u overlapped with Q reads, then Batch 0 KV overlapped with Q tiling!
            if (n_paged > 0u) {
                static constexpr uint8_t kBkRg0[7] = {0u, 2u, 4u, 6u, 0u, 4u, 0u};
                static constexpr uint8_t kBkNrg[7] = {2u, 2u, 2u, 2u, 4u, 4u, 8u};
                static constexpr uint8_t kStToBk[16] = {
                    6u, 0u, 1u, 4u, 2u, 6u, 6u, 6u, 3u, 6u, 6u, 6u, 5u, 6u, 6u, 6u,
                };
                auto *u_bk = (uint8_t *)kMqaKvBuf1; // 209 KiB completely free until bi==0 prefetch begins!
                uint32_t bk_cnt[7] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
                if (u8_mode && g_nt == 8u) {
                    const auto *um32 = (const uint32_t *)um16;
                    for (uint32_t u = 0u; u < n_paged; ++u) {
                        const uint32_t *w = um32 + u * 4u;
                        const uint32_t st = ((w[0] != 0u) ? 1u : 0u) | ((w[1] != 0u) ? 2u : 0u) |
                                            ((w[2] != 0u) ? 4u : 0u) | ((w[3] != 0u) ? 8u : 0u);
                        const uint32_t bk = uint32_t(kStToBk[st]);
                        u_bk[u] = uint8_t(bk);
                        ++bk_cnt[bk];
                    }
                } else if (!u8_mode && g_nt == 16u) {
                    const auto *um32 = (const uint32_t *)um16;
                    for (uint32_t u = 0u; u < n_paged; ++u) {
                        const uint32_t *w = um32 + u * 8u;
                        const uint32_t st = (((w[0] | w[1]) != 0u) ? 1u : 0u) | (((w[2] | w[3]) != 0u) ? 2u : 0u) |
                                            (((w[4] | w[5]) != 0u) ? 4u : 0u) | (((w[6] | w[7]) != 0u) ? 8u : 0u);
                        const uint32_t bk = uint32_t(kStToBk[st]);
                        u_bk[u] = uint8_t(bk);
                        ++bk_cnt[bk];
                    }
                } else {
                    const uint32_t q_sh = u8_mode ? 1u : 2u;
                    for (uint32_t u = 0u; u < n_paged; ++u) {
                        const uint16_t *mr = um16 + u * g_nt;
                        uint32_t st = 0u;
                        for (uint32_t q = 0u; q < g_nt; ++q) {
                            if (mr[q] != 0u) {
                                st |= (1u << (q >> q_sh));
                            }
                        }
                        const uint32_t bk = uint32_t(kStToBk[st]);
                        u_bk[u] = uint8_t(bk);
                        ++bk_cnt[bk];
                    }
                }
                pump_q(false); // Keep Q reads flowing while folding buckets & writing u_ord!

                // Fold tiny sub-buckets (< 4 blks) into their parent bucket (solo -> pair -> shared)
                // so we never pay a full state load/save launch for 1..3 blocks (0 overhead at pos=0!).
                uint8_t bk_map[7];
                for (uint32_t i = 0u; i < 7u; ++i) {
                    bk_map[i] = uint8_t(i);
                }
                if (bk_cnt[0] < 4u) {
                    bk_cnt[4] += bk_cnt[0];
                    bk_cnt[0] = 0u;
                    bk_map[0] = 4u;
                }
                if (bk_cnt[1] < 4u) {
                    bk_cnt[4] += bk_cnt[1];
                    bk_cnt[1] = 0u;
                    bk_map[1] = 4u;
                }
                if (bk_cnt[2] < 4u) {
                    bk_cnt[5] += bk_cnt[2];
                    bk_cnt[2] = 0u;
                    bk_map[2] = 5u;
                }
                if (bk_cnt[3] < 4u) {
                    bk_cnt[5] += bk_cnt[3];
                    bk_cnt[3] = 0u;
                    bk_map[3] = 5u;
                }
                if (bk_cnt[4] < 4u) {
                    bk_cnt[6] += bk_cnt[4];
                    bk_cnt[4] = 0u;
                    for (uint32_t i = 0u; i < 5u; ++i) {
                        if (bk_map[i] == 4u) {
                            bk_map[i] = 6u;
                        }
                    }
                }
                if (bk_cnt[5] < 4u) {
                    bk_cnt[6] += bk_cnt[5];
                    bk_cnt[5] = 0u;
                    for (uint32_t i = 0u; i < 6u; ++i) {
                        if (bk_map[i] == 5u) {
                            bk_map[i] = 6u;
                        }
                    }
                }
                uint32_t bk_off[7];
                uint32_t bk_cur[7];
                uint32_t acc = 0u;
                for (uint32_t bk = 0u; bk < 7u; ++bk) {
                    bk_off[bk] = acc;
                    bk_cur[bk] = acc;
                    acc += bk_cnt[bk];
                }
                auto *u_ord = (uint16_t *)kMqaBlkToU; // 32 KiB free inside run_mqa_group!
                for (uint32_t u = 0u; u < n_paged; ++u) {
                    u_ord[bk_cur[bk_map[u_bk[u]]]++] = uint16_t(u);
                }

                struct PagedBatch {
                    uint32_t ord_off;
                    uint32_t cnt;
                    uint32_t rg0;
                    uint32_t nrg_sub;
                };
                uint32_t st_bk = 0u, st_off = 0u;
                auto next_paged_batch = [&](PagedBatch &out) -> bool {
                    while (st_bk < 7u && st_off >= bk_cnt[st_bk]) {
                        ++st_bk;
                        st_off = 0u;
                    }
                    if (st_bk >= 7u) {
                        return false;
                    }
                    const uint32_t rem = bk_cnt[st_bk] - st_off;
                    const uint32_t cnt = (rem < kMqaBkv) ? rem : kMqaBkv;
                    const uint32_t rg0 = uint32_t(kBkRg0[st_bk]);
                    const uint32_t rem_rg = n_rg - rg0;
                    const uint32_t nrg_sub = (uint32_t(kBkNrg[st_bk]) < rem_rg) ? uint32_t(kBkNrg[st_bk]) : rem_rg;
                    out = {bk_off[st_bk] + st_off, cnt, rg0, nrg_sub};
                    st_off += cnt;
                    return true;
                };

                PagedBatch cur{}, nxt{};
                bool has_cur = next_paged_batch(cur);
                bool has_nxt = has_cur ? next_paged_batch(nxt) : false;

                // Drain remaining Q0 reads, then OVERLAP Batch 0 KV DRAM reads with Q tiling + um16 packing!
                while (q_landed < q_total) {
                    pump_q(true);
                }
                if (has_cur) {
                    if (u8_mode) {
                        pf_tile_q_kouter_bf16(q_rm, g_nt * 8u, 256u, n_rg, (uint16_t *)kMqaQAll);
                        load_u8_q1_rm();
                    }
                    uint32_t b0_issued = 0u, b0_landed = 0u;
                    uint32_t b0_rd_cur = PHYS_RD32(kNoc0RdResp);
                    uint32_t b0_rd_tgt[8]{};
                    auto pump_b0 = [&](bool drain_all) {
                        while (b0_landed < b0_issued) {
                            const uint32_t ls = b0_landed & 7u;
                            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - b0_rd_tgt[ls]) >= 0 && noc_id_idle(kNoc0, ls)) {
                                ++b0_landed;
                            } else if (drain_all) {
                                continue;
                            } else {
                                break;
                            }
                        }
                        while (b0_issued < cur.cnt && (b0_issued - b0_landed) < 6u) {
                            const uint32_t slot = b0_issued & 7u;
                            const uint32_t blk = get_ublk(u_ord[cur.ord_off + b0_issued]);
                            const uint32_t page_id = pt_row[blk >> 4];
                            const uint32_t bip = blk & 15u;
                            const uint32_t addr = ld.state_primary_addr + page_id * ld.state_primary_stride +
                                                  (bip >> 3) * NC_DSA_BLK_BYTES;
                            noc0_read_chunked(c.dram_noc0[bip & 7u], addr, kMqaKvBuf0 + b0_issued * 8704u, 8704u, slot,
                                              vc, b0_rd_cur);
                            b0_rd_tgt[slot] = b0_rd_cur;
                            ++b0_issued;
                        }
                    };
                    pump_b0(false); // Issue first 6 KV blocks BEFORE tiling Q(1)!
                    if (u8_mode) {
                        pf_tile_q_kouter_bf16(q_rm, g_nt * 8u, 256u, n_rg, (uint16_t *)kMqaQ1);
                    } else {
                        pf_tile_q_kouter_bf16(q_rm, g_nt * 4u, 256u, n_rg, (uint16_t *)kMqaQAll);
                    }
                    q_tiled = true;
                    pump_b0(false); // Refill KV pipeline while packing um16!
                    pack_um16_ord(u_ord, cur.ord_off, cur.cnt, kMqaUmBatch0);
                    while (b0_landed < cur.cnt) {
                        pump_b0(true);
                    }
                    FENCE();
                }
                if (prof_mqa) {
                    pf_detail_prof().mqa_cyc_setup += uint64_t(wall_clock() - t_setup0);
                }

                uint32_t bi = 0u;
                while (has_cur) {
                    const uint32_t kv_cur = (bi & 1u) ? kMqaKvBuf1 : kMqaKvBuf0;
                    const uint32_t kv_nxt = (bi & 1u) ? kMqaKvBuf0 : kMqaKvBuf1;
                    const uint32_t um_cur = (bi & 1u) ? kMqaUmBatch1 : kMqaUmBatch0;
                    const uint32_t um_nxt = (bi & 1u) ? kMqaUmBatch0 : kMqaUmBatch1;
                    const uint32_t np_cnt = has_nxt ? nxt.cnt : 0u;
                    const bool is_final_all =
                        (!save_partial && !has_nxt && n_bnd_batches == 0u && cur.rg0 == 0u && cur.nrg_sub == n_rg);

                    uint32_t pf_issued = 0u, pf_landed = 0u;
                    uint32_t pf_rd_cur = PHYS_RD32(kNoc0RdResp);
                    uint32_t pf_rd_tgt[8]{};
                    auto pump_pf = [&](bool drain_all) {
                        while (pf_landed < pf_issued) {
                            const uint32_t ls = pf_landed & 7u;
                            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - pf_rd_tgt[ls]) >= 0 && noc_id_idle(kNoc0, ls)) {
                                ++pf_landed;
                            } else if (drain_all) {
                                continue;
                            } else {
                                break;
                            }
                        }
                        while (pf_issued < np_cnt && (pf_issued - pf_landed) < 6u) {
                            const uint32_t slot = pf_issued & 7u;
                            const uint32_t blk = get_ublk(u_ord[nxt.ord_off + pf_issued]);
                            const uint32_t page_id = pt_row[blk >> 4];
                            const uint32_t bip = blk & 15u;
                            const uint32_t addr = ld.state_primary_addr + page_id * ld.state_primary_stride +
                                                  (bip >> 3) * NC_DSA_BLK_BYTES;
                            noc0_read_chunked(c.dram_noc0[bip & 7u], addr, kv_nxt + pf_issued * 8704u, 8704u, slot, vc,
                                              pf_rd_cur);
                            pf_rd_tgt[slot] = pf_rd_cur;
                            ++pf_issued;
                        }
                    };
                    if (np_cnt > 0u) {
                        pump_pf(false);
                    }

                    for (uint32_t hp = 0u; hp < n_hp; ++hp) {
                        uint32_t s0 = 0u, s1 = 0u, s2 = 0u, op_seq = 0u;
                        const uint32_t t_tw0 = prof_mqa ? wall_clock() : 0u;
                        {
                            volatile NcPfMixerDesc &d = mixer_op_desc();
                            d.mode = (is_final_all ? 1u : 4u) | 32u | (prof_mqa ? 64u : 0u) | (rg_inited << 8);
                            d.p0 = cur.cnt;
                            d.p1 = cur.nrg_sub | (n_rg << 8) | (cur.rg0 << 16);
                            d.p2 = 8704u;
                            d.p3 = g_nt_eff;
                            d.addr0 = (hp == 0u) ? kMqaQAll : kMqaQ1;
                            d.addr1 = kv_cur;
                            d.addr2 = kMqaOutL1;
                            d.addr3 = (hp == 0u) ? kMqaStateAll : kMqaState1;
                            d.addr4 = kMqaSbuf;
                            d.addr5 = um_cur;
                            pf_launch_mixer_op(NC_PF_TRISC_DSA_MQA_G16, s0, s1, s2);
                            op_seq = d.op;
                        }

                        if (hp == 0u && has_nxt) {
                            pack_um16_ord(u_ord, nxt.ord_off, nxt.cnt, um_nxt);
                        }
                        {
                            volatile NcPfMixerDesc &d = mixer_op_desc();
                            while (d.out_ready != op_seq) {
                                if (pf_landed < np_cnt) {
                                    pump_pf(false);
                                }
                                FENCE();
                            }
                        }
                        pf_wait_mixer_op(s0, s1, s2);
                        FENCE();
                        if (prof_mqa) {
                            const uint32_t t_tw1 = wall_clock();
                            pf_detail_prof().mqa_cyc_trisc_wait += uint64_t(t_tw1 - t_tw0);
                            pf_detail_prof().mqa_cyc_t1_s1 +=
                                uint64_t(*(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F0u));
                            pf_detail_prof().mqa_cyc_t1_s2a +=
                                uint64_t(*(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F4u));
                            pf_detail_prof().mqa_cyc_t1_s2b +=
                                uint64_t(*(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F8u));
                            pf_detail_prof().mqa_cyc_t1_s3 +=
                                uint64_t(*(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2FCu));
                        }
                        if (is_final_all) {
                            const uint32_t t_fl0 = prof_mqa ? wall_clock() : 0u;
                            if (u8_mode) {
                                flush_g8_out(tl0, g_nt, n_rg, hp, o_send_dram, qo_ch_shard);
                            } else {
                                flush_g16_out(g_t0, g_nt, n_rg);
                            }
                            if (prof_mqa) {
                                pf_detail_prof().mqa_cyc_setup += uint64_t(wall_clock() - t_fl0);
                            }
                        }
                    }
                    rg_inited |= ((1u << cur.nrg_sub) - 1u) << cur.rg0;
                    if (is_final_all) {
                        flushed = true;
                    }
                    const uint32_t t_dt0 = prof_mqa ? wall_clock() : 0u;
                    while (pf_landed < np_cnt) {
                        pump_pf(true);
                    }
                    if (prof_mqa) {
                        pf_detail_prof().mqa_cyc_dram_tail += uint64_t(wall_clock() - t_dt0);
                    }
                    cur.ord_off = nxt.ord_off;
                    cur.cnt = nxt.cnt;
                    cur.rg0 = nxt.rg0;
                    cur.nrg_sub = nxt.nrg_sub;
                    has_cur = has_nxt;
                    has_nxt = has_cur ? next_paged_batch(nxt) : false;
                    ++bi;
                }
            } else {
                while (q_landed < q_total) {
                    pump_q(true);
                }
                pf_tile_q_kouter_bf16(q_rm, g_nt * (u8_mode ? 8u : 4u), 256u, n_rg, (uint16_t *)kMqaQAll);
                if (u8_mode) {
                    load_u8_q1_rm();
                    pf_tile_q_kouter_bf16(q_rm, g_nt * 8u, 256u, n_rg, (uint16_t *)kMqaQ1);
                }
                FENCE();
                q_tiled = true;
                if (prof_mqa) {
                    pf_detail_prof().mqa_cyc_setup += uint64_t(wall_clock() - t_setup0);
                }
            }
            if (!q_tiled) {
                pf_tile_q_kouter_bf16(q_rm, g_nt * (u8_mode ? 8u : 4u), 256u, n_rg, (uint16_t *)kMqaQAll);
                if (u8_mode) {
                    load_u8_q1_rm();
                    pf_tile_q_kouter_bf16(q_rm, g_nt * 8u, 256u, n_rg, (uint16_t *)kMqaQ1);
                }
                FENCE();
            }

            if (n_bnd_batches > 0u || (!save_partial && !flushed && rg_inited != 0u)) {
                // Phase 2: Non-paged BF16 boundary batches (<= 8 blks/batch in kMqaKvBuf0, ONE 76u launch per hp!)
                const uint32_t t_bnd0 = prof_mqa ? wall_clock() : 0u;
                for (uint32_t bbi = 0u; bbi < n_bnd_batches; ++bbi) {
                    const uint32_t u0 = n_paged + bbi * kMqaBndBkv;
                    const uint32_t b_cnt = (n_union - u0 < kMqaBndBkv) ? (n_union - u0) : kMqaBndBkv;
                    const bool is_last_bnd = (!save_partial && (bbi + 1u == n_bnd_batches));

                    for (uint32_t i = 0u; i < b_cnt; ++i) {
                        const uint32_t blk = get_ublk(u0 + i);
                        const uint32_t saddr = kMqaKvBuf0 + i * 16384u;
                        load_nonpaged_kv_bf16(blk, g_max_nav, (uint16_t *)saddr, (uint16_t *)(saddr + 8192u),
                                              kMqaKvBuf1);
                    }
                    pack_um16_batch(u0, b_cnt, kMqaUmBatch0);

                    for (uint32_t hp = 0u; hp < n_hp; ++hp) {
                        volatile NcPfMixerDesc &d = mixer_op_desc();
                        d.mode = (is_last_bnd ? 1u : 4u) | 8u | 32u | (rg_inited << 8);
                        d.p0 = b_cnt;
                        d.p1 = n_rg | (n_rg << 8);
                        d.p2 = 16384u;
                        d.p3 = g_nt_eff;
                        d.addr0 = (hp == 0u) ? kMqaQAll : kMqaQ1;
                        d.addr1 = kMqaKvBuf0;
                        d.addr2 = kMqaOutL1;
                        d.addr3 = (hp == 0u) ? kMqaStateAll : kMqaState1;
                        d.addr4 = kMqaSbuf;
                        d.addr5 = kMqaUmBatch0;
                        uint32_t s0, s1, s2;
                        pf_launch_mixer_op(NC_PF_TRISC_DSA_MQA_G16, s0, s1, s2);
                        pf_wait_mixer_op(s0, s1, s2);
                        FENCE();
                        if (is_last_bnd) {
                            if (u8_mode) {
                                flush_g8_out(tl0, g_nt, n_rg, hp, o_send_dram, qo_ch_shard);
                            } else {
                                flush_g16_out(g_t0, g_nt, n_rg);
                            }
                        }
                    }
                    rg_inited |= (1u << n_rg) - 1u;
                    if (is_last_bnd) {
                        flushed = true;
                    }
                }
                if (prof_mqa) {
                    pf_detail_prof().mqa_cyc_bnd += uint64_t(wall_clock() - t_bnd0);
                }

                // Defensive finalize if n_bnd == 0 and last paged batch was a sub-bucket (p_cnt = 0 flush!)
                if (!save_partial && !flushed && rg_inited != 0u) {
                    for (uint32_t hp = 0u; hp < n_hp; ++hp) {
                        volatile NcPfMixerDesc &d = mixer_op_desc();
                        d.mode = 1u | 2u | 32u | (rg_inited << 8);
                        d.p0 = 0u;
                        d.p1 = n_rg | (n_rg << 8);
                        d.p2 = 8704u;
                        d.p3 = g_nt_eff;
                        d.addr0 = (hp == 0u) ? kMqaQAll : kMqaQ1;
                        d.addr1 = kMqaKvBuf0;
                        d.addr2 = kMqaOutL1;
                        d.addr3 = (hp == 0u) ? kMqaStateAll : kMqaState1;
                        d.addr4 = kMqaSbuf;
                        d.addr5 = kMqaUmBatch0;
                        uint32_t s0, s1, s2;
                        pf_launch_mixer_op(NC_PF_TRISC_DSA_MQA_G16, s0, s1, s2);
                        pf_wait_mixer_op(s0, s1, s2);
                        FENCE();
                        if (u8_mode) {
                            flush_g8_out(tl0, g_nt, n_rg, hp, o_send_dram, qo_ch_shard);
                        } else {
                            flush_g16_out(g_t0, g_nt, n_rg);
                        }
                    }
                }
            }
            }
            if (save_partial) {
                // Zero-fill O/l and set m = -2^51 (0xD9000000) for any uninitialized rg (incl. n_union == 0)!
                for (uint32_t hp = 0u; hp < n_hp; ++hp) {
                    const uint32_t st_l1 = (hp == 0u) ? kMqaStateAll : kMqaState1;
                    const uint32_t p_ch = (hp == 0u) ? partial_dram_ch : partial_dram_ch1;
                    const uint32_t p_ad = (hp == 0u) ? partial_dram_addr : partial_dram_addr1;
                    if (rg_inited != ((1u << n_rg) - 1u)) {
                        const uint32_t face_stride_u32 = n_rg * 128u;
                        for (uint32_t rg = 0u; rg < n_rg; ++rg) {
                            if ((rg_inited & (1u << rg)) != 0u) {
                                continue;
                            }
                            for (uint32_t f = 0u; f < 16u; ++f) {
                                auto *op = (uint32_t *)st_l1 + f * face_stride_u32 + rg * 128u;
                                for (uint32_t i = 0u; i < 128u; ++i) {
                                    op[i] = 0u;
                                }
                            }
                            auto *mp = (uint32_t *)(st_l1 + 65536u + rg * 512u);
                            auto *lp = (uint32_t *)(st_l1 + 69632u + rg * 512u);
                            for (uint32_t i = 0u; i < 128u; ++i) {
                                mp[i] = 0xD9000000u;
                                lp[i] = 0u;
                            }
                        }
                        FENCE();
                    }
                    uint32_t wr_p = PHYS_RD32(kNoc1WrAck);
                    gdp_noc1_write_chunked(c.dram_noc1[p_ch], p_ad, st_l1, 73728u, vc, wr_p);
                    gdp_noc1_drain(wr_p);
                }
            }
        };

        auto *tiles = (PfDsaTile *)kTilesL1;
        uint32_t n_tiles = 0u;
        PfDsaCoreStat dsa_st{};
        dsa_st.u16_min = ~0ull;
        uint32_t dsa_p1_blks_cnt = 0u;
        uint32_t dsa_p1_waves_cnt = 0u;

        if (!long_ctx) {
            [&]() __attribute__((noinline)) {
            // =========================================================================
            // Mode 1 (end_pos <= 4,096, n_blks <= 256):
            //   - Aligned <= 16-token tiles -> zero-stall DSA_IDX_BMM (63u) -> 5-RISC exact radix (BRISC + NCRISC,
            //     1-cycle LDM hist[1024]) -> Shared-KV B_kv=24 DSA_MQA_FAST (64u)!
            //   - Lock-free LPT dynamic work-stealing (heaviest late tiles FIRST -> 99.5% load balance across 120c!)
            // =========================================================================
            uint32_t t_cur = 0u;
            while (t_cur < C_eff) {
                const uint32_t pos = start_pos + t_cur;
                const uint32_t rem_blk = 16u - (pos & 15u);
                uint32_t nt = rem_blk;
                if (t_cur + nt > C_eff) {
                    nt = C_eff - t_cur;
                }
                tiles[n_tiles++] = {uint16_t(t_cur), uint16_t(nt)};
                t_cur += nt;
            }
            if (rank == 0u) {
                *(volatile uint32_t *)kWsCtrL1 = 0u;
                FENCE();
            }
            sync_chip();

            while (true) {
                const uint32_t wi = noc0_atomic_inc_get(c.lead_coord, kWsCtrL1, kWsRetL1);
                if (wi >= n_tiles) {
                    break;
                }
                const uint32_t ti = (n_tiles - 1u) - wi; // LPT: heaviest (latest) tiles FIRST!
                const uint32_t t0 = tiles[ti].t0;
                const uint32_t n_tok = tiles[ti].n_tok;
                const uint32_t n_grp = (n_tok + 1u) >> 1;
                const uint32_t n_packs = (n_grp + 1u) >> 1;
                const uint32_t pos0 = start_pos + t0;
                const uint32_t self_blk = pos0 >> 4;
                const uint32_t n_blks = self_blk + 1u;
                const uint32_t max_nav = pos0 + n_tok;
                const bool any_tok_sparse = (max_nav > NC_DSA_TOPK);

                // Per-query mask16[q][0..255]: <= 16 x 256 x 2 B = 8 KiB in kScoresHiL1!
                auto *mask16_all = (uint16_t *)kScoresHiL1;
                for (uint32_t i = 0u; i < n_tok * n_blks; ++i) {
                    mask16_all[i] = 0u;
                }

                if (any_tok_sparse) {
                    const uint32_t t_idx0 = wall_clock();
                    load_tile_q_w_idx(t0, n_tok, n_grp, kQTiledL1, kAuxL1, kBf16TmpL1);
                    constexpr uint32_t kScoresL1 = kScoresLoL1; // <= 256 x 4 x 256 = 256 KiB <= 384 KiB!
                    run_idx_bmm_ring(nullptr, 0u, n_blks, self_blk, max_nav, n_grp, kScoresL1);
                    nc_prof_add(rank, 19u, wall_clock() - t_idx0);

                    const uint32_t t_rad0 = wall_clock();
                    const uint32_t blk_stride_f = n_packs * 64u;
                    const uint32_t q_mid = (n_tok >= 2u) ? (n_tok >> 1) : n_tok;
                    uint32_t nc_seq = 0u;
                    const bool use_nc = (q_mid < n_tok);
                    if (use_nc) {
                        volatile NcPfNcriscMb &ncm = pf_ncrisc_mb();
                        ncm.src_l1 = kScoresL1;
                        ncm.dst_l1 = kScoresHiL1;
                        ncm.items_l1 = kScoresHiL1 + 0xC000u; // 24 KiB NCRISC scratch (0x100000..0x106000)
                        ncm.bs = q_mid;
                        ncm.rg = n_tok;
                        ncm.dram_noc1[0] = blk_stride_f;
                        ncm.dram_noc1[1] = n_blks;
                        ncm.dram_noc1[2] = pos0;
                        nc_seq = pf_ncrisc_issue(NC_PF_NC_OP_DSA_RADIX_M1);
                    }
                    if (q_mid > 0u) {
                        pf_dsa_radix_m1_slice((const float *)kScoresL1, blk_stride_f, n_blks, pos0, 0u, q_mid,
                                              kScoresHiL1 + 0x4000u, mask16_all);
                    }
                    if (use_nc) {
                        pf_ncrisc_wait(nc_seq);
                    }
                    nc_prof_add(rank, 20u, wall_clock() - t_rad0);
                } else {
                    for (uint32_t q = 0u; q < n_tok; ++q) {
                        uint16_t *mq = mask16_all + q * n_blks;
                        const uint32_t nav = pos0 + q + 1u;
                        for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                            const uint32_t j0 = blk << 4;
                            const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                            mq[blk] = uint16_t((1u << cnt) - 1u);
                        }
                    }
                }

                // Build compact ascending (union_blks, um16) -> Shared-KV L1-Batched DSA_MQA_FAST!
                auto *union_blks = (uint16_t *)kMqaUnionBlks;
                auto *um16 = (uint16_t *)kMqaUm16;
                uint32_t n_union = 0u;
                for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                    uint32_t any = 0u;
                    for (uint32_t q = 0u; q < n_tok; ++q) {
                        any |= uint32_t(mask16_all[q * n_blks + blk]);
                    }
                    if (any != 0u) {
                        union_blks[n_union] = uint16_t(blk);
                        uint16_t *dst_row = um16 + n_union * n_tok;
                        for (uint32_t q = 0u; q < n_tok; ++q) {
                            dst_row[q] = mask16_all[q * n_blks + blk];
                        }
                        ++n_union;
                    }
                }
                run_mqa_group(t0, n_tok, n_union, union_blks, um16);
                if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                    dsa_st.groups += 1ull;
                    dsa_st.toks += uint64_t(n_tok);
                    dsa_st.attn_blks_read += uint64_t(n_union);
                    if (n_tok == 16u) {
                        dsa_st.g16_groups += 1ull;
                        dsa_st.u16_sum += uint64_t(n_union);
                        if (uint64_t(n_union) < dsa_st.u16_min) {
                            dsa_st.u16_min = uint64_t(n_union);
                        }
                        if (uint64_t(n_union) > dsa_st.u16_max) {
                            dsa_st.u16_max = uint64_t(n_union);
                        }
                        for (uint32_t h = 0u; h < 2u; ++h) {
                            uint32_t u8 = 0u;
                            for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                                uint32_t any = 0u;
                                for (uint32_t q = h * 8u; q < (h + 1u) * 8u; ++q) {
                                    any |= uint32_t(mask16_all[q * n_blks + blk]);
                                }
                                u8 += (any != 0u) ? 1u : 0u;
                            }
                            dsa_st.u8_sum += uint64_t(u8);
                            dsa_st.u8_cnt += 1ull;
                        }
                        for (uint32_t qt = 0u; qt < 4u; ++qt) {
                            uint32_t u4 = 0u;
                            for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                                uint32_t any = 0u;
                                for (uint32_t q = qt * 4u; q < (qt + 1u) * 4u; ++q) {
                                    any |= uint32_t(mask16_all[q * n_blks + blk]);
                                }
                                u4 += (any != 0u) ? 1u : 0u;
                            }
                            dsa_st.u4_sum += uint64_t(u4);
                            dsa_st.u4_cnt += 1ull;
                        }
                        for (uint32_t q = 0u; q < 16u; ++q) {
                            uint32_t u1 = 0u;
                            for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                                u1 += (mask16_all[q * n_blks + blk] != 0u) ? 1u : 0u;
                            }
                            dsa_st.u1_sum += uint64_t(u1);
                            dsa_st.u1_cnt += 1ull;
                        }
                    }
                    const uint64_t ltag = uint64_t(g_pf_dsa_layer_idx) << 48;
                    for (uint32_t q = 0u; q < n_tok; ++q) {
                        const uint64_t qtag = ltag | (uint64_t(pos0 + q) << 24);
                        const uint16_t *mq = mask16_all + q * n_blks;
                        for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                            uint32_t m = uint32_t(mq[blk]);
                            while (m != 0u) {
                                const uint32_t k = uint32_t(__builtin_ctz(m));
                                dsa_st.topk_set_hash += pf_splitmix64(qtag | uint64_t((blk << 4) + k));
                                m &= (m - 1u);
                            }
                        }
                    }
                }
            }
            dsa_p1_blks_cnt = ((end_pos - 1u) >> 4) + 1u;
            dsa_p1_waves_cnt = 1u;
            sync_chip();
            }();
        } else {
            // =========================================================================
            // Mode 2 (end_pos > 4,096, up to 256K+ ctx — e.g. pos=32K..128K!):
            //   - PHASE 1 (1-WAVE <= 42 tok/core, n_sb <= 2 + 12-bit packed bmax11 + zero-stall DSA_IDX_BMM 63u hmax4!):
            //     1 wave even at 128K on BOTH 120c (17+18 tok) and harvested 100c (20+21 tok) -> 2x fewer K_idx reads
            //     & barriers + 1.5x fewer TRISC launches! SFPU hmax4 gives 2x-3x tighter c_lb[q] (-71ms at 128K)!
            //   - PHASE 2 (ZERO sync_chip!, LPT zero-skew 240x16 + 64x4 tiles, zero-stall DSA_IDX_BMM 63u!):
            //     Streams ONLY surviving blocks -> 1-cycle LDM exact Top-2048 -> Shared-KV B_kv=24 DSA_MQA_FAST (64u)!
            // =========================================================================
            constexpr uint32_t kP1BmaxL1 = NC_PF_X_ACT_ADDR; // 0x050000..0x0D5800: 546,816 B!
            constexpr uint32_t kP1BmaxBytes = kWsCtrL1 - kP1BmaxL1;
            const uint32_t max_blks_all = ((end_pos - 1u) >> 4) + 1u;
            const uint32_t n_u32_stride = ((max_blks_all + 7u) >> 3) * 3u; // 8 blks -> 3 uint32_t (12b lossless!)
            uint32_t max_wave_tok = kP1BmaxBytes / (n_u32_stride * 4u);
            if (max_wave_tok > 42u) {
                max_wave_tok = 42u;
            }
            if (max_wave_tok < 1u) {
                max_wave_tok = 1u;
            }
            constexpr uint32_t kP1Batch = 32u;
            constexpr uint32_t kP1Mcast0 = kMask16L1 + 0x00000u;   // 0x0E4000: 32 x 2,176 = 69,632 B (0x11000)
            constexpr uint32_t kP1Mcast1 = kMask16L1 + 0x11000u;   // 0x0F5000: 32 x 2,176 = 69,632 B (0x11000)
            constexpr uint32_t kP1Bm0 = kMask16L1 + 0x22000u;      // 0x106000: 32 x 5 x 256 = 40,960 B (0x0A000)
            constexpr uint32_t kP1Bm1 = kMask16L1 + 0x2C000u;      // 0x110000: 32 x 5 x 256 = 40,960 B (0x0A000)
            constexpr uint32_t kP1QAll = kMask16L1 + 0x36000u;     // 0x11A000: max(2x0x4800, 3x0x3800) = 0x0A800
            constexpr uint32_t kP1WAll = kMask16L1 + 0x40800u;     // 0x124800:  3 x 2,560 (0x0A00) = 7,680 B (0x01E00)
            constexpr uint32_t kP1HistAll = kMask16L1 + 0x42800u;  // 0x126800: 42 x 4,096 = 172,032 B (0x2A000)
            // SP=4 Phase 1 kP1Batch=64 layout (max_tok_wave <= 12, n_sb == 1, n_packs <= 3 on both 120c & 100c!)
            constexpr uint32_t kP1Mcast0_64 = kMask16L1 + 0x00000u;  // 0x0E4000: 64 x 2,176 = 139,264 B (0x22000)
            constexpr uint32_t kP1Mcast1_64 = kMask16L1 + 0x22000u;  // 0x106000: 64 x 2,176 = 139,264 B (0x22000)
            constexpr uint32_t kP1Bm0_64 = kMask16L1 + 0x44000u;     // 0x128000: 64 x 3 x 256 = 49,152 B (0x0C000)
            constexpr uint32_t kP1Bm1_64 = kMask16L1 + 0x50000u;     // 0x134000: 64 x 3 x 256 = 49,152 B (0x0C000)
            constexpr uint32_t kP1QAll_64 = kMask16L1 + 0x5C000u;    // 0x140000: 6 x 2,048 = 12,288 B (<= 0x03800)
            constexpr uint32_t kP1WAll_64 = kMask16L1 + 0x5F800u;    // 0x143800: 3 x 512 = 1,536 B (<= 0x01000)
            constexpr uint32_t kP1HistAll_64 = kMask16L1 + 0x60800u; // 0x144800: 12 x 4,096 = 49,152 B (0x0C000)
            constexpr uint32_t kP2W75L1 = kBf16TmpL1 + 0x5000u;      // 0x0D0000: <= 2,560 B W_75 (disjoint from tmp/union!)
            static_assert(kP1QAll + 2u * 0x4800u <= kP1WAll, "Mode 2 Phase 1 kP1QAll (n_sb=2) overlaps kP1WAll");
            static_assert(kP1QAll + 3u * 0x3800u <= kP1WAll, "Mode 2 Phase 1 kP1QAll (n_sb=3) overlaps kP1WAll");
            static_assert(kP1WAll + 3u * 0x0A00u <= kP1HistAll, "Mode 2 Phase 1 kP1WAll overlaps kP1HistAll");
            static_assert(kP1HistAll + 42u * 4096u <= 0x157000u, "Mode 2 Phase 1 kP1HistAll overflow");
            static_assert(kP1Mcast0_64 + 64u * 2176u <= kP1Mcast1_64, "kP1Mcast0_64 overlaps kP1Mcast1_64");
            static_assert(kP1Mcast1_64 + 64u * 2176u <= kP1Bm0_64, "kP1Mcast1_64 overlaps kP1Bm0_64");
            static_assert(kP1Bm0_64 + 64u * 3u * 256u <= kP1Bm1_64, "kP1Bm0_64 overlaps kP1Bm1_64");
            static_assert(kP1Bm1_64 + 64u * 3u * 256u <= kP1QAll_64, "kP1Bm1_64 overlaps kP1QAll_64");
            static_assert(kP1QAll_64 + 6u * 2048u <= kP1WAll_64, "kP1QAll_64 overlaps kP1WAll_64");
            static_assert(kP1WAll_64 + 3u * 512u <= kP1HistAll_64, "kP1WAll_64 overlaps kP1HistAll_64");
            static_assert(kP1HistAll_64 + 12u * 4096u <= 0x157000u, "kP1HistAll_64 overflow");
            static_assert(kMcastDone + 16u * 16u <= kP1BsTmpL1, "kMcastDone (16 readers) overlaps kP1BsTmpL1");
            static_assert(0x4000u + 16u * 64u <= 0x5000u, "load_tile_q_w_idx overlaps kP2W75L1");
            static_assert(kP2W75L1 + 2560u <= kTilesL1, "kP2W75L1 overflows into kTilesL1");

            // Pass 2 disjoint L1 layout (kP2Chunk = 24u = 6x4 = 8x3 -> ZERO B_k tail in 75u!)
            // p2_blks is uint32_t (supports > 65,535 blocks = 1,048,576+ tokens without wrap!);
            // 12,288 x (4 + 4) B = 96 KiB (exact same footprint as 16,384 x (2 + 4) B -> ZERO loss in cand_cap!),
            // and Pass 2 streams in bounded 12,288-block chunks if > 12,288 blocks survive (zero truncation!).
            constexpr uint32_t kP2Chunk = 24u;
            constexpr uint32_t kP2BlksCap = 12288u;
            constexpr uint32_t kP2Kidx0 = kScoresHiL1 + 0x00000u;     // 24 x 2,176 = 52,224 B (0x0CC00)
            constexpr uint32_t kP2Kidx1 = kScoresHiL1 + 0x0CC00u;     // 24 x 2,176 = 52,224 B (0x0CC00)
            constexpr uint32_t kP2Scores0 = kScoresHiL1 + 0x19800u;   // 24 x 4 x 256 = 24,576 B (0x06000)
            constexpr uint32_t kP2Scores1 = kScoresHiL1 + 0x1F800u;   // 24 x 4 x 256 = 24,576 B (0x06000)
            constexpr uint32_t kP2BlksL1 = kScoresHiL1 + 0x25800u;    // 12,288 x 4 B = 49,152 B (0x0C000)
            constexpr uint32_t kP2QmaskL1 = kScoresHiL1 + 0x31800u;   // 12,288 x 4 B = 49,152 B (0x0C000)
            constexpr uint32_t kTopkStateL1 = kScoresHiL1 + 0x3D800u; // 16 x 16 B = 256 B (<= 0x0400)
            constexpr uint32_t kNcCandOrdL1 = kScoresHiL1 + 0x3DC00u; // 152,576 B free for NCRISC cand_ord!
            constexpr uint32_t kNcCandOrdBytes = 0x157000u - kNcCandOrdL1;

            static_assert(kP2BlksL1 + kP2BlksCap * 4u == kP2QmaskL1, "kP2BlksL1 layout mismatch");
            static_assert(kP2QmaskL1 + kP2BlksCap * 4u == kTopkStateL1, "kP2QmaskL1 layout mismatch");
            static_assert(((6144u * 16u + 31u) >> 5) * 4u <= (kP2W75L1 - kBf16TmpL1),
                          "union_w overflows kBf16TmpL1 before kP2W75L1 at 6,144 pages");
            static_assert(16u * kMaxTokBsBytes <= 393216u, "16 tok bitsets overflow kScoresLoL1 at 6,144 pages");
            static_assert(kNcCandOrdL1 + 8u * 3840u * 4u <= 0x157000u, "Mode 2 Pass 2 NCRISC cand_ord overflow");
            static_assert(kScoresHiL1 + kMqaUm16Bytes <= kMqaTailSave, "um_tmp overlaps kMqaTailSave");
            static_assert(8u * NC_DSA_TOPK * 4u <= kMqaBlkUsed - kMqaTailSave, "kMqaTailSave too small for split");
            static_assert(kScoresLoL1 + 16u * NC_DSA_TOPK * 4u <= kMqaUm16, "Stage 2B topk buf overlaps kMqaUm16");
            static_assert(4u * ((NC_PF_MAX_CHUNK >> 2) >> 3) * (NC_DSA_TOPK * 4u) <= kPfScrExpOutBytes,
                          "4-chip SP=4 topk_dram AllGather overflows kPfScrExpOut");

            // Wave 1 (SP=4 DSA Indexer Sharding): All 4 chips share identical MQA KV+Idx pages & 4-head indexer!
            // Shard Pass 1 + Pass 2 + Top-2048 across 4 chips (C/4 queries/chip -> 4x less indexer & radix work!),
            // then ERISC1 AllGather Top-2048 positions (compact 16b for <= 256K ctx; raw uint32_t for > 256K..1.57M!).
            const bool large_ctx = (max_blks_all > 16384u);
            const bool sp_idx = (c.num_chips == 4u) && ((C & 63u) == 0u) && ((start_pos & 15u) == 0u) && (C >= 256u);
            const bool sp_ulysses = sp_idx && (C >= 1024u) && (C_eff > (C - (C >> 2)));
            const bool sp_cyclic = sp_ulysses && (C_eff == C) && ((C & 511u) == 0u);
            const uint32_t C_p1 = sp_idx ? (C >> 2) : C_eff;
            const uint32_t t_p1_base = sp_idx ? (c.chip_rank * C_p1) : 0u;
            const uint32_t n_cyc_stripes = sp_cyclic ? (C_p1 >> 7) : 1u;

            uint32_t n_waves = (C_p1 + nc * max_wave_tok - 1u) / (nc * max_wave_tok);
            if (sp_cyclic) {
                const uint32_t min_ss = (128u + max_wave_tok - 1u) / max_wave_tok;
                const uint32_t min_waves = (min_ss * n_cyc_stripes + nc - 1u) / nc;
                if (n_waves < min_waves) {
                    n_waves = min_waves;
                }
            }
            const uint32_t n_slots = n_waves * nc;
            const uint32_t min_ss_cyc = sp_cyclic ? (n_slots / n_cyc_stripes) : 1u;
            const uint32_t max_tok_wave =
                sp_cyclic ? ((128u + min_ss_cyc - 1u) / min_ss_cyc) : ((C_p1 + n_slots - 1u) / n_slots);
            const uint32_t max_n_sb = (max_tok_wave + 17u) / 18u; // n_sb=1 with sp_idx (<=9 tok on 120c, <=11 on 100c)!
            const uint32_t p1_end = (commit && full_blk_end > start_blk) ? full_blk_end : start_blk;
            const uint32_t c_p1_end = sp_cyclic ? ((((n_cyc_stripes - 1u) << 2) | c.chip_rank) * 128u + 128u)
                                                : ((t_p1_base + C_p1 < C_eff) ? (t_p1_base + C_p1) : C_eff);
            const uint32_t p1_end_chip =
                (!sp_cyclic && sp_idx && t_p1_base >= C_eff)
                    ? 0u
                    : ((commit && sp_idx)
                           ? (((start_pos + c_p1_end) >> 4) < p1_end ? ((start_pos + c_p1_end) >> 4) : p1_end)
                           : p1_end);
            const bool p1_batch64 = sp_idx && (max_tok_wave <= 12u) && (max_n_sb == 1u) && (p1_end_chip >= 512u);
            const uint32_t p1_batch = p1_batch64 ? 64u : kP1Batch;
            const uint32_t p1_mcast0 = p1_batch64 ? kP1Mcast0_64 : kP1Mcast0;
            const uint32_t p1_mcast1 = p1_batch64 ? kP1Mcast1_64 : kP1Mcast1;
            const uint32_t p1_bm0 = p1_batch64 ? kP1Bm0_64 : kP1Bm0;
            const uint32_t p1_bm1 = p1_batch64 ? kP1Bm1_64 : kP1Bm1;
            const uint32_t p1_q_all = p1_batch64 ? kP1QAll_64 : kP1QAll;
            const uint32_t p1_w_all = p1_batch64 ? kP1WAll_64 : kP1WAll;
            const uint32_t p1_hist_all = p1_batch64 ? kP1HistAll_64 : kP1HistAll;
            // Adaptive Pass 1: exact raw16 (<16K), SFPU hmax4 (>=16K, 4x less hist & 2-3x tighter c_lb than hmax2!)
            const bool use_hmax4 = (p1_end >= 1024u);
            const uint32_t p1_trisc_mode = use_hmax4 ? 66u : 2u;
            const uint32_t p1_hist_base_flags = (use_hmax4 ? 8u : 0u) | (commit ? 4u : 0u);
            const uint32_t n_bwords = (p1_end + 31u) >> 5;
            // Must be 64B-aligned so (dram_addr & 63) == (l1_addr & 63) on Blackhole GDDR6 NOC transfers!
            const uint32_t tok_bs_bytes = (((n_bwords + 1u) * 4u) + 63u) & ~63u;
            // Contiguous kPfScrABlk (3.0 MiB/ch) + kPfScrOBlk (4.5 MiB/ch) = 7.5 MiB/ch FREE during Step 6
            // (fits 512 tok/ch x 12,352 B = 6.03 MiB/ch for full 6,144-page / 1.57M-token KV pool!).
            const uint32_t bs_dram_base = scr + kPfScrABlk;

            const uint32_t kReaders = (p1_batch64 && nc >= 16u) ? 16u : ((nc < 8u) ? nc : 8u);
            if (rank == 0u) {
                for (uint32_t rr = 0u; rr < kReaders; ++rr) {
                    *(volatile uint32_t *)(kMcastDone + rr * 16u) = 0u;
                }
                FENCE();
            }
            sync_chip();
            uint32_t mcast_seq = 0u;

            // Parallel 8/16-core DRAM read (<= 4 blks/core, Hard Law #1) -> Core-0 gather -> single-sender VC4 mcast!
            auto read_and_mcast_kidx_batch = [&](uint32_t b0, uint32_t cnt, uint32_t dst_buf,
                                                 uint32_t seq_id) __attribute__((noinline, optimize("Os"))) {
                const uint32_t active_r = (cnt < kReaders) ? cnt : kReaders;
                if (rank < active_r) {
                    const uint32_t lb_beg = (rank * cnt) / active_r;
                    const uint32_t lb_end = ((rank + 1u) * cnt) / active_r;
                    uint32_t rd_k = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t lb = lb_beg; lb < lb_end; ++lb) {
                        const uint32_t blk = b0 + lb;
                        const uint32_t page_id = pt_row[blk >> 4];
                        const uint32_t bip = blk & 15u;
                        const uint32_t addr = ld.state_primary_addr + page_id * ld.state_primary_stride +
                                              (bip >> 3) * NC_DSA_BLK_BYTES + 8704u;
                        noc0_read_chunked(c.dram_noc0[bip & 7u], addr, dst_buf + lb * 2176u, 2176u, 8u, vc, rd_k);
                    }
                    gdp_noc0_drain(rd_k);
                    if (rank > 0u) {
                        const uint32_t off_b = lb_beg * 2176u;
                        const uint32_t len_b = (lb_end - lb_beg) * 2176u;
                        noc0_write_sync(c.lead_coord, dst_buf + off_b, dst_buf + off_b, len_b);
                        const uint32_t faddr = kMcastDone + rank * 16u;
                        *(volatile uint32_t *)faddr = seq_id;
                        FENCE();
                        noc0_write_sync(c.lead_coord, faddr, faddr, 4u);
                    } else {
                        for (uint32_t rr = 1u; rr < active_r; ++rr) {
                            while (*(volatile uint32_t *)(kMcastDone + rr * 16u) != seq_id) {
                            }
                        }
                        FENCE();
                        noc0_mcast_all(dst_buf, dst_buf, cnt * 2176u, false);
                    }
                }
            };

            // Core-local DRAM read of <= 24 paged BFP8 K_idx blocks (6 in-flight txns/core < 8, HL#1!)
            auto read_p2_kidx_batch = [&](const uint32_t *blks, uint32_t cnt, uint32_t dst_buf) {
                for (uint32_t lb0 = 0u; lb0 < cnt; lb0 += 6u) {
                    const uint32_t sub = (cnt - lb0 < 6u) ? (cnt - lb0) : 6u;
                    uint32_t rd_k = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t j = 0u; j < sub; ++j) {
                        const uint32_t blk = blks[lb0 + j];
                        const uint32_t page_id = pt_row[blk >> 4];
                        const uint32_t bip = blk & 15u;
                        const uint32_t addr = ld.state_primary_addr + page_id * ld.state_primary_stride +
                                              (bip >> 3) * NC_DSA_BLK_BYTES + 8704u;
                        noc0_read_chunked(c.dram_noc0[bip & 7u], addr, dst_buf + (lb0 + j) * 2176u, 2176u, 8u + j, vc,
                                          rd_k);
                    }
                    gdp_noc0_drain(rd_k);
                }
            };

            // =========================================================================
            // PHASE 1 (1-WAVE <= 42 tok/core, n_sb <= 3 of <= 14 tok -> B_k=4 75u!):
            //   Writes per-token (c_lb, 1-bit survival bitset) (~4 MB total -> 0.013 ms!) to kPfScrABlk!
            // =========================================================================
            {
                const uint32_t t_p1_all = wall_clock();
                for (uint32_t wave = 0u; wave < n_waves; ++wave) {
                    const uint32_t slot = wave * nc + rank;
                    uint32_t t0 = 0u;
                    uint32_t t1_raw = 0u;
                    if (sp_cyclic) {
                        uint32_t st = (slot * n_cyc_stripes) / n_slots;
                        while (st + 1u < n_cyc_stripes && (((st + 1u) * n_slots) / n_cyc_stripes) <= slot) {
                            ++st;
                        }
                        const uint32_t s_beg = (st * n_slots) / n_cyc_stripes;
                        const uint32_t s_end = ((st + 1u) * n_slots) / n_cyc_stripes;
                        const uint32_t n_ss = s_end - s_beg;
                        const uint32_t ls = slot - s_beg;
                        const uint32_t st_base = ((st << 2) | c.chip_rank) << 7;
                        t0 = st_base + (ls * 128u) / n_ss;
                        t1_raw = st_base + ((ls + 1u) * 128u) / n_ss;
                    } else {
                        t0 = t_p1_base + (slot * C_p1) / n_slots;
                        t1_raw = t_p1_base + ((slot + 1u) * C_p1) / n_slots;
                    }
                    const uint32_t t1 = (t1_raw < C_eff) ? t1_raw : C_eff;
                    const uint32_t n_tok = (t0 < t1) ? (t1 - t0) : 0u;
                    const bool active = (n_tok > 0u);
                    const uint32_t n_sb = active ? ((n_tok + 17u) / 18u) : 0u;
                    const uint32_t q_sb_stride = (n_sb <= 2u) ? 0x4800u : 0x3800u;

                    struct SbMeta {
                        uint32_t off;
                        uint32_t nt;
                        uint32_t n_grp;
                        uint32_t n_packs;
                        uint32_t blk_stride_f;
                        uint32_t q_mid;
                        uint32_t my_end;
                    };
                    SbMeta sbm[3]{};
                    if (active) {
                        auto *h32_all = (uint32_t *)p1_hist_all;
                        const uint32_t hw_tot = n_tok * 1024u;
                        for (uint32_t i = 0u; i < hw_tot; i += 4u) {
                            h32_all[i + 0u] = 0u;
                            h32_all[i + 1u] = 0u;
                            h32_all[i + 2u] = 0u;
                            h32_all[i + 3u] = 0u;
                        }
                        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
                            const uint32_t sb_off = (sb * n_tok) / n_sb;
                            const uint32_t sb_nt = (((sb + 1u) * n_tok) / n_sb) - sb_off;
                            const uint32_t sb_ngrp_raw = (sb_nt + 1u) >> 1;
                            const uint32_t sb_npk = (sb_ngrp_raw + 1u) >> 1;
                            // Pad n_grp to even for <= 12 tok so 75u ALWAYS uses fast FMA PAIR_A+PAIR_B (zero SFPTRANSP
                            // and 100% bit-exact FP32 rounding match between Phase 1 and Phase 2!)
                            const uint32_t sb_ngrp = (sb_nt <= 12u) ? (sb_npk << 1) : sb_ngrp_raw;
                            const uint32_t sb_last_blk = (start_pos + t0 + sb_off + sb_nt - 1u) >> 4;
                            const uint32_t sb_end_raw = commit ? sb_last_blk : start_blk;
                            sbm[sb] = {sb_off,
                                       sb_nt,
                                       sb_ngrp,
                                       sb_npk,
                                       sb_npk * 64u,
                                       (sb_nt >= 2u) ? (sb_nt >> 1) : sb_nt,
                                       (sb_end_raw < p1_end) ? sb_end_raw : p1_end};
                            // p1_mcast0 is free prior to first read_and_mcast_kidx_batch; barrier below drains
                            // all 120 cores before Core 0 multicasts batch 0 into p1_mcast0 across the chip!
                            load_tile_q_w_idx(t0 + sb_off, sb_nt, sb_ngrp, p1_q_all + sb * q_sb_stride,
                                              p1_w_all + sb * 0x0A00u, p1_mcast0, true, 0u, 0u);
                        }
                    }
                    sync_chip();

                    struct PrevP1 {
                        bool valid;
                        uint32_t bm_addr;
                        uint32_t bi;
                        uint32_t b0;
                        uint32_t cnt;
                        uint32_t sb;
                    };
                    auto launch_ncrisc_p1 = [&](const PrevP1 &pr,
                                                uint32_t flags) __attribute__((noinline, optimize("Os"))) -> uint32_t {
                        const SbMeta &m = sbm[pr.sb];
                        volatile NcPfNcriscMb &ncm = pf_ncrisc_mb();
                        ncm.src_l1 = pr.bm_addr;
                        ncm.dst_l1 = p1_hist_all + m.off * 4096u;
                        ncm.items_l1 = kP1BmaxL1 + m.off * n_u32_stride * 4u;
                        ncm.bs = m.q_mid;
                        ncm.rg = m.nt;
                        ncm.exp_out_dram = pr.b0;
                        ncm.vc = pr.cnt;
                        ncm._pad0 = flags;
                        ncm.dram_noc1[0] = m.blk_stride_f;
                        ncm.dram_noc1[1] = n_u32_stride;
                        ncm.dram_noc1[2] = start_pos + t0 + m.off;
                        ncm.dram_noc1[3] = start_blk;
                        return pf_ncrisc_issue(NC_PF_NC_OP_DSA_HIST);
                    };

                    if (p1_end_chip > 0u) {
                        const uint32_t n_b = (p1_end_chip + p1_batch - 1u) / p1_batch;
                        const uint32_t cnt0 = (p1_end_chip < p1_batch) ? p1_end_chip : p1_batch;
                        ++mcast_seq;
                        read_and_mcast_kidx_batch(0u, cnt0, p1_mcast0, mcast_seq);
                        sync_chip();

                        if (p1_batch64) {
                            // Single-Launch Streaming Multi-Chunk 75u (mode | 128u) + kP1Batch=64 + 16 readers!
                            // Eliminates (n_b - 1) TRISC launches/W_75 reloads/REPLAY records & halves sync_chip!
                            uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
                            const bool has_work = active && (sbm[0].my_end > 0u);
                            const uint32_t my_nb = has_work ? ((sbm[0].my_end + p1_batch - 1u) / p1_batch) : 0u;
                            if (has_work) {
                                const SbMeta &m = sbm[0];
                                volatile NcPfMixerDesc &d = mixer_op_desc();
                                d.mode = p1_trisc_mode | 128u;
                                d.p0 = m.my_end;
                                d.p1 = m.n_grp;
                                d.p2 = 2176u;
                                d.p3 = (p1_batch << 16) | (m.n_packs * 256u);
                                d.addr0 = p1_q_all;
                                d.addr1 = p1_mcast0;
                                d.addr2 = p1_bm0;
                                d.addr3 = p1_mcast1;
                                d.addr4 = p1_w_all;
                                d.addr5 = p1_bm1;
                                d.slot_flags[0] = 0u;
                                pf_launch_mixer_op(NC_PF_TRISC_DSA_IDX_BMM_64, s0, s1, s2);
                                d.w_ready = 1u; // batch 0 already in p1_mcast0 (set AFTER pf_launch_mixer_op!)
                                FENCE();
                            }

                            for (uint32_t bi = 0u; bi < n_b; ++bi) {
                                const uint32_t nxt_buf = (bi & 1u) ? p1_mcast0 : p1_mcast1;
                                const bool has_prev = (bi > 0u) && ((bi - 1u) < my_nb);
                                const uint32_t prev_bi = bi - 1u;
                                const uint32_t prev_b0 = prev_bi * p1_batch;
                                const uint32_t prev_cnt =
                                    has_prev ? ((sbm[0].my_end - prev_b0 < p1_batch) ? (sbm[0].my_end - prev_b0)
                                                                                     : p1_batch)
                                             : 0u;
                                const uint32_t prev_bm = (prev_bi & 1u) ? p1_bm1 : p1_bm0;
                                const uint32_t h_flags =
                                    p1_hist_base_flags | ((has_prev && ((prev_bi & 31u) == 31u)) ? 2u : 0u);
                                if (has_prev) {
                                    volatile NcPfMixerDesc &d = mixer_op_desc();
                                    while (d.out_ready <= prev_bi) {
                                        FENCE();
                                    }
                                    FENCE();
                                }
                                uint32_t nc_seq = 0u;
                                const bool use_nc = has_prev && (sbm[0].q_mid < sbm[0].nt);
                                if (use_nc) {
                                    nc_seq = launch_ncrisc_p1({true, prev_bm, prev_bi, prev_b0, prev_cnt, 0u}, h_flags);
                                }

                                if (bi + 1u < n_b) {
                                    const uint32_t nb0 = (bi + 1u) * p1_batch;
                                    const uint32_t ncnt =
                                        (p1_end_chip - nb0 < p1_batch) ? (p1_end_chip - nb0) : p1_batch;
                                    ++mcast_seq;
                                    read_and_mcast_kidx_batch(nb0, ncnt, nxt_buf, mcast_seq);
                                }

                                if (has_prev && sbm[0].q_mid > 0u) {
                                    pf_dsa_p1_max_hist_slice((const uint32_t *)prev_bm, sbm[0].blk_stride_f, prev_b0,
                                                             prev_cnt, 0u, sbm[0].q_mid, p1_hist_all, kP1BmaxL1,
                                                             n_u32_stride, h_flags, start_pos + t0, start_blk);
                                }
                                if (use_nc) {
                                    pf_ncrisc_wait(nc_seq);
                                }
                                if (has_prev) {
                                    FENCE();
                                    mixer_op_desc().slot_flags[0] = bi; // release prev_bm slot for TRISC2!
                                    FENCE();
                                }
                                if (bi < my_nb) {
                                    volatile NcPfMixerDesc &d = mixer_op_desc();
                                    while (d.w_free <= bi) {
                                        FENCE();
                                    }
                                }
                                sync_chip();
                                if (bi + 1u < my_nb) {
                                    mixer_op_desc().w_ready = bi + 2u; // nxt_buf landed on all cores!
                                    FENCE();
                                }
                            }

                            if (has_work) {
                                pf_wait_mixer_op(s0, s1, s2);
                                FENCE();
                                if (my_nb == n_b) {
                                    const uint32_t lbi = n_b - 1u;
                                    const uint32_t lb0 = lbi * p1_batch;
                                    const uint32_t lcnt = sbm[0].my_end - lb0;
                                    const uint32_t lbm = (lbi & 1u) ? p1_bm1 : p1_bm0;
                                    const uint32_t h_flags = p1_hist_base_flags;
                                    uint32_t nc_seq = 0u;
                                    const bool use_nc = (sbm[0].q_mid < sbm[0].nt);
                                    if (use_nc) {
                                        nc_seq = launch_ncrisc_p1({true, lbm, lbi, lb0, lcnt, 0u}, h_flags);
                                    }
                                    if (sbm[0].q_mid > 0u) {
                                        pf_dsa_p1_max_hist_slice((const uint32_t *)lbm, sbm[0].blk_stride_f, lb0, lcnt,
                                                                 0u, sbm[0].q_mid, p1_hist_all, kP1BmaxL1,
                                                                 n_u32_stride, h_flags, start_pos + t0, start_blk);
                                    }
                                    if (use_nc) {
                                        pf_ncrisc_wait(nc_seq);
                                    }
                                }
                            }
                        } else {
                            [&]() __attribute__((noinline, optimize("Os"))) {
                            PrevP1 prev{false, 0u, 0u, 0u, 0u, 0u};
                            uint32_t bm_par = 0u;

                            for (uint32_t bi = 0u; bi < n_b; ++bi) {
                                const uint32_t b0 = bi * p1_batch;
                                const uint32_t cnt = (p1_end_chip - b0 < p1_batch) ? (p1_end_chip - b0) : p1_batch;
                                const uint32_t cur_buf = (bi & 1u) ? p1_mcast1 : p1_mcast0;
                                const uint32_t nxt_buf = (bi & 1u) ? p1_mcast0 : p1_mcast1;

                                for (uint32_t sb = 0u; sb < max_n_sb; ++sb) {
                                    uint32_t cur_my_cnt = 0u;
                                    uint32_t cur_bm = 0u;
                                    uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
                                    if (active && sb < n_sb && b0 < sbm[sb].my_end) {
                                        const SbMeta &m = sbm[sb];
                                        cur_my_cnt = (b0 + cnt <= m.my_end) ? cnt : (m.my_end - b0);
                                        cur_bm = bm_par ? p1_bm1 : p1_bm0;
                                        bm_par ^= 1u;
                                        volatile NcPfMixerDesc &d = mixer_op_desc();
                                        d.mode = p1_trisc_mode;
                                        d.p0 = cur_my_cnt;
                                        d.p1 = m.n_grp;
                                        d.p2 = 2176u;
                                        d.p3 = m.n_packs * 256u;
                                        d.addr0 = p1_q_all + sb * q_sb_stride;
                                        d.addr1 = cur_buf;
                                        d.addr2 = cur_bm;
                                        d.addr3 = 0u;
                                        d.addr4 = p1_w_all + sb * 0x0A00u;
                                        d.addr5 = 0u;
                                        pf_launch_mixer_op(NC_PF_TRISC_DSA_IDX_BMM_64, s0, s1, s2);
                                    }

                                    uint32_t nc_seq = 0u;
                                    const uint32_t h_flags =
                                        p1_hist_base_flags | ((prev.valid && ((prev.bi & 63u) == 63u)) ? 2u : 0u);
                                    const bool use_nc = prev.valid && (sbm[prev.sb].q_mid < sbm[prev.sb].nt);
                                    if (use_nc) {
                                        nc_seq = launch_ncrisc_p1(prev, h_flags);
                                    }

                                    // Overlap next K_idx batch mcast behind sb == 0 TRISC + NCRISC!
                                    if (sb == 0u && bi + 1u < n_b) {
                                        const uint32_t nb0 = (bi + 1u) * p1_batch;
                                        const uint32_t ncnt =
                                            (p1_end_chip - nb0 < p1_batch) ? (p1_end_chip - nb0) : p1_batch;
                                        ++mcast_seq;
                                        read_and_mcast_kidx_batch(nb0, ncnt, nxt_buf, mcast_seq);
                                    }

                                    if (prev.valid && sbm[prev.sb].q_mid > 0u) {
                                        const SbMeta &pm = sbm[prev.sb];
                                        pf_dsa_p1_max_hist_slice((const uint32_t *)prev.bm_addr, pm.blk_stride_f, prev.b0,
                                                                 prev.cnt, 0u, pm.q_mid, p1_hist_all + pm.off * 4096u,
                                                                 kP1BmaxL1 + pm.off * n_u32_stride * 4u, n_u32_stride,
                                                                 h_flags, start_pos + t0 + pm.off, start_blk);
                                    }
                                    if (use_nc) {
                                        pf_ncrisc_wait(nc_seq);
                                    }
                                    if (cur_my_cnt > 0u) {
                                        pf_wait_mixer_op(s0, s1, s2);
                                        FENCE();
                                        prev = {true, cur_bm, bi, b0, cur_my_cnt, sb};
                                    } else {
                                        prev.valid = false;
                                    }
                                }
                                sync_chip();
                            }

                            if (prev.valid) {
                                const SbMeta &pm = sbm[prev.sb];
                                const uint32_t h_flags = p1_hist_base_flags;
                                uint32_t nc_seq = 0u;
                                const bool use_nc = (pm.q_mid < pm.nt);
                                if (use_nc) {
                                    nc_seq = launch_ncrisc_p1(prev, h_flags);
                                }
                                if (pm.q_mid > 0u) {
                                    pf_dsa_p1_max_hist_slice((const uint32_t *)prev.bm_addr, pm.blk_stride_f, prev.b0,
                                                             prev.cnt, 0u, pm.q_mid, p1_hist_all + pm.off * 4096u,
                                                             kP1BmaxL1 + pm.off * n_u32_stride * 4u, n_u32_stride,
                                                             h_flags, start_pos + t0 + pm.off, start_blk);
                                }
                                if (use_nc) {
                                    pf_ncrisc_wait(nc_seq);
                                }
                            }
                            }();
                        }
                    }

                    // Compute exact Pigeonhole c_lb[q] + branchless 12-bit bmax11 unpack -> 1-bit survival bitset!
                    if (active) {
                        [&]() __attribute__((noinline, optimize("Os,no-tree-loop-distribute-patterns"))) {
                        auto unpack_8_ge = [](const uint32_t *p, uint32_t cl) -> uint32_t {
                            const uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
                            const uint32_t v0 = w0 & 0xFFFu;
                            const uint32_t v1 = (w0 >> 12) & 0xFFFu;
                            const uint32_t v2 = (w0 >> 24) | ((w1 & 0xFu) << 8);
                            const uint32_t v3 = (w1 >> 4) & 0xFFFu;
                            const uint32_t v4 = (w1 >> 16) & 0xFFFu;
                            const uint32_t v5 = (w1 >> 28) | ((w2 & 0xFFu) << 4);
                            const uint32_t v6 = (w2 >> 8) & 0xFFFu;
                            const uint32_t v7 = w2 >> 20;
                            return (uint32_t(v0 >= cl) << 0u) | (uint32_t(v1 >= cl) << 1u) |
                                   (uint32_t(v2 >= cl) << 2u) | (uint32_t(v3 >= cl) << 3u) |
                                   (uint32_t(v4 >= cl) << 4u) | (uint32_t(v5 >= cl) << 5u) |
                                   (uint32_t(v6 >= cl) << 6u) | (uint32_t(v7 >= cl) << 7u);
                        };
                        const bool dbl_bs = (tok_bs_bytes * 2u <= kP1BsCapBytes);
                        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                        uint32_t wr_tgt[2] = {wr_issued, wr_issued};
                        for (uint32_t q = 0u; q < n_tok; ++q) {
                            const uint32_t sl = dbl_bs ? (q & 1u) : 0u;
                            if (dbl_bs && q >= 2u) {
                                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_tgt[sl]) < 0) {
                                }
                            }
                            const uint32_t bs_l1 = kP1BsTmpL1 + sl * tok_bs_bytes;
                            auto *bs_tmp = (uint32_t *)bs_l1;
                            const uint32_t tt = t0 + q;
                            const uint32_t pos_q = start_pos + tt;
                            const uint32_t nav_q = pos_q + 1u;
                            uint32_t cl = 0xFFFFu;
                            if (nav_q > NC_DSA_TOPK) {
                                const auto *h32 = (const uint32_t *)(p1_hist_all + q * 4096u);
                                uint32_t acc = 0u, chosen = 0u;
                                for (int32_t wi = 1023; wi >= 0; --wi) {
                                    const uint32_t p = h32[wi];
                                    if (p == 0u) {
                                        continue;
                                    }
                                    const uint32_t hi = p >> 16;
                                    if (hi != 0u) {
                                        if (acc + hi >= NC_DSA_TOPK) {
                                            chosen = uint32_t(wi * 2 + 1);
                                            break;
                                        }
                                        acc += hi;
                                    }
                                    const uint32_t lo = p & 0xFFFFu;
                                    if (lo != 0u) {
                                        if (acc + lo >= NC_DSA_TOPK) {
                                            chosen = uint32_t(wi * 2);
                                            break;
                                        }
                                        acc += lo;
                                    }
                                }
                                cl = chosen;
                            }
                            bs_tmp[0] = cl;
                            const uint32_t q_pe_raw = commit ? (pos_q >> 4) : start_blk;
                            const uint32_t q_pe = (q_pe_raw < p1_end) ? q_pe_raw : p1_end;
                            if (cl == 0xFFFFu || q_pe == 0u) {
                                for (uint32_t w = 0u; w < n_bwords; ++w) {
                                    bs_tmp[1u + w] = 0u;
                                }
                            } else {
                                const auto *__restrict__ bmq = (const uint32_t *)kP1BmaxL1 + q * n_u32_stride;
                                const uint32_t full_w = q_pe >> 5;
                                for (uint32_t w = 0u; w < full_w; ++w) {
                                    const uint32_t *p = bmq + w * 12u;
                                    bs_tmp[1u + w] = unpack_8_ge(p + 0u, cl) | (unpack_8_ge(p + 3u, cl) << 8) |
                                                     (unpack_8_ge(p + 6u, cl) << 16) | (unpack_8_ge(p + 9u, cl) << 24);
                                }
                                if (full_w < n_bwords) {
                                    const uint32_t rem = q_pe & 31u;
                                    uint32_t bits = 0u;
                                    if (rem > 0u) {
                                        const uint32_t *p = bmq + full_w * 12u;
                                        const uint32_t n_g8 = (rem + 7u) >> 3;
                                        for (uint32_t g8 = 0u; g8 < n_g8; ++g8) {
                                            bits |= unpack_8_ge(p + g8 * 3u, cl) << (g8 << 3);
                                        }
                                        bits &= (1u << rem) - 1u;
                                    }
                                    bs_tmp[1u + full_w] = bits;
                                    for (uint32_t w = full_w + 1u; w < n_bwords; ++w) {
                                        bs_tmp[1u + w] = 0u;
                                    }
                                }
                            }
                            FENCE();
                            if (dbl_bs) {
                                gdp_noc1_write_chunked(c.dram_noc1[tt & 7u], bs_dram_base + (tt >> 3) * tok_bs_bytes,
                                                       bs_l1, tok_bs_bytes, vc, wr_issued);
                                wr_tgt[sl] = wr_issued;
                            } else {
                                noc1_write_sync(c.dram_noc1[tt & 7u], bs_dram_base + (tt >> 3) * tok_bs_bytes, bs_l1,
                                                tok_bs_bytes, vc);
                            }
                        }
                        if (dbl_bs) {
                            gdp_noc1_drain(wr_issued);
                        }
                        }();
                    }
                    sync_chip();
                }
                nc_prof_add(rank, 19u, wall_clock() - t_p1_all);
            }

            const uint32_t topk_dram = scr + kPfScrExpOut;
            // Compact (blk_id<<16 | mask16) encoding for <= 256K ctx; raw 2048 x uint32_t positions for > 256K..1.57M!
            const uint32_t topk_row_bytes = (max_blks_all <= 1023u) ? 4096u : 8192u;
            const uint32_t topk_ch_shard = (C_p1 >> 3) * topk_row_bytes;

            // Overflow-proof large-context (> 16,384 blks = > 262,144 toks, up to 98,304 blks = 1,572,864 toks)
            // MQA union builder shared by BOTH sp_idx Stage 2B and !sp_idx paths:
            //   - 32-bit block IDs in kMqaUnionBlks (up to 8,192 u32 entries = 32 KiB)
            //   - 12 KiB bitset (3,072 u32 = 98,304 blks) + 64 KiB O(1) open-addressed hash table (16,384 u32,
            //     packing (blk<<13)|u -> up to 524,287 blks, load <= 0.50!) inside kScoresHiL1
            //   - Guaranteed split fallback to 4-query chunks via topk_dram whenever n_union > 8,192 or um16 > 180 KiB
            //     (4 * 2048 = 8,192 blks -> 64 KiB <= 180 KiB, mathematically impossible to overflow!).
            auto run_large_ctx_mqa = [&](uint32_t tile_t0, uint32_t tile_nt, uint32_t tile_g_blk, uint32_t src_base_l1,
                                         uint32_t src_stride_u32, bool already_in_topk_dram, bool u8_mode = false,
                                         uint32_t u8_tl0 = 0u, uint32_t u8_q_all = 0u, uint32_t u8_o_send = 0u,
                                         uint32_t u8_qo_shard = 0u)
                __attribute__((noinline, optimize("Os"))) {
                constexpr uint32_t kLargeUmTmp = kScoresHiL1 + 0x00000u; // 180 KiB (0x0F4000..0x121000)
                constexpr uint32_t kLargeHtL1 = kScoresHiL1 + 0x2D000u;  //  64 KiB (0x121000..0x131000)
                constexpr uint32_t kLargeBuL1 = kScoresHiL1 + 0x3D000u;  //  12 KiB (0x131000..0x134000)
                constexpr uint32_t kHtSize = 16384u;
                constexpr uint32_t kHtMask = kHtSize - 1u;
                constexpr uint32_t kMaxUnion32 = 8192u; // 32 KiB / 4 B in kMqaUnionBlks
                const uint32_t um_cap_b = u8_mode ? kMqaUm16U8Bytes : kMqaUm16Bytes;
                static_assert(kLargeUmTmp + kMqaUm16Bytes <= kLargeHtL1, "kLargeUmTmp overlaps kLargeHtL1");
                static_assert(kLargeHtL1 + kHtSize * 4u <= kLargeBuL1, "kLargeHtL1 overlaps kLargeBuL1");
                static_assert(kLargeBuL1 + 3072u * 4u <= 0x157000u, "kLargeBuL1 overflows kScoresHiL1");
                static_assert(kMaxUnion32 * 4u <= (kMqaBlkToU - kMqaUnionBlks), "union_blks32 overflows kMqaUnionBlks");

                const uint32_t n_uwords = (tile_g_blk >> 5) + 1u;
                auto *union_blks32 = (uint32_t *)kMqaUnionBlks;
                auto *ht = (uint32_t *)kLargeHtL1;
                auto *bu = (uint32_t *)kLargeBuL1;

                auto ht_slot = [](uint32_t blk) -> uint32_t {
                    return ((blk * 2654435761u) >> 18) & kHtMask;
                };

                auto try_run_sub = [&](uint32_t sub_off, uint32_t sub_nt, uint32_t sub_src_l1, uint32_t sub_stride_u32,
                                       bool write_um_direct) -> bool {
                    for (uint32_t w = 0u; w < n_uwords; ++w) {
                        bu[w] = 0u;
                    }
                    for (uint32_t sq = 0u; sq < sub_nt; ++sq) {
                        const uint32_t pos_q = start_pos + tile_t0 + sub_off + sq;
                        if (pos_q + 1u <= NC_DSA_TOPK) {
                            const uint32_t fw = tile_g_blk >> 5;
                            for (uint32_t w = 0u; w < fw; ++w) {
                                bu[w] = 0xFFFFFFFFu;
                            }
                            bu[fw] |= (~0u >> (31u - (tile_g_blk & 31u)));
                        } else {
                            const auto *cp = (const uint32_t *)sub_src_l1 + sq * sub_stride_u32;
                            for (uint32_t i = 0u; i < NC_DSA_TOPK; i += 4u) {
                                const uint32_t b0 = cp[i + 0u] >> 4;
                                const uint32_t b1 = cp[i + 1u] >> 4;
                                const uint32_t b2 = cp[i + 2u] >> 4;
                                const uint32_t b3 = cp[i + 3u] >> 4;
                                bu[b0 >> 5] |= (1u << (b0 & 31u));
                                bu[b1 >> 5] |= (1u << (b1 & 31u));
                                bu[b2 >> 5] |= (1u << (b2 & 31u));
                                bu[b3 >> 5] |= (1u << (b3 & 31u));
                            }
                        }
                    }
                    uint32_t n_union = 0u;
                    for (uint32_t w = 0u; w < n_uwords; ++w) {
                        n_union += uint32_t(__builtin_popcount(bu[w]));
                    }
                    if (n_union > kMaxUnion32 || n_union * sub_nt * 2u > um_cap_b) {
                        return false;
                    }
                    for (uint32_t i = 0u; i < kHtSize; i += 4u) {
                        ht[i + 0u] = 0xFFFFFFFFu;
                        ht[i + 1u] = 0xFFFFFFFFu;
                        ht[i + 2u] = 0xFFFFFFFFu;
                        ht[i + 3u] = 0xFFFFFFFFu;
                    }
                    uint32_t u_idx = 0u;
                    for (uint32_t w = 0u; w < n_uwords; ++w) {
                        uint32_t bits = bu[w];
                        while (bits != 0u) {
                            const uint32_t tz = uint32_t(__builtin_ctz(bits));
                            const uint32_t blk = (w << 5) + tz;
                            bits &= (bits - 1u);
                            union_blks32[u_idx] = blk;
                            uint32_t s = ht_slot(blk);
                            while (ht[s] != 0xFFFFFFFFu) {
                                s = (s + 1u) & kHtMask;
                            }
                            ht[s] = (blk << 13) | u_idx;
                            ++u_idx;
                        }
                    }
                    auto *um_dst = (uint16_t *)(write_um_direct ? kMqaUm16 : kLargeUmTmp);
                    auto *um_dst32 = (uint32_t *)um_dst;
                    const uint32_t um_u32 = (n_union * sub_nt + 1u) >> 1;
                    for (uint32_t i = 0u; i < um_u32; ++i) {
                        um_dst32[i] = 0u;
                    }
                    for (uint32_t sq = 0u; sq < sub_nt; ++sq) {
                        const uint32_t pos_q = start_pos + tile_t0 + sub_off + sq;
                        if (pos_q + 1u <= NC_DSA_TOPK) {
                            for (uint32_t b = 0u; b < tile_g_blk; ++b) {
                                uint32_t s = ht_slot(b);
                                while ((ht[s] >> 13) != b) {
                                    s = (s + 1u) & kHtMask;
                                }
                                um_dst[(ht[s] & 0x1FFFu) * sub_nt + sq] = 0xFFFFu;
                            }
                            uint32_t s = ht_slot(tile_g_blk);
                            while ((ht[s] >> 13) != tile_g_blk) {
                                s = (s + 1u) & kHtMask;
                            }
                            um_dst[(ht[s] & 0x1FFFu) * sub_nt + sq] = uint16_t((1u << ((pos_q & 15u) + 1u)) - 1u);
                        } else {
                            const auto *cp = (const uint32_t *)sub_src_l1 + sq * sub_stride_u32;
                            uint16_t *um_col = um_dst + sq;
                            for (uint32_t i = 0u; i < NC_DSA_TOPK; ++i) {
                                const uint32_t p = cp[i];
                                const uint32_t b = p >> 4;
                                uint32_t s = ht_slot(b);
                                while ((ht[s] >> 13) != b) {
                                    s = (s + 1u) & kHtMask;
                                }
                                um_col[(ht[s] & 0x1FFFu) * sub_nt] |= uint16_t(1u << (p & 15u));
                            }
                        }
                    }
                    if (!write_um_direct) {
                        pf_copy_u32_x4((uint32_t *)kMqaUm16, um_dst32, um_u32);
                    }
                    if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                        dsa_st.attn_blks_read += uint64_t(n_union);
                    }
                    run_mqa_group(tile_t0 + sub_off, sub_nt, n_union, union_blks32, (const uint16_t *)kMqaUm16, 8u,
                                  0u, true, u8_mode, u8_tl0 + sub_off, u8_q_all, u8_o_send, u8_qo_shard);
                    return true;
                };

                if (try_run_sub(0u, tile_nt, src_base_l1, src_stride_u32, already_in_topk_dram)) {
                    return;
                }
                if (!already_in_topk_dram) {
                    uint32_t wr_tk = PHYS_RD32(kNoc1WrAck);
                    uint32_t wr_tgt[4] = {wr_tk, wr_tk, wr_tk, wr_tk};
                    uint32_t wr_n = 0u;
                    for (uint32_t q = 0u; q < tile_nt; ++q) {
                        if (start_pos + tile_t0 + q + 1u <= NC_DSA_TOPK) {
                            continue;
                        }
                        if (wr_n >= 4u) {
                            while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_tgt[wr_n & 3u]) < 0) {
                            }
                        }
                        const uint32_t tt = tile_t0 + q;
                        gdp_noc1_write_chunked(c.dram_noc1[tt & 7u], topk_dram + (tt >> 3) * 8192u,
                                               src_base_l1 + q * src_stride_u32 * 4u, 8192u, vc, wr_tk);
                        wr_tgt[wr_n & 3u] = wr_tk;
                        ++wr_n;
                    }
                    if (wr_n > 0u) {
                        gdp_noc1_drain(wr_tk);
                    }
                }
                for (uint32_t off = 0u; off < tile_nt; off += 4u) {
                    const uint32_t sub_nt = (tile_nt - off < 4u) ? (tile_nt - off) : 4u;
                    uint32_t rd_k = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t sq = 0u; sq < sub_nt; ++sq) {
                        const uint32_t tt = tile_t0 + off + sq;
                        if (start_pos + tt + 1u <= NC_DSA_TOPK) {
                            continue;
                        }
                        noc0_read_chunked(c.dram_noc0[tt & 7u], topk_dram + (tt >> 3) * 8192u,
                                          kScoresLoL1 + sq * 8192u, 8192u, 8u + sq, vc, rd_k);
                    }
                    gdp_noc0_drain(rd_k);
                    FENCE();
                    try_run_sub(off, sub_nt, kScoresLoL1, NC_DSA_TOPK, true);
                }
            };

            // =========================================================================
            // PHASE 2 (100% DYNAMIC WORK-STEALING, ZERO INTER-WAVE sync_chip!):
            //   - sp_idx == true: Stage 2A shards Pass 2 rescore + Top-2048 across 4 chips (C/4 tok/chip,
            //     max 10 tok/core on 120c, 12 on 100c) -> ERISC1 AllGather -> Stage 2B G=16 MQA on all C tok!
            //   - sp_idx == false: single-chip/small-C fused Pass 2 + MQA (240x16 + 64x4 LPT tiles)!
            // =========================================================================
            uint32_t n_groups = 0u;
            if (sp_idx) {
                const uint32_t n_blk16 = C_p1 >> 4;
                auto blk16_t0 = [&](uint32_t b) -> uint32_t {
                    return sp_cyclic ? (((((b >> 3) << 2) | c.chip_rank) << 7) | ((b & 7u) << 4))
                                     : (t_p1_base + (b << 4));
                };
                if (n_blk16 * 2u > nc) {
                    if (nc >= n_blk16 + 48u) {
                        const uint32_t n_10 = nc - n_blk16; // 56 on 120c @ C=4096 -> max 10 tok/core!
                        for (uint32_t b = 0u; b < n_10; ++b) {
                            tiles[n_groups++] = {uint16_t(blk16_t0(b)), 10u};
                        }
                        for (uint32_t b = n_10; b < n_blk16; ++b) {
                            tiles[n_groups++] = {uint16_t(blk16_t0(b)), 8u};
                        }
                        for (uint32_t b = 0u; b < n_10; ++b) {
                            tiles[n_groups++] = {uint16_t(blk16_t0(b) + 10u), 6u};
                        }
                        for (uint32_t b = n_10; b < n_blk16; ++b) {
                            tiles[n_groups++] = {uint16_t(blk16_t0(b) + 8u), 4u};
                            tiles[n_groups++] = {uint16_t(blk16_t0(b) + 12u), 4u};
                        }
                    } else {
                        // Harvested 100c @ C=4096: 64x12 + 64x4 -> max 12 tok/core!
                        for (uint32_t b = 0u; b < n_blk16; ++b) {
                            tiles[n_groups++] = {uint16_t(blk16_t0(b)), 12u};
                        }
                        for (uint32_t b = 0u; b < n_blk16; ++b) {
                            tiles[n_groups++] = {uint16_t(blk16_t0(b) + 12u), 4u};
                        }
                    }
                } else if (n_blk16 * 4u <= nc) {
                    for (uint32_t b = 0u; b < n_blk16; ++b) {
                        const uint32_t bt0 = blk16_t0(b);
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            tiles[n_groups++] = {uint16_t(bt0 + s * 4u), 4u};
                        }
                    }
                } else {
                    for (uint32_t b = 0u; b < n_blk16; ++b) {
                        const uint32_t bt0 = blk16_t0(b);
                        tiles[n_groups++] = {uint16_t(bt0), 8u};
                        tiles[n_groups++] = {uint16_t(bt0 + 8u), 8u};
                    }
                }
                if (C_eff < C) {
                    uint32_t n_valid = 0u;
                    for (uint32_t g = 0u; g < n_groups; ++g) {
                        const uint32_t gt0 = tiles[g].t0;
                        if (gt0 < C_eff) {
                            const uint32_t gnt = (gt0 + tiles[g].n_tok <= C_eff) ? tiles[g].n_tok : (C_eff - gt0);
                            tiles[n_valid++] = {uint16_t(gt0), uint16_t(gnt)};
                        }
                    }
                    n_groups = n_valid;
                }
            } else {
                const uint32_t full16_target = ((C_eff >> 4) / nc) * nc;
                uint32_t full16_emitted = 0u;
                for (uint32_t t = 0u; t < C_eff;) {
                    const uint32_t rem_blk = 16u - ((start_pos + t) & 15u);
                    uint32_t nt = (C_eff - t < rem_blk) ? (C_eff - t) : rem_blk;
                    if (nt == 16u && full16_emitted < full16_target) {
                        ++full16_emitted;
                    } else if (full16_emitted >= full16_target) {
                        const uint32_t rem_tok = C_eff - t;
                        const uint32_t cap = (rem_tok > 4u * nc) ? 8u : 4u;
                        if (nt > cap) {
                            nt = cap;
                        }
                    }
                    tiles[n_groups++] = {uint16_t(t), uint16_t(nt)};
                    t += nt;
                }
            }
            if (rank == 0u) {
                *(volatile uint32_t *)kWsCtrL1 = 0u;
                FENCE();
            }
            sync_chip();

            for (;;) {
                const uint32_t gi = noc0_atomic_inc_get(c.lead_coord, kWsCtrL1, kWsRetL1);
                if (gi >= n_groups) {
                    break;
                }
                const uint32_t t_p2_0 = wall_clock();
                const uint32_t t0 = uint32_t(tiles[gi].t0);
                const uint32_t n_tok = uint32_t(tiles[gi].n_tok);
                const uint32_t n_grp_raw = (n_tok + 1u) >> 1;
                const uint32_t n_packs = (n_grp_raw + 1u) >> 1;
                // Pad n_grp to even so 75u ALWAYS runs the FMA PAIR_A+PAIR_B path (bit-exact with G=16!)
                const uint32_t n_grp = (n_tok <= 16u) ? (n_packs << 1) : n_grp_raw;
                const uint32_t blk_stride_f = n_packs * 64u;
                const uint32_t g_blk = (start_pos + t0) >> 4;
                const uint32_t p2_paged_end = commit ? ((g_blk < p1_end) ? g_blk : p1_end) : start_blk;
                const uint32_t q_mid = (n_tok >= 2u) ? (n_tok >> 1) : n_tok;

                load_tile_q_w_idx(t0, n_tok, n_grp, kQTiledL1, kAuxL1, kBf16TmpL1, true, kQTiledL1 + 0x4000u,
                                  kP2W75L1);

                // Read n_tok survival bitsets (<= 16 KiB total!) from kPfScrABlk into kScoresLoL1!
                for (uint32_t q0 = 0u; q0 < n_tok; q0 += 4u) {
                    const uint32_t sub = (n_tok - q0 < 4u) ? (n_tok - q0) : 4u;
                    uint32_t rd_b = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t j = 0u; j < sub; ++j) {
                        const uint32_t tt = t0 + q0 + j;
                        noc0_read_chunked(c.dram_noc0[tt & 7u], bs_dram_base + (tt >> 3) * tok_bs_bytes,
                                          kScoresLoL1 + (q0 + j) * tok_bs_bytes, tok_bs_bytes, 8u + j, vc, rd_b);
                    }
                    gdp_noc0_drain(rd_b);
                }

                uint16_t c_lb[16]{};
                const uint32_t *bs_q[16]{};
                const uint32_t n_gwords = (p2_paged_end + 31u) >> 5;
                auto *union_w = (uint32_t *)kBf16TmpL1;
                for (uint32_t w = 0u; w < n_gwords; ++w) {
                    union_w[w] = 0u;
                }
                for (uint32_t q = 0u; q < n_tok; ++q) {
                    const auto *row = (const uint32_t *)(kScoresLoL1 + q * tok_bs_bytes);
                    c_lb[q] = uint16_t(row[0]);
                    bs_q[q] = row + 1u;
                    if (c_lb[q] != 0xFFFFu) {
                        const uint32_t *bq = bs_q[q];
                        for (uint32_t w = 0u; w < n_gwords; ++w) {
                            union_w[w] |= bq[w];
                        }
                    }
                }

                auto *p2_blks = (uint32_t *)kP2BlksL1;
                auto *p2_qmask = (uint32_t *)kP2QmaskL1;
                uint32_t w_cur = 0u;
                uint32_t w_bit_mask = 0xFFFFFFFFu;
                uint32_t n_p2 = 0u;
                while (w_cur < n_gwords && n_p2 < kP2BlksCap) {
                    uint32_t bits = union_w[w_cur] & w_bit_mask;
                    if (bits == 0u) {
                        ++w_cur;
                        w_bit_mask = 0xFFFFFFFFu;
                        continue;
                    }
                    uint32_t bw[16];
                    for (uint32_t q = 0u; q < n_tok; ++q) {
                        bw[q] = (c_lb[q] != 0xFFFFu) ? bs_q[q][w_cur] : 0u;
                    }
                    while (bits != 0u && n_p2 < kP2BlksCap) {
                        const uint32_t tz = uint32_t(__builtin_ctz(bits));
                        const uint32_t blk = (w_cur << 5) + tz;
                        bits &= (bits - 1u);
                        if (blk >= p2_paged_end) {
                            bits = 0u;
                            break;
                        }
                        const uint32_t mask = 1u << tz;
                        uint32_t qm = 0u;
                        for (uint32_t q = 0u; q < n_tok; ++q) {
                            if ((bw[q] & mask) != 0u) {
                                qm |= (1u << q);
                            }
                        }
                        p2_blks[n_p2] = blk;
                        p2_qmask[n_p2] = qm;
                        ++n_p2;
                    }
                    if (bits == 0u) {
                        ++w_cur;
                        w_bit_mask = 0xFFFFFFFFu;
                    } else {
                        w_bit_mask = bits;
                    }
                }

                // 2c. Initialize candidate pools in kScoresLoL1 (now 100% free!) + kNcCandOrdL1 with exact tau_lb!
                // On sp_idx (n_tok<=10 on 120c, <=12 on 100c), cap_lo/cap_hi allow up to 6,544/5,456 candidates/q
                // (vs old artificial 3,840 clamp!), eliminating mid-stream compactions during rescore!
                const uint32_t n_nc = n_tok - q_mid;
                const uint32_t cap_lo = (393216u / ((n_tok + q_mid) * 4u)) & ~15u;
                const uint32_t cap_hi = (n_nc > 0u) ? ((kNcCandOrdBytes / (n_nc * 4u)) & ~15u) : 8192u;
                uint32_t cand_cap = (cap_lo < cap_hi) ? cap_lo : cap_hi;
                if (cand_cap > 8192u) {
                    cand_cap = 8192u;
                }
                const uint32_t cand_pos_l1 = kScoresLoL1;
                const uint32_t brisc_ord_l1 = kScoresLoL1 + n_tok * cand_cap * 4u;
                const uint32_t ncrisc_ord_l1 = kNcCandOrdL1;
                auto *topk_state = (PfDsaTopkQ *)kTopkStateL1;

                for (uint32_t q = 0u; q < n_tok; ++q) {
                    uint32_t ord_lo = 0u, ord_hi = 0u;
                    if (c_lb[q] != 0xFFFFu && c_lb[q] > 0u) {
                        pf_dsa_bin11_ord_range(c_lb[q], ord_lo, ord_hi);
                    }
                    topk_state[q] = {ord_lo, 0xFFFFFFFFu, 0u, start_pos + t0 + q + 1u};
                }
                if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                    if (!sp_idx) {
                        dsa_st.groups += 1ull;
                        dsa_st.toks += uint64_t(n_tok);
                    }
                    dsa_st.surv_union += uint64_t(n_p2);
                    uint64_t spq = 0ull;
                    for (uint32_t i = 0u; i < n_p2; ++i) {
                        spq += uint64_t(__builtin_popcount(p2_qmask[i]));
                    }
                    dsa_st.surv_perq += spq;
                    if (rank == 0u) {
                        pf_detail_prof().dsa_p2_cyc_prep += uint64_t(wall_clock() - t_p2_0);
                    }
                }
                const uint32_t t_p2_res0 = wall_clock();

                auto launch_ncrisc_p2 = [&](uint32_t scores_addr, uint32_t off, uint32_t cnt,
                                            uint32_t flags) -> uint32_t {
                    volatile NcPfNcriscMb &ncm = pf_ncrisc_mb();
                    ncm.src_l1 = scores_addr;
                    ncm.dst_l1 = kP2BlksL1 + off * 4u;
                    ncm.items_l1 = cand_pos_l1;
                    ncm.exp_out_dram = ncrisc_ord_l1;
                    ncm.bs = q_mid;
                    ncm.rg = n_tok;
                    ncm.vc = cnt;
                    ncm._pad0 = flags;
                    ncm.dram_noc1[0] = blk_stride_f;
                    ncm.dram_noc1[2] = cand_cap;
                    ncm.dram_noc1[3] = kTopkStateL1;
                    ncm.dram_noc1[4] = kP2QmaskL1 + off * 4u;
                    return pf_ncrisc_issue(NC_PF_NC_OP_DSA_STREAM);
                };

                auto run_p2_5r = [&](uint32_t scores_addr, uint32_t off, uint32_t cnt, uint32_t flags) {
                    uint32_t nc_seq = 0u;
                    const bool use_nc = (q_mid < n_tok);
                    if (use_nc) {
                        nc_seq = launch_ncrisc_p2(scores_addr, off, cnt, flags);
                    }
                    if (q_mid > 0u) {
                        pf_dsa_p2_stream_slice((const uint32_t *)scores_addr, p2_blks + off, p2_qmask + off,
                                               blk_stride_f, cnt, 0u, q_mid, cand_pos_l1, brisc_ord_l1, cand_cap,
                                               topk_state, flags);
                    }
                    if (use_nc) {
                        pf_ncrisc_wait(nc_seq);
                    }
                };

                // 2d. Single-Launch Streaming Multi-Chunk 75u (mode | 128u) + 5-RISC overlap + per-query DRAM pump!
                // Eliminates (n_c - 1) TRISC launches, W_75 reloads, REPLAY recordings, mvmul_ops builds & join stalls.
                auto run_p2_stream_batch = [&](uint32_t n_batch) __attribute__((noinline, optimize("Os"))) {
                    const uint32_t n_c = (n_batch + kP2Chunk - 1u) / kP2Chunk;
                    const uint32_t cnt0 = (n_batch < kP2Chunk) ? n_batch : kP2Chunk;
                    read_p2_kidx_batch(p2_blks, cnt0, kP2Kidx0);

                    uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
                    volatile NcPfMixerDesc &d = mixer_op_desc();
                    d.mode = 2u | 128u; // streaming multi-chunk 75u (n_grp<=8, kP2Chunk=24 divisible by B_k=4 and 3!)
                    d.p0 = n_batch;
                    d.p1 = n_grp;
                    d.p2 = 2176u;
                    d.p3 = (kP2Chunk << 16) | (n_packs * 256u);
                    d.addr0 = kQTiledL1;
                    d.addr1 = kP2Kidx0;
                    d.addr2 = kP2Scores0;
                    d.addr3 = kP2Kidx1;
                    d.addr4 = kP2W75L1;
                    d.addr5 = kP2Scores1;
                    d.slot_flags[0] = 0u;
                    pf_launch_mixer_op(NC_PF_TRISC_DSA_IDX_BMM_64, s0, s1, s2);
                    d.w_ready = 1u; // chunk 0 already in kP2Kidx0 (must set AFTER pf_launch_mixer_op!)
                    FENCE();

                    for (uint32_t ci = 0u; ci < n_c; ++ci) {
                        const uint32_t nxt_k = (ci & 1u) ? kP2Kidx0 : kP2Kidx1;
                        const uint32_t prev_sc = (ci & 1u) ? kP2Scores0 : kP2Scores1;

                        uint32_t nc_seq = 0u;
                        const uint32_t prev_off = (ci - 1u) * kP2Chunk;
                        const bool use_nc = (ci > 0u) && (q_mid < n_tok);
                        if (use_nc) {
                            nc_seq = launch_ncrisc_p2(prev_sc, prev_off, kP2Chunk, 0u);
                        }

                        const uint32_t noff = (ci + 1u) * kP2Chunk;
                        const uint32_t ncnt =
                            (ci + 1u < n_c) ? ((n_batch - noff < kP2Chunk) ? (n_batch - noff) : kP2Chunk) : 0u;
                        uint32_t p2_issued = 0u, p2_landed = 0u;
                        uint32_t p2_rd_cur = PHYS_RD32(kNoc0RdResp);
                        uint32_t p2_rd_tgt[8]{};
                        bool nxt_posted = (ncnt == 0u);
                        auto pump_p2 = [&](bool drain_all) {
                            if (nxt_posted) {
                                return;
                            }
                            if (ci >= 1u && d.w_free < ci) {
                                if (!drain_all) {
                                    return;
                                }
                                while (d.w_free < ci) {
                                    FENCE();
                                }
                            }
                            while (p2_landed < p2_issued) {
                                const uint32_t ls = p2_landed & 7u;
                                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - p2_rd_tgt[ls]) >= 0 && noc_id_idle(kNoc0, 8u + ls)) {
                                    ++p2_landed;
                                } else if (drain_all) {
                                    continue;
                                } else {
                                    break;
                                }
                            }
                            while (p2_issued < ncnt && (p2_issued - p2_landed) < 6u) {
                                const uint32_t slot = p2_issued & 7u;
                                const uint32_t blk = p2_blks[noff + p2_issued];
                                const uint32_t page_id = pt_row[blk >> 4];
                                const uint32_t bip = blk & 15u;
                                const uint32_t addr = ld.state_primary_addr + page_id * ld.state_primary_stride +
                                                      (bip >> 3) * NC_DSA_BLK_BYTES + 8704u;
                                noc0_read_chunked(c.dram_noc0[bip & 7u], addr, nxt_k + p2_issued * 2176u, 2176u,
                                                  8u + slot, vc, p2_rd_cur);
                                p2_rd_tgt[slot] = p2_rd_cur;
                                ++p2_issued;
                            }
                            if (p2_landed == ncnt) {
                                FENCE();
                                d.w_ready = ci + 2u;
                                FENCE();
                                nxt_posted = true;
                            }
                        };
                        pump_p2(false);

                        if (ci > 0u && q_mid > 0u) {
                            for (uint32_t qb = 0u; qb < q_mid; ++qb) {
                                pf_dsa_p2_stream_slice((const uint32_t *)prev_sc, p2_blks + prev_off,
                                                       p2_qmask + prev_off, blk_stride_f, kP2Chunk, qb, qb + 1u,
                                                       cand_pos_l1, brisc_ord_l1 + qb * cand_cap * 4u, cand_cap,
                                                       topk_state, 0u);
                                pump_p2(false);
                            }
                        }
                        if (use_nc) {
                            pf_ncrisc_wait(nc_seq);
                        }
                        if (ci > 0u) {
                            FENCE();
                            d.slot_flags[0] = ci; // release prev_sc slot for TRISC2!
                            FENCE();
                        }
                        while (d.out_ready <= ci) {
                            pump_p2(false);
                            FENCE();
                        }
                        while (!nxt_posted) {
                            pump_p2(true);
                        }
                    }

                    pf_wait_mixer_op(s0, s1, s2);
                    FENCE();
                    const uint32_t last_ci = n_c - 1u;
                    const uint32_t last_off = last_ci * kP2Chunk;
                    const uint32_t last_cnt = n_batch - last_off;
                    const uint32_t last_sc = (last_ci & 1u) ? kP2Scores1 : kP2Scores0;
                    run_p2_5r(last_sc, last_off, last_cnt, 0u);
                };

                if (n_p2 > 0u) {
                    run_p2_stream_batch(n_p2);
                }
                // Overflow-proof continuation when > kP2BlksCap (12,288) blocks survive (zero truncation!):
                // Each 384-word window has <= 12,288 bits (fits kP2BlksCap in 1 batch) & <= 24 KiB in kP2Kidx0!
                while (w_cur < n_gwords) {
                    const uint32_t w_base = w_cur;
                    const uint32_t w_rem = n_gwords - w_base;
                    const uint32_t w_win = (w_rem < 384u) ? w_rem : 384u;
                    auto *win_bs = (uint32_t *)kP2Kidx0;
                    for (uint32_t q = 0u; q < n_tok; ++q) {
                        if (c_lb[q] == 0xFFFFu) {
                            continue;
                        }
                        const uint32_t tt = t0 + q;
                        noc0_read_sync(c.dram_noc0[tt & 7u], bs_dram_base + (tt >> 3) * tok_bs_bytes, kP2Kidx1,
                                       tok_bs_bytes);
                        const auto *src_w = (const uint32_t *)kP2Kidx1 + 1u + w_base;
                        auto *dst_w = win_bs + q * w_win;
                        for (uint32_t j = 0u; j < w_win; ++j) {
                            dst_w[j] = src_w[j];
                        }
                    }
                    uint32_t n_more = 0u;
                    while (w_cur < w_base + w_win && n_more < kP2BlksCap) {
                        const uint32_t wi = w_cur - w_base;
                        uint32_t bits = union_w[w_cur] & w_bit_mask;
                        if (bits == 0u) {
                            ++w_cur;
                            w_bit_mask = 0xFFFFFFFFu;
                            continue;
                        }
                        uint32_t bw[16];
                        for (uint32_t q = 0u; q < n_tok; ++q) {
                            bw[q] = (c_lb[q] != 0xFFFFu) ? win_bs[q * w_win + wi] : 0u;
                        }
                        while (bits != 0u && n_more < kP2BlksCap) {
                            const uint32_t tz = uint32_t(__builtin_ctz(bits));
                            const uint32_t blk = (w_cur << 5) + tz;
                            bits &= (bits - 1u);
                            if (blk >= p2_paged_end) {
                                bits = 0u;
                                break;
                            }
                            const uint32_t mask = 1u << tz;
                            uint32_t qm = 0u;
                            for (uint32_t q = 0u; q < n_tok; ++q) {
                                if ((bw[q] & mask) != 0u) {
                                    qm |= (1u << q);
                                }
                            }
                            p2_blks[n_more] = blk;
                            p2_qmask[n_more] = qm;
                            ++n_more;
                        }
                        if (bits == 0u) {
                            ++w_cur;
                            w_bit_mask = 0xFFFFFFFFu;
                        } else {
                            w_bit_mask = bits;
                        }
                    }
                    if (n_more > 0u) {
                        run_p2_stream_batch(n_more);
                    }
                }

                // 2e. Boundary + uncommitted intra-chunk blocks [p2_paged_end .. g_blk] (ONLY 1 blk when commit!)
                auto append_boundary_q = [&](uint32_t q, const uint32_t *sp, uint32_t j0, uint32_t vcnt) {
                    PfDsaTopkQ &qs = topk_state[q];
                    if (qs.nav <= NC_DSA_TOPK) {
                        return;
                    }
                    auto *cpos = (uint32_t *)cand_pos_l1 + q * cand_cap;
                    auto *cord = (q < q_mid) ? ((uint32_t *)brisc_ord_l1 + q * cand_cap)
                                             : ((uint32_t *)ncrisc_ord_l1 + (q - q_mid) * cand_cap);
                    uint32_t q_cnt = qs.cnt;
                    uint32_t tau_o = qs.tau_ord;
                    uint32_t tau_p = qs.tau_max_pos;
                    if (q_cnt + 16u > cand_cap) {
                        pf_dsa_compact_top2048(cord, cpos, q_cnt, tau_o, tau_p);
                        q_cnt = NC_DSA_TOPK;
                    }
                    for (uint32_t k = 0u; k < vcnt; ++k) {
                        const uint32_t u = sp[k];
                        const uint32_t o = u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u);
                        const uint32_t p = j0 + k;
                        if (o > tau_o || (o == tau_o && p < tau_p)) {
                            cord[q_cnt] = o;
                            cpos[q_cnt] = p;
                            ++q_cnt;
                        }
                    }
                    qs.cnt = q_cnt;
                    qs.tau_ord = tau_o;
                    qs.tau_max_pos = tau_p;
                };

                for (uint32_t b0 = p2_paged_end; b0 <= g_blk; b0 += kP2Chunk) {
                    const uint32_t bcnt = (g_blk - b0 + 1u < kP2Chunk) ? (g_blk - b0 + 1u) : kP2Chunk;
                    const uint32_t b_end_pos = ((b0 + bcnt) << 4 <= end_pos) ? ((b0 + bcnt) << 4) : end_pos;
                    run_idx_bmm_ring(nullptr, b0, bcnt, g_blk, b_end_pos, n_grp, kP2Scores0, kQTiledL1 + 0x4000u);
                    const auto *sc_u32 = (const uint32_t *)kP2Scores0;
                    for (uint32_t j = 0u; j < bcnt; ++j) {
                        const uint32_t blk = b0 + j;
                        const uint32_t j0 = blk << 4;
                        const uint32_t *blk_sc = sc_u32 + j * blk_stride_f;
                        for (uint32_t q = 0u; q < n_tok; ++q) {
                            const uint32_t pos_q = start_pos + t0 + q;
                            const uint32_t vcnt = (blk == g_blk) ? ((pos_q & 15u) + 1u) : 16u;
                            append_boundary_q(q, blk_sc + q * 16u, j0, vcnt);
                        }
                    }
                }

                // 2f. Final 5-RISC exact compaction -> 100% BIT-EXACT Top-2048 in cand_pos[q][0..2047]!
                const uint32_t t_p2_cmp0 = wall_clock();
                if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                    pf_detail_prof().dsa_p2_cyc_rescore += uint64_t(t_p2_cmp0 - t_p2_res0);
                }
                run_p2_5r(0u, 0u, 0u, 1u);
                const uint32_t t_p2_cmp1 = wall_clock();
                if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                    pf_detail_prof().dsa_p2_cyc_compact += uint64_t(t_p2_cmp1 - t_p2_cmp0);
                }
                nc_prof_add(rank, 20u, t_p2_cmp1 - t_p2_0);

                if (sp_idx) {
                    const uint32_t t_wr0 = wall_clock();
                    if (large_ctx) {
                        // Large-context (> 256K..1.57M) Stage 2A: DMA raw 2048 x uint32_t positions (8 KiB/tok) directly
                        // to topk_dram (zero 16-bit block ID wrap, <= 4 in-flight NOC1 writes per Hard Law #1!).
                        uint32_t wr_tk = PHYS_RD32(kNoc1WrAck);
                        uint32_t all_tgt[4] = {wr_tk, wr_tk, wr_tk, wr_tk};
                        uint32_t wr_n = 0u;
                        for (uint32_t q = 0u; q < n_tok; ++q) {
                            const uint32_t tt = t0 + q;
                            if (start_pos + tt + 1u <= NC_DSA_TOPK) {
                                continue;
                            }
                            if (wr_n >= 4u) {
                                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - all_tgt[wr_n & 3u]) < 0) {
                                }
                            }
                            const uint32_t dram_dst = topk_dram + (tt >> 3) * topk_row_bytes;
                            gdp_noc1_write_chunked(c.dram_noc1[tt & 7u], dram_dst, cand_pos_l1 + q * cand_cap * 4u,
                                                   8192u, vc, wr_tk);
                            all_tgt[wr_n & 3u] = wr_tk;
                            ++wr_n;
                        }
                        if (wr_n > 0u) {
                            gdp_noc1_drain(wr_tk);
                        }
                        const uint32_t d_wr = wall_clock() - t_wr0;
                        nc_prof_add(rank, 20u, d_wr);
                        if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                            pf_detail_prof().dsa_p2_cyc_compact += uint64_t(d_wr);
                        }
                        continue;
                    }
                    // 50/50 BRISC + NCRISC Stage 2A Top-2048 -> (blk_id<<16 | mask16) pack with (cur_b, cur_m) coalescing!
                    // Dead Pass-2 kScoresHiL1 (396 KiB):
                    //   BRISC [0x00000..0x15000): tok_m_b(64K) + tok_b_b(4K) + l1_pk_b[2](16K)
                    //   NCRISC [0x18000..0x39020): tok_m_n(64K) + tok_b_n(4K) + l1_pk_n[8](64K) + wr_bytes_n[8](32B)
                    // Hard Law #1: ONLY BRISC issues NOC1 DRAM writes!
                    constexpr uint32_t kNcS2aWs = kScoresHiL1 + 0x18000u;
                    static_assert(kNcS2aWs + 0x21020u <= 0x157000u, "Stage 2A 5-RISC pack overflows L1");
                    const bool use_nc_pk = (q_mid < n_tok) && ((n_tok - q_mid) <= 8u);
                    const uint32_t q_br_end = use_nc_pk ? q_mid : n_tok;
                    uint32_t pk_seq = 0u;
                    volatile NcPfNcriscMb &ncm_pk = pf_ncrisc_mb();
                    if (use_nc_pk) {
                        ncm_pk.src_l1 = cand_pos_l1;
                        ncm_pk.dst_l1 = kNcS2aWs;
                        ncm_pk.bs = q_mid;
                        ncm_pk.rg = n_tok;
                        ncm_pk._pad0 = 0u;
                        ncm_pk.dram_noc1[0] = cand_cap;
                        ncm_pk.dram_noc1[1] = start_pos + t0;
                        ncm_pk.dram_noc1[2] = g_blk;
                        pk_seq = pf_ncrisc_issue(14u); // kNcOpDsaS2aPack
                    }

                    auto *__restrict__ tok_m = (uint16_t *)(kScoresHiL1 + 0x00000u);
                    auto *__restrict__ tok_b = (uint16_t *)(kScoresHiL1 + 0x10000u);
                    const uint32_t n_zm = (g_blk + 2u) >> 1;
                    auto *__restrict__ tm32 = (uint32_t *)tok_m;
                    uint32_t zi = 0u;
                    for (; zi + 4u <= n_zm; zi += 4u) {
                        tm32[zi + 0u] = 0u;
                        tm32[zi + 1u] = 0u;
                        tm32[zi + 2u] = 0u;
                        tm32[zi + 3u] = 0u;
                    }
                    for (; zi < n_zm; ++zi) {
                        tm32[zi] = 0u;
                    }
                    uint32_t wr_tk = PHYS_RD32(kNoc1WrAck);
                    uint32_t all_tgt[4] = {wr_tk, wr_tk, wr_tk, wr_tk};
                    uint32_t br_tgt[2] = {wr_tk, wr_tk};
                    uint32_t wr_n = 0u;
                    uint32_t br_wr_n = 0u;
                    uint32_t nc_wr_sq = 0u;
                    const uint32_t n_nc_pk = use_nc_pk ? (n_tok - q_mid) : 0u;
                    const auto *wr_b_nc = (const volatile uint32_t *)(kNcS2aWs + 0x21000u);
                    auto issue_s2a_wr = [&](uint32_t tt, uint32_t src_l1, uint32_t wr_bytes) {
                        // Strictly <= 4 < 8 in-flight NOC1 DRAM writes (Hard Law #1)!
                        if (wr_n >= 4u) {
                            while ((int32_t)(PHYS_RD32(kNoc1WrAck) - all_tgt[wr_n & 3u]) < 0) {
                            }
                        }
                        const uint32_t dram_dst = topk_dram + (tt >> 3) * topk_row_bytes;
                        gdp_noc1_write_chunked(c.dram_noc1[tt & 7u], dram_dst, src_l1, wr_bytes, vc, wr_tk);
                        all_tgt[wr_n & 3u] = wr_tk;
                        ++wr_n;
                    };
                    auto pump_nc_wr = [&](bool wait_all) {
                        while (nc_wr_sq < n_nc_pk) {
                            if (ncm_pk._pad0 <= nc_wr_sq) {
                                if (!wait_all) {
                                    break;
                                }
                                FENCE();
                                continue;
                            }
                            FENCE();
                            const uint32_t wr_bytes = wr_b_nc[nc_wr_sq];
                            if (wr_bytes > 0u) {
                                issue_s2a_wr(t0 + q_mid + nc_wr_sq, kNcS2aWs + 0x11000u + nc_wr_sq * 8192u, wr_bytes);
                            }
                            ++nc_wr_sq;
                        }
                    };
                    for (uint32_t q = 0u; q < q_br_end; ++q) {
                        pump_nc_wr(false);
                        const uint32_t tt = t0 + q;
                        if (start_pos + tt + 1u <= NC_DSA_TOPK) {
                            continue;
                        }
                        const uint32_t sl = br_wr_n & 1u;
                        if (br_wr_n >= 2u) {
                            while ((int32_t)(PHYS_RD32(kNoc1WrAck) - br_tgt[sl]) < 0) {
                            }
                        }
                        const uint32_t l1_pk = kScoresHiL1 + 0x11000u + sl * 8192u;
                        const auto *__restrict__ src32 = (const uint32_t *)cand_pos_l1 + q * cand_cap;
                        uint32_t nb = 0u;
                        uint32_t cur_b = ~0u;
                        uint32_t cur_m = 0u;
                        auto flush_bm = [&](uint32_t b, uint32_t mask) {
                            const uint32_t prev = tok_m[b];
                            if (prev == 0u) {
                                tok_b[nb++] = uint16_t(b);
                            }
                            tok_m[b] = uint16_t(prev | mask);
                        };
                        for (uint32_t i = 0u; i < NC_DSA_TOPK; i += 4u) {
                            const uint32_t ps[4] = {src32[i + 0u], src32[i + 1u], src32[i + 2u], src32[i + 3u]};
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const uint32_t p = ps[j];
                                const uint32_t b = p >> 4;
                                const uint32_t bit = 1u << (p & 15u);
                                if (b == cur_b) {
                                    cur_m |= bit;
                                } else {
                                    if (cur_b != ~0u) {
                                        flush_bm(cur_b, cur_m);
                                    }
                                    cur_b = b;
                                    cur_m = bit;
                                }
                            }
                        }
                        if (cur_b != ~0u) {
                            flush_bm(cur_b, cur_m);
                        }
                        auto *__restrict__ dst32 = (uint32_t *)l1_pk;
                        uint32_t wr_bytes = 0u;
                        if (nb < NC_DSA_TOPK) {
                            // Low 16 bits == 0 distinguishes header word from valid (blk<<16 | nonzero mask16)!
                            dst32[0] = (nb << 16);
                            for (uint32_t k = 0u; k < nb; ++k) {
                                const uint32_t b = uint32_t(tok_b[k]);
                                dst32[1u + k] = (b << 16) | uint32_t(tok_m[b]);
                                tok_m[b] = 0u;
                            }
                            wr_bytes = (((nb + 1u) * 4u) + 63u) & ~63u;
                        } else {
                            for (uint32_t k = 0u; k < NC_DSA_TOPK; ++k) {
                                const uint32_t b = uint32_t(tok_b[k]);
                                dst32[k] = (b << 16) | uint32_t(tok_m[b]);
                                tok_m[b] = 0u;
                            }
                            wr_bytes = 8192u;
                        }
                        FENCE();
                        issue_s2a_wr(tt, l1_pk, wr_bytes);
                        br_tgt[sl] = wr_tk;
                        ++br_wr_n;
                    }
                    if (use_nc_pk) {
                        pump_nc_wr(true);
                        pf_ncrisc_wait(pk_seq);
                    }
                    if (wr_n > 0u) {
                        gdp_noc1_drain(wr_tk);
                    }
                    const uint32_t d_wr = wall_clock() - t_wr0;
                    nc_prof_add(rank, 20u, d_wr);
                    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                        pf_detail_prof().dsa_p2_cyc_compact += uint64_t(d_wr);
                    }
                    continue;
                }

                if (large_ctx) {
                    run_large_ctx_mqa(t0, n_tok, g_blk, cand_pos_l1, cand_cap, false);
                    continue;
                }

                // Step 3: Shared-KV L1-Batched DSA_MQA_FAST (1 aligned group <= 16 tok <= 4 sub-tiles, overflow-safe!)
                [&]() __attribute__((noinline, optimize("Os"))) {
                auto *blk_used = (uint32_t *)kMqaBlkUsed;
                auto *union_blks = (uint16_t *)kMqaUnionBlks;
                auto *blk_to_u = (uint16_t *)kMqaBlkToU;
                const uint32_t n_uwords = (g_blk >> 5) + 1u;

                auto count_union = [&](uint32_t g_off, uint32_t g_nt, const uint32_t *alt_cpos_base,
                                       uint32_t alt_stride) -> uint32_t {
                    for (uint32_t w = 0u; w < n_uwords; ++w) {
                        blk_used[w] = 0u;
                    }
                    for (uint32_t sq = 0u; sq < g_nt; ++sq) {
                        const uint32_t q = g_off + sq;
                        const uint32_t pos_q = start_pos + t0 + q;
                        const uint32_t nav_q = pos_q + 1u;
                        if (nav_q <= NC_DSA_TOPK) {
                            for (uint32_t b = 0u; b <= g_blk; ++b) {
                                blk_used[b >> 5] |= (1u << (b & 31u));
                            }
                        } else {
                            const uint32_t *cp = alt_cpos_base ? (alt_cpos_base + sq * alt_stride)
                                                               : ((const uint32_t *)cand_pos_l1 + q * cand_cap);
                            for (uint32_t i = 0u; i < NC_DSA_TOPK; i += 4u) {
                                const uint32_t b0 = cp[i + 0u] >> 4;
                                const uint32_t b1 = cp[i + 1u] >> 4;
                                const uint32_t b2 = cp[i + 2u] >> 4;
                                const uint32_t b3 = cp[i + 3u] >> 4;
                                blk_used[b0 >> 5] |= (1u << (b0 & 31u));
                                blk_used[b1 >> 5] |= (1u << (b1 & 31u));
                                blk_used[b2 >> 5] |= (1u << (b2 & 31u));
                                blk_used[b3 >> 5] |= (1u << (b3 & 31u));
                            }
                        }
                    }
                    uint32_t n_union = 0u;
                    for (uint32_t w = 0u; w < n_uwords; ++w) {
                        uint32_t bits = blk_used[w];
                        while (bits != 0u) {
                            const uint32_t tz = uint32_t(__builtin_ctz(bits));
                            const uint32_t blk = (w << 5) + tz;
                            union_blks[n_union] = uint16_t(blk);
                            blk_to_u[blk] = uint16_t(n_union);
                            ++n_union;
                            bits &= (bits - 1u);
                        }
                    }
                    return n_union;
                };

                auto build_and_run_group = [&](uint32_t g_off, uint32_t g_nt, uint32_t n_union,
                                               const uint32_t *alt_cpos_base, uint32_t alt_stride) {
                    const uint32_t t_m_0 = wall_clock();
                    auto *um_tmp = (uint16_t *)kScoresHiL1;
                    const uint32_t um_u16 = n_union * g_nt;
                    const uint32_t um_u32 = (um_u16 + 1u) >> 1;
                    auto *um_tmp32 = (uint32_t *)um_tmp;
                    for (uint32_t i = 0u; i < um_u32; ++i) {
                        um_tmp32[i] = 0u;
                    }
                    for (uint32_t sq = 0u; sq < g_nt; ++sq) {
                        const uint32_t q = g_off + sq;
                        const uint32_t pos_q = start_pos + t0 + q;
                        const uint32_t nav_q = pos_q + 1u;
                        if (nav_q <= NC_DSA_TOPK) {
                            for (uint32_t b = 0u; b < g_blk; ++b) {
                                um_tmp[uint32_t(blk_to_u[b]) * g_nt + sq] = 0xFFFFu;
                            }
                            um_tmp[uint32_t(blk_to_u[g_blk]) * g_nt + sq] =
                                uint16_t((1u << ((pos_q & 15u) + 1u)) - 1u);
                        } else {
                            const uint32_t *cp = alt_cpos_base ? (alt_cpos_base + sq * alt_stride)
                                                               : ((const uint32_t *)cand_pos_l1 + q * cand_cap);
                            uint16_t *um_col = um_tmp + sq;
                            if (g_nt == 16u) {
                                for (uint32_t i = 0u; i < NC_DSA_TOPK; i += 4u) {
                                    const uint32_t p0 = cp[i + 0u];
                                    const uint32_t p1 = cp[i + 1u];
                                    const uint32_t p2 = cp[i + 2u];
                                    const uint32_t p3 = cp[i + 3u];
                                    um_col[uint32_t(blk_to_u[p0 >> 4]) << 4] |= uint16_t(1u << (p0 & 15u));
                                    um_col[uint32_t(blk_to_u[p1 >> 4]) << 4] |= uint16_t(1u << (p1 & 15u));
                                    um_col[uint32_t(blk_to_u[p2 >> 4]) << 4] |= uint16_t(1u << (p2 & 15u));
                                    um_col[uint32_t(blk_to_u[p3 >> 4]) << 4] |= uint16_t(1u << (p3 & 15u));
                                }
                            } else {
                                for (uint32_t i = 0u; i < NC_DSA_TOPK; i += 4u) {
                                    const uint32_t p0 = cp[i + 0u];
                                    const uint32_t p1 = cp[i + 1u];
                                    const uint32_t p2 = cp[i + 2u];
                                    const uint32_t p3 = cp[i + 3u];
                                    um_col[uint32_t(blk_to_u[p0 >> 4]) * g_nt] |= uint16_t(1u << (p0 & 15u));
                                    um_col[uint32_t(blk_to_u[p1 >> 4]) * g_nt] |= uint16_t(1u << (p1 & 15u));
                                    um_col[uint32_t(blk_to_u[p2 >> 4]) * g_nt] |= uint16_t(1u << (p2 & 15u));
                                    um_col[uint32_t(blk_to_u[p3 >> 4]) * g_nt] |= uint16_t(1u << (p3 & 15u));
                                }
                            }
                        }
                    }
                    pf_copy_u32_x4((uint32_t *)kMqaUm16, um_tmp32, um_u32);
                    const uint32_t d_m = wall_clock() - t_m_0;
                    nc_prof_add(rank, 20u, d_m);
                    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                        pf_detail_prof().dsa_p2_cyc_compact += uint64_t(d_m);
                    }
                    const uint32_t t_mqa0 = wall_clock();
                    run_mqa_group(t0 + g_off, g_nt, n_union, union_blks, (const uint16_t *)kMqaUm16);
                    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                        pf_detail_prof().dsa_p2_cyc_mqa += uint64_t(wall_clock() - t_mqa0);
                    }
                };

                if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                    auto count_sub_only = [&](uint32_t g_off, uint32_t g_nt) -> uint32_t {
                        for (uint32_t w = 0u; w < n_uwords; ++w) {
                            blk_used[w] = 0u;
                        }
                        for (uint32_t sq = 0u; sq < g_nt; ++sq) {
                            const uint32_t q = g_off + sq;
                            const uint32_t pos_q = start_pos + t0 + q;
                            if (pos_q + 1u <= NC_DSA_TOPK) {
                                for (uint32_t b = 0u; b <= g_blk; ++b) {
                                    blk_used[b >> 5] |= (1u << (b & 31u));
                                }
                            } else {
                                const auto *cp = (const uint32_t *)cand_pos_l1 + q * cand_cap;
                                for (uint32_t i = 0u; i < NC_DSA_TOPK; ++i) {
                                    const uint32_t b = cp[i] >> 4;
                                    blk_used[b >> 5] |= (1u << (b & 31u));
                                }
                            }
                        }
                        uint32_t cnt = 0u;
                        for (uint32_t w = 0u; w < n_uwords; ++w) {
                            cnt += uint32_t(__builtin_popcount(blk_used[w]));
                        }
                        return cnt;
                    };
                    if (n_tok == 16u) {
                        for (uint32_t h = 0u; h < 2u; ++h) {
                            dsa_st.u8_sum += uint64_t(count_sub_only(h * 8u, 8u));
                            dsa_st.u8_cnt += 1ull;
                        }
                        for (uint32_t qt = 0u; qt < 4u; ++qt) {
                            dsa_st.u4_sum += uint64_t(count_sub_only(qt * 4u, 4u));
                            dsa_st.u4_cnt += 1ull;
                        }
                        for (uint32_t q = 0u; q < 16u; ++q) {
                            dsa_st.u1_sum += uint64_t(count_sub_only(q, 1u));
                            dsa_st.u1_cnt += 1ull;
                        }
                    }
                    const uint64_t ltag = uint64_t(g_pf_dsa_layer_idx) << 48;
                    for (uint32_t q = 0u; q < n_tok; ++q) {
                        const uint32_t pos_q = start_pos + t0 + q;
                        const uint64_t qtag = ltag | (uint64_t(pos_q) << 24);
                        if (pos_q + 1u <= NC_DSA_TOPK) {
                            for (uint32_t p = 0u; p <= pos_q; ++p) {
                                dsa_st.topk_set_hash += pf_splitmix64(qtag | uint64_t(p));
                            }
                        } else {
                            const auto *cp = (const uint32_t *)cand_pos_l1 + q * cand_cap;
                            for (uint32_t i = 0u; i < NC_DSA_TOPK; ++i) {
                                dsa_st.topk_set_hash += pf_splitmix64(qtag | uint64_t(cp[i]));
                            }
                        }
                    }
                }

                const uint32_t t_cu0 = wall_clock();
                const uint32_t n_u_all = count_union(0u, n_tok, nullptr, 0u);
                const uint32_t d_cu = wall_clock() - t_cu0;
                nc_prof_add(rank, 20u, d_cu);
                if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                    if (rank == 0u) {
                        pf_detail_prof().dsa_p2_cyc_compact += uint64_t(d_cu);
                    }
                    if (n_tok == 16u) {
                        dsa_st.g16_groups += 1ull;
                        dsa_st.u16_sum += uint64_t(n_u_all);
                        if (uint64_t(n_u_all) < dsa_st.u16_min) {
                            dsa_st.u16_min = uint64_t(n_u_all);
                        }
                        if (uint64_t(n_u_all) > dsa_st.u16_max) {
                            dsa_st.u16_max = uint64_t(n_u_all);
                        }
                    }
                }
                if (n_u_all * n_tok * 2u <= kMqaUm16Bytes) {
                    if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                        dsa_st.attn_blks_read += uint64_t(n_u_all);
                    }
                    build_and_run_group(0u, n_tok, n_u_all, nullptr, 0u);
                } else {
                    // Defensive split for > 256K ctx where n_union * 16 * 2 > 180 KiB (<= 8 tok each, 100% safe!)
                    const uint32_t h0 = n_tok >> 1;
                    const uint32_t h1 = n_tok - h0;
                    for (uint32_t sq = 0u; sq < h1; ++sq) {
                        pf_copy_u32_x4((uint32_t *)kMqaTailSave + sq * NC_DSA_TOPK,
                                       (const uint32_t *)cand_pos_l1 + (h0 + sq) * cand_cap, NC_DSA_TOPK);
                    }
                    const uint32_t nu0 = count_union(0u, h0, nullptr, 0u);
                    build_and_run_group(0u, h0, nu0, nullptr, 0u);
                    const uint32_t nu1 = count_union(h0, h1, (const uint32_t *)kMqaTailSave, NC_DSA_TOPK);
                    build_and_run_group(h0, h1, nu1, (const uint32_t *)kMqaTailSave, NC_DSA_TOPK);
                    if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                        dsa_st.attn_blks_read += uint64_t(nu0 + nu1);
                    }
                }
                }();
            }
            dsa_p1_blks_cnt = p1_end;
            dsa_p1_waves_cnt = n_waves;
            sync_chip();

            if (sp_idx) {
                const uint32_t q_send_dram = scr + kPfScrRmA;
                const uint32_t q_all_dram = scr + kPfScrRmC;
                const uint32_t o_send_dram = scr + kPfScrRmA;
                const uint32_t qo_ch_shard = (C_p1 >> 3) * 2048u;
                static_assert(4u * ((NC_PF_MAX_CHUNK >> 2) >> 3) * 2048u <= kPfScrRmABytes,
                              "Ulysses Q/O send buffer overflows kPfScrRmA");
                static_assert(4u * ((NC_PF_MAX_CHUNK >> 2) >> 3) * 2048u <= kPfScrRmCBytes,
                              "Ulysses Q_all buffer overflows kPfScrRmC");

                if (sp_ulysses) {
                    // Ulysses SP=4 G=8 (2x8Q): ZERO topk_dram AllGather!
                    // Pack Q[0..C-1] (2,048 B/tok) from qkv_rm (stride 3,072 B) directly into:
                    //   - q_all_dram  + r * qo_ch_shard (local shard s == r, zero extra copy!)
                    //   - q_send_dram + s * qo_ch_shard (remote peer shards s != r)
                    // Hard Law #1: <= 3 in-flight NOC0 reads + <= 6 < 8 in-flight NOC1 writes, drained before ERISC1!
                    [&]() __attribute__((noinline, optimize("Os"))) {
                    const uint32_t t_qp0 = wall_clock();
                    uint32_t wr_q = PHYS_RD32(kNoc1WrAck);
                    uint32_t wr_tgt[2] = {wr_q, wr_q};
                    uint32_t batch = 0u;
                    for (uint32_t t0_b = rank; t0_b < C; t0_b += 3u * nc, ++batch) {
                        const uint32_t pb = batch & 1u;
                        const uint32_t base_l1 = kScoresLoL1 + pb * 6144u;
                        if (batch >= 2u) {
                            while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_tgt[pb]) < 0) {
                            }
                        }
                        uint32_t rd_q = PHYS_RD32(kNoc0RdResp);
                        uint32_t cnt = 0u;
                        uint32_t ts[3];
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            const uint32_t t = t0_b + k * nc;
                            if (t >= C) {
                                break;
                            }
                            ts[cnt] = t;
                            noc0_read_chunked(c.dram_noc0[t & 7u], qkv_rm + (t >> 3) * 3072u,
                                              base_l1 + cnt * 2048u, 2048u, 8u + cnt, vc, rd_q);
                            ++cnt;
                        }
                        gdp_noc0_drain(rd_q);
                        FENCE();
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            const uint32_t t = ts[k];
                            uint32_t s = 0u;
                            uint32_t tl = 0u;
                            if (sp_cyclic) {
                                s = (t >> 7) & 3u;
                                tl = ((t >> 9) << 7) | (t & 127u);
                            } else {
                                tl = t;
                                while (tl >= C_p1) {
                                    tl -= C_p1;
                                    ++s;
                                }
                            }
                            const uint32_t dst_addr =
                                ((s == c.chip_rank) ? q_all_dram : q_send_dram) + s * qo_ch_shard + (tl >> 3) * 2048u;
                            gdp_noc1_write_chunked(c.dram_noc1[tl & 7u], dst_addr, base_l1 + k * 2048u, 2048u, vc,
                                                   wr_q);
                        }
                        wr_tgt[pb] = wr_q;
                    }
                    gdp_noc1_drain(wr_q);
                    nc_prof_add(rank, 20u, wall_clock() - t_qp0);
                    const uint32_t t_qa0 = wall_clock();
                    erisc_dram8_reduce_scatter(q_send_dram, q_all_dram, qo_ch_shard);
                    nc_prof_add(rank, 15u, wall_clock() - t_qa0);
                    }();
                } else {
                    // ERISC1 AllGather of compact Top-2048 positions across 4 chips (in-place zero-copy self shard!)
                    const uint32_t t_ag0 = wall_clock();
                    erisc_dram8_all_gather(topk_dram + c.chip_rank * topk_ch_shard, topk_dram, topk_ch_shard);
                    const uint32_t d_ag = wall_clock() - t_ag0;
                    nc_prof_add(rank, 15u, d_ag);
                    nc_prof_add(rank, 20u, d_ag);
                }

                // Stage 2B: Selective Tail-Only Contiguous K=5 Split-KV Flash-Decoding!
                //   - sp_ulysses (G=8, 2x8Q): each chip runs ONLY its local C/4 queries across all 16 Q heads!
                //     2.52x less KV DRAM (U8 vs 4x U16), -17.6% 76u compute, ~3x less compact, 12c==10c bit-exact!
                //   - !sp_ulysses (G=16, 4Q): small-C / heavily-padded tails keep 4-chip TP=4 across all C tokens.
                constexpr uint32_t kMqaStateBytes = 73728u;
                constexpr uint32_t kMqaSplitDramOff = 4u * ((NC_PF_MAX_CHUNK >> 2) >> 3) * (NC_DSA_TOPK * 4u);
                constexpr uint32_t kMqaSplitKMax = 5u;
                constexpr uint32_t kMqaSplitMaxGrp = 56u;
                constexpr uint32_t kMqaSplitMaxSlotsCh = (kMqaSplitMaxGrp * kMqaSplitKMax + 7u) >> 3;
                constexpr uint32_t kU8MaxSplitStates = 480u; // 480 x 2 hp = 960 -> 120 slots/ch = 8.44 MiB/ch!
                constexpr uint32_t kMqaSplitMaxSlotsChU8 = (kU8MaxSplitStates * 2u + 7u) >> 3;
                static_assert((kMqaSplitDramOff & 63u) == 0u, "split_dram base not 64B aligned");
                static_assert((kMqaStateBytes & 63u) == 0u, "kMqaStateBytes not 64B aligned");
                static_assert(kMqaSplitDramOff + kMqaSplitMaxSlotsCh * kMqaStateBytes <= kPfScrExpOutBytes,
                              "Stage 2B split_dram overflows kPfScrExpOut");
                static_assert(kMqaSplitDramOff + kMqaSplitMaxSlotsChU8 * kMqaStateBytes <= kPfScrExpOutBytes,
                              "Stage 2B Ulysses split_dram overflows kPfScrExpOut");
                static_assert(kScoresLoL1 + kMqaSplitKMax * kMqaStateBytes <= kMqaStateAll,
                              "Stage 2B K-way merge L1 overlaps kMqaStateAll");
                const uint32_t split_dram = topk_dram + kMqaSplitDramOff;
                const uint32_t C_loc_eff = sp_cyclic ? C_p1 : ((c_p1_end > t_p1_base) ? (c_p1_end - t_p1_base) : 0u);
                const uint32_t n_full8 = C_loc_eff >> 3;
                const uint32_t rem8 = C_loc_eff & 7u;
                const uint32_t n_g16 = C_eff >> 4;
                const bool tail_split_s2b =
                    sp_ulysses
                        ? ((!large_ctx) && (n_full8 >= 32u))
                        : ((end_pos >= 8192u) && (C_eff >= 2048u) && ((C_eff & 15u) == 0u) &&
                           ((start_pos & 15u) == 0u) && (n_g16 >= 128u) && (max_blks_all <= 16384u));
                const bool u8_adaptive = sp_ulysses && tail_split_s2b;
                const uint32_t k_split_fixed = 5u;
                const uint32_t n_split =
                    (!tail_split_s2b || u8_adaptive) ? 0u : ((n_g16 >= 256u) ? kMqaSplitMaxGrp : 32u);
                const uint32_t n_unsplit = (!tail_split_s2b || u8_adaptive) ? 0u : (n_g16 - n_split);
                auto u8_grp_t0 = [&](uint32_t g) -> uint32_t {
                    return sp_cyclic ? (((((g >> 4) << 2) | c.chip_rank) << 7) | ((g & 15u) << 3))
                                     : (t_p1_base + (g << 3));
                };

                struct U8Task {
                    uint16_t grp;
                    uint16_t split_base;
                    uint8_t sk;
                    uint8_t k_tot;
                    uint16_t w;
                };
                struct U8Merge {
                    uint16_t grp;
                    uint16_t split_base;
                    uint8_t hp;
                    uint8_t k_tot;
                    uint16_t pad;
                };
                constexpr uint32_t kU8GrpW = kP1BsTmpL1;              // 0x0D5A00: 128 x 16 B = 2,048 B
                constexpr uint32_t kU8Hdr = kP1BsTmpL1 + 0x0800u;     // 0x0D6200: 16 B {n_tasks, n_merges}
                constexpr uint32_t kU8Tasks = kP1BsTmpL1 + 0x0810u;   // 0x0D6210: 640 x 8 B = 5,120 B
                constexpr uint32_t kU8Merges = kP1BsTmpL1 + 0x1C10u;  // 0x0D7610: 256 x 8 B = 2,048 B
                static_assert(0x1C10u + 256u * 8u <= kP1BsCapBytes, "Ulysses adaptive schedule overflows kP1BsTmpL1");

                uint32_t n_attn_groups = 0u;
                uint32_t n_u8_merges = 0u;
                if (u8_adaptive) {
                    // Adaptive LPT K(g) in {1..5} from exact topk_dram nb headers (nc-independent -> 12c==10c bit-exact!):
                    // ~0.012 ms/layer total; K=1 on light groups (0 extra compact/merge), K=2..5 on heavy outliers!
                    [&]() __attribute__((noinline, optimize("Os"))) {
                    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
                    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                    for (uint32_t g = rank; g < n_full8; g += nc) {
                        const uint32_t gt0 = u8_grp_t0(g);
                        uint32_t w_sum = 0u;
                        for (uint32_t q0 = 0u; q0 < 8u; q0 += 4u) {
                            uint32_t rd_h = PHYS_RD32(kNoc0RdResp);
                            uint32_t issued = 0u;
                            for (uint32_t dq = 0u; dq < 4u; ++dq) {
                                const uint32_t tt = gt0 + q0 + dq;
                                if (start_pos + tt + 1u <= NC_DSA_TOPK) {
                                    w_sum += ((start_pos + tt) >> 4) + 1u;
                                } else {
                                    noc0_read_chunked(c.dram_noc0[tt & 7u], topk_dram + (tt >> 3) * topk_row_bytes,
                                                      kScoresLoL1 + dq * 64u, 64u, 8u + dq, vc, rd_h);
                                    ++issued;
                                }
                            }
                            if (issued > 0u) {
                                gdp_noc0_drain(rd_h);
                                FENCE();
                                for (uint32_t dq = 0u; dq < 4u; ++dq) {
                                    const uint32_t tt = gt0 + q0 + dq;
                                    if (start_pos + tt + 1u > NC_DSA_TOPK) {
                                        const uint32_t hdr = *(const uint32_t *)(kScoresLoL1 + dq * 64u);
                                        w_sum += ((hdr & 0xFFFFu) == 0u) ? (hdr >> 16) : NC_DSA_TOPK;
                                    }
                                }
                            }
                        }
                        if (rank == 0u) {
                            *(volatile uint32_t *)(kU8GrpW + g * 16u) = w_sum;
                        } else {
                            *(volatile uint32_t *)kScoresLoL1 = w_sum;
                            FENCE();
                            noc0_l1_write_async(self_coord, c.lead_coord, kU8GrpW + g * 16u, kScoresLoL1, 16u, vc, wr0);
                            while ((int32_t)(PHYS_RD32(kNoc0WrAck) - wr0) < 0) {
                            }
                        }
                    }
                    sync_chip();
                    if (rank == 0u) {
                        uint16_t gw[128];
                        uint8_t idx[128];
                        uint8_t gk[128];
                        uint32_t total_w = 0u;
                        for (uint32_t g = 0u; g < n_full8; ++g) {
                            const uint32_t w = *(const volatile uint32_t *)(kU8GrpW + g * 16u);
                            gw[g] = uint16_t(w);
                            idx[g] = uint8_t(g);
                            gk[g] = 1u;
                            total_w += w;
                        }
                        // Sort group indices descending by exact weight gw[g] (nc-independent -> 12c==10c bit-exact!).
                        // Shell sort over <= 128 elements (~1.5 us on BRISC).
                        static constexpr uint8_t kIdxGaps[4] = {32u, 11u, 4u, 1u};
                        for (uint32_t gi_g = 0u; gi_g < 4u; ++gi_g) {
                            const uint32_t gap = uint32_t(kIdxGaps[gi_g]);
                            for (uint32_t i = gap; i < n_full8; ++i) {
                                const uint8_t g_cur = idx[i];
                                const uint32_t w_cur = uint32_t(gw[g_cur]);
                                uint32_t j = i;
                                while (j >= gap) {
                                    const uint8_t g_prv = idx[j - gap];
                                    const uint32_t w_prv = uint32_t(gw[g_prv]);
                                    if (w_prv > w_cur || (w_prv == w_cur && g_prv < g_cur)) {
                                        break;
                                    }
                                    idx[j] = g_prv;
                                    j -= gap;
                                }
                                idx[j] = g_cur;
                            }
                        }
                        // Water-filling 120c LPT splitter (compile-time 120 -> 12c==10c bit-exact, ALWAYS <= 1 merge wave!):
                        //   - Skip split entirely on tiny early chunks (W_avg < 1200 -> zero extra compact/merge overhead).
                        //   - Cap S <= 60 split groups -> n_u8_merges = 2*S <= 120 -> ALWAYS 1 single merge wave across all 4 chips!
                        //   - For n_full8 > 120 (C=4096): split outliers > 1.00 * W_avg into ~0.34 * W_avg pieces, plus
                        //     top up to S_min = 32 from lightest groups with K=3 pebbles -> ~1.12x makespan, 96 groups unsplit!
                        //   - For n_full8 <= 120 (C=1024..2048): split heavy groups > 0.80 * W_avg to saturate all 120 cores!
                        if (total_w >= 144000u) {
                            const uint32_t s_max = (n_full8 < 60u) ? n_full8 : 60u;
                            uint32_t used = 0u;
                            if (n_full8 > 120u) {
                                const uint32_t hi_thr = (total_w * 100u) / 12000u;
                                uint32_t p_cap = (total_w * 34u) / 12000u;
                                if (p_cap < 1u) {
                                    p_cap = 1u;
                                }
                                for (uint32_t r = 0u; r < n_full8 && used < s_max; ++r) {
                                    const uint8_t g = idx[r];
                                    const uint32_t w = uint32_t(gw[g]);
                                    if (w <= hi_thr) {
                                        break;
                                    }
                                    uint32_t k = (w + p_cap - 1u) / p_cap;
                                    if (k < 2u) {
                                        k = 2u;
                                    }
                                    if (k > kMqaSplitKMax) {
                                        k = kMqaSplitKMax;
                                    }
                                    gk[g] = uint8_t(k);
                                    ++used;
                                }
                                const uint32_t s_min = (s_max < 32u) ? s_max : 32u;
                                for (int32_t r = int32_t(n_full8) - 1; r >= 0 && used < s_min; --r) {
                                    const uint8_t g = idx[r];
                                    if (gk[g] == 1u) {
                                        gk[g] = 3u;
                                        ++used;
                                    }
                                }
                            } else {
                                uint32_t p_cap = (total_w * 80u) / 12000u;
                                if (p_cap < 1u) {
                                    p_cap = 1u;
                                }
                                for (uint32_t r = 0u; r < n_full8 && used < s_max; ++r) {
                                    const uint8_t g = idx[r];
                                    const uint32_t w = uint32_t(gw[g]);
                                    if (w <= p_cap) {
                                        break;
                                    }
                                    uint32_t k = (w + p_cap - 1u) / p_cap;
                                    if (k > kMqaSplitKMax) {
                                        k = kMqaSplitKMax;
                                    }
                                    gk[g] = uint8_t(k);
                                    ++used;
                                }
                            }
                        }
                        auto *ut = (U8Task *)kU8Tasks;
                        auto *um = (U8Merge *)kU8Merges;
                        uint32_t nt = 0u, nm = 0u, sb = 0u;
                        for (uint32_t g = 0u; g < n_full8; ++g) {
                            const uint32_t k = uint32_t(gk[g]);
                            const uint16_t wt = uint16_t((uint32_t(gw[g]) + k - 1u) / k);
                            if (k == 1u) {
                                ut[nt++] = {uint16_t(g), 0u, 0u, 1u, wt};
                            } else {
                                for (uint32_t sk = 0u; sk < k; ++sk) {
                                    ut[nt++] = {uint16_t(g), uint16_t(sb), uint8_t(sk), uint8_t(k), wt};
                                }
                                um[nm++] = {uint16_t(g), uint16_t(sb), 0u, uint8_t(k), 0u};
                                um[nm++] = {uint16_t(g), uint16_t(sb), 1u, uint8_t(k), 0u};
                                sb += k;
                            }
                        }
                        // Exact LPT descending Shell sort by (w_task << 3 | sk) -> heaviest tasks + boundary blocks first!
                        static constexpr uint16_t kGaps[4] = {64u, 16u, 4u, 1u};
                        for (uint32_t gi_g = 0u; gi_g < 4u; ++gi_g) {
                            const uint32_t gap = uint32_t(kGaps[gi_g]);
                            for (uint32_t i = gap; i < nt; ++i) {
                                const U8Task tmp = ut[i];
                                const uint32_t tk = (uint32_t(tmp.w) << 3) | uint32_t(tmp.sk);
                                uint32_t j = i;
                                while (j >= gap) {
                                    const uint32_t pk = (uint32_t(ut[j - gap].w) << 3) | uint32_t(ut[j - gap].sk);
                                    if (pk >= tk) {
                                        break;
                                    }
                                    ut[j] = ut[j - gap];
                                    j -= gap;
                                }
                                ut[j] = tmp;
                            }
                        }
                        if (rem8 > 0u) {
                            ut[nt++] = {uint16_t(n_full8), 0u, 0u, 1u, 0u};
                        }
                        auto *hdr = (volatile uint32_t *)kU8Hdr;
                        hdr[0] = nt;
                        hdr[1] = nm;
                        *(volatile uint32_t *)kWsCtrL1 = 0u;
                        FENCE();
                        noc0_mcast_all(kU8Hdr, kU8Hdr, (kU8Merges - kU8Hdr) + nm * sizeof(U8Merge), false);
                    }
                    sync_chip();
                    n_attn_groups = *(const volatile uint32_t *)(kU8Hdr + 0u);
                    n_u8_merges = *(const volatile uint32_t *)(kU8Hdr + 4u);
                    }();
                } else {
                    if (tail_split_s2b) {
                        n_attn_groups = n_unsplit + n_split * k_split_fixed;
                    } else if (sp_ulysses) {
                        for (uint32_t g = 0u; g < n_full8; ++g) {
                            tiles[n_attn_groups++] = {uint16_t(u8_grp_t0(g)), 8u};
                        }
                        if (rem8 > 0u) {
                            tiles[n_attn_groups++] = {uint16_t(t_p1_base + (n_full8 << 3)), uint16_t(rem8)};
                        }
                    } else {
                        const uint32_t full16_target = ((C_eff >> 4) / nc) * nc;
                        uint32_t full16_emitted = 0u;
                        for (uint32_t t = 0u; t < C_eff;) {
                            const uint32_t rem_blk = 16u - ((start_pos + t) & 15u);
                            uint32_t nt = (C_eff - t < rem_blk) ? (C_eff - t) : rem_blk;
                            if (nt == 16u && full16_emitted < full16_target) {
                                ++full16_emitted;
                            } else if (full16_emitted >= full16_target) {
                                const uint32_t rem_tok = C_eff - t;
                                const uint32_t cap = (rem_tok > 4u * nc) ? 8u : 4u;
                                if (nt > cap) {
                                    nt = cap;
                                }
                            }
                            tiles[n_attn_groups++] = {uint16_t(t), uint16_t(nt)};
                            t += nt;
                        }
                    }
                    if (rank == 0u) {
                        *(volatile uint32_t *)kWsCtrL1 = 0u;
                        FENCE();
                    }
                    sync_chip();
                }

                auto *blk_used = (uint32_t *)kMqaBlkUsed;
                auto *union_blks = (uint16_t *)kMqaUnionBlks;
                auto *blk_to_u = (uint16_t *)kMqaBlkToU;
                const uint32_t s2b_sink_u =
                    sp_ulysses ? ((kMqaUm16U8Bytes >> 4) - 1u) : ((kMqaUm16Bytes >> 5) - 1u);
                const uint32_t s2b_um_cap = sp_ulysses ? kMqaUm16U8Bytes : kMqaUm16Bytes;

                for (;;) {
                    const uint32_t gi = noc0_atomic_inc_get(c.lead_coord, kWsCtrL1, kWsRetL1);
                    if (gi >= n_attn_groups) {
                        break;
                    }
                    int32_t split_k = -1;
                    uint32_t k_split_cur = k_split_fixed;
                    uint32_t split_idx = 0u;
                    uint32_t grp_idx = 0u;
                    uint32_t t0 = 0u;
                    uint32_t tl0 = 0u;
                    uint32_t n_tok = 0u;
                    if (u8_adaptive) {
                        const U8Task &tk = ((const U8Task *)kU8Tasks)[gi];
                        grp_idx = uint32_t(tk.grp);
                        if (grp_idx == n_full8) {
                            t0 = t_p1_base + (n_full8 << 3);
                            tl0 = n_full8 << 3;
                            n_tok = rem8;
                        } else {
                            t0 = u8_grp_t0(grp_idx);
                            tl0 = grp_idx << 3;
                            n_tok = 8u;
                            if (tk.k_tot >= 2u) {
                                split_k = int32_t(tk.sk);
                                k_split_cur = uint32_t(tk.k_tot);
                                split_idx = uint32_t(tk.split_base) + uint32_t(tk.sk);
                            }
                        }
                    } else if (tail_split_s2b) {
                        if (gi < n_unsplit) {
                            // LPT: heaviest/latest unsplit groups first!
                            grp_idx = (n_unsplit - 1u) - gi;
                        } else {
                            const uint32_t rel = gi - n_unsplit;
                            const uint32_t sk = rel / n_split;
                            const uint32_t si = (n_split - 1u) - (rel % n_split);
                            split_k = int32_t(sk);
                            split_idx = si * k_split_fixed + sk;
                            grp_idx = n_unsplit + si;
                        }
                        t0 = grp_idx << 4;
                        n_tok = 16u;
                    } else {
                        const uint32_t ti = sp_ulysses ? ((n_attn_groups - 1u) - gi) : gi;
                        t0 = uint32_t(tiles[ti].t0);
                        tl0 = sp_ulysses ? (ti << 3) : 0u;
                        n_tok = uint32_t(tiles[ti].n_tok);
                    }
                    const uint32_t g_blk = (start_pos + t0) >> 4;
                    if (large_ctx) {
                        // Large-context (> 256K..1.57M) Stage 2B: read raw 2048 x uint32_t (8 KiB/tok) into kScoresLoL1
                        // (6-in-flight NOC0 DRAM reads < 8, Hard Law #1) -> overflow-proof 32-bit block MQA!
                        const uint32_t t_rd0 = wall_clock();
                        {
                            uint32_t rd_cur = PHYS_RD32(kNoc0RdResp);
                            uint32_t rd_tgt[8]{};
                            uint32_t q_iss = 0u, n_iss = 0u, n_done = 0u;
                            while (q_iss < n_tok || n_done < n_iss) {
                                while (n_done < n_iss) {
                                    const uint32_t sl = n_done & 7u;
                                    if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[sl]) >= 0 &&
                                        noc_id_idle(kNoc0, 8u + sl)) {
                                        ++n_done;
                                    } else {
                                        break;
                                    }
                                }
                                while ((n_iss - n_done) < 6u) {
                                    while (q_iss < n_tok && start_pos + t0 + q_iss + 1u <= NC_DSA_TOPK) {
                                        ++q_iss;
                                    }
                                    if (q_iss < n_tok) {
                                        const uint32_t q = q_iss++;
                                        const uint32_t tt = t0 + q;
                                        const uint32_t sl = n_iss & 7u;
                                        noc0_read_chunked(c.dram_noc0[tt & 7u], topk_dram + (tt >> 3) * 8192u,
                                                          kScoresLoL1 + q * 8192u, 8192u, 8u + sl, vc, rd_cur);
                                        rd_tgt[sl] = rd_cur;
                                        ++n_iss;
                                    } else {
                                        break;
                                    }
                                }
                            }
                            FENCE();
                        }
                        nc_prof_add(rank, 20u, wall_clock() - t_rd0);
                        run_large_ctx_mqa(t0, n_tok, g_blk, kScoresLoL1, NC_DSA_TOPK, true, sp_ulysses, tl0, q_all_dram,
                                          o_send_dram, qo_ch_shard);
                        continue;
                    }
                    const uint32_t n_uwords = (g_blk >> 5) + 1u;
                    const uint32_t sidx0 = sp_ulysses ? (split_idx * 2u) : split_idx;
                    const uint32_t sidx1 = sidx0 + 1u;
                    const uint32_t p_ch = (split_k >= 0) ? (sidx0 & 7u) : 8u;
                    const uint32_t p_addr =
                        (split_k >= 0) ? (split_dram + (sidx0 >> 3) * kMqaStateBytes) : 0u;
                    const uint32_t p_ch1 = (sp_ulysses && split_k >= 0) ? (sidx1 & 7u) : 8u;
                    const uint32_t p_addr1 =
                        (sp_ulysses && split_k >= 0) ? (split_dram + (sidx1 >> 3) * kMqaStateBytes) : 0u;

                    // 6-in-flight sliding DRAM read pipeline for compact (blk<<16 | mask16) lists into kScoresLoL1:
                    // Immediately inspects hdr as each 4 KiB read lands and queues any 2nd 4 KiB read in the same pipe!
                    const uint32_t t_rd0 = wall_clock();
                    {
                        uint32_t rd_cur = PHYS_RD32(kNoc0RdResp);
                        uint32_t rd_tgt[8]{};
                        uint8_t rd_q[8]{};
                        uint8_t rd_ph[8]{};
                        uint8_t p2_q[16]{};
                        uint32_t p2_head = 0u, p2_tail = 0u;
                        uint32_t q_iss = 0u, n_iss = 0u, n_done = 0u;
                        while (q_iss < n_tok || p2_head < p2_tail || n_done < n_iss) {
                            while (n_done < n_iss) {
                                const uint32_t sl = n_done & 7u;
                                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[sl]) >= 0 && noc_id_idle(kNoc0, 8u + sl)) {
                                    if (rd_ph[sl] == 0u && topk_row_bytes > 4096u) {
                                        FENCE();
                                        const uint32_t hdr =
                                            *(const uint32_t *)(kScoresLoL1 + uint32_t(rd_q[sl]) * topk_row_bytes);
                                        if ((hdr & 0xFFFFu) != 0u || (hdr >> 16) > 1023u) {
                                            p2_q[p2_tail++] = rd_q[sl];
                                        }
                                    }
                                    ++n_done;
                                } else {
                                    break;
                                }
                            }
                            while ((n_iss - n_done) < 6u) {
                                if (p2_head < p2_tail) {
                                    const uint32_t q = uint32_t(p2_q[p2_head++]);
                                    const uint32_t tt = t0 + q;
                                    const uint32_t sl = n_iss & 7u;
                                    noc0_read_chunked(c.dram_noc0[tt & 7u],
                                                      topk_dram + (tt >> 3) * topk_row_bytes + 4096u,
                                                      kScoresLoL1 + q * topk_row_bytes + 4096u, 4096u, 8u + sl, vc,
                                                      rd_cur);
                                    rd_tgt[sl] = rd_cur;
                                    rd_q[sl] = uint8_t(q);
                                    rd_ph[sl] = 1u;
                                    ++n_iss;
                                    continue;
                                }
                                while (q_iss < n_tok && start_pos + t0 + q_iss + 1u <= NC_DSA_TOPK) {
                                    ++q_iss;
                                }
                                if (q_iss < n_tok) {
                                    const uint32_t q = q_iss++;
                                    const uint32_t tt = t0 + q;
                                    const uint32_t sl = n_iss & 7u;
                                    noc0_read_chunked(c.dram_noc0[tt & 7u], topk_dram + (tt >> 3) * topk_row_bytes,
                                                      kScoresLoL1 + q * topk_row_bytes, 4096u, 8u + sl, vc, rd_cur);
                                    rd_tgt[sl] = rd_cur;
                                    rd_q[sl] = uint8_t(q);
                                    rd_ph[sl] = 0u;
                                    ++n_iss;
                                } else {
                                    break;
                                }
                            }
                        }
                        FENCE();
                    }
                    const uint32_t d_rd = wall_clock() - t_rd0;

                    auto decode_bm = [&](uint32_t base_l1, uint32_t sq, const uint32_t *&bm_out, uint32_t &nb_out) {
                        const auto *row = (const uint32_t *)(base_l1 + sq * topk_row_bytes);
                        const uint32_t hdr = row[0];
                        if ((hdr & 0xFFFFu) == 0u) {
                            nb_out = hdr >> 16;
                            bm_out = row + 1u;
                        } else {
                            nb_out = NC_DSA_TOPK;
                            bm_out = row;
                        }
                    };

                    // 50/50 BRISC+NCRISC union bitset in 1-cycle LDM stack (<= 256K ctx) + 8-word blocked bm loads!
                    // When sk >= 0: slices union_blks CONTIGUOUSLY into [u_beg, u_end) (hitting ALL 8 GDDR6 channels
                    // equally at 480 GB/s!), mapping outside blocks to kSinkU so 50/50 scatter works unchanged!
                    auto count_union_s2b = [&](uint32_t g_off, uint32_t g_nt, uint32_t base_l1, int32_t sk,
                                               uint32_t &u_beg_out, uint32_t &n_u_all_out) __attribute__((noinline)) -> uint32_t {
                        const uint32_t kSinkU = s2b_sink_u;
                        uint32_t n_union = 0u;
                        if (n_uwords <= 512u) {
                            uint32_t bu[512];
                            const bool use_nc_cu = (g_nt >= 4u);
                            const uint32_t g_mid = use_nc_cu ? (g_nt >> 1) : g_nt;
                            uint32_t cu_seq = 0u;
                            if (use_nc_cu) {
                                volatile NcPfNcriscMb &ncm_cu = pf_ncrisc_mb();
                                ncm_cu.src_l1 = base_l1;
                                ncm_cu.dst_l1 = kMqaBlkUsed;
                                ncm_cu.bs = g_mid;
                                ncm_cu.rg = g_nt;
                                ncm_cu.dram_noc1[0] = topk_row_bytes;
                                ncm_cu.dram_noc1[1] = start_pos + t0 + g_off;
                                ncm_cu.dram_noc1[2] = g_blk;
                                ncm_cu.dram_noc1[3] = n_uwords;
                                cu_seq = pf_ncrisc_issue(15u); // kNcOpDsaS2bCount
                            }
                            for (uint32_t w = 0u; w < n_uwords; ++w) {
                                bu[w] = 0u;
                            }
                            for (uint32_t sq = 0u; sq < g_mid; ++sq) {
                                const uint32_t pos_q = start_pos + t0 + g_off + sq;
                                if (pos_q + 1u <= NC_DSA_TOPK) {
                                    const uint32_t fw = g_blk >> 5;
                                    for (uint32_t w = 0u; w < fw; ++w) {
                                        bu[w] = 0xFFFFFFFFu;
                                    }
                                    bu[fw] |= (~0u >> (31u - (g_blk & 31u)));
                                } else {
                                    const uint32_t *bm_raw = nullptr;
                                    uint32_t nb = 0u;
                                    decode_bm(base_l1, sq, bm_raw, nb);
                                    const uint32_t *__restrict__ bm = bm_raw;
                                    uint32_t i = 0u;
                                    for (; i + 8u <= nb; i += 8u) {
                                        const uint32_t b0 = bm[i + 0u] >> 16;
                                        const uint32_t b1 = bm[i + 1u] >> 16;
                                        const uint32_t b2 = bm[i + 2u] >> 16;
                                        const uint32_t b3 = bm[i + 3u] >> 16;
                                        const uint32_t b4 = bm[i + 4u] >> 16;
                                        const uint32_t b5 = bm[i + 5u] >> 16;
                                        const uint32_t b6 = bm[i + 6u] >> 16;
                                        const uint32_t b7 = bm[i + 7u] >> 16;
                                        __asm__ volatile("" ::: "memory");
                                        bu[b0 >> 5] |= (1u << (b0 & 31u));
                                        bu[b1 >> 5] |= (1u << (b1 & 31u));
                                        bu[b2 >> 5] |= (1u << (b2 & 31u));
                                        bu[b3 >> 5] |= (1u << (b3 & 31u));
                                        bu[b4 >> 5] |= (1u << (b4 & 31u));
                                        bu[b5 >> 5] |= (1u << (b5 & 31u));
                                        bu[b6 >> 5] |= (1u << (b6 & 31u));
                                        bu[b7 >> 5] |= (1u << (b7 & 31u));
                                    }
                                    for (; i < nb; ++i) {
                                        const uint32_t b = bm[i] >> 16;
                                        bu[b >> 5] |= (1u << (b & 31u));
                                    }
                                }
                            }
                            if (use_nc_cu) {
                                pf_ncrisc_wait(cu_seq);
                            }
                            for (uint32_t w = 0u; w < n_uwords; ++w) {
                                uint32_t bits = use_nc_cu ? (bu[w] | blk_used[w]) : bu[w];
                                while (bits != 0u) {
                                    const uint32_t tz = uint32_t(__builtin_ctz(bits));
                                    const uint32_t blk = (w << 5) + tz;
                                    union_blks[n_union] = uint16_t(blk);
                                    blk_to_u[blk] = uint16_t(n_union);
                                    ++n_union;
                                    bits &= (bits - 1u);
                                }
                            }
                        } else {
                            for (uint32_t w = 0u; w < n_uwords; ++w) {
                                blk_used[w] = 0u;
                            }
                            for (uint32_t sq = 0u; sq < g_nt; ++sq) {
                                const uint32_t q = g_off + sq;
                                const uint32_t pos_q = start_pos + t0 + q;
                                if (pos_q + 1u <= NC_DSA_TOPK) {
                                    for (uint32_t b = 0u; b <= g_blk; ++b) {
                                        blk_used[b >> 5] |= (1u << (b & 31u));
                                    }
                                } else {
                                    const uint32_t *bm = nullptr;
                                    uint32_t nb = 0u;
                                    decode_bm(base_l1, sq, bm, nb);
                                    for (uint32_t i = 0u; i < nb; ++i) {
                                        const uint32_t b = bm[i] >> 16;
                                        blk_used[b >> 5] |= (1u << (b & 31u));
                                    }
                                }
                            }
                            for (uint32_t w = 0u; w < n_uwords; ++w) {
                                uint32_t bits = blk_used[w];
                                while (bits != 0u) {
                                    const uint32_t tz = uint32_t(__builtin_ctz(bits));
                                    const uint32_t blk = (w << 5) + tz;
                                    union_blks[n_union] = uint16_t(blk);
                                    blk_to_u[blk] = uint16_t(n_union);
                                    ++n_union;
                                    bits &= (bits - 1u);
                                }
                            }
                        }
                        n_u_all_out = n_union;
                        if (sk >= 0) {
                            const uint32_t u_beg = (uint32_t(sk) * n_union) / k_split_cur;
                            const uint32_t u_end = ((uint32_t(sk) + 1u) * n_union) / k_split_cur;
                            for (uint32_t u = 0u; u < u_beg; ++u) {
                                blk_to_u[union_blks[u]] = uint16_t(kSinkU);
                            }
                            for (uint32_t u = u_beg; u < u_end; ++u) {
                                blk_to_u[union_blks[u]] = uint16_t(u - u_beg);
                            }
                            for (uint32_t u = u_end; u < n_union; ++u) {
                                blk_to_u[union_blks[u]] = uint16_t(kSinkU);
                            }
                            u_beg_out = u_beg;
                            return u_end - u_beg;
                        }
                        u_beg_out = 0u;
                        return n_union;
                    };

                    auto build_and_run_s2b = [&](uint32_t g_off, uint32_t g_nt, uint32_t n_union,
                                                 const uint16_t *u_blks_ptr, uint32_t base_l1, uint32_t part_ch,
                                                 uint32_t part_addr, uint32_t part_ch1 = 8u,
                                                 uint32_t part_addr1 = 0u) __attribute__((noinline)) {
                        const uint32_t t_m0 = wall_clock();
                        // 50/50 BRISC+NCRISC parallel kMqaUm16 zero + 8-way blocked 3-phase scatter (G=16 AND G=8)!
                        auto *__restrict__ um_dst = (uint16_t *)kMqaUm16;
                        auto *__restrict__ um_dst32 = (uint32_t *)um_dst;
                        const auto *__restrict__ b2u = (const uint16_t *)blk_to_u;
                        if (n_union > 0u) {
                            if (g_nt == 16u || g_nt == 8u) {
                                const bool is_g8 = (g_nt == 8u);
                                const uint32_t sh = is_g8 ? 3u : 4u;
                                const uint32_t sq_end_br = is_g8 ? 4u : 8u;
                                volatile NcPfNcriscMb &ncm_sc = pf_ncrisc_mb();
                                ncm_sc.src_l1 = base_l1;
                                ncm_sc.dst_l1 = kMqaUm16;
                                ncm_sc.items_l1 = kMqaBlkToU;
                                ncm_sc.bs = n_union;
                                ncm_sc.rg = g_nt;
                                ncm_sc.dram_noc1[0] = topk_row_bytes;
                                ncm_sc.dram_noc1[1] = start_pos + t0 + g_off;
                                ncm_sc.dram_noc1[2] = g_blk;
                                const uint32_t sc_seq = pf_ncrisc_issue(16u); // kNcOpDsaS2bScatter

                                // BRISC owns left half (G=16: words 0..3 / sq 0..7; G=8: words 0..1 / sq 0..3)!
                                if (is_g8) {
                                    for (uint32_t u = 0u; u < n_union; ++u) {
                                        uint32_t *__restrict__ r = um_dst32 + (u << 2);
                                        r[0] = 0u;
                                        r[1] = 0u;
                                    }
                                } else {
                                    for (uint32_t u = 0u; u < n_union; ++u) {
                                        uint32_t *__restrict__ r = um_dst32 + (u << 3);
                                        r[0] = 0u;
                                        r[1] = 0u;
                                        r[2] = 0u;
                                        r[3] = 0u;
                                    }
                                }
                                for (uint32_t sq = 0u; sq < sq_end_br; ++sq) {
                                    const uint32_t pos_q = start_pos + t0 + g_off + sq;
                                    if (pos_q + 1u <= NC_DSA_TOPK) {
                                        for (uint32_t b = 0u; b < g_blk; ++b) {
                                            um_dst[(uint32_t(b2u[b]) << sh) + sq] = 0xFFFFu;
                                        }
                                        um_dst[(uint32_t(b2u[g_blk]) << sh) + sq] =
                                            uint16_t((1u << ((pos_q & 15u) + 1u)) - 1u);
                                    } else {
                                        const uint32_t *bm_raw = nullptr;
                                        uint32_t nb = 0u;
                                        decode_bm(base_l1, sq, bm_raw, nb);
                                        const uint32_t *__restrict__ bm = bm_raw;
                                        uint16_t *__restrict__ um_col = um_dst + sq;
                                        uint32_t i = 0u;
                                        for (; i + 8u <= nb; i += 8u) {
                                            const uint32_t w0 = bm[i + 0u];
                                            const uint32_t w1 = bm[i + 1u];
                                            const uint32_t w2 = bm[i + 2u];
                                            const uint32_t w3 = bm[i + 3u];
                                            const uint32_t w4 = bm[i + 4u];
                                            const uint32_t w5 = bm[i + 5u];
                                            const uint32_t w6 = bm[i + 6u];
                                            const uint32_t w7 = bm[i + 7u];
                                            __asm__ volatile("" ::: "memory");
                                            const uint32_t u0 = uint32_t(b2u[w0 >> 16]);
                                            const uint32_t u1 = uint32_t(b2u[w1 >> 16]);
                                            const uint32_t u2 = uint32_t(b2u[w2 >> 16]);
                                            const uint32_t u3 = uint32_t(b2u[w3 >> 16]);
                                            const uint32_t u4 = uint32_t(b2u[w4 >> 16]);
                                            const uint32_t u5 = uint32_t(b2u[w5 >> 16]);
                                            const uint32_t u6 = uint32_t(b2u[w6 >> 16]);
                                            const uint32_t u7 = uint32_t(b2u[w7 >> 16]);
                                            __asm__ volatile("" ::: "memory");
                                            um_col[u0 << sh] = uint16_t(w0);
                                            um_col[u1 << sh] = uint16_t(w1);
                                            um_col[u2 << sh] = uint16_t(w2);
                                            um_col[u3 << sh] = uint16_t(w3);
                                            um_col[u4 << sh] = uint16_t(w4);
                                            um_col[u5 << sh] = uint16_t(w5);
                                            um_col[u6 << sh] = uint16_t(w6);
                                            um_col[u7 << sh] = uint16_t(w7);
                                        }
                                        for (; i < nb; ++i) {
                                            const uint32_t w = bm[i];
                                            um_col[uint32_t(b2u[w >> 16]) << sh] = uint16_t(w);
                                        }
                                    }
                                }
                                pf_ncrisc_wait(sc_seq);
                                FENCE();
                            } else {
                                [&]() __attribute__((noinline, optimize("Os"))) {
                                const uint32_t um_u32 = (n_union * g_nt + 1u) >> 1;
                                uint32_t zi = 0u;
                                for (; zi + 4u <= um_u32; zi += 4u) {
                                    um_dst32[zi + 0u] = 0u;
                                    um_dst32[zi + 1u] = 0u;
                                    um_dst32[zi + 2u] = 0u;
                                    um_dst32[zi + 3u] = 0u;
                                }
                                for (; zi < um_u32; ++zi) {
                                    um_dst32[zi] = 0u;
                                }
                                for (uint32_t sq = 0u; sq < g_nt; ++sq) {
                                    const uint32_t pos_q = start_pos + t0 + g_off + sq;
                                    if (pos_q + 1u <= NC_DSA_TOPK) {
                                        for (uint32_t b = 0u; b < g_blk; ++b) {
                                            um_dst[uint32_t(b2u[b]) * g_nt + sq] = 0xFFFFu;
                                        }
                                        um_dst[uint32_t(b2u[g_blk]) * g_nt + sq] =
                                            uint16_t((1u << ((pos_q & 15u) + 1u)) - 1u);
                                    } else {
                                        const uint32_t *bm_raw = nullptr;
                                        uint32_t nb = 0u;
                                        decode_bm(base_l1, sq, bm_raw, nb);
                                        const uint32_t *__restrict__ bm = bm_raw;
                                        uint16_t *__restrict__ um_col = um_dst + sq;
                                        uint32_t i = 0u;
                                        for (; i + 4u <= nb; i += 4u) {
                                            const uint32_t w0 = bm[i + 0u];
                                            const uint32_t w1 = bm[i + 1u];
                                            const uint32_t w2 = bm[i + 2u];
                                            const uint32_t w3 = bm[i + 3u];
                                            __asm__ volatile("" ::: "memory");
                                            const uint32_t u0 = uint32_t(b2u[w0 >> 16]);
                                            const uint32_t u1 = uint32_t(b2u[w1 >> 16]);
                                            const uint32_t u2 = uint32_t(b2u[w2 >> 16]);
                                            const uint32_t u3 = uint32_t(b2u[w3 >> 16]);
                                            __asm__ volatile("" ::: "memory");
                                            um_col[u0 * g_nt] = uint16_t(w0);
                                            um_col[u1 * g_nt] = uint16_t(w1);
                                            um_col[u2 * g_nt] = uint16_t(w2);
                                            um_col[u3 * g_nt] = uint16_t(w3);
                                        }
                                        for (; i < nb; ++i) {
                                            const uint32_t w = bm[i];
                                            um_col[uint32_t(b2u[w >> 16]) * g_nt] = uint16_t(w);
                                        }
                                    }
                                }
                                }();
                            }
                        }
                        const uint32_t d_m = wall_clock() - t_m0;
                        nc_prof_add(rank, 20u, d_m);
                        if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                            pf_detail_prof().dsa_p2_cyc_compact += uint64_t(d_m);
                        }
                        const uint32_t t_mqa0 = wall_clock();
                        run_mqa_group(t0 + g_off, g_nt, n_union, u_blks_ptr, (const uint16_t *)kMqaUm16, part_ch,
                                      part_addr, false, sp_ulysses, tl0 + g_off, q_all_dram, o_send_dram, qo_ch_shard,
                                      part_ch1, part_addr1);
                        if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                            pf_detail_prof().dsa_p2_cyc_mqa += uint64_t(wall_clock() - t_mqa0);
                        }
                    };

                    const bool record_grp_stat = (split_k <= 0);
                    if (__builtin_expect(g_pf_prof_detail != 0u && record_grp_stat, 0)) {
                        [&]() __attribute__((noinline, optimize("Os"))) {
                        dsa_st.groups += 1ull;
                        dsa_st.toks += uint64_t(n_tok);
                        auto count_sub_s2b = [&](uint32_t g_off, uint32_t g_nt) -> uint32_t {
                            for (uint32_t w = 0u; w < n_uwords; ++w) {
                                blk_used[w] = 0u;
                            }
                            for (uint32_t sq = 0u; sq < g_nt; ++sq) {
                                const uint32_t q = g_off + sq;
                                const uint32_t pos_q = start_pos + t0 + q;
                                if (pos_q + 1u <= NC_DSA_TOPK) {
                                    for (uint32_t b = 0u; b <= g_blk; ++b) {
                                        blk_used[b >> 5] |= (1u << (b & 31u));
                                    }
                                } else {
                                    const uint32_t *bm = nullptr;
                                    uint32_t nb = 0u;
                                    decode_bm(kScoresLoL1, q, bm, nb);
                                    for (uint32_t i = 0u; i < nb; ++i) {
                                        const uint32_t b = bm[i] >> 16;
                                        blk_used[b >> 5] |= (1u << (b & 31u));
                                    }
                                }
                            }
                            uint32_t cnt = 0u;
                            for (uint32_t w = 0u; w < n_uwords; ++w) {
                                cnt += uint32_t(__builtin_popcount(blk_used[w]));
                            }
                            return cnt;
                        };
                        if (n_tok == 16u) {
                            for (uint32_t h = 0u; h < 2u; ++h) {
                                dsa_st.u8_sum += uint64_t(count_sub_s2b(h * 8u, 8u));
                                dsa_st.u8_cnt += 1ull;
                            }
                            for (uint32_t qt = 0u; qt < 4u; ++qt) {
                                dsa_st.u4_sum += uint64_t(count_sub_s2b(qt * 4u, 4u));
                                dsa_st.u4_cnt += 1ull;
                            }
                            for (uint32_t q = 0u; q < 16u; ++q) {
                                dsa_st.u1_sum += uint64_t(count_sub_s2b(q, 1u));
                                dsa_st.u1_cnt += 1ull;
                            }
                        }
                        const uint64_t ltag = uint64_t(g_pf_dsa_layer_idx) << 48;
                        for (uint32_t q = 0u; q < n_tok; ++q) {
                            const uint32_t pos_q = start_pos + t0 + q;
                            const uint64_t qtag = ltag | (uint64_t(pos_q) << 24);
                            if (pos_q + 1u <= NC_DSA_TOPK) {
                                for (uint32_t p = 0u; p <= pos_q; ++p) {
                                    dsa_st.topk_set_hash += pf_splitmix64(qtag | uint64_t(p));
                                }
                            } else {
                                const uint32_t *bm = nullptr;
                                uint32_t nb = 0u;
                                decode_bm(kScoresLoL1, q, bm, nb);
                                for (uint32_t i = 0u; i < nb; ++i) {
                                    const uint32_t w = bm[i];
                                    const uint32_t j0 = (w >> 16) << 4;
                                    uint32_t m = w & 0xFFFFu;
                                    while (m != 0u) {
                                        const uint32_t k = uint32_t(__builtin_ctz(m));
                                        dsa_st.topk_set_hash += pf_splitmix64(qtag | uint64_t(j0 + k));
                                        m &= (m - 1u);
                                    }
                                }
                            }
                        }
                        }();
                    }

                    const uint32_t t_cu_s2b = wall_clock();
                    uint32_t u_beg = 0u, n_u_all = 0u;
                    const uint32_t n_u_cur = count_union_s2b(0u, n_tok, kScoresLoL1, split_k, u_beg, n_u_all);
                    const uint32_t d_rd_cu = d_rd + (wall_clock() - t_cu_s2b);
                    nc_prof_add(rank, 20u, d_rd_cu);
                    if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                        if (rank == 0u) {
                            pf_detail_prof().dsa_p2_cyc_compact += uint64_t(d_rd_cu);
                        }
                        if (record_grp_stat && n_tok == 16u) {
                            dsa_st.g16_groups += 1ull;
                            dsa_st.u16_sum += uint64_t(n_u_all);
                            if (uint64_t(n_u_all) < dsa_st.u16_min) {
                                dsa_st.u16_min = uint64_t(n_u_all);
                            }
                            if (uint64_t(n_u_all) > dsa_st.u16_max) {
                                dsa_st.u16_max = uint64_t(n_u_all);
                            }
                        } else if (record_grp_stat && sp_ulysses && n_tok == 8u) {
                            dsa_st.u8_sum += uint64_t(n_u_all);
                            dsa_st.u8_cnt += 1ull;
                        }
                    }
                    if ((split_k >= 0) ? (n_u_cur < s2b_sink_u) : (n_u_cur * n_tok * 2u <= s2b_um_cap)) {
                        if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                            dsa_st.attn_blks_read += uint64_t(n_u_cur);
                        }
                        build_and_run_s2b(0u, n_tok, n_u_cur, union_blks + u_beg, kScoresLoL1, p_ch, p_addr, p_ch1,
                                          p_addr1);
                    } else {
                        const uint32_t h0 = n_tok >> 1;
                        const uint32_t h1 = n_tok - h0;
                        uint32_t db0 = 0u, du0 = 0u, db1 = 0u, du1 = 0u;
                        if (sp_ulysses) {
                            // Do NOT touch kMqaTailSave (shared with kMqaState1!): re-read h1 <= 4 rows from topk_dram!
                            const uint32_t nu0 = count_union_s2b(0u, h0, kScoresLoL1, -1, db0, du0);
                            build_and_run_s2b(0u, h0, nu0, union_blks, kScoresLoL1, 8u, 0u);
                            uint32_t rd_fb = PHYS_RD32(kNoc0RdResp);
                            for (uint32_t sq = 0u; sq < h1; ++sq) {
                                const uint32_t tt = t0 + h0 + sq;
                                if (start_pos + tt + 1u <= NC_DSA_TOPK) {
                                    continue;
                                }
                                noc0_read_chunked(c.dram_noc0[tt & 7u], topk_dram + (tt >> 3) * topk_row_bytes,
                                                  kScoresLoL1 + sq * topk_row_bytes, topk_row_bytes, 8u + sq, vc,
                                                  rd_fb);
                            }
                            gdp_noc0_drain(rd_fb);
                            FENCE();
                            const uint32_t nu1 = count_union_s2b(h0, h1, kScoresLoL1, -1, db1, du1);
                            build_and_run_s2b(h0, h1, nu1, union_blks, kScoresLoL1, 8u, 0u);
                            if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                                dsa_st.attn_blks_read += uint64_t(nu0 + nu1);
                            }
                        } else {
                            pf_copy_u32_x4((uint32_t *)kMqaTailSave,
                                           (const uint32_t *)(kScoresLoL1 + h0 * topk_row_bytes),
                                           (h1 * topk_row_bytes) >> 2);
                            const uint32_t nu0 = count_union_s2b(0u, h0, kScoresLoL1, -1, db0, du0);
                            build_and_run_s2b(0u, h0, nu0, union_blks, kScoresLoL1, 8u, 0u);
                            const uint32_t nu1 = count_union_s2b(h0, h1, kMqaTailSave, -1, db1, du1);
                            build_and_run_s2b(h0, h1, nu1, union_blks, kMqaTailSave, 8u, 0u);
                            if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
                                dsa_st.attn_blks_read += uint64_t(nu0 + nu1);
                            }
                        }
                    }
                }
                sync_chip();

                if (tail_split_s2b && (u8_adaptive ? (n_u8_merges > 0u) : (n_split > 0u))) {
                    // Exact FP32 TRISC1 SFPU K-way Online-Softmax Merge Pass over ONLY the split groups!
                    // For Ulysses G=8: parallel (grp, hp) jobs (disjoint peer shards -> 2x faster merge!),
                    // strictly <= 5 < 8 in-flight NOC0 DRAM txns/core (Hard Law #1!).
                    [&]() __attribute__((noinline, optimize("Os"))) {
                    const uint32_t t_mrg0 = wall_clock();
                    const uint32_t n_mrg_jobs = u8_adaptive ? n_u8_merges : n_split;
                    for (uint32_t mj = rank; mj < n_mrg_jobs; mj += nc) {
                        uint32_t m_grp = 0u, m_sb = 0u, m_hp = 0u, m_k = k_split_fixed;
                        if (u8_adaptive) {
                            const U8Merge &mg = ((const U8Merge *)kU8Merges)[mj];
                            m_grp = uint32_t(mg.grp);
                            m_sb = uint32_t(mg.split_base);
                            m_hp = uint32_t(mg.hp);
                            m_k = uint32_t(mg.k_tot);
                        } else {
                            m_grp = n_unsplit + mj;
                            m_sb = mj * k_split_fixed;
                        }
                        for (uint32_t off = 0u; off < kMqaStateBytes; off += 16384u) {
                            const uint32_t ch =
                                (kMqaStateBytes - off > 16384u) ? 16384u : (kMqaStateBytes - off);
                            uint32_t rd_k = PHYS_RD32(kNoc0RdResp);
                            for (uint32_t k = 0u; k < m_k; ++k) {
                                const uint32_t sidx = u8_adaptive ? ((m_sb + k) * 2u + m_hp) : (m_sb + k);
                                noc0_read_chunked(c.dram_noc0[sidx & 7u],
                                                  split_dram + (sidx >> 3) * kMqaStateBytes + off,
                                                  kScoresLoL1 + k * kMqaStateBytes + off, ch, 8u + k, vc, rd_k);
                            }
                            gdp_noc0_drain(rd_k);
                        }
                        volatile NcPfMixerDesc &d = mixer_op_desc();
                        d.mode = 128u;
                        d.p0 = m_k;
                        d.p1 = 8u;
                        d.p2 = 0u;
                        d.p3 = 16u;
                        d.addr0 = kScoresLoL1;
                        d.addr1 = 0u;
                        d.addr2 = kMqaOutL1;
                        d.addr3 = 0u;
                        d.addr4 = 0u;
                        d.addr5 = 0u;
                        uint32_t s0, s1, s2;
                        pf_launch_mixer_op(NC_PF_TRISC_DSA_MQA_G16, s0, s1, s2);
                        pf_wait_mixer_op(s0, s1, s2);
                        FENCE();
                        if (u8_adaptive) {
                            flush_g8_out(m_grp << 3, 8u, 8u, m_hp, o_send_dram, qo_ch_shard);
                        } else {
                            flush_g16_out(m_grp << 4, 16u, 8u);
                        }
                    }
                    sync_chip();
                    if (__builtin_expect(g_pf_prof_detail != 0u && rank == 0u, 0)) {
                        pf_detail_prof().dsa_p2_cyc_mqa += uint64_t(wall_clock() - t_mrg0);
                    }
                    }();
                }

                if (sp_ulysses) {
                    // Ulysses O All-to-All: delivers peer p's shard r directly into attn_o_rm + p * qo_ch_shard
                    // (local chip r's shard r is already in place at attn_o_rm + r * qo_ch_shard -> ZERO copy!).
                    const uint32_t t_oa0 = wall_clock();
                    erisc_dram8_reduce_scatter(o_send_dram, attn_o_rm, qo_ch_shard);
                    nc_prof_add(rank, 15u, wall_clock() - t_oa0);
                    if (sp_cyclic) {
                        attn_o_cyc128_shard = qo_ch_shard;
                    }
                }
            }
        }
        nc_prof_add(rank, 21u, wall_clock() - td_s6);
        if (__builtin_expect(g_pf_prof_detail != 0u, 0)) {
            pf_dsa_reduce_core_stats(dsa_st, dsa_p1_blks_cnt, dsa_p1_waves_cnt);
        }
    }

    // Zero padding rows [C_eff..C) in attn_o_rm so Step 7 wo GEMM produces exact 0 on padding slots!
    if (C_eff < C) {
        const uint32_t n_pad_rows = C - C_eff;
        if (rank < n_pad_rows) {
            auto *z32 = (uint32_t *)NC_PF_SCRATCH_ADDR;
            for (uint32_t i = 0u; i < 512u; ++i) {
                z32[i] = 0u;
            }
            FENCE();
            const uint32_t vc = rank & 3u;
            uint32_t wr_z = PHYS_RD32(kNoc1WrAck);
            for (uint32_t t = C_eff + rank; t < C; t += nc) {
                gdp_noc1_write_chunked(c.dram_noc1[t & 7u], attn_o_rm + (t >> 3) * 2048u, NC_PF_SCRATCH_ADDR, 2048u, vc,
                                       wr_z);
            }
            gdp_noc1_drain(wr_z);
        }
        sync_chip();
    }

    // Step 7: attn_o_rm [C, 1024] -> A_blk -> 64x64 GEMM wo (N = 3072 = 48*64, K = 1024 = 16*64) -> kPfScrRmB -> AllReduce!
    pf_rm_to_ablk(attn_o_rm, scr + kPfScrABlk, C, 1024u, 2048u, 0u, attn_o_cyc128_shard);
    run_gemm64(scr + kPfScrABlk, ld.pf_wo_addr, scr + kPfScrOBlk, m_blocks, 48u, 16u,
               nc_ld_wfmt_dense(ld, NC_WFMT_BIT_WO));
    if (leave_oblk) {
        return;
    }
    pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
    pf_all_reduce_bf16_rm(scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
}

// ============================================================================
// 4. Dense Clamped-ReLU^2 FFN (4 blocks: N_local = 3072 = 48*64)
// ============================================================================
// On entry: x_ffn is in kPfScrABlk!
// On exit: AllReduced u_ffn [C, 3072] BF16 is in kPfScrRmB (or local O_blk if leave_oblk)!
[[gnu::noinline]] static void run_pf_dense_ffn(const NcLayerDesc &ld, uint32_t C, bool leave_oblk = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t scr = c.pf_scratch_dram_addr;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const bool sp_ffn = (ld.pad & kPfFlagSpFfn) != 0u;
    const bool sp_mode = pf_is_sp_mode(C);
    const uint32_t m_eff = (sp_mode && sp_ffn) ? (m_blocks >> 2) : m_blocks;
    const uint32_t inter_nb = sp_ffn ? 192u : 48u;
    // kPfScrExpOut (15 MiB/ch) is 100% free during Dense FFN and fits up to 64*192 blocks = 12 MiB/ch!
    const uint32_t inter_dram = sp_ffn ? (scr + kPfScrExpOut) : (scr + kPfScrRmA);

    // w1 -> fused clamped_relu2 DIRECTLY to A_blk in inter_dram!
    run_gemm64(scr + kPfScrABlk, ld.pf_ffn_w1_addr, inter_dram, m_eff, inter_nb, 48u,
               nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W1), /*out_mode=*/4u);
    // w2 -> kPfScrOBlk (local complete if sp_ffn, else TP=4 partial)!
    run_gemm64(inter_dram, ld.pf_ffn_w2_addr, scr + kPfScrOBlk, m_eff, 48u, inter_nb,
               nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W2));
    if (leave_oblk) {
        return;
    }
    pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
    if (!sp_ffn) {
        pf_all_reduce_bf16_rm(scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
    }
}

// ============================================================================
// 5. Latent Shortcut MoE (28 blocks: 512 single-copy experts, ZERO barriers!)
// ============================================================================
// Phase A (Pre-Mixer): x_sc is ALREADY in kPfScrABlk (write_rm=false)!
// Computes sharded down_proj [C, 192] (folded 120c!) + AG -> z_lat [C, 768],
// 1-wave EXACT FP32 gate [C, 512] via NC_PF_TRISC_MOE_GEMM reading kPfScrABlk directly,
// single-pass bit-exact Top-10 router, and 120-core -> 64-owner L1-mesh inverted bucket build!
struct PfMoeWireRoute {
    uint16_t e;
    uint16_t pad;
    float wt;
};
static_assert(sizeof(PfMoeWireRoute) == 8u, "PfMoeWireRoute must be 8 B");

[[gnu::noinline]] static void run_pf_moe_pre_mixer(const NcLayerDesc &ld, const NcBlockMetaHdr &mh, uint32_t C,
                                                   uint32_t sc_ablk_dram = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t scr = c.pf_scratch_dram_addr;
    const uint32_t a_in_dram = (sc_ablk_dram != 0u) ? sc_ablk_dram : (scr + kPfScrABlk);
    const uint32_t m_blocks = (C + 63u) >> 6;
    const bool sp_lat = (ld.pad & kPfFlagSpLatent) != 0u;
    const bool sp_mode = pf_is_sp_mode(C);
    const bool sp_lat_loc = sp_lat && sp_mode;
    const uint32_t C_loc = C >> 2;
    const uint32_t m_loc = m_blocks >> 2;

    const uint32_t down_rm = scr + kPfScrRmC; // [C, 192] BF16 (384 B/tok, ch = t&7)

    // 1. down_proj -> full [C, 768] BF16 z_lat in kPfMoeZLatOff
    if (sp_lat_loc) {
        // SP-local C/4 down_proj (N=12, ZERO sc_read AG!) + in-place 192 KiB/ch z_lat All-Gather!
        const uint32_t z_ch_shard = (C_loc >> 3) * 1536u;
        const uint32_t z_loc_dst = scr + kPfMoeZLatOff + c.chip_rank * z_ch_shard;
        run_gemm64(a_in_dram, ld.pf_moe_down_addr, scr + kPfScrOBlk, m_loc, 12u, 48u,
                   nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_DOWN));
        pf_oblk_to_rm(scr + kPfScrOBlk, z_loc_dst, C_loc, 768u, 1536u);
        const uint32_t t_c = wall_clock();
        erisc_dram8_all_gather(z_loc_dst, scr + kPfMoeZLatOff, z_ch_shard);
        nc_prof_add(rank, 15u, wall_clock() - t_c);
    } else if (sp_lat) {
        // Full unsharded down_proj (N=12, ZERO AG!) for non-SP C (< 2048 or 1-chip)
        run_gemm64(a_in_dram, ld.pf_moe_down_addr, scr + kPfScrOBlk, m_blocks, 12u, 48u,
                   nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_DOWN));
        pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfMoeZLatOff, C, 768u, 1536u);
    } else {
        run_gemm64(a_in_dram, ld.pf_moe_down_addr, scr + kPfScrOBlk, m_blocks, 3u, 48u,
                   nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_DOWN));
        pf_oblk_to_rm(scr + kPfScrOBlk, down_rm, C, 192u, 384u);
        pf_all_gather_bf16_rm(down_rm, scr + kPfMoeZLatOff, C, 192u, 384u, 1536u);
    }

    // 2. Exact FP32 router gate:
    //    - sp_lat: full 512-col gate locally in kPfScrOBlk (ZERO 256 KiB/ch FP32 gate AG!)
    //    - !sp_lat: TP=4 128-col gate + FP32 O_blk AG into kPfScrExpOut
    const uint32_t gate_oblk_ch_b = ((m_blocks * 2u + 7u) >> 3) * TT_MM_FP32_BLOCK_BYTES;
    const uint32_t gate_stage_dram = scr + kPfScrExpOut;
    static_assert(4u * ((kPfMaxMBlks * 2u + 7u) >> 3) * TT_MM_FP32_BLOCK_BYTES <= kPfScrExpOutBytes,
                  "FP32 gate O_blk AG overflows kPfScrExpOut");
    if (sp_lat) {
        const uint32_t t_gt = wall_clock();
        run_gemm64(a_in_dram, ld.pf_moe_gate_addr, scr + kPfScrOBlk, sp_lat_loc ? m_loc : m_blocks, 8u, 48u,
                   NC_WFMT_BFP8, /*out_mode=*/2u);
        nc_prof_add(rank, 23u, wall_clock() - t_gt);
    } else {
        {
            const uint32_t t_gt = wall_clock();
            run_gemm64(a_in_dram, ld.pf_moe_gate_addr, scr + kPfScrOBlk, m_blocks, 2u, 48u, NC_WFMT_BFP8,
                       /*out_mode=*/2u);
            nc_prof_add(rank, 23u, wall_clock() - t_gt);
        }
        if (c.num_chips > 1u) {
            const uint32_t t_c = wall_clock();
            erisc_dram8_all_gather(scr + kPfScrOBlk, gate_stage_dram, gate_oblk_ch_b);
            nc_prof_add(rank, 15u, wall_clock() - t_c);
        }
    }

    // 3 + 4. Contiguous-token Single-Pass Top-10 Router (reading FP32 O_blk faces directly!) +
    //        120-Core -> 64-Owner L1-Mesh Parallel Inverted Bucket Build!
    {
        constexpr uint32_t kInBufL1 = NC_PF_X_ACT_ADDR;          // 0x050000: 328 KiB (>= 40960*8 + 140*8)
        constexpr uint32_t kBktL1 = NC_PF_X_ACT_ADDR + 0x52000u; // 0x0A2000: 328 KiB (free during Step 3!)
        static_assert(kBktL1 + 0x52000u <= NC_PF_SCRATCH_ADDR, "MoE parallel bucket L1 window overflow");
        static_assert(0x52000u >= NC_PF_MAX_CHUNK * NC_TOP_K * sizeof(PfMoeRouteItem) + NC_MAX_CORES * 8u,
                      "MoE parallel in_buf too small for worst-case routing");
        static_assert(0x52000u >= kPfMoeWorstBucketBytes, "MoE parallel bkt_l1 too small for worst-case routing");
        static_assert(0x52000u >= 32u * 64u * 64u, "kBktL1 too small for 64-row FP32 gate face cache");

        auto *rbias = (float *)(NC_PF_SCRATCH_ADDR + 0x00000u);              // 2 KiB
        const uint32_t gl_f_l1 = NC_PF_SCRATCH_ADDR + 0x01000u;              // 2 KiB (512 FP32 logits)
        auto *scores = (float *)(NC_PF_SCRATCH_ADDR + 0x02000u);             // 2 KiB
        auto *keys = (float *)(NC_PF_SCRATCH_ADDR + 0x02800u);               // 2 KiB
        auto *local_cnt = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x03000u);       // 1 KiB
        auto *send_cnt_buf = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x03400u);    // 1 KiB
        auto *grp_cnt = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x03800u);         // 128 B
        auto *grp_off = (uint32_t *)(NC_PF_SCRATCH_ADDR + 0x03900u);         // 256 B
        auto *grp_cur = (uint32_t *)(NC_PF_SCRATCH_ADDR + 0x03A00u);         // 256 B
        auto *dst_off_l1 = (uint32_t *)(NC_PF_SCRATCH_ADDR + 0x04000u);      // 64 x 16 B = 1,024 B
        auto *prod_off_pad = (uint32_t *)(NC_PF_SCRATCH_ADDR + 0x04400u);    // 140 x 4 B = 560 B
        auto *prod_cnt = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x04700u);        // 140 x 2 B = 280 B
        auto *in_cnt_tbl = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x05000u);      // 140 x 128 B = 17,920 B
        auto *prod_send_slot = (uint32_t *)(NC_PF_SCRATCH_ADDR + 0x0A000u);  // 140 x 16 B = 2,240 B
        const uint32_t owner_meta_in = NC_PF_SCRATCH_ADDR + 0x0B000u;        // 64 x 144 B = 9,216 B (on Core 0)
        auto *base_off = (uint32_t *)(NC_PF_SCRATCH_ADDR + 0x0E000u);        // 64 x 4 B = 256 B
        const uint32_t exp_meta_out = NC_PF_SCRATCH_ADDR + 0x0E200u;         // 3,072 B (exp_cnt[512] + exp_off[512])
        const uint32_t owner_meta_out = NC_PF_SCRATCH_ADDR + 0x0F000u;       // 144 B
        auto *my_e = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x10000u);            // up to 5,120 x 2 B = 10 KiB
        auto *my_it = (PfMoeRouteItem *)(NC_PF_SCRATCH_ADDR + 0x13000u);     // up to 5,120 x 8 B = 40 KiB
        auto *packed_send = (PfMoeRouteItem *)(NC_PF_SCRATCH_ADDR + 0x1E000u); // up to 42 KiB
        static_assert(NC_PF_SCRATCH_ADDR + 0x2A000u <= 0x157000u, "MoE Step 3/4 scratch overflow");

        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_router_bias, (uint32_t)(uintptr_t)rbias, 2048u);
            noc0_mcast_all((uint32_t)(uintptr_t)rbias, (uint32_t)(uintptr_t)rbias, 2048u);
        }
        sync_chip();

        const uint32_t t_beg = (C * rank) / nc;
        const uint32_t t_end = (C * (rank + 1u)) / nc;
        const uint32_t my_n = t_end - t_beg;
        for (uint32_t e = 0u; e < 512u; ++e) {
            local_cnt[e] = 0u;
        }

        // In sp_lat_loc: each chip routes ONLY its C/4 local tokens (4x less router work!), then 16 KiB/ch AG!
        // 128 B/tok slot guarantees 64B alignment on BOTH DRAM and L1 (BH GDDR6 NOC DMA alignment law!).
        constexpr uint32_t kRouteTokBytes = NC_TOP_K * sizeof(PfMoeWireRoute); // 80 B payload
        constexpr uint32_t kRouteSlotBytes = 128u;                             // 64B-aligned DRAM+L1 slot!
        static_assert(kRouteSlotBytes >= kRouteTokBytes && (kRouteSlotBytes & 63u) == 0u,
                      "kRouteSlotBytes must be 64B-aligned >= 80 B");
        const uint32_t route_dram = scr + kPfScrExpOut;
        const uint32_t route_ch_shard = (C_loc >> 3) * kRouteSlotBytes;
        const uint32_t rt_beg = sp_lat_loc ? ((C_loc * rank) / nc) : t_beg;
        const uint32_t rt_end = sp_lat_loc ? ((C_loc * (rank + 1u)) / nc) : t_end;
        const uint32_t rt_n = rt_end - rt_beg;

        // Read FP32 O_blk face slices per gm block directly into kBktL1 (<= 128 KiB), assemble exact 512 FP32 logits!
        if (rt_n > 0u) {
            const uint32_t nchips = (c.num_chips > 1u) ? c.num_chips : 1u;
            const uint32_t n_slices = sp_lat ? 32u : (nchips * 8u);
            const uint32_t gm_first = rt_beg >> 6;
            const uint32_t gm_last = (rt_end - 1u) >> 6;
            if (!sp_lat && nchips < 4u) {
                auto *gl32 = (uint32_t *)gl_f_l1;
                for (uint32_t i = nchips * 128u; i < 512u; ++i) {
                    gl32[i] = 0u;
                }
            }
            const uint32_t wr_ring_base = kInBufL1; // 4 x 128 B = 512 B (64B aligned; kInBufL1 is free in Step 3!)
            uint32_t wr1_rt = PHYS_RD32(kNoc1WrAck);
            uint32_t wr1_tgt[4] = {wr1_rt, wr1_rt, wr1_rt, wr1_rt};
            uint32_t rt_seq = 0u;

            for (uint32_t gm = gm_first; gm <= gm_last; ++gm) {
                const uint32_t r0 = (rt_beg > (gm << 6)) ? (rt_beg - (gm << 6)) : 0u;
                const uint32_t r1 = (rt_end < ((gm + 1u) << 6)) ? (rt_end - (gm << 6)) : 64u;
                const uint32_t nr = r1 - r0;
                const uint32_t slice_b = nr * 64u; // 64 B/row per 16-col FP32 face

                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                uint32_t s_tgt[4]{};
                uint32_t issued = 0u, landed = 0u;
                while (landed < n_slices) {
                    while (issued < n_slices && (issued - landed) < 4u) {
                        uint32_t out_idx, base;
                        const uint32_t fc = issued & 3u;
                        if (sp_lat) {
                            const uint32_t gn = issued >> 2;
                            out_idx = gm * 8u + gn;
                            base = scr + kPfScrOBlk;
                        } else {
                            const uint32_t chp = issued >> 3;
                            const uint32_t gn = (issued >> 2) & 1u;
                            out_idx = gm * 2u + gn;
                            base = (chp == c.chip_rank) ? (scr + kPfScrOBlk)
                                                        : (gate_stage_dram + chp * gate_oblk_ch_b);
                        }
                        const uint32_t ch = out_idx & 7u;
                        const uint32_t ch_idx = out_idx >> 3;
                        const uint32_t src_addr = base + ch_idx * TT_MM_FP32_BLOCK_BYTES + fc * 4096u + r0 * 64u;
                        const uint32_t sl = issued & 3u;
                        noc0_read_chunked(c.dram_noc0[ch], src_addr, kBktL1 + issued * slice_b, slice_b, sl, vc, rd_t);
                        s_tgt[sl] = rd_t;
                        ++issued;
                    }
                    const uint32_t ls = landed & 3u;
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - s_tgt[ls]) < 0 || !noc_id_idle(kNoc0, ls)) {
                    }
                    ++landed;
                }
                FENCE();

                for (uint32_t lr = 0u; lr < nr; ++lr) {
                    const uint32_t t = (gm << 6) + r0 + lr;
                    const uint32_t li = t - rt_beg;
                    for (uint32_t si = 0u; si < n_slices; ++si) {
                        const auto *s32 = (const uint32_t *)(kBktL1 + si * slice_b + lr * 64u);
                        auto *d32 = (uint32_t *)(gl_f_l1 + si * 64u);
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            d32[i] = s32[i];
                        }
                    }
                    FENCE();

                    volatile NcVecOpDesc &vd = pf_vec_desc();
                    vd.mode = 0u;
                    vd.n_rows = 32u; // 512 experts
                    vd.src0_l1 = gl_f_l1;
                    vd.src1_l1 = (uint32_t)(uintptr_t)rbias;
                    vd.out0_l1 = (uint32_t)(uintptr_t)scores;
                    vd.out1_l1 = (uint32_t)(uintptr_t)keys;
                    pf_run_vec_op(NC_PF_TRISC_SFPU_MOE_ROUTER);

                    // Single-pass insertion-maintained Top-10 (strict `>` preserves ascending-expert tie-breaking!)
                    const auto *k_raw = (const uint32_t *)keys;
                    uint32_t top_o[NC_TOP_K];
                    uint32_t top_e[NC_TOP_K];
                    for (uint32_t e = 0u; e < NC_TOP_K; ++e) {
                        const uint32_t u = k_raw[e];
                        const uint32_t ov = u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u);
                        uint32_t j = e;
                        while (j > 0u && ov > top_o[j - 1u]) {
                            top_o[j] = top_o[j - 1u];
                            top_e[j] = top_e[j - 1u];
                            --j;
                        }
                        top_o[j] = ov;
                        top_e[j] = e;
                    }
                    uint32_t min_o = top_o[NC_TOP_K - 1u];
                    for (uint32_t e = NC_TOP_K; e < 512u; ++e) {
                        const uint32_t u = k_raw[e];
                        const uint32_t ov = u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u);
                        if (ov > min_o) {
                            uint32_t j = NC_TOP_K - 1u;
                            while (j > 0u && ov > top_o[j - 1u]) {
                                top_o[j] = top_o[j - 1u];
                                top_e[j] = top_e[j - 1u];
                                --j;
                            }
                            top_o[j] = ov;
                            top_e[j] = e;
                            min_o = top_o[NC_TOP_K - 1u];
                        }
                    }

                    float sum_s = 0.0f;
                    for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
                        sum_s += scores[top_e[k]];
                    }
                    const float inv_sum = 3.16f * nc_math::fast_rcp(sum_s);
                    if (sp_lat_loc) {
                        const uint32_t rs = rt_seq++ & 3u;
                        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr1_tgt[rs]) < 0) {
                        }
                        const uint32_t wdst_l1 = wr_ring_base + rs * kRouteSlotBytes;
                        auto *wdst = (PfMoeWireRoute *)wdst_l1;
                        for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
                            const uint32_t e = top_e[k];
                            wdst[k] = PfMoeWireRoute{uint16_t(e), 0u, scores[e] * inv_sum};
                        }
                        FENCE();
                        gdp_noc1_write_chunked(
                            c.dram_noc1[t & 7u],
                            route_dram + c.chip_rank * route_ch_shard + (t >> 3) * kRouteSlotBytes,
                            wdst_l1, kRouteSlotBytes, vc, wr1_rt);
                        wr1_tgt[rs] = wr1_rt;
                    } else {
                        const uint32_t base_idx = li * NC_TOP_K;
                        for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
                            const uint32_t e = top_e[k];
                            ++local_cnt[e];
                            my_e[base_idx + k] = uint16_t(e);
                            my_it[base_idx + k] = PfMoeRouteItem{uint16_t(t), uint8_t(k), 0u, scores[e] * inv_sum};
                        }
                    }
                }
            }
            if (sp_lat_loc) {
                gdp_noc1_drain(wr1_rt);
            }
        }

        if (sp_lat_loc) {
            // Tiny 16 KiB/ch in-place ERISC AG (16x smaller than 256 KiB/ch FP32 gate AG; 64B-aligned!)
            const uint32_t t_cr = wall_clock();
            erisc_dram8_all_gather(route_dram + c.chip_rank * route_ch_shard, route_dram, route_ch_shard);
            nc_prof_add(rank, 15u, wall_clock() - t_cr);

            // Pipelined 4-in-flight gather of my_n tokens' 128 B 64B-aligned route slots -> local_cnt / my_e / my_it!
            if (my_n > 0u) {
                const uint32_t rd_base = kInBufL1;
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                uint32_t r_tgt[4]{};
                uint32_t issued = 0u, landed = 0u;
                while (landed < my_n) {
                    while (issued < my_n && (issued - landed) < 4u) {
                        const uint32_t t = t_beg + issued;
                        const uint32_t sl = issued & 3u;
                        noc0_read_chunked(c.dram_noc0[t & 7u], route_dram + (t >> 3) * kRouteSlotBytes,
                                          rd_base + issued * kRouteSlotBytes, kRouteSlotBytes, sl, vc, rd_t);
                        r_tgt[sl] = rd_t;
                        ++issued;
                    }
                    const uint32_t ls = landed & 3u;
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - r_tgt[ls]) < 0 || !noc_id_idle(kNoc0, ls)) {
                    }
                    const uint32_t t = t_beg + landed;
                    const uint32_t base_idx = landed * NC_TOP_K;
                    const auto *rp = (const PfMoeWireRoute *)(rd_base + landed * kRouteSlotBytes);
                    for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
                        const uint32_t e = rp[k].e;
                        ++local_cnt[e];
                        my_e[base_idx + k] = uint16_t(e);
                        my_it[base_idx + k] = PfMoeRouteItem{uint16_t(t), uint8_t(k), 0u, rp[k].wt};
                    }
                    ++landed;
                }
            }
        }

        if (nc >= 8u) {
            const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
            const uint32_t n_grp = (nc >= 64u) ? 64u : 8u;
            const uint32_t n_sub = n_grp >> 3;       // 8 (silicon) or 1 (8-core ttsim)
            const uint32_t e_per_g = 64u / n_sub;    // 8 (silicon) or 64 (8-core ttsim)
            const uint32_t e_shift = (n_grp == 64u) ? 3u : 6u;
            const uint32_t e_mask = e_per_g - 1u;
            const uint32_t cnt_chunk_b = e_per_g * 2u; // 16 B (silicon) or 128 B (ttsim) — always 16B aligned!

            // Step 4a: All nc producers pack & scatter 16B/128B local counts to n_grp owners!
            for (uint32_t g = 0u; g < n_grp; ++g) {
                const uint32_t ch = g & 7u;
                const uint32_t sub = g >> 3;
                uint16_t *dst = send_cnt_buf + g * e_per_g;
                uint32_t gc = 0u;
                for (uint32_t idx = 0u; idx < e_per_g; ++idx) {
                    const uint32_t le = (sub << e_shift) | idx;
                    const uint16_t v = local_cnt[(le << 3) | ch];
                    dst[idx] = v;
                    gc += v;
                }
                grp_cnt[g] = uint16_t(gc);
            }
            FENCE();

            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            for (uint32_t gi = 0u; gi < n_grp; ++gi) {
                const uint32_t g = (rank + gi) & (n_grp - 1u);
                const uint32_t src_addr = (uint32_t)(uintptr_t)(send_cnt_buf + g * e_per_g);
                const uint32_t dst_addr = (uint32_t)(uintptr_t)in_cnt_tbl + rank * cnt_chunk_b;
                if (g == rank) {
                    const auto *s32 = (const uint32_t *)src_addr;
                    auto *d32 = (uint32_t *)dst_addr;
                    for (uint32_t i = 0u; i < (cnt_chunk_b >> 2); ++i) {
                        d32[i] = s32[i];
                    }
                } else {
                    noc0_l1_write_async(self_coord, c.all_coords[g], dst_addr, src_addr, cnt_chunk_b, vc, wr0);
                }
            }
            noc0_l1_drain(wr0);
            sync_chip();

            // Step 4b: n_grp owners compute exact prefix offsets -> send 16B prod_off_pad[r] back + metadata to Core 0!
            uint16_t exp_cnt_g[64];
            uint32_t local_off_g[64];
            uint32_t g_total_bytes = 0u;
            if (rank < n_grp) {
                for (uint32_t idx = 0u; idx < e_per_g; ++idx) {
                    exp_cnt_g[idx] = 0u;
                }
                uint32_t cur_in = 0u;
                uint32_t wr0_b = PHYS_RD32(kNoc0WrAck);
                for (uint32_t r = 0u; r < nc; ++r) {
                    const uint16_t *rc = in_cnt_tbl + r * e_per_g;
                    uint32_t pc = 0u;
                    for (uint32_t idx = 0u; idx < e_per_g; ++idx) {
                        const uint16_t v = rc[idx];
                        exp_cnt_g[idx] = uint16_t(exp_cnt_g[idx] + v);
                        pc += v;
                    }
                    prod_cnt[r] = uint16_t(pc);
                    prod_off_pad[r] = cur_in;
                    cur_in += (pc + 1u) & ~1u; // even item count -> 16B-aligned in_buf offsets!
                    if (pc > 0u) {
                        if (r == rank) {
                            dst_off_l1[rank * 4u] = prod_off_pad[r];
                        } else {
                            prod_send_slot[r * 4u] = prod_off_pad[r];
                            FENCE();
                            noc0_l1_write_async(self_coord, c.all_coords[r],
                                                (uint32_t)(uintptr_t)(dst_off_l1 + rank * 4u),
                                                (uint32_t)(uintptr_t)(prod_send_slot + r * 4u), 16u, vc, wr0_b);
                        }
                    }
                }
                uint32_t cur_b = 0u;
                for (uint32_t idx = 0u; idx < e_per_g; ++idx) {
                    local_off_g[idx] = cur_b;
                    cur_b += ((uint32_t(exp_cnt_g[idx]) * sizeof(PfMoeRouteItem) + 63u) & ~63u);
                }
                g_total_bytes = cur_b;

                *(uint32_t *)(owner_meta_out + 0u) = g_total_bytes;
                auto *mc = (uint16_t *)(owner_meta_out + 16u);
                for (uint32_t idx = 0u; idx < e_per_g; ++idx) {
                    mc[idx] = exp_cnt_g[idx];
                }
                FENCE();
                const uint32_t meta_b = 16u + cnt_chunk_b; // 32 B (silicon) or 144 B (ttsim), 16B aligned!
                if (rank == 0u) {
                    const auto *s32 = (const uint32_t *)owner_meta_out;
                    auto *d32 = (uint32_t *)(owner_meta_in + 0u);
                    for (uint32_t i = 0u; i < (meta_b >> 2); ++i) {
                        d32[i] = s32[i];
                    }
                } else {
                    noc0_l1_write_async(self_coord, c.lead_coord, owner_meta_in + rank * 144u, owner_meta_out, meta_b,
                                        vc, wr0_b);
                }
                noc0_l1_drain(wr0_b);
            }
            sync_chip();

            // Step 4c: All nc producers scatter 16B-aligned items to owners' in_buf; Core 0 mcasts base_off + writes meta!
            if (my_n > 0u) {
                uint32_t p_cur = 0u;
                for (uint32_t g = 0u; g < n_grp; ++g) {
                    grp_off[g] = p_cur;
                    grp_cur[g] = p_cur;
                    p_cur += (uint32_t(grp_cnt[g]) + 1u) & ~1u;
                }
                const uint32_t total_my = my_n * NC_TOP_K;
                for (uint32_t i = 0u; i < total_my; ++i) {
                    const uint32_t e = my_e[i];
                    const uint32_t le = e >> 3;
                    const uint32_t g = ((le >> e_shift) << 3) | (e & 7u);
                    PfMoeRouteItem it = my_it[i];
                    it.pad = uint8_t(le & e_mask);
                    packed_send[grp_cur[g]++] = it;
                }
                FENCE();

                uint32_t wr0_c = PHYS_RD32(kNoc0WrAck);
                for (uint32_t gi = 0u; gi < n_grp; ++gi) {
                    const uint32_t g = (rank + gi) & (n_grp - 1u);
                    const uint32_t cnt = grp_cnt[g];
                    if (cnt == 0u) {
                        continue;
                    }
                    const uint32_t send_b = ((cnt + 1u) & ~1u) * sizeof(PfMoeRouteItem);
                    const uint32_t src_addr = (uint32_t)(uintptr_t)(packed_send + grp_off[g]);
                    const uint32_t dst_addr = kInBufL1 + dst_off_l1[g * 4u] * sizeof(PfMoeRouteItem);
                    if (g == rank) {
                        const auto *s32 = (const uint32_t *)src_addr;
                        auto *d32 = (uint32_t *)dst_addr;
                        for (uint32_t i = 0u; i < (send_b >> 2); ++i) {
                            d32[i] = s32[i];
                        }
                    } else {
                        for (uint32_t off = 0u; off < send_b; off += 8192u) {
                            const uint32_t ch_b = (send_b - off > 8192u) ? 8192u : (send_b - off);
                            noc0_l1_write_async(self_coord, c.all_coords[g], dst_addr + off, src_addr + off, ch_b, vc,
                                                wr0_c);
                        }
                    }
                }
                noc0_l1_drain(wr0_c);
            }
            if (rank == 0u) {
                auto *exp_cnt = (uint16_t *)(exp_meta_out + 0u);
                auto *exp_off = (uint32_t *)(exp_meta_out + 1024u);
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    uint32_t ch_cur = 0u;
                    for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                        const uint32_t g = (sub << 3) | ch;
                        base_off[g] = ch_cur;
                        const auto *cnt_p = (const uint16_t *)(owner_meta_in + g * 144u + 16u);
                        for (uint32_t idx = 0u; idx < e_per_g; ++idx) {
                            const uint32_t le = (sub << e_shift) | idx;
                            const uint32_t e = (le << 3) | ch;
                            const uint16_t ec = cnt_p[idx];
                            exp_cnt[e] = ec;
                            exp_off[e] = ch_cur;
                            ch_cur += ((uint32_t(ec) * sizeof(PfMoeRouteItem) + 63u) & ~63u);
                        }
                    }
                }
                FENCE();
                noc0_mcast_all((uint32_t)(uintptr_t)base_off, (uint32_t)(uintptr_t)base_off, n_grp * 4u);
                noc1_write_sync(c.dram_noc1[0], scr + kPfMoeExpMetaOff, exp_meta_out, 3072u, 0u);
            }
            sync_chip();

            // Step 4d: n_grp owners scatter in_buf -> 64B-aligned bkt_l1 (ascending tok,ks!) & burst-write to DRAM!
            if (rank < n_grp && g_total_bytes > 0u) {
                uint16_t fill_g[64];
                for (uint32_t idx = 0u; idx < e_per_g; ++idx) {
                    fill_g[idx] = 0u;
                }
                const auto *in_items = (const PfMoeRouteItem *)kInBufL1;
                for (uint32_t r = 0u; r < nc; ++r) {
                    const uint32_t pc = prod_cnt[r];
                    if (pc == 0u) {
                        continue;
                    }
                    const PfMoeRouteItem *rp = in_items + prod_off_pad[r];
                    for (uint32_t i = 0u; i < pc; ++i) {
                        const PfMoeRouteItem it = rp[i];
                        const uint32_t idx = it.pad;
                        auto *dst = (PfMoeRouteItem *)(kBktL1 + local_off_g[idx]) + fill_g[idx]++;
                        dst->tok = it.tok;
                        dst->ks = it.ks;
                        dst->pad = 0u;
                        dst->wt = it.wt;
                    }
                }
                FENCE();
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                gdp_noc1_write_chunked(c.dram_noc1[rank & 7u], scr + kPfMoeBucketsOff + base_off[rank], kBktL1,
                                       g_total_bytes, vc, wr1);
                gdp_noc1_drain(wr1);
            }
            sync_chip();
        } else {
            // Single-core / nc < 8 fallback (e.g. 1-core ttsim): rank 0 builds all 8 channels directly!
            if (rank == 0u) {
                auto *exp_cnt = (uint16_t *)(exp_meta_out + 0u);
                auto *exp_off = (uint32_t *)(exp_meta_out + 1024u);
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    uint32_t cur_b = 0u;
                    uint16_t fill64[64]{};
                    for (uint32_t le = 0u; le < 64u; ++le) {
                        const uint32_t e = (le << 3) | ch;
                        exp_cnt[e] = local_cnt[e];
                        exp_off[e] = cur_b;
                        cur_b += ((uint32_t(local_cnt[e]) * sizeof(PfMoeRouteItem) + 63u) & ~63u);
                    }
                    const uint32_t total_my = my_n * NC_TOP_K;
                    for (uint32_t i = 0u; i < total_my; ++i) {
                        const uint32_t e = my_e[i];
                        if ((e & 7u) == ch) {
                            const uint32_t le = e >> 3;
                            auto *dst = (PfMoeRouteItem *)(kBktL1 + exp_off[e]) + fill64[le]++;
                            *dst = my_it[i];
                        }
                    }
                    FENCE();
                    if (cur_b > 0u) {
                        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                        gdp_noc1_write_chunked(c.dram_noc1[ch], scr + kPfMoeBucketsOff, kBktL1, cur_b, 0u, wr1);
                        gdp_noc1_drain(wr1);
                    }
                }
                FENCE();
                noc1_write_sync(c.dram_noc1[0], scr + kPfMoeExpMetaOff, exp_meta_out, 3072u, 0u);
            }
            sync_chip();
        }
    }
}

// Phase B (Post-Mixer): x_ffn is ALREADY in kPfScrABlk!
// 1. Shared expert via 64x64 GEMM + TRISC1 SFPU clamped_relu2 -> u_shared_blk directly in O_blk (ZERO pf_oblk_to_rm!)
// 2. Min-heap LPT 120-core single-copy 512-expert queue with max_bs=96 NC_PF_TRISC_MOE_GEMM direct-pack w1->h1 & w2->y!
// 3. Deterministic 10-slot SFPU FP32 reduction -> SP RS+RMSNorm+BF16 AG (or AR) -> up_proj + u_shared_blk in O_blk!
// On exit: AllReduced u_ffn [C, 3072] BF16 in kPfScrRmB (or local O_blk if leave_oblk)!
struct PfMoeJob {
    uint16_t e;
    uint16_t b0;
    uint16_t bs;
    uint16_t _pad;
};

[[gnu::noinline]] static void run_pf_moe_post_mixer(const NcLayerDesc &ld, const NcBlockMetaHdr &mh, uint32_t C,
                                                    bool leave_oblk = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t scr = c.pf_scratch_dram_addr;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const bool sp_mode = pf_is_sp_mode(C);
    const bool sp_lat = (ld.pad & kPfFlagSpLatent) != 0u;
    const bool sp_ffn = (ld.pad & kPfFlagSpFfn) != 0u;

    constexpr uint32_t kMoeUSharedBlkBytes = ((kPfMaxMBlks * 48u + 7u) >> 3) * TT_MM_BF16_BLOCK_BYTES; // 3.0 MiB/ch
    constexpr uint32_t kMoeUSharedOff = 0x000000u;                              // [M_blks, 48] O_blk (3.0 MiB/ch)
    constexpr uint32_t kMoeRoutedAccOff = kMoeUSharedOff + kMoeUSharedBlkBytes; // [C, 768] BF16 (768 KiB/ch)
    constexpr uint32_t kMoeZSliceOff = kMoeRoutedAccOff + kPfMaxSlots * 1536u;  // [C, 192] BF16 (192 KiB/ch)
    static_assert(kMoeZSliceOff + kPfMaxSlots * 384u <= kPfScrMiscBytes, "MoE post scratch overflows kPfScrMisc");

    const uint32_t u_shared_blk = scr + kPfScrMisc + kMoeUSharedOff;
    const uint32_t routed_acc = scr + kPfScrMisc + kMoeRoutedAccOff;
    const uint32_t z_slice_rm = scr + kPfScrMisc + kMoeZSliceOff;

    // 1. Shared expert FIRST (while x_ffn is ALREADY in kPfScrABlk!):
    //    shared_w1 fuses clamped_relu2 + direct A_blk output (kPfScrExpOut when sp_ffn, 100% free before Step 2!)
    const uint32_t tm0 = wall_clock();
    {
        const uint32_t m_sh = (sp_mode && sp_ffn) ? (m_blocks >> 2) : m_blocks;
        const uint32_t sh_nb = sp_ffn ? 64u : 16u;
        const uint32_t sh_inter = sp_ffn ? (scr + kPfScrExpOut) : (scr + kPfScrRmA);
        run_gemm64(scr + kPfScrABlk, ld.pf_ffn_w1_addr, sh_inter, m_sh, sh_nb, 48u,
                   nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W1), /*out_mode=*/4u);
        run_gemm64(sh_inter, ld.pf_ffn_w2_addr, u_shared_blk, m_sh, 48u, sh_nb,
                   nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W2));
    }
    nc_prof_add(rank, 7u, wall_clock() - tm0);

    // 2. 5-RISC Lock-Free Work-Stealing 512-Expert Queue (max_bs = 128, rg <= 16, RNE BF16 ExpOut!):
    //    - Descending bs sort + NOC0 AT_INC_GET work-stealing on Core 0 L1 (eliminates straggler tail!)
    //    - NCRISC overlaps OP_Y_SCATTER(prev) on NOC1 during w1(cur), AND overlaps OP_Z_TRANSPOSE(next)
    //      with BRISC NOC0 z_lat prefetch while TRISC0/1/2 finish w2(cur) (100% disjoint L1 & NoCs!)
    //    L1 map (0x050000..0x157000):
    //      0x050000..0x080000 (192 KiB): kZTileL1    [mb=0..1][k=0..47][64x16 BF16 = 2,048 B]
    //      0x080000..0x0C0000 (256 KiB): kH1TileL1   [mb=0..1][s=0..63][64x16 BF16 = 2,048 B]
    //      0x0C0000..0x0F0000 (192 KiB): kYTiledL1   [mb=0..1][s=0..47][64x16 BF16 = 2,048 B]
    //      0x0F0000..0x114000 (144 KiB): kMoeWRingL1 [8 x 18 KiB] (4-strip double-buffered!)
    //      0x114000..0x144000 (192 KiB): kZRowBufL1  [128 x 1,536 B raw z_lat rows]
    //      0x144000..0x14C000 ( 32 KiB): exp_cnt/off, jobs, sorted_jid, atomic ctr/ret, items[2], wt[2], y_stage[4]
    const uint32_t tm1 = wall_clock();
    {
        constexpr uint32_t kMaxBs = 128u;
        constexpr uint32_t kMaxMoeJobs = 1536u;
        static_assert((NC_PF_MAX_CHUNK * NC_TOP_K) / 65u + 512u <= kMaxMoeJobs, "PfMoeJob array too small");
        constexpr uint32_t kZTileL1 = NC_PF_X_ACT_ADDR;                     // 0x050000 (192 KiB)
        constexpr uint32_t kH1TileL1 = kZTileL1 + 2u * 48u * 2048u;         // 0x080000 (256 KiB)
        constexpr uint32_t kYTiledL1 = kH1TileL1 + 2u * 64u * 2048u;        // 0x0C0000 (192 KiB)
        constexpr uint32_t kMoeWRingStride = 0x4800u;                       // 18,432 B >= 64 * 272 (17,408 B)
        constexpr uint32_t kMoeWRingL1 = kYTiledL1 + 2u * 48u * 2048u;      // 0x0F0000 (144 KiB)
        constexpr uint32_t kZRowBufL1 = kMoeWRingL1 + 8u * kMoeWRingStride; // 0x114000 (192 KiB)
        constexpr uint32_t kMetaL1 = kZRowBufL1 + kMaxBs * 1536u;           // 0x144000
        static_assert(kMoeWRingStride >= 64u * 272u && (kMoeWRingStride & 15u) == 0u, "kMoeWRingStride too small");
        static_assert(kMetaL1 + 0x8000u <= 0x157000u, "5-RISC MoE L1 map overflows 0x157000");

        auto *exp_cnt = (uint16_t *)(kMetaL1 + 0x0000u);
        auto *exp_off = (uint32_t *)(kMetaL1 + 0x0400u);
        auto *jobs = (PfMoeJob *)(kMetaL1 + 0x1000u);        // 1536 x 8 B = 12 KiB
        auto *sorted_jid = (uint16_t *)(kMetaL1 + 0x4000u);  // 3 KiB
        auto *cnt_bs = (uint16_t *)(kMetaL1 + 0x5000u);      // 129 x 2 B = 258 B
        const uint32_t next_job_ctr_l1 = kMetaL1 + 0x5400u;  // 16B-aligned atomic counter on Core 0!
        const uint32_t at_ret_l1 = kMetaL1 + 0x5410u;        // 16B-aligned atomic return slot in L1 (NEVER stack!)
        PfMoeRouteItem *job_items[2] = {
            (PfMoeRouteItem *)(kMetaL1 + 0x5800u),
            (PfMoeRouteItem *)(kMetaL1 + 0x5C00u),
        }; // 2 x 1,024 B
        float *job_wt[2] = {
            (float *)(kMetaL1 + 0x6000u),
            (float *)(kMetaL1 + 0x6200u),
        };                                                // 2 x 512 B (16B aligned!)
        const uint32_t y_row_stage = kMetaL1 + 0x6800u;   // 4 x 1,536 B = 6 KiB (exclusive to NCRISC!)

        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], scr + kPfMoeExpMetaOff, (uint32_t)(uintptr_t)exp_cnt, 3072u);
            noc0_mcast_all((uint32_t)(uintptr_t)exp_cnt, (uint32_t)(uintptr_t)exp_cnt, 3072u);
            *(volatile uint32_t *)next_job_ctr_l1 = 0u;
            FENCE();
        }
        sync_chip();

        // Build balanced jobs (max_bs = 128) with 8-item-aligned chunk offsets (64B-aligned DRAM bucket reads!)
        uint32_t n_jobs = 0u;
        for (uint32_t b = 0u; b <= kMaxBs; ++b) {
            cnt_bs[b] = 0u;
        }
        for (uint32_t e = 0u; e < 512u; ++e) {
            const uint32_t nh = exp_cnt[e];
            if (nh == 0u) {
                continue;
            }
            if (nh <= kMaxBs) {
                jobs[n_jobs++] = PfMoeJob{uint16_t(e), 0u, uint16_t(nh), 0u};
                ++cnt_bs[nh];
            } else {
                const uint32_t n_chunks = (nh + kMaxBs - 1u) / kMaxBs;
                uint32_t chunk_bs = (((nh + n_chunks - 1u) / n_chunks) + 7u) & ~7u;
                if (chunk_bs > kMaxBs) {
                    chunk_bs = kMaxBs;
                }
                for (uint32_t b0 = 0u; b0 < nh; b0 += chunk_bs) {
                    const uint32_t bs = (b0 + chunk_bs <= nh) ? chunk_bs : (nh - b0);
                    jobs[n_jobs++] = PfMoeJob{uint16_t(e), uint16_t(b0), uint16_t(bs), 0u};
                    ++cnt_bs[bs];
                }
            }
        }

        // Exact descending counting-sort by bs (largest experts stolen first for optimal load balance!)
        uint32_t off_bs[kMaxBs + 1u];
        uint32_t pos = 0u;
        for (uint32_t b = kMaxBs; b >= 1u; --b) {
            off_bs[b] = pos;
            pos += cnt_bs[b];
        }
        for (uint32_t j = 0u; j < n_jobs; ++j) {
            sorted_jid[off_bs[jobs[j].bs]++] = uint16_t(j);
        }

        // Configure persistent NCRISC fields once for the whole MoE wave (3-endpoint dram_noc0[ch] spread!)
        volatile NcPfNcriscMb &ncm = pf_ncrisc_mb();
        ncm.exp_out_dram = scr + kPfScrExpOut;
        ncm.vc = vc;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            ncm.dram_noc1[ch] = c.dram_noc0[ch];
        }
        FENCE();

        const uint32_t wf_exp1 = nc_ld_wfmt_expert(ld, NC_WFMT_BIT_EXP_W1);
        const uint32_t wf_exp2 = nc_ld_wfmt_expert(ld, NC_WFMT_BIT_EXP_W2);
        const uint32_t w1_exp_ch_b = 8u * ((wf_exp1 == NC_WFMT_BFP4) ? (768u * 9u) : (768u * 17u));
        const uint32_t w2_exp_ch_b = 6u * ((wf_exp2 == NC_WFMT_BFP4) ? (1024u * 9u) : (1024u * 17u));
        // BFP4 strips (<= 9,216 B = 0x2400) pack 16 slots (4 N-blocks!) into the exact same 144 KiB kMoeWRingL1!
        const uint32_t w1_ring_stride = (wf_exp1 == NC_WFMT_BFP4) ? 0x2400u : kMoeWRingStride;
        const uint32_t w1_ring_slots = (wf_exp1 == NC_WFMT_BFP4) ? 16u : 8u;
        const uint32_t w2_ring_stride = (wf_exp2 == NC_WFMT_BFP4) ? 0x2400u : kMoeWRingStride;
        const uint32_t w2_ring_slots = (wf_exp2 == NC_WFMT_BFP4) ? 16u : 8u;

        // Steal next job via lock-free NOC0 AT_INC_GET, read route items, fill weights, & launch NCRISC Z_TRANSPOSE_MT!
        auto steal_job_meta = [&](uint32_t slot, PfMoeJob &out_jb, uint32_t &out_z_seq) -> bool {
            const uint32_t si = noc0_atomic_inc_get(c.lead_coord, next_job_ctr_l1, at_ret_l1);
            if (si >= n_jobs) {
                return false;
            }
            out_jb = jobs[sorted_jid[si]];
            const uint32_t e = out_jb.e;
            const uint32_t b0 = out_jb.b0;
            const uint32_t bs = out_jb.bs;
            const uint32_t rg = (bs + 7u) >> 3;
            const uint32_t item_rd_b = ((bs * sizeof(PfMoeRouteItem)) + 63u) & ~63u;
            noc0_read_sync(c.dram_noc0[e & 7u], scr + kPfMoeBucketsOff + exp_off[e] + b0 * sizeof(PfMoeRouteItem),
                           (uint32_t)(uintptr_t)job_items[slot], item_rd_b);
            for (uint32_t j = 0u; j < bs; ++j) {
                job_wt[slot][j] = job_items[slot][j].wt;
            }
            for (uint32_t j = bs; j < rg * 8u; ++j) {
                job_wt[slot][j] = 0.0f;
            }

            ncm.bs = bs;
            ncm.rg = rg;
            ncm.src_l1 = kZRowBufL1;
            ncm.dst_l1 = kZTileL1;
            ncm.z_ready = 0u;
            out_z_seq = pf_ncrisc_issue(NC_PF_NC_OP_Z_TRANSPOSE_MT);
            return true;
        };

        // Initial cold-start job steal + 6-in-flight NOC0 gather of z_lat[tok, 768] BF16 -> kZRowBufL1.
        auto steal_and_prefetch_z = [&](uint32_t slot, PfMoeJob &out_jb, uint32_t &out_z_seq) -> bool {
            if (!steal_job_meta(slot, out_jb, out_z_seq)) {
                return false;
            }
            const uint32_t bs = out_jb.bs;
            uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
            uint32_t issued = 0u, done = 0u;
            uint32_t tgt[8]{};
            while (done < bs) {
                while (issued < bs && (issued - done) < 6u) {
                    const uint32_t tok = job_items[slot][issued].tok;
                    const uint32_t sl = issued & 7u;
                    noc0_read_chunked(c.dram_noc0[tok & 7u], scr + kPfMoeZLatOff + (tok >> 3) * 1536u,
                                      kZRowBufL1 + issued * 1536u, 1536u, sl, vc, rd_t);
                    tgt[sl] = rd_t;
                    ++issued;
                }
                while (done < issued) {
                    const uint32_t ds = done & 7u;
                    if ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt[ds]) < 0 || !noc_id_idle(kNoc0, ds)) {
                        break;
                    }
                    ++done;
                    ncm.z_ready = done;
                    FENCE();
                }
            }
            return true;
        };

        PfMoeJob cur_jb{};
        PfMoeJob nxt_jb{};
        uint32_t cur_slot = 0u;
        uint32_t z_seq = 0u;
        uint32_t y_seq = 0u;
        uint32_t prev_bs = 0u;
        bool y_pending = false;
        const bool has_cur_init = steal_and_prefetch_z(0u, cur_jb, z_seq);
        bool has_cur = has_cur_init;
        nc_prof_add(rank, 30u, n_jobs);

        while (has_cur) {
            nc_prof_add(rank, 31u, 1u);
            const uint32_t t_zw = wall_clock();
            pf_ncrisc_wait(z_seq); // kZTileL1 is ready and NCRISC is idle!
            nc_prof_add(rank, 28u, wall_clock() - t_zw);
            const uint32_t prev_slot = cur_slot ^ 1u;

            // Launch NCRISC OP_Y_SCATTER_MT(prev) on NOC1 in parallel with w1(cur) on BRISC(NOC0) + 3-TRISC!
            if (y_pending) {
                ncm.bs = prev_bs;
                ncm.src_l1 = kYTiledL1;
                ncm.dst_l1 = y_row_stage;
                ncm.items_l1 = (uint32_t)(uintptr_t)job_items[prev_slot];
                y_seq = pf_ncrisc_issue(NC_PF_NC_OP_Y_SCATTER_MT);
            }

            const uint32_t e = cur_jb.e;
            const uint32_t bs = cur_jb.bs;
            const uint32_t rot = e & 7u;

            // w1_e (64 strips, K=768): 4-strip x 64-row multi-tile GEMM + fused clamped_relu2 -> DIRECT-PACK to kH1TileL1!
            const uint32_t t_w1 = wall_clock();
            run_local_moe_gemm_mt(ld.moe_exp_w1_addr + e * w1_exp_ch_b, 64u, 48u, wf_exp1, bs, rot,
                                  /*act_mode=*/1u, kZTileL1, kH1TileL1, 0u, kMoeWRingL1, w1_ring_stride,
                                  w1_ring_slots);
            nc_prof_add(rank, 24u, wall_clock() - t_w1);

            if (y_pending) {
                const uint32_t t_yw = wall_clock();
                pf_ncrisc_wait(y_seq); // kYTiledL1, job_items[prev_slot], and NCRISC are all free!
                nc_prof_add(rank, 28u, wall_clock() - t_yw);
                y_pending = false;
            }

            // kZTileL1, kZRowBufL1, job_items[prev_slot], and NCRISC are ALL free!
            // Steal next job metadata & start NCRISC Z_TRANSPOSE IMMEDIATELY so it overlaps the entire w2,
            // then stream w2 head + interleave remaining w2 strips & z_lat reads on NOC0!
            const uint32_t t_st = wall_clock();
            const bool has_nxt = steal_job_meta(prev_slot, nxt_jb, z_seq);
            const uint32_t t_w2 = wall_clock();
            nc_prof_add(rank, 26u, t_w2 - t_st);
            // Zero-drain-bubble w2 head for BFP4 (w_pkts=1): pump issues 6 strips immediately then interleaves z_lat
            // so NCRISC Z_TRANSPOSE wakes up immediately without draining NOC0 mid-GEMM!
            const uint32_t w2_pre = (wf_exp2 == NC_WFMT_BFP4) ? 0u : 4u;
            const PfMoeGemmHandle w2h = start_local_moe_gemm_mt_head(
                ld.moe_exp_w2_addr + e * w2_exp_ch_b, 48u, w2_pre, 64u, wf_exp2, bs, rot,
                /*act_mode=*/4u, kH1TileL1, kYTiledL1, (uint32_t)(uintptr_t)job_wt[cur_slot], kMoeWRingL1,
                w2_ring_stride, w2_ring_slots);
            pump_local_moe_gemm_mt_with_z(ld.moe_exp_w2_addr + e * w2_exp_ch_b, 48u, w2_pre, 64u, wf_exp2, rot,
                                          kMoeWRingL1, w2_ring_stride, w2_ring_slots, has_nxt, nxt_jb.bs,
                                          (const uint32_t *)job_items[prev_slot], scr + kPfMoeZLatOff, kZRowBufL1,
                                          ncm);
            const uint32_t t_w2w = wall_clock();
            nc_prof_add(rank, 25u, t_w2w - t_w2);
            finish_local_moe_gemm(w2h);
            nc_prof_add(rank, 27u, wall_clock() - t_w2w);

            prev_bs = bs;
            y_pending = true;
            cur_jb = nxt_jb;
            cur_slot = prev_slot;
            has_cur = has_nxt;
        }
        if (y_pending) {
            ncm.bs = prev_bs;
            ncm.src_l1 = kYTiledL1;
            ncm.dst_l1 = y_row_stage;
            ncm.items_l1 = (uint32_t)(uintptr_t)job_items[cur_slot ^ 1u];
            y_seq = pf_ncrisc_issue(NC_PF_NC_OP_Y_SCATTER_MT);
            pf_ncrisc_wait(y_seq);
        }
    }
    const uint32_t t_sy = wall_clock();
    sync_chip();
    nc_prof_add(rank, 29u, wall_clock() - t_sy);
    nc_prof_add(rank, 8u, wall_clock() - tm1);

    // 3. Deterministic 120-core batched TRISC1 SFPU reduction of BF16 ExpOut[t, 0..9, 768] -> RNE BF16 routed_acc!
    //    1 single 15,360 B NOC0 read per token + 1 single TRISC launch per core (overlapped NOC0/TRISC/NOC1)!
    const uint32_t tm2 = wall_clock();
    {
        constexpr uint32_t kExpTokBytes = NC_TOP_K * 1536u;          // 15,360 B (<= 16 KiB = 1 NOC0 packet!)
        const uint32_t in_ring = NC_PF_SCRATCH_ADDR + 0x00000u;      // 2 x 16 KiB = 32 KiB
        const uint32_t out_ring = NC_PF_SCRATCH_ADDR + 0x08000u;     // 4 x 1,536 B = 6 KiB
        const uint32_t n_toks = (rank < C) ? ((C - 1u - rank) / nc + 1u) : 0u;

        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        auto issue_rd_tok = [&](uint32_t t, uint32_t sb) {
            noc0_read_chunked(c.dram_noc0[t & 7u], scr + kPfScrExpOut + (t >> 3) * kExpTokBytes,
                              in_ring + sb * 0x4000u, kExpTokBytes, sb, vc, rd_t);
        };
        auto wait_rd_tok = [&](uint32_t sb, uint32_t tgt) {
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt) < 0 || !noc_id_idle(kNoc0, sb)) {
            }
        };

        if (n_toks == 1u) {
            issue_rd_tok(rank, 0u);
            wait_rd_tok(0u, rd_t);
            volatile NcPfSpDesc &sd = pf_sp_desc();
            sd.mode = 0u;
            sd.src0_l1 = in_ring;
            sd.out0_l1 = out_ring;
            pf_run_sp_op(NC_PF_TRISC_MOE_EXP_RED);
            gdp_noc1_write_chunked(c.dram_noc1[rank & 7u], routed_acc + (rank >> 3) * 1536u, out_ring, 1536u, vc, wr1);
        } else if (n_toks > 1u) {
            issue_rd_tok(rank, 0u);
            wait_rd_tok(0u, rd_t);

            volatile NcPfSpDesc &sd = pf_sp_desc();
            sd.mode = 0u;
            sd.count = n_toks;
            sd.src0_l1 = in_ring;
            sd.out0_l1 = out_ring;
            sd.w_ready = 1u;
            sd.w_free = 0u;
            sd.o_ready = 0u;
            sd.o_free = 4u;
            const PfSpHandle hr = pf_launch_sp_op(NC_PF_TRISC_MOE_EXP_RED);

            issue_rd_tok(rank + nc, 1u);
            uint32_t nxt_rd_t = rd_t;
            uint32_t slot_tgt[4] = {wr1, wr1, wr1, wr1};
            uint32_t wr_done = 0u;

            for (uint32_t bi = 0u; bi < n_toks; ++bi) {
                const uint32_t t = rank + bi * nc;
                if (bi + 1u < n_toks) {
                    wait_rd_tok((bi + 1u) & 1u, nxt_rd_t);
                    sd.w_ready = bi + 2u;
                    FENCE();
                }
                while (sd.o_ready <= bi) {
                    while (wr_done < bi && (int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                        ++wr_done;
                        sd.o_free = wr_done + 4u;
                        FENCE();
                    }
                    FENCE();
                }
                gdp_noc1_write_chunked(c.dram_noc1[t & 7u], routed_acc + (t >> 3) * 1536u,
                                       out_ring + (bi & 3u) * 0x600u, 1536u, vc, wr1);
                slot_tgt[bi & 3u] = wr1;
                while (wr_done <= bi && (int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                    ++wr_done;
                    sd.o_free = wr_done + 4u;
                    FENCE();
                }
                if (bi + 2u < n_toks) {
                    while (sd.w_free <= bi) {
                        FENCE();
                    }
                    issue_rd_tok(t + 2u * nc, bi & 1u);
                    nxt_rd_t = rd_t;
                }
            }
            while (wr_done < n_toks) {
                if ((int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                    ++wr_done;
                    sd.o_free = wr_done + 4u;
                    FENCE();
                }
            }
            pf_wait_sp_op(hr);
        }
        gdp_noc1_drain(wr1);
    }
    sync_chip();

    // Shared helper for Step 5: Batched dst_dram += src_dram across n_m_blks*48 O_blks in 1 TRISC launch (opcode 43 mode=1)!
    auto add_oblk_pair = [&](uint32_t dst_dram, uint32_t src_dram, uint32_t n_m_blks) {
        const uint32_t total_blk = n_m_blks * 48u;
        const uint32_t n_b = (rank < total_blk) ? ((total_blk - 1u - rank) / nc + 1u) : 0u;
        const uint32_t in_ring = NC_PF_SCRATCH_ADDR + 0x00000u;  // 2 x 16 KiB (dst + src)
        const uint32_t out_ring = NC_PF_SCRATCH_ADDR + 0x08000u; // 4 x 8 KiB
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        uint32_t wr1_o = PHYS_RD32(kNoc1WrAck);
        auto issue_rd2 = [&](uint32_t bi, uint32_t sb) {
            const uint32_t ch = bi & 7u;
            const uint32_t off = (bi >> 3) * TT_MM_BF16_BLOCK_BYTES;
            noc0_read_chunked(c.dram_noc0[ch], dst_dram + off, in_ring + sb * 0x4000u, TT_MM_BF16_BLOCK_BYTES, 0u, vc,
                              rd_t);
            noc0_read_chunked(c.dram_noc0[ch], src_dram + off, in_ring + sb * 0x4000u + 0x2000u, TT_MM_BF16_BLOCK_BYTES,
                              1u, vc, rd_t);
        };
        auto wait_rd2 = [&](uint32_t tgt) {
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u)) {
            }
        };
        if (n_b == 1u) {
            issue_rd2(rank, 0u);
            wait_rd2(rd_t);
            volatile NcPfSpDesc &sd = pf_sp_desc();
            sd.mode = 1u;
            sd.src0_l1 = in_ring;
            sd.out0_l1 = out_ring;
            pf_run_sp_op(NC_PF_TRISC_MOE_EXP_RED);
            gdp_noc1_write_chunked(c.dram_noc1[rank & 7u], dst_dram + (rank >> 3) * TT_MM_BF16_BLOCK_BYTES, out_ring,
                                   TT_MM_BF16_BLOCK_BYTES, vc, wr1_o);
        } else if (n_b > 1u) {
            issue_rd2(rank, 0u);
            wait_rd2(rd_t);
            volatile NcPfSpDesc &sd = pf_sp_desc();
            sd.mode = 1u;
            sd.count = n_b;
            sd.src0_l1 = in_ring;
            sd.out0_l1 = out_ring;
            sd.w_ready = 1u;
            sd.w_free = 0u;
            sd.o_ready = 0u;
            sd.o_free = 4u;
            const PfSpHandle ha = pf_launch_sp_op(NC_PF_TRISC_MOE_EXP_RED);

            issue_rd2(rank + nc, 1u);
            uint32_t nxt_rd_t = rd_t;
            uint32_t slot_tgt[4] = {wr1_o, wr1_o, wr1_o, wr1_o};
            uint32_t wr_done = 0u;

            for (uint32_t it = 0u; it < n_b; ++it) {
                const uint32_t bi = rank + it * nc;
                if (it + 1u < n_b) {
                    wait_rd2(nxt_rd_t);
                    sd.w_ready = it + 2u;
                    FENCE();
                }
                while (sd.o_ready <= it) {
                    while (wr_done < it && (int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                        ++wr_done;
                        sd.o_free = wr_done + 4u;
                        FENCE();
                    }
                    FENCE();
                }
                gdp_noc1_write_chunked(c.dram_noc1[bi & 7u], dst_dram + (bi >> 3) * TT_MM_BF16_BLOCK_BYTES,
                                       out_ring + (it & 3u) * TT_MM_BF16_BLOCK_BYTES, TT_MM_BF16_BLOCK_BYTES, vc,
                                       wr1_o);
                slot_tgt[it & 3u] = wr1_o;
                while (wr_done <= it && (int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                    ++wr_done;
                    sd.o_free = wr_done + 4u;
                    FENCE();
                }
                if (it + 2u < n_b) {
                    while (sd.w_free <= it) {
                        FENCE();
                    }
                    issue_rd2(bi + 2u * nc, it & 1u);
                    nxt_rd_t = rd_t;
                }
            }
            while (wr_done < n_b) {
                if ((int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[wr_done & 3u]) >= 0) {
                    ++wr_done;
                    sd.o_free = wr_done + 4u;
                    FENCE();
                }
            }
            pf_wait_sp_op(ha);
        }
        gdp_noc1_drain(wr1_o);
        sync_chip();
    };

    // 4. Routed-acc AllReduce + RMSNorm(latent_norm, eps=1e-5) -> up_proj -> combine with u_shared_blk!
    if (sp_mode) {
        const uint32_t C_loc = C >> 2;
        const uint32_t m_loc = m_blocks >> 2;
        const uint32_t slots_loc = C_loc >> 3;
        const uint32_t ch_shard_ra = slots_loc * 1536u;
        const uint32_t ch_shard_192 = slots_loc * 384u;
        const uint32_t stage_dram = scr + kPfScrExpOut;
        const uint32_t z192_send = scr + kPfScrRmB; // 4 x ch_shard_192 = 192 KiB/ch (or [C_loc, 768] in sp_lat!)

        const uint32_t t_c0 = wall_clock();
        erisc_dram8_reduce_scatter(routed_acc, stage_dram, ch_shard_ra);
        nc_prof_add(rank, 15u, wall_clock() - t_c0);

        auto *ln_w = (float *)(NC_PF_SCRATCH_ADDR + 0x0000u);                                    // 3,072 B
        const uint32_t sh_l1[2] = {NC_PF_SCRATCH_ADDR + 0x1000u, NC_PF_SCRATCH_ADDR + 0x2800u};  // 2 x 6 KiB
        const uint32_t ar_tmp = NC_PF_SCRATCH_ADDR + 0x4000u;                                    // 1,536 B
        const uint32_t z_out[2] = {NC_PF_SCRATCH_ADDR + 0x4800u, NC_PF_SCRATCH_ADDR + 0x5000u};  // 2 x 1,536 B
        const uint32_t aux_l1 = NC_PF_SCRATCH_ADDR + 0x5800u;                                    // 64 B

        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_latent_norm, (uint32_t)(uintptr_t)ln_w,
                           768u * 4u);
            noc0_mcast_all((uint32_t)(uintptr_t)ln_w, (uint32_t)(uintptr_t)ln_w, 768u * 4u);
        }
        sync_chip();

        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        auto issue_rd_sh4 = [&](uint32_t tl, uint32_t sb) {
            const uint32_t ch = tl & 7u;
            const uint32_t sl_loc = tl >> 3;
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t src = (p == c.chip_rank) ? (routed_acc + c.chip_rank * ch_shard_ra + sl_loc * 1536u)
                                                        : (stage_dram + p * ch_shard_ra + sl_loc * 1536u);
                noc0_read_chunked(c.dram_noc0[ch], src, sh_l1[sb] + p * 1536u, 1536u, p, vc, rd_t);
            }
        };
        auto wait_rd_sh4 = [&](uint32_t tgt) {
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
                   !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
            }
        };

        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        uint32_t wr1_tgt[2] = {wr1, wr1};
        if (rank < C_loc) {
            issue_rd_sh4(rank, 0u);
        }
        uint32_t it = 0u;
        for (uint32_t tl = rank; tl < C_loc; tl += nc, ++it) {
            const uint32_t cur = it & 1u;
            wait_rd_sh4(rd_t);
            if (tl + nc < C_loc) {
                issue_rd_sh4(tl + nc, cur ^ 1u);
            }
            while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr1_tgt[cur]) < 0) {
            }
            // Single-launch fused 4-way BF16 AR + 768-col RMSNorm!
            {
                volatile NcVecOpDesc &vd = pf_vec_desc();
                vd.mode = 6u;
                vd.n_rows = 48u;
                vd.src1_l1 = (uint32_t)(uintptr_t)ln_w;
                vd.src2_l1 = sh_l1[cur];
                vd.src3_l1 = 1536u;
                vd.out0_l1 = z_out[cur];
                vd.out1_l1 = ar_tmp;
                vd.aux_l1 = aux_l1;
                vd.stride0 = 0u;
                vd.stride1 = 48u;
                vd.p0_bits = nc_math::f2u(1.0f / 768.0f);
                vd.p1_bits = nc_math::f2u(1e-5f);
                pf_run_vec_op(NC_PF_TRISC_SFPU_REDUCE_NORM);
            }
            const uint32_t ch = tl & 7u;
            const uint32_t sl_loc = tl >> 3;
            if (sp_lat) {
                // SP-local: write full 768-col [C_loc, 768] BF16 directly to z192_send (ZERO z192 A2A!)
                gdp_noc1_write_chunked(c.dram_noc1[ch], z192_send + sl_loc * 1536u, z_out[cur], 1536u, vc, wr1);
            } else {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t dst_addr = (q == c.chip_rank)
                                                  ? (z_slice_rm + c.chip_rank * ch_shard_192 + sl_loc * 384u)
                                                  : (z192_send + q * ch_shard_192 + sl_loc * 384u);
                    gdp_noc1_write_chunked(c.dram_noc1[ch], dst_addr, z_out[cur] + q * 384u, 384u, vc, wr1);
                }
            }
            wr1_tgt[cur] = wr1;
        }
        gdp_noc1_drain(wr1);

        if (sp_lat) {
            sync_chip();
            nc_prof_add(rank, 9u, wall_clock() - tm2);

            // SP-local up_proj [C/4, 768] -> [C/4, 3072] (sf=24, ZERO z192 A2A!)
            const uint32_t tm3 = wall_clock();
            pf_rm_to_ablk(z192_send, scr + kPfScrABlk, C_loc, 768u, 1536u);
            run_gemm64(scr + kPfScrABlk, ld.pf_moe_up_addr, scr + kPfScrOBlk, m_loc, 48u, 12u,
                       nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_UP));

            if (sp_ffn) {
                // Tier 1b: BOTH u_up (kPfScrOBlk) and u_shared (u_shared_blk) are COMPLETE [m_loc, 48]!
                // leave_oblk fuses u_up + u_shared directly in pf_rs_wide_write_blk(ww_mode=2) (ZERO RS, ZERO add!)
                if (!leave_oblk) {
                    add_oblk_pair(scr + kPfScrOBlk, u_shared_blk, m_loc);
                }
            } else {
                // Tier 3: u_up is COMPLETE [m_loc, 48] (kPfScrOBlk), u_shared is TP=4 PARTIAL [m_blocks, 48]
                // (u_shared_blk). When leave_oblk==true, pf_rs_wide_write_blk(ww_mode=3) fuses RS(u_shared) + u_up + WW
                // in exact order rne_bf16(rne_bf16(sum(u_sh[0..3])) + u_up) -> bit-identical to non-SP & ZERO add pass!
                if (!leave_oblk) {
                    const uint32_t ch_shard_oblk = ((m_loc * 48u) >> 3) * TT_MM_BF16_BLOCK_BYTES;
                    add_oblk_pair(u_shared_blk + c.chip_rank * ch_shard_oblk, scr + kPfScrOBlk, m_loc);
                }
            }
            nc_prof_add(rank, 10u, wall_clock() - tm3);
            return;
        }

        // Non-sp_lat SP path: Direct 192-col RS-as-AllToAll -> contiguous [C, 192] BF16 in z_slice_rm!
        const uint32_t t_c1 = wall_clock();
        erisc_dram8_reduce_scatter(z192_send, z_slice_rm, ch_shard_192);
        nc_prof_add(rank, 15u, wall_clock() - t_c1);
        nc_prof_add(rank, 9u, wall_clock() - tm2);

        const uint32_t tm3 = wall_clock();
        pf_rm_to_ablk(z_slice_rm, scr + kPfScrABlk, C, 192u, 384u);
        run_gemm64(scr + kPfScrABlk, ld.pf_moe_up_addr, scr + kPfScrOBlk, m_blocks, 48u, 3u,
                   nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_UP));

        // 5. Batched BF16 O_blk += u_shared_blk (1 TRISC launch!)
        add_oblk_pair(scr + kPfScrOBlk, u_shared_blk, m_blocks);
        if (!leave_oblk) {
            pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
            pf_all_reduce_bf16_rm(scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
        }
        nc_prof_add(rank, 10u, wall_clock() - tm3);
        return;
    }

    // Non-SP path (C < 2048, non-2048 multiples, 1-chip ttsim, MTP): BF16 AR + RMSNorm + batched O_blk sum!
    pf_all_reduce_bf16_rm(routed_acc, C, 768u, 1536u);

    const uint32_t z_norm_rm = sp_lat ? (scr + kPfScrRmB) : z_slice_rm;
    {
        auto *ln_w = (float *)NC_PF_SCRATCH_ADDR;                  // 3,072 B
        auto *ar = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x1000u);     // 1,536 B BF16
        auto *sl_out = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0x2000u); // up to 1,536 B (sp_lat) or 384 B
        const uint32_t aux_l1 = NC_PF_SCRATCH_ADDR + 0x2800u;      // 64 B scratch (safely >= +0x2600!)

        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_latent_norm, (uint32_t)(uintptr_t)ln_w,
                           768u * 4u);
            noc0_mcast_all((uint32_t)(uintptr_t)ln_w, (uint32_t)(uintptr_t)ln_w, 768u * 4u);
        }
        sync_chip();
        const uint32_t out_row_b = sp_lat ? 1536u : 384u;
        for (uint32_t t = rank; t < C; t += nc) {
            const uint32_t ch = t & 7u;
            const uint32_t slot = t >> 3;
            noc0_read_sync(c.dram_noc0[ch], routed_acc + slot * 1536u, (uint32_t)(uintptr_t)ar, 1536u);

            volatile NcVecOpDesc &vd = pf_vec_desc();
            vd.mode = 2u; // BF16 full-row RMSNorm (+ optional slice)
            vd.n_rows = 48u;
            vd.src0_l1 = (uint32_t)(uintptr_t)ar;
            vd.src1_l1 = (uint32_t)(uintptr_t)ln_w;
            vd.out0_l1 = (uint32_t)(uintptr_t)sl_out;
            vd.aux_l1 = aux_l1;
            vd.stride0 = sp_lat ? 0u : (c.chip_rank * 12u);
            vd.stride1 = sp_lat ? 48u : 12u;
            vd.p0_bits = nc_math::f2u(1.0f / 768.0f);
            vd.p1_bits = nc_math::f2u(1e-5f);
            pf_run_vec_op(NC_PF_TRISC_SFPU_REDUCE_NORM);

            noc1_write_sync(c.dram_noc1[ch], z_norm_rm + slot * out_row_b, (uint32_t)(uintptr_t)sl_out, out_row_b, vc);
        }
    }
    sync_chip();
    nc_prof_add(rank, 9u, wall_clock() - tm2);

    // 5. up_proj -> combine with u_shared_blk -> kPfScrRmB (exact AllReduce only for TP-partial terms!)
    const uint32_t tm3 = wall_clock();
    if (sp_lat) {
        pf_rm_to_ablk(z_norm_rm, scr + kPfScrABlk, C, 768u, 1536u);
        run_gemm64(scr + kPfScrABlk, ld.pf_moe_up_addr, scr + kPfScrOBlk, m_blocks, 48u, 12u,
                   nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_UP));
        if (sp_ffn) {
            // BOTH u_up and u_shared are COMPLETE -> add locally, ZERO AllReduce!
            add_oblk_pair(scr + kPfScrOBlk, u_shared_blk, m_blocks);
            if (!leave_oblk) {
                pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
            }
        } else {
            // u_up is COMPLETE (kPfScrOBlk), u_shared is TP=4 PARTIAL (u_shared_blk):
            // Reduce u_shared across 4 chips FIRST, then add u_up -> exact bit-match to SP ww_mode=3!
            if (!leave_oblk) {
                pf_oblk_to_rm(u_shared_blk, scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
                pf_all_reduce_bf16_rm(scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
                pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfScrRmA, C, NC_DIM, NC_DIM * 2u);
                const uint32_t a_l1 = NC_PF_SCRATCH_ADDR + 0x0000u;
                const uint32_t b_l1 = NC_PF_SCRATCH_ADDR + 0x2000u;
                const uint32_t o_l1 = NC_PF_SCRATCH_ADDR + 0x4000u;
                for (uint32_t t = rank; t < C; t += nc) {
                    const uint32_t ch = t & 7u;
                    const uint32_t off = (t >> 3) * (NC_DIM * 2u);
                    noc0_read_sync(c.dram_noc0[ch], scr + kPfScrRmB + off, a_l1, NC_DIM * 2u);
                    noc0_read_sync(c.dram_noc0[ch], scr + kPfScrRmA + off, b_l1, NC_DIM * 2u);
                    volatile NcVecOpDesc &vd = pf_vec_desc();
                    vd.mode = 2u;
                    vd.n_rows = NC_DIM >> 4;
                    vd.src0_l1 = a_l1;
                    vd.src1_l1 = b_l1;
                    vd.out0_l1 = o_l1;
                    pf_run_vec_op(NC_PF_TRISC_SFPU_AR_SUM);
                    noc1_write_sync(c.dram_noc1[ch], scr + kPfScrRmB + off, o_l1, NC_DIM * 2u, vc);
                }
                sync_chip();
            } else if (c.chip_rank == 0u) {
                add_oblk_pair(u_shared_blk, scr + kPfScrOBlk, m_blocks);
            }
        }
    } else {
        pf_rm_to_ablk(z_norm_rm, scr + kPfScrABlk, C, 192u, 384u);
        run_gemm64(scr + kPfScrABlk, ld.pf_moe_up_addr, scr + kPfScrOBlk, m_blocks, 48u, 3u,
                   nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_UP));
        add_oblk_pair(scr + kPfScrOBlk, u_shared_blk, m_blocks);
        if (!leave_oblk) {
            pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
            pf_all_reduce_bf16_rm(scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
        }
    }
    nc_prof_add(rank, 10u, wall_clock() - tm3);
}

// ============================================================================
// 6. Optional Final Wide-Residual Readout + RMSNorm + Last-Token LM Head
// ============================================================================
[[gnu::noinline]] static void run_pf_last_lm_head(uint32_t C, uint32_t C_real = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t C_eff = (C_real > 0u && C_real < C) ? C_real : C;
    const bool sp_mode = pf_is_sp_mode(C);
    uint32_t owner_chip = 3u;

    if (sp_mode) {
        owner_chip = pf_gather_last_tok_streams_sp(NC_PF_SCRATCH_ADDR + 0x10000u, C, C_eff);
    }

    // Lead Core reads final_meta_addr (final_rl[4] @ +0, final_norm_w @ +64) + R[0..2][C_eff-1],
    // computes x_final [3072] BF16 via TRISC1 SFPU, tiles & broadcasts into NC_PF_X_ACT_ADDR on ALL cores!
    if (rank == 0u) {
        auto *rl = (float *)NC_PF_SCRATCH_ADDR;                  // 64 B
        auto *nw = (float *)(NC_PF_SCRATCH_ADDR + 0x1000u);      // 12,288 B
        uint32_t r0_addr = NC_PF_SCRATCH_ADDR + 0x4000u;         // 6,144 B
        uint32_t r1_addr = NC_PF_SCRATCH_ADDR + 0x6000u;         // 6,144 B
        uint32_t r2_addr = NC_PF_SCRATCH_ADDR + 0x8000u;         // 6,144 B
        auto *x_bf = (uint16_t *)(NC_PF_SCRATCH_ADDR + 0xA000u); // 6,144 B
        const uint32_t aux_l1 = NC_PF_SCRATCH_ADDR + 0xC000u;    // 64 B scratch

        noc0_read_sync(c.dram_noc0[0], c.final_meta_addr, (uint32_t)(uintptr_t)rl, 64u);
        noc0_read_sync(c.dram_noc0[0], c.final_meta_addr + 64u, (uint32_t)(uintptr_t)nw, NC_DIM * 4u);
        float alpha[3];
        for (uint32_t s = 0u; s < 3u; ++s) {
            alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(rl[s])));
        }
        if (sp_mode) {
            const uint32_t sp_base = NC_PF_SCRATCH_ADDR + 0x10000u + owner_chip * 0x5000u;
            r0_addr = sp_base + 0u * (NC_DIM * 2u);
            r1_addr = sp_base + 1u * (NC_DIM * 2u);
            r2_addr = sp_base + 2u * (NC_DIM * 2u);
        } else {
            const uint32_t t = C_eff - 1u;
            const uint32_t ch = t & 7u;
            const uint32_t base = c.pf_scratch_dram_addr + kPfScrStreams + (t >> 3) * (3u * NC_DIM * 2u);
            noc0_read_sync(c.dram_noc0[ch], base + 0u * (NC_DIM * 2u), r0_addr, NC_DIM * 2u);
            noc0_read_sync(c.dram_noc0[ch], base + 1u * (NC_DIM * 2u), r1_addr, NC_DIM * 2u);
            noc0_read_sync(c.dram_noc0[ch], base + 2u * (NC_DIM * 2u), r2_addr, NC_DIM * 2u);
        }

        volatile NcVecOpDesc &vd = pf_vec_desc();
        vd.mode = 0u;
        vd.n_rows = NC_DIM >> 4;
        vd.src0_l1 = r0_addr;
        vd.src1_l1 = r1_addr;
        vd.src2_l1 = r2_addr;
        vd.src3_l1 = (uint32_t)(uintptr_t)nw;
        vd.out0_l1 = (uint32_t)(uintptr_t)x_bf;
        vd.aux_l1 = aux_l1;
        vd.p0_bits = nc_math::f2u(alpha[0]);
        vd.p1_bits = nc_math::f2u(alpha[1]);
        vd.p2_bits = nc_math::f2u(alpha[2]);
        vd.p3_bits = nc_math::f2u(1.0f / float(NC_DIM));
        vd.p4_bits = nc_math::f2u(1e-5f);
        pf_run_vec_op(NC_PF_TRISC_PF_WR_MATCH);

        tile_x_to_pf_l1(x_bf, 1u, NC_DIM);
        noc0_mcast_all(NC_PF_X_ACT_ADDR, NC_PF_X_ACT_ADDR, NC_DIM * 2u);
    }
    sync_chip();

    // 120 cores compute disjoint slices of lm_head_strips_chip (4,096 strips/chip = 65,536 vocab/chip!)
    // Writes 64 B FP32 per strip to 8-ch striped c.logits_out_dram_addr (EXACT match to overlay_decode!)
    const uint32_t total_strips = c.lm_head_strips_chip;
    const uint32_t my_strips = (rank < total_strips) ? ((total_strips - 1u - rank) / nc + 1u) : 0u;
    auto *out64 = (float *)NC_PF_SCRATCH_ADDR; // 64 B (16 floats)
    run_local_mvmul16(c.lm_head_addr, rank, nc, my_strips, NC_DIM >> 4, c.wfmt_lmhead, 1u, 0u,
                      [&](uint32_t global_s, const float *out_f) {
                          for (uint32_t oc = 0u; oc < 16u; ++oc) {
                              out64[oc] = out_f[oc];
                          }
                          FENCE();
                          noc1_write_sync(c.dram_noc1[global_s & 7u], c.logits_out_dram_addr + (global_s >> 3) * 64u,
                                          (uint32_t)(uintptr_t)out64, 64u, rank & 3u);
                      });
    sync_chip();
}

// Compute final wide-residual readout + RMSNorm for ALL C_eff prefill tokens -> save to pf_hidden_dram_addr (8-ch)
// AND copy the last real token's hidden state h_{C_eff-1} to mtp_hidden_dram_addr + user_slot * 6144 (ch0) for zero-copy MTP!
[[gnu::noinline]] static void pf_save_all_final_norm(uint32_t C, uint32_t user_slot, uint32_t C_real = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t C_eff = (C_real > 0u && C_real < C) ? C_real : C;
    auto *rl = (float *)(NC_DEC_SCALAR_ADDR + 0x400u);
    noc0_read_sync(c.dram_noc0[0], c.final_meta_addr, (uint32_t)(uintptr_t)rl, 64u);
    float final_rl[3] = {rl[0], rl[1], rl[2]};
    if (pf_is_sp_mode(C)) {
        pf_wide_read_norm_sp(final_rl, c.final_meta_addr + 64u, C, true);
    } else {
        pf_wide_read_norm(final_rl, c.final_meta_addr + 64u, C, true);
    }

    const uint32_t src_rm = c.pf_scratch_dram_addr + kPfScrRmA;
    auto *tmp = (uint16_t *)NC_PF_SCRATCH_ADDR;
    for (uint32_t t = rank; t < C_eff; t += nc) {
        const uint32_t ch = t & 7u;
        const uint32_t slot = t >> 3;
        noc0_read_sync(c.dram_noc0[ch], src_rm + slot * (NC_DIM * 2u), (uint32_t)(uintptr_t)tmp, NC_DIM * 2u);
        if (c.pf_hidden_dram_addr != 0u) {
            noc1_write_sync(c.dram_noc1[ch], c.pf_hidden_dram_addr + slot * (NC_DIM * 2u), (uint32_t)(uintptr_t)tmp,
                            NC_DIM * 2u, vc);
        }
        if (t + 1u == C_eff && c.mtp_hidden_dram_addr != 0u) {
            noc1_write_sync(c.dram_noc1[0], c.mtp_hidden_dram_addr + user_slot * (NC_DIM * 2u),
                            (uint32_t)(uintptr_t)tmp, NC_DIM * 2u, vc);
        }
    }
    sync_chip();
}

} // namespace nc_pf
