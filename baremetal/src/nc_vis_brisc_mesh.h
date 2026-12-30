// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 120/100-core chunked L1-to-L1 mesh transposes (RM<->A_blk/O_blk), 2x2 PatchMerger pack,
// and 64x64 A_blk native SFPU SwiGLU for Stage 6 overlay_vision.
#pragma once

#include "nc_vis_brisc_noc.h"

namespace nc_vis {

// Chunked RM BF16 [n_tok, k_blocks*64] (token-striped ch=t&7) -> A_blk [mb, k_blocks] (ch=gm&7).
[[gnu::noinline]] static void vis_rm_to_ablk(uint32_t rm_dram, uint32_t ablk_dram, uint32_t n_tok, uint32_t k_blocks) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t mb_tot = (n_tok + 63u) >> 6;
    const uint32_t row_bytes = k_blocks * 128u; // 64 BF16 = 128 B per k_block
    constexpr uint32_t kChunkM = 64u;           // <= 4096 tokens/chunk -> L1 safe on 10-col TP=4 1540px!
    const uint32_t vc = rank & 3u;

    for (uint32_t gm0 = 0u; gm0 < mb_tot; gm0 += kChunkM) {
        const uint32_t cm = (mb_tot - gm0 < kChunkM) ? (mb_tot - gm0) : kChunkM;
        const uint32_t t_base = gm0 * 64u;
        const uint32_t t_end = (t_base + cm * 64u < n_tok) ? (t_base + cm * 64u) : n_tok;
        const uint32_t c_tok = (t_end > t_base) ? (t_end - t_base) : 0u;
        const uint32_t tot_blks = cm * k_blocks;
        const uint32_t my_blks = (rank < tot_blks) ? ((tot_blks - 1u - rank) / nc + 1u) : 0u;
        const uint32_t kBlkBuf = NC_VIS_DATA_ADDR;
        const uint32_t kRowTmp = kBlkBuf + ((my_blks * 8192u + 63u) & ~63u);

        // Zero owned 64x64 A_blk slots (handles padding rows > n_tok automatically!)
        auto *zp = (uint32_t *)kBlkBuf;
        for (uint32_t i = 0u; i < my_blks * 2048u; ++i) {
            zp[i] = 0u;
        }
        FENCE();
        sync_chip();

        // Phase 1: Each core reads its assigned tokens from DRAM -> scatters 32 B strips to block owners via NOC0 L1
        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
        for (uint32_t lt = rank; lt < c_tok; lt += nc) {
            const uint32_t t = t_base + lt;
            const uint32_t gm_loc = lt >> 6;
            const uint32_t r = lt & 63u;
            const uint32_t buf = kRowTmp + ((lt / nc) & 1u) * ((row_bytes + 63u) & ~63u);
            noc0_read_sync(c.dram_noc0[t & 7u], rm_dram + (t >> 3) * row_bytes, buf, row_bytes);
            for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
                const uint32_t bidx = gm_loc * k_blocks + kb;
                const uint32_t owner = bidx % nc;
                const uint32_t oslot = bidx / nc;
                const uint32_t dst_blk = kBlkBuf + oslot * 8192u;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const uint32_t src_addr = buf + kb * 128u + fc * 32u;
                    const uint32_t dst_addr = dst_blk + fc * 2048u + r * 32u;
                    if (owner == rank) {
                        const auto *s32 = (const uint32_t *)src_addr;
                        auto *d32 = (uint32_t *)dst_addr;
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            d32[w] = s32[w];
                        }
                    } else {
                        noc0_l1_write_async(self_coord, c.all_coords[owner], dst_addr, src_addr, 32u, vc, wr0);
                    }
                }
            }
            noc0_l1_drain(wr0);
        }
        sync_chip();

        // Phase 2: Each block owner writes its completed 8 KiB A_blk blocks to DRAM via NOC1
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t s = 0u; s < my_blks; ++s) {
            const uint32_t bidx = rank + s * nc;
            const uint32_t gm = gm0 + bidx / k_blocks;
            const uint32_t kb = bidx % k_blocks;
            const uint32_t ch = gm & 7u;
            const uint32_t dst = ablk_dram + ((gm >> 3) * k_blocks + kb) * 8192u;
            noc1_write_chunked(c.dram_noc1[ch], dst, kBlkBuf + s * 8192u, 8192u, vc, wr1);
        }
        noc1_drain(wr1);
        sync_chip();
    }
}

// Chunked O_blk or A_blk [mb, n_blocks] (BF16 or FP32) -> RM [n_tok, n_blocks*64] (token-striped ch=t&7).
[[gnu::noinline]] static void vis_oblk_to_rm(uint32_t oblk_dram, uint32_t rm_dram, uint32_t n_tok, uint32_t n_blocks,
                                             bool is_fp32, bool src_ablk = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t mb_tot = (n_tok + 63u) >> 6;
    const uint32_t elem_b = is_fp32 ? 4u : 2u;
    const uint32_t strip_b = 16u * elem_b; // 32 B BF16 or 64 B FP32
    const uint32_t face_b = 64u * strip_b; // 2048 B or 4096 B
    const uint32_t blk_b = 4u * face_b;    // 8192 B or 16384 B
    const uint32_t row_b = n_blocks * 64u * elem_b;
    constexpr uint32_t kChunkM = 64u;
    const uint32_t vc = rank & 3u;

    for (uint32_t gm0 = 0u; gm0 < mb_tot; gm0 += kChunkM) {
        const uint32_t cm = (mb_tot - gm0 < kChunkM) ? (mb_tot - gm0) : kChunkM;
        const uint32_t t_base = gm0 * 64u;
        const uint32_t t_end = (t_base + cm * 64u < n_tok) ? (t_base + cm * 64u) : n_tok;
        const uint32_t c_tok = (t_end > t_base) ? (t_end - t_base) : 0u;
        const uint32_t my_toks = (rank < c_tok) ? ((c_tok - 1u - rank) / nc + 1u) : 0u;
        const uint32_t kTokBuf = NC_VIS_DATA_ADDR;
        const uint32_t kBlkTmp = kTokBuf + ((my_toks * row_b + 63u) & ~63u);

        sync_chip();
        // Phase 1: Each core reads assigned O_blk blocks -> scatters rows to token owners via NOC0 L1
        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
        const uint32_t tot_blks = cm * n_blocks;
        for (uint32_t bi = rank; bi < tot_blks; bi += nc) {
            const uint32_t gm_loc = bi / n_blocks;
            const uint32_t gn = bi % n_blocks;
            const uint32_t gm = gm0 + gm_loc;
            const uint32_t out_idx = gm * n_blocks + gn;
            const uint32_t src_ch = src_ablk ? (gm & 7u) : (out_idx & 7u);
            const uint32_t src_slot = src_ablk ? ((gm >> 3) * n_blocks + gn) : (out_idx >> 3);
            const uint32_t bbuf = kBlkTmp + ((bi / nc) & 1u) * blk_b;
            noc0_read_sync(c.dram_noc0[src_ch], oblk_dram + src_slot * blk_b, bbuf, blk_b);
            const uint32_t r_max = (t_base + gm_loc * 64u + 64u <= t_end) ? 64u : (t_end - (t_base + gm_loc * 64u));
            for (uint32_t r = 0u; r < r_max; ++r) {
                const uint32_t lt = gm_loc * 64u + r;
                const uint32_t owner = lt % nc;
                const uint32_t oslot = lt / nc;
                const uint32_t dst_row = kTokBuf + oslot * row_b + gn * 4u * strip_b;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const uint32_t src_addr = bbuf + fc * face_b + r * strip_b;
                    const uint32_t dst_addr = dst_row + fc * strip_b;
                    if (owner == rank) {
                        const auto *s32 = (const uint32_t *)src_addr;
                        auto *d32 = (uint32_t *)dst_addr;
                        for (uint32_t w = 0u; w < (strip_b >> 2); ++w) {
                            d32[w] = s32[w];
                        }
                    } else {
                        noc0_l1_write_async(self_coord, c.all_coords[owner], dst_addr, src_addr, strip_b, vc, wr0);
                    }
                }
            }
            noc0_l1_drain(wr0);
        }
        sync_chip();

        // Phase 2: Each token owner writes its completed rows to DRAM via NOC1
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t s = 0u; s < my_toks; ++s) {
            const uint32_t t = t_base + rank + s * nc;
            noc1_write_chunked(c.dram_noc1[t & 7u], rm_dram + (t >> 3) * row_b, kTokBuf + s * row_b, row_b, vc, wr1);
        }
        noc1_drain(wr1);
        sync_chip();
    }
}

// 120-core persistent 4-slot ring 64x64 O_blk 8-channel striped SFPU SwiGLU: w13_oblk[mb, 2*n_half] -> out_oblk[mb, n_half].
// Single persistent TRISC launch per core + double-buffered Dst + fixed per-core DRAM channel (ch = rank & 7) across
// ALL resolutions (448/896/1540) and both SP=4 (n_half=96) & TP=4 (n_half=24) since n_half % 8 == 0!
[[gnu::noinline]] static void vis_swiglu_ablk(uint32_t w13_oblk, uint32_t out_oblk, uint32_t mb, uint32_t n_half) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t total = mb * n_half;
    const uint32_t n_w13 = n_half * 2u;

    const bool ch_pinned = (nc >= 8u && (n_half & 7u) == 0u);
    const uint32_t my_ch = rank & 7u;
    const uint32_t tot_ch = ch_pinned ? ((total + 7u - my_ch) >> 3) : total;
    const uint32_t c_in_ch = ch_pinned ? (rank >> 3) : rank;
    const uint32_t nc_ch = ch_pinned ? ((nc + 7u - my_ch) >> 3) : nc;
    const uint32_t n_blks = (c_in_ch < tot_ch) ? ((tot_ch - 1u - c_in_ch) / nc_ch + 1u) : 0u;

    auto get_oidx = [&](uint32_t it) -> uint32_t {
        const uint32_t bi = c_in_ch + it * nc_ch;
        return ch_pinned ? (my_ch + (bi << 3)) : bi;
    };

    if (n_blks > 0u) {
        volatile NcVisTriscDesc &d = vis_desc();
        d.addr0 = NC_VIS_DATA_ADDR;
        d.p0 = n_blks;
        d.w_ready = 0u;
        d.w_free = 0u;
        d.out_ready = 0u;
        d.slot_flags[0] = 0u;
        d.sem_init_done = 0u;
        d.op = ++g_vis_op_seq;
        FENCE();

        const uint32_t s0 = trisc_issue(0u, NC_VIS_TRISC_SWIGLU_BLK);
        const uint32_t s1 = trisc_issue(1u, NC_VIS_TRISC_SWIGLU_BLK);
        const uint32_t s2 = trisc_issue(2u, NC_VIS_TRISC_SWIGLU_BLK);

        uint32_t rd_issued = 0u, rd_landed = 0u;
        uint32_t wr_issued = 0u, wr_done = 0u;
        uint32_t rd_cnt = PHYS_RD32(kNoc0RdResp);
        uint32_t wr_cnt = PHYS_RD32(kNoc1WrAck);
        uint32_t rd_target[4] = {};
        uint32_t wr_target[4] = {};

        while (wr_done < n_blks) {
            while (rd_issued < n_blks && (rd_issued - d.w_free) < 4u && (rd_issued - rd_landed) < 3u) {
                const uint32_t sl = rd_issued & 3u;
                const uint32_t out_idx = get_oidx(rd_issued);
                const uint32_t gm = out_idx / n_half;
                const uint32_t gn = out_idx - gm * n_half;
                const uint32_t g_idx = gm * n_w13 + gn;
                const uint32_t u_idx = g_idx + n_half;
                const uint32_t slot_l1 = NC_VIS_DATA_ADDR + sl * 24576u;
                noc0_read_chunked(c.dram_noc0[g_idx & 7u], w13_oblk + (g_idx >> 3) * 8192u, slot_l1, 8192u, sl * 2u, vc,
                                  rd_cnt);
                noc0_read_chunked(c.dram_noc0[u_idx & 7u], w13_oblk + (u_idx >> 3) * 8192u, slot_l1 + 8192u, 8192u,
                                  sl * 2u + 1u, vc, rd_cnt);
                rd_target[sl] = rd_cnt;
                ++rd_issued;
            }
            while (rd_landed < rd_issued) {
                const uint32_t sl = rd_landed & 3u;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_target[sl]) < 0 || !noc_id_idle(kNoc0, sl * 2u) ||
                    !noc_id_idle(kNoc0, sl * 2u + 1u)) {
                    break;
                }
                ++rd_landed;
                d.w_ready = rd_landed;
                FENCE();
            }
            while (wr_issued < d.out_ready && (wr_issued - wr_done) < 4u) {
                const uint32_t sl = wr_issued & 3u;
                const uint32_t out_idx = get_oidx(wr_issued);
                const uint32_t och = out_idx & 7u;
                noc1_write_chunked(c.dram_noc0[och], out_oblk + (out_idx >> 3) * 8192u,
                                   NC_VIS_DATA_ADDR + sl * 24576u + 16384u, 8192u, och & 3u, wr_cnt, 10u + sl);
                wr_target[sl] = wr_cnt;
                ++wr_issued;
            }
            while (wr_done < wr_issued) {
                const uint32_t sl = wr_done & 3u;
                if ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_target[sl]) < 0 || !noc_id_idle(kNoc1, 10u + sl)) {
                    break;
                }
                ++wr_done;
                d.slot_flags[0] = wr_done;
                FENCE();
            }
        }

        trisc_wait(0u, s0);
        trisc_wait(1u, s1);
        trisc_wait(2u, s2);
        noc1_drain(wr_cnt);
    }
    sync_chip();
}

// 120-core 2x2 PatchMerger pack: RM [n_local, 2048] -> A_blk [mb_m, kb_m]
// SP=4: kb_m=128 (concat p0,p1,p2,p3 -> 8192d); TP=4: kb_m=32 (chip r picks sub-patch p_r -> 2048d).
[[gnu::noinline]] static void vis_pack_merger_to_ablk(uint32_t rm_dram, uint32_t ablk_dram, uint32_t hm_cnt,
                                                      uint32_t w_p, bool sp_mode, uint32_t chip_rank) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t w_m = w_p >> 1;
    const uint32_t n_m = hm_cnt * w_m;
    const uint32_t mb_m = (n_m + 63u) >> 6;
    const uint32_t k_blocks = sp_mode ? 128u : 32u;
    const uint32_t n_sub = sp_mode ? 4u : 1u;
    const uint32_t vc = rank & 3u;
    constexpr uint32_t kChunkM = 32u; // <= 2048 merged tokens -> max 32*128/100 = 41 blks = 328 KiB L1!

    for (uint32_t gm0 = 0u; gm0 < mb_m; gm0 += kChunkM) {
        const uint32_t cm = (mb_m - gm0 < kChunkM) ? (mb_m - gm0) : kChunkM;
        const uint32_t mt_base = gm0 * 64u;
        const uint32_t mt_end = (mt_base + cm * 64u < n_m) ? (mt_base + cm * 64u) : n_m;
        const uint32_t c_mt = (mt_end > mt_base) ? (mt_end - mt_base) : 0u;
        const uint32_t tot_blks = cm * k_blocks;
        const uint32_t my_blks = (rank < tot_blks) ? ((tot_blks - 1u - rank) / nc + 1u) : 0u;
        const uint32_t kBlkBuf = NC_VIS_DATA_ADDR;
        const uint32_t kPatchBuf = kBlkBuf + ((my_blks * 8192u + 63u) & ~63u);

        auto *zp = (uint32_t *)kBlkBuf;
        for (uint32_t i = 0u; i < my_blks * 2048u; ++i) {
            zp[i] = 0u;
        }
        FENCE();
        sync_chip();

        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
        for (uint32_t lmt = rank; lmt < c_mt; lmt += nc) {
            const uint32_t mt = mt_base + lmt;
            const uint32_t hm_loc = mt / w_m;
            const uint32_t wm = mt % w_m;
            const uint32_t gm_loc = lmt >> 6;
            const uint32_t r = lmt & 63u;
            for (uint32_t si = 0u; si < n_sub; ++si) {
                const uint32_t sp_idx = sp_mode ? si : chip_rank;
                const uint32_t p = (2u * hm_loc + (sp_idx >> 1)) * w_p + (2u * wm + (sp_idx & 1u));
                noc0_read_sync(c.dram_noc0[p & 7u], rm_dram + (p >> 3) * 4096u, kPatchBuf, 4096u);
                const uint32_t kb_off = si * 32u;
                for (uint32_t kb = 0u; kb < 32u; ++kb) {
                    const uint32_t bidx = gm_loc * k_blocks + kb_off + kb;
                    const uint32_t owner = bidx % nc;
                    const uint32_t oslot = bidx / nc;
                    const uint32_t dst_blk = kBlkBuf + oslot * 8192u;
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        const uint32_t src_addr = kPatchBuf + kb * 128u + fc * 32u;
                        const uint32_t dst_addr = dst_blk + fc * 2048u + r * 32u;
                        if (owner == rank) {
                            const auto *s32 = (const uint32_t *)src_addr;
                            auto *d32 = (uint32_t *)dst_addr;
                            for (uint32_t w = 0u; w < 8u; ++w) {
                                d32[w] = s32[w];
                            }
                        } else {
                            noc0_l1_write_async(self_coord, c.all_coords[owner], dst_addr, src_addr, 32u, vc, wr0);
                        }
                    }
                }
                noc0_l1_drain(wr0);
            }
        }
        sync_chip();

        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t s = 0u; s < my_blks; ++s) {
            const uint32_t bidx = rank + s * nc;
            const uint32_t gm = gm0 + bidx / k_blocks;
            const uint32_t kb = bidx % k_blocks;
            const uint32_t ch = gm & 7u;
            const uint32_t dst = ablk_dram + ((gm >> 3) * k_blocks + kb) * 8192u;
            noc1_write_chunked(c.dram_noc1[ch], dst, kBlkBuf + s * 8192u, 8192u, vc, wr1);
        }
        noc1_drain(wr1);
        sync_chip();
    }
}

} // namespace nc_vis
