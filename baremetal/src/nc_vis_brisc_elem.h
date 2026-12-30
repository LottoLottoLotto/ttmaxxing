// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused FP32 Residual Add + RMSNorm (+ optional direct O_blk unblock & direct A_blk scatter),
// TP=4 ERISC1 AllReduce, BF16->FP32 conversion, and stage diagnostic dump for Stage 6 overlay_vision.
#pragma once

#include "nc_vis_brisc_noc.h"

namespace nc_vis {

// Convert token-striped BF16 RM [n_tok, 2048] -> FP32 X_res [n_tok, 2048] (used once after patch_conv).
[[gnu::noinline]] static void vis_bf16_rm_to_f32_xres(uint32_t bf16_dram, uint32_t xres_dram, uint32_t n_tok) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t kIn = NC_VIS_DATA_ADDR;
    const uint32_t kOut = kIn + 4096u;
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);

    for (uint32_t t = rank; t < n_tok; t += nc) {
        noc0_read_sync(c.dram_noc0[t & 7u], bf16_dram + (t >> 3) * 4096u, kIn, 4096u);
        const auto *src = (const uint16_t *)kIn;
        auto *dst = (uint32_t *)kOut;
        for (uint32_t i = 0u; i < 2048u; ++i) {
            dst[i] = uint32_t(src[i]) << 16;
        }
        FENCE();
        noc1_write_chunked(c.dram_noc1[t & 7u], xres_dram + (t >> 3) * 8192u, kOut, 8192u, vc, wr1);
        noc1_drain(wr1);
    }
    sync_chip();
}

// Convert BF16 A_blk [mb, n_blocks] -> FP32 A_blk [mb, n_blocks] in-place-safe (used once after PatchConv in SP=4).
[[gnu::noinline]] static void vis_bf16_ablk_to_f32_ablk(uint32_t bf16_ablk, uint32_t f32_ablk, uint32_t mb,
                                                        uint32_t n_blocks) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t tot = mb * n_blocks;
    const uint32_t kIn = NC_VIS_DATA_ADDR;
    const uint32_t kOut[2] = {kIn + 8192u, kIn + 8192u + 16384u};
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    uint32_t wr1_slot[2] = {wr1, wr1};
    uint32_t iter = 0u;

    for (uint32_t bi = rank; bi < tot; bi += nc, ++iter) {
        const uint32_t ch = bi & 7u;
        const uint32_t slot = bi >> 3;
        const uint32_t pp = iter & 1u;
        noc0_read_sync(c.dram_noc0[ch], bf16_ablk + slot * 8192u, kIn, 8192u);
        noc1_drain(wr1_slot[pp]);
        const auto *src = (const uint16_t *)kIn;
        auto *dst = (uint32_t *)kOut[pp];
        for (uint32_t i = 0u; i < 4096u; ++i) {
            dst[i] = uint32_t(src[i]) << 16;
        }
        FENCE();
        noc1_write_chunked(c.dram_noc1[ch], f32_ablk + slot * 16384u, kOut[pp], 16384u, vc, wr1);
        wr1_slot[pp] = wr1;
    }
    noc1_drain(wr1);
    sync_chip();
}

// Block-Native SP=4 Residual Add + Row-AllReduce Exact FP32 RMSNorm (ZERO O_blk<->RM<->A_blk mesh transposes!).
// Uses O_blk 8-channel striping (ch = (gm*32 + gn) & 7) for X_res & dX so all 12 columns in every row spread evenly
// across all 8 GDDR6 channels (8x higher per-row DRAM bandwidth!). Writes either O_blk (ln_pre) or A_blk (norms).
[[gnu::noinline]] static void vis_res_add_rmsnorm_blk(uint32_t xres_dram, uint32_t dx_dram, uint32_t norm_w_dram,
                                                      uint32_t out_dram, uint32_t n_tok, uint32_t mode,
                                                      bool fp32_norm_out, bool out_is_oblk, uint32_t vis_flags) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t my_r = c.grid_row;
    const uint32_t my_c = c.grid_col;
    const uint32_t R = c.grid_rows;
    const uint32_t C = c.grid_cols;
    const uint32_t my_y = c.row_y[my_r];
    const uint32_t row_lead_coord = c.col_x[0] | (my_y << 6);
    const uint32_t vc = (my_r + my_c) & 3u;

    constexpr uint32_t kNBlk = 32u;
    const uint32_t mb = (n_tok + 63u) >> 6;
    const bool split_half = (mb * 2u <= R);
    const uint32_t n_rows = split_half ? 32u : 64u;
    const uint32_t total_jobs = split_half ? (mb * 2u) : mb;
    // Assign extra blocks to cols 0..(32%C - 1) so col 0 (lead) is balanced with max-work columns!
    const uint32_t base_gn = kNBlk / C;
    const uint32_t rem_gn = kNBlk % C;
    const uint32_t my_gn = base_gn + (my_c < rem_gn ? 1u : 0u);
    const uint32_t gn_beg = my_c * base_gn + (my_c < rem_gn ? my_c : rem_gn);
    const bool dx_f32 = (mode == 2u);
    const uint32_t p2_p1 = (vis_flags & NC_VIS_FLAG_BF16_RES) ? 1u : 0u;
    const uint32_t p2_p2 = fp32_norm_out ? 1u : 0u;

    // Uniform L1 map across ALL cores (max my_gn = 4 -> 64 KiB/slot; total ~336 KiB << 1,052 KiB!)
    const uint32_t kNormW = NC_VIS_DATA_ADDR;                    // 8,192 B
    const uint32_t kXres[2] = {kNormW + 8192u, kNormW + 73728u}; // 2 * 64 KiB
    const uint32_t kDx = kXres[1] + 65536u;                      // 64 KiB
    const uint32_t kOut[2] = {kDx + 65536u, kDx + 131072u};      // 2 * 64 KiB
    const uint32_t kSqRaw = kOut[1] + 65536u;                    // 4,096 B (64 * 64 B)
    const uint32_t kPartSq = kSqRaw + 4096u;                     // 256 B
    const uint32_t kRowSqArr = kPartSq + 256u;                   // 14 * 256 = 3,584 B (uniform on Col 0!)
    const uint32_t kInvRms = kRowSqArr + 3584u;                  // 256 B (uniform across all cols!)

    // Pre-build NOC0 +X row-multicast rects on Col 0 (harvested 10-col & 12-col safe, <= 2 rects vs 22 unicasts!)
    uint32_t row_rects[4] = {};
    uint32_t n_row_rects = 0u;
    if (my_c == 0u && C > 1u) {
        const uint32_t my_x = c.col_x[0];
        uint32_t run_beg = c.col_x[0];
        uint32_t run_end = run_beg;
        for (uint32_t ci = 1u; ci <= C; ++ci) {
            const uint32_t nx = (ci < C) ? c.col_x[ci] : 0xFFFFu;
            if (ci < C && nx == run_end + 1u) {
                run_end = nx;
            } else {
                if (!(run_beg == run_end && run_beg == my_x) && n_row_rects < 4u) {
                    row_rects[n_row_rects++] = (run_beg << 12) | (my_y << 18) | run_end | (my_y << 6);
                }
                run_beg = nx;
                run_end = nx;
            }
        }
        noc_mcast_setup(kNoc0, c.is_silicon ? 0u : 0x100u);
    }

    // No startup sync_chip() or 8 KiB norm_w mcast! Each core reads ONLY its own my_gn * 256 B (<= 1 KiB) directly
    // from DRAM ch0 overlapped with Wave 0's X_res NOC0 reads (saves 61 chip-wide barriers per image!).
    bool norm_w_loaded = false;

    const uint32_t base_row_epoch = g_row_sync_epoch;
    g_row_sync_epoch += 1024u;
    const uint32_t face_dx_b = n_rows * (dx_f32 ? 64u : 32u);
    const uint32_t face_out_b = n_rows * (fp32_norm_out ? 64u : 32u);

    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);

    uint32_t wave = 0u;
    for (uint32_t job = my_r; job < total_jobs; job += R, ++wave) {
        const uint32_t gm = split_half ? (job >> 1) : job;
        const uint32_t half = split_half ? (job & 1u) : 0u;
        const uint32_t ablk_ch = gm & 7u;
        const uint32_t ablk_row_off = (gm >> 3) * kNBlk;
        const uint32_t pp = wave & 1u;
        const uint32_t row_epoch = base_row_epoch + wave + 1u;

        // Bucket A: 8-channel O_blk NOC0 DRAM reads of X_res (+ dX, + 1st-wave norm_w) + TRISC P1
        const uint32_t ta0 = wall_clock();
        noc_wait_id(kNoc1, 8u + pp);
        FENCE();
        uint32_t rd = PHYS_RD32(kNoc0RdResp);
        uint32_t rd_id = 0u;
        if (!norm_w_loaded) {
            noc0_read_chunked(c.dram_noc0[0], norm_w_dram + gn_beg * 256u, kNormW + gn_beg * 256u, my_gn * 256u, 7u, vc,
                              rd);
            norm_w_loaded = true;
        }
        if (!split_half) {
            for (uint32_t k = 0u; k < my_gn; ++k) {
                const uint32_t oidx = gm * kNBlk + gn_beg + k;
                const uint32_t och = oidx & 7u;
                const uint32_t osl = oidx >> 3;
                noc0_read_chunked(c.dram_noc0[och], xres_dram + osl * 16384u, kXres[pp] + k * 16384u, 16384u,
                                  (rd_id++) & 7u, vc, rd);
                if (mode != 0u) {
                    const uint32_t dxb = dx_f32 ? 16384u : 8192u;
                    noc0_read_chunked(c.dram_noc0[och], dx_dram + osl * dxb, kDx + k * dxb, dxb, (rd_id++) & 7u, vc,
                                      rd);
                }
            }
        } else {
            for (uint32_t k = 0u; k < my_gn; ++k) {
                const uint32_t oidx = gm * kNBlk + gn_beg + k;
                const uint32_t och = oidx & 7u;
                const uint32_t osl = oidx >> 3;
                const uint32_t xblk = xres_dram + osl * 16384u;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    noc0_read_chunked(c.dram_noc0[och], xblk + fc * 4096u + half * 2048u,
                                      kXres[pp] + (k * 4u + fc) * 2048u, 2048u, (rd_id++) & 7u, vc, rd);
                }
                if (mode != 0u) {
                    const uint32_t df = dx_f32 ? 4096u : 2048u;
                    const uint32_t dblk = dx_dram + osl * (df * 4u);
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        noc0_read_chunked(c.dram_noc0[och], dblk + fc * df + half * face_dx_b,
                                          kDx + (k * 4u + fc) * face_dx_b, face_dx_b, (rd_id++) & 7u, vc, rd);
                    }
                }
            }
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd) < 0) {
        }
        for (uint32_t id = 0u; id < 8u; ++id) {
            noc_wait_id(kNoc0, id);
        }
        FENCE();

        volatile NcVisTriscDesc &d = vis_desc();
        d.mode = mode;
        d.p0 = my_gn;
        d.p1 = n_rows;
        d.p2 = p2_p1;
        d.addr0 = kXres[pp];
        d.addr1 = kDx;
        d.addr2 = kSqRaw;
        vis_run_trisc_op(NC_VIS_TRISC_RMSNORM_BLK_P1);

        // Extract 64 partial sum_sq uint32 bits (ZERO FP ops!)
        const auto *raw_sq = (const uint32_t *)kSqRaw;
        auto *part_sq = (uint32_t *)kPartSq;
        for (uint32_t r = 0u; r < n_rows; ++r) {
            part_sq[r] = raw_sq[r * 16u];
        }
        for (uint32_t r = n_rows; r < 64u; ++r) {
            part_sq[r] = 0u;
        }
        FENCE();

        const uint32_t tb0 = wall_clock();
        if (rank == 0u) {
            g_vis_prof[6] += tb0 - ta0;
        }

        // Bucket B: Cols 1..C-1 send sum_sq + overlap async X_res write; Col 0 runs INV + unblocks cols FIRST, then
        // fires its own async X_res write so Col 0 NEVER stalls cols 1..C-1 behind NOC1!
        auto write_xres_async = [&]() {
            if (mode == 0u) {
                return;
            }
            if (!split_half) {
                for (uint32_t k = 0u; k < my_gn; ++k) {
                    const uint32_t oidx = gm * kNBlk + gn_beg + k;
                    const uint32_t xch = oidx & 7u;
                    noc1_write_chunked(c.dram_noc0[xch], xres_dram + (oidx >> 3) * 16384u,
                                       kXres[pp] + k * 16384u, 16384u, xch & 3u, wr1, 8u + pp);
                }
            } else {
                for (uint32_t k = 0u; k < my_gn; ++k) {
                    const uint32_t oidx = gm * kNBlk + gn_beg + k;
                    const uint32_t xch = oidx & 7u;
                    const uint32_t xblk = xres_dram + (oidx >> 3) * 16384u;
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        noc1_write_chunked(c.dram_noc0[xch], xblk + fc * 4096u + half * 2048u,
                                           kXres[pp] + (k * 4u + fc) * 2048u, 2048u, xch & 3u, wr1, 8u + pp);
                    }
                }
            }
        };
        if (my_c != 0u) {
            noc0_write_sync(row_lead_coord, kRowSqArr + my_c * 256u, kPartSq, 256u);
            *(volatile uint32_t *)NC_VIS_ROW_SCR_ADDR = row_epoch;
            FENCE();
            noc0_write_sync(row_lead_coord, NC_VIS_ROW_ARR_ADDR + my_c * 16u, NC_VIS_ROW_SCR_ADDR, 16u);
            write_xres_async();
            while (*(const volatile uint32_t *)NC_VIS_ROW_GO_ADDR != row_epoch) {
                FENCE();
            }
        } else {
            auto *d0 = (uint32_t *)kRowSqArr;
            for (uint32_t r = 0u; r < 64u; ++r) {
                d0[r] = part_sq[r];
            }
            for (uint32_t col = 1u; col < C; ++col) {
                volatile uint32_t *ap = (volatile uint32_t *)(NC_VIS_ROW_ARR_ADDR + col * 16u);
                while (*ap != row_epoch) {
                    FENCE();
                }
            }
            FENCE();
            d.p0 = C;
            d.addr0 = kRowSqArr;
            d.addr1 = kInvRms;
            vis_run_trisc_op(NC_VIS_TRISC_RMSNORM_BLK_INV);

            *(volatile uint32_t *)NC_VIS_ROW_SCR_ADDR = row_epoch;
            FENCE();
            for (uint32_t ri = 0u; ri < n_row_rects; ++ri) {
                noc_mcast_src_dst(kNoc0, row_rects[ri], kInvRms, kInvRms, 256u);
                noc_mcast_src_dst(kNoc0, row_rects[ri], NC_VIS_ROW_SCR_ADDR, NC_VIS_ROW_GO_ADDR, 16u);
            }
            noc_wait_cmd_all(kNoc0);
            write_xres_async();
        }
        FENCE();
        const uint32_t tc0 = wall_clock();
        if (rank == 0u) {
            g_vis_prof[7] += tc0 - tb0;
        }

        // Bucket C: TRISC P2 (X_res * inv_rms * gamma -> RNE BF16/FP32) + async NOC1 DRAM writes of out
        noc_wait_id(kNoc1, 10u + pp);
        FENCE();
        d.p0 = my_gn;
        d.p1 = n_rows;
        d.p2 = p2_p2;
        d.addr0 = kXres[pp];
        d.addr1 = kNormW + gn_beg * 256u;
        d.addr2 = kInvRms;
        d.addr3 = kOut[pp];
        vis_run_trisc_op(NC_VIS_TRISC_RMSNORM_BLK_P2);

        if (!split_half) {
            const uint32_t ob = fp32_norm_out ? 16384u : 8192u;
            for (uint32_t k = 0u; k < my_gn; ++k) {
                const uint32_t oidx = gm * kNBlk + gn_beg + k;
                const uint32_t wch = out_is_oblk ? (oidx & 7u) : ablk_ch;
                const uint32_t wsl = out_is_oblk ? (oidx >> 3) : (ablk_row_off + gn_beg + k);
                noc1_write_chunked(c.dram_noc0[wch], out_dram + wsl * ob, kOut[pp] + k * ob, ob, wch & 3u, wr1,
                                   10u + pp);
            }
        } else {
            const uint32_t of = fp32_norm_out ? 4096u : 2048u;
            for (uint32_t k = 0u; k < my_gn; ++k) {
                const uint32_t oidx = gm * kNBlk + gn_beg + k;
                const uint32_t wch = out_is_oblk ? (oidx & 7u) : ablk_ch;
                const uint32_t wsl = out_is_oblk ? (oidx >> 3) : (ablk_row_off + gn_beg + k);
                const uint32_t oblk = out_dram + wsl * (of * 4u);
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    noc1_write_chunked(c.dram_noc0[wch], oblk + fc * of + half * face_out_b,
                                       kOut[pp] + (k * 4u + fc) * face_out_b, face_out_b, wch & 3u, wr1, 10u + pp);
                }
            }
        }
        if (rank == 0u) {
            g_vis_prof[8] += wall_clock() - tc0;
        }
    }
    const uint32_t t_end0 = wall_clock();
    noc1_drain(wr1);
    sync_chip();
    if (rank == 0u) {
        g_vis_prof[8] += wall_clock() - t_end0;
    }
}

// Fused FP32 Residual Add + Exact FP32 RMSNorm (D=2048, 32 k_blocks).
// - mode: 0 = norm only (X_res unchanged), 1 = X_res += dX_bf16 + norm, 2 = X_res += dX_f32 + norm
// - dx_from_oblk: if true (SP=4!), reads dX directly from O_blk DRAM into L1 with ZERO intermediate DRAM!
// - out_ablk: if true, scatters BF16 norm output directly into A_blk DRAM (ZERO intermediate DRAM!).
//             if false & fp32_norm_out, writes FP32 norm output to out_dram (used for ln_pre -> X_res!).
//             if false & !fp32_norm_out, writes BF16 RM token-striped to out_dram (used for pre_mm_norm!).
[[gnu::noinline]] static void vis_res_add_rmsnorm(uint32_t xres_dram, uint32_t dx_dram, uint32_t norm_w_dram,
                                                  uint32_t out_dram, uint32_t n_tok, uint32_t mode, bool dx_from_oblk,
                                                  bool out_ablk, bool fp32_norm_out, uint32_t vis_flags) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t vc = rank & 3u;
    const uint32_t mb_tot = (n_tok + 63u) >> 6;
    const bool dx_f32 = (mode == 2u);
    const uint32_t dx_row_b = dx_f32 ? 8192u : 4096u;
    const uint32_t norm_row_b = fp32_norm_out ? 8192u : 4096u;
    const uint32_t p2 = ((vis_flags & NC_VIS_FLAG_BF16_RES) ? 1u : 0u) | (fp32_norm_out ? 2u : 0u);
    constexpr uint32_t kNBlk = 32u;
    // Chunk <= 48 m_blocks (3072 tokens -> <= 31 toks/core on 10-col -> <= 248 KiB Xres + 248 KiB dX + 128 KiB norm!)
    constexpr uint32_t kChunkM = 48u;

    // Load norm_w[2048] FP32 (8,192 B) once into L1 (every core reads from DRAM ch0 — broadcast via NOC0!)
    const uint32_t kNormW = NC_VIS_DATA_ADDR;
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], norm_w_dram, kNormW, 8192u);
        noc0_mcast_all(kNormW, kNormW, 8192u, false);
    }
    sync_chip();

    for (uint32_t gm0 = 0u; gm0 < mb_tot; gm0 += kChunkM) {
        const uint32_t cm = (mb_tot - gm0 < kChunkM) ? (mb_tot - gm0) : kChunkM;
        const uint32_t t_base = gm0 * 64u;
        const uint32_t t_end = (t_base + cm * 64u < n_tok) ? (t_base + cm * 64u) : n_tok;
        const uint32_t c_tok = (t_end > t_base) ? (t_end - t_base) : 0u;
        const uint32_t my_toks = (rank < c_tok) ? ((c_tok - 1u - rank) / nc + 1u) : 0u;
        const uint32_t max_toks = (c_tok + nc - 1u) / nc;

        // Uniform L1 addresses across ALL cores (using max_toks, never per-core my_toks!)
        const uint32_t kDxBuf = kNormW + 8192u;
        const uint32_t kXresBuf = kDxBuf + ((mode != 0u) ? ((max_toks * dx_row_b + 63u) & ~63u) : 0u);
        const uint32_t kNormBuf = kXresBuf + ((max_toks * 8192u + 63u) & ~63u);

        // Step A: Populate kDxBuf (either direct O_blk mesh-unblock OR token-striped RM DRAM read)
        const uint32_t te0 = wall_clock();
        if (mode != 0u) {
            if (dx_from_oblk) {
                const uint32_t strip_b = dx_f32 ? 64u : 32u;
                const uint32_t face_b = 64u * strip_b;
                const uint32_t blk_b = 4u * face_b;
                const uint32_t kOblkTmp = kNormBuf + ((max_toks * norm_row_b + 63u) & ~63u);
                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t slot_wr0[4] = {wr0, wr0, wr0, wr0};
                const uint32_t tot_blks = cm * kNBlk;
                uint32_t bi_iter = 0u;
                for (uint32_t bi = rank; bi < tot_blks; bi += nc, ++bi_iter) {
                    const uint32_t gm_loc = bi / kNBlk;
                    const uint32_t gn = bi % kNBlk;
                    const uint32_t out_idx = (gm0 + gm_loc) * kNBlk + gn;
                    const uint32_t sl = bi_iter & 3u;
                    const uint32_t bbuf = kOblkTmp + sl * blk_b;
                    // Drain only prior L1 writes sourcing THIS ring slot before overwriting bbuf!
                    noc0_l1_drain(slot_wr0[sl]);
                    noc0_read_sync(c.dram_noc0[out_idx & 7u], dx_dram + (out_idx >> 3) * blk_b, bbuf, blk_b);
                    const uint32_t r_max =
                        (t_base + gm_loc * 64u + 64u <= t_end) ? 64u : (t_end - (t_base + gm_loc * 64u));
                    for (uint32_t r = 0u; r < r_max; ++r) {
                        const uint32_t lt = gm_loc * 64u + r;
                        const uint32_t owner = lt % nc;
                        const uint32_t oslot = lt / nc;
                        const uint32_t dst_row = kDxBuf + oslot * dx_row_b + gn * 4u * strip_b;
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
                                noc0_l1_write_async(self_coord, c.all_coords[owner], dst_addr, src_addr, strip_b, vc,
                                                    wr0);
                            }
                        }
                    }
                    slot_wr0[sl] = wr0;
                }
                noc0_l1_drain(wr0);
                sync_chip();
            } else {
                uint32_t rd = PHYS_RD32(kNoc0RdResp);
                for (uint32_t s = 0u; s < my_toks; ++s) {
                    const uint32_t t = t_base + rank + s * nc;
                    noc0_read_chunked(c.dram_noc0[t & 7u], dx_dram + (t >> 3) * dx_row_b, kDxBuf + s * dx_row_b,
                                      dx_row_b, s & 7u, vc, rd);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd) < 0) {
                }
                FENCE();
            }
        }

        // Step B: Read X_res FP32 from DRAM, run 3-TRISC NC_VIS_TRISC_RMSNORM, write updated X_res FP32
        const uint32_t te1 = wall_clock();
        if (rank == 0u) {
            g_vis_prof[6] += te1 - te0;
        }
        if (my_toks > 0u) {
            uint32_t rd = PHYS_RD32(kNoc0RdResp);
            for (uint32_t s = 0u; s < my_toks; ++s) {
                const uint32_t t = t_base + rank + s * nc;
                noc0_read_chunked(c.dram_noc0[t & 7u], xres_dram + (t >> 3) * 8192u, kXresBuf + s * 8192u, 8192u,
                                  s & 7u, vc, rd);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd) < 0) {
            }
            FENCE();

            volatile NcVisTriscDesc &d = vis_desc();
            d.mode = mode;
            d.p0 = my_toks;
            d.p2 = p2;
            d.p3 = dx_row_b;
            d.addr0 = kXresBuf;
            d.addr1 = kDxBuf;
            d.addr2 = kNormW;
            d.addr3 = kNormBuf;
            d.addr4 = kXresBuf;
            vis_run_trisc_op(NC_VIS_TRISC_RMSNORM);

            // Write updated X_res FP32 (when mode != 0) or RM norm output (when !out_ablk)
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            if (mode != 0u) {
                for (uint32_t s = 0u; s < my_toks; ++s) {
                    const uint32_t t = t_base + rank + s * nc;
                    noc1_write_chunked(c.dram_noc1[t & 7u], xres_dram + (t >> 3) * 8192u, kXresBuf + s * 8192u, 8192u,
                                       vc, wr1);
                }
            }
            if (!out_ablk) {
                for (uint32_t s = 0u; s < my_toks; ++s) {
                    const uint32_t t = t_base + rank + s * nc;
                    noc1_write_chunked(c.dram_noc1[t & 7u], out_dram + (t >> 3) * norm_row_b, kNormBuf + s * norm_row_b,
                                       norm_row_b, vc, wr1);
                }
            }
            noc1_drain(wr1);
        }

        // Step C: If out_ablk, scatter kNormBuf -> kBlkBuf (uniform across all cores via max_toks!)
        const uint32_t te2 = wall_clock();
        if (rank == 0u) {
            g_vis_prof[7] += te2 - te1;
        }
        if (out_ablk) {
            const uint32_t tot_blks = cm * kNBlk;
            const uint32_t my_blks = (rank < tot_blks) ? ((tot_blks - 1u - rank) / nc + 1u) : 0u;
            const uint32_t kBlkBuf = kNormBuf + ((max_toks * 4096u + 63u) & ~63u);
            auto *zp = (uint32_t *)kBlkBuf;
            for (uint32_t i = 0u; i < my_blks * 2048u; ++i) {
                zp[i] = 0u;
            }
            FENCE();
            sync_chip();

            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            for (uint32_t s = 0u; s < my_toks; ++s) {
                const uint32_t lt = rank + s * nc;
                const uint32_t gm_loc = lt >> 6;
                const uint32_t r = lt & 63u;
                const uint32_t row_l1 = kNormBuf + s * 4096u;
                for (uint32_t kb = 0u; kb < kNBlk; ++kb) {
                    const uint32_t bidx = gm_loc * kNBlk + kb;
                    const uint32_t owner = bidx % nc;
                    const uint32_t oslot = bidx / nc;
                    const uint32_t dst_blk = kBlkBuf + oslot * 8192u;
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        const uint32_t src_addr = row_l1 + kb * 128u + fc * 32u;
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
            }
            noc0_l1_drain(wr0);
            sync_chip();

            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            for (uint32_t s = 0u; s < my_blks; ++s) {
                const uint32_t bidx = rank + s * nc;
                const uint32_t gm = gm0 + bidx / kNBlk;
                const uint32_t kb = bidx % kNBlk;
                const uint32_t dst = out_dram + ((gm >> 3) * kNBlk + kb) * 8192u;
                noc1_write_chunked(c.dram_noc1[gm & 7u], dst, kBlkBuf + s * 8192u, 8192u, vc, wr1);
            }
            noc1_drain(wr1);
        }
        sync_chip();
        if (rank == 0u) {
            g_vis_prof[8] += wall_clock() - te2;
        }
    }
}

// TP=4 AllReduce in-place on token-striped RM [n_tok, dim] (BF16 or FP32) via chunked ERISC1 DRAM8 AG + 3-TRISC AR_SUM.
[[gnu::noinline]] static void vis_tp4_all_reduce_rm(uint32_t part_dram, uint32_t stage_dram, uint32_t n_tok,
                                                    uint32_t dim, bool is_fp32,
                                                    uint32_t max_chip_chunk = 3u * 1024u * 1024u) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t row_b = dim * (is_fp32 ? 4u : 2u);
    const uint32_t slots_tot = (n_tok + 7u) >> 3;
    const uint32_t max_slots = max_chip_chunk / row_b;
    const uint32_t kSrc0 = NC_VIS_DATA_ADDR;
    const uint32_t kOut = kSrc0 + 4u * row_b;

    for (uint32_t sl0 = 0u; sl0 < slots_tot; sl0 += max_slots) {
        const uint32_t cs = (slots_tot - sl0 < max_slots) ? (slots_tot - sl0) : max_slots;
        const uint32_t ch_bytes = (cs * row_b + 63u) & ~63u;
        const uint32_t src_off = part_dram + sl0 * row_b;
        erisc_dram8_all_gather(src_off, stage_dram, ch_bytes);

        const uint32_t t0 = sl0 * 8u;
        const uint32_t t1 = (t0 + cs * 8u < n_tok) ? (t0 + cs * 8u) : n_tok;
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t t = t0 + rank; t < t1; t += nc) {
            const uint32_t ch = t & 7u;
            const uint32_t lslot = (t >> 3) - sl0;
            uint32_t rd = PHYS_RD32(kNoc0RdResp);
            for (uint32_t cr = 0u; cr < 4u; ++cr) {
                const uint32_t base_r = (cr == c.chip_rank) ? src_off : (stage_dram + cr * ch_bytes);
                noc0_read_chunked(c.dram_noc0[ch], base_r + lslot * row_b, kSrc0 + cr * row_b, row_b, cr, vc, rd);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd) < 0) {
            }
            FENCE();
            volatile NcVisTriscDesc &d = vis_desc();
            d.mode = is_fp32 ? 1u : 0u;
            d.p0 = dim >> 4;
            d.addr0 = kSrc0 + 0u * row_b;
            d.addr1 = kSrc0 + 1u * row_b;
            d.addr2 = kSrc0 + 2u * row_b;
            d.addr3 = kSrc0 + 3u * row_b;
            d.addr4 = kOut;
            vis_run_trisc_op(NC_VIS_TRISC_AR_SUM);
            noc1_write_chunked(c.dram_noc1[ch], src_off + lslot * row_b, kOut, row_b, vc, wr1);
            noc1_drain(wr1);
        }
        sync_chip();
    }
}

// Copy [n_tok, dim] (BF16 or FP32) -> FP32 diagnostic dump buffer in AUX (host reads when dump_stage_id != 0).
[[gnu::noinline]] static void vis_dump_stage_fp32(uint32_t src_dram, uint32_t dump_dram, uint32_t n_tok, uint32_t dim,
                                                  bool src_is_fp32) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t src_b = dim * (src_is_fp32 ? 4u : 2u);
    const uint32_t dst_b = dim * 4u;
    const uint32_t kIn = NC_VIS_DATA_ADDR;
    const uint32_t kOut = kIn + ((src_b + 63u) & ~63u);
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);

    for (uint32_t t = rank; t < n_tok; t += nc) {
        const uint32_t ch = t & 7u;
        const uint32_t sl = t >> 3;
        noc0_read_sync(c.dram_noc0[ch], src_dram + sl * src_b, kIn, src_b);
        if (src_is_fp32) {
            noc1_write_chunked(c.dram_noc1[ch], dump_dram + sl * dst_b, kIn, dst_b, vc, wr1);
        } else {
            const auto *s16 = (const uint16_t *)kIn;
            auto *d32 = (uint32_t *)kOut;
            for (uint32_t i = 0u; i < dim; ++i) {
                d32[i] = uint32_t(s16[i]) << 16;
            }
            FENCE();
            noc1_write_chunked(c.dram_noc1[ch], dump_dram + sl * dst_b, kOut, dst_b, vc, wr1);
        }
        noc1_drain(wr1);
    }
    sync_chip();
}

// Prebuild 2D RoPE CS[n_tb, 16, 128] FP32 (8,192 B/sub, 8-ch striped ch=s&7) ONCE per image into DRAM!
[[gnu::noinline]] static void vis_build_cs_dram(uint32_t cs_dram, uint32_t n_local, uint32_t global_tok0, uint32_t w_p,
                                                uint32_t n_total) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t n_tb = (n_local + 15u) >> 4;
    const uint32_t kCs[2] = {NC_VIS_DATA_ADDR, NC_VIS_DATA_ADDR + 8192u};
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);

    uint32_t pp = 0u;
    for (uint32_t s = rank; s < n_tb; s += nc, pp ^= 1u) {
        noc_wait_id(kNoc1, 10u + pp);
        FENCE();
        volatile NcVisNcriscMb &m = vis_nc_mb();
        m.p0 = global_tok0 + s * 16u;
        m.p1 = 1u;
        m.p2 = w_p;
        m.p3 = n_total;
        m.addr0 = kCs[pp];
        const uint32_t nc_seq = vis_nc_issue(NC_VIS_NC_OP_BUILD_CS);
        vis_nc_wait(nc_seq);
        const uint32_t ch = s & 7u;
        noc1_write_chunked(c.dram_noc0[ch], cs_dram + (s >> 3) * 8192u, kCs[pp], 8192u, ch & 3u, wr1, 10u + pp);
    }
    noc1_drain(wr1);
    sync_chip();
}

// DRAM-CS-cached 2D RoPE + HW RNE BFP8 Q/KV pack with contiguous (gm_half, h) job partitioning!
[[gnu::noinline]] static void vis_rope_pack_qkv_v2(uint32_t qkv_ablk, uint32_t q_dram, uint32_t kv_dram,
                                                   uint32_t cs_dram, uint32_t n_local, uint32_t global_tok0,
                                                   uint32_t w_p, uint32_t n_total, uint32_t h_local,
                                                   uint32_t max_tb_pad, uint32_t h_beg = 0u, uint32_t h_cnt = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t mb = (n_local + 63u) >> 6;
    const uint32_t n_tb = (n_local + 15u) >> 4;
    const uint32_t nb_h = h_local * 2u;
    const uint32_t nb_qkv = nb_h * 3u;
    const uint32_t hc = (h_cnt != 0u) ? h_cnt : h_local;
    const bool split_half = (mb * hc < nc) && (n_tb >= 2u);
    const uint32_t sub_per_gm = split_half ? 2u : 1u;
    const uint32_t total_jobs = mb * sub_per_gm * hc;
    const uint32_t base_j = total_jobs / nc;
    const uint32_t rem_j = total_jobs % nc;
    const uint32_t j_beg = rank * base_j + ((rank < rem_j) ? rank : rem_j);
    const uint32_t j_end = j_beg + base_j + ((rank < rem_j) ? 1u : 0u);

    const uint32_t kRaw[2] = {NC_VIS_DATA_ADDR, NC_VIS_DATA_ADDR + 49152u};
    const uint32_t kCs[2] = {kRaw[1] + 49152u, kRaw[1] + 49152u + 32768u};
    const uint32_t kQOutBase = kCs[1] + 32768u;
    const uint32_t kKvOutBase = kQOutBase + 2u * 8704u;

    struct RopeJob {
        uint32_t job, h, gm, half, gm_half, s_off, s_base, n_sub;
        bool valid;
    };
    auto find_next_job = [&](uint32_t j) -> RopeJob {
        for (; j < j_end; ++j) {
            const uint32_t gm_half = j / hc;
            const uint32_t h = h_beg + (j - gm_half * hc);
            const uint32_t gm = split_half ? (gm_half >> 1) : gm_half;
            const uint32_t half = split_half ? (gm_half & 1u) : 0u;
            const uint32_t s_off = half * 2u;
            const uint32_t s_base = gm * 4u + s_off;
            if (s_base < n_tb) {
                const uint32_t max_sub = split_half ? 2u : 4u;
                const uint32_t n_sub = (n_tb - s_base < max_sub) ? (n_tb - s_base) : max_sub;
                return {j, h, gm, half, gm_half, s_off, s_base, n_sub, true};
            }
        }
        return {j_end, 0u, 0u, 0u, 0u, 0u, 0u, 0u, false};
    };

    uint32_t cs_gmh[2] = {~0u, ~0u};
    auto issue_load = [&](const RopeJob &rj, uint32_t raw_slot, uint32_t cs_in_use, uint32_t &cs_slot_out,
                          uint32_t &nc_seq_out, uint32_t &rd_out) {
        bool need_cs = false;
        uint32_t cs_slot = 0u;
        if (cs_gmh[0] == rj.gm_half) {
            cs_slot = 0u;
        } else if (cs_gmh[1] == rj.gm_half) {
            cs_slot = 1u;
        } else {
            cs_slot = (cs_in_use == 0u) ? 1u : 0u;
            need_cs = true;
            cs_gmh[cs_slot] = rj.gm_half;
        }
        cs_slot_out = cs_slot;
        nc_seq_out = 0u;

        uint32_t rd = PHYS_RD32(kNoc0RdResp);
        uint32_t rd_n = 0u;
        auto rd_issue = [&](uint32_t dram_coord, uint32_t dram_addr, uint32_t l1_dst, uint32_t bytes) {
            const uint32_t id = rd_n % 6u;
            if (rd_n >= 6u) {
                noc_wait_id(kNoc0, id);
            }
            noc0_read_chunked(dram_coord, dram_addr, l1_dst, bytes, id, vc, rd);
            ++rd_n;
        };

        if (need_cs) {
            if (cs_dram != 0u) {
                for (uint32_t s = 0u; s < rj.n_sub; ++s) {
                    const uint32_t sb = rj.s_base + s;
                    rd_issue(c.dram_noc0[sb & 7u], cs_dram + (sb >> 3) * 8192u, kCs[cs_slot] + s * 8192u, 8192u);
                }
            } else {
                volatile NcVisNcriscMb &m = vis_nc_mb();
                m.p0 = global_tok0 + rj.gm * 64u + rj.half * 32u;
                m.p1 = rj.n_sub;
                m.p2 = w_p;
                m.p3 = n_total;
                m.addr0 = kCs[cs_slot];
                nc_seq_out = vis_nc_issue(NC_VIS_NC_OP_BUILD_CS);
            }
        }

        const uint32_t row_base = rj.gm * nb_qkv;
        const uint32_t gns[6] = {2u * rj.h,         2u * rj.h + 1u,          nb_h + 2u * rj.h,
                                 nb_h + 2u * rj.h + 1u, 2u * nb_h + 2u * rj.h, 2u * nb_h + 2u * rj.h + 1u};
        for (uint32_t i = 0u; i < 6u; ++i) {
            const uint32_t oidx = row_base + gns[i];
            rd_issue(c.dram_noc0[oidx & 7u], qkv_ablk + (oidx >> 3) * 8192u, kRaw[raw_slot] + i * 8192u, 8192u);
        }
        rd_out = rd;
    };

    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    RopeJob cur = find_next_job(j_beg);
    if (cur.valid) {
        uint32_t pp = 0u, cur_cs = 0u, cur_nc = 0u, cur_rd = 0u;
        const uint32_t tp_init = wall_clock();
        issue_load(cur, pp, ~0u, cur_cs, cur_nc, cur_rd);
        if (rank == 0u) {
            g_vis_prof[9] += wall_clock() - tp_init;
        }
        while (cur.valid) {
            const uint32_t tp0 = wall_clock();
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - cur_rd) < 0) {
            }
            for (uint32_t i = 0u; i < 6u; ++i) {
                noc_wait_id(kNoc0, i);
            }
            if (cur_nc != 0u) {
                vis_nc_wait(cur_nc);
            }
            FENCE();
            const uint32_t tp1 = wall_clock();
            if (rank == 0u) {
                g_vis_prof[9] += tp1 - tp0;
            }

            const uint32_t q_l1 = kQOutBase + pp * 8704u;
            const uint32_t kv_l1 = kKvOutBase + pp * 17472u;
            noc_wait_id(kNoc1, 10u + pp);
            FENCE();

            volatile NcVisTriscDesc &d = vis_desc();
            d.sem_init_done = 0u;
            d.out_ready = 0u;
            d.p0 = cur.n_sub;
            d.p1 = cur.s_off;
            d.addr0 = kRaw[pp];
            d.addr3 = kCs[cur_cs];
            d.addr4 = q_l1;
            d.addr5 = kv_l1;
            d.op = ++g_vis_op_seq;
            FENCE();
            const uint32_t s0 = trisc_issue(0u, NC_VIS_TRISC_ROPE_BFP8);
            const uint32_t s1 = trisc_issue(1u, NC_VIS_TRISC_ROPE_BFP8);
            const uint32_t s2 = trisc_issue(2u, NC_VIS_TRISC_ROPE_BFP8);

            const RopeJob nxt = find_next_job(cur.job + 1u);
            const uint32_t nxt_pp = pp ^ 1u;
            uint32_t nxt_cs = 0u, nxt_nc = 0u, nxt_rd = 0u;
            if (nxt.valid) {
                issue_load(nxt, nxt_pp, cur_cs, nxt_cs, nxt_nc, nxt_rd);
            }

            trisc_wait(0u, s0);
            trisc_wait(1u, s1);
            trisc_wait(2u, s2);
            FENCE();
            const uint32_t tp2 = wall_clock();
            if (rank == 0u) {
                g_vis_prof[10] += tp2 - tp1;
            }

            for (uint32_t s = 0u; s < cur.n_sub; ++s) {
                const uint32_t qidx = cur.h * n_tb + cur.s_base + s;
                const uint32_t qch = (qidx & 7u) ^ 4u;
                noc1_write_chunked(c.dram_noc0[qch], q_dram + (qidx >> 3) * NC_VIS_KV_FACE8_BYTES,
                                   q_l1 + s * NC_VIS_KV_FACE8_BYTES, NC_VIS_KV_FACE8_BYTES, qch & 3u, wr1, 10u + pp);
                const uint32_t kvidx = cur.h * max_tb_pad + cur.s_base + s;
                const uint32_t kvch = kvidx & 7u;
                noc1_write_chunked(c.dram_noc0[kvch], kv_dram + (kvidx >> 3) * NC_VIS_FA_SLOT_BYTES,
                                   kv_l1 + s * NC_VIS_FA_SLOT_BYTES, NC_VIS_FA_SLOT_BYTES, kvch & 3u, wr1, 10u + pp);
            }
            if (rank == 0u) {
                g_vis_prof[11] += wall_clock() - tp2;
            }

            cur = nxt;
            pp = nxt_pp;
            cur_cs = nxt_cs;
            cur_nc = nxt_nc;
            cur_rd = nxt_rd;
        }
    }
    const uint32_t tps = wall_clock();
    noc1_drain(wr1);
    sync_chip();
    if (rank == 0u) {
        g_vis_prof[11] += wall_clock() - tps;
    }
}

} // namespace nc_vis
