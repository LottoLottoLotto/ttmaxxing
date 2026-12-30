// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full 40-block NemoChonk-Nano-95B-A7B-Preview 4-chip decode overlay (overlay_decode).
// Runs 5-RISC lockstep across all active Tensix cores (120/chip on 12-col QB2, 140 native, 8 ttsim),
// autonomous 40-block forward + ERISC1 collectives + final LM head + <53 us nc_tramp switching.
#include <stddef.h>
#include <stdint.h>

#include "nc_dec_ops.h"
#include "nc_tramp.h"

extern "C" [[gnu::optimize("Os")]] void *memset(void *dst, int v, size_t n) {
    const uint8_t b = uint8_t(v);
    if ((((uintptr_t)dst | n) & 3u) == 0u) {
        auto *d = (uint32_t *)dst;
        const uint32_t w = uint32_t(b) | (uint32_t(b) << 8) | (uint32_t(b) << 16) | (uint32_t(b) << 24);
        const size_t nw = n >> 2;
        for (size_t i = 0u; i < nw; ++i) {
            d[i] = w;
        }
    } else {
        auto *p = (uint8_t *)dst;
        for (size_t i = 0u; i < n; ++i) {
            p[i] = b;
        }
    }
    return dst;
}

extern "C" [[gnu::optimize("Os")]] void *memcpy(void *dst, const void *src, size_t n) {
    if ((((uintptr_t)dst | (uintptr_t)src | n) & 3u) == 0u) {
        auto *d = (uint32_t *)dst;
        const auto *s = (const uint32_t *)src;
        const size_t nw = n >> 2;
        for (size_t i = 0u; i < nw; ++i) {
            d[i] = s[i];
        }
    } else {
        auto *d = (uint8_t *)dst;
        const auto *s = (const uint8_t *)src;
        for (size_t i = 0u; i < n; ++i) {
            d[i] = s[i];
        }
    }
    return dst;
}

namespace {

using namespace nc_dec;

[[gnu::noinline, gnu::optimize("Os")]] static void run_decode_step(const NcDecCmd &cmd) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t m_rows = cmd.m_rows;
    NC_DEC_ASSUME_M(m_rows);
    const uint32_t max_blocks = (cmd.max_blocks > 0u && cmd.max_blocks <= NC_NUM_BLOCKS) ? cmd.max_blocks : NC_NUM_BLOCKS;
    const uint32_t t_start = wall_clock();
    g_eth_cycles = 0u;
    mtp_cache_reset();
    nc_prof_clear(rank);
    uint32_t cyc_mixer = 0u, cyc_ffn = 0u, cyc_lmh = 0u, cyc_norm = 0u;

    const uint32_t final_h_dram =
        (c.mtp_hidden_dram_addr != 0u) ? c.mtp_hidden_dram_addr : (c.scratch_dram_addr + kScrBufA);
    // Split overlay wide-residual dispatch (Stage 5A v2 Wave A1):
    //   - overlay_decode_b1 (-DNC_DEC_MODE_B1, M <= 4): 1-core-per-row row32 (1-barrier M=1, -1.10 ms faster than dim96!)
    //   - overlay_decode    (-DNC_DEC_MODE_B8, M = 8..32): unified 96-core strip-major dim96 WITH defer_moe_ag + fuse_attn!
    // Unified 1-core-per-row row32 across BOTH overlay_decode_b1 (M <= 4) and overlay_decode (M = 8..32):
    //   - Guarantees bit-exactness across R = 1, 2, 3, 4 (Gate 4 lossless speculative decode)
    //   - Beats dim96 by -1.10 ms at B1R1, -0.92 ms at B8R2, and -3.45 ms at B8R4 via 1-pass fused WW+RMSNorm
    //     and 2-chunk X_ACT + deferred MoE AG overlap!
    constexpr bool use_dim96 = false;
#ifdef NC_DEC_MODE_B1
    const bool use_row32 = (c.num_cores >= 32u && m_rows <= 32u);
#else
    constexpr bool use_row32 = true;
#endif

    if (use_row32 || use_dim96) {
        ensure_dec_meta_pinned(max_blocks, use_dim96);

        // Helper: compute next wide-read target + next activation-independent weight prefetch after a mixer or FFN!
        auto next_read_after = [&](uint32_t bi, bool after_ffn, const float *&rl_out, uint32_t &nkey_out,
                                   uint32_t &save_dram_out, bool &need_xact_out,
                                   NcWringPrefDesc &pf_out) __attribute__((noinline, optimize("Os"))) {
            pf_out = NcWringPrefDesc{};
            if (!after_ffn && layer_desc(bi).ffn_kind != NC_FFN_NONE) {
                const volatile NcLayerDesc &cur = layer_desc(bi);
                rl_out = pinned_mh(bi).ffn_read_logit;
                nkey_out = bi * 3u + 2u;
                save_dram_out = 0u;
                need_xact_out = true;
                pf_out.w_dram_base = cur.ffn_w1_addr;
                pf_out.n_strips = (cur.ffn_kind == NC_FFN_MOE) ? 64u : 192u;
                pf_out.k_tiles = NC_DIM >> 4;
                pf_out.wfmt = nc_ld_wfmt_dense(cur, NC_WFMT_BIT_FFN_W1);
                pf_out.remap_sh1 = (!use_dim96 && cur.ffn_kind == NC_FFN_MOE);
                return;
            }
            const uint32_t next_bi = bi + 1u;
            if (next_bi < max_blocks) {
                const volatile NcLayerDesc &nxt = layer_desc(next_bi);
                const bool next_moe = (nxt.ffn_kind == NC_FFN_MOE);
                const NcBlockMetaHdr &nmh = pinned_mh(next_bi);
                rl_out = next_moe ? nmh.sc_read_logit : nmh.attn_read_logit;
                nkey_out = next_bi * 3u + (next_moe ? 0u : 1u);
                save_dram_out = 0u;
                need_xact_out = true;
                if (next_moe) {
                    pf_out.w_dram_base = nxt.moe_gate_addr;
                    pf_out.n_strips = 0xFFFFFFFFu;
                    pf_out.k_tiles = 64u;
                    pf_out.wfmt = NC_WFMT_BFP8;
                    pf_out.aux_dram_base = nxt.moe_down_addr;
                    pf_out.aux_wfmt = nc_ld_wfmt_dense(nxt, NC_WFMT_BIT_MOE_DOWN);
                } else if (nxt.mixer_kind == NC_MIXER_GDP || c.num_cores < 104u) {
                    pf_out.w_dram_base = nxt.mixer_qkv_addr;
                    pf_out.n_strips = (nxt.mixer_kind == NC_MIXER_GDP) ? 288u : 96u;
                    pf_out.k_tiles = NC_DIM >> 4;
                    pf_out.wfmt = nc_ld_wfmt_dense(nxt, NC_WFMT_BIT_QKV);
                }
            } else {
                const bool select_rows = (cmd.lmh_flags & NC_LMH_FLAG_SELECT_ROWS) != 0u;
                const uint32_t lm_start = (cmd.lm_head_start < m_rows) ? cmd.lm_head_start : 0u;
                rl_out = pinned_final_rl();
                nkey_out = NC_NUM_BLOCKS * 3u;
                save_dram_out = final_h_dram;
                need_xact_out = (cmd.run_lm_head != 0u) && !select_rows && (lm_start == 0u);
                if (need_xact_out && (m_rows == 1u || m_rows > 8u)) {
                    const bool use_draft =
                        ((cmd.lmh_flags & NC_LMH_FLAG_USE_DRAFT) != 0u) && (c.draft_lm_head_addr != 0u);
                    pf_out.w_dram_base = use_draft ? c.draft_lm_head_addr : c.lm_head_addr;
                    pf_out.n_strips = c.lm_head_strips_chip;
                    pf_out.k_tiles = NC_DIM >> 4;
                    pf_out.wfmt = use_draft ? c.draft_wfmt_lmhead : c.wfmt_lmhead;
                }
            }
        };

        auto do_wide_read = [&](const float rl[3], uint32_t key, uint32_t sdram, bool nxact) {
            if (use_dim96) {
                dec_wide_read_norm_dim96(rl, key, m_rows, sdram, nxact);
            } else {
                dec_wide_read_norm_row32(rl, key, m_rows, sdram, nxact);
            }
        };
        auto do_ar_ww_wr = [&](const float wl[3], const float retl[3], const float nrl[3], uint32_t nkey, bool ag_y,
                               uint32_t sdram, bool nxact, uint32_t moe_ag_b = 0u,
                               const NcWringPrefDesc *pf = nullptr, bool quad_in_scr = false,
                               const NcLayerDesc *rt_ld = nullptr, const NcBlockMetaHdr *rt_mh = nullptr) {
            if (use_dim96) {
                dec_ar_wide_write_read_norm_dim96(wl, retl, nrl, nkey, m_rows, ag_y, sdram, nxact, moe_ag_b, pf);
            } else {
                dec_ar_wide_write_read_norm_row32(wl, retl, nrl, nkey, m_rows, ag_y, sdram, nxact, moe_ag_b, pf,
                                                  quad_in_scr, rt_ld, rt_mh);
            }
        };

        // Reset per-step GDP-overlapped MoE AG/pre-route flags
        g_moe_early_ag_seq = 0u;
        g_moe_early_ag_active = false;
        g_moe_pre_routed = false;

        // 1. Initialize 3-stream wide residuals + first block's wide-read into X_ACT_L1!
        if (use_dim96) {
            init_streams_from_embed_dim96(m_rows);
        } else {
            init_streams_from_embed_row32(m_rows);
        }
        if (cmd.dump_snaps) {
            if (use_dim96) {
                dump_stream_snap_dim96(0u, m_rows - 1u, m_rows);
            } else {
                dump_stream_snap_row32(0u, m_rows - 1u, m_rows);
            }
        }
        {
            const uint32_t t0 = wall_clock();
            const bool b0_moe = (layer_desc(0u).ffn_kind == NC_FFN_MOE);
            const NcBlockMetaHdr &mh0 = pinned_mh(0u);
            do_wide_read(b0_moe ? mh0.sc_read_logit : mh0.attn_read_logit, b0_moe ? 0u : 1u, 0u, true);
            const uint32_t dt0 = wall_clock() - t0;
            cyc_norm += dt0;
            nc_prof_add(rank, 12u, dt0);
        }

        const bool strip_maj = use_dim96;
        const bool quad_out = !use_dim96 && !strip_maj && (c.num_chips == 4u) &&
                              (m_rows == 4u || (m_rows >= 8u && m_rows <= 32u)) && (c.num_cores >= 32u);
        const bool ag_in_y = (!quad_out && m_rows <= 8u && c.num_chips > 1u);
        const bool defer_ar = !ag_in_y;
        const bool defer_moe_ag = ((use_row32 || use_dim96) && c.num_cores >= 97u && m_rows <= 32u);

        // 2. Autonomous 40-block decoder loop
        for (uint32_t bi = 0u; bi < max_blocks; ++bi) {
            NcLayerDesc ld;
            {
                const auto *src = (const volatile uint32_t *)&layer_desc(bi);
                auto *dst = (uint32_t *)&ld;
                for (uint32_t i = 0u; i < sizeof(NcLayerDesc) / 4u; ++i) {
                    dst[i] = src[i];
                }
            }
            const NcBlockMetaHdr &mh = pinned_mh(bi);

            // 2a. If Shortcut MoE block: X_ACT already holds sc_norm -> run pre-mixer (+ fused attn_read)!
            if (ld.ffn_kind == NC_FFN_MOE) {
                const bool fuse_attn =
                    (use_row32 && c.num_cores >= 52u) || (use_dim96 && defer_moe_ag && c.num_cores >= 97u);
                const uint32_t t1 = wall_clock();
                run_moe_pre_mixer(ld, mh, m_rows, false, use_dim96, fuse_attn ? mh.attn_read_logit : nullptr,
                                  bi * 3u + 1u, defer_moe_ag, use_dim96);
                const uint32_t dt1 = wall_clock() - t1;
                cyc_ffn += dt1;
                nc_prof_add(rank, 6u, dt1);

                if (!fuse_attn) {
                    const uint32_t t0 = wall_clock();
                    do_wide_read(mh.attn_read_logit, bi * 3u + 1u, 0u, true);
                    const uint32_t dt0 = wall_clock() - t0;
                    cyc_norm += dt0;
                    nc_prof_add(rank, 12u, dt0);
                }
            }

            // 2b. Mixer (GDP or DSA)
            {
                const uint32_t t0 = wall_clock();
                if (ld.mixer_kind == NC_MIXER_GDP) {
                    run_gdp_mixer(ld, mh, cmd, ag_in_y, defer_ar, strip_maj, quad_out);
                } else {
                    const uint32_t x_mix_l1 =
                        (!use_dim96 && m_rows >= 4u && c.num_cores >= 96u) ? kRowNormOutL1 : NC_DEC_X_ACT_ADDR;
                    run_dsa_mixer_ex(ld, mh, cmd, m_rows, nullptr, false, false, true, ag_in_y, x_mix_l1, defer_ar,
                                     strip_maj, quad_out);
                }
                cyc_mixer += (wall_clock() - t0);
            }

            // 2c. Fused [AR +] Mixer WIDE_WRITE + NEXT WIDE_READ + pinned RMSNorm (+ deferred MoE ERISC1 AG + W_RING prefetch)!
            {
                const uint32_t t0 = wall_clock();
                const float *nrl = nullptr;
                uint32_t nkey = 0u, sdram = 0u;
                bool nxact = true;
                NcWringPrefDesc pf{};
                next_read_after(bi, false, nrl, nkey, sdram, nxact, pf);
                const uint32_t moe_ag_b =
                    (ld.ffn_kind == NC_FFN_MOE && defer_moe_ag) ? ((m_rows * 896u + 255u) & ~255u) : 0u;
                do_ar_ww_wr(mh.attn_write_logit, mh.attn_ret_logit, nrl, nkey, ag_in_y, sdram, nxact, moe_ag_b, &pf,
                            quad_out, &ld, &mh);
                const uint32_t dt0 = wall_clock() - t0;
                cyc_norm += dt0;
                nc_prof_add(rank, 13u, dt0);
            }

            // 2d. FFN (Dense or Shortcut MoE): X_ACT already holds ffn_norm!
            if (ld.ffn_kind != NC_FFN_NONE) {
                const uint32_t t1 = wall_clock();
                const bool ffn_quad =
                    (ld.ffn_kind == NC_FFN_DENSE) ? quad_out : (quad_out && (c.num_cores >= 96u));
                if (ld.ffn_kind == NC_FFN_DENSE) {
                    run_dense_ffn(ld, m_rows, ag_in_y, defer_ar, strip_maj, ffn_quad);
                    nc_prof_add(rank, 11u, wall_clock() - t1);
                } else {
                    run_moe_post_mixer(ld, mh, m_rows, false, ag_in_y, defer_ar, strip_maj, defer_moe_ag, ffn_quad);
                }
                cyc_ffn += (wall_clock() - t1);

                const uint32_t t2 = wall_clock();
                const float *nrl = nullptr;
                uint32_t nkey = 0u, sdram = 0u;
                bool nxact = true;
                NcWringPrefDesc pf{};
                next_read_after(bi, true, nrl, nkey, sdram, nxact, pf);
                do_ar_ww_wr(mh.ffn_write_logit, mh.ffn_ret_logit, nrl, nkey, ag_in_y, sdram, nxact, 0u, &pf, ffn_quad);
                const uint32_t dt2 = wall_clock() - t2;
                cyc_norm += dt2;
                nc_prof_add(rank, 13u, dt2);
            }
            if (cmd.dump_snaps) {
                if (use_dim96) {
                    dump_stream_snap_dim96(bi + 1u, m_rows - 1u, m_rows);
                } else {
                    dump_stream_snap_row32(bi + 1u, m_rows - 1u, m_rows);
                }
            }
        }

        // 3. Optional LM head (final_h_dram already written, and X_ACT already tiled when !select_rows && lm_start==0!)
        if (cmd.run_lm_head) {
            const uint32_t t0 = wall_clock();
            const bool select_rows = (cmd.lmh_flags & NC_LMH_FLAG_SELECT_ROWS) != 0u;
            const uint32_t lm_start = (cmd.lm_head_start < m_rows) ? cmd.lm_head_start : 0u;
            run_lm_head_common(cmd, final_h_dram, c.logits_out_dram_addr, !select_rows && (lm_start == 0u));
            cyc_lmh += (wall_clock() - t0);
        }
    } else {
        // Legacy dim-sharded wide-residual path (used on 8c ttsim / 1c / --dump-snaps)
        init_streams_from_embed(m_rows);
        sync_chip();

        if (cmd.dump_snaps) {
            dump_stream_snap(0u, m_rows - 1u, m_rows);
        }

        for (uint32_t bi = 0u; bi < max_blocks; ++bi) {
            NcLayerDesc ld;
            {
                const auto *src = (const volatile uint32_t *)&layer_desc(bi);
                auto *dst = (uint32_t *)&ld;
                for (uint32_t i = 0u; i < sizeof(NcLayerDesc) / 4u; ++i) {
                    dst[i] = src[i];
                }
            }
            auto *mh_l1 = (NcBlockMetaHdr *)(NC_DEC_SCALAR_ADDR + 0x400u);
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr, (uint32_t)(uintptr_t)mh_l1, sizeof(NcBlockMetaHdr));
            NcBlockMetaHdr mh = *mh_l1;

            if (ld.ffn_kind == NC_FFN_MOE) {
                const uint32_t t0 = wall_clock();
                wide_read_norm_to_xact(mh.sc_read_logit, ld.meta_dram_addr + mh.off_sc_norm, m_rows, 0u);
                const uint32_t dt0 = wall_clock() - t0;
                cyc_norm += dt0;
                nc_prof_add(rank, 12u, dt0);
                const uint32_t t1 = wall_clock();
                run_moe_pre_mixer(ld, mh, m_rows);
                const uint32_t dt1 = wall_clock() - t1;
                cyc_ffn += dt1;
                nc_prof_add(rank, 6u, dt1);
            }

            {
                const uint32_t t0 = wall_clock();
                wide_read_norm_to_xact(mh.attn_read_logit, ld.meta_dram_addr + mh.off_attn_norm, m_rows,
                                       (ld.mixer_kind == NC_MIXER_DSA) ? (c.scratch_dram_addr + kScrBufA) : 0u);
                const uint32_t dt0 = wall_clock() - t0;
                cyc_norm += dt0;
                nc_prof_add(rank, 12u, dt0);
            }

            {
                const uint32_t t0 = wall_clock();
                if (ld.mixer_kind == NC_MIXER_GDP) {
                    run_gdp_mixer(ld, mh, cmd);
                } else {
                    run_dsa_mixer(ld, mh, cmd);
                }
                cyc_mixer += (wall_clock() - t0);
            }

            {
                const uint32_t t0 = wall_clock();
                wide_write_from_lead(mh.attn_write_logit, mh.attn_ret_logit, NC_DEC_SCRATCH_ADDR, m_rows);
                const uint32_t dt0 = wall_clock() - t0;
                cyc_norm += dt0;
                nc_prof_add(rank, 13u, dt0);
            }

            if (ld.ffn_kind != NC_FFN_NONE) {
                const uint32_t t0 = wall_clock();
                wide_read_norm_to_xact(mh.ffn_read_logit, ld.meta_dram_addr + mh.off_ffn_norm, m_rows, 0u);
                const uint32_t dt0 = wall_clock() - t0;
                cyc_norm += dt0;
                nc_prof_add(rank, 12u, dt0);

                const uint32_t t1 = wall_clock();
                if (ld.ffn_kind == NC_FFN_DENSE) {
                    run_dense_ffn(ld, m_rows);
                    nc_prof_add(rank, 11u, wall_clock() - t1);
                } else {
                    run_moe_post_mixer(ld, mh, m_rows);
                }
                cyc_ffn += (wall_clock() - t1);

                const uint32_t t2 = wall_clock();
                wide_write_from_lead(mh.ffn_write_logit, mh.ffn_ret_logit, NC_DEC_SCRATCH_ADDR, m_rows);
                const uint32_t dt2 = wall_clock() - t2;
                cyc_norm += dt2;
                nc_prof_add(rank, 13u, dt2);
            }

            if (cmd.dump_snaps) {
                dump_stream_snap(bi + 1u, m_rows - 1u, m_rows);
            }
        }

        {
            const uint32_t t0 = wall_clock();
            auto *rl_l1 = (float *)(NC_DEC_SCALAR_ADDR + 0x400u);
            noc0_read_sync(c.dram_noc0[0], c.final_meta_addr, (uint32_t)(uintptr_t)rl_l1, 64u);
            float final_rl[4] = {rl_l1[0], rl_l1[1], rl_l1[2], rl_l1[3]};
            wide_read_norm_to_xact(final_rl, c.final_meta_addr + 64u, m_rows, final_h_dram);
            cyc_norm += (wall_clock() - t0);
        }

        if (cmd.run_lm_head) {
            const uint32_t t0 = wall_clock();
            run_lm_head_common(cmd, final_h_dram, c.logits_out_dram_addr);
            cyc_lmh += (wall_clock() - t0);
        }
    }

    if (rank == 0u) {
        volatile NcDecCmd &crw = cmd_rw();
        crw.cycles = wall_clock() - t_start;
        crw.eth_cycles = g_eth_cycles;
        crw.stage_cycles[0] = cyc_mixer;
        crw.stage_cycles[1] = cyc_ffn;
        crw.stage_cycles[2] = cyc_lmh;
        crw.stage_cycles[3] = cyc_norm;
        FENCE();
    }
}

// ============================================================================
// Bundled MistralLarge5MTP (mtp_layers.0, single residual stream, Megatron dual-norm)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_mtp_step(const NcDecCmd &cmd) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t m_rows = cmd.m_rows;
    NC_DEC_ASSUME_M(m_rows);
    const uint32_t t_start = wall_clock();
    g_eth_cycles = 0u;
    nc_prof_clear(rank);
    uint32_t cyc_mixer = 0u, cyc_ffn = 0u, cyc_lmh = 0u, cyc_norm = 0u;

    NcLayerDesc ld;
    {
        const auto *src = (const volatile uint32_t *)&layer_desc(NC_MTP_LAYER_IDX);
        auto *dst = (uint32_t *)&ld;
        for (uint32_t i = 0u; i < sizeof(NcLayerDesc) / 4u; ++i) {
            dst[i] = src[i];
        }
    }
    // Persistent L1 metadata cache across speculative rounds (100% untouched by target decode / MoE / DSA / LMH!):
    //   0x02C000..0x038000 (48 KiB): DSA qw/qb/wp (managed by g_mtp_qwp_scope inside run_dsa_mixer_ex)
    //   0x177000..0x17EC00 (31,744 B): fin_norm, eh_norm, mh, latent_norm, router_bias, kn_w/b
    //   META+0x3000..0xC000 (36,864 B): sc_norm, attn_norm, ffn_norm
    const bool is_h_chip = (c.chip_rank >= 2u);
    const uint32_t eh_src_dram =
        is_h_chip ? ((cmd.mtp_use_prev_hidden != 0u) ? c.mtp_step_h_dram_addr : c.mtp_hidden_dram_addr)
                  : c.embed_in_dram_addr;
    const uint8_t *eh_row_map = is_h_chip ? cmd.mtp_h_src_row : nullptr;
    auto *mh_l1 = (NcBlockMetaHdr *)kMtpMhL1;
    const uint32_t need_scope = (m_rows > 1u) ? 2u : 1u;
    const bool need_load = (g_mtp_meta_scope == 0u);
    const bool need_mcast = (g_mtp_meta_scope < need_scope) && (need_scope == 2u);

    const uint32_t t_eh0 = wall_clock();
    if (rank == 0u) {
        const uint32_t src_m0 = (eh_row_map != nullptr) ? uint32_t(eh_row_map[0]) : 0u;
        if (need_load) {
            // Cold step0: read mh, then pipeline ALL 9 metadata buffers + row 0 input concurrently!
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr, kMtpMhL1, sizeof(NcBlockMetaHdr));
            const uint32_t eh_norm_off = is_h_chip ? mh_l1->off_mtp_norm_h : mh_l1->off_mtp_norm_e;
            uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + eh_norm_off, kMtpEhNormL1, NC_DIM * 4u, 0u, 0u, rd_t);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh_l1->off_sc_norm, kMtpScNormL1, NC_DIM * 4u, 1u, 0u,
                              rd_t);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh_l1->off_attn_norm, kMtpAttnNormL1, NC_DIM * 4u, 2u,
                              0u, rd_t);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh_l1->off_ffn_norm, kMtpFfnNormL1, NC_DIM * 4u, 3u,
                              0u, rd_t);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh_l1->off_mtp_norm, kMtpFinNormL1, NC_DIM * 4u, 4u,
                              0u, rd_t);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh_l1->off_latent_norm, kMtpLatNormL1, 768u * 4u, 5u,
                              0u, rd_t);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh_l1->off_router_bias, kMtpRBiasL1, 2048u, 0u, 0u,
                              rd_t);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh_l1->off_dsa_k_norm_w, kMtpKnL1, 512u, 1u, 0u,
                              rd_t);
            noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh_l1->off_dsa_k_norm_b, kMtpKnL1 + 512u, 512u, 2u,
                              0u, rd_t);
            noc0_read_chunked(c.dram_noc0[0], eh_src_dram + src_m0 * NC_DIM * 2u, NC_DEC_STREAMS_ADDR, NC_DIM * 2u, 3u,
                              0u, rd_t);
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
                   !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u) || !noc_id_idle(kNoc0, 4u) ||
                   !noc_id_idle(kNoc0, 5u)) {
            }
        } else {
            // Warm step1/step2: ZERO metadata DRAM reads — read only row 0 input!
            noc0_read_sync(c.dram_noc0[0], eh_src_dram + src_m0 * NC_DIM * 2u, NC_DEC_STREAMS_ADDR, NC_DIM * 2u);
        }
        if (need_mcast) {
            noc0_mcast_all(kMtpFinNormL1, kMtpFinNormL1, kMtpHiSpan, false);
            noc0_mcast_all(kMtpScNormL1, kMtpScNormL1, NC_DIM * 4u * 3u, false);
        }
    } else if (rank < m_rows) {
        const uint32_t src_m = (eh_row_map != nullptr) ? uint32_t(eh_row_map[rank]) : rank;
        noc0_read_sync(c.dram_noc0[0], eh_src_dram + src_m * NC_DIM * 2u, NC_DEC_STREAMS_ADDR, NC_DIM * 2u);
    }
    if (g_mtp_meta_scope < need_scope) {
        g_mtp_meta_scope = need_scope;
    }
    if (need_mcast) {
        sync_chip();
    }
    NcBlockMetaHdr mh{};
    if (rank == 0u || g_mtp_meta_scope >= 2u) {
        mh = *mh_l1;
    }

    // Determine whether we can compact dead catchup rows (M > B -> B live rows) right after KV append!
    const bool select_rows = (cmd.lmh_flags & NC_LMH_FLAG_SELECT_ROWS) != 0u;
    bool compact = false;
    uint32_t m_out = m_rows;
    const uint8_t *sel_map = nullptr;
    bool lmh_in_l1 = (cmd.lm_head_start == 0u);
    if (cmd.run_lm_head != 0u && select_rows && cmd.lmh_row_cnt > 0u && cmd.lmh_row_cnt <= m_rows) {
        bool valid = true;
        bool is_ident = (cmd.lmh_row_cnt == m_rows);
        for (uint32_t i = 0u; i < cmd.lmh_row_cnt; ++i) {
            if (cmd.lmh_row_idx[i] >= m_rows) {
                valid = false;
                break;
            }
            if (uint32_t(cmd.lmh_row_idx[i]) != i) {
                is_ident = false;
            }
        }
        if (valid) {
            if (cmd.lmh_row_cnt < m_rows) {
                compact = true;
                m_out = cmd.lmh_row_cnt;
                sel_map = cmd.lmh_row_idx;
                lmh_in_l1 = true;
            } else {
                lmh_in_l1 = is_ident;
            }
        } else {
            lmh_in_l1 = false;
        }
    }

    // 1. Megatron Dual-Norm + RowParallel mtp_linear([e_norm, h_norm]) -> Core m owns R[m, 0..3071]!
    //    Fused directly with Shortcut MoE pre-norm (Way B) when m_out >= 2 && nc >= 96 (saves 1 full barrier!).
    bool sc_norm_done = false;
    {
        sc_norm_done = mtp_eh_proj_fast(kMtpEhNormL1, m_rows, ld.wfmt_dense, kMtpScNormL1, m_out, sel_map);
        const uint32_t dt_eh = wall_clock() - t_eh0;
        cyc_norm += dt_eh;
        nc_prof_add(rank, 16u, dt_eh);
    }

    // 2. Shortcut MoE pre-mixer ONLY on m_out live rows (reads residual0 via shortcut_moe_pre_norm!)
    {
        if (!sc_norm_done) {
            const uint32_t t0 = wall_clock();
            mtp_rmsnorm_to_xact_fast(kMtpScNormL1, m_out, sel_map, 0u, nullptr);
            const uint32_t dt0 = wall_clock() - t0;
            cyc_norm += dt0;
            nc_prof_add(rank, 12u, dt0);
        }
        const uint32_t t1 = wall_clock();
        const bool skip_moe_pre_sync = (m_rows >= 2u && m_rows <= 32u && c.num_cores >= 96u && m_out <= 8u);
        run_moe_pre_mixer(ld, mh, m_out, /*is_mtp=*/true, skip_moe_pre_sync);
        const uint32_t dt1 = wall_clock() - t1;
        cyc_ffn += dt1;
        nc_prof_add(rank, 6u, dt1);
    }

    // 3. DSA Sparse MQA (KV layer 8: QKV/KV-append all m_rows, attention/wo on m_out) + fused residual1 + ffn_norm!
    //    Keep x_mixer[m] in Core m's NC_DEC_STREAMS_ADDR + 0x1800 (6 KiB, 100% free!) for ALL m_rows <= num_cores!
    const bool fuse_ar = (m_out <= 8u);
    {
        const bool x_mixer_in_streams = (m_rows > 1u && m_rows <= c.num_cores);
        const bool x_mixer_in_y_l1 = (m_rows == 1u);
        const uint32_t t0 = wall_clock();
        mtp_rmsnorm_to_xact_fast(kMtpAttnNormL1, m_rows, nullptr,
                                 (x_mixer_in_streams || x_mixer_in_y_l1) ? 0u : (c.scratch_dram_addr + kScrBufA),
                                 nullptr, x_mixer_in_streams);
        const uint32_t dt0 = wall_clock() - t0;
        cyc_norm += dt0;
        nc_prof_add(rank, 12u, dt0);

        const uint32_t t1 = wall_clock();
        run_dsa_mixer_ex(ld, mh, cmd, m_out, sel_map, /*is_mtp=*/true, x_mixer_in_y_l1, x_mixer_in_streams,
                         /*leave_ag_in_y_l1=*/fuse_ar);
        cyc_mixer += (wall_clock() - t1);

        const uint32_t t2 = wall_clock();
        if (fuse_ar) {
            mtp_ar_res_add_and_norm_fast(kMtpFfnNormL1, m_out, 0u, nullptr, compact ? sel_map : nullptr);
        } else {
            mtp_res_add_and_norm_fast(NC_DEC_SCRATCH_ADDR, kMtpFfnNormL1, m_out, 0u, nullptr,
                                      compact ? sel_map : nullptr);
        }
        const uint32_t dt2 = wall_clock() - t2;
        cyc_norm += dt2;
        nc_prof_add(rank, 13u, dt2);
    }

    // 4. Shortcut MoE post-mixer (m_out live rows!)
    {
        const uint32_t t1 = wall_clock();
        run_moe_post_mixer(ld, mh, m_out, /*is_mtp=*/true, /*leave_ag_in_y_l1=*/fuse_ar);
        cyc_ffn += (wall_clock() - t1);
    }

    // 5. Fused residual2 = bf16(residual1 + ffn_out) + Final MTP RMSNorm -> save to mtp_step_h_dram_addr + X_ACT_L1!
    //    On the final MTP draft step (NC_LMH_FLAG_SKIP_SAVE_H && lmh_in_l1), skip DRAM ch0 write; R_new stays live
    //    in NC_DEC_STREAMS_ADDR so run_lmh_only can still recompute any tail-fallback row bit-identically!
    {
        const uint32_t t0 = wall_clock();
        const uint32_t save_h = ((cmd.lmh_flags & NC_LMH_FLAG_SKIP_SAVE_H) != 0u && lmh_in_l1 && m_out <= c.num_cores)
                                    ? 0u
                                    : c.mtp_step_h_dram_addr;
        if (fuse_ar) {
            mtp_ar_res_add_and_norm_fast(kMtpFinNormL1, m_out, save_h, sel_map);
        } else {
            mtp_res_add_and_norm_fast(NC_DEC_SCRATCH_ADDR, kMtpFinNormL1, m_out, save_h, sel_map);
        }
        if (save_h == 0u) {
            g_mtp_h_in_streams = 1u;
            for (uint32_t i = 0u; i < NC_MAX_M; ++i) {
                g_mtp_h_core_for_row[i] = 0xFFu;
            }
            for (uint32_t i = 0u; i < m_out; ++i) {
                const uint32_t dst_m = (sel_map != nullptr) ? uint32_t(sel_map[i]) : i;
                if (dst_m < NC_MAX_M) {
                    g_mtp_h_core_for_row[dst_m] = uint8_t(i);
                }
            }
        } else {
            g_mtp_h_in_streams = 0u;
        }
        const uint32_t dt_fn = wall_clock() - t0;
        cyc_norm += dt_fn;
        nc_prof_add(rank, 19u, dt_fn);
    }

    if (cmd.run_lm_head) {
        const uint32_t t0 = wall_clock();
        const uint32_t logits_dst =
            (c.draft_logits_dram_addr != 0u) ? c.draft_logits_dram_addr : c.logits_out_dram_addr;
        run_lm_head_common(cmd, c.mtp_step_h_dram_addr, logits_dst, lmh_in_l1);
        cyc_lmh += (wall_clock() - t0);
    }

    if (rank == 0u) {
        volatile NcDecCmd &crw = cmd_rw();
        crw.cycles = wall_clock() - t_start;
        crw.eth_cycles = g_eth_cycles;
        crw.stage_cycles[0] = cyc_mixer;
        crw.stage_cycles[1] = cyc_ffn;
        crw.stage_cycles[2] = cyc_lmh;
        crw.stage_cycles[3] = cyc_norm;
        FENCE();
    }
}

static void run_lmh_only(const NcDecCmd &cmd) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t h_dram = (cmd.mtp_use_prev_hidden != 0u) ? c.mtp_step_h_dram_addr : c.mtp_hidden_dram_addr;
    const uint32_t logits_dst =
        (cmd.mtp_use_prev_hidden != 0u && c.draft_logits_dram_addr != 0u) ? c.draft_logits_dram_addr
                                                                          : c.logits_out_dram_addr;
    // If final MTP step skipped DRAM save_h (NC_LMH_FLAG_SKIP_SAVE_H) and a rare tail-fallback requests
    // full logits for a single row, recompute RMSNorm(R_new, kMtpFinNormL1) bit-identically from NC_DEC_STREAMS_ADDR!
    if (cmd.mtp_use_prev_hidden != 0u && g_mtp_h_in_streams != 0u &&
        (cmd.lmh_flags & NC_LMH_FLAG_SELECT_ROWS) != 0u && cmd.lmh_row_cnt == 1u &&
        cmd.lmh_row_idx[0] < NC_MAX_M && g_mtp_h_core_for_row[cmd.lmh_row_idx[0]] < c.num_cores) {
        const uint32_t owner = uint32_t(g_mtp_h_core_for_row[cmd.lmh_row_idx[0]]);
        if (rank == owner) {
            const uint32_t out_l1 = (owner == 0u) ? NC_DEC_X_ACT_ADDR : NC_DEC_SCRATCH_ADDR;
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 2u;
            vd.n_rows = 192u;
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = kMtpFinNormL1;
            vd.out0_l1 = out_l1;
            vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x4000u;
            vd.stride0 = 0u;
            vd.stride1 = 192u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            if (owner != 0u) {
                noc1_write_sync(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR, out_l1, NC_DIM * 2u, rank & 3u);
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, false);
        }
        sync_chip();
        run_lm_head_common(cmd, h_dram, logits_dst, true);
        return;
    }
    mtp_cache_reset();
    run_lm_head_common(cmd, h_dram, logits_dst, false);
}

// ============================================================================
// Stage 8A On-Device CoW Prefix Cache Operations (120-Core Parallel, Hard Law #1: NOC0 read + NOC1 write)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_cache_copy(const NcDecCmd &cmd) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t dir = cmd.cache_arg0; // 0 = live -> snap, 1 = snap -> live
    const uint32_t snap = cmd.cache_arg1;
    const uint32_t slot = cmd.cache_arg2 & 0xFFu;
    const uint32_t gdp_phys = (cmd.cache_arg2 >> 8) & 0xFFu;
    const uint32_t h_enc = (cmd.cache_arg2 >> 16) & 0xFFu;
    const uint32_t h_row = (h_enc > 0u && h_enc <= NC_MAX_M) ? (h_enc - 1u) : slot;
    if (c.gdp_snap_dram_addr == 0u || c.dsa_snap_dram_addr == 0u || snap >= c.num_snap_slots) {
        return;
    }

    uint8_t gdp_bi[32];
    uint8_t dsa_bi[9];
    uint32_t n_gdp = 0u;
    uint32_t n_dsa = 0u;
    for (uint32_t bi = 0u; bi < NC_NUM_BLOCKS; ++bi) {
        const uint32_t mk = layer_desc(bi).mixer_kind;
        if (mk == NC_MIXER_GDP && n_gdp < 32u) {
            gdp_bi[n_gdp++] = uint8_t(bi);
        } else if (mk == NC_MIXER_DSA && n_dsa < 8u) {
            dsa_bi[n_dsa++] = uint8_t(bi);
        }
    }
    if (layer_desc(NC_MTP_LAYER_IDX).state_aux_addr != 0u && n_dsa < 9u) {
        dsa_bi[n_dsa++] = uint8_t(NC_MTP_LAYER_IDX);
    }

    // Part A: 32 GDP layers x 8 DRAM channels = 256 parallel jobs (24,576 B SSM + 4,608 B conv = 29,184 B/job)
    constexpr uint32_t kGdpSsmB = 24576u;
    constexpr uint32_t kGdpConvB = 4608u;
    constexpr uint32_t kGdpLayerChB = kGdpSsmB + kGdpConvB; // 29,184 B
    const uint32_t total_gdp_jobs = n_gdp * 8u;
    for (uint32_t job = rank; job < total_gdp_jobs; job += nc) {
        const uint32_t gi = job >> 3;
        const uint32_t ch = job & 7u;
        const volatile NcLayerDesc &ld = layer_desc(gdp_bi[gi]);
        const uint32_t snap_base = c.gdp_snap_dram_addr + (snap * 32u + gi) * kGdpLayerChB;
        const uint32_t live_ssm = ld.state_primary_addr + gdp_phys * ld.state_primary_stride;
        const uint32_t live_conv = ld.state_aux_addr + gdp_phys * ld.state_aux_stride;
        if (dir == 0u) {
            noc0_read_sync(c.dram_noc0[ch], live_ssm, NC_DEC_Y_L1_ADDR, kGdpSsmB);
            noc0_read_sync(c.dram_noc0[ch], live_conv, NC_DEC_Y_L1_ADDR + kGdpSsmB, kGdpConvB);
            noc1_write_sync(c.dram_noc1[ch], snap_base, NC_DEC_Y_L1_ADDR, kGdpLayerChB, vc);
        } else {
            noc0_read_sync(c.dram_noc0[ch], snap_base, NC_DEC_Y_L1_ADDR, kGdpLayerChB);
            noc1_write_sync(c.dram_noc1[ch], live_ssm, NC_DEC_Y_L1_ADDR, kGdpSsmB, vc);
            noc1_write_sync(c.dram_noc1[ch], live_conv, NC_DEC_Y_L1_ADDR + kGdpSsmB, kGdpConvB, vc);
        }
    }

    // Part B: 9 DSA live tails (20,480 B each) + 1 mtp_hidden row (6,144 B) on ch0 = 10 parallel jobs
    constexpr uint32_t kDsaTailB = 20480u;
    constexpr uint32_t kMtpHB = NC_DIM * 2u; // 6,144 B
    constexpr uint32_t kDsaSnapSlotB = 9u * kDsaTailB + kMtpHB; // 190,464 B
    const uint32_t dsa_snap_base = c.dsa_snap_dram_addr + snap * kDsaSnapSlotB;
    for (uint32_t job = rank; job < 10u; job += nc) {
        if (job < n_dsa) {
            const volatile NcLayerDesc &ld = layer_desc(dsa_bi[job]);
            const uint32_t live_tail = ld.state_aux_addr + slot * ld.state_aux_stride;
            const uint32_t snap_tail = dsa_snap_base + job * kDsaTailB;
            if (dir == 0u) {
                noc0_read_sync(c.dram_noc0[0], live_tail, NC_DEC_Y_L1_ADDR, kDsaTailB);
                noc1_write_sync(c.dram_noc1[0], snap_tail, NC_DEC_Y_L1_ADDR, kDsaTailB, vc);
            } else {
                noc0_read_sync(c.dram_noc0[0], snap_tail, NC_DEC_Y_L1_ADDR, kDsaTailB);
                noc1_write_sync(c.dram_noc1[0], live_tail, NC_DEC_Y_L1_ADDR, kDsaTailB, vc);
            }
        } else if (job == 9u && c.mtp_hidden_dram_addr != 0u) {
            const uint32_t live_h = c.mtp_hidden_dram_addr + h_row * kMtpHB;
            const uint32_t snap_h = dsa_snap_base + 9u * kDsaTailB;
            if (dir == 0u) {
                noc0_read_sync(c.dram_noc0[0], live_h, NC_DEC_Y_L1_ADDR, kMtpHB);
                noc1_write_sync(c.dram_noc1[0], snap_h, NC_DEC_Y_L1_ADDR, kMtpHB, vc);
            } else {
                noc0_read_sync(c.dram_noc0[0], snap_h, NC_DEC_Y_L1_ADDR, kMtpHB);
                noc1_write_sync(c.dram_noc1[0], live_h, NC_DEC_Y_L1_ADDR, kMtpHB, vc);
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_page_clone(const NcDecCmd &cmd) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t src_pid = cmd.cache_arg0;
    const uint32_t dst_pid = cmd.cache_arg1;
    if (src_pid == dst_pid) {
        return;
    }

    uint8_t dsa_bi[9];
    uint32_t n_dsa = 0u;
    for (uint32_t bi = 0u; bi < NC_NUM_BLOCKS; ++bi) {
        if (layer_desc(bi).mixer_kind == NC_MIXER_DSA && n_dsa < 8u) {
            dsa_bi[n_dsa++] = uint8_t(bi);
        }
    }
    if (layer_desc(NC_MTP_LAYER_IDX).state_primary_addr != 0u && n_dsa < 9u) {
        dsa_bi[n_dsa++] = uint8_t(NC_MTP_LAYER_IDX);
    }

    constexpr uint32_t kPageChB = 2u * NC_DSA_BLK_BYTES; // 21,760 B
    const uint32_t total_jobs = n_dsa * 8u;
    for (uint32_t job = rank; job < total_jobs; job += nc) {
        const uint32_t di = job >> 3;
        const uint32_t ch = job & 7u;
        const volatile NcLayerDesc &ld = layer_desc(dsa_bi[di]);
        noc0_read_sync(c.dram_noc0[ch], ld.state_primary_addr + src_pid * ld.state_primary_stride, NC_DEC_Y_L1_ADDR,
                       kPageChB);
        noc1_write_sync(c.dram_noc1[ch], ld.state_primary_addr + dst_pid * ld.state_primary_stride, NC_DEC_Y_L1_ADDR,
                        kPageChB, vc);
    }
}

} // namespace

extern "C" uint32_t __bss_start[];
extern "C" uint32_t __bss_end[];

extern "C" [[gnu::optimize("Os")]] void brisc_main() {
    disable_dcache_and_sg();
    for (volatile uint32_t *p = __bss_start; p < __bss_end; ++p) {
        *p = 0u;
    }
    FENCE();
    g_sync_epoch = 0u;
    *(volatile uint32_t *)NC_DEC_SYNC_GO_ADDR = 0u;
    FENCE();
    g_worker_seq = 0u;
    g_dsa_op_seq = 0u;
    g_vec_op_seq = 0u;
    g_gdp_op_seq = 0u;
    g_eth_cycles = 0u;
    // Explicit cold-boot init of all persistent MTP & target L1 cache flags (must reset once per overlay boot!).
    g_mtp_meta_scope = 0u;
    g_mtp_qwp_scope = 0u;
    g_mtp_h_in_streams = 0u;
    g_dec_pin_tag = 0u;
    g_dec_pin_blocks = 0u;
    g_dec_pin_mode = 0u;
    g_gdp_pin_valid = false;
    g_dec_moe_pinned = false;
    g_dsa_qwp_pin_tag = 0u;
    g_dsa_qwp_pin_mask = 0u;
    g_nw_mcast_epoch = 0u;
    g_ww_mcast_epoch = 0u;
    g_rect_mcast_epoch = 0u;
    for (uint32_t g = 0u; g < 4u; ++g) {
        g_rect_grp_target[g] = 0u;
    }
    // Initialize 16B-aligned lock-free NOC1 arrival flags on every overlay boot (zero .bss reliance!)
    *(volatile uint32_t *)kDecFlagOne = 1u;
    for (uint32_t i = 0u; i < 48u; ++i) {
        *(volatile uint32_t *)(kDecFlagArr + i * 16u) = 0u;
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        *(volatile uint32_t *)(kDecFlagArr2 + i * 16u) = 0u;
    }
    *(volatile uint32_t *)kDecNwEpoch = 0u;
    *(volatile uint32_t *)(kDecNwEpoch + 4u) = 0u;
    *(volatile uint32_t *)kDecRectEpoch = 0u;
    *(volatile uint32_t *)kDecRectAgDone = 0u;
    for (uint32_t g = 0u; g < 8u; ++g) {
        *(volatile uint32_t *)(kDecRectGrpArr + g * 16u) = 0u;
        g_rect_grp_target[g] = 0u;
    }
    *(volatile uint32_t *)kDecMoeKsArr = 0u;
    *(volatile uint32_t *)kDecMoeZArr = 0u;
    *(volatile uint32_t *)kDecMoeRtZArr = 0u;
    *(volatile uint32_t *)kDecMoeRtRhArr = 0u;
    g_moe_pre_ks_epoch = 0u;
    g_moe_pre_z_epoch = 0u;
    g_moe_rt_z_epoch = 0u;
    g_moe_rt_rh_epoch = 0u;
    g_moe_early_ag_seq = 0u;
    g_moe_early_ag_active = false;
    g_moe_pre_routed = false;
    *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
    FENCE();
    boot_workers();

    const volatile NcDecCfg &c = cfg_ro();
    volatile NcDecCmd &crw = cmd_rw();
    uint32_t seen = crw.go;
    sync_chip();
    if (c.core_rank == 0u) {
        crw.done = 0xB007DEC0u;
        FENCE();
    }

    for (;;) {
        if (c.core_rank == 0u) {
            while (crw.go == seen) {
                FENCE();
            }
            seen = crw.go;
            // Broadcast the full NcDecCmd struct (1024 B) from Lead Core to all cores!
            noc0_mcast_all(NC_DEC_CMD_ADDR, NC_DEC_CMD_ADDR, sizeof(NcDecCmd));
        } else {
            while (crw.go == seen) {
                FENCE();
            }
            seen = crw.go;
        }
        FENCE();

        NcDecCmd local_cmd;
        {
            const auto *src = (const volatile uint32_t *)NC_DEC_CMD_ADDR;
            auto *dst = (uint32_t *)&local_cmd;
            for (uint32_t i = 0u; i < sizeof(NcDecCmd) / 4u; ++i) {
                dst[i] = src[i];
            }
        }

        if (local_cmd.op == NC_OP_STOP) {
            park_workers();
            sync_chip();
            if (c.core_rank == 0u) {
                crw.done = seen;
                FENCE();
            }
            for (;;) {
            }
        }

        if (local_cmd.op == NC_OP_TRAMPOLINE) {
            park_workers();
            sync_chip();
            if (c.core_rank == 0u) {
                crw.done = seen;
                FENCE();
            }
            // Jump directly into resident nc_tramp at 0x17F000 (which reloads next overlay + jumps to 0x00000)!
            auto tramp_fn = (void (*)())(uintptr_t)NC_TRAMP_REENTER_ADDR;
            tramp_fn();
            for (;;) {
            }
        }

        if (local_cmd.op == NC_OP_DECODE_STEP) {
            run_decode_step(local_cmd);
        } else if (local_cmd.op == NC_OP_COMMIT_SPEC) {
            run_commit_spec(local_cmd);
        } else if (local_cmd.op == NC_OP_MTP_STEP) {
            run_mtp_step(local_cmd);
        } else if (local_cmd.op == NC_OP_LMH_ONLY) {
            run_lmh_only(local_cmd);
        } else if (local_cmd.op == NC_OP_CACHE_COPY) {
            run_cache_copy(local_cmd);
        } else if (local_cmd.op == NC_OP_PAGE_CLONE) {
            run_page_clone(local_cmd);
        }

        sync_chip();
        if (c.core_rank == 0u) {
            if (c.chip_rank == 0u && c.top64_out_dram_addr != 0u) {
                noc1_write_sync(c.dram_noc1[0], c.top64_out_dram_addr, NC_DEC_CMD_ADDR, NC_TOP64_HDR_BYTES, 0u);
            }
            crw.done = seen;
            FENCE();
        }
    }
}
