// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full 40-block NemoChonk-Nano-95B-A7B-Preview 4-chip prefill overlay (overlay_prefill).
// Runs 3-TRISC + BRISC 2D-mcast 64x64 GEMM (HiFi2 BFP8) for all dense/mixer/shared/router/down/up projections
// + barrier-free 120-core single-copy 512-expert MoE + exact GDP/DSA state creation (bit-compatible with
// overlay_decode) + <53 us nc_tramp overlay switching.
#include <stdint.h>

#include "nc_pf_ops.h"
#include "nc_tramp.h"

extern "C" [[gnu::optimize("Os")]] void *memset(void *dst, int v, size_t n) {
    auto *p = (uint8_t *)dst;
    for (size_t i = 0u; i < n; ++i) {
        p[i] = uint8_t(v);
    }
    return dst;
}

namespace {

using namespace nc_pf;

static void run_prefill_chunk(const NcDecCmd &cmd) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t C = cmd.m_rows; // chunk length 1 <= C <= NC_PF_MAX_CHUNK
    const uint32_t C_real = (cmd.cache_arg1 > 0u && cmd.cache_arg1 <= C) ? cmd.cache_arg1 : C;
    const uint32_t max_blocks = (cmd.max_blocks > 0u && cmd.max_blocks <= NC_NUM_BLOCKS) ? cmd.max_blocks : NC_NUM_BLOCKS;
    const bool sp = pf_is_sp_mode(C);
    const uint32_t scr = c.pf_scratch_dram_addr;
    g_eth_cycles = 0u;
    nc_prof_clear(rank);
    g_pf_prof_detail = (cmd.lmh_flags & NC_LMH_FLAG_PROF_DETAIL) ? 1u : 0u;
    g_pf_dsa_layer_idx = 0u;
    if (g_pf_prof_detail != 0u) {
        pf_detail_clear(rank);
    }
    uint64_t cyc_total = 0u, cyc_mixer = 0u, cyc_ffn = 0u, cyc_lmh = 0u, cyc_norm = 0u;

    auto wide_read_norm = [&](const float rl[3], uint32_t nw_addr, bool write_rm, bool do_ag = true) {
        if (sp) {
            pf_wide_read_norm_sp(rl, nw_addr, C, write_rm, do_ag);
        } else {
            pf_wide_read_norm(rl, nw_addr, C, write_rm);
        }
    };
    auto wide_write_out = [&](const float wl[3], const float retl[3], uint32_t oblk_dram = 0u, uint32_t ww_mode = 0u,
                              uint32_t oblk1_dram = 0u) {
        if (sp) {
            pf_rs_wide_write_blk(wl, retl, oblk_dram ? oblk_dram : (scr + kPfScrOBlk), C, ww_mode, oblk1_dram);
        } else {
            pf_wide_write(wl, retl, scr + kPfScrRmB, C);
        }
    };

    // 1. Initialize 3 wide-residual streams from host-staged BF16 embeddings (SP blocked C/4 or full row-major)
    {
        const uint32_t t0 = wall_clock();
        if (sp) {
            pf_init_streams_from_embed_sp(C);
        } else {
            pf_init_streams_from_embed(C);
        }
        if (cmd.dump_snaps) {
            pf_dump_last_stream_snap(0u, C, C_real);
        }
        cyc_total += uint64_t(wall_clock() - t0);
    }

    auto load_block_meta = [&](uint32_t blk_i, NcLayerDesc &ld_out, NcBlockMetaHdr &mh_out) {
        const auto *src = (const volatile uint32_t *)&layer_desc(blk_i);
        auto *dst = (uint32_t *)&ld_out;
        for (uint32_t i = 0u; i < sizeof(NcLayerDesc) / 4u; ++i) {
            dst[i] = src[i];
        }
        auto *mh_l1 = (NcBlockMetaHdr *)(NC_DEC_SCALAR_ADDR + 0x400u);
        noc0_read_sync(c.dram_noc0[0], ld_out.meta_dram_addr, (uint32_t)(uintptr_t)mh_l1, sizeof(NcBlockMetaHdr));
        mh_out = *mh_l1;
    };

    // 2. Autonomous 40-block prefill loop (fuses SP WW + next WR, including dual sc+attn readout on all 28 MoE blocks)
    NcLayerDesc ld_next{};
    NcBlockMetaHdr mh_next{};
    bool has_preloaded = false;
    bool first_wr_done = false;
    bool attn_wr_done = false;
    bool dsa_needs_rm = false;
    uint32_t sc_ablk_dram = scr + kPfScrABlk;

    for (uint32_t bi = 0u; bi < max_blocks; ++bi) {
        const uint32_t t_blk = wall_clock();
        NcLayerDesc ld;
        NcBlockMetaHdr mh;
        if (has_preloaded) {
            ld = ld_next;
            mh = mh_next;
            has_preloaded = false;
        } else {
            load_block_meta(bi, ld, mh);
        }

        // 2a. If Shortcut MoE block: pre-mixer residual readout -> gate + down + route!
        if (ld.ffn_kind == NC_FFN_MOE) {
            if (!first_wr_done) {
                const bool sp_lat = sp && ((ld.pad & kPfFlagSpLatent) != 0u);
                const uint32_t t0 = wall_clock();
                wide_read_norm(mh.sc_read_logit, ld.meta_dram_addr + mh.off_sc_norm, false, !sp_lat);
                const uint32_t dt0 = wall_clock() - t0;
                cyc_norm += uint64_t(dt0);
                nc_prof_add(rank, 12u, dt0);
                sc_ablk_dram = scr + kPfScrABlk;
            }
            first_wr_done = false;
            const uint32_t t1 = wall_clock();
            run_pf_moe_pre_mixer(ld, mh, C, sc_ablk_dram);
            sc_ablk_dram = scr + kPfScrABlk;
            const uint32_t dt1 = wall_clock() - t1;
            cyc_ffn += uint64_t(dt1);
            nc_prof_add(rank, 6u, dt1);
        }

        // 2b. Mixer pre-norm -> kPfScrABlk (+ kPfScrRmA for DSA)
        if (!first_wr_done && !attn_wr_done) {
            const uint32_t t0 = wall_clock();
            wide_read_norm(mh.attn_read_logit, ld.meta_dram_addr + mh.off_attn_norm, ld.mixer_kind == NC_MIXER_DSA);
            const uint32_t dt0 = wall_clock() - t0;
            cyc_norm += uint64_t(dt0);
            nc_prof_add(rank, 12u, dt0);
            dsa_needs_rm = false;
        }
        first_wr_done = false;
        attn_wr_done = false;

        // 2c. Mixer (GDP or DSA) -> AllReduced u_mixer in kPfScrRmB (or local O_blk in sp_mode!)
        {
            const uint32_t t0 = wall_clock();
            if (ld.mixer_kind == NC_MIXER_GDP) {
                run_pf_gdp_mixer(ld, mh, cmd, C, sp, C_real);
            } else {
                if (dsa_needs_rm) {
                    pf_oblk_to_rm(scr + kPfScrABlk, scr + kPfScrRmA, C, NC_DIM, NC_DIM * 2u, true);
                    dsa_needs_rm = false;
                }
                run_pf_dsa_mixer(ld, mh, cmd, C, false, sp, C_real);
                ++g_pf_dsa_layer_idx;
                nc_prof_add(rank, 5u, wall_clock() - t0);
            }
            cyc_mixer += uint64_t(wall_clock() - t0);
        }

        auto run_end_ww_maybe_fuse_next = [&](const float wl[3], const float retl[3], uint32_t oblk_dram,
                                              uint32_t ww_mode, uint32_t oblk1_dram) {
            if (sp && (bi + 1u < max_blocks)) {
                load_block_meta(bi + 1u, ld_next, mh_next);
                has_preloaded = true;
                const bool nxt_moe = (ld_next.ffn_kind == NC_FFN_MOE);
                const uint32_t t2 = wall_clock();
                if (nxt_moe) {
                    const bool sc_ag = ((ld_next.pad & kPfFlagSpLatent) == 0u);
                    pf_rs_ww_wr_norm_sp_dual(wl, retl, oblk_dram, mh_next.sc_read_logit,
                                             ld_next.meta_dram_addr + mh_next.off_sc_norm, scr + kPfScrRmA, sc_ag,
                                             mh_next.attn_read_logit, ld_next.meta_dram_addr + mh_next.off_attn_norm,
                                             scr + kPfScrABlk, true, C, ww_mode, oblk1_dram);
                    first_wr_done = true;
                    attn_wr_done = true;
                    dsa_needs_rm = (ld_next.mixer_kind == NC_MIXER_DSA);
                    sc_ablk_dram = scr + kPfScrRmA;
                } else {
                    pf_rs_ww_wr_norm_sp(wl, retl, oblk_dram, mh_next.attn_read_logit,
                                        ld_next.meta_dram_addr + mh_next.off_attn_norm, C, ww_mode, oblk1_dram,
                                        ld_next.mixer_kind == NC_MIXER_DSA, true);
                    first_wr_done = true;
                    attn_wr_done = false;
                    dsa_needs_rm = false;
                    sc_ablk_dram = scr + kPfScrABlk;
                }
                cyc_norm += uint64_t(wall_clock() - t2);
            } else {
                const uint32_t t2 = wall_clock();
                wide_write_out(wl, retl, oblk_dram, ww_mode, oblk1_dram);
                const uint32_t dt2 = wall_clock() - t2;
                cyc_norm += uint64_t(dt2);
                nc_prof_add(rank, 13u, dt2);
            }
        };

        // 2d + 2e. Mixer Wide-Write + FFN (Dense or Shortcut MoE) + FFN Wide-Write
        if (ld.ffn_kind != NC_FFN_NONE) {
            const bool sp_ffn = sp && ((ld.pad & kPfFlagSpFfn) != 0u);
            const bool sp_lat = sp && ((ld.pad & kPfFlagSpLatent) != 0u);
            if (sp) {
                const uint32_t t0 = wall_clock();
                pf_rs_ww_wr_norm_sp(mh.attn_write_logit, mh.attn_ret_logit, scr + kPfScrOBlk, mh.ffn_read_logit,
                                    ld.meta_dram_addr + mh.off_ffn_norm, C, 0u, 0u, false, !sp_ffn);
                cyc_norm += uint64_t(wall_clock() - t0);
            } else {
                const uint32_t t0 = wall_clock();
                wide_write_out(mh.attn_write_logit, mh.attn_ret_logit);
                const uint32_t dt0 = wall_clock() - t0;
                cyc_norm += uint64_t(dt0);
                nc_prof_add(rank, 13u, dt0);

                const uint32_t t0b = wall_clock();
                wide_read_norm(mh.ffn_read_logit, ld.meta_dram_addr + mh.off_ffn_norm, false, !sp_ffn);
                const uint32_t dt0b = wall_clock() - t0b;
                cyc_norm += uint64_t(dt0b);
                nc_prof_add(rank, 12u, dt0b);
            }

            const uint32_t t1 = wall_clock();
            if (ld.ffn_kind == NC_FFN_DENSE) {
                run_pf_dense_ffn(ld, C, sp);
                nc_prof_add(rank, 11u, wall_clock() - t1);
            } else {
                run_pf_moe_post_mixer(ld, mh, C, sp);
            }
            cyc_ffn += uint64_t(wall_clock() - t1);

            uint32_t oblk = scr + kPfScrOBlk;
            uint32_t ww_mode = 0u;
            uint32_t oblk1 = 0u;
            if (ld.ffn_kind == NC_FFN_DENSE) {
                ww_mode = sp_ffn ? 1u : 0u;
            } else if (sp_lat && sp_ffn) {
                ww_mode = 2u;
                oblk1 = scr + kPfScrMisc;
            } else if (sp_lat) {
                oblk = scr + kPfScrMisc;
                ww_mode = 3u;
                oblk1 = scr + kPfScrOBlk;
            }
            run_end_ww_maybe_fuse_next(mh.ffn_write_logit, mh.ffn_ret_logit, oblk, ww_mode, oblk1);
        } else {
            run_end_ww_maybe_fuse_next(mh.attn_write_logit, mh.attn_ret_logit, scr + kPfScrOBlk, 0u, 0u);
        }

        if (cmd.dump_snaps) {
            pf_dump_last_stream_snap(bi + 1u, C, C_real);
        }
        cyc_total += uint64_t(wall_clock() - t_blk);
    }

    // 3. Optional all-token final_norm save for MTP prefill + last-token final RMSNorm + LM head
    if ((cmd.lmh_flags & NC_LMH_FLAG_SAVE_PF_HIDDEN) != 0u) {
        const uint32_t t0 = wall_clock();
        const uint32_t h_row =
            (cmd.cache_arg2 > 0u && cmd.cache_arg2 <= NC_MAX_M) ? (cmd.cache_arg2 - 1u) : uint32_t(cmd.tok_user[0]);
        pf_save_all_final_norm(C, h_row, C_real);
        const uint64_t dt = uint64_t(wall_clock() - t0);
        cyc_norm += dt;
        cyc_total += dt;
    }

    if (cmd.run_lm_head) {
        const uint32_t t0 = wall_clock();
        run_pf_last_lm_head(C, C_real);
        const uint64_t dt = uint64_t(wall_clock() - t0);
        cyc_lmh += dt;
        cyc_total += dt;
    }

    // Publish cycles >> 4 (units of 16 cycles -> wrap-free up to 80.8 s per chunk at 850 MHz!)
    if (rank == 0u) {
        volatile NcDecCmd &crw = cmd_rw();
        crw.cycles = uint32_t(cyc_total >> 4);
        crw.eth_cycles = uint32_t(g_eth_cycles >> 4);
        crw.stage_cycles[0] = uint32_t(cyc_mixer >> 4);
        crw.stage_cycles[1] = uint32_t(cyc_ffn >> 4);
        crw.stage_cycles[2] = uint32_t(cyc_lmh >> 4);
        crw.stage_cycles[3] = uint32_t(cyc_norm >> 4);
        FENCE();
    }
}

// ============================================================================
// MTP Prefill Chunk (NC_OP_MTP_PREFILL_CHUNK: populates MTP DSA KV layer 8!)
// dump_snaps == 0: KV-only fast path (< 0.5 ms at 8K, bit-exact MTP KV layer 8!)
// dump_snaps == 1: Full 1-layer MTP prefill (for Hard Law #6 prefill==decode parity!)
// ============================================================================
static void run_mtp_prefill_chunk(const NcDecCmd &cmd) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t C = cmd.m_rows;
    const uint32_t m_blocks = (C + 63u) >> 6;
    const uint32_t scr = c.pf_scratch_dram_addr;
    const bool kv_only = (cmd.dump_snaps == 0u);
    g_eth_cycles = 0u;
    nc_prof_clear(rank);
    const uint32_t t_start = wall_clock();

    NcLayerDesc ld;
    {
        const auto *src = (const volatile uint32_t *)&layer_desc(NC_MTP_LAYER_IDX);
        auto *dst = (uint32_t *)&ld;
        for (uint32_t i = 0u; i < sizeof(NcLayerDesc) / 4u; ++i) {
            dst[i] = src[i];
        }
    }
    auto *mh_l1 = (NcBlockMetaHdr *)(NC_DEC_SCALAR_ADDR + 0x400u);
    noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr, (uint32_t)(uintptr_t)mh_l1, sizeof(NcBlockMetaHdr));
    NcBlockMetaHdr mh = *mh_l1;

    static constexpr float kSingleRead[3] = {100.0f, -100.0f, -100.0f};
    static constexpr float kSingleWrite[3] = {0.0f, -100.0f, -100.0f};
    static constexpr float kSingleRet[3] = {100.0f, 100.0f, 100.0f};

    // 1. Megatron Dual-Norm + RowParallel 64x64 GEMM mtp_linear([e_norm, h_norm])
    const bool is_h_chip = (c.chip_rank >= 2u);
    const uint32_t src_rm = is_h_chip ? c.pf_hidden_dram_addr : c.pf_embed_dram_addr;
    const uint32_t norm_off = is_h_chip ? mh.off_mtp_norm_h : mh.off_mtp_norm_e;
    pf_init_streams_from_rm(src_rm, C, false, true);
    pf_wide_read_norm(kSingleRead, ld.meta_dram_addr + norm_off, C, true);
    const uint32_t half_off = (c.chip_rank & 1u) ? 1536u : 0u;
    pf_slice_rm_cols(scr + kPfScrRmA, scr + kPfScrRmC, C, NC_DIM, half_off, 1536u);
    pf_rm_to_ablk(scr + kPfScrRmC, scr + kPfScrABlk, C, 1536u, 1536u * 2u);
    run_gemm64(scr + kPfScrABlk, c.pf_mtp_linear_addr, scr + kPfScrOBlk, m_blocks, 48u, 24u, ld.wfmt_dense);
    pf_oblk_to_rm(scr + kPfScrOBlk, scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
    pf_all_reduce_bf16_rm(scr + kPfScrRmB, C, NC_DIM, NC_DIM * 2u);
    pf_init_streams_from_rm(scr + kPfScrRmB, C, false, true);

    // 2. If full-layer parity mode: shortcut MoE pre-mixer (kPfScrABlk only!)
    if (!kv_only) {
        pf_wide_read_norm(kSingleRead, ld.meta_dram_addr + mh.off_sc_norm, C, false);
        run_pf_moe_pre_mixer(ld, mh, C);
    }

    // 3. DSA pre-norm + DSA KV population (kv_only=true skips Q/MQA/wo/MoE!)
    pf_wide_read_norm(kSingleRead, ld.meta_dram_addr + mh.off_attn_norm, C, true);
    run_pf_dsa_mixer(ld, mh, cmd, C, kv_only);

    if (!kv_only) {
        pf_wide_write(kSingleWrite, kSingleRet, scr + kPfScrRmB, C);
        pf_wide_read_norm(kSingleRead, ld.meta_dram_addr + mh.off_ffn_norm, C, false);
        run_pf_moe_post_mixer(ld, mh, C);
        pf_wide_write(kSingleWrite, kSingleRet, scr + kPfScrRmB, C);
        // Save last token mtp_out to c.mtp_step_h_dram_addr (ch0) for parity check
        pf_wide_read_norm(kSingleRead, ld.meta_dram_addr + mh.off_mtp_norm, C, true);
        if (rank == 0u && c.mtp_step_h_dram_addr != 0u) {
            const uint32_t t = C - 1u;
            noc0_read_sync(c.dram_noc0[t & 7u], scr + kPfScrRmA + (t >> 3) * (NC_DIM * 2u), NC_PF_SCRATCH_ADDR,
                           NC_DIM * 2u);
            noc1_write_sync(c.dram_noc1[0], c.mtp_step_h_dram_addr, NC_PF_SCRATCH_ADDR, NC_DIM * 2u, 0u);
        }
        sync_chip();
    }

    if (rank == 0u) {
        volatile NcDecCmd &crw = cmd_rw();
        crw.cycles = uint32_t((wall_clock() - t_start) >> 4);
        crw.eth_cycles = uint32_t(g_eth_cycles >> 4);
        FENCE();
    }
}

} // namespace

extern "C" [[gnu::optimize("Os")]] void brisc_main() {
    disable_dcache_and_sg();
    g_sync_epoch = 0u;
    g_mm_seq = 0u;
    g_mvmul_seq = 0u;
    g_vec_op_seq = 0u;
    g_pf_op_seq = 0u;
    g_eth_cycles = 0u;
    g_trisc_mode = 0u;
    boot_workers();

    const volatile NcDecCfg &c = cfg_ro();
    volatile NcDecCmd &crw = cmd_rw();
    uint32_t seen = crw.go;
    sync_chip();
    if (c.core_rank == 0u) {
        crw.done = 0xB0079F00u;
        FENCE();
    }

    for (;;) {
        if (c.core_rank == 0u) {
            while (crw.go == seen) {
                FENCE();
            }
            seen = crw.go;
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
            auto tramp_fn = (void (*)())(uintptr_t)NC_TRAMP_REENTER_ADDR;
            tramp_fn();
            for (;;) {
            }
        }

        if (local_cmd.op == NC_OP_PREFILL_CHUNK) {
            run_prefill_chunk(local_cmd);
        } else if (local_cmd.op == NC_OP_MTP_PREFILL_CHUNK) {
            run_mtp_prefill_chunk(local_cmd);
        } else if (local_cmd.op == NC_OP_UNIT_TRISC && local_cmd.m_rows == 43u) {
            if (c.core_rank == 0u) {
                noc0_mcast_all(NC_PF_OP_ADDR, NC_PF_OP_ADDR, sizeof(NcPfSpDesc));
            }
            sync_chip();
            const volatile NcPfSpDesc &d = pf_sp_desc();
            run_gemm64(d.u_l1[0], d.u_l1[1], d.u_l1[2], d.p[0], d.p[1], d.p[2], d.p[3], d.p[4]);
        } else if (local_cmd.op == NC_OP_UNIT_TRISC && local_cmd.m_rows == 45u) {
            // Multi-core NOC0 AT_INC_GET contention unit test: all nc cores steal n_total tickets into L1!
            const uint32_t ctr_l1 = NC_PF_SCRATCH_ADDR + 0x0000u;
            const uint32_t ret_l1 = NC_PF_SCRATCH_ADDR + 0x0010u;
            const uint32_t seen_l1 = NC_PF_SCRATCH_ADDR + 0x0100u; // up to 1024 uint32 tickets on Core 0
            if (c.core_rank == 0u) {
                noc0_mcast_all(NC_PF_OP_ADDR, NC_PF_OP_ADDR, sizeof(NcPfSpDesc));
                *(volatile uint32_t *)ctr_l1 = 0u;
                auto *s32 = (volatile uint32_t *)seen_l1;
                for (uint32_t i = 0u; i < 1024u; ++i) {
                    s32[i * 4u] = 0u;
                }
                FENCE();
            }
            sync_chip();
            const uint32_t n_total = pf_sp_desc().p[0];
            const uint32_t tag_l1 = NC_PF_SCRATCH_ADDR + 0x0020u;
            for (;;) {
                const uint32_t tk = noc0_atomic_inc_get(c.lead_coord, ctr_l1, ret_l1);
                if (tk >= n_total) {
                    break;
                }
                *(volatile uint32_t *)tag_l1 = c.core_rank + 1u;
                FENCE();
                if (c.core_rank == 0u) {
                    ((volatile uint32_t *)seen_l1)[tk * 4u] = 1u;
                } else {
                    noc0_write_sync(c.lead_coord, seen_l1 + tk * 16u, tag_l1, 16u);
                }
            }
            sync_chip();
        } else if (local_cmd.op == NC_OP_UNIT_TRISC && c.core_rank == 0u) {
            if ((local_cmd.m_rows >= 20u && local_cmd.m_rows <= 29u) ||
                local_cmd.m_rows == NC_PF_TRISC_GDP_DB_ABLK) {
                volatile NcGdpOpDesc &d = gdp_op_desc();
                const uint32_t wr = d.w_ready;
                const uint32_t of = d.o_free;
                uint32_t s0, s1, s2;
                pf_launch_gdp_op(local_cmd.m_rows, s0, s1, s2);
                d.w_ready = wr;
                d.o_free = of;
                FENCE();
                pf_wait_gdp_op(s0, s1, s2);
                FENCE();
            } else if (local_cmd.m_rows >= 30u && local_cmd.m_rows <= 39u) {
                pf_run_vec_op(local_cmd.m_rows);
                FENCE();
            } else if (local_cmd.m_rows == NC_PF_TRISC_MOE_GEMM || local_cmd.m_rows == NC_PF_TRISC_MOE_GEMM_MT) {
                volatile NcPfMoeGemmDesc &d = pf_moe_gemm_desc();
                if (g_trisc_mode != 4u) {
                    ensure_trisc_mode(2u);
                    g_trisc_mode = 4u;
                }
                const bool bf16_out = (d.act_mode == 1u || d.act_mode == 3u || d.act_mode == 4u);
                if (local_cmd.m_rows == NC_PF_TRISC_MOE_GEMM_MT) {
                    setup_moe_gemm_mt_cfg(d.wfmt, bf16_out);
                } else {
                    setup_moe_gemm_cfg(d.wfmt, bf16_out);
                }
                d.go = ++g_pf_op_seq;
                d.sem_init_done = 0u;
                FENCE();
                const uint32_t t0 = wall_clock();
                const uint32_t s0 = trisc_issue(0u, local_cmd.m_rows);
                const uint32_t s1 = trisc_issue(1u, local_cmd.m_rows);
                const uint32_t s2 = trisc_issue(2u, local_cmd.m_rows);
                trisc_wait(0u, s0);
                trisc_wait(1u, s1);
                trisc_wait(2u, s2);
                d.w_free = wall_clock() - t0;
                FENCE();
            } else if (local_cmd.m_rows == NC_PF_TRISC_SP_RS_WW || local_cmd.m_rows == NC_PF_TRISC_SP_WR_BLK ||
                       local_cmd.m_rows == NC_PF_TRISC_SP_WW_WR || local_cmd.m_rows == NC_PF_TRISC_SP_WW_WR2 ||
                       local_cmd.m_rows == 44u) {
                const uint32_t trisc_cmd = (local_cmd.m_rows == 44u) ? NC_PF_TRISC_MOE_EXP_RED : local_cmd.m_rows;
                if (pf_sp_desc().count > 1u) {
                    const PfSpHandle h = pf_launch_sp_op(trisc_cmd);
                    pf_wait_sp_op(h);
                } else {
                    pf_run_sp_op(trisc_cmd);
                }
                FENCE();
            } else if (local_cmd.m_rows == 46u) {
                // Direct NCRISC unit test (host fills NcPfNcriscMb fields; op in d.p[0])!
                const uint32_t op = pf_sp_desc().p[0];
                const uint32_t nseq = pf_ncrisc_issue(op);
                pf_ncrisc_wait(nseq);
                FENCE();
            } else if (local_cmd.m_rows == NC_PF_TRISC_MVMUL16_RUN) {
                volatile NcDecMailbox &m = mvmul_mb();
                ensure_trisc_mode(2u);
                setup_mvmul16_cfg(m.wfmt, m.m_rows, m.act_mode == 1u || m.act_mode == 3u);
                m.go = ++g_mvmul_seq;
                FENCE();
                const uint32_t s0 = trisc_issue(0u, NC_PF_TRISC_MVMUL16_RUN);
                const uint32_t s1 = trisc_issue(1u, NC_PF_TRISC_MVMUL16_RUN);
                const uint32_t s2 = trisc_issue(2u, NC_PF_TRISC_MVMUL16_RUN);
                trisc_wait(0u, s0);
                trisc_wait(1u, s1);
                trisc_wait(2u, s2);
                FENCE();
            } else if ((local_cmd.m_rows >= 50u && local_cmd.m_rows <= 59u) ||
                       local_cmd.m_rows == NC_PF_TRISC_DSA_IDX_BMM_64 ||
                       local_cmd.m_rows == NC_PF_TRISC_DSA_MQA_G16) {
                volatile NcPfMixerDesc &d = mixer_op_desc();
                const uint32_t wr = d.w_ready;
                const uint32_t t0 = wall_clock();
                uint32_t s0, s1, s2;
                pf_launch_mixer_op(local_cmd.m_rows, s0, s1, s2);
                d.w_ready = wr;
                FENCE();
                pf_wait_mixer_op(s0, s1, s2);
                d.reserved[0] = wall_clock() - t0;
                FENCE();
            } else {
                volatile NcTensixOpDesc &d = dsa_op_desc();
                const uint32_t wr = d.w_ready;
                const uint32_t delay_cyc = local_cmd.tok_pos[0]; // 0 = pre-ready, >0 = stream 1-by-1 with delay!
                uint32_t s0, s1, s2;
                pf_launch_dsa_op(local_cmd.m_rows, s0, s1, s2);
                if (delay_cyc == 0u) {
                    d.w_ready = wr;
                    FENCE();
                } else {
                    for (uint32_t bi = 0u; bi < wr; ++bi) {
                        const uint32_t t0 = wall_clock();
                        while ((wall_clock() - t0) < delay_cyc) {
                        }
                        d.w_ready = bi + 1u;
                        FENCE();
                    }
                }
                pf_wait_dsa_op(s0, s1, s2);
                FENCE();
            }
        }

        sync_chip();
        if (c.core_rank == 0u) {
            crw.done = seen;
            FENCE();
        }
    }
}
