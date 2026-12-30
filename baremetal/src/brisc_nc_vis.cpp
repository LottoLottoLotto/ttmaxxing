// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage 6 overlay_vision BRISC entry & 30-layer Pixtral ViT + PatchMerger + GELU-tanh Adapter
// orchestrator (shared SP=4 & TP=4 codebase, 0 MiB extra scratch — reuses pf_scratch 52 MiB/ch!).
#include "nc_tramp.h"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "nc_vis_brisc_attn.h"
#pragma GCC diagnostic pop
#include "nc_vis_brisc_elem.h"
#include "nc_vis_brisc_gemm.h"
#include "nc_vis_brisc_mesh.h"

namespace nc_vis {

[[gnu::noinline]] static void run_vision_encode() {
    const volatile NcDecCfg &c = cfg_ro();
    const volatile NcVisCfg &vc = vis_cfg_ro();
    volatile NcVisCmd &cmd = vis_cmd_rw();

    const uint32_t h_p = cmd.h_p;
    const uint32_t w_p = cmd.w_p;
    const uint32_t flags = cmd.flags;
    const uint32_t dump_id = cmd.dump_stage_id;
    const bool sp = (vc.sp_mode != 0u);

    const uint32_t h_m = h_p >> 1;
    const uint32_t w_m = w_p >> 1;
    const uint32_t n_total = h_p * w_p;

    // Balanced merged-row sharding across 4 chips in SP=4 (100% local 2x2 PatchMerger!); full N_p in TP=4.
    uint32_t chip_hm0[4] = {};
    uint32_t chip_hm_cnt[4] = {};
    uint32_t chip_n_local[4] = {};
    uint32_t max_tb_chip = 0u;
    if (sp) {
        const uint32_t nch = (c.num_chips > 0u) ? c.num_chips : 1u;
        const uint32_t base_hm = h_m / nch;
        const uint32_t rem_hm = h_m % nch;
        uint32_t acc = 0u;
        for (uint32_t ci = 0u; ci < nch; ++ci) {
            chip_hm0[ci] = acc;
            chip_hm_cnt[ci] = base_hm + (ci < rem_hm ? 1u : 0u);
            chip_n_local[ci] = 2u * chip_hm_cnt[ci] * w_p;
            const uint32_t tb = (chip_n_local[ci] + 15u) >> 4;
            if (tb > max_tb_chip) {
                max_tb_chip = tb;
            }
            acc += chip_hm_cnt[ci];
        }
    } else {
        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            chip_hm0[ci] = 0u;
            chip_hm_cnt[ci] = h_m;
            chip_n_local[ci] = n_total;
        }
        max_tb_chip = (n_total + 15u) >> 4;
    }

    const uint32_t cr = c.chip_rank;
    const uint32_t hm0 = chip_hm0[cr];
    const uint32_t hm_cnt = chip_hm_cnt[cr];
    const uint32_t n_local = chip_n_local[cr];
    const uint32_t global_tok0 = sp ? (2u * hm0 * w_p) : 0u;
    const uint32_t mb = (n_local + 63u) >> 6;
    const uint32_t n_m_local = hm_cnt * w_m;
    const uint32_t mb_m = (n_m_local + 63u) >> 6;

    const uint32_t h_local = sp ? 16u : 4u;
    const uint32_t nb_qkv = h_local * 6u;     // 96 (SP=4) or 24 (TP=4)
    const uint32_t kb_wo = h_local * 2u;      // 32 (SP=4) or 8  (TP=4)
    const uint32_t nb_w13 = sp ? 192u : 48u;  // 12288/64 or 3072/64
    const uint32_t kb_w2 = sp ? 96u : 24u;    // 6144/64  or 1536/64

    const uint32_t scr = c.pf_scratch_dram_addr;
    const uint32_t d_xres = scr + NC_VIS_SCR_XRES;
    const uint32_t d_ablk = scr + NC_VIS_SCR_ABLK;
    const uint32_t d_oblk = scr + NC_VIS_SCR_OBLK;
    const uint32_t d_aux = scr + NC_VIS_SCR_AUX;
    const uint32_t d_patch_in = d_aux + NC_VIS_AUX_PATCH_IN;
    const uint32_t d_q = d_aux + NC_VIS_AUX_Q_OFF;
    const uint32_t d_kv_loc = d_aux + NC_VIS_AUX_KV_LOC;
    const uint32_t d_kv_stage = d_aux + NC_VIS_AUX_KV_STAGE;
    const uint32_t d_ar_part = d_aux + NC_VIS_AUX_AR_PART;
    const uint32_t d_ar_stage = d_aux + NC_VIS_AUX_AR_STAGE;
    const uint32_t d_final_out = d_aux + NC_VIS_AUX_FINAL_OUT;
    const uint32_t d_dump = d_aux + NC_VIS_AUX_STAGE_DUMP;
    const uint32_t d_cs = (sp || dump_id == 0u) ? (d_aux + 0x01400000u) : 0u;

    const uint32_t max_tb_pad = (max_tb_chip + 7u) & ~7u;
    const uint32_t head_ch_bytes = (max_tb_pad >> 3) * NC_VIS_FA_SLOT_BYTES;
    const uint32_t kv_ch_bytes = h_local * head_ch_bytes;
    // Use global max_tb_chip (identical on all 4 chips!) so SP=4 ERISC1 AllGather pass count & head groups NEVER diverge when h_m % 4 != 0!
    const uint32_t max_qpairs = (max_tb_chip + 1u) >> 1;
    VisFaPass fa_passes[16];
    const uint32_t n_fa_passes = vis_fa_build_passes(h_local, c.grid_cols, max_qpairs, fa_passes);
    const bool single_fa_eth = sp && (c.num_chips > 1u) && (n_fa_passes == 2u) && (fa_passes[0].nh == 12u);

    g_eth_cycles = 0u;
    for (uint32_t pi = 0u; pi < 16u; ++pi) {
        g_vis_prof[pi] = 0u;
    }
    if (c.core_rank == 0u) {
        volatile uint32_t *fp = (volatile uint32_t *)NC_VIS_FA_PROF_ADDR;
        fp[0] = 0u;
        fp[1] = 0u;
        fp[2] = 0u;
        fp[3] = 0u;
    }
    uint32_t cyc_patch = 0u, cyc_qkv = 0u, cyc_rope = 0u, cyc_fa = 0u;
    uint32_t cyc_wo = 0u, cyc_ffn = 0u, cyc_elem = 0u, cyc_proj = 0u;
    const uint32_t t_all0 = wall_clock();

    // ------------------------------------------------------------------------
    // Stage 1: PatchConv [N_local, 640] BF16 -> [N_local, 2048] + ln_pre -> L0.attn_norm
    // ------------------------------------------------------------------------
    {
        const uint32_t t0 = wall_clock();
        vis_rm_to_ablk(d_patch_in, d_ablk, n_local, 10u);
        if (sp) {
            // SP=4 O_blk-striped FP32 X_res [mb, 32] (all 12 cols spread across all 8 DRAM channels!)
            run_vis_gemm64(d_ablk, vc.patch_conv_addr, d_oblk, mb, 32u, 10u, TT_MM_FMT_BF16, NC_VIS_GEMM_OUT_OBLK,
                           flags);
            vis_bf16_ablk_to_f32_ablk(d_oblk, d_xres, mb, 32u);
            if (dump_id == 1u) {
                vis_oblk_to_rm(d_xres, d_dump, n_local, 32u, true, false);
            }
            // ln_pre replaces X_res (FP32 O_blk in-place)
            vis_res_add_rmsnorm_blk(d_xres, 0u, vc.ln_pre_norm_addr, d_xres, n_local, 0u, true, true, flags);
            if (dump_id == 2u) {
                vis_oblk_to_rm(d_xres, d_dump, n_local, 32u, true, false);
            }
            // Pre-compute L0.attn_norm(X_res) directly into d_ablk in 8-channel O_blk striping!
            vis_res_add_rmsnorm_blk(d_xres, 0u, vc.layers[0].attn_norm_addr, d_ablk, n_local, 0u, false, true, flags);
        } else {
            run_vis_gemm64(d_ablk, vc.patch_conv_addr, d_oblk, mb, 32u, 10u, TT_MM_FMT_BF16, NC_VIS_GEMM_OUT_OBLK,
                           flags);
            vis_oblk_to_rm(d_oblk, d_ar_part, n_local, 32u, false);
            vis_bf16_rm_to_f32_xres(d_ar_part, d_xres, n_local);
            if (dump_id == 1u) {
                vis_dump_stage_fp32(d_xres, d_dump, n_local, 2048u, true);
            }
            vis_res_add_rmsnorm(d_xres, 0u, vc.ln_pre_norm_addr, d_xres, n_local, 0u, false, false, true, flags);
            if (dump_id == 2u) {
                vis_dump_stage_fp32(d_xres, d_dump, n_local, 2048u, true);
            }
            vis_res_add_rmsnorm(d_xres, 0u, vc.layers[0].attn_norm_addr, d_ablk, n_local, 0u, false, true, false,
                                flags);
        }
        if (d_cs != 0u) {
            vis_build_cs_dram(d_cs, n_local, global_tok0, w_p, n_total);
        }
        cyc_patch += wall_clock() - t0;
    }

    // ------------------------------------------------------------------------
    // Stage 2: 30x Pixtral Transformer Blocks
    // ------------------------------------------------------------------------
    for (uint32_t li = 0u; li < NC_VIS_NUM_LAYERS; ++li) {
        const NcVisLayerDesc ld = {vc.layers[li].qkv_addr,      vc.layers[li].wo_addr,
                                   vc.layers[li].w13_addr,      vc.layers[li].w2_addr,
                                   vc.layers[li].attn_norm_addr, vc.layers[li].ffn_norm_addr,
                                   vc.layers[li].w2_is_bf16,    0u};

        // 2a. QKV projection (8-channel O_blk output -> vis_rope_pack_qkv!)
        const uint32_t norm_in_flag = sp ? NC_VIS_GEMM_IN_OBLK : 0u;
        {
            const uint32_t t0 = wall_clock();
            run_vis_gemm64(d_ablk, ld.qkv_addr, d_oblk, mb, nb_qkv, 32u, TT_MM_FMT_BFP8,
                           NC_VIS_GEMM_OUT_OBLK | norm_in_flag, flags);
            cyc_qkv += wall_clock() - t0;
            if (c.core_rank == 0u) {
                g_vis_prof[3] += PHYS_RD32(TT_MM_DESC_ADDR + offsetof(TtMmDesc, starved));
            }
        }

        // 2b. 5-RISC Zero-Copy 2D RoPE + HW RNE BFP8 KV pack (+ Pass-0 ERISC1 KV AllGather trigger!)
        uint32_t eth_seq0 = 0u;
        {
            const uint32_t t0 = wall_clock();
            vis_rope_pack_qkv_v2(d_oblk, d_q, d_kv_loc, d_cs, n_local, global_tok0, w_p, n_total, h_local, max_tb_pad);
            if (sp && c.num_chips > 1u && n_fa_passes > 0u) {
                const uint32_t eth_nh = single_fa_eth ? h_local : fa_passes[0].nh;
                eth_seq0 = erisc_dram8_all_gather_start(d_kv_loc, d_kv_stage, eth_nh * head_ch_bytes, kv_ch_bytes);
            }
            cyc_rope += wall_clock() - t0;
        }

        // 2c. Multi-col-per-head 2D-rect mcast 8-slot KV ring Bidirectional FlashAttention + 3-stage ERISC overlap!
        {
            const uint32_t t0 = wall_clock();
            vis_flash_attn_col_mcast(d_q, d_kv_loc, d_kv_stage, head_ch_bytes, kv_ch_bytes, d_ablk, chip_n_local,
                                     n_local, h_local, max_tb_pad, sp, flags, eth_seq0);
            cyc_fa += wall_clock() - t0;
        }

        // 2d. WO projection (O_blk in & O_blk out!) -> Block-Native Residual Add + FFN RMSNorm -> O_blk d_ablk
        const bool fp32_dx = ((flags & NC_VIS_FLAG_FP32_DX) != 0u);
        {
            const uint32_t t0 = wall_clock();
            const uint32_t wo_omode = (fp32_dx ? NC_VIS_GEMM_OUT_FP32 : NC_VIS_GEMM_OUT_OBLK) | NC_VIS_GEMM_IN_OBLK;
            run_vis_gemm64(d_ablk, ld.wo_addr, d_oblk, mb, 32u, kb_wo, TT_MM_FMT_BFP8, wo_omode, flags);
            cyc_wo += wall_clock() - t0;
        }
        {
            const uint32_t t0 = wall_clock();
            const uint32_t wo_res_mode = fp32_dx ? 2u : 1u;
            if (sp) {
                vis_res_add_rmsnorm_blk(d_xres, d_oblk, ld.ffn_norm_addr, d_ablk, n_local, wo_res_mode, false, true,
                                        flags);
            } else {
                vis_oblk_to_rm(d_oblk, d_ar_part, n_local, 32u, fp32_dx);
                const uint32_t ar_st = fp32_dx ? (d_aux + 0x00C00000u) : d_ar_stage;
                const uint32_t ar_chunk = fp32_dx ? (2u * 1024u * 1024u) : (3u * 1024u * 1024u);
                vis_tp4_all_reduce_rm(d_ar_part, ar_st, n_local, 2048u, fp32_dx, ar_chunk);
                vis_res_add_rmsnorm(d_xres, d_ar_part, ld.ffn_norm_addr, d_ablk, n_local, wo_res_mode, false, true,
                                    false, flags);
            }
            if (li == 0u && dump_id == 3u) {
                if (sp) {
                    vis_oblk_to_rm(d_xres, d_dump, n_local, 32u, true, false);
                } else {
                    vis_dump_stage_fp32(d_xres, d_dump, n_local, 2048u, true);
                }
            }
            cyc_elem += wall_clock() - t0;
        }

        // 2e. FFN: W13 (O_blk) -> SwiGLU (O_blk) -> W2 (O_blk; FP32 on final layer li==29!)
        const bool last_l = (li + 1u == NC_VIS_NUM_LAYERS);
        const bool w2_fp32 = last_l || fp32_dx;
        {
            const uint32_t t0 = wall_clock();
            run_vis_gemm64(d_ablk, ld.w13_addr, d_oblk, mb, nb_w13, 32u, TT_MM_FMT_BFP8,
                           NC_VIS_GEMM_OUT_OBLK | norm_in_flag, flags);
            const uint32_t t1 = wall_clock();
            if (c.core_rank == 0u) {
                g_vis_prof[0] += t1 - t0;
                g_vis_prof[4] += PHYS_RD32(TT_MM_DESC_ADDR + offsetof(TtMmDesc, starved));
            }
            vis_swiglu_ablk(d_oblk, d_ablk, mb, kb_w2);
            const uint32_t t2 = wall_clock();
            if (c.core_rank == 0u) {
                g_vis_prof[1] += t2 - t1;
            }
            const uint32_t w2_fmt = ld.w2_is_bf16 ? TT_MM_FMT_BF16 : TT_MM_FMT_BFP8;
            const uint32_t w2_omode = (w2_fp32 ? NC_VIS_GEMM_OUT_FP32 : NC_VIS_GEMM_OUT_OBLK) | NC_VIS_GEMM_IN_OBLK;
            run_vis_gemm64(d_ablk, ld.w2_addr, d_oblk, mb, 32u, kb_w2, w2_fmt, w2_omode, flags);
            const uint32_t t3 = wall_clock();
            if (c.core_rank == 0u) {
                g_vis_prof[2] += t3 - t2;
                g_vis_prof[5] += PHYS_RD32(TT_MM_DESC_ADDR + offsetof(TtMmDesc, starved));
            }
            cyc_ffn += t3 - t0;
        }

        // 2f. FFN Residual Add + next layer attn_norm (or pre_mm_projector_norm on last layer)
        {
            const uint32_t t0 = wall_clock();
            const uint32_t next_norm = last_l ? vc.pre_mm_norm_addr : vc.layers[li + 1u].attn_norm_addr;
            const uint32_t res_mode = w2_fp32 ? 2u : 1u;
            const bool next_ablk = !last_l;
            if (sp) {
                vis_res_add_rmsnorm_blk(d_xres, d_oblk, next_norm, d_ablk, n_local, res_mode, false, true, flags);
                if (last_l) {
                    // Convert pre_mm_norm BF16 O_blk -> RM BF16 ONCE before 2x2 PatchMerger!
                    vis_oblk_to_rm(d_ablk, d_ar_part, n_local, 32u, false, false);
                }
            } else {
                vis_oblk_to_rm(d_oblk, d_ar_part, n_local, 32u, w2_fp32);
                const uint32_t ar_st = w2_fp32 ? (d_aux + 0x00C00000u) : d_ar_stage;
                const uint32_t ar_chunk = w2_fp32 ? (2u * 1024u * 1024u) : (3u * 1024u * 1024u);
                vis_tp4_all_reduce_rm(d_ar_part, ar_st, n_local, 2048u, w2_fp32, ar_chunk);
                vis_res_add_rmsnorm(d_xres, d_ar_part, next_norm, d_ablk, n_local, res_mode, false, next_ablk, false,
                                    flags);
            }
            if (li == 0u && dump_id == 4u) {
                if (sp) {
                    vis_oblk_to_rm(d_xres, d_dump, n_local, 32u, true, false);
                } else {
                    vis_dump_stage_fp32(d_xres, d_dump, n_local, 2048u, true);
                }
            }
            if (last_l) {
                if (dump_id == 5u) {
                    if (sp) {
                        vis_oblk_to_rm(d_xres, d_dump, n_local, 32u, true, false);
                    } else {
                        vis_dump_stage_fp32(d_xres, d_dump, n_local, 2048u, true);
                    }
                }
                if (dump_id == 6u) {
                    vis_dump_stage_fp32(sp ? d_ar_part : d_ablk, d_dump, n_local, 2048u, false);
                }
            }
            cyc_elem += wall_clock() - t0;
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: 2x2 PatchMerger (BF16) + Adapter w_in (fused GELU_tanh) + Adapter w_out -> [N_m, 3072]
    // ------------------------------------------------------------------------
    {
        const uint32_t t0 = wall_clock();
        // Copy TP=4 pre_mm_norm from d_ablk -> d_ar_part? No! vis_pack_merger_to_ablk reads rm_dram -> d_ablk,
        // so in TP=4 copy d_ablk -> d_ar_part first (or read from d_oblk)!
        if (!sp) {
            // Move BF16 RM pre_mm_norm from d_ablk -> d_ar_part via quick L1 copy (<= 5.9 MiB/ch)
            const uint32_t rank = c.core_rank;
            const uint32_t nc = c.num_cores;
            const uint32_t vc_i = rank & 3u;
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            for (uint32_t t = rank; t < n_local; t += nc) {
                noc0_read_sync(c.dram_noc0[t & 7u], d_ablk + (t >> 3) * 4096u, NC_VIS_DATA_ADDR, 4096u);
                noc1_write_chunked(c.dram_noc1[t & 7u], d_ar_part + (t >> 3) * 4096u, NC_VIS_DATA_ADDR, 4096u, vc_i,
                                   wr1);
                noc1_drain(wr1);
            }
            sync_chip();
        }
        vis_pack_merger_to_ablk(d_ar_part, d_ablk, hm_cnt, w_p, sp, cr);
        if (sp) {
            run_vis_gemm64(d_ablk, vc.merger_addr, d_oblk, mb_m, 32u, 128u, TT_MM_FMT_BF16, NC_VIS_GEMM_OUT_ABLK,
                           flags);
            if (dump_id == 7u) {
                // Note: d_oblk is A_blk here; convert via vis_oblk_to_rm? Wait: A_blk != O_blk channel map!
                // Re-run/skip or pack as O_blk only when dump_id==7!
                run_vis_gemm64(d_ablk, vc.merger_addr, d_ar_part, mb_m, 32u, 128u, TT_MM_FMT_BF16,
                               NC_VIS_GEMM_OUT_OBLK, flags);
                vis_oblk_to_rm(d_ar_part, d_ablk, n_m_local, 32u, false);
                vis_dump_stage_fp32(d_ablk, d_dump, n_m_local, 2048u, false);
            }
        } else {
            run_vis_gemm64(d_ablk, vc.merger_addr, d_oblk, mb_m, 32u, 32u, TT_MM_FMT_BF16, NC_VIS_GEMM_OUT_OBLK, flags);
            vis_oblk_to_rm(d_oblk, d_ar_part, n_m_local, 32u, false);
            vis_tp4_all_reduce_rm(d_ar_part, d_ar_stage, n_m_local, 2048u, false);
            if (dump_id == 7u) {
                vis_dump_stage_fp32(d_ar_part, d_dump, n_m_local, 2048u, false);
            }
            vis_rm_to_ablk(d_ar_part, d_oblk, n_m_local, 32u);
        }

        const uint32_t nb_ad_in = sp ? 48u : 12u;
        run_vis_gemm64(d_oblk, vc.adapter_in_addr, d_ablk, mb_m, nb_ad_in, 32u, TT_MM_FMT_BFP8,
                       NC_VIS_GEMM_OUT_GELU_ABLK, flags);
        run_vis_gemm64(d_ablk, vc.adapter_out_addr, d_oblk, mb_m, 48u, nb_ad_in, TT_MM_FMT_BFP8, NC_VIS_GEMM_OUT_OBLK,
                       flags);
        vis_oblk_to_rm(d_oblk, d_final_out, n_m_local, 48u, false);
        if (!sp) {
            vis_tp4_all_reduce_rm(d_final_out, d_ar_stage, n_m_local, 3072u, false);
        }
        cyc_proj += wall_clock() - t0;
    }

    const uint32_t cyc_total = wall_clock() - t_all0;
    if (c.core_rank == 0u) {
        cmd.cycles_total = cyc_total;
        cmd.cycles_patch = cyc_patch;
        cmd.cycles_qkv = cyc_qkv;
        cmd.cycles_rope = cyc_rope;
        cmd.cycles_fa = cyc_fa;
        cmd.cycles_wo = cyc_wo;
        cmd.cycles_ffn = cyc_ffn;
        cmd.cycles_elem = cyc_elem;
        cmd.cycles_proj = cyc_proj;
        cmd.cycles_eth = uint32_t(g_eth_cycles);
        for (uint32_t pi = 0u; pi < 16u; ++pi) {
            cmd.prof[pi] = g_vis_prof[pi];
        }
        if (flags & NC_VIS_FLAG_PROF_FA) {
            volatile uint32_t *fp = (volatile uint32_t *)NC_VIS_FA_PROF_ADDR;
            cmd.prof[12] = fp[0];
            cmd.prof[13] = fp[1];
            cmd.prof[14] = fp[2];
            cmd.prof[15] = fp[3];
        }
        FENCE();
    }
}

} // namespace nc_vis

extern "C" void brisc_main() {
    nc_vis::disable_dcache_and_sg();
    nc_vis::g_sync_epoch = 0u;
    nc_vis::g_eth_ready_epoch = 0u;
    nc_vis::g_row_sync_epoch = 0u;
    nc_vis::g_mm_seq = 0u;
    nc_vis::g_vis_op_seq = 0u;
    nc_vis::g_col_sync_epoch = 0u;
    nc_vis::g_eth_cycles = 0u;
    nc_vis::boot_workers();
    nc_vis::vis_init_tail_masks();

    const volatile NcDecCfg &c = nc_vis::cfg_ro();
    volatile NcDecCmd &crw = nc_vis::cmd_rw();
    volatile NcVisCmd &vcmd = nc_vis::vis_cmd_rw();
    bool rope_loaded = false;

    uint32_t seen = crw.go;
    nc_vis::sync_chip();
    if (c.core_rank == 0u) {
        crw.done = NC_VIS_BOOT_MAGIC;
        FENCE();
    }

    for (;;) {
        if (c.core_rank == 0u) {
            while (crw.go == seen) {
                FENCE();
            }
            seen = crw.go;
            if (crw.op == NC_OP_VISION_ENCODE) {
                nc_vis::noc0_mcast_all(NC_VIS_CMD_ADDR, NC_VIS_CMD_ADDR, sizeof(NcVisCmd), false);
                if (!rope_loaded) {
                    nc_vis::noc0_mcast_all(NC_VIS_CFG_ADDR, NC_VIS_CFG_ADDR, sizeof(NcVisCfg), false);
                    nc_vis::noc0_read_sync(c.dram_noc0[0], nc_vis::vis_cfg_ro().rope_dram_addr, NC_VIS_ROPE_ADDR,
                                           NC_VIS_ROPE_BYTES);
                    nc_vis::noc0_mcast_all(NC_VIS_ROPE_ADDR, NC_VIS_ROPE_ADDR, NC_VIS_ROPE_BYTES, false);
                    rope_loaded = true;
                }
            }
            nc_vis::noc0_mcast_all(NC_DEC_CMD_ADDR, NC_DEC_CMD_ADDR, sizeof(NcDecCmd), false);
        } else {
            while (crw.go == seen) {
                FENCE();
            }
            seen = crw.go;
        }
        FENCE();

        const uint32_t op = crw.op;
        if (op == NC_OP_STOP) {
            nc_vis::park_workers();
            nc_vis::sync_chip();
            if (c.core_rank == 0u) {
                crw.done = seen;
                FENCE();
            }
            for (;;) {
            }
        }
        if (op == NC_OP_TRAMPOLINE) {
            nc_vis::park_workers();
            nc_vis::sync_chip();
            if (c.core_rank == 0u) {
                crw.done = seen;
                FENCE();
            }
            auto tramp_fn = (void (*)())(uintptr_t)NC_TRAMP_REENTER_ADDR;
            tramp_fn();
            for (;;) {
            }
        }
        if (op == NC_OP_VISION_ENCODE) {
            nc_vis::run_vision_encode();
            nc_vis::sync_chip();
            if (c.core_rank == 0u) {
                vcmd.done = vcmd.go;
                crw.done = seen;
                FENCE();
            }
        }
    }
}
