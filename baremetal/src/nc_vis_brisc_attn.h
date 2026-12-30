// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 5-RISC Interleaved 2D RoPE + HW RNE BFP8 K/V Pack + Zero-Wrap Vertical Column-Mcast
// 8-Slot KV Ring Bidirectional FlashAttention (direct WO A_blk writeback) for Stage 6 overlay_vision.
#pragma once

#include "nc_vis_brisc_noc.h"

namespace nc_vis {

static uint32_t g_col_sync_epoch = 0u;

static inline void vis_copy_u32(uint32_t dst_addr, uint32_t src_addr, uint32_t bytes) {
    auto *d = (uint32_t *)dst_addr;
    const auto *s = (const uint32_t *)src_addr;
    for (uint32_t i = 0u; i < (bytes >> 2); ++i) {
        d[i] = s[i];
    }
}

static inline void vis_init_tail_masks() {
    constexpr uint32_t kNegMaskBits = 0xE0AD78ECu; // -1.0e20f in IEEE-754 FP32 (integer-only, bad_fp_ops=0)
    for (uint32_t vk = 0u; vk < 16u; ++vk) {
        auto *p = (uint32_t *)(NC_VIS_MASK_ADDR + vk * 256u);
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t col = 0u; col < 16u; ++col) {
                p[r * 16u + col] = (vk == 0u || col < vk) ? 0u : kNegMaskBits;
            }
        }
    }
    FENCE();
}

struct VisFaPass {
    uint32_t h0;
    uint32_t nh;
    uint32_t cph;
};

static inline uint32_t vis_fa_build_passes(uint32_t h_local, uint32_t C, uint32_t n_qpairs, VisFaPass passes[16]) {
    if (h_local == 16u && C == 12u) {
        if (n_qpairs <= 10u) {
            // 448x448: 4 + 12 = ONLY 2 waves (Pass 0 single-Q 4 heads, Pass 1 dual-Q 12 heads overlapped w/ ERISC1!)
            passes[0] = {0u, 4u, 3u};
            passes[1] = {4u, 12u, 1u};
            return 2u;
        }
        if (n_qpairs >= 30u) {
            // Balanced 4+4+4+4 full-wave dual-Q passes (100% column utilization, 4-stage pipelined ERISC1 AllGather!)
            // plus single sub-column-split remainder pass (1540: 12+1 = 13 waves vs 14, 896: 4+1s = 4.6 vs 6!).
            passes[0] = {0u, 4u, 3u};
            passes[1] = {4u, 4u, 3u};
            passes[2] = {8u, 4u, 3u};
            passes[3] = {12u, 4u, 3u};
            return 4u;
        }
        // Intermediate sizes (10 < n_qpairs < 30): 4 + 6 + 6 + 3-stage pipelined ERISC1 AllGather!
        passes[0] = {0u, 4u, 3u};
        passes[1] = {4u, 6u, 2u};
        passes[2] = {10u, 6u, 2u};
        return 3u;
    }
    if (h_local == 16u && C == 10u) {
        // Harvested 10-col: 5 + 5 + 5 + 1 (16 waves on 1540 vs 20!) + pipelined ERISC1 AllGather!
        passes[0] = {0u, 5u, 2u};
        passes[1] = {5u, 5u, 2u};
        passes[2] = {10u, 5u, 2u};
        passes[3] = {15u, 1u, 10u};
        return 4u;
    }
    if (h_local <= C) {
        passes[0] = {0u, h_local, C / h_local};
        return 1u;
    }
    uint32_t np = 0u;
    for (uint32_t h = 0u; h < h_local; h += C) {
        const uint32_t nh = (h_local - h < C) ? (h_local - h) : C;
        passes[np++] = {h, nh, 1u};
    }
    return np;
}

// 5-RISC Zero-Copy Double-Buffered QKV A_blk -> RoPE + FlashAttn Q (4096 B/sub) + HW RNE BFP8 KV (4352 B/sub).
// Processes head range [h_beg, h_beg + h_cnt) so Pass 0 heads finish FIRST and launch ERISC1 AllGather overlapped
// with RoPE on the remaining heads! KV uses per-head-8-aligned max_tb_pad; Q staggers channels by ^4 vs KV!
[[gnu::noinline]] static void vis_rope_pack_qkv(uint32_t qkv_ablk, uint32_t q_dram, uint32_t kv_dram, uint32_t n_local,
                                                uint32_t global_tok0, uint32_t w_p, uint32_t n_total, uint32_t h_local,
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

    const uint32_t kRaw[2] = {NC_VIS_DATA_ADDR, NC_VIS_DATA_ADDR + 49152u};     // 2 * 48 KiB
    const uint32_t kCs[2] = {kRaw[1] + 49152u, kRaw[1] + 49152u + 32768u};      // 2 * 32 KiB
    const uint32_t kQOut[2] = {kCs[1] + 32768u, kCs[1] + 32768u + 16384u};      // 2 * 16 KiB
    const uint32_t kKvOut[2] = {kQOut[1] + 16384u, kQOut[1] + 16384u + 17472u}; // 2 * 17,472 B

    struct RopeJob {
        uint32_t job;
        uint32_t h;
        uint32_t gm;
        uint32_t half;
        uint32_t s_off;
        uint32_t s_base;
        uint32_t n_sub;
        bool valid;
    };
    auto find_next_job = [&](uint32_t j) -> RopeJob {
        for (; j < total_jobs; j += nc) {
            const uint32_t h = h_beg + (j % hc);
            const uint32_t gm_half = j / hc;
            const uint32_t gm = split_half ? (gm_half >> 1) : gm_half;
            const uint32_t half = split_half ? (gm_half & 1u) : 0u;
            const uint32_t s_off = half * 2u;
            const uint32_t s_base = gm * 4u + s_off;
            if (s_base < n_tb) {
                const uint32_t max_sub = split_half ? 2u : 4u;
                const uint32_t n_sub = (n_tb - s_base < max_sub) ? (n_tb - s_base) : max_sub;
                return {j, h, gm, half, s_off, s_base, n_sub, true};
            }
        }
        return {total_jobs, 0u, 0u, 0u, 0u, 0u, 0u, false};
    };

    auto issue_load = [&](const RopeJob &rj, uint32_t slot, uint32_t &nc_seq_out, uint32_t &rd_out) {
        volatile NcVisNcriscMb &m = vis_nc_mb();
        m.p0 = global_tok0 + rj.gm * 64u + rj.half * 32u;
        m.p1 = rj.n_sub;
        m.p2 = w_p;
        m.p3 = n_total;
        m.addr0 = kCs[slot];
        nc_seq_out = vis_nc_issue(NC_VIS_NC_OP_BUILD_CS);

        const uint32_t row_base = rj.gm * nb_qkv;
        uint32_t rd = PHYS_RD32(kNoc0RdResp);
        const uint32_t gns[6] = {2u * rj.h,         2u * rj.h + 1u,          nb_h + 2u * rj.h,
                                 nb_h + 2u * rj.h + 1u, 2u * nb_h + 2u * rj.h, 2u * nb_h + 2u * rj.h + 1u};
        for (uint32_t i = 0u; i < 6u; ++i) {
            const uint32_t oidx = row_base + gns[i];
            noc0_read_chunked(c.dram_noc0[oidx & 7u], qkv_ablk + (oidx >> 3) * 8192u, kRaw[slot] + i * 8192u, 8192u, i,
                              vc, rd);
        }
        rd_out = rd;
    };

    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    RopeJob cur = find_next_job(rank);
    if (cur.valid) {
        uint32_t pp = 0u;
        uint32_t cur_nc = 0u;
        uint32_t cur_rd = 0u;
        const uint32_t tp_init = wall_clock();
        issue_load(cur, pp, cur_nc, cur_rd);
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
            vis_nc_wait(cur_nc);
            FENCE();
            const uint32_t tp1 = wall_clock();
            if (rank == 0u) {
                g_vis_prof[9] += tp1 - tp0;
            }

            // Ensure prior NOC1 write from kQOut[pp]/kKvOut[pp] is complete before TRISC2 overwrites it
            noc_wait_id(kNoc1, 10u + pp);
            FENCE();

            volatile NcVisTriscDesc &d = vis_desc();
            d.sem_init_done = 0u;
            d.out_ready = 0u;
            d.p0 = cur.n_sub;
            d.p1 = cur.s_off;
            d.addr0 = kRaw[pp];
            d.addr3 = kCs[pp];
            d.addr4 = kQOut[pp];
            d.addr5 = kKvOut[pp];
            d.op = ++g_vis_op_seq;
            FENCE();
            const uint32_t s0 = trisc_issue(0u, NC_VIS_TRISC_ROPE_BFP8);
            const uint32_t s1 = trisc_issue(1u, NC_VIS_TRISC_ROPE_BFP8);
            const uint32_t s2 = trisc_issue(2u, NC_VIS_TRISC_ROPE_BFP8);

            // Overlap next job's NCRISC BUILD_CS + BRISC NOC0 reads into slot (pp ^ 1) while TRISC runs!
            const RopeJob nxt = find_next_job(cur.job + nc);
            const uint32_t nxt_pp = pp ^ 1u;
            uint32_t nxt_nc = 0u;
            uint32_t nxt_rd = 0u;
            if (nxt.valid) {
                issue_load(nxt, nxt_pp, nxt_nc, nxt_rd);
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
                                   kQOut[pp] + s * NC_VIS_KV_FACE8_BYTES, NC_VIS_KV_FACE8_BYTES, qch & 3u, wr1,
                                   10u + pp);
                const uint32_t kvidx = cur.h * max_tb_pad + cur.s_base + s;
                const uint32_t kvch = kvidx & 7u;
                noc1_write_chunked(c.dram_noc0[kvch], kv_dram + (kvidx >> 3) * NC_VIS_FA_SLOT_BYTES,
                                   kKvOut[pp] + s * NC_VIS_FA_SLOT_BYTES, NC_VIS_FA_SLOT_BYTES, kvch & 3u, wr1,
                                   10u + pp);
            }
            if (rank == 0u) {
                g_vis_prof[11] += wall_clock() - tp2;
            }

            cur = nxt;
            pp = nxt_pp;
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

// Multi-col-per-head 2D-rect mcast 8-slot KV ring FlashAttention + 3-stage pipelined ERISC1 KV AllGather!
// Passes (12-col: 4+6+6, 10-col: 5+5+5+1, TP=4: 4) buffer O outputs in L1 (<= 40 KiB) during each pass so ZERO
// Tensix NOC1 DRAM writes ever overlap ERISC1 (100% Hard Law #1 safe!) while hiding ~96% of ERISC1 AllGather!
[[gnu::noinline]] static void vis_flash_attn_col_mcast(uint32_t q_dram, uint32_t kv_loc_dram, uint32_t kv_stage_dram,
                                                       uint32_t head_ch_bytes, uint32_t kv_ch_bytes,
                                                       uint32_t wo_ablk_dram, const uint32_t chip_n_local[4],
                                                       uint32_t n_local, uint32_t h_local, uint32_t max_tb_pad,
                                                       bool sp_mode, uint32_t vis_flags, uint32_t eth_seq0 = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t my_r = c.grid_row;
    const uint32_t my_c = c.grid_col;
    const uint32_t R = c.grid_rows;
    const uint32_t C = c.grid_cols;
    const uint32_t vc = (my_r + my_c) & 3u;
    const uint32_t n_tb_local = (n_local + 15u) >> 4;
    const uint32_t nb_wo = h_local * 2u;
    const bool use_eth = sp_mode && (c.num_chips > 1u);

    const uint32_t n_src_chips = sp_mode ? c.num_chips : 1u;
    uint32_t chip_order[4] = {};
    uint32_t tb_chip[4] = {};
    uint32_t num_kv_blks = 0u;
    uint32_t max_tb_chip = 0u;
    for (uint32_t ci = 0u; ci < n_src_chips; ++ci) {
        chip_order[ci] = sp_mode ? ((c.chip_rank + ci) % n_src_chips) : 0u;
        const uint32_t nl = sp_mode ? chip_n_local[ci] : n_local;
        tb_chip[ci] = (nl + 15u) >> 4;
        if (tb_chip[ci] > max_tb_chip) {
            max_tb_chip = tb_chip[ci];
        }
        num_kv_blks += tb_chip[ci];
    }

    // Use global max_tb_chip across all 4 chips so SP=4 ERISC1 AllGather pass schedule & all_defer NEVER diverge when h_m % 4 != 0!
    const uint32_t max_qpairs = (max_tb_chip + 1u) >> 1;
    VisFaPass passes[16];
    const uint32_t n_eth_passes = vis_fa_build_passes(h_local, C, max_qpairs, passes);
    const bool single_eth = use_eth && (n_eth_passes == 2u) && (passes[0].nh == 12u);
    const uint32_t raw_rem_tb = (h_local == 16u && C == 12u && n_eth_passes == 4u && n_tb_local >= 6u * R)
                                    ? (n_tb_local % (6u * R))
                                    : 0u;
    const bool balanced_rem = (raw_rem_tb > 0u && raw_rem_tb <= 4u * R);
    const bool subcol_rem = balanced_rem && (R >= 10u) && (raw_rem_tb <= 2u * (R >> 1));
    const uint32_t main_tb = balanced_rem ? (n_tb_local - raw_rem_tb) : n_tb_local;
    const uint32_t rem_tb = balanced_rem ? raw_rem_tb : 0u;
    uint32_t n_passes = n_eth_passes;
    if (subcol_rem) {
        // ALL 16 heads finish their remainder in ONE single sub-column-split wave (Band 0: H0..11, Band 1: H12..15)!
        passes[n_passes++] = {0u, 16u, 1u};
    } else if (balanced_rem) {
        passes[n_passes++] = {0u, 12u, 1u};
        passes[n_passes++] = {12u, 4u, 3u};
    }

    uint32_t fa_p2 = (vis_flags & NC_VIS_FLAG_EXACT_EXP) ? 1u : 0u;
    if (vis_flags & NC_VIS_FLAG_HIFI4_FA) {
        fa_p2 |= 2u;
    } else if (vis_flags & NC_VIS_FLAG_FID_STEP2) {
        fa_p2 |= 4u;
    } else if (!(vis_flags & NC_VIS_FLAG_HIFI2_FA)) {
        fa_p2 |= 8u;
    }
    if (vis_flags & NC_VIS_FLAG_LOFI_FA) {
        fa_p2 |= 48u;
    } else if (vis_flags & NC_VIS_FLAG_LOFI_PV) {
        fa_p2 |= 16u;
    }
    const uint32_t fa_p3 = (c.core_rank == 0u && (vis_flags & NC_VIS_FLAG_PROF_FA)) ? 1u : 0u;

    constexpr uint32_t kMaxBufWaves = 8u;
    const uint32_t kScratch = 0x04F200u;
    const uint32_t kQPack = NC_VIS_DATA_ADDR;
    const uint32_t kKvRing = kQPack + 8704u; // 4352 B 16-face BFP8 Q + 4352 B temp Q0/Q1 read staging
    const uint32_t kPTmp = (kKvRing + 16u * NC_VIS_FA_SLOT_BYTES + 63u) & ~63u; // 16-slot KV ring for 6-KV super-step!
    const uint32_t kZeroFace = kPTmp + 16384u;
    const uint32_t kColArr = (kZeroFace + 1024u + 63u) & ~63u;
    const uint32_t kFreeArr = kColArr + 2048u;
    const uint32_t kMcastWr = kFreeArr + 2048u; // 16 * 16 B = 256 B
    const uint32_t kMcastSf = kMcastWr + 256u;  // 8 * 64 B = 512 B
    const uint32_t kOutBuf = kMcastSf + 512u;   // 8 * 8,192 B = 64 KiB wave O buffer
    for (uint32_t i = 0u; i < 256u; ++i) {
        ((uint32_t *)kZeroFace)[i] = 0u;
    }
    FENCE();

    const uint32_t cast_reserve = c.is_silicon ? 0u : 0x100u;
    noc_mcast_setup(kNoc1, cast_reserve);

    const uint32_t base_epoch = g_col_sync_epoch;
    g_col_sync_epoch += 4096u;
    uint32_t inflight_eth_seq = eth_seq0;
    bool inflight_is_cur = use_eth;

    auto flush_one_o = [&](uint32_t h, uint32_t s0, uint32_t q_per_core, uint32_t o_addr, uint32_t &wr1) {
        const uint32_t gm = s0 >> 2;
        const uint32_t sub = s0 & 3u;
        const uint32_t tok_beg = s0 * 16u;
        const uint32_t own_rows = (q_per_core == 1u) ? 16u : 32u;
        const uint32_t valid_rows =
            (n_local > tok_beg) ? ((n_local - tok_beg < own_rows) ? (n_local - tok_beg) : own_rows) : 0u;
        if (valid_rows < own_rows) {
            for (uint32_t f = 0u; f < 8u; ++f) {
                auto *zp_r = (uint32_t *)(o_addr + f * 1024u + valid_rows * 32u);
                for (uint32_t i = 0u; i < (own_rows - valid_rows) * 8u; ++i) {
                    zp_r[i] = 0u;
                }
            }
            FENCE();
        }
        const uint32_t oidx0 = gm * nb_wo + 2u * h;
        const uint32_t oidx1 = oidx0 + 1u;
        const uint32_t ch0 = oidx0 & 7u;
        const uint32_t ch1 = oidx1 & 7u;
        const uint32_t blk_base0 = wo_ablk_dram + (oidx0 >> 3) * 8192u;
        const uint32_t blk_base1 = wo_ablk_dram + (oidx1 >> 3) * 8192u;
        const uint32_t wr_bytes = (q_per_core == 1u) ? 512u : 1024u;
        const uint32_t row_off_b = sub * 512u;
        for (uint32_t fc = 0u; fc < 4u; ++fc) {
            noc1_write_chunked(c.dram_noc0[ch0], blk_base0 + fc * 2048u + row_off_b, o_addr + fc * 1024u, wr_bytes,
                               ch0 & 3u, wr1);
            noc1_write_chunked(c.dram_noc0[ch1], blk_base1 + fc * 2048u + row_off_b, o_addr + (fc + 4u) * 1024u,
                               wr_bytes, ch1 & 3u, wr1);
            if (q_per_core == 2u) {
                if (sub == 0u && gm * 64u + 32u >= n_local) {
                    noc1_write_chunked(c.dram_noc0[ch0], blk_base0 + fc * 2048u + 1024u, kZeroFace, 1024u, ch0 & 3u,
                                       wr1);
                    noc1_write_chunked(c.dram_noc0[ch1], blk_base1 + fc * 2048u + 1024u, kZeroFace, 1024u, ch1 & 3u,
                                       wr1);
                }
            } else if (s0 + 1u == n_tb_local) {
                for (uint32_t ts = sub + 1u; ts < 4u; ++ts) {
                    noc1_write_chunked(c.dram_noc0[ch0], blk_base0 + fc * 2048u + ts * 512u, kZeroFace, 512u, ch0 & 3u,
                                       wr1);
                    noc1_write_chunked(c.dram_noc0[ch1], blk_base1 + fc * 2048u + ts * 512u, kZeroFace, 512u, ch1 & 3u,
                                       wr1);
                }
            }
        }
    };

    bool all_defer = use_eth;
    for (uint32_t pi = 0u; pi < n_eth_passes; ++pi) {
        const uint32_t gc = passes[pi].cph * R;
        const uint32_t tqw = (max_tb_chip <= gc) ? max_tb_chip : max_qpairs;
        if ((tqw + gc - 1u) / gc > kMaxBufWaves) {
            all_defer = false;
        }
    }

    for (uint32_t pi = 0u; pi < n_passes; ++pi) {
        const bool is_rem_pass = balanced_rem && (pi >= n_eth_passes);
        const bool is_subcol_pass = subcol_rem && (pi == n_eth_passes);
        const uint32_t h0 = passes[pi].h0;
        const uint32_t nh = passes[pi].nh;
        const uint32_t cph = passes[pi].cph;
        const uint32_t active_cols = nh * cph;
        const uint32_t half_R = R >> 1;
        const uint32_t grp_cores = is_subcol_pass ? half_R : (cph * R);
        const uint32_t s0_start = is_rem_pass ? main_tb : 0u;
        const uint32_t pass_tb = balanced_rem ? (is_rem_pass ? rem_tb : main_tb) : n_tb_local;
        const uint32_t pass_qpairs = (pass_tb + 1u) >> 1;
        const uint32_t q_per_core = (pass_tb <= grp_cores) ? 1u : 2u;
        const uint32_t total_q_work = (q_per_core == 1u) ? pass_tb : pass_qpairs;
        const bool defer_wb = all_defer && !is_rem_pass;

        if (pi > 0u) {
            sync_chip();
            if (use_eth && !single_eth && !is_rem_pass) {
                const uint32_t next_pi = all_defer ? (pi + 1u) : pi;
                if (next_pi < n_eth_passes) {
                    const uint32_t nh_off = passes[next_pi].h0 * head_ch_bytes;
                    inflight_eth_seq = erisc_dram8_all_gather_start(kv_loc_dram + nh_off, kv_stage_dram + nh_off,
                                                                    passes[next_pi].nh * head_ch_bytes, kv_ch_bytes);
                    inflight_is_cur = (next_pi == pi);
                } else {
                    inflight_eth_seq = 0u;
                    inflight_is_cur = false;
                }
            } else {
                inflight_eth_seq = 0u;
                inflight_is_cur = false;
            }
        }

        const uint32_t cur_eth_epoch = (use_eth && inflight_is_cur) ? (++g_eth_ready_epoch) : 0u;
        bool cur_eth_ready = !inflight_is_cur;
        bool cur_eth_bcast = !inflight_is_cur;
        auto poll_cur_eth = [&]() {
            if (cur_eth_ready) {
                return;
            }
            if (c.core_rank == 0u) {
                for (uint32_t lane = 0u; lane < 4u; ++lane) {
                    if (*(const volatile uint32_t *)(NC_DEC_ETH_DONE_ADDR + lane * 16u) != inflight_eth_seq) {
                        return;
                    }
                }
                FENCE();
                // Pass 0 ERISC finished! Immediately launch Pass 1 ERISC overlapped with Pass 0 remote chips!
                if (!single_eth && defer_wb && pi + 1u < n_eth_passes) {
                    const uint32_t nh_off = passes[pi + 1u].h0 * head_ch_bytes;
                    inflight_eth_seq = erisc_dram8_all_gather_start(kv_loc_dram + nh_off, kv_stage_dram + nh_off,
                                                                    passes[pi + 1u].nh * head_ch_bytes, kv_ch_bytes);
                } else {
                    inflight_eth_seq = 0u;
                }
                *(volatile uint32_t *)NC_VIS_ETH_READY_ADDR = cur_eth_epoch;
                FENCE();
                noc0_mcast_all(NC_VIS_ETH_READY_ADDR, NC_VIS_ETH_READY_ADDR, 16u, false);
                cur_eth_bcast = true;
                cur_eth_ready = true;
            } else {
                FENCE();
                if (*(const volatile uint32_t *)NC_VIS_ETH_READY_ADDR == cur_eth_epoch) {
                    cur_eth_ready = true;
                }
            }
        };

        uint32_t saved_s0[kMaxBufWaves] = {};
        uint32_t saved_cnt = 0u;
        uint32_t my_h = 0u;

        bool core_active = false;
        uint32_t c_hi = 0u, r_hi = R - 1u, band_r0 = 0u, local_id = 0u, sender_coord = 0u;
        if (is_subcol_pass) {
            const uint32_t band = my_r / half_R;
            if (band == 0u && my_c < 12u) {
                core_active = true;
                my_h = my_c;
                band_r0 = 0u;
                r_hi = half_R - 1u;
                c_hi = my_c;
            } else if (band == 1u && my_c < 4u) {
                core_active = true;
                my_h = 12u + my_c;
                band_r0 = half_R;
                r_hi = 2u * half_R - 1u;
                c_hi = my_c;
            }
            if (core_active) {
                local_id = r_hi - my_r;
                sender_coord = c.col_x[my_c] | (c.row_y[r_hi] << 6);
            }
        } else if (my_c < active_cols) {
            core_active = true;
            const uint32_t hd_idx = my_c / cph;
            my_h = h0 + hd_idx;
            const uint32_t c0 = hd_idx * cph;
            c_hi = c0 + cph - 1u;
            r_hi = R - 1u;
            band_r0 = 0u;
            local_id = (c_hi - my_c) * R + (R - 1u - my_r);
            sender_coord = c.col_x[c_hi] | (c.row_y[R - 1u] << 6);
        }

        if (core_active) {
            uint32_t iter_idx = 0u;
            for (uint32_t w0 = 0u; w0 < total_q_work; w0 += grp_cores, ++iter_idx) {
                const uint32_t act_n = (total_q_work - w0 < grp_cores) ? (total_q_work - w0) : grp_cores;
                if (local_id >= act_n) {
                    continue;
                }
                const uint32_t act_c = is_subcol_pass ? 1u : ((act_n + R - 1u) / R);
                const uint32_t c_lo = c_hi + 1u - act_c;
                const uint32_t r_lo = (act_c == 1u) ? (r_hi + 1u - act_n) : band_r0;
                const uint32_t epoch = base_epoch + (pi << 8) + iter_idx + 1u;
                const bool is_sender = (local_id == 0u);
                const uint32_t o_dst = defer_wb ? (kOutBuf + saved_cnt * 8192u) : kOutBuf;

                uint32_t mcast_rects[12];
                uint32_t n_mcast_rects = 0u;
                if (is_sender && act_n > 1u) {
                    const uint32_t y_lo = c.row_y[r_lo];
                    const uint32_t y_hi = c.row_y[r_hi];
                    uint32_t rc = c_lo;
                    while (rc <= c_hi) {
                        uint32_t re = rc;
                        while (re + 1u <= c_hi && c.col_x[re + 1u] == c.col_x[re] + 1u) {
                            ++re;
                        }
                        mcast_rects[n_mcast_rects++] = c.col_x[rc] | (y_lo << 6) | (c.col_x[re] << 12) | (y_hi << 18);
                        rc = re + 1u;
                    }
                }

                const uint32_t tf0 = wall_clock();
                const uint32_t work_id = w0 + local_id;
                const uint32_t s0 = s0_start + ((q_per_core == 1u) ? work_id : (work_id * 2u));
                const bool has_q1 = (q_per_core == 2u) && (s0 + 1u < s0_start + pass_tb);
                {
                    uint32_t rd = PHYS_RD32(kNoc0RdResp);
                    const uint32_t qidx0 = my_h * n_tb_local + s0;
                    const uint32_t q0_ch = (qidx0 & 7u) ^ 4u;
                    const uint32_t q0_base = q_dram + (qidx0 >> 3) * NC_VIS_KV_FACE8_BYTES;
                    if (!has_q1) {
                        noc0_read_chunked(c.dram_noc0[q0_ch], q0_base, kQPack, NC_VIS_KV_FACE8_BYTES, 0u, vc, rd);
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd) < 0) {
                        }
                        noc_wait_id(kNoc0, 0u);
                        FENCE();
                    } else {
                        // Assemble 16-face BFP8 tile [exp(Q0_h0,Q1_h0,Q0_h1,Q1_h1) | mant(Q0_h0,Q1_h0,Q0_h1,Q1_h1)]
                        const uint32_t qidx1 = qidx0 + 1u;
                        const uint32_t q1_ch = (qidx1 & 7u) ^ 4u;
                        const uint32_t q1_base = q_dram + (qidx1 >> 3) * NC_VIS_KV_FACE8_BYTES;
                        const uint32_t kQTmp0 = kQPack + 4352u;
                        const uint32_t kQTmp1 = kQTmp0 + NC_VIS_KV_FACE8_BYTES;
                        noc0_read_chunked(c.dram_noc0[q0_ch], q0_base, kQTmp0, NC_VIS_KV_FACE8_BYTES, 0u, vc, rd);
                        noc0_read_chunked(c.dram_noc0[q1_ch], q1_base, kQTmp1, NC_VIS_KV_FACE8_BYTES, 1u, vc, rd);
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd) < 0) {
                        }
                        noc_wait_id(kNoc0, 0u);
                        noc_wait_id(kNoc0, 1u);
                        FENCE();
                        auto copy_u32 = [](uint32_t dst, uint32_t src, uint32_t nw) {
                            auto *dp = (uint32_t *)dst;
                            const auto *sp = (const uint32_t *)src;
                            for (uint32_t i = 0u; i < nw; ++i) {
                                dp[i] = sp[i];
                            }
                        };
                        // Assemble 16-face BFP8 tile interleaved by d-face: [Q0_f0, Q1_f0, Q0_f1, Q1_f1, ...]
                        // so Phase A MVMUL alternates across 4 distinct Dst banks (S0+0, S0+8, S1+0, S1+8) w/ ZERO RAW stall!
                        for (uint32_t f = 0u; f < 8u; ++f) {
                            copy_u32(kQPack + (2u * f + 0u) * 16u, kQTmp0 + f * 16u, 4u);
                            copy_u32(kQPack + (2u * f + 1u) * 16u, kQTmp1 + f * 16u, 4u);
                            copy_u32(kQPack + 256u + (2u * f + 0u) * 256u, kQTmp0 + 128u + f * 256u, 64u);
                            copy_u32(kQPack + 256u + (2u * f + 1u) * 256u, kQTmp1 + 128u + f * 256u, 64u);
                        }
                        FENCE();
                    }
                }

                volatile NcVisTriscDesc &d = vis_desc();
                d.p0 = num_kv_blks;
                d.p1 = has_q1 ? 1u : 0u;
                d.p2 = fa_p2;
                d.p3 = fa_p3;
                d.addr0 = kQPack;
                d.addr1 = kKvRing;
                d.addr2 = kPTmp;
                d.addr3 = o_dst;
                d.addr5 = NC_VIS_MASK_ADDR;
                d.w_ready = 0u;
                d.w_free = 0u;
                d.out_ready = 0u;
                d.sem_init_done = 0u;
                for (uint32_t sl = 0u; sl < 16u; ++sl) {
                    d.slot_flags[sl] = 0u;
                }
                d.op = ++g_vis_op_seq;
                FENCE();

                const uint32_t tr0 = trisc_issue(0u, NC_VIS_TRISC_FLASH_ATTN);
                const uint32_t tr1 = trisc_issue(1u, NC_VIS_TRISC_FLASH_ATTN);
                const uint32_t tr2 = trisc_issue(2u, NC_VIS_TRISC_FLASH_ATTN);
                const uint32_t tf1 = wall_clock();
                if (c.core_rank == 0u) {
                    g_vis_prof[12] += tf1 - tf0;
                }

                if (is_sender) {
                    for (uint32_t rid = 0u; rid < act_n; ++rid) {
                        *(volatile uint32_t *)(kFreeArr + rid * 16u) = 0u;
                    }
                    FENCE();
                    for (uint32_t rid = 1u; rid < act_n; ++rid) {
                        volatile uint32_t *ap = (volatile uint32_t *)(kColArr + rid * 16u);
                        while (*ap != epoch) {
                            poll_cur_eth();
                            FENCE();
                        }
                    }
                    uint32_t issued = 0u, landed = 0u, cast_done = 0u, iss_ci = 0u, iss_b = 0u;
                    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                    uint32_t rd_target[16] = {}, slot_vk[16] = {}, prev_slot_vk[16] = {};
                    bool sf_dirty = false;
                    uint32_t wait_free_cyc = 0u, min_free = 0u;
                    while (cast_done < num_kv_blks) {
                        poll_cur_eth();
                        if (issued < num_kv_blks && (issued - min_free) >= 16u) {
                            uint32_t mf = d.w_free;
                            for (uint32_t rid = 1u; rid < act_n; ++rid) {
                                const uint32_t rf = *(const volatile uint32_t *)(kFreeArr + rid * 16u);
                                if (rf < mf) {
                                    mf = rf;
                                }
                            }
                            min_free = mf;
                            if ((issued - min_free) >= 16u && cast_done == landed && landed == issued) {
                                const uint32_t tw0 = wall_clock();
                                while (true) {
                                    poll_cur_eth();
                                    FENCE();
                                    mf = d.w_free;
                                    for (uint32_t rid = 1u; rid < act_n; ++rid) {
                                        const uint32_t rf = *(const volatile uint32_t *)(kFreeArr + rid * 16u);
                                        if (rf < mf) {
                                            mf = rf;
                                        }
                                    }
                                    if ((issued - mf) < 16u) {
                                        min_free = mf;
                                        break;
                                    }
                                }
                                wait_free_cyc += wall_clock() - tw0;
                            }
                        }
                        while (issued < num_kv_blks && (issued - min_free) < 16u && (issued - landed) < 6u) {
                            while (iss_ci < n_src_chips && iss_b >= tb_chip[chip_order[iss_ci]]) {
                                ++iss_ci;
                                iss_b = 0u;
                            }
                            if (iss_ci >= 1u && !cur_eth_ready) {
                                if (cast_done == landed && landed == issued) {
                                    const uint32_t te0 = wall_clock();
                                    while (!cur_eth_ready) {
                                        poll_cur_eth();
                                    }
                                    if (c.core_rank == 0u) {
                                        g_eth_cycles += (wall_clock() - te0);
                                    }
                                } else {
                                    break;
                                }
                            }
                            const uint32_t iss_c = chip_order[iss_ci];
                            const uint32_t sl = issued & 15u;
                            const uint32_t kvidx = my_h * max_tb_pad + iss_b;
                            const uint32_t base_c =
                                (!sp_mode || iss_c == c.chip_rank) ? kv_loc_dram : (kv_stage_dram + iss_c * kv_ch_bytes);
                            noc0_read_chunked(c.dram_noc0[kvidx & 7u], base_c + (kvidx >> 3) * NC_VIS_FA_SLOT_BYTES,
                                              kKvRing + sl * NC_VIS_FA_SLOT_BYTES, NC_VIS_FA_SLOT_BYTES, sl & 7u, vc,
                                              rd_issued);
                            rd_target[sl] = rd_issued;
                            const uint32_t nl = sp_mode ? chip_n_local[iss_c] : n_local;
                            slot_vk[sl] = (iss_b + 1u == tb_chip[iss_c]) ? (nl & 15u) : 0u;
                            ++iss_b;
                            ++issued;
                        }
                        while (landed < issued) {
                            const uint32_t sl = landed & 15u;
                            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_target[sl]) < 0 || !noc_id_idle(kNoc0, sl & 7u)) {
                                break;
                            }
                            ++landed;
                        }
                        while (cast_done < landed) {
                            const uint32_t sl = cast_done & 15u;
                            if (slot_vk[sl] != prev_slot_vk[sl]) {
                                d.slot_flags[sl] = slot_vk[sl];
                                prev_slot_vk[sl] = slot_vk[sl];
                                sf_dirty = true;
                            }
                            for (uint32_t ri = 0u; ri < n_mcast_rects; ++ri) {
                                noc_mcast_chunked(kNoc1, mcast_rects[ri], kKvRing + sl * NC_VIS_FA_SLOT_BYTES,
                                                  NC_VIS_FA_SLOT_BYTES);
                            }
                            const bool flush_wr = ((cast_done & 1u) == 1u) || (cast_done + 1u == num_kv_blks);
                            if (flush_wr) {
                                const uint32_t next_wr = cast_done + 1u;
                                if (sf_dirty && n_mcast_rects > 0u) {
                                    const uint32_t sf_l1 = kMcastSf + (sl & 7u) * 64u;
                                    auto *sf_src = (volatile uint32_t *)sf_l1;
                                    for (uint32_t k = 0u; k < 16u; ++k) {
                                        sf_src[k] = d.slot_flags[k];
                                    }
                                    FENCE();
                                    for (uint32_t ri = 0u; ri < n_mcast_rects; ++ri) {
                                        noc_mcast_src_dst(kNoc1, mcast_rects[ri], sf_l1,
                                                          NC_VIS_OP_ADDR + offsetof(NcVisTriscDesc, slot_flags), 64u);
                                    }
                                }
                                sf_dirty = false;
                                *(volatile uint32_t *)(kMcastWr + sl * 16u) = next_wr;
                                FENCE();
                                d.w_ready = next_wr;
                                FENCE();
                                for (uint32_t ri = 0u; ri < n_mcast_rects; ++ri) {
                                    noc_mcast_src_dst(kNoc1, mcast_rects[ri], kMcastWr + sl * 16u,
                                                      NC_VIS_OP_ADDR + offsetof(NcVisTriscDesc, w_ready), 16u);
                                }
                            }
                            ++cast_done;
                        }
                    }
                    trisc_wait(0u, tr0);
                    trisc_wait(1u, tr1);
                    trisc_wait(2u, tr2);
                    for (uint32_t rid = 1u; rid < act_n; ++rid) {
                        volatile uint32_t *fp = (volatile uint32_t *)(kFreeArr + rid * 16u);
                        while (*fp < num_kv_blks) {
                            poll_cur_eth();
                            FENCE();
                        }
                    }
                    if (c.core_rank == 0u) {
                        g_vis_prof[13] += wall_clock() - tf1;
                        g_vis_prof[15] += wait_free_cyc;
                    }
                } else {
                    *(volatile uint32_t *)kScratch = epoch;
                    FENCE();
                    noc0_write_sync(sender_coord, kColArr + local_id * 16u, kScratch, 16u);
                    uint32_t rep_free = 0u;
                    volatile TtMmTriscMailbox &m0 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(0u);
                    volatile TtMmTriscMailbox &m1 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(1u);
                    volatile TtMmTriscMailbox &m2 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(2u);
                    while (m0.done != tr0 || m1.done != tr1 || m2.done != tr2) {
                        poll_cur_eth();
                        FENCE();
                        const uint32_t wf = d.w_free;
                        if (wf != rep_free) {
                            *(volatile uint32_t *)kScratch = wf;
                            FENCE();
                            noc_write_async(kNoc0, sender_coord, kFreeArr + local_id * 16u, kScratch, 16u, 9u, true,
                                            vc);
                            rep_free = wf;
                        }
                    }
                    *(volatile uint32_t *)kScratch = num_kv_blks;
                    FENCE();
                    noc0_write_sync(sender_coord, kFreeArr + local_id * 16u, kScratch, 16u);
                    if (c.core_rank == 0u) {
                        g_vis_prof[13] += wall_clock() - tf1;
                    }
                }

                if (defer_wb) {
                    saved_s0[saved_cnt++] = s0;
                } else {
                    if (!cur_eth_ready) {
                        const uint32_t te0 = wall_clock();
                        while (!cur_eth_ready) {
                            poll_cur_eth();
                        }
                        if (c.core_rank == 0u) {
                            g_eth_cycles += (wall_clock() - te0);
                        }
                    }
                    const uint32_t tf2 = wall_clock();
                    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                    flush_one_o(my_h, s0, q_per_core, o_dst, wr1);
                    noc1_drain(wr1);
                    if (c.core_rank == 0u) {
                        g_vis_prof[14] += wall_clock() - tf2;
                    }
                }
            }
        }

        // Wait for any in-flight ERISC1 AllGather (cur or pipelined next pass!) BEFORE issuing deferred NOC1 O writes!
        if (use_eth && !is_rem_pass) {
            if (c.core_rank == 0u && !cur_eth_bcast) {
                const uint32_t te0 = wall_clock();
                while (!cur_eth_bcast) {
                    poll_cur_eth();
                }
                g_eth_cycles += (wall_clock() - te0);
            }
            if (inflight_eth_seq != 0u) {
                erisc_dram8_all_gather_wait(inflight_eth_seq);
            } else {
                sync_chip();
            }
        }
        if (defer_wb && saved_cnt > 0u) {
            const uint32_t tf2 = wall_clock();
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            for (uint32_t si = 0u; si < saved_cnt; ++si) {
                flush_one_o(my_h, saved_s0[si], q_per_core, kOutBuf + si * 8192u, wr1);
            }
            noc1_drain(wr1);
            if (c.core_rank == 0u) {
                g_vis_prof[14] += wall_clock() - tf2;
            }
        }
    }
    const uint32_t tfs = wall_clock();
    sync_chip();
    if (c.core_rank == 0u) {
        g_vis_prof[14] += wall_clock() - tfs;
    }
}

} // namespace nc_vis
