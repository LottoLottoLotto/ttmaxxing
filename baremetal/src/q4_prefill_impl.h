// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Multi-token chunked prefill (Q4_CMD_PREFILL, N <= 512 tokens/chunk) for Qwen4-35B-A3B bare-metal engine.
// Included inside the anonymous namespace of brisc_q4_dec.cpp.
// Architecture:
//   - Phase A: 32-token (rg <= 4) MVMUL_MT sub-chunks for PLE, HC, L1-resident GDN, Causal FPU FlashAttention,
//              Router, and Shared MoE (1x GDN S DRAM read + 1x write across all N tokens!).
//   - Phase B: Expert-batched Routed MoE ONCE per layer across all N tokens (streams each expert's BFP4 weights
//              EXACTLY ONCE per 512 tokens via MVMUL_MT, accumulating into L1 moe_acc[ds_n][512][16]!).

#pragma once

// Prefill L1 scratch map for Q4_PF_SUB_N = 64 (rg <= 8, 100% disjoint from MVMUL_MT ring 0..0x48000!)
// Persistent across Phase A sub-chunks (0x90000..0xA6800 < 0xA8000):
constexpr uint32_t kPfGdnS        = Q4_W_RING_ADDR + 0x90000u; // 24 KiB: L1-resident GDN S[vn][128]
constexpr uint32_t kPfGdnConvHist = Q4_W_RING_ADDR + 0x96000u; //  2 KiB: L1-resident GDN conv hist
constexpr uint32_t kPfPleConvHist = Q4_W_RING_ADDR + 0x97000u; //  6 KiB: L1-resident PLE conv hist
constexpr uint32_t kPfXHc         = Q4_W_RING_ADDR + 0x99000u; // 32 KiB: [ds_n=2][4][64][16] FP32 X_HC shard!
constexpr uint32_t kPfInj         = Q4_W_RING_ADDR + 0xA1000u; //  1 KiB: [64][4] FP32
constexpr uint32_t kPfRope        = Q4_W_RING_ADDR + 0xA1400u; // 16 KiB: [64][2][32] FP32 (FA only)
constexpr uint32_t kPfGdnAb       = Q4_W_RING_ADDR + 0xA1400u; // 16 KiB: [64][64] FP32 (GDN only, disjoint from FA!)
constexpr uint32_t kPfInvRms      = Q4_W_RING_ADDR + 0xA5400u; //  1 KiB: [64][4] FP32
constexpr uint32_t kPfShGate      = Q4_W_RING_ADDR + 0xA5800u; // 256 B:  [64] FP32
constexpr uint32_t kPfIrk         = Q4_W_RING_ADDR + 0xA6000u; //  1 KiB: PLE inv_rms_k
constexpr uint32_t kPfIrq         = Q4_W_RING_ADDR + 0xA6400u; //  1 KiB: PLE inv_rms_q

// Phase A middle region (0x40000..0x90000; HC, GDN, FA, Router/Shared are mutually exclusive!):
constexpr uint32_t kPfBf16_4St    = Q4_W_RING_ADDR + 0x40000u; // 16 KiB: [4][ds_n][64][16] BF16 (outside 0..0x40000!)
constexpr uint32_t kPfInjLocal    = Q4_W_RING_ADDR + 0x44000u; // 16 KiB: 4 * 4 KiB local split-K w_inj on bank_sub==8
constexpr uint32_t kPfHn          = Q4_W_RING_ADDR + 0x48000u; // 32 KiB: [ds_n][4][64][16] FP32
constexpr uint32_t kPfHcX2        = Q4_W_RING_ADDR + 0x50000u; // 256 KiB (0x50000..0x90000): 2nd HC X_ACT double-buffer!

constexpr uint32_t kPfGdnQ        = Q4_W_RING_ADDR + 0x48000u; // 32 KiB: [8][64][16] FP32
constexpr uint32_t kPfGdnK        = Q4_W_RING_ADDR + 0x50000u; // 32 KiB: [8][64][16] FP32
constexpr uint32_t kPfGdnV        = Q4_W_RING_ADDR + 0x58000u; // 12 KiB: [3][64][16] FP32
constexpr uint32_t kPfGdnZ        = Q4_W_RING_ADDR + 0x5B000u; // 16 KiB: [8][32][16] FP32
constexpr uint32_t kPfGdnOutH     = Q4_W_RING_ADDR + 0x60000u; // 32 KiB: [64][128] FP32 (3 slices: 12K, 12K, 8K)
constexpr uint32_t kPfGdnCo       = Q4_W_RING_ADDR + 0x68000u; // 28 KiB: [7][64][16] FP32 conv1d out / 8 KiB tx_bf16
constexpr uint32_t kPfAbPart      = Q4_W_RING_ADDR + 0x70000u; // 64 KiB: 16 * 4 KiB ab partials on Core 0

constexpr uint32_t kPfFaQIn       = Q4_W_RING_ADDR + 0x48000u; // 64 KiB: [16][64][16] FP32 (or K [16][8][16] on 16..31)
constexpr uint32_t kPfFaGate      = Q4_W_RING_ADDR + 0x58000u; // 64 KiB: [64][256] FP32 (or V [16][8][16] on 16..31)
constexpr uint32_t kPfFaOAcc      = Q4_W_RING_ADDR + 0x68000u; // 64 KiB: [64][256] FP32 (also stages Gate in Step 1!)
constexpr uint32_t kPfFaQTile     = Q4_W_RING_ADDR + 0x78000u; // 32 KiB: [16][64][16] BF16
constexpr uint32_t kPfFaP         = Q4_W_RING_ADDR + 0x80000u; //  8 KiB: [4][64][16] BF16

constexpr uint32_t kPfShH         = Q4_W_RING_ADDR + 0x48000u; // 64 KiB: [32][64][16] BF16 shared_gu H!

// Phase B (Expert-Batched MoE) L1 slots (BFP4 ring uses only 0..0x28000 = 160 KiB!)
constexpr uint32_t kPfMoeAcc      = Q4_W_RING_ADDR + 0x28000u; // 256 KiB: [4x1024] or [2x2048] FP32
constexpr uint32_t kPfExpH        = Q4_W_RING_ADDR + 0x68000u; // 256 KiB: wave H[sum_rg * 8 KiB] BF16 (sum_rg <= 32!)
constexpr uint32_t kPfExpHdrL1    = Q4_REDUCE_BUF_ADDR + 0x3C00u; //  1 KiB: cnt[256] + off[256]
constexpr uint32_t kPfExpIdxL1    = Q4_X_ACT_ADDR + 0x40000u;     // 64 KiB: tok[16384] + wt_bf16[16384]

struct alignas(16) Q4PfRoute {
    uint16_t exp_id[Q4_TOP_K]; // 16 B
    float exp_w[Q4_TOP_K];     // 32 B
    float shared_gate;         // 4 B
    uint32_t pad[3];           // 12 B -> 64 B total!
};

struct alignas(16) Q4PfExpHdr {
    uint16_t cnt[Q4_NUM_EXPERTS];                  // 512 B
    uint16_t off[Q4_NUM_EXPERTS];                  // 512 B
};
struct alignas(16) Q4PfExpIndex {
    uint16_t tok[Q4_PF_MAX_N * Q4_TOP_K];          // 32,768 B (at N=2048)
    uint16_t wt[Q4_PF_MAX_N * Q4_TOP_K];           // 32,768 B BF16 -> 65,536 B exact!
};

// Sub-stage cycle profiling accumulators for Q4_CMD_PREFILL (Core 0 -> cmd.sub_cycles[0..15]):
//  [0]=hc_ss+norm_pack, [1]=hc_mcast, [2]=hc_wdown+winj, [3]=hc_wup+sig+mcast
//  [4]=gdn_qkvz, [5]=gdn_conv+scatter+ab, [6]=gdn_prep+sfpu, [7]=gdn_norm+out
//  [8]=rtr_save_mixed, [9]=rtr_mvmul+sh_gu, [10]=rtr_topk+sh_dn
//  [11]=moe_idx, [12]=moe_gu_gather, [13]=moe_gu_gemm+silu, [14]=moe_dn_gemm+acc, [15]=moe_red+inj
static uint32_t g_pf_sub[16];

static inline uint32_t pf_workers_go_async(uint32_t mode) {
    volatile Q4Mailbox &m = mb();
    m.cmd = Q4_WCMD_PF_HELPER;
    m.vec_mode = mode;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    return seq;
}

static inline void pf_workers_wait(uint32_t seq) {
    volatile Q4Mailbox &m = mb();
    for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
        while (m.done[wrk] != seq) { FENCE(); }
    }
    FENCE();
}

// Pure L1-resident Multi-Tile GEMM (ZERO DRAM reads: w_l1_base holds n_strips contiguous strips of w_stride!)
[[gnu::noinline]] static void run_mvmul_mt_l1(uint32_t w_l1_base, uint32_t n_strips, uint32_t k_tiles,
                                              uint32_t w_stride, uint32_t wfmt, uint32_t rg,
                                              uint32_t x_act_addr, uint32_t out_base_l1) {
    if (n_strips == 0u) return;
    volatile Q4Mailbox &m = mb();
    setup_mvmul_cfg(wfmt, 16u);
    m.cmd = Q4_WCMD_MVMUL_MT;
    m.num_strips = n_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = 16u;
    m.w_ring_slots = n_strips;
    m.w_ring_stride = w_stride;
    m.out_base_l1 = out_base_l1;
    m.out_stride = 512u;
    m.x_act_addr = x_act_addr;
    m.vec_src0 = 0u;
    m.w_base_l1 = w_l1_base;
    m.num_sub = rg;
    m.x_sub_stride = rg;
    m.vec_mode = 2u;
    m.pack_l1_acc = 0u;
    m.w_ready = n_strips;
    m.w_free = 0u;
    m.out_ready = 0u;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) { FENCE(); }
    }
    g_mvmul_cfg_key = 0xFFFFFFFFu;
    FENCE();
}

static inline void pf_sfpu_sigmul_chunked(uint32_t sig_l1, uint32_t mul_l1, uint32_t out_l1, uint32_t total_blk) {
    if (total_blk > 0u) run_sfpu_sigmul(sig_l1, mul_l1, out_l1, total_blk);
}

static inline void pf_inject_hc(uint32_t M_sc, uint32_t R_sc, uint32_t sh_g_l1 = 0u, uint32_t ss_out_l1 = 0u,
                                uint32_t x_hc_l1 = kPfXHc, uint32_t inj_l1 = kPfInj, uint32_t y_loc_l1 = Q4_LOCAL_OUT_ADDR) {
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    if (M_sc == 64u && R_sc == 64u) {
        // Fast HW SFPU_INJECT_HC (mode 16): broadcast inj[64][4] -> W_RING+0, SFPU x_hc += y*ig (+ optional ss)!
        {
            volatile Q4Mailbox &m = mb();
            m.w_base_l1 = inj_l1;
            m.vec_src1 = sh_g_l1;
            m.out_base_l1 = Q4_W_RING_ADDR;
            m.num_rows = 0u;
            pf_workers_wait(pf_workers_go_async(10u));
        }
        run_sfpu_sigmul(y_loc_l1, Q4_W_RING_ADDR, x_hc_l1, 16u, 16u,
                        ds_n | ((ss_out_l1 != 0u) ? 4u : 0u), Q4_W_RING_ADDR + 0x4000u);
        if (ss_out_l1 != 0u) {
            const auto *ss_tmp = (const float *)(Q4_W_RING_ADDR + 0x4000u);
            auto *tx_ss = (float *)ss_out_l1;
            for (uint32_t r = 0u; r < 64u; ++r) {
                tx_ss[r * 4u + 0u] = ss_tmp[(0u * 64u + r) * 16u];
                tx_ss[r * 4u + 1u] = ss_tmp[(1u * 64u + r) * 16u];
                tx_ss[r * 4u + 2u] = ss_tmp[(2u * 64u + r) * 16u];
                tx_ss[r * 4u + 3u] = ss_tmp[(3u * 64u + r) * 16u];
            }
            FENCE();
        }
        return;
    }
    volatile Q4Mailbox &m = mb();
    m.x_act_addr = y_loc_l1;
    m.w_base_l1 = inj_l1;
    m.out_base_l1 = x_hc_l1;
    m.vec_src1 = sh_g_l1;
    m.vec_out = ss_out_l1;
    m.num_strips = ds_n;
    m.num_sub = M_sc;
    m.num_rows = R_sc;
    pf_workers_wait(pf_workers_go_async(10u)); // PF_INJECT_HC (4 workers, 1 stream/worker + optional fused ss!)
}

// Prefill Hyper-Connection (M_sc <= 64, rg <= 8 = FULL 64-row MVMUL_MT!):
//   Input:  kPfXHc ([ds_n][4][64][16] FP32); if ss_ready, Q4_AUX_L1_ADDR+0x5000 already holds tx_ss!
//   Output: Q4_X_ACT_ADDR ([128][R_sc][16] BF16, <= 256 KiB) + kPfInj ([M_sc][4] FP32)
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_hc(uint32_t norm_dram, uint32_t w_down_dram,
                                                             uint32_t w_up_dram, uint32_t w_inj_dram,
                                                             bool use_combine, uint32_t M_sc, uint32_t rg,
                                                             bool ss_ready = false,
                                                             uint32_t hc_fmt = Q4_WFMT_BFP8) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t R_sc = rg * 8u;
    const uint32_t x_tile_b = rg * 256u; // <= 2,048 B
    const uint32_t s_bytes = R_sc * 64u; // <= 4,096 B
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    const uint32_t hc_s0 = ds0 * 4u;
    const uint32_t hc_n = ds_n * 4u;
    const uint32_t th0 = wall_clock();

    // 1. SFPU Group RMSNorm sum-of-squares (all 4*ds_n strips in ONE Dst!) -> 2-level bank-tree reduce into kPfInvRms
    //    norm_dram read is launched BEFORE SFPU and waited AFTER sync_chip_bank_reduce so it overlaps the entire tree!
    const uint32_t red_bytes = M_sc * 16u; // <= 1,024 B
    constexpr uint32_t kPfHcBsum = Q4_X_ACT_ADDR + 0x4C000u; // 8 * 1,024 B = 8 KiB (0x4C000..0x4E000)
    uint32_t rd_n = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(c.dram_noc0, norm_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x0000u, hc_n * 64u, 8u, bank & 3u, rd_n);
    if (!ss_ready) {
        run_sfpu_sigmul(kPfXHc, kPfXHc, Q4_W_RING_ADDR, R_sc >> 2, 6u, ds_n);
        const auto *ss_out = (const float *)Q4_W_RING_ADDR;
        auto *tx_ss = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
        for (uint32_t r = 0u; r < M_sc; ++r) {
            tx_ss[r * 4u + 0u] = ss_out[(0u * R_sc + r) * 16u];
            tx_ss[r * 4u + 1u] = ss_out[(1u * R_sc + r) * 16u];
            tx_ss[r * 4u + 2u] = ss_out[(2u * R_sc + r) * 16u];
            tx_ss[r * 4u + 3u] = ss_out[(3u * R_sc + r) * 16u];
        }
        FENCE();
    }
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[bank], Q4_REDUCE_BUF_ADDR + c.bank_sub * 1024u, Q4_AUX_L1_ADDR + 0x5000u, red_bytes);
    }
    sync_chip_bank_reduce([&]() {
        const uint32_t bsum_l1 = kPfHcBsum + bank * 1024u;
        volatile Q4Mailbox &m = mb();
        m.w_ring_slots = 0u;
        m.x_act_addr = Q4_AUX_L1_ADDR + 0x5000u;
        m.w_base_l1 = Q4_REDUCE_BUF_ADDR;
        m.out_base_l1 = bsum_l1;
        m.num_strips = c.bank_workers;
        m.num_sub = M_sc;
        pf_workers_wait(pf_workers_go_async(11u)); // PF_HC_REDUCE sub=0
        if (rank > 0u) {
            noc0_write_posted(c.core0_noc0, bsum_l1, bsum_l1, red_bytes);
        }
    }, [&]() {
        const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
        volatile Q4Mailbox &m = mb();
        m.w_ring_slots = 1u;
        m.x_act_addr = kPfHcBsum;
        m.out_base_l1 = kPfInvRms;
        m.num_strips = nb;
        m.num_sub = M_sc;
        pf_workers_wait(pf_workers_go_async(11u)); // PF_HC_REDUCE sub=1
        noc0_mcast_all(kPfInvRms, kPfInvRms, red_bytes);
    });
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_n) < 0) {}
    while (!noc_id_idle(kNoc0, 8u)) {}
    FENCE();

    // 2. Compute ALL 4 streams hn_f32 + kPfBf16_4St in parallel on 4 workers, then stream-by-stream mcast (256 KiB) + w_down + 4-core split-K w_inj!
    constexpr uint32_t kPfLowGather = Q4_X_ACT_ADDR + 0x40000u; // 16 * 2 KiB = 32 KiB (0x40000..0x48000)
    constexpr uint32_t kPfInjPart   = Q4_X_ACT_ADDR + 0x48000u; //  4 * 1 KiB =  4 KiB (0x48000..0x49000)
    constexpr uint32_t kPfDownFlag  = Q4_SYNC_ARR_ADDR + 0x0400u;
    {
        volatile Q4Mailbox &m = mb();
        m.w_ring_slots = 0u;
        m.vec_src0 = kPfInvRms;
        m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0000u;
        m.out_base_l1 = Q4_W_RING_ADDR;
        m.num_strips = ds_n;
        m.num_sub = M_sc;
        m.num_rows = R_sc;
        pf_workers_wait(pf_workers_go_async(1u)); // PF_HC_BCAST_PREP (u32 ir_bcast + w_quad!)
        run_sfpu_sigmul(kPfXHc, kPfHn, kPfBf16_4St, R_sc >> 2, 5u, ds_n, Q4_W_RING_ADDR); // SFPU_HC_NORM_PACK!
    }
    const uint32_t th_mc0 = wall_clock();
    if (rank == 0u) g_pf_sub[0] += (th_mc0 - th0);

    // 3. 4-Root Simultaneous Dual-NOC Gather (rank 96..99) + Double-Buffered Overlapped Mcast + w_down/w_inj!
    const uint32_t x_bytes = Q4_DIM_STRIPS * x_tile_b;
    auto run_hc_stream = [&](uint32_t st, uint32_t x_buf) {
        const uint32_t lep = ++g_local_ep;
        if (c.bank_sub < 2u) {
            const uint32_t s = c.bank_sub;
            const uint32_t kChunk128 = 128u * wfmt_tb(hc_fmt);
            const uint32_t wd_sb = Q4_HC_DIM * wfmt_mul(hc_fmt);
            run_mvmul_mt_range(c.dram_noc0, w_down_dram + s * wd_sb + st * kChunk128,
                               0u, 1u, 128u, kChunk128, hc_fmt, rg, x_buf,
                               Q4_AUX_L1_ADDR + 0x1000u, (st > 0u) ? 1u : 0u);
        } else if (use_combine && bank == st && c.bank_sub >= 8u && c.bank_sub < 12u) {
            const uint32_t kc = c.bank_sub - 8u;
            constexpr uint32_t kInjChunk32 = 32u * 512u;
            run_mvmul_mt_range(c.dram_noc0, w_inj_dram + kc * kInjChunk32, 0u, 1u, 32u, kInjChunk32,
                               Q4_WFMT_BF16_T, rg, x_buf + kc * 32u * x_tile_b, Q4_LOCAL_OUT_ADDR);
            if (kc > 0u) {
                const uint32_t ldr_c = c.all_coords[8u * 8u + bank];
                noc0_write_sync(ldr_c, kPfInjLocal + kc * s_bytes, Q4_LOCAL_OUT_ADDR, M_sc * 64u);
                auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5400u);
                fl[0] = lep; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
                FENCE();
                noc0_write_sync(ldr_c, kPfDownFlag + kc * 16u, Q4_AUX_L1_ADDR + 0x5400u, 16u);
            } else {
                for (uint32_t kci = 1u; kci < 4u; ++kci) {
                    volatile uint32_t *arr = (volatile uint32_t *)(kPfDownFlag + kci * 16u);
                    while (*arr < lep) { FENCE(); }
                }
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 4u;
                    m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                    m.w_base_l1 = kPfInjLocal;
                    m.w_ring_stride = s_bytes;
                    m.out_base_l1 = Q4_AUX_L1_ADDR + 0x2000u;
                    m.num_sub = M_sc;
                    pf_workers_wait(pf_workers_go_async(11u)); // PF_HC_REDUCE sub=4 (4 cols in 4 workers!)
                }
                noc0_write_sync(c.core0_noc0, kPfInjPart + bank * 1024u, Q4_AUX_L1_ADDR + 0x2000u, red_bytes);
            }
        }
    };

    if (c.num_cores >= 100u && x_bytes >= 32768u) {
        constexpr uint32_t kEp0A = Q4_SYNC_GO_ADDR + 896u;
        constexpr uint32_t kEp1A = Q4_SYNC_GO_ADDR + 912u;
        constexpr uint32_t kEp0B = Q4_SYNC_GO_ADDR + 928u;
        constexpr uint32_t kEp1B = Q4_SYNC_GO_ADDR + 944u;
        const uint32_t tm0 = wall_clock();
        uint32_t wr1_g = PHYS_RD32(kNoc1WrAck);
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t global_ds = (ds0 + i) * 8u + bank;
            const uint32_t dst_off = Q4_W_RING_ADDR + global_ds * x_tile_b;
            noc0_write_nb(c.all_coords[96u], dst_off, kPfBf16_4St + (0u * ds_n + i) * x_tile_b, x_tile_b);
            noc1_write_l1_nb(c.all_coords[97u], dst_off, kPfBf16_4St + (1u * ds_n + i) * x_tile_b, x_tile_b, wr1_g);
            noc0_write_nb(c.all_coords[98u], dst_off, kPfBf16_4St + (2u * ds_n + i) * x_tile_b, x_tile_b);
            noc1_write_l1_nb(c.all_coords[99u], dst_off, kPfBf16_4St + (3u * ds_n + i) * x_tile_b, x_tile_b, wr1_g);
        }
        noc0_wait_writes();
        noc1_wait_writes(wr1_g);
        sync_chip();
        const uint32_t tw0 = wall_clock();
        if (rank == 0u) g_pf_sub[1] += (tw0 - tm0);

        const uint32_t ep_a = ++g_hc_mc_ep;
        const uint32_t ep_b = ++g_hc_mc_ep;
        // Round 0: ONLY rank 96 mcasts st=0 -> buf0 (never overlap 2 VC-4 mcasts on torus!)
        if (rank == 96u) {
            noc_mcast_dual_ep(Q4_X_ACT_ADDR, Q4_W_RING_ADDR, x_bytes, kEp0A, kEp1A, ep_a);
        } else {
            while (*(volatile uint32_t *)kEp0A < ep_a || *(volatile uint32_t *)kEp1A < ep_a) { FENCE(); }
            FENCE();
        }
        sync_chip();

        // Round 1: rank 97 mcasts st=1 -> buf1 OVERLAPPED with compute st=0 on buf0!
        if (rank == 97u) {
            ++g_local_ep;
            noc_mcast_dual_ep(kPfHcX2, Q4_W_RING_ADDR, x_bytes, kEp0B, kEp1B, ep_a);
        } else {
            run_hc_stream(0u, Q4_X_ACT_ADDR);
            while (*(volatile uint32_t *)kEp0B < ep_a || *(volatile uint32_t *)kEp1B < ep_a) { FENCE(); }
            FENCE();
        }
        sync_chip();

        // Round 2: rank 98 mcasts st=2 -> buf0 OVERLAPPED with compute st=1 on buf1!
        if (rank == 98u) {
            ++g_local_ep;
            noc_mcast_dual_ep(Q4_X_ACT_ADDR, Q4_W_RING_ADDR, x_bytes, kEp0A, kEp1A, ep_b);
        } else {
            run_hc_stream(1u, kPfHcX2);
            while (*(volatile uint32_t *)kEp0A < ep_b || *(volatile uint32_t *)kEp1A < ep_b) { FENCE(); }
            FENCE();
        }
        sync_chip();

        // Round 3: rank 99 mcasts st=3 -> buf1 OVERLAPPED with compute st=2 on buf0!
        if (rank == 99u) {
            ++g_local_ep;
            noc_mcast_dual_ep(kPfHcX2, Q4_W_RING_ADDR, x_bytes, kEp0B, kEp1B, ep_b);
        } else {
            run_hc_stream(2u, Q4_X_ACT_ADDR);
            while (*(volatile uint32_t *)kEp0B < ep_b || *(volatile uint32_t *)kEp1B < ep_b) { FENCE(); }
            FENCE();
        }
        sync_chip();

        // Round 4: compute st=3 on buf1 (flows directly into sync_chip_then_root below!)
        run_hc_stream(3u, kPfHcX2);
        if (rank == 0u) g_pf_sub[2] += (wall_clock() - tw0);
    } else {
        for (uint32_t st = 0u; st < 4u; ++st) {
            const uint32_t tm0 = wall_clock();
            const uint32_t st_src = kPfBf16_4St + st * ds_n * x_tile_b;
            for (uint32_t i = 0u; i < ds_n; ++i) {
                const uint32_t global_ds = (ds0 + i) * 8u + bank;
                noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + global_ds * x_tile_b, st_src + i * x_tile_b, x_tile_b);
            }
            noc0_wait_writes();
            sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, x_bytes);
            const uint32_t tw0 = wall_clock();
            if (rank == 0u) g_pf_sub[1] += (tw0 - tm0);
            run_hc_stream(st, Q4_X_ACT_ADDR);
            sync_chip();
            if (rank == 0u) g_pf_sub[2] += (wall_clock() - tw0);
        }
    }
    const uint32_t th_up0 = wall_clock();

    if (c.bank_sub < 2u) {
        const uint32_t g = c.bank_sub * 8u + bank;
        FENCE();
        run_sfpu_sigmul(Q4_AUX_L1_ADDR + 0x1000u, Q4_AUX_L1_ADDR + 0x1000u, Q4_AUX_L1_ADDR + 0x2000u, R_sc >> 2, 4u);
        if (M_sc < R_sc) {
            auto *z = (uint32_t *)(Q4_AUX_L1_ADDR + 0x2000u + M_sc * 32u);
            const uint32_t nzw = (R_sc - M_sc) * 8u;
            for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
            FENCE();
        }
        noc0_write_sync(c.core0_noc0, kPfLowGather + g * x_tile_b, Q4_AUX_L1_ADDR + 0x2000u, x_tile_b);
    }
    sync_chip_then_root([&]() {
        noc0_mcast_all(kPfLowGather, kPfLowGather, Q4_HC_LOW_STRIPS * x_tile_b);
        if (use_combine) {
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 2u;
            m.x_act_addr = kPfInjPart;
            m.out_base_l1 = kPfInj;
            m.num_strips = 4u;
            m.num_sub = M_sc;
            pf_workers_wait(pf_workers_go_async(11u)); // PF_HC_REDUCE sub=2 (4 banks!)
            noc0_mcast_all(kPfInj, kPfInj, red_bytes);
        }
    });
    (void)th0;

    // 4. w_up via MVMUL_MT + FUSED SFPU sigmoid(w_up)*hn + 0.25*sum4 + HW BF16 PACR -> Q4_X_ACT_ADDR mcast!
    run_mvmul_mt_range(c.dram_noc0, w_up_dram, hc_s0, hc_s0 + hc_n, Q4_HC_LOWRANK >> 4, Q4_HC_LOWRANK * wfmt_mul(hc_fmt),
                       hc_fmt, rg, kPfLowGather, Q4_LOCAL_OUT_ADDR);
    FENCE();
    run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kPfHn, Q4_AUX_L1_ADDR + 0x2000u, R_sc >> 2, 1u, ds_n);
    if ((bank & 1u) == 0u) {
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t global_ds = (ds0 + i) * 8u + bank;
            noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + global_ds * x_tile_b,
                          Q4_AUX_L1_ADDR + 0x2000u + i * x_tile_b, x_tile_b);
        }
        noc0_wait_writes();
    } else {
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t global_ds = (ds0 + i) * 8u + bank;
            noc1_write_l1_nb(c.core0_noc0, Q4_X_ACT_ADDR + global_ds * x_tile_b,
                             Q4_AUX_L1_ADDR + 0x2000u + i * x_tile_b, x_tile_b, wr1);
        }
        noc1_wait_writes(wr1);
    }
    sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DIM_STRIPS * x_tile_b);
    if (rank == 0u) g_pf_sub[3] += (wall_clock() - th_up0);
}

// Prefill / B32 Layer 1 PLE (M_sc <= 64, rg <= 8): L1-resident or per-slot dilation-3 conv1d!
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_ple(const volatile Q4LayerDesc &L, uint32_t sc,
                                                              uint32_t M_sc, uint32_t rg, bool is_first, bool is_last,
                                                              const uint32_t *slot_ids = nullptr, bool save_rb = false) {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t R_sc = rg * 8u;
    const uint32_t x_tile_b = rg * 256u;
    const uint32_t red_bytes = M_sc * 16u;
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    const uint32_t hc_s0 = ds0 * 4u;
    const uint32_t hc_n = ds_n * 4u;

    // 1. Load PLE embedding [M_sc][2048] FP32 from ch0 Q4_PF_PLE_BASE -> BF16 Q4_X_ACT_ADDR (all 120 cores in parallel!)
    {
        auto *tmp = (float *)Q4_AUX_L1_ADDR;
        auto *txp = (uint16_t *)(Q4_AUX_L1_ADDR + 0x0400u);
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t g = (ds0 + i) * 8u + bank;
            uint16_t *dst_i = txp + i * (x_tile_b >> 1);
            const uint32_t ple_src_base = slot_ids ? Q4_DSCR_PLE_IN : Q4_PF_PLE_BASE;
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const uint32_t tok = slot_ids ? r : (sc * Q4_PF_SUB_N + r);
                noc0_read_fast(ch0, c.scratch_dram_addr + ple_src_base + (tok * Q4_DIM + g * 16u) * 4u,
                               Q4_AUX_L1_ADDR, 64u);
                uint16_t *tr = dst_i + r * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) tr[k] = gl_rv::f32_to_bf16(tmp[k]);
            }
            for (uint32_t r = M_sc; r < R_sc; ++r) {
                auto *tr32 = (uint32_t *)(dst_i + r * 16u);
                for (uint32_t k = 0u; k < 8u; ++k) tr32[k] = 0u;
            }
            FENCE();
            noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + g * x_tile_b,
                          Q4_AUX_L1_ADDR + 0x0400u + i * x_tile_b, x_tile_b);
        }
        noc0_wait_writes();
        sync_chip_then_root([&]() {
            noc0_mcast_all(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DIM_STRIPS * x_tile_b);
        });
    }

    // 2. key_proj -> kPfHn (<= 16 KiB) & val_proj -> kPfFaOAcc (<= 4 KiB) via MVMUL_MT!
    run_mvmul_mt_range(c.dram_noc0, L.ple_key_dram, hc_s0, hc_s0 + hc_n, Q4_DIM >> 4, Q4_DIM * 17u,
                       Q4_WFMT_BFP8, rg, Q4_X_ACT_ADDR, kPfHn);
    run_mvmul_mt_range(c.dram_noc0, L.ple_val_dram, ds0, ds1, Q4_DIM >> 4, Q4_DIM * 17u,
                       Q4_WFMT_BFP8, rg, Q4_X_ACT_ADDR, kPfFaOAcc);

    auto *x_hc = (float *)kPfXHc;
    const auto *key_f = (const float *)kPfHn;
    const auto *val_f = (const float *)kPfFaOAcc;

    // 3. Group RMSNorm on key and query (x_hc)
    float ss_k[Q4_PF_SUB_N][4]{}, ss_q[Q4_PF_SUB_N][4]{};
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            const uint32_t idx = i * 4u + st;
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const float *kp = key_f + (idx * R_sc + r) * 16u;
                const float *qp = x_hc + (idx * Q4_PF_SUB_N + r) * 16u;
                float sk = 0.0f, sq = 0.0f;
                for (uint32_t k = 0u; k < 16u; ++k) { sk += kp[k] * kp[k]; sq += qp[k] * qp[k]; }
                ss_k[r][st] += sk;
                ss_q[r][st] += sq;
            }
        }
    }
    auto *tx = (float *)(Q4_AUX_L1_ADDR + 0x4000u);
    for (uint32_t r = 0u; r < M_sc; ++r) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            tx[r * 8u + st] = ss_k[r][st];
            tx[r * 8u + 4u + st] = ss_q[r][st];
        }
    }
    FENCE();
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[bank], Q4_X_ACT_ADDR + 0x40000u + c.bank_sub * 2048u, Q4_AUX_L1_ADDR + 0x4000u, M_sc * 32u);
    }
    sync_chip_bank_reduce([&]() {
        auto *bsum = (float *)(Q4_X_ACT_ADDR + 0x48000u + bank * 2048u);
        const uint32_t bw = c.bank_workers;
        for (uint32_t r = 0u; r < M_sc; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tk = ss_k[r][st], tq = ss_q[r][st];
                for (uint32_t sub = 1u; sub < bw; ++sub) {
                    const auto *p = (const float *)(Q4_X_ACT_ADDR + 0x40000u + sub * 2048u);
                    tk += p[r * 8u + st];
                    tq += p[r * 8u + 4u + st];
                }
                bsum[r * 8u + st] = tk;
                bsum[r * 8u + 4u + st] = tq;
            }
        }
        FENCE();
        if (rank > 0u) {
            noc0_write_posted(c.core0_noc0, Q4_X_ACT_ADDR + 0x48000u + bank * 2048u,
                              Q4_X_ACT_ADDR + 0x48000u + bank * 2048u, M_sc * 32u);
        }
    }, [&]() {
        auto *irk = (float *)kPfIrk;
        auto *irq = (float *)kPfIrq;
        const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
        for (uint32_t r = 0u; r < M_sc; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tk = 0.0f, tq = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const auto *p = (const float *)(Q4_X_ACT_ADDR + 0x48000u + b * 2048u);
                    tk += p[r * 8u + st];
                    tq += p[r * 8u + 4u + st];
                }
                irk[r * 4u + st] = gl_rv::fast_rsqrt(tk * kInvDim + kRmsEps);
                irq[r * 4u + st] = gl_rv::fast_rsqrt(tq * kInvDim + kRmsEps);
            }
        }
        FENCE();
        noc0_mcast_all(kPfIrk, kPfIrk, red_bytes);
        noc0_mcast_all(kPfIrq, kPfIrq, red_bytes);
    });

    // 4. dot(key_n, qry_n) -> signed_sqrt -> sigmoid gate
    const auto *irk = (const float *)kPfIrk;
    const auto *irq = (const float *)kPfIrq;
    auto *nk_all = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
    auto *nq_all = (float *)(Q4_AUX_L1_ADDR + 0x0200u);
    noc0_read_fast(c.dram_noc0, L.ple_norm_key_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x0000u, hc_n * 64u);
    noc0_read_fast(c.dram_noc0, L.ple_norm_qry_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x0200u, hc_n * 64u);
    float dot_kq[Q4_PF_SUB_N][4]{};
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            const uint32_t idx = i * 4u + st;
            const float *nkb = nk_all + idx * 16u;
            const float *nqb = nq_all + idx * 16u;
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const float *kp = key_f + (idx * R_sc + r) * 16u;
                const float *qp = x_hc + (idx * Q4_PF_SUB_N + r) * 16u;
                const float fk = irk[r * 4u + st], fq = irq[r * 4u + st];
                float d = 0.0f;
                for (uint32_t k = 0u; k < 16u; ++k) d += (kp[k] * fk * nkb[k]) * (qp[k] * fq * nqb[k]);
                dot_kq[r][st] += d;
            }
        }
    }
    for (uint32_t r = 0u; r < M_sc; ++r) {
        for (uint32_t st = 0u; st < 4u; ++st) tx[r * 4u + st] = dot_kq[r][st];
    }
    FENCE();
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[bank], Q4_REDUCE_BUF_ADDR + c.bank_sub * 1024u, Q4_AUX_L1_ADDR + 0x4000u, red_bytes);
    }
    sync_chip_bank_reduce([&]() {
        auto *bsum = (float *)(Q4_X_ACT_ADDR + 0x4C000u + bank * 1024u);
        const uint32_t bw = c.bank_workers;
        for (uint32_t r = 0u; r < M_sc; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tot = dot_kq[r][st];
                for (uint32_t sub = 1u; sub < bw; ++sub) {
                    tot += ((const float *)(Q4_REDUCE_BUF_ADDR + sub * 1024u))[r * 4u + st];
                }
                bsum[r * 4u + st] = tot;
            }
        }
        FENCE();
        if (rank > 0u) {
            noc0_write_posted(c.core0_noc0, Q4_X_ACT_ADDR + 0x4C000u + bank * 1024u,
                              Q4_X_ACT_ADDR + 0x4C000u + bank * 1024u, red_bytes);
        }
    }, [&]() {
        auto *sg = (float *)kPfIrk;
        const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
        for (uint32_t r = 0u; r < M_sc; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tot = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) tot += ((const float *)(Q4_X_ACT_ADDR + 0x4C000u + b * 1024u))[r * 4u + st];
                const float g = tot * kInvSqrt2048;
                const float ag = (g < 0.0f) ? -g : g;
                const float cl = (ag < 1e-6f) ? 1e-6f : ag;
                const float ssq = (g < 0.0f) ? -fast_sqrt_pos(cl) : fast_sqrt_pos(cl);
                sg[r * 4u + st] = gl_rv::fast_sigmoid(ssq);
            }
        }
        FENCE();
        noc0_mcast_all(kPfIrk, kPfIrk, red_bytes);
    });

    // 5. gv = sg * val -> Group RMSNorm (norm_conv) -> L1-resident dilation-3 conv1d -> x_hc += gv + silu(conv)!
    const auto *sg = (const float *)kPfIrk;
    auto *gv_buf = (float *)kPfHn; // reuse 32 KiB!
    float ss_gv[Q4_PF_SUB_N][4]{};
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            const uint32_t idx = i * 4u + st;
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const float s = sg[r * 4u + st];
                const float *vp = val_f + (i * R_sc + r) * 16u;
                float *gp = gv_buf + (idx * Q4_PF_SUB_N + r) * 16u;
                float ss = 0.0f;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float v = s * vp[k];
                    gp[k] = v;
                    ss += v * v;
                }
                ss_gv[r][st] += ss;
            }
        }
    }
    for (uint32_t r = 0u; r < M_sc; ++r) {
        for (uint32_t st = 0u; st < 4u; ++st) tx[r * 4u + st] = ss_gv[r][st];
    }
    FENCE();
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[bank], Q4_REDUCE_BUF_ADDR + c.bank_sub * 1024u, Q4_AUX_L1_ADDR + 0x4000u, red_bytes);
    }
    sync_chip_bank_reduce([&]() {
        auto *bsum = (float *)(Q4_X_ACT_ADDR + 0x4C000u + bank * 1024u);
        const uint32_t bw = c.bank_workers;
        for (uint32_t r = 0u; r < M_sc; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tot = ss_gv[r][st];
                for (uint32_t sub = 1u; sub < bw; ++sub) {
                    tot += ((const float *)(Q4_REDUCE_BUF_ADDR + sub * 1024u))[r * 4u + st];
                }
                bsum[r * 4u + st] = tot;
            }
        }
        FENCE();
        if (rank > 0u) {
            noc0_write_posted(c.core0_noc0, Q4_X_ACT_ADDR + 0x4C000u + bank * 1024u,
                              Q4_X_ACT_ADDR + 0x4C000u + bank * 1024u, red_bytes);
        }
    }, [&]() {
        auto *irg = (float *)kPfIrk;
        const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
        for (uint32_t r = 0u; r < M_sc; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tot = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) tot += ((const float *)(Q4_X_ACT_ADDR + 0x4C000u + b * 1024u))[r * 4u + st];
                irg[r * 4u + st] = gl_rv::fast_rsqrt(tot * kInvDim + kRmsEps);
            }
        }
        FENCE();
        noc0_mcast_all(kPfIrk, kPfIrk, red_bytes);
    });

    const auto *irg = (const float *)kPfIrk;
    auto *nc_all = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
    auto *cw_all = (float *)(Q4_AUX_L1_ADDR + 0x0200u);
    noc0_read_fast(c.dram_noc0, L.ple_norm_conv_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x0000u, hc_n * 64u);
    noc0_read_fast(c.dram_noc0, L.ple_conv1d_dram + hc_s0 * 256u, Q4_AUX_L1_ADDR + 0x0200u, hc_n * 256u);
    if (slot_ids) {
        auto *hist_all = (float *)(Q4_AUX_L1_ADDR + 0x0C00u);
        for (uint32_t r = 0u; r < M_sc; ++r) {
            const uint32_t sl = slot_ids[r];
            const uint32_t sb = c.ple_conv_base + sl * Q4_PLE_CONV_BANK + hc_s0 * 576u;
            noc0_read_fast(c.dram_noc0, sb, Q4_AUX_L1_ADDR + 0x0C00u, hc_n * 576u);
            for (uint32_t i = 0u; i < ds_n; ++i) {
                for (uint32_t st = 0u; st < 4u; ++st) {
                    const uint32_t idx = i * 4u + st;
                    const float *ncb = nc_all + idx * 16u;
                    const float *cwb = cw_all + idx * 64u;
                    float *hb = hist_all + idx * (Q4_PLE_CONV_HIST * 16u);
                    const float *gp = gv_buf + (idx * Q4_PF_SUB_N + r) * 16u;
                    float *xp = x_hc + (idx * Q4_PF_SUB_N + r) * 16u;
                    const float inv = irg[r * 4u + st];
                    float new_gvn[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float gvn = gp[k] * inv * ncb[k];
                        new_gvn[k] = gvn;
                        const float *wk = cwb + k * 4u;
                        const float cv = (wk[0] * hb[0u * 16u + k] + wk[1] * hb[3u * 16u + k]) +
                                         (wk[2] * hb[6u * 16u + k] + wk[3] * gvn);
                        xp[k] += gp[k] + fast_silu_bf16(cv);
                    }
                    for (uint32_t h = 0u; h < Q4_PLE_CONV_HIST - 1u; ++h) {
                        for (uint32_t k = 0u; k < 16u; ++k) hb[h * 16u + k] = hb[(h + 1u) * 16u + k];
                    }
                    for (uint32_t k = 0u; k < 16u; ++k) hb[8u * 16u + k] = new_gvn[k];
                }
            }
            FENCE();
            noc1_write_sync(c.dram_noc1, sb, Q4_AUX_L1_ADDR + 0x0C00u, hc_n * 576u, bank & 3u);
            if (save_rb) {
                const uint32_t rb = c.ple_rb_conv_base + r * Q4_PLE_CONV_BANK + hc_s0 * 576u;
                noc1_write_sync(c.dram_noc1, rb, Q4_AUX_L1_ADDR + 0x0C00u, hc_n * 576u, bank & 3u);
            }
        }
        sync_chip();
        return;
    }
    auto *hist_all = (float *)kPfPleConvHist;
    const uint32_t slot = cmd.slot_id[0];
    const uint32_t slot_base = c.ple_conv_base + slot * Q4_PLE_CONV_BANK + hc_s0 * 576u;
    if (is_first) {
        noc0_read_fast(c.dram_noc0, slot_base, kPfPleConvHist, hc_n * 576u);
    }
    // Register-hoisted k-outer dilation-3 conv1d (eliminates 64x redundant L1 history shifts per strip!)
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            const uint32_t idx = i * 4u + st;
            const float *ncb = nc_all + idx * 16u;
            const float *cwb = cw_all + idx * 64u;
            float *hb = hist_all + idx * (Q4_PLE_CONV_HIST * 16u);
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float nck = ncb[k];
                const float *wk = cwb + k * 4u;
                const float w0 = wk[0], w1 = wk[1], w2 = wk[2], w3 = wk[3];
                float h0 = hb[0u * 16u + k], h1 = hb[1u * 16u + k], h2 = hb[2u * 16u + k];
                float h3 = hb[3u * 16u + k], h4 = hb[4u * 16u + k], h5 = hb[5u * 16u + k];
                float h6 = hb[6u * 16u + k], h7 = hb[7u * 16u + k], h8 = hb[8u * 16u + k];
                for (uint32_t r = 0u; r < M_sc; ++r) {
                    const float gp = gv_buf[(idx * Q4_PF_SUB_N + r) * 16u + k];
                    const float gvn = gp * irg[r * 4u + st] * nck;
                    const float cv = (w0 * h0 + w1 * h3) + (w2 * h6 + w3 * gvn);
                    x_hc[(idx * Q4_PF_SUB_N + r) * 16u + k] += gp + fast_silu_bf16(cv);
                    h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = gvn;
                }
                hb[0u * 16u + k] = h0; hb[1u * 16u + k] = h1; hb[2u * 16u + k] = h2;
                hb[3u * 16u + k] = h3; hb[4u * 16u + k] = h4; hb[5u * 16u + k] = h5;
                hb[6u * 16u + k] = h6; hb[7u * 16u + k] = h7; hb[8u * 16u + k] = h8;
            }
        }
    }
    if (is_last) {
        FENCE();
        noc1_write_sync(c.dram_noc1, slot_base, kPfPleConvHist, hc_n * 576u, bank & 3u);
    }
}

// Prefill Gated DeltaNet (M_sc <= 32, rg <= 4):
//   L1-resident S[vn][128] & conv hist across ALL sub-chunks of layer L (1 DRAM read + 1 write per N tokens!)
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_gdn(const volatile Q4LayerDesc &L, uint32_t M_sc,
                                                              uint32_t rg, bool is_first, bool is_last) {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t R_sc = rg * 8u;
    const uint32_t x_tile_b = rg * 256u;
    const uint32_t s_bytes = R_sc * 64u;
    const uint32_t slot = cmd.slot_id[0];

    // 1. Merged qkvz [12288, 2048] via MVMUL_MT (<= 7 strips/core * 2 KiB = 14 KiB in Q4_LOCAL_OUT_ADDR!)
    const uint32_t tg0 = wall_clock();
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(Q4_GDN_QKVZ_SPB, s0, s1);
    run_mvmul_mt_range(c.dram_noc0, L.mix_proj_dram, s0, s1, Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.mix_proj_fmt),
                       L.mix_proj_fmt, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR);
    const uint32_t tg1 = wall_clock();
    if (rank == 0u) g_pf_sub[4] += (tg1 - tg0);

    // 2a. Causal conv1d (k=4, 4 workers -O3 -> strip-major!) + SFPU SiLU + contiguous L1-to-L1 scatter q,k,v,z!
    const uint32_t qkv_s1 = (s1 < 64u) ? s1 : 64u;
    const uint32_t n_qkv = (s0 < qkv_s1) ? (qkv_s1 - s0) : 0u;
    const uint32_t r_mid = (M_sc > 1u) ? ((M_sc + 1u) >> 1) : 1u;
    if (n_qkv > 0u) {
        const uint32_t c_base =
            c.gdn_conv_base + slot * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
        {
            uint32_t rd_cv = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0, L.mix_aux1_dram + s0 * 256u, Q4_AUX_L1_ADDR + 0x0000u, n_qkv * 256u, 8u, bank & 3u, rd_cv);
            if (is_first) {
                noc0_read_chunked(c.dram_noc0, c_base, kPfGdnConvHist, n_qkv * 192u, 8u, bank & 3u, rd_cv);
            }
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_cv) < 0) {}
            while (!noc_id_idle(kNoc0, 8u)) {}
            FENCE();
        }
        {
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 0u;
            m.x_act_addr = Q4_LOCAL_OUT_ADDR;
            m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0000u;
            m.out_base_l1 = kPfGdnCo;
            m.vec_src0 = kPfGdnConvHist;
            m.num_strips = n_qkv;
            m.num_sub = M_sc;
            m.num_rows = R_sc;
            pf_workers_wait(pf_workers_go_async(13u)); // PF_GDN_CONV1D (4 workers -> strip-major kPfGdnCo!)
        }
        if (is_last) {
            noc1_write_sync(c.dram_noc1, c_base, kPfGdnConvHist, n_qkv * 192u, bank & 3u);
        }
        pf_sfpu_sigmul_chunked(kPfGdnCo, kPfGdnCo, kPfGdnCo, n_qkv * (R_sc >> 2));

        // Dual-NOC contiguous M_sc*64 B (<= 4 KiB) Q/K/V scatter!
        const uint32_t strip_b = M_sc * 64u;
        uint32_t wr1_sc = PHYS_RD32(kNoc1WrAck);
        bool used_n1_sc = false;
        for (uint32_t i = 0u; i < n_qkv; ++i) {
            const uint32_t g = (s0 + i) * 8u + bank;
            const uint32_t src_l1 = kPfGdnCo + i * R_sc * 64u;
            if (g < 256u) {
                const bool is_k = (g >= 128u);
                const uint32_t kh = (g & 127u) >> 3;
                const uint32_t dst_addr = (is_k ? kPfGdnK : kPfGdnQ) + (g & 7u) * (Q4_PF_SUB_N * 64u);
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t vh = (kh << 1) | p;
                    const uint32_t b_dst = vh >> 2;
                    const uint32_t lh = vh & 3u;
                    for (uint32_t vs = 0u; vs < 3u; ++vs) {
                        const uint32_t dc = c.all_coords[(lh * 3u + vs) * 8u + b_dst];
                        if (p == 0u) {
                            noc0_write_nb(dc, dst_addr, src_l1, strip_b);
                        } else {
                            noc1_write_l1_nb(dc, dst_addr, src_l1, strip_b, wr1_sc);
                            used_n1_sc = true;
                        }
                    }
                }
            } else {
                const uint32_t vg = g - 256u;
                const uint32_t vh = vg >> 3;
                const uint32_t d0 = (vg & 7u) * 16u;
                const uint32_t vs = (d0 < 48u) ? 0u : ((d0 < 96u) ? 1u : 2u);
                const uint32_t vs_s = (d0 - ((vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u))) >> 4;
                const uint32_t dc = c.all_coords[((vh & 3u) * 3u + vs) * 8u + (vh >> 2)];
                const uint32_t da = kPfGdnV + vs_s * (Q4_PF_SUB_N * 64u);
                if ((vh & 1u) == 0u) {
                    noc0_write_nb(dc, da, src_l1, strip_b);
                } else {
                    noc1_write_l1_nb(dc, da, src_l1, strip_b, wr1_sc);
                    used_n1_sc = true;
                }
            }
        }
        if (used_n1_sc) noc1_wait_writes(wr1_sc);
    }
    {
        uint32_t wr1_z = PHYS_RD32(kNoc1WrAck);
        bool used_n1_z = false;
        for (uint32_t s = (s0 > 64u ? s0 : 64u); s < s1; ++s) {
            const uint32_t i = s - s0;
            const uint32_t zg = (s * 8u + bank) - 512u;
            const uint32_t vh = zg >> 3;
            const uint32_t s_idx = zg & 7u;
            const uint32_t base_rank = ((vh & 3u) * 3u) * 8u + (vh >> 2);
            const uint32_t z_dst = kPfGdnZ + s_idx * ((Q4_PF_SUB_N >> 1) * 64u);
            noc0_write_nb(c.all_coords[base_rank], z_dst, Q4_LOCAL_OUT_ADDR + (i * R_sc) * 64u, r_mid * 64u);
            if (M_sc > r_mid) {
                noc1_write_l1_nb(c.all_coords[base_rank + 8u], z_dst, Q4_LOCAL_OUT_ADDR + (i * R_sc + r_mid) * 64u,
                                 (M_sc - r_mid) * 64u, wr1_z);
                used_n1_z = true;
            }
        }
        if (used_n1_z) noc1_wait_writes(wr1_z);
    }
    noc0_wait_writes();

    // 2b. 16-core split-K exact BF16 ab on z-only cores (bank < 4, bank_sub 11..14) via MVMUL_MT!
    if (bank < 4u && c.bank_sub >= 11u && c.bank_sub < 15u) {
        const uint32_t kc = c.bank_sub - 11u;
        constexpr uint32_t kAbChunkBytes = 32u * 512u;
        run_mvmul_mt_range(c.dram_noc0, L.mix_aux0_dram + kc * kAbChunkBytes, 0u, 1u, 32u, kAbChunkBytes,
                           Q4_WFMT_BF16_T, rg, Q4_X_ACT_ADDR + kc * 32u * x_tile_b, Q4_LOCAL_OUT_ADDR);
        noc0_write_sync(c.core0_noc0, kPfAbPart + (bank * 4u + kc) * s_bytes, Q4_LOCAL_OUT_ADDR, s_bytes);
    }
    sync_chip_then_root([&]() {
        volatile Q4Mailbox &m = mb();
        m.w_ring_slots = 3u;
        m.x_act_addr = kPfAbPart;
        m.out_base_l1 = kPfGdnAb;
        m.num_sub = M_sc;
        m.num_rows = R_sc;
        pf_workers_wait(pf_workers_go_async(11u)); // PF_HC_REDUCE sub=3 (ab reduce!)
        noc0_mcast_all(kPfGdnAb, kPfGdnAb, M_sc * 256u);
    });

    // 3. L1-resident Chunk-WY GDN on Tensix FPU (2 x 32-token halves with fused S-pack between halves!)
    const uint32_t tg2 = wall_clock();
    if (rank == 0u) g_pf_sub[5] += (tg2 - tg1);
    if (c.bank_sub < 12u) {
        const uint32_t lh = c.bank_sub / 3u;
        const uint32_t vs = c.bank_sub % 3u;
        const uint32_t vh = bank * 4u + lh;
        const uint32_t v0 = (vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u);
        const uint32_t vn = (vs == 2u) ? 32u : 48u;
        const uint32_t n_vb = vn >> 2;
        const uint32_t tot_sb = vn * 512u;
        const uint32_t slice_off_b = (vs == 0u) ? 0u : ((vs == 1u) ? (Q4_PF_SUB_N * 48u * 4u) : (Q4_PF_SUB_N * 96u * 4u));

        noc0_read_fast(c.dram_noc0, L.mix_aux2_dram, Q4_AUX_L1_ADDR + 0x0000u, 768u);
        const auto *neg_exp_a = (const float *)(Q4_AUX_L1_ADDR + 0x0000u);
        const auto *dt_bias   = (const float *)(Q4_AUX_L1_ADDR + 0x0080u);
        const float nea = neg_exp_a[vh];
        const float dtb = dt_bias[vh];

        const uint32_t s_dram = c.gdn_state_base + slot * c.gdn_slot_stride +
                                L.sub_idx * Q4_GDN_LAYER_STATE_BANK + lh * Q4_GDN_HEAD_STATE_BYTES + v0 * 512u;
        if (is_first) {
            noc0_read_fast(c.dram_noc0, s_dram, Q4_W_RING_ADDR, tot_sb);
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 4u;
            m.x_act_addr = Q4_W_RING_ADDR;
            m.out_base_l1 = kPfGdnS;
            m.num_strips = n_vb;
            m.vec_stride1 = 0u; // decode -> tile [n_v_st][8 kg][16 v][16]
            pf_workers_wait(pf_workers_go_async(17u));
        }

        const uint32_t wy = Q4_W_RING_ADDR;
        const uint32_t n_v_st = vn >> 4; // 3 or 2
        const uint32_t rg_v = vn >> 3;   // 6 or 4
        for (uint32_t r_base = 0u; r_base < M_sc; r_base += 32u) {
            const uint32_t m_h = (M_sc - r_base > 32u) ? 32u : (M_sc - r_base);
            const uint32_t rg_h = (m_h + 7u) >> 3;
            const uint32_t r_h = rg_h * 8u;
            const uint32_t n_k_st = (m_h + 15u) >> 4;
            const bool has_next = (r_base + 32u < M_sc);
            if (m_h == 32u) {
                // FAST 32-token Tensix SFPU + FPU Chunk-WY (SFPU K/Q norm+kt_w + FPU Delta = L_inv @ rhs!)
                {
                    auto *wb = (volatile uint32_t *)(wy + 0x91C0u);
                    wb[0] = 0u; wb[1] = 0u; wb[2] = 0u; wb[3] = 0u;
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 5u;
                    m.x_sub_stride = wy;
                    m.vec_src0 = kPfGdnAb;
                    m.vec_src1 = gl_rv::f32_bits(nea);
                    m.vec_out = gl_rv::f32_bits(dtb);
                    m.num_strips = vh;
                    m.vec_stride0 = r_base;
                    pf_workers_wait(pf_workers_go_async(17u)); // sub=5: 4-worker parallel 32 scalars + G + expG + invEG + sc_k!
                }
                run_sfpu_sigmul(kPfGdnK + r_base * 64u, kPfGdnQ + r_base * 64u, wy, 1u, 12u, 1u, wy + 0x9200u);
                if (r_base == 0u) {
                    run_sfpu_sigmul(kPfGdnS, kPfGdnS, wy + 0x6000u, n_v_st * 32u, 10u);
                }
                run_mvmul_mt_l1(wy + 0x4000u, 2u + n_v_st, 8u, 8u * 512u, Q4_WFMT_BF16_T, 8u, wy + 0x0000u, wy + 0x18000u);
                {
                    auto *wb = (volatile uint32_t *)(wy + 0x91C0u);
                    wb[0] = 0u; wb[1] = 0u; wb[2] = 0u; wb[3] = 0u;
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 6u;
                    m.x_sub_stride = wy;
                    m.x_act_addr = wy + 0x18000u;
                    m.w_base_l1 = kPfGdnV;
                    m.num_strips = vn;
                    m.vec_stride0 = r_base;
                    pf_workers_wait(pf_workers_go_async(17u)); // FUSED sub=6: 2x16 block L00^-1 & L11^-1 + -A10 + M_X + rhs_w!
                }
                // FPU 2x16 off-diagonal L10^-1 = L11^-1 @ (-A10 @ L00^-1) -> l_x bottom-left (wy + 0x13200u)!
                run_mvmul_mt_l1(wy + 0xA200u, 1u, 1u, 512u, Q4_WFMT_BF16_NT, 2u, wy + 0xA000u, wy + 0xB000u);
                run_sfpu_sigmul(wy + 0xB000u, wy + 0xB000u, wy + 0xA600u, 4u, 10u);
                run_mvmul_mt_l1(wy + 0xA600u, 1u, 1u, 512u, Q4_WFMT_BF16_NT, 2u, wy + 0xA400u, wy + 0xB000u);
                run_sfpu_sigmul(wy + 0xB000u, wy + 0xB000u, wy + 0x13200u, 4u, 10u);
                run_mvmul_mt_l1(wy + 0x14000u, n_v_st, 2u, 2u * 512u, Q4_WFMT_BF16_NT, 4u, wy + 0x13000u, Q4_LOCAL_OUT_ADDR);
                run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, Q4_LOCAL_OUT_ADDR, wy + 0xF000u, n_v_st * 8u, 10u); // del_w BF16!
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 8u;
                    m.x_sub_stride = wy;
                    m.num_strips = vn;
                    pf_workers_wait(pf_workers_go_async(17u)); // sub=8: del_w -> del_x!
                }
            } else {
                {
                    volatile Q4Mailbox &m = mb();
                    m.x_act_addr = kPfGdnQ;
                    m.w_base_l1 = kPfGdnK;
                    m.out_base_l1 = kPfGdnS;
                    m.vec_src0 = kPfGdnAb;
                    m.vec_src1 = gl_rv::f32_bits(nea);
                    m.vec_out = gl_rv::f32_bits(dtb);
                    m.num_strips = n_vb;
                    m.num_sub = m_h;
                    m.num_rows = r_h;
                    m.w_ring_slots = vh;
                    m.x_sub_stride = wy;
                    m.vec_stride0 = r_base;
                    m.vec_stride1 = 1u;
                    pf_workers_wait(pf_workers_go_async(5u)); // PF_GDN_WY_PREP
                }
                if (r_base == 0u) {
                    run_sfpu_sigmul(kPfGdnS, kPfGdnS, wy + 0x6000u, n_v_st * 32u, 10u);
                }
                run_mvmul_mt_l1(wy + 0x4000u, n_k_st, 8u, 8u * 512u, Q4_WFMT_BF16_T, 2u * rg_h, wy + 0x0000u, Q4_LOCAL_OUT_ADDR);
                run_mvmul_mt_l1(wy + 0x6000u, n_v_st, 8u, 8u * 512u, Q4_WFMT_BF16_T, 2u * rg_h, wy + 0x0000u, wy + 0x1A000u);
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 0u;
                    m.x_sub_stride = wy;
                    m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                    m.num_sub = m_h;
                    m.num_rows = r_h;
                    pf_workers_wait(pf_workers_go_async(17u));
                }
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 1u;
                    m.x_sub_stride = wy;
                    m.x_act_addr = kPfGdnV;
                    m.num_strips = vn;
                    m.num_sub = m_h;
                    m.num_rows = r_h;
                    m.vec_stride0 = r_base;
                    pf_workers_wait(pf_workers_go_async(17u));
                }
            }
            run_mvmul_mt_l1(wy + 0xF000u, n_v_st, n_k_st, 2u * 512u, Q4_WFMT_BF16_NT, rg_h, wy + 0xE000u, Q4_LOCAL_OUT_ADDR);
            {
                volatile Q4Mailbox &m = mb();
                m.w_ring_slots = 2u;
                m.x_sub_stride = wy;
                m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                m.out_base_l1 = kPfGdnOutH + slice_off_b + r_base * vn * 4u;
                m.num_strips = vn;
                m.num_sub = m_h;
                m.num_rows = r_h;
                pf_workers_wait(pf_workers_go_async(17u)); // PF_GDN_WY_SOLVE sub=2
            }
            run_mvmul_mt_l1(wy + 0x11000u, 8u, n_k_st, 2u * 512u, Q4_WFMT_BF16_NT, rg_v, wy + 0x10000u, Q4_LOCAL_OUT_ADDR);
            {
                const uint32_t eg_bits = *(const uint32_t *)(wy + 0x9180u);
                run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kPfGdnS, wy + 0x6000u, n_v_st, 11u, has_next ? 1u : 0u, eg_bits);
            }
        }
        if (is_last) {
            {
                volatile Q4Mailbox &m = mb();
                m.w_ring_slots = 4u;
                m.x_act_addr = kPfGdnS;
                m.out_base_l1 = Q4_W_RING_ADDR;
                m.num_strips = n_vb;
                m.vec_stride1 = 1u; // tile -> decode [n_vb][8 kg][4 rw][16]
                pf_workers_wait(pf_workers_go_async(17u));
            }
            uint32_t wr_s = PHYS_RD32(kNoc1WrAck);
            for (uint32_t off = 0u; off < tot_sb; off += 16384u) {
                const uint32_t ch = (tot_sb - off > 16384u) ? 16384u : (tot_sb - off);
                noc1_write_nb(c.dram_noc1, s_dram + off, Q4_W_RING_ADDR + off, ch, wr_s, bank & 3u);
            }
            noc1_wait_writes(wr_s);
        }

        const uint32_t ldr0 = c.all_coords[rank - vs * 8u];
        const uint32_t ldr1 = c.all_coords[rank - vs * 8u + 8u];
        if (vs != 0u) {
            noc0_write_nb(ldr0, kPfGdnOutH + slice_off_b, kPfGdnOutH + slice_off_b, r_mid * vn * 4u);
        }
        if (M_sc > r_mid && vs != 1u) {
            const uint32_t off1 = slice_off_b + r_mid * vn * 4u;
            noc0_write_nb(ldr1, kPfGdnOutH + off1, kPfGdnOutH + off1, (M_sc - r_mid) * vn * 4u);
        }
        noc0_wait_writes();
    }
    sync_chip();
    const uint32_t tg3 = wall_clock();
    if (rank == 0u) g_pf_sub[6] += (tg3 - tg2);

    // 4. 2x parallel Head RMSNorm + SFPU sigmul + BF16 pack into kPfGdnCo (disjoint from MVMUL_MT ring!) -> 2-half gdn.out!
    uint32_t gdn_r_s = 0u, gdn_w_rows = 0u;
    bool gdn_has_tx = false;
    if (c.bank_sub < 12u) {
        const uint32_t vs = c.bank_sub % 3u;
        if (vs == 0u || (M_sc > 1u && vs == 1u)) {
            const uint32_t r_s = (vs == 0u) ? 0u : r_mid;
            const uint32_t r_e = (vs == 0u) ? r_mid : M_sc;
            const uint32_t nr = r_e - r_s;
            const uint32_t pad_end = (M_sc == 1u || vs == 1u) ? R_sc : r_e;
            const uint32_t w_rows = pad_end - r_s;
            if (nr == 32u && w_rows == 32u) {
                // Fast strip-major path: ZERO z-transpose + FUSED SFPU sigmoid(z)*oh -> HW RNE BF16 PACR!
                volatile Q4Mailbox &m = mb();
                m.w_ring_slots = 3u;
                m.x_act_addr = kPfGdnOutH;
                m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0100u;
                m.out_base_l1 = Q4_W_RING_ADDR + 0x00000u; // [8][32][16] FP32 = 16 KiB
                m.num_strips = r_s;
                m.num_sub = 32u;
                pf_workers_wait(pf_workers_go_async(14u)); // PF_GDN_NORM_PACK sub=3
                run_sfpu_sigmul(kPfGdnZ, Q4_W_RING_ADDR + 0x00000u, kPfGdnCo, 64u, 9u);
            } else {
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 1u;
                    m.x_act_addr = kPfGdnOutH;
                    m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0100u;
                    m.out_base_l1 = Q4_W_RING_ADDR + 0x00000u;
                    m.vec_src0 = kPfGdnZ;
                    m.vec_out = Q4_W_RING_ADDR + 0x04000u;
                    m.num_strips = r_s;
                    m.num_sub = nr;
                    pf_workers_wait(pf_workers_go_async(14u)); // PF_GDN_NORM_PACK sub=1
                }
                pf_sfpu_sigmul_chunked(Q4_W_RING_ADDR + 0x04000u, Q4_W_RING_ADDR + 0x00000u, Q4_W_RING_ADDR + 0x00000u,
                                       nr * 2u);
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 2u;
                    m.x_act_addr = Q4_W_RING_ADDR + 0x00000u;
                    m.out_base_l1 = kPfGdnCo;
                    m.num_sub = nr;
                    m.num_rows = w_rows;
                    pf_workers_wait(pf_workers_go_async(14u)); // PF_GDN_NORM_PACK sub=2
                }
            }
            gdn_r_s = r_s;
            gdn_w_rows = w_rows;
            gdn_has_tx = true;
        }
    }
    // 5. gdn.out ([2048, 4096], 16 spb) in 2 x 128-tile halves (<= 256 KiB each in Q4_X_ACT_ADDR!) -> inject into kPfXHc!
    uint32_t os0 = 0u, os1 = 0u;
    my_bank_range(Q4_DIM_SPB, os0, os1);
    for (uint32_t half = 0u; half < 2u; ++half) {
        if (gdn_has_tx && ((bank >> 2) == half)) {
            const uint32_t lh = c.bank_sub / 3u;
            const uint32_t l_vh = (bank & 3u) * 4u + lh; // 0..15 within half
            if ((bank & 1u) == 0u) {
                for (uint32_t t = 0u; t < 8u; ++t) {
                    noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + (l_vh * 8u + t) * x_tile_b + gdn_r_s * 32u,
                                  kPfGdnCo + t * gdn_w_rows * 32u, gdn_w_rows * 32u);
                }
                noc0_wait_writes();
            } else {
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                for (uint32_t t = 0u; t < 8u; ++t) {
                    noc1_write_l1_nb(c.core0_noc0, Q4_X_ACT_ADDR + (l_vh * 8u + t) * x_tile_b + gdn_r_s * 32u,
                                     kPfGdnCo + t * gdn_w_rows * 32u, gdn_w_rows * 32u, wr1);
                }
                noc1_wait_writes(wr1);
            }
        }
        sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, 128u * x_tile_b);
        run_mvmul_mt_range(c.dram_noc0, L.mix_out_dram + half * (128u * wfmt_tb(L.mix_out_fmt)), os0, os1, 128u,
                           Q4_GDN_OUT_DIM * wfmt_mul(L.mix_out_fmt), L.mix_out_fmt, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, half);
        if (half == 0u) sync_chip();
    }
    pf_inject_hc(M_sc, R_sc, 0u, Q4_AUX_L1_ADDR + 0x5000u);
    if (rank == 0u) g_pf_sub[7] += (wall_clock() - tg3);
}

// Prefill Full Attention (M_sc <= 64, rg <= 8 = FULL 64-row MVMUL_MT = 2x LESS KV DRAM READS!):
// When qkvg_src_l1 != 0, skips qkvg MVMUL_MT and fa.o, writing packed BF16 QIn to out_bf16_l1 (for pf_run_fa_pair!).
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_fa(const volatile Q4LayerDesc &L, uint32_t sc,
                                                             uint32_t M_sc, uint32_t rg, uint32_t pos_sc,
                                                             uint32_t qkvg_src_l1 = 0u, uint32_t out_bf16_l1 = 0u) {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t R_sc = rg * 8u;
    const uint32_t x_tile_b = rg * 256u;
    const uint32_t slot = cmd.slot_id[0];

    // 1. Merged qkvg (72 spb) via MVMUL_MT -> CONTIGUOUS scatter Q->kPfFaQIn, Gate->kPfFaOAcc, K->kPfFaQIn, V->kPfFaGate!
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(72u, s0, s1);
    const uint32_t qkvg_base = (qkvg_src_l1 != 0u) ? qkvg_src_l1 : Q4_LOCAL_OUT_ADDR;
    if (qkvg_src_l1 == 0u) {
        run_mvmul_mt_range(c.dram_noc0, L.mix_proj_dram, s0, s1, Q4_DIM >> 4, Q4_DIM * 17u,
                           Q4_WFMT_BFP8, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR);
    }
    const uint32_t last_pos = pos_sc + M_sc - 1u;
    const uint32_t n_blks = (last_pos >> 6) + 1u;
    const uint32_t n_sp = (n_blks <= 1u) ? 1u : ((n_blks < 7u) ? n_blks : 7u);
    const uint32_t strip_b = M_sc * 64u;
    const uint32_t n_rg_kv = (M_sc + 7u) >> 3; // 8 cores/KV head, up to 8 rows/core!
    uint32_t wr1_qkv = PHYS_RD32(kNoc1WrAck);
    bool used_n1_qkv = false;
    for (uint32_t i = 0u; i < (s1 - s0); ++i) {
        const uint32_t g = (s0 + i) * 8u + bank;
        const uint32_t ds = g & 15u;
        const uint32_t src_s = qkvg_base + (i * R_sc) * 64u;
        if (g < 256u) {
            noc0_write_nb(c.all_coords[g >> 4], kPfFaQIn + ds * (Q4_PF_SUB_N * 64u), src_s, strip_b);
        } else if (g < 512u) {
            noc1_write_l1_nb(c.all_coords[(g - 256u) >> 4], kPfFaOAcc + ds * (Q4_PF_SUB_N * 64u), src_s, strip_b, wr1_qkv);
            used_n1_qkv = true;
        } else {
            const bool is_v = (g >= 544u);
            const uint32_t hk = is_v ? ((g - 544u) >> 4) : ((g - 512u) >> 4);
            const uint32_t dst_base = is_v ? kPfFaGate : kPfFaQIn;
            for (uint32_t rg_kv = 0u; rg_kv < n_rg_kv; ++rg_kv) {
                const uint32_t r0 = rg_kv << 3;
                const uint32_t nr = (M_sc - r0 > 8u) ? 8u : (M_sc - r0);
                if (!is_v) {
                    noc0_write_nb(c.all_coords[16u + hk * 8u + rg_kv], dst_base + ds * 512u, src_s + r0 * 64u, nr * 64u);
                } else {
                    noc1_write_l1_nb(c.all_coords[16u + hk * 8u + rg_kv], dst_base + ds * 512u, src_s + r0 * 64u, nr * 64u, wr1_qkv);
                    used_n1_qkv = true;
                }
            }
        }
    }
    if (used_n1_qkv) noc1_wait_writes(wr1_qkv);
    // Race-free zeroing of any newly entered V block (tok == 0) on ranks 16..17 BEFORE the 16-core KV write!
    if (rank >= 16u && rank < 18u) {
        const uint32_t hk = rank - 16u;
        auto *pt = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
        bool pt_loaded = false;
        for (uint32_t r = 0u; r < M_sc; ++r) {
            const uint32_t pos = pos_sc + r;
            if ((pos & 63u) == 0u) {
                if (!pt_loaded) {
                    noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * cmd.pt_stride_u16 * 2u,
                                   Q4_AUX_L1_ADDR + 0x1000u, ((n_blks * 2u + 15u) & ~15u));
                    volatile Q4Mailbox &m = mb();
                    m.out_base_l1 = Q4_W_RING_ADDR;
                    m.num_strips = 4096u;
                    pf_workers_wait(pf_workers_go_async(20u)); // PF_ZERO_U32
                    pt_loaded = true;
                }
                const uint32_t phys_blk = pt[pos >> 6];
                const uint32_t kv_bank = phys_blk & 7u;
                const uint32_t kv_local = phys_blk >> 3;
                const uint32_t k_d0 = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride +
                                      hk * Q4_KV_HEAD_BYTES;
                const uint32_t v_d0 = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride +
                                      (2u + hk) * Q4_KV_HEAD_BYTES;
                uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                noc1_write_nb(c.dram_ch_noc1[kv_bank], k_d0, Q4_W_RING_ADDR, 16384u, wr_i, hk);
                noc1_write_nb(c.dram_ch_noc1[kv_bank], k_d0 + 16384u, Q4_W_RING_ADDR, 1024u, wr_i, hk);
                noc1_write_nb(c.dram_ch_noc1[kv_bank], v_d0, Q4_W_RING_ADDR, 16384u, wr_i, hk);
                noc1_write_nb(c.dram_ch_noc1[kv_bank], v_d0 + 16384u, Q4_W_RING_ADDR, 1024u, wr_i, hk);
                noc1_wait_writes(wr_i);
            }
        }
    }
    noc0_wait_writes();
    sync_chip();

    // 2. OVERLAPPED: ranks 16..31 (coalesced 256B KV writes!) & ranks 0..15 (Q+Gate prep!)
    if (rank < 32u) {
        noc0_read_fast(ch0, c.scratch_dram_addr + Q4_PF_ROPE_BASE + sc * Q4_PF_SUB_N * 256u, kPfRope, M_sc * 256u);
    }

    if (rank >= 16u && rank < 32u) {
        const uint32_t kv_id = rank - 16u;
        const uint32_t hk = kv_id >> 3;
        const uint32_t rg_kv = kv_id & 7u;
        const uint32_t r0 = rg_kv << 3;
        if (r0 < M_sc) {
            const uint32_t nr = (M_sc - r0 > 8u) ? 8u : (M_sc - r0);
            auto *pt = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
            constexpr uint32_t kKvKpAll = Q4_AUX_L1_ADDR + 0x2000u; // 4 KiB: [16 ds][8][16] BF16 (64B aligned!)
            constexpr uint32_t kKvVpAll = Q4_AUX_L1_ADDR + 0x3000u; // 4 KiB: [16 ds][8][16] BF16 (64B aligned!)
            noc0_read_fast(ch0, L.mix_aux1_dram, Q4_AUX_L1_ADDR + 0x0000u, 1024u);
            {
                volatile Q4Mailbox &m = mb();
                m.w_ring_slots = 0u;
                m.x_act_addr = kPfFaQIn;
                m.vec_src1 = kPfFaGate;
                m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0000u;
                m.vec_src0 = kPfRope;
                m.out_base_l1 = kKvKpAll;
                m.vec_out = kKvVpAll;
                m.num_strips = r0;
                m.num_sub = nr;
                const uint32_t wseq = pf_workers_go_async(15u); // PF_FA_PREP sub=0
                noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * cmd.pt_stride_u16 * 2u,
                               Q4_AUX_L1_ADDR + 0x1000u, ((n_blks * 2u + 15u) & ~15u));
                pf_workers_wait(wseq);
            }
            const uint32_t vc_kv = kv_id & 3u;
            const uint32_t pos0_g = pos_sc + r0;
            // Pack BF16 [16 ds][nr][16] at kKvKpAll/kKvVpAll -> BFP8 at Q4_W_RING_ADDR (exp + dat, 64B-aligned!)
            constexpr uint32_t kBfp8ExpK = Q4_W_RING_ADDR + 0x0000u; // 16 * 64 B = 1,024 B
            constexpr uint32_t kBfp8DatK = Q4_W_RING_ADDR + 0x0400u; // 16 * 128 B = 2,048 B
            constexpr uint32_t kBfp8ExpV = Q4_W_RING_ADDR + 0x0C00u; // 16 * 64 B = 1,024 B
            constexpr uint32_t kBfp8DatV = Q4_W_RING_ADDR + 0x1000u; // 16 * 128 B = 2,048 B
            if ((pos0_g & 7u) == 0u && nr == 8u) {
                const uint32_t lb = pos0_g >> 6;
                const uint32_t tok = pos0_g & 63u;
                const uint32_t ks = tok >> 4;
                const uint32_t kr = tok & 15u;
                const uint32_t phys_blk = pt[lb];
                const uint32_t kv_bank = phys_blk & 7u;
                const uint32_t kv_local = phys_blk >> 3;
                const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];
                const uint32_t k_sd = blk_base + hk * Q4_KV_HEAD_BYTES + ks * 4352u;
                const uint32_t v_hd = blk_base + (2u + hk) * Q4_KV_HEAD_BYTES;
                uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                for (uint32_t ds = 0u; ds < 16u; ++ds) {
                    const uint32_t ke_dst = k_sd + ds * 16u + kr;
                    const uint32_t kd_dst = k_sd + 256u + ds * 256u + kr * 16u;
                    const uint32_t ve_dst = v_hd + ds * 1088u + tok;
                    const uint32_t vd_dst = v_hd + ds * 1088u + 64u + tok * 16u;
                    auto *ke_src = (uint8_t *)(kBfp8ExpK + ds * 64u + (ke_dst & 63u));
                    auto *kd_src = (uint8_t *)(kBfp8DatK + ds * 128u); // kd_dst is 128B-aligned!
                    auto *ve_src = (uint8_t *)(kBfp8ExpV + ds * 64u + (ve_dst & 63u));
                    auto *vd_src = (uint8_t *)(kBfp8DatV + ds * 128u); // vd_dst is 128B-aligned!
                    for (uint32_t lr = 0u; lr < 8u; ++lr) {
                        q4_pack_bfp8_row16((const uint16_t *)(kKvKpAll + ds * 256u + lr * 32u), ke_src + lr, kd_src + lr * 16u);
                        q4_pack_bfp8_row16((const uint16_t *)(kKvVpAll + ds * 256u + lr * 32u), ve_src + lr, vd_src + lr * 16u);
                    }
                    FENCE();
                    noc1_write_nb(dst_noc1, ke_dst, (uint32_t)ke_src, 8u, wr_i, vc_kv);
                    noc1_write_nb(dst_noc1, kd_dst, (uint32_t)kd_src, 128u, wr_i, vc_kv);
                    noc1_write_nb(dst_noc1, ve_dst, (uint32_t)ve_src, 8u, wr_i, vc_kv);
                    noc1_write_nb(dst_noc1, vd_dst, (uint32_t)vd_src, 128u, wr_i, vc_kv);
                }
                noc1_wait_writes(wr_i);
            } else {
                for (uint32_t lr = 0u; lr < nr; ++lr) {
                    const uint32_t pos = pos0_g + lr;
                    const uint32_t lb = pos >> 6;
                    const uint32_t tok = pos & 63u;
                    const uint32_t ks = tok >> 4;
                    const uint32_t kr = tok & 15u;
                    const uint32_t phys_blk = pt[lb];
                    const uint32_t kv_bank = phys_blk & 7u;
                    const uint32_t kv_local = phys_blk >> 3;
                    const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                    const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];
                    const uint32_t k_sd = blk_base + hk * Q4_KV_HEAD_BYTES + ks * 4352u;
                    const uint32_t v_hd = blk_base + (2u + hk) * Q4_KV_HEAD_BYTES;
                    uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t ds = 0u; ds < 16u; ++ds) {
                        const uint32_t ke_dst = k_sd + ds * 16u + kr;
                        const uint32_t kd_dst = k_sd + 256u + ds * 256u + kr * 16u;
                        const uint32_t ve_dst = v_hd + ds * 1088u + tok;
                        const uint32_t vd_dst = v_hd + ds * 1088u + 64u + tok * 16u;
                        const uint32_t ke_src = kBfp8ExpK + ds * 64u + (ke_dst & 63u);
                        const uint32_t kd_src = kBfp8DatK + ds * 64u + (kd_dst & 63u);
                        const uint32_t ve_src = kBfp8ExpV + ds * 64u + (ve_dst & 63u);
                        const uint32_t vd_src = kBfp8DatV + ds * 64u + (vd_dst & 63u);
                        q4_pack_bfp8_row16((const uint16_t *)(kKvKpAll + ds * 256u + lr * 32u), (uint8_t *)ke_src, (uint8_t *)kd_src);
                        q4_pack_bfp8_row16((const uint16_t *)(kKvVpAll + ds * 256u + lr * 32u), (uint8_t *)ve_src, (uint8_t *)vd_src);
                        FENCE();
                        noc1_write_nb(dst_noc1, ke_dst, ke_src, 1u, wr_i, vc_kv);
                        noc1_write_nb(dst_noc1, kd_dst, kd_src, 16u, wr_i, vc_kv);
                        noc1_write_nb(dst_noc1, ve_dst, ve_src, 1u, wr_i, vc_kv);
                        noc1_write_nb(dst_noc1, vd_dst, vd_src, 16u, wr_i, vc_kv);
                    }
                    noc1_wait_writes(wr_i);
                }
            }
        }
    } else if (rank < Q4_FA_Q_HEADS) {
        noc0_read_fast(ch0, L.mix_aux0_dram, Q4_AUX_L1_ADDR + 0x0000u, 1024u);
        {
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 1u;
            m.x_act_addr = kPfFaQIn;
            m.vec_src1 = kPfFaOAcc;    // strip-major Gate
            m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0000u;
            m.vec_src0 = kPfRope;
            m.out_base_l1 = kPfFaQTile;
            m.vec_out = kPfFaGate;     // row-major Gate [M_sc][256]
            m.num_sub = M_sc;
            m.num_rows = R_sc;
            pf_workers_wait(pf_workers_go_async(15u)); // PF_FA_PREP sub=1
        }
        if (n_sp > 1u) {
            const uint32_t qb = 16u * x_tile_b; // <= 32 KiB -> dual-NOC chunked by 16 KiB!
            uint32_t wr1_q = PHYS_RD32(kNoc1WrAck);
            bool used_n1_q = false;
            for (uint32_t p = 1u; p < n_sp; ++p) {
                const uint32_t dst_c = c.all_coords[rank + p * 16u];
                for (uint32_t off = 0u; off < qb; off += 16384u) {
                    const uint32_t ch = (qb - off > 16384u) ? 16384u : (qb - off);
                    if ((p & 1u) != 0u) {
                        noc0_write_nb(dst_c, kPfFaQTile + off, kPfFaQTile + off, ch);
                    } else {
                        noc1_write_l1_nb(dst_c, kPfFaQTile + off, kPfFaQTile + off, ch, wr1_q);
                        used_n1_q = true;
                    }
                }
            }
            noc0_wait_writes();
            if (used_n1_q) noc1_wait_writes(wr1_q);
        }
    }
    sync_chip();

    // 3. 112-core Causal Split-KV FPU FlashAttention (MVMUL_MT 64x64 Q@K^T + P@V = 2x LESS KV DRAM READS!)
    constexpr uint32_t kPfFaSplitStride = Q4_PF_SUB_N * 1040u; // 66,560 B/split: 0..3 in X_ACT, 4..6 in W_RING!
    if (rank < n_sp * Q4_FA_Q_HEADS) {
        const uint32_t qh = rank & 15u;
        const uint32_t part = rank >> 4;
        const uint32_t hk = qh >> 3;
        auto *pt = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);

        constexpr uint32_t kFaStateL1 = Q4_AUX_L1_ADDR + 0x2000u; // 12 KiB: m_bc (+0), l_bc (+0x1000), a_bc (+0x2000)
        auto *m_bc = (float *)(kFaStateL1 + 0x0000u);
        auto *l_bc = (float *)(kFaStateL1 + 0x1000u);
        {
            volatile Q4Mailbox &m = mb();
            m.out_base_l1 = kPfFaOAcc;
            m.num_strips = 16u * R_sc * 16u;
            const uint32_t zseq = pf_workers_go_async(20u); // PF_ZERO_U32
            noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * cmd.pt_stride_u16 * 2u,
                           Q4_AUX_L1_ADDR + 0x1000u, ((n_blks * 2u + 15u) & ~15u));
            for (uint32_t k = 0u; k < R_sc * 16u; ++k) { m_bc[k] = -1e30f; l_bc[k] = 0.0f; }
            pf_workers_wait(zseq);
        }

        // Collaborative 8-core GQA (8:1) sharded KV-block DRAM prefetch + dual-NOC L1 all-gather!
        // Each core in (part, hk) reads only 1/8 of K (<=4 KiB on NOC0) + 1/8 of V (4 KiB on NOC1) -> 8x less DRAM BW!
        static uint32_t g_fa_kv_ep = 0u;
        constexpr uint32_t kFaKvBuf[2] = {Q4_W_RING_ADDR + 0x00000u, Q4_W_RING_ADDR + 0x10000u};
        constexpr uint32_t kFaKvArr = Q4_SYNC_ARR_ADDR + 0x0500u; // 2 bufs * 8 peers * 16 B = 256 B
        const uint32_t lq = qh & 7u;
        const uint32_t grp_base = part * 16u + hk * 8u;
        const bool gqa_share = (c.num_cores >= n_sp * Q4_FA_Q_HEADS);
        const uint32_t vc_fa = rank & 3u;
        uint32_t rd0_fa = PHYS_RD32(kNoc0RdResp);
        uint32_t rd1_fa = PHYS_RD32(kNoc1RdResp);
        auto issue_kv_blk = [&](uint32_t lb_i, uint32_t b_idx, uint32_t &out_n_ks, uint32_t &out_tgt1) -> uint32_t {
            const uint32_t b_start = lb_i << 6;
            const uint32_t nt_m = ((b_start + 64u) <= (last_pos + 1u)) ? 64u : (last_pos + 1u - b_start);
            const uint32_t nks = (nt_m + 15u) >> 4;
            out_n_ks = nks;
            const uint32_t phys_blk = pt[lb_i];
            const uint32_t kv_bank = phys_blk & 7u;
            const uint32_t kv_local = phys_blk >> 3;
            const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
            const uint32_t src_noc1 = c.dram_ch_noc1[kv_bank];
            const uint32_t dst_k = kFaKvBuf[b_idx];
            const uint32_t dst_v = dst_k + 0x8000u;
            const uint32_t tag = 4u + b_idx;
            if (gqa_share) {
                const uint32_t k_sl = (nks == 4u) ? 2176u : ((lq < nks) ? 4352u : 0u);
                const uint32_t k_off = (nks == 4u) ? (lq * 2176u) : (lq * 4352u);
                const uint32_t v_off = lq * 2176u;
                if (k_sl > 0u) {
                    noc0_read_raw(src_noc0, blk_base + hk * Q4_KV_HEAD_BYTES + k_off, dst_k + k_off, k_sl, tag, vc_fa);
                    ++rd0_fa;
                }
                noc1_read_raw(src_noc1, blk_base + (2u + hk) * Q4_KV_HEAD_BYTES + v_off, dst_v + v_off, 2176u, tag, vc_fa);
                ++rd1_fa;
            } else {
                const uint32_t k_bytes = nks * 4352u;
                for (uint32_t off = 0u; off < k_bytes; off += 16384u) {
                    const uint32_t ch = (k_bytes - off > 16384u) ? 16384u : (k_bytes - off);
                    noc0_read_raw(src_noc0, blk_base + hk * Q4_KV_HEAD_BYTES + off, dst_k + off, ch, tag, vc_fa);
                    ++rd0_fa;
                }
                noc1_read_raw(src_noc1, blk_base + (2u + hk) * Q4_KV_HEAD_BYTES, dst_v, 16384u, tag, vc_fa);
                ++rd1_fa;
                noc1_read_raw(src_noc1, blk_base + (2u + hk) * Q4_KV_HEAD_BYTES + 16384u, dst_v + 16384u, 1024u, tag, vc_fa);
                ++rd1_fa;
            }
            out_tgt1 = rd1_fa;
            return rd0_fa;
        };
        if (part < n_blks) {
            uint32_t cur_buf = 0u, cur_nks = 0u, cur_tgt1 = 0u;
            uint32_t cur_tgt = issue_kv_blk(part, cur_buf, cur_nks, cur_tgt1);
            for (uint32_t lb = part; lb < n_blks; lb += n_sp) {
                const uint32_t cur_tag = 4u + cur_buf;
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - cur_tgt) < 0 || !noc_id_idle(kNoc0, cur_tag)) {}
                while (PHYS_RD32(kNoc1 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc1RdResp) - cur_tgt1) < 0 || !noc_id_idle(kNoc1, cur_tag)) {}
                FENCE();
                const uint32_t cur_k = kFaKvBuf[cur_buf];
                const uint32_t cur_v = cur_k + 0x8000u;
                if (gqa_share) {
                    const uint32_t k_sl = (cur_nks == 4u) ? 2176u : ((lq < cur_nks) ? 4352u : 0u);
                    const uint32_t k_off = (cur_nks == 4u) ? (lq * 2176u) : (lq * 4352u);
                    const uint32_t v_off = lq * 2176u;
                    uint32_t wr1_kv = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t p = 1u; p < 8u; ++p) {
                        const uint32_t pc = c.all_coords[grp_base + ((lq + p) & 7u)];
                        if (k_sl > 0u) noc0_write_nb(pc, cur_k + k_off, cur_k + k_off, k_sl);
                        noc1_write_l1_nb(pc, cur_v + v_off, cur_v + v_off, 2176u, wr1_kv);
                    }
                    noc0_wait_writes();
                    noc1_wait_writes(wr1_kv);
                    const uint32_t kv_ep = ++g_fa_kv_ep;
                    auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x0400u);
                    fl[0] = kv_ep; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
                    FENCE();
                    const uint32_t arr_dst = kFaKvArr + cur_buf * 128u + lq * 16u;
                    for (uint32_t p = 1u; p < 8u; ++p) {
                        noc0_write_posted(c.all_coords[grp_base + ((lq + p) & 7u)], arr_dst, Q4_AUX_L1_ADDR + 0x0400u, 16u);
                    }
                    for (uint32_t peer = 0u; peer < 8u; ++peer) {
                        if (peer == lq) continue;
                        volatile uint32_t *a = (volatile uint32_t *)(kFaKvArr + cur_buf * 128u + peer * 16u);
                        while (*a < kv_ep) { FENCE(); }
                    }
                    FENCE();
                }
                const uint32_t nxt_lb = lb + n_sp;
                const uint32_t nxt_buf = cur_buf ^ 1u;
                uint32_t nxt_nks = 0u, nxt_tgt = 0u, nxt_tgt1 = 0u;
                if (nxt_lb < n_blks) {
                    nxt_tgt = issue_kv_blk(nxt_lb, nxt_buf, nxt_nks, nxt_tgt1);
                }
                const uint32_t blk_start = lb << 6;
                const bool is_interior = (blk_start + 64u <= pos_sc) && (M_sc == R_sc);

                run_mvmul_mt_l1(cur_k, cur_nks, 16u, 4352u, Q4_WFMT_BFP8, rg, kPfFaQTile, Q4_LOCAL_OUT_ADDR);

                if (is_interior) {
                    run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kFaStateL1, kPfFaP, R_sc, 7u); // SFPU_FA_SOFTMAX + BF16 P!
                } else {
                    volatile Q4Mailbox &m = mb();
                    m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                    m.out_base_l1 = kPfFaP;
                    m.vec_src0 = kFaStateL1;
                    m.num_strips = cur_nks;
                    m.num_sub = M_sc;
                    m.num_rows = R_sc;
                    m.w_ring_slots = pos_sc;
                    m.w_ring_stride = blk_start;
                    pf_workers_wait(pf_workers_go_async(8u)); // PF_FA_SOFTMAX (causal!)
                }

                run_mvmul_mt_l1(cur_v, 16u, 4u, 1088u, Q4_WFMT_BFP8_NT, rg, kPfFaP, Q4_LOCAL_OUT_ADDR);
                if (M_sc == R_sc) {
                    run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kFaStateL1 + 0x2000u, kPfFaOAcc, R_sc >> 2, 8u, 16u); // SFPU_FA_OACC (interior + causal!)
                } else {
                    volatile Q4Mailbox &m = mb();
                    m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                    m.out_base_l1 = kPfFaOAcc;
                    m.vec_src0 = kFaStateL1;
                    m.num_sub = M_sc;
                    m.num_rows = R_sc;
                    m.w_ring_slots = pos_sc;
                    m.w_ring_stride = blk_start;
                    pf_workers_wait(pf_workers_go_async(9u)); // PF_FA_OACC (causal!)
                }
                cur_buf = nxt_buf;
                cur_nks = nxt_nks;
                cur_tgt = nxt_tgt;
                cur_tgt1 = nxt_tgt1;
            }
        }
        if (n_sp > 1u) {
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 0u;
            m.x_act_addr = kPfFaOAcc;
            m.vec_src0 = kFaStateL1;
            m.out_base_l1 = (part == 0u) ? Q4_X_ACT_ADDR : Q4_LOCAL_OUT_ADDR;
            m.num_sub = M_sc;
            m.num_rows = R_sc;
            pf_workers_wait(pf_workers_go_async(16u)); // PF_FA_FINISH sub=0
        } else {
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 1u;
            m.out_base_l1 = kPfFaOAcc;
            m.vec_src0 = kFaStateL1;
            m.num_sub = M_sc;
            m.num_rows = R_sc;
            pf_workers_wait(pf_workers_go_async(16u)); // PF_FA_FINISH sub=1
        }
    }
    if (n_sp > 1u) {
        sync_chip(); // Wait for part==0 cores to finish reading Q4_W_RING_ADDR before part 4..6 write into it!
        if (rank < n_sp * Q4_FA_Q_HEADS) {
            const uint32_t qh = rank & 15u;
            const uint32_t part = rank >> 4;
            if (part > 0u) {
                const uint32_t dst_c = c.all_coords[qh];
                const uint32_t dst_base = (part < 4u) ? (Q4_X_ACT_ADDR + part * kPfFaSplitStride)
                                                      : (Q4_W_RING_ADDR + (part - 4u) * kPfFaSplitStride);
                const uint32_t tb = M_sc * 1040u;
                if ((part & 1u) != 0u) {
                    for (uint32_t off = 0u; off < tb; off += 16384u) {
                        const uint32_t ch = (tb - off > 16384u) ? 16384u : (tb - off);
                        noc0_write_nb(dst_c, dst_base + off, Q4_LOCAL_OUT_ADDR + off, ch);
                    }
                    noc0_wait_writes();
                } else {
                    uint32_t wr1_sp = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t off = 0u; off < tb; off += 16384u) {
                        const uint32_t ch = (tb - off > 16384u) ? 16384u : (tb - off);
                        noc1_write_l1_nb(dst_c, dst_base + off, Q4_LOCAL_OUT_ADDR + off, ch, wr1_sp);
                    }
                    noc1_wait_writes(wr1_sp);
                }
            }
        }
        sync_chip();
        if (rank < Q4_FA_Q_HEADS) {
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 2u;
            m.x_act_addr = Q4_X_ACT_ADDR;
            m.w_base_l1 = Q4_W_RING_ADDR;
            m.out_base_l1 = kPfFaOAcc;
            m.num_strips = n_sp;
            m.num_sub = M_sc;
            m.num_rows = R_sc;
            m.w_ring_stride = kPfFaSplitStride;
            pf_workers_wait(pf_workers_go_async(16u)); // PF_FA_FINISH sub=2
        }
    }
    sync_chip();

    // 4. FUSED SFPU sigmoid(gate) * o_acc -> HW RNE BF16 PACR into kPfFaQIn (ZERO transpose!) -> 2-half MVMUL_MT fa.o!
    const uint32_t bf16_out_addr = (out_bf16_l1 != 0u) ? out_bf16_l1 : kPfFaQIn;
    if (rank < Q4_FA_Q_HEADS) {
        FENCE();
        run_sfpu_sigmul(kPfFaGate, kPfFaOAcc, bf16_out_addr, 16u * (R_sc >> 2), 9u);
        if (M_sc < R_sc) {
            for (uint32_t ds = 0u; ds < 16u; ++ds) {
                auto *z = (uint32_t *)(bf16_out_addr + ds * x_tile_b + M_sc * 32u);
                const uint32_t nzw = (R_sc - M_sc) * 8u;
                for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
            }
            FENCE();
        }
    }
    if (out_bf16_l1 != 0u) return;
    uint32_t os0 = 0u, os1 = 0u;
    my_bank_range(Q4_DIM_SPB, os0, os1);
    for (uint32_t half = 0u; half < 2u; ++half) {
        if (rank >= half * 8u && rank < (half + 1u) * 8u) {
            const uint32_t lh = rank - half * 8u;
            const uint32_t tb = 16u * x_tile_b;
            if ((lh & 1u) == 0u) {
                for (uint32_t off = 0u; off < tb; off += 16384u) {
                    const uint32_t ch = (tb - off > 16384u) ? 16384u : (tb - off);
                    noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + lh * tb + off, kPfFaQIn + off, ch);
                }
                noc0_wait_writes();
            } else {
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                for (uint32_t off = 0u; off < tb; off += 16384u) {
                    const uint32_t ch = (tb - off > 16384u) ? 16384u : (tb - off);
                    noc1_write_l1_nb(c.core0_noc0, Q4_X_ACT_ADDR + lh * tb + off, kPfFaQIn + off, ch, wr1);
                }
                noc1_wait_writes(wr1);
            }
        }
        sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, 128u * x_tile_b);
        run_mvmul_mt_range(c.dram_noc0, L.mix_out_dram + half * (128u * wfmt_tb(L.mix_out_fmt)), os0, os1, 128u,
                           Q4_FA_Q_DIM * wfmt_mul(L.mix_out_fmt), L.mix_out_fmt, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, half);
        if (half == 0u) sync_chip();
    }
    pf_inject_hc(M_sc, R_sc, 0u, Q4_AUX_L1_ADDR + 0x5000u);
}

// Phase A tail per sub-chunk: Router + Shared Expert (MVMUL_MT) -> save routes + inject shared into X_HC!
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_router_and_shared(const volatile Q4LayerDesc &L,
                                                                            uint32_t sc, uint32_t M_sc, uint32_t rg) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    const uint32_t R_sc = rg * 8u;
    const uint32_t x_tile_b = rg * 256u;
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);

    // 1. Save ONLY bank's 16 strips of mixed[sc] (M_sc * 512 B -> 8x less DRAM!) to LOCAL bank Q4_PF_MIXED_BASE!
    const uint32_t tr0 = wall_clock();
    if (c.bank_sub < 8u) {
        const uint32_t vc_m = bank & 3u;
        const uint32_t t0 = bank * 16u;
        uint32_t wr_m = PHYS_RD32(kNoc1WrAck);
        for (uint32_t r = c.bank_sub; r < M_sc; r += 8u) {
            const uint32_t tok = sc * Q4_PF_SUB_N + r;
            const uint32_t buf_l1 = Q4_AUX_L1_ADDR + ((r >> 3) & 1u) * 512u;
            if (r >= 16u) noc1_wait_writes(wr_m);
            auto *dst_m = (uint32_t *)buf_l1;
            const uint32_t row_off = r * 32u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                const auto *s = (const uint32_t *)(Q4_X_ACT_ADDR + (t0 + t) * x_tile_b + row_off);
                uint32_t *d = dst_m + t * 8u;
                d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
                d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
            }
            FENCE();
            noc1_write_nb(c.dram_noc1, c.scratch_dram_addr + Q4_PF_MIXED_BASE + tok * 512u, buf_l1, 512u, wr_m, vc_m);
        }
        noc1_wait_writes(wr_m);
    }
    // Also save inj[sc] to local bank Q4_PF_INJ_BASE (1 core/bank!)
    if (c.bank_sub == 0u) {
        noc1_write_sync(c.dram_noc1, c.scratch_dram_addr + Q4_PF_INJ_BASE + sc * Q4_PF_SUB_N * 16u,
                        kPfInj, M_sc * 16u, bank & 3u);
    }

    // 2. 32-core strided Router (bank_sub 0,1,4,5) + 32-core strided shared_gu (bank_sub 2,3,6,7) + 32-core shared_gate (8..11)!
    const uint32_t tr1 = wall_clock();
    if (c.core_rank == 0u) g_pf_sub[8] += (tr1 - tr0);
    constexpr uint32_t kPfRtrTokL1 = Q4_AUX_L1_ADDR + 0x3000u; // 1,024 B: [16 strips][16] FP32 for 1 token
    constexpr uint32_t kPfSgTokL1  = Q4_AUX_L1_ADDR + 0x3400u; // 128 B: [8 banks][4] FP32 for 1 token
    if (c.bank_sub == 0u || c.bank_sub == 1u || c.bank_sub == 4u || c.bank_sub == 5u) {
        const uint32_t s = c.bank_sub & 1u;
        const uint32_t q = (c.bank_sub >= 4u) ? 1u : 0u;
        const uint32_t rg0 = (rg * q) >> 1;
        const uint32_t rg1 = (rg * (q + 1u)) >> 1;
        const uint32_t rg_sub = rg1 - rg0;
        if (rg_sub > 0u) {
            run_mvmul_mt_range(c.dram_noc0, L.moe_router_dram, s, s + 1u, Q4_DIM >> 4, Q4_DIM * 32u,
                               Q4_WFMT_BF16_T, rg_sub, Q4_X_ACT_ADDR + rg0 * 256u, Q4_LOCAL_OUT_ADDR, 0u, rg);
            const uint32_t g = s * 8u + bank;
            const uint32_t r0 = rg0 * 8u;
            const uint32_t r_end = (rg1 * 8u < M_sc) ? (rg1 * 8u) : M_sc;
            for (uint32_t r = r0; r < r_end; ++r) {
                noc0_write_nb(c.all_coords[r], kPfRtrTokL1 + g * 64u, Q4_LOCAL_OUT_ADDR + (r - r0) * 64u, 64u);
            }
            noc0_wait_writes();
        }
    } else if (c.bank_sub == 2u || c.bank_sub == 3u || c.bank_sub == 6u || c.bank_sub == 7u) {
        const uint32_t half = c.bank_sub & 1u; // 0 -> strips 0..4, 1 -> strips 4..8 (FULL 4-strip N-block!)
        const uint32_t q = (c.bank_sub >= 6u) ? 1u : 0u;
        const uint32_t rg0 = (rg * q) >> 1;
        const uint32_t rg1 = (rg * (q + 1u)) >> 1;
        const uint32_t rg_sub = rg1 - rg0;
        if (rg_sub > 0u) {
            const uint32_t R_sub = rg_sub * 8u;
            const uint32_t r0 = rg0 * 8u;
            const uint32_t r1 = rg1 * 8u;
            const uint32_t m_sub = (M_sc <= r0) ? 0u : ((M_sc < r1) ? (M_sc - r0) : (r1 - r0));
            const uint32_t x_tb_sub = rg_sub * 256u;
            run_mvmul_mt_range(c.dram_noc0, L.moe_shared_gu_dram, half * 4u, half * 4u + 4u, Q4_DIM >> 4,
                               Q4_DIM * wfmt_mul(L.shared_fmt), L.shared_fmt, rg_sub, Q4_X_ACT_ADDR + rg0 * 256u, Q4_LOCAL_OUT_ADDR, 0u, rg);
            FENCE();
            run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, Q4_LOCAL_OUT_ADDR, Q4_AUX_L1_ADDR + 0x2000u, R_sub >> 2, 3u, 2u);
            if (m_sub < R_sub) {
                for (uint32_t pl = 0u; pl < 2u; ++pl) {
                    auto *z = (uint32_t *)(Q4_AUX_L1_ADDR + 0x2000u + pl * x_tb_sub + m_sub * 32u);
                    const uint32_t nzw = (R_sub - m_sub) * 8u;
                    for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
                }
                FENCE();
            }
            for (uint32_t pl = 0u; pl < 2u; ++pl) {
                const uint32_t gp = (half * 2u + pl) * 8u + bank;
                noc0_write_nb(c.core0_noc0, kPfShH + gp * x_tile_b + rg0 * 256u,
                              Q4_AUX_L1_ADDR + 0x2000u + pl * x_tb_sub, x_tb_sub);
            }
            noc0_wait_writes();
        }
    } else if (c.bank_sub >= 8u && c.bank_sub < 12u) {
        // 32-core (4 cores/bank) x 4-worker shared_gate (16 rows/core!)
        const uint32_t sg_id = c.bank_sub - 8u;
        const uint32_t r0 = sg_id * 16u;
        if (r0 < M_sc) {
            const uint32_t r1 = (r0 + 16u < M_sc) ? (r0 + 16u) : M_sc;
            noc0_read_fast(c.dram_noc0, L.moe_shared_gate_dram, Q4_W_RING_ADDR, Q4_DIM_SPB * 64u);
            {
                volatile Q4Mailbox &m = mb();
                m.x_act_addr = Q4_X_ACT_ADDR;
                m.w_base_l1 = Q4_W_RING_ADDR;
                m.out_base_l1 = Q4_AUX_L1_ADDR + 0x2000u;
                m.w_ring_slots = bank;
                m.w_ring_stride = x_tile_b;
                m.num_strips = r0;
                m.num_sub = r1;
                pf_workers_wait(pf_workers_go_async(18u)); // PF_RTR_SH_GATE
            }
            for (uint32_t r = r0; r < r1; ++r) {
                noc0_write_nb(c.all_coords[r], kPfSgTokL1 + bank * 16u, Q4_AUX_L1_ADDR + 0x2000u + (r - r0) * 16u, 16u);
            }
            noc0_wait_writes();
        }
    }
    sync_chip();
    if (c.core_rank == 0u) g_pf_sub[9] += (wall_clock() - tr1);

    // 2b. 64-core PARALLEL Top-8 + softmax + shared_gate (1 core per token r = core_rank!)
    if (c.core_rank < M_sc) {
        const uint32_t r = c.core_rank;
        const auto *logits = (const float *)kPfRtrTokL1;
        uint32_t top_id[Q4_TOP_K];
        float top_val[Q4_TOP_K];
        for (uint32_t k = 0u; k < Q4_TOP_K; ++k) { top_id[k] = 0u; top_val[k] = -1e30f; }
        float min_top = -1e30f;
        uint32_t min_pos = 0u;
        for (uint32_t e = 0u; e < Q4_NUM_EXPERTS; ++e) {
            const float v = logits[e];
            if (v > min_top) {
                top_val[min_pos] = v;
                top_id[min_pos] = e;
                min_top = top_val[0];
                min_pos = 0u;
                for (uint32_t j = 1u; j < Q4_TOP_K; ++j) {
                    if (top_val[j] < min_top) { min_top = top_val[j]; min_pos = j; }
                }
            }
        }
        float mx = top_val[0];
        for (uint32_t k = 1u; k < Q4_TOP_K; ++k) if (top_val[k] > mx) mx = top_val[k];
        auto *rt = (Q4PfRoute *)(Q4_AUX_L1_ADDR + 0x3500u);
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < Q4_TOP_K; ++k) {
            const float p = gl_rv::fast_expf(top_val[k] - mx);
            rt->exp_id[k] = uint16_t(top_id[k]);
            rt->exp_w[k] = p;
            wsum += p;
        }
        const float inv_w = (wsum > 0.0f) ? gl_rv::fast_rcp(wsum) : 0.0f;
        for (uint32_t k = 0u; k < Q4_TOP_K; ++k) rt->exp_w[k] *= inv_w;
        float sgt = 0.0f;
        for (uint32_t b = 0u; b < 8u; ++b) sgt += ((const float *)(kPfSgTokL1 + b * 16u))[0];
        const float sgv = fast_sigmoid_bf16(sgt);
        rt->shared_gate = sgv;
        auto *sg_tx = (float *)(Q4_AUX_L1_ADDR + 0x3580u);
        sg_tx[0] = sgv; sg_tx[1] = 0.0f; sg_tx[2] = 0.0f; sg_tx[3] = 0.0f;
        FENCE();
        noc1_write_sync(ch0_w, c.scratch_dram_addr + Q4_PF_ROUTE_BASE + (sc * Q4_PF_SUB_N + r) * sizeof(Q4PfRoute),
                        Q4_AUX_L1_ADDR + 0x3500u, sizeof(Q4PfRoute), r & 3u);
        noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + r * 16u, Q4_AUX_L1_ADDR + 0x3580u, 16u);
    }
    sync_chip_then_root([&]() {
        auto *sh_g = (float *)kPfShGate;
        for (uint32_t r = 0u; r < M_sc; ++r) sh_g[r] = ((const float *)(Q4_REDUCE_BUF_ADDR + r * 16u))[0];
        FENCE();
        noc0_mcast_all(kPfShH, kPfShH, 32u * x_tile_b);
        noc0_mcast_all(kPfShGate, kPfShGate, M_sc * 4u);
    });
    const uint32_t tr2 = wall_clock();

    // 3. shared_dn via MVMUL_MT -> fused scale by shared_gate & inject into kPfXHc!
    run_mvmul_mt_range(c.dram_noc0, L.moe_shared_dn_dram, ds0, ds1, Q4_MOE_INTER >> 4, Q4_MOE_INTER * wfmt_mul(L.shared_fmt),
                       L.shared_fmt, rg, kPfShH, Q4_LOCAL_OUT_ADDR);
    pf_inject_hc(M_sc, R_sc, kPfShGate);
    if (c.core_rank == 0u) g_pf_sub[10] += (wall_clock() - tr2);
}

#include "q4_prefill_pair_impl.h"

// Phase B: Expert-Batched Routed MoE ONCE per layer across ALL N <= 1024 tokens (or L1-resident B32 when l1_xhc=true!)
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_moe_batched(const volatile Q4LayerDesc &L, uint32_t N,
                                                                      bool l1_xhc = false) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t moe_acc_l1 = l1_xhc ? (Q4_W_RING_ADDR + 0x48000u) : kPfMoeAcc;
    const uint32_t exp_h_l1   = l1_xhc ? (Q4_W_RING_ADDR + 0x50000u) : kPfExpH;

    // 1. Core 0 builds compacted Q4PfExpHdr + Q4PfExpIndex in ONE DRAM read into Q4_W_RING_ADDR & mcasts!
    //    Meanwhile DN cores zero L1 moe_acc_l1 in 4 workers -O3 (12 cores x 4 strips for N<=1024; 15 cores x 2 strips for N>1024!)
    const bool is_2k = (N > 1024u);
    const uint32_t tm_i0 = wall_clock();
    if (c.bank_sub < (is_2k ? 15u : 12u)) {
        volatile Q4Mailbox &m = mb();
        m.out_base_l1 = moe_acc_l1;
        m.num_strips = (is_2k ? 2u : 4u) * N * 16u;
        pf_workers_wait(pf_workers_go_async(20u)); // PF_ZERO_U32
    }
    sync_chip_then_root([&]() {
        noc0_read_fast(ch0, c.scratch_dram_addr + Q4_PF_ROUTE_BASE, Q4_W_RING_ADDR, N * sizeof(Q4PfRoute));
        auto *wb = (volatile uint32_t *)(Q4_W_RING_ADDR + 0x20000u);
        wb[0] = 0u; wb[1] = 0u; wb[2] = 0u; wb[3] = 0u;
        {
            volatile Q4Mailbox &m = mb();
            m.x_act_addr = Q4_W_RING_ADDR;
            m.w_base_l1 = Q4_W_RING_ADDR + 0x20000u; // scratch: wbar[4] + cnt_w[4][256] + off_w[4][256] (4.1 KiB)
            m.out_base_l1 = kPfExpHdrL1;
            m.vec_src0 = kPfExpIdxL1 + offsetof(Q4PfExpIndex, tok);
            m.vec_src1 = kPfExpIdxL1 + offsetof(Q4PfExpIndex, wt);
            m.num_strips = N;
            pf_workers_wait(pf_workers_go_async(21u)); // 4-worker -O2 parallel PF_MOE_BUILD_IDX!
        }
        FENCE();
        noc0_mcast_all(kPfExpHdrL1, kPfExpHdrL1, sizeof(Q4PfExpHdr));
        noc0_mcast_all(kPfExpIdxL1, kPfExpIdxL1, sizeof(Q4PfExpIndex));
    });
    if (c.core_rank == 0u) g_pf_sub[11] += (wall_clock() - tm_i0);

    // 2. Flatten & 8-bucket sort active (eid, off, m <= 64) tasks by rg DESCENDING (eliminates wave load imbalance!)
    const auto *hdr = (const Q4PfExpHdr *)kPfExpHdrL1;
    const auto *idx = (const Q4PfExpIndex *)kPfExpIdxL1;
    struct ExpTask { uint16_t eid; uint16_t off; uint8_t m; uint8_t rg; };
    auto *tasks = (ExpTask *)Q4_KV_SCRATCH_ADDR;
    auto *raw_tasks = (ExpTask *)(Q4_KV_SCRATCH_ADDR + 0x1000u);
    uint32_t n_tasks = 0u;
    uint16_t bcnt[9]{};
    for (uint32_t e = 0u; e < Q4_NUM_EXPERTS; ++e) {
        const uint32_t cnt = hdr->cnt[e];
        if (cnt == 0u) continue;
        uint32_t o = hdr->off[e];
        uint32_t rem = cnt;
        while (rem > 0u) {
            const uint32_t m = (rem > 64u) ? 64u : rem;
            const uint32_t rg = (m + 7u) >> 3;
            raw_tasks[n_tasks++] = {uint16_t(e), uint16_t(o), uint8_t(m), uint8_t(rg)};
            ++bcnt[rg];
            o += m;
            rem -= m;
        }
    }
    uint16_t boff[9]{};
    uint16_t acc_o = 0u;
    for (uint32_t rg_b = 8u; rg_b >= 1u; --rg_b) {
        boff[rg_b] = acc_o;
        acc_o = uint16_t(acc_o + bcnt[rg_b]);
    }
    for (uint32_t i = 0u; i < n_tasks; ++i) {
        tasks[boff[raw_tasks[i].rg]++] = raw_tasks[i];
    }

    const uint32_t vc_rd = c.bank_sub & 3u;
    uint32_t ti = 0u;
    while (ti < n_tasks) {
        // Pack wave: up to 15 tasks with sum(rg) <= 32 (homogeneous rg because sorted descending!)
        uint32_t nw = 0u, sum_rg = 0u;
        uint32_t h_off[16]{};
        while (ti + nw < n_tasks && nw < 15u && (sum_rg + tasks[ti + nw].rg) <= 32u) {
            h_off[nw] = sum_rg * 8192u;
            sum_rg += tasks[ti + nw].rg;
            ++nw;
        }

        // 2a-1. Strip-Sharded 8/16-Core MoE Gather + Mini-Transpose + L1 All-Gather (8x-16x less DRAM & transpose!)
        const bool split2 = (nw <= 7u);
        const uint32_t active_gu = split2 ? (nw * 2u) : nw;
        const uint32_t tg_g0 = wall_clock();
        if (c.bank_sub < active_gu) {
            const uint32_t wi = split2 ? (c.bank_sub >> 1) : c.bank_sub;
            const uint32_t sub_p = split2 ? (c.bank_sub & 1u) : 0u;
            const uint32_t n_ch = split2 ? 8u : 16u;
            const uint32_t strip_base = bank * 16u + (split2 ? (sub_p * 8u) : 0u);
            const uint32_t tok_b = n_ch * 32u; // 256 B (split2) or 512 B (!split2)
            const uint32_t tok_off = (split2 && sub_p) ? 256u : 0u;
            const ExpTask &tk = tasks[ti + wi];
            const uint32_t rg_e = tk.rg;
            const uint32_t R_e = rg_e * 8u;
            const uint32_t x_tb = rg_e * 256u;
            const uint32_t mixed_base = c.scratch_dram_addr + Q4_PF_MIXED_BASE + tok_off;

            // Dual-NOC pipelined DRAM burst into Q4_W_RING_ADDR (even r on NOC0, odd r on NOC1 -> 2x gather BW!)
            uint32_t rd0_iss = PHYS_RD32(kNoc0RdResp);
            uint32_t rd1_iss = PHYS_RD32(kNoc1RdResp);
            for (uint32_t r = 0u; r < tk.m; ++r) {
                const uint32_t src_off = mixed_base + uint32_t(idx->tok[tk.off + r]) * 512u;
                const uint32_t dst_off = Q4_W_RING_ADDR + r * tok_b;
                if ((r & 1u) == 0u) {
                    while ((uint32_t)(rd0_iss - PHYS_RD32(kNoc0RdResp)) >= 12u) {}
                    noc0_read_raw(c.dram_noc0, src_off, dst_off, tok_b, 6u, vc_rd);
                    ++rd0_iss;
                } else {
                    while ((uint32_t)(rd1_iss - PHYS_RD32(kNoc1RdResp)) >= 12u) {}
                    noc1_read_raw(c.dram_noc1, src_off, dst_off, tok_b, 6u, vc_rd);
                    ++rd1_iss;
                }
            }
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0_iss) < 0) {}
            while (!noc_id_idle(kNoc0, 6u)) {}
            while (PHYS_RD32(kNoc1 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc1RdResp) - rd1_iss) < 0) {}
            while (!noc_id_idle(kNoc1, 6u)) {}
            FENCE();

            const uint32_t my_x_off = strip_base * x_tb;
            const uint32_t my_x_l1 = Q4_X_ACT_ADDR + my_x_off;
            {
                volatile Q4Mailbox &m = mb();
                m.x_act_addr = Q4_W_RING_ADDR;
                m.out_base_l1 = my_x_l1;
                m.num_strips = n_ch;
                m.num_sub = tk.m;
                m.num_rows = R_e;
                m.w_ring_stride = x_tb;
                pf_workers_wait(pf_workers_go_async(4u)); // PF_MOE_TRANSPOSE (8 or 16 strips only!)
            }

            // Staggered Dual-NOC L1-to-L1 All-Gather (zero 7:1 / 15:1 receiver collisions!)
            const uint32_t chunk_b = n_ch * x_tb;
            uint32_t wr1_ag = PHYS_RD32(kNoc1WrAck);
            bool used_n1 = false;
            if (split2) {
                for (uint32_t step = 0u; step < 8u; ++step) {
                    const uint32_t db = (bank + step) & 7u;
                    for (uint32_t sp = 0u; sp < 2u; ++sp) {
                        const uint32_t p = sub_p ^ sp;
                        if (step == 0u && sp == 0u) continue;
                        const uint32_t dst_c = c.all_coords[(wi * 2u + p) * 8u + db];
                        if ((step & 1u) == 0u) {
                            noc0_write_nb(dst_c, my_x_l1, my_x_l1, chunk_b);
                        } else {
                            noc1_write_l1_nb(dst_c, my_x_l1, my_x_l1, chunk_b, wr1_ag);
                            used_n1 = true;
                        }
                    }
                }
            } else {
                for (uint32_t step = 1u; step < 8u; ++step) {
                    const uint32_t db = (bank + step) & 7u;
                    const uint32_t dst_c = c.all_coords[wi * 8u + db];
                    for (uint32_t off = 0u; off < chunk_b; off += 16384u) {
                        const uint32_t ch = (chunk_b - off > 16384u) ? 16384u : (chunk_b - off);
                        if ((step & 1u) == 0u) {
                            noc0_write_nb(dst_c, my_x_l1 + off, my_x_l1 + off, ch);
                        } else {
                            noc1_write_l1_nb(dst_c, my_x_l1 + off, my_x_l1 + off, ch, wr1_ag);
                            used_n1 = true;
                        }
                    }
                }
            }
            noc0_wait_writes();
            if (used_n1) noc1_wait_writes(wr1_ag);
        }
        sync_chip();
        const uint32_t tg_g1 = wall_clock();
        if (c.core_rank == 0u) g_pf_sub[12] += (tg_g1 - tg_g0);

        // 2a-2. GU across all 120 cores: FULL 4-strip MVMUL_MT blocks!
        if (c.bank_sub < active_gu) {
            const uint32_t wi = split2 ? (c.bank_sub >> 1) : c.bank_sub;
            const uint32_t s_lo = split2 ? ((c.bank_sub & 1u) * 4u) : 0u;
            const uint32_t s_hi = split2 ? (s_lo + 4u) : 8u;
            const uint32_t n_pairs = (s_hi - s_lo) >> 1;
            const uint32_t pair0 = s_lo >> 1;
            const ExpTask &tk = tasks[ti + wi];
            const uint32_t rg_e = tk.rg;
            const uint32_t R_e = rg_e * 8u;
            const uint32_t x_tb = rg_e * 256u;

            const uint32_t gu_base = L.moe_exp_gu_dram + uint32_t(tk.eid) * L.moe_exp_gu_stride;
            run_mvmul_mt_range(c.dram_noc0, gu_base, s_lo, s_hi, Q4_DIM >> 4, Q4_DIM * 9u,
                               Q4_WFMT_BFP4_NT, rg_e, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR);
            FENCE();
            run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, Q4_LOCAL_OUT_ADDR, Q4_AUX_L1_ADDR + 0x2000u, R_e >> 2, 3u, n_pairs);
            if (tk.m < R_e) {
                for (uint32_t pl = 0u; pl < n_pairs; ++pl) {
                    auto *z = (uint32_t *)(Q4_AUX_L1_ADDR + 0x2000u + pl * x_tb + tk.m * 32u);
                    const uint32_t nzw = (R_e - tk.m) * 8u;
                    for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
                }
                FENCE();
            }
            if ((bank & 1u) == 0u) {
                for (uint32_t pl = 0u; pl < n_pairs; ++pl) {
                    const uint32_t gp = (pair0 + pl) * 8u + bank;
                    noc0_write_nb(c.core0_noc0, exp_h_l1 + h_off[wi] + gp * x_tb, Q4_AUX_L1_ADDR + 0x2000u + pl * x_tb, x_tb);
                }
                noc0_wait_writes();
            } else {
                uint32_t wr1_h = PHYS_RD32(kNoc1WrAck);
                for (uint32_t pl = 0u; pl < n_pairs; ++pl) {
                    const uint32_t gp = (pair0 + pl) * 8u + bank;
                    noc1_write_l1_nb(c.core0_noc0, exp_h_l1 + h_off[wi] + gp * x_tb, Q4_AUX_L1_ADDR + 0x2000u + pl * x_tb, x_tb, wr1_h);
                }
                noc1_wait_writes(wr1_h);
            }
            if (c.core_rank == 0u) g_pf_sub[13] += (wall_clock() - tg_g1);
        }

        // Dual-NOC mcast wave H (<= 256 KiB) to all 120 cores!
        sync_chip_mcast_dual(exp_h_l1, exp_h_l1, sum_rg * 8192u);
        const uint32_t td_0 = wall_clock();

        // 2b. DN: 15 cores/bank x (1 primary + 1/15 strip-15) for N>1024 (ALL 120 cores!); 12 cores/bank x 4 strips (3 cohorts) for N<=1024!
        if (is_2k) {
            if (c.bank_sub < 15u) {
                const uint32_t s_pri = c.bank_sub; // primary strip 0..14
                for (uint32_t wi = 0u; wi < nw; ++wi) {
                    const uint32_t g_wi = ti + wi;
                    const ExpTask &tk = tasks[g_wi];
                    const uint32_t rg_e = tk.rg;
                    const uint32_t R_e = rg_e * 8u;
                    const uint32_t dn_base = L.moe_exp_dn_dram + uint32_t(tk.eid) * L.moe_exp_dn_stride;
                    run_mvmul_mt_range(c.dram_noc0, dn_base, s_pri, s_pri + 1u, Q4_MOE_INTER >> 4, Q4_MOE_INTER * 9u,
                                       Q4_WFMT_BFP4_NT, rg_e, exp_h_l1 + h_off[wi], Q4_LOCAL_OUT_ADDR);
                    {
                        volatile Q4Mailbox &m = mb();
                        m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                        m.out_base_l1 = moe_acc_l1;
                        m.vec_src0 = kPfExpIdxL1 + offsetof(Q4PfExpIndex, tok) + tk.off * sizeof(uint16_t);
                        m.vec_src1 = kPfExpIdxL1 + offsetof(Q4PfExpIndex, wt) + tk.off * sizeof(uint16_t);
                        m.w_ring_slots = 1u;
                        m.num_strips = N;
                        m.num_sub = tk.m;
                        m.num_rows = R_e;
                        pf_workers_wait(pf_workers_go_async(19u)); // PF_MOE_DN_ACC (4 workers/strip!)
                    }
                    if ((g_wi % 15u) == s_pri) {
                        run_mvmul_mt_range(c.dram_noc0, dn_base, 15u, 16u, Q4_MOE_INTER >> 4, Q4_MOE_INTER * 9u,
                                           Q4_WFMT_BFP4_NT, rg_e, exp_h_l1 + h_off[wi], Q4_LOCAL_OUT_ADDR);
                        {
                            volatile Q4Mailbox &m = mb();
                            m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                            m.out_base_l1 = moe_acc_l1 + N * 64u;
                            m.vec_src0 = kPfExpIdxL1 + offsetof(Q4PfExpIndex, tok) + tk.off * sizeof(uint16_t);
                            m.vec_src1 = kPfExpIdxL1 + offsetof(Q4PfExpIndex, wt) + tk.off * sizeof(uint16_t);
                            m.w_ring_slots = 1u;
                            m.num_strips = N;
                            m.num_sub = tk.m;
                            m.num_rows = R_e;
                            pf_workers_wait(pf_workers_go_async(19u)); // PF_MOE_DN_ACC strip 15 partial!
                        }
                    }
                }
            }
        } else if (c.bank_sub < 12u) {
            const uint32_t g = c.bank_sub & 3u;      // strips g*4 .. g*4+4
            const uint32_t cohort = c.bank_sub >> 2; // 0, 1, 2
            for (uint32_t wi = cohort; wi < nw; wi += 3u) {
                const ExpTask &tk = tasks[ti + wi];
                const uint32_t rg_e = tk.rg;
                const uint32_t R_e = rg_e * 8u;
                const uint32_t dn_base = L.moe_exp_dn_dram + uint32_t(tk.eid) * L.moe_exp_dn_stride;
                run_mvmul_mt_range(c.dram_noc0, dn_base, g * 4u, g * 4u + 4u, Q4_MOE_INTER >> 4, Q4_MOE_INTER * 9u,
                                   Q4_WFMT_BFP4_NT, rg_e, exp_h_l1 + h_off[wi], Q4_LOCAL_OUT_ADDR);
                {
                    volatile Q4Mailbox &m = mb();
                    m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                    m.out_base_l1 = moe_acc_l1;
                    m.vec_src0 = kPfExpIdxL1 + offsetof(Q4PfExpIndex, tok) + tk.off * sizeof(uint16_t);
                    m.vec_src1 = kPfExpIdxL1 + offsetof(Q4PfExpIndex, wt) + tk.off * sizeof(uint16_t);
                    m.w_ring_slots = 4u;
                    m.num_strips = N;
                    m.num_sub = tk.m;
                    m.num_rows = R_e;
                    pf_workers_wait(pf_workers_go_async(19u)); // PF_MOE_DN_ACC (4 workers -O3, 1 strip/worker!)
                }
            }
        }
        sync_chip();
        if (c.core_rank == 0u) g_pf_sub[14] += (wall_clock() - td_0);
        ti += nw;
    }

    // 3. Reduction & X_HC inject!
    const uint32_t trd_0 = wall_clock();
    const uint32_t n_sc = (N + Q4_PF_SUB_N - 1u) / Q4_PF_SUB_N;
    if (is_2k) {
        // 3-step dual-NOC HW SFPU 3-way tree reduce of strip 15 across bank_sub=0..14 into bank_sub==0!
        const uint32_t s15_l1 = moe_acc_l1 + N * 64u;
        const uint32_t s15_bytes = N * 64u;
        const uint32_t s15_floats = N * 16u;
        auto send_s15 = [&](uint32_t dst_sub, uint32_t dst_l1, bool use_n1) {
            const uint32_t dc = c.all_coords[dst_sub * 8u + bank];
            if (!use_n1) {
                for (uint32_t off = 0u; off < s15_bytes; off += 16384u) {
                    const uint32_t ch = (s15_bytes - off > 16384u) ? 16384u : (s15_bytes - off);
                    noc0_write_nb(dc, dst_l1 + off, s15_l1 + off, ch);
                }
                noc0_wait_writes();
            } else {
                uint32_t wr1_r = PHYS_RD32(kNoc1WrAck);
                for (uint32_t off = 0u; off < s15_bytes; off += 16384u) {
                    const uint32_t ch = (s15_bytes - off > 16384u) ? 16384u : (s15_bytes - off);
                    noc1_write_l1_nb(dc, dst_l1 + off, s15_l1 + off, ch, wr1_r);
                }
                noc1_wait_writes(wr1_r);
            }
        };
        auto add3_s15 = [&]() {
            if ((s15_floats & 63u) == 0u) {
                run_sfpu_sigmul(Q4_X_ACT_ADDR, exp_h_l1, s15_l1, s15_floats >> 6, 2u);
            } else {
                volatile Q4Mailbox &m = mb();
                m.x_act_addr = Q4_X_ACT_ADDR;
                m.w_base_l1 = exp_h_l1;
                m.out_base_l1 = s15_l1;
                m.num_strips = s15_floats;
                pf_workers_wait(pf_workers_go_async(6u));
            }
        };
        // Step A: 5..9 -> 0..4 (NOC0, X_ACT), 10..14 -> 0..4 (NOC1, exp_h_l1)
        if (c.bank_sub >= 5u && c.bank_sub < 10u) send_s15(c.bank_sub - 5u, Q4_X_ACT_ADDR, false);
        else if (c.bank_sub >= 10u && c.bank_sub < 15u) send_s15(c.bank_sub - 10u, exp_h_l1, true);
        sync_chip();
        if (c.bank_sub < 5u) add3_s15();
        sync_chip();
        // Step B: 1 -> 0 (NOC0, X_ACT), 2 -> 0 (NOC1, exp_h_l1)
        if (c.bank_sub == 1u) send_s15(0u, Q4_X_ACT_ADDR, false);
        else if (c.bank_sub == 2u) send_s15(0u, exp_h_l1, true);
        sync_chip();
        if (c.bank_sub == 0u) add3_s15();
        sync_chip();
        // Step C: 3 -> 0 (NOC0, X_ACT), 4 -> 0 (NOC1, exp_h_l1)
        if (c.bank_sub == 3u) send_s15(0u, Q4_X_ACT_ADDR, false);
        else if (c.bank_sub == 4u) send_s15(0u, exp_h_l1, true);
        sync_chip();
        if (c.bank_sub == 0u) add3_s15();

        // Scatter reduced strip-15 sub-chunks (n_sc <= 32) across bank_sub=0..14 so ALL 15 cores share strip-15 X_HC inject!
        const uint32_t s15_sc_lo = (c.bank_sub < 15u) ? ((c.bank_sub * n_sc) / 15u) : 0u;
        const uint32_t s15_sc_hi = (c.bank_sub < 15u) ? (((c.bank_sub + 1u) * n_sc) / 15u) : 0u;
        if (c.bank_sub == 0u) {
            uint32_t wr1_sc = PHYS_RD32(kNoc1WrAck);
            for (uint32_t dst_sub = 1u; dst_sub < 15u; ++dst_sub) {
                const uint32_t lo = (dst_sub * n_sc) / 15u;
                const uint32_t hi = ((dst_sub + 1u) * n_sc) / 15u;
                if (lo >= hi) continue;
                const uint32_t t_lo = lo * Q4_PF_SUB_N;
                const uint32_t t_hi = (hi * Q4_PF_SUB_N < N) ? (hi * Q4_PF_SUB_N) : N;
                const uint32_t bytes = (t_hi - t_lo) * 64u;
                const uint32_t dc = c.all_coords[dst_sub * 8u + bank];
                if ((dst_sub & 1u) != 0u) {
                    noc0_write_nb(dc, Q4_X_ACT_ADDR + t_lo * 64u, s15_l1 + t_lo * 64u, bytes);
                } else {
                    noc1_write_l1_nb(dc, Q4_X_ACT_ADDR + t_lo * 64u, s15_l1 + t_lo * 64u, bytes, wr1_sc);
                }
            }
            noc0_wait_writes();
            noc1_wait_writes(wr1_sc);
        }
        sync_chip();

        // 15-core/bank double-buffered X_HC inject: each core injects its 1 primary strip + ~2 sub-chunks of strip 15!
        if (c.bank_sub < 15u) {
            const uint32_t s_pri = c.bank_sub;
            const uint32_t vc_x = c.bank_sub & 3u;
            constexpr uint32_t kXBuf[2]   = {Q4_W_RING_ADDR + 0x00000u, Q4_W_RING_ADDR + 0x08000u};
            constexpr uint32_t kInjBuf[2] = {Q4_AUX_L1_ADDR + 0x0000u, Q4_AUX_L1_ADDR + 0x0800u};
            auto run_inj_strip = [&](uint32_t strip_idx, uint32_t acc_src, uint32_t sc0, uint32_t sc1) {
                if (sc0 >= sc1) return;
                uint32_t rd_x = PHYS_RD32(kNoc0RdResp);
                uint32_t wr_x = PHYS_RD32(kNoc1WrAck);
                uint32_t prev_wr_tgt[2]{};
                bool buf_wr_busy[2]{false, false};
                auto issue_sc_read1 = [&](uint32_t sc_i, uint32_t bi) -> uint32_t {
                    const uint32_t t0 = sc_i * Q4_PF_SUB_N;
                    const uint32_t m_s = (N - t0 < Q4_PF_SUB_N) ? (N - t0) : Q4_PF_SUB_N;
                    const uint32_t xd = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc_i * 262144u + strip_idx * 16384u;
                    const uint32_t tag = 4u + bi;
                    noc0_read_raw(c.dram_noc0, xd, kXBuf[bi], 16384u, tag, vc_x); ++rd_x;
                    noc0_read_raw(c.dram_noc0, c.scratch_dram_addr + Q4_PF_INJ_BASE + sc_i * Q4_PF_SUB_N * 16u,
                                  kInjBuf[bi], m_s * 16u, tag, vc_x); ++rd_x;
                    return rd_x;
                };
                uint32_t cur_bi = 0u;
                uint32_t cur_rd_tgt = issue_sc_read1(sc0, cur_bi);
                for (uint32_t sc = sc0; sc < sc1; ++sc) {
                    const uint32_t cur_tag = 4u + cur_bi;
                    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - cur_rd_tgt) < 0 || !noc_id_idle(kNoc0, cur_tag)) {}
                    FENCE();
                    const uint32_t nxt_bi = cur_bi ^ 1u;
                    uint32_t nxt_rd_tgt = 0u;
                    if (sc + 1u < sc1) {
                        if (buf_wr_busy[nxt_bi]) {
                            while ((int32_t)(PHYS_RD32(kNoc1WrAck) - prev_wr_tgt[nxt_bi]) < 0) {}
                            buf_wr_busy[nxt_bi] = false;
                        }
                        nxt_rd_tgt = issue_sc_read1(sc + 1u, nxt_bi);
                    }
                    const uint32_t tok0 = sc * Q4_PF_SUB_N;
                    const uint32_t M_sc = (N - tok0 < Q4_PF_SUB_N) ? (N - tok0) : Q4_PF_SUB_N;
                    {
                        volatile Q4Mailbox &m = mb();
                        m.x_act_addr = acc_src;
                        m.w_base_l1 = kInjBuf[cur_bi];
                        m.out_base_l1 = kXBuf[cur_bi];
                        m.w_ring_slots = 1u;
                        m.num_strips = N;
                        m.num_sub = M_sc;
                        m.num_rows = tok0;
                        pf_workers_wait(pf_workers_go_async(7u)); // PF_MOE_INJ_XHC (1 strip!)
                    }
                    const uint32_t xhc_dram = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc * 262144u + strip_idx * 16384u;
                    noc1_write_nb(c.dram_noc1, xhc_dram, kXBuf[cur_bi], 16384u, wr_x, vc_x);
                    prev_wr_tgt[cur_bi] = wr_x;
                    buf_wr_busy[cur_bi] = true;
                    cur_bi = nxt_bi;
                    cur_rd_tgt = nxt_rd_tgt;
                }
                noc1_wait_writes(wr_x);
            };
            run_inj_strip(s_pri, moe_acc_l1, 0u, n_sc);
            run_inj_strip(15u, (s_pri == 0u) ? s15_l1 : Q4_X_ACT_ADDR, s15_sc_lo, s15_sc_hi);
        }
        if (c.core_rank == 0u) g_pf_sub[15] += (wall_clock() - trd_0);
        return;
    }

    const uint32_t acc_bytes = 4u * N * 64u;
    const uint32_t acc_floats = 4u * N * 16u;
    if (c.bank_sub >= 4u && c.bank_sub < 12u) {
        const uint32_t g = c.bank_sub & 3u;
        const uint32_t coh = c.bank_sub >> 2; // 1 or 2
        const uint32_t dst_c = c.all_coords[g * 8u + bank];
        const uint32_t dst_l1 = (coh == 1u) ? Q4_X_ACT_ADDR : exp_h_l1;
        if (coh == 1u) {
            for (uint32_t off = 0u; off < acc_bytes; off += 16384u) {
                const uint32_t ch = (acc_bytes - off > 16384u) ? 16384u : (acc_bytes - off);
                noc0_write_nb(dst_c, dst_l1 + off, moe_acc_l1 + off, ch);
            }
            noc0_wait_writes();
        } else {
            uint32_t wr1_r = PHYS_RD32(kNoc1WrAck);
            for (uint32_t off = 0u; off < acc_bytes; off += 16384u) {
                const uint32_t ch = (acc_bytes - off > 16384u) ? 16384u : (acc_bytes - off);
                noc1_write_l1_nb(dst_c, dst_l1 + off, moe_acc_l1 + off, ch, wr1_r);
            }
            noc1_wait_writes(wr1_r);
        }
    }
    sync_chip();
    if (c.bank_sub < 4u) {
        if ((acc_floats & 63u) == 0u) {
            run_sfpu_sigmul(Q4_X_ACT_ADDR, exp_h_l1, moe_acc_l1, acc_floats >> 6, 2u);
        } else {
            volatile Q4Mailbox &m = mb();
            m.x_act_addr = Q4_X_ACT_ADDR;
            m.w_base_l1 = exp_h_l1;
            m.out_base_l1 = moe_acc_l1;
            m.num_strips = acc_floats;
            pf_workers_wait(pf_workers_go_async(6u)); // Fused 3-way PF_MOE_ADD_ACC!
        }
    }
    const bool split_inj3 = (!l1_xhc && n_sc >= 3u);
    if (split_inj3 && c.bank_sub < 4u) {
        // Dual-NOC scatter of reduced moe_acc_l1 token slices to cohorts 1 (NOC0) and 2 (NOC1) for 3x parallel X_HC inject!
        const uint32_t g = c.bank_sub;
        const uint32_t sc1_lo = n_sc / 3u;
        const uint32_t sc2_lo = (2u * n_sc) / 3u;
        const uint32_t t1_lo = sc1_lo * Q4_PF_SUB_N;
        const uint32_t t2_lo = sc2_lo * Q4_PF_SUB_N;
        const uint32_t b1 = (t2_lo - t1_lo) * 64u;
        const uint32_t b2 = (N - t2_lo) * 64u;
        const uint32_t dst_c1 = c.all_coords[(4u + g) * 8u + bank];
        const uint32_t dst_c2 = c.all_coords[(8u + g) * 8u + bank];
        uint32_t wr1_s = PHYS_RD32(kNoc1WrAck);
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t sb = moe_acc_l1 + s * N * 64u;
            for (uint32_t off = 0u; off < b1; off += 16384u) {
                const uint32_t ch = (b1 - off > 16384u) ? 16384u : (b1 - off);
                noc0_write_nb(dst_c1, sb + t1_lo * 64u + off, sb + t1_lo * 64u + off, ch);
            }
            for (uint32_t off = 0u; off < b2; off += 16384u) {
                const uint32_t ch = (b2 - off > 16384u) ? 16384u : (b2 - off);
                noc1_write_l1_nb(dst_c2, sb + t2_lo * 64u + off, sb + t2_lo * 64u + off, ch, wr1_s);
            }
        }
        noc0_wait_writes();
        noc1_wait_writes(wr1_s);
    }
    sync_chip();

    if (l1_xhc) {
        if (c.bank_sub < 4u) {
            const uint32_t g = c.bank_sub;
            const uint32_t g_lo = g * 4u, g_hi = g_lo + 4u;
            const uint32_t bw = c.bank_workers;
            const uint32_t st_b = N * 64u;
            for (uint32_t sub = 0u; sub < bw; ++sub) {
                const uint32_t u0 = (Q4_DIM_SPB * sub) / bw;
                const uint32_t u1 = (Q4_DIM_SPB * (sub + 1u)) / bw;
                const uint32_t dst_c = c.all_coords[sub * 8u + bank];
                for (uint32_t ls = u0; ls < u1; ++ls) {
                    if (ls >= g_lo && ls < g_hi) {
                        noc0_write_nb(dst_c, Q4_LOCAL_OUT_ADDR + (ls - u0) * st_b,
                                      moe_acc_l1 + (ls - g_lo) * st_b, st_b);
                    }
                }
            }
            noc0_wait_writes();
        }
        sync_chip();
        uint32_t ds0 = 0u, ds1 = 0u;
        my_bank_range(Q4_DIM_SPB, ds0, ds1);
        const uint32_t ds_n = ds1 - ds0;
        const auto *y_loc = (const float *)Q4_LOCAL_OUT_ADDR;
        const auto *inj = (const float *)kPfInj;
        auto *x_hc = (float *)kPfXHc;
        for (uint32_t i = 0u; i < ds_n; ++i) {
            for (uint32_t r = 0u; r < N; ++r) {
                const float *yp = y_loc + (i * N + r) * 16u;
                for (uint32_t st = 0u; st < 4u; ++st) {
                    const float ig = inj[r * 4u + st];
                    float *xp = x_hc + ((i * 4u + st) * Q4_PF_SUB_N + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) xp[k] += yp[k] * ig;
                }
            }
        }
    } else if (c.bank_sub < (split_inj3 ? 12u : 4u)) {
        // 12-core/bank (3x parallel!) Double-buffered async X_HC read + PF_MOE_INJ_XHC + async write!
        const uint32_t g = c.bank_sub & 3u;
        const uint32_t coh = c.bank_sub >> 2;
        const uint32_t sc_lo = split_inj3 ? ((coh * n_sc) / 3u) : 0u;
        const uint32_t sc_hi = split_inj3 ? (((coh + 1u) * n_sc) / 3u) : n_sc;
        const uint32_t vc_x = c.bank_sub & 3u;
        constexpr uint32_t kXBuf[2]   = {Q4_W_RING_ADDR + 0x00000u, Q4_W_RING_ADDR + 0x10000u};
        constexpr uint32_t kInjBuf[2] = {Q4_AUX_L1_ADDR + 0x0000u, Q4_AUX_L1_ADDR + 0x0800u};
        uint32_t rd_x = PHYS_RD32(kNoc0RdResp);
        uint32_t wr_x = PHYS_RD32(kNoc1WrAck);
        uint32_t prev_wr_tgt[2]{};
        bool buf_wr_busy[2]{false, false};
        auto issue_sc_read = [&](uint32_t sc_i, uint32_t bi) -> uint32_t {
            const uint32_t t0 = sc_i * Q4_PF_SUB_N;
            const uint32_t m_s = (N - t0 < Q4_PF_SUB_N) ? (N - t0) : Q4_PF_SUB_N;
            const uint32_t xd = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc_i * 262144u + (g * 4u) * 16384u;
            const uint32_t tag = 4u + bi;
            for (uint32_t off = 0u; off < 65536u; off += 16384u) {
                noc0_read_raw(c.dram_noc0, xd + off, kXBuf[bi] + off, 16384u, tag, vc_x);
                ++rd_x;
            }
            noc0_read_raw(c.dram_noc0, c.scratch_dram_addr + Q4_PF_INJ_BASE + sc_i * Q4_PF_SUB_N * 16u,
                          kInjBuf[bi], m_s * 16u, tag, vc_x);
            ++rd_x;
            return rd_x;
        };
        if (sc_lo < sc_hi) {
            uint32_t cur_bi = 0u;
            uint32_t cur_rd_tgt = issue_sc_read(sc_lo, cur_bi);
            for (uint32_t sc = sc_lo; sc < sc_hi; ++sc) {
                const uint32_t cur_tag = 4u + cur_bi;
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - cur_rd_tgt) < 0 || !noc_id_idle(kNoc0, cur_tag)) {}
                FENCE();
                const uint32_t nxt_bi = cur_bi ^ 1u;
                uint32_t nxt_rd_tgt = 0u;
                if (sc + 1u < sc_hi) {
                    if (buf_wr_busy[nxt_bi]) {
                        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - prev_wr_tgt[nxt_bi]) < 0) {}
                        buf_wr_busy[nxt_bi] = false;
                    }
                    nxt_rd_tgt = issue_sc_read(sc + 1u, nxt_bi);
                }
                const uint32_t tok0 = sc * Q4_PF_SUB_N;
                const uint32_t M_sc = (N - tok0 < Q4_PF_SUB_N) ? (N - tok0) : Q4_PF_SUB_N;
                {
                    volatile Q4Mailbox &m = mb();
                    m.x_act_addr = moe_acc_l1;
                    m.w_base_l1 = kInjBuf[cur_bi];
                    m.out_base_l1 = kXBuf[cur_bi];
                    m.w_ring_slots = 4u;
                    m.num_strips = N;
                    m.num_sub = M_sc;
                    m.num_rows = tok0;
                    pf_workers_wait(pf_workers_go_async(7u)); // PF_MOE_INJ_XHC
                }
                const uint32_t xhc_dram = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc * 262144u + (g * 4u) * 16384u;
                for (uint32_t off = 0u; off < 65536u; off += 16384u) {
                    noc1_write_nb(c.dram_noc1, xhc_dram + off, kXBuf[cur_bi] + off, 16384u, wr_x, vc_x);
                }
                prev_wr_tgt[cur_bi] = wr_x;
                buf_wr_busy[cur_bi] = true;
                cur_bi = nxt_bi;
                cur_rd_tgt = nxt_rd_tgt;
            }
            noc1_wait_writes(wr_x);
        }
    }
    if (c.core_rank == 0u) g_pf_sub[15] += (wall_clock() - trd_0);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_prefill() {
    const volatile Q4DecCfg &c = cfg_ro();
    volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    const uint32_t N = cmd.num_rows;
    const uint32_t pos0 = cmd.pos[0];
    const uint32_t n_sc = (N + Q4_PF_SUB_N - 1u) / Q4_PF_SUB_N;
    const uint32_t t_step0 = wall_clock();
    uint32_t cyc_hc = 0u, cyc_ple = 0u, cyc_gdn = 0u, cyc_fa = 0u, cyc_gu = 0u, cyc_dn = 0u, cyc_lmh = 0u;
    if (rank == 0u) { for (uint32_t si = 0u; si < 16u; ++si) g_pf_sub[si] = 0u; }

    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    const uint32_t xhc_b = ds_n * 16384u; // 16 KiB (ds_n=1) or 32 KiB (ds_n=2)

    // 0. Init bank-sharded Q4_PF_XHC_BASE from host Q4_PF_XIN_BASE ([N][2048] FP32 -> replicate to 4 HC streams!)
    {
        auto *x_hc = (float *)kPfXHc;
        auto *tmp = (float *)Q4_AUX_L1_ADDR;
        for (uint32_t sc = 0u; sc < n_sc; ++sc) {
            const uint32_t tok0 = sc * Q4_PF_SUB_N;
            const uint32_t M_sc = (N - tok0 < Q4_PF_SUB_N) ? (N - tok0) : Q4_PF_SUB_N;
            for (uint32_t i = 0u; i < ds_n; ++i) {
                const uint32_t g = (ds0 + i) * 8u + bank;
                for (uint32_t r = 0u; r < M_sc; ++r) {
                    noc0_read_fast(ch0, c.scratch_dram_addr + Q4_PF_XIN_BASE + ((tok0 + r) * Q4_DIM + g * 16u) * 4u,
                                   Q4_AUX_L1_ADDR, 64u);
                    for (uint32_t st = 0u; st < 4u; ++st) {
                        float *dst = x_hc + ((i * 4u + st) * Q4_PF_SUB_N + r) * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = tmp[k];
                    }
                }
            }
            FENCE();
            const uint32_t xhc_dram = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc * 262144u + ds0 * 16384u;
            uint32_t wr_x = PHYS_RD32(kNoc1WrAck);
            for (uint32_t off = 0u; off < xhc_b; off += 16384u) {
                noc1_write_nb(c.dram_noc1, xhc_dram + off, kPfXHc + off, 16384u, wr_x, bank & 3u);
            }
            noc1_wait_writes(wr_x);
        }
    }
    sync_chip();

    // 1. 40 Transformer Layers: Phase A (128-token paired 2-pass MVMUL_MT or 64-token tail/PLE) + Phase B (MoE across all N!)
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        const volatile Q4LayerDesc &L = layer_ro(l);
        const bool is_ple = (l == 1u && L.ple_key_dram != 0u);
        for (uint32_t sc = 0u; sc < n_sc; ) {
            const uint32_t tok0 = sc * Q4_PF_SUB_N;
            if (!is_ple && sc + 1u < n_sc && (N - tok0) >= 128u) {
                const uint32_t xhc_dram0 = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc * 262144u + ds0 * 16384u;
                const uint32_t xhc_dram1 = c.scratch_dram_addr + Q4_PF_XHC_BASE + (sc + 1u) * 262144u + ds0 * 16384u;
                noc0_read_fast(c.dram_noc0, xhc_dram0, kPfXHc, xhc_b);
                noc0_read_fast(c.dram_noc0, xhc_dram1, kPfXHc1, xhc_b);
                {
                    const uint32_t t0 = wall_clock();
                    pf_run_hc_pair(L.ahc_norm_dram, L.ahc_w_down_k_dram, L.ahc_w_up_dram, L.ahc_w_inj_k_dram, true, false, L.hc_fmt);
                    if (rank == 0u) cyc_hc += (wall_clock() - t0);
                }
                if (L.is_full_attn) {
                    const uint32_t t0 = wall_clock();
                    pf_run_fa_pair(L, sc, pos0 + tok0);
                    if (rank == 0u) cyc_fa += (wall_clock() - t0);
                } else {
                    const uint32_t t0 = wall_clock();
                    pf_run_gdn_pair(L, sc == 0u, sc + 2u == n_sc);
                    if (rank == 0u) cyc_gdn += (wall_clock() - t0);
                }
                {
                    const uint32_t t0 = wall_clock();
                    pf_run_hc_pair(L.mhc_norm_dram, L.mhc_w_down_k_dram, L.mhc_w_up_dram, L.mhc_w_inj_k_dram, true, true, L.hc_fmt);
                    if (rank == 0u) cyc_hc += (wall_clock() - t0);
                }
                {
                    const uint32_t t0 = wall_clock();
                    pf_run_router_and_shared_pair(L, sc);
                    if (rank == 0u) cyc_gu += (wall_clock() - t0);
                }
                FENCE();
                uint32_t wr_x = PHYS_RD32(kNoc1WrAck);
                for (uint32_t off = 0u; off < xhc_b; off += 16384u) {
                    noc1_write_nb(c.dram_noc1, xhc_dram0 + off, kPfXHc + off, 16384u, wr_x, bank & 3u);
                    noc1_write_nb(c.dram_noc1, xhc_dram1 + off, kPfXHc1 + off, 16384u, wr_x, bank & 3u);
                }
                noc1_wait_writes(wr_x);
                sc += 2u;
                continue;
            }
            const uint32_t M_sc = (N - tok0 < Q4_PF_SUB_N) ? (N - tok0) : Q4_PF_SUB_N;
            const uint32_t rg = (M_sc + 7u) >> 3;
            const uint32_t xhc_dram = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc * 262144u + ds0 * 16384u;
            noc0_read_fast(c.dram_noc0, xhc_dram, kPfXHc, xhc_b);

            if (is_ple) {
                const uint32_t t0 = wall_clock();
                pf_run_ple(L, sc, M_sc, rg, sc == 0u, sc + 1u == n_sc);
                if (rank == 0u) cyc_ple += (wall_clock() - t0);
            }
            {
                const uint32_t t0 = wall_clock();
                pf_run_hc(L.ahc_norm_dram, L.ahc_w_down_dram, L.ahc_w_up_dram, L.ahc_w_inj_dram, true, M_sc, rg, false, L.hc_fmt);
                if (rank == 0u) cyc_hc += (wall_clock() - t0);
            }
            if (L.is_full_attn) {
                const uint32_t t0 = wall_clock();
                pf_run_fa(L, sc, M_sc, rg, pos0 + tok0);
                if (rank == 0u) cyc_fa += (wall_clock() - t0);
            } else {
                const uint32_t t0 = wall_clock();
                pf_run_gdn(L, M_sc, rg, sc == 0u, sc + 1u == n_sc);
                if (rank == 0u) cyc_gdn += (wall_clock() - t0);
            }
            {
                const uint32_t t0 = wall_clock();
                pf_run_hc(L.mhc_norm_dram, L.mhc_w_down_dram, L.mhc_w_up_dram, L.mhc_w_inj_dram, true, M_sc, rg, true, L.hc_fmt);
                if (rank == 0u) cyc_hc += (wall_clock() - t0);
            }
            {
                const uint32_t t0 = wall_clock();
                pf_run_router_and_shared(L, sc, M_sc, rg);
                if (rank == 0u) cyc_gu += (wall_clock() - t0);
            }
            FENCE();
            uint32_t wr_x = PHYS_RD32(kNoc1WrAck);
            for (uint32_t off = 0u; off < xhc_b; off += 16384u) {
                noc1_write_nb(c.dram_noc1, xhc_dram + off, kPfXHc + off, 16384u, wr_x, bank & 3u);
            }
            noc1_wait_writes(wr_x);
            sc += 1u;
        }
        sync_chip();

        const uint32_t tm0 = wall_clock();
        pf_run_moe_batched(L, N);
        if (rank == 0u) cyc_dn += (wall_clock() - tm0);
        sync_chip();

        // Optional DFlash-2 target tap capture (flags & 8u): capture final <= 128 tokens (last 1-2 sub-chunks) in-place!
        if ((cmd.flags & 8u) != 0u && (l == 19u || l == 23u || l == 27u || l == 31u || l == 35u)) {
            const uint32_t ti = (l - 19u) >> 2;
            const uint32_t tap_base = c.scratch_dram_addr + Q4_PF_TAPS_BASE + ti * Q4_PF_TAP_STRIDE;
            auto *tx_t = (float *)(Q4_AUX_L1_ADDR + 0x2000u); // ds_n * 64 * 64 B <= 8 KiB
            const uint32_t sc0 = (n_sc > 2u) ? (n_sc - 2u) : 0u;
            const uint32_t cap_tok0 = sc0 * Q4_PF_SUB_N;
            for (uint32_t sc = sc0; sc < n_sc; ++sc) {
                const uint32_t tok0 = sc * Q4_PF_SUB_N;
                const uint32_t M_sc = (N - tok0 < Q4_PF_SUB_N) ? (N - tok0) : Q4_PF_SUB_N;
                const uint32_t xhc_dram = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc * 262144u + ds0 * 16384u;
                noc0_read_fast(c.dram_noc0, xhc_dram, kPfXHc, xhc_b);
                const auto *xh = (const float *)kPfXHc;
                uint32_t wr_t = PHYS_RD32(kNoc1WrAck);
                for (uint32_t i = 0u; i < ds_n; ++i) {
                    const uint32_t global_ds = (ds0 + i) * 8u + bank;
                    for (uint32_t r = 0u; r < M_sc; ++r) {
                        const float *s0p = xh + ((i * 4u + 0u) * Q4_PF_SUB_N + r) * 16u;
                        const float *s1p = xh + ((i * 4u + 1u) * Q4_PF_SUB_N + r) * 16u;
                        const float *s2p = xh + ((i * 4u + 2u) * Q4_PF_SUB_N + r) * 16u;
                        const float *s3p = xh + ((i * 4u + 3u) * Q4_PF_SUB_N + r) * 16u;
                        float *dst = tx_t + (i * M_sc + r) * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            dst[k] = 0.25f * ((s0p[k] + s1p[k]) + (s2p[k] + s3p[k]));
                        }
                        FENCE();
                        noc1_write_nb(ch0_w, tap_base + (((tok0 - cap_tok0) + r) * Q4_DIM + global_ds * 16u) * 4u,
                                      Q4_AUX_L1_ADDR + 0x2000u + (i * M_sc + r) * 64u, 64u, wr_t, bank & 3u);
                    }
                }
                noc1_wait_writes(wr_t);
            }
            sync_chip();
        }
    }

    // 2. Optional Final HC + LM Head for the LAST token (N - 1) using existing 1-row exact decode path!
    if ((cmd.flags & 2u) == 0u) {
        const uint32_t sc_last = n_sc - 1u;
        const uint32_t r_last = (N - 1u) - sc_last * Q4_PF_SUB_N;
        const uint32_t xhc_dram = c.scratch_dram_addr + Q4_PF_XHC_BASE + sc_last * 262144u + ds0 * 16384u;
        noc0_read_fast(c.dram_noc0, xhc_dram, kPfHn, xhc_b);
        auto *x_hc1 = (float *)Q4_X_HC_SHARD_ADDR; // 1-row layout: [ds_n * 4][1][16] FP32
        const auto *src_hc = (const float *)kPfHn;
        for (uint32_t i = 0u; i < ds_n; ++i) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t idx = i * 4u + st;
                const float *sp = src_hc + (idx * Q4_PF_SUB_N + r_last) * 16u;
                float *dp = x_hc1 + idx * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) dp[k] = sp[k];
            }
        }
        FENCE();
        {
            const uint32_t t0 = wall_clock();
            run_hc(c.fhc_norm_dram, c.fhc_w_down_dram, c.fhc_w_up_dram, 0u, false, 1u, 1u);
            if (rank == 0u) cyc_hc += (wall_clock() - t0);
        }
        const uint32_t tlm0 = wall_clock();
        uint32_t ls0 = 0u, ls1 = 0u;
        my_bank_range(Q4_VOCAB_SPB, ls0, ls1);
        float best_v = -1e30f;
        uint32_t best_id = 0u;
        const bool write_logits = (cmd.flags & 1u) != 0u;
        for (uint32_t s = ls0; s < ls1; s += 64u) {
            const uint32_t se = (s + 64u < ls1) ? (s + 64u) : ls1;
            run_mvmul_range(c.dram_noc0, c.lmhead_dram, s, se, Q4_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, 1u);
            const auto *lo = (const float *)Q4_LOCAL_OUT_ADDR;
            uint32_t wr_l = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < (se - s); ++i) {
                const uint32_t tok_base = ((s + i) * 8u + bank) * 16u;
                const float *lp = lo + i * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    if (lp[k] > best_v) { best_v = lp[k]; best_id = tok_base + k; }
                }
                if (write_logits) {
                    noc1_write_nb(ch0_w, c.scratch_dram_addr + Q4_DSCR_LOGITS + tok_base * 4u,
                                  Q4_LOCAL_OUT_ADDR + i * 64u, 64u, wr_l, bank & 3u);
                }
            }
            if (write_logits) noc1_wait_writes(wr_l);
        }
        auto *tx = (uint32_t *)(Q4_AUX_L1_ADDR + 0x5000u);
        tx[0] = best_id;
        tx[1] = gl_rv::f32_bits(best_v);
        FENCE();
        noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + rank * 16u, Q4_AUX_L1_ADDR + 0x5000u, 16u);
        sync_chip();
        if (rank == 0u) {
            float gv = -1e30f;
            uint32_t gid = 0u;
            for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                const auto *p = (const uint32_t *)(Q4_REDUCE_BUF_ADDR + cr * 16u);
                const float v = gl_rv::bits_f32(p[1]);
                if (v > gv) { gv = v; gid = p[0]; }
            }
            cmd.argmax_id[0] = gid;
            cmd.argmax_val[0] = gv;
            cyc_lmh = wall_clock() - tlm0;
        }
    }
    sync_chip();
    if (rank == 0u) {
        cmd.dev_cycles = wall_clock() - t_step0;
        cmd.stage_cycles[0] = cyc_hc;
        cmd.stage_cycles[1] = cyc_ple;
        cmd.stage_cycles[2] = cyc_gdn;
        cmd.stage_cycles[3] = cyc_fa;
        cmd.stage_cycles[4] = cyc_gu;
        cmd.stage_cycles[5] = cyc_dn;
        cmd.stage_cycles[6] = cyc_lmh;
        cmd.stage_cycles[7] = 0u;
        for (uint32_t si = 0u; si < 16u; ++si) cmd.sub_cycles[si] = g_pf_sub[si];
    }
}
