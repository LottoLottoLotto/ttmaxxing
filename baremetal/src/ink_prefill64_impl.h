// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// High-Speed Phase A/B Chunked Prefill (N = 33..1024 tokens/chunk) for Inkling-2-Mini.
// Included by brisc_ink_dec.cpp.
//   - Phase A: M_sub <= 64 sub-chunks for Attention, Glue, and Router; saves x_mlp_norm (bank-sharded) & routes.
//   - Phase B: Expert-Batched Routed MoE ONCE per app across ALL N <= 1024 tokens!
//              Streams every active expert's BFP4 weights ONCE per N tokens with 8-bank staggered L1 all-gather
//              and L1-resident FP32 moe_acc[dsn][N][16] (<= 128 KiB).
//   - Phase C: Causal Post-MLP ShortConv + Residual Add across all N tokens (1x conv hist read/write per app).
#pragma once

#include "ink_cpu_par.h"

namespace {

struct MtState64L1 {
    float h[2][INK_MAX_M64][16];
    float resid[2][INK_MAX_M64][16];
    float block_res[2][INK_MAX_M64][16];
    float x_q[2][INK_MAX_M64][16];
    float x_k[2][INK_MAX_M64][16];
    float x_v[2][INK_MAX_M64][16];
    float tmp0[2][INK_MAX_M64][16];
    float tmp1[2][INK_MAX_M64][16];
};
static_assert(sizeof(MtState64L1) == 65536u, "MtState64L1 exact 64 KiB fit in INK_STATE_L1_ADDR");

static inline MtState64L1 &pf_st() { return *(MtState64L1 *)INK_STATE_L1_ADDR; }

static void run_ink_sfpu(uint32_t mode, uint32_t n_blk, uint32_t n_sub,
                         uint32_t x_addr, uint32_t w_addr, uint32_t out_addr,
                         uint32_t vec0, uint32_t vec1) {
    volatile InkMailbox &m = mb();
    g_mvmul_cfg_key = 0xFFFFFFFFu;
    m.cmd = INK_WCMD_SFPU;
    m.vec_mode = mode;
    m.num_strips = n_blk;
    m.num_sub = n_sub;
    m.x_act_addr = x_addr;
    m.w_base_l1 = w_addr;
    m.out_base_l1 = out_addr;
    m.vec_src0 = vec0;
    m.vec_src1 = vec1;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    while (m.done[INK_RISC_TRISC0] != seq || m.done[INK_RISC_TRISC1] != seq ||
           m.done[INK_RISC_TRISC2] != seq) {
        FENCE();
    }
    FENCE();
}

// Launch 5-RISC parallel CPU kernel (BRISC + NCRISC + TRISC0 + TRISC1 + TRISC2) with ZERO Tensix reconfig!
static inline void run_ink_cpu_par() {
    volatile InkMailbox &m = mb();
    m.cmd = INK_WCMD_CPU_PAR;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    m.cpu_go = seq;
    FENCE();
    ink_cpu_par_slice(m, 0u);
    while (m.done[INK_RISC_NCRISC] != seq || m.done[INK_RISC_TRISC0] != seq ||
           m.done[INK_RISC_TRISC1] != seq || m.done[INK_RISC_TRISC2] != seq) {
        FENCE();
    }
    FENCE();
}

// 15x sub-Parallel Token-Sharded Pass A1 & Pass A3 L1 layout:
//   kSubX64L1:    0x04A000..0x092000 (288 KiB for dim=2304; extends to 0x0AA000 = 384 KiB for WO=3072)
//   kSubRingL1:   0x092000..0x0E2000 (320 KiB = 8 BFP4/BFP8 slots; WO uses 0x0AA000..0x0E2000 = 224 KiB = 4 BFP8 slots)
//   kSubStA..D:   0x0E2000..0x12A000 (4 x 72 KiB = 288 KiB FP32 [18][64][16] bank-full state tensors!)
static constexpr uint32_t kSubX64L1      = INK_X_ACT_ADDR; // 0x04A000
static constexpr uint32_t kSubRingL1     = 0x092000u;      // 320 KiB (0x092000..0x0E2000)
static constexpr uint32_t kSubRingCap    = 0x050000u;
static constexpr uint32_t kSubRingWoL1   = 0x0AA000u;      // 224 KiB (0x0AA000..0x0E2000: 4 BFP8 WO slots)
static constexpr uint32_t kSubRingWoCap  = 0x038000u;
static constexpr uint32_t kSubStA        = 0x0E2000u;      // 72 KiB: [18][64][16] FP32
static constexpr uint32_t kSubStB        = 0x0F4000u;      // 72 KiB: [18][64][16] FP32
static constexpr uint32_t kSubStC        = 0x106000u;      // 72 KiB: [18][64][16] FP32
static constexpr uint32_t kSubStD        = 0x118000u;      // 72 KiB: [18][64][16] FP32
static constexpr uint32_t kSubStBytes    = INK_DIM_SPB * 4096u; // 73,728 B
// During has_msg in Pass A1, ps0/ps1 live at 0x0A6000..0x0CA000 (disjoint from kSubX64L1 & down ring 0x092000..0x0A6000!)
static constexpr uint32_t kSubPs0L1      = 0x0A6000u;      // 72 KiB
static constexpr uint32_t kSubPs1L1      = 0x0B8000u;      // 72 KiB

// Phase B L1 slots (15-Expert-Parallel m <= 128, x_pass_n <= 2, rg <= 8, 1x weight read, ZERO Core-0 funnel!):
//   X_exp_0:  0x04A000..0x092000 (288 KiB; reused as kDnRecvL1 [15*16 KiB = 240 KiB] in 2c!)
//   X_exp_1:  0x092000..0x0DA000 (288 KiB; reused as H_0 [144 KiB] + H_1 [144 KiB] in 2b/2c!)
//   w_ring:   0x0DA000..0x0F2000 ( 96 KiB: 4 BFP4 slots * 24 KiB stride!)
//   out_buf:  0x0F2000..0x116000 (144 KiB: 2 passes * 18 strips * 4 KiB!)
//   moe_acc0: 0x12A000..0x14A000 (128 KiB: strip 0 FP32 [N<=2048][16], permanent in L1!)
//   moe_acc1: 0x116000..0x12A000 ( 80 KiB: permanent in L1 for N<=1280; at 0x10A000 with DRAM spill on sub<3 for N>1280!)
static constexpr uint32_t kPfParX0L1        = 0x04A000u; // 288 KiB (reused as kDnRecvL1 = 240 KiB in 2c)
static constexpr uint32_t kPfParX1L1        = 0x092000u; // 288 KiB (reused as H_0 + H_1 = 288 KiB in 2b/2c)
static constexpr uint32_t kPfParH0L1        = 0x092000u; // 144 KiB
static constexpr uint32_t kPfParH1L1        = 0x0B6000u; // 144 KiB
static constexpr uint32_t kPfMoeRingL1      = 0x0DA000u; //  96 KiB (4 BFP4 slots)
static constexpr uint32_t kPfMoeRingCap     = 0x018000u;
static constexpr uint32_t kPfParOutL1       = 0x0F2000u; // 144 KiB
static constexpr uint32_t kPfMoeAcc0L1      = 0x12A000u; // 128 KiB (strip 0)
static constexpr uint32_t kPfMoeAcc1ResL1   = 0x116000u; //  80 KiB (strip 1 when N<=1280)
static constexpr uint32_t kPfMoeAcc1SpillL1 = 0x10A000u; // 128 KiB (strip 1 when N>1280, sub<3)
static constexpr uint32_t kPfExpHdrL1       = INK_AUX_L1_ADDR;   // 512 B: cnt[128] + off[128]
static constexpr uint32_t kPfExpIdxL1       = INK_STATE_L1_ADDR; //  64 KiB: tok[16384] + wt_bf16[16384]

struct InkPfExpHdr {
    uint16_t cnt[INK_NUM_EXPERTS]; // 256 B
    uint16_t off[INK_NUM_EXPERTS]; // 256 B
};
struct InkPfExpIndex {
    uint16_t tok[INK_MAX_PF_N * INK_TOP_K]; // 32,768 B
    uint16_t wt[INK_MAX_PF_N * INK_TOP_K];  // 32,768 B BF16
};
static_assert(sizeof(InkPfExpIndex) == 65536u, "InkPfExpIndex exact 64 KiB fit in INK_STATE_L1_ADDR");

// Fast -O3 broadcast helpers for SFPU inputs (replaces slow -Os scalar fill loops!)
[[gnu::noinline, gnu::optimize("O3")]] static void pf_fill_inv_bcast(const float *gssq, float *inv_b, uint32_t M) {
    for (uint32_t r = 0u; r < 64u; ++r) {
        const float inv = (r < M) ? gl_rv::fast_rsqrt(gssq[r] * kInvDim + kRmsEps) : 0.0f;
        float *dst = inv_b + r * 16u;
        dst[0] = inv; dst[1] = inv; dst[2] = inv; dst[3] = inv;
        dst[4] = inv; dst[5] = inv; dst[6] = inv; dst[7] = inv;
        dst[8] = inv; dst[9] = inv; dst[10] = inv; dst[11] = inv;
        dst[12] = inv; dst[13] = inv; dst[14] = inv; dst[15] = inv;
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void pf_fill_row16_bcast(const float *vals, float *dst_base, uint32_t M) {
    for (uint32_t r = 0u; r < 64u; ++r) {
        const float v = (r < M) ? vals[r] : 0.0f;
        float *dst = dst_base + r * 16u;
        dst[0] = v; dst[1] = v; dst[2] = v; dst[3] = v;
        dst[4] = v; dst[5] = v; dst[6] = v; dst[7] = v;
        dst[8] = v; dst[9] = v; dst[10] = v; dst[11] = v;
        dst[12] = v; dst[13] = v; dst[14] = v; dst[15] = v;
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void pf_fill_mw_bcast(const float *w0_v, float *mw_bcast, uint32_t M) {
    for (uint32_t r = 0u; r < 64u; ++r) {
        const float w0 = (r < M) ? w0_v[r] : 0.0f;
        const float w1 = (r < M) ? (1.0f - w0) : 0.0f;
        float *d0 = mw_bcast + r * 16u;
        float *d1 = mw_bcast + 1024u + r * 16u;
        for (uint32_t k = 0u; k < 16u; k += 4u) {
            d0[k] = w0; d0[k + 1u] = w0; d0[k + 2u] = w0; d0[k + 3u] = w0;
            d1[k] = w1; d1[k + 1u] = w1; d1[k + 2u] = w1; d1[k + 3u] = w1;
        }
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void pf_bcast_strip4(const float *src, float *dst, uint32_t dsn) {
    for (uint32_t s = 0u; s < dsn; ++s) {
        const float *sp = src + s * 16u;
        float *dp = dst + s * 64u;
        for (uint32_t k = 0u; k < 16u; ++k) {
            const float v = sp[k];
            dp[k] = v; dp[16u + k] = v; dp[32u + k] = v; dp[48u + k] = v;
        }
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void pf_bcast_bf16_strip4(const uint16_t *src, float *dst, uint32_t dsn) {
    for (uint32_t s = 0u; s < dsn; ++s) {
        const uint16_t *sp = src + s * 16u;
        float *dp = dst + s * 64u;
        for (uint32_t k = 0u; k < 16u; ++k) {
            const float v = bf16_to_f32(sp[k]);
            dp[k] = v; dp[16u + k] = v; dp[32u + k] = v; dp[48u + k] = v;
        }
    }
}

[[gnu::noipa, gnu::optimize("Os")]] static void pf_bres_softmax_bcast(const float *gdot, float *w_bcast,
                                                                         uint32_t M, uint32_t ns) {
    for (uint32_t r = 0u; r < M; ++r) {
        const float *gd = gdot + r * ns;
        float mx = gd[0];
        for (uint32_t j = 1u; j < ns; ++j) if (gd[j] > mx) mx = gd[j];
        float w[5], wsum = 0.0f;
        for (uint32_t j = 0u; j < ns; ++j) { w[j] = gl_rv::fast_expf(gd[j] - mx); wsum += w[j]; }
        const float inv_w = gl_rv::fast_rcp(wsum);
        for (uint32_t j = 0u; j < ns; ++j) {
            const float wj = w[j] * inv_w;
            float *dst = w_bcast + j * 1024u + r * 16u;
            dst[0] = wj; dst[1] = wj; dst[2] = wj; dst[3] = wj;
            dst[4] = wj; dst[5] = wj; dst[6] = wj; dst[7] = wj;
            dst[8] = wj; dst[9] = wj; dst[10] = wj; dst[11] = wj;
            dst[12] = wj; dst[13] = wj; dst[14] = wj; dst[15] = wj;
        }
    }
}

// ---- 15x sub-Parallel 8-Bank Helpers (ZERO Core-0 funnel!) ----

// 8-bank FP32 allreduce within the SAME sub (15 subs run in parallel!)
[[gnu::optimize("Os")]] static void sub_allreduce_sum_f32(const float *local_vals, float *global_vals, uint32_t n, bool active) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t sub = c.bank_sub;
    const uint32_t leader_c = c.all_coords[sub * 8u + 0u];
    const uint32_t nb_words = (n + 3u) & ~3u;
    const uint32_t bytes = nb_words * 4u;
    if (active) {
        if (bank > 0u) {
            FENCE();
            noc0_write_nb(leader_c, INK_REDUCE_BUF_ADDR + bank * 1024u, (uint32_t)local_vals, bytes);
            noc0_wait_writes();
        } else {
            copy_u32(INK_REDUCE_BUF_ADDR, (uint32_t)local_vals, n);
        }
    }
    sync_chip();
    if (active && bank == 0u) {
        if (n >= 32u) {
            FENCE();
            run_ink_sfpu(INK_SFPU_REDUCE_SUM, (n + 63u) >> 6, 8u, INK_REDUCE_BUF_ADDR, 0u, INK_REDUCE_BUF_ADDR + 8192u);
        } else {
            auto *rb = (const float *)INK_REDUCE_BUF_ADDR;
            auto *out = (float *)(INK_REDUCE_BUF_ADDR + 8192u);
            for (uint32_t i = 0u; i < n; ++i) {
                float s = rb[i];
                for (uint32_t b = 1u; b < 8u; ++b) s += rb[b * 256u + i];
                out[i] = s;
            }
        }
        FENCE();
        for (uint32_t db = 1u; db < 8u; ++db) {
            noc0_write_nb(c.all_coords[sub * 8u + db], INK_REDUCE_BUF_ADDR + 8192u, INK_REDUCE_BUF_ADDR + 8192u, bytes);
        }
        noc0_wait_writes();
    }
    sync_chip();
    if (active) copy_u32((uint32_t)global_vals, INK_REDUCE_BUF_ADDR + 8192u, n);
}

// 15x parallel 32-wide SFPU unweighted RMSNorm on [18][64][16] FP32 (72 KiB, 1x launch!)
[[gnu::optimize("Os")]] static void sub_unorm(uint32_t in_addr, uint32_t out_addr, uint32_t M, bool active) {
    auto *ssq_out = (float *)(INK_KV_SCRATCH_ADDR + 45056u);
    auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 49152u);
    auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 49408u);
    if (active) {
        run_ink_sfpu(INK_SFPU_SUMSQ, INK_DIM_SPB, 1u, in_addr, 0u, (uint32_t)ssq_out);
        for (uint32_t r = 0u; r < M; ++r) lssq[r] = ssq_out[r * 16u];
    }
    sub_allreduce_sum_f32(lssq, gssq, M, active);
    if (active) {
        auto *inv_b = (float *)(INK_KV_SCRATCH_ADDR + 45056u);
        pf_fill_inv_bcast(gssq, inv_b, M);
        FENCE();
        run_ink_sfpu(INK_SFPU_SCALE_OUT, INK_DIM_SPB, 1u, in_addr, (uint32_t)inv_b, out_addr, 0u, 0u);
    }
}

// 15x parallel weighted RMSNorm + 8-bank same-sub X exchange (compact rg_ch*256 B/strip, ZERO Core-0 funnel!)
[[gnu::optimize("Os")]] static void sub_rmsnorm_and_exchange_x(uint32_t in_addr, uint32_t norm_w_dram, uint32_t M, uint32_t rg_ch, bool active,
                                       uint32_t x_dst_addr = kSubX64L1) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t sub = c.bank_sub;
    const uint32_t x_tb = rg_ch * 256u;
    auto *ssq_out = (float *)(INK_KV_SCRATCH_ADDR + 45056u);
    auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 49152u);
    auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 49408u);
    auto *nw_bcast = (float *)(INK_AUX_L1_ADDR + 37888u); // 18 * 256 B = 4,608 B
    if (active) {
        run_ink_sfpu(INK_SFPU_SUMSQ, INK_DIM_SPB, 1u, in_addr, 0u, (uint32_t)ssq_out);
        for (uint32_t r = 0u; r < M; ++r) lssq[r] = ssq_out[r * 16u];
        noc0_read_fast(c.dram_noc0, norm_w_dram, INK_AUX_L1_ADDR + 36864u, INK_DIM_SPB * 32u);
        pf_bcast_bf16_strip4((const uint16_t *)(INK_AUX_L1_ADDR + 36864u), nw_bcast, INK_DIM_SPB);
    }
    sub_allreduce_sum_f32(lssq, gssq, M, active);
    if (active) {
        auto *inv_b = (float *)(INK_KV_SCRATCH_ADDR + 45056u);
        pf_fill_inv_bcast(gssq, inv_b, M);
        FENCE();
        run_ink_sfpu(INK_SFPU_SCALE_OUT, INK_DIM_SPB, 1u, in_addr, (uint32_t)inv_b,
                     INK_KV_SCRATCH_ADDR, (uint32_t)nw_bcast, 1u);
        FENCE();
        for (uint32_t step = 1u; step < 8u; ++step) {
            const uint32_t db = (bank + step) & 7u;
            const uint32_t dst_c = c.all_coords[sub * 8u + db];
            for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
                noc0_write_nb(dst_c, x_dst_addr + (s * 8u + bank) * x_tb, INK_KV_SCRATCH_ADDR + s * 2048u, x_tb);
            }
        }
        for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
            copy_u32(x_dst_addr + (s * 8u + bank) * x_tb, INK_KV_SCRATCH_ADDR + s * 2048u, x_tb >> 2);
        }
        noc0_wait_writes();
    }
    sync_chip();
}

// 15x parallel 32-wide SFPU BlockAttentionResidual on [18][64][16] FP32 (1x BRES_DOT + 1x BRES_MIX!)
[[gnu::optimize("Os")]] static void sub_block_res(uint32_t q_dram, uint32_t nq, uint32_t nb, uint32_t d_core_sub, uint32_t n_chunks,
                          uint32_t ch, uint32_t partial_addr, uint32_t out0, uint32_t out1, uint32_t out2,
                          uint32_t M, bool active) {
    const volatile InkDecCfg &c = cfg_ro();
    sub_unorm(partial_addr, kSubStD, M, active);

    // Load bs[0..nb-1][ch] (72 KiB each) ONCE into kSubX64L1 (0x04A000..0x092000 = 288 KiB exact fit!)
    uint32_t bs_addrs[4]{};
    if (active && nb > 0u) {
        const uint32_t vc_br = c.bank_sub & 3u;
        uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
        for (uint32_t j = 0u; j < nb; ++j) {
            const uint32_t addr = kSubX64L1 + j * kSubStBytes;
            noc0_read_chunked(c.dram_noc0, d_core_sub + (j * n_chunks + ch) * kSubStBytes, addr, kSubStBytes, 8u, vc_br, rd_iss);
            bs_addrs[j] = addr;
        }
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
        while (!noc_id_idle(kNoc0, 8u)) {}
        FENCE();
    }

    const uint32_t ns = nb + 1u;
    const uint32_t outs[3] = {out0, out1, out2};
    auto *ldot = (float *)(INK_KV_SCRATCH_ADDR + 2048u);
    auto *gdot = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
    auto *rq_bcast = (float *)(INK_KV_SCRATCH_ADDR + 8192u); // 18 * 256 B = 4,608 B
    auto *ldot_bcast = (float *)INK_LOCAL_OUT_ADDR;          // ns * 4 KiB
    auto *w_bcast = (float *)(INK_LOCAL_OUT_ADDR + 32768u);  // ns * 4 KiB
    const uint32_t tot = M * ns;

    for (uint32_t q = 0u; q < nq; ++q) {
        if (active) {
            noc0_read_fast(c.dram_noc0, q_dram + q * (INK_DIM_SPB * 64u), INK_KV_SCRATCH_ADDR, INK_DIM_SPB * 64u);
            pf_bcast_strip4((const float *)INK_KV_SCRATCH_ADDR, rq_bcast, INK_DIM_SPB);
            FENCE();
            {
                volatile InkMailbox &m = mb();
                for (uint32_t j = 0u; j < nb; ++j) m.x_pass_addrs[j] = bs_addrs[j];
            }
            run_ink_sfpu(INK_SFPU_BRES_DOT, INK_DIM_SPB, ns, kSubStD, (uint32_t)rq_bcast, (uint32_t)ldot_bcast);
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t j = 0u; j < ns; ++j) ldot[r * ns + j] = ldot_bcast[j * 1024u + r * 16u];
            }
        }
        const uint32_t max_tot = 64u * ns;
        for (uint32_t off = 0u; off < max_tot; off += 256u) {
            const bool a_ch = active && (off < tot);
            const uint32_t chunk = a_ch ? ((tot - off < 256u) ? (tot - off) : 256u) : 1u;
            sub_allreduce_sum_f32(ldot + off, gdot + off, chunk, a_ch);
        }
        if (active) {
            pf_bres_softmax_bcast(gdot, w_bcast, M, ns);
            FENCE();
            {
                volatile InkMailbox &m = mb();
                for (uint32_t j = 0u; j < nb; ++j) m.x_pass_addrs[j] = bs_addrs[j];
            }
            run_ink_sfpu(INK_SFPU_BRES_MIX, INK_DIM_SPB, ns, kSubStD, (uint32_t)w_bcast, outs[q]);
        }
    }
}

// 15x parallel MessageGate on [18][64][16] FP32 (1x SUMSQ, 2x SCALE_OUT, 1x MSGGATE_APPLY!)
[[gnu::optimize("Os")]] static void sub_message_gate(uint32_t x_addr, uint32_t m_addr,
                             uint32_t down_dram, uint32_t forget_dram, uint32_t gain_dram,
                             uint32_t M, bool active) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t sub = c.bank_sub;
    const uint32_t leader_c = c.all_coords[sub * 8u + 0u];
    auto *ssq_out = (float *)(INK_KV_SCRATCH_ADDR + 36864u);
    auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 45056u);
    auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 45568u);
    if (active) {
        run_ink_sfpu(INK_SFPU_SUMSQ, INK_DIM_SPB, 1u, x_addr, m_addr, (uint32_t)ssq_out);
        for (uint32_t r = 0u; r < M; ++r) {
            lssq[r] = ssq_out[r * 16u];
            lssq[M + r] = ssq_out[1024u + r * 16u];
        }
    }
    sub_allreduce_sum_f32(lssq, gssq, M * 2u, active);
    if (active) {
        auto *inv_x = (float *)(INK_KV_SCRATCH_ADDR + 36864u);
        auto *inv_m = (float *)(INK_KV_SCRATCH_ADDR + 40960u);
        pf_fill_inv_bcast(gssq, inv_x, M);
        pf_fill_inv_bcast(gssq + M, inv_m, M);
        FENCE();
        // Scale & exchange X_x -> banks 0..3 (from INK_LOCAL_OUT_ADDR) overlapped with X_m SCALE_OUT -> banks 4..7!
        run_ink_sfpu(INK_SFPU_SCALE_OUT, INK_DIM_SPB, 1u, x_addr, (uint32_t)inv_x, INK_LOCAL_OUT_ADDR, 0u, 1u);
        FENCE();
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t db_x = (bank + step) & 3u;
            const uint32_t dst_x = c.all_coords[sub * 8u + db_x];
            for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
                noc0_write_nb(dst_x, kSubX64L1 + (s * 8u + bank) * 2048u, INK_LOCAL_OUT_ADDR + s * 2048u, 2048u);
            }
        }
        // Overlap X_x NOC0 writes with X_m SCALE_OUT!
        run_ink_sfpu(INK_SFPU_SCALE_OUT, INK_DIM_SPB, 1u, m_addr, (uint32_t)inv_m, INK_KV_SCRATCH_ADDR, 0u, 1u);
        FENCE();
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t db_m = 4u + ((bank + step) & 3u);
            const uint32_t dst_m = c.all_coords[sub * 8u + db_m];
            for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
                noc0_write_nb(dst_m, kSubX64L1 + (s * 8u + bank) * 2048u, INK_KV_SCRATCH_ADDR + s * 2048u, 2048u);
            }
        }
        noc0_wait_writes();
    }
    sync_chip();

    if (active) {
        // w_ring cap 0x14000 (80 KiB: 0x092000..0x0A6000) preserves ps0/ps1 at 0x0A6000..0x0CA000!
        run_mvmul_mt_range(c.dram_noc0, down_dram, 0u, 1u, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, 8u,
                           kSubX64L1, INK_LOCAL_OUT_ADDR, 0u, 0u, nullptr, kSubRingL1, 0x014000u);
        const uint32_t dst_off = (bank < 4u) ? (0x10000u + bank * 4096u) : (0x18000u + (bank - 4u) * 4096u);
        noc0_write_nb(leader_c, INK_LOCAL_OUT_ADDR + dst_off, INK_LOCAL_OUT_ADDR, 4096u);
        noc0_wait_writes();
    }
    sync_chip();
    if (active && bank == 0u) {
        run_ink_sfpu(INK_SFPU_ADD_OUT, 64u, 1u, INK_LOCAL_OUT_ADDR + 0x10000u,
                     INK_LOCAL_OUT_ADDR + 0x18000u, kSubX64L1, 1u);
        if (M < 64u) {
            auto *outp = (uint32_t *)kSubX64L1;
            for (uint32_t t = 0u; t < 4u; ++t)
                for (uint32_t r = M; r < 64u; ++r) {
                    uint32_t *op = outp + t * 512u + r * 8u;
                    op[0] = op[1] = op[2] = op[3] = op[4] = op[5] = op[6] = op[7] = 0u;
                }
        }
        FENCE();
        for (uint32_t db = 1u; db < 8u; ++db) {
            noc0_write_nb(c.all_coords[sub * 8u + db], kSubX64L1, kSubX64L1, 8192u);
        }
        noc0_wait_writes();
    }
    sync_chip();

    if (active) {
        // Run all 36 interleaved [fg[0..1], gn[0..1], ...] strips in ONE js=4 MVMUL_MT + ONE 18-strip MSGGATE_APPLY!
        uint32_t fg_addrs[36];
        for (uint32_t g = 0u; g < 9u; ++g) {
            fg_addrs[g * 4u + 0u] = forget_dram + (g * 2u + 0u) * (64u * 32u);
            fg_addrs[g * 4u + 1u] = forget_dram + (g * 2u + 1u) * (64u * 32u);
            fg_addrs[g * 4u + 2u] = gain_dram   + (g * 2u + 0u) * (64u * 32u);
            fg_addrs[g * 4u + 3u] = gain_dram   + (g * 2u + 1u) * (64u * 32u);
        }
        run_mvmul_mt_list(c.dram_noc0, fg_addrs, 36u, 4u, INK_WFMT_BF16_T, 8u,
                          kSubX64L1, 0x054000u, 0u, 0u, nullptr, 0x04C000u, 0x008000u);
        run_ink_sfpu(INK_SFPU_MSGGATE_APPLY, INK_DIM_SPB, 1u, 0x054000u, m_addr, x_addr);
    }
}

// Fast -O3 unpack BF16 [rc][2304] -> bank's 18 strips [18][64][16] FP32
[[gnu::noinline, gnu::optimize("O3")]] static void pf_unpack_embed_bf16(
    const uint16_t *src_rows, float *dst_st, uint32_t bank, uint32_t r0, uint32_t rc) {
    for (uint32_t ri = 0u; ri < rc; ++ri) {
        const uint32_t r = r0 + ri;
        const uint16_t *row = src_rows + ri * INK_DIM;
        for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
            const uint16_t *sp = row + (s * 8u + bank) * 16u;
            float *dp = dst_st + s * 1024u + r * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dp[k] = bf16_to_f32(sp[k]);
        }
    }
}

// Fast -O3 FA2 K-block repack [cnt][128 BF16] -> [ns_k][8 kt][16 ci][16 BF16]
[[gnu::noinline, gnu::optimize("O3")]] static void pf_fa2_repack_k(
    const uint16_t *k_buf, uint32_t w_ring_addr, uint32_t cnt, uint32_t ns_k) {
    for (uint32_t sk = 0u; sk < ns_k; ++sk) {
        const uint32_t k0 = sk * 16u;
        const uint32_t kc = (cnt - k0 < 16u) ? (cnt - k0) : 16u;
        auto *ws_base = (uint32_t *)(w_ring_addr + sk * 4096u);
        for (uint32_t ci = 0u; ci < kc; ++ci) {
            const auto *src32 = (const uint32_t *)(k_buf + (k0 + ci) * 128u);
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                uint32_t *dst32 = ws_base + kt * 128u + ci * 8u;
                const uint32_t *sp32 = src32 + kt * 8u;
                dst32[0] = sp32[0]; dst32[1] = sp32[1]; dst32[2] = sp32[2]; dst32[3] = sp32[3];
                dst32[4] = sp32[4]; dst32[5] = sp32[5]; dst32[6] = sp32[6]; dst32[7] = sp32[7];
            }
        }
        for (uint32_t ci = kc; ci < 16u; ++ci) {
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                uint32_t *dst32 = ws_base + kt * 128u + ci * 8u;
                dst32[0] = dst32[1] = dst32[2] = dst32[3] = dst32[4] = dst32[5] = dst32[6] = dst32[7] = 0u;
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void pf_zero_u32_o3(uint32_t * __restrict__ p, uint32_t n) {
    uint32_t i = 0u;
    for (; i + 7u < n; i += 8u) {
        p[i] = 0u; p[i+1] = 0u; p[i+2] = 0u; p[i+3] = 0u;
        p[i+4] = 0u; p[i+5] = 0u; p[i+6] = 0u; p[i+7] = 0u;
    }
    for (; i < n; ++i) p[i] = 0u;
}

// Fast -O3 Core 0 histogram + scatter for Phase B MoE routing (runs 48x/prefill over N*8 <= 16,384 items!)
[[gnu::noinline, gnu::optimize("O3")]] static void pf_build_exp_index_o3(
    const InkPfRoute * __restrict__ rt, uint32_t N, InkPfExpHdr * __restrict__ hdr, InkPfExpIndex * __restrict__ idx) {
    uint16_t cnt[INK_NUM_EXPERTS];
    for (uint32_t e = 0u; e < INK_NUM_EXPERTS; ++e) cnt[e] = 0u;
    for (uint32_t t = 0u; t < N; ++t) {
        const uint8_t *ri = rt[t].idx;
        cnt[ri[0]]++; cnt[ri[1]]++; cnt[ri[2]]++; cnt[ri[3]]++;
        cnt[ri[4]]++; cnt[ri[5]]++; cnt[ri[6]]++; cnt[ri[7]]++;
    }
    uint16_t cur = 0u;
    uint16_t pos[INK_NUM_EXPERTS];
    for (uint32_t e = 0u; e < INK_NUM_EXPERTS; ++e) {
        hdr->cnt[e] = cnt[e];
        hdr->off[e] = cur;
        pos[e] = cur;
        cur = uint16_t(cur + cnt[e]);
    }
    uint16_t * __restrict__ out_tok = idx->tok;
    uint16_t * __restrict__ out_wt  = idx->wt;
    for (uint32_t t = 0u; t < N; ++t) {
        const uint8_t *ri = rt[t].idx;
        const uint16_t *rw16 = rt[t].w_bf16;
        uint32_t p0 = pos[ri[0]]++; out_tok[p0] = uint16_t(t); out_wt[p0] = rw16[0];
        uint32_t p1 = pos[ri[1]]++; out_tok[p1] = uint16_t(t); out_wt[p1] = rw16[1];
        uint32_t p2 = pos[ri[2]]++; out_tok[p2] = uint16_t(t); out_wt[p2] = rw16[2];
        uint32_t p3 = pos[ri[3]]++; out_tok[p3] = uint16_t(t); out_wt[p3] = rw16[3];
        uint32_t p4 = pos[ri[4]]++; out_tok[p4] = uint16_t(t); out_wt[p4] = rw16[4];
        uint32_t p5 = pos[ri[5]]++; out_tok[p5] = uint16_t(t); out_wt[p5] = rw16[5];
        uint32_t p6 = pos[ri[6]]++; out_tok[p6] = uint16_t(t); out_wt[p6] = rw16[6];
        uint32_t p7 = pos[ri[7]]++; out_tok[p7] = uint16_t(t); out_wt[p7] = rw16[7];
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static uint32_t pf_build_exp_tasks_o3(
    const InkPfExpHdr * __restrict__ hdr, InkPfExpTask * __restrict__ tasks, InkPfExpTask * __restrict__ raw_tasks) {
    uint32_t n_tasks = 0u;
    uint16_t bcnt[17]{};
    for (uint32_t e = 0u; e < INK_NUM_EXPERTS; ++e) {
        uint32_t rem = hdr->cnt[e];
        if (rem == 0u) continue;
        uint32_t o = hdr->off[e];
        while (rem > 0u) {
            const uint32_t m = (rem > 128u) ? 128u : rem;
            const uint32_t xpn = (m > 64u) ? 2u : 1u;
            const uint32_t m0 = (xpn == 2u) ? ((m + 1u) >> 1) : m;
            const uint32_t m1 = m - m0;
            const uint32_t rg = (m0 + 7u) >> 3;
            const uint32_t bkt = rg * xpn;
            raw_tasks[n_tasks++] = {uint16_t(e), uint16_t(o), uint8_t(m0), uint8_t(m1), uint8_t(rg), uint8_t(xpn)};
            ++bcnt[bkt];
            o += m;
            rem -= m;
        }
    }
    uint16_t boff[17]{};
    uint16_t acc_o = 0u;
    for (uint32_t b = 16u; b >= 1u; --b) {
        boff[b] = acc_o;
        acc_o = uint16_t(acc_o + bcnt[b]);
    }
    for (uint32_t i = 0u; i < n_tasks; ++i) {
        const uint32_t bkt = uint32_t(raw_tasks[i].rg) * uint32_t(raw_tasks[i].xpn);
        tasks[boff[bkt]++] = raw_tasks[i];
    }
    return n_tasks;
}

// ---- Phase B: 15-Expert-Parallel m <= 128 (x_pass_n <= 2, 1x weight read!) Zero-Core-0-Funnel Routed MoE ----
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_moe_phase_b(const volatile InkLayerDesc &ld, uint32_t N,
                                                                      uint32_t d_x_mlp, uint32_t d_moe_acc_s1,
                                                                      uint32_t ds0, uint32_t dsn,
                                                                      uint32_t &cyc_gu, uint32_t &cyc_dn) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t sub = c.bank_sub;
    const uint32_t bw = c.bank_workers;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const bool spill_s1 = (dsn > 1u && N > 1280u);
    auto *moe_acc0 = (float *)kPfMoeAcc0L1;
    auto *moe_acc1 = (float *)(spill_s1 ? kPfMoeAcc1SpillL1 : kPfMoeAcc1ResL1);

    // 1. Build InkPfExpHdr + InkPfExpIndex on Core 0 FIRST (zero delay before root!), then zero moe_acc in parallel!
    sync_chip_then_root([&]() {
        noc0_read_fast(ch0, c.scratch_dram_addr + INK_DSCR_PF_ROUTE, INK_X_ACT_ADDR, N * sizeof(InkPfRoute));
        noc0_read_fast(ch0, ld.moe_f13_dram, INK_KV_SCRATCH_ADDR + 512u, 512u);
        const auto *rt = (const InkPfRoute *)INK_X_ACT_ADDR;
        auto *hdr = (InkPfExpHdr *)kPfExpHdrL1;
        auto *idx = (InkPfExpIndex *)kPfExpIdxL1;
        pf_build_exp_index_o3(rt, N, hdr, idx);
        FENCE();
        noc0_mcast_all(kPfExpHdrL1, kPfExpHdrL1, sizeof(InkPfExpHdr));
        noc0_mcast_all(kPfExpIdxL1, kPfExpIdxL1, (N * INK_TOP_K * 2u + 15u) & ~15u);
        noc0_mcast_all(kPfExpIdxL1 + offsetof(InkPfExpIndex, wt), kPfExpIdxL1 + offsetof(InkPfExpIndex, wt),
                       (N * INK_TOP_K * 2u + 15u) & ~15u);
        noc0_mcast_all(INK_AUX_L1_ADDR + 36864u, INK_KV_SCRATCH_ADDR + 512u, 512u, true);
    });
    {
        const uint32_t nw = N * 16u;
        pf_zero_u32_o3((uint32_t *)moe_acc0, nw);
        if (dsn > 1u && !spill_s1) {
            pf_zero_u32_o3((uint32_t *)moe_acc1, nw);
        }
    }

    // 2. Flatten & bucket-sort active (eid, off, m <= 128, x_pass_n <= 2, rg = 1..8) tasks by work DESCENDING!
    const auto *hdr = (const InkPfExpHdr *)kPfExpHdrL1;
    const auto *idx = (const InkPfExpIndex *)kPfExpIdxL1;
    const auto *f13_all = (const float *)(INK_AUX_L1_ADDR + 36864u);
    auto *tasks = (InkPfExpTask *)(INK_REDUCE_BUF_ADDR + 0x0000u);     // up to 512 tasks = 4 KiB
    auto *raw_tasks = (InkPfExpTask *)(INK_REDUCE_BUF_ADDR + 0x2000u); // 4 KiB
    const uint32_t n_tasks = pf_build_exp_tasks_o3(hdr, tasks, raw_tasks);

    constexpr uint32_t kDnRecvL1 = kPfParX0L1; // 240 KiB (15 * 16 KiB, reused safely during 2c!)
    const uint32_t vc_rd = sub & 3u;

    for (uint32_t ti = 0u; ti < n_tasks; ti += bw) {
        const uint32_t nw = (n_tasks - ti < bw) ? (n_tasks - ti) : bw;
        const bool active = (sub < nw);

        const uint32_t t_g0 = wall_clock();
        // 2a. 15x Parallel 8-Bank Same-Sub All-Gather for x_pass_n <= 2 (ZERO Core-0 funnel!)
        if (active) {
            const InkPfExpTask &tk = tasks[ti + sub];
            const uint32_t rg_e = tk.rg;
            const uint32_t R_e = rg_e * 8u;
            const uint32_t x_tb = rg_e * 256u;
            for (uint32_t p = 0u; p < tk.xpn; ++p) {
                const uint32_t mp = (p == 0u) ? tk.m0 : tk.m1;
                const uint32_t off_p = tk.off + ((p == 0u) ? 0u : uint32_t(tk.m0));
                const uint32_t x_dst = (p == 0u) ? kPfParX0L1 : kPfParX1L1;
                uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
                for (uint32_t r = 0u; r < mp; ++r) {
                    while ((uint32_t)(rd_iss - PHYS_RD32(kNoc0RdResp)) >= 6u) {}
                    noc0_read_raw(c.dram_noc0, d_x_mlp + uint32_t(idx->tok[off_p + r]) * 576u,
                                  INK_KV_SCRATCH_ADDR + r * 576u, 576u, 8u, vc_rd);
                    ++rd_iss;
                }
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
                while (!noc_id_idle(kNoc0, 8u)) {}
                FENCE();

                {
                    volatile InkMailbox &m_cp = mb();
                    m_cp.vec_mode = INK_CPU_MOE_TRANSPOSE_2A;
                    m_cp.x_act_addr = INK_KV_SCRATCH_ADDR;
                    m_cp.out_base_l1 = x_dst;
                    m_cp.num_strips = bank;
                    m_cp.num_sub = 576u;
                    m_cp.k_tiles = mp;
                    m_cp.num_rows = R_e;
                    m_cp.vec_src0 = x_tb >> 2;
                    run_ink_cpu_par();
                }
                for (uint32_t step = 1u; step < 8u; ++step) {
                    const uint32_t db = (bank + step) & 7u;
                    const uint32_t dst_c = c.all_coords[sub * 8u + db];
                    for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
                        const uint32_t off_b = (s * 8u + bank) * x_tb;
                        noc0_write_nb(dst_c, x_dst + off_b, x_dst + off_b, x_tb);
                    }
                }
            }
            noc0_wait_writes();
        }
        sync_chip();

        // 2b. 15x Parallel moe_gu (1x weight read for m<=128!) + SFPU SwiGLU + 8-Bank H_0/H_1 Exchange
        if (active) {
            const InkPfExpTask &tk = tasks[ti + sub];
            const uint32_t rg_e = tk.rg;
            const uint32_t tb_e = rg_e * 256u;
            const uint32_t sb_e = rg_e * 512u;
            const uint32_t ebase = ld.moe_gu_dram + uint32_t(tk.eid) * ld.moe_gu_exp_stride;
            const uint32_t xp_addrs[2] = {kPfParX0L1, kPfParX1L1};
            run_mvmul_mt_range(c.dram_noc0, ebase, 0u, INK_MOE_GU_SPB, INK_DIM / 16u, INK_DIM * 9u,
                               INK_WFMT_BFP4_NT, rg_e, kPfParX0L1, kPfParOutL1, 0u, tk.xpn, xp_addrs,
                               kPfMoeRingL1, kPfMoeRingCap);
            const float f13_e = f13_all[tk.eid];
            for (uint32_t p = 0u; p < tk.xpn; ++p) {
                const uint32_t out_p = kPfParOutL1 + p * (INK_MOE_GU_SPB * sb_e);
                const uint32_t h_dst = (p == 0u) ? kPfParH0L1 : kPfParH1L1;
                run_ink_sfpu(INK_SFPU_SWIGLU, rg_e * 2u, 9u, out_p, 0u, INK_KV_SCRATCH_ADDR,
                             gl_rv::f32_bits(f13_e), gl_rv::f32_bits(0.08f * f13_e));
                for (uint32_t q = 0u; q < 9u; ++q) {
                    const uint32_t g_strip = q * 8u + bank;
                    copy_u32(h_dst + g_strip * tb_e, INK_KV_SCRATCH_ADDR + q * tb_e, tb_e >> 2);
                }
                FENCE();
                // Send from h_dst (disjoint between pass 0 & pass 1!) so pass 0 NOC writes overlap pass 1 SwiGLU!
                for (uint32_t step = 1u; step < 8u; ++step) {
                    const uint32_t db = (bank + step) & 7u;
                    const uint32_t dst_c = c.all_coords[sub * 8u + db];
                    for (uint32_t q = 0u; q < 9u; ++q) {
                        const uint32_t g_strip = q * 8u + bank;
                        noc0_write_nb(dst_c, h_dst + g_strip * tb_e, h_dst + g_strip * tb_e, tb_e);
                    }
                }
            }
            noc0_wait_writes();
        }
        sync_chip();
        cyc_gu += wall_clock() - t_g0;

        // 2c. 15x Parallel moe_dn (1x weight read for m<=128!) + Intra-Bank Scatter + 5-RISC Parallel moe_acc!
        const uint32_t t_d0 = wall_clock();
        if (active) {
            const InkPfExpTask &tk = tasks[ti + sub];
            const uint32_t rg_e = tk.rg;
            const uint32_t sb_e = rg_e * 512u;
            const uint32_t hp_addrs[2] = {kPfParH0L1, kPfParH1L1};
            run_mvmul_mt_range(c.dram_noc0, ld.moe_dn_dram + uint32_t(tk.eid) * ld.moe_dn_exp_stride,
                               0u, INK_MOE_DN_SPB, INK_MOE_INTER / 16u, INK_MOE_INTER * 9u,
                               INK_WFMT_BFP4_NT, rg_e, kPfParH0L1, kPfParOutL1, 0u, tk.xpn, hp_addrs,
                               kPfMoeRingL1, kPfMoeRingCap);
            for (uint32_t p = 0u; p < tk.xpn; ++p) {
                const uint32_t out_p = kPfParOutL1 + p * (INK_MOE_DN_SPB * sb_e);
                for (uint32_t step = 0u; step < bw; ++step) {
                    uint32_t dst_sub = sub + step;
                    if (dst_sub >= bw) dst_sub -= bw;
                    const uint32_t d_s0 = strip_range_start(INK_DIM_SPB, dst_sub, bw);
                    const uint32_t d_sn = strip_range_count(INK_DIM_SPB, dst_sub, bw);
                    noc0_write_nb(c.all_coords[dst_sub * 8u + bank], kDnRecvL1 + sub * 16384u + p * 8192u,
                                  out_p + d_s0 * sb_e, d_sn * sb_e);
                }
            }
            noc0_wait_writes();
        }
        sync_chip();
        if (spill_s1) {
            if (ti == 0u) pf_zero_u32_o3((uint32_t *)moe_acc1, N * 16u);
            else noc0_read_fast(c.dram_noc0, d_moe_acc_s1, (uint32_t)moe_acc1, N * 64u);
        }
        // 5-RISC Parallel moe_acc (BRISC + NCRISC + TRISC0 + TRISC1 + TRISC2, 1 launch per wave!)
        {
            volatile InkMailbox &m_cp = mb();
            m_cp.vec_mode = INK_CPU_MOE_ACC;
            m_cp.x_act_addr = kDnRecvL1;
            m_cp.w_base_l1 = (uint32_t)(tasks + ti);
            m_cp.out_base_l1 = (uint32_t)moe_acc0;
            m_cp.vec_out = (uint32_t)moe_acc1;
            m_cp.vec_src0 = (uint32_t)idx->tok;
            m_cp.vec_src1 = (uint32_t)idx->wt;
            m_cp.num_strips = nw;
            m_cp.num_sub = dsn;
            m_cp.k_tiles = N;
            run_ink_cpu_par();
        }
        if (spill_s1 && (ti + bw < n_tasks)) {
            FENCE();
            noc1_write_sync(c.dram_noc1, d_moe_acc_s1, (uint32_t)moe_acc1, N * 64u, sub & 3u);
        }
        sync_chip();
        cyc_dn += wall_clock() - t_d0;
    }
}

// ---- INK_CMD_PREFILL64: Phase A/B Chunked Prefill (N = 33..1024 tokens/chunk!) ----
[[gnu::noinline, gnu::optimize("Os")]] [[gnu::optimize("Os")]] static void cmd_prefill_m64() {
    const volatile InkDecCfg &c = cfg_ro();
    volatile InkDecCmd &cmd = cmd_rw();
    MtState64L1 &st = pf_st();

    const uint32_t cyc_start = wall_clock();
    uint32_t cyc_attn = 0u, cyc_gu = 0u, cyc_dn = 0u, cyc_glue = 0u, cyc_lmh = 0u;

    InkPfDesc pfd;
    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PF_DESC,
                   INK_KV_SCRATCH_ADDR, sizeof(InkPfDesc));
    memcpy(&pfd, (const void *)INK_KV_SCRATCH_ADDR, sizeof(InkPfDesc));

    const uint32_t N = pfd.N; // 33..1024
    const uint32_t flags = pfd.flags;
    const bool capture_taps = (flags & 16u) != 0u;
    const uint32_t slot = pfd.slot_id;
    const uint32_t bank = c.dram_bank;
    const uint32_t sub = c.bank_sub;
    const uint32_t bw = c.bank_workers;
    const uint32_t ds0 = strip_range_start(INK_DIM_SPB, sub, bw);
    const uint32_t dsn = strip_range_count(INK_DIM_SPB, sub, bw);

    const uint32_t pf_work = c.scratch_dram_addr + INK_DSCR_PF_WORK;
    const uint32_t d_Q      = pf_work + 0x000000u; // 3.19 MiB (<= 45 chunks * 24 * 3072 B)
    const uint32_t d_G      = pf_work + 0x330000u; // 3.19 MiB
    const uint32_t d_R      = pf_work + 0x660000u; // 448 KiB
    const uint32_t d_S      = pf_work + 0x6D0000u; // 320 KiB
    const uint32_t d_DV     = pf_work + 0x720000u; //  64 KiB (msg_w0_mlp[N<=2048] at +4096)
    const uint32_t d_O      = pf_work + 0x730000u; // 1.5 MiB (N <= 2048 * 384 * 2 B BF16 FA2 out)
    const uint32_t d_K_pack = pf_work + 0x8B0000u; // 576 KiB (<= 45 chunks * 12 KiB or 32 * 16 KiB)
    const uint32_t d_V_pack = pf_work + 0x940000u; // 576 KiB (ends at 0x9D0000 <= 10 MiB!)

    // Adaptive M_ch in {16, 32, 48, 64} for N <= 512 (single-wave); M_ch = 64 for N > 512 (optimal FA2/Phase C!)
    const uint32_t raw_m_ch = (N + bw - 1u) / bw;
    const uint32_t M_ch = (N <= 512u) ? ((raw_m_ch + 15u) & ~15u) : 64u;
    const uint32_t rg_ch = M_ch >> 3;              // 2, 4, 6, or 8
    const uint32_t ns_ch = M_ch >> 4;              // 1, 2, 3, or 4
    const uint32_t out_st_b = rg_ch * 512u;        // 1024, 2048, 3072, or 4096 B
    const uint32_t n_chunks = (N + M_ch - 1u) / M_ch;

    const uint32_t pf_state = c.scratch_dram_addr + INK_DSCR_PF_STATE;
    const uint32_t d_x_mlp  = pf_state; // 2 MiB: [N<=2048][576 B] per bank
    // Unified bank-full DRAM state (10 slots * n_chunks<=45 * 72 KiB <= 31.64 MiB/bank):
    //   0..3=bs[0..3], 4=pre_loop_h, 5=pre_loop_bs0, 6=prev_s0, 7=prev_s1, 8=h, 9=resid
    const uint32_t d_core_sub = pf_state + 0x200000u;
    const uint32_t d_moe_acc_s1 = pf_state + 0x2400000u + (sub < 3u ? sub : 0u) * 0x20000u; // at +36 MiB <= 42 MiB!
    auto save_sub18 = [&](uint32_t cs, uint32_t ch, uint32_t src_l1) {
        FENCE();
        noc1_write_sync(c.dram_noc1, d_core_sub + (cs * n_chunks + ch) * kSubStBytes, src_l1, kSubStBytes, sub & 3u);
    };
    auto load_sub18 = [&](uint32_t cs, uint32_t ch, uint32_t dst_l1) {
        noc0_read_fast(c.dram_noc0, d_core_sub + (cs * n_chunks + ch) * kSubStBytes, dst_l1, kSubStBytes);
    };

    // 15x parallel initial BF16 embed load [N, 2304] -> FP32 [18][64][16] -> d_core_sub[8]
    for (uint32_t w = 0u; w * bw < n_chunks; ++w) {
        const uint32_t ch = w * bw + sub;
        if (ch < n_chunks) {
            const uint32_t t0 = ch * M_ch;
            const uint32_t M = (N - t0 < M_ch) ? (N - t0) : M_ch;
            for (uint32_t r0 = 0u; r0 < M; r0 += 8u) {
                const uint32_t rc = (M - r0 < 8u) ? (M - r0) : 8u;
                noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PF_X_IN + (t0 + r0) * (INK_DIM * 2u),
                               INK_KV_SCRATCH_ADDR, rc * (INK_DIM * 2u));
                pf_unpack_embed_bf16((const uint16_t *)INK_KV_SCRATCH_ADDR, (float *)kSubStA, bank, r0, rc);
            }
            if (M < 64u) {
                auto *dst_st = (float *)kSubStA;
                for (uint32_t s = 0u; s < INK_DIM_SPB; ++s)
                    for (uint32_t r = M; r < 64u; ++r) {
                        auto *d32 = (uint32_t *)(dst_st + s * 1024u + r * 16u);
                        for (uint32_t k = 0u; k < 16u; ++k) d32[k] = 0u;
                    }
            }
            save_sub18(8u, ch, kSubStA);
        }
    }
    sync_chip();

    auto save_mtp_tap_sub18 = [&](uint32_t tap_idx, uint32_t t0, uint32_t m_sub, uint32_t src_addr) {
        const uint32_t tap_base = c.scratch_dram_addr + INK_DSCR_MTP_TAPS + tap_idx * (INK_DIM_SPB * INK_MTP_TAP_STRIP_B);
        const auto *src_f = (const float *)src_addr;
        auto *buf = (uint16_t *)INK_KV_SCRATCH_ADDR;
        const uint32_t wr_bytes = ((m_sub * 32u) + 63u) & ~63u;
        uint32_t wr = PHYS_RD32(kNoc1WrAck);
        for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
            uint16_t *dst = buf + s * 1024u;
            const float *sp = src_f + s * 1024u;
            for (uint32_t r = 0u; r < m_sub; ++r)
                for (uint32_t k = 0u; k < 16u; ++k) dst[r * 16u + k] = fast_f32_to_bf16(sp[r * 16u + k]);
            for (uint32_t r = m_sub; r < (wr_bytes >> 5); ++r)
                for (uint32_t k = 0u; k < 16u; ++k) dst[r * 16u + k] = 0u;
            FENCE();
            noc1_write_nb(c.dram_noc1, tap_base + s * INK_MTP_TAP_STRIP_B + t0 * 32u,
                          (uint32_t)dst, wr_bytes, wr, sub & 3u);
        }
        noc1_wait_writes(wr);
    };

    uint32_t nb_bs = 0u, full_slot = 0u, swa_slot = 0u;

    for (uint32_t app = 0u; app < INK_NUM_APPS; ++app) {
        uint32_t l = 0u, pass = 0u;
        if (app < 6u) { l = app; pass = 0u; }
        else if (app < 18u) { l = app; pass = 0u; }
        else if (app < 30u) { l = 6u + (app - 18u); pass = 1u; }
        else if (app < 42u) { l = 6u + (app - 30u); pass = 2u; }
        else { l = 18u + (app - 42u); pass = 0u; }

        const volatile InkLayerDesc &ld = layer_ro(l);
        const bool is_full = (ld.is_full != 0u);
        const bool is_loop = (ld.is_loop != 0u);
        const bool is_bnd = (ld.is_boundary != 0u);
        const bool has_msg = (is_loop && pass > 0u);
        const uint32_t nb_bs_in = (app == 18u || app == 30u) ? 1u : nb_bs;

        // ---- PASS A1: 15x sub-Parallel Token-Sharded Pre-FA2 (ZERO Core-0 funnel, 15x fewer waves!) ----
        {
            const bool same_qkv = (!is_full && !has_msg);
            const uint32_t kv_hist_base = kv_conv_dram_addr(c, slot, app);
            constexpr uint32_t kSubHistRecv = INK_STATE_L1_ADDR + 4096u; // 3 KiB: K(1536 B) + V(1536 B)

            for (uint32_t w = 0u; w * bw < n_chunks; ++w) {
                const uint32_t nw = (n_chunks - w * bw < bw) ? (n_chunks - w * bw) : bw;
                const bool active = (sub < nw);
                const uint32_t ch = w * bw + sub;
                const uint32_t t0 = ch * M_ch;
                const uint32_t M = active ? ((N - t0 < M_ch) ? (N - t0) : M_ch) : M_ch;
                const uint32_t pos_first = pfd.pos0 + t0;

                const uint32_t t_g0 = wall_clock();
                if (active) {
                    load_sub18(8u, ch, kSubStA);
                    if (capture_taps) {
                        if (app == 5u) save_mtp_tap_sub18(0u, t0, M, kSubStA);
                        else if (app == 23u) save_mtp_tap_sub18(1u, t0, M, kSubStA);
                        else if (app == 41u) save_mtp_tap_sub18(2u, t0, M, kSubStA);
                    }
                    if (app == 6u) {
                        save_sub18(4u, ch, kSubStA);
                        load_sub18(0u, ch, kSubStB);
                        save_sub18(5u, ch, kSubStB);
                    }
                }
                if (app == 18u || app == 30u) {
                    sub_unorm(kSubStA, kSubStB, M, active);
                    if (active) {
                        save_sub18(7u, ch, kSubStB);
                        load_sub18(2u, ch, kSubStB);
                        save_sub18(6u, ch, kSubStB);
                        load_sub18(4u, ch, kSubStA);
                        load_sub18(5u, ch, kSubStB);
                        save_sub18(0u, ch, kSubStB);
                    }
                }
                if (active) save_sub18(9u, ch, kSubStA);

                if (l == 0u) {
                    // x_q already in kSubStA
                } else if (is_full) {
                    sub_block_res(ld.attn_res_q_dram, 3u, nb_bs_in, d_core_sub, n_chunks, ch, kSubStA,
                                  kSubStA, kSubStB, kSubStC, M, active);
                } else {
                    sub_block_res(ld.attn_res_q_dram, 1u, nb_bs_in, d_core_sub, n_chunks, ch, kSubStA,
                                  kSubStA, 0u, 0u, M, active);
                }

                if (has_msg) {
                    auto *msg_w0 = (float (*)[64])(INK_STATE_L1_ADDR + 8192u); // 1 KiB
                    auto *ldot = (float *)(INK_KV_SCRATCH_ADDR + 2048u);
                    auto *gdot = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
                    auto *rq_b = (float *)(INK_KV_SCRATCH_ADDR + 8192u);
                    auto *ld_bc = (float *)INK_LOCAL_OUT_ADDR;
                    if (active) {
                        load_sub18(6u, ch, kSubPs0L1);
                        load_sub18(7u, ch, kSubPs1L1);
                    }
                    const uint32_t j = l - INK_LOOP_START;
                    for (uint32_t kp = 0u; kp < 4u; kp += 2u) {
                        if (active) {
                            for (uint32_t ki = 0u; ki < 2u; ++ki) {
                                const uint32_t k = kp + ki;
                                const uint32_t mq_off = (j * 4u + k) * (INK_DIM_SPB * 64u);
                                noc0_read_fast(c.dram_noc0, c.msg_queries_dram + mq_off, INK_KV_SCRATCH_ADDR, INK_DIM_SPB * 64u);
                                pf_bcast_strip4((const float *)INK_KV_SCRATCH_ADDR, rq_b, INK_DIM_SPB);
                                FENCE();
                                float *ld_k = ldot + ki * (M * 2u);
                                mb().x_pass_addrs[0] = kSubPs0L1;
                                run_ink_sfpu(INK_SFPU_BRES_DOT, INK_DIM_SPB, 2u, kSubPs1L1,
                                             (uint32_t)rq_b, (uint32_t)ld_bc);
                                for (uint32_t r = 0u; r < M; ++r) {
                                    ld_k[r * 2u + 0u] = ld_bc[r * 16u];
                                    ld_k[r * 2u + 1u] = ld_bc[1024u + r * 16u];
                                }
                            }
                        }
                        sub_allreduce_sum_f32(ldot, gdot, M * 4u, active);
                        if (active) {
                            for (uint32_t ki = 0u; ki < 2u; ++ki) {
                                const float *gd = gdot + ki * (M * 2u);
                                for (uint32_t r = 0u; r < M; ++r) msg_w0[kp + ki][r] = fast_sigmoidf(gd[r * 2u] - gd[r * 2u + 1u]);
                            }
                        }
                    }
                    if (active) {
                        FENCE();
                        noc1_write_sync(c.dram_noc1, d_DV + 4096u + t0 * 4u, (uint32_t)msg_w0[3], M_ch * 4u, sub & 3u);
                        if (!is_full) {
                            copy_u32(kSubStB, kSubStA, kSubStBytes >> 2);
                            copy_u32(kSubStC, kSubStA, kSubStBytes >> 2);
                        }
                    }
                    const uint32_t x_addrs[3] = {kSubStA, kSubStB, kSubStC};
                    auto *mw_bcast = (float *)(INK_LOCAL_OUT_ADDR + 32768u);
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        if (active) {
                            pf_fill_mw_bcast(msg_w0[k], mw_bcast, M);
                            FENCE();
                            mb().x_pass_addrs[0] = kSubPs0L1;
                            run_ink_sfpu(INK_SFPU_BRES_MIX, INK_DIM_SPB, 2u, kSubPs1L1,
                                         (uint32_t)mw_bcast, kSubStD);
                        }
                        sub_message_gate(x_addrs[k], kSubStD, ld.ctrl_down_dram[k], ld.ctrl_forget_dram[k],
                                         ld.ctrl_gain_dram[k], M, active);
                    }
                }
                cyc_glue += wall_clock() - t_g0;

                const uint32_t t_a0 = wall_clock();
                sub_rmsnorm_and_exchange_x(kSubStA, ld.norm0_dram, M, rg_ch, active, kSubX64L1);
                if (active) {
                    // WQ (24 strips BFP4_NT) & WGate (24 strips BFP4_NT) at adaptive rg_ch!
                    run_mvmul_mt_range(c.dram_noc0, ld.wq_dram, 0u, INK_Q_SPB, INK_DIM / 16u, INK_DIM * 9u,
                                       INK_WFMT_BFP4_NT, rg_ch, kSubX64L1, INK_LOCAL_OUT_ADDR, 0u, 0u, nullptr,
                                       kSubRingL1, kSubRingCap);
                    FENCE();
                    noc1_write_sync(c.dram_noc1, d_Q + ch * 24u * out_st_b, INK_LOCAL_OUT_ADDR, 24u * out_st_b, sub & 3u);
                    run_mvmul_mt_range(c.dram_noc0, ld.wgate_dram, 0u, INK_Q_SPB, INK_DIM / 16u, INK_DIM * 9u,
                                       INK_WFMT_BFP4_NT, rg_ch, kSubX64L1, INK_LOCAL_OUT_ADDR, 0u, 0u, nullptr,
                                       kSubRingL1, kSubRingCap);
                    FENCE();
                    uint32_t wr_grs = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t goff = 0u; goff < 24u * out_st_b; goff += 16384u) {
                        const uint32_t glen = (24u * out_st_b - goff < 16384u) ? (24u * out_st_b - goff) : 16384u;
                        noc1_write_nb(c.dram_noc1, d_G + ch * 24u * out_st_b + goff, INK_LOCAL_OUT_ADDR + goff, glen, wr_grs, sub & 3u);
                    }
                    // WR_sink (5 strips BFP8 -> upper 32 KiB of INK_LOCAL_OUT_ADDR, overlapped with d_G write!)
                    constexpr uint32_t kRsOutL1 = INK_LOCAL_OUT_ADDR + 0x18000u; // +96 KiB (20 KiB <= 32 KiB)
                    run_mvmul_mt_range(c.dram_noc0, ld.wr_sink_dram, 0u, 5u, INK_DIM / 16u, INK_DIM * 17u,
                                       INK_WFMT_BFP8, rg_ch, kSubX64L1, kRsOutL1, 0u, 0u, nullptr,
                                       kSubRingL1, kSubRingCap);
                    FENCE();
                    noc1_write_nb(c.dram_noc1, d_R + ch * 3u * out_st_b, kRsOutL1, 3u * out_st_b, wr_grs, sub & 3u);
                    noc1_write_nb(c.dram_noc1, d_S + ch * 2u * out_st_b, kRsOutL1 + 3u * out_st_b, 2u * out_st_b, wr_grs, sub & 3u);
                    if (same_qkv) {
                        run_mvmul_mt_range(c.dram_noc0, ld.wk_dram, 0u, INK_KV_SPB, INK_DIM / 16u, INK_DIM * 17u,
                                           INK_WFMT_BFP8, rg_ch, kSubX64L1, kSubStA, 0u, 0u, nullptr,
                                           kSubRingL1, kSubRingCap);
                        run_mvmul_mt_range(c.dram_noc0, ld.wv_dram, 0u, INK_KV_SPB, INK_DIM / 16u, INK_DIM * 17u,
                                           INK_WFMT_BFP8, rg_ch, kSubX64L1, kSubStA + 32768u, 0u, 0u, nullptr,
                                           kSubRingL1, kSubRingCap);
                    }
                    noc1_wait_writes(wr_grs);
                }
                if (!same_qkv) {
                    sub_rmsnorm_and_exchange_x(kSubStB, is_full ? ld.norm1_dram : ld.norm0_dram, M, rg_ch, active, kSubX64L1);
                    if (active) {
                        run_mvmul_mt_range(c.dram_noc0, ld.wk_dram, 0u, INK_KV_SPB, INK_DIM / 16u, INK_DIM * 17u,
                                           INK_WFMT_BFP8, rg_ch, kSubX64L1, kSubStA, 0u, 0u, nullptr,
                                           kSubRingL1, kSubRingCap);
                        if (is_full) {
                            noc0_read_fast(c.dram_noc0, ld.k_sconv_proj_dram, INK_KV_SCRATCH_ADDR, 4u * INK_DIM * 4u);
                            volatile InkMailbox &m_cp = mb();
                            m_cp.vec_mode = INK_CPU_SCONV_PROJ;
                            m_cp.x_act_addr = kSubX64L1;
                            m_cp.w_base_l1 = INK_KV_SCRATCH_ADDR;
                            m_cp.out_base_l1 = INK_STATE_L1_ADDR;
                            m_cp.num_strips = M * 4u;
                            m_cp.num_sub = M_ch;
                            run_ink_cpu_par();
                        }
                    }
                    sub_rmsnorm_and_exchange_x(kSubStC, is_full ? ld.norm2_dram : ld.norm0_dram, M, rg_ch, active, kSubX64L1);
                    if (active) {
                        run_mvmul_mt_range(c.dram_noc0, ld.wv_dram, 0u, INK_KV_SPB, INK_DIM / 16u, INK_DIM * 17u,
                                           INK_WFMT_BFP8, rg_ch, kSubX64L1, kSubStA + 32768u, 0u, 0u, nullptr,
                                           kSubRingL1, kSubRingCap);
                        if (is_full) {
                            noc0_read_fast(c.dram_noc0, ld.v_sconv_proj_dram, INK_KV_SCRATCH_ADDR, 4u * INK_DIM * 4u);
                            volatile InkMailbox &m_cp = mb();
                            m_cp.vec_mode = INK_CPU_SCONV_PROJ;
                            m_cp.x_act_addr = kSubX64L1;
                            m_cp.w_base_l1 = INK_KV_SCRATCH_ADDR;
                            m_cp.out_base_l1 = INK_STATE_L1_ADDR + 1024u;
                            m_cp.num_strips = M * 4u;
                            m_cp.num_sub = M_ch;
                            run_ink_cpu_par();
                        }
                    }
                }

                // 15x Parallel Causal K/V ShortConv + KV Cache Write + Zero-Repack d_KV_pack!
                const uint32_t kv_st_f32 = M_ch * 16u;
                if (active && sub + 1u < nw) {
                    auto *send_h = (float *)INK_KV_SCRATCH_ADDR; // 3072 B: K[3][128] + V[3][128]
                    for (uint32_t is_v = 0u; is_v < 2u; ++is_v) {
                        const auto *kv_st = (const float *)(kSubStA + is_v * 32768u);
                        float *dst_h = send_h + is_v * 384u;
                        for (uint32_t ti = 0u; ti < 3u; ++ti) {
                            const uint32_t r = (M_ch - 1u) - ti;
                            for (uint32_t s = 0u; s < 8u; ++s) {
                                const float *sp = kv_st + s * kv_st_f32 + r * 16u;
                                float *dp = dst_h + ti * 128u + s * 16u;
                                if (is_full) {
                                    for (uint32_t k = 0u; k < 16u; ++k) dp[k] = bf16_to_f32(fast_f32_to_bf16(sp[k]));
                                } else {
                                    for (uint32_t k = 0u; k < 16u; ++k) dp[k] = sp[k];
                                }
                            }
                        }
                    }
                    FENCE();
                    noc0_write_nb(c.all_coords[(sub + 1u) * 8u + bank], kSubHistRecv, INK_KV_SCRATCH_ADDR, 3072u);
                    noc0_wait_writes();
                }
                sync_chip();

                if (active) {
                    for (uint32_t is_v = 0u; is_v < 2u; ++is_v) {
                        const bool is_k = (is_v == 0u);
                        const auto *kv_st = (const float *)(kSubStA + is_v * 32768u);
                        auto *y_loc = (float *)kSubStB;
                        auto *taps = (float *)INK_KV_SCRATCH_ADDR;
                        auto *hist = (float *)(INK_KV_SCRATCH_ADDR + 2048u);
                        auto *n2_v = (float *)(INK_KV_SCRATCH_ADDR + 28672u);
                        noc0_read_fast(c.dram_noc0, is_k ? ld.k_sconv_dram : ld.v_sconv_dram, INK_KV_SCRATCH_ADDR, 2048u);
                        const uint32_t kv_hist_dram = kv_hist_base + (is_k ? 0u : 1536u);
                        if (sub == 0u) {
                            if (w == 0u && pfd.pos0 == 0u) {
                                for (uint32_t i = 0u; i < 384u; ++i) hist[i] = 0.0f;
                            } else {
                                noc0_read_fast(c.dram_noc0, kv_hist_dram, (uint32_t)hist, 1536u);
                            }
                        } else {
                            copy_u32((uint32_t)hist, kSubHistRecv + (is_k ? 0u : 1536u), 384u);
                        }
                        if (!is_full) {
                            auto *taps_b = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
                            auto *x_ext  = (float *)(INK_KV_SCRATCH_ADDR + 8192u);
                            auto *ssq_o  = (float *)(INK_KV_SCRATCH_ADDR + 24576u);
                            for (uint32_t r = 0u; r < M; ++r) n2_v[r] = 0.0f;
                            for (uint32_t s0 = 0u; s0 < 8u; s0 += 2u) {
                                for (uint32_t si = 0u; si < 2u; ++si) {
                                    const uint32_t s = s0 + si;
                                    const uint32_t gd0 = s * 16u;
                                    for (uint32_t ti = 0u; ti < 4u; ++ti) {
                                        const float *ts = taps + ti * 128u + gd0;
                                        float *td = taps_b + si * 256u + ti * 64u;
                                        for (uint32_t k = 0u; k < 16u; ++k) {
                                            const float v = ts[k];
                                            td[0u + k] = v; td[16u + k] = v; td[32u + k] = v; td[48u + k] = v;
                                        }
                                    }
                                    float *xe = x_ext + si * (67u * 16u);
                                    copy_u32((uint32_t)(xe + 0u * 16u), (uint32_t)(hist + 256u + gd0), 16u);
                                    copy_u32((uint32_t)(xe + 1u * 16u), (uint32_t)(hist + 128u + gd0), 16u);
                                    copy_u32((uint32_t)(xe + 2u * 16u), (uint32_t)(hist +   0u + gd0), 16u);
                                    copy_u32((uint32_t)(xe + 3u * 16u), (uint32_t)(kv_st + s * kv_st_f32), M * 16u);
                                    copy_u32((uint32_t)(hist +   0u + gd0), (uint32_t)(xe + (M + 2u) * 16u), 16u);
                                    copy_u32((uint32_t)(hist + 128u + gd0), (uint32_t)(xe + (M + 1u) * 16u), 16u);
                                    copy_u32((uint32_t)(hist + 256u + gd0), (uint32_t)(xe + (M + 0u) * 16u), 16u);
                                }
                                FENCE();
                                run_ink_sfpu(INK_SFPU_SCONV4, 2u, 1u, (uint32_t)x_ext, (uint32_t)taps_b,
                                             (uint32_t)(y_loc + s0 * 1024u), 0u);
                                run_ink_sfpu(INK_SFPU_SUMSQ, 2u, 1u, (uint32_t)(y_loc + s0 * 1024u), 0u, (uint32_t)ssq_o);
                                for (uint32_t r = 0u; r < M; ++r) n2_v[r] += ssq_o[r * 16u];
                            }
                        } else {
                            const auto *d_all = (const float *)(INK_STATE_L1_ADDR + (is_k ? 0u : 1024u));
                            float *h0 = hist, *h1 = hist + 128u, *h2 = hist + 256u;
                            for (uint32_t r = 0u; r < M; ++r) {
                                const float dd0 = d_all[r * 4u + 0u], dd1 = d_all[r * 4u + 1u];
                                const float dd2 = d_all[r * 4u + 2u], dd3 = d_all[r * 4u + 3u];
                                float n2 = 0.0f;
                                for (uint32_t s = 0u; s < 8u; ++s) {
                                    const float *xp = kv_st + s * kv_st_f32 + r * 16u;
                                    float *yp = y_loc + s * 1024u + r * 16u;
                                    for (uint32_t k = 0u; k < 16u; ++k) {
                                        const uint32_t d = s * 16u + k;
                                        const float x0 = bf16_to_f32(fast_f32_to_bf16(xp[k]));
                                        const float y = (taps[d] + dd0) * x0 + (taps[128u + d] + dd1) * h0[d] +
                                                        (taps[256u + d] + dd2) * h1[d] + (taps[384u + d] + dd3) * h2[d];
                                        h2[d] = h1[d]; h1[d] = h0[d]; h0[d] = x0;
                                        yp[k] = y; n2 += y * y;
                                    }
                                }
                                n2_v[r] = n2;
                            }
                        }
                        if (sub + 1u == nw) {
                            FENCE();
                            noc1_write_sync(c.dram_noc1, kv_hist_dram, (uint32_t)hist, 1536u, sub & 3u);
                        }
                        for (uint32_t r = 0u; r < M; ++r) {
                            const float n2 = n2_v[r];
                            if (is_k) {
                                const float knorm = n2 * gl_rv::fast_rsqrt(n2 + 1e-12f);
                                float sc = kQkL2Clip * gl_rv::fast_rcp(knorm + 1e-6f);
                                if (sc > 1.0f) sc = 1.0f;
                                n2_v[r] = sc;
                            } else {
                                n2_v[r] = gl_rv::fast_rsqrt(n2 * kInv128 + kRmsEps);
                            }
                        }
                        auto *sc_b = (float *)(INK_KV_SCRATCH_ADDR + 24576u);
                        pf_fill_row16_bcast(n2_v, sc_b, M);
                        FENCE();
                        run_ink_sfpu(INK_SFPU_SCALE_OUT, 8u, 1u, (uint32_t)y_loc,
                                     (uint32_t)sc_b, INK_LOCAL_OUT_ADDR + 16384u, 0u, 1u);
                        {
                            volatile InkMailbox &m_cp = mb();
                            m_cp.vec_mode = INK_CPU_KV_TRANSPOSE;
                            m_cp.x_act_addr = INK_LOCAL_OUT_ADDR + 16384u;
                            m_cp.out_base_l1 = INK_LOCAL_OUT_ADDR;
                            m_cp.num_sub = M;
                            run_ink_cpu_par();
                        }
                        const uint32_t ns_kv = (M + 15u) >> 4;
                        const uint32_t pk_stride = ns_ch * 4096u;
                        if (is_k) {
                            pf_fa2_repack_k((const uint16_t *)INK_LOCAL_OUT_ADDR, INK_LOCAL_OUT_ADDR + 0x10000u, M, ns_kv);
                            FENCE();
                            noc1_write_sync(c.dram_noc1, d_K_pack + ch * pk_stride, INK_LOCAL_OUT_ADDR + 0x10000u, ns_kv * 4096u, sub & 3u);
                        } else {
                            volatile InkMailbox &m_vp = mb();
                            m_vp.nc_cmd = INK_NCCMD_REPACK_V;
                            m_vp.nc_k_tiles = 0u;
                            m_vp.nc_src = INK_LOCAL_OUT_ADDR;
                            m_vp.nc_dst = INK_LOCAL_OUT_ADDR + 0x10000u;
                            m_vp.nc_cnt = M;
                            FENCE();
                            const uint32_t vp_seq = m_vp.nc_go + 1u;
                            m_vp.nc_go = vp_seq;
                            FENCE();
                            while (m_vp.nc_done != vp_seq) { FENCE(); }
                            FENCE();
                            noc1_write_sync(c.dram_noc1, d_V_pack + ch * pk_stride, INK_LOCAL_OUT_ADDR + 0x10000u, 8u * ns_kv * 512u, sub & 3u);
                        }
                        uint32_t wr_kv = PHYS_RD32(kNoc1WrAck);
                        const bool tile_aligned = ((pos_first & 15u) == 0u) && ((M & 15u) == 0u);
                        if (is_full) {
                            const uint32_t max_b = ((pos_first + M - 1u) / INK_KV_BLOCK_SIZE) + 1u;
                            auto *pt_row = (uint16_t *)(INK_KV_SCRATCH_ADDR + 32768u);
                            noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                                           INK_KV_SCRATCH_ADDR + 32768u, ((max_b * 2u) + 63u) & ~63u);
                            if (tile_aligned) {
                                // Pack BF16 [M][128] at INK_LOCAL_OUT_ADDR -> BFP8 strip-major at INK_LOCAL_OUT_ADDR + 0x10000u
                                const auto *src_kv = (const uint16_t *)INK_LOCAL_OUT_ADDR;
                                const uint32_t bfp8_base = INK_LOCAL_OUT_ADDR + 0x10000u;
                                if (is_k) {
                                    for (uint32_t sk = 0u; sk < ns_kv; ++sk) {
                                        const uint32_t sb = bfp8_base + sk * 2176u;
                                        for (uint32_t kt = 0u; kt < 8u; ++kt) {
                                            auto *ep = (uint8_t *)(sb + kt * 16u);
                                            auto *dp = (uint8_t *)(sb + 128u + kt * 256u);
                                            for (uint32_t ci = 0u; ci < 16u; ++ci) {
                                                ink_pack_bfp8_row16(src_kv + (sk * 16u + ci) * 128u + kt * 16u, ep + ci, dp + ci * 16u);
                                            }
                                        }
                                    }
                                } else {
                                    // V_exp at bfp8_base ([ds=0..7][ns_kv*16]), V_dat at bfp8_base + 512 ([ds=0..7][ns_kv*256])
                                    for (uint32_t ds = 0u; ds < 8u; ++ds) {
                                        auto *ep_ds = (uint8_t *)(bfp8_base + ds * (ns_kv * 16u));
                                        auto *dp_ds = (uint8_t *)(bfp8_base + 512u + ds * (ns_kv * 256u));
                                        for (uint32_t sk = 0u; sk < ns_kv; ++sk) {
                                            for (uint32_t ci = 0u; ci < 16u; ++ci) {
                                                ink_pack_bfp8_row16(src_kv + (sk * 16u + ci) * 128u + ds * 16u,
                                                                    ep_ds + sk * 16u + ci, dp_ds + sk * 256u + ci * 16u);
                                            }
                                        }
                                    }
                                }
                                FENCE();
                                uint32_t r = 0u;
                                while (r < M) {
                                    const uint32_t pos = pos_first + r;
                                    const uint32_t blk = pt_row[pos / INK_KV_BLOCK_SIZE];
                                    const uint32_t oib = pos % INK_KV_BLOCK_SIZE;
                                    uint32_t cnt = M - r;
                                    if (cnt > INK_KV_BLOCK_SIZE - oib) cnt = INK_KV_BLOCK_SIZE - oib;
                                    const uint32_t sbase = c.full_kv_base + blk * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                                    const uint32_t sk_dst = oib >> 4, sk_src = r >> 4, nsk_c = cnt >> 4;
                                    if (is_k) {
                                        noc1_write_nb(c.dram_noc1, sbase + sk_dst * 2176u,
                                                      bfp8_base + sk_src * 2176u, nsk_c * 2176u, wr_kv, sub & 3u);
                                    } else {
                                        for (uint32_t ds = 0u; ds < 8u; ++ds) {
                                            noc1_write_nb(c.dram_noc1, sbase + 8704u + ds * 64u + sk_dst * 16u,
                                                          bfp8_base + ds * (ns_kv * 16u) + sk_src * 16u,
                                                          nsk_c * 16u, wr_kv, sub & 3u);
                                            noc1_write_nb(c.dram_noc1, sbase + 9216u + ds * 1024u + sk_dst * 256u,
                                                          bfp8_base + 512u + ds * (ns_kv * 256u) + sk_src * 256u,
                                                          nsk_c * 256u, wr_kv, sub & 3u);
                                        }
                                    }
                                    r += cnt;
                                }
                            } else {
                                for (uint32_t r = 0u; r < M; ++r) {
                                    const uint32_t pos = pos_first + r;
                                    const uint32_t blk = pt_row[pos / INK_KV_BLOCK_SIZE];
                                    const uint32_t oib = pos % INK_KV_BLOCK_SIZE;
                                    const uint32_t sbase = c.full_kv_base + blk * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                                    if (is_k) kv_write_k_tok_nb(c.dram_noc1, sbase, true, oib, INK_LOCAL_OUT_ADDR + r * 256u, wr_kv, sub & 3u, INK_KV_SCRATCH_ADDR + 4096u);
                                    else kv_write_v_tok_nb(c.dram_noc1, sbase, true, oib, INK_LOCAL_OUT_ADDR + r * 256u, wr_kv, sub & 3u, INK_KV_SCRATCH_ADDR + 4096u);
                                    noc1_wait_writes(wr_kv);
                                }
                            }
                        } else {
                            const uint32_t sbase = c.swa_kv_base + slot * INK_SWA_KV_USER_BANK + swa_slot * INK_SWA_KV_SLOT_BYTES;
                            if (tile_aligned) {
                                uint32_t r = 0u;
                                while (r < M) {
                                    const uint32_t rp = (pos_first + r) & (INK_SWA_WINDOW - 1u);
                                    uint32_t cnt = M - r;
                                    if (cnt > INK_SWA_WINDOW - rp) cnt = INK_SWA_WINDOW - rp;
                                    const uint32_t sk_dst = rp >> 4, sk_src = r >> 4, nsk_c = cnt >> 4;
                                    if (is_k) {
                                        noc1_write_nb(c.dram_noc1, sbase + sk_dst * 4096u,
                                                      INK_LOCAL_OUT_ADDR + 0x10000u + sk_src * 4096u, nsk_c * 4096u, wr_kv, sub & 3u);
                                    } else {
                                        for (uint32_t ds = 0u; ds < 8u; ++ds) {
                                            noc1_write_nb(c.dram_noc1, sbase + 262144u + ds * 32768u + sk_dst * 512u,
                                                          INK_LOCAL_OUT_ADDR + 0x10000u + ds * (ns_kv * 512u) + sk_src * 512u,
                                                          nsk_c * 512u, wr_kv, sub & 3u);
                                        }
                                    }
                                    r += cnt;
                                }
                            } else {
                                for (uint32_t r = 0u; r < M; ++r) {
                                    const uint32_t rp = (pos_first + r) & (INK_SWA_WINDOW - 1u);
                                    if (is_k) kv_write_k_tok_nb(c.dram_noc1, sbase, false, rp, INK_LOCAL_OUT_ADDR + r * 256u, wr_kv, sub & 3u);
                                    else kv_write_v_tok_nb(c.dram_noc1, sbase, false, rp, INK_LOCAL_OUT_ADDR + r * 256u, wr_kv, sub & 3u);
                                }
                            }
                        }
                        noc1_wait_writes(wr_kv);
                    }
                }
                sync_chip();
                cyc_attn += wall_clock() - t_a0;
            }
        }

        // ---- PASS A2: Batched rg=8 FPU-FA2 + SFPU Softmax/OAcc (M_fa <= 256 -> up to 54 Q heads/core!) ----
        {
            const uint32_t t_fa0 = wall_clock();
            auto read_ch_strips = [&](uint32_t base, uint32_t n_st, uint32_t row0, uint32_t n_rows, float *dst) {
                const uint32_t ch0 = row0 / M_ch, ch1 = (row0 + n_rows - 1u) / M_ch;
                uint32_t out_r = 0u;
                const uint32_t vc_fa = sub & 3u;
                for (uint32_t ch = ch0; ch <= ch1; ++ch) {
                    const uint32_t r_lo = (row0 > ch * M_ch) ? (row0 - ch * M_ch) : 0u;
                    const uint32_t r_hi = ((row0 + n_rows < (ch + 1u) * M_ch) ? (row0 + n_rows - ch * M_ch) : M_ch);
                    const uint32_t rc = r_hi - r_lo;
                    const uint32_t st_b = rc * 64u;
                    uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t s = 0u; s < n_st; ++s) {
                        while ((uint32_t)(rd_iss - PHYS_RD32(kNoc0RdResp)) >= 6u) {}
                        noc0_read_raw(c.dram_noc0, base + (ch * n_st + s) * out_st_b + r_lo * 64u,
                                      INK_KV_SCRATCH_ADDR + s * st_b, st_b, 8u, vc_fa);
                        ++rd_iss;
                    }
                    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
                    while (!noc_id_idle(kNoc0, 8u)) {}
                    FENCE();
                    volatile InkMailbox &m_cp = mb();
                    m_cp.vec_mode = INK_CPU_FA2_TRANSPOSE_CH;
                    m_cp.x_act_addr = INK_KV_SCRATCH_ADDR;
                    m_cp.out_base_l1 = (uint32_t)(dst + out_r * n_st * 16u);
                    m_cp.num_strips = n_st;
                    m_cp.num_sub = rc;
                    run_ink_cpu_par();
                    out_r += rc;
                }
            };
            // Hoist rel_proj (32 KiB) and page_table ONCE per layer (invariant across all query blocks w!)
            const uint32_t pos_base = pfd.pos0;
            const uint32_t pos_max_all = pos_base + N - 1u;
            const uint32_t rel_n_all = ((pos_max_all < INK_REL_EXTENT ? pos_max_all : (INK_REL_EXTENT - 1u)) + 2u) & ~1u;
            noc0_read_fast(c.dram_noc0, ld.rel_proj_dram, INK_AUX_L1_ADDR, rel_n_all * 32u);
            auto *pt_row = (uint16_t *)(INK_AUX_L1_ADDR + 38912u);
            if (is_full) {
                const uint32_t max_b = (pos_max_all / INK_KV_BLOCK_SIZE) + 1u;
                noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                               INK_AUX_L1_ADDR + 38912u, ((max_b * 2u) + 63u) & ~63u);
            }
            // Snake-paired 21-token query blocks across sub=0..14 -> ZERO causal triangle load imbalance!
            const uint32_t n_qblk = (N + 20u) / 21u;
            for (uint32_t w = 0u; w * bw < n_qblk; ++w) {
                const int32_t qb = (w & 1u)
                                       ? (int32_t(n_qblk) - int32_t((w + 1u) * bw) + int32_t(sub))
                                       : (int32_t(n_qblk) - 1 - int32_t(w * bw + sub));
                if (qb < 0 || uint32_t(qb) >= n_qblk) continue;
                const uint32_t row_start = uint32_t(qb) * 21u;
                const uint32_t r_cnt = (N - row_start < 21u) ? (N - row_start) : 21u;
                {
                    const uint32_t n_qh = r_cnt * 3u;
                    const uint32_t fa_rg = (n_qh <= 16u) ? 2u : ((n_qh <= 32u) ? 4u : 8u);
                    const uint32_t R_sc = fa_rg * 8u;
                    const uint32_t st_f32 = R_sc * 16u;
                    const uint32_t pos_last = pos_base + row_start + r_cnt - 1u;

                    constexpr uint32_t kQBf16X   = INK_KV_SCRATCH_ADDR + 0x8000u; // 16 KiB
                    constexpr uint32_t kPBf16X   = INK_KV_SCRATCH_ADDR + 0xC000u; //  8 KiB
                    constexpr uint32_t kFpuOut   = INK_LOCAL_OUT_ADDR  + 0x8000u; // 32 KiB
                    constexpr uint32_t kRelOut   = INK_LOCAL_OUT_ADDR  + 0x10000u;// 24 KiB
                    constexpr uint32_t kFa2Bcast = INK_LOCAL_OUT_ADDR  + 0x16000u;// 12 KiB
                    constexpr uint32_t kRBf16X   = INK_LOCAL_OUT_ADDR  + 0x19000u;//  2 KiB
                    auto *o_loc   = (float *)INK_LOCAL_OUT_ADDR;                  // 32 KiB (setup: qp here!)
                    auto *m_bcast = (float *)(kFa2Bcast + 0x0000u);
                    auto *l_bcast = (float *)(kFa2Bcast + 0x1000u);

                    // Stage Q, R, S for [row_start .. +r_cnt) from chunk-strip-major DRAM!
                    auto *qp = o_loc;
                    auto *rp = (float *)kFpuOut;
                    auto *sp = (float *)(kFpuOut + 4096u);
                    read_ch_strips(d_Q, 24u, row_start, r_cnt, qp);
                    read_ch_strips(d_R, 3u,  row_start, r_cnt, rp);
                    read_ch_strips(d_S, 2u,  row_start, r_cnt, sp);

                    for (uint32_t h = 0u; h < R_sc; ++h) {
                        const float mv = (h < n_qh) ? sp[(h / 3u) * 32u + bank * 3u + (h % 3u)] : 0.0f;
                        for (uint32_t d = 0u; d < 16u; ++d) {
                            m_bcast[h * 16u + d] = mv;
                            l_bcast[h * 16u + d] = 1.0f;
                        }
                    }

                    {
                        volatile InkMailbox &m_cp = mb();
                        m_cp.vec_mode = INK_CPU_FA2_PACK_QR;
                        m_cp.x_act_addr = (uint32_t)qp;
                        m_cp.w_base_l1 = (uint32_t)rp;
                        m_cp.out_base_l1 = kQBf16X;
                        m_cp.vec_out = kRBf16X;
                        m_cp.num_strips = r_cnt;
                        m_cp.num_sub = pos_base + row_start;
                        m_cp.k_tiles = R_sc;
                        m_cp.num_rows = is_full ? 1u : 0u;
                        run_ink_cpu_par();
                    }
                    for (uint32_t i = 0u; i < 8u * st_f32; ++i) o_loc[i] = 0.0f;

                    uint32_t r_pos[21], r_kv_start[21];
                    auto *r_pos_l1 = (uint32_t *)(INK_LOCAL_OUT_ADDR + 0x19800u);
                    auto *r_kv_l1  = (uint32_t *)(INK_LOCAL_OUT_ADDR + 0x19900u);
                    for (uint32_t ri = 0u; ri < r_cnt; ++ri) {
                        r_pos[ri] = pos_base + row_start + ri;
                        r_kv_start[ri] = (!is_full && r_pos[ri] >= INK_SWA_WINDOW) ? (r_pos[ri] - INK_SWA_WINDOW + 1u) : 0u;
                        r_pos_l1[ri] = r_pos[ri];
                        r_kv_l1[ri] = r_kv_start[ri];
                    }
                    const uint32_t slot_swa_base = c.swa_kv_base + slot * INK_SWA_KV_USER_BANK + swa_slot * INK_SWA_KV_SLOT_BYTES;
                    const uint32_t pk_stride = ns_ch * 4096u;
                    auto check_fast_kv = [&](uint32_t t_blk, uint32_t &cnt_o, uint32_t &ch_o, uint32_t &nsk_o) -> bool {
                        cnt_o = pos_last + 1u - t_blk;
                        if (cnt_o > M_ch) cnt_o = M_ch;
                        const bool can_f = (t_blk >= pfd.pos0) && (((t_blk - pfd.pos0) % M_ch) == 0u);
                        ch_o = can_f ? ((t_blk - pfd.pos0) / M_ch) : 0u;
                        const uint32_t ch_m = can_f ? ((N - ch_o * M_ch < M_ch) ? (N - ch_o * M_ch) : M_ch) : 0u;
                        nsk_o = (cnt_o + 15u) >> 4;
                        return can_f && (nsk_o == ((ch_m + 15u) >> 4));
                    };

                    // Double-buffered d_K_pack + d_V_pack (buf 0 at +0x0000, buf 1 at +0x8000): overlaps 100% of KV reads!
                    // Align t down to M_ch boundary when >= pfd.pos0, else 16-key tile boundary (direct tile-packed read!)
                    uint32_t t = (r_kv_start[0] >= pfd.pos0)
                                     ? (pfd.pos0 + ((r_kv_start[0] - pfd.pos0) / M_ch) * M_ch)
                                     : (r_kv_start[0] & ~15u);
                    uint32_t buf = 0u;
                    bool prefetched = false;
                    uint32_t rd_target = 0u;
                    {
                        uint32_t c0, ch0, nsk0;
                        if (t <= pos_last && check_fast_kv(t, c0, ch0, nsk0)) {
                            const uint32_t kb = INK_W_RING_ADDR + buf * 32768u;
                            rd_target = PHYS_RD32(kNoc0RdResp) + 2u;
                            noc0_read_raw(c.dram_noc0, d_K_pack + ch0 * pk_stride, kb, nsk0 * 4096u, 8u, sub & 3u);
                            noc0_read_raw(c.dram_noc0, d_V_pack + ch0 * pk_stride, kb + 16384u, 8u * nsk0 * 512u, 8u, sub & 3u);
                            prefetched = true;
                        }
                    }
                    while (t <= pos_last) {
                        uint32_t cnt, kv_ch, ns_k;
                        const bool use_packed_kv = check_fast_kv(t, cnt, kv_ch, ns_k);
                        const uint32_t kKBase = INK_W_RING_ADDR + buf * 32768u;
                        const uint32_t kVBase = kKBase + 16384u;
                        volatile InkMailbox &m_nc = mb();
                        uint32_t v_nc_seq = m_nc.nc_go;
                        if (prefetched) {
                            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_target) < 0) {}
                            while (!noc_id_idle(kNoc0, 8u)) {}
                            FENCE();
                        } else if (use_packed_kv) {
                            uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
                            noc0_read_raw(c.dram_noc0, d_K_pack + kv_ch * pk_stride, kKBase, ns_k * 4096u, 8u, sub & 3u);
                            noc0_read_raw(c.dram_noc0, d_V_pack + kv_ch * pk_stride, kVBase, 8u * ns_k * 512u, 8u, sub & 3u);
                            rd_iss += 2u;
                            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
                            while (!noc_id_idle(kNoc0, 8u)) {}
                            FENCE();
                        } else {
                            uint32_t sbase = 0u, idx_slot = 0u;
                            if (is_full) {
                                const uint32_t blk_idx = t / INK_KV_BLOCK_SIZE;
                                const uint32_t oib = t % INK_KV_BLOCK_SIZE;
                                if (cnt > INK_KV_BLOCK_SIZE - oib) cnt = INK_KV_BLOCK_SIZE - oib;
                                const uint32_t phys = pt_row[blk_idx];
                                sbase = c.full_kv_base + phys * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                                idx_slot = oib;
                            } else {
                                const uint32_t rp_idx = t & (INK_SWA_WINDOW - 1u);
                                if (cnt > INK_SWA_WINDOW - rp_idx) cnt = INK_SWA_WINDOW - rp_idx;
                                sbase = slot_swa_base;
                                idx_slot = rp_idx;
                            }
                            const uint32_t nsk_fb = (cnt + 15u) >> 4;
                            uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
                            kv_read_packed_nb(c.dram_noc0, sbase, is_full, idx_slot, nsk_fb, kKBase, kVBase, sub & 3u, rd_iss);
                            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
                            while (!noc_id_idle(kNoc0, 8u) || !noc_id_idle(kNoc0, 9u)) {}
                            if ((cnt & 15u) != 0u || (is_full && (nsk_fb & 3u) != 0u)) {
                                ink_zero_v_tail(kVBase | (is_full ? 1u : 0u), 0u, cnt, nsk_fb);
                            }
                            FENCE();
                        }

                        // Issue NEXT KV block prefetch into (buf ^ 1) BEFORE running FPU/SFPU on buf!
                        const uint32_t t_next = t + cnt;
                        bool next_prefetched = false;
                        uint32_t next_rd_target = 0u;
                        {
                            uint32_t cn, chn, nskn;
                            if (t_next <= pos_last && check_fast_kv(t_next, cn, chn, nskn)) {
                                const uint32_t nkb = INK_W_RING_ADDR + (buf ^ 1u) * 32768u;
                                next_rd_target = PHYS_RD32(kNoc0RdResp) + 2u;
                                noc0_read_raw(c.dram_noc0, d_K_pack + chn * pk_stride, nkb, nskn * 4096u, 8u, sub & 3u);
                                noc0_read_raw(c.dram_noc0, d_V_pack + chn * pk_stride, nkb + 16384u, 8u * nskn * 512u, 8u, sub & 3u);
                                next_prefetched = true;
                            }
                        }

                        const uint32_t ns_k_use = (cnt + 15u) >> 4;
                        const bool kv_is_bfp8 = (!use_packed_kv && is_full);
                        run_mvmul_mt_l1(ns_k_use, 8u, kv_is_bfp8 ? 2176u : 4096u, kv_is_bfp8 ? INK_WFMT_BFP8 : INK_WFMT_BF16_T, fa_rg, kQBf16X, kFpuOut, kKBase);

                        const uint32_t d_min = (r_pos[0] > t + cnt - 1u) ? (r_pos[0] - (t + cnt - 1u)) : 0u;
                        if (d_min < INK_REL_EXTENT) {
                            uint32_t d_max = pos_last - t;
                            if (d_max >= INK_REL_EXTENT) d_max = INK_REL_EXTENT - 1u;
                            const uint32_t n_rel_strips = ((d_max - d_min) + 16u) >> 4;
                            run_mvmul_mt_l1(n_rel_strips, 1u, 512u, INK_WFMT_BF16_T, fa_rg, kRBf16X, kRelOut,
                                            INK_AUX_L1_ADDR + d_min * 32u);
                        }

                        const bool all_valid = (t >= r_kv_start[r_cnt - 1u]) && (t + cnt - 1u <= r_pos[0]);
                        const bool all_rel = all_valid && (pos_last - t < INK_REL_EXTENT);
                        if (all_valid && d_min >= INK_REL_EXTENT && (cnt & 15u) == 0u) {
                            // All keys valid & beyond rel_extent=1024 -> ZERO mask, ZERO reladd!
                        } else if (all_rel && (cnt & 15u) == 0u) {
                            while (m_nc.nc_done != v_nc_seq) { FENCE(); }
                            m_nc.vec_mode = INK_CPU_FA2_RELADD;
                            m_nc.x_act_addr = kFpuOut;
                            m_nc.w_base_l1 = kRelOut;
                            m_nc.vec_src0 = (uint32_t)r_pos_l1;
                            m_nc.num_strips = r_cnt;
                            m_nc.num_sub = cnt;
                            m_nc.k_tiles = st_f32;
                            m_nc.num_rows = t + d_min;
                            run_ink_cpu_par();
                        } else {
                            while (m_nc.nc_done != v_nc_seq) { FENCE(); }
                            m_nc.vec_mode = INK_CPU_FA2_MASK_REL;
                            m_nc.x_act_addr = kFpuOut;
                            m_nc.w_base_l1 = kRelOut;
                            m_nc.vec_src0 = (uint32_t)r_pos_l1;
                            m_nc.vec_src1 = (uint32_t)r_kv_l1;
                            m_nc.num_strips = r_cnt;
                            m_nc.num_sub = cnt;
                            m_nc.out_base_l1 = ns_k_use * 16u;
                            m_nc.k_tiles = st_f32;
                            m_nc.vec_out = t;
                            m_nc.pack_l1_acc = d_min;
                            run_ink_cpu_par();
                        }
                        run_ink_sfpu(INK_SFPU_FA2_SOFTMAX, R_sc, ns_k_use, kFpuOut, kFa2Bcast, kPBf16X);
                        while (m_nc.nc_done != v_nc_seq) { FENCE(); }
                        FENCE();
                        const uint32_t v_nsk_use = kv_is_bfp8 ? ((ns_k_use + 3u) & ~3u) : ns_k_use;
                        if (kv_is_bfp8 && v_nsk_use > ns_k_use) {
                            auto *px32 = (volatile uint32_t *)(kPBf16X + ns_k_use * R_sc * 32u);
                            const uint32_t nw = (v_nsk_use - ns_k_use) * R_sc * 8u;
                            for (uint32_t i = 0u; i < nw; ++i) px32[i] = 0u;
                            FENCE();
                        }
                        run_mvmul_mt_l1(8u, v_nsk_use, v_nsk_use * (kv_is_bfp8 ? 272u : 512u), kv_is_bfp8 ? INK_WFMT_BFP8_NT : INK_WFMT_BF16_NT, fa_rg, kPBf16X, kFpuOut, kVBase);
                        run_ink_sfpu(INK_SFPU_FA2_OACC, R_sc >> 2, 8u, kFpuOut, kFa2Bcast + 0x2000u, (uint32_t)o_loc);
                        t = t_next;
                        buf ^= 1u;
                        prefetched = next_prefetched;
                        rd_target = next_rd_target;
                    }

                    // Load G for [row_start .. +r_cnt) from chunk-strip-major DRAM -> 32-wide SFPU sigmoid(G) -> 5-RISC o_bf16 pack!
                    auto *gp = (float *)kFpuOut; // <= 27 KiB
                    read_ch_strips(d_G, 24u, row_start, r_cnt, gp);
                    run_ink_sfpu(INK_SFPU_SIGMOID_INP, r_cnt * 6u, 1u, (uint32_t)gp, 0u, (uint32_t)gp);
                    {
                        volatile InkMailbox &m_cp = mb();
                        m_cp.vec_mode = INK_CPU_FA2_OPACK;
                        m_cp.x_act_addr = (uint32_t)o_loc;
                        m_cp.w_base_l1 = (uint32_t)gp;
                        m_cp.vec_src0 = (uint32_t)l_bcast;
                        m_cp.out_base_l1 = INK_KV_SCRATCH_ADDR;
                        m_cp.num_strips = r_cnt;
                        m_cp.k_tiles = st_f32;
                        run_ink_cpu_par();
                    }
                    noc1_write_sync(c.dram_noc1, d_O + row_start * 768u, INK_KV_SCRATCH_ADDR, r_cnt * 768u, sub & 3u);
                }
            }
            sync_chip();
            cyc_attn += wall_clock() - t_fa0;
        }

        // ---- PASS A3: 15x sub-Parallel Token-Sharded WO + Post-Attn ShortConv + MLP Prep + Router (ZERO Core-0 funnel!) ----
        {
            const uint32_t nb_bs_mlp = is_bnd ? (nb_bs_in + 1u) : nb_bs_in;
            constexpr uint32_t kSubHidHistRecv = INK_STATE_L1_ADDR + 4096u; // 3,456 B

            for (uint32_t w = 0u; w * bw < n_chunks; ++w) {
                const uint32_t nw = (n_chunks - w * bw < bw) ? (n_chunks - w * bw) : bw;
                const bool active = (sub < nw);
                const uint32_t ch = w * bw + sub;
                const uint32_t t0 = ch * M_ch;
                const uint32_t M = active ? ((N - t0 < M_ch) ? (N - t0) : M_ch) : M_ch;

                const uint32_t t_a3 = wall_clock();
                if (active) {
                    noc0_read_fast(c.dram_noc0, d_O + t0 * 768u, INK_LOCAL_OUT_ADDR, M * 768u);
                    const uint32_t wo_bank_b = 24u * (rg_ch * 256u); // 12, 24, 36, or 48 KiB contiguous!
                    const uint32_t my_wo_off = bank * wo_bank_b;
                    {
                        volatile InkMailbox &m_cp = mb();
                        m_cp.vec_mode = INK_CPU_WO_TRANSPOSE;
                        m_cp.x_act_addr = INK_LOCAL_OUT_ADDR;
                        m_cp.out_base_l1 = kSubX64L1 + my_wo_off;
                        m_cp.num_strips = M_ch;
                        m_cp.num_sub = M;
                        run_ink_cpu_par();
                    }
                    for (uint32_t step = 1u; step < 8u; ++step) {
                        const uint32_t db = (bank + step) & 7u;
                        const uint32_t dst_c = c.all_coords[sub * 8u + db];
                        for (uint32_t off = 0u; off < wo_bank_b; off += 16384u) {
                            const uint32_t len = (wo_bank_b - off < 16384u) ? (wo_bank_b - off) : 16384u;
                            noc0_write_nb(dst_c, kSubX64L1 + my_wo_off + off, kSubX64L1 + my_wo_off + off, len);
                        }
                    }
                    noc0_wait_writes();
                }
                sync_chip();

                if (active) {
                    run_mvmul_mt_range(c.dram_noc0, ld.wo_dram, 0u, INK_DIM_SPB, INK_Q_DIM / 16u, INK_Q_DIM * 17u,
                                       INK_WFMT_BFP8, rg_ch, kSubX64L1, kSubStA, 0u, 0u, nullptr,
                                       kSubRingWoL1, kSubRingWoCap);
                }
                cyc_attn += wall_clock() - t_a3;

                const uint32_t t_g1 = wall_clock();
                // 15x Parallel Causal Post-Attn ShortConv + Residual Add
                const uint32_t wo_st_f32 = M_ch * 16u;
                if (active) {
                    load_sub18(9u, ch, kSubStB); // block_res
                    if (sub + 1u < nw) {
                        const auto *wo_f = (const float *)kSubStA;
                        auto *send_h = (float *)INK_KV_SCRATCH_ADDR;
                        for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
                            copy_u32((uint32_t)(send_h + s * 48u +  0u), (uint32_t)(wo_f + s * wo_st_f32 + (M_ch - 1u) * 16u), 16u);
                            copy_u32((uint32_t)(send_h + s * 48u + 16u), (uint32_t)(wo_f + s * wo_st_f32 + (M_ch - 2u) * 16u), 16u);
                            copy_u32((uint32_t)(send_h + s * 48u + 32u), (uint32_t)(wo_f + s * wo_st_f32 + (M_ch - 3u) * 16u), 16u);
                        }
                        FENCE();
                        noc0_write_nb(c.all_coords[(sub + 1u) * 8u + bank], kSubHidHistRecv, INK_KV_SCRATCH_ADDR, 3456u);
                        noc0_wait_writes();
                    }
                }
                sync_chip();

                if (active) {
                    auto *hp = (float *)INK_STATE_L1_ADDR; // 3,456 B
                    noc0_read_fast(c.dram_noc0, ld.attn_sconv_dram, INK_KV_SCRATCH_ADDR, INK_DIM_SPB * 256u);
                    if (sub == 0u) {
                        if (w == 0u && pfd.pos0 == 0u) {
                            for (uint32_t i = 0u; i < INK_DIM_SPB * 48u; ++i) hp[i] = 0.0f;
                        } else {
                            for (uint32_t sb = 0u; sb < bw; ++sb) {
                                const uint32_t s_off = strip_range_start(INK_DIM_SPB, sb, bw);
                                const uint32_t s_cnt = strip_range_count(INK_DIM_SPB, sb, bw);
                                noc0_read_fast(c.dram_noc0, hid_conv_dram_addr(c, app * 2u, s_off, s_cnt, slot),
                                               (uint32_t)(hp + s_off * 48u), s_cnt * 192u);
                            }
                        }
                    } else {
                        copy_u32((uint32_t)hp, kSubHidHistRecv, INK_DIM_SPB * 48u);
                    }
                    // 5-RISC parallel SCONV4 prep -> 1 single 18-strip SCONV4 launch (replaces 9 launches!)
                    // taps_b (18 KiB): INK_KV_SCRATCH_ADDR + 8192u; x_ext (77 KiB): INK_LOCAL_OUT_ADDR!
                    {
                        volatile InkMailbox &m_cp = mb();
                        m_cp.vec_mode = INK_CPU_SCONV_PREP;
                        m_cp.x_act_addr = INK_KV_SCRATCH_ADDR;
                        m_cp.w_base_l1 = (uint32_t)hp;
                        m_cp.vec_src0 = kSubStA;
                        m_cp.out_base_l1 = INK_KV_SCRATCH_ADDR + 8192u;
                        m_cp.vec_out = INK_LOCAL_OUT_ADDR;
                        m_cp.num_strips = INK_DIM_SPB;
                        m_cp.num_sub = M;
                        m_cp.k_tiles = wo_st_f32;
                        run_ink_cpu_par();
                    }
                    run_ink_sfpu(INK_SFPU_SCONV4, INK_DIM_SPB, 1u, INK_LOCAL_OUT_ADDR,
                                 INK_KV_SCRATCH_ADDR + 8192u, kSubStC, is_bnd ? 0u : kSubStB);
                    if (sub + 1u == nw) {
                        FENCE();
                        uint32_t wr_h = PHYS_RD32(kNoc1WrAck);
                        for (uint32_t sb = 0u; sb < bw; ++sb) {
                            const uint32_t s_off = strip_range_start(INK_DIM_SPB, sb, bw);
                            const uint32_t s_cnt = strip_range_count(INK_DIM_SPB, sb, bw);
                            noc1_write_nb(c.dram_noc1, hid_conv_dram_addr(c, app * 2u, s_off, s_cnt, slot),
                                          (uint32_t)(hp + s_off * 48u), s_cnt * 192u, wr_h, sub & 3u);
                        }
                        noc1_wait_writes(wr_h);
                    }
                    save_sub18(9u, ch, kSubStC); // resid
                }
                if (is_bnd) {
                    sub_unorm(kSubStB, kSubStA, M, active);
                    if (active) save_sub18(nb_bs_in, ch, kSubStA);
                }

                // MLP BlockRes + optional MessageGate + MLP Norm
                sub_block_res(ld.mlp_res_q_dram, 1u, nb_bs_mlp, d_core_sub, n_chunks, ch, kSubStC, kSubStA, 0u, 0u, M, active);
                if (has_msg) {
                    if (active) {
                        load_sub18(6u, ch, kSubStB);
                        load_sub18(7u, ch, kSubStC);
                        auto *mw3 = (float *)(INK_KV_SCRATCH_ADDR + 55296u);
                        noc0_read_fast(c.dram_noc0, d_DV + 4096u + t0 * 4u, (uint32_t)mw3, M_ch * 4u);
                        auto *mw_bcast = (float *)(INK_LOCAL_OUT_ADDR + 32768u);
                        pf_fill_mw_bcast(mw3, mw_bcast, M);
                        FENCE();
                        mb().x_pass_addrs[0] = kSubStB;
                        run_ink_sfpu(INK_SFPU_BRES_MIX, INK_DIM_SPB, 2u, kSubStC,
                                     (uint32_t)mw_bcast, kSubStD);
                    }
                    sub_message_gate(kSubStA, kSubStD, ld.ctrl_down_dram[3], ld.ctrl_forget_dram[3],
                                     ld.ctrl_gain_dram[3], M, active);
                }
                sub_rmsnorm_and_exchange_x(kSubStA, ld.mlp_norm_dram, M, rg_ch, active, kSubX64L1);

                // Save bank's 18 strips of x_mlp_norm -> d_x_mlp (576 B/row, 5-RISC pack + 1 write!)
                if (active) {
                    volatile InkMailbox &m_cp = mb();
                    m_cp.vec_mode = INK_CPU_PACK_X_MLP;
                    m_cp.x_act_addr = kSubX64L1;
                    m_cp.out_base_l1 = INK_KV_SCRATCH_ADDR;
                    m_cp.num_strips = bank;
                    m_cp.num_sub = M;
                    m_cp.k_tiles = M_ch;
                    run_ink_cpu_par();
                    noc1_write_sync(c.dram_noc1, d_x_mlp + t0 * 576u, INK_KV_SCRATCH_ADDR, M * 576u, sub & 3u);
                }
                cyc_glue += wall_clock() - t_g1;

                if (active) {
                    run_mvmul_mt_range(c.dram_noc0, ld.router_dram, 0u, 1u, INK_DIM / 16u, INK_DIM * 32u,
                                       INK_WFMT_BF16_T, rg_ch, kSubX64L1, INK_LOCAL_OUT_ADDR, 0u, 0u, nullptr,
                                       kSubRingL1, kSubRingCap);
                    copy_u32(INK_LOCAL_OUT_ADDR + 0x10000u + bank * out_st_b, INK_LOCAL_OUT_ADDR, out_st_b >> 2);
                    FENCE();
                    for (uint32_t step = 1u; step < 8u; ++step) {
                        const uint32_t db = (bank + step) & 7u;
                        noc0_write_nb(c.all_coords[sub * 8u + db], INK_LOCAL_OUT_ADDR + 0x10000u + bank * out_st_b,
                                      INK_LOCAL_OUT_ADDR, out_st_b);
                    }
                    noc0_read_fast(c.dram_ch_noc0[0], ld.router_bias_dram, INK_LOCAL_OUT_ADDR + 0x0F000u, 512u);
                    noc0_read_fast(c.dram_ch_noc0[0], ld.moe_f2_dram, INK_LOCAL_OUT_ADDR + 0x0F200u, 512u);
                    noc0_wait_writes();
                }
                sync_chip();
                if (active) {
                    const uint32_t r0 = bank * rg_ch;
                    if (r0 < M) {
                        const uint32_t rc = (M - r0 < rg_ch) ? (M - r0) : rg_ch;
                        volatile InkMailbox &m_cp = mb();
                        m_cp.vec_mode = INK_CPU_ROUTER_TOP8;
                        m_cp.x_act_addr = INK_LOCAL_OUT_ADDR + 0x10000u;
                        m_cp.w_base_l1 = INK_LOCAL_OUT_ADDR + 0x0F000u;
                        m_cp.vec_src0 = INK_LOCAL_OUT_ADDR + 0x0F200u;
                        m_cp.out_base_l1 = INK_KV_SCRATCH_ADDR;
                        m_cp.num_strips = r0;
                        m_cp.num_sub = rc;
                        m_cp.k_tiles = M_ch * 16u;
                        m_cp.vec_src1 = gl_rv::f32_bits(kRouteScale);
                        run_ink_cpu_par();
                        noc1_write_sync(c.dram_ch_noc1[0],
                                        c.scratch_dram_addr + INK_DSCR_PF_ROUTE + (t0 + r0) * sizeof(InkPfRoute),
                                        INK_KV_SCRATCH_ADDR, rc * sizeof(InkPfRoute), sub & 3u);
                    }
                }
            }
        }
        nb_bs = is_bnd ? (nb_bs_in + 1u) : nb_bs_in;

        // ---- PHASE B: Expert-Batched Routed MoE (m <= 128, 1x weight read!) ONCE across ALL N tokens! ----
        pf_run_moe_phase_b(ld, N, d_x_mlp, d_moe_acc_s1, ds0, dsn, cyc_gu, cyc_dn);

        // ---- PHASE C: 32-wide SFPU Post-MLP ShortConv + Fused Residual Add across ALL N tokens! ----
        const uint32_t t_g2 = wall_clock();
        {
            auto *tp = (float *)INK_KV_SCRATCH_ADDR;
            auto *hp = (float *)(INK_KV_SCRATCH_ADDR + 1024u);
            auto *taps_b = (float *)(INK_KV_SCRATCH_ADDR + 2048u);
            auto *x_ext = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
            noc0_read_fast(c.dram_noc0, ld.mlp_sconv_dram + ds0 * 256u, INK_KV_SCRATCH_ADDR, dsn * 256u);
            const uint32_t hist_dram = hid_conv_dram_addr(c, app * 2u + 1u, ds0, dsn, slot);
            if (pfd.pos0 == 0u) {
                for (uint32_t i = 0u; i < dsn * 48u; ++i) hp[i] = 0.0f;
            } else {
                noc0_read_fast(c.dram_noc0, hist_dram, INK_KV_SCRATCH_ADDR + 1024u, dsn * 192u);
            }
            for (uint32_t s = 0u; s < dsn; ++s) {
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const float *ts = tp + s * 64u + t * 16u;
                    float *td = taps_b + s * 256u + t * 64u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float v = ts[k];
                        td[0u + k] = v; td[16u + k] = v; td[32u + k] = v; td[48u + k] = v;
                    }
                }
            }
            const auto *moe_acc0 = (const float *)kPfMoeAcc0L1;
            const auto *moe_acc1 = (const float *)((N > 1280u) ? kPfMoeAcc1SpillL1 : kPfMoeAcc1ResL1);
            // Double-buffered Phase C: overlap resid DRAM reads & h DRAM writes with SCONV4!
            uint32_t wr_c = PHYS_RD32(kNoc1WrAck);
            const uint32_t dsn_b = dsn * 4096u;
            uint32_t rd_c = PHYS_RD32(kNoc0RdResp) + 1u;
            noc0_read_raw(c.dram_noc0, d_core_sub + (9u * n_chunks + 0u) * kSubStBytes + ds0 * 4096u,
                          (uint32_t)st.resid, dsn_b, 8u, sub & 3u);
            for (uint32_t ch_c = 0u; ch_c < n_chunks; ++ch_c) {
                const uint32_t t0 = ch_c * M_ch;
                const uint32_t M = (N - t0 < M_ch) ? (N - t0) : M_ch;
                const uint32_t cur_res = (ch_c & 1u) ? (uint32_t)st.tmp0 : (uint32_t)st.resid;
                const uint32_t cur_h   = (ch_c & 1u) ? (uint32_t)st.tmp1 : (uint32_t)st.h;
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_c) < 0) {}
                while (!noc_id_idle(kNoc0, 8u)) {}
                FENCE();
                if (ch_c + 1u < n_chunks) {
                    const uint32_t nxt_res = ((ch_c + 1u) & 1u) ? (uint32_t)st.tmp0 : (uint32_t)st.resid;
                    rd_c = PHYS_RD32(kNoc0RdResp) + 1u;
                    noc0_read_raw(c.dram_noc0, d_core_sub + (9u * n_chunks + ch_c + 1u) * kSubStBytes + ds0 * 4096u,
                                  nxt_res, dsn_b, 8u, sub & 3u);
                }
                for (uint32_t s = 0u; s < dsn; ++s) {
                    const float *ma_s = (s == 0u) ? moe_acc0 : moe_acc1;
                    float *xe = x_ext + s * (67u * 16u);
                    const float *h0 = hp + s * 48u, *h1 = h0 + 16u, *h2 = h0 + 32u;
                    copy_u32((uint32_t)(xe + 0u * 16u), (uint32_t)h2, 16u);
                    copy_u32((uint32_t)(xe + 1u * 16u), (uint32_t)h1, 16u);
                    copy_u32((uint32_t)(xe + 2u * 16u), (uint32_t)h0, 16u);
                    copy_u32((uint32_t)(xe + 3u * 16u), (uint32_t)(ma_s + t0 * 16u), M * 16u);
                    copy_u32((uint32_t)(hp + s * 48u + 0u),  (uint32_t)(xe + (M + 2u) * 16u), 16u);
                    copy_u32((uint32_t)(hp + s * 48u + 16u), (uint32_t)(xe + (M + 1u) * 16u), 16u);
                    copy_u32((uint32_t)(hp + s * 48u + 32u), (uint32_t)(xe + (M + 0u) * 16u), 16u);
                }
                FENCE();
                run_ink_sfpu(INK_SFPU_SCONV4, dsn, 1u, (uint32_t)x_ext, (uint32_t)taps_b, cur_h, cur_res);
                FENCE();
                noc1_write_nb(c.dram_noc1, d_core_sub + (8u * n_chunks + ch_c) * kSubStBytes + ds0 * 4096u,
                              cur_h, dsn_b, wr_c, sub & 3u);
            }
            noc1_write_nb(c.dram_noc1, hist_dram, INK_KV_SCRATCH_ADDR + 1024u, dsn * 192u, wr_c, sub & 3u);
            noc1_wait_writes(wr_c);
        }
        sync_chip();
        if (is_full) ++full_slot; else ++swa_slot;
        cyc_glue += wall_clock() - t_g2;
    }

    // ---- Final BlockAttentionResidual + Optional Tap 3 + Single-Row LM Head (last token N-1!) ----
    const uint32_t t_l0 = wall_clock();
    const uint32_t ch_last = (N - 1u) / M_ch;
    const uint32_t last_r = (N - 1u) - ch_last * M_ch;
    if (capture_taps) {
        for (uint32_t w = 0u; w * bw < n_chunks; ++w) {
            const uint32_t nw = (n_chunks - w * bw < bw) ? (n_chunks - w * bw) : bw;
            const bool active = (sub < nw);
            const uint32_t ch = w * bw + sub;
            const uint32_t t0 = ch * M_ch;
            const uint32_t M = active ? ((N - t0 < M_ch) ? (N - t0) : M_ch) : M_ch;
            if (active) load_sub18(8u, ch, kSubStA);
            sub_block_res(c.output_res_q_dram, 1u, nb_bs, d_core_sub, n_chunks, ch, kSubStA, kSubStB, 0u, 0u, M, active);
            auto *ssq_out = (float *)(INK_KV_SCRATCH_ADDR + 45056u);
            auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 49152u);
            auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 49408u);
            auto *nw_bcast = (float *)(INK_AUX_L1_ADDR + 37888u);
            if (active) {
                run_ink_sfpu(INK_SFPU_SUMSQ, INK_DIM_SPB, 1u, kSubStB, 0u, (uint32_t)ssq_out);
                for (uint32_t r = 0u; r < M; ++r) lssq[r] = ssq_out[r * 16u];
                noc0_read_fast(c.dram_noc0, c.final_norm_dram, INK_AUX_L1_ADDR + 36864u, INK_DIM_SPB * 32u);
                pf_bcast_bf16_strip4((const uint16_t *)(INK_AUX_L1_ADDR + 36864u), nw_bcast, INK_DIM_SPB);
            }
            sub_allreduce_sum_f32(lssq, gssq, M, active);
            if (active) {
                auto *inv_b = (float *)(INK_KV_SCRATCH_ADDR + 45056u);
                pf_fill_inv_bcast(gssq, inv_b, M);
                FENCE();
                run_ink_sfpu(INK_SFPU_SCALE_OUT, INK_DIM_SPB, 1u, kSubStB, (uint32_t)inv_b,
                             kSubStC, (uint32_t)nw_bcast, 0u);
                save_mtp_tap_sub18(3u, t0, M, kSubStC);
            }
            sync_chip();
            if (active && ch == ch_last) {
                const auto *src_b = (const float *)kSubStB;
                auto *send_f = (float *)INK_KV_SCRATCH_ADDR;
                for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
                    copy_u32((uint32_t)(send_f + s * 16u), (uint32_t)(src_b + s * 1024u + last_r * 16u), 16u);
                }
                FENCE();
                for (uint32_t dst_sub = 0u; dst_sub < bw; ++dst_sub) {
                    const uint32_t d_s0 = strip_range_start(INK_DIM_SPB, dst_sub, bw);
                    const uint32_t d_sn = strip_range_count(INK_DIM_SPB, dst_sub, bw);
                    noc0_write_nb(c.all_coords[dst_sub * 8u + bank], INK_KV_SCRATCH_ADDR + 4096u,
                                  (uint32_t)(send_f + d_s0 * 16u), d_sn * 64u);
                }
                noc0_wait_writes();
            }
            sync_chip();
        }
    } else if ((flags & 2u) == 0u) {
        const uint32_t M_last = N - ch_last * M_ch;
        const bool active = (sub == 0u);
        if (active) load_sub18(8u, ch_last, kSubStA);
        sub_block_res(c.output_res_q_dram, 1u, nb_bs, d_core_sub, n_chunks, ch_last, kSubStA, kSubStB, 0u, 0u, M_last, active);
        if (active) {
            const auto *src_b = (const float *)kSubStB;
            auto *send_f = (float *)INK_KV_SCRATCH_ADDR;
            for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
                copy_u32((uint32_t)(send_f + s * 16u), (uint32_t)(src_b + s * 1024u + last_r * 16u), 16u);
            }
            FENCE();
            for (uint32_t dst_sub = 0u; dst_sub < bw; ++dst_sub) {
                const uint32_t d_s0 = strip_range_start(INK_DIM_SPB, dst_sub, bw);
                const uint32_t d_sn = strip_range_count(INK_DIM_SPB, dst_sub, bw);
                noc0_write_nb(c.all_coords[dst_sub * 8u + bank], INK_KV_SCRATCH_ADDR + 4096u,
                              (uint32_t)(send_f + d_s0 * 16u), d_sn * 64u);
            }
            noc0_wait_writes();
        }
        sync_chip();
    }
    if ((flags & 2u) == 0u) {
        sharded_rmsnorm_and_mcast_x((const float *)(INK_KV_SCRATCH_ADDR + 4096u), c.final_norm_dram, ds0, dsn);
        const uint32_t ls0 = strip_range_start(INK_VOCAB_SPB, sub, bw);
        const uint32_t lsn = strip_range_count(INK_VOCAB_SPB, sub, bw);
        float best_val = -1e30f;
        uint32_t best_id = 0u;
        for (uint32_t off = 0u; off < lsn; off += 64u) {
            const uint32_t cnt = (lsn - off < 64u) ? (lsn - off) : 64u;
            run_mvmul_range(c.dram_noc0, c.lmhead_dram, ls0 + off, ls0 + off + cnt,
                            INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, 1u);
            const auto *lo = (const float *)INK_LOCAL_OUT_ADDR;
            auto *sc_out = (float *)(INK_LOCAL_OUT_ADDR + 0x10000u);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t g_strip = (ls0 + off + i) * 8u + bank;
                const uint32_t tok_base = g_strip * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    const uint32_t tid = tok_base + d;
                    float v = -1e30f;
                    if (tid < INK_VOCAB_UNPADDED) {
                        v = 30.0f * fast_tanhf(lo[i * 16u + d] * (1.0f / 30.0f));
                        if (v > best_val) { best_val = v; best_id = tid; }
                    }
                    if (flags & 1u) sc_out[d] = v;
                }
                if (flags & 1u) {
                    FENCE();
                    noc1_write_sync(c.dram_ch_noc1[0], c.scratch_dram_addr + INK_DSCR_LOGITS + g_strip * 64u,
                                    INK_LOCAL_OUT_ADDR + 0x10000u, 64u, sub & 3u);
                }
            }
        }
        auto *pair = (uint32_t *)(INK_REDUCE_BUF_ADDR + 1024u);
        pair[0] = best_id; pair[1] = gl_rv::f32_bits(best_val); pair[2] = 0u; pair[3] = 0u;
        FENCE();
        if (sub > 0u) {
            noc0_write_nb(c.all_coords[bank], INK_REDUCE_BUF_ADDR + sub * 16u, INK_REDUCE_BUF_ADDR + 1024u, 16u);
            noc0_wait_writes();
        } else {
            auto *dst = (uint32_t *)INK_REDUCE_BUF_ADDR;
            dst[0] = best_id; dst[1] = gl_rv::f32_bits(best_val);
        }
        sync_chip_bank_reduce(
            [&]() {
                auto *rb = (uint32_t *)INK_REDUCE_BUF_ADDR;
                uint32_t bid = rb[0]; float bv = gl_rv::bits_f32(rb[1]);
                for (uint32_t s = 1u; s < bw; ++s) {
                    const uint32_t sid = rb[s * 4u]; const float sv = gl_rv::bits_f32(rb[s * 4u + 1u]);
                    if (sv > bv) { bv = sv; bid = sid; }
                }
                rb[0] = bid; rb[1] = gl_rv::f32_bits(bv);
                if (c.core_rank > 0u) {
                    FENCE();
                    noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + 512u + bank * 16u, INK_REDUCE_BUF_ADDR, 16u);
                    noc0_wait_writes();
                } else { rb[128u] = bid; rb[129u] = gl_rv::f32_bits(bv); }
            },
            [&]() {
                const auto *rb = (const uint32_t *)(INK_REDUCE_BUF_ADDR + 512u);
                uint32_t bid = rb[0]; float bv = gl_rv::bits_f32(rb[1]);
                for (uint32_t b = 1u; b < 8u; ++b) {
                    const uint32_t sid = rb[b * 4u]; const float sv = gl_rv::bits_f32(rb[b * 4u + 1u]);
                    if (sv > bv) { bv = sv; bid = sid; }
                }
                pfd.argmax_id = bid;
                pfd.argmax_val = bv;
            });
    }
    cyc_lmh += wall_clock() - t_l0;

    if (c.core_rank == 0u) {
        memcpy((void *)INK_KV_SCRATCH_ADDR, &pfd, sizeof(InkPfDesc));
        FENCE();
        noc1_write_sync(c.dram_ch_noc1[0], c.scratch_dram_addr + INK_DSCR_PF_DESC,
                        INK_KV_SCRATCH_ADDR, sizeof(InkPfDesc), 0u);
        cmd.cycles_total = wall_clock() - cyc_start;
        cmd.cycles_attn = cyc_attn;
        cmd.cycles_moe_gu = cyc_gu;
        cmd.cycles_moe_dn = cyc_dn;
        cmd.cycles_glue = cyc_glue;
        cmd.cycles_lmh = cyc_lmh;
        cmd.status = 0u;
    }
}

} // namespace
