// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 5-RISC Bare-Metal 3-Layer MTP Block-8 Speculative Drafter (DSpark "rnn_hidden" Markov Head)
// Included by brisc_ink_dec.cpp. Supports:
//   - INK_CMD_COMMIT_CONV : Parallel 15-core conv_snap -> conv_state + last_feat commit for U=1..8 users
//   - INK_CMD_MTP_CTX     : Batched context K/V write for N<=32 committed rows (layers 0..2)
//   - INK_CMD_MTP_DRAFT   : Shared 3-layer Block-8 + K<=7 Markov RNN + Fold Argmax for U=1..4 concurrent users!
#pragma once

namespace {

static inline const volatile InkMtpCfg &mtp_cfg_ro() {
    return *(const volatile InkMtpCfg *)INK_MTP_CFG_ADDR;
}

// Precomputed inv_freq[64] = 1.0 / (1e6 ** (2*d / 128)) for neox RoPE (theta = 1e6, head_dim = 128)
static constexpr float kMtpRopeInvFreq[64] = {
    1.00000000e+00f, 8.05842188e-01f, 6.49381632e-01f, 5.23299115e-01f,
    4.21696503e-01f, 3.39820833e-01f, 2.73841963e-01f, 2.20673407e-01f,
    1.77827941e-01f, 1.43301257e-01f, 1.15478198e-01f, 9.30572041e-02f,
    7.49894209e-02f, 6.04296390e-02f, 4.86967525e-02f, 3.92418976e-02f,
    3.16227766e-02f, 2.54829675e-02f, 2.05352503e-02f, 1.65481710e-02f,
    1.33352143e-02f, 1.07460783e-02f, 8.65964323e-03f, 6.97830585e-03f,
    5.62341325e-03f, 4.53158364e-03f, 3.65174127e-03f, 2.94272718e-03f,
    2.37137371e-03f, 1.91095297e-03f, 1.53992653e-03f, 1.24093776e-03f,
    1.00000000e-03f, 8.05842188e-04f, 6.49381632e-04f, 5.23299115e-04f,
    4.21696503e-04f, 3.39820833e-04f, 2.73841963e-04f, 2.20673407e-04f,
    1.77827941e-04f, 1.43301257e-04f, 1.15478198e-04f, 9.30572041e-05f,
    7.49894209e-05f, 6.04296390e-05f, 4.86967525e-05f, 3.92418976e-05f,
    3.16227766e-05f, 2.54829675e-05f, 2.05352503e-05f, 1.65481710e-05f,
    1.33352143e-05f, 1.07460783e-05f, 8.65964323e-06f, 6.97830585e-06f,
    5.62341325e-06f, 4.53158364e-06f, 3.65174127e-06f, 2.94272718e-06f,
    2.37137371e-06f, 1.91095297e-06f, 1.53992653e-06f, 1.24093776e-06f,
};

// Fast sin/cos with ZERO fdiv/fsqrt/fcvt.w.s.rtz (Cody-Waite quadrant reduction + degree-7/6 Taylor, < 1e-6 err)
static inline void fast_sincosf(float x, float &s_out, float &c_out) {
    constexpr float kTwoOverPi = 0.636619772367581343f;
    constexpr float kPiOver2Hi = 1.570796370506286621f;
    constexpr float kPiOver2Lo = -4.37113900018624283e-8f;
    constexpr float kMagic = 12582912.0f; // 3 * 2^22

    const float z = x * kTwoOverPi;
    const float qf = (z + kMagic) - kMagic;
    const int32_t q = int32_t(gl_rv::f32_bits(z + kMagic)) - 0x4B400000;
    const float r = (x - qf * kPiOver2Hi) - qf * kPiOver2Lo;
    const float r2 = r * r;
    const float sp = r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333310f - r2 * 0.0001984090f)));
    const float cp = 1.0f + r2 * (-0.5f + r2 * (0.041666664f - r2 * 0.0013888397f));
    const uint32_t quad = uint32_t(q) & 3u;
    if (quad == 0u) { s_out = sp; c_out = cp; }
    else if (quad == 1u) { s_out = cp; c_out = -sp; }
    else if (quad == 2u) { s_out = -sp; c_out = -cp; }
    else { s_out = -cp; c_out = sp; }
}

// Per-head RMSNorm (weight[128] FP32) + neox RoPE in-place on h[128] FP32
static inline void mtp_head_norm_rope(float *h, const float *nw, uint32_t pos) {
    float ssq = 0.0f;
    for (uint32_t d = 0u; d < 128u; ++d) ssq += h[d] * h[d];
    const float inv = gl_rv::fast_rsqrt(ssq * kInv128 + kRmsEps);
    const float fpos = float(pos);
    for (uint32_t d = 0u; d < 64u; ++d) {
        const float x1 = bf16_to_f32(fast_f32_to_bf16(h[d] * inv * nw[d]));
        const float x2 = bf16_to_f32(fast_f32_to_bf16(h[64u + d] * inv * nw[64u + d]));
        float sn, cs;
        fast_sincosf(fpos * kMtpRopeInvFreq[d], sn, cs);
        h[d] = x1 * cs - x2 * sn;
        h[64u + d] = x2 * cs + x1 * sn;
    }
}

// ---- INK_CMD_COMMIT_CONV: Commit conv_snap[src_row[u]] -> conv_state[slot_id[u]] & last_feat[slot_id[u]] ----
[[gnu::optimize("Os")]] static void cmd_commit_conv() {
    const volatile InkDecCfg &c = cfg_ro();
    volatile InkDecCmd &cmd = cmd_rw();
    const uint32_t cyc0 = wall_clock();

    InkMtpDesc desc;
    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_MTP_DESC,
                   INK_KV_SCRATCH_ADDR, sizeof(InkMtpDesc));
    memcpy(&desc, (const void *)INK_KV_SCRATCH_ADDR, sizeof(InkMtpDesc));

    const uint32_t U = desc.count;
    const uint32_t sub = c.bank_sub;
    const uint32_t bw = c.bank_workers;
    const uint32_t ds0 = strip_range_start(INK_DIM_SPB, sub, bw);
    const uint32_t dsn = strip_range_count(INK_DIM_SPB, sub, bw);

    // 1. Parallel 15-core/bank commit of KV conv (48 * 3072 B) + transposed hidden conv (96 * dsn * 192 B) per user!
    constexpr uint32_t kKvTot = INK_NUM_APPS * INK_KV_CONV_APP_BANK; // 147,456 B = 9 * 16 KiB
    constexpr uint32_t kKvChunks = (kKvTot + 16383u) / 16384u;
    const uint32_t c0 = strip_range_start(kKvChunks, sub, bw);
    const uint32_t cn = strip_range_count(kKvChunks, sub, bw);
    for (uint32_t u = 0u; u < U; ++u) {
        const uint32_t slot = desc.slot_id[u];
        const uint32_t srow = desc.src_row[u];
        if ((desc.flags & 1u) == 0u) {
            const uint32_t kv_src = kv_snap_dram_addr(c, srow, 0u);
            const uint32_t kv_dst = kv_conv_dram_addr(c, slot, 0u);
            for (uint32_t ci = 0u; ci < cn; ++ci) {
                const uint32_t off = (c0 + ci) * 16384u;
                const uint32_t len = (kKvTot - off < 16384u) ? (kKvTot - off) : 16384u;
                noc0_read_fast(c.dram_noc0, kv_src + off, INK_KV_SCRATCH_ADDR, len);
                noc1_write_sync(c.dram_noc1, kv_dst + off, INK_KV_SCRATCH_ADDR, len, sub & 3u);
            }
            // Each core copies its own (ds0, dsn) hidden conv slice across all 96 (app, which) in parallel!
            const uint32_t hb = dsn * 192u;
            uint32_t wr = PHYS_RD32(kNoc1WrAck);
            for (uint32_t app2 = 0u; app2 < INK_NUM_APPS * 2u; ++app2) {
                const uint32_t l1_sl = INK_KV_SCRATCH_ADDR + (app2 & 7u) * 384u;
                noc0_read_fast(c.dram_noc0, hid_snap_dram_addr(c, app2, ds0, dsn, srow), l1_sl, hb);
                noc1_write_nb(c.dram_noc1, hid_conv_dram_addr(c, app2, ds0, dsn, slot), l1_sl, hb, wr, sub & 3u);
            }
            noc1_wait_writes(wr);
        }
        // 2. Save last committed token's 4 taps from MTP_TAPS[t][s][srow] -> MTP_LAST_F[slot][t][s] (64B-aligned!)
        //    Layout of MTP_LAST_F: [32 slots][4 taps][18 strips][64 B] (only first 32 B = 16 BF16 used)
        for (uint32_t t = 0u; t < 4u; ++t) {
            for (uint32_t s = 0u; s < dsn; ++s) {
                const uint32_t g_s = ds0 + s;
                const uint32_t tap_addr = c.scratch_dram_addr + INK_DSCR_MTP_TAPS +
                                          t * (INK_DIM_SPB * INK_MTP_TAP_STRIP_B) + g_s * INK_MTP_TAP_STRIP_B + (srow & ~1u) * 32u;
                noc0_read_fast(c.dram_noc0, tap_addr, INK_KV_SCRATCH_ADDR, 64u);
                const uint32_t off16 = (srow & 1u) * 32u;
                if (off16 > 0u) copy_u32(INK_KV_SCRATCH_ADDR, INK_KV_SCRATCH_ADDR + off16, 8u);
                FENCE();
                const uint32_t dst_f = c.scratch_dram_addr + INK_DSCR_MTP_LAST_F +
                                       (slot * 4u + t) * (INK_DIM_SPB * 64u) + g_s * 64u;
                noc1_write_sync(c.dram_noc1, dst_f, INK_KV_SCRATCH_ADDR, 64u, sub & 3u);
            }
        }
    }
    sync_chip();
    if (c.core_rank == 0u) {
        cmd.cycles_total = wall_clock() - cyc0;
        cmd.status = 0u;
    }
}

// ---- INK_CMD_MTP_CTX: Compute & write MTP context K/V for N <= 32 committed rows from MTP_TAPS ----
[[gnu::optimize("Os")]] static void cmd_mtp_ctx() {
    const volatile InkDecCfg &c = cfg_ro();
    const volatile InkMtpCfg &mc = mtp_cfg_ro();
    volatile InkDecCmd &cmd = cmd_rw();
    MtStateL1 &st = mt_st();
    const uint32_t cyc0 = wall_clock();

    InkMtpDesc desc;
    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_MTP_DESC,
                   INK_KV_SCRATCH_ADDR, sizeof(InkMtpDesc));
    memcpy(&desc, (const void *)INK_KV_SCRATCH_ADDR, sizeof(InkMtpDesc));

    const uint32_t N = desc.count;
    if (N == 0u || !mc.has_mtp) {
        if (c.core_rank == 0u) { cmd.cycles_total = wall_clock() - cyc0; cmd.status = 0u; }
        return;
    }
    const uint32_t rg = (N + 7u) >> 3;
    const uint32_t R = rg * 8u;
    const uint32_t sub = c.bank_sub;
    const uint32_t bw = c.bank_workers;
    const uint32_t ds0 = strip_range_start(INK_DIM_SPB, sub, bw);
    const uint32_t dsn = strip_range_count(INK_DIM_SPB, sub, bw);
    const uint32_t n_el = dsn * 16u;
    const uint32_t strip_f32 = R * 16u;

    // Load fuse_alpha[4][4] FP32 from ch 0
    float alpha[4][4];
    noc0_read_fast(c.dram_ch_noc0[0], mc.fuse_alpha_dram, INK_KV_SCRATCH_ADDR, 64u);
    memcpy(alpha, (const void *)INK_KV_SCRATCH_ADDR, 64u);

    // Load the 4 target taps for rows desc.src_row[0..N-1] into kMtColdL1 (32 KiB)!
    auto *bs_s = (float (*)[64][32])kMtColdL1;
    uint32_t sr_min = desc.src_row[0], sr_max = desc.src_row[0];
    for (uint32_t r = 1u; r < N; ++r) {
        if (desc.src_row[r] < sr_min) sr_min = desc.src_row[r];
        if (desc.src_row[r] > sr_max) sr_max = desc.src_row[r];
    }
    const uint32_t sr_base = sr_min & ~1u; // 64B-aligned (2 rows = 64 B)
    const uint32_t sr_bytes = (((sr_max - sr_base + 1u) * 32u) + 63u) & ~63u;
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t tap_base = c.scratch_dram_addr + INK_DSCR_MTP_TAPS + t * (INK_DIM_SPB * INK_MTP_TAP_STRIP_B);
        for (uint32_t s = 0u; s < dsn; ++s) {
            noc0_read_fast(c.dram_noc0, tap_base + (ds0 + s) * INK_MTP_TAP_STRIP_B + sr_base * 32u,
                           INK_KV_SCRATCH_ADDR, sr_bytes);
            const auto *tp = (const uint16_t *)INK_KV_SCRATCH_ADDR;
            for (uint32_t r = 0u; r < N; ++r) {
                const uint32_t sr = desc.src_row[r] - sr_base;
                for (uint32_t k = 0u; k < 16u; ++k) bs_s[t][r][s * 16u + k] = bf16_to_f32(tp[sr * 16u + k]);
            }
        }
    }

    const uint32_t mt_work = c.scratch_dram_addr + INK_DSCR_MT_WORK;
    const uint32_t d_K = mt_work + 0x1B000u;
    const uint32_t d_V = mt_work + 0x1F000u;

    for (uint32_t l = 0u; l < INK_MTP_NUM_LAYERS; ++l) {
        const volatile InkMtpLayerDesc &ld = mc.layers[l];
        const float a0 = alpha[l][0], a1 = alpha[l][1], a2 = alpha[l][2], a3 = alpha[l][3];
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t i = 0u; i < n_el; ++i) {
                st.tmp0[r][i] = a0 * bs_s[0][r][i] + a1 * bs_s[1][r][i] + a2 * bs_s[2][r][i] + a3 * bs_s[3][r][i];
            }
        }
        mt_rmsnorm_and_mcast_x(st.tmp0, ld.dflare_norm_dram, N, R, ds0, dsn);

        // wk_ctx (8 spb) + wv_ctx (8 spb) = 16 spb BFP8
        const uint32_t s0 = strip_range_start(16u, sub, bw);
        const uint32_t sn = strip_range_count(16u, sub, bw);
        if (sn > 0u) {
            uint32_t addrs[4];
            for (uint32_t i = 0u; i < sn; ++i) {
                const uint32_t idx = s0 + i;
                addrs[i] = (idx < 8u) ? (ld.wk_ctx_dram + idx * (INK_DIM * 17u))
                                      : (ld.wv_ctx_dram + (idx - 8u) * (INK_DIM * 17u));
            }
            run_mvmul_mt_list(c.dram_noc0, addrs, sn, INK_DIM / 16u, INK_WFMT_BFP8, rg);
            const auto *out = (const float *)INK_LOCAL_OUT_ADDR;
            uint32_t wr = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < sn; ++i) {
                const uint32_t idx = s0 + i;
                const uint32_t dst_b = (idx < 8u) ? d_K : d_V;
                const uint32_t so = (idx < 8u) ? idx : (idx - 8u);
                const float *sp = out + i * strip_f32;
                for (uint32_t r = 0u; r < N; ++r) {
                    noc1_write_nb(c.dram_noc1, dst_b + (r * 128u + so * 16u) * 4u,
                                  (uint32_t)(sp + r * 16u), 64u, wr, sub & 3u);
                }
            }
            noc1_wait_writes(wr);
        }
        sync_chip();

        // 15-core parallel k_norm_ctx + neox RoPE + write to MTP KV cache!
        if (sub < N) {
            float knw[128];
            noc0_read_fast(c.dram_ch_noc0[0], ld.k_norm_ctx_dram, INK_KV_SCRATCH_ADDR, 512u);
            memcpy(knw, (const void *)INK_KV_SCRATCH_ADDR, 512u);
            auto *pt_row = (uint16_t *)(INK_KV_SCRATCH_ADDR + 1024u);
            auto *kv_bf16 = (uint16_t *)(INK_KV_SCRATCH_ADDR + 8192u);
            const bool is_loc = (ld.is_local != 0u);
            const uint32_t loc_slot = (l == 0u) ? 0u : 1u;

            for (uint32_t r = sub; r < N; r += bw) {
                const uint32_t slot = desc.slot_id[r];
                const uint32_t pos = desc.pos[r];
                noc0_read_fast(c.dram_noc0, d_K + r * 512u, INK_LOCAL_OUT_ADDR, 512u);
                noc0_read_fast(c.dram_noc0, d_V + r * 512u, INK_LOCAL_OUT_ADDR + 512u, 512u);
                auto *kp = (float *)INK_LOCAL_OUT_ADDR;
                auto *vp = (float *)(INK_LOCAL_OUT_ADDR + 512u);
                mtp_head_norm_rope(kp, knw, pos);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    kv_bf16[d] = fast_f32_to_bf16(kp[d]);
                    kv_bf16[128u + d] = fast_f32_to_bf16(vp[d]);
                }
                FENCE();
                if (!is_loc) {
                    const uint32_t blk_idx = pos / INK_KV_BLOCK_SIZE;
                    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                                   INK_KV_SCRATCH_ADDR + 1024u, (((blk_idx + 1u) * 2u) + 63u) & ~63u);
                    const uint32_t phys = pt_row[blk_idx];
                    const uint32_t oib = pos % INK_KV_BLOCK_SIZE;
                    const uint32_t sbase = mc.mtp_full_kv_base + phys * INK_MTP_FULL_BLOCK_BANK;
                    noc1_write_sync(c.dram_noc1, sbase + oib * 256u, INK_KV_SCRATCH_ADDR + 8192u, 256u, sub & 3u);
                    noc1_write_sync(c.dram_noc1, sbase + 16384u + oib * 256u, INK_KV_SCRATCH_ADDR + 8448u, 256u, sub & 3u);
                } else {
                    const uint32_t rp_idx = pos & (INK_MTP_SWA_RING - 1u);
                    const uint32_t sbase = mc.mtp_swa_kv_base + slot * INK_MTP_SWA_USER_BANK + loc_slot * INK_MTP_SWA_SLOT_BYTES;
                    noc1_write_sync(c.dram_noc1, sbase + rp_idx * 256u, INK_KV_SCRATCH_ADDR + 8192u, 256u, sub & 3u);
                    noc1_write_sync(c.dram_noc1, sbase + 524288u + rp_idx * 256u, INK_KV_SCRATCH_ADDR + 8448u, 256u, sub & 3u);
                }
            }
        }
        sync_chip();
    }

    if (c.core_rank == 0u) {
        cmd.cycles_total = wall_clock() - cyc0;
        cmd.status = 0u;
    }
}

// ---- INK_CMD_MTP_DRAFT: Shared 3-Layer Block-8 + K<=7 Markov Head for U=1..8 Concurrent Users! ----
[[gnu::optimize("Os")]] static void cmd_mtp_draft() {
    const volatile InkDecCfg &c = cfg_ro();
    const volatile InkMtpCfg &mc = mtp_cfg_ro();
    volatile InkDecCmd &cmd = cmd_rw();
    MtStateL1 &st = mt_st();
    const uint32_t cyc0 = wall_clock();

    InkMtpDesc desc;
    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_MTP_DESC,
                   INK_KV_SCRATCH_ADDR, sizeof(InkMtpDesc));
    memcpy(&desc, (const void *)INK_KV_SCRATCH_ADDR, sizeof(InkMtpDesc));

    const uint32_t U = desc.count; // 1..8 users
    const uint32_t steps = (desc.steps > 7u) ? 7u : desc.steps;
    const uint32_t M = U * INK_MTP_BLOCK; // 8..64
    const uint32_t n_xp = (M > 32u) ? 2u : 1u;
    const uint32_t rg_p = (n_xp == 1u) ? U : 4u;
    const uint32_t R_p = rg_p * 8u;
    const uint32_t bank = c.dram_bank;
    const uint32_t sub = c.bank_sub;
    const uint32_t bw = c.bank_workers;
    const uint32_t ds0 = strip_range_start(INK_DIM_SPB, sub, bw);
    const uint32_t dsn = strip_range_count(INK_DIM_SPB, sub, bw);
    const uint32_t n_el = dsn * 16u;
    const uint32_t strip_f32 = R_p * 16u;
    const uint32_t xp_dim[2] = {INK_X_ACT_ADDR, kMtX1Dim};
    const uint32_t xp_wo[2]  = {INK_X_ACT_ADDR, kMtX1Wo};
    const uint32_t w_rb = (n_xp == 2u) ? kMtRing64 : INK_W_RING_ADDR;
    const uint32_t w_rc = (n_xp == 2u) ? kMtRing64Cap : 0u;

    // 1. Initialize block inputs st.h[U*8][n_el]:
    //    row u*8 + 0 = pre-normed anchor embed from INK_DSCR_X_IN[u]
    //    rows u*8 + 1..7 = mask_embed from mc.mask_embed_dram
    float mask_el[32];
    for (uint32_t s = 0u; s < dsn; ++s) {
        const uint32_t g_strip = (ds0 + s) * 8u + bank;
        const uint32_t al_off = (g_strip & 1u) * 16u;
        noc0_read_fast(c.dram_ch_noc0[0], mc.mask_embed_dram + (g_strip & ~1u) * 32u, INK_KV_SCRATCH_ADDR, 64u);
        const auto *mp = (const uint16_t *)INK_KV_SCRATCH_ADDR + al_off;
        for (uint32_t k = 0u; k < 16u; ++k) mask_el[s * 16u + k] = bf16_to_f32(mp[k]);
    }
    for (uint32_t u = 0u; u < U; ++u) {
        const uint32_t r0 = u * INK_MTP_BLOCK;
        for (uint32_t s = 0u; s < dsn; ++s) {
            const uint32_t g_strip = (ds0 + s) * 8u + bank;
            noc0_read_fast(c.dram_ch_noc0[0],
                           c.scratch_dram_addr + INK_DSCR_X_IN + u * (INK_DIM * 4u) + g_strip * 64u,
                           (uint32_t)&st.h[r0][s * 16u], 64u);
        }
        for (uint32_t b = 1u; b < INK_MTP_BLOCK; ++b) {
            for (uint32_t i = 0u; i < n_el; ++i) st.h[r0 + b][i] = mask_el[i];
        }
    }

    const uint32_t mt_work = c.scratch_dram_addr + INK_DSCR_MT_WORK;
    const uint32_t d_Q    = mt_work + 0x00000u;  // 96 KiB (64 * 1536)
    const uint32_t d_K    = mt_work + 0x18000u;  // 32 KiB (64 * 512)
    const uint32_t d_V    = mt_work + 0x20000u;  // 32 KiB (64 * 512)
    const uint32_t d_Kblk = mt_work + 0x28000u;  // 16 KiB (64 * 256)
    const uint32_t d_Vblk = mt_work + 0x2C000u;  // 16 KiB (64 * 256)
    const uint32_t d_mtp_base = mt_work + 0x100000u; // up to 7 MiB/bank for base logits [1563][D_rows*32]
    uint32_t cyc_qkv_wo = 0u, cyc_attn = 0u, cyc_mlp = 0u, cyc_base = 0u, cyc_fold = 0u;

    // 2. 3 MTP Transformer Layers!
    for (uint32_t l = 0u; l < INK_MTP_NUM_LAYERS; ++l) {
        const uint32_t t_l0 = wall_clock();
        const volatile InkMtpLayerDesc &ld = mc.layers[l];
        // Pre-norm (in_norm on residual st.h) -> mcast BF16 X_ACT (1 or 2 passes)
        mt_rmsnorm_and_mcast_x(st.h, ld.in_norm_dram, M, R_p, ds0, dsn);

        // 2a. Q(24) + K(8) + V(8) = 40 spb BFP8
        {
            const uint32_t s0 = strip_range_start(40u, sub, bw);
            const uint32_t sn = strip_range_count(40u, sub, bw);
            if (sn > 0u) {
                uint32_t addrs[4];
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    if (idx < 24u) addrs[i] = ld.wq_dram + idx * (INK_DIM * 17u);
                    else if (idx < 32u) addrs[i] = ld.wk_dram + (idx - 24u) * (INK_DIM * 17u);
                    else addrs[i] = ld.wv_dram + (idx - 32u) * (INK_DIM * 17u);
                }
                run_mvmul_mt_list(c.dram_noc0, addrs, sn, INK_DIM / 16u, INK_WFMT_BFP8, rg_p,
                                  INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
                const auto *out = (const float *)INK_LOCAL_OUT_ADDR;
                uint32_t wr = PHYS_RD32(kNoc1WrAck);
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    uint32_t dst_b, row_f, so;
                    if (idx < 24u) { dst_b = d_Q; row_f = 384u; so = idx; }
                    else if (idx < 32u) { dst_b = d_K; row_f = 128u; so = idx - 24u; }
                    else { dst_b = d_V; row_f = 128u; so = idx - 32u; }
                    for (uint32_t xp = 0u; xp < n_xp; ++xp) {
                        const uint32_t r0 = xp * 32u;
                        const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
                        const float *sp = out + (xp * sn + i) * strip_f32;
                        for (uint32_t r = 0u; r < mp; ++r) {
                            noc1_write_nb(c.dram_noc1, dst_b + ((r0 + r) * row_f + so * 16u) * 4u,
                                          (uint32_t)(sp + r * 16u), 64u, wr, sub & 3u);
                        }
                    }
                }
                noc1_wait_writes(wr);
            }
        }
        sync_chip();

        // 2b. Parallel per-row k_norm + RoPE -> stage block's K/V BF16 into d_Kblk / d_Vblk!
        if (sub < M) {
            float knw[128];
            noc0_read_fast(c.dram_ch_noc0[0], ld.k_norm_dram, INK_KV_SCRATCH_ADDR, 512u);
            memcpy(knw, (const void *)INK_KV_SCRATCH_ADDR, 512u);
            auto *kv_bf16 = (uint16_t *)(INK_KV_SCRATCH_ADDR + 1024u);
            for (uint32_t r = sub; r < M; r += bw) {
                const uint32_t u = r >> 3, bi = r & 7u;
                const uint32_t pos = desc.pos[u] + bi;
                noc0_read_fast(c.dram_noc0, d_K + r * 512u, INK_LOCAL_OUT_ADDR, 512u);
                noc0_read_fast(c.dram_noc0, d_V + r * 512u, INK_LOCAL_OUT_ADDR + 512u, 512u);
                auto *kp = (float *)INK_LOCAL_OUT_ADDR;
                auto *vp = (float *)(INK_LOCAL_OUT_ADDR + 512u);
                mtp_head_norm_rope(kp, knw, pos);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    kv_bf16[d] = fast_f32_to_bf16(kp[d]);
                    kv_bf16[128u + d] = fast_f32_to_bf16(vp[d]);
                }
                FENCE();
                noc1_write_sync(c.dram_noc1, d_Kblk + r * 256u, INK_KV_SCRATCH_ADDR + 1024u, 256u, sub & 3u);
                noc1_write_sync(c.dram_noc1, d_Vblk + r * 256u, INK_KV_SCRATCH_ADDR + 1280u, 256u, sub & 3u);
            }
        }
        sync_chip();
        const uint32_t t_a0 = wall_clock();
        cyc_qkv_wo += t_a0 - t_l0;

        // 2c. Parallel per-USER NON-CAUSAL Block-8 Attention (all 8 rows x 3 GQA = 24 Q-heads in ONE rg=3 FA2 call!)
        //     8x fewer KV reads, 8x fewer W_K/W_V repacks, 8x fewer FPU launches, 100% FPU row utilization (24/24)!
        {
            float qnw[128];
            if (sub < U) {
                noc0_read_fast(c.dram_ch_noc0[0], ld.q_norm_dram, INK_AUX_L1_ADDR, 512u);
                memcpy(qnw, (const void *)INK_AUX_L1_ADDR, 512u);
            }
            const bool is_loc = (ld.is_local != 0u);
            const uint32_t loc_slot = (l == 0u) ? 0u : 1u;
            auto *pt_row = (uint16_t *)(INK_AUX_L1_ADDR + 38912u);
            constexpr uint32_t kQBf16X  = INK_KV_SCRATCH_ADDR + 32768u; // +0x8000: 8 KiB (8 * 32 * 32 B)
            constexpr uint32_t kPBf16X  = INK_KV_SCRATCH_ADDR + 40960u; // +0xA000: 4 KiB (4 * 32 * 32 B)
            constexpr uint32_t kOBf16   = INK_KV_SCRATCH_ADDR + 32768u; // reuses +0x8000 after FA2 loop (768 B/row)
            constexpr uint32_t kOLoc    = INK_LOCAL_OUT_ADDR + 16384u;  // +0x4000: 16 KiB ([8][32][16] FP32)
            constexpr uint32_t kFpuOut  = INK_LOCAL_OUT_ADDR + 32768u;  // +0x8000: 16 KiB ([8][32][16] FP32)
            constexpr uint32_t kMtpFaSt = INK_LOCAL_OUT_ADDR + 49152u;  // +0xC000: 12 KiB (m/l/alpha bcast)
            constexpr uint32_t kWKBase  = kMtRing64;                    // 0x0AA000: 16 KiB (disjoint from kMtX1Wo!)
            constexpr uint32_t kWVBase  = kMtRing64 + 16384u;           // 0x0AE000: 16 KiB
            constexpr uint32_t kRawKBuf[2] = {kMtRing64 + 0x08000u, kMtRing64 + 0x10000u}; // 2 * 16 KiB
            constexpr uint32_t kRawVBuf[2] = {kMtRing64 + 0x18000u, kMtRing64 + 0x20000u}; // 2 * 16 KiB
            const uint32_t tile_bytes = R_p * 32u;

            for (uint32_t u = sub; u < U; u += bw) {
                const uint32_t slot = desc.slot_id[u];
                const uint32_t p_u = desc.pos[u];

                // Read all 8 rows' Q for user u in ONE 12 KiB burst -> norm + RoPE + pack [8 tiles][32 rows][16 BF16]
                auto *qp = (float *)INK_LOCAL_OUT_ADDR;
                noc0_read_fast(c.dram_noc0, d_Q + u * (8u * 1536u), INK_LOCAL_OUT_ADDR, 8u * 1536u);
                for (uint32_t bi = 0u; bi < 8u; ++bi) {
                    const uint32_t pos = p_u + bi;
                    for (uint32_t g = 0u; g < 3u; ++g) {
                        float *qh = qp + (bi * 3u + g) * 128u;
                        mtp_head_norm_rope(qh, qnw, pos);
                        for (uint32_t d = 0u; d < 128u; ++d) qh[d] *= kInvSqrt128;
                    }
                }
                auto *qx = (uint16_t *)kQBf16X;
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    for (uint32_t h = 0u; h < 24u; ++h) {
                        const float *qh = qp + h * 128u + kt * 16u;
                        uint16_t *dst = qx + (kt * 32u + h) * 16u;
                        for (uint32_t d = 0u; d < 16u; ++d) dst[d] = fast_f32_to_bf16(qh[d]);
                    }
                    for (uint32_t h = 24u; h < 32u; ++h) {
                        auto *d32 = (uint32_t *)(qx + (kt * 32u + h) * 16u);
                        for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                    }
                }
                if (!is_loc && p_u > 0u) {
                    const uint32_t max_b = ((p_u - 1u) / INK_KV_BLOCK_SIZE) + 1u;
                    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                                   INK_AUX_L1_ADDR + 38912u, ((max_b * 2u) + 63u) & ~63u);
                }

                // Initialize 32-wide SFPU FA2 state (m_bcast=-1e30, l_bcast=0 for h=0..23, 1 for pad h=24..31) & o_loc=0
                auto *mbc = (float *)(kMtpFaSt + 0x0000u);
                auto *lbc = (float *)(kMtpFaSt + 0x1000u);
                for (uint32_t h = 0u; h < 24u; ++h) {
                    for (uint32_t k = 0u; k < 16u; ++k) { mbc[h * 16u + k] = -1e30f; lbc[h * 16u + k] = 0.0f; }
                }
                for (uint32_t h = 24u; h < 32u; ++h) {
                    for (uint32_t k = 0u; k < 16u; ++k) { mbc[h * 16u + k] = -1e30f; lbc[h * 16u + k] = 1.0f; }
                }
                {
                    auto *o32 = (uint32_t *)kOLoc;
                    for (uint32_t i = 0u; i < 4096u; ++i) o32[i] = 0u;
                }
                FENCE();

                // Process cnt (1..64) keys from double-buffered kRawKBuf[b_idx]/kRawVBuf[b_idx] in ONE rg=4 FPU + SFPU pass!
                auto attend_block = [&](uint32_t cnt, uint32_t b_idx) {
                    const uint32_t ns_k = (cnt + 15u) >> 4;
                    const auto *k_buf = (const uint16_t *)kRawKBuf[b_idx];
                    volatile InkMailbox &m_nc = mb();
                    m_nc.nc_cmd = INK_NCCMD_REPACK_V;
                    m_nc.nc_k_tiles = 0u;
                    m_nc.nc_src = kRawVBuf[b_idx];
                    m_nc.nc_dst = kWVBase;
                    m_nc.nc_cnt = cnt;
                    FENCE();
                    const uint32_t v_nc_seq = m_nc.nc_go + 1u;
                    m_nc.nc_go = v_nc_seq;
                    FENCE();

                    for (uint32_t sk = 0u; sk < ns_k; ++sk) {
                        const uint32_t k0 = sk * 16u;
                        const uint32_t kc = (cnt - k0 < 16u) ? (cnt - k0) : 16u;
                        auto *ws_base = (uint32_t *)(kWKBase + sk * 4096u);
                        for (uint32_t ci = 0u; ci < kc; ++ci) {
                            const auto *src32 = (const uint32_t *)(k_buf + (k0 + ci) * 128u);
                            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                                uint32_t *dst32 = ws_base + kt * 128u + ci * 8u;
                                const uint32_t *sp32 = src32 + kt * 8u;
                                dst32[0] = sp32[0]; dst32[1] = sp32[1]; dst32[2] = sp32[2]; dst32[3] = sp32[3];
                                dst32[4] = sp32[4]; dst32[5] = sp32[5]; dst32[6] = sp32[6]; dst32[7] = sp32[7];
                            }
                        }
                        for (uint32_t ci = kc; ci < 16u; ++ci)
                            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                                uint32_t *dst32 = ws_base + kt * 128u + ci * 8u;
                                dst32[0] = dst32[1] = dst32[2] = dst32[3] = dst32[4] = dst32[5] = dst32[6] = dst32[7] = 0u;
                            }
                    }
                    FENCE();
                    run_mvmul_mt_l1(ns_k, 8u, 4096u, INK_WFMT_BF16_T, 4u, kQBf16X, kFpuOut, kWKBase);

                    if ((cnt & 15u) != 0u) {
                        auto *qk_out = (float *)kFpuOut;
                        const uint32_t last_sk = ns_k - 1u;
                        const uint32_t valid_c = cnt & 15u;
                        for (uint32_t h = 0u; h < 24u; ++h) {
                            float *row = qk_out + last_sk * 512u + h * 16u;
                            for (uint32_t c_i = valid_c; c_i < 16u; ++c_i) row[c_i] = -1e30f;
                        }
                        FENCE();
                    }
                    run_ink_sfpu(INK_SFPU_FA2_SOFTMAX, 32u, ns_k, kFpuOut, kMtpFaSt, kPBf16X);
                    const uint32_t v_stride = ns_k * 512u;
                    while (m_nc.nc_done != v_nc_seq) { FENCE(); }
                    FENCE();
                    run_mvmul_mt_l1(8u, ns_k, v_stride, INK_WFMT_BF16_NT, 4u, kPBf16X, kFpuOut, kWVBase);
                    run_ink_sfpu(INK_SFPU_FA2_OACC, 8u, 8u, kFpuOut, kMtpFaSt + 0x2000u, kOLoc);
                };

                // Double-buffered KV DRAM reads: overlap next 64-key KV read behind FPU + 32-wide SFPU Softmax/OAcc!
                constexpr uint32_t kMtpAttnCap = 512u;
                const uint32_t kv_start = (p_u > kMtpAttnCap) ? (p_u - kMtpAttnCap) : 0u;
                const uint32_t swa_base = mc.mtp_swa_kv_base + slot * INK_MTP_SWA_USER_BANK + loc_slot * INK_MTP_SWA_SLOT_BYTES;
                auto issue_mtp_kv = [&](uint32_t t_pos, uint32_t b_idx, uint32_t &out_cnt, uint32_t &out_rd) {
                    uint32_t c_n = p_u - t_pos;
                    if (c_n > 64u) c_n = 64u;
                    out_rd = PHYS_RD32(kNoc0RdResp);
                    if (!is_loc) {
                        const uint32_t blk_idx = t_pos / INK_KV_BLOCK_SIZE;
                        const uint32_t oib = t_pos % INK_KV_BLOCK_SIZE;
                        if (c_n > INK_KV_BLOCK_SIZE - oib) c_n = INK_KV_BLOCK_SIZE - oib;
                        const uint32_t phys = pt_row[blk_idx];
                        const uint32_t sbase = mc.mtp_full_kv_base + phys * INK_MTP_FULL_BLOCK_BANK;
                        noc0_read_chunked(c.dram_noc0, sbase + oib * 256u, kRawKBuf[b_idx], c_n * 256u, 8u, sub & 3u, out_rd);
                        noc0_read_chunked(c.dram_noc0, sbase + 16384u + oib * 256u, kRawVBuf[b_idx], c_n * 256u, 9u, sub & 3u, out_rd);
                    } else {
                        const uint32_t rp_idx = t_pos & (INK_MTP_SWA_RING - 1u);
                        if (c_n > INK_MTP_SWA_RING - rp_idx) c_n = INK_MTP_SWA_RING - rp_idx;
                        noc0_read_chunked(c.dram_noc0, swa_base + rp_idx * 256u, kRawKBuf[b_idx], c_n * 256u, 8u, sub & 3u, out_rd);
                        noc0_read_chunked(c.dram_noc0, swa_base + 524288u + rp_idx * 256u, kRawVBuf[b_idx], c_n * 256u, 9u, sub & 3u, out_rd);
                    }
                    out_cnt = c_n;
                };
                auto wait_mtp_kv = [&](uint32_t rd_iss) {
                    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
                    while (!noc_id_idle(kNoc0, 8u) || !noc_id_idle(kNoc0, 9u)) {}
                    FENCE();
                };
                uint32_t t = kv_start, buf = 0u, cur_cnt = 0u, cur_rd = 0u;
                if (t < p_u) issue_mtp_kv(t, buf, cur_cnt, cur_rd);
                while (t < p_u) {
                    wait_mtp_kv(cur_rd);
                    const uint32_t cnt = cur_cnt;
                    const uint32_t next_buf = buf ^ 1u;
                    if (t + cnt < p_u) {
                        issue_mtp_kv(t + cnt, next_buf, cur_cnt, cur_rd);
                    } else {
                        // Prefetch the 8 block keys into next_buf while attending to the last context block!
                        cur_rd = PHYS_RD32(kNoc0RdResp);
                        noc0_read_chunked(c.dram_noc0, d_Kblk + u * 8u * 256u, kRawKBuf[next_buf], 8u * 256u, 8u, sub & 3u, cur_rd);
                        noc0_read_chunked(c.dram_noc0, d_Vblk + u * 8u * 256u, kRawVBuf[next_buf], 8u * 256u, 9u, sub & 3u, cur_rd);
                    }
                    attend_block(cnt, buf);
                    t += cnt;
                    buf = next_buf;
                }
                if (kv_start < p_u) {
                    wait_mtp_kv(cur_rd);
                } else {
                    noc0_read_fast(c.dram_noc0, d_Kblk + u * 8u * 256u, kRawKBuf[buf], 8u * 256u);
                    noc0_read_fast(c.dram_noc0, d_Vblk + u * 8u * 256u, kRawVBuf[buf], 8u * 256u);
                }
                attend_block(8u, buf);

                // Normalize strip-major o_loc[8][32][16] by 1/lbc[h*16] and scatter 8 rows x 24 BF16 tiles to Core 0 xp_wo[u >> 2]
                const auto *o_loc = (const float *)kOLoc;
                auto *o_bf16 = (uint16_t *)kOBf16;
                const uint32_t dst_wo_x = (u < 4u) ? INK_X_ACT_ADDR : kMtX1Wo;
                for (uint32_t bi = 0u; bi < 8u; ++bi) {
                    const uint32_t r_loc = (u & 3u) * 8u + bi;
                    for (uint32_t g = 0u; g < 3u; ++g) {
                        const uint32_t h = bi * 3u + g;
                        const float inv_l = gl_rv::fast_rcp(lbc[h * 16u]);
                        for (uint32_t ds = 0u; ds < 8u; ++ds) {
                            const float *oh = o_loc + ds * 512u + h * 16u;
                            for (uint32_t d = 0u; d < 16u; ++d) {
                                o_bf16[g * 128u + ds * 16u + d] = fast_f32_to_bf16(oh[d] * inv_l);
                            }
                        }
                    }
                    FENCE();
                    for (uint32_t lt = 0u; lt < 24u; ++lt) {
                        const uint32_t kt = bank * 24u + lt;
                        noc0_write_nb(c.core0_noc0, dst_wo_x + kt * tile_bytes + r_loc * 32u,
                                      kOBf16 + lt * 32u, 32u);
                    }
                    noc0_wait_writes();
                }
            }
        }
        sync_chip_then_root([&]() { noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, n_xp * 192u * R_p * 32u); });
        const uint32_t t_w0 = wall_clock();
        cyc_attn += t_w0 - t_a0;

        // 2d. wo (18 spb, K=3072 = 192 tiles BFP8) -> fused add + post_norm!
        run_mvmul_mt_range(c.dram_noc0, ld.wo_dram, ds0, ds0 + dsn, INK_Q_DIM / 16u, INK_Q_DIM * 17u, INK_WFMT_BFP8, rg_p,
                           INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_wo, w_rb, w_rc);
        {
            const auto *wo = (const float *)INK_LOCAL_OUT_ADDR;
            for (uint32_t xp = 0u; xp < n_xp; ++xp) {
                const uint32_t r0 = xp * 32u;
                const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
                for (uint32_t s = 0u; s < dsn; ++s) {
                    const float *wop = wo + (xp * dsn + s) * strip_f32;
                    for (uint32_t r = 0u; r < mp; ++r)
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            const float sum = st.h[r0 + r][s * 16u + k] + wop[r * 16u + k];
                            st.tmp0[r0 + r][s * 16u + k] = sum;
                            st.h[r0 + r][s * 16u + k] = bf16_to_f32(fast_f32_to_bf16(sum));
                        }
                }
            }
        }
        mt_rmsnorm_and_mcast_x(st.tmp0, ld.post_norm_dram, M, R_p, ds0, dsn);
        const uint32_t t_m0 = wall_clock();
        cyc_qkv_wo += t_m0 - t_w0;

        // 2e. Dense SwiGLU MLP (inter = 9216 = 72 spb = 576 tiles = 4*128 + 64 tiles):
        //     X_mlp_norm occupies [0x04A000..0x092000) (<= 288 KiB for 2-pass M<=64).
        //     w_ring uses [0x092000..0x0CA000) (224 KiB >= 4*40 KiB), kMlpXBuf uses [0x0CA000..0x10A000) (2*128 KiB)!
        for (uint32_t r = 0u; r < M; ++r)
            for (uint32_t i = 0u; i < n_el; ++i) st.tmp1[r][i] = 0.0f;

        constexpr uint32_t kMlpWRing = 0x092000u;
        constexpr uint32_t kMlpWRingCap = 0x038000u; // 224 KiB
        constexpr uint32_t kMlpXBuf0 = 0x0CA000u;    // 128 KiB (pass 0)
        constexpr uint32_t kMlpXBuf1 = 0x0EA000u;    // 128 KiB (pass 1)
        const uint32_t xp_mlp[2] = {kMlpXBuf0, kMlpXBuf1};
        for (uint32_t c_spb = 0u; c_spb < INK_MTP_INTER_SPB; c_spb += 16u) {
            const uint32_t n_spb = (INK_MTP_INTER_SPB - c_spb < 16u) ? (INK_MTP_INTER_SPB - c_spb) : 16u;
            const uint32_t c_kt = n_spb * 8u; // 128 or 64 tiles (exact BFP8_STRIP chunk!)
            const uint32_t cs0 = strip_range_start(n_spb, sub, bw);
            const uint32_t csn = strip_range_count(n_spb, sub, bw);
            if (csn > 0u) {
                uint32_t addrs[8];
                for (uint32_t i = 0u; i < csn; ++i) {
                    const uint32_t si = c_spb + cs0 + i;
                    addrs[i * 2u + 0u] = ld.wgate_dram + si * (INK_DIM * 17u);
                    addrs[i * 2u + 1u] = ld.wup_dram + si * (INK_DIM * 17u);
                }
                const uint32_t n_gu = csn * 2u;
                run_mvmul_mt_list(c.dram_noc0, addrs, n_gu, INK_DIM / 16u, INK_WFMT_BFP8, rg_p,
                                  INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, kMlpWRing, kMlpWRingCap);
                {
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_UNORM;
                    m.num_rows = 10u;
                    m.x_act_addr = INK_LOCAL_OUT_ADDR;
                    m.out_base_l1 = INK_KV_SCRATCH_ADDR;
                    m.num_strips = csn;
                    m.num_sub = M;
                    m.k_tiles = R_p;
                    m.vec_src0 = n_xp;
                    run_ink_cpu_par();
                }
                const uint32_t tb = R_p * 32u;
                for (uint32_t xp = 0u; xp < n_xp; ++xp) {
                    for (uint32_t i = 0u; i < csn; ++i) {
                        const uint32_t act_l1 = INK_KV_SCRATCH_ADDR + (xp * csn + i) * 1024u;
                        const uint32_t g_strip = (cs0 + i) * 8u + bank;
                        noc0_write_nb(c.core0_noc0, xp_mlp[xp] + g_strip * tb, act_l1, tb);
                    }
                }
                noc0_wait_writes();
            }
            const uint32_t act_bytes = c_kt * R_p * 32u;
            sync_chip_then_root([&]() {
                noc0_mcast_all(kMlpXBuf0, kMlpXBuf0, act_bytes, false);
                if (n_xp == 2u) noc0_mcast_all(kMlpXBuf1, kMlpXBuf1, act_bytes, false);
            });
            // wdown slice: c_kt tiles (128 or 64) starting at EXACT 128-tile boundary c_spb * 8!
            uint32_t dn_addrs[4];
            const uint32_t k_off_bytes = (c_spb * 8u) * 272u;
            for (uint32_t s = 0u; s < dsn; ++s) {
                dn_addrs[s] = ld.wdown_dram + (ds0 + s) * (INK_MTP_INTER * 17u) + k_off_bytes;
            }
            run_mvmul_mt_list(c.dram_noc0, dn_addrs, dsn, c_kt, INK_WFMT_BFP8, rg_p,
                              kMlpXBuf0, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_mlp, kMlpWRing, kMlpWRingCap);
            const auto *dn = (const float *)INK_LOCAL_OUT_ADDR;
            for (uint32_t xp = 0u; xp < n_xp; ++xp) {
                const uint32_t r0 = xp * 32u;
                const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
                for (uint32_t s = 0u; s < dsn; ++s) {
                    const float *dnp = dn + (xp * dsn + s) * strip_f32;
                    for (uint32_t r = 0u; r < mp; ++r)
                        for (uint32_t k = 0u; k < 16u; ++k) st.tmp1[r0 + r][s * 16u + k] += dnp[r * 16u + k];
                }
            }
        }
        // Residual add for next layer (or final norm)
        for (uint32_t r = 0u; r < M; ++r)
            for (uint32_t i = 0u; i < n_el; ++i) {
                const float sum = st.h[r][i] + st.tmp1[r][i];
                st.tmp0[r][i] = sum;
                st.h[r][i] = bf16_to_f32(fast_f32_to_bf16(sum));
            }
        cyc_mlp += wall_clock() - t_m0;
    }

    // 3. Final RMSNorm on unrounded sum st.tmp0 -> pack ONLY the (U * steps) draft rows (b=1..steps) into st.x_q!
    const uint32_t t_b0 = wall_clock();
    const uint32_t D_rows = U * steps; // <= 56
    const uint32_t d_xpn = (D_rows > 32u) ? 2u : 1u;
    const uint32_t rg_d = (d_xpn == 1u) ? ((D_rows + 7u) >> 3) : 4u;
    const uint32_t R_d_p = rg_d * 8u;
    const uint32_t w_rb_d = (d_xpn == 2u) ? kMtRing64 : INK_W_RING_ADDR;
    const uint32_t w_rc_d = (d_xpn == 2u) ? kMtRing64Cap : 0u;
    {
        float lssq[64], gssq[64];
        for (uint32_t r = 0u; r < M; ++r) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < n_el; ++i) s += st.tmp0[r][i] * st.tmp0[r][i];
            lssq[r] = s;
        }
        const uint32_t ds0_al = ds0 & ~1u;
        const uint32_t al_off = (ds0 & 1u) * 16u;
        const uint32_t rd_bytes = (((ds0 + dsn - ds0_al) * 32u) + 63u) & ~63u;
        auto *nw_bf16 = (uint16_t *)(INK_AUX_L1_ADDR + 36864u) + al_off;
        noc0_read_fast(c.dram_noc0, mc.final_norm_dram + ds0_al * 32u, INK_AUX_L1_ADDR + 36864u, rd_bytes);
        float nw[32];
        for (uint32_t i = 0u; i < n_el; ++i) nw[i] = bf16_to_f32(nw_bf16[i]);
        mt_allreduce_sum_f32(lssq, gssq, M);
        for (uint32_t u = 0u; u < U; ++u) {
            for (uint32_t stp = 0u; stp < steps; ++stp) {
                const uint32_t r_src = u * INK_MTP_BLOCK + (stp + 1u);
                const uint32_t r_dst = u * steps + stp;
                const float inv = gl_rv::fast_rsqrt(gssq[r_src] * kInvDim + kRmsEps);
                for (uint32_t i = 0u; i < n_el; ++i) st.x_q[r_dst][i] = st.tmp0[r_src][i] * inv * nw[i];
            }
        }
    }
    mt_f32_mcast_x(st.x_q, D_rows, R_d_p, ds0, dsn);

    // 4. Base Logits: hid[D_rows] @ c.lmhead_dram^T -> write BF16 to d_mtp_base (inside 8 MiB MT_WORK)!
    //    Layout: [1563 strips][D_rows * 32 B aligned to 64 B] per bank (<= 2.67 MiB!)
    const uint32_t base_strip_bytes = ((D_rows * 32u) + 63u) & ~63u;
    {
        const uint32_t ls0 = strip_range_start(INK_VOCAB_SPB, sub, bw);
        const uint32_t lsn = strip_range_count(INK_VOCAB_SPB, sub, bw);
        for (uint32_t off = 0u; off < lsn; off += 8u) {
            const uint32_t cnt = (lsn - off < 8u) ? (lsn - off) : 8u;
            run_mvmul_mt_range(c.dram_noc0, c.lmhead_dram, ls0 + off, ls0 + off + cnt,
                               INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, rg_d,
                               INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, d_xpn, xp_dim, w_rb_d, w_rc_d);
            {
                volatile InkMailbox &m = mb();
                m.vec_mode = INK_CPU_MT_UNORM;
                m.num_rows = 11u;
                m.x_act_addr = INK_LOCAL_OUT_ADDR;
                m.out_base_l1 = INK_KV_SCRATCH_ADDR;
                m.num_strips = cnt;
                m.num_sub = D_rows;
                m.k_tiles = R_d_p;
                m.vec_src1 = base_strip_bytes >> 1;
                run_ink_cpu_par();
            }
            noc1_write_sync(c.dram_noc1,
                            d_mtp_base + (ls0 + off) * base_strip_bytes,
                            INK_KV_SCRATCH_ADDR, cnt * base_strip_bytes, sub & 3u);
        }
    }
    cyc_base = wall_clock() - t_b0;

    // 5. Markov Head Context: ctx_h = hid[D_rows] @ rnn_w_h^T (6 spb, BF16_T) -> mt_work ch 0!
    //    (INK_X_ACT_ADDR still holds hid[D_rows]!)
    const uint32_t d_ctxH = mt_work + 0x00000u; // [48 strips][d_xpn * R_d_p][16] FP32 <= 192 KiB on ch 0
    const uint32_t d_ctxF = mt_work + 0x40000u; // [48 strips][8][16] FP32 = 24 KiB on ch 0
    {
        const uint32_t s0 = strip_range_start(6u, sub, bw);
        const uint32_t sn = strip_range_count(6u, sub, bw);
        if (sn > 0u) {
            run_mvmul_mt_range(c.dram_noc0, mc.rnn_w_h_dram, s0, s0 + sn, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, rg_d,
                               INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, d_xpn, xp_dim, w_rb_d, w_rc_d);
            const uint32_t sb = R_d_p * 64u;
            const uint32_t sb_tot = d_xpn * sb;
            for (uint32_t i = 0u; i < sn; ++i) {
                const uint32_t g_s = (s0 + i) * 8u + bank;
                for (uint32_t xp = 0u; xp < d_xpn; ++xp) {
                    noc1_write_sync(c.dram_ch_noc1[0], d_ctxH + g_s * sb_tot + xp * sb,
                                    INK_LOCAL_OUT_ADDR + (xp * sn + i) * sb, sb, sub & 3u);
                }
            }
        }
    }
    // Compute f_rnn[U] by mixing INK_DSCR_MTP_LAST_F[slot_id[u]] with alpha[3] + markov_dflare_norm!
    {
        float alpha[4][4];
        noc0_read_fast(c.dram_ch_noc0[0], mc.fuse_alpha_dram, INK_KV_SCRATCH_ADDR, 64u);
        memcpy(alpha, (const void *)INK_KV_SCRATCH_ADDR, 64u);
        const float a0 = alpha[3][0], a1 = alpha[3][1], a2 = alpha[3][2], a3 = alpha[3][3];
        for (uint32_t u = 0u; u < U; ++u) {
            const uint32_t slot = desc.slot_id[u];
            for (uint32_t i = 0u; i < n_el; ++i) st.tmp0[u][i] = 0.0f;
            const float aw[4] = {a0, a1, a2, a3};
            for (uint32_t t = 0u; t < 4u; ++t) {
                for (uint32_t s = 0u; s < dsn; ++s) {
                    const uint32_t src_f = c.scratch_dram_addr + INK_DSCR_MTP_LAST_F +
                                           (slot * 4u + t) * (INK_DIM_SPB * 64u) + (ds0 + s) * 64u;
                    noc0_read_fast(c.dram_noc0, src_f, INK_KV_SCRATCH_ADDR, 64u);
                    const auto *fp = (const uint16_t *)INK_KV_SCRATCH_ADDR;
                    for (uint32_t k = 0u; k < 16u; ++k) st.tmp0[u][s * 16u + k] += aw[t] * bf16_to_f32(fp[k]);
                }
            }
        }
        mt_rmsnorm_and_mcast_x(st.tmp0, mc.markov_dflare_dram, U, 8u, ds0, dsn);
        const uint32_t s0 = strip_range_start(6u, sub, bw);
        const uint32_t sn = strip_range_count(6u, sub, bw);
        if (sn > 0u) {
            run_mvmul_mt_range(c.dram_noc0, mc.rnn_w_f_dram, s0, s0 + sn, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, 1u);
            const uint32_t sb = 8u * 64u;
            for (uint32_t i = 0u; i < sn; ++i) {
                const uint32_t g_s = (s0 + i) * 8u + bank;
                noc1_write_sync(c.dram_ch_noc1[0], d_ctxF + g_s * sb, INK_LOCAL_OUT_ADDR + i * sb, sb, sub & 3u);
            }
        }
    }
    sync_chip();

    // 6. Sequential Markov RNN + Fold Argmax (steps = 1..7, U <= 8 users -> STILL rg = 1!)
    // Core 0 keeps state[8][256] FP32 (8 KiB) and rnn_bias_all[768] (3 KiB) in INK_REDUCE_BUF_ADDR!
    auto *rnn_state = (float *)(INK_REDUCE_BUF_ADDR + 8192u);
    auto *rnn_bias_all = (float *)(INK_REDUCE_BUF_ADDR + 16384u); // 768 floats = 3 KiB
    uint32_t prev_tok[8]{};
    if (c.core_rank == 0u) {
        for (uint32_t i = 0u; i < U * INK_MTP_RANK; ++i) rnn_state[i] = 0.0f;
        for (uint32_t u = 0u; u < U; ++u) prev_tok[u] = desc.anchor_id[u];
        // Load bank-striped rnn_bias[8 banks][6 strips][16] -> flat [768]
        for (uint32_t b = 0u; b < 8u; ++b) {
            noc0_read_fast(c.dram_ch_noc0[b], mc.rnn_bias_dram, INK_KV_SCRATCH_ADDR, 6u * 64u);
            const auto *bp = (const float *)INK_KV_SCRATCH_ADDR;
            for (uint32_t s = 0u; s < 6u; ++s) {
                const uint32_t g_s = s * 8u + b;
                for (uint32_t k = 0u; k < 16u; ++k) rnn_bias_all[g_s * 16u + k] = bp[s * 16u + k];
            }
        }
    }

    // Preload d_ctxF[48][8][16] (24 KiB) ONCE on Core 0 into upper ring (untouched during Section 6)!
    constexpr uint32_t kCtxFL1 = INK_W_RING_ADDR + 0x50000u; // 24 KiB
    if (c.core_rank == 0u) {
        noc0_read_fast(c.dram_ch_noc0[0], d_ctxF, kCtxFL1, 48u * 512u);
    }

    const uint32_t ls0 = strip_range_start(INK_VOCAB_SPB, sub, bw);
    const uint32_t lsn = strip_range_count(INK_VOCAB_SPB, sub, bw);

    for (uint32_t stp = 0u; stp < steps; ++stp) {
        // 6a. Core 0 packs [state[u], markov_w1[prev_tok[u]]] into [32 tiles][8 rows][16] BF16 (8 KiB) & mcasts!
        if (c.core_rank == 0u) {
            auto *xa = (uint16_t *)INK_X_ACT_ADDR;
            for (uint32_t i = 0u; i < 32u * 8u * 16u; ++i) xa[i] = 0u;
            for (uint32_t u = 0u; u < U; ++u) {
                noc0_read_fast(c.dram_ch_noc0[0], mc.markov_w1_dram + prev_tok[u] * 512u, INK_KV_SCRATCH_ADDR, 512u);
                const auto *w1p = (const uint16_t *)INK_KV_SCRATCH_ADDR;
                const float *sp = rnn_state + u * INK_MTP_RANK;
                for (uint32_t t = 0u; t < 16u; ++t) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        xa[(t * 8u + u) * 16u + k] = fast_f32_to_bf16(sp[t * 16u + k]);
                        xa[((16u + t) * 8u + u) * 16u + k] = w1p[t * 16u + k];
                    }
                }
            }
            FENCE();
        }
        sync_chip_then_root([&]() { noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, 32u * 8u * 32u); });

        // 6b. sp_out = [state, w1] @ rnn_w_sp^T (6 spb, K=512 = 32 tiles, BF16_T, rg = 1) -> Core 0!
        {
            const uint32_t s0 = strip_range_start(6u, sub, bw);
            const uint32_t sn = strip_range_count(6u, sub, bw);
            if (sn > 0u) {
                run_mvmul_mt_range(c.dram_noc0, mc.rnn_w_sp_dram, s0, s0 + sn, 32u, 512u * 32u, INK_WFMT_BF16_T, 1u);
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t g_s = (s0 + i) * 8u + bank;
                    noc0_write_nb(c.core0_noc0, INK_LOCAL_OUT_ADDR + 0x10000u + g_s * 512u,
                                  INK_LOCAL_OUT_ADDR + i * 512u, 512u);
                }
                noc0_wait_writes();
            }
        }
        // 6c. Core 0 adds ctx_h + ctx_f + rnn_bias + sp_out, updates RNN state, packs latent [16 tiles][8][16] & mcasts!
        sync_chip_then_root([&]() {
            const auto *sp_all = (const float *)(INK_LOCAL_OUT_ADDR + 0x10000u); // [48 strips][8][16]
            auto *lat_x = (uint16_t *)INK_X_ACT_ADDR;
            for (uint32_t i = 0u; i < 16u * 8u * 16u; ++i) lat_x[i] = 0u;
            // Read all 48 strips of ctx_h[u*steps+stp] in 4 bursts of 12 strips (vs 48 tiny reads), reuse kCtxFL1!
            auto *raw_buf = (float *)INK_KV_SCRATCH_ADDR; // <= 24 KiB
            const uint32_t sb_h = d_xpn * R_d_p * 64u;
            const uint32_t sb_h_f32 = sb_h >> 2;
            const auto *cf_all = (const float *)kCtxFL1;
            for (uint32_t g0 = 0u; g0 < 48u; g0 += 6u) {
                noc0_read_fast(c.dram_ch_noc0[0], d_ctxH + g0 * sb_h, INK_KV_SCRATCH_ADDR + 24576u, 6u * sb_h);
                const auto *ch_blk = (const float *)(INK_KV_SCRATCH_ADDR + 24576u);
                for (uint32_t gi = 0u; gi < 6u; ++gi) {
                    const uint32_t g_s = g0 + gi;
                    const float *ch = ch_blk + gi * sb_h_f32;
                    const float *cf = cf_all + g_s * 128u;
                    const float *sp = sp_all + g_s * 128u;
                    const float *rb = rnn_bias_all + g_s * 16u;
                    for (uint32_t u = 0u; u < U; ++u) {
                        const uint32_t r_d = u * steps + stp;
                        float *dst = raw_buf + u * 768u + g_s * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            dst[k] = bf16_to_f32(fast_f32_to_bf16(rb[k] + ch[r_d * 16u + k] + cf[u * 16u + k] + sp[u * 16u + k]));
                        }
                    }
                }
            }
            for (uint32_t u = 0u; u < U; ++u) {
                const float *gr = raw_buf + u * 768u;
                const float *cr = gr + 256u;
                const float *orr = gr + 512u;
                float *st_u = rnn_state + u * 256u;
                for (uint32_t d = 0u; d < 256u; ++d) {
                    const float g = bf16_to_f32(fast_f32_to_bf16(fast_sigmoidf(gr[d])));
                    const float c_v = bf16_to_f32(fast_f32_to_bf16(fast_tanhf(cr[d])));
                    st_u[d] = bf16_to_f32(fast_f32_to_bf16(g * st_u[d] + (1.0f - g) * c_v));
                    const uint16_t lat_b = fast_f32_to_bf16(fast_tanhf(orr[d]));
                    lat_x[((d >> 4) * 8u + u) * 16u + (d & 15u)] = lat_b;
                }
            }
            FENCE();
            noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, 16u * 8u * 32u);
        });

        // 6d. Stream fold_w (1563 spb, K=256 = 16 tiles, BFP8, rg = 1) + 5-RISC parallel add fold_b + base -> argmax!
        const uint32_t t_f0 = wall_clock();
        constexpr uint32_t kFoldBestL1 = INK_KV_SCRATCH_ADDR + 40960u; // 5 * 64 B = 320 B
        auto *fb5 = (uint32_t *)kFoldBestL1;
        for (uint32_t rid = 0u; rid < 5u; ++rid)
            for (uint32_t u = 0u; u < U; ++u) { fb5[rid * 16u + u * 2u] = 0u; fb5[rid * 16u + u * 2u + 1u] = gl_rv::f32_bits(-1e30f); }
        const uint32_t stride_u16 = base_strip_bytes >> 1;

        for (uint32_t off = 0u; off < lsn; off += 16u) {
            const uint32_t cnt = (lsn - off < 16u) ? (lsn - off) : 16u;
            run_mvmul_mt_range(c.dram_noc0, mc.fold_w_dram, ls0 + off, ls0 + off + cnt,
                               16u, INK_MTP_RANK * 17u, INK_WFMT_BFP8, 1u);
            // Read fold_b [cnt][16] FP32 (<= 1 KiB) and base [cnt][base_strip_bytes] BF16 (<= 28 KiB)
            noc0_read_fast(c.dram_noc0, mc.fold_b_dram + (ls0 + off) * 64u, INK_KV_SCRATCH_ADDR, cnt * 64u);
            noc0_read_fast(c.dram_noc0, d_mtp_base + (ls0 + off) * base_strip_bytes,
                           INK_KV_SCRATCH_ADDR + 4096u, cnt * base_strip_bytes);
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_UNORM;
            m.num_rows = 12u;
            m.x_act_addr = INK_LOCAL_OUT_ADDR;
            m.w_base_l1 = INK_KV_SCRATCH_ADDR;
            m.vec_src0 = INK_KV_SCRATCH_ADDR + 4096u;
            m.out_base_l1 = kFoldBestL1;
            m.num_strips = cnt;
            m.num_sub = U | (steps << 8) | (stp << 16);
            m.k_tiles = stride_u16;
            m.vec_src1 = (ls0 + off) * 8u + bank;
            run_ink_cpu_par();
        }
        // Merge 5 RISCs' local best into loc[0..U-1]
        auto *loc = (uint32_t *)INK_KV_SCRATCH_ADDR;
        for (uint32_t u = 0u; u < U; ++u) {
            uint32_t bid = fb5[u * 2u]; float bv = gl_rv::bits_f32(fb5[u * 2u + 1u]);
            for (uint32_t rid = 1u; rid < 5u; ++rid) {
                const uint32_t sid = fb5[rid * 16u + u * 2u];
                const float sv = gl_rv::bits_f32(fb5[rid * 16u + u * 2u + 1u]);
                if (sv > bv) { bv = sv; bid = sid; }
            }
            loc[u * 2u] = bid; loc[u * 2u + 1u] = gl_rv::f32_bits(bv);
        }
        FENCE();
        const uint32_t pbytes = ((U * 8u) + 15u) & ~15u;
        if (sub > 0u) {
            noc0_write_nb(c.all_coords[bank], INK_REDUCE_BUF_ADDR + sub * 64u, INK_KV_SCRATCH_ADDR, pbytes);
            noc0_wait_writes();
        } else {
            copy_u32(INK_REDUCE_BUF_ADDR, INK_KV_SCRATCH_ADDR, pbytes >> 2);
        }
        sync_chip_bank_reduce(
            [&]() {
                auto *rb = (uint32_t *)INK_REDUCE_BUF_ADDR;
                for (uint32_t u = 0u; u < U; ++u) {
                    uint32_t bid = rb[u * 2u]; float bv = gl_rv::bits_f32(rb[u * 2u + 1u]);
                    for (uint32_t s = 1u; s < bw; ++s) {
                        const uint32_t sid = rb[s * 16u + u * 2u];
                        const float sv = gl_rv::bits_f32(rb[s * 16u + u * 2u + 1u]);
                        if (sv > bv) { bv = sv; bid = sid; }
                    }
                    rb[u * 2u] = bid; rb[u * 2u + 1u] = gl_rv::f32_bits(bv);
                }
                if (c.core_rank > 0u) {
                    FENCE();
                    noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + 4096u + bank * 64u, INK_REDUCE_BUF_ADDR, pbytes);
                    noc0_wait_writes();
                } else {
                    copy_u32(INK_REDUCE_BUF_ADDR + 4096u, INK_REDUCE_BUF_ADDR, pbytes >> 2);
                }
            },
            [&]() {
                const auto *rb = (const uint32_t *)(INK_REDUCE_BUF_ADDR + 4096u);
                for (uint32_t u = 0u; u < U; ++u) {
                    uint32_t bid = rb[u * 2u]; float bv = gl_rv::bits_f32(rb[u * 2u + 1u]);
                    for (uint32_t b = 1u; b < 8u; ++b) {
                        const uint32_t sid = rb[b * 16u + u * 2u];
                        const float sv = gl_rv::bits_f32(rb[b * 16u + u * 2u + 1u]);
                        if (sv > bv) { bv = sv; bid = sid; }
                    }
                    prev_tok[u] = bid;
                    desc.drafts[u][stp] = bid;
                }
            });
        cyc_fold += wall_clock() - t_f0;
    }

    if (c.core_rank == 0u) {
        memcpy((void *)INK_KV_SCRATCH_ADDR, &desc, sizeof(InkMtpDesc));
        FENCE();
        noc1_write_sync(c.dram_ch_noc1[0], c.scratch_dram_addr + INK_DSCR_MTP_DESC,
                        INK_KV_SCRATCH_ADDR, sizeof(InkMtpDesc), 0u);
        cmd.cycles_total = wall_clock() - cyc0;
        cmd.cycles_attn = cyc_attn;
        cmd.cycles_moe_gu = cyc_qkv_wo;
        cmd.cycles_moe_dn = cyc_mlp;
        cmd.cycles_glue = cyc_base;
        cmd.cycles_lmh = cyc_fold;
        cmd.status = 0u;
    }
}

} // namespace
