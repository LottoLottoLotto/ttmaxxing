// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Batched decode M=1..32 (Q4_CMD_DECODE_STEP_B32) using MVMUL_MT and L1-resident kPfXHc.
// Included inside the anonymous namespace of brisc_q4_dec.cpp right after q4_prefill_impl.h.
#pragma once

// Persistent across all 40 layers (100% disjoint from MVMUL_MT ring, pf_run_hc, pf_run_router_and_shared):
constexpr uint32_t kB32DescL1 = Q4_X_HC_SHARD_ADDR; // 16 KiB (0x029000..0x02D000): Q4B32Desc (8,960 B)

// Balanced o_proj ([2048, 4096], 16 spb, BFP8/BFP4) using MVMUL_MT + 2-helper split-K for ds=15 -> pf_inject_hc!
[[gnu::noinline, gnu::optimize("Os")]] static void b32_run_o_proj_balanced(uint32_t mix_out_dram, uint32_t mix_out_fmt,
                                                                           uint32_t M, uint32_t rg) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t R = rg * 8u;
    const uint32_t x_tile_b = rg * 256u;
    const uint32_t s_bytes = R * 64u; // <= 2,048 B
    const uint32_t out_sb = Q4_GDN_OUT_DIM * wfmt_mul(mix_out_fmt);
    uint32_t os0 = 0u, os1 = 0u;
    my_bank_range(Q4_DIM_SPB, os0, os1);
    if (c.bank_workers != 15u) {
        run_mvmul_mt_range(c.dram_noc0, mix_out_dram, os0, os1, Q4_GDN_OUT_DIM >> 4, out_sb,
                           mix_out_fmt, rg);
        pf_inject_hc(M, R);
        return;
    }
    constexpr uint32_t kHelpBuf  = Q4_X_ACT_ADDR + 0x40000u;   // 2 * 2 KiB = 4 KiB on bank_sub==14
    constexpr uint32_t kHelpFlag = Q4_SYNC_ARR_ADDR + 0x0640u; // 2 * 16 B on bank_sub==14
    const uint32_t kHalfB        = 128u * wfmt_tb(mix_out_fmt);
    const uint32_t lep_o = ++g_local_ep;
    const uint32_t my_os1 = (c.bank_sub == 14u) ? (os0 + 1u) : os1;
    run_mvmul_mt_range(c.dram_noc0, mix_out_dram, os0, my_os1, Q4_GDN_OUT_DIM >> 4, out_sb,
                       mix_out_fmt, rg);
    if (c.bank_sub < 2u) {
        const uint32_t ch = c.bank_sub;
        const uint32_t ds15_dram = mix_out_dram + 15u * out_sb + ch * kHalfB;
        run_mvmul_mt_range(c.dram_noc0, ds15_dram, 0u, 1u, 128u, kHalfB, mix_out_fmt, rg,
                           Q4_X_ACT_ADDR + ch * 128u * x_tile_b, Q4_LOCAL_OUT_ADDR + s_bytes);
        const uint32_t tgt14 = c.all_coords[14u * 8u + bank];
        noc0_write_sync(tgt14, kHelpBuf + ch * s_bytes, Q4_LOCAL_OUT_ADDR + s_bytes, s_bytes);
        auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
        fl[0] = lep_o; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
        FENCE();
        noc0_write_sync(tgt14, kHelpFlag + ch * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
    } else if (c.bank_sub == 14u) {
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            volatile uint32_t *arr = (volatile uint32_t *)(kHelpFlag + ch * 16u);
            while (*arr < lep_o) { FENCE(); }
        }
        const auto *p0 = (const float *)(kHelpBuf + 0u * s_bytes);
        const auto *p1 = (const float *)(kHelpBuf + 1u * s_bytes);
        auto *dst1 = (float *)(Q4_LOCAL_OUT_ADDR + s_bytes);
        for (uint32_t i = 0u; i < M * 16u; ++i) dst1[i] = p0[i] + p1[i];
    }
    pf_inject_hc(M, R);
}

[[gnu::noinline, gnu::optimize("O2")]] static void b32_gdn_conv_strip(const float *lo_f, const float *cw_all,
                                                                      float *hist_all, float *co_all,
                                                                      uint32_t n_qkv, uint32_t M, uint32_t R) {
    for (uint32_t i = 0u; i < n_qkv; ++i) {
        const float *cw = cw_all + i * 64u;
        float *co_i = co_all + i * M * 16u;
        const float *lo_i = lo_f + i * R * 16u;
        for (uint32_t r = 0u; r < M; ++r) {
            float *hb = hist_all + (r * n_qkv + i) * 48u;
            const float *cur = lo_i + r * 16u;
            float *co = co_i + r * 16u;
            for (uint32_t k = 0u; k < 16u; k += 4u) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint32_t ku = k + u;
                    const float *wk = cw + ku * 4u;
                    const float h0 = hb[0u * 16u + ku], h1 = hb[1u * 16u + ku], h2 = hb[2u * 16u + ku];
                    const float c3 = cur[ku];
                    co[ku] = (wk[0] * h0 + wk[1] * h1) + (wk[2] * h2 + wk[3] * c3);
                    hb[0u * 16u + ku] = h1; hb[1u * 16u + ku] = h2; hb[2u * 16u + ku] = c3;
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void b32_gdn_prep_row(uint32_t q_base, uint32_t k_base, uint32_t v_base,
                                                                    const float *ab, uint32_t vh, float nea, float dtb,
                                                                    uint32_t M, uint32_t r_idx, uint32_t n_vb,
                                                                    uint32_t kq_l1, uint32_t vr_l1,
                                                                    uint32_t &dec_bits, uint32_t &bet_bits) {
    const uint32_t st_f = M * 16u;
    const auto *q_all = (const float *)q_base + r_idx * 16u;
    const auto *k_all = (const float *)k_base + r_idx * 16u;
    const auto *v_all = (const float *)v_base + r_idx * 16u;
    float sq0 = 0.0f, sq1 = 0.0f, sk0 = 0.0f, sk1 = 0.0f;
    for (uint32_t kg = 0u; kg < 8u; ++kg) {
        const float *qs = q_all + kg * st_f;
        const float *ks = k_all + kg * st_f;
        for (uint32_t c0 = 0u; c0 < 16u; c0 += 2u) {
            sq0 += qs[c0] * qs[c0]; sq1 += qs[c0 + 1u] * qs[c0 + 1u];
            sk0 += ks[c0] * ks[c0]; sk1 += ks[c0 + 1u] * ks[c0 + 1u];
        }
    }
    const float iq = gl_rv::fast_rsqrt((sq0 + sq1) + kRmsEps) * kInvSqrt128;
    const float ik = gl_rv::fast_rsqrt((sk0 + sk1) + kRmsEps);
    auto *k_rep = (float *)kq_l1;
    auto *q_rep = (float *)(kq_l1 + 2048u);
    for (uint32_t kg = 0u; kg < 8u; ++kg) {
        float *kb = k_rep + kg * 64u;
        float *qb = q_rep + kg * 64u;
        const float *ks = k_all + kg * st_f;
        const float *qs = q_all + kg * st_f;
        for (uint32_t c0 = 0u; c0 < 16u; ++c0) {
            const float kv = ks[c0] * ik, qv = qs[c0] * iq;
            kb[0u + c0] = kv; kb[16u + c0] = kv; kb[32u + c0] = kv; kb[48u + c0] = kv;
            qb[0u + c0] = qv; qb[16u + c0] = qv; qb[32u + c0] = qv; qb[48u + c0] = qv;
        }
    }
    auto *v_rep = (float *)vr_l1;
    for (uint32_t vb = 0u; vb < n_vb; ++vb) {
        const uint32_t vs_st = vb >> 2;
        const uint32_t vs_lo = (vb & 3u) * 4u;
        const float *vs_p = v_all + vs_st * st_f + vs_lo;
        float *vb_p = v_rep + vb * 64u;
        for (uint32_t rw = 0u; rw < 4u; ++rw) {
            const float vv = vs_p[rw];
            float *rp = vb_p + rw * 16u;
            for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                rp[c0 + 0u] = vv; rp[c0 + 1u] = vv; rp[c0 + 2u] = vv; rp[c0 + 3u] = vv;
            }
        }
    }
    bet_bits = gl_rv::f32_bits(gl_rv::fast_sigmoid(ab[r_idx * 64u + 32u + vh]));
    dec_bits = gl_rv::f32_bits(gl_rv::fast_expf(nea * fast_softplus(ab[r_idx * 64u + vh] + dtb)));
}

[[gnu::noinline, gnu::optimize("O2")]] static void b32_gdn_norm_strip(const float *out_h, const float *gdn_norm,
                                                                      float *oh_st, uint32_t M,
                                                                      uint32_t r_s, uint32_t nr) {
    for (uint32_t lr = 0u; lr < nr; ++lr) {
        const uint32_t rr = r_s + lr;
        const float *s0 = out_h + rr * 48u;
        const float *s1 = out_h + 48u * M + rr * 48u;
        const float *s2 = out_h + 96u * M + rr * 32u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t d = 0u; d < 48u; d += 4u) {
            a0 += s0[d + 0u] * s0[d + 0u] + s1[d + 0u] * s1[d + 0u];
            a1 += s0[d + 1u] * s0[d + 1u] + s1[d + 1u] * s1[d + 1u];
            a2 += s0[d + 2u] * s0[d + 2u] + s1[d + 2u] * s1[d + 2u];
            a3 += s0[d + 3u] * s0[d + 3u] + s1[d + 3u] * s1[d + 3u];
        }
        for (uint32_t d = 0u; d < 32u; d += 4u) {
            a0 += s2[d + 0u] * s2[d + 0u]; a1 += s2[d + 1u] * s2[d + 1u];
            a2 += s2[d + 2u] * s2[d + 2u]; a3 += s2[d + 3u] * s2[d + 3u];
        }
        const float ir = gl_rv::fast_rsqrt(((a0 + a1) + (a2 + a3)) * kInv128 + kRmsEps);
        for (uint32_t t = 0u; t < 3u; ++t) {
            float *d0 = oh_st + (t * nr + lr) * 16u;
            float *d1 = oh_st + ((t + 3u) * nr + lr) * 16u;
            const float *p0 = s0 + t * 16u, *n0 = gdn_norm + t * 16u;
            const float *p1 = s1 + t * 16u, *n1 = gdn_norm + 48u + t * 16u;
            for (uint32_t k = 0u; k < 16u; k += 4u) {
                d0[k + 0u] = p0[k + 0u] * ir * n0[k + 0u]; d0[k + 1u] = p0[k + 1u] * ir * n0[k + 1u];
                d0[k + 2u] = p0[k + 2u] * ir * n0[k + 2u]; d0[k + 3u] = p0[k + 3u] * ir * n0[k + 3u];
                d1[k + 0u] = p1[k + 0u] * ir * n1[k + 0u]; d1[k + 1u] = p1[k + 1u] * ir * n1[k + 1u];
                d1[k + 2u] = p1[k + 2u] * ir * n1[k + 2u]; d1[k + 3u] = p1[k + 3u] * ir * n1[k + 3u];
            }
        }
        for (uint32_t t = 0u; t < 2u; ++t) {
            float *d2 = oh_st + ((t + 6u) * nr + lr) * 16u;
            const float *p2 = s2 + t * 16u, *n2 = gdn_norm + 96u + t * 16u;
            for (uint32_t k = 0u; k < 16u; k += 4u) {
                d2[k + 0u] = p2[k + 0u] * ir * n2[k + 0u]; d2[k + 1u] = p2[k + 1u] * ir * n2[k + 1u];
                d2[k + 2u] = p2[k + 2u] * ir * n2[k + 2u]; d2[k + 3u] = p2[k + 3u] * ir * n2[k + 3u];
            }
        }
    }
}

// Batched GDN layer for M <= 32 independent slots (100% bit-exact FP32 Q4_WCMD_GDN_SFPU + contiguous strip scatter!)
[[gnu::noinline, gnu::optimize("Os")]] static void b32_run_gdn(const volatile Q4LayerDesc &L, uint32_t M, uint32_t rg) {
    const volatile Q4DecCfg &c = cfg_ro();
    const auto *desc = (const Q4B32Desc *)kB32DescL1;
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t R = rg * 8u;
    const uint32_t x_tile_b = rg * 256u;
    const uint32_t s_bytes = R * 64u;
    const uint32_t strip_b = M * 64u; // <= 2,048 B contiguous per strip!
    const bool verify_rb = ((cmd_rw().flags & 16u) != 0u);

    // Disjoint L1 buffers in Q4_W_RING_ADDR + 0x48000..0x73000 (< kPfXHc 0x99000!)
    constexpr uint32_t kB32GdnQ   = Q4_W_RING_ADDR + 0x48000u; // 16 KiB: [8][M][16] FP32
    constexpr uint32_t kB32GdnK   = Q4_W_RING_ADDR + 0x4C000u; // 16 KiB: [8][M][16] FP32
    constexpr uint32_t kB32GdnV   = Q4_W_RING_ADDR + 0x50000u; //  6 KiB: [3][M][16] FP32
    constexpr uint32_t kB32GdnZ   = Q4_W_RING_ADDR + 0x52000u; //  8 KiB: [8][nr][16] FP32 (vs=0,1)
    constexpr uint32_t kB32GdnAb  = Q4_W_RING_ADDR + 0x56000u; //  8 KiB: [M][64] FP32
    constexpr uint32_t kB32AbPart = Q4_W_RING_ADDR + 0x58000u; // 32 KiB: 16 * 2 KiB on Core 0
    constexpr uint32_t kB32GdnOut = Q4_W_RING_ADDR + 0x60000u; // 16 KiB: 3 slices ([M][48], [M][48], [M][32])
    constexpr uint32_t kB32GdnCo  = Q4_W_RING_ADDR + 0x64000u; // 16 KiB: [n_qkv][M][16] FP32
    constexpr uint32_t kB32GdnH   = Q4_W_RING_ADDR + 0x68000u; // 48 KiB: [M][n_qkv][48] FP32 (ends +0x72800)

    // 1. Merged qkvz [12288, 2048] (96 spb, BFP8/BFP4) via MVMUL_MT
    const uint32_t tg0 = wall_clock();
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(Q4_GDN_QKVZ_SPB, s0, s1);
    run_mvmul_mt_range(c.dram_noc0, L.mix_proj_dram, s0, s1, Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.mix_proj_fmt), L.mix_proj_fmt, rg);

    // 2a. Per-slot causal conv1d (-O2 strip-major) + SFPU SiLU + CONTIGUOUS L1-to-L1 scatter (32x fewer NOC writes!)
    const uint32_t qkv_s1 = (s1 < 64u) ? s1 : 64u;
    const uint32_t n_qkv = (s0 < qkv_s1) ? (qkv_s1 - s0) : 0u;
    const auto *lo_f = (const float *)Q4_LOCAL_OUT_ADDR;
    if (n_qkv > 0u) {
        auto *cw_all   = (float *)Q4_AUX_L1_ADDR;
        auto *hist_all = (float *)kB32GdnH;
        auto *co_all   = (float *)kB32GdnCo;
        const uint32_t row_hb = n_qkv * 192u;
        uint32_t rd_c = PHYS_RD32(kNoc0RdResp);
        noc0_read_chunked(c.dram_noc0, L.mix_aux1_dram + s0 * 256u, Q4_AUX_L1_ADDR, n_qkv * 256u, 8u, bank & 3u, rd_c);
        for (uint32_t r = 0u; r < M; ++r) {
            if (!verify_rb || r == 0u || desc->slot_id[r] != desc->slot_id[r - 1u]) {
                const uint32_t slot = desc->slot_id[r];
                const uint32_t c_base =
                    c.gdn_conv_base + slot * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
                noc0_read_chunked(c.dram_noc0, c_base, kB32GdnH + r * row_hb, row_hb, 8u, bank & 3u, rd_c);
            }
        }
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_c) < 0) {}
        while (!noc_id_idle(kNoc0, 8u)) {}
        FENCE();

        if (!verify_rb) {
            b32_gdn_conv_strip(lo_f, cw_all, hist_all, co_all, n_qkv, M, R);
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                if (r > 0u && desc->slot_id[r] == desc->slot_id[r - 1u]) {
                    copy_u32(kB32GdnH + r * row_hb, kB32GdnH + (r - 1u) * row_hb, row_hb >> 2);
                }
                float *hb_r = hist_all + r * n_qkv * 48u;
                for (uint32_t i = 0u; i < n_qkv; ++i) {
                    const float *cw = cw_all + i * 64u;
                    float *hb = hb_r + i * 48u;
                    const float *cur = lo_f + (i * R + r) * 16u;
                    float *co = co_all + (i * M + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float *wk = cw + k * 4u;
                        const float c3 = cur[k];
                        co[k] = (wk[0] * hb[k] + wk[1] * hb[16u + k]) + (wk[2] * hb[32u + k] + wk[3] * c3);
                        hb[k] = hb[16u + k]; hb[16u + k] = hb[32u + k]; hb[32u + k] = c3;
                    }
                }
            }
        }
        uint32_t wr_h = PHYS_RD32(kNoc1WrAck);
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t c_base = verify_rb
                ? (c.gdn_rb_conv_base + r * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u)
                : (c.gdn_conv_base + desc->slot_id[r] * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u);
            noc1_write_nb(c.dram_noc1, c_base, kB32GdnH + r * row_hb, row_hb, wr_h, bank & 3u);
        }
        const uint32_t tot_c = M * n_qkv;
        const uint32_t n_cblk = (tot_c + 3u) >> 2;
        for (uint32_t z = tot_c * 16u; z < n_cblk * 64u; ++z) co_all[z] = 0.0f;
        FENCE();
        run_sfpu_sigmul(kB32GdnCo, kB32GdnCo, kB32GdnCo, n_cblk);
        noc1_wait_writes(wr_h);

        for (uint32_t i = 0u; i < n_qkv; ++i) {
            const uint32_t g = (s0 + i) * 8u + bank;
            const uint32_t src_l1 = kB32GdnCo + i * strip_b;
            if (g < 256u) {
                const bool is_k = (g >= 128u);
                const uint32_t kh = (g & 127u) >> 3;
                const uint32_t dst_addr = (is_k ? kB32GdnK : kB32GdnQ) + (g & 7u) * strip_b;
                for (uint32_t p = 0u; p < 2u; ++p) {
                    const uint32_t vh = (kh << 1) | p;
                    const uint32_t b_dst = vh >> 2;
                    const uint32_t lh = vh & 3u;
                    for (uint32_t vs = 0u; vs < 3u; ++vs) {
                        noc0_write_nb(c.all_coords[(lh * 3u + vs) * 8u + b_dst], dst_addr, src_l1, strip_b);
                    }
                }
            } else {
                const uint32_t vg = g - 256u;
                const uint32_t vh = vg >> 3;
                const uint32_t d0 = (vg & 7u) * 16u;
                const uint32_t vs = (d0 < 48u) ? 0u : ((d0 < 96u) ? 1u : 2u);
                const uint32_t vs_st = (d0 - ((vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u))) >> 4;
                noc0_write_nb(c.all_coords[((vh & 3u) * 3u + vs) * 8u + (vh >> 2)],
                              kB32GdnV + vs_st * strip_b, src_l1, strip_b);
            }
        }
    }
    const uint32_t r_mid = (M > 1u) ? ((M + 1u) >> 1) : 1u;
    const uint32_t nr0_b = r_mid * 64u;
    const uint32_t nr1_b = (M - r_mid) * 64u;
    for (uint32_t s = (s0 > 64u ? s0 : 64u); s < s1; ++s) {
        const uint32_t i = s - s0;
        const uint32_t zg = (s * 8u + bank) - 512u;
        const uint32_t vh = zg >> 3;
        const uint32_t z_st = zg & 7u;
        const uint32_t base_rank = ((vh & 3u) * 3u) * 8u + (vh >> 2);
        noc0_write_nb(c.all_coords[base_rank], kB32GdnZ + z_st * nr0_b,
                      Q4_LOCAL_OUT_ADDR + (i * R) * 64u, nr0_b);
        if (nr1_b > 0u) {
            noc0_write_nb(c.all_coords[base_rank + 8u], kB32GdnZ + z_st * nr1_b,
                          Q4_LOCAL_OUT_ADDR + (i * R + r_mid) * 64u, nr1_b);
        }
    }
    noc0_wait_writes();

    // 2b. Overlapped 16-core split-K BF16 ab on z-only cores (bank < 4, bank_sub 11..14)
    if (bank < 4u && c.bank_sub >= 11u && c.bank_sub < 15u) {
        const uint32_t kc = c.bank_sub - 11u;
        constexpr uint32_t kAbCh = 32u * 512u;
        run_mvmul_mt_range(c.dram_noc0, L.mix_aux0_dram + kc * kAbCh, 0u, 1u, 32u, kAbCh,
                           Q4_WFMT_BF16_T, rg, Q4_X_ACT_ADDR + kc * 32u * x_tile_b);
        noc0_write_sync(c.core0_noc0, kB32AbPart + (bank * 4u + kc) * s_bytes, Q4_LOCAL_OUT_ADDR, s_bytes);
    }
    sync_chip_then_root([&]() {
        const auto *abp = (const float *)kB32AbPart;
        auto *ab = (float *)kB32GdnAb;
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                const float *p0 = abp + ((st * 4u + 0u) * R + r) * 16u;
                const float *p1 = abp + ((st * 4u + 1u) * R + r) * 16u;
                const float *p2 = abp + ((st * 4u + 2u) * R + r) * 16u;
                const float *p3 = abp + ((st * 4u + 3u) * R + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    ab[r * 64u + st * 16u + k] = (p0[k] + p1[k]) + (p2[k] + p3[k]);
                }
            }
        }
        FENCE();
        noc0_mcast_all(kB32GdnAb, kB32GdnAb, M * 256u);
    });
    const uint32_t tg1 = wall_clock();
    if (rank == 0u) g_sub_cyc[5] += (tg1 - tg0);

    // 3. Exact IEEE FP32 Delta Recurrence on 96 cores via 3-slot pipelined Q4_WCMD_GDN_SFPU + -O2 prep_row!
    if (c.bank_sub < 12u) {
        const uint32_t lh = c.bank_sub / 3u;
        const uint32_t vs = c.bank_sub % 3u;
        const uint32_t vh = bank * 4u + lh;
        const uint32_t v0 = (vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u);
        const uint32_t vn = (vs == 2u) ? 32u : 48u;
        const uint32_t n_vb = vn >> 2;

        noc0_read_fast(c.dram_noc0, L.mix_aux2_dram, Q4_AUX_L1_ADDR + 0x0000u, 768u);
        const float nea = ((const float *)(Q4_AUX_L1_ADDR + 0x0000u))[vh];
        const float dtb = ((const float *)(Q4_AUX_L1_ADDR + 0x0080u))[vh];
        auto *out_slice = (float *)(kB32GdnOut + v0 * M * 4u);
        constexpr uint32_t kKqRep0 = Q4_W_RING_ADDR + 0x12000u;
        constexpr uint32_t kKqRep1 = Q4_W_RING_ADDR + 0x13000u;
        constexpr uint32_t kVRep0  = Q4_W_RING_ADDR + 0x14000u;
        constexpr uint32_t kVRep1  = Q4_W_RING_ADDR + 0x14C00u;
        const auto *ab = (const float *)kB32GdnAb;
        const uint32_t tot_sb = vn * 512u;

        auto s_dram_for = [&](uint32_t row_idx) -> uint32_t {
            const uint32_t sl = desc->slot_id[row_idx];
            return c.gdn_state_base + sl * c.gdn_slot_stride +
                   L.sub_idx * Q4_GDN_LAYER_STATE_BANK + lh * Q4_GDN_HEAD_STATE_BYTES + v0 * 512u;
        };
        auto rb_dram_for = [&](uint32_t row_idx) -> uint32_t {
            return c.gdn_rb_state_base + row_idx * c.gdn_slot_stride +
                   L.sub_idx * Q4_GDN_LAYER_STATE_BANK + lh * Q4_GDN_HEAD_STATE_BYTES + v0 * 512u;
        };

        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        uint32_t wr_target[3]{};
        bool wr_pending[3]{false, false, false};
        noc0_read_chunked(c.dram_noc0, s_dram_for(0u), Q4_W_RING_ADDR, tot_sb, 5u, bank & 3u, rd_issued);
        uint32_t dec_bits[2]{}, bet_bits[2]{};
        b32_gdn_prep_row(kB32GdnQ, kB32GdnK, kB32GdnV, ab, vh, nea, dtb, M, 0u, n_vb,
                         kKqRep0, kVRep0, dec_bits[0], bet_bits[0]);

        uint32_t in_slot = 0u;
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t in_s_l1 = Q4_W_RING_ADDR + in_slot * 0x6000u;
            const uint32_t pp = r & 1u;
            const uint32_t cur_kq = pp ? kKqRep1 : kKqRep0;
            const uint32_t cur_vr = pp ? kVRep1  : kVRep0;
            const bool same_prev = verify_rb && (r > 0u) && (desc->slot_id[r] == desc->slot_id[r - 1u]);
            const bool same_next = verify_rb && (r + 1u < M) && (desc->slot_id[r + 1u] == desc->slot_id[r]);
            const uint32_t out_slot = verify_rb ? ((in_slot + 1u) % 3u) : in_slot;
            const uint32_t out_s_l1 = Q4_W_RING_ADDR + out_slot * 0x6000u;
            const uint32_t nxt_in_slot = same_next ? out_slot : ((out_slot + 1u) % 3u);

            if (!same_prev) {
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while (!noc_id_idle(kNoc0, 5u + in_slot)) {}
                FENCE();
            }
            if (verify_rb && wr_pending[out_slot]) {
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_target[out_slot]) < 0) {}
                wr_pending[out_slot] = false;
            }

            if (r + 1u < M && !same_next) {
                if (wr_pending[nxt_in_slot]) {
                    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_target[nxt_in_slot]) < 0) {}
                    wr_pending[nxt_in_slot] = false;
                }
                noc0_read_chunked(c.dram_noc0, s_dram_for(r + 1u), Q4_W_RING_ADDR + nxt_in_slot * 0x6000u,
                                  tot_sb, 5u + nxt_in_slot, bank & 3u, rd_issued);
            }

            volatile Q4Mailbox &m = mb();
            m.cmd = Q4_WCMD_GDN_SFPU;
            m.num_strips = n_vb;
            m.num_sub = 1u;
            m.x_act_addr = cur_kq;
            m.w_base_l1 = in_s_l1;
            m.out_base_l1 = cur_vr;
            m.vec_src0 = dec_bits[pp];
            m.vec_src1 = bet_bits[pp];
            m.vec_out = verify_rb ? out_s_l1 : 0u;
            FENCE();
            const uint32_t seq = ++g_worker_seq;
            m.go = seq;
            FENCE();

            if (r + 1u < M) {
                const uint32_t npp = pp ^ 1u;
                b32_gdn_prep_row(kB32GdnQ, kB32GdnK, kB32GdnV, ab, vh, nea, dtb, M, r + 1u, n_vb,
                                 npp ? kKqRep1 : kKqRep0, npp ? kVRep1 : kVRep0, dec_bits[npp], bet_bits[npp]);
            }
            for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
                while (m.done[wrk] != seq) { FENCE(); }
            }
            g_mvmul_cfg_key = 0xFFFFFFFFu;
            FENCE();

            constexpr uint32_t kMaxCh = 16384u;
            const uint32_t s_dram = verify_rb ? rb_dram_for(r) : s_dram_for(r);
            for (uint32_t off = 0u; off < tot_sb; off += kMaxCh) {
                const uint32_t ch = (tot_sb - off > kMaxCh) ? kMaxCh : (tot_sb - off);
                noc1_write_nb(c.dram_noc1, s_dram + off, out_s_l1 + off, ch, wr_issued, bank & 3u);
            }
            wr_target[out_slot] = wr_issued;
            wr_pending[out_slot] = true;
            in_slot = nxt_in_slot;

            const auto *v_rep = (const float *)cur_vr;
            float *o_dst = out_slice + r * vn;
            for (uint32_t vb = 0u; vb < n_vb; ++vb) {
                const float *vb_p = v_rep + vb * 64u;
                o_dst[vb * 4u + 0u] = vb_p[0u];
                o_dst[vb * 4u + 1u] = vb_p[16u];
                o_dst[vb * 4u + 2u] = vb_p[32u];
                o_dst[vb * 4u + 3u] = vb_p[48u];
            }
        }
        noc1_wait_writes(wr_issued);

        const uint32_t ldr0_coord = c.all_coords[rank - vs * 8u];
        const uint32_t ldr1_coord = c.all_coords[rank - vs * 8u + 8u];
        const uint32_t sl_l1 = kB32GdnOut + v0 * M * 4u;
        if (vs != 0u) {
            noc0_write_nb(ldr0_coord, sl_l1, sl_l1, r_mid * vn * 4u);
        }
        if (M > 1u && vs != 1u) {
            const uint32_t hi_l1 = sl_l1 + r_mid * vn * 4u;
            noc0_write_nb(ldr1_coord, hi_l1, hi_l1, (M - r_mid) * vn * 4u);
        }
        noc0_wait_writes();
    }
    sync_chip();
    const uint32_t tg2 = wall_clock();
    if (rank == 0u) g_sub_cyc[6] += (tg2 - tg1);

    // 4. 2x Parallel -O2 Strip-Major Head Norm + SFPU mode 9 (sigmul -> HW RNE BF16!) -> Q4_X_ACT_ADDR
    if (c.bank_sub < 12u) {
        const uint32_t vs = c.bank_sub % 3u;
        if (vs == 0u || (M > 1u && vs == 1u)) {
            const uint32_t lh = c.bank_sub / 3u;
            const uint32_t vh = bank * 4u + lh;
            const uint32_t r_s = (vs == 0u) ? 0u : r_mid;
            const uint32_t r_e = (vs == 0u) ? r_mid : M;
            const uint32_t nr = r_e - r_s;
            b32_gdn_norm_strip((const float *)kB32GdnOut, (const float *)(Q4_AUX_L1_ADDR + 0x0100u),
                               (float *)(Q4_W_RING_ADDR + 0x2000u), M, r_s, nr);
            FENCE();
            run_sfpu_sigmul(kB32GdnZ, Q4_W_RING_ADDR + 0x2000u, Q4_W_RING_ADDR, nr * 2u, 9u);
            const bool need_pad = ((vs == 1u || M == 1u) && M < R);
            if (need_pad) {
                auto *z32 = (uint32_t *)(Q4_W_RING_ADDR + 0x1800u);
                for (uint32_t k = 0u; k < (R - M) * 8u; ++k) z32[k] = 0u;
                FENCE();
            }
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t dst_t = Q4_X_ACT_ADDR + (vh * 8u + t) * x_tile_b;
                noc0_write_nb(c.core0_noc0, dst_t + r_s * 32u, Q4_W_RING_ADDR + t * nr * 32u, nr * 32u);
                if (need_pad) {
                    noc0_write_nb(c.core0_noc0, dst_t + M * 32u, Q4_W_RING_ADDR + 0x1800u, (R - M) * 32u);
                }
            }
            noc0_wait_writes();
        }
    }
    sync_chip_then_root([&]() {
        noc0_mcast_all(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, 256u * x_tile_b);
    });
    const uint32_t tg3 = wall_clock();
    if (rank == 0u) g_sub_cyc[7] += (tg3 - tg2);

    // 5. Balanced gdn.out via MVMUL_MT -> pf_inject_hc!
    b32_run_o_proj_balanced(L.mix_out_dram, L.mix_out_fmt, M, rg);
    if (rank == 0u) g_sub_cyc[8] += (wall_clock() - tg3);
}

// Batched Full Attention for M <= 32 independent slots (Tensix FPU Q@K^T + P@V, 100% bit-exact to B=1!)
[[gnu::noinline, gnu::optimize("Os")]] static void b32_run_fa(const volatile Q4LayerDesc &L, uint32_t M, uint32_t rg) {
    const volatile Q4DecCfg &c = cfg_ro();
    const auto *desc = (const Q4B32Desc *)kB32DescL1;
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t R = rg * 8u;
    const uint32_t x_tile_b = rg * 256u;

    // Disjoint L1 buffers in Q4_W_RING_ADDR + 0x48000..0x60000 (< kPfXHc 0x99000!)
    constexpr uint32_t kB32FaQ        = Q4_W_RING_ADDR + 0x48000u; // 16 KiB: [<=16][256] FP32 (ranks 0..15 & 32..47)
    constexpr uint32_t kB32FaGate     = Q4_W_RING_ADDR + 0x4C000u; // 16 KiB: [<=16][256] FP32 (ranks 0..15 & 32..47)
    constexpr uint32_t kB32FaK        = Q4_W_RING_ADDR + 0x50000u; // 32 KiB: [<=32][256] FP32 (Step 2)
    constexpr uint32_t kB32FaV        = Q4_W_RING_ADDR + 0x58000u; // 32 KiB: [<=32][256] FP32 (Step 2)
    constexpr uint32_t kB32FaSplitBuf = Q4_W_RING_ADDR + 0x50000u; // 64 KiB: reuses K+V in Step 3!
    constexpr uint32_t kB32FaQGather  = Q4_X_ACT_ADDR  + 0x00000u; // <= 256 KiB: [M][2 hk][16][8][16] BF16
    constexpr uint32_t kB32FaP        = Q4_X_ACT_ADDR  + 0x40000u; // 1 KiB: [4][8][16] BF16

    const uint32_t tf0 = wall_clock();
    bool par_kv = (M > 1u);
    uint32_t slot_mask = 0u;
    for (uint32_t r = 0u; r < M; ++r) {
        if ((desc->pos[r] & 63u) == 0u) par_kv = false;
        const uint32_t sl = desc->slot_id[r];
        if (sl >= 32u || ((slot_mask >> sl) & 1u)) par_kv = false;
        else slot_mask |= (1u << sl);
    }
    const uint32_t r_mid = (M > 1u) ? ((M + 1u) >> 1) : 1u;

    // 1. Merged qkvg (72 spb, BFP8/BFP4) via MVMUL_MT -> L1-to-L1 scatter!
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(72u, s0, s1);
    run_mvmul_mt_range(c.dram_noc0, L.mix_proj_dram, s0, s1, Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.mix_proj_fmt), L.mix_proj_fmt, rg);
    for (uint32_t i = 0u; i < (s1 - s0); ++i) {
        const uint32_t g = (s0 + i) * 8u + bank;
        const uint32_t off_in_h = (g & 15u) * 64u;
        if (g < 512u) {
            const bool is_gate = (g >= 256u);
            const uint32_t qh = is_gate ? ((g - 256u) >> 4) : (g >> 4);
            const uint32_t dst_b = is_gate ? kB32FaGate : kB32FaQ;
            const uint32_t c0 = c.all_coords[qh];
            const uint32_t c1 = c.all_coords[32u + qh];
            for (uint32_t r = 0u; r < M; ++r) {
                if (r < r_mid) {
                    noc0_write_nb(c0, dst_b + r * 1024u + off_in_h, Q4_LOCAL_OUT_ADDR + (i * R + r) * 64u, 64u);
                } else {
                    noc0_write_nb(c1, dst_b + (r - r_mid) * 1024u + off_in_h,
                                  Q4_LOCAL_OUT_ADDR + (i * R + r) * 64u, 64u);
                }
            }
        } else {
            const bool is_v = (g >= 544u);
            const uint32_t hk = is_v ? ((g - 544u) >> 4) : ((g - 512u) >> 4);
            const uint32_t dst_b = is_v ? kB32FaV : kB32FaK;
            if (par_kv) {
                for (uint32_t r = 0u; r < M; ++r) {
                    noc0_write_nb(c.all_coords[48u + hk * 32u + r], dst_b + off_in_h,
                                  Q4_LOCAL_OUT_ADDR + (i * R + r) * 64u, 64u);
                }
            } else {
                const uint32_t dst_c = c.all_coords[16u + hk];
                for (uint32_t r = 0u; r < M; ++r) {
                    noc0_write_nb(dst_c, dst_b + r * 1024u + off_in_h,
                                  Q4_LOCAL_OUT_ADDR + (i * R + r) * 64u, 64u);
                }
            }
        }
    }
    noc0_wait_writes();
    sync_chip();
    const uint32_t tf1 = wall_clock();
    if (rank == 0u) g_sub_cyc[9] += (tf1 - tf0);

    // 2. OVERLAPPED: 64-core parallel KV norm+RoPE+write (ranks 48..111) + 32-core Q norm+RoPE (ranks 0..15 & 32..47)!
    if (par_kv && rank >= 48u && rank < 112u) {
        const uint32_t rel = rank - 48u;
        const uint32_t hk = rel >> 5;
        const uint32_t r = rel & 31u;
        if (r < M) {
            auto *kn_w = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
            auto *pt   = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
            const uint32_t slot = desc->slot_id[r];
            const uint32_t pos = desc->pos[r];
            const uint32_t lb = pos >> 6;
            const uint32_t tok = pos & 63u;
            uint32_t rdi = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(ch0, L.mix_aux1_dram, Q4_AUX_L1_ADDR + 0x0000u, 1024u, 8u, bank & 3u, rdi);
            noc0_read_chunked(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * 2048u * 2u,
                              Q4_AUX_L1_ADDR + 0x1000u, ((lb + 1u) * 2u + 15u) & ~15u, 8u, bank & 3u, rdi);
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
            while (!noc_id_idle(kNoc0, 8u)) {}
            FENCE();

            const uint32_t phys_blk = pt[lb];
            const uint32_t blk_base = c.kv_dram_base + (phys_blk >> 3) * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t dst_noc1 = c.dram_ch_noc1[phys_blk & 7u];

            auto *kf = (float *)kB32FaK;
            float ss = 0.0f;
            for (uint32_t d = 0u; d < 256u; ++d) ss += kf[d] * kf[d];
            const float ir = gl_rv::fast_rsqrt(ss * kInv256 + kRmsEps);
            for (uint32_t d = 0u; d < 256u; ++d) kf[d] = kf[d] * ir * kn_w[d];
            for (uint32_t d = 0u; d < 32u; ++d) {
                const float x1 = kf[d], x2 = kf[32u + d];
                const float cs = desc->rope_cos[r][d], sn = desc->rope_sin[r][d];
                kf[d] = x1 * cs - x2 * sn;
                kf[32u + d] = x2 * cs + x1 * sn;
            }
            const auto *vf = (const float *)kB32FaV;
            uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
            q4_kv_write_tok_bfp8_nb(dst_noc1, blk_base, hk, tok, kf, vf, Q4_AUX_L1_ADDR + 0x2000u, wr_i, hk);
            noc1_wait_writes(wr_i);
        }
    } else if (!par_kv && rank >= 16u && rank < 18u) {
        const uint32_t hk = rank - 16u;
        auto *kn_w = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
        auto *pt   = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
        noc0_read_fast(ch0, L.mix_aux1_dram, Q4_AUX_L1_ADDR + 0x0000u, 1024u);
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t slot = desc->slot_id[r];
            const uint32_t pos = desc->pos[r];
            const uint32_t lb = pos >> 6;
            const uint32_t tok = pos & 63u;
            noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * 2048u * 2u,
                           Q4_AUX_L1_ADDR + 0x1000u, ((lb + 1u) * 2u + 15u) & ~15u);
            const uint32_t phys_blk = pt[lb];
            const uint32_t blk_base = c.kv_dram_base + (phys_blk >> 3) * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t dst_noc1 = c.dram_ch_noc1[phys_blk & 7u];
            uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
            if (tok == 0u) {
                auto *zb = (uint32_t *)Q4_W_RING_ADDR;
                for (uint32_t zi = 0u; zi < 4096u; ++zi) zb[zi] = 0u;
                FENCE();
                const uint32_t k_dram0 = blk_base + hk * Q4_KV_HEAD_BYTES;
                const uint32_t v_dram0 = blk_base + (2u + hk) * Q4_KV_HEAD_BYTES;
                noc1_write_nb(dst_noc1, k_dram0, Q4_W_RING_ADDR, 16384u, wr_i, hk);
                noc1_write_nb(dst_noc1, k_dram0 + 16384u, Q4_W_RING_ADDR, 1024u, wr_i, hk);
                noc1_write_nb(dst_noc1, v_dram0, Q4_W_RING_ADDR, 16384u, wr_i, hk);
                noc1_write_nb(dst_noc1, v_dram0 + 16384u, Q4_W_RING_ADDR, 1024u, wr_i, hk);
                noc1_wait_writes(wr_i);
            }
            auto *kf = (float *)(kB32FaK + r * 1024u);
            float ss = 0.0f;
            for (uint32_t d = 0u; d < 256u; ++d) ss += kf[d] * kf[d];
            const float ir = gl_rv::fast_rsqrt(ss * kInv256 + kRmsEps);
            for (uint32_t d = 0u; d < 256u; ++d) kf[d] = kf[d] * ir * kn_w[d];
            for (uint32_t d = 0u; d < 32u; ++d) {
                const float x1 = kf[d], x2 = kf[32u + d];
                const float cs = desc->rope_cos[r][d], sn = desc->rope_sin[r][d];
                kf[d] = x1 * cs - x2 * sn;
                kf[32u + d] = x2 * cs + x1 * sn;
            }
            const auto *vf = (const float *)(kB32FaV + r * 1024u);
            q4_kv_write_tok_bfp8_nb(dst_noc1, blk_base, hk, tok, kf, vf, Q4_AUX_L1_ADDR + 0x2000u, wr_i, hk);
            noc1_wait_writes(wr_i);
        }
    } else if (rank < Q4_FA_Q_HEADS || (M > 1u && rank >= 32u && rank < 32u + Q4_FA_Q_HEADS)) {
        const bool hi_half = (rank >= 32u);
        const uint32_t qh = hi_half ? (rank - 32u) : rank;
        const uint32_t hk = qh >> 3;
        const uint32_t g  = qh & 7u;
        const uint32_t r_s = hi_half ? r_mid : 0u;
        const uint32_t r_e = hi_half ? M : r_mid;
        auto *qn_w = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
        auto *q_tx = (uint16_t *)(Q4_AUX_L1_ADDR + 0x0800u);
        noc0_read_fast(ch0, L.mix_aux0_dram, Q4_AUX_L1_ADDR + 0x0000u, 1024u);
        for (uint32_t r = r_s; r < r_e; ++r) {
            auto *q_f = (float *)(kB32FaQ + (r - r_s) * 1024u);
            float ss = 0.0f;
            for (uint32_t d = 0u; d < 256u; ++d) ss += q_f[d] * q_f[d];
            const float ir = gl_rv::fast_rsqrt(ss * kInv256 + kRmsEps);
            for (uint32_t d = 0u; d < 256u; ++d) q_f[d] = q_f[d] * ir * qn_w[d];
            for (uint32_t d = 0u; d < 32u; ++d) {
                const float x1 = q_f[d], x2 = q_f[32u + d];
                const float cs = desc->rope_cos[r][d], sn = desc->rope_sin[r][d];
                q_f[d] = x1 * cs - x2 * sn;
                q_f[32u + d] = x2 * cs + x1 * sn;
            }
            for (uint32_t d = 0u; d < 256u; ++d) q_tx[d] = fast_f32_to_bf16(q_f[d]);
            FENCE();
            const uint32_t dst_q = kB32FaQGather + r * 8192u + hk * 4096u + g * 32u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                noc0_write_nb(c.core0_noc0, dst_q + t * 256u, Q4_AUX_L1_ADDR + 0x0800u + t * 32u, 32u);
            }
            noc0_wait_writes();
        }
    }
    sync_chip_then_root([&]() {
        noc0_mcast_all(kB32FaQGather, kB32FaQGather, M * 8192u);
    });
    const uint32_t tf2 = wall_clock();
    if (rank == 0u) g_sub_cyc[10] += (tf2 - tf1);

    // 3. Parallel-M Tensix FPU FlashAttention (up to 120 cores; 64 cores at B=32, 96 cores at B=16!)
    uint32_t max_n_blks = 1u;
    for (uint32_t r = 0u; r < M; ++r) {
        const uint32_t nb = (desc->seq_len[r] + 63u) >> 6;
        if (nb > max_n_blks) max_n_blks = nb;
    }
    const uint32_t max_sp = (M <= 60u) ? (60u / M) : 1u;
    const uint32_t n_split = (max_n_blks < max_sp) ? max_n_blks : (max_sp > 0u ? max_sp : 1u);
    const uint32_t per_row_workers = 2u * n_split;

    if (rank < M * per_row_workers) {
        const uint32_t r = rank / per_row_workers;
        const uint32_t rem = rank - r * per_row_workers;
        const uint32_t hk = rem & 1u;
        const uint32_t sp = rem >> 1;
        const uint32_t slot = desc->slot_id[r];
        const uint32_t seq = desc->seq_len[r];
        const uint32_t n_blks = (seq + 63u) >> 6;
        const uint32_t n_sp_r = (n_blks < n_split) ? n_blks : n_split;

        if (sp < n_sp_r) {
            auto *o_acc = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
            auto *pt    = (uint16_t *)(Q4_AUX_L1_ADDR + 0x2000u);
            noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * 2048u * 2u,
                           Q4_AUX_L1_ADDR + 0x2000u, ((n_blks * 2u + 15u) & ~15u));

            // 32-wide Hardware SFPU FA Softmax (mode=7, R_sc=8) + 1-pass SFPU FA OAcc (mode=8, n_blk=2, n_sub=16)!
            constexpr uint32_t kFaSfpuSt = Q4_AUX_L1_ADDR + 0x3000u;
            auto *mbc = (float *)(kFaSfpuSt + 0x0000u);
            auto *lbc = (float *)(kFaSfpuSt + 0x1000u);
            for (uint32_t i = 0u; i < 128u; ++i) { mbc[i] = -1e30f; lbc[i] = 0.0f; }
            auto *o32 = (uint32_t *)(Q4_AUX_L1_ADDR + 0x0000u);
            for (uint32_t i = 0u; i < 2048u; ++i) o32[i] = 0u;
            FENCE();

            for (uint32_t lb = sp; lb < n_blks; lb += n_sp_r) {
                const uint32_t nt = ((lb + 1u) * 64u <= seq) ? 64u : (seq - lb * 64u);
                const uint32_t n_ks = (nt + 15u) >> 4;
                const uint32_t phys_blk = pt[lb];
                const uint32_t blk_base = c.kv_dram_base + (phys_blk >> 3) * c.kv_block_stride + L.kv_layer_stride;
                const uint32_t src_noc0 = c.dram_ch_noc0[phys_blk & 7u];

                run_mvmul_range(src_noc0, blk_base + hk * Q4_KV_HEAD_BYTES, 0u, n_ks, 16u, 4352u,
                                Q4_WFMT_BFP8, 8u, kB32FaQGather + r * 8192u + hk * 4096u, Q4_LOCAL_OUT_ADDR);

                if (nt < 64u) {
                    auto *s_out = (float *)Q4_LOCAL_OUT_ADDR;
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const uint32_t lim_k = (ks < n_ks) ? ((ks * 16u + 16u <= nt) ? 16u : (nt - ks * 16u)) : 0u;
                        if (lim_k < 16u) {
                            for (uint32_t g = 0u; g < 8u; ++g) {
                                float *sp_row = s_out + (ks * 8u + g) * 16u;
                                for (uint32_t kr = lim_k; kr < 16u; ++kr) sp_row[kr] = -1e30f;
                            }
                        }
                    }
                    FENCE();
                }
                run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kFaSfpuSt, kB32FaP, 8u, 7u, 4u);

                run_mvmul_range(src_noc0, blk_base + (2u + hk) * Q4_KV_HEAD_BYTES, 0u, 16u, 4u, 1088u,
                                Q4_WFMT_BFP8_NT, 8u, kB32FaP, Q4_LOCAL_OUT_ADDR);
                run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kFaSfpuSt + 0x2000u, Q4_AUX_L1_ADDR + 0x0000u, 2u, 8u, 16u);
            }

            float m_val[8], l_val[8];
            for (uint32_t g = 0u; g < 8u; ++g) {
                m_val[g] = mbc[g * 16u];
                l_val[g] = lbc[g * 16u];
            }
            const bool hi = (M > 1u && r >= r_mid);
            const uint32_t lr = hi ? (r - r_mid) : r;
            const uint32_t owner_base = hi ? 32u : 0u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                float *pg = (float *)(Q4_AUX_L1_ADDR + 0x3000u + g * 1040u);
                pg[0] = m_val[g]; pg[1] = l_val[g]; pg[2] = 0.0f; pg[3] = 0.0f;
                for (uint32_t ds = 0u; ds < 16u; ++ds) {
                    const float *src = o_acc + (ds * 8u + g) * 16u;
                    float *dst = pg + 4u + ds * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k];
                }
                FENCE();
                noc0_write_nb(c.all_coords[owner_base + hk * 8u + g], kB32FaSplitBuf + (lr * n_split + sp) * 1088u,
                              Q4_AUX_L1_ADDR + 0x3000u + g * 1040u, 1040u);
            }
            noc0_wait_writes();
        }
    }
    sync_chip();

    // 3d. 32 Q-head owners (0..15 & 32..47) merge splits + SFPU sigmoid(gate)*(o*inv_l) -> Q4_X_ACT_ADDR!
    if (rank < Q4_FA_Q_HEADS || (M > 1u && rank >= 32u && rank < 32u + Q4_FA_Q_HEADS)) {
        const bool hi_half = (rank >= 32u);
        const uint32_t qh = hi_half ? (rank - 32u) : rank;
        const uint32_t r_s = hi_half ? r_mid : 0u;
        const uint32_t r_e = hi_half ? M : r_mid;
        const uint32_t nr = r_e - r_s;
        auto *tx_bf16  = (uint16_t *)(Q4_W_RING_ADDR + 0x10000u);
        auto *o_sc_all = (float *)(Q4_W_RING_ADDR + 0x12000u);
        for (uint32_t lr = 0u; lr < nr; ++lr) {
            const uint32_t r = r_s + lr;
            const uint32_t n_blks = (desc->seq_len[r] + 63u) >> 6;
            const uint32_t n_sp_r = (n_blks < n_split) ? n_blks : n_split;
            float *o_sc = o_sc_all + lr * 256u;
            const uint32_t r_base = kB32FaSplitBuf + lr * n_split * 1088u;
            if (n_sp_r == 1u) {
                const auto *p0 = (const float *)r_base;
                const float inv_l = (p0[1] > 0.0f) ? gl_rv::fast_rcp(p0[1]) : 0.0f;
                for (uint32_t d = 0u; d < 256u; ++d) o_sc[d] = p0[4u + d] * inv_l;
            } else {
                float m_all = -1e30f;
                for (uint32_t sp = 0u; sp < n_sp_r; ++sp) {
                    const float ms = ((const float *)(r_base + sp * 1088u))[0];
                    if (ms > m_all) m_all = ms;
                }
                float l_all = 0.0f;
                for (uint32_t d = 0u; d < 256u; ++d) o_sc[d] = 0.0f;
                for (uint32_t sp = 0u; sp < n_sp_r; ++sp) {
                    const auto *ps = (const float *)(r_base + sp * 1088u);
                    const float w = gl_rv::fast_expf(ps[0] - m_all);
                    l_all += ps[1] * w;
                    for (uint32_t d = 0u; d < 256u; ++d) o_sc[d] += ps[4u + d] * w;
                }
                const float inv_l = (l_all > 0.0f) ? gl_rv::fast_rcp(l_all) : 0.0f;
                for (uint32_t d = 0u; d < 256u; ++d) o_sc[d] *= inv_l;
            }
        }
        FENCE();
        run_sfpu_sigmul(kB32FaGate, Q4_W_RING_ADDR + 0x12000u, Q4_W_RING_ADDR + 0x12000u, nr * 4u);
        const uint32_t pad_end = (hi_half || M == 1u) ? R : r_e;
        const uint32_t write_rows = pad_end - r_s;
        for (uint32_t t = 0u; t < 16u; ++t) {
            uint16_t *tb = tx_bf16 + t * (write_rows * 16u);
            for (uint32_t lr = 0u; lr < nr; ++lr) {
                const float *o_sc = o_sc_all + lr * 256u + t * 16u;
                uint16_t *dst = tb + lr * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(o_sc[k]);
            }
            for (uint32_t lr = nr; lr < write_rows; ++lr) {
                auto *dst32 = (uint32_t *)(tb + lr * 16u);
                for (uint32_t k = 0u; k < 8u; ++k) dst32[k] = 0u;
            }
            FENCE();
            noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + (qh * 16u + t) * x_tile_b + r_s * 32u,
                          Q4_W_RING_ADDR + 0x10000u + t * write_rows * 32u, write_rows * 32u);
        }
        noc0_wait_writes();
    }
    sync_chip_then_root([&]() {
        noc0_mcast_all(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, 256u * x_tile_b);
    });
    const uint32_t tf3 = wall_clock();
    if (rank == 0u) g_sub_cyc[11] += (tf3 - tf2);

    // 4. Balanced fa.o via MVMUL_MT -> pf_inject_hc!
    b32_run_o_proj_balanced(L.mix_out_dram, L.mix_out_fmt, M, rg);
    if (rank == 0u) g_sub_cyc[12] += (wall_clock() - tf3);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_decode_step_b32() {
    const volatile Q4DecCfg &c = cfg_ro();
    volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    const uint32_t M = cmd.num_rows;
    const uint32_t rg = (M + 7u) >> 3;
    const uint32_t R = rg * 8u;
    const uint32_t t_step0 = wall_clock();
    uint32_t cyc_hc = 0u, cyc_ple = 0u, cyc_gdn = 0u, cyc_fa = 0u, cyc_gu = 0u, cyc_dn = 0u, cyc_lmh = 0u;
    if (rank == 0u) { for (uint32_t si = 0u; si < 16u; ++si) g_sub_cyc[si] = 0u; }

    // 0. Core 0 reads Q4B32Desc from ch0 DRAM & multicasts to kB32DescL1 on all 120 cores!
    if (rank == 0u) {
        noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_B32_DESC, kB32DescL1, sizeof(Q4B32Desc));
        noc0_mcast_all(kB32DescL1, kB32DescL1, sizeof(Q4B32Desc));
    }
    sync_chip();

    // 1. Load [M][2048] FP32 embeddings directly into L1 kPfXHc (replicated to 4 HC streams, ZERO DRAM save!)
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    {
        auto *x_hc = (float *)kPfXHc;
        auto *tmp = (float *)Q4_AUX_L1_ADDR;
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t g = (ds0 + i) * 8u + bank;
            for (uint32_t r = 0u; r < M; ++r) {
                noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_X_IN + (r * Q4_DIM + g * 16u) * 4u,
                               Q4_AUX_L1_ADDR, 64u);
                for (uint32_t st = 0u; st < 4u; ++st) {
                    float *dst = x_hc + ((i * 4u + st) * Q4_PF_SUB_N + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = tmp[k];
                }
            }
        }
        FENCE();
    }
    sync_chip();

    // 2. 40 Transformer Layers (100% L1-resident kPfXHc!)
    const auto *desc = (const Q4B32Desc *)kB32DescL1;
    float dbg_norms[Q4_NUM_LAYERS]{};
    if (rank == 0u) { for (uint32_t si = 0u; si < 16u; ++si) g_pf_sub[si] = 0u; }
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        const volatile Q4LayerDesc &L = layer_ro(l);
        if (l == 1u && L.ple_key_dram != 0u) {
            const uint32_t t0 = wall_clock();
            pf_run_ple(L, 0u, M, rg, true, true, desc->slot_id, (cmd.flags & 16u) != 0u);
            if (rank == 0u) cyc_ple += (wall_clock() - t0);
        }
        {
            const uint32_t t0 = wall_clock();
            pf_run_hc(L.ahc_norm_dram, L.ahc_w_down_dram, L.ahc_w_up_dram, L.ahc_w_inj_dram, true, M, rg, false, L.hc_fmt);
            if (rank == 0u) cyc_hc += (wall_clock() - t0);
        }
        if (L.is_full_attn) {
            const uint32_t t0 = wall_clock();
            b32_run_fa(L, M, rg);
            if (rank == 0u) cyc_fa += (wall_clock() - t0);
        } else {
            const uint32_t t0 = wall_clock();
            b32_run_gdn(L, M, rg);
            if (rank == 0u) cyc_gdn += (wall_clock() - t0);
        }
        {
            const uint32_t t0 = wall_clock();
            pf_run_hc(L.mhc_norm_dram, L.mhc_w_down_dram, L.mhc_w_up_dram, L.mhc_w_inj_dram, true, M, rg, false, L.hc_fmt);
            if (rank == 0u) cyc_hc += (wall_clock() - t0);
        }
        {
            const uint32_t t0 = wall_clock();
            pf_run_router_and_shared(L, 0u, M, rg);
            if (rank == 0u) cyc_gu += (wall_clock() - t0);
        }
        sync_chip();
        {
            const uint32_t t0 = wall_clock();
            pf_run_moe_batched(L, M, true);
            if (rank == 0u) cyc_dn += (wall_clock() - t0);
        }
        sync_chip();
        if ((cmd.flags & 8u) != 0u && (l == 19u || l == 23u || l == 27u || l == 31u || l == 35u)) {
            const uint32_t ti = (l - 19u) >> 2;
            const uint32_t tap_base = c.scratch_dram_addr + Q4_DSCR_B32_TAPS + ti * Q4_DSCR_B32_TAP_STRIDE;
            const auto *xh = (const float *)kPfXHc;
            auto *tx_t = (float *)(Q4_AUX_L1_ADDR + 0x4000u); // ds_n * M * 64 B <= 4,096 B
            uint32_t wr_t = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < ds_n; ++i) {
                const uint32_t global_ds = (ds0 + i) * 8u + bank;
                for (uint32_t r = 0u; r < M; ++r) {
                    const float *s0p = xh + ((i * 4u + 0u) * Q4_PF_SUB_N + r) * 16u;
                    const float *s1p = xh + ((i * 4u + 1u) * Q4_PF_SUB_N + r) * 16u;
                    const float *s2p = xh + ((i * 4u + 2u) * Q4_PF_SUB_N + r) * 16u;
                    const float *s3p = xh + ((i * 4u + 3u) * Q4_PF_SUB_N + r) * 16u;
                    float *dst = tx_t + (i * M + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        dst[k] = 0.25f * ((s0p[k] + s1p[k]) + (s2p[k] + s3p[k]));
                    }
                    FENCE();
                    noc1_write_nb(ch0_w, tap_base + (r * Q4_DIM + global_ds * 16u) * 4u,
                                  Q4_AUX_L1_ADDR + 0x4000u + (i * M + r) * 64u, 64u, wr_t, bank & 3u);
                }
            }
            noc1_wait_writes(wr_t);
            sync_chip();
        }
        if ((cmd.flags & 4u) != 0u) {
            const auto *xh = (const float *)kPfXHc;
            float lss = 0.0f;
            for (uint32_t i = 0u; i < ds_n; ++i) {
                for (uint32_t st = 0u; st < 4u; ++st) {
                    const float *p = xh + ((i * 4u + st) * Q4_PF_SUB_N + 0u) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) lss += p[k] * p[k];
                }
            }
            auto *tx = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
            tx[0] = lss; tx[1] = 0.0f; tx[2] = 0.0f; tx[3] = 0.0f;
            FENCE();
            noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + rank * 16u, Q4_AUX_L1_ADDR + 0x5000u, 16u);
            sync_chip();
            if (rank == 0u) {
                float tot = 0.0f;
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) tot += ((const float *)(Q4_REDUCE_BUF_ADDR + cr * 16u))[0];
                dbg_norms[l] = fast_sqrt_pos(tot);
            }
            sync_chip();
        }
    }
    if ((cmd.flags & 4u) != 0u && rank == 0u) {
        auto *ln = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
        for (uint32_t l = 0u; l < c.num_layers; ++l) ln[l] = dbg_norms[l];
        FENCE();
        noc1_write_sync(ch0_w, c.scratch_dram_addr + Q4_DSCR_LAYER_NORM, Q4_AUX_L1_ADDR + 0x5000u,
                        (c.num_layers * 4u + 15u) & ~15u, 0u);
    }

    // 3. Final HC + Batched MVMUL_MT LM Head (1x weight read across all M users!) -> 2-level argmax reduce!
    if ((cmd.flags & 2u) == 0u) {
        {
            const uint32_t t0 = wall_clock();
            pf_run_hc(c.fhc_norm_dram, c.fhc_w_down_dram, c.fhc_w_up_dram, 0u, false, M, rg);
            if (rank == 0u) cyc_hc += (wall_clock() - t0);
        }
        const uint32_t tlm0 = wall_clock();
        uint32_t ls0 = 0u, ls1 = 0u;
        my_bank_range(Q4_VOCAB_SPB, ls0, ls1);
        float best_v[Q4_MAX_M32];
        uint32_t best_id[Q4_MAX_M32];
        for (uint32_t r = 0u; r < M; ++r) { best_v[r] = -1e30f; best_id[r] = 0u; }

        for (uint32_t s = ls0; s < ls1; s += 32u) {
            const uint32_t se = (s + 32u < ls1) ? (s + 32u) : ls1;
            run_mvmul_mt_range(c.dram_noc0, c.lmhead_dram, s, se, Q4_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, rg);
            const auto *lo = (const float *)Q4_LOCAL_OUT_ADDR;
            for (uint32_t i = 0u; i < (se - s); ++i) {
                const uint32_t tok_base = ((s + i) * 8u + bank) * 16u;
                const float *sp = lo + i * R * 16u;
                for (uint32_t r = 0u; r < M; ++r) {
                    const float *rp = sp + r * 16u;
                    float bv = best_v[r];
                    uint32_t bi = best_id[r];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        if (rp[k] > bv) { bv = rp[k]; bi = tok_base + k; }
                    }
                    best_v[r] = bv;
                    best_id[r] = bi;
                }
            }
        }
        auto *tx = (uint32_t *)(Q4_AUX_L1_ADDR + 0x5000u);
        for (uint32_t r = 0u; r < M; ++r) {
            tx[r * 2u + 0u] = best_id[r];
            tx[r * 2u + 1u] = gl_rv::f32_bits(best_v[r]);
        }
        FENCE();
        const uint32_t am_bytes = (M * 8u + 15u) & ~15u;
        if (c.bank_sub > 0u) {
            noc0_write_sync(c.all_coords[bank], Q4_REDUCE_BUF_ADDR + c.bank_sub * 256u, Q4_AUX_L1_ADDR + 0x5000u, am_bytes);
        }
        constexpr uint32_t kB32LmBankOut = Q4_X_ACT_ADDR + 0x48000u; // 8 * 256 B (100% disjoint from Q4_W_RING_ADDR!)
        sync_chip_bank_reduce([&]() {
            auto *b_out = (uint32_t *)(kB32LmBankOut + bank * 256u);
            const uint32_t bw = c.bank_workers;
            for (uint32_t r = 0u; r < M; ++r) {
                uint32_t bi = best_id[r];
                float bv = best_v[r];
                for (uint32_t sub = 1u; sub < bw; ++sub) {
                    const auto *p = (const uint32_t *)(Q4_REDUCE_BUF_ADDR + sub * 256u);
                    const float v = gl_rv::bits_f32(p[r * 2u + 1u]);
                    if (v > bv) { bv = v; bi = p[r * 2u + 0u]; }
                }
                b_out[r * 2u + 0u] = bi;
                b_out[r * 2u + 1u] = gl_rv::f32_bits(bv);
            }
            FENCE();
            if (rank > 0u) {
                noc0_write_sync(c.core0_noc0, kB32LmBankOut + bank * 256u, kB32LmBankOut + bank * 256u, am_bytes);
            }
        }, [&]() {
            auto *desc_w = (Q4B32Desc *)kB32DescL1;
            const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
            for (uint32_t r = 0u; r < M; ++r) {
                uint32_t bi = 0u;
                float bv = -1e30f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const auto *p = (const uint32_t *)(kB32LmBankOut + b * 256u);
                    const float v = gl_rv::bits_f32(p[r * 2u + 1u]);
                    if (v > bv) { bv = v; bi = p[r * 2u + 0u]; }
                }
                desc_w->argmax_id[r] = bi;
                desc_w->argmax_val[r] = bv;
            }
            FENCE();
            noc1_write_sync(ch0_w, c.scratch_dram_addr + Q4_DSCR_B32_DESC + offsetof(Q4B32Desc, argmax_id),
                            kB32DescL1 + offsetof(Q4B32Desc, argmax_id), 256u, 0u);
            cyc_lmh = wall_clock() - tlm0;
        });
    }
    sync_chip();
    if (rank == 0u) {
        const uint32_t tot = wall_clock() - t_step0;
        cmd.dev_cycles = tot;
        cmd.stage_cycles[0] = cyc_hc;
        cmd.stage_cycles[1] = cyc_ple;
        cmd.stage_cycles[2] = cyc_gdn;
        cmd.stage_cycles[3] = cyc_fa;
        cmd.stage_cycles[4] = cyc_gu;
        cmd.stage_cycles[5] = cyc_dn;
        cmd.stage_cycles[6] = cyc_lmh;
        cmd.stage_cycles[7] = tot - (cyc_hc + cyc_ple + cyc_gdn + cyc_fa + cyc_gu + cyc_dn + cyc_lmh);
        g_sub_cyc[13] = g_pf_sub[11] + g_pf_sub[12];
        g_sub_cyc[14] = g_pf_sub[13];
        g_sub_cyc[15] = g_pf_sub[14] + g_pf_sub[15];
        for (uint32_t si = 0u; si < 16u; ++si) cmd.sub_cycles[si] = g_sub_cyc[si];
    }
}
