// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Paired 128-token (2 x 64-token) Phase A kernels using 2-pass MVMUL_MT weight reuse!
// Included inside the anonymous namespace of brisc_q4_dec.cpp via q4_prefill_impl.h.
// Halves all dense BFP8/BF16 weight DRAM streaming (w_down, w_inj, w_up, qkvz, gdn.out, qkvg, fa.o, router, shared)
// AND halves HC chip-wide tree-reduce barriers while keeping Q4_PF_SUB_N = 64 intact!

#pragma once

// Paired 128-token L1 addresses (disjoint from 0..0x28000 weight ring and 0x90000..0xA6800 persistent Phase A!)
constexpr uint32_t kPfXAct1       = Q4_W_RING_ADDR + 0x28000u; // 256 KiB (0x28000..0x68000): h=1 X_ACT
constexpr uint32_t kPfPairHn0     = Q4_W_RING_ADDR + 0x68000u; //  32 KiB: h=0 hn_f32
constexpr uint32_t kPfPairHn1     = Q4_W_RING_ADDR + 0x70000u; //  32 KiB: h=1 hn_f32
constexpr uint32_t kPfPairBf0     = Q4_W_RING_ADDR + 0x78000u; //  16 KiB: h=0 [4][ds_n][64][16] BF16
constexpr uint32_t kPfPairBf1     = Q4_W_RING_ADDR + 0x7C000u; //  16 KiB: h=1 [4][ds_n][64][16] BF16
constexpr uint32_t kPfPairInjLoc  = Q4_W_RING_ADDR + 0x80000u; //  32 KiB: 4 * 8 KiB local split-K w_inj
constexpr uint32_t kPfPairInjPart = Q4_W_RING_ADDR + 0x88000u; //   8 KiB: 2 * 4 * 1 KiB w_inj partials on Core 0
constexpr uint32_t kPfPairShH0    = Q4_W_RING_ADDR + 0x68000u; //  64 KiB: h=0 shared_gu H (disjoint from HC!)
constexpr uint32_t kPfPairShH1    = Q4_W_RING_ADDR + 0x78000u; //  64 KiB: h=1 shared_gu H (disjoint from HC!)

constexpr uint32_t kPfInj1        = Q4_W_RING_ADDR + 0xA6800u; //   1 KiB: h=1 [64][4] FP32 inj
constexpr uint32_t kPfInvRms1     = Q4_W_RING_ADDR + 0xA6C00u; //   1 KiB: h=1 [64][4] FP32 inv_rms
constexpr uint32_t kPfShGate1     = Q4_W_RING_ADDR + 0xA7000u; // 256 B:   h=1 [64] FP32 shared_gate

constexpr uint32_t kPfXHc1        = Q4_KV_SCRATCH_ADDR + 0x0000u; // 32 KiB: h=1 [ds_n][4][64][16] FP32 X_HC
constexpr uint32_t kPfPairCo0     = Q4_KV_SCRATCH_ADDR + 0x8000u; // 16 KiB: h=0 GDN packed BF16 (8 KiB)

// Paired 128-token Hyper-Connection (2 x 64 rows):
//   Input:  kPfXHc (h=0) + kPfXHc1 (h=1); if ss_ready, Q4_AUX_L1_ADDR+0x5000 (h=0) & +0x5400 (h=1) hold tx_ss!
//   Output: Q4_X_ACT_ADDR (h=0, 256 KiB) + kPfXAct1 (h=1, 256 KiB) + kPfInj (h=0) + kPfInj1 (h=1)
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_hc_pair(uint32_t norm_dram, uint32_t w_down_dram,
                                                                  uint32_t w_up_dram, uint32_t w_inj_dram,
                                                                  bool use_combine, bool ss_ready = false,
                                                                  uint32_t hc_fmt = Q4_WFMT_BFP8) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    constexpr uint32_t M_sc = 64u, R_sc = 64u, rg = 8u;
    constexpr uint32_t x_tile_b = 2048u;
    constexpr uint32_t x_bytes = Q4_DIM_STRIPS * x_tile_b; // 256 KiB
    constexpr uint32_t red_bytes = 1024u;
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    const uint32_t hc_s0 = ds0 * 4u;
    const uint32_t hc_n = ds_n * 4u;
    const uint32_t th0 = wall_clock();

    // 1. Sum-of-squares for h=0 & h=1 -> SINGLE chip-wide 2-level bank-tree reduce (halves 1,280 barriers!)
    uint32_t rd_n = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(c.dram_noc0, norm_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x0000u, hc_n * 64u, 8u, bank & 3u, rd_n);
    if (!ss_ready) {
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            run_sfpu_sigmul(ph == 0u ? kPfXHc : kPfXHc1, ph == 0u ? kPfXHc : kPfXHc1, Q4_W_RING_ADDR, 16u, 6u, ds_n);
            const auto *ss_out = (const float *)Q4_W_RING_ADDR;
            auto *tx_ss = (float *)(Q4_AUX_L1_ADDR + 0x5000u + ph * 1024u);
            for (uint32_t r = 0u; r < M_sc; ++r) {
                tx_ss[r * 4u + 0u] = ss_out[(0u * R_sc + r) * 16u];
                tx_ss[r * 4u + 1u] = ss_out[(1u * R_sc + r) * 16u];
                tx_ss[r * 4u + 2u] = ss_out[(2u * R_sc + r) * 16u];
                tx_ss[r * 4u + 3u] = ss_out[(3u * R_sc + r) * 16u];
            }
        }
        FENCE();
    }
    // Stage h=0 in Q4_REDUCE_BUF_ADDR (15 KiB), h=1 in W_RING+0x8A000 (15 KiB), bsum in W_RING+0x80000..0x84000!
    // 100% disjoint from Q4_X_ACT_ADDR & kPfXAct1 so early arrivals NEVER clobber active MVMUL_MT inputs!
    constexpr uint32_t kRed0 = Q4_REDUCE_BUF_ADDR;
    constexpr uint32_t kRed1 = Q4_W_RING_ADDR + 0x8A000u;
    constexpr uint32_t kBsum0 = Q4_W_RING_ADDR + 0x80000u;
    constexpr uint32_t kBsum1 = Q4_W_RING_ADDR + 0x82000u;
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[bank], kRed0 + c.bank_sub * 1024u, Q4_AUX_L1_ADDR + 0x5000u, red_bytes);
        noc0_write_posted(c.all_coords[bank], kRed1 + c.bank_sub * 1024u, Q4_AUX_L1_ADDR + 0x5400u, red_bytes);
    }
    sync_chip_bank_reduce([&]() {
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            const uint32_t bsum_l1 = (ph == 0u ? kBsum0 : kBsum1) + bank * 1024u;
            run_sfpu_sigmul(Q4_AUX_L1_ADDR + 0x5000u + ph * 1024u, (ph == 0u) ? kRed0 : kRed1,
                            bsum_l1, c.bank_workers, 14u, 1u);
            if (rank > 0u) noc0_write_posted(c.core0_noc0, bsum_l1, bsum_l1, red_bytes);
        }
    }, [&]() {
        const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            const uint32_t dst_ir = (ph == 0u) ? kPfInvRms : kPfInvRms1;
            run_sfpu_sigmul((ph == 0u) ? kBsum0 : kBsum1, 0u, dst_ir, nb, 14u, 2u);
            noc0_mcast_all(dst_ir, dst_ir, red_bytes);
        }
    });
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_n) < 0) {}
    while (!noc_id_idle(kNoc0, 8u)) {}
    FENCE();

    // 2. SFPU_HC_NORM_PACK for h=0 & h=1! (ph=1 reuses w_quad built in ph=0!)
    for (uint32_t ph = 0u; ph < 2u; ++ph) {
        volatile Q4Mailbox &m = mb();
        m.w_ring_slots = ph;
        m.vec_src0 = (ph == 0u) ? kPfInvRms : kPfInvRms1;
        m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0000u;
        m.out_base_l1 = Q4_W_RING_ADDR;
        m.num_strips = ds_n;
        m.num_sub = M_sc;
        m.num_rows = R_sc;
        pf_workers_wait(pf_workers_go_async(1u));
        run_sfpu_sigmul(ph == 0u ? kPfXHc : kPfXHc1, ph == 0u ? kPfPairHn0 : kPfPairHn1,
                        ph == 0u ? kPfPairBf0 : kPfPairBf1, 16u, 5u, ds_n, Q4_W_RING_ADDR);
    }
    const uint32_t th_mc0 = wall_clock();
    if (rank == 0u) g_pf_sub[0] += (th_mc0 - th0);

    // 3. 8-Bank Local Split-K w_down + w_inj (3 receivers/bank: sub 0,1 = w_down 8 strips each; sub 2 = w_inj!)
    constexpr uint32_t kPfLowGather0 = Q4_X_ACT_ADDR + 0x40000u; // 32 KiB
    constexpr uint32_t kPfLowGather1 = Q4_X_ACT_ADDR + 0x48000u; // 32 KiB
    constexpr uint32_t kPfWdPart0    = Q4_X_ACT_ADDR + 0x20000u; // 32 KiB (8 banks x 4 KiB h=0 w_down partials)
    constexpr uint32_t kPfWdPart1    = Q4_X_ACT_ADDR + 0x28000u; // 32 KiB (8 banks x 4 KiB h=1 w_down partials)
    constexpr uint32_t kPfInjPart8   = Q4_W_RING_ADDR + 0x80000u; // 16 KiB (2 halves x 8 banks x 1 KiB w_inj partials)
    {
        const uint32_t tm0 = wall_clock();
        const uint32_t n_recvs = use_combine ? 3u : 2u;
        const uint32_t st_bytes = ds_n * x_tile_b;
        uint32_t wr1_g = PHYS_RD32(kNoc1WrAck);
        bool used_n1 = false;
        for (uint32_t rs = 0u; rs < n_recvs; ++rs) {
            const uint32_t dst_sub = (c.bank_sub + rs) % n_recvs;
            const uint32_t dst_c = c.all_coords[dst_sub * 8u + bank];
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t src0 = kPfPairBf0 + st * st_bytes;
                const uint32_t src1 = kPfPairBf1 + st * st_bytes;
                const uint32_t off  = (st * 16u + ds0) * x_tile_b;
                if (dst_sub == c.bank_sub) {
                    copy_u32(Q4_X_ACT_ADDR + off, src0, st_bytes >> 2);
                    copy_u32(kPfXAct1 + off, src1, st_bytes >> 2);
                } else {
                    noc0_write_nb(dst_c, Q4_X_ACT_ADDR + off, src0, st_bytes);
                    noc1_write_l1_nb(dst_c, kPfXAct1 + off, src1, st_bytes, wr1_g);
                    used_n1 = true;
                }
            }
        }
        noc0_wait_writes();
        if (used_n1) noc1_wait_writes(wr1_g);
        sync_chip();
        const uint32_t tw0 = wall_clock();
        if (rank == 0u) g_pf_sub[1] += (tw0 - tm0);

        // Bank-local 2-PASS w_down (16 cores: 2/bank x 8 strips) & w_inj (8 cores: 1/bank x 1 strip) on 64 local K-tiles!
        if (c.bank_sub < 2u) {
            const uint32_t g0 = c.bank_sub * 8u;
            run_mvmul_mt_range(c.dram_noc0, w_down_dram, g0, g0 + 8u, 64u, 64u * wfmt_tb(hc_fmt),
                               hc_fmt, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 0u, 0u, kPfXAct1);
            FENCE();
            uint32_t wr1_p = PHYS_RD32(kNoc1WrAck);
            bool used_n1_p = false;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t g = g0 + j;
                const uint32_t owner_rank = (g >> 3) * 8u + (g & 7u);
                const uint32_t s0_l1 = Q4_LOCAL_OUT_ADDR + j * 4096u;
                const uint32_t s1_l1 = Q4_LOCAL_OUT_ADDR + 32768u + j * 4096u;
                const uint32_t d0_l1 = kPfWdPart0 + bank * 4096u;
                const uint32_t d1_l1 = kPfWdPart1 + bank * 4096u;
                if (owner_rank == rank) {
                    copy_u32(d0_l1, s0_l1, 1024u);
                    copy_u32(d1_l1, s1_l1, 1024u);
                } else {
                    const uint32_t oc = c.all_coords[owner_rank];
                    noc0_write_nb(oc, d0_l1, s0_l1, 4096u);
                    noc1_write_l1_nb(oc, d1_l1, s1_l1, 4096u, wr1_p);
                    used_n1_p = true;
                }
            }
            noc0_wait_writes();
            if (used_n1_p) noc1_wait_writes(wr1_p);
        } else if (use_combine && c.bank_sub == 2u) {
            run_mvmul_mt_range(c.dram_noc0, w_inj_dram, 0u, 1u, 64u, 64u * 512u,
                               Q4_WFMT_BF16_T, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 0u, 0u, kPfXAct1);
            FENCE();
            for (uint32_t ph = 0u; ph < 2u; ++ph) {
                const auto *src_f = (const float *)(Q4_LOCAL_OUT_ADDR + ph * 4096u);
                auto *dst_f = (float *)(Q4_AUX_L1_ADDR + 0x2000u + ph * 1024u);
                for (uint32_t r = 0u; r < M_sc; ++r) {
                    dst_f[r * 4u + 0u] = src_f[r * 16u + 0u];
                    dst_f[r * 4u + 1u] = src_f[r * 16u + 1u];
                    dst_f[r * 4u + 2u] = src_f[r * 16u + 2u];
                    dst_f[r * 4u + 3u] = src_f[r * 16u + 3u];
                }
            }
            FENCE();
            noc0_write_nb(c.core0_noc0, kPfInjPart8 + bank * 1024u, Q4_AUX_L1_ADDR + 0x2000u, red_bytes);
            noc0_write_nb(c.core0_noc0, kPfInjPart8 + 8192u + bank * 1024u, Q4_AUX_L1_ADDR + 0x2400u, red_bytes);
            noc0_wait_writes();
        }
        sync_chip();
        if (rank == 0u) g_pf_sub[2] += (wall_clock() - tw0);
    }
    const uint32_t th_up0 = wall_clock();

    if (c.bank_sub < 2u) {
        const uint32_t g = c.bank_sub * 8u + bank;
        // Fused HW 32-lane SFPU: 8-bank sum + SiLU + RNE BF16 pack (ZERO soft-float!)
        run_sfpu_sigmul(kPfWdPart0, kPfWdPart1, Q4_AUX_L1_ADDR + 0x3000u, 16u, 13u);
        noc0_write_nb(c.core0_noc0, kPfLowGather0 + g * x_tile_b, Q4_AUX_L1_ADDR + 0x3000u, x_tile_b);
        noc0_write_nb(c.core0_noc0, kPfLowGather1 + g * x_tile_b, Q4_AUX_L1_ADDR + 0x3800u, x_tile_b);
        noc0_wait_writes();
    }
    sync_chip_then_root([&]() {
        noc0_mcast_all(kPfLowGather0, kPfLowGather0, 2u * Q4_HC_LOW_STRIPS * x_tile_b);
        if (use_combine) {
            for (uint32_t ph = 0u; ph < 2u; ++ph) {
                const uint32_t dst_inj = (ph == 0u) ? kPfInj : kPfInj1;
                run_sfpu_sigmul(kPfInjPart8 + ph * 8192u, 0u, dst_inj, 8u, 14u, 3u);
                noc0_mcast_all(dst_inj, dst_inj, red_bytes);
            }
        }
    });

    // 4. 2-PASS MVMUL_MT w_up (1 DRAM weight read for 128 rows!) -> SFPU -> Dual-NOC Gather -> Mcast Q4_X_ACT_ADDR & kPfXAct1!
    run_mvmul_mt_range(c.dram_noc0, w_up_dram, hc_s0, hc_s0 + hc_n, Q4_HC_LOWRANK >> 4, Q4_HC_LOWRANK * wfmt_mul(hc_fmt),
                       hc_fmt, rg, kPfLowGather0, Q4_LOCAL_OUT_ADDR, 0u, 0u, kPfLowGather1);
    FENCE();
    run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kPfPairHn0, Q4_AUX_L1_ADDR + 0x2000u, 16u, 1u, ds_n);
    run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR + hc_n * 4096u, kPfPairHn1, Q4_AUX_L1_ADDR + 0x3000u, 16u, 1u, ds_n);
    {
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t global_ds = (ds0 + i) * 8u + bank;
            noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + global_ds * x_tile_b,
                          Q4_AUX_L1_ADDR + 0x2000u + i * x_tile_b, x_tile_b);
            noc1_write_l1_nb(c.core0_noc0, kPfXAct1 + global_ds * x_tile_b,
                             Q4_AUX_L1_ADDR + 0x3000u + i * x_tile_b, x_tile_b, wr1);
        }
        noc0_wait_writes();
        noc1_wait_writes(wr1);
    }
    sync_chip_mcast_pair(Q4_X_ACT_ADDR, kPfXAct1, x_bytes);
    if (rank == 0u) g_pf_sub[3] += (wall_clock() - th_up0);
}

// Paired 128-token GDN (2-pass MVMUL_MT for qkvz, ab, and gdn.out -> halves all GDN weight DRAM reads!):
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_gdn_pair(const volatile Q4LayerDesc &L,
                                                                   bool is_first, bool is_last) {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    constexpr uint32_t M_sc = 64u, R_sc = 64u, rg = 8u, x_tile_b = 2048u, s_bytes = 4096u, r_mid = 32u;
    const uint32_t slot = cmd.slot_id[0];

    // 1. 2-PASS Merged qkvz [12288, 2048] (1 DRAM read for 128 rows!)
    const uint32_t tg0 = wall_clock();
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(Q4_GDN_QKVZ_SPB, s0, s1);
    const uint32_t n_s = s1 - s0;
    run_mvmul_mt_range(c.dram_noc0, L.mix_proj_dram, s0, s1, Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.mix_proj_fmt),
                       L.mix_proj_fmt, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 0u, 0u, kPfXAct1);
    // Stage h=1 qkvz at Q4_LOCAL_OUT_ADDR + 0x10000u (64 KiB..92 KiB, disjoint from Chunk-WY 0..16 KiB!)
    copy_u32(Q4_LOCAL_OUT_ADDR + 0x10000u, Q4_LOCAL_OUT_ADDR + n_s * 4096u, (n_s * 4096u) >> 2);
    const uint32_t tg1 = wall_clock();
    if (rank == 0u) g_pf_sub[4] += (tg1 - tg0);

    // 2. 2-PASS exact BF16 ab BEFORE kPfXAct1 is overwritten by GDN Q/K/V!
    if (bank < 4u && c.bank_sub >= 11u && c.bank_sub < 15u) {
        const uint32_t kc = c.bank_sub - 11u;
        constexpr uint32_t kAbChunkBytes = 32u * 512u;
        run_mvmul_mt_range(c.dram_noc0, L.mix_aux0_dram + kc * kAbChunkBytes, 0u, 1u, 32u, kAbChunkBytes,
                           Q4_WFMT_BF16_T, rg, Q4_X_ACT_ADDR + kc * 32u * x_tile_b, Q4_LOCAL_OUT_ADDR + 0x18000u,
                           0u, 0u, kPfXAct1 + kc * 32u * x_tile_b);
        noc0_write_nb(c.core0_noc0, kPfAbPart + (bank * 4u + kc) * s_bytes, Q4_LOCAL_OUT_ADDR + 0x18000u, s_bytes);
        noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + 0x40000u + (bank * 4u + kc) * s_bytes,
                      Q4_LOCAL_OUT_ADDR + 0x19000u, s_bytes);
        noc0_wait_writes();
    }
    sync_chip_then_root([&]() {
        // HW SFPU 4-part ab sum (mode 15) + pure u32 interleave (sub=5) -> ZERO soft-float on Core 0!
        run_sfpu_sigmul(kPfAbPart, 0u, Q4_W_RING_ADDR, 4u, 15u);
        {
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 5u;
            m.x_act_addr = Q4_W_RING_ADDR;
            m.out_base_l1 = kPfGdnAb;
            m.num_sub = M_sc;
            pf_workers_wait(pf_workers_go_async(11u));
        }
        noc0_mcast_all(kPfGdnAb, kPfGdnAb, M_sc * 256u);
        run_sfpu_sigmul(Q4_X_ACT_ADDR + 0x40000u, 0u, Q4_W_RING_ADDR, 4u, 15u);
        {
            volatile Q4Mailbox &m = mb();
            m.w_ring_slots = 5u;
            m.x_act_addr = Q4_W_RING_ADDR;
            m.out_base_l1 = Q4_X_ACT_ADDR;
            m.num_sub = M_sc;
            pf_workers_wait(pf_workers_go_async(11u));
        }
        noc0_mcast_all(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, M_sc * 256u);
    });

    // 3. Process ph=0 then ph=1 through conv1d + Chunk-WY + Head RMSNorm/SiLU/Pack!
    const uint32_t qkv_s1 = (s1 < 64u) ? s1 : 64u;
    const uint32_t n_qkv = (s0 < qkv_s1) ? (qkv_s1 - s0) : 0u;
    const uint32_t c_base =
        c.gdn_conv_base + slot * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
    if (n_qkv > 0u) {
        uint32_t rd_cv = PHYS_RD32(kNoc0RdResp);
        noc0_read_chunked(c.dram_noc0, L.mix_aux1_dram + s0 * 256u, Q4_AUX_L1_ADDR + 0x0000u, n_qkv * 256u, 8u, bank & 3u, rd_cv);
        if (is_first) noc0_read_chunked(c.dram_noc0, c_base, kPfGdnConvHist, n_qkv * 192u, 8u, bank & 3u, rd_cv);
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_cv) < 0) {}
        while (!noc_id_idle(kNoc0, 8u)) {}
        FENCE();
    }
    uint32_t gdn_r_s = 0u;
    bool gdn_has_tx = false;
    for (uint32_t ph = 0u; ph < 2u; ++ph) {
        const uint32_t t_p0 = wall_clock();
        const uint32_t qkvz_l1 = (ph == 0u) ? Q4_LOCAL_OUT_ADDR : (Q4_LOCAL_OUT_ADDR + 0x10000u);
        const uint32_t ab_l1 = (ph == 0u) ? kPfGdnAb : Q4_X_ACT_ADDR;
        if (n_qkv > 0u) {
            {
                volatile Q4Mailbox &m = mb();
                m.w_ring_slots = 0u;
                m.x_act_addr = qkvz_l1;
                m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0000u;
                m.out_base_l1 = kPfGdnCo;
                m.vec_src0 = kPfGdnConvHist;
                m.num_strips = n_qkv;
                m.num_sub = M_sc;
                m.num_rows = R_sc;
                pf_workers_wait(pf_workers_go_async(13u));
            }
            if (is_last && ph == 1u) {
                noc1_write_sync(c.dram_noc1, c_base, kPfGdnConvHist, n_qkv * 192u, bank & 3u);
            }
            pf_sfpu_sigmul_chunked(kPfGdnCo, kPfGdnCo, kPfGdnCo, n_qkv * 16u);
            constexpr uint32_t strip_b = M_sc * 64u;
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
                            if (p == 0u) noc0_write_nb(dc, dst_addr, src_l1, strip_b);
                            else { noc1_write_l1_nb(dc, dst_addr, src_l1, strip_b, wr1_sc); used_n1_sc = true; }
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
                    if ((vh & 1u) == 0u) noc0_write_nb(dc, da, src_l1, strip_b);
                    else { noc1_write_l1_nb(dc, da, src_l1, strip_b, wr1_sc); used_n1_sc = true; }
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
                const uint32_t z_dst = kPfGdnZ + s_idx * (32u * 64u);
                noc0_write_nb(c.all_coords[base_rank], z_dst, qkvz_l1 + (i * R_sc) * 64u, r_mid * 64u);
                noc1_write_l1_nb(c.all_coords[base_rank + 8u], z_dst, qkvz_l1 + (i * R_sc + r_mid) * 64u,
                                 r_mid * 64u, wr1_z);
                used_n1_z = true;
            }
            if (used_n1_z) noc1_wait_writes(wr1_z);
        }
        noc0_wait_writes();
        sync_chip();
        const uint32_t t_wy0 = wall_clock();
        if (rank == 0u) g_pf_sub[5] += (t_wy0 - ((ph == 0u) ? tg1 : t_p0));

        if (c.bank_sub < 12u) {
            const uint32_t lh = c.bank_sub / 3u;
            const uint32_t vs = c.bank_sub % 3u;
            const uint32_t vh = bank * 4u + lh;
            const uint32_t v0 = (vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u);
            const uint32_t vn = (vs == 2u) ? 32u : 48u;
            const uint32_t n_vb = vn >> 2;
            const uint32_t tot_sb = vn * 512u;
            const uint32_t slice_off_b = (vs == 0u) ? 0u : ((vs == 1u) ? (64u * 48u * 4u) : (64u * 96u * 4u));
            if (ph == 0u) {
                noc0_read_fast(c.dram_noc0, L.mix_aux2_dram, Q4_AUX_L1_ADDR + 0x1000u, 768u);
            }
            const float nea = ((const float *)(Q4_AUX_L1_ADDR + 0x1000u))[vh];
            const float dtb = ((const float *)(Q4_AUX_L1_ADDR + 0x1080u))[vh];
            const uint32_t s_dram = c.gdn_state_base + slot * c.gdn_slot_stride +
                                    L.sub_idx * Q4_GDN_LAYER_STATE_BANK + lh * Q4_GDN_HEAD_STATE_BYTES + v0 * 512u;
            if (is_first && ph == 0u) {
                noc0_read_fast(c.dram_noc0, s_dram, Q4_W_RING_ADDR, tot_sb);
                volatile Q4Mailbox &m = mb();
                m.w_ring_slots = 4u;
                m.x_act_addr = Q4_W_RING_ADDR;
                m.out_base_l1 = kPfGdnS;
                m.num_strips = n_vb;
                m.vec_stride1 = 0u;
                pf_workers_wait(pf_workers_go_async(17u));
            }
            const uint32_t wy = Q4_W_RING_ADDR;
            const uint32_t n_v_st = vn >> 4;
            const uint32_t rg_v = vn >> 3;
            for (uint32_t r_base = 0u; r_base < 64u; r_base += 32u) {
                const bool has_next = (r_base == 0u);
                {
                    auto *wb = (volatile uint32_t *)(wy + 0x91C0u);
                    wb[0] = 0u; wb[1] = 0u; wb[2] = 0u; wb[3] = 0u;
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 5u;
                    m.x_sub_stride = wy;
                    m.vec_src0 = ab_l1;
                    m.vec_src1 = gl_rv::f32_bits(nea);
                    m.vec_out = gl_rv::f32_bits(dtb);
                    m.num_strips = vh;
                    m.vec_stride0 = r_base;
                    pf_workers_wait(pf_workers_go_async(17u));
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
                    pf_workers_wait(pf_workers_go_async(17u));
                }
                run_mvmul_mt_l1(wy + 0xA200u, 1u, 1u, 512u, Q4_WFMT_BF16_NT, 2u, wy + 0xA000u, wy + 0xB000u);
                run_sfpu_sigmul(wy + 0xB000u, wy + 0xB000u, wy + 0xA600u, 4u, 10u);
                run_mvmul_mt_l1(wy + 0xA600u, 1u, 1u, 512u, Q4_WFMT_BF16_NT, 2u, wy + 0xA400u, wy + 0xB000u);
                run_sfpu_sigmul(wy + 0xB000u, wy + 0xB000u, wy + 0x13200u, 4u, 10u);
                run_mvmul_mt_l1(wy + 0x14000u, n_v_st, 2u, 2u * 512u, Q4_WFMT_BF16_NT, 4u, wy + 0x13000u, Q4_LOCAL_OUT_ADDR);
                run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, Q4_LOCAL_OUT_ADDR, wy + 0xF000u, n_v_st * 8u, 10u);
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 8u;
                    m.x_sub_stride = wy;
                    m.num_strips = vn;
                    pf_workers_wait(pf_workers_go_async(17u));
                }
                run_mvmul_mt_l1(wy + 0xF000u, n_v_st, 2u, 2u * 512u, Q4_WFMT_BF16_NT, 4u, wy + 0xE000u, Q4_LOCAL_OUT_ADDR);
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 2u;
                    m.x_sub_stride = wy;
                    m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                    m.out_base_l1 = kPfGdnOutH + slice_off_b + r_base * vn * 4u;
                    m.num_strips = vn;
                    m.num_sub = 32u;
                    m.num_rows = 32u;
                    pf_workers_wait(pf_workers_go_async(17u));
                }
                run_mvmul_mt_l1(wy + 0x11000u, 8u, 2u, 2u * 512u, Q4_WFMT_BF16_NT, rg_v, wy + 0x10000u, Q4_LOCAL_OUT_ADDR);
                {
                    const uint32_t eg_bits = *(const uint32_t *)(wy + 0x9180u);
                    run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kPfGdnS, wy + 0x6000u, n_v_st, 11u, has_next ? 1u : 0u, eg_bits);
                }
            }
            if (is_last && ph == 1u) {
                {
                    volatile Q4Mailbox &m = mb();
                    m.w_ring_slots = 4u;
                    m.x_act_addr = kPfGdnS;
                    m.out_base_l1 = Q4_W_RING_ADDR;
                    m.num_strips = n_vb;
                    m.vec_stride1 = 1u;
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
            if (vs != 0u) noc0_write_nb(ldr0, kPfGdnOutH + slice_off_b, kPfGdnOutH + slice_off_b, r_mid * vn * 4u);
            if (vs != 1u) noc0_write_nb(ldr1, kPfGdnOutH + slice_off_b + r_mid * vn * 4u,
                                        kPfGdnOutH + slice_off_b + r_mid * vn * 4u, r_mid * vn * 4u);
            noc0_wait_writes();
        }
        sync_chip();
        const uint32_t t_wy1 = wall_clock();
        if (rank == 0u) g_pf_sub[6] += (t_wy1 - t_wy0);

        if (c.bank_sub < 12u) {
            const uint32_t vs = c.bank_sub % 3u;
            if (vs < 2u) {
                const uint32_t r_s = (vs == 0u) ? 0u : r_mid;
                volatile Q4Mailbox &m = mb();
                m.w_ring_slots = 4u; // pure u32 transpose + nw_bcast -> fused HW SFPU mode 17!
                m.x_act_addr = kPfGdnOutH;
                m.w_base_l1 = Q4_AUX_L1_ADDR + 0x1100u;
                m.out_base_l1 = Q4_W_RING_ADDR + 0x00000u;
                m.vec_out = Q4_W_RING_ADDR + 0x04000u;
                m.num_strips = r_s;
                pf_workers_wait(pf_workers_go_async(14u));
                run_sfpu_sigmul(Q4_W_RING_ADDR + 0x00000u, kPfGdnZ, (ph == 0u) ? kPfPairCo0 : kPfGdnCo,
                                1u, 17u, 1u, Q4_W_RING_ADDR + 0x04000u);
                gdn_r_s = r_s;
                gdn_has_tx = true;
            }
        }
        if (ph == 0u) sync_chip();
        if (rank == 0u) g_pf_sub[7] += (wall_clock() - t_wy1);
    }

    // 4. 2-PASS gdn.out (2 x 128-tile halves, 1 DRAM weight read for 128 rows!) -> fused inject+ss into kPfXHc & kPfXHc1!
    const uint32_t tg_o0 = wall_clock();
    uint32_t os0 = 0u, os1 = 0u;
    my_bank_range(Q4_DIM_SPB, os0, os1);
    const uint32_t ds_n = os1 - os0;
    for (uint32_t half = 0u; half < 2u; ++half) {
        if (gdn_has_tx && ((bank >> 2) == half)) {
            const uint32_t lh = c.bank_sub / 3u;
            const uint32_t l_vh = (bank & 3u) * 4u + lh;
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            for (uint32_t t = 0u; t < 8u; ++t) {
                noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + (l_vh * 8u + t) * x_tile_b + gdn_r_s * 32u,
                              kPfPairCo0 + t * 32u * 32u, 32u * 32u);
                noc1_write_l1_nb(c.core0_noc0, kPfXAct1 + (l_vh * 8u + t) * x_tile_b + gdn_r_s * 32u,
                                 kPfGdnCo + t * 32u * 32u, 32u * 32u, wr1);
            }
            noc0_wait_writes();
            noc1_wait_writes(wr1);
        }
        sync_chip_mcast_pair(Q4_X_ACT_ADDR, kPfXAct1, 128u * x_tile_b);
        run_mvmul_mt_range(c.dram_noc0, L.mix_out_dram + half * (128u * wfmt_tb(L.mix_out_fmt)), os0, os1, 128u,
                           Q4_GDN_OUT_DIM * wfmt_mul(L.mix_out_fmt), L.mix_out_fmt, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, half, 0u, kPfXAct1);
        if (half == 0u) sync_chip();
    }
    pf_inject_hc(64u, 64u, 0u, Q4_AUX_L1_ADDR + 0x5000u, kPfXHc, kPfInj, Q4_LOCAL_OUT_ADDR);
    pf_inject_hc(64u, 64u, 0u, Q4_AUX_L1_ADDR + 0x5400u, kPfXHc1, kPfInj1, Q4_LOCAL_OUT_ADDR + ds_n * 4096u);
    if (rank == 0u) g_pf_sub[7] += (wall_clock() - tg_o0);
}

// Paired 128-token Full Attention (2-pass MVMUL_MT for qkvg and fa.o -> halves FA weight DRAM reads!):
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_fa_pair(const volatile Q4LayerDesc &L, uint32_t sc0,
                                                                  uint32_t pos_sc0) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    constexpr uint32_t M_sc = 64u, rg = 8u, x_tile_b = 2048u;

    // 1. 2-PASS Merged qkvg (72 spb, 1 DRAM read for 128 rows!)
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(72u, s0, s1);
    const uint32_t n_s = s1 - s0;
    run_mvmul_mt_range(c.dram_noc0, L.mix_proj_dram, s0, s1, Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.mix_proj_fmt),
                       L.mix_proj_fmt, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 0u, 0u, kPfXAct1);
    // Stage h=1 qkvg (<= 5 strips * 4 KiB = 20 KiB) at Q4_LOCAL_OUT_ADDR + 0x11000u (disjoint from split-KV <= 66.5 KiB!)
    copy_u32(Q4_LOCAL_OUT_ADDR + 0x11000u, Q4_LOCAL_OUT_ADDR + n_s * 4096u, (n_s * 4096u) >> 2);
    sync_chip(); // Wait for ALL 120 cores to finish reading kPfXAct1 (0x28000..0x68000) before qkvg scatter writes kPfFaQIn/Gate!

    // 2. Run existing 64-token FlashAttention body for ph=0 then ph=1!
    //    ph=0 outputs 32 KiB BF16 QIn -> Q4_X_ACT_ADDR + 0x48000u (disjoint from split-KV 0..0x41000 & X_ACT 0..0x40000!)
    //    ph=1 reads qkvg from Q4_LOCAL_OUT_ADDR + 0x11000u and outputs 32 KiB BF16 QIn -> Q4_W_RING_ADDR + 0x78000u
    //    (100% disjoint from kPfXAct1 0x28000..0x68000 during fa.o half=0 mcast!)
    constexpr uint32_t kFaPairOut0 = Q4_X_ACT_ADDR + 0x48000u;
    constexpr uint32_t kFaPairOut1 = Q4_W_RING_ADDR + 0x78000u; // kPfFaQTile (32 KiB, disjoint from kPfFaOAcc & kPfXAct1!)
    for (uint32_t ph = 0u; ph < 2u; ++ph) {
        const uint32_t qkvg_src = (ph == 0u) ? Q4_LOCAL_OUT_ADDR : (Q4_LOCAL_OUT_ADDR + 0x11000u);
        const uint32_t bf16_dst = (ph == 0u) ? kFaPairOut0 : kFaPairOut1;
        pf_run_fa(L, sc0 + ph, M_sc, rg, pos_sc0 + ph * 64u, qkvg_src, bf16_dst);
        sync_chip(); // ph=0: protect kPfFaOAcc; ph=1: protect Core 0's kPfFaGate (0x58000) from kPfXAct1 gather!
    }

    // 3. 2-PASS fa.o (2 x 128-tile halves, 1 DRAM read for 128 rows!) -> fused inject+ss into kPfXHc & kPfXHc1!
    uint32_t os0 = 0u, os1 = 0u;
    my_bank_range(Q4_DIM_SPB, os0, os1);
    const uint32_t ds_n = os1 - os0;
    for (uint32_t half = 0u; half < 2u; ++half) {
        if (rank >= half * 8u && rank < (half + 1u) * 8u) {
            const uint32_t lh = rank - half * 8u;
            constexpr uint32_t tb = 16u * x_tile_b; // 32 KiB
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            for (uint32_t off = 0u; off < tb; off += 16384u) {
                noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + lh * tb + off, kFaPairOut0 + off, 16384u);
                noc1_write_l1_nb(c.core0_noc0, kPfXAct1 + lh * tb + off, kFaPairOut1 + off, 16384u, wr1);
            }
            noc0_wait_writes();
            noc1_wait_writes(wr1);
        }
        sync_chip_mcast_pair(Q4_X_ACT_ADDR, kPfXAct1, 128u * x_tile_b);
        run_mvmul_mt_range(c.dram_noc0, L.mix_out_dram + half * (128u * wfmt_tb(L.mix_out_fmt)), os0, os1, 128u,
                           Q4_FA_Q_DIM * wfmt_mul(L.mix_out_fmt), L.mix_out_fmt, rg, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, half, 0u, kPfXAct1);
        if (half == 0u) sync_chip();
    }
    pf_inject_hc(64u, 64u, 0u, Q4_AUX_L1_ADDR + 0x5000u, kPfXHc, kPfInj, Q4_LOCAL_OUT_ADDR);
    pf_inject_hc(64u, 64u, 0u, Q4_AUX_L1_ADDR + 0x5400u, kPfXHc1, kPfInj1, Q4_LOCAL_OUT_ADDR + ds_n * 4096u);
}

// Paired 128-token Router + Shared Expert (2-pass MVMUL_MT for router, shared_gu, shared_dn -> halves DRAM weight reads!):
[[gnu::noinline, gnu::optimize("Os")]] static void pf_run_router_and_shared_pair(const volatile Q4LayerDesc &L,
                                                                                 uint32_t sc0) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    constexpr uint32_t M_sc = 64u, rg = 8u, x_tile_b = 2048u;
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;

    // 1. Save mixed[sc0] & mixed[sc0+1] to local DRAM Q4_PF_MIXED_BASE + inj[sc0..sc0+1] to Q4_PF_INJ_BASE!
    const uint32_t tr0 = wall_clock();
    if (c.bank_sub < 8u) {
        const uint32_t vc_m = bank & 3u;
        const uint32_t t0 = bank * 16u;
        uint32_t wr_m = PHYS_RD32(kNoc1WrAck);
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            const uint32_t x_src = (ph == 0u) ? Q4_X_ACT_ADDR : kPfXAct1;
            for (uint32_t r = c.bank_sub; r < M_sc; r += 8u) {
                const uint32_t tok = (sc0 + ph) * 64u + r;
                const uint32_t buf_l1 = Q4_AUX_L1_ADDR + ((r >> 3) & 1u) * 512u;
                if (ph > 0u || r >= 16u) noc1_wait_writes(wr_m);
                auto *dst_m = (uint32_t *)buf_l1;
                const uint32_t row_off = r * 32u;
                for (uint32_t t = 0u; t < 16u; ++t) {
                    const auto *s = (const uint32_t *)(x_src + (t0 + t) * x_tile_b + row_off);
                    uint32_t *d = dst_m + t * 8u;
                    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
                    d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
                }
                FENCE();
                noc1_write_nb(c.dram_noc1, c.scratch_dram_addr + Q4_PF_MIXED_BASE + tok * 512u, buf_l1, 512u, wr_m, vc_m);
            }
        }
        noc1_wait_writes(wr_m);
    }
    if (c.bank_sub == 0u) {
        noc1_write_sync(c.dram_noc1, c.scratch_dram_addr + Q4_PF_INJ_BASE + sc0 * 1024u, kPfInj, 1024u, bank & 3u);
        noc1_write_sync(c.dram_noc1, c.scratch_dram_addr + Q4_PF_INJ_BASE + (sc0 + 1u) * 1024u, kPfInj1, 1024u, bank & 3u);
    }

    // 2. 2-PASS Router + Shared GU + Shared Gate (all in parallel across 96 cores!)
    const uint32_t tr1 = wall_clock();
    if (c.core_rank == 0u) g_pf_sub[8] += (tr1 - tr0);
    constexpr uint32_t kPfRtrTokL1_0 = Q4_AUX_L1_ADDR + 0x3000u; // 1,024 B: h=0
    constexpr uint32_t kPfSgTokL1_0  = Q4_AUX_L1_ADDR + 0x3400u; //   128 B: h=0
    constexpr uint32_t kPfRtrTokL1_1 = Q4_AUX_L1_ADDR + 0x4000u; // 1,024 B: h=1
    constexpr uint32_t kPfSgTokL1_1  = Q4_AUX_L1_ADDR + 0x4400u; //   128 B: h=1
    if (c.bank_sub == 0u || c.bank_sub == 1u || c.bank_sub == 4u || c.bank_sub == 5u) {
        const uint32_t s = c.bank_sub & 1u;
        const uint32_t q = (c.bank_sub >= 4u) ? 1u : 0u;
        const uint32_t rg0 = q * 4u;
        run_mvmul_mt_range(c.dram_noc0, L.moe_router_dram, s, s + 1u, Q4_DIM >> 4, Q4_DIM * 32u,
                           Q4_WFMT_BF16_T, 4u, Q4_X_ACT_ADDR + rg0 * 256u, Q4_LOCAL_OUT_ADDR,
                           0u, rg, kPfXAct1 + rg0 * 256u);
        const uint32_t g = s * 8u + bank;
        const uint32_t r0 = rg0 * 8u;
        uint32_t wr1_r = PHYS_RD32(kNoc1WrAck);
        for (uint32_t r = r0; r < r0 + 32u; ++r) {
            noc0_write_nb(c.all_coords[r], kPfRtrTokL1_0 + g * 64u, Q4_LOCAL_OUT_ADDR + (r - r0) * 64u, 64u);
            noc1_write_l1_nb(c.all_coords[r], kPfRtrTokL1_1 + g * 64u, Q4_LOCAL_OUT_ADDR + 2048u + (r - r0) * 64u, 64u, wr1_r);
        }
        noc0_wait_writes();
        noc1_wait_writes(wr1_r);
    } else if (c.bank_sub == 2u || c.bank_sub == 3u || c.bank_sub == 6u || c.bank_sub == 7u) {
        const uint32_t half = c.bank_sub & 1u;
        const uint32_t q = (c.bank_sub >= 6u) ? 1u : 0u;
        const uint32_t rg0 = q * 4u;
        constexpr uint32_t x_tb_sub = 4u * 256u;
        run_mvmul_mt_range(c.dram_noc0, L.moe_shared_gu_dram, half * 4u, half * 4u + 4u, Q4_DIM >> 4,
                           Q4_DIM * wfmt_mul(L.shared_fmt), L.shared_fmt, 4u, Q4_X_ACT_ADDR + rg0 * 256u, Q4_LOCAL_OUT_ADDR,
                           0u, rg, kPfXAct1 + rg0 * 256u);
        FENCE();
        run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, Q4_LOCAL_OUT_ADDR, Q4_AUX_L1_ADDR + 0x2000u, 8u, 3u, 2u);
        run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR + 4u * 2048u, Q4_LOCAL_OUT_ADDR + 4u * 2048u, Q4_AUX_L1_ADDR + 0x2800u, 8u, 3u, 2u);
        uint32_t wr1_sh = PHYS_RD32(kNoc1WrAck);
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            const uint32_t gp = (half * 2u + pl) * 8u + bank;
            noc0_write_nb(c.core0_noc0, kPfPairShH0 + gp * x_tile_b + rg0 * 256u,
                          Q4_AUX_L1_ADDR + 0x2000u + pl * x_tb_sub, x_tb_sub);
            noc1_write_l1_nb(c.core0_noc0, kPfPairShH1 + gp * x_tile_b + rg0 * 256u,
                             Q4_AUX_L1_ADDR + 0x2800u + pl * x_tb_sub, x_tb_sub, wr1_sh);
        }
        noc0_wait_writes();
        noc1_wait_writes(wr1_sh);
    } else if (c.bank_sub >= 8u && c.bank_sub < 12u) {
        const uint32_t sg_id = c.bank_sub - 8u;
        const uint32_t r0 = sg_id * 16u;
        noc0_read_fast(c.dram_noc0, L.moe_shared_gate_dram, Q4_W_RING_ADDR, Q4_DIM_SPB * 64u);
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            volatile Q4Mailbox &m = mb();
            m.x_act_addr = (ph == 0u) ? Q4_X_ACT_ADDR : kPfXAct1;
            m.w_base_l1 = Q4_W_RING_ADDR;
            m.out_base_l1 = Q4_AUX_L1_ADDR + 0x2000u;
            m.w_ring_slots = bank;
            m.w_ring_stride = x_tile_b;
            m.num_strips = r0;
            m.num_sub = r0 + 16u;
            pf_workers_wait(pf_workers_go_async(18u));
            const uint32_t sg_dst = (ph == 0u) ? kPfSgTokL1_0 : kPfSgTokL1_1;
            for (uint32_t r = r0; r < r0 + 16u; ++r) {
                noc0_write_nb(c.all_coords[r], sg_dst + bank * 16u, Q4_AUX_L1_ADDR + 0x2000u + (r - r0) * 16u, 16u);
            }
            noc0_wait_writes();
        }
    }
    sync_chip();
    if (c.core_rank == 0u) g_pf_sub[9] += (wall_clock() - tr1);

    // 2b. 64-core PARALLEL Top-8 + softmax + shared_gate for BOTH ph=0 and ph=1!
    if (c.core_rank < 64u) {
        const uint32_t r = c.core_rank;
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            const auto *logits = (const float *)(ph == 0u ? kPfRtrTokL1_0 : kPfRtrTokL1_1);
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
            const uint32_t sg_src = (ph == 0u) ? kPfSgTokL1_0 : kPfSgTokL1_1;
            for (uint32_t b = 0u; b < 8u; ++b) sgt += ((const float *)(sg_src + b * 16u))[0];
            const float sgv = fast_sigmoid_bf16(sgt);
            rt->shared_gate = sgv;
            auto *sg_tx = (float *)(Q4_AUX_L1_ADDR + 0x3580u);
            sg_tx[0] = sgv; sg_tx[1] = 0.0f; sg_tx[2] = 0.0f; sg_tx[3] = 0.0f;
            FENCE();
            noc1_write_sync(ch0_w, c.scratch_dram_addr + Q4_PF_ROUTE_BASE + ((sc0 + ph) * 64u + r) * sizeof(Q4PfRoute),
                            Q4_AUX_L1_ADDR + 0x3500u, sizeof(Q4PfRoute), r & 3u);
            noc0_write_nb(c.core0_noc0, Q4_REDUCE_BUF_ADDR + (ph * 64u + r) * 16u, Q4_AUX_L1_ADDR + 0x3580u, 16u);
            noc0_wait_writes();
        }
    }
    sync_chip_then_root([&]() {
        auto *sh_g0 = (float *)kPfShGate;
        auto *sh_g1 = (float *)kPfShGate1;
        for (uint32_t r = 0u; r < 64u; ++r) {
            sh_g0[r] = ((const float *)(Q4_REDUCE_BUF_ADDR + r * 16u))[0];
            sh_g1[r] = ((const float *)(Q4_REDUCE_BUF_ADDR + (64u + r) * 16u))[0];
        }
        FENCE();
        noc0_mcast_all(kPfPairShH0, kPfPairShH0, 128u * 1024u);
        noc0_mcast_all(kPfShGate, kPfShGate, 256u);
        noc0_mcast_all(kPfShGate1, kPfShGate1, 256u);
    });
    const uint32_t tr2 = wall_clock();

    // 3. 2-PASS shared_dn (1 DRAM read for 128 rows!) -> inject into kPfXHc & kPfXHc1!
    run_mvmul_mt_range(c.dram_noc0, L.moe_shared_dn_dram, ds0, ds1, Q4_MOE_INTER >> 4, Q4_MOE_INTER * wfmt_mul(L.shared_fmt),
                       L.shared_fmt, rg, kPfPairShH0, Q4_LOCAL_OUT_ADDR, 0u, 0u, kPfPairShH1);
    pf_inject_hc(64u, 64u, kPfShGate, 0u, kPfXHc, kPfInj, Q4_LOCAL_OUT_ADDR);
    pf_inject_hc(64u, 64u, kPfShGate1, 0u, kPfXHc1, kPfInj1, Q4_LOCAL_OUT_ADDR + ds_n * 4096u);
    if (c.core_rank == 0u) g_pf_sub[10] += (wall_clock() - tr2);
}
