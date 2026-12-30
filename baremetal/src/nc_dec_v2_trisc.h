// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage 5A v2 Decode-only 3-TRISC kernels (included ONLY by src/worker_nc_dec.cpp).
// Uses TRISC1's expanded 52 KiB window (src/worker_5r_dec.ld) without touching shared prefill headers.
#pragma once

#include <stdint.h>

#include "nc_dsa_trisc.h"
#include "nc_gdp_trisc.h"
#include "nc_vec_trisc.h"

namespace nc_dec_v2_trisc {

#if NC_TRISC_IDX == 0

// Batched 40-slot (or arbitrary count >= 1) exact sequential FP32 sum of 48-row (768-float = 3,072 B) vectors.
// Unpacks 8 slots in batch 0 (384 Dst rows) then up to 7 slots per batch (rows 48..383) -> 6 batches vs 39!
[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_red40_trisc0() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t count = d.count;
    const uint32_t src0 = d.src0_l1;

    nc_vec_trisc::vec_sem_init(d, seq);
    nc_vec_trisc::unpack0_cfg_f32_direct();

    const uint32_t n0 = (count < 8u) ? count : 8u;
    nc_vec_trisc::unpack0_f32_to_dst(src0, n0 * 12u, 0u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

    for (uint32_t k = n0; k < count; k += 7u) {
        const uint32_t nb = ((count - k) < 7u) ? (count - k) : 7u;
        tensix_instruction(
            TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        nc_vec_trisc::unpack0_f32_to_dst(src0 + k * 3072u, nb * 12u, 48u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    }
}

// ============================================================================
// Decode-only DSA Indexer V2 (NC_WCMD_DSA_IDX_V2) - TRISC0
// Single-pass K_idx + interleaved Q_idx unpack (2x fewer K_idx & Q_idx unpacks at n_grp==2!).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_v2_trisc0() {
    volatile NcTensixOpDesc &d = nc_dsa_trisc::op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
    const uint32_t n_grp = d.n_grp;
    const bool q_interleaved = (n_grp == 2u);
    const uint32_t q_l1 = d.q_l1;
    const uint32_t ring_base = d.ring_base;
    const uint32_t ring_stride = d.ring_stride;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);

    tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));

    // Unpack w_idx [16 rows x 16 cols] FP32 (4 blocks = 1024 B) directly into Dst[128..143].
    nc_dsa_trisc::unpack0_cfg_f32_direct();
    nc_dsa_trisc::unpack0_f32_to_dst(d.aux_l1, 4u, 128u);
    nc_dsa_trisc::wait_tensix(WAIT_UNPACK0);

    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
    nc_dsa_trisc::wrcfg_reg(112u, ((q_interleaved ? 1024u : 512u) << 16) | 0x10u | bf16);
    nc_dsa_trisc::wrcfg_reg(120u, bf16);
    nc_dsa_trisc::wrcfg_reg(121u, 0x03u);
    nc_dsa_trisc::set_base_pipelined(L1Base::Unpack1, q_l1);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    tensix_instruction(TT_OP_SETADCXX(2u, q_interleaved ? 1023u : 511u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    nc_dsa_trisc::wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    uint32_t cur_fmt = 2u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        while (d.w_ready <= s) {
            FENCE();
        }
        const uint32_t slot = s & 3u;
        const uint32_t is_bf16 = d.slot_flags[slot] & 1u;
        if (is_bf16 != cur_fmt) {
            const uint32_t df = is_bf16 ? bf16 : uint32_t(DataFormat::BFP8);
            nc_dsa_trisc::unpack0_cfg_mat(df, 8u, true);
            cur_fmt = is_bf16;
        }
        const uint32_t k_addr = ring_base + slot * ring_stride;
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        nc_dsa_trisc::set_base_pipelined(L1Base::Unpack0, k_addr);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        // 2 quads = 8 faces = 128 dims (single pass for both n_grp == 1 and interleaved n_grp == 2!)
        for (uint32_t q = 0u; q < 2u; ++q) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        nc_dsa_trisc::wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        d.w_free = s + 1u;
        FENCE();
    }
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

// ============================================================================
// Decode-only Resident-Dst Sparse MQA V2 (NC_WCMD_DSA_MQA_V2) - TRISC0
// Zero per-block mask unpack (bitmask LUT unpacked ONCE into Dst[128..143]),
// cached unp0_mat_df across all BFP8 blocks, dead row-group skipping!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_v2_trisc0() {
    volatile NcTensixOpDesc &d = nc_dsa_trisc::op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
    const uint32_t n_grp = d.n_grp;
    const bool half_rows = ((d.normalize_bf16 & 2u) != 0u) && (n_grp == 1u);
    const bool q_interleaved = ((d.normalize_bf16 & 4u) != 0u) && (n_grp == 2u);
    const uint32_t q_l1 = d.q_l1;
    const uint32_t p_l1 = d.aux_l1;
    const uint32_t ring_base = d.ring_base;
    const uint32_t ring_stride = d.ring_stride;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t tf32 = uint32_t(DataFormat::TF32);

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_PHASE_A_DONE));

    // Unpack 16x16 bitmask LUT (0x3F800000 | (1u << col)) ONCE into Dst[128..143] via aux_l1 (1,024 B),
    // eliminating 100% of per-block mask_f32 unpacks & unp0_mat_df thrashing!
    {
        auto *lut = (uint32_t *)(uintptr_t)p_l1;
        for (uint32_t r = 0u; r < 16u; ++r) {
            uint32_t *row = lut + r * 16u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                row[c] = 0x3F800000u | (1u << c);
            }
        }
        FENCE();
        nc_dsa_trisc::unpack0_cfg_f32_direct();
        nc_dsa_trisc::unpack0_f32_to_dst(p_l1, 4u, 128u);
        nc_dsa_trisc::wait_tensix(WAIT_UNPACK0);
    }

    nc_dsa_trisc::unpack1_cfg_bf16();
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    nc_dsa_trisc::wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    // Clear per-block alpha handshake slots inside aux_l1 + [2048..2079] (< 4 KiB kAuxL1) before releasing TRISC1/2.
    *(volatile uint32_t *)(uintptr_t)(p_l1 + 2048u) = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        *(volatile uint32_t *)(uintptr_t)(p_l1 + 2064u + i * 4u) = 0u;
    }
    FENCE();

    d.sem_init_done = seq;
    FENCE();

    uint32_t unp0_mat_df = 0xFFFFFFFFu;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        while (d.w_ready <= s) {
            FENCE();
        }
        const uint32_t slot = s & 3u;
        const uint32_t flags = d.slot_flags[slot];
        const uint32_t is_bf16 = flags & 1u;
        const uint32_t raw_rg = (flags >> 2) & 3u;
        const uint32_t rg_mask = (raw_rg != 0u) ? raw_rg : ((n_grp == 2u) ? 3u : 1u);
        const uint32_t slot_base = ring_base + slot * ring_stride;
        const uint32_t df = is_bf16 ? bf16 : uint32_t(DataFormat::BFP8);

        // Phase A: K (16 faces, transpose=1) & Q (16 faces, BF16) — unp0_mat_df stays cached across all BFP8 blocks!
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        nc_dsa_trisc::wrcfg_reg(1u, (df << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
        if (unp0_mat_df != df) {
            nc_dsa_trisc::wrcfg_reg(18u, 1u);
            nc_dsa_trisc::wrcfg_reg(64u, (16u << 16) | 0x10u | df);
            nc_dsa_trisc::wrcfg_reg(65u, (16u << 16) | 16u);
            nc_dsa_trisc::wrcfg_reg(73u, 0x03u);
            nc_dsa_trisc::wrcfg_reg(86u, (16u << 16) | 16u);
            TTI_SETC16(5u, 4u);
            unp0_mat_df = df;
        }
        nc_dsa_trisc::wrcfg_reg(72u, df | (1u << 8));
        if (s > 0u || q_interleaved) {
            nc_dsa_trisc::wrcfg_reg(112u, ((q_interleaved ? 1024u : 512u) << 16) | 0x10u | bf16);
            nc_dsa_trisc::wrcfg_reg(120u, bf16);
        }
        nc_dsa_trisc::set_base_pipelined(L1Base::Unpack0, slot_base);
        nc_dsa_trisc::set_base_pipelined(L1Base::Unpack1, q_l1);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        tensix_instruction(TT_OP_SETADCXX(2u, q_interleaved ? 1023u : 511u, 0u));
        const uint32_t g_passes = q_interleaved ? 1u : n_grp;
        for (uint32_t g = 0u; g < g_passes; ++g) {
            if (g > 0u) {
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                nc_dsa_trisc::set_base_pipelined(L1Base::Unpack0, slot_base);
                nc_dsa_trisc::set_base_pipelined(L1Base::Unpack1, q_l1 + g * 4096u);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
                TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }

        // Wait for TRISC1 Phase A FPU completion, then pre-configure Phase C (V + P) & pre-unpack V quad 0
        // completely hidden behind TRISC1 Phase B softmax & TRISC2 P packing!
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_PHASE_A_DONE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_PHASE_A_DONE));
        const uint32_t v_addr = slot_base + (is_bf16 ? 8192u : 4352u);
        const uint32_t p_xend = half_rows ? 63u : ((rg_mask == 3u) ? 255u : 127u);
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        nc_dsa_trisc::wrcfg_reg(1u, (df << 17) | (tf32 << 21) | (fp32 << 25) | (1u << 29));
        nc_dsa_trisc::wrcfg_reg(72u, df);
        nc_dsa_trisc::wrcfg_reg(112u, (512u << 16) | 0x10u | fp32);
        nc_dsa_trisc::wrcfg_reg(120u, tf32);
        nc_dsa_trisc::set_base_pipelined(L1Base::Unpack0, v_addr);
        nc_dsa_trisc::set_base_pipelined(L1Base::Unpack1, p_l1);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        tensix_instruction(TT_OP_SETADCXX(2u, p_xend, 0u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);

        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        for (uint32_t q = 1u; q < 4u; ++q) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        nc_dsa_trisc::wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        d.w_free = s + 1u;
        FENCE();
    }
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

// ============================================================================
// GDP V2: 2-Window Batched Multi-User Conv1D + SiLU (Zero-Copy) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_conv_v2_trisc0() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t in_stride = d.p3;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);

    nc_gdp_trisc::unpack0_cfg_f32_direct(true);
    nc_vec_trisc::unpack0_f32_to_dst(d.addr0, 4u, 0u);
    nc_gdp_trisc::wait_tensix(WAIT_UNPACK0);
    nc_gdp_trisc::unpack0_cfg_bf16_srca(true);
    d.sem_init_done = seq;
    FENCE();

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        const uint32_t in_toks = (wi == 0u) ? (d.p1 & 0xFFFFu) : (d.p1 >> 16);
        const uint32_t in_rows = in_toks * 4u;
        while (d.w_ready <= wi) {
            FENCE();
        }
        FENCE();
        nc_gdp_trisc::unpack0_bf16_chunks_fast(d.addr1 + wi * in_stride, in_rows);
        nc_gdp_trisc::wait_tensix(WAIT_UNPACK0);
    }
    nc_gdp_trisc::unpack_cleanup();
}

// ============================================================================
// GDP V2: Batched Per-Head d/beta Activation (runs ONCE on 6 DB cores) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_act_trisc0() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_act = d.p0;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    nc_gdp_trisc::unpack0_cfg_f32_direct(false);
    nc_vec_trisc::unpack0_f32_to_dst(d.addr0, n_act * 2u, 0u);
    nc_gdp_trisc::wait_tensix(WAIT_UNPACK0);
    nc_gdp_trisc::unpack_cleanup();
    d.sem_init_done = seq;
    FENCE();
}

// ============================================================================
// GDP V2: Fused Q/K L2Norm + Dual-Sub Householder SSM (Pre-Activated d/b) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_ssm_v2_trisc0() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nv = d.p0;
    const uint32_t last_toks = d.p3;
    const bool dual_sub = ((d.p5 & 2u) != 0u);
    const uint32_t state_l1 = d.addr0;
    const uint32_t qk_l1 = d.qk_l1;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);

    // Unpack resident S0 [nv, 128] FP32 into Dst[0 .. 8*nv - 1] in a SINGLE UNPACR (<= 32 blocks).
    nc_gdp_trisc::unpack0_cfg_f32_direct(true);
    nc_vec_trisc::unpack0_f32_to_dst(state_l1, nv * 2u, 0u);
    nc_gdp_trisc::wait_tensix(WAIT_UNPACK0);
    nc_gdp_trisc::unpack0_cfg_bf16_srca(true);
    d.sem_init_done = seq;
    FENCE();

    while (d.w_ready < 1u) {
        FENCE();
    }
    FENCE();

    // Stream Q, K0, K1, K2 (lo + hi, <= 16 rows each) with ONE wrcfg(65, rows).
    const uint32_t rows = last_toks * 4u;
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    nc_gdp_trisc::wrcfg_reg(65u, rows);
    for (uint32_t v = 0u; v < 4u; ++v) {
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            nc_gdp_trisc::set_base_pipelined(L1Base::Unpack0, qk_l1 + v * 0x1000u + hi * 0x800u);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, rows * 16u - 1u));
            tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
            TTI_SETADC(1u, 1u, 1u, 0u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
    }
    nc_gdp_trisc::wait_tensix(WAIT_UNPACK0);

    if (dual_sub) {
        // Poll w_ready < 3 while TRISC1 runs Sub 0 so S1 unpack + cfg + SEMPOST are queued in Tensix FIFO
        // behind SEMWAIT(NC_SEM_P_PACKED) with ZERO RV32I handshake bubble between Sub 0 and Sub 1!
        while (d.w_ready < 3u) {
            FENCE();
        }
        FENCE();
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        nc_gdp_trisc::unpack0_cfg_f32_direct(true);
        nc_vec_trisc::unpack0_f32_to_dst(d.addr3, nv * 2u, 0u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        nc_gdp_trisc::wait_tensix(WAIT_UNPACK0);
    }

    nc_gdp_trisc::unpack_cleanup();
}

// ============================================================================
// Track B V2: Streaming 3-chunk WIDE_WRITE_V2, WIDE_READ_V2, MOE_P3_V2 - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_wide_write_v2_trisc0() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t src0 = d.src0_l1;
    const uint32_t srcs[3] = {d.src1_l1, d.src2_l1, d.src3_l1};
    const auto *cfg = (const volatile NcFusedWwCfg *)(d.aux_l1 + 64u);
    const uint32_t norm_w_l1 = cfg->norm_w_l1;
    const bool stream_ar = (mode == 4u && d.count == 0x5A5Au);
    uint32_t ar_p[4] = {0u, 0u, 0u, 0u};
    if (mode == 4u) {
        for (uint32_t w = 0u; w < 4u; ++w) {
            ar_p[w] = cfg->ar_ptr[w];
        }
    }

    nc_vec_trisc::vec_sem_init(d, seq);
    nc_vec_trisc::unpack0_cfg_bf16_srca();

    auto unpack_64 = [](uint32_t addr) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        nc_vec_trisc::set_base_pipelined(L1Base::Unpack0, addr);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADC(1u, 0u, 2u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    };
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 64u * 16u - 1u));
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        const uint32_t off = ci << 11; // ci * 64 * 32 B = ci * 2,048 B
        if (stream_ar) {
            while (d.done_val <= ci) {
                FENCE();
            }
            FENCE();
        }
        if (mode == 3u) {
            unpack_64(src0 + off);
        } else {
            for (uint32_t w = 0u; w < 4u; ++w) {
                unpack_64(ar_p[w] + off);
            }
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            unpack_64(srcs[s] + off);
        }
    }
    tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
    if (d.count == 0xA5A5u) {
        while (d.done_val == 0u) {
            FENCE();
        }
        FENCE();
    }
    nc_vec_trisc::unpack0_cfg_f32_direct(false);
    nc_vec_trisc::unpack0_f32_to_dst(norm_w_l1, 48u, 192u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    nc_vec_trisc::wait_tensix(WAIT_UNPACK0);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_wide_read_v2_trisc0() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t n_rows = d.n_rows;
    const uint32_t src0 = d.src0_l1;
    const uint32_t src1 = d.src1_l1;
    const uint32_t src2 = d.src2_l1;
    const uint32_t src3 = d.src3_l1;

    nc_vec_trisc::vec_sem_init(d, seq);
    nc_vec_trisc::unpack0_cfg_bf16_srca();

    uint32_t last_nr = 0u;
    auto unpack_chunk = [&](uint32_t addr, uint32_t nr) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        nc_vec_trisc::set_base_pipelined(L1Base::Unpack0, addr);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        if (nr != last_nr) {
            tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nr * 16u - 1u));
            last_nr = nr;
        }
        TTI_SETADC(1u, 0u, 2u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    };
    for (uint32_t c0 = 0u; c0 < n_rows; c0 += 64u) {
        const uint32_t nr = (n_rows - c0 < 64u) ? (n_rows - c0) : 64u;
        const uint32_t off = c0 << 5;
        unpack_chunk(src0 + off, nr);
        unpack_chunk(src1 + off, nr);
        unpack_chunk(src2 + off, nr);
    }
    tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
    if (d.count == 0xA5A5u) {
        while (d.done_val == 0u) {
            FENCE();
        }
        FENCE();
    }
    nc_vec_trisc::unpack0_cfg_f32_direct(false);
    nc_vec_trisc::unpack0_f32_to_dst(src3, n_rows >> 2, 192u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    nc_vec_trisc::wait_tensix(WAIT_UNPACK0);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_p3_v2_trisc0() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t src0 = d.src0_l1;

    nc_vec_trisc::vec_sem_init(d, seq);
    nc_vec_trisc::unpack0_cfg_f32_direct();

    if (mode == 0u) {
        // 7 + (count - 7) batched FP32 unpack for 48-row (768-float) ExpOut reduction (count <= 10, REPLAY len <= 28!).
        const uint32_t count = d.count;
        const uint32_t stride0 = d.stride0;
        const uint32_t n0 = (count < 7u) ? count : 7u;
        if (stride0 == 3072u) {
            nc_vec_trisc::unpack0_f32_to_dst(src0, n0 * 12u, 0u);
        } else {
            for (uint32_t k = 0u; k < n0; ++k) {
                nc_vec_trisc::unpack0_f32_to_dst(src0 + k * stride0, 12u, k * 48u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        if (count > 7u) {
            const uint32_t n1 = count - 7u;
            tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
            if (stride0 == 3072u) {
                nc_vec_trisc::unpack0_f32_to_dst(src0 + 7u * 3072u, n1 * 12u, 48u);
            } else {
                for (uint32_t j = 0u; j < n1; ++j) {
                    nc_vec_trisc::unpack0_f32_to_dst(src0 + (7u + j) * stride0, 12u, 48u + j * 48u);
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        }
    } else {
        // mode == 1u: 4-chip FP32 AR + RNE BF16 + Latent RMSNorm (n_rows == 48).
        // Unpack norm_w -> Dst[192..239] FIRST (overlaps 100% with BRISC's first streaming NOC0 chip pull / ERISC AG!).
        const uint32_t src1 = d.src1_l1;
        const uint32_t ar_step = d.src2_l1;
        nc_vec_trisc::unpack0_f32_to_dst(src1, 12u, 192u);
        if (d.count == 0x5A5Au) {
            const uint32_t rot = d.p2_bits & 3u;
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                while (d.done_val <= ci) {
                    FENCE();
                }
                FENCE();
                const uint32_t chp = (ci + rot) & 3u;
                nc_vec_trisc::unpack0_f32_to_dst(src0 + chp * ar_step, 12u, chp * 48u);
            }
        } else if (ar_step == 3072u) {
            nc_vec_trisc::unpack0_f32_to_dst(src0, 48u, 0u);
        } else {
            for (uint32_t w = 0u; w < 4u; ++w) {
                nc_vec_trisc::unpack0_f32_to_dst(src0 + w * ar_step, 12u, w * 48u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    }
    nc_vec_trisc::wait_tensix(WAIT_UNPACK0);
}

#elif NC_TRISC_IDX == 1

[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_red40_trisc1() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t count = d.count;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    const uint32_t n0 = (count < 8u) ? count : 8u;
    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
    if (n0 > 1u) {
        for (uint32_t r = 0u; r < 48u; r += 4u) {
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, r + 2u));
            for (uint32_t k = 1u; k < n0; ++k) {
                const uint32_t base = k * 48u + r;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
                TTI_SFPADD(10u, 6u, 0u, 6u, 0u);
                TTI_SFPADD(10u, 7u, 1u, 7u, 0u);
            }
            tensix_instruction(TT_OP_SFPSTORE(6u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(7u, 3u, 0u, r + 2u));
        }
    }

    for (uint32_t k = n0; k < count; k += 7u) {
        const uint32_t nb = ((count - k) < 7u) ? (count - k) : 7u;
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        for (uint32_t r = 0u; r < 48u; r += 4u) {
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, r + 2u));
            for (uint32_t j = 0u; j < nb; ++j) {
                const uint32_t base = (j + 1u) * 48u + r;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
                TTI_SFPADD(10u, 6u, 0u, 6u, 0u);
                TTI_SFPADD(10u, 7u, 1u, 7u, 0u);
            }
            tensix_instruction(TT_OP_SFPSTORE(6u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(7u, 3u, 0u, r + 2u));
        }
    }

    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_vec_trisc::wait_tensix(WAIT_SFPU);
}

// ============================================================================
// Decode-only DSA Indexer V2 (NC_WCMD_DSA_IDX_V2) - TRISC1
// 100% TTI_* HiFi2 (bit-exact with HiFi4 on 4-bit E4M3FN Q_idx!) + 1-pass K_idx reuse
// + 100% TTI_* SFPU ReLU + weighted 4-head sum (ZERO runtime tensix_instruction in inner loop!).
// ============================================================================
template <uint32_t kEo>
static inline void sfpu_idx_v2_half_tti(bool has_g1) {
    // Token 0 -> L0
    TTI_SFPLOAD(0u, 3u, 0u, 0u + kEo);
    TTI_SFPLOAD(4u, 3u, 0u, 8u + kEo);
    TTI_SFPADD(10u, 0u, 4u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 0u, 0u, 0u);
    TTI_SFPMOV(0u, 9u, 0u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPLOAD(4u, 3u, 0u, 128u + kEo);
    TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);

    // Token 1 -> L1
    TTI_SFPLOAD(1u, 3u, 0u, 4u + kEo);
    TTI_SFPLOAD(4u, 3u, 0u, 12u + kEo);
    TTI_SFPADD(10u, 1u, 4u, 1u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 1u, 0u, 0u);
    TTI_SFPMOV(0u, 9u, 1u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPLOAD(4u, 3u, 0u, 132u + kEo);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);

    if (has_g1) {
        // Token 2 -> L2
        TTI_SFPLOAD(2u, 3u, 0u, 16u + kEo);
        TTI_SFPLOAD(4u, 3u, 0u, 24u + kEo);
        TTI_SFPADD(10u, 2u, 4u, 2u, 0u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 2u, 0u, 0u);
        TTI_SFPMOV(0u, 9u, 2u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPLOAD(4u, 3u, 0u, 136u + kEo);
        TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);

        // Token 3 -> L3
        TTI_SFPLOAD(3u, 3u, 0u, 20u + kEo);
        TTI_SFPLOAD(4u, 3u, 0u, 28u + kEo);
        TTI_SFPADD(10u, 3u, 4u, 3u, 0u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 3u, 0u, 0u);
        TTI_SFPMOV(0u, 9u, 3u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPLOAD(4u, 3u, 0u, 140u + kEo);
        TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
        TTI_SFPNOP;
    } else {
        TTI_SFPMOV(0u, 9u, 2u, 2u);
        TTI_SFPMOV(0u, 9u, 3u, 2u);
    }

    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_v2_trisc1() {
    volatile NcTensixOpDesc &d = nc_dsa_trisc::op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        return;
    }
    const bool has_g1 = (d.n_grp == 2u);

    if (has_g1) {
        TTI_SETC16(14u, 0x1010u);
    } else {
        TTI_SETC16(14u, 0x0810u);
    }
    TTI_SETC16(30u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    while (d.sem_init_done != seq) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        if (s > 0u) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        }
        TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
        if (has_g1) {
            TTI_ZEROACC(1u, 1u, 0u, 0u, 1u);
            // 2 quads = 8 faces = 128 dims; HiFi2 (exact 7b K_idx x 4b E4M3FN Q_idx!), 1-pass K_idx reuse!
            for (uint32_t q = 0u; q < 2u; ++q) {
                // g = 0 (SrcB[0..7], keep DVALID!)
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(0u, 0u, 2u, 8u);
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(0u, 0u, 4u, 8u);
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(0u, 0u, 2u, 8u);
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(0u, 0u, 7u, 8u);
                // g = 1 (SrcB[8..15], clear DVALID on phase 1!)
                TTI_INCRWC(0u, 0u, 8u, 0u);
                TTI_MVMUL(0u, 0u, 2u, 16u);
                TTI_MVMUL(0u, 0u, 2u, 24u);
                TTI_MVMUL(0u, 0u, 2u, 16u);
                TTI_MVMUL(0u, 0u, 4u, 24u);
                TTI_INCRWC(0u, 0u, 8u, 0u);
                TTI_MVMUL(0u, 0u, 2u, 16u);
                TTI_MVMUL(0u, 0u, 2u, 24u);
                TTI_MVMUL(0u, 0u, 2u, 16u);
                TTI_MVMUL(3u, 0u, 7u, 24u);
            }
        } else {
            for (uint32_t q = 0u; q < 2u; ++q) {
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(0u, 0u, 2u, 8u);
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(0u, 0u, 4u, 8u);
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(0u, 0u, 2u, 8u);
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(3u, 0u, 7u, 8u);
            }
        }

        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));

        sfpu_idx_v2_half_tti<0u>(has_g1);
        if (half == 0u) {
            TTI_SFPSTORE(0u, 3u, 0u, 32u);
        } else {
            TTI_SFPSTORE(0u, 3u, 0u, 48u);
        }
        sfpu_idx_v2_half_tti<2u>(has_g1);
        if (half == 0u) {
            TTI_SFPSTORE(0u, 3u, 0u, 34u);
        } else {
            TTI_SFPSTORE(0u, 3u, 0u, 50u);
        }

        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        half ^= 1u;
    }

    TTI_SETC16(14u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_dsa_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// Decode-only Resident-Dst Sparse MQA V2 (NC_WCMD_DSA_MQA_V2) - TRISC1
// 100% TTI_* HiFi4 Phase A & Phase C (exact FP32 + TF32 P, 100% Gate 4 & HL6 safe!),
// Zero-unpack SFPU bitmask LUT in Dst[128..143], dead-token & dead-row-group skipping,
// 100% TTI_* + RWC_DST Phase B & Acc Rescale (ZERO per-block REPLAY re-recording!).
// ============================================================================
template <uint32_t kDb, bool kSrcBOff8, bool kClearDv>
[[gnu::noinline, gnu::optimize("Os")]] static void emit_mqa_v2_phase_a_quad_tti() {
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        if constexpr (kSrcBOff8) {
            TTI_INCRWC(0u, 0u, 8u, 0u);
        }
        TTI_MVMUL(0u, 0u, 2u, kDb + 0u);
        TTI_MVMUL(0u, 0u, 2u, kDb + 8u);
        TTI_MVMUL(0u, 0u, 2u, kDb + 0u);
        if (ph < 3u) {
            TTI_MVMUL(0u, 0u, 4u, kDb + 8u);
        } else {
            TTI_MVMUL(kClearDv ? 3u : 0u, 0u, 7u, kDb + 8u);
        }
    }
}

template <bool kStride16, bool kSrcBOff8, bool kClearDv>
[[gnu::noinline, gnu::optimize("Os")]] static void emit_mqa_v2_phase_c_quad_tti() {
    constexpr uint32_t kS = kStride16 ? 16u : 8u;
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        if constexpr (kSrcBOff8) {
            TTI_INCRWC(0u, 0u, 8u, 0u);
        }
        TTI_MVMUL(0u, 0u, 2u, 256u + 0u * kS);
        TTI_MVMUL(0u, 0u, 2u, 256u + 1u * kS);
        TTI_MVMUL(0u, 0u, 2u, 256u + 2u * kS);
        if (ph < 3u) {
            TTI_MVMUL(0u, 0u, 4u, 256u + 3u * kS);
        } else {
            TTI_MVMUL(kClearDv ? 3u : 0u, 0u, 7u, 256u + 3u * kS);
        }
    }
}

template <uint32_t kSb>
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_mqa_v2_phase_b_rs(uint32_t mk, bool need_rescale) {
    // Fold even cols -> L0; apply exact 16-bit bitmask via Dst[128 + RWC_DST] LUT if partial mask!
    TTI_SFPLOAD(0u, 3u, 0u, kSb + 0u);
    TTI_SFPLOAD(2u, 3u, 0u, kSb + 8u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    if (mk != 0xFFFFu) {
        tensix_instruction(TT_OP_SFPLOADI(4u, 2u, mk));
        TTI_SFPLOAD(2u, 3u, 0u, 128u);
        TTI_SFPAND(2u, 4u, 2u, 1u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 2u, 0u, 6u);
        TTI_SFPLOADI(0u, 0u, 0xF180u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
    }
    TTI_SFPMOV(0u, 0u, 5u, 0u); // L5 = S_even

    // Fold odd cols -> L1; apply exact 16-bit bitmask via Dst[130 + RWC_DST] LUT if partial mask!
    TTI_SFPLOAD(1u, 3u, 0u, kSb + 2u);
    TTI_SFPLOAD(2u, 3u, 0u, kSb + 10u);
    TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
    if (mk != 0xFFFFu) {
        TTI_SFPLOAD(2u, 3u, 0u, 130u);
        TTI_SFPAND(2u, 4u, 2u, 1u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 2u, 0u, 6u);
        TTI_SFPLOADI(1u, 0u, 0xF180u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
    }
    TTI_SFPMOV(0u, 1u, 7u, 0u); // L7 = S_odd

    nc_dsa_trisc::sfpu_max_l0_l1();
    nc_dsa_trisc::sfpu_hmax8_l0();

    TTI_SFPLOAD(1u, 3u, 0u, 48u);
    if (need_rescale) {
        TTI_SFPMOV(0u, 1u, 6u, 0u); // L6 = m_old
        nc_dsa_trisc::sfpu_max_l0_l1();
        TTI_SFPSTORE(0u, 3u, 0u, 48u);
        TTI_SFPMOV(0u, 0u, 3u, 0u);
        TTI_SFPADD(10u, 6u, 3u, 0u, 2u); // L0 = m_old - m_new <= 0
        TTI_SFPMOV(0u, 3u, 6u, 0u);      // L6 = m_new
        TTI_REPLAY(0u, 20u, 0u, 0u);     // L2 = alpha (preserves L5..L7!)
        TTI_SFPSTORE(2u, 3u, 0u, 80u);
    } else {
        nc_dsa_trisc::sfpu_max_l0_l1();
        TTI_SFPSTORE(0u, 3u, 0u, 48u);
        TTI_SFPMOV(0u, 0u, 6u, 0u); // L6 = m_new
    }

    // P_even = exp(S_even - m_new)
    TTI_SFPADD(10u, 5u, 6u, 0u, 2u);
    TTI_REPLAY(0u, 20u, 0u, 0u);
    TTI_SFPMOV(0u, 2u, 5u, 0u);
    TTI_SFPSTORE(2u, 3u, 0u, kSb + 0u);

    // P_odd = exp(S_odd - m_new)
    TTI_SFPADD(10u, 7u, 6u, 0u, 2u);
    TTI_REPLAY(0u, 20u, 0u, 0u);
    TTI_SFPADD(10u, 5u, 2u, 0u, 0u);
    TTI_SFPSTORE(2u, 3u, 0u, kSb + 2u);

    nc_dsa_trisc::sfpu_hsum8_l0();
    if (need_rescale) {
        TTI_SFPLOAD(1u, 3u, 0u, 64u);
        TTI_SFPLOAD(2u, 3u, 0u, 80u);
        TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
    }
    TTI_SFPSTORE(0u, 3u, 0u, 64u);
}

[[gnu::noinline, gnu::optimize("O2")]] static void sfpu_scale_acc_v2(bool stride16, uint32_t tok_alpha_mask) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if ((tok_alpha_mask & 1u) != 0u) {
        TTI_SFPLOAD(4u, 3u, 0u, 80u);
    }
    if ((tok_alpha_mask & 2u) != 0u) {
        TTI_SFPLOAD(5u, 3u, 0u, 84u);
    }
    if ((tok_alpha_mask & 4u) != 0u) {
        TTI_SFPLOAD(6u, 3u, 0u, 88u);
    }
    if ((tok_alpha_mask & 8u) != 0u) {
        TTI_SFPLOAD(7u, 3u, 0u, 92u);
    }

    if (!stride16 && tok_alpha_mask == 1u) {
        // Fast 2-face unrolled 4-way interleaved path for mqa_ru==1 (half_rows, B1 / B8R1!)
        for (uint32_t f = 0u; f < 8u; ++f) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 2u);
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 8u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 10u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 0u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 2u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 8u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 10u);
            if (f < 7u) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        return;
    }

    if (!stride16 && tok_alpha_mask == 3u) {
        for (uint32_t f = 0u; f < 16u; ++f) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 2u);
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 4u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 6u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 0u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 2u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 4u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 6u);
            if (f < 15u) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        return;
    }

    if (stride16 && tok_alpha_mask == 15u) {
        for (uint32_t f = 0u; f < 16u; ++f) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 2u);
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 4u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 6u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 0u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 2u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 4u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 6u);
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 8u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 10u);
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 12u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 14u);
            TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
            TTI_SFPMUL(2u, 7u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 8u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 10u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 12u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 14u);
            if (f < 15u) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        return;
    }

    const uint32_t g0_b = tok_alpha_mask & 3u;
    const uint32_t g1_b = stride16 ? ((tok_alpha_mask >> 2) & 3u) : 0u;
    for (uint32_t f = 0u; f < 16u; ++f) {
        if (g0_b == 3u) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 2u);
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 4u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 6u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 0u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 2u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 4u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 6u);
        } else if (g0_b == 1u) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 2u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 0u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 2u);
        } else if (g0_b == 2u) {
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 4u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 6u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 4u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 6u);
        }
        if (g1_b == 3u) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 8u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 10u);
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 12u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 14u);
            TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
            TTI_SFPMUL(2u, 7u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 8u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 10u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 12u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 14u);
        } else if (g1_b == 1u) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 8u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 10u);
            TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 8u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 10u);
        } else if (g1_b == 2u) {
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 12u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 14u);
            TTI_SFPMUL(2u, 7u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 12u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 14u);
        }
        if (f < 15u) {
            TTI_INCRWC(0u, 8u, 0u, 0u);
            if (stride16) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_v2_trisc1() {
    volatile NcTensixOpDesc &d = nc_dsa_trisc::op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        return;
    }
    const uint32_t n_grp = d.n_grp;
    const bool half_rows = ((d.normalize_bf16 & 2u) != 0u) && (n_grp == 1u);
    const bool q_interleaved = ((d.normalize_bf16 & 4u) != 0u) && (n_grp == 2u);
    const uint32_t mqa_ru_enc = (d.normalize_bf16 >> 4) & 7u;
    const uint32_t mqa_ru = (mqa_ru_enc != 0u) ? mqa_ru_enc : (half_rows ? 1u : (n_grp * 2u));
    const uint32_t p_l1 = d.aux_l1;
    const uint32_t ring_base = d.ring_base;
    const uint32_t ring_stride = d.ring_stride;
    const uint32_t mask_off = d.mask_off;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    TTI_SETC16(30u, 0x0000u);
    nc_dsa_trisc::record_exp_neg_replay0();

    // Initialize resident Acc[256..], m[48..63] = -2^51, l[64..79] = 0.0f
    const uint32_t n_zb = n_grp * 8u;
    for (uint32_t z = 0u; z < n_zb; ++z) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, 16u + z));
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    nc_dsa_trisc::sfpu_load_imm32(0u, 0xD9000000u);
    TTI_SFPMOV(0u, 9u, 1u, 2u);
    TTI_SFPSTORE(0u, 3u, 0u, 48u);
    TTI_SFPSTORE(1u, 3u, 0u, 64u);
    if (!half_rows) {
        TTI_SFPSTORE(0u, 3u, 0u, 52u);
        TTI_SFPSTORE(1u, 3u, 0u, 68u);
    }
    if (n_grp == 2u) {
        TTI_SFPSTORE(0u, 3u, 0u, 56u);
        TTI_SFPSTORE(1u, 3u, 0u, 72u);
        TTI_SFPSTORE(0u, 3u, 0u, 60u);
        TTI_SFPSTORE(1u, 3u, 0u, 76u);
    }
    TTI_STALLWAIT(STALL_MATH | STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

    uint32_t seen_tok_mask = 0u;
    const uint32_t n_rs = half_rows ? 1u : (n_grp * 2u);

    for (uint32_t s = 0u; s < num_blks; ++s) {
        while (d.w_ready <= s) {
            FENCE();
        }
        const uint32_t slot = s & 3u;
        const uint32_t flags = d.slot_flags[slot];
        const uint32_t has_mask = (flags >> 1) & 1u;
        const uint32_t raw_rg = (flags >> 2) & 3u;
        const uint32_t rg_mask = (raw_rg != 0u) ? raw_rg : ((n_grp == 2u) ? 3u : 1u);

        uint16_t bm[4]{0u, 0u, 0u, 0u};
        if (has_mask != 0u) {
            const auto *m32 = (const volatile uint32_t *)(uintptr_t)(ring_base + slot * ring_stride + mask_off);
            const uint32_t w0 = m32[0];
            const uint32_t w1 = m32[1];
            bm[0] = uint16_t(w0 & 0xFFFFu);
            bm[1] = uint16_t(w0 >> 16);
            bm[2] = uint16_t(w1 & 0xFFFFu);
            bm[3] = uint16_t(w1 >> 16);
        } else {
            for (uint32_t q = 0u; q < mqa_ru; ++q) {
                bm[q] = 0xFFFFu;
            }
        }

        // Phase A: Q @ K^T (100% TTI_* HiFi4, 4 quads = 16 faces = 256 dims, skips inactive row-groups!)
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        if (q_interleaved) {
            TTI_SETC16(14u, 0x1010u);
            if (rg_mask == 3u) {
                TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
                TTI_ZEROACC(1u, 1u, 0u, 0u, 1u);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    emit_mqa_v2_phase_a_quad_tti<0u, false, false>();
                    emit_mqa_v2_phase_a_quad_tti<16u, true, true>();
                }
            } else if (rg_mask == 1u) {
                TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    emit_mqa_v2_phase_a_quad_tti<0u, false, true>();
                }
            } else {
                TTI_ZEROACC(1u, 1u, 0u, 0u, 1u);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    emit_mqa_v2_phase_a_quad_tti<16u, true, true>();
                }
            }
        } else {
            TTI_SETC16(14u, 0x0810u);
            TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
            for (uint32_t q = 0u; q < 4u; ++q) {
                emit_mqa_v2_phase_a_quad_tti<0u, false, true>();
            }
            if (n_grp == 2u) {
                TTI_ZEROACC(1u, 1u, 0u, 0u, 1u);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    emit_mqa_v2_phase_a_quad_tti<16u, false, true>();
                }
            }
        }

        // Release TRISC0 immediately to pre-configure Phase C + pre-unpack V quad 0 behind Phase B softmax!
        TTI_STALLWAIT(STALL_SFPU | STALL_SYNC, WAIT_FPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_PHASE_A_DONE));

        // Phase B: 100% TTI_* + RWC_DST SFPU Online Softmax with zero-unpack bitmask & dead-token skipping!
        uint32_t tok_alpha_mask = 0u;
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t rs = 0u; rs < n_rs; ++rs) {
            const uint32_t g = rs >> 1;
            if ((rg_mask & (1u << g)) != 0u) {
                const uint32_t mk = uint32_t(bm[rs]);
                if (mk == 0u) {
                    TTI_SFPMOV(0u, 9u, 0u, 2u);
                    if (g == 0u) {
                        TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPSTORE(0u, 3u, 0u, 2u);
                    } else {
                        TTI_SFPSTORE(0u, 3u, 0u, 8u);
                        TTI_SFPSTORE(0u, 3u, 0u, 10u);
                    }
                } else {
                    const uint32_t tbit = 1u << rs;
                    const bool need_rescale = (seen_tok_mask & tbit) != 0u;
                    seen_tok_mask |= tbit;
                    if (need_rescale) {
                        tok_alpha_mask |= tbit;
                    }
                    if (g == 0u) {
                        sfpu_mqa_v2_phase_b_rs<0u>(mk, need_rescale);
                    } else {
                        sfpu_mqa_v2_phase_b_rs<8u>(mk, need_rescale);
                    }
                }
            }
            if (rs + 1u < n_rs) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        *(volatile uint32_t *)(uintptr_t)(p_l1 + 2064u + (s & 3u) * 4u) = (s << 8) | tok_alpha_mask | 0x80u;
        FENCE();
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

        // Bit-exact dynamic alpha==1.0f skip: TRISC2 packs Dst[80..] behind TRISC0's P unpack; skip Acc *= 1.0f!
        if (tok_alpha_mask != 0u) {
            while (*(const volatile uint32_t *)(uintptr_t)(p_l1 + 2048u) <= s) {
                FENCE();
            }
            FENCE();
            const auto *ap = (const volatile uint32_t *)(uintptr_t)(p_l1 + 1024u);
            uint32_t eff_alpha_mask = tok_alpha_mask;
            for (uint32_t rs = 0u; rs < n_rs; ++rs) {
                if ((eff_alpha_mask & (1u << rs)) != 0u) {
                    const uint32_t b = rs * 64u;
                    if (ap[b + 0u] == 0x3F800000u && ap[b + 16u] == 0x3F800000u && ap[b + 32u] == 0x3F800000u &&
                        ap[b + 48u] == 0x3F800000u) {
                        eff_alpha_mask &= ~(1u << rs);
                    }
                }
            }
            if (eff_alpha_mask != 0u) {
                sfpu_scale_acc_v2(n_grp == 2u, eff_alpha_mask);
            }
        }

        // Phase C: Acc[256..] += P(TF32) @ V(BFP8/BF16), 100% TTI_* HiFi4 + RWC_DST (ZERO REPLAY re-record!)
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETC16(14u, 0x0010u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        if (rg_mask == 3u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                emit_mqa_v2_phase_c_quad_tti<true, false, false>(); // g=0: keep V & P valid!
                TTI_INCRWC(0u, 8u, 0u, 0u);
                emit_mqa_v2_phase_c_quad_tti<true, true, true>();   // g=1: SrcB+8, clear DVALID!
                if (q < 3u) {
                    for (uint32_t k = 0u; k < 7u; ++k) {
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                }
            }
        } else if (n_grp == 2u) {
            if (rg_mask == 2u) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                emit_mqa_v2_phase_c_quad_tti<true, false, true>();
                if (q < 3u) {
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                }
            }
        } else {
            for (uint32_t q = 0u; q < 4u; ++q) {
                emit_mqa_v2_phase_c_quad_tti<false, false, true>();
                if (q < 3u) {
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                }
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    }

    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    TTI_SETC16(14u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_dsa_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// GDP V2 Inlined -O2 SFPU Helpers (100% bit-exact with nc_gdp_trisc)
// ============================================================================
static inline void gdp_v2_silu_l0() {
    TTI_SFPMOV(0u, 0u, 7u, 0u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u);
    TTI_REPLAY(0u, 27u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 10u, 0u, 0u);
    TTI_SFPARECIP(0u, 0u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 16384u);
    TTI_SFPMAD(0u, 1u, 3u, 0u, 1u);
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 7u, 0u, 0u);
    TTI_SFPMUL(2u, 0u, 9u, 0u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMUL(7u, 0u, 9u, 0u, 0u);
}

static inline void gdp_v2_hreduce8_l0() {
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
}

static inline void gdp_v2_rsqrt_l0() {
    TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
    TTI_SFPLOADI(2u, 8u, 0x5F37u);
    TTI_SFPLOADI(2u, 10u, 0x5A86u);
    TTI_SFPIADD(0u, 2u, 1u, 6u);
    TTI_SFPLOADI(2u, 0u, 0x3F00u);
    TTI_SFPMUL(0u, 2u, 9u, 2u, 0u);
    TTI_SFPLOADI(3u, 0u, 0x3FC0u);
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
}

template <uint32_t kEo> static inline void gdp_v2_conv_tap_half(uint32_t din, uint32_t dout) {
    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, din + 0u + kEo));
    TTI_SFPLOAD(1u, 3u, 0u, 0u + kEo);
    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, din + 4u + kEo));
    TTI_SFPLOAD(2u, 3u, 0u, 4u + kEo);
    TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, din + 8u + kEo));
    TTI_SFPLOAD(2u, 3u, 0u, 8u + kEo);
    TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, din + 12u + kEo));
    TTI_SFPLOAD(2u, 3u, 0u, 12u + kEo);
    TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
    gdp_v2_silu_l0();
    TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dout + kEo));
}

// ============================================================================
// GDP V2: 2-Window Batched Multi-User Conv1D + SiLU (Zero-Copy) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static void run_gdp_conv_v2_trisc1() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t p1 = d.p1;
    const uint32_t p5 = d.p5;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    nc_gdp_trisc::sfpu_init_exp_neg_replay();

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        if (wi > 0u) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
        const uint32_t in_toks = (wi == 0u) ? (p1 & 0xFFFFu) : (p1 >> 16);
        const uint32_t in_rows = in_toks * 4u;
        nc_gdp_trisc::mova2d_chunks(in_rows, 16u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        const uint32_t n_u = (wi == 0u) ? (p5 & 0xFFu) : ((p5 >> 8) & 0xFFu);
        uint32_t in_row = 16u;
        uint32_t out_row = 256u;
        for (uint32_t ui = 0u; ui < n_u; ++ui) {
            const uint32_t nt = d.win_nt[wi * 4u + ui];
            for (uint32_t t = 0u; t < nt; ++t) {
                const uint32_t din = in_row + t * 4u;
                const uint32_t dout = out_row + t * 4u;
                gdp_v2_conv_tap_half<0u>(din, dout);
                gdp_v2_conv_tap_half<2u>(din, dout);
            }
            in_row += (3u + nt) * 4u;
            out_row += nt * 4u;
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_gdp_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// GDP V2: Batched Per-Head d/beta Activation (runs ONCE on 6 DB cores) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_act_trisc1() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_act = d.p0;
    const uint32_t neg_exp_a_bits = d.p1;
    const uint32_t dt_bias_bits = d.p2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    nc_gdp_trisc::sfpu_init_exp_neg_replay();
    for (uint32_t au = 0u; au < n_act; ++au) {
        nc_gdp_trisc::sfpu_compute_db_inplace(au * 8u, neg_exp_a_bits, dt_bias_bits);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_gdp_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// GDP V2: Fused Q/K L2Norm + Dual-Sub Householder SSM (Pre-Activated d/b) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static void run_gdp_ssm_v2_trisc1() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nv = d.p0;
    const uint32_t dv0 = d.p6;
    const uint32_t last_toks = d.p3;
    const bool dual_sub = ((d.p5 & 2u) != 0u);
    const uint32_t in_ring = d.addr1;
    const uint32_t db_l1 = d.db_l1;
    const uint32_t ng = nv >> 2;
    const uint32_t o_row_step = (nv <= 8u) ? 4u : 8u;
    const uint32_t qk_rows = last_toks * 4u;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    // Record SSM REPLAY(0..28) ONCE up front (hidden while waiting for Q/K from Conv1D!).
    // Zero exp_neg replay needed because d/beta were already activated once on the 6 DB cores!
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_gdp_trisc::ssm_record_replays();

    // Phase 1: Fused Q, K0, K1, K2 L2-Norm (lo|hi de-split -> Dst[256 + t*32 + slot*8], -O2 inlined).
    for (uint32_t v = 0u; v < 4u; ++v) {
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_MOVA2D(0u, 0u, 0u, 2u, 128u);
        if (qk_rows > 8u) {
            TTI_MOVA2D(0u, 8u, 0u, 2u, 136u);
        }
        TTI_CLEARDVALID(1u, 0u);
        TTI_MOVA2D(0u, 0u, 0u, 2u, 144u);
        if (qk_rows > 8u) {
            TTI_MOVA2D(0u, 8u, 0u, 2u, 152u);
        }
        TTI_CLEARDVALID(1u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);

        const uint32_t slot_v = (v == 0u) ? 3u : (v - 1u);
        const uint32_t out_base = 256u + slot_v * 8u;
        const bool scale_q = (v == 0u);
        for (uint32_t t = 0u; t < last_toks; ++t) {
            const uint32_t lb = 128u + t * 4u;
            const uint32_t hb = 144u + t * 4u;
            const uint32_t ob = out_base + t * 32u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, lb + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, lb + 2u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, hb + 0u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, hb + 2u));
            TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
            TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
            TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 3u, 0u, 0u, 0u);
            TTI_SFPMOV(0u, 0u, 1u, 2u);
            TTI_SFPMOV(0u, 0u, 2u, 2u);
            TTI_SFPMOV(0u, 0u, 3u, 2u);
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            gdp_v2_hreduce8_l0();
            TTI_SFPLOADI(1u, 8u, 0x3586u); // 1e-6f
            TTI_SFPLOADI(1u, 10u, 0x37BDu);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            gdp_v2_rsqrt_l0();
            if (scale_q) {
                TTI_SFPLOADI(1u, 8u, 0x3DB5u); // 128^-0.5
                TTI_SFPLOADI(1u, 10u, 0x04F3u);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            }
            TTI_SFPMOV(0u, 0u, 5u, 0u);

            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, lb + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, lb + 2u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, hb + 0u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, hb + 2u));
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + 0u));
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, ob + 2u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, ob + 4u));
            tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ob + 6u));
        }
    }

    // Wait for BRISC to finish receiving pre-activated d/beta + V[0..2] (w_ready >= 2u).
    while (d.w_ready < 2u) {
        FENCE();
    }
    FENCE();

    const auto *d_arr = (const uint32_t *)db_l1;
    const auto *b_arr = (const uint32_t *)(db_l1 + 0x100u);
    const uint32_t n_outer = dual_sub ? 2u : 1u;

    for (uint32_t oi = 0u; oi < n_outer; ++oi) {
        if (oi > 0u) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        }
        const uint32_t cur_dv0 = dv0 + oi * nv;

        for (uint32_t t = 0u; t < last_toks; ++t) {
            const uint32_t tok_dst = 256u + t * 32u;

            // Load scalar d[t] into hardware SFPU constant L11 ONCE per token.
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            nc_gdp_trisc::sfpu_load_imm32(0u, d_arr[t]);
            TTI_SFPCONFIG(0u, 11u, 0u);

            // 3 Householder delta-rule steps (hh=0 fuses decay d in L11; hh=1,2 skip decay).
            for (uint32_t hh = 0u; hh < 3u; ++hh) {
                const uint32_t k_dst = tok_dst + hh * 8u;
                const auto *vr32 = (const uint32_t *)(in_ring + 0x8200u + hh * 2048u + t * 128u + cur_dv0 * 2u);

                // 1. Pass 1: v_pred_partial[v] = S[v] . k[hh] -> Dst[128 + v*2]
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, k_dst + 0u));
                tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, k_dst + 2u));
                tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, k_dst + 4u));
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, k_dst + 6u));
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                for (uint32_t v = 0u; v < nv; ++v) {
                    TTI_REPLAY(0u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 128u - v * 6u));
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

                // 2. Reduce 128-dim dot products + compute delta[0..nv-1] -> Dst[176 + v*2]
                // Uses RWC_DST = g*8 and scratch Dst[208 + g*8] so 34/38 ops are 1-cycle TTI_*!
                nc_gdp_trisc::sfpu_load_imm32(0u, b_arr[hh * 16u + t]);
                TTI_SFPCONFIG(0u, 12u, 0u);

                for (uint32_t g = 0u; g < ng; ++g) {
                    TTI_SFPLOAD(0u, 3u, 0u, 128u);
                    TTI_SFPLOAD(1u, 3u, 0u, 130u);
                    TTI_SFPLOAD(2u, 3u, 0u, 132u);
                    TTI_SFPLOAD(3u, 3u, 0u, 134u);
                    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    gdp_v2_hreduce8_l0();
                    TTI_SFPSTORE(0u, 3u, 0u, 208u);

                    const uint32_t w01 = vr32[g * 2u + 0u];
                    const uint32_t w23 = vr32[g * 2u + 1u];
                    tensix_instruction(TT_OP_SFPLOADI(0u, 0u, w01 & 0xFFFFu));
                    tensix_instruction(TT_OP_SFPLOADI(1u, 0u, w01 >> 16));
                    tensix_instruction(TT_OP_SFPLOADI(2u, 0u, w23 & 0xFFFFu));
                    tensix_instruction(TT_OP_SFPLOADI(3u, 0u, w23 >> 16));
                    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                    TTI_SFPLOAD(1u, 3u, 0u, 208u);
                    if (hh == 0u) {
                        TTI_SFPMUL(1u, 11u, 9u, 1u, 0u);
                    }
                    TTI_SFPADD(10u, 0u, 1u, 0u, 2u);
                    TTI_SFPMUL(0u, 12u, 9u, 0u, 0u);
                    TTI_SFPMOV(0u, 0u, 1u, 2u);
                    TTI_SFPMOV(0u, 0u, 2u, 2u);
                    TTI_SFPMOV(0u, 0u, 3u, 2u);
                    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                    TTI_SFPSTORE(0u, 3u, 0u, 176u);
                    TTI_SFPSTORE(1u, 3u, 0u, 178u);
                    TTI_SFPSTORE(2u, 3u, 0u, 180u);
                    TTI_SFPSTORE(3u, 3u, 0u, 182u);
                    if (g + 1u < ng) {
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

                // 3. Pass 2: for even ng (nv=8,16), 3*ng SFPTRANSPs is even so L4..L7 already hold k[hh]!
                if ((ng & 1u) != 0u) {
                    tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, k_dst + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, k_dst + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, k_dst + 4u));
                    tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, k_dst + 6u));
                }
                if (hh == 0u) {
                    for (uint32_t v = 0u; v < nv; ++v) {
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 176u - v * 6u));
                        TTI_REPLAY(21u, 8u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 4u);
                        TTI_SFPLOAD(2u, 3u, 0u, 6u);
                        TTI_SFPMUL(1u, 11u, 9u, 1u, 0u);
                        TTI_SFPMUL(2u, 11u, 9u, 2u, 0u);
                        TTI_SFPMAD(6u, 3u, 1u, 1u, 0u);
                        TTI_SFPMAD(7u, 3u, 2u, 2u, 0u);
                        TTI_SFPSTORE(1u, 3u, 0u, 4u);
                        TTI_SFPSTORE(2u, 3u, 0u, 6u);
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                } else {
                    for (uint32_t v = 0u; v < nv; ++v) {
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 176u - v * 6u));
                        TTI_REPLAY(9u, 12u, 0u, 0u);
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }

            // 4. Output o = RNE_BF16(S @ q) -> Dst[448 + t*o_row_step + g*2]
            const uint32_t q_dst = tok_dst + 24u;
            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, q_dst + 0u));
            tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, q_dst + 2u));
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, q_dst + 4u));
            tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, q_dst + 6u));
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t v = 0u; v < nv; ++v) {
                TTI_REPLAY(0u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 128u - v * 6u));
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            const uint32_t o_base = 448u + t * o_row_step;
            for (uint32_t g = 0u; g < ng; ++g) {
                TTI_SFPLOAD(0u, 3u, 0u, 128u);
                TTI_SFPLOAD(1u, 3u, 0u, 130u);
                TTI_SFPLOAD(2u, 3u, 0u, 132u);
                TTI_SFPLOAD(3u, 3u, 0u, 134u);
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                gdp_v2_hreduce8_l0();
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, o_base - g * 6u));
                if (g + 1u < ng) {
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                }
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }

        // Release TRISC2 immediately without RV32I round-trip wait_tensix!
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_gdp_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// Track B V2: In-SFPU 3-iter rsqrt + WIDE_WRITE_V2 + WIDE_READ_V2 + MOE_P3_V2 - TRISC1
// ============================================================================
static inline void vec_v2_rsqrt3_l0_to_l5() {
    TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
    TTI_SFPLOADI(2u, 8u, 0x5F37u);
    TTI_SFPLOADI(2u, 10u, 0x5A86u);
    TTI_SFPIADD(0u, 2u, 1u, 6u);
    TTI_SFPLOADI(2u, 0u, 0x3F00u);
    TTI_SFPMUL(0u, 2u, 9u, 2u, 0u);
    TTI_SFPLOADI(3u, 0u, 0x3FC0u);
    // NR iter 1
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    // NR iter 2
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    // NR iter 3
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 5u, 0u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_wide_write_v2_trisc1() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    const auto *cfg = (const volatile NcFusedWwCfg *)(d.aux_l1 + 64u);
    const uint32_t rf[3] = {cfg->r_bits[0], cfg->r_bits[1], cfg->r_bits[2]};
    const uint32_t wf[3] = {cfg->w_bits[0], cfg->w_bits[1], cfg->w_bits[2]};
    const uint32_t af[3] = {cfg->a_bits[0], cfg->a_bits[1], cfg->a_bits[2]};
    const uint32_t inv_dim = cfg->inv_dim_bits;
    const uint32_t eps = cfg->eps_bits;

    nc_vec_trisc::sfpu_load_imm32(0u, wf[0]);
    TTI_SFPCONFIG(0u, 11u, 0u);
    nc_vec_trisc::sfpu_load_imm32(0u, af[0]);
    TTI_SFPCONFIG(0u, 12u, 0u);
    nc_vec_trisc::sfpu_load_imm32(0u, wf[1]);
    TTI_SFPCONFIG(0u, 13u, 0u);
    nc_vec_trisc::sfpu_load_imm32(0u, af[1]);
    TTI_SFPCONFIG(0u, 14u, 0u);
    nc_vec_trisc::sfpu_load_imm32(4u, wf[2]);
    nc_vec_trisc::sfpu_load_imm32(5u, af[2]);
    TTI_SFPMOV(0u, 9u, 6u, 2u);
    TTI_SFPMOV(0u, 9u, 7u, 2u);

    const uint32_t r0_hi = rf[0] >> 16;
    const uint32_t r1_hi = rf[1] >> 16;
    const uint32_t r2_hi = rf[2] >> 16;

    for (uint32_t c0 = 0u; c0 < 192u; c0 += 64u) {
        if (mode == 3u) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            nc_vec_trisc::mova2d_64_nostall(192u);
        } else {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            nc_vec_trisc::mova2d_64_nostall(192u);
            nc_vec_trisc::mova2d_64_nostall(256u);
            nc_vec_trisc::mova2d_64_nostall(320u);
            nc_vec_trisc::mova2d_64_nostall(384u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 18u, 1u, 1u);
            TTI_SFPLOAD(0u, 3u, 0u, 192u);
            TTI_SFPLOAD(1u, 3u, 0u, 194u);
            TTI_SFPLOAD(2u, 3u, 0u, 256u);
            TTI_SFPLOAD(3u, 3u, 0u, 258u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 320u);
            TTI_SFPLOAD(3u, 3u, 0u, 322u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 384u);
            TTI_SFPLOAD(3u, 3u, 0u, 386u);
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 192u);
            TTI_SFPSTORE(1u, 3u, 0u, 194u);
            for (uint32_t k = 1u; k < 16u; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 18u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        }

        nc_vec_trisc::mova2d_64_nostall(256u);
        nc_vec_trisc::mova2d_64_nostall(320u);
        nc_vec_trisc::mova2d_64_nostall(384u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);

        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t eo = p << 1;
            const uint32_t sq_reg = 6u + p;
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 22u, 1u, 1u);
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 256u + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + eo));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 320u + eo));
            tensix_instruction(TT_OP_SFPMULI(r0_hi, 0u, 0u));
            tensix_instruction(TT_OP_SFPMULI(r1_hi, 3u, 0u));
            TTI_SFPMAD(1u, 11u, 0u, 0u, 0u);
            TTI_SFPMAD(1u, 13u, 3u, 3u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 3u, 3u, 3u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + eo));
            tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, 320u + eo));
            TTI_SFPMUL(0u, 12u, 9u, 2u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 384u + eo));
            TTI_SFPMAD(3u, 14u, 2u, 2u, 0u);
            tensix_instruction(TT_OP_SFPMULI(r2_hi, 0u, 0u));
            TTI_SFPMAD(1u, 4u, 0u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 384u + eo));
            TTI_SFPMAD(0u, 5u, 2u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, c0 + eo));
            tensix_instruction(TT_OP_SFPMAD(2u, 2u, sq_reg, sq_reg, 0u));
            for (uint32_t k = 1u; k < 16u; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 22u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

        // Immediately release TRISC2 to pack S0/S1/S2; on final chunk (c0 == 128), TRISC1 runs L6+L7 reduce +
        // 3-iter SFPU rsqrt IN PARALLEL with TRISC2 packing S0/S1/S2 and TRISC0 unpacking norm_w into Dst[192..383]!
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        if (c0 < 128u) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
    }

    nc_vec_trisc::sfpu_reduce_l67_to_l0();
    nc_vec_trisc::sfpu_load_imm32(4u, inv_dim);
    nc_vec_trisc::sfpu_load_imm32(3u, eps);
    TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
    vec_v2_rsqrt3_l0_to_l5();

    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_REPLAY(0u, 12u, 1u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 192u);
    TTI_SFPLOAD(2u, 3u, 0u, 2u);
    TTI_SFPLOAD(3u, 3u, 0u, 194u);
    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
    TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
    TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(2u, 3u, 0u, 2u);
    for (uint32_t k = 1u; k < 48u; ++k) {
        TTI_INCRWC(0u, 4u, 0u, 0u);
        TTI_REPLAY(0u, 12u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_vec_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_wide_read_v2_trisc1() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t n_rows = d.n_rows;
    const uint32_t p0 = d.p0_bits;
    const uint32_t p1 = d.p1_bits;
    const uint32_t p2 = d.p2_bits;
    const uint32_t p3 = d.p3_bits;
    const uint32_t p4 = d.p4_bits;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    const uint32_t n_it = n_rows >> 2;
    nc_vec_trisc::sfpu_load_imm32(0u, p2);
    TTI_SFPCONFIG(0u, 11u, 0u);
    nc_vec_trisc::sfpu_load_imm32(4u, p0);
    nc_vec_trisc::sfpu_load_imm32(5u, p1);
    TTI_SFPMOV(0u, 9u, 6u, 2u);
    TTI_SFPMOV(0u, 9u, 7u, 2u);
    for (uint32_t c0 = 0u; c0 < n_rows; c0 += 64u) {
        const uint32_t nr = (n_rows - c0 < 64u) ? (n_rows - c0) : 64u;
        const uint32_t c_it = nr >> 2;
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        nc_vec_trisc::mova2d_nr_nostall(nr, c0);
        nc_vec_trisc::mova2d_nr_nostall(nr, 192u);
        nc_vec_trisc::mova2d_nr_nostall(nr, 256u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        if (c_it > 0u) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 18u, 1u, 1u);
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, c0 + 0u));
            TTI_SFPLOAD(1u, 3u, 0u, 192u);
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, c0 + 2u));
            TTI_SFPLOAD(3u, 3u, 0u, 194u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 5u, 2u, 2u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u);
            TTI_SFPLOAD(3u, 3u, 0u, 258u);
            TTI_SFPMAD(1u, 11u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 11u, 2u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, c0 + 2u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
            for (uint32_t k = 1u; k < c_it; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 18u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    nc_vec_trisc::sfpu_reduce_l67_to_l0();
    nc_vec_trisc::sfpu_load_imm32(4u, p3);
    nc_vec_trisc::sfpu_load_imm32(3u, p4);
    TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
    vec_v2_rsqrt3_l0_to_l5();

    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
    if (n_it > 0u) {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_REPLAY(0u, 12u, 1u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 192u);
        TTI_SFPLOAD(2u, 3u, 0u, 2u);
        TTI_SFPLOAD(3u, 3u, 0u, 194u);
        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
        TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(2u, 3u, 0u, 2u);
        for (uint32_t k = 1u; k < n_it; ++k) {
            TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_REPLAY(0u, 12u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_vec_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_p3_v2_trisc1() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 0u) {
        // 7 + (count - 7) REPLAY exact left-to-right sequential FP32 sum (48 rows = 768 floats, count <= 10, len <= 28!).
        const uint32_t count = d.count;
        const uint32_t n0 = (count < 7u) ? count : 7u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        if (n0 > 1u) {
            const uint32_t rep_len = n0 * 4u; // 2 + (n0-1)*4 + 2 <= 28 (< 32)!
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_REPLAY(0u, rep_len, 1u, 1u));
            TTI_SFPLOAD(6u, 3u, 0u, 0u);
            TTI_SFPLOAD(7u, 3u, 0u, 2u);
            for (uint32_t k = 1u; k < n0; ++k) {
                const uint32_t base = k * 48u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
                TTI_SFPADD(10u, 6u, 0u, 6u, 0u);
                TTI_SFPADD(10u, 7u, 1u, 7u, 0u);
            }
            TTI_SFPSTORE(6u, 3u, 0u, 0u);
            TTI_SFPSTORE(7u, 3u, 0u, 2u);
            for (uint32_t r = 1u; r < 12u; ++r) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_REPLAY(0u, rep_len, 0u, 0u));
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }
        if (count > 7u) {
            const uint32_t n1 = count - 7u; // 1..3
            const uint32_t rep_len = 4u + n1 * 4u; // <= 16 (< 32)!
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_REPLAY(0u, rep_len, 1u, 1u));
            TTI_SFPLOAD(6u, 3u, 0u, 0u);
            TTI_SFPLOAD(7u, 3u, 0u, 2u);
            for (uint32_t j = 0u; j < n1; ++j) {
                const uint32_t base = (j + 1u) * 48u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
                TTI_SFPADD(10u, 6u, 0u, 6u, 0u);
                TTI_SFPADD(10u, 7u, 1u, 7u, 0u);
            }
            TTI_SFPSTORE(6u, 3u, 0u, 0u);
            TTI_SFPSTORE(7u, 3u, 0u, 2u);
            for (uint32_t r = 1u; r < 12u; ++r) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_REPLAY(0u, rep_len, 0u, 0u));
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    } else {
        // mode == 1u: 4-chip FP32 AR + RNE BF16 + in-SFPU 3-iter rsqrt Latent RMSNorm slice (n_rows == 48).
        const uint32_t stride0 = d.stride0;
        const uint32_t stride1 = d.stride1;
        const uint32_t p0 = d.p0_bits;
        const uint32_t p1 = d.p1_bits;
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        TTI_SFPMOV(0u, 9u, 6u, 2u);
        TTI_SFPMOV(0u, 9u, 7u, 2u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_REPLAY(0u, 20u, 1u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        TTI_SFPLOAD(2u, 3u, 0u, 48u);
        TTI_SFPLOAD(3u, 3u, 0u, 50u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        TTI_SFPLOAD(2u, 3u, 0u, 96u);
        TTI_SFPLOAD(3u, 3u, 0u, 98u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        TTI_SFPLOAD(2u, 3u, 0u, 144u);
        TTI_SFPLOAD(3u, 3u, 0u, 146u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(1u, 3u, 0u, 2u);
        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
        TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
        for (uint32_t k = 1u; k < 12u; ++k) {
            TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_REPLAY(0u, 20u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

        nc_vec_trisc::sfpu_reduce_l67_to_l0();
        nc_vec_trisc::sfpu_load_imm32(4u, p0);
        nc_vec_trisc::sfpu_load_imm32(3u, p1);
        TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
        vec_v2_rsqrt3_l0_to_l5();

        const uint32_t n_it_norm = stride1 >> 2;
        if (n_it_norm > 0u) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 12u, 1u, 1u);
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, stride0 + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + stride0 + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, stride0 + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + stride0 + 2u));
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, stride0 + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, stride0 + 2u));
            for (uint32_t k = 1u; k < n_it_norm; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 12u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_vec_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif NC_TRISC_IDX == 2

[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_red40_trisc2() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t out0 = d.out0_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    nc_vec_trisc::pack_set_fmt(false);
    nc_vec_trisc::pack_n_blocks(0u, 12u, out0);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    nc_vec_trisc::wait_tensix(WAIT_PACK);
}

// ============================================================================
// Decode-only Resident-Dst Sparse MQA V2 (NC_WCMD_DSA_MQA_V2) - TRISC2
// Packs ONLY active row-groups of P (dead-RG skipping matching TRISC0/TRISC1).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_v2_trisc2() {
    volatile NcTensixOpDesc &d = nc_dsa_trisc::op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        FENCE();
        d.pack_done = seq;
        FENCE();
        return;
    }
    const uint32_t n_grp = d.n_grp;
    const uint32_t p_l1 = d.aux_l1;
    const uint32_t out_l1 = d.out_l1;
    const bool half_rows = ((d.normalize_bf16 & 2u) != 0u) && (n_grp == 1u);

    nc_dsa_trisc::pack_set_fmt(false); // FP32 for P packing (10-bit TF32 SrcB in Phase C!)
    while (d.sem_init_done != seq) {
        FENCE();
    }

    for (uint32_t s = 0u; s < num_blks; ++s) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        const uint32_t raw_rg = (d.slot_flags[s & 3u] >> 2) & 3u;
        const uint32_t rg_mask = (raw_rg != 0u) ? raw_rg : ((n_grp == 2u) ? 3u : 1u);
        if (half_rows) {
            nc_dsa_trisc::pack_4rows(0u, p_l1);
        } else if (rg_mask == 3u) {
            nc_dsa_trisc::pack_8rows(0u, p_l1);
            nc_dsa_trisc::pack_8rows(16u, p_l1 + 512u);
        } else if (rg_mask == 2u) {
            nc_dsa_trisc::pack_8rows(16u, p_l1);
        } else {
            nc_dsa_trisc::pack_8rows(0u, p_l1);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

        // Pack Dst[80..] alpha behind TRISC0's P/V unpack so TRISC1 can skip exact alpha==1.0f Acc rescales!
        const uint32_t areq_addr = p_l1 + 2064u + (s & 3u) * 4u;
        uint32_t areq = 0u;
        while (((areq = *(const volatile uint32_t *)(uintptr_t)areq_addr) >> 8) != s || (areq & 0x80u) == 0u) {
            FENCE();
        }
        FENCE();
        const uint32_t amask = areq & 0xFu;
        if (amask != 0u) {
            if (amask == 1u) {
                nc_dsa_trisc::pack_4rows(80u, p_l1 + 1024u);
            } else if ((amask & 0xCu) == 0u) {
                nc_dsa_trisc::pack_8rows(80u, p_l1 + 1024u);
            } else {
                nc_dsa_trisc::pack_n_blocks(80u, 4u, p_l1 + 1024u);
            }
            nc_dsa_trisc::wait_tensix(WAIT_PACK);
            FENCE();
            *(volatile uint32_t *)(uintptr_t)(p_l1 + 2048u) = s + 1u;
            FENCE();
        }
    }

    // Final output pack (FP32 m, l, Acc -> out_l1 for 4-RISC unpack_mqa_out_to_part_slice)
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_EMPTY, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
    if (half_rows) {
        nc_dsa_trisc::pack_4rows(48u, out_l1);
        nc_dsa_trisc::pack_4rows(64u, out_l1 + 1024u);
        for (uint32_t f = 0u; f < 16u; ++f) {
            nc_dsa_trisc::pack_4rows(256u + f * 8u, out_l1 + 2048u + f * 512u);
        }
    } else {
        nc_dsa_trisc::pack_n_blocks(48u, 2u * n_grp, out_l1);
        nc_dsa_trisc::pack_n_blocks(64u, 2u * n_grp, out_l1 + 1024u);
        nc_dsa_trisc::pack_n_blocks(256u, 32u, out_l1 + 2048u);
        if (n_grp == 2u) {
            nc_dsa_trisc::pack_n_blocks(384u, 32u, out_l1 + 2048u + 8192u);
        }
    }
    nc_dsa_trisc::wait_tensix(WAIT_PACK);
    FENCE();
    d.pack_done = seq;
    FENCE();
}

// ============================================================================
// GDP V2: 2-Window Batched Multi-User Conv1D + SiLU (Zero-Copy) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_conv_v2_trisc2() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t p2 = d.p2;
    const uint32_t win1_off = d.p4;
    const uint32_t out_base = d.addr2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    nc_gdp_trisc::pack_set_fmt(true);

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        const uint32_t out_toks = (wi == 0u) ? (p2 & 0xFFFFu) : (p2 >> 16);
        const uint32_t out_l1 = (wi == 0u) ? out_base : (out_base + win1_off);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        nc_vec_trisc::pack_n_blocks(256u, out_toks, out_l1);
        nc_gdp_trisc::wait_tensix(WAIT_PACK);
        FENCE();
        d.o_ready = wi + 1u;
        FENCE();
        if (wi + 1u < n_win) {
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }
    }
    nc_gdp_trisc::pack_set_fmt(false, true);
    nc_gdp_trisc::wait_tensix(WAIT_PACK);
}

// ============================================================================
// GDP V2: Batched Per-Head d/beta Activation (runs ONCE on 6 DB cores) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_act_trisc2() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_act = d.p0;
    const uint32_t out_l1 = d.addr0;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    nc_gdp_trisc::pack_set_fmt(false);
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    nc_vec_trisc::pack_n_blocks(0u, n_act * 2u, out_l1);
    nc_gdp_trisc::wait_tensix(WAIT_PACK);
}

// ============================================================================
// GDP V2: Fused Q/K L2Norm + Dual-Sub Householder SSM (Pre-Activated d/b) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_ssm_v2_trisc2() {
    volatile NcGdpOpDesc &d = nc_gdp_trisc::gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nv = d.p0;
    const uint32_t last_toks = d.p3;
    const uint32_t out_stride = d.p5 & ~0xFu;
    const bool dual_sub = ((d.p5 & 2u) != 0u);
    const bool save_k_chk = ((d.p5 & NC_GDP_SSM_SAVE_K_CHK) != 0u);
    const uint32_t state_l1 = d.addr0;
    const uint32_t in_ring = d.addr1;
    const uint32_t out_ring = d.addr2;
    const uint32_t o_blks_per_tok = (nv <= 8u) ? 1u : 2u;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    nc_gdp_trisc::pack_set_fmt(true);

    if (dual_sub) {
        // Sub 0: pack o0 (BF16) + S0 (FP32) + restore BF16 CFG_REG[1] -> wake TRISC0 for S1 IMMEDIATELY in HW,
        // then publish o_ready = 1 without adding an RV32I round-trip stall onto the Sub 0 -> Sub 1 critical path!
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        nc_vec_trisc::pack_n_blocks(448u, last_toks * o_blks_per_tok, out_ring);
        nc_gdp_trisc::pack_set_fmt(false, true);
        nc_vec_trisc::pack_n_blocks(0u, nv * 2u, state_l1);
        nc_gdp_trisc::pack_set_fmt(true, true);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        nc_gdp_trisc::wait_tensix(WAIT_PACK);
        FENCE();
        d.o_ready = 1u;
        FENCE();

        // Sub 1: pack o1 (BF16) -> IMMEDIATELY release o_ready = 2 to unblock ONORM,
        // then pack S1 (FP32) + optional K0..K2 (FP32) completely off ONORM critical path!
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        nc_vec_trisc::pack_n_blocks(448u, last_toks * o_blks_per_tok, out_ring + out_stride);
        nc_gdp_trisc::wait_tensix(WAIT_PACK);
        FENCE();
        d.o_ready = 2u;
        FENCE();
        nc_gdp_trisc::pack_set_fmt(false, true);
        nc_vec_trisc::pack_n_blocks(0u, nv * 2u, d.addr3);
    } else {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        nc_vec_trisc::pack_n_blocks(448u, last_toks * o_blks_per_tok, out_ring);
        nc_gdp_trisc::wait_tensix(WAIT_PACK);
        FENCE();
        d.o_ready = 1u;
        FENCE();
        nc_gdp_trisc::pack_set_fmt(false, true);
        nc_vec_trisc::pack_n_blocks(0u, nv * 2u, state_l1);
    }

    if (save_k_chk) {
        // Dst[256..383] is untouched throughout Sub 0/1; already in FP32 pack mode!
        for (uint32_t t = 0u; t < last_toks; ++t) {
            const uint32_t tb = 256u + t * 32u;
            nc_vec_trisc::pack_n_blocks(tb + 0u, 2u, in_ring + 0x2000u + t * 512u);
            nc_vec_trisc::pack_n_blocks(tb + 8u, 2u, in_ring + 0x4000u + t * 512u);
            nc_vec_trisc::pack_n_blocks(tb + 16u, 2u, in_ring + 0x6000u + t * 512u);
        }
    }
    nc_gdp_trisc::wait_tensix(WAIT_PACK);
}

// ============================================================================
// Track B V2: WIDE_WRITE_V2 + WIDE_READ_V2 + MOE_P3_V2 - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_wide_write_v2_trisc2() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t outs[3] = {d.src1_l1, d.src2_l1, d.src3_l1};
    const uint32_t out0 = d.out0_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    nc_vec_trisc::pack_set_fmt(true);
    for (uint32_t c0 = 0u; c0 < 192u; c0 += 64u) {
        const uint32_t off = c0 << 5;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        nc_vec_trisc::pack_n_blocks(256u, 16u, outs[0] + off);
        nc_vec_trisc::pack_n_blocks(320u, 16u, outs[1] + off);
        if (c0 < 128u) {
            nc_vec_trisc::pack_n_blocks(384u, 16u, outs[2] + off);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        } else {
            // Release TRISC0 to unpack norm_w into Dst[192..383] IMMEDIATELY after S0/S1 pack,
            // overlapped 100% with S2 pack (Dst[384..447]) + TRISC1 L6+L7 reduce + 3-iter SFPU rsqrt!
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            nc_vec_trisc::pack_n_blocks(384u, 16u, outs[2] + off);
        }
    }

    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    nc_vec_trisc::pack_n_blocks(0u, 48u, out0);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    nc_vec_trisc::pack_set_fmt(false);
    nc_vec_trisc::wait_tensix(WAIT_PACK);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_wide_read_v2_trisc2() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t n_rows = d.n_rows;
    const uint32_t out0 = d.out0_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    nc_vec_trisc::pack_set_fmt(true);
    nc_vec_trisc::pack_rows_bf16(0u, n_rows, out0);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    nc_vec_trisc::pack_set_fmt(false);
    nc_vec_trisc::wait_tensix(WAIT_PACK);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_p3_v2_trisc2() {
    volatile NcVecOpDesc &d = nc_vec_trisc::vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t out0 = d.out0_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    if (mode == 0u) {
        nc_vec_trisc::pack_set_fmt(false);
        nc_vec_trisc::pack_n_blocks(0u, 12u, out0);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    } else {
        const uint32_t stride0 = d.stride0;
        const uint32_t stride1 = d.stride1;
        nc_vec_trisc::pack_set_fmt(true);
        nc_vec_trisc::pack_n_blocks(stride0, stride1 >> 2, out0);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        nc_vec_trisc::pack_set_fmt(false);
    }
    nc_vec_trisc::wait_tensix(WAIT_PACK);
}

#endif

} // namespace nc_dec_v2_trisc
