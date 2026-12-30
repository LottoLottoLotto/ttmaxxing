// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared 3-TRISC Tensix FPU/SFPU kernels for NemoChonk-Nano DSA (used identically in both
// worker_nc_dec.cpp [overlay_decode] and trisc_nc_pf.cpp [overlay_prefill]):
//   1. nc_dsa_idx_trisc{0,1,2}      : Streaming HiFi2 Q_idx @ K_idx^T + SFPU ReLU*w + SFPTRANSP 4-head sum
//   2. nc_dsa_mqa_trisc{0,1,2}      : Resident-Dst online-softmax Sparse MQA (BFP8 paged + BF16 tail)
//   3. nc_dsa_ln_wproj_trisc{0,1,2} : 32-lane SFPU LayerNorm + optional weights_proj[4, dim]
//
// Caller must define NC_TRISC_IDX (0, 1, or 2) and provide set_dma_reg(), set_base_pipelined(), wait_tensix().
#pragma once

#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "nc_fw_common.h"

namespace nc_dsa_trisc {

static inline void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 126u));
    while (!*done) {
    }
}

static inline volatile NcTensixOpDesc &op_desc() {
    return *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
}

static inline void wrcfg_reg(uint32_t reg, uint32_t val) {
    set_dma_reg(val);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, reg));
}

#if NC_TRISC_IDX == 0

static inline void unpack0_cfg_f32_direct() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (64u << 16) | 0x10u | fp32);
    wrcfg_reg(65u, 1u);
    wrcfg_reg(72u, fp32 | (1u << 11));
    wrcfg_reg(73u, 0x11u);
    wrcfg_reg(86u, (64u << 16) | 64u);
    TTI_SETC16(5u, 0u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 1u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
}

static inline void unpack0_f32_to_dst(uint32_t l1_addr, uint32_t blocks, uint32_t dst_row) {
    // Chunk <= 16 blocks (1024 floats = 4096 B) so ADC X fits in 10 bits.
    for (uint32_t b0 = 0u; b0 < blocks; b0 += 16u) {
        const uint32_t nb = (blocks - b0 < 16u) ? (blocks - b0) : 16u;
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        set_base_pipelined(L1Base::Unpack0, l1_addr + b0 * 256u);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nb * 64u - 1u));
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, (dst_row + b0 * 4u) * 4u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

static inline void unpack0_cfg_mat(uint32_t df, uint32_t faces, bool transpose,
                                   uint32_t srcb_df = uint32_t(DataFormat::BF16)) {
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    wrcfg_reg(1u, (df << 17) | (srcb_df << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (16u << 16) | 0x10u | df);
    wrcfg_reg(65u, (faces << 16) | 16u);
    wrcfg_reg(72u, transpose ? (df | (1u << 8)) : df);
    wrcfg_reg(73u, 0x03u);
    wrcfg_reg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_NOP;
}

static inline void unpack1_cfg_bf16() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
    wrcfg_reg(112u, (512u << 16) | 0x10u | bf16);
    wrcfg_reg(120u, bf16);
    wrcfg_reg(121u, 0x03u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

static inline void unpack1_cfg_tf32() {
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t tf32 = uint32_t(DataFormat::TF32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
    wrcfg_reg(112u, (512u << 16) | 0x10u | fp32);
    wrcfg_reg(120u, tf32);
    wrcfg_reg(121u, 0x03u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

// ============================================================================
// 1. Streaming Indexer (NC_OP_DSA_IDX) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_trisc0() {
    volatile NcTensixOpDesc &d = op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
    const uint32_t n_grp = d.n_grp;
    const uint32_t q_l1 = d.q_l1;
    const uint32_t ring_base = d.ring_base;
    const uint32_t ring_stride = d.ring_stride;

    tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));

    // Unpack w_idx [16 rows x 16 cols] FP32 (4 blocks = 1024 B) directly into Dst[128..143].
    unpack0_cfg_f32_direct();
    unpack0_f32_to_dst(d.aux_l1, 4u, 128u);
    wait_tensix(WAIT_UNPACK0);

    unpack1_cfg_bf16();
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    if (n_grp == 1u) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
        set_base_pipelined(L1Base::Unpack1, q_l1);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    }

    uint32_t cur_fmt = 2u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        while (d.w_ready <= s) {
            FENCE();
        }
        const uint32_t slot = s & 3u;
        const uint32_t is_bf16 = d.slot_flags[slot] & 1u;
        if (is_bf16 != cur_fmt) {
            const uint32_t df = is_bf16 ? uint32_t(DataFormat::BF16) : uint32_t(DataFormat::BFP8);
            unpack0_cfg_mat(df, 8u, true);
            cur_fmt = is_bf16;
        }
        const uint32_t k_addr = ring_base + slot * ring_stride;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            set_base_pipelined(L1Base::Unpack0, k_addr);
            if (n_grp > 1u) {
                set_base_pipelined(L1Base::Unpack1, q_l1 + g * 2048u);
            }
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
            // 2 quads = 8 faces = 128 dims
            for (uint32_t q = 0u; q < 2u; ++q) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        d.w_free = s + 1u;
        FENCE();
    }
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

// ============================================================================
// 2. Resident-Dst Sparse MQA (NC_OP_DSA_MQA) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_trisc0() {
    volatile NcTensixOpDesc &d = op_desc();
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
    const uint32_t mask_off = d.mask_off;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t tf32 = uint32_t(DataFormat::TF32);
    const uint32_t p_xend = half_rows ? 63u : (n_grp * 128u - 1u);

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_PHASE_A_DONE));

    unpack1_cfg_bf16();
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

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
        const uint32_t has_mask = (flags >> 1) & 1u;
        const uint32_t slot_base = ring_base + slot * ring_stride;
        const uint32_t df = is_bf16 ? bf16 : uint32_t(DataFormat::BFP8);

        // Optional mask_f32 [n_grp * 8 (or 4 if half_rows), 16] direct-to-Dst at Dst[32..47]
        if (has_mask) {
            unpack0_cfg_f32_direct();
            unpack0_f32_to_dst(slot_base + mask_off, half_rows ? 1u : (n_grp * 2u), 32u);
            unp0_mat_df = 0xFFFFFFFFu;
        }

        // Phase A: K (16 faces, transpose=1) & Q (16 faces, BF16) — single STALLWAIT + minimal CFG diff + g==0 bases!
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        wrcfg_reg(1u, (df << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
        if (unp0_mat_df != df) {
            wrcfg_reg(18u, 1u);
            wrcfg_reg(64u, (16u << 16) | 0x10u | df);
            wrcfg_reg(65u, (16u << 16) | 16u);
            wrcfg_reg(73u, 0x03u);
            wrcfg_reg(86u, (16u << 16) | 16u);
            TTI_SETC16(5u, 4u);
            unp0_mat_df = df;
        }
        wrcfg_reg(72u, df | (1u << 8));
        if (s > 0u || q_interleaved) {
            wrcfg_reg(112u, ((q_interleaved ? 1024u : 512u) << 16) | 0x10u | bf16);
            wrcfg_reg(120u, bf16);
        }
        set_base_pipelined(L1Base::Unpack0, slot_base);
        set_base_pipelined(L1Base::Unpack1, q_l1);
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
                set_base_pipelined(L1Base::Unpack0, slot_base);
                set_base_pipelined(L1Base::Unpack1, q_l1 + g * 4096u);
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

        // Wait for TRISC1 Phase A FPU completion (100% race-free), then pre-configure Phase C (V + P) and
        // pre-unpack V quad 0 completely hidden behind TRISC1 Phase B softmax & TRISC2 P packing!
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_PHASE_A_DONE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_PHASE_A_DONE));
        const uint32_t v_addr = slot_base + (is_bf16 ? 8192u : 4352u);
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        wrcfg_reg(1u, (df << 17) | (tf32 << 21) | (fp32 << 25) | (1u << 29));
        wrcfg_reg(72u, df);
        wrcfg_reg(112u, (512u << 16) | 0x10u | fp32);
        wrcfg_reg(120u, tf32);
        set_base_pipelined(L1Base::Unpack0, v_addr);
        set_base_pipelined(L1Base::Unpack1, p_l1);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        tensix_instruction(TT_OP_SETADCXX(2u, p_xend, 0u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);

        // Wait for TRISC2 to pack P [m_rows, 16] FP32 -> p_l1, then fire P (quad 0) + quads 1..3 immediately!
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        for (uint32_t q = 1u; q < 4u; ++q) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        d.w_free = s + 1u;
        FENCE();
    }
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

// ============================================================================
// 3. 32-Lane SFPU LayerNorm + Optional weights_proj[4, dim] - TRISC0
// ============================================================================
static inline void unpack0_bf16_chunks_to_srca(uint32_t l1_addr, uint32_t total_rows) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_FPU);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (16u << 16) | 0x10u | bf16);
    wrcfg_reg(72u, bf16);
    wrcfg_reg(73u, 0x03u);
    wrcfg_reg(86u, (16u << 16) | 16u);
    TTI_SETC16(5u, 4u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t r0 = 0u; r0 < total_rows; r0 += 64u) {
        const uint32_t nr = (total_rows - r0 < 64u) ? (total_rows - r0) : 64u;
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        wrcfg_reg(65u, nr);
        set_base_pipelined(L1Base::Unpack0, l1_addr + r0 * 32u);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nr * 16u - 1u));
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
        TTI_SETADC(1u, 1u, 1u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    wait_tensix(WAIT_UNPACK0);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_ln_wproj_trisc0() {
    volatile NcTensixOpDesc &d = op_desc();
    const uint32_t seq = d.op;
    const uint32_t dim = d.ln_dim;
    const uint32_t n_rows = dim >> 4;
    const uint32_t ln_x_l1 = d.ln_x_l1;
    const uint32_t ln_w_l1 = d.ln_w_l1;
    const uint32_t ln_b_l1 = d.ln_b_l1;
    const uint32_t ln_wp_l1 = d.ln_wp_l1;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    // 1. Unpack x[dim] BF16 -> SrcA (TRISC1 MOVA2D into Dst[0..n_rows-1])
    unpack0_bf16_chunks_to_srca(ln_x_l1, n_rows);

    // 2. Optional weights_proj[4, dim] BF16 -> SrcA continuously (ZERO per-head semaphore/wrcfg stalls!)
    if (ln_wp_l1 != 0u) {
        unpack0_bf16_chunks_to_srca(ln_wp_l1, 4u * n_rows);
    }

    // 3. Affine nw & nb FP32 chunks (<= 96 rows = 24 blocks each -> Dst[192..287] and Dst[288..383]); skip if ln_w_l1==0
    if (ln_w_l1 != 0u) {
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 96u) {
            const uint32_t nr = (n_rows - r0 < 96u) ? (n_rows - r0) : 96u;
            const uint32_t nb = nr >> 2;
            tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
            unpack0_cfg_f32_direct();
            unpack0_f32_to_dst(ln_w_l1 + r0 * 64u, nb, 192u);
            unpack0_f32_to_dst(ln_b_l1 + r0 * 64u, nb, 288u);
            wait_tensix(WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        }
    }

    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

#elif NC_TRISC_IDX == 1

static inline void sfpu_load_imm32(uint32_t reg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
}

static inline void sfpu_max_l0_l1() {
    TTI_SFPSWAP(0u, 1u, 0u, 9u); // L0 = max(L0, L1), L1 = min(L0, L1)
    TTI_SFPNOP;
}

static inline void sfpu_hmax8_l0() {
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    sfpu_max_l0_l1();
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    sfpu_max_l0_l1();
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    sfpu_max_l0_l1();
}

static inline void sfpu_hsum8_l0() {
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

static inline void sfpu_reduce_l67_to_l0() {
    TTI_SFPADD(10u, 7u, 6u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPMOV(0u, 0u, 1u, 2u);
    TTI_SFPMOV(0u, 0u, 2u, 2u);
    TTI_SFPMOV(0u, 0u, 3u, 2u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
    sfpu_hsum8_l0();
}

static inline void sfpu_relu_lreg(uint32_t r) {
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    tensix_instruction(TT_OP_SFPSETCC(0u, r, 0u, 0u));
    tensix_instruction(TT_OP_SFPMOV(0u, 9u, r, 0u));
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

static inline void emit_hifi4_quad_mvmul(uint32_t d) {
    // 4 fidelity phases (HiFi4) = exact 8x8-bit BF16 x BF16 and BF16 x BFP8 on Blackhole FPU!
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        const bool last = (ph == 3u);
        tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, d + 0u));
        tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, d + 8u));
        tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, d + 0u));
        tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, 0u, last ? 7u : 4u, d + 8u));
    }
}

// ============================================================================
// 1. Streaming Indexer (NC_OP_DSA_IDX) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_trisc1() {
    volatile NcTensixOpDesc &d = op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        return;
    }
    const uint32_t n_grp = d.n_grp;

    TTI_SETC16(14u, 0x0810u);
    TTI_SETC16(30u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    // Record HiFi4 quad MVMULs (16 insns each) into REPLAY slots 0..15 (d=0) and 16..31 (d=16)
    TTI_REPLAY(0u, 16u, 0u, 1u);
    emit_hifi4_quad_mvmul(0u);
    if (n_grp == 2u) {
        TTI_REPLAY(16u, 16u, 0u, 1u);
        emit_hifi4_quad_mvmul(16u);
    }
    while (d.sem_init_done != seq) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        if (s > 0u) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        }
        // g = 0: rows 0..7 -> Dst[0..7] (+ odd fold Dst[8..15])
        TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
        TTI_REPLAY(0u, 16u, 0u, 0u);
        TTI_REPLAY(0u, 16u, 0u, 0u);
        if (n_grp == 2u) {
            // g = 1: rows 8..15 -> Dst[16..23] (+ odd fold Dst[24..31])
            TTI_ZEROACC(1u, 1u, 0u, 0u, 1u);
            TTI_REPLAY(16u, 16u, 0u, 0u);
            TTI_REPLAY(16u, 16u, 0u, 0u);
        }

        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        const uint32_t out_dst = half ? 48u : 32u;

        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            // Token 0 -> L0
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 0u + eo));
            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 8u + eo));
            TTI_SFPADD(10u, 0u, 4u, 0u, 0u);
            sfpu_relu_lreg(0u);
            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 128u + eo));
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);

            // Token 1 -> L1
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 4u + eo));
            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 12u + eo));
            TTI_SFPADD(10u, 1u, 4u, 1u, 0u);
            sfpu_relu_lreg(1u);
            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 132u + eo));
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);

            if (n_grp == 2u) {
                // Token 2 -> L2
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 16u + eo));
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 24u + eo));
                TTI_SFPADD(10u, 2u, 4u, 2u, 0u);
                sfpu_relu_lreg(2u);
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 136u + eo));
                TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);

                // Token 3 -> L3
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 20u + eo));
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 28u + eo));
                TTI_SFPADD(10u, 3u, 4u, 3u, 0u);
                sfpu_relu_lreg(3u);
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 140u + eo));
                TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
                TTI_SFPNOP;
            } else {
                TTI_SFPMOV(0u, 9u, 2u, 2u);
                TTI_SFPMOV(0u, 9u, 3u, 2u);
            }

            // Transpose 4 tokens x 4 heads -> rows 0..3 = tokens 0..3, regs L0..L3 = heads 0..3 -> sum!
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
            TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
            TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, out_dst + eo));
        }

        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        half ^= 1u;
    }

    TTI_SETC16(14u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 2. Resident-Dst Sparse MQA (NC_OP_DSA_MQA) - TRISC1
// ============================================================================
static inline void record_exp_neg_replay0() {
    // Load hardware SFPU constant registers L11..L14 via L0 + SFPCONFIG (SFPLOADI cannot write L11..L14!).
    sfpu_load_imm32(0u, 0x3FB8AA3Bu);
    TTI_SFPCONFIG(0u, 11u, 0u); // L11 = log2(e) = 1.44269504f
    sfpu_load_imm32(0u, 0x4B400000u);
    TTI_SFPCONFIG(0u, 12u, 0u); // L12 = 12582912.0f
    sfpu_load_imm32(0u, 0x3E75FDE0u);
    TTI_SFPCONFIG(0u, 13u, 0u); // L13 = c2 = ln(2)^2 / 2 = 0.24022651f
    sfpu_load_imm32(0u, 0x3F317218u);
    TTI_SFPCONFIG(0u, 14u, 0u); // L14 = ln(2) = 0.69314718f
    // 20-instruction degree-4 exp(L0 <= 0) -> L2 (clobbers L0..L4, preserves L5..L7, max rel err < 1e-5!)
    TTI_REPLAY(0u, 20u, 0u, 1u);
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPADDI(0x42AEu, 1u, 0u);
    TTI_SFPMOV(0u, 9u, 2u, 2u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(4095u, 1u, 1u, 9u);
    TTI_SFPMUL(0u, 11u, 9u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 12u, 1u, 0u);
    TTI_SFPADD(10u, 1u, 12u, 3u, 2u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
    TTI_SFPLOADI(4u, 0u, 0x3C1Eu);
    TTI_SFPLOADI(3u, 8u, 0x3D63u);
    TTI_SFPLOADI(3u, 10u, 0x5847u);
    TTI_SFPMAD(4u, 0u, 3u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 13u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 14u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
    TTI_SFPIADD(127u, 1u, 1u, 5u);
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 0u, 9u, 2u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_trisc1() {
    volatile NcTensixOpDesc &d = op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        return;
    }
    const uint32_t n_grp = d.n_grp;
    const uint32_t norm_bf16 = d.normalize_bf16 & 1u;
    const bool half_rows = ((d.normalize_bf16 & 2u) != 0u) && (n_grp == 1u);
    const bool q_interleaved = ((d.normalize_bf16 & 4u) != 0u) && (n_grp == 2u);
    const uint32_t face_stride = (n_grp == 2u) ? 16u : 8u;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    TTI_SETC16(30u, 0x0000u);
    record_exp_neg_replay0();
    // Record Phase A prefixes: slots 20..22 (db=0) and 23..26 (db=16, 4 slots when q_interleaved); slots 27..30 Phase C!
    TTI_REPLAY(20u, 3u, 0u, 1u);
    tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 0u));
    tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 8u));
    tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 0u));
    if (n_grp == 2u) {
        if (q_interleaved) {
            TTI_REPLAY(23u, 4u, 0u, 1u);
            TTI_INCRWC(0u, 0u, 8u, 0u);
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 16u));
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 24u));
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 16u));
        } else {
            TTI_REPLAY(23u, 3u, 0u, 1u);
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 16u));
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 24u));
            tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, 16u));
        }
    }
    // Initialize m_loc = -2^51 (0xD9000000), l_loc = 0.0f, Acc[256..] = 0.0f
    const uint32_t n_zb = n_grp * 8u;
    for (uint32_t z = 0u; z < n_zb; ++z) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, 16u + z));
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_load_imm32(0u, 0xD9000000u); // -2^51 ≈ -2.25e15f (strictly >> mask -2^100!)
    TTI_SFPMOV(0u, 9u, 1u, 2u);       // 0.0f
    for (uint32_t r = 0u; r < n_grp * 8u; r += 4u) {
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 48u + r));
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, 64u + r));
    }
    TTI_STALLWAIT(STALL_MATH | STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

    for (uint32_t s = 0u; s < num_blks; ++s) {
        while (d.w_ready <= s) {
            FENCE();
        }
        const uint32_t has_mask = (d.slot_flags[s & 3u] >> 1) & 1u;

        // Phase A: Q @ K^T (HiFi4, 4 quads = 16 faces = 256 dims)
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        if (q_interleaved) {
            // Single-pass K reuse across both groups g=0 (SrcB[f*16+0..7]) & g=1 (SrcB[f*16+8..15])!
            TTI_SETC16(14u, 0x1010u); // SrcA += 16, SrcB += 16
            TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
            TTI_ZEROACC(1u, 1u, 0u, 0u, 1u);
            for (uint32_t q = 0u; q < 4u; ++q) {
                // g = 0 (keep DVALID on phase 3!)
                TTI_REPLAY(20u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, 8u));
                TTI_REPLAY(20u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, 8u));
                TTI_REPLAY(20u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, 8u));
                TTI_REPLAY(20u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 7u, 8u));
                // g = 1 (clear DVALID on phase 3!)
                TTI_REPLAY(23u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, 24u));
                TTI_REPLAY(23u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, 24u));
                TTI_REPLAY(23u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, 24u));
                TTI_REPLAY(23u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, 24u));
            }
        } else {
            TTI_SETC16(14u, 0x0810u);
            for (uint32_t g = 0u; g < n_grp; ++g) {
                const uint32_t db = g * 16u;
                const uint32_t rep = (g == 0u) ? 20u : 23u;
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, g));
                for (uint32_t q = 0u; q < 4u; ++q) {
                    tensix_instruction(TT_OP_REPLAY(rep, 3u, 0u, 0u));
                    tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, db + 8u));
                    tensix_instruction(TT_OP_REPLAY(rep, 3u, 0u, 0u));
                    tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, db + 8u));
                    tensix_instruction(TT_OP_REPLAY(rep, 3u, 0u, 0u));
                    tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, db + 8u));
                    tensix_instruction(TT_OP_REPLAY(rep, 3u, 0u, 0u));
                    tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, db + 8u));
                }
            }
        }

        // Phase B: Fold odd tiles + optional mask + Online Softmax + P + Rescale Acc.
        // Post NC_SEM_PHASE_A_DONE immediately so TRISC0 pre-configures Phase C + pre-unpacks V quad 0 during softmax!
        TTI_STALLWAIT(STALL_SFPU | STALL_SYNC, WAIT_FPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_PHASE_A_DONE));
        const uint32_t sub_lim = half_rows ? 4u : 8u;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t s_db = g * 16u;
            const uint32_t m_db = g * 8u;
            for (uint32_t sub = 0u; sub < sub_lim; sub += 4u) {
                const uint32_t sr = s_db + sub;
                const uint32_t mr = m_db + sub;
                // Fold even cols + odd cols, keeping S_even in L5 and S_odd in L7 (ZERO Dst spill/reload!)
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, sr + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, sr + 8u));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                if (has_mask) {
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 32u + mr + 0u));
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                }
                TTI_SFPMOV(0u, 0u, 5u, 0u); // L5 = S_even

                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, sr + 2u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, sr + 10u));
                TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
                if (has_mask) {
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 32u + mr + 2u));
                    TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
                }
                TTI_SFPMOV(0u, 1u, 7u, 0u); // L7 = S_odd

                // m_blk = max(L0, L1) reduced across 8 lanes -> all 8 lanes hold row max (preserves L5, L7)!
                sfpu_max_l0_l1();
                sfpu_hmax8_l0();

                // m_new = max(m_blk, m_old); on s == 0 skip alpha=exp(m_old-m_new) since l_old==0 and Acc==0!
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 48u + mr));
                if (s > 0u) {
                    TTI_SFPMOV(0u, 1u, 6u, 0u); // L6 = m_old
                    sfpu_max_l0_l1();           // L0 = m_new
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 48u + mr));
                    TTI_SFPMOV(0u, 0u, 3u, 0u);      // L3 = m_new
                    TTI_SFPADD(10u, 6u, 3u, 0u, 2u); // L0 = m_old - m_new <= 0
                    TTI_SFPMOV(0u, 3u, 6u, 0u);      // L6 = m_new (preserved across REPLAY!)
                    TTI_REPLAY(0u, 20u, 0u, 0u);     // L2 = alpha (clobbers L0..L4, preserves L5..L7!)
                    tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, 80u + mr));
                } else {
                    sfpu_max_l0_l1(); // L0 = m_new (still max with -2^51 for 100%-masked safety!)
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 48u + mr));
                    TTI_SFPMOV(0u, 0u, 6u, 0u); // L6 = m_new
                }

                // P_even = exp(S_even - m_new) directly from L5 (ZERO SFPLOAD!)
                TTI_SFPADD(10u, 5u, 6u, 0u, 2u);
                TTI_REPLAY(0u, 20u, 0u, 0u); // L2 = P_even (preserves L6, L7)
                TTI_SFPMOV(0u, 2u, 5u, 0u);  // L5 = P_even
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, sr + 0u));

                // P_odd = exp(S_odd - m_new) directly from L7 (ZERO SFPLOAD!)
                TTI_SFPADD(10u, 7u, 6u, 0u, 2u);
                TTI_REPLAY(0u, 20u, 0u, 0u); // L2 = P_odd (preserves L5)
                TTI_SFPADD(10u, 5u, 2u, 0u, 0u); // L0 = P_even + P_odd
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, sr + 2u));

                // l_new = (s > 0) ? (l_old * alpha + sum(P)) : sum(P)
                sfpu_hsum8_l0();
                if (s > 0u) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + mr));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 80u + mr));
                    TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                }
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 64u + mr));
            }
        }

        // P[0..7] is complete in Dst[0..7] (+16..23): release TRISC2 (pack P) + TRISC0 (unpack V, P) NOW
        // so V+P unpack overlaps completely with Rescale Acc[256..] *= alpha below!
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

        // Rescale resident Acc[256..] *= alpha (skip on s == 0 since Acc is already 0!)
        // 4-way interleaved SFPLOAD/SFPMUL/SFPSTORE removes 3-cycle SFPU RAW pipeline stalls.
        if (s > 0u) {
            tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 80u));
            if (!half_rows) {
                tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 84u));
            }
            if (n_grp == 2u) {
                tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 88u));
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 92u));
            }
            if (half_rows) {
                for (uint32_t f = 0u; f < 16u; f += 2u) {
                    const uint32_t ab0 = 256u + f * face_stride;
                    const uint32_t ab1 = ab0 + face_stride;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ab0 + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, ab0 + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, ab1 + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, ab1 + 2u));
                    TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                    TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
                    TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ab0 + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, ab0 + 2u));
                    tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, ab1 + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ab1 + 2u));
                }
            } else {
                for (uint32_t f = 0u; f < 16u; ++f) {
                    const uint32_t ab = 256u + f * face_stride;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ab + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, ab + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, ab + 4u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, ab + 6u));
                    TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                    TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                    TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ab + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, ab + 2u));
                    tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, ab + 4u));
                    tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ab + 6u));

                    if (n_grp == 2u) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ab + 8u));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, ab + 10u));
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, ab + 12u));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, ab + 14u));
                        TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                        TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                        TTI_SFPMUL(2u, 7u, 9u, 2u, 0u);
                        TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ab + 8u));
                        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, ab + 10u));
                        tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, ab + 12u));
                        tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, ab + 14u));
                    }
                }
            }
        }

        // Phase C: Acc[256..] += P[m_rows, 16] @ V[16, 256] (HiFi4, 4 quads of 4 output faces, REPLAY slots 27..30)
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETC16(14u, 0x0010u); // SrcA += 16, SrcB += 0
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t ab = 256u + q * 4u * face_stride;
            if (n_grp == 1u) {
                TTI_REPLAY(27u, 3u, 1u, 1u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 0u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 8u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 16u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 24u));
                TTI_REPLAY(27u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 24u));
                TTI_REPLAY(27u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 24u));
                TTI_REPLAY(27u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, ab + 24u));
            } else {
                // g = 0 (SrcB[0..7]), 4 phases (do not clear DVALID on phase 3!)
                TTI_REPLAY(27u, 3u, 1u, 1u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 0u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 16u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 32u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 48u));
                TTI_REPLAY(27u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 48u));
                TTI_REPLAY(27u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 48u));
                TTI_REPLAY(27u, 3u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 7u, ab + 48u));
                // g = 1 (SrcB[8..15]), 4 phases (clear DVALID on phase 3!)
                TTI_REPLAY(27u, 4u, 1u, 1u);
                TTI_INCRWC(0u, 0u, 8u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 8u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 24u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 2u, ab + 40u));
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 56u));
                TTI_REPLAY(27u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 56u));
                TTI_REPLAY(27u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, ab + 56u));
                TTI_REPLAY(27u, 4u, 0u, 0u);
                tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, ab + 56u));
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    }

    if (norm_bf16 != 0u) {
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t r = 0u; r < n_grp * 8u; r += 4u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 64u + r));
            TTI_SFPMOV(0u, 9u, 1u, 2u);      // L1 = 0.0f
            TTI_SFPADD(10u, 9u, 0u, 3u, 2u); // L3 = -l
            TTI_SFPENCC(3u, 0u, 0u, 10u);
            TTI_SFPSETCC(0u, 3u, 0u, 0u);    // CC = (l > 0)
            TTI_SFPARECIP(0u, 0u, 1u, 0u);
            TTI_SFPLOADI(3u, 0u, 16384u);    // 2.0f
            TTI_SFPMAD(0u, 1u, 3u, 2u, 1u);
            TTI_SFPNOP;
            TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);
            TTI_SFPNOP;
            TTI_SFPMAD(0u, 1u, 3u, 2u, 1u);
            TTI_SFPNOP;
            TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);
            TTI_SFPNOP;
            TTI_SFPENCC(0u, 0u, 0u, 10u);
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, 80u + r));
        }
        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 80u));
        tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 84u));
        if (n_grp == 2u) {
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 88u));
            tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 92u));
        }
        for (uint32_t f = 0u; f < 16u; ++f) {
            const uint32_t ab = 256u + f * face_stride;
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ab + 0u + eo));
                TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ab + 0u + eo));

                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ab + 4u + eo));
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ab + 4u + eo));

                if (n_grp == 2u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ab + 8u + eo));
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ab + 8u + eo));

                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ab + 12u + eo));
                    TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ab + 12u + eo));
                }
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    }
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

    TTI_SETC16(14u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 3. 32-Lane SFPU LayerNorm + Optional weights_proj[4, dim] - TRISC1
// ============================================================================
static inline void mova2d_chunks(uint32_t total_rows, uint32_t dst_base) {
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    for (uint32_t r0 = 0u; r0 < total_rows; r0 += 64u) {
        const uint32_t nr = (total_rows - r0 < 64u) ? (total_rows - r0) : 64u;
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t i = 0u; i < nr; i += 8u) {
            tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dst_base + r0 + i));
        }
        TTI_CLEARDVALID(1u, 0u);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_ln_wproj_trisc1() {
    volatile NcTensixOpDesc &d = op_desc();
    const uint32_t seq = d.op;
    const uint32_t dim = d.ln_dim;
    const uint32_t n_rows = dim >> 4;
    const uint32_t has_wp = (d.ln_wp_l1 != 0u) ? 1u : 0u;
    const uint32_t scale_bits = d.ln_scale_bits;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    // 1. Move x[dim] from SrcA -> Dst[0..n_rows-1]
    mova2d_chunks(n_rows, 0u);

    // 2. Optional weights_proj[4, dim]: stream 64-row chunks continuously from TRISC0 SrcA (overlaps UNPACR w/ SFPU!)
    if (has_wp) {
        for (uint32_t h = 0u; h < 4u; ++h) {
            TTI_SFPMOV(0u, 9u, 6u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            for (uint32_t r0 = 0u; r0 < n_rows; r0 += 64u) {
                const uint32_t nr = (n_rows - r0 < 64u) ? (n_rows - r0) : 64u;
                TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
                for (uint32_t i = 0u; i < nr; i += 8u) {
                    tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, 192u + i));
                }
                TTI_CLEARDVALID(1u, 0u);
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                for (uint32_t r = 0u; r < nr; r += 4u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r0 + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r + 0u));
                    TTI_SFPMAD(0u, 1u, 6u, 6u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r0 + r + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r + 2u));
                    TTI_SFPMAD(0u, 1u, 7u, 7u, 0u);
                }
            }
            sfpu_reduce_l67_to_l0();
            // Load scale AFTER sfpu_reduce_l67_to_l0 because SFPTRANSP transposes BOTH {L0..L3} and {L4..L7}!
            sfpu_load_imm32(5u, scale_bits);
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 400u + h * 4u));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED)); // TRISC2 packs 4 heads from Dst[400,404,408,412]
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    }

    // 3..5. LayerNorm Pass 1..3 (skip when ln_w_l1 == 0 -> WPROJ-ONLY mode!)
    if (d.ln_w_l1 != 0u) {
        // 3. LayerNorm Pass 1: mean = sum(x) / dim -> L5
        TTI_SFPMOV(0u, 9u, 6u, 2u);
        TTI_SFPMOV(0u, 9u, 7u, 2u);
        for (uint32_t r = 0u; r < n_rows; r += 4u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            TTI_SFPADD(10u, 0u, 6u, 6u, 0u);
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
            TTI_SFPADD(10u, 1u, 7u, 7u, 0u);
        }
        sfpu_reduce_l67_to_l0();
        sfpu_load_imm32(4u, (dim == 3072u) ? 0x39AAAAABu : 0x3C000000u);
        TTI_SFPMUL(0u, 4u, 9u, 5u, 0u); // L5 = mean

        // 4. LayerNorm Pass 2: center x in-place and accumulate sum((x - mean)^2)
        TTI_SFPMOV(0u, 9u, 6u, 2u);
        TTI_SFPMOV(0u, 9u, 7u, 2u);
        for (uint32_t r = 0u; r < n_rows; r += 4u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            TTI_SFPADD(10u, 0u, 5u, 0u, 2u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);

            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
            TTI_SFPADD(10u, 1u, 5u, 1u, 2u);
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
            TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
        }
        sfpu_reduce_l67_to_l0();
        sfpu_load_imm32(4u, (dim == 3072u) ? 0x39AAAAABu : 0x3C000000u);
        sfpu_load_imm32(3u, 0x358637BDu); // 1e-6f
        TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);   // L0 = var/dim + 1e-6f

        // Exact 3-NR FP32 rsqrt(L0) -> L5 in SFPU (eliminates TRISC2 scalar pack + CPU roundtrip!)
        TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
        sfpu_load_imm32(2u, 0x5F375A86u);
        TTI_SFPIADD(0u, 2u, 1u, 6u);
        TTI_SFPLOADI(2u, 0u, 0x3F00u);  // 0.5f
        TTI_SFPMUL(0u, 2u, 9u, 2u, 0u); // L2 = 0.5 * var_eps
        TTI_SFPLOADI(3u, 0u, 0x3FC0u);  // 1.5f
        TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
        TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
        TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
        TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
        TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
        TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
        TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
        TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
        TTI_SFPMUL(1u, 4u, 9u, 5u, 0u); // L5 = inv_std

        // 5. LayerNorm Pass 3: affine y = (x - mean) * inv_std * nw + nb -> RNE BF16 -> pack!
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 96u) {
            const uint32_t nr = (n_rows - r0 < 96u) ? (n_rows - r0) : 96u;
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
            for (uint32_t r = 0u; r < nr; r += 4u) {
                for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r0 + r + eo));
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r + eo));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 288u + r + eo));
                    TTI_SFPMAD(0u, 1u, 2u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r0 + r + eo));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif NC_TRISC_IDX == 2

static inline void pack_set_fmt(bool bf16_out) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    wrcfg_reg(70u, bf16_out ? 0x00000051u : 0x00000001u);
    wrcfg_reg(68u, 0u);
    wrcfg_reg(71u, 0u);
    wrcfg_reg(12u, 64u << 16);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

static inline void pack_4rows(uint32_t dst_row, uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

static inline void pack_8rows(uint32_t dst_row, uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

static inline void pack_n_blocks(uint32_t dst_row, uint32_t n_blocks, uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    for (uint32_t b = 1u; b < n_blocks; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

// ============================================================================
// 1. Streaming Indexer (NC_OP_DSA_IDX) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_trisc2() {
    volatile NcTensixOpDesc &d = op_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.num_blks;
    if (num_blks == 0u) {
        return;
    }
    const uint32_t out_l1 = d.out_l1;
    const uint32_t out_stride = d.out_stride;

    pack_set_fmt(false); // FP32 output
    while (d.sem_init_done != seq) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_4rows(half ? 48u : 32u, out_l1 + s * out_stride);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        half ^= 1u;
    }
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 2. Resident-Dst Sparse MQA (NC_OP_DSA_MQA) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_trisc2() {
    volatile NcTensixOpDesc &d = op_desc();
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
    const uint32_t norm_bf16 = d.normalize_bf16 & 1u;
    const bool half_rows = ((d.normalize_bf16 & 2u) != 0u) && (n_grp == 1u);

    pack_set_fmt(false); // FP32 for P packing (10-bit TF32 SrcB in Phase C!)
    while (d.sem_init_done != seq) {
        FENCE();
    }

    for (uint32_t s = 0u; s < num_blks; ++s) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        if (half_rows) {
            pack_4rows(0u, p_l1);
        } else {
            pack_8rows(0u, p_l1);
            if (n_grp == 2u) {
                pack_8rows(16u, p_l1 + 512u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }

    // Final output pack
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_EMPTY, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
    if (norm_bf16 != 0u) {
        pack_set_fmt(true); // BF16 output
        pack_n_blocks(256u, 32u, out_l1);
        if (n_grp == 2u) {
            pack_n_blocks(384u, 32u, out_l1 + 4096u);
        }
    } else if (half_rows) {
        pack_4rows(48u, out_l1);
        pack_4rows(64u, out_l1 + 1024u);
        for (uint32_t f = 0u; f < 16u; ++f) {
            pack_4rows(256u + f * 8u, out_l1 + 2048u + f * 512u);
        }
    } else {
        pack_n_blocks(48u, 2u * n_grp, out_l1);
        pack_n_blocks(64u, 2u * n_grp, out_l1 + 1024u);
        pack_n_blocks(256u, 32u, out_l1 + 2048u);
        if (n_grp == 2u) {
            pack_n_blocks(384u, 32u, out_l1 + 2048u + 8192u);
        }
    }
    wait_tensix(WAIT_PACK);
    pack_set_fmt(false); // Always leave Packer in clean FP32 mode
    FENCE();
    d.pack_done = seq;
    FENCE();
}

// ============================================================================
// 3. 32-Lane SFPU LayerNorm + Optional weights_proj[4, dim] - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_ln_wproj_trisc2() {
    volatile NcTensixOpDesc &d = op_desc();
    const uint32_t seq = d.op;
    const uint32_t dim = d.ln_dim;
    const uint32_t n_rows = dim >> 4;
    const uint32_t has_wp = (d.ln_wp_l1 != 0u) ? 1u : 0u;
    const uint32_t wout_l1 = d.ln_wout_l1;
    const uint32_t out_l1 = d.out_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    if (has_wp) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_set_fmt(false); // FP32 for w_proj scalar packs (strictly after SEMWAIT -> zero TRISC0 THCON race!)
        for (uint32_t h = 0u; h < 4u; ++h) {
            // Pack 1 row (64 B = 16 floats) per head -> wout_l1 + h * 64
            TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
            set_base_pipelined(L1Base::Pack, wout_l1 + h * 64u);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, 400u + h * 4u));
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }

    if (d.ln_w_l1 != 0u) {
        // Pack final LayerNorm BF16 chunks (<= 24 blocks = 3072 B each; rsqrt computed in SFPU!)
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 96u) {
            const uint32_t nr = (n_rows - r0 < 96u) ? (n_rows - r0) : 96u;
            const uint32_t nb = nr >> 2;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            if (r0 == 0u) {
                pack_set_fmt(true); // Strictly after SEMWAIT -> zero TRISC0 THCON DMA REG 0 race!
            }
            pack_n_blocks(r0, nb, out_l1 + r0 * 32u);
            wait_tensix(WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }
        pack_set_fmt(false);
    }
}

#endif

} // namespace nc_dsa_trisc
