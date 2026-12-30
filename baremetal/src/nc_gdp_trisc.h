// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared 3-TRISC Tensix FPU/SFPU kernels for NemoChonk-Nano 32L Gated Delta Product (GDP),
// used identically in both worker_nc_dec.cpp [overlay_decode] and trisc_nc_pf.cpp [overlay_prefill]:
//   20. run_gdp_db_trisc{0,1,2}     : Exact HiFi4 BF16xBF16 FPU MVMUL -> FP32 (w_decay + w_beta)
//   21. run_gdp_conv_trisc{0,1,2}   : Streaming 4-tap causal conv1d + exact SFPU SiLU + RNE BF16 (64 ch)
//   22. run_gdp_qknorm_trisc{0,1,2} : Per-head Q/K L2-norm (lo|hi de-split) + d/beta in 32-lane SFPU
//   23. run_gdp_ssm_trisc{0,1,2}    : Resident-Dst pure-FP32 3-step Householder SSM (nv=4 or nv=16)
//   24. run_gdp_onorm_trisc{0,1,2}  : Batched SFPU RMSNormGated(group_size=64, silu, eps=1e-5) -> RNE BF16
//
// Caller must define NC_TRISC_IDX (0, 1, or 2). Zero .bss globals (trisc.ld enforces SIZEOF(.bss) == 0).
#pragma once

#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "nc_fw_common.h"

namespace nc_gdp_trisc {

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

static inline volatile NcGdpOpDesc &gdp_desc() {
    return *(volatile NcGdpOpDesc *)NC_GDP_OP_ADDR;
}

static inline void wrcfg_reg(uint32_t reg, uint32_t val) {
    set_dma_reg(val);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, reg));
}

#if NC_TRISC_IDX == 0

static inline void unpack0_cfg_f32_direct(bool pack_bf16 = false) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t out_df = pack_bf16 ? bf16 : fp32;
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (out_df << 25) | (1u << 29));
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

static inline void unpack0_cfg_bf16_srca(bool pack_bf16 = false) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t out_df = pack_bf16 ? bf16 : fp32;
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_FPU);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (out_df << 25) | (1u << 29));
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
}

static inline void unpack0_bf16_chunks_fast(uint32_t l1_addr, uint32_t total_rows) {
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
}

static inline void unpack_cleanup() {
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 511u, 0u);
}

// ============================================================================
// 20. Exact HiFi4 BF16xBF16 FPU MVMUL -> FP32 (w_decay + w_beta) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_trisc0() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t k_tiles = d.p0 & 0xFFFFu;
    const uint32_t k_start = d.p0 >> 16;
    const uint32_t n_grp = d.p1;
    const bool row1 = (d.p2 != 0u);
    const uint32_t n_strips = d.p3 & 0xFFFFu;
    const uint32_t total_k = (d.p3 >> 16) ? (d.p3 >> 16) : k_tiles;
    const uint32_t w_base = d.addr0;
    const uint32_t x_base = d.addr1;
    const uint32_t x_tile_b = row1 ? 32u : 256u;
    const uint32_t x_grp_b = total_k * x_tile_b;
    const uint32_t x_off_b = k_start * x_tile_b;
    const uint32_t w_strip_b = k_tiles * 512u;

    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (16u << 16) | 0x10u | bf16);
    wrcfg_reg(72u, bf16 | (1u << 8)); // transpose = 1 for W[16, 16] on SrcA
    wrcfg_reg(73u, 0x03u);
    wrcfg_reg(86u, (16u << 16) | 16u);
    wrcfg_reg(112u, ((row1 ? 64u : 512u) << 16) | 0x10u | bf16);
    wrcfg_reg(120u, bf16);
    wrcfg_reg(121u, 0x03u);
    TTI_SETC16(5u, 4u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    for (uint32_t s = 0u; s < n_strips; ++s) {
        const uint32_t w_addr = w_base + s * w_strip_b;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            set_base_pipelined(L1Base::Unpack1, x_base + g * x_grp_b + x_off_b);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);

            for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
                const uint32_t rem = k_tiles - first_t;
                const uint32_t ct = (rem < 128u) ? rem : 128u;
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                wrcfg_reg(65u, (ct << 16) | 16u);
                set_base_pipelined(L1Base::Unpack0, w_addr + first_t * 512u);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

                for (uint32_t k = 0u; k < ct; k += 4u) {
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                }
            }
        }
    }
    unpack_cleanup();
}

// ============================================================================
// 21. Streaming 4-Tap Causal conv1d + Exact SFPU SiLU + RNE BF16 - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_conv_trisc0() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t win_toks = d.p1;
    const uint32_t last_toks = d.p2;
    const uint32_t in_stride = d.p3;
    const uint32_t flags = d.p5;
    const uint32_t conv_w_l1 = d.addr0;
    const uint32_t in_ring = d.addr1;

    tensix_instruction(TT_OP_SEMINIT(15u, 1u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);

    // Unpack conv_w [4 taps][64 ch] FP32 ONCE into Dst[0..15]
    unpack0_cfg_f32_direct(true);
    unpack0_f32_to_dst(conv_w_l1, 4u, 0u);
    wait_tensix(WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

    unpack0_cfg_bf16_srca(true);
    d.sem_init_done = seq;
    FENCE();

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        while (d.w_ready <= wi) {
            FENCE();
        }
        const uint32_t nt = (flags & 1u) ? uint32_t(d.win_nt[wi]) : ((wi + 1u < n_win) ? win_toks : last_toks);
        const uint32_t slot = wi & 1u;
        unpack0_bf16_chunks_fast(in_ring + slot * in_stride, (3u + nt) * 4u);
        wait_tensix(WAIT_UNPACK0);
        d.w_free = wi + 1u;
        FENCE();
    }
    unpack_cleanup();
}

// ============================================================================
// 22. Per-Head Q/K L2-Norm (lo|hi de-split) + d/beta - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_qknorm_trisc0() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nt = d.p0;
    const uint32_t qk_in = d.addr0;
    const uint32_t db_in = d.addr1;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);

    // Phase A: unpack db_in (2 FP32 blocks: dec[16] in Dst[0..3], beta[3][16] in Dst[4..7])
    unpack0_cfg_f32_direct();
    unpack0_f32_to_dst(db_in, 2u, 0u);
    wait_tensix(WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

    // Phase B: stream Q, K0, K1, K2 (each lo[nt, 64] + hi[nt, 64] BF16 -> SrcA)
    unpack0_cfg_bf16_srca();
    d.sem_init_done = seq;
    FENCE();

    const uint32_t rows = nt * 4u;
    for (uint32_t v = 0u; v < 4u; ++v) {
        const uint32_t vbase = qk_in + v * 4096u;
        unpack0_bf16_chunks_fast(vbase, rows);
        unpack0_bf16_chunks_fast(vbase + 2048u, rows);
    }
    unpack_cleanup();
}

// ============================================================================
// 23. Resident-Dst Pure-FP32 3-Step Householder SSM (nv=4 or nv=16) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_ssm_trisc0() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nv = d.p0;
    const uint32_t n_win = d.p1;
    const uint32_t win_toks = d.p2;
    const uint32_t last_toks = d.p3;
    const uint32_t in_stride = d.p4;
    const bool dual_sub = ((d.p5 & 2u) != 0u);
    const bool pre_qknorm = ((d.p5 & NC_GDP_SSM_PRE_QKNORM) != 0u);
    const uint32_t state_l1 = d.addr0;
    const uint32_t in_ring = d.addr1;

    tensix_instruction(TT_OP_SEMINIT(15u, pre_qknorm ? 0u : 1u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, (dual_sub || pre_qknorm) ? 0u : 1u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);

    // Unpack S[nv, 128] FP32 ONCE into Dst[0 .. 8*nv - 1] before publishing sem_init_done.
    unpack0_cfg_f32_direct(!pre_qknorm);
    unpack0_f32_to_dst(state_l1, nv * 2u, 0u);
    wait_tensix(WAIT_UNPACK0);
    if (pre_qknorm) {
        unpack0_cfg_bf16_srca(false);
    }

    d.sem_init_done = seq;
    FENCE();

    if (pre_qknorm) {
        // Phase 1: stream raw Q, K0, K1, K2 BF16 (lo + hi) -> SrcA once BRISC sets w_ready >= 1.
        while (d.w_ready < 1u) {
            FENCE();
        }
        const uint32_t rows = last_toks * 4u;
        const uint32_t qk_in = d.qk_l1;
        for (uint32_t v = 0u; v < 4u; ++v) {
            const uint32_t vbase = qk_in + v * 4096u;
            unpack0_bf16_chunks_fast(vbase, rows);
            unpack0_bf16_chunks_fast(vbase + 2048u, rows);
        }
        wait_tensix(WAIT_UNPACK0);
        // Wait for TRISC1 to finish all MOVA2D + Q/K L2-norm before switching Unpack0 to direct-to-Dst FP32.
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));

        // Phase 2: unpack raw dec/beta FP32 (512 B) -> Dst[384..391] once BRISC sets w_ready >= 2.
        while (d.w_ready < 2u) {
            FENCE();
        }
        unpack0_cfg_f32_direct(false);
        unpack0_f32_to_dst(d.db_l1, 2u, 384u);
        wait_tensix(WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

        if (dual_sub) {
            // Wait until TRISC2 packed o0 + S0 and restored CFG_REG[1], AND BRISC prefetched S1 (w_ready >= 3).
            tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
            while (d.w_ready < 3u) {
                FENCE();
            }
            unpack0_f32_to_dst(d.addr3, nv * 2u, 0u);
            wait_tensix(WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        }
        unpack_cleanup();
        return;
    }

    if (dual_sub) {
        while (d.w_ready < 1u) {
            FENCE();
        }
        // Unpack all last_toks <= 4 tokens' (k0, k1, k2, q) ONCE into Dst[256..383] (reused by sub 1!).
        for (uint32_t t = 0u; t < last_toks; ++t) {
            const uint32_t dst_t = 256u + t * 32u;
            unpack0_f32_to_dst(in_ring + 0x2000u + t * 512u, 2u, dst_t + 0u);
            unpack0_f32_to_dst(in_ring + 0x4000u + t * 512u, 2u, dst_t + 8u);
            unpack0_f32_to_dst(in_ring + 0x6000u + t * 512u, 2u, dst_t + 16u);
            unpack0_f32_to_dst(in_ring + 0x0000u + t * 512u, 2u, dst_t + 24u);
        }
        wait_tensix(WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

        // Wait until TRISC2 packed o0 + S0 and restored CFG_REG[1] (pack_set_fmt(true, true)),
        // AND BRISC finished prefetching S1 into d.addr3 (d.w_ready >= 2u), then unpack S1 -> Dst[0..8*nv-1].
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        while (d.w_ready < 2u) {
            FENCE();
        }
        unpack0_f32_to_dst(d.addr3, nv * 2u, 0u);
        wait_tensix(WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        unpack_cleanup();
        return;
    }

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        while (d.w_ready <= wi) {
            FENCE();
        }
        const uint32_t wt = (wi + 1u < n_win) ? win_toks : last_toks;
        const uint32_t sbase = in_ring + (wi & 1u) * in_stride;

        for (uint32_t t0 = 0u; t0 < wt; t0 += 4u) {
            const uint32_t nt4 = (wt - t0 < 4u) ? (wt - t0) : 4u;
            // Serialize UNPACR(0) direct-to-Dst with TRISC1 SFPSTORE (avoid Dst write-port clash!).
            tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
            for (uint32_t st = 0u; st < nt4; ++st) {
                const uint32_t t = t0 + st;
                const uint32_t dst_t = 256u + st * 32u;
                // k0 -> +0, k1 -> +8, k2 -> +16, q -> +24
                unpack0_f32_to_dst(sbase + 0x2000u + t * 512u, 2u, dst_t + 0u);
                unpack0_f32_to_dst(sbase + 0x4000u + t * 512u, 2u, dst_t + 8u);
                unpack0_f32_to_dst(sbase + 0x6000u + t * 512u, 2u, dst_t + 16u);
                unpack0_f32_to_dst(sbase + 0x0000u + t * 512u, 2u, dst_t + 24u);
            }
            wait_tensix(WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        }
    }
    unpack_cleanup();
}

// ============================================================================
// 24. Batched SFPU RMSNormGated(group_size=64, silu, eps=1e-5) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_onorm_trisc0() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_tok = d.p0 & 0xFFFFu;
    const bool stream_o = ((d.p0 & NC_GDP_ONORM_STREAM_O) != 0u);
    const uint32_t onw_l1 = d.addr0;
    const uint32_t o_in_l1 = d.addr1;
    const uint32_t g_in_l1 = d.addr2;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);

    // Unpack o_norm_w[64] FP32 into Dst[0..3]
    unpack0_cfg_f32_direct(true);
    unpack0_f32_to_dst(onw_l1, 1u, 0u);
    wait_tensix(WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

    unpack0_cfg_bf16_srca(true);
    d.sem_init_done = seq;
    FENCE();

    const uint32_t rows = n_tok * 4u;
    if (stream_o) {
        unpack0_bf16_chunks_fast(g_in_l1, rows);
        while (d.w_ready < 1u) {
            FENCE();
        }
        unpack0_bf16_chunks_fast(o_in_l1, rows);
    } else {
        unpack0_bf16_chunks_fast(o_in_l1, rows);
        unpack0_bf16_chunks_fast(g_in_l1, rows);
    }
    unpack_cleanup();
}

#elif NC_TRISC_IDX == 1

static inline void sfpu_load_imm32(uint32_t lreg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(lreg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(lreg, 10u, bits & 0xFFFFu));
}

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

// Configure L13=log2(e), L14=ln(2) and record REPLAY(0, 27) for exact FP32 exp(L0 <= 0) -> L2.
// Clobbers: L0..L5. Leaves L6, L7 untouched!
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_init_exp_neg_replay() {
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    sfpu_load_imm32(0u, 0x3FB8AA3Bu); // log2(e)
    TTI_SFPCONFIG(0u, 13u, 0u);
    sfpu_load_imm32(0u, 0x3F317218u); // ln(2)
    TTI_SFPCONFIG(0u, 14u, 0u);
    TTI_REPLAY(0u, 27u, 0u, 1u);
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPADDI(0x42AEu, 1u, 0u); // L1 = x + 87.0
    TTI_SFPMOV(0u, 9u, 2u, 2u);   // L2 = 0.0 (unconditional)
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(4095u, 1u, 1u, 9u); // CC = (x + 87.0 >= 0)
    TTI_SFPMUL(0u, 13u, 9u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 19264u); // 1.5 * 2^23
    TTI_SFPADDI(19264u, 1u, 0u);
    TTI_SFPADD(10u, 1u, 3u, 3u, 2u);
    TTI_SFPMUL(3u, 14u, 9u, 3u, 0u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
    TTI_SFPLOADI(4u, 8u, 0x3C08u); // 1/120
    TTI_SFPLOADI(4u, 10u, 0x8889u);
    TTI_SFPLOADI(5u, 8u, 0x3D2Au); // 1/24
    TTI_SFPLOADI(5u, 10u, 0xAAABu);
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPLOADI(5u, 8u, 0x3E2Au); // 1/6
    TTI_SFPLOADI(5u, 10u, 0xAAABu);
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPLOADI(5u, 0u, 16128u); // 0.5
    TTI_SFPMAD(4u, 0u, 5u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
    TTI_SFPIADD(127u, 1u, 1u, 5u);
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 0u, 9u, 2u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

static inline void sfpu_exp_neg_l0_to_l2() {
    TTI_REPLAY(0u, 27u, 0u, 0u);
}

// Exact FP32 sigmoid(L0) -> L0 across [-inf, +inf], preserves original x in L7 and leaves L6 untouched!
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_sigmoid_l0() {
    TTI_SFPMOV(0u, 0u, 7u, 0u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u); // L0 = -|x| <= 0
    sfpu_exp_neg_l0_to_l2();       // L2 = exp(-|x|)
    TTI_SFPADD(10u, 2u, 10u, 0u, 0u);
    TTI_SFPARECIP(0u, 0u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 16384u); // 2.0f
    TTI_SFPMAD(0u, 1u, 3u, 0u, 1u);
    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u); // L0 = 1 / (1 + exp(-|x|))
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 7u, 0u, 0u); // lanes with x < 0
    TTI_SFPMUL(2u, 0u, 9u, 0u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

static inline void sfpu_silu_l0() {
    sfpu_sigmoid_l0();
    TTI_SFPMUL(7u, 0u, 9u, 0u, 0u);
}

// Exact FP32 softplus(L0) = max(x, 0) + log1p(exp(-|x|)) -> L0 (< 5e-7 error, L6 untouched!).
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_softplus_l0() {
    TTI_SFPMOV(0u, 0u, 7u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 7u, 0u, 0u); // lanes with x < 0 -> L7 = 0.0f
    TTI_SFPMOV(0u, 9u, 7u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u); // L0 = -|x| <= 0
    sfpu_exp_neg_l0_to_l2();       // L2 = u = exp(-|x|) in [0, 1]
    TTI_SFPLOADI(3u, 0u, 0x4000u); // L3 = 2.0f
    TTI_SFPADD(10u, 2u, 3u, 0u, 0u);
    TTI_SFPARECIP(0u, 0u, 1u, 0u);
    TTI_SFPMAD(0u, 1u, 3u, 0u, 1u);
    TTI_SFPMUL(1u, 0u, 9u, 1u, 0u); // L1 = 1 / (2 + u)
    TTI_SFPMUL(2u, 1u, 9u, 0u, 0u); // L0 = t = u / (2 + u) in [0, 1/3]
    TTI_SFPMUL(0u, 0u, 9u, 1u, 0u); // L1 = t^2
    sfpu_load_imm32(4u, 0x3DE38E39u); // 1/9
    sfpu_load_imm32(5u, 0x3E124925u); // 1/7
    TTI_SFPMAD(4u, 1u, 5u, 4u, 0u);
    sfpu_load_imm32(5u, 0x3E4CCCCDu); // 1/5
    TTI_SFPMAD(4u, 1u, 5u, 4u, 0u);
    sfpu_load_imm32(5u, 0x3EAAAAABu); // 1/3
    TTI_SFPMAD(4u, 1u, 5u, 4u, 0u);
    TTI_SFPMAD(4u, 1u, 10u, 4u, 0u); // 1 + t^2*(...)
    TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);  // L0 = 2 * t
    TTI_SFPMAD(0u, 4u, 7u, 0u, 0u);  // L0 = max(x, 0) + 2*t*p
}

// Circular 8-lane horizontal sum within each of the 4 SFPU sub-vectors (mod1=3: SUBVEC_SHFLROR1).
// Leaves the exact 8-lane sum replicated across ALL 8 lanes of each sub-vector!
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_hreduce8_l0() {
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

// Full 32-lane sum of L0 replicated across ALL 32 lanes of L0.
// Warning: uses SFPTRANSP (also transposes L4..L7!).
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_reduce32_broadcast_l0() {
    TTI_SFPMOV(0u, 0u, 1u, 2u);
    TTI_SFPMOV(0u, 0u, 2u, 2u);
    TTI_SFPMOV(0u, 0u, 3u, 2u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    sfpu_hreduce8_l0();
}

// Exact 32-lane vectorized FP32 rsqrt(L0) -> L0 for L0 > 0 (< 1e-6 error, 2 NR steps).
// Clobbers: L1..L4. Leaves L5..L7 untouched!
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_rsqrt_l0() {
    // L1 = uint32(L0) >> 1 (logical shift right by 1: SRC_LREGC=4 | SHIFT_IMM=1 -> mod1=5)
    TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
    sfpu_load_imm32(2u, 0x5F375A86u);
    // L1 = L2 - L1 (CC_NONE=4 | ARG_2SCOMP_LREG_DST=2 -> mod1=6)
    TTI_SFPIADD(0u, 2u, 1u, 6u);
    TTI_SFPLOADI(2u, 0u, 0x3F00u); // 0.5f
    TTI_SFPMUL(0u, 2u, 9u, 2u, 0u); // L2 = 0.5 * x
    TTI_SFPLOADI(3u, 0u, 0x3FC0u); // 1.5f
    // NR 1
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u); // L4 = 1.5 - (0.5*x)*y^2
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    // NR 2
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
}

// ============================================================================
// 20. Exact HiFi4 BF16xBF16 FPU MVMUL -> FP32 (w_decay + w_beta) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_trisc1() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t k_tiles = d.p0 & 0xFFFFu;
    const uint32_t n_grp = d.p1;
    const bool row1 = (d.p2 != 0u);
    const uint32_t n_strips = d.p3 & 0xFFFFu;
    const uint32_t total = n_strips * n_grp;
    const uint32_t quads = k_tiles >> 2;
    const uint32_t bc = row1 ? 1u : 0u;

    // Exact 4-phase HiFi4 BF16xBF16 -> FP32 (C16[32]=0x2000 from thread_setup already increments FID by +1!).
    tensix_instruction(TT_OP_SETC16(14u, row1 ? 0x0110u : 0x0810u));
    TTI_SETC16(30u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    // 2 halves x 16 insns (4 phases x 4 MVMULs) = 32 REPLAY slots exact!
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t db = h ? 64u : 0u;
        tensix_instruction(TT_OP_REPLAY(h ? 16u : 0u, 16u, 0u, 1u));
        for (uint32_t p = 0u; p < 4u; ++p) {
            const bool last = (p == 3u);
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, db + 0u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, db + 8u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, db + 0u));
            tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, bc, last ? 7u : 4u, db + 8u));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (d.sem_init_done != seq) {
        FENCE();
    }

    uint32_t half = 0u;
    const uint32_t lim = row1 ? 4u : 8u;
    for (uint32_t pass = 0u; pass < total; ++pass) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 16u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb + 1u));
        for (uint32_t q = 0u; q < quads; ++q) {
            tensix_instruction(TT_OP_REPLAY(rep_slot, 16u, 0u, 0u));
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t eo = 0u; eo < lim; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        half ^= 1u;
    }

    // Restore default Tensix state for worker_nc_dec / trisc_nc_pf!
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 21. Streaming 4-Tap Causal conv1d + Exact SFPU SiLU + RNE BF16 - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_conv_trisc1() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t win_toks = d.p1;
    const uint32_t last_toks = d.p2;
    const uint32_t flags = d.p5;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    // Wait for conv_w[4][64] in Dst[0..15]
    tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
    sfpu_init_exp_neg_replay();

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        const uint32_t nt = (flags & 1u) ? uint32_t(d.win_nt[wi]) : ((wi + 1u < n_win) ? win_toks : last_toks);
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));

        mova2d_chunks((3u + nt) * 4u, 16u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        // In-place 4-tap conv1d + exact SiLU + RNE BF16 (overwrites dead x[t] at Dst[16 + t*4]).
        for (uint32_t t = 0u; t < nt; ++t) {
            const uint32_t dst_t = 16u + t * 4u;
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dst_t + 0u + eo));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 0u + eo));
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dst_t + 4u + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 4u + eo));
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dst_t + 8u + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 8u + eo));
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, dst_t + 12u + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 12u + eo));
                TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                sfpu_silu_l0();
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_t + eo));
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 22. Per-Head Q/K L2-Norm (lo|hi de-split) + d/beta - TRISC1
// ============================================================================
// Shared SFPU helpers used bit-identically by both standalone GDP_QKNORM and fused GDP_SSM (PRE_QKNORM).
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_compute_db_inplace(
    uint32_t dst_base, uint32_t neg_exp_a_bits, uint32_t dt_bias_bits) {
    // d = exp(-exp(A_log) * softplus(dec + dt_bias)) in Dst[dst_base..+3], beta[0..2] = sigmoid(bet) in Dst[+4..+7]
    for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dst_base + eo));
        sfpu_load_imm32(6u, dt_bias_bits);
        TTI_SFPADD(10u, 0u, 6u, 0u, 0u);
        sfpu_softplus_l0();
        sfpu_load_imm32(6u, neg_exp_a_bits);
        TTI_SFPMUL(0u, 6u, 9u, 0u, 0u); // g <= 0
        sfpu_exp_neg_l0_to_l2();        // L2 = exp(g)
        tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, dst_base + eo));

        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, dst_base + 4u + eo));
        sfpu_sigmoid_l0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dst_base + 4u + eo));
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_l2norm_qk_vec(
    uint32_t nt, uint32_t lo_base, uint32_t hi_base, uint32_t out_base, uint32_t out_stride, bool scale_q) {
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint32_t lb = lo_base + t * 4u;
        const uint32_t hb = hi_base + t * 4u;
        const uint32_t ob = out_base + t * out_stride;
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, lb + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, lb + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, hb + 0u));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, hb + 2u));
        TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
        TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
        TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
        TTI_SFPMAD(3u, 3u, 0u, 0u, 0u);
        sfpu_reduce32_broadcast_l0();
        sfpu_load_imm32(1u, 0x358637BDu); // 1e-6f
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        sfpu_rsqrt_l0();
        if (scale_q) {
            sfpu_load_imm32(1u, 0x3DB504F3u); // 128^-0.5 = 0.08838834765f
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        }
        TTI_SFPMOV(0u, 0u, 5u, 0u);

        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, lb + 0u));
        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + 0u));
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, lb + 2u));
        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + 2u));
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, hb + 0u));
        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + 4u));
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, hb + 2u));
        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + 6u));
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_qknorm_trisc1() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nt = d.p0;
    const uint32_t neg_exp_a_bits = d.p1;
    const uint32_t dt_bias_bits = d.p2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
    sfpu_init_exp_neg_replay();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    // Phase A: d = exp(-exp(A_log) * softplus(dec + dt_bias)) in Dst[0..3], beta[0..2] = sigmoid(bet) in Dst[4..7]
    sfpu_compute_db_inplace(0u, neg_exp_a_bits, dt_bias_bits);
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

    // Phase B: v = 0 (Q, scaled by 128^-0.5), v = 1..3 (K0, K1, K2)
    const uint32_t rows = nt * 4u;
    for (uint32_t v = 0u; v < 4u; ++v) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        mova2d_chunks(rows, 0u);
        mova2d_chunks(rows, 64u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        sfpu_l2norm_qk_vec(nt, 0u, 64u, 128u, 8u, v == 0u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 23. Resident-Dst Pure-FP32 3-Step Householder SSM (nv=4 or nv=16) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void ssm_record_replays() {
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    // Slots 0..8 (9 insns): read-only S[v] . L4..L7 -> L0
    TTI_REPLAY(0u, 9u, 0u, 1u);
    TTI_SFPLOAD(1u, 3u, 0u, 0u);
    TTI_SFPLOAD(2u, 3u, 0u, 2u);
    TTI_SFPMUL(4u, 1u, 9u, 0u, 0u);
    TTI_SFPMUL(5u, 2u, 9u, 3u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 4u);
    TTI_SFPLOAD(2u, 3u, 0u, 6u);
    TTI_SFPMAD(6u, 1u, 0u, 0u, 0u);
    TTI_SFPMAD(7u, 2u, 3u, 3u, 0u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 0u);

    // Slots 9..20 (12 insns): hh=1,2 d=1.0f fast path S = S + L3 * L4..L7 (ZERO SFPMUL(1.0)!)
    TTI_REPLAY(9u, 12u, 0u, 1u);
    TTI_SFPLOAD(1u, 3u, 0u, 0u);
    TTI_SFPLOAD(2u, 3u, 0u, 2u);
    TTI_SFPMAD(4u, 3u, 1u, 1u, 0u);
    TTI_SFPMAD(5u, 3u, 2u, 2u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 4u);
    TTI_SFPSTORE(2u, 3u, 0u, 2u);
    TTI_SFPLOAD(2u, 3u, 0u, 6u);
    TTI_SFPMAD(6u, 3u, 1u, 1u, 0u);
    TTI_SFPMAD(7u, 3u, 2u, 2u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 4u);
    TTI_SFPSTORE(2u, 3u, 0u, 6u);

    // Slots 21..28 (8 insns): hh=0 half-0 fused decay+rank-1 update S[0,2] = L11 * S[0,2] + L3 * L4..L5
    TTI_REPLAY(21u, 8u, 0u, 1u);
    TTI_SFPLOAD(1u, 3u, 0u, 0u);
    TTI_SFPLOAD(2u, 3u, 0u, 2u);
    TTI_SFPMUL(1u, 11u, 9u, 1u, 0u);
    TTI_SFPMUL(2u, 11u, 9u, 2u, 0u);
    TTI_SFPMAD(4u, 3u, 1u, 1u, 0u);
    TTI_SFPMAD(5u, 3u, 2u, 2u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 0u);
    TTI_SFPSTORE(2u, 3u, 0u, 2u);
}

[[gnu::noinline, gnu::optimize("O2")]] static void run_gdp_ssm_trisc1() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nv = d.p0;
    const uint32_t ng = nv >> 2; // 1 (nv=4), 2 (nv=8), or 4 (nv=16)
    const uint32_t n_win = d.p1;
    const uint32_t win_toks = d.p2;
    const uint32_t last_toks = d.p3;
    const uint32_t in_stride = d.p4;
    const bool dual_sub = ((d.p5 & 2u) != 0u);
    const bool pre_qknorm = ((d.p5 & NC_GDP_SSM_PRE_QKNORM) != 0u);
    const uint32_t dv0 = d.p6;
    const uint32_t in_ring = d.addr1;
    const uint32_t o_row_step = (nv <= 8u) ? 4u : 8u;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    // S[nv, 128] FP32 is already in Dst[0 .. 8*nv - 1] before TRISC0 published sem_init_done.
    if (pre_qknorm) {
        sfpu_init_exp_neg_replay();
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        const uint32_t rows = last_toks * 4u;
        for (uint32_t v = 0u; v < 4u; ++v) {
            mova2d_chunks(rows, 128u);
            mova2d_chunks(rows, 144u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            const uint32_t slot_v = (v == 0u) ? 3u : (v - 1u);
            sfpu_l2norm_qk_vec(last_toks, 128u, 144u, 256u + slot_v * 8u, 32u, v == 0u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        // Stall RV32I until BRISC published fresh d.exp_a_bits & d.dt_bias_bits (before w_ready = 2)!
        while (d.w_ready < 2u) {
            FENCE();
        }
        sfpu_compute_db_inplace(384u, d.exp_a_bits, d.dt_bias_bits);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

        // Record SSM replays while TRISC2 packs d/beta (and optional K checkpoint) to in_ring!
        ssm_record_replays();
        // Wait for TRISC2 to finish packing d/beta to L1 and drain RV32I before reading d_arr / b_arr!
        tensix_instruction(TT_OP_SEMWAIT(STALL_THCON | STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        wait_tensix(WAIT_SFPU);
        FENCE();
    } else {
        ssm_record_replays();
    }

    const uint32_t n_outer = dual_sub ? 2u : n_win;
    for (uint32_t oi = 0u; oi < n_outer; ++oi) {
        const uint32_t wi = dual_sub ? 0u : oi;
        const uint32_t cur_dv0 = dual_sub ? (dv0 + oi * nv) : dv0;
        // Wait for BRISC to finish populating in_ring[wi & 1] BEFORE RV32I reads d, beta, V!
        if (!pre_qknorm && (!dual_sub || oi == 0u)) {
            while (d.w_ready <= wi) {
                FENCE();
            }
        }
        const uint32_t wt = (wi + 1u < n_win) ? win_toks : last_toks;
        const uint32_t sbase = in_ring + (wi & 1u) * in_stride;
        const auto *d_arr = (const uint32_t *)(sbase + 0x8000u);
        const auto *b_arr = (const uint32_t *)(sbase + 0x8100u);

        if (!dual_sub && !pre_qknorm) {
            // Wait until TRISC2 finished packing previous window's o from Dst[448..511].
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }

        for (uint32_t t0 = 0u; t0 < wt; t0 += 4u) {
            const uint32_t nt4 = (wt - t0 < 4u) ? (wt - t0) : 4u;
            if (!pre_qknorm || oi > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_FILLED, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            }

            for (uint32_t st = 0u; st < nt4; ++st) {
                const uint32_t t = t0 + st;
                const uint32_t tok_dst = 256u + st * 32u;

                // Load scalar d[t] into hardware SFPU constant L11 ONCE per token (zero Dst[168] spill/reload!).
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                sfpu_load_imm32(0u, d_arr[t]);
                TTI_SFPCONFIG(0u, 11u, 0u);

                // 3 Householder delta-rule steps (hh=0 fuses decay d in L11; hh=1,2 skip SFPMUL(1.0)!)
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const uint32_t k_dst = tok_dst + hh * 8u;
                    const auto *vr = (const uint16_t *)(sbase + 0x8200u + hh * 2048u + t * 128u + cur_dv0 * 2u);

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
                    sfpu_load_imm32(0u, b_arr[hh * 16u + t]);
                    TTI_SFPCONFIG(0u, 12u, 0u); // L12 = beta[hh][t]

                    for (uint32_t g = 0u; g < ng; ++g) {
                        const uint32_t pb = 128u + g * 8u;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pb + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, pb + 2u));
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, pb + 4u));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, pb + 6u));
                        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                        TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        sfpu_hreduce8_l0();
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 160u + g * 2u));

                        // Load 4 BF16 targets v[4g .. 4g+3] directly via SFPLOADI + SFPTRANSP
                        tensix_instruction(TT_OP_SFPLOADI(0u, 0u, vr[g * 4u + 0u]));
                        tensix_instruction(TT_OP_SFPLOADI(1u, 0u, vr[g * 4u + 1u]));
                        tensix_instruction(TT_OP_SFPLOADI(2u, 0u, vr[g * 4u + 2u]));
                        tensix_instruction(TT_OP_SFPLOADI(3u, 0u, vr[g * 4u + 3u]));
                        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 160u + g * 2u));
                        if (hh == 0u) {
                            TTI_SFPMUL(1u, 11u, 9u, 1u, 0u); // d * v_pred
                        }
                        TTI_SFPADD(10u, 0u, 1u, 0u, 2u); // v - (d?)*v_pred
                        TTI_SFPMUL(0u, 12u, 9u, 0u, 0u); // delta[4g..4g+3] in subvecs 0..3
                        TTI_SFPMOV(0u, 0u, 1u, 2u);
                        TTI_SFPMOV(0u, 0u, 2u, 2u);
                        TTI_SFPMOV(0u, 0u, 3u, 2u);
                        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                        const uint32_t db = 176u + g * 8u;
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + 0u));
                        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, db + 2u));
                        tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, db + 4u));
                        tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, db + 6u));
                    }

                    // 3. Pass 2: for even ng (nv=8,16), 3*ng SFPTRANSPs is even so L4..L7 already hold k[hh]!
                    if ((ng & 1u) != 0u) {
                        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, k_dst + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, k_dst + 2u));
                        tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, k_dst + 4u));
                        tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, k_dst + 6u));
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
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
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t pb = 128u + g * 8u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pb + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, pb + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, pb + 4u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, pb + 6u));
                    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    sfpu_hreduce8_l0();
                    TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 448u + t * o_row_step + g * 2u));
                }
            }
            if (!dual_sub && !pre_qknorm) {
                // Wait for SFPU before letting TRISC0 unpack next sub-batch into Dst[256..383].
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            }
        }
        if (!dual_sub) {
            // Stall RV32I until TRISC0 finished reading Q/K AND SFPU finished all tokens of window wi!
            wait_tensix(WAIT_SFPU);
            d.w_free = wi + 1u;
            FENCE();
        } else {
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            if (oi == 1u) {
                wait_tensix(WAIT_SFPU);
                d.w_free = 1u;
                FENCE();
            }
        }
        // Signal TRISC2 to pack outputs (and in dual_sub / pre_qknorm, S too!).
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    }

    if (!dual_sub && !pre_qknorm) {
        // Signal TRISC2 to pack final resident state S[nv, 128] FP32 from Dst[0 .. 8*nv - 1].
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 24. Batched SFPU RMSNormGated(group_size=64, silu, eps=1e-5) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_onorm_trisc1() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_tok = d.p0 & 0xFFFFu;
    const bool stream_o = ((d.p0 & NC_GDP_ONORM_STREAM_O) != 0u);

    while (d.sem_init_done != seq) {
        FENCE();
    }
    tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
    sfpu_init_exp_neg_replay();

    const uint32_t rows = n_tok * 4u;
    if (stream_o) {
        // Pre-unpack gate & pre-compute SiLU(g) in Dst[144..] while SSM cores are still running!
        mova2d_chunks(rows, 144u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t k = 0u; k < n_tok; ++k) {
            const uint32_t gb = 144u + k * 4u;
            for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, gb + eo));
                sfpu_silu_l0();
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, gb + eo));
            }
        }
        mova2d_chunks(rows, 16u); // o[n_tok, 64] -> Dst[16..143] once BRISC sets w_ready = 1!
    } else {
        mova2d_chunks(rows, 16u);  // o[n_tok, 64] -> Dst[16..143]
        mova2d_chunks(rows, 144u); // gate[n_tok, 64] -> Dst[144..271]
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    for (uint32_t k = 0u; k < n_tok; ++k) {
        const uint32_t ob = 16u + k * 4u;
        const uint32_t gb = 144u + k * 4u;

        // Even 32 lanes: z0 = o0 * SiLU(g0), L6 = z0^2
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, gb + 0u));
        if (!stream_o) {
            sfpu_silu_l0();
        }
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, ob + 0u));
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + 0u));
        TTI_SFPMUL(0u, 0u, 9u, 6u, 0u);

        // Odd 32 lanes: z1 = o1 * SiLU(g1), L0 = z0^2 + z1^2
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, gb + 2u));
        if (!stream_o) {
            sfpu_silu_l0();
        }
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, ob + 2u));
        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + 2u));
        TTI_SFPMAD(0u, 0u, 6u, 0u, 0u);

        // 32-lane reduction -> inv_rms = rsqrt(sq * (1/64) + 1e-5) in ALL 32 lanes of L5!
        sfpu_reduce32_broadcast_l0();
        sfpu_load_imm32(1u, 0x3C800000u); // 1/64
        sfpu_load_imm32(2u, 0x3727C5ACu); // 1e-5f
        TTI_SFPMAD(0u, 1u, 2u, 0u, 0u);
        sfpu_rsqrt_l0();
        TTI_SFPMOV(0u, 0u, 5u, 0u);

        // Scale z * inv_rms * o_norm_w + RNE BF16
        for (uint32_t eo = 0u; eo <= 2u; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, ob + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 0u + eo));
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, ob + eo));
        }
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif NC_TRISC_IDX == 2

static inline void pack_set_fmt(bool bf16_out, bool set_cfg1 = false) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    if (set_cfg1) {
        const uint32_t bf16 = uint32_t(DataFormat::BF16);
        const uint32_t fp32 = uint32_t(DataFormat::FP32);
        const uint32_t out_df = bf16_out ? bf16 : fp32;
        wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (out_df << 25) | (1u << 29));
    }
    wrcfg_reg(18u, 1u);
    wrcfg_reg(70u, bf16_out ? 0x00000551u : 0x00000001u);
    wrcfg_reg(68u, 0u);
    wrcfg_reg(71u, 0u);
    wrcfg_reg(12u, (bf16_out ? 32u : 64u) << 16);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

static inline void pack_blocks(uint32_t dst_row, uint32_t n_blocks, uint32_t out_l1, bool bf16_out) {
    const uint32_t blk_b = bf16_out ? 128u : 256u;
    for (uint32_t b0 = 0u; b0 < n_blocks; b0 += 16u) {
        const uint32_t nb = (n_blocks - b0 < 16u) ? (n_blocks - b0) : 16u;
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        set_base_pipelined(L1Base::Pack, out_l1 + b0 * blk_b);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row + b0 * 4u));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        for (uint32_t b = 1u; b < nb; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
}

// ============================================================================
// 20. Exact HiFi4 BF16xBF16 FPU MVMUL -> FP32 (w_decay + w_beta) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_db_trisc2() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_grp = d.p1;
    const bool row1 = (d.p2 != 0u);
    const uint32_t n_strips = d.p3 & 0xFFFFu;
    const uint32_t out_base = d.addr2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_fmt(false);

    uint32_t half = 0u;
    for (uint32_t s = 0u; s < n_strips; ++s) {
        for (uint32_t g = 0u; g < n_grp; ++g) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
            set_base_pipelined(L1Base::Pack, out_base + (s * n_grp + g) * 512u);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, half ? 64u : 0u));
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            if (row1) {
                TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
            } else {
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            }
            wait_tensix(WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            half ^= 1u;
        }
    }
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 21. Streaming 4-Tap Causal conv1d + Exact SFPU SiLU + RNE BF16 - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_conv_trisc2() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t win_toks = d.p1;
    const uint32_t last_toks = d.p2;
    const uint32_t out_stride = d.p4;
    const uint32_t flags = d.p5;
    const uint32_t out_ring = d.addr2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_fmt(true);

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        while (wi >= 2u && d.o_free <= (wi - 2u)) {
            FENCE();
        }
        const uint32_t nt = (flags & 1u) ? uint32_t(d.win_nt[wi]) : ((wi + 1u < n_win) ? win_toks : last_toks);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_blocks(16u, nt, out_ring + (wi & 1u) * out_stride, true);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        d.o_ready = wi + 1u;
        FENCE();
    }
    pack_set_fmt(false, true);
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 22. Per-Head Q/K L2-Norm (lo|hi de-split) + d/beta - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_qknorm_trisc2() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nt = d.p0;
    const uint32_t pkt_out = d.addr2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_fmt(false);

    // Phase A: pack d[16] + beta[3][16] (2 FP32 blocks = 512 B) to pkt_out + 0x8000
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    pack_blocks(0u, 2u, pkt_out + 0x8000u, false);
    wait_tensix(WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

    // Phase B: pack Q, K0, K1, K2 (nt * 2 FP32 blocks each -> +0x0000, +0x2000, +0x4000, +0x6000)
    for (uint32_t v = 0u; v < 4u; ++v) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_blocks(128u, nt * 2u, pkt_out + v * 0x2000u, false);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    }
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 23. Resident-Dst Pure-FP32 3-Step Householder SSM (nv=4 or nv=16) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_ssm_trisc2() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t nv = d.p0;
    const uint32_t n_win = d.p1;
    const uint32_t win_toks = d.p2;
    const uint32_t last_toks = d.p3;
    const bool dual_sub = ((d.p5 & 2u) != 0u);
    const bool pre_qknorm = ((d.p5 & NC_GDP_SSM_PRE_QKNORM) != 0u);
    const bool save_k_chk = pre_qknorm && ((d.p5 & NC_GDP_SSM_SAVE_K_CHK) != 0u);
    const uint32_t out_stride = d.p5 & ~0xFu;
    const uint32_t state_l1 = d.addr0;
    const uint32_t out_ring = d.addr2;
    const uint32_t chk_base = (!dual_sub && ((d.p5 & 1u) != 0u)) ? d.addr3 : 0u; // explicit bit-0 gated spec chk base
    const uint32_t o_blks_per_tok = (nv <= 8u) ? 1u : 2u;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    if (pre_qknorm) {
        // Pack d/beta FP32 (512 B) to in_ring + 0x8000 (and optional K0..K2 for defer_chk replay!), then switch to BF16.
        pack_set_fmt(false);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        const uint32_t in_ring = d.addr1;
        pack_blocks(384u, 2u, in_ring + 0x8000u, false);
        if (save_k_chk) {
            for (uint32_t t = 0u; t < last_toks; ++t) {
                const uint32_t tb = 256u + t * 32u;
                pack_blocks(tb + 0u, 2u, in_ring + 0x2000u + t * 512u, false);
                pack_blocks(tb + 8u, 2u, in_ring + 0x4000u + t * 512u, false);
                pack_blocks(tb + 16u, 2u, in_ring + 0x6000u + t * 512u, false);
            }
        }
        wait_tensix(WAIT_PACK);
        pack_set_fmt(true, true);
        wait_tensix(WAIT_PACK);
        FENCE();
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    } else {
        pack_set_fmt(true);
    }

    if (dual_sub) {
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
            pack_blocks(448u, last_toks * o_blks_per_tok, out_ring + sub * out_stride, true);
            wait_tensix(WAIT_PACK);
            if (sub == 1u) {
                // Early o1 release: let BRISC push o1 to ONORM while TRISC2 packs S1 (8 KiB)!
                d.o_ready = 2u;
                FENCE();
            }
            pack_set_fmt(false, true);
            pack_blocks(0u, nv * 2u, (sub == 0u) ? state_l1 : d.addr3, false);
            wait_tensix(WAIT_PACK);
            if (sub == 0u) {
                d.o_ready = 1u;
                FENCE();
                // Restore BF16 out_df in shared CFG_REG[1] BEFORE releasing TRISC0 (zero CFG_REG[1] race!).
                pack_set_fmt(true, true);
                TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
            }
        }
        return;
    }

    if (pre_qknorm) {
        // Single-window fused PRE_QKNORM: pack o BF16, release BRISC immediately (o_ready = 1), then pack S FP32!
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        pack_blocks(448u, last_toks * o_blks_per_tok, out_ring, true);
        wait_tensix(WAIT_PACK);
        d.o_ready = 1u;
        FENCE();
        pack_set_fmt(false, true);
        pack_blocks(0u, nv * 2u, state_l1, false);
        wait_tensix(WAIT_PACK);
        return;
    }

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        while (wi >= 2u && d.o_free <= (wi - 2u)) {
            FENCE();
        }
        const uint32_t wt = (wi + 1u < n_win) ? win_toks : last_toks;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        pack_blocks(448u, wt * o_blks_per_tok, out_ring + (wi & 1u) * out_stride, true);
        wait_tensix(WAIT_PACK);
        if (chk_base != 0u) {
            pack_set_fmt(false, true);
            pack_blocks(0u, nv * 2u, chk_base + wi * nv * 512u, false);
            wait_tensix(WAIT_PACK);
            pack_set_fmt(true);
        }
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        d.o_ready = wi + 1u;
        FENCE();
    }

    // Pack final resident state S[nv, 128] FP32 from Dst[0 .. 8*nv - 1]
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
    pack_set_fmt(false, true);
    pack_blocks(0u, nv * 2u, state_l1, false);
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// 24. Batched SFPU RMSNormGated(group_size=64, silu, eps=1e-5) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_onorm_trisc2() {
    volatile NcGdpOpDesc &d = gdp_desc();
    const uint32_t seq = d.op;
    const uint32_t n_tok = d.p0 & 0xFFFFu;
    const uint32_t y_out_l1 = d.addr3;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_fmt(true);

    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    pack_blocks(16u, n_tok, y_out_l1, true);
    wait_tensix(WAIT_PACK);
    pack_set_fmt(false, true);
}

#endif

} // namespace nc_gdp_trisc
