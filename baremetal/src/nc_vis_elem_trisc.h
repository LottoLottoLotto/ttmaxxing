// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Self-contained 3-TRISC SFPU elementwise & hardware RNE BFP8 packing kernels for overlay_vision:
//   92. run_vis_rope_bfp8_trisc{0,1,2} : 32-lane SFPU interleaved 2D RoPE + FlashAttn Q layout + HW RNE PACR BFP8 K/V
//   93. run_vis_rmsnorm_trisc{0,1,2}   : Fused FP32 residual add (BF16 or FP32 dX) + exact FP32 RMSNorm -> RNE BF16
//   94. run_vis_swiglu_trisc{0,1,2}    : 64x64 A_blk native SFPU RNE_BF16(silu(w1) * w3) (zero unblock/reblock!)
//   95. run_vis_ar_sum_trisc{0,1,2}    : 4-way TP=4 AllReduce sum (BF16->BF16 and FP32->FP32)
//   +   sfpu_gelu_tanh_l0()            : Exact SFPU GELU(approximate="tanh") fused into adapter.w_in GEMM Dst!
//
// Zero .bss globals (trisc.ld enforces SIZEOF(.bss) == 0). Caller must define NC_TRISC_IDX (0, 1, or 2).
#pragma once

#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "nc_vis_ops.h"

namespace nc_vis_elem {

static inline void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}

static inline void wrcfg_reg(uint32_t reg, uint32_t val) {
    set_dma_reg(val);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, reg));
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

static inline volatile NcVisTriscDesc &vis_desc() {
    return *(volatile NcVisTriscDesc *)NC_VIS_OP_ADDR;
}

#if NC_TRISC_IDX == 0

static inline void sem_take_unp(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

[[gnu::noinline, gnu::optimize("Os")]] static void unpack0_cfg_f32_direct() {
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

[[gnu::noinline, gnu::optimize("Os")]] static void unpack0_f32_to_dst(uint32_t l1_addr, uint32_t blocks,
                                                                      uint32_t dst_row) {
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

[[gnu::noinline, gnu::optimize("Os")]] static void unpack0_cfg_bf16_srca() {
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
}

[[gnu::noinline, gnu::optimize("Os")]] static void unpack0_bf16_chunks(uint32_t l1_addr, uint32_t total_rows) {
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
}

// 92. Interleaved 2D RoPE + FlashAttn Q layout + HW RNE PACR BFP8 K/V (TRISC0)
// Zero-copy direct unpack of Q, K, V faces from kRaw (6x 8 KiB A_blk blocks; 24 faces spaced by 2,048 B = Z stride 4!).
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rope_bfp8_trisc0() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t n_sub = d.p0;
    const uint32_t s_off = d.p1;
    const uint32_t raw_base = d.addr0;
    const uint32_t cs_in_base = d.addr3;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    for (uint32_t s = 0u; s < n_sub; ++s) {
        // 1. Unpack CS[16, 128] FP32 (32 blocks = 128 Dst rows) directly into Dst[128..255]
        unpack0_cfg_f32_direct();
        unpack0_f32_to_dst(cs_in_base + s * 8192u, 32u, 128u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

        // 2. Zero-copy direct unpack of Q (z=0..28), K (z=32..60), V (z=64..92) 512 B faces -> SrcA!
        unpack0_cfg_bf16_srca();
        wrcfg_reg(65u, 16u);
        set_base_pipelined(L1Base::Unpack0, raw_base + (s_off + s) * 512u);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADC(1u, 1u, 0u, 255u);
        TTI_SETADC(1u, 0u, 2u, 0u);
        TTI_SETADC(1u, 1u, 1u, 0u);
        for (uint32_t f = 0u; f < 24u; ++f) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
        }
        wait_tensix(WAIT_UNPACK0);

        // Wait for TRISC1/2 to finish this sub-block before overwriting Dst[128..255] on s+1
        if (s + 1u < n_sub) {
            sem_take_unp(NC_SEM_BLK_FREE);
        }
    }
    unpack_cleanup();
}

// 93. Fused FP32 Residual Add + Exact FP32 RMSNorm -> RNE BF16 (TRISC0)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rmsnorm_trisc0() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode; // 0=norm only, 1=X_f32+=dX_bf16+norm, 2=X_f32+=dX_f32+norm
    const uint32_t n_tok = d.p0;
    const uint32_t xres_in = d.addr0;
    const uint32_t dx_in = d.addr1;
    const uint32_t norm_w = d.addr2;
    const bool do_norm = (d.addr3 != 0u);
    const uint32_t dx_stride = d.p3;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    // Preload norm_w[2048] FP32 into Dst[256..383] ONCE for the entire token batch!
    if (do_norm) {
        unpack0_cfg_f32_direct();
        unpack0_f32_to_dst(norm_w, 32u, 256u);
        wait_tensix(WAIT_UNPACK0);
    }

    for (uint32_t t = 0u; t < n_tok; ++t) {
        if (t > 0u) {
            sem_take_unp(NC_SEM_BLK_FREE);
        }
        // Unpack X_res[t] FP32 (32 blocks = 128 Dst rows) -> Dst[0..127]
        unpack0_cfg_f32_direct();
        unpack0_f32_to_dst(xres_in + t * 8192u, 32u, 0u);
        if (mode == 2u) {
            // Unpack dX[t] FP32 -> Dst[128..255]
            unpack0_f32_to_dst(dx_in + t * dx_stride, 32u, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        } else if (mode == 1u) {
            // Signal X_res ready, then stream dX[t] BF16 (128 rows) through SrcA -> TRISC1 MOVA2D into Dst[128..255]
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            unpack0_cfg_bf16_srca();
            unpack0_bf16_chunks(dx_in + t * dx_stride, 128u);
            wait_tensix(WAIT_UNPACK0);
        } else {
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        }
    }
    unpack_cleanup();
}

// 94. Persistent 4-slot ring 64x64 A_blk Native SFPU SwiGLU: RNE_BF16(silu(w1) * w3) (TRISC0)
// Double-buffered Dst (NC_SEM_EMPTY init=2) so TRISC0/1/2 run 100% concurrently across all n_blks!
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_swiglu_trisc0() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t ring_base = d.addr0;
    const uint32_t n_blks = d.p0;
    if (n_blks == 0u) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }

    tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    unpack0_cfg_bf16_srca();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    for (uint32_t bi = 0u; bi < n_blks; ++bi) {
        while (d.w_ready <= bi) {
            FENCE();
        }
        const uint32_t slot = ring_base + (bi & 3u) * 24576u;
        for (uint32_t p = 0u; p < 2u; ++p) {
            unpack0_bf16_chunks(slot + p * 4096u, 128u);
            unpack0_bf16_chunks(slot + 8192u + p * 4096u, 128u);
        }
        wait_tensix(WAIT_UNPACK0);
        d.w_free = bi + 1u;
        FENCE();
    }
    unpack_cleanup();
}

// 95. 4-way TP=4 AllReduce Sum (mode=0: BF16->BF16, mode=1: FP32->FP32) (TRISC0)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_ar_sum_trisc0() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.p0; // dim / 16 (multiple of 4, <= 192!)
    const uint32_t srcs[4] = {d.addr0, d.addr1, d.addr2, d.addr3};

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    if (mode == 1u) {
        unpack0_cfg_f32_direct();
        const uint32_t nb = n_rows >> 2;
        unpack0_f32_to_dst(srcs[0], nb, 0u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        for (uint32_t w = 1u; w < 4u; ++w) {
            sem_take_unp(NC_SEM_BLK_FREE);
            unpack0_f32_to_dst(srcs[w], nb, 192u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        }
    } else {
        unpack0_cfg_bf16_srca();
        for (uint32_t w = 0u; w < 4u; ++w) {
            unpack0_bf16_chunks(srcs[w], n_rows);
        }
        wait_tensix(WAIT_UNPACK0);
    }
    unpack_cleanup();
}

// 96. Block-Native RMSNorm Phase 1: X_res += dX + per-row partial sum_sq across my_gn*4 faces (TRISC0)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rmsnorm_blk_p1_trisc0() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode; // 0=norm only, 1=X_f32+=dX_bf16, 2=X_f32+=dX_f32
    const uint32_t n_faces = d.p0 * 4u;
    const uint32_t n_rows = d.p1; // 32 or 64
    const uint32_t n_blks = n_rows >> 2;
    const uint32_t face_f32_b = n_rows * 64u;
    const uint32_t face_dx_b = n_rows * ((mode == 2u) ? 64u : 32u);
    const uint32_t xres_l1 = d.addr0;
    const uint32_t dx_l1 = d.addr1;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    if (mode != 1u) {
        unpack0_cfg_f32_direct();
    }
    for (uint32_t idx = 0u; idx < n_faces; ++idx) {
        if (idx > 0u) {
            sem_take_unp(NC_SEM_BLK_FREE);
        }
        if (mode == 1u) {
            unpack0_cfg_f32_direct();
        }
        unpack0_f32_to_dst(xres_l1 + idx * face_f32_b, n_blks, 0u);
        if (mode == 2u) {
            unpack0_f32_to_dst(dx_l1 + idx * face_dx_b, n_blks, 64u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        } else if (mode == 1u) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            unpack0_cfg_bf16_srca();
            unpack0_bf16_chunks(dx_l1 + idx * face_dx_b, n_rows);
            wait_tensix(WAIT_UNPACK0);
        } else {
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        }
    }
    unpack_cleanup();
}

// 97. Block-Native RMSNorm Row-Reduce + rsqrt(sum_sq/2048 + 1e-5) on Col 0 (TRISC0)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rmsnorm_blk_inv_trisc0() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t ncols = d.p0; // 10 or 12 (<= 14 < 16 -> single UNPACR!)
    const uint32_t sq_arr_l1 = d.addr0;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    unpack0_cfg_f32_direct();
    unpack0_f32_to_dst(sq_arr_l1, ncols, 0u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    unpack_cleanup();
}

// 98. Block-Native RMSNorm Phase 2: A_blk = RNE_BF16(X_res * inv_rms * gamma) (TRISC0)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rmsnorm_blk_p2_trisc0() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t my_gn = d.p0; // <= 4
    const uint32_t n_faces = my_gn * 4u;
    const uint32_t n_rows = d.p1; // 32 or 64
    const uint32_t n_blks = n_rows >> 2;
    const uint32_t face_f32_b = n_rows * 64u;
    const uint32_t xres_l1 = d.addr0;
    const uint32_t gamma_l1 = d.addr1;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    unpack0_cfg_f32_direct();
    unpack0_f32_to_dst(gamma_l1, my_gn, 128u);
    for (uint32_t idx = 0u; idx < n_faces; ++idx) {
        if (idx > 0u) {
            sem_take_unp(NC_SEM_BLK_FREE);
        }
        unpack0_f32_to_dst(xres_l1 + idx * face_f32_b, n_blks, 0u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    }
    unpack_cleanup();
}

#elif NC_TRISC_IDX == 1

static inline void sfpu_load_imm32(uint32_t reg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
}

static inline void sem_take_mth(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

static inline void sem_post_mth(uint32_t wait_m, uint32_t sem) {
    tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, wait_m));
    tensix_instruction(TT_OP_SEMPOST(sem));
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

// Initialize Blackhole SFPU constant registers L11..L14 for degree-5 Chebyshev exp_neg (< 2.6e-7 rel err!).
static inline void sfpu_init_exp_consts() {
    sfpu_load_imm32(0u, 0x3FB8AA3Bu); // log2(e)
    TTI_SFPCONFIG(0u, 11u, 0u);
    sfpu_load_imm32(0u, 0x4B400000u); // 1.5 * 2^23
    TTI_SFPCONFIG(0u, 12u, 0u);
    sfpu_load_imm32(0u, 0x3E75FD25u); // c2 (Chebyshev deg-5)
    TTI_SFPCONFIG(0u, 13u, 0u);
    sfpu_load_imm32(0u, 0x3F317218u); // c1 = ln(2)
    TTI_SFPCONFIG(0u, 14u, 0u);
}

// Exact 24-cycle FP32 exp(L0) for L0 <= 0 -> L2 (clobbers L0..L4, preserves L5..L7).
static inline void sfpu_exp_neg_body() {
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPADDI(0x42AEu, 1u, 0u);
    TTI_SFPMOV(0u, 9u, 2u, 2u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(4095u, 1u, 1u, 9u);
    TTI_SFPMUL(0u, 11u, 9u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 12u, 1u, 0u);
    TTI_SFPADD(10u, 1u, 12u, 3u, 2u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
    TTI_SFPLOADI(4u, 8u, 0x3AAFu);
    TTI_SFPLOADI(4u, 10u, 0x844Bu);
    TTI_SFPLOADI(3u, 8u, 0x3C1Eu);
    TTI_SFPLOADI(3u, 10u, 0x5FB6u);
    TTI_SFPMAD(4u, 0u, 3u, 4u, 0u);
    TTI_SFPLOADI(3u, 8u, 0x3D63u);
    TTI_SFPLOADI(3u, 10u, 0x57B6u);
    TTI_SFPMAD(4u, 0u, 3u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 13u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 14u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
    TTI_SFPIADD(127u, 1u, 1u, 5u);
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 0u, 9u, 2u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

static inline void sfpu_record_exp_neg_replay0() {
    TTI_REPLAY(0u, 24u, 0u, 1u);
    sfpu_exp_neg_body();
}

// Exact FP32 sigmoid(L0) -> L0 (< 5e-7 error, zero overflow). Clobbers L0..L4 & L7. Preserves L5..L6.
static inline void sfpu_sigmoid_l0_to_l0(bool use_replay) {
    TTI_SFPMOV(0u, 0u, 7u, 2u);    // L7 = x
    TTI_SFPSETSGN(1u, 0u, 0u, 1u); // L0 = -|x| <= 0.0f
    if (use_replay) {
        TTI_REPLAY(0u, 24u, 0u, 0u);
    } else {
        sfpu_exp_neg_body();
    }
    TTI_SFPADD(10u, 10u, 2u, 0u, 0u); // L0 = 1 + e
    TTI_SFPARECIP(0u, 0u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 0x4000u); // 2.0f
    TTI_SFPMAD(0u, 1u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    TTI_SFPMAD(0u, 1u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 7u, 0u, 0u);
    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

// Exact FP32 GELU(L0, approximate="tanh") -> L0 (RNE BF16 in FP32 representation)!
// Uses identity: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))) == x * sigmoid(2*sqrt(2/pi)*(x + 0.044715*x^3))!
// Clobbers L0..L7; assumes L11..L14 initialized via sfpu_init_exp_consts().
static inline void sfpu_gelu_tanh_l0(bool use_replay) {
    TTI_SFPMOV(0u, 0u, 5u, 2u);    // L5 = x
    TTI_SFPMUL(0u, 0u, 9u, 6u, 0u); // L6 = x^2
    sfpu_load_imm32(1u, 0x3D922279u); // 2*sqrt(2/pi)*0.044715 = 0.0713548163f
    sfpu_load_imm32(2u, 0x3FCC422Au); // 2*sqrt(2/pi)          = 1.5957691216f
    TTI_SFPMAD(6u, 1u, 2u, 0u, 0u);   // L0 = 0.0713548163*x^2 + 1.5957691216
    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);   // L0 = u = 2*z
    sfpu_sigmoid_l0_to_l0(use_replay); // L0 = sigmoid(2*z) (preserves L5!)
    TTI_SFPMUL(5u, 0u, 9u, 0u, 0u);   // L0 = x * sigmoid(2*z)
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
}

static inline void sfpu_hsum8_l0() {
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
}

static inline void sfpu_reduce_l67_to_l0() {
    TTI_SFPADD(10u, 6u, 7u, 0u, 0u);
    TTI_SFPMOV(0u, 0u, 1u, 2u);
    TTI_SFPMOV(0u, 0u, 2u, 2u);
    TTI_SFPMOV(0u, 0u, 3u, 2u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
    sfpu_hsum8_l0();
}

// Exact 32-lane vectorized FP32 rsqrt(L0) -> L0 (< 1e-6 error, 2 NR steps). Clobbers L1..L4.
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_rsqrt_l0() {
    TTI_SFPNOP;
    TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u); // L1 = uint32(L0) >> 1
    sfpu_load_imm32(2u, 0x5F375A86u);
    TTI_SFPIADD(0u, 2u, 1u, 6u); // L1 = 0x5F375A86 - L1
    TTI_SFPLOADI(2u, 0u, 0x3F00u);
    TTI_SFPMUL(0u, 2u, 9u, 2u, 0u); // L2 = 0.5 * x
    TTI_SFPLOADI(3u, 0u, 0x3FC0u);  // L3 = 1.5f
    // NR 1
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    // NR 2
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
}

// 92. Interleaved 2D RoPE + FlashAttn Q layout (with 1/sqrt(128) pre-scale) + HW RNE PACR BFP8 K/V (TRISC1)
[[gnu::noinline]] static void sfpu_apply_rope_128rows(bool is_q) {
    if (is_q) {
        TTI_SFPLOADI(6u, 8u, 0x3DB5u);
        TTI_SFPLOADI(6u, 10u, 0x04F3u); // 1/sqrt(128) = 0.0883883476f
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t b = 0u; b < 32u; ++b) {
        TTI_SFPLOAD(0u, 3u, 0u, 0u);    // x_re (even cols 0,2,...,14)
        TTI_SFPLOAD(1u, 3u, 0u, 2u);    // x_im (odd  cols 1,3,...,15)
        TTI_SFPLOAD(2u, 3u, 0u, 128u);  // cos  (even cols)
        TTI_SFPLOAD(3u, 3u, 0u, 130u);  // sin  (odd  cols)
        TTI_SFPMUL(0u, 2u, 9u, 4u, 0u); // x_re * cos
        TTI_SFPMAD(1u, 3u, 4u, 4u, 1u); // x_re * cos - x_im * sin
        TTI_SFPMUL(0u, 3u, 9u, 5u, 0u); // x_re * sin
        TTI_SFPMAD(1u, 2u, 5u, 5u, 0u); // x_re * sin + x_im * cos
        if (is_q) {
            TTI_SFPMUL(4u, 6u, 9u, 4u, 0u);
            TTI_SFPMUL(5u, 6u, 9u, 5u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 4u, 4u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 5u, 5u, 1u);
        }
        TTI_SFPSTORE(4u, 3u, 0u, 0u);
        TTI_SFPSTORE(5u, 3u, 0u, 2u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

// 1-cycle TTI MOVA2D for 8x 16-row BF16 faces (128 Dst rows -> Dst[0..127]), matching 8x UNPACR(16 rows)!
[[gnu::noinline]] static void mova2d_8faces_16() {
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 8u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 16u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 24u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 32u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 40u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 48u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 56u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 64u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 72u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 80u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 88u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 96u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 104u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 112u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 120u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

[[gnu::noinline]] static void run_vis_rope_bfp8_trisc1() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t n_sub = d.p0;
    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SETC16(30u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    for (uint32_t s = 0u; s < n_sub; ++s) {
        // Wait for CS[16,128] FP32 in Dst[128..255]
        sem_take_mth(NC_SEM_EMPTY);

        // Step 1: Q -> Dst[0..127], apply 2D RoPE + RNE BF16, signal TRISC2 to pack FlashAttn Q
        mova2d_8faces_16();
        sfpu_apply_rope_128rows(true);
        sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);

        // Step 2: Wait for TRISC2 to finish packing Q, move K -> Dst[0..127], apply RoPE
        sem_take_mth(NC_SEM_EMPTY);
        mova2d_8faces_16();
        sfpu_apply_rope_128rows(false); // keep full FP32 for HW RNE PACR BFP8!
        sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);

        // Step 3: Wait for TRISC2 to finish packing K, move V -> Dst[0..127], signal TRISC2 to pack BFP8 V
        sem_take_mth(NC_SEM_EMPTY);
        mova2d_8faces_16();
        sem_post_mth(WAIT_FPU | WAIT_SFPU, NC_SEM_FILLED);
    }

    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 93. Fused FP32 Residual Add + Exact FP32 RMSNorm -> RNE BF16 (TRISC1)
[[gnu::noinline]] static void run_vis_rmsnorm_trisc1() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_tok = d.p0;
    const bool do_norm = (d.addr3 != 0u);
    const bool bf16_res = (d.p2 & 1u) != 0u;
    const bool fp32_norm_out = (d.p2 & 2u) != 0u;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SETC16(30u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    for (uint32_t t = 0u; t < n_tok; ++t) {
        sem_take_mth(NC_SEM_EMPTY);
        if (mode == 1u) {
            mova2d_chunks(128u, 128u); // dX BF16 -> Dst[128..255]
        }

        TTI_SFPMOV(0u, 9u, 6u, 2u); // L6 = 0
        TTI_SFPMOV(0u, 9u, 7u, 2u); // L7 = 0
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t b = 0u; b < 32u; ++b) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 2u);
            if (mode != 0u) {
                TTI_SFPLOAD(1u, 3u, 0u, 128u);
                TTI_SFPLOAD(3u, 3u, 0u, 130u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                if (bf16_res) {
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 2u, 2u, 1u);
                }
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(2u, 3u, 0u, 2u);
            }
            if (do_norm) {
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                TTI_SFPMAD(2u, 2u, 7u, 7u, 0u);
            }
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        if (mode != 0u) {
            // Signal TRISC2 to pack updated X_res FP32 from Dst[0..127] BEFORE we overwrite Dst[0..127] with norm!
            sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);
            if (do_norm) {
                // Hide sum_sq reduction + rsqrt behind TRISC2's X_res pack!
                sfpu_reduce_l67_to_l0();
                TTI_SFPLOADI(4u, 0u, 0x3A00u); // 1.0f / 2048.0f (exact BF16!)
                TTI_SFPLOADI(3u, 8u, 0x3727u);
                TTI_SFPLOADI(3u, 10u, 0xC5ACu); // eps = 1e-5f
                TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
                sfpu_rsqrt_l0();
                TTI_SFPMOV(0u, 0u, 5u, 2u); // L5 = inv_rms (all 32 lanes!)
            }
            sem_take_mth(NC_SEM_P_PACKED); // Wait for TRISC2 X_res pack done!
        } else if (do_norm) {
            sfpu_reduce_l67_to_l0();
            TTI_SFPLOADI(4u, 0u, 0x3A00u); // 1.0f / 2048.0f
            TTI_SFPLOADI(3u, 8u, 0x3727u);
            TTI_SFPLOADI(3u, 10u, 0xC5ACu); // eps = 1e-5f
            TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
            sfpu_rsqrt_l0();
            TTI_SFPMOV(0u, 0u, 5u, 2u);
        }

        if (do_norm) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t b = 0u; b < 32u; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 256u); // norm_w even
                TTI_SFPLOAD(2u, 3u, 0u, 2u);
                TTI_SFPLOAD(3u, 3u, 0u, 258u); // norm_w odd
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
                if (!fp32_norm_out) {
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 2u, 2u, 1u);
                }
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(2u, 3u, 0u, 2u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);
            sem_take_mth(NC_SEM_P_PACKED);
        }
        if (t + 1u < n_tok) {
            TTI_SEMPOST(NC_SEM_BLK_FREE);
        }
    }

    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

template <uint32_t DstBase> static inline void mova2d_128_tti() {
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, DstBase + 0u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, DstBase + 8u);
    TTI_MOVA2D(0u, 16u, 0u, 2u, DstBase + 16u);
    TTI_MOVA2D(0u, 24u, 0u, 2u, DstBase + 24u);
    TTI_MOVA2D(0u, 32u, 0u, 2u, DstBase + 32u);
    TTI_MOVA2D(0u, 40u, 0u, 2u, DstBase + 40u);
    TTI_MOVA2D(0u, 48u, 0u, 2u, DstBase + 48u);
    TTI_MOVA2D(0u, 56u, 0u, 2u, DstBase + 56u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, DstBase + 64u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, DstBase + 72u);
    TTI_MOVA2D(0u, 16u, 0u, 2u, DstBase + 80u);
    TTI_MOVA2D(0u, 24u, 0u, 2u, DstBase + 88u);
    TTI_MOVA2D(0u, 32u, 0u, 2u, DstBase + 96u);
    TTI_MOVA2D(0u, 40u, 0u, 2u, DstBase + 104u);
    TTI_MOVA2D(0u, 48u, 0u, 2u, DstBase + 112u);
    TTI_MOVA2D(0u, 56u, 0u, 2u, DstBase + 120u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

// 66-op dual-column interleaved FP32 SwiGLU -> RNE BF16 (ZERO jal, ZERO RAW stalls!).
template <uint32_t Base> static inline void swiglu_dual_pass_tti() {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t b = 0u; b < 32u; ++b) {
        TTI_SFPLOAD(0u, 3u, 0u, Base + 0u);
        TTI_SFPLOAD(1u, 3u, 0u, Base + 2u);
        TTI_SFPSETSGN(1u, 0u, 0u, 1u);
        TTI_SFPSETSGN(1u, 1u, 1u, 1u);
        TTI_SFPLOADI(2u, 0u, 0xC2AEu);
        TTI_SFPLOADI(3u, 0u, 0xC2AEu);
        TTI_SFPSWAP(0u, 2u, 0u, 9u);
        TTI_SFPSWAP(0u, 3u, 1u, 9u);
        TTI_SFPMUL(0u, 11u, 9u, 0u, 0u);
        TTI_SFPMUL(1u, 11u, 9u, 1u, 0u);
        TTI_SFPADD(10u, 0u, 12u, 2u, 0u);
        TTI_SFPADD(10u, 1u, 12u, 3u, 0u);
        TTI_SFPADD(10u, 2u, 12u, 4u, 2u);
        TTI_SFPADD(10u, 3u, 12u, 5u, 2u);
        TTI_SFPADD(10u, 0u, 4u, 0u, 2u);
        TTI_SFPADD(10u, 1u, 5u, 1u, 2u);
        TTI_SFPLOADI(4u, 0u, 0x3C1Eu);
        TTI_SFPLOADI(5u, 0u, 0x3D63u);
        TTI_SFPMAD(4u, 0u, 5u, 6u, 0u);
        TTI_SFPMAD(4u, 1u, 5u, 7u, 0u);
        TTI_SFPMAD(6u, 0u, 13u, 6u, 0u);
        TTI_SFPMAD(7u, 1u, 13u, 7u, 0u);
        TTI_SFPMAD(6u, 0u, 14u, 6u, 0u);
        TTI_SFPMAD(7u, 1u, 14u, 7u, 0u);
        TTI_SFPMAD(6u, 0u, 10u, 0u, 0u);
        TTI_SFPMAD(7u, 1u, 10u, 1u, 0u);
        TTI_SFPIADD(127u, 2u, 2u, 5u);
        TTI_SFPIADD(127u, 3u, 3u, 5u);
        TTI_SFPSETEXP(0u, 9u, 2u, 0u);
        TTI_SFPSETEXP(0u, 9u, 3u, 0u);
        TTI_SFPMUL(2u, 0u, 9u, 2u, 0u);
        TTI_SFPMUL(3u, 1u, 9u, 3u, 0u);
        TTI_SFPADD(10u, 10u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 10u, 3u, 1u, 0u);
        TTI_SFPARECIP(0u, 0u, 4u, 0u);
        TTI_SFPARECIP(0u, 1u, 7u, 0u);
        TTI_SFPMAD(0u, 4u, 10u, 5u, 1u);
        TTI_SFPMAD(1u, 7u, 10u, 6u, 1u);
        TTI_SFPMAD(4u, 5u, 4u, 4u, 0u);
        TTI_SFPMAD(7u, 6u, 7u, 7u, 0u);
        TTI_SFPMAD(0u, 4u, 10u, 5u, 1u);
        TTI_SFPMAD(1u, 7u, 10u, 6u, 1u);
        TTI_SFPMAD(4u, 5u, 4u, 4u, 0u);
        TTI_SFPMAD(7u, 6u, 7u, 7u, 0u);
        TTI_SFPLOAD(5u, 3u, 0u, Base + 0u);
        TTI_SFPLOAD(6u, 3u, 0u, Base + 2u);
        TTI_SFPLOAD(0u, 3u, 0u, Base + 128u);
        TTI_SFPLOAD(1u, 3u, 0u, Base + 130u);
        TTI_SFPMUL(5u, 0u, 9u, 0u, 0u);
        TTI_SFPMUL(6u, 1u, 9u, 1u, 0u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 5u, 0u, 0u);
        TTI_SFPMUL(4u, 2u, 9u, 4u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 6u, 0u, 0u);
        TTI_SFPMUL(7u, 3u, 9u, 7u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPMUL(4u, 0u, 9u, 0u, 0u);
        TTI_SFPMUL(7u, 1u, 9u, 1u, 0u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 1u, 1u, 1u);
        TTI_SFPSTORE(0u, 3u, 0u, Base + 0u);
        TTI_SFPSTORE(1u, 3u, 0u, Base + 2u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

// 94. Persistent double-buffered Dst 64x64 A_blk Native SFPU SwiGLU: RNE_BF16(silu(w1) * w3) (TRISC1)
[[gnu::noinline]] static void run_vis_swiglu_trisc1() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t n_blks = d.p0;
    if (n_blks == 0u) {
        return;
    }
    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SETC16(30u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    sfpu_init_exp_consts();

    uint32_t half = 0u;
    const uint32_t n_passes = n_blks * 2u;
    for (uint32_t p = 0u; p < n_passes; ++p) {
        TTI_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u);
        TTI_SEMGET(NC_SEM_EMPTY);
        if (half == 0u) {
            mova2d_128_tti<0u>();
            mova2d_128_tti<128u>();
            swiglu_dual_pass_tti<0u>();
        } else {
            mova2d_128_tti<256u>();
            mova2d_128_tti<384u>();
            swiglu_dual_pass_tti<256u>();
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        TTI_SEMPOST(NC_SEM_FILLED);
        half ^= 1u;
    }

    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 95. 4-way TP=4 AllReduce Sum (TRISC1)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_ar_sum_trisc1() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.p0;
    const uint32_t n_it = n_rows >> 2;
    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SETC16(30u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 1u) {
        sem_take_mth(NC_SEM_EMPTY); // Dst[0..n_rows-1] ready
        for (uint32_t w = 1u; w < 4u; ++w) {
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            sem_take_mth(NC_SEM_EMPTY); // Dst[192..192+n_rows-1] ready
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t b = 0u; b < n_it; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 192u);
                TTI_SFPLOAD(2u, 3u, 0u, 2u);
                TTI_SFPLOAD(3u, 3u, 0u, 194u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(2u, 3u, 0u, 2u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        }
    } else {
        mova2d_chunks(n_rows, 0u);
        for (uint32_t w = 1u; w < 4u; ++w) {
            mova2d_chunks(n_rows, 192u);
            const bool last = (w == 3u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t b = 0u; b < n_it; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 192u);
                TTI_SFPLOAD(2u, 3u, 0u, 2u);
                TTI_SFPLOAD(3u, 3u, 0u, 194u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                if (last) {
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 2u, 2u, 1u);
                }
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(2u, 3u, 0u, 2u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        }
    }
    sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 96. Block-Native RMSNorm Phase 1: X_res += dX + per-row partial sum_sq across my_gn*4 faces (TRISC1)
[[gnu::noinline]] static void run_vis_rmsnorm_blk_p1_trisc1() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_faces = d.p0 * 4u;
    const uint32_t n_rows = d.p1; // 32 or 64
    const uint32_t n_blks = n_rows >> 2;
    const bool bf16_res = (d.p2 & 1u) != 0u;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SETC16(30u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    for (uint32_t idx = 0u; idx < n_faces; ++idx) {
        sem_take_mth(NC_SEM_EMPTY);
        if (mode == 1u) {
            mova2d_chunks(n_rows, 64u);
        }
        const bool last_face = (idx + 1u == n_faces);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t b = 0u; b < n_blks; ++b) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 2u);
            if (mode != 0u) {
                TTI_SFPLOAD(1u, 3u, 0u, 64u);
                TTI_SFPLOAD(3u, 3u, 0u, 66u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                if (bf16_res) {
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 2u, 2u, 1u);
                }
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(2u, 3u, 0u, 2u);
            }
            if (idx == 0u) {
                TTI_SFPMUL(0u, 0u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 2u, 4u, 0u, 0u);
            } else {
                TTI_SFPLOAD(4u, 3u, 0u, 128u);
                TTI_SFPMAD(0u, 0u, 4u, 4u, 0u);
                TTI_SFPMAD(2u, 2u, 4u, 0u, 0u);
            }
            if (last_face) {
                sfpu_hsum8_l0();
            }
            TTI_SFPSTORE(0u, 3u, 0u, 128u);
            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        if (mode != 0u) {
            sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);
            sem_take_mth(NC_SEM_P_PACKED);
            if (!last_face) {
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            }
        } else if (!last_face) {
            sem_post_mth(WAIT_SFPU, NC_SEM_BLK_FREE);
        }
    }

    sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 97. Block-Native RMSNorm Row-Reduce + rsqrt(sum_sq/2048 + 1e-5) on Col 0 (TRISC1)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rmsnorm_blk_inv_trisc1() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t ncols = d.p0;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SETC16(30u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    sem_take_mth(NC_SEM_EMPTY);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u); // col 0 even tokens {0,2,...,62}
    TTI_SFPLOAD(5u, 3u, 0u, 2u); // col 0 odd tokens {1,3,...,63}
    for (uint32_t col = 1u; col < ncols; ++col) {
        TTI_INCRWC(0u, 4u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 0u);
        TTI_SFPLOAD(2u, 3u, 0u, 2u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        TTI_SFPADD(10u, 5u, 2u, 5u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPLOADI(6u, 0u, 0x3A00u);    // 1.0f / 2048.0f (preserved by sfpu_rsqrt_l0)
    sfpu_load_imm32(7u, 0x3727C5ACu); // eps = 1e-5f (preserved by sfpu_rsqrt_l0)
    TTI_SFPMAD(0u, 6u, 7u, 0u, 0u);
    sfpu_rsqrt_l0();
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPMAD(5u, 6u, 7u, 0u, 0u);
    sfpu_rsqrt_l0();
    TTI_SFPSTORE(0u, 3u, 0u, 2u);

    sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 98. Block-Native RMSNorm Phase 2: A_blk = RNE_BF16(X_res * inv_rms * gamma) (TRISC1)
[[gnu::noinline]] static void run_vis_rmsnorm_blk_p2_trisc1() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t my_gn = d.p0;
    const uint32_t n_faces = my_gn * 4u;
    const uint32_t n_rows = d.p1; // 32 or 64
    const uint32_t n_blks = n_rows >> 2;
    const bool fp32_out = (d.p2 & 1u) != 0u;
    const auto *inv_p = (const uint32_t *)d.addr2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SETC16(30u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    // Wait for TRISC0 to finish unpacking gamma + face 0 so Unpack0 is idle while we write Dst[192..255]
    sem_take_mth(NC_SEM_EMPTY);

    // Replicate inv_rms[0..n_rows-1] across all 8 even lanes of each Dst row in Dst[192..192+n_rows-1]
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t b = 0u; b < n_blks; ++b) {
        sfpu_load_imm32(0u, inv_p[b * 4u + 0u]);
        sfpu_load_imm32(1u, inv_p[b * 4u + 1u]);
        sfpu_load_imm32(2u, inv_p[b * 4u + 2u]);
        sfpu_load_imm32(3u, inv_p[b * 4u + 3u]);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPSTORE(0u, 3u, 0u, 192u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    for (uint32_t k = 0u; k < my_gn; ++k) {
        for (uint32_t f = 0u; f < 4u; ++f) {
            const uint32_t idx = k * 4u + f;
            if (idx > 0u) {
                sem_take_mth(NC_SEM_EMPTY);
            }
            if (f == 0u) {
                // Replicate gamma[k*64 + f*16 .. +15] across all 4 row-subvectors -> Dst[160 + f*4 + 0/2]
                const uint32_t g_row = 128u + k * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, g_row));
                TTI_SFPMOV(0u, 0u, 1u, 2u);
                TTI_SFPMOV(0u, 0u, 2u, 2u);
                TTI_SFPMOV(0u, 0u, 3u, 2u);
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, g_row + 2u));
                TTI_SFPMOV(0u, 4u, 5u, 2u);
                TTI_SFPMOV(0u, 4u, 6u, 2u);
                TTI_SFPMOV(0u, 4u, 7u, 2u);
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 160u);
                TTI_SFPSTORE(4u, 3u, 0u, 162u);
                TTI_SFPSTORE(1u, 3u, 0u, 164u);
                TTI_SFPSTORE(5u, 3u, 0u, 166u);
                TTI_SFPSTORE(2u, 3u, 0u, 168u);
                TTI_SFPSTORE(6u, 3u, 0u, 170u);
                TTI_SFPSTORE(3u, 3u, 0u, 172u);
                TTI_SFPSTORE(7u, 3u, 0u, 174u);
            }
            const uint32_t gf_row = 160u + f * 4u;
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, gf_row));
            tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, gf_row + 2u));

            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t b = 0u; b < n_blks; ++b) {
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(2u, 3u, 0u, 2u);
                TTI_SFPLOAD(4u, 3u, 0u, 192u);
                TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
                TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                TTI_SFPMUL(2u, 7u, 9u, 2u, 0u);
                if (!fp32_out) {
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 2u, 2u, 1u);
                }
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(2u, 3u, 0u, 2u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

            sem_post_mth(WAIT_SFPU, NC_SEM_FILLED);
            sem_take_mth(NC_SEM_P_PACKED);
            if (idx + 1u < n_faces) {
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            }
        }
    }

    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif NC_TRISC_IDX == 2

static inline void sem_take_pck(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

// Unified PACR mode switcher: ALWAYS keeps CFG_REG[1] out_df = FP32 and CFG_REG[12] = 64u << 16!
// fmt: 0 = FP32 (0x001u, 256 B/blk), 1 = BF16 (0x051u, 128 B/blk), 2 = BFP8 (0x061u, exp_faces<<16)
[[gnu::noinline, gnu::optimize("Os")]] static void pack_set_mode(uint32_t fmt, uint32_t bfp8_faces = 0u) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    wrcfg_reg(18u, 1u);
    wrcfg_reg(12u, 64u << 16);
    wrcfg_reg(71u, 0u);
    wrcfg_reg(68u, (fmt == 2u) ? (bfp8_faces << 16) : 0u);
    wrcfg_reg(70u, (fmt == 2u) ? 0x061u : ((fmt == 1u) ? 0x051u : 0x001u));
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

[[gnu::noinline, gnu::optimize("Os")]] static void pack_blocks(uint32_t dst_row, uint32_t n_blocks, uint32_t out_l1,
                                                               bool bf16_out) {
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

[[gnu::noinline, gnu::optimize("Os")]] static void pack_bfp8_faces(uint32_t dst_row, uint32_t n_faces,
                                                                   uint32_t out_l1) {
    const uint32_t nblk = n_faces * 4u;
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    wrcfg_reg(68u, n_faces << 16);
    set_base_pipelined(L1Base::Pack, out_l1);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    for (uint32_t b = 1u; b < nblk; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

// 92. Interleaved 2D RoPE + FlashAttn Q layout + HW RNE PACR BFP8 K/V (TRISC2)
[[gnu::noinline]] static void run_vis_rope_bfp8_trisc2() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t n_sub = d.p0;
    const uint32_t q_out_base = d.addr4;
    const uint32_t kv_out_base = d.addr5;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    pack_set_mode(2u, 8u);
    for (uint32_t s = 0u; s < n_sub; ++s) {
        // Step 1: Pack Q -> 8 faces HW RNE BFP8 (2,176 B, 2x faster FlashAttn Unpack1 + 47% less Q DRAM!)
        TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u);
        TTI_SEMGET(NC_SEM_FILLED);
        pack_bfp8_faces(0u, 8u, q_out_base + s * NC_VIS_KV_FACE8_BYTES);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        TTI_SEMPOST(NC_SEM_EMPTY);

        // Step 2: Pack K -> 8 faces HW RNE BFP8 (2,176 B)
        TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u);
        TTI_SEMGET(NC_SEM_FILLED);
        pack_bfp8_faces(0u, 8u, kv_out_base + s * 4352u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        TTI_SEMPOST(NC_SEM_EMPTY);

        // Step 3: Pack V -> 8 faces HW RNE BFP8 (2,176 B)
        TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u);
        TTI_SEMGET(NC_SEM_FILLED);
        pack_bfp8_faces(0u, 8u, kv_out_base + s * 4352u + 2176u);
        if (s + 1u < n_sub) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_BLK_FREE);
        }
    }
    wait_tensix(WAIT_PACK);
    pack_set_mode(0u);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// 93. Fused FP32 Residual Add + Exact FP32 RMSNorm -> RNE BF16 (TRISC2)
[[gnu::noinline]] static void run_vis_rmsnorm_trisc2() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_tok = d.p0;
    const uint32_t norm_out = d.addr3;
    const uint32_t xres_out = d.addr4;
    const bool do_norm = (norm_out != 0u);
    const bool fp32_norm_out = (d.p2 & 2u) != 0u;
    const uint32_t norm_stride = fp32_norm_out ? 8192u : 4096u;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_mode(0u); // init reg 18, 12, 71, 68 ONCE!

    for (uint32_t t = 0u; t < n_tok; ++t) {
        if (mode != 0u) {
            TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u);
            TTI_SEMGET(NC_SEM_FILLED);
            TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
            wrcfg_reg(70u, 0x001u); // FP32 X_res (32 blocks = 8,192 B)
            pack_blocks(0u, 32u, xres_out + t * 8192u, false);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_P_PACKED);
        }
        if (do_norm) {
            TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u);
            TTI_SEMGET(NC_SEM_FILLED);
            if (!fp32_norm_out) {
                TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
                wrcfg_reg(70u, 0x051u); // BF16 norm
            }
            pack_blocks(0u, 32u, norm_out + t * norm_stride, !fp32_norm_out);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_P_PACKED);
        }
    }
    wait_tensix(WAIT_PACK);
    pack_set_mode(0u);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// 94. Persistent 4-slot ring double-buffered Dst 64x64 A_blk Native SFPU SwiGLU (TRISC2)
[[gnu::noinline]] static void run_vis_swiglu_trisc2() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t ring_base = d.addr0;
    const uint32_t n_blks = d.p0;
    if (n_blks == 0u) {
        return;
    }

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_mode(1u);
    uint32_t half = 0u;
    for (uint32_t bi = 0u; bi < n_blks; ++bi) {
        while (bi >= d.slot_flags[0] + 4u) {
            FENCE();
        }
        const uint32_t out_l1 = ring_base + (bi & 3u) * 24576u + 16384u;
        for (uint32_t p = 0u; p < 2u; ++p) {
            TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u);
            TTI_SEMGET(NC_SEM_FILLED);
            pack_blocks(half ? 256u : 0u, 32u, out_l1 + p * 4096u, true);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_EMPTY);
            half ^= 1u;
        }
        d.out_ready = bi + 1u;
        FENCE();
    }
    wait_tensix(WAIT_PACK);
    pack_set_mode(0u);
    wait_tensix(WAIT_PACK);
    FENCE();
}

// 95. 4-way TP=4 AllReduce Sum (TRISC2)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_ar_sum_trisc2() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.p0;
    const uint32_t out_l1 = d.addr4;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    sem_take_pck(NC_SEM_FILLED);
    pack_set_mode(mode == 1u ? 0u : 1u);
    pack_blocks(0u, n_rows >> 2, out_l1, mode != 1u);
    wait_tensix(WAIT_PACK);
    pack_set_mode(0u);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// 96. Block-Native RMSNorm Phase 1 (TRISC2)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rmsnorm_blk_p1_trisc2() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_faces = d.p0 * 4u;
    const uint32_t n_rows = d.p1;
    const uint32_t n_blks = n_rows >> 2;
    const uint32_t face_f32_b = n_rows * 64u;
    const uint32_t xres_l1 = d.addr0;
    const uint32_t sq_raw_l1 = d.addr2;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_mode(0u); // FP32

    if (mode != 0u) {
        for (uint32_t idx = 0u; idx < n_faces; ++idx) {
            sem_take_pck(NC_SEM_FILLED);
            pack_blocks(0u, n_blks, xres_l1 + idx * face_f32_b, false);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_P_PACKED);
        }
    }
    sem_take_pck(NC_SEM_FILLED);
    pack_blocks(128u, n_blks, sq_raw_l1, false);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// 97. Block-Native RMSNorm Row-Reduce + rsqrt on Col 0 (TRISC2)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rmsnorm_blk_inv_trisc2() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t inv_out_l1 = d.addr1;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_mode(0u); // FP32
    sem_take_pck(NC_SEM_FILLED);
    pack_blocks(0u, 1u, inv_out_l1, false);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// 98. Block-Native RMSNorm Phase 2 (TRISC2)
[[gnu::noinline, gnu::optimize("Os")]] static void run_vis_rmsnorm_blk_p2_trisc2() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t n_faces = d.p0 * 4u;
    const uint32_t n_rows = d.p1;
    const uint32_t n_blks = n_rows >> 2;
    const bool fp32_out = (d.p2 & 1u) != 0u;
    const uint32_t face_out_b = n_rows * (fp32_out ? 64u : 32u);
    const uint32_t out_l1 = d.addr3;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    pack_set_mode(fp32_out ? 0u : 1u);

    for (uint32_t idx = 0u; idx < n_faces; ++idx) {
        sem_take_pck(NC_SEM_FILLED);
        pack_blocks(0u, n_blks, out_l1 + idx * face_out_b, !fp32_out);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        TTI_SEMPOST(NC_SEM_P_PACKED);
    }
    wait_tensix(WAIT_PACK);
    pack_set_mode(0u);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

#endif // NC_TRISC_IDX

} // namespace nc_vis_elem
