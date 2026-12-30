// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared 3-TRISC Tensix SFPU vector, RMSNorm, clamped_relu2, MoE router/reduction, and AllReduce-sum
// kernels for NemoChonk-Nano (used identically by worker_nc_dec.cpp [overlay_decode] and
// trisc_nc_pf.cpp [overlay_prefill]):
//   30: SFPU_WIDE_READ   - 3-stream Wide-Residual read + BF16 round-trip + RMSNorm (prefill full & decode 2-pass)
//   31: SFPU_WIDE_WRITE  - 3-stream Wide-Residual in-place update R[s] = RNE_BF16(r_f[s]*R[s] + w_f[s]*u)
//   32: SFPU_RELU2_BLK   - 32-lane SFPU clamped_relu2 -> RNE BF16 (64x64 blocks & flat BF16/FP32 buffers)
//   33: SFPU_MOE_ROUTER  - 32-lane exact FP32 sigmoid(logits) + scores + router_biases
//   34: SFPU_REDUCE_NORM - Deterministic k=0..K-1 FP32 slot sum (mode 0) & BF16 round-trip + RMSNorm slice (mode 1)
//   35: SFPU_AR_SUM      - Chunked 4-way BF16/FP32 AllReduce sum (modes 0/1) & 2-way BF16 add (mode 2)
// Plus shared SFPU helpers (sfpu_init_exp_consts, sfpu_clamped_relu2_l0, sfpu_load_imm32) for fused MVMUL act_mode!
//
// Caller must define NC_TRISC_IDX (0, 1, or 2) before including this header.
// Invariant: ZERO mutable static/global state (.bss == 0 for trisc.ld) and ZERO fdiv/fsqrt/fcvt.w.s-rtz!
#pragma once

#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "nc_fw_common.h"

namespace nc_vec_trisc {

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

static inline volatile NcVecOpDesc &vec_desc() {
    return *(volatile NcVecOpDesc *)NC_VEC_OP_ADDR;
}

static inline void wrcfg_reg(uint32_t reg, uint32_t val) {
    set_dma_reg(val);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, reg));
}

#if NC_TRISC_IDX == 0

static inline void vec_sem_init(volatile NcVecOpDesc &d, uint32_t seq) {
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    d.sem_init_done = seq;
    FENCE();
}

static inline void unpack0_cfg_f32_direct(bool write_math_cfg = true) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    if (write_math_cfg) {
        wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
        wrcfg_reg(18u, 1u);
    }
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
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    set_base_pipelined(L1Base::Unpack0, l1_addr);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    for (uint32_t b0 = 0u; b0 < blocks; b0 += 32u) {
        const uint32_t nb = (blocks - b0 < 32u) ? (blocks - b0) : 32u;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nb * 64u - 1u));
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, b0));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, (dst_row + b0 * 4u) * 4u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

static inline void unpack0_cfg_bf16_srca() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_FPU);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (16u << 16) | 0x10u | bf16);
    wrcfg_reg(65u, 16u);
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

static inline void unpack0_bf16_rows(uint32_t l1_addr, uint32_t total_rows) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
    set_base_pipelined(L1Base::Unpack0, l1_addr);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    uint32_t last_nr = 0u;
    for (uint32_t r0 = 0u; r0 < total_rows; r0 += 64u) {
        const uint32_t nr = (total_rows - r0 < 64u) ? (total_rows - r0) : 64u;
        if (nr != last_nr) {
            tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nr * 16u - 1u));
            last_nr = nr;
        }
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, r0 >> 4));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

// 30: SFPU_WIDE_READ - TRISC0
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_wide_read_trisc0() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t src0 = d.src0_l1;
    const uint32_t src1 = d.src1_l1;
    const uint32_t src2 = d.src2_l1;
    const uint32_t src3 = d.src3_l1;
    const uint32_t stride0 = d.stride0;

    vec_sem_init(d, seq);
    unpack0_cfg_bf16_srca();

    if (mode == 0u) {
        uint32_t last_nr = 0u;
        auto unpack_chunk = [&](uint32_t addr, uint32_t nr) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            set_base_pipelined(L1Base::Unpack0, addr);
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
            }
        }
        unpack0_cfg_f32_direct(false);
        unpack0_f32_to_dst(src3, n_rows >> 2, 192u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
    } else if (mode == 1u || mode == 3u) {
        unpack0_bf16_rows(src0, n_rows);
        unpack0_bf16_rows(src1, n_rows);
        unpack0_bf16_rows(src2, n_rows);
        wait_tensix(WAIT_UNPACK0);
    } else if (mode == 4u) {
        // 96-core sum_sq[96][32] FP32 -> inv_rms[32] FP32 on Core 0
        const uint32_t aux_l1 = d.aux_l1;
        unpack0_cfg_f32_direct();
        unpack0_f32_to_dst(src0, 48u, 0u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        unpack0_f32_to_dst(aux_l1 + 256u, 1u, 196u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
    } else if (mode == 5u) {
        // 96-core dim-sharded RMSNorm: mix -> Dst[0..nr-1], norm_w[s0,s1] (128 B) -> Dst[64..65]
        unpack0_bf16_rows(src0, n_rows);
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        unpack0_cfg_f32_direct(false);
        unpack0_f32_to_dst(src1, 1u, 64u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
    } else {
        // mode == 2u: Decode Pass 2 (mix_bf16 -> Dst[0..], norm_w FP32 -> Dst[192..])
        unpack0_bf16_rows(src0, n_rows);
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        unpack0_cfg_f32_direct(false);
        const uint32_t nw_blks = (stride0 <= 4u) ? 1u : (stride0 >> 2);
        unpack0_f32_to_dst(src3, nw_blks, 192u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
    }
}

// 31: SFPU_WIDE_WRITE - TRISC0
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_wide_write_trisc0() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t src0 = d.src0_l1;
    const uint32_t srcs[3] = {d.src1_l1, d.src2_l1, d.src3_l1};

    vec_sem_init(d, seq);
    unpack0_cfg_bf16_srca();
    if (mode == 0u) {
        unpack0_bf16_rows(src0, n_rows);
        for (uint32_t s = 0u; s < 3u; ++s) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
            unpack0_bf16_rows(srcs[s], n_rows);
        }
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    if (mode == 1u || mode == 2u) {
        // mode == 1u: 96-core dim-sharded fused WW + next WR + per-row sum_sq (n_rows <= 64, upd in src0_l1)
        // mode == 2u: 96-core dim-sharded fused 4-chip BF16 AR Sum (cfg->ar_ptr[0..3]) + WW + next WR + per-row sum_sq
        if (mode == 1u) {
            unpack0_bf16_rows(src0, n_rows);
        } else {
            const auto *cfg = (const volatile NcFusedWwCfg *)(d.aux_l1 + 0x800u);
            for (uint32_t w = 0u; w < 4u; ++w) {
                unpack0_bf16_rows(cfg->ar_ptr[w], n_rows);
            }
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            unpack0_bf16_rows(srcs[s], n_rows);
        }
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    // mode == 3u: 1-core full-row (n_rows == 192) fused WW + next WR + RMSNorm (single upd in src0_l1)
    // mode == 4u: 1-core full-row (n_rows == 192) fused 4-chip BF16 AR (cfg->ar_ptr[0..3]) + WW + next WR + RMSNorm
    const auto *cfg = (const volatile NcFusedWwCfg *)(d.aux_l1 + 64u);
    const uint32_t norm_w_l1 = cfg->norm_w_l1;
    uint32_t ar_p[4] = {0u, 0u, 0u, 0u};
    if (mode == 4u) {
        for (uint32_t w = 0u; w < 4u; ++w) {
            ar_p[w] = cfg->ar_ptr[w];
        }
    }
    auto unpack_64 = [](uint32_t addr) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        set_base_pipelined(L1Base::Unpack0, addr);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADC(1u, 0u, 2u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    };
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 64u * 16u - 1u));
    for (uint32_t c0 = 0u; c0 < 192u; c0 += 64u) {
        const uint32_t off = c0 << 5;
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
        }
    }
    unpack0_cfg_f32_direct(false);
    unpack0_f32_to_dst(norm_w_l1, 192u >> 2, 192u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    wait_tensix(WAIT_UNPACK0);
}

// 32: SFPU_RELU2_BLK - TRISC0
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_relu2_blk_trisc0() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t src0 = d.src0_l1;

    vec_sem_init(d, seq);
    if (mode == 2u) {
        unpack0_cfg_f32_direct();
        unpack0_f32_to_dst(src0, n_rows >> 2, 0u);
        wait_tensix(WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    } else {
        unpack0_cfg_bf16_srca();
        unpack0_bf16_rows(src0, n_rows);
        wait_tensix(WAIT_UNPACK0);
    }
}

// 33: SFPU_MOE_ROUTER - TRISC0
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_moe_router_trisc0() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t n_rows = d.n_rows;
    const uint32_t src0 = d.src0_l1;
    const uint32_t src1 = d.src1_l1;

    vec_sem_init(d, seq);
    unpack0_cfg_f32_direct();
    unpack0_f32_to_dst(src0, n_rows >> 2, 0u);
    unpack0_f32_to_dst(src1, n_rows >> 2, 192u);
    wait_tensix(WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
}

// 34: SFPU_REDUCE_NORM - TRISC0
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_reduce_norm_trisc0() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t count = d.count;
    const uint32_t src0 = d.src0_l1;
    const uint32_t src1 = d.src1_l1;
    const uint32_t stride0 = d.stride0;

    vec_sem_init(d, seq);
    if (mode == 0u) {
        unpack0_cfg_f32_direct();
        if (n_rows == 48u && count >= 1u && count <= 10u) {
            // Batched 1-shot Dst unpack (up to 5 x 48 = 240 <= 384 Dst rows per batch; 1 handshake vs 9!).
            const uint32_t n0 = (count < 5u) ? count : 5u;
            if (stride0 == 3072u) {
                unpack0_f32_to_dst(src0, n0 * 12u, 0u);
            } else {
                for (uint32_t k = 0u; k < n0; ++k) {
                    unpack0_f32_to_dst(src0 + k * stride0, 12u, k * 48u);
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            if (count > 5u) {
                const uint32_t n1 = count - 5u;
                tensix_instruction(
                    TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
                if (stride0 == 3072u) {
                    unpack0_f32_to_dst(src0 + 5u * 3072u, n1 * 12u, 48u);
                } else {
                    for (uint32_t j = 0u; j < n1; ++j) {
                        unpack0_f32_to_dst(src0 + (5u + j) * stride0, 12u, 48u + j * 48u);
                    }
                }
                TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            }
        } else {
            const uint32_t nb = n_rows >> 2;
            unpack0_f32_to_dst(src0, nb, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            for (uint32_t k = 1u; k < count; ++k) {
                tensix_instruction(
                    TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
                unpack0_f32_to_dst(src0 + k * stride0, nb, 192u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            }
        }
    } else if (mode == 1u) {
        unpack0_cfg_f32_direct();
        const uint32_t nb = n_rows >> 2;
        unpack0_f32_to_dst(src0, nb, 0u);
        unpack0_f32_to_dst(src1, nb, 192u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    } else if (mode == 2u) {
        // mode == 2u: BF16 full-row RMSNorm (n_rows <= 192, e.g. 3,072 elems!) + FP32 norm_w + optional slice
        unpack0_cfg_bf16_srca();
        unpack0_bf16_rows(src0, n_rows);
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        unpack0_cfg_f32_direct(false);
        unpack0_f32_to_dst(src1, n_rows >> 2, 192u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    } else if (mode == 3u) {
        // mode == 3u: Fused BF16 R_new = RNE_BF16(src0 + src2) -> out1 + RMSNorm(R_new, src1) -> out0!
        const uint32_t src2 = d.src2_l1;
        unpack0_cfg_bf16_srca();
        unpack0_bf16_rows(src0, n_rows);
        unpack0_bf16_rows(src2, n_rows);
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        unpack0_cfg_f32_direct(false);
        unpack0_f32_to_dst(src1, n_rows >> 2, 192u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    } else if (mode == 4u || mode == 6u) {
        // mode == 4u: Fused 4-chip BF16 AR Sum (src2 + w*src3, w=0..3) + Residual Add (src0) -> out1 + RMSNorm(src1) -> out0!
        // mode == 6u: Fused 4-chip BF16 AR Sum (src2 + w*src3, w=0..3) -> out1 + RMSNorm(out1, src1) -> out0!
        const uint32_t ar_base = d.src2_l1;
        const uint32_t ar_step = d.src3_l1;
        unpack0_cfg_bf16_srca();
        if (n_rows == 192u) {
            // Interleaved 64-row chunks so TRISC1 keeps ch0..ch3 (+ R) register-resident in Dst[0..447] (1 pass!).
            tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 64u * 16u - 1u));
            for (uint32_t c0 = 0u; c0 < 192u; c0 += 64u) {
                const uint32_t off = c0 << 5;
                for (uint32_t w = 0u; w < 4u; ++w) {
                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    set_base_pipelined(L1Base::Unpack0, ar_base + w * ar_step + off);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_SETADC(1u, 0u, 2u, 0u);
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                }
                if (mode == 4u) {
                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    set_base_pipelined(L1Base::Unpack0, src0 + off);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_SETADC(1u, 0u, 2u, 0u);
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                }
            }
        } else {
            for (uint32_t w = 0u; w < 4u; ++w) {
                unpack0_bf16_rows(ar_base + w * ar_step, n_rows);
            }
            if (mode == 4u) {
                unpack0_bf16_rows(src0, n_rows);
            }
        }
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        unpack0_cfg_f32_direct(false);
        unpack0_f32_to_dst(src1, n_rows >> 2, 192u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    } else {
        // mode == 5u: Fused 4-chip FP32 AR Sum (src0 + w*src2, w=0..3) + BF16 round-trip + Latent RMSNorm(src1) -> out0!
        const uint32_t ar_step = d.src2_l1;
        unpack0_cfg_f32_direct();
        if (n_rows == 48u) {
            // 1-shot unpack: all 4 chips -> Dst[0..191] AND norm_w -> Dst[192..239] (240 <= 384 rows, 0 intermediate handshakes!).
            if (ar_step == 3072u) {
                unpack0_f32_to_dst(src0, 48u, 0u);
            } else {
                for (uint32_t w = 0u; w < 4u; ++w) {
                    unpack0_f32_to_dst(src0 + w * ar_step, 12u, w * 48u);
                }
            }
            unpack0_f32_to_dst(src1, 12u, 192u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        } else {
            const uint32_t nb = n_rows >> 2;
            unpack0_f32_to_dst(src0, nb, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            for (uint32_t w = 1u; w < 4u; ++w) {
                tensix_instruction(
                    TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
                unpack0_f32_to_dst(src0 + w * ar_step, nb, 192u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            }
            tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
            unpack0_f32_to_dst(src1, nb, 192u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        }
    }
    wait_tensix(WAIT_UNPACK0);
}

// 35: SFPU_AR_SUM - TRISC0
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_ar_sum_trisc0() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t srcs[4] = {d.src0_l1, d.src1_l1, d.src2_l1, d.src3_l1};

    vec_sem_init(d, seq);
    if (mode == 1u) {
        unpack0_cfg_f32_direct();
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 192u) {
            const uint32_t nr = (n_rows - r0 < 192u) ? (n_rows - r0) : 192u;
            const uint32_t nb = nr >> 2;
            if (r0 > 0u) {
                tensix_instruction(
                    TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(srcs[0] + r0 * 64u, nb, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            for (uint32_t w = 1u; w < 4u; ++w) {
                tensix_instruction(
                    TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
                unpack0_f32_to_dst(srcs[w] + r0 * 64u, nb, 192u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            }
        }
    } else if (mode >= 3u) {
        // mode == 3u: FP32 weighted sum of d.count FP32 vectors (n_rows <= 192) -> FP32
        // mode == 4u: FP32 weighted sum of d.count FP32 vectors (n_rows <= 192) -> RNE BF16
        unpack0_cfg_f32_direct();
        const uint32_t nb = n_rows >> 2;
        const uint32_t k_cnt = d.count;
        const uint32_t p_stride = d.stride0;
        if (n_rows == 16u && k_cnt <= 24u) {
            // 1-shot unpack of all k_cnt partials into Dst[0 .. k_cnt*16 - 1] (ZERO per-partial semaphore handshakes!)
            for (uint32_t w = 0u; w < k_cnt; ++w) {
                unpack0_f32_to_dst(d.src0_l1 + w * p_stride, 4u, w * 16u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        } else {
            for (uint32_t w = 0u; w < k_cnt; ++w) {
                if (w > 0u) {
                    tensix_instruction(
                        TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
                    tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
                }
                unpack0_f32_to_dst(d.src0_l1 + w * p_stride, nb, (w == 0u) ? 0u : 192u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            }
        }
    } else {
        const uint32_t n_way = (mode == 2u) ? 2u : 4u;
        unpack0_cfg_bf16_srca();
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 192u) {
            const uint32_t nr = (n_rows - r0 < 192u) ? (n_rows - r0) : 192u;
            if (r0 > 0u) {
                tensix_instruction(
                    TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
            }
            for (uint32_t w = 0u; w < n_way; ++w) {
                unpack0_bf16_rows(srcs[w] + r0 * 32u, nr);
            }
        }
    }
    wait_tensix(WAIT_UNPACK0);
}

#elif NC_TRISC_IDX == 1

static inline void sfpu_load_imm32(uint32_t reg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
}

// Initialize Blackhole SFPU constant registers L11..L14 for degree-5 Chebyshev minimax exp_neg (< 2.6e-7 rel err!).
static inline void sfpu_init_exp_consts() {
    sfpu_load_imm32(0u, 0x3FB8AA3Bu); // log2(e) = 1.44269504f
    TTI_SFPCONFIG(0u, 11u, 0u);
    sfpu_load_imm32(0u, 0x4B400000u); // 12582912.0f = 1.5 * 2^23
    TTI_SFPCONFIG(0u, 12u, 0u);
    sfpu_load_imm32(0u, 0x3E75FD25u); // c2 = 0.24022348f (Chebyshev deg-5)
    TTI_SFPCONFIG(0u, 13u, 0u);
    sfpu_load_imm32(0u, 0x3F317218u); // c1 = 0.69314718f = ln(2)
    TTI_SFPCONFIG(0u, 14u, 0u);
}

// 24-instruction exact FP32 exp(L0) for L0 <= 0.0f -> L2 (clobbers L0..L4, preserves L5..L7, max rel err < 2.6e-7).
// Clamps L0 <= -87.0f -> 0.0f so exponent k+127 >= 1 ALWAYS (never underflows SFPSETEXP).
static inline void sfpu_exp_neg_body() {
    TTI_SFPMOV(0u, 0u, 1u, 0u);       // 1: L1 = u
    TTI_SFPADDI(0x42AEu, 1u, 0u);     // 2: L1 = u + 87.0f
    TTI_SFPMOV(0u, 9u, 2u, 2u);       // 3: L2 = 0.0f
    TTI_SFPENCC(3u, 0u, 0u, 10u);     // 4: enable CC
    TTI_SFPIADD(4095u, 1u, 1u, 9u);   // 5: CC = (u + 87.0f > 0)
    TTI_SFPMUL(0u, 11u, 9u, 0u, 0u);  // 6: L0 = z = u * log2(e)
    TTI_SFPADD(10u, 0u, 12u, 1u, 0u); // 7: L1 = rounded = z + 12582912
    TTI_SFPADD(10u, 1u, 12u, 3u, 2u); // 8: L3 = kf = rounded - 12582912
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);  // 9: L0 = f = z - kf in [-0.5, 0.5]
    TTI_SFPLOADI(4u, 8u, 0x3AAFu);    // 10: c5 hi (0x3AAF844B = 0.0013390867f)
    TTI_SFPLOADI(4u, 10u, 0x844Bu);   // 11: c5 lo
    TTI_SFPLOADI(3u, 8u, 0x3C1Eu);    // 12: c4 hi (0x3C1E5FB6 = 0.0096663740f)
    TTI_SFPLOADI(3u, 10u, 0x5FB6u);   // 13: c4 lo
    TTI_SFPMAD(4u, 0u, 3u, 4u, 0u);   // 14: L4 = c5*f + c4
    TTI_SFPLOADI(3u, 8u, 0x3D63u);    // 15: c3 hi (0x3D6357B6 = 0.0555035695f)
    TTI_SFPLOADI(3u, 10u, 0x57B6u);   // 16: c3 lo
    TTI_SFPMAD(4u, 0u, 3u, 4u, 0u);   // 17: L4 = L4*f + c3
    TTI_SFPMAD(4u, 0u, 13u, 4u, 0u);  // 18: L4 = L4*f + c2
    TTI_SFPMAD(4u, 0u, 14u, 4u, 0u);  // 19: L4 = L4*f + c1
    TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);  // 20: L0 = L4*f + 1.0f = 2^f
    TTI_SFPIADD(127u, 1u, 1u, 5u);    // 21: L1 = (int)rounded + 127
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);    // 22: L1 = 2^k
    TTI_SFPMUL(1u, 0u, 9u, 2u, 0u);   // 23: L2 = 2^k * 2^f = exp(u)
    TTI_SFPENCC(0u, 0u, 0u, 10u);     // 24: disable CC
}

static inline void sfpu_record_exp_neg_replay0() {
    TTI_REPLAY(0u, 24u, 0u, 1u);
    sfpu_exp_neg_body();
}

// 32-lane SFPU clamped_relu2(L0) -> L0 (RNE BF16 in FP32 representation, ready for BF16 PACR 0x051u).
// Exact formula: if x <= 0 -> 0; else c = RNE_BF16(16 * tanh(x / 16)), y = RNE_BF16(c * c).
// Clobbers L0..L4, preserves L5..L7. Assumes L11..L14 initialized via sfpu_init_exp_consts().
static inline void sfpu_clamped_relu2_l0(bool use_replay) {
    // 1. Clamp negative values to 0.0f
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 0u, 0u, 0u); // CC = (L0 < 0, including -0.0f)
    TTI_SFPMOV(0u, 9u, 0u, 0u);   // L0 = 0.0f where negative
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    // 2. u = -0.125f * max(x, 0) = -2 * x / 16 <= 0.0f
    TTI_SFPMULI(0xBE00u, 0u, 0u);
    // 3. e = exp(u) -> L2
    if (use_replay) {
        TTI_REPLAY(0u, 24u, 0u, 0u);
    } else {
        sfpu_exp_neg_body();
    }
    // 4. tanh(x/16) = (1 - e) * rcp(1 + e) with 2-step NR (< 1e-7)
    TTI_SFPADD(10u, 10u, 2u, 0u, 0u); // L0 = denom = 1.0f + e
    TTI_SFPADD(10u, 10u, 2u, 4u, 2u); // L4 = numer = 1.0f - e
    TTI_SFPARECIP(0u, 0u, 1u, 0u);    // L1 = rcp0(denom)
    TTI_SFPLOADI(3u, 0u, 0x4000u);    // L3 = 2.0f
    TTI_SFPMAD(0u, 1u, 3u, 2u, 1u);   // L2 = 2.0f - denom * L1
    TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);   // L1 = L1 * L2 (NR1)
    TTI_SFPMAD(0u, 1u, 3u, 2u, 1u);   // L2 = 2.0f - denom * L1
    TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);   // L1 = L1 * L2 (NR2)
    TTI_SFPMUL(4u, 1u, 9u, 0u, 0u);   // L0 = tanh(x/16)
    // 5. c = RNE_BF16(16.0f * tanh(x/16))
    TTI_SFPMULI(0x4180u, 0u, 0u); // L0 = 16.0f * t
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
    // 6. y = RNE_BF16(c * c)
    TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
}

// 32-lane exact FP32 sigmoid(L0) -> L0 (< 5e-7 error, zero overflow).
// Clobbers L0..L4 & L7, preserves L5..L6. Requires REPLAY(0..23) = sfpu_exp_neg_body!
static inline void sfpu_sigmoid_l0_to_l0() {
    TTI_SFPMOV(0u, 0u, 7u, 2u);       // L7 = x
    TTI_SFPSETSGN(1u, 0u, 0u, 1u);    // L0 = -|x| <= 0.0f
    TTI_REPLAY(0u, 24u, 0u, 0u);      // L2 = e = exp(-|x|)
    TTI_SFPADD(10u, 10u, 2u, 0u, 0u); // L0 = denom = 1.0f + e
    TTI_SFPARECIP(0u, 0u, 1u, 0u);    // L1 = rcp0(denom)
    TTI_SFPLOADI(3u, 0u, 0x4000u);    // L3 = 2.0f
    TTI_SFPMAD(0u, 1u, 3u, 4u, 1u);   // L4 = 2.0f - denom * L1
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);   // L1 = L1 * L4 (NR1)
    TTI_SFPMAD(0u, 1u, 3u, 4u, 1u);   // L4 = 2.0f - denom * L1
    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);   // L0 = 1 / (1 + e) (NR2)
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 7u, 0u, 0u); // CC = (x < 0)
    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

// Horizontal sum across each 8-lane subvector of L0 (4 independent rows!). Clobbers L0, L1 ONLY.
// Butterfly order (4 -> 2 -> 1) guarantees ALL 8 lanes are 100% bit-identical via FP32 commutativity (x+y === y+x)!
static inline void sfpu_hsum8_l0() {
    TTI_SFPNOP; // BH missed MAD/ADD -> SFPSHFT2 dependency gap
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
}

// Reduce all 32 lanes of (L6 + L7) into all 32 lanes of L0. Clobbers L0..L7 (SFPTRANSP!).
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

static inline void mova2d_nr_nostall(uint32_t nr, uint32_t dst_base) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t i = 0u; i < nr; i += 8u) {
        tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 2u, dst_base + i));
    }
    TTI_CLEARDVALID(1u, 0u);
}

static inline void mova2d_64_nostall(uint32_t dst_base) {
    mova2d_nr_nostall(64u, dst_base);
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

// Helper: compute per-row sum_sq over 32-col dim slice in Dst[0..2*m_blk-1] -> Dst[320..320+m_blk-1] FP32!
// Layout of Dst[0..2*m_blk-1] (m_blk multiple of 4): Dst[0..m_blk-1]=strip0, Dst[m_blk..2*m_blk-1]=strip1.
static inline void sfpu_dim96_sum_sq(uint32_t m_blk) {
    for (uint32_t g = 0u; g < m_blk; g += 4u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, g + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, g + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, m_blk + g + 0u));
        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, m_blk + g + 2u));
        TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
        TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
        TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
        TTI_SFPMAD(3u, 3u, 0u, 0u, 0u);
        sfpu_hsum8_l0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 320u + g));
    }
}

// 30: SFPU_WIDE_READ - TRISC1
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_wide_read_trisc1() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t count = d.count;
    const uint32_t stride0 = d.stride0;
    const uint32_t aux_l1 = d.aux_l1;
    const uint32_t p0 = d.p0_bits;
    const uint32_t p1 = d.p1_bits;
    const uint32_t p2 = d.p2_bits;
    const uint32_t p3 = d.p3_bits;
    const uint32_t p4 = d.p4_bits;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 0u) {
        // 1-core full-row Wide-Read + RMSNorm (n_rows <= 192, multiple of 4; used by Prefill + Row32 Decode!)
        // Fused single-pass 64-row chunks: ZERO intermediate mix01 Dst spill/reload (18 ops/4 rows vs 22 ops/4 rows)!
        const uint32_t n_it = n_rows >> 2;
        sfpu_load_imm32(0u, p2);
        TTI_SFPCONFIG(0u, 11u, 0u); // L11 = p2
        sfpu_load_imm32(4u, p0);    // L4 = p0
        sfpu_load_imm32(5u, p1);    // L5 = p1
        TTI_SFPMOV(0u, 9u, 6u, 2u);
        TTI_SFPMOV(0u, 9u, 7u, 2u);
        for (uint32_t c0 = 0u; c0 < n_rows; c0 += 64u) {
            const uint32_t nr = (n_rows - c0 < 64u) ? (n_rows - c0) : 64u;
            const uint32_t c_it = nr >> 2;
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            mova2d_nr_nostall(nr, c0);   // r0 -> Dst[c0..c0+nr-1]
            mova2d_nr_nostall(nr, 192u); // r1 -> Dst[192..192+nr-1]
            mova2d_nr_nostall(nr, 256u); // r2 -> Dst[256..256+nr-1]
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
        // Done reading Dst[192..319] — release TRISC0 to unpack norm_w into Dst[192..383] while reducing + packing!
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        sfpu_reduce_l67_to_l0();
        sfpu_load_imm32(4u, p3); // inv_dim
        sfpu_load_imm32(3u, p4); // eps
        TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 400u));
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

        tensix_instruction(TT_OP_SEMWAIT(STALL_THCON | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        wait_tensix(WAIT_SFPU);
        FENCE();
        const float var_eps = *(const volatile float *)aux_l1;
        const float ir = nc_math::fast_rsqrt(var_eps);
        sfpu_load_imm32(5u, nc_math::f2u(ir));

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
    } else if (mode == 1u) {
        // Decode Pass 1: Mix 3 streams -> BF16 (Dst[0..]) + per-Dst-row sum_sq (Dst[192..])
        mova2d_chunks(n_rows, 0u);   // r0
        mova2d_chunks(n_rows, 192u); // r1
        sfpu_load_imm32(4u, p0);
        sfpu_load_imm32(5u, p1);
        for (uint32_t r = 0u; r < n_rows; r += 4u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r + 2u));
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 5u, 2u, 2u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
        }

        mova2d_chunks(n_rows, 192u); // r2
        sfpu_load_imm32(5u, p2);
        for (uint32_t r = 0u; r < n_rows; r += 4u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r + 0u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r + 2u));
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 5u, 2u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
            TTI_SFPMUL(0u, 0u, 9u, 6u, 0u); // L6 = v_even^2
            TTI_SFPMAD(2u, 2u, 6u, 0u, 0u); // L0 = v_even^2 + v_odd^2
            sfpu_hsum8_l0();                // each 8-lane subvec = exact row_sq[r + 0..3]!
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 192u + r));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    } else if (mode == 2u) {
        // mode == 2u: Decode Pass 2 (mix_bf16 * inv_rms[m] * norm_w -> RNE BF16)
        mova2d_chunks(n_rows, 0u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));

        const auto *ir_arr = (const volatile float *)aux_l1;
        if (stride0 == 2u) {
            // Replicate norm_w[0..31] (Dst[192..193]) into Dst[194..195] so both even & odd tokens in each
            // 4-Dst-row SFPU block multiply by exact norm_w[0..31] with zero caller duplication required.
            for (uint32_t eo = 0u; eo < 4u; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 192u + eo));
                TTI_SFPMOV(0u, 0u, 1u, 2u);
                TTI_SFPMOV(0u, 0u, 2u, 2u);
                TTI_SFPMOV(0u, 0u, 3u, 2u);
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                TTI_SFPMOV(0u, 0u, 2u, 2u);
                TTI_SFPMOV(0u, 1u, 3u, 2u);
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 192u + eo));
            }
            for (uint32_t m = 0u; m < count; m += 2u) {
                const uint32_t r = m << 1;
                const uint32_t b0 = nc_math::f2u(ir_arr[m]);
                const uint32_t b1 = nc_math::f2u(ir_arr[(m + 1u < count) ? (m + 1u) : m]);
                sfpu_load_imm32(0u, b0);
                sfpu_load_imm32(1u, b0);
                sfpu_load_imm32(2u, b1);
                sfpu_load_imm32(3u, b1);
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                TTI_SFPMOV(0u, 0u, 5u, 2u); // L5 = [ir[m], ir[m], ir[m+1], ir[m+1]]

                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + 2u));
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, r + 2u));
            }
        } else {
            for (uint32_t m = 0u; m < count; ++m) {
                sfpu_load_imm32(5u, nc_math::f2u(ir_arr[m]));
                const uint32_t rbase = m * stride0;
                for (uint32_t rr = 0u; rr < stride0; rr += 4u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, rbase + rr + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + rr + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, rbase + rr + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + rr + 2u));
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                    TTI_SFPMUL(2u, 3u, 9u, 2u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, rbase + rr + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, rbase + rr + 2u));
                }
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    } else if (mode == 3u) {
        // 96-core dim-sharded standalone WR + per-row sum_sq (n_rows = 2*m_blk <= 64, multiple of 8!)
        // Fused single-pass 4-row REPLAY: ZERO intermediate mix Dst spill/reload, 1 FPU->SFPU sync!
        const uint32_t n_it = n_rows >> 2;
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        mova2d_nr_nostall(n_rows, 0u);   // S0
        mova2d_nr_nostall(n_rows, 64u);  // S1
        mova2d_nr_nostall(n_rows, 128u); // S2
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        sfpu_load_imm32(0u, p2);
        TTI_SFPCONFIG(0u, 11u, 0u); // L11 = p2
        sfpu_load_imm32(4u, p0);    // L4 = p0
        sfpu_load_imm32(5u, p1);    // L5 = p1
        if (n_it > 0u) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 16u, 1u, 1u);
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 64u);
            TTI_SFPLOAD(2u, 3u, 0u, 2u);
            TTI_SFPLOAD(3u, 3u, 0u, 66u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 5u, 2u, 2u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 128u);
            TTI_SFPLOAD(3u, 3u, 0u, 130u);
            TTI_SFPMAD(1u, 11u, 0u, 0u, 0u);
            TTI_SFPMAD(3u, 11u, 2u, 2u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 0u);
            TTI_SFPSTORE(2u, 3u, 0u, 2u);
            for (uint32_t k = 1u; k < n_it; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 16u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }
        sfpu_dim96_sum_sq(stride0);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    } else if (mode == 4u) {
        // Core 0: reduce sum_sq[96][32] FP32 -> inv_rms[32] FP32 (32-lane SFPU + int Quake seed + 3x SFPU NR!)
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        TTI_SFPMOV(0u, 9u, 6u, 2u);
        TTI_SFPMOV(0u, 9u, 7u, 2u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_REPLAY(0u, 4u, 1u, 1u);
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        TTI_SFPADD(10u, 6u, 0u, 6u, 0u);
        TTI_SFPADD(10u, 7u, 1u, 7u, 0u);
        for (uint32_t k = 1u; k < 48u; ++k) {
            TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_REPLAY(0u, 4u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        TTI_SFPMOV(0u, 6u, 0u, 2u);
        TTI_SFPMOV(0u, 6u, 1u, 2u);
        TTI_SFPMOV(0u, 6u, 2u, 2u);
        TTI_SFPMOV(0u, 6u, 3u, 2u);
        TTI_SFPMOV(0u, 7u, 4u, 2u);
        TTI_SFPMOV(0u, 7u, 5u, 2u);
        TTI_SFPMOV(0u, 7u, 6u, 2u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
        TTI_SFPADD(10u, 4u, 6u, 4u, 0u);
        TTI_SFPADD(10u, 5u, 7u, 5u, 0u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);

        sfpu_load_imm32(6u, p0); // 1 / 3072
        sfpu_load_imm32(7u, p1); // 1e-5
        TTI_SFPMAD(0u, 6u, 7u, 0u, 0u);
        TTI_SFPMAD(4u, 6u, 7u, 4u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 192u + 0u));
        tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, 192u + 2u));
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

        tensix_instruction(TT_OP_SEMWAIT(STALL_THCON | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        wait_tensix(WAIT_SFPU);
        FENCE();
        const auto *vb = (const volatile uint32_t *)aux_l1;
        auto *y0 = (volatile uint32_t *)(aux_l1 + 256u);
        for (uint32_t m = 0u; m < 32u; ++m) {
            y0[m] = (m < count) ? (0x5F3759DFu - (vb[m] >> 1)) : 0x3F800000u;
        }
        FENCE();
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));

        sfpu_load_imm32(2u, 0xBF000000u); // -0.5f
        sfpu_load_imm32(3u, 0x3FC00000u); // 1.5f
        for (uint32_t eo = 0u; eo < 4u; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 192u + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 196u + eo));
            TTI_SFPMUL(0u, 2u, 9u, 5u, 0u);
            for (uint32_t it = 0u; it < 3u; ++it) {
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(5u, 4u, 3u, 4u, 0u);
                TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            }
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, 200u + eo));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    } else if (mode == 5u) {
        // 96-core dim-sharded RMSNorm: x_norm = RNE_BF16(mix * inv_rms[m] * norm_w[0..31])
        mova2d_chunks(n_rows, 0u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 64u + 0u));
        TTI_SFPMOV(0u, 0u, 1u, 2u);
        TTI_SFPMOV(0u, 0u, 2u, 2u);
        TTI_SFPMOV(0u, 0u, 3u, 2u);
        tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 64u + 2u));
        TTI_SFPMOV(0u, 4u, 5u, 2u);
        TTI_SFPMOV(0u, 4u, 6u, 2u);
        TTI_SFPMOV(0u, 4u, 7u, 2u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 68u + 0u));
        tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, 68u + 2u));
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, 72u + 0u));
        tensix_instruction(TT_OP_SFPSTORE(5u, 3u, 0u, 72u + 2u));

        const auto *ir_b = (const volatile uint32_t *)aux_l1;
        for (uint32_t g = 0u; g < stride0; g += 4u) {
            const uint32_t b0 = ir_b[g + 0u];
            const uint32_t b1 = (g + 1u < count) ? ir_b[g + 1u] : b0;
            const uint32_t b2 = (g + 2u < count) ? ir_b[g + 2u] : b0;
            const uint32_t b3 = (g + 3u < count) ? ir_b[g + 3u] : b0;
            sfpu_load_imm32(0u, b0);
            sfpu_load_imm32(1u, b1);
            sfpu_load_imm32(2u, b2);
            sfpu_load_imm32(3u, b3);
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
            TTI_SFPMOV(0u, 0u, 4u, 2u);

            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, g + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, g + 2u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 68u + 0u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 68u + 2u));
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 3u, 9u, 1u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, g + 0u));
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, g + 2u));

            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, stride0 + g + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, stride0 + g + 2u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 72u + 0u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 72u + 2u));
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 3u, 9u, 1u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, stride0 + g + 0u));
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, stride0 + g + 2u));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 31: SFPU_WIDE_WRITE - TRISC1
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_wide_write_trisc1() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 0u) {
        const uint32_t rf[3] = {d.p0_bits, d.p2_bits, d.p4_bits};
        const uint32_t wf[3] = {d.p1_bits, d.p3_bits, d.p5_bits};
        mova2d_chunks(n_rows, 0u); // u in Dst[0..n_rows-1]
        for (uint32_t s = 0u; s < 3u; ++s) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            mova2d_chunks(n_rows, 192u); // R[s] in Dst[192..192+n_rows-1]
            sfpu_load_imm32(5u, rf[s]);
            sfpu_load_imm32(6u, wf[s]);
            for (uint32_t r = 0u; r < n_rows; r += 4u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 192u + r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 2u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, r + 2u));
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
                TTI_SFPMAD(3u, 6u, 2u, 2u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 192u + r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, 192u + r + 2u));
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    if (mode == 1u || mode == 2u) {
        // mode == 1u: 96-core dim-sharded fused WW + next WR + per-row sum_sq (n_rows = 2*m_blk <= 64, upd -> Dst[64..])
        // mode == 2u: 96-core dim-sharded fused 4-chip BF16 AR Sum + WW + next WR + per-row sum_sq
        const uint32_t stride0 = d.stride0;
        const uint32_t n_it = n_rows >> 2;
        const auto *cfg = (const volatile NcFusedWwCfg *)(d.aux_l1 + 0x800u);
        const uint32_t rf[3] = {cfg->r_bits[0], cfg->r_bits[1], cfg->r_bits[2]};
        const uint32_t wf[3] = {cfg->w_bits[0], cfg->w_bits[1], cfg->w_bits[2]};
        const uint32_t af[3] = {cfg->a_bits[0], cfg->a_bits[1], cfg->a_bits[2]};
        const bool r_bf16 = (((rf[0] | rf[1] | rf[2]) & 0xFFFFu) == 0u);

        if (mode == 1u) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            mova2d_nr_nostall(n_rows, 64u);
        } else {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            mova2d_nr_nostall(n_rows, 64u);  // ch0
            mova2d_nr_nostall(n_rows, 128u); // ch1
            mova2d_nr_nostall(n_rows, 192u); // ch2
            mova2d_nr_nostall(n_rows, 256u); // ch3
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            if (n_it > 0u) {
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_REPLAY(0u, 18u, 1u, 1u);
                TTI_SFPLOAD(0u, 3u, 0u, 64u);
                TTI_SFPLOAD(1u, 3u, 0u, 66u);
                TTI_SFPLOAD(2u, 3u, 0u, 128u);
                TTI_SFPLOAD(3u, 3u, 0u, 130u);
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                TTI_SFPLOAD(2u, 3u, 0u, 192u);
                TTI_SFPLOAD(3u, 3u, 0u, 194u);
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                TTI_SFPLOAD(2u, 3u, 0u, 256u);
                TTI_SFPLOAD(3u, 3u, 0u, 258u);
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                TTI_SFPSTORE(0u, 3u, 0u, 64u);
                TTI_SFPSTORE(1u, 3u, 0u, 66u);
                for (uint32_t k = 1u; k < n_it; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(0u, 18u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        }
        mova2d_nr_nostall(n_rows, 128u); // S0
        mova2d_nr_nostall(n_rows, 192u); // S1
        mova2d_nr_nostall(n_rows, 256u); // S2
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);

        if (r_bf16 && n_it > 0u) {
            // Fused single-pass S0+S1+S2 update + mix (ZERO u reloads, ZERO intermediate mix Dst spills, 100% bit-exact!).
            sfpu_load_imm32(0u, wf[0]);
            TTI_SFPCONFIG(0u, 11u, 0u);
            sfpu_load_imm32(0u, af[0]);
            TTI_SFPCONFIG(0u, 12u, 0u);
            sfpu_load_imm32(0u, wf[1]);
            TTI_SFPCONFIG(0u, 13u, 0u);
            sfpu_load_imm32(0u, af[1]);
            TTI_SFPCONFIG(0u, 14u, 0u);
            sfpu_load_imm32(4u, wf[2]);
            sfpu_load_imm32(5u, af[2]);
            const uint32_t r0_hi = rf[0] >> 16;
            const uint32_t r1_hi = rf[1] >> 16;
            const uint32_t r2_hi = rf[2] >> 16;
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t eo = p << 1;
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_REPLAY(0u, 21u, 1u, 1u);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 128u + eo));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + eo));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + eo));
                tensix_instruction(TT_OP_SFPMULI(r0_hi, 0u, 0u));
                tensix_instruction(TT_OP_SFPMULI(r1_hi, 3u, 0u));
                TTI_SFPMAD(1u, 11u, 0u, 0u, 0u);
                TTI_SFPMAD(1u, 13u, 3u, 3u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 3u, 3u, 3u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 128u + eo));
                tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, 192u + eo));
                TTI_SFPMUL(0u, 12u, 9u, 2u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 256u + eo));
                TTI_SFPMAD(3u, 14u, 2u, 2u, 0u);
                tensix_instruction(TT_OP_SFPMULI(r2_hi, 0u, 0u));
                TTI_SFPMAD(1u, 4u, 0u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + eo));
                TTI_SFPMAD(0u, 5u, 2u, 2u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, eo));
                for (uint32_t k = 1u; k < n_it; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(0u, 21u, 0u, 0u);
                }
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        } else {
            for (uint32_t s = 0u; s < 3u; ++s) {
                const uint32_t s_dst = 128u + s * 64u;
                sfpu_load_imm32(4u, rf[s]);
                sfpu_load_imm32(5u, wf[s]);
                sfpu_load_imm32(6u, af[s]);
                for (uint32_t r = 0u; r < n_rows; r += 2u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, s_dst + r));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + r));
                    TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                    TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, s_dst + r));
                    if (s == 0u) {
                        TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    } else {
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r));
                        TTI_SFPMAD(0u, 6u, 2u, 0u, 0u);
                        if (s == 2u) {
                            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        }
                    }
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r));
                }
            }
        }
        sfpu_dim96_sum_sq(stride0);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    // mode == 3u: 1-core full-row (n_rows == 192) fused WW + next WR + RMSNorm (single upd in src0_l1)
    // mode == 4u: 1-core full-row (n_rows == 192) fused 4-chip BF16 AR + WW + next WR + RMSNorm
    // Dst layout across 3 x 64-row chunks (c0 = 0, 64, 128; max Dst row = 447 < 512, ZERO mix L1 spill!):
    //   Dst[0..191]   = RNE_BF16(mix[0..3071]) kept resident across all 3 chunks
    //   Dst[192..255] = u[c0..c0+63] (single upd or 4-chip RNE_BF16 AR sum)
    //   Dst[256..447] = ch1..ch3 (AR sum) -> S0_new[256..319], S1_new[320..383], S2_new[384..447]
    const uint32_t aux_l1 = d.aux_l1;
    const auto *cfg = (const volatile NcFusedWwCfg *)(aux_l1 + 64u);
    const uint32_t rf[3] = {cfg->r_bits[0], cfg->r_bits[1], cfg->r_bits[2]};
    const uint32_t wf[3] = {cfg->w_bits[0], cfg->w_bits[1], cfg->w_bits[2]};
    const uint32_t af[3] = {cfg->a_bits[0], cfg->a_bits[1], cfg->a_bits[2]};
    const uint32_t inv_dim = cfg->inv_dim_bits;
    const uint32_t eps = cfg->eps_bits;
    const bool r_bf16 = (((rf[0] | rf[1] | rf[2]) & 0xFFFFu) == 0u);

    if (r_bf16) {
        // Preload S0/S1 constants into L11..L14 + S2 constants into L4/L5 ONCE (preserved across mode==4 AR loop!).
        sfpu_load_imm32(0u, wf[0]);
        TTI_SFPCONFIG(0u, 11u, 0u);
        sfpu_load_imm32(0u, af[0]);
        TTI_SFPCONFIG(0u, 12u, 0u);
        sfpu_load_imm32(0u, wf[1]);
        TTI_SFPCONFIG(0u, 13u, 0u);
        sfpu_load_imm32(0u, af[1]);
        TTI_SFPCONFIG(0u, 14u, 0u);
        sfpu_load_imm32(4u, wf[2]);
        sfpu_load_imm32(5u, af[2]);
    }
    TTI_SFPMOV(0u, 9u, 6u, 2u); // L6 = running sum_sq (even rows)
    TTI_SFPMOV(0u, 9u, 7u, 2u); // L7 = running sum_sq (odd rows)

    for (uint32_t c0 = 0u; c0 < 192u; c0 += 64u) {
        if (mode == 3u) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            mova2d_64_nostall(192u); // u -> Dst[192..255]
        } else {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            mova2d_64_nostall(192u); // ch0
            mova2d_64_nostall(256u); // ch1
            mova2d_64_nostall(320u); // ch2
            mova2d_64_nostall(384u); // ch3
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

        mova2d_64_nostall(256u); // S0
        mova2d_64_nostall(320u); // S1
        mova2d_64_nostall(384u); // S2
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);

        if (r_bf16) {
            // Fused single-pass S0+S1+S2 update + mix + sum_sq (ZERO u reloads, ZERO intermediate mix Dst spills,
            // 44 ops/4 rows vs 56 ops/4 rows, S0/S1 interleaved to hide SFPU RAW latency, 100% bit-exact!).
            const uint32_t r0_hi = rf[0] >> 16;
            const uint32_t r1_hi = rf[1] >> 16;
            const uint32_t r2_hi = rf[2] >> 16;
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
        } else {
            // Stream 0: S0_new -> Dst[256..319], mix = a0*S0_new -> Dst[c0..c0+63]
            sfpu_load_imm32(3u, af[0]);
            sfpu_load_imm32(4u, rf[0]);
            sfpu_load_imm32(5u, wf[0]);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 16u, 1u, 1u);
            TTI_SFPLOAD(0u, 3u, 0u, 256u);
            TTI_SFPLOAD(1u, 3u, 0u, 192u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u);
            TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 0u));
            TTI_SFPLOAD(0u, 3u, 0u, 258u);
            TTI_SFPLOAD(1u, 3u, 0u, 194u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 258u);
            TTI_SFPMUL(0u, 3u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 2u));
            for (uint32_t k = 1u; k < 16u; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 16u, 0u, 0u);
            }

            // Stream 1: S1_new -> Dst[320..383], mix += a1*S1_new -> Dst[c0..c0+63]
            sfpu_load_imm32(3u, af[1]);
            sfpu_load_imm32(4u, rf[1]);
            sfpu_load_imm32(5u, wf[1]);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 18u, 1u, 1u);
            TTI_SFPLOAD(0u, 3u, 0u, 320u);
            TTI_SFPLOAD(1u, 3u, 0u, 192u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 320u);
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, c0 + 0u));
            TTI_SFPMAD(0u, 3u, 2u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 0u));
            TTI_SFPLOAD(0u, 3u, 0u, 322u);
            TTI_SFPLOAD(1u, 3u, 0u, 194u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 322u);
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, c0 + 2u));
            TTI_SFPMAD(0u, 3u, 2u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 2u));
            for (uint32_t k = 1u; k < 16u; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 18u, 0u, 0u);
            }

            // Stream 2: S2_new -> Dst[384..447], mix = RNE_BF16(mix + a2*S2_new) -> Dst[c0..c0+63], L6/L7 += mix^2
            sfpu_load_imm32(3u, af[2]);
            sfpu_load_imm32(4u, rf[2]);
            sfpu_load_imm32(5u, wf[2]);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_REPLAY(0u, 22u, 1u, 1u);
            TTI_SFPLOAD(0u, 3u, 0u, 384u);
            TTI_SFPLOAD(1u, 3u, 0u, 192u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 384u);
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, c0 + 0u));
            TTI_SFPMAD(0u, 3u, 2u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 0u));
            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
            TTI_SFPLOAD(0u, 3u, 0u, 386u);
            TTI_SFPLOAD(1u, 3u, 0u, 194u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMAD(1u, 5u, 0u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 386u);
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, c0 + 2u));
            TTI_SFPMAD(0u, 3u, 2u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 2u));
            TTI_SFPMAD(0u, 0u, 7u, 7u, 0u);
            for (uint32_t k = 1u; k < 16u; ++k) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_REPLAY(0u, 22u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        }

        // Pack S0_new/S1_new/S2_new for chunks 0 & 64 before reusing Dst[256..447];
        // for final chunk c0 == 128, fuse var_eps reduction -> Dst[448] (disjoint from Dst[0..447]) into ONE signal!
        if (c0 < 128u) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
    }

    // Reduce L6+L7 -> Dst[448] (disjoint from S0/S1/S2 in Dst[256..447] AND norm_w in Dst[192..383]!),
    // then signal TRISC2 once to pack S0/S1/S2[128..191], release TRISC0 norm_w unpack, and pack Dst[448] -> aux_l1!
    sfpu_reduce_l67_to_l0();
    sfpu_load_imm32(4u, inv_dim);
    sfpu_load_imm32(3u, eps);
    TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 448u));
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

    tensix_instruction(TT_OP_SEMWAIT(STALL_THCON | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    wait_tensix(WAIT_SFPU);
    FENCE();
    const float var_eps = *(const volatile float *)aux_l1;
    const float ir = nc_math::fast_rsqrt(var_eps);
    sfpu_load_imm32(5u, nc_math::f2u(ir));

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
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 32: SFPU_RELU2_BLK - TRISC1
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_relu2_blk_trisc1() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 2u) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
    } else {
        mova2d_chunks(n_rows, 0u);
    }

    sfpu_init_exp_consts();
    sfpu_record_exp_neg_replay0();
    for (uint32_t r = 0u; r < n_rows; r += 4u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
        sfpu_clamped_relu2_l0(true);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));

        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 2u));
        sfpu_clamped_relu2_l0(true);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 2u));
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 33: SFPU_MOE_ROUTER - TRISC1
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_moe_router_trisc1() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t n_rows = d.n_rows;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));

    sfpu_init_exp_consts();
    sfpu_record_exp_neg_replay0();
    for (uint32_t r = 0u; r < n_rows; r += 4u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
        sfpu_sigmoid_l0_to_l0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r + 0u));
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 192u + r + 0u));

        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 2u));
        sfpu_sigmoid_l0_to_l0();
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 2u));
        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 192u + r + 2u));
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 192u + r + 2u));
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 34: SFPU_REDUCE_NORM - TRISC1
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_reduce_norm_trisc1() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t count = d.count;
    const uint32_t stride0 = d.stride0;
    const uint32_t stride1 = d.stride1;
    const uint32_t p0 = d.p0_bits;
    const uint32_t p1 = d.p1_bits;
    const uint32_t aux_l1 = d.aux_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 0u) {
        if (n_rows == 48u && count >= 1u && count <= 10u) {
            // Batched register-resident L6/L7 accumulation (up to 5 slots/batch; exact sequential FP32 sum order!).
            const uint32_t n0 = (count < 5u) ? count : 5u;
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
            if (count > 5u) {
                const uint32_t n1 = count - 5u;
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
                for (uint32_t r = 0u; r < 48u; r += 4u) {
                    tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, r + 2u));
                    for (uint32_t j = 0u; j < n1; ++j) {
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
        } else {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
            for (uint32_t k = 1u; k < count; ++k) {
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
                for (uint32_t r = 0u; r < n_rows; r += 4u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r + 2u));
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
                }
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    } else {
        bool need_wait_norm_w = (mode >= 2u);
        if (mode == 1u) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));

            TTI_SFPMOV(0u, 9u, 6u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            const uint32_t n_it = n_rows >> 2;
            if (n_it > 0u) {
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_REPLAY(0u, 8u, 1u, 1u);
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 2u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(1u, 3u, 0u, 2u);
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                for (uint32_t k = 1u; k < n_it; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(0u, 8u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }
        } else if (mode == 2u) {
            // mode == 2u: BF16 src0 via SrcA -> Dst[0..n_rows-1], overlap TRISC0 FP32 norm_w unpack with sum(x^2)!
            mova2d_chunks(n_rows, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

            TTI_SFPMOV(0u, 9u, 6u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            const uint32_t n_it = n_rows >> 2;
            if (n_it > 0u) {
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_REPLAY(0u, 4u, 1u, 1u);
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 2u);
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                for (uint32_t k = 1u; k < n_it; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(0u, 4u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }
        } else if (mode == 3u) {
            // mode == 3u: Fused R_new = RNE_BF16(src0 + src2) in Dst[0..n_rows-1] + sum(R_new^2) in ONE pass!
            mova2d_chunks(n_rows, 0u);
            mova2d_chunks(n_rows, 192u);

            TTI_SFPMOV(0u, 9u, 6u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            const uint32_t n_it = n_rows >> 2;
            if (n_it > 0u) {
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                TTI_REPLAY(0u, 12u, 1u, 1u);
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 2u);
                TTI_SFPLOAD(2u, 3u, 0u, 192u);
                TTI_SFPLOAD(3u, 3u, 0u, 194u);
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(1u, 3u, 0u, 2u);
                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                for (uint32_t k = 1u; k < n_it; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(0u, 12u, 0u, 0u);
                }
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            }
            // Done reading Dst[192..383] — release TRISC0 to unpack FP32 norm_w into Dst[192..383] while TRISC2 packs!
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        } else if (mode == 4u || mode == 6u) {
            // mode == 4u: Fused 4-chip BF16 AR Sum -> RNE_BF16(u) -> RNE_BF16(R + u) + sum(R_new^2) in ONE launch!
            // mode == 6u: Fused 4-chip BF16 AR Sum -> RNE_BF16(u) -> out1 + sum(u^2) + RMSNorm(u) in ONE launch!
            if (n_rows == 192u) {
                TTI_SFPMOV(0u, 9u, 6u, 2u);
                TTI_SFPMOV(0u, 9u, 7u, 2u);
                for (uint32_t c0 = 0u; c0 < 192u; c0 += 64u) {
                    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
                    mova2d_64_nostall(c0);   // ch0[c0..c0+63]
                    mova2d_64_nostall(192u); // ch1
                    mova2d_64_nostall(256u); // ch2
                    mova2d_64_nostall(320u); // ch3
                    if (mode == 4u) {
                        mova2d_64_nostall(384u); // R (src0)
                    }
                    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    if (mode == 4u) {
                        TTI_REPLAY(0u, 26u, 1u, 1u);
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, c0 + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, c0 + 2u));
                        TTI_SFPLOAD(2u, 3u, 0u, 192u);
                        TTI_SFPLOAD(3u, 3u, 0u, 194u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        TTI_SFPLOAD(2u, 3u, 0u, 256u);
                        TTI_SFPLOAD(3u, 3u, 0u, 258u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        TTI_SFPLOAD(2u, 3u, 0u, 320u);
                        TTI_SFPLOAD(3u, 3u, 0u, 322u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                        TTI_SFPLOAD(2u, 3u, 0u, 384u);
                        TTI_SFPLOAD(3u, 3u, 0u, 386u);
                        TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
                        TTI_SFPADD(10u, 3u, 1u, 1u, 0u);
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 0u));
                        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, c0 + 2u));
                        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                        TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                        for (uint32_t k = 1u; k < 16u; ++k) {
                            TTI_INCRWC(0u, 4u, 0u, 0u);
                            TTI_REPLAY(0u, 26u, 0u, 0u);
                        }
                    } else {
                        TTI_REPLAY(0u, 20u, 1u, 1u);
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, c0 + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, c0 + 2u));
                        TTI_SFPLOAD(2u, 3u, 0u, 192u);
                        TTI_SFPLOAD(3u, 3u, 0u, 194u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        TTI_SFPLOAD(2u, 3u, 0u, 256u);
                        TTI_SFPLOAD(3u, 3u, 0u, 258u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        TTI_SFPLOAD(2u, 3u, 0u, 320u);
                        TTI_SFPLOAD(3u, 3u, 0u, 322u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, c0 + 0u));
                        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, c0 + 2u));
                        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                        TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                        for (uint32_t k = 1u; k < 16u; ++k) {
                            TTI_INCRWC(0u, 4u, 0u, 0u);
                            TTI_REPLAY(0u, 20u, 0u, 0u);
                        }
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                }
            } else {
                mova2d_chunks(n_rows, 0u); // ch0
                if (mode == 6u) {
                    TTI_SFPMOV(0u, 9u, 6u, 2u);
                    TTI_SFPMOV(0u, 9u, 7u, 2u);
                }
                for (uint32_t w = 1u; w < 4u; ++w) {
                    mova2d_chunks(n_rows, 192u); // ch_w
                    const bool last = (w == 3u);
                    for (uint32_t r = 0u; r < n_rows; r += 4u) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r + 2u));
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        if (last) {
                            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                            TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
                            if (mode == 6u) {
                                TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                                TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                            }
                        } else {
                            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
                        }
                    }
                }
                if (mode == 4u) {
                    mova2d_chunks(n_rows, 192u); // R (src0)
                    TTI_SFPMOV(0u, 9u, 6u, 2u);
                    TTI_SFPMOV(0u, 9u, 7u, 2u);
                    for (uint32_t r = 0u; r < n_rows; r += 4u) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r + 2u));
                        TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
                        TTI_SFPADD(10u, 3u, 1u, 1u, 0u);
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
                        TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                        TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                    }
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        } else {
            // mode == 5u: Fused 4-chip FP32 AR Sum + RNE_BF16 round-trip + sum(x^2) + Latent RMSNorm!
            if (n_rows == 48u) {
                // 1-shot Dst[0..191] (4 chips) + Dst[192..239] (norm_w) already unpacked! ZERO intermediate handshakes!
                need_wait_norm_w = false;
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
            } else {
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
                TTI_SFPMOV(0u, 9u, 6u, 2u);
                TTI_SFPMOV(0u, 9u, 7u, 2u);
                for (uint32_t w = 1u; w < 4u; ++w) {
                    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
                    tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
                    tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
                    const bool last = (w == 3u);
                    for (uint32_t r = 0u; r < n_rows; r += 4u) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r + 2u));
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        if (last) {
                            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                            TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
                            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                            TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
                        } else {
                            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
                        }
                    }
                }
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            }
        }
        sfpu_reduce_l67_to_l0();
        sfpu_load_imm32(4u, p0); // inv_dim
        sfpu_load_imm32(3u, p1); // eps
        TTI_SFPMAD(0u, 4u, 3u, 0u, 0u);
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 400u));
        // Post NC_SEM_FILLED IMMEDIATELY so TRISC2 packs aux_l1 (Dst[400]) + R_new (Dst[0..191]) IN PARALLEL with
        // TRISC0 unpacking norm_w into disjoint Dst[192..383] (and with CPU fast_rsqrt)!
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));

        tensix_instruction(TT_OP_SEMWAIT(STALL_THCON | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        wait_tensix(WAIT_SFPU);
        FENCE();
        const float var_eps = *(const volatile float *)aux_l1;
        const float ir = nc_math::fast_rsqrt(var_eps);
        sfpu_load_imm32(5u, nc_math::f2u(ir));

        if (mode == 3u || mode == 4u || mode == 6u) {
            // Wait for TRISC2 to finish packing R_new from Dst[0..191] (overlapped with fast_rsqrt + norm_w unpack!).
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
        if (need_wait_norm_w) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        }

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
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// 35: SFPU_AR_SUM - TRISC1
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_ar_sum_trisc1() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == 1u) {
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 192u) {
            const uint32_t nr = (n_rows - r0 < 192u) ? (n_rows - r0) : 192u;
            if (r0 > 0u) {
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            }
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
            for (uint32_t w = 1u; w < 4u; ++w) {
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
                for (uint32_t r = 0u; r < nr; r += 4u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r + 2u));
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        }
    } else if (mode >= 3u) {
        const uint32_t k_cnt = d.count;
        const auto *w_arr = (const volatile uint32_t *)d.aux_l1;
        const bool to_bf16 = (mode == 4u);
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        if (n_rows == 16u && k_cnt <= 24u) {
            // Register-resident L6/L7 accumulation across all k_cnt partials in Dst[0 .. k_cnt*16-1] (ZERO Dst spills!)
            for (uint32_t r = 0u; r < 16u; r += 4u) {
                sfpu_load_imm32(5u, w_arr[0]);
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
                TTI_SFPMUL(0u, 5u, 9u, 6u, 0u);
                TTI_SFPMUL(1u, 5u, 9u, 7u, 0u);
                for (uint32_t w = 1u; w < k_cnt; ++w) {
                    sfpu_load_imm32(5u, w_arr[w]);
                    const uint32_t base = (w << 4) + r;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + 2u));
                    TTI_SFPMAD(0u, 5u, 6u, 6u, 0u);
                    TTI_SFPMAD(1u, 5u, 7u, 7u, 0u);
                }
                if (to_bf16) {
                    TTI_SFP_STOCH_RND(0u, 0u, 6u, 6u, 6u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 7u, 7u, 7u, 1u);
                }
                tensix_instruction(TT_OP_SFPSTORE(6u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(7u, 3u, 0u, r + 2u));
            }
        } else {
            sfpu_load_imm32(5u, w_arr[0]);
            for (uint32_t r = 0u; r < n_rows; r += 4u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
                if (to_bf16 && k_cnt == 1u) {
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                }
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
            }
            for (uint32_t w = 1u; w < k_cnt; ++w) {
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_EMPTY, 1u));
                tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
                sfpu_load_imm32(5u, w_arr[w]);
                const bool last_bf16 = to_bf16 && (w + 1u == k_cnt);
                for (uint32_t r = 0u; r < n_rows; r += 4u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r + 2u));
                    TTI_SFPMAD(2u, 5u, 0u, 0u, 0u);
                    TTI_SFPMAD(3u, 5u, 1u, 1u, 0u);
                    if (last_bf16) {
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    }
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r + 2u));
                }
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
    } else {
        const uint32_t n_way = (mode == 2u) ? 2u : 4u;
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 192u) {
            const uint32_t nr = (n_rows - r0 < 192u) ? (n_rows - r0) : 192u;
            if (r0 > 0u) {
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            }
            mova2d_chunks(nr, 0u);
            for (uint32_t w = 1u; w < n_way; ++w) {
                mova2d_chunks(nr, 192u);
                const bool last = (w + 1u == n_way);
                const uint32_t n_it = nr >> 2;
                if (n_it > 0u) {
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
                    if (last) {
                        TTI_REPLAY(0u, 10u, 1u, 1u);
                        TTI_SFPLOAD(0u, 3u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 2u);
                        TTI_SFPLOAD(2u, 3u, 0u, 192u);
                        TTI_SFPLOAD(3u, 3u, 0u, 194u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                        TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPSTORE(1u, 3u, 0u, 2u);
                        for (uint32_t k = 1u; k < n_it; ++k) {
                            TTI_INCRWC(0u, 4u, 0u, 0u);
                            TTI_REPLAY(0u, 10u, 0u, 0u);
                        }
                    } else {
                        TTI_REPLAY(0u, 8u, 1u, 1u);
                        TTI_SFPLOAD(0u, 3u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 2u);
                        TTI_SFPLOAD(2u, 3u, 0u, 192u);
                        TTI_SFPLOAD(3u, 3u, 0u, 194u);
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                        TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPSTORE(1u, 3u, 0u, 2u);
                        for (uint32_t k = 1u; k < n_it; ++k) {
                            TTI_INCRWC(0u, 4u, 0u, 0u);
                            TTI_REPLAY(0u, 8u, 0u, 0u);
                        }
                    }
                    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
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
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t out_df = bf16_out ? bf16 : fp32;
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (out_df << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(70u, bf16_out ? 0x00000551u : 0x00000001u);
    wrcfg_reg(68u, 0u);
    wrcfg_reg(71u, 0u);
    wrcfg_reg(12u, (bf16_out ? 32u : 64u) << 16);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

static inline void pack_1row(uint32_t dst_row, uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
}

static inline void pack_n_blocks(uint32_t dst_row, uint32_t n_blocks, uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    for (uint32_t b = 0u; b + 1u < n_blocks; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

// Pack `n_rows` BF16 rows (any even count >= 2: multiple-of-4 blocks + optional 2 trailing single-row PACRs).
static inline void pack_rows_bf16(uint32_t dst_row, uint32_t n_rows, uint32_t out_l1) {
    const uint32_t nb = n_rows >> 2;
    if (nb > 0u) {
        pack_n_blocks(dst_row, nb, out_l1);
    }
    const uint32_t done_r = nb << 2;
    for (uint32_t r = done_r; r < n_rows; ++r) {
        pack_1row(dst_row + r, out_l1 + r * 32u);
    }
}

// 30: SFPU_WIDE_READ - TRISC2
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_wide_read_trisc2() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t out0 = d.out0_l1;
    const uint32_t out1 = d.out1_l1;
    const uint32_t aux_l1 = d.aux_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    if (mode == 0u) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_set_fmt(false);
        pack_1row(400u, aux_l1);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

        pack_set_fmt(true);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_rows_bf16(0u, n_rows, out0);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        pack_set_fmt(false);
    } else if (mode == 1u) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_set_fmt(true);
        pack_rows_bf16(0u, n_rows, out0);
        pack_set_fmt(false);
        pack_n_blocks(192u, (n_rows + 3u) >> 2, out1);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    } else if (mode == 3u) {
        const uint32_t stride0 = d.stride0;
        const uint32_t n_aux_blks = stride0 >> 2;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_set_fmt(true);
        pack_n_blocks(0u, n_rows >> 2, out0);
        pack_set_fmt(false);
        pack_n_blocks(320u, n_aux_blks, aux_l1);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    } else if (mode == 4u) {
        pack_set_fmt(false);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_n_blocks(192u, 1u, aux_l1);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_n_blocks(200u, 1u, out0);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    } else {
        // mode == 2u / 5u: pack normalized BF16 rows -> out0
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_set_fmt(true);
        pack_rows_bf16(0u, n_rows, out0);
        wait_tensix(WAIT_PACK);
        pack_set_fmt(false);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }
    wait_tensix(WAIT_PACK);
}

// 31: SFPU_WIDE_WRITE - TRISC2
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_wide_write_trisc2() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t outs[3] = {d.src1_l1, d.src2_l1, d.src3_l1};
    const uint32_t out0 = d.out0_l1;
    const uint32_t aux_l1 = d.aux_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    if (mode == 0u) {
        pack_set_fmt(true);
        for (uint32_t s = 0u; s < 3u; ++s) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            pack_rows_bf16(192u, n_rows, outs[s]);
            wait_tensix(WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }
        pack_set_fmt(false);
        wait_tensix(WAIT_PACK);
        return;
    }

    if (mode == 1u || mode == 2u) {
        // mode == 1u / 2u: 96-core dim-sharded fused pack (mix + 3 updated streams + FP32 sum_sq in ONE handshake!)
        const uint32_t n_aux_blks = d.stride0 >> 2;
        const uint32_t nb = n_rows >> 2;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_set_fmt(true);
        pack_n_blocks(0u, nb, out0);
        pack_n_blocks(128u, nb, outs[0]);
        pack_n_blocks(192u, nb, outs[1]);
        pack_n_blocks(256u, nb, outs[2]);
        pack_set_fmt(false);
        pack_n_blocks(320u, n_aux_blks, aux_l1);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        return;
    }

    // mode == 3u / 4u: 1-core full-row (n_rows == 192) fused [4-chip AR +] WW + next WR + RMSNorm!
    pack_set_fmt(true);
    for (uint32_t c0 = 0u; c0 < 192u; c0 += 64u) {
        const uint32_t off = c0 << 5;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_n_blocks(256u, 16u, outs[0] + off);
        pack_n_blocks(320u, 16u, outs[1] + off);
        pack_n_blocks(384u, 16u, outs[2] + off);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        if (c0 < 128u) {
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }
    }
    // Release TRISC0 to unpack norm_w into Dst[192..383] while packing var_eps from Dst[448] -> aux_l1!
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    pack_set_fmt(false);
    pack_1row(448u, aux_l1);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

    pack_set_fmt(true);
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    pack_n_blocks(0u, 48u, out0);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    pack_set_fmt(false);
    wait_tensix(WAIT_PACK);
}

// 32: SFPU_RELU2_BLK - TRISC2
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_relu2_blk_trisc2() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t n_rows = d.n_rows;
    const uint32_t out0 = d.out0_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    pack_set_fmt(true);
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    pack_n_blocks(0u, n_rows >> 2, out0);
    wait_tensix(WAIT_PACK);
    pack_set_fmt(false);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    wait_tensix(WAIT_PACK);
}

// 33: SFPU_MOE_ROUTER - TRISC2
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_moe_router_trisc2() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t n_rows = d.n_rows;
    const uint32_t out0 = d.out0_l1;
    const uint32_t out1 = d.out1_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    pack_set_fmt(false);
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
    tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
    pack_n_blocks(0u, n_rows >> 2, out0);
    pack_n_blocks(192u, n_rows >> 2, out1);
    wait_tensix(WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    wait_tensix(WAIT_PACK);
}

// 34: SFPU_REDUCE_NORM - TRISC2
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_reduce_norm_trisc2() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t out0 = d.out0_l1;
    const uint32_t stride0 = d.stride0;
    const uint32_t stride1 = d.stride1;
    const uint32_t aux_l1 = d.aux_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    if (mode == 0u) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_set_fmt(false);
        pack_n_blocks(0u, n_rows >> 2, out0);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    } else {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_set_fmt(false);
        pack_1row(400u, aux_l1);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        const bool pack_rnew = (mode == 3u || mode == 4u || mode == 6u);
        if (pack_rnew) {
            pack_set_fmt(true);
            pack_n_blocks(0u, n_rows >> 2, d.out1_l1);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }

        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        if (!pack_rnew) {
            pack_set_fmt(true);
        }
        pack_n_blocks(stride0, stride1 >> 2, out0);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        pack_set_fmt(false);
    }
    wait_tensix(WAIT_PACK);
}

// 35: SFPU_AR_SUM - TRISC2
[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_ar_sum_trisc2() {
    volatile NcVecOpDesc &d = vec_desc();
    const uint32_t seq = d.op;
    const uint32_t mode = d.mode;
    const uint32_t n_rows = d.n_rows;
    const uint32_t out0 = d.out0_l1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    const bool bf16_out = (mode != 1u && mode != 3u);
    const uint32_t row_b = bf16_out ? 32u : 64u;
    pack_set_fmt(bf16_out);
    for (uint32_t r0 = 0u; r0 < n_rows; r0 += 192u) {
        const uint32_t nr = (n_rows - r0 < 192u) ? (n_rows - r0) : 192u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
        pack_n_blocks(0u, nr >> 2, out0 + r0 * row_b);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }
    if (bf16_out) {
        pack_set_fmt(false);
    }
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace nc_vec_trisc
