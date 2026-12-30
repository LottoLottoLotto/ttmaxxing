// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Prefill-only Track B mixer 3-TRISC kernels for NemoChonk-Nano Stage 5B overlay_prefill.
// Included ONLY by src/trisc_nc_pf.cpp and src/nc_pf_ops.h (NEVER by worker_nc_dec* or any
// frozen decode / ERISC translation unit).
//
// Descriptor L1 address: NC_PF_MIXER_OP_ADDR = 0x03AE00u (256 B, disjoint from NC_PF_OP_ADDR
// = 0x03A700u, NC_PROF_ADDR = 0x03A800u, and NC_DEC_SYNC_GO_ADDR = 0x03B000u).
//
// Opcodes (50..59 reserved for Track B; 40..49 reserved for Track A):
//   50. NC_PF_TRISC_GDP_WY_P1     : Zero-DRAM-spill WY-GDP Phase 1 (B=16, L=48, SFPU exp, Hybrid Block Inv, HiFi2 BF16)
//   51. NC_PF_TRISC_GDP_WY_P2     : 96-core WY-GDP Phase 2 (dv_s=4, resident FP32 S[4,128], HiFi2 BF16 L1-to-L1)
//   52. NC_PF_TRISC_DSA_IDX_BMM   : LoFi 1-phase DSA Indexer (up to 16 queries, SrcA reuse, bmax+bmin / scores)
//   53. NC_PF_TRISC_DSA_MQA_FAST  : HiFi2 2-phase Sparse MQA (dead-row-group skip, BF16 P, resident Dst Acc)
//   54. NC_PF_TRISC_DSA_BFP8_PACK : Hardware RNE PACR BFP8 16-tok KV+Idx block packer (40 faces -> 10,880 B)
#pragma once

#include <stdint.h>

#include "nc_fw_common.h"

static constexpr uint32_t NC_PF_MIXER_OP_ADDR = 0x03AE00u;

static constexpr uint32_t NC_PF_TRISC_GDP_WY_P1 = 50u;
static constexpr uint32_t NC_PF_TRISC_GDP_WY_P2 = 51u;
static constexpr uint32_t NC_PF_TRISC_DSA_IDX_BMM = 52u;
static constexpr uint32_t NC_PF_TRISC_DSA_MQA_FAST = 53u;
static constexpr uint32_t NC_PF_TRISC_DSA_BFP8_PACK = 54u;
// --- S5B_V2_PREFILL ---
static constexpr uint32_t NC_PF_TRISC_DSA_IDX_BMM_64 = 75u;
static constexpr uint32_t NC_PF_TRISC_DSA_MQA_G16 = 76u;
// --- /S5B_V2_PREFILL ---

struct NcPfMixerDesc {
    uint32_t op;            // 0x00: sequence number
    uint32_t mode;          // 0x04: kernel-specific mode / flags
    uint32_t p0;            // 0x08
    uint32_t p1;            // 0x0C
    uint32_t p2;            // 0x10
    uint32_t p3;            // 0x14
    uint32_t addr0;         // 0x18
    uint32_t addr1;         // 0x1C
    uint32_t addr2;         // 0x20
    uint32_t addr3;         // 0x24
    uint32_t addr4;         // 0x28
    uint32_t addr5;         // 0x2C
    uint32_t sem_init_done; // 0x30: written by TRISC0 after SEMINIT
    uint32_t w_ready;       // 0x34: BRISC -> TRISC0/1 producer counter
    uint32_t w_free;        // 0x38: TRISC0 -> BRISC consumer counter
    uint32_t out_ready;     // 0x3C: TRISC2 -> BRISC output ready counter
    uint32_t slot_flags[4]; // 0x40..0x4C: per-ring-slot flags (4 slots)
    uint32_t slot_aux[4];   // 0x50..0x5C: per-ring-slot aux
    uint32_t reserved[8];   // 0x60..0x7F (128 B total)
};
static_assert(sizeof(NcPfMixerDesc) == 128u);

namespace nc_pf_mixer {

// Full FP32->TF32 WY-GDP chunk bundle (72,960 B = 0x11D00, 256B-aligned, 100% L1-to-L1, ZERO DRAM spill!):
//   Shared prefix [0..0x0ED00) = 60,672 B (4 x <=16 KiB packets) multicast on NOC0;
//   Per-sl4 slice U^T[sl4] (768 B = 0x300) pulled directly over NOC1 (CMD_BUF 0 only) into compact 0x0F000 ring!
constexpr uint32_t kW2WyWOff = 0x00000u;        // W[3 rb][8 cb][16x16] FP32 (24,576 B)
constexpr uint32_t kW2WyQscOff = 0x06000u;      // Q_sc[8 cb][16x16] FP32 (8,192 B, contiguous after W for 32-tile Step A!)
constexpr uint32_t kW2WyKendOff = 0x08000u;     // K_end[3 rb][8 cb][16x16] FP32 (24,576 B, 24 contiguous tiles for Step C2!)
constexpr uint32_t kW2WyMOff = 0x0E000u;        // M[3 cb][16x16] FP32 (3,072 B)
constexpr uint32_t kW2WyMetaOff = 0x0EC00u;     // exp(G_end)[16] FP32 (64 B) + 192 B pad = 256 B
constexpr uint32_t kW2WySharedBytes = 0x0ED00u; // 60,672 B shared prefix (W + Q_sc + K_end + M + Meta)
constexpr uint32_t kW2WyUTOff = 0x0ED00u;       // U^T[16 sl4][3 nb][4x16] FP32 (12,288 B, 768 B/sl4)
constexpr uint32_t kW2WyBundleBytes = 0x11D00u; // 72,960 B total Phase 1 output (compact P2 ring stride = 0x0F000!)

// WY-GDP Phase 1 BRISC->TRISC scalar input block (5,120 B = 0x1400, ZERO BRISC fast_exp or soft-float mul!):
constexpr uint32_t kW2InDGOff = 0x0000u;       // dG_tok[16][16] FP32 (1,024 B)
constexpr uint32_t kW2InGAuxOff = 0x0400u;     // g_aux[4][16] FP32: r0=G_tok, r1=G_end-G_tok, r2=G_end (256 B)
constexpr uint32_t kW2InBetaTileOff = 0x0500u; // beta_tile[3 rb][4][16] FP32 (768 B, cols = beta48[rb*16+col])
constexpr uint32_t kW2InBetaRowOff = 0x0800u;  // beta_row[3 rb][16][16] FP32 (3,072 B, row r = beta48[rb*16+r])
constexpr uint32_t kW2InTotalBytes = 0x1400u;

// WY-GDP Phase 1 local scratch workspace (106,240 B = 0x19F00, NEVER sent over NoC!):
// ALL intermediates stay in FULL FP32 -> 10-bit TF32 HiFi4 FPU (8x precision vs BF16, ZERO intermediate BF16 roundings)!
constexpr uint32_t kW2WsETokOff = 0x00000u;    // E_tok[16][16] FP32 (1,024 B)
constexpr uint32_t kW2WsExpAuxOff = 0x00400u;  // exp_aux[4][16] FP32 (256 B)
constexpr uint32_t kW2WsKOff = 0x00500u;       // K[3 rb][8 cb][16x16] FP32 (24,576 B)
constexpr uint32_t kW2WsQOff = 0x06500u;       // Q[1 rb][8 cb][16x16] FP32 (8,192 B, contiguous after K)
constexpr uint32_t kW2WsKscOff = 0x08500u;     // K_sc[3 rb][8 cb][16x16] FP32 (24,576 B)
constexpr uint32_t kW2WsVscTOff = 0x0E500u;    // V_sc^T[8 sl8][3 rb][8x16] FP32 (12,288 B)
constexpr uint32_t kW2WsEMulOff = 0x11500u;    // e_a[6][16x16] + e_m[3][16x16] FP32 (9,216 B)
constexpr uint32_t kW2WsADiagOff = 0x13900u;   // Schur tiles [3 d][D2,B2,B4,B8][16x16] FP32 (12,288 B)
constexpr uint32_t kW2WsAOffOff = 0x16900u;    // A10, A20, A21 [3][16x16] FP32 (3,072 B)
constexpr uint32_t kW2WsTOff = 0x17500u;       // T[6]: 0:T00, 1:T11, 2:T22, 3:T10, 4:T21, 5:T20 FP32 (6,144 B)
constexpr uint32_t kW2WsTmpOff = 0x18D00u;     // tmp[2][16x16] FP32 (2,048 B: tmp0=+0, tmp1=+1024)
constexpr uint32_t kW2WsI16Off = 0x19500u;     // 5 constant BF16 Schur masks (2,560 B, init once)
constexpr uint32_t kW2WsTotalBytes = 0x19F00u;

// Initialize 5 constant BF16 16x16 Schur masks (2,560 B) at l_ws + kW2WsI16Off ONCE per layer:
//   [0]=mask_D2_neg (-1 at (2k+1,2k)), [1]=I_16, [2]=mask_B2, [3]=mask_B4, [4]=mask_B8.
static inline void fill_wy_schur_masks(uint16_t *dst) {
    for (uint32_t i = 0u; i < 5u * 256u; ++i) {
        dst[i] = 0u;
    }
    for (uint32_t r = 0u; r < 16u; ++r) {
        dst[256u + r * 16u + r] = 0x3F80u;
        for (uint32_t c = 0u; c < r; ++c) {
            if ((r >> 1) == (c >> 1)) {
                dst[0u + r * 16u + c] = 0xBF80u;
            } else if ((r >> 2) == (c >> 2)) {
                dst[512u + r * 16u + c] = 0x3F80u;
            } else if ((r >> 3) == (c >> 3)) {
                dst[768u + r * 16u + c] = 0x3F80u;
            } else {
                dst[1024u + r * 16u + c] = 0x3F80u;
            }
        }
    }
}

// Lower-triangular T[rb][k] slot index in kW2WsTOff (k <= rb):
// 0:T00, 1:T11, 2:T22, 3:T10, 4:T21, 5:T20.
static constexpr uint8_t kW2TIdx[3][3] = {
    {0u, 0u, 0u},
    {3u, 1u, 0u},
    {5u, 4u, 2u},
};

#if defined(NC_TRISC_IDX)

static inline volatile NcPfMixerDesc &mixer_desc() {
    return *(volatile NcPfMixerDesc *)NC_PF_MIXER_OP_ADDR;
}

static inline void set_dma_reg(uint32_t value) {
    constexpr uint32_t kGpr = (NC_TRISC_IDX == 0) ? 4u : ((NC_TRISC_IDX == 1) ? 5u : 6u);
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, kGpr * 2u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, kGpr * 2u + 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    constexpr uint32_t kGpr = (NC_TRISC_IDX == 0) ? 4u : ((NC_TRISC_IDX == 1) ? 5u : 6u);
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(kGpr, 0u, uint32_t(base)));
}

static inline void wrcfg_reg(uint32_t reg, uint32_t val) {
    constexpr uint32_t kGpr = (NC_TRISC_IDX == 0) ? 4u : ((NC_TRISC_IDX == 1) ? 5u : 6u);
    set_dma_reg(val);
    tensix_instruction(TT_OP_WRCFG(kGpr, 0u, reg));
}

static inline void wait_tensix(uint32_t wait_mask) {
    constexpr uint32_t kDoneGpr = (NC_TRISC_IDX == 0) ? 60u : ((NC_TRISC_IDX == 1) ? 61u : 62u);
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + kDoneGpr * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, kDoneGpr * 2u));
    while (!*done) {
    }
}

#if NC_TRISC_IDX == 0

static inline void sem_take_unp(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

static inline void mixer_unp_reset_adc() {
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void mixer_sem_init(uint32_t empty_init) {
    tensix_instruction(TT_OP_SEMINIT(15u, empty_init, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_PHASE_A_DONE));
}

// Shared Unpack0 (SrcA) + Unpack1 (SrcB) configuration core for mixer & DSA kernels.
[[gnu::noinline, gnu::optimize("Os")]] static void mixer_unpack_ab_cfg_core(uint32_t in0, uint32_t src0,
                                                                            uint32_t faces0, bool transpose0,
                                                                            uint32_t in1, uint32_t src1,
                                                                            uint32_t x_stride1, uint32_t out_df) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    wrcfg_reg(1u, (src0 << 17) | (src1 << 21) | (out_df << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (16u << 16) | 0x10u | in0);
    wrcfg_reg(65u, (faces0 << 16) | 16u);
    wrcfg_reg(72u, transpose0 ? (src0 | (1u << 8)) : src0);
    wrcfg_reg(73u, 0x03u);
    wrcfg_reg(86u, (16u << 16) | 16u);
    wrcfg_reg(112u, (x_stride1 << 16) | 0x10u | in1);
    wrcfg_reg(120u, src1);
    wrcfg_reg(121u, 0x03u);
    TTI_SETC16(5u, 4u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    mixer_unp_reset_adc();
}

// Configure Unpack0 (SrcA) + Unpack1 (SrcB) for BF16/TF32 FPU MVMUL.
// out_bf16 selects shared CFG_REG[1] out_df (true = BF16 pack, false = FP32 pack).
// a_tf32 / b_tf32 select FP32-in-L1 -> 10-bit TF32 in SrcA / SrcB (8x precision vs BF16!).

static inline void mixer_set_bases_ab(uint32_t a_addr, uint32_t b_addr) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    set_base_pipelined(L1Base::Unpack0, a_addr);
    set_base_pipelined(L1Base::Unpack1, b_addr);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

// Configure Unpack0 (SrcA) + Unpack1 (SrcB) for BF16/TF32 FPU MVMUL.
// out_bf16 selects shared CFG_REG[1] out_df (true = BF16 pack, false = FP32 pack).
// a_tf32 / b_tf32 select FP32-in-L1 -> 10-bit TF32 in SrcA / SrcB (8x precision vs BF16!).
[[gnu::noinline, gnu::optimize("Os")]] static void unpack_cfg_bf16_mat(uint32_t faces0, bool transpose0,
                                                                       uint32_t x_stride1 = 512u, bool out_bf16 = true,
                                                                       bool a_tf32 = false, bool b_tf32 = false) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t tf32 = uint32_t(DataFormat::TF32);
    const uint32_t in0 = a_tf32 ? fp32 : bf16;
    const uint32_t src0 = a_tf32 ? tf32 : bf16;
    const uint32_t in1 = b_tf32 ? fp32 : bf16;
    const uint32_t src1 = b_tf32 ? tf32 : bf16;
    const uint32_t out_df = out_bf16 ? bf16 : fp32;
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    wrcfg_reg(1u, (src0 << 17) | (src1 << 21) | (out_df << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (16u << 16) | 0x10u | in0);
    wrcfg_reg(65u, (faces0 << 16) | 16u);
    wrcfg_reg(72u, transpose0 ? (src0 | (1u << 8)) : src0);
    wrcfg_reg(73u, 0x03u);
    wrcfg_reg(86u, (16u << 16) | 16u);
    wrcfg_reg(112u, (x_stride1 << 16) | 0x10u | in1);
    wrcfg_reg(120u, src1);
    wrcfg_reg(121u, 0x03u);
    TTI_SETC16(5u, 4u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

// Ultra-fast scalar-register expansion of ONE tile (idx=0..5 -> e_a, idx=6..8 -> e_m)
// of E_tok[16,16] -> e_mul[9][16,16]. ZERO stack arrays, ZERO inner-loop mod-3 branches!
[[gnu::noinline, gnu::optimize("O2")]] static void expand_etok_tile(uint32_t etok_l1, uint32_t emul_l1, uint32_t idx) {
    const auto *et = (const uint32_t *)(uintptr_t)etok_l1;
    uint32_t *tile = (uint32_t *)(uintptr_t)(emul_l1 + idx * 1024u);
    auto write_row = [](uint32_t *tr, uint32_t cb, uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3, uint32_t e4,
                        uint32_t e5) {
        if (cb == 0u) {
            tr[0] = e0;
            tr[1] = e0;
            tr[2] = e0;
            tr[3] = e1;
            tr[4] = e1;
            tr[5] = e1;
            tr[6] = e2;
            tr[7] = e2;
            tr[8] = e2;
            tr[9] = e3;
            tr[10] = e3;
            tr[11] = e3;
            tr[12] = e4;
            tr[13] = e4;
            tr[14] = e4;
            tr[15] = e5;
        } else if (cb == 1u) {
            tr[0] = e0;
            tr[1] = e0;
            tr[2] = e1;
            tr[3] = e1;
            tr[4] = e1;
            tr[5] = e2;
            tr[6] = e2;
            tr[7] = e2;
            tr[8] = e3;
            tr[9] = e3;
            tr[10] = e3;
            tr[11] = e4;
            tr[12] = e4;
            tr[13] = e4;
            tr[14] = e5;
            tr[15] = e5;
        } else {
            tr[0] = e0;
            tr[1] = e1;
            tr[2] = e1;
            tr[3] = e1;
            tr[4] = e2;
            tr[5] = e2;
            tr[6] = e2;
            tr[7] = e3;
            tr[8] = e3;
            tr[9] = e3;
            tr[10] = e4;
            tr[11] = e4;
            tr[12] = e4;
            tr[13] = e5;
            tr[14] = e5;
            tr[15] = e5;
        }
    };
    if (idx >= 6u) {
        const uint32_t cb = idx - 6u;
        const uint32_t j0 = cb * 16u;
        const uint32_t tj0 = (cb == 0u) ? 0u : ((cb == 1u) ? 5u : 10u);
        const uint32_t t_nz = tj0;
        for (uint32_t t = 0u; t < t_nz; ++t) {
            volatile uint32_t *tr = tile + t * 16u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                tr[c] = 0u;
            }
        }
        for (uint32_t t = t_nz; t < 16u; ++t) {
            const uint32_t *er = et + t * 16u + tj0;
            const uint32_t e0 = er[0];
            const uint32_t e1 = (tj0 + 1u < 16u) ? er[1] : 0u;
            const uint32_t e2 = (tj0 + 2u < 16u) ? er[2] : 0u;
            const uint32_t e3 = (tj0 + 3u < 16u) ? er[3] : 0u;
            const uint32_t e4 = (tj0 + 4u < 16u) ? er[4] : 0u;
            const uint32_t e5 = (tj0 + 5u < 16u) ? er[5] : 0u;
            uint32_t *tr = tile + t * 16u;
            write_row(tr, cb, e0, e1, e2, e3, e4, e5);
            const uint32_t jmax = 3u * t + 2u;
            if (jmax + 1u < j0 + 16u) {
                volatile uint32_t *vz = tr;
                for (uint32_t c = jmax + 1u - j0; c < 16u; ++c) {
                    vz[c] = 0u;
                }
            }
        }
        return;
    }
    static constexpr uint8_t kRb[6] = {0u, 1u, 1u, 2u, 2u, 2u};
    static constexpr uint8_t kCb[6] = {0u, 0u, 1u, 0u, 1u, 2u};
    const uint32_t rb = kRb[idx];
    const uint32_t cb = kCb[idx];
    const bool is_diag = (rb == cb);
    uint32_t ti = (rb == 0u) ? 0u : ((rb == 1u) ? 5u : 10u);
    uint32_t isub = rb;
    const uint32_t tj0 = (cb == 0u) ? 0u : ((cb == 1u) ? 5u : 10u);
    uint32_t e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u, e4 = 0u, e5 = 0u;
    for (uint32_t r = 0u; r < 16u; ++r) {
        if (r == 0u || isub == 0u) {
            const uint32_t *er = et + ti * 16u + tj0;
            e0 = er[0];
            e1 = (tj0 + 1u < 16u) ? er[1] : 0u;
            e2 = (tj0 + 2u < 16u) ? er[2] : 0u;
            e3 = (tj0 + 3u < 16u) ? er[3] : 0u;
            e4 = (tj0 + 4u < 16u) ? er[4] : 0u;
            e5 = (tj0 + 5u < 16u) ? er[5] : 0u;
        }
        uint32_t *tr = tile + r * 16u;
        write_row(tr, cb, e0, e1, e2, e3, e4, e5);
        if (is_diag) {
            volatile uint32_t *vz = tr;
            for (uint32_t c = r; c < 16u; ++c) {
                vz[c] = 0u;
            }
        }
        if (++isub == 3u) {
            isub = 0u;
            ++ti;
        }
    }
}

// Fast 1x1 pair unpack when SETADCXX(1) & SETADCXX(2) are already programmed once before the loop.
// BitMask=11 (0b1011) resets Ch0_X/Ch0_Y/Ch1_Y to 0 while PRESERVING Ch1_X (x_end2)!
[[gnu::noinline, gnu::optimize("O2")]] static void unpack_1x1_pair_fast(uint32_t a_addr, uint32_t b_addr) {
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
    set_base_pipelined(L1Base::Unpack0, a_addr);
    set_base_pipelined(L1Base::Unpack1, b_addr);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 11u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

// ============================================================================
// 50. Zero-DRAM-Spill WY-GDP Phase 1 (B=16, L=48, FP32->TF32 HiFi4) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_wy_p1_trisc0() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t nt = d.p0;
    const uint32_t l_qk = d.addr0;
    const uint32_t l_vtiles = d.addr1;
    const uint32_t l_in = d.addr2;
    const uint32_t l_bundle = d.addr3;
    const uint32_t l_ws = d.addr4;
    (void)l_bundle;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    // Stage 0: Unpack dG_tok[16,16] + g_aux[4,16] (5 FP32 blocks) -> Dst[0..19] for SFPU exp_neg!
    nc_gdp_trisc::unpack0_cfg_f32_direct(false);
    nc_gdp_trisc::unpack0_f32_to_dst(l_in + kW2InDGOff, 5u, 0u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    sem_take_unp(NC_SEM_EMPTY);

    // Stage 1: Stream Q (v=0) and K_rb0..K_rb2 (v=1..3) directly into HW double-buffered SrcA (ZERO inter-v stalls!)
    const uint32_t s_tot = nt * 3u;
    nc_gdp_trisc::unpack0_cfg_bf16_srca(false);
    for (uint32_t v = 0u; v < 4u; ++v) {
        uint32_t nr = nt;
        if (v > 0u) {
            const uint32_t s0 = (v - 1u) * 16u;
            nr = (s_tot > s0) ? ((s_tot - s0 < 16u) ? (s_tot - s0) : 16u) : 0u;
        }
        if (nr > 0u) {
            const uint32_t qk_rows = nr * 4u;
            const uint32_t vbase = l_qk + v * 4096u;
            nc_gdp_trisc::unpack0_bf16_chunks_fast(vbase, qk_rows);
            nc_gdp_trisc::unpack0_bf16_chunks_fast(vbase + 2048u, qk_rows);
        }
        if (v == 0u) {
            wait_tensix(WAIT_UNPACK0);
            FENCE();
            expand_etok_tile(l_ws + kW2WsETokOff, l_ws + kW2WsEMulOff, 0u);
        } else if (v == 1u) {
            expand_etok_tile(l_ws + kW2WsETokOff, l_ws + kW2WsEMulOff, 1u);
            expand_etok_tile(l_ws + kW2WsETokOff, l_ws + kW2WsEMulOff, 2u);
        } else if (v == 2u) {
            expand_etok_tile(l_ws + kW2WsETokOff, l_ws + kW2WsEMulOff, 3u);
            expand_etok_tile(l_ws + kW2WsETokOff, l_ws + kW2WsEMulOff, 4u);
        } else {
            expand_etok_tile(l_ws + kW2WsETokOff, l_ws + kW2WsEMulOff, 5u);
            FENCE();
        }
    }

    // Stage 2: beta_tile[3][4x16] FP32 -> Dst[64..75], then stream all 4 hardware-transposed V tiles into SrcA!
    sem_take_unp(NC_SEM_EMPTY);
    nc_gdp_trisc::unpack0_cfg_f32_direct(false);
    nc_gdp_trisc::unpack0_f32_to_dst(l_in + kW2InBetaTileOff, 3u, 64u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

    unpack_cfg_bf16_mat(3u, true, 512u, false);
    TTI_SETADCXX(1u, 767u, 0u);
    for (uint32_t cb_v = 0u; cb_v < 4u; ++cb_v) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        set_base_pipelined(L1Base::Unpack0, l_vtiles + cb_v * 1536u);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 11u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        if (cb_v < 3u) {
            expand_etok_tile(l_ws + kW2WsETokOff, l_ws + kW2WsEMulOff, 6u + cb_v);
            if (cb_v == 2u) {
                FENCE();
            }
        }
    }

    // Stage 3: Load 5 Schur masks -> Dst[128..207], then preload ALL 9 e_mul (Dst[320..463]) + ALL 3 beta_row
    // (Dst[464..511]) ONCE, configure unpack_cfg_bf16_mat ONCE, and stream all 9 [K; Q] @ K^T back-to-back!
    sem_take_unp(NC_SEM_EMPTY);
    nc_gdp_trisc::unpack0_cfg_bf16_srca(false);
    nc_gdp_trisc::unpack0_bf16_chunks_fast(l_ws + kW2WsI16Off, 80u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
    sem_take_unp(NC_SEM_EMPTY);

    nc_gdp_trisc::unpack0_cfg_f32_direct(false);
    nc_gdp_trisc::unpack0_f32_to_dst(l_ws + kW2WsEMulOff, 36u, 320u);
    nc_gdp_trisc::unpack0_f32_to_dst(l_in + kW2InBetaRowOff, 12u, 464u);
    unpack_cfg_bf16_mat(8u, true, 1024u, false, true, true);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 1023u, 0u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0 | WAIT_UNPACK1);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));

    for (uint32_t rb = 0u; rb < 4u; ++rb) {
        const uint32_t nb_end = (rb < 3u) ? (rb + 1u) : 3u;
        const uint32_t b_base = l_ws + kW2WsKOff + rb * 8192u; // rb=3 lands directly on kW2WsQOff (FP32)!
        for (uint32_t nb = 0u; nb < nb_end; ++nb) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            set_base_pipelined(L1Base::Unpack0, l_ws + kW2WsKOff + nb * 8192u);
            set_base_pipelined(L1Base::Unpack1, b_base);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 11u);
            TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t q = 0u; q < 2u; ++q) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
    }

    // Stage 4a: 3-way batched Block Schur FP32->TF32 HiFi4 inverse (lv=0..2 outer -> 6 handoffs instead of 18!).
    // Reuses dead kW2WsEMulOff (9,216 B): tmp0[0..2] @ +0..3072, tmp1[0..2] @ +3072..6144!
    sem_take_unp(NC_SEM_EMPTY);
    unpack_cfg_bf16_mat(1u, false, 1024u, false, true, true);
    TTI_SETADCXX(1u, 255u, 0u);
    TTI_SETADCXX(2u, 255u, 0u);
    const uint32_t tmp0_base = l_ws + kW2WsEMulOff;
    const uint32_t tmp1_base = l_ws + kW2WsEMulOff + 3072u;
    for (uint32_t lv = 0u; lv < 3u; ++lv) {
        if (lv > 0u) {
            sem_take_unp(NC_SEM_EMPTY);
        }
        // Sub-step A: batch all 3 d_idx = 0..2: tmp0[d] = -(b_in[d] @ d_in[d])
        for (uint32_t d_idx = 0u; d_idx < 3u; ++d_idx) {
            const uint32_t sb = l_ws + kW2WsADiagOff + d_idx * 4096u;
            const uint32_t d_in = (lv == 0u) ? sb : (tmp1_base + d_idx * 1024u);
            const uint32_t b_in = sb + (lv + 1u) * 1024u;
            unpack_1x1_pair_fast(d_in, b_in);
        }

        // Sub-step B: batch all 3 d_idx = 0..2: d_out[d] = d_in[d] + d_in[d] @ tmp0[d]
        sem_take_unp(NC_SEM_EMPTY);
        for (uint32_t d_idx = 0u; d_idx < 3u; ++d_idx) {
            const uint32_t sb = l_ws + kW2WsADiagOff + d_idx * 4096u;
            const uint32_t d_in = (lv == 0u) ? sb : (tmp1_base + d_idx * 1024u);
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            set_base_pipelined(L1Base::Unpack0, d_in);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 11u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            unpack_1x1_pair_fast(tmp0_base + d_idx * 1024u, d_in);
        }
    }

    // Stage 4b: 2-way batched Schur complement (4 handoffs instead of 6!) -> FP32 T10, T21, T20!
    sem_take_unp(NC_SEM_EMPTY);
    const uint32_t a10 = l_ws + kW2WsAOffOff + 0u * 1024u;
    const uint32_t a20 = l_ws + kW2WsAOffOff + 1u * 1024u;
    const uint32_t a21 = l_ws + kW2WsAOffOff + 2u * 1024u;
    const uint32_t t00 = l_ws + kW2WsTOff + 0u * 1024u;
    const uint32_t t11 = l_ws + kW2WsTOff + 1u * 1024u;
    const uint32_t t22 = l_ws + kW2WsTOff + 2u * 1024u;
    const uint32_t t10 = l_ws + kW2WsTOff + 3u * 1024u;
    // Batch 0: tmp0[0] = A10 @ T00, tmp0[1] = A21 @ T11
    unpack_1x1_pair_fast(t00, a10);
    unpack_1x1_pair_fast(t11, a21);
    // Batch 1: T10 = -(T11 @ tmp0[0]), T21 = -(T22 @ tmp0[1])
    sem_take_unp(NC_SEM_EMPTY);
    unpack_1x1_pair_fast(tmp0_base, t11);
    unpack_1x1_pair_fast(tmp0_base + 1024u, t22);
    // Batch 2: tmp0[0] = A20 @ T00 + A21 @ T10 (2 K-steps!)
    sem_take_unp(NC_SEM_EMPTY);
    unpack_1x1_pair_fast(t00, a20);
    unpack_1x1_pair_fast(t10, a21);
    // Batch 3: T20 = -(T22 @ tmp0[0])
    sem_take_unp(NC_SEM_EMPTY);
    unpack_1x1_pair_fast(tmp0_base, t22);

    // Stage 5: Stream ALL 6 W = T @ K_sc blocks back-to-back (double-buffered Dst[0..63] / Dst[256..319]!)
    sem_take_unp(NC_SEM_EMPTY);
    unpack_cfg_bf16_mat(4u, false, 1024u, false, true, true);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, 255u, 0u);
    for (uint32_t rb = 0u; rb < 3u; ++rb) {
        for (uint32_t nq = 0u; nq < 2u; ++nq) {
            for (uint32_t k = 0u; k <= rb; ++k) {
                unpack_1x1_pair_fast(l_ws + kW2WsKscOff + (k * 8u + nq * 4u) * 1024u,
                                     l_ws + kW2WsTOff + uint32_t(kW2TIdx[rb][k]) * 1024u);
            }
        }
    }

    // Stage 6: Stream ALL 8 x 6 U^T = V_sc^T @ T^T pairs back-to-back (double-buffered Dst[0..23] / Dst[256..279]!)
    sem_take_unp(NC_SEM_EMPTY);
    unpack_cfg_bf16_mat(1u, true, 512u, false, true, true);
    TTI_SETADCXX(1u, 255u, 0u);
    TTI_SETADCXX(2u, 127u, 0u);
    for (uint32_t sl8 = 0u; sl8 < 8u; ++sl8) {
        const uint32_t v_addr = l_ws + kW2WsVscTOff + sl8 * 1536u;
        for (uint32_t nb = 0u; nb < 3u; ++nb) {
            for (uint32_t k = 0u; k <= nb; ++k) {
                unpack_1x1_pair_fast(l_ws + kW2WsTOff + uint32_t(kW2TIdx[nb][k]) * 1024u, v_addr + k * 512u);
            }
        }
    }

    // Wait for TRISC2 Stage 6 pack complete before restoring default CFG_REG[1]!
    sem_take_unp(NC_SEM_EMPTY);
    nc_gdp_trisc::unpack_cleanup();
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
}

// ============================================================================
// 51. 96-Core WY-GDP Phase 2 (dv_s=4, Resident FP32 S[4,128], HiFi4 TF32) - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_wy_p2_trisc0() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t sl4 = d.p1;
    const uint32_t in_stride = d.p2;
    const uint32_t ring_mask = d.p3;
    const uint32_t l_st_fp32 = d.addr0;
    const uint32_t l_in_ring = d.addr1;
    const uint32_t l_st_bf16 = d.addr3;
    const uint32_t l_delta = d.addr4;
    const uint32_t l_self_bundle = d.addr5;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);

    // Unpack initial FP32 S_s[8 cb][8][16] (rows 4..7 zeroed by BRISC) into resident Dst[256..319].
    nc_gdp_trisc::unpack0_cfg_f32_direct(false);
    nc_gdp_trisc::unpack0_f32_to_dst(l_st_fp32, 16u, 256u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    // Configure Unpack0 (FP32->TF32) + Unpack1 (FP32->TF32, 10-bit!) + CFG_REG[1] (FP32 pack) ONCE for ENTIRE loop!
    unpack_cfg_bf16_mat(8u, true, 512u, false, true, true);
    const uint32_t tf32 = uint32_t(DataFormat::TF32);
    (void)l_st_bf16;

    d.sem_init_done = seq;
    FENCE();

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        while (d.w_ready <= wi) {
            FENCE();
        }
        const uint32_t sbase =
            (l_self_bundle != 0u && wi == sl4) ? l_self_bundle : (l_in_ring + (wi & ring_mask) * in_stride);

        // Unpack U_s^T [3 nb x 4 rows x 16 cols] FP32->TF32 (12 rows = 768 B) -> SrcA[0..11].
        // Runs concurrently while TRISC2 packs previous chunk's S_s -> l_st_fp32!
        const uint32_t ut_l1 = (l_self_bundle != 0u && wi == sl4)
                                   ? (l_self_bundle + kW2WyUTOff + sl4 * 768u)
                                   : ((d.mode & 1u) ? (sbase + kW2WyUTOff) : (sbase + kW2WyUTOff + sl4 * 768u));
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        wrcfg_reg(65u, (1u << 16) | 16u);
        wrcfg_reg(72u, tf32);
        set_base_pipelined(L1Base::Unpack0, ut_l1);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 191u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_STALLWAIT(1u | STALL_SYNC | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY)); // Release TRISC1 to MOVA2D U_s^T + ZEROACC(0..4)!

        // Step A: S_s (FP32->TF32) @ [W^T (3 nb), Q_sc^T (1 nb)] (32 contiguous FP32 tiles -> ZERO Unpack0 stalls!)
        // Issue nb=0,q=0 UNPACR(0) (W[0][0..3]) BEFORE NC_SEM_BLK_FREE so it overlaps with TRISC2 S_s pack!
        wrcfg_reg(65u, (32u << 16) | 16u);
        wrcfg_reg(72u, tf32 | (1u << 8));
        set_base_pipelined(L1Base::Unpack0, sbase + kW2WyWOff);
        set_base_pipelined(L1Base::Unpack1, l_st_fp32);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        TTI_SETADCXX(2u, 511u, 0u);
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            if (nb > 0u) {
                TTI_STALLWAIT(1u, WAIT_UNPACK1);
                TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
                TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
                TTI_SETADCXX(2u, 511u, 0u);
            }
            for (uint32_t q = 0u; q < 2u; ++q) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                if (nb == 0u && q == 0u && wi > 0u) {
                    sem_take_unp(NC_SEM_BLK_FREE);
                }
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }

        // Step C1: Delta^T (FP32->TF32) @ M^T (FP32->TF32) ([4/8, 48] @ [48, 16], 3 K-tiles, transpose=1 ALREADY set!)
        // Issue M^T UNPACR(0) BEFORE NC_SEM_P_PACKED so it overlaps with Step B + Delta^T pack!
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        wrcfg_reg(65u, (3u << 16) | 16u);
        set_base_pipelined(L1Base::Unpack0, sbase + kW2WyMOff);
        set_base_pipelined(L1Base::Unpack1, l_delta);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 767u, 0u);
        TTI_SETADCXX(2u, 383u, 0u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        sem_take_unp(NC_SEM_P_PACKED);
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

        // Step C2: S_s += Delta^T (FP32->TF32) @ K_end (24 contiguous FP32 tiles -> ZERO Unpack0 stalls!)
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        wrcfg_reg(65u, (24u << 16) | 16u);
        wrcfg_reg(72u, tf32);
        set_base_pipelined(L1Base::Unpack0, sbase + kW2WyKendOff);
        set_base_pipelined(L1Base::Unpack1, l_delta);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        TTI_SETADCXX(2u, 127u, 0u);
        for (uint32_t k = 0u; k < 3u; ++k) {
            if (k > 0u) {
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
                set_base_pipelined(L1Base::Unpack1, l_delta + k * 512u);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
                TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
                TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
                TTI_SETADCXX(2u, 127u, 0u);
            }
            for (uint32_t nq = 0u; nq < 2u; ++nq) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        d.w_free = wi + 1u;
        FENCE();
    }

    nc_gdp_trisc::unpack_cleanup();
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
}

#ifdef NC_PF_ENABLE_DSA_FAST
// ============================================================================
// 52. LoFi 1-Phase DSA Indexer (up to 16 queries, bmax+bmin / scores) - TRISC0
// ============================================================================
// d.mode: bit0=ring_mode (0: contiguous array, 1: 4-slot BRISC ring),
//         bits1..2=pack_mode (0: bmm only, 1: scores only, 2: both),
//         bit3=mixed_fmt (0: all BFP8, 1: per-block is_bf16).
// d.p0 = num_blks, d.p1 = n_grp (1..12), d.p2 = ring_stride, d.p3 = out_stride (scores)
// d.addr0 = q_l1, d.addr1 = ring_base, d.addr2 = out_l1, d.addr4 = aux_l1 (w_idx), d.addr5 = fmt_arr
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_bmm_trisc0() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    if (num_blks == 0u) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
    const uint32_t mode = d.mode;
    const bool ring_mode = (mode & 1u) != 0u;
    const bool mixed = (mode & 8u) != 0u;
    const uint32_t n_grp = d.p1;
    const uint32_t ring_stride = d.p2;
    const uint32_t q_l1 = d.addr0;
    const uint32_t ring_base = d.addr1;
    const auto *is_bf16_arr = (const uint8_t *)(uintptr_t)d.addr5;

    tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));

    nc_dsa_trisc::unpack0_cfg_f32_direct();
    // Stride-16 Dst placement: w_idx[g] at Dst[192 + g*16 + 0..7], matching scores[g] at Dst[0 + g*16 + 0..15]!
    for (uint32_t g = 0u; g < n_grp; ++g) {
        nc_dsa_trisc::unpack0_f32_to_dst(d.addr4 + g * 512u, 2u, 192u + g * 16u);
    }
    wait_tensix(WAIT_UNPACK0);

    nc_dsa_trisc::unpack1_cfg_bf16();
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(2u, 511u, 0u);
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
    set_base_pipelined(L1Base::Unpack1, q_l1);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;

    uint32_t cur_fmt = 2u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        if (ring_mode) {
            while (d.w_ready <= s) {
                FENCE();
            }
        }
        const uint32_t slot = ring_mode ? (s & 3u) : s;
        const uint32_t is_bf16 =
            mixed ? (ring_mode ? (d.slot_flags[slot] & 1u) : (uint32_t(is_bf16_arr[s]) & 1u)) : 0u;
        if (is_bf16 != cur_fmt) {
            const uint32_t df = is_bf16 ? uint32_t(DataFormat::BF16) : uint32_t(DataFormat::BFP8);
            nc_dsa_trisc::unpack0_cfg_mat(df, 8u, true);
            cur_fmt = is_bf16;
        }
        const uint32_t k_addr = ring_base + slot * ring_stride;
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        set_base_pipelined(L1Base::Unpack0, k_addr);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t q = 0u; q < 2u; ++q) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            for (uint32_t g = 0u; g < n_grp; ++g) {
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
        if (ring_mode) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
            d.w_free = s + 1u;
            FENCE();
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

// ============================================================================
// 53. HiFi2 2-Phase Sparse MQA (dead-rg skip, BF16 P, resident Dst Acc) - TRISC0
// ============================================================================
// d.mode: bit0=normalize_bf16 (1: on-device SFPU Acc/l -> BF16, 0: FP32 Acc + l)
// d.p0 = num_blks, d.p1 = n_grp (1..2), d.p2 = ring_stride, d.p3 = mask_off
// d.addr0 = q_l1, d.addr1 = ring_base, d.addr2 = out_l1, d.addr3 = aux_l1 (m, l, scale), d.addr4 = p_l1
// d.slot_flags[slot]: bit0=is_bf16, bit1=has_mask, bits2..3=rg_mask (0 -> all active, else bit g = grp g active)
// d.mode: bit0=norm_bf16, bit1=load_state(addr3), bit2=save_state(addr2), bit3=batch_mode(addr5), bits4..5=init_seen
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_fast_trisc0() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    const uint32_t mode = d.mode;
    const uint32_t norm_bf16 = mode & 1u;
    const uint32_t load_state = mode & 2u;
    const uint32_t batch_mode = mode & 8u;
    if (num_blks == 0u && !(load_state && norm_bf16)) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
    const uint32_t n_grp = d.p1;
    const uint32_t q_l1 = d.addr0;
    const uint32_t ring_base = d.addr1;
    const uint32_t ring_stride = d.p2;
    const uint32_t mask_off = d.p3;
    const uint32_t p_l1 = d.addr4;
    const auto *batch_info = (const uint32_t *)(uintptr_t)d.addr5;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_PHASE_A_DONE));

    if (load_state != 0u) {
        const uint32_t st_l1 = d.addr3;
        nc_dsa_trisc::unpack0_cfg_f32_direct();
        nc_dsa_trisc::unpack0_f32_to_dst(st_l1, n_grp * 32u, 256u);
        nc_dsa_trisc::unpack0_f32_to_dst(st_l1 + n_grp * 8192u, n_grp * 2u, 0u);
        nc_dsa_trisc::unpack0_f32_to_dst(st_l1 + n_grp * 8192u + n_grp * 512u, n_grp * 2u, 64u);
    }
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    FENCE();

    d.sem_init_done = seq;
    FENCE();

    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t tf32 = uint32_t(DataFormat::TF32);
    wrcfg_reg(121u, 0x03u);
    uint32_t unp0_mat_df = 0xFFFFFFFFu;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        if (s > 0u) {
            sem_take_unp(NC_SEM_BLK_FREE);
        }
        uint32_t flags, slot_base, mask_addr;
        if (batch_mode != 0u) {
            const uint32_t info = batch_info[s];
            flags = info & 0xFFu;
            slot_base = ring_base + ((info >> 8) & 0xFFu) * ring_stride;
            mask_addr = mask_off + ((info >> 16) & 0xFFu) * 1024u;
        } else {
            while (d.w_ready <= s) {
                FENCE();
            }
            const uint32_t slot = s & 3u;
            flags = d.slot_flags[slot];
            slot_base = ring_base + slot * ring_stride;
            mask_addr = slot_base + mask_off;
        }
        const uint32_t is_bf16 = flags & 1u;
        const uint32_t has_mask = flags & 2u;
        const uint32_t raw_rg = (flags >> 2) & 3u;
        const uint32_t rg_mask = (raw_rg != 0u) ? raw_rg : ((n_grp == 2u) ? 3u : 1u);

        if (has_mask) {
            nc_dsa_trisc::unpack0_cfg_f32_direct();
            nc_dsa_trisc::unpack0_f32_to_dst(mask_addr, n_grp * 2u, 128u);
            unp0_mat_df = 0xFFFFFFFFu;
        }

        // Phase A: Q @ K^T (HiFi4, out_df = FP32 for exact FP32->TF32 P!)
        const uint32_t kv_df = is_bf16 ? bf16 : uint32_t(DataFormat::BFP8);
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        wrcfg_reg(1u, (kv_df << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
        if (unp0_mat_df != kv_df) {
            wrcfg_reg(18u, 1u);
            wrcfg_reg(64u, (16u << 16) | 0x10u | kv_df);
            wrcfg_reg(65u, (16u << 16) | 16u);
            wrcfg_reg(73u, 0x03u);
            wrcfg_reg(86u, (16u << 16) | 16u);
            TTI_SETC16(5u, 4u);
            unp0_mat_df = kv_df;
        }
        wrcfg_reg(72u, kv_df | (1u << 8));
        wrcfg_reg(112u, (512u << 16) | 0x10u | bf16);
        wrcfg_reg(120u, bf16);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        TTI_SETADCXX(2u, 511u, 0u);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

        for (uint32_t g = 0u; g < n_grp; ++g) {
            if ((rg_mask & (1u << g)) == 0u) {
                continue;
            }
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            set_base_pipelined(L1Base::Unpack0, slot_base);
            set_base_pipelined(L1Base::Unpack1, q_l1 + g * 4096u);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t q = 0u; q < 4u; ++q) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }

        // Wait for TRISC1 Phase A FPU done, then pre-configure Phase C + pre-unpack V quad 0
        // completely hidden behind TRISC1 Phase B softmax & TRISC2 FP32 P packing!
        sem_take_unp(NC_SEM_PHASE_A_DONE);
        const uint32_t v_addr = slot_base + (is_bf16 ? 8192u : 4352u);
        const uint32_t p_src = (rg_mask == 2u) ? (p_l1 + 512u) : p_l1;
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        wrcfg_reg(1u, (kv_df << 17) | (tf32 << 21) | (fp32 << 25) | (1u << 29));
        wrcfg_reg(72u, kv_df); // transpose = 0
        wrcfg_reg(112u, (512u << 16) | 0x10u | fp32);
        wrcfg_reg(120u, tf32);
        set_base_pipelined(L1Base::Unpack0, v_addr);
        set_base_pipelined(L1Base::Unpack1, p_src);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        if (rg_mask == 3u) {
            TTI_SETADCXX(2u, 255u, 0u); // 16x16 = 256 FP32->TF32 elems (g=0 in rows 0..7, g=1 in rows 8..15)!
        } else {
            TTI_SETADCXX(2u, 127u, 0u); // 8x16 = 128 FP32->TF32 elems!
        }
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);

        sem_take_unp(NC_SEM_P_PACKED);
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        for (uint32_t q = 1u; q < 4u; ++q) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        if (batch_mode == 0u) {
            d.w_free = s + 1u;
            FENCE();
        }
    }

    // Wait for TRISC1/2 to finish last Phase C before cleanup & final output pack!
    if (num_blks > 0u) {
        sem_take_unp(NC_SEM_BLK_FREE);
    }
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
}

// ============================================================================
// 54. Hardware RNE PACR BFP8 16-Tok KV+Idx Block Packer (40 faces) - TRISC0
// ============================================================================
// d.addr0 = src_faces_l1: K[16 faces] (8,192 B) + V[16 faces] (8,192 B) + K_idx[8 faces] (4,096 B) BF16
// d.addr1 = dst_bfp8_l1 : K BFP8 (4,352 B) + V BFP8 (4,352 B) + K_idx BFP8 (2,176 B) = 10,880 B
[[gnu::noinline, gnu::optimize("Os")]] static void unpack0_bf16_chunks_local(uint32_t l1_addr, uint32_t total_rows) {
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_bfp8_pack_trisc0() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t src_l1 = d.addr0;

    tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    nc_gdp_trisc::unpack0_cfg_bf16_srca(false); // out_df = FP32 in CFG_REG[1] for PACR 0x061u!
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    // Section 0: K (16 faces = 256 rows = 8,192 B)
    unpack0_bf16_chunks_local(src_l1 + 0u, 256u);
    wait_tensix(WAIT_UNPACK0);
    // Section 1: V (16 faces = 256 rows = 8,192 B)
    unpack0_bf16_chunks_local(src_l1 + 8192u, 256u);
    wait_tensix(WAIT_UNPACK0);
    // Section 2: K_idx (8 faces = 128 rows = 4,096 B)
    unpack0_bf16_chunks_local(src_l1 + 16384u, 128u);
    wait_tensix(WAIT_UNPACK0);

    nc_gdp_trisc::unpack_cleanup();
}

// ============================================================================
// 71. Batched 2-Slot Ring REPLAY DSA LayerNorm(3072) + w_proj[4, 3072] - TRISC0
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_pf_dsa_ln_wproj_trisc0() {
    volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
    const uint32_t seq = d.op;
    const uint32_t n_tok = d.num_blks;
    if (n_tok == 0u) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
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

    for (uint32_t k = 0u; k < n_tok; ++k) {
        if (k > 0u) {
            sem_take_unp(NC_SEM_BLK_FREE);
        }
        while (d.w_ready <= k) {
            FENCE();
        }
        nc_dsa_trisc::unpack0_bf16_chunks_to_srca(ln_x_l1 + (k & 1u) * 0x1800u, 192u);
        for (uint32_t h = 0u; h < 4u; ++h) {
            sem_take_unp(NC_SEM_BLK_FREE);
            nc_dsa_trisc::unpack0_bf16_chunks_to_srca(ln_wp_l1 + h * 6144u, 192u);
        }
        for (uint32_t r0 = 0u; r0 < 192u; r0 += 96u) {
            sem_take_unp(NC_SEM_BLK_FREE);
            nc_dsa_trisc::unpack0_cfg_f32_direct();
            nc_dsa_trisc::unpack0_f32_to_dst(ln_w_l1 + r0 * 64u, 24u, 192u + r0);
            nc_dsa_trisc::unpack0_f32_to_dst(ln_b_l1 + r0 * 64u, 24u, 288u + r0);
            wait_tensix(WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        }
    }

    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

// ============================================================================
// 75. Zero-STALLWAIT Batched LoFi DSA Indexer (B_k=4/3, n_grp<=8) - TRISC0
// ============================================================================
// Uses nc_dsa_trisc::unpack0_cfg_f32_direct / unpack0_f32_to_dst
// (GPR 0, 100% disjoint from TRISC1 kGpr=5 & TRISC2 kGpr=6!).
[[gnu::noinline, gnu::optimize("Os")]] static void dsa_unp0_load_f32_post(uint32_t addr, uint32_t blocks,
                                                                          uint32_t dst_row, uint32_t sem) {
    if (addr != 0u) {
        nc_dsa_trisc::unpack0_f32_to_dst(addr, blocks, dst_row);
        wait_tensix(WAIT_UNPACK0);
    }
    tensix_instruction(TT_OP_SEMPOST(sem));
}

[[gnu::noinline, gnu::optimize("Os")]] static void dsa_unpack_ab_cfg(uint32_t k_df, uint32_t k_faces, bool trans0,
                                                                     uint32_t in1_df, uint32_t srcb_df,
                                                                     uint32_t out_df, uint32_t n_grp,
                                                                     uint32_t unp0_xend, uint32_t n_grp_stride = 0u) {
    const uint32_t stride_grp = (n_grp_stride != 0u) ? n_grp_stride : n_grp;
    mixer_unpack_ab_cfg_core(k_df, k_df, k_faces, trans0, in1_df, srcb_df, stride_grp * 128u, out_df);
    tensix_instruction(TT_OP_SETADCXX(1u, unp0_xend, 0u));
    tensix_instruction(TT_OP_SETADCXX(2u, n_grp * 128u - 1u, 0u));
}

[[gnu::noinline, gnu::optimize("Os")]] static void dsa_unpack_qk_outer_cfg(uint32_t k_df, uint32_t k_faces,
                                                                           uint32_t n_grp, uint32_t q_l1,
                                                                           uint32_t n_grp_stride = 0u) {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    dsa_unpack_ab_cfg(k_df, k_faces, true, bf16, bf16, fp32, n_grp, 255u, n_grp_stride);
    set_base_pipelined(L1Base::Unpack1, q_l1);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

[[gnu::noinline, gnu::optimize("Os")]] static void dsa_unp0_stream_sbuf(uint32_t s_base, uint32_t blk_bytes,
                                                                        uint32_t cur_n, uint32_t n_blocks,
                                                                        uint32_t dst_base, uint32_t post_sem) {
    // s_base..s_base+cur_n*blk_bytes is contiguous (blk_bytes == n_blocks*256 B) -> single contiguous unpack!
    (void)blk_bytes;
    nc_dsa_trisc::unpack0_f32_to_dst(s_base, cur_n * n_blocks, dst_base);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(post_sem));
}

// Stream cur_bk (<=4) K strips x k_faces into SrcA[0,16,32,48] in parallel with 1x Q unpack into SrcB!
// Preloads strip L1 bases into unused Tensix GPR 8..11 ONCE before k-loop (0 SETDMAREG & 1 SETADC Z per k!).
// CH1_Y stride per 16 SrcA rows is 16 for BFP8 (1 B/elem -> 256 B) and 32 for BF16 (2 B/elem -> 512 B)!
[[gnu::noinline, gnu::optimize("O2")]] static void dsa_unpack_qk_batch(uint32_t k_addr0, uint32_t k_stride,
                                                                       uint32_t cur_bk, uint32_t k_faces,
                                                                       bool is_bf16 = false) {
    auto emit_u0 = [](uint32_t op) { *(volatile uint32_t *)TENSIX_INST_BASE = op; };
    const uint32_t y1 = is_bf16 ? 32u : 16u;
    const uint32_t y2 = is_bf16 ? 64u : 32u;
    const uint32_t y3 = is_bf16 ? 96u : 48u;
    for (uint32_t j = 0u; j < cur_bk; ++j) {
        const uint32_t bj = ((k_addr0 + j * k_stride) >> 4) - 1u;
        const uint32_t r16 = (8u + j) * 2u;
        emit_u0(TT_OP_SETDMAREG(0u, bj & 0xFFFFu, 0u, r16));
        emit_u0(TT_OP_SETDMAREG(0u, bj >> 16, 0u, r16 + 1u));
    }
    if (cur_bk == 4u) {
        for (uint32_t k = 0u; k < k_faces; ++k) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
            emit_u0(TT_OP_SETADC(1u, 0u, 2u, k));
            TTI_SETADC(1u, 1u, 1u, 0u);
            emit_u0(TT_OP_SETADC(2u, 0u, 1u, k));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0));
            emit_u0(TT_OP_SETADC(1u, 1u, 1u, y1));
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
            emit_u0(TT_OP_SETADC(1u, 1u, 1u, y2));
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            TTI_WRCFG(11u, 0u, uint32_t(L1Base::Unpack0));
            emit_u0(TT_OP_SETADC(1u, 1u, 1u, y3));
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        return;
    }
    if (cur_bk == 3u) {
        for (uint32_t k = 0u; k < k_faces; ++k) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
            emit_u0(TT_OP_SETADC(1u, 0u, 2u, k));
            TTI_SETADC(1u, 1u, 1u, 0u);
            emit_u0(TT_OP_SETADC(2u, 0u, 1u, k));
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0));
            emit_u0(TT_OP_SETADC(1u, 1u, 1u, y1));
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
            emit_u0(TT_OP_SETADC(1u, 1u, 1u, y2));
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        return;
    }
    for (uint32_t k = 0u; k < k_faces; ++k) {
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
        emit_u0(TT_OP_SETADC(1u, 0u, 2u, k));
        TTI_SETADC(1u, 1u, 1u, 0u);
        emit_u0(TT_OP_SETADC(2u, 0u, 1u, k));
        emit_u0(TT_OP_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, (cur_bk == 1u) ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 1u));
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        if (cur_bk == 2u) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0));
            emit_u0(TT_OP_SETADC(1u, 1u, 1u, y1));
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_bmm_64_trisc0() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    if (num_blks == 0u) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
    const uint32_t n_grp = d.p1;
    const uint32_t n_packs = (n_grp + 1u) >> 1;
    const uint32_t k_stride = d.p2;
    const uint32_t q_l1 = d.addr0;
    const uint32_t k_base = d.addr1;
    const uint32_t B_k = (n_grp <= 7u) ? 4u : 3u;

    mixer_sem_init(2u);

    // Load packed W_75 (n_packs * 2 blocks <= 10) into Dst[224..255] (packs 0..3) & Dst[480..487] (pack 4)!
    nc_dsa_trisc::unpack0_cfg_f32_direct();
    const uint32_t n_wblk = n_packs * 2u;
    const uint32_t n_wlo = (n_wblk <= 8u) ? n_wblk : 8u;
    nc_dsa_trisc::unpack0_f32_to_dst(d.addr4, n_wlo, 224u);
    if (n_wblk > 8u) {
        nc_dsa_trisc::unpack0_f32_to_dst(d.addr4 + 8u * 256u, n_wblk - 8u, 480u);
    }
    wait_tensix(WAIT_UNPACK0);

    const uint32_t unp1_grp = (n_grp <= 8u) ? n_grp : 8u;
    dsa_unpack_qk_outer_cfg(uint32_t(DataFormat::BFP8), 8u, unp1_grp, q_l1, n_grp);
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    auto emit_u0 = [](uint32_t op) { *(volatile uint32_t *)TENSIX_INST_BASE = op; };
    if (n_grp == 9u) {
        // Preload Chunk 0 (g=0..7) & Chunk 1 (g=8) Unpack1 L1 bases into GPR 12 & 13!
        const uint32_t qb0 = (q_l1 >> 4) - 1u;
        const uint32_t qb1 = ((q_l1 + 2048u) >> 4) - 1u;
        emit_u0(TT_OP_SETDMAREG(0u, qb0 & 0xFFFFu, 0u, 24u));
        emit_u0(TT_OP_SETDMAREG(0u, qb0 >> 16, 0u, 25u));
        emit_u0(TT_OP_SETDMAREG(0u, qb1 & 0xFFFFu, 0u, 26u));
        emit_u0(TT_OP_SETDMAREG(0u, qb1 >> 16, 0u, 27u));
    }

    d.sem_init_done = seq;
    FENCE();

    if ((d.mode & 128u) != 0u) {
        // Multi-chunk streaming mode (n_grp <= 8, chunk_blks multiple of B_k): ONE launch serves all chunks!
        const uint32_t k_bufs[2] = {d.addr1, d.addr3};
        const uint32_t chunk_blks = d.p3 >> 16;
        uint32_t ci = 0u;
        for (uint32_t off = 0u; off < num_blks; off += chunk_blks, ++ci) {
            while (d.w_ready <= ci) {
                FENCE();
            }
            FENCE();
            const uint32_t cnt = (num_blks - off < chunk_blks) ? (num_blks - off) : chunk_blks;
            const uint32_t kb = k_bufs[ci & 1u];
            for (uint32_t b = 0u; b < cnt; b += B_k) {
                const uint32_t cur_bk = (cnt - b < B_k) ? (cnt - b) : B_k;
                dsa_unpack_qk_batch(kb + b * k_stride, k_stride, cur_bk, 8u);
            }
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
            FENCE();
            d.w_free = ci + 1u;
            FENCE();
        }
    } else if (n_grp <= 8u) {
        for (uint32_t b = 0u; b < num_blks; b += B_k) {
            const uint32_t cur_bk = (num_blks - b < B_k) ? (num_blks - b) : B_k;
            dsa_unpack_qk_batch(k_base + b * k_stride, k_stride, cur_bk, 8u);
        }
    } else {
        // n_grp == 9 (T=17..18, B_k=3): unpack K into SrcA ONCE, then 2 SrcB chunks (g=0..7, g=8)!
        for (uint32_t b = 0u; b < num_blks; b += 3u) {
            const uint32_t cur_bk = (num_blks - b < 3u) ? (num_blks - b) : 3u;
            for (uint32_t j = 0u; j < cur_bk; ++j) {
                const uint32_t bj = ((k_base + (b + j) * k_stride) >> 4) - 1u;
                const uint32_t r16 = (8u + j) * 2u;
                emit_u0(TT_OP_SETDMAREG(0u, bj & 0xFFFFu, 0u, r16));
                emit_u0(TT_OP_SETDMAREG(0u, bj >> 16, 0u, r16 + 1u));
            }
            for (uint32_t k = 0u; k < 8u; ++k) {
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                TTI_WRCFG(12u, 0u, uint32_t(L1Base::Unpack1));
                TTI_SETADCXX(2u, 1023u, 0u);
                emit_u0(TT_OP_SETADC(1u, 0u, 2u, k));
                TTI_SETADC(1u, 1u, 1u, 0u);
                emit_u0(TT_OP_SETADC(2u, 0u, 1u, k));
                emit_u0(TT_OP_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, (cur_bk == 1u) ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 1u));
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

                for (uint32_t j = 1u; j < cur_bk; ++j) {
                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    emit_u0(TT_OP_WRCFG(8u + j, 0u, uint32_t(L1Base::Unpack0)));
                    emit_u0(TT_OP_SETADC(1u, 1u, 1u, j * 16u));
                    TTI_NOP;
                    TTI_NOP;
                    emit_u0(TT_OP_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, (j + 1u == cur_bk) ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 1u));
                }

                // Chunk 1 (g=8, 8 rows = 128 BF16) into other SrcB bank while SrcA stays live!
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
                TTI_WRCFG(13u, 0u, uint32_t(L1Base::Unpack1));
                TTI_SETADCXX(2u, 127u, 0u);
                emit_u0(TT_OP_SETADC(2u, 0u, 1u, k));
                TTI_NOP;
                TTI_NOP;
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    mixer_unp_reset_adc();
}

// ============================================================================
// 76. G=16 Single-Unpack Batched Sparse MQA (Step1 QK^T -> Step2 Softmax -> Step3 PV) - TRISC0
// ============================================================================
// d.p1 = n_rg_sub | (n_rg_total << 8) | (rg_start << 16) (backwards-compat if n_rg_total == 0)
// d.mode: bit0=norm_bf16, bit1=load_state, bit2=save_state, bit3=is_bf16, bit4=hifi4,
//         bit5=use_rg_inited_mask, bit6=prof_mqa, bit7=split2_merge, bits[15:8]=8-bit rg_inited_mask!
// K-way (K = 2..5) Exact FP32 Online-Softmax Partial-State Merge (d.mode = 128u, d.p0 = K, d.p1 = n_rg, d.addr0 = s_base)
// States s[0..K-1] sit contiguously at s_base + k * 73728u (O[64K] + m[4K] + l[4K]); w[0..K-1] live in Dst[192..511].
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_g16_merge_trisc0(volatile NcPfMixerDesc &d,
                                                                                uint32_t seq, uint32_t n_rg) {
    const uint32_t s_base = d.addr0;
    const uint32_t K = d.p0;
    const uint32_t nb = n_rg * 2u;
    const uint32_t face_stride = n_rg * 512u;
    constexpr uint32_t kStBytes = 73728u;
    mixer_sem_init(0u);
    nc_dsa_trisc::unpack0_cfg_f32_direct();
    wait_tensix(WAIT_UNPACK0);
    d.sem_init_done = seq;
    FENCE();

    // Phase A1: unpack m_0..m_{K-1} -> Dst[0 .. K*64 - 1]
    for (uint32_t k = 0u; k < K; ++k) {
        nc_dsa_trisc::unpack0_f32_to_dst(s_base + k * kStBytes + 65536u, nb, k * 64u);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

    // Phase A2: stream l_0..l_{K-1} one at a time via Dst[384..447]
    for (uint32_t k = 0u; k < K; ++k) {
        sem_take_unp(NC_SEM_PHASE_A_DONE);
        nc_dsa_trisc::unpack0_f32_to_dst(s_base + k * kStBytes + 69632u, nb, 384u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }

    // Phase B: 16 faces, stream O_k[f] -> Dst[128..191] while TRISC1 accumulates into double-buffered Dst[0..63]/[64..127]
    for (uint32_t f = 0u; f < 16u; ++f) {
        const uint32_t f_off = f * face_stride;
        for (uint32_t k = 0u; k < K; ++k) {
            sem_take_unp(NC_SEM_PHASE_A_DONE);
            nc_dsa_trisc::unpack0_f32_to_dst(s_base + k * kStBytes + f_off, nb, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }
    }
    wait_tensix(WAIT_UNPACK0);
    mixer_unp_reset_adc();
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_g16_trisc0() {
    alignas(16) static constexpr uint32_t kDsaG16BitmaskLut[64] = {
        0x3F800001u, 0x3F800002u, 0x3F800004u, 0x3F800008u, 0x3F800010u, 0x3F800020u, 0x3F800040u, 0x3F800080u,
        0x3F800100u, 0x3F800200u, 0x3F800400u, 0x3F800800u, 0x3F801000u, 0x3F802000u, 0x3F804000u, 0x3F808000u,
        0x3F800001u, 0x3F800002u, 0x3F800004u, 0x3F800008u, 0x3F800010u, 0x3F800020u, 0x3F800040u, 0x3F800080u,
        0x3F800100u, 0x3F800200u, 0x3F800400u, 0x3F800800u, 0x3F801000u, 0x3F802000u, 0x3F804000u, 0x3F808000u,
        0x3F800001u, 0x3F800002u, 0x3F800004u, 0x3F800008u, 0x3F800010u, 0x3F800020u, 0x3F800040u, 0x3F800080u,
        0x3F800100u, 0x3F800200u, 0x3F800400u, 0x3F800800u, 0x3F801000u, 0x3F802000u, 0x3F804000u, 0x3F808000u,
        0x3F800001u, 0x3F800002u, 0x3F800004u, 0x3F800008u, 0x3F800010u, 0x3F800020u, 0x3F800040u, 0x3F800080u,
        0x3F800100u, 0x3F800200u, 0x3F800400u, 0x3F800800u, 0x3F801000u, 0x3F802000u, 0x3F804000u, 0x3F808000u,
    };
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t p_cnt = d.p0;
    const uint32_t mode = d.mode;
    const uint32_t n_rg = d.p1 & 0xFFu;
    if ((mode & 128u) != 0u) {
        run_dsa_mqa_g16_merge_trisc0(d, seq, n_rg);
        return;
    }
    const uint32_t norm_bf16 = mode & 1u;
    const uint32_t load_state = mode & 2u;
    const uint32_t is_bf16 = mode & 8u;
    const uint32_t n_rg_tot_raw = (d.p1 >> 8) & 0xFFu;
    const uint32_t n_rg_tot = (n_rg_tot_raw != 0u) ? n_rg_tot_raw : n_rg;
    const uint32_t rg_start = (d.p1 >> 16) & 0xFFu;
    const uint32_t rg_inited = (mode & 32u) ? ((mode >> 8) & 0xFFu) : (load_state ? 0xFFu : 0u);
    const uint32_t local_inited = (rg_inited >> rg_start) & ((1u << n_rg) - 1u);
    const bool any_inited = (local_inited != 0u);
    if (p_cnt == 0u && !(any_inited && norm_bf16)) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
    const uint32_t kv_stride = d.p2;
    const uint32_t q_l1 = d.addr0;
    const uint32_t kv_cur = d.addr1;
    const uint32_t state_l1 = d.addr3;
    const uint32_t s_buf = d.addr4;
    const uint32_t blk_bytes = n_rg * 512u;
    const uint32_t face_stride_f32 = n_rg_tot * 512u;
    const uint32_t rg_off_f32 = rg_start * 512u;
    const uint32_t kv_df = is_bf16 ? uint32_t(DataFormat::BF16) : uint32_t(DataFormat::BFP8);
    const uint32_t v_off = is_bf16 ? 8192u : 4352u;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);

    mixer_sem_init(2u);
    const uint32_t B_k = (n_rg <= 6u) ? 4u : 3u;

    if (p_cnt > 0u) {
        // Unpack 1-block (256 B) SFPU bitmask LUT ONCE into Dst[448..451] (untouched by B_k*n_rg*8 <= 192 rows!)
        nc_dsa_trisc::unpack0_cfg_f32_direct();
        nc_dsa_trisc::unpack0_f32_to_dst((uint32_t)(uintptr_t)kDsaG16BitmaskLut, 1u, 448u);
        wait_tensix(WAIT_UNPACK0);
        dsa_unpack_qk_outer_cfg(kv_df, 16u, n_rg, q_l1 + rg_start * 256u, n_rg_tot);
    }
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    if (p_cnt > 0u) {
        // Step 1 (Fused Q@K^T + In-Dst SFPU Mask + Col-Max): B_k=4 (n_rg<=6) or B_k=3 (n_rg>6), <=192 rows/half!
        for (uint32_t b = 0u; b < p_cnt; b += B_k) {
            const uint32_t cur_bk = (p_cnt - b < B_k) ? (p_cnt - b) : B_k;
            dsa_unpack_qk_batch(kv_cur + b * kv_stride, kv_stride, cur_bk, 16u, is_bf16 != 0u);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        sem_take_unp(NC_SEM_PHASE_A_DONE);

        // Step 2a-mini: Load m_old (Dst[0..]) and l_old (Dst[320..]) ONCE — ZERO Step 2a S_buf unpack!
        nc_dsa_trisc::unpack0_cfg_f32_direct();
        if (any_inited) {
            nc_dsa_trisc::unpack0_f32_to_dst(state_l1 + 65536u + rg_off_f32, n_rg * 2u, 0u);
            nc_dsa_trisc::unpack0_f32_to_dst(state_l1 + 69632u + rg_off_f32, n_rg * 2u, 320u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        }
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

        // Step 2b: Contiguous B_2b <= 4 (<= 16 blocks = 1 single UNPACR!) ping-pong bursts in Dst[128..255]/[384..511]!
        const uint32_t B_2b = (n_rg <= 4u) ? 4u : 2u;
        uint32_t burst_idx = 0u;
        for (uint32_t b = 0u; b < p_cnt; b += B_2b, ++burst_idx) {
            const uint32_t cur_n = (p_cnt - b < B_2b) ? (p_cnt - b) : B_2b;
            const uint32_t slot_base = (burst_idx & 1u) ? 384u : 128u;
            sem_take_unp(NC_SEM_EMPTY);
            sem_take_unp(NC_SEM_BLK_FREE);
            dsa_unp0_stream_sbuf(s_buf + b * blk_bytes, blk_bytes, cur_n, n_rg * 2u, slot_base, NC_SEM_P_PACKED);
        }
        sem_take_unp(NC_SEM_PHASE_A_DONE);
    } else {
        // p_cnt == 0 && any_inited && norm_bf16: load l_old into Dst[320..383] for inv_l!
        nc_dsa_trisc::unpack0_cfg_f32_direct();
        dsa_unp0_load_f32_post(state_l1 + 69632u + rg_off_f32, n_rg * 2u, 320u, NC_SEM_P_PACKED);
        sem_take_unp(NC_SEM_PHASE_A_DONE);
    }

    // Step 3: P @ V across 4 dv=64 slices (BF16 P_buf + per-block Unpack1 base -> zero >64 KiB wrap & 2x faster!)
    // Set CFG_REG[1] out_df = BF16 when norm_bf16 (matches TRISC2 PACR 0x551u + CFG_REG[12]=32<<16 on silicon & ttsim!).
    const uint32_t p_blk_bytes = n_rg * 256u;
    const uint32_t out_df3 = norm_bf16 ? bf16 : fp32;
    for (uint32_t dv = 0u; dv < 4u; ++dv) {
        if (dv > 0u) {
            sem_take_unp(NC_SEM_PHASE_A_DONE);
        }
        if (any_inited && dv > 0u && p_cnt > 0u) {
            nc_dsa_trisc::unpack0_cfg_f32_direct();
        }
        if (any_inited) {
            if (n_rg == n_rg_tot) {
                dsa_unp0_load_f32_post(state_l1 + dv * 4u * face_stride_f32, n_rg * 8u, 0u, NC_SEM_P_PACKED);
            } else {
                const uint32_t base_dv = state_l1 + (dv * 4u) * face_stride_f32 + rg_off_f32;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    nc_dsa_trisc::unpack0_f32_to_dst(base_dv + j * face_stride_f32, n_rg * 2u, j * n_rg * 8u);
                }
                wait_tensix(WAIT_UNPACK0);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
            }
        } else {
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }

        if (p_cnt > 0u) {
            sem_take_unp(NC_SEM_BLK_FREE);
            if (any_inited || dv == 0u) {
                dsa_unpack_ab_cfg(kv_df, 16u, false, bf16, bf16, out_df3, n_rg, 1023u);
            } else {
                // BitMask 11 = Ch0_X|Ch0_Y|Ch1_Y (MUST preserve bit 2 = Ch1_X = x_end set by SETADCXX!)
                TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 11u);
                TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
            }
            tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, dv * 4u));
            for (uint32_t b = 0u; b < p_cnt; ++b) {
                mixer_set_bases_ab(kv_cur + b * kv_stride + v_off, s_buf + b * p_blk_bytes);
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        }
    }
    sem_take_unp(NC_SEM_PHASE_A_DONE);
    mixer_unp_reset_adc();
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
}
#endif // NC_PF_ENABLE_DSA_FAST

#elif NC_TRISC_IDX == 1

#ifdef NC_PF_ENABLE_DSA_FAST
static inline void sfp_ld(uint32_t reg, uint32_t dst) {
    tensix_instruction(TT_OP_SFPLOAD(reg, 3u, 0u, dst));
}

static inline void sfp_st(uint32_t reg, uint32_t dst) {
    tensix_instruction(TT_OP_SFPSTORE(reg, 3u, 0u, dst));
}
#endif

[[gnu::always_inline]] static inline void emit_rt_op(uint32_t op) {
    PHYS_WR32(TENSIX_INST_BASE, op);
}

[[gnu::always_inline]] static inline void sfpu_load_imm32(uint32_t reg, uint32_t bits) {
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
}

[[gnu::noinline, gnu::optimize("Os")]] static void sem_take_mth(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

[[gnu::noinline, gnu::optimize("Os")]] static void sem_post_sync(uint32_t wait_m, uint32_t sem) {
    tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, wait_m));
    tensix_instruction(TT_OP_SEMPOST(sem));
}

[[gnu::noinline, gnu::optimize("Os")]] static void wy_p1_stage_handoff(bool post_empty = true) {
    sem_post_sync(WAIT_FPU | WAIT_SFPU, NC_SEM_FILLED);
    sem_take_mth(NC_SEM_P_PACKED);
    if (post_empty) {
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void sync_riscv_after_sem() {
    TTI_SFPNOP;
    nc_gdp_trisc::wait_tensix(WAIT_SFPU);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void mth_finish() {
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_gdp_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

[[gnu::noinline, gnu::optimize("Os")]] static void zeroacc_range(uint32_t z0, uint32_t z1) {
    for (uint32_t z = z0; z < z1; ++z) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, z));
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void emit_seq(const uint32_t *ops, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        tensix_instruction(ops[i]);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void mth_init() {
    static constexpr uint32_t kOps[] = {
        TT_OP_SETC16(30u, 0x0000u),
        TT_OP_SFPENCC(0u, 0u, 0u, 10u),
    };
    emit_seq(kOps, 2u);
}

#ifdef NC_PF_ENABLE_DSA_FAST
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_recip_nr2_l0_to_l1() {
    static constexpr uint32_t kOps[] = {
        (uint32_t)TT_OP_SFPMOV(0u, 9u, 1u, 2u),
        (uint32_t)TT_OP_SFPADD(10u, 9u, 0u, 3u, 2u),
        (uint32_t)TT_OP_SFPENCC(3u, 0u, 0u, 10u),
        (uint32_t)TT_OP_SFPSETCC(0u, 3u, 0u, 0u),
        (uint32_t)TT_OP_SFPARECIP(0u, 0u, 1u, 0u),
        (uint32_t)TT_OP_SFPLOADI(3u, 0u, 16384u),
        (uint32_t)TT_OP_SFPMAD(0u, 1u, 3u, 2u, 1u),
        (uint32_t)TT_OP_SFPNOP,
        (uint32_t)TT_OP_SFPMUL(1u, 2u, 9u, 1u, 0u),
        (uint32_t)TT_OP_SFPNOP,
        (uint32_t)TT_OP_SFPMAD(0u, 1u, 3u, 2u, 1u),
        (uint32_t)TT_OP_SFPNOP,
        (uint32_t)TT_OP_SFPMUL(1u, 2u, 9u, 1u, 0u),
        (uint32_t)TT_OP_SFPNOP,
        (uint32_t)TT_OP_SFPENCC(0u, 0u, 0u, 10u),
    };
    emit_seq(kOps, 15u);
}
#endif // NC_PF_ENABLE_DSA_FAST

// 1-cycle TTI_* HiFi4 (4-phase exact 10x10 TF32!) FPU emitters with compile-time Base (0 or 256) for double-buffering!
template<uint32_t Base> static inline void emit_hifi4_1x1_base(bool srcb_off8, bool clear_dv) {
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        if (srcb_off8) {
            TTI_INCRWC(0u, 0u, 8u, 0u);
        }
        if (ph < 3u) {
            TTI_MVMUL(0u, 0u, 4u, Base);
        } else if (clear_dv) {
            TTI_MVMUL(3u, 0u, 7u, Base);
        } else {
            TTI_MVMUL(0u, 0u, 7u, Base);
        }
    }
}

template<uint32_t Base> static inline void emit_hifi4_n4_s16_base(bool srcb_off8, bool clear_dv) {
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        if (srcb_off8) {
            TTI_INCRWC(0u, 0u, 8u, 0u);
        }
        TTI_MVMUL(0u, 0u, 2u, Base + 0u);
        TTI_MVMUL(0u, 0u, 2u, Base + 16u);
        TTI_MVMUL(0u, 0u, 2u, Base + 32u);
        if (ph < 3u) {
            TTI_MVMUL(0u, 0u, 4u, Base + 48u);
        } else if (clear_dv) {
            TTI_MVMUL(3u, 0u, 7u, Base + 48u);
        } else {
            TTI_MVMUL(0u, 0u, 7u, Base + 48u);
        }
    }
}

// 1-cycle TTI_* HiFi4 (4-phase exact 10x10 TF32!) FPU emitters using RWC_DST!
template <uint32_t Base>
[[gnu::noinline, gnu::optimize("O2")]] static void emit_hifi4_quad_k_d8_base(bool srcb_off8, bool clear_dv) {
    // 4-phase HiFi4 for exact 10x10 TF32 [K; Q] @ K^T in Stage 3!
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        if (srcb_off8) {
            TTI_INCRWC(0u, 0u, 8u, 0u);
        }
        TTI_MVMUL(0u, 0u, 2u, Base + 0u);
        TTI_MVMUL(0u, 0u, 2u, Base + 8u);
        TTI_MVMUL(0u, 0u, 2u, Base + 0u);
        if (ph < 3u) {
            TTI_MVMUL(0u, 0u, 4u, Base + 8u);
        } else if (clear_dv) {
            TTI_MVMUL(3u, 0u, 7u, Base + 8u);
        } else {
            TTI_MVMUL(0u, 0u, 7u, Base + 8u);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void emit_hifi3_quad_k_d32() {
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        TTI_MVMUL(0u, 0u, 2u, 0u);
        TTI_MVMUL(0u, 0u, 2u, 32u);
        TTI_MVMUL(0u, 0u, 2u, 0u);
        if (ph < 3u) {
            TTI_MVMUL(0u, 0u, 4u, 32u);
        } else {
            TTI_MVMUL(3u, 0u, 7u, 32u);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void emit_hifi3_k3_64() {
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        TTI_MVMUL(0u, 0u, 2u, 64u);
        TTI_MVMUL(0u, 0u, 2u, 72u);
        if (ph < 3u) {
            TTI_MVMUL(0u, 0u, 4u, 80u);
        } else {
            TTI_MVMUL(3u, 0u, 7u, 80u);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void emit_hifi3_n4_s8_base(bool hi_288) {
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        if (!hi_288) {
            TTI_MVMUL(0u, 0u, 2u, 256u);
            TTI_MVMUL(0u, 0u, 2u, 264u);
            TTI_MVMUL(0u, 0u, 2u, 272u);
            if (ph < 3u) {
                TTI_MVMUL(0u, 0u, 4u, 280u);
            } else {
                TTI_MVMUL(3u, 0u, 7u, 280u);
            }
        } else {
            TTI_MVMUL(0u, 0u, 2u, 288u);
            TTI_MVMUL(0u, 0u, 2u, 296u);
            TTI_MVMUL(0u, 0u, 2u, 304u);
            if (ph < 3u) {
                TTI_MVMUL(0u, 0u, 4u, 312u);
            } else {
                TTI_MVMUL(3u, 0u, 7u, 312u);
            }
        }
    }
}

// 1-cycle TTI_* in-place optional negate + optional RNE BF16 round, stepping RWC_DST += 4 for n_blk blocks.
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_rne_bf16_inplace(uint32_t n_blk, bool negate,
                                                                         bool rnd_bf16 = true) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t b = 0u; b < n_blk; ++b) {
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        if (negate) {
            TTI_SFPADD(10u, 9u, 0u, 0u, 2u);
            TTI_SFPADD(10u, 9u, 1u, 1u, 2u);
        }
        if (rnd_bf16) {
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 1u, 1u, 1u);
        }
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        TTI_SFPSTORE(1u, 3u, 0u, 2u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

#ifdef NC_PF_ENABLE_DSA_FAST
// 1-cycle TTI_* HiFi4 (4-phase: fid=0,1,2,3 -> exact 7b x 7b for BFP8/BF16 SrcA x BF16 SrcB!)
[[gnu::noinline, gnu::optimize("Os")]] static void emit_hifi3_quad_k_tti() {
    // Caller sets RWC_DST = 16 + g*16; accumulates 4 faces into Dst[RWC_DST+{0,8,0,8}] (4 phases, clears DVALID).
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        TTI_MVMUL(0u, 0u, 2u, 0u);
        TTI_MVMUL(0u, 0u, 2u, 8u);
        TTI_MVMUL(0u, 0u, 2u, 0u);
        if (ph < 3u) {
            TTI_MVMUL(0u, 0u, 4u, 8u);
        } else {
            TTI_MVMUL(3u, 0u, 7u, 8u);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void emit_hifi3_n4_tti(bool stride16, bool srcb_off8, bool clear_dv) {
    // Caller sets RWC_DST = q*4*stride + g*8; accumulates 4 V faces at Dst[256 + RWC_DST + {0,s,2s,3s}]!
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        const bool last = (ph == 3u);
        if (srcb_off8) {
            TTI_INCRWC(0u, 0u, 8u, 0u);
        }
        if (stride16) {
            TTI_MVMUL(0u, 0u, 2u, 256u + 0u);
            TTI_MVMUL(0u, 0u, 2u, 256u + 16u);
            TTI_MVMUL(0u, 0u, 2u, 256u + 32u);
            if (!last) {
                TTI_MVMUL(0u, 0u, 4u, 256u + 48u);
            } else if (clear_dv) {
                TTI_MVMUL(3u, 0u, 7u, 256u + 48u);
            } else {
                TTI_MVMUL(0u, 0u, 7u, 256u + 48u);
            }
        } else {
            TTI_MVMUL(0u, 0u, 2u, 256u + 0u);
            TTI_MVMUL(0u, 0u, 2u, 256u + 8u);
            TTI_MVMUL(0u, 0u, 2u, 256u + 16u);
            if (!last) {
                TTI_MVMUL(0u, 0u, 4u, 256u + 24u);
            } else if (clear_dv) {
                TTI_MVMUL(3u, 0u, 7u, 256u + 24u);
            } else {
                TTI_MVMUL(0u, 0u, 7u, 256u + 24u);
            }
        }
    }
}

// 1-cycle TTI_* 4-way interleaved Acc scaler (online alpha-rescale AND final norm_bf16 Acc/l)!
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_scale_acc_faces(uint32_t face_stride, uint32_t rg_mask,
                                                                        bool rnd_bf16) {
    const bool step16 = (face_stride == 16u);
    for (uint32_t g = 0u; g < 2u; ++g) {
        if ((rg_mask & (1u << g)) == 0u) {
            continue;
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        if (g == 0u) {
            TTI_SFPLOAD(4u, 3u, 0u, 80u);
            TTI_SFPLOAD(5u, 3u, 0u, 84u);
        } else {
            TTI_SFPLOAD(4u, 3u, 0u, 88u);
            TTI_SFPLOAD(5u, 3u, 0u, 92u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        for (uint32_t f = 0u; f < 16u; ++f) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u + 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 256u + 4u);
            TTI_SFPLOAD(2u, 3u, 0u, 256u + 2u);
            TTI_SFPLOAD(3u, 3u, 0u, 256u + 6u);
            TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
            TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
            TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
            if (rnd_bf16) {
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 1u, 1u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 9u, 3u, 3u, 1u);
            }
            TTI_SFPSTORE(0u, 3u, 0u, 256u + 0u);
            TTI_SFPSTORE(1u, 3u, 0u, 256u + 4u);
            TTI_SFPSTORE(2u, 3u, 0u, 256u + 2u);
            TTI_SFPSTORE(3u, 3u, 0u, 256u + 6u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
            if (step16) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}
#endif // NC_PF_ENABLE_DSA_FAST

// ============================================================================
// 50. Zero-DRAM-Spill WY-GDP Phase 1 (B=16, L=48, FP32->TF32 HiFi4) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static void run_gdp_wy_p1_trisc1() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t nt = d.p0;
    const uint32_t l_in = d.addr2;
    const uint32_t l_ws = d.addr4;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    mth_init();

    // Stage 0: SFPU exp_neg on dG_tok[16,16] (Dst[0..15]) + g_aux[4,16] (Dst[16..19]) -> 100% TTI_*!
    nc_dsa_trisc::record_exp_neg_replay0();
    sem_take_mth(NC_SEM_BLK_FREE);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t r = 0u; r < 5u; ++r) {
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_REPLAY(0u, 20u, 0u, 0u);
        TTI_SFPSTORE(2u, 3u, 0u, 0u);
        TTI_SFPLOAD(0u, 3u, 0u, 2u);
        TTI_REPLAY(0u, 20u, 0u, 0u);
        TTI_SFPSTORE(2u, 3u, 0u, 2u);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wy_p1_stage_handoff();
    sync_riscv_after_sem();

    const auto *exp_gtok = (const volatile uint32_t *)(uintptr_t)(l_ws + kW2WsExpAuxOff + 0u);
    const auto *exp_gdiff = (const volatile uint32_t *)(uintptr_t)(l_ws + kW2WsExpAuxOff + 64u);
    const auto *beta_tile = (const volatile uint32_t *)(uintptr_t)(l_in + kW2InBetaTileOff);

    // Stage 1: 4-row-batched Q/K L2-norm + fused scaling!
    // One SFPTRANSP + reduce32 + 2-NR rsqrt + SFPTRANSP processes 4 rows simultaneously (16 calls instead of 64!).
    // Preload constants ONCE into L11..L14 (immune to SFPTRANSP!).
    sfpu_load_imm32(0u, 0x358637BDu); // L11 = 1e-6f
    TTI_SFPCONFIG(0u, 11u, 0u);
    sfpu_load_imm32(0u, 0x5F375A86u); // L12 = fast rsqrt magic
    TTI_SFPCONFIG(0u, 12u, 0u);
    TTI_SFPLOADI(0u, 0u, 0x3F00u);    // L13 = 0.5f
    TTI_SFPCONFIG(0u, 13u, 0u);
    TTI_SFPLOADI(0u, 0u, 0x3FC0u);    // L14 = 1.5f
    TTI_SFPCONFIG(0u, 14u, 0u);

    TTI_REPLAY(0u, 32u, 0u, 1u);
    // Ops 0..16: 4-row parallel 32-lane sum reduction (L0..L3 -> L0[col, row=k])
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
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
    // Op 17: L0 += 1e-6f (L11)
    TTI_SFPADD(10u, 0u, 11u, 0u, 0u);
    // Ops 18..27: 2-NR exact 23-bit FP32 rsqrt(L0) -> L0 (all 4 rows in parallel!)
    TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
    TTI_SFPMOV(0u, 12u, 2u, 0u);
    TTI_SFPIADD(0u, 2u, 1u, 6u);
    TTI_SFPMUL(0u, 13u, 9u, 2u, 0u);
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 14u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
    TTI_SFPMAD(2u, 4u, 14u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
    // Ops 28..31: hazard gap + replicate L0 -> L1..L3 for trailing SFPTRANSP!
    TTI_SFPNOP;
    TTI_SFPMOV(0u, 0u, 1u, 2u);
    TTI_SFPMOV(0u, 0u, 2u, 2u);
    TTI_SFPMOV(0u, 0u, 3u, 2u);

    auto emit_4row_rsqrt = []() {
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(4u, 3u, 0u, 2u);
        TTI_SFPLOAD(5u, 3u, 0u, 64u);
        TTI_SFPLOAD(6u, 3u, 0u, 66u);
        TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
        TTI_SFPMAD(4u, 4u, 0u, 0u, 0u);
        TTI_SFPMAD(5u, 5u, 0u, 0u, 0u);
        TTI_SFPMAD(6u, 6u, 0u, 0u, 0u);

        TTI_SFPLOAD(1u, 3u, 0u, 4u);
        TTI_SFPLOAD(4u, 3u, 0u, 6u);
        TTI_SFPLOAD(5u, 3u, 0u, 68u);
        TTI_SFPLOAD(6u, 3u, 0u, 70u);
        TTI_SFPMUL(1u, 1u, 9u, 1u, 0u);
        TTI_SFPMAD(4u, 4u, 1u, 1u, 0u);
        TTI_SFPMAD(5u, 5u, 1u, 1u, 0u);
        TTI_SFPMAD(6u, 6u, 1u, 1u, 0u);

        TTI_SFPLOAD(2u, 3u, 0u, 8u);
        TTI_SFPLOAD(4u, 3u, 0u, 10u);
        TTI_SFPLOAD(5u, 3u, 0u, 72u);
        TTI_SFPLOAD(6u, 3u, 0u, 74u);
        TTI_SFPMUL(2u, 2u, 9u, 2u, 0u);
        TTI_SFPMAD(4u, 4u, 2u, 2u, 0u);
        TTI_SFPMAD(5u, 5u, 2u, 2u, 0u);
        TTI_SFPMAD(6u, 6u, 2u, 2u, 0u);

        TTI_SFPLOAD(3u, 3u, 0u, 12u);
        TTI_SFPLOAD(4u, 3u, 0u, 14u);
        TTI_SFPLOAD(5u, 3u, 0u, 76u);
        TTI_SFPLOAD(6u, 3u, 0u, 78u);
        TTI_SFPMUL(3u, 3u, 9u, 3u, 0u);
        TTI_SFPMAD(4u, 4u, 3u, 3u, 0u);
        TTI_SFPMAD(5u, 5u, 3u, 3u, 0u);
        TTI_SFPMAD(6u, 6u, 3u, 3u, 0u);

        TTI_SFPNOP;
        TTI_REPLAY(0u, 32u, 0u, 0u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    };

    const uint32_t s_tot = nt * 3u;
    for (uint32_t v = 0u; v < 4u; ++v) {
        uint32_t nr = nt;
        if (v > 0u) {
            const uint32_t s0 = (v - 1u) * 16u;
            nr = (s_tot > s0) ? ((s_tot - s0 < 16u) ? (s_tot - s0) : 16u) : 0u;
        }
        TTI_ZEROACC(3u, 1u, 0u, 0u, 0u);
        if (nr == 16u) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
            TTI_MOVA2D(0u, 8u, 0u, 2u, 8u);
            TTI_MOVA2D(0u, 16u, 0u, 2u, 16u);
            TTI_MOVA2D(0u, 24u, 0u, 2u, 24u);
            TTI_MOVA2D(0u, 32u, 0u, 2u, 32u);
            TTI_MOVA2D(0u, 40u, 0u, 2u, 40u);
            TTI_MOVA2D(0u, 48u, 0u, 2u, 48u);
            TTI_MOVA2D(0u, 56u, 0u, 2u, 56u);
            TTI_CLEARDVALID(1u, 0u);
            TTI_MOVA2D(0u, 0u, 0u, 2u, 64u);
            TTI_MOVA2D(0u, 8u, 0u, 2u, 72u);
            TTI_MOVA2D(0u, 16u, 0u, 2u, 80u);
            TTI_MOVA2D(0u, 24u, 0u, 2u, 88u);
            TTI_MOVA2D(0u, 32u, 0u, 2u, 96u);
            TTI_MOVA2D(0u, 40u, 0u, 2u, 104u);
            TTI_MOVA2D(0u, 48u, 0u, 2u, 112u);
            TTI_MOVA2D(0u, 56u, 0u, 2u, 120u);
            TTI_CLEARDVALID(1u, 0u);
        } else if (nr > 0u) {
            const uint32_t qk_rows = nr * 4u;
            nc_gdp_trisc::mova2d_chunks(qk_rows, 0u);
            nc_gdp_trisc::mova2d_chunks(qk_rows, 64u);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        if (v == 0u) {
            for (uint32_t r0 = 0u; r0 < nr; r0 += 4u) {
                emit_4row_rsqrt();
                TTI_SFPLOADI(7u, 8u, 0x3DB5u); // L7 = 128^-0.5 (loaded after SFPSHFT2!)
                TTI_SFPLOADI(7u, 10u, 0x04F3u);
                TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 7u, 9u, 1u, 0u);
                TTI_SFPMUL(2u, 7u, 9u, 2u, 0u);
                TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 384u);
                TTI_SFPSTORE(1u, 3u, 0u, 388u);
                TTI_SFPSTORE(2u, 3u, 0u, 392u);
                TTI_SFPSTORE(3u, 3u, 0u, 396u);

                const uint32_t kend = (nr - r0 < 4u) ? (nr - r0) : 4u;
                for (uint32_t k = 0u; k < kend; ++k) {
                    TTI_SFPLOAD(5u, 3u, 0u, 384u);
                    sfpu_load_imm32(6u, exp_gtok[r0 + k]);
                    TTI_SFPLOAD(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(1u, 3u, 0u, 2u);
                    TTI_SFPLOAD(2u, 3u, 0u, 64u);
                    TTI_SFPLOAD(3u, 3u, 0u, 66u);
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
                    TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                    TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
                    TTI_SFPSTORE(0u, 3u, 0u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 2u);
                    TTI_SFPSTORE(2u, 3u, 0u, 64u);
                    TTI_SFPSTORE(3u, 3u, 0u, 66u);

                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                    TTI_SFPMUL(2u, 6u, 9u, 2u, 0u);
                    TTI_SFPMUL(3u, 6u, 9u, 3u, 0u);
                    TTI_SFPSTORE(0u, 3u, 0u, 128u);
                    TTI_SFPSTORE(1u, 3u, 0u, 130u);
                    TTI_SFPSTORE(2u, 3u, 0u, 192u);
                    TTI_SFPSTORE(3u, 3u, 0u, 194u);
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                }
            }
        } else {
            const uint32_t rb = v - 1u;
            const volatile uint32_t *bt = beta_tile + rb * 64u;
            uint32_t t = (rb == 0u) ? 0u : ((rb == 1u) ? 5u : 10u);
            uint32_t sub = rb;
            uint32_t eg_bits = exp_gtok[t];
            uint32_t ed_bits = exp_gdiff[t];
            for (uint32_t r0 = 0u; r0 < nr; r0 += 4u) {
                emit_4row_rsqrt();
                TTI_SFPSTORE(0u, 3u, 0u, 384u);
                TTI_SFPSTORE(1u, 3u, 0u, 388u);
                TTI_SFPSTORE(2u, 3u, 0u, 392u);
                TTI_SFPSTORE(3u, 3u, 0u, 396u);

                const uint32_t kend = (nr - r0 < 4u) ? (nr - r0) : 4u;
                sfpu_load_imm32(7u, eg_bits);
                sfpu_load_imm32(6u, ed_bits);
                for (uint32_t k = 0u; k < kend; ++k) {
                    const uint32_t r = r0 + k;
                    if (r > 0u && sub == 0u) {
                        eg_bits = exp_gtok[t];
                        ed_bits = exp_gdiff[t];
                        sfpu_load_imm32(7u, eg_bits);
                        sfpu_load_imm32(6u, ed_bits);
                    }
                    TTI_SFPLOAD(5u, 3u, 0u, 384u);
                    sfpu_load_imm32(4u, bt[r]);
                    TTI_SFPMUL(4u, 7u, 9u, 4u, 0u); // L4 = beta[s] * exp(g_tok[t])

                    TTI_SFPLOAD(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(1u, 3u, 0u, 2u);
                    TTI_SFPLOAD(2u, 3u, 0u, 64u);
                    TTI_SFPLOAD(3u, 3u, 0u, 66u);
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
                    TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
                    TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
                    TTI_SFPSTORE(0u, 3u, 0u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 2u);
                    TTI_SFPSTORE(2u, 3u, 0u, 64u);
                    TTI_SFPSTORE(3u, 3u, 0u, 66u);

                    // Fused K_sc (Dst[256..383]) + K_end (Dst[128..255]) in ONE pass (hazard-free!)
                    TTI_SFPMUL(0u, 4u, 9u, 5u, 0u);
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFPSTORE(5u, 3u, 0u, 256u);
                    TTI_SFPSTORE(0u, 3u, 0u, 128u);

                    TTI_SFPMUL(1u, 4u, 9u, 5u, 0u);
                    TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                    TTI_SFPSTORE(5u, 3u, 0u, 258u);
                    TTI_SFPSTORE(1u, 3u, 0u, 130u);

                    TTI_SFPMUL(2u, 4u, 9u, 5u, 0u);
                    TTI_SFPMUL(2u, 6u, 9u, 2u, 0u);
                    TTI_SFPSTORE(5u, 3u, 0u, 320u);
                    TTI_SFPSTORE(2u, 3u, 0u, 192u);

                    TTI_SFPMUL(3u, 4u, 9u, 5u, 0u);
                    TTI_SFPMUL(3u, 6u, 9u, 3u, 0u);
                    TTI_SFPSTORE(5u, 3u, 0u, 322u);
                    TTI_SFPSTORE(3u, 3u, 0u, 194u);
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    if (++sub == 3u) {
                        sub = 0u;
                        ++t;
                    }
                }
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
        sem_take_mth(NC_SEM_P_PACKED);
    }
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

    // Stage 2: Double-buffered V_sc^T = diag(beta) * V^T (Dst[0..47] vs Dst[256..303], beta_tile hoisted ONCE!)
    sem_take_mth(NC_SEM_BLK_FREE);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPLOAD(2u, 3u, 0u, 64u);
    TTI_SFPLOAD(3u, 3u, 0u, 66u);
    TTI_SFPLOAD(4u, 3u, 0u, 68u);
    TTI_SFPLOAD(5u, 3u, 0u, 70u);
    TTI_SFPLOAD(6u, 3u, 0u, 72u);
    TTI_SFPLOAD(7u, 3u, 0u, 74u);
    for (uint32_t cb_v = 0u; cb_v < 4u; ++cb_v) {
        if (cb_v >= 2u) {
            sem_take_mth(NC_SEM_P_PACKED);
        }
        const bool hi = ((cb_v & 1u) != 0u);
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        if (!hi) {
            TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
            TTI_MOVA2D(0u, 8u, 0u, 2u, 8u);
            TTI_MOVA2D(0u, 16u, 0u, 2u, 16u);
            TTI_MOVA2D(0u, 24u, 0u, 2u, 24u);
            TTI_MOVA2D(0u, 32u, 0u, 2u, 32u);
            TTI_MOVA2D(0u, 40u, 0u, 2u, 40u);
            TTI_CLEARDVALID(1u, 0u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            for (uint32_t r = 0u; r < 4u; ++r) {
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 2u);
                TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 3u, 9u, 1u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(1u, 3u, 0u, 2u);
                TTI_SFPLOAD(0u, 3u, 0u, 16u);
                TTI_SFPLOAD(1u, 3u, 0u, 18u);
                TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 16u);
                TTI_SFPSTORE(1u, 3u, 0u, 18u);
                TTI_SFPLOAD(0u, 3u, 0u, 32u);
                TTI_SFPLOAD(1u, 3u, 0u, 34u);
                TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 7u, 9u, 1u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 32u);
                TTI_SFPSTORE(1u, 3u, 0u, 34u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        } else {
            TTI_MOVA2D(0u, 0u, 0u, 2u, 256u);
            TTI_MOVA2D(0u, 8u, 0u, 2u, 264u);
            TTI_MOVA2D(0u, 16u, 0u, 2u, 272u);
            TTI_MOVA2D(0u, 24u, 0u, 2u, 280u);
            TTI_MOVA2D(0u, 32u, 0u, 2u, 288u);
            TTI_MOVA2D(0u, 40u, 0u, 2u, 296u);
            TTI_CLEARDVALID(1u, 0u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            for (uint32_t r = 0u; r < 4u; ++r) {
                TTI_SFPLOAD(0u, 3u, 0u, 256u);
                TTI_SFPLOAD(1u, 3u, 0u, 258u);
                TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 3u, 9u, 1u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 256u);
                TTI_SFPSTORE(1u, 3u, 0u, 258u);
                TTI_SFPLOAD(0u, 3u, 0u, 272u);
                TTI_SFPLOAD(1u, 3u, 0u, 274u);
                TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 272u);
                TTI_SFPSTORE(1u, 3u, 0u, 274u);
                TTI_SFPLOAD(0u, 3u, 0u, 288u);
                TTI_SFPLOAD(1u, 3u, 0u, 290u);
                TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 7u, 9u, 1u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 288u);
                TTI_SFPSTORE(1u, 3u, 0u, 290u);
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
    }
    sem_take_mth(NC_SEM_P_PACKED);
    sem_take_mth(NC_SEM_P_PACKED);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

    // Stage 3: Load 5 Schur masks -> Dst[128..207], wait ONCE for all e_mul (Dst[320..463]) + beta_row (Dst[464..511]),
    // then run all 9 [K; Q] @ K^T in full double-buffered 3-TRISC pipeline (Dst[0..31] vs Dst[32..63], diag -> 256..319)!
    sem_take_mth(NC_SEM_BLK_FREE);
    TTI_ZEROACC(3u, 1u, 0u, 0u, 0u);
    nc_gdp_trisc::mova2d_chunks(80u, 128u);
    sem_post_sync(WAIT_FPU, NC_SEM_EMPTY);

    sem_take_mth(NC_SEM_BLK_FREE);
    TTI_SETC16(14u, 0x1010u);
    uint32_t blk = 0u;
    for (uint32_t rb = 0u; rb < 4u; ++rb) {
        const uint32_t nb_end = (rb < 3u) ? (rb + 1u) : 3u;
        const uint32_t b_dst = 464u + rb * 16u;
        const uint32_t op_b0 = TT_OP_SFPLOAD(4u, 3u, 0u, b_dst + 0u);
        const uint32_t op_b8 = TT_OP_SFPLOAD(4u, 3u, 0u, b_dst + 8u);
        for (uint32_t nb = 0u; nb < nb_end; ++nb) {
            if (blk >= 2u) {
                sem_take_mth(NC_SEM_P_PACKED);
            }
            const bool hi = ((blk & 1u) != 0u);
            const uint32_t e_dst = 320u + blk * 16u;
            const uint32_t op_e0 = TT_OP_SFPLOAD(2u, 3u, 0u, e_dst + 0u);
            const uint32_t op_e8 = TT_OP_SFPLOAD(2u, 3u, 0u, e_dst + 8u);
            zeroacc_range(hi ? 2u : 0u, hi ? 4u : 2u);
            for (uint32_t q = 0u; q < 2u; ++q) {
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
                if (!hi) {
                    emit_hifi4_quad_k_d8_base<0u>(false, false);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    emit_hifi4_quad_k_d8_base<0u>(true, true);
                } else {
                    emit_hifi4_quad_k_d8_base<32u>(false, false);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    emit_hifi4_quad_k_d8_base<32u>(true, true);
                }
            }
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            const bool is_diag = (rb < 3u && rb == nb);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (!hi) {
                    TTI_SFPLOAD(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(1u, 3u, 0u, 8u);
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    emit_rt_op(op_e0);
                    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);

                    TTI_SFPLOAD(3u, 3u, 0u, 16u);
                    TTI_SFPLOAD(1u, 3u, 0u, 24u);
                    TTI_SFPADD(10u, 3u, 1u, 3u, 0u);
                    emit_rt_op(op_e8);
                    TTI_SFPMUL(3u, 2u, 9u, 3u, 0u);
                } else {
                    TTI_SFPLOAD(0u, 3u, 0u, 32u);
                    TTI_SFPLOAD(1u, 3u, 0u, 40u);
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    emit_rt_op(op_e0);
                    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);

                    TTI_SFPLOAD(3u, 3u, 0u, 48u);
                    TTI_SFPLOAD(1u, 3u, 0u, 56u);
                    TTI_SFPADD(10u, 3u, 1u, 3u, 0u);
                    emit_rt_op(op_e8);
                    TTI_SFPMUL(3u, 2u, 9u, 3u, 0u);
                }
                if (rb < 3u) {
                    emit_rt_op(op_b0);
                    TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                    emit_rt_op(op_b8);
                    TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
                }
                if (!is_diag) {
                    if (!hi) {
                        TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPSTORE(3u, 3u, 0u, 16u);
                    } else {
                        TTI_SFPSTORE(0u, 3u, 0u, 32u);
                        TTI_SFPSTORE(3u, 3u, 0u, 48u);
                    }
                } else {
                    TTI_SFPLOAD(1u, 3u, 0u, 128u);
                    TTI_SFPLOAD(2u, 3u, 0u, 144u);
                    TTI_SFPMAD(0u, 1u, 2u, 1u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 256u);
                    TTI_SFPLOAD(1u, 3u, 0u, 136u);
                    TTI_SFPLOAD(2u, 3u, 0u, 152u);
                    TTI_SFPMAD(3u, 1u, 2u, 1u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 264u);

                    TTI_SFPLOAD(1u, 3u, 0u, 160u);
                    TTI_SFPMUL(0u, 1u, 9u, 1u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 272u);
                    TTI_SFPLOAD(1u, 3u, 0u, 168u);
                    TTI_SFPMUL(3u, 1u, 9u, 1u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 280u);

                    TTI_SFPLOAD(1u, 3u, 0u, 176u);
                    TTI_SFPMUL(0u, 1u, 9u, 1u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 288u);
                    TTI_SFPLOAD(1u, 3u, 0u, 184u);
                    TTI_SFPMUL(3u, 1u, 9u, 1u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 296u);

                    TTI_SFPSTORE(9u, 3u, 0u, 304u);
                    TTI_SFPLOAD(1u, 3u, 0u, 200u);
                    TTI_SFPMUL(3u, 1u, 9u, 1u, 0u);
                    TTI_SFPSTORE(1u, 3u, 0u, 312u);
                }
                TTI_INCRWC(0u, 2u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
            ++blk;
        }
    }
    sem_take_mth(NC_SEM_P_PACKED);
    sem_take_mth(NC_SEM_P_PACKED);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

    // Stage 4a: 3-way batched Block Schur FP32->TF32 HiFi4 inverse (6 handoffs instead of 18!)
    TTI_SETC16(14u, 0x0000u);
    for (uint32_t lv = 0u; lv < 3u; ++lv) {
        // Sub-step A: batch all 3 d_idx = 0..2 into Dst[0..15], [16..31], [32..47]
        zeroacc_range(0u, 3u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t d_idx = 0u; d_idx < 3u; ++d_idx) {
            emit_hifi4_1x1_base<0u>(false, false);
            TTI_INCRWC(0u, 8u, 0u, 0u);
            emit_hifi4_1x1_base<0u>(true, true);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        sfpu_rne_bf16_inplace(12u, true, false);
        wy_p1_stage_handoff();

        // Sub-step B: batch all 3 d_idx = 0..2 into Dst[0..15], [16..31], [32..47]
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_ZEROACC(3u, 1u, 0u, 0u, 0u);
        for (uint32_t d_idx = 0u; d_idx < 3u; ++d_idx) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            tensix_instruction(TT_OP_MOVA2D(0u, 0u, 0u, 2u, d_idx * 16u));
            tensix_instruction(TT_OP_MOVA2D(0u, 8u, 0u, 2u, d_idx * 16u + 8u));
            TTI_CLEARDVALID(1u, 0u);
            if (d_idx == 1u) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            } else if (d_idx == 2u) {
                TTI_INCRWC(0u, 15u, 0u, 0u);
                TTI_INCRWC(0u, 15u, 0u, 0u);
                TTI_INCRWC(0u, 2u, 0u, 0u);
            }
            emit_hifi4_1x1_base<0u>(false, false);
            TTI_INCRWC(0u, 8u, 0u, 0u);
            emit_hifi4_1x1_base<0u>(true, true);
        }
        wy_p1_stage_handoff();
    }

    // Stage 4b: 2-way batched Schur complement (4 handoffs instead of 6!) -> FP32 T10, T21, T20!
    // Batch 0: tmp0[0] = A10 @ T00, tmp0[1] = A21 @ T11
    zeroacc_range(0u, 2u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t i = 0u; i < 2u; ++i) {
        emit_hifi4_1x1_base<0u>(false, false);
        TTI_INCRWC(0u, 8u, 0u, 0u);
        emit_hifi4_1x1_base<0u>(true, true);
        TTI_INCRWC(0u, 8u, 0u, 0u);
    }
    wy_p1_stage_handoff();

    // Batch 1: T10 = -(T11 @ tmp0[0]), T21 = -(T22 @ tmp0[1])
    zeroacc_range(0u, 2u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t i = 0u; i < 2u; ++i) {
        emit_hifi4_1x1_base<0u>(false, false);
        TTI_INCRWC(0u, 8u, 0u, 0u);
        emit_hifi4_1x1_base<0u>(true, true);
        TTI_INCRWC(0u, 8u, 0u, 0u);
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_rne_bf16_inplace(8u, true, false);
    wy_p1_stage_handoff();

    // Batch 2: tmp0[0] = A20 @ T00 + A21 @ T10 (2 K-steps!)
    zeroacc_range(0u, 1u);
    for (uint32_t k = 0u; k < 2u; ++k) {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        emit_hifi4_1x1_base<0u>(false, false);
        TTI_INCRWC(0u, 8u, 0u, 0u);
        emit_hifi4_1x1_base<0u>(true, true);
    }
    wy_p1_stage_handoff();

    // Batch 3: T20 = -(T22 @ tmp0[0])
    zeroacc_range(0u, 1u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    emit_hifi4_1x1_base<0u>(false, false);
    TTI_INCRWC(0u, 8u, 0u, 0u);
    emit_hifi4_1x1_base<0u>(true, true);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_rne_bf16_inplace(4u, true, false);
    wy_p1_stage_handoff();

    // Stage 5: Double-buffered W = T @ K_sc (Dst[0..63] vs Dst[256..319]!)
    TTI_SETC16(14u, 0x0010u);
    uint32_t s5 = 0u;
    for (uint32_t rb = 0u; rb < 3u; ++rb) {
        for (uint32_t nq = 0u; nq < 2u; ++nq) {
            if (s5 >= 2u) {
                sem_take_mth(NC_SEM_P_PACKED);
            }
            const bool hi = ((s5 & 1u) != 0u);
            zeroacc_range(hi ? 16u : 0u, hi ? 20u : 4u);
            for (uint32_t k = 0u; k <= rb; ++k) {
                TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
                if (!hi) {
                    emit_hifi4_n4_s16_base<0u>(false, false);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    emit_hifi4_n4_s16_base<0u>(true, true);
                } else {
                    emit_hifi4_n4_s16_base<256u>(false, false);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    emit_hifi4_n4_s16_base<256u>(true, true);
                }
            }
            sem_post_sync(WAIT_FPU, NC_SEM_FILLED);
            ++s5;
        }
    }
    sem_take_mth(NC_SEM_P_PACKED);
    sem_take_mth(NC_SEM_P_PACKED);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

    // Stage 6: Double-buffered U^T = V_sc^T @ T^T (Dst[0..23] vs Dst[256..279]!)
    TTI_SETC16(14u, 0x0000u);
    for (uint32_t sl8 = 0u; sl8 < 8u; ++sl8) {
        if (sl8 >= 2u) {
            sem_take_mth(NC_SEM_P_PACKED);
        }
        const bool hi = ((sl8 & 1u) != 0u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        zeroacc_range(hi ? 16u : 0u, hi ? 18u : 2u);
        for (uint32_t nb = 0u; nb < 3u; ++nb) {
            for (uint32_t k = 0u; k <= nb; ++k) {
                if (!hi) {
                    emit_hifi4_1x1_base<0u>(false, true);
                } else {
                    emit_hifi4_1x1_base<256u>(false, true);
                }
            }
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }
        sem_post_sync(WAIT_FPU, NC_SEM_FILLED);
    }
    sem_take_mth(NC_SEM_P_PACKED);
    sem_take_mth(NC_SEM_P_PACKED);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));

    mth_finish();
}

// ============================================================================
// 51. 96-Core WY-GDP Phase 2 (dv_s=4, Resident FP32 S[4,128], HiFi3 BF16) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_wy_p2_trisc1() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t sl4 = d.p1;
    const uint32_t in_stride = d.p2;
    const uint32_t ring_mask = d.p3;
    const uint32_t l_in_ring = d.addr1;
    const uint32_t l_self_bundle = d.addr5;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    mth_init();

    // Pre-record hot HiFi4 TF32 MVMUL sequences into REPLAY slots 0..31 ONCE for entire super-batch!
    //   slots 0..15:  Step A quad-K (16 MVMULs, RWC_DST stepped +8 per nb)
    //   slots 16..31: Step C2 4-N x 8-row state update (16 MVMULs, RWC_DST = 0 then +32)
    TTI_REPLAY(0u, 16u, 0u, 1u);
    emit_hifi3_quad_k_d32();
    TTI_REPLAY(16u, 16u, 0u, 1u);
    emit_hifi3_n4_s8_base(false);

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        sem_take_mth(NC_SEM_EMPTY);
        while (d.w_ready <= wi) {
            FENCE();
        }
        FENCE();
        const uint32_t sbase =
            (l_self_bundle != 0u && wi == sl4) ? l_self_bundle : (l_in_ring + (wi & ring_mask) * in_stride);
        const uint32_t g_end_bits = *(const volatile uint32_t *)(uintptr_t)(sbase + kW2WyMetaOff);

        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_MOVA2D(0u, 0u, 0u, 2u, 64u);
        TTI_MOVA2D(0u, 8u, 0u, 2u, 72u);
        TTI_CLEARDVALID(1u, 0u);

        // Step A: S_s (FP32->TF32) @ [W^T (nb=0..2), Q_sc^T (nb=3)] (FP32->TF32) -> Dst[0..31] (+ fold Dst[32..63])!
        TTI_SETC16(14u, 0x0810u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        zeroacc_range(0u, 4u);
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            TTI_REPLAY(0u, 16u, 0u, 0u);
            TTI_REPLAY(0u, 16u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }

        // Step B: Fold + FULL FP32 Delta^T = U_s^T - S_s @ W^T in Dst[0..3, 8..11, 16..19] (ZERO BF16 rounding!)
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t eo = 0u; eo < 2u; ++eo) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 32u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 64u);
            TTI_SFPADD(10u, 2u, 0u, 0u, 2u);
            TTI_SFPSTORE(0u, 3u, 0u, 0u);

            TTI_SFPLOAD(0u, 3u, 0u, 8u);
            TTI_SFPLOAD(1u, 3u, 0u, 40u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 68u);
            TTI_SFPADD(10u, 2u, 0u, 0u, 2u);
            TTI_SFPSTORE(0u, 3u, 0u, 8u);

            TTI_SFPLOAD(0u, 3u, 0u, 16u);
            TTI_SFPLOAD(1u, 3u, 0u, 48u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 72u);
            TTI_SFPADD(10u, 2u, 0u, 0u, 2u);
            TTI_SFPSTORE(0u, 3u, 0u, 16u);

            TTI_SFPLOAD(0u, 3u, 0u, 24u);
            TTI_SFPLOAD(1u, 3u, 0u, 56u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 24u);
            TTI_INCRWC(0u, 2u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);

        sfpu_load_imm32(5u, g_end_bits);
        for (uint32_t cb = 0u; cb < 8u; ++cb) {
            TTI_SFPLOAD(0u, 3u, 0u, 256u);
            TTI_SFPLOAD(1u, 3u, 0u, 258u);
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 256u);
            TTI_SFPSTORE(1u, 3u, 0u, 258u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
        }

        // Step C1: Delta^T (FP32->TF32) @ M^T (FP32->TF32) -> Dst[64, 72, 80] -> add onto Dst[24..27] -> RNE BF16!
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        zeroacc_range(4u, 6u);
        emit_hifi3_k3_64();
        TTI_STALLWAIT(STALL_SFPU | STALL_SYNC, WAIT_FPU);
        for (uint32_t eo = 0u; eo < 2u; ++eo) {
            TTI_SFPLOAD(0u, 3u, 0u, 64u);
            TTI_SFPLOAD(1u, 3u, 0u, 72u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 80u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 24u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 24u);
            TTI_INCRWC(0u, 2u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);

        // Step C2: Resident FP32 S_s[256..319] += Delta^T (FP32->TF32) @ K_end (FP32->TF32) -> pack FP32 directly!
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETC16(14u, 0x0010u);
        for (uint32_t k = 0u; k < 3u; ++k) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            TTI_REPLAY(16u, 16u, 0u, 0u);
            TTI_INCRWC(0u, 15u, 0u, 0u);
            TTI_INCRWC(0u, 15u, 0u, 0u);
            TTI_INCRWC(0u, 2u, 0u, 0u);
            TTI_REPLAY(16u, 16u, 0u, 0u);
        }
        sem_post_sync(WAIT_FPU, NC_SEM_FILLED);
    }

    mth_finish();
}

#ifdef NC_PF_ENABLE_DSA_FAST
// ============================================================================
// 52. LoFi 1-Phase DSA Indexer (up to 24 queries, scores only) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_idx_pack_tti(bool has_g1) {
    // Caller sets RWC_DST = pk * 32 + eo (eo in {0, 2}).
    // scores[g] at Dst[g*16 + {0,4,8,12}], w_idx[g] at Dst[192 + g*16 + {0,4}].
    TTI_SFPLOAD(4u, 3u, 0u, 0u);
    TTI_SFPLOAD(5u, 3u, 0u, 8u);
    TTI_SFPADD(10u, 4u, 5u, 4u, 0u);
    TTI_SFPLOAD(5u, 3u, 0u, 192u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 4u, 0u, 0u);
    TTI_SFPMOV(0u, 9u, 4u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMUL(4u, 5u, 9u, 0u, 0u);

    TTI_SFPLOAD(4u, 3u, 0u, 4u);
    TTI_SFPLOAD(5u, 3u, 0u, 12u);
    TTI_SFPADD(10u, 4u, 5u, 4u, 0u);
    TTI_SFPLOAD(5u, 3u, 0u, 196u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 4u, 0u, 0u);
    TTI_SFPMOV(0u, 9u, 4u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMUL(4u, 5u, 9u, 1u, 0u);

    if (has_g1) {
        TTI_SFPLOAD(4u, 3u, 0u, 16u);
        TTI_SFPLOAD(5u, 3u, 0u, 24u);
        TTI_SFPADD(10u, 4u, 5u, 4u, 0u);
        TTI_SFPLOAD(5u, 3u, 0u, 208u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 4u, 0u, 0u);
        TTI_SFPMOV(0u, 9u, 4u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPMUL(4u, 5u, 9u, 2u, 0u);

        TTI_SFPLOAD(4u, 3u, 0u, 20u);
        TTI_SFPLOAD(5u, 3u, 0u, 28u);
        TTI_SFPADD(10u, 4u, 5u, 4u, 0u);
        TTI_SFPLOAD(5u, 3u, 0u, 212u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 4u, 0u, 0u);
        TTI_SFPMOV(0u, 9u, 4u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPMUL(4u, 5u, 9u, 3u, 0u);
    } else {
        TTI_SFPMOV(0u, 9u, 2u, 2u);
        TTI_SFPMOV(0u, 9u, 3u, 2u);
    }
    TTI_SFPNOP;
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
    // Canonicalize -0.0f -> +0.0f in RNE so signed int32 comparisons on scores/bmax are 100% IEEE-754 exact!
    TTI_SFPADD(10u, 0u, 9u, 0u, 0u);
}

template <uint32_t kSb>
[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_mqa_phase_b_rs(bool has_mask, bool need_rescale) {
    // Caller sets RWC_DST = rs * 4 (rb = 0, l = 64, alpha = 80, mask = 128, s = kSb).
    TTI_SFPLOAD(0u, 3u, 0u, kSb + 0u);
    TTI_SFPLOAD(1u, 3u, 0u, kSb + 8u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
    if (has_mask) {
        TTI_SFPLOAD(1u, 3u, 0u, 128u);
        TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    }
    TTI_SFPSTORE(0u, 3u, 0u, kSb + 0u);

    TTI_SFPLOAD(1u, 3u, 0u, kSb + 2u);
    TTI_SFPLOAD(2u, 3u, 0u, kSb + 10u);
    TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
    TTI_SFPMUL(1u, 7u, 9u, 1u, 0u);
    if (has_mask) {
        TTI_SFPLOAD(2u, 3u, 0u, 130u);
        TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
    }
    TTI_SFPSTORE(1u, 3u, 0u, kSb + 2u);

    nc_dsa_trisc::sfpu_max_l0_l1();
    nc_dsa_trisc::sfpu_hmax8_l0();
    TTI_SFPLOAD(1u, 3u, 0u, 0u);
    TTI_SFPMOV(0u, 1u, 5u, 2u);
    nc_dsa_trisc::sfpu_max_l0_l1();
    TTI_SFPMOV(0u, 0u, 6u, 2u);
    TTI_SFPSTORE(6u, 3u, 0u, 0u);

    if (need_rescale) {
        TTI_SFPADD(10u, 5u, 6u, 0u, 2u);
        TTI_REPLAY(0u, 20u, 0u, 0u);
        TTI_SFPSTORE(2u, 3u, 0u, 80u);
        TTI_SFPLOAD(1u, 3u, 0u, 64u);
        TTI_SFPMUL(1u, 2u, 9u, 5u, 0u);
    } else {
        TTI_SFPMOV(0u, 9u, 5u, 2u);
    }

    TTI_SFPLOAD(0u, 3u, 0u, kSb + 0u);
    TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
    TTI_REPLAY(0u, 20u, 0u, 0u);
    TTI_SFPMOV(0u, 2u, 0u, 2u);
    TTI_SFPSTORE(2u, 3u, 0u, kSb + 0u);
    nc_dsa_trisc::sfpu_hsum8_l0();
    TTI_SFPADD(10u, 5u, 0u, 5u, 0u);

    TTI_SFPLOAD(0u, 3u, 0u, kSb + 2u);
    TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
    TTI_REPLAY(0u, 20u, 0u, 0u);
    TTI_SFPMOV(0u, 2u, 0u, 2u);
    TTI_SFPSTORE(2u, 3u, 0u, kSb + 2u);
    nc_dsa_trisc::sfpu_hsum8_l0();
    TTI_SFPADD(10u, 5u, 0u, 5u, 0u);

    TTI_SFPSTORE(5u, 3u, 0u, 64u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_bmm_trisc1() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    if (num_blks == 0u) {
        return;
    }
    const uint32_t n_grp = d.p1;
    const uint32_t n_packs = (n_grp + 1u) >> 1;
    const bool hmax2_only = (d.mode & 32u) != 0u;
    const bool hmax4_only = (d.mode & 64u) != 0u;
    const uint32_t hmax_len = hmax2_only ? 17u : (hmax4_only ? 10u : 0u);

    while (d.sem_init_done != seq) {
        FENCE();
    }

    mth_init();
    TTI_SETC16(14u, 0x0810u);
    if (hmax_len != 0u) {
        // Record 17-op hmax8(L0) in REPLAY(0, 17) ONCE:
        //   ops 0..9  (len=10) -> hmax4: sp[0], sp[8] (eo=0) and sp[1], sp[9] (eo=2) = 4 disjoint 4-key maxes!
        //   ops 0..16 (len=17) -> hmax2: sp[0] (eo=0) and sp[1] (eo=2) = 2 disjoint 8-key maxes!
        // Two SFPNOPs after EVERY SFPSWAP (Blackhole 2-cycle SFPSWAP hazard!).
        TTI_REPLAY(0u, 17u, 0u, 1u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSWAP(0u, 1u, 0u, 9u);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSWAP(0u, 1u, 0u, 9u);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSWAP(0u, 1u, 0u, 9u);
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    uint32_t half = 0u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        if (s > 0u) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        }
        zeroacc_range(0u, n_grp);
        for (uint32_t q = 0u; q < 2u; ++q) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t g = 0u; g < n_grp; ++g) {
                TTI_MVMUL(0u, 0u, 2u, 0u);
                TTI_MVMUL(0u, 0u, 2u, 8u);
                TTI_MVMUL(0u, 0u, 2u, 0u);
                if (g + 1u == n_grp) {
                    TTI_MVMUL(3u, 0u, 7u, 8u);
                } else {
                    TTI_MVMUL(2u, 0u, 7u, 8u);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                    TTI_INCRWC(0u, 8u, 0u, 0u);
                }
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        sem_take_mth(NC_SEM_EMPTY);
        const uint32_t out_dst = half ? 432u : 400u;

        for (uint32_t pk = 0u; pk < n_packs; ++pk) {
            const bool has_g1 = (pk * 2u + 1u < n_grp);
            const uint32_t st_imm = out_dst - pk * 28u;
            sfpu_idx_pack_tti(has_g1);
            if (hmax_len != 0u) {
                tensix_instruction(TT_OP_REPLAY(0u, hmax_len, 0u, 0u));
            }
            sfp_st(0u, st_imm);
            TTI_INCRWC(0u, 2u, 0u, 0u);
            sfpu_idx_pack_tti(has_g1);
            if (hmax_len != 0u) {
                tensix_instruction(TT_OP_REPLAY(0u, hmax_len, 0u, 0u));
            }
            sfp_st(0u, st_imm);
            if (pk + 1u < n_packs) {
                TTI_INCRWC(0u, 6u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
        half ^= 1u;
    }

    mth_finish();
}

// ============================================================================
// 53. HiFi2 2-Phase Sparse MQA (dead-rg skip, BF16 P, resident Dst Acc) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_fast_trisc1() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    const uint32_t mode = d.mode;
    const uint32_t norm_bf16 = mode & 1u;
    const uint32_t load_state = mode & 2u;
    const uint32_t batch_mode = mode & 8u;
    if (num_blks == 0u && !(load_state && norm_bf16)) {
        return;
    }
    const uint32_t n_grp = d.p1;
    const uint32_t face_stride = n_grp * 8u;
    const uint32_t p_l1 = d.addr4;
    const auto *batch_info = (const uint32_t *)(uintptr_t)d.addr5;
    volatile uint32_t *alpha_mb = (volatile uint32_t *)(uintptr_t)(p_l1 + 2048u);

    while (d.sem_init_done != seq) {
        FENCE();
    }

    mth_init();
    TTI_SETC16(14u, 0x0810u);
    if (num_blks > 0u) {
        nc_dsa_trisc::record_exp_neg_replay0();
    }

    if (load_state == 0u) {
        zeroacc_range(16u, 16u + n_grp * 8u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        TTI_SFPLOADI(0u, 0u, 0xD900u); // m = -2^51 (strictly >> mask -2^100)
        TTI_SFPMOV(0u, 9u, 1u, 2u);    // l = 0.0f
        for (uint32_t r = 0u; r < n_grp * 8u; r += 4u) {
            sfp_st(0u, 0u + r);
            sfp_st(1u, 64u + r);
        }
    }

    uint32_t seen_mask = (mode >> 4) & 3u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        sem_take_mth(NC_SEM_EMPTY);
        uint32_t flags;
        if (batch_mode != 0u) {
            flags = batch_info[s] & 0xFFu;
        } else {
            while (d.w_ready <= s) {
                FENCE();
            }
            flags = d.slot_flags[s & 3u];
        }
        const uint32_t has_mask = flags & 2u;
        const uint32_t raw_rg = (flags >> 2) & 3u;
        const uint32_t rg_mask = (raw_rg != 0u) ? raw_rg : ((n_grp == 2u) ? 3u : 1u);

        // Phase A: Q @ K^T (HiFi3 3-phase TTI_*, exact 7b x 7b, skips inactive row-groups!)
        TTI_SETC16(14u, 0x0810u);
        for (uint32_t g = 0u; g < n_grp; ++g) {
            if ((rg_mask & (1u << g)) == 0u) {
                continue;
            }
            zeroacc_range(1u + g, 2u + g);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
            TTI_INCRWC(0u, 8u, 0u, 0u);
            if (g != 0u) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                emit_hifi3_quad_k_tti();
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        // Signal TRISC0 immediately so it pre-configures Phase C & pre-unpacks V quad 0 behind Phase B softmax!
        sem_post_sync(WAIT_FPU, NC_SEM_PHASE_A_DONE);

        // Phase B: 100% TTI_* SFPU Online FlashAttention Softmax (skips inactive row-groups!)
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        TTI_SFPLOADI(7u, 0u, 0x3D80u); // 1/sqrt(256) = 0.0625f exact!
        const uint32_t alpha_mask = rg_mask & seen_mask;
        seen_mask |= rg_mask;
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t rs = 0u; rs < n_grp * 2u; ++rs) {
            const uint32_t g = rs >> 1;
            if ((rg_mask & (1u << g)) != 0u) {
                const bool need_rescale = (alpha_mask & (1u << g)) != 0u;
                if (g == 0u) {
                    sfpu_mqa_phase_b_rs<16u>(has_mask != 0u, need_rescale);
                } else {
                    sfpu_mqa_phase_b_rs<24u>(has_mask != 0u, need_rescale);
                }
            }
            if (rs + 1u < n_grp * 2u) {
                TTI_INCRWC(0u, 4u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);

        if (alpha_mask != 0u) {
            const uint32_t tag = (seq << 16) | (s + 1u);
            while (*alpha_mb != tag) {
            }
            FENCE();
            uint32_t need_scale = 0u;
            for (uint32_t g = 0u; g < n_grp; ++g) {
                if ((alpha_mask & (1u << g)) == 0u) {
                    continue;
                }
                const auto *a = (const volatile uint32_t *)(uintptr_t)(p_l1 + 1024u + g * 512u);
                const uint32_t diff = (a[0u] ^ 0x3F800000u) | (a[16u] ^ 0x3F800000u) | (a[32u] ^ 0x3F800000u) |
                                      (a[48u] ^ 0x3F800000u) | (a[64u] ^ 0x3F800000u) | (a[80u] ^ 0x3F800000u) |
                                      (a[96u] ^ 0x3F800000u) | (a[112u] ^ 0x3F800000u);
                if (diff != 0u) {
                    need_scale |= (1u << g);
                }
            }
            if (need_scale != 0u) {
                sfpu_scale_acc_faces(face_stride, need_scale, false);
            }
        }

        // Phase C: P(BF16) @ V(BFP8/BF16), HiFi3 3-phase TTI_* (single-pass V reuse when rg_mask == 3!)
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETC16(14u, 0x0010u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        const bool stride16 = (n_grp == 2u);
        if (rg_mask == 3u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                emit_hifi3_n4_tti(true, false, false); // g=0: keep V & P valid!
                TTI_INCRWC(0u, 8u, 0u, 0u);
                emit_hifi3_n4_tti(true, true, true);   // g=1: SrcB+8, clear DVALID!
                if (q < 3u) {
                    for (uint32_t k = 0u; k < 7u; ++k) {
                        TTI_INCRWC(0u, 8u, 0u, 0u); // +8 + 7*8 = +64 = 4 * 16!
                    }
                }
            }
        } else {
            const uint32_t g = (rg_mask == 2u) ? 1u : 0u;
            if (g != 0u) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                emit_hifi3_n4_tti(stride16, false, true);
                if (q < 3u) {
                    const uint32_t n8 = stride16 ? 8u : 4u;
                    for (uint32_t k = 0u; k < n8; ++k) {
                        TTI_INCRWC(0u, 8u, 0u, 0u);
                    }
                }
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        sem_post_sync(WAIT_FPU, NC_SEM_BLK_FREE);
    }

    if (norm_bf16 != 0u) {
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t r = 0u; r < n_grp * 8u; r += 4u) {
            sfp_ld(0u, 64u + r);
            sfpu_recip_nr2_l0_to_l1();
            sfp_st(1u, 80u + r);
        }
        sfpu_scale_acc_faces(face_stride, (n_grp == 2u) ? 3u : 1u, true);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    }

    tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
    mth_finish();
}

// ============================================================================
// 54. Hardware RNE PACR BFP8 16-Tok KV+Idx Block Packer (40 faces) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_bfp8_pack_trisc1() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    while (d.sem_init_done != seq) {
        FENCE();
    }
    mth_init();

    static constexpr uint16_t kSecRows[3] = {256u, 256u, 128u};
    static constexpr uint16_t kSecDst[3] = {0u, 256u, 0u};
    for (uint32_t sec = 0u; sec < 3u; ++sec) {
        sem_take_mth(NC_SEM_EMPTY);
        nc_gdp_trisc::mova2d_chunks(kSecRows[sec], kSecDst[sec]);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        sem_post_sync(WAIT_FPU, NC_SEM_FILLED);
    }
    mth_finish();
}

// ============================================================================
// 71. Batched 2-Slot Ring REPLAY DSA LayerNorm(3072) + w_proj[4, 3072] - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_pf_dsa_ln_wproj_trisc1() {
    volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
    const uint32_t seq = d.op;
    const uint32_t n_tok = d.num_blks;
    if (n_tok == 0u) {
        return;
    }
    const uint32_t scale_bits = d.ln_scale_bits;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    // Record all 4 SFPU inner loops ONCE (29 / 32 REPLAY slots)!
    // [0..6]: w_proj dot-product step (r += 4)
    TTI_REPLAY(0u, 7u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 192u);
    TTI_SFPMAD(0u, 1u, 6u, 6u, 0u);
    TTI_SFPLOAD(0u, 3u, 0u, 2u);
    TTI_SFPLOAD(1u, 3u, 0u, 194u);
    TTI_SFPMAD(0u, 1u, 7u, 7u, 0u);
    TTI_INCRWC(0u, 4u, 0u, 0u);

    // [7..11]: LayerNorm Pass 1 mean accumulation step (r += 4)
    TTI_REPLAY(7u, 5u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 6u, 6u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPADD(10u, 1u, 7u, 7u, 0u);
    TTI_INCRWC(0u, 4u, 0u, 0u);

    // [12..20]: LayerNorm Pass 2 center in-place + variance step (r += 4)
    TTI_REPLAY(12u, 9u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 5u, 0u, 2u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPADD(10u, 1u, 5u, 1u, 2u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);
    TTI_SFPMAD(1u, 1u, 7u, 7u, 0u);
    TTI_INCRWC(0u, 4u, 0u, 0u);

    // [21..28]: LayerNorm Pass 3 affine + RNE BF16 step (r += 2)
    TTI_REPLAY(21u, 8u, 0u, 1u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 192u);
    TTI_SFPLOAD(2u, 3u, 0u, 288u);
    TTI_SFPMAD(0u, 1u, 2u, 0u, 0u);
    TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_INCRWC(0u, 2u, 0u, 0u);

    for (uint32_t k = 0u; k < n_tok; ++k) {
        // 1. x[3072] -> Dst[0..191]
        nc_dsa_trisc::mova2d_chunks(192u, 0u);

        // 2. w_proj[4, 3072] -> Dst[480, 484, 488, 492]; TRISC2 packs in parallel with Pass 1 & 2!
        for (uint32_t h = 0u; h < 4u; ++h) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            nc_dsa_trisc::mova2d_chunks(192u, 192u);
            TTI_SFPMOV(0u, 9u, 6u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t i = 0u; i < 48u; ++i) {
                TTI_REPLAY(0u, 7u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            nc_dsa_trisc::sfpu_reduce_l67_to_l0();
            sfpu_load_imm32(5u, scale_bits);
            TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 480u + h * 4u));
        }
        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);

        // 3. LayerNorm Pass 1: mean -> L5
        TTI_SFPMOV(0u, 9u, 6u, 2u);
        TTI_SFPMOV(0u, 9u, 7u, 2u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t i = 0u; i < 48u; ++i) {
            TTI_REPLAY(7u, 5u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        nc_dsa_trisc::sfpu_reduce_l67_to_l0();
        TTI_SFPLOADI(4u, 8u, 0x39AAu);
        TTI_SFPLOADI(4u, 10u, 0xAAABu);
        TTI_SFPMUL(0u, 4u, 9u, 5u, 0u); // L5 = mean

        // 4. LayerNorm Pass 2: center + var + exact 3-NR SFPU rsqrt -> L5 = inv_std (ZERO CPU stall!)
        TTI_SFPMOV(0u, 9u, 6u, 2u);
        TTI_SFPMOV(0u, 9u, 7u, 2u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t i = 0u; i < 48u; ++i) {
            TTI_REPLAY(12u, 9u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        nc_dsa_trisc::sfpu_reduce_l67_to_l0();
        TTI_SFPLOADI(4u, 8u, 0x39AAu); // 1/3072
        TTI_SFPLOADI(4u, 10u, 0xAAABu);
        TTI_SFPLOADI(3u, 8u, 0x3586u); // 1e-6f
        TTI_SFPLOADI(3u, 10u, 0x37BDu);
        TTI_SFPMAD(0u, 4u, 3u, 0u, 0u); // L0 = var/3072 + 1e-6f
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
        TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
        TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
        TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
        TTI_SFPMUL(1u, 4u, 9u, 5u, 0u); // L5 = inv_std

        // 5. LayerNorm Pass 3: 2 chunks of 96 rows -> RNE BF16 -> pack!
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            sem_take_mth(NC_SEM_EMPTY);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            if (ch == 1u) {
                for (uint32_t j = 0u; j < 12u; ++j) {
                    TTI_INCRWC(0u, 8u, 0u, 0u); // RWC_DST = 96
                }
            }
            for (uint32_t i = 0u; i < 48u; ++i) {
                TTI_REPLAY(21u, 8u, 0u, 0u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
            sem_take_mth(NC_SEM_P_PACKED);
        }

        if (k + 1u < n_tok) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        }
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_gdp_trisc::wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// 75. Zero-STALLWAIT Batched LoFi DSA Indexer (B_k=4/3, n_grp<=8) - TRISC1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void dsa_set_rwc_dst_half(uint32_t half) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (half != 0u) {
        // INCRWC rwc_d is 4-bit (0..15): 17*15 + 1 = 256!
        for (uint32_t i = 0u; i < 17u; ++i) {
            TTI_INCRWC(0u, 15u, 0u, 0u);
        }
        TTI_INCRWC(0u, 1u, 0u, 0u);
    }
}

template<bool HasG1, uint32_t HmaxMode> [[gnu::always_inline]] static inline void sfpu_idx64_body_tti() {
    // Inputs: L0..L3 = raw scores (L2..L3 valid iff HasG1), L4..L7 = w_idx[q0..q3].
    // Output: L0 = reduced score (or hmax4 / hmax2); L4..L7 transposed (caller restores via 1-cyc SFPTRANSP!).
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 0u, 0u, 0u);
    TTI_SFPMOV(0u, 9u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 1u, 0u, 0u);
    TTI_SFPMOV(0u, 9u, 1u, 0u);
    if constexpr (HasG1) {
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 2u, 0u, 0u);
        TTI_SFPMOV(0u, 9u, 2u, 0u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 3u, 0u, 0u);
        TTI_SFPMOV(0u, 9u, 3u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
        TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
        TTI_SFPMUL(2u, 6u, 9u, 2u, 0u);
        TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
    } else {
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
        TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
        TTI_SFPMOV(0u, 9u, 2u, 2u);
        TTI_SFPMOV(0u, 9u, 3u, 2u);
    }
    TTI_SFPNOP;
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 3u, 0u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 9u, 0u, 0u); // Canonicalize -0.0f -> +0.0f in RNE!
    TTI_SFPNOP;

    if constexpr (HmaxMode != 0u) {
        // hmax4: sp[0], sp[8] (eo=0) and sp[1], sp[9] (eo=2) = 4 disjoint 4-key maxes!
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSWAP(0u, 1u, 0u, 9u);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSWAP(0u, 1u, 0u, 9u);
        TTI_SFPNOP;
        if constexpr (HmaxMode == 2u) {
            // hmax2: sp[0] (eo=0) and sp[1] (eo=2) = 2 disjoint 8-key maxes!
            TTI_SFPNOP;
            TTI_SFPSHFT2(0u, 0u, 1u, 3u);
            TTI_SFPSHFT2(0u, 1u, 1u, 3u);
            TTI_SFPSHFT2(0u, 1u, 1u, 3u);
            TTI_SFPSHFT2(0u, 1u, 1u, 3u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPNOP;
        }
    }
}

template<bool HasG1, uint32_t HmaxMode>
[[gnu::noinline, gnu::optimize("O3")]] static void sfpu_idx64_run_range(uint32_t hbase, uint32_t blk_stride,
                                                                        uint32_t pk, uint32_t j0, uint32_t j1,
                                                                        bool keep_w) {
    uint32_t d_in = hbase + pk * 16u + j0 * blk_stride;
    uint32_t d_out = hbase + pk * 4u + j0 * blk_stride;
    for (uint32_t j = j0; j < j1; ++j) {
        sfp_ld(0u, d_in + 0u);
        sfp_ld(1u, d_in + 4u);
        if constexpr (HasG1) {
            sfp_ld(2u, d_in + 8u);
            sfp_ld(3u, d_in + 12u);
        }
        sfpu_idx64_body_tti<HasG1, HmaxMode>();
        sfp_st(0u, d_out + 0u);
        TTI_SFPTRANSP(0u, 0u, 0u, 0u);

        sfp_ld(0u, d_in + 2u);
        sfp_ld(1u, d_in + 6u);
        if constexpr (HasG1) {
            sfp_ld(2u, d_in + 10u);
            sfp_ld(3u, d_in + 14u);
        }
        sfpu_idx64_body_tti<HasG1, HmaxMode>();
        sfp_st(0u, d_out + 2u);
        if (j + 1u < j1 || keep_w) {
            TTI_SFPTRANSP(0u, 0u, 0u, 0u);
        }
        d_in += blk_stride;
        d_out += blk_stride;
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_dsa_idx_bmm_64_trisc1() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    if (num_blks == 0u) {
        return;
    }
    const uint32_t n_grp = d.p1;
    const uint32_t n_full_q = n_grp >> 1;
    const uint32_t n_packs = (n_grp + 1u) >> 1;
    const uint32_t B_k = (n_grp <= 7u) ? 4u : 3u;
    const uint32_t blk_stride = n_grp * 8u;
    const uint32_t n_zero_tiles = (B_k * blk_stride + 15u) >> 4;
    const uint32_t hmax_mode = ((d.mode & 32u) != 0u) ? 2u : (((d.mode & 64u) != 0u) ? 1u : 0u);

    while (d.sem_init_done != seq) {
        FENCE();
    }

    mth_init();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u); // Keep RWC_DST=0 permanently; use absolute Dst rows in MVMUL & SFPU!

    // Record Head-Major 2-part full-32-lane SFPABS+SFPMAD SFPU body ONCE into Replay Buffer (0..26 <= 32)!
    // ZERO SFPTRANSP, ZERO SFPENCC/SFPSETCC, >= 2 cycles on every RAW hazard, exact 0.5*w*(x+|x|)!
    const uint32_t rep_b_len = (hmax_mode == 0u) ? 11u : 20u;
    const uint32_t rep_b_op = TT_OP_REPLAY(7u, rep_b_len, 0u, 0u);
    if (n_full_q > 0u) {
        // PAIR_A (slots 0..6): L1=x0, L3=x1, L4=0.5*w0, L5=0.5*w1 -> L0 = relu(x0)*w0 + relu(x1)*w1
        TTI_REPLAY(0u, 7u, 0u, 1u);
        TTI_SFPABS(0u, 1u, 2u, 1u);
        TTI_SFPABS(0u, 3u, 0u, 1u);
        TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
        TTI_SFPADD(10u, 3u, 0u, 3u, 0u);
        TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPMAD(3u, 5u, 0u, 0u, 0u);

        // PAIR_B (slots 7..17 Mode 0, 7..26 Mode 1/2): L1=x2, L3=x3 -> L0 += relu(x2)*w2 + relu(x3)*w3 (+ hmax4)
        tensix_instruction(TT_OP_REPLAY(7u, rep_b_len, 0u, 1u));
        TTI_SFPABS(0u, 1u, 2u, 1u);
        TTI_SFPNOP;
        TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
        TTI_SFPABS(0u, 3u, 2u, 1u);
        TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
        TTI_SFPADD(10u, 3u, 2u, 3u, 0u);
        TTI_SFPNOP;
        TTI_SFPMAD(3u, 7u, 0u, 0u, 0u);
        TTI_SFPNOP;
        TTI_SFPADD(10u, 0u, 9u, 0u, 0u); // Canonicalize -0.0f -> +0.0f in RNE!
        TTI_SFPNOP;
        if (hmax_mode != 0u) {
            TTI_SFPSHFT2(0u, 0u, 1u, 3u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPNOP;
            TTI_SFPNOP;
            TTI_SFPSHFT2(0u, 0u, 1u, 3u);
            TTI_SFPSHFT2(0u, 1u, 1u, 3u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPNOP;
            TTI_SFPNOP;
        }
        nc_gdp_trisc::wait_tensix(WAIT_SFPU);
    }

    // Precompute absolute-Dst MVMUL tables for Half 0 & Half 1 (handles both n_grp<=8 and 2-chunk n_grp==9!).
    const uint32_t n_mvm = B_k * n_grp;
    uint32_t mvmul_ops[2][32];
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t hb = h ? 256u : 0u;
        uint32_t idx = 0u;
        if (n_grp <= 8u) {
            for (uint32_t j = 0u; j < B_k; ++j) {
                for (uint32_t g = 0u; g < n_grp; ++g) {
                    const bool last = (j + 1u == B_k && g + 1u == n_grp);
                    const uint32_t am = last ? 7u : ((g + 1u < n_grp) ? 3u : 6u);
                    mvmul_ops[h][idx++] = TT_OP_MVMUL(last ? 3u : 0u, 0u, am, hb + j * blk_stride + g * 8u);
                }
            }
        } else {
            // Chunk 0 (g=0..7): end with clr=2u (clear SrcB only, keep SrcA K strips live!), am=7u (rewind SrcA/B)!
            for (uint32_t j = 0u; j < 3u; ++j) {
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const bool last0 = (j == 2u && g == 7u);
                    const uint32_t am = last0 ? 7u : ((g < 7u) ? 3u : 6u);
                    mvmul_ops[h][idx++] = TT_OP_MVMUL(last0 ? 2u : 0u, 0u, am, hb + j * blk_stride + g * 8u);
                }
            }
            // Chunk 1 (g=8): step SrcA += 16 between blocks, end with clr=3u (clear both SrcA & SrcB)!
            for (uint32_t j = 0u; j < 3u; ++j) {
                const bool last1 = (j == 2u);
                mvmul_ops[h][idx++] = TT_OP_MVMUL(last1 ? 3u : 0u, 0u, last1 ? 7u : 6u, hb + j * blk_stride + 64u);
            }
        }
    }

    auto emit_hmax2_suffix = []() {
        TTI_SFPSHFT2(0u, 0u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSHFT2(0u, 1u, 1u, 3u);
        TTI_SFPSWAP(0u, 1u, 0u, 9u);
        TTI_SFPNOP;
        TTI_SFPNOP;
    };

    auto run_sfpu_pk = [&](uint32_t pk, uint32_t phbase, uint32_t pbk) {
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        if (pk < n_full_q) {
            // Full 4-token Head-Major quad: load 0.5*w[h0..3] ONCE (never clobbered!), blast 2-REPLAY!
            const uint32_t wb = 224u + pk * 8u;
            sfp_ld(4u, wb + 0u);
            sfp_ld(5u, wb + 2u);
            sfp_ld(6u, wb + 4u);
            sfp_ld(7u, wb + 6u);
            uint32_t d_in = phbase + pk * 16u;
            uint32_t d_out = phbase + pk * 4u;
            for (uint32_t j = 0u; j < pbk; ++j) {
                sfp_ld(1u, d_in + 0u);
                sfp_ld(3u, d_in + 4u);
                TTI_REPLAY(0u, 7u, 0u, 0u);
                sfp_ld(1u, d_in + 8u);
                sfp_ld(3u, d_in + 12u);
                tensix_instruction(rep_b_op);
                if (hmax_mode == 2u) {
                    emit_hmax2_suffix();
                }
                sfp_st(0u, d_out + 0u);

                sfp_ld(1u, d_in + 2u);
                sfp_ld(3u, d_in + 6u);
                TTI_REPLAY(0u, 7u, 0u, 0u);
                sfp_ld(1u, d_in + 10u);
                sfp_ld(3u, d_in + 14u);
                tensix_instruction(rep_b_op);
                if (hmax_mode == 2u) {
                    emit_hmax2_suffix();
                }
                sfp_st(0u, d_out + 2u);

                d_in += blk_stride;
                d_out += blk_stride;
            }
        } else {
            // Tail group (n_grp odd: 1..2 interleaved tokens at pk == n_full_q)
            const uint32_t wb = (pk < 4u) ? (224u + pk * 8u) : 480u;
            sfp_ld(4u, wb + 0u);
            sfp_ld(5u, wb + 4u);
            TTI_SFPMOV(0u, 9u, 6u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            if (hmax_mode == 1u) {
                sfpu_idx64_run_range<false, 1u>(phbase, blk_stride, pk, 0u, pbk, false);
            } else if (hmax_mode == 0u) {
                sfpu_idx64_run_range<false, 0u>(phbase, blk_stride, pk, 0u, pbk, false);
            } else {
                sfpu_idx64_run_range<false, 2u>(phbase, blk_stride, pk, 0u, pbk, false);
            }
        }
    };

    // Overlapped cross-half pipeline: FPU(batch b, half) interleaved with 1 full pack/k of SFPU(batch b-1, prev_half),
    // posting NC_SEM_FILLED immediately on k == n_packs - 1 so TRISC2 packs behind remaining k-slices!
    uint32_t half = 0u;
    bool has_prev = false;
    uint32_t prev_half = 0u;
    uint32_t prev_bk = 0u;
    for (uint32_t b = 0u; b < num_blks; b += B_k) {
        const uint32_t cur_bk = (num_blks - b < B_k) ? (num_blks - b) : B_k;
        sem_take_mth(NC_SEM_EMPTY);
        zeroacc_range(half * 16u, half * 16u + n_zero_tiles);
        const uint32_t hbase = half ? 256u : 0u;
        const uint32_t phbase = prev_half ? 256u : 0u;
        const uint32_t *ops = mvmul_ops[half];

        for (uint32_t k = 0u; k < 8u; ++k) {
            if (cur_bk == B_k) {
                uint32_t i = 0u;
                for (; i + 4u <= n_mvm; i += 4u) {
                    *(volatile uint32_t *)TENSIX_INST_BASE = ops[i + 0u];
                    *(volatile uint32_t *)TENSIX_INST_BASE = ops[i + 1u];
                    *(volatile uint32_t *)TENSIX_INST_BASE = ops[i + 2u];
                    *(volatile uint32_t *)TENSIX_INST_BASE = ops[i + 3u];
                }
                for (; i < n_mvm; ++i) {
                    *(volatile uint32_t *)TENSIX_INST_BASE = ops[i];
                }
            } else if (n_grp <= 8u) {
                for (uint32_t j = 0u; j < cur_bk; ++j) {
                    for (uint32_t g = 0u; g < n_grp; ++g) {
                        const bool last = (j + 1u == cur_bk && g + 1u == n_grp);
                        const uint32_t am = last ? 7u : ((g + 1u < n_grp) ? 3u : 6u);
                        tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, 0u, am, hbase + j * blk_stride + g * 8u));
                    }
                }
                for (uint32_t pad = cur_bk * n_grp; pad < 4u; ++pad) {
                    TTI_NOP;
                }
            } else {
                for (uint32_t j = 0u; j < cur_bk; ++j) {
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        const bool last0 = (j + 1u == cur_bk && g == 7u);
                        const uint32_t am = last0 ? 7u : ((g < 7u) ? 3u : 6u);
                        tensix_instruction(TT_OP_MVMUL(last0 ? 2u : 0u, 0u, am, hbase + j * blk_stride + g * 8u));
                    }
                }
                for (uint32_t j = 0u; j < cur_bk; ++j) {
                    const bool last1 = (j + 1u == cur_bk);
                    tensix_instruction(TT_OP_MVMUL(last1 ? 3u : 0u, 0u, last1 ? 7u : 6u, hbase + j * blk_stride + 64u));
                }
                if (cur_bk == 1u) {
                    TTI_NOP;
                }
            }

            if (has_prev && k < n_packs) {
                run_sfpu_pk(k, phbase, prev_bk);
                if (k + 1u == n_packs) {
                    sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
                }
                TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            }
        }
        has_prev = true;
        prev_half = half;
        prev_bk = cur_bk;
        half ^= 1u;
    }

    // Epilogue: finish SFPU on final batch's half and release it to TRISC2.
    const uint32_t phbase = prev_half ? 256u : 0u;
    for (uint32_t pk = 0u; pk < n_packs; ++pk) {
        run_sfpu_pk(pk, phbase, prev_bk);
    }
    sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
    mth_finish();
}

// ============================================================================
// 76. G=16 Single-Unpack Batched Sparse MQA (Step1 QK^T -> Step2 Softmax -> Step3 PV) - TRISC1
// ============================================================================
template<bool DoRne>
[[gnu::noinline, gnu::optimize("O3")]] static void sfpu_mqa_g16_scale_slice(uint32_t n_rg, uint32_t scale_base,
                                                                            uint32_t inited_mask = 0xFFu) {
    const uint32_t c_stride = n_rg * 8u;
    const uint32_t c2 = c_stride * 2u;
    const uint32_t c3 = c_stride * 3u;
    for (uint32_t r = 0u; r < c_stride; r += 4u) {
        if (((inited_mask >> (r >> 3)) & 1u) == 0u) {
            sfp_st(9u, r + 0u);
            sfp_st(9u, r + 2u);
            sfp_st(9u, c_stride + r + 0u);
            sfp_st(9u, c_stride + r + 2u);
            sfp_st(9u, c2 + r + 0u);
            sfp_st(9u, c2 + r + 2u);
            sfp_st(9u, c3 + r + 0u);
            sfp_st(9u, c3 + r + 2u);
            continue;
        }
        sfp_ld(4u, scale_base + r);
        // c = 0, 1 (4-way interleaved -> >= 3 cycles between SFPMUL and STOCH_RND/SFPSTORE!)
        sfp_ld(0u, r + 0u);
        sfp_ld(1u, r + 2u);
        sfp_ld(2u, c_stride + r + 0u);
        sfp_ld(3u, c_stride + r + 2u);
        TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
        TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
        TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
        TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
        if constexpr (DoRne) {
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 1u, 1u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 3u, 3u, 1u);
        }
        sfp_st(0u, r + 0u);
        sfp_st(1u, r + 2u);
        sfp_st(2u, c_stride + r + 0u);
        sfp_st(3u, c_stride + r + 2u);

        // c = 2, 3
        sfp_ld(0u, c2 + r + 0u);
        sfp_ld(1u, c2 + r + 2u);
        sfp_ld(2u, c3 + r + 0u);
        sfp_ld(3u, c3 + r + 2u);
        TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
        TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
        TTI_SFPMUL(2u, 4u, 9u, 2u, 0u);
        TTI_SFPMUL(3u, 4u, 9u, 3u, 0u);
        if constexpr (DoRne) {
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 1u, 1u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 9u, 3u, 3u, 1u);
        }
        sfp_st(0u, c2 + r + 0u);
        sfp_st(1u, c2 + r + 2u);
        sfp_st(2u, c3 + r + 0u);
        sfp_st(3u, c3 + r + 2u);
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void mqa_g16_step1_sfpu_mask_max(uint32_t hbase, uint32_t c_stride,
                                                                               uint32_t cur_bk, uint32_t q_start,
                                                                               uint32_t g_nt, const uint16_t *um_b) {
    // RWC_DST steps +4 per query row -> static TTI_SFPLOAD/SFPSTORE for Dst[192+r]/[194+r] and zero stack spills!
    // L3 = lut_even, L4 = lut_odd remain resident across all rows & blocks.
    const uint32_t n_rows = c_stride >> 2;
    const uint32_t q_lim = (q_start < g_nt) ? ((g_nt - q_start < n_rows) ? (g_nt - q_start) : n_rows) : 0u;
    const uint32_t base_ld_e = TT_OP_SFPLOAD(1u, 3u, 0u, hbase);
    const uint32_t base_st_e = TT_OP_SFPSTORE(1u, 3u, 0u, hbase);
    const uint32_t base_ld_o = TT_OP_SFPLOAD(7u, 3u, 0u, hbase + 2u);
    const uint32_t base_st_o = TT_OP_SFPSTORE(7u, 3u, 0u, hbase + 2u);
    for (uint32_t qi = 0u; qi < q_lim; ++qi) {
        const uint16_t *um_col = um_b + (q_start + qi);
        const uint32_t m0 = uint32_t(um_col[0u]);
        const uint32_t m1 = (cur_bk > 1u) ? uint32_t(um_col[16u]) : 0u;
        const uint32_t m2 = (cur_bk > 2u) ? uint32_t(um_col[32u]) : 0u;
        const uint32_t m3 = (cur_bk > 3u) ? uint32_t(um_col[48u]) : 0u;
        if ((m0 | m1 | m2 | m3) != 0u) {
            TTI_SFPLOAD(0u, 3u, 0u, 192u);
            TTI_SFPLOAD(6u, 3u, 0u, 194u);
            uint32_t off = 0u;
            for (uint32_t j = 0u; j < cur_bk; ++j, off += c_stride) {
                const uint32_t m = (j == 0u) ? m0 : ((j == 1u) ? m1 : ((j == 2u) ? m2 : m3));
                if (m == 0u) {
                    continue;
                }
                const uint32_t m_even = m & 0x5555u;
                const uint32_t m_odd = m & 0xAAAAu;
                if ((m_even != 0u && m_even != 0x5555u) || (m_odd != 0u && m_odd != 0xAAAAu)) {
                    emit_rt_op(TT_OP_SFPLOADI(5u, 2u, m));
                }
                if (m_even != 0u) {
                    emit_rt_op(base_ld_e + off);
                    if (m_even != 0x5555u) {
                        TTI_SFPAND(3u, 5u, 2u, 1u);
                        TTI_SFPENCC(3u, 0u, 0u, 10u);
                        TTI_SFPSETCC(0u, 2u, 0u, 6u);
                        TTI_SFPLOADI(1u, 0u, 0xF180u);
                        TTI_SFPENCC(0u, 0u, 0u, 10u);
                        emit_rt_op(base_st_e + off);
                    }
                    TTI_SFPSWAP(0u, 1u, 0u, 9u);
                    if (m_odd == 0u) {
                        TTI_SFPNOP;
                        TTI_SFPNOP;
                    }
                }
                if (m_odd != 0u) {
                    emit_rt_op(base_ld_o + off);
                    if (m_odd != 0xAAAAu) {
                        TTI_SFPAND(4u, 5u, 2u, 1u);
                        TTI_SFPENCC(3u, 0u, 0u, 10u);
                        TTI_SFPSETCC(0u, 2u, 0u, 6u);
                        TTI_SFPLOADI(7u, 0u, 0xF180u);
                        TTI_SFPENCC(0u, 0u, 0u, 10u);
                        emit_rt_op(base_st_o + off);
                    }
                    TTI_SFPSWAP(0u, 7u, 6u, 9u);
                    if (m_even == 0u) {
                        TTI_SFPNOP;
                        TTI_SFPNOP;
                    }
                }
            }
            TTI_SFPNOP;
            TTI_SFPNOP;
            TTI_SFPSTORE(0u, 3u, 0u, 192u);
            TTI_SFPSTORE(6u, 3u, 0u, 194u);
        }
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

[[gnu::noinline, gnu::optimize("O3")]] static void mqa_g16_step2b_exp(uint32_t slot_base, uint32_t c_stride,
                                                                      uint32_t cur_n, uint32_t q_start, uint32_t g_nt,
                                                                      const uint16_t *um_b) {
    // RWC_DST steps +4 per query row; contiguous B_2b <= 4 blocks packed at stride c_stride in slot_base!
    // Single-pass lazy m_new/sum load (zero double um16 scan!) + 18-op fused log2 degree-3 REPLAY(0,18)!
    const uint32_t n_rows = c_stride >> 2;
    const uint32_t base_ld_e = TT_OP_SFPLOAD(0u, 3u, 0u, slot_base);
    const uint32_t base_st_e = TT_OP_SFPSTORE(2u, 3u, 0u, slot_base);
    const uint32_t base_z_e = TT_OP_SFPSTORE(9u, 3u, 0u, slot_base);
    for (uint32_t qi = 0u; qi < n_rows; ++qi) {
        const uint32_t q_abs = q_start + qi;
        if (q_abs >= g_nt) {
            uint32_t off = 0u;
            for (uint32_t j = 0u; j < cur_n; ++j, off += c_stride) {
                emit_rt_op(base_z_e + off);
                emit_rt_op(base_z_e + off + 2u);
            }
            TTI_INCRWC(0u, 4u, 0u, 0u);
            continue;
        }
        const uint16_t *um_col = um_b + q_abs;
        bool loaded = false;
        uint32_t off = 0u;
        for (uint32_t j = 0u; j < cur_n; ++j, off += c_stride) {
            const uint32_t mj = uint32_t(um_col[j * 16u]);
            if (mj == 0u) {
                emit_rt_op(base_z_e + off);
                emit_rt_op(base_z_e + off + 2u);
                continue;
            }
            if (!loaded) {
                TTI_SFPLOAD(6u, 3u, 0u, 2u); // L6 = m_new * log2(e) (stored in unused ODD cols Dst[0+r+2])
                TTI_SFPLOAD(5u, 3u, 0u, 0u); // L5 = running 8-lane partial column sum
                loaded = true;
            }
            if ((mj & 0x5555u) == 0u) {
                emit_rt_op(base_z_e + off);
            } else {
                emit_rt_op(base_ld_e + off);
                TTI_REPLAY(0u, 18u, 0u, 0u);
                emit_rt_op(base_st_e + off);
                TTI_SFPADD(10u, 5u, 2u, 5u, 0u);
            }
            if ((mj & 0xAAAAu) == 0u) {
                emit_rt_op(base_z_e + off + 2u);
            } else {
                emit_rt_op(base_ld_e + off + 2u);
                TTI_REPLAY(0u, 18u, 0u, 0u);
                emit_rt_op(base_st_e + off + 2u);
                TTI_SFPADD(10u, 5u, 2u, 5u, 0u);
            }
        }
        if (loaded) {
            TTI_SFPNOP;
            TTI_SFPSTORE(5u, 3u, 0u, 0u);
        }
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_g16_merge_trisc1(volatile NcPfMixerDesc &d,
                                                                                uint32_t seq, uint32_t n_rg) {
    const uint32_t K = d.p0;
    const uint32_t c_stride = n_rg * 8u;
    while (d.sem_init_done != seq) {
        FENCE();
    }
    mth_init();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    nc_dsa_trisc::record_exp_neg_replay0();

    // Phase A1: m = max_k(m_k), then in-place e_k = exp(m_k - m) -> Dst[k*64 .. k*64+63]
    sem_take_mth(NC_SEM_P_PACKED);
    for (uint32_t r = 0u; r < c_stride; r += 4u) {
        sfp_ld(0u, r);
        for (uint32_t k = 1u; k < K; ++k) {
            sfp_ld(1u, k * 64u + r);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPNOP;
            TTI_SFPNOP;
        }
        TTI_SFPMOV(0u, 0u, 7u, 2u);
        for (uint32_t k = 0u; k < K; ++k) {
            sfp_ld(5u, k * 64u + r);
            TTI_SFPADD(10u, 5u, 7u, 0u, 2u);
            TTI_SFPNOP;
            TTI_REPLAY(0u, 20u, 0u, 0u);
            TTI_SFPNOP;
            sfp_st(2u, k * 64u + r);
        }
    }
    sem_post_sync(WAIT_SFPU, NC_SEM_PHASE_A_DONE);

    // Phase A2: l_tot = sum_k(e_k * l_k) -> Dst[448..511], then w_k = e_k / l_tot -> Dst[192 + k*64] (resident!)
    for (uint32_t k = 0u; k < K; ++k) {
        sem_take_mth(NC_SEM_P_PACKED);
        const uint32_t eb = k * 64u;
        for (uint32_t r = 0u; r < c_stride; r += 4u) {
            sfp_ld(3u, eb + r);
            sfp_ld(4u, 384u + r);
            if (k == 0u) {
                TTI_SFPMUL(3u, 4u, 9u, 0u, 0u);
            } else {
                sfp_ld(0u, 448u + r);
                TTI_SFPMAD(3u, 4u, 0u, 0u, 0u);
            }
            TTI_SFPNOP;
            sfp_st(0u, 448u + r);
        }
        if (k + 1u < K) {
            sem_post_sync(WAIT_SFPU, NC_SEM_PHASE_A_DONE);
        }
    }
    for (uint32_t r = 0u; r < c_stride; r += 4u) {
        sfp_ld(0u, 448u + r);
        sfpu_recip_nr2_l0_to_l1();
        for (int32_t k = int32_t(K) - 1; k >= 0; --k) {
            const uint32_t ku = uint32_t(k);
            sfp_ld(2u, ku * 64u + r);
            TTI_SFPMUL(2u, 1u, 9u, 2u, 0u);
            TTI_SFPNOP;
            sfp_st(2u, 192u + ku * 64u + r);
        }
    }
    sem_post_sync(WAIT_SFPU, NC_SEM_BLK_FREE);

    // Phase B: 16 faces of O_out = bf16_rne(sum_k w_k * O_k) into double-buffered Dst[0..63]/[64..127]
    for (uint32_t f = 0u; f < 16u; ++f) {
        const uint32_t out_sb = (f & 1u) ? 64u : 0u;
        sem_take_mth(NC_SEM_EMPTY);
        for (uint32_t k = 0u; k < K; ++k) {
            sem_take_mth(NC_SEM_P_PACKED);
            const uint32_t wb = 192u + k * 64u;
            const bool last_k = (k + 1u == K);
            for (uint32_t r = 0u; r < c_stride; r += 4u) {
                sfp_ld(4u, wb + r);
                sfp_ld(2u, 128u + r);
                sfp_ld(3u, 128u + r + 2u);
                if (k == 0u) {
                    TTI_SFPMUL(2u, 4u, 9u, 0u, 0u);
                    TTI_SFPMUL(3u, 4u, 9u, 1u, 0u);
                } else {
                    sfp_ld(0u, out_sb + r);
                    sfp_ld(1u, out_sb + r + 2u);
                    TTI_SFPMAD(2u, 4u, 0u, 0u, 0u);
                    TTI_SFPMAD(3u, 4u, 1u, 1u, 0u);
                }
                TTI_SFPNOP;
                if (last_k) {
                    TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 9u, 1u, 1u, 1u);
                    TTI_SFPNOP;
                }
                sfp_st(0u, out_sb + r);
                sfp_st(1u, out_sb + r + 2u);
            }
            if (!(f == 15u && last_k)) {
                sem_post_sync(WAIT_SFPU, NC_SEM_PHASE_A_DONE);
            }
        }
        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
    }
    mth_finish();
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_dsa_mqa_g16_trisc1() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t p_cnt = d.p0;
    const uint32_t mode = d.mode;
    const uint32_t n_rg = d.p1 & 0xFFu;
    if ((mode & 128u) != 0u) {
        run_dsa_mqa_g16_merge_trisc1(d, seq, n_rg);
        return;
    }
    const uint32_t norm_bf16 = mode & 1u;
    const uint32_t load_state = mode & 2u;
    const uint32_t n_ph = ((mode & 16u) != 0u) ? 4u : 2u; // HiFi2 default (matches 53u/64u!); bit4 = HiFi4!
    const bool prof_mqa = ((mode & 64u) != 0u);
    const uint32_t rg_start = (d.p1 >> 16) & 0xFFu;
    const uint32_t g_nt = d.p3;
    const uint32_t q_start = rg_start * 2u;
    const uint32_t rg_inited = (mode & 32u) ? ((mode >> 8) & 0xFFu) : (load_state ? 0xFFu : 0u);
    const uint32_t local_inited = (rg_inited >> rg_start) & ((1u << n_rg) - 1u);
    const bool any_inited = (local_inited != 0u);
    if (p_cnt == 0u && !(any_inited && norm_bf16)) {
        return;
    }
    const auto *um16 = (const uint16_t *)(uintptr_t)d.addr5;
    const uint32_t c_stride = n_rg * 8u;
    const uint32_t B_k = (n_rg <= 6u) ? 4u : 3u;
    const uint32_t rep_len_s1 = B_k * n_rg - 1u;
    const uint32_t tail_dst_s1 = (B_k - 1u) * c_stride + (n_rg - 1u) * 8u;
    const uint32_t rep_op_s1 = TT_OP_REPLAY(0u, rep_len_s1, 0u, 0u);
    const uint32_t tail_fid_s1 = TT_OP_MVMUL(0u, 0u, 4u, tail_dst_s1);
    const uint32_t tail_end_s1 = TT_OP_MVMUL(3u, 0u, 7u, tail_dst_s1);

    const uint32_t rep_len_s3 = 4u * n_rg - 1u;
    const uint32_t tail_dst_s3 = 3u * c_stride + (n_rg - 1u) * 8u;
    const uint32_t rep_op_s3 = TT_OP_REPLAY(0u, rep_len_s3, 0u, 0u);
    const uint32_t tail_fid_s3 = TT_OP_MVMUL(0u, 0u, 4u, tail_dst_s3);
    const uint32_t tail_end_s3 = TT_OP_MVMUL(3u, 0u, 7u, tail_dst_s3);

    auto record_bk_nrg_replay = [&](uint32_t nb) {
        tensix_instruction(TT_OP_REPLAY(0u, nb * n_rg - 1u, 0u, 1u));
        for (uint32_t j = 0u; j < nb; ++j) {
            for (uint32_t g = 0u; g < n_rg; ++g) {
                if (j + 1u == nb && g + 1u == n_rg) {
                    break;
                }
                const uint32_t am = (g + 1u < n_rg) ? 3u : 6u;
                tensix_instruction(TT_OP_MVMUL(0u, 0u, am, j * c_stride + g * 8u));
            }
        }
        nc_gdp_trisc::wait_tensix(WAIT_FPU);
    };

    while (d.sem_init_done != seq) {
        FENCE();
    }

    mth_init();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    auto sfpu_max_l0_l1_bh = []() {
        TTI_SFPSWAP(0u, 1u, 0u, 9u); // Blackhole SFPSWAP has 2-cycle latency -> 2 SFPNOPs!
        TTI_SFPNOP;
        TTI_SFPNOP;
    };

    if (p_cnt > 0u) {
        const uint32_t tp_s1_0 = prof_mqa ? PHYS_RD32(0xFFB121F0u) : 0u;
        // Fused Step 1+2a: Q@K^T + In-Dst SFPU Hardware Mask + Running Even/Odd Col-Max in Dst[192..255]!
        // Eliminates 100% of Step 2a S_buf unpack (96 KiB) AND 100% of Step 2b SFPU masking!
        record_bk_nrg_replay(B_k);
        sfp_ld(3u, 448u);              // L3 = lut_even (cols 0,2,4,6,8,10,12,14) — resident all of Step 1!
        sfp_ld(4u, 450u);              // L4 = lut_odd  (cols 1,3,5,7,9,11,13,15) — resident all of Step 1!
        TTI_SFPLOADI(0u, 0u, 0xDB00u); // -2^55 (scaled by 0.0625 == -2^51!)
        for (uint32_t r = 0u; r < c_stride; r += 4u) {
            sfp_st(0u, 192u + r);
            sfp_st(0u, 194u + r);
        }
        uint32_t half = 0u;
        for (uint32_t b = 0u; b < p_cnt; b += B_k) {
            const uint32_t cur_bk = (p_cnt - b < B_k) ? (p_cnt - b) : B_k;
            const uint32_t hbase = half ? 256u : 0u;
            const uint32_t zb0 = half ? 16u : 0u;
            const uint32_t n_z = (cur_bk * c_stride + 15u) >> 4; // <= 12 tiles -> preserves Dst[192..255] & [448..511]!
            sem_take_mth(NC_SEM_EMPTY);
            for (uint32_t z = 0u; z < n_z; ++z) {
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb0 + z));
            }
            dsa_set_rwc_dst_half(half);
            if (cur_bk == B_k) {
                for (uint32_t k = 0u; k < 16u; ++k) {
                    for (uint32_t ph = 0u; ph < n_ph; ++ph) {
                        tensix_instruction(rep_op_s1);
                        tensix_instruction((ph + 1u < n_ph) ? tail_fid_s1 : tail_end_s1);
                    }
                }
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) {
                    for (uint32_t ph = 0u; ph < n_ph; ++ph) {
                        for (uint32_t j = 0u; j < cur_bk; ++j) {
                            for (uint32_t g = 0u; g < n_rg; ++g) {
                                const bool last_jg = (j + 1u == cur_bk && g + 1u == n_rg);
                                const bool last_ph = (ph + 1u == n_ph);
                                const uint32_t clr = (last_jg && last_ph) ? 3u : 0u;
                                const uint32_t am = last_jg ? (last_ph ? 7u : 4u) : ((g + 1u < n_rg) ? 3u : 6u);
                                tensix_instruction(TT_OP_MVMUL(clr, 0u, am, j * c_stride + g * 8u));
                            }
                        }
                        for (uint32_t pad = cur_bk * n_rg; pad < 4u; ++pad) {
                            TTI_NOP;
                        }
                    }
                }
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);

            mqa_g16_step1_sfpu_mask_max(hbase, c_stride, cur_bk, q_start, g_nt, um16 + b * 16u);
            sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
            half ^= 1u;
        }

        // Wait for TRISC2 to finish packing ALL masked S_buf + TRISC0 to load m_old (Dst[0..]) & l_old (Dst[320..])!
        sem_take_mth(NC_SEM_P_PACKED);
        uint32_t tp_s2a_0 = 0u;
        if (prof_mqa) {
            sync_riscv_after_sem();
            tp_s2a_0 = PHYS_RD32(0xFFB121F0u);
            *(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F0u) = tp_s2a_0 - tp_s1_0;
        }

        // Step 2a-mini: Reduce Dst[192+r] / Dst[194+r] -> m_new, alpha, l_old*alpha (ZERO S_buf unpack!)
        nc_dsa_trisc::record_exp_neg_replay0();
        TTI_SFPLOADI(7u, 0u, 0x3D80u); // L7 = 1/sqrt(256) = 0.0625f (preserved by REPLAY(0,20)!)
        for (uint32_t r = 0u; r < c_stride; r += 4u) {
            sfp_ld(0u, 192u + r);
            sfp_ld(1u, 194u + r);
            sfpu_max_l0_l1_bh();
            nc_dsa_trisc::sfpu_hmax8_l0();   // 1x per query row across entire batch!
            TTI_SFPNOP;                      // Complete 2-cycle latency after hmax8 final SFPSWAP!
            const bool inited_r = (((local_inited >> (r >> 3)) & 1u) != 0u);
            if (inited_r) {
                sfp_ld(1u, 0u + r);          // L1 = m_old
            } else {
                TTI_SFPLOADI(1u, 0u, 0xD900u); // -2^51 = m_init
            }
            TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);  // L0 = m_raw * 0.0625f
            TTI_SFPMOV(0u, 1u, 5u, 2u);      // L5 = m_old
            TTI_SFPNOP;                      // >= 2 cycles between SFPMUL(L0) and SFPSWAP(L0, L1)
            sfpu_max_l0_l1_bh();             // L0 = m_new (2 SFPNOPs before reading L0!)
            TTI_SFPMOV(0u, 0u, 6u, 2u);      // L6 = m_new
            sfp_st(6u, 64u + r);
            TTI_SFPMUL(6u, 11u, 9u, 1u, 0u); // L1 = m_new * log2(e) (L11 = log2(e) during Step 2a-mini!)
            TTI_SFPNOP;
            sfp_st(1u, 2u + r);              // Store m_new * log2(e) in unused ODD cols Dst[0+r+2] (never packed!)
            TTI_SFPMOV(0u, 9u, 1u, 2u);      // L1 = 0.0f
            sfp_st(1u, 0u + r);              // Zero Dst[0 + r] for Step 2b 8-lane partial column sum!
            if (inited_r) {
                TTI_SFPADD(10u, 5u, 6u, 0u, 2u); // L0 = m_old - m_new <= 0
                TTI_REPLAY(0u, 20u, 0u, 0u);     // L2 = alpha = exp(m_old - m_new) (exact degree-4!)
                sfp_st(2u, 256u + r);
                sfp_ld(1u, 320u + r);
                TTI_SFPMUL(1u, 2u, 9u, 1u, 0u); // l_old * alpha
                TTI_SFPNOP;
                sfp_st(1u, 320u + r);
            } else {
                sfp_st(9u, 256u + r);
                sfp_st(9u, 320u + r);
            }
        }
        // Record 18-op fused log2-domain degree-3 REPLAY(0,18) for Step 2b (rel_err < 3e-4 << 3.9e-3 BF16 ULP, 0 SFPLOADI!):
        // L7 = 0.0625 * log2(e), L6 = m_new * log2(e), L11 = c3, L12 = 1.5*2^23, L13 = c2, L14 = c1.
        sfpu_load_imm32(0u, 0x3D635847u);
        TTI_SFPCONFIG(0u, 11u, 0u); // L11 = c3 = ln(2)^3 / 6 = 0.05550411f
        sfpu_load_imm32(7u, 0x3DB8AA3Bu); // L7 = 0.0625 * log2(e) = 0.09016844f
        TTI_REPLAY(0u, 18u, 0u, 1u);
        TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
        TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
        TTI_SFPMOV(0u, 0u, 1u, 0u);
        TTI_SFPADDI(0x42FAu, 1u, 0u);
        TTI_SFPMOV(0u, 9u, 2u, 2u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPIADD(4095u, 1u, 1u, 9u);
        TTI_SFPADD(10u, 0u, 12u, 1u, 0u);
        TTI_SFPADD(10u, 1u, 12u, 3u, 2u);
        TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
        TTI_SFPMAD(11u, 0u, 13u, 4u, 0u);
        TTI_SFPMAD(4u, 0u, 14u, 4u, 0u);
        TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
        TTI_SFPIADD(127u, 1u, 1u, 5u);
        TTI_SFPSETEXP(0u, 9u, 1u, 0u);
        TTI_SFPMUL(1u, 0u, 9u, 2u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 2u, 1u);

        sem_post_sync(WAIT_SFPU, NC_SEM_BLK_FREE);
        uint32_t tp_s2b_0 = 0u;
        if (prof_mqa) {
            sync_riscv_after_sem();
            tp_s2b_0 = PHYS_RD32(0xFFB121F0u);
            *(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F4u) = tp_s2b_0 - tp_s2a_0;
        }

        // Step 2b: Contiguous B_2b <= 4 bursts on ALREADY-MASKED S_buf + dead-half skip!
        const uint32_t B_2b = (n_rg <= 4u) ? 4u : 2u;
        uint32_t burst_idx = 0u;
        for (uint32_t b = 0u; b < p_cnt; b += B_2b, ++burst_idx) {
            const uint32_t cur_n = (p_cnt - b < B_2b) ? (p_cnt - b) : B_2b;
            const uint32_t slot_base = (burst_idx & 1u) ? 384u : 128u;
            sem_take_mth(NC_SEM_P_PACKED);
            mqa_g16_step2b_exp(slot_base, c_stride, cur_n, q_start, g_nt, um16 + b * 16u);
            sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
            if (b + B_2b < p_cnt) {
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            }
        }

        // 1x hsum8 per query row -> l_new = l_old*alpha + rowsum(P), plus direct inv_l if norm_bf16!
        for (uint32_t r = 0u; r < c_stride; r += 4u) {
            sfp_ld(0u, 0u + r);
            nc_dsa_trisc::sfpu_hsum8_l0();
            sfp_ld(1u, 320u + r);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPNOP;
            if (norm_bf16 != 0u) {
                sfpu_recip_nr2_l0_to_l1();
                sfp_st(1u, 320u + r);
            } else {
                sfp_st(0u, 320u + r);
            }
        }
        sem_post_sync(WAIT_SFPU, NC_SEM_FILLED);
        if (prof_mqa) {
            sync_riscv_after_sem();
            *(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F8u) = PHYS_RD32(0xFFB121F0u) - tp_s2b_0;
        }
    } else {
        if (prof_mqa) {
            *(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F0u) = 0u;
            *(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F4u) = 0u;
            *(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2F8u) = 0u;
        }
        // p_cnt == 0 && any_inited && norm_bf16: compute inv_l in Dst[320..383]
        sem_take_mth(NC_SEM_P_PACKED);
        for (uint32_t r = 0u; r < c_stride; r += 4u) {
            if (((local_inited >> (r >> 3)) & 1u) != 0u) {
                sfp_ld(0u, 320u + r);
                sfpu_recip_nr2_l0_to_l1();
                sfp_st(1u, 320u + r);
            } else {
                sfp_st(9u, 320u + r);
            }
        }
        sem_post_sync(WAIT_SFPU, NC_SEM_PHASE_A_DONE);
    }

    // Step 3: P @ V across 4 dv=64 slices (O_slice in Dst[0..255], alpha in Dst[256..319], inv_l in Dst[320..383])!
    const uint32_t tp_s3_0 = prof_mqa ? PHYS_RD32(0xFFB121F0u) : 0u;
    if (p_cnt > 0u) {
        record_bk_nrg_replay(4u);
    }
    for (uint32_t dv = 0u; dv < 4u; ++dv) {
        sem_take_mth(NC_SEM_P_PACKED);
        if (any_inited) {
            if (p_cnt > 0u) {
                sfpu_mqa_g16_scale_slice<false>(n_rg, 256u, local_inited);
                TTI_STALLWAIT(STALL_MATH | STALL_SYNC, WAIT_SFPU);
            }
        } else {
            TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
        }

        if (p_cnt > 0u) {
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t b = 0u; b < p_cnt; ++b) {
                for (uint32_t ph = 0u; ph < n_ph; ++ph) {
                    tensix_instruction(rep_op_s3);
                    tensix_instruction((ph + 1u < n_ph) ? tail_fid_s3 : tail_end_s3);
                }
            }
        }

        if (norm_bf16 != 0u) {
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            sfpu_mqa_g16_scale_slice<true>(n_rg, 320u, (p_cnt > 0u) ? 0xFFu : local_inited);
        }
        sem_post_sync(WAIT_FPU | WAIT_SFPU, NC_SEM_FILLED);
    }

    mth_finish();
    if (prof_mqa) {
        *(volatile uint32_t *)(NC_PF_PROF_DETAIL_ADDR + 0x2FCu) = PHYS_RD32(0xFFB121F0u) - tp_s3_0;
        FENCE();
    }
}
#endif // NC_PF_ENABLE_DSA_FAST

#elif NC_TRISC_IDX == 2

static inline void sem_take_pck(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

static inline void pack_1row_single(uint32_t dst_row, uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row));
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
}

// Unrolled hardware-strided PACR body (assumes cfg 70/12/13 & C16[38]=1 already programmed ONCE for Stage 1!).
[[gnu::noinline, gnu::optimize("O2")]] static void pack_face_strided_f32in_body(uint32_t dst_lo, uint32_t out_base) {
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t y_base = (dst_lo + half * 64u) >> 2;
        for (uint32_t f = 0u; f < 4u; ++f) {
            TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
            set_base_pipelined(L1Base::Pack, out_base + (half * 4u + f) * 1024u);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, y_base));
            tensix_instruction(TT_OP_SETADC(4u, 0u, 2u, f));
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        }
    }
}

// ============================================================================
// 50. Zero-DRAM-Spill WY-GDP Phase 1 (B=16, L=48, FP32->TF32 HiFi4) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static void run_gdp_wy_p1_trisc2() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t l_bundle = d.addr3;
    const uint32_t l_ws = d.addr4;

    nc_gdp_trisc::pack_set_fmt(false, false); // FP32 output for Stage 0 (CFG_REG[1] set by TRISC0!)
    while (d.sem_init_done != seq) {
        FENCE();
    }

    // Stage 0: pack E_tok[16,16] FP32, exp_aux[4,16] FP32, and meta exp(G_end)[16] FP32!
    sem_take_pck(NC_SEM_FILLED);
    nc_dsa_trisc::pack_n_blocks(0u, 4u, l_ws + kW2WsETokOff);
    nc_dsa_trisc::pack_n_blocks(16u, 1u, l_ws + kW2WsExpAuxOff);
    pack_1row_single(18u, l_bundle + kW2WyMetaOff);
    wait_tensix(WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

    // Stage 1: Program strided-pack cfg ONCE for all 4 v iterations (11 calls -> 1 cfg + unrolled 16x PACR!)
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    wrcfg_reg(70u, 0x00000001u);
    wrcfg_reg(12u, 256u << 16);
    wrcfg_reg(13u, 64u);
    TTI_SETC16(38u, 0x0001u);
    for (uint32_t v = 0u; v < 4u; ++v) {
        sem_take_pck(NC_SEM_FILLED);
        if (v == 0u) {
            pack_face_strided_f32in_body(0u, l_ws + kW2WsQOff);
            pack_face_strided_f32in_body(128u, l_bundle + kW2WyQscOff);
        } else {
            pack_face_strided_f32in_body(0u, l_ws + kW2WsKOff + (v - 1u) * 8192u);
            pack_face_strided_f32in_body(256u, l_ws + kW2WsKscOff + (v - 1u) * 8192u);
            pack_face_strided_f32in_body(128u, l_bundle + kW2WyKendOff + (v - 1u) * 8192u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    TTI_SETC16(38u, 0x0004u);
    wrcfg_reg(12u, 64u << 16);
    wrcfg_reg(13u, 0u);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);

    // Stage 2: Double-buffered pack V_sc^T [8 sl8][3 rb][8x16] FP32 (Dst[0..47] vs Dst[256..303])
    for (uint32_t cb_v = 0u; cb_v < 4u; ++cb_v) {
        sem_take_pck(NC_SEM_FILLED);
        const uint32_t db = (cb_v & 1u) ? 256u : 0u;
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t sl8 = cb_v * 2u + half;
            for (uint32_t rb = 0u; rb < 3u; ++rb) {
                nc_dsa_trisc::pack_n_blocks(db + rb * 16u + half * 8u, 2u,
                                            l_ws + kW2WsVscTOff + (sl8 * 3u + rb) * 512u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }

    // Stage 3: Double-buffered pack Schur [D2,B2,B4,B8] (Dst[256..319]), A_off, and M (Dst[0..31] vs Dst[32..63])!
    uint32_t off_idx = 0u;
    uint32_t blk = 0u;
    for (uint32_t rb = 0u; rb < 4u; ++rb) {
        const uint32_t nb_end = (rb < 3u) ? (rb + 1u) : 3u;
        for (uint32_t nb = 0u; nb < nb_end; ++nb) {
            sem_take_pck(NC_SEM_FILLED);
            const uint32_t fdb = (blk & 1u) ? 32u : 0u;
            if (rb < 3u && rb == nb) {
                nc_dsa_trisc::pack_n_blocks(256u, 16u, l_ws + kW2WsADiagOff + rb * 4096u);
            } else if (rb < 3u) {
                const uint32_t dst = l_ws + kW2WsAOffOff + (off_idx++) * 1024u;
                nc_dsa_trisc::pack_n_blocks(fdb + 0u, 2u, dst);
                nc_dsa_trisc::pack_n_blocks(fdb + 16u, 2u, dst + 512u);
            } else {
                const uint32_t dst = l_bundle + kW2WyMOff + nb * 1024u;
                nc_dsa_trisc::pack_n_blocks(fdb + 0u, 2u, dst);
                nc_dsa_trisc::pack_n_blocks(fdb + 16u, 2u, dst + 512u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
            ++blk;
        }
    }

    // Stage 4a: 3-way batched pack (12 contiguous blocks per burst -> 6 bursts instead of 18!)
    const uint32_t tmp0_base = l_ws + kW2WsEMulOff;
    const uint32_t tmp1_base = l_ws + kW2WsEMulOff + 3072u;
    for (uint32_t lv = 0u; lv < 3u; ++lv) {
        sem_take_pck(NC_SEM_FILLED);
        nc_dsa_trisc::pack_n_blocks(0u, 12u, tmp0_base);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

        sem_take_pck(NC_SEM_FILLED);
        nc_dsa_trisc::pack_n_blocks(0u, 12u, (lv == 2u) ? (l_ws + kW2WsTOff) : tmp1_base);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }

    // Stage 4b: 4 batched Schur complement packs (tmp0[0..1], T10+T21, tmp0[0], T20)
    sem_take_pck(NC_SEM_FILLED);
    nc_dsa_trisc::pack_n_blocks(0u, 8u, tmp0_base);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

    sem_take_pck(NC_SEM_FILLED);
    nc_dsa_trisc::pack_n_blocks(0u, 8u, l_ws + kW2WsTOff + 3u * 1024u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

    sem_take_pck(NC_SEM_FILLED);
    nc_dsa_trisc::pack_n_blocks(0u, 4u, tmp0_base);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

    sem_take_pck(NC_SEM_FILLED);
    nc_dsa_trisc::pack_n_blocks(0u, 4u, l_ws + kW2WsTOff + 5u * 1024u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

    // Stage 5: Double-buffered pack W[3 rb][8 nb][16x16] FP32 (Dst[0..63] vs Dst[256..319])
    uint32_t s5 = 0u;
    for (uint32_t rb = 0u; rb < 3u; ++rb) {
        for (uint32_t nq = 0u; nq < 2u; ++nq) {
            sem_take_pck(NC_SEM_FILLED);
            nc_dsa_trisc::pack_n_blocks((s5 & 1u) ? 256u : 0u, 16u,
                                        l_bundle + kW2WyWOff + (rb * 8u + nq * 4u) * 1024u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
            ++s5;
        }
    }

    // Stage 6: Double-buffered pack U^T[16 sl4][3 nb][4x16] FP32 (Dst[0..23] vs Dst[256..279])
    for (uint32_t sl8 = 0u; sl8 < 8u; ++sl8) {
        sem_take_pck(NC_SEM_FILLED);
        const uint32_t db = (sl8 & 1u) ? 256u : 0u;
        const uint32_t sl4_a = sl8 * 2u;
        const uint32_t sl4_b = sl4_a + 1u;
        for (uint32_t nb = 0u; nb < 3u; ++nb) {
            nc_dsa_trisc::pack_n_blocks(db + nb * 8u + 0u, 1u, l_bundle + kW2WyUTOff + sl4_a * 768u + nb * 256u);
            nc_dsa_trisc::pack_n_blocks(db + nb * 8u + 4u, 1u, l_bundle + kW2WyUTOff + sl4_b * 768u + nb * 256u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }

    // Wait for TRISC0 cleanup before restoring default FP32 CFG_REG[1] & cfg(70)!
    sem_take_pck(NC_SEM_BLK_FREE);
    nc_gdp_trisc::pack_set_fmt(false, true);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// ============================================================================
// 51. 96-Core WY-GDP Phase 2 (dv_s=4, Resident FP32 S[4,128], HiFi4 TF32) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_wy_p2_trisc2() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t n_win = d.p0;
    const uint32_t l_st_fp32 = d.addr0;
    const uint32_t l_oall = d.addr2;
    const uint32_t l_st_bf16 = d.addr3;
    const uint32_t l_delta = d.addr4;

    nc_gdp_trisc::pack_set_fmt(false, false); // FP32 cfg(70) for ENTIRE super-batch loop (ZERO format switches!)
    while (d.sem_init_done != seq) {
        FENCE();
    }

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        // 1. Pack Delta^T [3 nb x 8x16] FP32 (6 blocks = 1,536 B) -> l_delta
        sem_take_pck(NC_SEM_FILLED);
        nc_dsa_trisc::pack_n_blocks(0u, 6u, l_delta);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));

        // 2. Pack RNE-rounded O_s^T [4 x 16] FP32 (256 B) -> l_st_bf16 scratch, copy upper-16 -> l_oall (hidden in C2!)
        sem_take_pck(NC_SEM_FILLED);
        nc_dsa_trisc::pack_n_blocks(24u, 1u, l_st_bf16);
        wait_tensix(WAIT_PACK);
        FENCE();
        const auto *__restrict__ o_f32 = (const uint32_t *)(uintptr_t)l_st_bf16;
        auto *__restrict__ o_bf16 = (uint32_t *)(uintptr_t)(l_oall + wi * 128u);
        for (uint32_t i = 0u; i < 32u; i += 4u) {
            const uint32_t a0 = o_f32[i * 2u + 0u];
            const uint32_t b0 = o_f32[i * 2u + 1u];
            const uint32_t a1 = o_f32[i * 2u + 2u];
            const uint32_t b1 = o_f32[i * 2u + 3u];
            const uint32_t a2 = o_f32[i * 2u + 4u];
            const uint32_t b2 = o_f32[i * 2u + 5u];
            const uint32_t a3 = o_f32[i * 2u + 6u];
            const uint32_t b3 = o_f32[i * 2u + 7u];
            o_bf16[i + 0u] = (a0 >> 16) | (b0 & 0xFFFF0000u);
            o_bf16[i + 1u] = (a1 >> 16) | (b1 & 0xFFFF0000u);
            o_bf16[i + 2u] = (a2 >> 16) | (b2 & 0xFFFF0000u);
            o_bf16[i + 3u] = (a3 >> 16) | (b3 & 0xFFFF0000u);
        }

        // 3. Pack updated FULL FP32 S_s (Dst[256..319], 4,096 B) directly -> l_st_fp32!
        sem_take_pck(NC_SEM_FILLED);
        nc_dsa_trisc::pack_n_blocks(256u, 16u, l_st_fp32);
        if (wi + 1u < n_win) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        }
    }

    // Wait for TRISC0 cleanup; l_st_fp32 already holds exact updated FP32 S_s and CFG_REG[1] is already FP32!
    sem_take_pck(NC_SEM_EMPTY);
    nc_gdp_trisc::pack_set_fmt(false, true);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = n_win;
    FENCE();
}

#ifdef NC_PF_ENABLE_DSA_FAST
// ============================================================================
// 52. LoFi 1-Phase DSA Indexer (up to 24 queries, scores only) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_bmm_trisc2() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    if (num_blks == 0u) {
        d.out_ready = seq;
        FENCE();
        return;
    }
    const uint32_t n_packs = (d.p1 + 1u) >> 1;
    const uint32_t out_l1 = d.addr2;
    const uint32_t out_stride = d.p3;

    nc_dsa_trisc::pack_set_fmt(false);
    while (d.sem_init_done != seq) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        sem_take_pck(NC_SEM_FILLED);
        const uint32_t out_dst = half ? 432u : 400u;
        nc_dsa_trisc::pack_n_blocks(out_dst, n_packs, out_l1 + s * out_stride);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        half ^= 1u;
    }
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// ============================================================================
// 53. HiFi2 2-Phase Sparse MQA (BF16 P, resident Dst Acc) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_fast_trisc2() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    const uint32_t mode = d.mode;
    const uint32_t norm_bf16 = mode & 1u;
    const uint32_t load_state = mode & 2u;
    const uint32_t save_state = mode & 4u;
    const uint32_t batch_mode = mode & 8u;
    if (num_blks == 0u && !(load_state && norm_bf16)) {
        d.out_ready = seq;
        FENCE();
        return;
    }
    const uint32_t n_grp = d.p1;
    const uint32_t out_l1 = d.addr2;
    const uint32_t p_l1 = d.addr4;
    const auto *batch_info = (const uint32_t *)(uintptr_t)d.addr5;
    volatile uint32_t *alpha_mb = (volatile uint32_t *)(uintptr_t)(p_l1 + 2048u);

    nc_dsa_trisc::pack_set_fmt(false); // FP32 pack for exact FP32->TF32 P!
    while (d.sem_init_done != seq) {
        FENCE();
    }

    uint32_t seen_mask = (mode >> 4) & 3u;
    for (uint32_t s = 0u; s < num_blks; ++s) {
        sem_take_pck(NC_SEM_FILLED);
        uint32_t flags;
        if (batch_mode != 0u) {
            flags = batch_info[s] & 0xFFu;
        } else {
            while (d.w_ready <= s) {
                FENCE();
            }
            flags = d.slot_flags[s & 3u];
        }
        const uint32_t raw_rg = (flags >> 2) & 3u;
        const uint32_t rg_mask = (raw_rg != 0u) ? raw_rg : ((n_grp == 2u) ? 3u : 1u);
        const uint32_t alpha_mask = rg_mask & seen_mask;
        seen_mask |= rg_mask;
        if (alpha_mask != 0u) {
            for (uint32_t g = 0u; g < n_grp; ++g) {
                if ((alpha_mask & (1u << g)) != 0u) {
                    nc_dsa_trisc::pack_n_blocks(80u + g * 8u, 2u, p_l1 + 1024u + g * 512u);
                }
            }
            wait_tensix(WAIT_PACK);
            FENCE();
            *alpha_mb = (seq << 16) | (s + 1u);
            FENCE();
        }
        for (uint32_t g = 0u; g < n_grp; ++g) {
            if ((rg_mask & (1u << g)) != 0u) {
                nc_dsa_trisc::pack_n_blocks(16u + g * 16u, 2u, p_l1 + g * 512u);
            }
        }
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    }

    // Wait for BOTH TRISC0 cleanup (NC_SEM_EMPTY) and TRISC1 final Acc/norm (NC_SEM_FILLED)!
    sem_take_pck(NC_SEM_EMPTY);
    sem_take_pck(NC_SEM_FILLED);
    if (norm_bf16 != 0u) {
        nc_gdp_trisc::pack_set_fmt(true, true);
        nc_gdp_trisc::pack_blocks(256u, n_grp * 32u, out_l1, true);
    } else if (save_state != 0u) {
        nc_gdp_trisc::pack_set_fmt(false, true);
        nc_dsa_trisc::pack_n_blocks(256u, n_grp * 32u, out_l1);
        nc_dsa_trisc::pack_n_blocks(0u, n_grp * 2u, out_l1 + n_grp * 8192u);
        nc_dsa_trisc::pack_n_blocks(64u, n_grp * 2u, out_l1 + n_grp * 8192u + n_grp * 512u);
    } else {
        nc_gdp_trisc::pack_set_fmt(false, true);
        nc_dsa_trisc::pack_n_blocks(256u, n_grp * 32u, out_l1);
        nc_dsa_trisc::pack_n_blocks(64u, n_grp * 2u, out_l1 + n_grp * 8192u);
    }
    wait_tensix(WAIT_PACK);
    nc_gdp_trisc::pack_set_fmt(false, true);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// ============================================================================
// 54. Hardware RNE PACR BFP8 16-Tok KV+Idx Block Packer (40 faces) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_bfp8_pack_trisc2() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t dst_l1 = d.addr1;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    wrcfg_reg(70u, 0x061u); // In = FP32, Out = BFP8_b (hardware RNE, proven in trisc_mm.cpp!)
    wrcfg_reg(71u, 0u);     // acc = off
    wrcfg_reg(12u, 64u << 16);

    static constexpr uint16_t kSecDst[3] = {0u, 256u, 0u};
    static constexpr uint16_t kSecOff[3] = {0u, 4352u, 8704u};
    static constexpr uint8_t kSecFaces[3] = {16u, 16u, 8u};
    for (uint32_t sec = 0u; sec < 3u; ++sec) {
        sem_take_pck(NC_SEM_FILLED);
        const uint32_t nf = kSecFaces[sec];
        const uint32_t nblk = nf * 4u; // 4 blocks of 4 rows per 16x16 face
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        wrcfg_reg(68u, nf << 16); // exp_section_size = nf * 16 B (256 B for 16 faces, 128 B for 8 faces)
        set_base_pipelined(L1Base::Pack, dst_l1 + kSecOff[sec]);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, kSecDst[sec]));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        for (uint32_t b = 1u; b < nblk; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    }

    // Restore default FP32 pack format & clear exp_section_size!
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    wrcfg_reg(68u, 0u);
    wrcfg_reg(70u, 0x001u);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

// ============================================================================
// 71. Batched 2-Slot Ring REPLAY DSA LayerNorm(3072) + w_proj[4, 3072] - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_pf_dsa_ln_wproj_trisc2() {
    volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
    const uint32_t seq = d.op;
    const uint32_t n_tok = d.num_blks;
    if (n_tok == 0u) {
        return;
    }
    const uint32_t wout_l1 = d.ln_wout_l1;
    const uint32_t out_l1 = d.out_l1;

    nc_dsa_trisc::pack_set_fmt(false);
    while (d.sem_init_done != seq) {
        FENCE();
    }

    for (uint32_t k = 0u; k < n_tok; ++k) {
        const uint32_t sl = k & 1u;
        const uint32_t wout_addr = wout_l1 + sl * 0x200u;
        const uint32_t out_addr = out_l1 + sl * 0x1800u;

        sem_take_pck(NC_SEM_FILLED);
        for (uint32_t h = 0u; h < 4u; ++h) {
            pack_1row_single(480u + h * 4u, wout_addr + h * 64u);
        }
        nc_dsa_trisc::pack_set_fmt(true); // stalls WAIT_PACK -> wout committed before BF16 switch
        for (uint32_t r0 = 0u; r0 < 192u; r0 += 96u) {
            sem_take_pck(NC_SEM_FILLED);
            nc_dsa_trisc::pack_n_blocks(r0, 24u, out_addr + r0 * 32u);
            wait_tensix(WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
        }
        nc_dsa_trisc::pack_set_fmt(false);
        FENCE();
        d.pack_done = k + 1u;
        FENCE();
    }
}

// ============================================================================
// 75 & 76 Shared TRISC2 Pack Helpers (disjoint kGpr = 6, 0x551u BF16 / 0x001u FP32)
// ============================================================================
// Uses Blackhole standard 0x551u + CFG_REG[12]=32<<16 + CFG_REG[1].out_df=BF16 (works identically on silicon & ttsim!).
[[gnu::noinline, gnu::optimize("Os")]] static void mixer_pack_set_fmt(bool bf16_out, bool set_cfg1 = false) {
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

[[gnu::noinline, gnu::optimize("Os")]] static void mixer_pack_blocks(uint32_t dst_row, uint32_t n_blocks,
                                                                     uint32_t out_l1) {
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
// 75. Zero-STALLWAIT Batched LoFi DSA Indexer (B_k=4/3, n_grp<=8) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_idx_bmm_64_trisc2() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t num_blks = d.p0;
    if (num_blks == 0u) {
        d.out_ready = seq;
        FENCE();
        return;
    }
    const uint32_t n_grp = d.p1;
    const uint32_t n_packs = (n_grp + 1u) >> 1;
    const uint32_t B_k = (n_grp <= 7u) ? 4u : 3u;
    const uint32_t blk_stride = n_grp * 8u;
    const uint32_t out_l1 = d.addr2;
    const uint32_t out_stride = d.p3 & 0xFFFFu;
    const bool stream_chunks = (d.mode & 128u) != 0u;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    mixer_pack_set_fmt(false);

    uint32_t half = 0u;
    if (stream_chunks) {
        const uint32_t sc_bufs[2] = {d.addr2, d.addr5};
        const uint32_t chunk_blks = d.p3 >> 16;
        uint32_t ci = 0u;
        for (uint32_t off = 0u; off < num_blks; off += chunk_blks, ++ci) {
            if (ci >= 2u) {
                while (d.slot_flags[0] <= (ci - 2u)) {
                    FENCE();
                }
                FENCE();
            }
            const uint32_t cnt = (num_blks - off < chunk_blks) ? (num_blks - off) : chunk_blks;
            const uint32_t ob = sc_bufs[ci & 1u];
            for (uint32_t b = 0u; b < cnt; b += B_k) {
                const uint32_t cur_bk = (cnt - b < B_k) ? (cnt - b) : B_k;
                sem_take_pck(NC_SEM_FILLED);
                const uint32_t hbase = half ? 256u : 0u;
                for (uint32_t j = 0u; j < cur_bk; ++j) {
                    mixer_pack_blocks(hbase + j * blk_stride, n_packs, ob + (b + j) * out_stride);
                }
                TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
                tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
                half ^= 1u;
            }
            wait_tensix(WAIT_PACK);
            FENCE();
            d.out_ready = ci + 1u;
            FENCE();
        }
    } else {
        for (uint32_t b = 0u; b < num_blks; b += B_k) {
            const uint32_t cur_bk = (num_blks - b < B_k) ? (num_blks - b) : B_k;
            sem_take_pck(NC_SEM_FILLED);
            const uint32_t hbase = half ? 256u : 0u;
            for (uint32_t j = 0u; j < cur_bk; ++j) {
                mixer_pack_blocks(hbase + j * blk_stride, n_packs, out_l1 + (b + j) * out_stride);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            half ^= 1u;
        }
        wait_tensix(WAIT_PACK);
        FENCE();
        d.out_ready = seq;
        FENCE();
    }
}

// ============================================================================
// 76. G=16 Single-Unpack Batched Sparse MQA (Step1 QK^T+Mask -> Step2 -> Step3) - TRISC2
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mqa_g16_merge_trisc2(volatile NcPfMixerDesc &d,
                                                                                uint32_t seq, uint32_t n_rg) {
    const uint32_t nb = n_rg * 2u;
    const uint32_t face_stride = n_rg * 256u;
    const uint32_t out_l1 = d.addr2;
    while (d.sem_init_done != seq) {
        FENCE();
    }
    sem_take_pck(NC_SEM_BLK_FREE);
    mixer_pack_set_fmt(true, true);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMPOST(NC_SEM_PHASE_A_DONE));
    for (uint32_t f = 0u; f < 16u; ++f) {
        const uint32_t out_sb = (f & 1u) ? 64u : 0u;
        sem_take_pck(NC_SEM_FILLED);
        mixer_pack_blocks(out_sb, nb, out_l1 + f * face_stride);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
    }
    sem_take_pck(NC_SEM_BLK_FREE);
    wait_tensix(WAIT_PACK);
    mixer_pack_set_fmt(false, true);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

[[gnu::noinline, gnu::optimize("O2")]] static void run_dsa_mqa_g16_trisc2() {
    volatile NcPfMixerDesc &d = mixer_desc();
    const uint32_t seq = d.op;
    const uint32_t p_cnt = d.p0;
    const uint32_t mode = d.mode;
    const uint32_t n_rg = d.p1 & 0xFFu;
    if ((mode & 128u) != 0u) {
        run_dsa_mqa_g16_merge_trisc2(d, seq, n_rg);
        return;
    }
    const uint32_t norm_bf16 = mode & 1u;
    const uint32_t load_state = mode & 2u;
    const uint32_t save_state = mode & 4u;
    const uint32_t n_rg_tot_raw = (d.p1 >> 8) & 0xFFu;
    const uint32_t n_rg_tot = (n_rg_tot_raw != 0u) ? n_rg_tot_raw : n_rg;
    const uint32_t rg_start = (d.p1 >> 16) & 0xFFu;
    const uint32_t rg_inited = (mode & 32u) ? ((mode >> 8) & 0xFFu) : (load_state ? 0xFFu : 0u);
    const uint32_t local_inited = (rg_inited >> rg_start) & ((1u << n_rg) - 1u);
    if (p_cnt == 0u && !(local_inited != 0u && norm_bf16)) {
        d.out_ready = seq;
        FENCE();
        return;
    }
    const uint32_t c_stride = n_rg * 8u;
    const uint32_t blk_bytes = n_rg * 512u;
    const uint32_t p_blk_bytes = n_rg * 256u;
    const uint32_t out_l1 = d.addr2;
    const uint32_t state_l1 = d.addr3;
    const uint32_t s_buf = d.addr4;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    if (p_cnt > 0u) {
        mixer_pack_set_fmt(false);
        const uint32_t B_k = (n_rg <= 6u) ? 4u : 3u;
        // Step 1: Pack already-masked S_buf[b..b+cur_bk-1] asynchronously (B_k=4 for n_rg<=6, B_k=3 for n_rg>6)!
        uint32_t half = 0u;
        for (uint32_t b = 0u; b < p_cnt; b += B_k) {
            const uint32_t cur_bk = (p_cnt - b < B_k) ? (p_cnt - b) : B_k;
            sem_take_pck(NC_SEM_FILLED);
            const uint32_t hbase = half ? 256u : 0u;
            for (uint32_t j = 0u; j < cur_bk; ++j) {
                mixer_pack_blocks(hbase + j * c_stride, n_rg * 2u, s_buf + (b + j) * blk_bytes);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            half ^= 1u;
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_PHASE_A_DONE));

        // Step 2b: Contiguous B_2b <= 4 RNE BF16 P_buf pack into S_buf in-place (strictly disjoint!)
        const uint32_t B_2b = (n_rg <= 4u) ? 4u : 2u;
        uint32_t burst_idx = 0u;
        for (uint32_t b = 0u; b < p_cnt; b += B_2b, ++burst_idx) {
            const uint32_t cur_n = (p_cnt - b < B_2b) ? (p_cnt - b) : B_2b;
            const uint32_t slot_base = (burst_idx & 1u) ? 384u : 128u;
            sem_take_pck(NC_SEM_FILLED);
            if (b == 0u) {
                mixer_pack_set_fmt(true, true);
            }
            mixer_pack_blocks(slot_base, cur_n * n_rg * 2u, s_buf + b * p_blk_bytes);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
        }

        // End of Step 2: if !norm_bf16 switch to FP32 & save m_new/l_new (when save_state), then release TRISC0!
        sem_take_pck(NC_SEM_FILLED);
        if (norm_bf16 == 0u) {
            mixer_pack_set_fmt(false, true);
            if (save_state != 0u) {
                mixer_pack_blocks(64u, n_rg * 2u, state_l1 + 65536u + rg_start * 512u);
                mixer_pack_blocks(320u, n_rg * 2u, state_l1 + 69632u + rg_start * 512u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_PHASE_A_DONE));
    }

    // Step 3: Pack O_slice[dv=0..3] (BF16 0x551u to out_l1 if norm_bf16, else FP32 0x001u to state_l1)!
    const uint32_t dst_base = (norm_bf16 != 0u) ? out_l1 : state_l1;
    const uint32_t face_stride = (norm_bf16 != 0u) ? (n_rg_tot * 256u) : (n_rg_tot * 512u);
    const uint32_t rg_off = (norm_bf16 != 0u) ? (rg_start * 256u) : (rg_start * 512u);
    for (uint32_t dv = 0u; dv < 4u; ++dv) {
        sem_take_pck(NC_SEM_FILLED);
        if (p_cnt == 0u && dv == 0u && norm_bf16 != 0u) {
            mixer_pack_set_fmt(true, true);
        }
        if (n_rg == n_rg_tot) {
            mixer_pack_blocks(0u, n_rg * 8u, dst_base + dv * 4u * face_stride);
        } else {
            for (uint32_t j = 0u; j < 4u; ++j) {
                mixer_pack_blocks(j * c_stride, n_rg * 2u, dst_base + (dv * 4u + j) * face_stride + rg_off);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_PHASE_A_DONE));
    }

    sem_take_pck(NC_SEM_BLK_FREE);
    wait_tensix(WAIT_PACK);
    mixer_pack_set_fmt(false, true);
    FENCE();
    d.out_ready = seq;
    FENCE();
}
#endif // NC_PF_ENABLE_DSA_FAST

#endif // NC_TRISC_IDX
#endif // defined(NC_TRISC_IDX)

} // namespace nc_pf_mixer
