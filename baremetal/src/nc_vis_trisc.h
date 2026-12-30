// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 3-TRISC 4-KV Super-Step O0+O1 Bidirectional FlashAttention kernel for Pixtral ViT (H=16, D=128).
//
// Processes 32 Q tokens (Q0[16x128] + Q1[16x128]) x 64 KV tokens (4 x BFP8 [16x128] K/V blocks) per super-step:
//   - K & V each unpacked ONCE and reused across BOTH Q0 and Q1 (2x lower KV unpack traffic!)
//   - Online softmax + alpha + O0/O1 rescale run ONCE per 64 KV tokens (4x lower SFPU overhead!)
//   - Exact 24-cycle Chebyshev exp for alpha (1 call / 64 KV toks -> exact 1.0 when m_old == m_new!)
//   - Fast 7-cycle Schraudolph SFPSHFT exp (or optional exact Chebyshev via NC_VIS_FLAG_EXACT_EXP) for P[0..3]!
//   - Double-buffered 8-slot KV ring (d.w_ready / d.w_free) for full NOC0/NOC1 multicast overlap!
//   - Exact tail masking for N_p % 16 != 0 (e.g. 1540x1540: 12,100 = 756*16 + 4)!
//
// Zero .bss globals. Caller must define NC_TRISC_IDX (0, 1, or 2) and include nc_vis_elem_trisc.h first.
#pragma once

#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "nc_vis_elem_trisc.h"
#include "nc_vis_ops.h"

namespace nc_vis_fa {

using nc_vis_elem::set_base_pipelined;
using nc_vis_elem::vis_desc;
using nc_vis_elem::wait_tensix;
using nc_vis_elem::wrcfg_reg;

#if NC_TRISC_IDX == 0

[[gnu::noinline]] static void run_vis_fa_trisc0() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t num_kv_blks = d.p0;
    if (num_kv_blks == 0u) {
        d.sem_init_done = seq;
        FENCE();
        return;
    }
    const bool has_q1 = (d.p1 != 0u);
    const bool use_hifi4 = ((d.p2 & 2u) != 0u);
    const uint32_t q_pack_l1 = d.addr0;
    const uint32_t ring_base = d.addr1;
    const uint32_t p_l1 = d.addr2;
    const uint32_t tail_mask_l1 = d.addr5;
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t tf32 = uint32_t(DataFormat::TF32);

    TTI_SEMINIT(15u, 0u, NC_SEM_EMPTY);
    TTI_SEMINIT(15u, 0u, NC_SEM_FILLED);
    TTI_SEMINIT(15u, 0u, NC_SEM_P_PACKED);
    TTI_SEMINIT(15u, 0u, NC_SEM_BLK_FREE);
    TTI_SEMINIT(15u, 0u, NC_SEM_PHASE_A_DONE);
    TTI_SEMINIT(15u, 0u, NC_VIS_SEM_ALPHA);

    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wrcfg_reg(121u, 0x03u);
    // Hoist ALL loop-invariant Unpack0/Unpack1 CFG registers ONCE outside the kv0 super-step loop!
    wrcfg_reg(1u, (bfp8 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(64u, (16u << 16) | 0x10u | bfp8);
    wrcfg_reg(65u, (8u << 16) | 16u); // 8 faces = 128 B shared exponent table
    wrcfg_reg(73u, 0x03u);
    wrcfg_reg(86u, (16u << 16) | 16u);
    wrcfg_reg(120u, bf16);
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);

    d.sem_init_done = seq;
    FENCE();

    for (uint32_t kv0 = 0u; kv0 < num_kv_blks; kv0 += 6u) {
        const uint32_t n_kv = (num_kv_blks - kv0 < 6u) ? (num_kv_blks - kv0) : 6u;

        TTI_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u);
        TTI_SEMGET(NC_SEM_BLK_FREE);

        // Phase A: K^T (Unpack0 BFP8 transpose=1) & Q (Unpack1 BFP8 8/16-face) with Unpack0/Unpack1 overlap!
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        wrcfg_reg(1u, (bfp8 << 17) | (bfp8 << 21) | (fp32 << 25) | (1u << 29));
        wrcfg_reg(72u, bfp8 | (1u << 8)); // transpose_xy = 1 -> K^T in SrcA!
        wrcfg_reg(112u, (16u << 16) | 0x10u | bfp8);
        wrcfg_reg(113u, ((has_q1 ? 16u : 8u) << 16) | 16u);
        wrcfg_reg(120u, bfp8);
        set_base_pipelined(L1Base::Unpack1, q_pack_l1);
        TTI_SETADCXX(2u, 1023u, 0u);

        uint32_t step_masks[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        bool any_mask = false;
        for (uint32_t j = 0u; j < n_kv; ++j) {
            const uint32_t kv = kv0 + j;
            while (d.w_ready <= kv) {
                FENCE();
            }
            const uint32_t sl = kv & 15u;
            const uint32_t vk = d.slot_flags[sl] & 15u;
            step_masks[j] = vk;
            if (vk != 0u) {
                any_mask = true;
            }
            const uint32_t k_addr = ring_base + sl * NC_VIS_FA_SLOT_BYTES;
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            set_base_pipelined(L1Base::Unpack0, k_addr);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);

            TTI_STALLWAIT(STALL_UNPACK | STALL_CFG, WAIT_UNPACK1);
            TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(2u, 0u, 0u, 0u, 4u);
            if (has_q1) {
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(2u, 0u, 0u, 0u, 4u);
            }
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            if (has_q1) {
                TTI_INCADCZW(2u, 0u, 0u, 0u, 4u);
                TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }

        // Wait for TRISC1 Phase A FPU completion before changing Unpack0/Unpack1 CFG!
        TTI_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_PHASE_A_DONE, 1u);
        TTI_SEMGET(NC_SEM_PHASE_A_DONE);

        if (any_mask) {
            nc_vis_elem::unpack0_cfg_f32_direct();
            for (uint32_t j = 0u; j < n_kv; ++j) {
                if (step_masks[j] != 0u) {
                    nc_vis_elem::unpack0_f32_to_dst(tail_mask_l1 + step_masks[j] * 256u, 1u, 32u + j * 4u);
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            TTI_SEMPOST(NC_SEM_EMPTY);
        }

        // Pre-configure Phase C (V BFP8 transpose=0, P BF16 or FP32->TF32) and pre-unpack V[0] q=0 hidden behind Phase B!
        const uint32_t v0_addr = ring_base + (kv0 & 15u) * NC_VIS_FA_SLOT_BYTES + NC_VIS_KV_FACE8_BYTES;
        const uint32_t p_xdim = has_q1 ? 512u : 256u;
        const bool pipe_p = has_q1 && (n_kv == 6u);
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
        wrcfg_reg(113u, 0x08u); // restore Unpack1 non-BFP8 tile descriptor!
        if (use_hifi4) {
            wrcfg_reg(1u, (bfp8 << 17) | (tf32 << 21) | (fp32 << 25) | (1u << 29));
            wrcfg_reg(112u, (p_xdim << 16) | 0x10u | fp32);
            wrcfg_reg(120u, tf32);
        } else {
            wrcfg_reg(1u, (bfp8 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
            wrcfg_reg(112u, (p_xdim << 16) | 0x10u | bf16);
            wrcfg_reg(120u, bf16);
        }
        if (any_mask) {
            wrcfg_reg(1u, (bfp8 << 17) | ((use_hifi4 ? tf32 : bf16) << 21) | (fp32 << 25) | (1u << 29));
            wrcfg_reg(18u, 1u);
            wrcfg_reg(64u, (16u << 16) | 0x10u | bfp8);
            wrcfg_reg(65u, (8u << 16) | 16u);
            wrcfg_reg(73u, 0x03u);
            wrcfg_reg(86u, (16u << 16) | 16u);
            TTI_SETC16(5u, 4u);
            TTI_SETADCXX(1u, 1023u, 0u);
        }
        wrcfg_reg(72u, bfp8); // transpose = 0 for V!
        set_base_pipelined(L1Base::Unpack0, v0_addr);
        set_base_pipelined(L1Base::Unpack1, p_l1);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        if (has_q1) {
            TTI_SETADCXX(2u, 511u, 0u);
        } else {
            TTI_SETADCXX(2u, 255u, 0u);
        }
        // Pre-unpack V[0] faces 0..3 completely overlapped with TRISC1 softmax & TRISC2 P packing!
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);

        // Wait for TRISC2 P[0..1] (pipelined!) or full P[0..n_kv-1], then stream P via AddrMode=4 (ZERO Unpack1 set_base!)
        TTI_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_P_PACKED, 1u);
        TTI_SEMGET(NC_SEM_P_PACKED);

        // j = 0: fire P[0] (AddrMode=4 -> Ch0_Y += 1 = +p_stride!) + V[0] q=1
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

        // j = 1 .. n_kv - 1
        for (uint32_t j = 1u; j < n_kv; ++j) {
            const uint32_t vj_b16 = ((ring_base + ((kv0 + j) & 15u) * NC_VIS_FA_SLOT_BYTES + NC_VIS_KV_FACE8_BYTES) >> 4) - 1u;
            nc_vis_elem::set_dma_reg(vj_b16);
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            TTI_WRCFG(0u, 0u, uint32_t(L1Base::Unpack0));
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            if (pipe_p && (j == 2u || j == 4u)) {
                TTI_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_P_PACKED, 1u);
                TTI_SEMGET(NC_SEM_P_PACKED);
            }
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        d.w_free = kv0 + n_kv;
        FENCE();
    }

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

#elif NC_TRISC_IDX == 1

[[gnu::always_inline]] static inline void sfpu_max_l0_l1() {
    TTI_SFPSWAP(0u, 1u, 0u, 9u); // L0 = max(L0, L1), L1 = min(L0, L1)
    TTI_SFPNOP;
}

[[gnu::always_inline]] static inline void sfpu_hmax8_l0() {
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSWAP(0u, 1u, 0u, 9u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSWAP(0u, 1u, 0u, 9u);
    TTI_SFPNOP;
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSWAP(0u, 1u, 0u, 9u);
    TTI_SFPNOP;
}

// Interleaved 8-lane horizontal max for Q0 (L0, tmp L1) AND Q1 (L2, tmp L3) — ZERO SFPNOPs!
[[gnu::always_inline]] static inline void sfpu_hmax8_l0_l2() {
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 2u, 3u, 3u);
    TTI_SFPSWAP(0u, 1u, 0u, 9u);
    TTI_SFPSWAP(0u, 3u, 2u, 9u);
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 2u, 3u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 3u, 3u, 3u);
    TTI_SFPSWAP(0u, 1u, 0u, 9u);
    TTI_SFPSWAP(0u, 3u, 2u, 9u);
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 2u, 3u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 3u, 3u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 3u, 3u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 3u, 3u, 3u);
    TTI_SFPSWAP(0u, 1u, 0u, 9u);
    TTI_SFPSWAP(0u, 3u, 2u, 9u);
}

// Interleaved 8-lane horizontal sum for Q0 (L0, tmp L1) AND Q1 (L2, tmp L3) — ZERO SFPNOPs!
[[gnu::always_inline]] static inline void sfpu_hsum8_l0_l2() {
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 2u, 3u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 2u, 3u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 3u, 3u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
    TTI_SFPSHFT2(0u, 0u, 1u, 3u);
    TTI_SFPSHFT2(0u, 2u, 3u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 3u, 3u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 3u, 3u, 3u);
    TTI_SFPSHFT2(0u, 1u, 1u, 3u);
    TTI_SFPSHFT2(0u, 3u, 3u, 3u);
    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
}

// Initialize Blackhole 4-pipe VLIW SFPLOADMACRO sequences for FA Phase B Pass 2 & O-Rescale:
//   - Slot 4 (VD=12): SFPSWAP(0, L12, L[VD], 9)                  -> Seq 0 Pass 2 Simple@d=3 (4k+4..5, wb 4k+6)
//   - Slot 5 (VD=13): SFPMAD(L4=a, L[VD], L6=b-a*m, L[VD], 0)    -> Seq 0 Pass 2 MAD@d=0    (4k+1..2, wb 4k+3)
//   - Slot 6 (VD=14): SFPMUL(L4=alpha, L[VD], L9=0, L[VD], 0)    -> Seq 1 Rescale MAD@d=0   (1 cyc/vec, STORE@d=2)
//   - Seq 0 (4 cyc/vec, BIT-EXACT L12-clamped Schraudolph, ZERO hazards):
//       t=4k+0: LM(v) | t=4k+1: NOP (Macro MAD) | t=4k+2: SFPSHFT(v_{k-1}) | t=4k+3: SFPADD(Acc, v_{k-1}) | STORE@4k+8
static inline void sfpu_init_fa_macros() {
    TTI_SFPSWAP(0u, 12u, 12u, 9u);   // slot 4 (Simple): clamp L[VD] >= L12 (0x4B400000)
    TTI_SFPMAD(4u, 0u, 6u, 13u, 0u); // slot 5 (MAD):    L[VD] = L4(a) * L[VD] + L6(b - a*m)
    TTI_SFPMUL(4u, 0u, 9u, 14u, 0u); // slot 6 (MAD):    L[VD] = L4(alpha) * L[VD]
    // Seq 0: Simple=0x9C (VB=1,d=3,s=4 -> t+4..5), MAD=0x85 (VB=1,d=0,s=5 -> t+1), Round=0, Store=0x3B (d=7,s=3 -> t+8)
    TTI_SFPLOADI(0u, 10u, 0x859Cu);
    TTI_SFPLOADI(0u, 8u, 0x3B00u);
    TTI_SFPCONFIG(0u, 4u + 0u, 0u);
    // Seq 1: Simple=0, MAD=0x86 (VB=1,d=0,s=6), Round=0, Store=0x13 (d=2,s=3)
    TTI_SFPLOADI(0u, 10u, 0x8600u);
    TTI_SFPLOADI(0u, 8u, 0x1300u);
    TTI_SFPCONFIG(0u, 4u + 1u, 0u);
    // Misc: StoreMod0=0, UsesLoadMod0ForStore=0xF (FP32 mod0=3 from Load), UnitDelayKind=0x0 (cycle-counted!)
    TTI_SFPCONFIG(0x0F0u, 8u, 1u);
}

template <uint32_t Off, uint32_t V, uint32_t VP, uint32_t Acc>
[[gnu::always_inline]] static inline void sfpu_pass2_step4_macro_tti() {
    TTI_SFPLOADMACRO(V, 3u, 0u, Off);
    TTI_SFPNOP;
    TTI_SFPSHFT(13u, VP, VP, 5u);
    TTI_SFPADD(10u, Acc, VP, Acc, 0u);
}

// 4-pipe VLIW 4-cycle/vec SFPLOADMACRO Pass 2 for 6 KV tiles (52 cycles vs 96 scalar, 100% BIT-EXACT!).
// Expects L4 = a (0x44B8AA3B), L6 = b - a*m_new, L12 = 0x4B400000, L5 = sum_even = 0, L7 = sum_odd = 0.
template <uint32_t Base> [[gnu::always_inline]] static inline void sfpu_pass2_6tile_macro_tti() {
    TTI_SFPLOADMACRO(0u, 3u, 0u, Base + 0u);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    sfpu_pass2_step4_macro_tti<Base + 2u, 1u, 0u, 5u>();
    sfpu_pass2_step4_macro_tti<Base + 32u, 2u, 1u, 7u>();
    sfpu_pass2_step4_macro_tti<Base + 34u, 3u, 2u, 5u>();
    sfpu_pass2_step4_macro_tti<Base + 64u, 0u, 3u, 7u>();
    sfpu_pass2_step4_macro_tti<Base + 66u, 1u, 0u, 5u>();
    sfpu_pass2_step4_macro_tti<Base + 96u, 2u, 1u, 7u>();
    sfpu_pass2_step4_macro_tti<Base + 98u, 3u, 2u, 5u>();
    sfpu_pass2_step4_macro_tti<Base + 128u, 0u, 3u, 7u>();
    sfpu_pass2_step4_macro_tti<Base + 130u, 1u, 0u, 5u>();
    sfpu_pass2_step4_macro_tti<Base + 160u, 2u, 1u, 7u>();
    sfpu_pass2_step4_macro_tti<Base + 162u, 3u, 2u, 5u>();
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPSHFT(13u, 3u, 3u, 5u);
    TTI_SFPADD(10u, 7u, 3u, 7u, 0u);
    TTI_SFPNOP;
}

// 4-pipe VLIW SFPLOADMACRO O-Rescale (1 cyc/vec -> 88 cycles vs 196 scalar -> 2.2x faster!).
template <uint32_t OBase, uint32_t ABase> [[gnu::noinline]] static void sfpu_rescale_o_128_macro_tti() {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        TTI_SFPLOAD(4u, 3u, 0u, ABase);
        TTI_SFPNOP;
        TTI_SFPLOADMACRO(4u, 3u, 0u, OBase + 0u);
        TTI_SFPLOADMACRO(5u, 3u, 0u, OBase + 2u);
        TTI_SFPLOADMACRO(6u, 3u, 0u, OBase + 16u);
        TTI_SFPLOADMACRO(7u, 3u, 0u, OBase + 18u);
        TTI_SFPLOADMACRO(4u, 3u, 0u, OBase + 32u);
        TTI_SFPLOADMACRO(5u, 3u, 0u, OBase + 34u);
        TTI_SFPLOADMACRO(6u, 3u, 0u, OBase + 48u);
        TTI_SFPLOADMACRO(7u, 3u, 0u, OBase + 50u);
        TTI_SFPLOADMACRO(4u, 3u, 0u, OBase + 64u);
        TTI_SFPLOADMACRO(5u, 3u, 0u, OBase + 66u);
        TTI_SFPLOADMACRO(6u, 3u, 0u, OBase + 80u);
        TTI_SFPLOADMACRO(7u, 3u, 0u, OBase + 82u);
        TTI_SFPLOADMACRO(4u, 3u, 0u, OBase + 96u);
        TTI_SFPLOADMACRO(5u, 3u, 0u, OBase + 98u);
        TTI_SFPLOADMACRO(6u, 3u, 0u, OBase + 112u);
        TTI_SFPLOADMACRO(7u, 3u, 0u, OBase + 114u);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
}

// 2-tile software-pipelined L12-clamped Schraudolph (12 ops/tile, ZERO SFPLOADI, ZERO RAW stalls!).
// Uses read-only hardware constant L12 = 0x4B400000 (1.5*2^23 -> +0.0f after <<13) via SFPSWAP(0, 12, dst, 9)!
template <uint32_t T0, uint32_t T1> [[gnu::always_inline]] static inline void sfpu_pair_schraudolph_l12_tti() {
    TTI_SFPLOAD(0u, 3u, 0u, T0 + 0u);
    TTI_SFPLOAD(1u, 3u, 0u, T0 + 2u);
    TTI_SFPMAD(0u, 3u, 6u, 0u, 0u);
    TTI_SFPMAD(1u, 3u, 6u, 1u, 0u);
    TTI_SFPLOAD(2u, 3u, 0u, T1 + 0u);
    TTI_SFPLOAD(4u, 3u, 0u, T1 + 2u);
    TTI_SFPMAD(2u, 3u, 6u, 2u, 0u);
    TTI_SFPMAD(4u, 3u, 6u, 4u, 0u);
    TTI_SFPSWAP(0u, 12u, 0u, 9u); // L0 = max(L0, L12=0x4B400000); writes to read-only L12 discarded!
    TTI_SFPSWAP(0u, 12u, 1u, 9u);
    TTI_SFPSWAP(0u, 12u, 2u, 9u);
    TTI_SFPSWAP(0u, 12u, 4u, 9u);
    TTI_SFPSHFT(13u, 0u, 0u, 5u);
    TTI_SFPSHFT(13u, 1u, 1u, 5u);
    TTI_SFPSHFT(13u, 2u, 2u, 5u);
    TTI_SFPSHFT(13u, 4u, 4u, 5u);
    TTI_SFPADD(10u, 5u, 0u, 5u, 0u);
    TTI_SFPADD(10u, 7u, 1u, 7u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, T0 + 0u);
    TTI_SFPSTORE(1u, 3u, 0u, T0 + 2u);
    TTI_SFPADD(10u, 5u, 2u, 5u, 0u);
    TTI_SFPADD(10u, 7u, 4u, 7u, 0u);
    TTI_SFPSTORE(2u, 3u, 0u, T1 + 0u);
    TTI_SFPSTORE(4u, 3u, 0u, T1 + 2u);
}

// 2-tile software-pipelined clamp-free Schraudolph (10 ops/tile, ZERO SFPNOPs, >= 3-op SFPMAD->SFPSHFT latency!).
// Uses L0/L1 for T0 and L2/L4 for T1; expects L3 = 0x44B8AA3B, L6 = b - a*m_new, L5 = sum_even, L7 = sum_odd.
template <uint32_t T0, uint32_t T1> [[gnu::always_inline]] static inline void sfpu_pair_schraudolph_tti() {
    TTI_SFPLOAD(0u, 3u, 0u, T0 + 0u);
    TTI_SFPLOAD(1u, 3u, 0u, T0 + 2u);
    TTI_SFPMAD(0u, 3u, 6u, 0u, 0u);
    TTI_SFPMAD(1u, 3u, 6u, 1u, 0u);
    TTI_SFPLOAD(2u, 3u, 0u, T1 + 0u);
    TTI_SFPLOAD(4u, 3u, 0u, T1 + 2u);
    TTI_SFPMAD(2u, 3u, 6u, 2u, 0u);
    TTI_SFPMAD(4u, 3u, 6u, 4u, 0u);
    TTI_SFPSHFT(13u, 0u, 0u, 5u);
    TTI_SFPSHFT(13u, 1u, 1u, 5u);
    TTI_SFPSHFT(13u, 2u, 2u, 5u);
    TTI_SFPSHFT(13u, 4u, 4u, 5u);
    TTI_SFPADD(10u, 5u, 0u, 5u, 0u);
    TTI_SFPADD(10u, 7u, 1u, 7u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, T0 + 0u);
    TTI_SFPSTORE(1u, 3u, 0u, T0 + 2u);
    TTI_SFPADD(10u, 5u, 2u, 5u, 0u);
    TTI_SFPADD(10u, 7u, 4u, 7u, 0u);
    TTI_SFPSTORE(2u, 3u, 0u, T1 + 0u);
    TTI_SFPSTORE(4u, 3u, 0u, T1 + 2u);
}

// 12/16-op dual-column (even + odd = 16 cols) fused Schraudolph exp(S - m_new) -> P + sum in L5/L7!
// Expects L3 = 0x44B8AA3B (log2(e)*1024), L6 = b - a*m_new (precomputed once per row!), L5 = sum_even, L7 = sum_odd.
// When Clamp=true (any_mask boundary step), clamps post-MAD >= 0x4B400000 -> exact +0.0f even on -1e20f masks!
template <uint32_t SOff, bool Clamp, bool RndBf16>
[[gnu::always_inline]] static inline void sfpu_dual_schraudolph_tti() {
    TTI_SFPLOAD(0u, 3u, 0u, SOff + 0u);
    TTI_SFPLOAD(1u, 3u, 0u, SOff + 2u);
    TTI_SFPMAD(0u, 3u, 6u, 0u, 0u);
    TTI_SFPMAD(1u, 3u, 6u, 1u, 0u);
    if constexpr (Clamp) {
        TTI_SFPLOADI(2u, 0u, 0x4B40u); // 0x4B400000 -> exact +0.0f after << 13!
        TTI_SFPSWAP(0u, 2u, 0u, 9u);   // L0 = max(L0, 0x4B400000)
        TTI_SFPLOADI(2u, 0u, 0x4B40u);
        TTI_SFPSWAP(0u, 2u, 1u, 9u);   // L1 = max(L1, 0x4B400000)
    }
    TTI_SFPSHFT(13u, 0u, 0u, 5u);
    TTI_SFPSHFT(13u, 1u, 1u, 5u);
    TTI_SFPADD(10u, 5u, 0u, 5u, 0u);
    TTI_SFPADD(10u, 7u, 1u, 7u, 0u);
    if constexpr (RndBf16) {
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 1u, 1u, 1u);
    }
    TTI_SFPSTORE(0u, 3u, 0u, SOff + 0u);
    TTI_SFPSTORE(1u, 3u, 0u, SOff + 2u);
}

template <uint32_t SOff, bool RndBf16> static inline void sfpu_dual_exact_exp_tti() {
    TTI_SFPLOAD(0u, 3u, 0u, SOff + 0u);
    TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
    TTI_REPLAY(0u, 24u, 0u, 0u);
    TTI_SFPADD(10u, 5u, 2u, 5u, 0u);
    if constexpr (RndBf16) {
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 2u, 2u, 1u);
    }
    TTI_SFPSTORE(2u, 3u, 0u, SOff + 0u);
    TTI_SFPLOAD(0u, 3u, 0u, SOff + 2u);
    TTI_SFPADD(10u, 0u, 6u, 0u, 2u);
    TTI_REPLAY(0u, 24u, 0u, 0u);
    TTI_SFPADD(10u, 7u, 2u, 7u, 0u);
    if constexpr (RndBf16) {
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 2u, 2u, 1u);
    }
    TTI_SFPSTORE(2u, 3u, 0u, SOff + 2u);
}

// Direct-accumulate 1-cycle TTI_MVMUL Q @ K^T emitter (Base = 64 for Q0, 144 for Q1, Dst_rwc = j*16).
// Uses Mode 3 (SrcA+=0, SrcB+=8) and Mode 2 (SrcA+=16, SrcB+=8) to accumulate all 4 d-faces directly into
// Dst[Base+0..7] (Q rows 0..7) and Dst[Base+8..15] (Q rows 8..15) with ZERO fold_s and ZERO FPU/SFPU stalls!
template <uint32_t Base, uint32_t ClrFinal, bool Last> [[gnu::always_inline]] static inline void emit_qkt_phase_tti() {
    TTI_MVMUL(0u, 0u, 3u, Base + 0u);
    TTI_MVMUL(0u, 0u, 2u, Base + 8u);
    TTI_MVMUL(0u, 0u, 3u, Base + 0u);
    TTI_MVMUL(0u, 0u, 2u, Base + 8u);
    TTI_MVMUL(0u, 0u, 3u, Base + 0u);
    TTI_MVMUL(0u, 0u, 2u, Base + 8u);
    TTI_MVMUL(0u, 0u, 3u, Base + 0u);
    if constexpr (Last) {
        TTI_MVMUL(ClrFinal, 0u, 7u, Base + 8u);
    } else {
        TTI_MVMUL(0u, 0u, 4u, Base + 8u);
    }
}

// Interleaved Q0+Q1 Phase A MVMUL emitter: rotates across 4 distinct Dst banks (64, 72, 80, 88) -> ZERO RAW stall!
// SrcB holds [Q0_f(2g), Q1_f(2g), Q0_f(2g+1), Q1_f(2g+1)]; SrcA holds [K_f0..K_f3] (OffA32=false for g=0, true for g=1).
template <bool OffA32, uint32_t ClrFinal, bool Last>
[[gnu::always_inline]] static inline void emit_qkt_dual_phase_tti() {
    if constexpr (OffA32) {
        TTI_INCRWC(0u, 0u, 0u, 12u);
        TTI_INCRWC(0u, 0u, 0u, 12u);
        TTI_INCRWC(0u, 0u, 0u, 8u);
    }
    TTI_MVMUL(0u, 0u, 3u, 64u);
    TTI_MVMUL(0u, 0u, 3u, 72u);
    TTI_MVMUL(0u, 0u, 3u, 80u);
    TTI_MVMUL(0u, 0u, 2u, 88u); // SrcA += 16 -> next K face!
    TTI_MVMUL(0u, 0u, 3u, 64u);
    TTI_MVMUL(0u, 0u, 3u, 72u);
    TTI_MVMUL(0u, 0u, 3u, 80u);
    if constexpr (Last) {
        TTI_MVMUL(ClrFinal, 0u, 7u, 88u);
    } else {
        TTI_MVMUL(0u, 0u, 4u, 88u);
    }
}

template <bool OffA32, uint32_t ClrFinal>
[[gnu::always_inline]] static inline void emit_qkt_dual_mvmul_tti(uint32_t n_ph) {
    if (n_ph == 1u) {
        emit_qkt_dual_phase_tti<OffA32, ClrFinal, true>();
    } else if (n_ph == 2u) {
        emit_qkt_dual_phase_tti<OffA32, ClrFinal, false>();
        emit_qkt_dual_phase_tti<OffA32, ClrFinal, true>();
    } else {
        for (uint32_t ph = 0u; ph + 1u < n_ph; ++ph) {
            emit_qkt_dual_phase_tti<OffA32, ClrFinal, false>();
        }
        emit_qkt_dual_phase_tti<OffA32, ClrFinal, true>();
    }
}

template <uint32_t Base, uint32_t ClrFinal>
[[gnu::always_inline]] static inline void emit_qkt_mvmul_tti(uint32_t n_ph) {
    if (n_ph == 1u) {
        emit_qkt_phase_tti<Base, ClrFinal, true>();
    } else if (n_ph == 2u) {
        emit_qkt_phase_tti<Base, ClrFinal, false>();
        emit_qkt_phase_tti<Base, ClrFinal, true>();
    } else {
        for (uint32_t ph = 0u; ph + 1u < n_ph; ++ph) {
            emit_qkt_phase_tti<Base, ClrFinal, false>();
        }
        emit_qkt_phase_tti<Base, ClrFinal, true>();
    }
}

template <uint32_t AB, uint32_t SbSteps, uint32_t ClrFinal, bool Last>
[[gnu::always_inline]] static inline void emit_pv_phase_tti() {
    if constexpr (SbSteps == 1u) {
        TTI_INCRWC(0u, 0u, 8u, 0u);
    } else if constexpr (SbSteps == 2u) {
        TTI_INCRWC(0u, 0u, 8u, 0u);
        TTI_INCRWC(0u, 0u, 8u, 0u);
    } else if constexpr (SbSteps == 3u) {
        TTI_INCRWC(0u, 0u, 12u, 0u);
        TTI_INCRWC(0u, 0u, 12u, 0u);
    }
    TTI_MVMUL(0u, 0u, 2u, AB + 0u);
    TTI_MVMUL(0u, 0u, 2u, AB + 16u);
    TTI_MVMUL(0u, 0u, 2u, AB + 32u);
    if constexpr (Last) {
        TTI_MVMUL(ClrFinal, 0u, 7u, AB + 48u);
    } else {
        TTI_MVMUL(0u, 0u, 4u, AB + 48u);
    }
}

// Zero-INCRWC 1-cycle TTI_MVMUL P @ V emitter for all 4 dual-Q 8-row groups (ph-outer, Mode 2: SrcA+=16, Mode 3: SrcA=0 & SrcB+=8).
template <uint32_t B0, uint32_t B1, uint32_t B2, uint32_t B3, uint32_t ClrFinal, bool Last>
[[gnu::always_inline]] static inline void emit_pv_quad_phase_tti() {
    TTI_MVMUL(0u, 0u, 2u, B0 + 0u);
    TTI_MVMUL(0u, 0u, 2u, B0 + 16u);
    TTI_MVMUL(0u, 0u, 2u, B0 + 32u);
    TTI_MVMUL(0u, 0u, 3u, B0 + 48u);
    TTI_MVMUL(0u, 0u, 2u, B1 + 0u);
    TTI_MVMUL(0u, 0u, 2u, B1 + 16u);
    TTI_MVMUL(0u, 0u, 2u, B1 + 32u);
    TTI_MVMUL(0u, 0u, 3u, B1 + 48u);
    TTI_MVMUL(0u, 0u, 2u, B2 + 0u);
    TTI_MVMUL(0u, 0u, 2u, B2 + 16u);
    TTI_MVMUL(0u, 0u, 2u, B2 + 32u);
    TTI_MVMUL(0u, 0u, 3u, B2 + 48u);
    TTI_MVMUL(0u, 0u, 2u, B3 + 0u);
    TTI_MVMUL(0u, 0u, 2u, B3 + 16u);
    TTI_MVMUL(0u, 0u, 2u, B3 + 32u);
    if constexpr (Last) {
        TTI_MVMUL(ClrFinal, 0u, 7u, B3 + 48u);
    } else {
        TTI_MVMUL(0u, 0u, 4u, B3 + 48u);
    }
}

template <uint32_t B0, uint32_t B1, uint32_t B2, uint32_t B3, uint32_t ClrFinal>
[[gnu::always_inline]] static inline void emit_pv_quad_tti(uint32_t n_ph) {
    if (n_ph == 1u) {
        emit_pv_quad_phase_tti<B0, B1, B2, B3, ClrFinal, true>();
    } else if (n_ph == 2u) {
        emit_pv_quad_phase_tti<B0, B1, B2, B3, ClrFinal, false>();
        emit_pv_quad_phase_tti<B0, B1, B2, B3, ClrFinal, true>();
    } else {
        for (uint32_t ph = 0u; ph + 1u < n_ph; ++ph) {
            emit_pv_quad_phase_tti<B0, B1, B2, B3, ClrFinal, false>();
        }
        emit_pv_quad_phase_tti<B0, B1, B2, B3, ClrFinal, true>();
    }
}

// 1-cycle TTI_MVMUL P @ V emitter for one 8-row group (AB = compile-time Dst base, SbSteps = 0..3).
template <uint32_t AB, uint32_t SbSteps, uint32_t ClrFinal>
[[gnu::always_inline]] static inline void emit_pv_group_tti(uint32_t n_ph) {
    if (n_ph == 1u) {
        emit_pv_phase_tti<AB, SbSteps, ClrFinal, true>();
    } else if (n_ph == 2u) {
        emit_pv_phase_tti<AB, SbSteps, ClrFinal, false>();
        emit_pv_phase_tti<AB, SbSteps, ClrFinal, true>();
    } else {
        for (uint32_t ph = 0u; ph + 1u < n_ph; ++ph) {
            emit_pv_phase_tti<AB, SbSteps, ClrFinal, false>();
        }
        emit_pv_phase_tti<AB, SbSteps, ClrFinal, true>();
    }
}

// 1-cycle TTI rescale O[OBase..OBase+127] *= alpha[ABase..ABase+15] (196 cycles, zero jal/MMIO!).
template <uint32_t OBase, uint32_t ABase> static inline void sfpu_rescale_o_128_tti() {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_SFPLOAD(4u, 3u, 0u, ABase + 0u);
    TTI_SFPLOAD(5u, 3u, 0u, ABase + 4u);
    TTI_SFPLOAD(6u, 3u, 0u, ABase + 8u);
    TTI_SFPLOAD(7u, 3u, 0u, ABase + 12u);
    for (uint32_t f = 0u; f < 8u; ++f) {
        TTI_SFPLOAD(0u, 3u, 0u, OBase + 0u);
        TTI_SFPLOAD(1u, 3u, 0u, OBase + 2u);
        TTI_SFPLOAD(2u, 3u, 0u, OBase + 4u);
        TTI_SFPLOAD(3u, 3u, 0u, OBase + 6u);
        TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
        TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
        TTI_SFPMUL(2u, 5u, 9u, 2u, 0u);
        TTI_SFPMUL(3u, 5u, 9u, 3u, 0u);
        TTI_SFPSTORE(0u, 3u, 0u, OBase + 0u);
        TTI_SFPSTORE(1u, 3u, 0u, OBase + 2u);
        TTI_SFPSTORE(2u, 3u, 0u, OBase + 4u);
        TTI_SFPSTORE(3u, 3u, 0u, OBase + 6u);
        TTI_INCRWC(0u, 8u, 0u, 0u);

        TTI_SFPLOAD(0u, 3u, 0u, OBase + 0u);
        TTI_SFPLOAD(1u, 3u, 0u, OBase + 2u);
        TTI_SFPLOAD(2u, 3u, 0u, OBase + 4u);
        TTI_SFPLOAD(3u, 3u, 0u, OBase + 6u);
        TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
        TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
        TTI_SFPMUL(2u, 7u, 9u, 2u, 0u);
        TTI_SFPMUL(3u, 7u, 9u, 3u, 0u);
        TTI_SFPSTORE(0u, 3u, 0u, OBase + 0u);
        TTI_SFPSTORE(1u, 3u, 0u, OBase + 2u);
        TTI_SFPSTORE(2u, 3u, 0u, OBase + 4u);
        TTI_SFPSTORE(3u, 3u, 0u, OBase + 6u);
        TTI_INCRWC(0u, 8u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
}

// Fast dual-Q (Q0 + Q1 interleaved) 6-KV Phase B Online Softmax:
//   - Interleaved Dst[64..255]: S0[j]=64+32*j, S1[j]=80+32*j -> ALL 12 P tiles contiguous in Dst[64..255]!
//   - Pass 1: interleaved Q0/Q1 6-tile max + m_new + min_d0/min_d1 flag -> posts TRISC2 to pack 256 B flag!
//   - Pass 2: 12x 12-op clamp-free (!any_mask) / 16-op clamped (any_mask) Schraudolph P[0..5]!
//   - Pass 3: bit-exact alpha==1.0 skip! Runs exact 24-cyc Chebyshev alpha + O rescale ONLY when chg0/chg1 != 0!
template <bool Clamp>
[[gnu::noinline]] static void phase_b_dual_q_fast_tti(uint32_t kv0, uint32_t &chg_mask_out) {
    const bool kv0_gt0 = (kv0 > 0u);
    // Pass 1: 4-accumulator ZERO-stall 6-tile row max (L0..L3 acc, L4..L7 load -> >=4-op load->swap spacing!)
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        TTI_SFPLOAD(0u, 3u, 0u, 64u);
        TTI_SFPLOAD(1u, 3u, 0u, 66u);
        TTI_SFPLOAD(2u, 3u, 0u, 80u);
        TTI_SFPLOAD(3u, 3u, 0u, 82u);

        TTI_SFPLOAD(4u, 3u, 0u, 96u);
        TTI_SFPLOAD(5u, 3u, 0u, 98u);
        TTI_SFPLOAD(6u, 3u, 0u, 112u);
        TTI_SFPLOAD(7u, 3u, 0u, 114u);

        // Interleave SFPLOAD of tile t+1 inside the 1-cycle bubble of each 2-cycle SFPSWAP (hides 16 loads/row)!
        TTI_SFPSWAP(0u, 4u, 0u, 9u);
        TTI_SFPSWAP(0u, 5u, 1u, 9u);
        TTI_SFPLOAD(4u, 3u, 0u, 128u);
        TTI_SFPSWAP(0u, 6u, 2u, 9u);
        TTI_SFPLOAD(5u, 3u, 0u, 130u);
        TTI_SFPSWAP(0u, 7u, 3u, 9u);
        TTI_SFPLOAD(6u, 3u, 0u, 144u);

        TTI_SFPSWAP(0u, 4u, 0u, 9u);
        TTI_SFPLOAD(7u, 3u, 0u, 146u);
        TTI_SFPSWAP(0u, 5u, 1u, 9u);
        TTI_SFPLOAD(4u, 3u, 0u, 160u);
        TTI_SFPSWAP(0u, 6u, 2u, 9u);
        TTI_SFPLOAD(5u, 3u, 0u, 162u);
        TTI_SFPSWAP(0u, 7u, 3u, 9u);
        TTI_SFPLOAD(6u, 3u, 0u, 176u);

        TTI_SFPSWAP(0u, 4u, 0u, 9u);
        TTI_SFPLOAD(7u, 3u, 0u, 178u);
        TTI_SFPSWAP(0u, 5u, 1u, 9u);
        TTI_SFPLOAD(4u, 3u, 0u, 192u);
        TTI_SFPSWAP(0u, 6u, 2u, 9u);
        TTI_SFPLOAD(5u, 3u, 0u, 194u);
        TTI_SFPSWAP(0u, 7u, 3u, 9u);
        TTI_SFPLOAD(6u, 3u, 0u, 208u);

        TTI_SFPSWAP(0u, 4u, 0u, 9u);
        TTI_SFPLOAD(7u, 3u, 0u, 210u);
        TTI_SFPSWAP(0u, 5u, 1u, 9u);
        TTI_SFPLOAD(4u, 3u, 0u, 224u);
        TTI_SFPSWAP(0u, 6u, 2u, 9u);
        TTI_SFPLOAD(5u, 3u, 0u, 226u);
        TTI_SFPSWAP(0u, 7u, 3u, 9u);
        TTI_SFPLOAD(6u, 3u, 0u, 240u);

        TTI_SFPSWAP(0u, 4u, 0u, 9u);
        TTI_SFPLOAD(7u, 3u, 0u, 242u);
        TTI_SFPSWAP(0u, 5u, 1u, 9u);
        TTI_SFPSWAP(0u, 6u, 2u, 9u);
        TTI_SFPSWAP(0u, 7u, 3u, 9u);

        TTI_SFPSWAP(0u, 1u, 0u, 9u);
        TTI_SFPSWAP(0u, 3u, 2u, 9u);

        sfpu_hmax8_l0_l2();

        TTI_SFPLOAD(1u, 3u, 0u, 0u);  // m0_old
        TTI_SFPLOAD(3u, 3u, 0u, 16u); // m1_old
        if (kv0_gt0) {
            TTI_SFPMOV(0u, 1u, 6u, 0u); // L6 = m0_old
            TTI_SFPMOV(0u, 3u, 7u, 0u); // L7 = m1_old
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPSWAP(0u, 3u, 2u, 9u);
            TTI_SFPSTORE(0u, 3u, 0u, 0u);    // m0_new
            TTI_SFPSTORE(2u, 3u, 0u, 16u);   // m1_new
            TTI_SFPADD(10u, 6u, 0u, 0u, 2u); // L0 = d0 = m0_old - m0_new <= 0
            TTI_SFPADD(10u, 7u, 2u, 2u, 2u); // L2 = d1 = m1_old - m1_new <= 0
            TTI_SFPSTORE(0u, 3u, 0u, 32u);   // d0 -> Dst[32+4r]+0
            TTI_SFPSTORE(2u, 3u, 0u, 48u);   // d1 -> Dst[48+4r]+0
        } else {
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPSWAP(0u, 3u, 2u, 9u);
            TTI_SFPSTORE(0u, 3u, 0u, 0u);
            TTI_SFPSTORE(2u, 3u, 0u, 16u);
        }
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    if (kv0_gt0) {
        // Tree-reduce min(d0[0..3]) & min(d1[0..3]) in 14 pipelined ops -> wake TRISC2 to pack 256 B flag!
        TTI_SFPLOAD(0u, 3u, 0u, 32u);
        TTI_SFPLOAD(2u, 3u, 0u, 48u);
        TTI_SFPLOAD(1u, 3u, 0u, 36u);
        TTI_SFPLOAD(3u, 3u, 0u, 52u);
        TTI_SFPSWAP(0u, 0u, 1u, 9u); // L0 = min(d0[0], d0[1])
        TTI_SFPSWAP(0u, 2u, 3u, 9u); // L2 = min(d1[0], d1[1])
        TTI_SFPLOAD(4u, 3u, 0u, 40u);
        TTI_SFPLOAD(6u, 3u, 0u, 56u);
        TTI_SFPLOAD(5u, 3u, 0u, 44u);
        TTI_SFPLOAD(7u, 3u, 0u, 60u);
        TTI_SFPSWAP(0u, 4u, 5u, 9u); // L4 = min(d0[2], d0[3])
        TTI_SFPSWAP(0u, 6u, 7u, 9u); // L6 = min(d1[2], d1[3])
        TTI_SFPSWAP(0u, 0u, 4u, 9u); // L0 = min_d0
        TTI_SFPSWAP(0u, 2u, 6u, 9u); // L2 = min_d1
        TTI_SFPSTORE(0u, 3u, 0u, 58u);
        TTI_SFPSTORE(2u, 3u, 0u, 62u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        TTI_SEMPOST(NC_VIS_SEM_ALPHA); // Wake TRISC2 to pack 256 B flag while Pass 2 runs!
    }

    // Pass 2: 4-pipe VLIW 4-cycle/vec SFPLOADMACRO L12-clamped Schraudolph (100% BIT-EXACT!)
    if constexpr (Clamp) {
        TTI_SFPLOADI(4u, 8u, 0x44B8u);
        TTI_SFPLOADI(4u, 10u, 0xAA3Bu);
        for (uint32_t r = 0u; r < 4u; ++r) {
            TTI_SFPLOADI(0u, 8u, 0x4B41u);
            TTI_SFPLOADI(0u, 10u, 0xFBD4u);
            TTI_SFPLOAD(6u, 3u, 0u, 0u); // m0_new
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            TTI_SFPMAD(6u, 4u, 0u, 6u, 1u); // L6 = b - a * m0_new
            TTI_SFPNOP;
            sfpu_pass2_6tile_macro_tti<64u>();
            TTI_SFPADD(10u, 5u, 7u, 0u, 0u);
            TTI_SFPNOP;
            TTI_SFPSTORE(0u, 3u, 0u, 34u); // sum_P0 -> Dst[32+4r]+2

            TTI_SFPLOADI(0u, 8u, 0x4B41u);
            TTI_SFPLOADI(0u, 10u, 0xFBD4u);
            TTI_SFPLOAD(6u, 3u, 0u, 16u); // m1_new
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            TTI_SFPMAD(6u, 4u, 0u, 6u, 1u); // L6 = b - a * m1_new
            TTI_SFPNOP;
            sfpu_pass2_6tile_macro_tti<80u>();
            TTI_SFPADD(10u, 5u, 7u, 0u, 0u);
            TTI_SFPNOP;
            TTI_SFPSTORE(0u, 3u, 0u, 50u); // sum_P1 -> Dst[48+4r]+2

            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
    } else {
        TTI_SFPLOADI(3u, 8u, 0x44B8u);
        TTI_SFPLOADI(3u, 10u, 0xAA3Bu);
        for (uint32_t r = 0u; r < 4u; ++r) {
            TTI_SFPLOADI(4u, 8u, 0x4B41u);
            TTI_SFPLOADI(4u, 10u, 0xFBD4u);
            TTI_SFPLOAD(6u, 3u, 0u, 0u);
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            TTI_SFPMAD(6u, 3u, 4u, 6u, 1u);
            TTI_SFPNOP;
            sfpu_pair_schraudolph_tti<64u, 96u>();
            sfpu_pair_schraudolph_tti<128u, 160u>();
            sfpu_pair_schraudolph_tti<192u, 224u>();
            TTI_SFPADD(10u, 5u, 7u, 0u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 34u);

            TTI_SFPLOADI(4u, 8u, 0x4B41u);
            TTI_SFPLOADI(4u, 10u, 0xFBD4u);
            TTI_SFPLOAD(6u, 3u, 0u, 16u);
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            TTI_SFPMAD(6u, 3u, 4u, 6u, 1u);
            TTI_SFPNOP;
            sfpu_pair_schraudolph_tti<80u, 112u>();
            sfpu_pair_schraudolph_tti<144u, 176u>();
            sfpu_pair_schraudolph_tti<208u, 240u>();
            TTI_SFPADD(10u, 5u, 7u, 0u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 50u);

            TTI_INCRWC(0u, 4u, 0u, 0u);
        }
    }

    // All P0[0..5] & P1[0..5] are written! Release TRISC2 IMMEDIATELY to overlap P packing with Pass 3 & Rescale!
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(NC_SEM_FILLED);

    bool chg0 = false;
    bool chg1 = false;
    if (kv0_gt0) {
        while (*(const volatile uint32_t *)(NC_VIS_ALPHA_FLAG_ADDR + 256u) != kv0) {
            FENCE();
        }
        const volatile uint16_t *fl = (const volatile uint16_t *)NC_VIS_ALPHA_FLAG_ADDR;
        const uint32_t b0 = (uint32_t(fl[1]) | uint32_t(fl[17]) | uint32_t(fl[33]) | uint32_t(fl[49])) & 0x7FFFu;
        const uint32_t b1 = (uint32_t(fl[65]) | uint32_t(fl[81]) | uint32_t(fl[97]) | uint32_t(fl[113])) & 0x7FFFu;
        chg0 = (b0 != 0u);
        chg1 = (b1 != 0u);
    }
    chg_mask_out = (chg0 ? 1u : 0u) | (chg1 ? 2u : 0u);

    // Pass 3: conditional exact Chebyshev alpha + interleaved ZERO-SFPNOP hsum8 + l0/l1 update!
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (chg0) {
            TTI_SFPLOAD(0u, 3u, 0u, 32u); // d0 <= 0
            TTI_REPLAY(0u, 24u, 0u, 0u);  // L2 = exact alpha0
            TTI_SFPSTORE(2u, 3u, 0u, 32u);
        }
        if (chg1) {
            TTI_SFPLOAD(0u, 3u, 0u, 48u); // d1 <= 0
            TTI_REPLAY(0u, 24u, 0u, 0u);  // L2 = exact alpha1
            TTI_SFPSTORE(2u, 3u, 0u, 48u);
        }
        TTI_SFPLOAD(0u, 3u, 0u, 34u); // sum_P0
        TTI_SFPLOAD(2u, 3u, 0u, 50u); // sum_P1
        sfpu_hsum8_l0_l2();
        if (kv0_gt0) {
            if (chg0) {
                TTI_SFPLOAD(4u, 3u, 0u, 32u); // alpha0
            }
            if (chg1) {
                TTI_SFPLOAD(5u, 3u, 0u, 48u); // alpha1
            }
            TTI_SFPLOAD(1u, 3u, 0u, 2u);  // l0_old
            TTI_SFPLOAD(3u, 3u, 0u, 18u); // l1_old
            if (chg0) {
                TTI_SFPMAD(1u, 4u, 0u, 0u, 0u);
            } else {
                TTI_SFPADD(10u, 1u, 0u, 0u, 0u);
            }
            if (chg1) {
                TTI_SFPMAD(3u, 5u, 2u, 2u, 0u);
            } else {
                TTI_SFPADD(10u, 3u, 2u, 2u, 0u);
            }
        }
        TTI_SFPSTORE(0u, 3u, 0u, 2u);  // l0_new
        TTI_SFPSTORE(2u, 3u, 0u, 18u); // l1_new
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
}

// 1-cycle TTI Phase B Online Softmax for one Q tile (tail / single-Q / exact-exp / HiFi4 fallback, stride 32).
template <uint32_t SBase, uint32_t MBase, uint32_t LBase, uint32_t ABase>
[[gnu::noinline]] static void phase_b_one_q_tti(uint32_t n_kv, bool kv0_gt0, bool use_exact_exp, bool use_hifi4) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        TTI_SFPLOAD(0u, 3u, 0u, SBase + 0u);
        TTI_SFPLOAD(1u, 3u, 0u, SBase + 2u);
        TTI_SFPSWAP(0u, 1u, 0u, 9u);
        if (n_kv > 1u) {
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 32u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 34u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
        }
        if (n_kv > 2u) {
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 64u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 66u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
        }
        if (n_kv > 3u) {
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 96u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 98u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
        }
        if (n_kv > 4u) {
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 128u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 130u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
        }
        if (n_kv > 5u) {
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 160u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, SBase + 162u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
        }
        sfpu_hmax8_l0();

        TTI_SFPLOAD(1u, 3u, 0u, MBase);
        if (kv0_gt0) {
            TTI_SFPMOV(0u, 1u, 6u, 0u);
            sfpu_max_l0_l1();
            TTI_SFPSTORE(0u, 3u, 0u, MBase);
            TTI_SFPMOV(0u, 0u, 3u, 0u);
            TTI_SFPADD(10u, 6u, 3u, 0u, 2u);
            TTI_SFPMOV(0u, 3u, 6u, 0u);
            TTI_REPLAY(0u, 24u, 0u, 0u);
            TTI_SFPSTORE(2u, 3u, 0u, ABase);
        } else {
            sfpu_max_l0_l1();
            TTI_SFPSTORE(0u, 3u, 0u, MBase);
            TTI_SFPMOV(0u, 0u, 6u, 0u);
        }

        if (!use_exact_exp && !use_hifi4) {
            TTI_SFPLOADI(3u, 8u, 0x44B8u);
            TTI_SFPLOADI(3u, 10u, 0xAA3Bu);
            TTI_SFPLOADI(4u, 8u, 0x4B41u);
            TTI_SFPLOADI(4u, 10u, 0xFBD4u);
            TTI_SFPMAD(6u, 3u, 4u, 6u, 1u);
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            sfpu_dual_schraudolph_tti<SBase + 0u, true, false>();
            if (n_kv > 1u) {
                sfpu_dual_schraudolph_tti<SBase + 32u, true, false>();
            }
            if (n_kv > 2u) {
                sfpu_dual_schraudolph_tti<SBase + 64u, true, false>();
            }
            if (n_kv > 3u) {
                sfpu_dual_schraudolph_tti<SBase + 96u, true, false>();
            }
            if (n_kv > 4u) {
                sfpu_dual_schraudolph_tti<SBase + 128u, true, false>();
            }
            if (n_kv > 5u) {
                sfpu_dual_schraudolph_tti<SBase + 160u, true, false>();
            }
        } else if (!use_hifi4) {
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            sfpu_dual_exact_exp_tti<SBase + 0u, true>();
            if (n_kv > 1u) {
                sfpu_dual_exact_exp_tti<SBase + 32u, true>();
            }
            if (n_kv > 2u) {
                sfpu_dual_exact_exp_tti<SBase + 64u, true>();
            }
            if (n_kv > 3u) {
                sfpu_dual_exact_exp_tti<SBase + 96u, true>();
            }
            if (n_kv > 4u) {
                sfpu_dual_exact_exp_tti<SBase + 128u, true>();
            }
            if (n_kv > 5u) {
                sfpu_dual_exact_exp_tti<SBase + 160u, true>();
            }
        } else {
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            TTI_SFPMOV(0u, 9u, 7u, 2u);
            sfpu_dual_exact_exp_tti<SBase + 0u, false>();
            if (n_kv > 1u) {
                sfpu_dual_exact_exp_tti<SBase + 32u, false>();
            }
            if (n_kv > 2u) {
                sfpu_dual_exact_exp_tti<SBase + 64u, false>();
            }
            if (n_kv > 3u) {
                sfpu_dual_exact_exp_tti<SBase + 96u, false>();
            }
            if (n_kv > 4u) {
                sfpu_dual_exact_exp_tti<SBase + 128u, false>();
            }
            if (n_kv > 5u) {
                sfpu_dual_exact_exp_tti<SBase + 160u, false>();
            }
        }

        TTI_SFPADD(10u, 5u, 7u, 0u, 0u);
        nc_vis_elem::sfpu_hsum8_l0();
        if (kv0_gt0) {
            TTI_SFPLOAD(1u, 3u, 0u, LBase);
            TTI_SFPLOAD(2u, 3u, 0u, ABase);
            TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
        }
        TTI_SFPSTORE(0u, 3u, 0u, LBase);
        TTI_INCRWC(0u, 4u, 0u, 0u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void sfpu_norm_o_128_bf16(uint32_t o_base, uint32_t l_base,
                                                                        uint32_t invl_base) {
    for (uint32_t r = 0u; r < 16u; r += 4u) {
        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, l_base + r));
        TTI_SFPMOV(0u, 9u, 1u, 2u);
        TTI_SFPADD(10u, 9u, 0u, 3u, 2u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 3u, 0u, 0u);
        TTI_SFPARECIP(0u, 0u, 1u, 0u);
        TTI_SFPLOADI(3u, 0u, 0x4000u); // 2.0f
        TTI_SFPMAD(0u, 1u, 3u, 2u, 1u);
        TTI_SFPNOP;
        TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);
        TTI_SFPNOP;
        TTI_SFPMAD(0u, 1u, 3u, 2u, 1u);
        TTI_SFPNOP;
        TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);
        TTI_SFPNOP;
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, invl_base + r));
    }
    tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, invl_base + 0u));
    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, invl_base + 4u));
    tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, invl_base + 8u));
    tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, invl_base + 12u));
    for (uint32_t f = 0u; f < 8u; ++f) {
        const uint32_t ab = o_base + f * 16u;
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t hb = ab + half * 8u;
            const uint32_t r0 = half ? 6u : 4u;
            const uint32_t r1 = half ? 7u : 5u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, hb + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, hb + 2u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, hb + 4u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, hb + 6u));
            tensix_instruction(TT_OP_SFPMUL(0u, r0, 9u, 0u, 0u));
            tensix_instruction(TT_OP_SFPMUL(1u, r0, 9u, 1u, 0u));
            tensix_instruction(TT_OP_SFPMUL(2u, r1, 9u, 2u, 0u));
            tensix_instruction(TT_OP_SFPMUL(3u, r1, 9u, 3u, 0u));
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 1u, 1u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 2u, 2u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 3u, 3u, 1u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, hb + 0u));
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, hb + 2u));
            tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, hb + 4u));
            tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, hb + 6u));
        }
    }
}

[[gnu::noinline]] static void run_vis_fa_trisc1() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t num_kv_blks = d.p0;
    if (num_kv_blks == 0u) {
        return;
    }
    const bool has_q1 = (d.p1 != 0u);
    const bool use_exact_exp = ((d.p2 & 1u) != 0u);
    const bool use_hifi4 = ((d.p2 & 2u) != 0u);
    const bool use_fid_step2 = ((d.p2 & 4u) != 0u);
    const bool use_hifi3 = ((d.p2 & 8u) != 0u);
    const bool use_lofi_pv = ((d.p2 & 16u) != 0u);
    const bool use_lofi_qk = ((d.p2 & 32u) != 0u);
    const uint32_t n_ph_base = use_hifi4 ? 4u : (use_hifi3 ? 3u : 2u);
    const uint32_t n_ph_qk = use_lofi_qk ? 1u : n_ph_base;
    const uint32_t n_ph_pv = use_lofi_pv ? 1u : n_ph_base;
    const uint32_t n_q = has_q1 ? 2u : 1u;
    const bool prof_fa = (d.p3 != 0u);
    volatile uint32_t *fa_prof = (volatile uint32_t *)NC_VIS_FA_PROF_ADDR;

    while (d.sem_init_done != seq) {
        FENCE();
    }

    TTI_SETC16(15u, 0x0800u); // Mode 3: SrcA += 0, SrcB += 8
    TTI_SETC16(31u, 0x0000u); // Mode 3: Dst += 0, Fid += 0
    TTI_SETC16(30u, 0x0000u); // Mode 2: Dst += 0, Fid += 0
    tensix_instruction(TT_OP_SETC16(32u, (use_fid_step2 && (n_ph_qk == 2u || n_ph_pv == 2u)) ? 0x4000u : 0x2000u));
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    nc_vis_elem::sfpu_init_exp_consts();
    nc_vis_elem::sfpu_record_exp_neg_replay0();
    sfpu_init_fa_macros();

    // Zero O0[256..383] (blocks 16..23) and optional O1[384..511] (blocks 24..31)
    const uint32_t zb_end = has_q1 ? 32u : 24u;
    for (uint32_t z = 16u; z < zb_end; ++z) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, z));
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    nc_vis_elem::sfpu_load_imm32(0u, 0xD9000000u); // -2^51
    TTI_SFPMOV(0u, 9u, 1u, 2u);                    // 0.0f
    for (uint32_t r = 0u; r < 16u; r += 4u) {
        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 0u + r)); // m0 @ Dst[0..15]+0 (even)
        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, 2u + r)); // l0 @ Dst[0..15]+2 (odd)
        if (has_q1) {
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 16u + r)); // m1 @ Dst[16..31]+0 (even)
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, 18u + r)); // l1 @ Dst[16..31]+2 (odd)
        }
    }
    *(volatile uint32_t *)(NC_VIS_ALPHA_FLAG_ADDR + 256u) = 0u;
    FENCE();
    TTI_STALLWAIT(STALL_MATH | STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(NC_SEM_BLK_FREE);

    for (uint32_t kv0 = 0u; kv0 < num_kv_blks; kv0 += 6u) {
        const uint32_t n_kv = (num_kv_blks - kv0 < 6u) ? (num_kv_blks - kv0) : 6u;
        const uint32_t tp_a0 = prof_fa ? PHYS_RD32(0xFFB121F0u) : 0u;

        // Phase A: Interleaved S0[j]=64+32*j & S1[j]=80+32*j = Q @ K^T (4-bank Dst rotation -> ZERO RAW stall!)
        TTI_SETC16(14u, 0x0810u); // Mode 2: SrcA += 16, SrcB += 8
        TTI_SETC16(15u, 0x0800u); // Mode 3: SrcA += 0, SrcB += 8
        for (uint32_t z = 4u; z < 16u; z += 2u) {
            tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, z));
            if (has_q1) {
                tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, z + 1u));
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        uint32_t step_masks[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        bool any_mask = false;
        for (uint32_t j = 0u; j < n_kv; ++j) {
            const uint32_t kv = kv0 + j;
            while (d.w_ready <= kv) {
                FENCE();
            }
            const uint32_t vk = d.slot_flags[kv & 15u] & 15u;
            step_masks[j] = vk;
            if (vk != 0u) {
                any_mask = true;
            }
            for (uint32_t q = 0u; q < 2u; ++q) {
                if (has_q1) {
                    emit_qkt_dual_mvmul_tti<false, 2u>(n_ph_qk);
                    emit_qkt_dual_mvmul_tti<true, 3u>(n_ph_qk);
                } else {
                    emit_qkt_mvmul_tti<64u, 3u>(n_ph_qk);
                }
            }
            if (j + 1u < n_kv) {
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
                TTI_INCRWC(0u, 8u, 0u, 0u);
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

        // Release TRISC0 immediately to unpack any boundary mask (Dst[32..55]) & pre-unpack V[0]!
        TTI_STALLWAIT(STALL_SFPU | STALL_SYNC, WAIT_FPU);
        TTI_SEMPOST(NC_SEM_PHASE_A_DONE);
        uint32_t tp_b0 = 0u;
        if (prof_fa) {
            wait_tensix(WAIT_FPU);
            tp_b0 = PHYS_RD32(0xFFB121F0u);
            fa_prof[0] += tp_b0 - tp_a0;
        }

        if (any_mask) {
            nc_vis_elem::sem_take_mth(NC_SEM_EMPTY);
            for (uint32_t j = 0u; j < n_kv; ++j) {
                if (step_masks[j] == 0u) {
                    continue;
                }
                const uint32_t md = 32u + j * 4u;
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, md + 0u)); // even cols mask
                tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, md + 2u)); // odd  cols mask
                for (uint32_t qi = 0u; qi < n_q; ++qi) {
                    const uint32_t sb = (qi ? 80u : 64u) + j * 32u;
                    for (uint32_t r = 0u; r < 16u; r += 4u) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, sb + r + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, sb + r + 2u));
                        TTI_SFPADD(10u, 0u, 4u, 0u, 0u);
                        TTI_SFPADD(10u, 1u, 5u, 1u, 0u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, sb + r + 0u));
                        tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, sb + r + 2u));
                    }
                }
            }
        }

        // Phase B: 6-KV Super-Step Online Softmax + Bit-Exact alpha==1.0 O-Rescale Skip!
        uint32_t chg_mask = 3u;
        if (has_q1 && n_kv == 6u && !use_exact_exp && !use_hifi4) {
            phase_b_dual_q_fast_tti<true>(kv0, chg_mask);
        } else {
            phase_b_one_q_tti<64u, 0u, 2u, 32u>(n_kv, kv0 > 0u, use_exact_exp, use_hifi4);
            if (has_q1) {
                phase_b_one_q_tti<80u, 16u, 18u, 48u>(n_kv, kv0 > 0u, use_exact_exp, use_hifi4);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            TTI_SEMPOST(NC_SEM_FILLED);
        }
        uint32_t tp_r0 = 0u;
        if (prof_fa) {
            wait_tensix(WAIT_SFPU);
            tp_r0 = PHYS_RD32(0xFFB121F0u);
            fa_prof[1] += tp_r0 - tp_b0;
        }

        if (kv0 > 0u) {
            if (chg_mask & 1u) {
                sfpu_rescale_o_128_macro_tti<256u, 32u>();
            }
            if (has_q1 && (chg_mask & 2u)) {
                sfpu_rescale_o_128_macro_tti<384u, 48u>();
            }
        }
        uint32_t tp_c0 = 0u;
        if (prof_fa) {
            wait_tensix(WAIT_SFPU);
            tp_c0 = PHYS_RD32(0xFFB121F0u);
            fa_prof[2] += tp_c0 - tp_r0;
        }

        // Phase C: O0 += sum_j P0[j] @ V[j], O1 += sum_j P1[j] @ V[j] (ZERO-INCRWC 1-cycle TTI_MVMUL!)
        TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        TTI_SETC16(14u, 0x0010u); // Mode 2: SrcA += 16, SrcB += 0
        TTI_SETC16(15u, 0x0880u); // Mode 3: SrcA = 0 (Clr), SrcB += 8
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t j = 0u; j < n_kv; ++j) {
            if (!has_q1) {
                // q = 0 (clears SrcA only, keeps P in SrcB!)
                emit_pv_group_tti<256u, 0u, 0u>(n_ph_pv);
                emit_pv_group_tti<264u, 1u, 1u>(n_ph_pv);
                // q = 1 (clears both SrcA & SrcB!)
                emit_pv_group_tti<320u, 0u, 0u>(n_ph_pv);
                emit_pv_group_tti<328u, 1u, 3u>(n_ph_pv);
            } else {
                // q = 0 (clears SrcA only, keeps P in SrcB!)
                emit_pv_quad_tti<256u, 264u, 384u, 392u, 1u>(n_ph_pv);
                // q = 1 (clears both SrcA & SrcB!)
                emit_pv_quad_tti<320u, 328u, 448u, 456u, 3u>(n_ph_pv);
            }
        }

        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        TTI_SEMPOST(NC_SEM_BLK_FREE);
        if (prof_fa) {
            wait_tensix(WAIT_FPU);
            fa_prof[3] += PHYS_RD32(0xFFB121F0u) - tp_c0;
        }
    }

    // Epilogue: normalize O0 /= l0 (Dst[0..15]+2) and optional O1 /= l1 (Dst[16..31]+2) -> RNE BF16!
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_norm_o_128_bf16(256u, 2u, 32u);
    if (has_q1) {
        sfpu_norm_o_128_bf16(384u, 18u, 48u);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(NC_SEM_EMPTY);

    TTI_SFPCONFIG(0u, 8u, 1u);
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif NC_TRISC_IDX == 2

template <uint32_t DstRow> static inline void pack_2blks_tti(uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    TTI_SETADC(4u, 0u, 1u, DstRow);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

template <uint32_t DstRow> static inline void pack_16blks_tti(uint32_t out_l1) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, out_l1);
    TTI_SETADC(4u, 0u, 1u, DstRow);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    for (uint32_t b = 1u; b < 16u; ++b) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

[[gnu::noinline]] static void run_vis_fa_trisc2() {
    volatile NcVisTriscDesc &d = vis_desc();
    const uint32_t seq = d.op;
    const uint32_t num_kv_blks = d.p0;
    if (num_kv_blks == 0u) {
        FENCE();
        d.out_ready = seq;
        FENCE();
        return;
    }
    const bool has_q1 = (d.p1 != 0u);
    const bool use_exact_exp = ((d.p2 & 1u) != 0u);
    const bool use_hifi4 = ((d.p2 & 2u) != 0u);
    const uint32_t p_l1 = d.addr2;
    const uint32_t o_face_l1 = d.addr3;
    const uint32_t p_tile_b = use_hifi4 ? 1024u : 512u;
    const uint32_t p_stride = has_q1 ? (p_tile_b * 2u) : p_tile_b;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    nc_vis_elem::pack_set_mode(use_hifi4 ? 0u : 1u);

    for (uint32_t kv0 = 0u; kv0 < num_kv_blks; kv0 += 6u) {
        const uint32_t n_kv = (num_kv_blks - kv0 < 6u) ? (num_kv_blks - kv0) : 6u;
        const bool fast_dual_q = has_q1 && (n_kv == 6u) && !use_exact_exp && !use_hifi4;
        if (kv0 > 0u && fast_dual_q) {
            TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_VIS_SEM_ALPHA, 1u);
            TTI_SEMGET(NC_VIS_SEM_ALPHA);
            pack_2blks_tti<56u>(NC_VIS_ALPHA_FLAG_ADDR);
            wait_tensix(WAIT_PACK);
            *(volatile uint32_t *)(NC_VIS_ALPHA_FLAG_ADDR + 256u) = kv0;
            FENCE();
        }
        TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u);
        TTI_SEMGET(NC_SEM_FILLED);
        if (has_q1 && n_kv == 6u) {
            // 3-stage pipelined 16-blk PACR bursts: release TRISC0/1 on P[0..1], P[2..3], P[4..5] concurrently!
            pack_16blks_tti<64u>(p_l1);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_P_PACKED);
            pack_16blks_tti<128u>(p_l1 + 2u * p_stride);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_P_PACKED);
            pack_16blks_tti<192u>(p_l1 + 4u * p_stride);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_P_PACKED);
        } else if (has_q1) {
            nc_vis_elem::pack_blocks(64u, n_kv * 8u, p_l1, !use_hifi4);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_P_PACKED);
        } else {
            for (uint32_t j = 0u; j < n_kv; ++j) {
                nc_vis_elem::pack_blocks(64u + j * 32u, 4u, p_l1 + j * p_stride, !use_hifi4);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(NC_SEM_P_PACKED);
        }
    }

    // Final O0 (+ optional O1) BF16 pack directly interleaved by face into kOutFace (ZERO BRISC copy!)
    TTI_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_EMPTY, 1u);
    TTI_SEMGET(NC_SEM_EMPTY);
    nc_vis_elem::pack_set_mode(1u);
    for (uint32_t f = 0u; f < 8u; ++f) {
        nc_vis_elem::pack_blocks(256u + f * 16u, 4u, o_face_l1 + f * 1024u, true);
        if (has_q1) {
            nc_vis_elem::pack_blocks(384u + f * 16u, 4u, o_face_l1 + f * 1024u + 512u, true);
        }
    }
    wait_tensix(WAIT_PACK);
    nc_vis_elem::pack_set_mode(0u);
    wait_tensix(WAIT_PACK);
    FENCE();
    d.out_ready = seq;
    FENCE();
}

#endif // NC_TRISC_IDX

} // namespace nc_vis_fa
