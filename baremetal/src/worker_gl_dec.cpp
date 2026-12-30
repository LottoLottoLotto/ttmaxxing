// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Co-resident 4-RISC worker (NCRISC + TRISC0/1/2) for Muse-Glimmer-1.5-30B bare-metal decode.
// Supports arbitrary K up to 19,968 (1,248 tiles) in both BFP8 & BFP4, R=1 and R=8, packing FP32 directly to L1.
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "gl_dec_common.h"

#ifndef GL_WORKER_RISC
#error "Define GL_WORKER_RISC = 1..4"
#endif

namespace {

static inline volatile GlMailbox &mb() {
    return *(volatile GlMailbox *)GL_MB_ADDR;
}

static inline void disable_dcache_and_sg() {
    __asm__ volatile("csrrsi x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw\n\t"
                     "li t1, 0x40008\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw"
                     :
                     :
                     : "t1", "memory");
}

#if GL_WORKER_RISC != GL_RISC_NCRISC

static inline void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}

static inline void set_base_ctx_pipelined(L1Base base, uint32_t ctx, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base) + ctx));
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

[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u, 47u, 48u, 49u, 50u, 51u, 52u, 53u, 54u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
#if GL_WORKER_RISC == GL_RISC_TRISC0
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
#elif GL_WORKER_RISC == GL_RISC_TRISC1
    TTI_SFPENCC(0u, 0u, 0u, 0u);
    TTI_SETC16(12u, 0x0000u);
    TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0000u);
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(18u, 0x4010u);
    TTI_SETC16(34u, 0x0000u);
    TTI_SETC16(16u, 0x8080u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(17u, 0x8080u);
    TTI_SETC16(33u, 0x8500u);
    TTI_SETC16(13u, 0x8080u);
    TTI_SETC16(29u, 0x8800u);
#elif GL_WORKER_RISC == GL_RISC_TRISC2
    TTI_SETC16(37u, 0x0000u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETC16(40u, 0x0041u);
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(4u, 15u, 0u);
#endif
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
}

#endif

#if GL_WORKER_RISC == GL_RISC_NCRISC

static void run_mvmul_ncrisc() {
    // TRISC2 packs directly into GL_LOCAL_OUT_ADDR; NCRISC stays idle during MVMUL.
}

#elif GL_WORKER_RISC == GL_RISC_TRISC0

static void run_mvmul_trisc0() {
    volatile GlMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t num_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    const uint32_t x_sub_stride = m.x_sub_stride;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t tile_bytes =
        (m.wfmt == GL_WFMT_BFP4 || m.wfmt == GL_WFMT_BFP4_NT) ? 144u
        : (m.wfmt == GL_WFMT_BF16_T || m.wfmt == GL_WFMT_BF16_NT) ? 512u
        : 272u;
    const bool row1 = (m.num_rows == 1u);
    const uint32_t x_tile_bytes = row1 ? 32u : 256u;
    const uint32_t x_base = m.x_act_addr;
    const uint32_t w_base = m.w_base_l1;
    const uint32_t ring_slots = m.w_ring_slots;
    const uint32_t ring_stride = m.w_ring_stride;

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, GL_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_FILLED));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    uint32_t slot = 0u;
    for (uint32_t s = 0u; s < total; ++s) {
        while (m.w_ready <= s) {
            FENCE();
        }
        const uint32_t w_addr = w_base + slot * ring_stride;
        if (++slot == ring_slots) {
            slot = 0u;
        }
        // Hardware Law #6: use mask 10u so ch1_x = 1023 is preserved!
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);

        if (k_tiles <= 128u) {
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
            set_dma_reg((k_tiles << 16) | 16u);
            tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
            set_base_pipelined(L1Base::Unpack0, w_addr);
            for (uint32_t nb = 0u; nb < num_sub; ++nb) {
                const uint32_t x_nb = x_base + nb * x_sub_stride;
                if (nb > 0u) {
                    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
                }
                set_base_pipelined(L1Base::Unpack1, x_nb);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
                TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
                TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);

                for (uint32_t k = 0u; k < k_tiles; k += 4u) {
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                }
            }
        } else {
            for (uint32_t nb = 0u; nb < num_sub; ++nb) {
                const uint32_t x_nb = x_base + nb * x_sub_stride;
                for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
                    const uint32_t rem = k_tiles - first_t;
                    const uint32_t ct = (rem < 128u) ? rem : 128u;
                    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
                    set_dma_reg((ct << 16) | 16u);
                    tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
                    set_base_pipelined(L1Base::Unpack0, w_addr + first_t * tile_bytes);
                    set_base_pipelined(L1Base::Unpack1, x_nb + first_t * x_tile_bytes);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
                    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
                    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);

                    for (uint32_t k = 0u; k < ct; k += 4u) {
                        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    }
                }
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        m.w_free = s + 1u;
        FENCE();
    }
}

// 4-strip x 64-row (64x64) multi-tile GEMM - TRISC0 (1x SrcA W unpack across 128 tokens, BF16 or BFP8 X!)
[[gnu::noinline, gnu::optimize("O3")]] static void run_mvmul_mt_trisc0() {
    volatile GlMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t rg = m.num_sub;
    const uint32_t m_blks = (rg > 8u) ? 2u : 1u;
    const uint32_t m_rg0 = (rg > 8u) ? 8u : rg;
    const bool act_bfp8 = (m.vec_mode == 1u);
    const bool compact_bf16 = (m.vec_mode == 2u);
    const uint32_t x_base = m.x_act_addr;
    const uint32_t w_base = m.w_base_l1;
    const uint32_t ring_slots = m.w_ring_slots;
    const uint32_t ring_stride = m.w_ring_stride;

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, act_bfp8 ? 1023u : (m_rg0 * 128u - 1u), 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, GL_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_FILLED));
    tensix_instruction(TT_OP_SETDMAREG(0u, 0u, 0u, 4u)); // GPR 2 lo = 0
    tensix_instruction(TT_OP_SETDMAREG(0u, 0u, 0u, 5u)); // GPR 2 hi = 0
    wrcfg_reg(65u, (k_tiles << 16) | 16u);
    if (act_bfp8) {
        wrcfg_reg(209u, 68u); // 1,088 B >> 4 = 68 (16B-word stride per K-tile for CFGSHIFTMASK!)
    } else {
        if (compact_bf16) {
            wrcfg_reg(112u, ((m_rg0 * 128u) << 16) | 0x10u | uint32_t(DataFormat::BF16));
            wrcfg_reg(113u, 0x08u);
        }
        set_base_pipelined(L1Base::Unpack1, x_base);
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    uint32_t w_slot = 0u;
    uint32_t last_valid_slot = 0u;
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t s_end = ((nb + 1u) * 4u < total) ? ((nb + 1u) * 4u) : total;
        while (m.w_ready < s_end) {
            FENCE();
        }
        // Preload 4 strip L1 bases into Tensix GPR 8..11 ONCE per N-block (pad tail with last valid strip)!
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint32_t sl;
            if (nb * 4u + s < total) {
                sl = w_slot;
                last_valid_slot = sl;
                if (++w_slot == ring_slots) w_slot = 0u;
            } else {
                sl = last_valid_slot;
            }
            const uint32_t b = (w_base + sl * ring_stride) / 16u - 1u;
            const uint32_t r16 = (8u + s) * 2u;
            tensix_instruction(TT_OP_SETDMAREG(0u, b & 0xFFFFu, 0u, r16));
            tensix_instruction(TT_OP_SETDMAREG(0u, b >> 16, 0u, r16 + 1u));
        }

        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 1u);
        if (act_bfp8) {
            set_base_pipelined(L1Base::Unpack1, x_base);
            if (m_blks == 2u) {
                set_dma_reg((x_base + k_tiles * 1088u) / 16u - 1u);
                tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(L1Base::Unpack1) + 1u));
            }
            TTI_NOP;
            TTI_NOP;
        }

        if (m_blks == 1u) {
            if (!act_bfp8) {
                TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 2u);
                for (uint32_t k = 0u; k < k_tiles; ++k) {
                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                    TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_SETADC(1u, 1u, 1u, 0u);
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 16u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(11u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_SETADC(1u, 1u, 1u, 32u);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 48u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
                }
            } else {
                for (uint32_t k = 0u; k < k_tiles; ++k) {
                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                    TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_SETADC(1u, 1u, 1u, 0u);
                    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 10u);
                    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 16u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                    TTI_CFGSHIFTMASK(1u, 3u, 31u, 0u, 0u, 124u);
                    TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(11u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_SETADC(1u, 1u, 1u, 32u);
                    TTI_NOP;
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 48u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
                }
            }
        } else {
            if (!act_bfp8) {
                for (uint32_t k = 0u; k < k_tiles; ++k) {
                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_SETADC(1u, 1u, 1u, 0u);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 16u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                    TTI_STALLWAIT(1u, WAIT_UNPACK1);
                    tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, k));
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(11u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_SETADC(1u, 1u, 1u, 32u);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 48u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);

                    TTI_STALLWAIT(1u, WAIT_UNPACK1);
                    tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, k_tiles + k));
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                }
            } else {
                for (uint32_t k = 0u; k < k_tiles; ++k) {
                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_SETADC(1u, 1u, 1u, 0u);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 16u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
                    if (k > 0u) {
                        TTI_CFGSHIFTMASK(1u, 3u, 31u, 0u, 0u, 125u);
                    }
                    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 10u);
                    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);

                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(11u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_SETADC(1u, 1u, 1u, 32u);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 48u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);

                    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK1);
                    TTI_CFGSHIFTMASK(1u, 3u, 31u, 0u, 0u, 124u);
                    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 10u);
                    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
                    TTI_UNPACR(1u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                }
            }
        }
        // Release W-ring slots via THCON GPR 2 (zero CPU stall!)
        TTI_STALLWAIT(STALL_THCON, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SETDMAREG(0u, s_end & 0xFFFFu, 0u, 4u));
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.w_free = total;
    FENCE();
}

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

[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_trisc0() {
    volatile GlMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t count = m.vec_count;
    const uint32_t n_rows = m.vec_rows;
    const uint32_t src0 = m.vec_src0;
    const uint32_t src1 = m.vec_src1;
    const uint32_t out_base = m.vec_out;
    const uint32_t s0 = m.vec_stride0;
    const uint32_t s1 = m.vec_stride1;
    const uint32_t os = m.vec_out_stride;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    unpack0_cfg_f32_direct();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    if (mode == GL_VEC_REDUCE_SUM || mode == GL_VEC_REDUCE_RSQRT) {
        const uint32_t nb = n_rows >> 2;
        unpack0_f32_to_dst(src0, count * nb, 0u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    if (mode == GL_VEC_SUMSQ_16) {
        const uint32_t nb = n_rows >> 2;
        for (uint32_t idx = 0u; idx < count; ++idx) {
            unpack0_f32_to_dst(src0 + idx * s0, nb, idx * n_rows);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    if (mode == GL_VEC_FA_SOFTMAX_BF16) {
        const uint32_t nb = n_rows >> 2;
        unpack0_f32_to_dst(src1, nb, 384u);
        for (uint32_t ks = 0u; ks < count; ++ks) {
            unpack0_f32_to_dst(src0 + ks * n_rows * 64u, nb, ks * 32u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    if (mode == GL_VEC_FA_SOFTMAX_AUTO_BF16) {
        const uint32_t nb = n_rows >> 2;
        unpack0_f32_to_dst(src1, nb, 384u);           // m_old -> Dst[384..407]
        unpack0_f32_to_dst(src1 + 0x0800u, nb, 320u); // l_old -> Dst[320..343]
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            unpack0_f32_to_dst(src0 + ks * n_rows * 64u, nb, ks * 32u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    if (mode == GL_VEC_QKNORM_ROPE_BF16) {
        const uint32_t nb = n_rows >> 2;
        for (uint32_t s = 0u; s < 8u; ++s) {
            unpack0_f32_to_dst(src0 + s * s0, nb, s * n_rows);
        }
        if (count == 1u) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                unpack0_f32_to_dst(src1 + s * 8192u, nb, 192u + s * n_rows);
            }
            for (uint32_t s = 0u; s < 4u; ++s) {
                unpack0_f32_to_dst(s1 + s * 8192u, nb, 288u + s * n_rows);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    if (mode == GL_VEC_KV_PACK_BFP8) {
        // K[8][16][16] FP32 -> Dst[0..127], V[8][16][16] FP32 -> Dst[256..383], cos/sin -> Dst[128..255]
        unpack0_f32_to_dst(src0, 32u, 0u);
        unpack0_f32_to_dst(s0, 32u, 256u);
        if (count == 1u) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                unpack0_f32_to_dst(src1 + s * 8192u, 4u, 128u + s * 16u);
            }
            for (uint32_t s = 0u; s < 4u; ++s) {
                unpack0_f32_to_dst(s1 + s * 8192u, 4u, 192u + s * 16u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    if (mode == GL_VEC_O_ACCUM_F32 || mode == GL_VEC_O_SCALE_F32 || mode == GL_VEC_O_SCALE_GATED_BF16) {
        const uint32_t nb = n_rows >> 2;
        const uint32_t tot_nb = count * nb;
        unpack0_f32_to_dst(src0, tot_nb, 0u);
        if (mode == GL_VEC_O_ACCUM_F32 || mode == GL_VEC_O_SCALE_GATED_BF16) {
            unpack0_f32_to_dst(src1, tot_nb, 192u);
        }
        unpack0_f32_to_dst(s1, nb, 384u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    if (mode == GL_VEC_RMS_RESID || mode == GL_VEC_RMS_RESID_SUMSQ || mode == GL_VEC_RMS_BF16 ||
        mode == GL_VEC_RMS_BFP8) {
        const uint32_t nb = n_rows >> 2;
        const uint32_t resid_in = (mode == GL_VEC_RMS_RESID_SUMSQ) ? m.w_base_l1 : out_base;
        unpack0_f32_to_dst(src1, nb, 368u);       // ir_bcast -> Dst[368 .. 368+n_rows-1] (up to 128 rows!)
        unpack0_f32_to_dst(s1, count, 496u);      // w_quad[count<=4] -> Dst[496 .. 511]
        for (uint32_t idx = 0u; idx < count; ++idx) {
            if (idx > 0u) {
                tensix_instruction(
                    TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, GL_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(GL_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(src0 + idx * s0, nb, 0u);
            if (mode == GL_VEC_RMS_RESID || mode == GL_VEC_RMS_RESID_SUMSQ) {
                unpack0_f32_to_dst(resid_in + idx * os, nb, 192u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        }
        wait_tensix(WAIT_UNPACK0);
        return;
    }

    bool first = true;
    for (uint32_t idx = 0u; idx < count; ++idx) {
        const uint32_t a_base = src0 + idx * s0;
        const uint32_t b_base = src1 + idx * s1;
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 192u) {
            const uint32_t nr = (n_rows - r0 < 192u) ? (n_rows - r0) : 192u;
            const uint32_t nb = nr >> 2;
            if (!first) {
                tensix_instruction(
                    TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, GL_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(GL_SEM_BLK_FREE));
            }
            first = false;
            unpack0_f32_to_dst(a_base + r0 * 64u, nb, 0u);
            unpack0_f32_to_dst(b_base + r0 * 64u, nb, 192u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        }
    }
    wait_tensix(WAIT_UNPACK0);
}

// Fused In-Dst 3-TRISC FlashAttention Loop over n_int unmasked interior 64-tok BFP8 KV blocks - TRISC0!
[[gnu::noinline, gnu::optimize("O3")]] static void run_fa_loop_trisc0() {
    volatile GlMailbox &m = mb();
    const uint32_t n_int = m.num_strips;
    const uint32_t my_nb = m.num_sub; // 1..3
    const uint32_t q_base = m.x_act_addr;
    const uint32_t p_base = m.vec_out;
    const uint32_t w_base = m.w_base_l1;
    const uint32_t ring_slots = m.w_ring_slots;
    const uint32_t ring_stride = m.w_ring_stride;
    const uint32_t bfp8 = uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, my_nb * 128u - 1u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, GL_SEM_BLK_FREE));
    wrcfg_reg(112u, ((my_nb * 128u) << 16) | 0x10u | bf16);
    wrcfg_reg(113u, 0x08u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    auto preload_4_strips = [](uint32_t base, uint32_t stride) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t b = (base + s * stride) / 16u - 1u;
            const uint32_t r16 = (8u + s) * 2u;
            tensix_instruction(TT_OP_SETDMAREG(0u, b & 0xFFFFu, 0u, r16));
            tensix_instruction(TT_OP_SETDMAREG(0u, b >> 16, 0u, r16 + 1u));
        }
    };
    auto unpack_mt_kloop = [](uint32_t k_tiles) {
        TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 1u);
        TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 2u);
        for (uint32_t k = 0u; k < k_tiles; ++k) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
            TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0) + 1u);
            TTI_SETADC(1u, 1u, 1u, 0u);
            TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SETADC(1u, 1u, 1u, 16u);
            TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);

            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0);
            TTI_WRCFG(10u, 0u, uint32_t(L1Base::Unpack0));
            TTI_WRCFG(11u, 0u, uint32_t(L1Base::Unpack0) + 1u);
            TTI_SETADC(1u, 1u, 1u, 32u);
            TTI_NOP;
            TTI_NOP;
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SETADC(1u, 1u, 1u, 48u);
            TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
        }
    };

    uint32_t slot = 0u;
    for (uint32_t step = 0u; step < n_int; ++step) {
        while (m.w_ready <= step) {
            FENCE();
        }
        const uint32_t slot_base = w_base + slot * ring_stride;
        if (++slot == ring_slots) slot = 0u;

        // 1. Multi-Tile Q @ K^T: ALL 4 K-strips x my_nb sub-batches in ONE pass (k_tiles = 8, BFP8 transpose = 1)
        tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
        wrcfg_reg(72u, bfp8 | (1u << 8));
        wrcfg_reg(65u, (8u << 16) | 16u);
        set_base_pipelined(L1Base::Unpack1, q_base);
        preload_4_strips(slot_base, 2176u);
        TTI_NOP;
        TTI_NOP;
        unpack_mt_kloop(8u);

        // Pre-configure V (BFP8 transpose = 0, k_tiles = 4) while TRISC1 runs softmax + TRISC2 packs P!
        tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
        wrcfg_reg(72u, bfp8);
        wrcfg_reg(65u, (4u << 16) | 16u);
        set_base_pipelined(L1Base::Unpack1, p_base);

        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, GL_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));

        // 2. Multi-Tile P @ V: 2 passes of 4 V-strips x my_nb sub-batches (k_tiles = 4, BFP8 transpose = 0)
        const uint32_t v_base = slot_base + 0x2400u;
        for (uint32_t db = 0u; db < 2u; ++db) {
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
            preload_4_strips(v_base + db * 4u * 1088u, 1088u);
            TTI_NOP;
            TTI_NOP;
            unpack_mt_kloop(4u);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        m.w_free = step + 1u;
        FENCE();
    }
}

#elif GL_WORKER_RISC == GL_RISC_TRISC1

static void run_mvmul_trisc1() {
    volatile GlMailbox &m = mb();
    const uint32_t num_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    const uint32_t total = m.num_strips * num_sub;
    const uint32_t k_tiles = m.k_tiles;
    const bool row1 = (m.num_rows == 1u);
    const bool lofi = (m.wfmt == GL_WFMT_BFP4 || m.wfmt == GL_WFMT_BFP4_NT);
    const uint32_t bc = row1 ? 1u : 0u;
    const uint32_t n_ph = lofi ? 1u : 2u;
    const uint32_t rep_len = n_ph * 4u;
    const uint32_t quads = k_tiles >> 2;

    tensix_instruction(TT_OP_SETC16(14u, row1 ? 0x0110u : 0x0810u));
    TTI_SETC16(30u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t d = h ? 64u : 0u;
        tensix_instruction(TT_OP_REPLAY(h ? 8u : 0u, rep_len, 0u, 1u));
        for (uint32_t p = 0u; p < n_ph; ++p) {
            const bool last = (p + 1u == n_ph);
            // RapidTT 4-slot phase/sub-tile split accumulation (eliminates FPU Dst RAW stalls on HiFi2 & LoFi)
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 0u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 8u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 16u));
            tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, bc, last ? 7u : 4u, d + 24u));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    uint32_t half = 0u;
    const uint32_t lim = row1 ? 4u : 8u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    for (uint32_t s = 0u; s < total; ++s) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 8u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, GL_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb + 1u));
        for (uint32_t q = 0u; q < quads; ++q) {
            tensix_instruction(TT_OP_REPLAY(rep_slot, rep_len, 0u, 0u));
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t eo = 0u; eo < lim; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 8u + eo));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 16u + eo));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, db + 24u + eo));
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
            TTI_SFPNOP;
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
        half ^= 1u;
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

static inline void mt_set_rwc_dst(uint32_t half) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (half) {
        for (uint32_t i = 0u; i < 17u; ++i) {
            TTI_INCRWC(0u, 15u, 0u, 0u);
        }
        TTI_INCRWC(0u, 1u, 0u, 0u);
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_mvmul_mt_trisc1() {
    volatile GlMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t rg = m.num_sub;
    const uint32_t m_blks = (rg > 8u) ? 2u : 1u;
    const uint32_t m_rg0 = (rg > 8u) ? 8u : rg;
    const bool lofi = (m.wfmt == GL_WFMT_BFP4 || m.wfmt == GL_WFMT_BFP4_NT);
    const uint32_t n_ph = lofi ? 1u : 2u;
    const uint32_t rep0_len = 4u * m_rg0 - 1u;
    const uint32_t tail0_dst = 192u + (m_rg0 - 1u) * 8u;

    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    tensix_instruction(TT_OP_REPLAY(0u, rep0_len, 0u, 1u));
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t g = 0u; g < m_rg0; ++g) {
            if (j == 3u && g + 1u == m_rg0) {
                break;
            }
            const uint32_t am = (g + 1u < m_rg0) ? 3u : 6u;
            tensix_instruction(TT_OP_MVMUL(0u, 0u, am, j * 64u + g * 8u));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    const uint32_t rep0_op = TT_OP_REPLAY(0u, rep0_len, 0u, 0u);
    const uint32_t tail_fid_op = TT_OP_MVMUL(0u, 0u, 4u, tail0_dst);
    auto emit_replay0 = [&](uint32_t clr, uint32_t end_am) {
        const uint32_t tail_end_op = TT_OP_MVMUL(clr, 0u, end_am, tail0_dst);
        if (n_ph == 1u) {
            tensix_instruction(rep0_op);
            tensix_instruction(tail_end_op);
        } else {
            tensix_instruction(rep0_op);
            tensix_instruction(tail_fid_op);
            tensix_instruction(rep0_op);
            tensix_instruction(tail_end_op);
        }
    };

    if (m_blks == 1u) {
        uint32_t half = 0u;
        for (uint32_t nb = 0u; nb < n_blks; ++nb) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, GL_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
            if (half) {
                TTI_ZEROACC(2u, 0u, 0u, 0u, 1u);
            } else {
                TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            }
            mt_set_rwc_dst(half);
            for (uint32_t k = 0u; k < k_tiles; ++k) {
                emit_replay0(3u, 7u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
            half ^= 1u;
        }
    } else {
        for (uint32_t nb = 0u; nb < n_blks; ++nb) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, GL_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
            TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, GL_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
            TTI_ZEROACC(2u, 0u, 0u, 0u, 1u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

            for (uint32_t k = 0u; k < k_tiles; ++k) {
                emit_replay0(2u, 5u);
                emit_replay0(3u, 1u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

static inline void sfpu_load_imm32(uint32_t reg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
}

static inline void sfpu_init_exp_consts() {
    sfpu_load_imm32(0u, 0x3FB8AA3Bu); // log2(e)
    TTI_SFPCONFIG(0u, 11u, 0u);
    sfpu_load_imm32(0u, 0x4B400000u); // 12582912.0f
    TTI_SFPCONFIG(0u, 12u, 0u);
    sfpu_load_imm32(0u, 0x3E75FD25u); // c2 Chebyshev deg-5
    TTI_SFPCONFIG(0u, 13u, 0u);
    sfpu_load_imm32(0u, 0x3F317218u); // c1 = ln(2)
    TTI_SFPCONFIG(0u, 14u, 0u);
}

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

// 32-lane exact FP32 sigmoid(L0) -> L0 (< 5e-7 error). Preserves L5, L6, and L7 (= original L0)!
static inline void sfpu_sigmoid_l0_to_l0() {
    TTI_SFPMOV(0u, 0u, 7u, 2u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u);
    TTI_REPLAY(0u, 24u, 0u, 0u);
    TTI_SFPADD(10u, 10u, 2u, 0u, 0u);
    TTI_SFPARECIP(0u, 0u, 1u, 0u);
    TTI_SFPLOADI(3u, 0u, 0x4000u);
    TTI_SFPMAD(0u, 1u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
    TTI_SFPMAD(0u, 1u, 3u, 4u, 1u);
    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 7u, 0u, 0u);
    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

static inline void sfpu_hmax8_l0() {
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

static inline void sfpu_hsum8_l0() {
    TTI_SFPNOP;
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_trisc1() {
    volatile GlMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t count = m.vec_count;
    const uint32_t n_rows = m.vec_rows;

    while (m.sem_init_done != m.go) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    if (mode == GL_VEC_REDUCE_SUM || mode == GL_VEC_REDUCE_RSQRT) {
        const uint32_t nb = n_rows >> 2;
        const bool do_rsqrt = (mode == GL_VEC_REDUCE_RSQRT);
        if (do_rsqrt) {
            sfpu_load_imm32(0u, m.vec_stride1); // eps
            TTI_SFPCONFIG(0u, 11u, 0u);
            sfpu_load_imm32(0u, 0x5F375A86u);   // Quake rsqrt magic
            TTI_SFPCONFIG(0u, 12u, 0u);
            sfpu_load_imm32(0u, 0x3F000000u);   // 0.5f
            TTI_SFPCONFIG(0u, 13u, 0u);
            sfpu_load_imm32(0u, 0x3FC00000u);   // 1.5f
            TTI_SFPCONFIG(0u, 14u, 0u);
            sfpu_load_imm32(7u, m.vec_src1);    // kInvDim
        }
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < nb; ++k) {
            if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(5u, 3u, 0u, 2u);
            for (uint32_t s = 1u; s < count; ++s) {
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, s * n_rows + 0u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, s * n_rows + 2u));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPADD(10u, 5u, 3u, 5u, 0u);
            }
            if (do_rsqrt) {
                // 2-NR exact 23-bit FP32 rsqrt on L0 (cols 0..7)
                TTI_SFPMAD(0u, 7u, 11u, 0u, 0u);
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
                // 2-NR exact 23-bit FP32 rsqrt on L5 (cols 8..15)
                TTI_SFPMAD(5u, 7u, 11u, 5u, 0u);
                TTI_SFPSHFT(0xFFFu, 5u, 1u, 5u);
                TTI_SFPMOV(0u, 12u, 2u, 0u);
                TTI_SFPIADD(0u, 2u, 1u, 6u);
                TTI_SFPMUL(5u, 13u, 9u, 2u, 0u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 14u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 14u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 5u, 0u);
            }
            TTI_SFPSTORE(0u, 3u, 0u, 0u);
            TTI_SFPSTORE(5u, 3u, 0u, 2u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    if (mode == GL_VEC_SUMSQ_16) {
        const uint32_t nb = n_rows >> 2;
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < nb; ++k) {
            if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 2u);
            TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
            TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
            for (uint32_t s = 1u; s < count; ++s) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, s * n_rows + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, s * n_rows + 2u));
                TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
            }
            sfpu_hsum8_l0();
            TTI_SFPSTORE(0u, 3u, 0u, 0u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    if (mode == GL_VEC_FA_SOFTMAX_AUTO_BF16) {
        const uint32_t nb = n_rows >> 2;
        sfpu_init_exp_consts();
        TTI_REPLAY(0u, 24u, 0u, 1u);
        sfpu_exp_neg_body();
        sfpu_load_imm32(6u, m.vec_stride1); // L6 = kAttnScale
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < nb; ++k) {
            if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
            // 1. Row-max across all 64 keys S[0..3][r, 0..15] (interleaved L0/L2, zero RAW stalls!)
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 2u);
            TTI_SFPLOAD(1u, 3u, 0u, 32u);
            TTI_SFPLOAD(3u, 3u, 0u, 34u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPSWAP(0u, 3u, 2u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, 64u);
            TTI_SFPLOAD(3u, 3u, 0u, 66u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPSWAP(0u, 3u, 2u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, 96u);
            TTI_SFPLOAD(3u, 3u, 0u, 98u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPSWAP(0u, 3u, 2u, 9u);
            TTI_SFPNOP;
            TTI_SFPSWAP(0u, 2u, 0u, 9u);
            sfpu_hmax8_l0();

            // 2. m_new = max(max(S)*scale, m_old), alpha = exp(m_old - m_new), l_scaled = l_old * alpha
            TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 384u);
            TTI_SFPMOV(0u, 1u, 5u, 2u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPNOP;
            TTI_SFPMOV(0u, 0u, 7u, 2u);
            TTI_SFPSTORE(7u, 3u, 0u, 384u);
            TTI_SFPSTORE(7u, 3u, 0u, 386u);
            TTI_SFPADD(10u, 5u, 7u, 0u, 2u);
            TTI_REPLAY(0u, 24u, 0u, 0u); // L2 = alpha = exp(m_old - m_new)
            TTI_SFPSTORE(2u, 3u, 0u, 256u);
            TTI_SFPSTORE(2u, 3u, 0u, 258u);
            TTI_SFPLOAD(0u, 3u, 0u, 320u);
            TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 320u);

            // 3. P = RNE_BF16(exp(S * scale - m_new)), l_new = l_old * alpha + sum(P)
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t base_r = ks * 32u;
                for (uint32_t off = 0u; off <= 2u; off += 2u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base_r + off));
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFPADD(10u, 0u, 7u, 0u, 2u);
                    TTI_REPLAY(0u, 24u, 0u, 0u);
                    TTI_SFPADD(10u, 5u, 2u, 5u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, base_r + off));
                }
            }
            TTI_SFPMOV(0u, 5u, 0u, 2u);
            sfpu_hsum8_l0();
            TTI_SFPLOAD(1u, 3u, 0u, 320u);
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPSTORE(0u, 3u, 0u, 192u);
            TTI_SFPSTORE(0u, 3u, 0u, 194u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    if (mode == GL_VEC_FA_SOFTMAX_BF16) {
        const uint32_t nb = n_rows >> 2;
        sfpu_init_exp_consts();
        TTI_REPLAY(0u, 24u, 0u, 1u);
        sfpu_exp_neg_body();
        sfpu_load_imm32(6u, m.vec_stride1);
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < nb; ++k) {
            if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            TTI_SFPLOAD(7u, 3u, 0u, 384u);
            for (uint32_t ks = 0u; ks < count; ++ks) {
                const uint32_t base_r = ks * 32u;
                for (uint32_t off = 0u; off <= 2u; off += 2u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base_r + off));
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFPADD(10u, 0u, 7u, 0u, 2u);
                    TTI_REPLAY(0u, 24u, 0u, 0u);
                    TTI_SFPADD(10u, 5u, 2u, 5u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, base_r + off));
                }
            }
            TTI_SFPMOV(0u, 5u, 0u, 2u);
            sfpu_hsum8_l0();
            TTI_SFPSTORE(0u, 3u, 0u, 192u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    if (mode == GL_VEC_QKNORM_ROPE_BF16 || mode == GL_VEC_KV_PACK_BFP8) {
        const bool keep_f32 = (mode == GL_VEC_KV_PACK_BFP8);
        const uint32_t cos_base = keep_f32 ? 128u : 192u;
        const uint32_t sin_base = keep_f32 ? 192u : 288u;
        const uint32_t nb = n_rows >> 2;
        sfpu_load_imm32(0u, 0x3727C5ACu); // 1e-5f
        TTI_SFPCONFIG(0u, 11u, 0u);
        sfpu_load_imm32(0u, 0x5F375A86u); // Quake rsqrt magic
        TTI_SFPCONFIG(0u, 12u, 0u);
        sfpu_load_imm32(0u, 0x3F000000u); // 0.5f
        TTI_SFPCONFIG(0u, 13u, 0u);
        sfpu_load_imm32(0u, 0x3FC00000u); // 1.5f
        TTI_SFPCONFIG(0u, 14u, 0u);
        sfpu_load_imm32(7u, 0x3C000000u); // 1.0f / 128.0f

        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < nb; ++k) {
            if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
            // 1. Sum of squares across all 8 strips (128 dims)
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 2u);
            TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
            TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
            for (uint32_t s = 1u; s < 8u; ++s) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, s * n_rows + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, s * n_rows + 2u));
                TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
            }
            sfpu_hsum8_l0();

            // 2. 2-NR exact 23-bit FP32 inv_rms = rsqrt(ss * (1/128) + 1e-5f) -> L6
            TTI_SFPMAD(0u, 7u, 11u, 0u, 0u);
            TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
            TTI_SFPMOV(0u, 12u, 2u, 0u);
            TTI_SFPIADD(0u, 2u, 1u, 6u);
            TTI_SFPMUL(0u, 13u, 9u, 2u, 0u);
            TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
            TTI_SFPMAD(2u, 4u, 14u, 4u, 1u);
            TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
            TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
            TTI_SFPMAD(2u, 4u, 14u, 4u, 1u);
            TTI_SFPMUL(1u, 4u, 9u, 6u, 0u);

            // 3. Apply inv_rms + RoPE (if SWA: count==1) (+ RNE_BF16 only for Q; keep FP32 for HW PACR BFP8!)
            if (count != 1u) {
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const uint32_t sr = s * n_rows;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, sr + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, sr + 2u));
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                    if (!keep_f32) {
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    }
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, sr + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, sr + 2u));
                }
            } else {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t r0 = s * n_rows;
                    const uint32_t r1 = (s + 4u) * n_rows;
                    const uint32_t rc = cos_base + r0;
                    const uint32_t rs = sin_base + r0;
                    for (uint32_t off = 0u; off <= 2u; off += 2u) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r0 + off));
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r1 + off));
                        TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                        TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, rc + off));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, rs + off));
                        TTI_SFPMUL(0u, 2u, 9u, 4u, 0u);
                        TTI_SFPMAD(1u, 3u, 4u, 4u, 1u); // x0*cos - x1*sin
                        TTI_SFPMUL(1u, 2u, 9u, 5u, 0u);
                        TTI_SFPMAD(0u, 3u, 5u, 5u, 0u); // x1*cos + x0*sin
                        if (!keep_f32) {
                            TTI_SFP_STOCH_RND(0u, 0u, 4u, 4u, 4u, 1u);
                            TTI_SFP_STOCH_RND(0u, 0u, 5u, 5u, 5u, 1u);
                        }
                        tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, r0 + off));
                        tensix_instruction(TT_OP_SFPSTORE(5u, 3u, 0u, r1 + off));
                    }
                }
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    if (mode == GL_VEC_O_ACCUM_F32 || mode == GL_VEC_O_SCALE_F32 || mode == GL_VEC_O_SCALE_GATED_BF16) {
        const uint32_t nb = n_rows >> 2;
        const bool do_accum = (mode == GL_VEC_O_ACCUM_F32);
        const bool do_gate = (mode == GL_VEC_O_SCALE_GATED_BF16);
        if (do_gate) {
            sfpu_init_exp_consts();
            TTI_REPLAY(0u, 24u, 0u, 1u);
            sfpu_exp_neg_body();
        }
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < nb; ++k) {
            if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
            if (do_gate) {
                TTI_SFPLOAD(6u, 3u, 0u, 384u); // L6 = inv_l (preserved by sfpu_sigmoid_l0_to_l0!)
                for (uint32_t ds = 0u; ds < count; ++ds) {
                    const uint32_t r_off = ds * n_rows;
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, r_off + 0u));
                    TTI_SFPMUL(5u, 6u, 9u, 5u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 192u + r_off + 0u));
                    sfpu_sigmoid_l0_to_l0();
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r_off + 0u));

                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, r_off + 2u));
                    TTI_SFPMUL(5u, 6u, 9u, 5u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 192u + r_off + 2u));
                    sfpu_sigmoid_l0_to_l0();
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r_off + 2u));
                }
            } else {
                TTI_SFPLOAD(4u, 3u, 0u, 384u);
                for (uint32_t ds = 0u; ds < count; ++ds) {
                    const uint32_t r_off = ds * n_rows;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r_off + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, r_off + 2u));
                    if (do_accum) {
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 192u + r_off + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + r_off + 2u));
                        TTI_SFPMAD(0u, 4u, 2u, 0u, 0u);
                        TTI_SFPMAD(1u, 4u, 3u, 1u, 0u);
                    } else {
                        TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                        TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                    }
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, r_off + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, r_off + 2u));
                }
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    if (mode == GL_VEC_RMS_RESID || mode == GL_VEC_RMS_RESID_SUMSQ || mode == GL_VEC_RMS_BF16 ||
        mode == GL_VEC_RMS_BFP8) {
        const uint32_t nb = n_rows >> 2;
        const bool is_resid = (mode == GL_VEC_RMS_RESID || mode == GL_VEC_RMS_RESID_SUMSQ);
        const bool do_sumsq = (mode == GL_VEC_RMS_RESID_SUMSQ);
        const bool is_bfp8 = (mode == GL_VEC_RMS_BFP8);
        const uint32_t pad_nb = is_bfp8 ? ((n_rows <= 64u) ? 16u : 32u) : nb;
        for (uint32_t idx = 0u; idx < count; ++idx) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 496u + idx * 4u + 0u)); // L5 = w[0..7] x 4 rows
            tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 496u + idx * 4u + 2u)); // L6 = w[8..15] x 4 rows
            for (uint32_t k = 0u; k < nb; ++k) {
                if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 2u);
                TTI_SFPLOAD(2u, 3u, 0u, 368u);
                TTI_SFPLOAD(3u, 3u, 0u, 370u);
                TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 3u, 9u, 1u, 0u);
                if (is_resid) {
                    TTI_SFPLOAD(2u, 3u, 0u, 192u);
                    TTI_SFPLOAD(3u, 3u, 0u, 194u);
                    TTI_SFPMAD(0u, 5u, 2u, 0u, 0u);
                    TTI_SFPMAD(1u, 6u, 3u, 1u, 0u);
                } else {
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                    if (!is_bfp8) {
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    }
                }
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(1u, 3u, 0u, 2u);
                if (do_sumsq) {
                    TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                    TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                    sfpu_hsum8_l0();
                    TTI_SFPSTORE(0u, 3u, 0u, 192u);
                }
            }
            for (uint32_t k = nb; k < pad_nb; ++k) {
                if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_SFPSTORE(9u, 3u, 0u, 0u);
                TTI_SFPSTORE(9u, 3u, 0u, 2u);
            }
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
            if (idx + 1u < count) {
                tensix_instruction(TT_OP_SEMPOST(GL_SEM_BLK_FREE));
            }
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }

    if (mode != GL_VEC_ADD_F32) {
        sfpu_init_exp_consts();
        TTI_REPLAY(0u, 24u, 0u, 1u);
        sfpu_exp_neg_body();
    }

    const uint32_t chunks_per_item = (n_rows + 191u) / 192u;
    const uint32_t total_chunks = count * chunks_per_item;
    uint32_t c_idx = 0u;

    for (uint32_t idx = 0u; idx < count; ++idx) {
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 192u) {
            const uint32_t nr = (n_rows - r0 < 192u) ? (n_rows - r0) : 192u;
            const uint32_t nb = nr >> 2;
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);

            if (mode == GL_VEC_ADD_F32) {
                TTI_REPLAY(0u, 8u, 1u, 1u);
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 2u);
                TTI_SFPLOAD(2u, 3u, 0u, 192u);
                TTI_SFPLOAD(3u, 3u, 0u, 194u);
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 0u);
                TTI_SFPSTORE(1u, 3u, 0u, 2u);
                for (uint32_t k = 1u; k < nb; ++k) {
                    TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_REPLAY(0u, 8u, 0u, 0u);
                }
            } else if (mode == GL_VEC_SWIGLU_BF16 || mode == GL_VEC_SWIGLU_BFP8) {
                const bool is_bfp8 = (mode == GL_VEC_SWIGLU_BFP8);
                const uint32_t pad_nb = is_bfp8 ? ((nr <= 64u) ? 16u : 32u) : nb;
                for (uint32_t k = 0u; k < nb; ++k) {
                    if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_SFPLOAD(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(5u, 3u, 0u, 192u);
                    sfpu_sigmoid_l0_to_l0();
                    TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    if (!is_bfp8) TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 0u);

                    TTI_SFPLOAD(0u, 3u, 0u, 2u);
                    TTI_SFPLOAD(5u, 3u, 0u, 194u);
                    sfpu_sigmoid_l0_to_l0();
                    TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    if (!is_bfp8) TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 2u);
                }
                for (uint32_t k = nb; k < pad_nb; ++k) {
                    if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_SFPSTORE(9u, 3u, 0u, 0u);
                    TTI_SFPSTORE(9u, 3u, 0u, 2u);
                }
            } else {
                const bool to_bf16 = (mode == GL_VEC_GATED_O_BF16);
                for (uint32_t k = 0u; k < nb; ++k) {
                    if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
                    TTI_SFPLOAD(5u, 3u, 0u, 0u);
                    TTI_SFPLOAD(0u, 3u, 0u, 192u);
                    sfpu_sigmoid_l0_to_l0();
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    if (to_bf16) TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 0u);

                    TTI_SFPLOAD(5u, 3u, 0u, 2u);
                    TTI_SFPLOAD(0u, 3u, 0u, 194u);
                    sfpu_sigmoid_l0_to_l0();
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    if (to_bf16) TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 2u);
                }
            }

            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
            if (++c_idx < total_chunks) {
                tensix_instruction(TT_OP_SEMPOST(GL_SEM_BLK_FREE));
            }
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// Fused In-Dst 3-TRISC FlashAttention Loop over n_int interior 64-tok BFP8 KV blocks - TRISC1!
// Dst layout (512 rows x 16 FP32):
//   [0..95]   : S[ks=0..3][r=0..23] -> P_bf16 in-place!
//   [96..119] : alpha[r=0..23]
//   [128..143]: MVMUL scratch (8 even-K + 8 odd-K)
//   [256..447]: Persistent O_acc[ds=0..7][r=0..23] (ZERO L1 spills, fused O_acc*alpha + pv_blk!)
//   [448..471]: Persistent m_state[r=0..23]
//   [472..495]: Persistent l_state[r=0..23]
template <uint32_t BASE, uint32_t RG>
static inline void fa_mt_hifi2_kstep() {
    // 4 strips (j=0..3) x RG sub-batches (g=0..RG-1) -> Dst[BASE + j*24 + g*8], 2 phases HiFi2 (BFP8 x BF16)!
    for (uint32_t ph = 0u; ph < 2u; ++ph) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            for (uint32_t g = 0u; g < RG; ++g) {
                const uint32_t d = BASE + j * 24u + g * 8u;
                if (j == 3u && g + 1u == RG) {
                    if (ph == 0u) {
                        tensix_instruction(TT_OP_MVMUL(0u, 0u, 4u, d));
                    } else {
                        tensix_instruction(TT_OP_MVMUL(3u, 0u, 7u, d));
                    }
                } else {
                    const uint32_t am = (g + 1u < RG) ? 3u : 6u;
                    tensix_instruction(TT_OP_MVMUL(0u, 0u, am, d));
                }
            }
        }
    }
}

template <uint32_t BASE>
static inline void fa_mt_hifi2_run(uint32_t my_nb, uint32_t k_tiles) {
    // Clear 96 rows [BASE .. BASE+95] = 6 x 16-row ZEROACC blocks!
    constexpr uint32_t zb0 = BASE >> 4;
    TTI_ZEROACC(1u, 1u, 0u, 0u, zb0 + 0u);
    TTI_ZEROACC(1u, 1u, 0u, 0u, zb0 + 1u);
    TTI_ZEROACC(1u, 1u, 0u, 0u, zb0 + 2u);
    TTI_ZEROACC(1u, 1u, 0u, 0u, zb0 + 3u);
    TTI_ZEROACC(1u, 1u, 0u, 0u, zb0 + 4u);
    TTI_ZEROACC(1u, 1u, 0u, 0u, zb0 + 5u);
    if (my_nb == 3u) {
        for (uint32_t k = 0u; k < k_tiles; ++k) fa_mt_hifi2_kstep<BASE, 3u>();
    } else if (my_nb == 2u) {
        for (uint32_t k = 0u; k < k_tiles; ++k) fa_mt_hifi2_kstep<BASE, 2u>();
    } else {
        for (uint32_t k = 0u; k < k_tiles; ++k) fa_mt_hifi2_kstep<BASE, 1u>();
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_fa_loop_trisc1() {
    volatile GlMailbox &m = mb();
    const uint32_t n_int = m.num_strips;
    const uint32_t my_nb = m.num_sub; // 1..3
    const uint32_t nb = my_nb * 2u;   // blocks of 4 rows (2, 4, or 6)
    const uint32_t scale_bits = m.vec_stride1;

    // Mode-A C16 AddrMods for 4-strip x my_nb Multi-Tile HiFi2 MVMUL!
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    // REPLAY[0..20]: Fused SFPMAD + minimax deg-3 exp(x<=0) (<1.8e-4 rel err, 22x finer than BF16) + sum + BF16 rnd!
    // Alpha calls REPLAY(1, 18); P[ks,off] calls REPLAY(0, 21)!
    sfpu_init_exp_consts();
    sfpu_load_imm32(0u, 0x3E77BAF5u); // deg-3 minimax c2
    TTI_SFPCONFIG(0u, 13u, 0u);
    sfpu_load_imm32(0u, 0x3F317D30u); // deg-3 minimax c1
    TTI_SFPCONFIG(0u, 14u, 0u);
    TTI_REPLAY(0u, 21u, 0u, 1u);
    TTI_SFPMAD(0u, 6u, 7u, 0u, 0u);   // slot 0: S * scale + (-m_new)
    TTI_SFPMOV(0u, 0u, 1u, 0u);       // slot 1..18: deg-3 exp(x <= 0), pipe-safe order!
    TTI_SFPADDI(0x42AEu, 1u, 0u);
    TTI_SFPMOV(0u, 9u, 2u, 2u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(4095u, 1u, 1u, 9u);
    TTI_SFPMUL(0u, 11u, 9u, 0u, 0u);
    TTI_SFPADD(10u, 0u, 12u, 1u, 0u);
    TTI_SFPADD(10u, 1u, 12u, 3u, 2u);
    TTI_SFPADD(10u, 0u, 3u, 0u, 2u);
    TTI_SFPLOADI(4u, 8u, 0x3D5Fu);    // c3_hi (gives L0 2 cycles before SFPMAD)
    TTI_SFPLOADI(4u, 10u, 0xA700u);   // c3_lo
    TTI_SFPMAD(4u, 0u, 13u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 14u, 4u, 0u);
    TTI_SFPMAD(4u, 0u, 10u, 0u, 0u);
    TTI_SFPIADD(127u, 1u, 1u, 5u);    // 7 cycles after SFPADD(L1) -> 100% pipe-safe!
    TTI_SFPSETEXP(0u, 9u, 1u, 0u);
    TTI_SFPMUL(1u, 0u, 9u, 2u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPADD(10u, 5u, 2u, 5u, 0u);  // slot 19: l_acc += exp
    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u); // slot 20: RNE BF16
    sfpu_load_imm32(6u, scale_bits);  // L6 = kAttnScale
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    auto accum_pv_sfpu = [&](uint32_t ds0, uint32_t pv_base) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t ds = ds0 + j;
            for (uint32_t bi = 0u; bi < my_nb; ++bi) {
                const uint32_t pv_dst = pv_base + j * 24u + bi * 8u;
                const uint32_t o_dst = 256u + ds * 24u + bi * 8u;
                const uint32_t a_dst = 96u + bi * 8u;
                for (uint32_t eo = 0u; eo < 8u; eo += 4u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, pv_dst + eo));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, o_dst + eo));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, a_dst + eo));
                    TTI_SFPMAD(2u, 3u, 0u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, pv_dst + eo + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, o_dst + eo + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, a_dst + eo + 2u));
                    TTI_SFPMAD(4u, 5u, 1u, 1u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, o_dst + eo));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, o_dst + eo + 2u));
                }
            }
        }
    };

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    for (uint32_t step = 0u; step < n_int; ++step) {
        // 1. Multi-Tile Q @ K^T DIRECTLY into Dst[0..95] (ks*24 + bi*8) — ZERO SFPU, 3x less K unpack, 4x less Q!
        fa_mt_hifi2_run<0u>(my_nb, 8u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);

        // 2. Exact Fused In-Dst Online Softmax on S[0..95] (ks*24 + bi*8) + m[448..471] + l[472..495] + alpha[96..119]
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        for (uint32_t k = 0u; k < nb; ++k) {
            if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(2u, 3u, 0u, 2u);
            TTI_SFPLOAD(1u, 3u, 0u, 24u);
            TTI_SFPLOAD(3u, 3u, 0u, 26u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPSWAP(0u, 3u, 2u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, 48u);
            TTI_SFPLOAD(3u, 3u, 0u, 50u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPSWAP(0u, 3u, 2u, 9u);
            TTI_SFPLOAD(1u, 3u, 0u, 72u);
            TTI_SFPLOAD(3u, 3u, 0u, 74u);
            TTI_SFPSWAP(0u, 1u, 0u, 9u);
            TTI_SFPSWAP(0u, 3u, 2u, 9u);
            TTI_SFPNOP;
            TTI_SFPSWAP(0u, 2u, 0u, 9u);
            sfpu_hmax8_l0();

            TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
            if (step == 0u) {
                TTI_SFPMOV(0u, 0u, 7u, 2u);
                TTI_SFPSTORE(7u, 3u, 0u, 448u);
                TTI_SFPSTORE(7u, 3u, 0u, 450u);
            } else {
                TTI_SFPLOAD(1u, 3u, 0u, 448u);
                TTI_SFPMOV(0u, 1u, 5u, 2u);
                TTI_SFPSWAP(0u, 1u, 0u, 9u);
                TTI_SFPNOP;
                TTI_SFPMOV(0u, 0u, 7u, 2u);
                TTI_SFPSTORE(7u, 3u, 0u, 448u);
                TTI_SFPSTORE(7u, 3u, 0u, 450u);
                TTI_SFPADD(10u, 5u, 7u, 0u, 2u);
                TTI_REPLAY(1u, 18u, 0u, 0u);
                TTI_SFPSTORE(2u, 3u, 0u, 96u);
                TTI_SFPSTORE(2u, 3u, 0u, 98u);
                TTI_SFPLOAD(0u, 3u, 0u, 472u);
                TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 472u);
            }

            // Store -m_new in L7 -> 1-op SFPMAD(S, scale, -m_new)!
            TTI_SFPADD(10u, 9u, 7u, 7u, 2u);
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t br = ks * 24u;
                for (uint32_t off = 0u; off <= 2u; off += 2u) {
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, br + off));
                    TTI_REPLAY(0u, 21u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, br + off));
                }
            }
            TTI_SFPMOV(0u, 5u, 0u, 2u);
            sfpu_hsum8_l0();
            if (step > 0u) {
                TTI_SFPLOAD(1u, 3u, 0u, 472u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            }
            TTI_SFPSTORE(0u, 3u, 0u, 472u);
            TTI_SFPSTORE(0u, 3u, 0u, 474u);
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));

        // Wait for TRISC2 to finish packing P[0..95] -> L1 (releases Dst[0..95] and wakes TRISC0!)
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));

        // 3. Multi-Tile P @ V (2 passes of 4 V-strips x my_nb sub-batches)
        if (step == 0u) {
            // step == 0: write DIRECTLY into persistent O_acc[256..447] — ZERO SFPU!
            fa_mt_hifi2_run<256u>(my_nb, 4u);
            fa_mt_hifi2_run<352u>(my_nb, 4u);
        } else {
            // step > 0: ds=0..3 -> Dst[128..223], then OVERLAP SFPU(ds=0..3) with FPU(ds=4..7 -> Dst[0..95])!
            fa_mt_hifi2_run<128u>(my_nb, 4u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            accum_pv_sfpu(0u, 128u);
            fa_mt_hifi2_run<0u>(my_nb, 4u);
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            accum_pv_sfpu(4u, 0u);
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
        }
    }

    TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
    tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, GL_SEM_PACKED, 1u));
    tensix_instruction(TT_OP_SEMGET(GL_SEM_PACKED));
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif GL_WORKER_RISC == GL_RISC_TRISC2

static void run_mvmul_trisc2() {
    volatile GlMailbox &m = mb();
    const uint32_t num_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    const uint32_t total = m.num_strips * num_sub;
    const bool row1 = (m.num_rows == 1u);
    const uint32_t out_base = m.out_base_l1;
    const uint32_t out_stride = m.out_stride;
    const bool l1_acc = (m.pack_l1_acc != 0u);

    uint32_t half = 0u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    if (l1_acc) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        wrcfg_reg(71u, 0x00080000u);
    }
    for (uint32_t s = 0u; s < total; ++s) {
        const uint32_t out_addr = out_base + s * out_stride;

        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_base_pipelined(L1Base::Pack, out_addr);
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
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        m.out_ready = s + 1u;
        FENCE();
        half ^= 1u;
    }
    if (l1_acc) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        wrcfg_reg(71u, 0u);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mvmul_mt_trisc2() {
    volatile GlMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t rg = m.num_sub;
    const uint32_t m_blks = (rg > 8u) ? 2u : 1u;
    const uint32_t m_rg0 = (rg > 8u) ? 8u : rg;
    const uint32_t m_rg1 = (rg > 8u) ? (rg - 8u) : 0u;
    const uint32_t out_base = m.out_base_l1;
    const uint32_t out_stride = m.out_stride;
    const bool l1_acc = (m.pack_l1_acc != 0u);

    while (m.sem_init_done != m.go) {
        FENCE();
    }
    if (l1_acc) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        wrcfg_reg(71u, 0x00080000u);
    }

    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        for (uint32_t mb = 0u; mb < m_blks; ++mb) {
            const uint32_t half = (m_blks == 2u) ? mb : (nb & 1u);
            const uint32_t m_rg = (mb == 0u) ? m_rg0 : m_rg1;
            const uint32_t db = half ? 256u : 0u;
            const uint32_t np = m_rg * 2u;

            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t s = nb * 4u + j;
                if (s >= total) break;
                const uint32_t dst_addr = out_base + (s * rg + mb * 8u) * out_stride;
                tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
                set_base_pipelined(L1Base::Pack, dst_addr);
                tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, db + j * 64u));
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
                for (uint32_t i = 0u; i + 1u < np; ++i) {
                    TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                }
                TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_EMPTY));
        }
    }
    wait_tensix(WAIT_PACK);
    if (l1_acc) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        wrcfg_reg(71u, 0u);
    }
}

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

static inline void pack_set_bfp8(uint32_t n_faces) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(12u, 64u << 16);
    wrcfg_reg(71u, 0u);
    wrcfg_reg(68u, n_faces << 16);
    wrcfg_reg(70u, 0x00000061u);
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
}

static inline void pack_bfp8_faces(uint32_t dst_row, uint32_t n_faces, uint32_t out_l1) {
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_vec_trisc2() {
    volatile GlMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t count = m.vec_count;
    const uint32_t n_rows = m.vec_rows;
    const uint32_t out_base = m.vec_out;
    const uint32_t out_stride = m.vec_out_stride;

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    if (mode == GL_VEC_FA_SOFTMAX_AUTO_BF16) {
        const uint32_t nb = n_rows >> 2;
        const uint32_t n_sub = n_rows >> 3;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
        pack_set_fmt(false);
        pack_n_blocks(384u, nb, m.vec_src1);           // m_new -> src1 + 0x0000
        pack_n_blocks(192u, nb, m.vec_src1 + 0x0800u); // l_new -> src1 + 0x0800
        pack_n_blocks(256u, nb, m.vec_src1 + 0x1000u); // alpha -> src1 + 0x1000
        pack_set_fmt(true);
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            for (uint32_t bi = 0u; bi < n_sub; ++bi) {
                pack_n_blocks(ks * 32u + bi * 8u, 2u, out_base + bi * out_stride + ks * 256u);
            }
        }
        pack_set_fmt(false);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        wait_tensix(WAIT_PACK);
        return;
    }

    if (mode == GL_VEC_FA_SOFTMAX_BF16) {
        const uint32_t nb = n_rows >> 2;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
        pack_set_fmt(false);
        pack_n_blocks(192u, nb, m.vec_stride0);
        pack_set_fmt(true);
        if (out_stride != 0u) {
            const uint32_t n_sub = n_rows >> 3;
            for (uint32_t ks = 0u; ks < count; ++ks) {
                for (uint32_t bi = 0u; bi < n_sub; ++bi) {
                    pack_n_blocks(ks * 32u + bi * 8u, 2u, out_base + bi * out_stride + ks * 256u);
                }
            }
        } else {
            for (uint32_t ks = 0u; ks < count; ++ks) {
                pack_n_blocks(ks * 32u, nb, out_base + ks * n_rows * 32u);
            }
        }
        pack_set_fmt(false);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        wait_tensix(WAIT_PACK);
        return;
    }

    if (mode == GL_VEC_QKNORM_ROPE_BF16) {
        // Pack [s=0..7][bi=0..n_sub-1][8][16] BF16 in ONE shot for Multi-Tile FA_LOOP!
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
        pack_set_fmt(true);
        pack_n_blocks(0u, 8u * (n_rows >> 2), out_base);
        pack_set_fmt(false);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        wait_tensix(WAIT_PACK);
        return;
    }

    if (mode == GL_VEC_KV_PACK_BFP8) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
        pack_set_bfp8(8u);
        pack_bfp8_faces(0u, 8u, out_base);
        pack_bfp8_faces(256u, 8u, out_base + out_stride);
        pack_set_fmt(false);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        wait_tensix(WAIT_PACK);
        return;
    }

    if (mode == GL_VEC_O_ACCUM_F32 || mode == GL_VEC_O_SCALE_F32 || mode == GL_VEC_O_SCALE_GATED_BF16) {
        const uint32_t tot_nb = count * (n_rows >> 2);
        const bool to_bf16 = (mode == GL_VEC_O_SCALE_GATED_BF16);
        pack_set_fmt(to_bf16);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
        pack_n_blocks(0u, tot_nb, out_base);
        if (to_bf16) pack_set_fmt(false);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        wait_tensix(WAIT_PACK);
        return;
    }

    if (mode == GL_VEC_SUMSQ_16 || mode == GL_VEC_REDUCE_SUM || mode == GL_VEC_REDUCE_RSQRT) {
        const uint32_t nb = n_rows >> 2;
        pack_set_fmt(false);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
        pack_n_blocks(0u, nb, out_base);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        wait_tensix(WAIT_PACK);
        return;
    }

    if (mode == GL_VEC_RMS_RESID_SUMSQ) {
        const uint32_t nb = n_rows >> 2;
        const uint32_t ss_out = m.out_base_l1;
        pack_set_fmt(false);
        for (uint32_t idx = 0u; idx < count; ++idx) {
            const uint32_t dst_base = out_base + idx * out_stride;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
            pack_n_blocks(0u, nb, dst_base);
            if (idx > 0u) {
                TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
                wrcfg_reg(71u, 0x00080000u);
            }
            pack_n_blocks(192u, nb, ss_out);
            if (idx > 0u) {
                TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
                wrcfg_reg(71u, 0u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        }
        wait_tensix(WAIT_PACK);
        return;
    }

    if (mode == GL_VEC_RMS_BFP8 || mode == GL_VEC_SWIGLU_BFP8) {
        pack_set_bfp8(4u);
        for (uint32_t idx = 0u; idx < count; ++idx) {
            const uint32_t dst_base = out_base + idx * out_stride;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
            pack_bfp8_faces(0u, 4u, dst_base);
            if (n_rows > 64u) {
                pack_bfp8_faces(64u, 4u, dst_base + 1088u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        }
        pack_set_fmt(false);
        wait_tensix(WAIT_PACK);
        return;
    }

    const bool bf16_out = (mode == GL_VEC_SWIGLU_BF16 || mode == GL_VEC_GATED_O_BF16 || mode == GL_VEC_RMS_BF16);
    const uint32_t row_b = bf16_out ? 32u : 64u;
    pack_set_fmt(bf16_out);
    for (uint32_t idx = 0u; idx < count; ++idx) {
        const uint32_t dst_base = out_base + idx * out_stride;
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += 192u) {
            const uint32_t nr = (n_rows - r0 < 192u) ? (n_rows - r0) : 192u;
            const uint32_t nb = nr >> 2;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(GL_SEM_FILLED));
            pack_n_blocks(0u, nb, dst_base + r0 * row_b);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
        }
    }
    if (bf16_out) {
        pack_set_fmt(false);
    }
    wait_tensix(WAIT_PACK);
}

// Fused In-Dst 3-TRISC FlashAttention Loop - TRISC2!
[[gnu::noinline, gnu::optimize("Os")]] static void run_fa_loop_trisc2() {
    volatile GlMailbox &m = mb();
    const uint32_t n_int = m.num_strips;
    const uint32_t my_nb = m.num_sub; // 1..3
    const uint32_t my_rows = my_nb * 8u;
    const uint32_t nb = my_rows >> 2;
    const uint32_t p_base = m.vec_out;
    const uint32_t o_acc_base = m.out_base_l1;
    const uint32_t ml_base = m.vec_src1;

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    pack_set_fmt(true); // BF16 for P_tiled ([ks][bi][8][16] for Multi-Tile P @ V!)
    for (uint32_t step = 0u; step < n_int; ++step) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
        if (my_nb == 3u) {
            pack_n_blocks(0u, 24u, p_base);
        } else {
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                pack_n_blocks(ks * 24u, my_nb * 2u, p_base + ks * my_nb * 256u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_FILLED)); // Wake TRISC0 for P @ V
        tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED)); // Release Dst[0..95] to TRISC1
    }

    // Final ONE-SHOT FP32 pack of persistent O_acc[8][my_rows], m_state, l_state!
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, GL_SEM_EMPTY, 1u));
    tensix_instruction(TT_OP_SEMGET(GL_SEM_EMPTY));
    pack_set_fmt(false); // FP32
    for (uint32_t ds = 0u; ds < 8u; ++ds) {
        pack_n_blocks(256u + ds * 24u, nb, o_acc_base + ds * my_rows * 64u);
    }
    pack_n_blocks(448u, nb, ml_base);
    pack_n_blocks(472u, nb, ml_base + 0x0800u);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    tensix_instruction(TT_OP_SEMPOST(GL_SEM_PACKED));
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void worker_5r_main() {
    disable_dcache_and_sg();
#if GL_WORKER_RISC != GL_RISC_NCRISC
    // Hardware Law #5: lazy serialized Tensix thread_setup() (TRISC0 -> TRISC1 -> TRISC2)
    volatile GlMailbox &m = mb();
    while (m.heartbeat[GL_WORKER_RISC - 1u] == 0u) {
        FENCE();
    }
    thread_setup();
#else
    volatile GlMailbox &m = mb();
#endif
    m.heartbeat[GL_WORKER_RISC] = 1u;
    FENCE();

    uint32_t seen = 0u;
    for (;;) {
        FENCE();
        const uint32_t go = m.go;
        if (go == seen) {
            continue;
        }
        if (m.cmd == GL_WCMD_STOP) {
            m.done[GL_WORKER_RISC] = go;
            FENCE();
            for (;;) {
            }
        }
        if (m.cmd == GL_WCMD_MVMUL) {
#if GL_WORKER_RISC == GL_RISC_NCRISC
            run_mvmul_ncrisc();
#elif GL_WORKER_RISC == GL_RISC_TRISC0
            run_mvmul_trisc0();
#elif GL_WORKER_RISC == GL_RISC_TRISC1
            run_mvmul_trisc1();
#elif GL_WORKER_RISC == GL_RISC_TRISC2
            run_mvmul_trisc2();
#endif
        } else if (m.cmd == GL_WCMD_MVMUL_MT) {
#if GL_WORKER_RISC == GL_RISC_NCRISC
            run_mvmul_ncrisc();
#elif GL_WORKER_RISC == GL_RISC_TRISC0
            run_mvmul_mt_trisc0();
#elif GL_WORKER_RISC == GL_RISC_TRISC1
            run_mvmul_mt_trisc1();
#elif GL_WORKER_RISC == GL_RISC_TRISC2
            run_mvmul_mt_trisc2();
#endif
        } else if (m.cmd == GL_WCMD_VEC) {
#if GL_WORKER_RISC == GL_RISC_TRISC0
            run_vec_trisc0();
#elif GL_WORKER_RISC == GL_RISC_TRISC1
            run_vec_trisc1();
#elif GL_WORKER_RISC == GL_RISC_TRISC2
            run_vec_trisc2();
#endif
        } else if (m.cmd == GL_WCMD_FA_LOOP) {
#if GL_WORKER_RISC == GL_RISC_TRISC0
            run_fa_loop_trisc0();
#elif GL_WORKER_RISC == GL_RISC_TRISC1
            run_fa_loop_trisc1();
#elif GL_WORKER_RISC == GL_RISC_TRISC2
            run_fa_loop_trisc2();
#endif
        }
        FENCE();
        m.done[GL_WORKER_RISC] = seen = go;
        FENCE();
    }
}
