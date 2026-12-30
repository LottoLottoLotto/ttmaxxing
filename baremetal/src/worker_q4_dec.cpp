// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 4-RISC Tensix worker firmware for Qwen4-35B-A3B 1-chip bare-metal engine (NCRISC + TRISC0/1/2).
// Compiled 4 times with -DQ4_WORKER_RISC={1,2,3,4}. Zero .bss globals (worker_5r.ld).
// Supports Q4_WCMD_MVMUL (num_rows = 1 or 8; BFP8/BFP4/BFP4_NT/BFP8_NT/BF16_T/BF16_NT; pack_l1_acc).

#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "gl_math_rv.h"
#include "q4_dec_common.h"

#ifndef Q4_WORKER_RISC
#error "Q4_WORKER_RISC must be defined (1..4)"
#endif

namespace {

static inline volatile Q4Mailbox &mb() {
    return *(volatile Q4Mailbox *)Q4_MB_ADDR;
}

static inline void disable_dcache_and_sg() {
    __asm__ volatile("csrrsi x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw\n\t"
                     "li t1, 0x40008\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw"
                     ::: "t1", "memory");
}

#if Q4_WORKER_RISC != Q4_RISC_NCRISC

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

#if Q4_WORKER_RISC == Q4_RISC_TRISC1
static inline void sfpu_init_exp_consts() {
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3FB8u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0xAA3Bu)); // log2(e)
    TTI_SFPCONFIG(0u, 11u, 0u);
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x4B40u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x0000u)); // 12582912.0f
    TTI_SFPCONFIG(0u, 12u, 0u);
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3E75u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0xFD25u)); // c2 Chebyshev deg-5
    TTI_SFPCONFIG(0u, 13u, 0u);
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3F31u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x7218u)); // c1 = ln(2)
    TTI_SFPCONFIG(0u, 14u, 0u);
}
#endif

[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u, 47u, 48u, 49u, 50u, 51u, 52u, 53u, 54u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
#if Q4_WORKER_RISC == Q4_RISC_TRISC0
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
#elif Q4_WORKER_RISC == Q4_RISC_TRISC1
    TTI_SFPENCC(0u, 0u, 0u, 10u);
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
    sfpu_init_exp_consts();
#elif Q4_WORKER_RISC == Q4_RISC_TRISC2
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

#if Q4_WORKER_RISC == Q4_RISC_TRISC0

static void run_mvmul_trisc0(bool &mvmul_ready) {
    volatile Q4Mailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t num_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    const uint32_t x_sub_stride = m.x_sub_stride;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t tile_bytes =
        (m.wfmt == Q4_WFMT_BFP4 || m.wfmt == Q4_WFMT_BFP4_NT) ? 144u
        : (m.wfmt == Q4_WFMT_BF16_T || m.wfmt == Q4_WFMT_BF16_NT) ? 512u
        : 272u;
    const bool row1 = (m.num_rows == 1u);
    const uint32_t x_tile_bytes = row1 ? 32u : 256u;
    const uint32_t x_base_const = m.x_act_addr;
    const auto *x_list = (const uint32_t *)m.vec_src0;
    const uint32_t w_base = m.w_base_l1;
    const uint32_t ring_slots = m.w_ring_slots;
    const uint32_t ring_stride = m.w_ring_stride;

    if (!mvmul_ready) {
        TTI_SETC16(5u, 4u);
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
        TTI_ZEROSRC(0u, 0u, 1u, 3u);
        tensix_instruction(TT_OP_SEMINIT(15u, 2u, Q4_SEM_EMPTY));
        tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_FILLED));
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        mvmul_ready = true;
    } else {
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCXX(1u, 1023u, 0u);
        tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
    }
    m.sem_init_done = m.go;
    FENCE();

    uint32_t slot = 0u;
    for (uint32_t s = 0u; s < total; ++s) {
        const uint32_t x_base = x_list ? x_list[s] : x_base_const;
        while (m.w_ready <= s) {
            FENCE();
        }
        const uint32_t w_addr = w_base + slot * ring_stride;
        if (++slot == ring_slots) slot = 0u;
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

// 4-strip x (rg*8)-row Multi-Tile GEMM - TRISC0 (1x SrcA W unpack across up to 64 rows, compact BF16 X!)
[[gnu::noinline, gnu::optimize("O3")]] static void run_mvmul_mt_trisc0() {
    volatile Q4Mailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t rg = m.num_sub; // 1..8 (8..64 rows)
    const uint32_t rg_stride = (m.x_sub_stride > 0u) ? m.x_sub_stride : rg;
    const uint32_t x_base = m.x_act_addr;
    const uint32_t x_base2 = m.vec_src0;
    const uint32_t x_pass_n = (x_base2 != 0u) ? 2u : 1u;
    const uint32_t w_base = m.w_base_l1;
    const uint32_t ring_slots = m.w_ring_slots;
    const uint32_t ring_stride = m.w_ring_stride;

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, rg * 128u - 1u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, Q4_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_FILLED));
    tensix_instruction(TT_OP_SETDMAREG(0u, 0u, 0u, 4u)); // GPR 2 lo = 0
    tensix_instruction(TT_OP_SETDMAREG(0u, 0u, 0u, 5u)); // GPR 2 hi = 0
    const bool is_bf16 = (m.wfmt == Q4_WFMT_BF16_T || m.wfmt == Q4_WFMT_BF16_NT);
    wrcfg_reg(56u, is_bf16 ? 0x00200000u : 0x00100000u);
    wrcfg_reg(65u, (k_tiles << 16) | 16u);
    wrcfg_reg(112u, ((rg_stride * 128u) << 16) | 0x10u | uint32_t(DataFormat::BF16));
    wrcfg_reg(113u, 0x08u);
    set_base_pipelined(L1Base::Unpack1, x_base);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    uint32_t w_slot = 0u;
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t s_base = nb * 4u;
        const uint32_t s_end = (s_base + 4u < total) ? (s_base + 4u) : total;
        const uint32_t js = s_end - s_base; // 1..4 active strips in this block!
        while (m.w_ready < s_end) {
            FENCE();
        }
        for (uint32_t s = 0u; s < js; ++s) {
            const uint32_t sl = w_slot;
            if (++w_slot == ring_slots) w_slot = 0u;
            const uint32_t b = (w_base + sl * ring_stride) / 16u - 1u;
            const uint32_t r16 = (8u + s) * 2u;
            tensix_instruction(TT_OP_SETDMAREG(0u, b & 0xFFFFu, 0u, r16));
            tensix_instruction(TT_OP_SETDMAREG(0u, b >> 16, 0u, r16 + 1u));
        }
        for (uint32_t xp = 0u; xp < x_pass_n; ++xp) {
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            if (x_pass_n > 1u) {
                set_base_pipelined(L1Base::Unpack1, (xp == 0u) ? x_base : x_base2);
                TTI_NOP; TTI_NOP; TTI_NOP;
            }
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
            TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 2u);
            if (js == 1u) {
                // Fast 1-strip path: ZERO WRCFG & ZERO STALLWAIT inside k-loop (4x faster unpack!)
                TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                TTI_SETADC(1u, 1u, 1u, 0u);
                TTI_NOP; TTI_NOP; TTI_NOP;
                for (uint32_t k = 0u; k < k_tiles; ++k) {
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
                }
            } else if (js == 2u) {
                // Fast 2-strip path: ZERO WRCFG inside k-loop (STALLWAIT before SETADC prevents ch1_y race!)
                TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                TTI_NOP; TTI_NOP; TTI_NOP;
                for (uint32_t k = 0u; k < k_tiles; ++k) {
                    TTI_STALLWAIT(1u, WAIT_UNPACK0);
                    TTI_SETADC(1u, 1u, 1u, 0u);
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 16u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
                }
            } else if (js == 3u) {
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
                    TTI_SETADC(1u, 1u, 1u, 32u);
                    TTI_NOP; TTI_NOP;
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
                }
            } else {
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
            }
        }
        TTI_STALLWAIT(STALL_THCON, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SETDMAREG(0u, s_end & 0xFFFFu, 0u, 4u));
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    if (is_bf16) {
        wrcfg_reg(56u, 0x00100000u);
        wait_tensix(WAIT_UNPACK0);
    }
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

static void run_gdn_sfpu_trisc0() {
    volatile Q4Mailbox &m = mb();
    const uint32_t n_vb = m.num_strips; // 12 (vn=48) or 8 (vn=32)
    const uint32_t n_sub = (m.num_sub > 1u) ? m.num_sub : 1u;
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    unpack0_cfg_f32_direct();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    // Unpack S ONCE into Dst[64..447]! Then stream tiny k/q/v for each step r = 0..n_sub-1!
    unpack0_f32_to_dst(m.w_base_l1, n_vb * 8u, 64u);
    for (uint32_t r = 0u; r < n_sub; ++r) {
        if (r > 0u) {
            tensix_instruction(
                TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
        }
        unpack0_f32_to_dst(m.x_act_addr + r * 4096u, 16u, 0u);
        unpack0_f32_to_dst(m.out_base_l1 + r * 3072u, n_vb, 448u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
    }
    wait_tensix(WAIT_UNPACK0);
}

static void run_hc_mix_trisc0() {
    volatile Q4Mailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, Q4_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    unpack0_cfg_f32_direct();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    if (mode == 1u) {
        const uint32_t nb4 = 4u * n_blk;
        for (uint32_t i = 0u; i < n_sub; ++i) {
            if (i > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.x_act_addr + i * nb4 * 256u, nb4, 0u);
            unpack0_f32_to_dst(m.w_base_l1 + i * nb4 * 256u, nb4, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 2u) {
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 32u) {
            const uint32_t nb = (n_blk - b0 > 32u) ? 32u : (n_blk - b0);
            if (b0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.out_base_l1 + b0 * 256u, nb, 0u);
            unpack0_f32_to_dst(m.x_act_addr + b0 * 256u, nb, 128u);
            unpack0_f32_to_dst(m.w_base_l1 + b0 * 256u, nb, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 3u) {
        const uint32_t s_b = n_blk * 256u;
        for (uint32_t pl = 0u; pl < n_sub; ++pl) {
            if (pl > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.x_act_addr + (pl * 2u) * s_b, n_blk, 0u);
            unpack0_f32_to_dst(m.x_act_addr + (pl * 2u + 1u) * s_b, n_blk, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 5u) {
        // SFPU_HC_NORM_PACK: 4 streams, dual-pack hn_f32 + bf16_4st!
        const uint32_t sb = n_blk * 256u;
        for (uint32_t st = 0u; st < 4u; ++st) {
            if (st > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.vec_src0 + st * sb, n_blk, 384u);
            unpack0_f32_to_dst(m.vec_src0 + 0x4000u + st * n_sub * 256u, n_sub, 496u);
            for (uint32_t i = 0u; i < n_sub; ++i) {
                unpack0_f32_to_dst(m.x_act_addr + (i * 4u + st) * (Q4_PF_SUB_N * 64u), n_blk, i * 64u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 6u) {
        // SFPU_HC_SS: all ds_n*4 streams fit in Dst[0..511] in ONE shot!
        for (uint32_t i = 0u; i < n_sub; ++i) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                unpack0_f32_to_dst(m.x_act_addr + (i * 4u + st) * (Q4_PF_SUB_N * 64u), n_blk, (i * 4u + st) * 64u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
    } else if (mode == 7u) {
        // SFPU_FA_SOFTMAX: n_blk = R_sc (8..64), processed in 32-row halves!
        const uint32_t R_sc = n_blk;
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = nh >> 2;
            if (r0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.w_base_l1 + 0x0000u + r0 * 64u, nb_h, 384u);
            unpack0_f32_to_dst(m.w_base_l1 + 0x1000u + r0 * 64u, nb_h, 320u);
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                unpack0_f32_to_dst(m.x_act_addr + (ks * R_sc + r0) * 64u, nb_h, ks * 32u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 8u) {
        // SFPU_FA_OACC: n_blk = R_sc>>2, n_sub = 16 strips (1 pass for R_sc=8, 2 for 16, 4 for 32, 8 for 64)!
        const uint32_t st_per_ch = (n_blk <= 2u) ? 16u : ((n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u));
        const uint32_t sb = n_blk * 256u;
        unpack0_f32_to_dst(m.w_base_l1, n_blk, 384u);
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            if (ds > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            unpack0_f32_to_dst(m.out_base_l1 + ds * sb, nc * n_blk, 0u);
            unpack0_f32_to_dst(m.x_act_addr + ds * sb, nc * n_blk, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 10u) {
        // SFPU_F32_TO_BF16: linear FP32 -> HW RNE BF16 PACR (n_blk <= 128 blocks in ONE shot!)
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            if (b0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.x_act_addr + b0 * 256u, nb, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 11u) {
        // SFPU_GDN_S_UPDATE: n_blk = n_v_st (2..3), S_f32 = eg_l * S_f32 + dS (+ optional BF16 s_w pack!)
        const uint32_t n_v_st = n_blk;
        for (uint32_t vs_st = 0u; vs_st < n_v_st; ++vs_st) {
            if (vs_st > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.w_base_l1 + vs_st * 8192u, 32u, 0u);
            for (uint32_t kg = 0u; kg < 8u; ++kg) {
                unpack0_f32_to_dst(m.x_act_addr + (kg * n_v_st + vs_st) * 1024u, 4u, 128u + kg * 16u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 12u) {
        // SFPU_GDN_KQ_NORM: 2 x 16-row chunks -> K norm+scale (kq_x, k_w, kt_w) + Q norm (kq_x) in ONE launch!
        for (uint32_t kt = 0u; kt < 2u; ++kt) {
            if (kt > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            for (uint32_t kg = 0u; kg < 8u; ++kg) {
                unpack0_f32_to_dst(m.x_act_addr + kg * (Q4_PF_SUB_N * 64u) + kt * 1024u, 4u, kg * 16u);
                unpack0_f32_to_dst(m.w_base_l1 + kg * (Q4_PF_SUB_N * 64u) + kt * 1024u, 4u, 256u + kg * 16u);
            }
            unpack0_f32_to_dst(m.vec_src0 + kt * 1024u, 4u, 384u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 13u) {
        // SFPU_WDOWN_SUM8_SILU_BF16: 2 halves (x_act_addr, w_base_l1), each 8 banks x 16 blocks = 128 blocks!
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            if (ph > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(ph == 0u ? m.x_act_addr : m.w_base_l1, 128u, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 14u) {
        // SFPU_HC_RED: n_blk inputs of 4 FP32 blocks (1,024 B each) -> Dst[0 .. n_blk*16 - 1]!
        if (n_sub == 1u) {
            unpack0_f32_to_dst(m.x_act_addr, 4u, 0u);
            if (n_blk > 1u) unpack0_f32_to_dst(m.w_base_l1 + 1024u, (n_blk - 1u) * 4u, 16u);
        } else {
            unpack0_f32_to_dst(m.x_act_addr, n_blk * 4u, 0u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
    } else if (mode == 15u) {
        // SFPU_AB_SUM4: 4 groups of (4 parts x 16 FP32 blocks = 64 blocks = 256 Dst rows) -> 4 x 4 KiB!
        for (uint32_t g = 0u; g < 4u; ++g) {
            if (g > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.x_act_addr + g * 16384u, 64u, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 16u) {
        // SFPU_INJECT_HC: n_sub = ds_n | (do_ss ? 4 : 0); x_act_addr=y_loc, w_base_l1=inj_bcast, out_base_l1=x_hc!
        const uint32_t ds_n = n_sub & 3u;
        for (uint32_t st = 0u; st < 4u; ++st) {
            if (st > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.w_base_l1 + st * 4096u, 16u, 384u);
            for (uint32_t i = 0u; i < ds_n; ++i) {
                unpack0_f32_to_dst(m.out_base_l1 + (i * 4u + st) * 4096u, 16u, i * 64u);
                unpack0_f32_to_dst(m.x_act_addr + i * 4096u, 16u, 128u + i * 64u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else if (mode == 17u) {
        // SFPU_GDN_RMSNORM_SIGMUL_BF16: 2 chunks of 16 rows x 8 strips (oh @ x_act_addr, z @ w_base_l1, nw_bcast @ vec_src0)!
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            if (ch > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            for (uint32_t t = 0u; t < 8u; ++t) {
                unpack0_f32_to_dst(m.x_act_addr + t * 2048u + ch * 1024u, 4u, t * 16u);
                unpack0_f32_to_dst(m.w_base_l1  + t * 2048u + ch * 1024u, 4u, 128u + t * 16u);
            }
            unpack0_f32_to_dst(m.vec_src0, 8u, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    } else {
        // mode == 0 (sigmul/silu F32), 4 (silu->BF16), 9 (sigmul->BF16)
        const bool is_silu = (mode == 4u) || (mode == 0u && m.x_act_addr == m.w_base_l1);
        const uint32_t cmax = is_silu ? 128u : 64u;
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += cmax) {
            const uint32_t nb = (n_blk - b0 > cmax) ? cmax : (n_blk - b0);
            if (b0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, Q4_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(Q4_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.x_act_addr + b0 * 256u, nb, 0u);
            if (!is_silu) unpack0_f32_to_dst(m.w_base_l1 + b0 * 256u, nb, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    }
    wait_tensix(WAIT_UNPACK0);
}

#elif Q4_WORKER_RISC == Q4_RISC_TRISC1

static inline void sfpu_sigmoid_l0_inline();

static void run_mvmul_trisc1(uint32_t &last_rep_key) {
    volatile Q4Mailbox &m = mb();
    const uint32_t num_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    const uint32_t total = m.num_strips * num_sub;
    const uint32_t k_tiles = m.k_tiles;
    const bool row1 = (m.num_rows == 1u);
    const bool lofi = (m.wfmt == Q4_WFMT_BFP4 || m.wfmt == Q4_WFMT_BFP4_NT);
    const uint32_t bc = row1 ? 1u : 0u;
    const uint32_t n_ph = lofi ? 1u : 2u;
    const uint32_t rep_len = n_ph * 4u;
    const uint32_t quads = k_tiles >> 2;
    const uint32_t rep_key = (n_ph << 8) | bc;

    if (rep_key != last_rep_key) {
        tensix_instruction(TT_OP_SETC16(14u, row1 ? 0x0110u : 0x0810u));
        TTI_SETC16(30u, 0x0000u);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t d = h ? 64u : 0u;
            tensix_instruction(TT_OP_REPLAY(h ? 8u : 0u, rep_len, 0u, 1u));
            for (uint32_t p = 0u; p < n_ph; ++p) {
                const bool last = (p + 1u == n_ph);
                // RapidTT phase/sub-tile split accumulation across 4 Dst slots (d+0, d+8, d+16, d+24):
                // eliminates FPU Dst RAW stalls on both LoFi and HiFi2 (zero extra ZEROACC; zb+zb+1 covers 0..31).
                tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 0u));
                tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 8u));
                tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 16u));
                tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, bc, last ? 7u : 4u, d + 24u));
            }
        }
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        last_rep_key = rep_key;
    } else {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    }

    const uint32_t epilogue = m.vec_mode; // 0=none, 1=sigmoid, 2=SiLU on even strips (gate of gate+up!)
    uint32_t half = 0u;
    const uint32_t lim = row1 ? 4u : 8u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    for (uint32_t s = 0u; s < total; ++s) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 8u : 0u;
        const bool do_sig = (epilogue == 1u);
        const bool do_silu = (epilogue == 2u) && ((s & 1u) == 0u);
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, Q4_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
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
            if (do_sig || do_silu) {
                TTI_SFPNOP;
                sfpu_sigmoid_l0_inline();
                if (do_silu) {
                    TTI_SFPNOP;
                    TTI_SFPMUL(0u, 7u, 9u, 0u, 0u); // L0 = sigmoid(x) * x = SiLU(x)!
                }
            }
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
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
    volatile Q4Mailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t rg = m.num_sub; // 1..8
    const uint32_t x_pass_n = (m.vec_src0 != 0u) ? 2u : 1u;
    const bool lofi = (m.wfmt == Q4_WFMT_BFP4 || m.wfmt == Q4_WFMT_BFP4_NT);
    const uint32_t n_ph = lofi ? 1u : 2u;

    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    uint32_t rec_js = 0u;
    uint32_t rep0_len = 0u;
    uint32_t rep0_op = 0u;
    uint32_t tail_fid_op = 0u;
    uint32_t tail_end_op = 0u;

    auto record_js = [&](uint32_t js) {
        if (js == rec_js) return;
        rec_js = js;
        rep0_len = js * rg - 1u;
        const uint32_t tail0_dst = (js - 1u) * 64u + (rg - 1u) * 8u;
        rep0_op = TT_OP_REPLAY(0u, rep0_len, 0u, 0u);
        tail_fid_op = TT_OP_MVMUL(0u, 0u, 4u, tail0_dst);
        tail_end_op = TT_OP_MVMUL(3u, 0u, 7u, tail0_dst);
        if (rep0_len > 0u) {
            tensix_instruction(TT_OP_REPLAY(0u, rep0_len, 0u, 1u));
            for (uint32_t j = 0u; j < js; ++j) {
                for (uint32_t g = 0u; g < rg; ++g) {
                    if (j + 1u == js && g + 1u == rg) break;
                    const uint32_t am = (g + 1u < rg) ? 3u : 6u;
                    tensix_instruction(TT_OP_MVMUL(0u, 0u, am, j * 64u + g * 8u));
                }
            }
            wait_tensix(WAIT_FPU | WAIT_SFPU);
        }
    };

    record_js((total < 4u) ? total : 4u);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t rem = total - nb * 4u;
        const uint32_t js = (rem < 4u) ? rem : 4u;
        if (js != rec_js) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            record_js(js);
        }
        for (uint32_t xp = 0u; xp < x_pass_n; ++xp) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            if (half) {
                TTI_ZEROACC(2u, 0u, 0u, 0u, 1u);
            } else {
                TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            }
            mt_set_rwc_dst(half);
            if (rep0_len == 0u) {
                if (n_ph == 1u) {
                    for (uint32_t k = 0u; k < k_tiles; ++k) {
                        tensix_instruction(tail_end_op);
                    }
                } else {
                    for (uint32_t k = 0u; k < k_tiles; ++k) {
                        tensix_instruction(tail_fid_op);
                        tensix_instruction(tail_end_op);
                    }
                }
            } else if (n_ph == 1u) {
                for (uint32_t k = 0u; k < k_tiles; ++k) {
                    tensix_instruction(rep0_op);
                    tensix_instruction(tail_end_op);
                }
            } else {
                for (uint32_t k = 0u; k < k_tiles; ++k) {
                    tensix_instruction(rep0_op);
                    tensix_instruction(tail_fid_op);
                    tensix_instruction(rep0_op);
                    tensix_instruction(tail_end_op);
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            half ^= 1u;
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

static inline void sfpu_load_imm32(uint32_t reg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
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

[[gnu::noinline, gnu::optimize("O3,no-tree-loop-distribute-patterns")]] static void run_gdn_sfpu_trisc1() {
    volatile Q4Mailbox &m = mb();
    const uint32_t n_vb = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 1u) ? m.num_sub : 1u;
    const auto *dec_arr = (n_sub > 1u) ? (const uint32_t *)m.vec_src0 : nullptr;
    const auto *bet_arr = (n_sub > 1u) ? (const uint32_t *)m.vec_src1 : nullptr;

    while (m.sem_init_done != m.go) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    for (uint32_t r = 0u; r < n_sub; ++r) {
        const uint32_t decay_bits = dec_arr ? dec_arr[r] : m.vec_src0;
        const uint32_t beta_bits = bet_arr ? bet_arr[r] : m.vec_src1;
        sfpu_load_imm32(7u, decay_bits); // L7 = decay
        sfpu_load_imm32(6u, beta_bits);  // L6 = beta

        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));

        for (uint32_t vb = 0u; vb < n_vb; ++vb) {
            const uint32_t s_base = 64u + vb * 32u;
            const uint32_t v_base = 448u + vb * 4u;

            // Pass 1: S *= decay, kv_mem = S @ k
            TTI_SFPMOV(0u, 9u, 4u, 2u);
            TTI_SFPMOV(0u, 9u, 5u, 2u);
            for (uint32_t kg = 0u; kg < 8u; ++kg) {
                const uint32_t sd = s_base + kg * 4u;
                const uint32_t kd = kg * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, sd + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, sd + 2u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, kd + 0u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, kd + 2u));
                TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                TTI_SFPMUL(1u, 7u, 9u, 1u, 0u);
                TTI_SFPMAD(0u, 2u, 4u, 4u, 0u);
                TTI_SFPMAD(1u, 3u, 5u, 5u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, sd + 0u));
                tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, sd + 2u));
            }
            TTI_SFPNOP;
            TTI_SFPADD(10u, 4u, 5u, 0u, 0u);
            sfpu_hsum8_l0();
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, v_base));
            TTI_SFPNOP;
            TTI_SFPADD(10u, 2u, 0u, 0u, 2u); // L0 = v - kv_mem
            TTI_SFPNOP;
            TTI_SFPMUL(0u, 6u, 9u, 4u, 0u);  // L4 = delta = (v - kv_mem) * beta
            TTI_SFPMOV(0u, 9u, 5u, 2u);      // L5 = o_acc = 0

            // Pass 2: S += outer(delta, k), o = S @ q
            for (uint32_t kg = 0u; kg < 8u; ++kg) {
                const uint32_t sd = s_base + kg * 4u;
                const uint32_t kd = kg * 4u;
                const uint32_t qd = 32u + kg * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, sd + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, sd + 2u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, kd + 0u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, kd + 2u));
                TTI_SFPMAD(4u, 2u, 0u, 0u, 0u);
                TTI_SFPMAD(4u, 3u, 1u, 1u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, qd + 0u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, qd + 2u));
                TTI_SFPMAD(0u, 2u, 5u, 5u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, sd + 0u));
                tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, sd + 2u));
                TTI_SFPMAD(1u, 3u, 5u, 5u, 0u);
            }
            TTI_SFPNOP;
            TTI_SFPMOV(0u, 5u, 0u, 2u);
            sfpu_hsum8_l0();
            TTI_SFPNOP;
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, v_base));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// Exact 32-lane FP32 sigmoid(L0) -> L0 (< 5e-7 error, zero REPLAY touch so MVMUL replay stays warm!).
static inline void sfpu_sigmoid_l0_inline() {
    TTI_SFPMOV(0u, 0u, 7u, 2u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u);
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_hc_mix_trisc1() {
    volatile Q4Mailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    if (mode == 1u) {
        sfpu_load_imm32(6u, 0x3E800000u); // 0.25f
        const uint32_t st_rows = n_blk * 4u;
        for (uint32_t i = 0u; i < n_sub; ++i) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t b = 0u; b < n_blk; ++b) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t dr = b * 4u + h * 2u;
                    for (uint32_t st = 0u; st < 4u; ++st) {
                        const uint32_t sr = st * st_rows + dr;
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, sr));
                        sfpu_sigmoid_l0_inline();
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 256u + sr));
                        if (st == 0u) {
                            TTI_SFPMUL(0u, 1u, 9u, 5u, 0u);
                        } else {
                            TTI_SFPMAD(0u, 1u, 5u, 5u, 0u);
                        }
                    }
                    TTI_SFPNOP;
                    TTI_SFPMUL(5u, 6u, 9u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, dr));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 2u) {
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 32u) {
            const uint32_t nb = (n_blk - b0 > 32u) ? 32u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t b = 0u; b < nb; ++b) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t d = b * 4u + h * 2u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 128u + d));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 256u + d));
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 3u) {
        for (uint32_t pl = 0u; pl < n_sub; ++pl) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t b = 0u; b < n_blk; ++b) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t d = b * 4u + h * 2u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
                    sfpu_sigmoid_l0_inline();
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 256u + d));
                    TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 5u) {
        // SFPU_HC_NORM_PACK: exact FP32 hn_f32 in Dst[0..127] + exact RNE BF16 in Dst[192..319]!
        for (uint32_t st = 0u; st < 4u; ++st) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t i = 0u; i < n_sub; ++i) {
                tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 496u + i * 4u + 0u));
                tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 496u + i * 4u + 2u));
                for (uint32_t k = 0u; k < n_blk; ++k) {
                    const uint32_t d = i * 64u + k * 4u;
                    const uint32_t ir_d = 384u + k * 4u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, ir_d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, ir_d + 2u));
                    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 3u, 9u, 1u, 0u);
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 192u + d + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, 192u + d + 2u));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 6u) {
        // SFPU_HC_SS: sum-of-squares across ds_n strips for all 4 streams!
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
        for (uint32_t st = 0u; st < 4u; ++st) {
            for (uint32_t k = 0u; k < n_blk; ++k) {
                const uint32_t d0 = st * 64u + k * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d0 + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, d0 + 2u));
                TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                if (n_sub > 1u) {
                    const uint32_t d1 = (4u + st) * 64u + k * 4u;
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d1 + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, d1 + 2u));
                    TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                    TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                }
                sfpu_hsum8_l0();
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d0 + 0u));
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
    } else if (mode == 7u) {
        // SFPU_FA_SOFTMAX: exact online softmax + RNE BF16 P[0..3] (32-row chunks)!
        const uint32_t R_sc = n_blk;
        TTI_REPLAY(0u, 24u, 0u, 1u);
        sfpu_exp_neg_body();
        sfpu_load_imm32(6u, 0x3D800000u); // 0.0625f = 1/sqrt(256)
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = nh >> 2;
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t k = 0u; k < nb_h; ++k) {
                if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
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

                TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                TTI_SFPLOAD(1u, 3u, 0u, 384u);
                TTI_SFPMOV(0u, 1u, 5u, 2u);
                TTI_SFPSWAP(0u, 1u, 0u, 9u);
                TTI_SFPNOP;
                TTI_SFPMOV(0u, 0u, 7u, 2u);
                TTI_SFPSTORE(7u, 3u, 0u, 384u);
                TTI_SFPSTORE(7u, 3u, 0u, 386u);
                TTI_SFPADD(10u, 5u, 7u, 0u, 2u);
                TTI_REPLAY(0u, 24u, 0u, 0u);
                TTI_SFPSTORE(2u, 3u, 0u, 256u);
                TTI_SFPSTORE(2u, 3u, 0u, 258u);
                TTI_SFPLOAD(0u, 3u, 0u, 320u);
                TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                TTI_SFPSTORE(0u, 3u, 0u, 320u);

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
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 8u) {
        // SFPU_FA_OACC: o_acc = o_acc * alpha + do_out across 16 strips!
        const uint32_t st_per_ch = (n_blk <= 2u) ? 16u : ((n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u));
        const uint32_t st_rows = n_blk * 4u;
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t k = 0u; k < n_blk; ++k) {
                const uint32_t ad = 384u + k * 4u;
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, ad + 0u));
                tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, ad + 2u));
                for (uint32_t j = 0u; j < nc; ++j) {
                    const uint32_t d = j * st_rows + k * 4u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 128u + d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 128u + d + 2u));
                    TTI_SFPMAD(0u, 4u, 2u, 0u, 0u);
                    TTI_SFPMAD(1u, 5u, 3u, 1u, 0u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 10u) {
        // SFPU_F32_TO_BF16: RNE BF16 round in Dst[0..nb*4-1]
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint32_t d = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
                tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 11u) {
        // SFPU_GDN_S_UPDATE: S = eg_l * S + dS (+ optional RNE BF16 in Dst[256..383]!)
        const uint32_t n_v_st = n_blk;
        const bool pack_sw = (m.num_sub != 0u);
        sfpu_load_imm32(6u, m.vec_src0); // L6 = eg_l
        for (uint32_t vs_st = 0u; vs_st < n_v_st; ++vs_st) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t b = 0u; b < 32u; ++b) {
                const uint32_t d = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 128u + d + 0u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 128u + d + 2u));
                TTI_SFPMAD(0u, 6u, 2u, 0u, 0u);
                TTI_SFPMAD(1u, 6u, 3u, 1u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
                tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
                if (pack_sw) {
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + d + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, 256u + d + 2u));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 12u) {
        // SFPU_GDN_KQ_NORM: L2-norm K & Q (2-NR rsqrt, preserves L11..L14!) + scale K by sc_k -> RNE BF16!
        for (uint32_t kt = 0u; kt < 2u; ++kt) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t r = k * 4u;
                // 1. K sum-of-squares across 8 kg strips (128 dims)
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                for (uint32_t kg = 1u; kg < 8u; ++kg) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, kg * 16u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, kg * 16u + r + 2u));
                    TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                    TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                }
                sfpu_hsum8_l0();
                // Exact 2-NR rsqrt(ss + 1e-6f) -> L6 (no touch to L11..L14!)
                sfpu_load_imm32(7u, 0x358637BDu); // 1e-6f
                TTI_SFPADD(10u, 0u, 7u, 0u, 0u);
                TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
                sfpu_load_imm32(2u, 0x5F375A86u);
                TTI_SFPIADD(0u, 2u, 1u, 6u);
                sfpu_load_imm32(3u, 0x3F000000u);
                TTI_SFPMUL(0u, 3u, 9u, 2u, 0u);
                sfpu_load_imm32(3u, 0x3FC00000u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 6u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 384u + r + 0u)); // sc_k
                TTI_SFPMUL(6u, 7u, 9u, 5u, 0u); // L5 = ik * sc_k
                for (uint32_t kg = 0u; kg < 8u; ++kg) {
                    const uint32_t d = kg * 16u + r;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                    TTI_SFPMUL(0u, 5u, 9u, 2u, 0u);
                    TTI_SFPMUL(1u, 5u, 9u, 3u, 0u);
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 2u, 2u, 2u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 3u, 3u, 3u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
                    tensix_instruction(TT_OP_SFPSTORE(2u, 3u, 0u, 128u + d + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(3u, 3u, 0u, 128u + d + 2u));
                }

                // 2. Q sum-of-squares across 8 kg strips (Dst[256..383]) + scale by 1/sqrt(128)!
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 256u + r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 256u + r + 2u));
                TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                for (uint32_t kg = 1u; kg < 8u; ++kg) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 256u + kg * 16u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 256u + kg * 16u + r + 2u));
                    TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                    TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                }
                sfpu_hsum8_l0();
                sfpu_load_imm32(7u, 0x358637BDu); // 1e-6f
                TTI_SFPADD(10u, 0u, 7u, 0u, 0u);
                TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
                sfpu_load_imm32(2u, 0x5F375A86u);
                TTI_SFPIADD(0u, 2u, 1u, 6u);
                sfpu_load_imm32(3u, 0x3F000000u);
                TTI_SFPMUL(0u, 3u, 9u, 2u, 0u);
                sfpu_load_imm32(3u, 0x3FC00000u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 6u, 0u);
                sfpu_load_imm32(7u, 0x3DB504F3u); // 1/sqrt(128)
                TTI_SFPMUL(6u, 7u, 9u, 6u, 0u);
                for (uint32_t kg = 0u; kg < 8u; ++kg) {
                    const uint32_t d = 256u + kg * 16u + r;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 13u) {
        // SFPU_WDOWN_SUM8_SILU_BF16: sum 8 banks (64 Dst rows apart) + SiLU + RNE BF16 in ONE HW SFPU pass!
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t b = 0u; b < 16u; ++b) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t d = b * 4u + h * 2u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 64u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, d + 128u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, d + 192u));
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    TTI_SFPADD(10u, 2u, 3u, 1u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, d + 256u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, d + 320u));
                    tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, d + 384u));
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, d + 448u));
                    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                    TTI_SFPADD(10u, 4u, 5u, 3u, 0u);
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    TTI_SFPNOP;
                    sfpu_sigmoid_l0_inline();
                    TTI_SFPNOP;
                    TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 14u) {
        // SFPU_HC_RED: n_blk inputs of 256 floats (16 Dst rows each); n_sub=0: sum, 1: rsqrt(sum/2048+1e-6), 2: 2*sigmoid(sum)
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
        for (uint32_t d = 0u; d < 16u; d += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
            for (uint32_t i = 1u; i < n_blk; ++i) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, i * 16u + d));
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFPNOP;
            }
            if (n_sub == 2u) {
                sfpu_load_imm32(2u, 0x3A000000u); // 1/2048
                sfpu_load_imm32(3u, 0x358637BDu); // 1e-6
                TTI_SFPMAD(0u, 2u, 3u, 0u, 0u);
                TTI_SFPNOP;
                TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
                sfpu_load_imm32(2u, 0x5F375A86u);
                TTI_SFPIADD(0u, 2u, 1u, 6u);
                sfpu_load_imm32(3u, 0x3F000000u);
                TTI_SFPMUL(0u, 3u, 9u, 2u, 0u);
                sfpu_load_imm32(3u, 0x3FC00000u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);
                TTI_SFPNOP;
            } else if (n_sub == 3u) {
                sfpu_sigmoid_l0_inline();
                TTI_SFPNOP;
                sfpu_load_imm32(2u, 0x40000000u); // 2.0f
                TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                TTI_SFPNOP;
            }
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
    } else if (mode == 15u) {
        // SFPU_AB_SUM4: 4-way FP32 sum of 4 parts (64 Dst rows apart) per group (0..3)!
        for (uint32_t g = 0u; g < 4u; ++g) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t d = 0u; d < 64u; d += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d +   0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d +  64u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, d + 128u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, d + 192u));
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                TTI_SFPNOP;
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPNOP;
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 16u) {
        // SFPU_INJECT_HC: x_hc[i][st] += y_loc[i] * inj[st] + optional fused sum-of-squares!
        const uint32_t ds_n = n_sub & 3u;
        const bool do_ss = (n_sub & 4u) != 0u;
        for (uint32_t st = 0u; st < 4u; ++st) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t k = 0u; k < 16u; ++k) {
                const uint32_t d = k * 4u;
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 384u + d));
                for (uint32_t i = 0u; i < ds_n; ++i) {
                    const uint32_t xd = i * 64u + d;
                    const uint32_t yd = 128u + xd;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, xd + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, yd + 0u));
                    TTI_SFPMAD(1u, 2u, 0u, 0u, 0u);
                    tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, xd + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, yd + 2u));
                    TTI_SFPMAD(5u, 2u, 4u, 4u, 0u);
                    TTI_SFPNOP;
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, xd + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, xd + 2u));
                    if (do_ss) {
                        if (i == 0u) {
                            TTI_SFPMUL(0u, 0u, 9u, 6u, 0u);
                        } else {
                            TTI_SFPMAD(0u, 0u, 6u, 6u, 0u);
                        }
                        TTI_SFPNOP;
                        TTI_SFPMAD(4u, 4u, 6u, 6u, 0u);
                        TTI_SFPNOP;
                    }
                }
                if (do_ss) {
                    TTI_SFPMOV(0u, 6u, 0u, 2u);
                    sfpu_hsum8_l0();
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else if (mode == 17u) {
        // SFPU_GDN_RMSNORM_SIGMUL_BF16: RMSNorm(oh, nw) * sigmoid(z) -> RNE BF16 in ONE HW SFPU pass!
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t r = k * 4u;
                // 1. Sum-of-squares across 8 strips (128 dims)
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, r + 0u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, r + 2u));
                TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                for (uint32_t t = 1u; t < 8u; ++t) {
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, t * 16u + r + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, t * 16u + r + 2u));
                    TTI_SFPMAD(1u, 1u, 0u, 0u, 0u);
                    TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                }
                sfpu_hsum8_l0();
                // 2. Exact 2-NR rsqrt(ss / 128 + 1e-6) -> L6 (preserved across sfpu_sigmoid_l0_inline!)
                sfpu_load_imm32(2u, 0x3C000000u); // 1/128
                sfpu_load_imm32(3u, 0x358637BDu); // 1e-6
                TTI_SFPMAD(0u, 2u, 3u, 0u, 0u);
                TTI_SFPNOP;
                TTI_SFPSHFT(0xFFFu, 0u, 1u, 5u);
                sfpu_load_imm32(2u, 0x5F375A86u);
                TTI_SFPIADD(0u, 2u, 1u, 6u);
                sfpu_load_imm32(3u, 0x3F000000u);
                TTI_SFPMUL(0u, 3u, 9u, 2u, 0u);
                sfpu_load_imm32(3u, 0x3FC00000u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);
                TTI_SFPMUL(1u, 1u, 9u, 4u, 0u);
                TTI_SFPMAD(2u, 4u, 3u, 4u, 1u);
                TTI_SFPMUL(1u, 4u, 9u, 6u, 0u);
                // 3. Fused sigmoid(z) * oh * ir * nw -> RNE BF16!
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint32_t od = t * 16u + r;
                    const uint32_t nd = 256u + t * 4u;
                    for (uint32_t h = 0u; h <= 2u; h += 2u) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 128u + od + h));
                        sfpu_sigmoid_l0_inline();
                        tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, od + h));
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, nd + h));
                        TTI_SFPMUL(1u, 6u, 9u, 1u, 0u);
                        TTI_SFPNOP;
                        TTI_SFPMUL(1u, 2u, 9u, 1u, 0u);
                        TTI_SFPNOP;
                        TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, od + h));
                    }
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    } else {
        const bool bf16_out = (mode == 4u || mode == 9u);
        const bool is_silu = (mode == 4u) || (mode == 0u && m.x_act_addr == m.w_base_l1);
        const uint32_t cmax = is_silu ? 128u : 64u;
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += cmax) {
            const uint32_t nb = (n_blk - b0 > cmax) ? cmax : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_EMPTY));
            for (uint32_t b = 0u; b < nb; ++b) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t d = b * 4u + h * 2u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
                    sfpu_sigmoid_l0_inline();
                    if (is_silu) {
                        TTI_SFPNOP;
                        TTI_SFPMUL(0u, 7u, 9u, 0u, 0u);
                    } else {
                        tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 256u + d));
                        TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    }
                    if (bf16_out) TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, Q4_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_PACKED));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif Q4_WORKER_RISC == Q4_RISC_TRISC2

static void run_mvmul_trisc2() {
    volatile Q4Mailbox &m = mb();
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
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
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
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        m.out_ready = s + 1u;
        FENCE();
        half ^= 1u;
    }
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

static inline void pack_set_f32() { pack_set_fmt(false); }

static inline void pack_n_blocks(uint32_t dst_row, uint32_t n_blocks, uint32_t out_l1, uint32_t blk_bytes = 256u) {
    for (uint32_t b0 = 0u; b0 < n_blocks; b0 += 16u) {
        const uint32_t nb = (n_blocks - b0 < 16u) ? (n_blocks - b0) : 16u;
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        set_base_pipelined(L1Base::Pack, out_l1 + b0 * blk_bytes);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row + b0 * 4u));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        for (uint32_t b = 0u; b + 1u < nb; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mvmul_mt_trisc2() {
    volatile Q4Mailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t rg = m.num_sub; // 1..8
    const uint32_t x_pass_n = (m.vec_src0 != 0u) ? 2u : 1u;
    const uint32_t out_base = m.out_base_l1;
    const uint32_t out_stride = m.out_stride; // 512 B (8 rows x 16 FP32)
    const uint32_t pass_b = rg * out_stride;
    const bool l1_acc = (m.pack_l1_acc != 0u);
    const uint32_t np = rg * 2u;

    while (m.sem_init_done != m.go) {
        FENCE();
    }
    if (l1_acc) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        wrcfg_reg(71u, 0x00080000u);
    }

    uint32_t half_idx = 0u;
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        for (uint32_t xp = 0u; xp < x_pass_n; ++xp) {
            const uint32_t db = (half_idx & 1u) ? 256u : 0u;
            ++half_idx;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t s = nb * 4u + j;
                if (s >= total) break;
                const uint32_t dst_addr = out_base + (xp * total + s) * pass_b;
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
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_EMPTY));
        }
    }
    wait_tensix(WAIT_PACK);
    if (l1_acc) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        wrcfg_reg(71u, 0u);
    }
}

static void run_gdn_sfpu_trisc2() {
    volatile Q4Mailbox &m = mb();
    const uint32_t n_vb = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 1u) ? m.num_sub : 1u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    pack_set_f32();
    for (uint32_t r = 0u; r < n_sub; ++r) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
        pack_n_blocks(448u, n_vb, m.out_base_l1 + r * 3072u);
        if (r + 1u == n_sub) {
            pack_n_blocks(64u, n_vb * 8u, m.vec_out ? m.vec_out : m.w_base_l1);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
        if (r + 1u < n_sub) {
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
    }
    wait_tensix(WAIT_PACK);
}

static void run_hc_mix_trisc2() {
    volatile Q4Mailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    if (mode == 1u || mode == 3u) {
        pack_set_fmt(true);
        for (uint32_t i = 0u; i < n_sub; ++i) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_n_blocks(0u, n_blk, m.out_base_l1 + i * n_blk * 128u, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (i + 1u < n_sub) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else if (mode == 2u) {
        pack_set_fmt(false);
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 32u) {
            const uint32_t nb = (n_blk - b0 > 32u) ? 32u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_n_blocks(0u, nb, m.out_base_l1 + b0 * 256u, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (b0 + 32u < n_blk) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
    } else if (mode == 5u) {
        const uint32_t sb = n_blk * 256u;
        const uint32_t xb = n_blk * 128u;
        for (uint32_t st = 0u; st < 4u; ++st) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_set_fmt(false);
            for (uint32_t i = 0u; i < n_sub; ++i) {
                pack_n_blocks(i * 64u, n_blk, m.w_base_l1 + (i * 4u + st) * sb, 256u);
            }
            pack_set_fmt(true);
            for (uint32_t i = 0u; i < n_sub; ++i) {
                pack_n_blocks(192u + i * 64u, n_blk, m.out_base_l1 + (st * n_sub + i) * xb, 128u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (st < 3u) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else if (mode == 6u) {
        const uint32_t sb = n_blk * 256u;
        pack_set_fmt(false);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
        for (uint32_t st = 0u; st < 4u; ++st) {
            pack_n_blocks(st * 64u, n_blk, m.out_base_l1 + st * sb, 256u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
    } else if (mode == 7u) {
        const uint32_t R_sc = n_blk;
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = nh >> 2;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_set_fmt(false);
            pack_n_blocks(384u, nb_h, m.w_base_l1 + 0x0000u + r0 * 64u, 256u);
            pack_n_blocks(192u, nb_h, m.w_base_l1 + 0x1000u + r0 * 64u, 256u);
            pack_n_blocks(256u, nb_h, m.w_base_l1 + 0x2000u + r0 * 64u, 256u);
            pack_set_fmt(true);
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                pack_n_blocks(ks * 32u, nb_h, m.out_base_l1 + (ks * R_sc + r0) * 32u, 128u);
            }
            pack_set_fmt(false);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (r0 + 32u < R_sc) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
    } else if (mode == 8u) {
        const uint32_t st_per_ch = (n_blk <= 2u) ? 16u : ((n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u));
        const uint32_t sb = n_blk * 256u;
        pack_set_fmt(false);
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_n_blocks(0u, nc * n_blk, m.out_base_l1 + ds * sb, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (ds + st_per_ch < n_sub) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
    } else if (mode == 10u) {
        pack_set_fmt(true);
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_n_blocks(0u, nb, m.out_base_l1 + b0 * 128u, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (b0 + 128u < n_blk) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else if (mode == 11u) {
        const uint32_t n_v_st = n_blk;
        const bool pack_sw = (m.num_sub != 0u);
        for (uint32_t vs_st = 0u; vs_st < n_v_st; ++vs_st) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_set_fmt(false);
            pack_n_blocks(0u, 32u, m.w_base_l1 + vs_st * 8192u, 256u);
            if (pack_sw) {
                pack_set_fmt(true);
                pack_n_blocks(256u, 32u, m.out_base_l1 + vs_st * 4096u, 128u);
                pack_set_fmt(false);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (vs_st + 1u < n_v_st) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
    } else if (mode == 12u) {
        // SFPU_GDN_KQ_NORM: pack kq_x (K+Q), k_w, AND kt_w directly in HW RNE BF16!
        const uint32_t wy = m.out_base_l1;
        pack_set_fmt(true);
        for (uint32_t kt = 0u; kt < 2u; ++kt) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            for (uint32_t kg = 0u; kg < 8u; ++kg) {
                pack_n_blocks(kg * 16u, 4u, wy + 0x0000u + (kg * 64u + kt * 16u) * 32u, 128u);
                pack_n_blocks(kg * 16u, 4u, wy + 0x4000u + (kt * 8u + kg) * 512u, 128u);
                pack_n_blocks(128u + kg * 16u, 4u, wy + 0x11000u + (kg * 2u + kt) * 512u, 128u);
                pack_n_blocks(256u + kg * 16u, 4u, wy + 0x0000u + (kg * 64u + 32u + kt * 16u) * 32u, 128u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (kt == 0u) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else if (mode == 13u) {
        pack_set_fmt(true);
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_n_blocks(0u, 16u, m.out_base_l1 + ph * 2048u, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (ph == 0u) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else if (mode == 14u) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
        pack_n_blocks(0u, 4u, m.out_base_l1, 256u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
    } else if (mode == 15u) {
        for (uint32_t g = 0u; g < 4u; ++g) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_n_blocks(0u, 16u, m.out_base_l1 + g * 4096u, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (g < 3u) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
    } else if (mode == 16u) {
        const uint32_t ds_n = n_sub & 3u;
        const bool do_ss = (n_sub & 4u) != 0u;
        for (uint32_t st = 0u; st < 4u; ++st) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            for (uint32_t i = 0u; i < ds_n; ++i) {
                pack_n_blocks(i * 64u, 16u, m.out_base_l1 + (i * 4u + st) * 4096u, 256u);
            }
            if (do_ss) {
                pack_n_blocks(256u, 16u, m.vec_src0 + st * 4096u, 256u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (st < 3u) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
    } else if (mode == 17u) {
        pack_set_fmt(true);
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            for (uint32_t t = 0u; t < 8u; ++t) {
                pack_n_blocks(t * 16u, 4u, m.out_base_l1 + t * 1024u + ch * 512u, 128u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (ch == 0u) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else {
        const bool bf16_out = (mode == 4u || mode == 9u);
        const bool is_silu = (mode == 4u) || (mode == 0u && m.x_act_addr == m.w_base_l1);
        const uint32_t cmax = is_silu ? 128u : 64u;
        const uint32_t blkb = bf16_out ? 128u : 256u;
        pack_set_fmt(bf16_out);
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += cmax) {
            const uint32_t nb = (n_blk - b0 > cmax) ? cmax : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, Q4_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(Q4_SEM_FILLED));
            pack_n_blocks(0u, nb, m.out_base_l1 + b0 * blkb, blkb);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(Q4_SEM_PACKED));
            if (b0 + cmax < n_blk) tensix_instruction(TT_OP_SEMPOST(Q4_SEM_BLK_FREE));
        }
        if (bf16_out) pack_set_fmt(false);
    }
    wait_tensix(WAIT_PACK);
}

#endif

// ---- 4-RISC -O3 Parallel Prefill Helper (Q4_WCMD_PF_HELPER, runs on NCRISC + TRISC0 + TRISC1 + TRISC2!) ----
static inline uint16_t w_fast_f32_to_bf16(float f) {
    const uint32_t u = gl_rv::f32_bits(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float w_fast_logf_ge1(float y) {
    const uint32_t bits = gl_rv::f32_bits(y);
    const int32_t e = int32_t((bits >> 23) & 0xFFu) - 127;
    const float m = gl_rv::bits_f32((bits & 0x007FFFFFu) | 0x3F800000u);
    const float u = (m - 1.0f) * gl_rv::fast_rcp(m + 1.0f);
    const float u2 = u * u;
    float p = 0.11111111f;
    p = p * u2 + 0.14285715f;
    p = p * u2 + 0.2f;
    p = p * u2 + 0.33333334f;
    p = p * u2 + 1.0f;
    return float(e) * 0.6931471805599453f + 2.0f * u * p;
}

static inline float w_fast_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return gl_rv::fast_expf(x);
    return w_fast_logf_ge1(1.0f + gl_rv::fast_expf(x));
}

[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_pf_helper() {
    constexpr uint32_t wid = Q4_WORKER_RISC - 1u; // 0..3 (NCRISC, TRISC0, TRISC1, TRISC2)
    volatile Q4Mailbox &m = mb();
    const uint32_t mode = m.vec_mode;

    if (mode == 1u) {
        // PF_HC_BCAST_PREP: wid = st (0..3) -> build ir_bcast[4][R_sc][16] + w_quad[4][ds_n][4][16] (pure u32!)
        const auto *ir_u32 = (const uint32_t *)m.vec_src0;
        const auto *nw_u32 = (const uint32_t *)m.w_base_l1;
        const uint32_t out_ring = m.out_base_l1;
        const uint32_t ds_n = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        auto *irb = (uint32_t *)(out_ring + wid * R_sc * 64u);
        for (uint32_t r = 0u; r < R_sc; ++r) {
            const uint32_t v = (r < M_sc) ? ir_u32[r * 4u + wid] : 0u;
            uint32_t *d = irb + r * 16u;
            for (uint32_t k = 0u; k < 16u; k += 4u) { d[k] = v; d[k + 1u] = v; d[k + 2u] = v; d[k + 3u] = v; }
        }
        if (m.w_ring_slots == 0u) {
            auto *wq = (uint32_t *)(out_ring + 0x4000u + wid * ds_n * 256u);
            for (uint32_t i = 0u; i < ds_n; ++i) {
                const uint32_t *ws = nw_u32 + (i * 4u + wid) * 16u;
                for (uint32_t cp = 0u; cp < 4u; ++cp) {
                    uint32_t *wd = wq + (i * 4u + cp) * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        wd[k] = ws[k]; wd[k + 1u] = ws[k + 1u]; wd[k + 2u] = ws[k + 2u]; wd[k + 3u] = ws[k + 3u];
                    }
                }
            }
        }
    } else if (mode == 4u) {
        // PF_MOE_TRANSPOSE: 4 workers transpose [tk_m][n_ch][8 u32] -> [n_ch][R_e][8 u32] (+ zero pad!)
        const uint32_t src_base = m.x_act_addr;
        const uint32_t dst_base = m.out_base_l1;
        const uint32_t n_ch = m.num_strips;      // 8 (split2) or 16 (!split2)
        const uint32_t tk_m = m.num_sub;         // 1..64
        const uint32_t R_e = m.num_rows;         // rg_e * 8
        const uint32_t x_tb = m.w_ring_stride;   // rg_e * 256
        const uint32_t tok_b = n_ch * 32u;       // 256 B or 512 B
        for (uint32_t r = wid; r < R_e; r += 4u) {
            const uint32_t row_off = r * 32u;
            if (r < tk_m) {
                const auto *src_b = (const uint32_t *)(src_base + r * tok_b);
                for (uint32_t t = 0u; t < n_ch; ++t) {
                    const uint32_t *s = src_b + t * 8u;
                    auto *d = (uint32_t *)(dst_base + t * x_tb + row_off);
                    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
                    d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
                }
            } else {
                for (uint32_t t = 0u; t < n_ch; ++t) {
                    auto *d = (uint32_t *)(dst_base + t * x_tb + row_off);
                    d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
                    d[4] = 0u; d[5] = 0u; d[6] = 0u; d[7] = 0u;
                }
            }
        }
    } else if (mode == 5u) {
        // PF_GDN_WY_PREP: 4 workers L2-norm K/Q -> kWyKQ_X + kWyK_W, compute raw g/beta, pack S_f32 -> kWyS_W!
        const uint32_t q_base = m.x_act_addr;
        const uint32_t k_base = m.w_base_l1;
        const auto *s_f32 = (const float *)m.out_base_l1;
        const auto *ab = (const float *)m.vec_src0;
        const float nea = gl_rv::bits_f32(m.vec_src1);
        const float dtb = gl_rv::bits_f32(m.vec_out);
        const uint32_t n_vb = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        const uint32_t vh = m.w_ring_slots;
        const uint32_t wy = m.x_sub_stride;
        const uint32_t r_base = m.vec_stride0;
        const uint32_t skip_s = m.vec_stride1;
        auto *kq_x = (uint16_t *)(wy + 0x0000u);  // [8 kg][2*R_sc][16] BF16
        auto *k_w  = (uint16_t *)(wy + 0x4000u);  // [2 st][8 kg][16 j][16 d] BF16_T
        auto *s_w  = (uint16_t *)(wy + 0x6000u);  // [n_v_st][8 kg][16 v][16 d] BF16_T
        auto *g_raw = (float *)(wy + 0x9000u);    // [32] FP32
        auto *beta  = (float *)(wy + 0x9100u);    // [32] FP32
        constexpr float kInvSqrt128 = 0.08838834764831845f;
        constexpr float kEps = 1e-6f;
        const uint32_t row2 = 2u * R_sc;
        for (uint32_t r = wid; r < 32u; r += 4u) {
            if (r < M_sc) {
                const uint32_t gr = r_base + r;
                float sq0 = 0.0f, sq1 = 0.0f, sk0 = 0.0f, sk1 = 0.0f;
                for (uint32_t kg = 0u; kg < 8u; ++kg) {
                    const auto *qs = (const float *)(q_base + (kg * Q4_PF_SUB_N + gr) * 64u);
                    const auto *ks = (const float *)(k_base + (kg * Q4_PF_SUB_N + gr) * 64u);
                    for (uint32_t c0 = 0u; c0 < 16u; c0 += 2u) {
                        sq0 += qs[c0] * qs[c0]; sq1 += qs[c0 + 1u] * qs[c0 + 1u];
                        sk0 += ks[c0] * ks[c0]; sk1 += ks[c0 + 1u] * ks[c0 + 1u];
                    }
                }
                const float iq = gl_rv::fast_rsqrt((sq0 + sq1) + kEps) * kInvSqrt128;
                const float ik = gl_rv::fast_rsqrt((sk0 + sk1) + kEps);
                const uint32_t kst = r >> 4, klr = r & 15u;
                for (uint32_t kg = 0u; kg < 8u; ++kg) {
                    const auto *qs = (const float *)(q_base + (kg * Q4_PF_SUB_N + gr) * 64u);
                    const auto *ks = (const float *)(k_base + (kg * Q4_PF_SUB_N + gr) * 64u);
                    uint16_t *kx = kq_x + (kg * row2 + r) * 16u;
                    uint16_t *qx = kq_x + (kg * row2 + R_sc + r) * 16u;
                    uint16_t *kw = k_w + (((kst * 8u + kg) * 16u) + klr) * 16u;
                    for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                        const uint16_t k0 = w_fast_f32_to_bf16(ks[c0 + 0u] * ik);
                        const uint16_t k1 = w_fast_f32_to_bf16(ks[c0 + 1u] * ik);
                        const uint16_t k2 = w_fast_f32_to_bf16(ks[c0 + 2u] * ik);
                        const uint16_t k3 = w_fast_f32_to_bf16(ks[c0 + 3u] * ik);
                        kx[c0 + 0u] = k0; kx[c0 + 1u] = k1; kx[c0 + 2u] = k2; kx[c0 + 3u] = k3;
                        kw[c0 + 0u] = k0; kw[c0 + 1u] = k1; kw[c0 + 2u] = k2; kw[c0 + 3u] = k3;
                        qx[c0 + 0u] = w_fast_f32_to_bf16(qs[c0 + 0u] * iq);
                        qx[c0 + 1u] = w_fast_f32_to_bf16(qs[c0 + 1u] * iq);
                        qx[c0 + 2u] = w_fast_f32_to_bf16(qs[c0 + 2u] * iq);
                        qx[c0 + 3u] = w_fast_f32_to_bf16(qs[c0 + 3u] * iq);
                    }
                }
                const float av = ab[gr * 64u + vh];
                const float bv = ab[gr * 64u + 32u + vh];
                beta[r] = gl_rv::fast_sigmoid(bv);
                g_raw[r] = nea * w_fast_softplus(av + dtb);
            } else {
                const uint32_t kst = r >> 4, klr = r & 15u;
                for (uint32_t kg = 0u; kg < 8u; ++kg) {
                    auto *kw32 = (uint32_t *)(k_w + (((kst * 8u + kg) * 16u) + klr) * 16u);
                    for (uint32_t c0 = 0u; c0 < 8u; ++c0) kw32[c0] = 0u;
                    if (r < R_sc) {
                        auto *kx32 = (uint32_t *)(kq_x + (kg * row2 + r) * 16u);
                        auto *qx32 = (uint32_t *)(kq_x + (kg * row2 + R_sc + r) * 16u);
                        for (uint32_t c0 = 0u; c0 < 8u; ++c0) { kx32[c0] = 0u; qx32[c0] = 0u; }
                    }
                }
            }
        }
        if (skip_s == 0u) {
            for (uint32_t vb = wid; vb < n_vb; vb += 4u) {
                const uint32_t vs_st = vb >> 2, sub_vb = vb & 3u;
                for (uint32_t kg = 0u; kg < 8u; ++kg) {
                    for (uint32_t rw = 0u; rw < 4u; ++rw) {
                        const float *sp = s_f32 + ((vb * 8u + kg) * 4u + rw) * 16u;
                        uint16_t *dp = s_w + (((vs_st * 8u + kg) * 16u) + sub_vb * 4u + rw) * 16u;
                        for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                            dp[c0 + 0u] = w_fast_f32_to_bf16(sp[c0 + 0u]); dp[c0 + 1u] = w_fast_f32_to_bf16(sp[c0 + 1u]);
                            dp[c0 + 2u] = w_fast_f32_to_bf16(sp[c0 + 2u]); dp[c0 + 3u] = w_fast_f32_to_bf16(sp[c0 + 3u]);
                        }
                    }
                }
            }
        }
    } else if (mode == 6u) {
        // PF_MOE_ADD_ACC: 4-way split FP32 add moe_acc[i] += rx1[i] (+ rx2[i] if w_base_l1 != 0!)
        const auto *rx1 = (const float *)m.x_act_addr;
        const auto *rx2 = (m.w_base_l1 != 0u) ? (const float *)m.w_base_l1 : nullptr;
        auto *acc = (float *)m.out_base_l1;
        const uint32_t n_f = m.num_strips;
        const uint32_t q = (n_f >> 2) & ~3u;
        const uint32_t i0 = wid * q;
        const uint32_t i1 = (wid == 3u) ? n_f : (i0 + q);
        if (rx2) {
            for (uint32_t i = i0; i < i1; i += 4u) {
                acc[i + 0u] += rx1[i + 0u] + rx2[i + 0u]; acc[i + 1u] += rx1[i + 1u] + rx2[i + 1u];
                acc[i + 2u] += rx1[i + 2u] + rx2[i + 2u]; acc[i + 3u] += rx1[i + 3u] + rx2[i + 3u];
            }
        } else {
            for (uint32_t i = i0; i < i1; i += 4u) {
                acc[i + 0u] += rx1[i + 0u]; acc[i + 1u] += rx1[i + 1u];
                acc[i + 2u] += rx1[i + 2u]; acc[i + 3u] += rx1[i + 3u];
            }
        }
    } else if (mode == 7u) {
        // PF_MOE_INJ_XHC: wid = st (0..3) -> x_hc[i][st][r] += moe_acc[i][tok0+r] * inj[r][st]
        const auto *moe_acc = (const float *)m.x_act_addr;
        const auto *inj_sc = (const float *)m.w_base_l1;
        auto *x_hc4 = (float *)m.out_base_l1;
        const uint32_t N = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t tok0 = m.num_rows;
        const uint32_t n_i = (m.w_ring_slots > 0u) ? m.w_ring_slots : 4u;
        for (uint32_t i = 0u; i < n_i; ++i) {
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const float *yp = moe_acc + (i * N + tok0 + r) * 16u;
                const float ig = inj_sc[r * 4u + wid];
                float *xp = x_hc4 + ((i * 4u + wid) * Q4_PF_SUB_N + r) * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    xp[k + 0u] += yp[k + 0u] * ig; xp[k + 1u] += yp[k + 1u] * ig;
                    xp[k + 2u] += yp[k + 2u] * ig; xp[k + 3u] += yp[k + 3u] * ig;
                }
            }
        }
    } else if (mode == 8u) {
        // PF_FA_SOFTMAX (causal/boundary fallback): uses 16-col broadcast state m_bcast (+0), l_bcast (+0x1000), a_bcast (+0x2000)!
        const auto *s_out = (const float *)m.x_act_addr;
        auto *p_bf16 = (uint16_t *)m.out_base_l1;
        auto *m_bc = (float *)(m.vec_src0 + 0x0000u);
        auto *l_bc = (float *)(m.vec_src0 + 0x1000u);
        auto *a_bc = (float *)(m.vec_src0 + 0x2000u);
        const uint32_t n_ks = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        const uint32_t pos_sc = m.w_ring_slots;
        const uint32_t blk_start = m.w_ring_stride;
        constexpr float kScale = 0.0625f;
        for (uint32_t r = wid; r < R_sc; r += 4u) {
            if (r >= M_sc) {
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    auto *d32 = (uint32_t *)(p_bf16 + (ks * R_sc + r) * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
                continue;
            }
            const uint32_t q_pos = pos_sc + r;
            const uint32_t nt_r = (q_pos < blk_start) ? 0u : (((q_pos + 1u - blk_start) > 64u) ? 64u : (q_pos + 1u - blk_start));
            if (nt_r == 0u) {
                for (uint32_t k = 0u; k < 16u; ++k) a_bc[r * 16u + k] = 1.0f;
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    auto *d32 = (uint32_t *)(p_bf16 + (ks * R_sc + r) * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
                continue;
            }
            float blk_max = -1e30f;
            for (uint32_t ks = 0u; ks < n_ks; ++ks) {
                const uint32_t k0 = ks * 16u;
                if (k0 >= nt_r) break;
                const uint32_t lim = (k0 + 16u <= nt_r) ? 16u : (nt_r - k0);
                const float *sr = s_out + (ks * R_sc + r) * 16u;
                for (uint32_t kr = 0u; kr < lim; ++kr) {
                    const float scv = sr[kr] * kScale;
                    if (scv > blk_max) blk_max = scv;
                }
            }
            const float l_old = l_bc[r * 16u];
            const float m_old = m_bc[r * 16u];
            const bool first = (l_old == 0.0f);
            const float m_new = first ? blk_max : ((blk_max > m_old) ? blk_max : m_old);
            const float alpha = first ? 0.0f : gl_rv::fast_expf(m_old - m_new);
            float l_cur = first ? 0.0f : (l_old * alpha);
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint16_t *pd = p_bf16 + (ks * R_sc + r) * 16u;
                const uint32_t k0 = ks * 16u;
                if (ks < n_ks && k0 < nt_r) {
                    const uint32_t lim = (k0 + 16u <= nt_r) ? 16u : (nt_r - k0);
                    const float *sr = s_out + (ks * R_sc + r) * 16u;
                    for (uint32_t kr = 0u; kr < lim; ++kr) {
                        const float d = sr[kr] * kScale - m_new;
                        if (d < -20.0f) {
                            pd[kr] = 0u;
                        } else {
                            const float p = gl_rv::fast_expf(d);
                            l_cur += p;
                            pd[kr] = w_fast_f32_to_bf16(p);
                        }
                    }
                    for (uint32_t kr = lim; kr < 16u; ++kr) pd[kr] = 0u;
                } else {
                    auto *d32 = (uint32_t *)pd;
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
            }
            for (uint32_t k = 0u; k < 16u; ++k) {
                m_bc[r * 16u + k] = m_new;
                l_bc[r * 16u + k] = l_cur;
                a_bc[r * 16u + k] = alpha;
            }
        }
    } else if (mode == 9u) {
        // PF_FA_OACC (causal fallback, strip-major o_acc[16][R_sc][16]!)
        const auto *do_out = (const float *)m.x_act_addr;
        auto *o_acc = (float *)m.out_base_l1;
        const auto *a_bc = (const float *)(m.vec_src0 + 0x2000u);
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        const uint32_t pos_sc = m.w_ring_slots;
        const uint32_t blk_start = m.w_ring_stride;
        for (uint32_t r = wid; r < M_sc; r += 4u) {
            if (pos_sc + r < blk_start) continue;
            const float a = a_bc[r * 16u];
            for (uint32_t ds = 0u; ds < 16u; ++ds) {
                const uint32_t off = (ds * R_sc + r) * 16u;
                float *oa = o_acc + off;
                const float *src = do_out + off;
                if (a == 0.0f) {
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        oa[k + 0u] = src[k + 0u]; oa[k + 1u] = src[k + 1u];
                        oa[k + 2u] = src[k + 2u]; oa[k + 3u] = src[k + 3u];
                    }
                } else {
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        oa[k + 0u] = oa[k + 0u] * a + src[k + 0u]; oa[k + 1u] = oa[k + 1u] * a + src[k + 1u];
                        oa[k + 2u] = oa[k + 2u] * a + src[k + 2u]; oa[k + 3u] = oa[k + 3u] * a + src[k + 3u];
                    }
                }
            }
        }
    } else if (mode == 10u) {
        // PF_INJECT_HC: if num_rows == 0: fast broadcast inj[64][4] (* sh_g) -> inj_bcast[4][64][16] for HW SFPU mode 16!
        if (m.num_rows == 0u) {
            const auto *inj_u = (const uint32_t *)m.w_base_l1;
            const auto *inj_f = (const float *)m.w_base_l1;
            const auto *sh_g = (m.vec_src1 != 0u) ? (const float *)m.vec_src1 : nullptr;
            auto *dst = (uint32_t *)(m.out_base_l1 + wid * 4096u);
            for (uint32_t r = 0u; r < 64u; ++r) {
                const uint32_t v = sh_g ? gl_rv::f32_bits(inj_f[r * 4u + wid] * sh_g[r]) : inj_u[r * 4u + wid];
                uint32_t *d = dst + r * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    d[k + 0u] = v; d[k + 1u] = v; d[k + 2u] = v; d[k + 3u] = v;
                }
            }
            return;
        }
        // Fallback (M_sc < 64): wid = st (0..3) -> x_hc[i][st][r] += y_loc[i][r] * inj[r][st] (* sh_g[r] if vec_src1 != 0)
        // Optional fused sum-of-squares into vec_out ([M_sc][4] FP32) when vec_out != 0!
        const auto *y_loc = (const float *)m.x_act_addr;
        const auto *inj = (const float *)m.w_base_l1;
        auto *x_hc = (float *)m.out_base_l1;
        const auto *sh_g = (m.vec_src1 != 0u) ? (const float *)m.vec_src1 : nullptr;
        auto *ss_out = (m.vec_out != 0u) ? (float *)m.vec_out : nullptr;
        const uint32_t ds_n = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        for (uint32_t i = 0u; i < ds_n; ++i) {
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const float *yp = y_loc + (i * R_sc + r) * 16u;
                float ig = inj[r * 4u + wid];
                if (sh_g) ig *= sh_g[r];
                float *xp = x_hc + ((i * 4u + wid) * Q4_PF_SUB_N + r) * 16u;
                if (ss_out) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        const float v0 = xp[k + 0u] + yp[k + 0u] * ig;
                        const float v1 = xp[k + 1u] + yp[k + 1u] * ig;
                        const float v2 = xp[k + 2u] + yp[k + 2u] * ig;
                        const float v3 = xp[k + 3u] + yp[k + 3u] * ig;
                        xp[k + 0u] = v0; xp[k + 1u] = v1; xp[k + 2u] = v2; xp[k + 3u] = v3;
                        s0 += v0 * v0; s1 += v1 * v1; s2 += v2 * v2; s3 += v3 * v3;
                    }
                    const float tot = (s0 + s1) + (s2 + s3);
                    if (i == 0u) ss_out[r * 4u + wid] = tot;
                    else ss_out[r * 4u + wid] += tot;
                } else {
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        xp[k + 0u] += yp[k + 0u] * ig; xp[k + 1u] += yp[k + 1u] * ig;
                        xp[k + 2u] += yp[k + 2u] * ig; xp[k + 3u] += yp[k + 3u] * ig;
                    }
                }
            }
        }
    } else if (mode == 11u) {
        // PF_HC_REDUCE: wid = st (0..3)
        //  sub=0: bank-leader ss sum; sub=1: Core 0 ss sum + rsqrt; sub=2: Core 0 16-part w_inj sum; sub=3: Core 0 ab 4-part sum
        const uint32_t sub = m.w_ring_slots;
        const uint32_t M_sc = m.num_sub;
        if (sub == 0u) {
            const auto *tx_ss = (const float *)m.x_act_addr;
            auto *bsum = (float *)m.out_base_l1;
            const uint32_t red_base = m.w_base_l1;
            const uint32_t bw = m.num_strips;
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const uint32_t ro = r * 4u + wid;
                float t0 = tx_ss[ro], t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                uint32_t s = 1u;
                for (; s + 3u < bw; s += 4u) {
                    t0 += ((const float *)(red_base + (s + 0u) * 1024u))[ro];
                    t1 += ((const float *)(red_base + (s + 1u) * 1024u))[ro];
                    t2 += ((const float *)(red_base + (s + 2u) * 1024u))[ro];
                    t3 += ((const float *)(red_base + (s + 3u) * 1024u))[ro];
                }
                for (; s < bw; ++s) t0 += ((const float *)(red_base + s * 1024u))[ro];
                bsum[ro] = (t0 + t1) + (t2 + t3);
            }
        } else if (sub == 1u) {
            const uint32_t bsum_base = m.x_act_addr;
            auto *ir = (float *)m.out_base_l1;
            const uint32_t nb = m.num_strips;
            constexpr float kInvDim = 1.0f / 2048.0f;
            constexpr float kRmsEps = 1e-6f;
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const uint32_t ro = r * 4u + wid;
                float tot = 0.0f;
                if (nb == 8u) {
                    const float a0 = ((const float *)(bsum_base + 0u * 1024u))[ro] + ((const float *)(bsum_base + 1u * 1024u))[ro];
                    const float a1 = ((const float *)(bsum_base + 2u * 1024u))[ro] + ((const float *)(bsum_base + 3u * 1024u))[ro];
                    const float a2 = ((const float *)(bsum_base + 4u * 1024u))[ro] + ((const float *)(bsum_base + 5u * 1024u))[ro];
                    const float a3 = ((const float *)(bsum_base + 6u * 1024u))[ro] + ((const float *)(bsum_base + 7u * 1024u))[ro];
                    tot = (a0 + a1) + (a2 + a3);
                } else {
                    for (uint32_t b = 0u; b < nb; ++b) tot += ((const float *)(bsum_base + b * 1024u))[ro];
                }
                ir[ro] = gl_rv::fast_rsqrt(tot * kInvDim + kRmsEps);
            }
        } else if (sub == 2u) {
            const auto *ip = (const float *)m.x_act_addr;
            auto *inj = (float *)m.out_base_l1;
            const uint32_t n_ci = m.num_strips; // 4 or 8 banks, compact [M_sc][4] @ 1024B/bank!
            for (uint32_t r = 0u; r < M_sc; ++r) {
                float tot = 0.0f;
                for (uint32_t ci = 0u; ci < n_ci; ++ci) tot += ip[ci * 256u + r * 4u + wid];
                inj[r * 4u + wid] = 2.0f * gl_rv::fast_sigmoid(tot);
            }
        } else if (sub == 4u) {
            // Fast 4-worker (1 col/worker!) split-K w_inj local reduction -> compact [M_sc][4] FP32!
            const auto *p0 = (const float *)m.x_act_addr;
            const uint32_t loc_base = m.w_base_l1;
            const uint32_t s_bytes = m.w_ring_stride;
            auto *out4 = (float *)m.out_base_l1;
            const auto *p1 = (const float *)(loc_base + 1u * s_bytes);
            const auto *p2 = (const float *)(loc_base + 2u * s_bytes);
            const auto *p3 = (const float *)(loc_base + 3u * s_bytes);
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const uint32_t idx = r * 16u + wid;
                out4[r * 4u + wid] = (p0[idx] + p1[idx]) + (p2[idx] + p3[idx]);
            }
        } else if (sub == 3u) {
            const auto *abp = (const float *)m.x_act_addr;
            auto *ab = (float *)m.out_base_l1;
            const uint32_t R_sc = m.num_rows;
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const float *p0 = abp + ((wid * 4u + 0u) * R_sc + r) * 16u;
                const float *p1 = abp + ((wid * 4u + 1u) * R_sc + r) * 16u;
                const float *p2 = abp + ((wid * 4u + 2u) * R_sc + r) * 16u;
                const float *p3 = abp + ((wid * 4u + 3u) * R_sc + r) * 16u;
                float *dst = ab + r * 64u + wid * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    dst[k + 0u] = (p0[k + 0u] + p1[k + 0u]) + (p2[k + 0u] + p3[k + 0u]);
                    dst[k + 1u] = (p0[k + 1u] + p1[k + 1u]) + (p2[k + 1u] + p3[k + 1u]);
                    dst[k + 2u] = (p0[k + 2u] + p1[k + 2u]) + (p2[k + 2u] + p3[k + 2u]);
                    dst[k + 3u] = (p0[k + 3u] + p1[k + 3u]) + (p2[k + 3u] + p3[k + 3u]);
                }
            }
        } else if (sub == 5u) {
            // Pure u32 interleave [4 groups][64][16] -> [64][64] (ZERO soft-float!)
            const auto *src_u = (const uint32_t *)(m.x_act_addr + wid * 4096u);
            auto *dst_u = (uint32_t *)m.out_base_l1;
            for (uint32_t r = 0u; r < M_sc; ++r) {
                const uint32_t *s = src_u + r * 16u;
                uint32_t *d = dst_u + r * 64u + wid * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    d[k + 0u] = s[k + 0u]; d[k + 1u] = s[k + 1u]; d[k + 2u] = s[k + 2u]; d[k + 3u] = s[k + 3u];
                }
            }
        }
    } else if (mode == 12u) {
        // PF_F32_PACK_BF16: wid = r phase (0..3); if w_base_l1 == 0: plain pack; else: pack n_pairs of (ga * ua)!
        const uint32_t src_base = m.x_act_addr;
        const uint32_t mul_flag = m.w_base_l1;
        const uint32_t dst_base = m.out_base_l1;
        const uint32_t n_pairs = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        const uint32_t s_bytes = R_sc * 64u;
        const uint32_t x_tb = R_sc * 32u;
        for (uint32_t pl = 0u; pl < n_pairs; ++pl) {
            const auto *ga = (const float *)(src_base + (mul_flag ? (pl * 2u) : pl) * s_bytes);
            const auto *ua = mul_flag ? (const float *)(src_base + (pl * 2u + 1u) * s_bytes) : nullptr;
            auto *tx = (uint16_t *)(dst_base + pl * x_tb);
            for (uint32_t r = wid; r < R_sc; r += 4u) {
                uint16_t *dst = tx + r * 16u;
                if (r < M_sc) {
                    const float *gp = ga + r * 16u;
                    if (ua) {
                        const float *up = ua + r * 16u;
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            dst[k + 0u] = w_fast_f32_to_bf16(gp[k + 0u] * up[k + 0u]);
                            dst[k + 1u] = w_fast_f32_to_bf16(gp[k + 1u] * up[k + 1u]);
                            dst[k + 2u] = w_fast_f32_to_bf16(gp[k + 2u] * up[k + 2u]);
                            dst[k + 3u] = w_fast_f32_to_bf16(gp[k + 3u] * up[k + 3u]);
                        }
                    } else {
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            dst[k + 0u] = w_fast_f32_to_bf16(gp[k + 0u]);
                            dst[k + 1u] = w_fast_f32_to_bf16(gp[k + 1u]);
                            dst[k + 2u] = w_fast_f32_to_bf16(gp[k + 2u]);
                            dst[k + 3u] = w_fast_f32_to_bf16(gp[k + 3u]);
                        }
                    }
                } else {
                    auto *d32 = (uint32_t *)dst;
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
            }
        }
    } else if (mode == 13u) {
        // PF_GDN_CONV1D: wid = k phase (0..3) -> 100% balanced across all 4 workers for any n_qkv + 4x r-unrolled!
        const auto *lo_f = (const float *)m.x_act_addr;
        const auto *cw_all = (const float *)m.w_base_l1;
        auto *co_all = (float *)m.out_base_l1;
        auto *hist_all = (float *)m.vec_src0;
        const uint32_t n_qkv = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        for (uint32_t i = 0u; i < n_qkv; ++i) {
            const float *cw = cw_all + i * 64u;
            float *hb = hist_all + i * 48u;
            float *co_s = co_all + i * R_sc * 16u;
            const float *lo_s = lo_f + i * R_sc * 16u;
            for (uint32_t k = wid; k < 16u; k += 4u) {
                const float *wk = cw + k * 4u;
                const float w0 = wk[0], w1 = wk[1], w2 = wk[2], w3 = wk[3];
                float h0 = hb[0u * 16u + k], h1 = hb[1u * 16u + k], h2 = hb[2u * 16u + k];
                uint32_t r = 0u;
                for (; r + 3u < M_sc; r += 4u) {
                    const float c0 = lo_s[(r + 0u) * 16u + k];
                    const float c1 = lo_s[(r + 1u) * 16u + k];
                    const float c2 = lo_s[(r + 2u) * 16u + k];
                    const float c3 = lo_s[(r + 3u) * 16u + k];
                    co_s[(r + 0u) * 16u + k] = (w0 * h0 + w1 * h1) + (w2 * h2 + w3 * c0);
                    co_s[(r + 1u) * 16u + k] = (w0 * h1 + w1 * h2) + (w2 * c0 + w3 * c1);
                    co_s[(r + 2u) * 16u + k] = (w0 * h2 + w1 * c0) + (w2 * c1 + w3 * c2);
                    co_s[(r + 3u) * 16u + k] = (w0 * c0 + w1 * c1) + (w2 * c2 + w3 * c3);
                    h0 = c1; h1 = c2; h2 = c3;
                }
                for (; r < M_sc; ++r) {
                    const float c3 = lo_s[r * 16u + k];
                    co_s[r * 16u + k] = (w0 * h0 + w1 * h1) + (w2 * h2 + w3 * c3);
                    h0 = h1; h1 = h2; h2 = c3;
                }
                hb[0u * 16u + k] = h0; hb[1u * 16u + k] = h1; hb[2u * 16u + k] = h2;
                for (uint32_t rz = M_sc; rz < R_sc; ++rz) co_s[rz * 16u + k] = 0.0f;
            }
        }
    } else if (mode == 14u) {
        // PF_GDN_NORM_PACK:
        //  sub=1/2: row-major fallback (tail M_sc<64)
        //  sub=3: FAST strip-major Head RMSNorm -> oh_st[8][32][16] (matches kPfGdnZ -> SFPU mode 9 BF16!)
        const uint32_t sub = m.w_ring_slots;
        if (sub == 4u) {
            // Pure u32 transpose out_h (3 slices) -> oh_st[8][32][16] + broadcast gdn_norm[8][16] -> nw_bcast[8][4][16]!
            const auto *out_h = (const uint32_t *)m.x_act_addr;
            const auto *gn_u = (const uint32_t *)m.w_base_l1;
            auto *oh_st = (uint32_t *)m.out_base_l1;
            auto *nw_bc = (uint32_t *)m.vec_out;
            const uint32_t r_s = m.num_strips;
            for (uint32_t lr = wid; lr < 32u; lr += 4u) {
                const uint32_t rr = r_s + lr;
                const uint32_t *s0 = out_h + rr * 48u;
                const uint32_t *s1 = out_h + (Q4_PF_SUB_N * 48u) + rr * 48u;
                const uint32_t *s2 = out_h + (Q4_PF_SUB_N * 96u) + rr * 32u;
                for (uint32_t t = 0u; t < 3u; ++t) {
                    uint32_t *d0 = oh_st + (t * 32u + lr) * 16u;
                    uint32_t *d1 = oh_st + ((t + 3u) * 32u + lr) * 16u;
                    const uint32_t *p0 = s0 + t * 16u, *p1 = s1 + t * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        d0[k + 0u] = p0[k + 0u]; d0[k + 1u] = p0[k + 1u]; d0[k + 2u] = p0[k + 2u]; d0[k + 3u] = p0[k + 3u];
                        d1[k + 0u] = p1[k + 0u]; d1[k + 1u] = p1[k + 1u]; d1[k + 2u] = p1[k + 2u]; d1[k + 3u] = p1[k + 3u];
                    }
                }
                for (uint32_t t = 0u; t < 2u; ++t) {
                    uint32_t *d2 = oh_st + ((t + 6u) * 32u + lr) * 16u;
                    const uint32_t *p2 = s2 + t * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        d2[k + 0u] = p2[k + 0u]; d2[k + 1u] = p2[k + 1u]; d2[k + 2u] = p2[k + 2u]; d2[k + 3u] = p2[k + 3u];
                    }
                }
            }
            for (uint32_t t = wid; t < 8u; t += 4u) {
                const uint32_t *ns = gn_u + t * 16u;
                uint32_t *nd = nw_bc + t * 64u;
                for (uint32_t cp = 0u; cp < 4u; ++cp) {
                    uint32_t *d = nd + cp * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        d[k + 0u] = ns[k + 0u]; d[k + 1u] = ns[k + 1u]; d[k + 2u] = ns[k + 2u]; d[k + 3u] = ns[k + 3u];
                    }
                }
            }
        } else if (sub == 3u) {
            const auto *out_h = (const float *)m.x_act_addr;
            const auto *gdn_norm = (const float *)m.w_base_l1;
            auto *oh_st = (float *)m.out_base_l1;
            const uint32_t r_s = m.num_strips;
            const uint32_t nr = m.num_sub;
            constexpr float kInv128 = 1.0f / 128.0f;
            constexpr float kRmsEps = 1e-6f;
            for (uint32_t lr = wid; lr < nr; lr += 4u) {
                const uint32_t rr = r_s + lr;
                const float *s0 = out_h + rr * 48u;
                const float *s1 = out_h + (Q4_PF_SUB_N * 48u) + rr * 48u;
                const float *s2 = out_h + (Q4_PF_SUB_N * 96u) + rr * 32u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t d = 0u; d < 48u; d += 4u) {
                    a0 += s0[d] * s0[d] + s1[d] * s1[d];
                    a1 += s0[d + 1u] * s0[d + 1u] + s1[d + 1u] * s1[d + 1u];
                    a2 += s0[d + 2u] * s0[d + 2u] + s1[d + 2u] * s1[d + 2u];
                    a3 += s0[d + 3u] * s0[d + 3u] + s1[d + 3u] * s1[d + 3u];
                }
                for (uint32_t d = 0u; d < 32u; d += 4u) {
                    a0 += s2[d] * s2[d]; a1 += s2[d + 1u] * s2[d + 1u];
                    a2 += s2[d + 2u] * s2[d + 2u]; a3 += s2[d + 3u] * s2[d + 3u];
                }
                const float ir = gl_rv::fast_rsqrt(((a0 + a1) + (a2 + a3)) * kInv128 + kRmsEps);
                for (uint32_t t = 0u; t < 3u; ++t) {
                    float *d0 = oh_st + (t * 32u + lr) * 16u;
                    float *d1 = oh_st + ((t + 3u) * 32u + lr) * 16u;
                    const float *p0 = s0 + t * 16u, *n0 = gdn_norm + t * 16u;
                    const float *p1 = s1 + t * 16u, *n1 = gdn_norm + (48u + t * 16u);
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        d0[k + 0u] = p0[k + 0u] * ir * n0[k + 0u]; d0[k + 1u] = p0[k + 1u] * ir * n0[k + 1u];
                        d0[k + 2u] = p0[k + 2u] * ir * n0[k + 2u]; d0[k + 3u] = p0[k + 3u] * ir * n0[k + 3u];
                        d1[k + 0u] = p1[k + 0u] * ir * n1[k + 0u]; d1[k + 1u] = p1[k + 1u] * ir * n1[k + 1u];
                        d1[k + 2u] = p1[k + 2u] * ir * n1[k + 2u]; d1[k + 3u] = p1[k + 3u] * ir * n1[k + 3u];
                    }
                }
                for (uint32_t t = 0u; t < 2u; ++t) {
                    float *d2 = oh_st + ((t + 6u) * 32u + lr) * 16u;
                    const float *p2 = s2 + t * 16u, *n2 = gdn_norm + (96u + t * 16u);
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        d2[k + 0u] = p2[k + 0u] * ir * n2[k + 0u]; d2[k + 1u] = p2[k + 1u] * ir * n2[k + 1u];
                        d2[k + 2u] = p2[k + 2u] * ir * n2[k + 2u]; d2[k + 3u] = p2[k + 3u] * ir * n2[k + 3u];
                    }
                }
            }
        } else if (sub == 1u) {
            const auto *out_h = (const float *)m.x_act_addr; // 3 contiguous slices: [64][48] @0, [64][48] @3072, [64][32] @6144
            const auto *gdn_norm = (const float *)m.w_base_l1;
            auto *oh_sc = (float *)m.out_base_l1;
            const auto *z_strip = (const float *)m.vec_src0; // [8 strips][32 rows][16]
            auto *z_row = (float *)m.vec_out;                // [nr][128]
            const uint32_t r_s = m.num_strips;
            const uint32_t nr = m.num_sub;
            constexpr float kInv128 = 1.0f / 128.0f;
            constexpr float kRmsEps = 1e-6f;
            for (uint32_t lr = wid; lr < nr; lr += 4u) {
                const uint32_t rr = r_s + lr;
                const float *s0 = out_h + rr * 48u;
                const float *s1 = out_h + (Q4_PF_SUB_N * 48u) + rr * 48u;
                const float *s2 = out_h + (Q4_PF_SUB_N * 96u) + rr * 32u;
                float *dr = oh_sc + lr * 128u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t d = 0u; d < 48u; d += 4u) {
                    a0 += s0[d] * s0[d] + s1[d] * s1[d];
                    a1 += s0[d + 1u] * s0[d + 1u] + s1[d + 1u] * s1[d + 1u];
                    a2 += s0[d + 2u] * s0[d + 2u] + s1[d + 2u] * s1[d + 2u];
                    a3 += s0[d + 3u] * s0[d + 3u] + s1[d + 3u] * s1[d + 3u];
                }
                for (uint32_t d = 0u; d < 32u; d += 4u) {
                    a0 += s2[d] * s2[d]; a1 += s2[d + 1u] * s2[d + 1u];
                    a2 += s2[d + 2u] * s2[d + 2u]; a3 += s2[d + 3u] * s2[d + 3u];
                }
                const float ir = gl_rv::fast_rsqrt(((a0 + a1) + (a2 + a3)) * kInv128 + kRmsEps);
                for (uint32_t d = 0u; d < 48u; d += 4u) {
                    dr[d + 0u] = s0[d + 0u] * ir * gdn_norm[d + 0u];
                    dr[d + 1u] = s0[d + 1u] * ir * gdn_norm[d + 1u];
                    dr[d + 2u] = s0[d + 2u] * ir * gdn_norm[d + 2u];
                    dr[d + 3u] = s0[d + 3u] * ir * gdn_norm[d + 3u];
                    dr[48u + d + 0u] = s1[d + 0u] * ir * gdn_norm[48u + d + 0u];
                    dr[48u + d + 1u] = s1[d + 1u] * ir * gdn_norm[48u + d + 1u];
                    dr[48u + d + 2u] = s1[d + 2u] * ir * gdn_norm[48u + d + 2u];
                    dr[48u + d + 3u] = s1[d + 3u] * ir * gdn_norm[48u + d + 3u];
                }
                for (uint32_t d = 0u; d < 32u; d += 4u) {
                    dr[96u + d + 0u] = s2[d + 0u] * ir * gdn_norm[96u + d + 0u];
                    dr[96u + d + 1u] = s2[d + 1u] * ir * gdn_norm[96u + d + 1u];
                    dr[96u + d + 2u] = s2[d + 2u] * ir * gdn_norm[96u + d + 2u];
                    dr[96u + d + 3u] = s2[d + 3u] * ir * gdn_norm[96u + d + 3u];
                }
                float *zr = z_row + lr * 128u;
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const float *zs = z_strip + (s * (Q4_PF_SUB_N >> 1) + lr) * 16u;
                    float *zd = zr + s * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        zd[k + 0u] = zs[k + 0u]; zd[k + 1u] = zs[k + 1u];
                        zd[k + 2u] = zs[k + 2u]; zd[k + 3u] = zs[k + 3u];
                    }
                }
            }
        } else if (sub == 2u) {
            const auto *oh_sc = (const float *)m.x_act_addr;
            auto *tx_bf16 = (uint16_t *)m.out_base_l1;
            const uint32_t nr = m.num_sub;
            const uint32_t w_rows = m.num_rows;
            for (uint32_t t = wid; t < 8u; t += 4u) {
                uint16_t *tb = tx_bf16 + t * (w_rows * 16u);
                for (uint32_t lr = 0u; lr < nr; ++lr) {
                    const float *sr = oh_sc + lr * 128u + t * 16u;
                    uint16_t *dst = tb + lr * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        dst[k + 0u] = w_fast_f32_to_bf16(sr[k + 0u]); dst[k + 1u] = w_fast_f32_to_bf16(sr[k + 1u]);
                        dst[k + 2u] = w_fast_f32_to_bf16(sr[k + 2u]); dst[k + 3u] = w_fast_f32_to_bf16(sr[k + 3u]);
                    }
                }
                for (uint32_t lr = nr; lr < w_rows; ++lr) {
                    auto *d32 = (uint32_t *)(tb + lr * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
            }
        }
    } else if (mode == 15u) {
        // PF_FA_PREP:
        //  sub=0: K/V cores (r0..r1, <= 4 tokens): K norm + RoPE + pack coalesced K[16 ds][4][16], V[16 ds][4][16] BF16!
        //  sub=1: Q heads (0..M_sc): strip-major Q[16][32][16] -> norm + RoPE + kPfFaQTile[16][R_sc][16] + Gate[16][32][16] -> [M_sc][256]!
        const uint32_t sub = m.w_ring_slots;
        const auto *nw = (const float *)m.w_base_l1;
        const auto *rope = (const float *)m.vec_src0;
        constexpr float kInv256 = 1.0f / 256.0f;
        constexpr float kRmsEps = 1e-6f;
        if (sub == 0u) {
            const uint32_t k_in = m.x_act_addr;
            const uint32_t v_in = m.vec_src1;
            auto *kp_all = (uint16_t *)m.out_base_l1;   // [16 ds][8][16] BF16 (4 KiB)
            auto *vp_all = (uint16_t *)m.vec_out;       // [16 ds][8][16] BF16 (4 KiB)
            const uint32_t r0 = m.num_strips;
            const uint32_t nr = m.num_sub;
            for (uint32_t lr = wid; lr < nr; lr += 4u) {
                const uint32_t r = r0 + lr;
                float kf[256];
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t ds = 0u; ds < 16u; ++ds) {
                    const auto *ks = (const float *)(k_in + (ds * 8u + lr) * 64u);
                    for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                        const float x0 = ks[c0], x1 = ks[c0 + 1u], x2 = ks[c0 + 2u], x3 = ks[c0 + 3u];
                        kf[ds * 16u + c0] = x0; kf[ds * 16u + c0 + 1u] = x1;
                        kf[ds * 16u + c0 + 2u] = x2; kf[ds * 16u + c0 + 3u] = x3;
                        a0 += x0 * x0; a1 += x1 * x1; a2 += x2 * x2; a3 += x3 * x3;
                    }
                }
                const float ir = gl_rv::fast_rsqrt(((a0 + a1) + (a2 + a3)) * kInv256 + kRmsEps);
                for (uint32_t d = 0u; d < 256u; d += 4u) {
                    kf[d + 0u] = kf[d + 0u] * ir * nw[d + 0u]; kf[d + 1u] = kf[d + 1u] * ir * nw[d + 1u];
                    kf[d + 2u] = kf[d + 2u] * ir * nw[d + 2u]; kf[d + 3u] = kf[d + 3u] * ir * nw[d + 3u];
                }
                const float *rc = rope + r * 64u, *rs = rc + 32u;
                for (uint32_t d = 0u; d < 32u; ++d) {
                    const float x1 = kf[d], x2 = kf[32u + d];
                    kf[d] = x1 * rc[d] - x2 * rs[d];
                    kf[32u + d] = x2 * rc[d] + x1 * rs[d];
                }
                for (uint32_t ds = 0u; ds < 16u; ++ds) {
                    uint16_t *kp = kp_all + (ds * 8u + lr) * 16u;
                    uint16_t *vp = vp_all + (ds * 8u + lr) * 16u;
                    const auto *vs = (const float *)(v_in + (ds * 8u + lr) * 64u);
                    for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                        kp[c0 + 0u] = w_fast_f32_to_bf16(kf[ds * 16u + c0 + 0u]);
                        kp[c0 + 1u] = w_fast_f32_to_bf16(kf[ds * 16u + c0 + 1u]);
                        kp[c0 + 2u] = w_fast_f32_to_bf16(kf[ds * 16u + c0 + 2u]);
                        kp[c0 + 3u] = w_fast_f32_to_bf16(kf[ds * 16u + c0 + 3u]);
                        vp[c0 + 0u] = w_fast_f32_to_bf16(vs[c0 + 0u]);
                        vp[c0 + 1u] = w_fast_f32_to_bf16(vs[c0 + 1u]);
                        vp[c0 + 2u] = w_fast_f32_to_bf16(vs[c0 + 2u]);
                        vp[c0 + 3u] = w_fast_f32_to_bf16(vs[c0 + 3u]);
                    }
                }
            }
        } else if (sub == 1u) {
            const uint32_t q_in = m.x_act_addr;       // [16 ds][32][16] FP32
            const uint32_t g_in = m.vec_src1;         // [16 ds][32][16] FP32
            auto *qt = (uint16_t *)m.out_base_l1;     // [16 ds][R_sc][16] BF16
            auto *g_row = (float *)m.vec_out;         // [M_sc][256] FP32
            const uint32_t M_sc = m.num_sub;
            const uint32_t R_sc = m.num_rows;
            for (uint32_t r = wid; r < R_sc; r += 4u) {
                if (r < M_sc) {
                    float qf[256];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (uint32_t ds = 0u; ds < 16u; ++ds) {
                        const auto *qs = (const float *)(q_in + (ds * Q4_PF_SUB_N + r) * 64u);
                        for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                            const float x0 = qs[c0], x1 = qs[c0 + 1u], x2 = qs[c0 + 2u], x3 = qs[c0 + 3u];
                            qf[ds * 16u + c0] = x0; qf[ds * 16u + c0 + 1u] = x1;
                            qf[ds * 16u + c0 + 2u] = x2; qf[ds * 16u + c0 + 3u] = x3;
                            a0 += x0 * x0; a1 += x1 * x1; a2 += x2 * x2; a3 += x3 * x3;
                        }
                    }
                    const float ir = gl_rv::fast_rsqrt(((a0 + a1) + (a2 + a3)) * kInv256 + kRmsEps);
                    for (uint32_t d = 0u; d < 256u; d += 4u) {
                        qf[d + 0u] = qf[d + 0u] * ir * nw[d + 0u]; qf[d + 1u] = qf[d + 1u] * ir * nw[d + 1u];
                        qf[d + 2u] = qf[d + 2u] * ir * nw[d + 2u]; qf[d + 3u] = qf[d + 3u] * ir * nw[d + 3u];
                    }
                    const float *rc = rope + r * 64u, *rs = rc + 32u;
                    for (uint32_t d = 0u; d < 32u; ++d) {
                        const float x1 = qf[d], x2 = qf[32u + d];
                        qf[d] = x1 * rc[d] - x2 * rs[d];
                        qf[32u + d] = x2 * rc[d] + x1 * rs[d];
                    }
                    for (uint32_t ds = 0u; ds < 16u; ++ds) {
                        uint16_t *dst = qt + (ds * R_sc + r) * 16u;
                        const auto *gs = (const float *)(g_in + (ds * Q4_PF_SUB_N + r) * 64u);
                        float *gd = g_row + (ds * R_sc + r) * 16u;
                        for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                            dst[c0 + 0u] = w_fast_f32_to_bf16(qf[ds * 16u + c0 + 0u]);
                            dst[c0 + 1u] = w_fast_f32_to_bf16(qf[ds * 16u + c0 + 1u]);
                            dst[c0 + 2u] = w_fast_f32_to_bf16(qf[ds * 16u + c0 + 2u]);
                            dst[c0 + 3u] = w_fast_f32_to_bf16(qf[ds * 16u + c0 + 3u]);
                            gd[c0 + 0u] = gs[c0 + 0u]; gd[c0 + 1u] = gs[c0 + 1u];
                            gd[c0 + 2u] = gs[c0 + 2u]; gd[c0 + 3u] = gs[c0 + 3u];
                        }
                    }
                } else {
                    for (uint32_t ds = 0u; ds < 16u; ++ds) {
                        auto *d32 = (uint32_t *)(qt + (ds * R_sc + r) * 16u);
                        for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                        auto *g32 = (uint32_t *)(g_row + (ds * R_sc + r) * 16u);
                        for (uint32_t k = 0u; k < 16u; ++k) g32[k] = 0u;
                    }
                }
            }
        }
    } else if (mode == 16u) {
        // PF_FA_FINISH (strip-major o_acc[16][R_sc][16] + broadcast m_bc/l_bc!)
        const uint32_t sub = m.w_ring_slots;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        if (sub == 0u) {
            const auto *o_acc = (const float *)m.x_act_addr;
            const auto *m_bc = (const float *)(m.vec_src0 + 0x0000u);
            const auto *l_bc = (const float *)(m.vec_src0 + 0x1000u);
            auto *pg = (float *)m.out_base_l1;
            for (uint32_t r = wid; r < M_sc; r += 4u) {
                float *pr = pg + r * 260u;
                pr[0] = m_bc[r * 16u]; pr[1] = l_bc[r * 16u]; pr[2] = 0.0f; pr[3] = 0.0f;
                for (uint32_t ds = 0u; ds < 16u; ++ds) {
                    const float *oa = o_acc + (ds * R_sc + r) * 16u;
                    float *pd = pr + 4u + ds * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        pd[k + 0u] = oa[k + 0u]; pd[k + 1u] = oa[k + 1u];
                        pd[k + 2u] = oa[k + 2u]; pd[k + 3u] = oa[k + 3u];
                    }
                }
            }
        } else if (sub == 1u) {
            auto *o_acc = (float *)m.out_base_l1;
            const auto *l_bc = (const float *)(m.vec_src0 + 0x1000u);
            for (uint32_t r = wid; r < M_sc; r += 4u) {
                const float inv_l = (l_bc[r * 16u] > 0.0f) ? gl_rv::fast_rcp(l_bc[r * 16u]) : 0.0f;
                for (uint32_t ds = 0u; ds < 16u; ++ds) {
                    float *oa = o_acc + (ds * R_sc + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        oa[k + 0u] *= inv_l; oa[k + 1u] *= inv_l; oa[k + 2u] *= inv_l; oa[k + 3u] *= inv_l;
                    }
                }
            }
        } else if (sub == 2u) {
            const uint32_t sp_base0 = m.x_act_addr;
            const uint32_t sp_base1 = m.w_base_l1;
            auto *o_acc = (float *)m.out_base_l1;
            const uint32_t n_sp = m.num_strips;
            const uint32_t sp_stride = m.w_ring_stride;
            for (uint32_t r = wid; r < M_sc; r += 4u) {
                float m_all = -1e30f, l_all = 0.0f;
                float acc[256];
                for (uint32_t d = 0u; d < 256u; d += 4u) {
                    acc[d + 0u] = 0.0f; acc[d + 1u] = 0.0f; acc[d + 2u] = 0.0f; acc[d + 3u] = 0.0f;
                }
                for (uint32_t p = 0u; p < n_sp; ++p) {
                    const uint32_t pb = (p < 4u) ? (sp_base0 + p * sp_stride) : (sp_base1 + (p - 4u) * sp_stride);
                    const auto *ps = (const float *)(pb + r * 1040u);
                    if (ps[1] != 0.0f && ps[0] > m_all) m_all = ps[0];
                }
                for (uint32_t p = 0u; p < n_sp; ++p) {
                    const uint32_t pb = (p < 4u) ? (sp_base0 + p * sp_stride) : (sp_base1 + (p - 4u) * sp_stride);
                    const auto *ps = (const float *)(pb + r * 1040u);
                    if (ps[1] == 0.0f) continue;
                    const float w = gl_rv::fast_expf(ps[0] - m_all);
                    l_all += ps[1] * w;
                    for (uint32_t d = 0u; d < 256u; d += 4u) {
                        acc[d + 0u] += ps[4u + d + 0u] * w; acc[d + 1u] += ps[4u + d + 1u] * w;
                        acc[d + 2u] += ps[4u + d + 2u] * w; acc[d + 3u] += ps[4u + d + 3u] * w;
                    }
                }
                const float inv_l = (l_all > 0.0f) ? gl_rv::fast_rcp(l_all) : 0.0f;
                for (uint32_t ds = 0u; ds < 16u; ++ds) {
                    float *oa = o_acc + (ds * R_sc + r) * 16u;
                    const float *ap = acc + ds * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        oa[k + 0u] = ap[k + 0u] * inv_l; oa[k + 1u] = ap[k + 1u] * inv_l;
                        oa[k + 2u] = ap[k + 2u] * inv_l; oa[k + 3u] = ap[k + 3u] * inv_l;
                    }
                }
            }
        }
    } else if (mode == 17u) {
        // PF_GDN_WY_SOLVE:
        //  sub=0: build A[32][32], expG[32], M_X (BF16), Kt_W (BF16_NT) from GEMM1 [K;Q]@K^T
        //  sub=1: 4-worker col-striped forward-sub (I+A)Delta = beta*(V - expG*R) -> Del_W + Del_X
        //  sub=2: combine out_h = expG * Yprev + (M@Delta)
        //  sub=3: update S_f32 = expG_last * S_f32 + dS
        const uint32_t sub = m.w_ring_slots;
        const uint32_t wy = m.x_sub_stride;
        const auto *g_raw = (const float *)(wy + 0x9000u);
        auto *expG = (float *)(wy + 0x9080u);
        const auto *beta = (const float *)(wy + 0x9100u);
        auto *expG_last = (float *)(wy + 0x9180u);
        const auto *rs_l1 = (const float *)(wy + 0x1A000u);
        auto *a_mat = (float *)(wy + 0xD000u);
        if (sub == 0u) {
            const auto *g_out = (const float *)m.x_act_addr;
            const auto *kq_x = (const uint16_t *)(wy + 0x0000u);
            auto *m_x = (uint16_t *)(wy + 0xE000u);
            auto *kt_w = (uint16_t *)(wy + 0x11000u);
            const uint32_t M_sc = m.num_sub;
            const uint32_t R_sc = m.num_rows;
            const uint32_t row2 = 2u * R_sc;
            float G[32], eG[32], invEG[32];
            float gs = 0.0f;
            for (uint32_t i = 0u; i < M_sc; ++i) { gs += g_raw[i]; G[i] = gs; }
            const float g_end = G[M_sc - 1u];
            const bool use_ratio = (g_end > -60.0f);
            if (use_ratio) {
                for (uint32_t i = 0u; i < M_sc; ++i) {
                    const float ev = gl_rv::fast_expf(G[i]);
                    eG[i] = ev;
                    invEG[i] = gl_rv::fast_rcp(ev);
                }
            }
            const float eg_end = use_ratio ? eG[M_sc - 1u] : gl_rv::fast_expf(g_end);
            if (wid == 0u) *expG_last = eg_end;
            for (uint32_t i = wid; i < 32u; i += 4u) {
                if (i < M_sc) {
                    const float gi = G[i], bi = beta[i];
                    const float egi = use_ratio ? eG[i] : gl_rv::fast_expf(gi);
                    expG[i] = egi;
                    for (uint32_t j = 0u; j <= i; ++j) {
                        const float eg = use_ratio ? (egi * invEG[j]) : gl_rv::fast_expf(gi - G[j]);
                        const uint32_t j_st = j >> 4, j_c = j & 15u;
                        if (j < i) {
                            const float kk = g_out[(j_st * row2 + i) * 16u + j_c];
                            a_mat[i * 32u + j] = bi * eg * kk;
                        }
                        const float qk = g_out[(j_st * row2 + R_sc + i) * 16u + j_c];
                        m_x[(j_st * R_sc + i) * 16u + j_c] = w_fast_f32_to_bf16(eg * qk);
                    }
                    for (uint32_t j = i + 1u; j < 32u; ++j) {
                        m_x[((j >> 4) * R_sc + i) * 16u + (j & 15u)] = 0u;
                    }
                    const float sc_k = use_ratio ? (eg_end * invEG[i]) : gl_rv::fast_expf(g_end - gi);
                    const uint32_t kt = i >> 4, lr = i & 15u;
                    for (uint32_t kg = 0u; kg < 8u; ++kg) {
                        const uint16_t *kx = kq_x + (kg * row2 + i) * 16u;
                        uint16_t *dst = kt_w + (((kg * 2u + kt) * 16u) + lr) * 16u;
                        for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                            dst[c0 + 0u] = w_fast_f32_to_bf16(gl_rv::bf16_to_f32(kx[c0 + 0u]) * sc_k);
                            dst[c0 + 1u] = w_fast_f32_to_bf16(gl_rv::bf16_to_f32(kx[c0 + 1u]) * sc_k);
                            dst[c0 + 2u] = w_fast_f32_to_bf16(gl_rv::bf16_to_f32(kx[c0 + 2u]) * sc_k);
                            dst[c0 + 3u] = w_fast_f32_to_bf16(gl_rv::bf16_to_f32(kx[c0 + 3u]) * sc_k);
                        }
                    }
                } else {
                    if (i < R_sc) {
                        auto *m0 = (uint32_t *)(m_x + i * 16u);
                        auto *m1 = (uint32_t *)(m_x + (R_sc + i) * 16u);
                        for (uint32_t c0 = 0u; c0 < 8u; ++c0) { m0[c0] = 0u; m1[c0] = 0u; }
                    }
                    const uint32_t kt = i >> 4, lr = i & 15u;
                    for (uint32_t kg = 0u; kg < 8u; ++kg) {
                        auto *d32 = (uint32_t *)(kt_w + (((kg * 2u + kt) * 16u) + lr) * 16u);
                        for (uint32_t c0 = 0u; c0 < 8u; ++c0) d32[c0] = 0u;
                    }
                }
            }
        } else if (sub == 1u) {
            const auto *v_in = (const float *)m.x_act_addr;
            auto *del_w = (uint16_t *)(wy + 0xF000u);
            auto *del_x = (uint16_t *)(wy + 0x10000u);
            auto *delta = (float *)(wy + 0x13000u);
            const uint32_t vn = m.num_strips;
            const uint32_t M_sc = m.num_sub;
            const uint32_t R_sc = m.num_rows;
            const uint32_t r_base = m.vec_stride0;
            const uint32_t row2 = 2u * R_sc;
            const uint32_t v_pw = vn >> 2; // 12 or 8
            const uint32_t vc0 = wid * v_pw;
            for (uint32_t i = 0u; i < M_sc; ++i) {
                float acc[12];
                const float bi = beta[i], egi = expG[i];
                for (uint32_t lv = 0u; lv < v_pw; ++lv) {
                    const uint32_t vc = vc0 + lv, vs_s = vc >> 4, vi = vc & 15u;
                    const float vv = v_in[(vs_s * Q4_PF_SUB_N + r_base + i) * 16u + vi];
                    const float rv = rs_l1[(vs_s * row2 + i) * 16u + vi];
                    acc[lv] = bi * (vv - egi * rv);
                }
                const float *ai = a_mat + i * 32u;
                for (uint32_t j = 0u; j < i; ++j) {
                    const float aij = ai[j];
                    const float *dj = delta + j * 48u + vc0;
                    for (uint32_t lv = 0u; lv < v_pw; ++lv) acc[lv] -= aij * dj[lv];
                }
                float *di = delta + i * 48u + vc0;
                const uint32_t kt = i >> 4, lr = i & 15u;
                for (uint32_t lv = 0u; lv < v_pw; ++lv) {
                    const uint32_t vc = vc0 + lv, vs_s = vc >> 4, vi = vc & 15u;
                    const float dval = acc[lv];
                    di[lv] = dval;
                    const uint16_t db = w_fast_f32_to_bf16(dval);
                    del_w[(((vs_s * 2u + kt) * 16u) + lr) * 16u + vi] = db;
                    del_x[(kt * vn + vc) * 16u + lr] = db;
                }
            }
            for (uint32_t i = M_sc; i < 32u; ++i) {
                const uint32_t kt = i >> 4, lr = i & 15u;
                for (uint32_t lv = 0u; lv < v_pw; ++lv) {
                    const uint32_t vc = vc0 + lv, vs_s = vc >> 4, vi = vc & 15u;
                    del_w[(((vs_s * 2u + kt) * 16u) + lr) * 16u + vi] = 0u;
                    del_x[(kt * vn + vc) * 16u + lr] = 0u;
                }
            }
        } else if (sub == 2u) {
            const auto *md_l1 = (const float *)m.x_act_addr;
            auto *out_h = (float *)m.out_base_l1;
            const uint32_t vn = m.num_strips;
            const uint32_t M_sc = m.num_sub;
            const uint32_t R_sc = m.num_rows;
            const uint32_t row2 = 2u * R_sc;
            const uint32_t n_v_st = vn >> 4;
            for (uint32_t r = wid; r < M_sc; r += 4u) {
                const float eg = expG[r];
                for (uint32_t vs_s = 0u; vs_s < n_v_st; ++vs_s) {
                    const float *yp = rs_l1 + (vs_s * row2 + R_sc + r) * 16u;
                    const float *md = md_l1 + (vs_s * R_sc + r) * 16u;
                    float *od = out_h + r * vn + vs_s * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        od[k + 0u] = eg * yp[k + 0u] + md[k + 0u]; od[k + 1u] = eg * yp[k + 1u] + md[k + 1u];
                        od[k + 2u] = eg * yp[k + 2u] + md[k + 2u]; od[k + 3u] = eg * yp[k + 3u] + md[k + 3u];
                    }
                }
            }
        } else if (sub == 5u) {
            // FAST M_sc == 32: 4-worker parallel softplus/sigmoid + L1 barrier + 4-worker parallel expf/rcp/sc_k!
            const auto *ab = (const float *)m.vec_src0;
            const float nea = gl_rv::bits_f32(m.vec_src1);
            const float dtb = gl_rv::bits_f32(m.vec_out);
            const uint32_t vh = m.num_strips;
            const uint32_t r_base = m.vec_stride0;
            auto *g_w = (float *)(wy + 0x9000u);
            auto *b_w = (float *)(wy + 0x9100u);
            auto *sc_bc = (float *)(wy + 0x9200u); // [32][16] FP32
            auto *inv_eg = (float *)(wy + 0x9A00u); // [32] FP32 precomputed invEG!
            auto *wbar = (volatile uint32_t *)(wy + 0x91C0u);
            for (uint32_t i = wid; i < 32u; i += 4u) {
                const uint32_t gr = r_base + i;
                g_w[i] = nea * w_fast_softplus(ab[gr * 64u + vh] + dtb);
                b_w[i] = gl_rv::fast_sigmoid(ab[gr * 64u + 32u + vh]);
            }
            FENCE();
            wbar[wid] = 1u;
            FENCE();
            for (uint32_t w = 0u; w < 4u; ++w) { while (wbar[w] < 1u) { FENCE(); } }
            float G_loc[32];
            float gs = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) { gs += g_w[i]; G_loc[i] = gs; }
            const float g_end = G_loc[31];
            const bool use_ratio = (g_end > -60.0f);
            if (wid == 0u) *expG_last = gl_rv::fast_expf(g_end);
            for (uint32_t i = wid; i < 32u; i += 4u) {
                g_w[i] = G_loc[i]; // store cumulative G directly for sub=6!
                const float ev = gl_rv::fast_expf(G_loc[i]);
                expG[i] = ev;
                if (use_ratio) inv_eg[i] = gl_rv::fast_rcp(ev);
                const float sc = gl_rv::fast_expf(g_end - G_loc[i]);
                float *d = sc_bc + i * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) { d[k] = sc; d[k + 1u] = sc; d[k + 2u] = sc; d[k + 3u] = sc; }
            }
        } else if (sub == 6u) {
            // FUSED M_sc == 32: 2x16 block inversion! Build A00, A11, -A10 (BF16), M_X -> L1 barrier ->
            // 2 workers invert L00 (16x16), 2 workers invert L11 (16x16) (4.43x fewer FMAs, lc[16] in regs!) + rhs_w!
            const auto *g_out = (const float *)m.x_act_addr;
            const auto *v_in = (const float *)m.w_base_l1;
            auto *m_x = (uint16_t *)(wy + 0xE000u);
            auto *l_x = (uint16_t *)(wy + 0x13000u);   // [2 kt][32 rows][16] BF16
            auto *rhs_w = (uint16_t *)(wy + 0x14000u); // [n_v_st][2 kt][16][16] BF16_NT
            auto *neg_a10_x = (uint16_t *)(wy + 0xA000u); // [16][16] BF16 (-A10)
            auto *l00_w = (uint16_t *)(wy + 0xA200u);     // [16][16] BF16_NT (L00^-1)
            auto *l11_x = (uint16_t *)(wy + 0xA400u);     // [16][16] BF16 (L11^-1)
            const auto *G = (const float *)(wy + 0x9000u);
            const auto *inv_eg = (const float *)(wy + 0x9A00u);
            auto *wbar = (volatile uint32_t *)(wy + 0x91C0u);
            const uint32_t vn = m.num_strips;
            const uint32_t n_v_st = vn >> 4;
            const uint32_t r_base = m.vec_stride0;
            const bool use_ratio = (G[31] > -60.0f);
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t i_pair[2] = {p * 4u + wid, 31u - (p * 4u + wid)};
                for (uint32_t t = 0u; t < 2u; ++t) {
                    const uint32_t i = i_pair[t];
                    const float gi = G[i], bi = beta[i], egi = expG[i];
                    const float b_egi = bi * egi;
                    float *ai = a_mat + i * 32u;
                    const float *g0_a = g_out + i * 16u;
                    const float *g0_m = g_out + (32u + i) * 16u;
                    uint16_t *mx0 = m_x + i * 16u;
                    uint16_t *mx1 = m_x + (32u + i) * 16u;
                    if (i < 16u) {
                        for (uint32_t j = 0u; j < i; ++j) {
                            if (use_ratio) {
                                const float invj = inv_eg[j];
                                ai[j] = (b_egi * invj) * g0_a[j];
                                mx0[j] = w_fast_f32_to_bf16((egi * invj) * g0_m[j]);
                            } else {
                                const float dg = gi - G[j];
                                if (dg < -20.0f) {
                                    ai[j] = 0.0f;
                                    mx0[j] = 0u;
                                } else {
                                    const float eg = gl_rv::fast_expf(dg);
                                    ai[j] = bi * eg * g0_a[j];
                                    mx0[j] = w_fast_f32_to_bf16(eg * g0_m[j]);
                                }
                            }
                        }
                        mx0[i] = w_fast_f32_to_bf16(g0_m[i]);
                        for (uint32_t j = i + 1u; j < 16u; ++j) mx0[j] = 0u;
                        auto *mx1_u32 = (uint32_t *)mx1;
                        for (uint32_t k = 0u; k < 8u; ++k) mx1_u32[k] = 0u;
                    } else {
                        const uint32_t i1 = i - 16u;
                        uint16_t *na10 = neg_a10_x + i1 * 16u;
                        const float *g1_a = g_out + (64u + i) * 16u;
                        const float *g1_m = g_out + (96u + i) * 16u;
                        if (use_ratio) {
                            for (uint32_t j = 0u; j < 16u; ++j) {
                                const float invj = inv_eg[j];
                                na10[j] = w_fast_f32_to_bf16(-(b_egi * invj) * g0_a[j]);
                                mx0[j] = w_fast_f32_to_bf16((egi * invj) * g0_m[j]);
                            }
                            for (uint32_t j = 0u; j < i1; ++j) {
                                const float invj = inv_eg[16u + j];
                                ai[16u + j] = (b_egi * invj) * g1_a[j];
                                mx1[j] = w_fast_f32_to_bf16((egi * invj) * g1_m[j]);
                            }
                        } else {
                            for (uint32_t j = 0u; j < 16u; ++j) {
                                const float dg = gi - G[j];
                                if (dg < -20.0f) {
                                    na10[j] = 0u;
                                    mx0[j] = 0u;
                                } else {
                                    const float eg = gl_rv::fast_expf(dg);
                                    na10[j] = w_fast_f32_to_bf16(-bi * eg * g0_a[j]);
                                    mx0[j] = w_fast_f32_to_bf16(eg * g0_m[j]);
                                }
                            }
                            for (uint32_t j = 0u; j < i1; ++j) {
                                const float dg = gi - G[16u + j];
                                if (dg < -20.0f) {
                                    ai[16u + j] = 0.0f;
                                    mx1[j] = 0u;
                                } else {
                                    const float eg = gl_rv::fast_expf(dg);
                                    ai[16u + j] = bi * eg * g1_a[j];
                                    mx1[j] = w_fast_f32_to_bf16(eg * g1_m[j]);
                                }
                            }
                        }
                        mx1[i1] = w_fast_f32_to_bf16(g1_m[i1]);
                        for (uint32_t j = i1 + 1u; j < 16u; ++j) mx1[j] = 0u;
                    }
                }
            }
            FENCE();
            wbar[wid] = 1u;
            FENCE();
            for (uint32_t w = 0u; w < 4u; ++w) { while (wbar[w] < 1u) { FENCE(); } }
            const uint32_t blk = wid >> 1;      // 0 = L00 (workers 0,1), 1 = L11 (workers 2,3)
            const uint32_t w_sub = wid & 1u;    // 0 or 1 within block
            const float *a_blk = a_mat + blk * (16u * 32u + 16u);
            uint16_t *lx_blk = (blk == 0u) ? l_x : (l_x + 512u + 256u);
            uint16_t *aux_blk = (blk == 0u) ? l00_w : l11_x;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t c_pair[2] = {k * 4u + w_sub, k * 4u + 3u - w_sub};
                for (uint32_t t = 0u; t < 2u; ++t) {
                    const uint32_t c = c_pair[t];
                    float lc[16];
                    uint16_t *lx_col = lx_blk + c;
                    uint16_t *ax_col = aux_blk + c;
                    for (uint32_t i = 0u; i < c; ++i) {
                        lx_col[i * 16u] = 0u;
                        ax_col[i * 16u] = 0u;
                    }
                    lc[c] = 1.0f;
                    lx_col[c * 16u] = 0x3F80u;
                    ax_col[c * 16u] = 0x3F80u;
                    for (uint32_t i = c + 1u; i < 16u; ++i) {
                        const float *ai = a_blk + i * 32u;
                        float s0 = -ai[c], s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        uint32_t j = c + 1u;
                        for (; j + 3u < i; j += 4u) {
                            s0 -= ai[j + 0u] * lc[j + 0u];
                            s1 -= ai[j + 1u] * lc[j + 1u];
                            s2 -= ai[j + 2u] * lc[j + 2u];
                            s3 -= ai[j + 3u] * lc[j + 3u];
                        }
                        for (; j < i; ++j) s0 -= ai[j] * lc[j];
                        const float s = (s0 + s1) + (s2 + s3);
                        lc[i] = s;
                        const uint16_t sb = w_fast_f32_to_bf16(s);
                        lx_col[i * 16u] = sb;
                        ax_col[i * 16u] = sb;
                    }
                }
            }
            if (blk == 1u) {
                // Zero top-right 16x16 block of l_x (kt=1, rows 0..15)
                auto *tr_z = (uint32_t *)(l_x + 512u);
                for (uint32_t k = w_sub * 64u; k < (w_sub + 1u) * 64u; ++k) tr_z[k] = 0u;
            }
            for (uint32_t r = wid; r < 32u; r += 4u) {
                const float bi = beta[r], egi = expG[r];
                const uint32_t kt = r >> 4, lr = r & 15u;
                for (uint32_t vs_s = 0u; vs_s < n_v_st; ++vs_s) {
                    const float *vp = v_in + (vs_s * Q4_PF_SUB_N + r_base + r) * 16u;
                    const float *rp = rs_l1 + (vs_s * 64u + r) * 16u;
                    uint16_t *dp = rhs_w + (((vs_s * 2u + kt) * 16u) + lr) * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        dp[k + 0u] = w_fast_f32_to_bf16(bi * (vp[k + 0u] - egi * rp[k + 0u]));
                        dp[k + 1u] = w_fast_f32_to_bf16(bi * (vp[k + 1u] - egi * rp[k + 1u]));
                        dp[k + 2u] = w_fast_f32_to_bf16(bi * (vp[k + 2u] - egi * rp[k + 2u]));
                        dp[k + 3u] = w_fast_f32_to_bf16(bi * (vp[k + 3u] - egi * rp[k + 3u]));
                    }
                }
            }
        } else if (sub == 8u) {
            // FAST M_sc == 32: transpose del_w ([n_v_st][2 kt][16 lr][16 vi] BF16) -> del_x ([2 kt][vn][16 lr] BF16)
            const auto *del_w = (const uint16_t *)(wy + 0xF000u);
            auto *del_x = (uint16_t *)(wy + 0x10000u);
            const uint32_t vn = m.num_strips;
            for (uint32_t vc = wid; vc < vn; vc += 4u) {
                const uint32_t vs_s = vc >> 4, vi = vc & 15u;
                for (uint32_t kt = 0u; kt < 2u; ++kt) {
                    uint16_t *dx = del_x + (kt * vn + vc) * 16u;
                    const uint16_t *dw = del_w + ((vs_s * 2u + kt) * 16u) * 16u + vi;
                    for (uint32_t lr = 0u; lr < 16u; lr += 4u) {
                        dx[lr + 0u] = dw[(lr + 0u) * 16u]; dx[lr + 1u] = dw[(lr + 1u) * 16u];
                        dx[lr + 2u] = dw[(lr + 2u) * 16u]; dx[lr + 3u] = dw[(lr + 3u) * 16u];
                    }
                }
            }
        } else if (sub == 4u) {
            // S_f32 layout transpose ONCE per N tokens: dir=0 (decode->tile) or dir=1 (tile->decode)!
            const auto *src = (const uint32_t *)m.x_act_addr;
            auto *dst = (uint32_t *)m.out_base_l1;
            const uint32_t n_vb = m.num_strips;
            const uint32_t dir = m.vec_stride1;
            for (uint32_t vb = wid; vb < n_vb; vb += 4u) {
                const uint32_t vs_st = vb >> 2, sub_vb = vb & 3u;
                for (uint32_t kg = 0u; kg < 8u; ++kg) {
                    for (uint32_t rw = 0u; rw < 4u; ++rw) {
                        const uint32_t dec_o = ((vb * 8u + kg) * 4u + rw) * 16u;
                        const uint32_t til_o = (((vs_st * 8u + kg) * 16u) + sub_vb * 4u + rw) * 16u;
                        const uint32_t *s = src + (dir ? til_o : dec_o);
                        uint32_t *d = dst + (dir ? dec_o : til_o);
                        for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                            d[c0 + 0u] = s[c0 + 0u]; d[c0 + 1u] = s[c0 + 1u];
                            d[c0 + 2u] = s[c0 + 2u]; d[c0 + 3u] = s[c0 + 3u];
                        }
                    }
                }
            }
        }
    } else if (mode == 18u) {
        // PF_RTR_SH_GATE: wid = r phase (0..3) -> partial dot product for rows r0..r1!
        const uint32_t x_base = m.x_act_addr;
        const auto *sgw = (const float *)m.w_base_l1;
        auto *sgo = (float *)m.out_base_l1;
        const uint32_t bank = m.w_ring_slots;
        const uint32_t x_tile_b = m.w_ring_stride;
        const uint32_t r0 = m.num_strips;
        const uint32_t r1 = m.num_sub;
        for (uint32_t r = r0 + wid; r < r1; r += 4u) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint32_t ls = 0u; ls < Q4_DIM_SPB; ++ls) {
                const uint32_t t = ls * 8u + bank;
                const auto *xt = (const uint16_t *)(x_base + t * x_tile_b + r * 32u);
                const float *wt = sgw + ls * 16u;
                for (uint32_t k = 0u; k < 16u; k += 2u) {
                    acc0 += gl_rv::bf16_to_f32(xt[k]) * wt[k];
                    acc1 += gl_rv::bf16_to_f32(xt[k + 1u]) * wt[k + 1u];
                }
            }
            sgo[(r - r0) * 4u + 0u] = acc0 + acc1;
            sgo[(r - r0) * 4u + 1u] = 0.0f;
            sgo[(r - r0) * 4u + 2u] = 0.0f;
            sgo[(r - r0) * 4u + 3u] = 0.0f;
        }
    } else if (mode == 19u) {
        // PF_MOE_DN_ACC: 4-strip (1 strip/worker), 2-strip (2 workers/strip), or 1-strip (4 workers/strip)!
        const auto *dout = (const float *)m.x_act_addr;
        auto *moe_acc = (float *)m.out_base_l1;
        const auto *tok_p = (const uint16_t *)m.vec_src0;
        const auto *wt_p = (const uint16_t *)m.vec_src1;
        const uint32_t tk_m = m.num_sub;
        const uint32_t R_e = m.num_rows;
        const uint32_t N = m.num_strips;
        const uint32_t nst = m.w_ring_slots;
        const uint32_t si = (nst == 1u) ? 0u : ((nst == 2u) ? (wid >> 1) : wid);
        const uint32_t r0 = (nst == 1u) ? wid : ((nst == 2u) ? (wid & 1u) : 0u);
        const uint32_t r_step = (nst == 1u) ? 4u : ((nst == 2u) ? 2u : 1u);
        const float *dout_i = dout + si * R_e * 16u;
        float *acc_i = moe_acc + si * N * 16u;
        for (uint32_t r = r0; r < tk_m; r += r_step) {
            const uint32_t tok_id = tok_p[r];
            const float wt = gl_rv::bits_f32(uint32_t(wt_p[r]) << 16);
            float *dst = acc_i + tok_id * 16u;
            const float *src = dout_i + r * 16u;
            for (uint32_t k = 0u; k < 16u; k += 4u) {
                dst[k + 0u] += wt * src[k + 0u]; dst[k + 1u] += wt * src[k + 1u];
                dst[k + 2u] += wt * src[k + 2u]; dst[k + 3u] += wt * src[k + 3u];
            }
        }
    } else if (mode == 20u) {
        // PF_ZERO_U32: 4-way split zero fill of num_strips uint32_t words at out_base_l1
        auto *dst = (uint32_t *)m.out_base_l1;
        const uint32_t nw = m.num_strips;
        const uint32_t q = (nw >> 2) & ~3u;
        const uint32_t i0 = wid * q;
        const uint32_t i1 = (wid == 3u) ? nw : (i0 + q);
        for (uint32_t i = i0; i < i1; ++i) dst[i] = 0u;
    } else if (mode == 21u) {
        // PF_MOE_BUILD_IDX: 4-worker -O2 parallel deterministic Q4PfExpIndex build!
        const uint32_t rbuf_base = m.x_act_addr; // N * 64 B (Q4PfRoute: exp_id[8] @+0, exp_w[8] @+16)
        const uint32_t scr = m.w_base_l1;        // wbar[4] @+0, cnt_w[4][256] @+16, off_w[4][256] @+2064
        auto *idx_cnt = (uint16_t *)m.out_base_l1;
        auto *idx_off = (uint16_t *)(m.out_base_l1 + Q4_NUM_EXPERTS * 2u);
        auto *idx_tok = (uint16_t *)m.vec_src0;
        auto *idx_wt  = (uint16_t *)m.vec_src1;
        const uint32_t N = m.num_strips;
        auto *wbar = (volatile uint32_t *)scr;
        auto *cnt_all = (uint16_t *)(scr + 16u);
        auto *off_all = (uint16_t *)(scr + 16u + 4u * Q4_NUM_EXPERTS * 2u);
        uint16_t *my_cnt = cnt_all + wid * Q4_NUM_EXPERTS;
        for (uint32_t e = 0u; e < Q4_NUM_EXPERTS; ++e) my_cnt[e] = 0u;
        const uint32_t i0 = (wid * N) >> 2;
        const uint32_t i1 = ((wid + 1u) * N) >> 2;
        for (uint32_t i = i0; i < i1; ++i) {
            const auto *eid = (const uint16_t *)(rbuf_base + i * 64u);
            for (uint32_t k = 0u; k < Q4_TOP_K; ++k) ++my_cnt[eid[k]];
        }
        FENCE();
        wbar[wid] = 1u;
        FENCE();
        for (uint32_t w = 0u; w < 4u; ++w) { while (wbar[w] < 1u) { FENCE(); } }
        if (wid == 0u) {
            uint16_t cur = 0u;
            for (uint32_t e = 0u; e < Q4_NUM_EXPERTS; ++e) {
                const uint16_t c0 = cnt_all[0u * Q4_NUM_EXPERTS + e];
                const uint16_t c1 = cnt_all[1u * Q4_NUM_EXPERTS + e];
                const uint16_t c2 = cnt_all[2u * Q4_NUM_EXPERTS + e];
                const uint16_t c3 = cnt_all[3u * Q4_NUM_EXPERTS + e];
                idx_off[e] = cur;
                off_all[0u * Q4_NUM_EXPERTS + e] = cur;
                off_all[1u * Q4_NUM_EXPERTS + e] = uint16_t(cur + c0);
                off_all[2u * Q4_NUM_EXPERTS + e] = uint16_t(cur + c0 + c1);
                off_all[3u * Q4_NUM_EXPERTS + e] = uint16_t(cur + c0 + c1 + c2);
                const uint16_t tot = uint16_t(c0 + c1 + c2 + c3);
                idx_cnt[e] = tot;
                cur = uint16_t(cur + tot);
            }
            FENCE();
        }
        wbar[wid] = 2u;
        FENCE();
        while (wbar[0] < 2u) { FENCE(); }
        uint16_t *my_off = off_all + wid * Q4_NUM_EXPERTS;
        for (uint32_t i = i0; i < i1; ++i) {
            const auto *eid = (const uint16_t *)(rbuf_base + i * 64u);
            const auto *ewt = (const float *)(rbuf_base + i * 64u + 16u);
            for (uint32_t k = 0u; k < Q4_TOP_K; ++k) {
                const uint32_t p = my_off[eid[k]]++;
                idx_tok[p] = uint16_t(i);
                idx_wt[p] = w_fast_f32_to_bf16(ewt[k]);
            }
        }
    } else if (mode == 22u) {
        // DEC_HC_4W: 4-worker -O2 parallel decode/verify HC (sub=0: ss, sub=1: norm+pack, sub=2: mix+pack)
        const uint32_t sub = m.w_ring_slots;
        const uint32_t ds_n = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t num_rows = m.num_rows;
        if (sub == 0u) {
            // wid = st (0..3)
            const auto *x_hc = (const float *)m.x_act_addr;
            auto *tx_ss = (float *)m.out_base_l1;
            const uint32_t st = wid;
            for (uint32_t r = 0u; r < M; ++r) {
                float acc = 0.0f;
                for (uint32_t i = 0u; i < ds_n; ++i) {
                    const float *xp = x_hc + ((i * 4u + st) * num_rows + r) * 16u;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        s0 += xp[k] * xp[k];
                        s1 += xp[k + 1u] * xp[k + 1u];
                        s2 += xp[k + 2u] * xp[k + 2u];
                        s3 += xp[k + 3u] * xp[k + 3u];
                    }
                    acc += (s0 + s1) + (s2 + s3);
                }
                tx_ss[r * 4u + st] = acc;
            }
        } else if (sub == 1u) {
            // wid = st (0..3)
            const auto *x_hc = (const float *)m.x_act_addr;
            const auto *nw_all = (const float *)m.w_base_l1;
            const auto *ir = (const float *)m.vec_src0;
            auto *hn_f32 = (float *)m.out_base_l1;
            auto *bf16_tx = (uint16_t *)m.vec_out;
            const uint32_t x_tile_h = m.w_ring_stride >> 1;
            const uint32_t st = wid;
            for (uint32_t i = 0u; i < ds_n; ++i) {
                const uint32_t idx = i * 4u + st;
                const float *nw = nw_all + idx * 16u;
                uint16_t *txp = bf16_tx + idx * x_tile_h;
                float w_reg[16];
                for (uint32_t k = 0u; k < 16u; ++k) w_reg[k] = nw[k];
                for (uint32_t r = 0u; r < M; ++r) {
                    const float *xp = x_hc + (idx * num_rows + r) * 16u;
                    float *hp = hn_f32 + (idx * num_rows + r) * 16u;
                    const float inv = ir[r * 4u + st];
                    uint16_t *tr = txp + r * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        const float v0 = xp[k + 0u] * inv * w_reg[k + 0u];
                        const float v1 = xp[k + 1u] * inv * w_reg[k + 1u];
                        const float v2 = xp[k + 2u] * inv * w_reg[k + 2u];
                        const float v3 = xp[k + 3u] * inv * w_reg[k + 3u];
                        hp[k + 0u] = v0; hp[k + 1u] = v1; hp[k + 2u] = v2; hp[k + 3u] = v3;
                        tr[k + 0u] = w_fast_f32_to_bf16(v0);
                        tr[k + 1u] = w_fast_f32_to_bf16(v1);
                        tr[k + 2u] = w_fast_f32_to_bf16(v2);
                        tr[k + 3u] = w_fast_f32_to_bf16(v3);
                    }
                }
                for (uint32_t r = M; r < num_rows; ++r) {
                    auto *tr32 = (uint32_t *)(txp + r * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) tr32[k] = 0u;
                }
            }
        } else {
            // sub == 2u: mix+pack across rows r = wid, wid+4, ...
            const auto *u_base = (const float *)m.x_act_addr;
            const auto *hn_base = (const float *)m.w_base_l1;
            auto *txp = (uint16_t *)m.out_base_l1;
            for (uint32_t r = wid; r < num_rows; r += 4u) {
                uint16_t *tr = txp + r * 16u;
                if (r < M) {
                    const float *u0 = u_base + (0u * num_rows + r) * 16u;
                    const float *u1 = u_base + (1u * num_rows + r) * 16u;
                    const float *u2 = u_base + (2u * num_rows + r) * 16u;
                    const float *u3 = u_base + (3u * num_rows + r) * 16u;
                    const float *h0 = hn_base + (0u * num_rows + r) * 16u;
                    const float *h1 = hn_base + (1u * num_rows + r) * 16u;
                    const float *h2 = hn_base + (2u * num_rows + r) * 16u;
                    const float *h3 = hn_base + (3u * num_rows + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        const float s0 = (u0[k + 0u] * h0[k + 0u] + u1[k + 0u] * h1[k + 0u]) + (u2[k + 0u] * h2[k + 0u] + u3[k + 0u] * h3[k + 0u]);
                        const float s1 = (u0[k + 1u] * h0[k + 1u] + u1[k + 1u] * h1[k + 1u]) + (u2[k + 1u] * h2[k + 1u] + u3[k + 1u] * h3[k + 1u]);
                        const float s2 = (u0[k + 2u] * h0[k + 2u] + u1[k + 2u] * h1[k + 2u]) + (u2[k + 2u] * h2[k + 2u] + u3[k + 2u] * h3[k + 2u]);
                        const float s3 = (u0[k + 3u] * h0[k + 3u] + u1[k + 3u] * h1[k + 3u]) + (u2[k + 3u] * h2[k + 3u] + u3[k + 3u] * h3[k + 3u]);
                        tr[k + 0u] = w_fast_f32_to_bf16(0.25f * s0);
                        tr[k + 1u] = w_fast_f32_to_bf16(0.25f * s1);
                        tr[k + 2u] = w_fast_f32_to_bf16(0.25f * s2);
                        tr[k + 3u] = w_fast_f32_to_bf16(0.25f * s3);
                    }
                } else {
                    auto *tr32 = (uint32_t *)tr;
                    for (uint32_t k = 0u; k < 8u; ++k) tr32[k] = 0u;
                }
            }
        }
    } else if (mode == 23u) {
        // DF_TOP16_SCAN: 4-worker -O2 parallel top-16 scan over [n_strips][R][16] FP32 for dr = wid, wid+4!
        const auto *lo = (const float *)m.x_act_addr;
        auto *top16 = (Q4Top16Entry *)m.out_base_l1;
        auto *min_v = (float *)m.vec_src0;
        auto *min_i = (uint32_t *)m.vec_src1;
        const uint32_t s_start = m.w_ring_slots;
        const uint32_t n_st = m.num_strips;
        const uint32_t bank = m.w_ring_stride;
        const uint32_t m_rows = m.num_sub;
        const uint32_t R = m.num_rows;
        for (uint32_t dr = wid; dr + 1u < m_rows; dr += 4u) {
            const uint32_t r = dr + 1u;
            Q4Top16Entry *rt = top16 + dr * Q4_DF_TOP_K;
            float mv = min_v[dr];
            uint32_t mi = min_i[dr];
            for (uint32_t i = 0u; i < n_st; ++i) {
                const uint32_t tok_base = ((s_start + i) * 8u + bank) * 16u;
                const float *rp = lo + (i * R + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float v = rp[k];
                    if (v > mv) {
                        rt[mi].id = tok_base + k;
                        rt[mi].val = v;
                        mv = rt[0].val;
                        mi = 0u;
                        for (uint32_t j = 1u; j < Q4_DF_TOP_K; ++j) {
                            if (rt[j].val < mv) { mv = rt[j].val; mi = j; }
                        }
                    }
                }
            }
            min_v[dr] = mv;
            min_i[dr] = mi;
        }
    }
    FENCE();
}

} // namespace

extern "C" [[gnu::optimize("Os")]] void worker_5r_main() {
    disable_dcache_and_sg();
#if Q4_WORKER_RISC != Q4_RISC_NCRISC
    volatile Q4Mailbox &m = mb();
    while (m.heartbeat[Q4_WORKER_RISC - 1u] == 0u) {
        FENCE();
    }
    thread_setup();
#else
    volatile Q4Mailbox &m = mb();
#endif
    m.heartbeat[Q4_WORKER_RISC] = 1u;
    FENCE();

    uint32_t seen = 0u;
#if Q4_WORKER_RISC == Q4_RISC_TRISC0
    bool mvmul_ready = false;
#elif Q4_WORKER_RISC == Q4_RISC_TRISC1
    uint32_t last_rep_key = 0xFFFFFFFFu;
#endif
    for (;;) {
        const uint32_t g = m.go;
        if (g == seen) {
            FENCE();
            continue;
        }
        seen = g;
        const uint32_t cmd = m.cmd;
        if (cmd == Q4_WCMD_STOP) {
            m.done[Q4_WORKER_RISC] = seen;
            FENCE();
            for (;;) {
                FENCE();
            }
        }
#if Q4_WORKER_RISC == Q4_RISC_TRISC0
        if (cmd == Q4_WCMD_MVMUL) {
            run_mvmul_trisc0(mvmul_ready);
        } else if (cmd == Q4_WCMD_MVMUL_MT) {
            mvmul_ready = false;
            run_mvmul_mt_trisc0();
        } else if (cmd == Q4_WCMD_GDN_SFPU) {
            mvmul_ready = false;
            run_gdn_sfpu_trisc0();
        } else if (cmd == Q4_WCMD_HC_MIX) {
            mvmul_ready = false;
            run_hc_mix_trisc0();
        } else if (cmd == Q4_WCMD_PF_HELPER) {
            run_pf_helper();
        }
#elif Q4_WORKER_RISC == Q4_RISC_TRISC1
        if (cmd == Q4_WCMD_MVMUL) {
            run_mvmul_trisc1(last_rep_key);
        } else if (cmd == Q4_WCMD_MVMUL_MT) {
            last_rep_key = 0xFFFFFFFFu;
            run_mvmul_mt_trisc1();
        } else if (cmd == Q4_WCMD_GDN_SFPU) {
            run_gdn_sfpu_trisc1();
        } else if (cmd == Q4_WCMD_HC_MIX) {
            last_rep_key = 0xFFFFFFFFu;
            run_hc_mix_trisc1();
        } else if (cmd == Q4_WCMD_PF_HELPER) {
            run_pf_helper();
        }
#elif Q4_WORKER_RISC == Q4_RISC_TRISC2
        if (cmd == Q4_WCMD_MVMUL) {
            run_mvmul_trisc2();
        } else if (cmd == Q4_WCMD_MVMUL_MT) {
            run_mvmul_mt_trisc2();
        } else if (cmd == Q4_WCMD_GDN_SFPU) {
            run_gdn_sfpu_trisc2();
        } else if (cmd == Q4_WCMD_HC_MIX) {
            run_hc_mix_trisc2();
        } else if (cmd == Q4_WCMD_PF_HELPER) {
            run_pf_helper();
        }
#else
        if (cmd == Q4_WCMD_PF_HELPER) {
            run_pf_helper();
        }
#endif
        m.done[Q4_WORKER_RISC] = seen;
        FENCE();
    }
}
