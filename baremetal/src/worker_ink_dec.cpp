// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 4-RISC Tensix worker firmware for Inkling-2-Mini 1-chip bare-metal engine (NCRISC + TRISC0/1/2).
// Compiled 4 times with -DINK_WORKER_RISC={1,2,3,4}. Zero .bss globals (worker_5r.ld).
// Supports INK_WCMD_MVMUL (num_rows = 1 or 8; BFP8/BFP4/BFP4_NT/BF16_T) and INK_WCMD_MVMUL_MT (8..64 rows).

#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "ink_dec_common.h"
#include "ink_cpu_par.h"
#if INK_WORKER_RISC == INK_RISC_NCRISC
#include "gl_math_rv.h"
#endif

#ifndef INK_WORKER_RISC
#error "INK_WORKER_RISC must be defined (1..4)"
#endif

namespace {

static inline volatile InkMailbox &mb() {
    return *(volatile InkMailbox *)INK_MB_ADDR;
}

#if INK_WORKER_RISC == INK_RISC_NCRISC
static inline uint16_t nc_f32_to_bf16(float x) {
    const uint32_t u = gl_rv::f32_bits(x);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static inline float nc_fast_tanhf(float x) {
    if (x >= 5.0f) return 1.0f;
    if (x <= -5.0f) return -1.0f;
    const float x2 = x * x;
    if (x2 <= 12.25f) {
        const float num = x * (945.0f + x2 * (105.0f + x2));
        const float den = 945.0f + x2 * (420.0f + 15.0f * x2);
        return num * gl_rv::fast_rcp(den);
    }
    const float e2x = gl_rv::fast_expf(2.0f * x);
    return (e2x - 1.0f) * gl_rv::fast_rcp(e2x + 1.0f);
}
#endif

static inline void disable_dcache_and_sg() {
    __asm__ volatile("csrrsi x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw\n\t"
                     "li t1, 0x40008\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw"
                     ::: "t1", "memory");
}

#if INK_WORKER_RISC != INK_RISC_NCRISC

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

#if INK_WORKER_RISC == INK_RISC_TRISC1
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
#if INK_WORKER_RISC == INK_RISC_TRISC0
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
#elif INK_WORKER_RISC == INK_RISC_TRISC1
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
#elif INK_WORKER_RISC == INK_RISC_TRISC2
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

#if INK_WORKER_RISC == INK_RISC_TRISC0

static void run_mvmul_trisc0(bool &mvmul_ready) {
    volatile InkMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t num_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    const uint32_t x_sub_stride = m.x_sub_stride;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t tile_bytes =
        (m.wfmt == INK_WFMT_BFP4 || m.wfmt == INK_WFMT_BFP4_NT) ? 144u
        : (m.wfmt == INK_WFMT_BF16_T || m.wfmt == INK_WFMT_BF16_NT) ? 512u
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
        tensix_instruction(TT_OP_SEMINIT(15u, 2u, INK_SEM_EMPTY));
        tensix_instruction(TT_OP_SEMINIT(15u, 0u, INK_SEM_FILLED));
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
                TTI_NOP; TTI_NOP; TTI_NOP;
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
                    TTI_NOP; TTI_NOP; TTI_NOP;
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

[[gnu::noinline, gnu::optimize("O3")]] static void run_mvmul_mt_trisc0() {
    volatile InkMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const bool use_xblk = (m.vec_mode == 3u);
    const uint32_t blk_sz = use_xblk ? m.num_rows : 4u;
    const uint32_t n_blks = (blk_sz == 1u) ? total : ((blk_sz == 2u) ? (total >> 1) : ((total + 3u) >> 2));
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t rg = m.num_sub; // 1..8 (8..64 rows)
    const uint32_t rg_stride = (m.x_sub_stride > 0u) ? m.x_sub_stride : rg;
    const uint32_t x_base = m.x_act_addr;
    const uint32_t x_base2 = use_xblk ? 0u : m.vec_src0;
    const auto *x_blk_list = use_xblk ? (const uint32_t *)m.vec_src0 : nullptr;
    const uint32_t x_pass_n = use_xblk ? 1u : ((m.x_pass_n > 0u) ? m.x_pass_n : ((x_base2 != 0u) ? 2u : 1u));
    uint32_t xp_addrs[4] = {x_base, x_base2, 0u, 0u};
    if (!use_xblk && m.x_pass_n > 0u) {
        for (uint32_t i = 0u; i < x_pass_n; ++i) xp_addrs[i] = m.x_pass_addrs[i];
    }
    const uint32_t w_base = m.w_base_l1;
    const uint32_t ring_slots = m.w_ring_slots;
    const uint32_t ring_stride = m.w_ring_stride;

    const bool is_bf16 = (m.wfmt == INK_WFMT_BF16_T || m.wfmt == INK_WFMT_BF16_NT);
    const uint32_t tile_bytes =
        (m.wfmt == INK_WFMT_BFP4 || m.wfmt == INK_WFMT_BFP4_NT) ? 144u
        : is_bf16 ? 512u
        : 272u;
    const uint32_t x_tile_bytes = rg_stride * 256u;

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, rg * 128u - 1u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, INK_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, INK_SEM_FILLED));
    tensix_instruction(TT_OP_SETDMAREG(0u, 0u, 0u, 4u));
    tensix_instruction(TT_OP_SETDMAREG(0u, 0u, 0u, 5u));
    wrcfg_reg(56u, is_bf16 ? 0x00200000u : 0x00100000u);
    if (k_tiles <= 128u) {
        wrcfg_reg(65u, (k_tiles << 16) | 16u);
    }
    wrcfg_reg(112u, ((rg_stride * 128u) << 16) | 0x10u | uint32_t(DataFormat::BF16));
    wrcfg_reg(113u, 0x08u);
    set_base_pipelined(L1Base::Unpack1, x_base);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    uint32_t w_slot = 0u;
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t s_base = nb * blk_sz;
        const uint32_t s_end = (s_base + blk_sz < total) ? (s_base + blk_sz) : total;
        const uint32_t js = s_end - s_base;
        while (m.w_ready < s_end) {
            FENCE();
        }
        uint32_t w_addrs[4];
        for (uint32_t s = 0u; s < js; ++s) {
            const uint32_t sl = w_slot;
            if (++w_slot == ring_slots) w_slot = 0u;
            w_addrs[s] = w_base + sl * ring_stride;
        }
        for (uint32_t xp = 0u; xp < x_pass_n; ++xp) {
            const uint32_t x_cur_base = use_xblk ? x_blk_list[nb] : xp_addrs[xp];
            for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
                const uint32_t rem_k = k_tiles - first_t;
                const uint32_t ct = (rem_k < 128u) ? rem_k : 128u;
                TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
                if (k_tiles > 128u) {
                    wrcfg_reg(65u, (ct << 16) | 16u);
                    set_base_pipelined(L1Base::Unpack1, x_cur_base + first_t * x_tile_bytes);
                } else if (x_pass_n > 1u || use_xblk) {
                    set_base_pipelined(L1Base::Unpack1, x_cur_base);
                }
                const uint32_t w_off = first_t * tile_bytes;
                for (uint32_t s = 0u; s < js; ++s) {
                    const uint32_t b = (w_addrs[s] + w_off) / 16u - 1u;
                    const uint32_t r16 = (8u + s) * 2u;
                    tensix_instruction(TT_OP_SETDMAREG(0u, b & 0xFFFFu, 0u, r16));
                    tensix_instruction(TT_OP_SETDMAREG(0u, b >> 16, 0u, r16 + 1u));
                }
                if (k_tiles > 128u || x_pass_n > 1u || use_xblk) {
                    TTI_NOP; TTI_NOP; TTI_NOP;
                }
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
                TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 2u);
                if (js == 1u) {
                    TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_SETADC(1u, 1u, 1u, 0u);
                    TTI_NOP; TTI_NOP; TTI_NOP;
                    for (uint32_t k = 0u; k < ct; ++k) {
                        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
                        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
                    }
                } else if (js == 2u) {
                    TTI_WRCFG(8u, 0u, uint32_t(L1Base::Unpack0));
                    TTI_WRCFG(9u, 0u, uint32_t(L1Base::Unpack0) + 1u);
                    TTI_NOP; TTI_NOP; TTI_NOP;
                    for (uint32_t k = 0u; k < ct; ++k) {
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
                    for (uint32_t k = 0u; k < ct; ++k) {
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
                    for (uint32_t k = 0u; k < ct; ++k) {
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
                        TTI_NOP; TTI_NOP;
                        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SETADC(1u, 1u, 1u, 48u);
                        TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
                    }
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
    TTI_NOP; TTI_NOP; TTI_NOP;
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
        TTI_NOP; TTI_NOP; TTI_NOP;
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, nb * 64u - 1u));
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, (dst_row + b0 * 4u) * 4u));
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_sfpu_trisc0() {
    volatile InkMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, INK_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, INK_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, INK_SEM_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, INK_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    unpack0_cfg_f32_direct();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    if (mode == INK_SFPU_SWIGLU) {
        // n_blk = blocks per gate/up strip (rg*2 = 2..8); n_sub = epn pairs (1..9).
        // Chunk pairs so total blocks per chunk <= 64 (g in Dst[0..255], u in Dst[256..511]).
        const uint32_t max_p = 64u / n_blk;
        const uint32_t strip_b = n_blk * 256u;
        for (uint32_t p0 = 0u; p0 < n_sub; p0 += max_p) {
            if (p0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
            }
            const uint32_t np = (n_sub - p0 > max_p) ? max_p : (n_sub - p0);
            for (uint32_t j = 0u; j < np; ++j) {
                const uint32_t pair = p0 + j;
                unpack0_f32_to_dst(m.x_act_addr + (pair * 2u + 0u) * strip_b, n_blk, j * n_blk * 4u);
                unpack0_f32_to_dst(m.x_act_addr + (pair * 2u + 1u) * strip_b, n_blk, 256u + j * n_blk * 4u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
        }
    } else if (mode == INK_SFPU_TANH_INPLACE || mode == INK_SFPU_SIGMOID_INP) {
        // n_blk = total FP32 blocks (256 B each), chunked by 128 blocks = 512 Dst rows.
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            if (b0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
            }
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            unpack0_f32_to_dst(m.x_act_addr + b0 * 256u, nb, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
        }
    } else if (mode == INK_SFPU_FA2_SOFTMAX) {
        // n_blk = R_sc (8, 16, 32, or 64); n_sub = ns_k (1..4 for R_sc>=16, 1..16 for R_sc==8).
        const uint32_t R_sc = n_blk;
        const uint32_t ks_dst_stride = (R_sc == 8u) ? 4u : ((R_sc == 16u) ? 16u : 32u);
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            if (r0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
            }
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = (R_sc == 8u) ? 1u : (nh >> 2);
            for (uint32_t ks = 0u; ks < n_sub; ++ks) {
                unpack0_f32_to_dst(m.x_act_addr + (ks * R_sc + r0) * 64u, nb_h, ks * ks_dst_stride);
            }
            unpack0_f32_to_dst(m.w_base_l1 + 0x0000u + r0 * 64u, nb_h, 384u); // m_bcast
            unpack0_f32_to_dst(m.w_base_l1 + 0x1000u + r0 * 64u, nb_h, 320u); // l_bcast
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
        }
    } else if (mode == INK_SFPU_FA2_OACC) {
        // n_blk = R_sc >> 2 (4 for R_sc=16, 8 for R_sc=32, 16 for R_sc=64); n_sub = 8 strips.
        const uint32_t st_per_ch = (n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u);
        const uint32_t sb = n_blk * 256u;
        unpack0_f32_to_dst(m.w_base_l1, n_blk, 384u); // a_bcast once!
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            if (ds > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
            }
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            unpack0_f32_to_dst(m.out_base_l1 + ds * sb, nc * n_blk, 0u);
            unpack0_f32_to_dst(m.x_act_addr + ds * sb, nc * n_blk, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
        }
    } else if (mode == INK_SFPU_SUMSQ) {
        // n_blk = dsn (arbitrary: 1, 2, 8, 18); x_act_addr = in0[dsn][64][16]; w_base_l1 = opt in1[dsn][64][16].
        for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
            if (s0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
            }
            const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
            const uint32_t nb = cs * 16u;
            unpack0_f32_to_dst(m.x_act_addr + s0 * 4096u, nb, 0u);
            if (m.w_base_l1 != 0u) unpack0_f32_to_dst(m.w_base_l1 + s0 * 4096u, nb, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
        }
    } else if (mode == INK_SFPU_SCALE_OUT) {
        // n_blk = dsn (arbitrary); x_act_addr = in[dsn][64][16]; w_base_l1 = inv_bcast[64][16]; vec_src0 = opt nw_bcast[dsn][4][16].
        unpack0_f32_to_dst(m.w_base_l1, 16u, 128u);
        for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
            if (s0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
            }
            const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
            unpack0_f32_to_dst(m.x_act_addr + s0 * 4096u, cs * 16u, 0u);
            if (m.vec_src0 != 0u) unpack0_f32_to_dst(m.vec_src0 + s0 * 256u, cs, 192u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
        }
    } else if (mode == INK_SFPU_MSGGATE_APPLY) {
        // n_blk = dsn (arbitrary, stride 16384 B per 2-strip [fg, gn] group); out_base_l1 = x; w_base_l1 = m_vec.
        for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
            if (s0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
            }
            const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
            const uint32_t nb = cs * 16u;
            const uint32_t fg_base = m.x_act_addr + (s0 >> 1) * 16384u;
            unpack0_f32_to_dst(fg_base, nb, 0u);
            unpack0_f32_to_dst(fg_base + nb * 256u, nb, 128u);
            unpack0_f32_to_dst(m.out_base_l1 + s0 * 4096u, nb, 256u);
            unpack0_f32_to_dst(m.w_base_l1 + s0 * 4096u, nb, 384u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
        }
    } else if (mode == INK_SFPU_ADD_OUT) {
        // n_blk <= 64 blocks: a @ x_act_addr, b @ w_base_l1.
        unpack0_f32_to_dst(m.x_act_addr, n_blk, 0u);
        unpack0_f32_to_dst(m.w_base_l1, n_blk, 256u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
    } else if (mode == INK_SFPU_SCONV4) {
        // n_blk = dsn (1 or 2); x_act_addr = x_ext[dsn][67][16]; w_base_l1 = taps_bcast[dsn][4][4][16]; vec_src0 = opt resid.
        for (uint32_t s = 0u; s < n_blk; ++s) {
            if (s > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
            }
            const uint32_t xb = m.x_act_addr + s * (67u * 64u);
            unpack0_f32_to_dst(xb + 3u * 64u, 16u, 0u);
            unpack0_f32_to_dst(xb + 2u * 64u, 16u, 64u);
            unpack0_f32_to_dst(xb + 1u * 64u, 16u, 128u);
            unpack0_f32_to_dst(xb + 0u * 64u, 16u, 192u);
            unpack0_f32_to_dst(m.w_base_l1 + s * 1024u, 4u, 256u);
            if (m.vec_src0 != 0u) unpack0_f32_to_dst(m.vec_src0 + s * 4096u, 16u, 320u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
        }
    } else if (mode == INK_SFPU_BRES_DOT) {
        // n_blk = dsn (arbitrary); n_sub = ns (1..5); x_pass_addrs[0..ns-2] + x_act_addr (last); w_base_l1 = res_q_bcast.
        bool first = true;
        for (uint32_t j = 0u; j < n_sub; ++j) {
            const uint32_t src = (j + 1u < n_sub) ? m.x_pass_addrs[j] : m.x_act_addr;
            for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
                if (!first) {
                    tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                    tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
                }
                first = false;
                const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
                unpack0_f32_to_dst(m.w_base_l1 + s0 * 256u, cs, 128u);
                unpack0_f32_to_dst(src + s0 * 4096u, cs * 16u, 0u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
                tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
            }
        }
    } else if (mode == INK_SFPU_BRES_MIX) {
        // n_blk = dsn (1 or 2); n_sub = ns (1..5); x_pass_addrs[0..ns-2] + x_act_addr (last); w_base_l1 = w_bcast[ns][64][16].
        bool first = true;
        for (uint32_t s = 0u; s < n_blk; ++s) {
            for (uint32_t ch = 0u; ch < 2u; ++ch) {
                if (!first) {
                    tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, INK_SEM_BLK_FREE, 1u));
                    tensix_instruction(TT_OP_SEMGET(INK_SEM_BLK_FREE));
                }
                first = false;
                const uint32_t s_off = s * 4096u + ch * 2048u;
                const uint32_t w_off = ch * 2048u;
                for (uint32_t j = 0u; j < n_sub; ++j) {
                    const uint32_t src = (j + 1u < n_sub) ? m.x_pass_addrs[j] : m.x_act_addr;
                    unpack0_f32_to_dst(src + s_off, 8u, j * 32u);
                    unpack0_f32_to_dst(m.w_base_l1 + j * 4096u + w_off, 8u, 256u + j * 32u);
                }
                TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
                tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
            }
        }
    } else if (mode == INK_SFPU_REDUCE_SUM) {
        // n_blk <= 4 (64..256 floats), n_sub <= 15 (stride 1024 B each) -> <= 240 Dst rows in ONE shot!
        for (uint32_t j = 0u; j < n_sub; ++j) {
            unpack0_f32_to_dst(m.x_act_addr + j * 1024u, n_blk, j * n_blk * 4u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
    }
    wait_tensix(WAIT_UNPACK0);
}

#elif INK_WORKER_RISC == INK_RISC_TRISC1

static void run_mvmul_trisc1(uint32_t &last_rep_key) {
    volatile InkMailbox &m = mb();
    const uint32_t num_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    const uint32_t total = m.num_strips * num_sub;
    const uint32_t k_tiles = m.k_tiles;
    const bool row1 = (m.num_rows == 1u);
    const bool lofi = (m.wfmt == INK_WFMT_BFP4 || m.wfmt == INK_WFMT_BFP4_NT);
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
                tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 0u));
                tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 8u));
                tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 0u));
                tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, bc, last ? 7u : 4u, d + 8u));
            }
        }
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        last_rep_key = rep_key;
    } else {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    }

    uint32_t half = 0u;
    const uint32_t lim = row1 ? 4u : 8u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    for (uint32_t s = 0u; s < total; ++s) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 8u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, INK_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb + 1u));
        for (uint32_t q = 0u; q < quads; ++q) {
            tensix_instruction(TT_OP_REPLAY(rep_slot, rep_len, 0u, 0u));
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t eo = 0u; eo < lim; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 8u + eo));
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU | WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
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

[[gnu::noinline, gnu::optimize("O3")]] static void run_mvmul_mt_trisc1(uint32_t &mt_t1_key) {
    volatile InkMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const bool use_xblk = (m.vec_mode == 3u);
    const uint32_t blk_sz = use_xblk ? m.num_rows : 4u;
    const uint32_t n_blks = (blk_sz == 1u) ? total : ((blk_sz == 2u) ? (total >> 1) : ((total + 3u) >> 2));
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t rg = m.num_sub;
    const uint32_t x_pass_n = use_xblk ? 1u : ((m.x_pass_n > 0u) ? m.x_pass_n : ((m.vec_src0 != 0u) ? 2u : 1u));
    const bool lofi = (m.wfmt == INK_WFMT_BFP4 || m.wfmt == INK_WFMT_BFP4_NT);
    const uint32_t n_ph = lofi ? 1u : 2u;

    if (mt_t1_key == 0xFFFFFFFFu) {
        TTI_SETC16(14u, 0x0000u);
        TTI_SETC16(30u, 0x0404u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    uint32_t rec_js = 0u;
    uint32_t rep0_len = 0u;
    uint32_t rep0_op = 0u;
    uint32_t tail_fid_op = 0u;
    uint32_t tail_end_op = 0u;
    const bool direct_k1 = (k_tiles == 1u);

    auto record_js = [&](uint32_t js) {
        if (js == rec_js) return;
        rec_js = js;
        rep0_len = js * rg - 1u;
        const uint32_t tail0_dst = (js - 1u) * 64u + (rg - 1u) * 8u;
        rep0_op = TT_OP_REPLAY(0u, rep0_len, 0u, 0u);
        tail_fid_op = TT_OP_MVMUL(0u, 0u, 4u, tail0_dst);
        tail_end_op = TT_OP_MVMUL(3u, 0u, 7u, tail0_dst);
        if (direct_k1) return;
        const uint32_t rk = (js << 8) | rg;
        if (mt_t1_key == rk) return;
        mt_t1_key = rk;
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

    record_js((total < blk_sz) ? total : blk_sz);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t rem = total - nb * blk_sz;
        const uint32_t js = (rem < blk_sz) ? rem : blk_sz;
        if (js != rec_js) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            record_js(js);
        }
        for (uint32_t xp = 0u; xp < x_pass_n; ++xp) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            if (half) {
                TTI_ZEROACC(2u, 0u, 0u, 0u, 1u);
            } else {
                TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
            }
            mt_set_rwc_dst(half);
            if (direct_k1 && rep0_len > 0u) {
                for (uint32_t ph = 0u; ph < n_ph; ++ph) {
                    for (uint32_t j = 0u; j < js; ++j) {
                        for (uint32_t g = 0u; g < rg; ++g) {
                            if (j + 1u == js && g + 1u == rg) break;
                            const uint32_t am = (g + 1u < rg) ? 3u : 6u;
                            tensix_instruction(TT_OP_MVMUL(0u, 0u, am, j * 64u + g * 8u));
                        }
                    }
                    tensix_instruction((ph + 1u < n_ph) ? tail_fid_op : tail_end_op);
                }
            } else if (rep0_len == 0u) {
                if (n_ph == 1u) {
                    for (uint32_t k = 0u; k < k_tiles; ++k) tensix_instruction(tail_end_op);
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
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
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

static inline void sfpu_sigmoid_l0_inline() {
    TTI_SFPMOV(0u, 0u, 7u, 2u);
    TTI_SFPSETSGN(1u, 0u, 0u, 1u);
    sfpu_exp_neg_body();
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

static inline void sfpu_sigmoid_l0_replay() {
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_sfpu_trisc1() {
    volatile InkMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);

    if (mode == INK_SFPU_SWIGLU) {
        const uint32_t max_p = 64u / n_blk;
        const uint32_t f13_bits = m.vec_src0;
        const uint32_t f13_008_bits = m.vec_src1;
        TTI_REPLAY(0u, 24u, 0u, 1u);
        sfpu_exp_neg_body();
        for (uint32_t p0 = 0u; p0 < n_sub; p0 += max_p) {
            const uint32_t np = (n_sub - p0 > max_p) ? max_p : (n_sub - p0);
            const uint32_t tot_blk = np * n_blk;
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            for (uint32_t b = 0u; b < tot_blk; ++b) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t d = b * 4u + h * 2u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
                    sfpu_load_imm32(1u, f13_bits);
                    TTI_SFPMUL(0u, 1u, 9u, 5u, 0u); // L5 = g = gr * f13
                    sfpu_load_imm32(1u, 0x3F000000u); // 0.5f
                    TTI_SFPMUL(5u, 1u, 9u, 0u, 0u); // L0 = 0.5 * g
                    TTI_SFPNOP;
                    sfpu_sigmoid_l0_replay();
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 0u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 10u, 6u, 2u); // L6 = tanh(g/4)
                    TTI_SFPMOV(0u, 5u, 0u, 2u);       // L0 = g
                    sfpu_sigmoid_l0_replay();
                    TTI_SFPNOP;
                    TTI_SFPMUL(6u, 0u, 9u, 6u, 0u);   // L6 = tanh(g/4) * sigmoid(g)
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 256u + d));
                    sfpu_load_imm32(1u, f13_008_bits); // 0.08f * f13
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);    // L0 = 0.08 * u
                    TTI_SFPNOP;
                    sfpu_sigmoid_l0_replay();
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 0u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 10u, 0u, 2u);  // L0 = tanh(u/25)
                    TTI_SFPNOP;
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    sfpu_load_imm32(1u, 0x42C80000u);  // 100.0f
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_TANH_INPLACE || mode == INK_SFPU_SIGMOID_INP) {
        const bool is_tanh = (mode == INK_SFPU_TANH_INPLACE);
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            for (uint32_t b = 0u; b < nb; ++b) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t d = b * 4u + h * 2u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
                    if (is_tanh) {
                        TTI_SFPADD(10u, 0u, 0u, 0u, 0u); // 2 * x
                        TTI_SFPNOP;
                        sfpu_sigmoid_l0_inline();
                        TTI_SFPNOP;
                        TTI_SFPADD(10u, 0u, 0u, 0u, 0u);
                        TTI_SFPNOP;
                        TTI_SFPADD(10u, 0u, 10u, 0u, 2u); // 2 * sigmoid(2x) - 1
                    } else {
                        sfpu_sigmoid_l0_inline();
                    }
                    TTI_SFPNOP;
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_FA2_SOFTMAX) {
        // n_blk = R_sc (8, 16, 32, or 64); n_sub = ns_k (1..4 for R_sc>=16, 1..16 for R_sc==8).
        const uint32_t R_sc = n_blk;
        const uint32_t ks_dst_stride = (R_sc == 8u) ? 4u : ((R_sc == 16u) ? 16u : 32u);
        TTI_REPLAY(0u, 24u, 0u, 1u);
        sfpu_exp_neg_body();
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = (R_sc == 8u) ? 1u : (nh >> 2);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t k = 0u; k < nb_h; ++k) {
                if (k > 0u) TTI_INCRWC(0u, 4u, 0u, 0u);
                TTI_SFPLOAD(0u, 3u, 0u, 0u);
                TTI_SFPLOAD(2u, 3u, 0u, 2u);
                for (uint32_t ks = 1u; ks < n_sub; ++ks) {
                    const uint32_t base_r = ks * ks_dst_stride;
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base_r));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, base_r + 2u));
                    TTI_SFPSWAP(0u, 1u, 0u, 9u);
                    TTI_SFPSWAP(0u, 3u, 2u, 9u);
                }
                TTI_SFPNOP;
                TTI_SFPSWAP(0u, 2u, 0u, 9u);
                sfpu_hmax8_l0();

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
                for (uint32_t ks = 0u; ks < n_sub; ++ks) {
                    const uint32_t base_r = ks * ks_dst_stride;
                    for (uint32_t off = 0u; off <= 2u; off += 2u) {
                        tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base_r + off));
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
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_FA2_OACC) {
        const uint32_t st_per_ch = (n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u);
        const uint32_t st_rows = n_blk * 4u;
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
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
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_SUMSQ) {
        const uint32_t nt = (m.w_base_l1 != 0u) ? 2u : 1u;
        for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
            const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            for (uint32_t t = 0u; t < nt; ++t) {
                const uint32_t base = t * 128u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint32_t d = b * 4u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, base + d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, base + d + 2u));
                    TTI_SFPMUL(0u, 0u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 1u, 9u, 1u, 0u);
                    if (cs > 1u) {
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, base + 64u + d + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, base + 64u + d + 2u));
                        TTI_SFPMAD(2u, 2u, 0u, 0u, 0u);
                        TTI_SFPMAD(3u, 3u, 1u, 1u, 0u);
                    }
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    sfpu_hsum8_l0();
                    if (s0 > 0u) {
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 256u + t * 64u + d));
                        TTI_SFPNOP;
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    }
                    TTI_SFPNOP;
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + t * 64u + d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            if (s0 + 2u < n_blk) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
    } else if (mode == INK_SFPU_SCALE_OUT) {
        const bool has_nw = (m.vec_src0 != 0u);
        const bool bf16_out = (m.vec_src1 != 0u);
        for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
            const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            for (uint32_t s = 0u; s < cs; ++s) {
                if (has_nw) {
                    tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 192u + s * 4u + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 192u + s * 4u + 2u));
                }
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint32_t d = s * 64u + b * 4u;
                    const uint32_t id = 128u + b * 4u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, id + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, id + 2u));
                    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 3u, 9u, 1u, 0u);
                    if (has_nw) {
                        TTI_SFPNOP;
                        TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                        TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
                    }
                    TTI_SFPNOP;
                    if (bf16_out) {
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
                    }
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_MSGGATE_APPLY) {
        TTI_REPLAY(0u, 24u, 0u, 1u);
        sfpu_exp_neg_body();
        for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
            const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
            const uint32_t nb = cs * 16u;
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            for (uint32_t b = 0u; b < nb; ++b) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t d = b * 4u + h * 2u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
                    TTI_SFPADD(10u, 0u, 0u, 0u, 0u);
                    TTI_SFPNOP;
                    sfpu_sigmoid_l0_replay();
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 0u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 10u, 5u, 2u); // L5 = tf
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 10u, 5u, 5u, 2u); // L5 = 1.0f - tf
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 128u + d));
                    TTI_SFPADD(10u, 0u, 0u, 0u, 0u);
                    TTI_SFPNOP;
                    sfpu_sigmoid_l0_replay();
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 0u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 10u, 6u, 2u); // L6 = tg
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, 256u + d));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 384u + d));
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPMAD(1u, 6u, 0u, 0u, 0u);
                    TTI_SFPNOP;
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_ADD_OUT) {
        const bool bf16_out = (m.vec_src0 != 0u);
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint32_t d = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 256u + d + 0u));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 256u + d + 2u));
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
            TTI_SFPNOP;
            if (bf16_out) {
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
            }
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
    } else if (mode == INK_SFPU_SCONV4) {
        const bool has_res = (m.vec_src0 != 0u);
        for (uint32_t s = 0u; s < n_blk; ++s) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            for (uint32_t h = 0u; h < 2u; ++h) {
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 256u + h * 2u));
                tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 260u + h * 2u));
                tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 264u + h * 2u));
                tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 268u + h * 2u));
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint32_t d = b * 4u + h * 2u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, 64u + d));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 128u + d));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 192u + d));
                    TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
                    TTI_SFPMAD(2u, 6u, 0u, 0u, 0u);
                    TTI_SFPMAD(3u, 7u, 1u, 1u, 0u);
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    if (has_res) {
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 320u + d));
                        TTI_SFPNOP;
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    }
                    TTI_SFPNOP;
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_BRES_DOT) {
        for (uint32_t j = 0u; j < n_sub; ++j) {
            for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
                const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
                tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
                tensix_instruction(TT_OP_SFPLOAD(4u, 3u, 0u, 128u));
                tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 130u));
                if (cs > 1u) {
                    tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 132u));
                    tensix_instruction(TT_OP_SFPLOAD(7u, 3u, 0u, 134u));
                }
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint32_t d = b * 4u;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                    TTI_SFPMUL(0u, 4u, 9u, 0u, 0u);
                    TTI_SFPMUL(1u, 5u, 9u, 1u, 0u);
                    if (cs > 1u) {
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 64u + d + 0u));
                        tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 64u + d + 2u));
                        TTI_SFPMAD(2u, 6u, 0u, 0u, 0u);
                        TTI_SFPMAD(3u, 7u, 1u, 1u, 0u);
                    }
                    TTI_SFPNOP;
                    TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
                    sfpu_hsum8_l0();
                    if (s0 > 0u) {
                        tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 256u + d));
                        TTI_SFPNOP;
                        TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                    }
                    TTI_SFPNOP;
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + d));
                }
                TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
                if (s0 + 2u < n_blk) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
            }
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_BRES_MIX) {
        const uint32_t n_it = n_blk * 2u;
        for (uint32_t it = 0u; it < n_it; ++it) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t d = b * 4u;
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 256u + d + 0u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 256u + d + 2u));
                TTI_SFPMUL(0u, 2u, 9u, 4u, 0u);
                TTI_SFPMUL(1u, 3u, 9u, 5u, 0u);
                for (uint32_t j = 1u; j < n_sub; ++j) {
                    const uint32_t jb = j * 32u + d;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, jb + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, jb + 2u));
                    tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 256u + jb + 0u));
                    tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, 256u + jb + 2u));
                    TTI_SFPMAD(0u, 2u, 4u, 4u, 0u);
                    TTI_SFPMAD(1u, 3u, 5u, 5u, 0u);
                }
                TTI_SFPNOP;
                tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, d + 0u));
                tensix_instruction(TT_OP_SFPSTORE(5u, 3u, 0u, d + 2u));
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
        }
    } else if (mode == INK_SFPU_REDUCE_SUM) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_EMPTY));
        const uint32_t stride_r = n_blk * 4u;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint32_t d = b * 4u;
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d + 0u));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, d + 2u));
            for (uint32_t j = 1u; j < n_sub; ++j) {
                const uint32_t jd = j * stride_r + d;
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, jd + 0u));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, jd + 2u));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
            }
            TTI_SFPNOP;
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d + 0u));
            tensix_instruction(TT_OP_SFPSTORE(1u, 3u, 0u, d + 2u));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_FILLED));
        tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, INK_SEM_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_PACKED));
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif INK_WORKER_RISC == INK_RISC_TRISC2

static void run_mvmul_trisc2() {
    volatile InkMailbox &m = mb();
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
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_base_pipelined(L1Base::Pack, out_addr);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, half ? 64u : 0u));
        TTI_NOP; TTI_NOP; TTI_NOP;
        if (row1) {
            TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        } else {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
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
    volatile InkMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const bool use_xblk = (m.vec_mode == 3u);
    const uint32_t blk_sz = use_xblk ? m.num_rows : 4u;
    const uint32_t n_blks = (blk_sz == 1u) ? total : ((blk_sz == 2u) ? (total >> 1) : ((total + 3u) >> 2));
    const uint32_t rg = m.num_sub;
    const uint32_t x_pass_n = use_xblk ? 1u : ((m.x_pass_n > 0u) ? m.x_pass_n : ((m.vec_src0 != 0u) ? 2u : 1u));
    const uint32_t out_base = m.out_base_l1;
    const uint32_t out_stride = m.out_stride;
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
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            for (uint32_t j = 0u; j < blk_sz; ++j) {
                const uint32_t s = nb * blk_sz + j;
                if (s >= total) break;
                const uint32_t dst_addr = out_base + (xp * total + s) * pass_b;
                tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
                set_base_pipelined(L1Base::Pack, dst_addr);
                tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, db + j * 64u));
                TTI_NOP; TTI_NOP; TTI_NOP;
                for (uint32_t i = 0u; i + 1u < np; ++i) {
                    TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                }
                TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_EMPTY));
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
    TTI_NOP; TTI_NOP; TTI_NOP;
}

static inline void pack_n_blocks(uint32_t dst_row, uint32_t n_blocks, uint32_t out_l1, uint32_t blk_bytes = 256u) {
    for (uint32_t b0 = 0u; b0 < n_blocks; b0 += 16u) {
        const uint32_t nb = (n_blocks - b0 < 16u) ? (n_blocks - b0) : 16u;
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
        set_base_pipelined(L1Base::Pack, out_l1 + b0 * blk_bytes);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, dst_row + b0 * 4u));
        TTI_NOP; TTI_NOP; TTI_NOP;
        for (uint32_t b = 0u; b + 1u < nb; ++b) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_sfpu_trisc2() {
    volatile InkMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    if (mode == INK_SFPU_SWIGLU) {
        const uint32_t max_p = 64u / n_blk;
        const uint32_t out_sb = n_blk * 128u;
        pack_set_fmt(true);
        for (uint32_t p0 = 0u; p0 < n_sub; p0 += max_p) {
            const uint32_t np = (n_sub - p0 > max_p) ? max_p : (n_sub - p0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            pack_n_blocks(0u, np * n_blk, m.out_base_l1 + p0 * out_sb, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
            if (p0 + max_p < n_sub) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else if (mode == INK_SFPU_TANH_INPLACE || mode == INK_SFPU_SIGMOID_INP) {
        pack_set_fmt(false);
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            pack_n_blocks(0u, nb, m.out_base_l1 + b0 * 256u, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
            if (b0 + 128u < n_blk) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
    } else if (mode == INK_SFPU_FA2_SOFTMAX) {
        const uint32_t R_sc = n_blk;
        const uint32_t ks_dst_stride = (R_sc == 8u) ? 4u : ((R_sc == 16u) ? 16u : 32u);
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = (R_sc == 8u) ? 1u : (nh >> 2);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            pack_set_fmt(false);
            pack_n_blocks(384u, nb_h, m.w_base_l1 + 0x0000u + r0 * 64u, 256u);
            pack_n_blocks(192u, nb_h, m.w_base_l1 + 0x1000u + r0 * 64u, 256u);
            pack_n_blocks(256u, nb_h, m.w_base_l1 + 0x2000u + r0 * 64u, 256u);
            pack_set_fmt(true);
            for (uint32_t ks = 0u; ks < n_sub; ++ks) {
                pack_n_blocks(ks * ks_dst_stride, nb_h, m.out_base_l1 + (ks * R_sc + r0) * 32u, 128u);
            }
            pack_set_fmt(false);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
            if (r0 + 32u < R_sc) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
    } else if (mode == INK_SFPU_FA2_OACC) {
        const uint32_t st_per_ch = (n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u);
        const uint32_t sb = n_blk * 256u;
        pack_set_fmt(false);
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            pack_n_blocks(0u, nc * n_blk, m.out_base_l1 + ds * sb, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
            if (ds + st_per_ch < n_sub) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
    } else if (mode == INK_SFPU_SUMSQ) {
        pack_set_fmt(false);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
        pack_n_blocks(256u, (m.w_base_l1 != 0u) ? 32u : 16u, m.out_base_l1, 256u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
    } else if (mode == INK_SFPU_SCALE_OUT) {
        const bool bf16_out = (m.vec_src1 != 0u);
        const uint32_t strip_b = bf16_out ? 2048u : 4096u;
        pack_set_fmt(bf16_out);
        for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
            const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            pack_n_blocks(0u, cs * 16u, m.out_base_l1 + s0 * strip_b, bf16_out ? 128u : 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
            if (s0 + 2u < n_blk) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
        if (bf16_out) pack_set_fmt(false);
    } else if (mode == INK_SFPU_MSGGATE_APPLY) {
        pack_set_fmt(false);
        for (uint32_t s0 = 0u; s0 < n_blk; s0 += 2u) {
            const uint32_t cs = (n_blk - s0 < 2u) ? (n_blk - s0) : 2u;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            pack_n_blocks(256u, cs * 16u, m.out_base_l1 + s0 * 4096u, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
            if (s0 + 2u < n_blk) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
    } else if (mode == INK_SFPU_ADD_OUT) {
        const bool bf16_out = (m.vec_src0 != 0u);
        pack_set_fmt(bf16_out);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
        pack_n_blocks(0u, n_blk, m.out_base_l1, bf16_out ? 128u : 256u);
        if (bf16_out) pack_set_fmt(false);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
    } else if (mode == INK_SFPU_SCONV4) {
        pack_set_fmt(false);
        for (uint32_t s = 0u; s < n_blk; ++s) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            pack_n_blocks(0u, 16u, m.out_base_l1 + s * 4096u, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
            if (s + 1u < n_blk) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
    } else if (mode == INK_SFPU_BRES_DOT) {
        pack_set_fmt(false);
        for (uint32_t j = 0u; j < n_sub; ++j) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
            pack_n_blocks(256u, 16u, m.out_base_l1 + j * 4096u, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
            if (j + 1u < n_sub) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
        }
    } else if (mode == INK_SFPU_BRES_MIX) {
        pack_set_fmt(false);
        for (uint32_t s = 0u; s < n_blk; ++s) {
            for (uint32_t ch = 0u; ch < 2u; ++ch) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
                tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
                pack_n_blocks(0u, 8u, m.out_base_l1 + s * 4096u + ch * 2048u, 256u);
                TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
                tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
                if (!(s + 1u == n_blk && ch == 1u)) tensix_instruction(TT_OP_SEMPOST(INK_SEM_BLK_FREE));
            }
        }
    } else if (mode == INK_SFPU_REDUCE_SUM) {
        pack_set_fmt(false);
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, INK_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(INK_SEM_FILLED));
        pack_n_blocks(0u, n_blk, m.out_base_l1, 256u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(INK_SEM_PACKED));
    }
    wait_tensix(WAIT_PACK);
}

#endif

#if INK_WORKER_RISC == INK_RISC_NCRISC
[[gnu::noinline, gnu::optimize("O3")]] static void nc_run_moe_acc(volatile InkMailbox &m) {
    const auto * __restrict__ dn = (const float *)m.nc_src;
    auto * __restrict__ moe_acc = (float *)m.nc_dst;
    const auto * __restrict__ tok = (const uint16_t *)m.nc_src2;
    const auto * __restrict__ wt = (const uint16_t *)m.nc_src3;
    const uint32_t m_cnt = m.nc_cnt;
    const uint32_t dsn = m.nc_k_tiles >> 16;
    const uint32_t sf_e = m.nc_k_tiles & 0xFFFFu;
    const uint32_t N = m.nc_src_stride_u32;
    for (uint32_t j = 0u; j < m_cnt; ++j) {
        const uint32_t t = tok[j];
        const float wk = gl_rv::bits_f32(uint32_t(wt[j]) << 16);
        for (uint32_t s = 0u; s < dsn; ++s) {
            const float * __restrict__ dp = dn + s * sf_e + j * 16u;
            float * __restrict__ a = moe_acc + (s * N + t) * 16u;
            const float d0 = dp[0], d1 = dp[1], d2 = dp[2], d3 = dp[3];
            const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
            a[0] = a0 + wk * d0; a[1] = a1 + wk * d1; a[2] = a2 + wk * d2; a[3] = a3 + wk * d3;
            const float d4 = dp[4], d5 = dp[5], d6 = dp[6], d7 = dp[7];
            const float a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7];
            a[4] = a4 + wk * d4; a[5] = a5 + wk * d5; a[6] = a6 + wk * d6; a[7] = a7 + wk * d7;
            const float d8 = dp[8], d9 = dp[9], d10 = dp[10], d11 = dp[11];
            const float a8 = a[8], a9 = a[9], a10 = a[10], a11 = a[11];
            a[8] = a8 + wk * d8; a[9] = a9 + wk * d9; a[10] = a10 + wk * d10; a[11] = a11 + wk * d11;
            const float d12 = dp[12], d13 = dp[13], d14 = dp[14], d15 = dp[15];
            const float a12 = a[12], a13 = a[13], a14 = a[14], a15 = a[15];
            a[12] = a12 + wk * d12; a[13] = a13 + wk * d13; a[14] = a14 + wk * d14; a[15] = a15 + wk * d15;
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("O3")]] static void nc_run_fa2_reladd(volatile InkMailbox &m) {
    auto * __restrict__ qk_out = (float *)m.nc_dst;
    const auto * __restrict__ rel_out = (const float *)m.nc_src;
    const auto * __restrict__ r_pos = (const uint32_t *)m.nc_src2;
    const uint32_t n_ks = m.nc_cnt >> 4;
    const uint32_t ri0 = m.nc_k_tiles >> 16;
    const uint32_t r_cnt = m.nc_k_tiles & 0xFFFFu;
    const uint32_t st_f32 = m.nc_src_stride_u32;
    const uint32_t t_dmin = m.nc_dst_stride_u32;
    for (uint32_t ri = ri0; ri < r_cnt; ++ri) {
        const uint32_t h_off = ri * 48u;
        const uint32_t d_base = r_pos[ri] - t_dmin;
        for (uint32_t ks = 0u; ks < n_ks; ++ks) {
            float * __restrict__ q0 = qk_out + ks * st_f32 + h_off;
            float * __restrict__ q1 = q0 + 16u;
            float * __restrict__ q2 = q0 + 32u;
            const uint32_t dd_hi = d_base - (ks << 4);
            const uint32_t rs_hi = dd_hi >> 4;
            const uint32_t rem_hi = (dd_hi & 15u) + 1u;
            const float * __restrict__ r0 = rel_out + rs_hi * st_f32 + h_off;
            const float * __restrict__ r1 = r0 + 16u;
            const float * __restrict__ r2 = r0 + 32u;
            uint32_t c = 0u;
            for (; c < rem_hi; ++c) {
                const uint32_t rc = (rem_hi - 1u) - c;
                q0[c] += r0[rc];
                q1[c] += r1[rc];
                q2[c] += r2[rc];
            }
            if (rem_hi < 16u) {
                const float * __restrict__ l0 = rel_out + (rs_hi - 1u) * st_f32 + h_off;
                const float * __restrict__ l1 = l0 + 16u;
                const float * __restrict__ l2 = l0 + 32u;
                for (; c < 16u; ++c) {
                    const uint32_t rc = 15u - (c - rem_hi);
                    q0[c] += l0[rc];
                    q1[c] += l1[rc];
                    q2[c] += l2[rc];
                }
            }
        }
    }
    FENCE();
}
[[gnu::noinline, gnu::optimize("O3")]] static void nc_run_fa2_opack(volatile InkMailbox &m) {
    // Parallel FA2 o_bf16 pack for ri = ri0..r_cnt-1!
    // nc_src = o_loc, nc_src2 = gp (already sigmoided!), nc_src3 = l_bcast, nc_dst = o_bf16
    // nc_k_tiles = (ri0 << 16) | r_cnt, nc_src_stride_u32 = st_f32
    const auto *o_loc = (const float *)m.nc_src;
    const auto *gp = (const float *)m.nc_src2;
    const auto *l_bcast = (const float *)m.nc_src3;
    auto *o_bf16 = (uint16_t *)m.nc_dst;
    const uint32_t ri0 = m.nc_k_tiles >> 16;
    const uint32_t r_cnt = m.nc_k_tiles & 0xFFFFu;
    const uint32_t st_f32 = m.nc_src_stride_u32;
    for (uint32_t ri = ri0; ri < r_cnt; ++ri) {
        for (uint32_t g = 0u; g < 3u; ++g) {
            const uint32_t h = ri * 3u + g;
            const float inv_l = gl_rv::fast_rcp(l_bcast[h * 16u]);
            const float *gh = gp + h * 128u;
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                const float *oh = o_loc + ds * st_f32 + h * 16u;
                auto *dst32 = (uint32_t *)(o_bf16 + ri * 384u + g * 128u + ds * 16u);
                const float *ghs = gh + ds * 16u;
                for (uint32_t d = 0u; d < 16u; d += 2u) {
                    dst32[d >> 1] = uint32_t(nc_f32_to_bf16(oh[d] * inv_l * ghs[d])) |
                                    (uint32_t(nc_f32_to_bf16(oh[d + 1u] * inv_l * ghs[d + 1u])) << 16);
                }
            }
        }
    }
    FENCE();
}
#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void worker_5r_main() {
    disable_dcache_and_sg();
#if INK_WORKER_RISC != INK_RISC_NCRISC
    volatile InkMailbox &m = mb();
    while (m.heartbeat[INK_WORKER_RISC - 1u] == 0u) {
        FENCE();
    }
    thread_setup();
#else
    volatile InkMailbox &m = mb();
#endif
    m.heartbeat[INK_WORKER_RISC] = 1u;
    FENCE();

    uint32_t seen = 0u;
#if INK_WORKER_RISC == INK_RISC_NCRISC
    uint32_t nc_seen = 0u;
    for (;;) {
        const uint32_t ng = m.nc_go;
        if (ng != nc_seen) {
            nc_seen = ng;
            if (m.nc_cmd == INK_NCCMD_GATHER_X) {
                const uint32_t *srcs[4] = {
                    (const uint32_t *)m.nc_src,
                    (const uint32_t *)m.nc_src2,
                    (const uint32_t *)m.nc_src3,
                    (const uint32_t *)m.nc_src4,
                };
                auto *x_dst = (uint32_t *)m.nc_dst;
                const uint32_t cnt = m.nc_cnt;
                const uint32_t s_stride = m.nc_src_stride_u32;
                const uint32_t d_stride = m.nc_dst_stride_u32;
                const uint32_t k_tiles = m.nc_k_tiles;
                uint32_t rmap[24];
                for (uint32_t j = 0u; j < cnt; ++j) rmap[j] = m.nc_row_off[j];
                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                    const uint32_t kt_off = kt * s_stride;
                    uint32_t *dt_p = x_dst + kt * d_stride;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const uint32_t rm = rmap[j];
                        const uint32_t *sr = srcs[rm >> 30] + kt_off + (rm & 0x3FFFFFFFu);
                        uint32_t *dr = dt_p + j * 8u;
                        const uint32_t w0 = sr[0], w1 = sr[1], w2 = sr[2], w3 = sr[3];
                        const uint32_t w4 = sr[4], w5 = sr[5], w6 = sr[6], w7 = sr[7];
                        dr[0] = w0; dr[1] = w1; dr[2] = w2; dr[3] = w3;
                        dr[4] = w4; dr[5] = w5; dr[6] = w6; dr[7] = w7;
                    }
                }
                FENCE();
            } else if (m.nc_cmd == INK_NCCMD_REPACK_V) {
                // Async repack V[cnt][128] BF16 -> W_V[ds=ds0..7][sk=0..ns_k-1][16 keys][16 dims] in L1!
                const auto *v_buf = (const uint16_t *)m.nc_src;
                const uint32_t dst_base = m.nc_dst;
                const uint32_t cnt = m.nc_cnt;
                const uint32_t ds_start = m.nc_k_tiles; // 0 (full) or 6 (tail ds=6..7!)
                const uint32_t ns_k = (cnt + 15u) >> 4;
                const uint32_t v_stride = ns_k * 512u;
                for (uint32_t ds = ds_start; ds < 8u; ++ds) {
                    auto *ws = (uint32_t *)(dst_base + ds * v_stride);
                    for (uint32_t sk = 0u; sk < ns_k; ++sk) {
                        const uint32_t k0 = sk * 16u;
                        const uint32_t kc = (cnt - k0 < 16u) ? (cnt - k0) : 16u;
                        uint32_t *tile = ws + sk * 128u;
                        for (uint32_t ci = 0u; ci < kc; ++ci) {
                            const auto *sp32 = (const uint32_t *)(v_buf + (k0 + ci) * 128u + ds * 16u);
                            uint32_t *dp32 = tile + ci * 8u;
                            const uint32_t w0 = sp32[0], w1 = sp32[1], w2 = sp32[2], w3 = sp32[3];
                            const uint32_t w4 = sp32[4], w5 = sp32[5], w6 = sp32[6], w7 = sp32[7];
                            dp32[0] = w0; dp32[1] = w1; dp32[2] = w2; dp32[3] = w3;
                            dp32[4] = w4; dp32[5] = w5; dp32[6] = w6; dp32[7] = w7;
                        }
                        for (uint32_t ci = kc; ci < 16u; ++ci) {
                            uint32_t *dp32 = tile + ci * 8u;
                            dp32[0] = 0u; dp32[1] = 0u; dp32[2] = 0u; dp32[3] = 0u;
                            dp32[4] = 0u; dp32[5] = 0u; dp32[6] = 0u; dp32[7] = 0u;
                        }
                    }
                }
                FENCE();
            } else if (m.nc_cmd == INK_NCCMD_FA2_SOFTMAX) {
                // Parallel FA2 softmax + px32 pack for heads h = h0..h1-1!
                // nc_src_stride_u32 = rg_rows (16 for rg=2, 32 for rg=4)
                const auto *sc_blk = (const float *)m.nc_src;
                auto *px32 = (uint32_t *)m.nc_dst;
                auto *px16 = (uint16_t *)m.nc_dst;
                const uint32_t rg_rows = (m.nc_src_stride_u32 > 0u) ? m.nc_src_stride_u32 : 16u;
                auto *fa2_st = (float *)m.nc_src2;
                const float *mb_v = fa2_st;
                float *m_loc = fa2_st + rg_rows;
                float *l_loc = fa2_st + rg_rows * 2u;
                float *alpha_blk = fa2_st + rg_rows * 3u;
                const uint32_t cnt = m.nc_cnt;
                const uint32_t cnt_even = cnt & ~1u;
                const uint32_t h0 = m.nc_k_tiles >> 16;
                const uint32_t h1 = m.nc_k_tiles & 0xFFFFu;
                for (uint32_t h = h0; h < h1; ++h) {
                    const float *sh = sc_blk + h * 64u;
                    const float m_new = (mb_v[h] > m_loc[h]) ? mb_v[h] : m_loc[h];
                    const float a_v = gl_rv::fast_expf(m_loc[h] - m_new);
                    alpha_blk[h] = a_v;
                    float l_blk = 0.0f;
                    for (uint32_t ci = 0u; ci < cnt_even; ci += 2u) {
                        const float s0 = sh[ci], s1 = sh[ci + 1u];
                        const float w0 = (s0 > -1e20f) ? gl_rv::fast_expf(s0 - m_new) : 0.0f;
                        const float w1 = (s1 > -1e20f) ? gl_rv::fast_expf(s1 - m_new) : 0.0f;
                        l_blk += w0 + w1;
                        px32[((ci >> 4) * rg_rows + h) * 8u + ((ci & 15u) >> 1)] =
                            uint32_t(nc_f32_to_bf16(w0)) | (uint32_t(nc_f32_to_bf16(w1)) << 16);
                    }
                    if (cnt & 1u) {
                        const uint32_t ci = cnt_even;
                        const float w0 = (sh[ci] > -1e20f) ? gl_rv::fast_expf(sh[ci] - m_new) : 0.0f;
                        l_blk += w0;
                        px16[((ci >> 4) * rg_rows + h) * 16u + (ci & 15u)] = nc_f32_to_bf16(w0);
                    }
                    l_loc[h] = l_loc[h] * a_v + l_blk;
                    m_loc[h] = m_new;
                }
                FENCE();
            } else if (m.nc_cmd == INK_NCCMD_FA2_OACC) {
                // Parallel FA2 o_loc rescale + accumulate for heads h = h0..h1-1!
                const auto *pv_out = (const float *)m.nc_src;
                auto *o_loc = (float *)m.nc_dst;
                const auto *alpha_blk = (const float *)m.nc_src2;
                const uint32_t rg_rows = (m.nc_src_stride_u32 > 0u) ? m.nc_src_stride_u32 : 16u;
                const uint32_t ds_stride = rg_rows * 16u;
                const uint32_t h0 = m.nc_k_tiles >> 16;
                const uint32_t h1 = m.nc_k_tiles & 0xFFFFu;
                for (uint32_t h = h0; h < h1; ++h) {
                    const float a_v = alpha_blk[h];
                    float *og = o_loc + h * 128u;
                    for (uint32_t ds = 0u; ds < 8u; ++ds) {
                        const float *pvp = pv_out + ds * ds_stride + h * 16u;
                        float *od = og + ds * 16u;
                        for (uint32_t d = 0u; d < 16u; ++d) od[d] = od[d] * a_v + pvp[d];
                    }
                }
                FENCE();
            } else if (m.nc_cmd == INK_NCCMD_PF64_BRES) {
                // Parallel pf64_block_res weighted sum (FP32 strip-major [dsn][64][16]) for rows r = r0..M-1!
                // nc_src = gdot (float[M*ns]), nc_src2 = tmp1 (float[2][64][16]), nc_dst = o (float[2][64][16])
                // nc_row_off[0..3] = bs[0..3] base addresses
                // nc_cnt = M, nc_k_tiles = (r0 << 16) | nb, nc_src_stride_u32 = dsn
                const auto *gdot = (const float *)m.nc_src;
                const auto *tmp1 = (const float *)m.nc_src2;
                auto *o = (float *)m.nc_dst;
                const uint32_t M = m.nc_cnt;
                const uint32_t r0 = m.nc_k_tiles >> 16;
                const uint32_t nb = m.nc_k_tiles & 0xFFFFu;
                const uint32_t ns = nb + 1u;
                const uint32_t dsn = m.nc_src_stride_u32;
                const float *bs_p[4];
                for (uint32_t j = 0u; j < nb; ++j) bs_p[j] = (const float *)m.nc_row_off[j];
                for (uint32_t r = r0; r < M; ++r) {
                    const float *gd = gdot + r * ns;
                    float mx = gd[0];
                    for (uint32_t j = 1u; j < ns; ++j) if (gd[j] > mx) mx = gd[j];
                    float w[5], wsum = 0.0f;
                    for (uint32_t j = 0u; j < ns; ++j) { w[j] = gl_rv::fast_expf(gd[j] - mx); wsum += w[j]; }
                    const float inv_w = gl_rv::fast_rcp(wsum);
                    for (uint32_t j = 0u; j < ns; ++j) w[j] *= inv_w;
                    const float w_nb = w[nb];
                    for (uint32_t s = 0u; s < dsn; ++s) {
                        const uint32_t off = s * 1024u + r * 16u;
                        const float *t1 = tmp1 + off;
                        float *op = o + off;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            float v = w_nb * t1[i];
                            for (uint32_t j = 0u; j < nb; ++j) v += w[j] * bs_p[j][off + i];
                            op[i] = v;
                        }
                    }
                }
                FENCE();
            } else if (m.nc_cmd == INK_NCCMD_PF64_MSG_TANH) {
                // Parallel pf64_message_gate step 5 for passes p = p_start .. x_pass_n-1!
                const auto *out = (const float *)m.nc_src;
                auto *x = (uint16_t (*)[32])m.nc_dst;
                const auto *m_vec = (const uint16_t (*)[32])m.nc_src2;
                const uint32_t M = m.nc_cnt;
                const uint32_t p_start = (m.nc_k_tiles >> 16) ? (m.nc_k_tiles >> 16) : 1u;
                const uint32_t dsn = m.nc_k_tiles & 0xFFFFu;
                const uint32_t x_pass_n = (m.nc_src_stride_u32 > 0u) ? m.nc_src_stride_u32 : 2u;
                const uint32_t pass_f32 = (dsn * 2u) * 512u;
                for (uint32_t p = p_start; p < x_pass_n; ++p) {
                    const float *fg = out + p * pass_f32;
                    const float *gn = fg + dsn * 512u;
                    const uint32_t r_base = p * 32u;
                    const uint32_t r_end = (r_base + 32u < M) ? (r_base + 32u) : M;
                    for (uint32_t s = 0u; s < dsn; ++s) {
                        for (uint32_t r = r_base; r < r_end; ++r) {
                            const uint32_t rl = r - r_base;
                            const float *fp = fg + s * 512u + rl * 16u;
                            const float *gp = gn + s * 512u + rl * 16u;
                            auto *xr32 = (uint32_t *)(x[r] + s * 16u);
                            const auto *mr32 = (const uint32_t *)(m_vec[r] + s * 16u);
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                const uint32_t xw = xr32[k], mw = mr32[k];
                                const float xv0 = gl_rv::bits_f32(xw << 16), xv1 = gl_rv::bits_f32(xw & 0xFFFF0000u);
                                const float mv0 = gl_rv::bits_f32(mw << 16), mv1 = gl_rv::bits_f32(mw & 0xFFFF0000u);
                                const uint32_t k0 = k * 2u, k1 = k0 + 1u;
                                auto eval_pair = [](float fx, float gx_v, float xv, float mv) -> uint32_t {
                                    const float fx2 = fx * fx, gx2 = gx_v * gx_v;
                                    float tf, tg;
                                    if (fx2 <= 12.25f && gx2 <= 12.25f) {
                                        const float fn = fx * (945.0f + fx2 * (105.0f + fx2));
                                        const float fd = 945.0f + fx2 * (420.0f + 15.0f * fx2);
                                        const float gnv = gx_v * (945.0f + gx2 * (105.0f + gx2));
                                        const float gd = 945.0f + gx2 * (420.0f + 15.0f * gx2);
                                        const float inv = gl_rv::fast_rcp(fd * gd);
                                        tf = fn * (gd * inv); tg = gnv * (fd * inv);
                                    } else {
                                        tf = nc_fast_tanhf(fx); tg = nc_fast_tanhf(gx_v);
                                    }
                                    return nc_f32_to_bf16((1.0f - tf) * xv + tg * mv);
                                };
                                xr32[k] = eval_pair(fp[k0], gp[k0], xv0, mv0) | (eval_pair(fp[k1], gp[k1], xv1, mv1) << 16);
                            }
                        }
                    }
                }
                FENCE();
            } else if (m.nc_cmd == INK_NCCMD_SWIGLU) {
                // Parallel SoftcappedSwiGLU for gathered moe_gu output (rows j = j0..cnt_c-1)!
                // nc_src = gu_base (float*), nc_dst = act (uint16_t*), nc_src2 = f13_bits (uint32_t)
                // nc_cnt = cnt_c, nc_k_tiles = (j0 << 16) | use_sf, nc_src_stride_u32 = i_pair
                const auto *gu = (const float *)m.nc_src;
                auto *act = (uint16_t *)m.nc_dst;
                const float f13_e = gl_rv::bits_f32(m.nc_src2);
                const uint32_t cnt_c = m.nc_cnt;
                const uint32_t j0 = m.nc_k_tiles >> 16;
                const uint32_t use_sf = m.nc_k_tiles & 0xFFFFu;
                const uint32_t i_p = m.nc_src_stride_u32;
                for (uint32_t j = j0; j < cnt_c; ++j) {
                    const float *gr = gu + (i_p * 2u + 0u) * use_sf + j * 16u;
                    const float *ur = gu + (i_p * 2u + 1u) * use_sf + j * 16u;
                    auto *ar32 = (uint32_t *)(act + j * 16u);
                    for (uint32_t d = 0u; d < 16u; d += 2u) {
                        auto eval_sg = [&](float gv, float uv) -> uint32_t {
                            const float g = gv * f13_e, u = uv * f13_e;
                            const float gx = g * 0.25f, ux = u * 0.04f, sx = g * 0.5f;
                            const float gx2 = gx * gx, ux2 = ux * ux, sx2 = sx * sx;
                            if (sx2 <= 12.25f && ux2 <= 12.25f) {
                                const float gn = gx * (945.0f + gx2 * (105.0f + gx2));
                                const float gd = 945.0f + gx2 * (420.0f + 15.0f * gx2);
                                const float un = ux * (945.0f + ux2 * (105.0f + ux2));
                                const float ud = 945.0f + ux2 * (420.0f + 15.0f * ux2);
                                const float sn = sx * (945.0f + sx2 * (105.0f + sx2));
                                const float sd = 945.0f + sx2 * (420.0f + 15.0f * sx2);
                                const float gd_ud = gd * ud;
                                const float inv_all = gl_rv::fast_rcp(gd_ud * sd);
                                return nc_f32_to_bf16(((100.0f * gn * un) * (sd * inv_all)) * (0.5f + 0.5f * sn * (gd_ud * inv_all)));
                            }
                            const float sig = (g >= 10.0f) ? 1.0f : ((g <= -10.0f) ? 0.0f : (0.5f + 0.5f * nc_fast_tanhf(sx)));
                            return nc_f32_to_bf16(4.0f * nc_fast_tanhf(gx) * sig * 25.0f * nc_fast_tanhf(ux));
                        };
                        ar32[d >> 1] = eval_sg(gr[d], ur[d]) | (eval_sg(gr[d + 1u], ur[d + 1u]) << 16);
                    }
                }
                FENCE();
            } else if (m.nc_cmd == INK_NCCMD_MOE_ACC) {
                nc_run_moe_acc(m);
            } else if (m.nc_cmd == INK_NCCMD_FA2_RELADD) {
                nc_run_fa2_reladd(m);
            } else if (m.nc_cmd == INK_NCCMD_FA2_OPACK) {
                nc_run_fa2_opack(m);
            }
            m.nc_done = nc_seen;
            FENCE();
            continue;
        }
        const uint32_t g = m.cpu_go;
        if (g != seen) {
            seen = g;
            if (m.cmd == INK_WCMD_STOP) {
                m.done[INK_RISC_NCRISC] = seen;
                FENCE();
                for (;;) { FENCE(); }
            } else if (m.cmd == INK_WCMD_CPU_PAR) {
                ink_cpu_par_slice(m, INK_RISC_NCRISC);
            }
            m.done[INK_RISC_NCRISC] = seen;
            FENCE();
        }
        FENCE();
    }
#else
#if INK_WORKER_RISC == INK_RISC_TRISC0
    bool mvmul_ready = false;
#elif INK_WORKER_RISC == INK_RISC_TRISC1
    uint32_t last_rep_key = 0xFFFFFFFFu;
    uint32_t mt_t1_key = 0xFFFFFFFFu;
#endif
    for (;;) {
        const uint32_t g = m.go;
        if (g == seen) {
            FENCE();
            continue;
        }
        seen = g;
        const uint32_t cmd = m.cmd;
        if (cmd == INK_WCMD_STOP) {
            m.done[INK_WORKER_RISC] = seen;
            FENCE();
            for (;;) {
                FENCE();
            }
        }
#if INK_WORKER_RISC == INK_RISC_TRISC0
        if (cmd == INK_WCMD_MVMUL) {
            run_mvmul_trisc0(mvmul_ready);
        } else if (cmd == INK_WCMD_MVMUL_MT) {
            mvmul_ready = false;
            run_mvmul_mt_trisc0();
        } else if (cmd == INK_WCMD_SFPU) {
            mvmul_ready = false;
            run_sfpu_trisc0();
        } else if (cmd == INK_WCMD_CPU_PAR) {
            ink_cpu_par_slice(m, INK_RISC_TRISC0);
        }
#elif INK_WORKER_RISC == INK_RISC_TRISC1
        if (cmd == INK_WCMD_MVMUL) {
            mt_t1_key = 0xFFFFFFFFu;
            run_mvmul_trisc1(last_rep_key);
        } else if (cmd == INK_WCMD_MVMUL_MT) {
            last_rep_key = 0xFFFFFFFFu;
            run_mvmul_mt_trisc1(mt_t1_key);
        } else if (cmd == INK_WCMD_SFPU) {
            last_rep_key = 0xFFFFFFFFu;
            const uint32_t vm = m.vec_mode;
            if (vm == INK_SFPU_SWIGLU || vm == INK_SFPU_MSGGATE_APPLY || vm == INK_SFPU_FA2_SOFTMAX) {
                mt_t1_key = 0xFFFFFFFFu;
            }
            run_sfpu_trisc1();
        } else if (cmd == INK_WCMD_CPU_PAR) {
            ink_cpu_par_slice(m, INK_RISC_TRISC1);
        }
#elif INK_WORKER_RISC == INK_RISC_TRISC2
        if (cmd == INK_WCMD_MVMUL) {
            run_mvmul_trisc2();
        } else if (cmd == INK_WCMD_MVMUL_MT) {
            run_mvmul_mt_trisc2();
        } else if (cmd == INK_WCMD_SFPU) {
            run_sfpu_trisc2();
        } else if (cmd == INK_WCMD_CPU_PAR) {
            ink_cpu_par_slice(m, INK_RISC_TRISC2);
        }
#endif
        m.done[INK_WORKER_RISC] = seen;
        FENCE();
    }
#endif
}
