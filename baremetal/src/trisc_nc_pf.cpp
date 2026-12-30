// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dual-mode 3-TRISC firmware (compiled with -DTT_TRISC_INDEX=0,1,2 -DTT_MM_PREFILL_LAYOUT) for overlay_prefill:
//   Mode A (TT_MM_TRISC_*): 3-TRISC 2D-multicast 64x64 dense GEMM (BF16/BFP8/BFP4, HiFi2/LoFi, 35.7 TMAC/s @ 850 MHz).
//   Mode B (NC_PF_TRISC_MVMUL16_*): Local 16-row single-copy strip MVMUL (for 512 single-copy MoE experts + LM head).
// Hard Law #3/#5 compliant: TRISC D-cache & store-gather disabled; full Tensix register clear on mode switch.
#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "mm_bench.h"
#include "nc_fw_common.h"

static_assert(TT_TRISC_INDEX < 3u);

#define NC_TRISC_IDX TT_TRISC_INDEX
#define NC_PF_ENABLE_DSA_FAST 1
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "nc_dsa_trisc.h"
#pragma GCC diagnostic pop
#include "nc_gdp_trisc.h"
#include "nc_vec_trisc.h"
#include "nc_pf_trisc.h"
#include "nc_pf_mixer_trisc.h"

namespace {

constexpr uint32_t end_stay = 7u;
constexpr uint32_t end_half1 = 5u;
constexpr uint32_t end_half0 = 1u;

static inline volatile TtMmTriscMailbox &mailbox() {
    return *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(TT_TRISC_INDEX);
}

static inline volatile NcDecMailbox &mvmul_mb() {
    return *(volatile NcDecMailbox *)NC_DEC_MB_ADDR;
}

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}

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

static inline TtMmDesc load_desc() {
    TtMmDesc mm;
    FENCE();
    const auto *src = (const volatile uint32_t *)TT_MM_DESC_ADDR;
    auto *dst = (uint32_t *)&mm;
    for (uint32_t i = 0u; i < sizeof(mm) / 4u; ++i) {
        dst[i] = src[i];
    }
    return mm;
}

static inline const volatile TtMmSync &sync_block() {
    return *(const volatile TtMmSync *)TT_MM_SYNC_ADDR;
}

// ============================================================================
// Mode A Setup: 64x64 2D-Mcast GEMM (Hard Law #5 full persistent reg clear)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup_mm() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u, 47u, 48u, 49u, 50u, 51u, 52u, 53u, 54u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
#if TT_TRISC_INDEX == 0
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
#elif TT_TRISC_INDEX == 1
    TTI_SFPENCC(0u, 0u, 0u, 0u);
    TTI_SETC16(12u, 0x0000u);
    TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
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
#elif TT_TRISC_INDEX == 2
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

// ============================================================================
// Mode B Setup: 16-row single-copy MVMUL (bit-identical to worker_nc_dec.cpp!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup_mvmul16() {
    // worker_nc_dec.cpp uses the exact same C16 AddrMod constants as Mode A (C16[13..19, 28..35, 37..40]):
    // in particular, TRISC2 C16[39]=0x0820 and C16[40]=0x0041 are REQUIRED for 2nd PACR (rows 4..7) when m_rows > 1!
    thread_setup_mm();
}

struct Reloads {
    uint32_t first;
    uint32_t count;
    uint32_t lead;
};

static inline Reloads step_reloads(const TtMmDesc &mm, const MmStep &step) {
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t blocks = step.mc * step.nc;
    return {(k_steps - 1u - step.ks) * blocks, k_steps > 1u ? blocks : 0u, blocks == 1u ? 1u : 2u};
}

static inline bool is_reloading(const Reloads &r, uint32_t q) {
    return q - r.first < r.count;
}

#if TT_TRISC_INDEX == 0

static inline uint32_t w_data_format(uint32_t w_format) {
    if (w_format == TT_MM_FMT_BFP4) {
        return uint32_t(DataFormat::BFP4);
    }
    if (w_format == TT_MM_FMT_BFP8) {
        return uint32_t(DataFormat::BFP8);
    }
    return uint32_t(DataFormat::BF16);
}

static inline void unpack_cfg(uint32_t reg, uint32_t value) {
    set_dma_reg(value);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, reg));
}

static inline void unpack_take(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_THCON | STALL_CFG | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

static void unpack0_mode(const TtMmDesc &mm, bool reload) {
    const uint32_t f32 = uint32_t(DataFormat::FP32);
    const uint32_t wfmt = w_data_format(mm.w_format);
    const uint32_t transpose = (mm.w_format != TT_MM_FMT_BF16) ? 1u : 0u;
    tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
    unpack_cfg(64u, reload ? ((64u << 16) | 0x10u | f32) : ((16u << 16) | 0x10u | wfmt));
    unpack_cfg(65u, reload ? ((64u << 16) | 1u) : (((4u * mm.step_faces) << 16) | 16u));
    unpack_cfg(72u, reload ? (f32 | (1u << 11)) : (wfmt | (transpose << 8)));
    unpack_cfg(73u, reload ? 0x11u : 0x03u);
    unpack_cfg(86u, reload ? ((64u << 16) | 64u) : ((16u << 16) | 16u));
    tensix_instruction(TT_OP_SETC16(5u, reload ? 0u : 4u));
    if (reload) {
        tensix_instruction(TT_OP_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 2047u));
    } else {
        tensix_instruction(TT_OP_SETADCXX(1u, 1023u, 0u));
        tensix_instruction(TT_OP_SETADCXY(1u, 0u, 0u, 0u, 0u, 11u));
        tensix_instruction(TT_OP_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u));
    }
}

static void reload_partial(const TtMmDesc &mm, uint32_t b, uint32_t half) {
    unpack_take(TT_MM_SEM_HALF_FREE);
    unpack0_mode(mm, true);
    unpack_take(TT_MM_SEM_RELOAD);
    for (uint32_t part = 0u; part < 2u; ++part) {
        TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0);
        set_base_pipelined(L1Base::Unpack0, mm.partials + b * TT_MM_FP32_BLOCK_BYTES + part * 8192u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 1024u * half + 512u * part));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    unpack0_mode(mm, false);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(TT_MM_SEM_LOADED);
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_unpack_mm(const TtMmDesc &mm, uint32_t seq, uint32_t t0,
                                                                 uint32_t t1, uint32_t half) {
    const volatile TtMmSync &sync = sync_block();
    const uint32_t k_steps = mm_k_steps(mm);
    uint32_t starved = 0u;
    if (t0 >= t1) {
        return;
    }
    MmStep step = mm_step_info(mm, t0);
    uint32_t ks = step.ks;
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t w0 = wall_clock();
        while (!mm_reached(sync.a_ready.value, seq, t + 1u) || !mm_reached(sync.w_ready.value, seq, t + 1u)) {
            FENCE();
        }
        starved += wall_clock() - w0;

        const Reloads reloads = step_reloads(mm, step);
        const uint32_t slot = t & 1u;

        uint32_t q = 0u;
        for (uint32_t j = 0u; j < step.nc; ++j) {
            const uint32_t w_base = mm.w_slots + (slot * mm.nb + j) * mm.w_block_bytes;
            if (!is_reloading(reloads, q)) {
                TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                set_base_pipelined(L1Base::Unpack0, w_base);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
            }
            for (uint32_t i = 0u; i < step.mc; ++i) {
                const uint32_t b = i * mm.nb + j;
                if (is_reloading(reloads, q)) {
                    reload_partial(mm, b, half);
                    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0);
                    set_base_pipelined(L1Base::Unpack0, w_base);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                }
                half ^= 1u;
                const uint32_t a_base_idx = (slot * mm.mb + i) * mm.step_faces;
                tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, a_base_idx));
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 1u);
                for (uint32_t f = 0u; f < mm.step_faces; ++f) {
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
                }
                ++q;
            }
        }
        TTI_STALLWAIT(STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
        tensix_instruction(TT_OP_SETDMAREG(0u, t & TT_MM_SEQ_MASK, 0u, TT_MM_UNPACKED_GPR * 2u));

        if (++ks == k_steps) {
            ks = 0u;
            if (t + 1u < t1) {
                step = mm_step_info(mm, t + 1u);
            }
        } else {
            step.ks = ks;
            step.last = (ks + 1u == k_steps);
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    const uint32_t field = TT_MM_DESC_ADDR + offsetof(TtMmDesc, starved);
    FENCE();
    PHYS_WR32(field, PHYS_RD32(field) + starved);
}

[[gnu::noinline, gnu::optimize("Os")]] static void macro_init_trisc0(const TtMmDesc &mm) {
    unpack0_mode(mm, false);
    tensix_instruction(TT_OP_SETADCXX(2u, 1023u, 0u));
    tensix_instruction(TT_OP_SETADCXY(2u, 0u, 0u, 0u, 0u, 11u));
    tensix_instruction(TT_OP_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u));
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, TT_MM_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_RELOAD));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_LOADED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_HALF_FREE));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

static void run_mvmul16_trisc0() {
    volatile NcDecMailbox &m = mvmul_mb();
    const uint32_t total = m.num_strips;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t tile_bytes = (m.wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const bool row1 = (m.m_rows == 1u);
    const uint32_t rg = m.row_groups;
    const uint32_t x_grp_b = m.x_grp_bytes;
    const uint32_t x_base = (m.x_l1_base != 0u) ? m.x_l1_base : NC_PF_X_ACT_ADDR;

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    for (uint32_t s = 0u; s < total; ++s) {
        while (m.w_ready <= s) {
            FENCE();
        }
        const uint32_t slot = s & (NC_DEC_W_RING_SLOTS - 1u);
        const uint32_t w_addr = NC_PF_W_RING_ADDR + slot * NC_DEC_W_RING_STRIDE;

        for (uint32_t g = 0u; g < rg; ++g) {
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
            set_base_pipelined(L1Base::Unpack1, x_base + g * x_grp_b);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);

            for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
                const uint32_t rem = k_tiles - first_t;
                const uint32_t ct = (rem < 128u) ? rem : 128u;
                tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
                set_dma_reg((ct << 16) | 16u);
                tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
                set_base_pipelined(L1Base::Unpack0, w_addr + first_t * tile_bytes);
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
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        m.w_free = s + 1u;
        FENCE();
    }
}

#elif TT_TRISC_INDEX == 1

[[gnu::always_inline]] static inline void math_fill(uint32_t end, uint32_t phases, bool record) {
    for (uint32_t phase = 0u; phase < phases; ++phase) {
        if (record && phase == 0u) {
            TTI_REPLAY(0u, 31u, 1u, 1u);
#pragma GCC unroll 1
            for (uint32_t i = 0u; i < 31u; ++i) {
                tensix_instruction(TT_OP_MVMUL(0u, 0u, (i % 8u) < 7u ? 3u : 6u, 8u * i));
            }
        } else {
            TTI_REPLAY(0u, 31u, 0u, 0u);
        }
        if (phase + 1u < phases) {
            TTI_MVMUL(0u, 0u, 4u, 248u);
        } else if (end == end_stay) {
            TTI_MVMUL(3u, 0u, 7u, 248u);
        } else if (end == end_half0) {
            TTI_MVMUL(3u, 0u, 1u, 248u);
        } else {
            TTI_MVMUL(3u, 0u, 5u, 248u);
        }
    }
}

[[gnu::always_inline]] static inline void math_post(uint32_t sem) {
    TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
    tensix_instruction(TT_OP_SEMPOST(sem));
}

static inline void math_sfpu_finish_block(bool out_relu2, bool reset_to_half0) {
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    const uint32_t last_am = reset_to_half0 ? 1u : 2u;
    if (out_relu2) {
        for (uint32_t g = 0u; g < 64u; ++g) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            nc_vec_trisc::sfpu_clamped_relu2_l0(false);
            TTI_SFPSTORE(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(0u, 3u, 0u, 2u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            nc_vec_trisc::sfpu_clamped_relu2_l0(false);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, (g == 63u) ? last_am : 2u, 2u));
        }
    } else {
        for (uint32_t g = 0u; g < 63u; ++g) {
            TTI_SFPLOAD(0u, 3u, 0u, 0u);
            TTI_SFPLOAD(1u, 3u, 0u, 2u);
            TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
            TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
            TTI_SFPSTORE(0u, 3u, 0u, 0u);
            TTI_SFPSTORE(1u, 3u, 2u, 2u);
        }
        TTI_SFPLOAD(0u, 3u, 0u, 0u);
        TTI_SFPLOAD(1u, 3u, 0u, 2u);
        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
        TTI_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u);
        TTI_SFPSTORE(0u, 3u, 0u, 0u);
        if (reset_to_half0) {
            TTI_SFPSTORE(1u, 3u, 1u, 2u);
        } else {
            TTI_SFPSTORE(1u, 3u, 2u, 2u);
        }
    }
    TTI_STALLWAIT(STALL_MATH | STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(TT_MM_SEM_FILLED);
}

[[gnu::noinline, gnu::optimize("O2")]] static void run_math_mm(const TtMmDesc &mm, uint32_t t0, uint32_t t1,
                                                               uint32_t half) {
    const bool out_f32 = (mm.out_mode & 2u) != 0u;
    const bool out_relu2 = (mm.out_mode & 4u) != 0u;
    const uint32_t k_steps = mm_k_steps(mm);
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    if (half == 0u) {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    }
    if (out_relu2) {
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        nc_vec_trisc::sfpu_init_exp_consts();
    }
    if (t0 >= t1) {
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        return;
    }
    bool record = true;
    MmStep step = mm_step_info(mm, t0);
    uint32_t ks = step.ks;

    for (uint32_t t = t0; t < t1; ++t) {
        const Reloads reloads = step_reloads(mm, step);
        const uint32_t blocks = step.mc * step.nc;
        const bool sfpu_rnd = step.last && !out_f32;
        for (uint32_t q = 0u; q < blocks; ++q) {
            const bool reload = is_reloading(reloads, q);
            if (reload) {
                TTI_SEMWAIT(STALL_MATH | STALL_SYNC, TT_MM_SEM_LOADED, 1u);
                TTI_SEMGET(TT_MM_SEM_LOADED);
            } else {
                TTI_SEMWAIT(STALL_MATH | STALL_SYNC, TT_MM_SEM_EMPTY, 1u);
                TTI_SEMGET(TT_MM_SEM_EMPTY);
                if (half) {
                    TTI_ZEROACC(2u, 0u, 0u, 0u, 1u);
                } else {
                    TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
                }
            }
            for (uint32_t f = 0u; f < mm.step_faces; ++f) {
                const uint32_t end =
                    (f + 1u < mm.step_faces || sfpu_rnd) ? end_stay : (half ? end_half0 : end_half1);
                math_fill(end, mm.phases, record);
                record = false;
            }
            if (sfpu_rnd) {
                math_sfpu_finish_block(out_relu2, half != 0u);
            } else {
                TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
                TTI_SEMPOST(TT_MM_SEM_FILLED);
            }
            if (is_reloading(reloads, q + 1u)) {
                TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
                TTI_SEMPOST(TT_MM_SEM_RELOAD);
            }
            half ^= 1u;
        }
        if (++ks == k_steps) {
            ks = 0u;
            if (t + 1u < t1) {
                step = mm_step_info(mm, t + 1u);
            }
        } else {
            step.ks = ks;
            step.last = (ks + 1u == k_steps);
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

static void run_mvmul16_trisc1() {
    volatile NcDecMailbox &m = mvmul_mb();
    const uint32_t total = m.num_strips * m.row_groups;
    const uint32_t k_tiles = m.k_tiles;
    const bool row1 = (m.m_rows == 1u);
    const bool lofi = (m.wfmt == NC_WFMT_BFP4);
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
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 0u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 8u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 0u));
            tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, bc, last ? 7u : 4u, d + 8u));
        }
    }
    const uint32_t act_mode = m.act_mode;
    const uint32_t rg = m.row_groups;
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    if (act_mode == 1u) {
        nc_vec_trisc::sfpu_init_exp_consts();
    } else if (act_mode == 2u) {
        if (row1) {
            nc_vec_trisc::sfpu_load_imm32(5u, nc_math::f2u(m.row_scale[0]));
        } else {
            const uint32_t mr = m.m_rows;
            for (uint32_t gi = 0u; gi < rg; ++gi) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t idx = gi * 8u + k;
                    const float sv = (idx < mr) ? m.row_scale[idx] : 0.0f;
                    nc_vec_trisc::sfpu_load_imm32(k, nc_math::f2u(sv));
                }
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + gi * 8u));
                tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, 256u + gi * 8u + 4u));
            }
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    uint32_t half = 0u;
    uint32_t g = 0u;
    const uint32_t lim = row1 ? 4u : 8u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    for (uint32_t pass = 0u; pass < total; ++pass) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 8u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb + 1u));
        for (uint32_t q = 0u; q < quads; ++q) {
            tensix_instruction(TT_OP_REPLAY(rep_slot, rep_len, 0u, 0u));
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        if (act_mode == 0u) {
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        } else if (act_mode == 1u) {
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u); // match nn.Linear BF16 output & prefill run_gemm64
                nc_vec_trisc::sfpu_clamped_relu2_l0(false);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        } else if (act_mode == 2u) {
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                if (!row1 && (eo == 0u || eo == 4u)) {
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 256u + g * 8u + eo));
                }
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        } else {
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        half ^= 1u;
        if (++g == rg) {
            g = 0u;
        }
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif TT_TRISC_INDEX == 2

enum class AccState : uint32_t {
    off,
    on,
    unknown
};

static inline void pack_take(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

static inline void pack_post(uint32_t sem) {
    tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_PACK));
    tensix_instruction(TT_OP_SEMPOST(sem));
}

static inline void pack_set_output_format(bool final_out) {
    tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
    set_dma_reg(final_out ? 0x051u : 0x001u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, 70u));
    set_dma_reg(0u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, 68u));
}

[[gnu::noinline, gnu::optimize("Os")]] static void pack_block(uint32_t addr, uint32_t half, bool acc, AccState &live,
                                                              bool &rec_pacr) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, addr);
    const AccState want = acc ? AccState::on : AccState::off;
    if (live != want) {
        set_dma_reg(acc ? 0x00080000u : 0u);
        TTI_WRCFG(0u, 0u, 71u);
        live = want;
    }
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    if (half) {
        TTI_SETADC(4u, 0u, 1u, 256u);
    } else {
        TTI_SETADC(4u, 0u, 1u, 0u);
    }
    if (rec_pacr) {
        TTI_REPLAY(0u, 31u, 1u, 1u);
#pragma GCC unroll 1
        for (uint32_t i = 0u; i < 31u; ++i) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        rec_pacr = false;
    } else {
        TTI_REPLAY(0u, 31u, 0u, 0u);
    }
    TTI_REPLAY(0u, 31u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_pack_mm(const TtMmDesc &mm, uint32_t seq, uint32_t t0,
                                                               uint32_t t1, uint32_t half) {
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
    const uint32_t k_steps = mm_k_steps(mm);
    const bool out_f32 = (mm.out_mode & 2u) != 0u;
    const uint32_t stage_blk_b = out_f32 ? TT_MM_FP32_BLOCK_BYTES : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t stage_stride =
        (mm.stages == mm.partials && k_steps > 1u) ? TT_MM_FP32_BLOCK_BYTES : stage_blk_b;
    AccState live = AccState::unknown;
    bool rec_pacr = true;
    if (t0 >= t1) {
        return;
    }
    uint32_t macro = t0 / k_steps;
    MmStep step = mm_step_info(mm, t0);
    uint32_t ks = step.ks;

    for (uint32_t t = t0; t < t1; ++t) {
        const Reloads reloads = step_reloads(mm, step);
        const bool final_step = step.last;
        if (final_step) {
            while (!mm_reached(sync.stages_free.value, seq, macro + 1u)) {
                FENCE();
            }
            pack_set_output_format(!out_f32);
        } else if (t == t0 || step.ks == 0u) {
            pack_set_output_format(false);
        }
        uint32_t q = 0u;
        for (uint32_t j = 0u; j < step.nc; ++j) {
            for (uint32_t i = 0u; i < step.mc; ++i) {
                const uint32_t b = i * mm.nb + j;
                pack_take(TT_MM_SEM_FILLED);
                const uint32_t addr =
                    final_step ? (mm.stages + b * stage_stride) : (mm.partials + b * TT_MM_FP32_BLOCK_BYTES);
                pack_block(addr, half, !final_step && step.ks > 0u, live, rec_pacr);
                if (!is_reloading(reloads, q + 2u)) {
                    pack_post(TT_MM_SEM_EMPTY);
                }
                if (is_reloading(reloads, q + reloads.lead)) {
                    pack_post(TT_MM_SEM_HALF_FREE);
                }
                half ^= 1u;
                ++q;
            }
        }
        if (final_step) {
            wait_tensix(WAIT_PACK);
            sync.out_ready.value = mm_tag(seq, macro + 1u);
            FENCE();
        }
        if (++ks == k_steps) {
            ks = 0u;
            ++macro;
            if (t + 1u < t1) {
                step = mm_step_info(mm, t + 1u);
            }
        } else {
            step.ks = ks;
            step.last = (ks + 1u == k_steps);
        }
    }
    wait_tensix(WAIT_PACK);
}

static void run_mvmul16_trisc2() {
    volatile NcDecMailbox &m = mvmul_mb();
    const uint32_t total = m.num_strips;
    const uint32_t rg = m.row_groups;
    const bool row1 = (m.m_rows == 1u);
    const uint32_t act_mode = m.act_mode;
    const bool bf16_out = (act_mode == 1u || act_mode == 3u);
    const uint32_t g_stride = bf16_out ? 256u : 512u;

    uint32_t half = 0u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    for (uint32_t s = 0u; s < total; ++s) {
        while (s >= NC_DEC_OUT_RING_SLOTS && m.out_free <= (s - NC_DEC_OUT_RING_SLOTS)) {
            FENCE();
        }
        const uint32_t slot = s & (NC_DEC_OUT_RING_SLOTS - 1u);
        const uint32_t out_base = NC_PF_OUT_RING_ADDR + slot * NC_DEC_OUT_RING_STRIDE;

        for (uint32_t g = 0u; g < rg; ++g) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
            set_base_pipelined(L1Base::Pack, out_base + g * g_stride);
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
            pack_post(NC_SEM_EMPTY);
            half ^= 1u;
        }
        wait_tensix(WAIT_PACK);
        m.out_ready = s + 1u;
        FENCE();
    }
    if (bf16_out) {
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_dma_reg(0x001u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 70u));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    }
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void trisc_main() {
    // Hard Law #3 + Blackhole coherence: Disable L1 D-cache (bit 3) & MMIO store-gather (bit 18, inside bit-1 bracket).
    __asm__ volatile("csrrsi x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw\n\t"
                     "li t1, 0x40008\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw"
                     :
                     :
                     : "t1", "memory");
    volatile TtMmTriscMailbox &box = mailbox();
    uint32_t seen = box.done;
    for (;;) {
        FENCE();
        const uint32_t seq = box.seq;
        if (seq == seen) {
            continue;
        }
        const uint32_t cmd = box.command;
        if (cmd == TT_MM_TRISC_PARK) {
            box.done = seq;
            FENCE();
            for (;;) {
            }
        }
        if (cmd == TT_MM_TRISC_SETUP) {
            thread_setup_mm();
        } else if (cmd == NC_PF_TRISC_MVMUL16_SETUP) {
            thread_setup_mvmul16();
        } else if (cmd == TT_MM_TRISC_MACRO_INIT) {
#if TT_TRISC_INDEX == 0
            macro_init_trisc0(load_desc());
#endif
        } else if (cmd == TT_MM_TRISC_RUN) {
            const TtMmDesc mm = load_desc();
#if TT_TRISC_INDEX == 0
            run_unpack_mm(mm, box.args[0], box.args[1], box.args[2], box.args[3]);
#elif TT_TRISC_INDEX == 1
            run_math_mm(mm, box.args[1], box.args[2], box.args[3]);
#elif TT_TRISC_INDEX == 2
            run_pack_mm(mm, box.args[0], box.args[1], box.args[2], box.args[3]);
#endif
        } else if (cmd == NC_PF_TRISC_MVMUL16_RUN) {
#if TT_TRISC_INDEX == 0
            run_mvmul16_trisc0();
#elif TT_TRISC_INDEX == 1
            run_mvmul16_trisc1();
#elif TT_TRISC_INDEX == 2
            run_mvmul16_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_DSA_LN_WPROJ) {
#if TT_TRISC_INDEX == 0
            nc_dsa_trisc::run_dsa_ln_wproj_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_dsa_trisc::run_dsa_ln_wproj_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_dsa_trisc::run_dsa_ln_wproj_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_PF_DSA_LN_WPROJ) {
#if TT_TRISC_INDEX == 0
            nc_pf_mixer::run_pf_dsa_ln_wproj_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_mixer::run_pf_dsa_ln_wproj_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_mixer::run_pf_dsa_ln_wproj_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_GDP_DB) {
#if TT_TRISC_INDEX == 0
            nc_gdp_trisc::run_gdp_db_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_gdp_trisc::run_gdp_db_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_gdp_trisc::run_gdp_db_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_GDP_CONV) {
#if TT_TRISC_INDEX == 0
            nc_gdp_trisc::run_gdp_conv_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_gdp_trisc::run_gdp_conv_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_gdp_trisc::run_gdp_conv_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_GDP_QKNORM) {
#if TT_TRISC_INDEX == 0
            nc_gdp_trisc::run_gdp_qknorm_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_gdp_trisc::run_gdp_qknorm_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_gdp_trisc::run_gdp_qknorm_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_GDP_SSM) {
#if TT_TRISC_INDEX == 0
            nc_gdp_trisc::run_gdp_ssm_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_gdp_trisc::run_gdp_ssm_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_gdp_trisc::run_gdp_ssm_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_GDP_ONORM) {
#if TT_TRISC_INDEX == 0
            nc_gdp_trisc::run_gdp_onorm_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_gdp_trisc::run_gdp_onorm_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_gdp_trisc::run_gdp_onorm_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SFPU_WIDE_READ) {
#if TT_TRISC_INDEX == 0
            nc_vec_trisc::run_vec_wide_read_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vec_trisc::run_vec_wide_read_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vec_trisc::run_vec_wide_read_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SFPU_WIDE_WRITE) {
#if TT_TRISC_INDEX == 0
            nc_vec_trisc::run_vec_wide_write_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vec_trisc::run_vec_wide_write_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vec_trisc::run_vec_wide_write_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SFPU_RELU2_BLK) {
#if TT_TRISC_INDEX == 0
            nc_vec_trisc::run_vec_relu2_blk_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vec_trisc::run_vec_relu2_blk_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vec_trisc::run_vec_relu2_blk_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SFPU_MOE_ROUTER) {
#if TT_TRISC_INDEX == 0
            nc_vec_trisc::run_vec_moe_router_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vec_trisc::run_vec_moe_router_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vec_trisc::run_vec_moe_router_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SFPU_REDUCE_NORM) {
#if TT_TRISC_INDEX == 0
            nc_vec_trisc::run_vec_reduce_norm_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vec_trisc::run_vec_reduce_norm_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vec_trisc::run_vec_reduce_norm_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SFPU_AR_SUM) {
#if TT_TRISC_INDEX == 0
            nc_vec_trisc::run_vec_ar_sum_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vec_trisc::run_vec_ar_sum_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vec_trisc::run_vec_ar_sum_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_MOE_GEMM) {
#if TT_TRISC_INDEX == 0
            nc_pf_trisc::run_moe_gemm_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_trisc::run_moe_gemm_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_trisc::run_moe_gemm_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_MOE_GEMM_MT) {
#if TT_TRISC_INDEX == 0
            nc_pf_trisc::run_moe_gemm_mt_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_trisc::run_moe_gemm_mt_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_trisc::run_moe_gemm_mt_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SP_RS_WW) {
#if TT_TRISC_INDEX == 0
            nc_pf_trisc::run_sp_rs_ww_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_trisc::run_sp_rs_ww_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_trisc::run_sp_rs_ww_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SP_WW_WR || cmd == NC_PF_TRISC_SP_WW_WR2) {
            const bool dual = (cmd == NC_PF_TRISC_SP_WW_WR2);
#if TT_TRISC_INDEX == 0
            (void)dual;
            nc_pf_trisc::run_sp_ww_wr_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_trisc::run_sp_ww_wr_trisc1(dual);
#elif TT_TRISC_INDEX == 2
            nc_pf_trisc::run_sp_ww_wr_trisc2(dual);
#endif
        } else if (cmd == NC_PF_TRISC_GDP_DB_ABLK) {
#if TT_TRISC_INDEX == 0
            nc_pf_trisc::run_gdp_db_ablk_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_trisc::run_gdp_db_ablk_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_trisc::run_gdp_db_ablk_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_SP_WR_BLK) {
#if TT_TRISC_INDEX == 0
            nc_pf_trisc::run_sp_wr_blk_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_trisc::run_sp_wr_blk_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_trisc::run_sp_wr_blk_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_PF_WR_MATCH) {
#if TT_TRISC_INDEX == 0
            nc_vec_trisc::run_vec_wide_read_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_trisc::run_pf_wr_match_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vec_trisc::run_vec_wide_read_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_MOE_EXP_RED) {
#if TT_TRISC_INDEX == 0
            nc_pf_trisc::run_moe_exp_red_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_trisc::run_moe_exp_red_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_trisc::run_moe_exp_red_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_GDP_WY_P1) {
#if TT_TRISC_INDEX == 0
            nc_pf_mixer::run_gdp_wy_p1_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_mixer::run_gdp_wy_p1_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_mixer::run_gdp_wy_p1_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_GDP_WY_P2) {
#if TT_TRISC_INDEX == 0
            nc_pf_mixer::run_gdp_wy_p2_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_mixer::run_gdp_wy_p2_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_mixer::run_gdp_wy_p2_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_DSA_IDX_BMM) {
#if TT_TRISC_INDEX == 0
            nc_pf_mixer::run_dsa_idx_bmm_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_mixer::run_dsa_idx_bmm_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_mixer::run_dsa_idx_bmm_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_DSA_MQA_FAST) {
#if TT_TRISC_INDEX == 0
            nc_pf_mixer::run_dsa_mqa_fast_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_mixer::run_dsa_mqa_fast_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_mixer::run_dsa_mqa_fast_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_DSA_BFP8_PACK) {
#if TT_TRISC_INDEX == 0
            nc_pf_mixer::run_dsa_bfp8_pack_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_mixer::run_dsa_bfp8_pack_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_mixer::run_dsa_bfp8_pack_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_DSA_IDX_BMM_64) {
#if TT_TRISC_INDEX == 0
            nc_pf_mixer::run_dsa_idx_bmm_64_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_mixer::run_dsa_idx_bmm_64_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_mixer::run_dsa_idx_bmm_64_trisc2();
#endif
        } else if (cmd == NC_PF_TRISC_DSA_MQA_G16) {
#if TT_TRISC_INDEX == 0
            nc_pf_mixer::run_dsa_mqa_g16_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_pf_mixer::run_dsa_mqa_g16_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_pf_mixer::run_dsa_mqa_g16_trisc2();
#endif
        }
        FENCE();
        seen = seq;
        box.done = seq;
        FENCE();
    }
}
