// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 3-TRISC worker firmware (compiled with -DTT_TRISC_INDEX=0,1,2 -DTT_MM_PREFILL_LAYOUT) for Stage 6 overlay_vision:
//   - TT_MM_TRISC_*            : 2D-multicast 64x64 dense GEMM (BF16/BFP8, HiFi2/HiFi3/fid_step2,
//                                FP32 output for L29.w2, fused SFPU GELU_tanh for adapter.w_in!)
//   - NC_VIS_TRISC_FLASH_ATTN  : 4-KV super-step O0+O1 Bidirectional FlashAttention (H=16, D=128)
//   - NC_VIS_TRISC_ROPE_BFP8   : 32-lane SFPU 2D interleaved RoPE + Q 1/sqrt(128) + HW RNE PACR BFP8 K/V
//   - NC_VIS_TRISC_RMSNORM     : Fused FP32 residual add (BF16 or FP32 dX) + exact FP32 RMSNorm -> RNE BF16
//   - NC_VIS_TRISC_SWIGLU_BLK  : 64x64 A_blk native SFPU SwiGLU (silu(w1) * w3)
//   - NC_VIS_TRISC_AR_SUM      : 4-way TP=4 AllReduce sum (BF16->BF16 and FP32->FP32)
// Hard Law #3/#5 compliant: TRISC D-cache & store-gather disabled; full Tensix register clear on setup.
#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "mm_bench.h"
#include "nc_fw_common.h"
#include "nc_vis_ops.h"

static_assert(TT_TRISC_INDEX < 3u);

#define NC_TRISC_IDX TT_TRISC_INDEX
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "nc_vis_elem_trisc.h"
#include "nc_vis_trisc.h"
#pragma GCC diagnostic pop

namespace {

constexpr uint32_t end_stay = 7u;
constexpr uint32_t end_half1 = 5u;
constexpr uint32_t end_half0 = 1u;

static inline volatile TtMmTriscMailbox &mailbox() {
    return *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(TT_TRISC_INDEX);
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
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
        set_base_pipelined(L1Base::Unpack0, mm.partials + b * TT_MM_FP32_BLOCK_BYTES + part * 8192u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 1024u * half + 512u * part));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    unpack0_mode(mm, false);
    tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_UNPACK0));
    tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_LOADED));
}

static void run_unpack_mm(const TtMmDesc &mm, uint32_t seq, uint32_t t0, uint32_t t1, uint32_t half) {
    const volatile TtMmSync &sync = sync_block();
    uint32_t starved = 0u;
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t w0 = wall_clock();
        while (!mm_reached(sync.a_ready.value, seq, t + 1u) || !mm_reached(sync.w_ready.value, seq, t + 1u)) {
            FENCE();
        }
        starved += wall_clock() - w0;

        const MmStep step = mm_step_info(mm, t);
        const Reloads reloads = step_reloads(mm, step);
        const uint32_t slot = t & 1u;

        uint32_t q = 0u;
        for (uint32_t j = 0u; j < step.nc; ++j) {
            const uint32_t w_base = mm.w_slots + (slot * mm.nb + j) * mm.w_block_bytes;
            if (!is_reloading(reloads, q)) {
                tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
                set_base_pipelined(L1Base::Unpack0, w_base);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
            }
            for (uint32_t i = 0u; i < step.mc; ++i) {
                const uint32_t b = i * mm.nb + j;
                if (is_reloading(reloads, q)) {
                    reload_partial(mm, b, half);
                    tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
                    set_base_pipelined(L1Base::Unpack0, w_base);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                }
                half ^= 1u;
                const uint32_t a_base_idx = (slot * mm.mb + i) * mm.step_faces;
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, a_base_idx));
                for (uint32_t f = 0u; f < mm.step_faces; ++f) {
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                    TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCXY(2u, 0u, 0u, 1u, 0u);
                }
                ++q;
            }
        }
        tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
        tensix_instruction(TT_OP_SETDMAREG(0u, t & TT_MM_SEQ_MASK, 0u, TT_MM_UNPACKED_GPR * 2u));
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

#elif TT_TRISC_INDEX == 1

static inline void math_fill(uint32_t end, uint32_t phases, bool record) {
    for (uint32_t phase = 0u; phase < phases; ++phase) {
        if (record && phase == 0u) {
            TTI_REPLAY(0u, 31u, 1u, 1u);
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

static inline void math_post(uint32_t sem) {
    tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_FPU));
    tensix_instruction(TT_OP_SEMPOST(sem));
}

static void run_math_mm(const TtMmDesc &mm, uint32_t t0, uint32_t t1, uint32_t half) {
    const bool out_f32 = (mm.out_mode & 2u) != 0u;
    const bool out_gelu = (mm.out_mode & 4u) != 0u;
    const bool fid_step2 = (mm.out_mode & 8u) != 0u;
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    tensix_instruction(TT_OP_SETC16(32u, (fid_step2 && mm.phases == 2u) ? 0x4000u : 0x2000u));
    if (half == 0u) {
        tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
    }
    if (out_gelu) {
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        nc_vis_elem::sfpu_init_exp_consts();
    }
    bool record = true;
    for (uint32_t t = t0; t < t1; ++t) {
        const MmStep step = mm_step_info(mm, t);
        const Reloads reloads = step_reloads(mm, step);
        const uint32_t blocks = step.mc * step.nc;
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
            const bool sfpu_rnd = step.last && !out_f32;
            for (uint32_t f = 0u; f < mm.step_faces; ++f) {
                const uint32_t end =
                    (f + 1u < mm.step_faces || sfpu_rnd) ? end_stay : (half ? end_half0 : end_half1);
                math_fill(end, mm.phases, record);
                record = false;
            }
            if (sfpu_rnd) {
                TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
                if (out_gelu) {
                    for (uint32_t g = 0u; g < 64u; ++g) {
                        TTI_SFPLOAD(0u, 3u, 0u, 0u);
                        nc_vis_elem::sfpu_gelu_tanh_l0(false);
                        TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPLOAD(0u, 3u, 0u, 2u);
                        nc_vis_elem::sfpu_gelu_tanh_l0(false);
                        if (g == 63u) {
                            if (half) {
                                TTI_SFPSTORE(0u, 3u, 1u, 2u);
                            } else {
                                TTI_SFPSTORE(0u, 3u, 2u, 2u);
                            }
                        } else {
                            TTI_SFPSTORE(0u, 3u, 2u, 2u);
                        }
                    }
                } else {
                    for (uint32_t g = 0u; g < 63u; ++g) {
                        TTI_SFPLOAD(0u, 3u, 0u, 0u);
                        TTI_SFPLOAD(1u, 3u, 0u, 2u);
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_SFP_STOCH_RND(0u, 0u, 0u, 1u, 1u, 1u);
                        TTI_SFPSTORE(0u, 3u, 0u, 0u);
                        TTI_SFPSTORE(1u, 3u, 2u, 2u);
                    }
                    TTI_SFPLOAD(0u, 3u, 0u, 0u);
                    TTI_SFPLOAD(1u, 3u, 0u, 2u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 1u, 1u, 1u);
                    TTI_SFPSTORE(0u, 3u, 0u, 0u);
                    if (half) {
                        TTI_SFPSTORE(1u, 3u, 1u, 2u);
                    } else {
                        TTI_SFPSTORE(1u, 3u, 2u, 2u);
                    }
                }
                TTI_STALLWAIT(STALL_MATH | STALL_SYNC, WAIT_SFPU);
                TTI_SEMPOST(TT_MM_SEM_FILLED);
            } else {
                math_post(TT_MM_SEM_FILLED);
            }
            if (is_reloading(reloads, q + 1u)) {
                math_post(TT_MM_SEM_RELOAD);
            }
            half ^= 1u;
        }
    }
    TTI_SETC16(32u, 0x2000u);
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

static inline void pack_block(uint32_t addr, uint32_t half, bool acc, AccState &live, bool &rec_pacr) {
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

static void run_pack_mm(const TtMmDesc &mm, uint32_t seq, uint32_t t0, uint32_t t1, uint32_t half) {
    const volatile TtMmSync &sync = sync_block();
    const uint32_t k_steps = mm_k_steps(mm);
    const bool out_f32 = (mm.out_mode & 2u) != 0u;
    const uint32_t stage_blk_b = out_f32 ? TT_MM_FP32_BLOCK_BYTES : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t stage_stride = (mm.stages == mm.partials && k_steps > 1u) ? TT_MM_FP32_BLOCK_BYTES : stage_blk_b;
    AccState live = AccState::unknown;
    bool rec_pacr = true;
    for (uint32_t t = t0; t < t1; ++t) {
        const MmStep step = mm_step_info(mm, t);
        const Reloads reloads = step_reloads(mm, step);
        const bool final_step = step.last;
        const uint32_t macro = final_step ? (t / k_steps) : 0u;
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
            nc_vis_elem::vis_desc().out_ready = mm_tag(seq, macro + 1u);
            FENCE();
        }
    }
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void trisc_main() {
    // Hard Law #3 + Blackhole coherence: Disable L1 D-cache (bit 3) & MMIO store-gather (bit 18).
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
        } else if (cmd == NC_VIS_TRISC_FLASH_ATTN) {
#if TT_TRISC_INDEX == 0
            nc_vis_fa::run_vis_fa_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vis_fa::run_vis_fa_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vis_fa::run_vis_fa_trisc2();
#endif
        } else if (cmd == NC_VIS_TRISC_ROPE_BFP8) {
#if TT_TRISC_INDEX == 0
            nc_vis_elem::run_vis_rope_bfp8_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vis_elem::run_vis_rope_bfp8_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vis_elem::run_vis_rope_bfp8_trisc2();
#endif
        } else if (cmd == NC_VIS_TRISC_RMSNORM) {
#if TT_TRISC_INDEX == 0
            nc_vis_elem::run_vis_rmsnorm_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vis_elem::run_vis_rmsnorm_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vis_elem::run_vis_rmsnorm_trisc2();
#endif
        } else if (cmd == NC_VIS_TRISC_SWIGLU_BLK) {
#if TT_TRISC_INDEX == 0
            nc_vis_elem::run_vis_swiglu_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vis_elem::run_vis_swiglu_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vis_elem::run_vis_swiglu_trisc2();
#endif
        } else if (cmd == NC_VIS_TRISC_AR_SUM) {
#if TT_TRISC_INDEX == 0
            nc_vis_elem::run_vis_ar_sum_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vis_elem::run_vis_ar_sum_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vis_elem::run_vis_ar_sum_trisc2();
#endif
        } else if (cmd == NC_VIS_TRISC_RMSNORM_BLK_P1) {
#if TT_TRISC_INDEX == 0
            nc_vis_elem::run_vis_rmsnorm_blk_p1_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vis_elem::run_vis_rmsnorm_blk_p1_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vis_elem::run_vis_rmsnorm_blk_p1_trisc2();
#endif
        } else if (cmd == NC_VIS_TRISC_RMSNORM_BLK_INV) {
#if TT_TRISC_INDEX == 0
            nc_vis_elem::run_vis_rmsnorm_blk_inv_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vis_elem::run_vis_rmsnorm_blk_inv_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vis_elem::run_vis_rmsnorm_blk_inv_trisc2();
#endif
        } else if (cmd == NC_VIS_TRISC_RMSNORM_BLK_P2) {
#if TT_TRISC_INDEX == 0
            nc_vis_elem::run_vis_rmsnorm_blk_p2_trisc0();
#elif TT_TRISC_INDEX == 1
            nc_vis_elem::run_vis_rmsnorm_blk_p2_trisc1();
#elif TT_TRISC_INDEX == 2
            nc_vis_elem::run_vis_rmsnorm_blk_p2_trisc2();
#endif
        }
        FENCE();
        box.done = seq;
        FENCE();
        seen = seq;
    }
}
