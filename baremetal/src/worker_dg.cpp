// Bare-metal 4-RISC Tensix worker (NCRISC, TRISC0, TRISC1, TRISC2) for DiffusionGemma-26B-A4B-it on Blackhole P150a.
// Zero TT-Metal, zero fdiv/fsqrt/fcvt.w.s/rtz!

#include <cstdint>

#include "ckernel_ops.h"
#include "dg_common.h"
#include "fw.h"
#include "gl_math_rv.h"

#ifndef DG_WORKER_RISC
#error "Define DG_WORKER_RISC to 1(NCRISC), 2(TRISC0), 3(TRISC1), or 4(TRISC2)"
#endif

namespace {

constexpr uint32_t kInstrBufBase = 0xFFE40000u;
constexpr uint32_t kPcBufBase    = 0xFFE80000u;
constexpr uint32_t kCfgBase      = 0xFFEF0000u;

static inline volatile DgMailbox &mb() { return *(volatile DgMailbox *)DG_MB_ADDR; }

static inline uint16_t fast_f32_to_bf16(float f) {
    const uint32_t u = gl_rv::f32_bits(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Exact gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
static inline float fast_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kCoeff       = 0.044715f;
    const float x3 = x * x * x;
    const float z = kSqrt2OverPi * (x + kCoeff * x3);
    // tanh(z) = (1 - exp(-2|z|)) / (1 + exp(-2|z|)) * sign(z)
    const float az = (z < 0.0f) ? -z : z;
    float th;
    if (az >= 10.0f) {
        th = 1.0f;
    } else {
        const float e = gl_rv::fast_expf(-2.0f * az);
        th = (1.0f - e) * gl_rv::fast_rcp(1.0f + e);
    }
    if (z < 0.0f) th = -th;
    return 0.5f * x * (1.0f + th);
}

static inline void w_pack_bfp8_row16(const uint16_t vals[16], uint8_t *exp_out, uint8_t dat_out[16]) {
    uint32_t max_exp = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t e = (vals[i] >> 7) & 0xFFu;
        if ((vals[i] & 0x7FFFu) != 0u && e > max_exp) max_exp = e;
    }
    *exp_out = uint8_t(max_exp);
    if (max_exp == 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) dat_out[i] = 0u;
        return;
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t u = vals[i];
        const uint32_t e = (u >> 7) & 0xFFu;
        if (e == 0u) { dat_out[i] = 0u; continue; }
        const uint32_t shift = (max_exp - e) + 1u;
        if (shift >= 9u) { dat_out[i] = 0u; continue; }
        const uint32_t mag8 = 0x80u | (u & 0x7Fu);
        const uint32_t half = 1u << (shift - 1u);
        uint32_t q = mag8 >> shift;
        const uint32_t rem = mag8 & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        if (q > 127u) q = 127u;
        dat_out[i] = (q != 0u) ? uint8_t(((u >> 8) & 0x80u) | q) : 0u;
    }
}

// Deterministic xorshift32 -> uniform in (1e-6, 1 - 1e-6) -> -log(-log(u)) Gumbel(0,1)
static inline uint32_t xorshift32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static inline float fast_logf(float x) {
    // IEEE-754 log(x) = (e - 127)*ln2 + log(m), m in [1, 2), polynomial on (m-1)/(m+1)
    const uint32_t u = gl_rv::f32_bits(x);
    const int32_t e = int32_t((u >> 23) & 0xFFu) - 127;
    const float m = gl_rv::bits_f32((u & 0x007FFFFFu) | 0x3F800000u);
    const float y = (m - 1.0f) * gl_rv::fast_rcp(m + 1.0f);
    const float y2 = y * y;
    const float lm = 2.0f * y * (1.0f + y2 * (0.33333333f + y2 * (0.20000000f + y2 * 0.14285714f)));
    return float(e) * 0.69314718056f + lm;
}

static inline float gumbel_from_u32(uint32_t r) {
    // Map u32 -> u in [1e-6, 1 - 1e-6]
    const float u = float((r >> 8) | 1u) * (1.0f / 16777216.0f);
    const float neg_log_u = -fast_logf(u);
    return -fast_logf((neg_log_u < 1e-7f) ? 1e-7f : neg_log_u);
}

#if DG_WORKER_RISC >= 2
static inline void tensix_instruction(uint32_t op) {
    *(volatile uint32_t *)kInstrBufBase = op;
}

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {}
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 126u));
    while (!*done) {}
}

#if DG_WORKER_RISC == 3
static inline void sfpu_init_exp_consts() {
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3FB8u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0xAA3Bu)); // log2(e)
    TTI_SFPCONFIG(0u, 11u, 0u);
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x4B40u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x0000u)); // 12582912.0f
    TTI_SFPCONFIG(0u, 12u, 0u);
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3E75u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0xFD25u)); // c2
    TTI_SFPCONFIG(0u, 13u, 0u);
    tensix_instruction(TT_OP_SFPLOADI(0u, 8u, 0x3F31u));
    tensix_instruction(TT_OP_SFPLOADI(0u, 10u, 0x7218u)); // c1 = ln(2)
    TTI_SFPCONFIG(0u, 14u, 0u);
}
#endif

[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u, 47u, 48u, 49u, 50u, 51u, 52u, 53u, 54u};
    for (const uint32_t reg : cleared) tensix_instruction(TT_OP_SETC16(reg, 0u));
    tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
#if DG_WORKER_RISC == 2
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
#elif DG_WORKER_RISC == 3
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SETC16(12u, 0x0000u); TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(14u, 0x0000u); TTI_SETC16(30u, 0x0000u);
    TTI_SETC16(15u, 0x0800u); TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(18u, 0x4010u); TTI_SETC16(34u, 0x0000u);
    TTI_SETC16(16u, 0x8080u); TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u); TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(17u, 0x8080u); TTI_SETC16(33u, 0x8500u);
    TTI_SETC16(13u, 0x8080u); TTI_SETC16(29u, 0x8800u);
    sfpu_init_exp_consts();
#elif DG_WORKER_RISC == 4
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

static inline void wrcfg_reg(uint32_t cfg_reg, uint32_t val) {
    tensix_instruction(TT_OP_SETDMAREG(0u, val & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, val >> 16, 0u, 1u));
    tensix_instruction(TT_OP_WRCFG(0u, 0u, cfg_reg));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    const uint32_t b = l1_addr / 16u - 1u;
    tensix_instruction(TT_OP_SETDMAREG(0u, b & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, b >> 16, 0u, 1u));
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}
#endif

// =========================================================================
// 4-RISC CPU PARALLEL HELPERS (runs on NCRISC=0, TRISC0=1, TRISC1=2, TRISC2=3)
// =========================================================================
static void run_cpu_par() {
    volatile DgMailbox &m = mb();
    const uint32_t wid = DG_WORKER_RISC - 1u; // 0..3
    const uint32_t mode = m.vec_mode;

    if (mode == 0u) {
        // CPU_ZERO_U32: zero m.num_strips u32 words at m.out_base_l1
        auto *dst = (uint32_t *)m.out_base_l1;
        const uint32_t n = m.num_strips;
        for (uint32_t i = wid; i < n; i += 4u) dst[i] = 0u;
    } else if (mode == 1u) {
        // CPU_GEGLU_BF16: paired (gate[p], up[p]) FP32 at m.x_act_addr -> gelu_tanh(gate)*up BF16 at m.out_base_l1
        // m.num_strips = n_pairs, m.num_rows = R_sc (8..64)
        const auto *in_f = (const float *)m.x_act_addr;
        auto *out_b = (uint16_t *)m.out_base_l1;
        const uint32_t n_pairs = m.num_strips;
        const uint32_t R_sc = m.num_rows;
        const uint32_t strip_f = R_sc * 16u;
        for (uint32_t p = 0u; p < n_pairs; ++p) {
            const float *gp = in_f + (p * 2u + 0u) * strip_f;
            const float *up = in_f + (p * 2u + 1u) * strip_f;
            uint16_t *op = out_b + p * strip_f;
            for (uint32_t idx = wid * 4u; idx < strip_f; idx += 16u) {
                op[idx + 0u] = fast_f32_to_bf16(fast_gelu_tanh(gp[idx + 0u]) * up[idx + 0u]);
                op[idx + 1u] = fast_f32_to_bf16(fast_gelu_tanh(gp[idx + 1u]) * up[idx + 1u]);
                op[idx + 2u] = fast_f32_to_bf16(fast_gelu_tanh(gp[idx + 2u]) * up[idx + 2u]);
                op[idx + 3u] = fast_f32_to_bf16(fast_gelu_tanh(gp[idx + 3u]) * up[idx + 3u]);
            }
        }
    } else if (mode == 2u) {
        // CPU_FA_SOFTMAX_CAUSAL: exact online softmax with scaling = 1.0f!
        // x_act_addr = S[4 ks][R_sc][16] FP32
        // out_base_l1 = P[4 ks][R_sc][16] BF16
        // vec_src0 = state (m_bc +0, l_bc +0x1000, a_bc +0x2000)
        // num_strips = n_ks (1..4), num_sub = M_sc, num_rows = R_sc
        // w_ring_slots = pos_sc, w_ring_stride = blk_start, k_tiles = win_len (0=full, 1024=SWA), vec_src1 = is_causal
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
        const uint32_t win_len = m.k_tiles;
        const bool is_causal = (m.vec_src1 != 0u);
        const uint32_t blk_nt = m.vec_out; // valid tokens in this KV block (1..64)

        for (uint32_t r = wid; r < R_sc; r += 4u) {
            if (r >= M_sc) {
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    auto *d32 = (uint32_t *)(p_bf16 + (ks * R_sc + r) * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
                continue;
            }
            const uint32_t q_pos = pos_sc + r;
            const uint32_t min_k = (win_len > 0u && q_pos >= win_len) ? (q_pos + 1u - win_len) : 0u;
            const uint32_t max_k_excl = is_causal ? (q_pos + 1u) : (blk_start + blk_nt);
            const uint32_t k_lo = (min_k > blk_start) ? (min_k - blk_start) : 0u;
            uint32_t k_hi = (max_k_excl > blk_start) ? (max_k_excl - blk_start) : 0u;
            if (k_hi > blk_nt) k_hi = blk_nt;

            if (k_lo >= k_hi) {
                for (uint32_t k = 0u; k < 16u; ++k) a_bc[r * 16u + k] = 1.0f;
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    auto *d32 = (uint32_t *)(p_bf16 + (ks * R_sc + r) * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
                continue;
            }

            float blk_max = -1e30f;
            for (uint32_t ks = 0u; ks < n_ks; ++ks) {
                const uint32_t ks0 = ks * 16u;
                const uint32_t ks1 = ks0 + 16u;
                if (ks1 <= k_lo || ks0 >= k_hi) continue;
                const uint32_t c0 = (k_lo > ks0) ? (k_lo - ks0) : 0u;
                const uint32_t c1 = (k_hi < ks1) ? (k_hi - ks0) : 16u;
                const float *sr = s_out + (ks * R_sc + r) * 16u;
                for (uint32_t c = c0; c < c1; ++c) {
                    if (sr[c] > blk_max) blk_max = sr[c];
                }
            }
            const float old_m = m_bc[r * 16u];
            const float new_m = (blk_max > old_m) ? blk_max : old_m;
            const float alpha = gl_rv::fast_expf(old_m - new_m);
            float sum_p = 0.0f;
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                uint16_t *pr = p_bf16 + (ks * R_sc + r) * 16u;
                const uint32_t ks0 = ks * 16u;
                const uint32_t ks1 = ks0 + 16u;
                if (ks >= n_ks || ks1 <= k_lo || ks0 >= k_hi) {
                    auto *d32 = (uint32_t *)pr;
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                    continue;
                }
                const uint32_t c0 = (k_lo > ks0) ? (k_lo - ks0) : 0u;
                const uint32_t c1 = (k_hi < ks1) ? (k_hi - ks0) : 16u;
                const float *sr = s_out + (ks * R_sc + r) * 16u;
                for (uint32_t c = 0u; c < c0; ++c) pr[c] = 0u;
                for (uint32_t c = c0; c < c1; ++c) {
                    const float p = gl_rv::fast_expf(sr[c] - new_m);
                    sum_p += p;
                    pr[c] = fast_f32_to_bf16(p);
                }
                for (uint32_t c = c1; c < 16u; ++c) pr[c] = 0u;
            }
            const float new_l = l_bc[r * 16u] * alpha + sum_p;
            for (uint32_t k = 0u; k < 16u; ++k) {
                m_bc[r * 16u + k] = new_m;
                l_bc[r * 16u + k] = new_l;
                a_bc[r * 16u + k] = alpha;
            }
        }
    } else if (mode == 3u) {
        // CPU_FA_OACC_PARTIAL: o_acc = o_acc * alpha + pv across num_strips head-dim strips
        const auto *pv = (const float *)m.x_act_addr;
        const auto *a_bc = (const float *)(m.vec_src0 + 0x2000u);
        auto *oa = (float *)m.out_base_l1;
        const uint32_t n_ds = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        for (uint32_t r = wid; r < M_sc; r += 4u) {
            const float al = a_bc[r * 16u];
            for (uint32_t ds = 0u; ds < n_ds; ++ds) {
                const float *p = pv + (ds * R_sc + r) * 16u;
                float *o = oa + (ds * R_sc + r) * 16u;
                for (uint32_t c = 0u; c < 16u; c += 4u) {
                    o[c + 0u] = o[c + 0u] * al + p[c + 0u];
                    o[c + 1u] = o[c + 1u] * al + p[c + 1u];
                    o[c + 2u] = o[c + 2u] * al + p[c + 2u];
                    o[c + 3u] = o[c + 3u] * al + p[c + 3u];
                }
            }
        }
    } else if (mode == 4u) {
        // CPU_LMH_SOFTCAP_STATS: process a chunk of n_strips vocab strips x M_sc rows!
        // x_act_addr = logits[n_strips][R_sc][16] FP32
        // vec_src0 = per-row accumulator array at L1: [R_sc] of {max_v, sum_exp, sum_x_exp, argmax_id, gumbel_id, gumbel_val, top8_id[8], top8_val[8]} (22 u32/f32 = 88 B/row)
        // num_strips = n_strips, num_sub = M_sc, num_rows = R_sc
        // w_ring_slots = base_strip_global (global strip index * 8 + bank -> vocab_id = (g_strip * 16 + c))
        // w_ring_stride = bank, k_tiles = rng_seed, vec_src1 = bits of inv_temperature
        const auto *lg = (const float *)m.x_act_addr;
        const uint32_t n_st = m.num_strips;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        const uint32_t s_start = m.w_ring_slots;
        const uint32_t bank = m.w_ring_stride;
        const uint32_t seed0 = m.k_tiles;
        const bool mask_eos = (m.vec_out != 0u);

        struct alignas(64) RowAcc {
            float max_v;
            float sum_exp;
            float sum_x_exp;
            uint32_t argmax_id;
            uint32_t gumbel_id;
            float gumbel_val;
            uint32_t top_id[8];
            float top_val[8];
            uint32_t pad[10];
        };
        static_assert(sizeof(RowAcc) == 128, "RowAcc must be 128B");
        auto *accs = (RowAcc *)m.vec_src0;
        for (uint32_t r = wid; r < M_sc; r += 4u) {
            RowAcc &A = accs[r];
            float max_v = A.max_v;
            float sum_exp = A.sum_exp;
            float sum_x_exp = A.sum_x_exp;
            uint32_t argmax_id = A.argmax_id;
            uint32_t gumbel_id = A.gumbel_id;
            float gumbel_val = A.gumbel_val;
            float top7 = A.top_val[7];
            const uint32_t r_seed = seed0 ^ (r * 0x9E3779B9u);

            for (uint32_t s = 0u; s < n_st; ++s) {
                const uint32_t v_base = ((s_start + s) * 8u + bank) * 16u;
                float *row_mut = (float *)lg + (s * R_sc + r) * 16u;
                if (mask_eos && v_base < 128u) {
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const uint32_t vid = v_base + c;
                        if (vid == 0u || vid == 1u || vid == 50u || vid == 106u) row_mut[c] = -1e30f;
                    }
                }
                const float *row = row_mut;

                // Fast register-only max scan over 16 logits (updates max_v at most ONCE per strip!)
                float rmax = row[0];
                uint32_t rmax_c = 0u;
                for (uint32_t c = 1u; c < 16u; ++c) {
                    const float v = row[c];
                    if (v > rmax) { rmax = v; rmax_c = c; }
                }
                if (rmax > max_v) {
                    const float d = max_v - rmax;
                    const float alpha = (d > -14.0f) ? gl_rv::fast_expf(d) : 0.0f;
                    sum_exp *= alpha;
                    sum_x_exp *= alpha;
                    max_v = rmax;
                    argmax_id = v_base + rmax_c;
                }
                const float exp_thresh = max_v - 11.5f;
                const float gum_thresh = gumbel_val - 10.5f;
                const bool need_any_exp = (rmax > exp_thresh);
                const bool need_any_gum = (gumbel_val < -1e20f) || (rmax > gum_thresh);
                const bool need_any_top = (rmax > top7);

                if (need_any_exp || need_any_gum || need_any_top) {
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const float sc = row[c];
                        if (sc > exp_thresh) {
                            const float e = gl_rv::fast_expf(sc - max_v);
                            sum_exp += e;
                            sum_x_exp += sc * e;
                        }
                        if (gumbel_val < -1e20f || sc > gum_thresh) {
                            const uint32_t vid = v_base + c;
                            const uint32_t h = xorshift32(r_seed ^ (vid * 0x85EBCA6Bu));
                            const float gv = sc + gumbel_from_u32(h);
                            if (gv > gumbel_val) {
                                gumbel_val = gv;
                                gumbel_id = vid;
                            }
                        }
                        if (sc > top7) {
                            uint32_t pos = 7u;
                            while (pos > 0u && sc > A.top_val[pos - 1u]) {
                                A.top_val[pos] = A.top_val[pos - 1u];
                                A.top_id[pos] = A.top_id[pos - 1u];
                                --pos;
                            }
                            A.top_val[pos] = sc;
                            A.top_id[pos] = v_base + c;
                            top7 = A.top_val[7];
                        }
                    }
                }
            }
            A.max_v = max_v;
            A.sum_exp = sum_exp;
            A.sum_x_exp = sum_x_exp;
            A.argmax_id = argmax_id;
            A.gumbel_id = gumbel_id;
            A.gumbel_val = gumbel_val;
        }
    } else if (mode == 5u) {
        // CPU_TRANSPOSE_BF16: row-major [B_e, k_tiles*16] BF16 at x_act_addr -> tiled [k_tiles, R_e, 16] BF16 at out_base_l1
        const auto *src32 = (const uint32_t *)m.x_act_addr;
        auto *dst32 = (uint32_t *)m.out_base_l1;
        const uint32_t kt_n = m.k_tiles;
        const uint32_t B_e = m.num_sub;
        const uint32_t R_e = m.num_rows;
        const uint32_t row_u32 = kt_n * 8u;
        for (uint32_t kt = wid; kt < kt_n; kt += 4u) {
            uint32_t *d_kt = dst32 + kt * R_e * 8u;
            for (uint32_t lr = 0u; lr < B_e; ++lr) {
                const uint32_t *s = src32 + lr * row_u32 + kt * 8u;
                uint32_t *d = d_kt + lr * 8u;
                d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
                d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
            }
            for (uint32_t lr = B_e; lr < R_e; ++lr) {
                uint32_t *d = d_kt + lr * 8u;
                d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
                d[4] = 0u; d[5] = 0u; d[6] = 0u; d[7] = 0u;
            }
        }
    } else if (mode == 6u) {
        // CPU_FA_QPREP: 4-RISC parallel Q RMSNorm + RoPE + BF16 tile pack!
        // x_act_addr = Q_raw[M_sc][hd] FP32, w_base_l1 = rcos_sin[M_sc][2*rope_ang] FP32
        // vec_src0 = qn_w[hd] FP32, out_base_l1 = q_tile[hd_t][R_sc][16] BF16
        // num_sub = M_sc, num_rows = R_sc, k_tiles = hd_t, vec_src1 = rope_ang, vec_out = f32_bits(inv_hd)
        const auto *q_raw = (const float *)m.x_act_addr;
        const auto *rcos_all = (const float *)m.w_base_l1;
        const auto *qn_w = (const float *)m.vec_src0;
        auto *q_tile = (uint16_t *)m.out_base_l1;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        const uint32_t hd_t = m.k_tiles;
        const uint32_t hd = hd_t << 4;
        const uint32_t rope_ang = m.vec_src1;
        const uint32_t rope_half = hd >> 1;
        const float inv_hd = gl_rv::bits_f32(m.vec_out);
        float qf[512];
        for (uint32_t lr = wid; lr < R_sc; lr += 4u) {
            if (lr >= M_sc) {
                for (uint32_t ds = 0u; ds < hd_t; ++ds) {
                    auto *d32 = (uint32_t *)(q_tile + (ds * R_sc + lr) * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
                continue;
            }
            const float *src = q_raw + lr * hd;
            float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            for (uint32_t d = 0u; d < hd; d += 4u) {
                const float v0 = src[d + 0u], v1 = src[d + 1u], v2 = src[d + 2u], v3 = src[d + 3u];
                sq0 += v0 * v0; sq1 += v1 * v1; sq2 += v2 * v2; sq3 += v3 * v3;
            }
            const float irq = gl_rv::fast_rsqrt(((sq0 + sq1) + (sq2 + sq3)) * inv_hd + 1e-6f);
            for (uint32_t d = 0u; d < hd; d += 4u) {
                qf[d + 0u] = src[d + 0u] * irq * qn_w[d + 0u];
                qf[d + 1u] = src[d + 1u] * irq * qn_w[d + 1u];
                qf[d + 2u] = src[d + 2u] * irq * qn_w[d + 2u];
                qf[d + 3u] = src[d + 3u] * irq * qn_w[d + 3u];
            }
            const float *cs_p = rcos_all + lr * (rope_ang * 2u);
            const float *sn_p = cs_p + rope_ang;
            for (uint32_t d = 0u; d < rope_ang; ++d) {
                const float x1 = qf[d], x2 = qf[rope_half + d];
                qf[d] = x1 * cs_p[d] - x2 * sn_p[d];
                qf[rope_half + d] = x2 * cs_p[d] + x1 * sn_p[d];
            }
            for (uint32_t ds = 0u; ds < hd_t; ++ds) {
                uint16_t *dst = q_tile + (ds * R_sc + lr) * 16u;
                const float *qp = qf + ds * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    dst[k + 0u] = fast_f32_to_bf16(qp[k + 0u]);
                    dst[k + 1u] = fast_f32_to_bf16(qp[k + 1u]);
                    dst[k + 2u] = fast_f32_to_bf16(qp[k + 2u]);
                    dst[k + 3u] = fast_f32_to_bf16(qp[k + 3u]);
                }
            }
        }
    } else if (mode == 7u) {
        // CPU_FA_ONORM: 4-RISC parallel O_acc * inv_l -> BF16 pack!
        // x_act_addr = oa[hd_t][R_sc][16] FP32, vec_src0 = l_bc[R_sc][16] FP32, out_base_l1 = ob[hd_t][R_sc][16] BF16
        const auto *oa = (const float *)m.x_act_addr;
        const auto *l_bc = (const float *)m.vec_src0;
        auto *ob = (uint16_t *)m.out_base_l1;
        const uint32_t hd_t = m.k_tiles;
        const uint32_t M_sc = m.num_sub;
        const uint32_t R_sc = m.num_rows;
        for (uint32_t lr = wid; lr < R_sc; lr += 4u) {
            if (lr >= M_sc) {
                for (uint32_t ds = 0u; ds < hd_t; ++ds) {
                    auto *d32 = (uint32_t *)(ob + (ds * R_sc + lr) * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) d32[k] = 0u;
                }
                continue;
            }
            const float lv = l_bc[lr * 16u];
            const float inv_l = (lv > 0.0f) ? gl_rv::fast_rcp(lv) : 0.0f;
            for (uint32_t ds = 0u; ds < hd_t; ++ds) {
                const float *src = oa + (ds * R_sc + lr) * 16u;
                uint16_t *dst = ob + (ds * R_sc + lr) * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    dst[k + 0u] = fast_f32_to_bf16(src[k + 0u] * inv_l);
                    dst[k + 1u] = fast_f32_to_bf16(src[k + 1u] * inv_l);
                    dst[k + 2u] = fast_f32_to_bf16(src[k + 2u] * inv_l);
                    dst[k + 3u] = fast_f32_to_bf16(src[k + 3u] * inv_l);
                }
            }
        }
    } else if (mode == 8u) {
        // CPU_KV_PACK: 4-RISC parallel K/V RMSNorm + RoPE + BFP8 pack across n_my rows!
        // x_act_addr = K_raw[n_my][hd] FP32, w_base_l1 = V_raw[n_my][hd] FP32 (or 0 if is_fa -> V=K)
        // vec_src0 = kn_w[hd] FP32, w_ring_slots = RoPE[n_my][2*rope_ang] FP32
        // out_base_l1 = packed[n_my * hd_t * 64 B] (k_exp +0, k_dat +16, v_exp +32, v_dat +48)
        // num_sub = n_my, k_tiles = hd_t, vec_src1 = rope_ang, vec_out = f32_bits(inv_hd)
        const auto *k_raw = (const float *)m.x_act_addr;
        const auto *v_raw = (const float *)m.w_base_l1;
        const auto *kn_w = (const float *)m.vec_src0;
        const auto *rcos_all = (const float *)m.w_ring_slots;
        auto *out_b = (uint8_t *)m.out_base_l1;
        const uint32_t n_my = m.num_sub;
        const uint32_t hd_t = m.k_tiles;
        const uint32_t hd = hd_t << 4;
        const uint32_t rope_ang = m.vec_src1;
        const uint32_t rope_half = hd >> 1;
        const float inv_hd = gl_rv::bits_f32(m.vec_out);
        const bool is_fa = (m.w_base_l1 == 0u);
        uint16_t tmp_k[16], tmp_v[16];
        for (uint32_t j = wid; j < n_my; j += 4u) {
            const float *ks = k_raw + j * hd;
            const float *vs = is_fa ? ks : (v_raw + j * hd);
            float sk0 = 0.0f, sk1 = 0.0f, sv0 = 0.0f, sv1 = 0.0f;
            if (is_fa) {
                for (uint32_t d = 0u; d < hd; d += 4u) {
                    const float k0 = ks[d + 0u], k1 = ks[d + 1u], k2 = ks[d + 2u], k3 = ks[d + 3u];
                    sk0 += k0 * k0 + k2 * k2;
                    sk1 += k1 * k1 + k3 * k3;
                }
                sv0 = sk0; sv1 = sk1;
            } else {
                for (uint32_t d = 0u; d < hd; d += 2u) {
                    const float k0 = ks[d], k1 = ks[d + 1u];
                    const float v0 = vs[d], v1 = vs[d + 1u];
                    sk0 += k0 * k0; sk1 += k1 * k1;
                    sv0 += v0 * v0; sv1 += v1 * v1;
                }
            }
            const float irk = gl_rv::fast_rsqrt((sk0 + sk1) * inv_hd + 1e-6f);
            const float irv = is_fa ? irk : gl_rv::fast_rsqrt((sv0 + sv1) * inv_hd + 1e-6f);
            const float *cs_p = rcos_all + j * (rope_ang * 2u);
            const float *sn_p = cs_p + rope_ang;
            // Register-only norm + RoPE + BF16 conversion (ZERO uncached L1 kf/vf round-trip!)
            for (uint32_t ds = 0u; ds < hd_t; ++ds) {
                const uint32_t d0 = ds << 4;
                if (d0 < rope_ang) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t d = d0 + k;
                        const float x1 = ks[d] * irk * kn_w[d];
                        const float x2 = ks[rope_half + d] * irk * kn_w[rope_half + d];
                        tmp_k[k] = fast_f32_to_bf16(x1 * cs_p[d] - x2 * sn_p[d]);
                        tmp_v[k] = fast_f32_to_bf16(vs[d] * irv);
                    }
                } else if (d0 >= rope_half && d0 < rope_half + rope_ang) {
                    const uint32_t r0 = d0 - rope_half;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t d = d0 + k;
                        const uint32_t rd = r0 + k;
                        const float x1 = ks[rd] * irk * kn_w[rd];
                        const float x2 = ks[d] * irk * kn_w[d];
                        tmp_k[k] = fast_f32_to_bf16(x2 * cs_p[rd] + x1 * sn_p[rd]);
                        tmp_v[k] = fast_f32_to_bf16(vs[d] * irv);
                    }
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t d = d0 + k;
                        tmp_k[k] = fast_f32_to_bf16(ks[d] * irk * kn_w[d]);
                        tmp_v[k] = fast_f32_to_bf16(vs[d] * irv);
                    }
                }
                if (m.num_rows == 2u) {
                    // Direct 8-row half-chunk coalesced decoder layout (64B-aligned exp + 128B data)!
                    const uint32_t hr_off = m.w_ring_stride & 8u;
                    const uint32_t ve_align = m.w_ring_stride & 63u;
                    const uint32_t ke_align = ((ds & 3u) * 16u) + hr_off;
                    uint8_t *ke_p = out_b + 0x0000u + ds * 64u + ke_align + j;
                    uint8_t *kd_p = out_b + 0x2000u + ds * 128u + j * 16u;
                    uint8_t *ve_p = out_b + 0x4000u + ds * 64u + ve_align + j;
                    uint8_t *vd_p = out_b + 0x6000u + ds * 128u + j * 16u;
                    w_pack_bfp8_row16(tmp_k, ke_p, kd_p);
                    w_pack_bfp8_row16(tmp_v, ve_p, vd_p);
                } else if (m.num_rows == 1u) {
                    // Direct coalesced decoder layout: kKOut (+0), kVEOut (+0x4000), kVDOut (+0x6000) — ZERO BRISC copy!
                    const uint32_t ve_align = m.w_ring_stride;
                    uint8_t *ke_p = out_b + ds * 16u + j;
                    uint8_t *kd_p = out_b + hd_t * 16u + ds * 256u + j * 16u;
                    uint8_t *ve_p = out_b + 0x4000u + ds * 64u + ve_align + j;
                    uint8_t *vd_p = out_b + 0x6000u + ds * 256u + j * 16u;
                    w_pack_bfp8_row16(tmp_k, ke_p, kd_p);
                    w_pack_bfp8_row16(tmp_v, ve_p, vd_p);
                } else {
                    uint8_t *ob = out_b + (j * hd_t + ds) * 64u;
                    w_pack_bfp8_row16(tmp_k, ob + 0u, ob + 16u);
                    w_pack_bfp8_row16(tmp_v, ob + 32u, ob + 48u);
                }
            }
        }
    } else if (mode == 9u) {
        // CPU_RMSNORM_ROWS: 1 worker per row (wid < n_my <= 3) — zero cross-RISC sync, 3x faster RMSNorm!
        // num_strips = sub_mode: 0=to_bf16, 1=post_f32, 2=fused_3a, 3=fused_3c
        // num_sub = n_my (<= 3), k_tiles = flags (bit0: with_scale, bit1: has_add)
        // x_act_addr = xf_all[n_my][2816], w_base_l1 = af_all or h1f_all, out_base_l1 = out0_all
        // w_ring_slots = out1_all (for 3a) or resf_all (for 3c), vec_src0 = nw0, vec_src1 = nw1, vec_out = f32_bits(scale)
        const uint32_t sub_mode = m.num_strips;
        const uint32_t n_my = m.num_sub;
        const float kInvDimW = 1.0f / 2816.0f;
        const float kRmsEpsW = 1e-6f;
        for (uint32_t j = wid; j < n_my; j += 4u) {
            if (sub_mode == 0u) {
                const float *xf = (const float *)m.x_act_addr + j * DG_DIM;
                uint16_t *xb = (uint16_t *)m.out_base_l1 + j * DG_DIM;
                const float *nw = (const float *)m.vec_src0;
                const bool with_scale = (m.k_tiles & 1u) != 0u;
                const float extra_mul = gl_rv::bits_f32(m.vec_out);
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    s0 += xf[d + 0u] * xf[d + 0u]; s1 += xf[d + 1u] * xf[d + 1u];
                    s2 += xf[d + 2u] * xf[d + 2u]; s3 += xf[d + 3u] * xf[d + 3u];
                }
                const float ir = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInvDimW + kRmsEpsW) * extra_mul;
                if (with_scale) {
                    for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                        xb[d + 0u] = fast_f32_to_bf16(xf[d + 0u] * ir * nw[d + 0u]);
                        xb[d + 1u] = fast_f32_to_bf16(xf[d + 1u] * ir * nw[d + 1u]);
                        xb[d + 2u] = fast_f32_to_bf16(xf[d + 2u] * ir * nw[d + 2u]);
                        xb[d + 3u] = fast_f32_to_bf16(xf[d + 3u] * ir * nw[d + 3u]);
                    }
                } else {
                    for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                        xb[d + 0u] = fast_f32_to_bf16(xf[d + 0u] * ir);
                        xb[d + 1u] = fast_f32_to_bf16(xf[d + 1u] * ir);
                        xb[d + 2u] = fast_f32_to_bf16(xf[d + 2u] * ir);
                        xb[d + 3u] = fast_f32_to_bf16(xf[d + 3u] * ir);
                    }
                }
            } else if (sub_mode == 1u) {
                float *xf = (float *)m.x_act_addr + j * DG_DIM;
                const float *af = (const float *)m.w_base_l1 + j * DG_DIM;
                const float *nw = (const float *)m.vec_src0;
                const bool with_scale = (m.k_tiles & 1u) != 0u;
                const bool has_add = (m.k_tiles & 2u) != 0u;
                const float scale_out = gl_rv::bits_f32(m.vec_out);
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    s0 += xf[d + 0u] * xf[d + 0u]; s1 += xf[d + 1u] * xf[d + 1u];
                    s2 += xf[d + 2u] * xf[d + 2u]; s3 += xf[d + 3u] * xf[d + 3u];
                }
                const float ir = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInvDimW + kRmsEpsW);
                if (has_add) {
                    if (with_scale) {
                        for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                            xf[d + 0u] = (af[d + 0u] + xf[d + 0u] * ir * nw[d + 0u]) * scale_out;
                            xf[d + 1u] = (af[d + 1u] + xf[d + 1u] * ir * nw[d + 1u]) * scale_out;
                            xf[d + 2u] = (af[d + 2u] + xf[d + 2u] * ir * nw[d + 2u]) * scale_out;
                            xf[d + 3u] = (af[d + 3u] + xf[d + 3u] * ir * nw[d + 3u]) * scale_out;
                        }
                    } else {
                        for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                            xf[d + 0u] = (af[d + 0u] + xf[d + 0u] * ir) * scale_out;
                            xf[d + 1u] = (af[d + 1u] + xf[d + 1u] * ir) * scale_out;
                            xf[d + 2u] = (af[d + 2u] + xf[d + 2u] * ir) * scale_out;
                            xf[d + 3u] = (af[d + 3u] + xf[d + 3u] * ir) * scale_out;
                        }
                    }
                } else {
                    if (with_scale) {
                        for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                            xf[d + 0u] = (xf[d + 0u] * ir * nw[d + 0u]) * scale_out;
                            xf[d + 1u] = (xf[d + 1u] * ir * nw[d + 1u]) * scale_out;
                            xf[d + 2u] = (xf[d + 2u] * ir * nw[d + 2u]) * scale_out;
                            xf[d + 3u] = (xf[d + 3u] * ir * nw[d + 3u]) * scale_out;
                        }
                    } else {
                        for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                            xf[d + 0u] = (xf[d + 0u] * ir) * scale_out;
                            xf[d + 1u] = (xf[d + 1u] * ir) * scale_out;
                            xf[d + 2u] = (xf[d + 2u] * ir) * scale_out;
                            xf[d + 3u] = (xf[d + 3u] * ir) * scale_out;
                        }
                    }
                }
            } else if (sub_mode == 2u) {
                const float *xf = (const float *)m.x_act_addr + j * DG_DIM;
                uint16_t *xb_r = (uint16_t *)m.out_base_l1 + j * DG_DIM;
                uint16_t *xb_m = (uint16_t *)m.w_ring_slots + j * DG_DIM;
                const float *rw = (const float *)m.vec_src0;
                const float *mw = (const float *)m.vec_src1;
                const float inv_sqrt_d = gl_rv::bits_f32(m.vec_out);
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    s0 += xf[d + 0u] * xf[d + 0u]; s1 += xf[d + 1u] * xf[d + 1u];
                    s2 += xf[d + 2u] * xf[d + 2u]; s3 += xf[d + 3u] * xf[d + 3u];
                }
                const float ir_m = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInvDimW + kRmsEpsW);
                const float ir_r = ir_m * inv_sqrt_d;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    const float x0 = xf[d + 0u], x1 = xf[d + 1u], x2 = xf[d + 2u], x3 = xf[d + 3u];
                    xb_r[d + 0u] = fast_f32_to_bf16(x0 * ir_r * rw[d + 0u]);
                    xb_r[d + 1u] = fast_f32_to_bf16(x1 * ir_r * rw[d + 1u]);
                    xb_r[d + 2u] = fast_f32_to_bf16(x2 * ir_r * rw[d + 2u]);
                    xb_r[d + 3u] = fast_f32_to_bf16(x3 * ir_r * rw[d + 3u]);
                    xb_m[d + 0u] = fast_f32_to_bf16(x0 * ir_m * mw[d + 0u]);
                    xb_m[d + 1u] = fast_f32_to_bf16(x1 * ir_m * mw[d + 1u]);
                    xb_m[d + 2u] = fast_f32_to_bf16(x2 * ir_m * mw[d + 2u]);
                    xb_m[d + 3u] = fast_f32_to_bf16(x3 * ir_m * mw[d + 3u]);
                }
            } else if (sub_mode == 3u) {
                const float *h2f = (const float *)m.x_act_addr + j * DG_DIM;
                float *h1f = (float *)m.w_base_l1 + j * DG_DIM;
                float *resf = (float *)m.w_ring_slots + j * DG_DIM;
                const float *nw2 = (const float *)m.vec_src0;
                const float *nwf = (const float *)m.vec_src1;
                const float l_sc = gl_rv::bits_f32(m.vec_out);
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    s0 += h2f[d + 0u] * h2f[d + 0u]; s1 += h2f[d + 1u] * h2f[d + 1u];
                    s2 += h2f[d + 2u] * h2f[d + 2u]; s3 += h2f[d + 3u] * h2f[d + 3u];
                }
                const float ir2 = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInvDimW + kRmsEpsW);
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    const float v0 = h1f[d + 0u] + h2f[d + 0u] * ir2 * nw2[d + 0u];
                    const float v1 = h1f[d + 1u] + h2f[d + 1u] * ir2 * nw2[d + 1u];
                    const float v2 = h1f[d + 2u] + h2f[d + 2u] * ir2 * nw2[d + 2u];
                    const float v3 = h1f[d + 3u] + h2f[d + 3u] * ir2 * nw2[d + 3u];
                    h1f[d + 0u] = v0; h1f[d + 1u] = v1; h1f[d + 2u] = v2; h1f[d + 3u] = v3;
                    t0 += v0 * v0; t1 += v1 * v1; t2 += v2 * v2; t3 += v3 * v3;
                }
                const float irf = gl_rv::fast_rsqrt(((t0 + t1) + (t2 + t3)) * kInvDimW + kRmsEpsW);
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    resf[d + 0u] = (resf[d + 0u] + h1f[d + 0u] * irf * nwf[d + 0u]) * l_sc;
                    resf[d + 1u] = (resf[d + 1u] + h1f[d + 1u] * irf * nwf[d + 1u]) * l_sc;
                    resf[d + 2u] = (resf[d + 2u] + h1f[d + 2u] * irf * nwf[d + 2u]) * l_sc;
                    resf[d + 3u] = (resf[d + 3u] + h1f[d + 3u] * irf * nwf[d + 3u]) * l_sc;
                }
            } else if (sub_mode == 4u) {
                // Mega-Fusion A: post_attn_ln + res_add + pre_ff_ln + router_scale + pre_ff_ln2 in ONE pass!
                // x_act_addr = tmp_all (X_TMP), w_base_l1 = res_all (X_RES in/out)
                // out_base_l1 = ff1_all (BF16), w_ring_slots = rtr_all (BF16), w_ring_stride = moe_all (BF16)
                // vec_src0 = DG_AUX_L1_ADDR (+0: pa, +0x3000: ff1, +0x6000: rtr, +0x9000: ff2), vec_out = f32_bits(kInvSqrtDim)
                const float *tmpf = (const float *)m.x_act_addr + j * DG_DIM;
                float *resf = (float *)m.w_base_l1 + j * DG_DIM;
                uint16_t *ff1b = (uint16_t *)m.out_base_l1 + j * DG_DIM;
                uint16_t *rtrb = (uint16_t *)m.w_ring_slots + j * DG_DIM;
                uint16_t *moeb = (uint16_t *)m.w_ring_stride + j * DG_DIM;
                const uint32_t nb = m.vec_src0;
                const float *nw_pa  = (const float *)(nb + 0x0000u);
                const float *nw_ff1 = (const float *)(nb + 0x3000u);
                const float *nw_rtr = (const float *)(nb + 0x6000u);
                const float *nw_ff2 = (const float *)(nb + 0x9000u);
                const float inv_sqrt_d = gl_rv::bits_f32(m.vec_out);

                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    s0 += tmpf[d + 0u] * tmpf[d + 0u]; s1 += tmpf[d + 1u] * tmpf[d + 1u];
                    s2 += tmpf[d + 2u] * tmpf[d + 2u]; s3 += tmpf[d + 3u] * tmpf[d + 3u];
                }
                const float ir_pa = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInvDimW + kRmsEpsW);
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    const float v0 = resf[d + 0u] + tmpf[d + 0u] * ir_pa * nw_pa[d + 0u];
                    const float v1 = resf[d + 1u] + tmpf[d + 1u] * ir_pa * nw_pa[d + 1u];
                    const float v2 = resf[d + 2u] + tmpf[d + 2u] * ir_pa * nw_pa[d + 2u];
                    const float v3 = resf[d + 3u] + tmpf[d + 3u] * ir_pa * nw_pa[d + 3u];
                    resf[d + 0u] = v0; resf[d + 1u] = v1; resf[d + 2u] = v2; resf[d + 3u] = v3;
                    r0 += v0 * v0; r1 += v1 * v1; r2 += v2 * v2; r3 += v3 * v3;
                }
                const float ir_m = gl_rv::fast_rsqrt(((r0 + r1) + (r2 + r3)) * kInvDimW + kRmsEpsW);
                const float ir_r = ir_m * inv_sqrt_d;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    const float v0 = resf[d + 0u], v1 = resf[d + 1u], v2 = resf[d + 2u], v3 = resf[d + 3u];
                    const float vm0 = v0 * ir_m, vm1 = v1 * ir_m, vm2 = v2 * ir_m, vm3 = v3 * ir_m;
                    const float vr0 = v0 * ir_r, vr1 = v1 * ir_r, vr2 = v2 * ir_r, vr3 = v3 * ir_r;
                    ff1b[d + 0u] = fast_f32_to_bf16(vm0 * nw_ff1[d + 0u]);
                    ff1b[d + 1u] = fast_f32_to_bf16(vm1 * nw_ff1[d + 1u]);
                    ff1b[d + 2u] = fast_f32_to_bf16(vm2 * nw_ff1[d + 2u]);
                    ff1b[d + 3u] = fast_f32_to_bf16(vm3 * nw_ff1[d + 3u]);
                    rtrb[d + 0u] = fast_f32_to_bf16(vr0 * nw_rtr[d + 0u]);
                    rtrb[d + 1u] = fast_f32_to_bf16(vr1 * nw_rtr[d + 1u]);
                    rtrb[d + 2u] = fast_f32_to_bf16(vr2 * nw_rtr[d + 2u]);
                    rtrb[d + 3u] = fast_f32_to_bf16(vr3 * nw_rtr[d + 3u]);
                    moeb[d + 0u] = fast_f32_to_bf16(vm0 * nw_ff2[d + 0u]);
                    moeb[d + 1u] = fast_f32_to_bf16(vm1 * nw_ff2[d + 1u]);
                    moeb[d + 2u] = fast_f32_to_bf16(vm2 * nw_ff2[d + 2u]);
                    moeb[d + 3u] = fast_f32_to_bf16(vm3 * nw_ff2[d + 3u]);
                }
            } else if (sub_mode == 5u) {
                // Mega-Fusion B+C: post_ff_ln1(h1) + post_ff_ln2(h2) -> post_ff_ln(sum) + res * l_sc -> next pre_attn_ln / final_norm!
                // x_act_addr = h2_all (X_TMP2), w_base_l1 = h1_all (X_TMP), w_ring_slots = res_all (X_RES in/out)
                // out_base_l1 = nxt_bf16_all (if k_tiles != 0)
                // vec_src0 = DG_AUX_L1_ADDR (+0: ff1, +0x3000: ff2, +0x6000: ff, +0x9000: nxt), vec_out = f32_bits(l_sc)
                const float *h2f = (const float *)m.x_act_addr + j * DG_DIM;
                float *h1f = (float *)m.w_base_l1 + j * DG_DIM;
                float *resf = (float *)m.w_ring_slots + j * DG_DIM;
                const uint32_t nb = m.vec_src0;
                const float *nw1   = (const float *)(nb + 0x0000u);
                const float *nw2   = (const float *)(nb + 0x3000u);
                const float *nwf   = (const float *)(nb + 0x6000u);
                const float *nwnxt = (const float *)(nb + 0x9000u);
                const float l_sc = gl_rv::bits_f32(m.vec_out);
                const bool write_nxt = (m.k_tiles != 0u);

                float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 2u) {
                    const float u0 = h1f[d], u1 = h1f[d + 1u];
                    const float w0 = h2f[d], w1 = h2f[d + 1u];
                    a0 += u0 * u0; a1 += u1 * u1;
                    b0 += w0 * w0; b1 += w1 * w1;
                }
                const float ir1 = gl_rv::fast_rsqrt((a0 + a1) * kInvDimW + kRmsEpsW);
                const float ir2 = gl_rv::fast_rsqrt((b0 + b1) * kInvDimW + kRmsEpsW);
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    const float v0 = h1f[d + 0u] * ir1 * nw1[d + 0u] + h2f[d + 0u] * ir2 * nw2[d + 0u];
                    const float v1 = h1f[d + 1u] * ir1 * nw1[d + 1u] + h2f[d + 1u] * ir2 * nw2[d + 1u];
                    const float v2 = h1f[d + 2u] * ir1 * nw1[d + 2u] + h2f[d + 2u] * ir2 * nw2[d + 2u];
                    const float v3 = h1f[d + 3u] * ir1 * nw1[d + 3u] + h2f[d + 3u] * ir2 * nw2[d + 3u];
                    h1f[d + 0u] = v0; h1f[d + 1u] = v1; h1f[d + 2u] = v2; h1f[d + 3u] = v3;
                    t0 += v0 * v0; t1 += v1 * v1; t2 += v2 * v2; t3 += v3 * v3;
                }
                const float irf = gl_rv::fast_rsqrt(((t0 + t1) + (t2 + t3)) * kInvDimW + kRmsEpsW);
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                    const float o0 = (resf[d + 0u] + h1f[d + 0u] * irf * nwf[d + 0u]) * l_sc;
                    const float o1 = (resf[d + 1u] + h1f[d + 1u] * irf * nwf[d + 1u]) * l_sc;
                    const float o2 = (resf[d + 2u] + h1f[d + 2u] * irf * nwf[d + 2u]) * l_sc;
                    const float o3 = (resf[d + 3u] + h1f[d + 3u] * irf * nwf[d + 3u]) * l_sc;
                    resf[d + 0u] = o0; resf[d + 1u] = o1; resf[d + 2u] = o2; resf[d + 3u] = o3;
                    r0 += o0 * o0; r1 += o1 * o1; r2 += o2 * o2; r3 += o3 * o3;
                }
                if (write_nxt) {
                    uint16_t *nxtb = (uint16_t *)m.out_base_l1 + j * DG_DIM;
                    const float irn = gl_rv::fast_rsqrt(((r0 + r1) + (r2 + r3)) * kInvDimW + kRmsEpsW);
                    for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
                        nxtb[d + 0u] = fast_f32_to_bf16(resf[d + 0u] * irn * nwnxt[d + 0u]);
                        nxtb[d + 1u] = fast_f32_to_bf16(resf[d + 1u] * irn * nwnxt[d + 1u]);
                        nxtb[d + 2u] = fast_f32_to_bf16(resf[d + 2u] * irn * nwnxt[d + 2u]);
                        nxtb[d + 3u] = fast_f32_to_bf16(resf[d + 3u] * irn * nwnxt[d + 3u]);
                    }
                }
            }
        }
    } else if (mode == 10u) {
        // CPU_FA_MASK_PARTIAL: 4-RISC mask columns [blk_nt..63] to -1e30f in DG_LOCAL_OUT_ADDR [4 ks][R_sc][16] FP32
        // so partial decoder enc blocks can run 32-wide HW SFPU FA_SOFTMAX instead of scalar CPU softmax!
        auto *sc_out = (float *)m.x_act_addr;
        const uint32_t R_sc = m.num_rows;
        const uint32_t blk_nt = m.vec_out;
        const uint32_t ks0 = blk_nt >> 4;
        const uint32_t c0 = blk_nt & 15u;
        for (uint32_t r = wid; r < R_sc; r += 4u) {
            if (c0 != 0u && ks0 < 4u) {
                float *p = sc_out + (ks0 * R_sc + r) * 16u;
                for (uint32_t c = c0; c < 16u; ++c) p[c] = -1e30f;
            }
            for (uint32_t ks = (c0 != 0u ? ks0 + 1u : ks0); ks < 4u; ++ks) {
                float *p = sc_out + (ks * R_sc + r) * 16u;
                for (uint32_t c = 0u; c < 16u; c += 4u) {
                    p[c + 0u] = -1e30f; p[c + 1u] = -1e30f; p[c + 2u] = -1e30f; p[c + 3u] = -1e30f;
                }
            }
        }
    } else if (mode == 11u) {
        // CPU_EXP_DN_ACC: 4-RISC weighted scatter-add for MoE exp_dn (each worker owns 4 of 16 floats!)
        // x_act_addr = out_f, out_base_l1 = acc_l1, w_base_l1 = grp (MoeGrpTable)
        // num_strips = ns_d, num_rows = R_e, num_sub = B_e, k_tiles = jb.off, vec_out = N
        const uint32_t ns_d = m.num_strips;
        const uint32_t R_e = m.num_rows;
        const uint32_t B_e = m.num_sub;
        const uint32_t off = m.k_tiles;
        const uint32_t N_tok = m.vec_out;
        const uint32_t k0 = wid * 4u;
        // MoeGrpTable layout: cnt[128] (256B), off[128] (256B), tok[2048] (4096B at +512), w[2048] (8192B at +4608)
        const auto *tok_arr = (const uint16_t *)(m.w_base_l1 + 512u) + off;
        const auto *w_arr   = (const float *)(m.w_base_l1 + 4608u) + off;
        for (uint32_t i = 0u; i < ns_d; ++i) {
            const float *out_f = (const float *)(m.x_act_addr + i * R_e * 64u) + k0;
            float *acc_s = (float *)(m.out_base_l1) + i * N_tok * 16u + k0;
            for (uint32_t lr = 0u; lr < B_e; ++lr) {
                const uint32_t tok_id = tok_arr[lr];
                const float w = w_arr[lr];
                const float *src = out_f + lr * 16u;
                float *dst = acc_s + tok_id * 16u;
                dst[0] += src[0] * w;
                dst[1] += src[1] * w;
                dst[2] += src[2] * w;
                dst[3] += src[3] * w;
            }
        }
    } else if (mode == 12u) {
        // CPU_VEC_OP: 4-RISC uncached L1 vector zero (sub=0), copy (sub=1), add (sub=2)
        // out_base_l1 = dst, x_act_addr = src, num_rows = n_floats, num_sub = op
        const uint32_t op = m.num_sub;
        const uint32_t n = m.num_rows;
        const uint32_t c0 = ((n * wid) >> 2) & ~3u;
        const uint32_t c1 = (wid == 3u) ? n : (((n * (wid + 1u)) >> 2) & ~3u);
        if (op == 0u) {
            auto *d = (uint32_t *)m.out_base_l1;
            for (uint32_t i = c0; i < c1; i += 4u) {
                d[i + 0u] = 0u; d[i + 1u] = 0u; d[i + 2u] = 0u; d[i + 3u] = 0u;
            }
        } else if (op == 1u) {
            auto *d = (uint32_t *)m.out_base_l1;
            const auto *s = (const uint32_t *)m.x_act_addr;
            for (uint32_t i = c0; i < c1; i += 4u) {
                d[i + 0u] = s[i + 0u]; d[i + 1u] = s[i + 1u]; d[i + 2u] = s[i + 2u]; d[i + 3u] = s[i + 3u];
            }
        } else {
            auto *d = (float *)m.out_base_l1;
            const auto *s = (const float *)m.x_act_addr;
            for (uint32_t i = c0; i < c1; i += 4u) {
                d[i + 0u] += s[i + 0u]; d[i + 1u] += s[i + 1u]; d[i + 2u] += s[i + 2u]; d[i + 3u] += s[i + 3u];
            }
        }
    }
    FENCE();
}

// =========================================================================
// TRISC0: UNPACK (MVMUL_MT + SFPU direct FP32 unpack)
// =========================================================================
#if DG_WORKER_RISC == 2

static inline void unpack0_cfg_f32_direct() {
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU);
    wrcfg_reg(1u, (bf16 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    wrcfg_reg(18u, 1u);
    wrcfg_reg(56u, 0x00100000u);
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

[[gnu::noinline, gnu::optimize("O3")]] static void run_mvmul_mt_trisc0() {
    volatile DgMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t rg = m.num_sub; // 1..8 (8..64 rows)
    const uint32_t rg_stride = (m.x_sub_stride > 0u) ? m.x_sub_stride : rg;
    const uint32_t x_base = m.x_act_addr;
    const uint32_t w_base = m.w_base_l1;
    const uint32_t ring_slots = m.w_ring_slots;
    const uint32_t ring_stride = m.w_ring_stride;

    const bool is_bf16 = (m.wfmt == DG_WFMT_BF16_T || m.wfmt == DG_WFMT_BF16_NT);
    const uint32_t tile_bytes =
        (m.wfmt == DG_WFMT_BFP4 || m.wfmt == DG_WFMT_BFP4_NT) ? 144u
        : is_bf16 ? 512u
        : 272u;
    const uint32_t x_tile_bytes = rg_stride * 256u;

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 255u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, rg * 128u - 1u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, DG_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, DG_SEM_FILLED));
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
        const uint32_t s_base = nb * 4u;
        const uint32_t s_end = (s_base + 4u < total) ? (s_base + 4u) : total;
        const uint32_t js = s_end - s_base;
        while (m.w_ready < s_end) { FENCE(); }
        uint32_t w_addrs[4];
        for (uint32_t s = 0u; s < js; ++s) {
            const uint32_t sl = w_slot;
            if (++w_slot == ring_slots) w_slot = 0u;
            w_addrs[s] = w_base + sl * ring_stride;
        }
        for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
            const uint32_t rem_k = k_tiles - first_t;
            const uint32_t ct = (rem_k < 128u) ? rem_k : 128u;
            TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1);
            if (k_tiles > 128u) {
                wrcfg_reg(65u, (ct << 16) | 16u);
                set_base_pipelined(L1Base::Unpack1, x_base + first_t * x_tile_bytes);
            }
            const uint32_t w_off = first_t * tile_bytes;
            for (uint32_t s = 0u; s < js; ++s) {
                const uint32_t b = (w_addrs[s] + w_off) / 16u - 1u;
                const uint32_t r16 = (8u + s) * 2u;
                tensix_instruction(TT_OP_SETDMAREG(0u, b & 0xFFFFu, 0u, r16));
                tensix_instruction(TT_OP_SETDMAREG(0u, b >> 16, 0u, r16 + 1u));
            }
            if (k_tiles > 128u) { TTI_NOP; TTI_NOP; TTI_NOP; }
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
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_SETADC(1u, 1u, 1u, 48u);
                    TTI_UNPACR(0u, 0u, 0u, 1u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 1u);
                }
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        m.w_free = s_end;
        FENCE();
    }
}

static void run_sfpu_trisc0() {
    volatile DgMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;

    tensix_instruction(TT_OP_SEMINIT(15u, 0u, DG_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, DG_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, DG_SEM_PACKED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, DG_SEM_BLK_FREE));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    unpack0_cfg_f32_direct();
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    if (mode == 0u) {
        // SFPU_FA_SOFTMAX (scaling = 1.0f!): R_sc = n_blk (8..64) in 32-row chunks
        const uint32_t R_sc = n_blk;
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = nh >> 2;
            if (r0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, DG_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(DG_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.w_base_l1 + 0x0000u + r0 * 64u, nb_h, 384u);
            unpack0_f32_to_dst(m.w_base_l1 + 0x1000u + r0 * 64u, nb_h, 320u);
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                unpack0_f32_to_dst(m.x_act_addr + (ks * R_sc + r0) * 64u, nb_h, ks * 32u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_EMPTY));
        }
    } else if (mode == 1u) {
        // SFPU_FA_OACC: n_blk = R_sc>>2, n_sub = 16 (SWA) or 32 (FA)
        const uint32_t st_per_ch = (n_blk <= 2u) ? 16u : ((n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u));
        const uint32_t sb = n_blk * 256u;
        unpack0_f32_to_dst(m.w_base_l1, n_blk, 384u);
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            if (ds > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, DG_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(DG_SEM_BLK_FREE));
            }
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            unpack0_f32_to_dst(m.out_base_l1 + ds * sb, nc * n_blk, 0u);
            unpack0_f32_to_dst(m.x_act_addr + ds * sb, nc * n_blk, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_EMPTY));
        }
    } else if (mode == 2u) {
        // SFPU_F32_TO_BF16
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            if (b0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, DG_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(DG_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.x_act_addr + b0 * 256u, nb, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_EMPTY));
        }
    } else if (mode == 3u) {
        // SFPU_GEGLU: n_sub pairs of [gate, up] FP32 (n_blk = R_e >> 2 blocks each, <= 16) -> BF16 packed at out_base_l1!
        const uint32_t sb = n_blk * 256u; // R_e * 64 B per strip
        for (uint32_t p = 0u; p < n_sub; ++p) {
            if (p > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, DG_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(DG_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.x_act_addr + (2u * p + 0u) * sb, n_blk, 0u);
            unpack0_f32_to_dst(m.x_act_addr + (2u * p + 1u) * sb, n_blk, 64u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_EMPTY));
        }
    } else if (mode == 4u) {
        // SFPU_SOFTCAP_SCALE: in-place 30 * tanh(x/30) * inv_T on n_blk blocks (<= 256) at x_act_addr!
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            if (b0 > 0u) {
                tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, DG_SEM_BLK_FREE, 1u));
                tensix_instruction(TT_OP_SEMGET(DG_SEM_BLK_FREE));
            }
            unpack0_f32_to_dst(m.x_act_addr + b0 * 256u, nb, 0u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_EMPTY));
        }
    }
    wait_tensix(WAIT_UNPACK0);
}

#endif

// =========================================================================
// TRISC1: MATH (FPU MVMUL_MT + 32-wide SFPU)
// =========================================================================
#if DG_WORKER_RISC == 3

static inline void sfpu_load_imm32(uint32_t lreg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(lreg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(lreg, 10u, bits & 0xFFFFu));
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
    TTI_SFPNOP;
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

static inline void mt_set_rwc_dst(uint32_t half) {
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (half) {
        for (uint32_t i = 0u; i < 17u; ++i) {
            TTI_INCRWC(0u, 15u, 0u, 0u);
        }
        TTI_INCRWC(0u, 1u, 0u, 0u);
    }
}

static uint32_t g_mt_rec_key = 0u;
static uint32_t g_mt_rep0_len = 0u;
static uint32_t g_mt_rep0_op = 0u;
static uint32_t g_mt_tail_fid_op = 0u;
static uint32_t g_mt_tail_end_op = 0u;

[[gnu::noinline, gnu::optimize("O3")]] static void run_mvmul_mt_trisc1() {
    volatile DgMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t rg = m.num_sub; // 1..8
    const bool lofi = (m.wfmt == DG_WFMT_BFP4 || m.wfmt == DG_WFMT_BFP4_NT);
    const bool fused_geglu = (m.vec_mode == 1u);
    const uint32_t n_ph = lofi ? 1u : 2u;

    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0404u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    auto record_js = [&](uint32_t js) {
        const uint32_t key = (js << 8) | rg;
        if (key == g_mt_rec_key) return;
        g_mt_rec_key = key;
        g_mt_rep0_len = js * rg - 1u;
        const uint32_t tail0_dst = (js - 1u) * 64u + (rg - 1u) * 8u;
        g_mt_rep0_op = TT_OP_REPLAY(0u, g_mt_rep0_len, 0u, 0u);
        g_mt_tail_fid_op = TT_OP_MVMUL(0u, 0u, 4u, tail0_dst);
        g_mt_tail_end_op = TT_OP_MVMUL(3u, 0u, 7u, tail0_dst);
        if (g_mt_rep0_len > 0u) {
            tensix_instruction(TT_OP_REPLAY(0u, g_mt_rep0_len, 0u, 1u));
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

    while (m.sem_init_done != m.go) { FENCE(); }
    uint32_t half = 0u;
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t s_base = nb * 4u;
        const uint32_t js = (s_base + 4u <= total) ? 4u : (total - s_base);
        if (((js << 8) | rg) != g_mt_rec_key) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            record_js(js);
        }

        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, DG_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(DG_SEM_EMPTY));
        if (half) {
            TTI_ZEROACC(2u, 0u, 0u, 0u, 1u);
        } else {
            TTI_ZEROACC(2u, 0u, 0u, 0u, 0u);
        }
        mt_set_rwc_dst(half);
        for (uint32_t k = 0u; k < k_tiles; ++k) {
            for (uint32_t p = 0u; p < n_ph; ++p) {
                if (g_mt_rep0_len > 0u) tensix_instruction(g_mt_rep0_op);
                tensix_instruction((p + 1u == n_ph) ? g_mt_tail_end_op : g_mt_tail_fid_op);
            }
        }
        if (fused_geglu) {
            // Fused in-Dest 32-wide HW SFPU GeGLU: gelu_pytorch_tanh(gate) * up -> BF16 (ZERO L1 round-trip, ZERO REPLAY touch!)
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            const uint32_t n_pairs = js >> 1;
            const uint32_t n_rows = rg * 8u;
            for (uint32_t p = 0u; p < n_pairs; ++p) {
                const uint32_t bg = p * 128u;
                const uint32_t bu = bg + 64u;
                for (uint32_t r = 0u; r < n_rows; r += 2u) {
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, bg + r));
                    tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, bu + r));
                    TTI_SFPMUL(5u, 5u, 9u, 0u, 0u);
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    sfpu_load_imm32(1u, 0x3D372713u);
                    TTI_SFPMAD(1u, 0u, 5u, 0u, 0u);
                    sfpu_load_imm32(1u, 0x3FCC422Au);
                    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);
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
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, bg + r));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        } else {
            TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        }
        tensix_instruction(TT_OP_SEMPOST(DG_SEM_FILLED));
        half ^= 1u;
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

static void run_sfpu_trisc1() {
    volatile DgMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);

    while (m.sem_init_done != m.go) { FENCE(); }

    if (mode == 0u) {
        // SFPU_FA_SOFTMAX (scaling = 1.0f — NO scale multiply!)
        // Invalidate MVMUL REPLAY cache since REPLAY(0..23) is overwritten here!
        g_mt_rec_key = 0u;
        const uint32_t R_sc = n_blk;
        TTI_REPLAY(0u, 24u, 0u, 1u);
        sfpu_exp_neg_body();
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = nh >> 2;
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_EMPTY));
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
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_PACKED));
        }
    } else if (mode == 1u) {
        // SFPU_FA_OACC: o_acc = o_acc * alpha + pv
        const uint32_t st_per_ch = (n_blk <= 2u) ? 16u : ((n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u));
        const uint32_t st_rows = n_blk * 4u;
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_EMPTY));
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
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_PACKED));
        }
    } else if (mode == 2u) {
        // SFPU_F32_TO_BF16
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_EMPTY));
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
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_PACKED));
        }
    } else if (mode == 3u) {
        // 32-wide HW SFPU GeGLU: gelu_pytorch_tanh(x) * u = x * sigmoid(2*z) * u -> BF16 (ZERO REPLAY touch!)
        for (uint32_t p = 0u; p < n_sub; ++p) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_EMPTY));
            for (uint32_t b = 0u; b < n_blk; ++b) {
                for (uint32_t h = 0u; h < 4u; h += 2u) {
                    const uint32_t d = b * 4u + h;
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, d));       // L5 = gate (x)
                    tensix_instruction(TT_OP_SFPLOAD(6u, 3u, 0u, 64u + d)); // L6 = up
                    TTI_SFPMUL(5u, 5u, 9u, 0u, 0u);                         // L0 = x^2
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);                         // L0 = x^3
                    sfpu_load_imm32(1u, 0x3D372713u);                       // 0.044715f
                    TTI_SFPMAD(1u, 0u, 5u, 0u, 0u);                         // L0 = x + 0.044715*x^3
                    sfpu_load_imm32(1u, 0x3FCC422Au);                       // 2 * sqrt(2/pi) = 1.59576912f
                    TTI_SFPMUL(1u, 0u, 9u, 0u, 0u);                         // L0 = 2*z
                    // Exact hardware-verified sigmoid(L0) -> L0 (from worker_q4_dec.cpp, < 5e-7 error!)
                    TTI_SFPMOV(0u, 0u, 7u, 2u);                             // L7 = 2*z (save sign)
                    TTI_SFPSETSGN(1u, 0u, 0u, 1u);                          // L0 = -|2*z| <= 0
                    sfpu_exp_neg_body();                                    // L2 = exp(-|2*z|)
                    TTI_SFPADD(10u, 10u, 2u, 0u, 0u);                       // L0 = 1 + L2
                    TTI_SFPARECIP(0u, 0u, 1u, 0u);                          // L1 = approx(1/(1+L2))
                    TTI_SFPLOADI(3u, 0u, 0x4000u);                          // L3 = 2.0f
                    TTI_SFPMAD(0u, 1u, 3u, 4u, 1u);                         // L4 = 2 - (1+L2)*L1
                    TTI_SFPMUL(1u, 4u, 9u, 1u, 0u);                         // L1 = L1 * L4
                    TTI_SFPMAD(0u, 1u, 3u, 4u, 1u);                         // L4 = 2 - (1+L2)*L1
                    TTI_SFPMUL(1u, 4u, 9u, 0u, 0u);                         // L0 = 1 / (1 + L2)
                    TTI_SFPENCC(3u, 0u, 0u, 10u);
                    TTI_SFPSETCC(0u, 7u, 0u, 0u);                           // lanes where 2*z < 0
                    TTI_SFPMUL(0u, 2u, 9u, 0u, 0u);                         // L0 = L2 / (1 + L2) if z < 0
                    TTI_SFPENCC(0u, 0u, 0u, 10u);
                    TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);                         // L0 = gelu(x)
                    TTI_SFPMUL(0u, 6u, 9u, 0u, 0u);                         // L0 = gelu(x) * up
                    TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_PACKED));
        }
    } else if (mode == 4u) {
        // 32-wide HW SFPU softcap(30) * inv_T: (60*inv_T)*sigmoid(2*x/30) + (-30*inv_T)! (ZERO REPLAY touch!)
        const uint32_t bits_60_invT = m.vec_src0;
        const uint32_t bits_n30_invT = m.vec_src1;
        sfpu_load_imm32(5u, bits_60_invT);
        sfpu_load_imm32(6u, bits_n30_invT);
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_EMPTY));
            for (uint32_t b = 0u; b < nb; ++b) {
                for (uint32_t h = 0u; h < 4u; h += 2u) {
                    const uint32_t d = b * 4u + h;
                    tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, d));
                    sfpu_load_imm32(1u, 0x3D888889u);                       // 2.0f / 30.0f
                    TTI_SFPMUL(0u, 1u, 9u, 0u, 0u);                         // L0 = 2*x/30
                    TTI_SFPMOV(0u, 0u, 7u, 2u);                             // L7 = 2*x/30 (save sign)
                    TTI_SFPSETSGN(1u, 0u, 0u, 1u);                          // L0 = -|2*x/30| <= 0
                    sfpu_exp_neg_body();                                    // L2 = exp(-|2*x/30|)
                    TTI_SFPADD(10u, 10u, 2u, 0u, 0u);                       // L0 = 1 + L2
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
                    TTI_SFPMAD(0u, 5u, 6u, 0u, 0u);                         // L0 = (60*inv_T)*sig - 30*inv_T
                    tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, d));
                }
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_FILLED));
            tensix_instruction(TT_OP_SEMWAIT(STALL_SFPU | STALL_SYNC, DG_SEM_PACKED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_PACKED));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#endif

// =========================================================================
// TRISC2: PACK (MVMUL_MT FP32 pack + SFPU FP32/BF16 pack)
// =========================================================================
#if DG_WORKER_RISC == 4

static bool g_pack_fmt_init = false;
static bool g_pack_is_bf16 = false;

static inline void pack_set_fmt(bool bf16_out) {
    if (g_pack_fmt_init && g_pack_is_bf16 == bf16_out) return;
    g_pack_fmt_init = true;
    g_pack_is_bf16 = bf16_out;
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_mvmul_mt_trisc2() {
    volatile DgMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t n_blks = (total + 3u) >> 2;
    const uint32_t rg = m.num_sub; // 1..8
    const uint32_t out_base = m.out_base_l1;
    const uint32_t out_stride = m.out_stride; // rg * 512 B (FP32) or rg * 256 B (fused GeGLU BF16)
    const bool fused_geglu = (m.vec_mode == 1u);

    // Note: BRISC's setup_mvmul_mt_cfg may have reset pack regs to FP32, so force pack_set_fmt when fused_geglu or returning from bf16!
    if (fused_geglu) {
        g_pack_fmt_init = false;
        pack_set_fmt(true);
    } else if (g_pack_is_bf16) {
        pack_set_fmt(false);
    }
    while (m.sem_init_done != m.go) { FENCE(); }

    uint32_t half = 0u;
    for (uint32_t nb = 0u; nb < n_blks; ++nb) {
        const uint32_t s_base = nb * 4u;
        const uint32_t js = (s_base + 4u <= total) ? 4u : (total - s_base);
        const uint32_t db = half ? 256u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DG_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(DG_SEM_FILLED));
        if (fused_geglu) {
            const uint32_t n_pairs = js >> 1;
            const uint32_t p_base = s_base >> 1;
            for (uint32_t p = 0u; p < n_pairs; ++p) {
                pack_n_blocks(db + p * 128u, rg * 2u, out_base + (p_base + p) * out_stride, 128u);
            }
        } else {
            for (uint32_t j = 0u; j < js; ++j) {
                pack_n_blocks(db + j * 64u, rg * 2u, out_base + (s_base + j) * out_stride, 256u);
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(DG_SEM_EMPTY));
        m.out_ready = s_base + js;
        FENCE();
        half ^= 1u;
    }
    wait_tensix(WAIT_PACK);
}

static void run_sfpu_trisc2() {
    volatile DgMailbox &m = mb();
    const uint32_t mode = m.vec_mode;
    const uint32_t n_blk = m.num_strips;
    const uint32_t n_sub = (m.num_sub > 0u) ? m.num_sub : 1u;

    while (m.sem_init_done != m.go) { FENCE(); }

    if (mode == 0u) {
        const uint32_t R_sc = n_blk;
        for (uint32_t r0 = 0u; r0 < R_sc; r0 += 32u) {
            const uint32_t nh = (R_sc - r0 > 32u) ? 32u : (R_sc - r0);
            const uint32_t nb_h = nh >> 2;
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DG_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_FILLED));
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
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_PACKED));
            if (r0 + 32u < R_sc) tensix_instruction(TT_OP_SEMPOST(DG_SEM_BLK_FREE));
        }
    } else if (mode == 1u) {
        const uint32_t st_per_ch = (n_blk <= 2u) ? 16u : ((n_blk <= 4u) ? 8u : ((n_blk <= 8u) ? 4u : 2u));
        const uint32_t sb = n_blk * 256u;
        pack_set_fmt(false);
        for (uint32_t ds = 0u; ds < n_sub; ds += st_per_ch) {
            const uint32_t nc = (n_sub - ds > st_per_ch) ? st_per_ch : (n_sub - ds);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DG_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_FILLED));
            pack_n_blocks(0u, nc * n_blk, m.out_base_l1 + ds * sb, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_PACKED));
            if (ds + st_per_ch < n_sub) tensix_instruction(TT_OP_SEMPOST(DG_SEM_BLK_FREE));
        }
    } else if (mode == 2u) {
        pack_set_fmt(true);
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DG_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_FILLED));
            pack_n_blocks(0u, nb, m.out_base_l1 + b0 * 128u, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_PACKED));
            if (b0 + 128u < n_blk) tensix_instruction(TT_OP_SEMPOST(DG_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else if (mode == 3u) {
        // SFPU_GEGLU pack: n_sub pairs, n_blk blocks each -> BF16 at out_base_l1 + p * (n_blk * 128 B)
        const uint32_t ob = n_blk * 128u; // R_e * 32 B per pair
        pack_set_fmt(true);
        for (uint32_t p = 0u; p < n_sub; ++p) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DG_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_FILLED));
            pack_n_blocks(0u, n_blk, m.out_base_l1 + p * ob, 128u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_PACKED));
            if (p + 1u < n_sub) tensix_instruction(TT_OP_SEMPOST(DG_SEM_BLK_FREE));
        }
        pack_set_fmt(false);
    } else if (mode == 4u) {
        pack_set_fmt(false);
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 128u) {
            const uint32_t nb = (n_blk - b0 > 128u) ? 128u : (n_blk - b0);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DG_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(DG_SEM_FILLED));
            pack_n_blocks(0u, nb, m.out_base_l1 + b0 * 256u, 256u);
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            tensix_instruction(TT_OP_SEMPOST(DG_SEM_PACKED));
            if (b0 + 128u < n_blk) tensix_instruction(TT_OP_SEMPOST(DG_SEM_BLK_FREE));
        }
    }
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace

extern "C" void worker_5r_main() {
    __asm__ volatile("csrrsi x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw\n\t"
                     "li t1, 0x40008\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw"
                     ::: "t1", "memory");
#if DG_WORKER_RISC >= 2
    thread_setup();
#endif
    volatile DgMailbox &m = mb();
    m.heartbeat[DG_WORKER_RISC] = 1u;
    FENCE();

    uint32_t last_go = 0u;
    for (;;) {
        uint32_t g = m.go;
        while (g == last_go) {
            FENCE();
            g = m.go;
        }
        last_go = g;
        const uint32_t cmd = m.cmd;
        if (cmd == DG_WCMD_STOP) {
            m.done[DG_WORKER_RISC] = g;
            FENCE();
            break;
        }
        if (cmd == DG_WCMD_MVMUL_MT) {
#if DG_WORKER_RISC == 2
            run_mvmul_mt_trisc0();
#elif DG_WORKER_RISC == 3
            run_mvmul_mt_trisc1();
#elif DG_WORKER_RISC == 4
            run_mvmul_mt_trisc2();
#endif
        } else if (cmd == DG_WCMD_SFPU) {
#if DG_WORKER_RISC == 2
            run_sfpu_trisc0();
#elif DG_WORKER_RISC == 3
            run_sfpu_trisc1();
#elif DG_WORKER_RISC == 4
            run_sfpu_trisc2();
#endif
        } else if (cmd == DG_WCMD_CPU_PAR) {
            run_cpu_par();
        }
        m.done[DG_WORKER_RISC] = g;
        FENCE();
    }
}
