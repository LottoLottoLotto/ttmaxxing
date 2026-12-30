// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 5-RISC Parallel CPU Kernels (BRISC=0, NCRISC=1, TRISC0=2, TRISC1=3, TRISC2=4) for Inkling-2-Mini.
// Included by both worker_ink_dec.cpp and ink_prefill64_impl.h.
// Zero Tensix reconfig, zero fdiv/fsqrt/fcvt.w.s.
#pragma once

#include "ink_dec_common.h"

namespace {

static inline float ink_bits_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t ink_f32_bits(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint32_t ink_f32_to_bf16(float x) {
    const uint32_t u = ink_f32_bits(x);
    return ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) & 0xFFFFu;
}

static inline float ink_fast_rcp(float x) {
    const uint32_t ix = ink_f32_bits(x);
    float y = ink_bits_f32((ix & 0x80000000u) | (0x7EF127EAu - (ix & 0x7FFFFFFFu)));
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

static inline float ink_fast_tanhf(float x) {
    if (x > 3.5f) return 1.0f;
    if (x < -3.5f) return -1.0f;
    const float x2 = x * x;
    const float num = x * (945.0f + x2 * (105.0f + x2));
    const float den = 945.0f + x2 * (420.0f + 15.0f * x2);
    return num * ink_fast_rcp(den);
}

static inline float ink_fast_sigmoidf(float x) {
    if (x >= 10.0f) return 1.0f;
    if (x <= -10.0f) return 0.0f;
    const float h = x * 0.5f;
    const float h2 = h * h;
    const float num = h * (945.0f + h2 * (105.0f + h2));
    const float den = 945.0f + h2 * (420.0f + 15.0f * h2);
    return 0.5f + 0.5f * num * ink_fast_rcp(den);
}

static inline float ink_fast_rsqrt(float x) {
    const uint32_t ix = ink_f32_bits(x);
    float y = ink_bits_f32(0x5F3759DFu - (ix >> 1));
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static inline float ink_fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.4286067653301870e-6f;
    constexpr float kMagic = 12582912.0f;
    const float z = x * kLog2E;
    const float z_rnd = (z + kMagic) - kMagic;
    const uint32_t m_bits = ink_f32_bits(z + kMagic);
    const int32_t ki = int32_t(m_bits) - 0x4B400000;
    const float r = (x - z_rnd * kLn2Hi) - z_rnd * kLn2Lo;
    float p = 0.0083333338f;
    p = p * r + 0.041666668f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const int32_t e = ki + 127;
    if (e <= 0) return 0.0f;
    return p * ink_bits_f32(uint32_t(e) << 23);
}

// Fast expf for x <= 0.0f targeting BF16 output (< 1e-4 rel err, 40x better than BF16; zero branches for x >= -16)
static inline float ink_fast_expf_neg_bf16(float x) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    constexpr float kMagic = 12582912.0f;
    const float z = x * kLog2E;
    const float z_rnd = (z + kMagic) - kMagic;
    const int32_t ki = int32_t(ink_f32_bits(z + kMagic)) - 0x4B400000;
    const float r = x - z_rnd * kLn2;
    const float p = ((0.16666667f * r + 0.5f) * r + 1.0f) * r + 1.0f;
    return p * ink_bits_f32(uint32_t(ki + 127) << 23);
}

static inline float ink_fast_logf_ge1(float x) {
    const uint32_t u = ink_f32_bits(x);
    const int32_t e = int32_t((u >> 23) & 0xFFu) - 127;
    const float m = ink_bits_f32((u & 0x007FFFFFu) | 0x3F800000u);
    const float t = (m - 1.0f) * ink_fast_rcp(m + 1.0f);
    const float t2 = t * t;
    return float(e) * 0.69314718056f + 2.0f * t * (1.0f + t2 * (0.33333333f + t2 * (0.2f + t2 * 0.14285714f)));
}

static inline void ink_cpu_split5(uint32_t total, uint32_t rid, uint32_t &lo, uint32_t &hi) {
    const uint32_t q = total / 5u;
    const uint32_t r = total - q * 5u;
    lo = rid * q + ((rid < r) ? rid : r);
    hi = lo + q + ((rid < r) ? 1u : 0u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void ink_zero_v_tail(uint32_t v_base_flagged, uint32_t ci_start, uint32_t ci_end, uint32_t ns_k) {
    const uint32_t v_base = v_base_flagged & ~1u;
    const bool is_bfp8 = (v_base_flagged & 1u) != 0u;
    const uint32_t v_nsk = is_bfp8 ? ((ns_k + 3u) & ~3u) : ns_k;
    if (v_base == 0u || (ci_start == 0u && (ci_end & 15u) == 0u && v_nsk == ns_k)) return;
    const uint32_t v_stride = v_nsk * (is_bfp8 ? 272u : 512u);
    auto zero_range = [&](uint32_t sk, uint32_t c0, uint32_t c1) {
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            const uint32_t s_addr = v_base + ds * v_stride;
            if (is_bfp8) {
                auto *ep = (volatile uint8_t *)(s_addr + sk * 16u);
                const uint32_t d_base = s_addr + v_nsk * 16u + sk * 256u;
                for (uint32_t ci = c0; ci < c1; ++ci) {
                    ep[ci] = 0u;
                    auto *dp = (volatile uint32_t *)(d_base + ci * 16u);
                    dp[0] = 0u; dp[1] = 0u; dp[2] = 0u; dp[3] = 0u;
                }
            } else {
                auto *tile = (volatile uint32_t *)(s_addr + sk * 512u);
                for (uint32_t ci = c0; ci < c1; ++ci) {
                    volatile uint32_t *dp = tile + ci * 8u;
                    for (uint32_t k = 0u; k < 8u; ++k) dp[k] = 0u;
                }
            }
        }
    };
    if (ci_start != 0u) zero_range(0u, 0u, ci_start);
    const uint32_t tail_ci = ci_end & 15u;
    if (tail_ci != 0u) zero_range(ns_k - 1u, tail_ci, 16u);
    for (uint32_t sk = ns_k; sk < v_nsk; ++sk) zero_range(sk, 0u, 16u);
}

[[gnu::noinline, gnu::optimize("O2")]] static void ink_fa2_sfpu_prep(const volatile InkMailbox &m, uint32_t rid) {
    auto * __restrict__ qk_out = (float *)m.x_act_addr;
    const auto * __restrict__ rel_out = (const float *)m.w_base_l1;
    const uint32_t d_lo = m.vec_src0;
    const uint32_t cnt = m.num_strips & 0xFFFFu;
    const uint32_t ci_start = m.num_strips >> 16;
    const uint32_t ci_end = ci_start + cnt;
    const uint32_t ns_k = (ci_end + 15u) >> 4;
    const uint32_t pos = m.num_sub;
    const uint32_t t = m.k_tiles;
    uint32_t b0, b1;
    ink_cpu_split5(3u * ns_k, rid, b0, b1);
    for (uint32_t idx = b0; idx < b1; ++idx) {
        const uint32_t g = (idx < ns_k) ? 0u : ((idx < 2u * ns_k) ? 1u : 2u);
        const uint32_t sk = idx - g * ns_k;
        float * __restrict__ qp = qk_out + sk * 128u + g * 16u;
        const uint32_t ci_base = sk * 16u;
        for (uint32_t ki = 0u; ki < 16u; ++ki) {
            const uint32_t ci = ci_base + ki;
            if (ci < ci_start || ci >= ci_end) {
                qp[ki] = -1e30f;
            } else if (rel_out != nullptr) {
                const uint32_t dist = pos - (t + (ci - ci_start));
                if (dist < INK_REL_EXTENT) {
                    const uint32_t ro = dist - d_lo;
                    qp[ki] += rel_out[(ro >> 4) * 128u + g * 16u + (ro & 15u)];
                }
            }
        }
    }
    if (rid == 4u) {
        ink_zero_v_tail(m.vec_src1, ci_start, ci_end, ns_k);
    }
}

#if defined(INK_WORKER_RISC) && INK_WORKER_RISC != INK_RISC_NCRISC
[[gnu::noinline, gnu::optimize("O3")]]
#else
[[gnu::noinline]]
#endif
static void ink_cpu_par_slice(const volatile InkMailbox &m, uint32_t rid) {
    const uint32_t mode = m.vec_mode;
    if (mode == INK_CPU_MOE_ACC) {
        const uint32_t recv_base = m.x_act_addr;
        const auto * __restrict__ tasks = (const InkPfExpTask *)m.w_base_l1;
        auto * __restrict__ acc0 = (float *)m.out_base_l1;
        auto * __restrict__ acc1 = (float *)m.vec_out;
        const auto * __restrict__ tok_all = (const uint16_t *)m.vec_src0;
        const auto * __restrict__ wt_all  = (const uint16_t *)m.vec_src1;
        const uint32_t nw = m.num_strips;
        const uint32_t dsn = m.num_sub;
        // Branchless unrolled column slices: dsn==1 -> (3,3,3,3,4), dsn==2 -> (7,6,6,6,7) across acc0/acc1!
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const InkPfExpTask tk = tasks[wi];
            const uint32_t sf_e = uint32_t(tk.rg) * 8u * 16u;
            for (uint32_t p = 0u; p < tk.xpn; ++p) {
                const uint32_t mp = (p == 0u) ? tk.m0 : tk.m1;
                const uint32_t off_p = tk.off + ((p == 0u) ? 0u : uint32_t(tk.m0));
                const uint32_t src_b = recv_base + wi * 16384u + p * 8192u;
                const auto * __restrict__ dn0 = (const float *)src_b;
                const auto * __restrict__ dn1 = (const float *)(src_b + sf_e * 4u);
                const uint16_t * __restrict__ tok = tok_all + off_p;
                const uint16_t * __restrict__ wt  = wt_all + off_p;
                if (dsn == 1u) {
                    const uint32_t d0 = rid * 3u;
                    if (rid == 4u) {
                        for (uint32_t j = 0u; j < mp; ++j) {
                            const uint32_t t16 = uint32_t(tok[j]) * 16u + 12u;
                            const uint32_t j16 = j * 16u + 12u;
                            const float wk = ink_bits_f32(uint32_t(wt[j]) << 16);
                            const float x0 = dn0[j16], x1 = dn0[j16 + 1u], x2 = dn0[j16 + 2u], x3 = dn0[j16 + 3u];
                            const float a0 = acc0[t16], a1 = acc0[t16 + 1u], a2 = acc0[t16 + 2u], a3 = acc0[t16 + 3u];
                            acc0[t16] = a0 + wk * x0; acc0[t16 + 1u] = a1 + wk * x1;
                            acc0[t16 + 2u] = a2 + wk * x2; acc0[t16 + 3u] = a3 + wk * x3;
                        }
                    } else {
                        for (uint32_t j = 0u; j < mp; ++j) {
                            const uint32_t t16 = uint32_t(tok[j]) * 16u + d0;
                            const uint32_t j16 = j * 16u + d0;
                            const float wk = ink_bits_f32(uint32_t(wt[j]) << 16);
                            const float x0 = dn0[j16], x1 = dn0[j16 + 1u], x2 = dn0[j16 + 2u];
                            const float a0 = acc0[t16], a1 = acc0[t16 + 1u], a2 = acc0[t16 + 2u];
                            acc0[t16] = a0 + wk * x0; acc0[t16 + 1u] = a1 + wk * x1; acc0[t16 + 2u] = a2 + wk * x2;
                        }
                    }
                } else {
                    if (rid == 0u) {
                        for (uint32_t j = 0u; j < mp; ++j) {
                            const uint32_t t16 = uint32_t(tok[j]) * 16u, j16 = j * 16u;
                            const float wk = ink_bits_f32(uint32_t(wt[j]) << 16);
                            acc0[t16 + 0u] += wk * dn0[j16 + 0u]; acc0[t16 + 1u] += wk * dn0[j16 + 1u];
                            acc0[t16 + 2u] += wk * dn0[j16 + 2u]; acc0[t16 + 3u] += wk * dn0[j16 + 3u];
                            acc0[t16 + 4u] += wk * dn0[j16 + 4u]; acc0[t16 + 5u] += wk * dn0[j16 + 5u];
                            acc0[t16 + 6u] += wk * dn0[j16 + 6u];
                        }
                    } else if (rid == 1u) {
                        for (uint32_t j = 0u; j < mp; ++j) {
                            const uint32_t t16 = uint32_t(tok[j]) * 16u + 7u, j16 = j * 16u + 7u;
                            const float wk = ink_bits_f32(uint32_t(wt[j]) << 16);
                            acc0[t16 + 0u] += wk * dn0[j16 + 0u]; acc0[t16 + 1u] += wk * dn0[j16 + 1u];
                            acc0[t16 + 2u] += wk * dn0[j16 + 2u]; acc0[t16 + 3u] += wk * dn0[j16 + 3u];
                            acc0[t16 + 4u] += wk * dn0[j16 + 4u]; acc0[t16 + 5u] += wk * dn0[j16 + 5u];
                        }
                    } else if (rid == 2u) {
                        for (uint32_t j = 0u; j < mp; ++j) {
                            const uint32_t t16 = uint32_t(tok[j]) * 16u, j16 = j * 16u;
                            const float wk = ink_bits_f32(uint32_t(wt[j]) << 16);
                            acc0[t16 + 13u] += wk * dn0[j16 + 13u]; acc0[t16 + 14u] += wk * dn0[j16 + 14u];
                            acc0[t16 + 15u] += wk * dn0[j16 + 15u];
                            acc1[t16 + 0u]  += wk * dn1[j16 + 0u];  acc1[t16 + 1u]  += wk * dn1[j16 + 1u];
                            acc1[t16 + 2u]  += wk * dn1[j16 + 2u];
                        }
                    } else if (rid == 3u) {
                        for (uint32_t j = 0u; j < mp; ++j) {
                            const uint32_t t16 = uint32_t(tok[j]) * 16u + 3u, j16 = j * 16u + 3u;
                            const float wk = ink_bits_f32(uint32_t(wt[j]) << 16);
                            acc1[t16 + 0u] += wk * dn1[j16 + 0u]; acc1[t16 + 1u] += wk * dn1[j16 + 1u];
                            acc1[t16 + 2u] += wk * dn1[j16 + 2u]; acc1[t16 + 3u] += wk * dn1[j16 + 3u];
                            acc1[t16 + 4u] += wk * dn1[j16 + 4u]; acc1[t16 + 5u] += wk * dn1[j16 + 5u];
                        }
                    } else {
                        for (uint32_t j = 0u; j < mp; ++j) {
                            const uint32_t t16 = uint32_t(tok[j]) * 16u + 9u, j16 = j * 16u + 9u;
                            const float wk = ink_bits_f32(uint32_t(wt[j]) << 16);
                            acc1[t16 + 0u] += wk * dn1[j16 + 0u]; acc1[t16 + 1u] += wk * dn1[j16 + 1u];
                            acc1[t16 + 2u] += wk * dn1[j16 + 2u]; acc1[t16 + 3u] += wk * dn1[j16 + 3u];
                            acc1[t16 + 4u] += wk * dn1[j16 + 4u]; acc1[t16 + 5u] += wk * dn1[j16 + 5u];
                            acc1[t16 + 6u] += wk * dn1[j16 + 6u];
                        }
                    }
                }
            }
        }
    } else if (mode == INK_CPU_FA2_RELADD) {
        auto * __restrict__ qk_out = (float *)m.x_act_addr;
        const auto * __restrict__ rel_out = (const float *)m.w_base_l1;
        const auto * __restrict__ r_pos = (const uint32_t *)m.vec_src0;
        const uint32_t r_cnt = m.num_strips;
        const uint32_t n_ks = m.num_sub >> 4;
        const uint32_t st_f32 = m.k_tiles;
        const uint32_t t_dmin = m.num_rows;
        uint32_t ri0, ri1;
        ink_cpu_split5(r_cnt, rid, ri0, ri1);
        for (uint32_t ri = ri0; ri < ri1; ++ri) {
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
                    q0[c] += r0[rc]; q1[c] += r1[rc]; q2[c] += r2[rc];
                }
                if (rem_hi < 16u) {
                    const float * __restrict__ l0 = rel_out + (rs_hi - 1u) * st_f32 + h_off;
                    const float * __restrict__ l1 = l0 + 16u;
                    const float * __restrict__ l2 = l0 + 32u;
                    for (; c < 16u; ++c) {
                        const uint32_t rc = 15u - (c - rem_hi);
                        q0[c] += l0[rc]; q1[c] += l1[rc]; q2[c] += l2[rc];
                    }
                }
            }
        }
    } else if (mode == INK_CPU_FA2_MASK_REL) {
        auto * __restrict__ qk_out = (float *)m.x_act_addr;
        const auto * __restrict__ rel_out = (const float *)m.w_base_l1;
        const auto * __restrict__ r_pos = (const uint32_t *)m.vec_src0;
        const auto * __restrict__ r_kv_start = (const uint32_t *)m.vec_src1;
        const uint32_t r_cnt = m.num_strips;
        const uint32_t cnt = m.num_sub;
        const uint32_t n_ks = m.out_base_l1 >> 4;
        const uint32_t st_f32 = m.k_tiles;
        const uint32_t t = m.vec_out;
        const uint32_t d_min = m.pack_l1_acc;
        uint32_t ri0, ri1;
        ink_cpu_split5(r_cnt, rid, ri0, ri1);
        for (uint32_t ri = ri0; ri < ri1; ++ri) {
            const uint32_t h_off = ri * 48u;
            const uint32_t rp = r_pos[ri];
            const uint32_t rks = r_kv_start[ri];
            for (uint32_t ks = 0u; ks < n_ks; ++ks) {
                float * __restrict__ q0 = qk_out + ks * st_f32 + h_off;
                float * __restrict__ q1 = q0 + 16u;
                float * __restrict__ q2 = q0 + 32u;
                const uint32_t c_base = ks << 4;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t ci = c_base + c;
                    if (ci < cnt) {
                        const uint32_t kt_pos = t + ci;
                        if (kt_pos >= rks && kt_pos <= rp) {
                            const uint32_t dist = rp - kt_pos;
                            if (dist < INK_REL_EXTENT) {
                                const uint32_t dd = dist - d_min;
                                const uint32_t rb = (dd >> 4) * st_f32 + h_off + (dd & 15u);
                                q0[c] += rel_out[rb + 0u];
                                q1[c] += rel_out[rb + 16u];
                                q2[c] += rel_out[rb + 32u];
                            }
                        } else {
                            q0[c] = -1e30f; q1[c] = -1e30f; q2[c] = -1e30f;
                        }
                    } else {
                        q0[c] = -1e30f; q1[c] = -1e30f; q2[c] = -1e30f;
                    }
                }
            }
        }
    } else if (mode == INK_CPU_SCONV_PROJ) {
        const auto * __restrict__ xb = (const uint16_t *)m.x_act_addr;
        const auto * __restrict__ wbuf = (const float *)m.w_base_l1;
        auto * __restrict__ out = (float *)m.out_base_l1;
        const uint32_t total = m.num_strips;
        const uint32_t M_ch = m.num_sub;
        for (uint32_t rt = rid; rt < total; rt += 5u) {
            const uint32_t r = rt >> 2;
            const float * __restrict__ wrow = wbuf + (rt & 3u) * INK_DIM;
            float acc = 0.0f;
            for (uint32_t kt = 0u; kt < INK_DIM_STRIPS; ++kt) {
                const auto * __restrict__ xr32 = (const uint32_t *)(xb + (kt * M_ch + r) * 16u);
                const float * __restrict__ wrp = wrow + kt * 16u;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t w = xr32[k];
                    acc += wrp[k * 2u] * ink_bits_f32(w << 16) +
                           wrp[k * 2u + 1u] * ink_bits_f32(w & 0xFFFF0000u);
                }
            }
            out[rt] = acc;
        }
    } else if (mode == INK_CPU_MOE_TRANSPOSE_2A) {
        const auto * __restrict__ src_base = (const uint8_t *)m.x_act_addr;
        auto * __restrict__ x_base32 = (uint32_t *)m.out_base_l1;
        const uint32_t bank = m.num_strips;
        const uint32_t row_rd_b = m.num_sub;
        const uint32_t m_cnt = m.k_tiles;
        const uint32_t R_e = m.num_rows;
        const uint32_t x_tb_u32 = m.vec_src0;
        uint32_t s_lo, s_hi;
        ink_cpu_split5(INK_DIM_SPB, rid, s_lo, s_hi);
        for (uint32_t s = s_lo; s < s_hi; ++s) {
            const uint32_t g_strip = s * 8u + bank;
            const uint32_t in_off = s * 32u;
            uint32_t * __restrict__ dst_s = x_base32 + g_strip * x_tb_u32;
            for (uint32_t r = 0u; r < m_cnt; ++r) {
                const auto * __restrict__ src32 = (const uint32_t *)(src_base + r * row_rd_b + in_off);
                uint32_t * __restrict__ dr = dst_s + r * 8u;
                dr[0] = src32[0]; dr[1] = src32[1]; dr[2] = src32[2]; dr[3] = src32[3];
                dr[4] = src32[4]; dr[5] = src32[5]; dr[6] = src32[6]; dr[7] = src32[7];
            }
            for (uint32_t r = m_cnt; r < R_e; ++r) {
                uint32_t * __restrict__ dr = dst_s + r * 8u;
                dr[0] = dr[1] = dr[2] = dr[3] = dr[4] = dr[5] = dr[6] = dr[7] = 0u;
            }
        }
    } else if (mode == INK_CPU_FA2_OPACK) {
        const auto * __restrict__ o_loc = (const float *)m.x_act_addr;
        const auto * __restrict__ gp = (const float *)m.w_base_l1;
        const auto * __restrict__ l_bcast = (const float *)m.vec_src0;
        auto * __restrict__ o_bf16 = (uint16_t *)m.out_base_l1;
        const uint32_t r_cnt = m.num_strips;
        const uint32_t st_f32 = m.k_tiles;
        uint32_t ri0, ri1;
        ink_cpu_split5(r_cnt, rid, ri0, ri1);
        for (uint32_t ri = ri0; ri < ri1; ++ri) {
            for (uint32_t g = 0u; g < 3u; ++g) {
                const uint32_t h = ri * 3u + g;
                const float inv_l = ink_fast_rcp(l_bcast[h * 16u]);
                const float * __restrict__ gh = gp + h * 128u;
                for (uint32_t ds = 0u; ds < 8u; ++ds) {
                    const float * __restrict__ oh = o_loc + ds * st_f32 + h * 16u;
                    auto * __restrict__ dst32 = (uint32_t *)(o_bf16 + ri * 384u + g * 128u + ds * 16u);
                    const float * __restrict__ ghs = gh + ds * 16u;
                    for (uint32_t d = 0u; d < 16u; d += 2u) {
                        dst32[d >> 1] = ink_f32_to_bf16(oh[d] * inv_l * ghs[d]) |
                                        (ink_f32_to_bf16(oh[d + 1u] * inv_l * ghs[d + 1u]) << 16);
                    }
                }
            }
        }
    } else if (mode == INK_CPU_FA2_TRANSPOSE_CH) {
        const auto * __restrict__ src_st = (const uint32_t *)m.x_act_addr;
        auto * __restrict__ dst_rows = (uint32_t *)m.out_base_l1;
        const uint32_t n_st = m.num_strips;
        const uint32_t rc = m.num_sub;
        uint32_t r0, r1;
        ink_cpu_split5(rc, rid, r0, r1);
        for (uint32_t r = r0; r < r1; ++r) {
            uint32_t * __restrict__ dr_base = dst_rows + r * n_st * 16u;
            for (uint32_t s = 0u; s < n_st; ++s) {
                const uint32_t * __restrict__ sr = src_st + (s * rc + r) * 16u;
                uint32_t * __restrict__ dr = dr_base + s * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    dr[k] = sr[k]; dr[k + 1u] = sr[k + 1u]; dr[k + 2u] = sr[k + 2u]; dr[k + 3u] = sr[k + 3u];
                }
            }
        }
    } else if (mode == INK_CPU_ROUTER_TOP8) {
        const auto * __restrict__ rlog_base = (const float *)m.x_act_addr;
        const auto * __restrict__ rb = (const float *)m.w_base_l1;
        const auto * __restrict__ f2 = (const float *)m.vec_src0;
        auto * __restrict__ rt_out = (InkPfRoute *)m.out_base_l1;
        const uint32_t r0_base = m.num_strips;
        const uint32_t rc = m.num_sub;
        const uint32_t st_f32 = m.k_tiles;
        const float route_scale = ink_bits_f32(m.vec_src1);
        uint32_t i0, i1;
        ink_cpu_split5(rc, rid, i0, i1);
        for (uint32_t ri = i0; ri < i1; ++ri) {
            const uint32_t r = r0_base + ri;
            InkPfRoute * __restrict__ rt = rt_out + ri;
            float scores[INK_NUM_EXPERTS], key[INK_NUM_EXPERTS];
            for (uint32_t b = 0u; b < 8u; ++b) {
                const float * __restrict__ bp = rlog_base + b * st_f32 + r * 16u;
                const float * __restrict__ rbp = rb + b * 16u;
                float * __restrict__ sp = scores + b * 16u;
                float * __restrict__ kp = key + b * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float s = ink_fast_sigmoidf(bp[k]);
                    sp[k] = s;
                    kp[k] = s + rbp[k];
                }
            }
            float wsum = 0.0f;
            for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
                uint32_t best = 0u; float bv = -1e30f;
                for (uint32_t e = 0u; e < INK_NUM_EXPERTS; ++e) if (key[e] > bv) { bv = key[e]; best = e; }
                key[best] = -1e30f;
                rt->idx[k] = uint8_t(best);
                rt->w[k] = scores[best];
                wsum += scores[best];
            }
            const float inv_ws = ink_fast_rcp(wsum + 1e-20f) * route_scale;
            for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
                const float wv = rt->w[k] * inv_ws * f2[rt->idx[k]];
                rt->w[k] = wv;
                rt->w_bf16[k] = uint16_t(ink_f32_to_bf16(wv));
            }
        }
    } else if (mode == INK_CPU_FA2_PACK_QR) {
        const auto * __restrict__ qp = (const float *)m.x_act_addr;
        const auto * __restrict__ rp = (const float *)m.w_base_l1;
        auto * __restrict__ qx = (uint16_t *)m.out_base_l1;
        auto * __restrict__ rx = (uint16_t *)m.vec_out;
        const uint32_t r_cnt = m.num_strips;
        const uint32_t pos0_row = m.num_sub;
        const uint32_t R_sc = m.k_tiles;
        const bool is_full = (m.num_rows != 0u);
        constexpr float kQkClip = 22.627416997969522f;
        constexpr float kRelClip = 8.0f;
        constexpr float kInvS128 = 0.08838834764831845f;
        constexpr float kLsAlpha = 0.1f;
        constexpr float kLsInvF  = 1.0f / 8192.0f;
        uint32_t ri0, ri1;
        ink_cpu_split5(r_cnt, rid, ri0, ri1);
        for (uint32_t ri = ri0; ri < ri1; ++ri) {
            const uint32_t p_abs = pos0_row + ri;
            const float tau = (is_full && p_abs + 1u > 8192u)
                                  ? (1.0f + kLsAlpha * ink_fast_logf_ge1(float(p_abs + 1u) * kLsInvF))
                                  : 1.0f;
            for (uint32_t g = 0u; g < 3u; ++g) {
                const uint32_t h = ri * 3u + g;
                const float * __restrict__ qh = qp + h * 128u;
                float n2 = 0.0f;
                for (uint32_t d = 0u; d < 128u; d += 4u) {
                    n2 += qh[d] * qh[d] + qh[d + 1u] * qh[d + 1u] + qh[d + 2u] * qh[d + 2u] + qh[d + 3u] * qh[d + 3u];
                }
                const float norm = n2 * ink_fast_rsqrt(n2 + 1e-12f);
                float sc = kQkClip * ink_fast_rcp(norm + 1e-6f);
                if (sc > 1.0f) sc = 1.0f;
                sc *= tau * kInvS128;
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    uint16_t * __restrict__ dst = qx + (kt * R_sc + h) * 16u;
                    const float * __restrict__ qs = qh + kt * 16u;
                    for (uint32_t d = 0u; d < 16u; ++d) dst[d] = uint16_t(ink_f32_to_bf16(qs[d] * sc));
                }
                const float * __restrict__ rh = rp + h * 16u;
                float rn2 = 0.0f;
                for (uint32_t d = 0u; d < 16u; d += 4u) {
                    rn2 += rh[d] * rh[d] + rh[d + 1u] * rh[d + 1u] + rh[d + 2u] * rh[d + 2u] + rh[d + 3u] * rh[d + 3u];
                }
                const float rnorm = rn2 * ink_fast_rsqrt(rn2 + 1e-12f);
                float rsc = kRelClip * ink_fast_rcp(rnorm + 1e-6f);
                if (rsc > 1.0f) rsc = 1.0f;
                rsc *= tau;
                uint16_t * __restrict__ rdst = rx + h * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) rdst[d] = uint16_t(ink_f32_to_bf16(rh[d] * rsc));
            }
        }
        if (rid == 4u) {
            const uint32_t n_qh = r_cnt * 3u;
            for (uint32_t h = n_qh; h < R_sc; ++h) {
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    auto *d32 = (uint32_t *)(qx + (kt * R_sc + h) * 16u);
                    d32[0] = d32[1] = d32[2] = d32[3] = d32[4] = d32[5] = d32[6] = d32[7] = 0u;
                }
                auto *r32 = (uint32_t *)(rx + h * 16u);
                r32[0] = r32[1] = r32[2] = r32[3] = r32[4] = r32[5] = r32[6] = r32[7] = 0u;
            }
        }
    } else if (mode == INK_CPU_SCONV_PREP) {
        // 5-RISC parallel build of taps_b[18][4][4][16] + x_ext[18][67][16] + hist update for 1-launch SCONV4(18u)!
        const auto * __restrict__ tp = (const float *)m.x_act_addr;
        auto * __restrict__ hp = (float *)m.w_base_l1;
        const auto * __restrict__ in_f = (const float *)m.vec_src0;
        auto * __restrict__ taps_b = (float *)m.out_base_l1;
        auto * __restrict__ x_ext = (float *)m.vec_out;
        const uint32_t n_st = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t in_st_f32 = m.k_tiles;
        uint32_t s_lo, s_hi;
        ink_cpu_split5(n_st, rid, s_lo, s_hi);
        for (uint32_t s = s_lo; s < s_hi; ++s) {
            for (uint32_t t = 0u; t < 4u; ++t) {
                const float * __restrict__ ts = tp + s * 64u + t * 16u;
                float * __restrict__ td = taps_b + s * 256u + t * 64u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float v = ts[k];
                    td[0u + k] = v; td[16u + k] = v; td[32u + k] = v; td[48u + k] = v;
                }
            }
            auto * __restrict__ xe32 = (uint32_t *)(x_ext + s * (67u * 16u));
            auto * __restrict__ hp32 = (uint32_t *)(hp + s * 48u);
            const auto * __restrict__ in32 = (const uint32_t *)(in_f + s * in_st_f32);
            for (uint32_t k = 0u; k < 16u; ++k) {
                xe32[0u  + k] = hp32[32u + k];
                xe32[16u + k] = hp32[16u + k];
                xe32[32u + k] = hp32[0u  + k];
            }
            const uint32_t n_u32 = M * 16u;
            for (uint32_t i = 0u; i < n_u32; ++i) xe32[48u + i] = in32[i];
            const uint32_t m0 = M * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                hp32[0u  + k] = xe32[m0 + 32u + k];
                hp32[16u + k] = xe32[m0 + 16u + k];
                hp32[32u + k] = xe32[m0 + 0u  + k];
            }
        }
    } else if (mode == INK_CPU_WO_TRANSPOSE) {
        const auto * __restrict__ src_rows = (const uint32_t *)m.x_act_addr;
        auto * __restrict__ dst_strips = (uint32_t *)m.out_base_l1;
        const uint32_t M_ch = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t st_u32 = M_ch * 8u;
        uint32_t lt0, lt1;
        ink_cpu_split5(24u, rid, lt0, lt1);
        for (uint32_t lt = lt0; lt < lt1; ++lt) {
            uint32_t * __restrict__ ds = dst_strips + lt * st_u32;
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t * __restrict__ sr = src_rows + r * 192u + lt * 8u;
                uint32_t * __restrict__ dr = ds + r * 8u;
                dr[0] = sr[0]; dr[1] = sr[1]; dr[2] = sr[2]; dr[3] = sr[3];
                dr[4] = sr[4]; dr[5] = sr[5]; dr[6] = sr[6]; dr[7] = sr[7];
            }
            for (uint32_t r = M; r < M_ch; ++r) {
                uint32_t * __restrict__ dr = ds + r * 8u;
                dr[0] = dr[1] = dr[2] = dr[3] = dr[4] = dr[5] = dr[6] = dr[7] = 0u;
            }
        }
    } else if (mode == INK_CPU_PACK_X_MLP) {
        const auto * __restrict__ x_act = (const uint32_t *)m.x_act_addr;
        auto * __restrict__ dst_rows = (uint32_t *)m.out_base_l1;
        const uint32_t bank = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t st_u32 = m.k_tiles * 8u;
        uint32_t r0, r1;
        ink_cpu_split5(M, rid, r0, r1);
        for (uint32_t r = r0; r < r1; ++r) {
            uint32_t * __restrict__ dr = dst_rows + r * 144u;
            for (uint32_t s = 0u; s < INK_DIM_SPB; ++s) {
                const uint32_t * __restrict__ sr = x_act + (s * 8u + bank) * st_u32 + r * 8u;
                uint32_t * __restrict__ d = dr + s * 8u;
                d[0] = sr[0]; d[1] = sr[1]; d[2] = sr[2]; d[3] = sr[3];
                d[4] = sr[4]; d[5] = sr[5]; d[6] = sr[6]; d[7] = sr[7];
            }
        }
    } else if (mode == INK_CPU_KV_TRANSPOSE) {
        const auto * __restrict__ src_strips = (const uint32_t *)m.x_act_addr;
        auto * __restrict__ dst_rows = (uint32_t *)m.out_base_l1;
        const uint32_t M = m.num_sub;
        uint32_t r0, r1;
        ink_cpu_split5(M, rid, r0, r1);
        for (uint32_t r = r0; r < r1; ++r) {
            uint32_t * __restrict__ dr = dst_rows + r * 64u;
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t * __restrict__ sr = src_strips + s * 512u + r * 8u;
                uint32_t * __restrict__ d = dr + s * 8u;
                d[0] = sr[0]; d[1] = sr[1]; d[2] = sr[2]; d[3] = sr[3];
                d[4] = sr[4]; d[5] = sr[5]; d[6] = sr[6]; d[7] = sr[7];
            }
        }
    } else if (mode == INK_CPU_MT_MSGGATE) {
        // 5-RISC parallel MessageGate apply: x[r][s*16+k] = (1 - tanh(fg)) * x + tanh(gn) * m_vec
        const auto * __restrict__ fg = (const float *)m.x_act_addr;
        const auto * __restrict__ gn = (const float *)m.w_base_l1;
        const auto * __restrict__ m_vec = (const float *)m.vec_src0;
        auto * __restrict__ x = (float *)m.out_base_l1;
        const uint32_t dsn = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t strip_f32 = m.k_tiles;
        const uint32_t p1_off = 2u * dsn * strip_f32;
        uint32_t r0, r1;
        ink_cpu_split5(M, rid, r0, r1);
        for (uint32_t s = 0u; s < dsn; ++s) {
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t pass_off = (r >= 32u) ? p1_off : 0u;
                const uint32_t rl = (r >= 32u) ? (r - 32u) : r;
                const float * __restrict__ fp = fg + pass_off + s * strip_f32 + rl * 16u;
                const float * __restrict__ gp = gn + pass_off + s * strip_f32 + rl * 16u;
                float * __restrict__ xr = x + r * 32u + s * 16u;
                const float * __restrict__ mr = m_vec + r * 32u + s * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float fx = fp[k], gx = gp[k];
                    const float fx2 = fx * fx, gx2 = gx * gx;
                    if (fx2 <= 12.25f && gx2 <= 12.25f) {
                        const float fn = fx * (945.0f + fx2 * (105.0f + fx2));
                        const float fd = 945.0f + fx2 * (420.0f + 15.0f * fx2);
                        const float gn_v = gx * (945.0f + gx2 * (105.0f + gx2));
                        const float gd = 945.0f + gx2 * (420.0f + 15.0f * gx2);
                        const float inv = ink_fast_rcp(fd * gd);
                        xr[k] = (1.0f - fn * (gd * inv)) * xr[k] + (gn_v * (fd * inv)) * mr[k];
                    } else {
                        xr[k] = (1.0f - ink_fast_tanhf(fx)) * xr[k] + ink_fast_tanhf(gx) * mr[k];
                    }
                }
            }
        }
    } else if (mode == INK_CPU_MT_SWIGLU) {
        // 5-RISC parallel SoftcappedSwiGLU for cmd_step_mt MoE step 10a!
        // m.x_act_addr = array of InkMtSwiTask (8 u32s each): {gp, up, act, row_list, cnt, R_e, f13_bits, gathered}
        const auto * __restrict__ tasks = (const uint32_t *)m.x_act_addr;
        const uint32_t epn = m.num_strips;
        const uint32_t tot_rows = m.num_sub;
        uint32_t w0, w1;
        ink_cpu_split5(tot_rows, rid, w0, w1);
        uint32_t cur = 0u;
        for (uint32_t i = 0u; i < epn; ++i) {
            const uint32_t *tk = tasks + i * 8u;
            const uint32_t cnt = tk[4];
            const uint32_t R_e = tk[5];
            const uint32_t next = cur + cnt;
            const uint32_t j0 = (w0 > cur) ? (w0 - cur) : 0u;
            const uint32_t j1 = (w1 < next) ? ((w1 > cur) ? (w1 - cur) : 0u) : cnt;
            if (j0 < j1) {
                const auto * __restrict__ gp = (const float *)tk[0];
                const auto * __restrict__ up = (const float *)tk[1];
                auto * __restrict__ act = (uint16_t *)tk[2];
                const auto * __restrict__ rlist = (const uint8_t *)tk[3];
                const float f13_e = ink_bits_f32(tk[6]);
                const uint32_t gmode = tk[7];
                const uint32_t p1_f32 = m.k_tiles;
                for (uint32_t j = j0; j < j1; ++j) {
                    const uint32_t row_idx = (gmode == 1u) ? j : uint32_t(rlist[j]);
                    const uint32_t p_off = (gmode == 2u && row_idx >= 32u) ? p1_f32 : 0u;
                    const uint32_t rl = (gmode == 2u && row_idx >= 32u) ? (row_idx - 32u) : row_idx;
                    const float * __restrict__ gr = gp + p_off + rl * 16u;
                    const float * __restrict__ ur = up + p_off + rl * 16u;
                    uint16_t * __restrict__ ar = act + j * 16u;
                    for (uint32_t d = 0u; d < 16u; ++d) {
                        const float g = gr[d] * f13_e;
                        const float u = ur[d] * f13_e;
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
                            const float inv_all = ink_fast_rcp(gd_ud * sd);
                            const float gcap_ucap = (100.0f * gn * un) * (sd * inv_all);
                            const float sig = 0.5f + 0.5f * sn * (gd_ud * inv_all);
                            ar[d] = uint16_t(ink_f32_to_bf16(gcap_ucap * sig));
                        } else {
                            ar[d] = uint16_t(ink_f32_to_bf16(4.0f * ink_fast_tanhf(gx) * ink_fast_sigmoidf(g) * 25.0f * ink_fast_tanhf(ux)));
                        }
                    }
                }
            }
            if (rid == 4u && cnt < R_e) {
                auto * __restrict__ act = (uint16_t *)tk[2];
                for (uint32_t j = cnt; j < R_e; ++j) {
                    auto *d32 = (uint32_t *)(act + j * 16u);
                    d32[0] = d32[1] = d32[2] = d32[3] = d32[4] = d32[5] = d32[6] = d32[7] = 0u;
                }
            }
            cur = next;
        }
    } else if (mode == INK_CPU_MT_BRES_MIX) {
        // 5-RISC parallel FUSED BlockRes softmax + weighted sum:
        // m.x_act_addr = bs[0] (stride 8192 B), m.w_base_l1 = tmp1, m.vec_src0 = gdot[M*ns], m.out_base_l1 = out
        // m.num_strips = n_el, m.num_sub = M, m.k_tiles = nb
        const auto * __restrict__ bs0 = (const float *)m.x_act_addr;
        const auto * __restrict__ t1_base = (const float *)m.w_base_l1;
        const auto * __restrict__ gdot_arr = (const float *)m.vec_src0;
        auto * __restrict__ out_base = (float *)m.out_base_l1;
        const uint32_t n_el = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t nb = m.k_tiles;
        const uint32_t ns = nb + 1u;
        uint32_t r0, r1;
        ink_cpu_split5(M, rid, r0, r1);
        for (uint32_t r = r0; r < r1; ++r) {
            const float * __restrict__ gd = gdot_arr + r * ns;
            float wr[5];
            float mx = gd[0];
            for (uint32_t j = 1u; j < ns; ++j) if (gd[j] > mx) mx = gd[j];
            float wsum = 0.0f;
            for (uint32_t j = 0u; j < ns; ++j) {
                const float wv = ink_fast_expf(gd[j] - mx);
                wr[j] = wv;
                wsum += wv;
            }
            const float inv_w = ink_fast_rcp(wsum);
            for (uint32_t j = 0u; j < ns; ++j) wr[j] *= inv_w;
            const float * __restrict__ t1 = t1_base + r * 32u;
            float * __restrict__ orow = out_base + r * 32u;
            if (nb == 1u) {
                const float w0 = wr[0], w1 = wr[1];
                const float * __restrict__ b0 = bs0 + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) orow[i] = w0 * b0[i] + w1 * t1[i];
            } else if (nb == 2u) {
                const float w0 = wr[0], w1 = wr[1], w2 = wr[2];
                const float * __restrict__ b0 = bs0 + r * 32u, * __restrict__ b1 = bs0 + 2048u + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) orow[i] = w0 * b0[i] + w1 * b1[i] + w2 * t1[i];
            } else if (nb == 3u) {
                const float w0 = wr[0], w1 = wr[1], w2 = wr[2], w3 = wr[3];
                const float * __restrict__ b0 = bs0 + r * 32u, * __restrict__ b1 = bs0 + 2048u + r * 32u, * __restrict__ b2 = bs0 + 4096u + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) orow[i] = w0 * b0[i] + w1 * b1[i] + w2 * b2[i] + w3 * t1[i];
            } else if (nb == 4u) {
                const float w0 = wr[0], w1 = wr[1], w2 = wr[2], w3 = wr[3], w4 = wr[4];
                const float * __restrict__ b0 = bs0 + r * 32u, * __restrict__ b1 = bs0 + 2048u + r * 32u, * __restrict__ b2 = bs0 + 4096u + r * 32u, * __restrict__ b3 = bs0 + 6144u + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) orow[i] = w0 * b0[i] + w1 * b1[i] + w2 * b2[i] + w3 * b3[i] + w4 * t1[i];
            } else {
                const float w0 = wr[0];
                for (uint32_t i = 0u; i < n_el; ++i) orow[i] = w0 * t1[i];
            }
        }
    } else if (mode == INK_CPU_MT_PACK_NORM) {
        // 5-RISC parallel BF16 pack with per-row inv_rms and optional norm weight nw[n_el]!
        // m.x_act_addr = in[32][32], m.w_base_l1 = inv[M] (FP32), m.vec_src0 = opt nw[n_el] (FP32 or 0), m.out_base_l1 = tx BF16
        // m.num_strips = dsn, m.num_sub = M, m.k_tiles = R
        const auto * __restrict__ in_f = (const float *)m.x_act_addr;
        const auto * __restrict__ inv_f = (const float *)m.w_base_l1;
        const auto * __restrict__ nw = (const float *)m.vec_src0;
        auto * __restrict__ tx = (uint16_t *)m.out_base_l1;
        const uint32_t dsn = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t R = m.k_tiles;
        const uint32_t tile_u16 = R * 16u;
        uint32_t r0, r1;
        ink_cpu_split5(M, rid, r0, r1);
        if (nw != nullptr) {
            for (uint32_t r = r0; r < r1; ++r) {
                const float iv = inv_f[r];
                const float * __restrict__ sr = in_f + r * 32u;
                for (uint32_t s = 0u; s < dsn; ++s) {
                    uint16_t * __restrict__ dst = tx + s * tile_u16 + r * 16u;
                    const float * __restrict__ ss = sr + s * 16u;
                    const float * __restrict__ nws = nw + s * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = uint16_t(ink_f32_to_bf16(ss[k] * iv * nws[k]));
                }
            }
        } else {
            for (uint32_t r = r0; r < r1; ++r) {
                const float iv = inv_f[r];
                const float * __restrict__ sr = in_f + r * 32u;
                for (uint32_t s = 0u; s < dsn; ++s) {
                    uint16_t * __restrict__ dst = tx + s * tile_u16 + r * 16u;
                    const float * __restrict__ ss = sr + s * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = uint16_t(ink_f32_to_bf16(ss[k] * iv));
                }
            }
        }
        if (rid == 4u && M < R) {
            for (uint32_t s = 0u; s < dsn; ++s) {
                for (uint32_t r = M; r < R; ++r) {
                    auto *d32 = (uint32_t *)(tx + s * tile_u16 + r * 16u);
                    d32[0] = d32[1] = d32[2] = d32[3] = d32[4] = d32[5] = d32[6] = d32[7] = 0u;
                }
            }
        }
    } else if (mode == INK_CPU_MT_DN_ACC) {
        // 5-RISC parallel scatter-add for batched MoE dn: st.tmp0[r][i] += wk * dn_all[...]
        // Splits element index i in [0..n_el) across 5 RISCs -> ZERO write conflicts across rows r!
        // m.x_act_addr = dn_all, m.out_base_l1 = st.tmp0, m.w_base_l1 = dn_tasks[n_b * 4 u32s]: {dn_ptr, rlist_ptr, rw_ptr, cnt}
        // m.num_strips = n_b, m.num_sub = dsn, m.k_tiles = sf_e
        const auto * __restrict__ tasks = (const uint32_t *)m.w_base_l1;
        auto * __restrict__ tmp0 = (float *)m.out_base_l1;
        const uint32_t n_b = m.num_strips;
        const uint32_t dsn = m.num_sub;
        const uint32_t sf_e = m.k_tiles;
        const uint32_t n_el = dsn * 16u;
        uint32_t i0, i1;
        ink_cpu_split5(n_el, rid, i0, i1);
        for (uint32_t bi = 0u; bi < n_b; ++bi) {
            const uint32_t *tk = tasks + bi * 4u;
            const auto * __restrict__ dn = (const float *)tk[0];
            const auto * __restrict__ rlist = (const uint8_t *)tk[1];
            const auto * __restrict__ rw = (const float *)tk[2];
            const uint32_t cnt = tk[3];
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t r = uint32_t(rlist[j]);
                const float wk = rw[j];
                float * __restrict__ dst = tmp0 + r * 32u;
                for (uint32_t i = i0; i < i1; ++i) {
                    const uint32_t s = i >> 4, k = i & 15u;
                    dst[i] += wk * dn[s * sf_e + j * 16u + k];
                }
            }
        }
    } else if (mode == INK_CPU_MT_SCONV) {
        // 5-RISC parallel hidden ShortConv for BOTH group_len == 1 (plain B=1..64) AND group_len > 1 (spec verify/prefill)!
        // m.x_act_addr = in_s[64][32], m.out_base_l1 = out_s[64][32], m.w_base_l1 = taps[dsn*64],
        // m.vec_src0 = h_rd (stride 96 f32), m.vec_out = h_wr (stride 96 f32),
        // m.num_strips = dsn, m.num_sub = M, m.k_tiles = group_len (<=1: per-row), m.num_rows = snap_conv (0/1)
        const auto * __restrict__ in_s = (const float *)m.x_act_addr;
        auto * __restrict__ out_s = (float *)m.out_base_l1;
        const auto * __restrict__ tp = (const float *)m.w_base_l1;
        const auto * __restrict__ h_rd = (const float *)m.vec_src0;
        auto * __restrict__ h_wr = (float *)m.vec_out;
        const uint32_t dsn = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t gl = m.k_tiles;
        const uint32_t h_stride = dsn * 48u; // compact: 48 f32 (192 B) for dsn=1, 96 f32 (384 B) for dsn=2!
        if (gl <= 1u) {
            uint32_t r0, r1;
            ink_cpu_split5(M, rid, r0, r1);
            for (uint32_t r = r0; r < r1; ++r) {
                const float * __restrict__ inr = in_s + r * 32u;
                float * __restrict__ outr = out_s + r * 32u;
                const float * __restrict__ hcur = h_rd + r * h_stride;
                float * __restrict__ hout = h_wr + r * h_stride;
                for (uint32_t s = 0u; s < dsn; ++s) {
                    const float * __restrict__ t0 = tp + s * 64u, * __restrict__ t1 = t0 + 16u;
                    const float * __restrict__ t2 = t0 + 32u, * __restrict__ t3 = t0 + 48u;
                    const float * __restrict__ h0 = hcur + s * 48u, * __restrict__ h1 = h0 + 16u, * __restrict__ h2 = h0 + 32u;
                    float * __restrict__ o0 = hout + s * 48u, * __restrict__ o1 = o0 + 16u, * __restrict__ o2 = o0 + 32u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float x0 = ink_bits_f32(ink_f32_to_bf16(inr[s * 16u + k]) << 16);
                        const float y = t0[k] * x0 + t1[k] * h0[k] + t2[k] * h1[k] + t3[k] * h2[k];
                        outr[s * 16u + k] = ink_bits_f32(ink_f32_to_bf16(y) << 16);
                        o2[k] = h1[k]; o1[k] = h0[k]; o0[k] = x0;
                    }
                }
            }
        } else {
            const bool snap = (m.num_rows != 0u);
            const uint32_t n_grp = (M + gl - 1u) / gl;
            uint32_t g0, g1;
            ink_cpu_split5(n_grp, rid, g0, g1);
            for (uint32_t g = g0; g < g1; ++g) {
                float hloc[96];
                const float * __restrict__ hsrc = h_rd + g * h_stride;
                for (uint32_t i = 0u; i < h_stride; ++i) hloc[i] = hsrc[i];
                const uint32_t r_start = g * gl;
                const uint32_t r_end = (r_start + gl < M) ? (r_start + gl) : M;
                for (uint32_t r = r_start; r < r_end; ++r) {
                    const float * __restrict__ inr = in_s + r * 32u;
                    float * __restrict__ outr = out_s + r * 32u;
                    for (uint32_t s = 0u; s < dsn; ++s) {
                        const float * __restrict__ t0 = tp + s * 64u, * __restrict__ t1 = t0 + 16u;
                        const float * __restrict__ t2 = t0 + 32u, * __restrict__ t3 = t0 + 48u;
                        float * __restrict__ h0 = hloc + s * 48u, * __restrict__ h1 = h0 + 16u, * __restrict__ h2 = h0 + 32u;
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            const float x0 = ink_bits_f32(ink_f32_to_bf16(inr[s * 16u + k]) << 16);
                            const float y = t0[k] * x0 + t1[k] * h0[k] + t2[k] * h1[k] + t3[k] * h2[k];
                            outr[s * 16u + k] = ink_bits_f32(ink_f32_to_bf16(y) << 16);
                            h2[k] = h1[k]; h1[k] = h0[k]; h0[k] = x0;
                        }
                    }
                    if (snap) {
                        float * __restrict__ hd = h_wr + r * h_stride;
                        for (uint32_t i = 0u; i < h_stride; ++i) hd[i] = hloc[i];
                    }
                }
                if (!snap) {
                    float * __restrict__ hd = h_wr + g * h_stride;
                    for (uint32_t i = 0u; i < h_stride; ++i) hd[i] = hloc[i];
                }
            }
        }
    } else if (mode == INK_CPU_MT_BRES_DOT) {
        // 5-RISC parallel BlockRes dot product: ldot[r*ns + j] = dot(rq, s[j][r])
        // m.x_act_addr = bs[0] (stride 1024 f32), m.w_base_l1 = tmp1, m.vec_src0 = rq[32], m.out_base_l1 = ldot[M*ns]
        // m.num_strips = n_el, m.num_sub = M, m.k_tiles = nb
        const auto * __restrict__ bs0 = (const float *)m.x_act_addr;
        const auto * __restrict__ t1_base = (const float *)m.w_base_l1;
        const auto * __restrict__ rq = (const float *)m.vec_src0;
        auto * __restrict__ ldot = (float *)m.out_base_l1;
        const uint32_t n_el = m.num_strips;
        const uint32_t M = m.num_sub;
        const uint32_t nb = m.k_tiles;
        uint32_t r0, r1;
        ink_cpu_split5(M, rid, r0, r1);
        for (uint32_t r = r0; r < r1; ++r) {
            const float * __restrict__ t1 = t1_base + r * 32u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
            if (nb == 1u) {
                const float * __restrict__ b0 = bs0 + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) { const float qv = rq[i]; a0 += qv * b0[i]; a1 += qv * t1[i]; }
                ldot[r * 2u + 0u] = a0; ldot[r * 2u + 1u] = a1;
            } else if (nb == 2u) {
                const float * __restrict__ b0 = bs0 + r * 32u, * __restrict__ b1 = bs0 + 2048u + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) { const float qv = rq[i]; a0 += qv * b0[i]; a1 += qv * b1[i]; a2 += qv * t1[i]; }
                ldot[r * 3u + 0u] = a0; ldot[r * 3u + 1u] = a1; ldot[r * 3u + 2u] = a2;
            } else if (nb == 3u) {
                const float * __restrict__ b0 = bs0 + r * 32u, * __restrict__ b1 = bs0 + 2048u + r * 32u, * __restrict__ b2 = bs0 + 4096u + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) { const float qv = rq[i]; a0 += qv * b0[i]; a1 += qv * b1[i]; a2 += qv * b2[i]; a3 += qv * t1[i]; }
                ldot[r * 4u + 0u] = a0; ldot[r * 4u + 1u] = a1; ldot[r * 4u + 2u] = a2; ldot[r * 4u + 3u] = a3;
            } else if (nb == 4u) {
                const float * __restrict__ b0 = bs0 + r * 32u, * __restrict__ b1 = bs0 + 2048u + r * 32u, * __restrict__ b2 = bs0 + 4096u + r * 32u, * __restrict__ b3 = bs0 + 6144u + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) { const float qv = rq[i]; a0 += qv * b0[i]; a1 += qv * b1[i]; a2 += qv * b2[i]; a3 += qv * b3[i]; a4 += qv * t1[i]; }
                ldot[r * 5u + 0u] = a0; ldot[r * 5u + 1u] = a1; ldot[r * 5u + 2u] = a2; ldot[r * 5u + 3u] = a3; ldot[r * 5u + 4u] = a4;
            } else {
                for (uint32_t i = 0u; i < n_el; ++i) a0 += rq[i] * t1[i];
                ldot[r] = a0;
            }
        }
    } else if (mode == INK_CPU_MT_UNORM) {
        // 5-RISC parallel row-wise ops (m.num_rows: 0=ssq(+opt 2nd tensor), 1=scale, 2=msg_interp)
        const uint32_t subop = m.num_rows;
        const uint32_t n_el = m.num_strips;
        const uint32_t M = m.num_sub;
        uint32_t r0, r1;
        ink_cpu_split5(M, rid, r0, r1);
        if (subop == 0u) {
            const auto * __restrict__ in0 = (const float *)m.x_act_addr;
            const auto * __restrict__ in1 = (const float *)m.w_base_l1;
            auto * __restrict__ lssq = (float *)m.out_base_l1;
            for (uint32_t r = r0; r < r1; ++r) {
                const float * __restrict__ p0 = in0 + r * 32u;
                float s0 = 0.0f;
                for (uint32_t i = 0u; i < n_el; ++i) s0 += p0[i] * p0[i];
                lssq[r] = s0;
                if (in1 != nullptr) {
                    const float * __restrict__ p1 = in1 + r * 32u;
                    float s1 = 0.0f;
                    for (uint32_t i = 0u; i < n_el; ++i) s1 += p1[i] * p1[i];
                    lssq[M + r] = s1;
                }
            }
        } else if (subop == 1u) {
            const auto * __restrict__ in0 = (const float *)m.x_act_addr;
            const auto * __restrict__ inv = (const float *)m.w_base_l1;
            auto * __restrict__ out = (float *)m.out_base_l1;
            for (uint32_t r = r0; r < r1; ++r) {
                const float iv = inv[r];
                const float * __restrict__ p0 = in0 + r * 32u;
                float * __restrict__ dst = out + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) dst[i] = p0[i] * iv;
            }
        } else if (subop == 2u) {
            const auto * __restrict__ s0 = (const float *)m.x_act_addr;
            const auto * __restrict__ s1 = (const float *)m.w_base_l1;
            const auto * __restrict__ w0_arr = (const float *)m.vec_src0;
            auto * __restrict__ out = (float *)m.out_base_l1;
            for (uint32_t r = r0; r < r1; ++r) {
                const float w0 = w0_arr[r], w1 = 1.0f - w0;
                const float * __restrict__ p0 = s0 + r * 32u;
                const float * __restrict__ p1 = s1 + r * 32u;
                float * __restrict__ dst = out + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) dst[i] = w0 * p0[i] + w1 * p1[i];
            }
        } else if (subop == 3u) {
            // dst[r][i] += src[r][i] (FP32)
            const auto * __restrict__ src = (const float *)m.x_act_addr;
            auto * __restrict__ dst = (float *)m.out_base_l1;
            for (uint32_t r = r0; r < r1; ++r) {
                const float * __restrict__ s = src + r * 32u;
                float * __restrict__ d = dst + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) d[i] += s[i];
            }
        } else if (subop == 4u) {
            // dst[r][i] = bf16(a[r][i] + b[r][i])
            const auto * __restrict__ a = (const float *)m.x_act_addr;
            const auto * __restrict__ b = (const float *)m.w_base_l1;
            auto * __restrict__ dst = (float *)m.out_base_l1;
            for (uint32_t r = r0; r < r1; ++r) {
                const float * __restrict__ pa = a + r * 32u;
                const float * __restrict__ pb = b + r * 32u;
                float * __restrict__ pd = dst + r * 32u;
                for (uint32_t i = 0u; i < n_el; ++i) pd[i] = ink_bits_f32(ink_f32_to_bf16(pa[i] + pb[i]) << 16);
            }
        } else if (subop == 5u) {
            // 5-RISC parallel X gather across 144 K-tiles (for rg_e=2 MoE gu!)
            const auto * __restrict__ x_src = (const uint32_t *)m.x_act_addr;
            auto * __restrict__ x_dst = (uint32_t *)m.out_base_l1;
            const auto * __restrict__ r_map = (const uint32_t *)m.vec_src0;
            const uint32_t cnt0 = m.num_strips;
            const uint32_t src_tile_u32 = m.w_base_l1;
            const uint32_t dst_tile_u32 = m.k_tiles;
            uint32_t kt0, kt1;
            ink_cpu_split5(INK_DIM_STRIPS, rid, kt0, kt1);
            for (uint32_t kt = kt0; kt < kt1; ++kt) {
                const uint32_t * __restrict__ st_p = x_src + kt * src_tile_u32;
                uint32_t * __restrict__ dt_p = x_dst + kt * dst_tile_u32;
                for (uint32_t j = 0u; j < cnt0; ++j) {
                    const uint32_t * __restrict__ sr = st_p + r_map[j];
                    uint32_t * __restrict__ dr = dt_p + j * 8u;
                    dr[0] = sr[0]; dr[1] = sr[1]; dr[2] = sr[2]; dr[3] = sr[3];
                    dr[4] = sr[4]; dr[5] = sr[5]; dr[6] = sr[6]; dr[7] = sr[7];
                }
            }
        } else if (subop == 6u) {
            // 5-RISC parallel msg_queries dot product: ldot[r*2+0/1] = dot(mqp, ps0[r] / ps1[r])
            const auto * __restrict__ ps0 = (const float *)m.x_act_addr;
            const auto * __restrict__ ps1 = (const float *)m.w_base_l1;
            const auto * __restrict__ mqp = (const float *)m.vec_src0;
            auto * __restrict__ ldot = (float *)m.out_base_l1;
            for (uint32_t r = r0; r < r1; ++r) {
                const float * __restrict__ p0 = ps0 + r * 32u;
                const float * __restrict__ p1 = ps1 + r * 32u;
                float d0 = 0.0f, d1 = 0.0f;
                for (uint32_t i = 0u; i < n_el; ++i) {
                    const float qv = mqp[i];
                    d0 += qv * p0[i];
                    d1 += qv * p1[i];
                }
                ldot[r * 2u + 0u] = d0;
                ldot[r * 2u + 1u] = d1;
            }
        } else if (subop == 7u) {
            // 5-RISC parallel wo output transpose: tmp0[r][s*16+k] = wo[(xp*dsn+s)*strip_f32 + rl*16+k]
            const auto * __restrict__ wo = (const float *)m.x_act_addr;
            auto * __restrict__ tmp0 = (float *)m.out_base_l1;
            const uint32_t dsn = m.num_strips;
            const uint32_t strip_f32 = m.k_tiles;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t xp = (r >= 32u) ? 1u : 0u;
                const uint32_t rl = (r >= 32u) ? (r - 32u) : r;
                float * __restrict__ dst = tmp0 + r * 32u;
                for (uint32_t s = 0u; s < dsn; ++s) {
                    const float * __restrict__ src = wo + (xp * dsn + s) * strip_f32 + rl * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[s * 16u + k] = src[k];
                }
            }
        } else if (subop == 8u) {
            // 5-RISC parallel mt_message_gate Core 0 gx + gm BF16 pack
            const auto * __restrict__ gx = (const float *)m.x_act_addr;
            const auto * __restrict__ gm = (const float *)m.w_base_l1;
            auto * __restrict__ out_base = (uint16_t *)m.out_base_l1;
            const uint32_t R_p = m.num_strips;
            const uint32_t n_xp = (M > 32u) ? 2u : 1u;
            const uint32_t strip_f32 = R_p * 16u;
            const uint32_t g_pass_u16 = 4u * strip_f32;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t xp = (r >= 32u) ? 1u : 0u;
                const uint32_t rl = (r >= 32u) ? (r - 32u) : r;
                uint16_t * __restrict__ out = out_base + xp * g_pass_u16;
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const float * __restrict__ gxt = gx + (t * n_xp + xp) * strip_f32 + rl * 16u;
                    const float * __restrict__ gmt = gm + (t * n_xp + xp) * strip_f32 + rl * 16u;
                    uint16_t * __restrict__ od = out + t * strip_f32 + rl * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) od[k] = uint16_t(ink_f32_to_bf16(gxt[k] + gmt[k]));
                }
            }
            if (rid == 4u) {
                const uint32_t last_xp = n_xp - 1u;
                const uint32_t last_mp = M - last_xp * 32u;
                if (last_mp < R_p) {
                    uint16_t * __restrict__ out = out_base + last_xp * g_pass_u16;
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        for (uint32_t r = last_mp; r < R_p; ++r) {
                            auto *d32 = (uint32_t *)(out + t * strip_f32 + r * 16u);
                            d32[0] = d32[1] = d32[2] = d32[3] = d32[4] = d32[5] = d32[6] = d32[7] = 0u;
                        }
                    }
                }
            }
        } else if (subop == 9u) {
            // 5-RISC strided FP32 sum reduction (for mt_allreduce_sum_f32 when n > 256, up to 1024 floats!)
            // m.x_act_addr = base, m.num_strips = n, m.num_sub = n_slots (15 or 8), m.k_tiles = stride_f32 (1024)
            auto * __restrict__ base = (float *)m.x_act_addr;
            const uint32_t n = m.num_strips;
            const uint32_t n_slots = m.num_sub;
            const uint32_t stride_f32 = m.k_tiles;
            uint32_t i0, i1;
            ink_cpu_split5(n, rid, i0, i1);
            for (uint32_t i = i0; i < i1; ++i) {
                float s = base[i];
                for (uint32_t j = 1u; j < n_slots; ++j) s += base[j * stride_f32 + i];
                base[i] = s;
            }
        } else if (subop == 10u) {
            // 5-RISC parallel MTP plain SwiGLU (g * sigmoid(g) * u -> BF16) for n_xp * csn strips!
            const auto * __restrict__ gu = (const float *)m.x_act_addr;
            auto * __restrict__ dst_base = (uint16_t *)m.out_base_l1;
            const uint32_t csn = m.num_strips;
            const uint32_t M = m.num_sub;
            const uint32_t R_p = m.k_tiles;
            const uint32_t n_xp = m.vec_src0;
            const uint32_t n_gu = csn * 2u;
            const uint32_t strip_f32 = R_p * 16u;
            const uint32_t tot_rows = n_xp * csn * R_p;
            uint32_t r0_t, r1_t;
            ink_cpu_split5(tot_rows, rid, r0_t, r1_t);
            for (uint32_t idx = r0_t; idx < r1_t; ++idx) {
                const uint32_t slot_s = idx / R_p;
                const uint32_t r = idx - slot_s * R_p;
                const uint32_t xp = (csn == 1u) ? slot_s : (slot_s >> 1);
                const uint32_t i = (csn == 1u) ? 0u : (slot_s & 1u);
                const uint32_t g_r = xp * 32u + r;
                uint16_t * __restrict__ dst = dst_base + slot_s * 512u + r * 16u;
                if (g_r < M) {
                    const float * __restrict__ gp = gu + (xp * n_gu + i * 2u + 0u) * strip_f32 + r * 16u;
                    const float * __restrict__ up = gu + (xp * n_gu + i * 2u + 1u) * strip_f32 + r * 16u;
                    for (uint32_t d = 0u; d < 16u; ++d) {
                        const float g = gp[d];
                        dst[d] = uint16_t(ink_f32_to_bf16(g * ink_fast_sigmoidf(g) * up[d]));
                    }
                } else {
                    auto *d32 = (uint32_t *)dst;
                    d32[0] = d32[1] = d32[2] = d32[3] = d32[4] = d32[5] = d32[6] = d32[7] = 0u;
                }
            }
        } else if (subop == 11u) {
            // 5-RISC parallel MTP Base Logits FP32 -> BF16 pack
            const auto * __restrict__ lo = (const float *)m.x_act_addr;
            auto * __restrict__ bf_out = (uint16_t *)m.out_base_l1;
            const uint32_t cnt = m.num_strips;
            const uint32_t D_rows = m.num_sub;
            const uint32_t R_d_p = m.k_tiles;
            const uint32_t stride_u16 = m.vec_src1;
            const uint32_t sf_d = R_d_p * 16u;
            const uint32_t tot = cnt * D_rows;
            uint32_t j0, j1;
            ink_cpu_split5(tot, rid, j0, j1);
            for (uint32_t idx = j0; idx < j1; ++idx) {
                const uint32_t i = idx / D_rows;
                const uint32_t gr = idx - i * D_rows;
                const uint32_t xp = gr >> 5;
                const uint32_t r = gr & 31u;
                const float * __restrict__ rp = lo + (xp * cnt + i) * sf_d + r * 16u;
                auto * __restrict__ d32 = (uint32_t *)(bf_out + i * stride_u16 + gr * 16u);
                for (uint32_t d = 0u; d < 16u; d += 2u) {
                    d32[d >> 1] = ink_f32_to_bf16(rp[d]) | (ink_f32_to_bf16(rp[d + 1u]) << 16);
                }
            }
        } else if (subop == 12u) {
            // 5-RISC parallel MTP Fold Argmax over cnt strips -> per-RISC best[rid][8] (id, val)
            const auto * __restrict__ fo = (const float *)m.x_act_addr;
            const auto * __restrict__ fb = (const float *)m.w_base_l1;
            const auto * __restrict__ bs = (const uint16_t *)m.vec_src0;
            auto * __restrict__ out_b = (uint32_t *)m.out_base_l1 + rid * 16u;
            const uint32_t cnt = m.num_strips;
            const uint32_t U = m.num_sub & 0xFFu;
            const uint32_t steps = (m.num_sub >> 8) & 0xFFu;
            const uint32_t stp = (m.num_sub >> 16) & 0xFFu;
            const uint32_t stride_u16 = m.k_tiles;
            const uint32_t g_strip0 = m.vec_src1;
            float bv[8]; uint32_t bi[8];
            for (uint32_t u = 0u; u < U; ++u) { bi[u] = out_b[u * 2u]; bv[u] = ink_bits_f32(out_b[u * 2u + 1u]); }
            uint32_t i0, i1;
            ink_cpu_split5(cnt, rid, i0, i1);
            for (uint32_t i = i0; i < i1; ++i) {
                const uint32_t tok_base = (g_strip0 + i * 8u) * 16u;
                const float * __restrict__ fbp = fb + i * 16u;
                for (uint32_t u = 0u; u < U; ++u) {
                    const float * __restrict__ fop = fo + i * 128u + u * 16u;
                    const uint16_t * __restrict__ bsp = bs + i * stride_u16 + (u * steps + stp) * 16u;
                    for (uint32_t d = 0u; d < 16u; ++d) {
                        const uint32_t tid = tok_base + d;
                        if (tid < INK_VOCAB_UNPADDED) {
                            const float v = ink_bits_f32(uint32_t(bsp[d]) << 16) + fbp[d] + fop[d];
                            if (v > bv[u]) { bv[u] = v; bi[u] = tid; }
                        }
                    }
                }
            }
            for (uint32_t u = 0u; u < U; ++u) { out_b[u * 2u] = bi[u]; out_b[u * 2u + 1u] = ink_f32_bits(bv[u]); }
        }
    } else if (mode == INK_CPU_MT_ATTN) {
        const uint32_t subop = m.num_rows;
        if (subop == 0u) {
            // 5-RISC parallel run_kv_sconv_proj: 8 outputs (ri in 0..1, t in 0..3)
            const auto * __restrict__ p_buf = (const float *)m.x_act_addr;
            const uint32_t xp0 = m.w_base_l1;
            const uint32_t xp1 = m.vec_src0;
            auto * __restrict__ dst = (float *)m.out_base_l1;
            const uint32_t r0 = m.num_strips;
            const uint32_t M = m.num_sub;
            const uint32_t R_p = m.k_tiles;
            for (uint32_t idx = rid; idx < 8u; idx += 5u) {
                const uint32_t ri = idx >> 2, t = idx & 3u;
                const uint32_t r = r0 + ri;
                if (r >= M) { dst[idx] = 0.0f; continue; }
                const auto * __restrict__ x_bf16 = (const uint16_t *)((r < 32u) ? xp0 : xp1);
                const uint32_t rl = (r < 32u) ? r : (r - 32u);
                const float * __restrict__ wrow = p_buf + t * INK_DIM;
                float acc = 0.0f;
                for (uint32_t kt = 0u; kt < INK_DIM_STRIPS; ++kt) {
                    const auto * __restrict__ xr32 = (const uint32_t *)(x_bf16 + (kt * R_p + rl) * 16u);
                    const float * __restrict__ wr = wrow + kt * 16u;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const uint32_t w = xr32[k];
                        acc += wr[k * 2u] * ink_bits_f32(w << 16) +
                               wr[k * 2u + 1u] * ink_bits_f32(w & 0xFFFF0000u);
                    }
                }
                dst[idx] = acc;
            }
        } else if (subop == 1u) {
            // 3-RISC Q/R L2 clip + optional Q_bf16 pack (rid 0..2 = g, rid 3 = zero pad rows 3..7)
            constexpr float kInvSqrt128_ = 0.08838834764831845f;
            constexpr float kQkL2Clip_   = 22.627416997969522f;
            constexpr float kRelL2Clip_  = 8.0f;
            auto * __restrict__ qp = (float *)m.x_act_addr;
            auto * __restrict__ rp = (float *)m.w_base_l1;
            auto * __restrict__ qx = (uint16_t *)m.out_base_l1;
            const float tau = ink_bits_f32(m.vec_out);
            const uint32_t do_pack = m.k_tiles;
            if (rid < 3u) {
                const uint32_t g = rid;
                float * __restrict__ qh = qp + g * 128u;
                float n2 = 0.0f;
                for (uint32_t d = 0u; d < 128u; ++d) { const float v = qh[d]; n2 += v * v; }
                const float norm = n2 * ink_fast_rsqrt(n2 + 1e-12f);
                float sc = kQkL2Clip_ * ink_fast_rcp(norm + 1e-6f);
                if (sc > 1.0f) sc = 1.0f;
                sc *= tau * kInvSqrt128_;
                if (do_pack) {
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        uint16_t * __restrict__ dst = qx + (kt * 8u + g) * 16u;
                        for (uint32_t d = 0u; d < 16u; ++d) {
                            const float v = qh[kt * 16u + d] * sc;
                            qh[kt * 16u + d] = v;
                            dst[d] = uint16_t(ink_f32_to_bf16(v));
                        }
                    }
                } else {
                    for (uint32_t d = 0u; d < 128u; ++d) qh[d] *= sc;
                }
                float * __restrict__ rh = rp + g * 16u;
                float rn2 = 0.0f;
                for (uint32_t d = 0u; d < 16u; ++d) { const float v = rh[d]; rn2 += v * v; }
                const float rnorm = rn2 * ink_fast_rsqrt(rn2 + 1e-12f);
                float rsc = kRelL2Clip_ * ink_fast_rcp(rnorm + 1e-6f);
                if (rsc > 1.0f) rsc = 1.0f;
                rsc *= tau;
                if (do_pack) {
                    // Append R[g][0..15] as tile kt=8 of kQBf16X so Tensix FPU computes Q@K^T + R@rel_proj^T in ONE pass!
                    uint16_t * __restrict__ rdst = qx + (8u * 8u + g) * 16u;
                    for (uint32_t d = 0u; d < 16u; ++d) {
                        const float v = rh[d] * rsc;
                        rh[d] = v;
                        rdst[d] = uint16_t(ink_f32_to_bf16(v));
                    }
                } else {
                    for (uint32_t d = 0u; d < 16u; ++d) rh[d] *= rsc;
                }
            } else if (rid == 3u && do_pack) {
                for (uint32_t kt = 0u; kt < 9u; ++kt) {
                    for (uint32_t g = 3u; g < 8u; ++g) {
                        auto *d32 = (uint32_t *)(qx + (kt * 8u + g) * 16u);
                        d32[0] = d32[1] = d32[2] = d32[3] = d32[4] = d32[5] = d32[6] = d32[7] = 0u;
                    }
                }
            }
        } else if (subop == 2u) {
            // 5-RISC FA2 <=256-key online softmax + FPU rel_out add + fast BF16 expf + rid=4 V-tail zero!
            const auto * __restrict__ qk_out = (const float *)m.x_act_addr;
            const auto * __restrict__ rel_out = (const float *)m.w_base_l1;
            const uint32_t d_lo = m.vec_src0;
            auto * __restrict__ px = (uint16_t *)m.out_base_l1;
            auto * __restrict__ st = (float *)m.vec_out; // [0..2]=m_loc, [3..5]=l_loc, [6..8]=alpha_blk
            const uint32_t cnt = m.num_strips & 0xFFFFu;
            const uint32_t ci_start = m.num_strips >> 16;
            const uint32_t ci_end = ci_start + cnt;
            const uint32_t ns_k = (ci_end + 15u) >> 4;
            if (rid < 3u) {
                const uint32_t g = rid;
                const uint32_t pos = m.num_sub;
                const uint32_t t = m.k_tiles;
                float sc[256];
                float mb_v = -1e30f;
                if (rel_out != nullptr) {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const uint32_t ci = ci_start + j;
                        float s = qk_out[(ci >> 4) * 128u + g * 16u + (ci & 15u)];
                        const uint32_t dist = pos - (t + j);
                        if (dist < INK_REL_EXTENT) {
                            const uint32_t ro = dist - d_lo;
                            s += rel_out[(ro >> 4) * 128u + g * 16u + (ro & 15u)];
                        }
                        sc[j] = s;
                        if (s > mb_v) mb_v = s;
                    }
                } else {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const uint32_t ci = ci_start + j;
                        const float s = qk_out[(ci >> 4) * 128u + g * 16u + (ci & 15u)];
                        sc[j] = s;
                        if (s > mb_v) mb_v = s;
                    }
                }
                const float m_old = st[g];
                const float m_new = (mb_v > m_old) ? mb_v : m_old;
                const float a_v = ink_fast_expf(m_old - m_new);
                st[6u + g] = a_v;
                for (uint32_t ci = 0u; ci < ci_start; ++ci) {
                    px[((ci >> 4) * 8u + g) * 16u + (ci & 15u)] = 0u;
                }
                float l_blk = 0.0f;
                if (ci_start == 0u) {
                    for (uint32_t sk = 0u; sk < ns_k; ++sk) {
                        uint16_t * __restrict__ dst = px + (sk * 8u + g) * 16u;
                        const uint32_t j0 = sk * 16u;
                        const uint32_t kc = (cnt - j0 < 16u) ? (cnt - j0) : 16u;
                        for (uint32_t k = 0u; k < kc; ++k) {
                            const float dx = sc[j0 + k] - m_new;
                            if (dx < -16.0f) {
                                dst[k] = 0u;
                            } else {
                                const float w = ink_fast_expf_neg_bf16(dx);
                                l_blk += w;
                                dst[k] = uint16_t(ink_f32_to_bf16(w));
                            }
                        }
                        for (uint32_t k = kc; k < 16u; ++k) ((volatile uint16_t *)dst)[k] = 0u;
                    }
                } else {
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const uint32_t ci = ci_start + j;
                        const float dx = sc[j] - m_new;
                        if (dx < -16.0f) {
                            px[((ci >> 4) * 8u + g) * 16u + (ci & 15u)] = 0u;
                        } else {
                            const float w = ink_fast_expf_neg_bf16(dx);
                            l_blk += w;
                            px[((ci >> 4) * 8u + g) * 16u + (ci & 15u)] = uint16_t(ink_f32_to_bf16(w));
                        }
                    }
                    for (uint32_t ci = ci_end; ci < ns_k * 16u; ++ci) {
                        px[((ci >> 4) * 8u + g) * 16u + (ci & 15u)] = 0u;
                    }
                }
                st[3u + g] = st[3u + g] * a_v + l_blk;
                st[g] = m_new;
            } else if (rid == 3u) {
                for (uint32_t sk = 0u; sk < ns_k; ++sk) {
                    for (uint32_t g = 3u; g < 8u; ++g) {
                        auto *d32 = (uint32_t *)(px + (sk * 8u + g) * 16u);
                        d32[0] = d32[1] = d32[2] = d32[3] = d32[4] = d32[5] = d32[6] = d32[7] = 0u;
                    }
                }
            } else if (rid == 4u) {
                ink_zero_v_tail(m.vec_src1, ci_start, ci_end, ns_k);
            }
        } else if (subop == 3u) {
            // 5-RISC FA2 o_loc rescale + accumulate across all 24 (g, ds) blocks (4-5 blocks/RISC!)
            const auto * __restrict__ pv_out = (const float *)m.x_act_addr;
            const auto * __restrict__ st = (const float *)m.w_base_l1;
            auto * __restrict__ o_loc = (float *)m.out_base_l1;
            const uint32_t a_bcast = m.k_tiles; // 0 -> st[6+g], non-zero -> st[g*16] (SFPU alpha_bcast)
            uint32_t b0, b1;
            ink_cpu_split5(24u, rid, b0, b1);
            for (uint32_t blk = b0; blk < b1; ++blk) {
                const uint32_t g = blk >> 3, ds = blk & 7u;
                const float a_v = a_bcast ? st[g * 16u] : st[6u + g];
                const float * __restrict__ pvp = pv_out + ds * 128u + g * 16u;
                float * __restrict__ od = o_loc + g * 128u + ds * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) od[d] = od[d] * a_v + pvp[d];
            }
        } else if (subop == 5u) {
            ink_fa2_sfpu_prep(m, rid);
        } else if (subop == 4u) {
            // 5-RISC o_bf16 = o_loc * inv_l * sigmoid(gate) across 384 elements
            const auto * __restrict__ o_loc = (const float *)m.x_act_addr;
            const auto * __restrict__ gp = (const float *)m.w_base_l1;
            const auto * __restrict__ st = (const float *)m.vec_src0;
            auto * __restrict__ o_bf16 = (uint16_t *)m.out_base_l1;
            float inv_l[3] = {ink_fast_rcp(st[3]), ink_fast_rcp(st[4]), ink_fast_rcp(st[5])};
            uint32_t i0, i1;
            ink_cpu_split5(384u, rid, i0, i1);
            for (uint32_t i = i0; i < i1; ++i) {
                const uint32_t g = i >> 7;
                o_bf16[i] = uint16_t(ink_f32_to_bf16(o_loc[i] * inv_l[g] * ink_fast_sigmoidf(gp[i])));
            }
        } else if (subop == 7u) {
            // 2-way parallel K (rid=0) || V (rid=1) 4-tap conv + L2Clip(K) / RMSNorm(V) -> kv_bf16!
            if (rid < 2u) {
                const bool is_v = (rid == 1u);
                const auto * __restrict__ taps = (const float *)(m.x_act_addr + (is_v ? 2048u : 0u));
                auto * __restrict__ hist = (float *)(m.w_base_l1 + (is_v ? 1536u : 0u));
                const auto * __restrict__ d_all = (const float *)(m.vec_src0 + (is_v ? 1024u : 0u));
                auto * __restrict__ xp = (float *)(m.vec_src1 + (is_v ? 512u : 0u));
                auto * __restrict__ kv_out = (uint16_t *)(m.out_base_l1 + (is_v ? 256u : 0u));
                const uint32_t r = m.num_strips;
                const bool is_full = (m.num_sub != 0u);
                float * __restrict__ h0 = hist, * __restrict__ h1 = hist + 128u, * __restrict__ h2 = hist + 256u;
                const float d0 = is_full ? d_all[r * 4u + 0u] : 0.f, d1 = is_full ? d_all[r * 4u + 1u] : 0.f;
                const float d2 = is_full ? d_all[r * 4u + 2u] : 0.f, d3 = is_full ? d_all[r * 4u + 3u] : 0.f;
                float n2 = 0.0f;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    const float x0 = ink_bits_f32(ink_f32_to_bf16(xp[d]) << 16);
                    const float y = (taps[d] + d0) * x0 + (taps[128u + d] + d1) * h0[d] +
                                    (taps[256u + d] + d2) * h1[d] + (taps[384u + d] + d3) * h2[d];
                    h2[d] = h1[d]; h1[d] = h0[d]; h0[d] = x0;
                    xp[d] = y; n2 += y * y;
                }
                float sc;
                if (!is_v) {
                    constexpr float kQkL2Clip_ = 22.627416997969522f;
                    const float knorm = n2 * ink_fast_rsqrt(n2 + 1e-12f);
                    sc = kQkL2Clip_ * ink_fast_rcp(knorm + 1e-6f);
                    if (sc > 1.0f) sc = 1.0f;
                } else {
                    sc = ink_fast_rsqrt(n2 * (1.0f / 128.0f) + 1e-6f);
                }
                for (uint32_t d = 0u; d < 128u; ++d) kv_out[d] = uint16_t(ink_f32_to_bf16(xp[d] * sc));
            }
        } else if (subop == 8u) {
            // 3-RISC online-softmax partial merge for per-bank KV-split leftover rows (rid 0..2 = g)
            // m.x_act_addr = INK_REDUCE_BUF_ADDR (partials stride 1600 B: {m[3], l[3], pad[2], o[384]})
            // m.w_base_l1 = fa_st (m[3], l[3]), m.out_base_l1 = o_loc[384], m.num_strips = n_workers (lcnt - 1)
            if (rid < 3u) {
                const uint32_t g = rid;
                auto * __restrict__ st = (float *)m.w_base_l1;
                auto * __restrict__ og = (float *)m.out_base_l1 + g * 128u;
                const uint32_t nw = m.num_strips;
                float mg = st[g], lg = st[3u + g];
                for (uint32_t wi = 0u; wi < nw; ++wi) {
                    const auto * __restrict__ p = (const float *)(m.x_act_addr + wi * 1600u);
                    const float mp = p[g], lp = p[3u + g];
                    if (lp <= 0.0f) continue;
                    const float * __restrict__ op = p + 8u + g * 128u;
                    const float mn = (mp > mg) ? mp : mg;
                    const float a0 = ink_fast_expf(mg - mn);
                    const float a1 = ink_fast_expf(mp - mn);
                    for (uint32_t d = 0u; d < 128u; ++d) og[d] = og[d] * a0 + op[d] * a1;
                    lg = lg * a0 + lp * a1;
                    mg = mn;
                }
                st[g] = mg; st[3u + g] = lg;
            }
        }
    }
    FENCE();
}

} // namespace
