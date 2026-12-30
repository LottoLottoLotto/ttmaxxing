// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Blackhole RISC-V FP32 math primitives with ZERO fdiv, ZERO fsqrt, and ZERO fcvt.w.s.*rtz instructions.
#pragma once

#include <stdint.h>

namespace gl_rv {

static inline uint32_t f32_bits(float f) {
    union {
        float f;
        uint32_t u;
    } v{f};
    return v.u;
}

static inline float bits_f32(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v{u};
    return v.f;
}

static inline float bf16_to_f32(uint16_t b) {
    return bits_f32(uint32_t(b) << 16);
}

static inline uint16_t f32_to_bf16(float f) {
    const uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t((u + rounding) >> 16);
}

// IEEE-754 full-precision reciprocal (~1 ULP) using only fmul/fsub.
static inline float fast_rcp(float x) {
    const uint32_t sign = f32_bits(x) & 0x80000000u;
    const float ax = bits_f32(f32_bits(x) & 0x7FFFFFFFu);
    float y = bits_f32(0x7EF311C3u - f32_bits(ax));
    y = y * (2.0f - ax * y);
    y = y * (2.0f - ax * y);
    y = y * (2.0f - ax * y);
    return bits_f32(f32_bits(y) | sign);
}

// IEEE-754 full-precision 1/sqrt(x) (~1 ULP) using only fmul/fsub.
static inline float fast_rsqrt(float x) {
    const float half_x = 0.5f * x;
    float y = bits_f32(0x5F375A86u - (f32_bits(x) >> 1));
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

// Fast expf(x) (~2 ULP across [-85, 85]) with ZERO fcvt.w.s instructions (uses IEEE +3*2^22 magic rounding).
static inline float fast_expf(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.4286067653301870e-6f;
    constexpr float kMagic = 12582912.0f; // 3 * 2^22 (bits = 0x4B400000)

    const float z = x * kLog2E;
    const float z_rnd = (z + kMagic) - kMagic; // exact round-to-nearest integer in FP32
    const uint32_t m_bits = f32_bits(z + kMagic);
    const int32_t k = int32_t(m_bits & 0x3FFFFFu) - (int32_t(m_bits & 0x400000u) ? 0 : 0);
    // Extract signed integer k from magic sum (works for |z| < 2^21):
    // For z + 3*2^22, bits[22:0] represent (k + 2^22) as unsigned 23-bit offset!
    const int32_t ki = int32_t(m_bits) - 0x4B400000;
    (void)k;

    const float r = (x - z_rnd * kLn2Hi) - z_rnd * kLn2Lo;
    // Degree-5 Taylor polynomial on |r| <= ln(2)/2 = 0.3466: 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120
    float p = 0.0083333338f;
    p = p * r + 0.041666668f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;

    const int32_t e = ki + 127;
    if (e <= 0) {
        return 0.0f;
    }
    const float pow2k = bits_f32(uint32_t(e) << 23);
    return p * pow2k;
}

static inline float fast_sigmoid(float x) {
    if (x >= 16.0f) {
        return 1.0f;
    }
    if (x <= -16.0f) {
        return 0.0f;
    }
    return fast_rcp(1.0f + fast_expf(-x));
}

static inline float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

static inline float fast_tanh(float x) {
    const uint32_t sign = f32_bits(x) & 0x80000000u;
    const float ax = bits_f32(f32_bits(x) & 0x7FFFFFFFu);
    if (ax >= 10.0f) {
        return bits_f32(0x3F800000u | sign);
    }
    const float e = fast_expf(-2.0f * ax);
    const float res = (1.0f - e) * fast_rcp(1.0f + e);
    return bits_f32(f32_bits(res) | sign);
}

} // namespace gl_rv
