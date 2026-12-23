// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// 1 / sqrt(x) in FP32 with integer instructions: the bits of `1.0f / sqrtf(x)`, where both steps round to nearest even.
// About 60 instructions; the soft-float routines take about 500 on a baby RISC-V. x must be positive and normal.
// Nothing from tt-metal is used here, so that the host can check every mantissa (tests/test_fast_norms_cpu.py).
#pragma once

#include <cstdint>

namespace nemochonk {

inline uint32_t mul_high(uint32_t a, uint32_t b) { return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32); }

inline uint32_t inv_sqrt_bits(uint32_t x) {
    // 2^30 / sqrt(v) in the middle of [i / 8, (i + 1) / 8), for v from 1 to 4
    static constexpr uint32_t kStart[24] = {
        1041682578, 985333074, 937238702, 895562589, 858993459, 826566842,
        797555404, 771398898, 747657839, 725981977, 706088274, 687745184,
        670761200, 654976372, 640255922, 626485368, 613566757, 601415717,
        589959130, 579133272, 568882316, 559157115, 549914212, 541115017};
    const int32_t exponent = static_cast<int32_t>(x >> 23) - 127;
    const uint32_t m = ((x & 0x7FFFFFu) | 0x800000u) << (exponent & 1);  // v * 2^23
    const int32_t half = exponent >> 1;

    // y = 2^30 / sqrt(v), by Newton's method
    const uint32_t v = m << 7;
    uint32_t y = kStart[(m >> 20) - 8];
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t v_y_y = mul_high(v, mul_high(y, y));                // * 2^26
        y = mul_high(y, ((3u << 26) - v_y_y) << 4) << 1;
    }

    // r = sqrt(v) * 2^23, rounded. The exact remainder m * 2^23 - r * r is small, so its low 32 bits are all of it.
    uint32_t r = mul_high(v, y) >> 5;
    int32_t rest = static_cast<int32_t>((m << 23) - r * r);
    while (rest < 0) {
        --r;
        rest += static_cast<int32_t>(2 * r + 1);
    }
    while (rest > static_cast<int32_t>(2 * r)) {
        rest -= static_cast<int32_t>(2 * r + 1);
        ++r;
    }
    r += rest > static_cast<int32_t>(r);

    // q = 2^47 / r, rounded; a tie is impossible, as an odd number would have to divide a power of two
    uint32_t q = y >> 6;
    rest = static_cast<int32_t>(0u - q * r);
    while (rest < 0) {
        --q;
        rest += static_cast<int32_t>(r);
    }
    while (rest >= static_cast<int32_t>(r)) {
        ++q;
        rest -= static_cast<int32_t>(r);
    }
    q += 2 * rest > static_cast<int32_t>(r);
    return (static_cast<uint32_t>(126 - half) << 23) + (q - 0x800000u);  // q = 2^24 carries into the exponent
}

}  // namespace nemochonk
