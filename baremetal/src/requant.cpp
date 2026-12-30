// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "requant.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace {

constexpr size_t tile_dim = 16;
constexpr size_t bf16_tile_bytes = 512;
constexpr size_t bfp_section = 16;

} // namespace

uint16_t fp32_to_bf16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t lsb = (bits >> 16) & 1;
    bits += 0x7FFF + lsb;
    return uint16_t(bits >> 16);
}

uint8_t pack_bfp_value(float value, uint8_t exponent, uint32_t magnitude_bits) {
    const uint32_t sign = std::signbit(value) ? 1u : 0u;
    const uint32_t max_magnitude = (1u << magnitude_bits) - 1u;
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - int(magnitude_bits - 1));
    uint32_t magnitude = uint32_t(std::floor(std::fabs(value) / scale + 0.5f));

    if (!magnitude) {
        return 0;
    }
    magnitude = std::min(magnitude, max_magnitude);
    return uint8_t(magnitude | (sign << magnitude_bits));
}

uint8_t pack_bfp4_value(float value, uint8_t exponent) {
    return pack_bfp_value(value, exponent, 3);
}

uint8_t pack_bfp8_value(float value, uint8_t exponent) {
    return pack_bfp_value(value, exponent, 7);
}

namespace {

double bfp_section_error(const float *values, uint8_t exponent, uint32_t magnitude_bits) {
    double error = 0.0;
    const uint32_t max_magnitude = (1u << magnitude_bits) - 1u;
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - int(magnitude_bits - 1));

    for (size_t i = 0; i < bfp_section; ++i) {
        uint32_t magnitude = uint32_t(std::floor(std::fabs(values[i]) / scale + 0.5f));
        magnitude = std::min(magnitude, max_magnitude);
        const float unpacked = std::signbit(values[i]) ? -scale * float(magnitude) : scale * float(magnitude);
        const double delta = double(unpacked) - double(values[i]);
        error += delta * delta;
    }
    return error;
}

uint8_t choose_bfp_exponent(const float *values, uint32_t magnitude_bits) {
    uint8_t max_exp = 0;
    for (size_t i = 0; i < bfp_section; ++i) {
        const float value = values[i];
        if (value == 0.0f) {
            continue;
        }
        const uint32_t raw = std::bit_cast<uint32_t>(std::fabs(value));
        max_exp = std::max(max_exp, uint8_t((raw >> 23) & 255));
    }
    if (max_exp <= 1) {
        return max_exp;
    }

    const double max_error = bfp_section_error(values, max_exp, magnitude_bits);
    const double smaller_error = bfp_section_error(values, uint8_t(max_exp - 1), magnitude_bits);
    if (smaller_error < max_error) {
        return uint8_t(max_exp - 1);
    }
    return max_exp;
}

} // namespace

void pack_bfp4_section(const float *values, uint8_t *exponent, uint8_t *bfp4_data) {
    *exponent = choose_bfp_exponent(values, 3);
    for (size_t i = 0; i < bfp_section; ++i) {
        const uint8_t packed4 = pack_bfp4_value(values[i], *exponent);
        if ((i & 1) == 0) {
            bfp4_data[i / 2] = packed4;
        } else {
            bfp4_data[i / 2] |= uint8_t(packed4 << 4);
        }
    }
}

void pack_bfp8_section(const float *values, uint8_t *exponent, uint8_t *bfp8_data) {
    *exponent = choose_bfp_exponent(values, 7);
    for (size_t i = 0; i < bfp_section; ++i) {
        bfp8_data[i] = pack_bfp8_value(values[i], *exponent);
    }
}

void pack_bf16_tensix_rows(const uint16_t *rows, size_t columns, uint8_t *tiles) {
    for (size_t k = 0; k < columns / tile_dim; ++k) {
        uint16_t *tile = (uint16_t *)(tiles + k * bf16_tile_bytes);
        for (size_t i = 0; i < tile_dim; ++i) {
            uint16_t *dst = tile + (i / 2) * 32 + (i & 1) * tile_dim;
            for (size_t row = 0; row < tile_dim; ++row) {
                dst[row] = rows[row * columns + k * tile_dim + i];
            }
        }
    }
}

void pack_bfp8_strip_rows(const float *rows, uint8_t *strip) {
    uint8_t *exponents = strip;
    uint8_t *data = strip + requant_bfp8_strip_exponent_bytes;
    for (size_t column = 0; column < requant_bfp8_strip_columns; column += tile_dim) {
        for (size_t row = 0; row < tile_dim; ++row) {
            pack_bfp8_section(rows + row * requant_bfp8_strip_columns + column, exponents + column + row,
                              data + column * tile_dim + row * tile_dim);
        }
    }
}
