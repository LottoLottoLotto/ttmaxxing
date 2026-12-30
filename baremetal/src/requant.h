// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

constexpr size_t requant_bfp4_strip_columns = 2880;
constexpr size_t requant_bfp4_strip_rows = 16;
constexpr size_t requant_bfp4_strip_exponent_bytes = requant_bfp4_strip_columns;
constexpr size_t requant_bfp4_strip_data_bytes = requant_bfp4_strip_columns * requant_bfp4_strip_rows / 2;
constexpr size_t requant_bfp4_strip_bytes = requant_bfp4_strip_exponent_bytes + requant_bfp4_strip_data_bytes;
// BFP8 strips transpose each 16x16 tile: exponents[k_tile * 16 + row], data[k_tile * 256 + row * 16 + column].
constexpr size_t requant_bfp8_strip_columns = 2880;
constexpr size_t requant_bfp8_strip_rows = 16;
constexpr size_t requant_bfp8_strip_exponent_bytes = requant_bfp8_strip_columns;
constexpr size_t requant_bfp8_strip_data_bytes = requant_bfp8_strip_columns * requant_bfp8_strip_rows;
constexpr size_t requant_bfp8_strip_bytes = requant_bfp8_strip_exponent_bytes + requant_bfp8_strip_data_bytes;

uint16_t fp32_to_bf16(float value);
uint8_t pack_bfp4_value(float value, uint8_t exponent);
uint8_t pack_bfp8_value(float value, uint8_t exponent);
void pack_bfp4_section(const float *values, uint8_t *exponent, uint8_t *bfp4_data);
void pack_bfp8_section(const float *values, uint8_t *exponent, uint8_t *bfp8_data);
// 16 BF16 rows of `columns` values, row-major, into k-tiles of the Tensix BF16 matvec layout.
void pack_bf16_tensix_rows(const uint16_t *rows, size_t columns, uint8_t *tiles);
// 16 rows of requant_bfp8_strip_columns values, row-major, into one BFP8 strip.
void pack_bfp8_strip_rows(const float *rows, uint8_t *strip);
