// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Copies rows of one FP32 tile row [1, 1, <=32, D] to other rows of another one. BRISC only. Each core copies the same
// (source row, target row) pairs for its own share of the columns. Rows that are no target keep what they hold.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kTile = 4096, kFaceRow = 64, kNextFace = 1024, kMaxPairs = 16, kMaxTiles = 16;

// Byte offset of the left half of row r in a tile; the right half is one face further.
inline uint32_t row_offset(uint32_t r) { return (r & 16u) * 128u + (r & 15u) * kFaceRow; }
}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);  // tile column
    const uint32_t raw_tiles = get_arg_val<uint32_t>(3);
    const uint32_t raw_pairs = get_arg_val<uint32_t>(4);
    const uint32_t tiles = raw_tiles <= kMaxTiles ? raw_tiles : kMaxTiles;
    const uint32_t pairs = raw_pairs <= kMaxPairs ? raw_pairs : kMaxPairs;

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr, kTile);
    const auto dst = TensorAccessor(dst_args, dst_addr, kTile);

    cb_reserve_back(0, 1);
    const uint32_t l1 = get_write_ptr(0);
    for (uint32_t i = 0; i < pairs; ++i) {
        const uint32_t from = row_offset(get_arg_val<uint32_t>(5 + 2 * i) & 31u);
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint64_t tile = src.get_noc_addr(first + t) + from;
            const uint32_t to = l1 + (i * kMaxTiles + t) * 2 * kFaceRow;
            noc_async_read(tile, to, kFaceRow);
            noc_async_read(tile + kNextFace, to + kFaceRow, kFaceRow);
        }
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < pairs; ++i) {
        const uint32_t to = row_offset(get_arg_val<uint32_t>(6 + 2 * i) & 31u);
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint64_t tile = dst.get_noc_addr(first + t) + to;
            const uint32_t from = l1 + (i * kMaxTiles + t) * 2 * kFaceRow;
            noc_async_write(from, tile, kFaceRow);
            noc_async_write(from + kFaceRow, tile + kNextFace, kFaceRow);
        }
    }
    noc_async_write_barrier();
}
