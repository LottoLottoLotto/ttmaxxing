// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Copies pieces of one or two tile rows of BF16 tensors in DRAM to other places, and changes their layout if source and target
// differ: tiles, or rows of numbers in which every row is one page. Either tensor may be wider than the pieces. BRISC only.
// Each core copies its own list of (source piece, target piece) pairs. The layouts, too, are runtime arguments, so one program
// serves every block table and every kind of tensor.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kTile = 2048, kMaxWidth = 8;  // width in tiles
constexpr uint32_t kRow = 64;                    // bytes of one row of numbers in a tile's width
constexpr uint32_t kMaxBytes = 2 * kMaxWidth * kTile;

struct Side {
    uint32_t address, width, col;  // width of the tensor and first column, in tiles
    bool rows;                     // rows of numbers
};

/// One transfer for every tile or row of piece `piece` of `side`: `move(address in DRAM, offset in L1, bytes)`.
template <typename Move>
inline void each_page(const Side& side, uint32_t piece, uint32_t height, uint32_t width, Move&& move) {
    const auto pages = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), side.address, side.rows ? side.width * kRow : kTile);
    if (side.rows) {
        for (uint32_t r = 0; r < height * 32; ++r) {
            move(get_noc_addr(piece * height * 32 + r, pages) + side.col * kRow, r * width * kRow, width * kRow);
        }
    } else {
        for (uint32_t t = 0; t < height * width; ++t) {
            move(get_noc_addr((piece * height + t / width) * side.width + side.col + t % width, pages), t * kTile, kTile);
        }
    }
}

/// The same numbers in the other layout.
inline void change_layout(uint32_t from, uint32_t to, uint32_t height, uint32_t width, bool to_rows) {
    for (uint32_t r = 0; r < height * 32; ++r) {
        const uint32_t in_tile = (r & 15u) * 32 + (r & 16u) * 64;
        for (uint32_t half = 0; half < 2 * width; ++half) {  // 16 numbers
            const uint32_t in_tiles = ((r >> 5) * width + half / 2) * kTile + (half & 1u) * 512 + in_tile;
            const uint32_t in_rows = (r * width * 2 + half) * 32;
            const auto* a = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(from + (to_rows ? in_tiles : in_rows));
            auto* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to + (to_rows ? in_rows : in_tiles));
            const uint32_t n0 = a[0], n1 = a[1], n2 = a[2], n3 = a[3], n4 = a[4], n5 = a[5], n6 = a[6], n7 = a[7];
            b[0] = n0, b[1] = n1, b[2] = n2, b[3] = n3, b[4] = n4, b[5] = n5, b[6] = n6, b[7] = n7;
        }
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kMaxPairs = get_compile_time_arg_val(0);  // the runtime arguments have room for this many
    const uint32_t layouts = get_arg_val<uint32_t>(7);           // bit 0: the source, bit 1: the target is rows of numbers
    const Side src{get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), (layouts & 1u) != 0};
    const Side dst{get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), (layouts & 2u) != 0};
    const uint32_t raw_width = get_arg_val<uint32_t>(2), raw_height = get_arg_val<uint32_t>(8), raw_pairs = get_arg_val<uint32_t>(9);
    const uint32_t width = raw_width <= kMaxWidth ? raw_width : kMaxWidth;
    const uint32_t height = raw_height <= 2 ? raw_height : 2;  // of a piece, in tile rows
    const uint32_t pairs = raw_pairs <= kMaxPairs ? raw_pairs : kMaxPairs;

    cb_reserve_back(0, 1);
    const uint32_t in = get_write_ptr(0), out = src.rows == dst.rows ? in : in + kMaxBytes;
    for (uint32_t i = 0; i < pairs; ++i) {
        each_page(src, get_arg_val<uint32_t>(10 + 2 * i), height, width,
                  [&](uint64_t dram, uint32_t at, uint32_t bytes) { noc_async_read(dram, in + at, bytes); });
        noc_async_read_barrier();
        if (out != in) change_layout(in, out, height, width, dst.rows);
        each_page(dst, get_arg_val<uint32_t>(11 + 2 * i), height, width,
                  [&](uint64_t dram, uint32_t at, uint32_t bytes) { noc_async_write(out + at, dram, bytes); });
        noc_async_write_barrier();
    }
}
