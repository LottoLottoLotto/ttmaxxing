// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Appends one row per user, or several of one user, to a paged BF16 cache. BRISC only; each core serves one cache.
// Row b of the source tile row goes to position pos[b] of the cache, through block page_table[b][pos[b] / 64]. The cache holds
// tiles, or rows of numbers in which every row is one page.
//
// Only the 32-byte pieces that change are written. Nothing is read back, so rows that share a tile, or are written by
// other cores at the same time, cannot overwrite each other. 32-byte writes at 32-byte offsets meet Blackhole's 16-byte
// DRAM write alignment. Rows with pos < 0 and blocks outside first_block..num_blocks-1 are skipped: in a
// shared pool block 0 is the padding block, in the cache of a server with one slot it holds the first rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kMaxRows = 32, kMaxWidth = 8;  // width in tiles
constexpr uint32_t kTile = 2048, kFaceRow = 32, kNextFace = 512, kChunk = 64;
constexpr uint32_t kBlocksAt = 128, kTilesAt = kBlocksAt + kMaxRows * kChunk;  // L1 layout: positions, table, tiles

// Byte offset of the left half of row r in a tile; the right half is one face further.
inline uint32_t row_offset(uint32_t r) { return (r & 16u) * 64u + (r & 15u) * kFaceRow; }
}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t table_addr = get_arg_val<uint32_t>(3);
    const uint32_t raw_width = get_arg_val<uint32_t>(4);
    const uint32_t raw_rows = get_arg_val<uint32_t>(5);
    const uint32_t table_width = get_arg_val<uint32_t>(6);  // blocks per user
    const uint32_t num_blocks = get_arg_val<uint32_t>(7);
    const uint32_t first_block = get_arg_val<uint32_t>(8);
    const bool to_rows = get_arg_val<uint32_t>(9) != 0;
    const uint32_t width = raw_width <= kMaxWidth ? raw_width : kMaxWidth;
    const uint32_t rows = raw_rows <= kMaxRows ? raw_rows : kMaxRows;

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto pos_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr, kTile);
    const auto dst = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), dst_addr, to_rows ? raw_width * 2 * kFaceRow : kTile);
    const auto pos_page = TensorAccessor(pos_args, pos_addr, raw_rows * 4);
    const auto table = TensorAccessor(table_args, table_addr, table_width * 4);

    cb_reserve_back(0, 1);
    const uint32_t l1 = get_write_ptr(0);
    noc_async_read(pos_page.get_noc_addr(0), l1, rows * 4);
    for (uint32_t w = 0; w < width; ++w) {
        noc_async_read(src.get_noc_addr(w), l1 + kTilesAt + w * kTile, kTile);
    }
    noc_async_read_barrier();
    const auto* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(l1);

    const auto active = [&](uint32_t b) { return pos[b] >= 0 && (static_cast<uint32_t>(pos[b]) >> 6) < table_width; };
    for (uint32_t b = 0; b < rows; ++b) {
        if (!active(b)) continue;
        const uint32_t entry = (static_cast<uint32_t>(pos[b]) >> 6) * 4;  // read the aligned 64 bytes around it
        noc_async_read(table.get_noc_addr(b) + (entry & ~(kChunk - 1)), l1 + kBlocksAt + b * kChunk, kChunk);
    }
    noc_async_read_barrier();

    for (uint32_t b = 0; b < rows; ++b) {
        if (!active(b)) continue;
        const uint32_t p = static_cast<uint32_t>(pos[b]);
        const uint32_t block =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + kBlocksAt + b * kChunk)[(p >> 6) & 15u];
        if (block < first_block || block >= num_blocks) continue;
        if (to_rows) {
            const uint64_t out = get_noc_addr(block * 64 + (p & 63u), dst);
            for (uint32_t w = 0; w < width; ++w) {
                const uint32_t left = l1 + kTilesAt + row_offset(b) + w * kTile;
                noc_async_write(left, out + w * 2 * kFaceRow, kFaceRow);
                noc_async_write(left + kNextFace, out + (w * 2 + 1) * kFaceRow, kFaceRow);
            }
            continue;
        }
        const uint32_t tile = (block * 2 + ((p >> 5) & 1u)) * width;  // a block is two tile rows
        const uint32_t from = l1 + kTilesAt + row_offset(b), to = row_offset(p & 31u);
        for (uint32_t w = 0; w < width; ++w) {
            const uint64_t out = get_noc_addr(tile + w, dst) + to;
            noc_async_write(from + w * kTile, out, kFaceRow);
            noc_async_write(from + w * kTile + kNextFace, out + kNextFace, kFaceRow);
        }
    }
    noc_async_write_barrier();
}
