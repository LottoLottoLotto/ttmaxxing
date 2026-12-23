// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Copies 64-row blocks (two tile rows) of a BF16 tensor to other blocks. Either tensor may be wider than the blocks. BRISC
// only.
// Each core copies its own list of (source block, target block) pairs, so one program serves every block table.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kTile = 2048, kMaxWidth = 8;  // width in tiles
}  // namespace

void kernel_main() {
    constexpr uint32_t kMaxPairs = get_compile_time_arg_val(0);  // the runtime arguments have room for this many
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t raw_width = get_arg_val<uint32_t>(2);
    const uint32_t src_width = get_arg_val<uint32_t>(3);
    const uint32_t src_col = get_arg_val<uint32_t>(4);
    const uint32_t dst_width = get_arg_val<uint32_t>(5);
    const uint32_t dst_col = get_arg_val<uint32_t>(6);
    const uint32_t raw_pairs = get_arg_val<uint32_t>(7);
    const uint32_t width = raw_width <= kMaxWidth ? raw_width : kMaxWidth;
    const uint32_t pairs = raw_pairs <= kMaxPairs ? raw_pairs : kMaxPairs;

    constexpr auto src_args = TensorAccessorArgs<1>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr, kTile);
    const auto dst = TensorAccessor(dst_args, dst_addr, kTile);

    cb_reserve_back(0, 1);
    const uint32_t l1 = get_write_ptr(0);
    for (uint32_t i = 0; i < pairs; ++i) {
        const uint32_t from = get_arg_val<uint32_t>(8 + 2 * i) * 2;  // first tile row of the block
        const uint32_t to = get_arg_val<uint32_t>(9 + 2 * i) * 2;
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t w = 0; w < width; ++w) {
                noc_async_read(src.get_noc_addr((from + r) * src_width + src_col + w), l1 + (r * width + w) * kTile, kTile);
            }
        }
        noc_async_read_barrier();
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t w = 0; w < width; ++w) {
                noc_async_write(l1 + (r * width + w) * kTile, dst.get_noc_addr((to + r) * dst_width + dst_col + w), kTile);
            }
        }
        noc_async_write_barrier();
    }
}
