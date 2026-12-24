// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Copies a window of tiles of one interleaved DRAM tensor into another one: `width` tiles of each source row of
// `src_width`, counted from tile `src_first`, to the tiles from `dst_first` on without gaps. BRISC only.
//
// Every core copies the tiles begin..end of the window, which can be none. All arguments are runtime arguments and the
// caller always launches the same cores, so one program serves every window.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t begin = get_arg_val<uint32_t>(2);
    const uint32_t end = get_arg_val<uint32_t>(3);
    const uint32_t dst_first = get_arg_val<uint32_t>(4);
    const uint32_t tile_bytes = get_arg_val<uint32_t>(5);
    const uint32_t src_first = get_arg_val<uint32_t>(6);
    const uint32_t src_width = get_arg_val<uint32_t>(7);
    const uint32_t width = get_arg_val<uint32_t>(8);
    if (begin >= end || width == 0) return;

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);
    const auto dst = TensorAccessor(dst_args, dst_addr, tile_bytes);

    constexpr uint32_t kBatch = 8;  // tiles in the buffer
    const uint32_t l1 = get_write_ptr(0);
    uint32_t col = begin % width, from = src_first + begin / width * src_width + col;
    for (uint32_t t = begin; t < end; t += kBatch) {
        const uint32_t n = end - t < kBatch ? end - t : kBatch;
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(src.get_noc_addr(from), l1 + i * tile_bytes, tile_bytes);
            ++from;
            if (++col == width) col = 0, from += src_width - width;
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write(l1 + i * tile_bytes, dst.get_noc_addr(dst_first + t + i), tile_bytes);
        }
        noc_async_write_barrier();
    }
}
