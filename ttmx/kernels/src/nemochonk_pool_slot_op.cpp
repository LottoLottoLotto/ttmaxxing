// SPDX-License-Identifier: Apache-2.0
// On-device FP32 pool slot zero/copy kernel (BRISC-only, 1 core, zero host PCIe round-trip!).
// mode=0: zero `num_tiles` FP32 tiles in `dst` starting at `dst_tile_offset`.
// mode=1: copy `num_tiles` FP32 tiles from `src[src_tile_offset..]` to `dst[dst_tile_offset..+num_tiles-1]`.
// Every core has arguments of its own, so one launch can do many copies.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
}  // namespace

void kernel_main() {
    constexpr uint32_t kMaxTiles = get_compile_time_arg_val(0);
    constexpr bool src_is_dram = get_compile_time_arg_val(1) == 1;
    constexpr bool dst_is_dram = get_compile_time_arg_val(2) == 1;

    const uint32_t mode = get_arg_val<uint32_t>(0);
    const uint32_t src_addr = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t dst_tile_offset = get_arg_val<uint32_t>(3);
    const uint32_t raw_tiles = get_arg_val<uint32_t>(4);
    const uint32_t src_tile_offset = get_arg_val<uint32_t>(5);
    const uint32_t num_tiles = (raw_tiles <= kMaxTiles) ? raw_tiles : kMaxTiles;

    const auto src_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<src_is_dram>(), src_addr, kFp32TileBytes);
    const auto dst_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<dst_is_dram>(), dst_addr, kFp32TileBytes);

    cb_reserve_back(0, 1);
    const uint32_t buf = get_write_ptr(0);

    if (mode == 0u) {
        // Fill 4096-byte scratch tile with zeros once from MEM_ZEROS_BASE
        for (uint32_t off = 0; off < kFp32TileBytes; off += MEM_ZEROS_SIZE) {
            const uint32_t chunk = (kFp32TileBytes - off < MEM_ZEROS_SIZE) ? (kFp32TileBytes - off) : MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), buf + off, chunk);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            noc_async_write(buf, get_noc_addr(dst_tile_offset + i, dst_acc), kFp32TileBytes);
        }
        noc_async_write_barrier();
    } else {
        for (uint32_t i = 0; i < num_tiles; ++i) {
            noc_async_read(get_noc_addr(src_tile_offset + i, src_acc), buf, kFp32TileBytes);
            noc_async_read_barrier();
            noc_async_write(buf, get_noc_addr(dst_tile_offset + i, dst_acc), kFp32TileBytes);
            noc_async_write_barrier();
        }
    }
}
