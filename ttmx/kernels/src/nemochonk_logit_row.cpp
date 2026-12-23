// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Copies one row of an FP32 TILE logit shard [1, 1, <=32, V] into a row-major buffer, so that the host can read one
// user's logits (256 KB per chip) instead of the whole tile row (8 MB per chip). BRISC only. Each core copies an equal
// share of the columns into one output page; cores do not communicate.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t kTiles = get_compile_time_arg_val(0);  // per core
    constexpr bool src_is_dram = get_compile_time_arg_val(1) == 1;
    constexpr bool dst_is_dram = get_compile_time_arg_val(2) == 1;
    constexpr uint32_t kFaceRowBytes = 64;                 // 16 FP32 values
    constexpr uint32_t kPageBytes = kTiles * 2 * kFaceRowBytes;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t row = get_arg_val<uint32_t>(1) & 31u;
    const auto src = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<src_is_dram>(), get_arg_val<uint32_t>(2), 4096);
    const auto dst = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<dst_is_dram>(), get_arg_val<uint32_t>(3), kPageBytes);

    cb_reserve_back(0, 1);
    const uint32_t l1 = get_write_ptr(0);
    // A tile is four 16x16 faces: left and right halves of a row are 1024 bytes apart.
    const uint32_t offset = (row >= 16u ? 2048u : 0u) + (row & 15u) * kFaceRowBytes;
    for (uint32_t t = 0; t < kTiles; ++t) {
        const uint64_t tile = get_noc_addr(core * kTiles + t, src);
        noc_async_read(tile + offset, l1 + t * 2 * kFaceRowBytes, kFaceRowBytes);
        noc_async_read(tile + offset + 1024u, l1 + (t * 2 + 1) * kFaceRowBytes, kFaceRowBytes);
    }
    noc_async_read_barrier();
    noc_async_write(l1, get_noc_addr(core, dst), kPageBytes);
    noc_async_write_barrier();
}
