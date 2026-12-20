// Zero-host-roundtrip On-Device Tile-Range Copy Kernel for DSA & MTP Paged KV Cache Prefill.
//
// Copies tiles [tile_begin .. tile_end - 1] from src (BF16/FP32 TILE_LAYOUT DRAM)
// to dst[dst_tile_offset + tile_begin .. dst_tile_offset + tile_end - 1] in DRAM.
// All args are runtime args -> 1 binary serves DSA K/V (Wt=8), MTP K/V (Wt=4), and iK (Wt=2).
// Plain noc_async_read / noc_async_write only (zero static VC, zero trid state latched).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    const uint32_t src_addr        = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr        = get_arg_val<uint32_t>(1);
    const uint32_t tile_begin      = get_arg_val<uint32_t>(2);
    const uint32_t tile_end        = get_arg_val<uint32_t>(3);
    const uint32_t dst_tile_offset = get_arg_val<uint32_t>(4);
    const uint32_t tile_bytes      = get_arg_val<uint32_t>(5);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_gen = TensorAccessor(src_args, src_addr, tile_bytes);
    const auto dst_gen = TensorAccessor(dst_args, dst_addr, tile_bytes);

    constexpr uint32_t cb_buf = tt::CBIndex::c_0; // 8 tiles
    const uint32_t base = get_write_ptr(cb_buf);

    for (uint32_t t0 = tile_begin; t0 < tile_end; t0 += 8) {
        const uint32_t batch = (t0 + 8 <= tile_end) ? 8 : (tile_end - t0);
        for (uint32_t b = 0; b < batch; ++b) {
            noc_async_read(src_gen.get_noc_addr(t0 + b), base + b * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t b = 0; b < batch; ++b) {
            noc_async_write(base + b * tile_bytes, dst_gen.get_noc_addr(dst_tile_offset + t0 + b), tile_bytes);
        }
        noc_async_write_barrier();
    }
#endif
}
