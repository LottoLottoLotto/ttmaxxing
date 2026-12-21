// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Single-source compute LLK compatibility layer for tt-metal:
//   - pinned (8c48a109, v0.17.0): legacy init_sfpu / unary_op_init_common /
//     copy_tile_to_dst_init_short* / mm_init / transpose_wh_*.
//   - v0.86.0+ (TTMX_TT_METAL_V86): Compute API Split (tt-metal#35739):
//     compute_kernel_hw_startup() once at kernel top, then per-op
//     copy_init() / matmul_init() / transpose_init() + explicit
//     reconfig_data_format*() / pack_reconfig_data_format() when switching ops.
#pragma once

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#if !defined(TTMX_TT_METAL_V86) && defined(__has_include)
#if __has_include("api/compute/transpose.h")
#define TTMX_TT_METAL_V86 1
#endif
#endif

#if defined(TTMX_TT_METAL_V86)
#include "api/compute/compute_kernel_hw_startup.h"
#if defined(TTMX_NEED_TRANSPOSE)
#include "api/compute/transpose.h"
#endif
#else
#include "api/compute/eltwise_unary/eltwise_unary.h"
#if defined(TTMX_NEED_TRANSPOSE)
#include "api/compute/transpose_wh.h"
#endif
#endif

namespace ckernel {

// Call ONCE at the top of kernel_main() before any compute op.
ALWI void ttmx_compute_hw_startup(uint32_t icb, uint32_t ocb) {
#if defined(TTMX_TT_METAL_V86)
    compute_kernel_hw_startup(icb, ocb);
#else
    init_sfpu(icb, ocb);
#endif
}

// Re-enter unary/SFPU/datacopy mode mid-kernel (e.g. after matmul or tilize).
ALWI void ttmx_unary_reinit(uint32_t icb, uint32_t ocb) {
#if defined(TTMX_TT_METAL_V86)
    reconfig_data_format_srca(icb);
    pack_reconfig_data_format(ocb);
    copy_init(icb);
#else
    unary_op_init_common(icb, ocb);
#endif
}

// Short datacopy init (same unpack format).
ALWI void ttmx_copy_init(uint32_t cb) {
#if defined(TTMX_TT_METAL_V86)
    copy_init(cb);
#else
    copy_tile_to_dst_init_short(cb);
#endif
}

// Short datacopy init with explicit SrcA unpacker data-format reconfiguration.
ALWI void ttmx_copy_init_with_dt(uint32_t old_cb, uint32_t new_cb) {
#if defined(TTMX_TT_METAL_V86)
    reconfig_data_format_srca(old_cb, new_cb);
    copy_init(new_cb);
#else
    copy_tile_to_dst_init_short_with_dt(old_cb, new_cb);
#endif
}

#if defined(TTMX_NEED_MATMUL)
// Mid-kernel matmul init (after ttmx_compute_hw_startup).
ALWI void ttmx_matmul_init(uint32_t a_cb, uint32_t b_cb, uint32_t out_cb) {
#if defined(TTMX_TT_METAL_V86)
    reconfig_data_format(b_cb, a_cb);
    pack_reconfig_data_format(out_cb);
    matmul_init(a_cb, b_cb);
#else
    mm_init(a_cb, b_cb, out_cb);
#endif
}
#endif

#if defined(TTMX_NEED_TRANSPOSE)
// Mid-kernel 32x32 WH transpose init + tile op (after ttmx_compute_hw_startup).
ALWI void ttmx_transpose_init(uint32_t in_cb, uint32_t out_cb) {
#if defined(TTMX_TT_METAL_V86)
    reconfig_data_format_srca(in_cb);
    pack_reconfig_data_format(out_cb);
    transpose_init(in_cb);
#else
    transpose_wh_init(in_cb, out_cb);
#endif
}

ALWI void ttmx_transpose_tile(uint32_t in_cb, uint32_t itile, uint32_t idst) {
#if defined(TTMX_TT_METAL_V86)
    transpose_tile(in_cb, itile, idst);
#else
    transpose_wh_tile(in_cb, itile, idst);
#endif
}
#endif

}  // namespace ckernel
