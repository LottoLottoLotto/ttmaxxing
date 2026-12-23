# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for LC1 unified Dual-RISC sparse KV gather + mask kernel (`nemochonk_sparse_kv_gather.cpp`)."""
from __future__ import annotations

from pathlib import Path
import ttnn

_KERNEL_PATH = str(Path(__file__).resolve().parent / "src" / "nemochonk_sparse_kv_gather.cpp")


def _is_dram(t: ttnn.Tensor) -> int:
    return 1 if t.memory_config().buffer_type == ttnn.BufferType.DRAM else 0


def run_sparse_kv_gather(
    k_pool: ttnn.Tensor,
    v_pool: ttnn.Tensor,
    top_idx: ttnn.Tensor,
    top_len: ttnn.Tensor,
    page_table: ttnn.Tensor,
    k_out: ttnn.Tensor,
    v_out: ttnn.Tensor,
    mask_out: ttnn.Tensor,
    *,
    B: int,
    K: int = 2048,
    direct_pos: bool = False,
    window: bool = False,
) -> None:
    """Gather up to K selected KV rows per lane b in 0..B-1 (BRISC=K+mask, NCRISC=V in parallel).

    With `direct_pos`, `top_len` holds positions and lane b gets its rows 0..top_len[b], cut off after K rows, or with
    `window` the last ones, from a multiple of 64 on.
    """
    if window and not direct_pos:
        raise ValueError("run_sparse_kv_gather: a window needs positions")
    assert K % 32 == 0 and 1 <= B <= 32
    K_tiles = K // 32
    max_blocks = int(k_pool.shape[0])
    pt_stride = int(page_table.shape[1])
    total_units = B * K_tiles

    dev = k_pool.device()
    g = dev.compute_with_storage_grid_size()
    all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
    n_cores = min(len(all_cores), total_units)
    cores = all_cores[:n_cores]
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    ct_args = [
        int(K),
        int(max_blocks),
        int(pt_stride),
        _is_dram(k_pool),
        _is_dram(v_pool),
        _is_dram(top_idx),
        _is_dram(top_len),
        _is_dram(page_table),
        _is_dram(k_out),
        _is_dram(v_out),
        _is_dram(mask_out),
        1 if direct_pos else 0,
        int(B),
        1 if window else 0,
    ]
    rt_args = []
    base = total_units // n_cores
    rem = total_units % n_cores
    cur = 0
    for i, c in enumerate(cores):
        cnt = base + (1 if i < rem else 0)
        rt_args.append((
            c,
            [
                k_pool.buffer_address(),
                v_pool.buffer_address(),
                top_idx.buffer_address(),
                top_len.buffer_address(),
                page_table.buffer_address(),
                k_out.buffer_address(),
                v_out.buffer_address(),
                mask_out.buffer_address(),
                cur,
                cur + cnt,
                K_tiles,
            ],
        ))
        cur += cnt

    pt_bytes = max(64, ((pt_stride * 4 + 63) // 64) * 64)
    cbs = [
        # BRISC CBs: 0 (K buf), 2 (mask), 3 (idx), 4 (pt), 5 (len), 6 (2KB staging)
        ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, 2048)]),
        ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, 2048)]),
        ttnn.CBDescriptor(total_size=4096, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.float32, 4096)]),
        ttnn.CBDescriptor(total_size=int(K) * 4, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.uint32, int(K) * 4)]),
        ttnn.CBDescriptor(total_size=pt_bytes, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.uint32, pt_bytes)]),
        ttnn.CBDescriptor(total_size=64, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.uint32, 64)]),
        ttnn.CBDescriptor(total_size=2048, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.uint32, 2048)]),
        # NCRISC disjoint CBs: 1 (V buf), 7 (idx), 8 (pt), 9 (len), 10 (2KB staging)
        ttnn.CBDescriptor(total_size=int(K) * 4, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(7, ttnn.uint32, int(K) * 4)]),
        ttnn.CBDescriptor(total_size=pt_bytes, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(8, ttnn.uint32, pt_bytes)]),
        ttnn.CBDescriptor(total_size=64, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(9, ttnn.uint32, 64)]),
        ttnn.CBDescriptor(total_size=2048, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(10, ttnn.uint32, 2048)]),
    ]
    k_brisc = ttnn.KernelDescriptor(
        kernel_source=_KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=ct_args,
        runtime_args=rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    k_ncrisc = ttnn.KernelDescriptor(
        kernel_source=_KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=ct_args,
        runtime_args=rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k_brisc, k_ncrisc], cbs=cbs)
    ttnn.generic_op([k_pool, v_pool, top_idx, top_len, page_table, k_out, v_out, mask_out], prog)
