# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""KV rows from a row-major pool as tiles (`nemochonk_row_kv_gather.cpp`): one DRAM read per row, where a pool of tiles needs 16."""
from __future__ import annotations

from pathlib import Path

import ttnn

_KERNEL = Path(__file__).resolve().parent / "src" / "nemochonk_row_kv_gather.cpp"
WIDTH = 256
_UNIT_TILES = 16  # 32 rows of K and V


def gather_rows(
    k_pool: ttnn.Tensor, v_pool: ttnn.Tensor, top_idx: ttnn.Tensor, top_len: ttnn.Tensor, page_table: ttnn.Tensor,
    k_out: ttnn.Tensor, v_out: ttnn.Tensor, mask_out: ttnn.Tensor, *, B: int, K: int = 2048,
    direct_pos: bool = False, window: bool = False,
) -> None:
    """As `run_sparse_kv_gather`, with pools [blocks, 1, 64, 256] in row-major layout. Leaves the same bytes."""
    if window and not direct_pos:
        raise ValueError("gather_rows: a window needs positions")
    if K % 32 or not 1 <= B <= 32 or any(int(p.shape[-1]) != WIDTH or p.layout != ttnn.ROW_MAJOR_LAYOUT for p in (k_pool, v_pool)):
        raise ValueError(f"gather_rows: B={B}, K={K}, pools {tuple(k_pool.shape)} and {tuple(v_pool.shape)}")
    tensors = [k_pool, v_pool, top_idx, top_len, page_table, k_out, v_out, mask_out]
    if any(t.memory_config().buffer_type != ttnn.BufferType.DRAM for t in tensors):
        raise ValueError("gather_rows: every tensor must be in DRAM")
    units, table_width = B * K // 32, int(page_table.shape[1])
    grid = k_pool.device().compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][:units]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    base, extra = divmod(units, len(cores))
    addresses, moving, computing, at = [t.buffer_address() for t in tensors], [], [], 0
    for i, core in enumerate(cores):
        n = base + (i < extra)
        moving.append((core, [*addresses, at, at + n]))
        computing.append((core, [n]))
        at += n

    def buffer(index: int, page: int, pages: int = 1, dtype=ttnn.uint32) -> ttnn.CBDescriptor:
        return ttnn.CBDescriptor(total_size=page * pages, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(index, dtype, page)])

    whole = lambda size: -(-size // 64) * 64
    cbs = [
        buffer(0, 2048, 3 * _UNIT_TILES, ttnn.uint16), buffer(1, 2048, 2 * _UNIT_TILES, ttnn.uint16),
        buffer(2, K * 4), buffer(3, whole(table_width * 4)), buffer(4, whole(max(64, B * 4))), buffer(5, 4096), buffer(6, whole(max(64, B * 4))),
    ]
    compile_args = [K, int(k_pool.shape[0]), table_width, B, int(direct_pos), int(window)]
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(_KERNEL), core_ranges=core_set, compile_time_args=compiled, runtime_args=args, config=config)
        for compiled, args, config in ((compile_args, moving, ttnn.ReaderConfigDescriptor()), (compile_args, moving, ttnn.WriterConfigDescriptor()),
                                       ([], computing, ttnn.ComputeConfigDescriptor()))
    ]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
