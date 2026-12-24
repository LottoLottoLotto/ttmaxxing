# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""One launch that appends every user's new row to several paged caches (`nemochonk_kv_row_append.cpp`)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import ttnn

_KERNEL = Path(__file__).resolve().parent / "src" / "nemochonk_kv_row_append.cpp"
_L1_BYTES = 128 + 32 * 64 + 8 * 2048  # positions, one table chunk per row, one tile row; see the kernel


def _accessor_args(t: ttnn.Tensor) -> list:
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def append_kv_rows(
    caches: Sequence[Tuple[ttnn.Tensor, ttnn.Tensor]], positions: ttnn.Tensor, page_table: ttnn.Tensor, *, rows: int,
    first_block: int = 1,
) -> None:
    """For each (new rows [1, 1, rows, D] in tiles, cache [blocks, 1, 64, D] in DRAM), both BF16, write row b to `positions[b]`.

    A cache is tiles, or rows of numbers with a page for every row; one launch can fill both kinds.

    `positions` is INT32 [rows] (-1: skip the row), `page_table` INT32 [rows, blocks per user], both row-major. Rows that
    would go to a block before `first_block` are skipped: 1 for a shared pool, 0 for a cache of one user.
    """
    pos_page, table_width = int(positions.shape[-1]), int(page_table.shape[-1])
    if not 1 <= rows <= 32 or pos_page != rows or int(page_table.shape[0]) != rows:
        raise ValueError(f"append_kv_rows: rows={rows}, positions {pos_page}, page table {tuple(page_table.shape)}")
    layouts = {tuple(_accessor_args(src)) for src, _ in caches}
    if len(layouts) != 1 or any(dst.memory_config().buffer_type != ttnn.BufferType.DRAM for _, dst in caches):
        raise ValueError("append_kv_rows: all sources must be stored the same way, and all caches in DRAM")
    cores = [ttnn.CoreCoord(i, 0) for i in range(len(caches))]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    runtime = []
    for core, (src, dst) in zip(cores, caches):
        width = int(src.shape[-1])
        if (src.dtype, dst.dtype) != (ttnn.bfloat16, ttnn.bfloat16) or int(src.shape[-2]) != rows:
            raise ValueError(f"append_kv_rows: need BF16 tiles with {rows} rows, got {src.dtype} {tuple(src.shape)}")
        if width % 32 or width > 256 or tuple(dst.shape)[1:] != (1, 64, width):
            raise ValueError(f"append_kv_rows: cache {tuple(dst.shape)} does not fit rows of {width}")
        runtime.append((core, [
            src.buffer_address(), dst.buffer_address(), positions.buffer_address(), page_table.buffer_address(),
            width // 32, rows, table_width, int(dst.shape[0]), first_block,
            int(dst.layout == ttnn.ROW_MAJOR_LAYOUT),
        ]))
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(_KERNEL),
        core_ranges=core_set,
        compile_time_args=[*next(iter(layouts)), *_accessor_args(positions), *_accessor_args(page_table)],
        runtime_args=runtime,
        config=ttnn.WriterConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=_L1_BYTES, core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, _L1_BYTES)],
    )
    # The caches go last: generic_op treats its last tensor as the output.
    tensors = [src for src, _ in caches] + [positions, page_table] + [dst for _, dst in caches]
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))
