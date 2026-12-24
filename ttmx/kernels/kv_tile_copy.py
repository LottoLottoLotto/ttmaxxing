# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Copies of tile rows on the device (`nemochonk_kv_tile_copy.cpp`).

Sizes and places are runtime arguments, and the cores are one row of the grid or all of it, so no length of a prompt needs a
program of its own. `ttnn.slice` compiles one for every place, and traces are live when prompts arrive.
"""
from __future__ import annotations

from pathlib import Path

import ttnn

KERNEL_PATH = str(Path(__file__).resolve().parent / "src" / "nemochonk_kv_tile_copy.cpp")
_BATCH = 8  # tiles in the kernel's buffer
# Up to this many tiles one row of cores copies: the host takes about 1 us per core to describe a launch, and in a short chunk
# the device waits for it. 24 tiles take a core about 10 us.
_FEW_TILES = 264


def copy_tiles_to_paged_kv(src: ttnn.Tensor, dst_paged: ttnn.Tensor, pos0: int, C: int, head_dim: int) -> None:
    """Copy the first C rows of [1, 1, >= C, head_dim] to the rows of a paged cache from physical row `pos0` on."""
    if int(src.shape[-1]) != head_dim or int(dst_paged.shape[-1]) != head_dim:
        # The kernel counts tiles, so a wrong width would write to other rows, which can belong to other users.
        raise ValueError(f"head_dim={head_dim} does not match {tuple(src.shape)} -> {tuple(dst_paged.shape)}")
    copy_rows_of_tiles(src, dst_paged, rows=C, dst_row=pos0)


def copy_rows_of_tiles(src: ttnn.Tensor, dst: ttnn.Tensor, *, rows: int, src_row: int = 0, dst_row: int = 0) -> None:
    """Copy `rows` rows of `src` from `src_row` on, as many columns as `dst` has, to `dst` from `dst_row` on.

    Tiles of the same format, interleaved, one matrix each. Rows are multiples of 32.
    """
    src_width, width = int(src.shape[-1]), int(dst.shape[-1])
    if any(n % 32 for n in (rows, src_row, dst_row, src_width, width)) or rows <= 0 or width > src_width or src.dtype != dst.dtype:
        raise ValueError(f"copy_rows_of_tiles: rows {src_row}+{rows} of {src.dtype} {tuple(src.shape)} -> row {dst_row} of {dst.dtype} {tuple(dst.shape)}")
    if (src.layout, dst.layout) != (ttnn.TILE_LAYOUT, ttnn.TILE_LAYOUT):
        raise ValueError(f"copy_rows_of_tiles: {src.layout} -> {dst.layout}, use copy_blocks")
    src_width, width = src_width // 32, width // 32
    tiles, tile_bytes = rows // 32 * width, 4096 if src.dtype == ttnn.float32 else 2048
    grid = src.device().compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(1 if tiles <= _FEW_TILES else grid.y) for x in range(grid.x)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    base, extra = divmod(tiles, len(cores))
    runtime, at = [], 0
    for i, core in enumerate(cores):
        n = base + (i < extra)
        runtime.append((core, [
            src.buffer_address(), dst.buffer_address(), at, at + n, dst_row // 32 * width, tile_bytes, src_row // 32 * src_width, src_width, width]))
        at += n
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL_PATH,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ttnn.TensorAccessorArgs(src).get_compile_time_args() + ttnn.TensorAccessorArgs(dst).get_compile_time_args(),
        runtime_args=runtime,
        config=ttnn.WriterConfigDescriptor(),
    )
    buffer = ttnn.CBDescriptor(
        total_size=_BATCH * tile_bytes,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=src.dtype, page_size=tile_bytes)],
    )
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[buffer]))
