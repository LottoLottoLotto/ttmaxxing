# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""One launch that copies any list of 64-row blocks between BF16 tensors (`nemochonk_kv_block_copy.cpp`)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple

import ttnn

BLOCK_ROWS = 64
PAIRS_PER_CORE = (1, 40)  # argument lengths, one program each: a slab of 4,096 rows, and a whole context
_KERNEL = Path(__file__).resolve().parent / "src" / "nemochonk_kv_block_copy.cpp"
_L1_BYTES = 2 * 8 * 2048  # one block of at most 8 tiles width


def _blocks(t: ttnn.Tensor) -> int:
    return math.prod(int(n) for n in tuple(t.shape)[:-1]) // BLOCK_ROWS


def copy_blocks(src: ttnn.Tensor, dst: ttnn.Tensor, pairs: Sequence[Tuple[int, int]], *, dst_col: int = 0) -> None:
    """For each (s, d) copy block s of `src` to block d of `dst`, starting at column `dst_col`.

    Both are interleaved BF16 tile tensors, paged caches [blocks, 1, 64, D] or flat ones [1, 1, rows, D]. Block numbers
    and their count are runtime arguments of a fixed length on a fixed set of cores, so no list needs a new program.
    """
    width, dst_width = int(src.shape[-1]), int(dst.shape[-1])
    if (src.dtype, dst.dtype) != (ttnn.bfloat16, ttnn.bfloat16) or width % 32 or width > 256 or dst_width % 32:
        raise ValueError(f"copy_blocks: need BF16 tiles, got {src.dtype} {tuple(src.shape)} -> {dst.dtype} {tuple(dst.shape)}")
    if dst_col % 32 or not 0 <= dst_col <= dst_width - width:
        raise ValueError(f"copy_blocks: {width} columns do not fit at column {dst_col} of {dst_width}")
    src_blocks, dst_blocks = _blocks(src), _blocks(dst)
    if any(not 0 <= s < src_blocks or not 0 <= d < dst_blocks for s, d in pairs):
        raise ValueError(f"copy_blocks: a block lies outside the source (of {src_blocks}) or the target (of {dst_blocks})")
    grid = src.device().compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    room = next((n for n in PAIRS_PER_CORE if len(pairs) <= n * len(cores)), 0)
    if not room:
        raise ValueError(f"copy_blocks: {len(pairs)} blocks are more than {len(cores)} cores can take")
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    base, extra = divmod(len(pairs), len(cores))
    runtime, at = [], 0
    for i, core in enumerate(cores):
        mine = pairs[at : at + base + (i < extra)]
        at += len(mine)
        numbers = [int(n) for pair in mine for n in pair]
        runtime.append((core, [
            src.buffer_address(), dst.buffer_address(), width // 32, dst_width // 32, dst_col // 32, len(mine),
            *numbers, *[0] * (2 * room - len(numbers)),
        ]))
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(_KERNEL),
        core_ranges=core_set,
        compile_time_args=[room, *ttnn.TensorAccessorArgs(src).get_compile_time_args(),
                           *ttnn.TensorAccessorArgs(dst).get_compile_time_args()],
        runtime_args=runtime,
        config=ttnn.WriterConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=_L1_BYTES, core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, _L1_BYTES)],
    )
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))
