# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""One launch that copies any list of 64-row blocks between BF16 tensors (`nemochonk_kv_block_copy.cpp`)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import ttnn

BLOCK_ROWS = 64
PAIRS_PER_CORE = (1, 40)  # argument lengths, one program each: a slab of 4,096 rows, and a whole context
_KERNEL = Path(__file__).resolve().parent / "src" / "nemochonk_kv_block_copy.cpp"
_L1_BYTES = 2 * 8 * 2048  # one block of at most 8 tiles width


Pairs = Sequence[Tuple[int, int]]


class PerChip(list):
    """One list of block pairs for each chip."""


def raw_tiles(md, blocks: int, width: int) -> ttnn.Tensor:
    """A device buffer for `blocks` blocks of `width` columns whose tiles the host reads and writes as they are.

    It is row-major with one tile in every row, so a transfer converts nothing. `copy_blocks` needs its `width`.
    """
    return ttnn.empty([1, 1, blocks * 2 * width // 32, 1024], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=md,
                      memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _columns(t: ttnn.Tensor, raw_width: Optional[int]) -> int:
    shape = tuple(int(n) for n in t.shape)
    want = (ttnn.ROW_MAJOR_LAYOUT, 1024) if raw_width else (ttnn.TILE_LAYOUT, shape[-1])
    if t.dtype != ttnn.bfloat16 or (t.layout, shape[-1]) != want or (raw_width or shape[-1]) % 32:
        raise ValueError(f"copy_blocks: need BF16 tiles, got {t.dtype} {shape}, raw width {raw_width}")
    return raw_width or shape[-1]


def copy_blocks(src: ttnn.Tensor, dst: ttnn.Tensor, pairs: Union[Pairs, PerChip], *, src_col: int = 0, dst_col: int = 0,
                src_width: Optional[int] = None, dst_width: Optional[int] = None) -> None:
    """For each (s, d) copy block s of `src`, from column `src_col`, to block d of `dst`, at column `dst_col`.

    Both are interleaved BF16 tile tensors, paged caches [blocks, 1, 64, D] or flat ones [1, 1, rows, D], or buffers of
    `raw_tiles`, whose width must be given. The narrower one sets how many columns are copied. Block numbers and their
    count are runtime arguments of a fixed length on a fixed set of cores, so no list needs a new program.
    """
    from_width, to_width = _columns(src, src_width), _columns(dst, dst_width)
    width = min(from_width, to_width)
    if width > 256:
        raise ValueError(f"copy_blocks: {width} columns are more than the kernel's buffer holds")
    for col, total in ((src_col, from_width), (dst_col, to_width)):
        if col % 32 or not 0 <= col <= total - width:
            raise ValueError(f"copy_blocks: {width} columns do not fit at column {col} of {total}")
    src_blocks, dst_blocks = _blocks(src, from_width), _blocks(dst, to_width)
    lists: List[Pairs] = list(pairs) if isinstance(pairs, PerChip) else [pairs]
    if any(not 0 <= s < src_blocks or not 0 <= d < dst_blocks for chip in lists for s, d in chip):
        raise ValueError(f"copy_blocks: a block lies outside the source (of {src_blocks}) or the target (of {dst_blocks})")
    head = [src.buffer_address(), dst.buffer_address(), width // 32, from_width // 32, src_col // 32, to_width // 32, dst_col // 32]
    room = next((n for n in PAIRS_PER_CORE if max(map(len, lists)) <= n * _cores(src)), 0)
    if not room:
        raise ValueError(f"copy_blocks: {max(map(len, lists))} blocks are more than {_cores(src)} cores can take")
    programs = [_program(src, dst, head, chip, room) for chip in lists]
    if isinstance(pairs, PerChip):
        at = [ttnn.MeshCoordinate(0, chip) for chip in range(len(programs))]
        ttnn.generic_op([src, dst], ttnn.MeshProgramDescriptor({ttnn.MeshCoordinateRange(c, c): p for c, p in zip(at, programs)}))
    else:
        ttnn.generic_op([src, dst], programs[0])


def copy_blocks_of(copies: Sequence[Tuple[ttnn.Tensor, ttnn.Tensor, Pairs]]) -> None:
    """`copy_blocks(src, dst, pairs)` for every entry, with `src` and `dst` equally wide, in one launch: a core for each block."""
    tasks: List[Tuple[List[int], Pairs]] = []
    for src, dst, pairs in copies:
        width = _columns(src, None)
        if _columns(dst, None) != width or width > 256:
            raise ValueError(f"copy_blocks_of: {tuple(src.shape)} does not fit {tuple(dst.shape)}")
        if any(not 0 <= s < _blocks(src, width) or not 0 <= d < _blocks(dst, width) for s, d in pairs):
            raise ValueError("copy_blocks_of: a block lies outside the source or the target")
        head = [src.buffer_address(), dst.buffer_address(), width // 32, width // 32, 0, width // 32, 0]
        tasks += [(head, [pair]) for pair in pairs]
    src, dst, _ = copies[0]
    if len(tasks) > _cores(src):
        raise ValueError(f"copy_blocks_of: {len(tasks)} blocks are more than {_cores(src)} cores can take")
    tasks += [(tasks[0][0], [])] * (_cores(src) - len(tasks))
    ttnn.generic_op([src for src, _, _ in copies] + [dst for _, dst, _ in copies], _launch(src, dst, tasks, 1))


def _blocks(t: ttnn.Tensor, width: int) -> int:
    return math.prod(int(n) for n in tuple(t.shape)) // (BLOCK_ROWS * width)


def _cores(t: ttnn.Tensor) -> int:
    grid = t.device().compute_with_storage_grid_size()
    return grid.x * grid.y


def _program(src: ttnn.Tensor, dst: ttnn.Tensor, head: List[int], pairs: Pairs, room: int) -> ttnn.ProgramDescriptor:
    base, extra = divmod(len(pairs), _cores(src))
    tasks, at = [], 0
    for i in range(_cores(src)):
        mine = pairs[at : at + base + (i < extra)]
        at += len(mine)
        tasks.append((head, mine))
    return _launch(src, dst, tasks, room)


def _launch(src: ttnn.Tensor, dst: ttnn.Tensor, tasks: Sequence[Tuple[List[int], Pairs]], room: int) -> ttnn.ProgramDescriptor:
    """(head, pairs) for every core. `src` and `dst` stand for how all tensors are stored."""
    grid = src.device().compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    runtime = []
    for core, (head, mine) in zip(cores, tasks, strict=True):
        numbers = [int(n) for pair in mine for n in pair]
        runtime.append((core, [*head, len(mine), *numbers, *[0] * (2 * room - len(numbers))]))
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
    return ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[])
