# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""One launch that copies any list of 64-row blocks between BF16 tensors (`nemochonk_kv_block_copy.cpp`).

The tensors are tiles or rows of numbers (row-major, a page for every row). If source and target differ, the copy changes the
layout; the bits stay as they are, denormals and negative zeros included."""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import ttnn

BLOCK_ROWS = 64
PAIRS_PER_CORE = (1, 40)  # argument lengths, one program each: a slab of 4,096 rows, and a whole context
_KERNEL = Path(__file__).resolve().parent / "src" / "nemochonk_kv_block_copy.cpp"
_L1_BYTES = 2 * 2 * 8 * 2048  # one block of at most 8 tiles width, in both layouts
# Up to this many rows of cores' worth of pieces only those rows are launched: the host takes about 1 us per core to describe a
# launch, and in a short chunk the device waits for it.
_FEW_ROWS = 2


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
    raw = (t.layout, shape[-1]) == (ttnn.ROW_MAJOR_LAYOUT, 1024)
    if t.dtype != ttnn.bfloat16 or bool(raw_width) != raw or (raw_width or shape[-1]) % 32 or t.memory_config().buffer_type != ttnn.BufferType.DRAM:
        raise ValueError(f"copy_blocks: need BF16 in DRAM, got {t.dtype} {shape}, raw width {raw_width}")
    return raw_width or shape[-1]


def holds_rows(t: ttnn.Tensor) -> bool:
    """Whether a cache is stored as rows of numbers, not as tiles."""
    return t.layout == ttnn.ROW_MAJOR_LAYOUT


def _layouts(src: ttnn.Tensor, dst: ttnn.Tensor, src_raw: Optional[int] = None, dst_raw: Optional[int] = None) -> int:
    return int(not src_raw and holds_rows(src)) + 2 * int(not dst_raw and holds_rows(dst))


def copy_blocks(src: ttnn.Tensor, dst: ttnn.Tensor, pairs: Union[Pairs, PerChip], *, src_col: int = 0, dst_col: int = 0,
                src_width: Optional[int] = None, dst_width: Optional[int] = None) -> None:
    """For each (s, d) copy block s of `src`, from column `src_col`, to block d of `dst`, at column `dst_col`.

    Both are interleaved BF16 tensors in DRAM, paged caches [blocks, 1, 64, D] or flat ones [1, 1, rows, D], or buffers of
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
    head = [src.buffer_address(), dst.buffer_address(), width // 32, from_width // 32, src_col // 32, to_width // 32, dst_col // 32,
            _layouts(src, dst, src_width, dst_width), 2]
    room = next((n for n in PAIRS_PER_CORE if max(map(len, lists)) <= n * _cores(src)), 0)
    if not room:
        raise ValueError(f"copy_blocks: {max(map(len, lists))} blocks are more than {_cores(src)} cores can take")
    programs = [_program(src, head, chip, room) for chip in lists]
    if isinstance(pairs, PerChip):
        at = [ttnn.MeshCoordinate(0, chip) for chip in range(len(programs))]
        ttnn.generic_op([src, dst], ttnn.MeshProgramDescriptor({ttnn.MeshCoordinateRange(c, c): p for c, p in zip(at, programs)}))
    else:
        ttnn.generic_op([src, dst], programs[0])


def copy_blocks_of(copies: Sequence[Tuple[ttnn.Tensor, ttnn.Tensor, Pairs]], *, rows: int = BLOCK_ROWS) -> None:
    """`copy_blocks(src, dst, pairs)` for every entry, with `src` and `dst` equally wide, in one launch: a core for each block.

    With `rows=32` the pairs count half blocks."""
    if rows not in (32, BLOCK_ROWS):
        raise ValueError(f"copy_blocks_of: pieces of {rows} rows")
    tasks = [(_head(src, dst, pairs, rows), [pair]) for src, dst, pairs in copies for pair in pairs]
    device = copies[0][0]
    few = _FEW_ROWS * device.device().compute_with_storage_grid_size().x
    cores = few if len(tasks) <= few else _cores(device)
    if len(tasks) > cores:
        raise ValueError(f"copy_blocks_of: {len(tasks)} blocks are more than {cores} cores can take")
    tasks += [(tasks[0][0], [])] * (cores - len(tasks))
    ttnn.generic_op([src for src, _, _ in copies] + [dst for _, dst, _ in copies], _launch(device, tasks, 1))


def copy_lists_of(copies: Sequence[Tuple[ttnn.Tensor, ttnn.Tensor, Pairs]]) -> None:
    """`copy_blocks_of` for lists of any length, in as few launches as possible: every entry has some cores, which share its list."""
    device, room = copies[0][0], PAIRS_PER_CORE[-1]
    across = device.device().compute_with_storage_grid_size().x
    whole_rows = -(-len(copies) // across) * across
    heads = [_head(src, dst, pairs) for src, dst, pairs in copies]
    for at in range(0, max(len(pairs) for _, _, pairs in copies), _cores(device) // len(copies) * room):
        lists = [pairs[at : at + _cores(device) // len(copies) * room] for _, _, pairs in copies]
        cores = whole_rows if max(map(len, lists)) <= whole_rows // len(copies) * room else _cores(device)
        each = cores // len(copies)
        tasks: List[Tuple[List[int], Pairs]] = [(head, mine[i::each]) for head, mine in zip(heads, lists) for i in range(each)]
        tasks += [(heads[0], [])] * (cores - len(tasks))
        ttnn.generic_op([src for src, _, _ in copies] + [dst for _, dst, _ in copies], _launch(device, tasks, room))


def _head(src: ttnn.Tensor, dst: ttnn.Tensor, pairs: Pairs, rows: int = BLOCK_ROWS) -> List[int]:
    """The first runtime arguments of a core that copies pieces of `rows` rows between two equally wide tensors."""
    width = _columns(src, None)
    if _columns(dst, None) != width or width > 256:
        raise ValueError(f"copy_blocks: {tuple(src.shape)} does not fit {tuple(dst.shape)}")
    sources, targets = _blocks(src, width, rows), _blocks(dst, width, rows)
    if any(not 0 <= s < sources or not 0 <= d < targets for s, d in pairs):
        raise ValueError("copy_blocks: a block lies outside the source or the target")
    return [src.buffer_address(), dst.buffer_address(), width // 32, width // 32, 0, width // 32, 0, _layouts(src, dst), rows // 32]


def _blocks(t: ttnn.Tensor, width: int, rows: int = BLOCK_ROWS) -> int:
    return math.prod(int(n) for n in tuple(t.shape)) // (rows * width)


def _cores(t: ttnn.Tensor) -> int:
    grid = t.device().compute_with_storage_grid_size()
    return grid.x * grid.y


def _program(src: ttnn.Tensor, head: List[int], pairs: Pairs, room: int) -> ttnn.ProgramDescriptor:
    base, extra = divmod(len(pairs), _cores(src))
    tasks, at = [], 0
    for i in range(_cores(src)):
        mine = pairs[at : at + base + (i < extra)]
        at += len(mine)
        tasks.append((head, mine))
    return _launch(src, tasks, room)


def _launch(on: ttnn.Tensor, tasks: Sequence[Tuple[List[int], Pairs]], room: int) -> ttnn.ProgramDescriptor:
    """(head, pairs) for every core of whole rows of the grid."""
    grid = on.device().compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(x, y) for y in range(len(tasks) // grid.x) for x in range(grid.x)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    runtime = []
    for core, (head, mine) in zip(cores, tasks, strict=True):
        numbers = [int(n) for pair in mine for n in pair]
        runtime.append((core, [*head, len(mine), *numbers, *[0] * (2 * room - len(numbers))]))
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(_KERNEL),
        core_ranges=core_set,
        compile_time_args=[room],
        runtime_args=runtime,
        config=ttnn.WriterConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=_L1_BYTES, core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, _L1_BYTES)],
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[])
