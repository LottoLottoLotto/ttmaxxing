# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""On-device FP32 pool slot zero/copy helper (eliminates 650 ms host PCIe round-trip)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import ttnn

_KERNEL_PATH = str(Path(__file__).resolve().parent / "src" / "nemochonk_pool_slot_op.cpp")
_FP32_TILE_BYTES = 4096


def _is_dram(t: ttnn.Tensor) -> int:
    return 1 if t.memory_config().buffer_type == ttnn.BufferType.DRAM else 0


def run_pool_slot_op(
    device,
    *,
    mode: int,
    src: ttnn.Tensor,
    dst: ttnn.Tensor,
    dst_tile_offset: int,
    num_tiles: int,
    max_tiles: int = 64,
) -> None:
    """mode=0: zero `num_tiles` FP32 tiles in `dst` at `dst_tile_offset`.
    mode=1: copy `num_tiles` FP32 tiles from `src[0..]` to `dst[dst_tile_offset..]`.
    Preserves per-chip sharding automatically across all 4 chips!
    """
    assert mode in (0, 1) and 0 < num_tiles <= max_tiles
    _launch([src, dst], [(mode, src, dst, dst_tile_offset, num_tiles, 0)], max_tiles)


def copy_pool_slots(copies: Sequence[Tuple[ttnn.Tensor, int, ttnn.Tensor, int, int]], max_tiles: int = 64) -> None:
    """For each (src, first tile, dst, first tile, tiles) a copy of FP32 tiles, all in one launch with a core for each. All
    sources, and all targets, must be stored the same way."""
    if any(not 0 < n <= max_tiles for *_, n in copies):
        raise ValueError(f"copy_pool_slots: at most {max_tiles} tiles each")
    _launch([t for src, _, dst, _, _ in copies for t in (src, dst)], [(1, src, dst, to, n, at) for src, at, dst, to, n in copies], max_tiles)


def _launch(tensors: Sequence[ttnn.Tensor], tasks: Sequence[Tuple], max_tiles: int) -> None:
    _, src, dst, *_ = tasks[0]
    grid = src.device().compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(len(tasks))]
    if len(tasks) > grid.x * grid.y:
        raise ValueError(f"{len(tasks)} copies are more than {grid.x * grid.y} cores can take")
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    tile32 = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
    cb0 = ttnn.CBDescriptor(
        total_size=_FP32_TILE_BYTES,
        core_ranges=cs,
        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.float32, _FP32_TILE_BYTES, tile32)],
    )
    k = ttnn.KernelDescriptor(
        kernel_source=_KERNEL_PATH,
        core_ranges=cs,
        compile_time_args=[max_tiles, _is_dram(src), _is_dram(dst)],
        runtime_args=[(core, [mode, src.buffer_address(), dst.buffer_address(), to, n, at])
                      for core, (mode, src, dst, to, n, at) in zip(cores, tasks)],
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op(list(tensors), ttnn.ProgramDescriptor(kernels=[k], cbs=[cb0]))
