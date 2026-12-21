# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""On-device FP32 pool slot zero/copy helper (eliminates 650 ms host PCIe round-trip)."""
from __future__ import annotations

from pathlib import Path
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
    core = ttnn.CoreCoord(0, 0)
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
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
        runtime_args=[(core, [mode, src.buffer_address(), dst.buffer_address(), dst_tile_offset, num_tiles])],
        config=ttnn.WriterConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], cbs=[cb0])
    ttnn.generic_op([src, dst], prog)
