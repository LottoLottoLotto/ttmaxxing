# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""One launch that copies chosen rows between two FP32 tile rows (`nemochonk_row_copy.cpp`)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import ttnn

MAX_PAIRS = 16
_CORES, _MAX_TILES = 8, 16
_KERNEL = Path(__file__).resolve().parent / "src" / "nemochonk_row_copy.cpp"
_L1_BYTES = MAX_PAIRS * _MAX_TILES * 128


def copy_rows(src: ttnn.Tensor, dst: ttnn.Tensor, pairs: Sequence[Tuple[int, int]]) -> None:
    """For each (s, d) copy row s of `src` to row d of `dst`, both FP32 tiles [1, 1, <=32, D].

    The pairs are runtime arguments of a fixed length, so no list needs a new program. Allocates nothing.
    """
    shapes = [tuple(int(n) for n in t.shape) for t in (src, dst)]
    tiles, rest = divmod(shapes[0][-1], 32 * _CORES)
    if any(t.dtype != ttnn.float32 or s[:2] != (1, 1) or s[2] > 32 for t, s in zip((src, dst), shapes)) or \
            shapes[0][-1] != shapes[1][-1] or rest or not 1 <= tiles <= _MAX_TILES:
        raise ValueError(f"copy_rows: cannot copy rows of {src.dtype} {shapes[0]} to {dst.dtype} {shapes[1]}")
    if len(pairs) > MAX_PAIRS or any(not 0 <= s < shapes[0][2] or not 0 <= d < shapes[1][2] for s, d in pairs):
        raise ValueError(f"copy_rows: {list(pairs)} do not fit {shapes[0]} -> {shapes[1]}")
    numbers = [int(n) for pair in pairs for n in pair]
    numbers += [0] * (2 * MAX_PAIRS - len(numbers))
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(_CORES - 1, 0))])
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(_KERNEL),
        core_ranges=core_set,
        compile_time_args=[*ttnn.TensorAccessorArgs(src).get_compile_time_args(),
                           *ttnn.TensorAccessorArgs(dst).get_compile_time_args()],
        runtime_args=[(ttnn.CoreCoord(c, 0), [src.buffer_address(), dst.buffer_address(), c * tiles, tiles, len(pairs), *numbers])
                      for c in range(_CORES)],
        config=ttnn.WriterConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=_L1_BYTES, core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, _L1_BYTES)],
    )
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))
