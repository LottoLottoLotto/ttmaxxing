#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""nemochonk_kv_tile_copy.cpp on the host, launched by the real `copy_rows_of_tiles`: it moves the rows it is asked to and no
others, and there are two programs for all windows, a small and a large one, since none may be compiled while traces are live."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

from ttmx.tests.test_batched_drafts_cpu import compile_kernel, run_kernel, tiles  # installs the ttnn stub

import torch

import ttmx.kernels.kv_tile_copy as tile_copy

SOURCE = Path(tile_copy.KERNEL_PATH).read_text()


def launch(src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...], **window: int) -> Tuple[Any, List[List[int]]]:
    """(what tt-metal's program cache tells programs apart by, the runtime arguments of every core)."""
    fake, programs = MagicMock(bfloat16="bf16", TILE_LAYOUT="tile"), []
    fake.CoreCoord.side_effect = lambda x, y: (x, y)
    for name in ("KernelDescriptor", "ProgramDescriptor", "CBDescriptor"):
        getattr(fake, name).side_effect = lambda **k: SimpleNamespace(**k)
    for name in ("CoreRange", "CoreRangeSet", "CBFormatDescriptor"):
        getattr(fake, name).side_effect = lambda *a, **k: (a, tuple(k.items()))
    fake.TensorAccessorArgs.return_value.get_compile_time_args.return_value = [2]
    fake.generic_op.side_effect = lambda tensors, program: programs.append(program)
    grid = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    tensor = lambda shape, tag: SimpleNamespace(shape=shape, dtype="bf16", layout="tile", buffer_address=lambda: tag, device=lambda: grid)
    with patch.object(tile_copy, "ttnn", fake):
        tile_copy.copy_rows_of_tiles(tensor(src_shape, 0), tensor(dst_shape, 1), **window)
    (program,) = programs
    (kernel,), (buffer,) = program.kernels, program.cbs
    key = (kernel.kernel_source, kernel.core_ranges, tuple(kernel.compile_time_args), [core for core, _ in kernel.runtime_args],
           {len(a) for _, a in kernel.runtime_args}, buffer.total_size, buffer.core_ranges, buffer.format_descriptors)
    return key, [args for _, args in kernel.runtime_args]


WINDOWS: Tuple[Tuple[int, int, int, Dict[str, int]], ...] = (  # source rows, source and target width, window
    (256, 4608, 4224, dict(rows=64, src_row=96)), (2048, 4608, 4224, dict(rows=64, src_row=1984)), (128, 4608, 4608, dict(rows=32, src_row=64)),
    (128, 4608, 4224, dict(rows=32, src_row=96)), (256, 256, 256, dict(rows=160, dst_row=640)), (2048, 256, 256, dict(rows=96, src_row=1024, dst_row=64)),
    (64, 128, 128, dict(rows=32, src_row=32, dst_row=992)), (2048, 128, 128, dict(rows=2048)),
    (2048, 256, 128, dict(rows=2048)))  # here a core copies the end of one row and the start of the next


def moves_the_window(source: str) -> bool:
    g = torch.Generator().manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        exe = compile_kernel(Path(tmp), "tile_copy", source, 2, [2, 2], {0: 8 * 2048})
        for src_rows, src_width, width, window in WINDOWS:
            dst_rows = window.get("dst_row", 0) + window["rows"] + 32
            src, dst = (torch.randn(shape, generator=g).to(torch.bfloat16) for shape in ((src_rows, src_width), (dst_rows, width)))
            _, calls = launch((1, 1, src_rows, src_width), (1, 1, dst_rows, width), **window)
            got = run_kernel(exe, [tiles(src), tiles(dst)], calls)[1]
            at, first = window.get("dst_row", 0), window.get("src_row", 0)
            dst[at : at + window["rows"]] = src[first : first + window["rows"], :width]
            if not torch.equal(got.view(torch.int16), tiles(dst).view(torch.int16)):
                return False
    return True


def test_the_window_and_nothing_else() -> None:
    assert moves_the_window(SOURCE)
    for old, new in (("begin / width * src_width + col", "begin"), ("from += src_width - width", "from += 0"), ("dst_first + t + i", "t + i")):
        assert SOURCE.count(old) == 1, old
        assert not moves_the_window(SOURCE.replace(old, new)), f"not noticed: {old!r} -> {new!r}"


def test_two_programs() -> None:
    keys = [launch((1, 1, src_rows, src_width), (1, 1, 4096, width), **window)[0] for src_rows, src_width, width, window in WINDOWS]
    keys += [launch((1, 1, 2048, 256), (1, 1, 4096, 256), rows=rows, src_row=row)[0] for rows in range(32, 2049, 32) for row in (0, 32, 1024)]
    assert len({repr(k) for k in keys}) == 2


def test_wrong_windows() -> None:
    for src, dst, window in (((1, 1, 64, 256), (1, 1, 64, 256), dict(rows=31)), ((1, 1, 64, 128), (1, 1, 64, 256), dict(rows=32)),
                             ((1, 1, 64, 256), (1, 1, 64, 256), dict(rows=32, src_row=5)), ((1, 1, 64, 256), (1, 1, 64, 256), dict(rows=0))):
        try:
            launch(src, dst, **window)
        except ValueError:
            continue
        raise AssertionError((src, dst, window))


def main() -> int:
    for test in (test_the_window_and_nothing_else, test_two_programs, test_wrong_windows):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
