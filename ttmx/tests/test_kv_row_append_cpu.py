#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the one-launch cache append of batched decode (`TTMX_FUSED_KV_APPEND`).

The kernel source runs on the host (kernel_sim/kv_row_append_sim.cpp). After it, the cache must hold every user's row at
its position and be unchanged everywhere else, bit for bit.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()

import ttmx.kernels.kv_row_append as kv  # noqa: E402

SIM = ROOT / "ttmx" / "tests" / "kernel_sim" / "kv_row_append_sim.cpp"
BLOCKS, TABLE = 40, 20
# Around tile rows (32), blocks (64) and the 16 table entries of one 64-byte read (1024).
BORDERS = (0, 15, 16, 31, 32, 47, 48, 63, 64, 95, 96, 127, 128, 1023, 1024, 1279)


def build(tmp: Path, source: str) -> Path:
    (tmp / "kernel.inc").write_text(re.sub(r"^#include .*$", "", source, flags=re.M))
    exe = tmp / f"sim{abs(hash(source))}"
    subprocess.run([shutil.which("c++") or "c++", "-std=c++17", "-O1", "-w", f'-DSIM_KERNEL="{tmp}/kernel.inc"',
                    str(SIM), "-o", str(exe)], check=True)
    return exe


def tile_bytes(rows: torch.Tensor) -> bytes:
    """INT16 [..., H, W] with H and W multiples of 32 -> tile bytes, row-major over tiles."""
    h, w = rows.shape[-2:]
    t = rows.reshape(-1, h // 32, 2, 16, w // 32, 2, 16).permute(0, 1, 4, 2, 5, 3, 6)
    return t.contiguous().numpy().tobytes()


def untile(raw: bytes, shape) -> torch.Tensor:
    n, h, w = shape
    t = torch.frombuffer(bytearray(raw), dtype=torch.int16).reshape(n, h // 32, w // 32, 2, 2, 16, 16)
    return t.permute(0, 1, 3, 5, 2, 4, 6).reshape(n, h, w)


def padded(row) -> bytes:
    raw = torch.tensor(row, dtype=torch.int32).numpy().tobytes()
    return raw + b"\xff" * (-len(raw) % 64)


def append(exe: Path, new, positions, tables, cache, first_block: int = 1, in_rows: bool = False) -> torch.Tensor:
    width, rows = new.shape[1], new.shape[0]
    src = torch.full((32, width), 0x7FC1, dtype=torch.int16)  # unused rows of the source tile are NaN
    src[:rows] = new
    data = tile_bytes(src) + padded(positions) + b"".join(map(padded, tables)) + (cache.numpy().tobytes() if in_rows else tile_bytes(cache))
    done = subprocess.run([str(exe), *map(str, (width // 32, rows, TABLE, BLOCKS, kv._L1_BYTES, first_block, int(in_rows)))], input=data,
                          capture_output=True, timeout=600)
    if done.returncode:
        raise RuntimeError(done.stderr.decode())
    if in_rows:
        return torch.frombuffer(bytearray(done.stdout), dtype=torch.int16).reshape(cache.shape)
    return untile(done.stdout, cache.shape)


def random_case(g: torch.Generator, rows: int, width: int, positions):
    ints = lambda *shape: torch.randint(-32768, 32768, shape, generator=g, dtype=torch.int16)  # noqa: E731
    blocks = (torch.randperm(BLOCKS - 1, generator=g) + 1).tolist()
    tables = [[0] * TABLE for _ in range(rows)]
    for b, pos in enumerate(positions):
        if pos >= 0:
            tables[b][pos // 64] = blocks.pop()
    return ints(rows, width), tables, ints(BLOCKS, 64, width)


def expected(new, positions, tables, cache):
    want = cache.clone()
    for b, pos in enumerate(positions):
        if pos >= 0:
            want[tables[b][pos // 64], pos % 64] = new[b]
    return want


def test_rows_land_and_nothing_else_changes():
    g = torch.Generator().manual_seed(0)
    source = kv._KERNEL.read_text()
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), source)
        for rows in (1, 2, 4, 8, 16, 32):
            for width in (64, 128, 256):
                for start in range(0, len(BORDERS), 3):
                    positions = [BORDERS[(start + b) % len(BORDERS)] for b in range(rows)]
                    if rows > 2:
                        positions[1] = -1  # an unused lane
                    new, tables, cache = random_case(g, rows, width, positions)
                    for in_rows in (False, True):
                        got = append(exe, new, positions, tables, cache, in_rows=in_rows)
                        assert torch.equal(got, expected(new, positions, tables, cache)), (rows, width, positions, in_rows)
    print("PASS test_rows_land_and_nothing_else_changes")


def test_rows_of_one_tile_do_not_overwrite_each_other():
    """Consecutive positions of one user (as in verify steps) share a tile."""
    g = torch.Generator().manual_seed(1)
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), kv._KERNEL.read_text())
        for first in (0, 14, 30, 62):
            positions = [first + b for b in range(4)]
            new, _, cache = random_case(g, 4, 256, [-1] * 4)
            tables = [[7, 3] + [0] * (TABLE - 2)] * 4
            got = append(exe, new, positions, tables, cache)
            assert torch.equal(got, expected(new, positions, tables, cache)), first
    print("PASS test_rows_of_one_tile_do_not_overwrite_each_other")


def test_bad_tables_and_positions_write_nothing():
    g = torch.Generator().manual_seed(2)
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), kv._KERNEL.read_text())
        new, _, cache = random_case(g, 4, 128, [-1] * 4)
        # The padding block, a block past the pool, a negative entry, and a position past the table.
        tables = [[0] * TABLE, [BLOCKS] * TABLE, [-1] * TABLE, [5] * TABLE]
        for in_rows in (False, True):
            assert torch.equal(append(exe, new, [3, 3, 3, TABLE * 64], tables, cache, in_rows=in_rows), cache)
    print("PASS test_bad_tables_and_positions_write_nothing")


def test_a_cache_of_one_user_starts_at_block_0():
    """A server with one slot: position p is in block p // 64."""
    g = torch.Generator().manual_seed(4)
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), kv._KERNEL.read_text())
        for rows in (1, 2, 4):
            for first in (0, 30, 62, 1022, 1276):
                positions, tables = [first + b for b in range(rows)], [list(range(TABLE))] * rows
                new, _, cache = random_case(g, rows, 256, [-1] * rows)
                assert torch.equal(append(exe, new, positions, tables, cache, first_block=0), expected(new, positions, tables, cache)), first
                if first < 60:
                    assert torch.equal(append(exe, new, positions, tables, cache), cache), "block 0 of a shared pool was written"
    print("PASS test_a_cache_of_one_user_starts_at_block_0")


def test_simulator_catches_wrong_offsets():
    g = torch.Generator().manual_seed(3)
    source = kv._KERNEL.read_text()
    mutations = (("kNextFace = 512", "kNextFace = 256"), ("(p >> 5) & 1u", "0u"), ("(p >> 6) & 15u", "p >> 6"),
                 ("(r & 16u) * 64u", "(r & 16u) * 32u"), ("block * 64 + (p & 63u)", "block * 64 + (p & 31u)"),
                 ("(w * 2 + 1) * kFaceRow", "w * 2 * kFaceRow"))
    with tempfile.TemporaryDirectory() as tmp:
        for old, new_text in mutations:
            assert source.count(old) == 1, old
            exe = build(Path(tmp), source.replace(old, new_text))
            positions = [1279, 1056, 40, 17]
            new, tables, cache = random_case(g, 4, 256, positions)
            try:
                same = all(torch.equal(append(exe, new, positions, tables, cache, in_rows=r), expected(new, positions, tables, cache)) for r in (False, True))
            except RuntimeError:
                continue
            assert not same, f"{old} -> {new_text} went unnoticed"
    print("PASS test_simulator_catches_wrong_offsets")


def test_wrapper_builds_one_launch_and_checks_shapes():
    fake = MagicMock()
    fake.bfloat16, fake.ROW_MAJOR_LAYOUT, fake.BufferType.DRAM = "bf16", "rm", "dram"
    fake.TensorAccessorArgs.side_effect = lambda t: SimpleNamespace(get_compile_time_args=lambda: [t.kind])

    def tensor(shape, kind, dtype="bf16", layout="tile", where="dram"):
        return SimpleNamespace(shape=shape, kind=kind, dtype=dtype, layout=layout, buffer_address=lambda: 1,
                               memory_config=lambda: SimpleNamespace(buffer_type=where))

    pos, table = tensor((8,), 3), tensor((8, 516), 3)
    caches = [(tensor((1, 1, 8, d), 1), tensor((4000, 1, 64, d), 2, layout=form)) for d, form in ((256, "rm"), (256, "rm"), (128, "tile"))]
    with patch.object(kv, "ttnn", fake):
        kv.append_kv_rows(caches, pos, table, rows=8)
        assert fake.generic_op.call_count == 1
        assert fake.generic_op.call_args.args[0][-3:] == [dst for _, dst in caches]
        args = [a for _, a in fake.KernelDescriptor.call_args.kwargs["runtime_args"]]
        assert [a[4:] for a in args] == [[8, 8, 516, 4000, 1, 1], [8, 8, 516, 4000, 1, 1], [4, 8, 516, 4000, 1, 0]]
        for bad in (
            dict(caches=[(tensor((1, 1, 4, 256), 1), caches[0][1])]),  # another number of rows
            dict(caches=[(caches[0][0], caches[2][1])]),  # widths differ
            dict(caches=[caches[0], (tensor((1, 1, 8, 256), 9), caches[1][1])]),  # stored differently
            dict(caches=[(caches[0][0], tensor((4000, 1, 64, 256), 2, where="l1"))]),
            dict(positions=tensor((4,), 3)),
        ):
            call = {"caches": caches, "positions": pos, "page_table": table, "rows": 8, **bad}
            try:
                kv.append_kv_rows(call["caches"], call["positions"], call["page_table"], rows=call["rows"])
            except ValueError:
                continue
            raise AssertionError(f"{bad} was accepted")
    print("PASS test_wrapper_builds_one_launch_and_checks_shapes")


if __name__ == "__main__":
    test_rows_land_and_nothing_else_changes()
    test_rows_of_one_tile_do_not_overwrite_each_other()
    test_bad_tables_and_positions_write_nothing()
    test_a_cache_of_one_user_starts_at_block_0()
    test_simulator_catches_wrong_offsets()
    test_wrapper_builds_one_launch_and_checks_shapes()
    print("ALL PASSED")
