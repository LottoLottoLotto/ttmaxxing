#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Protocol and buffer checks for the batched expert kernel (`TTMX_EXPERT_BATCH`), without a device.

The kernel source itself runs on the host in kernel_sim/expert_batches_sim.cpp, which reports deadlocks, pushes that
wrap mid-buffer, reads of unwritten tiles and wrong output tiles.
"""
from __future__ import annotations

import itertools
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: E402,F401  (installs the ttnn stub)
from ttmx.kernels.grouped_experts import EXPERT_BATCH_SIZES, NemoChonkExpertBatches, expert_batch, expert_rows  # noqa: E402

KERNEL = ROOT / "ttmx" / "kernels" / "src" / "nemochonk_expert_batches.cpp"
SIM = ROOT / "ttmx" / "tests" / "kernel_sim" / "expert_batches_sim.cpp"
REAL, TINY = (24, 32), (8, 16)  # latent and hidden tiles


def weight_pages(dims, cap: int) -> int:
    return NemoChonkExpertBatches.plan_buffers(*dims, cap, 1088)[1][0]


def build(tmp: Path, dims, cap: int, source: str, rows: bool = False) -> Path:
    """Compile the kernel, minus its device headers, into the simulator."""
    kernel = tmp / "kernel.inc"
    kernel.write_text(re.sub(r'^#include .*$', "", source, flags=re.M))
    exe = tmp / f"sim_{dims[0]}_{cap}_{rows}"
    subprocess.run(
        [shutil.which("c++") or "c++", "-std=c++17", "-O1", "-w", "-pthread", f'-DSIM_KERNEL="{kernel}"',
         f"-DSIM_LATENT={dims[0]}", f"-DSIM_HIDDEN={dims[1]}", f"-DSIM_CAP={cap}",
         f"-DSIM_ROWS={int(rows)}", str(SIM), "-o", str(exe)],
        check=True,
    )
    return exe


def simulate(exe: Path, dims, cap: int, workers: int, counts) -> str:
    groups = [str(e) for e, n in enumerate(counts) for _ in range(n)]
    done = subprocess.run([str(exe), str(weight_pages(dims, cap)), str(workers), *groups],
                          capture_output=True, text=True, timeout=600)
    return done.stdout.strip() or f"exit {done.returncode}"


def cases(cap: int):
    rng = random.Random(cap)
    yield "no groups", []
    yield "one group", [0, 1]
    yield "full batches", [cap, 0, cap]
    yield "short batch", [0, max(1, cap - 1)]
    yield "more groups than a batch", [2 * cap + 1]
    yield "mixed", [rng.choice((0, 1, 1, 2, 3, cap, cap + 1, 3 * cap - 1)) for _ in range(12)]


def test_kernel_protocol():
    source = KERNEL.read_text()
    with tempfile.TemporaryDirectory() as tmp:
        for dims, cap, rows in itertools.product((TINY, REAL), EXPERT_BATCH_SIZES, (False, True)):
            exe = build(Path(tmp), dims, cap, source, rows)
            for name, counts in cases(cap):
                for workers in (1, 3, 110):
                    got = simulate(exe, dims, cap, workers, counts)
                    assert got == "OK", f"{dims}, batch {cap}, rows={rows}, {name}, {workers} cores: {got}"
    print("PASS test_kernel_protocol")


def test_simulator_catches_broken_protocols():
    source, cap = KERNEL.read_text(), 4
    mutations = {
        "short pop": ("cb_pop_front(cb_y, cap)", "cb_pop_front(cb_y, n)"),
        "no end marker": ("send_batch(cb_batch_t, 0, 0);", ""),
        "push of n groups": ("cb_push_back(cb_x, cap * latent);", "cb_push_back(cb_x, n * latent);"),
        "h indexed by order": ("g * hidden + column)", "g * hidden + i)"),
        "input popped early": ("cb_wait_front(cb_route, cap);",
                               "cb_wait_front(cb_route, cap); cb_pop_front(cb_x, cap * latent);"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, (old, new) in mutations.items():
            assert source.count(old) == 1, name
            exe = build(Path(tmp), TINY, cap, source.replace(old, new))
            assert simulate(exe, TINY, cap, 1, [3, 1]).startswith("FAIL"), f"{name} went unnoticed"
        old = "cb_block, cb_y>(cap);"
        assert source.count(old) == 1
        exe = build(Path(tmp), TINY, cap, source.replace(old, "cb_block, cb_y>(n);"), rows=True)
        assert simulate(exe, TINY, cap, 1, [3, 1]).startswith("FAIL"), "untilize of a short batch went unnoticed"
    print("PASS test_simulator_catches_broken_protocols")


def test_buffers_fit_and_never_wrap_mid_column():
    for cap in EXPERT_BATCH_SIZES:
        for rows in (False, True):
            pages = NemoChonkExpertBatches.plan_buffers(*REAL, cap, 1088, rows)
            assert pages[1][0] == 96
            shared = pages.pop(8, (0, 0))
            assert shared[0] * shared[1] == rows * pages[0][0] * pages[0][1]
            assert sum(n * size for n, size in pages.values()) <= NemoChonkExpertBatches.L1_BUDGET
    try:
        NemoChonkExpertBatches.plan_buffers(*REAL, 16, 1088)
    except ValueError as e:
        assert "L1" in str(e)
    else:
        raise AssertionError("16 groups do not fit in L1")
    print("PASS test_buffers_fit_and_never_wrap_mid_column")


def test_flag():
    for raw, want in ((None, 0), ("", 0), ("0", 0), ("4", 4), (" 8 ", 8)):
        env = {} if raw is None else {"TTMX_EXPERT_BATCH": raw}
        with patch.dict(os.environ, env):
            if raw is None:
                os.environ.pop("TTMX_EXPERT_BATCH", None)
            assert expert_batch() == want
    for raw in ("3", "16", "on"):
        with patch.dict(os.environ, {"TTMX_EXPERT_BATCH": raw}):
            try:
                expert_batch()
            except ValueError:
                continue
        raise AssertionError(f"{raw!r} was accepted")
    with patch.dict(os.environ, {"TTMX_EXPERT_BATCH": "4", "TTMX_EXPERT_ROWS": "1"}):
        assert expert_rows()
        os.environ["TTMX_EXPERT_BATCH"] = "0"
        try:
            expert_rows()
        except ValueError:
            pass
        else:
            raise AssertionError("TTMX_EXPERT_ROWS without a batch size must not be ignored silently")
    print("PASS test_flag")


def test_server_refuses_a_batch_of_8():
    """The adapter must stop before it takes the chips, with a message that names the value to use."""
    from ttmx.models.nemochonk import adapter

    class Started(Exception):
        pass

    def start(batch: str, rows: str = "0") -> None:
        env = {"TTMX_EXPERT_BATCH": batch, "TTMX_EXPERT_ROWS": rows, "NEMOCHONK_PRECISION": "release"}
        with patch.dict(os.environ, env), patch.object(adapter, "ChipLockManager", side_effect=Started):
            adapter.NemoChonkAdapter("model", "stock", "k1", device_group=MagicMock())

    for batch, rows in (("0", "0"), ("2", "0"), ("4", "0"), ("4", "1")):
        try:
            start(batch, rows)
        except Started:
            continue
        raise AssertionError(f"batch {batch} did not start")
    for batch, rows, message in (("8", "0", "use TTMX_EXPERT_BATCH=4"), ("0", "1", "TTMX_EXPERT_ROWS needs")):
        try:
            start(batch, rows)
        except ValueError as e:
            assert message in str(e), e
            continue
        raise AssertionError(f"batch {batch}, rows {rows} was accepted")
    print("PASS test_server_refuses_a_batch_of_8")


def test_mutation_server_check():
    with patch("ttmx.models.nemochonk.adapter.check_server_expert_flags", lambda: None):
        try:
            test_server_refuses_a_batch_of_8()
        except BaseException as e:
            assert type(e).__name__ == "Started", e
            print("PASS test_mutation_server_check")
            return
    raise AssertionError("mutation not caught")


if __name__ == "__main__":
    test_kernel_protocol()
    test_simulator_catches_broken_protocols()
    test_buffers_fit_and_never_wrap_mid_column()
    test_flag()
    test_server_refuses_a_batch_of_8()
    test_mutation_server_check()
    print("ALL PASSED")
