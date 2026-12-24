#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the wide norm: the bits of `wide_norm_reference.py`, for every shape it is used with.

The kernels run on the host as `NemoChonkWideRMSNorm` launches them (kernel_sim/wide_norm_sim.hpp), with numbers
whose sums depend on the order of the additions. The integer 1 / sqrt is checked for every mantissa.
"""
from __future__ import annotations

import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn
if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()

import ttmx.kernels.d2_wide as wide  # noqa: E402
from ttmx.tests.wide_norm_reference import wide_norm  # noqa: E402

SRC, SIM = wide._KERNELS_DIR, ROOT / "ttmx" / "tests" / "kernel_sim" / "wide_norm_sim.hpp"
FACS = dict(r0=(0.41, 0.35, 0.27), r1=(0.11, 0.6, 0.31), ws=(0.23, 0.47, 0.9), rets=(0.83, 0.61, 0.97))
NAMES = ("s0", "s1", "s2", "delta", "w0", "w1", "out0", "out1")
Case = Tuple[int, int, int, int, bool, int]  # dim, grid x, grid y, rows, write, outputs


def compile_program(program: Dict[str, Any], cores: int, exe: Path, sources: Dict[str, str]) -> None:
    code = [f'#include "{SIM}"\n']
    for space, kernel in zip("rcw", program["kernels"]):
        path = Path(kernel["kernel_source"])
        text = sources.get(path.name, path.read_text())
        text = re.sub(r'#include (<.*>|"(?!nemochonk_).*")', "", text)
        code.append(
            f"namespace {space} {{\nconstexpr uint32_t ct[] = {{{', '.join(map(str, kernel['compile_time_args']))}}};\n"
            f"#define get_compile_time_arg_val(i) ({space}::ct[i])\n{text}\n#undef get_compile_time_arg_val\n}}\n")
    # a header with its own namespace must not end up in the kernel's
    header = '#include "nemochonk_inv_sqrt.h"\n'
    body = "\n".join(code[1:]).replace(header, "")
    buffers = ", ".join(f"{{{i}, {size}}}" for i, size in program["cbs"])
    runtime = ", ".join("{" + ", ".join(map(str, k["runtime_args"][0][1] if k["runtime_args"] else [])) + "}" for k in program["kernels"])
    cpp = exe.with_suffix(".cpp")
    cpp.write_text(code[0] + header + body + f"int main() {{ return sim_run({cores}, {{{buffers}}}, {runtime}, r::kernel_main, c::kernel_main, w::kernel_main); }}\n")
    subprocess.run([shutil.which("c++") or "c++", "-std=c++20", "-O2", "-w", "-ffp-contract=off", "-pthread", f"-I{SRC}",
                    str(cpp), "-o", str(exe)], check=True)


class Norm:
    """One shape of the op, compiled for the host."""

    def __init__(self, tmp: Path, case: Case, sources: Dict[str, str] = {}) -> None:
        dim, gx, gy, rows, write, outs = self.case = case
        fake = MagicMock()
        fake.CoreCoord.side_effect = lambda x, y: SimpleNamespace(x=x, y=y)
        fake.CBFormatDescriptor.side_effect = lambda index, *a: index
        fake.CBDescriptor.side_effect = lambda total_size, core_ranges, format_descriptors: (format_descriptors[0], total_size)
        fake.KernelDescriptor.side_effect = fake.ProgramDescriptor.side_effect = lambda **k: k
        programs: List[Dict[str, Any]] = []
        fake.generic_op.side_effect = lambda tensors, program: programs.append(program)
        tensors = {n: MagicMock(**{"buffer_address.return_value": i, "padded_shape": (1,)}) for i, n in enumerate(NAMES)}
        with patch.object(wide, "ttnn", fake):
            op = wide.NemoChonkWideRMSNorm(
                MagicMock(worker_core_from_logical_core=lambda c: c), dim=dim, rows=rows, do_write=write, num_outs=outs, eps=1e-5,
                grid_x=gx, grid_y=gy, out_fp32=True)
            options: Dict[str, Any] = dict(delta=tensors["delta"], write_facs=(FACS["ws"], FACS["rets"])) if write else {}
            if outs == 2:
                options.update(w1=tensors["w1"], out1=tensors["out1"], r1_facs=FACS["r1"])
            op.run([tensors[n] for n in NAMES[:3]], tensors["w0"], tensors["out0"], FACS["r0"], **options)
        self.exe = tmp / f"norm{abs(hash((case, tuple(sources.values()))))}"
        compile_program(programs[0], gx * gy, self.exe, sources)

    def __call__(self, data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Rows in use of the streams and outputs after one run, or an error."""
        dim, *_, rows, _, _ = self.case
        flat = [tiles(data[n]).tobytes() for n in NAMES]
        head = struct.pack(f"<{1 + len(flat)}I", len(flat), *(len(f) // 4 for f in flat))
        done = subprocess.run([str(self.exe)], input=head + b"".join(flat), capture_output=True, timeout=600)
        if done.returncode:
            raise RuntimeError(done.stdout[-200:].decode(errors="replace"))
        words = np.frombuffer(done.stdout, dtype=np.uint32).reshape(len(NAMES), -1)
        return {n: untile(words[i], dim)[:rows] for i, n in enumerate(NAMES)}


def reference(case: Case, data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    _, gx, gy, rows, write, outs = case
    got = wide_norm({n: torch.from_numpy(data[n][:rows]) for n in NAMES[:6]}, gx * gy, FACS["r0"],
                    FACS["r1"] if outs == 2 else None, (FACS["ws"], FACS["rets"]) if write else None)
    return {n: x.numpy().view(np.uint32) for n, x in got.items()}


def tiles(rows: np.ndarray) -> np.ndarray:
    return rows.reshape(2, 16, -1, 2, 16).transpose(2, 0, 3, 1, 4)


def untile(flat: np.ndarray, dim: int) -> np.ndarray:
    return flat.reshape(dim // 32, 2, 2, 16, 16).transpose(1, 3, 0, 2, 4).reshape(32, dim)


def random_data(dim: int, seed: int) -> Dict[str, np.ndarray]:
    """Streams with a few large columns, as real ones have; rows of very different size; one row of zeros."""
    rng = np.random.default_rng(seed)
    data = {}
    for n in NAMES:
        x = rng.normal(size=(32, dim)) * np.exp(rng.normal(size=dim) * 1.5) * 10.0 ** rng.integers(-3, 3, size=(32, 1))
        if n[0] in "sd":
            x[3] = 0.0
        if n[0] == "w":
            x[1:] = np.nan  # a weight has one row
        data[n] = x.astype(np.float32)
    return data


def different(got: Dict[str, np.ndarray], want: Dict[str, np.ndarray], outs: int) -> Optional[str]:
    for n in ("s0", "s1", "s2", "out0", "out1")[: 3 + outs]:
        bad = np.argwhere(got[n] != want[n])
        if len(bad):
            return f"{n}: {len(bad)} values, first at {bad[0].tolist()}"
    return None


CASES: Tuple[Case, ...] = (
    *((512, 4, 2, rows, write, outs) for rows in (1, 4, 5, 8, 13, 16, 17, 32) for write, outs in ((False, 1), (True, 2))),
    *((3072, 8, 4, rows, write, outs) for rows in (1, 8) for write, outs in ((True, 1), (True, 2))),
    (768, 8, 3, 1, False, 1), (768, 8, 3, 4, False, 1), (768, 8, 3, 8, False, 1), (3072, 8, 4, 1, False, 2),
)


def test_same_bits_as_the_reference() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            norm = Norm(Path(tmp), case)
            for seed in range(3):
                data = random_data(case[0], seed)
                want = reference(case, data)
                assert not np.isnan(want["out0"].view(np.float32)).any() and want["out0"].any()
                assert (problem := different(norm(data), want, case[-1])) is None, (case, seed, problem)


def test_inv_sqrt_for_every_mantissa() -> None:
    """Even and odd exponents, all of them; and the smallest and largest exponents."""
    code = r"""
#include "nemochonk_inv_sqrt.h"
#include <cmath>
#include <cstdio>
#include <cstring>
int main() {
    const int exponents[] = {126, 127, 1, 2, 253, 254};
    for (int e : exponents)
        for (uint32_t m = 0; m < (1u << 23); ++m) {
            const uint32_t x = uint32_t(e) << 23 | m;
            float f; std::memcpy(&f, &x, 4);
            volatile float root = std::sqrt(f), one = 1.0f, inverse = one / root;
            uint32_t want; float g = inverse; std::memcpy(&want, &g, 4);
            if (nemochonk::inv_sqrt_bits(x) != want) { std::printf("%08x\n", x); return 1; }
        }
}"""
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = Path(tmp) / "inv.cpp", Path(tmp) / "inv"
        cpp.write_text(code)
        subprocess.run([shutil.which("c++") or "c++", "-std=c++17", "-O2", f"-I{SRC}", str(cpp), "-o", str(exe)], check=True)
        done = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stdout


def test_broken_variants_are_caught() -> None:
    compute, writer, reader = (f"nemochonk_wide_norm_{part}.cpp" for part in ("compute", "writer", "reader"))
    variants = (
        ("odd columns first", compute, "sum = sum + even;\n            sum = sum + odd;", "sum = sum + odd;\n            sum = sum + even;"),
        ("faces one after the other", compute, "even = even + right_even;", "even = right_even;"),
        ("no rotation", compute, "sum = sfpi::subvec_shflror1(sum);", ""),
        ("cores out of order", compute, "a = a + b;\n            a = a + c;", "a = a + c;\n            a = a + b;"),
        ("groups of cores start again", compute, "a = before + a;", ""),
        ("no eps", compute, "a = a + ckernel::sfpu::Converter::as_float(eps);", ""),
        ("odd users lost", compute, "sfpi::dst_reg[at(0, right) + 1] = b;", ""),
        ("rows above 4 left out", compute, "kRows > 12 ? 8 : 2 * ((kRows + 3) / 4)", "2"),
        ("wrong column", writer, "kSumColumn = 14", "kSumColumn = 12"),
        ("all cores in one row", writer, "partial_l1 + fp32_row_off(cid)", "partial_l1 + fp32_row_off(cid & 15u)"),
        ("does not wait for the cores", writer, "noc_semaphore_wait(sem_reduce_ptr, kNumCores);", "noc_semaphore_wait(sem_reduce_ptr, 1);"),
        ("mean read too early", writer, "cb_wait_front(cb_mean, 1);", ""),
        ("users above 16 lost", writer, "if constexpr (kM > 16u) {", "if constexpr (false) {"),
        ("scalars after the push", reader, "    cb_push_back(6, kNumScalars);\n", ""),
    )
    case = (1024, 8, 4, 20, True, 2)  # one tile per core, 32 cores, users in both halves
    data = random_data(case[0], 7)
    with tempfile.TemporaryDirectory() as tmp:
        assert different(Norm(Path(tmp), case)(data), reference(case, data), 2) is None
        for name, file, old, new in variants:
            text = (SRC / file).read_text()
            assert text.count(old) >= 1, name
            broken = (1024, 8, 4, 8, True, 2) if name == "rows above 4 left out" else case
            want = reference(broken, data)
            norm = Norm(Path(tmp), broken, {file: text.replace(old, new)})
            for _ in range(20):  # a race needs more than one run
                try:
                    if different(norm(data), want, 2):
                        break
                except RuntimeError as exc:
                    assert "FAIL" in str(exc), exc
                    break
            else:
                raise AssertionError(f"not noticed: {name}")


def main() -> int:
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print(f"PASS {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
