#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the sparse top-k of decode: exact for every score distribution and every start threshold.

The four programs that `run_dsa_topk_pipeline` builds run on the host with the real kernel sources
(kernel_sim/dataflow_programs_sim.hpp). The selected positions must be the best 2,048 of each lane, whatever threshold
the lane's previous step, possibly of another user, has left behind.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence
from unittest.mock import MagicMock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()

import ttmx.kernels.dsa_topk_indices as topk  # noqa: E402

SIM = ROOT / "ttmx" / "tests" / "kernel_sim" / "dataflow_programs_sim.hpp"
K = 2048
# Start thresholds of a lane (17-bit): after a short prompt, the lowest, a negative score, zero, and the highest.
THRESHOLDS = (0, 1, 40000, 1 << 16, (1 << 17) - 1)


def sort_key(scores: np.ndarray) -> np.ndarray:
    """The order the kernels use: FP32 without its last 6 mantissa bits, as an unsigned integer."""
    u = scores.astype(np.float32).view(np.uint32)
    return (np.where(u >> 31, ~u, u ^ 0x80000000).astype(np.uint32) >> 6).astype(np.int64)


def best_positions(scores: np.ndarray, k: int = K) -> np.ndarray:
    """Ascending positions of the k best scores; of equal keys the lower positions."""
    return np.sort(np.lexsort((np.arange(len(scores)), -sort_key(scores)))[:k])


def score_cases(n: int, seed: int = 0) -> Dict[str, np.ndarray]:
    """Distributions of n scores that are hard for a radix search with fixed-size buffers."""
    rng = np.random.default_rng(seed)
    smooth = np.exp(rng.normal(size=n) * 0.6)
    rising = np.linspace(1.0, 1.4, n)
    clustered = np.where(np.arange(n) >= n - min(n, 9000), 1.0 + rng.random(n) * 0.4, rng.random(n) * 0.9)
    sparse = np.where(rng.random(n) < 1500 / n, smooth, 0.0)
    return {k: v.astype(np.float32) for k, v in {
        "smooth": smooth,
        "one coarse bin, rising": rising,  # every score is in the bin of the cut, the best ones in the last worker
        "one coarse bin, falling": rising[::-1].copy(),
        "best scores in one cluster": clustered,
        "all equal": np.full(n, 0.75),
        "few distinct values": rng.integers(0, 5, n) * 0.25,
        "mostly zero": sparse,  # fewer than k positive scores: zeros fill up
        "negative": -smooth,
    }.items()}


def scatter(lanes: Sequence[np.ndarray], blocks: int, seed: int = 0):
    """Lay out each lane's scores by physical block: (rows [32, blocks * 64], page table [lanes, blocks])."""
    rng = np.random.default_rng(seed)
    rows = np.zeros((32, blocks * 64), dtype=np.float32)
    table = np.zeros((len(lanes), blocks), dtype=np.int32)
    for b, scores in enumerate(lanes):
        n = -(-len(scores) // 64)
        table[b, :n] = rng.permutation(blocks)[:n]
        padded = np.full(n * 64, 9e9, dtype=np.float32)  # positions past the end must never be used
        padded[: len(scores)] = scores
        rows[b].reshape(-1, 64)[table[b, :n]] = padded.reshape(-1, 64)
    return rows, table


class Pipeline:
    """`run_dsa_topk_pipeline` for B lanes over a pool of `blocks` blocks, compiled for the host."""

    def __init__(self, tmp: Path, B: int, blocks: int, sources: Dict[str, str] = {}) -> None:
        self.B, self.blocks, self.pool = B, blocks, blocks * 64
        self.W = topk.workers_per_lane_for_B(B, max_s=self.pool)
        pages = {  # tensor: (pages, bytes per page)
            "scores": (self.pool // 32, 4096), "pos": (1, B * 4), "table": (B, blocks * 4),
            "coarse": (B * self.W, 4096), "meta": (B, 64), "cand": (B * self.W, topk.MAX_WORKER_CAND * 8),
            "counts": (B * self.W, 64), "idx": (B, K * 4), "len": (B, 64),
        }
        self.sizes = {name: n * -(-size // 64) * 64 for name, (n, size) in pages.items()}
        self.tags = {name: i for i, name in enumerate(pages)}
        t = {name: SimpleNamespace(shape=(1, 1, B, self.pool) if name == "scores" else (B, blocks),
                                   buffer_address=lambda i=i: i) for name, i in self.tags.items()}
        programs = []
        fake = MagicMock()
        fake.CoreCoord.side_effect = lambda x, y: (x, y)
        fake.CBFormatDescriptor.side_effect = lambda index, *a: index
        fake.CBDescriptor.side_effect = lambda total_size, core_ranges, format_descriptors: (
            format_descriptors[0], total_size)
        fake.WriterConfigDescriptor.side_effect = lambda: "BRISC"
        fake.ReaderConfigDescriptor.side_effect = lambda: "NCRISC"
        fake.KernelDescriptor.side_effect = lambda **k: k
        fake.ProgramDescriptor.side_effect = lambda **k: k
        fake.generic_op.side_effect = lambda tensors, program: programs.append(program)
        with patch.object(topk, "ttnn", fake), patch.object(topk, "_is_dram", lambda t: 1):
            topk.run_dsa_topk_pipeline(
                t["scores"], t["pos"], t["table"], t["coarse"], t["meta"], t["cand"], t["counts"], t["idx"], t["len"],
                B=B, K=K, max_blocks=blocks, max_seq_len=self.pool)
        code, calls = [f'#include "{SIM}"\n'], []
        for p, program in enumerate(programs):
            buffers = ", ".join(f"{{{i}, {size}}}" for i, size in program["cbs"])
            for k in program["kernels"]:
                path = Path(k["kernel_source"])
                source = re.sub(r"^#include .*$", "", sources.get(path.name, path.read_text()), flags=re.M)
                space = f"p{p}_{k['config']}"
                code.append(
                    f"namespace {space} {{\n#define COMPILE_FOR_{k['config']}\n"
                    f"constexpr uint32_t ct[] = {{{', '.join(map(str, k['compile_time_args']))}}};\n"
                    f"#define get_compile_time_arg_val(i) ({space}::ct[i])\n{source}\n"
                    f"#undef get_compile_time_arg_val\n#undef COMPILE_FOR_{k['config']}\n}}\n")
                runs = ", ".join("{" + ", ".join(map(str, a)) + "}" for _, a in k["runtime_args"])
                calls.append(f"  for (std::vector<uint32_t> a : std::vector<std::vector<uint32_t>>{{{runs}}}) {{\n"
                             f"    sim::buffers({{{buffers}}}); sim::args = a; {space}::kernel_main(); sim::check_gaps();\n  }}")
            calls.append(f"  std::fprintf(stderr, \"%llu \", (unsigned long long)sim::bytes_read); sim::bytes_read = 0;")
        code.append("int main() {\n  sim::setup();\n  for (size_t n : {" + ", ".join(f"{s}ul" for s in self.sizes.values())
                    + "}) {\n    sim::tensors.emplace_back(n);\n    if (std::fread(sim::tensors.back().data(), 1, n, stdin)"
                      " != n) sim::fail(\"short input\");\n  }\n" + "\n".join(calls)
                    + f"\n  for (int t : {{{self.tags['meta']}, {self.tags['idx']}, {self.tags['len']}}})\n"
                      "    std::fwrite(sim::tensors[t].data(), 1, sim::tensors[t].size(), stdout);\n}\n")
        cpp = tmp / f"topk_{B}_{blocks}_{abs(hash(tuple(sources.values())))}.cpp"
        cpp.write_text("\n".join(code))
        self.exe = cpp.with_suffix("")
        subprocess.run([shutil.which("c++") or "c++", "-std=c++17", "-O2", "-w", str(cpp), "-o", str(self.exe)], check=True)

    def __call__(self, scores: Sequence[np.ndarray], thresholds: Sequence[int], seed: int = 0):
        """One step for lanes with these scores (empty: unused lane). Returns (positions per lane, new thresholds)."""
        rows, table = scatter(scores, self.blocks, seed)
        tiles = rows.reshape(2, 16, -1, 2, 16).transpose(2, 0, 3, 1, 4)
        meta = np.zeros((self.B, 16), dtype=np.uint32)
        meta[:, 3] = thresholds
        data = {"scores": tiles.tobytes(), "pos": np.array([len(s) - 1 for s in scores], dtype=np.int32).tobytes(),
                "meta": meta.tobytes()}
        width = -(-self.blocks * 4 // 64) * 64
        data["table"] = b"".join(row.tobytes().ljust(width, b"\0") for row in table)
        rest = {n: b"\xA5" * size for n, size in self.sizes.items()}  # old data everywhere else
        stdin = b"".join(data.get(n, rest[n]).ljust(size, b"\0") for n, size in self.sizes.items())
        done = subprocess.run([str(self.exe)], input=stdin, capture_output=True, timeout=120)
        if done.returncode:
            raise RuntimeError(done.stderr.decode())
        self.bytes_read = [int(x) for x in done.stderr.split()]
        m, i, _ = np.split(np.frombuffer(done.stdout, dtype=np.uint32),
                           [self.sizes["meta"] // 4, (self.sizes["meta"] + self.sizes["idx"]) // 4])
        lens = np.frombuffer(done.stdout, dtype=np.uint32)[-self.sizes["len"] // 4:].reshape(self.B, 16)[:, 0]
        idx = i.reshape(self.B, K)
        return [idx[b, : lens[b]] for b in range(self.B)], m.reshape(self.B, 16)[:, 3].tolist()


def check(pipe: Pipeline, lanes: List[np.ndarray], thresholds: Sequence[int], what) -> List[int]:
    got, after = pipe(lanes, thresholds)
    for b, scores in enumerate(lanes):
        want = np.arange(len(scores)) if len(scores) <= K else best_positions(scores)
        assert np.array_equal(got[b], want), (what, b, len(got[b]), len(np.setdiff1d(want, got[b])))
    return after


def test_exact_for_every_distribution_and_threshold():
    # (lanes, pool blocks, lengths): one user up to 262K, verify rows, and 8 users; each at the length where today's
    # buffers stop being large enough by construction, and far above it.
    with tempfile.TemporaryDirectory() as tmp:
        for B, blocks, lengths in ((1, 4096, (2049, 32769, 131073, 200_001, 262_144)), (2, 1024, (32_769, 65_000)),
                                   (4, 1024, (65_536,)), (8, 2048, (24_577, 100_000, 131_072))):
            pipe = Pipeline(Path(tmp), B, blocks)
            for n in lengths:
                cases = score_cases(n, seed=n)
                names = list(cases)
                for i, start in enumerate(THRESHOLDS):
                    for first in range(0, len(names), B):
                        lanes = [cases[names[(first + b) % len(names)]] for b in range(B)]
                        if B == 8:
                            lanes[i] = lanes[i][:0]  # an unused lane
                            lanes[(i + 1) % 8] = lanes[(i + 1) % 8][:700]  # a short context
                        check(pipe, lanes, [start] * B, (B, n, start, names[first]))
    print("PASS test_exact_for_every_distribution_and_threshold")


def test_result_does_not_depend_on_the_lanes_past():
    """A lane that served a short prompt, or another long context, gives a long context the same positions."""
    n = 262_144
    cases = score_cases(n)
    with tempfile.TemporaryDirectory() as tmp:
        pipe = Pipeline(Path(tmp), 1, 4096)
        for name in ("smooth", "one coarse bin, rising", "best scores in one cluster"):
            target = cases[name]
            pasts = {"fresh": 0}
            pasts["short prompt"] = check(pipe, [target[:50]], [123], "short")[0]
            for other in cases:
                pasts[other] = check(pipe, [cases[other]], [0], other)[0]
            results = {past: check(pipe, [target], [tau], (name, past))[0] for past, tau in pasts.items()}
            # The threshold it leaves for the next step settles too.
            again = {check(pipe, [target], [tau], "again")[0] for tau in results.values()}
            assert len(again) == 1, (name, results)
    print("PASS test_result_does_not_depend_on_the_lanes_past")


def test_hit_path_still_skips_the_second_scan():
    scores = score_cases(262_144)["smooth"]
    with tempfile.TemporaryDirectory() as tmp:
        pipe = Pipeline(Path(tmp), 1, 4096)
        after = check(pipe, [scores], [0], "miss")
        miss = list(pipe.bytes_read)
        check(pipe, [scores], after, "hit")
        hit = list(pipe.bytes_read)
    assert miss[2] > 1_000_000 and hit[2] < 100_000, (miss, hit)
    print("PASS test_hit_path_still_skips_the_second_scan")


def test_dropping_candidates_is_caught():
    """The old behaviour, keeping the first 2,048 candidates of a worker, must fail these cases."""
    name = "nemochonk_dsa_topk_workers.cpp"
    source = (topk._SRC_DIR / name).read_text()
    old = "if (found > kMaxWorkerCand) {"
    assert source.count(old) == 1
    with tempfile.TemporaryDirectory() as tmp:
        for B, blocks, n in ((1, 4096, 200_001), (8, 2048, 100_000)):
            pipe = Pipeline(Path(tmp), B, blocks, {name: source.replace(old, "if (false) {")})
            scores = score_cases(n)["one coarse bin, rising"]
            got, _ = pipe([scores] * B, [0] * B)
            assert len(np.setdiff1d(best_positions(scores), got[0])) > 100, (B, n)
    print("PASS test_dropping_candidates_is_caught")


if __name__ == "__main__":
    test_exact_for_every_distribution_and_threshold()
    test_result_does_not_depend_on_the_lanes_past()
    test_hit_path_still_skips_the_second_scan()
    test_dropping_candidates_is_caught()
    print("ALL PASSED")
