#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for sampled batched decode without the full logit readback (`TTMX_BATCHED_MINP`).

The real kernels run on the host (kernel_sim/logit_kernels_sim.cpp) on generated logits; the tokens drawn from their
output must be the ones drawn from the full logits, for every row, whatever the other rows ask for.
"""
from __future__ import annotations

import math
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
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn

import ttmx.kernels.d3_ops as d3_ops  # noqa: E402
import ttmx.models.nemochonk.batched_runner as batched_runner  # noqa: E402
import ttmx.models.nemochonk.spec_runner as spec_runner  # noqa: E402
from ttmx.blocks import spec_sample as sampling  # noqa: E402
from ttmx.blocks.spec_dispatch import execute_spec_decode_step  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402
from ttmx.core.lookup_drafter import DraftDepthPolicy, DraftStats, SuffixLookupDrafter  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402

SRC = ROOT / "ttmx" / "kernels" / "src"
SIM = ROOT / "ttmx" / "tests" / "kernel_sim" / "logit_kernels_sim.cpp"
CHIPS, SHARD, MARGIN = 4, d3_ops.VOCAB_SHARD, 5.5
TILES = SHARD // 32


def build(tmp: Path, kernel: str, ct_args, source: str = "") -> Path:
    text = re.sub(r"^#include .*$", "", source or (SRC / kernel).read_text(), flags=re.M)
    tag = f"{kernel}_{abs(hash((text, tuple(ct_args))))}"
    (tmp / f"{tag}.inc").write_text(text)
    subprocess.run(
        [shutil.which("c++") or "c++", "-std=c++17", "-O1", "-w", f'-DSIM_KERNEL="{tmp / tag}.inc"',
         f"-DSIM_CT_ARGS={','.join(map(str, ct_args))}", str(SIM), "-o", str(tmp / tag)], check=True)
    return tmp / tag


def descriptor(op, *tensors):
    """The program the wrapper builds: (compile-time args, CB bytes by index, runtime args of core 0)."""
    made = {}
    fake = MagicMock()
    fake.KernelDescriptor.side_effect = lambda **k: made.update(k) or MagicMock()
    fake.CBFormatDescriptor.side_effect = lambda index, *a: index
    cbs = {}
    fake.CBDescriptor.side_effect = lambda total_size, core_ranges, format_descriptors: cbs.update(
        {format_descriptors[0]: total_size})
    fake.CoreCoord.side_effect = lambda x, y: SimpleNamespace(x=x, y=y)
    with patch.object(d3_ops, "ttnn", fake), patch.object(d3_ops, "_is_dram", lambda t: 1):
        op(fake, *tensors)
    return made["compile_time_args"], [cbs.get(i, 0) for i in range(4)], made["runtime_args"][0][1]


def tiles_of(logits: torch.Tensor) -> bytes:
    """[rows, V] -> the bytes of its FP32 tiles [1, V / 32] (unused rows are NaN: no kernel may read them)."""
    full = torch.full((32, logits.shape[1]), float("nan"))
    full[: logits.shape[0]] = logits
    faces = full.reshape(2, 16, -1, 2, 16).permute(2, 0, 3, 1, 4)  # tile, face row, face column, row, column
    return faces.contiguous().numpy().tobytes()


def run_sim(exe: Path, cores: int, cbs, out_bytes: int, args, data: bytes) -> bytes:
    done = subprocess.run([str(exe), str(cores), *map(str, cbs), str(out_bytes), *map(str, args)], input=data,
                          capture_output=True, timeout=600)
    if done.returncode:
        raise RuntimeError(done.stderr.decode())
    return done.stdout


class MinPKernel:
    def __init__(self, tmp: Path, rows: int, grid=(8, 4), source: str = "") -> None:
        def make(fake, *_):
            device = SimpleNamespace(worker_core_from_logical_core=lambda c: c)
            op = d3_ops.NemoChonkShardMinPFilter(device, vocab_shard=SHARD, rows=rows, margin=MARGIN,
                                                 grid_x=grid[0], grid_y=grid[1])
            op._build(SimpleNamespace(buffer_address=lambda: 1), SimpleNamespace(buffer_address=lambda: 2))
        ct, self.cbs, args = descriptor(make)
        self.rows, self.cores, self.args = rows, grid[0] * grid[1], args[1:]
        self.exe = build(tmp, "nemochonk_shard_minp.cpp", ct, source)

    def __call__(self, logits: torch.Tensor):
        """[rows, V over all chips] -> [chip][row][256] integers."""
        out = []
        for shard in logits.split(SHARD, dim=1):
            raw = run_sim(self.exe, self.cores, self.cbs, self.rows * 1024, self.args, tiles_of(shard))
            out.append(torch.frombuffer(bytearray(raw), dtype=torch.int32).reshape(self.rows, 256).tolist())
        return out


def make_logits(rows: int, seed: int) -> torch.Tensor:
    """Peaked rows with a few to a few dozen tokens within the margin, some exactly tied."""
    g = torch.Generator().manual_seed(seed)
    lg = torch.randn((rows, CHIPS * SHARD), generator=g) - 6.0
    for r in range(rows):
        hot = torch.randint(0, lg.shape[1], (4 + 6 * r,), generator=g)
        lg[r, hot] = 12.0 - torch.rand((len(hot),), generator=g) * 6.0
    lg[0, 70000] = lg[0, 5] = 20.0  # the maximum is on two chips
    return lg


def draw_dense(logits, sc, pos):
    p = sampling.filter_logits_to_probs(
        logits, temperature=sc.temperature, top_p=sc.top_p, min_p=sc.min_p, top_k=sc.top_k)
    return sampling.sample_position_keyed(p, seed=sc.seed, abs_pos=pos)


def test_kernel_finds_every_candidate():
    with tempfile.TemporaryDirectory() as tmp:
        for rows, grid in ((1, (8, 2)), (4, (8, 2)), (2, (8, 4)), (4, (8, 4)), (8, (8, 4)), (16, (8, 4))):
            logits = make_logits(rows, seed=rows)
            got = d3_ops.decode_minp_rows(MinPKernel(Path(tmp), rows, grid)(logits), rows, MARGIN)
            for r, row in enumerate(got):
                want = (logits[r] >= logits[r].max() - MARGIN).nonzero().flatten().tolist()
                found = dict(zip(row.ids, row.values))
                assert not row.overflow and row.top1 == int(logits[r].argmax())
                assert set(want) <= set(found) and all(found[i] == logits[r, i].item() for i in found)
    print("PASS test_kernel_finds_every_candidate")


def test_overflow_is_reported_per_row():
    logits = make_logits(8, seed=1)
    logits[3, :400] = 11.5  # more than 126 candidates on chip 0
    logits[5, SHARD:2 * SHARD] = -8.0
    logits[5, SHARD:SHARD + 400] = -1.0  # chip 1 overflows too, but all of it is far below the row's maximum
    with tempfile.TemporaryDirectory() as tmp:
        rows = d3_ops.decode_minp_rows(MinPKernel(Path(tmp), 8)(logits), 8, MARGIN)
    assert [r for r, row in enumerate(rows) if row.overflow] == [3]
    assert all(row.top1 == int(logits[r].argmax()) for r, row in enumerate(rows))
    print("PASS test_overflow_is_reported_per_row")


def test_logit_row_kernel():
    logits = make_logits(8, seed=2)
    with tempfile.TemporaryDirectory() as tmp:
        for row in (0, 7, 5):
            ct, cbs, args = descriptor(lambda fake, *_: d3_ops.NemoChonkLogitRow().run(
                SimpleNamespace(shape=(1, 1, 8, SHARD), buffer_address=lambda: 1), row,
                SimpleNamespace(buffer_address=lambda: 2)))
            raw = run_sim(build(Path(tmp), "nemochonk_logit_row.cpp", ct), d3_ops.NemoChonkLogitRow.CORES, cbs,
                          SHARD * 4, args[1:], tiles_of(logits[:, :SHARD]))
            assert torch.equal(torch.frombuffer(bytearray(raw), dtype=torch.float32), logits[row, :SHARD])
        full = torch.randn((32, SHARD))  # rows 16..31 are in the lower faces
        ct, cbs, args = descriptor(lambda fake, *_: d3_ops.NemoChonkLogitRow().run(
            SimpleNamespace(shape=(1, 1, 32, SHARD), buffer_address=lambda: 1), 21,
            SimpleNamespace(buffer_address=lambda: 2)))
        raw = run_sim(build(Path(tmp), "nemochonk_logit_row.cpp", ct), d3_ops.NemoChonkLogitRow.CORES, cbs,
                      SHARD * 4, args[1:], tiles_of(full))
        assert torch.equal(torch.frombuffer(bytearray(raw), dtype=torch.float32), full[21])
    print("PASS test_logit_row_kernel")


def test_candidates_suffice():
    def ok(values=(10.0, 9.0, 8.0, 3.0), **sc) -> bool:
        return sampling.candidates_suffice(values, SamplingConfig(**{"temperature": 1.0, "min_p": 0.005, **sc}), MARGIN)

    assert ok() and ok(temperature=0.3, top_p=0.0, min_p=0.01)
    assert not ok(min_p=0.0)
    assert not ok(min_p=0.001)  # reaches past the margin
    assert not ok(temperature=1.5)  # so does a high temperature
    assert not ok(top_p=0.9)  # needs the whole distribution
    assert ok(top_k=3, min_p=0.0) and ok(top_k=3, top_p=0.9)  # the three best are certain
    assert not ok(top_k=4, min_p=0.0)  # 3.0 is outside the margin: another chip may hide a better token
    assert not ok(top_k=4, top_p=0.9) and ok(top_k=4)  # min_p removes what is uncertain
    print("PASS test_candidates_suffice")


def reference_filter(logits: torch.Tensor, sc: SamplingConfig) -> dict:
    """temperature, top_k, top_p, min_p, one after the other, in plain Python: {token: probability}."""
    order = sorted(range(len(logits)), key=lambda i: (-logits[i].item(), i))
    if sc.top_k > 0:
        order = order[: sc.top_k]
    weight = [math.exp((logits[i].item() - logits[order[0]].item()) / sc.temperature) for i in order]
    probs = [w / math.fsum(weight) for w in weight]
    kept, before = [], 0.0
    for i, p in zip(order, probs):
        if not 0.0 < sc.top_p < 1.0 or before <= sc.top_p:
            kept.append((i, p))
        before += p
    kept = [(i, p) for i, p in kept if p >= sc.min_p * probs[0]]
    total = math.fsum(p for _, p in kept)
    return {i: p / total for i, p in kept}


def test_filter_order_and_top_k():
    g = torch.Generator().manual_seed(7)
    for trial in range(40):
        logits = torch.randn((400,), generator=g) * 2
        logits[torch.randint(0, 400, (30,), generator=g)] = 4.0  # ties at the top, cut by small top_k
        for top_k in (0, 1, 2, 7, 40, 399, 400, 5000):
            for top_p, min_p in ((1.0, 0.0), (0.8, 0.0), (1.0, 0.05), (0.8, 0.05), (0.3, 0.2)):
                sc = SamplingConfig(temperature=0.7 + trial % 3 * 0.4, top_k=top_k, top_p=top_p, min_p=min_p)
                kw = dict(temperature=sc.temperature, top_k=top_k, top_p=top_p, min_p=min_p)
                dense = sampling.filter_logits_to_probs(logits, **kw)
                want = reference_filter(logits, sc)
                assert set(dense.nonzero().flatten().tolist()) == set(want), kw
                assert all(abs(dense[i].item() - p) < 1e-5 for i, p in want.items())
                perm = torch.randperm(400, generator=g)
                ids, probs = sampling.filter_sparse_to_probs(perm, logits[perm], **kw)
                assert ids.tolist() == sorted(want)
                if 0 < top_k < 400:
                    assert torch.equal(dense[ids], probs), "both paths must compute the same bits"
    print("PASS test_filter_order_and_top_k")


class FakeRunner:
    """step_batched over given logits [B, V]; `read` runs the real `_read_picks` and `_pick` on the real kernels' output."""

    batch_buckets = (2, 4, 8)
    MINP_MARGIN = MARGIN
    _trace_names: dict = {}
    drafts = None
    last_step_traced = True

    def __init__(self, logits: torch.Tensor, use_minp: bool, kernel=None) -> None:
        self.logits, self.use_minp, self.kernel, self.dense_reads = logits, use_minp, kernel, []

    def step_batched(self, B, sids, tids, poss, *, block_tables, return_logits=False, row_sampling=None, **_):
        assert B == self.logits.shape[0]
        if not self.use_minp:
            return self.logits.argmax(-1).tolist(), self.logits if return_logits else None
        raw = self.kernel(self.logits)
        fake = MagicMock()
        fake.get_device_tensors.side_effect = lambda t: t
        fake.to_torch.side_effect = lambda t: torch.tensor(t)
        runner = object.__new__(batched_runner.NemoChonkBatchedRunner)
        runner.bufs = {B: {"pick_out": raw}}
        runner._read_logit_row = lambda B, row: self.dense_reads.append(row) or self.logits[row]
        with patch.object(batched_runner, "ttnn", fake):
            picks = runner._read_picks(B)
            return [p.top1 for p in picks], [
                runner._pick(B, r, picks, sc) if sc is not None else None for r, sc in enumerate(row_sampling)]


def test_mixed_requests_get_the_tokens_of_the_full_logits():
    requests = [
        SamplingConfig(temperature=0.0),
        SamplingConfig(temperature=1.0, min_p=0.005, seed=11),
        SamplingConfig(temperature=1.0, min_p=0.005, top_p=0.9, seed=12),  # full logits
        SamplingConfig(temperature=0.7, min_p=0.01, seed=13),  # row 3 overflows
        SamplingConfig(temperature=1.0, min_p=0.0, seed=14),  # full logits
        SamplingConfig(temperature=0.8, min_p=0.005, seed=15),
        SamplingConfig(temperature=1.0, min_p=0.0, top_k=3, top_p=0.9, seed=16),  # candidates suffice
        SamplingConfig(temperature=2.0, min_p=0.005, seed=17),  # full logits
    ]
    with tempfile.TemporaryDirectory() as tmp:
        kernel = MinPKernel(Path(tmp), 8)
        drawn = set()
        for step in range(6):
            logits = make_logits(8, seed=100 + step)
            logits[3, :400] = 11.5
            cmd = StepCmd(mode="plain", slot_ids=tuple(range(8)), token_ids=(1,) * 8,
                          logical_pos=tuple(50 * s + step for s in range(8)),
                          block_tables=tuple((s + 1,) for s in range(8)), sampling=tuple(requests))
            tokens = {}
            for use_minp in (False, True):
                ad = object.__new__(NemoChonkAdapter)
                ad._solo_active, ad.runner = False, None
                ad._release_dangling_solo_traces = lambda: None
                ad._batched = FakeRunner(logits, use_minp, kernel)
                tokens[use_minp] = ad.decode_step(cmd).emitted_tokens
            assert tokens[False] == tokens[True], (step, tokens)
            assert ad._batched.dense_reads == [2, 3, 4, 7], ad._batched.dense_reads
            for s, sc in enumerate(requests):
                want = int(logits[s].argmax()) if sc.temperature == 0 else draw_dense(logits[s], sc, 50 * s + step)
                assert tokens[True][s] == (want,)
                drawn.add((s, want != int(logits[s].argmax())))
    assert any(other for _, other in drawn), "every draw was the argmax; the test shows nothing"
    print("PASS test_mixed_requests_get_the_tokens_of_the_full_logits")


class OneUser:
    """The parts of NemoChonkSpecRunner that a plain step uses, on the real 1-row kernel's output."""

    _minp_margin = MARGIN
    _row_reader = spec_runner.NemoChonkSpecRunner._row_reader

    def __init__(self, logits: torch.Tensor, kernel) -> None:
        self.logits, self.kernel, self.dense_reads = logits, kernel, 0

    def _read_logit_row(self, logits, row):
        self.dense_reads += 1
        return logits[row]

    def step_m1(self, tok, pos, sampling=None):
        rows = d3_ops.decode_minp_rows(self.kernel(self.logits), 1, MARGIN)
        return rows[0].top1, self._row_reader(rows, self.logits, sampling)


def test_one_user_gets_the_tokens_it_gets_in_a_batch():
    """top_p used to be cut from renormalized candidates for a single user, and from all tokens in a batch."""
    flat = make_logits(1, seed=200)
    ids = torch.arange(1000, 1060)
    flat[0, ids] = 20.0 - torch.arange(60) * 0.08  # many plausible tokens, so that top_p cuts among them
    flat[0, 5000:9000] = 14.0  # and a tail outside the candidates that still holds probability
    old_differs = 0
    with tempfile.TemporaryDirectory() as tmp:
        kernel = MinPKernel(Path(tmp), 1, grid=(8, 2))
        for logits in (flat, make_logits(1, seed=201)):
            for top_p, top_k in ((1.0, 0), (0.95, 0), (0.9, 0), (0.5, 0), (1.0, 4), (0.9, 4), (0.9, 500)):
                for seed in range(12):
                    sc = SamplingConfig(temperature=1.0, min_p=0.005, top_p=top_p, top_k=top_k, seed=seed, spec_k=0)
                    user = OneUser(logits, kernel)
                    (tok,), *_ = execute_spec_decode_step(
                        user, SuffixLookupDrafter(), DraftDepthPolicy(), DraftStats(), cur_tok=1, cur_pos=77,
                        max_seq_len=4096, sampling=sc)
                    batched = object.__new__(NemoChonkAdapter)
                    batched._batched = FakeRunner(logits, use_minp=False)
                    assert tok == batched._pick_token(0, -1, logits, sc, 77) == draw_dense(logits[0], sc, 77)
                    # the peaked row has only two tokens within the margin, so its four best are not certain
                    four_known = top_k == 4 and logits is flat
                    assert user.dense_reads == (top_p < 1.0 and not four_known), (top_p, top_k)
                    if top_k:
                        continue
                    row = d3_ops.decode_minp_rows(kernel(logits), 1, MARGIN)[0]
                    kept, probs = sampling.filter_sparse_to_probs(row.ids, row.values, 1.0, top_p, 0.005)
                    old_differs += sampling.sample_position_keyed_sparse(kept, probs, seed, 77) != tok
    assert old_differs > 0, "no case where the old single-user cut gave another token"
    print("PASS test_one_user_gets_the_tokens_it_gets_in_a_batch")


def test_simulator_catches_the_old_row_limit():
    source = (SRC / "nemochonk_shard_minp.cpp").read_text()
    for old, new in (("kThreshBytes);", "16);"), ("(kM * 8u + 31u) & ~31u);", "32);")):  # sizes for 4 rows
        assert source.count(old) == 1
        with tempfile.TemporaryDirectory() as tmp:
            logits = make_logits(8, seed=3)
            try:
                rows = d3_ops.decode_minp_rows(MinPKernel(Path(tmp), 8, source=source.replace(old, new))(logits), 8, MARGIN)
            except RuntimeError:
                continue
            assert any(row.top1 != int(logits[r].argmax()) or not set(
                (logits[r] >= logits[r].max() - MARGIN).nonzero().flatten().tolist()) <= set(row.ids)
                for r, row in enumerate(rows)), f"{old} -> {new} went unnoticed"
    print("PASS test_simulator_catches_the_old_row_limit")


if __name__ == "__main__":
    assert math.isclose(MARGIN, batched_runner.NemoChonkBatchedRunner.MINP_MARGIN)
    test_kernel_finds_every_candidate()
    test_overflow_is_reported_per_row()
    test_logit_row_kernel()
    test_candidates_suffice()
    test_filter_order_and_top_k()
    test_mixed_requests_get_the_tokens_of_the_full_logits()
    test_one_user_gets_the_tokens_it_gets_in_a_batch()
    test_simulator_catches_the_old_row_limit()
    print("ALL PASSED")
