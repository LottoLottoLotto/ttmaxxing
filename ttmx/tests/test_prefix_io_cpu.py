#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of `prefix_io.py`: what a save reads from four chips and what a resume writes back.

A device tensor is an array of pages per chip, and a page is one number that names its content. The copy kernel is
replaced by its meaning here; `test_sparse_prefill_cpu.py` runs the kernel itself.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: E402,F401  (installs the ttnn stub)

import ttmx.kernels.kv_block_copy as bc  # noqa: E402
import ttmx.models.nemochonk.prefix_io as io  # noqa: E402
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner  # noqa: E402

CHIPS, POOL, LAYERS = 4, 300, 8
GRID = SimpleNamespace(x=11, y=10)


class Tensor:
    """`pages` is [chips, pages]. `rows` instead holds real numbers, for the tensors that no kernel touches."""

    dtype = "bf16"

    def __init__(self, shape, layout, pages=None, rows=None) -> None:
        self.shape, self.layout, self.pages, self.rows = tuple(shape), layout, pages, rows

    def buffer_address(self) -> int:
        return id(self)

    def device(self):
        return SimpleNamespace(compute_with_storage_grid_size=lambda: GRID)

    def memory_config(self):
        return SimpleNamespace(buffer_type="dram")

    def deallocate(self, force: bool = True) -> None:
        raise AssertionError("the buffers live as long as the server")


class FakeTTNN(SimpleNamespace):
    bfloat16, TILE_LAYOUT, ROW_MAJOR_LAYOUT, DRAM_MEMORY_CONFIG = "bf16", "tile", "rm", "dram"
    BufferType = SimpleNamespace(DRAM="dram")

    def __init__(self) -> None:
        super().__init__()
        self.programs = set()

    def empty(self, shape, *, dtype, layout, device, memory_config):
        assert layout == "rm" and shape[-1] == 1024 and dtype == "bf16"
        return Tensor(shape, layout, pages=torch.full((CHIPS, shape[-2]), -1))

    def ConcatMeshToTensor(self, md, dim):
        return dim

    def ShardTensorToMesh(self, md, dim):
        return ("shard", dim)

    def to_torch(self, t, mesh_composer):
        if t.rows is not None:
            return torch.cat(list(t.rows), dim=mesh_composer)
        assert mesh_composer == 2 and t.layout == "rm"
        return t.pages.reshape(1, 1, -1, 1).clone()  # one number per page instead of 1,024

    def from_device(self, t):
        return Tensor(t.shape, t.layout, rows=[r.clone() for r in t.rows])

    def from_torch(self, t, *, dtype, layout, mesh_mapper):
        if mesh_mapper == "replicate" and layout == "rm":
            return Tensor(t.shape, layout, pages=t.reshape(1, -1).repeat(CHIPS, 1))
        rows = [t] * CHIPS if mesh_mapper == "replicate" else list(t.chunk(CHIPS, dim=mesh_mapper[1]))
        return Tensor(rows[0].shape, layout, rows=rows)

    def copy_host_to_device_tensor(self, host, dev):
        if dev.pages is not None:
            assert dev.pages.shape == host.pages.shape
            dev.pages.copy_(host.pages)
        else:
            assert dev.shape == host.shape, (dev.shape, host.shape)
            dev.rows = [r.clone() for r in host.rows]

    def synchronize_device(self, md):
        pass

    # what `copy_blocks` builds
    def CoreCoord(self, x, y):
        return (x, y)

    CoreRange = MeshCoordinate = MeshCoordinateRange = CoreCoord

    def CoreRangeSet(self, r):
        return tuple(r)

    def TensorAccessorArgs(self, t):
        return SimpleNamespace(get_compile_time_args=lambda: [2])

    def WriterConfigDescriptor(self):
        return "BRISC"

    def CBFormatDescriptor(self, *a):
        return a

    CBDescriptor = KernelDescriptor = ProgramDescriptor = SimpleNamespace

    def MeshProgramDescriptor(self, programs):
        assert list(programs) == [((0, c), (0, c)) for c in range(CHIPS)]
        return [programs[k] for k in programs]

    def generic_op(self, tensors, program):
        src, dst = tensors
        mesh = isinstance(program, list)
        for chip in range(CHIPS):
            kernel = (program[chip] if mesh else program).kernels[0]
            self.programs.add((mesh, tuple(kernel.compile_time_args), {len(a) for _, a in kernel.runtime_args}.pop()))
            for _, a in kernel.runtime_args:
                assert a[:2] == [src.buffer_address(), dst.buffer_address()]
                width, src_width, src_col, dst_width, dst_col, layouts, height, pairs = a[2:10]
                assert layouts == 0 and height == 2, "every tensor here holds tiles"
                for i in range(pairs):
                    s, d = a[10 + 2 * i], a[11 + 2 * i]
                    for r in range(2):
                        for w in range(width):
                            page = src.pages[chip, (2 * s + r) * src_width + src_col + w]
                            dst.pages[chip, (2 * d + r) * dst_width + dst_col + w] = page


class Runner(SimpleNamespace):
    borrow_tail, _drop_tail = NemoChonkSpecRunner.borrow_tail, staticmethod(NemoChonkSpecRunner._drop_tail)


def cache(tag: int, blocks: int, width: int) -> Tensor:
    pages = blocks * 2 * width // 32
    return Tensor((blocks, 1, 64, width), "tile", pages=(torch.arange(pages) + tag * 10_000_000).repeat(CHIPS, 1))


def state_tensor(seed: int, *shape: int, dtype=torch.float32) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    return Tensor(shape, "tile", rows=[torch.randn(shape, generator=g).to(dtype) for _ in range(CHIPS)])


def make_runner(pooled: bool, seed: int = 0) -> Runner:
    dsa, gdp = [100 + i for i in range(LAYERS)], list(range(6))
    states: Dict[int, Any] = {
        mi: SimpleNamespace(cur_len=0, k_cache_paged=cache(3 * i + 1, POOL, 256), v_cache_paged=cache(3 * i + 2, POOL, 256),
                            idx_k_cache_paged=cache(3 * i + 3, POOL, 128)) for i, mi in enumerate(dsa)}
    states.update({mi: SimpleNamespace(pos=0, S=state_tensor(seed + mi, 1, 6, 128, 64), conv_tail3_rm=None, _tail3_borrowed=False,
                                       conv_packed=state_tensor(seed + 50 + mi, 1, 6, 96, 32)) for mi in gdp})
    r = Runner(
        md="md", rep="replicate", dsa_ids=dsa, gdp_ids=gdp, states=states, _external_dsa_states={} if pooled else None, steps=[],
        mtp=SimpleNamespace(k_cache_paged=cache(90, POOL, 256), v_cache_paged=cache(91, POOL, 256), _kv_cap=POOL * 64),
        mtp_h_in=state_tensor(7, 1, 1, 1, 3072, dtype=torch.bfloat16),
        _snap_S={mi: state_tensor(seed + mi, 1, 6, 128, 64) for mi in gdp},
        _snap_cp={mi: state_tensor(seed + 50 + mi, 1, 6, 96, 32) for mi in gdp},
        _snap_tail3={mi: state_tensor(seed + 100 + mi, 1, 1, 32, 4224, dtype=torch.bfloat16) for mi in gdp},
    )
    r.step_mtp_kv_only = lambda token, pos: r.steps.append((token, pos))
    return r


def on_fake_device(test) -> None:
    tt = FakeTTNN()
    with patch.object(bc, "ttnn", tt), patch.object(io, "ttnn", tt):
        test(tt)


def shuffled(n: int, seed: int) -> List[int]:
    return (torch.randperm(POOL - 1, generator=torch.Generator().manual_seed(seed))[:n] + 1).tolist()


def rows_of(t: Tensor, block: int) -> torch.Tensor:
    n = t.pages.shape[1] // POOL
    return t.pages[:, block * n : (block + 1) * n]


def check_kv(tt) -> None:
    for pooled in (True, False):
        for first, n in ((0, 64), (64, 64), (0, 32)):
            r = make_runner(pooled)
            pio = io.PrefixIO(r)
            assert pio.kv_parts(n) == n // 16
            source, target = shuffled(n, 1), shuffled(n, 2)
            parts = [pio.read_kv(first, source, i) for i in range(pio.kv_parts(n))]
            other = make_runner(pooled)
            for mi in other.dsa_ids:  # another server's cache: other content everywhere
                for t in (other.states[mi].k_cache_paged, other.states[mi].v_cache_paged, other.states[mi].idx_k_cache_paged):
                    t.pages += 5_000_000
            before = {mi: other.states[mi].k_cache_paged.pages.clone() for mi in other.dsa_ids}
            back = io.PrefixIO(other)
            for i, p in enumerate(parts):
                back.write_kv(first, target, i, p)
            if not pooled:
                source = target = list(range(first, first + n))
            for mi in r.dsa_ids:
                for name in ("k_cache_paged", "v_cache_paged", "idx_k_cache_paged"):
                    a, b = getattr(r.states[mi], name), getattr(other.states[mi], name)
                    for s, d in zip(source, target):
                        assert torch.equal(rows_of(a, s), rows_of(b, d)), (pooled, mi, name, s, d)
                untouched = sorted(set(range(POOL)) - set(target))
                for d in untouched:
                    assert torch.equal(rows_of(other.states[mi].k_cache_paged, d), before[mi][:, d * 16 : (d + 1) * 16])


def test_kv_rows_come_back() -> None:
    on_fake_device(check_kv)


def check_state(tt) -> None:
    for cut in (2048, 4096, 16384):
        for drafts in (True, False):
            r = make_runner(True)
            last_h = torch.randn(1, 1, 1, 3072).to(torch.bfloat16) if drafts else None
            parts = [read() for read in io.PrefixIO(r).state_reads(cut, last_h)]
            assert io.PrefixIO.has_draft_rows(parts) == drafts
            fresh = make_runner(True, seed=1000)
            fresh.mtp.k_cache_paged.pages += 5_000_000
            fresh.mtp.v_cache_paged.pages += 5_000_000
            pio = io.PrefixIO(fresh)
            pio.resume(fresh.states, cut, parts)
            for mi in r.gdp_ids:
                st = fresh.states[mi]
                assert st.pos == cut and st._tail3_borrowed and st.conv_tail3_rm is fresh._snap_tail3[mi]
                for chip in range(CHIPS):
                    assert torch.equal(st.S.rows[chip], r._snap_S[mi].rows[chip])
                    assert torch.equal(st.conv_packed.rows[chip], r._snap_cp[mi].rows[chip])
                    tail = st.conv_tail3_rm.rows[chip]
                    assert torch.equal(tail[:, :, -3:], r._snap_tail3[mi].rows[chip][:, :, -3:]) and not tail[:, :, :-3].any()
            assert all(fresh.states[mi].cur_len == cut for mi in fresh.dsa_ids)
            if drafts:
                pio.resume_drafts(cut, parts, next_token=77)
                assert fresh.steps == [(77, cut - 1)] and torch.equal(fresh.mtp_h_in.rows[0], last_h)
                n = cut // 64 * 16
                for name in ("k_cache_paged", "v_cache_paged"):
                    a, b = getattr(r.mtp, name).pages, getattr(fresh.mtp, name).pages
                    assert torch.equal(a[:, :n], b[:, :n]) and (b[:, n:] == a[:, n:] + 5_000_000).all()


def check_pool(tt) -> None:
    """The draft head's rows of a user in a batch: saved from its blocks, resumed into others or by a lone user."""
    r, cut = make_runner(True), 8192 + 4096
    n, last_h = cut // 64, torch.zeros(1, 1, 1, 3072, dtype=torch.bfloat16)
    pool = (cache(95, POOL, 256), cache(96, POOL, 256))
    source, target = shuffled(n, 5), shuffled(n, 6)
    parts = [read() for read in io.PrefixIO(r, pool).state_reads(cut, last_h, source)]
    other = tuple(cache(tag, POOL, 256) for tag in (97, 98))
    io.PrefixIO(make_runner(True), other).resume_draft_rows(cut, parts, target)
    lone = make_runner(True)
    io.PrefixIO(lone).resume_drafts(cut, parts, next_token=5)
    for mine, batch, single in zip(pool, other, (lone.mtp.k_cache_paged, lone.mtp.v_cache_paged)):
        for i, (s, d) in enumerate(zip(source, target)):
            assert torch.equal(rows_of(mine, s), rows_of(batch, d)) and torch.equal(rows_of(mine, s), rows_of(single, i))


def test_draft_rows_of_a_batch() -> None:
    on_fake_device(check_pool)


def test_the_state_comes_back() -> None:
    on_fake_device(check_state)


def test_the_warm_up_compiles_everything() -> None:
    def body(tt):
        r = make_runner(True)
        pio = io.PrefixIO(r)
        with patch.object(tt, "copy", lambda a, b: None, create=True):
            before = [r.states[mi].k_cache_paged.pages.clone() for mi in r.dsa_ids]
            pio.warm_up()
            assert all(torch.equal(b, r.states[mi].k_cache_paged.pages) for b, mi in zip(before, r.dsa_ids))
        known = set(tt.programs)
        for first, n in ((0, 64), (128, 64), (0, 32)):
            for i in range(pio.kv_parts(n)):
                pio.write_kv(first, shuffled(n, 4), i, pio.read_kv(first, shuffled(n, 3), i))
        parts = [read() for read in pio.state_reads(16384, torch.zeros(1, 1, 1, 3072, dtype=torch.bfloat16))]
        pio.resume_drafts(16384, parts, 1)
        assert tt.programs == known, tt.programs - known
    on_fake_device(body)


def test_mutations() -> None:
    real = io.PrefixIO._write

    def chip_order(self, copies, part):  # as if the host held slot 0, 1, 2, ... and not chip after chip
        with patch.object(io, "CHIPS", 1):
            real(self, copies, part)

    for name, target, attr, new, test in (
        ("slots in the wrong order", io.PrefixIO, "_write", chip_order, test_kv_rows_come_back),
        ("all chips read the same quarter", io, "PerChip", lambda chips: bc.PerChip([list(chips)[0]] * 4), test_kv_rows_come_back),
        ("the state of one layer more", io, "LAYERS_PER_PART", 5, None),
    ):
        with patch.object(target, attr, new):
            try:
                (test or test_the_state_comes_back)()
            except (AssertionError, ValueError):
                assert test is not None, "the number of layers per part must not matter"
                continue
        assert test is None, f"not noticed: {name}"


def main() -> int:
    for test in (test_kv_rows_come_back, test_the_state_comes_back, test_draft_rows_of_a_batch, test_the_warm_up_compiles_everything, test_mutations):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
