#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for sparse prefill attention and the block copy it is built on.

* The real `_dsa_chunk_prefill` and `sparse_attention` run on a stub `ttnn` with one torch tensor per chip, where tt-metal's
  sparse ops are replaced by what their documentation promises. A whole prompt, chunk by chunk, must give the output of
  a plain loop over its tokens, wherever its KV blocks lie, and must leave nothing allocated but the workspace.
* The shapes and slice offsets of every op must not depend on the position or on the blocks: tt-metal compiles a program
  for each new one, and traces may be live by then.
* The copy kernel itself runs on the host with the arguments of the real wrapper.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests.test_wide_rows_prefill_cpu import CHIPS, TORCH_DTYPE, FakeMeshTTNN, MeshTensor  # noqa: E402

import ttmx.blocks.ops as ops  # noqa: E402
import ttmx.blocks.sparse_prefill as sp  # noqa: E402
import ttmx.kernels.kv_block_copy as bc  # noqa: E402
import ttmx.kernels.kv_tile_copy as tile_copy  # noqa: E402
import ttmx.models.nemochonk.prefill as pf  # noqa: E402
from ttmx.core.chunk_plan import prefill_chunks  # noqa: E402

DIM, TOPK, NONE = 3072, 512, 0xFFFFFFFF
SIM = ROOT / "ttmx" / "tests" / "kernel_sim" / "dataflow_programs_sim.hpp"
GRID = SimpleNamespace(x=11, y=10)


class Program(SimpleNamespace):
    pass


class Tensor(MeshTensor):
    layout = "tile"

    def memory_config(self):
        return SimpleNamespace(buffer_type="dram")

    def buffer_address(self) -> int:
        return id(self)

    def device(self):
        return SimpleNamespace(compute_with_storage_grid_size=lambda: GRID)


class FakeTTNN(FakeMeshTTNN):
    """Adds the ops of the sparse path. Logs what tt-metal hashes: names, shapes, and offsets of slices."""

    MathFidelity = SimpleNamespace(HiFi4="hifi4", HiFi2="hifi2")
    BufferType = SimpleNamespace(DRAM="dram")

    def __init__(self) -> None:
        super().__init__()
        self.shapes_only = False
        self.tensors = weakref.WeakSet()  # like tt-metal, a tensor nobody holds is freed
        self.log: List[Any] = []
        self.experimental = SimpleNamespace(
            slice_write=self.slice_write, indexer_score_dsa=self.indexer_score_dsa, topk_large_indices=self.topk_large_indices)
        self.transformer = SimpleNamespace(
            sparse_sdpa=self.sparse_sdpa, scaled_dot_product_attention=self.causal_sdpa, SparseKVFormat=SimpleNamespace(BFLOAT16="bf16"))

    def new(self, shards, dtype) -> MeshTensor:
        t = Tensor([s.to(TORCH_DTYPE[dtype]) for s in shards], dtype)
        self.tensors.add(t)
        return t

    def allocated(self) -> set:
        return {id(t) for t in self.tensors if t.live}

    def WormholeComputeKernelConfig(self, **k):
        return k

    SDPAProgramConfig = WormholeComputeKernelConfig

    def tilize(self, t):
        return self.each(lambda x: x.clone(), t)

    def causal_sdpa(self, q, k, v, *, is_causal, scale, program_config, compute_kernel_config, attn_mask=None):
        def attend(q, k, v, *mask):
            q, k, v = q.float(), k.float(), v.float()
            seen = mask[0].eq(0) if mask else torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).tril()
            return (q @ k.mT * scale).masked_fill(~seen, float("-inf")).softmax(-1) @ v
        assert is_causal == (attn_mask is None)
        return self.each(attend, q, k, v, *([] if is_causal else [attn_mask]), dtype="bfloat16")

    def empty(self, shape, *, dtype, layout, device, memory_config):
        old = torch.full(shape, 7e3, dtype=TORCH_DTYPE[dtype])  # left over from another prompt
        out = self.new([old.clone() for _ in range(CHIPS)], dtype)
        out.layout = layout
        return out

    def linear(self, x, w, *, dtype, compute_kernel_config):
        self.log.append(("linear", x.shape))
        return self.each(lambda a, b: a.float() @ b.float(), x, w, dtype=dtype)

    def mul(self, a, b):
        return self.each(lambda x, y: x * y, a, b)

    def to_layout(self, t, layout):
        self.log.append(("to_layout", t.shape, layout))
        return self.each(lambda x: x.clone(), t)

    def permute(self, t, order):
        return self.each(lambda x: x.permute(order).contiguous(), t)

    def slice(self, t, start, stop):
        self.log.append(("slice", t.shape, tuple(start), tuple(stop)))
        return self.each(lambda x: x[tuple(slice(a, b) for a, b in zip(start, stop))].clone(), t)

    def pad(self, t, padding, value):
        self.log.append(("pad", t.shape, tuple(padding)))
        flat = [n for pair in reversed(padding) for n in pair]
        return self.each(lambda x: torch.nn.functional.pad(x, flat, value=value), t)

    def concat(self, parts, dim):
        return self.each(lambda *xs: torch.cat(xs, dim=dim), *parts)

    def slice_write(self, src, dst, start, stop, step):
        self.log.append(("slice_write", src.shape))  # the offset is a runtime argument
        assert src.live and dst.live
        for a, b in zip(src.shards, dst.shards):
            b[:, :, start[2] : stop[2]] = a

    def indexer_score_dsa(self, q, k, weights, *, chunk_start_idx, kv_len, seq_shard_axes):
        assert seq_shard_axes == [1] and kv_len % 32 == 0 and chunk_start_idx < kv_len
        self.log.append(("indexer_score_dsa", q.shape, k.shape))
        if self.shapes_only:
            return self.new([torch.zeros((1, 1, q.shape[2], k.shape[2]))] * CHIPS, "bfloat16")
        out = []
        for chip in range(CHIPS):
            n = q.shape[2]
            keys = k.shards[chip][0, 0].float()
            s = torch.einsum("hqd,td->hqt", q.shards[chip][0].float(), keys).relu()
            s = torch.einsum("hqt,qh->qt", s, weights.shards[chip][0, 0].float())
            row = chunk_start_idx + chip * n + torch.arange(n)[:, None]
            at = torch.arange(keys.shape[0])[None]
            out.append(s.masked_fill((at > row) | (at >= kv_len), float("-inf"))[None, None])
        return self.new(out, "bfloat16")

    def topk_large_indices(self, scores, *, k, valid_length):
        self.log.append(("topk", scores.shape, k))
        if self.shapes_only:
            return self.new([torch.full((1, 1, scores.shape[2], k), NONE)] * CHIPS, "uint32")

        def best(s):
            v, i = torch.sort(s[..., :valid_length].float(), dim=-1, descending=True, stable=True)
            v, i = v[..., :k], i[..., :k].masked_fill(torch.isinf(v[..., :k]), NONE)
            return torch.nn.functional.pad(i, (0, k - i.shape[-1]), value=NONE)

        return self.each(best, scores, dtype="uint32")

    def sparse_sdpa(self, q, kv, indices, v_dim, *, kv_format, scale, compute_kernel_config):
        assert kv_format == "bf16" and q.shape[1] % 32 == 0 and compute_kernel_config["fp32_dest_acc_en"]
        self.log.append(("sparse_sdpa", q.shape, kv.shape))

        def attend(q_, kv_, idx):
            out = torch.zeros((1, q_.shape[1], q_.shape[2], v_dim))
            for r in range(q_.shape[2]):
                mine = idx[0, 0, r][idx[0, 0, r] != NONE]
                if len(mine):
                    rows = kv_[0, 0, mine].float()
                    out[0, :, r] = ((q_[0, :, r].float() @ rows.T) * scale).softmax(-1) @ rows[:, :v_dim]
            return out

        return self.each(attend, q, kv, indices, dtype="bfloat16")

    # generic_op, for the block copy only
    def CoreCoord(self, x, y):
        return (x, y)

    def CoreRange(self, a, b):
        return (a, b)

    def CoreRangeSet(self, ranges):
        return ranges

    def TensorAccessorArgs(self, t):
        return SimpleNamespace(get_compile_time_args=lambda: [2])

    def WriterConfigDescriptor(self):
        return "BRISC"

    def CBFormatDescriptor(self, index, *a):
        return index

    CBDescriptor = KernelDescriptor = ProgramDescriptor = Program

    def generic_op(self, tensors, program) -> None:
        known, kernel = {t.buffer_address(): t for t in tensors}, program.kernels[0]
        lengths = {len(a) for _, a in kernel.runtime_args}
        assert len(kernel.runtime_args) in (2 * GRID.x, GRID.x * GRID.y) and len(lengths) == 1
        self.log.append(("copy", tuple(kernel.compile_time_args), lengths.pop(), len(kernel.runtime_args)))
        for _, args in kernel.runtime_args:
            src, dst = known[args[0]], known[args[1]]
            rows, col, width = args[8] * 32, args[6] * 32, args[2] * 32
            assert args[4] == 0 and args[7] == (src.layout == self.ROW_MAJOR_LAYOUT) + 2 * (dst.layout == self.ROW_MAJOR_LAYOUT)
            for a, b in zip(src.shards, dst.shards):
                a, b = a.reshape(-1, rows, a.shape[-1]), b.view(-1, rows, b.shape[-1])
                for i in range(args[9]):
                    b[args[11 + 2 * i], :, col : col + width] = a[args[10 + 2 * i]]


def patched(tt):
    """All modules of the path on one stub; the workspace in a size that a CPU can score."""
    def exact_layernorm(x, w, b, eps, out_dtype):
        return tt.each(lambda t: torch.tanh(t.float()), x, dtype=out_dtype)

    def all_reduce_tp(t, num_links, consume_input):
        return tt.new([sum(t.shards)] * CHIPS, t.dtype) if not t.deallocate(True) else None

    out = [patch.object(m, "ttnn", tt) for m in (ops, sp, bc, pf)]
    return out + [patch.object(sp, "exact_layernorm", exact_layernorm), patch.object(pf, "all_reduce_tp", all_reduce_tp),
                  patch.object(sp, "MAX_TOKENS", 8192)]


class Setup:
    def __init__(self, tt, pool_blocks: int = 400, rows: bool = False) -> None:
        g = torch.Generator().manual_seed(0)
        w = lambda n: torch.randn((DIM, n), generator=g) / DIM ** 0.5
        same = lambda t, dtype="bfloat16": tt.new([t] * CHIPS, dtype)
        self.q, self.wo = w(4096), torch.randn((4096, DIM), generator=g) / 64
        self.k, self.v, self.ik, self.iq, self.iw = w(256), w(256), w(128), w(4 * 128), w(32).abs()
        self.layer = SimpleNamespace(
            md=SimpleNamespace(compute_with_storage_grid_size=lambda: GRID), cfgs={"hifi4_fp32": None, "hifi2_fp32": None}, topk=TOPK, scale=1.0, idx_head_dim=128, idx_norm_eps=1e-6,
            wq=tt.new(self.q.chunk(CHIPS, 1), "float32"), wk=same(self.k), wv=same(self.v),
            wo=tt.new(self.wo.chunk(CHIPS, 0), "float32"),
            idx_w_proj=same(self.iw), idx_wq_b=same(self.iq), idx_q_norm_w=None, idx_q_norm_b=None,
        )
        w_ik = same(self.ik)
        self.layer.compute_indexer_k = lambda x: tt.linear(x, w_ik, dtype="float32", compute_kernel_config=None)
        cache = lambda d: tt.new([torch.zeros((pool_blocks, 1, 64, d)) for _ in range(CHIPS)], "bfloat16")
        self.caches = dict(k_cache_paged=cache(256), v_cache_paged=cache(256), idx_k_cache_paged=cache(128))
        if rows:
            self.caches["k_cache_paged"].layout = self.caches["v_cache_paged"].layout = tt.ROW_MAJOR_LAYOUT
        self.workspace = sp.SparsePrefillWorkspace("md")

    def state(self, table):
        return SimpleNamespace(cur_len=0, block_table=table, block_size=64, idx_k_cache=torch.zeros((8192, 1)), **self.caches)


def run(tt, s: Setup, x: torch.Tensor, table: Sequence[int]) -> Dict[int, torch.Tensor]:
    """Prefill the rows x with the server's chunks; returns the output of the sparse chunks by their start."""
    out, state, n = {}, s.state(table), len(x)
    for start, stop, size in prefill_chunks(0, n):
        rows = torch.zeros((1, 1, size, DIM))
        rows[0, 0, : stop - start] = x[start:stop]
        rows[0, 0, stop - start :] = 5.0  # what padding tokens turn into must not matter
        x_tt = tt.new([rows] * CHIPS, "bfloat16")
        before = tt.allocated()
        tt.log.append(("chunk", size))
        y = pf._dsa_chunk_prefill(s.layer, x_tt, state, size, "replicate", valid_len=stop - start, sparse=s.workspace)
        assert y.replicated and state.cur_len == stop
        out[start] = y.shards[0][0, 0, : stop - start]
        y.deallocate()
        assert tt.allocated() == before, "a tensor of the chunk is still allocated"
        x_tt.deallocate()
    return out


def reference(s: Setup, x: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
    """Attention of a few rows, computed token by token."""
    x = x.to(torch.bfloat16).float()
    bf = lambda t: t.to(torch.bfloat16).float()
    k, v, ik = (bf(x @ bf(w)) for w in (s.k, s.v, s.ik))
    out = []
    for r in rows:
        iq = bf(torch.tanh(x[r]).to(torch.bfloat16).float() @ bf(s.iq)).view(4, 128)
        score = bf((iq @ ik[: r + 1].T).relu().T @ bf(x[r] @ bf(s.iw))[:4])
        best = torch.sort(score, descending=True, stable=True).indices[:TOPK]
        q = bf(x[r] @ s.q).view(16, 256)
        out.append(bf((q @ k[best].T).softmax(-1) @ v[best]).reshape(4096) @ s.wo)
    return torch.stack(out)


def on_fake_device(test) -> Any:
    tt = FakeTTNN()
    ctx = patched(tt)
    for p in ctx:
        p.start()
    try:
        return test(tt)
    finally:
        for p in ctx:
            p.stop()


def prompt(n: int, seed: int = 1) -> torch.Tensor:
    return torch.randn((n, DIM), generator=torch.Generator().manual_seed(seed))


def shuffled(blocks: int, seed: int) -> List[int]:
    return (torch.randperm(399, generator=torch.Generator().manual_seed(seed))[:blocks] + 1).tolist()


def check_values(tt, lengths) -> None:
    s = Setup(tt)
    for n in lengths:
        x = prompt(n)
        first = run(tt, s, x, list(range(1, 80)))
        run(tt, s, prompt(4400, 2), shuffled(100, 1))  # another prompt leaves its rows in the workspace
        for table in (list(range(301, 380)), shuffled(79, 2)):
            again = run(tt, s, x, table)
            assert all(torch.equal(first[c], again[c]) for c in first), f"{n} tokens: the output depends on the blocks"
        for start, y in first.items():
            rows = sorted({0, 1, len(y) // 2, len(y) - 1})
            want = reference(s, x, [start + r for r in rows])
            err = (y[rows] - want).abs().max() / want.abs().max()
            assert err < 0.02, f"{n} tokens, chunk at {start}: off by {err:.3f}"


def test_values(lengths=(4096 + 33, 4096 + 130)) -> None:
    """Chunks of 4,096 tokens, then one of 64 (padded to 128 for the split over the chips) or 256."""
    on_fake_device(lambda tt: check_values(tt, lengths))


def test_a_pool_of_rows() -> None:
    """The same outputs and the same K, V and index keys as with a pool of tiles, for whole prompts of all kinds of chunks."""
    def copy_rows_of_tiles(src, dst, *, rows, dst_row):
        for a, b in zip(src.shards, dst.shards):
            b.view(-1, b.shape[-1])[dst_row : dst_row + rows] = a[0, 0, :rows]

    def body(tt):
        tiles, rows = Setup(tt), Setup(tt, rows=True)
        for n in (30, 300, 1900, 4096 + 33, 4096 + 130):
            for table in (list(range(1, 80)), shuffled(79, 2)):
                x = prompt(n)
                for t in (t for cache in (*tiles.caches.values(), *rows.caches.values()) for t in cache.shards):
                    t.zero_()  # as `prepare_blocks` does
                a, b = run(tt, tiles, x, table), run(tt, rows, x, table)
                assert all(torch.equal(a[c], b[c]) for c in a), (n, table[:3])
                for name, cache in tiles.caches.items():
                    assert torch.equal(cache.shards[0], rows.caches[name].shards[0]), (n, table[:3], name)
        for table in (list(range(1, 80)), shuffled(79, 2)):  # a second chunk that ends below 2,048 tokens reads the first one back
            for used in (256, 100):
                got = []
                for s in (tiles, rows):
                    state = s.state(table)
                    for size, stop in ((512, 512), (256, 512 + used)):
                        x_tt = tt.new([torch.nn.functional.pad(prompt(1024)[state.cur_len : stop], (0, 0, 0, size - stop + state.cur_len))[None, None]] * CHIPS, "bfloat16")
                        before, valid = tt.allocated(), stop - state.cur_len
                        y = pf._dsa_chunk_prefill(s.layer, x_tt, state, size, "replicate", valid_len=valid, sparse=s.workspace)
                    got.append(y.shards[0][0, 0, :used].clone())
                    y.deallocate()
                    assert not tt.allocated() - before, "a tensor of the chunk is still allocated"
                assert torch.equal(*got), (table[:3], used)
    with patch.object(sys.modules[__name__], "TOPK", 2048), patch.object(tile_copy, "copy_rows_of_tiles", copy_rows_of_tiles):
        on_fake_device(body)


def test_no_new_shapes_after_the_warmup() -> None:
    def body(tt):
        s = Setup(tt)
        tt.shapes_only = True
        for n in (4096 + 60, 6144 + 60, 8191):
            run(tt, s, prompt(n), list(range(1, 130)))
        known = set(tt.log)
        for n, table in ((4096 + 60, shuffled(66, 3)), (6144 + 60, shuffled(98, 4)), (8192, shuffled(128, 5))):
            tt.log.clear()
            run(tt, s, prompt(n), table)
            new = set(tt.log) - known
            assert not new, f"{n} tokens: {sorted(map(str, new))[:3]}"
    on_fake_device(body)


def test_mutations() -> None:
    real_fill, real_copy = sp.SparsePrefillWorkspace.fill, sp.copy_blocks

    def ignore_table(self, state, blocks):
        real_fill(self, state, list(range(blocks[0], blocks[0] + len(blocks))) if blocks[0] + len(blocks) <= 400 else blocks)

    def first_blocks_only(src, dst, pairs, **k):  # a limit on the pool row, as in the decode tier bug
        real_copy(src, dst, [(b if b < 256 else 0, d) for b, d in pairs] if len(pairs) and dst.shape[2] != 64 else pairs, **k)

    for name, target, attr, new in (
        ("the block table is ignored", sp.SparsePrefillWorkspace, "fill", ignore_table),
        ("blocks above a limit are replaced", sp, "copy_blocks", first_blocks_only),
        ("a chunk of 64 is not padded", sp, "QUERY_UNIT", 64),
    ):
        with patch.object(target, attr, new):
            try:
                test_values((4096 + 33,))
            except AssertionError:
                continue
        raise AssertionError(f"not noticed: {name}")


def test_bad_blocks_are_rejected() -> None:
    def body(tt):
        s = Setup(tt)
        k = s.caches["k_cache_paged"]
        wide = tt.new([torch.zeros((1, 1, 128, 512))] * CHIPS, "bfloat16")
        for pairs, col in ((((400, 0),), 0), (((1, 2),), 0), (((-1, 0),), 0), (((1, 0),), 288)):
            try:
                bc.copy_blocks(k, wide, pairs, dst_col=col)
            except ValueError:
                continue
            raise AssertionError((pairs, col))
        try:
            run(tt, s, prompt(4096 + 60), list(range(1, 65)))  # one block short
        except ValueError as e:
            assert "KV blocks" in str(e)
        else:
            raise AssertionError("a short block table was accepted")
    on_fake_device(body)


# --- the kernel on the host ---

def compile_kernel(tmp: Path, room: int, source: str) -> Path:
    body = re.sub(r"^#include .*$", "", source, flags=re.M)
    cpp = tmp / f"copy_{room}_{abs(hash(source))}.cpp"
    cpp.write_text(f'''#include "{SIM}"
#include <iterator>
#define get_compile_time_arg_val(i) {room}u
{body}
int main(int argc, char** argv) {{
    sim::setup();
    for (int t = 1; t <= 2; ++t) {{
        sim::tensors.emplace_back(std::atol(argv[t]));
        if (std::fread(sim::tensors.back().data(), 1, sim::tensors.back().size(), stdin) != sim::tensors.back().size()) sim::fail("short input");
    }}
    uint32_t n;
    while (std::fread(&n, 4, 1, stdin) == 1) {{
        sim::args.resize(n);
        if (std::fread(sim::args.data(), 4, n, stdin) != n) sim::fail("short args");
        sim::buffers({{{{0, {bc._L1_BYTES}}}}});
        kernel_main();
        sim::check_gaps();
    }}
    std::fwrite(sim::tensors[1].data(), 1, sim::tensors[1].size(), stdout);
}}
''')
    exe = cpp.with_suffix("")
    subprocess.run([shutil.which("c++") or "c++", "-std=c++17", "-O2", "-w", str(cpp), "-o", str(exe)], check=True)
    return exe


def stored(t: torch.Tensor, rows: bool) -> bytes:
    """The bytes of INT16 [rows, width] in DRAM."""
    r, c = t.shape
    faces = t if rows else t.reshape(r // 32, 2, 16, c // 32, 2, 16).permute(0, 3, 1, 4, 2, 5)
    return faces.contiguous().numpy().tobytes()


def kernel_matches(source: str) -> bool:
    """The kernel, fed by the real wrapper, against the copy written in numbers."""
    def body(tt):
        g = torch.Generator().manual_seed(3)
        with tempfile.TemporaryDirectory() as tmp:
            exes = {room: compile_kernel(Path(tmp), room, source) for room in bc.PAIRS_PER_CORE}
            for src_width, src_col, dst_width, col, n, raw_side, src_rows, dst_rows, height in (
                (256, 0, 512, 256, 64, "", 0, 0, 64), (256, 0, 512, 0, 1, "", 0, 0, 64), (128, 0, 128, 0, 500, "", 0, 0, 64), (256, 0, 256, 0, 110, "", 0, 0, 64),
                (256, 0, 640, 256, 32, "dst", 0, 0, 64), (640, 512, 128, 0, 128, "src", 0, 0, 64),
                (256, 0, 256, 0, 64, "", 0, 1, 64), (256, 0, 512, 256, 130, "", 1, 1, 64), (256, 0, 512, 0, 9, "", 1, 1, 64), (128, 0, 128, 0, 30, "", 1, 0, 64),
                (256, 0, 640, 256, 32, "dst", 1, 0, 64), (640, 256, 256, 0, 32, "src", 0, 1, 64),
                (256, 0, 256, 0, 21, "", 0, 1, 32), (128, 0, 128, 0, 5, "", 0, 0, 32), (256, 0, 256, 0, 5, "", 0, 1, 64),
            ):
                width = min(src_width, dst_width)
                blocks, targets = 600, max(n, 64)
                src, dst = torch.zeros((blocks, 1, 64, src_width)), torch.zeros((1, 1, targets * 64, dst_width))
                given = {}
                if raw_side:  # one tile in every row, as in a buffer of `raw_tiles`
                    src, dst = (t.reshape(1, 1, -1, 1024) if side == raw_side else t for t, side in ((src, "src"), (dst, "dst")))
                    given = {f"{raw_side}_width": src_width if raw_side == "src" else dst_width}
                a, b = (tt.new([t] * CHIPS, "bfloat16") for t in (src, dst))
                if raw_side:
                    (a if raw_side == "src" else b).layout = tt.ROW_MAJOR_LAYOUT
                for t, rows in ((a, src_rows), (b, dst_rows)):
                    if rows:
                        t.layout = tt.ROW_MAJOR_LAYOUT
                pairs = list(zip(torch.randperm(blocks, generator=g)[:n].tolist(), torch.randperm(targets, generator=g)[:n].tolist()))
                programs = []
                with patch.object(tt, "generic_op", lambda tensors, program: programs.append(program), create=True):
                    if height == 32 or n == 5:
                        bc.copy_blocks_of([(a, b, pairs[:3]), (a, b, pairs[3:])], rows=height)
                    else:
                        bc.copy_blocks(a, b, pairs, src_col=src_col, dst_col=col, **given)
                kernel = programs[0].kernels[0]
                numbers = lambda rows, w: torch.randint(-32768, 32768, (rows, w), dtype=torch.int16, generator=g)
                s_raw, d_raw = numbers(blocks * 64, src_width), numbers(targets * 64, dst_width)
                want = d_raw.clone()
                for s, d in pairs:
                    want[d * height : (d + 1) * height, col : col + width] = s_raw[s * height : (s + 1) * height, src_col : src_col + width]
                stdin = stored(s_raw, src_rows) + stored(d_raw, dst_rows)
                for _, args in kernel.runtime_args:
                    args = [0, 1, *args[2:]]  # the simulator addresses tensors by number
                    stdin += torch.tensor([len(args), *args], dtype=torch.int32).numpy().tobytes()
                done = subprocess.run([str(exes[kernel.compile_time_args[0]]), str(2 * s_raw.numel()), str(2 * d_raw.numel())],
                                      input=stdin, capture_output=True, timeout=60)
                if done.returncode or done.stdout != stored(want, dst_rows):
                    return False
        return True
    return on_fake_device(body)


def test_kernel() -> None:
    source = bc._KERNEL.read_text()
    assert kernel_matches(source)
    for old, new in (("* side.width + side.col + t", "* side.width + t"), ("t / width) * side.width", "t / width) * width"),
                     ("+ side.col * kRow", ""), ("(piece * height + t", "(piece * 2 + t"), ("piece * height * 32 + r", "piece * 64 + r"), ("side.width * kRow : kTile", "width * kRow : kTile"),
                     ("(half & 1u) * 512", "(half & 1u) * 1024"), ("(r & 16u) * 64", "(r & 16u) * 32"), ("height, width, dst.rows)", "height, width, true)")):
        assert source.count(old) == 1, old
        assert not kernel_matches(source.replace(old, new)), f"not noticed: {old} -> {new}"


def main() -> int:
    for test in (test_values, test_a_pool_of_rows, test_no_new_shapes_after_the_warmup, test_mutations, test_bad_blocks_are_rejected, test_kernel):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
