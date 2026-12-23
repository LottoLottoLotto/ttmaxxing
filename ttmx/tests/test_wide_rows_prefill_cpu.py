#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for the row split of the wide-residual streams (`TTMX_FUSED_WIDE_PREFILL=rows`).

Runs the real `prefill_chunked` on a stub `ttnn` that keeps one torch tensor per chip, with a GDP + dense block and a
DSA + MoE block whose sublayers are replaced by checkers. In every mode each sublayer must get all C rows, equal on
all chips and with the same bits, and so must the logits, the MTP hand-over and the debug hooks.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn  # type: ignore[attr-defined]

import ttmx.blocks.gdp as gdp  # noqa: E402
import ttmx.blocks.ops as ops  # noqa: E402
import ttmx.models.nemochonk.prefill as pf  # noqa: E402

CHIPS, DIM, VOCAB = 4, 3072, 512
TORCH_DTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16, "uint32": torch.int64}


class MeshTensor:
    def __init__(self, shards, dtype) -> None:
        self.shards, self.dtype, self.live = list(shards), dtype, True

    @property
    def shape(self):
        return tuple(self.shards[0].shape)

    @property
    def replicated(self) -> bool:
        return all(torch.equal(self.shards[0], s) for s in self.shards[1:])

    def deallocate(self, force: bool = False) -> None:
        self.live = False


class FakeMeshTTNN:
    """The `ttnn` calls `prefill_chunked` makes itself, applied chip by chip."""

    float32, bfloat16, uint32 = "float32", "bfloat16", "uint32"
    TILE_LAYOUT, ROW_MAJOR_LAYOUT, DRAM_MEMORY_CONFIG = "tile", "rm", "dram"
    Topology = SimpleNamespace(Ring="ring")
    UnaryOpType = SimpleNamespace(MUL_UNARY_SFPU="mul")

    def __init__(self) -> None:
        self.made: list[MeshTensor] = []
        self.stream_rows: set = set()

    def new(self, shards, dtype) -> MeshTensor:
        t = MeshTensor([s.to(TORCH_DTYPE[dtype]) for s in shards], dtype)
        self.made.append(t)
        return t

    def each(self, fn, *tensors, dtype=None) -> MeshTensor:
        assert all(t.live for t in tensors), "op reads a freed tensor"
        cache = {}  # replicated tensors usually share one torch tensor: compute it once
        shards = []
        for parts in zip(*(t.shards for t in tensors)):
            key = tuple(id(p) for p in parts)
            if key not in cache:
                cache[key] = fn(*parts)
            shards.append(cache[key])
        return self.new(shards, dtype or tensors[0].dtype)

    def ReplicateTensorToMesh(self, md):
        return "replicate"

    def from_torch(self, data, *, dtype, layout, device, mesh_mapper):
        assert mesh_mapper == "replicate"
        return self.new([data.clone()] * CHIPS, dtype)

    def get_device_tensors(self, t):
        assert t.live
        return [MeshTensor([s], t.dtype) for s in t.shards]

    def to_torch(self, t):
        return t.shards[0]

    def embedding(self, ids, weight, *, layout):
        return self.each(lambda i, w: w[i[0]], ids, weight, dtype="bfloat16")

    def reshape(self, t, shape):
        return self.each(lambda x: x.reshape(shape), t)

    def typecast(self, t, dtype):
        return self.each(lambda x: x, t, dtype=dtype)

    def clone(self, t):
        return self.each(lambda x: x.clone(), t)

    def UnaryWithParam(self, op, value):
        return value

    def mul(self, t, factor):
        self.stream_rows.add(t.shape[2])
        return self.each(lambda x: x * factor, t)

    def add(self, a, b, *, input_tensor_a_activations=(), input_tensor_b_activations=()):
        self.stream_rows.add(a.shape[2])
        fa, fb = (list(f) or [1.0] for f in (input_tensor_a_activations, input_tensor_b_activations))
        return self.each(lambda x, y: x * fa[0] + y * fb[0], a, b)

    def rms_norm(self, t, *, epsilon, weight, compute_kernel_config):
        return self.each(lambda x, w: x * torch.rsqrt((x * x).mean(-1, keepdim=True) + epsilon) * w, t, weight)

    def linear(self, x, w, *, dtype, program_config, compute_kernel_config):
        return self.each(lambda a, b: a.float() @ b.float(), x, w, dtype=dtype)

    def matmul(self, a, b, *, dtype, compute_kernel_config):
        return self.each(lambda x, y: x.float() @ y.float(), a, b, dtype=dtype)

    def mesh_partition(self, t, dim, cluster_axis):
        assert cluster_axis == 1 and t.shape[dim] % (32 * CHIPS) == 0
        n = t.shape[dim] // CHIPS
        return self.new([s.narrow(dim, i * n, n) for i, s in enumerate(t.shards)], t.dtype)

    def all_gather(self, t, *, dim, cluster_axis, num_links, topology, memory_config):
        assert t.live and cluster_axis == 1
        full = torch.cat(t.shards, dim=dim)
        return self.new([full] * CHIPS, t.dtype)


def run(mode: str, n_tokens: int, chunk_size: int):
    tt = FakeMeshTTNN()
    g = torch.Generator().manual_seed(0)
    seen = []

    def sublayer(name: str, *inputs) -> MeshTensor:
        """Record the inputs; return an output where every row depends on the row before it."""
        for x in inputs:
            assert x.live and x.dtype == "bfloat16" and x.shape == (1, 1, inputs[0].shape[2], DIM), (name, x.shape)
            assert x.replicated, f"{name}: chips got different rows"
            seen.append((name, x.shards[0]))
        return tt.each(lambda *xs: sum(torch.tanh(x.float()) + 0.3 * x.float().roll(1, dims=2) for x in xs),
                       *inputs, dtype="float32")

    def norm_weight() -> MeshTensor:
        return tt.new([torch.rand((1, 1, 1, DIM), generator=g) + 0.5] * CHIPS, "float32")

    def exact_rmsnorm(x, weight, eps, out_dtype):
        y = tt.rms_norm(x, epsilon=eps, weight=weight, compute_kernel_config=None)
        out = tt.typecast(y, out_dtype)
        y.deallocate()
        return out

    def factors(n):
        return [torch.rand(3, generator=g).tolist() for _ in range(n)]

    md = SimpleNamespace(shape=(1, CHIPS))
    blocks = [SimpleNamespace(mixer_idx=0, mixer_type="M", ffn_idx=1, ffn_type="-"),
              SimpleNamespace(mixer_idx=2, mixer_type="*", ffn_idx=2, ffn_type="E")]
    emb = torch.randn((VOCAB, 768 * CHIPS), generator=g)
    head = torch.randn((DIM, 32 * CHIPS), generator=g)
    model = SimpleNamespace(
        sparse_prefill_workspace=lambda: None,
        md=md, blocks=blocks, norm_eps=1e-5, cfgs={"hifi4_fp32": None}, pc_lm_head=None,
        emb_w=tt.new(emb.chunk(CHIPS, dim=1), "bfloat16"), lm_head_w=tt.new(head.chunk(CHIPS, dim=1), "bfloat16"),
        attn_norm_w={0: norm_weight(), 2: norm_weight()}, ffn_norm_w={1: norm_weight(), 2: norm_weight()},
        sc_norm_w={2: norm_weight()}, final_norm_w=norm_weight(), readout_facs=factors(1)[0],
        attn_read_facs=dict(zip((0, 2), factors(2))), ffn_read_facs=dict(zip((1, 2), factors(2))),
        sc_read_facs={2: factors(1)[0]},
        attn_write_facs={0: factors(2), 2: factors(2)}, ffn_write_facs={1: factors(2), 2: factors(2)},
        mixers={0: SimpleNamespace(forward_k2_k3_inplace=lambda x, st, C, bufs, **k: sublayer("gdp", x))},
        ffns={1: SimpleNamespace(forward=lambda x: sublayer("dense", x)), 2: None},
    )
    persistent = list(tt.made)
    streams, handover = [], []

    def hook(name, t, rows):
        assert t.replicated and t.shape[2:] == (t.shape[2], DIM)
        streams.append((name, t.shards[0][:, :, :rows]))

    def on_yield(listed):
        ids = {id(t) for _, t in listed} | {id(t) for t in persistent}
        assert all(id(t) in ids for t in tt.made if t.live), "live tensor missing from the yield list"

    def mtp_prefill(tokens, h_norm, pos, sync_paged):
        assert h_norm.replicated
        handover.append(("mtp", h_norm.shards[0]))

    with patch.object(ops, "ttnn", tt), patch.object(pf, "ttnn", tt), patch.object(gdp, "ttnn", tt), \
            patch.dict("os.environ", {"TTMX_FUSED_WIDE_PREFILL": mode}), \
            patch.object(pf, "exact_rmsnorm", exact_rmsnorm), \
            patch.object(pf, "_dsa_chunk_prefill", lambda layer, x, *a, **k: sublayer("dsa", x)), \
            patch.object(pf, "_moe_chunk_prefill", lambda layer, x, sc, *a, **k: sublayer("moe", x, sc)):
        model.mixers[2] = SimpleNamespace(idx_head_dim=128)
        tokens = torch.randint(0, VOCAB, (n_tokens,), generator=g).tolist()
        logits, last_h = pf.prefill_chunked(
            model, tokens, {0: SimpleNamespace(pos=0), 2: SimpleNamespace()}, chunk_size=chunk_size,
            pad_to_prepared_ladder=True, return_last_h_norm=True, layer_hook=hook, block_yield_cb=on_yield,
            block_yield_budget_s=0.0, mtp_head=SimpleNamespace(prefill_kv_chunk=mtp_prefill), mtp_next_tokens=tokens,
        )
    leaked = [t.shape for t in tt.made if t.live and t not in persistent]
    assert not leaked, f"leaked {leaked}"
    return seen + streams + handover + [("logits", logits), ("last_h", last_h)], tt.stream_rows


def assert_same(ref, out, what: str) -> None:
    assert [n for n, _ in ref] == [n for n, _ in out]
    for (name, a), (_, b) in zip(ref, out):
        assert a.dtype == b.dtype and torch.equal(a, b), f"{what}: {name} differs"


def test_all_consumers_get_the_same_bits():
    # A full 4096 chunk (split) plus 100 tokens padded to 128 (too small to split); and 900 tokens padded to 1024.
    for n_tokens, expected_rows in ((4196, {4096 // CHIPS, 128}), (900, {1024 // CHIPS})):
        ref, _ = run("0", n_tokens, 1024)
        fused, _ = run("1", n_tokens, 1024)
        rows, stream_rows = run("rows", n_tokens, 1024)
        assert_same(ref, fused, "fused")
        assert_same(ref, rows, "rows")
        assert stream_rows == expected_rows, f"stream ops ran on {stream_rows} rows"
    print("PASS test_all_consumers_get_the_same_bits")


def test_rows_in_the_wrong_order_are_caught():
    ref, _ = run("0", 1024, 1024)
    gather = FakeMeshTTNN.all_gather

    def rotated(self, t, *, dim, **k):
        if dim == 2:
            t = MeshTensor(t.shards[1:] + t.shards[:1], t.dtype)
        return gather(self, t, dim=dim, **k)

    with patch.object(FakeMeshTTNN, "all_gather", rotated):
        out, _ = run("rows", 1024, 1024)
    try:
        assert_same(ref, out, "rotated")
    except AssertionError:
        print("PASS test_rows_in_the_wrong_order_are_caught")
        return
    raise AssertionError("a wrong gather order went unnoticed")


if __name__ == "__main__":
    test_all_consumers_get_the_same_bits()
    test_rows_in_the_wrong_order_are_caught()
    print("ALL PASSED")
