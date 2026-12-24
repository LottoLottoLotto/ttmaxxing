#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for device-side router candidates in MoE prefill (`TTMX_MOE_DEVICE_TOPK`).

Runs the real `_moe_chunk_prefill` twice on a torch-backed `ttnn` stub, with full logits readback and with device
candidates, and requires identical routing (ids, FP32 weight bits, group metadata). The stub ranks with noisy keys
and arbitrary tie order, so the result may only depend on the host-side selection. Every case runs with the C helper
and with its numpy fallback.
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

import ttmx.blocks.moe as moe_mod  # noqa: E402
import ttmx.kernels.grouped_experts as ge  # noqa: E402
import ttmx.models.nemochonk.prefill as pf  # noqa: E402
from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402

E, K, SCALE = 512, 10, 3.16
DEVICE_KEY_NOISE = 1e-6
DRAM_BANKS = 8
C_LIB = ge._MOE_META_LIB


class FakeTensor:
    def __init__(self, data: torch.Tensor, dtype: str, layout: str = "tile") -> None:
        self.data, self.dtype, self.layout = data, dtype, layout
        self.shape = tuple(data.shape)
        self.live = True

    def deallocate(self, force: bool = False) -> None:
        assert self.live, "double deallocate"
        self.live = False


class FakeTTNN:
    """The `ttnn` calls of the grouped MoE prefill path, with the shape/dtype limits of the real ops."""

    float32, bfloat16, uint32, uint16 = "float32", "bfloat16", "uint32", "uint16"
    TILE_LAYOUT, ROW_MAJOR_LAYOUT, DRAM_MEMORY_CONFIG = "tile", "rm", "dram"

    def __init__(self) -> None:
        self.tensors: list[FakeTensor] = []
        self.device_allocs = 0
        self.elements_read = 0
        self.mutate_ids = lambda ids: ids
        self.gen = torch.Generator().manual_seed(7)
        self.experimental = SimpleNamespace(
            deepseek_prefill=SimpleNamespace(moe_grouped_topk=self._moe_grouped_topk)
        )

    def new(self, data: torch.Tensor, dtype: str = "float32", layout: str = "tile") -> FakeTensor:
        t = FakeTensor(data, dtype, layout)
        self.tensors.append(t)
        return t

    def from_torch(self, data, *, dtype, layout, mesh_mapper, device=None, memory_config=None):
        if device is None:
            return FakeTensor(data.clone(), dtype, layout)
        self.device_allocs += 1
        return self.new(data.clone(), dtype, layout)

    def empty(self, shape, *, dtype, layout, device, memory_config):
        return self.new(torch.zeros(1, 1, 1, 1), dtype, layout)

    def ReplicateTensorToMesh(self, device):
        return "replicate"

    def copy_host_to_device_tensor(self, host, dev):
        assert dev.live and host.shape == dev.shape and host.dtype == dev.dtype and host.layout == dev.layout
        dev.data = host.data

    def get_device_tensors(self, t):
        return [t] * 4

    def to_torch(self, t):
        assert t.live, "readback of a freed tensor"
        self.elements_read += t.data.numel()
        return t.data.to(torch.uint16) if t.dtype == "uint16" else t.data.clone()

    def linear(self, x, w, *, dtype, compute_kernel_config):
        assert x.live
        return self.new(w.data if w.dtype == "gate_and_down" else torch.zeros(1, 1, 1, 1), dtype)

    def slice(self, t, start, end):
        assert t.live
        return self.new(t.data[tuple(slice(a, b) for a, b in zip(start, end))].clone(), t.dtype)

    def typecast(self, t, dtype):
        return self.new(t.data, dtype)

    def rms_norm(self, t, **_):
        return self.new(t.data)

    def add(self, a, b):
        return self.new(a.data)

    def narrow(self, t, dim, start, length):
        assert t.live and dim == 2 and t.shape[:2] == (1, 1)
        assert start % 32 == 0 and length % 32 == 0 and 0 < length <= t.shape[2] - start
        assert (start // 32) * (t.shape[3] // 32) % DRAM_BANKS == 0, "view must start at DRAM bank 0"
        return FakeTensor(t.data[:, :, start : start + length], t.dtype, t.layout)

    def gather(self, t, dim, index):
        assert t.live and index.live and dim == -1
        assert t.layout == index.layout and index.dtype in ("uint16", "uint32") and t.shape[:3] == index.shape[:3]
        return self.new(t.data.gather(-1, index.data), t.dtype)

    def _moe_grouped_topk(self, scores, bias, *, n_groups, summed_experts_per_group, topk_groups,
                          n_activated_experts, score_func):
        assert scores.live and bias.live and scores.shape == bias.shape
        assert scores.dtype == bias.dtype == "float32" and scores.layout == bias.layout == "tile"
        assert n_groups == 1 and n_activated_experts <= 32 and score_func == "sigmoid"
        keys = torch.sigmoid(scores.data) + bias.data
        keys = keys + (torch.rand(keys.shape, generator=self.gen) * 2 - 1) * DEVICE_KEY_NOISE
        ids = self.mutate_ids(keys.argsort(dim=-1, descending=True)[..., :n_activated_experts])
        return self.new(torch.zeros(1, 1, 1, 1), "bfloat16"), self.new(ids, "uint16")


def route(logits: torch.Tensor, biases: torch.Tensor, valid_len=None, *, device_topk: bool,
          mutate_ids=None, tweak=None, hessian_hook=None) -> SimpleNamespace:
    """Route one chunk [C, 512] through `_moe_chunk_prefill`; return everything the expert kernels would see."""
    C = logits.shape[0]
    tt = FakeTTNN()
    seen = SimpleNamespace(routing=[], shapes=[], tt=tt)

    def combine(y, inv_tt, selected):
        seen.inv = inv_tt.data.to(torch.int64) & 0xFFFFFFFF
        return tt.new(torch.zeros(1, 1, 1, 1))

    def pack(z, gmap_tt, meta_tt, G):
        # Fixed buffers have room for more groups; the kernels read the first G rows only.
        seen.G, seen.gmap = G, gmap_tt.data[:, :, :G].to(torch.int64) & 0xFFFFFFFF
        seen.meta = meta_tt.data.to(torch.int64)
        return tt.new(torch.zeros(1, 1, 1, 1)), tt.new(torch.zeros(1, 1, 1, 1))

    def build(ids, weights, num_experts):
        seen.ids, seen.weights = ids.to(torch.int32), weights.clone()
        return real_build(ids, weights, num_experts)

    def consume(t, **_):
        t.deallocate(True)
        return tt.new(torch.zeros(1, 1, 1, 1))

    real_build = ge.build_group_metadata_cpu
    with patch.object(moe_mod, "ttnn", tt), patch.object(pf, "ttnn", tt), patch.object(ge, "ttnn", tt), \
            patch.object(pf, "all_reduce_tp", consume), \
            patch.object(pf, "clamped_relu2_tt", lambda t, **_: tt.new(t.data)), \
            patch.object(ge, "build_group_metadata_cpu", build), \
            patch.object(ge, "grouped_pack", pack), patch.object(ge, "grouped_combine", combine):
        router = None
        if device_topk:
            router = moe_mod.PrefillRouterTopk("mesh", biases, K, SCALE, ge.PrefillRouteBuffers("mesh", E, K, chunk_sizes=CHUNKS.sizes))
        if mutate_ids is not None:
            tt.mutate_ids = mutate_ids
        if tweak is not None:
            tweak(router)
        weight = FakeTensor(torch.zeros(1, 1, 1, 1), "bfloat16")
        w_gd = FakeTensor(torch.cat([logits, torch.zeros(C, 768)], dim=1)[None, None], "gate_and_down")
        layer = SimpleNamespace(
            idx=5, md="mesh", use_k1=True, num_experts=E, topk=K, routed_scale=SCALE, router_biases=biases,
            prefill_router_topk=router, cfgs={"hifi2_fp32": None, "hifi4_fp32": None}, clamp_scale=16.0,
            norm_eps=1e-5, w_gd=w_gd, sh_w1=weight, sh_w2=weight, up_proj=weight, routed_norm_w=weight,
            get_grouped_experts=lambda: SimpleNamespace(run=lambda *a: None),
        )
        x = FakeTensor(torch.zeros(1, 1, C, 1), "bfloat16")
        persistent = list(tt.tensors)
        tt.device_allocs = 0
        out = pf._moe_chunk_prefill(
            layer, x, x, C, None, routing_log=seen.routing, valid_len=valid_len, moe_shape_log=seen.shapes,
            hessian_hook=hessian_hook,
        )
    leaked = [t for t in tt.tensors if t.live and t is not out and t not in persistent]
    assert not leaked, f"{len(leaked)} device tensors left allocated"
    assert all(t.live for t in persistent)
    if router is not None and C in router.bias_tt:
        assert tt.device_allocs == 0, "metadata must go into the fixed buffers"
        seen.ids, seen.weights = router.buffers.ids[:len(seen.routing)], router.buffers.weights[:len(seen.routing)]
    seen.reread_rows = router.reread_rows if router is not None else None
    return seen


def same(a: SimpleNamespace, b: SimpleNamespace) -> bool:
    return (
        torch.equal(a.ids, b.ids)
        and torch.equal(a.weights.view(torch.int32), b.weights.view(torch.int32))
        and a.G == b.G and torch.equal(a.meta, b.meta) and torch.equal(a.gmap, b.gmap) and torch.equal(a.inv, b.inv)
        and a.routing == b.routing and a.shapes == b.shapes
    )


def random_case(C: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((C, E), generator=g) * 1.5 - 2.5, torch.randn(E, generator=g) * 0.06


def test_random_logits_match_full_readback():
    for C in CHUNKS.sizes + (96,):  # 96 is not a prepared size
        logits, biases = random_case(C, seed=C)
        for vlen in (None, C - 27, 1):
            full = route(logits, biases, vlen, device_topk=False)
            dev = route(logits, biases, vlen, device_topk=True)
            assert same(full, dev), f"C={C} valid_len={vlen}"
            if C in CHUNKS.sizes:
                # Two [C, 32] tensors, plus at most a natural key tie or two; never the whole [C, 512].
                assert dev.reread_rows <= 2, f"C={C}: {dev.reread_rows} rows re-read"
                if dev.reread_rows == 0:
                    assert dev.tt.elements_read == 2 * C * 32
    print("PASS test_random_logits_match_full_readback")


def test_tied_logits_match_full_readback():
    C = 256
    logits, _ = random_case(C, seed=1)
    no_bias = torch.zeros(E)
    for name, tied in (("all equal", torch.zeros(C, E)), ("coarse", (logits * 2).round() / 2)):
        for vlen in (None, 201):
            full = route(tied, no_bias, vlen, device_topk=False)
            dev = route(tied, no_bias, vlen, device_topk=True)
            assert same(full, dev), f"{name} valid_len={vlen}"
            assert dev.reread_rows > 0
    print("PASS test_tied_logits_match_full_readback")


def test_single_tied_row_rereads_one_tile_row():
    C, row = 1024, 777
    logits, _ = random_case(C, seed=2)
    order = logits[row].argsort(descending=True)
    for a, b in ((7, 8), (9, 10)):  # tie inside the top 10, and across its edge
        tied = logits.clone()
        tied[row, order[b]] = tied[row, order[a]]
        full = route(tied, torch.zeros(E), device_topk=False)
        dev = route(tied, torch.zeros(E), device_topk=True)
        assert same(full, dev), f"tie at ranks {a}/{b}"
        assert dev.reread_rows == 1
        assert dev.tt.elements_read == 2 * C * 32 + 32 * E
    print("PASS test_single_tied_row_rereads_one_tile_row")


def test_crowded_cutoff_is_not_trusted():
    """60 distinct keys within the device's error: its top 32 can miss experts of the true top 10."""
    C = 64
    logits = torch.full((C, E), -6.0)
    g = torch.Generator().manual_seed(3)
    for r in range(C):
        crowd = torch.randperm(E, generator=g)[:60]
        logits[r, crowd] = -2.2 + torch.arange(60) * 2.0 ** -21
    full = route(logits, torch.zeros(E), device_topk=False)
    dev = route(logits, torch.zeros(E), device_topk=True)
    assert same(full, dev) and dev.reread_rows == C

    unguarded = route(logits, torch.zeros(E), device_topk=True, tweak=lambda r: setattr(r, "KEY_ERR", -1.0))
    assert unguarded.reread_rows < C and not same(full, unguarded), "case does not exercise the cutoff check"
    print("PASS test_crowded_cutoff_is_not_trusted (including mutation check)")


def test_padded_rows_are_not_routed():
    C, vlen = 128, 100
    logits, _ = random_case(C, seed=4)
    logits[:vlen, 200:] = -9.0  # valid rows route to experts 0..199, padded rows to 200..511
    logits[vlen:, :200] = -9.0
    biases = torch.zeros(E)
    full = route(logits, biases, vlen, device_topk=False)
    hooked = []
    dev = route(logits, biases, vlen, device_topk=True, hessian_hook=lambda *a: hooked.append(a[4]))
    assert same(full, dev)
    assert len(hooked) == 1 and torch.equal(hooked[0], full.ids)
    G = int(dev.meta[0, 0, 0, 0])
    assert (dev.meta[0, 0, 0, 1 : 1 + G] < 200).all()
    tokens = dev.gmap[0, 0, :, :32]
    assert (tokens[tokens != 0xFFFFFFFF] < vlen).all()
    assert (dev.inv[0, 0, vlen:] == 0xFFFFFFFF).all()

    def leak_padded_row(router):
        read = router.read_candidates

        def shifted(rl_tt, valid_len):
            ids, lg = read(rl_tt, valid_len + 1)
            return ids[1:], lg[1:]
        router.read_candidates = shifted

    leaked = route(logits, biases, vlen, device_topk=True, tweak=leak_padded_row)
    assert not same(full, leaked) and (leaked.ids >= 200).any()
    print("PASS test_padded_rows_are_not_routed (including mutation check)")


def test_device_id_order():
    C = 128
    logits, biases = random_case(C, seed=5)
    full = route(logits, biases, device_topk=False)
    # Any order within a row gives the same routing; ids that belong to another row do not.
    assert same(full, route(logits, biases, device_topk=True, mutate_ids=lambda ids: ids.flip(-1)))
    assert not same(full, route(logits, biases, device_topk=True, mutate_ids=lambda ids: ids.roll(1, dims=2)))
    print("PASS test_device_id_order (including mutation check)")


def test_thread_count_does_not_change_the_match():
    """torch.sigmoid's last bit depends on how threads split the logits; the match must hold for any split.

    The best experts sit where a thread's share ends, the only place where scalar code runs. torch 2.5.1 (the engine's)
    has different bits there; torch 2.16 does not, so on 2.16 this test cannot fail for that reason.
    """
    before = torch.get_num_threads()
    try:
        for threads in (3, 7, 8):
            torch.set_num_threads(threads)
            for C, vlen in ((256, 130), (2048, 1999), (4096, 4069)):
                for seed in range(4):
                    logits, biases = random_case(C, seed)
                    share = -(-vlen * E // min(threads, -(-vlen * E // 32768)))
                    flat = logits.view(-1)
                    for end in range(share, vlen * E + 1, share):
                        flat[end - share % 32 : end] += 3.0
                    full = route(logits, biases, vlen, device_topk=False)
                    assert same(full, route(logits, biases, vlen, device_topk=True)), f"{threads} threads, {vlen} rows"
    finally:
        torch.set_num_threads(before)
    print("PASS test_thread_count_does_not_change_the_match")


def test_scattered_ties_read_only_their_tile_rows():
    C, rows = 4096, (3, 1500, 1501, 4090)
    logits, _ = random_case(C, seed=6)
    for r in rows:
        order = logits[r].argsort(descending=True)
        logits[r, order[4]] = logits[r, order[3]]
    full = route(logits, torch.zeros(E), device_topk=False)
    dev = route(logits, torch.zeros(E), device_topk=True)
    assert same(full, dev) and dev.reread_rows == len(rows)
    assert dev.tt.elements_read == 2 * C * 32 + 3 * 32 * E
    print("PASS test_scattered_ties_read_only_their_tile_rows")


def test_bad_device_id_is_rejected():
    logits, biases = random_case(64, seed=7)

    def corrupt(ids):
        ids[0, 0, 5, 31] = E
        return ids

    real_gather = FakeTTNN.gather
    with patch.object(FakeTTNN, "gather", lambda s, t, d, i: real_gather(s, t, d, FakeTensor(i.data % E, i.dtype))):
        try:
            route(logits, biases, device_topk=True, mutate_ids=corrupt)
        except (RuntimeError, IndexError):
            print("PASS test_bad_device_id_is_rejected")
            return
    raise AssertionError("out-of-range expert id was accepted")


def run_all():
    test_random_logits_match_full_readback()
    test_tied_logits_match_full_readback()
    test_single_tied_row_rereads_one_tile_row()
    test_scattered_ties_read_only_their_tile_rows()
    test_crowded_cutoff_is_not_trusted()
    test_padded_rows_are_not_routed()
    test_device_id_order()
    test_thread_count_does_not_change_the_match()
    test_bad_device_id_is_rejected()


if __name__ == "__main__":
    assert C_LIB is not None, f"C helper not usable: {ge._MOE_META_FALLBACK_REASON}; run `make host-kernels`"
    for lib in (C_LIB, None):
        ge._MOE_META_LIB = lib
        print(f"--- metadata backend: {ge.moe_meta_backend()}")
        run_all()
    print("ALL PASSED")
