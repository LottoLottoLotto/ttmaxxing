#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage 1-chip check of the fused GDP prefill op list (`TTMX_FUSED_GDP_PREFILL`).

One real GDP layer with the first chip's share of its weights (6 of 24 heads), through the real
`forward_k2_k3_inplace`; only the 4-chip all-reduce is left out. For C = 64, 512, 4096 it runs two full chunks, a
padded one and a padded 64-row chunk on one state, with both op lists, and compares after every chunk:
  - the layer output (valid rows), the recurrent state S, and both conv histories: bit equality and max_abs;
  - ms per layer, synchronized only at its ends, and program-cache growth after the first pass;
  - ms and launches per op at the largest C, synchronized around every op (slower in total than the layer time).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ttmx.blocks.gdp as gdp  # noqa: E402
import ttmx.blocks.gdp_wy_prefill as wy  # noqa: E402
import ttmx.blocks.ops as ops  # noqa: E402
import ttmx.kernels.gdp_conv_split as conv_split  # noqa: E402
import ttmx.kernels.wy_scan as wy_scan  # noqa: E402
import ttmx.kernels.wy_tinv as wy_tinv  # noqa: E402
from nemochonk_ref import WeightStore  # noqa: E402
from ttmx.backend.ttnn.lifecycle import SingleDeviceSession  # noqa: E402

FLAG = "TTMX_FUSED_GDP_PREFILL"
CHUNKS = (64, 512, 4096)
TP = 4


def load_layer(dev, model_dir: Path, idx: int):
    """GDPLayerTT with the weights chip 0 holds in the engine (BFP8 projections, as in the default precision)."""
    params = json.loads((model_dir / "params.json").read_text())
    store, p, g = WeightStore(model_dir=model_dir), f"layers.{idx}.attention", params["gdp"]
    H, Dk, Dv, Nh = g["n_qk_heads"] // TP, g["qk_head_dim"], g["v_head_dim"], g["num_householder"]

    def up(t: torch.Tensor, dtype=ttnn.float32):
        return ttnn.from_torch(t.contiguous(), device=dev, dtype=dtype, layout=ttnn.TILE_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def proj(names: List[str], **k):
        fused = gdp._fuse_tp_projs([store.get(f"{p}.{n}.weight") for n in names], tp=TP, **k)
        return up(fused[: fused.shape[0] // TP].T[None, None].to(torch.bfloat16), ttnn.bfloat8_b)

    conv = [store.get(f"{p}.{n}_conv1d.weight").float() for n in "qkv"]
    own_conv = torch.cat([w[: w.shape[0] // TP] for w in conv])  # [4224, 4]
    conv_k2 = gdp.pack_conv_weights_for_k2(*conv, num_heads_total=H * TP, dk=Dk, dv=Dv, nh=Nh)
    layer = object.__new__(gdp.GDPLayerTT)
    layer.__dict__.update(
        md=dev, idx=idx, cfgs=ops.make_compute_configs(dev), norm_eps=params["norm_eps"],
        H=H, Dk=Dk, Dv=Dv, Nh=Nh, q_scale=Dk ** -0.5, _conv32_dummy=None, _k2_conv_kernels={},
        wqkvg=proj(["wq", "wk", "wv", "wo_gate"]), w_db=proj(["w_decay", "w_beta"], pad_each_to=32),
        wo=up(store.get(f"{p}.wo.weight")[:, : H * Dv].T[None, None].to(torch.bfloat16), ttnn.bfloat8_b),
        qkv_conv_4=[up(own_conv[:, k][None, None, None].to(torch.bfloat16), ttnn.bfloat16) for k in range(4)],
        conv_w_k2=up(conv_k2[:, :H]),
        neg_exp_A=up(-torch.exp(store.get(f"{p}.decay.A_log").float()[:H]).reshape(1, H, 1, 1)),
        dt_bias=up(store.get(f"{p}.decay.dt_bias").float()[:H].reshape(1, H, 1, 1)),
        o_norm_w=up(store.get(f"{p}.o_norm.weight").float()[: H * Dv].reshape(1, H, 1, Dv)),
    )
    return layer


def host(t) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def compare(a: torch.Tensor, b: torch.Tensor) -> Dict[str, Any]:
    ints = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[a.dtype]
    return {"bit_equal": torch.equal(a.contiguous().view(ints), b.contiguous().view(ints)),
            "max_abs": float((a.float() - b.float()).abs().max())}


def run_chunks(layer, xs, plan: List[Tuple[int, int]], fused: bool, capture: bool):
    """Run the chunks on a fresh state. Return ms per chunk and, if `capture`, everything later code can see."""
    dev, seen, ms = layer.md, {}, []
    state = layer.init_state(include_legacy_conv=False)
    with patch.dict("os.environ", {FLAG: "1" if fused else "0"}), patch.object(gdp, "all_reduce_tp", lambda t, **k: t):
        for i, ((C, valid), x) in enumerate(zip(plan, xs)):
            masks = gdp.build_gdp_valid_masks(dev, C, valid, ops.rep_mapper(dev))
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = layer.forward_k2_k3_inplace(x, state, C, {}, valid_len=valid, valid_masks=masks or None)
            ttnn.synchronize_device(dev)
            ms.append((time.perf_counter() - t0) * 1000.0)
            if capture:
                seen[f"chunk{i} C={C} valid={valid} output"] = host(out)[:, :, :valid]
                for name in ("S", "conv_packed", "conv_tail3_rm"):
                    seen[f"chunk{i} C={C} valid={valid} {name}"] = host(getattr(state, name))
            out.deallocate(True)
            gdp.free_gdp_valid_masks(masks)
    for t in (state.S, state.conv_packed, state.conv_tail3_rm):
        t.deallocate(True)
    return ms, seen


class OpTimer:
    """Stands in for the `ttnn` module and times every launch, synchronized on both sides."""

    OPS = ("linear matmul mul multiply add subtract exp clamp silu softplus sigmoid rms_norm typecast slice concat "
           "repeat transpose permute to_layout copy generic_op").split()

    def __init__(self, dev) -> None:
        self._dev, self.rows = dev, []
        self.experimental = SimpleNamespace(**{
            n: self._timed(n, getattr(ttnn.experimental, n)) for n in ("nlp_create_qkv_heads", "nlp_concat_heads")
        })
        for n in self.OPS:
            setattr(self, n, self._timed(n, getattr(ttnn, n)))

    def __getattr__(self, name):
        return getattr(ttnn, name)

    def _timed(self, name, fn):
        def call(*args, **kwargs):
            ttnn.synchronize_device(self._dev)
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            ttnn.synchronize_device(self._dev)
            first = out[0] if isinstance(out, (tuple, list)) else out
            tensors = args[0] if name == "generic_op" else [first]
            shape = list(tensors[-1].shape) if tensors[-1] is not None else []
            self.rows.append((name, shape, (time.perf_counter() - t0) * 1000.0))
            return out
        return call


def profile(layer, xs, plan, fused: bool) -> Dict[str, Any]:
    timer = OpTimer(layer.md)
    modules = (gdp, wy, ops, conv_split, wy_scan, wy_tinv)
    patches = [patch.object(m, "ttnn", timer) for m in modules]
    for p in patches:
        p.start()
    try:
        run_chunks(layer, xs[:1], plan[:1], fused, capture=False)
    finally:
        for p in patches:
            p.stop()
    return {"launches": len(timer.rows), "ms_sum": round(sum(r[2] for r in timer.rows), 3),
            "ops": [f"{name} {shape}: {ms:.3f}" for name, shape, ms in timer.rows]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--model-dir", default=os.environ.get(
        "NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    ap.add_argument("--out", default=str(ROOT / "raw" / "fused_gdp_1chip.json"))
    ap.add_argument("--deadline", type=float, default=120.0)
    args = ap.parse_args()

    res: Dict[str, Any] = {"stage": "fused_gdp_1chip", "layer": args.layer, "chunks": {}}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    with SingleDeviceSession(device_id=0, deadline_s=args.deadline) as sess:
        dev = sess.device
        layer = load_layer(dev, Path(args.model_dir), args.layer)
        for C in CHUNKS:
            plan = [(C, C), (C, C), (C, C - 27), (64, 50)]
            xs = [ttnn.from_torch(torch.randn((1, 1, c, 3072), generator=g).to(torch.bfloat16), device=dev,
                                  dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for c, _ in plan]
            got = {f: run_chunks(layer, xs, plan, f, capture=True)[1] for f in (False, True)}
            diffs = {k: compare(v, got[True][k]) for k, v in got[False].items()}
            programs = int(dev.num_program_cache_entries())
            ms: Dict[bool, List[float]] = {False: [], True: []}
            for _ in range(args.reps):
                for f in (False, True):
                    ms[f].append(run_chunks(layer, xs, plan, f, capture=False)[0][1])
                sess.check_health(f"C={C}")
            grown = int(dev.num_program_cache_entries()) - programs
            row: Dict[str, Any] = {
                "ms_per_layer": {"today": round(statistics.median(ms[False]), 3), "fused": round(statistics.median(ms[True]), 3)},
                "bit_equal": all(d["bit_equal"] for d in diffs.values()),
                "max_abs": max(d["max_abs"] for d in diffs.values()),
                "differing": {k: d["max_abs"] for k, d in diffs.items() if not d["bit_equal"]},
                "program_cache_growth": grown,
            }
            row["pass"] = row["bit_equal"] and grown == 0
            res["chunks"][str(C)] = row
            print(f"[fused-gdp-1chip] C={C}: {json.dumps(row)}", flush=True)
            path.write_text(json.dumps(res, indent=2))
            if C == max(CHUNKS):
                res["op_profile"] = {n: profile(layer, xs, plan, f) for n, f in (("today", False), ("fused", True))}
            for x in xs:
                x.deallocate(True)
    res["all_pass"] = all(r["pass"] for r in res["chunks"].values())
    path.write_text(json.dumps(res, indent=2))
    print(f"[fused-gdp-1chip] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
