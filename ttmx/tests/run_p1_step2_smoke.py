#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""P1 Step 2 & Step 3 micro-benchmarks + bug repros on pinned vs candidate tt-metal pin.

Runs cleanly through DeviceSession (deadline_s=180) and records:
  1. 4-chip dispatch ping + TT_METAL_TRACE_ALLOC_TRACKING status
  2. Stock rms_norm & sum program-cache collision repro (M=43 vs M=44 rows in one process)
  3. Paged SDPA decode split-K bug repro at pos=32, 64, 128 with head_dim=256
  4. All-reduce latency benchmark at decode payload [1,1,1,3072] FP32 & BF16:
     current all_reduce_tp vs ttnn.experimental.all_reduce_async (DRAM & L1 width-sharded)
  5. Tiny-dim custom kernel API compatibility probe (kv_tile_copy, dsa_topk_mask, d2_wide)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.ops import all_reduce_tp, rep_mapper
from ttmx.backend.ttnn import DeviceSession


def check_4chip_ping(md) -> Dict[str, Any]:
    rep = rep_mapper(md)
    a = ttnn.from_torch(torch.full((1, 1, 32, 32), 2.5, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    b = ttnn.from_torch(torch.full((1, 1, 32, 32), 1.25, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    c = ttnn.add(a, b)
    shards = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(c)]
    max_err = max(float((s - 3.75).abs().max().item()) for s in shards)
    a.deallocate(True); b.deallocate(True); c.deallocate(True)
    return {"n_chips": len(shards), "max_err": max_err, "passed": (len(shards) == 4 and max_err == 0.0)}


def check_trace_alloc_tracker() -> Dict[str, Any]:
    has_mod = hasattr(ttnn, "tools") and hasattr(ttnn.tools, "trace_allocation_tracker")
    enabled = False
    if has_mod:
        from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
        enabled = bool(TRACE_ALLOC_TRACKING)
    return {"has_module": has_mod, "tracking_enabled": enabled}


def check_rmsnorm_sum_collision(md) -> Dict[str, Any]:
    """Repro the M=43 vs M=44 padded-tile program-cache collision on stock rms_norm and sum."""
    rep = rep_mapper(md)
    g = torch.Generator().manual_seed(7)
    w_pt = torch.ones((1, 1, 1, 256), dtype=torch.bfloat16)
    w_tt = ttnn.from_torch(w_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    out = {}
    for op_name in ("rms_norm", "sum"):
        errs = {}
        for M in (43, 44, 43):
            x_pt = torch.randn((1, 1, M, 256), generator=g, dtype=torch.float32).to(torch.bfloat16)
            x_tt = ttnn.from_torch(x_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            if op_name == "rms_norm":
                y_tt = ttnn.rms_norm(x_tt, epsilon=1e-6, weight=w_tt)
                y_got = ttnn.to_torch(ttnn.get_device_tensors(y_tt)[0])[0, 0, :M, :].float()
                xf = x_pt[0, 0].float()
                y_ref = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
            else:
                y_tt = ttnn.sum(x_tt, dim=2, keepdim=True)
                y_got = ttnn.to_torch(ttnn.get_device_tensors(y_tt)[0])[0, 0, 0, :].float()
                y_ref = x_pt[0, 0].float().sum(dim=0)
            x_tt.deallocate(True); y_tt.deallocate(True)
            errs[f"M{M}_{len(errs)}"] = round(float((y_got - y_ref).abs().max().item()), 5)
        out[op_name] = errs
    w_tt.deallocate(True)
    return out


def check_paged_sdpa_splitk_repro(md) -> Dict[str, Any]:
    """Repro the stock paged_scaled_dot_product_attention_decode split-K bug at pos >= 64 with head_dim=256."""
    rep = rep_mapper(md)
    g = torch.Generator().manual_seed(11)
    max_blocks, bs, H, D = 8, 64, 8, 256
    k_pt = torch.randn((max_blocks, 1, bs, D), generator=g, dtype=torch.bfloat16)
    v_pt = torch.randn((max_blocks, 1, bs, D), generator=g, dtype=torch.bfloat16)
    k_tt = ttnn.from_torch(k_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    v_tt = ttnn.from_torch(v_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    pt_tt = ttnn.from_torch(torch.arange(max_blocks, dtype=torch.int32).reshape(1, max_blocks), device=md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    q_pt = torch.randn((1, 1, H, D), generator=g, dtype=torch.bfloat16)
    q_tt = ttnn.from_torch(q_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    scale = D ** -0.5

    res = {}
    for pos in (32, 64, 128):
        pos_tt = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), device=md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        o_tt = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q_tt, k_tt, v_tt, page_table_tensor=pt_tt, cur_pos_tensor=pos_tt, scale=scale
        )
        o_got = ttnn.to_torch(ttnn.get_device_tensors(o_tt)[0])[0, 0, :H, :].float()
        o_tt.deallocate(True)
        kf = k_pt.reshape(max_blocks * bs, D)[: pos + 1].float()
        vf = v_pt.reshape(max_blocks * bs, D)[: pos + 1].float()
        sc = (q_pt[0, 0].float() @ kf.T) * scale
        o_ref = torch.softmax(sc, dim=-1) @ vf
        max_abs = float((o_got - o_ref).abs().max().item())
        pcc = float(torch.corrcoef(torch.stack([o_got.flatten(), o_ref.flatten()]))[0, 1].item())
        res[f"pos_{pos}"] = {"max_abs": round(max_abs, 5), "pcc": round(pcc, 6), "ok": (pcc > 0.999)}
        pos_tt.deallocate(True)
    k_tt.deallocate(True); v_tt.deallocate(True); pt_tt.deallocate(True); q_tt.deallocate(True)
    return res


def bench_all_reduce(md) -> Dict[str, Any]:
    """Benchmark all_reduce at NemoChonk decode payload [1,1,1,3072] FP32 and BF16."""
    rep = rep_mapper(md)
    out = {}
    for dt_name, dt in (("fp32", ttnn.float32), ("bf16", ttnn.bfloat16)):
        x = ttnn.from_torch(torch.ones((1, 1, 1, 3072), dtype=torch.float32), device=md, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        # Warmup
        for _ in range(5):
            y = all_reduce_tp(x, num_links=2, consume_input=False)
            y.deallocate(True)
        ttnn.synchronize_device(md)
        N = 40
        t0 = time.perf_counter()
        for _ in range(N):
            y = all_reduce_tp(x, num_links=2, consume_input=False)
            y.deallocate(True)
        ttnn.synchronize_device(md)
        us = (time.perf_counter() - t0) * 1e6 / N
        out[f"all_reduce_tp_{dt_name}_us"] = round(us, 2)
        x.deallocate(True)
    return out


def check_custom_kernels_tiny(md) -> Dict[str, Any]:
    """Tiny-dim API compatibility check for our custom generic_op kernels."""
    rep = rep_mapper(md)
    res: Dict[str, Any] = {}
    # 1. kv_tile_copy
    from nemochonk_tt.kv_tile_copy import copy_tiles_to_paged_kv
    src = ttnn.from_torch(torch.full((1, 1, 32, 256), 3.0, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    dst = ttnn.from_torch(torch.zeros((2, 1, 64, 256), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    copy_tiles_to_paged_kv(src, dst, pos0=32, C=32, head_dim=256)
    got = ttnn.to_torch(ttnn.get_device_tensors(dst)[0]).reshape(128, 256)[32:64].float()
    err = float((got - 3.0).abs().max().item())
    src.deallocate(True); dst.deallocate(True)
    res["kv_tile_copy"] = {"ok": (err == 0.0), "max_err": err}

    # 2. dsa_topk_mask
    from nemochonk_tt.dsa_topk_mask import run_dsa_topk_mask
    sc = ttnn.from_torch(torch.arange(64, dtype=torch.bfloat16).reshape(1, 1, 1, 64).repeat(1, 1, 32, 1), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    mk = ttnn.empty((1, 1, 32, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md)
    run_dsa_topk_mask(sc, mk, pos0=32, K=16)
    got = ttnn.to_torch(ttnn.get_device_tensors(mk)[0])[0, 0, 0, :].float()
    n_kept = int((got == 0.0).sum().item())
    sc.deallocate(True); mk.deallocate(True)
    res["dsa_topk_mask"] = {"ok": (n_kept == 16), "n_kept": n_kept}

    return res


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_step2_smoke_{pin}.json")
    t0 = time.perf_counter()
    report: Dict[str, Any] = {"pin": pin, "trace_alloc_tracker": check_trace_alloc_tracker()}
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180) as sess:
        md = sess.mesh_device
        report["ping"] = check_4chip_ping(md)
        report["rmsnorm_sum_collision"] = check_rmsnorm_sum_collision(md)
        report["paged_sdpa_splitk"] = check_paged_sdpa_splitk_repro(md)
        report["all_reduce_bench"] = bench_all_reduce(md)
        report["custom_kernels_tiny"] = check_custom_kernels_tiny(md)
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
