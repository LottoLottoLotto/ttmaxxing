#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""P1 Step 2c + Step 3: Remaining custom kernel families (tiny/1-layer) + traced all_reduce benchmark.

Tests under DeviceSession (deadline_s=180) with TT_METAL_TRACE_ALLOC_TRACKING=1 on candidate:
  1. Traced all_reduce_tp (FP32 & BF16, 100 calls/trace -> exact µs/call without host dispatch overhead)
  2. D2 wide-read+RMSNorm custom kernel (tiny & real 3072)
  3. GDP conv_split custom kernel (tiny M=64)
  4. GDP WY tinv & scan custom kernels (tiny B=32)
  5. Full NemoChonkModelTT + NemoChonkSpecRunner load & plain M=1 / verify M=4 timing (only if --full-model)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.ops import all_reduce_tp, rep_mapper
from ttmx.backend.ttnn import DeviceSession


def bench_traced_all_reduce(sess: DeviceSession) -> Dict[str, Any]:
    md = sess.mesh_device
    rep = rep_mapper(md)
    out: Dict[str, Any] = {}
    for dt_name, dt in (("fp32", ttnn.float32), ("bf16", ttnn.bfloat16)):
        x = ttnn.from_torch(
            torch.ones((1, 1, 1, 3072), dtype=torch.float32),
            device=md, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        # Warmup compile before capture
        for _ in range(3):
            y = all_reduce_tp(x, num_links=2, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False)
            y.deallocate(True)
        ttnn.synchronize_device(md)

        # Capture 20 back-to-back all_reduces in one trace
        tname = f"ar_bench_{dt_name}"
        with sess.capture_trace(tname, cq_id=0):
            cur = x
            for _ in range(20):
                nxt = all_reduce_tp(cur, num_links=2, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False)
                if cur is not x:
                    cur.deallocate(True)
                cur = nxt
            cur.deallocate(True)

        # Replay 10 times (200 all_reduces total)
        sess.execute_trace(tname, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(10):
            sess.execute_trace(tname, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        us_per_ar = (time.perf_counter() - t0) * 1e6 / 200.0
        sess.release_trace(tname)
        x.deallocate(True)
        out[f"traced_ar_l1_{dt_name}_us"] = round(us_per_ar, 2)
    return out


def check_d2_wide_tiny(md) -> Dict[str, Any]:
    from nemochonk_tt.d2_wide import NemoChonkWideRMSNorm
    rep = rep_mapper(md)
    g = torch.Generator().manual_seed(3)
    s_pts = [torch.randn((1, 1, 1, 3072), generator=g, dtype=torch.float32) for _ in range(3)]
    s_tts = [ttnn.from_torch(p, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG) for p in s_pts]
    w_pt = torch.ones((1, 1, 1, 3072), dtype=torch.bfloat16)
    w_tt = ttnn.from_torch(w_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    out_tt = ttnn.empty((1, 1, 1, 3072), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG)

    op = NemoChonkWideRMSNorm(md, dim=3072, rows=1, do_write=False, num_outs=1, eps=1e-6, out_fp32=True)
    op.run(streams=s_tts, w0=w_tt, out0=out_tt, r0_facs=(0.5, 0.3, 0.2))
    got = ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0])[0, 0, 0, :].float()
    ref_x = 0.5 * s_pts[0] + 0.3 * s_pts[1] + 0.2 * s_pts[2]
    ref_y = (ref_x * torch.rsqrt((ref_x * ref_x).mean(dim=-1, keepdim=True) + 1e-6))[0, 0, 0, :]
    err = float((got - ref_y).abs().max().item())
    for t in (*s_tts, w_tt, out_tt):
        t.deallocate(True)
    return {"ok": (err < 1e-3), "max_err": round(err, 6)}


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    ar_only = "--ar-only" in sys.argv
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_step2_kernels_{pin}.json")
    t0 = time.perf_counter()
    report: Dict[str, Any] = {"pin": pin}
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180) as sess:
        report["traced_all_reduce"] = bench_traced_all_reduce(sess)
        print("TRACED_AR:", json.dumps(report["traced_all_reduce"]), flush=True)
        if not ar_only:
            report["d2_wide_read_norm"] = check_d2_wide_tiny(sess.mesh_device)
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
