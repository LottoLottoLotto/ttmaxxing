#!/usr/bin/env python3
"""Q2c Check: test whether stock ttnn.sum (HiFi4/fp32) and 8x8 paged SDPA can replace
safe_sum_last_dim_fp32 and 1x1 SDPA cap on v0.86.0 (33a2dc1c)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.ops import safe_sum_last_dim_fp32


def main() -> int:
    out_path = Path("/home/ttuser/work/nemochonk/raw/q2c_workarounds_check.json")
    res = {}
    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=120) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

        # 1. Stock ttnn.sum (with HiFi4/FP32) vs safe_sum_last_dim_fp32 on M=11 -> M=12 collision test
        g = torch.Generator().manual_seed(42)
        x11 = torch.randn(1, 1, 11, 3072, generator=g, dtype=torch.float32)
        x12 = torch.randn(1, 1, 12, 3072, generator=g, dtype=torch.float32)
        t11 = ttnn.from_torch(x11, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        t12 = ttnn.from_torch(x12, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        s11 = ttnn.sum(t11, dim=-1, keepdim=True, compute_kernel_config=cfg)
        s12 = ttnn.sum(t12, dim=-1, keepdim=True, compute_kernel_config=cfg)
        ttnn.synchronize_device(md)
        y12 = ttnn.to_torch(ttnn.get_device_tensors(s12)[0]).float()
        ref12 = x12.sum(dim=-1, keepdim=True)
        sum_err = float((y12 - ref12).abs().max().item())

        sf11 = safe_sum_last_dim_fp32(t11)
        sf12 = safe_sum_last_dim_fp32(t12)
        ttnn.synchronize_device(md)
        ysf12 = ttnn.to_torch(ttnn.get_device_tensors(sf12)[0]).float()
        safe_err = float((ysf12 - ref12).abs().max().item())
        for t in (t11, t12, s11, s12, sf11, sf12):
            t.deallocate(True)

        # 2. Speed comparison at prefill L2-norm shape [1, 6, 4096, 128]
        x_pf = ttnn.from_torch(torch.randn(1, 6, 4096, 128, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        for _ in range(2):
            o = ttnn.sum(x_pf, dim=-1, keepdim=True, compute_kernel_config=cfg); o.deallocate(True)
            o = safe_sum_last_dim_fp32(x_pf); o.deallocate(True)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for _ in range(10):
            o = ttnn.sum(x_pf, dim=-1, keepdim=True, compute_kernel_config=cfg); o.deallocate(True)
        ttnn.synchronize_device(md)
        ms_stock_sum = (time.perf_counter() - t0) * 1000.0 / 10.0

        t0 = time.perf_counter()
        for _ in range(10):
            o = safe_sum_last_dim_fp32(x_pf); o.deallocate(True)
        ttnn.synchronize_device(md)
        ms_safe_sum = (time.perf_counter() - t0) * 1000.0 / 10.0
        x_pf.deallocate(True)

        res["sum_11_12_collision"] = {
            "stock_sum_hifi4_err": round(sum_err, 6),
            "safe_sum_err": round(safe_err, 6),
            "stock_sum_still_buggy": bool(sum_err > 1e-3),
            "prefill_4096x128_stock_sum_ms": round(ms_stock_sum, 3),
            "prefill_4096x128_safe_sum_ms": round(ms_safe_sum, 3),
        }
        print(json.dumps(res, indent=2), flush=True)

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
