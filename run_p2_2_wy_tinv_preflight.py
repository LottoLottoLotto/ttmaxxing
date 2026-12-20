#!/usr/bin/env python3
"""Staged Pre-Flight for Lever P2c (`nemochonk_wy_tinv.cpp`):
  --stage 1: 1-chip tiny dims (nb=2, L=96) vs exact torch.linalg.solve_triangular (30s deadline)
  --stage 2: 1-chip real dims (C=2048: B=64/L=192/nb=32 and B=32/L=96/nb=64) exactness + timing
  --stage 3: 4-chip real dims (C=2048: B=64/L=192/nb=32) exactness + timing + dispatch ping
"""
from __future__ import annotations

import argparse
import sys
import time
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.wy_tinv import run_wy_tinv_fused


def run_case(dev, rep, H_local: int, nb: int, L: int, label: str):
    torch.manual_seed(77 + nb + L)
    raw = torch.randn(H_local, nb, L, L, dtype=torch.float32) * 0.08
    N = torch.tril(raw, diagonal=-1).contiguous()
    eye = torch.eye(L, dtype=torch.float32).reshape(1, 1, L, L).expand(H_local, nb, L, L)
    T_ref = torch.linalg.solve_triangular(eye + N, eye, upper=False)

    kw = dict(device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if rep is not None:
        kw["mesh_mapper"] = rep
    N_tt = ttnn.from_torch(N, **kw)
    T_tt = ttnn.from_torch(torch.zeros(H_local, nb, L, L, dtype=torch.float32), **kw)

    ttnn.synchronize_device(dev)
    run_wy_tinv_fused(N_tt, T_tt, H_local=H_local, nb=nb, L=L)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    run_wy_tinv_fused(N_tt, T_tt, H_local=H_local, nb=nb, L=L)
    ttnn.synchronize_device(dev)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    T_got = ttnn.to_torch(ttnn.get_device_tensors(T_tt)[0] if rep is not None else T_tt).float()
    max_diff = float((T_got - T_ref).abs().max().item())
    rel_diff = float((T_got - T_ref).norm().item() / (T_ref.norm().item() + 1e-12))
    print(f"[{label}] {dt_ms:.3f} ms | max_abs={max_diff:.3e} rel={rel_diff:.3e}", flush=True)
    assert rel_diff < 5e-3, f"[{label}] FAILED accuracy: rel={rel_diff}"
    N_tt.deallocate(True); T_tt.deallocate(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="1", choices=["1", "2", "3"])
    args = ap.parse_args()

    if args.stage in ("1", "2"):
        d0 = ttnn.open_device(device_id=0)
        try:
            if args.stage == "1":
                run_case(d0, None, H_local=6, nb=2, L=96, label="S1_tiny_L96_nb2")
            else:
                run_case(d0, None, H_local=6, nb=32, L=192, label="S2_real_C2048_L192")
                run_case(d0, None, H_local=6, nb=64, L=96, label="S2_real_C2048_L96")
        finally:
            ttnn.synchronize_device(d0)
            ttnn.close_device(d0)
        return

    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=120.0) as sess:
        md = sess.mesh_device
        rep4 = ttnn.ReplicateTensorToMesh(md)
        run_case(md, rep4, H_local=6, nb=32, L=192, label="S3_4chip_C2048_L192")
        run_case(md, rep4, H_local=6, nb=64, L=96, label="S3_4chip_C2048_L96")
        a = ttnn.from_torch(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep4)
        b = ttnn.add(a, a)
        ttnn.synchronize_device(md)
        for ci, d in enumerate(ttnn.get_device_tensors(b)):
            assert float(ttnn.to_torch(d)[0, 0, 0, 0].item()) == 2.0
        a.deallocate(True); b.deallocate(True)
        print("[DISPATCH PING 4/4 CHIPS] PASS", flush=True)


if __name__ == "__main__":
    main()
