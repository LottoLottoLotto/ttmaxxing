#!/usr/bin/env python3
"""Staged Pre-Flight for Lever P2b (`nemochonk_wy_scan.cpp`):
  --stage 1: 1-chip tiny dims (nb=2, B=32, L=96) vs exact PyTorch FP32 ref (30s deadline)
  --stage 2: 1-chip real dims (C=2048: B=64/nb=32 and B=32/nb=64) exactness + timing
  --stage 3: 4-chip real dims (C=2048: B=64/nb=32) exactness + timing + dispatch ping
"""
from __future__ import annotations

import argparse
import sys
import time
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.wy_scan import run_wy_scan_fused


def ref_wy_scan(U, W, qd, intra, kdec, gl, S0):
    H, nb, B, Dk = qd.shape
    Dv = U.shape[-1]
    S = S0.clone()
    outs = []
    for b in range(nb):
        v_prime = torch.matmul(W[:, b], S)
        v_new = U[:, b] - v_prime
        o_b = torch.matmul(qd[:, b], S) + torch.matmul(intra[:, b], v_new)
        outs.append(o_b)
        S = S * gl[:, b] + torch.matmul(kdec[:, b], v_new)
    return torch.stack(outs, dim=1), S


def run_case(dev, rep, H_local: int, nb: int, B: int, label: str):
    L = B * 3
    Dk, Dv = 128, 64
    torch.manual_seed(123 + nb + B)
    U = torch.randn(H_local, nb, L, Dv, dtype=torch.float32) * 0.05
    W = torch.randn(H_local, nb, L, Dk, dtype=torch.float32) * 0.02
    qd = torch.randn(H_local, nb, B, Dk, dtype=torch.float32) * 0.05
    intra = torch.randn(H_local, nb, B, L, dtype=torch.float32) * 0.02
    kdec = torch.randn(H_local, nb, Dk, L, dtype=torch.float32) * 0.02
    gl = torch.rand(H_local, nb, 1, 1, dtype=torch.float32) * 0.4 + 0.5
    S0 = torch.randn(H_local, Dk, Dv, dtype=torch.float32) * 0.1

    O_ref, S_ref = ref_wy_scan(U, W, qd, intra, kdec, gl, S0)

    kw = dict(device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if rep is not None:
        kw["mesh_mapper"] = rep
    U_tt = ttnn.from_torch(U, **kw)
    W_tt = ttnn.from_torch(W, **kw)
    qd_tt = ttnn.from_torch(qd, **kw)
    in_tt = ttnn.from_torch(intra, **kw)
    kd_tt = ttnn.from_torch(kdec, **kw)
    gl_tt = ttnn.from_torch(gl, **kw)
    S_in_tt = ttnn.from_torch(S0.unsqueeze(0), **kw)
    O_out_tt = ttnn.from_torch(torch.zeros(H_local, nb, B, Dv, dtype=torch.float32), **kw)
    S_out_tt = ttnn.from_torch(torch.zeros(1, H_local, Dk, Dv, dtype=torch.float32), **kw)

    ttnn.synchronize_device(dev)
    run_wy_scan_fused(U_tt, W_tt, qd_tt, in_tt, kd_tt, gl_tt, S_in_tt, O_out_tt, S_out_tt, H_local=H_local, nb=nb, B=B, L=L)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    run_wy_scan_fused(U_tt, W_tt, qd_tt, in_tt, kd_tt, gl_tt, S_in_tt, O_out_tt, S_out_tt, H_local=H_local, nb=nb, B=B, L=L)
    ttnn.synchronize_device(dev)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    O_got = ttnn.to_torch(ttnn.get_device_tensors(O_out_tt)[0] if rep is not None else O_out_tt).float()
    S_got = ttnn.to_torch(ttnn.get_device_tensors(S_out_tt)[0] if rep is not None else S_out_tt)[0].float()

    o_max = float((O_got - O_ref).abs().max().item())
    s_max = float((S_got - S_ref).abs().max().item())
    o_rel = float((O_got - O_ref).norm().item() / (O_ref.norm().item() + 1e-12))
    s_rel = float((S_got - S_ref).norm().item() / (S_ref.norm().item() + 1e-12))
    print(f"[{label}] {dt_ms:.3f} ms | O max={o_max:.3e} rel={o_rel:.3e} | S max={s_max:.3e} rel={s_rel:.3e}", flush=True)
    assert o_rel < 5e-3 and s_rel < 5e-3, f"[{label}] FAILED accuracy: o_rel={o_rel}, s_rel={s_rel}"
    for t in (U_tt, W_tt, qd_tt, in_tt, kd_tt, gl_tt, S_in_tt, O_out_tt, S_out_tt):
        t.deallocate(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="1", choices=["1", "2", "3"])
    args = ap.parse_args()

    if args.stage in ("1", "2"):
        d0 = ttnn.open_device(device_id=0)
        try:
            if args.stage == "1":
                run_case(d0, None, H_local=6, nb=2, B=32, label="S1_tiny_B32_nb2")
            else:
                run_case(d0, None, H_local=6, nb=32, B=64, label="S2_real_C2048_B64")
                run_case(d0, None, H_local=6, nb=64, B=32, label="S2_real_C2048_B32")
        finally:
            ttnn.synchronize_device(d0)
            ttnn.close_device(d0)
        return

    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=120.0) as sess:
        md = sess.mesh_device
        rep4 = ttnn.ReplicateTensorToMesh(md)
        run_case(md, rep4, H_local=6, nb=32, B=64, label="S3_4chip_C2048_B64")
        run_case(md, rep4, H_local=6, nb=64, B=32, label="S3_4chip_C2048_B32")
        a = ttnn.from_torch(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep4)
        b = ttnn.add(a, a)
        ttnn.synchronize_device(md)
        for ci, d in enumerate(ttnn.get_device_tensors(b)):
            assert float(ttnn.to_torch(d)[0, 0, 0, 0].item()) == 2.0
        a.deallocate(True); b.deallocate(True)
        print("[DISPATCH PING 4/4 CHIPS] PASS", flush=True)


if __name__ == "__main__":
    main()
