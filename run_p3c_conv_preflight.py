#!/usr/bin/env python3
"""Staged pre-flight for Lever P3c `nemochonk_gdp_conv_silu_split.cpp`:
  Stage 1: 1-chip tiny (M=64, 30s deadline)
  Stage 2: 1-chip real (M=2048 & M=4096)
  Stage 3: 4-chip real (M=2048 & M=4096 + 4/4 dispatch ping)
"""
from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.gdp_conv_split import run_gdp_conv_silu_split


def ref_conv_silu_split(qkvg_bf: torch.Tensor, prev3_bf: torch.Tensor, cw_bf: torch.Tensor):
    M = qkvg_bf.shape[2]
    qkv = qkvg_bf[0, 0, :, :4224].float()
    ext = torch.cat([prev3_bf[0, 0, 29:32, :].float(), qkv], dim=0) # [M+3, 4224]
    acc = torch.zeros_like(qkv)
    for tap in range(4):
        acc = acc + ext[tap : tap + M, :] * cw_bf[tap].float().unsqueeze(0)
    y = F.silu(acc)
    q = y[:, :768].reshape(1, M, 6, 128).transpose(1, 2).contiguous()
    k = y[:, 768:3072].reshape(1, M, 6, 384).transpose(1, 2).reshape(1, 6, M * 3, 128).contiguous()
    v = y[:, 3072:4224].reshape(1, M, 6, 192).transpose(1, 2).reshape(1, 6, M * 3, 64).contiguous()
    return q, k, v


def run_case(dev, M: int, mesh: bool, label: str):
    torch.manual_seed(42)
    qkvg_pt = (torch.randn(1, 1, M, 4608, dtype=torch.bfloat16) * 0.3)
    prev_pt = (torch.randn(1, 1, 32, 4224, dtype=torch.bfloat16) * 0.3)
    cw_4 = (torch.randn(4, 4224, dtype=torch.bfloat16) * 0.3)
    cw_tiles = cw_4.unsqueeze(1).expand(4, 32, 4224).reshape(1, 1, 128, 4224).contiguous()
    q_ref, k_ref, v_ref = ref_conv_silu_split(qkvg_pt, prev_pt, cw_4)

    kw = dict(device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    if mesh:
        kw["mesh_mapper"] = ttnn.ReplicateTensorToMesh(dev)
    qkvg_tt = ttnn.from_torch(qkvg_pt, **kw)
    prev_tt = ttnn.from_torch(prev_pt, **kw)
    cw_tt = ttnn.from_torch(cw_tiles, **kw)

    q_out = ttnn.empty((1, 6, M, 128), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    k_out = ttnn.empty((1, 6, M * 3, 128), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    v_out = ttnn.empty((1, 6, M * 3, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

    # Warmup + timed
    run_gdp_conv_silu_split(qkvg_tt, prev_tt, cw_tt, q_out, k_out, v_out, M=M)
    ttnn.synchronize_device(dev)
    n_it = 3 if M >= 2048 else 1
    t0 = time.perf_counter()
    for _ in range(n_it):
        run_gdp_conv_silu_split(qkvg_tt, prev_tt, cw_tt, q_out, k_out, v_out, M=M)
    ttnn.synchronize_device(dev)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_it

    q_got = ttnn.to_torch(ttnn.get_device_tensors(q_out)[0] if mesh else q_out).float()
    k_got = ttnn.to_torch(ttnn.get_device_tensors(k_out)[0] if mesh else k_out).float()
    v_got = ttnn.to_torch(ttnn.get_device_tensors(v_out)[0] if mesh else v_out).float()

    qe = float((q_got - q_ref).abs().max().item())
    ke = float((k_got - k_ref).abs().max().item())
    ve = float((v_got - v_ref).abs().max().item())
    print(f"[{label}] {dt_ms:.3f} ms | max_abs q={qe:.3e} k={ke:.3e} v={ve:.3e}", flush=True)
    assert qe < 2e-2 and ke < 2e-2 and ve < 2e-2, f"Mismatch: q={qe}, k={ke}, v={ve}"
    for x in (qkvg_tt, prev_tt, cw_tt, q_out, k_out, v_out):
        x.deallocate(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    args = ap.parse_args()
    if args.stage in (1, 2):
        dev = ttnn.open_device(device_id=0)
        try:
            if args.stage == 1:
                run_case(dev, 64, False, "S1_tiny_M64")
            else:
                run_case(dev, 2048, False, "S2_real_M2048")
                run_case(dev, 4096, False, "S2_real_M4096")
        finally:
            ttnn.close_device(dev)
    else:
        with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=50.0) as sess:
            md = sess.mesh_device
            run_case(md, 2048, True, "S3_4chip_M2048")
            run_case(md, 4096, True, "S3_4chip_M4096")
            # 4-chip dispatch ping
            a = ttnn.from_torch(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
            b = ttnn.add(a, a)
            for ci, shard in enumerate(ttnn.get_device_tensors(b)):
                assert float((ttnn.to_torch(shard).float() - 2.0).abs().max().item()) == 0.0
            a.deallocate(True); b.deallocate(True)
            print("[DISPATCH PING 4/4 CHIPS] PASS", flush=True)


if __name__ == "__main__":
    main()
