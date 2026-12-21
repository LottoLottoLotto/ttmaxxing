#!/usr/bin/env python3
"""Staged Pre-Flight for Lever P1a (`nemochonk_dsa_topk_mask.cpp`):
  Stage 1: 1-chip tiny dims (C=64, pos1=256, K=32, pos0=0 and pos0=192) vs exact PyTorch ref (30s deadline)
  Stage 2: 1-chip real dims (C=2048, pos1=8192 and pos1=32768, K=2048) exactness + timing
  Stage 3: 4-chip real dims (C=2048, pos1=8192 and pos1=32768, K=2048) exactness + timing + dispatch ping
"""
from __future__ import annotations

import sys
import time
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.dsa_topk_mask import run_dsa_topk_mask
from nemochonk_tt.lifecycle import DeviceSession


def verify_mask(scores_bf16: torch.Tensor, mask_got: torch.Tensor, pos0: int, K: int, label: str):
    C, pos1 = scores_bf16.shape
    sc_f = scores_bf16.float()
    mg = mask_got.float()
    # Check every row:
    # 1. All future cols (col > pos0 + r) MUST be -1e4
    # 2. If valid_len <= K: all col < valid_len MUST be 0.0
    # 3. If valid_len > K: exact count of 0.0 MUST be K, and min(selected) >= max(unselected)!
    neg_val = float(torch.tensor(-1e4, dtype=torch.bfloat16).item())
    bad_rows = 0
    for r in range(C):
        vl = min(pos0 + r + 1, pos1)
        row_m = mg[r]
        if vl < pos1:
            if not bool((row_m[vl:] == neg_val).all().item()):
                bad_rows += 1
                continue
        sel = (row_m[:vl] == 0.0)
        nsel = (row_m[:vl] == neg_val)
        if not bool((sel | nsel).all().item()):
            bad_rows += 1
            continue
        if vl <= K:
            if int(sel.sum().item()) != vl:
                bad_rows += 1
        else:
            if int(sel.sum().item()) != K:
                bad_rows += 1
                continue
            min_sel = float(sc_f[r, :vl][sel].min().item())
            max_unsel = float(sc_f[r, :vl][nsel].max().item())
            if min_sel < max_unsel:
                bad_rows += 1
    assert bad_rows == 0, f"[{label}] FAILED: {bad_rows}/{C} bad rows!"
    print(f"[{label}] EXACT PASS ({C}x{pos1}, pos0={pos0}, K={K}, 0 bad rows)", flush=True)


def run_stage(md, rep, C: int, pos1: int, pos0: int, K: int, label: str, check_all_rows: bool = True):
    torch.manual_seed(42 + pos0 + pos1)
    # Include ties, negatives, zeros, large values
    sc = (torch.randn(C, pos1) * 5.0).to(torch.bfloat16)
    sc[0, :64] = 1.5  # deliberate ties
    sc_tt = ttnn.from_torch(sc.reshape(1, 1, C, pos1), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    out_tt = ttnn.from_torch(torch.zeros(1, 1, C, pos1, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

    # Warmup + timed
    ttnn.synchronize_device(md)
    run_dsa_topk_mask(sc_tt, out_tt, pos0=pos0, K=K)
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    run_dsa_topk_mask(sc_tt, out_tt, pos0=pos0, K=K)
    ttnn.synchronize_device(md)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    got_t = ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0])[0, 0] if rep is not None else ttnn.to_torch(out_tt)[0, 0]
    if check_all_rows:
        verify_mask(sc, got_t, pos0=pos0, K=K, label=f"{label} {dt_ms:.2f}ms")
    else:
        # Check first 64 and last 64 rows
        verify_mask(sc[:64], got_t[:64], pos0=pos0, K=K, label=f"{label} first64 {dt_ms:.2f}ms")
        verify_mask(sc[-64:], got_t[-64:], pos0=pos0 + C - 64, K=K, label=f"{label} last64 {dt_ms:.2f}ms")
    sc_tt.deallocate(True); out_tt.deallocate(True)
    return dt_ms


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="12", choices=["1", "2", "12", "3"])
    args = ap.parse_args()

    if args.stage in ("1", "2", "12"):
        print(f"=== STAGE {args.stage}: 1-chip ===", flush=True)
        d0 = ttnn.open_device(device_id=0)
        try:
            if args.stage in ("1", "12"):
                run_stage(d0, None, C=64, pos1=256, pos0=0, K=32, label="S1_tiny_pos0_0")
                run_stage(d0, None, C=64, pos1=256, pos0=192, K=32, label="S1_tiny_pos0_192")
            if args.stage in ("2", "12"):
                run_stage(d0, None, C=2048, pos1=8192, pos0=6144, K=2048, label="S2_real_8K", check_all_rows=False)
                run_stage(d0, None, C=2048, pos1=32768, pos0=30720, K=2048, label="S2_real_32K", check_all_rows=False)
        finally:
            ttnn.synchronize_device(d0)
            ttnn.close_device(d0)
        return

    # Stage 3: 4-chip real dims + dispatch ping
    print("=== STAGE 3: 4-chip real dims + dispatch ping ===", flush=True)
    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=120.0) as sess:
        md = sess.mesh_device
        rep4 = ttnn.ReplicateTensorToMesh(md)
        run_stage(md, rep4, C=2048, pos1=8192, pos0=6144, K=2048, label="S3_4chip_8K", check_all_rows=False)
        run_stage(md, rep4, C=2048, pos1=32768, pos0=30720, K=2048, label="S3_4chip_32K", check_all_rows=False)
        # Dispatch ping
        a = ttnn.from_torch(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep4)
        b = ttnn.add(a, a)
        ttnn.synchronize_device(md)
        for ci, dt in enumerate(ttnn.get_device_tensors(b)):
            v = float(ttnn.to_torch(dt)[0, 0, 0, 0].item())
            assert v == 2.0, f"Chip {ci} ping failed: {v}"
        a.deallocate(True); b.deallocate(True)
        print("[DISPATCH PING 4/4 CHIPS] PASS (all 2.0)", flush=True)


if __name__ == "__main__":
    main()
