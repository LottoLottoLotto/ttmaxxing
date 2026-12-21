"""S6-GDP Super-Kernel 1-Chip Pre-Flight:
  1. Correctness: NemoChonkGDPSuper vs (NemoChonkGDPConvL2 + NemoChonkGDPFused) for M=1 and M=4 (with snapshots)
     Check output d3_norm, final state S, final conv_st, and M=4 snapshots (max_abs == 0.0 expected!).
  2. Traced latency: old 2-kernel (d3_conv_l2 + d3_fused_rec) vs new 1-kernel (NemoChonkGDPSuper) at M=1 and M=4!
"""
from __future__ import annotations

import json
import time

import torch
import ttnn

from nemochonk_tt.k2_gdp import NemoChonkGDPConvL2, NemoChonkGDPFusedRecurrence, NemoChonkGDPSuper
from nemochonk_tt.lifecycle import SingleDeviceSession


def main():
    torch.manual_seed(123)
    H, Dk, Dv, Nh = 6, 128, 64, 3
    qkvg_cols = 146 * 32  # 4672 (132 qkv + 12 gate + 2 db)
    results = {}

    with SingleDeviceSession(deadline_s=90, trace_region_size=8 * 1024 * 1024) as sess:
        dev = sess.device
        conv_w_pt = torch.randn(1, H, 128, 32, dtype=torch.float32) * 0.2
        db_params_pt = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
        db_params_pt[0, 0, 0, :H] = torch.randn(H) * 0.1
        db_params_pt[0, 0, 1, :H] = -torch.exp(torch.randn(H) * 0.2)
        wnorm_pt = (1.0 + torch.randn(1, 1, 1, H * Dv) * 0.1).expand(1, 1, 32, H * Dv).contiguous()

        conv_w_tt = ttnn.from_torch(conv_w_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        db_params_tt = ttnn.from_torch(db_params_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        wnorm_tt = ttnn.from_torch(wnorm_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        for M in (1, 4):
            qkvg_pt = torch.randn(1, 1, M, qkvg_cols, dtype=torch.float32) * 0.3
            S0_pt = torch.randn(1, H, Dk, Dv, dtype=torch.float32) * 0.1
            C0_pt = torch.randn(1, H, 96, 32, dtype=torch.float32) * 0.1

            qkvg_tt = ttnn.from_torch(qkvg_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

            # Old 2-kernel
            S_old = ttnn.from_torch(S0_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            C_old = ttnn.from_torch(C0_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            snapS_old = ttnn.from_torch(torch.zeros(max(M - 1, 1), H, Dk, Dv), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            snapC_old = ttnn.from_torch(torch.zeros(max(M - 1, 1), H, 96, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            q_c = ttnn.empty([1, H, M, Dk], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            k_c = ttnn.empty([1, H, M * Nh, Dk], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            v_c = ttnn.empty([1, H, M * Nh, Dv], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            out_old = ttnn.empty([1, 1, M, H * Dv], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

            k_conv = NemoChonkGDPConvL2(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=M, qkvg_col_tiles=146, save_snaps=(M > 1))
            k_rec = NemoChonkGDPFusedRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=M, qkvg_col_tiles=146, db_col_tile0=144, save_snaps=(M > 1))
            k_conv.run(qkvg_tt, conv_w_tt, C_old, q_c, k_c, v_c, conv_snaps=snapC_old if M > 1 else None)
            k_rec.run(q_c, k_c, v_c, qkvg_tt, db_params_tt, qkvg_tt, wnorm_tt, S_old, out_old, snaps_S=snapS_old if M > 1 else None)
            ttnn.synchronize_device(dev)

            # New 1-kernel super
            S_new = ttnn.from_torch(S0_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            C_new = ttnn.from_torch(C0_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            snapS_new = ttnn.from_torch(torch.zeros(max(M - 1, 1), H, Dk, Dv), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            snapC_new = ttnn.from_torch(torch.zeros(max(M - 1, 1), H, 96, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out_new = ttnn.empty([1, 1, M, H * Dv], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

            k_sup = NemoChonkGDPSuper(dev, num_heads=H, d_k=Dk, d_v=Dv, num_householder=Nh, steps=M, qkvg_col_tiles=146, gate_col_tile0=132, db_col_tile0=144, save_snaps=(M > 1))
            k_sup.run(qkvg_tt, conv_w_tt, C_new, S_new, db_params_tt, wnorm_tt, out_new, snaps_S=snapS_new if M > 1 else None, snaps_C=snapC_new if M > 1 else None)
            ttnn.synchronize_device(dev)

            out_diff = float((ttnn.to_torch(out_old)[0, 0, :M].float() - ttnn.to_torch(out_new)[0, 0, :M].float()).abs().max().item())
            S_diff = float((ttnn.to_torch(S_old).float() - ttnn.to_torch(S_new).float()).abs().max().item())
            C_diff = float((ttnn.to_torch(C_old).float() - ttnn.to_torch(C_new).float()).abs().max().item())
            snapS_diff = float((ttnn.to_torch(snapS_old).float() - ttnn.to_torch(snapS_new).float()).abs().max().item()) if M > 1 else 0.0
            snapC_diff = float((ttnn.to_torch(snapC_old).float() - ttnn.to_torch(snapC_new).float()).abs().max().item()) if M > 1 else 0.0
            print(f"[S6-GDP M={M}] out_diff={out_diff:.6f} S_diff={S_diff:.6f} C_diff={C_diff:.6f} snapS_diff={snapS_diff:.6f} snapC_diff={snapC_diff:.6f}")
            assert out_diff == 0.0 and S_diff == 0.0 and C_diff == 0.0 and snapS_diff == 0.0 and snapC_diff == 0.0, (out_diff, S_diff, C_diff, snapS_diff, snapC_diff)

            # Traced benchmark
            def _old():
                k_conv.run(qkvg_tt, conv_w_tt, C_old, q_c, k_c, v_c, conv_snaps=snapC_old if M > 1 else None)
                k_rec.run(q_c, k_c, v_c, qkvg_tt, db_params_tt, qkvg_tt, wnorm_tt, S_old, out_old, snaps_S=snapS_old if M > 1 else None)

            def _new():
                k_sup.run(qkvg_tt, conv_w_tt, C_new, S_new, db_params_tt, wnorm_tt, out_new, snaps_S=snapS_new if M > 1 else None, snaps_C=snapC_new if M > 1 else None)

            nm_o, nm_n = f"gdp_old_M{M}", f"gdp_new_M{M}"
            with sess.capture_trace(nm_o):
                _old()
            with sess.capture_trace(nm_n):
                _new()

            N_IT = 50
            for _ in range(5): sess.execute_trace(nm_o, blocking=False)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(N_IT): sess.execute_trace(nm_o, blocking=False)
            ttnn.synchronize_device(dev)
            old_us = (time.perf_counter() - t0) * 1e6 / N_IT

            for _ in range(5): sess.execute_trace(nm_n, blocking=False)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(N_IT): sess.execute_trace(nm_n, blocking=False)
            ttnn.synchronize_device(dev)
            new_us = (time.perf_counter() - t0) * 1e6 / N_IT

            sess.release_trace(nm_o)
            sess.release_trace(nm_n)
            results[f"M{M}"] = {
                "out_diff": out_diff, "S_diff": S_diff, "C_diff": C_diff,
                "snapS_diff": snapS_diff, "snapC_diff": snapC_diff,
                "old_us": round(old_us, 2), "new_us": round(new_us, 2),
                "saved_us": round(old_us - new_us, 2),
                "saved_32L_ms": round((old_us - new_us) * 32 / 1000.0, 2),
            }
            print(f"[S6-GDP Bench M={M}] old={old_us:.2f} us -> new={new_us:.2f} us (saved {old_us - new_us:.2f} us/L = {(old_us - new_us)*32/1000:.2f} ms/tok!)")

    with open("/home/ttuser/work/nemochonk/raw/s6_gdp_1chip_pf.json", "w") as f:
        json.dump(results, f, indent=2)
    print("S6-GDP 1-chip preflight PASS!")


if __name__ == "__main__":
    main()
