"""D3.2: 1-chip REAL dims (H=6, Dk=128, Dv=64, Nh=3) correctness + traced latency for D3-GDP."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.k2_gdp import NemoChonkGDPConvL2, NemoChonkGDPFusedRecurrence, pack_conv_weights_for_k2
from nemochonk_tt.lifecycle import SingleDeviceSession
from run_d3_1_gdp_tiny import _ref_gdp_step, pcc

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d3_2_gdp_real_1chip.json")


def main():
    signal.alarm(60)
    H, Dk, Dv, Nh = 6, 128, 64, 3
    q_scale = Dk ** -0.5
    eps = 1e-5
    T = 4

    torch.manual_seed(13)
    qkvg_dim = H * ((1 + Nh) * Dk + (1 + Nh) * Dv)  # 4608
    assert qkvg_dim == 4608
    qkvg_t = torch.randn(T, qkvg_dim, dtype=torch.float32) * 0.5
    db_t = torch.randn(T, 64, dtype=torch.float32) * 0.5
    q_cw = torch.randn(H * Dk, 4, dtype=torch.float32) * 0.3
    k_cw = torch.randn(H * Nh * Dk, 4, dtype=torch.float32) * 0.3
    v_cw = torch.randn(H * Nh * Dv, 4, dtype=torch.float32) * 0.3
    dt_bias = torch.randn(H, dtype=torch.float32) * 0.5
    neg_exp_A = -torch.exp(torch.randn(H, dtype=torch.float32) * 0.3)
    o_norm_w = torch.randn(Dv, dtype=torch.float32) + 1.0

    ref_out, ref_S, ref_snaps = _ref_gdp_step(
        qkvg_t, db_t, q_cw, k_cw, v_cw, dt_bias, neg_exp_A, o_norm_w, H, Dk, Dv, Nh, q_scale, eps
    )

    conv_w_packed = pack_conv_weights_for_k2(q_cw, k_cw, v_cw, H, Dk, Dv, Nh)
    db_params_t = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    db_params_t[0, 0, 0, :H] = dt_bias
    db_params_t[0, 0, 1, :H] = neg_exp_A

    with SingleDeviceSession(device_id=0, trace_region_size=32 * 1024 * 1024, deadline_s=120) as sess:
        dev = sess.device
        conv_w_tt = ttnn.from_torch(conv_w_packed, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        dbp_tt = ttnn.from_torch(db_params_t, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        onw_tt = ttnn.from_torch(o_norm_w.repeat(H).view(1, 1, 1, H * Dv), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)

        # T=4 correctness
        k_conv4 = NemoChonkGDPConvL2(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=T, save_snaps=True, q_scale=q_scale)
        k_rec4 = NemoChonkGDPFusedRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=T, save_snaps=True, norm_eps=eps)
        qkvg_4 = ttnn.from_torch(qkvg_t.view(1, 1, T, qkvg_dim), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        db_4 = ttnn.from_torch(db_t.view(1, 1, T, 64), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        cst_4 = ttnn.from_torch(torch.zeros(1, H, 96, 32, dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        csn_4 = ttnn.from_torch(torch.zeros(T - 1, H, 96, 32, dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        qc_4 = ttnn.empty([1, H, T, Dk], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        kc_4 = ttnn.empty([1, H, T * Nh, Dk], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        vc_4 = ttnn.empty([1, H, T * Nh, Dv], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        S_4 = ttnn.from_torch(torch.zeros(1, H, Dk, Dv, dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        Sn_4 = ttnn.from_torch(torch.zeros(T - 1, H, Dk, Dv, dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        out_4 = ttnn.empty([1, 1, T, H * Dv], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

        k_conv4.run(qkvg_4, conv_w_tt, cst_4, qc_4, kc_4, vc_4, csn_4)
        k_rec4.run(qc_4, kc_4, vc_4, db_4, dbp_tt, qkvg_4, onw_tt, S_4, out_4, Sn_4)
        ttnn.synchronize_device(dev)

        o4_pt = ttnn.to_torch(out_4)[0, 0, :T, :H * Dv].float()
        s4_pt = ttnn.to_torch(S_4)[0, :H, :Dk, :Dv].float()
        sn4_pt = ttnn.to_torch(Sn_4)[:T - 1, :H, :Dk, :Dv].float()

        # T=1 traced latency (200 iterations)
        k_conv1 = NemoChonkGDPConvL2(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=1, save_snaps=False, q_scale=q_scale)
        k_rec1 = NemoChonkGDPFusedRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=1, save_snaps=False, norm_eps=eps)
        qkvg_1 = ttnn.from_torch(qkvg_t[0:1].view(1, 1, 1, qkvg_dim), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        db_1 = ttnn.from_torch(db_t[0:1].view(1, 1, 1, 64), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        cst_1 = ttnn.from_torch(torch.zeros(1, H, 96, 32, dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        S_1 = ttnn.from_torch(torch.zeros(1, H, Dk, Dv, dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        qc_1 = ttnn.empty([1, H, 1, Dk], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        kc_1 = ttnn.empty([1, H, Nh, Dk], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        vc_1 = ttnn.empty([1, H, Nh, Dv], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        out_1 = ttnn.empty([1, 1, 1, H * Dv], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

        # Warmup
        k_conv1.run(qkvg_1, conv_w_tt, cst_1, qc_1, kc_1, vc_1)
        k_rec1.run(qc_1, kc_1, vc_1, db_1, dbp_tt, qkvg_1, onw_tt, S_1, out_1)
        ttnn.synchronize_device(dev)

        with sess.capture_trace("d3_2_gdp", cq_id=0):
            for _ in range(32):
                k_conv1.run(qkvg_1, conv_w_tt, cst_1, qc_1, kc_1, vc_1)
                k_rec1.run(qc_1, kc_1, vc_1, db_1, dbp_tt, qkvg_1, onw_tt, S_1, out_1)

        try:
            for _ in range(5):
                sess.execute_trace("d3_2_gdp", cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            N = 50
            t0 = time.perf_counter()
            for _ in range(N):
                sess.execute_trace("d3_2_gdp", cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            dt = time.perf_counter() - t0
        finally:
            sess.release_trace("d3_2_gdp")
        us_per_layer = dt * 1e6 / (N * 32)

        res = {
            "stage": "D3.2 real 1-chip (H=6, Dk=128, Dv=64, T=4 & T=1 traced)",
            "out_vs_ref_pcc": round(pcc(o4_pt, ref_out), 7),
            "out_vs_ref_max": round(float((o4_pt - ref_out).abs().max().item()), 6),
            "S_vs_ref_pcc": round(pcc(s4_pt, ref_S), 7),
            "S_vs_ref_max": round(float((s4_pt - ref_S).abs().max().item()), 6),
            "snaps_vs_ref_pcc": round(pcc(sn4_pt, ref_snaps), 7),
            "traced_conv_plus_rec_us_per_layer": round(us_per_layer, 2),
            "projected_32L_conv_rec_ms": round(us_per_layer * 32 / 1000.0, 2),
        }
        print(json.dumps(res, indent=2), flush=True)
        OUT_PATH.write_text(json.dumps(res, indent=2))
        assert res["out_vs_ref_pcc"] >= 0.99999
        assert res["S_vs_ref_pcc"] >= 0.999999
        print("D3.2 REAL 1-CHIP GATE PASSED!", flush=True)


if __name__ == "__main__":
    main()
