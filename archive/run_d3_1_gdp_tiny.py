"""D3.1: 1-chip tiny-dims pre-flight for D3-GDP (NemoChonkGDPConvL2 + NemoChonkGDPFusedRecurrence).

Tests H=2, Dk=64, Dv=32, Nh=3, T=1 and T=4 (with snapshots) on device 0 against exact PyTorch FP32 reference,
plus T=4 vs 4x T=1 bit-exactness, with internal 30s deadline.
"""
from __future__ import annotations

import json
import signal
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from nemochonk_tt.k2_gdp import NemoChonkGDPConvL2, NemoChonkGDPFusedRecurrence, pack_conv_weights_for_k2

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d3_1_gdp_tiny.json")


def _ref_gdp_step(qkvg, db, q_cw, k_cw, v_cw, dt_bias, neg_exp_A, o_norm_w, H, Dk, Dv, Nh, q_scale, eps):
    """Exact PyTorch FP32 reference for T steps of conv1d+silu+L2norm + decay/beta + 3-HH + gated RMSNorm -> BF16."""
    T = qkvg.shape[0]
    c_q = torch.zeros(H * Dk, 3)
    c_k = torch.zeros(H * Nh * Dk, 3)
    c_v = torch.zeros(H * Nh * Dv, 3)
    S = torch.zeros(H, Dk, Dv)
    outs = []
    snaps_S = []
    for t in range(T):
        row = qkvg[t]
        o1 = H * Dk
        o2 = o1 + H * Nh * Dk
        o3 = o2 + H * Nh * Dv
        ql, kl, vl, gl = row[:o1], row[o1:o2], row[o2:o3], row[o3:]

        def _conv(x, cw, buf):
            win = torch.cat([buf, x.unsqueeze(1)], dim=1)  # [C, 4]
            y = F.silu((win * cw).sum(dim=1))
            return y, win[:, 1:]

        qc, c_q = _conv(ql, q_cw, c_q)
        kc, c_k = _conv(kl, k_cw, c_k)
        vc, c_v = _conv(vl, v_cw, c_v)

        q_h = F.normalize(qc.view(H, Dk), p=2, dim=-1, eps=1e-6) * q_scale
        k_h = F.normalize(kc.view(H, Nh, Dk), p=2, dim=-1, eps=1e-6)
        v_h = vc.view(H, Nh, Dv)

        raw_d = db[t, :H]
        raw_b = db[t, 32 : 32 + H * Nh].view(H, Nh)
        exp_g = torch.exp(neg_exp_A * F.softplus(raw_d + dt_bias))  # [H]
        beta = torch.sigmoid(raw_b)  # [H, Nh]

        S = S * exp_g.view(H, 1, 1)
        for hh in range(Nh):
            kh = k_h[:, hh, :]  # [H, Dk]
            vh = v_h[:, hh, :]  # [H, Dv]
            bh = beta[:, hh].view(H, 1)
            v_pred = torch.bmm(kh.unsqueeze(1), S).squeeze(1)
            delta = (vh - v_pred) * bh
            S = S + torch.bmm(kh.unsqueeze(2), delta.unsqueeze(1))
        o_h = torch.bmm(q_h.unsqueeze(1), S).squeeze(1)  # [H, Dv]
        if t < T - 1:
            snaps_S.append(S.clone())

        g_h = gl.view(H, Dv)
        gated = o_h * F.silu(g_h)
        inv_rms = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (gated * inv_rms * o_norm_w.view(1, Dv)).to(torch.bfloat16).float()
        outs.append(normed.reshape(H * Dv))
    return torch.stack(outs, dim=0), S, torch.stack(snaps_S, dim=0) if snaps_S else None


def pcc(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def main():
    signal.alarm(30)
    H, Dk, Dv, Nh = 2, 64, 32, 3
    q_scale = Dk ** -0.5
    eps = 1e-5
    T = 4

    torch.manual_seed(7)
    qkvg_dim = H * ((1 + Nh) * Dk + (1 + Nh) * Dv)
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

    dev = ttnn.open_device(device_id=0)
    try:
        conv_w_tt = ttnn.from_torch(conv_w_packed, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        dbp_tt = ttnn.from_torch(db_params_t, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        onw_tt = ttnn.from_torch(o_norm_w.view(1, 1, 1, Dv), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)

        # Run T=4 batched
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

        # Run 4x T=1 sequentially
        k_conv1 = NemoChonkGDPConvL2(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=1, save_snaps=False, q_scale=q_scale)
        k_rec1 = NemoChonkGDPFusedRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=1, save_snaps=False, norm_eps=eps)
        cst_1 = ttnn.from_torch(torch.zeros(1, H, 96, 32, dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        S_1 = ttnn.from_torch(torch.zeros(1, H, Dk, Dv, dtype=torch.float32), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        qc_1 = ttnn.empty([1, H, 1, Dk], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        kc_1 = ttnn.empty([1, H, Nh, Dk], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        vc_1 = ttnn.empty([1, H, Nh, Dv], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        out_1 = ttnn.empty([1, 1, 1, H * Dv], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        o1_rows = []
        for t in range(T):
            qkvg_1 = ttnn.from_torch(qkvg_t[t:t+1].view(1, 1, 1, qkvg_dim), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
            db_1 = ttnn.from_torch(db_t[t:t+1].view(1, 1, 1, 64), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
            k_conv1.run(qkvg_1, conv_w_tt, cst_1, qc_1, kc_1, vc_1)
            k_rec1.run(qc_1, kc_1, vc_1, db_1, dbp_tt, qkvg_1, onw_tt, S_1, out_1)
            ttnn.synchronize_device(dev)
            o1_rows.append(ttnn.to_torch(out_1)[0, 0, 0, :H * Dv].float())
            qkvg_1.deallocate(True); db_1.deallocate(True)
        o1_pt = torch.stack(o1_rows, dim=0)
        s1_pt = ttnn.to_torch(S_1)[0, :H, :Dk, :Dv].float()

        res = {
            "stage": "D3.1 tiny 1-chip (H=2, Dk=64, Dv=32, T=4)",
            "out_vs_ref_pcc": round(pcc(o4_pt, ref_out), 7),
            "out_vs_ref_max": round(float((o4_pt - ref_out).abs().max().item()), 6),
            "S_vs_ref_pcc": round(pcc(s4_pt, ref_S), 7),
            "S_vs_ref_max": round(float((s4_pt - ref_S).abs().max().item()), 6),
            "snaps_vs_ref_pcc": round(pcc(sn4_pt, ref_snaps), 7),
            "T4_vs_4xT1_out_max": float((o4_pt - o1_pt).abs().max().item()),
            "T4_vs_4xT1_S_max": float((s4_pt - s1_pt).abs().max().item()),
        }
        print(json.dumps(res, indent=2), flush=True)
        OUT_PATH.write_text(json.dumps(res, indent=2))
        assert res["out_vs_ref_pcc"] >= 0.99999
        assert res["S_vs_ref_pcc"] >= 0.999999
        assert res["T4_vs_4xT1_out_max"] == 0.0
        assert res["T4_vs_4xT1_S_max"] == 0.0
        print("D3.1 TINY GATE PASSED!", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
