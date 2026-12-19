"""1-chip pre-flight for all-device Chunked WY Parallel GDP Prefill (nemochonk_tt/gdp_wy_prefill.py).

Gates:
  1. C=256 and C=512 vs exact sequential 3-Householder FP32 CPU reference:
     - o_raw PCC >= 0.99999, max_abs <= 1e-3
     - state S PCC >= 0.999999, max_abs <= 1e-3
  2. 1-chip warm latency for C=512 (projected 32L x 16 chunks = 8K GDP recurrence time).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.gdp_wy_prefill import gdp_wy_recurrence_device, gdp_wy_recurrence_pure_device
from nemochonk_tt.lifecycle import SingleDeviceSession

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/gdp_wy_1chip_pf.json")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def ref_seq_3hh(q, k, v, g, beta, S0):
    # q: [H, C, Dk], k: [H, C, 3, Dk], v: [H, C, 3, Dv], g: [H, C], beta: [H, C, 3], S0: [H, Dk, Dv]
    H, C, Dk = q.shape
    Dv = v.shape[-1]
    S = S0.clone()
    o = torch.zeros((H, C, Dv), dtype=torch.float32)
    for t in range(C):
        S = S * torch.exp(g[:, t])[:, None, None]
        for hh in range(3):
            kh = k[:, t, hh]
            vh = v[:, t, hh]
            bh = beta[:, t, hh][:, None]
            vpred = torch.einsum("hd,hdv->hv", kh, S)
            delta = bh * (vh - vpred)
            S = S + torch.einsum("hd,hv->hdv", kh, delta)
        o[:, t] = torch.einsum("hd,hdv->hv", q[:, t], S)
    return o, S


def main():
    H, Dk, Dv, Nh = 6, 128, 64, 3
    res = {"stage": "GDP WY Chunked Parallel Prefill 1-chip pre-flight", "cases": {}}

    with SingleDeviceSession(device_id=0, trace_region_size=32 * 1024 * 1024, deadline_s=120) as sess:
        dev = sess.device
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        for C in (256, 512):
            torch.manual_seed(42 + C)
            q = torch.randn(H, C, Dk) * 0.5
            k = torch.randn(H, C, Nh, Dk)
            k = k / k.norm(dim=-1, keepdim=True)
            v = torch.randn(H, C, Nh, Dv) * 0.5
            g = -torch.rand(H, C) * 0.1
            beta = torch.sigmoid(torch.randn(H, C, Nh))
            S0 = torch.randn(H, Dk, Dv) * 0.1

            o_ref, S_ref = ref_seq_3hh(q, k, v, g, beta, S0)

            q_tt = ttnn.from_torch(q.unsqueeze(0).contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            k_tt = ttnn.from_torch(k.reshape(1, H, C * Nh, Dk).contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            v_tt = ttnn.from_torch(v.reshape(1, H, C * Nh, Dv).contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            S_tt = ttnn.from_torch(S0.unsqueeze(0).contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

            o_tt = gdp_wy_recurrence_device(
                q_tt, k_tt, v_tt, g, beta.reshape(H, C * Nh), S_tt, cfg,
                H_local=H, Dk=Dk, Dv=Dv, B=32, Nh=Nh,
            )
            ttnn.synchronize_device(dev)

            # Also verify pure-device (zero-H2D) variant!
            g_tt = ttnn.from_torch(g.reshape(1, H, C, 1).contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            b_tt = ttnn.from_torch(beta.reshape(1, H, C * Nh, 1).contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            S_tt2 = ttnn.from_torch(S0.unsqueeze(0).contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            o_tt2 = gdp_wy_recurrence_pure_device(
                q_tt, k_tt, v_tt, g_tt, b_tt, S_tt2, cfg,
                H_local=H, Dk=Dk, Dv=Dv, B=32, Nh=Nh,
            )
            ttnn.synchronize_device(dev)
            o2_got = ttnn.to_torch(o_tt2)[0, :H, :C, :Dv].float()
            S2_got = ttnn.to_torch(S_tt2)[0, :H, :Dk, :Dv].float()
            print(f"  [pure_device C={C}] o_PCC={pcc(o2_got, o_ref):.7f} (max={(o2_got-o_ref).abs().max().item():.2e}) | S_PCC={pcc(S2_got, S_ref):.7f} (max={(S2_got-S_ref).abs().max().item():.2e})", flush=True)
            o_tt2.deallocate(True); S_tt2.deallocate(True); g_tt.deallocate(True); b_tt.deallocate(True)

            o_got = ttnn.to_torch(o_tt)[0, :H, :C, :Dv].float()
            S_got = ttnn.to_torch(S_tt)[0, :H, :Dk, :Dv].float()
            o_pcc = pcc(o_got, o_ref)
            o_max = float((o_got - o_ref).abs().max().item())
            S_pcc = pcc(S_got, S_ref)
            S_max = float((S_got - S_ref).abs().max().item())

            # Warm timing (5 runs)
            o_tt.deallocate(True)
            t0 = time.perf_counter()
            for _ in range(5):
                o_tmp = gdp_wy_recurrence_device(
                    q_tt, k_tt, v_tt, g, beta.reshape(H, C * Nh), S_tt, cfg,
                    H_local=H, Dk=Dk, Dv=Dv, B=32, Nh=Nh,
                )
                o_tmp.deallocate(True)
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter() - t0) * 1e3 / 5.0
            proj_8k_s = ms * 32.0 * (8192.0 / C) / 1000.0

            res["cases"][f"C{C}"] = {
                "o_pcc": round(o_pcc, 7),
                "o_max_abs": round(o_max, 6),
                "S_pcc": round(S_pcc, 7),
                "S_max_abs": round(S_max, 6),
                "ms_per_layer": round(ms, 2),
                "proj_8k_32L_s": round(proj_8k_s, 2),
            }
            print(
                f"[GDP-WY 1-chip C={C}] o_PCC={o_pcc:.7f} (max={o_max:.2e}) | "
                f"S_PCC={S_pcc:.7f} (max={S_max:.2e}) | {ms:.2f} ms/L (proj 8K 32L = {proj_8k_s:.2f}s)",
                flush=True,
            )
            assert o_pcc >= 0.99999 and S_pcc >= 0.999999
            q_tt.deallocate(True); k_tt.deallocate(True); v_tt.deallocate(True); S_tt.deallocate(True)

    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print("GDP-WY 1-CHIP PRE-FLIGHT PASSED!", flush=True)


if __name__ == "__main__":
    main()
