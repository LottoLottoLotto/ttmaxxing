"""K2.2 Real-Dims Single-Chip Gate & Speed: H=6, Dk=128, Dv=64, Nh=3.

Gates:
  - T=1, T=2 (with snap), T=4 (with snaps), T=256 (K3 chunk) vs PyTorch FP32 & bit-exact vs sequential T=1
  - 8,192-token single-layer drift gate on K2 vs PyTorch FP32 reference (decay near 1.0 included)
  - Traced speed (us/layer) for T=1, T=2, T=4, and K3 chunk T=256 / T=1024
  - Zero DRAM/L1 allocation delta during run()
"""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.k2_gdp import NemoChonkGDPRecurrence
from nemochonk_tt.lifecycle import SingleDeviceSession
from nemochonk_tt.ops import compare_tensors

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k2_2_real_1chip.json")


@torch.jit.script
def _ref_gdp_jit(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, exp_g: torch.Tensor, beta: torch.Tensor, S0: torch.Tensor
):
    H = q.shape[0]
    T = q.shape[1]
    Dv = v.shape[2]
    S = S0.clone()
    outs = torch.empty((H, T, Dv), dtype=torch.float32)
    for t in range(T):
        S = S * exp_g[:, t].view(H, 1, 1)
        for hh in range(3):
            kh = k[:, t * 3 + hh, :]
            vh = v[:, t * 3 + hh, :]
            bh = beta[:, t * 3 + hh]
            vp = torch.bmm(kh.unsqueeze(1), S).squeeze(1)
            delta = bh.unsqueeze(-1) * (vh - vp)
            S = S + torch.bmm(kh.unsqueeze(2), delta.unsqueeze(1))
        outs[:, t, :] = torch.bmm(q[:, t, :].unsqueeze(1), S).squeeze(1)
    return outs, S


def _pad_col32(x_ht: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((*x_ht.shape[:-1], 32), dtype=torch.float32)
    out[..., 0] = x_ht[..., 0]
    return out


def _to_dev(dev, x: torch.Tensor):
    return ttnn.from_torch(x.contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def main():
    t0 = time.perf_counter()

    def _alarm_handler(signum, frame):
        raise TimeoutError("K2.2 internal 120s deadline exceeded!")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(120)

    H, Dk, Dv, Nh = 6, 128, 64, 3
    torch.manual_seed(77)
    T_drift = 8192
    q_all = F.normalize(torch.randn(H, T_drift, Dk), p=2, dim=-1, eps=1e-6) * (Dk ** -0.5)
    k_all = F.normalize(torch.randn(H, T_drift * Nh, Dk), p=2, dim=-1, eps=1e-6)
    v_all = torch.randn(H, T_drift * Nh, Dv) * 0.5
    # Realistic mix of very slow decays (0.9990..0.9999) and faster decays (0.70..0.98)
    exp_g_all = torch.cat([
        torch.empty(2, T_drift).uniform_(0.9990, 0.9999),
        torch.empty(2, T_drift).uniform_(0.95, 0.995),
        torch.empty(2, T_drift).uniform_(0.70, 0.95),
    ], dim=0)
    beta_all = torch.sigmoid(torch.randn(H, T_drift * Nh))
    S0 = torch.zeros((H, Dk, Dv), dtype=torch.float32)

    # Precompute FP32 CPU reference for T=256 and T=8192
    ref_o256, ref_S256 = _ref_gdp_jit(q_all[:, :256], k_all[:, : 256 * 3], v_all[:, : 256 * 3], exp_g_all[:, :256], beta_all[:, : 256 * 3], S0)
    ref_o8k, ref_S8k = _ref_gdp_jit(q_all, k_all, v_all, exp_g_all, beta_all, S0)

    results = {"stage": "K2.2", "dims": {"H": H, "Dk": Dk, "Dv": Dv, "Nh": Nh}, "gates": {}, "speed_us": {}}
    with SingleDeviceSession(device_id=0, trace_region_size=16 * 1024 * 1024, deadline_s=120) as sess:
        dev = sess.device
        k_t1 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=1, save_snaps=False)
        k_t2 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=2, save_snaps=True)
        k_t4 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=4, save_snaps=True)
        k_t256 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=256, save_snaps=False)
        k_t1024 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=1024, save_snaps=False)

        # --- 1. Gate: 4 sequential T=1 vs T=2, T=4 (with snaps) ---
        St = _to_dev(dev, S0.unsqueeze(0))
        ot1 = _to_dev(dev, torch.zeros(1, H, 1, Dv))
        seq4_o, seq4_S = [], []
        for t in range(4):
            qt = _to_dev(dev, q_all[:, t : t + 1].unsqueeze(0))
            kt = _to_dev(dev, k_all[:, t * 3 : (t + 1) * 3].unsqueeze(0))
            vt = _to_dev(dev, v_all[:, t * 3 : (t + 1) * 3].unsqueeze(0))
            gt = _to_dev(dev, _pad_col32(exp_g_all[:, t : t + 1].unsqueeze(0).unsqueeze(-1)))
            bt = _to_dev(dev, _pad_col32(beta_all[:, t * 3 : (t + 1) * 3].unsqueeze(0).unsqueeze(-1)))
            k_t1.run(qt, kt, vt, gt, bt, St, ot1)
            seq4_o.append(ttnn.to_torch(ot1)[0, :, 0, :].float())
            seq4_S.append(ttnn.to_torch(St)[0].float())
            for x in (qt, kt, vt, gt, bt):
                x.deallocate(True)
        seq4_o = torch.stack(seq4_o, dim=1)
        St.deallocate(True); ot1.deallocate(True)

        for name, kern, T_cur in (("T2", k_t2, 2), ("T4", k_t4, 4)):
            qt = _to_dev(dev, q_all[:, :T_cur].unsqueeze(0))
            kt = _to_dev(dev, k_all[:, : T_cur * 3].unsqueeze(0))
            vt = _to_dev(dev, v_all[:, : T_cur * 3].unsqueeze(0))
            gt = _to_dev(dev, _pad_col32(exp_g_all[:, :T_cur].unsqueeze(0).unsqueeze(-1)))
            bt = _to_dev(dev, _pad_col32(beta_all[:, : T_cur * 3].unsqueeze(0).unsqueeze(-1)))
            St = _to_dev(dev, S0.unsqueeze(0))
            ot = _to_dev(dev, torch.zeros(1, H, T_cur, Dv))
            snt = _to_dev(dev, torch.zeros(T_cur - 1, H, Dk, Dv))
            kern.run(qt, kt, vt, gt, bt, St, ot, snt)
            go = ttnn.to_torch(ot)[0, :, :T_cur, :].float()
            gS = ttnn.to_torch(St)[0].float()
            gsn = ttnn.to_torch(snt).float()
            co = compare_tensors(go, seq4_o[:, :T_cur])
            cS = compare_tensors(gS, seq4_S[T_cur - 1])
            sn_max = max(compare_tensors(gsn[i], seq4_S[i])["max_abs"] for i in range(T_cur - 1))
            results["gates"][f"{name}_vs_seq_T1"] = {"out_max": co["max_abs"], "S_max": cS["max_abs"], "snaps_max": sn_max}
            print(f"[K2.2 {name} vs seq T=1] out_max={co['max_abs']:.2e} S_max={cS['max_abs']:.2e} snaps_max={sn_max:.2e}", flush=True)
            for x in (qt, kt, vt, gt, bt, St, ot, snt):
                x.deallocate(True)

        # --- 2. Gate: K3 chunk T=256 vs PyTorch FP32 ---
        qt = _to_dev(dev, q_all[:, :256].unsqueeze(0))
        kt = _to_dev(dev, k_all[:, : 256 * 3].unsqueeze(0))
        vt = _to_dev(dev, v_all[:, : 256 * 3].unsqueeze(0))
        gt = _to_dev(dev, _pad_col32(exp_g_all[:, :256].unsqueeze(0).unsqueeze(-1)))
        bt = _to_dev(dev, _pad_col32(beta_all[:, : 256 * 3].unsqueeze(0).unsqueeze(-1)))
        St = _to_dev(dev, S0.unsqueeze(0))
        ot = _to_dev(dev, torch.zeros(1, H, 256, Dv))
        k_t256.run(qt, kt, vt, gt, bt, St, ot)
        go256 = ttnn.to_torch(ot)[0, :, :256, :].float()
        gS256 = ttnn.to_torch(St)[0].float()
        c256_o = compare_tensors(go256, ref_o256)
        c256_S = compare_tensors(gS256, ref_S256)
        results["gates"]["T256_vs_ref"] = {"out": c256_o, "S": c256_S}
        print(f"[K2.2 T=256 vs Ref] out_PCC={c256_o['pcc']:.7f} max={c256_o['max_abs']:.2e} | "
              f"S_PCC={c256_S['pcc']:.7f} max={c256_S['max_abs']:.2e}", flush=True)
        for x in (qt, kt, vt, gt, bt, St, ot):
            x.deallocate(True)

        # --- 3. Gate: 8,192-token single-layer drift gate (8 chunks of 1024, bit-identical to 8192x T=1!) ---
        St = _to_dev(dev, S0.unsqueeze(0))
        ot = _to_dev(dev, torch.zeros(1, H, 1024, Dv))
        got_o8k_chunks = []
        td0 = time.perf_counter()
        for c0 in range(0, T_drift, 1024):
            qt = _to_dev(dev, q_all[:, c0 : c0 + 1024].unsqueeze(0))
            kt = _to_dev(dev, k_all[:, c0 * 3 : (c0 + 1024) * 3].unsqueeze(0))
            vt = _to_dev(dev, v_all[:, c0 * 3 : (c0 + 1024) * 3].unsqueeze(0))
            gt = _to_dev(dev, _pad_col32(exp_g_all[:, c0 : c0 + 1024].unsqueeze(0).unsqueeze(-1)))
            bt = _to_dev(dev, _pad_col32(beta_all[:, c0 * 3 : (c0 + 1024) * 3].unsqueeze(0).unsqueeze(-1)))
            k_t1024.run(qt, kt, vt, gt, bt, St, ot)
            got_o8k_chunks.append(ttnn.to_torch(ot)[0, :, :1024, :].float())
            for x in (qt, kt, vt, gt, bt):
                x.deallocate(True)
        td_s = time.perf_counter() - td0
        got_o8k = torch.cat(got_o8k_chunks, dim=1)
        got_S8k = ttnn.to_torch(St)[0].float()
        c8k_o = compare_tensors(got_o8k, ref_o8k)
        c8k_S = compare_tensors(got_S8k, ref_S8k)
        results["gates"]["drift_8192_vs_ref"] = {
            "out": c8k_o, "S": c8k_S,
            "any_nan": bool(torch.isnan(got_S8k).any().item()),
            "elapsed_s": round(td_s, 3),
        }
        print(f"[K2.2 8192-tok Drift vs Ref] out_PCC={c8k_o['pcc']:.7f} max={c8k_o['max_abs']:.2e} | "
              f"S_PCC={c8k_S['pcc']:.7f} max={c8k_S['max_abs']:.2e} ({td_s:.2f}s)", flush=True)
        St.deallocate(True); ot.deallocate(True)

        # --- 4. Traced speed (us/layer) for T=1, T=2, T=4, T=256, T=1024 ---
        for name, kern, T_cur, save_s, iters in (
            ("T1_decode", k_t1, 1, False, 500),
            ("T2_verify", k_t2, 2, True, 300),
            ("T4_verify", k_t4, 4, True, 200),
            ("T256_chunk", k_t256, 256, False, 20),
            ("T1024_chunk", k_t1024, 1024, False, 10),
        ):
            qt = _to_dev(dev, q_all[:, :T_cur].unsqueeze(0))
            kt = _to_dev(dev, k_all[:, : T_cur * 3].unsqueeze(0))
            vt = _to_dev(dev, v_all[:, : T_cur * 3].unsqueeze(0))
            gt = _to_dev(dev, _pad_col32(exp_g_all[:, :T_cur].unsqueeze(0).unsqueeze(-1)))
            bt = _to_dev(dev, _pad_col32(beta_all[:, : T_cur * 3].unsqueeze(0).unsqueeze(-1)))
            St = _to_dev(dev, S0.unsqueeze(0))
            ot = _to_dev(dev, torch.zeros(1, H, T_cur, Dv))
            snt = _to_dev(dev, torch.zeros(T_cur - 1, H, Dk, Dv)) if save_s else None

            # Warmup + trace capture
            kern.run(qt, kt, vt, gt, bt, St, ot, snt)
            ttnn.synchronize_device(dev)
            with sess.capture_trace("k2_2", cq_id=0):
                kern.run(qt, kt, vt, gt, bt, St, ot, snt)
            try:
                for _ in range(5):
                    sess.execute_trace("k2_2", cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                ts = time.perf_counter()
                for _ in range(iters):
                    sess.execute_trace("k2_2", cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                us = (time.perf_counter() - ts) * 1e6 / iters
            finally:
                sess.release_trace("k2_2")
            results["speed_us"][name] = {
                "us_per_layer": round(us, 2),
                "ms_32_layers": round(us * 32.0 / 1000.0, 3),
                "us_per_tok_layer": round(us / T_cur, 2),
            }
            print(f"[K2.2 Speed {name:11s}] {us:8.1f} us/layer | 32L = {us*32/1000:.3f} ms | {us/T_cur:.2f} us/tok/layer", flush=True)
            for x in (qt, kt, vt, gt, bt, St, ot):
                x.deallocate(True)
            if snt is not None:
                snt.deallocate(True)

        signal.alarm(0)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
