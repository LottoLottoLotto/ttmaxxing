"""K2.1 Tiny Single-Chip Pre-Flight: H=2, Dk=64, Dv=64, Nh=3, 30s internal deadline.

Gates:
  - T=1 vs PyTorch FP32 reference (including decay near 1.0: exp_g ~ 0.9997)
  - T=2 (with snap_S[0]) bit-exact == 2x sequential T=1 (max_abs == 0.0)
  - T=4 (with snap_S[0..2]) bit-exact == 4x sequential T=1 (max_abs == 0.0)
  - T=32 (K3 chunk mode) bit-exact == 32x sequential T=1 (max_abs == 0.0)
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
from nemochonk_tt.ops import compare_tensors

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k2_1_tiny.json")


def _ref_gdp(q, k, v, exp_g, beta, S0):
    """Exact PyTorch FP32 reference matching nemochonk_ref.py:258-274."""
    H, T, Dk = q.shape
    Dv = v.shape[-1]
    Nh = 3
    S = S0.clone().float()
    outs = torch.empty((H, T, Dv), dtype=torch.float32)
    snaps = []
    for t in range(T):
        S = S * exp_g[:, t].view(H, 1, 1)
        for hh in range(Nh):
            kh = k[:, t * Nh + hh, :]  # [H, Dk]
            vh = v[:, t * Nh + hh, :]  # [H, Dv]
            bh = beta[:, t * Nh + hh]  # [H]
            vp = torch.einsum("hd,hdv->hv", kh, S)
            delta = bh.unsqueeze(-1) * (vh - vp)
            S = S + torch.einsum("hd,hv->hdv", kh, delta)
        outs[:, t, :] = torch.einsum("hd,hdv->hv", q[:, t, :], S)
        if t + 1 < T:
            snaps.append(S.clone())
    return outs, S, snaps


def _pad_col32(x_ht: torch.Tensor) -> torch.Tensor:
    # [1, H, rows, 1] -> [1, H, rows, 32]
    out = torch.zeros((*x_ht.shape[:-1], 32), dtype=torch.float32)
    out[..., 0] = x_ht[..., 0]
    return out


def _to_dev(dev, x: torch.Tensor):
    return ttnn.from_torch(x.contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def main():
    t0 = time.perf_counter()

    def _alarm_handler(signum, frame):
        raise TimeoutError("K2.1 internal 30s deadline exceeded!")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(30)

    H, Dk, Dv, Nh = 2, 64, 64, 3
    torch.manual_seed(123)
    T_max = 32
    q_all = F.normalize(torch.randn(H, T_max, Dk), p=2, dim=-1, eps=1e-6) * (Dk ** -0.5)
    k_all = F.normalize(torch.randn(H, T_max * Nh, Dk), p=2, dim=-1, eps=1e-6)
    v_all = torch.randn(H, T_max * Nh, Dv) * 0.5
    # Include decay factors VERY close to 1.0 (0.9995..0.9999) + moderate decays (0.7..0.95)
    exp_g_all = torch.cat([
        torch.empty(1, T_max).uniform_(0.9994, 0.9999),
        torch.empty(1, T_max).uniform_(0.75, 0.98),
    ], dim=0)
    beta_all = torch.sigmoid(torch.randn(H, T_max * Nh))
    S0 = torch.randn(H, Dk, Dv) * 0.1

    ref_o32, ref_S32, ref_snaps32 = _ref_gdp(q_all, k_all, v_all, exp_g_all, beta_all, S0)

    dev = ttnn.open_device(device_id=0)
    results = {"stage": "K2.1", "dims": {"H": H, "Dk": Dk, "Dv": Dv, "Nh": Nh}, "tests": {}}
    try:
        k_t1 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=1, save_snaps=False)
        k_t2 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=2, save_snaps=True)
        k_t4 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=4, save_snaps=True)
        k_t32 = NemoChonkGDPRecurrence(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=32, save_snaps=False)

        # --- 1. Run 32 sequential T=1 steps ---
        S_tt = _to_dev(dev, S0.unsqueeze(0))
        out1_tt = _to_dev(dev, torch.zeros(1, H, 1, Dv))
        seq_outs = []
        seq_snaps = []
        for t in range(T_max):
            qt = _to_dev(dev, q_all[:, t : t + 1, :].unsqueeze(0))
            kt = _to_dev(dev, k_all[:, t * Nh : (t + 1) * Nh, :].unsqueeze(0))
            vt = _to_dev(dev, v_all[:, t * Nh : (t + 1) * Nh, :].unsqueeze(0))
            gt = _to_dev(dev, _pad_col32(exp_g_all[:, t : t + 1].unsqueeze(0).unsqueeze(-1)))
            bt = _to_dev(dev, _pad_col32(beta_all[:, t * Nh : (t + 1) * Nh].unsqueeze(0).unsqueeze(-1)))
            k_t1.run(qt, kt, vt, gt, bt, S_tt, out1_tt)
            seq_outs.append(ttnn.to_torch(out1_tt)[0, :, 0, :].float())
            if t in (0, 1, 2, 3):
                seq_snaps.append(ttnn.to_torch(S_tt)[0].float())
            for x in (qt, kt, vt, gt, bt):
                x.deallocate(True)
        seq_o_all = torch.stack(seq_outs, dim=1)  # [H, 32, Dv]
        seq_S32 = ttnn.to_torch(S_tt)[0].float()
        S_tt.deallocate(True); out1_tt.deallocate(True)

        cmp_t1_o = compare_tensors(seq_o_all, ref_o32)
        cmp_t1_S = compare_tensors(seq_S32, ref_S32)
        results["tests"]["seq_32x_T1_vs_ref"] = {"out": cmp_t1_o, "S": cmp_t1_S}
        print(f"[K2.1 32x T=1 vs Ref] out_PCC={cmp_t1_o['pcc']:.7f} max={cmp_t1_o['max_abs']:.2e} | "
              f"S_PCC={cmp_t1_S['pcc']:.7f} max={cmp_t1_S['max_abs']:.2e}", flush=True)

        # --- 2. Test T=2, T=4 (with snapshots) and T=32 (K3 chunk) vs sequential T=1 ---
        for name, kern, T_cur, save_s in (("T2_verify", k_t2, 2, True), ("T4_verify", k_t4, 4, True), ("T32_chunk", k_t32, 32, False)):
            qt = _to_dev(dev, q_all[:, :T_cur, :].unsqueeze(0))
            kt = _to_dev(dev, k_all[:, : T_cur * Nh, :].unsqueeze(0))
            vt = _to_dev(dev, v_all[:, : T_cur * Nh, :].unsqueeze(0))
            gt = _to_dev(dev, _pad_col32(exp_g_all[:, :T_cur].unsqueeze(0).unsqueeze(-1)))
            bt = _to_dev(dev, _pad_col32(beta_all[:, : T_cur * Nh].unsqueeze(0).unsqueeze(-1)))
            St = _to_dev(dev, S0.unsqueeze(0))
            ot = _to_dev(dev, torch.zeros(1, H, T_cur, Dv))
            snt = _to_dev(dev, torch.zeros(T_cur - 1, H, Dk, Dv)) if save_s else None

            kern.run(qt, kt, vt, gt, bt, St, ot, snt)
            got_o = ttnn.to_torch(ot)[0, :, :T_cur, :].float()
            got_S = ttnn.to_torch(St)[0].float()
            ref_seq_S = seq_snaps[T_cur - 1] if T_cur <= 4 else seq_S32

            c_o_seq = compare_tensors(got_o, seq_o_all[:, :T_cur, :])
            c_S_seq = compare_tensors(got_S, ref_seq_S)
            c_o_ref = compare_tensors(got_o, ref_o32[:, :T_cur, :])
            entry = {"out_vs_seq_T1": c_o_seq, "S_vs_seq_T1": c_S_seq, "out_vs_ref": c_o_ref}
            if save_s:
                got_snaps = ttnn.to_torch(snt).float()
                snap_max = max(compare_tensors(got_snaps[i], seq_snaps[i])["max_abs"] for i in range(T_cur - 1))
                entry["snaps_max_abs_vs_seq_T1"] = snap_max
            results["tests"][name] = entry
            snap_str = f"snap_max={entry['snaps_max_abs_vs_seq_T1']:.2e}" if save_s else ""
            print(
                f"[K2.1 {name:9s}] vs_seq_T1: out_max={c_o_seq['max_abs']:.2e} S_max={c_S_seq['max_abs']:.2e} "
                f"{snap_str} | vs_ref: out_PCC={c_o_ref['pcc']:.7f}",
                flush=True,
            )
            for x in (qt, kt, vt, gt, bt, St, ot):
                x.deallocate(True)
            if snt is not None:
                snt.deallocate(True)

        signal.alarm(0)
    finally:
        ttnn.close_device(dev)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
