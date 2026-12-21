"""K2-Conv Tiny + Real-Dims Single-Chip Pre-Flight (30s deadline)."""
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
from nemochonk_tt.k2_gdp import NemoChonkGDPConv, pack_conv_weights_for_k2
from nemochonk_tt.lifecycle import SingleDeviceSession
from nemochonk_tt.ops import compare_tensors

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k2_conv_preflight.json")


def _ref_conv(x, w):
    # x: [T, C], w: [C, 4]
    T, C = x.shape
    seq = torch.cat([torch.zeros((3, C), dtype=torch.float32), x.float()], dim=0)
    out = F.conv1d(seq.T.unsqueeze(0), w.float().unsqueeze(1), groups=C).squeeze(0).T
    return F.silu(out)


def _to_dev(dev, x):
    return ttnn.from_torch(x.contiguous(), device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def main():
    t0 = time.perf_counter()

    def _alarm_handler(signum, frame):
        raise TimeoutError("K2-Conv internal 30s deadline exceeded!")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(30)

    results = {"stage": "K2-Conv preflight", "tiny": {}, "real_speed_us": {}}
    with SingleDeviceSession(device_id=0, trace_region_size=16 * 1024 * 1024, deadline_s=30) as sess:
        dev = sess.device
        # --- 1. Tiny (H=2, Dk=64, Dv=64, Nh=3): T=1, T=4 (snaps), T=32 ---
        H, Dk, Dv, Nh = 2, 64, 64, 3
        torch.manual_seed(55)
        T = 32
        q_in = torch.randn(T, H * Dk) * 0.5
        k_in = torch.randn(T, H * Nh * Dk) * 0.5
        v_in = torch.randn(T, H * Nh * Dv) * 0.5
        g_in = torch.randn(T, H * Dv) * 0.5
        qkvg_all = torch.cat([q_in, k_in, v_in, g_in], dim=-1)  # [T, C_tot]

        qw = torch.randn(H * Dk, 4) * 0.3
        kw = torch.randn(H * Nh * Dk, 4) * 0.3
        vw = torch.randn(H * Nh * Dv, 4) * 0.3

        ref_qc = _ref_conv(q_in, qw).view(T, H, Dk).permute(1, 0, 2)
        ref_kc = _ref_conv(k_in, kw).view(T, H, Nh, Dk).permute(1, 0, 2, 3).reshape(H, T * Nh, Dk)
        ref_vc = _ref_conv(v_in, vw).view(T, H, Nh, Dv).permute(1, 0, 2, 3).reshape(H, T * Nh, Dv)

        cw_tt = _to_dev(dev, pack_conv_weights_for_k2(qw, kw, vw, H, Dk, Dv, Nh))
        c1 = NemoChonkGDPConv(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=1, save_snaps=False)
        c4 = NemoChonkGDPConv(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=4, save_snaps=True)
        c32 = NemoChonkGDPConv(dev, num_heads=H, dk=Dk, dv=Dv, nh=Nh, steps=32, save_snaps=False)

        # Sequential 32x T=1
        st_tt = _to_dev(dev, torch.zeros(1, H, 96, 32))
        qc1 = _to_dev(dev, torch.zeros(1, H, 1, Dk))
        kc1 = _to_dev(dev, torch.zeros(1, H, Nh, Dk))
        vc1 = _to_dev(dev, torch.zeros(1, H, Nh, Dv))
        sq, sk, sv, sst = [], [], [], []
        for t in range(T):
            xt = _to_dev(dev, qkvg_all[t : t + 1].reshape(1, 1, 1, -1))
            c1.run(xt, cw_tt, st_tt, qc1, kc1, vc1)
            sq.append(ttnn.to_torch(qc1)[0, :, 0, :].float())
            sk.append(ttnn.to_torch(kc1)[0, :, :Nh, :].float())
            sv.append(ttnn.to_torch(vc1)[0, :, :Nh, :].float())
            if t < 4:
                sst.append(ttnn.to_torch(st_tt)[0].float())
            xt.deallocate(True)
        sq = torch.stack(sq, dim=1)
        sk = torch.cat(sk, dim=1)
        sv = torch.cat(sv, dim=1)
        st_tt.deallocate(True); qc1.deallocate(True); kc1.deallocate(True); vc1.deallocate(True)

        cq = compare_tensors(sq, ref_qc)
        ck = compare_tensors(sk, ref_kc)
        cv = compare_tensors(sv, ref_vc)
        results["tiny"]["32x_T1_vs_ref"] = {"q": cq, "k": ck, "v": cv}
        print(f"[K2-Conv Tiny 32x T=1 vs Ref] q_PCC={cq['pcc']:.7f} max={cq['max_abs']:.2e} | "
              f"k_PCC={ck['pcc']:.7f} | v_PCC={cv['pcc']:.7f}", flush=True)

        # T=4 with snaps vs seq T=1
        st4 = _to_dev(dev, torch.zeros(1, H, 96, 32))
        sn4 = _to_dev(dev, torch.zeros(3, H, 96, 32))
        x4 = _to_dev(dev, qkvg_all[:4].reshape(1, 1, 4, -1))
        qc4 = _to_dev(dev, torch.zeros(1, H, 4, Dk))
        kc4 = _to_dev(dev, torch.zeros(1, H, 4 * Nh, Dk))
        vc4 = _to_dev(dev, torch.zeros(1, H, 4 * Nh, Dv))
        c4.run(x4, cw_tt, st4, qc4, kc4, vc4, sn4)
        q4_max = compare_tensors(ttnn.to_torch(qc4)[0, :, :4, :].float(), sq[:, :4])["max_abs"]
        k4_max = compare_tensors(ttnn.to_torch(kc4)[0, :, : 4 * Nh, :].float(), sk[:, : 4 * Nh])["max_abs"]
        v4_max = compare_tensors(ttnn.to_torch(vc4)[0, :, : 4 * Nh, :].float(), sv[:, : 4 * Nh])["max_abs"]
        sn4_h = ttnn.to_torch(sn4).float()
        sn4_max = max(compare_tensors(sn4_h[i], sst[i])["max_abs"] for i in range(3))
        results["tiny"]["T4_vs_seq_T1"] = {"q_max": q4_max, "k_max": k4_max, "v_max": v4_max, "snaps_max": sn4_max}
        print(f"[K2-Conv Tiny T=4 vs seq T=1] q_max={q4_max:.2e} k_max={k4_max:.2e} v_max={v4_max:.2e} snaps_max={sn4_max:.2e}", flush=True)
        for x in (st4, sn4, x4, qc4, kc4, vc4):
            x.deallocate(True)

        # T=32 chunk vs seq T=1
        st32 = _to_dev(dev, torch.zeros(1, H, 96, 32))
        x32 = _to_dev(dev, qkvg_all.reshape(1, 1, 32, -1))
        qc32 = _to_dev(dev, torch.zeros(1, H, 32, Dk))
        kc32 = _to_dev(dev, torch.zeros(1, H, 32 * Nh, Dk))
        vc32 = _to_dev(dev, torch.zeros(1, H, 32 * Nh, Dv))
        c32.run(x32, cw_tt, st32, qc32, kc32, vc32)
        q32_max = compare_tensors(ttnn.to_torch(qc32)[0, :, :32, :].float(), sq)["max_abs"]
        k32_max = compare_tensors(ttnn.to_torch(kc32)[0, :, : 32 * Nh, :].float(), sk)["max_abs"]
        v32_max = compare_tensors(ttnn.to_torch(vc32)[0, :, : 32 * Nh, :].float(), sv)["max_abs"]
        results["tiny"]["T32_vs_seq_T1"] = {"q_max": q32_max, "k_max": k32_max, "v_max": v32_max}
        print(f"[K2-Conv Tiny T=32 vs seq T=1] q_max={q32_max:.2e} k_max={k32_max:.2e} v_max={v32_max:.2e}", flush=True)
        for x in (st32, x32, qc32, kc32, vc32, cw_tt):
            x.deallocate(True)

        # --- 2. Real dims (H=6, Dk=128, Dv=64, Nh=3) traced speed for T=1, T=2, T=4, T=1024 ---
        Hr, Dkr, Dvr = 6, 128, 64
        cwr = _to_dev(dev, torch.randn(1, Hr, 128, 32) * 0.2)
        for name, T_cur, save_s, iters in (("T1", 1, False, 500), ("T2", 2, True, 300), ("T4", 4, True, 200), ("T1024", 1024, False, 20)):
            kern = NemoChonkGDPConv(dev, num_heads=Hr, dk=Dkr, dv=Dvr, nh=Nh, steps=T_cur, save_snaps=save_s)
            xr = _to_dev(dev, torch.randn(1, 1, T_cur, 4608) * 0.2)
            str_ = _to_dev(dev, torch.zeros(1, Hr, 96, 32))
            qcr = _to_dev(dev, torch.zeros(1, Hr, T_cur, Dkr))
            kcr = _to_dev(dev, torch.zeros(1, Hr, T_cur * Nh, Dkr))
            vcr = _to_dev(dev, torch.zeros(1, Hr, T_cur * Nh, Dvr))
            snr = _to_dev(dev, torch.zeros(T_cur - 1, Hr, 96, 32)) if save_s else None
            kern.run(xr, cwr, str_, qcr, kcr, vcr, snr)
            ttnn.synchronize_device(dev)
            with sess.capture_trace("k2_conv", cq_id=0):
                kern.run(xr, cwr, str_, qcr, kcr, vcr, snr)
            try:
                for _ in range(5):
                    sess.execute_trace("k2_conv", cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                ts = time.perf_counter()
                for _ in range(iters):
                    sess.execute_trace("k2_conv", cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                us = (time.perf_counter() - ts) * 1e6 / iters
            finally:
                sess.release_trace("k2_conv")
            results["real_speed_us"][name] = {"us_per_layer": round(us, 2), "ms_32_layers": round(us * 32.0 / 1000.0, 3)}
            print(f"[K2-Conv Real {name:5s}] {us:7.1f} us/L | 32L = {us*32/1000:.3f} ms", flush=True)
            for x in (xr, str_, qcr, kcr, vcr):
                x.deallocate(True)
            if snr is not None:
                snr.deallocate(True)
        cwr.deallocate(True)
        signal.alarm(0)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
