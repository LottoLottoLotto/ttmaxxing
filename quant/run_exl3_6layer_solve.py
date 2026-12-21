#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""6-layer BFP4_B routed-expert solve using the winning EXL3/FITQ arm (`fitq_blend_ce1_gr1`).

Layers: [5, 17, 29, 41, 53, 66] (6 * 512 = 3,072 experts).
Arm:
  - w1: H1_all (16,384 strided calibration tokens), damp=0.025, comp_exp=True
  - w2: H2 = alpha * R_e + (1 - alpha) * A_e, alpha = n_e / (n_e + 2*4096), damp=0.025, comp_exp=True
  - per-expert scalar gain refit c = <Q, H2 W2> / <Q, H2 Q> (clamped [0.5, 2.0])
  - cold experts (< 64 routed tokens) still get full-rank A_e via alpha -> 0 (no rank starvation).
Saves per-layer checkpoint to /home/ttuser/work/scratch/q4_exl3_6layer/layer_{li:02d}.pt
(resumable if interrupted).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
sys.path.insert(0, "/home/ttuser/work/nemochonk/quant")
from nemochonk_ref import WeightStore, clamped_relu2, decode_mxfp4
from q4_gptq_gsq import gptq_gsq_bfp

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
CAL_ACTS_DIR = Path("/home/ttuser/work/scratch/q4_cal_acts")
OUT_DIR = Path("/home/ttuser/work/scratch/q4_exl3_6layer")
LAYERS = [5, 17, 29, 41, 53, 66]


def build_inv_index(topk_ids: torch.Tensor, counts: torch.Tensor):
    flat_e = topk_ids.reshape(-1).long()
    flat_tok = torch.arange(topk_ids.shape[0], dtype=torch.int64).unsqueeze(1).expand(-1, topk_ids.shape[1]).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_tok = flat_tok[order]
    offsets = torch.zeros(513, dtype=torch.int64)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return sorted_tok, offsets


def scalar_gain_refit(W_orig: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> float:
    Hf = H.float()
    QH = Q.float() @ Hf
    num = float((QH * W_orig.float()).sum().item())
    den = float((QH * Q.float()).sum().item())
    if den <= 1e-30:
        return 1.0
    return max(0.5, min(2.0, num / den))


def main() -> int:
    torch.set_num_threads(8)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = WeightStore(MODEL_DIR)
    summary = {"arm": "fitq_blend_ce1_gr1", "layers": {}}
    t_all = time.perf_counter()

    for li in LAYERS:
        out_pt = OUT_DIR / f"layer_{li:02d}.pt"
        if out_pt.exists():
            print(f"[L{li:02d}] already exists, skipping.", flush=True)
            continue
        tl0 = time.perf_counter()
        cal = torch.load(CAL_ACTS_DIR / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
        X_cal = cal["z_bf16"].float()
        topk_cal = cal["topk_ids"]
        cal_counts = cal["expert_counts"]
        cal_tok_sorted, cal_off = build_inv_index(topk_cal, cal_counts)

        stride = max(1, X_cal.shape[0] // 16384)
        X_sub = X_cal[::stride].contiguous()
        H1_all = (X_sub.T @ X_sub) / float(X_sub.shape[0])

        w1_out = torch.empty((512, 4096, 768), dtype=torch.bfloat16)
        w2_out = torch.empty((512, 768, 4096), dtype=torch.bfloat16)
        gains = torch.ones((512,), dtype=torch.float32)

        for e in range(512):
            p = f"layers.{li}.experts.{e}"
            w1_ex = decode_mxfp4(store.get(f"{p}.w1.weight"), store.get(f"{p}.w1.weight_scale")).float()
            w2_ex = decode_mxfp4(store.get(f"{p}.w2.weight"), store.get(f"{p}.w2.weight_scale")).float()

            w1_q, _ = gptq_gsq_bfp(w1_ex, H1_all, mantissa_bits=3, damp_frac=0.025, gsq_sweeps=0)

            h_all = clamped_relu2(X_sub @ w1_q.T, clamp_scale=16.0)
            A_e = (h_all.T @ h_all) / float(h_all.shape[0])

            cal_idx = cal_tok_sorted[cal_off[e] : cal_off[e + 1]]
            n_e = int(cal_idx.shape[0])
            if n_e > 0:
                h_rt = clamped_relu2(X_cal[cal_idx] @ w1_q.T, clamp_scale=16.0)
                R_e = (h_rt.T @ h_rt) / float(n_e)
                alpha = float(n_e) / float(n_e + 2 * 4096)
                H2 = alpha * R_e + (1.0 - alpha) * A_e
            else:
                H2 = A_e

            w2_q, _ = gptq_gsq_bfp(w2_ex, H2, mantissa_bits=3, damp_frac=0.025, gsq_sweeps=0)
            gains[e] = scalar_gain_refit(w2_ex, w2_q, H2)
            w1_out[e] = w1_q.to(torch.bfloat16)
            w2_out[e] = w2_q.to(torch.bfloat16)

            if (e + 1) % 64 == 0:
                dt = time.perf_counter() - tl0
                print(f"  [L{li:02d}] {e+1}/512 ({dt:.1f}s, {dt/(e+1):.2f}s/exp)", flush=True)

        torch.save({"layer": li, "arm": "fitq_blend_ce1_gr1", "w1_q": w1_out, "w2_q": w2_out, "gains": gains}, out_pt)
        el = round(time.perf_counter() - tl0, 1)
        summary["layers"][f"L{li}"] = {"elapsed_s": el, "gain_mean": round(float(gains.mean().item()), 5)}
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[L{li:02d}] SAVED {out_pt} in {el}s (gain_mean={summary['layers'][f'L{li}']['gain_mean']})", flush=True)

    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"ALL 6 LAYERS DONE in {summary['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
