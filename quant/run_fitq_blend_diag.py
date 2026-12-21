#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Empirical-Bayes expert Hessian blend adapted from Morrowmake/fitq
# (Apache-2.0, fitq/convert/capture.py:1095-1125).
"""3-layer held-out diagnostic for FITQ empirical-Bayes Hessian blend on NemoChonk experts.

Compares on held-out eval_set_v2 activations (layers 5, 34, 66; 24 stratified experts/layer = 72 experts):
  1. plain_bfp4:     per-block min-MSE BFP4_B
  2. routed_gptq:    raw routed Hessian R_e (alpha = 1.0, damp = 0.01) — reproduces our prior w2 overfit
  3. fitq_blend:     H_e = alpha * R_e + (1 - alpha) * A, alpha = n_e / (n_e + 2 * d_in),
                     where A = Hall (all 131K layer tokens) for w1 (d_in=768, N=1536)
                     and A = Ad_e (all layer tokens pushed through expert e!) for w2 (d_in=4096, N=8192)
  4. fitq_all:       alpha = 0.0 (pure A: Hall for w1, Ad_e for w2; EXL3 mode)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
sys.path.insert(0, "/home/ttuser/work/nemochonk/quant")
from nemochonk_ref import WeightStore, clamped_relu2, decode_mxfp4
from bfp_sim import quantize_bfp4_b
from q4_gptq_gsq import gptq_gsq_bfp

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
CAL_ACTS_DIR = Path("/home/ttuser/work/scratch/q4_cal_acts")
EVAL_ACTS_DIR = Path("/home/ttuser/work/scratch/eval_v2_acts_3L")
OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/fitq_blend_diag.json")
LAYERS = [5, 34, 66]


def build_inv_index(topk_ids: torch.Tensor, counts: torch.Tensor):
    flat_e = topk_ids.reshape(-1).long()
    flat_tok = torch.arange(topk_ids.shape[0], dtype=torch.int64).unsqueeze(1).expand(-1, topk_ids.shape[1]).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_tok = flat_tok[order]
    offsets = torch.zeros(513, dtype=torch.int64)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return sorted_tok, offsets


def eval_pair(X: torch.Tensor, w1_ex, w2_ex, w1_q, w2_q) -> Dict[str, float]:
    h_ex = clamped_relu2(X @ w1_ex.T, clamp_scale=16.0)
    y_ex = h_ex @ w2_ex.T
    h_q = clamped_relu2(X @ w1_q.T, clamp_scale=16.0)
    y_q = h_q @ w2_q.T
    y_w2 = h_ex @ w2_q.T
    return {
        "w1_sig": float((X @ w1_ex.T).pow(2).sum().item()),
        "w1_err": float((X @ (w1_ex - w1_q).T).pow(2).sum().item()),
        "w2_sig": float(y_ex.pow(2).sum().item()),
        "w2_err": float((y_ex - y_w2).pow(2).sum().item()),
        "e2e_sig": float(y_ex.pow(2).sum().item()),
        "e2e_err": float((y_ex - y_q).pow(2).sum().item()),
    }


def agg_db(items: List[dict], sk: str, ek: str) -> float:
    s = sum(x[sk] for x in items)
    e = sum(x[ek] for x in items)
    return round(10.0 * math.log10(s / max(e, 1e-30)), 3) if s > 0 else 0.0


def select_stratified(cal_counts: torch.Tensor, ev_counts: torch.Tensor, n_total: int = 24) -> List[int]:
    """Pick 24 experts stratified across calibration count buckets (cold/med/hot) with eval hits > 0."""
    cands = [e for e in range(512) if int(ev_counts[e].item()) > 0]
    b1 = [e for e in cands if 64 <= int(cal_counts[e].item()) < 500]
    b2 = [e for e in cands if 500 <= int(cal_counts[e].item()) < 2000]
    b3 = [e for e in cands if int(cal_counts[e].item()) >= 2000]
    out: List[int] = []
    for grp, k in ((b1, 8), (b2, 8), (b3, 8)):
        step = max(1, len(grp) // max(k, 1))
        out.extend(grp[::step][:k])
    return out[:n_total]


def main() -> int:
    torch.set_num_threads(8)
    store = WeightStore(MODEL_DIR)
    # Use a 32,768-token stratified stride of the 131,072 cal tokens for Ad_e (full rank >> 4096, 4x faster on CPU!)
    # and all 131,072 tokens for Hall (instant: 768x768).
    arms = ("plain_bfp4", "routed_gptq", "fitq_blend", "fitq_all")
    agg_all: Dict[str, List[dict]] = {a: [] for a in arms}
    agg_by_bucket: Dict[str, Dict[str, List[dict]]] = {a: {} for a in arms}
    per_layer: Dict[str, dict] = {}
    t_start = time.perf_counter()

    for fi in LAYERS:
        tl0 = time.perf_counter()
        cal = torch.load(CAL_ACTS_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
        ev = torch.load(EVAL_ACTS_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
        cal_z = cal["z_bf16"].float()  # [131072, 768]
        cal_c = cal["expert_counts"]
        cal_stok, cal_off = build_inv_index(cal["topk_ids"], cal_c)
        ev_z = ev["z_bf16"].float()
        ev_c = ev["expert_counts"]
        ev_stok, ev_off = build_inv_index(ev["topk_ids"], ev_c)

        # Hall [768, 768] = mean(x x^T) over all 131,072 layer tokens
        Hall = (cal_z.T @ cal_z) / float(cal_z.shape[0])
        # Strided 32,768 tokens across all 7 domains for Ad_e (32768 >> d_in=4096 -> full rank)
        cal_z_sub = cal_z[::4].contiguous()  # [32768, 768]

        chosen = select_stratified(cal_c, ev_c, n_total=24)
        layer_items: Dict[str, List[dict]] = {a: [] for a in arms}

        for idx_e, e in enumerate(chosen):
            n_e = int(cal_c[e].item())
            bname = "64_500" if n_e < 500 else ("500_2000" if n_e < 2000 else "gt_2000")
            p = f"layers.{fi}.experts.{e}"
            w1_ex = decode_mxfp4(store.get(f"{p}.w1.weight"), store.get(f"{p}.w1.weight_scale"))  # [4096, 768]
            w2_ex = decode_mxfp4(store.get(f"{p}.w2.weight"), store.get(f"{p}.w2.weight_scale"))  # [768, 4096]
            X_cal = cal_z[cal_stok[cal_off[e] : cal_off[e + 1]]]  # [n_e, 768]
            X_ev = ev_z[ev_stok[ev_off[e] : ev_off[e + 1]]]

            # Routed Hessians R_e (mean over routed tokens)
            R1 = (X_cal.T @ X_cal) / max(n_e, 1)  # [768, 768]
            H_cal = clamped_relu2(X_cal @ w1_ex.T, clamp_scale=16.0)  # [n_e, 4096]
            R2 = (H_cal.T @ H_cal) / max(n_e, 1)  # [4096, 4096]

            # FITQ all-layer prior Ad_e for w2: push ALL 32,768 layer tokens through expert e!
            # Chunked to keep peak RAM tiny
            Ad_e = torch.zeros((4096, 4096), dtype=torch.float32)
            for s0 in range(0, cal_z_sub.shape[0], 4096):
                hc = clamped_relu2(cal_z_sub[s0 : s0 + 4096] @ w1_ex.T, clamp_scale=16.0)
                Ad_e.addmm_(hc.T, hc)
            Ad_e.div_(float(cal_z_sub.shape[0]))

            # FITQ empirical-Bayes alpha = n_e / (n_e + 2 * d_in) (fitq/convert/capture.py:1095-1125)
            alpha1 = n_e / float(n_e + 2 * 768)
            alpha2 = n_e / float(n_e + 2 * 4096)
            eps = 1e-4

            H1_blend = alpha1 * R1 + (1.0 - alpha1 + eps) * Hall
            H2_blend = alpha2 * R2 + (1.0 - alpha2 + eps) * Ad_e

            # Arm 1: plain min-MSE BFP4
            w1_pl = quantize_bfp4_b(w1_ex, block_dim=0, min_mse=True)
            w2_pl = quantize_bfp4_b(w2_ex, block_dim=0, min_mse=True)
            m_pl = eval_pair(X_ev, w1_ex, w2_ex, w1_pl, w2_pl)

            # Arm 2: routed GPTQ (alpha=1)
            w1_r, _ = gptq_gsq_bfp(w1_ex, R1, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)
            w2_r, _ = gptq_gsq_bfp(w2_ex, R2, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)
            m_r = eval_pair(X_ev, w1_ex, w2_ex, w1_r, w2_r)

            # Arm 3: FITQ blend GPTQ (alpha = n_e / (n_e + 2*d_in), A = Hall / Ad_e)
            w1_b, _ = gptq_gsq_bfp(w1_ex, H1_blend, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)
            w2_b, _ = gptq_gsq_bfp(w2_ex, H2_blend, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)
            m_b = eval_pair(X_ev, w1_ex, w2_ex, w1_b, w2_b)

            # Arm 4: FITQ all-token prior only (alpha = 0, EXL3 mode)
            w1_a, _ = gptq_gsq_bfp(w1_ex, Hall, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)
            w2_a, _ = gptq_gsq_bfp(w2_ex, Ad_e, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)
            m_a = eval_pair(X_ev, w1_ex, w2_ex, w1_a, w2_a)

            for name, m in (("plain_bfp4", m_pl), ("routed_gptq", m_r), ("fitq_blend", m_b), ("fitq_all", m_a)):
                layer_items[name].append(m)
                agg_all[name].append(m)
                agg_by_bucket[name].setdefault(bname, []).append(m)

        per_layer[str(fi)] = {
            "n_experts": len(chosen),
            "elapsed_s": round(time.perf_counter() - tl0, 1),
            "arms": {
                a: {
                    "w1_db": agg_db(layer_items[a], "w1_sig", "w1_err"),
                    "w2_db": agg_db(layer_items[a], "w2_sig", "w2_err"),
                    "e2e_db": agg_db(layer_items[a], "e2e_sig", "e2e_err"),
                }
                for a in arms
            },
        }
        print(f"[layer {fi:02d}] ({per_layer[str(fi)]['elapsed_s']}s): {per_layer[str(fi)]['arms']}", flush=True)

    summary = {
        "n_experts_total": len(agg_all["plain_bfp4"]),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "overall": {
            a: {
                "w1_db": agg_db(agg_all[a], "w1_sig", "w1_err"),
                "w2_db": agg_db(agg_all[a], "w2_sig", "w2_err"),
                "e2e_db": agg_db(agg_all[a], "e2e_sig", "e2e_err"),
            }
            for a in arms
        },
        "by_bucket": {
            b: {
                a: {
                    "n": len(agg_by_bucket[a].get(b, [])),
                    "w1_db": agg_db(agg_by_bucket[a].get(b, []), "w1_sig", "w1_err"),
                    "w2_db": agg_db(agg_by_bucket[a].get(b, []), "w2_sig", "w2_err"),
                    "e2e_db": agg_db(agg_by_bucket[a].get(b, []), "e2e_sig", "e2e_err"),
                }
                for a in arms
            }
            for b in ("64_500", "500_2000", "gt_2000")
        },
        "per_layer": per_layer,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== OVERALL 72-EXPERT HELD-OUT SUMMARY ===", flush=True)
    for a in arms:
        o = summary["overall"][a]
        print(f"  {a:14s}: w1={o['w1_db']:.3f} dB | w2={o['w2_db']:.3f} dB | e2e={o['e2e_db']:.3f} dB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
