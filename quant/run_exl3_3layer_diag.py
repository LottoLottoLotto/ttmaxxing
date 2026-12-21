#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Extended 3-layer held-out diagnostic (L5/L34/L66, 72 stratified experts) for EXL3/FITQ second-matrix arms.

Evaluates on held-out eval_set_v2 activations (w2 dB and e2e dB per layer, incl. L34):
  - plain_bfp4: per-block min-MSE BFP4_B (baseline)
  - Arm 1 (all_tok): pure all-token Hessian (alpha=0, EXL3 default), damping = 0.025 * mean(diag)
  - Arm 2 (affinity): affinity-weighted all-token H_e = sum_t (eps + p_e(t)/mean_p_e) a_t a_t^T, eps=0.1, damp=0.025
  - Arm 3 (fitq_blend): H_e = alpha * R_e + (1 - alpha) * A, alpha = n_e / (n_e + 2*d_in), damp=0.025
Each of Arms 1-3 tested with and without:
  - (4) per-expert scalar gain refit c = <Q, H W> / <Q, H Q> (folded into expert output scale)
  - (5) exponent chosen on error-compensated group (comp_exp=True) vs raw uncompensated group (comp_exp=False)

Pass line for 6-layer model-level run:
  - no layer's w2 dB below plain rounding
  - median e2e gain >= +2.0 dB
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
sys.path.insert(0, "/home/ttuser/work/nemochonk/quant")
from nemochonk_ref import WeightStore, clamped_relu2, decode_mxfp4
from bfp_sim import quantize_bfp4_b
from q4_gptq_gsq import gptq_gsq_bfp, _get_bfp_luts

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
CAL_ACTS_DIR = Path("/home/ttuser/work/scratch/q4_cal_acts")
EVAL_ACTS_DIR = Path("/home/ttuser/work/scratch/eval_v2_acts_3L")
OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/exl3_3layer_diag.json")
LAYERS = [5, 34, 66]


def build_inv_index(topk_ids: torch.Tensor, counts: torch.Tensor):
    flat_e = topk_ids.reshape(-1).long()
    flat_tok = torch.arange(topk_ids.shape[0], dtype=torch.int64).unsqueeze(1).expand(-1, topk_ids.shape[1]).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_tok = flat_tok[order]
    offsets = torch.zeros(513, dtype=torch.int64)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return sorted_tok, offsets


def select_stratified(cal_counts: torch.Tensor, ev_counts: torch.Tensor, n_total: int = 24) -> List[int]:
    cands = [e for e in range(512) if int(ev_counts[e].item()) > 0]
    b1 = [e for e in cands if 64 <= int(cal_counts[e].item()) < 500]
    b2 = [e for e in cands if 500 <= int(cal_counts[e].item()) < 2000]
    b3 = [e for e in cands if int(cal_counts[e].item()) >= 2000]
    out: List[int] = []
    for grp, k in ((b1, 8), (b2, 8), (b3, 8)):
        step = max(1, len(grp) // max(k, 1))
        out.extend(grp[::step][:k])
    return out[:n_total]


def gptq_bfp4_fixed_raw_exp(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    damp_frac: float = 0.025,
    block_cols: int = 128,
) -> torch.Tensor:
    """GPTQ onto BFP4_B with each 16-row block's shared exponent FIXED from raw W_in (not error-compensated)."""
    N_out, K_in = W_in.shape
    W = W_in.float().clone()
    H = H_in.double().clone()
    diag = torch.diag(H)
    dead = diag <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    # Precompute raw-group min-MSE step per 16-row block for every column j
    pow2_lut, deltas = _get_bfp_luts(W.device)
    qmax = 7  # 3 mantissa bits
    blk_all = W.t().contiguous().view(K_in, -1, 16)  # [K_in, N_out/16, 16]
    max_abs = blk_all.abs().amax(dim=-1)
    exp = ((max_abs.view(torch.int32) >> 23) & 0xFF) - 127
    e_idx = (exp.unsqueeze(-1) + deltas - 2 + 126).clamp(0, 253)
    steps = pow2_lut[e_idx].unsqueeze(-1)
    inv_steps = pow2_lut[252 - e_idx].unsqueeze(-1)
    b3 = blk_all.unsqueeze(2)
    cand = torch.round(b3 * inv_steps).clamp_(-qmax, qmax) * steps
    best_i = (b3 - cand).pow_(2).sum(dim=-1).argmin(dim=-1)
    # Gather fixed step & inv_step per [K_in, N_out/16]
    idx_k = torch.arange(K_in).unsqueeze(1).expand(-1, blk_all.shape[1])
    idx_b = torch.arange(blk_all.shape[1]).unsqueeze(0).expand(K_in, -1)
    fixed_step = steps[idx_k, idx_b, best_i, 0]       # [K_in, N_out/16]
    fixed_inv = inv_steps[idx_k, idx_b, best_i, 0]
    zero_mask = (max_abs == 0)

    # Actorder permutation
    perm = torch.argsort(torch.diag(H), descending=True)
    invperm = torch.argsort(perm)
    W = W[:, perm]
    H = H[perm][:, perm]
    fixed_step = fixed_step[perm]
    fixed_inv = fixed_inv[perm]
    zero_mask = zero_mask[perm]

    damp = damp_frac * float(torch.diag(H).mean().item())
    if damp <= 0:
        damp = 1e-6
    H.diagonal().add_(damp)
    for mult in (1.0, 2.0, 4.0, 8.0, 16.0):
        try:
            L = torch.linalg.cholesky(H)
            Hinv = torch.cholesky_inverse(L)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            H.diagonal().add_(damp * mult)
    else:
        return quantize_bfp4_b(W_in)

    Q = torch.zeros_like(W)
    for i1 in range(0, K_in, block_cols):
        i2 = min(i1 + block_cols, K_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2].float()
        for i in range(count):
            col = W1[:, i].view(-1, 16)
            st = fixed_step[i1 + i].unsqueeze(-1)
            ist = fixed_inv[i1 + i].unsqueeze(-1)
            q = torch.round(col * ist).clamp_(-qmax, qmax) * st
            q[zero_mask[i1 + i]] = 0.0
            q_flat = q.view(-1)
            Q1[:, i] = q_flat
            d = float(Hinv1[i, i].item())
            err = (W1[:, i] - q_flat) / max(d, 1e-12)
            Err1[:, i] = err
            if i + 1 < count:
                W1[:, i + 1 :] -= err.unsqueeze(1) * Hinv1[i, i + 1 :].unsqueeze(0)
        Q[:, i1:i2] = Q1
        if i2 < K_in:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:].float()
    return Q[:, invperm]


def scalar_gain_refit(W_orig: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> float:
    """Closed-form per-expert scalar gain c = <Q, W H> / <Q, Q H> in the Hessian metric."""
    Hf = H.float()
    QH = Q.float() @ Hf
    num = float((QH * W_orig.float()).sum().item())
    den = float((QH * Q.float()).sum().item())
    if den <= 1e-30:
        return 1.0
    c = num / den
    return max(0.5, min(2.0, c))


def eval_pair(X: torch.Tensor, w1_ex, w2_ex, w1_q, w2_q, gain: float = 1.0) -> Dict[str, float]:
    h_ex = clamped_relu2(X @ w1_ex.T, clamp_scale=16.0)
    y_ex = h_ex @ w2_ex.T
    h_q = clamped_relu2(X @ w1_q.T, clamp_scale=16.0)
    y_q = (h_q @ w2_q.T) * gain
    y_w2 = (h_ex @ w2_q.T) * gain
    return {
        "w2_sig": float(y_ex.pow(2).sum().item()),
        "w2_err": float((y_ex - y_w2).pow(2).sum().item()),
        "e2e_sig": float(y_ex.pow(2).sum().item()),
        "e2e_err": float((y_ex - y_q).pow(2).sum().item()),
    }


def agg_db(items: List[dict], sk: str, ek: str) -> float:
    s = sum(x[sk] for x in items)
    e = sum(x[ek] for x in items)
    return round(10.0 * math.log10(s / max(e, 1e-30)), 3) if s > 0 else 0.0


def main() -> int:
    torch.set_num_threads(8)
    t0 = time.perf_counter()
    store = WeightStore(MODEL_DIR)

    arm_names = ["plain_bfp4"]
    for h_mode in ("all_tok", "affinity", "fitq_blend"):
        for comp_exp in (False, True):
            for gain_refit in (False, True):
                arm_names.append(f"{h_mode}_ce{int(comp_exp)}_gr{int(gain_refit)}")

    out_report: Dict[str, dict] = {"layers": {}, "summary": {}, "pass_line": {"min_w2_vs_plain_db": 0.0, "min_median_e2e_gain_db": 2.0}}

    for li in LAYERS:
        tl0 = time.perf_counter()
        cal = torch.load(CAL_ACTS_DIR / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
        ev = torch.load(EVAL_ACTS_DIR / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
        X_cal = cal["x"].float()          # [T_cal, 768]
        topk_cal = cal["topk_ids"]        # [T_cal, 8]
        topw_cal = cal.get("topk_w", None)
        if topw_cal is not None:
            topw_cal = topw_cal.float()
        cal_counts = torch.bincount(topk_cal.reshape(-1).long(), minlength=512)
        cal_tok_sorted, cal_off = build_inv_index(topk_cal, cal_counts)

        X_ev = ev["x"].float()
        topk_ev = ev["topk_ids"]
        ev_counts = torch.bincount(topk_ev.reshape(-1).long(), minlength=512)
        ev_tok_sorted, ev_off = build_inv_index(topk_ev, ev_counts)

        # Subsample 16,384 calibration tokens uniformly for all-token Hessian A (4x dim=4096)
        T_cal = X_cal.shape[0]
        stride = max(1, T_cal // 16384)
        X_sub = X_cal[::stride]
        H1_all = (X_sub.T @ X_sub) / float(X_sub.shape[0])

        # Load layer expert weights (MXFP4 -> FP32)
        w1_b = store.get(f"layers.{li}.feed_forward.experts.w1_weight")
        w1_s = store.get(f"layers.{li}.feed_forward.experts.w1_scale")
        w2_b = store.get(f"layers.{li}.feed_forward.experts.w2_weight")
        w2_s = store.get(f"layers.{li}.feed_forward.experts.w2_scale")

        experts = select_stratified(cal_counts, ev_counts, n_total=24)
        layer_metrics: Dict[str, List[dict]] = {a: [] for a in arm_names}

        for e in experts:
            w1_ex = decode_mxfp4(w1_b[e], w1_s[e]).float()
            w2_ex = decode_mxfp4(w2_b[e], w2_s[e]).float()

            # Held-out routed eval inputs for expert e
            ev_idx = ev_tok_sorted[ev_off[e] : ev_off[e + 1]]
            X_e_ev = X_ev[ev_idx]

            # Plain BFP4 baseline
            w1_plain = quantize_bfp4_b(w1_ex)
            w2_plain = quantize_bfp4_b(w2_ex)
            layer_metrics["plain_bfp4"].append(eval_pair(X_e_ev, w1_ex, w2_ex, w1_plain, w2_plain, 1.0))

            # Solve w1 once with all-token H1 (d_in=768 is well-conditioned)
            w1_q, _ = gptq_gsq_bfp(w1_ex, H1_all, mantissa_bits=3, damp_frac=0.025, gsq_sweeps=0)

            # Build w2 Hessians:
            # (a) All-token A_e over X_sub pushed through w1_q
            h_all = clamped_relu2(X_sub @ w1_q.T, clamp_scale=16.0)
            A_e = (h_all.T @ h_all) / float(h_all.shape[0])

            # (b) Routed R_e over routed calibration tokens
            cal_idx = cal_tok_sorted[cal_off[e] : cal_off[e + 1]]
            n_e = int(cal_idx.shape[0])
            X_e_cal = X_cal[cal_idx]
            h_rt = clamped_relu2(X_e_cal @ w1_q.T, clamp_scale=16.0)
            R_e = (h_rt.T @ h_rt) / max(float(n_e), 1.0)

            # (c) Affinity-weighted all-token: eps * A_e + (1/mean_p) * sum_routed p_te h_t h_t^T
            eps = 0.1
            if topw_cal is not None and n_e > 0:
                # Extract weight for expert e on routed tokens
                mask_e = (topk_cal[cal_idx] == e)
                p_e = (topw_cal[cal_idx] * mask_e.float()).sum(dim=-1).clamp(min=1e-6)
                p_norm = p_e / p_e.mean()
                h_rt_w = h_rt * p_norm.sqrt().unsqueeze(-1)
                R_aff = (h_rt_w.T @ h_rt_w) / float(n_e)
            else:
                R_aff = R_e
            H_aff = (eps * A_e + R_aff) / (1.0 + eps)

            # (d) FITQ blend: alpha = n_e / (n_e + 2 * 4096)
            alpha = float(n_e) / float(n_e + 2 * 4096)
            H_fitq = alpha * R_e + (1.0 - alpha) * A_e

            h_map = {
                "all_tok": A_e,
                "affinity": H_aff,
                "fitq_blend": H_fitq,
            }

            for h_mode, H2 in h_map.items():
                for comp_exp in (False, True):
                    if comp_exp:
                        w2_q, _ = gptq_gsq_bfp(w2_ex, H2, mantissa_bits=3, damp_frac=0.025, gsq_sweeps=0)
                    else:
                        w2_q = gptq_bfp4_fixed_raw_exp(w2_ex, H2, damp_frac=0.025)
                    c_gain = scalar_gain_refit(w2_ex, w2_q, H2)
                    layer_metrics[f"{h_mode}_ce{int(comp_exp)}_gr0"].append(
                        eval_pair(X_e_ev, w1_ex, w2_ex, w1_q, w2_q, 1.0)
                    )
                    layer_metrics[f"{h_mode}_ce{int(comp_exp)}_gr1"].append(
                        eval_pair(X_e_ev, w1_ex, w2_ex, w1_q, w2_q, c_gain)
                    )

        out_report["layers"][f"L{li}"] = {
            a: {
                "w2_db": agg_db(layer_metrics[a], "w2_sig", "w2_err"),
                "e2e_db": agg_db(layer_metrics[a], "e2e_sig", "e2e_err"),
            }
            for a in arm_names
        }
        print(f"[L{li}] done in {time.perf_counter()-tl0:.1f}s | plain w2={out_report['layers'][f'L{li}']['plain_bfp4']['w2_db']} e2e={out_report['layers'][f'L{li}']['plain_bfp4']['e2e_db']}", flush=True)
        OUT_JSON.write_text(json.dumps(out_report, indent=2) + "\n")

    # Summary + pass line check
    for a in arm_names:
        w2_gains = [out_report["layers"][f"L{li}"][a]["w2_db"] - out_report["layers"][f"L{li}"]["plain_bfp4"]["w2_db"] for li in LAYERS]
        e2e_gains = [out_report["layers"][f"L{li}"][a]["e2e_db"] - out_report["layers"][f"L{li}"]["plain_bfp4"]["e2e_db"] for li in LAYERS]
        med_e2e_gain = sorted(e2e_gains)[1]
        passes = (min(w2_gains) >= 0.0) and (med_e2e_gain >= 2.0)
        out_report["summary"][a] = {
            "L5_w2": out_report["layers"]["L5"][a]["w2_db"],
            "L34_w2": out_report["layers"]["L34"][a]["w2_db"],
            "L66_w2": out_report["layers"]["L66"][a]["w2_db"],
            "min_w2_gain_db": round(min(w2_gains), 3),
            "median_e2e_gain_db": round(med_e2e_gain, 3),
            "passes_6layer_gate": passes,
        }
        print(f"  {a:24s} L5/L34/L66 w2=({out_report['summary'][a]['L5_w2']:.2f}/{out_report['summary'][a]['L34_w2']:.2f}/{out_report['summary'][a]['L66_w2']:.2f}) min_w2_gain={min(w2_gains):+.2f} med_e2e_gain={med_e2e_gain:+.2f} pass={passes}", flush=True)

    out_report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(out_report, indent=2) + "\n")
    print(f"Saved {OUT_JSON} ({out_report['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
