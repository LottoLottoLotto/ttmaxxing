#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Follow-up CPU diagnostic for FITQ blend-GPTQ on NemoChonk experts:
  (a) Per-expert calibration-split selector for w2: choose {plain_bfp4, fitq_blend} using an
      80/20 calibration split (NEVER held-out eval_set_v2), then evaluate on held-out eval_set_v2.
  (b) L34 w2 prior-strength sweep: N in {2*d_in, 4*d_in, 8*d_in} + pure routed vs pure Ad_e,
      to distinguish prior strength vs mid-stack all-token prior mismatch.
  (c) Exact measured single-arm wall time per expert (for honest 28-layer solve projection).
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
from run_fitq_blend_diag import build_inv_index, eval_pair, agg_db, select_stratified

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
CAL_ACTS_DIR = Path("/home/ttuser/work/scratch/q4_cal_acts")
EVAL_ACTS_DIR = Path("/home/ttuser/work/scratch/eval_v2_acts_3L")
OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/fitq_blend_l34_and_select.json")
LAYERS = [5, 34, 66]


def main() -> int:
    torch.set_num_threads(8)
    store = WeightStore(MODEL_DIR)
    t_all0 = time.perf_counter()

    # (a) Calibration-split selector across layers 5, 34, 66 (24 stratified experts/layer = 72 experts)
    arms = ("plain_bfp4", "fitq_blend_2d", "cal_selected_w2", "fitq_blend_4d", "fitq_blend_8d")
    agg: Dict[str, List[dict]] = {a: [] for a in arms}
    per_layer: Dict[str, dict] = {}
    pick_counts = {"blend": 0, "plain": 0}
    single_arm_times: List[float] = []

    for fi in LAYERS:
        cal = torch.load(CAL_ACTS_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
        ev = torch.load(EVAL_ACTS_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
        cal_z = cal["z_bf16"].float()
        cal_c = cal["expert_counts"]
        cal_stok, cal_off = build_inv_index(cal["topk_ids"], cal_c)
        ev_z = ev["z_bf16"].float()
        ev_c = ev["expert_counts"]
        ev_stok, ev_off = build_inv_index(ev["topk_ids"], ev_c)

        Hall = (cal_z.T @ cal_z) / float(cal_z.shape[0])
        cal_z_sub = cal_z[::4].contiguous()
        chosen = select_stratified(cal_c, ev_c, n_total=24)
        l_items: Dict[str, List[dict]] = {a: [] for a in arms}
        l_picks = {"blend": 0, "plain": 0}

        for e in chosen:
            n_e = int(cal_c[e].item())
            p = f"layers.{fi}.experts.{e}"
            w1_ex = decode_mxfp4(store.get(f"{p}.w1.weight"), store.get(f"{p}.w1.weight_scale"))
            w2_ex = decode_mxfp4(store.get(f"{p}.w2.weight"), store.get(f"{p}.w2.weight_scale"))
            X_all_e = cal_z[cal_stok[cal_off[e] : cal_off[e + 1]]]
            X_ev = ev_z[ev_stok[ev_off[e] : ev_off[e + 1]]]

            # 80/20 calibration split for selector (strictly inside calibration, NEVER touching eval_set_v2)
            n_tr = max(1, int(0.8 * n_e))
            X_tr = X_all_e[:n_tr]
            X_val = X_all_e[n_tr:] if n_tr < n_e else X_all_e

            t_one0 = time.perf_counter()
            R1 = (X_tr.T @ X_tr) / float(X_tr.shape[0])
            H_tr = clamped_relu2(X_tr @ w1_ex.T, clamp_scale=16.0)
            R2 = (H_tr.T @ H_tr) / float(X_tr.shape[0])

            Ad_e = torch.zeros((4096, 4096), dtype=torch.float32)
            for s0 in range(0, cal_z_sub.shape[0], 4096):
                hc = clamped_relu2(cal_z_sub[s0 : s0 + 4096] @ w1_ex.T, clamp_scale=16.0)
                Ad_e.addmm_(hc.T, hc)
            Ad_e.div_(float(cal_z_sub.shape[0]))

            a1 = n_tr / float(n_tr + 2 * 768)
            w1_b, _ = gptq_gsq_bfp(w1_ex, a1 * R1 + (1.0 - a1 + 1e-4) * Hall, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)

            a2_2 = n_tr / float(n_tr + 2 * 4096)
            w2_b2, _ = gptq_gsq_bfp(w2_ex, a2_2 * R2 + (1.0 - a2_2 + 1e-4) * Ad_e, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)
            single_arm_times.append(time.perf_counter() - t_one0)

            # Plain min-MSE
            w1_pl = quantize_bfp4_b(w1_ex, block_dim=0, min_mse=True)
            w2_pl = quantize_bfp4_b(w2_ex, block_dim=0, min_mse=True)

            # Calibration-split selector for w2 (on X_val, NEVER X_ev!)
            H_val = clamped_relu2(X_val @ w1_ex.T, clamp_scale=16.0)
            y_val_ref = H_val @ w2_ex.T
            err_pl = float((y_val_ref - H_val @ w2_pl.T).pow(2).sum().item())
            err_b2 = float((y_val_ref - H_val @ w2_b2.T).pow(2).sum().item())
            if err_b2 < err_pl:
                w2_sel = w2_b2
                pick_counts["blend"] += 1
                l_picks["blend"] += 1
            else:
                w2_sel = w2_pl
                pick_counts["plain"] += 1
                l_picks["plain"] += 1

            # Prior strength sweep: N = 4*d_in (16384) and 8*d_in (32768)
            a2_4 = n_tr / float(n_tr + 4 * 4096)
            w2_b4, _ = gptq_gsq_bfp(w2_ex, a2_4 * R2 + (1.0 - a2_4 + 1e-4) * Ad_e, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)
            a2_8 = n_tr / float(n_tr + 8 * 4096)
            w2_b8, _ = gptq_gsq_bfp(w2_ex, a2_8 * R2 + (1.0 - a2_8 + 1e-4) * Ad_e, mantissa_bits=3, damp_frac=0.01, gsq_sweeps=0)

            for name, w1c, w2c in (
                ("plain_bfp4", w1_pl, w2_pl),
                ("fitq_blend_2d", w1_b, w2_b2),
                ("cal_selected_w2", w1_b, w2_sel),
                ("fitq_blend_4d", w1_b, w2_b4),
                ("fitq_blend_8d", w1_b, w2_b8),
            ):
                m = eval_pair(X_ev, w1_ex, w2_ex, w1c, w2c)
                l_items[name].append(m)
                agg[name].append(m)

        per_layer[str(fi)] = {
            "cal_selector_picks": l_picks,
            "arms": {
                a: {
                    "w1_db": agg_db(l_items[a], "w1_sig", "w1_err"),
                    "w2_db": agg_db(l_items[a], "w2_sig", "w2_err"),
                    "e2e_db": agg_db(l_items[a], "e2e_sig", "e2e_err"),
                }
                for a in arms
            },
        }
        print(f"[layer {fi:02d}] picks={l_picks} arms={per_layer[str(fi)]['arms']}", flush=True)

    sec_per_exp = sum(single_arm_times) / max(len(single_arm_times), 1)
    est_28l_hours = (sec_per_exp * 14336) / 3600.0
    out = {
        "eval_activations": "held-out eval_set_v2 (20,446 tokens; selector used 80/20 split of cal_corpus_v1 ONLY)",
        "elapsed_s": round(time.perf_counter() - t_all0, 1),
        "single_arm_sec_per_expert_8T": round(sec_per_exp, 3),
        "projected_full_28layer_14336_experts_hours_8T": round(est_28l_hours, 2),
        "cal_selector_picks_total": pick_counts,
        "overall": {
            a: {
                "w1_db": agg_db(agg[a], "w1_sig", "w1_err"),
                "w2_db": agg_db(agg[a], "w2_sig", "w2_err"),
                "e2e_db": agg_db(agg[a], "e2e_sig", "e2e_err"),
            }
            for a in arms
        },
        "per_layer": per_layer,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSingle-arm fitq_blend time: {sec_per_exp:.3f} s/expert (8T) -> 14,336 experts = {est_28l_hours:.2f} hours", flush=True)
    for a in arms:
        o = out["overall"][a]
        print(f"  {a:16s}: w1={o['w1_db']:.3f} | w2={o['w2_db']:.3f} | e2e={o['e2e_db']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
