#!/usr/bin/env python3
"""Item 1 & Item 3: Held-out layer-level expert output SQNR diagnosis & regularization sweep.

Evaluates on held-out routed activations captured from eval_set_v2.json (20,446 tok) on 3 layers
(early=5, mid=34, late=66):
  1. Plain min-MSE BFP4 vs saved GPTQ BFP4: per-expert end-to-end output SQNR
     (y = clamped_relu2(x @ w1^T) @ w2^T vs exact MXFP4), plus separate w1 and w2 held-out SQNR,
     broken down by calibration token count: cold (<64), 64-500, 500-2000, >2000.
  2. Regularization sweep on a 64-expert stratified sample per layer (evaluated on held-out eval_set_v2):
     - Shrinkage toward layer-pooled Hessian H_layer: H = (1 - a) * H_e + a * scale * H_layer
       for fixed a in {0.0, 0.1, 0.25, 0.5, 0.75, 1.0} and adaptive a = k / (c_e + k) (k in {256, 1024}).
     - Damping sweep: damp_frac in {0.01, 0.05, 0.20}.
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
Q4_EXPERTS_DIR = Path("/home/ttuser/work/scratch/q4_experts_bfp4")
OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/q4_experts_diagnosis.json")
LAYERS = [5, 34, 66]


def sqnr_db(y_ref: torch.Tensor, y_q: torch.Tensor) -> float:
    sig = float(y_ref.pow(2).sum().item())
    err = float((y_ref - y_q).pow(2).sum().item())
    return 10.0 * math.log10(sig / max(err, 1e-30)) if sig > 0 else 99.0


def build_inv_index(topk_ids: torch.Tensor, counts: torch.Tensor):
    flat_e = topk_ids.reshape(-1).long()
    flat_tok = torch.arange(topk_ids.shape[0], dtype=torch.int64).unsqueeze(1).expand(-1, topk_ids.shape[1]).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_tok = flat_tok[order]
    offsets = torch.zeros(513, dtype=torch.int64)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return sorted_tok, offsets


def bucket_name(c: int) -> str:
    if c < 64:
        return "cold_<64"
    if c < 500:
        return "64_500"
    if c < 2000:
        return "500_2000"
    return "gt_2000"


def eval_expert_pair(X: torch.Tensor, w1_ex, w2_ex, w1_q, w2_q):
    h_ex = clamped_relu2(X @ w1_ex.T, clamp_scale=16.0)
    y_ex = h_ex @ w2_ex.T
    h_q = clamped_relu2(X @ w1_q.T, clamp_scale=16.0)
    y_q = h_q @ w2_q.T
    y_w2_only = h_ex @ w2_q.T
    return {
        "w1_sig": float((X @ w1_ex.T).pow(2).sum().item()),
        "w1_err": float((X @ (w1_ex - w1_q).T).pow(2).sum().item()),
        "w2_sig": float(y_ex.pow(2).sum().item()),
        "w2_err": float((y_ex - y_w2_only).pow(2).sum().item()),
        "e2e_sig": float(y_ex.pow(2).sum().item()),
        "e2e_err": float((y_ex - y_q).pow(2).sum().item()),
    }


def agg_sqnr(items: List[dict], key_s: str, key_e: str) -> float:
    s = sum(x[key_s] for x in items)
    e = sum(x[key_e] for x in items)
    return round(10.0 * math.log10(s / max(e, 1e-30)), 3) if s > 0 else 0.0


def main():
    torch.set_num_threads(8)
    store = WeightStore(MODEL_DIR)
    report = {"layers": {}, "regularization_sweep": {}}

    # PART 1: Full 512-expert held-out output SQNR on layers 5, 34, 66
    print("=== PART 1: Held-out eval_set_v2 output SQNR (plain min-MSE vs saved GPTQ BFP4) ===", flush=True)
    for fi in LAYERS:
        t0 = time.perf_counter()
        ev = torch.load(EVAL_ACTS_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
        q4 = torch.load(Q4_EXPERTS_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
        cal_counts = q4["counts"]
        ev_z = ev["z_bf16"]
        ev_counts = ev["expert_counts"]
        ev_stok, ev_off = build_inv_index(ev["topk_ids"], ev_counts)

        buckets_plain: Dict[str, List[dict]] = {}
        buckets_gptq: Dict[str, List[dict]] = {}
        all_plain, all_gptq = [], []

        for e in range(512):
            n_ev = int(ev_counts[e].item())
            if n_ev == 0:
                continue
            X_ev = ev_z[ev_stok[ev_off[e] : ev_off[e + 1]]].float()
            p = f"layers.{fi}.experts.{e}"
            w1_ex = decode_mxfp4(store.get(f"{p}.w1.weight"), store.get(f"{p}.w1.weight_scale"))
            w2_ex = decode_mxfp4(store.get(f"{p}.w2.weight"), store.get(f"{p}.w2.weight_scale"))
            w1_pl = quantize_bfp4_b(w1_ex, block_dim=0, min_mse=True)
            w2_pl = quantize_bfp4_b(w2_ex, block_dim=0, min_mse=True)
            w1_g = q4["w1_q"][e].float()
            w2_g = q4["w2_q"][e].float()

            mp = eval_expert_pair(X_ev, w1_ex, w2_ex, w1_pl, w2_pl)
            mg = eval_expert_pair(X_ev, w1_ex, w2_ex, w1_g, w2_g)
            b = bucket_name(int(cal_counts[e].item()))
            buckets_plain.setdefault(b, []).append(mp)
            buckets_gptq.setdefault(b, []).append(mg)
            all_plain.append(mp)
            all_gptq.append(mg)

        layer_res = {
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "overall": {
                "n_active_eval_experts": len(all_plain),
                "plain_w1_db": agg_sqnr(all_plain, "w1_sig", "w1_err"),
                "gptq_w1_db": agg_sqnr(all_gptq, "w1_sig", "w1_err"),
                "plain_w2_db": agg_sqnr(all_plain, "w2_sig", "w2_err"),
                "gptq_w2_db": agg_sqnr(all_gptq, "w2_sig", "w2_err"),
                "plain_e2e_db": agg_sqnr(all_plain, "e2e_sig", "e2e_err"),
                "gptq_e2e_db": agg_sqnr(all_gptq, "e2e_sig", "e2e_err"),
            },
            "by_cal_bucket": {},
        }
        layer_res["overall"]["gain_e2e_db"] = round(layer_res["overall"]["gptq_e2e_db"] - layer_res["overall"]["plain_e2e_db"], 3)
        for b in ["cold_<64", "64_500", "500_2000", "gt_2000"]:
            if b in buckets_plain:
                pe = agg_sqnr(buckets_plain[b], "e2e_sig", "e2e_err")
                ge = agg_sqnr(buckets_gptq[b], "e2e_sig", "e2e_err")
                layer_res["by_cal_bucket"][b] = {
                    "n_experts": len(buckets_plain[b]),
                    "plain_w1_db": agg_sqnr(buckets_plain[b], "w1_sig", "w1_err"),
                    "gptq_w1_db": agg_sqnr(buckets_gptq[b], "w1_sig", "w1_err"),
                    "plain_w2_db": agg_sqnr(buckets_plain[b], "w2_sig", "w2_err"),
                    "gptq_w2_db": agg_sqnr(buckets_gptq[b], "w2_sig", "w2_err"),
                    "plain_e2e_db": pe,
                    "gptq_e2e_db": ge,
                    "gain_e2e_db": round(ge - pe, 3),
                }
        report["layers"][str(fi)] = layer_res
        print(f"[layer {fi:02d}] overall: {layer_res['overall']}", flush=True)
        for b, bv in layer_res["by_cal_bucket"].items():
            print(f"    {b:10s} (n={bv['n_experts']:3d}): w1 {bv['plain_w1_db']}->{bv['gptq_w1_db']} | w2 {bv['plain_w2_db']}->{bv['gptq_w2_db']} | e2e {bv['plain_e2e_db']}->{bv['gptq_e2e_db']} ({bv['gain_e2e_db']:+.2f} dB)", flush=True)

    # PART 2: Regularization sweep (shrinkage toward H_layer + damping) on 32 stratified experts x 3 layers
    print("\n=== PART 2: Regularization Sweep (Shrinkage toward H_layer + Damping) on Held-Out eval_set_v2 ===", flush=True)
    configs = [
        ("plain_minmse", None, None),
        ("gptq_d0.01_a0.0", 0.01, 0.0),
        ("gptq_d0.05_a0.0", 0.05, 0.0),
        ("gptq_d0.20_a0.0", 0.20, 0.0),
        ("gptq_d0.01_a0.10", 0.01, 0.10),
        ("gptq_d0.01_a0.25", 0.01, 0.25),
        ("gptq_d0.01_a0.50", 0.01, 0.50),
        ("gptq_d0.01_a1.00_layerH", 0.01, 1.00),
        ("gptq_d0.05_a0.25", 0.05, 0.25),
        ("gptq_d0.05_adapt_k512", 0.05, "adapt_512"),
    ]
    agg_cfg = {name: [] for name, _, _ in configs}
    for fi in LAYERS:
        cal = torch.load(CAL_ACTS_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
        ev = torch.load(EVAL_ACTS_DIR / f"layer_{fi:02d}.pt", map_location="cpu", weights_only=False)
        cal_z = cal["z_bf16"]; cal_c = cal["expert_counts"]
        ev_z = ev["z_bf16"]; ev_c = ev["expert_counts"]
        cal_stok, cal_off = build_inv_index(cal["topk_ids"], cal_c)
        ev_stok, ev_off = build_inv_index(ev["topk_ids"], ev_c)

        # Layer-pooled Hessian H_layer for w1 (all 131K tokens!)
        Xf = cal_z.float()
        H_layer = (Xf.T @ Xf).double()
        tr_layer = float(torch.trace(H_layer).item())

        # Pick 24 active experts stratified across cal_counts (low/med/high)
        cands = [e for e in range(512) if int(ev_c[e].item()) >= 20 and int(cal_c[e].item()) >= 64]
        cands.sort(key=lambda e: int(cal_c[e].item()))
        step = max(len(cands) // 24, 1)
        sample_e = cands[::step][:24]

        for e in sample_e:
            c_e = int(cal_c[e].item())
            X_cal = cal_z[cal_stok[cal_off[e] : cal_off[e + 1]]].float()
            X_ev = ev_z[ev_stok[ev_off[e] : ev_off[e + 1]]].float()
            H1_e = (X_cal.T @ X_cal).double()
            tr_e = float(torch.trace(H1_e).item())
            p = f"layers.{fi}.experts.{e}"
            w1_ex = decode_mxfp4(store.get(f"{p}.w1.weight"), store.get(f"{p}.w1.weight_scale"))
            w2_ex = decode_mxfp4(store.get(f"{p}.w2.weight"), store.get(f"{p}.w2.weight_scale"))

            for cname, damp, alpha in configs:
                if damp is None:
                    w1_q = quantize_bfp4_b(w1_ex, block_dim=0, min_mse=True)
                    w2_q = quantize_bfp4_b(w2_ex, block_dim=0, min_mse=True)
                else:
                    a = (512.0 / (c_e + 512.0)) if alpha == "adapt_512" else float(alpha)
                    H1 = (1.0 - a) * H1_e + a * (tr_e / max(tr_layer, 1e-12)) * H_layer
                    w1_q, _ = gptq_gsq_bfp(w1_ex, H1, mantissa_bits=3, damp_frac=damp, min_mse=True, gsq_sweeps=0)
                    h_act = clamped_relu2(X_cal @ w1_q.T, clamp_scale=16.0)
                    w2_shards = []
                    for s in range(4):
                        hs = h_act[:, s * 1024 : (s + 1) * 1024]
                        H2s = (hs.T @ hs).double()
                        w2s_q, _ = gptq_gsq_bfp(w2_ex[:, s * 1024 : (s + 1) * 1024], H2s, mantissa_bits=3, damp_frac=damp, min_mse=True, gsq_sweeps=0)
                        w2_shards.append(w2s_q)
                    w2_q = torch.cat(w2_shards, dim=1)
                agg_cfg[cname].append(eval_expert_pair(X_ev, w1_ex, w2_ex, w1_q, w2_q))

    for cname, _, _ in configs:
        lst = agg_cfg[cname]
        row = {
            "w1_db": agg_sqnr(lst, "w1_sig", "w1_err"),
            "w2_db": agg_sqnr(lst, "w2_sig", "w2_err"),
            "e2e_db": agg_sqnr(lst, "e2e_sig", "e2e_err"),
        }
        report["regularization_sweep"][cname] = row
        print(f"  {cname:24s}: w1={row['w1_db']:.3f} dB | w2={row['w2_db']:.3f} dB | e2e={row['e2e_db']:.3f} dB", flush=True)

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
