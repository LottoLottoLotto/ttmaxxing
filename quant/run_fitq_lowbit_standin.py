#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Rotated Gaussian-clipped stand-in probe adapted from Morrowmake/fitq
# (Apache-2.0, fitq/budget/probe_math.py:75-120, fitq/budget/rules.py:18-27).
"""CPU stand-in experiment for low-bit experts (t2 / t2.5 / t3 / t4) on NemoChonk.

Prices 2–4 bit rotated experts on CPU BEFORE writing any Blackhole reader kernel:
  - Emulates each FITQ code width via block Randomized Hadamard Transform (RHT) + per-row FP16 scale
    + Gaussian-clipped scalar quantizer whose realized rel-MSE matches FITQ's ladder:
      * t2:   rel_mse ~ 0.0680 (qmax=2.0, clip_sigma=2.05)
      * t2p5: rel_mse ~ 0.0352 (qmax=4.0, clip_sigma=2.55)
      * t3:   rel_mse ~ 0.0191 (qmax=6.0, clip_sigma=2.88)
      * t4:   rel_mse ~ 0.00452 (qmax=15.0, clip_sigma=3.55)
  - Also records realized rel-MSE of our BFP4_B min-MSE re-grid in the exact same units (~0.0078).
  - Evaluates on frozen eval_set_v1 (14 prompts, 1,568 tokens) against ref_fp32 and ref_bf16_iface
    (96.9% routing / 89.9% top-1 yardstick), reporting paired bootstrap 95% CI on KL delta vs yardstick,
    Wilcoxon, per-domain breakdown, high-confidence flips (p>=0.90), and explicit Pass/Kill verdict.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore, decode_mxfp4
from quant.bfp_sim import quantize_bfp4_b
from quant.run_stage1_nonexpert import EVAL_SET, MODEL_DIR, REF_CACHE, compute_metrics, run_eval_pass
from ttmx.core.eval_stats import DocEvalRow, compare_paired_reports

OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/fitq_lowbit_standin_results.json")

# FITQ ladder (fitq/budget/probe_math.py:75-80 + tuned t2_eq for rel_mse ~ 0.068)
STANDIN_SPECS: Dict[str, Tuple[float, float, float]] = {
    "t4_eq": (15.0, 3.55, 0.00452),
    "t3_eq": (6.0, 2.88, 0.01910),
    "t2p5_eq": (4.0, 2.55, 0.03520),
    "t2_eq": (3.0, 2.65, 0.06800),
}


def _fwht_last(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (must be power of 2)."""
    n = x.shape[-1]
    h = x
    step = 1
    while step < n:
        h = h.view(*x.shape[:-1], n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    return h.view_as(x) * (1.0 / math.sqrt(float(n)))


def _rht_block_apply(x: torch.Tensor, block: int, signs: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    y = x * signs
    y = y.view(*orig_shape[:-1], orig_shape[-1] // block, block)
    y = _fwht_last(y)
    return y.view(orig_shape)


def _rht_block_inv(x: torch.Tensor, block: int, signs: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    y = x.view(*orig_shape[:-1], orig_shape[-1] // block, block)
    y = _fwht_last(y)
    return y.view(orig_shape) * signs


_SIGN_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}


def _get_signs(dim: int, seed: int) -> torch.Tensor:
    k = (dim, seed)
    if k not in _SIGN_CACHE:
        g = torch.Generator().manual_seed(seed)
        _SIGN_CACHE[k] = (torch.randint(0, 2, (dim,), generator=g, dtype=torch.int8) * 2 - 1).float()
    return _SIGN_CACHE[k]


def rotated_standin_quant(W: torch.Tensor, qmax: float, clip_sigma: float, seed: int) -> Tuple[torch.Tensor, float]:
    """FITQ rotated Gaussian-clipped stand-in: R_out(W R_in^T) -> per-row fp16 scale -> scalar quant -> unrotate."""
    N, K = W.shape
    # Largest power-of-2 block dividing dim (768 -> 256; 4096 -> 4096; out capped at 128 per FORMAT.md:892)
    b_in = min(K & -K, 1024)
    b_out = min(N & -N, 128)
    s_in = _get_signs(K, seed)
    s_out = _get_signs(N, seed + 17)

    Wr = _rht_block_apply(W, b_in, s_in)
    Wr = _rht_block_apply(Wr.T, b_out, s_out).T

    row_std = Wr.std(dim=-1, unbiased=False, keepdim=True)
    row_amax = Wr.abs().amax(dim=-1, keepdim=True)
    clip_val = torch.where(row_std > 1e-12, float(clip_sigma) * row_std, row_amax)
    scale = (clip_val / float(qmax)).half().float().clamp_min(1e-30)
    Wq_r = torch.round(Wr / scale).clamp_(-qmax, qmax) * scale

    Wq = _rht_block_inv(Wq_r.T, b_out, s_out).T
    Wq = _rht_block_inv(Wq, b_in, s_in)

    sig = float(W.pow(2).sum().item())
    err = float((W - Wq).pow(2).sum().item())
    rel_mse = err / max(sig, 1e-30)
    return Wq, rel_mse


def build_doc_rows(prompts: List[dict], res_ref: dict, res_cand: dict) -> List[DocEvalRow]:
    rows: List[DocEvalRow] = []
    for i, pr in enumerate(prompts):
        pid = pr["id"]
        lg_r = res_ref[pid]["logits"].float()
        lg_c = res_cand[pid]["logits"].float()
        p_r = F.softmax(lg_r, dim=-1)
        log_p_r = F.log_softmax(lg_r, dim=-1)
        log_p_c = F.log_softmax(lg_c, dim=-1)
        kl = (p_r * (log_p_r - log_p_c)).sum(dim=-1)
        t1_r = lg_r.argmax(dim=-1)
        t1_c = lg_c.argmax(dim=-1)
        max_p = p_r.max(dim=-1).values
        hc_mask = max_p >= 0.90
        hc_pos = int(hc_mask.sum().item())
        hc_flips = int((hc_mask & (t1_r != t1_c)).sum().item())
        rows.append(
            DocEvalRow(
                doc_id=pid,
                domain=pr.get("category", pr.get("domain", "general")),
                n_tokens=int(lg_r.shape[0]),
                mean_kl=float(kl.mean().item()),
                top1_agree=float((t1_r == t1_c).float().mean().item()),
                high_conf_positions=hc_pos,
                high_conf_flips=hc_flips,
            )
        )
    return rows


class StandinExpertStore:
    """Wraps WeightStore and applies FITQ rotated stand-in quantization to routed experts."""

    def __init__(self, base: WeightStore, qmax: float, clip_sigma: float) -> None:
        self.base = base
        self.qmax = float(qmax)
        self.clip_sigma = float(clip_sigma)

    def keys(self):
        return self.base.keys()

    def has(self, key: str) -> bool:
        return self.base.has(key)

    def get(self, key: str) -> torch.Tensor:
        if ".experts." not in key or not key.endswith(".weight"):
            return self.base.get(key)
        raw = self.base.get(key)
        if raw.dtype != torch.uint8:
            return raw
        scale = self.base.get(f"{key}_scale")
        w = decode_mxfp4(raw, scale)
        seed = abs(hash(key)) % (1 << 30)
        wq, _ = rotated_standin_quant(w, self.qmax, self.clip_sigma, seed=seed)
        return wq


def main() -> int:
    torch.set_num_threads(8)
    eval_data = json.loads(EVAL_SET.read_text())
    prompts = eval_data["prompts"]
    refs = torch.load(REF_CACHE, map_location="cpu", weights_only=False)
    ref_fp32 = refs["ref_fp32"]
    ref_bf16 = refs["ref_bf16"]
    base_rows_bf16 = build_doc_rows(prompts, ref_fp32, ref_bf16)

    # First measure realized rel-MSE of BFP4_B min-MSE vs t4/t3/t2.5/t2 on a 3-layer 16-expert calibration sample
    store = WeightStore(MODEL_DIR)
    mse_cal: Dict[str, List[float]] = {"bfp4_minmse": [], **{k: [] for k in STANDIN_SPECS}}
    for fi in (5, 34, 66):
        for e in range(0, 512, 32):
            p = f"layers.{fi}.experts.{e}"
            for mat in ("w1", "w2"):
                W = decode_mxfp4(store.get(f"{p}.{mat}.weight"), store.get(f"{p}.{mat}.weight_scale"))
                Wb = quantize_bfp4_b(W, block_dim=0, min_mse=True)
                mse_cal["bfp4_minmse"].append(float((W - Wb).pow(2).sum().item() / max(float(W.pow(2).sum().item()), 1e-30)))
                for name, (qm, cs, _tgt) in STANDIN_SPECS.items():
                    _, rm = rotated_standin_quant(W, qm, cs, seed=fi * 1000 + e * 2 + (0 if mat == "w1" else 1))
                    mse_cal[name].append(rm)
    realized_mse = {k: round(sum(v) / len(v), 5) for k, v in mse_cal.items()}
    print(f"Realized rel-MSE on NemoChonk experts (96 matrices): {realized_mse}", flush=True)

    # Evaluate each stand-in arm on eval_set_v1 (14 prompts, 1,568 tokens); run t3_eq first (kill gate!)
    # and write incremental JSON after each arm so partial progress is never lost.
    arms_out: Dict[str, dict] = {}
    params = json.loads((MODEL_DIR / "params.json").read_text())
    base_model = NemoChonkRef(params, store)
    for arm_name in ("t3_eq", "t2p5_eq", "t2_eq", "t4_eq"):
        qm, cs, target_mse = STANDIN_SPECS[arm_name]
        t0 = time.perf_counter()
        base_model.store = StandinExpertStore(store, qmax=qm, clip_sigma=cs)
        res = run_eval_pass(base_model, prompts, bf16_iface=False)
        elapsed = round(time.perf_counter() - t0, 1)
        m_fp32 = compute_metrics(res, ref_fp32)
        m_bf16 = compute_metrics(res, ref_bf16)
        cand_rows = build_doc_rows(prompts, ref_fp32, res)
        paired = compare_paired_reports(base_rows_bf16, cand_rows, n_boot=2000, seed=42)
        arms_out[arm_name] = {
            "target_rel_mse": target_mse,
            "realized_rel_mse": realized_mse[arm_name],
            "elapsed_s": elapsed,
            "vs_ref_fp32": m_fp32,
            "vs_ref_bf16_iface": m_bf16,
            "paired_vs_bf16_yardstick": paired,
        }
        print(
            f"[{arm_name:7s}] mse={realized_mse[arm_name]:.5f} (tgt {target_mse:.5f}) | "
            f"vs_fp32: route={m_fp32['routing_agree_pct']:.2f}% top1={m_fp32['tf_top1_pct']:.2f}% kl={m_fp32['mean_kl']:.4f} | "
            f"dKL_vs_yardstick={paired['macro_kl_delta']:+.4f} CI95={paired['macro_kl_ci95']} hc_flips={paired['high_conf_flips']}/{paired['high_conf_positions']} ({elapsed}s)",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps({"realized_rel_mse": realized_mse, "arms": arms_out}, indent=2))

    # Pass / Kill criteria from engine_fitq.md §5
    t3_route = arms_out["t3_eq"]["vs_ref_fp32"]["routing_agree_pct"]
    t2p5_route = arms_out["t2p5_eq"]["vs_ref_fp32"]["routing_agree_pct"]
    t2p5_top1 = arms_out["t2p5_eq"]["vs_ref_fp32"]["tf_top1_pct"]
    t2_route = arms_out["t2_eq"]["vs_ref_fp32"]["routing_agree_pct"]
    t2_top1 = arms_out["t2_eq"]["vs_ref_fp32"]["tf_top1_pct"]
    pass_lowbit = (t2p5_route >= 95.4 and t2p5_top1 >= 88.4) or (t2_route >= 95.4 and t2_top1 >= 88.4)
    kill_lowbit = (t3_route <= 91.4)  # does not clearly beat BFP4's 90.4% routing

    out = {
        "eval_set": str(EVAL_SET),
        "n_prompts": len(prompts),
        "yardstick_bf16_iface": compute_metrics(ref_bf16, ref_fp32),
        "bfp4_minmse_reference_rel_mse": realized_mse["bfp4_minmse"],
        "bfp4_minmse_stage1_reference": {"routing_pct": 90.44, "top1_pct": 80.6, "mean_kl": 0.65},
        "realized_rel_mse": realized_mse,
        "arms": arms_out,
        "verdict": {
            "pass_le_2p5_bpw": pass_lowbit,
            "kill_t3_vs_bfp4": kill_lowbit,
            "decision": "PASS" if pass_lowbit else ("KILL_2_3_BIT" if kill_lowbit else "BORDERLINE_NEEDS_LDLQ"),
        },
        "caveat": (
            "Rotated stand-in matches per-code rel-MSE without LDLQ/Hessian error feedback (conservative estimate "
            "of full FITQ quality) and says nothing about Blackhole reader-core decode throughput."
        ),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n=== FITQ LOW-BIT STAND-IN VERDICT: {out['verdict']} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
