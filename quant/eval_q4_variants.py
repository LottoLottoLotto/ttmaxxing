#!/usr/bin/env python3
"""Evaluate Q4 GPTQ+GSQ compensated weights on held-out eval_set_v1 vs ref_fp32 and ref_bf16_iface."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore, decode_mxfp4
from quant.bfp_sim import classify_nonexpert_key, quantize_bfp8_b
from quant.run_stage1_nonexpert import (
    EVAL_SET,
    MODEL_DIR,
    REF_CACHE,
    OverlayStore,
    compute_metrics,
    run_eval_pass,
)

NONEXPERT_Q_PATH = Path("/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt")
EXPERTS_Q_DIR = Path("/home/ttuser/work/scratch/q4_experts_bfp4")
OUT_NONEXPERT = Path("/home/ttuser/work/nemochonk/quant/q4_nonexpert_eval_v1.json")
OUT_EXPERTS = Path("/home/ttuser/work/nemochonk/quant/q4_experts_eval_v1.json")


class Q4ExpertStore:
    """WeightStore wrapper returning Q4-solved BFP4_B weights for routed experts,
    with optional top-`exact_bfp8_top_frac` most-used experts per layer kept in exact BFP8 (base MXFP4).
    Uses a 2-layer LRU cache to keep host RAM < 15 GiB.
    """

    def __init__(
        self,
        base: WeightStore,
        q_dir: Path,
        exact_bfp8_top_frac: float = 0.0,
        w1_exact: bool = False,
        w2_exact: bool = False,
    ):
        self.base = base
        self.q_dir = q_dir
        self.exact_bfp8_top_frac = float(exact_bfp8_top_frac)
        self.w1_exact = bool(w1_exact)
        self.w2_exact = bool(w2_exact)
        self._layers: Dict[int, dict] = {}
        self._order: list[int] = []
        self._keep_exact: Dict[int, set[int]] = {}

    def _get_layer(self, fi: int) -> dict:
        if fi not in self._layers:
            p = self.q_dir / f"layer_{fi:02d}.pt"
            ld = torch.load(p, map_location="cpu", weights_only=False)
            self._layers[fi] = ld
            self._order.append(fi)
            if len(self._order) > 2:
                evict = self._order.pop(0)
                self._layers.pop(evict, None)
            if fi not in self._keep_exact:
                k_keep = int(round(512 * self.exact_bfp8_top_frac))
                if k_keep > 0:
                    top_idx = torch.topk(ld["counts"].long(), k_keep).indices.tolist()
                    self._keep_exact[fi] = set(top_idx)
                else:
                    self._keep_exact[fi] = set()
        return self._layers[fi]

    def has(self, name: str) -> bool:
        return self.base.has(name)

    def keys(self):
        return self.base.keys()

    def get(self, name: str) -> torch.Tensor:
        if ".experts." in name and name.endswith(".weight"):
            parts = name.split(".")
            fi = int(parts[1])
            e = int(parts[3])
            which = parts[4]  # w1 or w2
            ld = self._get_layer(fi)
            if e in self._keep_exact[fi]:
                raw = self.base.get(name)
                return decode_mxfp4(raw, self.base.get(name + "_scale")) if raw.dtype == torch.uint8 else raw.float()
            if which == "w1":
                if self.w1_exact:
                    raw = self.base.get(name)
                    return decode_mxfp4(raw, self.base.get(name + "_scale")) if raw.dtype == torch.uint8 else raw.float()
                return ld["w1_q"][e].float()
            if self.w2_exact:
                raw = self.base.get(name)
                return decode_mxfp4(raw, self.base.get(name + "_scale")) if raw.dtype == torch.uint8 else raw.float()
            return ld["w2_q"][e].float()
        return self.base.get(name)


def eval_nonexpert():
    with open(EVAL_SET) as f:
        prompts = json.load(f)["prompts"]
    with open(MODEL_DIR / "params.json") as f:
        params = json.load(f)
    gdp_layers = {i for i, ch in enumerate(params["hybrid"]["pattern"]) if ch == "M"}

    cache = torch.load(REF_CACHE, map_location="cpu", weights_only=False)
    ref_fp32 = cache["ref_fp32"]
    ref_bf16 = cache["ref_bf16"]
    base = WeightStore(MODEL_DIR)

    qdata = torch.load(NONEXPERT_Q_PATH, map_location="cpu", weights_only=False)
    q_weights = qdata["weights"]

    # Build plain BFP8 overlay for all other non-expert classes
    all_classes = {"lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn", "dsa_proj", "latent_proj", "gdp_wo", "router_gate"}
    results = {
        "eval_set": str(EVAL_SET),
        "q4_nonexpert_summary": qdata["summary"],
        "q4_solve_s": qdata["solve_s"],
        "variants": {},
    }

    for vname, active_cls, use_q4 in [
        ("q4_h_all_nonexpert_bfp8", all_classes, True),
        ("q4_g_no_router_gate_bfp8", all_classes - {"router_gate"}, True),
        ("q4_only_router_gate_bfp8", {"router_gate"}, True),
        ("q4_only_gdp_wo_bfp8", {"gdp_wo"}, True),
        ("q4_only_latent_proj_bfp8", {"latent_proj"}, True),
    ]:
        t0 = time.perf_counter()
        ov: Dict[str, torch.Tensor] = {}
        for k in base.keys():
            cls = classify_nonexpert_key(k, gdp_layers=gdp_layers)
            if cls in active_cls:
                if use_q4 and k in q_weights:
                    ov[k] = q_weights[k]
                else:
                    ov[k] = quantize_bfp8_b(base.get(k).float(), block_dim=0)
        model = NemoChonkRef(params, OverlayStore(base, ov))
        cand = run_eval_pass(model, prompts, bf16_iface=False)
        m_fp32 = compute_metrics(ref_fp32, cand)
        m_bf16 = compute_metrics(ref_bf16, cand)
        dt = time.perf_counter() - t0
        results["variants"][vname] = {
            "vs_fp32": m_fp32,
            "vs_bf16_iface": m_bf16,
            "elapsed_s": round(dt, 1),
        }
        print(
            f"[{vname}] vs_fp32: rt={m_fp32['routing_agree_pct']}% top1={m_fp32['tf_top1_pct']}% "
            f"kl={m_fp32['mean_kl']} p95={m_fp32['p95_kl']} pcc_med={m_fp32['last_pcc_med']} | "
            f"vs_bf16: rt={m_bf16['routing_agree_pct']}% kl={m_bf16['mean_kl']} ({dt:.1f}s)",
            flush=True,
        )
        with open(OUT_NONEXPERT, "w") as f:
            json.dump(results, f, indent=2)


def eval_experts():
    with open(EVAL_SET) as f:
        prompts = json.load(f)["prompts"]
    with open(MODEL_DIR / "params.json") as f:
        params = json.load(f)
    cache = torch.load(REF_CACHE, map_location="cpu", weights_only=False)
    ref_fp32 = cache["ref_fp32"]
    ref_bf16 = cache["ref_bf16"]
    base = WeightStore(MODEL_DIR)

    results = {
        "eval_set": str(EVAL_SET),
        "q_dir": str(EXPERTS_Q_DIR),
        "variants": {},
    }
    for vname, keep_frac in [
        ("q4_experts_bfp4_gptq_all", 0.0),
        ("q4_experts_bfp4_gptq_usage_bfp8_25", 0.25),
        ("q4_experts_bfp4_gptq_usage_bfp8_50", 0.50),
    ]:
        t0 = time.perf_counter()
        model = NemoChonkRef(params, Q4ExpertStore(base, EXPERTS_Q_DIR, exact_bfp8_top_frac=keep_frac))
        cand = run_eval_pass(model, prompts, bf16_iface=False)
        m_fp32 = compute_metrics(ref_fp32, cand)
        m_bf16 = compute_metrics(ref_bf16, cand)
        dt = time.perf_counter() - t0
        results["variants"][vname] = {
            "exact_bfp8_top_frac": keep_frac,
            "vs_fp32": m_fp32,
            "vs_bf16_iface": m_bf16,
            "elapsed_s": round(dt, 1),
        }
        print(
            f"[{vname}] vs_fp32: rt={m_fp32['routing_agree_pct']}% top1={m_fp32['tf_top1_pct']}% "
            f"kl={m_fp32['mean_kl']} p95={m_fp32['p95_kl']} pcc_med={m_fp32['last_pcc_med']} | "
            f"vs_bf16: rt={m_bf16['routing_agree_pct']}% kl={m_bf16['mean_kl']} ({dt:.1f}s)",
            flush=True,
        )
        with open(OUT_EXPERTS, "w") as f:
            json.dump(results, f, indent=2)


def eval_experts_reg(q_dir: Path, out_path: Path):
    with open(EVAL_SET) as f:
        prompts = json.load(f)["prompts"]
    with open(MODEL_DIR / "params.json") as f:
        params = json.load(f)
    cache = torch.load(REF_CACHE, map_location="cpu", weights_only=False)
    ref_fp32 = cache["ref_fp32"]
    ref_bf16 = cache["ref_bf16"]
    base = WeightStore(MODEL_DIR)

    results = {
        "eval_set": str(EVAL_SET),
        "q_dir": str(q_dir),
        "variants": {},
    }
    specs = [
        ("A_w1_reg_bfp4_w2_exact_bfp8", 0.0, False, True),
        ("B_w1_exact_bfp8_w2_plain_bfp4", 0.0, True, False),
        ("all_w1_reg_bfp4_w2_plain_bfp4", 0.0, False, False),
        ("hybrid25_w1_reg_w2_plain", 0.25, False, False),
        ("hybrid50_w1_reg_w2_plain", 0.50, False, False),
    ]
    for vname, keep_frac, w1_ex, w2_ex in specs:
        t0 = time.perf_counter()
        model = NemoChonkRef(
            params,
            Q4ExpertStore(base, q_dir, exact_bfp8_top_frac=keep_frac, w1_exact=w1_ex, w2_exact=w2_ex),
        )
        cand = run_eval_pass(model, prompts, bf16_iface=False)
        m_fp32 = compute_metrics(ref_fp32, cand)
        m_bf16 = compute_metrics(ref_bf16, cand)
        dt = time.perf_counter() - t0
        results["variants"][vname] = {
            "exact_bfp8_top_frac": keep_frac,
            "w1_exact": w1_ex,
            "w2_exact": w2_ex,
            "vs_fp32": m_fp32,
            "vs_bf16_iface": m_bf16,
            "elapsed_s": round(dt, 1),
        }
        print(
            f"[{vname}] vs_fp32: rt={m_fp32['routing_agree_pct']}% top1={m_fp32['tf_top1_pct']}% "
            f"kl={m_fp32['mean_kl']} p95={m_fp32['p95_kl']} pcc_med={m_fp32['last_pcc_med']} | "
            f"vs_bf16: rt={m_bf16['routing_agree_pct']}% kl={m_bf16['mean_kl']} ({dt:.1f}s)",
            flush=True,
        )
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["nonexpert", "experts", "experts_reg"], required=True)
    ap.add_argument("--q-dir", type=str, default="/home/ttuser/work/scratch/q4_experts_bfp4_reg")
    ap.add_argument("--out", type=str, default="/home/ttuser/work/nemochonk/quant/q4_experts_reg_eval_v1.json")
    args = ap.parse_args()
    if args.mode == "nonexpert":
        eval_nonexpert()
    elif args.mode == "experts":
        eval_experts()
    else:
        eval_experts_reg(Path(args.q_dir), Path(args.out))


if __name__ == "__main__":
    main()
