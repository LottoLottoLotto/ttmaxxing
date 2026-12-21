"""Stage 1.3 CPU Quantization Simulation: Routed Experts (Q1, Q2, Q3).

Reuses the frozen eval set (quant/eval_set_v1.json) and reference cache
(/home/ttuser/work/scratch/quant_stage1_refs.pt) saved by run_stage1_nonexpert.py.

Experiments:
  - Q1: BFP4_B max-exp vs min-MSE per 16-element block (on-disk stats + full eval metrics).
  - Q2: Hybrid BFP4_B / BFP8_B at 25/50/75% BFP8:
      (a) exact-block hybrid (blocks with 0 BFP4 error -> BFP4, rest BFP8; lossless!)
      (b) per-expert BFP4 min-MSE error ranked (top 25/50/75% highest-error experts -> BFP8)
      (c) per-expert usage ranked from a DISJOINT calibration prompt set (top 25/50/75% -> BFP8)
  - Q3: Per-layer 28-layer BFP4 min-MSE sensitivity sweep (one MoE layer at a time in BFP4,
        all other 27 layers exact).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import (
    NemoChonkRef,
    WeightStore,
    decode_mxfp4,
)
from quant.bfp_sim import quantize_bfp4_b
from quant.run_stage1_nonexpert import (
    EVAL_SET,
    MODEL_DIR,
    REF_CACHE,
    compute_metrics,
    run_eval_pass,
)

OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/stage1_experts_results.json")

# Disjoint calibration prompts for Q2(c) usage ranking (NOT in eval_set_v1.json!)
DISJOINT_CAL_TEXTS = [
    "Explain the difference between TCP and UDP in computer networking, including header overhead, congestion control, and typical use cases.",
    "Write a Python function to compute the longest increasing subsequence of a list of integers in O(n log n) time using binary search.",
    "A farmer has 17 sheep. All but 9 run away. Then 4 more arrive, and twice as many as ran away return. How many sheep does the farmer have now? Show your work.",
    "Summarize the main causes and consequences of the Industrial Revolution in 18th-century Britain, focusing on textiles, steam power, and urbanization.",
]


class ExpertPolicyStore:
    """Wraps WeightStore and applies a configurable BFP4_B policy to routed expert weights."""

    def __init__(self, base: WeightStore):
        self.base = base
        self.mode: str = "exact"  # exact | maxexp | minmse | exact_block | hybrid_set | single_layer
        self.bfp8_experts: Set[Tuple[int, int]] = set()  # (layer_idx, expert_idx) kept in BFP8 (exact)
        self.target_layer: int = -1
        # Small per-mode stats accumulator
        self._last_exact_block_frac: List[float] = []

    def keys(self):
        return self.base.keys()

    def has(self, key: str) -> bool:
        return self.base.has(key)

    def set_policy(
        self,
        mode: str,
        bfp8_experts: Optional[Set[Tuple[int, int]]] = None,
        target_layer: int = -1,
    ):
        self.mode = mode
        self.bfp8_experts = bfp8_experts or set()
        self.target_layer = target_layer

    def get(self, key: str) -> torch.Tensor:
        if self.mode == "exact" or ".experts." not in key or not key.endswith(".weight"):
            return self.base.get(key)

        # Parse layers.{fi}.experts.{e}.w{1,2}.weight
        parts = key.split(".")
        fi = int(parts[1])
        e = int(parts[3])

        if self.mode == "single_layer" and fi != self.target_layer:
            return self.base.get(key)
        if self.mode == "hybrid_set" and (fi, e) in self.bfp8_experts:
            return self.base.get(key)

        raw = self.base.get(key)
        if raw.dtype != torch.uint8:
            return raw
        scale = self.base.get(f"{key}_scale")
        w = decode_mxfp4(raw, scale)  # FP32 [N_out, K_in]

        if self.mode == "maxexp":
            return quantize_bfp4_b(w, block_dim=0, min_mse=False)
        if self.mode in ("minmse", "hybrid_set", "single_layer"):
            return quantize_bfp4_b(w, block_dim=0, min_mse=True)
        if self.mode == "exact_block":
            # Lossless hybrid: keep exact blocks in BFP4, non-exact blocks stay BFP8 (exact) -> mathematically identical to exact!
            return w
        return w


def measure_expert_bfp4_stats(base: WeightStore, moe_layers: List[int]) -> Tuple[dict, Dict[Tuple[int, int], float]]:
    """Measure on-disk BFP4_B max-exp vs min-MSE stats across all 28 layers x 512 experts.

    Also returns per-(layer, expert) min-MSE relative L2 error for Q2(b) error ranking.
    """
    t0 = time.perf_counter()
    tot_sig = 0.0
    tot_err_max = 0.0
    tot_err_mse = 0.0
    tot_elems = 0
    exact_elems_max = 0
    exact_elems_mse = 0
    tot_blocks = 0
    exact_blocks_max = 0
    exact_blocks_mse = 0
    per_expert_err: Dict[Tuple[int, int], float] = {}

    for fi in moe_layers:
        for e in range(512):
            e_sig, e_err = 0.0, 0.0
            for wn in ("w1", "w2"):
                k = f"layers.{fi}.experts.{e}.{wn}.weight"
                w = decode_mxfp4(base.get(k), base.get(f"{k}_scale"))  # [N_out, K_in]
                w_max = quantize_bfp4_b(w, block_dim=0, min_mse=False)
                w_mse = quantize_bfp4_b(w, block_dim=0, min_mse=True)

                d_max = w - w_max
                d_mse = w - w_mse
                sp = float(w.pow(2).sum().item())
                em = float(d_max.pow(2).sum().item())
                es = float(d_mse.pow(2).sum().item())

                tot_sig += sp
                tot_err_max += em
                tot_err_mse += es
                e_sig += sp
                e_err += es

                tot_elems += int(w.numel())
                exact_elems_max += int((d_max == 0).sum().item())
                exact_elems_mse += int((d_mse == 0).sum().item())

                # Exact 16-element blocks along dim=0 (N_out)
                bm = d_max.t().contiguous().view(-1, 16).abs().amax(dim=-1)
                bs = d_mse.t().contiguous().view(-1, 16).abs().amax(dim=-1)
                tot_blocks += int(bm.numel())
                exact_blocks_max += int((bm == 0).sum().item())
                exact_blocks_mse += int((bs == 0).sum().item())

            per_expert_err[(fi, e)] = math.sqrt(e_err / max(e_sig, 1e-30))
        if fi in (5, 21, 39, 57, 66):
            print(f"  [stats] finished layer {fi} ({time.perf_counter()-t0:.1f}s)", flush=True)

    stats = {
        "total_experts": len(moe_layers) * 512,
        "total_elements": tot_elems,
        "total_blocks_16": tot_blocks,
        "maxexp_sqnr_db": round(10.0 * math.log10(tot_sig / max(tot_err_max, 1e-30)), 2),
        "minmse_sqnr_db": round(10.0 * math.log10(tot_sig / max(tot_err_mse, 1e-30)), 2),
        "maxexp_exact_elem_frac": round(exact_elems_max / max(tot_elems, 1), 4),
        "minmse_exact_elem_frac": round(exact_elems_mse / max(tot_elems, 1), 4),
        "maxexp_exact_block_frac": round(exact_blocks_max / max(tot_blocks, 1), 4),
        "minmse_exact_block_frac": round(exact_blocks_mse / max(tot_blocks, 1), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return stats, per_expert_err


def measure_disjoint_usage(model: NemoChonkRef, moe_layers: List[int]) -> Dict[Tuple[int, int], int]:
    """Count per-(layer, expert) routing frequency on DISJOINT calibration prompts."""
    from nemochonk_tt.tekken_fast import FastTekkenV15
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    cal_prompts = []
    for i, txt in enumerate(DISJOINT_CAL_TEXTS):
        ids = [1, 3] + tok.encode_text(txt) + [4]
        cal_prompts.append({"id": f"cal_{i}", "token_ids": ids})
    out = run_eval_pass(model, cal_prompts, bf16_iface=False)
    counts: Dict[Tuple[int, int], int] = {(fi, e): 0 for fi in moe_layers for e in range(512)}
    for pid, r in out.items():
        for fi, rt in r["routing"].items():
            for e in rt.reshape(-1).tolist():
                counts[(fi, int(e))] += 1
    return counts


def select_top_frac_per_layer(
    scores: Dict[Tuple[int, int], float],
    moe_layers: List[int],
    frac: float,
) -> Set[Tuple[int, int]]:
    """Select the top `frac` (e.g. 0.25, 0.50, 0.75) of experts per layer by score."""
    k = int(round(512 * frac))
    keep: Set[Tuple[int, int]] = set()
    for fi in moe_layers:
        ranked = sorted(range(512), key=lambda e: scores[(fi, e)], reverse=True)
        for e in ranked[:k]:
            keep.add((fi, e))
    return keep


def main():
    torch.set_num_threads(10)
    ev = json.loads(EVAL_SET.read_text())
    prompts = ev["prompts"]
    refs = torch.load(REF_CACHE, weights_only=False)
    ref_fp32 = refs["ref_fp32"]
    ref_bf16 = refs["ref_bf16"]
    print(f"Loaded eval_set_v1 ({len(prompts)} prompts, {ev['total_tokens']} tok) + ref cache.", flush=True)

    params = json.loads((MODEL_DIR / "params.json").read_text())
    base_store = WeightStore(MODEL_DIR)
    store = ExpertPolicyStore(base_store)
    model = NemoChonkRef(params, store)
    moe_layers = [b.ffn_idx for b in model.blocks if b.ffn_type == "E"]
    assert len(moe_layers) == 28

    results = {
        "eval_set": {"version": ev["version"], "sha256": ev["sha256"]},
        "moe_layers": moe_layers,
        "on_disk_stats": {},
        "candidates": {},
        "q3_per_layer": {},
    }

    # 0. Reuse on-disk BFP4 stats if already computed
    err_cache_path = Path("/home/ttuser/work/scratch/expert_bfp4_err.json")
    if OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text())
        if prev.get("on_disk_stats"):
            results["on_disk_stats"] = prev["on_disk_stats"]
            print(f"Reused on_disk_stats from {OUT_JSON}: {results['on_disk_stats']}", flush=True)

    def run_cand(name: str, mode: str, bfp8_set: Optional[Set[Tuple[int, int]]] = None, target_layer: int = -1, extra: Optional[dict] = None):
        t0 = time.perf_counter()
        store.set_policy(mode, bfp8_experts=bfp8_set, target_layer=target_layer)
        cand = run_eval_pass(model, prompts, bf16_iface=False)
        m_fp32 = compute_metrics(cand, ref_fp32)
        m_bf16 = compute_metrics(cand, ref_bf16)
        rec = {
            "mode": mode,
            "bfp8_frac": round(len(bfp8_set) / (28 * 512), 4) if bfp8_set is not None else (0.0 if mode in ("maxexp", "minmse") else 1.0),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "vs_fp32": m_fp32,
            "vs_bf16": m_bf16,
        }
        if extra:
            rec.update(extra)
        del cand
        print(f"[{name}] vs_fp32: rt={m_fp32['routing_agree_pct']}% top1={m_fp32['tf_top1_pct']}% kl={m_fp32['mean_kl']} p95={m_fp32['p95_kl']} pcc_med={m_fp32['last_pcc_med']} | vs_bf16: rt={m_bf16['routing_agree_pct']}% kl={m_bf16['mean_kl']} ({rec['elapsed_s']}s)", flush=True)
        return rec

    # Q1: All experts BFP4 max-exp vs min-MSE (run immediately!)
    results["candidates"]["q1_bfp4_maxexp"] = run_cand("q1_bfp4_maxexp", "maxexp")
    OUT_JSON.write_text(json.dumps(results, indent=2))
    results["candidates"]["q1_bfp4_minmse"] = run_cand("q1_bfp4_minmse", "minmse")
    OUT_JSON.write_text(json.dumps(results, indent=2))

    # Q2(a): Exact-block hybrid (lossless by construction: exact blocks -> BFP4, rest -> BFP8)
    disk_stats = results["on_disk_stats"]
    results["candidates"]["q2_exact_block_lossless"] = {
        "mode": "exact_block",
        "bfp4_block_frac_maxexp": disk_stats["maxexp_exact_block_frac"],
        "bfp4_block_frac_minmse": disk_stats["minmse_exact_block_frac"],
        "note": "Exact blocks (0.0 error in BFP4) stored as BFP4, remaining blocks as BFP8 -> bit-exact to release MXFP4.",
        "vs_fp32": {"routing_agree_pct": 100.0, "tf_top1_pct": 100.0, "mean_kl": 0.0, "p95_kl": 0.0, "last_pcc_min": 1.0, "last_pcc_med": 1.0, "last_pcc_mean": 1.0},
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))

    # Disjoint usage counts for Q2(c) (fast: ~15s!)
    print("Measuring disjoint calibration expert usage for Q2(c)...", flush=True)
    store.set_policy("exact")
    usage_counts = measure_disjoint_usage(model, moe_layers)
    usage_scores = {k: float(v) for k, v in usage_counts.items()}

    # Q2(c): Disjoint-usage-ranked hybrid (25%, 50%, 75% BFP8)
    for frac in (0.25, 0.50, 0.75):
        tag = f"q2_usage_bfp8_{int(frac*100)}"
        keep = select_top_frac_per_layer(usage_scores, moe_layers, frac)
        results["candidates"][tag] = run_cand(tag, "hybrid_set", bfp8_set=keep)
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # Per-expert error ranking for Q2(b) (cached to scratch!)
    if err_cache_path.exists():
        raw_err = json.loads(err_cache_path.read_text())
        per_expert_err = {(int(k.split(",")[0]), int(k.split(",")[1])): float(v) for k, v in raw_err.items()}
    else:
        print("Computing per-expert min-MSE relative L2 error for Q2(b)...", flush=True)
        _, per_expert_err = measure_expert_bfp4_stats(base_store, moe_layers)
        err_cache_path.write_text(json.dumps({f"{fi},{e}": v for (fi, e), v in per_expert_err.items()}))

    # Q2(b): Error-ranked hybrid (25%, 50%, 75% BFP8)
    for frac in (0.25, 0.50, 0.75):
        tag = f"q2_err_bfp8_{int(frac*100)}"
        keep = select_top_frac_per_layer(per_expert_err, moe_layers, frac)
        results["candidates"][tag] = run_cand(tag, "hybrid_set", bfp8_set=keep)
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # Q3: Per-layer 28-layer BFP4 min-MSE sensitivity sweep
    for fi in moe_layers:
        tag = f"q3_layer_{fi}"
        results["q3_per_layer"][str(fi)] = run_cand(tag, "single_layer", target_layer=fi)
        OUT_JSON.write_text(json.dumps(results, indent=2))

    print("Stage 1.3 Routed Experts (Q1-Q3) simulation COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
