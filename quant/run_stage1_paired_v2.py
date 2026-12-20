"""Stage 1.2c: Paired 100-Prompt / 20.4K-Token Evaluation (eval_set_v2.json).

Runs paired per-prompt comparisons of:
  - ref_fp32 (baseline)
  - ref_bf16_iface (upstream Mistral vLLM BF16-interface yardstick)
  - g_no_router_gate (dense_ffn, dsa_proj, gdp_qkvgdb, gdp_wo, latent_proj, lm_head, shared_ffn)
  - h_all_nonexpert  (+ router_gate)

Processes 100 prompts in 5 batches of 20 (~4K tokens/batch) so RAM stays low (~4 GiB)
and each MXFP4 expert is decoded only 5 times per candidate. Reports per-prompt deltas
and paired 95% bootstrap CIs vs ref_fp32, vs ref_bf16_iface, and paired (g) vs (h).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore
from quant.run_stage1_nonexpert import (
    MODEL_DIR,
    NONEXPERT_CLASSES,
    OverlayStore,
    run_eval_pass,
)

EVAL_V2 = Path("/home/ttuser/work/nemochonk/quant/eval_set_v2.json")
OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/stage1_paired_v2_results.json")


def per_prompt_metrics(cand_b: Dict[str, dict], ref_b: Dict[str, dict]) -> Dict[str, dict]:
    out = {}
    for pid, r in ref_b.items():
        c = cand_b[pid]
        hits, picks = 0, 0
        for fi, r_rt in r["routing"].items():
            c_rt = c["routing"][fi]
            for t in range(r_rt.shape[0]):
                hits += len(set(r_rt[t].tolist()) & set(c_rt[t].tolist()))
                picks += 10
        top1_h = int((c["top1"] == r["top1"]).sum().item())
        n_tok = int(r["top1"].numel())
        lp = F.log_softmax(r["logits"].float(), dim=-1)
        lq = F.log_softmax(c["logits"].float(), dim=-1)
        kl = (lp.exp() * (lp - lq)).sum(dim=-1).clamp(min=0.0)
        a, b = r["last_logits"].float(), c["last_logits"].float()
        da, db = a - a.mean(), b - b.mean()
        pcc_v = float((da * db).sum() / (da.norm() * db.norm() + 1e-12))
        out[pid] = {
            "n_tok": n_tok,
            "rt_pct": 100.0 * hits / max(picks, 1),
            "top1_pct": 100.0 * top1_h / max(n_tok, 1),
            "mean_kl": float(kl.mean().item()),
            "p95_kl": float(torch.quantile(kl.double(), 0.95).item()),
            "last_pcc": pcc_v,
        }
    return out


def paired_ci(vals_a: List[float], vals_b: List[float] | None = None, n_boot: int = 2000, seed: int = 42) -> dict:
    a = np.array(vals_a, dtype=np.float64)
    diff = a if vals_b is None else (a - np.array(vals_b, dtype=np.float64))
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    return {
        "mean": round(float(diff.mean()), 4),
        "std_err": round(float(diff.std(ddof=1) / np.sqrt(n)), 4),
        "ci95_lo": round(float(np.quantile(means, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(means, 0.975)), 4),
    }


def summarize_against(m_by_pid: Dict[str, dict], pids: List[str]) -> dict:
    return {
        "routing_agree_pct": paired_ci([m_by_pid[p]["rt_pct"] for p in pids]),
        "tf_top1_pct": paired_ci([m_by_pid[p]["top1_pct"] for p in pids]),
        "mean_kl": paired_ci([m_by_pid[p]["mean_kl"] for p in pids]),
        "last_pcc": paired_ci([m_by_pid[p]["last_pcc"] for p in pids]),
    }


def summarize_paired_delta(m1: Dict[str, dict], m2: Dict[str, dict], pids: List[str]) -> dict:
    """Paired delta (m1 - m2) per prompt with 95% CI."""
    return {
        "delta_routing_pct": paired_ci([m1[p]["rt_pct"] for p in pids], [m2[p]["rt_pct"] for p in pids]),
        "delta_top1_pct": paired_ci([m1[p]["top1_pct"] for p in pids], [m2[p]["top1_pct"] for p in pids]),
        "delta_mean_kl": paired_ci([m1[p]["mean_kl"] for p in pids], [m2[p]["mean_kl"] for p in pids]),
        "delta_last_pcc": paired_ci([m1[p]["last_pcc"] for p in pids], [m2[p]["last_pcc"] for p in pids]),
    }


def main():
    torch.set_num_threads(10)
    ev = json.loads(EVAL_V2.read_text())
    prompts = ev["prompts"]
    pids = [p["id"] for p in prompts]
    print(f"Loaded {ev['version']}: {len(prompts)} prompts, {ev['total_tokens']} tokens, sha256={ev['sha256'][:16]}...", flush=True)

    params = json.loads((MODEL_DIR / "params.json").read_text())
    base_store = WeightStore(MODEL_DIR)
    tmp_model = NemoChonkRef(params, base_store)
    gdp_layers = {b.mixer_idx for b in tmp_model.blocks if b.mixer_type == "M"}
    store = OverlayStore(base_store, gdp_layers)
    model = NemoChonkRef(params, store)

    cands_cfg = {
        "ref_bf16_iface": (set(), True),
        "f_no_gdpwo_router": (set(NONEXPERT_CLASSES) - {"gdp_wo", "router_gate"}, False),
        "g_no_router_gate": (set(NONEXPERT_CLASSES) - {"router_gate"}, False),
        "h_all_nonexpert": (set(NONEXPERT_CLASSES), False),
    }
    vs_fp32: Dict[str, Dict[str, dict]] = {k: {} for k in cands_cfg}
    vs_bf16: Dict[str, Dict[str, dict]] = {k: {} for k in cands_cfg if k != "ref_bf16_iface"}

    batch_size = 20
    t_all = time.perf_counter()
    for b_idx in range(0, len(prompts), batch_size):
        batch = prompts[b_idx : b_idx + batch_size]
        t0 = time.perf_counter()
        store.set_classes(set())
        ref_fp32_b = run_eval_pass(model, batch, bf16_iface=False)
        ref_bf16_b = run_eval_pass(model, batch, bf16_iface=True)
        vs_fp32["ref_bf16_iface"].update(per_prompt_metrics(ref_bf16_b, ref_fp32_b))

        for cname in ("f_no_gdpwo_router", "g_no_router_gate", "h_all_nonexpert"):
            cls_set, bf16_if = cands_cfg[cname]
            store.set_classes(cls_set)
            cb = run_eval_pass(model, batch, bf16_iface=bf16_if)
            vs_fp32[cname].update(per_prompt_metrics(cb, ref_fp32_b))
            vs_bf16[cname].update(per_prompt_metrics(cb, ref_bf16_b))
            del cb
        del ref_fp32_b, ref_bf16_b
        done_pids = [p["id"] for p in prompts[: b_idx + len(batch)]]
        print(
            f"[batch {b_idx//batch_size + 1}/5 ({len(done_pids)} prompts) in {time.perf_counter()-t0:.1f}s] "
            f"bf16_rt={summarize_against(vs_fp32['ref_bf16_iface'], done_pids)['routing_agree_pct']['mean']:.2f}% | "
            f"f_rt={summarize_against(vs_fp32['f_no_gdpwo_router'], done_pids)['routing_agree_pct']['mean']:.2f}% | "
            f"g_rt={summarize_against(vs_fp32['g_no_router_gate'], done_pids)['routing_agree_pct']['mean']:.2f}% | "
            f"h_rt={summarize_against(vs_fp32['h_all_nonexpert'], done_pids)['routing_agree_pct']['mean']:.2f}%",
            flush=True,
        )
        # Incremental save
        res = {
            "eval_set": {"version": ev["version"], "sha256": ev["sha256"], "num_prompts": len(done_pids), "total_tokens": sum(len(p["token_ids"]) for p in prompts[: len(done_pids)])},
            "vs_fp32": {k: summarize_against(v, done_pids) for k, v in vs_fp32.items()},
            "vs_bf16": {k: summarize_against(v, done_pids) for k, v in vs_bf16.items()},
            "paired_deltas_vs_bf16_yardstick": {
                "f_minus_bf16": summarize_paired_delta(vs_fp32["f_no_gdpwo_router"], vs_fp32["ref_bf16_iface"], done_pids),
                "g_minus_bf16": summarize_paired_delta(vs_fp32["g_no_router_gate"], vs_fp32["ref_bf16_iface"], done_pids),
                "h_minus_bf16": summarize_paired_delta(vs_fp32["h_all_nonexpert"], vs_fp32["ref_bf16_iface"], done_pids),
                "f_minus_g": summarize_paired_delta(vs_fp32["f_no_gdpwo_router"], vs_fp32["g_no_router_gate"], done_pids),
                "g_minus_h": summarize_paired_delta(vs_fp32["g_no_router_gate"], vs_fp32["h_all_nonexpert"], done_pids),
            },
            "elapsed_s": round(time.perf_counter() - t_all, 1),
        }
        OUT_JSON.write_text(json.dumps(res, indent=2))

    print("Stage 1.2c paired 100-prompt evaluation COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
