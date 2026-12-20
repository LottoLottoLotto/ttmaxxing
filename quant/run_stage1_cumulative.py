"""Stage 1.2b: Cumulative Non-Expert BFP8 Pareto (a)-(h) + 14-Prompt Bootstrap Spread of ref_bf16_iface.

Subsets in order of bytes saved per unit of damage:
  (a) lm_head                               (reused from stage1_nonexpert_results.json)
  (b) lm_head + gdp_qkvgdb
  (c) + dense_ffn
  (d) + shared_ffn
  (e) + dsa_proj
  (f) + latent_proj
  (g) + gdp_wo                              (reused from combined_no_router_gate)
  (h) + router_gate = combined_all          (reused from combined_all_nonexpert_bfp8)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore
from quant.run_stage1_nonexpert import (
    EVAL_SET,
    MODEL_DIR,
    OUT_JSON as S12_JSON,
    REF_CACHE,
    OverlayStore,
    compute_metrics,
    run_eval_pass,
)

OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/stage1_cumulative_results.json")

# Measured pure-device BF16 -> BFP8_B matmul savings from raw/q_bfp8_matmul_bench.json (ms/tok)
PRED_MS_BY_CLASS = {
    "lm_head": -0.449,
    "gdp_qkvgdb": -1.056,
    "dense_ffn": -0.233,
    "shared_ffn": -0.140,
    "dsa_proj": -0.105,
    "latent_proj": -0.380,  # w_su (-0.380 ms when shared_ffn+latent_proj); w_gd (-0.312 ms when router_gate+latent_proj)
    "gdp_wo": -0.036,
    "router_gate": -0.312,  # unlocks BFP8 w_gd stacked matmul
}


def pred_delta_ms(cls_set: set) -> float:
    d = 0.0
    if "lm_head" in cls_set:
        d += -0.449
    if "gdp_qkvgdb" in cls_set:
        d += -1.056
    if "dense_ffn" in cls_set:
        d += -0.233
    if "shared_ffn" in cls_set:
        d += -0.140
    if "dsa_proj" in cls_set:
        d += -0.105
    if "shared_ffn" in cls_set and "latent_proj" in cls_set:
        d += -0.380  # w_su BFP8
    if "gdp_wo" in cls_set:
        d += -0.036
    if "router_gate" in cls_set and "latent_proj" in cls_set:
        d += -0.312  # w_gd BFP8
    return round(d, 3)


def bootstrap_ref_bf16(ref_fp32: Dict[str, dict], ref_bf16: Dict[str, dict], n_boot: int = 2000, seed: int = 42) -> dict:
    """Compute per-prompt stats and 14-prompt bootstrap (95% CI & std) for ref_bf16_iface vs ref_fp32."""
    pids = sorted(ref_fp32.keys())
    per_p = []
    for pid in pids:
        r, c = ref_fp32[pid], ref_bf16[pid]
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
        kls = (lp.exp() * (lp - lq)).sum(dim=-1).clamp(min=0.0).numpy()
        a, b = r["last_logits"].float(), c["last_logits"].float()
        da, db = a - a.mean(), b - b.mean()
        pcc_v = float((da * db).sum() / (da.norm() * db.norm() + 1e-12))
        per_p.append({
            "pid": pid,
            "n_tok": n_tok,
            "rt_hits": hits,
            "rt_picks": picks,
            "top1_hits": top1_h,
            "kl_sum": float(kls.sum()),
            "last_pcc": pcc_v,
        })

    rng = np.random.default_rng(seed)
    n = len(per_p)
    rt_b, t1_b, kl_b, pcc_b = [], [], [], []
    for _ in range(n_boot):
        idxs = rng.integers(0, n, size=n)
        rh = sum(per_p[i]["rt_hits"] for i in idxs)
        rp = sum(per_p[i]["rt_picks"] for i in idxs)
        th = sum(per_p[i]["top1_hits"] for i in idxs)
        nt = sum(per_p[i]["n_tok"] for i in idxs)
        ks = sum(per_p[i]["kl_sum"] for i in idxs)
        ps = sorted(per_p[i]["last_pcc"] for i in idxs)
        rt_b.append(100.0 * rh / rp)
        t1_b.append(100.0 * th / nt)
        kl_b.append(ks / nt)
        pcc_b.append(ps[n // 2])

    def _summ(arr):
        a = np.array(arr, dtype=np.float64)
        return {
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std(ddof=1)), 4),
            "ci95_lo": round(float(np.quantile(a, 0.025)), 4),
            "ci95_hi": round(float(np.quantile(a, 0.975)), 4),
        }

    return {
        "n_prompts": n,
        "n_boot": n_boot,
        "seed": seed,
        "routing_agree_pct": _summ(rt_b),
        "tf_top1_pct": _summ(t1_b),
        "mean_kl": _summ(kl_b),
        "last_pcc_med": _summ(pcc_b),
        "per_prompt": [
            {
                "pid": p["pid"],
                "n_tok": p["n_tok"],
                "rt_pct": round(100.0 * p["rt_hits"] / p["rt_picks"], 2),
                "top1_pct": round(100.0 * p["top1_hits"] / p["n_tok"], 2),
                "mean_kl": round(p["kl_sum"] / p["n_tok"], 4),
                "last_pcc": round(p["last_pcc"], 6),
            }
            for p in per_p
        ],
    }


def main():
    torch.set_num_threads(10)
    ev = json.loads(EVAL_SET.read_text())
    prompts = ev["prompts"]
    s12 = json.loads(S12_JSON.read_text())
    cached = torch.load(REF_CACHE, weights_only=False)
    ref_fp32 = cached["ref_fp32"]
    ref_bf16 = cached["ref_bf16"]

    print("Computing 2000-sample bootstrap spread of ref_bf16_iface over 14 prompts...", flush=True)
    boot = bootstrap_ref_bf16(ref_fp32, ref_bf16)
    print(f"  routing_pct: {boot['routing_agree_pct']}", flush=True)
    print(f"  tf_top1_pct: {boot['tf_top1_pct']}", flush=True)
    print(f"  mean_kl:     {boot['mean_kl']}", flush=True)
    print(f"  last_pcc_med:{boot['last_pcc_med']}", flush=True)

    results = {
        "eval_set": s12["eval_set"],
        "ref_bf16_bootstrap": boot,
        "cumulative": {},
    }

    if "--bootstrap-only" in sys.argv:
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"Saved bootstrap-only to {OUT_JSON}", flush=True)
        return

    params = json.loads((MODEL_DIR / "params.json").read_text())
    base_store = WeightStore(MODEL_DIR)
    tmp_model = NemoChonkRef(params, base_store)
    gdp_layers = {b.mixer_idx for b in tmp_model.blocks if b.mixer_type == "M"}
    store = OverlayStore(base_store, gdp_layers)
    model = NemoChonkRef(params, store)

    order = [
        ("a_lm_head", ["lm_head"], "lm_head"),
        ("b_plus_gdp_qkvgdb", ["lm_head", "gdp_qkvgdb"], None),
        ("c_plus_dense_ffn", ["lm_head", "gdp_qkvgdb", "dense_ffn"], None),
        ("d_plus_shared_ffn", ["lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn"], None),
        ("e_plus_dsa_proj", ["lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn", "dsa_proj"], None),
        ("f_plus_latent_proj", ["lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn", "dsa_proj", "latent_proj"], None),
        ("g_plus_gdp_wo", ["lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn", "dsa_proj", "latent_proj", "gdp_wo"], "combined_no_router_gate"),
        ("h_plus_router_gate", ["lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn", "dsa_proj", "latent_proj", "gdp_wo", "router_gate"], "combined_all_nonexpert_bfp8"),
    ]

    for tag, cls_list, reuse_key in order:
        cls_set = set(cls_list)
        saved_mb = round(sum(s12["class_weight_stats"][c]["saved_MB_per_tok_per_chip"] for c in cls_set), 2)
        p_ms = pred_delta_ms(cls_set)
        if reuse_key is not None and reuse_key in s12["candidates"]:
            rec = dict(s12["candidates"][reuse_key])
            rec["classes"] = cls_list
            rec["saved_MB_per_tok_per_chip"] = saved_mb
            rec["pred_delta_m1_ms"] = p_ms
            rec["reused_from"] = reuse_key
        else:
            t0 = time.perf_counter()
            store.set_classes(cls_set)
            cand = run_eval_pass(model, prompts, bf16_iface=False)
            rec = {
                "classes": cls_list,
                "saved_MB_per_tok_per_chip": saved_mb,
                "pred_delta_m1_ms": p_ms,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "vs_fp32": compute_metrics(cand, ref_fp32),
                "vs_bf16": compute_metrics(cand, ref_bf16),
            }
            del cand
        # Check whether within ref_bf16 95% CI
        m = rec["vs_fp32"]
        rec["within_bf16_ci95"] = {
            "routing": m["routing_agree_pct"] >= boot["routing_agree_pct"]["ci95_lo"],
            "top1": m["tf_top1_pct"] >= boot["tf_top1_pct"]["ci95_lo"],
            "mean_kl": m["mean_kl"] <= boot["mean_kl"]["ci95_hi"],
            "all3": (
                m["routing_agree_pct"] >= boot["routing_agree_pct"]["ci95_lo"]
                and m["tf_top1_pct"] >= boot["tf_top1_pct"]["ci95_lo"]
                and m["mean_kl"] <= boot["mean_kl"]["ci95_hi"]
            ),
        }
        results["cumulative"][tag] = rec
        print(
            f"[{tag}] saved={saved_mb:7.2f} MB pred_d={p_ms:+.3f}ms | "
            f"vs_fp32: rt={m['routing_agree_pct']}% top1={m['tf_top1_pct']}% kl={m['mean_kl']} pcc={m['last_pcc_med']} | "
            f"in_ci95={rec['within_bf16_ci95']['all3']}",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(results, indent=2))

    print("Stage 1.2b cumulative non-expert Pareto COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
