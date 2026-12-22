#!/usr/bin/env python3
"""Card-vs-Card Paired Evaluation on eval_set_v2.json (100 prompts, 20,446 tokens).

Runs teacher-forced prefill on the 4 Blackhole chips with full-vocabulary FP32 logits at EVERY
position (return_all_logits=True) and per-layer routing logs. Uses torch.set_num_threads(1) so
background CPU solves keep full priority.

Modes:
  1. --save-ref /scratch/card_eval_v2_release.pt
     Runs release-precision build on all 100 prompts and saves contiguous FP32 logits [20446, 262144],
     top1, top1_prob, and int16 routing [20446, 28, 10] for reuse across all variants.
  2. --compare-ref /scratch/card_eval_v2_release.pt --classes ... [--q4-weights ...] --out ...
     Runs candidate build on all 100 prompts and computes paired metrics vs release:
       - top-1 agreement %
       - KL(release || variant): mean, median, p95
       - high-confidence flips: share of positions with P_release(top1) > 0.9 where variant disagrees
       - routing agreement % (across 28 MoE layers x 10 experts = 5,724,880 picks)
       - 2,000-resample per-prompt bootstrap 95% CIs
       - full breakdown by all 5 prompt categories
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
EVAL_V2_PATH = Path("/home/ttuser/work/nemochonk/quant/eval_set_v2.json")


def bootstrap_summary(per_prompt: List[dict], n_boot: int = 2000, seed: int = 42) -> dict:
    """Per-prompt paired bootstrap (95% CI) over all 100 prompts."""
    rng = np.random.default_rng(seed)
    n = len(per_prompt)
    t1_b, kl_mean_b, kl_med_b, kl_p95_b, hcf_b, rt_b = [], [], [], [], [], []
    # Pre-pack arrays for fast resampling
    n_toks = np.array([p["n_tok"] for p in per_prompt], dtype=np.float64)
    t1_hits = np.array([p["top1_hits"] for p in per_prompt], dtype=np.float64)
    kl_sums = np.array([p["kl_sum"] for p in per_prompt], dtype=np.float64)
    kl_meds = np.array([p["kl_median"] for p in per_prompt], dtype=np.float64)
    kl_p95s = np.array([p["kl_p95"] for p in per_prompt], dtype=np.float64)
    hc_tot = np.array([p["high_conf_total"] for p in per_prompt], dtype=np.float64)
    hc_flips = np.array([p["high_conf_flips"] for p in per_prompt], dtype=np.float64)
    rt_hits = np.array([p["rt_hits"] for p in per_prompt], dtype=np.float64)
    rt_picks = np.array([p["rt_picks"] for p in per_prompt], dtype=np.float64)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        nt = n_toks[idx].sum()
        t1_b.append(100.0 * t1_hits[idx].sum() / nt)
        kl_mean_b.append(kl_sums[idx].sum() / nt)
        kl_med_b.append(float(np.median(kl_meds[idx])))
        kl_p95_b.append(float(np.mean(kl_p95s[idx])))
        hct = hc_tot[idx].sum()
        hcf_b.append(100.0 * hc_flips[idx].sum() / max(hct, 1.0))
        rt_b.append(100.0 * rt_hits[idx].sum() / rt_picks[idx].sum())

    def _ci(arr):
        a = np.array(arr, dtype=np.float64)
        return {
            "ci95_lo": round(float(np.percentile(a, 2.5)), 5),
            "ci95_hi": round(float(np.percentile(a, 97.5)), 5),
            "std": round(float(a.std()), 5),
        }

    return {
        "top1_agree_pct": _ci(t1_b),
        "mean_kl": _ci(kl_mean_b),
        "prompt_median_kl": _ci(kl_med_b),
        "prompt_mean_p95_kl": _ci(kl_p95_b),
        "high_conf_flip_pct": _ci(hcf_b),
        "routing_agree_pct": _ci(rt_b),
    }


def aggregate_group(per_prompt: List[dict], all_kls: np.ndarray) -> dict:
    n_tok = sum(p["n_tok"] for p in per_prompt)
    t1_hits = sum(p["top1_hits"] for p in per_prompt)
    hc_tot = sum(p["high_conf_total"] for p in per_prompt)
    hc_flips = sum(p["high_conf_flips"] for p in per_prompt)
    rt_hits = sum(p["rt_hits"] for p in per_prompt)
    rt_picks = sum(p["rt_picks"] for p in per_prompt)
    return {
        "n_prompts": len(per_prompt),
        "n_tok": n_tok,
        "top1_agree_pct": round(100.0 * t1_hits / n_tok, 4),
        "mean_kl": round(float(all_kls.mean()), 6),
        "median_kl": round(float(np.median(all_kls)), 6),
        "p95_kl": round(float(np.percentile(all_kls, 95)), 6),
        "high_conf_total": hc_tot,
        "high_conf_flips": hc_flips,
        "high_conf_flip_pct": round(100.0 * hc_flips / max(hc_tot, 1), 4),
        "routing_agree_pct": round(100.0 * rt_hits / max(rt_picks, 1), 4),
    }


def main():
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, default="release")
    ap.add_argument("--classes", type=str, default="")
    ap.add_argument("--q4-weights", type=str, default="")
    ap.add_argument("--save-ref", type=str, default="")
    ap.add_argument("--compare-ref", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--pad-to-prepared-ladder", action="store_true")
    args = ap.parse_args()

    raw_bytes = EVAL_V2_PATH.read_bytes()
    eval_sha = hashlib.sha256(raw_bytes).hexdigest()
    eval_data = json.loads(raw_bytes.decode("utf-8"))
    prompts = eval_data["prompts"]
    total_tok = sum(len(p["token_ids"]) for p in prompts)
    print(f"Loaded {EVAL_V2_PATH}: {len(prompts)} prompts, {total_tok} tok (sha={eval_sha[:16]}...)", flush=True)

    bfp8_classes = {c.strip() for c in args.classes.split(",") if c.strip()} if args.classes.strip() else None
    q4_weights = args.q4_weights.strip() or None

    ref_data = None
    if args.compare_ref:
        t_l0 = time.perf_counter()
        ref_data = torch.load(args.compare_ref, map_location="cpu", weights_only=False)
        assert ref_data["eval_sha256"] == eval_sha, "eval_set_v2 sha mismatch vs saved ref!"
        print(f"Loaded release card ref {args.compare_ref} in {time.perf_counter()-t_l0:.1f}s", flush=True)

    # Pre-allocate save buffers if --save-ref
    save_logits = torch.empty((total_tok, 262144), dtype=torch.float32) if args.save_ref else None
    save_top1 = torch.empty((total_tok,), dtype=torch.int32) if args.save_ref else None
    save_top1_prob = torch.empty((total_tok,), dtype=torch.float32) if args.save_ref else None
    save_routing = None  # allocated once we know n_moe_layers
    offsets = [0]
    for p in prompts:
        offsets.append(offsets[-1] + len(p["token_ids"]))

    per_prompt_stats: List[dict] = []
    all_kls_list: List[np.ndarray] = []
    cat_kls: Dict[str, List[np.ndarray]] = {}

    t_all0 = time.perf_counter()
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=900.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=512,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_classes, q4_weights_path=q4_weights,
        )
        moe_layers = sorted(blk.ffn_idx for blk in model.blocks if blk.ffn_type == "E")
        assert len(moe_layers) == 28, f"Expected 28 MoE layers, got {len(moe_layers)}"
        if args.save_ref:
            save_routing = torch.empty((total_tok, len(moe_layers), 10), dtype=torch.int16)

        t_run0 = time.perf_counter()
        for pi, p in enumerate(prompts):
            sess.check_health(f"prompt_{pi}")
            tids = [int(x) for x in p["token_ids"]]
            n_t = len(tids)
            s0, s1 = offsets[pi], offsets[pi + 1]
            rlog: Dict[int, List[List[int]]] = {fi: [] for fi in moe_layers}

            states = model.init_states(max_seq_len=512)
            lgs = prefill_chunked(
                model, tids, states, chunk_size=(2048 if args.pad_to_prepared_ladder else 256), session=sess,
                sync_final_device_state=False, routing_log_by_layer=rlog,
                use_k3=True, return_all_logits=True,
                pad_to_prepared_ladder=args.pad_to_prepared_ladder,
            )  # [n_t, 262144] FP32
            model.free_states(states)

            # Pack routing [n_t, 28, 10] int16
            rt_t = torch.empty((n_t, len(moe_layers), 10), dtype=torch.int16)
            for li, fi in enumerate(moe_layers):
                rows = rlog[fi]
                for t_i in range(n_t):
                    row = rows[t_i]
                    if len(row) == 10:
                        rt_t[t_i, li] = torch.tensor(row, dtype=torch.int16)
                    else:
                        rt_t[t_i, li] = -1
                        rt_t[t_i, li, : min(len(row), 10)] = torch.tensor(row[:10], dtype=torch.int16)

            if args.save_ref:
                save_logits[s0:s1] = lgs
                lp = F.log_softmax(lgs, dim=-1)
                top1_v, top1_i = lp.max(dim=-1)
                save_top1[s0:s1] = top1_i.to(torch.int32)
                save_top1_prob[s0:s1] = top1_v.exp()
                save_routing[s0:s1] = rt_t

            if ref_data is not None:
                ref_lg = ref_data["logits"][s0:s1]           # [n_t, 262144] FP32
                ref_t1 = ref_data["top1"][s0:s1]             # [n_t] int32
                ref_p1 = ref_data["top1_prob"][s0:s1]        # [n_t] FP32
                ref_rt = ref_data["routing"][s0:s1]          # [n_t, 28, 10] int16

                lp_ref = F.log_softmax(ref_lg, dim=-1)
                lp_var = F.log_softmax(lgs, dim=-1)
                kl_vec = (lp_ref.exp() * (lp_ref - lp_var)).sum(dim=-1).clamp(min=0.0).numpy()
                var_t1 = lgs.argmax(dim=-1).to(torch.int32)

                t1_match = (var_t1 == ref_t1)
                hc_mask = (ref_p1 > 0.9)
                hc_tot = int(hc_mask.sum().item())
                hc_flips = int((hc_mask & (~t1_match)).sum().item())

                # Exact set overlap across 28 layers x n_t tokens
                rt_hits = 0
                rt_picks = n_t * len(moe_layers) * 10
                rr_np = ref_rt.numpy()
                vr_np = rt_t.numpy()
                for t_i in range(n_t):
                    for li in range(len(moe_layers)):
                        rt_hits += len(set(rr_np[t_i, li].tolist()) & set(vr_np[t_i, li].tolist()))

                cat = p["category"]
                per_prompt_stats.append({
                    "id": p["id"],
                    "category": cat,
                    "n_tok": n_t,
                    "top1_hits": int(t1_match.sum().item()),
                    "top1_agree_pct": round(100.0 * float(t1_match.float().mean().item()), 4),
                    "kl_sum": float(kl_vec.sum()),
                    "kl_mean": round(float(kl_vec.mean()), 6),
                    "kl_median": round(float(np.median(kl_vec)), 6),
                    "kl_p95": round(float(np.percentile(kl_vec, 95)), 6),
                    "high_conf_total": hc_tot,
                    "high_conf_flips": hc_flips,
                    "high_conf_flip_pct": round(100.0 * hc_flips / max(hc_tot, 1), 4),
                    "rt_hits": rt_hits,
                    "rt_picks": rt_picks,
                    "routing_agree_pct": round(100.0 * rt_hits / rt_picks, 4),
                })
                all_kls_list.append(kl_vec)
                cat_kls.setdefault(cat, []).append(kl_vec)

            if (pi + 1) % 20 == 0 or (pi + 1) == len(prompts):
                dt = time.perf_counter() - t_run0
                print(f"[{args.name}] {pi+1:3d}/{len(prompts)} prompts ({s1:5d}/{total_tok} tok, {s1/dt:5.1f} tok/s, {dt:5.1f}s)", flush=True)

        run_s = time.perf_counter() - t_run0

    if args.save_ref:
        t_s0 = time.perf_counter()
        torch.save(
            {
                "eval_sha256": eval_sha,
                "moe_layers": moe_layers,
                "offsets": offsets,
                "prompts_meta": [{"id": p["id"], "category": p["category"], "n_tok": len(p["token_ids"])} for p in prompts],
                "logits": save_logits,
                "top1": save_top1,
                "top1_prob": save_top1_prob,
                "routing": save_routing,
            },
            args.save_ref,
        )
        print(f"Saved release card ref -> {args.save_ref} in {time.perf_counter()-t_s0:.1f}s (total {time.perf_counter()-t_all0:.1f}s)", flush=True)

    if ref_data is not None:
        all_kls = np.concatenate(all_kls_list)
        overall = aggregate_group(per_prompt_stats, all_kls)
        boot = bootstrap_summary(per_prompt_stats, n_boot=2000, seed=42)
        by_cat = {}
        for cat in sorted(cat_kls.keys()):
            sub_p = [x for x in per_prompt_stats if x["category"] == cat]
            by_cat[cat] = aggregate_group(sub_p, np.concatenate(cat_kls[cat]))

        out_obj = {
            "name": args.name,
            "eval_set": str(EVAL_V2_PATH),
            "eval_sha256": eval_sha,
            "ref_path": args.compare_ref,
            "bfp8_classes": sorted(bfp8_classes) if bfp8_classes else [],
            "q4_weights": q4_weights,
            "run_s": round(run_s, 2),
            "overall": overall,
            "bootstrap_95ci": boot,
            "by_category": by_cat,
            "per_prompt": per_prompt_stats,
        }
        out_p = Path(args.out) if args.out else Path(f"/home/ttuser/work/nemochonk/raw/card_eval_v2_{args.name}.json")
        out_p.write_text(json.dumps(out_obj, indent=2))
        print(f"\n=== [{args.name}] OVERALL vs RELEASE CARD (100 prompts, {total_tok} tok) ===", flush=True)
        print(json.dumps(overall, indent=2), flush=True)
        print("Bootstrap 95% CIs:", json.dumps(boot, indent=2), flush=True)
        print("By category:", json.dumps(by_cat, indent=2), flush=True)
        print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
