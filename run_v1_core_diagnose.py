#!/usr/bin/env python3
"""Diagnostic for the 14 v1_core prompts on eval_set_v2:
  1. Position-binned top-1 agreement, KL, and routing agreement for the 5 worst prompts.
  2. Release-build P_release(top1) distribution at disagreeing positions + all 6 high-confidence flips
     individually (prompt, position, both tokens, both probabilities in both builds).
  3. Release-vs-Release stability across chunk sizes (C=64 vs saved C=256, and C=16 vs saved C=256).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
EVAL_V2_PATH = Path("/home/ttuser/work/nemochonk/quant/eval_set_v2.json")
REF_CARD_PATH = "/scratch/card_eval_v2_release.pt"


def analyze_against_ref(
    name: str,
    v1_prompts: List[tuple],
    cand_logits: Dict[str, torch.Tensor],
    cand_routing: Dict[str, torch.Tensor],
    ref_data: dict,
    tok: FastTekkenV15,
) -> dict:
    offsets = ref_data["offsets"]
    per_prompt = {}
    hc_flips_detail = []

    for pi, p in v1_prompts:
        pid = p["id"]
        tids = [int(x) for x in p["token_ids"]]
        n_t = len(tids)
        s0, s1 = offsets[pi], offsets[pi + 1]
        ref_lg = ref_data["logits"][s0:s1]
        ref_t1 = ref_data["top1"][s0:s1]
        ref_p1 = ref_data["top1_prob"][s0:s1]
        ref_rt = ref_data["routing"][s0:s1]

        c_lg = cand_logits[pid]
        c_rt = cand_routing[pid]

        lp_r = F.log_softmax(ref_lg, dim=-1)
        lp_c = F.log_softmax(c_lg, dim=-1)
        p_r = lp_r.exp()
        p_c = lp_c.exp()
        kl_vec = (p_r * (lp_r - lp_c)).sum(dim=-1).clamp(min=0.0).numpy()
        c_t1 = c_lg.argmax(dim=-1).to(torch.int32)
        t1_eq = (c_t1 == ref_t1).numpy()

        # Per-position routing agreement
        rr_np = ref_rt.numpy()
        cr_np = c_rt.numpy()
        rt_pos = np.zeros(n_t, dtype=np.float64)
        for t_i in range(n_t):
            hits = 0
            for li in range(rr_np.shape[1]):
                hits += len(set(rr_np[t_i, li].tolist()) & set(cr_np[t_i, li].tolist()))
            rt_pos[t_i] = 100.0 * hits / (rr_np.shape[1] * 10)

        # Position bins of 16 tokens (or 32 for 256-tok prompts)
        bsz = 32 if n_t >= 128 else 16
        bins = []
        for b0 in range(0, n_t, bsz):
            b1 = min(b0 + bsz, n_t)
            bins.append({
                "pos": f"{b0}-{b1-1}",
                "top1_pct": round(100.0 * float(t1_eq[b0:b1].mean()), 2),
                "kl_mean": round(float(kl_vec[b0:b1].mean()), 4),
                "kl_med": round(float(np.median(kl_vec[b0:b1])), 4),
                "rt_pct": round(float(rt_pos[b0:b1].mean()), 2),
            })

        disagree_idx = np.where(~t1_eq)[0]
        dis_p1 = ref_p1.numpy()[disagree_idx]
        dis_stats = None
        if len(dis_p1) > 0:
            dis_stats = {
                "count": int(len(dis_p1)),
                "ref_p1_min": round(float(dis_p1.min()), 4),
                "ref_p1_p25": round(float(np.percentile(dis_p1, 25)), 4),
                "ref_p1_med": round(float(np.median(dis_p1)), 4),
                "ref_p1_p75": round(float(np.percentile(dis_p1, 75)), 4),
                "ref_p1_max": round(float(dis_p1.max()), 4),
                "ref_p1_gt_0.5": int((dis_p1 > 0.5).sum()),
                "ref_p1_gt_0.9": int((dis_p1 > 0.9).sum()),
            }

        # Record every high-confidence flip (P_release(top1) > 0.9)
        for pos in disagree_idx:
            rp1 = float(ref_p1[pos].item())
            if rp1 > 0.9:
                rtok = int(ref_t1[pos].item())
                ctok = int(c_t1[pos].item())
                ctx_tail = tok.decode(tids[max(0, pos - 12) : pos + 1])
                hc_flips_detail.append({
                    "prompt": pid,
                    "pos": int(pos),
                    "n_tok": n_t,
                    "context_tail": ctx_tail,
                    "rel_tok_id": rtok,
                    "rel_tok_str": tok.decode([rtok]),
                    "var_tok_id": ctok,
                    "var_tok_str": tok.decode([ctok]),
                    "p_rel_of_rel_tok": round(float(p_r[pos, rtok].item()), 5),
                    "p_rel_of_var_tok": round(float(p_r[pos, ctok].item()), 5),
                    "p_var_of_rel_tok": round(float(p_c[pos, rtok].item()), 5),
                    "p_var_of_var_tok": round(float(p_c[pos, ctok].item()), 5),
                    "kl_pos": round(float(kl_vec[pos]), 5),
                    "rt_agree_pos_pct": round(float(rt_pos[pos]), 2),
                })

        per_prompt[pid] = {
            "n_tok": n_t,
            "top1_pct": round(100.0 * float(t1_eq.mean()), 2),
            "kl_mean": round(float(kl_vec.mean()), 5),
            "kl_med": round(float(np.median(kl_vec)), 5),
            "rt_pct": round(float(rt_pos.mean()), 2),
            "disagree_p1_stats": dis_stats,
            "by_pos": bins,
        }

    return {"name": name, "per_prompt": per_prompt, "high_conf_flips": hc_flips_detail}


def main():
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["release_chunks", "q4_h"], required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    eval_data = json.loads(EVAL_V2_PATH.read_text())
    v1_prompts = [(pi, p) for pi, p in enumerate(eval_data["prompts"]) if p["category"] == "v1_core"]
    ref_data = torch.load(REF_CARD_PATH, map_location="cpu", weights_only=False)

    if args.mode == "q4_h":
        bfp8_classes = {"lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn", "dsa_proj", "latent_proj", "gdp_wo", "router_gate", "mtp_head"}
        q4_weights = "/scratch/q4_nonexpert_bfp8.pt"
        runs = [("q4_h_C256", 256)]
    else:
        bfp8_classes = None
        q4_weights = None
        runs = [("release_C64", 64), ("release_C16", 16), ("release_C256_rep", 256)]

    out_all = {}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=600.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=512,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_classes, q4_weights_path=q4_weights,
        )
        moe_layers = sorted(blk.ffn_idx for blk in model.blocks if blk.ffn_type == "E")
        assert len(moe_layers) == 28

        for rname, csz in runs:
            t0 = time.perf_counter()
            cand_logits, cand_routing = {}, {}
            for pi, p in v1_prompts:
                sess.check_health(f"{rname}_{pi}")
                tids = [int(x) for x in p["token_ids"]]
                n_t = len(tids)
                rlog = {fi: [] for fi in moe_layers}
                states = model.init_states(max_seq_len=512)
                lgs = prefill_chunked(
                    model, tids, states, chunk_size=csz, session=sess,
                    sync_final_device_state=False, routing_log_by_layer=rlog,
                    use_k3=True, return_all_logits=True,
                )
                model.free_states(states)
                rt_t = torch.empty((n_t, 28, 10), dtype=torch.int16)
                for li, fi in enumerate(moe_layers):
                    for t_i in range(n_t):
                        row = rlog[fi][t_i]
                        rt_t[t_i, li] = torch.tensor(row[:10], dtype=torch.int16) if len(row) == 10 else -1
                cand_logits[p["id"]] = lgs
                cand_routing[p["id"]] = rt_t
            res = analyze_against_ref(rname, v1_prompts, cand_logits, cand_routing, ref_data, tok)
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            out_all[rname] = res
            print(f"[{rname}] done in {res['elapsed_s']}s; hc_flips={len(res['high_conf_flips'])}", flush=True)

    Path(args.out).write_text(json.dumps(out_all, indent=2))
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
