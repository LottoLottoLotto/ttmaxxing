#!/usr/bin/env python3
"""Q1 14-prompt Statistical Gate vs FP32 CPU Reference & BF16-Interface Yardstick.

Evaluates all 14 prompts in quant/eval_set_v1.json (1,568 tokens) on the 4-chip model
against /home/ttuser/work/scratch/quant_stage1_refs.pt (ref_fp32 and ref_bf16).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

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
EVAL_V1_JSON = Path("/home/ttuser/work/nemochonk/quant/eval_set_v1.json")
REF_V1_PT = Path("/home/ttuser/work/scratch/quant_stage1_refs.pt")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def eval_against(card_data: dict, ref_map: dict) -> dict:
    total_tok = 0
    top1_hits = 0
    kl_vals = []
    hc_tot = 0
    hc_flips = 0
    rt_hits = 0
    rt_picks = 0
    last_pccs = []
    per_prompt = {}

    for pid, cd in card_data.items():
        rm = ref_map[pid]
        c_lg = cd["logits"].float()  # [L, V]
        r_lg = rm["logits"].float()  # [L, V]
        L = min(c_lg.shape[0], r_lg.shape[0])
        c_lg = c_lg[:L]
        r_lg = r_lg[:L]

        r_logp = F.log_softmax(r_lg, dim=-1)
        c_logp = F.log_softmax(c_lg, dim=-1)
        r_p = r_logp.exp()
        kls = (r_p * (r_logp - c_logp)).sum(dim=-1).clamp(min=0.0)
        kl_vals.extend(kls.tolist())

        r_t1 = r_lg.argmax(dim=-1)
        c_t1 = c_lg.argmax(dim=-1)
        t1_eq = (r_t1 == c_t1)
        r_maxp = r_p.max(dim=-1).values
        hc_mask = r_maxp > 0.9

        p_t1 = int(t1_eq.sum().item())
        p_hct = int(hc_mask.sum().item())
        p_hcf = int((hc_mask & (~t1_eq)).sum().item())
        total_tok += L
        top1_hits += p_t1
        hc_tot += p_hct
        hc_flips += p_hcf

        lpcc = pcc(c_lg[-1], rm["last_logits"].float())
        last_pccs.append(lpcc)

        p_rh, p_rp = 0, 0
        c_rt = cd["routing"]
        r_rt = rm["routing"]
        for li, r_arr in r_rt.items():
            li_k = li if li in c_rt else int(li)
            if li_k not in c_rt:
                continue
            c_arr = c_rt[li_k]
            for pos in range(min(L, len(r_arr), len(c_arr))):
                r_set = set(int(x) for x in r_arr[pos])
                c_set = set(int(x) for x in c_arr[pos])
                p_rh += len(r_set & c_set)
                p_rp += len(r_set)
        rt_hits += p_rh
        rt_picks += p_rp

        per_prompt[pid] = {
            "n_tok": L,
            "top1_pct": round(100.0 * p_t1 / L, 3),
            "mean_kl": round(float(kls.mean().item()), 6),
            "last_pcc": round(lpcc, 6),
            "routing_pct": round(100.0 * p_rh / max(p_rp, 1), 3),
            "hc_flips": p_hcf,
            "hc_total": p_hct,
        }

    kl_np = np.array(kl_vals, dtype=np.float64)
    return {
        "n_prompts": len(card_data),
        "n_tokens": total_tok,
        "routing_agree_pct": round(100.0 * rt_hits / max(rt_picks, 1), 3),
        "tf_top1_pct": round(100.0 * top1_hits / max(total_tok, 1), 3),
        "mean_kl": round(float(kl_np.mean()), 6),
        "median_kl": round(float(np.median(kl_np)), 6),
        "p95_kl": round(float(np.percentile(kl_np, 95)), 6),
        "last_pcc_min": round(float(min(last_pccs)), 6),
        "last_pcc_med": round(float(np.median(last_pccs)), 6),
        "last_pcc_mean": round(float(np.mean(last_pccs)), 6),
        "hc_flips": hc_flips,
        "hc_total": hc_tot,
        "hc_flip_pct": round(100.0 * hc_flips / max(hc_tot, 1), 4),
        "per_prompt": per_prompt,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--bfp8-classes", type=str, default="")
    ap.add_argument("--q4-weights", type=str, default="")
    ap.add_argument("--pad-to-prepared-ladder", action="store_true")
    args = ap.parse_args()
    bfp8_set = {c.strip() for c in args.bfp8_classes.split(",") if c.strip()} if args.bfp8_classes.strip() else None
    q4_path = args.q4_weights.strip() or None

    torch.set_num_threads(1)
    ev = json.loads(EVAL_V1_JSON.read_text())
    refs = torch.load(REF_V1_PT, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    card_data = {}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=600) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=1024,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_set, q4_weights_path=q4_path,
        )
        for p in ev["prompts"]:
            pid = p["id"]
            tids = [int(x) for x in p["token_ids"]]
            st = model.init_states(max_seq_len=1024)
            rlog = {}
            lg_all = prefill_chunked(
                model, tids, st, chunk_size=(2048 if args.pad_to_prepared_ladder else 256), session=sess,
                sync_final_device_state=False, return_all_logits=True,
                routing_log_by_layer=rlog, use_k3=True, aligned_wy_split=True,
                pad_to_prepared_ladder=args.pad_to_prepared_ladder,
            )
            card_data[pid] = {
                "logits": lg_all.to(torch.float16).cpu(),
                "routing": rlog,
            }
            for s in st.values():
                s.deallocate()
        model.deallocate()

    res = {
        "pin": args.pin,
        "eval_set": "eval_set_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "vs_ref_fp32": eval_against(card_data, refs["ref_fp32"]),
        "vs_ref_bf16": eval_against(card_data, refs["ref_bf16"]),
    }
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"vs_ref_fp32: route={res['vs_ref_fp32']['routing_agree_pct']}% top1={res['vs_ref_fp32']['tf_top1_pct']}% kl={res['vs_ref_fp32']['mean_kl']} p95={res['vs_ref_fp32']['p95_kl']} hc={res['vs_ref_fp32']['hc_flips']}/{res['vs_ref_fp32']['hc_total']}", flush=True)
    print(f"vs_ref_bf16: route={res['vs_ref_bf16']['routing_agree_pct']}% top1={res['vs_ref_bf16']['tf_top1_pct']}% kl={res['vs_ref_bf16']['mean_kl']} p95={res['vs_ref_bf16']['p95_kl']} hc={res['vs_ref_bf16']['hc_flips']}/{res['vs_ref_bf16']['hc_total']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
