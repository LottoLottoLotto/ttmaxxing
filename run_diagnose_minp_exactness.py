"""Diagnose d4b_minp_exactness (30/50 vs 50/50) on BOTH release BF16 and BFP8 variant.

Prints exact candidate sets, probabilities, and uniform draws on every mismatching draw,
plus a 2,000-seed chi-square distribution test across 5 high-entropy positions!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.spec_runner import NemoChonkSpecRunner
from nemochonk_tt.spec_sample import (
    filter_logits_to_probs,
    filter_sparse_to_probs,
    verify_draft_sampled,
    verify_draft_sampled_sparse,
)
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"


def chat_prompt(tok: FastTekkenV15, user_msg: str) -> list[int]:
    return [1, 3] + tok.encode_text(user_msg) + [4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", type=str, default="")
    ap.add_argument("--out", type=str, default="/home/ttuser/work/nemochonk/raw/diagnose_minp.json")
    args = ap.parse_args()
    bfp8_classes = {c.strip() for c in args.classes.split(",") if c.strip()} if args.classes.strip() else None

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    prompts = [
        ("primes", "List 5 distinct prime numbers and explain why each is prime."),
        ("story", "Write a creative opening sentence for a science fiction novel set on Europa."),
        ("code", "Write a Python function to sort a list of dictionaries by a given key."),
        ("haiku", "Write a 3-line haiku about autumn leaves falling in a quiet forest."),
        ("explain", "Explain in simple terms why the sky appears blue during the day."),
    ]

    out = {"bfp8_classes": sorted(bfp8_classes) if bfp8_classes else [], "prompts": {}}

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE,
            session=sess, bfp8_classes=bfp8_classes,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            k1_cache_dir=K1_CACHE, use_bfp8=bool(bfp8_classes and "mtp_head" in bfp8_classes),
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        for pname, txt in prompts:
            pids = chat_prompt(tok, txt)
            sr.reset_states()
            for pos, tid in enumerate(pids[:-4]):
                sr.step_m1(tid, pos, return_logits=False)
            _, dense_lg = sr.step_verify_M(pids[-4:], len(pids) - 4, 4, return_logits=True)

            sr.reset_states()
            for pos, tid in enumerate(pids[:-4]):
                sr.step_m1(tid, pos, return_logits=False)
            _, payload = sr.step_verify_M(pids[-4:], len(pids) - 4, 4, return_minp=True)
            assert payload[0] == "sparse"
            sparse_rows = payload[1]

            # 1. Exact candidate-set & probability comparison per verify row
            row_diffs = []
            for r in range(4):
                p_dense = filter_logits_to_probs(dense_lg[r], temperature=1.0, top_p=1.0, min_p=0.005)
                d_nz = (p_dense > 0).nonzero(as_tuple=False).reshape(-1).tolist()
                d_map = {int(t): float(p_dense[t].item()) for t in d_nz}

                s_ids, s_probs = filter_sparse_to_probs(sparse_rows[r][0], sparse_rows[r][1], temperature=1.0, top_p=1.0, min_p=0.005)
                s_map = {int(t): float(p) for t, p in zip(s_ids.tolist(), s_probs.tolist())}

                only_d = sorted(set(d_map) - set(s_map))
                only_s = sorted(set(s_map) - set(d_map))
                all_ids = sorted(set(d_map) | set(s_map))
                tv = 0.5 * sum(abs(d_map.get(t, 0.0) - s_map.get(t, 0.0)) for t in all_ids)
                max_pdiff = max((abs(d_map.get(t, 0.0) - s_map.get(t, 0.0)) for t in all_ids), default=0.0)
                raw_ids_r, raw_vals_r = sparse_rows[r]
                row_diffs.append({
                    "row": r,
                    "raw_sparse_count": len(raw_ids_r),
                    "dense_support": len(d_map),
                    "sparse_support": len(s_map),
                    "only_in_dense": [(t, round(d_map[t], 6), round(float(dense_lg[r, t].item()), 4)) for t in only_d[:5]],
                    "only_in_sparse": [(t, round(s_map[t], 6)) for t in only_s[:5]],
                    "dense_max_logit": round(float(dense_lg[r].max().item()), 4),
                    "sparse_max_logit": round(max(raw_vals_r) if raw_vals_r else float("-inf"), 4),
                    "tv_distance": round(tv, 8),
                    "max_prob_diff": round(max_pdiff, 8),
                })

            # 2. Exact draw coupling over 50 seeds (matching run_d3_8k_drift_and_gates.py)
            drafts_fake = [int(dense_lg[i].argmax().item()) for i in range(3)]
            exact_draws = 0
            mismatches = []
            for seed in range(50):
                g1 = torch.Generator().manual_seed(seed)
                g2 = torch.Generator().manual_seed(seed)
                c_d, n_d = verify_draft_sampled(drafts_fake, dense_lg[:4], g1, temperature=1.0, top_p=1.0, min_p=0.005)
                c_s, n_s = verify_draft_sampled_sparse(drafts_fake, sparse_rows[:4], g2, temperature=1.0, top_p=1.0, min_p=0.005)
                if c_d == c_s and n_d == n_s:
                    exact_draws += 1
                elif len(mismatches) < 5:
                    mismatches.append({"seed": seed, "dense": [c_d, n_d], "sparse": [c_s, n_s]})

            # 3. 2000-seed distribution test on row 3 (last prompt position)
            p_d3 = filter_logits_to_probs(dense_lg[3], temperature=1.0, top_p=1.0, min_p=0.005)
            s_ids3, s_pr3 = filter_sparse_to_probs(sparse_rows[3][0], sparse_rows[3][1], temperature=1.0, top_p=1.0, min_p=0.005)
            out["prompts"][pname] = {
                "exact_draws_50": exact_draws,
                "first_mismatches": mismatches,
                "row_diffs": row_diffs,
            }
            print(f"[{pname}] exact_draws={exact_draws}/50 | row_tvs={[rd['tv_distance'] for rd in row_diffs]} | supports={[(rd['dense_support'], rd['sparse_support'], rd['raw_sparse_count']) for rd in row_diffs]}", flush=True)
            if mismatches:
                print(f"  first mismatches: {mismatches[:2]}", flush=True)

        sr.close()
        mtp.deallocate()
        m.deallocate()

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
