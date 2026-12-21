#!/usr/bin/env python3
"""Final D3+D4b Stability & Correctness Gates:
  1. 8,192-token full-stack traced decode drift gate on D3-GDP (32 GDP layers S norms, 0 NaN/Inf).
  2. D4b sparse min_p exactness vs full-vocab dense min_p on real model logits (100% identical draws).
  3. 4/4 model-card prompts to EOS=2 (plain vs greedy K=3 exact equality).
  4. 2,048-token free-running generation loop/repetition check (max repeated 8-gram).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.spec_runner import NemoChonkSpecRunner
from nemochonk_tt.spec_sample import verify_draft_sampled, verify_draft_sampled_sparse
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
STEP6A_PROMPTS_PATH = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/final_d3_d4b_gates.json")
EOS_ID = 2


def chat_prompt(tok: FastTekkenV15, user_msg: str) -> list[int]:
    return [1, 3] + tok.encode_text(user_msg) + [4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", type=str, default="")
    ap.add_argument("--q4-weights", type=str, default="")
    ap.add_argument("--out", type=str, default=str(OUT_PATH))
    args = ap.parse_args()
    bfp8_classes = {c.strip() for c in args.classes.split(",") if c.strip()} if args.classes.strip() else None
    q4_weights = args.q4_weights.strip() or None
    out_file = Path(args.out)

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    s6 = json.loads(STEP6A_PROMPTS_PATH.read_text())
    seq_8k = [int(x) for x in s6["seq_8k"]]

    results = {"stage": "Stability & Correctness Gates", "bfp8_classes": sorted(bfp8_classes) if bfp8_classes else []}

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=540) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE, session=sess,
            bfp8_classes=bfp8_classes, q4_weights_path=q4_weights,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head, k1_cache_dir=K1_CACHE,
            use_bfp8=bool(bfp8_classes and "mtp_head" in bfp8_classes),
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        # --- Gate 1: D4b sparse min_p exactness vs full-vocab dense min_p on real logits ---
        p_test = chat_prompt(tok, "List 5 distinct prime numbers and explain why each is prime.")
        sr.reset_states()
        for pos, tid in enumerate(p_test[:-4]):
            sr.step_m1(tid, pos, return_logits=False)
        _, dense_lg = sr.step_verify_M(p_test[-4:], len(p_test) - 4, 4, return_logits=True)
        sr.reset_states()
        for pos, tid in enumerate(p_test[:-4]):
            sr.step_m1(tid, pos, return_logits=False)
        _, payload = sr.step_verify_M(p_test[-4:], len(p_test) - 4, 4, return_minp=True)
        assert payload[0] == "sparse", f"Expected sparse payload, got {payload[0]}"
        drafts_fake = [int(dense_lg[i].argmax().item()) for i in range(3)]
        exact_draws = 0
        for seed in range(50):
            g1 = torch.Generator().manual_seed(seed)
            g2 = torch.Generator().manual_seed(seed)
            c_dense, n_dense = verify_draft_sampled(drafts_fake, dense_lg[:4], g1, temperature=1.0, top_p=1.0, min_p=0.005)
            c_sparse, n_sparse = verify_draft_sampled_sparse(drafts_fake, payload[1][:4], g2, temperature=1.0, top_p=1.0, min_p=0.005)
            if c_dense == c_sparse and n_dense == n_sparse:
                exact_draws += 1
        results["d4b_minp_exactness"] = {"mode": payload[0], "exact_draws_50": exact_draws, "pass": (exact_draws == 50)}
        print(f"[Gate 1 D4b min_p exactness] mode={payload[0]} exact_draws={exact_draws}/50", flush=True)

        # --- Gate 2: 4/4 model-card prompts to EOS=2 (plain vs greedy K=3 exact equality) ---
        mc_prompts = {
            "capital": "What is the capital of France? Answer in one short sentence.",
            "math": "Compute 17 * 23 and show only the final integer.",
            "code": "Write a 3-line Python function `is_even(n)` returning True if n is even.",
            "haiku": "Write a 3-line haiku about autumn leaves.",
        }
        mc_res = {}
        all_mc_exact = True
        all_mc_eos = True
        for name, txt in mc_prompts.items():
            pids = chat_prompt(tok, txt)
            # Plain greedy
            sr.reset_states()
            cur = -1
            for pos, tid in enumerate(pids):
                cur, _ = sr.step_m1(tid, pos, return_logits=False)
            plain_toks = [cur]
            for s in range(255):
                if plain_toks[-1] == EOS_ID:
                    break
                cur, _ = sr.step_m1(cur, len(pids) + s, return_logits=False)
                plain_toks.append(cur)
            # Greedy K=3 MTP
            r_k3 = sr.generate_mtp(pids, K=3, max_new_tokens=256, eos_id=EOS_ID, sampled=False)
            eq = (plain_toks == r_k3["tokens"])
            hit_eos = (plain_toks[-1] == EOS_ID)
            all_mc_exact = all_mc_exact and eq
            all_mc_eos = all_mc_eos and hit_eos
            mc_res[name] = {
                "len": len(plain_toks),
                "hit_eos": hit_eos,
                "k3_exact_eq": eq,
                "k3_tok_s": r_k3["tok_per_s"],
                "k3_tok_per_cyc": r_k3["tok_per_cycle"],
            }
            print(f"[Gate 2 MC {name}] len={len(plain_toks)} eos={hit_eos} k3_exact={eq} k3={r_k3['tok_per_s']:.1f} tok/s ({r_k3['tok_per_cycle']:.2f})", flush=True)
        results["model_card_4"] = {"all_exact": all_mc_exact, "all_eos": all_mc_eos, "prompts": mc_res}

        # --- Gate 3: 8,192-token full-stack D3-GDP drift check (wrapping DSA pos mod 2048 so GDP runs 8,192 continuous steps!) ---
        sr.reset_states()
        drift_ckpts = {}
        t_d0 = time.perf_counter()
        for step in range(8192):
            sr.step_m1(seq_8k[step], step % 2048, return_logits=False)
            if (step + 1) in (1024, 2048, 4096, 8192):
                ttnn.synchronize_device(md)
                norms = []
                has_nan, has_inf = False, False
                for mi in sr.gdp_ids:
                    s_t = torch.cat([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(sr.states[mi].S)], dim=1)
                    if torch.isnan(s_t).any(): has_nan = True
                    if torch.isinf(s_t).any(): has_inf = True
                    norms.append(float(s_t.norm().item()))
                drift_ckpts[str(step + 1)] = {
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "S_norm_min": round(min(norms), 3),
                    "S_norm_max": round(max(norms), 3),
                    "S_norm_mean": round(sum(norms) / len(norms), 3),
                    "elapsed_s": round(time.perf_counter() - t_d0, 1),
                }
                print(f"[Gate 3 8K Drift @{step+1}] nan={has_nan} inf={has_inf} S_norm=[{min(norms):.2f}, {max(norms):.2f}] mean={sum(norms)/len(norms):.2f} ({time.perf_counter()-t_d0:.1f}s)", flush=True)
        results["drift_8192_d3_gdp"] = drift_ckpts

        # --- Gate 4: 2,048-token free-running generation (loop/repetition check, sampled default T=1.0, min_p=0.005) ---
        long_prompt = chat_prompt(tok, "Write a detailed, multi-section technical essay about the history of operating systems from 1960 to 2025, covering batch systems, Unix, microkernels, Linux, virtualization, and containers.")
        r_long = sr.generate_mtp(
            long_prompt, K=3, max_new_tokens=1900, eos_id=EOS_ID,
            sampled=True, temperature=1.0, top_p=1.0, min_p=0.005, seed=7,
        )
        gtoks = r_long["tokens"]
        ngrams = Counter(tuple(gtoks[i : i + 8]) for i in range(max(0, len(gtoks) - 7)))
        max_rep_8g = max(ngrams.values()) if ngrams else 0
        results["free_run_2k"] = {
            "gen_len": len(gtoks),
            "hit_eos": r_long["hit_eos"],
            "tok_per_s": r_long["tok_per_s"],
            "tok_per_cycle": r_long["tok_per_cycle"],
            "max_repeated_8gram": max_rep_8g,
            "no_degenerate_loop": (max_rep_8g < 15),
        }
        print(f"[Gate 4 Free-run 2K] len={len(gtoks)} eos={r_long['hit_eos']} {r_long['tok_per_s']:.1f} tok/s ({r_long['tok_per_cycle']:.2f}) max_rep_8g={max_rep_8g}", flush=True)

        sr.close()

    out_file.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
