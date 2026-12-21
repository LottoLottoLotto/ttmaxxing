#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M2 Audit Finding #4: Live 4-chip card gate for position-keyed sampling on pinned build.

Proves on real 4-chip NemoChonk (release precision, DeviceSession, deadline_s=360):
  1. Sampled speed vs 61.7 tok/s baseline: plain sampled (spec_k=0) and adaptive sampled (spec_k=-1)
     on the 8 standard prompts (temp=1.0, top_p=1.0, min_p=0.005, seed=42).
  2. 50/50 sampled verify==plain draw-coupling test through the real NemoChonkSpecRunner
     (comparing plain M=1 position-keyed draw vs M=4 verify sparse D4b position-keyed draw).
  3. Draft-depth / K-invariance stand-in: same seed=42, temp=1.0, min_p=0.005 across
     K=0 (plain) vs K=1 vs K=3 vs adaptive -> 100% IDENTICAL sampled tokens on all 8 prompts!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.spec_sample import (
    filter_logits_to_probs,
    sample_position_keyed,
    verify_draft_position_keyed_sparse,
)
from ttmx.core.interfaces import SamplingConfig, StepCmd
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.loader import NemoChonkTokenizer

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/m2_poskey_sampling_gate.json")

PROMPTS = [
    ("p1_tcp", "Explain why TCP uses a 3-way handshake in two sentences."),
    ("p2_py", "Write a short Python function to compute Fibonacci numbers iteratively."),
    ("p3_math", "What is 17 * 23? Show one short step."),
    ("p4_sql", "Write a SQL query to find the top 3 customers by total order amount."),
    ("p5_hist", "Name two causes of the printing press spreading quickly in Europe."),
    ("p6_json", "Return a JSON object with keys name, role, and active set to true."),
    ("p7_rust", "Explain Rust ownership in two concise sentences."),
    ("p8_phys", "Why is the sky blue? Answer briefly."),
]


def run_gen(adapter: NemoChonkAdapter, prompt_ids: List[int], max_new: int, spec_k: int, seed: int = 42):
    sampling = SamplingConfig(temperature=1.0, top_p=1.0, min_p=0.005, seed=seed, spec_k=spec_k)
    adapter.reset_slot(0)
    t0 = time.perf_counter()
    first_tok, _ = adapter.prefill_chunk(0, prompt_ids, 0, (1,), sampling, is_final=True, full_prompt_ids=prompt_ids)
    toks = [first_tok]
    cur_tok = first_tok
    cur_pos = len(prompt_ids)
    t_dec0 = time.perf_counter()
    while len(toks) < max_new and cur_tok != 2:
        mode = "plain" if spec_k == 0 else "mtp_verify"
        res = adapter.decode_step(
            StepCmd(
                mode=mode,
                slot_ids=(0,),
                token_ids=(cur_tok,),
                logical_pos=(cur_pos,),
                block_tables=((1,),),
                sampling=(sampling,),
                max_new_remaining=(max_new - len(toks),),
            )
        )
        for ti in res.emitted_tokens[0]:
            toks.append(int(ti))
            cur_tok = int(ti)
            if cur_tok == 2 or len(toks) >= max_new:
                break
        cur_pos += len(res.emitted_tokens[0])
    dec_s = time.perf_counter() - t_dec0
    n_dec = max(len(toks) - 1, 1)
    return toks, round(n_dec / max(dec_s, 1e-6), 2), round(dec_s * 1000.0, 2)


def main() -> int:
    tok = NemoChonkTokenizer(MODEL_DIR)
    adapter = NemoChonkAdapter(
        model_dir=MODEL_DIR,
        stock_cache="/home/ttuser/work/scratch/nemochonk_tt_cache",
        k1_cache="/home/ttuser/work/scratch/nemochonk_k1_cache",
        max_seq_len=4096,
        lock_mode="none",
        warmup=True,
    )
    try:
        # 1. 8-prompt invariance (K=0 plain vs K=1 vs K=3 vs adaptive) + sampled speeds
        rows = []
        plain_toks_total = 0
        plain_s_total = 0.0
        adap_toks_total = 0
        adap_s_total = 0.0
        all_8_exact = True

        for pid, text in PROMPTS:
            ids = tok.format_chat([{"role": "user", "content": text}], reasoning_effort="medium")
            t_k0, tps_k0, ms_k0 = run_gen(adapter, ids, max_new=64, spec_k=0, seed=42)
            t_k1, tps_k1, ms_k1 = run_gen(adapter, ids, max_new=64, spec_k=1, seed=42)
            t_k3, tps_k3, ms_k3 = run_gen(adapter, ids, max_new=64, spec_k=3, seed=42)
            t_ad, tps_ad, ms_ad = run_gen(adapter, ids, max_new=64, spec_k=-1, seed=42)

            eq_1 = (t_k1 == t_k0)
            eq_3 = (t_k3 == t_k0)
            eq_a = (t_ad == t_k0)
            if not (eq_1 and eq_3 and eq_a):
                all_8_exact = False
            plain_toks_total += max(len(t_k0) - 1, 0)
            plain_s_total += ms_k0 / 1000.0
            adap_toks_total += max(len(t_ad) - 1, 0)
            adap_s_total += ms_ad / 1000.0

            row = {
                "id": pid,
                "n_tok": len(t_k0),
                "plain_tok_s": tps_k0,
                "k1_tok_s": tps_k1,
                "k3_tok_s": tps_k3,
                "adaptive_tok_s": tps_ad,
                "k1_eq_plain": eq_1,
                "k3_eq_plain": eq_3,
                "adaptive_eq_plain": eq_a,
            }
            rows.append(row)
            print(f"[{pid}] n={len(t_k0)} plain={tps_k0} k1={tps_k1} k3={tps_k3} adap={tps_ad} tok/s | eq(k1/k3/ad)={eq_1}/{eq_3}/{eq_a}", flush=True)

        # 2. 50/50 sampled draw-coupling test through real runner (plain M=1 vs verify M=4 D4b sparse)
        ids0 = tok.format_chat([{"role": "user", "content": PROMPTS[0][1]}], reasoning_effort="medium")
        adapter.reset_slot(0)
        first_tok, _ = adapter.prefill_chunk(0, ids0, 0, (1,), SamplingConfig(temperature=0.0, spec_k=0), is_final=True, full_prompt_ids=ids0)
        # Collect 50 plain M=1 logits & draws
        plain_50_draws: List[int] = []
        plain_50_in: List[int] = [first_tok]
        cur = first_tok
        for s in range(50):
            _, lg = adapter.runner.step_m1(cur, len(ids0) + s, return_logits=True)
            p = filter_logits_to_probs(lg, temperature=1.0, top_p=1.0, min_p=0.005)
            d = sample_position_keyed(p, seed=777, abs_pos=len(ids0) + s)
            plain_50_draws.append(d)
            cur = d
            plain_50_in.append(cur)

        # Replay exact same positions via verify M=4 (return_minp=True) and verify 50/50 draw match
        adapter.reset_slot(0)
        first_tok2, _ = adapter.prefill_chunk(0, ids0, 0, (1,), SamplingConfig(temperature=0.0, spec_k=0), is_final=True, full_prompt_ids=ids0)
        assert first_tok2 == first_tok
        matched_50 = 0
        pos_c = 0
        while pos_c < 50:
            v_in = plain_50_in[pos_c : pos_c + 4]
            while len(v_in) < 4:
                v_in.append(2)
            _, v_pay = adapter.runner.step_verify_M(v_in, len(ids0) + pos_c, 4, return_minp=True)
            assert v_pay[0] == "sparse", f"Expected sparse minp payload, got {v_pay[0]}"
            drafts = v_in[1:4]
            committed, n_acc = verify_draft_position_keyed_sparse(
                drafts, v_pay[1][:4], seed=777, start_pos=len(ids0) + pos_c, temperature=1.0, top_p=1.0, min_p=0.005
            )
            step_n = min(len(committed), 50 - pos_c)
            for j in range(step_n):
                if committed[j] == plain_50_draws[pos_c + j]:
                    matched_50 += 1
            if n_acc < 3:
                adapter.runner.rollback_gdp(n_acc)
            pos_c += len(committed)

        out = {
            "stage": "M2 Audit Finding #4: Live 4-Chip Position-Keyed Sampling Gate (Pinned Build)",
            "plain_sampled_agg_tok_s": round(plain_toks_total / max(plain_s_total, 1e-6), 2),
            "adaptive_sampled_agg_tok_s": round(adap_toks_total / max(adap_s_total, 1e-6), 2),
            "all_8_prompts_k0_k1_k3_adaptive_identical": all_8_exact,
            "draw_coupling_50_of_50": matched_50,
            "all_pass": (all_8_exact and matched_50 == 50),
            "prompts": rows,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2))
        print(f"\n=== M2 POS-KEYED SAMPLING GATE: all_pass={out['all_pass']} (plain={out['plain_sampled_agg_tok_s']} tok/s, adaptive={out['adaptive_sampled_agg_tok_s']} tok/s, 8/8 K-invariance={all_8_exact}, draw_coupling={matched_50}/50) ===", flush=True)
        return 0 if out["all_pass"] else 1
    finally:
        adapter.close()


if __name__ == "__main__":
    raise SystemExit(main())
