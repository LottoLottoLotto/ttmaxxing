#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""LC1 Reviewer Gates (Items 1, 3, 4):
  1. 8,192-token sparse drift free-run (S_norm trajectory at 0..8192, NaN/Inf=0, tok/s <=2K vs 2K..8K)
  2. 4/4 model-card prompts (plain vs K=3 exactness, tok/cycle)
  3. 8K needle retrieval (8,192 tok prompt -> sparse top-2048 decode!)
  4. Measured MTP cycle cost & adaptive vs plain at 2K / 8K / 32K (Item 4)
  5. Measured runner B=1/2/4/8 aggregate tok/s at short (<=2K) AND sparse 8K context (Item 3)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List

import torch
import ttnn

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
sys.path.insert(0, "/home/ttuser/work/nemochonk")

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"

MODEL_CARD_PROMPTS = [
    ("capital", "What is the capital of France? Answer in one short sentence."),
    ("math", "Compute 37 * 43 step by step and give the final integer."),
    ("code", "Write a Python function fib(n) that returns the n-th Fibonacci number iteratively."),
    ("haiku", "Write a haiku about a quiet mountain stream in winter."),
]

FILLER_PARA = (
    "In distributed systems engineering, careful capacity planning, observability, "
    "and deterministic state machines are essential for predictable tail latency. "
    "Engineers monitor memory bandwidth, interconnect contention, and cache hit rates "
    "across every hardware tier to prevent unexpected regressions under load. "
)


def _s_norm_stats(runner: NemoChonkSpecRunner) -> dict:
    norms = []
    any_nan = False
    for mi in runner.gdp_ids:
        t = ttnn.to_torch(ttnn.get_device_tensors(runner.states[mi].S)[0]).float()
        if not torch.isfinite(t).all():
            any_nan = True
        norms.append(float(t.norm().item()))
    return {
        "min": round(min(norms), 3),
        "mean": round(sum(norms) / len(norms), 3),
        "max": round(max(norms), 3),
        "any_nan_inf": any_nan,
    }


def main() -> int:
    t_all = time.perf_counter()
    tok = FastTekkenV15(f"{MODEL_DIR}/tekken.json")
    out = {"precision": "bfp8", "max_seq_len": 33024}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=540.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33024, session=sess,
            use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES), q4_weights_path=Q4_WEIGHTS,
        )
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=33024, k1_cache_dir=K1_CACHE, use_bfp8=True,
        )
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=33024, verify_widths=(2, 4))

        # --- 1. 4/4 Model-Card Prompts (plain vs K=3 greedy exactness) ---
        mc_rows = []
        for name, q in MODEL_CARD_PROMPTS:
            pids = tok.format_chat([{"role": "user", "content": q}], reasoning_effort="low")
            # Plain
            runner.reset_states()
            cur = -1
            for pos, tid in enumerate(pids):
                cur, _ = runner.step_m1(tid, pos)
            plain_toks = [cur]
            for j in range(63):
                cur, _ = runner.step_m1(cur, len(pids) + j)
                plain_toks.append(cur)

            # K=3
            runner.reset_states()
            cur = -1
            for pos, tid in enumerate(pids):
                cur, _ = runner.step_m1(tid, pos)
            runner._set_mtp_h_from_m1()
            k3_toks = [cur]
            cycles = 0
            pos = len(pids)
            while len(k3_toks) < 64:
                d_toks = []
                d_in = cur
                for d_i in range(3):
                    dt = runner.step_mtp(d_in, pos - 1 + d_i)
                    d_toks.append(dt)
                    if d_i < 2:
                        runner._chain_mtp_h()
                        d_in = dt
                top1s, _ = runner.step_verify_M([cur] + d_toks, pos, 4)
                n_acc = 0
                for d_i in range(3):
                    if top1s[d_i] == d_toks[d_i]:
                        n_acc += 1
                    else:
                        break
                comm = d_toks[:n_acc] + [top1s[n_acc]]
                if n_acc < 3:
                    runner.rollback_gdp(n_acc)
                runner._set_mtp_h_from_verify(4, n_acc)
                k3_toks.extend(comm)
                pos += len(comm)
                cur = comm[-1]
                cycles += 1
            k3_toks = k3_toks[:64]
            exact = (plain_toks == k3_toks)
            mc_rows.append({
                "name": name, "exact": exact,
                "k3_tok_per_cyc": round(len(k3_toks) / max(cycles, 1), 3),
                "text_head": tok.decode(plain_toks[:24]),
            })
        out["model_card_4_of_4"] = {"all_exact": all(r["exact"] for r in mc_rows), "rows": mc_rows}
        print("[MODEL CARD]", json.dumps(out["model_card_4_of_4"]), flush=True)

        # --- 2. 8K Needle Retrieval (sparse top-2048 decode!) ---
        code = "SAPPHIRE-8192-OMEGA"
        needle_str = f"\n\nIMPORTANT SECRET FACT: The vault access code is {code}. Remember this exact code.\n\n"
        q_str = "\n\nQuestion: What is the vault access code mentioned above? Reply with the exact code only."
        n_paras = 140
        body = (FILLER_PARA * 70) + needle_str + (FILLER_PARA * 70) + q_str
        n_ids = tok.format_chat([{"role": "user", "content": body}], reasoning_effort="low")
        runner.reset_states()
        t_np0 = time.perf_counter()
        _, _ = runner.prefill_chunked_suffix(n_ids[:-1], chunk_size=2048, compute_logits=False)
        t_pf = time.perf_counter() - t_np0
        cur, _ = runner.step_m1(n_ids[-1], len(n_ids) - 1)
        ntoks = [cur]
        for j in range(47):
            cur, _ = runner.step_m1(cur, len(n_ids) + j)
            ntoks.append(cur)
        ntext = tok.decode(ntoks)
        out["needle_8k"] = {
            "prompt_tokens": len(n_ids),
            "prefill_s": round(t_pf, 3),
            "found": (code in ntext),
            "answer": ntext[:120],
        }
        print("[NEEDLE 8K]", json.dumps(out["needle_8k"]), flush=True)

        # --- 3. Measured Plain vs K=1 vs K=3 cycle cost at 2K / 8K / 32K (Item 4) ---
        depth_rows = {}
        for label, target_pos in [("2K", 1500), ("8K", 7000), ("32K", 30000)]:
            runner.reset_states()
            # Fast dummy prompt prefill? Just step/prefill synthetic real tokens to target_pos
            p_ids = ([1] + tok.encode_text(FILLER_PARA) * ((target_pos // 40) + 2))[:target_pos]
            runner.prefill_chunked_suffix(p_ids, chunk_size=2048, compute_logits=False)
            # Plain M=1 (16 steps)
            t0 = time.perf_counter()
            cur = p_ids[-1]
            for j in range(16):
                cur, _ = runner.step_m1(cur, target_pos + j)
            ttnn.synchronize_device(md)
            m1_ms = (time.perf_counter() - t0) * 1000.0 / 16.0

            # Verify M=2 + 1 MTP draft (8 cycles)
            runner._set_mtp_h_from_m1()
            t0 = time.perf_counter()
            for j in range(8):
                dt = runner.step_mtp(cur, target_pos + 16 + j - 1)
                runner.step_verify_M([cur, dt], target_pos + 16 + j, 2)
                runner.rollback_gdp(0)
                runner._set_mtp_h_from_verify(2, 0)
            ttnn.synchronize_device(md)
            k1_cyc_ms = (time.perf_counter() - t0) * 1000.0 / 8.0

            # Verify M=4 + 3 MTP drafts (8 cycles)
            t0 = time.perf_counter()
            for j in range(8):
                ds = []
                di = cur
                for k in range(3):
                    dt = runner.step_mtp(di, target_pos + 24 + j - 1 + k)
                    ds.append(dt)
                    if k < 2:
                        runner._chain_mtp_h()
                        di = dt
                runner.step_verify_M([cur] + ds, target_pos + 24 + j, 4)
                runner.rollback_gdp(0)
                runner._set_mtp_h_from_verify(4, 0)
            ttnn.synchronize_device(md)
            k3_cyc_ms = (time.perf_counter() - t0) * 1000.0 / 8.0

            # Break-even acceptance rates for K=1 (1 + p1 tok/cyc) and K=3 (avg ~2.3 tok/cyc)
            depth_rows[label] = {
                "pos": target_pos,
                "plain_m1_ms": round(m1_ms, 2),
                "plain_tok_s": round(1000.0 / m1_ms, 2),
                "k1_cyc_ms": round(k1_cyc_ms, 2),
                "k1_proj_tok_s_at_1p67": round(1670.0 / k1_cyc_ms, 2),
                "k3_cyc_ms": round(k3_cyc_ms, 2),
                "k3_proj_tok_s_at_2p30": round(2300.0 / k3_cyc_ms, 2),
                "k1_faster_than_plain": (1670.0 / k1_cyc_ms) > (1000.0 / m1_ms),
                "k3_faster_than_plain": (2300.0 / k3_cyc_ms) > (1000.0 / m1_ms),
            }
            print(f"[DEPTH {label}]", json.dumps(depth_rows[label]), flush=True)
        out["mtp_crossover_by_depth"] = depth_rows

        # --- 4. 8,192-Token Sparse Drift Free-Run ---
        runner.reset_states()
        p_drift = tok.format_chat([{"role": "user", "content": "Write a comprehensive technical monograph on distributed consensus algorithms, covering Paxos, Raft, PBFT, and HotStuff in detail."}], reasoning_effort="low")
        cur = -1
        for pos, tid in enumerate(p_drift):
            cur, _ = runner.step_m1(tid, pos)
        snorm_traj = {"prompt_end": _s_norm_stats(runner)}
        ckpts = {512, 1024, 2048, 3072, 4096, 6144, 8192}
        t_s0 = time.perf_counter()
        t_2k = None
        any_nan = False
        pos = len(p_drift)
        n_gen = 8192 - pos
        for j in range(n_gen):
            cur, _ = runner.step_m1(cur, pos)
            pos += 1
            if pos == 2048:
                ttnn.synchronize_device(md)
                t_2k = time.perf_counter()
            if pos in ckpts:
                ttnn.synchronize_device(md)
                st_s = _s_norm_stats(runner)
                snorm_traj[str(pos)] = st_s
                any_nan = any_nan or st_s["any_nan_inf"]
        ttnn.synchronize_device(md)
        t_end = time.perf_counter()
        short_toks = 2048 - len(p_drift)
        long_toks = 8192 - 2048
        out["drift_8192_sparse"] = {
            "prompt_tokens": len(p_drift),
            "generated_tokens": n_gen,
            "tok_s_le_2048": round(short_toks / max((t_2k - t_s0), 1e-6), 2) if t_2k else None,
            "tok_s_2048_to_8192": round(long_toks / max((t_end - t_2k), 1e-6), 2) if t_2k else None,
            "tok_s_overall": round(n_gen / max(t_end - t_s0, 1e-6), 2),
            "any_nan_inf": any_nan,
            "s_norm_trajectory": snorm_traj,
            "pass": (not any_nan),
        }
        print("[DRIFT 8192]", json.dumps(out["drift_8192_sparse"]), flush=True)

        # Release spec_runner traces before opening BatchedRunner for Item 3
        sess.release_all_traces()
        # --- 5. Item 3: Runner B=2/4/8 aggregate tok/s at short (<=2K) AND sparse 8K ---
        br = NemoChonkBatchedRunner(model, sess, max_slots=8, slot_ctx_len=8192, batch_buckets=(2, 4, 8))
        batched_rows = {}
        for ctx_label, pos_val in [("short_512", 512), ("sparse_6000", 6000)]:
            batched_rows[ctx_label] = {}
            for B in (2, 4, 8):
                sids = list(range(B))
                toks_in = [100 + b for b in range(B)]
                poss = [pos_val + b for b in range(B)]
                # Warmup step (ensures trace for kv_tier)
                br.step_batched(B, sids, toks_in, poss)
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                for j in range(16):
                    br.step_batched(B, sids, toks_in, [p + 1 + j for p in poss])
                ttnn.synchronize_device(md)
                ms = (time.perf_counter() - t0) * 1000.0 / 16.0
                batched_rows[ctx_label][f"B{B}"] = {
                    "ms_step": round(ms, 2),
                    "per_stream_tok_s": round(1000.0 / ms, 2),
                    "agg_tok_s": round(B * 1000.0 / ms, 2),
                }
        br.close()
        out["batched_runner_sparse"] = batched_rows
        print("[BATCHED RUNNER]", json.dumps(batched_rows), flush=True)

        out["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        out["all_pass"] = (
            out["model_card_4_of_4"]["all_exact"]
            and out["needle_8k"]["found"]
            and out["drift_8192_sparse"]["pass"]
        )
        Path("/home/ttuser/work/nemochonk/raw/lc1_missing_gates.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"=== LC1 MISSING GATES all_pass={out['all_pass']} ({out['elapsed_s']}s) ===", flush=True)
        return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
