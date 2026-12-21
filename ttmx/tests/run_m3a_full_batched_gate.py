#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Step 4 Full-Model Batched Decode Gate (B in {2, 4, 8}, 4 Blackhole chips, TP=4).

Verifies on the real 95B NemoChonk model (TT_METAL_TRACE_ALLOC_TRACKING=1):
  1. Strict 0.0 bit-identity on FULL-VOCAB FP32 logits ([262,144]) vs solo B=1 across:
     - B=2 (lane 0 & lane 1 with distinct prompts & lengths)
     - B=4 (lane 0 & lane 3 with distinct prompts & lengths)
     - B=8 (lane 0 & lane 7 with distinct prompts & lengths)
     - Padded lane (B=4 with 3 active + 1 inactive slot_id=-1)
     - Mid-stream neighbour finish & zero_slot() DRAM readback == 0.0
  2. Traced decode throughput & scaling for B in {1, 2, 4, 8} (ms/step, per-stream & aggregate tok/s).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/m3a_full_batched_gate.json")

PROMPTS = [
    "Explain why TCP uses a 3-way handshake.",
    "Write a Python function to compute the nth Fibonacci number.",
    "What is the capital of France?",
    "Solve for x: 3x + 7 = 22.",
    "List three differences between processes and threads.",
    "Explain how a hash table resolves collisions.",
    "What causes ocean tides on Earth?",
    "Summarize the difference between BFS and DFS.",
]


BFP8_CLASSES = {"lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn", "dsa_proj", "latent_proj", "gdp_wo", "router_gate"}
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4h", action="store_true")
    ap.add_argument("--out", type=str, default=str(OUT_PATH))
    args = ap.parse_args()
    out_path = Path(args.out)

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    prompt_ids = [tok.format_chat([{"role": "user", "content": p}], reasoning_effort="medium") for p in PROMPTS]
    n_steps = 8

    res: dict = {"build": "q4h_bfp8_nonexpert" if args.q4h else "release", "prompts": len(PROMPTS), "n_steps": n_steps, "bit_identity": {}, "throughput": {}}
    all_pass = True

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=480) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=BFP8_CLASSES if args.q4h else None,
            q4_weights_path=Q4_WEIGHTS if args.q4h else None,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2,))

        # 1. Collect solo B=1 reference logits & tokens for all 8 prompts (8 decode steps each)
        solo_toks = []
        solo_logits = []  # [prompt][step] -> [262144] FP32
        solo_first = []
        for idx, pids in enumerate(prompt_ids):
            sr.reset_states()
            cur = -1
            for pos, tid in enumerate(pids):
                cur, _ = sr.step_m1(tid, pos, return_logits=False)
            solo_first.append(cur)
            t_seq = [cur]
            l_seq = []
            for s in range(n_steps):
                nxt, lg = sr.step_m1(t_seq[-1], len(pids) + s, return_logits=True)
                t_seq.append(nxt)
                l_seq.append(lg.float().clone())
            solo_toks.append(t_seq)
            solo_logits.append(l_seq)

        # Warm solo B=1 throughput (32 steps, no host logit D2H)
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(prompt_ids[0]):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for s in range(32):
            cur, _ = sr.step_m1(cur, len(prompt_ids[0]) + s, return_logits=False)
        ttnn.synchronize_device(md)
        b1_ms = (time.perf_counter() - t0) * 1000.0 / 32.0
        res["throughput"]["B1"] = {
            "ms_per_step": round(b1_ms, 3),
            "per_stream_tok_s": round(1000.0 / b1_ms, 2),
            "aggregate_tok_s": round(1000.0 / b1_ms, 2),
        }

        # Release solo traces before capturing batched traces (keep model weights & states!)
        sr.close()

        # 2. Initialize BatchedDecodeRunner (B in {2, 4, 8}, max_slots=8, slot_ctx_len=2048)
        br = NemoChonkBatchedRunner(m, sess, max_slots=8, slot_ctx_len=2048, batch_buckets=(2, 4, 8))

        def prefill_into_slot(slot: int, pids: list[int]):
            # Prefill lane `slot` inside B=8 with all other lanes padded (-1) so both GDP pool[slot]
            # and DSA dsa_states[slot] match solo B=1 bit-for-bit!
            br.zero_slot(slot)
            sids = [-1] * 8
            sids[slot] = slot
            last_tok = -1
            for pos, tid in enumerate(pids):
                toks_in = [0] * 8
                poss_in = [0] * 8
                toks_in[slot] = tid
                poss_in[slot] = pos
                toks_out, _ = br.step_batched(8, sids, toks_in, poss_in, return_logits=False)
                last_tok = toks_out[slot]
            return last_tok

        # 3. Verify strict 0.0 bit-identity for B in {2, 4, 8}
        for B in (2, 4, 8):
            cur_toks = []
            for b in range(B):
                ft = prefill_into_slot(b, prompt_ids[b])
                cur_toks.append(ft)
            max_diff_all = 0.0
            lane0_max = 0.0
            lane_last_max = 0.0
            toks_exact = True
            for s in range(n_steps):
                positions = [len(prompt_ids[b]) + s for b in range(B)]
                nxt_toks, lgs = br.step_batched(B, list(range(B)), cur_toks, positions, return_logits=True)
                for b in range(B):
                    d = float((lgs[b] - solo_logits[b][s]).abs().max().item())
                    max_diff_all = max(max_diff_all, d)
                    if b == 0:
                        lane0_max = max(lane0_max, d)
                    if b == B - 1:
                        lane_last_max = max(lane_last_max, d)
                    if nxt_toks[b] != solo_toks[b][s + 1]:
                        toks_exact = False
                cur_toks = nxt_toks
            ok = (max_diff_all == 0.0 and toks_exact)
            all_pass = all_pass and ok
            res["bit_identity"][f"B{B}"] = {
                "max_abs_all_lanes": max_diff_all,
                "lane0_max_abs": lane0_max,
                f"lane{B-1}_max_abs": lane_last_max,
                "tokens_exact": toks_exact,
                "pass": ok,
            }
            print(f"[M3a B={B}] max_abs={max_diff_all} lane0={lane0_max} lane{B-1}={lane_last_max} exact={toks_exact}", flush=True)

            # Warmed throughput (32 steps; trace-only timing excluding host logit D2H)
            vb = br.bufs[B]
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            for _ in range(32):
                sess.execute_trace(br._trace_names[B], blocking=False)
            ttnn.synchronize_device(md)
            b_ms = (time.perf_counter() - t0) * 1000.0 / 32.0
            res["throughput"][f"B{B}"] = {
                "ms_per_step": round(b_ms, 3),
                "per_stream_tok_s": round(1000.0 / b_ms, 2),
                "aggregate_tok_s": round(B * 1000.0 / b_ms, 2),
                "speedup_vs_B1": round((B * b1_ms) / b_ms, 2),
            }
            print(f"[M3a B={B} speed] {b_ms:.3f} ms/step -> {1000.0/b_ms:.2f} tok/s/stream, {B*1000.0/b_ms:.2f} agg tok/s", flush=True)

        # 4. Padded lane + mid-stream neighbour finish + DRAM zeroing readback test (B=4, drop slot 2 at step 4)
        cur4 = [prefill_into_slot(b, prompt_ids[b]) for b in range(4)]
        drop_max_diff = 0.0
        zero_S_max = 0.0
        zero_C_max = 0.0
        zero_K_max = 0.0
        for s in range(n_steps):
            if s == 4:
                br.zero_slot(2)
                # Verify DRAM zeroing readback on slot 2!
                first_gdp = next(b.mixer_idx for b in m.blocks if b.mixer_type == "M")
                first_dsa = next(b.mixer_idx for b in m.blocks if b.mixer_type != "M")
                S2 = ttnn.to_torch(ttnn.get_device_tensors(br.gdp_S_pool[first_gdp])[0])[:, 12:18].float()
                C2 = ttnn.to_torch(ttnn.get_device_tensors(br.gdp_conv_pool[first_gdp])[0])[:, 12:18].float()
                K2 = ttnn.to_torch(ttnn.get_device_tensors(br.dsa_states[2][first_dsa].k_cache_paged)[0]).float()
                zero_S_max = float(S2.abs().max().item())
                zero_C_max = float(C2.abs().max().item())
                zero_K_max = float(K2.abs().max().item())
            sids = [0, 1, -1, 3] if s >= 4 else [0, 1, 2, 3]
            positions = [len(prompt_ids[b]) + s for b in range(4)]
            nxt4, lgs4 = br.step_batched(4, sids, cur4, positions, return_logits=True)
            for b in (0, 1, 3):
                drop_max_diff = max(drop_max_diff, float((lgs4[b] - solo_logits[b][s]).abs().max().item()))
            cur4 = nxt4

        ok_drop = (drop_max_diff == 0.0 and zero_S_max == 0.0 and zero_C_max == 0.0 and zero_K_max == 0.0)
        all_pass = all_pass and ok_drop
        res["midstream_drop_and_zeroing"] = {
            "remaining_lanes_max_abs": drop_max_diff,
            "zero_S_max_abs": zero_S_max,
            "zero_conv_max_abs": zero_C_max,
            "zero_K_max_abs": zero_K_max,
            "pass": ok_drop,
        }
        br.close()

    res["all_pass"] = all_pass
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
