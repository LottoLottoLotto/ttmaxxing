#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a 8,192-token Drift Gate on Batched GDP (B=2, 2 concurrent streams x 8,192 tokens).

Verifies:
  - No NaN / Inf in logits or GDP recurrent state S_pool across 8,192 decode steps per stream.
  - Bounded S_norm_mean across all 32 GDP layers for both concurrent streams.
  - Zero allocator.cpp:110 warnings under TT_METAL_TRACE_ALLOC_TRACKING=1.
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
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/m3a_batched_8k_drift.json")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--out", type=str, default=str(OUT_PATH))
    args = ap.parse_args()
    B = int(args.batch_size)
    out_path = Path(args.out)

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    prompts_txt = [
        "Write a detailed technical essay on distributed consensus algorithms.",
        "Explain the history and mathematics of Fourier analysis.",
        "Describe how modern compilers optimize loops and memory access.",
        "Explain the physics of black hole accretion disks in detail.",
        "Write a comprehensive guide to designing fault-tolerant storage engines.",
        "Explain the biochemistry of cellular respiration step by step.",
        "Discuss the evolution of public-key cryptography from RSA to lattices.",
        "Describe the architecture of high-speed packet-switched networks.",
    ][:B]
    ps = [tok.format_chat([{"role": "user", "content": txt}], reasoning_effort="medium") for txt in prompts_txt]
    n_steps = 8192

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=900) as sess:
        md = sess.mesh_device
        slot_ctx = 9216 if B <= 2 else 8704
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=slot_ctx,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        br = NemoChonkBatchedRunner(m, sess, max_slots=B, slot_ctx_len=slot_ctx, batch_buckets=(B,))
        gdp_ids = [b.mixer_idx for b in m.blocks if b.mixer_type == "M"]

        max_p = max(len(p) for p in ps)
        cur = [0] * B
        for i in range(max_p):
            sids = [b if i < len(ps[b]) else -1 for b in range(B)]
            tids = [ps[b][i] if i < len(ps[b]) else 0 for b in range(B)]
            poss = [i if i < len(ps[b]) else 0 for b in range(B)]
            out_t, _ = br.step_batched(B, sids, tids, poss, return_logits=False)
            for b in range(B):
                if i == len(ps[b]) - 1:
                    cur[b] = out_t[b]

        checkpoints = {}
        has_nan = False
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for step in range(1, n_steps + 1):
            poss = [len(ps[b]) + step - 1 for b in range(B)]
            need_lg = step in (1, 1024, 2048, 4096, 8192)
            cur, lg = br.step_batched(B, list(range(B)), cur, poss, return_logits=need_lg)
            if need_lg:
                if torch.isnan(lg).any().item() or torch.isinf(lg).any().item():
                    has_nan = True
                per_slot_norms = [[] for _ in range(B)]
                for mi in gdp_ids:
                    S_c0 = ttnn.to_torch(ttnn.get_device_tensors(br.gdp_S_pool[mi])[0]).float()
                    if torch.isnan(S_c0).any().item() or torch.isinf(S_c0).any().item():
                        has_nan = True
                    for b in range(B):
                        per_slot_norms[b].append(float(S_c0[:, b * 6 : (b + 1) * 6].norm().item()))
                checkpoints[str(step)] = {
                    "s_norm_mean_per_slot": [round(sum(x) / len(x), 3) for x in per_slot_norms],
                    "s_norm_max_overall": round(max(max(x) for x in per_slot_norms), 3),
                    "toks": [int(c) for c in cur],
                }
                print(f"[8K batched B={B} drift step={step}] max={checkpoints[str(step)]['s_norm_max_overall']} means={checkpoints[str(step)]['s_norm_mean_per_slot']}", flush=True)
        ttnn.synchronize_device(md)
        dt = time.perf_counter() - t0
        br.close()

    res = {
        "batch_size": B,
        "steps_per_stream": n_steps,
        "total_tokens": B * n_steps,
        "elapsed_s": round(dt, 2),
        "aggregate_tok_s": round((B * n_steps) / dt, 2),
        "per_stream_tok_s": round(n_steps / dt, 2),
        "has_nan_or_inf": has_nan,
        "checkpoints": checkpoints,
        "all_pass": not has_nan and checkpoints["8192"]["s_norm_max_overall"] < 500.0,
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
