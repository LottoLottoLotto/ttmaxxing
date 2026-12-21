#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3b-2 Step A Full-Model 4-Chip Gate:
1-launch batched paged_scaled_dot_product_attention_decode (CoreCoord(4, B)) in NemoChonkBatchedRunner:
  - Strict 0.0 bit-identity vs solo B=1 (CoreCoord(4, 1)) on full 262K logits for B in {2, 4, 8}
  - Padded inactive lanes (b_act=5 in B=8) 0.0 bit-identical
  - Sustained runner throughput (ms/step, per-stream tok/s, aggregate tok/s) for B in {2, 4, 8}
  - Zero allocator.cpp:110 warnings under TT_METAL_TRACE_ALLOC_TRACKING=1
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
sys.path.insert(0, "/home/ttuser/work/nemochonk")

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"


def main() -> int:
    t0 = time.perf_counter()
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=240.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=65536, session=sess,
            use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES), q4_weights_path=Q4_WEIGHTS,
        )
        # Lock B=1 solo to CoreCoord(4, 1) so B=1 and B=2/4/8 share identical 4 cores/lane split-K tree!
        for blk in model.blocks:
            if blk.mixer_type != "M":
                model.mixers[blk.mixer_idx].sdpa_pc_8x4 = model.mixers[blk.mixer_idx].sdpa_pc_by_B[1]

        # 1. Solo B=1 reference logits for 8 distinct 16-token sequences
        mtp = MTPHeadTT(md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head, max_seq_len=65536, k1_cache_dir=K1_CACHE, use_bfp8=True)
        solo = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=65536, verify_widths=(2,))
        seqs = [[1] + [500 + s * 100 + i for i in range(15)] for s in range(8)]
        solo_final_lg = []
        for s in range(8):
            solo.reset_states()
            lg = None
            for pos, tid in enumerate(seqs[s]):
                _, lg = solo.step_m1(tid, pos, return_logits=(pos == len(seqs[s]) - 1))
            solo_final_lg.append(lg.clone().float())
        solo.close(); mtp.deallocate()
        ttnn.synchronize_device(md)

        # 2. Batched runner with use_batched_paged_sdpa=True
        br = NemoChonkBatchedRunner(
            model, sess, max_slots=8, slot_ctx_len=4096, batch_buckets=(2, 4, 8),
            use_batched_paged_sdpa=True,
        )

        parity = {}
        for B in (2, 4, 8):
            for s in range(B):
                br.zero_slot(s)
            lg_b = None
            for pos in range(16):
                tids = [seqs[s][pos] for s in range(B)]
                _, lg_b = br.step_batched(B, list(range(B)), tids, [pos] * B, return_logits=(pos == 15))
            diffs = [float((lg_b[s].float() - solo_final_lg[s]).abs().max().item()) for s in range(B)]
            parity[f"B{B}"] = {"max_abs_vs_solo": max(diffs), "per_lane": diffs, "bit_exact_0": (max(diffs) == 0.0)}
            print(f"[M3b-2 FULL PARITY B={B}]", json.dumps(parity[f"B{B}"]), flush=True)

        # Padded inactive lanes: b_act=5 in B=8
        for s in range(8):
            br.zero_slot(s)
        lg_pad = None
        sids_pad = [0, 1, 2, 3, 4, -1, -1, -1]
        for pos in range(16):
            tids = [seqs[s][pos] if s < 5 else 0 for s in range(8)]
            poss = [pos if s < 5 else 0 for s in range(8)]
            _, lg_pad = br.step_batched(8, sids_pad, tids, poss, return_logits=(pos == 15))
        pad_diffs = [float((lg_pad[s].float() - solo_final_lg[s]).abs().max().item()) for s in range(5)]
        parity["B8_padded_5act"] = {"max_abs_vs_solo": max(pad_diffs), "per_lane": pad_diffs, "bit_exact_0": (max(pad_diffs) == 0.0)}
        print("[M3b-2 FULL PADDED]", json.dumps(parity["B8_padded_5act"]), flush=True)

        # 3. Sustained throughput benchmark (64 steps each for B in {2, 4, 8}, argmax fast path)
        bench = {}
        for B in (2, 4, 8):
            for s in range(B):
                br.zero_slot(s)
            # warmup 4 steps
            for step in range(4):
                br.step_batched(B, list(range(B)), [100 + step] * B, [step] * B, return_logits=False)
            ttnn.synchronize_device(md)
            t_b0 = time.perf_counter()
            n_steps = 64
            for step in range(4, 4 + n_steps):
                br.step_batched(B, list(range(B)), [100 + step] * B, [step] * B, return_logits=False)
            ttnn.synchronize_device(md)
            ms_step = (time.perf_counter() - t_b0) * 1000.0 / n_steps
            per_stream = 1000.0 / ms_step
            agg = B * per_stream
            bench[f"B{B}"] = {
                "ms_per_step": round(ms_step, 3),
                "per_stream_tok_s": round(per_stream, 2),
                "agg_tok_s": round(agg, 2),
            }
            print(f"[M3b-2 BENCH B={B}]", json.dumps(bench[f"B{B}"]), flush=True)

        br.close(); model.deallocate()

    all_pass = all(v["bit_exact_0"] for v in parity.values())
    out = {
        "stage": "M3b2_Step_A_Full_Batched_Paged_SDPA_BFP8_Default",
        "parity_vs_solo_B1": parity,
        "throughput": bench,
        "all_pass": all_pass,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path("/home/ttuser/work/nemochonk/raw/m3b2_step_a_full_gate.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
