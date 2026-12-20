#!/usr/bin/env python3
"""Capture held-out routed activations (z_bf16, topk_ids) from eval_set_v2.json (100 prompts, 20,446 tok)
for 3 representative MoE layers (early=5, mid=34, late=66) on the 4 Blackhole chips (~2 min).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
EVAL_V2_PATH = Path("/home/ttuser/work/nemochonk/quant/eval_set_v2.json")
OUT_DIR = Path("/home/ttuser/work/scratch/eval_v2_acts_3L")
TARGET_LAYERS = {5, 34, 66}


def main():
    torch.set_num_threads(1)
    prompts = json.loads(EVAL_V2_PATH.read_text())["prompts"]
    total_tok = sum(len(p["token_ids"]) for p in prompts)
    os.makedirs(OUT_DIR, exist_ok=True)

    z_bufs = {fi: torch.empty((total_tok, 768), dtype=torch.bfloat16) for fi in TARGET_LAYERS}
    tk_bufs = {fi: torch.empty((total_tok, 10), dtype=torch.int16) for fi in TARGET_LAYERS}
    counts = {fi: torch.zeros((512,), dtype=torch.int64) for fi in TARGET_LAYERS}
    cur_off = [0]

    def hook(kind, layer_idx, *args):
        if kind != "moe" or layer_idx not in TARGET_LAYERS:
            return
        _sc, z_h, topk_ids, _rlat = args
        n = z_h.shape[0]
        s0 = cur_off[0]
        z_bufs[layer_idx][s0 : s0 + n] = z_h.to(torch.bfloat16)
        tk_bufs[layer_idx][s0 : s0 + n] = topk_ids.to(torch.int16)
        counts[layer_idx].add_(torch.bincount(topk_ids.reshape(-1).long(), minlength=512))

    t0 = time.perf_counter()
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=420.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=512,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        t_cap = time.perf_counter()
        for pi, p in enumerate(prompts):
            sess.check_health(f"p_{pi}")
            tids = [int(x) for x in p["token_ids"]]
            st = model.init_states(max_seq_len=512)
            _ = prefill_chunked(
                model, tids, st, chunk_size=256, session=sess,
                sync_final_device_state=False, use_k3=True, hessian_hook=hook,
            )
            model.free_states(st)
            cur_off[0] += len(tids)
            if (pi + 1) % 25 == 0 or (pi + 1) == len(prompts):
                print(f"[{pi+1:3d}/{len(prompts)}] {cur_off[0]}/{total_tok} tok ({time.perf_counter()-t_cap:.1f}s)", flush=True)

    for fi in sorted(TARGET_LAYERS):
        out_p = OUT_DIR / f"layer_{fi:02d}.pt"
        torch.save({"layer_idx": fi, "z_bf16": z_bufs[fi], "topk_ids": tk_bufs[fi], "expert_counts": counts[fi]}, out_p)
        print(f"Saved {out_p} (active experts={(counts[fi] > 0).sum().item()}/512)", flush=True)
    print(f"DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
