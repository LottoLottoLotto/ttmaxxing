#!/usr/bin/env python3
"""Quick diagnostic: compare P2b wy_scan vs stock on 1536 fresh vs 1024+512 reuse."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def main():
    s6 = json.loads(STEP6A_PROMPTS.read_text())
    seq = [int(x) for x in s6["seq_8k"]][:1536]
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        for scan_flag in ("0", "1"):
            os.environ["NEMOCHONK_WY_SCAN"] = scan_flag
            # Fresh 1536
            st_f = model.init_states(max_seq_len=2048)
            lg_f = prefill_chunked(model, seq, st_f, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True, aligned_wy_split=True)
            model.free_states(st_f)

            # Reuse 1024 + 512
            st_r = model.init_states(max_seq_len=2048)
            _ = prefill_chunked(model, seq[:1024], st_r, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True, aligned_wy_split=True)
            lg_r = prefill_chunked(model, seq[1024:1536], st_r, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True, aligned_wy_split=True)
            model.free_states(st_r)

            diff = float((lg_f - lg_r).abs().max().item())
            r_pcc = pcc(lg_f, lg_r)
            tf = int(lg_f.argmax().item())
            tr = int(lg_r.argmax().item())
            top5_f = torch.topk(lg_f, 5)
            top5_r = torch.topk(lg_r, 5)
            print(f"[WY_SCAN={scan_flag}] fresh1536 vs 1024+512: pcc={r_pcc:.6f} max_abs={diff:.4e} top1_f={tf} top1_r={tr} eq={tf==tr}", flush=True)
            print(f"  top5_f={list(zip(top5_f.indices.tolist(), [round(v, 3) for v in top5_f.values.tolist()]))}", flush=True)
            print(f"  top5_r={list(zip(top5_r.indices.tolist(), [round(v, 3) for v in top5_r.values.tolist()]))}", flush=True)
            if scan_flag == "0":
                lg_f0, lg_r0 = lg_f, lg_r
            else:
                print(f"[SCAN=1 vs SCAN=0] fresh1536 pcc={pcc(lg_f, lg_f0):.6f} max_abs={(lg_f-lg_f0).abs().max().item():.4e}", flush=True)
                print(f"[SCAN=1 vs SCAN=0] 1024+512  pcc={pcc(lg_r, lg_r0):.6f} max_abs={(lg_r-lg_r0).abs().max().item():.4e}", flush=True)


if __name__ == "__main__":
    main()
