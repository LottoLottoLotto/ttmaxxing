#!/usr/bin/env python3
"""Bisect L=44, 76, 107 outliers in prefill_chunked vs CPU FP32 ref (per-layer routing & per-position)."""
import json, sys, torch
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
cpu_ref = torch.load("/home/ttuser/work/scratch/length_sweep_cpu_ref_256.pt", map_location="cpu", weights_only=False)
seq = cpu_ref["seq_256"]

with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=240.0) as sess:
    md = sess.mesh_device
    m = NemoChonkModelTT(md, MODEL_DIR, cache_dir="/home/ttuser/work/scratch/nemochonk_tt_cache",
                         max_seq_len=512, session=sess, use_k1=True, k1_cache_dir="/home/ttuser/work/scratch/nemochonk_k1_cache")
    moe_layers = sorted(blk.ffn_idx for blk in m.blocks if blk.ffn_type == "E")

    for L in (44, 76, 107):
        for use_k3 in (True, False):
            st = m.init_states(max_seq_len=512)
            rlog = {fi: [] for fi in moe_layers}
            lg = prefill_chunked(m, seq[:L], st, chunk_size=2048, session=sess, sync_final_device_state=False, routing_log_by_layer=rlog, use_k3=use_k3)
            m.free_states(st)
            # Per-layer routing agreement vs CPU ref
            per_l = []
            for fi in moe_layers:
                hits = sum(len(set(rlog[fi][t]) & set(cpu_ref["routing"][fi][t].tolist())) for t in range(L))
                per_l.append((fi, round(100.0 * hits / (L * 10), 1)))
            # Per-position routing agreement (layer 5 and layer 66)
            pos_l5 = [len(set(rlog[5][t]) & set(cpu_ref["routing"][5][t].tolist())) for t in range(L)]
            bad_pos = [(t, v) for t, v in enumerate(pos_l5) if v < 9]
            clg = cpu_ref["logits"][L - 1].float()
            a, b = lg - lg.mean(), clg - clg.mean()
            pcc = float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
            print(f"[L={L:3d} use_k3={str(use_k3):5s}] pcc={pcc:.5f} | L5_bad_pos={bad_pos[:12]} | worst_layers={sorted(per_l, key=lambda x: x[1])[:5]}", flush=True)
