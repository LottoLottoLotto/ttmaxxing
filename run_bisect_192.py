#!/usr/bin/env python3
"""45-second bisect: compare L=192 clean vs after 57 vs after 1..130, and print first diverging MoE layer!"""
import json, sys, torch
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
s6 = json.loads(Path("/home/ttuser/work/scratch/step6a_prompts.json").read_text())
seq_4097 = [int(x) for x in s6["seq_8k"][:4097]]

with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=300.0) as sess:
    md = sess.mesh_device
    model = NemoChonkModelTT(
        md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4160,
        session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
    )

    def run_L(L, rlog=None):
        st = model.init_states(max_seq_len=max(512, ((L + 63) // 64) * 64))
        lg = prefill_chunked(model, seq_4097[:L], st, chunk_size=2048, session=sess, sync_final_device_state=False, routing_log_by_layer=rlog, use_k3=True, aligned_wy_split=False)
        model.free_states(st)
        return lg

    r0 = {}
    lg0 = run_L(192, rlog=r0)
    print(f"Clean L=192 top1={int(lg0.argmax())}", flush=True)

    _ = run_L(57)
    r_57 = {}
    lg_57 = run_L(192, rlog=r_57)
    print(f"After 57: d192={(lg_57 - lg0).abs().max():.6e}", flush=True)

    for L in range(1, 131):
        _ = run_L(L)
    r_130 = {}
    lg_130 = run_L(192, rlog=r_130)
    print(f"After 1..130: d192={(lg_130 - lg0).abs().max():.6e}", flush=True)

    for L in [191, 192, 193, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4097]:
        _ = run_L(L)
    r_all = {}
    lg_all = run_L(192, rlog=r_all)
    print(f"After 1..4097: d192={(lg_all - lg0).abs().max():.6e}", flush=True)

    # Now replay shuf_prefix[:32] (ends at 192!)
    import random
    PREFIX_LENGTHS = list(range(1, 131)) + [191,192,193,255,256,257,511,512,513,1023,1024,1025,2047,2048,2049,4097]
    rng = random.Random(20261220)
    shuf = list(PREFIX_LENGTHS)
    rng.shuffle(shuf)
    for L in shuf[:31]:
        _ = run_L(L)
    r_s31 = {}
    lg_s31 = run_L(192, rlog=r_s31)
    d = float((lg_s31 - lg0).abs().max().item())
    print(f"After shuf[:31] (prev={shuf[30]}): d192={d:.6e}", flush=True)
    if d > 0:
        for fi in sorted(r0.keys()):
            diffs = [pos for pos in range(192) if r0[fi][pos] != r_s31[fi][pos]]
            if diffs:
                print(f"  First MoE routing diff at layer {fi}: {len(diffs)} pos, first 10={diffs[:10]}", flush=True)
                break
