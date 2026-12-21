#!/usr/bin/env python3
"""45-second bisect: run 1..130 in order, then re-run 61 & 107; if clean, run 191..4097 and re-run 61 & 107!"""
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

    def run_L(L):
        st = model.init_states(max_seq_len=max(512, ((L + 63) // 64) * 64))
        lg = prefill_chunked(model, seq_4097[:L], st, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True, aligned_wy_split=False)
        model.free_states(st)
        return lg

    p1 = {}
    for L in range(1, 131):
        lg = run_L(L)
        if L in (61, 107):
            p1[L] = lg.clone()
    print(f"After 1..130: d61={(run_L(61)-p1[61]).abs().max():.6e} | d107={(run_L(107)-p1[107]).abs().max():.6e} | entries={md.num_program_cache_entries()}", flush=True)
    for L in [191, 192, 193, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4097]:
        _ = run_L(L)
        d61 = (run_L(61) - p1[61]).abs().max().item()
        d107 = (run_L(107) - p1[107]).abs().max().item()
        if d61 > 0 or d107 > 0:
            print(f"TRIGGERED AT L={L}: d61={d61:.6e} | d107={d107:.6e} | entries={md.num_program_cache_entries()}", flush=True)
            break
    else:
        print(f"After ALL 146: d61={(run_L(61)-p1[61]).abs().max():.6e} | d107={(run_L(107)-p1[107]).abs().max():.6e} | entries={md.num_program_cache_entries()}", flush=True)
