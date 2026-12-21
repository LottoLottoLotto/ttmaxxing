#!/usr/bin/env python3
"""Zero-perturbation hook on exact reproducible L=192 mismatch (2.982271671295166)."""
import json, random, sys, time, torch, ttnn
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
PREFIX_LENGTHS = list(range(1, 131)) + [191,192,193,255,256,257,511,512,513,1023,1024,1025,2047,2048,2049,4097]

with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=1200.0) as sess:
    md = sess.mesh_device
    model = NemoChonkModelTT(
        md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4160,
        session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
    )

    def run_L(L, hook_dict=None):
        st = model.init_states(max_seq_len=max(512, ((L + 63) // 64) * 64))
        hook = None
        if hook_dict is not None:
            def hook(tag, t, C):
                hook_dict[tag] = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().clone()
        lg = prefill_chunked(model, seq_4097[:L], st, chunk_size=2048, session=sess, sync_final_device_state=False, use_k3=True, aligned_wy_split=False, layer_hook=hook)
        model.free_states(st)
        return lg

    t0 = time.perf_counter()
    p1 = {}
    h1 = {}
    for L in PREFIX_LENGTHS:
        hd = {} if L in (192, 513) else None
        p1[L] = run_L(L, hook_dict=hd).clone()
        if hd is not None:
            h1[L] = hd
    print(f"Pass 1 done in {time.perf_counter()-t0:.1f}s | entries={md.num_program_cache_entries()}", flush=True)

    rng = random.Random(20261220)
    shuf = list(PREFIX_LENGTHS)
    rng.shuffle(shuf)
    t0 = time.perf_counter()
    mm = []
    for idx_s, L in enumerate(shuf):
        hd2 = {} if L in (192, 513) else None
        lg2 = run_L(L, hook_dict=hd2)
        d = float((lg2 - p1[L]).abs().max().item())
        if d != 0.0:
            mm.append((L, d))
            print(f"  MISMATCH idx={idx_s} L={L} d={d:.6e}", flush=True)
            if hd2 is not None:
                for k in h1[L]:
                    diff = (h1[L][k] - hd2[k]).abs()
                    print(f"    [HOOK L={L}] {k:16s}: max_abs={diff.max().item():.6e}", flush=True)
    print(f"Pass 2 done in {time.perf_counter()-t0:.1f}s | entries={md.num_program_cache_entries()} | mismatches={len(mm)} {mm}", flush=True)
