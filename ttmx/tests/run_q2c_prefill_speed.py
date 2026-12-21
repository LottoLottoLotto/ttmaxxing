#!/usr/bin/env python3
"""Q2c prefill speed check at 1K / 8K / 32K (release precision, v0.86.0 + direct ttnn.sum + L1_SMALL fix)."""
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
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")


def main() -> int:
    out_path = Path("/home/ttuser/work/nemochonk/raw/q2c_prefill_speed.json")
    g = torch.Generator().manual_seed(123)
    res = {}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=300) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33024,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        states = m.init_states(max_seq_len=33024)
        # Warmup 2048 & 4096
        for wl, cs in ((2048, 2048), (4096, 4096)):
            m.free_states(states)
            states = m.init_states(max_seq_len=33024)
            toks = torch.randint(100, 30000, (wl,), generator=g).tolist()
            prefill_chunked(m, toks, states, chunk_size=cs, aligned_wy_split=True)
            ttnn.synchronize_device(md)

        for label, n_tok, cs in (("1K", 1024, 1024), ("8K", 8192, 4096), ("32K", 32768, 4096)):
            m.free_states(states)
            states = m.init_states(max_seq_len=33024)
            toks = torch.randint(100, 30000, (n_tok,), generator=g).tolist()
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            lg = prefill_chunked(m, toks, states, chunk_size=cs, aligned_wy_split=True)
            ttnn.synchronize_device(md)
            dt = time.perf_counter() - t0
            res[label] = {
                "tokens": n_tok,
                "chunk_size": cs,
                "sec": round(dt, 4),
                "tok_s": round(n_tok / dt, 1),
                "top1": int(lg.argmax().item()),
            }
            print(f"[Q2c prefill {label}] {dt:.3f}s -> {n_tok/dt:.1f} tok/s (top1={res[label]['top1']})", flush=True)

        out_path.write_text(json.dumps(res, indent=2))
        print(f"Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
