#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Build FP32 CPU reference logits (last 16 positions) at L = 3K, 8K, 16K, 32K for run_lc_semantics_gate.py."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
import hashlib
from typing import List

from nemochonk_ref import NemoChonkRef, WeightStore
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
CPU_REF_CACHE = Path("/home/ttuser/work/scratch/lc_semantics_cpu_ref.pt")


def build_fixed_real_corpus_ids(tok: FastTekkenV15, min_len: int = 33000) -> tuple[List[int], str]:
    corpus = ""
    for p in [
        "/home/ttuser/work/nemochonk/docs/PLACEMENT_STUDY.md",
        "/home/ttuser/work/nemochonk/ttmx/models/nemochonk/spec_runner.py",
        "/home/ttuser/work/nemochonk/ttmx/models/nemochonk/prefill.py",
        "/home/ttuser/work/nemochonk/ttmx/api/server.py",
        "/home/ttuser/work/nemochonk/ttmx/blocks/dsa.py",
    ]:
        fp = Path(p)
        if fp.is_file():
            corpus += fp.read_text() + "\n\n"
    ids = [1] + tok.encode_text(corpus)
    while len(ids) < min_len:
        ids = ids + ids[1:]
    ids = ids[:min_len]
    h = hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest()[:16]
    return ids, h


def main() -> int:
    t0 = time.perf_counter()
    tok = FastTekkenV15(f"{MODEL_DIR}/tekken.json")
    all_ids, corpus_hash = build_fixed_real_corpus_ids(tok, min_len=33000)
    params = json.loads((Path(MODEL_DIR) / "params.json").read_text())
    model = NemoChonkRef(params, WeightStore(Path(MODEL_DIR)))

    targets = [3072, 8192, 16384, 32768]
    out = {"corpus_sha256_16": corpus_hash}
    if CPU_REF_CACHE.is_file():
        prev = torch.load(CPU_REF_CACHE, map_location="cpu", weights_only=False)
        if prev.get("corpus_sha256_16") == corpus_hash:
            out.update(prev)

    states = None
    pos = 0
    chunk = 512
    for target in targets:
        if str(target) in out and all(str(t) in out for t in targets if t <= target):
            pass
        while pos < target:
            nxt = min(target, pos + chunk)
            # Only compute full-vocab logits on the final 16 tokens before a target!
            # Wait: NemoChonkRef.forward returns logits for all tokens in the chunk.
            t_c = time.perf_counter()
            lgs, states = model.forward(all_ids[pos:nxt], states=states)
            dt = time.perf_counter() - t_c
            pos = nxt
            print(f"[cpu_ref] pos={pos:5d}/{targets[-1]} ({dt:.1f}s, {(nxt-(pos-len(all_ids[pos-len(lgs):pos])))/max(dt,1e-6):.1f} tok/s)", flush=True)
            if pos == target:
                out[str(target)] = {
                    "L": target,
                    "logits_last16": lgs[-16:].to(torch.float32).clone(),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                torch.save(out, CPU_REF_CACHE)
                print(f"[cpu_ref] saved L={target} to {CPU_REF_CACHE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
