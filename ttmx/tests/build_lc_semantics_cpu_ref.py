#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Build FP32 CPU reference logits [16, 262144] (last 16 positions) at L = 3K, 8K, 16K, 32K for run_lc_semantics_gate.py."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")

from nemochonk_ref import NemoChonkRef, WeightStore
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
CPU_REF_CACHE = Path("/home/ttuser/work/scratch/lc_semantics_cpu_ref.pt")
CORPUS_FREEZE = Path("/home/ttuser/work/scratch/lc_semantics_corpus_v1.json")


def load_or_freeze_corpus_ids(tok: FastTekkenV15, min_len: int = 33000) -> tuple[List[int], str]:
    if CORPUS_FREEZE.is_file():
        d = json.loads(CORPUS_FREEZE.read_text())
        return d["ids"], d["corpus_sha256_16"]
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
    CORPUS_FREEZE.write_text(json.dumps({"corpus_sha256_16": h, "ids": ids}))
    return ids, h


def main() -> int:
    Path("/tmp/cpu_ref.pid").write_text(f"{os.getpid()}\n")
    t0 = time.perf_counter()
    tok = FastTekkenV15(f"{MODEL_DIR}/tekken.json")
    all_ids, corpus_hash = load_or_freeze_corpus_ids(tok, min_len=33000)
    params = json.loads((Path(MODEL_DIR) / "params.json").read_text())
    model = NemoChonkRef(params, WeightStore(Path(MODEL_DIR)))

    targets = [3072, 8192, 16384, 32768]
    out = {"corpus_sha256_16": corpus_hash}
    if CPU_REF_CACHE.is_file():
        prev = torch.load(CPU_REF_CACHE, map_location="cpu", weights_only=False)
        if prev.get("corpus_sha256_16") == corpus_hash:
            for t in targets:
                if str(t) in prev and hasattr(prev[str(t)].get("logits_last16"), "shape") and tuple(prev[str(t)]["logits_last16"].shape) == (16, 262144):
                    out[str(t)] = prev[str(t)]

    states = None
    pos = 0
    chunk = 512
    for target in targets:
        pre_end = target - 16
        while pos < pre_end:
            nxt = min(pre_end, pos + chunk)
            t_c = time.perf_counter()
            _, states = model.forward(all_ids[pos:nxt], states=states)
            dt = time.perf_counter() - t_c
            n_tok = nxt - pos
            pos = nxt
            print(f"[cpu_ref] pos={pos:5d}/{targets[-1]} ({dt:.1f}s, {n_tok / max(dt, 1e-6):.1f} tok/s)", flush=True)
        # Collect exact full-vocab [16, 262144] FP32 logits for the last 16 positions
        last16 = []
        t_16 = time.perf_counter()
        for j in range(16):
            lg_j, states = model.forward([all_ids[pos]], states=states)
            last16.append(lg_j.to(torch.float32).clone())
            pos += 1
        dt_16 = time.perf_counter() - t_16
        out[str(target)] = {
            "L": target,
            "logits_last16": torch.stack(last16, dim=0),  # [16, 262144] FP32
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        torch.save(out, CPU_REF_CACHE)
        print(f"[cpu_ref] saved L={target} shape={tuple(out[str(target)]['logits_last16'].shape)} (16-step {dt_16:.1f}s) to {CPU_REF_CACHE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
