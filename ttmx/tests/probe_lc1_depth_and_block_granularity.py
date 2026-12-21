#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Measure exact LC1 full-model plain & MTP decode speed at 1.9K / 8K / 32K + pivot hit rate."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import ttnn

from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")


def _build_prompt(tok: FastTekkenV15, target_len: int) -> list[int]:
    base = (
        "In distributed systems engineering, careful profiling of memory bandwidth, interconnect latency, "
        "and kernel launch overhead separates theoretical peak throughput from realized performance. "
        "Consider a four-chip Blackhole ring running a hybrid recurrent and sparse-attention architecture: "
        "each recurrent layer maintains a fixed-size state tensor while each sparse attention layer selects "
        "the top-2048 historical keys using a lightweight 4-head ReLU indexer. "
    )
    ids = [1] + tok.encode_text(base)
    body = tok.encode_text(base)
    while len(ids) < target_len:
        ids.extend(body)
    return ids[:target_len]


def main() -> int:
    tok = FastTekkenV15(os.path.join(MODEL_DIR, "tekken.json"))
    out = {"decode_depth_bfp8": {}}
    adapter = NemoChonkAdapter(
        MODEL_DIR, STOCK_CACHE, K1_CACHE,
        max_seq_len=33024, precision="bfp8", warmup=False,
    )
    try:
        runner = adapter.runner
        for L in (1900, 8000, 32000):
            ids = _build_prompt(tok, L)
            runner.reset_states()
            logits, _, _ = runner.prefill_chunked_suffix(ids, chunk_size=2048, compute_logits=True)
            first_tok = int(torch.argmax(logits.float()).item())

            t_cur = first_tok
            pos = len(ids)
            for _ in range(4):
                t_cur, _ = runner.step_m1(t_cur, pos)
                pos += 1
            t0 = time.perf_counter()
            for _ in range(32):
                t_cur, _ = runner.step_m1(t_cur, pos)
                pos += 1
            dt = time.perf_counter() - t0
            plain_ms = dt * 1000.0 / 32.0
            plain_tps = 32.0 / dt

            # Read per-layer pivot hit flags after the 32 steps
            hits = []
            for mi in runner.dsa_ids:
                mt = runner.lc1_bufs[1]["meta_by_layer"][mi]
                m0 = ttnn.to_torch(ttnn.get_device_tensors(mt)[0])[0, :4].tolist()
                hits.append(int(m0[2]))

            # Measure K=1 (M=2 verify) and K=3 (M=4 verify) cycle cost at this depth
            mtp_res = {}
            for K_draft, M in ((1, 2), (3, 4)):
                t_d0 = time.perf_counter()
                for _ in range(8):
                    for d in range(K_draft):
                        runner.step_mtp(t_cur, pos + d)
                dt_draft = (time.perf_counter() - t_d0) * 1000.0 / 8.0
                t_v0 = time.perf_counter()
                for _ in range(8):
                    runner.step_verify_M([t_cur] * M, pos, M)
                dt_ver = (time.perf_counter() - t_v0) * 1000.0 / 8.0
                mtp_res[f"K{K_draft}"] = {
                    "draft_ms": round(dt_draft, 3),
                    "verify_ms": round(dt_ver, 3),
                    "cycle_ms": round(dt_draft + dt_ver, 3),
                }

            base_ms = out["decode_depth_bfp8"].get("1900", {}).get("plain_ms_per_tok", plain_ms)
            out["decode_depth_bfp8"][str(L)] = {
                "plain_ms_per_tok": round(plain_ms, 3),
                "plain_tok_s": round(plain_tps, 2),
                "delta_vs_1900_ms": round(plain_ms - base_ms, 3),
                "pivot_hits_8L": hits,
                "mtp": mtp_res,
            }
            print(f"L={L:5d}: plain={plain_ms:.3f} ms ({plain_tps:.2f} tok/s) delta={plain_ms-base_ms:+.3f} ms hits={sum(hits)}/8 mtp={mtp_res}", flush=True)
    finally:
        adapter.close()

    Path("raw/lc1_depth_bench_bfp8.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
