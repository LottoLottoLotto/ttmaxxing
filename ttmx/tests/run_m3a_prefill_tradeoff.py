#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Fix #2 & #3: 33,024-ctx 8-slot trade-off sweep of (chunk_size, decode_quantum)
for concurrent 8K & 32K prefill under 4 active decoders + single-bucket recapture timing."""
from __future__ import annotations

import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.api.server import InProcessEngine
from ttmx.models.nemochonk.adapter import NemoChonkAdapter

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_concurrent_case(
    eng: InProcessEngine,
    prompt_len: int,
    chunk_size: int,
    decode_quantum: int,
    dec_max_new: int = 240,
) -> dict:
    assert eng._sched is not None
    eng._sched.chunk_size_for = lambda req: min(chunk_size, len(req.prompt_ids) - req.prefill_pos)
    eng._sched.decode_steps_per_prefill_chunk = decode_quantum

    dec_prompts = [
        [1, 100 + i, 200 + i, 300 + i, 400 + i, 500 + i, 600 + i, 700 + i, 800 + i, 900 + i]
        for i in range(4)
    ]
    long_prompt = [1] + [1000 + (i % 5000) for i in range(prompt_len - 1)]

    dec_itls: List[float] = []
    dec_tok_ts: List[float] = []
    dec_ready = threading.Event()
    dec_started = [0]
    dec_lock = threading.Lock()
    dec_done_toks = [0] * 4
    errs: List[str] = []

    def _dec_worker(idx: int) -> None:
        try:
            prev_t = None
            n = 0
            for kind, val in eng.generate(dec_prompts[idx], dec_max_new, temperature=0.0):
                if kind == "tok":
                    now = time.perf_counter()
                    n += 1
                    dec_tok_ts.append(now)
                    if prev_t is not None:
                        dec_itls.append((now - prev_t) * 1000.0)
                    prev_t = now
                    if n == 5:
                        with dec_lock:
                            dec_started[0] += 1
                            if dec_started[0] == 4:
                                dec_ready.set()
            dec_done_toks[idx] = n
        except Exception as e:
            errs.append(f"dec{idx}: {e!r}")
            dec_ready.set()

    threads = [threading.Thread(target=_dec_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    dec_ready.wait(timeout=30.0)

    # Launch concurrent long prefill
    t_pf0 = time.perf_counter()
    pf_ttft_s = 0.0
    pf_toks = 0
    try:
        for kind, val in eng.generate(long_prompt, 2, temperature=0.0):
            if kind == "tok":
                if pf_toks == 0:
                    pf_ttft_s = time.perf_counter() - t_pf0
                pf_toks += 1
    except Exception as e:
        errs.append(f"prefill: {e!r}")
    t_pf1 = time.perf_counter()

    for t in threads:
        t.join(timeout=180.0)

    # Filter ITLs & decode throughput strictly during [t_pf0, t_pf1]
    during_ts = [t for t in dec_tok_ts if t_pf0 <= t <= t_pf1]
    pf_dur = max(1e-6, t_pf1 - t_pf0)
    dec_agg_during = len(during_ts) / pf_dur

    return {
        "prompt_len": prompt_len,
        "chunk_size": chunk_size,
        "decode_quantum": decode_quantum,
        "prefill_ttft_s": round(pf_ttft_s, 3),
        "prefill_tok_s": round(prompt_len / max(1e-6, pf_ttft_s), 1),
        "dec_agg_during_tok_s": round(dec_agg_during, 2),
        "itl_p50_ms": round(_pct(dec_itls, 50), 1),
        "itl_p95_ms": round(_pct(dec_itls, 95), 1),
        "itl_p99_ms": round(_pct(dec_itls, 99), 1),
        "itl_max_ms": round(max(dec_itls) if dec_itls else 0.0, 1),
        "dec_toks_total": sum(dec_done_toks),
        "errors": errs,
    }


def main() -> int:
    t0 = time.perf_counter()
    adapter = NemoChonkAdapter(
        MODEL_DIR, STOCK_CACHE, K1_CACHE,
        max_seq_len=33024, max_slots=8, warmup=True,
    )
    eng = InProcessEngine(adapter, total_slots=8)
    try:
        # 1. Measure single-bucket recapture cost (B=2, B=4, B=8)
        recap_ms: Dict[str, float] = {}
        assert adapter._batched is not None
        for B in (2, 4, 8):
            adapter._batched.release_all_traces()
            ms = adapter._batched.ensure_trace(B, adapter._batched.fast_kv_len) * 1000.0
            recap_ms[f"B{B}_fast2048"] = round(ms, 1)
        # Re-capture all fast traces
        for B in (2, 4, 8):
            adapter._batched.ensure_trace(B, adapter._batched.fast_kv_len)

        # 2. Measure idle 8K & 32K TTFT on this exact 8-slot 33K engine
        idle_8k_prompt = [1] + [1000 + (i % 5000) for i in range(8191)]
        t_i0 = time.perf_counter()
        for kind, _ in eng.generate(idle_8k_prompt, 2, temperature=0.0):
            if kind == "tok":
                idle_8k_s = time.perf_counter() - t_i0
                break
        # Drain remaining 1 tok
        # (generator already exited on break -> finally cancels cleanly)
        time.sleep(0.1)

        idle_32k_prompt = [1] + [1000 + (i % 5000) for i in range(32767)]
        t_i0 = time.perf_counter()
        for kind, _ in eng.generate(idle_32k_prompt, 2, temperature=0.0):
            if kind == "tok":
                idle_32k_s = time.perf_counter() - t_i0
                break
        time.sleep(0.1)

        # 3. Baseline 4-decoder aggregate tok/s (no concurrent prefill)
        base_toks = [0] * 4
        t_b0 = time.perf_counter()
        def _b4(idx: int) -> None:
            p = [1, 100 + idx, 200 + idx, 300 + idx, 400 + idx, 500 + idx]
            for kind, _ in eng.generate(p, 128, temperature=0.0):
                if kind == "tok":
                    base_toks[idx] += 1
        th = [threading.Thread(target=_b4, args=(i,)) for i in range(4)]
        for t in th: t.start()
        for t in th: t.join()
        base_4dec_tok_s = sum(base_toks) / max(1e-6, time.perf_counter() - t_b0)

        # 4. Trade-off sweep for 8K concurrent prefill under 4 decoders
        sweep_8k = []
        for cs, dq in [(256, 4), (512, 4), (512, 8), (1024, 8)]:
            row = run_concurrent_case(eng, 8192, cs, dq, dec_max_new=240)
            row["ttft_ratio_vs_idle"] = round(row["prefill_ttft_s"] / max(1e-6, idle_8k_s), 2)
            row["decode_lost_pct"] = round(100.0 * (1.0 - row["dec_agg_during_tok_s"] / max(1e-6, base_4dec_tok_s)), 1)
            sweep_8k.append(row)
            print("[SWEEP 8K]", json.dumps(row), flush=True)

        # 5. Best config at 32K concurrent prefill under 4 decoders
        best = min(
            [r for r in sweep_8k if r["itl_p99_ms"] <= 600.0 and not r["errors"]] or sweep_8k,
            key=lambda r: r["prefill_ttft_s"],
        )
        row_32k = run_concurrent_case(eng, 32768, best["chunk_size"], best["decode_quantum"], dec_max_new=400)
        row_32k["ttft_ratio_vs_idle"] = round(row_32k["prefill_ttft_s"] / max(1e-6, idle_32k_s), 2)
        row_32k["decode_lost_pct"] = round(100.0 * (1.0 - row_32k["dec_agg_during_tok_s"] / max(1e-6, base_4dec_tok_s)), 1)
        print("[SWEEP 32K]", json.dumps(row_32k), flush=True)

        out = {
            "max_model_len": 33024,
            "max_slots": 8,
            "kv_blocks_total": eng._kv_pool.num_blocks,
            "startup_s": adapter.startup_s,
            "single_bucket_recap_ms": recap_ms,
            "idle_8k_ttft_s": round(idle_8k_s, 3),
            "idle_32k_ttft_s": round(idle_32k_s, 3),
            "baseline_4dec_agg_tok_s": round(base_4dec_tok_s, 2),
            "sweep_8k": sweep_8k,
            "best_8k": best,
            "concurrent_32k": row_32k,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        Path("/home/ttuser/work/nemochonk/raw/m3a_prefill_tradeoff_33k.json").write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2), flush=True)
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
