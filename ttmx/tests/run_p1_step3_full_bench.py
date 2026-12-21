#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""P1 Step 3: Full-model same-session comparison on pinned vs candidate tt-metal pin.

Measures on release-precision NemoChonk-Nano-95B (4 chips, DeviceSession, deadline_s=360):
  1. Model load + trace capture (with TT_METAL_TRACE_ALLOC_TRACKING=1 on cand)
  2. Plain M=1 decode step (ms/tok & tok/s, 64 tokens)
  3. Verify M=4 step (ms/cycle, 16 cycles) + verify == plain bit-exactness check
  4. Prefill 8K (8,192 tokens, warm tok/s & ms)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15
from ttmx.backend.ttnn import DeviceSession

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    stock_cache = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_step3_full_{pin}.json")

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    prompt_short = tok.format_chat([{"role": "user", "content": "Explain why TCP uses a 3-way handshake."}], reasoning_effort="medium")
    para = (
        "In distributed systems engineering, deterministic state transitions and explicit memory ownership "
        "prevent silent corruption across concurrent execution streams. Each shard processes an independent "
        "slice of the hidden dimension while synchronizing reductions over the ring interconnect. "
    )
    prompt_8k = tok.format_chat([{"role": "user", "content": para * 250}], reasoning_effort="medium")[:8192]

    t_all0 = time.perf_counter()
    report: Dict[str, Any] = {"pin": pin, "stock_cache": stock_cache, "k1_cache": k1_cache}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=900) as sess:
        md = sess.mesh_device
        t_ld0 = time.perf_counter()
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=stock_cache, max_seq_len=10240,
            session=sess, use_k1=True, k1_cache_dir=k1_cache,
        )
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=10240, k1_cache_dir=k1_cache,
        )
        # Count exact ttnn.all_reduce calls inside a single M=1 trace capture
        _orig_ar = ttnn.all_reduce
        ar_counts: Dict[str, int] = {}
        _orig_run_m1 = NemoChonkSpecRunner._run_m1_graph
        _m1_counted = {"done": False, "active": False}

        def _counting_ar(*a, **kw):
            if _m1_counted["active"]:
                dt = str(a[0].dtype) if a else "unknown"
                ar_counts[dt] = ar_counts.get(dt, 0) + 1
            return _orig_ar(*a, **kw)

        def _wrapped_m1(self_r, *a, **kw):
            if not _m1_counted["done"]:
                _m1_counted["active"] = True
                try:
                    return _orig_run_m1(self_r, *a, **kw)
                finally:
                    _m1_counted["active"] = False
                    _m1_counted["done"] = True
            return _orig_run_m1(self_r, *a, **kw)

        ttnn.all_reduce = _counting_ar
        NemoChonkSpecRunner._run_m1_graph = _wrapped_m1
        try:
            runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=10240, verify_widths=(2, 4))
        finally:
            ttnn.all_reduce = _orig_ar
            NemoChonkSpecRunner._run_m1_graph = _orig_run_m1
        report["load_and_capture_s"] = round(time.perf_counter() - t_ld0, 2)
        report["m1_trace_all_reduce_counts"] = ar_counts
        report["m1_trace_all_reduce_total"] = sum(ar_counts.values())

        # 1. Plain M=1 decode (prefill short prompt -> 64 decode steps)
        runner.reset_states()
        cur_tok = -1
        for pos, tid in enumerate(prompt_short):
            cur_tok, _ = runner.step_m1(tid, pos, return_logits=False)
        plain_toks = [cur_tok]
        ttnn.synchronize_device(md)
        t_d0 = time.perf_counter()
        for step in range(63):
            cur_tok, _ = runner.step_m1(cur_tok, len(prompt_short) + step, return_logits=False)
            plain_toks.append(cur_tok)
        ttnn.synchronize_device(md)
        plain_ms_per_tok = (time.perf_counter() - t_d0) * 1000.0 / 63.0
        report["plain_m1"] = {
            "ms_per_tok": round(plain_ms_per_tok, 3),
            "tok_s": round(1000.0 / plain_ms_per_tok, 2),
            "first_8_toks": plain_toks[:8],
        }

        # 2. Verify M=4 exactness + timing (verify 4 tokens against plain_toks[0..3])
        runner.reset_states()
        for pos, tid in enumerate(prompt_short):
            t_check, _ = runner.step_m1(tid, pos, return_logits=False)
        assert t_check == plain_toks[0], f"first token mismatch: {t_check} != {plain_toks[0]}"
        v_in = plain_toks[:4]
        top1s, _ = runner.step_verify_M(v_in, len(prompt_short), 4, return_logits=False)
        verify_exact = (list(top1s[:3]) == plain_toks[1:4])
        # Rollback + measure 16 verify M=4 steps
        runner.rollback_gdp(0)
        ttnn.synchronize_device(md)
        t_v0 = time.perf_counter()
        pos_v = len(prompt_short)
        for _ in range(16):
            runner.step_verify_M(v_in, pos_v, 4, return_logits=False)
            runner.rollback_gdp(0)
        ttnn.synchronize_device(md)
        verify_m4_ms = (time.perf_counter() - t_v0) * 1000.0 / 16.0
        report["verify_m4"] = {
            "ms_per_call": round(verify_m4_ms, 3),
            "verify_eq_plain_4tok": verify_exact,
            "v_top1s": list(top1s[:4]),
            "plain_ref": plain_toks[1:5],
        }

        # 3. Prefill 8K (warm 1x -> measure 1x)
        for run_idx in range(2):
            runner.reset_states()
            t_p0 = time.perf_counter()
            lg8k, _, recap_s = runner.prefill_chunked_suffix(
                prompt_8k, chunk_size=4096, return_last_h_norm=True, compute_logits=True, aligned_wy_split=True
            )
            ttnn.synchronize_device(md)
            pf_s = time.perf_counter() - t_p0
            if run_idx == 1:
                report["prefill_8k_warm"] = {
                    "total_s": round(pf_s, 3),
                    "recap_s": round(recap_s, 3),
                    "tok_s": round(8192.0 / pf_s, 1),
                    "top1": int(lg8k.argmax().item()),
                }

        runner.close()
        mtp.deallocate()
        model.deallocate()

    report["total_elapsed_s"] = round(time.perf_counter() - t_all0, 2)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
