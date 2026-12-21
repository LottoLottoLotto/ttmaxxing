#!/usr/bin/env python3
"""Q1 Comprehensive Same-Session Benchmark (pinned vs cand, idle CPU).

Measures on 4 chips (release precision, max_seq_len=33024):
  1. Startup time (load + trace capture, warm cache) + exact in-trace all_reduce count
  2. In-trace all_reduce_tp latency (100 traced L1 FP32 & BF16 calls, matching real M=1 trace)
  3. Plain M=1 decode (ms/tok, tok/s, 64 toks)
  4. Verify M=2 and M=4 (ms/call + verify==plain & rollback bit-exactness)
  5. Adaptive MTP greedy & sampled (position-keyed min_p=0.005, temp=0.6) across 4 prompts (64 toks/prompt)
  6. Prefill warm tok/s & ms at 1K (1,024), 8K (8,192), and 32K (32,768) tokens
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
from ttmx.blocks.ops import all_reduce_tp
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15
from ttmx.backend.ttnn import DeviceSession

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
MAX_SEQ = 33024


def _bench_traced_ar(md, sess, dtype, n_calls: int = 100, n_reps: int = 20) -> float:
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, 3072, dtype=torch.float32),
        dtype=dtype, layout=ttnn.TILE_LAYOUT, device=md,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    out = all_reduce_tp(x, consume_input=False, memory_config=ttnn.L1_MEMORY_CONFIG)
    out.deallocate(True)
    ttnn.synchronize_device(md)

    tname = f"ar_bench_{dtype}"
    with sess.capture_trace(tname):
        for _ in range(n_calls):
            y = all_reduce_tp(x, consume_input=False, memory_config=ttnn.L1_MEMORY_CONFIG)
            y.deallocate(True)

    for _ in range(3):
        sess.execute_trace(tname, blocking=True)
    t0 = time.perf_counter()
    for _ in range(n_reps):
        sess.execute_trace(tname, blocking=True)
    ms_per_100 = (time.perf_counter() - t0) * 1000.0 / n_reps
    sess.release_trace(tname)
    x.deallocate(True)
    return round(ms_per_100, 3)


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    stock_cache = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_q1_samesession_{pin}.json")

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    prompts_mtp = [
        tok.format_chat([{"role": "user", "content": "Explain why TCP uses a 3-way handshake."}], reasoning_effort="medium"),
        tok.format_chat([{"role": "user", "content": "Write a Python function to merge two sorted linked lists."}], reasoning_effort="medium"),
        tok.format_chat([{"role": "user", "content": "What are the main differences between B-trees and LSM-trees?"}], reasoning_effort="medium"),
        tok.format_chat([{"role": "user", "content": "Prove that there are infinitely many prime numbers."}], reasoning_effort="medium"),
    ]
    para = (
        "In distributed systems engineering, deterministic state transitions and explicit memory ownership "
        "prevent silent corruption across concurrent execution streams. Each shard processes an independent "
        "slice of the hidden dimension while synchronizing reductions over the ring interconnect. "
    )
    long_toks = tok.format_chat([{"role": "user", "content": para * 950}], reasoning_effort="medium")
    p1k = long_toks[:1024]
    p8k = long_toks[:8192]
    p32k = long_toks[:32768]

    t_all0 = time.perf_counter()
    report: Dict[str, Any] = {"pin": pin, "max_seq_len": MAX_SEQ}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=900) as sess:
        md = sess.mesh_device

        # 0. Traced 100x all_reduce_tp in-trace cost (FP32 and BF16)
        report["traced_100x_ar_fp32_ms"] = _bench_traced_ar(md, sess, ttnn.float32, 100, 20)
        report["traced_100x_ar_bf16_ms"] = _bench_traced_ar(md, sess, ttnn.bfloat16, 100, 20)

        # 1. Model load + trace capture (with exact in-trace AR count)
        t_ld0 = time.perf_counter()
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=stock_cache, max_seq_len=MAX_SEQ,
            session=sess, use_k1=True, k1_cache_dir=k1_cache,
        )
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=MAX_SEQ, k1_cache_dir=k1_cache,
        )
        _orig_ar = ttnn.all_reduce
        ar_counts: Dict[str, int] = {}
        _orig_run_m1 = NemoChonkSpecRunner._run_m1_graph
        _m1_flag = {"done": False, "active": False}

        def _counting_ar(*a, **kw):
            if _m1_flag["active"]:
                dt = str(a[0].dtype) if a else "unknown"
                ar_counts[dt] = ar_counts.get(dt, 0) + 1
            return _orig_ar(*a, **kw)

        def _wrapped_m1(self_r, *a, **kw):
            if not _m1_flag["done"]:
                _m1_flag["active"] = True
                try:
                    return _orig_run_m1(self_r, *a, **kw)
                finally:
                    _m1_flag["active"] = False
                    _m1_flag["done"] = True
            return _orig_run_m1(self_r, *a, **kw)

        ttnn.all_reduce = _counting_ar
        NemoChonkSpecRunner._run_m1_graph = _wrapped_m1
        try:
            runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=MAX_SEQ, verify_widths=(2, 4))
        finally:
            ttnn.all_reduce = _orig_ar
            NemoChonkSpecRunner._run_m1_graph = _orig_run_m1
        report["startup_load_and_capture_s"] = round(time.perf_counter() - t_ld0, 2)
        report["m1_trace_all_reduce_counts"] = ar_counts
        report["m1_trace_all_reduce_total"] = sum(ar_counts.values())

        # 2. Plain M=1 decode (64 toks)
        p0 = prompts_mtp[0]
        runner.reset_states()
        cur_tok = -1
        for pos, tid in enumerate(p0):
            cur_tok, _ = runner.step_m1(tid, pos, return_logits=False)
        plain_toks = [cur_tok]
        ttnn.synchronize_device(md)
        t_d0 = time.perf_counter()
        for step in range(63):
            cur_tok, _ = runner.step_m1(cur_tok, len(p0) + step, return_logits=False)
            plain_toks.append(cur_tok)
        ttnn.synchronize_device(md)
        plain_ms = (time.perf_counter() - t_d0) * 1000.0 / 63.0
        report["plain_m1"] = {
            "ms_per_tok": round(plain_ms, 3),
            "tok_s": round(1000.0 / plain_ms, 2),
            "first_8_toks": plain_toks[:8],
        }

        # 3. Verify M=2 and M=4 timing + verify==plain & rollback exactness
        for M in (2, 4):
            runner.reset_states()
            for pos, tid in enumerate(p0):
                t_chk, _ = runner.step_m1(tid, pos, return_logits=False)
            assert t_chk == plain_toks[0]
            v_in = plain_toks[:M]
            top1s, _ = runner.step_verify_M(v_in, len(p0), M, return_logits=False)
            exact = (list(top1s[: M - 1]) == plain_toks[1:M])
            runner.rollback_gdp(0)
            # Verify rollback exactness: rollback_gdp(0) restores state AFTER plain_toks[0] (pos len(p0))
            t_after_rb, _ = runner.step_m1(plain_toks[1], len(p0) + 1, return_logits=False)
            rb_exact = (t_after_rb == plain_toks[2])
            runner.reset_states()
            for pos, tid in enumerate(p0):
                runner.step_m1(tid, pos, return_logits=False)
            ttnn.synchronize_device(md)
            t_v0 = time.perf_counter()
            for _ in range(16):
                runner.step_verify_M(v_in, len(p0), M, return_logits=False)
                runner.rollback_gdp(0)
            ttnn.synchronize_device(md)
            vm_ms = (time.perf_counter() - t_v0) * 1000.0 / 16.0
            report[f"verify_m{M}"] = {
                "ms_per_call": round(vm_ms, 3),
                "verify_eq_plain": exact,
                "rollback_eq_plain": rb_exact,
            }

        # 4. MTP K=1 greedy, K=3 greedy/sampled, and Adaptive greedy/sampled (4 prompts x 64 tokens)
        def _run_mtp_suite(K_init: int, adaptive: bool, sampled: bool) -> dict:
            from ttmx.blocks import sampling as _sampling
            tot_toks, tot_cyc, tot_s = 0, 0, 0.0
            for pi, pr in enumerate(prompts_mtp):
                if not adaptive:
                    out_d = runner.generate_mtp(
                        pr, K=K_init, max_new_tokens=64, eos_id=2,
                        sampled=sampled, temperature=1.0, top_p=1.0, min_p=0.005, seed=42 + pi,
                    )
                    tot_s += float(out_d["decode_s"])
                    tot_toks += max(len(out_d["tokens"]) - 1, 0)
                    tot_cyc += int(out_d["cycles"])
                else:
                    runner.reset_states()
                    cur_t = -1
                    for pos, tid in enumerate(pr):
                        is_last = (pos == len(pr) - 1)
                        cur_t, pl = runner.step_m1(tid, pos, return_minp=(is_last and sampled))
                        if not is_last:
                            runner._set_mtp_h_from_m1()
                            runner.step_mtp_kv_only(pr[pos + 1], pos)
                    if sampled:
                        ids_t, p_t = _sampling.filter_sparse_to_probs(pl[1][0], pl[1][1], temperature=1.0, top_p=1.0, min_p=0.005)
                        cur_t = int(_sampling.sample_position_keyed_sparse(ids_t, p_t, seed=42 + pi, abs_pos=len(pr) - 1))
                    gen = [cur_t]
                    runner._set_mtp_h_from_m1()
                    cpos = len(pr)
                    cur_k, ema = 3, 0.70
                    t0_g = time.perf_counter()
                    while len(gen) < 64 and gen[-1] != 2:
                        M_cur = 2 if cur_k == 1 else 4
                        drafts = []
                        d_in = cur_t
                        for di in range(cur_k):
                            dt = runner.step_mtp(d_in, cpos - 1 + di)
                            drafts.append(dt)
                            d_in = dt
                        v_in = [cur_t] + drafts
                        while len(v_in) < M_cur:
                            v_in.append(2)
                        top1s, vpl = runner.step_verify_M(v_in, cpos, M_cur, return_minp=sampled)
                        if not sampled:
                            n_acc = 0
                            for di in range(cur_k):
                                if top1s[di] == drafts[di]:
                                    n_acc += 1
                                else:
                                    break
                            committed = drafts[:n_acc] + [top1s[n_acc]]
                        else:
                            committed, n_acc = _sampling.verify_draft_position_keyed_sparse(
                                drafts, vpl[1][: cur_k + 1], seed=42 + pi, start_pos=cpos,
                                temperature=1.0, top_p=1.0, min_p=0.005,
                            )
                        ema = 0.75 * ema + 0.25 * (n_acc / float(cur_k))
                        if cur_k == 3 and ema < 0.58:
                            cur_k = 1
                        elif cur_k == 1 and ema >= 0.68:
                            cur_k = 3
                        if n_acc < M_cur - 1:
                            runner.rollback_gdp(n_acc)
                        for tk in committed:
                            gen.append(tk)
                            if tk == 2 or len(gen) >= 64:
                                break
                        runner._set_mtp_h_from_verify(M_cur, n_acc)
                        cur_t = committed[-1]
                        cpos += n_acc + 1
                        tot_cyc += 1
                    tot_s += time.perf_counter() - t0_g
                    tot_toks += max(len(gen) - 1, 0)
            return {
                "tok_s": round(tot_toks / max(tot_s, 1e-6), 2),
                "tokens": tot_toks,
                "cycles": tot_cyc,
                "tok_per_cyc": round(tot_toks / max(tot_cyc, 1), 3),
                "ms_per_cyc": round(tot_s * 1000.0 / max(tot_cyc, 1), 3),
                "elapsed_s": round(tot_s, 3),
            }

        report["mtp_k1_greedy"] = _run_mtp_suite(1, False, False)
        report["mtp_k3_greedy"] = _run_mtp_suite(3, False, False)
        report["mtp_k3_sampled"] = _run_mtp_suite(3, False, True)
        report["mtp_adaptive_greedy"] = _run_mtp_suite(3, True, False)
        report["mtp_adaptive_sampled"] = _run_mtp_suite(3, True, True)

        # 5. Prefill warm at 1K, 8K, 32K
        report["prefill_warm"] = {}
        for label, seq, cs in (("1k", p1k, 1024), ("8k", p8k, 4096), ("32k", p32k, 4096)):
            for r_i in range(2):
                runner.reset_states()
                t_p0 = time.perf_counter()
                lg, _, recap_s = runner.prefill_chunked_suffix(
                    seq, chunk_size=cs, return_last_h_norm=True, compute_logits=True, aligned_wy_split=True
                )
                ttnn.synchronize_device(md)
                pf_s = time.perf_counter() - t_p0
                if r_i == 1:
                    report["prefill_warm"][label] = {
                        "n_tok": len(seq),
                        "total_s": round(pf_s, 3),
                        "recap_s": round(recap_s, 3),
                        "tok_s": round(len(seq) / pf_s, 1),
                    }

        runner.close()
        mtp.deallocate()
        model.deallocate()

    report["total_elapsed_s"] = round(time.perf_counter() - t_all0, 2)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
