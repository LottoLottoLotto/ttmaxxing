"""Measure:
1. 4-chip all_reduce latency: 3072 & 768, FP32 vs BF16, num_links=1 vs 2, M=1 and M=4.
2. Full-model traced M=1 and M=4 latency with 2-tile batched D3-GDP + verify==plain + rollback + audit M=2.
3. Full-model traced M=1 cost of FP32 norm outputs (stock exact_rmsnorm fp32 vs D2 bf16, and whether 11x10 mcast linear accepts FP32 L1 input).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.ops import all_reduce_tp
from nemochonk_tt.spec_runner import NemoChonkSpecRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/s5_ar_and_d3_check.json")


def bench_traced(sess, md, name, fn, iters=100):
    fn()
    ttnn.synchronize_device(md)
    with sess.capture_trace(name, cq_id=0):
        fn()
    try:
        for _ in range(10):
            sess.execute_trace(name, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for _ in range(iters):
            sess.execute_trace(name, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        us = (time.perf_counter() - t0) * 1e6 / iters
    finally:
        sess.release_trace(name)
    return round(us, 2)


def main():
    results = {"stage": "S5 + AR + D3-GDP 2-tile check"}
    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=300) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)

        # 1. All-reduce micro-benchmark on 1x4 2-link ring
        ar_res = {}
        for M in (1, 4):
            for dim in (768, 3072):
                for dt_name, dt in (("fp32", ttnn.float32), ("bf16", ttnn.bfloat16)):
                    x = ttnn.from_torch(
                        torch.randn(1, 1, M, dim), device=md, dtype=dt,
                        layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    for nl in (1, 2):
                        key = f"M{M}_d{dim}_{dt_name}_L{nl}"
                        us = bench_traced(
                            sess, md, f"ar_{key}",
                            lambda nl=nl, x=x: all_reduce_tp(x, consume_input=False, num_links=nl, memory_config=ttnn.L1_MEMORY_CONFIG),
                        )
                        ar_res[key] = us
                    x.deallocate(True)
        results["all_reduce_us"] = ar_res
        print(f"[AR bench] {ar_res}", flush=True)

        # 2. Full model load + D3-GDP 2-tile check + M=1 / M=4 timing + verify==plain + rollback
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        # Check if 11x10 mcast linear accepts FP32 L1 input (before NemoChonkSpecRunner captures traces!)
        x_f32 = ttnn.from_torch(torch.randn(1, 1, 1, 3072), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
        x_bf = ttnn.from_torch(torch.randn(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
        gdp0 = m.mixers[0]
        pc = gdp0.pc_qkvgdb
        us_bf = bench_traced(sess, md, "lin_bf16", lambda: ttnn.linear(x_bf, gdp0.wqkvgdb, dtype=ttnn.float32, program_config=pc, compute_kernel_config=gdp0.cfgs["hifi4_fp32"], memory_config=ttnn.L1_MEMORY_CONFIG))
        us_f32 = bench_traced(sess, md, "lin_fp32", lambda: ttnn.linear(x_f32, gdp0.wqkvgdb, dtype=ttnn.float32, program_config=pc, compute_kernel_config=gdp0.cfgs["hifi4_fp32"], memory_config=ttnn.L1_MEMORY_CONFIG))
        results["wqkvgdb_fp32_in_test"] = {"bf16_in_us": us_bf, "fp32_in_us": us_f32, "delta_us": round(us_f32 - us_bf, 2)}
        print(f"[FP32 L1 linear test] bf16_in={us_bf} us vs fp32_in={us_f32} us (delta={us_f32-us_bf:+.2f} us)", flush=True)
        x_f32.deallocate(True); x_bf.deallocate(True)

        # Construct NemoChonkSpecRunner (captures all traces) & run verify==plain + rollback + M=1/M=4 timing
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))
        toks = [1, 100, 200, 300, 400, 500, 600, 700]
        # Plain M=1 reference for positions 0..7
        sr.reset_states()
        plain_lgs = []
        for p, tid in enumerate(toks):
            _, lg = sr.step_m1(tid, p, return_logits=True)
            plain_lgs.append(lg.clone())

        # Verify M=4 on positions 4..7
        sr.reset_states()
        for p in range(4):
            sr.step_m1(toks[p], p, return_logits=False)
        _, ver_lgs = sr.step_verify_M(toks[4:8], 4, 4, return_logits=True)  # [4, V]
        m4_max_abs = max(float((ver_lgs[i] - plain_lgs[4 + i]).abs().max().item()) for i in range(4))

        # Rollback after accepting 2 of 4 -> continue at pos 6 with toks[6]
        sr.rollback_gdp(1)  # keep index 0,1 (pos 4,5), discard 2,3
        _, lg_rb = sr.step_m1(toks[6], 6, return_logits=True)
        rb_max_abs = float((lg_rb - plain_lgs[6]).abs().max().item())

        # M=1 and M=4 step latency (50 iters)
        sr.reset_states()
        for p in range(8):
            sr.step_m1(toks[p], p, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for i in range(50):
            sr.step_m1(toks[i % 8], 8 + i, return_logits=False)
        ttnn.synchronize_device(md)
        m1_ms = (time.perf_counter() - t0) * 1e3 / 50.0

        sr.reset_states()
        for p in range(8):
            sr.step_m1(toks[p], p, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for i in range(25):
            sr.step_verify_M(toks[:4], 8 + i * 4, 4, return_logits=False)
        ttnn.synchronize_device(md)
        m4_ms = (time.perf_counter() - t0) * 1e3 / 25.0

        results["d3_2tile_full"] = {
            "m1_ms": round(m1_ms, 3),
            "m1_tok_s": round(1000.0 / m1_ms, 2),
            "m4_ms": round(m4_ms, 3),
            "verify_m4_vs_plain_max_abs": m4_max_abs,
            "rollback_max_abs": rb_max_abs,
        }
        print(f"[D3-GDP 2-tile full] M=1={m1_ms:.2f} ms ({1000/m1_ms:.2f} tok/s) | M=4={m4_ms:.2f} ms | ver_max={m4_max_abs:.1e} | rb_max={rb_max_abs:.1e}", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
