#!/usr/bin/env python3
"""Measured per-component step budget of the current 23.11 ms D3+D4 SpecRunner M=1 decode step."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.spec_runner import NemoChonkSpecRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d3_step_budget.json")


def main():
    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4096,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head, k1_cache_dir=K1_CACHE)
        sr = NemoChonkSpecRunner(
            model, mtp, sess, max_seq_len=2048,
            verify_widths=(2, 4),
        )
        sr.reset_states()
        t0 = time.perf_counter()
        for i in range(30):
            sr.step_m1(100 + i, i, return_logits=False)
        ttnn.synchronize_device(md)
        full_m1_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
        print(f"[Full M=1 traced] {full_m1_ms:.2f} ms ({1000.0/full_m1_ms:.2f} tok/s)", flush=True)

        def bench_tid(name, iters=30):
            tid = sess.get_trace_id(name)
            for _ in range(5):
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            for _ in range(iters):
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            return (time.perf_counter() - t0) * 1000.0 / iters

        pure_m1_ms = bench_tid("decode_m1", 30)
        pure_m2_ms = bench_tid("verify_m2", 20)
        pure_m4_ms = bench_tid("verify_m4", 20)
        pure_mtp_ms = bench_tid("mtp_step", 30)
        print(f"[Pure traces] M1={pure_m1_ms:.2f} ms | M2={pure_m2_ms:.2f} ms | M4={pure_m4_ms:.2f} ms | MTP={pure_mtp_ms:.2f} ms", flush=True)

        sess.release_all_traces()

        rep = sr.rep
        x_bf16 = ttnn.from_torch(torch.randn(1, 1, 1, 3072, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
        x2_bf16 = ttnn.from_torch(torch.randn(1, 1, 1, 3072, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
        y_fp32 = ttnn.from_torch(torch.randn(1, 1, 1, 3072, dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)

        def trace_bench(fn, iters=100):
            fn()
            ttnn.synchronize_device(md)
            tid = ttnn.begin_trace_capture(md, cq_id=0)
            fn()
            ttnn.end_trace_capture(md, tid, cq_id=0)
            for _ in range(10):
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            for _ in range(iters):
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            ttnn.release_trace(md, tid)
            return ms

        moe_idx = next(b.ffn_idx for b in model.blocks if b.ffn_type == "E")
        dk = sr.d2_k[1]
        ms_w1 = trace_bench(lambda: dk["w1"].run(sr.streams_m1, model.attn_norm_w[0], dk["in0"], model.attn_read_facs[0], delta=y_fp32, write_facs=model.attn_write_facs[0]))
        ms_w2 = trace_bench(lambda: dk["w2"].run(sr.streams_m1, model.attn_norm_w[0], dk["in0"], model.attn_read_facs[0], delta=y_fp32, write_facs=model.attn_write_facs[0], w1=model.sc_norm_w[moe_idx], out1=dk["in1"], r1_facs=model.sc_read_facs[moe_idx]))

        gdp0 = model.mixers[0]
        st_gdp0 = sr.states[0]
        def _run_gdp():
            out = gdp0.forward_d3_inplace(x_bf16, st_gdp0, 1, sr.k2_bufs[1], save_snaps=False)
            out.deallocate(True)
        ms_gdp = trace_bench(_run_gdp)

        dsa_idx = next(b.mixer_idx for b in model.blocks if b.mixer_type != "M")
        dsa0 = model.mixers[dsa_idx]
        st_dsa0 = sr.states[dsa_idx]
        def _run_dsa():
            out = dsa0.forward_decode_inplace(x_bf16, st_dsa0, sr.pos_m1, sr.mask_m1)
            out.deallocate(True)
        ms_dsa = trace_bench(_run_dsa)

        dense_idx = next(b.ffn_idx for b in model.blocks if b.ffn_type == "-")
        dense0 = model.ffns[dense_idx]
        def _run_dense():
            out = dense0.forward(x_bf16, cr2_k=sr.cr2_dense_k[1], cr2_out=sr.cr2_dense_out[1])
            out.deallocate(True)
        ms_dense = trace_bench(_run_dense)

        moe_idx = next(b.ffn_idx for b in model.blocks if b.ffn_type == "E")
        moe0 = model.ffns[moe_idx]
        def _run_moe():
            out = moe0.forward_k1_inplace(x_bf16, x2_bf16, sr.k1_bufs[1])
            out.deallocate(True)
        ms_moe = trace_bench(_run_moe)

        def _run_lm():
            lg = ttnn.linear(x_bf16, model.lm_head_w, dtype=ttnn.float32, program_config=model.pc_lm_head, compute_kernel_config=model.cfgs["hifi4_fp32"])
            sr.am_k[1].run(lg, sr.am_out_m1)
            lg.deallocate(True)
        ms_lm = trace_bench(_run_lm)

        x_bf16.deallocate(True); x2_bf16.deallocate(True); y_fp32.deallocate(True)

        # Count exact D2 calls in 40 blocks: 40 attn + 32 ffn + 1 final = 73 write-reads (27 w2 + 46 w1/r1)
        budget = {
            "full_m1_ms": round(full_m1_ms, 3),
            "pure_m1_ms": round(pure_m1_ms, 3),
            "pure_m2_ms": round(pure_m2_ms, 3),
            "pure_m4_ms": round(pure_m4_ms, 3),
            "pure_mtp_ms": round(pure_mtp_ms, 3),
            "components": {
                "d2_wide_w1_46x": {"per_us": round(ms_w1 * 1000, 1), "total_ms": round(ms_w1 * 46, 2)},
                "d2_wide_w2_27x": {"per_us": round(ms_w2 * 1000, 1), "total_ms": round(ms_w2 * 27, 2)},
                "gdp_32x": {"per_us": round(ms_gdp * 1000, 1), "total_ms": round(ms_gdp * 32, 2)},
                "dsa_8x": {"per_us": round(ms_dsa * 1000, 1), "total_ms": round(ms_dsa * 8, 2)},
                "dense_4x": {"per_us": round(ms_dense * 1000, 1), "total_ms": round(ms_dense * 4, 2)},
                "moe_28x": {"per_us": round(ms_moe * 1000, 1), "total_ms": round(ms_moe * 28, 2)},
                "lm_argmax_1x": {"per_us": round(ms_lm * 1000, 1), "total_ms": round(ms_lm, 2)},
            },
        }
        tot = sum(v["total_ms"] for v in budget["components"].values())
        budget["sum_components_ms"] = round(tot, 2)
        print("\n=== MEASURED 23.1 ms STEP BUDGET ===", flush=True)
        for k, v in budget["components"].items():
            print(f"  {k:20s}: {v['per_us']:7.1f} us -> {v['total_ms']:6.2f} ms ({100*v['total_ms']/pure_m1_ms:4.1f}%)", flush=True)
        print(f"  SUM={tot:.2f} ms vs pure_m1={pure_m1_ms:.2f} ms (full_m1={full_m1_ms:.2f} ms)", flush=True)
        OUT_PATH.write_text(json.dumps(budget, indent=2))
        sr.close()


if __name__ == "__main__":
    main()
