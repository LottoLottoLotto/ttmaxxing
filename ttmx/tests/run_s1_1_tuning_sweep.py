#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""S1-1 Zero-C++ Tuning Sweep:
  1. NemoChonkBatchedExperts (rows=1) (up_splits, down_splits) speed + 0.0 bit-identity
  2. ProgramConfig (in0_block_w, per_core_N, out_subblock_w) for moe.w_su, moe.w_gd, moe.sh_w1, gdp.wqkvgdb, lm_head
  3. True back-to-back L1 one-shot FP32 all_reduce cost (50x inside 1 trace -> zero launch inflation)
  4. lm_head with vs without redundant ttnn.copy(lg_sh, logits_m1)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
sys.path.insert(0, "/home/ttuser/work/nemochonk")

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.ops import all_reduce_tp, make_1d_mcast_cfg
from ttmx.kernels.k1_moe import NemoChonkBatchedExperts
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
from ttmx.models.nemochonk.model import NemoChonkModelTT

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/s1_1_tuning_sweep.json")


def bench_batched_trace(sess: DeviceSession, name: str, fn, *, reps_per_trace: int = 20, traces: int = 20) -> float:
    """Capture `reps_per_trace` back-to-back calls in ONE trace to eliminate trace-launch overhead."""
    md = sess.mesh_device
    fn()
    ttnn.synchronize_device(md)
    with sess.capture_trace(name, cq_id=0):
        for _ in range(reps_per_trace):
            fn()
    for _ in range(3):
        sess.execute_trace(name, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    for _ in range(traces):
        sess.execute_trace(name, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ms = (time.perf_counter() - t0) * 1000.0 / (reps_per_trace * traces)
    sess.release_trace(name)
    return ms


def main() -> int:
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33024, session=sess,
            use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES), q4_weights_path=Q4_WEIGHTS,
        )
        gdp_mi = next(b.mixer_idx for b in model.blocks if b.mixer_type == "M")
        moe_fi = next(b.ffn_idx for b in model.blocks if b.ffn_type == "E")
        gdp = model.mixers[gdp_mi]
        moe = model.ffns[moe_fi]

        # 1. True L1 one-shot FP32 all_reduce (20x back-to-back in 1 trace) vs DRAM interleaved
        ar_l1 = ttnn.from_torch(torch.randn(1, 1, 1, 3072, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
        def op_ar_l1():
            o = all_reduce_tp(ar_l1, consume_input=False, memory_config=ttnn.L1_MEMORY_CONFIG)
            o.deallocate(False)
        def op_ar_dram():
            o = all_reduce_tp(ar_l1, consume_input=False, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            o.deallocate(False)
        ar_l1_us = bench_batched_trace(sess, "ar_l1", op_ar_l1, reps_per_trace=20, traces=20) * 1000.0
        ar_dram_us = bench_batched_trace(sess, "ar_dram", op_ar_dram, reps_per_trace=20, traces=20) * 1000.0
        ar_l1_single_us = bench_batched_trace(sess, "ar_l1_1x", op_ar_l1, reps_per_trace=1, traces=60) * 1000.0

        # 2. K1 experts (rows=1) sweep of (up_splits, down_splits)
        r1, e_ref = moe.get_k1_for_rows(1)
        sel_b, rw_b = r1.alloc_outputs()
        h_ref, out_ref = e_ref.alloc_buffers()
        lat = ttnn.from_torch(torch.randn(1, 1, 1, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
        scores = ttnn.from_torch(torch.randn(1, 1, 1, 512, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
        keys = ttnn.from_torch(torch.randn(1, 1, 1, 512, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
        r1.run(keys, scores, sel_b, rw_b)
        e_ref.run(lat, sel_b, rw_b, h_ref, out_ref)
        ttnn.synchronize_device(md)
        ref_out_pt = ttnn.to_torch(ttnn.get_device_tensors(out_ref)[0])[0, 0, 0, :].float().clone()

        k1_results = []
        for up_s, dn_s in [(2, None), (2, 2), (3, None), (3, 2), (4, None), (4, 2), (4, 3), (4, 4)]:
            try:
                e = NemoChonkBatchedExperts(
                    md, moe.w1_bank, moe.w2_bank,
                    latent=768, intermediate=1024, num_experts=512, top_k=10,
                    rows=1, up_splits=up_s, down_splits=dn_s, out_fp32=True,
                )
            except ValueError as exc:
                k1_results.append({"up_splits": up_s, "down_splits": dn_s, "error": str(exc)[:140]})
                continue
            hb, ob = e.alloc_buffers()
            e.run(lat, sel_b, rw_b, hb, ob)
            ttnn.synchronize_device(md)
            got_pt = ttnn.to_torch(ttnn.get_device_tensors(ob)[0])[0, 0, 0, :].float()
            max_diff = float((got_pt - ref_out_pt).abs().max().item())
            ms = bench_batched_trace(sess, f"k1_{up_s}_{dn_s}", lambda e=e, hb=hb, ob=ob: e.run(lat, sel_b, rw_b, hb, ob), reps_per_trace=10, traces=20)
            k1_bytes = 10 * (768 * 512 + 512 * 768) * 1.0625
            k1_results.append({
                "up_splits": up_s, "down_splits": dn_s,
                "ms": round(ms, 4), "ms_28x": round(28 * ms, 3),
                "bw_gbs": round((k1_bytes / 1e9) / (ms / 1e3), 1),
                "max_diff_vs_ref": max_diff,
            })
            hb.deallocate(True); ob.deallocate(True)

        # 3. Linear program_config sweeps (exact 0.0 bit-identity check)
        x3072 = ttnn.from_torch(torch.randn(1, 1, 1, 3072, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
        x1792 = ttnn.from_torch(torch.randn(1, 1, 1, 1792, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(md))
        cfg_hifi4 = model.cfgs["hifi4_fp32"]

        def sweep_linear(label: str, x, w, K: int, N: int, cur_pc, in0_cands, out_mem=ttnn.L1_MEMORY_CONFIG, n_layers: int = 28):
            ref_t = ttnn.linear(x, w, dtype=ttnn.float32, memory_config=out_mem, program_config=cur_pc, compute_kernel_config=cfg_hifi4)
            ref_pt = ttnn.to_torch(ttnn.get_device_tensors(ref_t)[0])[0, 0, 0, :].float().clone()
            ref_t.deallocate(True)
            rows = []
            for ibw in in0_cands:
                if (K // 32) % ibw != 0:
                    continue
                pc = make_1d_mcast_cfg(K, N, in0_block_w=ibw)
                o = ttnn.linear(x, w, dtype=ttnn.float32, memory_config=out_mem, program_config=pc, compute_kernel_config=cfg_hifi4)
                got = ttnn.to_torch(ttnn.get_device_tensors(o)[0])[0, 0, 0, :].float()
                mdiff = float((got - ref_pt).abs().max().item())
                o.deallocate(True)
                def _op(pc=pc):
                    t = ttnn.linear(x, w, dtype=ttnn.float32, memory_config=out_mem, program_config=pc, compute_kernel_config=cfg_hifi4)
                    t.deallocate(False)
                ms = bench_batched_trace(sess, f"lin_{label}_{ibw}", _op, reps_per_trace=10 if n_layers > 1 else 5, traces=15)
                bw = (K * N * 1.0625 / 1e9) / (ms / 1e3)
                rows.append({"in0_block_w": ibw, "ms": round(ms, 4), "total_ms": round(n_layers * ms, 3), "bw_gbs": round(bw, 1), "max_diff": mdiff})
            return rows

        lin_sweeps = {
            "moe_w_su_28x": sweep_linear("su", x1792, moe.w_su, 1792, 3072, moe.pc_su, [1, 2, 4, 7, 8, 14, 28], n_layers=28),
            "moe_w_gd_28x": sweep_linear("gd", x3072, moe.w_gd, 3072, 1280, moe.pc_gd, [2, 4, 6, 8, 12, 16, 24], n_layers=28),
            "moe_sh_w1_28x": sweep_linear("sh1", x3072, moe.sh_w1, 3072, 1024, moe.pc_sh1, [2, 4, 6, 8, 12, 16, 24], n_layers=28),
            "gdp_wqkvgdb_32x": sweep_linear("qkv", x3072, gdp.wqkvgdb, 3072, 4672, gdp.pc_qkvgdb, [2, 4, 6, 8, 12], n_layers=32),
            "lm_head_1x": sweep_linear("lm", x3072, model.lm_head_w, 3072, 65536, model.pc_lm_head, [2, 3, 4, 6, 8], out_mem=ttnn.DRAM_MEMORY_CONFIG, n_layers=1),
        }

        out = {
            "all_reduce_us": {
                "l1_oneshot_fp32_20x_in_trace": round(ar_l1_us, 2),
                "l1_oneshot_fp32_1x_per_trace": round(ar_l1_single_us, 2),
                "dram_interleaved_20x_in_trace": round(ar_dram_us, 2),
                "trace_launch_overhead_us": round(ar_l1_single_us - ar_l1_us, 2),
            },
            "k1_experts_rows1": k1_results,
            "linear_sweeps": lin_sweeps,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2), flush=True)

        for t in (ar_l1, sel_b, rw_b, h_ref, out_ref, lat, scores, keys, x3072, x1792):
            t.deallocate(True)
        model.deallocate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
