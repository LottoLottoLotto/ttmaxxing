#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""S1 Fresh Per-Sublayer & Per-Op Traced Profile of the 15.1 ms Short-Context Plain Decode Step.

Measures on the current default build (v0.86.0, BFP8+GPTQ non-expert, one-shot FP32 all_reduce,
LC1 exact sparse <=2048 fast path) with TT_METAL_TRACE_ALLOC_TRACKING=1:
  - Full traced decode_m1_short step (ms/step, tok/s)
  - Per-sublayer & per-op traced times (50-iter traces) summed to reconcile against the full step
  - Achieved DRAM read bandwidth (GB/s per chip) for the dominant weight-streaming kernels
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
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.blocks.ops import all_gather_tp, all_reduce_tp
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/s1_plain_decode_profile.json")


def bench_trace(sess: DeviceSession, name: str, fn, *, warmup: int = 3, iters: int = 40) -> float:
    """Warmup, capture trace, execute `iters` times, release trace; return ms/iter."""
    md = sess.mesh_device
    for _ in range(warmup):
        fn()
    ttnn.synchronize_device(md)
    with sess.capture_trace(name, cq_id=0):
        fn()
    # Warmup trace
    for _ in range(5):
        sess.execute_trace(name, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.execute_trace(name, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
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
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs,
            model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=33024, k1_cache_dir=K1_CACHE, use_bfp8=True,
        )
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=33024, verify_widths=(2,))

        # 1. Measure full decode_m1_short trace directly (pos=64)
        runner.reset_states()
        for p in range(64):
            runner.step_m1(100 + p, p)
        ttnn.synchronize_device(md)
        for _ in range(5):
            sess.execute_trace("decode_m1_short", cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        N_FULL = 50
        for _ in range(N_FULL):
            sess.execute_trace("decode_m1_short", cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        full_m1_ms = (time.perf_counter() - t0) * 1000.0 / N_FULL

        # Also measure host-included step_m1 (including H2D tok/pos + D2H minp_out)
        t0 = time.perf_counter()
        for i in range(30):
            runner.step_m1(1000 + i, 64 + i)
        ttnn.synchronize_device(md)
        step_m1_host_ms = (time.perf_counter() - t0) * 1000.0 / 30

        sess.release_all_traces()

        # Representative layers
        gdp_mi = next(b.mixer_idx for b in model.blocks if b.mixer_type == "M")
        dsa_mi = next(b.mixer_idx for b in model.blocks if b.mixer_type == "*")
        dense_fi = next(b.ffn_idx for b in model.blocks if b.ffn_type == "-")
        moe_fi = next(b.ffn_idx for b in model.blocks if b.ffn_type == "E")

        gdp = model.mixers[gdp_mi]
        dsa = model.mixers[dsa_mi]
        dense = model.ffns[dense_fi]
        moe = model.ffns[moe_fi]

        dk = runner.d2_k[1]
        r1, w1, w2, in0, in1 = dk["r1"], dk["w1"], dk["w2"], dk["in0"], dk["in1"]
        kb = runner.k1_bufs[1]
        k2b = runner.k2_bufs[1]

        # Ensure mask_m1_short is populated
        gt_s = ttnn.gt(runner._arange_m1_short, runner.pos_f_m1)
        ttnn.mul(gt_s, -1e9, output_tensor=runner.mask_m1_short)
        gt_s.deallocate(True)

        # 2. Micro-traces per sublayer & per op
        def op_embed():
            e = ttnn.embedding(runner.tok_m1, model.emb_w, layout=ttnn.TILE_LAYOUT)
            e4 = ttnn.reshape(e, (1, 1, 1, 768)); e.deallocate(False)
            eb = all_gather_tp(e4, dim=3)
            ef = ttnn.typecast(eb, ttnn.float32); eb.deallocate(True)
            for i in range(3):
                ttnn.copy(ef, runner.streams_m1[i])
            ef.deallocate(True)

        embed_ms = bench_trace(sess, "p_embed", op_embed)

        # Mask update
        def op_mask_short():
            g = ttnn.gt(runner._arange_m1_short, runner.pos_f_m1)
            ttnn.mul(g, -1e9, output_tensor=runner.mask_m1_short)
            g.deallocate(True)
        mask_ms = bench_trace(sess, "p_mask", op_mask_short)

        # D2 wide rmsnorm
        delta_dummy = ttnn.empty([1, 1, 1, 3072], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG)
        w1_ms = bench_trace(sess, "p_d2_w1", lambda: w1.run(runner.streams_m1, model.attn_norm_w[gdp_mi], in0, model.attn_read_facs[gdp_mi], delta=delta_dummy, write_facs=model.attn_write_facs[gdp_mi]))
        w2_ms = bench_trace(sess, "p_d2_w2", lambda: w2.run(runner.streams_m1, model.attn_norm_w[gdp_mi], in0, model.attn_read_facs[gdp_mi], delta=delta_dummy, write_facs=model.attn_write_facs[gdp_mi], w1=model.sc_norm_w[moe_fi], out1=in1, r1_facs=model.sc_read_facs[moe_fi]))

        # Standalone one-shot FP32 all_reduce
        ar_in = ttnn.empty([1, 1, 1, 3072], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG)
        def op_ar():
            o = all_reduce_tp(ar_in, consume_input=False)
            o.deallocate(False)
        ar_ms = bench_trace(sess, "p_ar", op_ar, iters=100)

        # GDP full + sub-ops
        def op_gdp_full():
            o = gdp.forward_d3_inplace(in0, runner.states[gdp_mi], 1, k2b, save_snaps=False)
            o.deallocate(False)
        gdp_full_ms = bench_trace(sess, "p_gdp_full", op_gdp_full)

        def op_gdp_qkvgdb():
            o = ttnn.linear(in0, gdp.wqkvgdb, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, program_config=gdp.pc_qkvgdb, compute_kernel_config=gdp.cfgs["hifi4_fp32"])
            o.deallocate(False)
        gdp_qkvgdb_ms = bench_trace(sess, "p_gdp_qkvgdb", op_gdp_qkvgdb)

        def op_gdp_wo():
            o = ttnn.linear(k2b["d3_norm"], gdp.wo, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, program_config=gdp.pc_wo, compute_kernel_config=gdp.cfgs["hifi4_fp32"])
            o.deallocate(False)
        gdp_wo_ms = bench_trace(sess, "p_gdp_wo", op_gdp_wo)

        # DSA full (<=2048 direct_mask_buf fast path)
        def op_dsa_full():
            st = runner.states[dsa_mi]
            o = dsa.forward_sparse_decode_inplace(
                in0, st.k_cache_paged, st.v_cache_paged, st.idx_k_cache_paged,
                1, [runner.pos_m1], [st.page_table], runner.pos_m1, st.page_table,
                runner.lc1_bufs[1], kv_len_limit=2048, layer_key=dsa_mi, direct_mask_buf=runner.mask_m1_short,
            )
            o.deallocate(False)
        dsa_full_ms = bench_trace(sess, "p_dsa_full", op_dsa_full)

        # Dense FFN full + sub-ops
        def op_dense_full():
            o = dense.forward(in0, cr2_k=runner.cr2_dense_k[1], cr2_out=runner.cr2_dense_out[1])
            o.deallocate(False)
        dense_full_ms = bench_trace(sess, "p_dense_full", op_dense_full)

        # MoE full + sub-ops
        def op_moe_full():
            o = moe.forward_k1_inplace(in0, in1, kb)
            o.deallocate(False)
        moe_full_ms = bench_trace(sess, "p_moe_full", op_moe_full)

        # MoE sub-ops: gate_down, fused_router, k1_experts, shared_up, up_proj
        def op_moe_gd():
            o = ttnn.linear(in0, moe.w_gd, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, program_config=moe.pc_gd, compute_kernel_config=moe.cfgs["hifi4_fp32"])
            o.deallocate(False)
        moe_gd_ms = bench_trace(sess, "p_moe_gd", op_moe_gd)

        gd_dummy = ttnn.empty([1, 1, 1, 1280], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG)
        moe_rf_ms = bench_trace(sess, "p_moe_rf", lambda: kb["rf_k"].run(gd_dummy, moe.router_biases_32_tt, kb["sel"], kb["rw"], kb["lat"]))

        # Run fused_router once so kb["sel"] has valid expert indices [0..511]
        kb["rf_k"].run(gd_dummy, moe.router_biases_32_tt, kb["sel"], kb["rw"], kb["lat"])
        ttnn.synchronize_device(md)
        _, e1 = moe.get_k1_for_rows(1)
        moe_k1_ms = bench_trace(sess, "p_moe_k1", lambda: e1.run(kb["lat"], kb["sel"], kb["rw"], kb["h"], kb["out"]), iters=50)

        def op_moe_shared_w1():
            o = ttnn.linear(in1, moe.sh_w1, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, program_config=moe.pc_sh1, compute_kernel_config=moe.cfgs["hifi4_fp32"])
            o.deallocate(False)
        moe_sw1_ms = bench_trace(sess, "p_moe_sw1", op_moe_shared_w1)

        def op_moe_up_sw2():
            o = ttnn.linear(kb["su_in"], moe.w_su, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, program_config=moe.pc_su, compute_kernel_config=moe.cfgs["hifi4_fp32"])
            o.deallocate(False)
        moe_usw2_ms = bench_trace(sess, "p_moe_usw2", op_moe_up_sw2)

        # LM head + minp
        def op_lm_head():
            lg = ttnn.linear(runner.h_norm_m1, model.lm_head_w, dtype=ttnn.float32, program_config=model.pc_lm_head, compute_kernel_config=model.cfgs["hifi4_fp32"])
            ttnn.copy(lg, runner.logits_m1)
            runner.minp_k[1].run(lg, runner.minp_out_m1)
            lg.deallocate(False)
        lm_head_ms = bench_trace(sess, "p_lm_head", op_lm_head)

        def op_lm_linear_only():
            lg = ttnn.linear(runner.h_norm_m1, model.lm_head_w, dtype=ttnn.float32, program_config=model.pc_lm_head, compute_kernel_config=model.cfgs["hifi4_fp32"])
            lg.deallocate(False)
        lm_linear_ms = bench_trace(sess, "p_lm_lin", op_lm_linear_only)

        # Totals & reconciliation
        # Counts in NemoChonk-Nano-95B: 32 GDP, 8 DSA, 4 Dense, 28 MoE = 72 sublayers
        # D2 calls: 1 initial r1 + 28 w2 (before MoE blocks) + 44 w1 (remaining) = 73 D2 calls
        # All-reduces: 32 GDP + 8 DSA + 4 Dense + 28 MoE = 72? Wait: MoE has 1 AR (shared+up fused), GDP 1, DSA 1, Dense 1 = 72 ARs!
        totals = {
            "embed_ms": round(embed_ms, 4),
            "mask_short_ms": round(mask_ms, 4),
            "d2_wide_73x_ms": round(45 * w1_ms + 28 * w2_ms, 4),
            "gdp_32x_ms": round(32 * gdp_full_ms, 4),
            "dsa_8x_ms": round(8 * dsa_full_ms, 4),
            "dense_4x_ms": round(4 * dense_full_ms, 4),
            "moe_28x_ms": round(28 * moe_full_ms, 4),
            "lm_head_minp_ms": round(lm_head_ms, 4),
        }
        sum_parts = sum(totals.values())

        # DRAM bandwidth per chip for key weight-streaming ops (BFP8 = 1.0625 B/elem)
        # k1_experts: 10 active experts x (768*512 + 512*768) = 7,864,320 elems/chip -> 8.356 MB/chip/layer
        k1_bytes_per_chip = 10 * (768 * 512 + 512 * 768) * 1.0625
        # gdp_wqkvgdb: 3072 * 4736 BFP8 = 15.46 MB/chip/layer
        qkvgdb_bytes_per_chip = 3072 * 4736 * 1.0625
        # lm_head: 3072 * 65536 BFP8 = 213.91 MB/chip
        lm_bytes_per_chip = 3072 * 65536 * 1.0625
        # moe_usw2: 1792 * 3072 BFP8 = 5.85 MB/chip/layer
        usw2_bytes_per_chip = 1792 * 3072 * 1.0625

        out = {
            "stage": "S1_Plain_Decode_Short_Profile",
            "precision": "bfp8",
            "pin": "v0.86.0 (33a2dc1c)",
            "full_traced_m1_short_ms": round(full_m1_ms, 4),
            "full_traced_tok_s": round(1000.0 / full_m1_ms, 2),
            "step_m1_with_host_ms": round(step_m1_host_ms, 4),
            "step_m1_with_host_tok_s": round(1000.0 / step_m1_host_ms, 2),
            "host_io_overhead_ms": round(step_m1_host_ms - full_m1_ms, 4),
            "sum_of_parts_ms": round(sum_parts, 4),
            "unexplained_gap_ms": round(full_m1_ms - sum_parts, 4),
            "totals_ms": totals,
            "per_layer_ms": {
                "d2_w1": round(w1_ms, 4),
                "d2_w2": round(w2_ms, 4),
                "all_reduce_oneshot_fp32": round(ar_ms, 4),
                "all_reduce_100x_total": round(100 * ar_ms, 4),
                "gdp_full": round(gdp_full_ms, 4),
                "gdp_wqkvgdb": round(gdp_qkvgdb_ms, 4),
                "gdp_wo": round(gdp_wo_ms, 4),
                "gdp_other_k2_ar": round(gdp_full_ms - gdp_qkvgdb_ms - gdp_wo_ms, 4),
                "dsa_full_short": round(dsa_full_ms, 4),
                "dense_full": round(dense_full_ms, 4),
                "moe_full": round(moe_full_ms, 4),
                "moe_gate_down": round(moe_gd_ms, 4),
                "moe_fused_router": round(moe_rf_ms, 4),
                "moe_k1_experts": round(moe_k1_ms, 4),
                "moe_shared_w1": round(moe_sw1_ms, 4),
                "moe_up_sw2": round(moe_usw2_ms, 4),
                "moe_other_ar_cr2_norm": round(moe_full_ms - moe_gd_ms - moe_rf_ms - moe_k1_ms - moe_sw1_ms - moe_usw2_ms, 4),
                "lm_head_linear_only": round(lm_linear_ms, 4),
                "lm_head_copy_minp": round(lm_head_ms - lm_linear_ms, 4),
            },
            "dram_bw_per_chip_gbs": {
                "k1_experts": round((k1_bytes_per_chip / 1e9) / (moe_k1_ms / 1e3), 1),
                "gdp_wqkvgdb": round((qkvgdb_bytes_per_chip / 1e9) / (gdp_qkvgdb_ms / 1e3), 1),
                "lm_head_linear": round((lm_bytes_per_chip / 1e9) / (lm_linear_ms / 1e3), 1),
                "moe_up_sw2": round((usw2_bytes_per_chip / 1e9) / (moe_usw2_ms / 1e3), 1),
            },
        }
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2), flush=True)

        delta_dummy.deallocate(True)
        ar_in.deallocate(True)
        gd_dummy.deallocate(True)
        runner.close(); mtp.deallocate(); model.deallocate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
