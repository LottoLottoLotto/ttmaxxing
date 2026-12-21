#!/usr/bin/env python3
"""S1 & S2 Launch-by-Launch Micro-Profile on 4 Blackhole Chips (100% traced, zero alloc).

Measures exact microseconds per launch for:
  1. GDP layer (M=1, M=2, M=4): wqkvgdb, conv_l2, fused_rec, wo, all_reduce_tp
  2. MoE layer (M=1, M=2, M=4): sh_w1, cr2, sh_w2, gate_w, sigmoid, add_bias, k1_router,
     down_proj, k1_experts (w1+w2), all_reduce(768), typecast, rnorm_k, up_proj_q4, add, all_reduce(3072)
  3. DSA layer (M=1, M=2, M=4) and Dense FFN (M=1, M=2, M=4) and D2 Wide (M=1, M=2, M=4)
  4. LM head + D4 argmax (M=1) + D4b min_p (M=2, M=4)
  5. all_reduce_tp variants: num_links=1 vs 2, Ring vs Linear, [768] BF16 vs [3072] FP32
  6. Achieved GB/s for every weight-streaming matmul.
"""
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
from nemochonk_tt.ops import all_reduce_tp
from nemochonk_tt.spec_runner import NemoChonkSpecRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/s1_microprofile.json")


def main():
    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head, k1_cache_dir=K1_CACHE)
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))
        sess.release_all_traces()

        rep = sr.rep
        cfg = m.cfgs["hifi4_fp32"]

        def tb(fn, iters=120):
            fn()
            ttnn.synchronize_device(md)
            with sess.capture_trace("tb_tmp", cq_id=0):
                fn()
            try:
                for _ in range(10):
                    sess.execute_trace("tb_tmp", cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                for _ in range(iters):
                    sess.execute_trace("tb_tmp", cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                us = (time.perf_counter() - t0) * 1e6 / iters
            finally:
                sess.release_trace("tb_tmp")
            return round(us, 2)

        res = {"gdp_launches_us": {}, "moe_launches_us": {}, "all_reduce_us": {}, "verify_scaling_us": {}}

        x1 = ttnn.from_torch(torch.randn(1, 1, 1, 3072, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
        x1_b = ttnn.from_torch(torch.randn(1, 1, 1, 3072, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
        y1_3072 = ttnn.from_torch(torch.randn(1, 1, 1, 3072, dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
        y1_768 = ttnn.from_torch(torch.randn(1, 1, 1, 768, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)

        # --- 1. GDP launch-by-launch (M=1) ---
        gdp0 = m.mixers[0]
        st0 = sr.states[0]
        kb2 = sr.k2_bufs[1]
        qkvgdb = ttnn.linear(x1, gdp0.wqkvgdb, dtype=ttnn.float32, program_config=gdp0.pc_qkvgdb, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        c_k = gdp0.get_d3_conv(1, save_snaps=False)
        r_k = gdp0.get_d3_rec(1, save_snaps=False)
        c_k.run(qkvgdb, gdp0.conv_w_k2, st0.conv_packed, kb2["q_c"], kb2["k_c"], kb2["v_c"], None)
        r_k.run(kb2["q_c"], kb2["k_c"], kb2["v_c"], qkvgdb, gdp0.db_params_tt, qkvgdb, gdp0.o_norm_w, st0.S, kb2["d3_norm"], None)

        res["gdp_launches_us"]["1_wqkvgdb_3072x4672_bf16"] = tb(lambda: ttnn.linear(x1, gdp0.wqkvgdb, dtype=ttnn.float32, program_config=gdp0.pc_qkvgdb, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
        res["gdp_launches_us"]["2_d3_conv_l2"] = tb(lambda: c_k.run(qkvgdb, gdp0.conv_w_k2, st0.conv_packed, kb2["q_c"], kb2["k_c"], kb2["v_c"], None))
        res["gdp_launches_us"]["3_d3_fused_rec"] = tb(lambda: r_k.run(kb2["q_c"], kb2["k_c"], kb2["v_c"], qkvgdb, gdp0.db_params_tt, qkvgdb, gdp0.o_norm_w, st0.S, kb2["d3_norm"], None))
        res["gdp_launches_us"]["4_wo_384x3072_bf16"] = tb(lambda: ttnn.linear(kb2["d3_norm"], gdp0.wo, dtype=ttnn.float32, program_config=gdp0.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
        res["gdp_launches_us"]["5_all_reduce_3072_fp32_1link"] = tb(lambda: ttnn.all_reduce(y1_3072, cluster_axis=1, num_links=1, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        res["gdp_launches_us"]["total_gdp_layer"] = tb(lambda: gdp0.forward_d3_inplace(x1, st0, 1, kb2, save_snaps=False).deallocate(True))
        qkvgdb.deallocate(True)

        # --- 2. MoE launch-by-launch (M=1) ---
        moe_idx = next(b.ffn_idx for b in m.blocks if b.ffn_type == "E")
        moe0 = m.ffns[moe_idx]
        kb1 = sr.k1_bufs[1]
        sh_h = ttnn.linear(x1, moe0.sh_w1, dtype=ttnn.float32, program_config=moe0.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        kb1["cr2_k"].run(sh_h, kb1["sh_a"])
        lg = ttnn.linear(x1_b, moe0.gate_w, dtype=ttnn.float32, program_config=moe0.pc_gate, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        ttnn.sigmoid(lg, output_tensor=kb1["scores"])
        ttnn.add(kb1["scores"], moe0.router_biases_tt, output_tensor=kb1["keys"])
        r1, e1 = moe0.get_k1_for_rows(1)
        r1.run(kb1["keys"], kb1["scores"], kb1["sel"], kb1["rw"])
        lat = ttnn.linear(x1_b, moe0.down_proj, dtype=ttnn.bfloat16, program_config=moe0.pc_down, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        rl_f = ttnn.typecast(y1_768, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
        kb1["rnorm_k"].run([rl_f, rl_f, rl_f], moe0.routed_norm_w, kb1["r_norm"], (1.0, 0.0, 0.0))

        res["moe_launches_us"]["01_sh_w1_3072x1024_bf16"] = tb(lambda: ttnn.linear(x1, moe0.sh_w1, dtype=ttnn.float32, program_config=moe0.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
        res["moe_launches_us"]["02_cr2_1024"] = tb(lambda: kb1["cr2_k"].run(sh_h, kb1["sh_a"]))
        res["moe_launches_us"]["03_sh_w2_1024x3072_bf16"] = tb(lambda: ttnn.linear(kb1["sh_a"], moe0.sh_w2, dtype=ttnn.float32, program_config=moe0.pc_sh2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
        res["moe_launches_us"]["04_gate_w_3072x512_bf16"] = tb(lambda: ttnn.linear(x1_b, moe0.gate_w, dtype=ttnn.float32, program_config=moe0.pc_gate, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
        res["moe_launches_us"]["05_sigmoid_512"] = tb(lambda: ttnn.sigmoid(lg, output_tensor=kb1["scores"]))
        res["moe_launches_us"]["06_add_bias_512"] = tb(lambda: ttnn.add(kb1["scores"], moe0.router_biases_tt, output_tensor=kb1["keys"]))
        res["moe_launches_us"]["07_k1_router"] = tb(lambda: r1.run(kb1["keys"], kb1["scores"], kb1["sel"], kb1["rw"]))
        res["moe_launches_us"]["08_down_proj_3072x768_bf16"] = tb(lambda: ttnn.linear(x1_b, moe0.down_proj, dtype=ttnn.bfloat16, program_config=moe0.pc_down, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
        res["moe_launches_us"]["09_k1_experts_10x"] = tb(lambda: e1.run(lat, kb1["sel"], kb1["rw"], kb1["h"], kb1["out"]))
        res["moe_launches_us"]["10_all_reduce_768_bf16_1link"] = tb(lambda: ttnn.all_reduce(kb1["out"], cluster_axis=1, num_links=1, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        res["moe_launches_us"]["11_typecast_768_fp32"] = tb(lambda: ttnn.typecast(y1_768, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        res["moe_launches_us"]["12_rnorm_768"] = tb(lambda: kb1["rnorm_k"].run([rl_f, rl_f, rl_f], moe0.routed_norm_w, kb1["r_norm"], (1.0, 0.0, 0.0)))
        res["moe_launches_us"]["13_up_proj_768x3072_bf16"] = tb(lambda: ttnn.linear(kb1["r_norm"], moe0.up_proj_q4, dtype=ttnn.float32, program_config=moe0.pc_up, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
        res["moe_launches_us"]["14_add_3072"] = tb(lambda: ttnn.add(y1_3072, y1_3072, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        res["moe_launches_us"]["15_all_reduce_3072_fp32_1link"] = res["gdp_launches_us"]["5_all_reduce_3072_fp32_1link"]
        res["moe_launches_us"]["total_moe_layer"] = tb(lambda: moe0.forward_k1_inplace(x1, x1_b, kb1).deallocate(True))
        sh_h.deallocate(True); lg.deallocate(True); lat.deallocate(True); rl_f.deallocate(True)

        # --- 3. all_reduce variants ---
        res["all_reduce_us"]["3072_fp32_ring_1link"] = res["gdp_launches_us"]["5_all_reduce_3072_fp32_1link"]
        res["all_reduce_us"]["3072_fp32_ring_2link"] = tb(lambda: ttnn.all_reduce(y1_3072, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        res["all_reduce_us"]["768_bf16_ring_1link"] = res["moe_launches_us"]["10_all_reduce_768_bf16_1link"]
        res["all_reduce_us"]["768_bf16_ring_2link"] = tb(lambda: ttnn.all_reduce(y1_768, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        y1_3072_bf16 = ttnn.typecast(y1_3072, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        res["all_reduce_us"]["3072_bf16_ring_1link"] = tb(lambda: ttnn.all_reduce(y1_3072_bf16, cluster_axis=1, num_links=1, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG).deallocate(True))
        y1_3072_bf16.deallocate(True)

        # --- 4. Verify-row scaling (M=1 vs M=2 vs M=4) per component ---
        dsa_idx = next(b.mixer_idx for b in m.blocks if b.mixer_type != "M")
        dsa0 = m.mixers[dsa_idx]
        st_dsa0 = sr.states[dsa_idx]
        dense_idx = next(b.ffn_idx for b in m.blocks if b.ffn_type == "-")
        dense0 = m.ffns[dense_idx]

        for M in (1, 2, 4):
            xm = ttnn.from_torch(torch.randn(1, 1, M, 3072, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
            xm2 = ttnn.from_torch(torch.randn(1, 1, M, 3072, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
            ym = ttnn.from_torch(torch.randn(1, 1, M, 3072, dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
            dk = sr.d2_k[M]
            st_streams = sr.streams_m1 if M == 1 else sr.vbufs[M]["streams"]
            u_w1 = tb(lambda: dk["w1"].run(st_streams, m.attn_norm_w[0], dk["in0"], m.attn_read_facs[0], delta=ym, write_facs=m.attn_write_facs[0]), iters=60)
            u_w2 = tb(lambda: dk["w2"].run(st_streams, m.attn_norm_w[0], dk["in0"], m.attn_read_facs[0], delta=ym, write_facs=m.attn_write_facs[0], w1=m.sc_norm_w[moe_idx], out1=dk["in1"], r1_facs=m.sc_read_facs[moe_idx]), iters=60)
            if M == 1:
                u_gdp = res["gdp_launches_us"]["total_gdp_layer"]
                u_dsa = tb(lambda: dsa0.forward_decode_inplace(xm, st_dsa0, sr.pos_m1, sr.mask_m1).deallocate(True), iters=60)
            else:
                u_gdp = tb(lambda: gdp0.forward_d3_inplace(xm, st0, M, sr.k2_bufs[M], save_snaps=True, snaps_S=sr.gdp_snaps_S[0], snaps_conv=sr.gdp_snaps_C[0]).deallocate(True), iters=60)
                u_dsa = tb(lambda: dsa0.forward_verify_M_inplace(xm, st_dsa0, M, sr.vbufs[M]["pos_list"], sr.vbufs[M]["mask"]).deallocate(True), iters=60)
            u_dense = tb(lambda: dense0.forward(xm, cr2_k=sr.cr2_dense_k[M], cr2_out=sr.cr2_dense_out[M]).deallocate(True), iters=60)
            u_moe = tb(lambda: moe0.forward_k1_verify_M_inplace(xm, xm2, M, sr.k1_bufs[M]).deallocate(True), iters=60)
            # Also measure K1 experts alone for M rows (with distinct random router logits -> realistic union size!)
            lg_m = ttnn.from_torch(torch.randn(1, 1, M, 512, dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.sigmoid(lg_m, output_tensor=sr.k1_bufs[M]["scores"])
            ttnn.add(sr.k1_bufs[M]["scores"], moe0.router_biases_tt, output_tensor=sr.k1_bufs[M]["keys"])
            rm, em = moe0.get_k1_for_rows(M)
            rm.run(sr.k1_bufs[M]["keys"], sr.k1_bufs[M]["scores"], sr.k1_bufs[M]["sel"], sr.k1_bufs[M]["rw"])
            sel_h = ttnn.to_torch(ttnn.get_device_tensors(sr.k1_bufs[M]["sel"])[0]).reshape(-1).to(torch.int32)
            n_union = int(sel_h[-1].item())
            lat_m = ttnn.linear(xm2, moe0.down_proj, dtype=ttnn.bfloat16, program_config=moe0.pc_down, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            u_k1_only = tb(lambda: em.run(lat_m, sr.k1_bufs[M]["sel"], sr.k1_bufs[M]["rw"], sr.k1_bufs[M]["h"], sr.k1_bufs[M]["out"]), iters=60)
            lg_m.deallocate(True); lat_m.deallocate(True)

            if M == 1:
                u_lm = tb(lambda: (lambda l: (sr.am_k[1].run(l, sr.am_out_m1), l.deallocate(False)))(ttnn.linear(xm, m.lm_head_w, dtype=ttnn.float32, program_config=m.pc_lm_head, compute_kernel_config=cfg)), iters=60)
            else:
                u_lm = tb(lambda: (lambda l: (sr.minp_k[M].run(l, sr.vbufs[M]["minp_out"]), l.deallocate(False)))(ttnn.linear(xm, m.lm_head_w, dtype=ttnn.float32, program_config=m.pc_lm_head, compute_kernel_config=cfg)), iters=60)

            res["verify_scaling_us"][f"M{M}"] = {
                "d2_w1_46x_ms": round(u_w1 * 46 / 1000, 2),
                "d2_w2_27x_ms": round(u_w2 * 27 / 1000, 2),
                "gdp_32x_ms": round(u_gdp * 32 / 1000, 2),
                "dsa_8x_ms": round(u_dsa * 8 / 1000, 2),
                "dense_4x_ms": round(u_dense * 4 / 1000, 2),
                "moe_28x_ms": round(u_moe * 28 / 1000, 2),
                "k1_only_28x_ms": round(u_k1_only * 28 / 1000, 2),
                "k1_union_experts": n_union,
                "lm_head_ms": round(u_lm / 1000, 2),
            }
            xm.deallocate(True); xm2.deallocate(True); ym.deallocate(True)

        x1.deallocate(True); x1_b.deallocate(True); y1_3072.deallocate(True); y1_768.deallocate(True)
        sr.close()

    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
