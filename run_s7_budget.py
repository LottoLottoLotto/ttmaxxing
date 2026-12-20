"""S7 4-Chip Traced Micro-Budget (M=1, M=4, and MTP-1) after S6 v2 fusion.
Measures each sublayer family & op inside traced execution so every remaining ms is accounted for.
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
from nemochonk_tt.spec_runner import NemoChonkSpecRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"


def bench_fn(sess: DeviceSession, name: str, fn, iters: int = 30) -> float:
    fn()
    ttnn.synchronize_device(sess.mesh_device)
    with sess.capture_trace(name):
        fn()
    for _ in range(5):
        sess.execute_trace(name, blocking=False)
    ttnn.synchronize_device(sess.mesh_device)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.execute_trace(name, blocking=False)
    ttnn.synchronize_device(sess.mesh_device)
    us = (time.perf_counter() - t0) * 1e6 / iters
    sess.release_trace(name)
    return round(us, 2)


def main():
    out = {}
    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=180) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(md, MODEL_DIR, cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE, session=sess)
        mtp = MTPHeadTT(md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head, k1_cache_dir=K1_CACHE)
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        # 1. Full M=1, M=2, M=4, and MTP-1 traced latencies
        sr.reset_states()
        for pos, tid in enumerate([1, 3, 100, 200, 4]):
            sr.step_m1(tid, pos, return_logits=False)
        for label, tid_name in [("full_m1", "decode_m1"), ("full_m2", "verify_m2"), ("full_m4", "verify_m4"), ("full_mtp1", "mtp_step")]:
            for _ in range(5):
                sess.execute_trace(tid_name, blocking=False)
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            N = 20
            for _ in range(N):
                sess.execute_trace(tid_name, blocking=False)
            ttnn.synchronize_device(md)
            out[label + "_ms"] = round((time.perf_counter() - t0) * 1e3 / N, 3)
        print("Full traces (ms):", {k: out[k] for k in ("full_m1_ms", "full_m2_ms", "full_m4_ms", "full_mtp1_ms")}, flush=True)

        # Release full traces so we have plenty of trace region for per-sublayer micro-traces
        sr.sess.release_all_traces()

        gdp0 = m.mixers[0]
        dsa0 = m.mixers[next(blk.mixer_idx for blk in m.blocks if blk.mixer_type == "*")]
        moe0 = m.ffns[next(blk.ffn_idx for blk in m.blocks if blk.ffn_type == "E")]
        den0 = m.ffns[next(blk.ffn_idx for blk in m.blocks if blk.ffn_type == "-")]

        out["per_layer_us"] = {}
        for M in (1, 4):
            dk = sr.d2_k[M]
            kb = sr.k1_bufs[M]
            k2b = sr.k2_bufs[M]
            st_gdp = sr.states[0]
            st_dsa = sr.states[dsa0.idx]
            streams = sr.streams_m1 if M == 1 else sr.vbufs[M]["streams"]
            pos_arg = sr.pos_m1 if M == 1 else sr.vbufs[M]["pos_list"]
            mask_arg = sr.mask_m1 if M == 1 else sr.vbufs[M]["mask"]
            snS = sr.gdp_snaps_S[0] if M > 1 else None
            snC = sr.gdp_snaps_C[0] if M > 1 else None

            res_m = {}
            # D2 wide norm (w1 and w2)
            res_m["d2_w1"] = bench_fn(sess, f"d2w1_M{M}", lambda: dk["w1"].run(streams, m.attn_norm_w[0], dk["in0"], m.attn_read_facs[0], delta=dk["in0"], write_facs=m.attn_write_facs[0]))
            res_m["d2_w2"] = bench_fn(sess, f"d2w2_M{M}", lambda: dk["w2"].run(streams, m.attn_norm_w[0], dk["in0"], m.attn_read_facs[0], delta=dk["in0"], write_facs=m.attn_write_facs[0], w1=m.sc_norm_w[moe0.idx], out1=dk["in1"], r1_facs=m.sc_read_facs[moe0.idx]))
            # GDP full + breakdown
            def _gdp_full():
                y = gdp0.forward_d3_inplace(dk["in0"], st_gdp, M, k2b, save_snaps=(M > 1), snaps_S=snS, snaps_conv=snC)
                y.deallocate(True)
            res_m["gdp_full"] = bench_fn(sess, f"gdp_M{M}", _gdp_full)
            # MoE full
            def _moe_full():
                y = moe0.forward_k1_verify_M_inplace(dk["in0"], dk["in1"], M, kb)
                y.deallocate(True)
            res_m["moe_full"] = bench_fn(sess, f"moe_M{M}", _moe_full)
            # Dense full
            def _den_full():
                y = den0.forward(dk["in0"], cr2_k=sr.cr2_dense_k[M], cr2_out=sr.cr2_dense_out[M])
                y.deallocate(True)
            res_m["dense_full"] = bench_fn(sess, f"den_M{M}", _den_full)
            # DSA full
            def _dsa_full():
                if M == 1:
                    y = dsa0.forward_decode_inplace(dk["in0"], st_dsa, pos_arg, mask_arg)
                else:
                    y = dsa0.forward_verify_M_inplace(dk["in0"], st_dsa, pos_arg, mask_arg, M)
                y.deallocate(True)
            res_m["dsa_full"] = bench_fn(sess, f"dsa_M{M}", _dsa_full)

            # Totals
            tot_ms = (
                res_m["gdp_full"] * 32
                + res_m["moe_full"] * 28
                + res_m["dsa_full"] * 8
                + res_m["dense_full"] * 4
                + res_m["d2_w2"] * 28
                + res_m["d2_w1"] * 44
            ) / 1000.0
            res_m["sum_layers_ms"] = round(tot_ms, 2)
            out["per_layer_us"][f"M{M}"] = res_m
            print(f"[Budget M={M}] {res_m}", flush=True)

        sr.close()

    with open("/home/ttuser/work/nemochonk/raw/s7_budget.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved raw/s7_budget.json")


if __name__ == "__main__":
    main()
