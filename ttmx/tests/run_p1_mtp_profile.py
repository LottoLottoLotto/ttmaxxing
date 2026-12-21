#!/usr/bin/env python3
"""Step 1: Per-phase K=3 cycle profile + MTPHeadTT op breakdown at max_seq_len=4096 and 33024
on pinned vs cand (idle CPU).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")


def profile_for_seq(md, sess, tok, max_seq: int) -> dict:
    model = NemoChonkModelTT(
        md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=max_seq,
        session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
    )
    mtp = MTPHeadTT(
        md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head,
        max_seq_len=max_seq, k1_cache_dir=K1_CACHE,
    )
    sr = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=max_seq, verify_widths=(2, 4))

    prompts_mtp = [
        tok.format_chat([{"role": "user", "content": "Explain why TCP uses a 3-way handshake."}], reasoning_effort="medium"),
        tok.format_chat([{"role": "user", "content": "Write a Python function to merge two sorted linked lists."}], reasoning_effort="medium"),
        tok.format_chat([{"role": "user", "content": "What are the main differences between B-trees and LSM-trees?"}], reasoning_effort="medium"),
        tok.format_chat([{"role": "user", "content": "Prove that there are infinitely many prime numbers."}], reasoning_effort="medium"),
    ]
    p0 = prompts_mtp[0]
    sr.reset_states()
    cur = -1
    for pos, tid in enumerate(p0):
        cur, _ = sr.step_m1(tid, pos, return_logits=False)
        if pos < len(p0) - 1:
            sr._set_mtp_h_from_m1()
            sr.step_mtp(p0[pos + 1], pos)
    sr._set_mtp_h_from_m1()
    cur_pos = len(p0)

    # 1. Time step_mtp total (incl. H2D mask/pos + trace + D2H argmax)
    for _ in range(3):
        sr.step_mtp(cur, cur_pos - 1)
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    for _ in range(20):
        sr.step_mtp(cur, cur_pos - 1)
    ttnn.synchronize_device(md)
    ms_step_mtp_total = (time.perf_counter() - t0) * 1000.0 / 20.0

    # 2. Time pure device mtp_step trace ONLY (no H2D/D2H)
    for _ in range(3):
        sess.execute_trace("mtp_step", cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(20):
        sess.execute_trace("mtp_step", cq_id=0, blocking=True)
    ms_mtp_trace_only = (time.perf_counter() - t0) * 1000.0 / 20.0

    # 3. Time step_verify_M(4) greedy vs sparse minp vs dense logits
    v_in = [cur, cur, cur, cur]
    for _ in range(2):
        sr.step_verify_M(v_in, cur_pos, 4, return_logits=False)
        sr.rollback_gdp(0)
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    for _ in range(16):
        sr.step_verify_M(v_in, cur_pos, 4, return_logits=False)
        sr.rollback_gdp(0)
    ttnn.synchronize_device(md)
    ms_v4_greedy = (time.perf_counter() - t0) * 1000.0 / 16.0

    for _ in range(2):
        sr.step_verify_M(v_in, cur_pos, 4, return_minp=True)
        sr.rollback_gdp(0)
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    for _ in range(16):
        sr.step_verify_M(v_in, cur_pos, 4, return_minp=True)
        sr.rollback_gdp(0)
    ttnn.synchronize_device(md)
    ms_v4_minp = (time.perf_counter() - t0) * 1000.0 / 16.0

    for _ in range(2):
        sr.step_verify_M(v_in, cur_pos, 4, return_logits=True)
        sr.rollback_gdp(0)
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    for _ in range(8):
        sr.step_verify_M(v_in, cur_pos, 4, return_logits=True)
        sr.rollback_gdp(0)
    ttnn.synchronize_device(md)
    ms_v4_dense = (time.perf_counter() - t0) * 1000.0 / 8.0

    # 4. Full generate_mtp stats on the 4 prompts (greedy vs sampled) — capture cycles, tok/cyc, dec_s!
    gen_stats = {}
    for mode in ("greedy", "sampled"):
        tot_tok, tot_cyc, tot_s = 0, 0, 0.0
        for pr in prompts_mtp:
            d = sr.generate_mtp(
                pr, K=3, max_new_tokens=64, eos_id=2,
                sampled=(mode == "sampled"), temperature=1.0, top_p=1.0, min_p=0.005, seed=42,
            )
            tot_tok += len(d["tokens"]) - 1
            tot_cyc += d["cycles"]
            tot_s += (len(d["tokens"]) - 1) / max(d["tok_per_s"], 1e-6)
        gen_stats[mode] = {
            "tokens": tot_tok,
            "cycles": tot_cyc,
            "tok_per_cyc": round(tot_tok / max(tot_cyc, 1), 3),
            "ms_per_cyc": round(tot_s * 1000.0 / max(tot_cyc, 1), 3),
            "tok_s": round(tot_tok / max(tot_s, 1e-6), 2),
        }

    # Release all traces BEFORE allocating op-level microbench tensors (zero allocation under trace!)
    sess.release_all_traces()

    # 5. Op-level breakdown of MTP attention (QK^T, add mask, softmax, PV) at this max_seq
    rep = ttnn.ReplicateTensorToMesh(md)
    q_tt = ttnn.from_torch(torch.randn(1, 1, 32, 256, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
    k_tt = ttnn.from_torch(torch.randn(1, 1, max_seq, 256, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
    m_tt = ttnn.from_torch(torch.zeros(1, 1, 32, max_seq, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
    cfg = model.cfgs["hifi2_fp32"]

    def _time_op(fn, n=10):
        for _ in range(2):
            o = fn()
            o.deallocate(True)
        ttnn.synchronize_device(md)
        t0_ = time.perf_counter()
        for _ in range(n):
            o = fn()
            o.deallocate(True)
        ttnn.synchronize_device(md)
        return round((time.perf_counter() - t0_) * 1000.0 / n, 3)

    ms_qkt = _time_op(lambda: ttnn.matmul(q_tt, k_tt, transpose_b=True, compute_kernel_config=cfg))
    sc_tt = ttnn.matmul(q_tt, k_tt, transpose_b=True, compute_kernel_config=cfg)
    ms_addm = _time_op(lambda: ttnn.add(sc_tt, m_tt))
    ms_sm = _time_op(lambda: ttnn.softmax(sc_tt, dim=-1))
    pr_tt = ttnn.softmax(sc_tt, dim=-1)
    ms_pv = _time_op(lambda: ttnn.matmul(pr_tt, k_tt, compute_kernel_config=cfg))
    for t in (q_tt, k_tt, m_tt, sc_tt, pr_tt):
        t.deallocate(True)

    model.deallocate()

    return {
        "max_seq_len": max_seq,
        "minp_margin": sr._minp_margin,
        "step_mtp_total_ms": round(ms_step_mtp_total, 3),
        "step_mtp_trace_only_ms": round(ms_mtp_trace_only, 3),
        "step_mtp_host_h2d_d2h_ms": round(ms_step_mtp_total - ms_mtp_trace_only, 3),
        "verify_m4_greedy_ms": round(ms_v4_greedy, 3),
        "verify_m4_minp_ms": round(ms_v4_minp, 3),
        "verify_m4_dense_ms": round(ms_v4_dense, 3),
        "mtp_attn_ops_ms": {
            "qkt": ms_qkt,
            "add_mask": ms_addm,
            "softmax": ms_sm,
            "pv": ms_pv,
        },
        "gen_4prompts_k3": gen_stats,
    }


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_mtp_profile_{pin}.json")
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    res = {"pin": pin, "by_seq": {}}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=600) as sess:
        for seq in (4096, 33024):
            print(f"\n=== Profiling {pin} at max_seq_len={seq} ===", flush=True)
            res["by_seq"][str(seq)] = profile_for_seq(sess.mesh_device, sess, tok, seq)
            print(json.dumps(res["by_seq"][str(seq)], indent=2), flush=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
