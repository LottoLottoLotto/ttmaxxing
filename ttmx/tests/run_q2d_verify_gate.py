#!/usr/bin/env python3
"""Q2d Gate: Q4(h) BFP8 non-expert verify M=2/M=4 == plain + rollback bit-exactness on v0.86.0."""
from __future__ import annotations

import json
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
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")
BFP8_CLASSES = {"lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn", "dsa_proj", "latent_proj", "gdp_wo", "router_gate"}
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--out", type=str, default="/home/ttuser/work/nemochonk/raw/q2d_q4h_v86_verify_gate.json")
    args = ap.parse_args()
    out_path = Path(args.out)
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    p0 = tok.format_chat([{"role": "user", "content": "Explain why TCP uses a 3-way handshake."}], reasoning_effort="medium")
    res = {"build": "release" if args.release else "q4h_bfp8_nonexpert"}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=300) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33024,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=None if args.release else BFP8_CLASSES,
            q4_weights_path=None if args.release else Q4_WEIGHTS,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=33024, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=33024, verify_widths=(2, 4))

        # Plain M=1 reference logits for 4 steps after prompt
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(p0):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        pos0 = len(p0)
        seq4 = [cur]
        ref_logits = []
        t0 = time.perf_counter()
        for i in range(4):
            nxt, lg = sr.step_m1(seq4[-1], pos0 + i, return_logits=True)
            ref_logits.append(lg.float().clone())
            seq4.append(nxt)
        ttnn.synchronize_device(md)
        res["plain_m1_ms"] = round((time.perf_counter() - t0) * 1000.0 / 4.0, 3)

        # Verify M=2 and M=4 == plain + rollback
        for M in (2, 4):
            sr.reset_states()
            for pos, tid in enumerate(p0):
                sr.step_m1(tid, pos, return_logits=False)
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            toks_v, lgs_v = sr.step_verify_M(seq4[:M], pos0, M, return_logits=True)
            ttnn.synchronize_device(md)
            v_ms = (time.perf_counter() - t0) * 1000.0
            diffs = [float((lgs_v[i].float() - ref_logits[i]).abs().max().item()) for i in range(M)]
            # Rollback to row_idx=0 (keep step 0) and verify next token matches ref_logits[1]
            sr.rollback_gdp(0)
            nxt_rb, lg_rb = sr.step_m1(seq4[1], pos0 + 1, return_logits=True)
            rb_diff = float((lg_rb.float() - ref_logits[1]).abs().max().item())
            res[f"verify_M{M}"] = {
                "ms": round(v_ms, 3),
                "logits_max_abs": max(diffs),
                "rollback_max_abs": rb_diff,
                "tokens_exact": list(toks_v) == list(seq4[1:M + 1]),
                "pass": max(diffs) == 0.0 and rb_diff == 0.0 and list(toks_v) == list(seq4[1:M + 1]),
            }
        res["all_pass"] = all(res[f"verify_M{M}"]["pass"] for M in (2, 4))
        out_path.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
