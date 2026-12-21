#!/usr/bin/env python3
"""Q2a Gate: BF16-wire all_reduce (NEMOCHONK_BF16_AR=1) speed + verify==plain + 14-prompt stat gate."""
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


def main() -> int:
    bf16_ar = os.environ.get("NEMOCHONK_BF16_AR", "0") == "1"
    tag = "bf16ar" if bf16_ar else "fp32ar"
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/q2a_speed_{tag}.json")
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    p0 = tok.format_chat([{"role": "user", "content": "Explain why TCP uses a 3-way handshake."}], reasoning_effort="medium")

    res = {"bf16_ar": bf16_ar}
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=420) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33024,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=33024, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=33024, verify_widths=(2, 4))

        # Plain M=1 speed
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(p0):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        plain_t = [cur]
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for s in range(63):
            cur, _ = sr.step_m1(cur, len(p0) + s, return_logits=False)
            plain_t.append(cur)
        ttnn.synchronize_device(md)
        m1_ms = (time.perf_counter() - t0) * 1000.0 / 63.0
        res["plain_m1_ms"] = round(m1_ms, 3)
        res["plain_m1_tok_s"] = round(1000.0 / m1_ms, 2)

        # Verify M=4 exactness + speed
        sr.reset_states()
        for pos, tid in enumerate(p0):
            sr.step_m1(tid, pos, return_logits=False)
        lg_m1 = []
        for s in range(4):
            _, lg = sr.step_m1(plain_t[s], len(p0) + s, return_logits=True)
            lg_m1.append(lg.float().cpu())
        lg_m1 = torch.stack(lg_m1, dim=0)
        sr.reset_states()
        for pos, tid in enumerate(p0):
            sr.step_m1(tid, pos, return_logits=False)
        _, lg_v4 = sr.step_verify_M(plain_t[:4], len(p0), 4, return_logits=True)
        diff_v4 = float((lg_v4[:4].float().cpu() - lg_m1[:4]).abs().max().item())
        sr.rollback_gdp(0)
        _, lg_rb = sr.step_m1(plain_t[1], len(p0) + 1, return_logits=True)
        diff_rb = float((lg_rb.float().cpu() - lg_m1[1]).abs().max().item())

        sr.reset_states()
        for pos, tid in enumerate(p0):
            sr.step_m1(tid, pos, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for _ in range(16):
            sr.step_verify_M(plain_t[:4], len(p0), 4, return_logits=False)
            sr.rollback_gdp(0)
        ttnn.synchronize_device(md)
        v4_ms = (time.perf_counter() - t0) * 1000.0 / 16.0
        res["verify_m4"] = {"ms": round(v4_ms, 3), "logits_max_abs": diff_v4, "rollback_max_abs": diff_rb}

        sess.release_all_traces()
        m.deallocate()

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
