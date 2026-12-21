#!/usr/bin/env python3
"""Bisect model_card 'haiku' K=3 vs plain mismatch on candidate pin.

1. Runs plain (M=1) and K=3 (M=4) on 'Write a 3-line haiku about autumn leaves.' to find
   the exact first differing generated token index `diff_idx`.
2. Replays the exact prefix up to `diff_idx - 1` (and up to `diff_idx - 3`) and compares
   full-vocab FP32 logits between M=1, M=2, and M=4 at the exact diverging position!
3. Also checks M=4 vs 4xM=1 logits on the very first 4 tokens (step 0..3) and after rollback.
"""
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
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "cand"
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    pids = [1, 3] + tok.encode_text("Write a 3-line haiku about autumn leaves.") + [4]
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_bisect_haiku_{pin}.json")

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        # 1. Plain greedy 256 toks
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(pids):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        plain = [cur]
        for s in range(255):
            if plain[-1] == 2:
                break
            cur, _ = sr.step_m1(cur, len(pids) + s, return_logits=False)
            plain.append(cur)

        # 2. K=3 greedy
        r_k3 = sr.generate_mtp(pids, K=3, max_new_tokens=256, eos_id=2, sampled=False)
        k3_toks = r_k3["tokens"]
        diff_idx = -1
        for i in range(min(len(plain), len(k3_toks))):
            if plain[i] != k3_toks[i]:
                diff_idx = i
                break

        res = {
            "pin": pin,
            "prompt_len": len(pids),
            "plain_len": len(plain),
            "k3_len": len(k3_toks),
            "exact_eq": (plain == k3_toks),
            "first_diff_idx": diff_idx,
            "plain_tok_at_diff": plain[diff_idx] if diff_idx >= 0 else None,
            "k3_tok_at_diff": k3_toks[diff_idx] if diff_idx >= 0 else None,
        }
        print(f"haiku exact_eq={res['exact_eq']} first_diff_idx={diff_idx} plain={res['plain_tok_at_diff']} k3={res['k3_tok_at_diff']}", flush=True)

        # 3. Check M=1 vs M=2 vs M=4 full-vocab logits at step 0 (right after prompt) AND at diff_idx
        check_points = [("step0", 0)]
        if diff_idx >= 3:
            check_points.append(("at_diff_r3", diff_idx - 3))
        if diff_idx >= 1:
            check_points.append(("at_diff_r1", diff_idx - 1))

        res["logit_checks"] = {}
        for label, start_gen_idx in check_points:
            seq_prefix = pids + plain[:start_gen_idx]
            v_toks = plain[start_gen_idx : start_gen_idx + 4]
            if len(v_toks) < 4:
                continue
            pos0 = len(seq_prefix)

            # Plain M=1 logits for 4 positions
            sr.reset_states()
            for p_i, tid in enumerate(seq_prefix):
                sr.step_m1(tid, p_i, return_logits=False)
            lg_m1 = []
            for j in range(4):
                _, lg = sr.step_m1(v_toks[j], pos0 + j, return_logits=True)
                lg_m1.append(lg.float().cpu())
            lg_m1 = torch.stack(lg_m1, dim=0)  # [4, V]

            # Verify M=2 logits for first 2 positions
            sr.reset_states()
            for p_i, tid in enumerate(seq_prefix):
                sr.step_m1(tid, p_i, return_logits=False)
            _, lg_m2 = sr.step_verify_M(v_toks[:2], pos0, 2, return_logits=True)
            lg_m2 = lg_m2[:2].float().cpu()

            # Verify M=4 logits for all 4 positions
            sr.reset_states()
            for p_i, tid in enumerate(seq_prefix):
                sr.step_m1(tid, p_i, return_logits=False)
            _, lg_m4 = sr.step_verify_M(v_toks[:4], pos0, 4, return_logits=True)
            lg_m4 = lg_m4[:4].float().cpu()

            d_m2 = (lg_m2 - lg_m1[:2]).abs().amax(dim=-1).tolist()
            d_m4 = (lg_m4 - lg_m1[:4]).abs().amax(dim=-1).tolist()
            # Top-2 margin at each of the 4 positions in M=1
            top2_vals, top2_ids = lg_m1.topk(2, dim=-1)
            margins = (top2_vals[:, 0] - top2_vals[:, 1]).tolist()
            res["logit_checks"][label] = {
                "pos0": pos0,
                "m2_vs_m1_max_abs": [round(x, 6) for x in d_m2],
                "m4_vs_m1_max_abs": [round(x, 6) for x in d_m4],
                "m1_top1": top2_ids[:, 0].tolist(),
                "m4_top1": lg_m4.argmax(dim=-1).tolist(),
                "m1_top2_margin": [round(x, 6) for x in margins],
            }
            print(f"  [{label}] pos0={pos0} m2_diff={d_m2} m4_diff={d_m4} margins={margins}", flush=True)

        sr.close()
        mtp.deallocate()
        m.deallocate()

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
