#!/usr/bin/env python3
"""Part A Decode-Kernel A/B Gate: nemochonk_experts_kernel.cpp set_state<true> (OLD) vs <false> (NEW).

Measures on release-precision build:
  1. Statistical gate on 4x128 + p256_inst + p256 vs FP32 CPU reference (and BF16-interface emul):
     routing agreement %, teacher-forced top-1 %, mean/p95 KL, last-pos PCC, plus saves per-position
     logits so OLD vs NEW decode-path max_abs is measured directly.
  2. Verify M=2/4 == plain and GDP rollback exactness (max_abs).
  3. Warm traced ms/token for plain (M=1) and verify (M=4).
  4. Optional (--full-gates): 4/4 model-card prompts to EOS + 8,192-token GDP drift gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
EVAL_V1_JSON = Path("/home/ttuser/work/nemochonk/quant/eval_set_v1.json")
REF_V1_PT = Path("/home/ttuser/work/scratch/quant_stage1_refs.pt")
PROMPT_NAMES = ["tf128_code_1", "tf128_math_1", "tf128_prose_1", "tf128_qa_1", "p256_inst", "p256"]


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def kl_div(ref_lg: torch.Tensor, cand_lg: torch.Tensor) -> float:
    r, c = ref_lg.float(), cand_lg.float()
    p = torch.softmax(r, dim=-1)
    return float((p * (torch.log_softmax(r, dim=-1) - torch.log_softmax(c, dim=-1))).sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static-vc", type=int, choices=[0, 1], required=True)
    ap.add_argument("--full-gates", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--compare-old-logits", type=str, default=None)
    args = ap.parse_args()

    os.environ["NEMOCHONK_EXPERTS_STATIC_VC"] = str(args.static_vc)
    from nemochonk_tt.lifecycle import DeviceSession
    from nemochonk_tt.model import NemoChonkModelTT
    from nemochonk_tt.mtp import MTPHeadTT
    from nemochonk_tt.spec_runner import NemoChonkSpecRunner
    from nemochonk_tt.tekken_fast import FastTekkenV15
    from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

    eval_v1 = json.loads(EVAL_V1_JSON.read_text())
    prompt_map = {p["id"]: [int(x) for x in p["token_ids"]] for p in eval_v1["prompts"]}
    refs = torch.load(REF_V1_PT, map_location="cpu", weights_only=False)
    ref_fp32 = refs["ref_fp32"]

    out_res = {
        "static_vc": args.static_vc,
        "label": "OLD_static_vc_true" if args.static_vc == 1 else "NEW_dynamic_vc_false",
    }
    saved_logits = {}

    with DeviceSession(trace_region_size=512 * 1024 * 1024, deadline_s=900.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=8448 if args.full_gates else 2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )

        # 1. Statistical gate on 4x128 + p256_inst + p256 via NemoChonkK1MegaRunner
        mega = NemoChonkK1MegaRunner(model, sess, max_seq_len=512, capture_now=False)
        stat_rows = []
        all_kls = []
        tot_top1, tot_pos = 0, 0
        tot_rt_ov, tot_rt_picks = 0, 0

        for pname in PROMPT_NAMES:
            toks = prompt_map[pname]
            rf = ref_fp32[pname]
            ref_lgs = rf["logits"].float()  # [T, V]
            ref_rt = rf["routing"]
            T = len(toks)
            mega.reset_states()
            dev_lgs = []
            ov_p, picks_p = 0, 0
            for pos, tid in enumerate(toks):
                _, lg, rmap = mega.step(tid, pos, return_logits=True, record_routing=True)
                lg_f = lg.float().reshape(-1)
                dev_lgs.append(lg_f.to(torch.bfloat16))
                r_f = ref_lgs[pos]
                all_kls.append(kl_div(r_f, lg_f))
                if int(lg_f.argmax().item()) == int(r_f.argmax().item()):
                    tot_top1 += 1
                tot_pos += 1
                for fi, ids in rmap.items():
                    r_layer = ref_rt[fi]
                    ref_set = set(r_layer[pos].tolist() if isinstance(r_layer, torch.Tensor) else r_layer[pos])
                    ov_p += len(set(ids) & ref_set)
                    picks_p += 10
            saved_logits[pname] = torch.stack(dev_lgs, dim=0)  # [T, V] bf16
            tot_rt_ov += ov_p
            tot_rt_picks += picks_p
            lp_pcc = pcc(saved_logits[pname][-1].float(), ref_lgs[-1])
            row = {
                "prompt": pname,
                "T": T,
                "rt_pct": round(100.0 * ov_p / picks_p, 3),
                "last_pcc": round(lp_pcc, 6),
                "last_top1_eq": int(saved_logits[pname][-1].float().argmax().item()) == int(ref_lgs[-1].argmax().item()),
            }
            stat_rows.append(row)
            print(f"  [stat vc={args.static_vc}] {pname:14s}: rt={row['rt_pct']:.3f}% last_pcc={row['last_pcc']:.6f} top1={row['last_top1_eq']}", flush=True)

        out_res["stat_gate"] = {
            "prompts": stat_rows,
            "agg_rt_pct": round(100.0 * tot_rt_ov / tot_rt_picks, 4),
            "agg_top1_pct": round(100.0 * tot_top1 / tot_pos, 3),
            "mean_kl": round(float(np.mean(all_kls)), 6),
            "p95_kl": round(float(np.percentile(all_kls, 95)), 6),
            "median_last_pcc": round(float(np.median([r["last_pcc"] for r in stat_rows])), 6),
            "min_last_pcc": round(float(min(r["last_pcc"] for r in stat_rows)), 6),
        }
        print(f"[STAT AGG vc={args.static_vc}] {out_res['stat_gate']}", flush=True)
        mega.close()

        # Save logits and compare against old if provided
        lg_path = Path(f"/home/ttuser/work/scratch/part_a_vc{args.static_vc}_logits.pt")
        torch.save(saved_logits, lg_path)
        if args.compare_old_logits and Path(args.compare_old_logits).exists():
            old_lgs = torch.load(args.compare_old_logits, map_location="cpu", weights_only=False)
            diffs = {}
            max_all = 0.0
            for pname in PROMPT_NAMES:
                d = float((saved_logits[pname].float() - old_lgs[pname].float()).abs().max().item())
                diffs[pname] = d
                max_all = max(max_all, d)
            out_res["vs_old_decode_logits_max_abs"] = {"per_prompt": diffs, "max_all": max_all}
            print(f"[OLD vs NEW decode logits max_abs] max_all={max_all:.6e} per_prompt={diffs}", flush=True)

        # 2 & 3. SpecRunner: verify M=2/4 == plain, rollback exactness, and warm M=1 / M=4 ms/step
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs,
            model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        # Plain vs verify M=2 & M=4 exactness on 16-tok prefix + 4 verify tokens
        p16 = prompt_map["p256_inst"][:20]
        runner.reset_states()
        for pos in range(16):
            runner.step_m1(p16[pos], pos, return_logits=False)
        plain_lgs = []
        for r_i in range(4):
            _, lg = runner.step_m1(p16[16 + r_i], 16 + r_i, return_logits=True)
            plain_lgs.append(lg.clone())

        verify_exact = {}
        for M in (2, 4):
            runner.reset_states()
            for pos in range(16):
                runner.step_m1(p16[pos], pos, return_logits=False)
            _, v_lgs = runner.step_verify_M(p16[16 : 16 + M], 16, M, return_logits=True)
            m_diff = max(float((v_lgs[r_i] - plain_lgs[r_i]).abs().max().item()) for r_i in range(M))
            verify_exact[f"M{M}_max_abs"] = m_diff

        # Rollback exactness: verify M=4, rollback to r=1 (after 2nd token), then step pos=18 and compare to plain_lgs[2]
        runner.reset_states()
        for pos in range(16):
            runner.step_m1(p16[pos], pos, return_logits=False)
        runner.step_verify_M(p16[16:20], 16, 4, return_logits=False)
        runner.rollback_gdp(1)
        _, rb_lg = runner.step_m1(p16[18], 18, return_logits=True)
        verify_exact["rollback_r1_max_abs"] = float((rb_lg - plain_lgs[2]).abs().max().item())
        out_res["verify_and_rollback"] = verify_exact
        print(f"[VERIFY/ROLLBACK vc={args.static_vc}] {verify_exact}", flush=True)

        # Timing: 64 warm traced M=1 steps and 32 warm traced M=4 steps
        runner.reset_states()
        for pos in range(8):
            runner.step_m1(p16[pos % len(p16)], pos, return_logits=False)
        m1_times = []
        for i in range(64):
            t0 = time.perf_counter()
            runner.step_m1(p16[i % len(p16)], 8 + i, return_logits=False)
            m1_times.append((time.perf_counter() - t0) * 1000.0)
        runner.reset_states()
        for pos in range(8):
            runner.step_m1(p16[pos % len(p16)], pos, return_logits=False)
        m4_times = []
        for i in range(32):
            t0 = time.perf_counter()
            runner.step_verify_M(p16[:4], 8 + i * 4, 4, return_logits=False)
            m4_times.append((time.perf_counter() - t0) * 1000.0)
        out_res["speed_ms"] = {
            "m1_median_ms": round(float(np.median(m1_times)), 3),
            "m1_mean_ms": round(float(np.mean(m1_times)), 3),
            "m1_tok_s": round(1000.0 / float(np.median(m1_times)), 2),
            "m4_median_ms": round(float(np.median(m4_times)), 3),
            "m4_mean_ms": round(float(np.mean(m4_times)), 3),
        }
        print(f"[SPEED vc={args.static_vc}] {out_res['speed_ms']}", flush=True)

        # 4. Optional full gates (4/4 model-card prompts + 8,192-tok drift gate)
        if args.full_gates:
            tok = FastTekkenV15(MODEL_DIR / "tekken.json")
            mc_prompts = [
                ("capital", "What is the capital of France? Answer in one short sentence."),
                ("math", "Compute 17 * 23 and give only the final number."),
                ("code", "Write a one-line Python function `is_even(n)` that returns True if n is even."),
                ("logic", "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly? Answer yes or no and explain in one sentence."),
            ]
            mc_rows = []
            for mname, q in mc_prompts:
                pids = tok.format_chat([{"role": "user", "content": q}], reasoning_effort="low")
                runner.reset_states()
                cur_tok = -1
                for pos, tid in enumerate(pids):
                    cur_tok, _ = runner.step_m1(tid, pos, return_logits=False)
                gen = [cur_tok]
                pos = len(pids)
                while len(gen) < 128 and gen[-1] != 2:
                    cur_tok, _ = runner.step_m1(cur_tok, pos, return_logits=False)
                    gen.append(cur_tok)
                    pos += 1
                _, final_ids = tok.split_thinking_and_final(gen)
                ans = tok.decode(final_ids if final_ids else gen, skip_special_tokens=True).strip()
                mc_rows.append({"name": mname, "eos": gen[-1] == 2, "n_gen": len(gen), "answer": ans[:200]})
                print(f"  [MODEL-CARD {mname}] eos={gen[-1]==2} n={len(gen)} ans={ans[:100]!r}", flush=True)
            out_res["model_card_4"] = mc_rows

            runner.close()
            mtp.deallocate()

            # 8,192-token GDP drift gate (flat state norms, zero NaN/Inf)
            mega8 = NemoChonkK1MegaRunner(model, sess, max_seq_len=8448, capture_now=True)
            mega8.reset_states()
            s6 = json.loads(Path("/home/ttuser/work/scratch/step6a_prompts.json").read_text())
            seq_8k = [int(x) for x in s6["seq_8k"][:8192]]
            t0 = time.perf_counter()
            for pos, tid in enumerate(seq_8k):
                if pos % 2048 == 0:
                    sess.check_health(f"drift_{pos}")
                mega8.step(tid, pos, return_logits=False)
            drift_s = time.perf_counter() - t0
            s_norms = []
            any_bad = False
            for mi in [b.mixer_idx for b in model.blocks if b.mixer_type == "M"]:
                st_g = mega8.states[mi]
                s_h = torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st_g.S)], dim=0)
                if not torch.isfinite(s_h).all():
                    any_bad = True
                s_norms.append(float(s_h.norm().item()))
            out_res["drift_8192"] = {
                "elapsed_s": round(drift_s, 1),
                "all_finite": not any_bad,
                "max_S_norm": round(max(s_norms), 3),
                "median_S_norm": round(float(np.median(s_norms)), 3),
            }
            print(f"[DRIFT 8192] {out_res['drift_8192']}", flush=True)
            mega8.close()
        else:
            runner.close()
            mtp.deallocate()

        model.deallocate()

    Path(args.out).write_text(json.dumps(out_res, indent=2))
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
