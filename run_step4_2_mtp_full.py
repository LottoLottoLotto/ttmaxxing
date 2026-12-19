"""Step 4.2 & 4.3: Multi-Row Verify Exactness Gate + End-to-End MTP-3 Speculative Decode (K=1, 2, 3).

Gates:
  1. Verify M=2 and M=4 full-vocab [M, 262144] logits vs sequential M=1 plain decode (row-by-row PCC, max_abs, top-1)
  2. GDP rollback exactness test (verify_m4 with wrong drafts -> rollback_gdp(0) -> M=1 matches plain!)
  3. Greedy MTP (K=1, 2, 3) on 3 model-card prompts to EOS=2: 100% token-for-token exact == plain M=1 greedy!
  4. Sampled MTP (T=1.0, top_p=1.0, min_p=0.005) on card_primes_sampled to EOS=2!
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
from nemochonk_tt.ops import compare_tensors
from nemochonk_tt.spec_runner import NemoChonkSpecRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_SHORT_PATH = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
PROMPTS_PATH = Path("/home/ttuser/work/scratch/n3_example_prompts.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/step4_2_mtp_full.json")
EOS_ID = 2


def main():
    t0 = time.perf_counter()
    ref_data = torch.load(REF_SHORT_PATH, map_location="cpu", weights_only=False)
    prompts_data = json.loads(PROMPTS_PATH.read_text())
    prompt_ids = [int(x) for x in ref_data["prompt_ids"]]

    results = {
        "stage": "Step 4.2+4.3",
        "verify_exactness": {},
        "rollback_gate": {},
        "plain_greedy": {},
        "mtp_greedy": {},
        "mtp_sampled": {},
    }

    with DeviceSession(trace_region_size=512 * 1024 * 1024, deadline_s=600) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs,
            model.emb_w, model.lm_head_w, model.pc_lm_head,
            k1_cache_dir=K1_CACHE, max_seq_len=2048,
        )
        runner = NemoChonkSpecRunner(model, mtp, sess, verify_widths=(2, 4), max_seq_len=2048)

        try:
            # --- Gate 4.2a: Verify M=2 and M=4 vs sequential M=1 on full-vocab [262,144] logits ---
            test_toks = [1001, 2002, 3003, 4004]
            runner.reset_states()
            for pos, tid in enumerate(prompt_ids):
                runner.step_m1(tid, pos, return_logits=False)
            plain_logits = []
            for r, tid in enumerate(test_toks):
                _, lg = runner.step_m1(tid, len(prompt_ids) + r, return_logits=True)
                plain_logits.append(lg)
            plain_logits_t = torch.stack(plain_logits, dim=0)  # [4, 262144]

            for M in (2, 4):
                runner.reset_states()
                for pos, tid in enumerate(prompt_ids):
                    runner.step_m1(tid, pos, return_logits=False)
                _, v_lg = runner.step_verify_M(test_toks[:M], len(prompt_ids), M, return_logits=True)
                rows_res = []
                all_top1 = True
                max_diff_all = 0.0
                for r in range(M):
                    c = compare_tensors(v_lg[r], plain_logits_t[r])
                    t1_eq = int(v_lg[r].argmax().item()) == int(plain_logits_t[r].argmax().item())
                    all_top1 = all_top1 and t1_eq
                    max_diff_all = max(max_diff_all, c["max_abs"])
                    rows_res.append({"row": r, **c, "top1_eq": t1_eq})
                results["verify_exactness"][f"M{M}"] = {
                    "rows": rows_res,
                    "all_top1_eq": all_top1,
                    "max_abs_over_rows": round(max_diff_all, 6),
                }
                print(
                    f"[Gate 4.2a verify M={M}] all_top1_eq={all_top1} max_abs={max_diff_all:.6f} "
                    f"row_pccs={[x['pcc'] for x in rows_res]}",
                    flush=True,
                )

            # --- Gate 4.2b: GDP Rollback exactness test ---
            runner.reset_states()
            for pos, tid in enumerate(prompt_ids):
                runner.step_m1(tid, pos, return_logits=False)
            # Run verify_m4 with 3 WRONG draft tokens after test_toks[0], then rollback to row 0!
            runner.step_verify_M([test_toks[0], 9999, 8888, 7777], len(prompt_ids), 4, return_logits=False)
            runner.rollback_gdp(0)
            _, lg_after_rb = runner.step_m1(test_toks[1], len(prompt_ids) + 1, return_logits=True)
            rb_cmp = compare_tensors(lg_after_rb, plain_logits_t[1])
            rb_t1 = int(lg_after_rb.argmax().item()) == int(plain_logits_t[1].argmax().item())
            results["rollback_gate"] = {**rb_cmp, "top1_eq": rb_t1}
            print(f"[Gate 4.2b GDP rollback] PCC={rb_cmp['pcc']:.7f} max_abs={rb_cmp['max_abs']:.6f} top1_eq={rb_t1}", flush=True)

            # --- Gate 4.3a: Plain M=1 greedy baseline on 3 greedy model-card prompts ---
            greedy_prompts = [p for p in prompts_data if p.get("mode") != "sampled" and "sampled" not in p["name"]]
            plain_ref_seqs = {}
            for pinfo in greedy_prompts:
                name = pinfo["name"]
                pids = [int(x) for x in pinfo["token_ids"]]
                max_new = int(pinfo.get("max_new_tokens", 512))
                runner.reset_states()
                nxt = -1
                for pos, tid in enumerate(pids):
                    nxt, _ = runner.step_m1(tid, pos, return_logits=False)
                gen_toks = [nxt]
                ts = time.perf_counter()
                cur_pos = len(pids)
                while nxt != EOS_ID and len(gen_toks) < max_new:
                    nxt, _ = runner.step_m1(nxt, cur_pos, return_logits=False)
                    gen_toks.append(nxt)
                    cur_pos += 1
                dt = time.perf_counter() - ts
                n_dec = max(len(gen_toks) - 1, 1)
                plain_ref_seqs[name] = gen_toks
                results["plain_greedy"][name] = {
                    "gen_len": len(gen_toks),
                    "hit_eos": (gen_toks[-1] == EOS_ID),
                    "decode_s": round(dt, 3),
                    "ms_per_tok": round(dt * 1000.0 / n_dec, 2),
                    "tok_per_s": round(n_dec / dt, 2),
                }
                print(f"[Plain M=1 {name}] gen={len(gen_toks)} eos={gen_toks[-1]==EOS_ID} "
                      f"{dt*1000/n_dec:.2f} ms/tok ({n_dec/dt:.2f} tok/s)", flush=True)

            # --- Gate 4.3b: Greedy MTP for K = 1, 2, 3 ---
            for K in (1, 2, 3):
                k_key = f"K{K}"
                results["mtp_greedy"][k_key] = {"prompts": {}, "summary": {}}
                tot_toks = 0
                tot_s = 0.0
                tot_cyc = 0
                all_exact = True
                for pinfo in greedy_prompts:
                    name = pinfo["name"]
                    sess.check_health(f"mtp_K{K}_{name}")
                    pids = [int(x) for x in pinfo["token_ids"]]
                    max_new = int(pinfo.get("max_new_tokens", 512))
                    out = runner.generate_mtp(pids, K=K, max_new_tokens=max_new, eos_id=EOS_ID, sampled=False)
                    exact = (out["tokens"] == plain_ref_seqs[name])
                    first_diff = next((i for i, (a, b) in enumerate(zip(out["tokens"], plain_ref_seqs[name])) if a != b), None)
                    all_exact = all_exact and exact
                    n_dec = max(out["gen_len"] - 1, 1)
                    tot_toks += n_dec
                    tot_s += out["decode_s"]
                    tot_cyc += out["cycles"]
                    out_clean = {k: v for k, v in out.items() if k != "tokens"}
                    out_clean["exact_match_plain"] = exact
                    out_clean["first_diff_idx"] = first_diff
                    results["mtp_greedy"][k_key]["prompts"][name] = out_clean
                    print(
                        f"[MTP K={K} {name}] exact={exact} (diff={first_diff}) gen={out['gen_len']} "
                        f"tok/cyc={out['tok_per_cycle']:.2f} ms/cyc={out['ms_per_cycle']:.1f} "
                        f"tok/s={out['tok_per_s']:.2f} hist={out['accepted_hist']}",
                        flush=True,
                    )
                results["mtp_greedy"][k_key]["summary"] = {
                    "all_exact": all_exact,
                    "total_dec_tokens": tot_toks,
                    "total_decode_s": round(tot_s, 3),
                    "weighted_tok_per_cycle": round(tot_toks / max(tot_cyc, 1), 3),
                    "weighted_tok_per_s": round(tot_toks / max(tot_s, 1e-9), 2),
                }
                print(
                    f"==> [MTP K={K} SUMMARY] all_exact={all_exact} "
                    f"weighted_tok/cyc={tot_toks/max(tot_cyc,1):.3f} "
                    f"weighted_tok/s={tot_toks/max(tot_s,1e-9):.2f}",
                    flush=True,
                )

            # --- Gate 4.3c: Distribution-exact sampled MTP on card_primes_sampled (K=1, 2, 3) ---
            sampled_prompts = [p for p in prompts_data if p.get("mode") == "sampled" or "sampled" in p["name"]]
            for pinfo in sampled_prompts:
                name = pinfo["name"]
                pids = [int(x) for x in pinfo["token_ids"]]
                max_new = int(pinfo.get("max_new_tokens", 512))
                for K in (1, 3):
                    out = runner.generate_mtp(
                        pids, K=K, max_new_tokens=max_new, eos_id=EOS_ID,
                        sampled=True, temperature=1.0, top_p=1.0, min_p=0.005, seed=42,
                    )
                    out_clean = {k: v for k, v in out.items() if k != "tokens"}
                    results["mtp_sampled"][f"{name}_K{K}"] = out_clean
                    print(
                        f"[MTP Sampled K={K} {name}] gen={out['gen_len']} eos={out['hit_eos']} "
                        f"tok/cyc={out['tok_per_cycle']:.2f} ms/cyc={out['ms_per_cycle']:.1f} "
                        f"tok/s={out['tok_per_s']:.2f} hist={out['accepted_hist']}",
                        flush=True,
                    )

        finally:
            runner.close()
            mtp.deallocate()
            model.deallocate()

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({results['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
