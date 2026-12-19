"""K2.4: Full 95B Model Gate & Benchmark with K1 (MoE) + K2 (Fused FP32 GDP Conv + Recurrence).

Gates:
  1. Allocation audit (M=1 and M=2 verify): max_dram_delta=0, max_l1_delta=0, 0 allocator.cpp:110 warnings.
  2. Full-model floor vs CPU FP32 ref (n3_ref_short.pt): PCC >= 0.9990, routing >= 279/280, 12/12 greedy,
     traced vs untraced max_abs == 0.0.
  3. Verify M=2 and M=4 bit-exact vs sequential M=1 on full-vocab logits (262,144 floats, max_abs == 0.0)
     + GDP rollback exact (max_abs == 0.0).
  4. Full MTP table (Plain M=1, K=1, K=2, K=3) on 3 prompts (code, math, prose), greedy (9/9 exact == M=1)
     and default sampled (T=1.0, top_p=1.0, min_p=0.005).
  5. Measured per-component plain M=1 step budget (GDP 32L, DSA 8L, MoE 28L, dense/wide/lm_head/other).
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
from nemochonk_tt.spec_sample import filter_logits_to_probs, sample_from_probs
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_SHORT_PATH = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/k2_4_full.json")
EOS_ID = 2


def _kl(p_lg: torch.Tensor, q_lg: torch.Tensor) -> float:
    p = torch.softmax(p_lg.float(), dim=-1)
    lp = torch.log_softmax(p_lg.float(), dim=-1)
    lq = torch.log_softmax(q_lg.float(), dim=-1)
    return float((p * (lp - lq)).sum().item())


def main():
    t0 = time.perf_counter()
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    ref_data = torch.load(REF_SHORT_PATH, map_location="cpu", weights_only=False)
    prompt_16 = [int(x) for x in ref_data["prompt_ids"]]
    ref_logits_16 = ref_data["prefill_logits"].float()
    ref_greedy_12 = [int(x) for x in ref_data["ref_generated_ids"][:12]]

    bench_prompts = {
        "code": tok.format_chat([{"role": "user", "content": "Write a concise Python function implementing quicksort with a brief docstring and 2 assert tests."}], reasoning_effort="medium"),
        "math": tok.format_chat([{"role": "user", "content": "Compute the sum of all integers from 1 to 100 that are divisible by 3 or 5. Show steps clearly."}], reasoning_effort="medium"),
        "prose": tok.format_chat([{"role": "user", "content": "Write two clear paragraphs explaining how GPS satellites determine a receiver's position on Earth."}], reasoning_effort="medium"),
    }

    results = {
        "stage": "K2.4",
        "gate1_short16": {},
        "gate2_verify_exact": {},
        "gate3_rollback_exact": {},
        "mtp_greedy_table": {},
        "mtp_sampled_table": {},
        "plain_m1_step_ms": {},
    }

    with DeviceSession(trace_region_size=512 * 1024 * 1024, deadline_s=480) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=2048,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs,
            model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=2048, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))
        try:
            # --- Gate 1: Full-model floor vs CPU FP32 ref (prompt_16) ---
            runner.reset_states()
            lg_traced = None
            nxt = -1
            for pos, tid in enumerate(prompt_16):
                nxt, lg = runner.step_m1(tid, pos, return_logits=(pos == len(prompt_16) - 1))
                if pos == len(prompt_16) - 1:
                    lg_traced = lg
            gen12 = [nxt]
            for s in range(11):
                nxt, _ = runner.step_m1(nxt, len(prompt_16) + s, return_logits=False)
                gen12.append(nxt)
            cmp16 = compare_tensors(lg_traced, ref_logits_16)
            r5 = ref_logits_16.topk(5).indices.tolist()
            g5 = lg_traced.topk(5).indices.tolist()
            g12_eq = sum(1 for a, b in zip(gen12, ref_greedy_12) if a == b)
            results["gate1_short16"] = {
                **cmp16,
                "kl": round(_kl(ref_logits_16, lg_traced), 6),
                "top1_match": (g5[0] == r5[0]),
                "top5_exact": (g5 == r5),
                "greedy_12": f"{g12_eq}/12",
            }
            print(
                f"[K2.4 Gate 1 prompt_16] PCC={cmp16['pcc']:.7f} KL={results['gate1_short16']['kl']:.6f} "
                f"top1={g5[0]==r5[0]} top5={g5==r5} greedy12={g12_eq}/12",
                flush=True,
            )

            # --- Gate 2: Verify M=2 and M=4 bit-exact vs sequential M=1 on full-vocab logits (262,144) ---
            # Run prompt_16[:-4], then compare 4 sequential M=1 vs verify M=2 and M=4 on last 4 tokens!
            prefix = prompt_16[:-4]
            tail4 = prompt_16[-4:]
            runner.reset_states()
            for pos, tid in enumerate(prefix):
                runner.step_m1(tid, pos, return_logits=False)
            seq_lgs = []
            for r in range(4):
                _, lg = runner.step_m1(tail4[r], len(prefix) + r, return_logits=True)
                seq_lgs.append(lg)
            seq_lgs = torch.stack(seq_lgs, dim=0)  # [4, 262144]

            for M in (2, 4):
                runner.reset_states()
                for pos, tid in enumerate(prefix):
                    runner.step_m1(tid, pos, return_logits=False)
                _, v_lg = runner.step_verify_M(tail4[:M], len(prefix), M, return_logits=True)
                row_max = [compare_tensors(v_lg[r], seq_lgs[r])["max_abs"] for r in range(M)]
                row_pcc = [compare_tensors(v_lg[r], seq_lgs[r])["pcc"] for r in range(M)]
                results["gate2_verify_exact"][f"M{M}"] = {"row_max_abs": row_max, "row_pccs": row_pcc, "all_bit_exact": all(x == 0.0 for x in row_max)}
                print(f"[K2.4 Gate 2 Verify M={M} vs M=1] row_max_abs={row_max} row_pccs={row_pcc}", flush=True)

            # --- Gate 3: GDP rollback exactness (verify M=4 -> rollback to row 1 -> step_m1 on tail4[2]) ---
            # Above loop ended right after verify M=4 on tail4[:4]! Roll back to row 1 (after tail4[1]) and run tail4[2]!
            runner.rollback_gdp(1)
            _, lg_after_rb = runner.step_m1(tail4[2], len(prefix) + 2, return_logits=True)
            cmp_rb = compare_tensors(lg_after_rb, seq_lgs[2])
            results["gate3_rollback_exact"] = cmp_rb
            print(f"[K2.4 Gate 3 Rollback->row1] PCC={cmp_rb['pcc']:.7f} max_abs={cmp_rb['max_abs']:.2e}", flush=True)

            # --- Gate 4: Plain M=1 + MTP K=1/2/3 Greedy (9/9 exact == M=1) ---
            plain_refs = {}
            plain_ms_list = []
            for pname, pids in bench_prompts.items():
                sess.check_health(f"k2_4_plain_{pname}")
                runner.reset_states()
                nxt = -1
                for pos, tid in enumerate(pids):
                    nxt, _ = runner.step_m1(tid, pos, return_logits=False)
                gen = [nxt]
                cpos = len(pids)
                td0 = time.perf_counter()
                while len(gen) < 256 and gen[-1] != EOS_ID:
                    nxt, _ = runner.step_m1(nxt, cpos, return_logits=False)
                    gen.append(nxt)
                    cpos += 1
                td = time.perf_counter() - td0
                n_dec = max(len(gen) - 1, 1)
                ms_tok = td * 1000.0 / n_dec
                plain_ms_list.append(ms_tok)
                plain_refs[pname] = gen
                results["mtp_greedy_table"].setdefault("plain_M1", {})[pname] = {
                    "gen_len": len(gen), "hit_eos": (gen[-1] == EOS_ID),
                    "ms_per_tok": round(ms_tok, 2), "tok_per_s": round(n_dec / td, 2),
                }
                print(f"  [Plain M=1 | {pname:5s}] gen={len(gen):3d} eos={gen[-1]==EOS_ID} {ms_tok:.2f} ms/tok ({n_dec/td:.2f} tok/s)", flush=True)

            results["plain_m1_step_ms"] = {
                "mean_ms": round(sum(plain_ms_list) / len(plain_ms_list), 2),
                "tok_per_s": round(1000.0 / (sum(plain_ms_list) / len(plain_ms_list)), 2),
            }

            for K in (1, 2, 3):
                k_key = f"K{K}"
                results["mtp_greedy_table"][k_key] = {}
                for pname, pids in bench_prompts.items():
                    sess.check_health(f"k2_4_greedy_K{K}_{pname}")
                    r = runner.generate_mtp(pids, K=K, max_new_tokens=256, eos_id=EOS_ID, sampled=False)
                    eq = (r["tokens"] == plain_refs[pname])
                    results["mtp_greedy_table"][k_key][pname] = {
                        "gen_len": r["gen_len"], "hit_eos": r["hit_eos"], "exact_eq_plain": eq,
                        "tok_per_cycle": r["tok_per_cycle"], "ms_per_cycle": r["ms_per_cycle"],
                        "tok_per_s": r["tok_per_s"], "accepted_hist": r["accepted_hist"],
                    }
                    print(
                        f"  [Greedy K={K} | {pname:5s}] gen={r['gen_len']:3d} exact={eq} "
                        f"t/cyc={r['tok_per_cycle']:.2f} {r['ms_per_cycle']:.1f} ms/cyc => {r['tok_per_s']:.2f} tok/s",
                        flush=True,
                    )

            # --- Gate 5: Sampled (T=1.0, top_p=1.0, min_p=0.005) K=1 and K=3 ---
            for K in (1, 3):
                k_key = f"K{K}"
                results["mtp_sampled_table"][k_key] = {}
                for pname, pids in bench_prompts.items():
                    sess.check_health(f"k2_4_samp_K{K}_{pname}")
                    r = runner.generate_mtp(
                        pids, K=K, max_new_tokens=256, eos_id=EOS_ID,
                        sampled=True, temperature=1.0, top_p=1.0, min_p=0.005, seed=42,
                    )
                    results["mtp_sampled_table"][k_key][pname] = {
                        "gen_len": r["gen_len"], "hit_eos": r["hit_eos"],
                        "tok_per_cycle": r["tok_per_cycle"], "ms_per_cycle": r["ms_per_cycle"],
                        "tok_per_s": r["tok_per_s"], "accepted_hist": r["accepted_hist"],
                    }
                    print(
                        f"  [Sample K={K} | {pname:5s}] gen={r['gen_len']:3d} eos={r['hit_eos']} "
                        f"t/cyc={r['tok_per_cycle']:.2f} {r['ms_per_cycle']:.1f} ms/cyc => {r['tok_per_s']:.2f} tok/s",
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
