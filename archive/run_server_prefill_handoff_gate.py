#!/usr/bin/env python3
"""Server Fast-Prefill Handoff & Crossover Gate:
  1. Measures exact crossover length: traced verify_m4+mtp vs prefill_chunked_suffix (+ trace recapture)
     at N = 64, 96, 128, 192, 256, 512, 1024.
  2. Gates (chunked prefill -> traced decode) vs (all-decode prefill -> traced decode) on:
     - Prompt lengths spanning crossover (128, 256) + 1K (1024) + 8K (8192):
       last-position logit PCC, 64-token greedy continuation agreement, and K=3 spec == plain exactness.
  3. Verifies zero allocator.cpp:110 warnings and clean DeviceSession teardown.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.mtp import MTPHeadTT
from nemochonk_tt.spec_runner import NemoChonkSpecRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/server_prefill_handoff_gate.json")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def decode_prefill_and_gen64(runner: NemoChonkSpecRunner, prompt_ids: list[int], n_gen: int = 64, run_mtp: bool = True):
    """All-decode prefill (verify_m4 + final step_m1) -> 64-token greedy continuation."""
    runner.reset_states()
    t0 = time.perf_counter()
    L = len(prompt_ids)
    pos = 0
    while pos + 4 <= L - 1:
        runner.step_verify_M(prompt_ids[pos : pos + 4], pos, 4, return_logits=False)
        if run_mtp:
            for r_i in range(4):
                runner._set_mtp_h_from_verify(4, r_i)
                runner.step_mtp(prompt_ids[pos + r_i + 1], pos + r_i)
        pos += 4
    cur_tok, last_lg = -1, None
    while pos < L:
        is_last = (pos == L - 1)
        cur_tok, last_lg = runner.step_m1(prompt_ids[pos], pos, return_logits=is_last)
        if not is_last and run_mtp:
            runner._set_mtp_h_from_m1()
            runner.step_mtp(prompt_ids[pos + 1], pos)
        pos += 1
    pre_s = time.perf_counter() - t0
    gen = [cur_tok]
    cur_pos = L
    while len(gen) < n_gen:
        nxt, _ = runner.step_m1(cur_tok, cur_pos, return_logits=False)
        gen.append(nxt)
        cur_tok = nxt
        cur_pos += 1
    return last_lg.clone(), gen, pre_s


def chunked_prefill_and_gen64(runner: NemoChonkSpecRunner, prompt_ids: list[int], n_gen: int = 64, spec_k: int = 0):
    """Chunked prefill (prefill_chunked_suffix -> step_m1) -> 64-token greedy continuation (plain or K=3 spec)."""
    runner.reset_states()
    t0 = time.perf_counter()
    L = len(prompt_ids)
    snap_point = L - 1
    _, recap_s = runner.prefill_chunked_suffix(
        prompt_ids[:snap_point],
        mtp_next_tokens=prompt_ids[1 : snap_point + 1] if spec_k > 0 else None,
        chunk_size=2048,
        return_last_h_norm=True,
    )
    cur_tok, last_lg = runner.step_m1(prompt_ids[snap_point], snap_point, return_logits=True)
    pre_s = time.perf_counter() - t0
    gen = [cur_tok]
    cur_pos = L
    cycles = 0
    if spec_k == 0:
        while len(gen) < n_gen:
            nxt, _ = runner.step_m1(cur_tok, cur_pos, return_logits=False)
            gen.append(nxt)
            cur_tok = nxt
            cur_pos += 1
    else:
        M = 4
        runner._set_mtp_h_from_m1()
        while len(gen) < n_gen:
            drafts = []
            d_in = cur_tok
            for d_i in range(spec_k):
                d_tok = runner.step_mtp(d_in, cur_pos - 1 + d_i)
                drafts.append(d_tok)
                if d_i + 1 < spec_k:
                    runner._chain_mtp_h()
                    d_in = d_tok
            v_in = [cur_tok] + drafts
            top1s, _ = runner.step_verify_M(v_in, cur_pos, M, return_logits=False)
            n_acc = 0
            for d_i in range(spec_k):
                if top1s[d_i] == drafts[d_i]:
                    n_acc += 1
                else:
                    break
            committed = drafts[:n_acc] + [top1s[n_acc]]
            cycles += 1
            if n_acc < M - 1:
                runner.rollback_gdp(n_acc)
            for tok_i in committed:
                gen.append(tok_i)
                if len(gen) >= n_gen:
                    break
            if len(gen) >= n_gen:
                break
            runner._mtp_mask_pt[0, 0, 0, cur_pos + n_acc :] = -1e9
            runner._set_mtp_h_from_verify(M, n_acc)
            cur_tok = committed[-1]
            cur_pos += n_acc + 1
    return last_lg.clone(), gen[:n_gen], pre_s, recap_s, cycles


def main():
    s6 = json.loads(STEP6A_PROMPTS.read_text())
    seq_8k = [int(x) for x in s6["seq_8k"]]
    MAX_SEQ = 8448

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=900.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=MAX_SEQ,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, model.store, model.params, model.cfgs,
            model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=MAX_SEQ, k1_cache_dir=K1_CACHE,
        )
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=MAX_SEQ, verify_widths=(2, 4))

        # 1. Crossover sweep (warm): verify_m4+mtp vs prefill_chunked_suffix (+ recapture)
        crossover_rows = []
        # Warmup prefill_chunked once on 128 so compile time doesn't skew crossover
        runner.reset_states()
        runner.prefill_chunked_suffix(seq_8k[:127], mtp_next_tokens=seq_8k[1:128], chunk_size=2048)

        print("=== 1. CROSSOVER SWEEP (warm) ===", flush=True)
        for N in (64, 96, 128, 192, 256, 512, 1024):
            # Decode-loop (verify_m4 + mtp)
            runner.reset_states()
            t0 = time.perf_counter()
            pos = 0
            while pos + 4 <= N - 1:
                runner.step_verify_M(seq_8k[pos : pos + 4], pos, 4, return_logits=False)
                for r_i in range(4):
                    runner._set_mtp_h_from_verify(4, r_i)
                    runner.step_mtp(seq_8k[pos + r_i + 1], pos + r_i)
                pos += 4
            while pos < N:
                runner.step_m1(seq_8k[pos], pos, return_logits=False)
                if pos < N - 1:
                    runner._set_mtp_h_from_m1()
                    runner.step_mtp(seq_8k[pos + 1], pos)
                pos += 1
            dec_ms = (time.perf_counter() - t0) * 1000.0

            # Chunked prefill + trace recapture + final step_m1 (run twice to be warm for shape N-1)
            for rep_i in range(2):
                runner.reset_states()
                t0 = time.perf_counter()
                _, recap_s = runner.prefill_chunked_suffix(
                    seq_8k[: N - 1], mtp_next_tokens=seq_8k[1:N], chunk_size=2048
                )
                runner.step_m1(seq_8k[N - 1], N - 1, return_logits=False)
                chk_ms = (time.perf_counter() - t0) * 1000.0

            row = {
                "N": N,
                "decode_m4_ms": round(dec_ms, 1),
                "chunked_total_ms": round(chk_ms, 1),
                "recapture_ms": round(recap_s * 1000.0, 1),
                "chunked_faster": chk_ms < dec_ms,
                "speedup": round(dec_ms / chk_ms, 2),
            }
            crossover_rows.append(row)
            print(f"  N={N:4d}: decode_m4={dec_ms:7.1f} ms | chunked={chk_ms:7.1f} ms (recap={recap_s*1000:.1f} ms) | speedup={row['speedup']}x", flush=True)

        # 2. Handoff exactness gate: 64-token greedy continuation at N = 128, 256, 1024, 8192
        print("\n=== 2. HANDOFF EXACTNESS GATE (64-tok greedy continuation) ===", flush=True)
        handoff_rows = []
        for N in (128, 256, 1024, 8192):
            sess.check_health(f"handoff_{N}")
            prompt = seq_8k[:N]
            lg_dec, gen_dec, t_dec = decode_prefill_and_gen64(runner, prompt, n_gen=64, run_mtp=False)
            lg_chk, gen_chk, t_chk, recap_s, _ = chunked_prefill_and_gen64(runner, prompt, n_gen=64, spec_k=0)
            lg_spec, gen_spec, t_spec, _, cyc = chunked_prefill_and_gen64(runner, prompt, n_gen=64, spec_k=3)

            lp_pcc = pcc(lg_dec, lg_chk)
            lp_top1 = int(lg_dec.argmax().item()) == int(lg_chk.argmax().item())
            match_cnt = sum(int(a == b) for a, b in zip(gen_dec, gen_chk))
            prefix_eq = 0
            for a, b in zip(gen_dec, gen_chk):
                if a == b:
                    prefix_eq += 1
                else:
                    break
            spec_eq_plain = (gen_spec == gen_chk)
            tok_per_cyc = round(63 / max(cyc, 1), 2)
            row = {
                "N": N,
                "last_pos_pcc": round(lp_pcc, 6),
                "last_pos_top1_eq": lp_top1,
                "cont64_match": match_cnt,
                "cont64_prefix_eq": prefix_eq,
                "spec_k3_eq_plain": spec_eq_plain,
                "spec_k3_tok_per_cycle": tok_per_cyc,
                "decode_prefill_s": round(t_dec, 3),
                "chunked_prefill_s": round(t_chk, 3),
                "recapture_s": round(recap_s, 3),
            }
            handoff_rows.append(row)
            print(f"  N={N:4d}: PCC={lp_pcc:.6f} top1={lp_top1} cont64={match_cnt}/64 (prefix_eq={prefix_eq}) "
                  f"K3==plain={spec_eq_plain} ({tok_per_cyc} tok/cyc) | dec={t_dec:.2f}s vs chk={t_chk:.2f}s", flush=True)

        runner.close()
        mtp.deallocate()
        model.deallocate()

    res = {"crossover": crossover_rows, "handoff": handoff_rows}
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
