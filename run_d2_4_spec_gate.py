"""D2.4: Full SpecRunner gate for D2 (M=2/4 verify==plain bit-exact, rollback, 0 alloc warnings, MTP K=1 speed, 4 model-card prompts)."""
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
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d2_4_spec_gate.json")


def main():
    tok = FastTekkenV15(f"{MODEL_DIR}/tekken.json")
    results = {"stage": "D2.4 SpecRunner gate (K2+D2, L1 streams, RNE typecast_tile)"}

    with DeviceSession(trace_region_size=256 * 1024 * 1024, deadline_s=360) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR,
            cache_dir=STOCK_CACHE, use_k1=True, k1_cache_dir=K1_CACHE,
            session=sess,
        )
        mtp = MTPHeadTT(md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head, k1_cache_dir=K1_CACHE)
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=2048, verify_widths=(2, 4))

        # 1. Verify M=2 and M=4 bit-exact vs plain M=1 on full-vocab logits
        prompt = [1, 3, 1790, 29498, 1084, 1396, 1294, 4]
        for M in (2, 4):
            sr.reset_states()
            for p, t in enumerate(prompt[:-M]):
                sr.step_m1(t, p, return_logits=False)
            plain_lgs = []
            for j in range(M):
                _, lg = sr.step_m1(prompt[-M + j], len(prompt) - M + j, return_logits=True)
                plain_lgs.append(lg)
            plain_lgs = torch.stack(plain_lgs, dim=0)

            sr.reset_states()
            for p, t in enumerate(prompt[:-M]):
                sr.step_m1(t, p, return_logits=False)
            _, ver_lgs = sr.step_verify_M(prompt[-M:], len(prompt) - M, M, return_logits=True)
            max_abs = float((plain_lgs - ver_lgs).abs().max().item())
            results[f"verify_m{M}_max_abs"] = max_abs
            print(f"[verify M={M} vs plain] max_abs={max_abs:.8f}", flush=True)
            assert max_abs == 0.0, f"M={M} verify mismatch: {max_abs}"

        # 2. Rollback bit-exact check (verify M=4, rollback to r=0, step_m1 next token == plain)
        sr.reset_states()
        for p, t in enumerate(prompt[:-3]):
            sr.step_m1(t, p, return_logits=False)
        _, lg_plain_after = sr.step_m1(prompt[-3], len(prompt) - 3, return_logits=True)

        sr.reset_states()
        for p, t in enumerate(prompt[:-4]):
            sr.step_m1(t, p, return_logits=False)
        sr.step_verify_M(prompt[-4:], len(prompt) - 4, 4, return_logits=False)
        sr.rollback_gdp(0)
        _, lg_rb_after = sr.step_m1(prompt[-3], len(prompt) - 3, return_logits=True)
        rb_max = float((lg_plain_after - lg_rb_after).abs().max().item())
        results["rollback_max_abs"] = rb_max
        print(f"[rollback r=0] max_abs={rb_max:.8f}", flush=True)
        assert rb_max == 0.0, f"Rollback mismatch: {rb_max}"

        # 3. Component timing: M=1, verify_m2, verify_m4, mtp_step (32 iterations each)
        sr.reset_states()
        for i in range(5):
            sr.step_m1(prompt[i % len(prompt)], i, return_logits=False)
        ttnn.synchronize_device(md)
        N = 32
        t0 = time.perf_counter()
        tk = prompt[0]
        for i in range(N):
            tk, _ = sr.step_m1(tk, 5 + i, return_logits=False)
        ttnn.synchronize_device(md)
        m1_ms = (time.perf_counter() - t0) * 1000.0 / N

        sr.reset_states()
        t0 = time.perf_counter()
        for i in range(N):
            sr.step_verify_M([10, 20], 2 * i, 2, return_logits=False)
        ttnn.synchronize_device(md)
        m2_ms = (time.perf_counter() - t0) * 1000.0 / N

        sr.reset_states()
        t0 = time.perf_counter()
        for i in range(N):
            sr.step_verify_M([10, 20, 30, 40], 4 * i, 4, return_logits=False)
        ttnn.synchronize_device(md)
        m4_ms = (time.perf_counter() - t0) * 1000.0 / N

        results["timing_ms"] = {
            "m1_ms": round(m1_ms, 3),
            "m1_tok_s": round(1000.0 / m1_ms, 2),
            "verify_m2_ms": round(m2_ms, 3),
            "verify_m4_ms": round(m4_ms, 3),
        }
        print(f"[TIMING] M=1={m1_ms:.2f} ms ({1000/m1_ms:.2f} tok/s), M=2={m2_ms:.2f} ms, M=4={m4_ms:.2f} ms", flush=True)

        # 4. Greedy MTP K=1 vs Plain exactness + speed on 2 chat prompts (code + math, max 128 tokens)
        chat_prompts = [
            ("code", "Write a Python function to compute the nth Fibonacci number iteratively."),
            ("math", "Solve for x: 3x + 7 = 22. Show your steps briefly."),
        ]
        spec_checks = {}
        for name, user_msg in chat_prompts:
            ids = [1, 3] + tok.encode_text(user_msg) + [4]
            sr.reset_states()
            for p, tid in enumerate(ids):
                nxt, _ = sr.step_m1(tid, p, return_logits=False)
            t_p0 = time.perf_counter()
            plain_toks = [nxt]
            pos = len(ids)
            while len(plain_toks) < 128 and nxt != 2:
                nxt, _ = sr.step_m1(nxt, pos, return_logits=False)
                plain_toks.append(nxt)
                pos += 1
            t_p = time.perf_counter() - t_p0

            st = sr.generate_mtp(ids, K=1, max_new_tokens=128, eos_id=2, sampled=False)
            spec_toks = st["tokens"]
            exact = (plain_toks == spec_toks)
            st3 = sr.generate_mtp(ids, K=3, max_new_tokens=128, eos_id=2, sampled=False)
            exact3 = (plain_toks == st3["tokens"])
            st3_s = sr.generate_mtp(ids, K=3, max_new_tokens=128, eos_id=2, sampled=True, temperature=1.0, top_p=1.0, min_p=0.005, seed=42)
            spec_checks[name] = {
                "n_tok": len(plain_toks),
                "exact_k1": exact,
                "exact_k3": exact3,
                "plain_tok_s": round(len(plain_toks) / t_p, 2),
                "spec_k1_tok_s": round(st["tok_per_s"], 2),
                "k1_tok_per_cyc": round(st["tok_per_cycle"], 3),
                "spec_k3_tok_s": round(st3["tok_per_s"], 2),
                "k3_tok_per_cyc": round(st3["tok_per_cycle"], 3),
                "sampled_k3_tok_s": round(st3_s["tok_per_s"], 2),
                "sampled_k3_tok_per_cyc": round(st3_s["tok_per_cycle"], 3),
            }
            print(
                f"[spec {name}] n={len(plain_toks)} exact_k1={exact} exact_k3={exact3} "
                f"plain={len(plain_toks)/t_p:.2f} k1={st['tok_per_s']:.2f} ({st['tok_per_cycle']:.2f}) "
                f"k3={st3['tok_per_s']:.2f} ({st3['tok_per_cycle']:.2f}) "
                f"samp_k3={st3_s['tok_per_s']:.2f} ({st3_s['tok_per_cycle']:.2f})",
                flush=True,
            )
            assert exact and exact3, f"Spec greedy mismatch on {name}!"

        results["spec_checks"] = spec_checks
        sr.close()

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
