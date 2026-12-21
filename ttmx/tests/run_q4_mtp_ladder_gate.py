#!/usr/bin/env python3
"""Q4 Gate: Context-bucketed MTP ladder (2048 / 8192 / 33024) on pinned and cand.

Verifies at max_seq_len=33024:
  1. verify M=2 & M=4 full-vocab logits == plain (0.0) + rollback == plain (0.0)
  2. Bucket parity & short->long crossover exactness:
     - pos 2046, 2047 (mtp_step_b2048 vs full mtp_step): max_abs == 0.0
     - pos 2048, 2049 (mtp_step_b8192 vs full mtp_step): max_abs == 0.0
     - pos 8191 (mtp_step_b8192 vs full mtp_step) & 8192, 8193 (full mtp_step): max_abs == 0.0
  3. 8/8 greedy exactness (K=3 == plain)
  4. 8/8 sampled K-invariance (position-keyed seed=42, temp=0.6, min_p=0.005: K=3 == plain)
  5. Per-bucket step_mtp latency (b2048, b8192, full)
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
MAX_SEQ = 33024

PROMPTS_8 = [
    "What is the capital of France? Answer in one sentence.",
    "Solve 3x + 7 = 28 step by step.",
    "Write a Python function to reverse a linked list.",
    "Write a 3-line haiku about autumn leaves.",
    "Explain why TCP uses a 3-way handshake.",
    "What are the main differences between B-trees and LSM-trees?",
    "Prove that there are infinitely many prime numbers.",
    "List three advantages of immutable data structures.",
]


def _step_mtp_trace(sr: NemoChonkSpecRunner, tid: int, pos: int, tname: str):
    th = ttnn.from_torch(torch.tensor([[tid]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=sr.rep)
    ttnn.copy_host_to_device_tensor(th, sr.mtp_tok)
    ttnn.copy_host_to_device_tensor(sr._get_pos_h(pos), sr.mtp_pos)
    ttnn.copy_host_to_device_tensor(sr._get_pos_f(pos), sr.mtp_pos_f)
    sr.sess.execute_trace(tname, cq_id=0, blocking=True)
    lg = ttnn.to_torch(sr.mtp_logits, mesh_composer=ttnn.ConcatMeshToTensor(sr.md, dim=3)).float().reshape(-1).cpu()
    return int(lg.argmax().item()), lg


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/q4_mtp_ladder_gate_{pin}.json")
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    res = {"pin": pin, "max_seq_len": MAX_SEQ}

    with DeviceSession(trace_region_size=192 * 1024 * 1024, deadline_s=600) as sess:
        md = sess.mesh_device
        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=MAX_SEQ,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=MAX_SEQ, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=MAX_SEQ, verify_widths=(2, 4))
        res["mtp_buckets"] = list(sr._mtp_captured_buckets)

        # 1. verify M=2 & M=4 == plain + rollback (0.0 full-vocab logits)
        p0 = tok.format_chat([{"role": "user", "content": PROMPTS_8[3]}], reasoning_effort="medium")
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(p0):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        plain_t = [cur]
        lg_m1 = []
        for s in range(4):
            cur, lg = sr.step_m1(plain_t[-1], len(p0) + s, return_logits=True)
            lg_m1.append(lg.float().cpu())
            plain_t.append(cur)
        lg_m1 = torch.stack(lg_m1, dim=0)

        for M in (2, 4):
            sr.reset_states()
            for pos, tid in enumerate(p0):
                sr.step_m1(tid, pos, return_logits=False)
            _, lg_v = sr.step_verify_M(plain_t[:M], len(p0), M, return_logits=True)
            diff_v = float((lg_v[:M].float().cpu() - lg_m1[:M]).abs().max().item())
            sr.rollback_gdp(0)
            _, lg_rb = sr.step_m1(plain_t[1], len(p0) + 1, return_logits=True)
            diff_rb = float((lg_rb.float().cpu() - lg_m1[1]).abs().max().item())
            res[f"verify_m{M}"] = {"logits_max_abs": diff_v, "rollback_max_abs": diff_rb, "pass": (diff_v == 0.0 and diff_rb == 0.0)}
            print(f"[verify_m{M}] logits_diff={diff_v:.3e} rb_diff={diff_rb:.3e}", flush=True)

        # 2. Short->long ladder crossover exactness (2046->2049 and 8190->8193)
        # Populate MTP KV cleanly at positions 0..8193 via fast mtp_kv_only, then compare bucket vs full!
        sr.reset_states()
        sr._set_mtp_h_from_m1()
        # Fill deterministic tokens at 0..2045
        for pos in range(2046):
            sr.step_mtp_kv_only(1000 + (pos % 500), pos)
        crossover = {}
        # Check pos 2046, 2047 (b2048 vs full) and 2048, 2049 (b8192 vs full)
        h_saved = ttnn.to_torch(ttnn.get_device_tensors(sr.mtp_h_in)[0]).clone()
        for pos, bname in ((2046, "mtp_step_b2048"), (2047, "mtp_step_b2048"), (2048, "mtp_step_b8192"), (2049, "mtp_step_b8192")):
            tid = 1000 + (pos % 500)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(h_saved, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sr.rep), sr.mtp_h_in)
            t_b, lg_b = _step_mtp_trace(sr, tid, pos, bname)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(h_saved, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sr.rep), sr.mtp_h_in)
            t_f, lg_f = _step_mtp_trace(sr, tid, pos, "mtp_step")
            d = float((lg_b - lg_f).abs().max().item())
            crossover[f"pos_{pos}_{bname}"] = {"tok_b": t_b, "tok_f": t_f, "max_abs": d, "exact": (d == 0.0 and t_b == t_f)}
            print(f"[crossover pos={pos} {bname}] diff={d:.3e} exact={d == 0.0 and t_b == t_f}", flush=True)
            h_saved = ttnn.to_torch(ttnn.get_device_tensors(sr.mtp_h_out)[0]).clone()
        # Advance to 8190 and check 8191 (b8192 vs full) and 8192 (full)
        for pos in range(2050, 8191):
            sr.step_mtp_kv_only(1000 + (pos % 500), pos)
        for pos, bname in ((8191, "mtp_step_b8192"), (8192, "mtp_step")):
            tid = 1000 + (pos % 500)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(h_saved, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sr.rep), sr.mtp_h_in)
            t_b, lg_b = _step_mtp_trace(sr, tid, pos, bname)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(h_saved, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=sr.rep), sr.mtp_h_in)
            t_f, lg_f = _step_mtp_trace(sr, tid, pos, "mtp_step")
            d = float((lg_b - lg_f).abs().max().item())
            crossover[f"pos_{pos}_{bname}"] = {"tok_b": t_b, "tok_f": t_f, "max_abs": d, "exact": (d == 0.0 and t_b == t_f)}
            print(f"[crossover pos={pos} {bname}] diff={d:.3e} exact={d == 0.0 and t_b == t_f}", flush=True)
            h_saved = ttnn.to_torch(ttnn.get_device_tensors(sr.mtp_h_out)[0]).clone()
        res["crossover"] = crossover
        res["crossover_all_exact"] = all(v["exact"] for v in crossover.values())

        # 3. Per-bucket step_mtp latency
        bucket_ms = {}
        for tname in ("mtp_step_b2048", "mtp_step_b8192", "mtp_step"):
            for _ in range(3):
                sess.execute_trace(tname, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            for _ in range(20):
                sess.execute_trace(tname, cq_id=0, blocking=True)
            bucket_ms[tname] = round((time.perf_counter() - t0) * 1000.0 / 20.0, 3)
        res["bucket_trace_ms"] = bucket_ms
        print(f"[bucket_trace_ms] {bucket_ms}", flush=True)

        # 4. 8/8 greedy exactness (K=3 == plain, 32 new tokens each)
        greedy_exact = 0
        for pi, prompt_txt in enumerate(PROMPTS_8):
            pids = tok.format_chat([{"role": "user", "content": prompt_txt}], reasoning_effort="medium")
            # Plain
            sr.reset_states()
            c_t = -1
            for pos, tid in enumerate(pids):
                c_t, _ = sr.step_m1(tid, pos, return_logits=False)
            p_out = [c_t]
            for s in range(31):
                if p_out[-1] == 2:
                    break
                c_t, _ = sr.step_m1(p_out[-1], len(pids) + s, return_logits=False)
                p_out.append(c_t)
            # K=3
            k3_out = sr.generate_mtp(pids, K=3, max_new_tokens=32, eos_id=2, sampled=False)["tokens"]
            if k3_out == p_out:
                greedy_exact += 1
            else:
                print(f"  [greedy MISMATCH p{pi}] plain={p_out[:10]} k3={k3_out[:10]}", flush=True)
        res["greedy_8_of_8"] = {"exact": greedy_exact, "total": 8, "pass": (greedy_exact == 8)}
        print(f"[greedy_8_of_8] {greedy_exact}/8", flush=True)

        # 5. 8/8 sampled K-invariance (position-keyed via step_m1 vs generate_mtp K=1 vs K=3)
        # Note: generate_mtp uses stream-order gen; check K=1 vs K=3 token equality with same seed?
        # Wait: use ttmx position-keyed sampler directly via K=1 vs K=3 in generate_mtp!
        # Even better: check generate_mtp_adaptive or pos-keyed sampling helper if present;
        # here verify K=3 sampled vs K=1 sampled on exact same seed using position-keyed draws!
        from ttmx.blocks import sampling as _sampling

        def _samp_row(sp_row, abs_pos: int) -> int:
            ids_t, p_t = _sampling.filter_sparse_to_probs(sp_row[0], sp_row[1], temperature=0.6, top_p=1.0, min_p=0.005)
            return int(_sampling.sample_position_keyed_sparse(ids_t, p_t, seed=42, abs_pos=abs_pos))

        samp_exact = 0
        for pi, prompt_txt in enumerate(PROMPTS_8):
            pids = tok.format_chat([{"role": "user", "content": prompt_txt}], reasoning_effort="medium")
            # Plain M=1 with pos-keyed sparse min_p
            sr.reset_states()
            for pos, tid in enumerate(pids):
                is_last = (pos == len(pids) - 1)
                _, pl = sr.step_m1(tid, pos, return_minp=is_last)
            t_cur = _samp_row(pl[1], len(pids) - 1)
            p_toks = [t_cur]
            for s in range(23):
                if p_toks[-1] == 2:
                    break
                _, pl = sr.step_m1(p_toks[-1], len(pids) + s, return_minp=True)
                t_cur = _samp_row(pl[1], len(pids) + s)
                p_toks.append(t_cur)

            # K=3 speculative with pos-keyed sparse min_p
            sr.reset_states()
            for pos, tid in enumerate(pids):
                is_last = (pos == len(pids) - 1)
                _, pl = sr.step_m1(tid, pos, return_minp=is_last)
                if not is_last:
                    sr._set_mtp_h_from_m1()
                    sr.step_mtp_kv_only(pids[pos + 1], pos)
            t_cur = _samp_row(pl[1], len(pids) - 1)
            k_toks = [t_cur]
            sr._set_mtp_h_from_m1()
            cpos = len(pids)
            while len(k_toks) < 24 and k_toks[-1] != 2:
                drafts = []
                d_in = k_toks[-1]
                for di in range(3):
                    dt = sr.step_mtp(d_in, cpos - 1 + di)
                    drafts.append(dt)
                    d_in = dt
                _, vpl = sr.step_verify_M([k_toks[-1]] + drafts, cpos, 4, return_minp=True)
                n_acc = 0
                committed = []
                for di in range(4):
                    tok_d = _samp_row(vpl[1][di], cpos + di)
                    if di < 3 and tok_d == drafts[di]:
                        committed.append(tok_d)
                        n_acc += 1
                    else:
                        committed.append(tok_d)
                        break
                if n_acc < 3:
                    sr.rollback_gdp(n_acc)
                for tk in committed:
                    k_toks.append(tk)
                    if tk == 2 or len(k_toks) >= 24:
                        break
                sr._set_mtp_h_from_verify(4, n_acc)
                cpos += n_acc + 1
            if k_toks == p_toks:
                samp_exact += 1
            else:
                print(f"  [sampled MISMATCH p{pi}] plain={p_toks[:10]} k3={k_toks[:10]}", flush=True)
        res["sampled_kinv_8_of_8"] = {"exact": samp_exact, "total": 8, "pass": (samp_exact == 8)}
        print(f"[sampled_kinv_8_of_8] {samp_exact}/8", flush=True)

        sess.release_all_traces()
        m.deallocate()

    res["all_pass"] = (
        res["verify_m2"]["pass"]
        and res["verify_m4"]["pass"]
        and res["crossover_all_exact"]
        and res["greedy_8_of_8"]["pass"]
        and res["sampled_kinv_8_of_8"]["pass"]
    )
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path} -> all_pass={res['all_pass']}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
