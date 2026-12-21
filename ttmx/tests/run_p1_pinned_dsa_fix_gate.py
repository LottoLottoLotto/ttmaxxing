#!/usr/bin/env python3
"""Decode-path re-gate on PINNED (8c48a109) for the (1, M, 4, head_dim) DSA verify tile-layout fix.

Verifies on pinned:
  1. Full-vocab logits verify M=2 == plain (max_abs == 0.0) and verify M=4 == plain (max_abs == 0.0)
  2. GDP rollback bit-exactness (max_abs == 0.0)
  3. 4/4 model-card prompts K=3 == plain exact equality
  4. Plain M=1 and verify M=2/M=4 speeds (no regression vs baseline)
  5. Standalone ttnn.softmax row-position dependence test ([1,1,4,2048] vs [1,1,8,2048])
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
    pin = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_dsa_fix_gate_{pin}.json")
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    res = {"pin": pin}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=480) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False,
        )

        # 0. Standalone softmax row-position dependence test (10 random trials with peaked scores)
        g = torch.Generator().manual_seed(42)
        max_sm_diff = 0.0
        for _ in range(10):
            s8 = torch.randn(1, 1, 8, 2048, generator=g, dtype=torch.float32) * 8.0
            s8[:, :, :4, 56:] = -1e9
            s8[:, :, 4:, 57:] = -1e9
            t4 = ttnn.from_torch(s8[:, :, 4:, :].contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
            t8 = ttnn.from_torch(s8, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
            p4 = ttnn.softmax(t4, dim=-1, numeric_stable=True, compute_kernel_config=cfg)
            p8 = ttnn.softmax(t8, dim=-1, numeric_stable=True, compute_kernel_config=cfg)
            ttnn.synchronize_device(md)
            d = float((ttnn.to_torch(ttnn.get_device_tensors(p8)[0]).float()[0, 0, 4:8, :] - ttnn.to_torch(ttnn.get_device_tensors(p4)[0]).float()[0, 0, :4, :]).abs().max().item())
            max_sm_diff = max(max_sm_diff, d)
            t4.deallocate(True); t8.deallocate(True); p4.deallocate(True); p8.deallocate(True)
        res["softmax_row_pos_max_diff"] = max_sm_diff
        print(f"[Softmax row-pos diff on {pin}] max_abs={max_sm_diff:.3e}", flush=True)

        m = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=4096,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )
        mtp = MTPHeadTT(
            md, m.store, m.params, m.cfgs, m.emb_w, m.lm_head_w, m.pc_lm_head,
            max_seq_len=4096, k1_cache_dir=K1_CACHE,
        )
        sr = NemoChonkSpecRunner(m, mtp, sess, max_seq_len=4096, verify_widths=(2, 4))

        # 1. Full-vocab logits verify M=2 & M=4 == plain + rollback
        pids = [1, 3] + tok.encode_text("Write a 3-line haiku about autumn leaves.") + [4]
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(pids):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        plain_toks = [cur]
        lg_m1 = []
        for s in range(4):
            cur, lg = sr.step_m1(plain_toks[-1], len(pids) + s, return_logits=True)
            lg_m1.append(lg.float().cpu())
            plain_toks.append(cur)
        lg_m1 = torch.stack(lg_m1, dim=0)

        for M in (2, 4):
            sr.reset_states()
            for pos, tid in enumerate(pids):
                sr.step_m1(tid, pos, return_logits=False)
            _, lg_v = sr.step_verify_M(plain_toks[:M], len(pids), M, return_logits=True)
            diff_v = float((lg_v[:M].float().cpu() - lg_m1[:M]).abs().max().item())
            sr.rollback_gdp(0)
            _, lg_rb = sr.step_m1(plain_toks[1], len(pids) + 1, return_logits=True)
            diff_rb = float((lg_rb.float().cpu() - lg_m1[1]).abs().max().item())
            # Warm timing
            sr.reset_states()
            for pos, tid in enumerate(pids):
                sr.step_m1(tid, pos, return_logits=False)
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            for _ in range(16):
                sr.step_verify_M(plain_toks[:M], len(pids), M, return_logits=False)
                sr.rollback_gdp(0)
            ttnn.synchronize_device(md)
            ms_v = (time.perf_counter() - t0) * 1000.0 / 16.0
            res[f"verify_m{M}"] = {
                "logits_max_abs_vs_plain": diff_v,
                "rollback_max_abs_vs_plain": diff_rb,
                "ms_per_call": round(ms_v, 3),
            }
            print(f"[verify_m{M}] diff={diff_v:.3e} rb_diff={diff_rb:.3e} ms={ms_v:.3f}", flush=True)

        # 2. Plain M=1 speed (64 toks)
        sr.reset_states()
        cur = -1
        for pos, tid in enumerate(pids):
            cur, _ = sr.step_m1(tid, pos, return_logits=False)
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        for s in range(63):
            cur, _ = sr.step_m1(cur, len(pids) + s, return_logits=False)
        ttnn.synchronize_device(md)
        ms_m1 = (time.perf_counter() - t0) * 1000.0 / 63.0
        res["plain_m1_ms"] = round(ms_m1, 3)

        # 3. 4/4 model-card prompts K=3 == plain exact equality
        mc_prompts = {
            "capital": "What is the capital of France? Answer in one short sentence.",
            "math": "Compute 17 * 23 and show only the final integer.",
            "code": "Write a 3-line Python function `is_even(n)` returning True if n is even.",
            "haiku": "Write a 3-line haiku about autumn leaves.",
        }
        mc = {}
        for name, txt in mc_prompts.items():
            p_mc = [1, 3] + tok.encode_text(txt) + [4]
            sr.reset_states()
            c = -1
            for pos, tid in enumerate(p_mc):
                c, _ = sr.step_m1(tid, pos, return_logits=False)
            pt = [c]
            for s in range(255):
                if pt[-1] == 2:
                    break
                c, _ = sr.step_m1(c, len(p_mc) + s, return_logits=False)
                pt.append(c)
            rk3 = sr.generate_mtp(p_mc, K=3, max_new_tokens=256, eos_id=2, sampled=False)
            mc[name] = {"exact_eq": (pt == rk3["tokens"]), "len": len(pt), "k3_tok_s": rk3["tok_per_s"], "k3_tok_per_cyc": rk3["tok_per_cycle"]}
            print(f"[MC {name}] {mc[name]}", flush=True)
        res["model_card_4"] = mc
        res["all_pass"] = (
            res["verify_m2"]["logits_max_abs_vs_plain"] == 0.0
            and res["verify_m4"]["logits_max_abs_vs_plain"] == 0.0
            and res["verify_m2"]["rollback_max_abs_vs_plain"] == 0.0
            and res["verify_m4"]["rollback_max_abs_vs_plain"] == 0.0
            and all(v["exact_eq"] for v in mc.values())
        )

        sr.close(); mtp.deallocate(); m.deallocate()

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path} all_pass={res['all_pass']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
