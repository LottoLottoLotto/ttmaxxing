#!/usr/bin/env python3
"""Bisect Reviewer Addendum A:
  1. Check ttnn.all_reduce FP32 accuracy vs exact FP32 torch sum on pinned vs cand!
  2. Save/compare last-position full-vocab logits at 1K, 2K, 4K, 8K (PCC, max_abs, top-5)
     between pinned and cand, plus 2,504-token needle prompt check on cand.

Usage:
  run_p1_bisect_ar_and_prefill.py pinned
  run_p1_bisect_ar_and_prefill.py cand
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
from ttmx.blocks.ops import all_reduce_tp
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
REF_PT = Path("/home/ttuser/work/nemochonk/raw/p1_prefill_logits_pinned.pt")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / (da.norm() * db.norm() + 1e-12))


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    stock_cache = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache")
    k1_cache = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache")
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_bisect_ar_prefill_{pin}.json")

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    para = (
        "In distributed systems engineering, deterministic state transitions and explicit memory ownership "
        "prevent silent corruption across concurrent execution streams. Each shard processes an independent "
        "slice of the hidden dimension while synchronizing reductions over the ring interconnect. "
    )
    long_toks = tok.format_chat([{"role": "user", "content": para * 260}], reasoning_effort="medium")

    # Needle prompt (exact passkey needle at ~2,504 tokens)
    needle_code = "739184"
    hay_before = (para * 35)
    hay_after = (para * 35)
    needle_prompt = tok.format_chat(
        [{
            "role": "user",
            "content": f"{hay_before}\nThe secret verification passkey is {needle_code}.\n{hay_after}\nWhat is the secret verification passkey? Answer with only the 6-digit number.",
        }],
        reasoning_effort="medium",
    )

    ref_logits = torch.load(REF_PT, map_location="cpu") if (pin == "cand" and REF_PT.exists()) else {}
    saved_logits = {}
    res = {"pin": pin, "ar_fp32_check": {}, "prefill_lengths": {}, "needle": {}}

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=480) as sess:
        md = sess.mesh_device

        # 1. Exact FP32 all_reduce accuracy vs torch 4*x
        g = torch.Generator().manual_seed(777)
        x_cpu = torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32) * 2.0
        for mem_name, mem in (("L1", ttnn.L1_MEMORY_CONFIG), ("DRAM", ttnn.DRAM_MEMORY_CONFIG)):
            x_tt = ttnn.from_torch(
                x_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md,
                memory_config=mem, mesh_mapper=ttnn.ReplicateTensorToMesh(md),
            )
            y_tt = all_reduce_tp(x_tt, consume_input=False, memory_config=mem)
            ttnn.synchronize_device(md)
            y0 = ttnn.to_torch(ttnn.get_device_tensors(y_tt)[0]).float()
            ref_sum = x_cpu * 4.0
            err = (y0 - ref_sum).abs()
            res["ar_fp32_check"][mem_name] = {
                "max_abs_vs_torch_4x": round(float(err.max().item()), 8),
                "mean_abs_vs_torch_4x": round(float(err.mean().item()), 8),
                "pcc_vs_torch_4x": round(pcc(y0, ref_sum), 8),
            }
            print(f"[AR FP32 {mem_name}] max_abs_vs_4x={err.max().item():.6e} mean_abs={err.mean().item():.6e}", flush=True)
            x_tt.deallocate(True); y_tt.deallocate(True)

        # 2. Load model and compare prefill last-position logits at 1K, 2K, 4K, 8K
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=stock_cache, max_seq_len=10240,
            session=sess, use_k1=True, k1_cache_dir=k1_cache,
        )
        for L in (1024, 2048, 4096, 8192):
            st = model.init_states(max_seq_len=10240)
            lg = prefill_chunked(
                model, long_toks[:L], st, chunk_size=min(L, 4096), session=sess,
                sync_final_device_state=False, return_all_logits=False,
                use_k3=True, aligned_wy_split=True,
            )
            lg = lg.float().cpu().reshape(-1)
            saved_logits[str(L)] = lg
            t5_v, t5_i = lg.topk(5)
            entry = {
                "top5_ids": t5_i.tolist(),
                "top5_vals": [round(float(x), 4) for x in t5_v.tolist()],
                "top1_2_margin": round(float((t5_v[0] - t5_v[1]).item()), 4),
            }
            if str(L) in ref_logits:
                rlg = ref_logits[str(L)].float().reshape(-1)
                entry["pcc_vs_pinned"] = round(pcc(lg, rlg), 6)
                entry["max_abs_vs_pinned"] = round(float((lg - rlg).abs().max().item()), 5)
                entry["mean_abs_vs_pinned"] = round(float((lg - rlg).abs().mean().item()), 5)
                entry["top1_eq_pinned"] = (int(t5_i[0].item()) == int(rlg.argmax().item()))
            res["prefill_lengths"][str(L)] = entry
            print(f"[Prefill L={L}] {entry}", flush=True)
            for s in st.values():
                s.deallocate()

        # 3. Needle check (~2.5K prompt -> 24 greedy decode steps)
        st_n = model.init_states(max_seq_len=10240)
        lg_n = prefill_chunked(
            model, needle_prompt, st_n, chunk_size=2048, session=sess,
            sync_final_device_state=True, return_all_logits=False,
            use_k3=True, aligned_wy_split=True,
        )
        cur = int(lg_n.argmax().item())
        gen = [cur]
        for s_i in range(23):
            if cur == 2:
                break
            lg_d = prefill_chunked(
                model, [cur], st_n, chunk_size=1, session=sess,
                sync_final_device_state=False, return_all_logits=False,
                use_k3=True, aligned_wy_split=True,
            )
            cur = int(lg_d.argmax().item())
            gen.append(cur)
        gen_txt = tok.decode(gen)
        res["needle"] = {
            "prompt_len": len(needle_prompt),
            "expected": needle_code,
            "generated_text": gen_txt,
            "pass": (needle_code in gen_txt),
        }
        print(f"[Needle L={len(needle_prompt)}] pass={res['needle']['pass']} text={gen_txt!r}", flush=True)
        for s in st_n.values():
            s.deallocate()
        model.deallocate()

    if pin == "pinned":
        torch.save(saved_logits, REF_PT)

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
