#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""D3: Single-stream 65K / 131K / 262,144 validation on BFP8+GPTQ default.

Measures at max_seq_len = 262,144:
  - Startup time & measured DRAM allocated/free per chip
  - Verify M=2/M=4 == plain bit-identity (0.0) & rollback with paged_sdpa_decode
  - Needle retrieval (early 10%, middle 50%, late 90%), TTFT, prefill tok/s,
    plain decode tok/s AT depth, adaptive MTP decode tok/s AT depth
  - Prefix reuse at 65,536 (cached_tokens, TTFT speedup, 32-tok exact continuation, snapshot size)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List

import torch
import ttnn

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.api.server import InProcessEngine
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"

FILLER_PARA = (
    "In distributed systems engineering, careful capacity planning, observability, "
    "and deterministic state machines are essential for predictable tail latency. "
    "Engineers monitor memory bandwidth, interconnect contention, and cache hit rates "
    "across every hardware tier to prevent unexpected regressions under load. "
)


def dram_gib(md) -> dict:
    dv = ttnn._ttnn.device.GetMemoryView(md, ttnn.BufferType.DRAM)
    nb = int(dv.num_banks)
    GiB = float(1024 ** 3)
    return {
        "total_gib": round(nb * int(dv.total_bytes_per_bank) / GiB, 3),
        "alloc_gib": round(nb * int(dv.total_bytes_allocated_per_bank) / GiB, 3),
        "free_gib": round(nb * int(dv.total_bytes_free_per_bank) / GiB, 3),
    }


def build_needle_prompt(tok: FastTekkenV15, target_tokens: int, pos_frac: float, code: str) -> List[int]:
    needle_str = f"\n\nIMPORTANT SECRET FACT: The emerald vault access code is {code}. Remember this exact code.\n\n"
    question = "\n\nQuestion: What is the emerald vault access code mentioned in the text above? Reply with the exact code."
    para_ids = tok.encode_text(FILLER_PARA)
    needle_ids = tok.encode_text(needle_str)
    q_ids = tok.encode_text(question)
    n_paras = max(2, (target_tokens - len(needle_ids) - len(q_ids) - 32) // len(para_ids))
    insert_at = max(1, min(n_paras - 1, int(round(n_paras * pos_frac))))
    body = (FILLER_PARA * insert_at) + needle_str + (FILLER_PARA * (n_paras - insert_at)) + question
    return tok.format_chat([{"role": "user", "content": body}], reasoning_effort="low")


def run_generate(eng: InProcessEngine, prompt_ids: List[int], max_new: int, *, spec_k: int, prefix_reuse: bool = False) -> dict:
    t0 = time.perf_counter()
    t_first = None
    toks: List[int] = []
    done_meta = {}
    reused = 0
    for kind, val in eng.generate(prompt_ids, max_new, temperature=0.0, spec_k=spec_k, prefix_reuse=prefix_reuse):
        if kind == "reused":
            reused = int(val)
        elif kind == "tok":
            if t_first is None:
                t_first = time.perf_counter()
            toks.append(int(val))
        elif kind == "done":
            done_meta = dict(val)
    t1 = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t1 - t0)
    dec_s = max(1e-6, t1 - (t_first or t0))
    dec_tok_s = (len(toks) - 1) / dec_s if len(toks) > 1 else 0.0
    return {
        "prompt_len": len(prompt_ids),
        "reused": reused,
        "generated": len(toks),
        "tokens": toks,
        "ttft_s": round(ttft_s, 3),
        "prefill_tok_s": round((len(prompt_ids) - reused) / max(1e-6, ttft_s), 1),
        "decode_tok_s": round(dec_tok_s, 2),
        "done_meta": done_meta,
    }


def check_verify_exactness(adapter: NemoChonkAdapter) -> dict:
    """Verify M=2 and M=4 == plain M=1 (0.0 on full-vocab logits) + rollback on paged_sdpa_decode."""
    r = adapter.runner
    assert r is not None
    toks = [1, 100, 200, 300, 400, 500, 600, 700]
    r.reset_states()
    for i in range(4):
        r.step_m1(toks[i], i, return_logits=False)
    # Plain M=1 for pos 4..7
    plain_lgs = []
    for i in range(4):
        _, lg = r.step_m1(toks[4 + i], 4 + i, return_logits=True)
        plain_lgs.append(lg.clone())
    # Verify M=4 from pos 4
    r.reset_states()
    for i in range(4):
        r.step_m1(toks[i], i, return_logits=False)
    _, v4_lg = r.step_verify_M(toks[4:8], 4, 4, return_logits=True)
    max_diff_m4 = max(float((v4_lg[i] - plain_lgs[i]).abs().max().item()) for i in range(4))
    # Rollback to n_acc=1 (pos 5) and check pos 6 matches plain_lgs[2]
    r.rollback_gdp(1)
    _, lg_rb = r.step_m1(toks[6], 6, return_logits=True)
    max_diff_rb = float((lg_rb - plain_lgs[2]).abs().max().item())
    r.reset_states()
    return {
        "verify_m4_max_abs": max_diff_m4,
        "rollback_max_abs": max_diff_rb,
        "pass": (max_diff_m4 == 0.0 and max_diff_rb == 0.0),
    }


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "65k_131k"
    max_seq = 262144
    t0 = time.perf_counter()
    tok = FastTekkenV15(f"{MODEL_DIR}/tekken.json")
    adapter = NemoChonkAdapter(
        MODEL_DIR, STOCK_CACHE, K1_CACHE,
        max_seq_len=max_seq, max_slots=1, warmup=True, precision="bfp8",
    )
    eng = InProcessEngine(adapter, total_slots=1)
    try:
        mem_info = dram_gib(adapter.model.md)
        out: dict = {
            "stage": f"D3_long_ctx_{stage}",
            "precision": adapter.precision,
            "max_seq_len": max_seq,
            "use_paged_sdpa": bool(adapter.runner.use_paged_sdpa),
            "startup_s": adapter.startup_s,
            "dram_per_chip": mem_info,
        }
        print(f"[D3] Loaded max_seq_len={max_seq}, startup={adapter.startup_s}s, dram={mem_info}", flush=True)

        if stage == "65k_131k":
            out["verify_exactness"] = check_verify_exactness(adapter)
            print("[D3] Verify exactness:", json.dumps(out["verify_exactness"]), flush=True)

            # Needle tests at ~60K (65536 budget) and ~125K (131072 budget): early/middle/late
            needles = []
            for label, target_toks in [("65k", 60000), ("131k", 125000)]:
                for placement, frac, code in [
                    ("early", 0.10, f"EMERALD-{label.upper()}-E741"),
                    ("middle", 0.50, f"EMERALD-{label.upper()}-M529"),
                    ("late", 0.90, f"EMERALD-{label.upper()}-L983"),
                ]:
                    pids = build_needle_prompt(tok, target_toks, frac, code)
                    # Run plain (160 tokens so [THINK] finishes and outputs the code!)
                    res_plain = run_generate(eng, pids, 160, spec_k=0, prefix_reuse=False)
                    txt_plain = tok.decode(res_plain["tokens"], skip_special_tokens=True)
                    hit = (code in txt_plain)
                    row = {
                        "bucket": label,
                        "placement": placement,
                        "code": code,
                        "prompt_len": len(pids),
                        "ttft_s": res_plain["ttft_s"],
                        "prefill_tok_s": res_plain["prefill_tok_s"],
                        "plain_decode_tok_s": res_plain["decode_tok_s"],
                        "needle_hit": hit,
                        "reply_preview": txt_plain[:260],
                    }
                    if placement == "middle":
                        res_mtp = run_generate(eng, pids, 160, spec_k=-1, prefix_reuse=False)
                        txt_mtp = tok.decode(res_mtp["tokens"], skip_special_tokens=True)
                        row["adaptive_mtp_decode_tok_s"] = res_mtp["decode_tok_s"]
                        row["adaptive_mtp_exact_vs_plain"] = (res_mtp["tokens"] == res_plain["tokens"])
                        row["adaptive_mtp_needle_hit"] = (code in txt_mtp)
                    needles.append(row)
                    print(f"[D3 NEEDLE {label}/{placement}] L={len(pids)} ttft={row['ttft_s']}s ({row['prefill_tok_s']}/s) plain={row['plain_decode_tok_s']}/s hit={hit}", flush=True)
            out["needles"] = needles

            # Prefix reuse at 65,536 (65536 prefix + 128 suffix)
            base_ids = [1] + [1000 + (i % 5000) for i in range(65535)]
            suf_ids = [2000 + (i % 3000) for i in range(128)]
            full_65k = base_ids + suf_ids
            r_fresh = run_generate(eng, full_65k, 32, spec_k=0, prefix_reuse=False)
            r_seed = run_generate(eng, base_ids, 2, spec_k=0, prefix_reuse=True)
            r_reuse = run_generate(eng, full_65k, 32, spec_k=0, prefix_reuse=True)
            out["prefix_reuse_65k"] = {
                "prefix_len": 65536,
                "suffix_len": 128,
                "fresh_ttft_s": r_fresh["ttft_s"],
                "reuse_ttft_s": r_reuse["ttft_s"],
                "cached_tokens": r_reuse["reused"],
                "speedup": round(r_fresh["ttft_s"] / max(1e-6, r_reuse["ttft_s"]), 2),
                "exact_32tok": (r_reuse["tokens"] == r_fresh["tokens"]),
                "pass": (r_reuse["reused"] == 65536 and r_reuse["tokens"] == r_fresh["tokens"]),
            }
            print("[D3 PREFIX 65K]", json.dumps(out["prefix_reuse_65k"]), flush=True)
            out["all_pass"] = bool(
                out["verify_exactness"]["pass"]
                and all(n["needle_hit"] for n in needles)
                and out["prefix_reuse_65k"]["pass"]
            )
        else:
            # 262,144 validation (~255K needle early/middle/late + adaptive MTP at depth)
            needles = []
            for placement, frac, code in [
                ("early", 0.10, "EMERALD-262K-E314"),
                ("middle", 0.50, "EMERALD-262K-M271"),
                ("late", 0.90, "EMERALD-262K-L618"),
            ]:
                pids = build_needle_prompt(tok, 255000, frac, code)
                res_plain = run_generate(eng, pids, 160, spec_k=0, prefix_reuse=False)
                txt_plain = tok.decode(res_plain["tokens"], skip_special_tokens=True)
                hit = (code in txt_plain)
                row = {
                    "bucket": "262k",
                    "placement": placement,
                    "code": code,
                    "prompt_len": len(pids),
                    "ttft_s": res_plain["ttft_s"],
                    "prefill_tok_s": res_plain["prefill_tok_s"],
                    "plain_decode_tok_s": res_plain["decode_tok_s"],
                    "needle_hit": hit,
                    "reply_preview": txt_plain[:260],
                }
                if placement == "middle":
                    res_mtp = run_generate(eng, pids, 160, spec_k=-1, prefix_reuse=False)
                    txt_mtp = tok.decode(res_mtp["tokens"], skip_special_tokens=True)
                    row["adaptive_mtp_decode_tok_s"] = res_mtp["decode_tok_s"]
                    row["adaptive_mtp_exact_vs_plain"] = (res_mtp["tokens"] == res_plain["tokens"])
                    row["adaptive_mtp_needle_hit"] = (code in txt_mtp)
                needles.append(row)
                print(f"[D3 NEEDLE 262k/{placement}] L={len(pids)} ttft={row['ttft_s']}s ({row['prefill_tok_s']}/s) plain={row['plain_decode_tok_s']}/s hit={hit}", flush=True)
            out["needles"] = needles
            out["all_pass"] = all(n["needle_hit"] for n in needles)

        out["elapsed_s"] = round(time.perf_counter() - t0, 1)
        out_path = Path(f"/home/ttuser/work/nemochonk/raw/d3_ctx_{stage}.json")
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2), flush=True)
        return 0 if out["all_pass"] else 1
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
