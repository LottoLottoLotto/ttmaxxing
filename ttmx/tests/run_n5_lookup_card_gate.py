# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""N5 Card Gate: Host SuffixLookupDrafter + DraftDepthPolicy exactness & speedup on 4x Blackhole.

Verifies on default BFP8 build (TT_METAL_TRACE_ALLOC_TRACKING=1):
  1. Bit-identity vs plain M=1 (spec_k=0) on 11 prompts (8 standard bench prompts + code-edit, RAG, JSON):
     - Greedy (T=0.0): auto (lookup+K=1) == plain 100% identical tokens.
     - Position-keyed sampled (T=1.0, top_p=1.0, min_p=0.005, seed=42): auto == plain 100% identical tokens.
  2. Like-for-like speed comparison (same session, CPU idle):
     - Reports tok/s per prompt class (bench_8, code_edit, rag_quote, json_tool) for plain, MTP K=1, and N5 Lookup+K=1.
     - Asserts no loss > 1.0% vs MTP K=1 on prompts where lookup never hits (and on bench_8 aggregate).
     - Asserts lookup_cycles > 0 on code_edit.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

from ttmx.core.interfaces import SamplingConfig, StepCmd
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.loader import NemoChonkTokenizer

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"

BENCH_8_PROMPTS = [
    ("bench_0_capital", "What is the capital of France? Answer in one short sentence."),
    ("bench_1_math", "Solve 17 * 23 + 19 step by step and state the final integer."),
    ("bench_2_code", "Write a Python function `is_palindrome(s: str) -> bool` ignoring spaces and case."),
    ("bench_3_haiku", "Write a haiku about a quiet winter morning in the mountains."),
    ("bench_4_explain", "Explain how hash tables handle collisions using chaining vs open addressing."),
    ("bench_5_logic", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain briefly."),
    ("bench_6_sql", "Write an SQL query to find the top 3 departments by average salary from an employees(id, dept, salary) table."),
    ("bench_7_physics", "Why does ice float on liquid water? Explain in two concise paragraphs."),
]


def _run_one(
    adapter: NemoChonkAdapter,
    prompt_ids: List[int],
    max_tokens: int,
    sampling: SamplingConfig,
    *,
    enable_lookup: bool,
    mode: str = "spec",
) -> Tuple[List[int], float, Dict]:
    adapter.reset_slot(0)
    adapter._draft_policy.enable_lookup = bool(enable_lookup)
    cur_tok, _meta = adapter.prefill_chunk(
        0, prompt_ids, 0, [], sampling, is_final=True, full_prompt_ids=prompt_ids
    )
    out = [cur_tok]
    cur_pos = len(prompt_ids)
    t0 = time.perf_counter()
    while len(out) < max_tokens:
        cmd = StepCmd(
            slot_ids=(0,),
            token_ids=(cur_tok,),
            logical_pos=(cur_pos,),
            block_tables=((),),
            sampling=(sampling,),
            mode=mode,
        )
        res = adapter.decode_step(cmd)
        emitted = res.emitted_tokens[0]
        for t in emitted:
            if len(out) < max_tokens:
                out.append(t)
        cur_tok = emitted[-1]
        cur_pos += len(emitted)
    dt = time.perf_counter() - t0
    tok_s = (len(out) - 1) / max(dt, 1e-6)
    return out, tok_s, adapter.slot_draft_stats(0)


def main() -> None:
    tok = NemoChonkTokenizer(MODEL_DIR)
    adapter = NemoChonkAdapter(
        model_dir=MODEL_DIR,
        stock_cache=STOCK_CACHE,
        k1_cache=K1_CACHE,
        max_seq_len=33024,
        precision="bfp8",
        warmup=True,
        max_slots=1,
    )
    try:
        runtime_info = adapter.loaded_runtime_info()
        assert runtime_info["precision"] == "bfp8", f"Expected bfp8, got {runtime_info}"

        sched_excerpt = Path(__file__).resolve().parents[1].joinpath("core/scheduler.py").read_text(encoding="utf-8")[:2400]
        prompt_specs: List[Tuple[str, str, List[int]]] = []
        for pname, ptext in BENCH_8_PROMPTS:
            prompt_specs.append(("bench_8", pname, tok.format_chat([{"role": "user", "content": ptext}])))
        prompt_specs.append((
            "code_edit",
            "code_edit_scheduler",
            tok.format_chat([{
                "role": "user",
                "content": (
                    "Refactor this Python code by adding a docstring to each function while keeping "
                    "every line of logic identical:\n```python\n" + sched_excerpt + "\n```"
                ),
            }]),
        ))
        prompt_specs.append((
            "rag_quote",
            "rag_quote_spec",
            tok.format_chat([{
                "role": "user",
                "content": (
                    "Quote the exact sentences about KV block allocation and prefix caching from the "
                    "following specification verbatim:\n"
                    "Section 1: The shared KVBlockPool manages fixed 64-token physical blocks across all active slots. "
                    "Every allocated block carries an explicit owner_id and triggers an always-on write assertion before mutation. "
                    "Section 2: Prefix snapshots are keyed by compatibility hash, tenant salt, and 2048-aligned restore points. "
                    "Cross-tenant hits are strictly forbidden and always return cached_tokens=0."
                ),
            }]),
        ))
        prompt_specs.append((
            "json_tool",
            "json_tool_inventory",
            tok.format_chat([{
                "role": "user",
                "content": (
                    "Convert this inventory list into a JSON array of objects using the exact keys "
                    "\"device_id\", \"architecture\", \"dram_gib\", \"status\":\n"
                    "chip-0: blackhole, 31.74, healthy\nchip-1: blackhole, 31.74, healthy\n"
                    "chip-2: blackhole, 31.74, healthy\nchip-3: blackhole, 31.74, healthy\n"
                ),
            }]),
        ))

        exact_rows = []
        for pclass, pname, pids in prompt_specs:
            sc_plain = SamplingConfig(temperature=0.0, spec_k=0)
            sc_auto = SamplingConfig(temperature=0.0, spec_k=-1)
            out_p, tps_p, _ = _run_one(adapter, pids, 128, sc_plain, enable_lookup=False, mode="plain")
            out_k1, tps_k1, _ = _run_one(adapter, pids, 128, sc_auto, enable_lookup=False, mode="spec")
            out_n5, tps_n5, st_n5 = _run_one(adapter, pids, 128, sc_auto, enable_lookup=True, mode="spec")

            sc_sp = SamplingConfig(temperature=1.0, top_p=1.0, min_p=0.005, seed=42, spec_k=0)
            sc_sa = SamplingConfig(temperature=1.0, top_p=1.0, min_p=0.005, seed=42, spec_k=-1)
            out_sp, _, _ = _run_one(adapter, pids, 128, sc_sp, enable_lookup=False, mode="plain")
            out_sa, _, st_sa = _run_one(adapter, pids, 128, sc_sa, enable_lookup=True, mode="spec")

            row = {
                "prompt_class": pclass,
                "prompt": pname,
                "prompt_tokens": len(pids),
                "greedy_exact_vs_plain": (out_n5 == out_p) and (out_k1 == out_p),
                "sampled_exact_vs_plain": (out_sa == out_sp),
                "plain_tok_s": round(tps_p, 2),
                "mtp_k1_tok_s": round(tps_k1, 2),
                "n5_lookup_k1_tok_s": round(tps_n5, 2),
                "delta_vs_mtp_k1_pct": round((tps_n5 / max(tps_k1, 1e-6) - 1.0) * 100.0, 2),
                "n5_greedy_stats": st_n5,
                "n5_sampled_stats": st_sa,
                "passed": (out_n5 == out_p) and (out_k1 == out_p) and (out_sa == out_sp),
            }
            exact_rows.append(row)
            print(json.dumps(row), flush=True)

        # Aggregate tok/s per prompt class
        by_class: Dict[str, Dict[str, float]] = {}
        for cls in ("bench_8", "code_edit", "rag_quote", "json_tool"):
            c_rows = [r for r in exact_rows if r["prompt_class"] == cls]
            if not c_rows:
                continue
            mean_p = sum(r["plain_tok_s"] for r in c_rows) / len(c_rows)
            mean_k1 = sum(r["mtp_k1_tok_s"] for r in c_rows) / len(c_rows)
            mean_n5 = sum(r["n5_lookup_k1_tok_s"] for r in c_rows) / len(c_rows)
            by_class[cls] = {
                "n_prompts": len(c_rows),
                "plain_tok_s": round(mean_p, 2),
                "mtp_k1_tok_s": round(mean_k1, 2),
                "n5_lookup_k1_tok_s": round(mean_n5, 2),
                "delta_vs_mtp_k1_pct": round((mean_n5 / max(mean_k1, 1e-6) - 1.0) * 100.0, 2),
            }

        # Reviewer gate: no loss > 1% where lookup never hits (and on bench_8 aggregate)
        zero_hit_rows = [r for r in exact_rows if r["n5_greedy_stats"]["lookup_cycles"] == 0]
        zero_hit_no_loss = all(r["delta_vs_mtp_k1_pct"] >= -1.0 for r in zero_hit_rows)
        bench8_no_loss = by_class["bench_8"]["delta_vs_mtp_k1_pct"] >= -1.0
        code_lookup_active = any(
            r["n5_greedy_stats"]["lookup_cycles"] > 0 for r in exact_rows if r["prompt_class"] == "code_edit"
        )

        git_commit = subprocess.check_output(
            ["git", "-c", "safe.directory=*", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
        all_pass = all(r["passed"] for r in exact_rows) and zero_hit_no_loss and bench8_no_loss and code_lookup_active
        out_obj = {
            "git_commit": git_commit,
            "runtime_info": runtime_info,
            "per_class_tok_s": by_class,
            "zero_hit_no_loss_1pct": zero_hit_no_loss,
            "bench8_no_loss_1pct": bench8_no_loss,
            "code_edit_lookup_active": code_lookup_active,
            "all_pass": all_pass,
            "rows": exact_rows,
        }
        out_path = Path("/home/ttuser/work/nemochonk-n5/raw/n5_lookup_card_gate.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_obj, indent=2))
        print(f"N5 CARD GATE DONE all_pass={all_pass} per_class={json.dumps(by_class)} saved={out_path}", flush=True)
        assert all_pass
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
