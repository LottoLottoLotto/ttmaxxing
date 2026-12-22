# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""N5 Card Gate (Rev 2): Host SuffixLookupDrafter (min_match=4, M=4 only) exactness & speedup.

Verifies on default BFP8 build (TT_METAL_TRACE_ALLOC_TRACKING=1):
  1. Bit-identity vs plain M=1 (spec_k=0) on 14 prompts:
     - 8 bench prompts (256 tokens)
     - 2 code_edit prompts on different files (scheduler.py, kv_pool.py; up to 2,048 tok or EOS)
     - rag_quote, json_tool, multiturn_quote (up to 2,048 tok or EOS)
     - long_ctx_gt32k (> 32,768 tokens; 256 tokens)
     - Greedy (T=0.0): lookup_len100 == lookup_on_first_hit == mtp_k1 == plain (100% identical).
     - Sampled (T=1.0, top_p=1.0, min_p=0.005, seed=42): lookup == plain (100% identical).
  2. Like-for-like speed comparison (3 alternating repeats: plain / mtp_k1 / lookup_len100 /
     lookup_on_first_hit):
     - Reports per prompt class: overall tok/s, thinking tok/s, answer tok/s, TTFT, total ms,
       and max_gap_ms (measuring the one-time hitch of on_first_hit vs len100).
     - Reports per-match-length (4, 5) acceptance & net ms/tok.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ttmx.core.interfaces import SamplingConfig, StepCmd
from ttmx.models.nemochonk.adapter import EOS_ID, NemoChonkAdapter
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


def _find_think_end_id(tok: NemoChonkTokenizer) -> Optional[int]:
    """Detect the `</think>` token ID if present in tokenizer vocabulary."""
    for probe in ("</think>", "[/THINK]"):
        try:
            ids = tok.tok.encode(probe, bos=False, eos=False)
            if len(ids) == 1:
                return int(ids[0])
        except Exception:
            pass
    return None


def _run_one(
    adapter: NemoChonkAdapter,
    prompt_ids: List[int],
    max_tokens: int,
    sampling: SamplingConfig,
    *,
    enable_lookup: bool,
    m4_capture_mode: str = "len100",
    mode: str = "spec",
    stop_on_eos: bool = False,
    think_end_id: Optional[int] = None,
) -> Tuple[List[int], Dict[str, float], Dict]:
    adapter.reset_slot(0)
    adapter._draft_policy.enable_lookup = bool(enable_lookup)
    adapter._m4_capture_mode = str(m4_capture_mode)
    t_req0 = time.perf_counter()
    cur_tok, _meta = adapter.prefill_chunk(
        0, prompt_ids, 0, [], sampling, is_final=True, full_prompt_ids=prompt_ids
    )
    t_first = time.perf_counter()
    out = [cur_tok]
    cur_pos = len(prompt_ids)
    t_prev = t_first
    max_gap_ms = 0.0
    t_think_end: Optional[float] = None
    think_tokens = 0
    in_think = think_end_id is not None

    while len(out) < max_tokens:
        if stop_on_eos and cur_tok == EOS_ID:
            break
        cmd = StepCmd(
            slot_ids=(0,),
            token_ids=(cur_tok,),
            logical_pos=(cur_pos,),
            block_tables=((),),
            sampling=(sampling,),
            mode=mode,
        )
        res = adapter.decode_step(cmd)
        t_now = time.perf_counter()
        gap_ms = (t_now - t_prev) * 1000.0
        if gap_ms > max_gap_ms:
            max_gap_ms = gap_ms
        t_prev = t_now

        emitted = res.emitted_tokens[0]
        hit_eos = False
        for t in emitted:
            if len(out) < max_tokens:
                out.append(t)
                if in_think:
                    think_tokens += 1
                    if t == think_end_id:
                        in_think = False
                        t_think_end = t_now
                if stop_on_eos and t == EOS_ID:
                    hit_eos = True
                    break
        cur_tok = out[-1]
        cur_pos += len(emitted)
        if hit_eos:
            break

    t_end = time.perf_counter()
    ttft_ms = (t_first - t_req0) * 1000.0
    dec_s = max(t_end - t_first, 1e-6)
    total_ms = (t_end - t_req0) * 1000.0
    tok_s = max(len(out) - 1, 0) / dec_s

    if t_think_end is not None and think_tokens > 0:
        think_s = max(t_think_end - t_first, 1e-6)
        ans_toks = max((len(out) - 1) - think_tokens, 0)
        ans_s = max(t_end - t_think_end, 1e-6)
        thinking_tok_s = think_tokens / think_s
        answer_tok_s = (ans_toks / ans_s) if ans_toks > 0 else 0.0
    else:
        ans_toks = 0
        thinking_tok_s = tok_s
        answer_tok_s = 0.0

    timings = {
        "tok_s": tok_s,
        "thinking_tok_s": thinking_tok_s,
        "answer_tok_s": answer_tok_s,
        "think_tokens": float(think_tokens),
        "answer_tokens": float(ans_toks),
        "total_tokens": float(len(out)),
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "max_gap_ms": max_gap_ms,
    }
    return out, timings, adapter.slot_draft_stats(0)


def _med_rng(vals: List[float]) -> Dict[str, float]:
    return {
        "median": round(float(statistics.median(vals)), 2),
        "min": round(float(min(vals)), 2),
        "max": round(float(max(vals)), 2),
    }


def main() -> None:
    tok = NemoChonkTokenizer(MODEL_DIR)
    think_end_id = _find_think_end_id(tok)
    adapter = NemoChonkAdapter(
        model_dir=MODEL_DIR,
        stock_cache=STOCK_CACHE,
        k1_cache=K1_CACHE,
        max_seq_len=40960,
        precision="bfp8",
        warmup=True,
        max_slots=1,
    )
    try:
        runtime_info = adapter.loaded_runtime_info()
        assert runtime_info["precision"] == "bfp8", f"Expected bfp8, got {runtime_info}"

        core_dir = Path(__file__).resolve().parents[1] / "core"
        sched_excerpt = (core_dir / "scheduler.py").read_text(encoding="utf-8")[:2400]
        kvpool_excerpt = (core_dir / "kv_pool.py").read_text(encoding="utf-8")[:2400]

        # (class, name, prompt_ids, max_gen_tokens, stop_on_eos)
        prompt_specs: List[Tuple[str, str, List[int], int, bool]] = []
        for pname, ptext in BENCH_8_PROMPTS:
            prompt_specs.append(("bench_8", pname, tok.format_chat([{"role": "user", "content": ptext}]), 256, False))

        prompt_specs.append((
            "code_edit",
            "code_edit_scheduler",
            tok.format_chat([{
                "role": "user",
                "content": (
                    "Refactor this Python code by adding a one-line docstring to each function while keeping "
                    "every line of logic verbatim:\n```python\n" + sched_excerpt + "\n```"
                ),
            }]),
            2048,
            True,
        ))
        prompt_specs.append((
            "code_edit",
            "code_edit_kv_pool",
            tok.format_chat([{
                "role": "user",
                "content": (
                    "Add type-checking comments to each method of this Python module while keeping "
                    "every line of implementation code verbatim:\n```python\n" + kvpool_excerpt + "\n```"
                ),
            }]),
            2048,
            True,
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
            2048,
            True,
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
            2048,
            True,
        ))
        prompt_specs.append((
            "multiturn_quote",
            "multiturn_chat_quote",
            tok.format_chat([
                {
                    "role": "user",
                    "content": (
                        "Remember these three deployment rules for our inference cluster: "
                        "(1) Always enable TT_METAL_TRACE_ALLOC_TRACKING=1 on candidate builds to catch live-trace allocations. "
                        "(2) Never use pkill -f with a substring that matches the calling wrapper command. "
                        "(3) Every merge to master requires ttmx premerge PASS with all artifacts matching HEAD."
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Understood. I have recorded all three deployment rules for the cluster.",
                },
                {
                    "role": "user",
                    "content": "Repeat all three deployment rules verbatim as a numbered checklist, and add a short rationale under each.",
                },
            ]),
            2048,
            True,
        ))

        # Long-context row starting past 32K (> 32,768 tokens, < 36,864 tokens)
        filler_para = (
            "The distributed inference engine schedules prefill chunks and batched decode steps across four Blackhole "
            "chips connected in a two-link ring topology while maintaining strict per-tenant KV block isolation. "
        )
        suffix_q = "\nNow summarize the main architectural guarantees mentioned above in one concise paragraph."
        long_text = (filler_para * 950) + suffix_q
        long_ids = tok.format_chat([{"role": "user", "content": long_text}])
        assert 32768 < len(long_ids) < 36864, f"Unexpected long_ctx length: {len(long_ids)}"
        prompt_specs.append(("long_ctx_33k", "long_ctx_gt32k", long_ids, 256, False))

        n_repeats = 3
        exact_rows = []
        agg_by_ngram: Dict[str, List[float]] = {}
        arm_names = ("plain", "mtp_k1", "lookup_len100", "lookup_on_first_hit")

        for pclass, pname, pids, n_gen, stop_eos in prompt_specs:
            sc_plain = SamplingConfig(temperature=0.0, spec_k=0)
            sc_auto = SamplingConfig(temperature=0.0, spec_k=-1)
            arm_defs = [
                ("plain", sc_plain, False, "len100", "plain"),
                ("mtp_k1", sc_auto, False, "len100", "spec"),
                ("lookup_len100", sc_auto, True, "len100", "spec"),
                ("lookup_on_first_hit", sc_auto, True, "on_first_hit", "spec"),
            ]
            metrics = ("tok_s", "thinking_tok_s", "answer_tok_s", "ttft_ms", "total_ms", "max_gap_ms")
            arm_timings: Dict[str, Dict[str, List[float]]] = {
                a[0]: {m: [] for m in metrics} for a in arm_defs
            }
            arm_stats_last: Dict[str, Dict] = {}
            out_p_ref = None
            greedy_ok = True
            gen_len_actual = 0
            think_tok_actual = 0
            ans_tok_actual = 0
            for _rep in range(n_repeats):
                for aname, asc, a_lk, a_m4, a_mode in arm_defs:
                    oa, ta, sa = _run_one(
                        adapter, pids, n_gen, asc,
                        enable_lookup=a_lk, m4_capture_mode=a_m4, mode=a_mode,
                        stop_on_eos=stop_eos, think_end_id=think_end_id,
                    )
                    if out_p_ref is None and aname == "plain":
                        out_p_ref = oa
                        gen_len_actual = len(oa)
                        think_tok_actual = int(ta["think_tokens"])
                        ans_tok_actual = int(ta["answer_tokens"])
                    elif out_p_ref is not None and oa != out_p_ref:
                        greedy_ok = False
                    for m in metrics:
                        arm_timings[aname][m].append(ta[m])
                    arm_stats_last[aname] = sa

            # Aggregate per-match-length stats from lookup_on_first_hit (exercises >=4 on all prompts)
            for ng_s, ng_d in (arm_stats_last["lookup_on_first_hit"].get("lookup_by_ngram") or {}).items():
                acc_rec = agg_by_ngram.setdefault(ng_s, [0.0, 0.0, 0.0, 0.0])
                acc_rec[0] += float(ng_d["cycles"])
                acc_rec[1] += float(ng_d["drafted"])
                acc_rec[2] += float(ng_d["accepted"])
                acc_rec[3] += float(ng_d["total_ms"])

            # Sampled exactness (256 tokens, T=1.0, top_p=1.0, min_p=0.005, seed=42)
            sc_sp = SamplingConfig(temperature=1.0, top_p=1.0, min_p=0.005, seed=42, spec_k=0)
            sc_sa = SamplingConfig(temperature=1.0, top_p=1.0, min_p=0.005, seed=42, spec_k=-1)
            out_sp, _, _ = _run_one(adapter, pids, 256, sc_sp, enable_lookup=False, m4_capture_mode="len100", mode="plain")
            out_sa1, _, _ = _run_one(adapter, pids, 256, sc_sa, enable_lookup=True, m4_capture_mode="len100", mode="spec")
            out_sa2, _, st_sa = _run_one(adapter, pids, 256, sc_sa, enable_lookup=True, m4_capture_mode="on_first_hit", mode="spec")
            sampled_ok = (out_sa1 == out_sp) and (out_sa2 == out_sp)

            arms_summary = {
                aname: {m: _med_rng(arm_timings[aname][m]) for m in metrics}
                for aname, *_ in arm_defs
            }
            med_k1 = arms_summary["mtp_k1"]["tok_s"]["median"]
            med_l100 = arms_summary["lookup_len100"]["tok_s"]["median"]
            med_ofh = arms_summary["lookup_on_first_hit"]["tok_s"]["median"]
            row = {
                "prompt_class": pclass,
                "prompt": pname,
                "prompt_tokens": len(pids),
                "max_gen": n_gen,
                "actual_gen_tokens": gen_len_actual,
                "think_tokens": think_tok_actual,
                "answer_tokens": ans_tok_actual,
                "repeats": n_repeats,
                "greedy_exact_vs_plain": greedy_ok,
                "sampled_exact_vs_plain": sampled_ok,
                "arms": arms_summary,
                "delta_len100_vs_mtp_k1_pct": round((med_l100 / max(med_k1, 1e-6) - 1.0) * 100.0, 2),
                "delta_on_first_hit_vs_mtp_k1_pct": round((med_ofh / max(med_k1, 1e-6) - 1.0) * 100.0, 2),
                "n5_len100_stats": arm_stats_last["lookup_len100"],
                "n5_on_first_hit_stats": arm_stats_last["lookup_on_first_hit"],
                "n5_sampled_stats": st_sa,
                "passed": greedy_ok and sampled_ok,
            }
            exact_rows.append(row)
            print(json.dumps({
                "class": pclass, "prompt": pname, "ptoks": len(pids),
                "gen": gen_len_actual, "think": think_tok_actual, "ans": ans_tok_actual,
                "exact": row["passed"],
                "k1_tps": med_k1, "l100_tps": med_l100, "ofh_tps": med_ofh,
                "k1_ans": arms_summary["mtp_k1"]["answer_tok_s"]["median"],
                "l100_ans": arms_summary["lookup_len100"]["answer_tok_s"]["median"],
                "ofh_ans": arms_summary["lookup_on_first_hit"]["answer_tok_s"]["median"],
                "ofh_gap_ms": arms_summary["lookup_on_first_hit"]["max_gap_ms"]["median"],
            }), flush=True)

        # Aggregate per-match-length breakdown (4, 5)
        ngram_summary = {}
        for ng_s in sorted(agg_by_ngram.keys(), key=int):
            cyc, dr, acc, tot_ms = agg_by_ngram[ng_s]
            committed = cyc + acc
            ngram_summary[ng_s] = {
                "cycles": int(cyc),
                "drafted": int(dr),
                "accepted": int(acc),
                "accept_rate": round(acc / dr, 4) if dr else 0.0,
                "mean_accepted_per_cycle": round(acc / cyc, 4) if cyc else 0.0,
                "net_ms_per_tok": round(tot_ms / committed, 3) if committed else 0.0,
            }

        by_class: Dict[str, Dict] = {}
        for cls in ("bench_8", "code_edit", "rag_quote", "json_tool", "multiturn_quote", "long_ctx_33k"):
            c_rows = [r for r in exact_rows if r["prompt_class"] == cls]
            if not c_rows:
                continue
            cls_arms = {}
            for an in arm_names:
                cls_arms[an] = {
                    "tok_s": round(sum(r["arms"][an]["tok_s"]["median"] for r in c_rows) / len(c_rows), 2),
                    "thinking_tok_s": round(sum(r["arms"][an]["thinking_tok_s"]["median"] for r in c_rows) / len(c_rows), 2),
                    "answer_tok_s": round(sum(r["arms"][an]["answer_tok_s"]["median"] for r in c_rows) / len(c_rows), 2),
                    "ttft_ms": round(sum(r["arms"][an]["ttft_ms"]["median"] for r in c_rows) / len(c_rows), 2),
                    "total_ms": round(sum(r["arms"][an]["total_ms"]["median"] for r in c_rows) / len(c_rows), 2),
                    "max_gap_ms": round(max(r["arms"][an]["max_gap_ms"]["median"] for r in c_rows), 2),
                }
            by_class[cls] = {"n_prompts": len(c_rows), **cls_arms}

        bench8_no_loss = (
            (by_class["bench_8"]["lookup_len100"]["tok_s"] / max(by_class["bench_8"]["mtp_k1"]["tok_s"], 1e-6) - 1.0) * 100.0
        ) >= -1.0
        code_lookup_active = any(
            r["n5_len100_stats"]["lookup_cycles"] > 0 for r in exact_rows if r["prompt_class"] == "code_edit"
        )

        git_commit = subprocess.check_output(
            ["git", "-c", "safe.directory=*", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
        all_pass = all(r["passed"] for r in exact_rows) and bench8_no_loss and code_lookup_active
        out_obj = {
            "git_commit": git_commit,
            "runtime_info": runtime_info,
            "think_end_id": think_end_id,
            "per_class": by_class,
            "lookup_by_ngram_summary": ngram_summary,
            "bench8_no_loss_1pct": bench8_no_loss,
            "code_edit_lookup_active": code_lookup_active,
            "all_pass": all_pass,
            "rows": exact_rows,
        }
        out_path = Path(__file__).resolve().parents[2] / "raw" / "n5_lookup_card_gate.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_obj, indent=2))
        print(f"N5 CARD GATE DONE all_pass={all_pass} saved={out_path}", flush=True)
        assert all_pass
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
