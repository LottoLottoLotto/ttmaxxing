# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""N5 Card Gate: Host SuffixLookupDrafter + DraftDepthPolicy exactness & speedup on 4x Blackhole.

Verifies on default BFP8 build (TT_METAL_TRACE_ALLOC_TRACKING=1):
  1. Bit-identity vs plain M=1 (spec_k=0) on 13 prompts (8 bench + code_edit + rag_quote + json_tool
     + multiturn_quote + long_ctx_33k > 32K), 256 generated tokens:
     - Greedy (T=0.0): lookup+K=1 == K=1 == plain (100% identical tokens).
     - Position-keyed sampled (T=1.0, top_p=1.0, min_p=0.005, seed=42): lookup+K=1 == plain (100%).
  2. Like-for-like speed comparison with 3 alternating repeats (plain / K1 / lookup interleaved):
     - Reports median and [min, max] tok/s per prompt and per class.
     - Reports aggregate per-match-length (2, 3, 4, 5) acceptance and net ms/tok for break-even sizing.
     - Measures MTP cache hole-filling (`fill_mtp_holes=False` vs `True`) on MTP acceptance & net tok/s.
"""
from __future__ import annotations

import json
import statistics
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
    m4_capture_mode: str = "conditional",
    fill_mtp_holes: bool = False,
    mode: str = "spec",
) -> Tuple[List[int], Dict[str, float], Dict]:
    adapter.reset_slot(0)
    adapter._draft_policy.enable_lookup = bool(enable_lookup)
    adapter._m4_capture_mode = str(m4_capture_mode)
    adapter._fill_mtp_holes = bool(fill_mtp_holes)
    t_req0 = time.perf_counter()
    cur_tok, _meta = adapter.prefill_chunk(
        0, prompt_ids, 0, [], sampling, is_final=True, full_prompt_ids=prompt_ids
    )
    t_first = time.perf_counter()
    out = [cur_tok]
    cur_pos = len(prompt_ids)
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
    t_end = time.perf_counter()
    ttft_ms = (t_first - t_req0) * 1000.0
    dec_s = max(t_end - t_first, 1e-6)
    total_ms = (t_end - t_req0) * 1000.0
    tok_s = (len(out) - 1) / dec_s
    timings = {
        "tok_s": tok_s,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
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
        ))

        # Long-context row starting past 32K (> 32,768 tokens)
        filler_para = (
            "The distributed inference engine schedules prefill chunks and batched decode steps across four Blackhole "
            "chips connected in a two-link ring topology while maintaining strict per-tenant KV block isolation. "
        )
        long_text = (filler_para * 1350) + "\nNow summarize the main architectural guarantees mentioned above in one concise paragraph."
        long_ids = tok.format_chat([{"role": "user", "content": long_text}])
        if len(long_ids) <= 32768:
            # Pad deterministically to ~33,100 tokens
            pad_unit = tok.encode(filler_para)
            while len(long_ids) < 33100:
                long_ids = long_ids[:16] + pad_unit + long_ids[16:]
        prompt_specs.append(("long_ctx_33k", "long_ctx_gt32k", long_ids))

        n_gen = 256
        n_repeats = 3
        exact_rows = []
        agg_by_ngram: Dict[str, List[float]] = {}

        for pclass, pname, pids in prompt_specs:
            sc_plain = SamplingConfig(temperature=0.0, spec_k=0)
            sc_auto = SamplingConfig(temperature=0.0, spec_k=-1)
            arm_defs = [
                ("plain", sc_plain, False, "never", "plain"),
                ("mtp_k1", sc_auto, False, "never", "spec"),
                ("lookup_m2_only", sc_auto, True, "never", "spec"),
                ("lookup_m4_cond", sc_auto, True, "conditional", "spec"),
                ("lookup_m4_always", sc_auto, True, "always", "spec"),
            ]
            arm_timings: Dict[str, Dict[str, List[float]]] = {
                a[0]: {"tok_s": [], "ttft_ms": [], "total_ms": []} for a in arm_defs
            }
            arm_stats_last: Dict[str, Dict] = {}
            out_p_ref = None
            greedy_ok = True
            for _rep in range(n_repeats):
                for aname, asc, a_lk, a_m4, a_mode in arm_defs:
                    oa, ta, sa = _run_one(
                        adapter, pids, n_gen, asc,
                        enable_lookup=a_lk, m4_capture_mode=a_m4, mode=a_mode,
                    )
                    if out_p_ref is None and aname == "plain":
                        out_p_ref = oa
                    elif out_p_ref is not None and oa != out_p_ref:
                        greedy_ok = False
                    arm_timings[aname]["tok_s"].append(ta["tok_s"])
                    arm_timings[aname]["ttft_ms"].append(ta["ttft_ms"])
                    arm_timings[aname]["total_ms"].append(ta["total_ms"])
                    arm_stats_last[aname] = sa

            # Aggregate per-match-length stats from lookup_m4_always (exercises all 2..5 n-grams)
            for ng_s, ng_d in (arm_stats_last["lookup_m4_always"].get("lookup_by_ngram") or {}).items():
                acc_rec = agg_by_ngram.setdefault(ng_s, [0.0, 0.0, 0.0, 0.0])
                acc_rec[0] += float(ng_d["cycles"])
                acc_rec[1] += float(ng_d["drafted"])
                acc_rec[2] += float(ng_d["accepted"])
                acc_rec[3] += float(ng_d["total_ms"])

            # Sampled exactness (256 tokens, T=1.0, top_p=1.0, min_p=0.005, seed=42)
            sc_sp = SamplingConfig(temperature=1.0, top_p=1.0, min_p=0.005, seed=42, spec_k=0)
            sc_sa = SamplingConfig(temperature=1.0, top_p=1.0, min_p=0.005, seed=42, spec_k=-1)
            out_sp, _, _ = _run_one(adapter, pids, n_gen, sc_sp, enable_lookup=False, m4_capture_mode="never", mode="plain")
            out_sa_m2, _, _ = _run_one(adapter, pids, n_gen, sc_sa, enable_lookup=True, m4_capture_mode="never", mode="spec")
            out_sa, _, st_sa = _run_one(adapter, pids, n_gen, sc_sa, enable_lookup=True, m4_capture_mode="conditional", mode="spec")
            sampled_ok = (out_sa == out_sp) and (out_sa_m2 == out_sp)

            arms_summary = {
                aname: {
                    "tok_s": _med_rng(arm_timings[aname]["tok_s"]),
                    "ttft_ms": _med_rng(arm_timings[aname]["ttft_ms"]),
                    "total_ms": _med_rng(arm_timings[aname]["total_ms"]),
                }
                for aname, *_ in arm_defs
            }
            med_k1 = arms_summary["mtp_k1"]["tok_s"]["median"]
            med_cond = arms_summary["lookup_m4_cond"]["tok_s"]["median"]
            row = {
                "prompt_class": pclass,
                "prompt": pname,
                "prompt_tokens": len(pids),
                "n_gen": n_gen,
                "repeats": n_repeats,
                "greedy_exact_vs_plain": greedy_ok,
                "sampled_exact_vs_plain": sampled_ok,
                "arms": arms_summary,
                "delta_cond_vs_mtp_k1_pct": round((med_cond / max(med_k1, 1e-6) - 1.0) * 100.0, 2),
                "n5_cond_stats": arm_stats_last["lookup_m4_cond"],
                "n5_always_stats": arm_stats_last["lookup_m4_always"],
                "n5_m2_only_stats": arm_stats_last["lookup_m2_only"],
                "n5_sampled_stats": st_sa,
                "passed": greedy_ok and sampled_ok,
            }
            exact_rows.append(row)
            print(json.dumps({
                "class": pclass, "prompt": pname, "toks": len(pids),
                "exact": row["passed"],
                "k1_tps": arms_summary["mtp_k1"]["tok_s"]["median"],
                "m2_tps": arms_summary["lookup_m2_only"]["tok_s"]["median"],
                "cond_tps": arms_summary["lookup_m4_cond"]["tok_s"]["median"],
                "alw_tps": arms_summary["lookup_m4_always"]["tok_s"]["median"],
                "k1_tot_ms": arms_summary["mtp_k1"]["total_ms"]["median"],
                "m2_tot_ms": arms_summary["lookup_m2_only"]["total_ms"]["median"],
                "cond_tot_ms": arms_summary["lookup_m4_cond"]["total_ms"]["median"],
                "alw_tot_ms": arms_summary["lookup_m4_always"]["total_ms"]["median"],
            }), flush=True)

        # Item 2: Measure MTP cache hole-filling (`fill_mtp_holes=False` vs `True`) on 3 representative prompts
        hole_eval = []
        hole_targets = [x for x in prompt_specs if x[1] in ("bench_4_explain", "code_edit_scheduler", "rag_quote_spec")]
        sc_auto = SamplingConfig(temperature=0.0, spec_k=-1)
        for _cls, pname, pids in hole_targets:
            t_no, t_yes = [], []
            st_no, st_yes = {}, {}
            for _rep in range(3):
                _, t0, st_no = _run_one(adapter, pids, n_gen, sc_auto, enable_lookup=True, m4_capture_mode="always", fill_mtp_holes=False, mode="spec")
                _, t1, st_yes = _run_one(adapter, pids, n_gen, sc_auto, enable_lookup=True, m4_capture_mode="always", fill_mtp_holes=True, mode="spec")
                t_no.append(t0["tok_s"]); t_yes.append(t1["tok_s"])
            hole_eval.append({
                "prompt": pname,
                "no_fill_tok_s": _med_rng(t_no),
                "fill_holes_tok_s": _med_rng(t_yes),
                "no_fill_mtp_acc_rate": round(float(st_no.get("mtp_accept_rate", 0.0)), 4),
                "fill_holes_mtp_acc_rate": round(float(st_yes.get("mtp_accept_rate", 0.0)), 4),
                "delta_tok_s_pct": round((statistics.median(t_yes) / max(statistics.median(t_no), 1e-6) - 1.0) * 100.0, 2),
            })

        # Aggregate per-match-length breakdown (2, 3, 4, 5)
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

        # Aggregate per prompt class: tok/s, first_token_ms, total_request_ms across all 5 arms
        by_class: Dict[str, Dict] = {}
        arm_names = ("plain", "mtp_k1", "lookup_m2_only", "lookup_m4_cond", "lookup_m4_always")
        for cls in ("bench_8", "code_edit", "rag_quote", "json_tool", "multiturn_quote", "long_ctx_33k"):
            c_rows = [r for r in exact_rows if r["prompt_class"] == cls]
            if not c_rows:
                continue
            cls_arms = {}
            for an in arm_names:
                cls_arms[an] = {
                    "tok_s": round(sum(r["arms"][an]["tok_s"]["median"] for r in c_rows) / len(c_rows), 2),
                    "ttft_ms": round(sum(r["arms"][an]["ttft_ms"]["median"] for r in c_rows) / len(c_rows), 2),
                    "total_ms": round(sum(r["arms"][an]["total_ms"]["median"] for r in c_rows) / len(c_rows), 2),
                }
            by_class[cls] = {"n_prompts": len(c_rows), **cls_arms}

        zero_hit_rows = [r for r in exact_rows if r["n5_cond_stats"]["lookup_cycles"] == 0]
        zero_hit_no_loss = all(r["delta_cond_vs_mtp_k1_pct"] >= -1.0 for r in zero_hit_rows)
        bench8_no_loss = (
            (by_class["bench_8"]["lookup_m4_cond"]["tok_s"] / max(by_class["bench_8"]["mtp_k1"]["tok_s"], 1e-6) - 1.0) * 100.0
        ) >= -1.0
        code_lookup_active = any(
            r["n5_cond_stats"]["lookup_cycles"] > 0 for r in exact_rows if r["prompt_class"] == "code_edit"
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
            "lookup_by_ngram_summary": ngram_summary,
            "mtp_hole_fill_eval": hole_eval,
            "zero_hit_no_loss_1pct": zero_hit_no_loss,
            "bench8_no_loss_1pct": bench8_no_loss,
            "code_edit_lookup_active": code_lookup_active,
            "all_pass": all_pass,
            "rows": exact_rows,
        }
        out_path = Path(__file__).resolve().parents[2] / "raw" / "n5_lookup_card_gate.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_obj, indent=2))
        print(f"N5 CARD GATE DONE all_pass={all_pass} per_class={json.dumps(by_class)} saved={out_path}", flush=True)
        assert all_pass
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
