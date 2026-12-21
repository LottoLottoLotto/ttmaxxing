#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Point E (QB2 Audit Rank 2): Offline CPU evaluation of host-side n-gram / suffix-copy drafter.

Measures acceptance rate, hit rate, expected tok/cycle (feeding into our exact verify_M=4 path),
and CPU lookup latency across:
  1. Recorded multi-domain token streams from quant/eval_set_v2.json (100 prompts, 5 domains)
  2. Realistic code-editing task (editing ttmx/core/scheduler.py)
  3. Realistic RAG-style task (answering from docs/M3B_DESIGN.md)
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

ROOT = Path("/home/ttuser/work/nemochonk")


class SuffixNgramDrafter:
    """Fast O(1)-amortized host-side suffix-copy drafter (n_max=4 down to n_min=2, most-recent match)."""

    def __init__(self, n_min: int = 2, n_max: int = 4) -> None:
        self.n_min = n_min
        self.n_max = n_max
        self.hist: List[int] = []
        self.idx: Dict[Tuple[int, ...], int] = {}

    def ingest(self, toks: Sequence[int]) -> None:
        for t in toks:
            self.append(int(t))

    def append(self, tok: int) -> None:
        pos = len(self.hist)
        self.hist.append(tok)
        for n in range(self.n_min, self.n_max + 1):
            if pos >= n:
                key = tuple(self.hist[pos - n : pos])
                self.idx[key] = pos  # most-recent occurrence

    def draft(self, k: int = 3) -> List[int]:
        L = len(self.hist)
        for n in range(self.n_max, self.n_min - 1, -1):
            if L >= n:
                key = tuple(self.hist[L - n : L])
                hit = self.idx.get(key)
                if hit is not None and hit < L:
                    out = self.hist[hit : min(hit + k, L)]
                    if out:
                        return out
        return []


def eval_stream(prompt_ids: List[int], target_ids: List[int], k: int = 3) -> dict:
    d = SuffixNgramDrafter(n_min=2, n_max=4)
    d.ingest(prompt_ids)
    pos = 0
    cycles = 0
    draft_attempts = 0
    total_drafted = 0
    total_accepted = 0
    t0 = time.perf_counter()
    while pos < len(target_ids):
        cand = d.draft(k=k)
        cycles += 1
        if cand:
            draft_attempts += 1
            total_drafted += len(cand)
            acc = 0
            for j, tok in enumerate(cand):
                if pos + j < len(target_ids) and target_ids[pos + j] == tok:
                    acc += 1
                else:
                    break
            total_accepted += acc
            step_len = min(acc + 1, len(target_ids) - pos)
            d.ingest(target_ids[pos : pos + step_len])
            pos += step_len
        else:
            d.append(target_ids[pos])
            pos += 1
    dt_us = (time.perf_counter() - t0) * 1e6
    return {
        "tokens": len(target_ids),
        "cycles": cycles,
        "tok_per_cycle": round(len(target_ids) / max(1, cycles), 3),
        "draft_hit_rate": round(draft_attempts / max(1, cycles), 3),
        "mean_acc_when_hit": round(total_accepted / max(1, draft_attempts), 3),
        "us_per_cycle": round(dt_us / max(1, cycles), 2),
    }


def main() -> int:
    tok = FastTekkenV15("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json")
    v2 = json.loads((ROOT / "quant" / "eval_set_v2.json").read_text())
    by_cat: Dict[str, List[dict]] = defaultdict(list)

    for item in v2.get("prompts", v2 if isinstance(v2, list) else []):
        ids = item.get("token_ids") or item.get("ids") or []
        if len(ids) < 64:
            continue
        split = len(ids) // 2
        res = eval_stream(ids[:split], ids[split:], k=3)
        cat = item.get("category", "unknown")
        by_cat[cat].append(res)

    summary = {"by_v2_category": {}}
    for cat, rows in sorted(by_cat.items()):
        tot_tok = sum(r["tokens"] for r in rows)
        tot_cyc = sum(r["cycles"] for r in rows)
        summary["by_v2_category"][cat] = {
            "n_prompts": len(rows),
            "tokens": tot_tok,
            "tok_per_cycle": round(tot_tok / max(1, tot_cyc), 3),
            "mean_draft_hit_rate": round(sum(r["draft_hit_rate"] for r in rows) / len(rows), 3),
            "mean_us_per_cycle": round(sum(r["us_per_cycle"] for r in rows) / len(rows), 2),
        }

    # Realistic code-editing task: prompt = ttmx/core/scheduler.py, target = same file with 1 function edited
    sched_src = (ROOT / "ttmx" / "core" / "scheduler.py").read_text()
    sched_edited = sched_src.replace("decode_steps_per_prefill_chunk: int = 128", "decode_steps_per_prefill_chunk: int = 8")
    sched_edited = sched_edited.replace("chunk_align_concurrent: int = 512", "chunk_align_concurrent: int = 256")
    p_code = tok.encode_text(f"Refactor scheduler.py:\n```python\n{sched_src}\n```\nOutput the updated file:")
    t_code = tok.encode_text(f"```python\n{sched_edited}\n```")
    summary["code_editing_real"] = eval_stream(p_code, t_code, k=3)

    # Realistic RAG-style task: prompt = docs/M3B_DESIGN.md, target = structured summary quoting key terms
    rag_src = (ROOT / "docs" / "M3B_DESIGN.md").read_text()
    rag_ans = (
        "Summary of M3b Design:\n"
        "1. M3b-1 Allocation-Free Prefill Under Live Traces (Option (a)): uses a prepared chunk-size ladder "
        "(C in {64, 128, 256, 512}) and a pre-allocated persistent prefill scratch pool (PrefillScratchSet(C_max=512)) "
        "so TraceAllocationAuditor verifies 0 DRAM/L1 delta under TT_METAL_TRACE_ALLOC_TRACKING=1.\n"
        "2. M3b-2 Batched 1-Launch Paged-DSA Attention Kernel: replaces the 25.40 ms serial per-lane loop at B=8 "
        "with either stock batched paged_scaled_dot_product_attention_decode or a custom 32-core per-(lane,head) kernel.\n"
        "3. M3b-3 8-Slot Server Lone-Request Parity: enables adaptive MTP (K=1..3) when active==1."
    )
    summary["rag_style_real"] = eval_stream(tok.encode_text(rag_src + "\nSummarize M3b:"), tok.encode_text(rag_ans), k=3)

    out_path = ROOT / "raw" / "e_cpu_ngram_drafter_eval.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
