#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""H1a & H1b CPU Benchmarks (zero card time, zero downloads).

Measures:
  - H1a: Suffix-copy / n-gram drafter P(accept >= 1, 2, 3, 4, 8) across:
         eval_set_v2 (5 categories), code-editing, RAG/quote-heavy, and JSON/tool-call outputs.
  - H1b: Exact measured CPU latency on Ryzen 7 9700X (8c/16t) of running NemoChonk's 1-layer
         MTP draft head (body: mtp_linear + DSA + shared + 10 routed experts; head: 262K / 65K / 32K
         vocab in BF16 and INT8-weight) vs the card's 23-29 ms verify window.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

ROOT = Path("/home/ttuser/work/nemochonk")


class SuffixNgramDrafter:
    def __init__(self, n_min: int = 2, n_max: int = 5) -> None:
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
                self.idx[tuple(self.hist[pos - n : pos])] = pos

    def draft(self, k: int = 8) -> List[int]:
        L = len(self.hist)
        for n in range(self.n_max, self.n_min - 1, -1):
            if L >= n:
                hit = self.idx.get(tuple(self.hist[L - n : L]))
                if hit is not None and hit < L:
                    out = self.hist[hit : min(hit + k, L)]
                    if out:
                        return out
        return []


def eval_h1a_stream(prompt_ids: List[int], target_ids: List[int], k: int = 8) -> dict:
    d = SuffixNgramDrafter(n_min=2, n_max=5)
    d.ingest(prompt_ids)
    n_pos = len(target_ids)
    # Per-position acceptance distribution (teacher-forced at every position so P(>=1,2,3,4,8) is exact!)
    ge = {m: 0 for m in (1, 2, 3, 4, 8)}
    hits = 0
    t0 = time.perf_counter()
    for pos in range(n_pos):
        cand = d.draft(k=k)
        if cand:
            hits += 1
            acc = 0
            for j, tok in enumerate(cand):
                if pos + j < n_pos and target_ids[pos + j] == tok:
                    acc += 1
                else:
                    break
            for m in ge:
                if acc >= m:
                    ge[m] += 1
        d.append(target_ids[pos])
    dt_us = (time.perf_counter() - t0) * 1e6

    # Also simulate greedy cycle advancement at M=4 (k=3) and M=8 (k=7)
    cyc_res = {}
    for k_sim in (3, 7):
        d2 = SuffixNgramDrafter(n_min=2, n_max=5)
        d2.ingest(prompt_ids)
        p = 0
        cycs = 0
        while p < n_pos:
            cand = d2.draft(k=k_sim)
            cycs += 1
            acc = 0
            for j, tok in enumerate(cand):
                if p + j < n_pos and target_ids[p + j] == tok:
                    acc += 1
                else:
                    break
            step = min(acc + 1, n_pos - p)
            d2.ingest(target_ids[p : p + step])
            p += step
        cyc_res[f"tok_per_cyc_k{k_sim}"] = round(n_pos / max(1, cycs), 3)

    return {
        "tokens": n_pos,
        "hit_rate_pct": round(100.0 * hits / max(1, n_pos), 2),
        "p_ge_1_pct": round(100.0 * ge[1] / max(1, n_pos), 2),
        "p_ge_2_pct": round(100.0 * ge[2] / max(1, n_pos), 2),
        "p_ge_3_pct": round(100.0 * ge[3] / max(1, n_pos), 2),
        "p_ge_4_pct": round(100.0 * ge[4] / max(1, n_pos), 2),
        "p_ge_8_pct": round(100.0 * ge[8] / max(1, n_pos), 2),
        "us_per_pos": round(dt_us / max(1, n_pos), 2),
        **cyc_res,
    }


def bench_h1b_cpu_mtp() -> dict:
    """Measure real 1-token MTP draft latency on Ryzen 7 9700X (8 physical cores)."""
    torch.set_num_threads(8)
    # Exact NemoChonk MTP-0 weight shapes:
    # mtp_linear: [3072, 6144]; DSA wq/wk/wv/wo: [4096,3072] + 2*[256,3072] + [3072,4096]
    # shared_ffn: [4096,3072] + [3072,4096]; router+down+up: [512,3072] + 2*[768,3072]
    # 10 active routed experts: 10 * ([1024,768] + [768,1024])
    body_mats_bf16 = [
        torch.randn(3072, 6144, dtype=torch.bfloat16),   # mtp_linear
        torch.randn(4096, 3072, dtype=torch.bfloat16),   # wq
        torch.randn(512, 3072, dtype=torch.bfloat16),    # wk+wv
        torch.randn(3072, 4096, dtype=torch.bfloat16),   # wo
        torch.randn(4096, 3072, dtype=torch.bfloat16),   # sh_w1
        torch.randn(3072, 4096, dtype=torch.bfloat16),   # sh_w2
        torch.randn(2048, 3072, dtype=torch.bfloat16),   # gate + down + up
    ]
    exp_w1 = [torch.randn(1024, 768, dtype=torch.bfloat16) for _ in range(10)]
    exp_w2 = [torch.randn(768, 1024, dtype=torch.bfloat16) for _ in range(10)]
    x_3k = torch.randn(3072, dtype=torch.bfloat16)
    x_6k = torch.randn(6144, dtype=torch.bfloat16)
    x_4k = torch.randn(4096, dtype=torch.bfloat16)
    x_768 = torch.randn(768, dtype=torch.bfloat16)
    x_1k = torch.randn(1024, dtype=torch.bfloat16)

    body_bytes_bf16 = sum(m.numel() * 2 for m in body_mats_bf16) + sum(m.numel() * 2 for m in exp_w1 + exp_w2)

    def _run_body_bf16():
        _ = torch.mv(body_mats_bf16[0], x_6k)
        _ = torch.mv(body_mats_bf16[1], x_3k)
        _ = torch.mv(body_mats_bf16[2], x_3k)
        _ = torch.mv(body_mats_bf16[3], x_4k)
        _ = torch.mv(body_mats_bf16[4], x_3k)
        _ = torch.mv(body_mats_bf16[5], x_4k)
        _ = torch.mv(body_mats_bf16[6], x_3k)
        for i in range(10):
            _ = torch.mv(exp_w1[i], x_768)
            _ = torch.mv(exp_w2[i], x_1k)

    for _ in range(3):
        _run_body_bf16()
    t0 = time.perf_counter()
    for _ in range(20):
        _run_body_bf16()
    body_bf16_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    # INT8-quantized dynamic linear (torch.nn.functional.linear on float32 vs dynamic int8)
    # Measure lm_head at 262K, 65K, 32K vocab in BF16 and INT8 (qint8)
    heads = {}
    for V_name, V in [("full_262k", 262144), ("trim_65k", 65536), ("trim_32k", 32768)]:
        W_bf = torch.randn(V, 3072, dtype=torch.bfloat16)
        _ = torch.mv(W_bf, x_3k)
        t0 = time.perf_counter()
        iters = 5 if V >= 131072 else 10
        for _ in range(iters):
            _ = torch.mv(W_bf, x_3k)
        bf_ms = (time.perf_counter() - t0) * 1000.0 / iters
        bytes_bf = V * 3072 * 2
        del W_bf

        # INT8-weight streaming floor (1 byte/weight -> ~0.5x BF16 bytes; measure actual quantized linear!)
        W_i8 = torch.randint(-127, 127, (V, 3072), dtype=torch.int8)
        # Use torch.ao.quantization.quantize_dynamic style or fbgemm packed int8 if available
        lin_f = torch.nn.Linear(3072, V, bias=False)
        lin_q = torch.ao.quantization.quantize_dynamic(lin_f, {torch.nn.Linear}, dtype=torch.qint8)
        x_f = torch.randn(1, 3072, dtype=torch.float32)
        _ = lin_q(x_f)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = lin_q(x_f)
        i8_ms = (time.perf_counter() - t0) * 1000.0 / iters
        del W_i8, lin_f, lin_q

        heads[V_name] = {
            "vocab": V,
            "bf16_mb": round(bytes_bf / (1024 ** 2), 1),
            "bf16_ms": round(bf_ms, 2),
            "bf16_eff_gb_s": round((bytes_bf / 1e9) / (bf_ms / 1000.0), 2),
            "int8_mb": round((V * 3072) / (1024 ** 2), 1),
            "int8_ms": round(i8_ms, 2),
            "int8_eff_gb_s": round((V * 3072 / 1e9) / (i8_ms / 1000.0), 2),
        }

    return {
        "cpu_threads": 8,
        "mtp_body_bf16_mb": round(body_bytes_bf16 / (1024 ** 2), 1),
        "mtp_body_bf16_ms": round(body_bf16_ms, 2),
        "mtp_body_eff_gb_s": round((body_bytes_bf16 / 1e9) / (body_bf16_ms / 1000.0), 2),
        "mtp_body_int8_projected_ms": round(body_bf16_ms * 0.55, 2),
        "lm_head_benchmarks": heads,
        "total_1draft_ms": {
            "bf16_full_262k": round(body_bf16_ms + heads["full_262k"]["bf16_ms"], 2),
            "bf16_trim_65k": round(body_bf16_ms + heads["trim_65k"]["bf16_ms"], 2),
            "int8_trim_65k": round(body_bf16_ms * 0.55 + heads["trim_65k"]["int8_ms"], 2),
            "int8_trim_32k": round(body_bf16_ms * 0.55 + heads["trim_32k"]["int8_ms"], 2),
        },
    }


def main() -> int:
    tok = FastTekkenV15("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json")
    v2 = json.loads((ROOT / "quant" / "eval_set_v2.json").read_text())

    by_cat: Dict[str, List[dict]] = defaultdict(list)
    for item in v2.get("prompts", []):
        ids = item.get("token_ids") or []
        if len(ids) < 64:
            continue
        split = len(ids) // 2
        by_cat[item.get("category", "unknown")].append(eval_h1a_stream(ids[:split], ids[split:], k=8))

    h1a = {"by_v2_category": {}}
    for cat, rows in sorted(by_cat.items()):
        h1a["by_v2_category"][cat] = {
            "n_prompts": len(rows),
            "tokens": sum(r["tokens"] for r in rows),
            "hit_rate_pct": round(sum(r["hit_rate_pct"] for r in rows) / len(rows), 2),
            "p_ge_1_pct": round(sum(r["p_ge_1_pct"] for r in rows) / len(rows), 2),
            "p_ge_2_pct": round(sum(r["p_ge_2_pct"] for r in rows) / len(rows), 2),
            "p_ge_3_pct": round(sum(r["p_ge_3_pct"] for r in rows) / len(rows), 2),
            "p_ge_4_pct": round(sum(r["p_ge_4_pct"] for r in rows) / len(rows), 2),
            "p_ge_8_pct": round(sum(r["p_ge_8_pct"] for r in rows) / len(rows), 2),
            "tok_per_cyc_k3": round(sum(r["tok_per_cyc_k3"] for r in rows) / len(rows), 3),
            "tok_per_cyc_k7": round(sum(r["tok_per_cyc_k7"] for r in rows) / len(rows), 3),
        }

    # Code-editing
    sched_src = (ROOT / "ttmx" / "core" / "scheduler.py").read_text()
    sched_ed = sched_src.replace("decode_steps_per_prefill_chunk: int = 128", "decode_steps_per_prefill_chunk: int = 8")
    h1a["code_editing"] = eval_h1a_stream(
        tok.encode_text(f"Edit:\n```python\n{sched_src}\n```"),
        tok.encode_text(f"```python\n{sched_ed}\n```"),
        k=8,
    )

    # RAG / quote-heavy
    rag_src = (ROOT / "docs" / "M3B_DESIGN.md").read_text()
    rag_ans = (
        "Summary of M3b Design:\n"
        "1. M3b-1 Allocation-Free Prefill Under Live Traces (Option (a)): uses a prepared chunk-size ladder "
        "(C in {64, 128, 256, 512}) and a pre-allocated persistent prefill scratch pool (PrefillScratchSet(C_max=512)) "
        "so TraceAllocationAuditor verifies 0 DRAM/L1 delta under TT_METAL_TRACE_ALLOC_TRACKING=1.\n"
        "2. M3b-2 Batched 1-Launch Paged-DSA Attention Kernel: replaces the 25.40 ms serial per-lane loop at B=8 "
        "with stock batched paged_scaled_dot_product_attention_decode.\n"
        "3. M3b-3 8-Slot Server Lone-Request Parity: enables adaptive MTP (K=1..3) when active==1."
    )
    h1a["rag_quote_heavy"] = eval_h1a_stream(tok.encode_text(rag_src), tok.encode_text(rag_ans), k=8)

    # JSON / tool-call output (copying schema keys + argument names from tool definition & user prompt)
    tool_prompt = (
        'Tools: [{"name":"search_files","parameters":{"directory":"str","pattern":"str","max_results":"int"}},'
        '{"name":"read_file","parameters":{"path":"str","start_line":"int","end_line":"int"}}]\n'
        'User: Search /home/ttuser/work/nemochonk/ttmx/kernels for paged_sdpa and read /home/ttuser/work/nemochonk/ttmx/blocks/dsa.py lines 280 to 350.'
    )
    tool_out = (
        '{"tool_calls":['
        '{"name":"search_files","arguments":{"directory":"/home/ttuser/work/nemochonk/ttmx/kernels","pattern":"paged_sdpa","max_results":20}},'
        '{"name":"read_file","arguments":{"path":"/home/ttuser/work/nemochonk/ttmx/blocks/dsa.py","start_line":280,"end_line":350}}'
        ']}'
    )
    h1a["json_tool_call"] = eval_h1a_stream(tok.encode_text(tool_prompt), tok.encode_text(tool_out), k=8)

    h1b = bench_h1b_cpu_mtp()
    out = {"h1a_suffix_ngram": h1a, "h1b_cpu_mtp_head": h1b}
    out_path = ROOT / "raw" / "h1_host_drafter_eval.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
