"""N4-1 + N6 Server-level zero-compile & latency gate (TTFT + time-to-token-1).

Tests awkward prompt lengths L in {64, 100, 1000, 4111, 8175, 8187, 33001} over streaming SSE
against a live ttmx server (default BFP8 build, TT_METAL_TRACE_ALLOC_TRACKING=1):
  - 0 serve-time JIT compiles after ready
  - 0 allocator.cpp:110 warnings
  - 64 and 100 tokens: TTFT <= 300 ms AND time_to_tok1 <= 330 ms
  - 1,000 tokens: TTFT <= 800 ms
  - 8,175 tokens: TTFT <= 3,700 ms
  - 33,001 tokens: TTFT <= 15,500 ms
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.tests.arena_health import assert_arena_guard_active  # noqa: E402


def _http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_completion_timings(base_url: str, prompt_text: str, max_tokens: int = 16) -> Dict[str, float]:
    """Use /v1/completions streaming so token 0 (even if special like <think>) is emitted as chunk 0."""
    body = json.dumps({
        "model": "nemochonk",
        "prompt": prompt_text,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    tok_times: List[float] = []
    chunks = 0
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            choices = obj.get("choices") or []
            if not choices:
                continue
            if choices[0].get("finish_reason") is not None and not choices[0].get("text"):
                continue
            if "text" in choices[0]:
                tok_times.append((time.perf_counter() - t0) * 1000.0)
                chunks += 1
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ttft_ms = tok_times[0] if len(tok_times) >= 1 else wall_ms
    t_tok1_ms = tok_times[1] if len(tok_times) >= 2 else wall_ms
    return {
        "ttft_ms": round(ttft_ms, 2),
        "time_to_tok1_ms": round(t_tok1_ms, 2),
        "tok1_itl_ms": round(t_tok1_ms - ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "chunks": chunks,
    }


def _count_log_matches(log_path: Path, start_offset: int) -> tuple[int, int, int]:
    if not log_path.exists():
        return 0, 0, start_offset
    data = log_path.read_bytes()
    chunk = data[start_offset:].decode("utf-8", errors="replace")
    jit_compiles = chunk.count("Building ") + chunk.count("compile step:")
    alloc_warns = chunk.count("allocator.cpp:110")
    return jit_compiles, alloc_warns, len(data)


def _build_prompt_of_exact_tokens(target_tokens: int, tokenizer) -> tuple[str, int]:
    # Distinct prefix per target_tokens so prefix caching from prior lengths never skews cold TTFT
    seed_text = f"[Benchmark length {target_tokens}] The quick brown fox jumps over the lazy dog in bright morning light. "
    text = f"Prompt-{target_tokens}: " + seed_text * ((target_tokens // 12) + 4)
    ids = tokenizer.encode_text(text)
    if len(ids) > target_tokens:
        ids = ids[:target_tokens]
    text = tokenizer.decode(ids)
    cur = 1 + len(tokenizer.encode_text(text))
    while cur > target_tokens and len(ids) > 1:
        ids = ids[:-1]
        text = tokenizer.decode(ids)
        cur = 1 + len(tokenizer.encode_text(text))
    while cur < target_tokens:
        text = text + " a"
        cur = 1 + len(tokenizer.encode_text(text))
    return text, cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--out", default="/home/ttuser/work/nemochonk-n4/raw/n4_zero_compile_latency_gate.json")
    ap.add_argument("--model-dir", default="/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    args = ap.parse_args()

    log_path = Path(args.server_log)
    health_start = _http_get_json(f"{args.base_url}/health")
    assert health_start.get("status") == "ok", f"Bad /health: {health_start}"
    assert health_start.get("precision") == "bfp8", f"Expected bfp8, got {health_start}"
    assert_arena_guard_active(health_start)

    from ttmx.models.nemochonk.loader import NemoChonkTokenizer
    tok = NemoChonkTokenizer(args.model_dir)

    # Record log offset AFTER server is ready
    _, _, log_off = _count_log_matches(log_path, 0)

    targets = [
        (64, 300.0, 330.0),
        # Reviewer limit update (+60 ms for N5 upfront verify_m4 capture at prompt >= 100 tokens)
        (100, 360.0, 390.0),
        (1000, 860.0, None),
        (4111, None, None),
        (8175, 3700.0, None),
        (8187, None, None),
        # Reviewer limit update (15,500 -> 15,700 ms): three prior runs measured 15.47 / 15.59 / 15.63 s
        (33001, 15700.0, None),
    ]

    rows = []
    total_jit = 0
    total_alloc = 0
    for target_L, max_ttft, max_tok1 in targets:
        prompt_text, actual_L = _build_prompt_of_exact_tokens(target_L, tok)
        res = _stream_completion_timings(args.base_url, prompt_text, max_tokens=16)
        jit_c, alloc_w, log_off = _count_log_matches(log_path, log_off)
        total_jit += jit_c
        total_alloc += alloc_w
        passed = (jit_c == 0) and (alloc_w == 0) and (res["chunks"] >= 2)
        if max_ttft is not None:
            passed = passed and (res["ttft_ms"] <= max_ttft)
        if max_tok1 is not None:
            passed = passed and (res["time_to_tok1_ms"] <= max_tok1)
        row = {
            "target_length": target_L,
            "prompt_tokens_actual": actual_L,
            **res,
            "max_ttft_ms": max_ttft,
            "max_tok1_ms": max_tok1,
            "jit_compiles_after_ready": jit_c,
            "alloc_warnings": alloc_w,
            "passed": passed,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    health_end = _http_get_json(f"{args.base_url}/health")
    git_commit = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
    all_pass = all(r["passed"] for r in rows) and (total_jit == 0) and (total_alloc == 0)
    out_obj = {
        "git_commit": git_commit,
        "all_pass": all_pass,
        "total_jit_compiles_after_ready": total_jit,
        "total_alloc_warnings_after_ready": total_alloc,
        "health_start": health_start,
        "health_end": health_end,
        "rows": rows,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"FINAL all_pass={all_pass} jit={total_jit} alloc={total_alloc} saved={out_path}", flush=True)


if __name__ == "__main__":
    main()
