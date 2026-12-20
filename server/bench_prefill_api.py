#!/usr/bin/env python3
"""HTTP API benchmark & gate for NemoChonk server fast-prefill integration:
  1. API TTFT at 64 / 512 / 2048 / 8192 / 32768 prompt tokens: BEFORE (force_decode_prefill=True)
     vs AFTER (chunked prefill above crossover).
  2. 8K needle-in-a-haystack prompt answered through the HTTP API.
  3. Prefix reuse + chunked suffix through the HTTP API (reused prefix + 512-tok chunked suffix
     vs fresh request with prefix_reuse=False).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/server_prefill_api_bench.json")


def post_chat(payload: dict, timeout_s: float = 420.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return body, wall_ms


def get_health() -> dict:
    with urllib.request.urlopen(f"{BASE_URL}/health", timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    health = get_health()
    print(f"Server health: {health}", flush=True)
    max_seq = int(health["max_seq_len"])

    s6 = json.loads(STEP6A_PROMPTS.read_text())
    seq_8k = [int(x) for x in s6["seq_8k"]]
    # Build deterministic 32K prompt by tiling seq_8k (exact same token distribution)
    seq_32k = (seq_8k * 5)[:32768]

    # 1. API TTFT BEFORE vs AFTER at 64 / 512 / 2048 / 8192 / 32768
    lengths = [64, 512, 2048, 8192]
    if max_seq >= 32800:
        lengths.append(32768)

    # Warmup chunked prefill path once (2048) so JIT cache is warm for TTFT table
    print("Warming up server (2048 tok)...", flush=True)
    post_chat({
        "prompt_token_ids": seq_32k[:2048],
        "max_tokens": 1,
        "temperature": 0.0,
        "spec_k": 3,
        "prefix_reuse": False,
        "force_decode_prefill": False,
    })

    ttft_rows = []
    print("\n=== 1. API TTFT BEFORE (decode_m4) vs AFTER (chunked) ===", flush=True)
    for L in lengths:
        prompt = seq_32k[:L]
        # AFTER (default server path: chunked above crossover, decode_m4 below)
        res_after, wall_after = post_chat({
            "prompt_token_ids": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "spec_k": 3,
            "prefix_reuse": False,
            "force_decode_prefill": False,
        })
        # BEFORE (force_decode_prefill=True: old verify_m4 loop)
        # Skip 32K BEFORE if > 300s (or run it if under 32K; wait: 32K/4*28ms = ~230s, run it!)
        res_before, wall_before = post_chat({
            "prompt_token_ids": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "spec_k": 3,
            "prefix_reuse": False,
            "force_decode_prefill": True,
        }, timeout_s=700.0)
        ta = res_after["timings"]
        tb = res_before["timings"]
        row = {
            "L": L,
            "before_ttft_ms": tb["ttft_ms"],
            "before_wall_ms": round(wall_before, 1),
            "before_path": tb["prefill_path"],
            "after_ttft_ms": ta["ttft_ms"],
            "after_wall_ms": round(wall_after, 1),
            "after_path": ta["prefill_path"],
            "after_recapture_ms": ta["trace_recapture_ms"],
            "after_tok_s": round(L / (ta["ttft_ms"] / 1000.0), 1),
            "speedup": round(tb["ttft_ms"] / ta["ttft_ms"], 2),
            "first_tok_eq": res_after["token_ids"][0] == res_before["token_ids"][0],
        }
        ttft_rows.append(row)
        print(
            f"  L={L:5d}: BEFORE={tb['ttft_ms']:9.1f} ms ({tb['prefill_path']}) | "
            f"AFTER={ta['ttft_ms']:8.1f} ms ({ta['prefill_path']}, recap={ta['trace_recapture_ms']:.0f} ms, "
            f"{row['after_tok_s']:.0f} tok/s) | speedup={row['speedup']}x | tok0_eq={row['first_tok_eq']}",
            flush=True,
        )

    # 2. 8K Needle-in-a-Haystack through the HTTP API
    print("\n=== 2. 8K NEEDLE THROUGH HTTP API ===", flush=True)
    needle_pass = False
    needle_out = ""
    needle_meta = {}
    if "needle_8k_prompt_ids" in s6:
        n_ids = [int(x) for x in s6["needle_8k_prompt_ids"]]
        n_expected = str(s6.get("needle_expected", "7392841"))
        res_n, wall_n = post_chat({
            "prompt_token_ids": n_ids,
            "max_tokens": 64,
            "temperature": 0.0,
            "spec_k": 3,
            "prefix_reuse": False,
        })
        msg = res_n["choices"][0]["message"]
        needle_out = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
        needle_pass = n_expected in needle_out
        needle_meta = {
            "prompt_tokens": len(n_ids),
            "expected": n_expected,
            "passed": needle_pass,
            "ttft_ms": res_n["timings"]["ttft_ms"],
            "prefill_path": res_n["timings"]["prefill_path"],
            "decode_tok_s": res_n["timings"]["decode_tok_s"],
            "tok_per_cycle": res_n["timings"]["tok_per_cycle"],
            "wall_ms": round(wall_n, 1),
            "output_preview": needle_out[:300],
        }
        print(f"  Needle (L={len(n_ids)}): passed={needle_pass} expected={n_expected!r} "
              f"ttft={res_n['timings']['ttft_ms']:.1f} ms path={res_n['timings']['prefill_path']} "
              f"dec={res_n['timings']['decode_tok_s']} tok/s", flush=True)
    else:
        # Build a clean 8K needle chat request directly via messages!
        filler = "The archived municipal weather log notes mild winds and steady barometric pressure across the valley. "
        needle_code = "COBALT-7392841"
        haystack = (filler * 220) + f"\nIMPORTANT SECRET CODE: The vault access code is {needle_code}.\n" + (filler * 220)
        res_n, wall_n = post_chat({
            "messages": [{"role": "user", "content": haystack + "\nWhat is the vault access code? Reply with just the code."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "spec_k": 3,
            "prefix_reuse": False,
            "reasoning_effort": "low",
        })
        msg = res_n["choices"][0]["message"]
        needle_out = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
        needle_pass = needle_code in needle_out or "7392841" in needle_out
        needle_meta = {
            "prompt_tokens": res_n["usage"]["prompt_tokens"],
            "expected": needle_code,
            "passed": needle_pass,
            "ttft_ms": res_n["timings"]["ttft_ms"],
            "prefill_path": res_n["timings"]["prefill_path"],
            "decode_tok_s": res_n["timings"]["decode_tok_s"],
            "tok_per_cycle": res_n["timings"]["tok_per_cycle"],
            "wall_ms": round(wall_n, 1),
            "output_preview": needle_out[:300],
        }
        print(f"  Needle (L={res_n['usage']['prompt_tokens']}): passed={needle_pass} expected={needle_code!r} "
              f"ttft={res_n['timings']['ttft_ms']:.1f} ms path={res_n['timings']['prefill_path']} "
              f"dec={res_n['timings']['decode_tok_s']} tok/s | preview={needle_out[:120]!r}", flush=True)

    # 3. Prefix reuse + chunked suffix through HTTP API
    print("\n=== 3. PREFIX REUSE + CHUNKED SUFFIX THROUGH HTTP API ===", flush=True)
    # Turn 1: 1024-token prompt (populates prefix snapshot at 1023)
    p1 = seq_32k[:1024]
    r1, _ = post_chat({
        "prompt_token_ids": p1,
        "max_tokens": 1,
        "temperature": 0.0,
        "spec_k": 3,
        "prefix_reuse": True,
    })
    # Turn 2: 1023 reused + 513 new tokens (= 1536 total) -> should reuse 1023 and chunked-prefill 512!
    p2 = seq_32k[:1536]
    r2_reused, _ = post_chat({
        "prompt_token_ids": p2,
        "max_tokens": 32,
        "temperature": 0.0,
        "spec_k": 3,
        "prefix_reuse": True,
    })
    # Turn 2 fresh (prefix_reuse=False) for comparison
    r2_fresh, _ = post_chat({
        "prompt_token_ids": p2,
        "max_tokens": 32,
        "temperature": 0.0,
        "spec_k": 3,
        "prefix_reuse": False,
    })
    match32 = sum(int(a == b) for a, b in zip(r2_reused["token_ids"], r2_fresh["token_ids"]))
    reuse_meta = {
        "turn1_prompt_tokens": len(p1),
        "turn2_prompt_tokens": len(p2),
        "reused_tokens": r2_reused["usage"]["prefix_reused_tokens"],
        "reused_prefill_path": r2_reused["timings"]["prefill_path"],
        "reused_ttft_ms": r2_reused["timings"]["ttft_ms"],
        "fresh_ttft_ms": r2_fresh["timings"]["ttft_ms"],
        "gen32_tok_match": match32,
        "gen32_tok0_eq": r2_reused["token_ids"][0] == r2_fresh["token_ids"][0],
    }
    print(f"  Prefix reuse + chunked suffix: reused={reuse_meta['reused_tokens']} path={reuse_meta['reused_prefill_path']} "
          f"ttft={reuse_meta['reused_ttft_ms']:.1f} ms vs fresh={reuse_meta['fresh_ttft_ms']:.1f} ms | "
          f"gen32_match={match32}/32 tok0_eq={reuse_meta['gen32_tok0_eq']}", flush=True)

    out = {
        "health": health,
        "ttft_table": ttft_rows,
        "needle_8k": needle_meta,
        "prefix_reuse_chunked_suffix": reuse_meta,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
