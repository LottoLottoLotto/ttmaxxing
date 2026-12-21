#!/usr/bin/env python3
"""Measure exact per-request API TTFT timeline through the live HTTP server for 64 / 2K / 8K."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")


def post_chat(payload: dict, timeout: int = 300) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/ttuser/work/nemochonk/raw/server_ttft_timeline_before.json")
    s6 = json.loads(STEP6A_PROMPTS.read_text())
    seq_32k = ([int(x) for x in s6["seq_8k"]] * 4)[:32768]

    # Wait for health
    for _ in range(90):
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=5) as r:
                h = json.loads(r.read().decode("utf-8"))
                if h.get("status") == "ok":
                    break
        except Exception:
            time.sleep(1)

    rows = []
    for L in (64, 512, 1024, 2048, 8192, 32768):
        body, wall_ms = post_chat({
            "model": "NemoChonk-Nano-95B-A7B-Preview",
            "prompt_token_ids": seq_32k[:L],
            "max_tokens": 1,
            "temperature": 0.0,
            "prefix_reuse": False,
            "spec_k": 1,
        })
        tm = body["timings"]
        tl = tm["timeline"]
        row = {
            "L": L,
            "prefill_path": tm["prefill_path"],
            "client_wall_ms": round(wall_ms, 2),
            "server_ttft_ms": tm["ttft_ms"],
            "http_overhead_ms": round(wall_ms - tm["ttft_ms"], 2),
            "tok_s": round(L / (wall_ms / 1000.0), 1),
            "first_tok": body["token_ids"][0] if body.get("token_ids") else -1,
            "timeline": tl,
        }
        rows.append(row)
        print(
            f"[L={L:5d} {tm['prefill_path']:9s}] wall={wall_ms:7.1f}ms ({row['tok_s']:6.1f} tok/s) "
            f"tok={tl['tokenize_ms']:.1f} reset={tl['prefix_or_reset_ms']:.1f} "
            f"chunk={tl['chunked_prefill_ms']:.1f} recap={tl['trace_recapture_ms']:.1f} "
            f"snap={tl['snapshot_prefix_ms']:.1f} tail={tl['tail_and_first_tok_ms']:.1f} "
            f"http={row['http_overhead_ms']:.1f} | pf={tl['prefill_breakdown_ms']}",
            flush=True,
        )

    # 2. 8K Needle over HTTP API (with K=3 speculative decode!)
    filler = "The quick brown fox jumps over the lazy dog in a quiet forest valley. "
    needle_msg = (
        "Read the following document carefully and extract the secret code.\n\n"
        + (filler * 250)
        + "\nIMPORTANT RECORD: The secret vault code is COBALT-7392841.\n"
        + (filler * 250)
        + "\nQuestion: What is the exact secret vault code mentioned in the document? Reply with just the code."
    )
    nb, n_wall = post_chat({
        "model": "NemoChonk-Nano-95B-A7B-Preview",
        "messages": [{"role": "user", "content": needle_msg}],
        "max_tokens": 64,
        "temperature": 0.0,
        "prefix_reuse": False,
        "spec_k": 3,
    })
    n_txt = (nb["choices"][0]["message"].get("reasoning_content") or "") + "\n" + (nb["choices"][0]["message"].get("content") or "")
    n_pass = "COBALT-7392841" in n_txt
    print(
        f"[NEEDLE 8K ({nb['usage']['prompt_tokens']} tok)] passed={n_pass} ttft={nb['timings']['ttft_ms']:.1f}ms "
        f"dec={nb['timings']['decode_tok_s']:.1f} tok/s ({nb['timings']['tok_per_cycle']:.2f} tok/cyc) txt={n_txt.strip()[:120]!r}",
        flush=True,
    )

    # 3. Prefix reuse + chunked suffix over HTTP API (1024 + 512 vs fresh 1536)
    _ = post_chat({
        "model": "NemoChonk-Nano-95B-A7B-Preview",
        "prompt_token_ids": seq_32k[:1024],
        "max_tokens": 1,
        "temperature": 0.0,
        "prefix_reuse": True,
        "spec_k": 1,
    })
    r_reuse, w_reuse = post_chat({
        "model": "NemoChonk-Nano-95B-A7B-Preview",
        "prompt_token_ids": seq_32k[:1536],
        "max_tokens": 16,
        "temperature": 0.0,
        "prefix_reuse": True,
        "spec_k": 1,
    })
    r_fresh, w_fresh = post_chat({
        "model": "NemoChonk-Nano-95B-A7B-Preview",
        "prompt_token_ids": seq_32k[:1536],
        "max_tokens": 16,
        "temperature": 0.0,
        "prefix_reuse": False,
        "spec_k": 1,
    })
    reuse_match = sum(a == b for a, b in zip(r_reuse["token_ids"], r_fresh["token_ids"]))
    print(
        f"[PREFIX REUSE 1024+512] reused={r_reuse['usage']['prefix_reused_tokens']} "
        f"reuse_ttft={r_reuse['timings']['ttft_ms']:.1f}ms vs fresh_ttft={r_fresh['timings']['ttft_ms']:.1f}ms "
        f"tok0_eq={r_reuse['token_ids'][0]==r_fresh['token_ids'][0]} match16={reuse_match}/16",
        flush=True,
    )

    out_path.write_text(json.dumps({
        "rows": rows,
        "needle_8k": {"tokens": nb["usage"]["prompt_tokens"], "passed": n_pass, "ttft_ms": nb["timings"]["ttft_ms"], "decode_tok_s": nb["timings"]["decode_tok_s"]},
        "prefix_reuse": {
            "reused_tokens": r_reuse["usage"]["prefix_reused_tokens"],
            "reuse_ttft_ms": r_reuse["timings"]["ttft_ms"],
            "fresh_ttft_ms": r_fresh["timings"]["ttft_ms"],
            "tok0_eq": r_reuse["token_ids"][0] == r_fresh["token_ids"][0],
            "match16": reuse_match,
        },
    }, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
