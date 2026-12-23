# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""N4 Item 4 gate: 8/8 solo exactness + 8-client concurrent exactness vs solo on padded prefill path."""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

PROMPTS_8 = [
    "What is the capital of France? Answer in one short sentence.",
    "Solve 17 * 23 + 19 step by step and state the final integer.",
    "Write a Python function `is_palindrome(s: str) -> bool` ignoring spaces and case.",
    "Write a haiku about a quiet winter morning in the mountains.",
    "Explain how hash tables handle collisions using chaining vs open addressing.",
    "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain briefly.",
    "Write an SQL query to find the top 3 departments by average salary from an employees(id, dept, salary) table.",
    "Why does ice float on liquid water? Explain in two concise paragraphs.",
]


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15.0) as r:
        return json.loads(r.read().decode("utf-8"))


def _chat(base_url: str, prompt: str, max_tokens: int = 128, spec_k: int | None = None) -> Dict:
    payload: Dict = {
        "model": "nemochonk",
        "reasoning_effort": "medium", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if spec_k is not None:
        payload["spec_k"] = spec_k
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300.0) as r:
        obj = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = obj["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    ctok = int(obj["usage"]["completion_tokens"])
    return {"text": text, "completion_tokens": ctok, "wall_s": round(dt, 3)}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8018")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--out", default="/home/ttuser/work/nemochonk-n4/raw/n4_8client_exact_gate.json")
    args = ap.parse_args()

    log_path = Path(args.server_log)
    health_start = _get_json(f"{args.base_url}/health")
    assert health_start.get("status") == "ok" and health_start.get("precision") == "bfp8"
    log_off = len(log_path.read_bytes()) if log_path.exists() else 0

    # 1. Solo baseline (adaptive default) + solo plain (spec_k=0) on all 8 prompts
    solo_plain = [_chat(args.base_url, p, max_tokens=128, spec_k=0) for p in PROMPTS_8]
    solo_adapt = [_chat(args.base_url, p, max_tokens=128, spec_k=-1) for p in PROMPTS_8]
    solo_exact = [a["text"] == b["text"] for a, b in zip(solo_plain, solo_adapt)]

    # 2. 8 concurrent clients on the same 8 prompts -> must match solo 8/8 bit-identically!
    t_c0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_chat, args.base_url, p, 128, None) for p in PROMPTS_8]
        conc_8 = [f.result() for f in futs]
    wall_8 = time.perf_counter() - t_c0
    conc_exact = [c["text"] == s["text"] for c, s in zip(conc_8, solo_plain)]
    diffs = []
    for i, (c, s) in enumerate(zip(conc_8, solo_plain)):
        if c["text"] != s["text"]:
            pos_d = next((j for j, (a, b) in enumerate(zip(c["text"], s["text"])) if a != b), min(len(c["text"]), len(s["text"])))
            diffs.append({
                "idx": i,
                "first_diff_char": pos_d,
                "solo_snip": s["text"][max(0, pos_d - 20) : pos_d + 40],
                "conc_snip": c["text"][max(0, pos_d - 20) : pos_d + 40],
            })
    tot_tok = sum(c["completion_tokens"] for c in conc_8)

    chunk = log_path.read_bytes()[log_off:].decode("utf-8", errors="replace") if log_path.exists() else ""
    jit_after = chunk.count("Building ") + chunk.count("compile step:")
    alloc_after = chunk.count("allocator.cpp:110")
    health_end = _get_json(f"{args.base_url}/health")

    git_commit = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
    all_pass = all(solo_exact) and all(conc_exact) and (jit_after == 0) and (alloc_after == 0)
    out = {
        "git_commit": git_commit,
        "all_pass": all_pass,
        "solo_plain_vs_adaptive_exact": f"{sum(solo_exact)}/8",
        "concurrent_8_vs_solo_exact": f"{sum(conc_exact)}/8",
        "diffs": diffs,
        "concurrent_8_total_tokens": tot_tok,
        "concurrent_8_wall_s": round(wall_8, 3),
        "concurrent_8_wall_tok_s": round(tot_tok / max(wall_8, 1e-6), 2),
        "jit_compiles_after_ready": jit_after,
        "alloc_warnings_after_ready": alloc_after,
        "health_start": health_start,
        "health_end": health_end,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    assert all_pass


if __name__ == "__main__":
    main()
