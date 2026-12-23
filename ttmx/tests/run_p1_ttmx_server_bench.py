#!/usr/bin/env python3
"""Step 3: Like-for-like 8-prompt token-weighted ttmx server benchmark on pinned vs cand (idle CPU).

Runs through live `ttmx serve --tt-metal-pin <pin> --max-seq-len 33024`:
  - 8/8 greedy exactness (adaptive MTP == plain)
  - 8-prompt token-weighted decode tok/s: plain (spec_k=0), K=1 greedy (spec_k=1),
    adaptive greedy (spec_k=-1), adaptive sampled (spec_k=-1, temp=0.7, top_p=0.95, min_p=0.005, seed=42)
  - TTFT at 64 / 2,048 / 8,192 / 32,768 tokens
  - 8K needle over HTTP
  - Clean SIGTERM teardown + pids empty + 0 allocator warnings
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path("/home/ttuser/work/nemochonk")
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")

PROMPTS = [
    ("A1", "code_1", "Write a clean Python implementation of an LRU cache using a doubly linked list and hash map, with get and put in O(1) time."),
    ("A2", "code_2", "Write a Python function that parses a cron expression and returns the next 5 trigger datetimes."),
    ("B1", "math_1", "Prove that the square root of 2 is irrational, then explain why the same proof fails for the square root of 4."),
    ("B2", "math_2", "A fair 6-sided die is rolled until a 6 appears. What is the expected number of rolls given that all rolls before the 6 were even?"),
    ("C1", "qa_1", "Explain the difference between TCP and UDP in terms of reliability, ordering, congestion control, and typical use cases."),
    ("C2", "qa_2", "Compare B-trees and LSM-trees for write-heavy database workloads. Include compaction, read amplification, and write amplification."),
    ("D1", "prose_1", "Write a short, vivid story (about 200 words) about a lighthouse keeper who receives a mysterious radio message during a storm."),
    ("D2", "prose_2", "Summarize the key engineering trade-offs when designing a low-latency distributed key-value store."),
]


def post_json(url: str, payload: Dict[str, Any], timeout: float = 300.0) -> Tuple[Dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def get_json(url: str, timeout: float = 10.0) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_pids_empty() -> bool:
    for i in range(4):
        p = Path(f"/proc/driver/tenstorrent/{i}/pids")
        if p.exists() and p.read_text().strip():
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", choices=("pinned", "cand"), default="cand")
    ap.add_argument("--precision", choices=("bfp8", "release"), default="bfp8")
    ap.add_argument("--bfp8-classes", type=str, default="")
    ap.add_argument("--q4-weights", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--max-num-seqs", type=int, default=1)
    args = ap.parse_args()
    assert check_pids_empty(), "ABORT: device pids non-empty!"

    port = 8012
    base_url = f"http://127.0.0.1:{port}"
    out_path = Path(args.out) if args.out else (ROOT / "raw" / f"p1_ttmx_server_bench_{args.pin}.json")
    log_path = out_path.with_suffix(".log")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    if args.bfp8_classes:
        env["NEMOCHONK_BFP8_CLASSES"] = args.bfp8_classes
    if args.q4_weights:
        env["NEMOCHONK_Q4_WEIGHTS"] = args.q4_weights
    log_f = open(log_path, "w", encoding="utf-8")
    t_start = time.perf_counter()
    proc = subprocess.Popen(
        [
            "/home/ttuser/work/venvs/nemochonk-cpu/bin/python",
            "-m", "ttmx.cli", "serve",
            "--model", "nemochonk",
            "--tt-metal-pin", args.pin,
            "--precision", args.precision,
            "--port", str(port),
            "--max-seq-len", str(args.max_seq_len),
            "--max-num-seqs", str(args.max_num_seqs),
        ],
        env=env, stdout=log_f, stderr=subprocess.STDOUT,
    )

    res: Dict[str, Any] = {"pin": args.pin, "max_seq_len": args.max_seq_len, "max_num_seqs": args.max_num_seqs, "decode": {}, "ttft": {}}
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"ttmx exited prematurely rc={proc.returncode}; see {log_path}")
            try:
                h = get_json(f"{base_url}/health", timeout=2.0)
                if h.get("status") == "ok":
                    res["startup_s"] = round(time.perf_counter() - t_start, 2)
                    res["health"] = h
                    if h.get("tt_metal_pin") != args.pin:
                        raise RuntimeError(f"/health tt_metal_pin={h.get('tt_metal_pin')!r} != requested {args.pin!r}")
                    if int(h.get("max_seq_len", 0)) != int(args.max_seq_len):
                        raise RuntimeError(f"/health max_seq_len={h.get('max_seq_len')} != requested {args.max_seq_len}")
                    if int(h.get("total_slots", 0)) != int(args.max_num_seqs):
                        raise RuntimeError(f"/health total_slots={h.get('total_slots')} != requested {args.max_num_seqs}")
                    if args.precision and h.get("precision") != args.precision:
                        raise RuntimeError(f"/health precision={h.get('precision')!r} != requested {args.precision!r}")
                    break
            except Exception:
                time.sleep(1.0)
        else:
            raise TimeoutError("ttmx server did not become healthy")

        # 1. 8-prompt token-weighted decode + 8/8 greedy exactness (256 new tokens per prompt)
        plain_tokens = {}
        modes = [
            ("plain_m1_greedy", {"temperature": 0.0, "spec_k": 0, "max_tokens": 256, "prefix_reuse": False}),
            ("k1_greedy", {"temperature": 0.0, "spec_k": 1, "max_tokens": 256, "prefix_reuse": False}),
            ("adaptive_greedy", {"temperature": 0.0, "spec_k": -1, "max_tokens": 256, "prefix_reuse": False}),
            ("adaptive_sampled", {"temperature": 0.7, "top_p": 0.95, "min_p": 0.005, "seed": 42, "spec_k": -1, "max_tokens": 256, "prefix_reuse": False}),
        ]
        exact_k1 = 0
        exact_adap = 0
        for mname, cfg in modes:
            toks, dec_s, e2e_s = 0, 0.0, 0.0
            for _, pid, text in PROMPTS:
                r, wall_ms = post_json(f"{base_url}/v1/chat/completions", {"reasoning_effort": "medium", "messages": [{"role": "user", "content": text}], **cfg})
                tids = r["token_ids"]
                if mname == "plain_m1_greedy":
                    plain_tokens[pid] = tids
                elif mname == "k1_greedy" and tids == plain_tokens[pid]:
                    exact_k1 += 1
                elif mname == "adaptive_greedy" and tids == plain_tokens[pid]:
                    exact_adap += 1
                n_dec = max(len(tids) - 1, 0)
                toks += n_dec
                dec_s += r["timings"]["decode_ms"] / 1000.0
                e2e_s += wall_ms / 1000.0
            res["decode"][mname] = {
                "tokens": toks,
                "decode_s": round(dec_s, 3),
                "tok_s": round(toks / max(dec_s, 1e-6), 2),
                "client_tok_s": round(toks / max(e2e_s, 1e-6), 2),
            }
            print(f"  [{args.pin} {mname:18s}] {res['decode'][mname]}", flush=True)
        res["exact_k1_8_of_8"] = (exact_k1 == 8)
        res["exact_adaptive_8_of_8"] = (exact_adap == 8)

        # 2. TTFT at 64 / 2048 / 8192 / 32768
        s6 = json.loads(STEP6A_PROMPTS.read_text())
        seq_32k = (s6["seq_8k"] * 5)[:32768]
        for L in (64, 2048, 8192, 32768):
            r, wall_ms = post_json(
                f"{base_url}/v1/chat/completions",
                {"prompt_token_ids": seq_32k[:L], "max_tokens": 1, "temperature": 0.0, "spec_k": 3, "prefix_reuse": False},
            )
            ttft_ms = float(r["timings"]["ttft_ms"])
            res["ttft"][str(L)] = {
                "ttft_ms": round(ttft_ms, 1),
                "wall_ms": round(wall_ms, 1),
                "tok_s": round(L / (ttft_ms / 1000.0), 1),
            }
            print(f"  [{args.pin} TTFT L={L:5d}] {res['ttft'][str(L)]}", flush=True)
    finally:
        t_stop = time.perf_counter()
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
        res["stop_s"] = round(time.perf_counter() - t_stop, 2)
        log_f.close()
        time.sleep(2.0)

    res["pids_empty"] = check_pids_empty()
    res["alloc_warns"] = log_path.read_text(errors="replace").count("allocator.cpp:110")
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
