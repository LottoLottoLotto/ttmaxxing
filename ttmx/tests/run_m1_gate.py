#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M1 Card Gate for TTMaxxing (ttmx) + NemoChonk-Nano-95B on 4x Blackhole.

Gates verified:
  1. Exactness: first token + 64-token greedy continuation on all 8 benchmark prompts
     100% token-for-token identical to server/app.py (both plain spec_k=0 and adaptive MTP-3).
  2. 8K needle-in-a-haystack (COBALT-7392841) PASS over ttmx HTTP /v1/chat/completions.
  3. TTFT at L=64 / 2048 / 8192 / 32768 within 5% of server/app.py baseline.
  4. Decode tok/s (plain / adaptive greedy MTP / adaptive sampled MTP) within 5% of server/app.py,
     with vLLM-comparison host-loop overhead (wall - device) reported separately.
  5. Streaming SSE smoke + 0 allocator.cpp:110 warnings + clean SIGTERM shutdown + empty pids.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path("/home/ttuser/work/nemochonk")
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_JSON = ROOT / "raw" / "ttmx_m1_gate.json"
ENGINE_LOG = ROOT / "raw" / "ttmx_m1_engine.log"

PROMPTS = [
    ("code", "code_1", "Write a clean, self-contained Python function implementing an LRU cache with O(1) get and put using a doubly linked list and a dict, without OrderedDict. Include brief type hints and 3 unit tests."),
    ("code", "code_2", "Write a Python function to merge overlapping half-open intervals [start, end) and find the total covered length, handling empty input and touching intervals cleanly."),
    ("math", "math_1", "Find the number of positive integers n <= 1000 that are divisible by 3 or 5 but not by 15. Show each step clearly."),
    ("math", "math_2", "A fair six-sided die is rolled until a 6 appears. What is the expected number of rolls, and what is the probability it takes at most 3 rolls? Give exact fractions."),
    ("prose", "prose_1", "Write a concise three-paragraph overview explaining how mechanical marine chronometers solved the longitude problem in the 18th century."),
    ("prose", "prose_2", "Describe in two clear paragraphs why deep-sea hydrothermal vents support chemosynthetic ecosystems without sunlight."),
    ("qa", "qa_1", "What is the difference between TCP and UDP? Answer concisely in 4 bullet points covering reliability, ordering, header overhead, and typical use cases."),
    ("qa", "qa_2", "Explain the difference between a process and a thread in Linux in 4 concise bullet points."),
]


def post_json(url: str, payload: Dict[str, Any], timeout: float = 300.0) -> Tuple[Dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def get_json(url: str, timeout: float = 10.0) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def check_pids_empty() -> bool:
    for i in range(4):
        p = Path(f"/proc/driver/tenstorrent/{i}/pids")
        if p.exists() and p.read_text().strip():
            return False
    return True


def collect_app_py_baseline() -> Tuple[Dict[str, List[int]], Dict[str, Any]]:
    """Run existing server/app.py in the SAME session (max_seq_len=33024) for like-for-like comparison."""
    print("=== Step 0: Capturing live like-for-like baseline from server/app.py (max_seq_len=33024) ===", flush=True)
    env = os.environ.copy()
    env["NEMOCHONK_MAX_SEQ_LEN"] = "33024"
    env["NEMOCHONK_PORT"] = "8000"
    subprocess.run(["bash", str(ROOT / "server" / "start_server.sh")], env=env, check=True)
    oracle: Dict[str, List[int]] = {}
    baseline: Dict[str, Any] = {"ttft": [], "decode": {}}
    try:
        for _, pid, text in PROMPTS:
            r, _ = post_json(
                "http://127.0.0.1:8000/v1/chat/completions",
                {"reasoning_effort": "medium", "messages": [{"role": "user", "content": text}], "max_tokens": 64, "temperature": 0.0, "spec_k": 0, "prefix_reuse": False},
            )
            oracle[pid] = r["token_ids"]
            print(f"  [app.py oracle] {pid}: {len(oracle[pid])} toks, first={oracle[pid][0]}", flush=True)

        # Like-for-like decode speed (plain + adaptive greedy + adaptive sampled, 8 x 512)
        for mname, cfg in (
            ("plain_m1_greedy", {"temperature": 0.0, "spec_k": 0, "max_tokens": 512, "prefix_reuse": False}),
            ("adaptive_greedy", {"temperature": 0.0, "spec_k": -1, "max_tokens": 512, "prefix_reuse": False}),
            ("adaptive_sampled", {"temperature": 0.7, "top_p": 0.95, "min_p": 0.005, "seed": 42, "spec_k": -1, "max_tokens": 512, "prefix_reuse": False}),
        ):
            toks = 0
            dec_s = 0.0
            for _, pid, text in PROMPTS:
                r, _ = post_json("http://127.0.0.1:8000/v1/chat/completions", {"reasoning_effort": "medium", "messages": [{"role": "user", "content": text}], **cfg})
                toks += max(len(r["token_ids"]) - 1, 0)
                dec_s += r["timings"]["decode_ms"] / 1000.0
            baseline["decode"][mname] = round(toks / max(dec_s, 1e-6), 2)
            print(f"  [app.py baseline] {mname}: {baseline['decode'][mname]:.2f} tok/s", flush=True)

        # Like-for-like TTFT (64 / 2048 / 8192 / 32768)
        s6 = json.loads(STEP6A_PROMPTS.read_text())
        seq_32k = ([int(x) for x in s6["seq_8k"]] * 5)[:32768]
        for L in (64, 2048, 8192, 32768):
            r_t, w_t = post_json(
                "http://127.0.0.1:8000/v1/chat/completions",
                {"prompt_token_ids": seq_32k[:L], "max_tokens": 1, "temperature": 0.0, "spec_k": 3, "prefix_reuse": False},
                timeout=300.0,
            )
            baseline["ttft"].append({"L": L, "ttft_ms": r_t["timings"]["ttft_ms"], "wall_ms": round(w_t, 1)})
            print(f"  [app.py baseline] TTFT L={L:5d}: {r_t['timings']['ttft_ms']:7.1f} ms", flush=True)
    finally:
        subprocess.run(["bash", str(ROOT / "server" / "stop_server.sh")], check=True)
        time.sleep(2.0)
        assert check_pids_empty(), "server/app.py left non-empty device pids!"
    return oracle, baseline


def main() -> int:
    assert check_pids_empty(), "ABORT: device pids non-empty before M1 gate!"
    oracle, app_baseline = collect_app_py_baseline()

    print("\n=== Step 1: Starting ttmx server (max_seq_len=33024) ===", flush=True)
    port = 8010
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    log_f = open(ENGINE_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            "/home/ttuser/work/venvs/nemochonk-cpu/bin/python",
            "-m",
            "ttmx.cli",
            "serve",
            "--model",
            "nemochonk",
            "--port",
            str(port),
            "--max-seq-len",
            "33024",
        ],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )

    results: Dict[str, Any] = {"stage": "TTMX M1 Gate", "app_py_baseline": app_baseline, "exactness": {}, "needle": {}, "ttft": [], "decode": {}, "safety": {}}
    try:
        # Wait up to 300s for /health
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"ttmx exited prematurely with rc={proc.returncode}; see {ENGINE_LOG}")
            try:
                h = get_json(f"{base_url}/health", timeout=2.0)
                if h.get("status") == "ok":
                    results["health"] = h
                    print(f"ttmx READY: {h}", flush=True)
                    break
            except Exception:
                time.sleep(1.0)
        else:
            raise TimeoutError("ttmx server did not become healthy within 300s")

        models = get_json(f"{base_url}/v1/models")
        assert models["data"][0]["max_model_len"] == 33024
        results["models"] = models

        # --- Gate 1: Exactness (8/8 first token + 64-tok greedy vs server/app.py, plain & adaptive MTP) ---
        print("\n=== Gate 1: 8-Prompt 64-Tok Greedy Exactness (ttmx vs server/app.py) ===", flush=True)
        exact_plain = 0
        exact_mtp = 0
        for _, pid, text in PROMPTS:
            r_p, _ = post_json(
                f"{base_url}/v1/chat/completions",
                {"reasoning_effort": "medium", "messages": [{"role": "user", "content": text}], "max_tokens": 64, "temperature": 0.0, "spec_k": 0, "prefix_reuse": False},
            )
            r_m, _ = post_json(
                f"{base_url}/v1/chat/completions",
                {"reasoning_effort": "medium", "messages": [{"role": "user", "content": text}], "max_tokens": 64, "temperature": 0.0, "spec_k": -1, "prefix_reuse": False},
            )
            ok_p = (r_p["token_ids"] == oracle[pid])
            ok_m = (r_m["token_ids"] == oracle[pid])
            exact_plain += int(ok_p)
            exact_mtp += int(ok_m)
            results["exactness"][pid] = {
                "plain_eq_app": ok_p,
                "mtp_eq_app": ok_m,
                "first_tok_eq": (r_p["token_ids"][0] == oracle[pid][0] and r_m["token_ids"][0] == oracle[pid][0]),
                "len": len(r_p["token_ids"]),
            }
            print(f"  {pid}: plain_eq={ok_p} mtp_eq={ok_m} (len={len(r_p['token_ids'])})", flush=True)

        # --- Gate 2: API TTFT at 64 / 2048 / 8192 / 32768 (same ascending order as app.py baseline) ---
        print("\n=== Gate 2: API TTFT at 64 / 2048 / 8192 / 32768 ===", flush=True)
        s6 = json.loads(STEP6A_PROMPTS.read_text())
        seq_8k = [int(x) for x in s6["seq_8k"]]
        seq_32k = (seq_8k * 5)[:32768]
        for L in (64, 2048, 8192, 32768):
            r_t, w_t = post_json(
                f"{base_url}/v1/chat/completions",
                {"prompt_token_ids": seq_32k[:L], "max_tokens": 1, "temperature": 0.0, "spec_k": 3, "prefix_reuse": False},
                timeout=300.0,
            )
            ttft_ms = r_t["timings"]["ttft_ms"]
            tok_s = L / (ttft_ms / 1000.0)
            row = {"L": L, "ttft_ms": ttft_ms, "wall_ms": round(w_t, 1), "prefill_tok_s": round(tok_s, 1)}
            results["ttft"].append(row)
            print(f"  L={L:5d}: ttft={ttft_ms:7.1f} ms  ({tok_s:6.1f} tok/s)", flush=True)

        # --- Gate 3: 8K Needle over HTTP ---
        print("\n=== Gate 3: 8K Needle-in-a-Haystack over ttmx HTTP ===", flush=True)
        filler = "The archived municipal weather log notes mild winds and steady barometric pressure across the valley. "
        needle_code = "COBALT-7392841"
        haystack = (filler * 220) + f"\nIMPORTANT SECRET CODE: The vault access code is {needle_code}.\n" + (filler * 220)
        r_ndl, ndl_wall = post_json(
            f"{base_url}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": haystack + "\nWhat is the vault access code? Reply with just the code."}],
                "max_tokens": 64,
                "temperature": 0.0,
                "spec_k": -1,
                "prefix_reuse": False,
                "reasoning_effort": "low",
            },
        )
        ndl_text = r_ndl["choices"][0]["message"]["content"] + "\n" + r_ndl["choices"][0]["message"]["reasoning_content"]
        ndl_pass = needle_code in ndl_text or "7392841" in ndl_text
        results["needle"] = {
            "prompt_tokens": r_ndl["usage"]["prompt_tokens"],
            "passed": ndl_pass,
            "ttft_ms": r_ndl["timings"]["ttft_ms"],
            "wall_ms": round(ndl_wall, 1),
            "decode_tok_s": r_ndl["timings"]["decode_tok_s"],
            "snippet": ndl_text[:200],
        }
        print(f"  8K needle (L={r_ndl['usage']['prompt_tokens']}) passed={ndl_pass} ttft={r_ndl['timings']['ttft_ms']:.1f}ms decode={r_ndl['timings']['decode_tok_s']:.1f} tok/s", flush=True)

        # --- Gate 4: Decode Speed (plain / adaptive greedy MTP / adaptive sampled MTP) + host-loop isolation ---
        print("\n=== Gate 4: Decode Speed & Host-Loop Overhead (8 prompts x 512 toks, apples-to-apples) ===", flush=True)
        mode_specs = [
            ("plain_m1_greedy", {"temperature": 0.0, "spec_k": 0, "max_tokens": 512, "prefix_reuse": False}),
            ("adaptive_greedy", {"temperature": 0.0, "spec_k": -1, "max_tokens": 512, "prefix_reuse": False}),
            ("adaptive_sampled", {"temperature": 0.7, "top_p": 0.95, "min_p": 0.005, "seed": 42, "spec_k": -1, "max_tokens": 512, "prefix_reuse": False}),
        ]
        for mname, cfg in mode_specs:
            dec_toks = 0
            eng_dec_s = 0.0
            wall_dec_s = 0.0
            dev_dec_s = 0.0
            tot_cycles = 0
            host_overheads = []
            for _, pid, text in PROMPTS:
                r, _ = post_json(f"{base_url}/v1/chat/completions", {"reasoning_effort": "medium", "messages": [{"role": "user", "content": text}], **cfg})
                t = r["timings"]
                n_dec = max(len(r["token_ids"]) - 1, 0)
                dec_toks += n_dec
                eng_dec_s += t["decode_ms"] / 1000.0
                wall_dec_s += t["wall_decode_ms"] / 1000.0
                dev_dec_s += t["device_decode_ms"] / 1000.0
                tot_cycles += t["cycles"]
                if t["cycles"] > 0:
                    host_overheads.append(t["host_loop_ms_per_cycle"])
            summary = {
                "dec_toks": dec_toks,
                "cycles": tot_cycles,
                "engine_tok_s": round(dec_toks / max(eng_dec_s, 1e-6), 2),
                "wall_tok_s": round(dec_toks / max(wall_dec_s, 1e-6), 2),
                "device_tok_s": round(dec_toks / max(dev_dec_s, 1e-6), 2),
                "median_host_loop_ms_per_cycle": round(statistics.median(host_overheads), 3) if host_overheads else 0.0,
            }
            results["decode"][mname] = summary
            print(f"  {mname:18s}: wall={summary['wall_tok_s']:5.2f} tok/s | engine={summary['engine_tok_s']:5.2f} | device={summary['device_tok_s']:5.2f} | host_loop={summary['median_host_loop_ms_per_cycle']:.3f} ms/cycle", flush=True)

        # Streaming SSE smoke
        req_sse = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps({"reasoning_effort": "medium", "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 16, "temperature": 0.0, "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_sse, timeout=60.0) as r:
            sse_body = r.read().decode()
        results["sse_smoke_pass"] = ("data: [DONE]" in sse_body and "chat.completion.chunk" in sse_body)
        print(f"  SSE streaming smoke: {results['sse_smoke_pass']}", flush=True)

    finally:
        print("\n=== Gate 5: Clean SIGTERM Shutdown ===", flush=True)
        proc.terminate()
        rc = proc.wait(timeout=90)
        log_f.close()
        time.sleep(2.0)
        pids_ok = check_pids_empty()
        log_text = ENGINE_LOG.read_text(errors="replace")
        alloc_warns = log_text.count("allocator.cpp:110")
        results["safety"] = {
            "sigterm_rc": rc,
            "pids_empty": pids_ok,
            "allocator_warnings": alloc_warns,
        }
        print(f"  sigterm_rc={rc}, pids_empty={pids_ok}, allocator_warnings={alloc_warns}", flush=True)

    # Overall M1 verdict: within 5% of same-session server/app.py baseline at the SAME max_seq_len (33024)
    ttft_map = {r["L"]: r["ttft_ms"] for r in results["ttft"]}
    app_ttft_map = {r["L"]: r["ttft_ms"] for r in app_baseline["ttft"]}
    ttft_ratios = {
        str(L): round(ttft_map[L] / max(app_ttft_map[L], 1e-6), 4)
        for L in (64, 2048, 8192, 32768)
        if L in ttft_map and L in app_ttft_map
    }
    decode_ratios = {
        m: round(results["decode"][m]["wall_tok_s"] / max(app_baseline["decode"][m], 1e-6), 4)
        for m in ("plain_m1_greedy", "adaptive_greedy", "adaptive_sampled")
        if m in results["decode"] and m in app_baseline["decode"]
    }
    results["criterion"] = {
        "description": "within 5% of same-session server/app.py baseline at max_seq_len=33024 (TTFT ratio <= 1.05, decode tok/s ratio >= 0.95)",
        "max_seq_len": 33024,
        "ttft_ratios_ttmx_over_app": ttft_ratios,
        "decode_ratios_ttmx_over_app": decode_ratios,
    }
    print(f"\n=== Same-Session Ratios (ttmx / app.py @ 33024) ===", flush=True)
    print(f"  TTFT ratios (<= 1.05):   {ttft_ratios}", flush=True)
    print(f"  Decode ratios (>= 0.95): {decode_ratios}", flush=True)
    m1_pass = (
        all(v["plain_eq_app"] and v["mtp_eq_app"] for v in results["exactness"].values())
        and results["needle"].get("passed", False)
        and len(ttft_ratios) == 4
        and all(r <= 1.05 for r in ttft_ratios.values())
        and len(decode_ratios) == 3
        and all(r >= 0.95 for r in decode_ratios.values())
        and results["sse_smoke_pass"]
        and results["safety"]["sigterm_rc"] == 0
        and results["safety"]["pids_empty"]
        and results["safety"]["allocator_warnings"] == 0
    )
    results["m1_all_pass"] = m1_pass
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n=== M1 OVERALL PASS: {m1_pass} (saved to {OUT_JSON}) ===", flush=True)
    return 0 if m1_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
