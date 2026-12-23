#!/usr/bin/env python3
"""Q2d Gate: Needle-in-a-Haystack over HTTP on Q4(h) BFP8+GPTQ build (v0.86.0, max_seq_len=33024)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/ttuser/work/nemochonk")

PORT = 18094
URL = f"http://127.0.0.1:{PORT}"
OUT = Path("/home/ttuser/work/nemochonk/raw/q2d_q4h_v86_needle_http.json")
LOG = Path("/home/ttuser/work/nemochonk/raw/q2d_q4h_v86_needle_http.log")
BFP8_CLASSES = "lm_head,gdp_qkvgdb,dense_ffn,shared_ffn,dsa_proj,latent_proj,gdp_wo,router_gate"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"


def _req(path: str, payload: dict | None = None, timeout: int = 120):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{URL}{path}", data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def main() -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/ttuser/work/nemochonk"
    env["TTMX_TT_METAL_PIN"] = "cand"
    env["NEMOCHONK_MAX_SEQ_LEN"] = "33024"
    env["NEMOCHONK_BFP8_CLASSES"] = BFP8_CLASSES
    env["NEMOCHONK_Q4_WEIGHTS"] = Q4_WEIGHTS
    env["TTMX_CONTAINER_NAME"] = f"ttmx_q2d_needle_{os.getpid()}"

    logf = open(LOG, "w")
    t_start = time.perf_counter()
    proc = subprocess.Popen(
        [
            "/home/ttuser/work/venvs/nemochonk-cpu/bin/python",
            "-m", "ttmx.cli", "serve",
            "--model", "nemochonk",
            "--max-seq-len", "33024",
            "--host", "127.0.0.1",
            "--port", str(PORT),
        ],
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
    )
    res = {"build": "q4h_bfp8_nonexpert_v86"}
    try:
        ready = False
        for _ in range(300):
            if proc.poll() is not None:
                break
            try:
                st, _ = _req("/health", timeout=2)
                if st == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1.0)
        assert ready, "Server failed to become ready"
        res["startup_s"] = round(time.perf_counter() - t_start, 2)

        # Build ~2,850-tok haystack with needle 739184 in the middle (same as M2 needle gate)
        filler = "The ocean currents carry thermal energy across hemispheres and influence coastal weather patterns over centuries. "
        haystack = (filler * 65) + "\nIMPORTANT FACT: The secret vault passcode for Project Horizon is 739184.\n" + (filler * 65)
        prompt = haystack + "\nQuestion: What is the secret vault passcode for Project Horizon? Reply with just the 6-digit number."

        t0 = time.perf_counter()
        status, body = _req(
            "/v1/chat/completions",
            {
                "model": "nemochonk",
                "reasoning_effort": "medium", "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 64,
                "temperature": 0.0,
            },
            timeout=120,
        )
        dt = time.perf_counter() - t0
        text = body["choices"][0]["message"].get("content", "")
        reason = body["choices"][0]["message"].get("reasoning_content", "") or ""
        found = ("739184" in text) or ("739184" in reason)
        res["needle_http"] = {
            "status": status,
            "prompt_tokens": body.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": body.get("usage", {}).get("completion_tokens"),
            "elapsed_s": round(dt, 3),
            "content": text,
            "found_739184": found,
            "passed": status == 200 and found,
        }
    finally:
        t_stop = time.perf_counter()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=90)
        res["stop_s"] = round(time.perf_counter() - t_stop, 2)
        logf.close()

    pids_empty = all(
        not Path(f"/proc/driver/tenstorrent/{i}/pids").read_text().strip()
        for i in range(4)
        if Path(f"/proc/driver/tenstorrent/{i}/pids").exists()
    )
    alloc_warns = LOG.read_text().count("allocator.cpp:110")
    res["pids_empty"] = pids_empty
    res["alloc_warns"] = alloc_warns
    res["all_pass"] = bool(res["needle_http"]["passed"] and pids_empty and alloc_warns == 0)
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
