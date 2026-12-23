#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Step 5 Live 8-Client HTTP Concurrency & Concurrent-Prefill ITL Gate.

Launches `ttmx serve --in-process --max-num-seqs 8 --max-seq-len 4096` inside the pinned
v0.86.0 container, and measures:
  1. Solo baseline responses for 8 distinct prompts (reference text & decode tok/s).
  2. 8 concurrent streaming HTTP clients simultaneously:
     - 8/8 responses 100% identical to solo
     - Aggregate & per-stream tok/s, p50 / p95 / p99 ITL
  3. Concurrent prefill while 4 streams decode:
     - 4 streaming clients decode 96 tokens each while a 5th client submits a 1,536-tok prompt
       (processed in 512-tok interleaved chunks)
     - Measures p99 ITL (target <= 600 ms) AND decode throughput lost % during prefill!
  4. Admission/queueing (10 simultaneous clients > 8 slots: all 10 succeed cleanly, 0 errors)
     + /admin/status leak check (free_slots == 8, kv_blocks_free == init) + SIGTERM clean stop.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

PORT = 18096
URL = f"http://127.0.0.1:{PORT}"
OUT = Path("/home/ttuser/work/nemochonk/raw/m3a_step5_live_8client_gate.json")
LOG = Path("/home/ttuser/work/nemochonk/raw/m3a_step5_live_8client_gate.log")
IMAGE = "ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4"

PROMPTS = [
    "Explain why TCP uses a 3-way handshake.",
    "Write a Python function to compute the nth Fibonacci number.",
    "What is the capital of France?",
    "Solve for x: 3x + 7 = 22.",
    "List three differences between processes and threads.",
    "Explain how a hash table resolves collisions.",
    "What causes ocean tides on Earth?",
    "Summarize the difference between BFS and DFS.",
]


def _get_json(path: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(f"{URL}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _stream_chat(prompt: str, max_tokens: int = 64, tenant: str = "t0") -> dict:
    payload = json.dumps({
        "model": "nemochonk",
        "reasoning_effort": "medium", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "X-TTMX-Tenant": tenant},
    )
    t0 = time.perf_counter()
    tok_times = []
    chunks = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            delta = obj["choices"][0].get("delta", {})
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                tok_times.append(time.perf_counter())
                chunks.append(piece)
    t_end = time.perf_counter()
    itls_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    ttft_ms = (tok_times[0] - t0) * 1000.0 if tok_times else (t_end - t0) * 1000.0
    dec_s = (tok_times[-1] - tok_times[0]) if len(tok_times) >= 2 else 0.001
    return {
        "text": "".join(chunks),
        "n_chunks": len(chunks),
        "ttft_ms": round(ttft_ms, 2),
        "wall_s": round(t_end - t0, 3),
        "tok_s": round((len(chunks) - 1) / max(dec_s, 1e-6), 2),
        "itls_ms": itls_ms,
        "t_start": t0,
        "t_end": t_end,
    }


def main() -> int:
    cname = f"ttmx_m3a_step5_8c_{os.getpid()}"
    cmd = [
        "docker", "run", "--rm", "--init", "--name", cname,
        "--publish", f"127.0.0.1:{PORT}:8000",
        "--device=/dev/tenstorrent:/dev/tenstorrent",
        "--volume=/dev/hugepages-1G:/dev/hugepages-1G",
        "--volume=/home/ttuser/work:/home/ttuser/work",
        "--volume=/home/ttuser/work/scratch/tt_metal_cache_cand:/root/.cache/tt-metal-cache",
        "--ipc=host",
        "-e", "ARCH_NAME=blackhole",
        "-e", "TT_MESH_GRAPH_DESC_PATH=/opt/venv/lib/python3.10/site-packages/ttnn/tt_metal/fabric/mesh_graph_descriptors/p300_x2_mesh_graph_descriptor.textproto",
        "-e", "TT_METAL_TRACE_ALLOC_TRACKING=1",
        "-e", "TT_METAL_TRACE_ALLOC_TRACEBACKS=1",
        "-e", "PYTHONPATH=/home/ttuser/work/scratch/tt_cand_pydeps:/home/ttuser/work/nemochonk",
        "-e", "NEMOCHONK_STOCK_CACHE=/home/ttuser/work/scratch/nemochonk_tt_cache_cand",
        "-e", "NEMOCHONK_K1_CACHE=/home/ttuser/work/scratch/nemochonk_k1_cache_cand",
        "--entrypoint", "/opt/venv/bin/python3",
        IMAGE,
        "-m", "ttmx.cli", "serve", "--in-process",
        "--model", "nemochonk",
        "--max-seq-len", "4096",
        "--max-num-seqs", "8",
        "--host", "0.0.0.0", "--port", "8000",
    ]
    logf = open(LOG, "w")
    t_start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    res: dict = {"max_slots": 8}
    try:
        ready = False
        for _ in range(240):
            if proc.poll() is not None:
                break
            try:
                _get_json("/health", timeout=2)
                ready = True
                break
            except Exception:
                pass
            time.sleep(1.0)
        assert ready, "Server failed to start"
        res["startup_s"] = round(time.perf_counter() - t_start, 2)
        st0 = _get_json("/admin/status")
        res["init_status"] = st0

        # 1. Solo baseline for all 8 prompts (64 tokens each)
        solo_out = []
        for i, p in enumerate(PROMPTS):
            solo_out.append(_stream_chat(p, max_tokens=64, tenant=f"t{i%3}"))
        res["solo_tok_s_mean"] = round(float(np.mean([r["tok_s"] for r in solo_out])), 2)

        # 2. 8 concurrent clients simultaneously (64 tokens each)
        t_c0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_stream_chat, PROMPTS[i], 64, f"t{i%3}") for i in range(8)]
            conc8 = [f.result() for f in futs]
        wall_8 = time.perf_counter() - t_c0
        exact_8 = [conc8[i]["text"] == solo_out[i]["text"] for i in range(8)]
        all_itls_8 = [x for r in conc8 for x in r["itls_ms"]]
        tot_tok_8 = sum(r["n_chunks"] for r in conc8)
        res["concurrent_8"] = {
            "exact_8_of_8": all(exact_8),
            "per_client_exact": exact_8,
            "total_tokens": tot_tok_8,
            "wall_s": round(wall_8, 3),
            "aggregate_tok_s": round(tot_tok_8 / wall_8, 2),
            "per_stream_tok_s_mean": round(float(np.mean([r["tok_s"] for r in conc8])), 2),
            "itl_p50_ms": round(float(np.percentile(all_itls_8, 50)), 2),
            "itl_p95_ms": round(float(np.percentile(all_itls_8, 95)), 2),
            "itl_p99_ms": round(float(np.percentile(all_itls_8, 99)), 2),
        }
        print(f"[8 concurrent] exact={all(exact_8)} agg={res['concurrent_8']['aggregate_tok_s']} tok/s p99_itl={res['concurrent_8']['itl_p99_ms']}ms", flush=True)

        # 3. Concurrent prefill while 4 clients decode (measure p99 ITL & decode throughput lost %)
        # Baseline 4-client decode (no prefill)
        t_b4 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            b4 = [f.result() for f in [ex.submit(_stream_chat, PROMPTS[i], 96, f"t{i}") for i in range(4)]]
        b4_agg = sum(r["n_chunks"] for r in b4) / (time.perf_counter() - t_b4)

        filler = "The ocean currents carry thermal energy across hemispheres and influence coastal weather patterns over centuries. "
        long_prompt = (filler * 80) + "\nSummarize the main idea in one sentence."
        t_cp0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            dec_futs = [ex.submit(_stream_chat, PROMPTS[i], 96, f"t{i}") for i in range(4)]
            time.sleep(0.3)
            pf_fut = ex.submit(_stream_chat, long_prompt, 32, "t_pf")
            dec_res = [f.result() for f in dec_futs]
            pf_res = pf_fut.result()
        cp_wall = max(r["t_end"] for r in dec_res) - min(r["t_start"] for r in dec_res)
        cp_agg = sum(r["n_chunks"] for r in dec_res) / cp_wall
        cp_itls = [x for r in dec_res for x in r["itls_ms"]]
        p99_itl = round(float(np.percentile(cp_itls, 99)), 2)
        max_itl = round(float(max(cp_itls)), 2)
        tp_loss_pct = round(100.0 * max(0.0, b4_agg - cp_agg) / max(b4_agg, 1e-6), 2)
        res["concurrent_prefill_under_4_decode"] = {
            "baseline_4dec_agg_tok_s": round(b4_agg, 2),
            "under_prefill_4dec_agg_tok_s": round(cp_agg, 2),
            "decode_throughput_lost_pct": tp_loss_pct,
            "prefill_client_ttft_ms": pf_res["ttft_ms"],
            "itl_p50_ms": round(float(np.percentile(cp_itls, 50)), 2),
            "itl_p95_ms": round(float(np.percentile(cp_itls, 95)), 2),
            "itl_p99_ms": p99_itl,
            "itl_max_ms": max_itl,
            "p99_itl_le_600ms": p99_itl <= 600.0,
        }
        print(f"[Concurrent prefill] p99_itl={p99_itl}ms max_itl={max_itl}ms tp_loss={tp_loss_pct}%", flush=True)

        # 4. Oversubscription queueing (10 clients > 8 slots -> all 10 succeed cleanly)
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            q10 = [f.result() for f in [ex.submit(_stream_chat, PROMPTS[i % 8], 16, f"t{i%4}") for i in range(10)]]
        res["oversub_10_clients_all_ok"] = all(r["n_chunks"] > 0 for r in q10)

        st_end = _get_json("/admin/status")
        res["end_status"] = st_end
        res["zero_kv_leak"] = (st_end["kv_blocks_free"] == st0["kv_blocks_free"] and st_end["free_slots"] == 8)
    finally:
        t_stop = time.perf_counter()
        subprocess.run(["docker", "stop", "-t", "60", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        proc.wait(timeout=90)
        res["stop_s"] = round(time.perf_counter() - t_stop, 2)
        logf.close()

    pids_empty = all(
        not Path(f"/proc/driver/tenstorrent/{i}/pids").read_text().strip()
        for i in range(4) if Path(f"/proc/driver/tenstorrent/{i}/pids").exists()
    )
    alloc_warns = LOG.read_text().count("allocator.cpp:110")
    res["pids_empty"] = pids_empty
    res["alloc_warns"] = alloc_warns
    res["all_pass"] = bool(
        res["concurrent_8"]["exact_8_of_8"]
        and res["concurrent_prefill_under_4_decode"]["p99_itl_le_600ms"]
        and res["oversub_10_clients_all_ok"]
        and res["zero_kv_leak"]
        and pids_empty
        and alloc_warns == 0
    )
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
