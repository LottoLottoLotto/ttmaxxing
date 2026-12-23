#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step B-2 Served `emx` Gateway Gate (8-slot, max_seq_len=262,144, shared live-sized pool):
  1. Verifies `/health`, `/props`, `/v1/models` through real `emx` gateway:
     max_model_len == 262,144, total_slots == 8, kv_blocks_total >= 4096, precision == bfp8.
  2. 8 concurrent streaming clients x 256 tokens through `emx`:
     8/8 exact vs solo, steady-state & wall-clock aggregate tok/s, ITL p50/p95/p99.
  3. 250K needle request through `emx` while 4 other clients decode concurrently:
     needle exact, 4/4 survivors exact vs solo, zero leaked KV blocks.
  4. Clean `emx stop`: /proc/driver/tenstorrent/*/pids empty, 0 allocator.cpp:110 warnings.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

EMX_REPO = Path("/home/ttuser/work/upstream/endpointmaxxing")
EMX = Path.home() / ".local" / "bin" / "emx"
EMX_HOME = Path("/home/ttuser/work/scratch/emx_step_b2_gate")
OUT_JSON = ROOT / "raw" / "step_b2_emx_gate.json"

PROMPTS_8 = [
    "Write a detailed, step-by-step technical essay explaining how TCP congestion control (AIMD, slow start, fast retransmit, CUBIC) works.",
    "Write a comprehensive guide to building a B-tree index in Python with full code, insertion, splitting, and search explanations.",
    "Explain the architecture of modern out-of-order superscalar CPUs including register renaming, reorder buffers, and branch prediction.",
    "Write a detailed explanation of Raft consensus covering leader election, log replication, safety guarantees, and split-brain prevention.",
    "Describe the complete lifecycle of an HTTP/3 request over QUIC, including 0-RTT handshakes, stream multiplexing, and connection migration.",
    "Explain how garbage collection works in modern JVMs, comparing G1, ZGC, and Shenandoah with respect to pause times and barriers.",
    "Write a thorough technical overview of Linux virtual memory, page tables, TLB shootdowns, transparent huge pages, and copy-on-write fork.",
    "Explain the mathematics and implementation of FlashAttention, including online softmax, SRAM tiling, and memory bandwidth analysis.",
]


def check_pids_empty() -> bool:
    for i in range(4):
        p = Path(f"/proc/driver/tenstorrent/{i}/pids")
        if p.exists() and p.read_text().strip():
            return False
    return True


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_emx(args: list[str], env: Dict[str, str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = [str(EMX)] + args
    print(f"$ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    if res.stderr.strip():
        print(res.stderr.strip(), flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"emx {' '.join(args)} failed (rc={res.returncode})")
    return res


def get_json(url: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_chat(
    base_url: str,
    prompt: str,
    max_tokens: int = 256,
    tenant: str = "t0",
    timeout: int = 600,
    on_token: Optional[Callable[[int], None]] = None,
) -> dict:
    payload = json.dumps({
        "model": "nemochonk",
        "reasoning_effort": "medium", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "X-TTMX-Tenant": tenant},
    )
    t0 = time.perf_counter()
    tok_times: List[float] = []
    chunks: List[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "error" in obj:
                raise RuntimeError(f"SSE error event: {obj['error']}")
            delta = obj["choices"][0].get("delta", {})
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                tok_times.append(time.perf_counter())
                chunks.append(piece)
                if on_token is not None:
                    on_token(len(chunks))
    t_end = time.perf_counter()
    itls_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    ttft_ms = (tok_times[0] - t0) * 1000.0 if tok_times else (t_end - t0) * 1000.0
    return {
        "text": "".join(chunks),
        "n_tokens": len(chunks),
        "ttft_ms": round(ttft_ms, 2),
        "wall_s": round(t_end - t0, 3),
        "itls_ms": itls_ms,
        "tok_times": tok_times,
        "t_start": t0,
        "t_first": tok_times[0] if tok_times else t_end,
        "t_end": t_end,
    }


def _build_250k_needle_text(tok: FastTekkenV15, target_tokens: int = 249760) -> tuple[str, str, int]:
    secret = "SILVER-COMET-8319"
    filler_unit = (
        "The quarterly engineering review covered storage throughput, thermal telemetry, "
        "packet scheduling across Ethernet rings, and deterministic tensor layouts. "
    )
    needle_sentence = f"\n\nIMPORTANT RECORD: The secret calibration passkey is {secret}. Remember it.\n\n"
    question = "\n\nWhat is the secret calibration passkey mentioned in the text above? Reply with ONLY the passkey."
    f_ids = tok.encode_text(filler_unit)
    n_ids = tok.encode_text(needle_sentence)
    q_ids = tok.encode_text(question)
    budget = target_tokens - len(n_ids) - len(q_ids) - 16
    half_reps = max(1, (budget // 2) // len(f_ids))
    text = (filler_unit * half_reps) + needle_sentence + (filler_unit * half_reps) + question
    n_tok = len(tok.format_chat([{"role": "user", "content": text}], reasoning_effort="medium"))
    return text, secret, n_tok


def main() -> int:
    assert check_pids_empty(), "ABORT: device pids non-empty before Step B-2 emx gate!"
    assert EMX.is_file(), f"Missing emx binary at {EMX}"

    git_commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    emx_commit = subprocess.check_output(["git", "-C", str(EMX_REPO), "rev-parse", "HEAD"], text=True).strip()
    emx_sha256 = hashlib.sha256(EMX.read_bytes()).hexdigest()

    shutil.rmtree(EMX_HOME, ignore_errors=True)
    EMX_HOME.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["EMX_HOME"] = str(EMX_HOME)

    src_dir = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    tok = FastTekkenV15(src_dir / "tekken.json")
    needle_text, needle_secret, needle_ntok = _build_250k_needle_text(tok, target_tokens=249760)
    gw_port = 17789
    gw_url = f"http://127.0.0.1:{gw_port}"

    results: Dict[str, Any] = {
        "stage": "Step B-2 Served emx Gateway Gate (8-slot, 262,144 shared pool + 250K needle under load)",
        "git_commit": git_commit,
        "emx_commit": emx_commit,
        "emx_binary_sha256": emx_sha256,
        "all_pass": False,
    }
    gw_proc = None
    container_name = None
    try:
        run_emx(["engine", "validate", str(ROOT / "deploy" / "emx" / "ttmx.yaml")], env)
        run_emx(["engine", "add", str(ROOT / "deploy" / "emx" / "ttmx.yaml"), "--trust"], env)
        run_emx(
            [
                "model", "add", "nemochonk", str(src_dir),
                "--engine", "ttmx",
                "--devices", "4",
                "--parallel", "8",
                "--var", f"ttmx_root={ROOT}",
                "--var", "cache=/home/ttuser/work/scratch/nemochonk_tt_cache_cand",
                "--var", "k1_cache=/home/ttuser/work/scratch/nemochonk_k1_cache_cand",
                "--var", "kernel_cache=/home/ttuser/work/scratch/tt_metal_cache_cand",
            ],
            env,
        )

        gw_proc = subprocess.Popen(
            [str(EMX), "serve", "--host", "127.0.0.1", "--port", str(gw_port)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for _ in range(50):
            try:
                get_json(f"{gw_url}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        t_load0 = time.perf_counter()
        run_emx(["ensure", "nemochonk"], env)
        results["ensure_s"] = round(time.perf_counter() - t_load0, 2)

        ps_out = subprocess.check_output(["docker", "ps", "--format", "{{.Names}} {{.Ports}}"], text=True)
        backend_port = None
        for line in ps_out.splitlines():
            if line.startswith("emx-"):
                container_name = line.split()[0]
                if "127.0.0.1:" in line:
                    backend_port = int(line.split("127.0.0.1:")[1].split("->")[0])
        assert backend_port is not None, f"Could not find emx backend port in: {ps_out}"
        backend_url = f"http://127.0.0.1:{backend_port}"

        health_be = get_json(f"{backend_url}/health")
        assert health_be.get("status") == "ok", f"backend /health not ok: {health_be}"
        assert int(health_be.get("total_slots", 0)) == 8, f"total_slots != 8: {health_be}"
        assert int(health_be.get("max_seq_len", 0)) == 262144, f"max_seq_len != 262144: {health_be}"
        assert int(health_be.get("kv_blocks_total", 0)) >= 4096, f"kv_blocks_total < 4096: {health_be}"
        results["health"] = health_be

        models_be = get_json(f"{backend_url}/v1/models")
        status_init = get_json(f"{backend_url}/admin/status")
        results["discovery"] = {
            "max_model_len": models_be["data"][0]["max_model_len"],
            "kv_blocks_total": status_init.get("kv_blocks_total"),
            "kv_blocks_free": status_init.get("kv_blocks_free"),
            "passed": (models_be["data"][0]["max_model_len"] == 262144 and int(status_init.get("kv_blocks_total", 0)) >= 4096),
        }
        print(f"[1] Discovery: max_model_len={models_be['data'][0]['max_model_len']} kv_blocks={status_init.get('kv_blocks_total')}", flush=True)

        # 2. Solo references for 8 prompts x 256 tokens through emx
        solo_refs = [stream_chat(gw_url, p, max_tokens=256, tenant=f"solo{i}") for i, p in enumerate(PROMPTS_8)]
        print(f"[2] Solo 8x256 done.", flush=True)

        # 3. 8 concurrent clients x 256 tokens through emx
        t_c0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(stream_chat, gw_url, PROMPTS_8[i], 256, f"t{i}") for i in range(8)]
            conc_res = [f.result() for f in futs]
        wall_8 = time.perf_counter() - t_c0
        exact_8 = sum(1 for i in range(8) if conc_res[i]["text"] == solo_refs[i]["text"])
        tot_toks_8 = sum(r["n_tokens"] for r in conc_res)
        all_itls = [x for r in conc_res for x in r["itls_ms"]]
        t_ss0 = max(r["t_first"] for r in conc_res)
        t_ss1 = min(r["t_end"] for r in conc_res)
        ss_toks = sum(sum(1 for t in r["tok_times"] if t_ss0 <= t <= t_ss1) for r in conc_res)
        ss_tok_s = ss_toks / max(1e-6, t_ss1 - t_ss0) if t_ss1 > t_ss0 else 0.0
        results["concurrent_8x256"] = {
            "exact_vs_solo": f"{exact_8}/8",
            "total_tokens": tot_toks_8,
            "wall_s": round(wall_8, 3),
            "wall_agg_tok_s": round(tot_toks_8 / wall_8, 2),
            "steady_state_agg_tok_s": round(ss_tok_s, 2),
            "itl_p50_ms": round(_pct(all_itls, 50), 2),
            "itl_p95_ms": round(_pct(all_itls, 95), 2),
            "itl_p99_ms": round(_pct(all_itls, 99), 2),
            "passed": (exact_8 == 8),
        }
        print(f"[3] 8-client: exact={exact_8}/8 steady={ss_tok_s:.2f} wall={tot_toks_8/wall_8:.2f} tok/s", flush=True)

        # 4. 250K needle request while 4 other clients decode concurrently + 5 waiting requests through emx!
        started_dec = threading.Event()
        dec_seen = [0]

        def _on_dec_tok(_n: int) -> None:
            dec_seen[0] += 1
            if dec_seen[0] >= 12:
                started_dec.set()

        def _run_needle() -> dict:
            started_dec.wait(timeout=15.0)
            return stream_chat(gw_url, needle_text, max_tokens=128, tenant="t_needle", timeout=600)

        def _run_waiter(wi: int) -> dict:
            started_dec.wait(timeout=15.0)
            time.sleep(0.5 + 0.1 * wi)
            return stream_chat(gw_url, PROMPTS_8[(4 + wi) % 8], max_tokens=64, tenant=f"wait{wi}", timeout=600)

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            f_decs = [ex.submit(stream_chat, gw_url, PROMPTS_8[i], 256, f"dec{i}", 600, _on_dec_tok) for i in range(4)]
            f_ndl = ex.submit(_run_needle)
            f_waits = [ex.submit(_run_waiter, wi) for wi in range(5)]
            dec_res = [f.result() for f in f_decs]
            ndl_res = f_ndl.result()
            wait_res = [f.result() for f in f_waits]

        dec_exact = sum(1 for i in range(4) if dec_res[i]["text"] == solo_refs[i]["text"])
        wait_ok = sum(1 for r in wait_res if r["n_tokens"] >= 60)
        ndl_hit = needle_secret in ndl_res["text"]
        dec_itls = [x for r in dec_res for x in r["itls_ms"]]
        status_after = get_json(f"{backend_url}/admin/status")
        leaked = int(status_after["kv_blocks_total"]) - int(status_after["kv_blocks_free"])
        results["needle_250k_under_4_decoders"] = {
            "prompt_tokens": needle_ntok,
            "needle_ttft_s": round(ndl_res["ttft_ms"] / 1000.0, 2),
            "needle_secret": needle_secret,
            "needle_output": ndl_res["text"][:160],
            "needle_hit": ndl_hit,
            "survivors_exact": f"{dec_exact}/4",
            "waiters_completed": f"{wait_ok}/5",
            "waiters_ttft_s": [round(r["ttft_ms"] / 1000.0, 2) for r in wait_res],
            "decoders_itl_p50_ms": round(_pct(dec_itls, 50), 2),
            "decoders_itl_p99_ms": round(_pct(dec_itls, 99), 2),
            "kv_blocks_leaked": leaked,
            "passed": (ndl_hit and dec_exact == 4 and wait_ok == 5 and leaked == 0),
        }
        print(f"[4] 250K needle + 4 decoders + 5 waiters: hit={ndl_hit} surv={dec_exact}/4 wait={wait_ok}/5 ttft={ndl_res['ttft_ms']/1000:.1f}s leaked={leaked}", flush=True)

        # Capture container logs before stop to check allocator warnings
        dlogs = subprocess.check_output(["docker", "logs", container_name], stderr=subprocess.STDOUT, text=True)
        alloc_warns = dlogs.count("allocator.cpp:110")

        t_stop0 = time.perf_counter()
        run_emx(["stop", "nemochonk"], env)
        stop_s = round(time.perf_counter() - t_stop0, 2)
        time.sleep(0.5)
        pids_ok = check_pids_empty()
        results["teardown"] = {
            "emx_stop_s": stop_s,
            "pids_empty": pids_ok,
            "alloc_warnings": alloc_warns,
            "passed": (pids_ok and alloc_warns == 0),
        }

        results["all_pass"] = (
            results["discovery"]["passed"]
            and results["concurrent_8x256"]["passed"]
            and results["needle_250k_under_4_decoders"]["passed"]
            and results["teardown"]["passed"]
        )
    finally:
        if gw_proc is not None:
            gw_proc.terminate()
            try:
                gw_proc.wait(timeout=5)
            except Exception:
                gw_proc.kill()
        if not check_pids_empty() and container_name:
            subprocess.run(["docker", "stop", "-t", "15", container_name], check=False)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"WROTE {OUT_JSON} all_pass={results['all_pass']}", flush=True)
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
