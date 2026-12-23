#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Real endpointmaxxing (emx v0.3.6 + f3febdc) end-to-end launch + routing + default-ctx + SIGTERM gate."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict

ROOT = Path("/home/ttuser/work/nemochonk")
EMX_REPO = Path("/home/ttuser/work/upstream/endpointmaxxing")
EMX = Path.home() / ".local" / "bin" / "emx"
EMX_HOME = Path("/home/ttuser/work/scratch/emx_m1_test")
OUT_JSON = ROOT / "raw" / "ttmx_emx_m1_gate.json"


def check_pids_empty() -> bool:
    for i in range(4):
        p = Path(f"/proc/driver/tenstorrent/{i}/pids")
        if p.exists() and p.read_text().strip():
            return False
    return True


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


def write_minimal_gguf(path: Path) -> None:
    """Write a minimal valid GGUF v3 header with general.architecture='llama' for emx route test."""
    k = b"general.architecture"
    v = b"llama"
    hdr = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
    kv = struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v
    path.write_bytes(hdr + kv)


def main() -> int:
    assert check_pids_empty(), "ABORT: device pids non-empty before emx e2e gate!"
    assert EMX.is_file(), f"Missing emx binary at {EMX}"

    emx_commit = subprocess.check_output(["git", "-C", str(EMX_REPO), "rev-parse", "HEAD"], text=True).strip()
    emx_sha256 = hashlib.sha256(EMX.read_bytes()).hexdigest()

    shutil.rmtree(EMX_HOME, ignore_errors=True)
    EMX_HOME.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["EMX_HOME"] = str(EMX_HOME)

    src_dir = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    assert src_dir.is_dir(), f"Missing model dir {src_dir}"

    results: Dict[str, Any] = {
        "stage": "TTMX Real emx f3febdc E2E Gate",
        "emx_commit": emx_commit,
        "emx_binary_sha256": emx_sha256,
        "emx_home": str(EMX_HOME),
    }
    gw_proc = None
    try:
        # 1. Validate & register ttmx manifest
        run_emx(["engine", "validate", str(ROOT / "deploy" / "emx" / "ttmx.yaml")], env)
        results["validate_pass"] = True
        run_emx(["engine", "add", str(ROOT / "deploy" / "emx" / "ttmx.yaml"), "--trust"], env)

        # 1b. Check (a): `emx route` for an unpinned GGUF must NOT mark ttmx compatible or select it
        dummy_gguf = EMX_HOME / "dummy.gguf"
        write_minimal_gguf(dummy_gguf)
        route_res = run_emx(["--json", "route", str(dummy_gguf)], env, check=False)
        route_data = json.JSONDecoder().raw_decode(route_res.stdout.lstrip())[0] if route_res.stdout.strip() else {}
        cands = route_data.get("candidates", route_data if isinstance(route_data, list) else [])
        ttmx_cand = next((c for c in cands if c.get("engine") == "ttmx"), None)
        picked = route_data.get("engine", "") if isinstance(route_data, dict) else ""
        unpinned_gguf_ok = (ttmx_cand is not None and not ttmx_cand.get("compatible", True) and picked != "ttmx")
        results["unpinned_gguf_route_check"] = {
            "ttmx_candidate": ttmx_cand,
            "picked_engine": picked,
            "passed": unpinned_gguf_ok,
        }
        print(f"Check (a) unpinned GGUF route: ttmx_cand={ttmx_cand}, picked={picked!r}, passed={unpinned_gguf_ok}", flush=True)

        # 2. Check (b): Register raw NemoChonk dir with NO --ctx flag (must default to 33024)
        run_emx(
            [
                "model", "add", "nemochonk", str(src_dir),
                "--engine", "ttmx",
                "--devices", "4",
                "--var", "cache=/home/ttuser/work/scratch/nemochonk_tt_cache",
                "--var", "k1_cache=/home/ttuser/work/scratch/nemochonk_k1_cache",
                "--var", "kernel_cache=/home/ttuser/work/scratch/tt_metal_cache",
            ],
            env,
        )

        # 3. Start emx gateway (`emx serve`) on 127.0.0.1:17777
        gw_port = 17777
        gw_proc = subprocess.Popen(
            [str(EMX), "serve", "--host", "127.0.0.1", "--port", str(gw_port)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/health", timeout=1.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("emx gateway did not become healthy")

        # 4. Launch ttmx via `emx ensure nemochonk`
        t0 = time.perf_counter()
        run_emx(["ensure", "nemochonk"], env)
        results["ensure_s"] = round(time.perf_counter() - t0, 2)

        # 5. Query /v1/models through emx gateway and verify default context (33024) + slots discovery
        with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/v1/models", timeout=10.0) as r:
            models_resp = json.loads(r.read().decode())
        results["gateway_models"] = models_resp
        m0 = next((m for m in models_resp.get("data", []) if m.get("id") == "nemochonk"), {})
        emx_meta = m0.get("emx", {})
        ctx_reported = m0.get("context_length") or m0.get("max_model_len") or emx_meta.get("context")
        slots_reported = emx_meta.get("concurrency")
        slots_ok = (
            (slots_reported == 1)
            or (isinstance(slots_reported, dict) and slots_reported.get("serves") == 1 and slots_reported.get("parallel") == 1)
        )
        results["discovery_check"] = {
            "context_reported": ctx_reported,
            "expected_default_context": 33024,
            "slots_reported": slots_reported,
            "context_ok": (ctx_reported == 33024),
            "slots_ok": slots_ok,
        }
        print(f"Check (b) /v1/models discovery (no --ctx): context={ctx_reported}, slots={slots_reported}", flush=True)

        # 6. Send chat completion through emx gateway
        req = urllib.request.Request(
            f"http://127.0.0.1:{gw_port}/v1/chat/completions",
            data=json.dumps({
                "model": "nemochonk",
                "reasoning_effort": "medium", "messages": [{"role": "user", "content": "What is 2 + 2? Answer in one short sentence."}],
                "max_tokens": 64,
                "temperature": 0.0,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_c0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120.0) as r:
            chat_resp = json.loads(r.read().decode())
        chat_ms = round((time.perf_counter() - t_c0) * 1000.0, 1)
        content = chat_resp["choices"][0]["message"].get("content", "")
        reasoning = chat_resp["choices"][0]["message"].get("reasoning_content", "")
        results["gateway_chat"] = {
            "status": 200,
            "wall_ms": chat_ms,
            "usage": chat_resp.get("usage", {}),
            "content_preview": content[:200],
            "reasoning_preview": reasoning[:200],
            "non_empty": bool(content.strip() or reasoning.strip()),
        }
        print(f"emx gateway chat OK ({chat_ms} ms): content={content[:120]!r}", flush=True)

        # 7. Clean SIGTERM stop via `emx stop nemochonk`
        t_s0 = time.perf_counter()
        stop_res = run_emx(["stop", "nemochonk"], env)
        stop_s = round(time.perf_counter() - t_s0, 2)
        results["stop_s"] = stop_s
        results["stop_rc"] = stop_res.returncode

    finally:
        if gw_proc is not None:
            gw_proc.terminate()
            try:
                gw_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                gw_proc.kill()
        time.sleep(2.0)

    pids_ok = check_pids_empty()
    logs = list((EMX_HOME / "state" / "logs").glob("*.log"))
    alloc_warns = sum(p.read_text(errors="replace").count("allocator.cpp:110") for p in logs)
    reset_mentions = sum(p.read_text(errors="replace").count("tt-smi -r") for p in logs)
    results["safety"] = {
        "pids_empty": pids_ok,
        "allocator_warnings": alloc_warns,
        "reset_mentions": reset_mentions,
        "log_files": [str(p) for p in logs],
    }
    all_pass = (
        results.get("validate_pass", False)
        and results.get("unpinned_gguf_route_check", {}).get("passed", False)
        and results.get("discovery_check", {}).get("context_ok", False)
        and results.get("discovery_check", {}).get("slots_ok", False)
        and results.get("gateway_chat", {}).get("non_empty", False)
        and results.get("stop_rc", 1) == 0
        and results.get("stop_s", 999) < 60.0
        and pids_ok
        and alloc_warns == 0
    )
    results["all_pass"] = all_pass
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n=== REAL EMX f3febdc E2E GATE PASS: {all_pass} (stop_s={results.get('stop_s')}, pids_empty={pids_ok}, alloc_warns={alloc_warns}) ===", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
