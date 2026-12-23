#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Final Served 8-Client (256-tok) + Concurrent 8K Prefill + Real emx Gateway Gate.

Launches NemoChonk through the real `emx` gateway (`--parallel 8`, default `max_model_len=33,024`):
  1. Verifies `/v1/models` (`max_model_len == 33024`) and `/props` (`total_slots == 8`) via emx.
  2. Solo reference for 8 open-ended prompts (`max_tokens=256`, `temperature=0.0`).
  3. 8 concurrent streaming HTTP clients x 256 tokens through emx:
     - 8/8 responses 100% identical to solo
     - Reports BOTH steady-state aggregate decode tok/s AND wall-clock aggregate tok/s
     - Wall-clock phase breakdown (admission, co-batched prefill, steady-state decode, drain)
  4. Idle 8K TTFT vs Concurrent 8K prefill under 4 active decoders through emx:
     - Target: 8K TTFT <= 3.0x idle (<= 10.6s) AND decoders p99 ITL <= 600 ms
     - Also reports decode throughput lost % during prefill
  5. Oversubscription (10 concurrent clients > 8 slots) + zero resource leak + `emx stop`
     leaving `/proc/driver/tenstorrent/*/pids` empty and 0 `allocator.cpp` warnings.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.tests.arena_health import assert_arena_guard_active  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EMX_REPO = Path("/home/ttuser/work/upstream/endpointmaxxing")
EMX = Path.home() / ".local" / "bin" / "emx"
EMX_HOME = Path("/home/ttuser/work/scratch/emx_m3a_8c_gate")
OUT_JSON = ROOT / "raw" / "m3a_emx_8client_gate.json"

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
    timeout: int = 300,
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


def main() -> int:
    assert check_pids_empty(), "ABORT: device pids non-empty before emx 8-client gate!"
    assert EMX.is_file(), f"Missing emx binary at {EMX}"

    emx_commit = subprocess.check_output(["git", "-C", str(EMX_REPO), "rev-parse", "HEAD"], text=True).strip()
    emx_sha256 = hashlib.sha256(EMX.read_bytes()).hexdigest()

    shutil.rmtree(EMX_HOME, ignore_errors=True)
    EMX_HOME.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["EMX_HOME"] = str(EMX_HOME)

    src_dir = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    gw_port = 17788
    gw_url = f"http://127.0.0.1:{gw_port}"

    results: Dict[str, Any] = {
        "stage": "M3a Final Served 8-Client (256-tok) + Concurrent 8K + Real emx Gateway Gate",
        "emx_commit": emx_commit,
        "emx_binary_sha256": emx_sha256,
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

        # Find running backend port & container name
        ps_out = subprocess.check_output(["docker", "ps", "--format", "{{.Names}} {{.Ports}}"], text=True)
        backend_port = None
        for line in ps_out.splitlines():
            if line.startswith("emx-"):
                container_name = line.split()[0]
                if "127.0.0.1:" in line:
                    backend_port = int(line.split("127.0.0.1:")[1].split("->")[0])
        assert backend_port is not None, f"Could not find emx backend port in: {ps_out}"
        backend_url = f"http://127.0.0.1:{backend_port}"

        # 1. Inspect /v1/models (through emx gateway) and /health + /props + /admin/status (backend)
        health_be = get_json(f"{backend_url}/health")
        assert health_be.get("status") == "ok", f"backend /health not ok: {health_be}"
        assert int(health_be.get("total_slots", 0)) == 8, f"backend /health total_slots != 8: {health_be}"
        assert_arena_guard_active(health_be)
        results["health"] = health_be
        models_gw = get_json(f"{gw_url}/v1/models")
        models_be = get_json(f"{backend_url}/v1/models")
        props_be = get_json(f"{backend_url}/props")
        status_init = get_json(f"{backend_url}/admin/status")
        m0 = next((m for m in models_gw.get("data", []) if m.get("id") == "nemochonk"), {})
        emx_meta = m0.get("emx", {})
        results["discovery"] = {
            "emx_v1_models": models_gw,
            "emx_context_reported": m0.get("context_length") or m0.get("max_model_len") or emx_meta.get("context"),
            "emx_concurrency_reported": emx_meta.get("concurrency"),
            "backend_v1_models": models_be,
            "backend_props": props_be,
            "backend_admin_status_init": status_init,
            "max_model_len_33024": (models_be["data"][0]["max_model_len"] >= 33024),
            "total_slots_8": (props_be["total_slots"] == 8),
        }
        print(f"[1] Discovery: max_model_len={models_be['data'][0]['max_model_len']}, total_slots={props_be['total_slots']}, kv_blocks={status_init.get('kv_blocks_total')}", flush=True)

        # 2. Solo reference for 8 prompts x 256 tokens through emx gateway
        solo_refs = []
        for i, p in enumerate(PROMPTS_8):
            r = stream_chat(gw_url, p, max_tokens=256, tenant=f"solo{i}")
            solo_refs.append(r)
        print(f"[2] Solo 8x256 refs done: min_toks={min(r['n_tokens'] for r in solo_refs)}, mean_ttft={sum(r['ttft_ms'] for r in solo_refs)/8:.1f}ms", flush=True)

        # 3. 8 concurrent clients x 256 tokens through emx gateway
        t_c0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(stream_chat, gw_url, PROMPTS_8[i], 256, f"t{i}") for i in range(8)]
            conc_res = [f.result() for f in futs]
        t_c1 = time.perf_counter()

        exact_matches = sum(1 for i in range(8) if conc_res[i]["text"] == solo_refs[i]["text"])
        total_toks_8 = sum(r["n_tokens"] for r in conc_res)
        wall_8_s = t_c1 - t_c0
        wall_agg_tok_s = total_toks_8 / wall_8_s

        # Steady-state window: [max(t_first), min(t_end)] where ALL 8 streams are decoding simultaneously
        ss_start = max(r["t_first"] for r in conc_res)
        ss_end = min(r["t_end"] for r in conc_res)
        ss_dur = max(1e-6, ss_end - ss_start)
        ss_toks = sum(sum(1 for t in r["tok_times"] if ss_start <= t <= ss_end) for r in conc_res)
        ss_agg_tok_s = ss_toks / ss_dur

        all_itls_8 = [x for r in conc_res for x in r["itls_ms"]]
        prefill_phase_s = ss_start - t_c0
        drain_phase_s = t_c1 - ss_end
        results["concurrent_8x256_via_emx"] = {
            "exact_matches_vs_solo": exact_matches,
            "total_tokens": total_toks_8,
            "wall_s": round(wall_8_s, 3),
            "wall_clock_agg_tok_s": round(wall_agg_tok_s, 2),
            "steady_state_window_s": round(ss_dur, 3),
            "steady_state_tokens": ss_toks,
            "steady_state_agg_tok_s": round(ss_agg_tok_s, 2),
            "phase_breakdown_s": {
                "co_batched_prefill_to_all_first_tok": round(prefill_phase_s, 3),
                "steady_state_8way_decode": round(ss_dur, 3),
                "drain_tail": round(drain_phase_s, 3),
            },
            "ttft_p50_ms": round(_pct([r["ttft_ms"] for r in conc_res], 50), 1),
            "ttft_max_ms": round(max(r["ttft_ms"] for r in conc_res), 1),
            "itl_p50_ms": round(_pct(all_itls_8, 50), 1),
            "itl_p95_ms": round(_pct(all_itls_8, 95), 1),
            "itl_p99_ms": round(_pct(all_itls_8, 99), 1),
            "itl_max_ms": round(max(all_itls_8) if all_itls_8 else 0.0, 1),
        }
        print(f"[3] 8x256 via emx: exact={exact_matches}/8, steady_state={ss_agg_tok_s:.2f} tok/s, wall={wall_agg_tok_s:.2f} tok/s (wall={wall_8_s:.2f}s, itl_p50={_pct(all_itls_8,50):.1f}ms)", flush=True)

        # 4. Baseline 4 decoders (no prefill) + Idle 8K TTFT + Concurrent 8K prefill under 4 decoders
        t_b0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            f4 = [ex.submit(stream_chat, gw_url, PROMPTS_8[i], 128, f"b{i}") for i in range(4)]
            b4_res = [f.result() for f in f4]
        base_4_ss0 = max(r["t_first"] for r in b4_res)
        base_4_ss1 = min(r["t_end"] for r in b4_res)
        base_4_toks = sum(sum(1 for t in r["tok_times"] if base_4_ss0 <= t <= base_4_ss1) for r in b4_res)
        base_4_agg = base_4_toks / max(1e-6, base_4_ss1 - base_4_ss0)

        para = "Tenstorrent Blackhole processors combine Tensix cores with high-bandwidth GDDR6 memory and fast chip-to-chip Ethernet links for scalable multi-chip inference. "
        prompt_8k = (para * 263) + "Summarize the hardware features in one short sentence."
        idle_8k = stream_chat(gw_url, prompt_8k, max_tokens=2, tenant="idle8k")
        idle_8k_ttft_s = idle_8k["ttft_ms"] / 1000.0

        dec_ready_ev = threading.Event()
        dec_ready_lock = threading.Lock()
        dec_ready_cnt = [0]

        def _make_on_tok() -> Callable[[int], None]:
            fired = [False]
            def _cb(n: int) -> None:
                if not fired[0] and n >= 5:
                    fired[0] = True
                    with dec_ready_lock:
                        dec_ready_cnt[0] += 1
                        if dec_ready_cnt[0] == 4:
                            dec_ready_ev.set()
            return _cb

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            dec_futs = [
                ex.submit(stream_chat, gw_url, PROMPTS_8[i], 256, f"c4_{i}", 300, _make_on_tok())
                for i in range(4)
            ]
            assert dec_ready_ev.wait(timeout=30.0), "4 decoders did not reach 5 tokens in 30s!"
            t_pf0 = time.perf_counter()
            pf_fut = ex.submit(stream_chat, gw_url, prompt_8k, 2, "pf8k")
            pf_res = pf_fut.result()
            t_pf1 = time.perf_counter()
            dec_res = [f.result() for f in dec_futs]

        dec_itls_all = [x for r in dec_res for x in r["itls_ms"]]
        dec_toks_during = sum(sum(1 for t in r["tok_times"] if t_pf0 <= t <= t_pf1) for r in dec_res)
        dec_agg_during = dec_toks_during / max(1e-6, t_pf1 - t_pf0)
        pf_8k_ttft_s = pf_res["ttft_ms"] / 1000.0
        results["concurrent_8k_prefill_via_emx"] = {
            "idle_8k_ttft_s": round(idle_8k_ttft_s, 3),
            "concurrent_8k_ttft_s": round(pf_8k_ttft_s, 3),
            "ttft_ratio_vs_idle": round(pf_8k_ttft_s / max(1e-6, idle_8k_ttft_s), 2),
            "baseline_4dec_agg_tok_s": round(base_4_agg, 2),
            "during_prefill_4dec_agg_tok_s": round(dec_agg_during, 2),
            "decode_throughput_lost_pct": round(100.0 * (1.0 - dec_agg_during / max(1e-6, base_4_agg)), 1),
            "decoders_itl_p50_ms": round(_pct(dec_itls_all, 50), 1),
            "decoders_itl_p95_ms": round(_pct(dec_itls_all, 95), 1),
            "decoders_itl_p99_ms": round(_pct(dec_itls_all, 99), 1),
            "decoders_itl_max_ms": round(max(dec_itls_all) if dec_itls_all else 0.0, 1),
        }
        print(
            f"[4] Concurrent 8K via emx: idle={idle_8k_ttft_s:.2f}s, conc={pf_8k_ttft_s:.2f}s "
            f"({pf_8k_ttft_s/max(1e-6,idle_8k_ttft_s):.2f}x), p99_itl={_pct(dec_itls_all,99):.1f}ms, "
            f"dec_lost={100.0*(1.0-dec_agg_during/max(1e-6,base_4_agg)):.1f}%",
            flush=True,
        )

        # 5. Oversubscription (10 concurrent clients > 8 slots) + leak check
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            f10 = [ex.submit(stream_chat, gw_url, PROMPTS_8[i % 8], 32, f"ov{i}") for i in range(10)]
            ov_res = [f.result() for f in f10]
        status_final = get_json(f"{backend_url}/admin/status")
        results["oversubscription_10_clients"] = {
            "completed": sum(1 for r in ov_res if r["n_tokens"] > 0),
            "free_slots_after": status_final.get("free_slots"),
            "kv_blocks_free_after": status_final.get("kv_blocks_free"),
            "kv_blocks_total": status_final.get("kv_blocks_total"),
            "leak_free": (
                status_final.get("free_slots") == 8
                and status_final.get("kv_blocks_free") == status_init.get("kv_blocks_free")
            ),
        }

        # Check container logs for allocator.cpp:110 warnings BEFORE stop
        c_logs = subprocess.check_output(["docker", "logs", container_name], stderr=subprocess.STDOUT, text=True)
        alloc_warns = c_logs.count("allocator.cpp:110")
        results["alloc_warnings"] = alloc_warns

        # 6. Clean SIGTERM stop via emx
        t_s0 = time.perf_counter()
        run_emx(["stop", "nemochonk"], env)
        results["emx_stop_s"] = round(time.perf_counter() - t_s0, 2)
        time.sleep(1.0)
        results["pids_empty_after_stop"] = check_pids_empty()

        c8 = results["concurrent_8x256_via_emx"]
        c8k = results["concurrent_8k_prefill_via_emx"]
        results["git_commit"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        results["all_pass"] = bool(
            results["discovery"]["max_model_len_33024"]
            and results["discovery"]["total_slots_8"]
            and c8["exact_matches_vs_solo"] == 8
            and c8["steady_state_agg_tok_s"] >= 140.0
            and c8k["ttft_ratio_vs_idle"] <= 3.0
            and c8k["decoders_itl_p99_ms"] <= 600.0
            and results["oversubscription_10_clients"]["completed"] == 10
            and results["oversubscription_10_clients"]["leak_free"]
            and alloc_warns == 0
            and results["pids_empty_after_stop"]
        )
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2), flush=True)
        return 0 if results["all_pass"] else 1
    finally:
        if gw_proc is not None:
            gw_proc.terminate()
            try:
                gw_proc.wait(timeout=5)
            except Exception:
                gw_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
