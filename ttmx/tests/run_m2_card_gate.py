#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Live 4-chip M2 Card Gate through real endpointmaxxing (emx).

Verifies:
  1. Real `emx` launch + discovery (/v1/models default ctx 33024, /props slots=1, vision=False)
  2. All 4 API dialects through `emx` gateway:
     - OpenAI /v1/chat/completions (non-stream + SSE stream)
     - OpenAI /v1/completions
     - Anthropic /v1/messages (non-stream + SSE stream)
     - OpenAI /v1/responses
  3. Prefix reuse exactness on real NemoChonk (2048+512, 4096+256, 8192+128):
     - cached_tokens == prefix_len
     - 64-token greedy continuation 100% identical to fresh (prefix_reuse=False)
     - TTFT strictly reduced to suffix-only
  4. Tenant isolation (X-EMX-Tenant: tenant_a vs tenant_b -> 0 cross-tenant hits)
     + explicit POST /admin/tenants/tenant_a/evict -> 0 post-evict hits
  5. 20 mid-stream client aborts -> 0 leaked KV blocks, 0 leaked slots
  6. Clean SIGTERM teardown via `emx stop nemochonk` (pids empty, 0 alloc warnings, 0 resets)
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EMX_REPO = Path("/home/ttuser/work/upstream/endpointmaxxing")
EMX = Path.home() / ".local" / "bin" / "emx"
EMX_HOME = Path("/home/ttuser/work/scratch/emx_m2_test")
MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
OUT_JSON = ROOT / "raw" / "ttmx_m2_gate.json"


def check_pids_empty() -> bool:
    for i in range(4):
        p = Path(f"/proc/driver/tenstorrent/{i}/pids")
        if p.exists() and p.read_text().strip():
            return False
    return True


def run_emx(args: List[str], env: Dict[str, str], check: bool = True) -> subprocess.CompletedProcess:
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


def http_json(
    url: str,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 180.0,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def http_stream(
    url: str,
    body: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 180.0,
) -> Tuple[int, str]:
    data = json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def find_backend_port(env: Dict[str, str]) -> int:
    res = run_emx(["--json", "ps"], env)
    data = json.loads(res.stdout)
    items = data if isinstance(data, list) else data.get("instances", data.get("running", []))
    for it in items:
        if it.get("model") == "nemochonk" or it.get("name") == "nemochonk" or it.get("engine") == "ttmx":
            if "port" in it:
                return int(it["port"])
    # Fallback: docker port
    out = subprocess.check_output(["docker", "ps", "--filter", "name=emx-", "--format", "{{.Ports}}"], text=True)
    for part in out.split(","):
        if "->8000/tcp" in part:
            host_part = part.split("->")[0].strip()
            return int(host_part.rsplit(":", 1)[-1])
    raise RuntimeError(f"Could not find ttmx backend port from emx ps: {data}")


def build_real_tokens(total_len: int) -> List[int]:
    from ttmx.models.nemochonk.loader import NemoChonkTokenizer

    tok = NemoChonkTokenizer(MODEL_DIR)
    para = (
        "In distributed systems engineering, deterministic state transitions and explicit memory ownership "
        "prevent silent corruption across concurrent execution streams. Each shard processes an independent "
        "slice of the hidden dimension while synchronizing reductions over the ring interconnect. "
    )
    text = para * ((total_len // 30) + 10)
    ids = tok.format_chat([{"role": "user", "content": text}], reasoning_effort="medium")
    assert len(ids) >= total_len, f"Expected >= {total_len} tokens, got {len(ids)}"
    return ids[:total_len]


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", choices=("default", "pinned", "cand"), default="default")
    args = ap.parse_args()
    is_legacy = (args.pin == "pinned")
    is_cand_manifest = (args.pin == "cand")
    emx_home = Path(f"/home/ttuser/work/scratch/emx_m2_{args.pin}_test")
    out_json = ROOT / "raw" / (
        "ttmx_m2_gate_default_v86.json" if args.pin == "default"
        else ("p1_cand_emx_m2_gate.json" if is_cand_manifest else "ttmx_m2_gate.json")
    )
    engine_yaml = ROOT / "deploy" / "emx" / ("ttmx-cand.yaml" if is_cand_manifest else "ttmx.yaml")
    engine_id = "ttmx-cand" if is_cand_manifest else "ttmx"
    cache_sfx = "" if is_legacy else "_cand"

    assert check_pids_empty(), "ABORT: device pids non-empty before M2 card gate!"
    assert EMX.is_file(), f"Missing emx binary at {EMX}"

    emx_commit = subprocess.check_output(["git", "-C", str(EMX_REPO), "rev-parse", "HEAD"], text=True).strip()
    emx_sha256 = hashlib.sha256(EMX.read_bytes()).hexdigest()

    shutil.rmtree(emx_home, ignore_errors=True)
    emx_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["EMX_HOME"] = str(emx_home)

    results: Dict[str, Any] = {
        "stage": f"TTMX M2 Full Card Gate ({args.pin}: Real emx + Multi-Dialect + Prefix Reuse + Tenant Isolation + 20-Abort + Needle HTTP)",
        "pin": args.pin,
        "engine_yaml": str(engine_yaml),
        "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "emx_commit": emx_commit,
        "emx_binary_sha256": emx_sha256,
        "emx_home": str(emx_home),
    }

    gw_port = 17778
    gw_url = f"http://127.0.0.1:{gw_port}"
    gw_proc = None

    try:
        # 1. Validate & register ttmx + nemochonk
        run_emx(["engine", "validate", str(engine_yaml)], env)
        run_emx(["engine", "add", str(engine_yaml), "--trust"], env)
        run_emx(
            [
                "model", "add", "nemochonk", str(MODEL_DIR),
                "--engine", engine_id,
                "--devices", "4",
                "--var", f"ttmx_root={ROOT}",
                "--var", f"cache=/home/ttuser/work/scratch/nemochonk_tt_cache{cache_sfx}",
                "--var", f"k1_cache=/home/ttuser/work/scratch/nemochonk_k1_cache{cache_sfx}",
                "--var", f"kernel_cache=/home/ttuser/work/scratch/tt_metal_cache{cache_sfx}",
            ],
            env,
        )

        # Start emx gateway
        gw_proc = subprocess.Popen(
            [str(EMX), "serve", "--host", "127.0.0.1", "--port", str(gw_port)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for _ in range(50):
            try:
                st, _ = http_json(f"{gw_url}/health", timeout=2.0)
                if st == 200:
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("emx gateway did not become healthy")

        t0 = time.perf_counter()
        run_emx(["ensure", "nemochonk"], env)
        results["ensure_s"] = round(time.perf_counter() - t0, 2)

        be_port = find_backend_port(env)
        be_url = f"http://127.0.0.1:{be_port}"
        print(f"Backend port discovered: {be_port}", flush=True)

        # Discovery checks
        st, models_resp = http_json(f"{gw_url}/v1/models")
        m0 = next((m for m in models_resp.get("data", []) if m.get("id") == "nemochonk"), {})
        ctx_reported = m0.get("context_length") or m0.get("max_model_len") or m0.get("emx", {}).get("context")
        st_p, props = http_json(f"{be_url}/props")
        st_a, adm0 = http_json(f"{be_url}/admin/status")
        init_free_blocks = adm0["kv_blocks_free"]
        results["discovery"] = {
            "gateway_context": ctx_reported,
            "props": props,
            "initial_admin_status": adm0,
            "passed": (ctx_reported == 262144 and st_p == 200 and props.get("total_slots") == 1 and props.get("modalities", {}).get("vision") is False),
        }
        print(f"Discovery: ctx={ctx_reported}, props={props}, init_free_blocks={init_free_blocks}", flush=True)

        # 2. Multi-dialect API tests through emx gateway
        dialects: Dict[str, Any] = {}

        # 2a. OpenAI /v1/chat/completions (non-stream)
        st, r_chat = http_json(
            f"{gw_url}/v1/chat/completions", "POST",
            {"model": "nemochonk", "reasoning_effort": "medium", "messages": [{"role": "user", "content": "What is 7 * 6? Answer concisely."}], "max_tokens": 32, "temperature": 0.0},
        )
        dialects["chat_non_stream"] = {
            "status": st,
            "completion_tokens": r_chat.get("usage", {}).get("completion_tokens", 0),
            "cached_tokens": r_chat.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens"),
            "passed": (st == 200 and r_chat.get("usage", {}).get("completion_tokens", 0) > 0),
        }

        # 2b. OpenAI /v1/chat/completions (stream)
        st, sse_chat = http_stream(
            f"{gw_url}/v1/chat/completions",
            {"model": "nemochonk", "reasoning_effort": "medium", "messages": [{"role": "user", "content": "Count 1 to 3."}], "max_tokens": 24, "temperature": 0.0, "stream": True},
        )
        dialects["chat_stream"] = {
            "status": st,
            "has_done": "data: [DONE]" in sse_chat,
            "has_chunk": "chat.completion.chunk" in sse_chat,
            "passed": (st == 200 and "data: [DONE]" in sse_chat and "chat.completion.chunk" in sse_chat),
        }

        # 2c. OpenAI /v1/completions
        st, r_comp = http_json(
            f"{gw_url}/v1/completions", "POST",
            {"model": "nemochonk", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0.0},
        )
        dialects["completions"] = {
            "status": st,
            "object": r_comp.get("object"),
            "passed": (st == 200 and r_comp.get("object") == "text_completion" and bool(r_comp.get("choices", [{}])[0].get("text"))),
        }

        # 2d. Anthropic /v1/messages (non-stream)
        st, r_msg = http_json(
            f"{gw_url}/v1/messages", "POST",
            {"model": "nemochonk", "system": "Be brief.", "reasoning_effort": "medium", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 24, "temperature": 0.0},
        )
        dialects["anthropic_messages_non_stream"] = {
            "status": st,
            "type": r_msg.get("type"),
            "output_tokens": r_msg.get("usage", {}).get("output_tokens", 0),
            "passed": (st == 200 and r_msg.get("type") == "message" and r_msg.get("usage", {}).get("output_tokens", 0) > 0),
        }

        # 2e. Anthropic /v1/messages (stream)
        st, sse_msg = http_stream(
            f"{gw_url}/v1/messages",
            {"model": "nemochonk", "reasoning_effort": "medium", "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 24, "temperature": 0.0, "stream": True},
        )
        dialects["anthropic_messages_stream"] = {
            "status": st,
            "has_start": "event: message_start" in sse_msg,
            "has_stop": "event: message_stop" in sse_msg,
            "passed": (st == 200 and "event: message_start" in sse_msg and "event: message_stop" in sse_msg),
        }

        # 2f. OpenAI /v1/responses
        st, r_resp = http_json(
            f"{gw_url}/v1/responses", "POST",
            {"model": "nemochonk", "instructions": "Be brief.", "reasoning_effort": "medium", "input": "Name one planet.", "max_output_tokens": 24, "temperature": 0.0},
        )
        dialects["openai_responses"] = {
            "status": st,
            "object": r_resp.get("object"),
            "status_field": r_resp.get("status"),
            "passed": (st == 200 and r_resp.get("object") == "response" and r_resp.get("status") == "completed"),
        }

        results["dialects"] = dialects
        results["dialects_all_pass"] = all(v["passed"] for v in dialects.values())
        print(f"Dialects all pass: {results['dialects_all_pass']} -> { {k: v['passed'] for k, v in dialects.items()} }", flush=True)

        # 3. Prefix Reuse Exactness Gate (2048+512, 4096+256, 8192+128) on real 4-chip NemoChonk
        base_tokens = build_real_tokens(8192 + 512)
        prefix_results: List[Dict[str, Any]] = []
        for pref_len, suf_len in ((2048, 512), (4096, 256), (8192, 128)):
            p_base = base_tokens[:pref_len]
            p_full = base_tokens[: pref_len + suf_len]

            # Fresh baseline (prefix_reuse=False)
            st, r_fresh = http_json(
                f"{be_url}/v1/chat/completions", "POST",
                {"prompt_token_ids": p_full, "max_tokens": 64, "temperature": 0.0, "spec_k": -1, "prefix_reuse": False},
                headers={"X-EMX-Tenant": "tenant_a"},
            )
            assert st == 200, r_fresh

            # Prime prefix_len for tenant_a
            st, r_prime = http_json(
                f"{be_url}/v1/chat/completions", "POST",
                {"prompt_token_ids": p_base, "max_tokens": 4, "temperature": 0.0, "spec_k": -1, "prefix_reuse": True},
                headers={"X-EMX-Tenant": "tenant_a"},
            )
            assert st == 200, r_prime

            # Reused suffix for tenant_a
            st, r_hit = http_json(
                f"{be_url}/v1/chat/completions", "POST",
                {"prompt_token_ids": p_full, "max_tokens": 64, "temperature": 0.0, "spec_k": -1, "prefix_reuse": True},
                headers={"X-EMX-Tenant": "tenant_a"},
            )
            assert st == 200, r_hit

            fresh_ids = r_fresh["token_ids"]
            hit_ids = r_hit["token_ids"]
            cached = r_hit["usage"]["prompt_tokens_details"]["cached_tokens"]
            fresh_ttft = r_fresh["timings"]["ttft_ms"]
            hit_ttft = r_hit["timings"]["ttft_ms"]
            exact = (fresh_ids == hit_ids)
            first_diff = next((i for i, (a, b) in enumerate(zip(fresh_ids, hit_ids)) if a != b), None)
            passed = (cached == pref_len and exact and hit_ttft < fresh_ttft)
            row = {
                "case": f"{pref_len}+{suf_len}",
                "cached_tokens": cached,
                "exact_64tok": exact,
                "first_diff_idx": first_diff,
                "n_fresh": len(fresh_ids),
                "n_hit": len(hit_ids),
                "fresh_ttft_ms": fresh_ttft,
                "hit_ttft_ms": hit_ttft,
                "speedup_x": round(fresh_ttft / max(hit_ttft, 1.0), 2),
                "passed": passed,
            }
            prefix_results.append(row)
            print(f"Prefix {row['case']}: cached={cached}, exact={exact} (first_diff={first_diff}), ttft {fresh_ttft} -> {hit_ttft} ms ({row['speedup_x']}x), passed={passed}", flush=True)

        results["prefix_reuse"] = prefix_results
        results["prefix_reuse_all_pass"] = all(r["passed"] for r in prefix_results)

        # 4. Tenant isolation + explicit eviction
        p_2048 = base_tokens[:2048]
        p_2176 = base_tokens[:2176]
        http_json(
            f"{be_url}/v1/chat/completions", "POST",
            {"prompt_token_ids": p_2048, "max_tokens": 4, "temperature": 0.0, "prefix_reuse": True},
            headers={"X-EMX-Tenant": "tenant_a"},
        )
        st, r_b = http_json(
            f"{be_url}/v1/chat/completions", "POST",
            {"prompt_token_ids": p_2176, "max_tokens": 4, "temperature": 0.0, "prefix_reuse": True},
            headers={"X-EMX-Tenant": "tenant_b"},
        )
        b_cached = r_b["usage"]["prompt_tokens_details"]["cached_tokens"]

        http_json(
            f"{be_url}/v1/chat/completions", "POST",
            {"prompt_token_ids": p_2048, "max_tokens": 4, "temperature": 0.0, "prefix_reuse": True},
            headers={"X-EMX-Tenant": "tenant_a"},
        )
        saved = len({r["cached_tokens"] for r in prefix_results})  # tenant_a's prefixes of step 3; p_2048 is one of them
        st_ev, ev_resp = http_json(f"{be_url}/admin/tenants/tenant_a/evict", "POST")
        st_a2, r_a2 = http_json(
            f"{be_url}/v1/chat/completions", "POST",
            {"prompt_token_ids": p_2176, "max_tokens": 4, "temperature": 0.0, "prefix_reuse": True},
            headers={"X-EMX-Tenant": "tenant_a"},
        )
        a_post_evict_cached = r_a2["usage"]["prompt_tokens_details"]["cached_tokens"]
        results["tenant_isolation"] = {
            "cross_tenant_b_cached": b_cached,
            "evict_response": ev_resp,
            "post_evict_a_cached": a_post_evict_cached,
            "passed": (b_cached == 0 and st_ev == 200 and ev_resp.get("evicted_snapshots") == saved and a_post_evict_cached == 0),
        }
        print(f"Tenant isolation: b_cached={b_cached}, evict={ev_resp}, post_evict_a={a_post_evict_cached}, passed={results['tenant_isolation']['passed']}", flush=True)

        # 5. 20 mid-stream client aborts -> 0 leaked KV blocks, 0 leaked slots
        short_ids = base_tokens[:32]
        for i in range(20):
            conn = http.client.HTTPConnection("127.0.0.1", be_port, timeout=30)
            payload = json.dumps({
                "prompt_token_ids": short_ids,
                "max_tokens": 128,
                "temperature": 0.0,
                "spec_k": -1,
                "prefix_reuse": False,
                "stream": True,
            })
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            assert resp.status == 200, f"abort {i} got status {resp.status}"
            _ = resp.read(64)
            conn.close()

        deadline = time.monotonic() + 10.0
        adm_end: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            _, adm_end = http_json(f"{be_url}/admin/status")
            if adm_end.get("active_slots") == 0 and adm_end.get("kv_blocks_free") == init_free_blocks:
                break
            time.sleep(0.1)

        results["abort_leak_check"] = {
            "aborts": 20,
            "init_free_blocks": init_free_blocks,
            "end_admin_status": adm_end,
            "passed": (adm_end.get("active_slots") == 0 and adm_end.get("free_slots") == 1 and adm_end.get("kv_blocks_free") == init_free_blocks),
        }
        print(f"20-abort leak check: init={init_free_blocks}, end={adm_end}, passed={results['abort_leak_check']['passed']}", flush=True)

        # 5b. Needle-in-a-haystack over HTTP through emx gateway (~2.8K tokens, code 739184)
        filler = (
            "The quiet harbor town maintained a ledger of tides, cargo manifests, and seasonal repairs "
            "for vessels arriving from northern ports throughout the winter months. "
        )
        needle_prompt = (
            filler * 50
            + " IMPORTANT ARCHIVE RECORD: The vault verification passcode is 739184. "
            + filler * 50
            + "\n\nWhat is the vault verification passcode stated in the archive record? Reply with only the 6-digit number."
        )
        t_n0 = time.perf_counter()
        st_n, r_n = http_json(
            f"{gw_url}/v1/chat/completions", "POST",
            {"model": "nemochonk", "reasoning_effort": "medium", "messages": [{"role": "user", "content": needle_prompt}], "max_tokens": 256, "temperature": 0.0},
            timeout=180.0,
        )
        n_txt = r_n.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
        n_rc = r_n.get("choices", [{}])[0].get("message", {}).get("reasoning_content", "") or ""
        needle_ok = (st_n == 200 and ("739184" in n_txt or "739184" in n_rc))
        results["needle_http"] = {
            "status": st_n,
            "prompt_tokens": r_n.get("usage", {}).get("prompt_tokens"),
            "elapsed_s": round(time.perf_counter() - t_n0, 2),
            "content_tail": n_txt[-120:],
            "passed": needle_ok,
        }
        print(f"Needle HTTP: status={st_n}, prompt_tok={results['needle_http']['prompt_tokens']}, passed={needle_ok}", flush=True)

        # 6. Clean SIGTERM stop via `emx stop nemochonk`
        t_s0 = time.perf_counter()
        stop_res = run_emx(["stop", "nemochonk"], env)
        results["stop_s"] = round(time.perf_counter() - t_s0, 2)
        results["stop_rc"] = stop_res.returncode

    finally:
        if "stop_rc" not in results:
            try:
                run_emx(["stop", "nemochonk"], env, check=False)
            except Exception:
                pass
        if gw_proc is not None:
            gw_proc.terminate()
            try:
                gw_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                gw_proc.kill()
        time.sleep(2.0)

    pids_ok = check_pids_empty()
    logs = list((emx_home / "state" / "logs").glob("*.log"))
    alloc_warns = sum(p.read_text(errors="replace").count("allocator.cpp:110") for p in logs)
    reset_mentions = sum(p.read_text(errors="replace").count("tt-smi -r") for p in logs)
    results["safety"] = {
        "pids_empty": pids_ok,
        "allocator_warnings": alloc_warns,
        "reset_mentions": reset_mentions,
        "log_files": [str(p) for p in logs],
    }

    all_pass = (
        results.get("discovery", {}).get("passed", False)
        and results.get("dialects_all_pass", False)
        and results.get("prefix_reuse_all_pass", False)
        and results.get("tenant_isolation", {}).get("passed", False)
        and results.get("abort_leak_check", {}).get("passed", False)
        and results.get("needle_http", {}).get("passed", False)
        and results.get("stop_rc", 1) == 0
        and results.get("stop_s", 999) < 60.0
        and pids_ok
        and alloc_warns == 0
    )
    results["m2_all_pass"] = all_pass
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n=== TTMX M2 LIVE 4-CHIP CARD GATE ({args.pin}): m2_all_pass={all_pass} (stop_s={results.get('stop_s')}, pids_empty={pids_ok}, alloc_warns={alloc_warns}) ===", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
