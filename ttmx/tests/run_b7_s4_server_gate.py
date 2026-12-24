#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""B7 S4 Server Gate: Concurrent traced decode under 8K / 32K / 239K prefill, churn, and share curve.

Modes:
  --mode exactness : Condition 1 (strict every-yield accounting ON):
      - 4 decoders + 8K, 32K, 239K prompts at share=0.50
      - 7 decoders + 8K prompt at share=0.50
      - Mid-prefill churn (1 finishes, 1 cancels, 1 joins during 32K prefill; counts fallbacks)
      - All survivor outputs 100% exact vs solo reference, 0 KV leaks, guards on, per-request deadlines.
  --mode timing    : Condition 2 (serving first-yield-per-shape accounting):
      - 4 decoders + 8K prompt timing & decode throughput loss + ITL p50/p95/p99/max
      - Lone 8K TTFT & lone decode speed, host CPU contention recorded.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.tests.arena_health import assert_arena_guard_active  # noqa: E402


# Median and 99% of the gaps between the tokens of users who decode next to a prompt in prefill. On 2026-12-24 the medians were
# 21, 32 to 36 and 46 ms, and 99% of the gaps at most 252 ms.
GAP_LIMITS_MS = {"4dec_8192": (40.0, 400.0), "7dec_8192": (60.0, 400.0), "4dec_32768": (75.0, 400.0), "4dec_239000": (100.0, 600.0)}


def _host_load_snapshot() -> Dict[str, Any]:
    load1 = os.getloadavg()[0]
    busiest = ""
    busiest_cpu = 0.0
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,pcpu,cmd", "--sort=-pcpu"],
            text=True,
            timeout=5.0,
        )
        for line in out.splitlines()[1:10]:
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            cpu = float(parts[1])
            cmd = parts[2]
            if "run_b7_s4_server_gate" in cmd or "ps -eo" in cmd:
                continue
            if cpu > busiest_cpu:
                busiest_cpu = cpu
                busiest = cmd[:120]
    except Exception:
        pass
    return {
        "load1": round(load1, 2),
        "busiest_foreign_cpu_pct": round(busiest_cpu, 1),
        "busiest_foreign_cmd": busiest,
        "contended": busiest_cpu > 100.0,
    }


def _http_get_json(base_url: str, path: str, timeout: float = 15.0) -> dict:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_req(
    base_url: str,
    prompt_ids: List[int],
    max_tokens: int,
    *,
    timeout_s: float = 120.0,
    cancel_after_tokens: Optional[int] = None,
    first_token: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Streaming /v1/completions with strict per-token socket timeout and optional mid-stream cancel."""
    host_port = base_url.replace("http://", "").replace("https://", "")
    host, port_s = host_port.split(":")
    conn = http.client.HTTPConnection(host, int(port_s), timeout=timeout_s)
    body = json.dumps({
        "model": "nemochonk",
        "prompt_token_ids": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "spec_k": 0,
        "stream": True,
    }).encode("utf-8")
    t0 = time.perf_counter()
    tok_times: List[float] = []
    texts: List[str] = []
    cancelled = False
    error_text: Optional[str] = None
    finish_reason: Optional[str] = None
    try:
        conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            error_text = f"HTTP {resp.status}: {err}"
        else:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if "error" in obj:
                    error_text = f"SSE error: {obj['error']}"
                    break
                ch = (obj.get("choices") or [{}])[0]
                if ch.get("finish_reason") is not None:
                    finish_reason = str(ch["finish_reason"])
                txt = ch.get("text", "")
                if txt != "" or ch.get("finish_reason") is None:
                    tok_times.append(time.perf_counter())
                    texts.append(txt)
                    if first_token is not None:
                        first_token.set()
                    if cancel_after_tokens is not None and len(texts) >= cancel_after_tokens:
                        cancelled = True
                        break
            if error_text is None and not cancelled and finish_reason is None and len(texts) < max_tokens:
                error_text = f"premature SSE EOF after {len(texts)}/{max_tokens} chunks (no finish_reason)"
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()

    t_end = time.perf_counter()
    ttft_ms = (tok_times[0] - t0) * 1000.0 if tok_times else -1.0
    itls_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    itls_sorted = sorted(itls_ms)
    def _pct(p: float) -> float:
        if not itls_sorted:
            return 0.0
        idx = min(len(itls_sorted) - 1, int(len(itls_sorted) * p))
        return round(itls_sorted[idx], 2)
    dec_s = (tok_times[-1] - tok_times[0]) if len(tok_times) >= 2 else 0.0
    dec_tok_s = ((len(tok_times) - 1) / dec_s) if dec_s > 0 else 0.0
    return {
        "text": "".join(texts),
        "n_chunks": len(texts),
        "cancelled": cancelled,
        "finish_reason": finish_reason,
        "error": error_text,
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round((t_end - t0) * 1000.0, 2),
        "decode_tok_s": round(dec_tok_s, 2),
        "itl_p50_ms": _pct(0.50),
        "itl_p95_ms": _pct(0.95),
        "itl_p99_ms": _pct(0.99),
        "itl_max_ms": round(max(itls_ms), 2) if itls_ms else 0.0,
    }


def _make_prompt_ids(length: int, seed_offset: int) -> List[int]:
    return [100 + ((i * 37 + seed_offset * 131) % 8000) for i in range(length)]


def run_exactness(base_url: str, out_path: Path, skip_239k: bool = False) -> int:
    health_start = _http_get_json(base_url, "/health")
    assert_arena_guard_active(health_start)
    load_start = _host_load_snapshot()
    print(f"[S4-exact] start health: kv_free={health_start.get('kv_blocks_free')}/{health_start.get('kv_blocks_total')} "
          f"share_target={health_start.get('concurrent_decode_share_target')} "
          f"strict={((health_start.get('trace_arena') or {}).get('strict_accounting'))}", flush=True)

    # 1. Build prompts and collect SOLO references lazily (8K rows run FIRST; stop at first failure!)
    dec_prompts = [_make_prompt_ids(32 + i * 5, i + 1) for i in range(7)]
    dec_max_toks = 128
    pf_lengths = [8192, 32768] + ([] if skip_239k else [239000])
    pf_prompts = {L: _make_prompt_ids(L, 100 + L) for L in pf_lengths}
    pf_max_toks = 16

    solo_dec: List[Dict[str, Any]] = []
    for i, p in enumerate(dec_prompts):
        r = _stream_req(base_url, p, dec_max_toks, timeout_s=60.0)
        if r["error"]:
            raise RuntimeError(f"Solo decoder {i} failed: {r['error']}")
        solo_dec.append(r)
    print(f"[S4-exact] 7 solo decoder refs collected (chunks={[r['n_chunks'] for r in solo_dec]})", flush=True)

    solo_pf: Dict[int, Dict[str, Any]] = {}
    def _ensure_solo_pf(L: int) -> Dict[str, Any]:
        if L not in solo_pf:
            to_s = 600.0 if L >= 100000 else 120.0
            r = _stream_req(base_url, pf_prompts[L], pf_max_toks, timeout_s=to_s)
            if r["error"]:
                raise RuntimeError(f"Solo prefill L={L} failed: {r['error']}")
            solo_pf[L] = r
            print(f"[S4-exact] solo L={L}: ttft={r['ttft_ms']}ms wall={r['wall_ms']}ms", flush=True)
        return solo_pf[L]

    scenarios: List[Dict[str, Any]] = []

    def _run_dec_plus_pf(name: str, n_dec: int, L: int, max_dec_toks: int = dec_max_toks) -> Dict[str, Any]:
        _ensure_solo_pf(L)
        h0 = _http_get_json(base_url, "/health")
        to_pf = 900.0 if L >= 100000 else 180.0
        to_dec = 900.0 if L >= 100000 else 180.0
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_dec + 1) as ex:
            dec_futs = [
                ex.submit(_stream_req, base_url, dec_prompts[i], max_dec_toks, timeout_s=to_dec)
                for i in range(n_dec)
            ]
            time.sleep(0.5)  # Let decoders enter steady decode before prefill arrives
            pf_fut = ex.submit(_stream_req, base_url, pf_prompts[L], pf_max_toks, timeout_s=to_pf)
            pf_res = pf_fut.result(timeout=to_pf + 30.0)
            dec_res = [f.result(timeout=to_dec + 30.0) for f in dec_futs]
        h1 = _http_get_json(base_url, "/health")
        dec_errors = {f"dec_{i}": dec_res[i]["error"] for i in range(n_dec) if dec_res[i]["error"]}
        if pf_res["error"]:
            dec_errors["pf"] = pf_res["error"]
        dec_exact = []
        dec_mismatches = {}
        for i in range(n_dec):
            s_txt = solo_dec[i]["text"]
            d_txt = dec_res[i]["text"]
            ok = (dec_res[i]["error"] is None) and (d_txt == s_txt) and (dec_res[i]["n_chunks"] == solo_dec[i]["n_chunks"])
            dec_exact.append(ok)
            if not ok and dec_res[i]["error"] is None:
                diff_pos = next((k for k in range(min(len(s_txt), len(d_txt))) if s_txt[k] != d_txt[k]), min(len(s_txt), len(d_txt)))
                dec_mismatches[f"dec_{i}"] = {
                    "prompt_len": len(dec_prompts[i]),
                    "n_chunks": dec_res[i]["n_chunks"],
                    "solo_n_chunks": solo_dec[i]["n_chunks"],
                    "diff_char": diff_pos,
                    "actual_snip": d_txt[max(0, diff_pos - 20) : diff_pos + 40],
                    "solo_snip": s_txt[max(0, diff_pos - 20) : diff_pos + 40],
                }
        pf_exact = (pf_res["error"] is None) and (pf_res["text"] == solo_pf[L]["text"])
        row = {
            "scenario": name,
            "n_decoders": n_dec,
            "prompt_len": L,
            "decoders_exact": f"{sum(dec_exact)}/{n_dec}",
            "pf_exact": pf_exact,
            "errors": dec_errors,
            "mismatches": dec_mismatches,
            "pf_ttft_ms": pf_res["ttft_ms"],
            "solo_pf_ttft_ms": solo_pf[L]["ttft_ms"],
            "dec_tok_s_mean": round(sum(r["decode_tok_s"] for r in dec_res) / n_dec, 2),
            "dec_itl_p50_ms": round(sum(r["itl_p50_ms"] for r in dec_res) / n_dec, 2),
            "dec_itl_p99_ms": max(r["itl_p99_ms"] for r in dec_res),
            "dec_itl_max_ms": max(r["itl_max_ms"] for r in dec_res),
            "fallbacks_delta": int(h1.get("mid_prefill_untraced_fallbacks", 0)) - int(h0.get("mid_prefill_untraced_fallbacks", 0)),
            "hole_plug_count": (h1.get("trace_arena") or {}).get("hole_plug_count"),
            "kv_free_after": h1.get("kv_blocks_free"),
            "kv_total": h1.get("kv_blocks_total"),
            "passed": (not dec_errors) and all(dec_exact) and pf_exact and (h1.get("kv_blocks_free") == h1.get("kv_blocks_total")),
        }
        median, high = GAP_LIMITS_MS[name]
        row["gaps_in_time"] = row["dec_itl_p50_ms"] <= median and row["dec_itl_p99_ms"] <= high
        row["passed"] = row["passed"] and row["gaps_in_time"]
        print(f"[S4-exact] {json.dumps(row)}", flush=True)
        return row

    # 2. Run 8K rows FIRST, then 32K + churn, then 239K — stop at the FIRST failure!
    stopped_early = False
    for name, n_dec, L in [("4dec_8192", 4, 8192), ("7dec_8192", 7, 8192), ("4dec_32768", 4, 32768)]:
        row = _run_dec_plus_pf(name, n_dec, L)
        scenarios.append(row)
        if not row["passed"]:
            stopped_early = True
            print(f"[S4-exact] FAIL-FAST: stopping after first failing row '{name}'", flush=True)
            break

    # 3. Mid-prefill churn (32K) if all prior rows passed
    if not stopped_early:
        _ensure_solo_pf(32768)
        h0 = _http_get_json(base_url, "/health")
        short_ref_d0 = _stream_req(base_url, dec_prompts[0], 20, timeout_s=60.0)["text"]
        join_ref_d4 = _stream_req(base_url, dec_prompts[4], 48, timeout_s=60.0)["text"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            f_d0 = ex.submit(_stream_req, base_url, dec_prompts[0], 20, timeout_s=180.0)
            f_d1 = ex.submit(_stream_req, base_url, dec_prompts[1], 128, timeout_s=180.0, cancel_after_tokens=8)
            f_d2 = ex.submit(_stream_req, base_url, dec_prompts[2], 128, timeout_s=180.0)
            f_d3 = ex.submit(_stream_req, base_url, dec_prompts[3], 128, timeout_s=180.0)
            time.sleep(0.4)
            f_pf = ex.submit(_stream_req, base_url, pf_prompts[32768], pf_max_toks, timeout_s=240.0)
            time.sleep(1.5)
            f_d4 = ex.submit(_stream_req, base_url, dec_prompts[4], 48, timeout_s=180.0)
            r_d0 = f_d0.result(timeout=200.0)
            r_d1 = f_d1.result(timeout=200.0)
            r_d2 = f_d2.result(timeout=200.0)
            r_d3 = f_d3.result(timeout=200.0)
            r_d4 = f_d4.result(timeout=200.0)
            r_pf = f_pf.result(timeout=260.0)
        time.sleep(0.5)
        h1 = _http_get_json(base_url, "/health")
        churn_errors = {
            k: r["error"]
            for k, r in (("d0", r_d0), ("d1", r_d1), ("d2", r_d2), ("d3", r_d3), ("d4", r_d4), ("pf", r_pf))
            if r["error"]
        }
        churn_checks = {
            "d0_early_finish_exact": (r_d0["error"] is None) and (r_d0["text"] == short_ref_d0),
            "d1_cancelled": r_d1["cancelled"],
            "d2_survivor_exact": (r_d2["error"] is None) and (r_d2["text"] == solo_dec[2]["text"]),
            "d3_survivor_exact": (r_d3["error"] is None) and (r_d3["text"] == solo_dec[3]["text"]),
            "d4_joiner_exact": (r_d4["error"] is None) and (r_d4["text"] == join_ref_d4),
            "pf_32k_exact": (r_pf["error"] is None) and (r_pf["text"] == solo_pf[32768]["text"]),
            "zero_kv_leaks": h1.get("kv_blocks_free") == h1.get("kv_blocks_total"),
        }
        churn_row = {
            "scenario": "churn_finish_cancel_join_32k",
            "checks": churn_checks,
            "errors": churn_errors,
            "fallbacks_delta": int(h1.get("mid_prefill_untraced_fallbacks", 0)) - int(h0.get("mid_prefill_untraced_fallbacks", 0)),
            "pf_ttft_ms": r_pf["ttft_ms"],
            "passed": (not churn_errors) and all(churn_checks.values()),
        }
        scenarios.append(churn_row)
        print(f"[S4-exact] {json.dumps(churn_row)}", flush=True)
        if not churn_row["passed"]:
            stopped_early = True

    # 3b. Decoders above 2,048 tokens: their steps replay the long-tier traces while the prompt is prefilled
    if not stopped_early:
        n_dec, L, long_toks = 4, 8192, 512
        long_prompts = [_make_prompt_ids(2100 + i * 64, 50 + i) for i in range(n_dec)]
        long_solo = [_stream_req(base_url, p, long_toks, timeout_s=120.0) for p in long_prompts]
        _ensure_solo_pf(L)
        h0 = _http_get_json(base_url, "/health")
        started = [threading.Event() for _ in long_prompts]
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_dec + 1) as ex:
            dec_futs = [
                ex.submit(_stream_req, base_url, p, long_toks, timeout_s=240.0, first_token=ev)
                for p, ev in zip(long_prompts, started)
            ]
            all_started = all([ev.wait(timeout=120.0) for ev in started])
            decoding = not any(f.done() for f in dec_futs)
            pf_res = ex.submit(_stream_req, base_url, pf_prompts[L], pf_max_toks, timeout_s=240.0).result(timeout=270.0)
            dec_res = [f.result(timeout=270.0) for f in dec_futs]
        h1 = _http_get_json(base_url, "/health")
        checks = {
            "no_errors": not any(r["error"] for r in (*long_solo, *dec_res, pf_res)),
            "all_decoding_when_prompt_arrived": all_started and decoding,
            "decoders_exact": [r["text"] == s["text"] for r, s in zip(dec_res, long_solo)],
            "pf_exact": pf_res["text"] == solo_pf[L]["text"],
            "zero_kv_leaks": h1.get("kv_blocks_free") == h1.get("kv_blocks_total"),
            "no_untraced_fallback": h1.get("mid_prefill_untraced_fallbacks") == h0.get("mid_prefill_untraced_fallbacks"),
        }
        long_row = {
            "scenario": "4dec_above_2048_tokens_8192", "checks": checks, "pf_ttft_ms": pf_res["ttft_ms"],
            "passed": all(all(v) if isinstance(v, list) else v for v in checks.values()),
        }
        scenarios.append(long_row)
        print(f"[S4-exact] {json.dumps(long_row)}", flush=True)
        stopped_early = not long_row["passed"]

    # 4. 239K row LAST (only if all 8K, 32K, and churn rows passed!)
    if not stopped_early and (not skip_239k):
        row_239k = _run_dec_plus_pf("4dec_239000", 4, 239000)
        scenarios.append(row_239k)

    health_end = _http_get_json(base_url, "/health")
    assert_arena_guard_active(health_end)
    load_end = _host_load_snapshot()
    git_commit = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
    plugs_start = (health_start.get("trace_arena") or {}).get("hole_plug_count")
    plugs_end = (health_end.get("trace_arena") or {}).get("hole_plug_count")
    all_pass = (
        (not stopped_early)
        and all(s["passed"] for s in scenarios)
        and (health_end.get("kv_blocks_free") == health_end.get("kv_blocks_total"))
        and (plugs_start == plugs_end)
        and bool((health_end.get("prog_cache_guard") or {}).get("active"))
    )
    out_obj = {
        "mode": "s4_exactness",
        "git_commit": git_commit,
        "all_pass": all_pass,
        "load_start": load_start,
        "load_end": load_end,
        "health_start": health_start,
        "health_end": health_end,
        "scenarios": scenarios,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"[S4-exact] FINAL all_pass={all_pass} saved={out_path}", flush=True)
    return 0 if all_pass else 1


def run_timing(base_url: str, out_path: Path, share_label: str) -> int:
    health_start = _http_get_json(base_url, "/health")
    assert_arena_guard_active(health_start)
    load_start = _host_load_snapshot()
    dec_prompts = [_make_prompt_ids(32 + i * 5, i + 1) for i in range(4)]
    pf_8k = _make_prompt_ids(8192, 999)

    # Lone 8K TTFT + lone decode baseline
    lone_8k = _stream_req(base_url, pf_8k, 16, timeout_s=120.0)
    lone_dec = _stream_req(base_url, dec_prompts[0], 128, timeout_s=60.0)

    # 4 decoders baseline (no prefill)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        base_futs = [ex.submit(_stream_req, base_url, dec_prompts[i], 128, timeout_s=60.0) for i in range(4)]
        base_4 = [f.result(timeout=70.0) for f in base_futs]
    base_4_tok_s = round(sum(r["decode_tok_s"] for r in base_4) / 4.0, 2)

    # 4 decoders + 8K concurrent prefill
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        dec_futs = [ex.submit(_stream_req, base_url, dec_prompts[i], 160, timeout_s=120.0) for i in range(4)]
        time.sleep(0.4)
        pf_fut = ex.submit(_stream_req, base_url, pf_8k, 16, timeout_s=120.0)
        pf_res = pf_fut.result(timeout=130.0)
        dec_res = [f.result(timeout=130.0) for f in dec_futs]

    health_end = _http_get_json(base_url, "/health")
    assert_arena_guard_active(health_end)
    load_end = _host_load_snapshot()
    conc_4_tok_s = round(sum(r["decode_tok_s"] for r in dec_res) / 4.0, 2)
    loss_pct = round((1.0 - conc_4_tok_s / base_4_tok_s) * 100.0, 1) if base_4_tok_s > 0 else 0.0
    out_obj = {
        "mode": "s4_timing",
        "share_label": share_label,
        "contended": bool(load_start["contended"] or load_end["contended"]),
        "load_start": load_start,
        "load_end": load_end,
        "lone_8k_ttft_ms": lone_8k["ttft_ms"],
        "lone_dec_tok_s": lone_dec["decode_tok_s"],
        "base_4dec_per_stream_tok_s": base_4_tok_s,
        "conc_4dec_per_stream_tok_s": conc_4_tok_s,
        "decode_loss_pct": loss_pct,
        "conc_8k_ttft_ms": pf_res["ttft_ms"],
        "conc_8k_ttft_ratio": round(pf_res["ttft_ms"] / lone_8k["ttft_ms"], 2) if lone_8k["ttft_ms"] > 0 else 0.0,
        "itl_p50_ms": round(sum(r["itl_p50_ms"] for r in dec_res) / 4.0, 2),
        "itl_p95_ms": max(r["itl_p95_ms"] for r in dec_res),
        "itl_p99_ms": max(r["itl_p99_ms"] for r in dec_res),
        "itl_max_ms": max(r["itl_max_ms"] for r in dec_res),
        "achieved_share": health_end.get("concurrent_decode_share_achieved"),
        "target_share": health_end.get("concurrent_decode_share_target"),
        "health_end": health_end,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"[S4-timing:{share_label}] {json.dumps({k: v for k, v in out_obj.items() if k != 'health_end'})}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("exactness", "timing"), required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8019")
    ap.add_argument("--out", required=True)
    ap.add_argument("--share-label", default="0.50")
    ap.add_argument("--skip-239k", action="store_true")
    args = ap.parse_args()
    if args.mode == "exactness":
        return run_exactness(args.base_url, Path(args.out), skip_239k=args.skip_239k)
    return run_timing(args.base_url, Path(args.out), share_label=args.share_label)


if __name__ == "__main__":
    raise SystemExit(main())
