#!/usr/bin/env python3
"""Transition gate on ONE live 8-slot server: 1 -> 8 -> 1 -> 4 -> cancel -> 8 users -> lone prompts of 1..20 tokens.

Proves:
  - No dangling solo-trace crashes on any transition (1->8, 8->1->4, cancel->8).
  - 100% exact text match vs solo reference for every surviving request across all phases.
  - Lowest-slot min-heap keeps the 4-user phase (after 8 users finish) in B=4 (~40+ tok/s/stream)
    instead of falling into B=8 (~24-31 tok/s/stream).
  - Zero KV block leaks (`kv_blocks_free == kv_blocks_total` after every phase).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.tests.arena_health import assert_arena_guard_active  # noqa: E402
from ttmx.tests.run_short_prompt_http import check_lone_lengths  # noqa: E402


def _get_json(base_url: str, path: str) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=20.0) as r:
        return json.loads(r.read().decode("utf-8"))


def _make_prompt(n: int, seed: int) -> List[int]:
    return [250 + ((seed * 97 + i * 29) % 15000) for i in range(n)]


def _stream_hc(
    base_url: str,
    prompt_ids: List[int],
    max_tokens: int,
    *,
    timeout_s: float = 120.0,
    cancel_after: Optional[int] = None,
) -> Dict[str, Any]:
    hp = base_url.replace("http://", "")
    host, port_s = hp.split(":")
    conn = http.client.HTTPConnection(host, int(port_s), timeout=timeout_s)
    body = json.dumps({
        "model": "nemochonk",
        "prompt_token_ids": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    t0 = time.perf_counter()
    tok_times: List[float] = []
    texts: List[str] = []
    err = None
    finish = None
    cancelled = False
    try:
        conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            err = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')}"
        else:
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if "error" in obj:
                    err = f"SSE error: {obj['error']}"
                    break
                ch = (obj.get("choices") or [{}])[0]
                if ch.get("finish_reason") is not None:
                    finish = str(ch["finish_reason"])
                txt = ch.get("text", "")
                if txt != "" or ch.get("finish_reason") is None:
                    tok_times.append(time.perf_counter())
                    texts.append(txt)
                    if cancel_after is not None and len(tok_times) >= cancel_after:
                        cancelled = True
                        break
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    if not cancelled and err is None and (finish is None or not tok_times):
        err = f"premature EOF after {len(tok_times)}/{max_tokens}"
    steady_tok_s = 0.0
    if len(tok_times) >= 40:
        steady_tok_s = round(30.0 / (tok_times[39] - tok_times[9]), 2)
    return {
        "text": "".join(texts),
        "n_toks": len(tok_times),
        "ttft_ms": round((tok_times[0] - t0) * 1000.0, 2) if tok_times else -1.0,
        "steady_tok_s": steady_tok_s,
        "cancelled": cancelled,
        "error": err,
    }


def _wait_kv_free(base_url: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    h = _get_json(base_url, "/health")
    while h.get("kv_blocks_free") != h.get("kv_blocks_total") and (time.perf_counter() - t0) < timeout_s:
        time.sleep(0.1)
        h = _get_json(base_url, "/health")
    return h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8019")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    h_start = _get_json(args.base_url, "/health")
    assert_arena_guard_active(h_start)
    prompts = [_make_prompt(24 + i * 3, 100 + i) for i in range(8)]
    max_toks = 64

    # Phase 0 (1): Collect solo references one by one (also exercises lone -> lone)
    solo_refs = []
    for i, p in enumerate(prompts):
        r = _stream_hc(args.base_url, p, max_toks)
        if r["error"]:
            raise RuntimeError(f"Solo ref {i} failed: {r['error']}")
        solo_refs.append(r)
    h0 = _wait_kv_free(args.base_url)

    def _run_batch(idxs: List[int], cancel_idx: Optional[int] = None) -> Dict[str, Any]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(idxs)) as ex:
            futs = [
                ex.submit(
                    _stream_hc,
                    args.base_url,
                    prompts[i],
                    max_toks,
                    cancel_after=(12 if (cancel_idx is not None and i == cancel_idx) else None),
                )
                for i in idxs
            ]
            res = [f.result(timeout=130.0) for f in futs]
        h = _wait_kv_free(args.base_url)
        errs = {}
        exact = 0
        survivors = 0
        rates = []
        for idx, r in zip(idxs, res):
            if cancel_idx is not None and idx == cancel_idx:
                if not r["cancelled"]:
                    errs[f"cancel_{idx}"] = r["error"] or "did not cancel"
                continue
            survivors += 1
            if r["error"]:
                errs[f"req_{idx}"] = r["error"]
            elif r["text"] == solo_refs[idx]["text"]:
                exact += 1
            else:
                errs[f"mismatch_{idx}"] = f"len {len(r['text'])} vs {len(solo_refs[idx]['text'])}"
            if r["steady_tok_s"] > 0:
                rates.append(r["steady_tok_s"])
        return {
            "exact": f"{exact}/{survivors}",
            "all_exact": (exact == survivors) and (not errs),
            "errors": errs,
            "mean_steady_tok_s": round(sum(rates) / len(rates), 2) if rates else 0.0,
            "kv_free": h.get("kv_blocks_free"),
            "kv_total": h.get("kv_blocks_total"),
            "leak_free": h.get("kv_blocks_free") == h.get("kv_blocks_total"),
        }

    # Transition sequence: 1 -> 8 -> 1 -> 4 -> cancel (in 4) -> 8
    p_8a = _run_batch(list(range(8)))
    p_1b = _run_batch([0])
    p_4a = _run_batch([0, 1, 2, 3])
    p_cancel = _run_batch([0, 1, 2, 3], cancel_idx=1)
    p_8b = _run_batch(list(range(8)))
    # Every other phase uses prompts of 24+ tokens; 2..16 tokens take the 1-row trace path
    lone_lengths = check_lone_lengths(args.base_url)
    h_end = _wait_kv_free(args.base_url)

    # Lowest-slot check: 4-user phase after 8-user phase must run in B=4 (> 36 tok/s/stream, not B=8 ~31 tok/s)
    b4_fast = p_4a["mean_steady_tok_s"] >= 36.0
    phases = {
        "phase_1_solo": {"exact": f"{len(solo_refs)}/8", "all_exact": True, "leak_free": h0.get("kv_blocks_free") == h0.get("kv_blocks_total")},
        "phase_2_8users": p_8a,
        "phase_3_1user": p_1b,
        "phase_4_4users_after_8": p_4a,
        "phase_5_4users_with_cancel": p_cancel,
        "phase_6_8users_after_cancel": p_8b,
    }
    all_pass = all(p["all_exact"] and p["leak_free"] for p in phases.values()) and b4_fast and lone_lengths["passed"]
    all_pass = all_pass and h_end.get("kv_blocks_free") == h_end.get("kv_blocks_total")
    import subprocess
    git_commit = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    out = {
        "stage": "transition_gate_1_8_1_4_cancel_8",
        "git_commit": git_commit,
        "health_start": h_start,
        "health_end": h_end,
        "phases": phases,
        "phase_7_lone_1_to_20_tokens": lone_lengths,
        "b4_after_8_uses_b4_bucket": b4_fast,
        "all_pass": all_pass,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[TRANSITION] all_pass={all_pass} b4_after_8={p_4a['mean_steady_tok_s']} tok/s phases={ {k: v['exact'] for k, v in phases.items()} }", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
