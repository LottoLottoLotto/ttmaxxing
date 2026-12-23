#!/usr/bin/env python3
"""B7 vs master alternating timing gate client (unbuffered http.client, normal guard settings).

Fixes from review:
  - Uses unbuffered http.client.HTTPConnection + resp.readline() (no urllib BufferedReader stalling).
  - Measures true steady-state idle throughput on the overlapping decode window after ALL clients emit token 0.
  - Waits 1.5s before launching 8K/32K prefill so ALL decoders are solidly in steady decode before prefill starts.
  - Measures `kept_pct` and ITL p50/p99/max strictly INSIDE the prefill window `[t_pf_start, t_pf_first_tok]`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.tests.arena_health import assert_arena_guard_active  # noqa: E402


def _host_load() -> Dict[str, Any]:
    load1 = float(Path("/proc/loadavg").read_text().split()[0])
    out = subprocess.check_output(
        ["ps", "-eo", "pid,pcpu,stat,args", "--sort=-pcpu"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    busiest_cpu = 0.0
    busiest_cmd = ""
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        _pid, pcpu_s, stat, cmd = parts
        if "T" in stat:
            continue
        if any(k in cmd for k in ("ttmx.cli", "run_b7_vs_master_timing_gate", "ps -eo")):
            continue
        try:
            pcpu = float(pcpu_s)
        except ValueError:
            continue
        if pcpu > busiest_cpu:
            busiest_cpu = pcpu
            busiest_cmd = cmd[:120]
    return {
        "load1": round(load1, 2),
        "busiest_foreign_cpu_pct": round(busiest_cpu, 1),
        "busiest_foreign_cmd": busiest_cmd,
        "contended": busiest_cpu > 50.0,
    }


def _get_json(base_url: str, path: str) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=30.0) as r:
        return json.loads(r.read().decode("utf-8"))


def _make_prompt(n: int, seed: int) -> List[int]:
    return [200 + ((seed * 131 + i * 37) % 18000) for i in range(n)]


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return round(s[idx], 2)


def _stream_hc(
    base_url: str,
    prompt_ids: List[int],
    max_tokens: int,
    timeout_s: float = 180.0,
    stop_event: Optional[threading.Event] = None,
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
    finish_reason: Optional[str] = None
    err: Optional[str] = None
    try:
        conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            err = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')}"
        else:
            while True:
                if stop_event is not None and stop_event.is_set():
                    finish_reason = "client_stop"
                    break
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
                    finish_reason = str(ch["finish_reason"])
                txt = ch.get("text", "")
                if txt != "" or ch.get("finish_reason") is None:
                    tok_times.append(time.perf_counter())
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    t_end = time.perf_counter()
    if err is None and (finish_reason is None or len(tok_times) == 0):
        err = f"premature/empty EOF after {len(tok_times)}/{max_tokens} (finish={finish_reason})"
    ttft_ms = (tok_times[0] - t0) * 1000.0 if tok_times else -1.0
    dec_s = (tok_times[-1] - tok_times[0]) if len(tok_times) >= 2 else 0.0
    dec_tok_s = ((len(tok_times) - 1) / dec_s) if dec_s > 0 else 0.0
    return {
        "t0": t0,
        "tok_times": tok_times,
        "n_toks": len(tok_times),
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round((t_end - t0) * 1000.0, 2),
        "decode_tok_s": round(dec_tok_s, 2),
        "finish_reason": finish_reason,
        "error": err,
    }


def _run_idle_batch(base_url: str, n_clients: int, max_toks: int = 160) -> Dict[str, Any]:
    prompts = [_make_prompt(64, 10 + i) for i in range(n_clients)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_clients) as ex:
        futs = [ex.submit(_stream_hc, base_url, prompts[i], max_toks, 120.0) for i in range(n_clients)]
        res = [f.result(timeout=130.0) for f in futs]
    wall_s = time.perf_counter() - t0
    errs = {f"c_{i}": r["error"] for i, r in enumerate(res) if r["error"]}
    tot_toks = sum(r["n_toks"] for r in res)
    # True steady-state window: [max(first_tok_time), min(last_tok_time)] across all n_clients
    t_win0 = max((r["tok_times"][0] for r in res if r["tok_times"]), default=t0)
    t_win1 = min((r["tok_times"][-1] for r in res if r["tok_times"]), default=t0)
    win_s = max(0.0, t_win1 - t_win0)
    win_toks = sum(sum(1 for t in r["tok_times"] if t_win0 < t <= t_win1) for r in res)
    steady_agg = round(win_toks / win_s, 2) if win_s > 0.1 else 0.0
    return {
        "per_stream_tok_s": round(steady_agg / n_clients, 2),
        "steady_agg_tok_s": steady_agg,
        "wall_agg_tok_s": round(tot_toks / wall_s, 2) if wall_s > 0 else 0.0,
        "errors": errs,
    }


def _run_concurrent(
    base_url: str,
    n_dec: int,
    dec_toks: int,
    pf_prompt: List[int],
    pf_toks: int = 16,
    to_s: float = 240.0,
    stop_after_pf: bool = False,
) -> Dict[str, Any]:
    dec_prompts = [_make_prompt(64, 10 + i) for i in range(n_dec)]
    stop_ev = threading.Event() if stop_after_pf else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_dec + 1) as ex:
        dec_futs = [ex.submit(_stream_hc, base_url, dec_prompts[i], dec_toks, to_s, stop_ev) for i in range(n_dec)]
        time.sleep(1.5)  # Wait until ALL decoders are solidly in steady decode!
        t_pf_start = time.perf_counter()
        pf_fut = ex.submit(_stream_hc, base_url, pf_prompt, pf_toks, to_s)
        pf_res = pf_fut.result(timeout=to_s + 30.0)
        if stop_ev is not None:
            stop_ev.set()
        dec_res = [f.result(timeout=to_s + 30.0) for f in dec_futs]
    errs = {f"dec_{i}": r["error"] for i, r in enumerate(dec_res) if r["error"]}
    if pf_res["error"]:
        errs["pf"] = pf_res["error"]

    t_pf_ft = pf_res["tok_times"][0] if pf_res["tok_times"] else t_pf_start
    pf_win_s = max(1e-6, t_pf_ft - t_pf_start)

    during_rates = []
    all_during_itls: List[float] = []
    for r in dec_res:
        dts = [t for t in r["tok_times"] if t_pf_start <= t <= t_pf_ft]
        during_rates.append(len(dts) / pf_win_s)
        for i in range(1, len(dts)):
            all_during_itls.append((dts[i] - dts[i - 1]) * 1000.0)

    return {
        "pf_ttft_ms": round(pf_win_s * 1000.0, 2),
        "dec_tok_s_mean": round(sum(during_rates) / n_dec, 2),
        "dec_agg_tok_s_during_pf": round(sum(during_rates), 2),
        "itl_p50_ms": _pct(all_during_itls, 0.50),
        "itl_p99_ms": _pct(all_during_itls, 0.99),
        "itl_max_ms": round(max(all_during_itls), 2) if all_during_itls else 0.0,
        "errors": errs,
    }


def run_single(base_url: str, mode: str, label: str, out_path: Path) -> int:
    load0 = _host_load()
    h0 = _get_json(base_url, "/health")
    if not label.startswith("master"):  # master has no arena
        assert_arena_guard_active(h0)
    pf_8k = _make_prompt(8192, 8192)
    pf_32k = _make_prompt(32768, 32768)

    data: Dict[str, Any] = {"label": label, "mode": mode, "load_start": load0, "health_start": h0}

    if mode == "full":
        c8 = _run_idle_batch(base_url, 8, 160)
        if c8["errors"]:
            raise RuntimeError(f"[{label}] client8 failed: {c8['errors']}")
        b4 = _run_idle_batch(base_url, 4, 160)
        if b4["errors"]:
            raise RuntimeError(f"[{label}] base_4dec failed: {b4['errors']}")
        r_4_8k = _run_concurrent(base_url, 4, 240, pf_8k, 16, 180.0)
        if r_4_8k["errors"]:
            raise RuntimeError(f"[{label}] 4dec_8k failed: {r_4_8k['errors']}")
        b7 = _run_idle_batch(base_url, 7, 160)
        if b7["errors"]:
            raise RuntimeError(f"[{label}] base_7dec failed: {b7['errors']}")
        r_7_8k = _run_concurrent(base_url, 7, 240, pf_8k, 16, 180.0)
        if r_7_8k["errors"]:
            raise RuntimeError(f"[{label}] 7dec_8k failed: {r_7_8k['errors']}")
        r_4_32k = _run_concurrent(base_url, 4, 720, pf_32k, 16, 360.0)
        if r_4_32k["errors"]:
            raise RuntimeError(f"[{label}] 4dec_32k failed: {r_4_32k['errors']}")

        _stream_hc(base_url, _make_prompt(64, 999), 8, 60.0)
        l64 = _stream_hc(base_url, _make_prompt(64, 1), 128, 60.0)
        if l64["error"]:
            raise RuntimeError(f"[{label}] lone_64 failed: {l64['error']}")
        l8k = _stream_hc(base_url, pf_8k, 16, 120.0)
        if l8k["error"]:
            raise RuntimeError(f"[{label}] lone_8k failed: {l8k['error']}")

        r_4_8k["kept_pct"] = round(100.0 * r_4_8k["dec_tok_s_mean"] / b4["per_stream_tok_s"], 1) if b4["per_stream_tok_s"] > 0 else 0.0
        r_7_8k["kept_pct"] = round(100.0 * r_7_8k["dec_tok_s_mean"] / b7["per_stream_tok_s"], 1) if b7["per_stream_tok_s"] > 0 else 0.0
        r_4_32k["kept_pct"] = round(100.0 * r_4_32k["dec_tok_s_mean"] / b4["per_stream_tok_s"], 1) if b4["per_stream_tok_s"] > 0 else 0.0

        data.update({
            "lone_64_ttft_ms": l64["ttft_ms"],
            "lone_dec_tok_s": l64["decode_tok_s"],
            "lone_8k_ttft_ms": l8k["ttft_ms"],
            "client8": c8,
            "base_4dec": b4,
            "4dec_8k": r_4_8k,
            "base_7dec": b7,
            "7dec_8k": r_7_8k,
            "4dec_32k": r_4_32k,
        })
    elif mode == "pf239k":
        b4 = _run_idle_batch(base_url, 4, 160)
        if b4["errors"]:
            raise RuntimeError(f"[{label}] base_4dec failed: {b4['errors']}")
        pf_239k = _make_prompt(239000, 239000)
        r_4_239k = _run_concurrent(base_url, 4, 12000, pf_239k, 32, 1200.0, stop_after_pf=True)
        if r_4_239k["errors"]:
            raise RuntimeError(f"[{label}] 4dec_239k failed: {r_4_239k['errors']}")
        r_4_239k["kept_pct"] = round(100.0 * r_4_239k["dec_tok_s_mean"] / b4["per_stream_tok_s"], 1) if b4["per_stream_tok_s"] > 0 else 0.0
        data.update({"base_4dec": b4, "4dec_239k": r_4_239k})
    else:
        b4 = _run_idle_batch(base_url, 4, 160)
        if b4["errors"]:
            raise RuntimeError(f"[{label}] base_4dec failed: {b4['errors']}")
        r_4_8k = _run_concurrent(base_url, 4, 280, pf_8k, 16, 180.0)
        if r_4_8k["errors"]:
            raise RuntimeError(f"[{label}] 4dec_8k failed: {r_4_8k['errors']}")
        r_4_8k["kept_pct"] = round(100.0 * r_4_8k["dec_tok_s_mean"] / b4["per_stream_tok_s"], 1) if b4["per_stream_tok_s"] > 0 else 0.0
        data.update({"base_4dec": b4, "4dec_8k": r_4_8k})

    data["health_end"] = _get_json(base_url, "/health")
    data["load_end"] = _host_load()
    data["contended"] = bool(load0["contended"] or data["load_end"]["contended"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    summary = {k: v for k, v in data.items() if k not in ("health_start", "health_end")}
    print(f"[TIMING:{label}] {json.dumps(summary)}", flush=True)
    return 0


def _med_rng(vals: List[float]) -> Dict[str, Any]:
    return {"median": round(statistics.median(vals), 2), "min": round(min(vals), 2), "max": round(max(vals), 2), "values": [round(v, 2) for v in vals]}


def aggregate(raw_dir: Path, out_path: Path) -> int:
    def _load(prefix: str) -> List[Dict[str, Any]]:
        rows = []
        for r in (1, 2, 3):
            p = raw_dir / f"b7_timing_{prefix}_r{r}.json"
            if p.is_file():
                rows.append(json.loads(p.read_text()))
        return rows

    m_rows = _load("master")
    b50_rows = _load("b7_050")
    b35_rows = _load("b7_035")
    b65_rows = _load("b7_065")

    def _agg_full(rows):
        return {
            "n_repeats": len(rows),
            "any_contended": any(r.get("contended") for r in rows),
            "lone_64_ttft_ms": _med_rng([r["lone_64_ttft_ms"] for r in rows]),
            "lone_8k_ttft_ms": _med_rng([r["lone_8k_ttft_ms"] for r in rows]),
            "lone_dec_tok_s": _med_rng([r["lone_dec_tok_s"] for r in rows]),
            "client8_steady_tok_s": _med_rng([r["client8"]["steady_agg_tok_s"] for r in rows]),
            "client8_wall_tok_s": _med_rng([r["client8"]["wall_agg_tok_s"] for r in rows]),
            "base_4dec_per_stream": _med_rng([r["base_4dec"]["per_stream_tok_s"] for r in rows]),
            "4dec_8k_kept_pct": _med_rng([r["4dec_8k"]["kept_pct"] for r in rows]),
            "4dec_8k_pf_ttft_ms": _med_rng([r["4dec_8k"]["pf_ttft_ms"] for r in rows]),
            "4dec_8k_itl_p50_ms": _med_rng([r["4dec_8k"]["itl_p50_ms"] for r in rows]),
            "4dec_8k_itl_p99_ms": _med_rng([r["4dec_8k"]["itl_p99_ms"] for r in rows]),
            "4dec_8k_itl_max_ms": _med_rng([r["4dec_8k"]["itl_max_ms"] for r in rows]),
            "7dec_8k_kept_pct": _med_rng([r["7dec_8k"]["kept_pct"] for r in rows]),
            "7dec_8k_pf_ttft_ms": _med_rng([r["7dec_8k"]["pf_ttft_ms"] for r in rows]),
            "7dec_8k_itl_p50_ms": _med_rng([r["7dec_8k"]["itl_p50_ms"] for r in rows]),
            "7dec_8k_itl_p99_ms": _med_rng([r["7dec_8k"]["itl_p99_ms"] for r in rows]),
            "4dec_32k_kept_pct": _med_rng([r["4dec_32k"]["kept_pct"] for r in rows]),
            "4dec_32k_pf_ttft_ms": _med_rng([r["4dec_32k"]["pf_ttft_ms"] for r in rows]),
            "4dec_32k_itl_p50_ms": _med_rng([r["4dec_32k"]["itl_p50_ms"] for r in rows]),
            "4dec_32k_itl_p99_ms": _med_rng([r["4dec_32k"]["itl_p99_ms"] for r in rows]),
        }

    def _agg_curve(rows):
        return {
            "n_repeats": len(rows),
            "any_contended": any(r.get("contended") for r in rows),
            "base_4dec_per_stream": _med_rng([r["base_4dec"]["per_stream_tok_s"] for r in rows]),
            "4dec_8k_kept_pct": _med_rng([r["4dec_8k"]["kept_pct"] for r in rows]),
            "4dec_8k_pf_ttft_ms": _med_rng([r["4dec_8k"]["pf_ttft_ms"] for r in rows]),
            "4dec_8k_itl_p50_ms": _med_rng([r["4dec_8k"]["itl_p50_ms"] for r in rows]),
            "4dec_8k_itl_p99_ms": _med_rng([r["4dec_8k"]["itl_p99_ms"] for r in rows]),
            "4dec_8k_itl_max_ms": _med_rng([r["4dec_8k"]["itl_max_ms"] for r in rows]),
        }

    m = _agg_full(m_rows)
    b50 = _agg_full(b50_rows)
    b35 = _agg_curve(b35_rows)
    b65 = _agg_curve(b65_rows)

    lone64_pct = (b50["lone_64_ttft_ms"]["median"] / m["lone_64_ttft_ms"]["median"] - 1.0) * 100.0
    lone8k_pct = (b50["lone_8k_ttft_ms"]["median"] / m["lone_8k_ttft_ms"]["median"] - 1.0) * 100.0
    lonedec_pct = (b50["lone_dec_tok_s"]["median"] / m["lone_dec_tok_s"]["median"] - 1.0) * 100.0

    merge_checks = {
        "b7_050_kept_pct_gt_master_35": b50["4dec_8k_kept_pct"]["median"] > max(40.0, m["4dec_8k_kept_pct"]["median"] + 10.0),
        "b7_050_8k_ttft_le_master_11_5s": b50["4dec_8k_pf_ttft_ms"]["median"] <= 11500.0,
        "lone_64_within_1pct": abs(lone64_pct) <= 1.0,
        "lone_8k_within_1pct": abs(lone8k_pct) <= 1.0,
        "lone_dec_within_1pct": abs(lonedec_pct) <= 1.0,
        "deltas_pct": {
            "lone_64_ttft_pct": round(lone64_pct, 2),
            "lone_8k_ttft_pct": round(lone8k_pct, 2),
            "lone_dec_tok_s_pct": round(lonedec_pct, 2),
        },
        "clean_cpu_all": not (m["any_contended"] or b50["any_contended"] or b35["any_contended"] or b65["any_contended"]),
    }

    summary = {
        "b7_commit": subprocess.check_output(["git", "-C", "/home/ttuser/work/nemochonk-b7", "rev-parse", "--short", "HEAD"], text=True).strip(),
        "master_commit": subprocess.check_output(["git", "-C", "/home/ttuser/work/nemochonk", "rev-parse", "--short", "HEAD"], text=True).strip(),
        "master": m,
        "b7_share_050": b50,
        "b7_share_035": b35,
        "b7_share_065": b65,
        "merge_checks": merge_checks,
        "all_pass": all(v for k, v in merge_checks.items() if isinstance(v, bool)),
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "curve", "pf239k", "agg"), required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8019")
    ap.add_argument("--label", default="")
    ap.add_argument("--raw-dir", default="/home/ttuser/work/nemochonk-b7/raw")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "agg":
        return aggregate(Path(args.raw_dir), Path(args.out))
    return run_single(args.base_url, args.mode, args.label, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
