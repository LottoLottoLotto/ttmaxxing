#!/usr/bin/env python3
"""B7 vs master alternating timing gate client (normal guard settings, strict accounting OFF).

Modes:
  --mode full   : lone_64, lone_8k, lone_dec, 8client, base_4dec, 4dec_8k, base_7dec, 7dec_8k, 4dec_32k
  --mode curve  : base_4dec + 4dec_8k (for share=0.35 and share=0.65 curve points)
  --mode agg    : aggregate 3-repeat JSON files into final summary with medians, ranges, and merge-rule checks
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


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


def _stream_req(base_url: str, prompt_ids: List[int], max_tokens: int, timeout_s: float = 180.0, spec_k: int = -1) -> Dict[str, Any]:
    payload_dict: Dict[str, Any] = {
        "model": "nemochonk",
        "prompt_token_ids": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if spec_k >= 0:
        payload_dict["spec_k"] = spec_k
    body = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    tok_times: List[float] = []
    finish_reason: Optional[str] = None
    err: Optional[str] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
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
    t_end = time.perf_counter()
    if err is None and (finish_reason is None or len(tok_times) == 0):
        err = f"premature/empty EOF after {len(tok_times)}/{max_tokens} (finish={finish_reason})"
    ttft_ms = (tok_times[0] - t0) * 1000.0 if tok_times else -1.0
    itls = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    itls_sorted = sorted(itls)
    def _pct(p: float) -> float:
        if not itls_sorted:
            return 0.0
        idx = min(len(itls_sorted) - 1, max(0, int(round(p * (len(itls_sorted) - 1)))))
        return round(itls_sorted[idx], 2)
    dec_s = (tok_times[-1] - tok_times[0]) if len(tok_times) >= 2 else 0.0
    dec_tok_s = ((len(tok_times) - 1) / dec_s) if dec_s > 0 else 0.0
    return {
        "n_toks": len(tok_times),
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round((t_end - t0) * 1000.0, 2),
        "decode_tok_s": round(dec_tok_s, 2),
        "itl_p50_ms": _pct(0.50),
        "itl_p99_ms": _pct(0.99),
        "itl_max_ms": round(max(itls), 2) if itls else 0.0,
        "finish_reason": finish_reason,
        "error": err,
    }


def _run_concurrent(base_url: str, n_dec: int, dec_toks: int, pf_prompt: List[int], pf_toks: int = 16, to_s: float = 180.0) -> Dict[str, Any]:
    dec_prompts = [_make_prompt(64, 10 + i) for i in range(n_dec)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_dec + 1) as ex:
        dec_futs = [ex.submit(_stream_req, base_url, dec_prompts[i], dec_toks, to_s) for i in range(n_dec)]
        time.sleep(0.45)
        pf_fut = ex.submit(_stream_req, base_url, pf_prompt, pf_toks, to_s)
        pf_res = pf_fut.result(timeout=to_s + 30.0)
        dec_res = [f.result(timeout=to_s + 30.0) for f in dec_futs]
    errs = {f"dec_{i}": r["error"] for i, r in enumerate(dec_res) if r["error"]}
    if pf_res["error"]:
        errs["pf"] = pf_res["error"]
    return {
        "pf_ttft_ms": pf_res["ttft_ms"],
        "dec_tok_s_mean": round(sum(r["decode_tok_s"] for r in dec_res) / n_dec, 2),
        "itl_p50_ms": round(sum(r["itl_p50_ms"] for r in dec_res) / n_dec, 2),
        "itl_p99_ms": max(r["itl_p99_ms"] for r in dec_res),
        "itl_max_ms": max(r["itl_max_ms"] for r in dec_res),
        "errors": errs,
    }


def _run_idle_batch(base_url: str, n_clients: int, max_toks: int = 128) -> Dict[str, Any]:
    prompts = [_make_prompt(64, 10 + i) for i in range(n_clients)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_clients) as ex:
        futs = [ex.submit(_stream_req, base_url, prompts[i], max_toks, 120.0) for i in range(n_clients)]
        res = [f.result(timeout=130.0) for f in futs]
    wall_s = time.perf_counter() - t0
    tot_toks = sum(r["n_toks"] for r in res)
    per_stream = round(sum(r["decode_tok_s"] for r in res) / n_clients, 2)
    return {
        "per_stream_tok_s": per_stream,
        "steady_agg_tok_s": round(sum(r["decode_tok_s"] for r in res), 2),
        "wall_agg_tok_s": round(tot_toks / wall_s, 2) if wall_s > 0 else 0.0,
        "errors": {f"c_{i}": r["error"] for i, r in enumerate(res) if r["error"]},
    }


def run_single(base_url: str, mode: str, label: str, out_path: Path) -> int:
    load0 = _host_load()
    h0 = _get_json(base_url, "/health")
    pf_8k = _make_prompt(8192, 8192)
    pf_32k = _make_prompt(32768, 32768)

    data: Dict[str, Any] = {"label": label, "mode": mode, "load_start": load0, "health_start": h0}

    if mode == "full":
        # Run batched rows BEFORE lone solo rows on BOTH servers (master e4731c8 has a
        # dangling-solo-trace bug when switching solo -> batched; B7 fixes it).
        c8 = _run_idle_batch(base_url, 8, 128)
        if c8["errors"]:
            raise RuntimeError(f"[{label}] client8 failed: {c8['errors']}")
        b4 = _run_idle_batch(base_url, 4, 128)
        if b4["errors"]:
            raise RuntimeError(f"[{label}] base_4dec failed: {b4['errors']}")
        r_4_8k = _run_concurrent(base_url, 4, 160, pf_8k, 16, 180.0)
        if r_4_8k["errors"]:
            raise RuntimeError(f"[{label}] 4dec_8k failed: {r_4_8k['errors']}")
        b7 = _run_idle_batch(base_url, 7, 128)
        if b7["errors"]:
            raise RuntimeError(f"[{label}] base_7dec failed: {b7['errors']}")
        r_7_8k = _run_concurrent(base_url, 7, 160, pf_8k, 16, 180.0)
        if r_7_8k["errors"]:
            raise RuntimeError(f"[{label}] 7dec_8k failed: {r_7_8k['errors']}")
        r_4_32k = _run_concurrent(base_url, 4, 320, pf_32k, 16, 300.0)
        if r_4_32k["errors"]:
            raise RuntimeError(f"[{label}] 4dec_32k failed: {r_4_32k['errors']}")

        # Warm 1 tiny solo request, then measure lone 64-tok and lone 8K
        _stream_req(base_url, _make_prompt(64, 999), 8, 60.0)
        l64 = _stream_req(base_url, _make_prompt(64, 1), 128, 60.0)
        if l64["error"]:
            raise RuntimeError(f"[{label}] lone_64 failed: {l64['error']}")
        l8k = _stream_req(base_url, pf_8k, 16, 120.0)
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
    else:
        b4 = _run_idle_batch(base_url, 4, 128)
        r_4_8k = _run_concurrent(base_url, 4, 160, pf_8k, 16, 180.0)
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
            "4dec_8k_kept_pct": _med_rng([r["4dec_8k"]["kept_pct"] for r in rows]),
            "4dec_8k_pf_ttft_ms": _med_rng([r["4dec_8k"]["pf_ttft_ms"] for r in rows]),
            "4dec_8k_itl_p50_ms": _med_rng([r["4dec_8k"]["itl_p50_ms"] for r in rows]),
            "4dec_8k_itl_p99_ms": _med_rng([r["4dec_8k"]["itl_p99_ms"] for r in rows]),
        }

    m = _agg_full(m_rows)
    b50 = _agg_full(b50_rows)
    b35 = _agg_curve(b35_rows)
    b65 = _agg_curve(b65_rows)

    lone64_pct = (b50["lone_64_ttft_ms"]["median"] / m["lone_64_ttft_ms"]["median"] - 1.0) * 100.0
    lone8k_pct = (b50["lone_8k_ttft_ms"]["median"] / m["lone_8k_ttft_ms"]["median"] - 1.0) * 100.0
    lonedec_pct = (b50["lone_dec_tok_s"]["median"] / m["lone_dec_tok_s"]["median"] - 1.0) * 100.0

    merge_checks = {
        "b7_050_kept_pct_gt_master_35": b50["4dec_8k_kept_pct"]["median"] > max(40.0, m["4dec_8k_kept_pct"]["median"] + 5.0),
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
        "b7_commit": "62d42b6",
        "master_commit": "e4731c8",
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
    ap.add_argument("--mode", choices=("full", "curve", "agg"), required=True)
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
