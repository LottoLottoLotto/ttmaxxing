#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Time to the first and second token of short prompts, one user, against a running server.

    run_short_ttft_http.py --label master --out raw/short_ttft_master.json

Run it once per build, on an otherwise idle server, and compare the medians. The prompts are the same for every build,
and the generated text is stored so that two builds can be compared with --reference FILE.
"""
from __future__ import annotations

import argparse
import http.client
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


def stream(host: str, port: int, prompt: List[int], max_tokens: int) -> Dict[str, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=120.0)
    body = {"model": "nemochonk", "prompt_token_ids": prompt, "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    t0 = time.perf_counter()
    conn.request("POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    times, text = [], []
    for raw in resp:
        line = raw.decode().strip()
        if line == "data: [DONE]":
            break
        if not line.startswith("data: "):
            continue
        obj = json.loads(line[6:])
        if "error" in obj:
            raise RuntimeError(f"stream error: {obj['error']}")
        choice = (obj.get("choices") or [{}])[0]
        if choice.get("text") or ("text" in choice and choice.get("finish_reason") is None):
            times.append((time.perf_counter() - t0) * 1000.0)
            text.append(choice["text"])
    conn.close()
    if len(times) < 2:
        raise RuntimeError(f"only {len(times)} tokens for a prompt of {len(prompt)}")
    return {"first_ms": times[0], "second_ms": times[1], "text": "".join(text)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--label", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[8, 17, 64, 100, 128, 512, 8192])
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--reference", default="", help="result file of another build; its texts must be equal")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res: Dict[str, Any] = {"label": args.label, "lengths": {}}
    for n in args.lengths:
        rng = random.Random(n)
        prompts = [[rng.randrange(100, 30000) for _ in range(n)] for _ in range(args.reps + 1)]
        rows = []
        try:
            rows = [stream(args.host, args.port, p, args.max_tokens) for p in prompts][1:]  # the first one warms up
        except RuntimeError as exc:
            res["lengths"][str(n)] = {"error": str(exc)}
        else:
            res["lengths"][str(n)] = {
                k: {"median": round(statistics.median(r[k] for r in rows), 1), "min": round(min(r[k] for r in rows), 1),
                    "max": round(max(r[k] for r in rows), 1)}
                for k in ("first_ms", "second_ms")
            }
            res["lengths"][str(n)]["texts"] = [r["text"] for r in rows]
        print(f"[short-ttft] {args.label} L={n}: "
              f"{json.dumps({k: v for k, v in res['lengths'][str(n)].items() if k != 'texts'})}", flush=True)
    ok = not any("error" in r for r in res["lengths"].values())
    if args.reference:
        ref = json.loads(Path(args.reference).read_text())["lengths"]
        res["equal_text"] = {n: r.get("texts") == ref.get(n, {}).get("texts") for n, r in res["lengths"].items()}
        ok = ok and all(res["equal_text"].values())
        print(f"[short-ttft] text equal to {args.reference}: {res['equal_text']}", flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
