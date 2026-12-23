#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Lone prompts of 1..20 tokens and a reused prefix, with drafts and without, against a running server.

    run_short_prompt_http.py --base-url http://127.0.0.1:8019 --out raw/short_prompt_http.json

Drafts must not change the text: every answer has to equal the one with spec_k=0. The API refuses 1-token prompts (400).
Only a single-slot server reuses prefixes; there the second request must report cached tokens.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DRAFTS: Tuple[Optional[int], ...] = (0, None, 1)  # None: the server's default


def complete(base_url: str, prompt: List[int], spec_k: Optional[int], *, reuse: bool, max_tokens: int = 24) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": "nemochonk", "prompt_token_ids": prompt, "max_tokens": max_tokens, "temperature": 0.0, "prefix_reuse": reuse,
    }
    if spec_k is not None:
        body["spec_k"] = spec_k
    req = urllib.request.Request(
        f"{base_url}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "error": exc.read().decode(errors="replace")[:300]}
    usage = out["usage"]
    return {
        "status": 200, "text": out["choices"][0]["text"], "tokens": usage["completion_tokens"],
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
    }


def make_prompt(n: int, seed: int) -> List[int]:
    return [250 + (seed * 97 + i * 29) % 15000 for i in range(n)]


def check_lone_lengths(base_url: str) -> Dict[str, Any]:
    """One request at a time; {"passed", "failures"}."""
    failures: Dict[str, Any] = {}
    one = complete(base_url, make_prompt(1, 1), None, reuse=False)
    if one["status"] != 400:
        failures["1"] = one
    for n in range(2, 21):
        runs = {str(k): complete(base_url, make_prompt(n, n), k, reuse=False) for k in DRAFTS}
        ref = runs["0"]
        if any(r["status"] != 200 or r["tokens"] < 1 or r["text"] != ref["text"] for r in runs.values()):
            failures[str(n)] = runs
    return {"passed": not failures, "failures": failures}


def check_reused_prefix(base_url: str, single_slot: bool) -> Dict[str, Any]:
    """A prompt, then the prompt with more tokens; the second answer must equal the one without reuse.

    A prefix is reused up to a cut of the chunk plan (`ttmx/core/chunk_plan.py`), so short ones are not.
    """
    failures: Dict[str, Any] = {}
    for base, more, reused in ((300, 40, 0), (2100, 12, 2048), (2100, 2500, 0), (4100, 300, 4096), (8200, 9, 8192)):
        first = make_prompt(base, base)
        longer = first + make_prompt(more, base + 1)
        runs = {"no reuse": complete(base_url, longer, 0, reuse=False, max_tokens=128)}
        for k in DRAFTS:
            complete(base_url, first, k, reuse=True, max_tokens=2)
            runs[str(k)] = complete(base_url, longer, k, reuse=True, max_tokens=128)
        ref = runs["no reuse"]
        if any(
            r["status"] != 200 or r["text"] != ref["text"] or (single_slot and r is not ref and r["cached"] != reused)
            for r in runs.values()
        ):
            failures[f"{base}+{more}"] = runs
    return {"passed": not failures, "prefix_was_reused": single_slot, "failures": failures}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8019")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with urllib.request.urlopen(f"{args.base_url}/health", timeout=20.0) as resp:
        slots = int(json.loads(resp.read())["total_slots"])
    res = {
        "total_slots": slots,
        "lone_1_to_20_tokens": check_lone_lengths(args.base_url),
        "reused_prefix": check_reused_prefix(args.base_url, slots == 1),
    }
    res["all_pass"] = res["lone_1_to_20_tokens"]["passed"] and res["reused_prefix"]["passed"]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n")
    for name in ("lone_1_to_20_tokens", "reused_prefix"):
        print(f"[short-prompt] {name}: passed={res[name]['passed']} failing={list(res[name]['failures'])}", flush=True)
    print(f"[short-prompt] slots={slots} all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
