#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Lone prompts of 1..20 tokens and a reused prefix, with drafts and without, against a running server.

    run_short_prompt_http.py --base-url http://127.0.0.1:8019 --out raw/short_prompt_http.json

Drafts must not change the text: every answer has to equal the one with spec_k=0. The API refuses 1-token prompts (400).
On a server that saves prefixes (`--prefix-cache-gb` above 0), the requests must report the cached tokens of the longest
prefix that can be used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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


def health(base_url: str) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{base_url}/health", timeout=20.0) as resp:
        return json.loads(resp.read())


def after_saves(base_url: str) -> None:
    """A prefix can be used when it is saved completely, which goes on after the answer."""
    until = time.monotonic() + 30.0
    while health(base_url)["prefix_cache"]["saving"]:
        if time.monotonic() > until:
            raise RuntimeError("the server has been saving prefixes for 30 s")
        time.sleep(0.01)


def check_reused_prefix(base_url: str, saves_prefixes: bool) -> Dict[str, Any]:
    """A prompt, then the prompt with more tokens; the second answer must equal the one without reuse.

    A prefix is reused up to a cut of the chunk plan (`ttmx/core/chunk_plan.py`), so short ones are not. The longer prompt
    is saved too, so from its second time on it can start from its own prefix, which may be longer than the common one.
    """
    failures: Dict[str, Any] = {}
    # tokens, more tokens, prefix in common with the first prompt, prefix of the longer prompt itself
    for base, more, common, own in (
        (300, 40, 0, 0), (2100, 12, 2048, 2048), (2100, 2500, 0, 4096), (4100, 300, 4096, 4096), (8200, 9, 8192, 8192),
    ):
        first = make_prompt(base, base)
        longer = first + make_prompt(more, base + 1)
        runs = {"no reuse": complete(base_url, longer, 0, reuse=False, max_tokens=128)}
        for k in DRAFTS:
            for prompt, tokens in ((first, 2), (longer, 128)):
                if saves_prefixes:
                    after_saves(base_url)
                runs[str(k)] = complete(base_url, prompt, k, reuse=True, max_tokens=tokens)
        ref = runs["no reuse"]
        cached = [runs[str(k)].get("cached") for k in DRAFTS]
        # the first time is only the first if no earlier run has left the longer prompt in the store
        right = cached[0] in (common, own) and set(cached[1:]) == {own} if saves_prefixes else set(cached) == {0}
        if not right or any(r["status"] != 200 or r["text"] != ref["text"] for r in runs.values()):
            failures[f"{base}+{more}"] = runs
    return {"passed": not failures, "prefix_was_reused": saves_prefixes, "failures": failures}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8019")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    state = health(args.base_url)
    slots = int(state["total_slots"])
    res = {
        "total_slots": slots,
        "lone_1_to_20_tokens": check_lone_lengths(args.base_url),
        "reused_prefix": check_reused_prefix(args.base_url, bool((state["prefix_cache"] or {}).get("budget_gb"))),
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
