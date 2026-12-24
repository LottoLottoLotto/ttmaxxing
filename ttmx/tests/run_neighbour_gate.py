#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Situations of a multi-slot server that must not change an answer. Every text is compared with a lone reference.

    run_neighbour_gate.py --base-url http://127.0.0.1:8019 --out raw/neighbour_gate.json [--only fragmented_pool ...]

A reference is one greedy request without drafts on an otherwise empty server, so its KV blocks are 1..n.

  arrival          prompts of 18..4,200 tokens arrive while another user decodes
  short_arrival    prompts of 2..16 tokens arrive while another user decodes
  burst            several prompts of 17..64 tokens at once, on an empty server and while another user decodes; some leave early
  crossing         answers that cross 2,048 and 8,192 tokens: alone with drafts, and next to another user
  long_neighbour   a user above 2,048 tokens next to three short ones
  two_users        exactly two users
  join             other users join while a lone answer with drafts is running
  sampled          several sampled users with different settings, against each one alone
  fragmented_pool  a lone user of 3,000 and of 9,000 tokens whose blocks are scattered, and mostly high in the pool
  expensive        users with the settings that cost the host most, next to a greedy one
  behind_long      short prompts, and a second long one, arrive while a prompt of 100,000 tokens is being prefilled, which was
                   alone before or had a neighbour: also their first tokens must come within FIRST_TOKEN_S
                   In the last two a user who decodes all the time must get its tokens in time: half of the gaps below GAP_MS
  resume           prompts that start from saved prefixes: saved and resumed alone, next to others, and one after the other

References never use saved prefixes, and by default only `resume` does. With `--reuse` all compared requests save and use
them, and every scenario runs twice, so that the second round starts from what the first has saved.

Engine errors in a stream cannot be provoked from outside; test_neighbour_gate_cpu.py covers them.
"""
from __future__ import annotations

import argparse
import http.client
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ttmx.core.stop import MAX_STOP_LENGTH, MAX_STOPS  # noqa: E402
from ttmx.tests.arena_health import assert_arena_guard_active  # noqa: E402

TOKENS = 128
LONG_PROMPT, FIRST_TOKEN_S = 100_000, 4.0  # a chunk takes up to two seconds next to users who decode
GAP_MS = 100.0  # next to a prompt in prefill it was 21 to 46 ms on 2026-12-24, by the number of users
Answer = Dict[str, Any]


class Request(threading.Thread):
    """One streamed completion in the background."""

    def __init__(self, gate: "Gate", prompt: List[int], max_tokens: int = TOKENS, **options: Any) -> None:
        super().__init__(daemon=True)
        self.address, self.body = gate.address, {
            "model": "nemochonk", "prompt_token_ids": prompt, "max_tokens": max_tokens, "temperature": 0.0,
            "prefix_reuse": gate.reuse, "stream": True, **options,
        }
        self.text: List[str] = []
        self.times: List[float] = []
        self.error: Optional[str] = None
        self.finished = False
        self.started, self.first_s = time.monotonic(), None  # seconds to the first piece of text
        self.tokens = threading.Semaphore(0)
        self._stop_reading = threading.Event()
        self.start()

    def run(self) -> None:
        conn = http.client.HTTPConnection(*self.address, timeout=600.0)
        try:
            conn.request("POST", "/v1/completions", json.dumps(self.body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if self._stop_reading.is_set():
                    return
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(f"stream error: {event['error']}")
                choice = event["choices"][0]
                if choice.get("text"):
                    self.first_s = self.first_s or time.monotonic() - self.started
                    self.text.append(choice["text"])
                    self.times.append(time.monotonic())
                    self.tokens.release()
                self.finished = self.finished or choice.get("finish_reason") is not None
            if not self.finished:
                raise RuntimeError("the stream ended without a finish reason")
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            conn.close()
            for _ in range(10_000):  # nobody waits for a request that is over
                self.tokens.release()

    def wait_for(self, tokens: int) -> "Request":
        for _ in range(tokens):
            if not self.tokens.acquire(timeout=600.0):
                raise RuntimeError("no token for 600 s")
        return self

    def cancel(self) -> None:
        self._stop_reading.set()

    def answer(self) -> Answer:
        self.join(1200.0)
        return {"text": "".join(self.text), "error": self.error}


class Gate:
    def __init__(self, base_url: str, reuse: bool = False) -> None:
        self.reuse = reuse
        host, port = base_url.split("//")[-1].rstrip("/").split(":")
        self.address, self.base_url = (host, int(port)), base_url
        self.references: Dict[str, Answer] = {}
        self.failures: List[Dict[str, Any]] = []

    def health(self) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=30.0) as resp:
            return json.loads(resp.read())

    def wait_free(self, blocks: Optional[int] = None) -> None:
        """Until exactly `blocks` KV blocks are free (default: all)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120.0:
            h = self.health()
            if h["kv_blocks_free"] == (h["kv_blocks_total"] if blocks is None else blocks):
                return
            time.sleep(0.005)
        raise RuntimeError(f"KV blocks free: {h['kv_blocks_free']}, expected {blocks if blocks is not None else 'all'}")

    def reference(self, prompt: List[int], max_tokens: int = TOKENS, **options: Any) -> Answer:
        options = {"spec_k": 0, **options, "prefix_reuse": False}
        key = json.dumps([prompt, max_tokens, options])
        if key not in self.references:
            self.wait_free()
            got = Request(self, prompt, max_tokens, **options).answer()
            if got["error"] or not got["text"]:
                raise RuntimeError(f"the reference of {len(prompt)} tokens failed: {got}")
            self.references[key] = got
        return self.references[key]

    def compare(self, what: str, got: Answer, expected: Answer) -> None:
        if got["error"] or got["text"] != expected["text"]:
            a, b = got["text"], expected["text"]
            same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            self.failures.append({
                "what": what, "error": got["error"], "equal_characters": same, "of": len(b),
                "got": a[same : same + 60], "expected": b[same : same + 60],
            })


def prompt(n: int, seed: int) -> List[int]:
    return [250 + (seed * 97 + i * 29) % 15000 for i in range(n)]


def neighbour(gate: Gate, seed: int = 900) -> Request:
    """A short prompt with a long answer that is decoding when this returns; cancel it afterwards."""
    return Request(gate, prompt(24, seed), 20_000, spec_k=0).wait_for(3)


def check_gaps(gate: Gate, what: str, user: Request, since: float) -> None:
    """Whether a user who decodes got its tokens in time from `since` on."""
    times = [t for t in list(user.times) if t >= since]
    gaps = sorted((b - a) * 1e3 for a, b in zip(times, times[1:]))
    if len(gaps) < 20:
        gate.failures.append({"what": f"{what}: the neighbour got only {len(times)} tokens"})
        return
    median, high = statistics.median(gaps), gaps[int(len(gaps) * 0.99)]
    print(f"[neighbour-gate] {what}: gaps of the neighbour: median {median:.0f}, 99% {high:.0f}, longest {gaps[-1]:.0f} ms", flush=True)
    if median > GAP_MS:
        gate.failures.append({"what": f"{what}: half of the neighbour's gaps are longer than {median:.0f} ms, limit {GAP_MS:.0f}"})


def next_to_a_neighbour(gate: Gate, prompts: Sequence[List[int]], at_once: int, max_tokens: int = TOKENS) -> None:
    expected = [gate.reference(p, max_tokens) for p in prompts]
    gate.wait_free()
    other = neighbour(gate)
    for i in range(0, len(prompts), at_once):
        group = [Request(gate, p, max_tokens) for p in prompts[i : i + at_once]]
        for p, r, e in zip(prompts[i:], group, expected[i:]):
            gate.compare(f"{len(p)} tokens next to a neighbour", r.answer(), e)
    if other.error or other.finished:
        gate.failures.append({"what": "the neighbour ended before the others", "error": other.error})
    other.cancel()


def arrival(gate: Gate) -> None:
    lengths = (18, 43, 64, 65, 66, 100, 128, 129, 200, 300, 1000, 2047, 2100, 2164, 2228, 2292, 3000, 4095, 4097, 4111, 4200)
    next_to_a_neighbour(gate, [prompt(n, n) for n in lengths], at_once=5)


def short_arrival(gate: Gate) -> None:
    next_to_a_neighbour(gate, [prompt(n, n) for n in (2, 3, 5, 9, 15, 16, 17)], at_once=4)


def burst(gate: Gate) -> None:
    """A server with TTMX_GROUP_PREFILL takes them in groups, which /health must show."""
    prompts = [prompt(n, n) for n in (17, 64, 31, 43, 32, 50, 33, 18)]
    options = [dict(spec_k=0) if i % 3 == 1 else dict(temperature=0.8, seed=i) if i % 3 == 2 else {} for i in range(len(prompts))]
    expected = [gate.reference(p, **{k: v for k, v in o.items() if k != "spec_k"}) for p, o in zip(prompts, options)]
    before = gate.health()["prompts_prefilled_together"]
    for neighbours in (0, 1, 3):
        for first in (0, 3):  # other prompts share a group
            gate.wait_free()
            others = [neighbour(gate, 900 + i) for i in range(neighbours)]
            users = [(first + i) % len(prompts) for i in range(8 - neighbours)]
            requests = [Request(gate, prompts[u], **options[u]) for u in users]
            leaving = requests[2]
            leaving.wait_for(1).cancel()
            for u, r in zip(users, requests):
                if r is not leaving:
                    gate.compare(f"{len(prompts[u])} tokens, {len(users)} at once next to {neighbours}", r.answer(), expected[u])
            for other in others:
                if other.error or other.finished:
                    gate.failures.append({"what": "a neighbour ended before the others", "error": other.error})
                other.cancel()
    health = gate.health()
    if health["flags"].get("group_prefill") and health["prompts_prefilled_together"] - before < 12:
        gate.failures.append({"what": f"only {health['prompts_prefilled_together'] - before} prompts were prefilled together"})


def crossing(gate: Gate) -> None:
    prompts = [prompt(n, n) for n in (1980, 8050)]
    for p in prompts:
        expected = gate.reference(p, 256)
        for spec_k in (-1, 1):
            gate.wait_free()
            gate.compare(f"{len(p)} tokens alone, spec_k={spec_k}", Request(gate, p, 256, spec_k=spec_k).answer(), expected)
    next_to_a_neighbour(gate, prompts, at_once=2, max_tokens=256)


def together(gate: Gate, prompts: Sequence[List[int]], first_decodes: bool = True, max_tokens: int = TOKENS) -> None:
    expected = [gate.reference(p, max_tokens) for p in prompts]
    gate.wait_free()
    requests = [Request(gate, prompts[0], max_tokens)]
    if first_decodes:
        requests[0].wait_for(5)
    requests += [Request(gate, p, max_tokens) for p in prompts[1:]]
    for i, (p, r, e) in enumerate(zip(prompts, requests, expected)):
        gate.compare(f"user {i} of {len(prompts)}, {len(p)} tokens", r.answer(), e)


def long_neighbour(gate: Gate) -> None:
    together(gate, [prompt(3000, 1), prompt(30, 2), prompt(50, 3), prompt(64, 4)], max_tokens=256)


def two_users(gate: Gate) -> None:
    together(gate, [prompt(40, 5), prompt(60, 6)])
    together(gate, [prompt(2500, 7), prompt(2600, 8)])


def join(gate: Gate) -> None:
    lone, others = prompt(80, 9), [prompt(50, 10), prompt(700, 11)]
    expected, expected_others = gate.reference(lone, 256), [gate.reference(p) for p in others]
    for spec_k in (-1, 1):
        for after in (1, 20):
            gate.wait_free()
            first = Request(gate, lone, 256, spec_k=spec_k).wait_for(after)
            joined = [Request(gate, p) for p in others]
            what = f"spec_k={spec_k}, joined after {after} tokens"
            gate.compare(f"lone user, {what}", first.answer(), expected)
            for p, r, wanted in zip(others, joined, expected_others):
                gate.compare(f"joining user of {len(p)} tokens, {what}", r.answer(), wanted)


def sampled(gate: Gate) -> None:
    users = [
        (prompt(30 + 11 * i, 20 + i), dict(temperature=t, min_p=m, seed=100 + i))
        for i, (t, m) in enumerate(((1.0, 0.005), (0.7, 0.05), (1.0, 0.0), (1.3, 0.02), (0.3, 0.005), (1.0, 0.1)))
    ]
    expected = [gate.reference(p, **o) for p, o in users]
    gate.wait_free()
    requests = [Request(gate, p, **o) for p, o in users]
    for (p, o), r, e in zip(users, requests, expected):
        gate.compare(f"sampled {o}", r.answer(), e)


def expensive(gate: Gate) -> None:
    """Whatever a request may ask for: for the draws every token of the vocabulary is a candidate or must be ranked, and as many
    and as long stop strings as are allowed, all of which begin like the answer to come."""
    settings = (dict(temperature=2.0, min_p=0.0), dict(temperature=2.0, min_p=0.0, top_p=0.95), dict(temperature=1.0, min_p=0.0, top_p=0.999999),
                dict(temperature=2.0, min_p=1e-9, top_k=262_143, top_p=0.9999), dict(temperature=1.0, min_p=0.0, top_k=200_000), dict(temperature=0.0))
    users = [(prompt(30 + 11 * i, 40 + i), {**o, "seed": 200 + i}) for i, o in enumerate(settings)]
    begins = gate.reference(users[-1][0])["text"][:MAX_STOP_LENGTH - 10]
    users[-1][1]["stop"] = [f"{begins}#{i}" for i in range(MAX_STOPS)]
    expected = [gate.reference(p, **o) for p, o in users]
    gate.wait_free()
    other = neighbour(gate)
    since = time.monotonic()
    requests = [Request(gate, p, **o) for p, o in users]
    for (p, o), r, e in zip(users, requests, expected):
        gate.compare(f"expensive {str(o)[:120]}", r.answer(), e)
    check_gaps(gate, "next to the most expensive settings", other, since)
    other.cancel()


def fragmented_pool(gate: Gate) -> None:
    """Fill the pool with holders, free two small ones at its start, and leave the rest just before the lone prefill."""
    total, hole, end_run = gate.health()["kv_blocks_total"], 20, 1200
    big = (total - 3 * hole - end_run) // 2
    max_ctx = gate.health()["max_seq_len"]
    if big * 64 > max_ctx or big <= end_run:
        raise RuntimeError(f"holders of {big} blocks do not fit this server ({total} blocks, {max_ctx} tokens)")
    need = end_run + hole + 10  # more than any free run, so the blocks come from both holes and the end of the pool
    for n in (3000, 9000):
        target = prompt(n, 30 + n)
        expected = gate.reference(target)
        gate.wait_free()
        before = gate.health()["lone_requests_off_first_blocks"]
        holders = [
            Request(gate, prompt(24, 40 + i), blocks * 64 - 24, spec_k=0).wait_for(1)
            for i, blocks in enumerate((hole, hole, hole, big, total - 3 * hole - end_run - big))
        ]
        gate.wait_free(end_run)
        holders[0].cancel()
        holders[2].cancel()
        gate.wait_free(end_run + 2 * hole)
        lone = Request(gate, target, need * 64 - n, spec_k=0)
        gate.wait_free(end_run + 2 * hole - need)  # admitted; its blocks are being wiped
        for h in (holders[1], holders[3], holders[4]):
            h.cancel()
        lone.wait_for(TOKENS)
        lone.cancel()
        text = "".join(lone.text)[: len(expected["text"])]
        gate.compare(f"lone user of {n} tokens on scattered blocks", {"text": text, "error": lone.error}, expected)
        if gate.health()["lone_requests_off_first_blocks"] != before + 1:
            gate.failures.append({"what": f"{n} tokens: the user was not alone when its prompt started; run it again"})


def behind_long(gate: Gate) -> None:
    long, second = prompt(LONG_PROMPT, 81), prompt(LONG_PROMPT // 5, 82)
    shorts = [prompt(n, 83 + n) for n in (5, 30, 60, 700, 2000)]
    expected = {len(p): gate.reference(p, 32) for p in (long, second, *shorts)}
    for neighbours in (0, 1):
        gate.wait_free()
        others = [neighbour(gate) for _ in range(neighbours)]
        what = f"behind {LONG_PROMPT} tokens, {neighbours} neighbours"
        since, first = time.monotonic(), Request(gate, long, 32)
        time.sleep(1.0)
        requests = [Request(gate, p, 32) for p in shorts]
        time.sleep(1.0)
        requests += [Request(gate, second, 32), Request(gate, shorts[1], 32)]  # behind two long ones
        for r in (first, *requests):
            n = len(r.body["prompt_token_ids"])
            gate.compare(f"{n} tokens {what}", r.answer(), expected[n])
            if n <= 2048 and not (r.first_s and r.first_s <= FIRST_TOKEN_S):
                gate.failures.append({"what": f"{n} tokens {what}: first token after {r.first_s} s, limit {FIRST_TOKEN_S}"})
        print(f"[neighbour-gate] {what}: first tokens after {[round(r.first_s or -1, 2) for r in (first, *requests)]} s", flush=True)
        for other in others:
            check_gaps(gate, what, other, since)
            if other.error or other.finished:
                gate.failures.append({"what": "the neighbour ended before the others", "error": other.error})
            other.cancel()


def resume(gate: Gate) -> None:
    if not gate.health()["prefix_cache"]["budget_gb"]:
        raise RuntimeError("the server runs with --prefix-cache-gb 0")
    seed = 60 + 10 * (int(time.time()) % 1000)  # prefixes that no earlier run has saved
    base = prompt(8300, seed)
    longer, branch, half = base[:8200] + prompt(300, seed + 1), base[:5000] + prompt(3500, seed + 2), prompt(2300, seed + 3)
    late = prompt(8300, seed + 4)

    def ask(what: str, prompts: Sequence[List[int]], hits: int, **options: Any) -> None:
        expected = [gate.reference(p) for p in prompts]
        before = gate.health()["prefix_cache"]["hits"]
        requests = [Request(gate, p, prefix_reuse=True, **options) for p in prompts]
        for p, r, e in zip(prompts, requests, expected):
            gate.compare(f"{what}, {len(p)} tokens", r.answer(), e)
        while gate.health()["prefix_cache"]["saving"]:
            time.sleep(0.005)
        got = gate.health()["prefix_cache"]["hits"] - before
        if got != hits:
            gate.failures.append({"what": f"{what}: {got} of {len(prompts)} prompts started from a prefix, expected {hits}"})

    for p in (base, half):
        ask("saved alone", [p], hits=0)
    for spec_k in (0, -1, 1):
        gate.wait_free()
        ask(f"resumed alone, spec_k={spec_k}", [base], hits=1, spec_k=spec_k)
        ask(f"resumed alone, spec_k={spec_k}", [half + half[:100]], hits=1, spec_k=spec_k)
    ask("the first branch", [branch], hits=0)  # nothing was saved at 4,096
    for p in (longer, late):  # a reference needs an empty server
        gate.reference(p)
    gate.wait_free()
    other = neighbour(gate)
    ask("resumed next to a neighbour", [base, longer, branch], hits=3)
    ask("saved next to a neighbour", [late], hits=0)
    other.cancel()
    gate.wait_free()
    ask("saved next to a neighbour, resumed alone", [late], hits=1)


def scan_tiers(gate: Gate) -> None:
    """Batched steps score the first 32K or 128K rows of the KV pool, or all of it, by the highest block in use. Users
    arrive beyond each limit and leave again while others go on, and one user's answer runs over the first limit."""
    users = {"first": (prompt(6000, 90), 900), "above 32K": (prompt(2500, 91), 200), "above 128K": (prompt(3000, 92), 100)}
    expected = {name: gate.reference(p, n) for name, (p, n) in users.items()}
    # its neighbour takes the blocks 1 to 313
    growing = prompt((512 - 314) * 64 - 100, 93)
    expected_growing = gate.reference(growing, 256)
    gate.wait_free()
    before = gate.health()["batched_steps_by_tier"]

    def hold(blocks: int, seed: int) -> Request:
        """Someone on the lowest free blocks, so that the next user gets higher ones."""
        return Request(gate, prompt(24, seed), blocks * 64 - 24, spec_k=0).wait_for(1)

    requests = {}
    holders = []
    for name, blocks in (("first", 512), ("above 32K", 1600), ("above 128K", 0)):
        p, n = users[name]
        requests[name] = Request(gate, p, n).wait_for(5)
        if blocks:
            holders.append(hold(blocks, 94 + len(holders)))
    for name in reversed(users):  # the highest one ends first
        gate.compare(f"{name}, {len(users[name][0])} tokens", requests[name].answer(), expected[name])
    for h in holders:
        h.cancel()
    gate.wait_free()
    other = neighbour(gate)
    gate.compare(f"{len(growing)} tokens, over the first limit after 100 more", Request(gate, growing, 256).answer(), expected_growing)
    other.cancel()
    steps = {k: n - before[k] for k, n in gate.health()["batched_steps_by_tier"].items()}
    if min(n for k, n in steps.items() if int(k) > 2048) < 20:
        gate.failures.append({"what": f"a tier was hardly used, steps by tier: {steps}"})


SCENARIOS: Dict[str, Callable[[Gate], None]] = {
    f.__name__: f for f in (
        arrival, short_arrival, burst, crossing, long_neighbour, two_users, join, sampled, expensive, fragmented_pool, scan_tiers, behind_long, resume,
    )
}


def run(base_url: str, names: Sequence[str], reuse: bool = False) -> Dict[str, Any]:
    gate = Gate(base_url, reuse)
    results: Dict[str, Any] = {}
    for name in names:
        gate.failures, t0 = [], time.monotonic()
        try:
            for _ in range(2 if reuse else 1):
                SCENARIOS[name](gate)
                gate.wait_free()
        except Exception as exc:
            gate.failures.append({"what": "the scenario did not finish", "error": f"{type(exc).__name__}: {exc}"})
        results[name] = {"passed": not gate.failures, "seconds": round(time.monotonic() - t0, 1), "failures": gate.failures}
        print(f"[neighbour-gate] {name}: {json.dumps(results[name])}", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8019")
    ap.add_argument("--only", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    ap.add_argument("--reuse", action="store_true", help="save and use prompt prefixes in all scenarios, each run twice")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    health = Gate(args.base_url).health()
    if health["total_slots"] < 6:
        raise SystemExit(f"this gate needs 6 slots, the server has {health['total_slots']}")
    assert_arena_guard_active(health)
    out = {"health": health, "scenarios": run(args.base_url, args.only, args.reuse)}
    assert_arena_guard_active(Gate(args.base_url).health())
    out["all_pass"] = all(r["passed"] for r in out["scenarios"].values())
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[neighbour-gate] all_pass={out['all_pass']} -> {path}", flush=True)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
