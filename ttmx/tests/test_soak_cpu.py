#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""run_soak_http.py against the real HTTP server and engine with a fake model: a healthy server passes, and every check
notices the fault it is there for."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

from ttmx.tests import test_neighbour_gate_cpu as fakes  # first: it installs a ttnn stub

from ttmx.api import server as server_module
from ttmx.api.server import InProcessEngine
from ttmx.core.kv_pool import KVBlockPool
from ttmx.core.scheduler import HybridScheduler
from ttmx.tests import run_soak_http as soak


class Model(fakes.Groups):
    """Counts like the real adapter, and is quick enough for a soak of seconds."""

    def __init__(self) -> None:
        super().__init__()
        self.programs, self.slower = 0, 0.0

    def loaded_runtime_info(self) -> Dict[str, Any]:
        return {**super().loaded_runtime_info(), "prog_cache_guard": {"active": True, "prefill_verified_entries": self.programs}}

    def prepare_blocks_slice(self, pending: List[int], max_blocks: int = 128) -> int:
        done = pending[:max_blocks]
        self.prepare_blocks(done)
        del pending[:max_blocks]
        return len(done)

    def decode_step(self, cmd):
        time.sleep(self.slower)
        return super().decode_step(cmd)


class NeighboursMatter(Model):
    """Now and then a lane next to three others answers differently."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.slower = 0.001

    def answer(self, cmd, result):
        return fakes.changed(result, [0]) if len(cmd.slot_ids) >= 4 and sum(cmd.logical_pos) % 2 == 0 else result


class ResumingMatters(Model):
    def prefill_chunk(self, slot, token_ids, start_pos, *args, prefix_state=None, **kw):
        tok, info = super().prefill_chunk(slot, token_ids, start_pos, *args, prefix_state=prefix_state, **kw)
        return tok + (1 if prefix_state is not None and kw.get("is_final", True) else 0), info


class Ages(Model):
    """Every step is slower than the one before."""

    def decode_step(self, cmd):
        self.slower += 2e-6
        return super().decode_step(cmd)


class Compiles(Model):
    def prefill_chunk(self, slot, token_ids, *args, **kw):
        self.programs += len(token_ids) >= 200
        return super().prefill_chunk(slot, token_ids, *args, **kw)


class SlowPrompts(Model):
    """4,096 tokens of a prompt take half a second."""

    def prefill_chunk(self, slot, token_ids, *args, **kw):
        time.sleep(len(token_ids) / 4096 * 0.5)
        return super().prefill_chunk(slot, token_ids, *args, **kw)


class Fails(Model):
    def decode_step(self, cmd):
        if len(cmd.slot_ids) >= 3 and max(cmd.logical_pos) % 50 == 0:
            raise KeyError("no such trace")
        return super().decode_step(cmd)


LONG = dict(shortest=2700, longest=3500, most_tokens=20, round_seconds=3.0, seconds=9.0)  # prompts that are saved and used again


def run(model: Model, seconds: float = 4.0, **options: Any) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp, fakes.server(model) as url, patch.object(InProcessEngine, "_report_error", staticmethod(lambda exc: None)):
        settings = dict(round_seconds=2.0, longest=700, most_tokens=80, huge=0, patience=20.0, pause=0.01, repeat=25, max_drift=9.0, seed=3)
        s = soak.Soak(url, seconds=seconds, out=Path(tmp), **{**settings, **options})
        res = s.run()
        for f in res["failures"]:  # one request: its body is there to send it again
            if len(f["requests"]) == 1:
                assert json.loads((Path(tmp) / f"{f['requests'][0]}.json").read_text())["body"], f
        assert len((Path(tmp) / "requests.jsonl").read_text().splitlines()) == res["requests"]
        return res


def expect(what: str, res: Dict[str, Any], also: str = "\0") -> None:
    found = [f["what"] for f in res["failures"]]
    assert found and all(what in f or also in f for f in found), (what, found[:5])
    assert any(what in f for f in found), (what, found[:5])
    assert all(f["seed"] == 3 for f in res["failures"])


def test_a_healthy_server_passes() -> None:
    res = run(Model(), seconds=10.0, round_seconds=2.0, seed=5, memory=lambda: soak.memory_of(os.getpid()))
    assert res["passed"], res["failures"][:3]
    c = res["coverage"]
    for kind in ("kind prompt", "kind chat", "kind burst", "kind leave", "kind invalid", "left before the first token", "left in the answer",
                 "prefilled together"):
        assert c.get(kind), (kind, c)
    # how many requests there are, and so how many can be repeated, depends on the machine
    assert 5 <= res["repeated_alone"] <= 25 and len(res["quarters"]) >= 2 and res["trends"], (res["repeated_alone"], res["requests"], res["quarters"])
    res = run(Model(), **LONG)
    assert res["passed"] and res["coverage"].get("started from a saved prefix"), (res["failures"][:3], res["coverage"])


def test_wrong_answers() -> None:
    expect("alone it gives another text", run(NeighboursMatter(), seconds=8.0, repeat=60))  # it takes a repeated request that had neighbours
    expect("alone it gives another text", run(ResumingMatters(), **LONG))


def every(n: int, real: Callable, instead: Callable) -> Callable:
    """`real`, but every n-th call is `instead`."""
    calls = [0]

    def call(*a: Any, **kw: Any) -> Any:
        calls[0] += 1
        return (instead if calls[0] % n == 0 else real)(*a, **kw)

    return call


def test_leaks() -> None:
    with patch.object(KVBlockPool, "release_blocks", every(40, KVBlockPool.release_blocks, lambda *a: None)), \
            patch.object(KVBlockPool, "release_req_mutable_blocks", lambda *a: None):
        expect("the server is not idle", run(Model(), patience=2.0, round_seconds=1.0))

    def keep_slot(self: HybridScheduler, slot: int) -> None:
        self.active.pop(slot).slot = -1

    with patch.object(HybridScheduler, "release", every(25, HybridScheduler.release, keep_slot)):
        expect("a slot is lost", run(Model()))
    hoard: List[bytearray] = []
    real = InProcessEngine.count_served

    def grow(self: InProcessEngine) -> None:
        hoard.append(bytearray(b"x" * 2_000_000))
        real(self)

    with patch.object(InProcessEngine, "count_served", grow):
        expect("host memory", run(Model(), seconds=12.0, round_seconds=1.0, memory=lambda: soak.memory_of(os.getpid()), max_growth_mib=60.0))


def test_a_stuck_request() -> None:
    real = InProcessEngine._finish_batched_req

    def forget(self: InProcessEngine, req: Any, reason: str) -> None:
        self._req_meta[req.req_id]["out_q"] = server_module._Events()  # its client never hears of the end
        real(self, req, reason)

    with patch.object(InProcessEngine, "_finish_batched_req", every(50, real, forget)):
        t0 = time.monotonic()
        expect("stuck", run(Model(), patience=2.0, seconds=600.0, round_seconds=2.0))
        assert time.monotonic() - t0 < 60, "it went on after a stuck request"


def test_errors_and_refusals() -> None:
    expect("no such trace", run(Fails()))
    refuse = server_module._Handler._refuse
    with patch.object(server_module._Handler, "_refuse", lambda self, status, message: refuse(self, 422, message)):
        expect("422 instead of 40", run(Model()))

    def hang_up(self: Any, *a: Any) -> None:
        raise ConnectionResetError

    with patch.object(server_module._Handler, "_refuse", hang_up):
        expect("closed the connection", run(Model()))


def test_counters_and_times() -> None:
    expect("programs compiled by requests", run(Compiles()))
    fallbacks = InProcessEngine._prefill_together

    def untraced(self: InProcessEngine, group: Any) -> None:
        self.mid_prefill_untraced_fallbacks += 1
        fallbacks(self, group)

    with patch.object(InProcessEngine, "_prefill_together", untraced):
        expect("steps without their trace", run(Model()))
    expect("slower: ms_per_token", run(Ages(), seconds=12.0, round_seconds=1.0, max_drift=0.5), also="slower: first_ms")


def test_slow_answers() -> None:
    with patch.object(soak, "MANY_GAPS", 20):
        expect("half of the gaps", run(Model(), max_gap_ms=-1.0))


def test_behind_a_long_prompt() -> None:
    """The soak meets a long prompt that is alone only now and then, so its rule is tried on one here."""
    by_chunks = server_module.InProcessEngine._lone_call_tokens
    for lone_call, waits in ((by_chunks, False), (lambda self, r: r.tokens_left, True)):  # by chunks, and in one call as before
        with tempfile.TemporaryDirectory() as tmp, fakes.server(SlowPrompts()) as url, patch.object(server_module.InProcessEngine, "_lone_call_tokens", lone_call):
            s = soak.Soak(url, 3, 10.0, Path(tmp), max_first_s=1.5)
            s.first_health = s.wait_idle([])
            s.slots, s.kv_blocks = s.first_health["total_slots"], s.first_health["kv_blocks_total"]
            body = {"max_tokens": 2, "temperature": 0.0, "stream": True}
            calls = [s.send("1.long", "huge", soak.COMPLETIONS, {"prompt_token_ids": [300] * 25_000, **body}, 25_000)]
            time.sleep(0.3)
            calls += [s.send(f"1.{n}", "prompt", soak.COMPLETIONS, {"prompt_token_ids": [301] * n, **body}, n) for n in (30, 900)]
            for c in calls:
                s.wait(c)
            assert [f["requests"] for f in s.failures] == [["1.30"], ["1.900"]] * waits, s.failures
            reasons = [s.why(c) for c in calls[1:]]
            assert all("for the running chunk" in why and ", 1 of them long ones" in why for why in reasons if waits), reasons
            assert all("although a slot was free" in f["what"] and "1.long" in f["at_the_same_time"] for f in s.failures)


def main() -> int:
    for test in (test_a_healthy_server_passes, test_wrong_answers, test_leaks, test_a_stuck_request, test_errors_and_refusals, test_counters_and_times,
                 test_slow_answers, test_behind_a_long_prompt):
        t0 = time.monotonic()
        with open(os.devnull, "w") as null, patch.object(sys, "stdout", null), patch.object(sys, "stderr", null):
            test()
        print(f"PASS {test.__name__} ({time.monotonic() - t0:.0f} s)", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
