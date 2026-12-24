#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""While others queue, a second long prompt gets no slot before the short ones, and still not later than its bound.

The real scheduler in simulated time: 8 slots, 4,096 tokens of prefill per second, 30 ms per decode step, and half of the time
for each of the two while both have work. `--costs` prints what the rule costs a user with several documents."""
from __future__ import annotations

import random
import statistics
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from ttmx.core import scheduler as scheduler_module
from ttmx.core.interfaces import SamplingConfig
from ttmx.core.scheduler import LONG_WAIT_S, HybridScheduler, PrefillTurns, ScheduledRequest
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S
from ttmx.tests.run_soak_http import unfair_slots

STEP_S = 0.03
LONG = 100_000  # 24 s of prefill alone


@dataclass
class Ask:
    at: float
    tokens: int
    new: int = 100
    tenant: str = "t"
    leaves: float = float("inf")
    saved: int = 0
    slot_at: Optional[float] = None
    prefilled_at: Optional[float] = None
    done_at: Optional[float] = None
    passed_by: int = 0
    passed_since: Optional[float] = None
    request: Any = field(default=None, repr=False)


def simulate(asks: List[Ask], rule: bool = True, slots: int = 8, check: bool = True) -> List[Ask]:
    turns = PrefillTurns(CHUNKS, PREFILL_TOKENS_PER_S)
    sched = HybridScheduler(turns, max_slots=slots, decode_steps_per_prefill_chunk=1)
    todo, now, of = sorted(asks, key=lambda a: a.at), 1.0, {}
    never = patch.object(HybridScheduler, "_held_back", lambda self, now: ([], None))
    with never if not rule else patch.object(scheduler_module, "LONG_WAIT_S", scheduler_module.LONG_WAIT_S):
        while todo or sched.active or sched.queued_count:
            while todo and todo[0].at <= now:
                a = todo.pop(0)
                a.request = ScheduledRequest(str(len(of)), a.tenant, range(a.tokens), a.new, SamplingConfig(), enqueued_at=a.at, saved_tokens=a.saved)
                of[a.request.req_id] = a
                sched.submit(a.request)
            for a in of.values():
                if a.leaves <= now and a.done_at is None and not a.request.cancelled:
                    a.request.cancelled = True
                    if a.request.slot >= 0:
                        sched.release(a.request.slot)
            before = [r for r in sched.active.values() if r.is_prefilling and is_long(of[r.req_id])]
            for r in sched.admit(now=now):
                a = of[r.req_id]
                a.slot_at, a.passed_by, a.passed_since, r.prefill_pos, r.reused_tokens = now, r.passed_by, r.passed_since, a.saved, a.saved
                if check and rule and is_long(a) and before:  # the rule itself, seen from outside
                    short = [b for b in of.values() if not is_long(b) and b.at <= now and b.slot_at is None and not b.request.cancelled]
                    assert not short or a.passed_since is not None and now - a.passed_since >= LONG_WAIT_S, (now, a, short[0])
            work = list(sched.active.values())
            prompts, users = [r for r in work if r.is_prefilling], [r for r in work if not r.is_prefilling]
            if prompts:
                r = turns.choose(prompts)
                n, was_short = turns.next_tokens(r), turns.is_one_chunk(r)
                took = n / PREFILL_TOKENS_PER_S
                steps, now = (took / STEP_S if users else 0.0), now + took * (2 if users else 1)
                r.prefill_pos += n
                turns.took(r, was_short, took, [q for q in prompts if q.is_prefilling])
                if not r.is_prefilling:
                    of[r.req_id].prefilled_at = now
            elif users:
                steps, now = 1.0, now + STEP_S
            else:
                now = max(now + 0.001, todo[0].at if todo and not sched.queued_count else 0.0)
                continue
            for r in users:
                r.decode_pos += steps
                if r.decode_pos >= r.max_new_tokens:
                    of[r.req_id].done_at = now
                    sched.release(r.slot)
    return asks


def is_long(a: Ask) -> bool:
    return CHUNKS.next(a.saved, a.tokens)[0] < a.tokens - a.saved


def chats(seconds: float, per_s: float, g: random.Random, tenants: int = 1) -> List[Ask]:
    out, at = [], 1.0
    while at < seconds:
        at += g.expovariate(per_s)
        out.append(Ask(at, g.choice((30, 200, 600, 1500)), g.randint(50, 400), f"chat{g.randrange(tenants)}"))
    return out


def test_a_burst() -> None:
    """Twelve documents and then five chats: the documents that have a slot keep it, the next ones wait for the chats."""
    documents, users = [Ask(1.0 + i / 100, LONG, tenant="d") for i in range(12)], [Ask(3.5 + i / 100, 600, tenant="c") for i in range(5)]
    simulate(documents + users)
    assert all(a.done_at for a in documents + users)
    assert all(a.slot_at < 3.5 for a in documents[:8])
    assert max(a.slot_at for a in users) < documents[9].slot_at, "the second document went before a chat"
    assert documents[9].passed_by == 5 and not any(a.passed_by for a in documents[:8] + users)


def test_free_slots_and_only_long_ones_as_before() -> None:
    for asks in ([Ask(1.0, LONG, tenant=f"d{i}") for i in range(5)] + [Ask(3.0, 600, tenant=f"c{i}") for i in range(3)],  # as many as slots
                 [Ask(1.0 + i, 30_000 + 1000 * i, tenant=f"d{i % 3}") for i in range(20)],
                 chats(60.0, 5.0, random.Random(1), 3)):
        copy = [Ask(a.at, a.tokens, a.new, a.tenant) for a in asks]
        assert [a.slot_at for a in simulate(asks)] == [a.slot_at for a in simulate(copy, rule=False)] and not any(a.passed_by for a in asks)


def test_endless_short_ones_do_not_starve_a_long_one() -> None:
    for seed, tenants in ((1, 1), (2, 4)):
        g = random.Random(seed)
        documents = [Ask(20.0 + i, LONG, tenant="d" if tenants > 1 else "chat0") for i in range(4)]
        users = chats(400.0, 4.0, g, tenants)  # more than 8 slots can serve
        simulate(documents + users)
        # from the first short one that passes, and then one after the other; a slot becomes free within some seconds
        steps = [b - a for a, b in zip([documents[0].passed_since or documents[0].at, *(a.slot_at for a in documents)], [a.slot_at for a in documents])]
        assert all(0.0 < s <= LONG_WAIT_S + 8.0 for s in steps), steps


def test_one_that_leaves() -> None:
    first, second, third = Ask(1.0, LONG, tenant="d", leaves=10.0), Ask(2.0, LONG, tenant="d", leaves=4.0), Ask(3.0, LONG, tenant="d")
    users = [Ask(1.1 + i / 10, 600, 300, "c") for i in range(30)]
    simulate([first, second, third, *users], slots=2)
    assert second.slot_at is None and third.done_at and all(a.done_at for a in users)
    # once the first one has left, the third is the only long one, and has its tenant's turn as before
    assert 10.0 <= third.slot_at < 20.0, third


def test_a_saved_document_is_short() -> None:
    first, known = Ask(1.0, LONG, tenant="d"), Ask(1.5, 90_500, 50, "d", saved=90_112)
    users = [Ask(1.2 + i / 10, 600, 300, "c") for i in range(12)]
    simulate([first, known, *users], slots=2)
    assert known.passed_by == 0 and known.slot_at < sorted(a.slot_at for a in users)[4], known


def test_random_traffic() -> None:
    """The rule holds at every admission (`simulate` checks it), everybody ends, and the first in a tenant stays the first."""
    for seed in range(30):
        g = random.Random(seed)
        asks = chats(60.0, g.uniform(0.5, 6.0), g, 3) + [
            Ask(g.uniform(1, 60), g.randint(5000, 60_000), g.randint(1, 300), f"chat{g.randrange(3)}", g.choice((1e9, 1e9, g.uniform(5, 90)))) for _ in range(g.randint(1, 15))]
        simulate(asks, slots=g.choice((2, 4, 8)))
        assert all(a.done_at or a.leaves < 1e9 for a in asks)
        for tenant in {a.tenant for a in asks}:
            long = sorted((a for a in asks if a.tenant == tenant and is_long(a) and a.slot_at), key=lambda a: a.at)
            assert [a.slot_at for a in long] == sorted(a.slot_at for a in long), "a later document of a tenant went first"


def test_without_the_rule_it_is_noticed() -> None:
    documents, users = [Ask(1.0 + i / 100, LONG, tenant="d") for i in range(12)], [Ask(3.5 + i / 100, 600, tenant="c") for i in range(5)]
    simulate(documents + users, rule=False)
    assert max(a.slot_at for a in users) > documents[9].slot_at
    with patch.object(scheduler_module, "LONG_WAIT_S", 1e9):
        documents = [Ask(20.0 + i, LONG, tenant="chat0") for i in range(4)]
        simulate(documents + chats(400.0, 4.0, random.Random(1)), check=False)
        assert documents[0].slot_at - documents[0].passed_since > 10 * LONG_WAIT_S, documents[0]


def test_the_soak_sees_it_in_the_timings() -> None:
    def faults(asks: List[Ask]) -> List[str]:
        return [what for what, _ in unfair_slots([SimpleNamespace(
            t0=a.at, prompt_tokens=a.tokens, cached=a.saved, waits={"slot_ms": (a.slot_at - a.at) * 1e3, "prefill_end_ms": (a.prefilled_at - a.at) * 1e3})
            for a in asks if a.prefilled_at])]

    def traffic(seed: int) -> List[Ask]:
        return [Ask(20.0 + i / 100, LONG, tenant=f"d{i}") for i in range(6)] + chats(200.0, 1.5, random.Random(seed))

    for seed in range(5):
        assert faults(simulate(traffic(seed))) == []
        assert any("a second long prompt" in f for f in faults(simulate(traffic(seed), rule=False)))
        with patch.object(scheduler_module, "LONG_WAIT_S", 1e9):
            assert any("still passed" in f for f in faults(simulate(traffic(seed), check=False)))


def costs() -> None:
    """A user with six documents of 100,000 tokens, sent at once at 20 s, next to others who chat."""
    for per_s in (0.2, 0.4, 0.6, 0.8):
        for bound in (None, 15.0, 30.0, 60.0):
            slot, done, chat, late = [], [], [], 0
            for seed in range(5):
                documents = [Ask(20.0 + i / 100, LONG, 300, "documents") for i in range(6)]
                users = chats(400.0, per_s, random.Random(seed), 4)
                with patch.object(scheduler_module, "LONG_WAIT_S", bound or 1.0):
                    simulate(documents + users, rule=bound is not None, check=False)
                slot.append([a.slot_at - a.at for a in documents])
                done.append([a.done_at - a.at for a in documents])
                chat += [a.prefilled_at - a.at for a in users if a.at > 20.0]
            mean = lambda rows: [round(statistics.fmean(c)) for c in zip(*map(sorted, rows))]
            chat.sort()
            print(f"{per_s} chats/s, bound {bound}: documents get a slot after {mean(slot)} s, are done after {mean(done)} s; "
                  f"first token of chats: median {statistics.median(chat):.1f}, 90% {chat[int(len(chat) * 0.9)]:.1f}, 99% {chat[int(len(chat) * 0.99)]:.1f} s", flush=True)


def main() -> int:
    if "--costs" in sys.argv:
        costs()
        return 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
