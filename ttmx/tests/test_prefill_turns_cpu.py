#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""A short prompt goes between two chunks of a longer one, and the longer one still gets half of the prefill time.

The rule alone in simulated time, the engine with a fake model whose chunks take as long as their tokens, and the hand-over of
a lone user's half prefilled prompt to a batch on a fake device."""
from __future__ import annotations

import random
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

from ttmx.tests import test_conv_history_cpu as device  # first: it installs the ttnn stub

from ttmx.api import server as server_module
from ttmx.api.server import InProcessEngine
from ttmx.backend.fake import FakeModelAdapter
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S
from ttmx.core.interfaces import SamplingConfig
from ttmx.core.scheduler import PrefillTurns, ScheduledRequest
from ttmx.models.nemochonk import adapter as adapter_module
from ttmx.tests.steady import until

# --- the rule ---

RATE = 4096.0  # tokens per second


def simulate(arrivals: List[Tuple[float, int]], slots: int = 8) -> List[float]:
    """The seconds each prompt (arrival, tokens) waits for its first token once it has a slot, chunk by chunk."""
    turns, now, done = PrefillTurns(CHUNKS, PREFILL_TOKENS_PER_S), 0.0, [0.0] * len(arrivals)
    order = sorted(range(len(arrivals)), key=lambda i: arrivals[i][0])
    active: List[ScheduledRequest] = []
    while order or active:
        while order and len(active) < slots and (arrivals[order[0]][0] <= now or not active):
            i = order.pop(0)
            now = max(now, arrivals[i][0])
            active.append(ScheduledRequest(str(i), "t", range(arrivals[i][1]), 1, SamplingConfig(), slot=i, enqueued_at=now if len(active) == slots - 1 else arrivals[i][0]))
        r = turns.choose(active)
        n, short = CHUNKS.next(r.prefill_pos, len(r.prompt_ids))[0], turns.is_one_chunk(r)
        now += n / RATE
        r.prefill_pos += n
        if not r.is_prefilling:
            done[r.slot] = now - r.enqueued_at
            active.remove(r)
        turns.took(r, short, n / RATE, active)
    return done


def test_the_rule() -> None:
    g = random.Random(0)
    for case in range(60):
        long = g.choice((30_000, 100_000, 200_000))
        shorts = sorted((g.uniform(0, long / RATE), g.randint(17, 2048)) for _ in range(g.randint(1, 12)))
        waits = simulate([(0.0, long), *shorts])
        work = sum(n for _, n in shorts) / RATE
        assert waits[0] <= long / RATE + work + 1e-6, (case, waits[0])
        # the chunk that is running, all other short ones, and once more a long chunk for each second that they take
        assert max(waits[1:]) <= 1.0 + work + int(work) + 1e-6, (case, max(waits[1:]), work)
    # Short prompts without end: the long one takes at most twice its time, and a chunk
    for size in (64, 700, 2048):
        for load in (0.5, 1.0, 3.0):
            waits = simulate([(0.0, 80_000), *((i * size / RATE / load, size) for i in range(int(45 * RATE * load / size)))])
            assert waits[0] <= 2 * 80_000 / RATE + 1.5, (size, load, waits[0])
    # A prompt of a full chunk among tiny ones that never end
    assert simulate([(0.5, 2048), *((i * 64 / RATE, 64) for i in range(3000))])[0] < 1.6
    # Two long ones: neither waits for the other to end, and the shorter one is not held up more than twice
    a, b, c = simulate([(0.0, 200_000), (1.0, 40_000), (5.0, 500)])
    assert b <= 2 * 40_000 / RATE + 2.0 and a <= 240_500 / RATE + 1e-6 and c <= 2.2, (a, b, c)


# --- the engine ---

class Timed(FakeModelAdapter):
    """4,096 tokens of a prompt take 80 ms, a step 1 ms. Remembers whose chunks ran."""

    kv_pool_blocks = 6128

    def __init__(self, **kw: Any) -> None:
        super().__init__(max_seq_len=262144, supports_solo_spec=True)
        self.chunks: List[Tuple[int, int, int, bool]] = []  # prompt's length, start, tokens, lone

    def prefill_chunk(self, slot, token_ids, start_pos, *a, full_prompt_ids=None, use_solo_spec=False, **kw):
        self.chunks.append((len(full_prompt_ids), start_pos, len(token_ids), use_solo_spec))
        time.sleep(len(token_ids) / 4096 * 0.08)
        return super().prefill_chunk(slot, token_ids, start_pos, *a, full_prompt_ids=full_prompt_ids, use_solo_spec=use_solo_spec, **kw)

    def decode_step(self, cmd):
        time.sleep(0.001)
        return super().decode_step(cmd)


class User(threading.Thread):
    def __init__(self, engine: InProcessEngine, prompt: List[int], new: int = 4, **options: Any) -> None:
        super().__init__(daemon=True)
        self.engine, self.prompt, self.new, self.options = engine, prompt, new, {"spec_k": 0, "prefix_reuse": False, **options}
        self.tokens: List[int] = []
        self.waits: Dict[str, Any] = {}
        self.first = self.end = 0.0
        self.error: Optional[Exception] = None
        self.gone = False
        self.t0, self.chunks_before = time.monotonic(), len(getattr(engine.adapter, "chunks", ()))
        self.start()

    def run(self) -> None:
        try:
            for kind, v in self.engine.generate(self.prompt, self.new, gone=lambda: self.gone, **self.options):
                if kind == "tok":
                    self.first = self.first or time.monotonic() - self.t0
                    self.tokens.append(v)
                elif kind == "done":
                    self.waits = v["waits"]
        except Exception as exc:
            self.error = exc
        self.end = time.monotonic() - self.t0


def long_tokens_before(user: User, model: Timed) -> int:
    """How many tokens of the long prompt ran between the arrival of a user and the chunk of its prompt, with the chunk that
    was running then. Not a time, which on a busy machine says little."""
    after = model.chunks[max(0, user.chunks_before - 1) :]
    mine = next(i for i, c in enumerate(after) if c[0] == len(user.prompt))
    return sum(c[2] for c in after[:mine] if c[0] == LONG)


def prompt(n: int, seed: int = 0) -> List[int]:
    g = random.Random(n + 1000 * seed)
    return [g.randrange(1000, 60_000) for _ in range(n)]


ALONE: Dict[Tuple[int, int], List[int]] = {}


def alone(ids: List[int], new: int) -> List[int]:
    key = (hash(tuple(ids)), new)
    if key not in ALONE:
        engine = InProcessEngine(FakeModelAdapter(max_seq_len=262144), total_slots=1, prefix_cache_gb=0)
        ALONE[key] = [v for k, v in engine.generate(ids, new, spec_k=0) if k == "tok"]
        engine.close()
    return ALONE[key]


def finish(engine: InProcessEngine, users: List[User]) -> None:
    for u in users:
        u.join(60.0)
        assert not u.is_alive() and u.error is None, u.error
        assert u.tokens == alone(u.prompt, u.new), (len(u.prompt), "another answer than alone")
    until(lambda: not engine._sched.active and not engine._prefixes.saving and engine._kv_pool.num_free_blocks == engine._kv_pool.num_blocks - 1, "something is left")


LONG = 40_000  # 10 chunks: 0.8 s


def test_behind_a_long_prompt() -> None:
    for company in (0, 1):  # the long one alone, or next to a user who decodes
        model = Timed()
        engine = InProcessEngine(model, total_slots=8, prefix_cache_gb=0)
        others = [User(engine, prompt(24), 1500) for _ in range(company)]
        until(lambda: all(u.tokens for u in others))
        users = [User(engine, prompt(LONG))]
        until(lambda: sum(c[0] == LONG for c in model.chunks) == 3)
        users += [User(engine, prompt(n)) for n in (5, 30, 40, 700, 2000)]
        finish(engine, users)
        for u in users[2:]:  # behind the running chunk; the first one, of 5 tokens, runs row by row in decode steps
            assert long_tokens_before(u, model) <= 2 * 4096, (company, len(u.prompt), model.chunks)
        lone = [c[3] for c in model.chunks if c[0] == LONG]
        assert lone[0] == (not company) and not lone[-1], "the long prompt was not handed over to the batch"
        assert [c[1] for c in model.chunks if c[0] == LONG] == [start for start, _, _ in CHUNKS.split(0, LONG)], "its chunks have changed"
        for u in others:
            u.gone = True
            u.join()
        engine.close()


def test_two_long_ones_and_cancels() -> None:
    model = Timed()
    engine = InProcessEngine(model, total_slots=8, prefix_cache_gb=0)
    first, second, third = User(engine, prompt(LONG, 1)), None, None
    until(lambda: len(model.chunks) == 2)
    second, third = User(engine, prompt(20_000, 2)), User(engine, prompt(30_000, 3))
    until(lambda: len(model.chunks) == 5)
    third.gone = True
    short = User(engine, prompt(100, 4))
    third.join(30.0)
    assert isinstance(third.error, server_module.ClientGone)
    finish(engine, [first, second, short])
    assert long_tokens_before(short, model) <= 2 * 4096 and second.first < first.first, (model.chunks, second.first, first.first)
    order = [c[0] for c in model.chunks if c[0] in (LONG, 20_000)]
    both = order[order.index(20_000) : len(order) - order[::-1].index(20_000)]  # while the second one is in prefill
    assert 2 <= both.count(LONG) <= both.count(20_000) == 6, order
    lone = User(engine, prompt(LONG, 5))  # a lone one that leaves in the middle holds the slot for a chunk only
    started = len(model.chunks)
    until(lambda: len(model.chunks) >= started + 2)
    lone.gone = True
    lone.join(30.0)
    started = len(model.chunks)
    after = User(engine, prompt(50, 6))
    finish(engine, [after])
    assert sum(c[0] == LONG for c in model.chunks[started:]) <= 1, model.chunks[started:]
    engine.close()


def test_a_request_knows_what_it_waited_for() -> None:
    model = Timed()
    engine = InProcessEngine(model, total_slots=2, prefix_cache_gb=0)
    first = User(engine, prompt(LONG, 1))
    until(lambda: len(model.chunks) == 2)
    second = User(engine, prompt(30, 2), 500)
    until(lambda: engine._sched.queued_count or len(second.tokens) or len(engine.busy_slots()) == 2)
    third = User(engine, prompt(40, 3))
    assert engine.busy_slots() in ([0], [0, 1])  # the running chunk ends before anybody else gets a slot
    finish(engine, [first, second, third])
    assert engine.busy_slots() == []
    a, b, c = first.waits, second.waits, third.waits
    assert a["slot_was_free"] and a["turns_waited"] == 0 and a["prefill_start_ms"] < a["prefill_end_ms"] and a["prefill_end_ms"] > 700, a
    # behind the chunk that was running
    assert b["slot_was_free"] and b["turns_waited"] == b["long_turns_waited"] <= 1 and b["slot_ms"] <= b["prefill_start_ms"] <= b["prefill_end_ms"], b
    # until the second one had left
    assert not c["slot_was_free"] and c["turns_waited"] >= 3 and c["slot_ms"] >= b["prefill_end_ms"] and not c["failed_guess"], (b, c)
    for user in (first, second, third):
        assert 0 <= user.first * 1e3 - user.waits["prefill_end_ms"] < 500, (user.first, user.waits)
    engine.close()


def test_a_second_long_one_lets_short_ones_go_first() -> None:
    model = Timed()
    engine = InProcessEngine(model, total_slots=2, prefix_cache_gb=0)
    users = [User(engine, prompt(20, 1), 60), User(engine, prompt(LONG, 2))]
    until(lambda: any(c[0] == LONG for c in model.chunks) and len(engine.busy_slots()) == 2)
    for i, n in enumerate((20_000, 30, 700)):  # all of them wait for the slot of the first user
        users.append(User(engine, prompt(n, 3)))
        until(lambda: engine._sched.queued_count == i + 1)
    finish(engine, users)
    _, first, second, *short = users
    assert second.waits["passed_by"] == 2 and not any(u.waits["passed_by"] for u in (first, *short)), [u.waits for u in users]
    assert max(u.waits["slot_ms"] + (u.t0 - second.t0) * 1e3 for u in short) < second.waits["slot_ms"]
    engine.close()


def test_saved_prefixes_in_turns() -> None:
    model = Timed()
    engine = InProcessEngine(model, total_slots=8)
    for _ in range(2):  # the second time both start from what the first has saved
        users = [User(engine, prompt(20_000, 1), prefix_reuse=True)]
        until(lambda: any(c[0] == 20_000 for c in model.chunks))
        users += [User(engine, prompt(17_000, 2), prefix_reuse=True), User(engine, prompt(3000, 3), prefix_reuse=True)]
        finish(engine, users)
    assert engine._prefixes.stats()["hits"] >= 3 and engine._prefixes.errors == 0, engine._prefixes.stats()
    engine.close()


def test_without_the_rule_it_is_noticed() -> None:
    model = Timed()
    engine = InProcessEngine(model, total_slots=8, prefix_cache_gb=0)
    with patch.object(InProcessEngine, "_lone_call_tokens", lambda self, r: r.tokens_left):  # a lone prompt in one call, as before
        first = User(engine, prompt(LONG))
        until(lambda: len(model.chunks) == 1)
        short = User(engine, prompt(30))
        finish(engine, [first, short])
    assert long_tokens_before(short, model) == LONG, model.chunks
    engine.close()


# --- the hand-over ---

def test_the_batch_takes_over_half_a_prompt() -> None:
    a, gdp = device.make()
    a._batched.drafts = drafts = MagicMock()
    drafts.follows = lambda slot: False
    a._draft_policy = SimpleNamespace(mtp_disable_pos=32768)
    device.run(a, 1, 6200, 0, 4096)  # another prompt has the states that always exist
    lone, copies = {0: gdp.init_state()}, []
    held = lone[0].conv_tail3_rm = device.Tensor.new()
    lone[0].pos = 4096
    a.runner = MagicMock(states=lone, gdp_ids=[0])
    a._solo_active, a._solo_part = True, adapter_module._SoloPart(4096, 6200, (3, 4, 5), True)
    with patch.object(adapter_module.ttnn, "copy", lambda src, dst: copies.append((src, dst)), create=True):
        a.demote_solo_spec_to_batched()
    mine = a._slot_prefill_states[0][0]
    assert mine is not lone[0] and mine is not a._pf_gdp_pool[0] and mine is not a._slot_prefill_states[1][0], "a state is shared"
    assert (lone[0].S, mine.S) in copies and (lone[0].conv_packed, mine.conv_packed) in copies
    assert mine.conv_tail3_rm is held and lone[0].conv_tail3_rm is None and mine.pos == 4096
    drafts.take_over.assert_called_once_with((3, 4, 5), 4097)
    drafts.follow.assert_called_with(0)
    assert not a._solo_active and a._solo_part is None
    gdp.kernels.clear()
    device.run(a, 0, 6200, 4096, 6144)
    device.run(a, 1, 6200, 4096, 6144)
    device.run(a, 0, 6200, 6144, 6200)
    assert {k for _, k in gdp.kernels} == {"parallel"}, gdp.kernels
    a.reset_slot(1)  # cancelled
    assert set(map(id, device.Tensor.live)) >= {id(lone[0].S), id(lone[0].conv_packed)} and len(device.Tensor.live) == 4, len(device.Tensor.live)


def main() -> int:
    test_the_rule()
    print("PASS test_the_rule", flush=True)
    for test in (test_behind_a_long_prompt, test_two_long_ones_and_cancels, test_a_request_knows_what_it_waited_for, test_saved_prefixes_in_turns, test_without_the_rule_it_is_noticed):
        test()
        print(f"PASS {test.__name__}", flush=True)
    device.on_fake_device(test_the_batch_takes_over_half_a_prompt)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
