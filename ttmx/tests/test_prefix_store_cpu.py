#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the prefix store: the tree of saved prefixes, and all three servers on a fake model.

The fake model draws every token from the KV rows its blocks really hold and from a state that must match them, so rows
or states that come back wrong change the answer or stop the request.
"""
from __future__ import annotations

import io
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.api.protocol import run_protocol_loop  # noqa: E402
from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.backend.fake import FakeModelAdapter  # noqa: E402
from ttmx.core import prefix_store as ps  # noqa: E402
from ttmx.core.kv_pool import KVBlockPool  # noqa: E402
from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402
from ttmx.tests.steady import until  # noqa: E402


def text(n: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 50000) for _ in range(n)]


# --- the tree ---

def part(n: int = 10) -> ps.Part:
    return ps.Part(object(), n)


def save(store: ps.PrefixStore, tenant: str, tokens: Sequence[int], cut: int, state: int = 10, kv: int = 100) -> bool:
    segments = [ps.Segment(a, b, [part(kv)]) for a, b in store.missing(tenant, tokens, cut)]
    return store.put(tenant, tokens, cut, segments, [part(state)])


def cut_of(store: ps.PrefixStore, tenant: str, tokens: Sequence[int]) -> int:
    found = store.find(tenant, tokens)
    if found is None:
        return 0
    assert [s.start for s in found.segments] == [0, *(s.end for s in found.segments[:-1])]
    assert found.segments[-1].end == found.cut
    return found.cut


def test_segments_are_shared_and_counted() -> None:
    store = ps.PrefixStore(10_000, CHUNKS)
    a = text(8192, 0) + text(8192, 1)
    b = a[:8192] + text(8192, 2)
    assert save(store, "t", a, 16384) and store.used_bytes == 4 * 100 + 10
    assert store.missing("t", b, 12288) == [(8192, 12288)]
    assert save(store, "t", b, 12288) and store.used_bytes == 5 * 100 + 20
    assert cut_of(store, "t", a + [1]) == 16384 and cut_of(store, "t", b) == 12288
    first = store.find("t", a + [1]).segments
    assert first[0] is store.find("t", b).segments[0]
    store._drop(next(iter(store._states)))  # a, the least recently used
    assert cut_of(store, "t", a + [1]) == 0 and cut_of(store, "t", b) == 12288
    assert store.used_bytes == 3 * 100 + 10, "the shared segments stay, those of a alone go"
    store._drop(next(iter(store._states)))
    assert store.used_bytes == 0 and not store._nodes


def test_tenants_do_not_see_each_other() -> None:
    store = ps.PrefixStore(10_000, CHUNKS)
    a = text(5000, 0)
    assert save(store, "one", a, 4096) and save(store, "two", a, 4096)
    assert store.used_bytes == 2 * 110, "nothing is shared between tenants"
    assert cut_of(store, "three", a) == 0
    assert store.evict_tenant("one") == 1
    assert cut_of(store, "one", a) == 0 and cut_of(store, "two", a) == 4096


def test_only_cuts_are_used() -> None:
    store = ps.PrefixStore(10_000, CHUNKS)
    a = text(9000, 0)
    assert save(store, "t", a, 2048) and save(store, "t", a, 4096)
    for n, want in ((2048, 0), (2049, 2048), (4095, 2048), (4096, 0), (4097, 4096), (9000, 4096)):
        assert cut_of(store, "t", a[:n]) == want, n
    assert cut_of(store, "t", [7] + a[1:]) == 0
    assert not store.put("t", a, 8192, [], [part()]), "a prefix with a hole"


def test_the_budget_holds_and_the_oldest_goes() -> None:
    store = ps.PrefixStore(350, CHUNKS)
    prompts = [text(4100, i) for i in range(4)]
    for p in prompts[:3]:
        assert save(store, "t", p, 4096)
    assert cut_of(store, "t", prompts[0]) == 4096  # used again, so the second is the oldest now
    assert save(store, "t", prompts[3], 4096)
    assert store.used_bytes <= 350 and [cut_of(store, "t", p) for p in prompts] == [4096, 0, 4096, 4096]
    assert not save(store, "t", text(16384, 9), 16384) and store.counts["too_large"] == 1
    assert store.used_bytes <= 350 and cut_of(store, "t", prompts[3]) == 4096, "a prefix that never fits evicts nobody"
    assert ps.PrefixStore(0, CHUNKS).save_points("t", prompts[0]) == ()


def test_where_states_are_saved() -> None:
    store = ps.PrefixStore(10 ** 6, CHUNKS)
    assert store.save_points("t", text(2047, 0)) == ()
    assert store.save_points("t", text(3000, 0)) == (2048,)
    assert store.save_points("t", text(4096, 0)) == (4096,)
    a = text(40000, 0)
    assert store.save_points("t", a) == (16384, 32768, 36864)
    assert store.save_points("t", a, resumed_at=16384) == (32768, 36864)
    for cut in (16384, 32768, 36864):
        assert save(store, "t", a, cut)
    assert store.save_points("t", a) == ()
    b = a[:9000] + text(4000, 1)  # leaves the path of a after 8,192 tokens, where no state is
    assert store.save_points("t", b) == (8192, 12288)
    assert save(store, "t", b, 8192) and cut_of(store, "t", a[:9000] + text(500, 2)) == 8192


def test_random_histories() -> None:
    """Whatever is saved and evicted: the sizes add up, every segment leads to a state, and every find is a true prefix."""
    rng = random.Random(5)
    store, base = ps.PrefixStore(2500, CHUNKS), text(20000, 0)
    for step in range(600):
        shared = rng.randrange(0, 5) * 4096
        tokens = base[:shared] + text(rng.randrange(1, 9000), rng.randrange(6))
        tenant = rng.choice("ab")
        for cut in store.save_points(tenant, tokens):
            save(store, tenant, tokens, cut, state=rng.randrange(1, 60), kv=rng.randrange(1, 200))
        if rng.random() < 0.03:
            store.evict_tenant(tenant)
        nodes = store._nodes.values()
        assert store.used_bytes == sum(ps._size(n.segment.kv) + ps._size(n.state or []) for n in nodes) <= 2500
        for n in nodes:
            assert n.children == sum(m.parent is n for m in nodes) and (n.state or n.children)
            assert n.parent is None or store._nodes[n.parent.key] is n.parent
        cut_of(store, tenant, tokens)


# --- the servers ---

class Model(FakeModelAdapter):
    """Notes what is computed. `gate` stops the save of KV rows until it is set."""

    def __init__(self, solo: bool = False, **kw: Any) -> None:
        super().__init__(max_seq_len=32768, supports_solo_spec=solo, **kw)
        self.prefilled: List[Tuple[int, int]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.reading = threading.Event()
        self.reads = 0
        self.fail: Optional[str] = None

    def prefill_chunk(self, slot, token_ids, start_pos, *a, **k):
        self.prefilled.append((start_pos, start_pos + len(token_ids)))
        return super().prefill_chunk(slot, token_ids, start_pos, *a, **k)

    def read_kv(self, first, blocks, part):
        self.reading.set()
        assert self.gate.wait(20.0)
        self.reads += 1
        if self.fail == "read":
            raise RuntimeError("the card is gone")
        return super().read_kv(first, blocks, part)

    def write_kv(self, first, blocks, part, data):
        if self.fail == "write":
            raise RuntimeError("the card is gone")
        super().write_kv(first, blocks, part, data)


def ask(engine: InProcessEngine, prompt: List[int], n: int = 4, **kw: Any) -> Tuple[List[int], int]:
    """(tokens, reused)"""
    tokens, reused = [], None
    for kind, value in engine.generate(list(prompt), n, temperature=0.0, **kw):
        if kind == "tok":
            tokens.append(value)
        elif kind == "reused":
            reused = value
        elif kind == "done":
            assert value["reused"] == reused
    return tokens, reused


def settle(engine: InProcessEngine) -> None:
    deadline = time.time() + 20
    while engine._prefixes.saving or engine._kv_pool.num_free_blocks != engine._kv_pool.num_blocks - 1:
        assert time.time() < deadline, "saves or blocks are left over"
        time.sleep(0.002)


def with_engine(test: Callable[[Model, InProcessEngine], None], slots: int = 4, solo: bool = False, **kw: Any) -> None:
    model = Model(solo=solo)
    engine = InProcessEngine(model, total_slots=slots, **kw)
    try:
        test(model, engine)
        settle(engine)
    finally:
        model.gate.set()
        engine.close()


def cold(prompt: List[int], n: int = 4) -> List[int]:
    out: List[int] = []
    with_engine(lambda model, engine: out.extend(ask(engine, prompt, n)[0]), prefix_cache_gb=0)
    return out


def check_reuse(model: Model, engine: InProcessEngine) -> None:
    first = text(5000, 0)
    assert ask(engine, first) == (cold(first), 0)
    settle(engine)
    for prompt, want in (
        (first, 4096), (first[:4500] + text(3000, 1), 4096), (first[:4096], 0), (first[:4000], 0), (text(5000, 2), 0),
    ):
        model.prefilled.clear()
        model._kv_mem.clear()  # a request often gets the blocks of the last one, whose rows would hide that some are missing
        assert ask(engine, prompt) == (cold(prompt), want), (len(prompt), want)
        assert model.prefilled[0][0] == want and model.prefilled[-1][1] == len(prompt)
        settle(engine)
    assert ask(engine, first, tenant_id="other") == (cold(first), 0)
    assert ask(engine, first, prefix_reuse=False)[1] == 0
    settle(engine)
    assert engine.evict_tenant("default")[0] > 0
    assert ask(engine, first)[1] == 0 and ask(engine, first, tenant_id="other")[1] == 4096


def test_reuse() -> None:
    for slots, solo in ((4, False), (4, True), (1, False)):
        with_engine(check_reuse, slots=slots, solo=solo)


def test_long_prompts_save_several_states() -> None:
    a = text(21000, 0)

    def check(model: Model, engine: InProcessEngine) -> None:
        ask(engine, a, 2)
        settle(engine)
        assert engine._prefixes.stats()["prefixes"] == 2  # at 16,384 and 20,480
        b = a[:17000] + text(100, 1)
        assert ask(engine, b, 2) == (cold(b, 2), 16384)
        assert ask(engine, a, 2) == (cold(a, 2), 20480)

    for slots, solo in ((4, True), (4, False), (1, False)):
        with_engine(check, slots=slots, solo=solo)


def test_next_to_other_users() -> None:
    """Six users, two prompts in common, on four slots: every answer is the one of an empty server."""
    base = [text(8300, 0), text(4200, 1)]
    prompts = [base[i % 2] + text(50 + 30 * i, 10 + i) for i in range(6)]
    want = [cold(p, 12) for p in prompts]

    def check(model: Model, engine: InProcessEngine) -> None:
        for _ in range(2):
            got: Dict[int, Tuple[List[int], int]] = {}
            threads = [threading.Thread(target=lambda i=i: got.update({i: ask(engine, prompts[i], 12)})) for i in range(6)]
            [t.start() for t in threads]
            [t.join(60) for t in threads]
            assert [got[i][0] for i in range(6)] == want
        assert all(got[i][1] for i in range(6)), "all of the second round start from a prefix"

    with_engine(check)


def test_a_cancelled_request_and_the_reuse_of_its_blocks() -> None:
    """The user leaves while the prompt is being saved, and others get all free blocks meanwhile."""
    prompt = text(4200, 0)

    def check(model: Model, engine: InProcessEngine) -> None:
        engine._kv_pool._free = engine._kv_pool._free[-140:]  # room for two such prompts
        total = engine._kv_pool.num_free_blocks
        model.gate.clear()
        stream = engine.generate(list(prompt), 64, temperature=0.0)
        assert next(stream)[0] == "reused" and next(stream)[0] == "tok"
        assert model.reading.wait(10.0)
        stream.close()
        other: List[Any] = []
        t = threading.Thread(target=lambda: other.append(ask(engine, text(4300, 5), tenant_id="b")))
        t.start()
        time.sleep(0.05)
        model.gate.set()
        t.join(20)
        assert other[0][0] == cold(text(4300, 5))
        deadline = time.time() + 20
        while engine._prefixes.saving and time.time() < deadline:
            time.sleep(0.002)
        assert ask(engine, prompt) == (cold(prompt), 4096), "the prefix was saved, and is intact"
        while engine._prefixes.saving:
            time.sleep(0.002)
        until(lambda: engine._kv_pool.num_free_blocks == total, "blocks are lost")
        assert not engine._prefixes.errors
        engine._kv_pool.__init__(engine._kv_pool.num_blocks)

    with_engine(check)


def test_evicted_while_it_is_saved() -> None:
    def check(model: Model, engine: InProcessEngine) -> None:
        model.gate.clear()
        user = threading.Thread(target=ask, args=(engine, text(4200, 0)))
        user.start()
        assert model.reading.wait(10.0)
        engine.evict_tenant("default")
        model.gate.set()
        user.join(20.0)
        settle(engine)
        assert engine._prefixes.stats()["prefixes"] == engine._prefixes.stats()["errors"] == 0

    with_engine(check)


def test_failures_stay_local() -> None:
    prompt = text(4200, 0)

    def check(model: Model, engine: InProcessEngine) -> None:
        model.fail = "read"
        assert ask(engine, prompt) == (cold(prompt), 0)
        settle(engine)
        assert engine._prefixes.stats()["errors"] == 1 and engine._prefixes.stats()["prefixes"] == 0
        model.fail = None
        ask(engine, prompt)
        settle(engine)
        model.fail = "write"
        try:
            ask(engine, prompt)
        except RuntimeError as exc:
            assert "the card is gone" in str(exc)
        else:
            raise AssertionError("a request with half a prefix was answered")
        model.fail = None
        settle(engine)
        assert ask(engine, prompt) == (cold(prompt), 4096)

    with_engine(check)


def test_the_switch() -> None:
    def check(model: Model, engine: InProcessEngine) -> None:
        for _ in range(2):
            assert ask(engine, text(4200, 0))[1] == 0
        assert model.reads == 0

    for slots in (1, 4):
        with_engine(check, slots=slots, prefix_cache_gb=0)


def test_saves_take_a_small_share_of_the_time() -> None:
    clock = [100.0]
    pool = KVBlockPool(300)

    class Slow(Model):
        def read_kv(self, first, blocks, part):
            clock[0] += 0.005
            return ps.Part(None, 1)

    cache = ps.PrefixCache(ps.PrefixStore(10 ** 9, CHUNKS), Slow(), pool)
    tokens = text(16384, 0)
    cache.start_save("t", tokens, 16384, pool.alloc_blocks(256, "t", "r"), [])
    with patch.object(ps.time, "perf_counter", lambda: clock[0]):
        start, saving = clock[0], 0
        while cache.saving:
            saving += cache.save_slice(urgent=False)
            clock[0] += 0.001  # a decode step
    assert saving == 4 * 2 and 0.8 * 0.4 < clock[0] - start < 1.2 * 0.4, (saving, clock[0] - start)


def test_the_engine_process() -> None:
    a, b = text(4200, 0), text(4100, 1)
    lines = "".join(f"GEN 4 tenant={t} {','.join(map(str, p))}\n" for t, p in (("x", a), ("x", a), ("y", a), ("x", b), ("x", a)))
    for gb, want in ((1.0, [0, 4096, 0, 0, 4096]), (0.0, [0] * 5)):
        out = io.StringIO()
        with patch("ttmx.api.protocol.signal.signal"):
            run_protocol_loop(Model(), Slowly(lines, out), out, prefix_cache_gb=gb)
        got = out.getvalue().splitlines()
        assert [int(l.split()[1]) for l in got if l.startswith("REUSED")] == want, got[:5]
        tokens = [int(l.split()[1]) for l in got if l.startswith("T ")]
        assert tokens == cold(a) * 3 + cold(b) + cold(a)


class Slowly:
    """Standard input that stays open until everything has been answered."""

    def __init__(self, lines: str, out: io.StringIO) -> None:
        self.lines, self.out = lines, out

    def __iter__(self):
        yield from self.lines.splitlines(keepends=True)
        until(lambda: self.out.getvalue().count("\nDONE ") == self.lines.count("GEN "))
        yield "QUIT\n"


def test_mutations() -> None:
    def no_hold(self, blocks):
        for b in blocks:
            self._meta[b].ref_count += 0

    def late(self):
        return None

    real_path = ps.PrefixStore._path
    for name, target, attr, new, test in (
        ("saved blocks are not held", KVBlockPool, "hold_blocks", no_hold, test_a_cancelled_request_and_the_reuse_of_its_blocks),
        ("the state is read too late", ps.PrefixCache, "finish_state", late, test_long_prompts_save_several_states),
        ("tenants share prefixes", ps.PrefixStore, "_path", lambda self, t, x: real_path(self, "", x), test_reuse),
        ("part of the rows is missing", ps.PrefixCache, "restore_slice", lambda self, r, budget_s=0: r.writes.clear(), test_reuse),
    ):
        with patch.object(target, attr, new):
            try:
                test()
            except (AssertionError, KeyError):
                continue
        raise AssertionError(f"not noticed: {name}")


def main() -> int:
    for name, test in list(globals().items()):
        if name.startswith("test_") and name != "test_mutations":
            test()
            print(f"PASS {name}", flush=True)
    test_mutations()
    print("PASS test_mutations\nALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
