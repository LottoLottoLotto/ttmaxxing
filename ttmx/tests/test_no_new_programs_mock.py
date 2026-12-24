#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""No prompt may compile a program after the start: traces are live then, and each new program takes DRAM for good.

The real server on tt-metal's mock device (mock_server.py) gets prompts of every number of tile rows up to 2,048 tokens, whole
and not, longer ones, scattered KV blocks, chats, drafts, saved prefixes, and all this next to another user. The number of
programs must stay what it was after the start. Then some servers with other numbers of slots and shorter contexts get a few
prompts each; `--sizes` tries all of them instead, in half an hour. About seven minutes in tt-metal's image, without cards; the first run on a
machine also compiles all kernels, which takes about half an hour. Where the image or the model is missing, it says so and checks nothing.
"""
from __future__ import annotations

import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ttmx.core.requests import ClientGone  # noqa: E402
from ttmx.tests import mock_server  # noqa: E402


def in_turns(engine: Any, ids: Any, ask: Any) -> None:
    """Prompts that arrive while a lone one is in the middle of its own: the batch takes that one over. Then the device must
    hold what it held before."""
    import ttnn

    md = engine.adapter.sess.mesh_device
    held = lambda: [ttnn.device.get_memory_view(md, t).total_bytes_allocated_per_bank for t in (ttnn.BufferType.DRAM, ttnn.BufferType.L1)]
    while engine._sched.active:
        time.sleep(0.01)
    before, errors, chunks = held(), [], []
    real = engine.adapter.prefill_chunk

    def chunk(slot: int, tokens: Any, start: int, *a: Any, use_solo_spec: bool = False, full_prompt_ids: Any = (), **k: Any) -> Any:
        chunks.append((len(full_prompt_ids), start, use_solo_spec))
        return real(slot, tokens, start, *a, use_solo_spec=use_solo_spec, full_prompt_ids=full_prompt_ids, **k)

    def user(n: int, spec_k: int, stay: int) -> None:
        try:
            t0 = time.monotonic()
            for _ in engine.generate(ids(n), 4, spec_k=spec_k, prefix_reuse=n > 9000, gone=lambda: time.monotonic() - t0 > stay):
                pass
        except ClientGone:
            pass
        except Exception as exc:
            errors.append(f"{n} tokens: {type(exc).__name__}: {exc}")

    engine.adapter.prefill_chunk = chunk
    for spec_k in (-1, 0):
        users = [threading.Thread(target=user, args=(20_000 + spec_k, spec_k, 100))]
        users[0].start()
        while not any(n == 20_000 + spec_k and start > 0 for n, start, _ in chunks):
            time.sleep(0.005)
        users += [threading.Thread(target=user, args=(n, spec_k, stay)) for n, stay in ((40, 100), (50, 100), (100, 100), (700, 100), (9500, 100), (9000, 1))]
        for u in users[1:]:
            u.start()
        for u in users:
            u.join()
        ways = [lone for n, _, lone in chunks if n == 20_000 + spec_k]
        if ways[0] is not True or ways[-1] is not False:
            errors.append(f"the batch did not take over: {ways}")
    engine.adapter.prefill_chunk = real
    ask("after prompts in turns", ids(300))
    while engine._sched.active or engine._prefixes.saving:
        time.sleep(0.01)
    if errors or held() != before:
        raise AssertionError(f"{errors}, bytes per bank {before} -> {held()}")


def sweep(slots: int) -> List[str]:
    """The kinds of prompts that added programs."""
    adapter = mock_server.start(slots)
    from ttmx.api.server import InProcessEngine
    from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

    engine, g = InProcessEngine(adapter, total_slots=slots), random.Random(1)
    count, grown, asked, t0 = adapter.sess.mesh_device.num_program_cache_entries, [], 0, time.time()
    started = count()
    ids = lambda n: [g.randrange(1000, 60_000) for _ in range(n)]
    allocate, scattered = engine._kv_pool.alloc_blocks, False

    def blocks(need: int, tenant: str, request: str) -> List[int]:
        if not scattered:
            return allocate(need, tenant, request)
        many, mine = allocate(need + 60, tenant, request), []
        at = 0
        while len(mine) < need and len(many) - at > need - len(mine):
            run = g.randint(1, 6)
            mine += many[at : at + run]
            at += run + 1
        mine = (mine + many[at:])[:need]
        engine._kv_pool.release_blocks([b for b in many if b not in set(mine)], request)
        return mine

    engine._kv_pool.alloc_blocks = blocks

    def ask(kind: str, prompt: List[int], new: int = 1, **options: Any) -> None:
        nonlocal asked
        before, asked = count(), asked + 1
        for _ in engine.generate(prompt, new, **{"spec_k": 0, "prefix_reuse": False, **options}):
            pass
        while engine._prefixes.saving:
            time.sleep(0.005)
        if count() != before:
            grown.append(f"{kind}, {len(prompt)} tokens: {count() - before} programs")
            print(f"  NEW {grown[-1]}", flush=True)

    some = (20, 40, 63, 64, 70, 100, 128, 200, 300, 600, 1100, 1120, 2000, 2048, 2049, 2100, 4097, 5000)
    for row in range(1, 65, 1 if slots > 1 else 4):  # one slot runs the same code
        for n in (32 * row - 15, 32 * row):
            ask("alone", ids(n))
    for n in (2, 5, 16, 2049, 2079, 2100, 2600, 4095, 4097, 4300, 6200, 8200):
        ask("alone", ids(n))
    for n in some:
        ask("a chat", ids(n), 2, guess=FastTekkenV15.THINK_START)
        ask("with drafts", ids(n), 3, spec_k=-1)
    first = ids(5000)
    for prompt in (first, first[:4500] + ids(300), first[:4096] + ids(20), first[:4100] + ids(1500)):
        ask("saved and resumed", prompt, prefix_reuse=True)
    if slots > 1:
        scattered = True
        for n in some:
            ask("scattered blocks", ids(n))
        scattered = False
        other = engine.generate(ids(24), 3000, spec_k=0, prefix_reuse=False)
        for _ in range(3):
            next(other)
        for n in (3, *some):
            ask("next to a user", ids(n))
            ask("next to a user, with drafts", ids(n), 3, spec_k=-1)
        scattered = True
        for n in some:
            ask("scattered blocks next to a user", ids(n))
        other.close()
        scattered = False
        in_turns(engine, ids, ask)
    print(f"  {slots} slots: {asked} prompts in {time.time() - t0:.0f} s, {started} programs after the start, {count()} now", flush=True)
    return grown


# Numbers of slots between two numbers of rows of a step, and the contexts that have a warm-up of their own: prompts in one
# chunk, in two, and with whole blocks of 4,096 tokens.
SIZES = ((5, 2048), (3, 4096), (1, 8192))
ALL_SIZES = tuple((slots, context) for context in (2048, 4096, 8192, 32768, 262144) for slots in range(1, 9))


def few(slots: int, context: int) -> List[str]:
    """What goes wrong with a few prompts of every kind of length, one after the other and from all users at once."""
    adapter = mock_server.start(slots, "--max-seq-len", str(context))
    from ttmx.api.server import InProcessEngine

    engine, wrong, t0 = InProcessEngine(adapter, total_slots=slots), [], time.time()
    count = adapter.sess.mesh_device.num_program_cache_entries
    started = count()

    def ask(n: int, spec_k: int, new: int) -> None:
        before = count()
        try:
            got = sum(kind == "tok" for kind, _ in engine.generate([1000 + i % 50_000 for i in range(n)], new, spec_k=spec_k, prefix_reuse=False))
            assert got >= 1
        except Exception as exc:
            wrong.append(f"{n} tokens, spec_k {spec_k}: {type(exc).__name__}: {exc}")
        if count() != before:
            wrong.append(f"{n} tokens, spec_k {spec_k}: {count() - before} new programs")

    for n in (5, 20, 64, 100, 200, 300, 600, 1100, 2030, 2060, 2100, 2200, 2400, 3000, 3500, 4120, 4200, 5000, 6200, 8300, context - 1):
        if n < context:
            ask(n, 0, 1)
            ask(n, -1, min(3, context - n))
    users = [threading.Thread(target=ask, args=(n, spec_k, 30)) for n in (5, 30, 100, min(context, 9000) // 3) for spec_k in (0, -1)][:slots]
    for u in users:
        u.start()
    for u in users:
        u.join()
    for line in wrong:
        print(f"  WRONG with {slots} slots and {context} tokens: {line[:300]}", flush=True)
    print(f"  {slots} slots, {context} tokens: {started} programs after the start, {count()} now, {time.time() - t0:.0f} s after the start", flush=True)
    return wrong


def main() -> int:
    if "TT_METAL_MOCK_CLUSTER_DESC_PATH" in os.environ:  # in the image
        grown = sweep(int(sys.argv[1])) if len(sys.argv) == 2 else few(int(sys.argv[1]), int(sys.argv[2]))
        sys.stdout.flush()
        os._exit(1 if grown else 0)  # closing a mock device waits for hardware
    lacks = mock_server.missing()
    if lacks:
        print(f"SKIPPED, nothing was checked: {lacks}")
        return 0
    for size in ALL_SIZES if "--sizes" in sys.argv else ((8,), (1,), *SIZES):
        t0 = time.monotonic()
        mock_server.run_in_image(Path(__file__).resolve(), *map(str, size), timeout_s=1800.0)
        what = f"{size[0]} slots" + (f" and {size[1]} tokens" if len(size) > 1 else "")
        print(f"PASS no new programs with {what} ({time.monotonic() - t0:.0f} s)", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
