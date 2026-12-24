#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""No prompt may compile a program after the start: traces are live then, and each new program takes DRAM for good.

The real server on tt-metal's mock device (mock_server.py) gets prompts of every number of tile rows up to 2,048 tokens, whole
and not, longer ones, scattered KV blocks, chats, drafts, saved prefixes, and all this next to another user. The number of
programs must stay what it was after the start. About four minutes in tt-metal's image, without cards; the first run on a
machine also compiles all kernels, which takes about half an hour. Where the image or the model is missing, it says so and checks nothing.
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path
from typing import Any, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ttmx.tests import mock_server  # noqa: E402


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
    print(f"  {slots} slots: {asked} prompts in {time.time() - t0:.0f} s, {started} programs after the start, {count()} now", flush=True)
    return grown


def main() -> int:
    if "TT_METAL_MOCK_CLUSTER_DESC_PATH" in os.environ:  # in the image
        grown = sweep(int(sys.argv[1]))
        sys.stdout.flush()
        os._exit(1 if grown else 0)  # closing a mock device waits for hardware
    lacks = mock_server.missing()
    if lacks:
        print(f"SKIPPED, nothing was checked: {lacks}")
        return 0
    for slots in (8, 1):
        t0 = time.monotonic()
        if mock_server.run_in_image(Path(__file__).resolve(), str(slots), timeout_s=1800.0) != 0:
            raise AssertionError(f"prompts compiled programs in a server with {slots} slots, or it failed: see above")
        print(f"PASS no new programs with {slots} slots ({time.monotonic() - t0:.0f} s)", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
