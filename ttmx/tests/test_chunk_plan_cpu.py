#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""A prompt is cut into the same prefill chunks alone, next to other users, and when it resumes from a snapshot.

The chunks are taken from what the server, the scheduler, the adapter and `prefill_chunked` really do.
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple
from unittest.mock import patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

import torch

from ttmx.api import server
from ttmx.backend.fake import FakeModelAdapter
from ttmx.core.prefix_store import PrefixStore
from ttmx.core.interfaces import SamplingConfig
from ttmx.core.chunk_plan import ChunkPlan
from ttmx.core.scheduler import HybridScheduler, PrefillTurns, ScheduledRequest
from ttmx.models.nemochonk import prefill
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S
from ttmx.tests.test_short_prompt_traces_cpu import fake_device, make_adapter

SAMPLES = (12289, 14336, 14337, 16383, 16384, 16385, 20000, 32768, 33001, 65600, 122417, 239000, 249761, 262140)
LENGTHS = (*range(1, 12289), *SAMPLES)

Chunks = List[Tuple[int, int, int]]
ENGINE_PLAN = CHUNKS  # what the model tells the engine; the mutations replace it


def spans(start: int, stop: int) -> Chunks:
    """The chunks `prefill_chunked` runs when the server calls it for start..stop, as positions in the prompt."""
    return [(start + a, start + b, c) for a, b, c in prefill._chunk_spans(stop - start, start, 2048, True, True)]


def scheduled(n: int, others: bool) -> Chunks:
    """The chunks of a prompt that the scheduler hands out one by one, with or without decoding neighbours."""
    sched = HybridScheduler(PrefillTurns(ENGINE_PLAN, PREFILL_TOKENS_PER_S), max_slots=4)
    req = ScheduledRequest("p", "t", [1] * n, 4, SamplingConfig(), slot=3)
    if others:
        for slot in range(2):
            sched.active[slot] = ScheduledRequest(f"d{slot}", "t", [1] * 3, 4, SamplingConfig(), slot=slot, prefill_pos=3)
    sched.active[3] = req
    chunks: Chunks = []
    while req.is_prefilling:
        stop = req.prefill_pos + sched.chunk_size_for(req)
        chunks += spans(req.prefill_pos, stop)
        req.prefill_pos = stop
    return chunks


def test_same_chunks_alone_and_with_others() -> None:
    for n in LENGTHS:
        alone = spans(0, n)
        assert alone == scheduled(n, others=False) == scheduled(n, others=True), n
        assert alone[0][0] == 0 and alone[-1][1] == n
        for (_, stop, _), (start, _, _) in zip(alone, alone[1:]):
            assert stop == start
        for i, (start, stop, size) in enumerate(alone):
            assert size in CHUNKS.sizes and stop - start <= size
            assert size == CHUNKS.sizes[-1] or stop - start > size // 2, "padded further than needed"
            assert stop - start == size or i == len(alone) - 1, "only the last chunk may be padded"


def test_resumed_prompts_cut_at_the_same_places() -> None:
    for n in (*range(1, 12289, 7), 2047, 2048, 2049, 4095, 4096, 4097, 6144, 6145, *SAMPLES):
        cold = CHUNKS.split(0, n)
        for p in {1, 40, 300, 2048, 4096, 6144, 8192, 10240, n - n % 4096, n - 1, n}:
            same = 0 < p < n and CHUNKS.split(p, n) == [c for c in cold if c[0] >= p] and any(c[0] == p for c in cold)
            assert CHUNKS.is_cut(p, n) == same, (p, n)
        saved = CHUNKS.snapshot_point(n)
        assert 0 <= saved <= n
        for longer in (n + 1, n + 100, n + 5000):
            if saved >= 4096 or (saved and longer < 4096):
                assert CHUNKS.is_cut(saved, longer), (saved, longer)


def test_the_server_uses_the_plan() -> None:
    """Through the engine: a prompt that arrives while another one decodes."""
    class Recorder(FakeModelAdapter):
        def __init__(self) -> None:
            super().__init__(max_ctx=8192, kv_block_size=64, max_draft_k=0)
            self.chunks: Dict[int, Chunks] = {}
            self.rows: Dict[int, int] = {}

        def describe(self):
            return replace(super().describe(), chunks=ENGINE_PLAN)

        def prefill_chunk(self, slot, token_ids, start_pos, block_table, sampling, **kw):
            n = len(kw["full_prompt_ids"])
            self.chunks.setdefault(n, []).extend(spans(start_pos, start_pos + len(token_ids)))
            return super().prefill_chunk(slot, token_ids, start_pos, block_table, sampling, **kw)

        def decode_step(self, cmd):
            time.sleep(0.001)
            for tok in cmd.token_ids:
                self.rows[tok] = self.rows.get(tok, 0) + 1
            return super().decode_step(cmd)

    ad = Recorder()
    eng = server.InProcessEngine(ad, total_slots=4)
    try:
        lengths = (16, 17, 65, 100, 2100, 2164, 2292, 3000, 4100, 4111, 6200, 8180)
        started = threading.Event()
        stop = threading.Event()

        def neighbour() -> None:
            for kind, _ in eng.generate([1, 2, 3], 8000, temperature=0.0, spec_k=0):
                if kind == "tok":
                    started.set()
                if stop.is_set():
                    break

        t = threading.Thread(target=neighbour)
        t.start()
        assert started.wait(10.0)
        for n in lengths:
            assert any(k == "done" for k, _ in eng.generate([200_000 + n] * n, 2, temperature=0.0, spec_k=0))
        stop.set()
        t.join(10.0)
        for n in lengths:
            rows = ad.rows.get(200_000 + n, 0)
            if n < CHUNKS.one_row_limit:
                assert n not in ad.chunks and rows == n, (n, ad.chunks.get(n), rows)
            else:
                assert ad.chunks[n] == CHUNKS.split(0, n) and rows == 0, (n, ad.chunks[n], rows)
    finally:
        eng.close()


def adapter_calls(n: int, resume_at: int = 0, save_at: Tuple[int, ...] = ()) -> Tuple[Chunks, List[int]]:
    """The chunks and the saved positions of the single-slot adapter for a prompt of n tokens."""
    a, _ = make_adapter()
    chunks: Chunks = []
    saved: List[int] = []
    a.runner.snapshot_gdp_on_device = lambda: None
    a._prefix_io = SimpleNamespace(
        state_reads=lambda cut, last_h: [lambda: last_h], resume=lambda states, cut, parts: None,
        has_draft_rows=lambda parts: True, resume_drafts=lambda cut, parts, token: None)
    pos = [resume_at]

    def prefill_chunked(model, toks, states, **kw):
        assert kw["pad_to_prepared_ladder"]
        chunks.extend(spans(pos[0], pos[0] + len(toks)))
        pos[0] += len(toks)
        states[5].cur_len = pos[0]
        return torch.zeros(8), torch.zeros(1, 1, 1, 3072)

    ids = list(range(n))
    with patch("ttmx.models.nemochonk.prefill.prefill_chunked", prefill_chunked):
        a.prefill_chunk(0, ids[resume_at:], resume_at, (), SamplingConfig(), full_prompt_ids=ids, save_at=save_at,
                        prefix_state=["state"] if resume_at else None, on_saved=lambda cut, reads: saved.append(cut))
    return chunks, saved


def test_the_adapter_saves_and_resumes_at_cuts() -> None:
    for n in (17, 300, 2047, 2048, 2100, 4095, 4096, 4100, 6200, 8192, 12000, 20000):
        cuts = PrefixStore(1, ENGINE_PLAN).save_points("t", list(range(n)))
        chunks, saved = adapter_calls(n, save_at=cuts)
        assert chunks == CHUNKS.split(0, n), (n, chunks)
        assert tuple(saved) == cuts and (CHUNKS.snapshot_point(n) in cuts or not cuts), (n, saved)
        for longer in (n + 5, n + 900, n + 4096):
            for p in saved:
                if CHUNKS.is_cut(p, longer):
                    resumed, _ = adapter_calls(longer, resume_at=p)
                    assert resumed == [c for c in CHUNKS.split(0, longer) if c[0] >= p], (p, longer)


def test_mutations() -> None:
    here = sys.modules[__name__]

    class OldSchedulerRule(ChunkPlan):
        def next(self, pos: int, end: int) -> Tuple[int, int]:
            # the largest prepared size that fits, 2,048 at most: what a prompt got next to other users
            size = next((c for c in self.sizes if c <= min(end - pos, 2048)), end - pos)
            return size, max(size, 64)

    class OldLoneTail(ChunkPlan):
        def next(self, pos: int, end: int) -> Tuple[int, int]:
            return (end - pos, 4096) if pos and 2048 < end - pos < 4096 else super().next(pos, end)

    class SavesAtTheEnd(ChunkPlan):
        def snapshot_point(self, end: int) -> int:
            return end

    def mutated(kind: type) -> ChunkPlan:
        return kind(CHUNKS.sizes, CHUNKS.one_row_limit)

    def must_fail(what: str, *tests: Callable[[], None]) -> None:
        for test in tests:
            try:
                test()
            except AssertionError:
                continue
            raise AssertionError(f"{test.__name__} does not notice: {what}")

    with patch.object(here, "ENGINE_PLAN", mutated(OldSchedulerRule)):
        must_fail("the old scheduler rule", test_same_chunks_alone_and_with_others, test_the_server_uses_the_plan)
    with patch.object(prefill, "CHUNKS", mutated(OldLoneTail)):
        must_fail("tails padded to 4,096", test_same_chunks_alone_and_with_others)
    with patch.object(ChunkPlan, "is_cut", lambda self, p, n: p % 2048 == 0 and 0 < p < n):
        must_fail("resuming at every 2,048", test_resumed_prompts_cut_at_the_same_places)
    with patch.object(here, "ENGINE_PLAN", mutated(SavesAtTheEnd)):
        must_fail("snapshots at the end of a prompt", test_the_adapter_saves_and_resumes_at_cuts)
    with patch.object(here, "ENGINE_PLAN", replace(CHUNKS, one_row_limit=0)):
        must_fail("no 1-row path in batches", test_the_server_uses_the_plan)


def main() -> int:
    test_same_chunks_alone_and_with_others()
    test_resumed_prompts_cut_at_the_same_places()
    test_the_server_uses_the_plan()
    fake_device(test_the_adapter_saves_and_resumes_at_cuts)
    fake_device(test_mutations)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
