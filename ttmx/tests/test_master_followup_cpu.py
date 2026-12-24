#!/usr/bin/env python3
"""CPU tests + mutations for master-followup (1a preflight registration, 1b min-heap lowest slot, 1c co-batch short)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from ttmx.core.interfaces import SamplingConfig
from ttmx.core.scheduler import HybridScheduler, PrefillTurns, ScheduledRequest
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S
from ttmx.api.server import InProcessEngine
from ttmx.backend.fake import FakeModelAdapter


class _CountingFakeAdapter(FakeModelAdapter):
    def __init__(self, total_slots: int = 8) -> None:
        super().__init__(total_slots=total_slots)
        self.prefill_calls = 0

    def prefill_chunk(self, *args, **kwargs):
        self.prefill_calls += 1
        return super().prefill_chunk(*args, **kwargs)


def test_lowest_slot_min_heap_after_8_to_4() -> None:
    sched = HybridScheduler(PrefillTurns(CHUNKS, PREFILL_TOKENS_PER_S), max_slots=8, batch_buckets=(2, 4, 8))
    # 1. Admit 8 requests -> slots 0..7
    for i in range(8):
        sched.submit(ScheduledRequest(req_id=f"r8_{i}", tenant_id="t0", prompt_ids=[1, 2, 3], max_new_tokens=16, sampling=SamplingConfig()))
    sched.admit()
    assert sorted(sched.active.keys()) == list(range(8))

    # 2. Release all 8 in ascending order 0, 1, 2, 3, 4, 5, 6, 7 (worst case for LIFO stack!)
    for s in range(8):
        sched.release(s)
    assert len(sched.active) == 0

    # 3. Admit 4 requests -> MUST get slots {0, 1, 2, 3}, NEVER {4, 5, 6, 7}!
    for i in range(4):
        sched.submit(ScheduledRequest(req_id=f"r4_{i}", tenant_id="t0", prompt_ids=[1, 2, 3], max_new_tokens=16, sampling=SamplingConfig()))
    sched.admit()
    got_slots = sorted(sched.active.keys())
    assert got_slots == [0, 1, 2, 3], f"Expected lowest slots [0,1,2,3], got {got_slots}"


def test_multi_short_cobatch_vs_lone_padded() -> None:
    """When >= 2 short (32-tok) prompts arrive concurrently, they use co-batched decode_step prefill;
    a lone 32-tok prompt keeps the padded prefill_chunk path."""
    # 1. Lone 32-tok prompt -> uses prefill_chunk (not token-by-token co-batch)
    ad_lone = _CountingFakeAdapter(total_slots=8)
    eng_lone = InProcessEngine(ad_lone, total_slots=8)
    try:
        toks = [v for k, v in eng_lone.generate([5] * 32, 4, temperature=0.0, spec_k=0) if k == "tok"]
        assert len(toks) == 4
        assert ad_lone.prefill_calls >= 1, "Lone 32-tok prompt should use prefill_chunk!"
    finally:
        eng_lone.close()

    # 2. 4 concurrent 32-tok prompts -> co-batch through decode_step (<= 1 prefill_chunk call!)
    ad_multi = _CountingFakeAdapter(total_slots=8)
    eng_multi = InProcessEngine(ad_multi, total_slots=8)
    try:
        barrier = threading.Barrier(4)
        outs = {}
        def _run(i: int):
            barrier.wait(timeout=5.0)
            outs[i] = [v for k, v in eng_multi.generate([5 + i] * 32, 8, temperature=0.0, spec_k=0) if k == "tok"]
        ts = [threading.Thread(target=_run, args=(i,)) for i in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
        assert all(len(outs.get(i, [])) == 8 for i in range(4))
        assert ad_multi.prefill_calls <= 1, f"Expected co-batched short prefill, got {ad_multi.prefill_calls} prefill_chunk calls"
    finally:
        eng_multi.close()


def test_preflight_catches_unregistered_test_file() -> None:
    root = Path(__file__).resolve().parents[2]
    fake_test = root / "ttmx" / "tests" / "test__tmp_unregistered_mutation_check.py"
    try:
        fake_test.write_text("# temporary unregistered test file for preflight mutation check\n")
        p = subprocess.run(
            [sys.executable, str(root / "preflight_check.py")],
            capture_output=True,
            text=True,
        )
        assert p.returncode != 0, "preflight_check.py did NOT fail on unregistered test_*.py!"
        assert "unregistered test file" in (p.stderr + p.stdout), f"Missing error msg: {p.stderr}"
    finally:
        fake_test.unlink(missing_ok=True)
    print("  [mutation] preflight_check caught unregistered test_*.py file", flush=True)


def test_mutation_lifo_fails_lowest_slot() -> None:
    """Mutation: revert _free_slots to LIFO list -> test_lowest_slot_min_heap_after_8_to_4 MUST FAIL."""
    import heapq
    orig_pop, orig_push = heapq.heappop, heapq.heappush
    try:
        heapq.heappop = lambda h: h.pop()  # type: ignore[assignment]
        heapq.heappush = lambda h, x: h.append(x)  # type: ignore[assignment]
        caught = False
        try:
            test_lowest_slot_min_heap_after_8_to_4()
        except AssertionError:
            caught = True
        assert caught, "Mutation (LIFO _free_slots) NOT caught!"
    finally:
        heapq.heappop, heapq.heappush = orig_pop, orig_push
    print("  [mutation] LIFO _free_slots CAUGHT by test_lowest_slot_min_heap_after_8_to_4", flush=True)


def main() -> int:
    test_lowest_slot_min_heap_after_8_to_4()
    test_preflight_catches_unregistered_test_file()
    test_mutation_lifo_fails_lowest_slot()
    print("MASTER FOLLOWUP CPU TESTS + 2 MUTATIONS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
