#!/usr/bin/env python3
"""CPU tests + mutations for master-followup (1a preflight registration, 1b min-heap lowest slot)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ttmx.core.interfaces import SamplingConfig
from ttmx.core.scheduler import HybridScheduler, PrefillTurns, ScheduledRequest
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S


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


def test_preflight_catches_unregistered_test_file() -> None:
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as tmp:  # a copy, because other tests may be reading this tree
        shutil.copytree(root / "ttmx", Path(tmp) / "ttmx", ignore=shutil.ignore_patterns("__pycache__", "*.so"))
        for f in root.glob("*.py"):
            shutil.copy(f, tmp)

        def preflight() -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, f"{tmp}/preflight_check.py"], capture_output=True, text=True)

        assert preflight().returncode == 0, preflight().stdout
        (Path(tmp) / "ttmx/tests/test__tmp_unregistered_mutation_check.py").write_text("# not registered\n")
        p = preflight()
        assert p.returncode != 0, "preflight_check.py did NOT fail on unregistered test_*.py!"
        assert "unregistered test file" in (p.stderr + p.stdout), f"Missing error msg: {p.stderr}"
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
