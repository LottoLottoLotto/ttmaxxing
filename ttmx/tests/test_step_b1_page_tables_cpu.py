#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step B-1 CPU unit tests (page tables, contiguous-run preference, coalesce_block_runs, prepare_blocks hook)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.api.server import InProcessEngine
from ttmx.backend.fake.adapter import FakeModelAdapter
from ttmx.core.interfaces import StepCmd, StepResult
from ttmx.core.kv_pool import KVBlockPool, coalesce_block_runs


def test_coalesce_block_runs() -> None:
    assert coalesce_block_runs([]) == []
    assert coalesce_block_runs([0, 0]) == []
    assert coalesce_block_runs([5]) == [(5, 1)]
    assert coalesce_block_runs([3, 4, 5, 6]) == [(3, 4)]
    assert coalesce_block_runs([10, 11, 2, 3, 4, 9, 0, 15]) == [(10, 2), (2, 3), (9, 1), (15, 1)]
    # Non-monotonic descending order stays separate runs (logical order preserved!)
    assert coalesce_block_runs([5, 4, 3]) == [(5, 1), (4, 1), (3, 1)]


def test_contiguous_run_preference_and_fragmented_fallback() -> None:
    pool = KVBlockPool(num_blocks=16, block_size=64, assert_ownership=True)
    b1 = pool.alloc_blocks(4, "ta", "r1")  # [1, 2, 3, 4]
    b2 = pool.alloc_blocks(4, "tb", "r2")  # [5, 6, 7, 8]
    b3 = pool.alloc_blocks(4, "ta", "r3")  # [9, 10, 11, 12]
    assert b1 == [1, 2, 3, 4] and b2 == [5, 6, 7, 8] and b3 == [9, 10, 11, 12]

    # Release b2 ([5..8]) -> free list has [5..8] (len 4) and [13..15] (len 3)
    pool.release_blocks(b2, "r2")
    # Requesting 3 blocks MUST pick a contiguous run ([5, 6, 7] — lowest contiguous fit!)
    b4 = pool.alloc_blocks(3, "tc", "r4")
    assert b4 == [5, 6, 7], f"Expected contiguous run [5,6,7], got {b4}"
    pool.release_blocks(b4, "r4")

    # Requesting 6 blocks has no contiguous run of 6 -> falls back cleanly to [5,6,7,8,13,14]
    b5 = pool.alloc_blocks(6, "td", "r5")
    assert b5 == [5, 6, 7, 8, 13, 14], f"Expected fragmented fallback [5,6,7,8,13,14], got {b5}"
    assert coalesce_block_runs(b5) == [(5, 4), (13, 2)]

    pool.release_blocks(b1, "r1")
    pool.release_blocks(b3, "r3")
    pool.release_blocks(b5, "r5")
    assert pool.num_free_blocks == 15


def test_engine_calls_prepare_blocks_and_passes_real_block_tables() -> None:
    class _SpyAdapter(FakeModelAdapter):
        def __init__(self) -> None:
            super().__init__(max_seq_len=512)
            self.prepared: List[Tuple[int, ...]] = []
            self.seen_decode_bts: List[Tuple[Tuple[int, ...], ...]] = []

        def prepare_blocks(self, block_ids: Sequence[int]) -> None:
            self.prepared.append(tuple(int(x) for x in block_ids))

        def decode_step(self, cmd: StepCmd) -> StepResult:
            self.seen_decode_bts.append(cmd.block_tables)
            return super().decode_step(cmd)

    # Single-slot path
    ad1 = _SpyAdapter()
    eng1 = InProcessEngine(ad1, total_slots=1)
    try:
        toks = [v for k, v in eng1.generate([1, 2, 3, 4], 4, temperature=0.0) if k == "tok"]
        assert len(toks) == 4
        assert len(ad1.prepared) == 1 and len(ad1.prepared[0]) >= 1 and 0 not in ad1.prepared[0], (
            f"Single-slot engine did not call prepare_blocks! prepared={ad1.prepared}"
        )
        assert ad1.seen_decode_bts and all(bt[0][0] == ad1.prepared[0][0] for bt in ad1.seen_decode_bts)
    finally:
        eng1.close()

    # Batched multi-slot path
    ad2 = _SpyAdapter()
    eng2 = InProcessEngine(ad2, total_slots=4)
    try:
        toks2 = [v for k, v in eng2.generate([1, 2, 3, 4], 4, temperature=0.0) if k == "tok"]
        assert len(toks2) == 4
        assert len(ad2.prepared) == 1 and len(ad2.prepared[0]) >= 1 and 0 not in ad2.prepared[0], (
            f"Batched engine did not call prepare_blocks! prepared={ad2.prepared}"
        )
        assert ad2.seen_decode_bts and all(bt[0][0] == ad2.prepared[0][0] for bt in ad2.seen_decode_bts)
    finally:
        eng2.close()


if __name__ == "__main__":
    test_coalesce_block_runs()
    test_contiguous_run_preference_and_fragmented_fallback()
    test_engine_calls_prepare_blocks_and_passes_real_block_tables()
    print("ALL STEP B-1 PAGE-TABLE CPU TESTS PASSED")
