#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""A lone user above 2,048 tokens on a shared KV pool: every step scores all rows that hold the user's positions.

A decode tier of b rows scores the first b rows of the pool. The top-k kernel looks a position up as

    tile = block_table[position // 64] * 2 + position // 32 % 2;  if (tile >= scored tiles) tile = 0;

so a block above the tier silently got the scores of block 0. Runs the real adapter, runner and session on a fake ttnn
and applies that lookup to every step that is replayed.
"""
from __future__ import annotations

import random
import re
import sys
from types import SimpleNamespace
from typing import Callable, List, Optional, Sequence, Tuple
from unittest.mock import patch

from ttmx.tests.test_short_prompt_traces_cpu import DSA, fake_device, make_adapter

import torch

from ttmx.core.interfaces import SamplingConfig, StepCmd
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner

POOL_BLOCKS = 6334
MAX_SEQ_LEN, VERIFY_ROWS = 262144, 33024


class LoneUser:
    """A lone request on slot 0 of a multi-slot server, with a given block table."""

    def __init__(self, table: Sequence[int]) -> None:
        self.a, self.log = make_adapter()
        r = self.a.runner
        r.states[DSA] = SimpleNamespace(
            cur_len=0, k_cache_paged=SimpleNamespace(shape=(POOL_BLOCKS, 1, 64, 256)), block_size=64,
        )
        r._external_dsa_states, r._num_kv_blocks, r._pt_m1 = r.states, 4096, None
        r._sparse_buckets, r.max_seq_len = [8192, 32768, 65536, 131072], MAX_SEQ_LEN
        for vb in r.vbufs.values():
            vb.update(pt_row=0, pt_B=0, mask_pt=torch.zeros(1))
        self.a.max_seq_len = MAX_SEQ_LEN
        self.a._batched = SimpleNamespace(_trace_names={}, live_trace_names=list, drafts=None, release_all_traces=lambda: None)
        self.table = tuple(table)
        self.captures = 0
        real = self.a.sess.capture_trace

        def capture(name, cq_id=0):
            self.captures += 1
            return real(name, cq_id)

        self.a.sess.capture_trace = capture

    def prefill(self, n: int, spec_k: int) -> None:
        self.sampling = SamplingConfig(spec_k=spec_k)
        ids = [1] * n

        def prefill_chunked(model, toks, states, **kw):
            states[DSA].cur_len = n
            return torch.zeros(8), torch.zeros(1, 1, 1, 3072)

        with patch("ttmx.models.nemochonk.prefill.prefill_chunked", prefill_chunked):
            self.a.prefill_chunk(0, ids, 0, self.table, self.sampling, use_solo_spec=True, full_prompt_ids=ids)

    def step(self, pos: int) -> List[str]:
        """One decode step; returns the traces it replayed, after checking the rows each of them scores."""
        self.log.clear()
        self.a.decode_step(StepCmd(
            mode="plain" if self.sampling.spec_k == 0 else "spec", slot_ids=(0,), token_ids=(7,), logical_pos=(pos,),
            block_tables=(self.table,), sampling=(self.sampling,),
        ))
        ran = [name for name in self.log if name.startswith(("decode_m1", "verify_m"))]
        assert len(ran) == 1, self.log
        rows = int(ran[0].split("_")[1][1:])
        wrong = wrong_positions(self.table, pos + rows, scored_rows(ran[0]))
        assert not wrong, f"{ran[0]} at position {pos} takes block 0 for {len(wrong)} positions from {wrong[0]}"
        return ran


def scored_rows(trace: str) -> Optional[int]:
    """Rows of the pool a trace scores; None if it looks every position up through the block table."""
    if trace.endswith(("_short", "_short_gather")):
        return None
    tier = re.search(r"_b(\d+)$", trace)
    if tier:
        return int(tier.group(1))
    return VERIFY_ROWS if trace.startswith("verify") else POOL_BLOCKS * 64


def wrong_positions(table: Sequence[int], end: int, rows: Optional[int]) -> List[int]:
    if rows is None:
        return []
    return [p for p in range(0, end, 32) if table[p // 64] * 2 + p // 32 % 2 >= rows // 32]


def contiguous(first: int, positions: int) -> List[int]:
    return list(range(first, first + positions // 64 + 2))


def test_blocks_anywhere_in_the_pool() -> None:
    rng = random.Random(3)
    for spec_k in (0, 1, 3, -1):
        for n in (2100, 3000, 8100, 9000, 33000):
            blocks = n // 64 + 4
            tables = [contiguous(first, n + 100) for first in (1, 40, 100, 128, 500, 517, 6334 - blocks)]
            tables += [rng.sample(range(1, POOL_BLOCKS), blocks) for _ in range(3)]
            tables += [contiguous(1, n + 100)[:-1] + [6000]]  # one block far up, in use only at the very end
            for table in tables:
                user = LoneUser(table)
                user.prefill(n, spec_k)
                for i in range(4):
                    user.step(n + i)


def test_an_answer_that_crosses_a_limit() -> None:
    for first in (1, 7):
        for limit in (2048, 8192, 32768, 65536, 131072):
            for spec_k in (0, 1):
                start = limit - first * 64 - 80
                if start < 100:
                    continue
                user = LoneUser(contiguous(first, limit + 200))
                user.prefill(start, spec_k)
                user.step(start)
                names, before = [], user.captures
                for pos in range(start + 1, limit + 100):
                    names += user.step(pos)
                assert len(set(names)) <= 3, set(names)
                assert user.captures - before <= 24, "the tier may be captured once per crossing, not per step"


def test_a_step_never_leaves_its_tier() -> None:
    """The runner refuses what it cannot score, whoever calls it."""
    user = LoneUser(contiguous(600, 3000))
    user.prefill(3000, 0)
    r = user.a.runner
    assert not r.can_verify(2100)
    r.sess._captured_traces["verify_m2"] = 1
    for bad, text in (
        (lambda: r.step_verify_M([1, 2], 2500, 2), "scores 33024 rows"),
        (lambda: r.step_m1(1, 64 * len(user.table)), "beyond the block table"),
    ):
        try:
            bad()
        except RuntimeError as exc:
            assert text in str(exc), exc
        else:
            raise AssertionError(f"no error: {text}")


def test_mutations() -> None:
    def by_position(self, end: int, strict: bool = True) -> int:
        return end

    def without_the_sentinel(self, end: int, strict: bool = True) -> int:
        return real(self, end, strict) - 64 if self._external_dsa_states is not None else end

    def last_block(self, end: int, strict: bool = True) -> int:
        return (self._last_block_table[min((end + 63) // 64, len(self._last_block_table)) - 1] + 1) * 64

    real = NemoChonkSpecRunner._rows_needed
    for mutant, tests in (
        (by_position, (test_blocks_anywhere_in_the_pool, test_an_answer_that_crosses_a_limit)),
        (without_the_sentinel, (test_an_answer_that_crosses_a_limit,)),
        (last_block, (test_blocks_anywhere_in_the_pool,)),
    ):
        for test in tests:
            with patch.object(NemoChonkSpecRunner, "_rows_needed", mutant):
                try:
                    test()
                except AssertionError as exc:
                    assert "takes block 0" in str(exc), exc
                    continue
            raise AssertionError(f"{test.__name__} does not notice {mutant.__name__}")


def main() -> int:
    for test in (
        test_blocks_anywhere_in_the_pool, test_an_answer_that_crosses_a_limit, test_a_step_never_leaves_its_tier,
        test_mutations,
    ):
        fake_device(test)
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
