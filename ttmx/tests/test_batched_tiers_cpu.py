#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Batched steps above 2,048 tokens score the first 32K or 128K rows of the KV pool, or all of it.

Every step must be replayed with a graph that sees each row in use, since the top-k kernel silently takes the scores of
block 0 for a block beyond the scored rows. And the kernel must pick the same positions whatever the tier is.
"""
from __future__ import annotations

import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple
from unittest.mock import MagicMock, patch

from ttmx.tests import test_dsa_topk_cpu as topk_test  # first: it installs a ttnn stub

import numpy as np
import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn

from ttmx.core.interfaces import StepCmd
from ttmx.models.nemochonk import adapter as adapter_module
from ttmx.models.nemochonk.adapter import NemoChonkAdapter
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner

POOL, CTX = 6491, 262144
TIERS = (2048, 32768, 131072, CTX)


class Replayed(Exception):
    pass


def make_runner(pool: int = POOL, tiers: Sequence[int] = TIERS) -> NemoChonkBatchedRunner:
    r = object.__new__(NemoChonkBatchedRunner)
    vars(r).update(
        kv_tiers=tuple(tiers), steps_by_tier=Counter(), _top_blocks={}, _total_pool_blocks=pool + 1,
        _state_of=list(range(8)), _write_inputs=lambda *a: None, _trace_arena=None, use_lc1_sparse=True,
        _trace_names={(B, k): (B, k) for B in (2, 4, 8) for k in tiers}, use_minp=False, session=MagicMock(),
        bufs={B: {"uses": 0} for B in (2, 4, 8)})
    r.read_logits = MagicMock(side_effect=lambda B: torch.zeros(B, 4))
    return r


def not_scored(tier: int, slots: Sequence[int], positions: Sequence[int], tables: Sequence[Sequence[int]]) -> List[Tuple[int, int]]:
    """(slot, position) whose scores the kernel would take from block 0. Up to 2,048 tokens it uses no scores."""
    if tier == 2048:
        return [(s, p) for s, p in zip(slots, positions) if s >= 0 and p >= 2048]
    rows = (POOL + 1) * 64 if tier == CTX else tier
    return [(s, 64 * i) for s, p, t in zip(slots, positions, tables) if s >= 0 for i in range(p // 64 + 1) if (t[i] + 1) * 64 > rows]


def replay(r: NemoChonkBatchedRunner, slots: List[int], positions: List[int], tables: List[Tuple[int, ...]]) -> int:
    r.session.execute_trace.reset_mock()
    r.step_batched(len(slots), slots, [7] * len(slots), positions, block_tables=tables, return_logits=True)
    (B, tier), = r.session.execute_trace.call_args.args
    assert B == len(slots)
    return tier


def test_every_step_sees_its_rows() -> None:
    rng = random.Random(0)
    r, seen = make_runner(), Counter()
    for _ in range(400):
        B = rng.choice((2, 4, 8))
        limit = rng.choice((511, 512, 2047, 2048, POOL))  # 511 is the last block of the 32K tier, 2,047 of the 128K one
        slots = [s if rng.random() < 0.8 else -1 for s in rng.sample(range(8), B)]
        free = rng.sample(range(1, limit + 1), limit)
        tables, positions = [], []
        for s in slots:
            table = tuple(sorted(free.pop() for _ in range(rng.randint(1, 50)))) if s >= 0 else ()
            if s >= 0 and rng.random() < 0.3:
                table = (*table, POOL)  # not reached yet, or only now
            tables.append(table)
            positions.append(rng.randrange(64 * len(table)) if s >= 0 else 0)
        for step in range(3):
            tier = replay(r, slots, positions, tables)
            seen[tier] += 1
            assert not not_scored(tier, slots, positions, tables), (tier, slots, positions)
            smaller = [t for t in TIERS if t < tier]
            assert all(not_scored(t, slots, positions, tables) for t in smaller), f"{tier} is larger than needed"
            positions = [min(p + 30, 64 * len(t) - 1) if t else 0 for p, t in zip(positions, tables)]
    assert set(seen) == set(TIERS) and min(seen.values()) > 20, seen
    assert r.steps_by_tier == seen


def test_a_block_above_the_limit_counts_from_its_first_step() -> None:
    for first, tier, following in ((512 - 40, 32768, 131072), (2048 - 40, 131072, CTX)):
        r = make_runner()
        long, short = tuple(range(first, first + 60)), tuple(range(1, 10))
        for p in range(40 * 64 - 5, 40 * 64 + 5):
            assert replay(r, [3, 1], [p, 100], [long, short]) == (tier if p < 40 * 64 else following), p
        # the user leaves, and another one takes its slot on low blocks
        assert replay(r, [3, 1], [2500, 101], [tuple(range(20, 70)), short]) == 32768
        assert replay(r, [-1, 1], [0, 102], [(), short]) == 2048


def test_the_tiers_of_a_pool() -> None:
    def tiers(pool: int, ctx: int) -> Tuple[int, ...]:
        """The lines of the constructor that set `kv_tiers`."""
        class Done(Exception):
            pass

        seen: List[Tuple[int, ...]] = []

        def arena(self: NemoChonkBatchedRunner) -> None:
            seen.append(self.kv_tiers)
            raise Done

        model = MagicMock()
        layers = {0: SimpleNamespace(H=6, Dk=128, Dv=64), 1: SimpleNamespace(head_dim=256, idx_head_dim=128)}
        model.blocks = [SimpleNamespace(mixer_type="M", mixer_idx=0), SimpleNamespace(mixer_type="*", mixer_idx=1)]
        model.mixers = layers
        with patch.object(NemoChonkBatchedRunner, "_trace_arena_shape", arena):
            try:
                NemoChonkBatchedRunner(model, MagicMock(), slot_ctx_len=ctx, pool_blocks=pool)
            except Done:
                return seen[0]
        raise AssertionError("the arena was not sized")

    assert tiers(POOL, CTX) == TIERS
    assert tiers(4100, 262144) == TIERS and tiers(2047, 131072) == (2048, 32768, 131072)
    assert tiers(4096, 32768) == (2048, 32768)  # there, 32,768 stands for the whole pool
    with patch.dict("os.environ", TTMX_SCAN_TIERS="0"):
        assert tiers(POOL, CTX) == (2048, CTX)
    assert tiers(511, 32000) == (2048, 32000) and tiers(300, 2048) == (2048,)


def test_the_graph_scores_the_rows_of_its_tier() -> None:
    limits: Dict[int, object] = {}
    r = make_runner()
    attention = MagicMock()
    attention.forward_sparse_decode_inplace.side_effect = lambda *a, kv_len_limit, **k: limits.update({tier: kv_len_limit}) or MagicMock()
    r.model = MagicMock(blocks=[SimpleNamespace(mixer_idx=5, mixer_type="*", ffn_type=None, ffn_idx=None)], mixers={5: attention})
    r.use_batched_paged_sdpa, r.use_fused_append, r.fast_kv_len = False, True, 2048
    r.md, r.d2_k, r.lc1_bufs, r.dsa_k_pool = None, MagicMock(), MagicMock(), {5: None}
    r.dsa_v_pool, r.dsa_idx_k_pool, r.bufs = {5: None}, {5: None}, {2: MagicMock()}
    with patch("ttmx.models.nemochonk.batched_runner.all_gather_tp", MagicMock()):
        for tier in TIERS:
            r._run_batched_graph(2, tier)
    assert limits == {2048: 2048, 32768: 32768, 131072: 131072, CTX: None}, limits


def test_between_the_layers_of_a_prefill() -> None:
    """The arena check there is for one trace, and the step must replay exactly that one."""
    r = make_runner()
    r.batch_buckets = (2, 4, 8)
    checked: List[Tuple[int, int]] = []
    r.assert_yield_safe = lambda B, tier, live, shape_key: checked.append((B, tier))
    a = object.__new__(NemoChonkAdapter)
    vars(a).update(_batched=r, runner=None, _solo_active=False, _lanes=None, _yield_live_tensors=["chunk"], _yield_shape_key=4096)
    a._release_dangling_solo_traces = lambda: None
    a._logits_request = lambda rows: {"return_logits": True}
    for first in (30, 480, 2020, 5000):
        a.decode_step(StepCmd(mode="plain_yield_traced", slot_ids=(1, 0), token_ids=(5, 6), logical_pos=(2600, 9),
                              block_tables=(tuple(range(first, first + 45)), (7000 % POOL,))))
        assert r.session.execute_trace.call_args.args[0] == checked[-1] and a.last_step_traced
    assert [tier for _, tier in checked] == [32768, 131072, CTX, CTX]


def test_the_kernel_picks_the_same_positions_in_every_tier() -> None:
    """The simulated kernels with the scores of the first rows only, as the tiers give them, against those of the whole pool."""
    pool, limit, B = 3000, 512, 4
    rng = np.random.default_rng(0)
    cases = topk_test.score_cases(9000)
    with tempfile.TemporaryDirectory() as tmp:
        whole = topk_test.Pipeline(Path(tmp), B, pool)
        real, seen = topk_test.scatter, {}

        def low_blocks(lanes, blocks, seed=0):
            """Every lane on blocks below the limit; the rest of the pool holds scores that nothing may use."""
            rows, table = real(lanes, limit, seed)
            seen["rows"], seen["table"] = rows, np.pad(table, ((0, 0), (0, blocks - limit)))
            return np.concatenate([rows, np.full((32, (blocks - limit) * 64), 5e9, np.float32)], axis=1), seen["table"]

        class Tier(topk_test.Pipeline):
            """The pipeline as a tier launches it: fewer score tiles, everything else sized for the pool."""

            def __init__(self) -> None:
                run = topk_test.topk.run_dsa_topk_pipeline

                def narrow(scores, *a, **k):
                    scores.shape = (1, 1, B, limit * 64)
                    return run(scores, *a, **k)

                with patch.object(topk_test.topk, "run_dsa_topk_pipeline", narrow):
                    super().__init__(Path(tmp), B, pool, {"tier": ""})

        tier = Tier()
        names = list(cases)
        for start in (0, 40000, (1 << 17) - 1):
            for i in range(0, len(names), 2):
                lanes = [cases[names[(i + b) % len(names)]][: int(rng.integers(2100, 9000))] for b in range(B)]
                with patch.object(topk_test, "scatter", low_blocks):
                    want, after = whole(lanes, [start] * B)
                with patch.object(topk_test, "scatter", lambda *a: (
                        np.concatenate([seen["rows"], np.zeros((32, (pool - limit) * 64), np.float32)], axis=1), seen["table"])):
                    got, after_tier = tier(lanes, [start] * B)
                assert all(np.array_equal(a, b) for a, b in zip(got, want)) and after == after_tier, (start, names[i])
                assert all(np.array_equal(a, topk_test.best_positions(s)) for a, s in zip(got, lanes))


def test_mutations() -> None:
    def by_position(self, slots, positions, tables):
        top = max(p for s, p in zip(slots, positions) if s >= 0) if any(s >= 0 for s in slots) else 0
        return next((k for k in self.kv_tiers if top < k), self.kv_tiers[-1])

    def last_block(self, slot, table, last):
        return int(table[last])

    def no_sentinel(self, slot, table, last):
        return real(self, slot, table, last) - 1

    def stale(self, slot, table, last):
        known = self._top_blocks.setdefault(slot, (table, [max(table[: i + 1]) for i in range(len(table))]))
        return known[1][min(last, len(known[1]) - 1)]

    real, runner = NemoChonkBatchedRunner._top_block, NemoChonkBatchedRunner
    for name, attr, new in (("by position", "tier_for_step", by_position), ("block 0 not counted", "_top_block", no_sentinel),
                            ("table of the user before", "_top_block", stale)):
        for test in (test_every_step_sees_its_rows, test_a_block_above_the_limit_counts_from_its_first_step):
            with patch.object(runner, attr, new):
                try:
                    test()
                except AssertionError:
                    break
        else:
            raise AssertionError(f"not noticed: {name}")
    r = make_runner()
    with patch.object(runner, "_top_block", last_block):  # needs a table that is not in order
        assert replay(r, [0, 1], [2100, 5], [(5000, *range(1, 40)), (90,)]) == 32768
    assert replay(r, [0, 1], [2100, 5], [(5000, *range(1, 40)), (90,)]) == CTX


def main() -> int:
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print(f"PASS {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
