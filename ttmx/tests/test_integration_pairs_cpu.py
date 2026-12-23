#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""run_integration_pairs_gate.py on a fake device: it passes on a correct one, and each scenario notices its defect."""
from __future__ import annotations

import os
import random
import sys
from typing import Any, Dict, List, Sequence
from unittest.mock import patch

import numpy as np
import torch

from ttmx.core.chunk_plan import next_prefill_chunk
from ttmx.core.fast_prefill import FAST_PREFILL
from ttmx.core.interfaces import SamplingConfig
from ttmx.tests import run_integration_pairs_gate as gate

VOCAB = 32


class FakeRig:
    """KV by physical block, one recurrent state per slot; logits depend on every token that the state and the KV hold."""

    pool_blocks = 1500

    def __init__(self) -> None:
        self.kv = np.zeros((self.pool_blocks + 1, 64), dtype=np.int64)
        self.state = [0] * 8
        self.far = [0.0] * 8  # how far the prefill moved this slot from the exact result
        self.pending = False

    def wipe(self, blocks: Sequence[int]) -> None:
        self.kv[list(blocks)] = 0

    def free(self, slot: int) -> None:
        self.state[slot] = 0

    def write(self, slot: int, user, start: int, tokens: Sequence[int]) -> None:
        for pos, tok in enumerate(tokens, start):
            self.kv[user.blocks[pos // 64], pos % 64] = tok
            self.state[slot] = (self.state[slot] * 31 + tok) % (1 << 61)

    def look(self, slot: int, blocks: Sequence[int], pos: int):
        seen = self.kv[list(blocks)].reshape(-1)[: pos + 1]
        g = torch.Generator().manual_seed(hash((self.state[slot], seen.tobytes())) & 0x7FFFFFFF)
        logits = torch.randn(VOCAB, generator=g) * 3
        logits += torch.randn(VOCAB, generator=g) * self.far[slot]
        return logits, (np.argsort(seen, kind="stable")[-8:].tolist() if pos >= 2048 else None)

    @staticmethod
    def prefill_error() -> float:
        return 0.02 if os.environ.get("TTMX_SPARSE_PREFILL") == "1" else 0.03

    def alone(self, user, sampling=gate.GREEDY) -> int:
        self.state[0], self.far[0], self.lone, self.pending = 0, self.prefill_error(), user, True
        self.write(0, user, 0, user.prompt)
        return self.draw(user, user.n - 1, sampling)

    def alone_by_steps(self, user) -> None:
        self.alone(user)
        self.far[0] = 0.0

    def draw(self, user, pos: int, sampling: SamplingConfig) -> int:
        logits, _ = self.look(0, user.blocks, pos)
        g = torch.Generator().manual_seed(sampling.seed * 100_003 + pos)
        return int(torch.multinomial(logits.softmax(-1), 1, generator=g))

    def alone_step(self, tok: int, pos: int):
        self.write(0, self.lone, pos, [tok])
        return self.look(0, self.lone.blocks, pos)

    def alone_turn(self, user, tok: int, pos: int, sampling, mode: str) -> Dict[str, Any]:
        ms, self.pending = (5.0 if self.pending and user.n > 2048 else 0.0), False
        made: List[int] = []
        for _ in range(1 + (mode == "spec" and pos % 3 > 0)):  # every third draft is rejected
            self.write(0, user, pos + len(made), [tok])
            tok = self.draw(user, pos + len(made), sampling)
            made.append(tok)
        return {"tokens": made, "drafted": int(mode == "spec"), "accepted": len(made) - 1, "capture_ms": ms}

    def gdp_alone(self) -> List[torch.Tensor]:
        return self.gdp_slot(0)

    def gdp_slot(self, slot: int) -> List[torch.Tensor]:
        return [torch.tensor([self.state[slot]])]

    def chunk(self, slot: int, user, during=None) -> None:
        start = user.prefilled
        if start == 0:
            self.state[slot], self.far[slot] = 0, self.prefill_error()
        size, _ = next_prefill_chunk(start, user.n)
        if during:
            during()
        self.write(slot, user, start, user.prompt[start : start + size])
        user.prefilled = start + size

    def step(self, rows, during_prefill: bool = False) -> None:
        for row, x in enumerate(rows):
            if x:
                slot, user = x
                pos = user.pos
                self.append(row, slot, user, pos)
                user.steps.append(self.look(slot, user.blocks, pos))

    def append(self, row: int, slot: int, user, pos: int) -> None:
        self.write(slot, user, pos, [user.text[pos]])


class WipeHitsOthers(FakeRig):
    """The old wipe: blocks p..q zero the index keys of p/2..q/2."""

    def wipe(self, blocks):
        super().wipe(blocks)
        self.kv[min(blocks) // 2 : (max(blocks) + 1) // 2] = 0


class HistoryLost(FakeRig):
    def chunk(self, slot, user, during=None):
        self.state[slot] += user.prefilled > 0
        super().chunk(slot, user, during)


class RowsMixedUp(FakeRig):
    """The append writes nothing for the last row of 8."""

    def append(self, row, slot, user, pos):
        super().append(row, slot, user, pos)
        if row == 4:
            self.kv[user.blocks[pos // 64], pos % 64] = 0


class RollbackForgotten(FakeRig):
    """A rejected draft leaves its trace in the recurrent state, but the tokens of this cycle are right."""

    def alone_turn(self, user, tok, pos, sampling, mode):
        turn = super().alone_turn(user, tok, pos, sampling, mode)
        self.state[0] += mode == "spec" and pos >= user.n + gate.STEPS - 2
        return turn


class NoLateCapture(FakeRig):
    def alone_turn(self, *a):
        return {**super().alone_turn(*a), "capture_ms": 0.0}


class CoarsePrefill(FakeRig):
    @staticmethod
    def prefill_error() -> float:
        return 0.3 if os.environ.get("TTMX_SPARSE_PREFILL") == "1" else 0.03


def failed(rig: FakeRig, *names: str) -> List[str]:
    rng = random.Random(0)
    text = [rng.randrange(1, 100_000) for _ in range(110_000)]
    with patch.dict(os.environ, FAST_PREFILL):
        res = gate.run(rig, text, names or gate.SCENARIOS)
    return [n for n, r in res.items() if not r["passed"]]


def test_a_correct_device_passes() -> None:
    assert failed(FakeRig()) == []


def test_each_defect_is_noticed() -> None:
    for rig, name in ((WipeHitsOthers, "wipe"), (HistoryLost, "chunks"), (RowsMixedUp, "together"),
                      (RollbackForgotten, "drafts"), (NoLateCapture, "drafts"), (CoarsePrefill, "accuracy")):
        assert failed(rig(), name) == [name], rig.__name__


def main() -> int:
    for test in (test_a_correct_device_passes, test_each_defect_is_noticed):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
