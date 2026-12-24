#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""A token drawn from the whole vocabulary: the same one as by the plain definition, without a Python loop over 262,144 tokens.

With min_p 0 every token is a candidate. The loop took 0.25 s for each such user and step, and all users of the batch waited."""
from __future__ import annotations

import math
import sys
from typing import Any, Dict, Iterator, Tuple
from unittest.mock import patch

import torch

from ttmx.blocks import spec_sample
from ttmx.blocks.spec_sample import draw_token, filter_logits_to_probs, position_keyed_gumbel
from ttmx.core.interfaces import SamplingConfig


def cases() -> Iterator[Tuple[torch.Tensor, Dict[str, Any], int]]:
    g = torch.Generator().manual_seed(3)
    for i in range(48):
        size, kind = (3000, 70, 40, 9000)[i % 4], i % 5
        logits = torch.randn(size, generator=g) * (0.0, 0.3, 3.0, 3.0, 2.0)[kind]
        if kind == 3:
            logits = (logits * 4).round() / 4  # many are equally likely
        if kind == 4:
            logits[7] = 12.0
        yield logits, dict(temperature=(0.3, 1.0, 1.3)[i % 3], min_p=(0.0, 0.0, 0.0, 0.001)[i % 4], top_p=(1.0, 0.95, 0.5, 0.999)[i // 4 % 4],
                           top_k=(0, 0, 0, 0, 0, 30)[i % 6]), i


def by_definition(logits: torch.Tensor, c: Dict[str, Any], seed: int, pos: int) -> int:
    probs = filter_logits_to_probs(logits, **c).tolist()
    scores = [math.log(p) + position_keyed_gumbel(seed, pos, t) if p > 0 else -math.inf for t, p in enumerate(probs)]
    return scores.index(max(scores))


def sorted_in_full(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    probs = torch.softmax(logits / temperature, -1)
    values, at = torch.sort(probs, descending=True, stable=True)
    values[(torch.cumsum(values, -1) - values) > top_p] = 0
    out = torch.zeros_like(probs).scatter_(-1, at, values)
    return out / out.sum()


def test_same_tokens() -> None:
    seen = set()
    for logits, c, i in cases():
        for seed, pos in ((i, 5), (2**63 + i, 40_000 + i), (-1 - i, 0)):
            got = draw_token(("dense", logits), SamplingConfig(seed=seed, **c), pos)
            assert got == by_definition(logits, c, seed, pos), (i, c, seed, pos)
            seen.add(got)
    assert len(seen) > 60, len(seen)


def test_top_p_keeps_the_same_tokens() -> None:
    g = torch.Generator().manual_seed(5)
    for scale in (0.0, 0.5, 2.0, 4.0):  # from all tokens equally likely, which needs the whole ranking, to a few
        logits = torch.randn(100_000, generator=g) * scale
        for top_p in (0.3, 0.95, 0.9999):
            for t in (logits, (logits * 2).round() / 2):
                assert torch.equal(filter_logits_to_probs(t, temperature=1.1, top_p=top_p, min_p=0.0), sorted_in_full(t, 1.1, top_p)), (scale, top_p)


def test_the_whole_vocabulary_takes_no_loop() -> None:
    logits, calls = torch.randn(262144, generator=torch.Generator().manual_seed(1)) * 3, []
    real = position_keyed_gumbel
    with patch.object(spec_sample, "position_keyed_gumbel", lambda *a: calls.append(a) or real(*a)):
        for pos in range(20):
            draw_token(("dense", logits), SamplingConfig(temperature=1.3, min_p=0.0, seed=pos), pos)
    assert 20 <= len(calls) < 60, len(calls)


def main() -> int:
    for test in (test_same_tokens, test_top_p_keeps_the_same_tokens, test_the_whole_vocabulary_takes_no_loop):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
