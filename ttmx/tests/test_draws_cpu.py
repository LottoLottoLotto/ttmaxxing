#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""A token drawn from the whole vocabulary: the same one as by the plain definition, without a Python loop over 262,144 tokens.

With min_p 0 every token is a candidate. The loop took 0.25 s for each such user and step, and all users of the batch waited."""
from __future__ import annotations

import itertools
import math
import sys
from typing import Any, Dict, Iterator, Tuple
from unittest.mock import patch

import torch

from ttmx.blocks import spec_sample
from ttmx.blocks.spec_sample import coupled_draft, draw_token, filter_logits_to_probs, position_keyed_gumbel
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


def awkward() -> Iterator[Tuple[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(9)
    noise = torch.randn(20_000, generator=g)
    yield "all equal", torch.zeros(20_000)
    yield "many ties", (noise * 4).round() / 4
    yield "one candidate", torch.full((20_000,), -math.inf).index_fill_(0, torch.tensor([777]), 1.0)
    yield "most of them impossible", noise.masked_fill(torch.rand(20_000, generator=g) < 0.9, -math.inf)
    yield "a sure model", noise.index_add(0, torch.arange(20), torch.linspace(30, 5, 20))
    yield "huge", noise * 1000
    yield "one token", torch.tensor([0.3])


def test_awkward_logits_and_settings() -> None:
    """Against a ranking of all tokens, for all filters together; and the coupled drafts, which use the same noise."""
    for name, logits in awkward():
        possible = (logits > -math.inf).nonzero().squeeze(-1)
        for i, (t, top_k, top_p, min_p) in enumerate(itertools.product((1e-4, 0.3, 1.3, 2.0), (0, 1, 40, 19_999, 1 << 31), (1.0, 0.95, 0.999999, 1e-6), (0.0, 1e-9, 0.5))):
            order = sorted(possible.tolist(), key=lambda j: (-float(logits[j]), j))[: top_k or None] if top_k else possible.tolist()
            kept = torch.zeros_like(logits, dtype=torch.bool)
            kept[torch.tensor(order)] = True
            probs = torch.softmax(torch.where(kept, logits, torch.tensor(-math.inf)) / t, -1).to(torch.float64)
            if top_p < 1.0:
                values, at = torch.sort(probs, descending=True, stable=True)
                probs = probs.masked_fill(torch.zeros_like(kept).index_put((at,), torch.cumsum(values, -1) - values > top_p), 0.0)
            probs = probs.masked_fill(probs < min_p * probs.max(), 0.0)
            c = dict(temperature=t, top_k=top_k, top_p=top_p, min_p=min_p)
            got = filter_logits_to_probs(logits, **c)
            want = (probs / probs.sum()).float()
            differ = torch.maximum(got, want)[(got > 0) != (want > 0)].sum()  # FP32 rounds the sums, which can move the cut a little
            assert differ < 3e-6 and torch.allclose(got, want, atol=1e-5), (name, c, float(differ))
            some = possible[:300]
            sampling, seen = SamplingConfig(seed=i, **c), torch.full_like(logits, -math.inf).index_copy(0, some, logits[some])
            assert coupled_draft(some.tolist(), logits[some].tolist(), sampling, i) == draw_token(("dense", seen), sampling, i), (name, c)


def test_the_whole_vocabulary_takes_no_loop() -> None:
    logits, calls = torch.randn(262144, generator=torch.Generator().manual_seed(1)) * 3, []
    real = position_keyed_gumbel
    with patch.object(spec_sample, "position_keyed_gumbel", lambda *a: calls.append(a) or real(*a)):
        for pos in range(20):
            draw_token(("dense", logits), SamplingConfig(temperature=1.3, min_p=0.0, seed=pos), pos)
    assert 20 <= len(calls) < 60, len(calls)


def main() -> int:
    for test in (test_same_tokens, test_top_p_keeps_the_same_tokens, test_awkward_logits_and_settings, test_the_whole_vocabulary_takes_no_loop):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
