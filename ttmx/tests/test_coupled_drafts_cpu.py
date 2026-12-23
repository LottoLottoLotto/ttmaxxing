#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for sampled drafts that use the target's noise (`TTMX_COUPLED_DRAFTS`).

Runs the real decode cycle and the real `step_mtp` readback on a stand-in model whose drafter is a noisy copy of the
target. The output must not depend on how drafts are made, and coupled drafts must be accepted more often.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn

import ttmx.models.nemochonk.spec_runner as spec_runner  # noqa: E402
from ttmx.blocks import spec_sample as sampling  # noqa: E402
from ttmx.blocks.spec_dispatch import execute_spec_decode_step  # noqa: E402
from ttmx.core.interfaces import SamplingConfig  # noqa: E402
from ttmx.core.lookup_drafter import DraftDepthPolicy, DraftStats, SuffixLookupDrafter  # noqa: E402

VOCAB, MARGIN, STEPS = 4096, 5.5, 400


def logits_after(history: List[int], drafter: bool) -> torch.Tensor:
    """A few plausible next tokens; the drafter sees the same ones with slightly wrong logits."""
    seed = hash(tuple(history[-3:])) & 0x7FFFFFFF
    g = torch.Generator().manual_seed(seed)
    lg = torch.full((VOCAB,), -20.0)
    ids = torch.randint(0, VOCAB, (12,), generator=g)
    lg[ids] = torch.rand((12,), generator=g) * 3.0
    if drafter:
        lg[ids] += torch.randn((12,), generator=g) * 0.4
    return lg


class Runner:
    """The device side: only what `execute_spec_decode_step` calls, with the real `step_mtp`."""

    _minp_margin, _mtp_captured_buckets, _short_kv_len = MARGIN, (), None

    def __init__(self, coupled: bool) -> None:
        self.coupled_drafts = coupled
        self.history: List[int] = []
        self._mtp_mask_pt = torch.zeros((1, 1, 1, STEPS * 4))
        self.sess = SimpleNamespace(_captured_traces={"mtp_step"}, execute_trace=lambda *a, **k: None)
        self.mtp_tok = self.mtp_pos = self.mtp_pos_f = self.rep = self._am_comp = None
        self._get_pos_h = self._get_pos_f = lambda pos: None
        self._set_mtp_h_from_m1 = self._chain_mtp_h = lambda: None
        self._set_mtp_h_from_verify = lambda M, r: None

    def step_mtp(self, token: int, mtp_pos: int, sc=None) -> int:
        if mtp_pos == len(self.history) - 1:
            self.chain = []  # the first draft of a cycle
        self.chain.append(token)
        assert mtp_pos == len(self.history) + len(self.chain) - 2
        lg = logits_after([*self.history, *self.chain], drafter=True)
        bits = lambda v: struct.unpack("<i", struct.pack("<f", v))[0]  # noqa: E731
        near = (lg >= lg.max() - MARGIN).nonzero().flatten().tolist()
        chip0 = [int(lg.argmax()), bits(lg.max().item()), len(near), 0]
        for t in near:
            chip0 += [t, bits(lg[t].item())]
        nothing = [0, bits(-50.0), 0, 0]
        self.mtp_am_out = torch.tensor([(c + [0] * 256)[:256] for c in (chip0, nothing, nothing, nothing)])
        with patch.object(spec_runner, "ttnn", MagicMock(to_torch=lambda t, mesh_composer=None: t)):
            return spec_runner.NemoChonkSpecRunner.step_mtp(self, token, mtp_pos, sc)

    def step_verify_M(self, tokens, pos, M, return_logits=False, return_minp=False):
        assert pos == len(self.history)
        rows = []
        self.snaps = []
        for t in tokens:
            self.history.append(t)
            self.snaps.append(list(self.history))
            rows.append(logits_after(self.history, drafter=False))
        lg = torch.stack(rows)
        return lg.argmax(-1).tolist(), ("dense", lg) if return_minp else (lg if return_logits else None)

    def rollback_gdp(self, row: int) -> None:
        self.history = self.snaps[row]


def generate(coupled: bool, sc: SamplingConfig, spec_k: int = 1):
    runner = Runner(coupled)
    runner.history = [1, 2, 3]
    out, tok, pos, accepted, cycles = [], 7, 3, 0, 0
    drafter, stats = SuffixLookupDrafter(), DraftStats()
    policy = DraftDepthPolicy(enable_lookup=False)
    sc = SamplingConfig(temperature=sc.temperature, min_p=sc.min_p, top_p=sc.top_p, seed=sc.seed, spec_k=spec_k)
    while len(out) < STEPS:
        toks, _, n_acc, *_ = execute_spec_decode_step(
            runner, drafter, policy, stats, cur_tok=tok, cur_pos=pos, max_seq_len=1 << 20, sampling=sc,
            cur_mtp_k=spec_k, adaptive_k=False, mtp_h_primed=True)
        out += toks
        tok, pos, accepted, cycles = toks[-1], pos + len(toks), accepted + n_acc, cycles + 1
    return out[:STEPS], accepted / (cycles * spec_k)


def plain(sc: SamplingConfig) -> List[int]:
    history, tok, out = [1, 2, 3], 7, []
    while len(out) < STEPS:
        history.append(tok)
        lg = logits_after(history, drafter=False)
        if sc.temperature <= 0.0:
            tok = int(lg.argmax())
        else:
            p = sampling.filter_logits_to_probs(lg, temperature=sc.temperature, top_p=sc.top_p, min_p=sc.min_p)
            tok = sampling.sample_position_keyed(p, seed=sc.seed, abs_pos=len(history) - 1)
        out.append(tok)
    return out


def test_output_is_the_plain_output_and_more_is_accepted():
    for spec_k in (1, 3):
        rates = {}
        for seed in (1, 2, 3):
            sc = SamplingConfig(temperature=1.0, min_p=0.005, seed=seed)
            want = plain(sc)
            for coupled in (False, True):
                got, rate = generate(coupled, sc, spec_k)
                assert got == want, (spec_k, seed, coupled)
                rates.setdefault(coupled, []).append(rate)
        old, new = (sum(rates[c]) / 3 for c in (False, True))
        assert new > old + 0.1, (spec_k, old, new)
        print(f"  K={spec_k}: accepted {old:.2f} -> {new:.2f}")
    print("PASS test_output_is_the_plain_output_and_more_is_accepted")


def test_greedy_requests_still_draft_the_argmax():
    sc = SamplingConfig(temperature=0.0)
    want = plain(sc)
    (old, old_rate), (new, new_rate) = generate(False, sc), generate(True, sc)
    assert old == new == want and old_rate == new_rate
    print("PASS test_greedy_requests_still_draft_the_argmax")


def test_draft_uses_the_noise_of_the_token_it_predicts():
    """With the target's own logits the draft must be the target's draw, at this position and not at the next one."""
    lg = logits_after([5, 6, 7], drafter=False)
    near = (lg >= lg.max() - MARGIN).nonzero().flatten()
    p = sampling.filter_logits_to_probs(lg, temperature=1.0, top_p=1.0, min_p=0.005)
    shifted = 0
    for pos in range(200):
        kw = dict(temperature=1.0, top_p=1.0, min_p=0.005, seed=3)
        draft = sampling.coupled_draft(near.tolist(), lg[near].tolist(), abs_pos=pos, **kw)
        assert draft == sampling.sample_position_keyed(p, seed=3, abs_pos=pos)
        shifted += draft != sampling.sample_position_keyed(p, seed=3, abs_pos=pos + 1)
    assert shifted > 100
    print("PASS test_draft_uses_the_noise_of_the_token_it_predicts")


if __name__ == "__main__":
    test_output_is_the_plain_output_and_more_is_accepted()
    test_greedy_requests_still_draft_the_argmax()
    test_draft_uses_the_noise_of_the_token_it_predicts()
    print("ALL PASSED")
