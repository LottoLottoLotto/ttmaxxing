#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU test for lane packing in batched decode (`TTMX_PACK_LANES`).

Users join, leave and are cancelled at random while the real adapter runs prefill and decode steps on a stand-in
runner. Its next-token logits depend on everything a user owns: the recurrent state of the slot, the KV blocks of the
page table, position and token. Every user must get the tokens it gets alone, in whichever row it runs, and no step may
use a larger bucket than the number of users needs.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import MagicMock

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if "ttnn" not in sys.modules:
    sys.modules["ttnn"] = MagicMock()
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn

from ttmx.blocks import spec_sample as sampling  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402
from ttmx.core.scheduler import LaneAssigner, select_batch_bucket  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402

VOCAB, BLOCK, BUCKETS = 97, 64, (2, 4, 8)


class Runner:
    """`step_batched` with per-slot state and block-indexed KV memory, as on the device."""

    batch_buckets, use_minp, drafts = BUCKETS, False, None

    def __init__(self) -> None:
        self.state = [0] * 8
        self.kv: Dict[tuple, int] = {}
        self.steps: List[tuple] = []  # (bucket, slot of every row)
        self.checked = None  # (bucket, tier) of the last arena check
        self.yields = {"traced": 0, "untraced": 0}

    def ensure_trace(self, B):
        return 0.0

    def zero_slot(self, slot):
        self.state[slot] = 0

    @property
    def _trace_names(self):
        return {}

    def tier_for_step(self, slots, positions, block_tables):
        assert len(slots) == len(positions) == len(block_tables)
        return 32 if max(p for s, p in zip(slots, positions) if s >= 0) < 32 else 128

    def has_live_trace(self, B, tier):
        return (B, tier) != (4, 128)  # one trace is missing, so that both kinds of yield step occur

    def assert_yield_safe(self, B, tier, live, shape_key):
        assert live == ["chunk"] and shape_key == 4096
        self.checked = (B, tier)

    def step_batched(self, B, slots, tokens, positions, *, block_tables, return_logits=False, skip_trace=False,
                     allow_capture=True, on_launched=None):
        if not allow_capture:  # a step between two layers of someone's prefill
            tier = self.tier_for_step(slots, positions, block_tables)
            assert skip_trace or self.checked == (B, tier), "a trace was replayed without the arena check for it"
            self.yields["untraced" if skip_trace else "traced"] += 1
            self.checked = None
        assert len(slots) == len(tokens) == len(positions) == len(block_tables) == B
        used = [s for s in slots if s >= 0]
        assert len(set(used)) == len(used), "a slot is in two rows"
        self.steps.append((B, tuple(slots)))
        logits = torch.zeros((B, VOCAB))
        for row, (slot, tok, pos, blocks) in enumerate(zip(slots, tokens, positions, block_tables)):
            if slot < 0:
                assert not blocks, "an unused row has a page table"
                continue
            self.state[slot] = hash((self.state[slot], tok))
            self.kv[blocks[pos // BLOCK], pos % BLOCK] = tok
            seen = tuple(self.kv[blocks[p // BLOCK], p % BLOCK] for p in range(pos + 1))
            g = torch.Generator().manual_seed(hash((self.state[slot], seen, pos)) & 0x7FFFFFFF)
            logits[row] = torch.randn((VOCAB,), generator=g) * 2
        self.last_step_traced = True
        return logits.argmax(-1).tolist(), logits if return_logits else None


def make_adapter(pack: bool) -> NemoChonkAdapter:
    ad = object.__new__(NemoChonkAdapter)
    ad._batched, ad.runner, ad._solo_active = Runner(), None, False
    ad._slot_state, ad._slot_prefill_states, ad._slot_extra_live = {}, {}, {}
    ad._release_dangling_solo_traces = lambda: None
    if pack:
        ad._lanes = LaneAssigner(BUCKETS)
    return ad


def make_users(n: int, rng: random.Random):
    return [SimpleNamespace(
        prompt=[rng.randrange(VOCAB) for _ in range(rng.randint(1, 14))],
        length=rng.randint(3, 90),
        sampling=SamplingConfig(temperature=rng.choice((0.0, 0.8)), min_p=0.01, seed=u),
    ) for u in range(n)]


class Server:
    """Slots and blocks like the scheduler's: the lowest free slot, fresh non-contiguous blocks."""

    def __init__(self, ad: NemoChonkAdapter, users, rng: random.Random) -> None:
        self.ad, self.users, self.rng = ad, users, rng
        self.live: Dict[int, SimpleNamespace] = {}
        self.out: Dict[int, List[int]] = {}
        self.free_blocks = list(range(1, 400))
        rng.shuffle(self.free_blocks)

    def join(self, u: int, slot: int) -> None:
        user = self.users[u]
        blocks = tuple(self.free_blocks.pop() for _ in range((len(user.prompt) + user.length) // BLOCK + 1))
        first, _ = self.ad.prefill_chunk(
            slot=slot, token_ids=user.prompt, start_pos=0, block_table=blocks, sampling=user.sampling, is_final=True,
            full_prompt_ids=user.prompt)
        self.out[u] = [first]
        self.live[slot] = SimpleNamespace(u=u, blocks=blocks, pos=len(user.prompt))

    def leave(self, slot: int) -> None:
        gone = self.live.pop(slot)
        self.free_blocks = list(gone.blocks) + self.free_blocks  # reused soon, with old contents
        self.ad.reset_slot(slot)

    def step(self) -> None:
        slots = sorted(self.live)
        users = [self.live[s] for s in slots]
        in_prefill = self.rng.random() < 0.3
        self.ad._yield_live_tensors, self.ad._yield_shape_key = (["chunk"], 4096) if in_prefill else (None, None)
        res = self.ad.decode_step(StepCmd(
            mode="plain_yield_traced" if in_prefill else "plain", slot_ids=tuple(slots), token_ids=tuple(self.out[x.u][-1] for x in users),
            logical_pos=tuple(x.pos for x in users), block_tables=tuple(x.blocks for x in users),
            sampling=tuple(self.users[x.u].sampling for x in users)))
        assert res.slot_ids == tuple(slots)
        for s, x, toks in zip(slots, users, res.emitted_tokens):
            self.out[x.u] += toks
            x.pos += 1
            if len(self.out[x.u]) > self.users[x.u].length:
                self.leave(s)


def alone(user) -> List[int]:
    srv = Server(make_adapter(pack=False), [user], random.Random(0))
    srv.join(0, 0)
    while srv.live:
        srv.step()
    return srv.out[0]


def serve(users, seed: int, pack: bool):
    """Random joins and cancels; returns (tokens per user, cancelled users, runner)."""
    rng = random.Random(seed)
    ad = make_adapter(pack)
    srv, waiting, cancelled = Server(ad, users, rng), list(range(len(users))), set()
    while waiting or srv.live:
        for slot in range(8):
            if waiting and slot not in srv.live and (not srv.live or rng.random() < 0.2):
                srv.join(waiting.pop(0), slot)
        n = len(ad._batched.steps)
        active = len(srv.live)
        srv.step()
        if pack:
            assert ad._batched.steps[n][0] == select_batch_bucket(max(2, active), BUCKETS)
        if srv.live and rng.random() < 0.03:
            slot = rng.choice(sorted(srv.live))
            cancelled.add(srv.live[slot].u)
            srv.leave(slot)
    return srv.out, cancelled, ad._batched


def test_every_user_gets_the_tokens_it_gets_alone():
    """Also in steps taken during another user's prefill, traced or not, whatever rows the users have."""
    moved = shrunk = 0
    yields = {"traced": 0, "untraced": 0}
    for seed in range(12):
        users = make_users(24, random.Random(seed))
        want = [alone(u) for u in users]
        cost = {}
        for pack in (False, True):
            out, cancelled, runner = serve(users, seed, pack)
            assert sorted(out) == list(range(len(users)))
            for u, tokens in out.items():
                assert tokens == want[u][: len(tokens)] and (u in cancelled or len(tokens) == len(want[u])), (seed, pack, u)
            cost[pack] = sum(B for B, _ in runner.steps)
            if pack:
                yields = {k: n + runner.yields[k] for k, n in yields.items()}
                rows = [{s: r for r, s in enumerate(slots) if s >= 0} for _, slots in runner.steps]
                moved += sum(a[s] != b[s] for a, b in zip(rows, rows[1:]) for s in a.keys() & b.keys())
        assert cost[True] < cost[False]
        shrunk += cost[False] - cost[True]
    assert min(yields.values()) > 20, yields
    assert moved > 20 and shrunk > 0, "the schedules never moved anyone"
    print(f"PASS test_every_user_gets_the_tokens_it_gets_alone ({moved} moves)")


def test_lanes_are_stable():
    lanes = LaneAssigner(BUCKETS)
    assert lanes.assign([0, 1, 2, 3, 4]) == (8, [0, 1, 2, 3, 4])
    assert lanes.assign([1, 3, 4]) == (4, [1, 3, 0]), "only the row outside the bucket may move"
    assert lanes.assign([1, 3, 4, 6]) == (4, [1, 3, 0, 2])
    assert lanes.assign([1, 6]) == (2, [1, 0])
    assert lanes.assign([6]) == (2, [0])
    for bad in ([1, 1], list(range(9))):
        try:
            lanes.assign(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")
    print("PASS test_lanes_are_stable")


def test_draws_do_not_depend_on_the_row():
    """The same request in every row of a step draws the same token."""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn((1, VOCAB), generator=g).expand(8, -1)
    ad = make_adapter(pack=True)
    sc = SamplingConfig(temperature=1.0, min_p=0.005, seed=9)
    probs = sampling.filter_logits_to_probs(logits[0], temperature=1.0, top_p=1.0, min_p=0.005)
    want = sampling.sample_position_keyed(probs, seed=9, abs_pos=33)
    assert {ad._pick_token(row, 0, logits, sc, 33) for row in range(8)} == {want}
    print("PASS test_draws_do_not_depend_on_the_row")


if __name__ == "__main__":
    test_every_user_gets_the_tokens_it_gets_alone()
    test_lanes_are_stable()
    test_draws_do_not_depend_on_the_row()
    print("ALL PASSED")
