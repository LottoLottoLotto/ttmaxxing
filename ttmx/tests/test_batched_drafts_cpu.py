#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of batched drafting (`TTMX_BATCHED_MTP`): every user must get the tokens of plain decode.

The real adapter, runner bookkeeping and `BatchedDrafts` run on a stand-in device. It keeps buffers as tensors and gives
the three kinds of traces their meaning: a row's logits depend on the recurrent state it starts from, on the KV rows its
page table reaches up to its position, and on its token. The draft head checks every hidden state and token it is given,
and drafts what the model will say with a probability that the test chooses. The row copy and the KV gather also run as
real kernels on the host.
"""
from __future__ import annotations

import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: E402,F401  (installs the ttnn stub)

import ttmx.kernels.row_copy as rc  # noqa: E402
import ttmx.models.nemochonk.batched_drafts as bd  # noqa: E402
import ttmx.models.nemochonk.batched_runner as brn  # noqa: E402
from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.backend.fake import FakeModelAdapter  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402
from ttmx.core.lookup_drafter import DraftDepthPolicy  # noqa: E402
from ttmx.core.scheduler import LaneAssigner  # noqa: E402
from ttmx.kernels.d3_ops import MinPRow  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402

VOCAB, BLOCK, BUCKETS, SLOTS, TIER = 61, 64, (2, 4, 8), 8, 96
SCAN, WHOLE = 6400, 12800  # rows of the KV pool that the tiers above score: blocks below 100, all 200
TIERS = (TIER, SCAN, WHOLE)


class FakeTTNN(SimpleNamespace):
    """Buffers are torch tensors that `copy_host_to_device_tensor` overwrites."""

    def from_torch(self, t, **_):
        return t.clone()

    def copy_host_to_device_tensor(self, host, dev):
        assert host.shape == dev.shape, (host.shape, dev.shape)
        dev.copy_(host)

    def get_device_tensors(self, t):
        return [t]

    def to_torch(self, t):
        return t

    def synchronize_device(self, md):
        pass

    def __getattr__(self, name):
        return name


class Device:
    """The recurrent states, the KV pool, the draft head's pool, and what a trace does with them."""

    def __init__(self, accept: float, seed: int) -> None:
        self.states: Dict[int, int] = {}
        self.kv: Dict[Tuple[int, int], int] = {}
        self.rows: Dict[Tuple[int, int], Tuple[int, int]] = {}  # the draft head's: (hidden state, next token)
        self.hidden: List[Tuple[int, int, Tuple[int, ...]]] = [(0, -1, ())]  # number -> (state, position, tokens)
        self.accept, self.rng = accept, random.Random(seed)
        self.picks: List[Optional[torch.Tensor]] = []
        self.gaps = 0

    def logits(self, state: int, seen: Tuple[int, ...]) -> torch.Tensor:
        g = torch.Generator().manual_seed(hash((state, seen)) & 0x7FFFFFFF)
        return torch.randn((VOCAB,), generator=g) * 2

    def feed(self, state: int, token: int, pos: int, table: List[int]) -> Tuple[int, torch.Tensor, int]:
        seen = tuple(self.kv[table[p // BLOCK], p % BLOCK] for p in range(pos + 1))
        assert seen[-1] == token
        state = hash((state, token))
        self.hidden.append((state, pos, seen))
        return state, self.logits(state, seen), len(self.hidden) - 1

    def step(self, vb: Dict[str, Any], rows: int, users: int) -> None:
        """A decode graph. The rows of the KV pool are appended before any row reads them."""
        pos, table = vb["pos_B"].tolist(), vb["pt_B"].tolist()
        toks = vb["toks"][0].tolist()
        for r in range(rows):
            if pos[r] >= 0:
                assert table[r][pos[r] // BLOCK] > 0, "a row is appended to the padding block"
                self.kv[table[r][pos[r] // BLOCK], pos[r] % BLOCK] = toks[r]
        self.picks = [None] * rows
        start, end = (vb[k][0, 0, 0].tolist() for k in ("slot_ids", "slot_ids_out"))
        for first in range(0, rows, users):
            stored = {}
            for r in range(first, first + users):
                vb["h_norm"][0, 0, r] = 0
                if pos[r] < 0:
                    assert start[r] == end[r] == -1
                    continue
                state, self.picks[r], number = self.feed(self.states[start[r]], toks[r], pos[r], table[r])
                stored[end[r]] = state
                vb["h_norm"][0, 0, r] = float(number)
            self.states.update(stored)

    def draft(self, vb: Dict[str, Any], B: int) -> List[MinPRow]:
        pos, table, toks = vb["pos"].tolist(), vb["tables"].tolist(), vb["toks"][0].tolist()
        for r in range(2 * B):
            if pos[r] < 0:
                continue
            number = int(vb["h"][0, 0, r, 0])
            state, at, seen = self.hidden[number]
            assert at == pos[r], f"row {r}: the hidden state of position {at} was given for {pos[r]}"
            self.rows[table[r][at // BLOCK], at % BLOCK] = (hash(seen), toks[r])
        out = []
        for r in range(B):
            if pos[r] < 0:
                out.append(MinPRow(0, [0], [0.0], False))
                continue
            state, at, seen = self.hidden[int(vb["h"][0, 0, r, 0])]
            text = (*seen, toks[r])
            for p in range(at + 1):  # the rows of this user's text, not of whoever had the block before
                got = self.rows.get((table[r][p // BLOCK], p % BLOCK))
                self.gaps += got != (hash(text[: p + 1]), text[p + 1])
            values = self.logits(hash((state, toks[r])), text)
            if self.rng.random() > self.accept:
                values = values.roll(1)
            out.append(MinPRow(int(values.argmax()), list(range(VOCAB)), values.tolist(), False))
        return out


def make_runner(dev: Device, drafts: bool) -> Any:
    r = object.__new__(brn.NemoChonkBatchedRunner)
    zeros = lambda *shape: torch.zeros(shape, dtype=torch.int32)
    traces = {}
    vars(r).update(
        max_slots=SLOTS, _state_of=list(range(SLOTS)), batch_buckets=BUCKETS, use_minp=True, use_batched_paged_sdpa=False,
        use_lc1_sparse=True, use_fused_append=True,
        _use_shared_dsa_pool=True, _blocks_per_slot=4, rep=None, md=None, kv_tiers=TIERS, steps_by_tier=Counter(), _top_blocks={}, last_step_traced=False,
        _trace_arena=None, model=SimpleNamespace(blocks=[]), steps=[], safe=None,
        bufs={B: {"toks": zeros(1, B), "slot_ids": zeros(1, 1, 1, 32), "slot_ids_out": zeros(1, 1, 1, 32), "uses": 0,
                  "pos_list": [zeros(1) for _ in range(B)], "pos_B": zeros(B), "pt_B": zeros(B, 4), "last_pt_key": None,
                  "pt_rows": [zeros(1, 4) for _ in range(B)], "h_norm": torch.zeros(1, 1, B, 32)} for B in BUCKETS},
        _trace_names={(B, k): ("plain", B, k) for B in BUCKETS for k in TIERS}, _verify_names={}, _draft_names={},
    )

    def execute(name, blocking):
        kind, B, *tier = name
        if r.safe is not None:  # between two layers of someone's prefill
            assert name in r.safe, "a trace was replayed without the arena check for it"
        r.steps.append(name)
        if kind == "draft":
            traces["drafts"] = dev.draft(r.drafts.bufs[B], B)
            return
        rows, users = (B, B) if kind == "plain" else (2 * B, B)
        vb = r.bufs[rows]
        for at, table in zip(vb["pos_B"].tolist(), vb["pt_B"].tolist()):
            if tier[0] == TIER:
                assert at < TIER, "a position lies beyond the tier"
            else:  # the kernel would take the scores of block 0
                assert (max(table[: at // BLOCK + 1], default=0) + 1) * 64 <= tier[0], "a block lies beyond the scored rows"
        dev.step(vb, rows, users)

    r.session = SimpleNamespace(execute_trace=execute)
    r._read_picks = lambda B: [
        MinPRow(-1, [], [], False) if p is None else MinPRow(int(p.argmax()), list(range(VOCAB)), p.tolist(), False) for p in dev.picks]
    r.zero_slot_states = lambda slot: dev.states.update({slot: 0})
    if drafts:
        r._draft_names = {B: ("draft", B) for B in (2, 4)}
        r._verify_names = {(B, k): ("verify", B, k) for B in (2, 4) for k in TIERS}
        d = object.__new__(bd.BatchedDrafts)
        vars(d).update(
            runner=r, mtp=None, md=None, rep=None, sizes=(2, 4), _users={}, _prompts=set(), traces=traces,
            _inbox_h=torch.zeros(1, 1, 32, 32), _inbox=torch.zeros(1, 1, 32, 32),
            bufs={B: {"toks": zeros(1, 2 * B), "pos": zeros(2 * B), "tables": zeros(2 * B, 4), "table_key": None,
                      "h": torch.zeros(1, 1, 2 * B, 32), "picks": torch.zeros(1, 1, B, 256)} for B in (2, 4)})
        r.drafts = d
    return r


def copy_rows(src, dst, pairs):
    assert len({d for _, d in pairs}) == len(pairs)
    for s, d in pairs:
        dst[0, 0, d] = src[0, 0, s]


class Server:
    """Slots and blocks like the scheduler's. Prompts are fed token by token, as short ones are, or prefilled."""

    def __init__(self, users, accept: float, seed: int, drafts: bool) -> None:
        self.dev, self.rng = Device(accept, seed), random.Random(seed)
        ad = self.ad = object.__new__(NemoChonkAdapter)
        ad._batched, ad.runner, ad._solo_active = make_runner(self.dev, drafts), None, False
        ad._slot_state, ad._slot_prefill_states, ad._slot_extra_live = {}, {}, {}
        ad._release_dangling_solo_traces = lambda: None
        ad._lanes, ad.max_seq_len, ad._draft_policy = LaneAssigner(BUCKETS), 256, DraftDepthPolicy()
        self.users, self.live, self.out = users, {}, {}
        self.free = list(range(1, 200))
        self.rng.shuffle(self.free)
        self.drafted = self.accepted = 0

    def join(self, u: int, slot: int) -> None:
        user, r = self.users[u], self.ad._batched
        blocks = tuple(self.free.pop() for _ in range((len(user.prompt) + user.length + 1) // BLOCK + 1))
        r.zero_slot(slot)
        self.dev.states[slot] = 0
        x = self.live[slot] = SimpleNamespace(u=u, blocks=blocks, pos=0)
        self.out[u] = []
        if user.prefill:  # what `prefill_chunk` leaves behind
            text, state = user.prompt, 0
            for p, tok in enumerate(text):
                self.dev.kv[blocks[p // BLOCK], p % BLOCK] = tok
                state, logits, number = self.dev.feed(state, tok, p, list(blocks))
                if p + 1 < len(text):
                    self.dev.rows[blocks[p // BLOCK], p % BLOCK] = (hash(tuple(text[: p + 1])), text[p + 1])
            self.dev.states[slot] = state
            first = self.draw(logits, user.sampling, len(text) - 1)
            self.out[u], x.pos = [first], len(text)
            if r.drafts is not None and user.sampling.spec_k != 0 and user.followed:
                r.drafts.start(slot, len(text), torch.full((32,), float(number)), first)
            if user.length == 1:
                self.leave(slot)

    @staticmethod
    def draw(logits, sampling, at) -> int:
        if sampling.temperature <= 0:
            return int(logits.argmax())
        return brn.draw_token(("sparse", (list(range(VOCAB)), logits.tolist())), sampling, at)

    def leave(self, slot: int) -> None:
        gone = self.live.pop(slot)
        self.free = list(gone.blocks) + self.free  # reused soon, with old contents
        self.ad._batched.zero_slot(slot)

    def step(self, yielding: bool = False) -> None:
        slots = sorted(self.live)
        xs = [self.live[s] for s in slots]
        feeding = [x.pos < len(self.users[x.u].prompt) for x in xs]
        toks = [self.users[x.u].prompt[x.pos] if f else self.out[x.u][-1] for x, f in zip(xs, feeding)]
        last = [x.pos == len(self.users[x.u].prompt) - 1 for x in xs]
        room = [1 if f else self.users[x.u].length - len(self.out[x.u]) for x, f in zip(xs, feeding)]
        self.ad._yield_live_tensors, self.ad._yield_shape_key = (["chunk"], 4096) if yielding else (None, None)
        r = self.ad._batched
        r.safe = set() if yielding else None
        r.assert_traces_safe = lambda names, live, shape_key: r.safe.update(names)
        r.assert_yield_safe = lambda B, tier, live, shape_key: r.safe.add(("plain", B, tier))
        launched: List[str] = []
        res = self.ad.decode_step(StepCmd(
            on_launched=lambda: launched.append(r.steps[-1][0]),
            mode="plain_yield_traced" if yielding else "plain", slot_ids=tuple(slots), token_ids=tuple(toks),
            logical_pos=tuple(x.pos for x in xs), block_tables=tuple(x.blocks for x in xs), max_new_remaining=tuple(room),
            sampling=tuple(self.users[x.u].sampling if l or not f else SamplingConfig() for x, f, l in zip(xs, feeding, last))))
        assert launched == [r.steps[-1][0]] and launched[0] in ("plain", "verify"), (launched, r.steps[-2:])
        self.drafted += sum(res.drafted_counts)
        self.accepted += sum(res.accepted_counts)
        for s, x, got, f, n in zip(slots, xs, res.emitted_tokens, feeding, room):
            assert 1 <= len(got) <= min(2, n)
            if f:
                x.pos += 1
                if x.pos < len(self.users[x.u].prompt):
                    continue
            else:
                x.pos += len(got)
            self.out[x.u] += got
            if len(self.out[x.u]) >= self.users[x.u].length:
                self.leave(s)


def make_users(n: int, rng: random.Random, prefill: Optional[bool] = None) -> List[Any]:
    return [SimpleNamespace(
        prompt=[rng.randrange(VOCAB) for _ in range(rng.randint(1, 16) if not pre else rng.randint(17, 90))],
        length=rng.randint(1, 100), prefill=pre, followed=rng.random() < 0.85,
        sampling=SamplingConfig(temperature=rng.choice((0.0, 0.8)), min_p=0.01, seed=u, spec_k=rng.choice((-1, -1, 1, 0))),
    ) for u in range(n) for pre in [rng.random() < 0.5 if prefill is None else prefill]]


def on_device(test) -> None:
    fake = FakeTTNN()

    def decode(raw, B, margin):
        return bd.current.traces["drafts"]

    real = bd.BatchedDrafts.draft

    def draft(self, *a):
        bd.current = self
        return real(self, *a)

    with patch.object(bd, "ttnn", fake), patch.object(brn, "ttnn", fake), patch.object(bd, "copy_rows", copy_rows), \
            patch.object(bd, "decode_minp_rows", decode), patch.object(bd.BatchedDrafts, "draft", draft):
        test()


def alone(users) -> List[List[int]]:
    out = []
    for u in range(len(users)):
        srv = Server(users, 0.0, 0, drafts=False)
        srv.join(u, 0)
        while srv.live:
            srv.step()
        assert srv.drafted == 0
        out.append(srv.out[u])
    return out


def serve(users, seed: int, accept: float, at_most: int) -> Tuple[Server, set]:
    srv, waiting, cancelled = Server(users, accept, seed, drafts=True), list(range(len(users))), set()
    rng = random.Random(seed)
    while waiting or srv.live:
        for slot in range(SLOTS):
            if waiting and slot not in srv.live and len(srv.live) < at_most and (not srv.live or rng.random() < 0.3):
                srv.join(waiting.pop(0), slot)
        if srv.live:
            srv.step(yielding=rng.random() < 0.3)
        if srv.live and rng.random() < 0.02:
            slot = rng.choice(sorted(srv.live))
            cancelled.add(srv.live[slot].u)
            srv.leave(slot)
    return srv, cancelled


def check_tokens(rounds: int = 6) -> None:
    kinds, tiers = set(), set()
    for seed in range(rounds):
        users = make_users(20, random.Random(seed))
        want = alone(users)
        for accept, at_most in ((0.7, 4), (1.0, 2), (0.0, 4), (0.6, 7)):
            srv, cancelled = serve(users, seed, accept, at_most)
            for u, got in srv.out.items():
                assert got == want[u][: len(got)] and (u in cancelled or len(got) == len(want[u])), (seed, accept, u)
            assert srv.drafted > 30 or at_most > 4, (srv.drafted, accept, at_most)
            rate = srv.accepted / max(1, srv.drafted)
            assert srv.drafted < 100 or (abs(rate - accept) < 0.15 if accept < 1 else rate > 0.999), (accept, rate)
            kinds |= {(n[0], n[1]) for n in srv.ad._batched.steps}
            tiers |= {n[2] for n in srv.ad._batched.steps if n[0] == "verify"}
    assert kinds == {("plain", 2), ("plain", 4), ("plain", 8), ("draft", 2), ("draft", 4), ("verify", 2), ("verify", 4)}, kinds
    assert tiers == set(TIERS), tiers


def test_every_user_gets_the_tokens_of_plain_decode() -> None:
    on_device(check_tokens)


def test_the_head_gets_every_row() -> None:
    """At most four users whose prompts it has followed: no row of its pool is missing."""
    def body() -> None:
        users = make_users(16, random.Random(3), prefill=True)
        for u in users:
            u.followed, u.sampling = True, SamplingConfig(temperature=u.sampling.temperature, seed=1)
        srv, _ = serve(users, 3, 0.6, 4)
        plain = sum(n[0] == "plain" for n in srv.ad._batched.steps)
        assert srv.dev.gaps == 0 and srv.drafted > 200, (srv.dev.gaps, srv.drafted)
        assert plain < 0.1 * len(srv.ad._batched.steps), "plain steps only where nobody has room for two tokens"
    on_device(body)


def test_when_drafting_stops() -> None:
    def body() -> None:
        r = make_runner(Device(1.0, 0), True)
        d = r.drafts
        d.commit(3, 0, 2, [0], [7])
        assert d.ready(3, 1, 7) and not d.ready(3, 1, 8) and not d.ready(3, 2, 7) and not d.ready(4, 1, 7)
        r.bufs[2]["uses"] += 1  # another step has overwritten the hidden state
        assert not d.ready(3, 1, 7)
        for p in range(1, bd.MAX_GAPS + 2):
            d.commit(3, p, 2, [0], [7])
            assert d.ready(3, p + 1, 7) == (p <= bd.MAX_GAPS), p
        d.commit(5, 40, 2, [0], [7])  # a prompt the head did not follow
        assert not d.ready(5, 41, 7)
        d.start(5, 40, torch.zeros(32), 9)
        assert d.ready(5, 40, 9)
        d.forget(5)
        assert not d.ready(5, 40, 9)
    on_device(body)


def test_a_lone_user_joins_the_batch() -> None:
    """Its rows and hidden state move over in its first batched step, also if that step is too large for drafts."""
    def body() -> None:
        for others in (1, 6):
            users = make_users(others + 1, random.Random(8), prefill=True)
            for u in users:
                u.followed, u.length, u.sampling = False, 60, SamplingConfig(temperature=0.0)
            srv = Server(users, 1.0, 0, drafts=True)
            for u in range(others + 1):
                srv.join(u, u)
            x, d = srv.live[0], srv.ad._batched.drafts
            number = next(i for i, (_, _, seen) in enumerate(srv.dev.hidden) if seen == tuple(users[0].prompt))
            srv.ad._solo_h, moved = torch.full((32,), float(number)), []
            d.take_over = lambda blocks, end: moved.append((blocks, end))
            srv.step()
            assert moved == [(x.blocks, len(users[0].prompt))] and srv.ad._solo_h is None
            assert d._users[0].states and (srv.drafted == 1) == (others == 1)
            srv.step()
            assert len(moved) == 1 and srv.drafted == (2 if others == 1 else 0)
    on_device(body)


# --- the server ---

class TwoTokens(FakeModelAdapter):
    """A model whose batched steps give a user one or two tokens."""

    batches_draft = True

    def __init__(self) -> None:
        super().__init__(max_seq_len=2048)
        self.rng, self.pairs = random.Random(0), 0

    def decode_step(self, cmd: StepCmd):
        first = super().decode_step(cmd)
        out = []
        for i, (slot, (token,)) in enumerate(zip(cmd.slot_ids, first.emitted_tokens)):
            if cmd.max_new_remaining[i] > 1 and cmd.sampling[i].spec_k != 0 and self.rng.random() < 0.6:
                more = super().decode_step(StepCmd(
                    mode="plain", slot_ids=(slot,), token_ids=(token,), logical_pos=(cmd.logical_pos[i] + 1,),
                    block_tables=(cmd.block_tables[i],), sampling=(cmd.sampling[i],)))
                self.pairs += 1
                out.append((token, *more.emitted_tokens[0]))
            else:
                out.append((token,))
        first.emitted_tokens = tuple(out)
        return first


def test_the_server_takes_two_tokens() -> None:
    """Prompts of 2 to 16 tokens are fed row by row, where a second token would be wrong; limits hold for everybody."""
    def answers(model) -> List[Any]:
        engine, got = InProcessEngine(model, total_slots=4), {}

        def ask(u: int) -> None:
            prompt, n = [7 + u] * (2 + 9 * u % 40), 1 + 23 * u % 80
            got[u] = [v for k, v in engine.generate(prompt, n, temperature=0.8 * (u % 2), seed=u, spec_k=-1 if u % 3 else 0) if k == "tok"]
            assert len(got[u]) == n

        try:
            threads = [threading.Thread(target=ask, args=(u,)) for u in range(12)]
            [t.start() for t in threads]
            [t.join(30) for t in threads]
            assert engine._kv_pool.num_free_blocks == engine._kv_pool.num_blocks - 1
        finally:
            engine.close()
        return [got[u] for u in range(12)]

    drafting = TwoTokens()
    assert answers(drafting) == answers(FakeModelAdapter(max_seq_len=2048)) and drafting.pairs > 50


# --- kernels on the host ---

SIM = ROOT / "ttmx" / "tests" / "kernel_sim" / "dataflow_programs_sim.hpp"


def compile_kernel(tmp: Path, name: str, source: str, tensors: int, compile_args: List[int], buffers: Dict[int, int], defines: str = "") -> Path:
    body = re.sub(r"^#include .*$", "", source, flags=re.M)
    values = "".join(f"i == {i} ? {v}u : " for i, v in enumerate(compile_args)) + "0u"
    cpp = tmp / f"{name}_{abs(hash((source, tuple(compile_args), defines)))}.cpp"
    sizes = ", ".join(f"{{{i}, {b}}}" for i, b in buffers.items())
    cpp.write_text(f'''#include "{SIM}"
{defines}
constexpr uint32_t ct(int i) {{ return {values}; }}
#define get_compile_time_arg_val(i) ct(i)
{body}
int main(int argc, char** argv) {{
    sim::setup();
    for (int t = 1; t <= {tensors}; ++t) {{
        sim::tensors.emplace_back(std::atol(argv[t]));
        if (std::fread(sim::tensors.back().data(), 1, sim::tensors.back().size(), stdin) != sim::tensors.back().size()) sim::fail("short input");
    }}
    uint32_t n;
    while (std::fread(&n, 4, 1, stdin) == 1) {{
        sim::args.resize(n);
        if (std::fread(sim::args.data(), 4, n, stdin) != n) sim::fail("short args");
        sim::buffers({{{sizes}}});
        kernel_main();
        sim::check_gaps();
    }}
    for (auto& t : sim::tensors) std::fwrite(t.data(), 1, t.size(), stdout);
}}
''')
    exe = cpp.with_suffix("")
    subprocess.run([shutil.which("c++") or "c++", "-std=c++17", "-O2", "-w", str(cpp), "-o", str(exe)], check=True)
    return exe


def run_kernel(exe: Path, tensors: List[torch.Tensor], calls: List[List[int]]) -> List[torch.Tensor]:
    raw = [t.contiguous().view(torch.uint8).reshape(-1) for t in tensors]
    stdin = b"".join(t.numpy().tobytes() for t in raw)
    for args in calls:
        stdin += torch.tensor([len(args), *args], dtype=torch.int32).numpy().tobytes()
    done = subprocess.run([str(exe), *(str(len(t)) for t in raw)], input=stdin, capture_output=True, timeout=600)
    assert done.returncode == 0, done.stderr.decode()
    out, at = [], 0
    for t, r in zip(tensors, raw):
        out.append(torch.frombuffer(bytearray(done.stdout[at : at + len(r)]), dtype=t.dtype).reshape(t.shape))
        at += len(r)
    return out


def tiles(t: torch.Tensor) -> torch.Tensor:
    """[rows, cols] -> tiles in row-major order, faces as in tt-metal."""
    r, c = t.shape
    faces = t.reshape(r // 32, 2, 16, c // 32, 2, 16).permute(0, 3, 1, 4, 2, 5)
    return faces.reshape(-1, 1024)


def row_copy_is_right(source: str) -> bool:
    g = torch.Generator().manual_seed(0)
    src, dst = torch.randn((32, 3072), generator=g), torch.randn((32, 3072), generator=g)
    with tempfile.TemporaryDirectory() as tmp:
        exe = compile_kernel(Path(tmp), "row_copy", source, 2, [2, 2], {0: rc._L1_BYTES})
        for pairs in ([(0, 0)], [(3, 1), (0, 5), (17, 2), (31, 16)], [(i, 31 - i) for i in range(16)]):
            programs: List[Any] = []
            tt = MagicMock(float32="f32")
            tt.generic_op.side_effect = lambda tensors, program: programs.append(program)
            tt.KernelDescriptor.side_effect = lambda **k: SimpleNamespace(**k)
            tt.ProgramDescriptor.side_effect = lambda **k: SimpleNamespace(**k)
            t = lambda i: SimpleNamespace(shape=(1, 1, 32, 3072), dtype="f32", buffer_address=lambda: i)
            with patch.object(rc, "ttnn", tt):
                rc.copy_rows(t(0), t(1), pairs)
            calls = [args for _, args in programs[0].kernels[0].runtime_args]
            got = run_kernel(exe, [tiles(src), tiles(dst)], calls)[1]
            want = dst.clone()
            for s, d in pairs:
                want[d] = src[s]
            if not torch.equal(got, tiles(want)):
                return False
    return True


def test_row_copy_kernel() -> None:
    source = rc._KERNEL.read_text()
    assert row_copy_is_right(source)
    for old, new in (("(r & 16u) * 128u", "(r & 16u) * 64u"), ("first + t) + to", "t) + to"), ("6 + 2 * i", "5 + 2 * i")):
        assert source.count(old) == 1, old
        assert not row_copy_is_right(source.replace(old, new)), old


def gather_is_right(source: str, window: bool) -> bool:
    """Lanes at positions below and above the window of K rows, on scattered blocks."""
    K, blocks, stride, width = 256, 60, 16, 256
    g = torch.Generator().manual_seed(1)
    pool = torch.randn((blocks * 64, width), generator=g).to(torch.bfloat16)
    positions = [0, 40, K - 1, K, K + 1, 700, 1023]
    B = len(positions)
    tables = torch.stack([torch.randperm(blocks - 1, generator=g)[:stride] + 1 for _ in positions]).to(torch.int32)
    out = torch.full((B * K, width), 9.0, dtype=torch.bfloat16)
    mask = torch.full((B * 32, K), 5.0)
    pad = lambda t: torch.nn.functional.pad(t, (0, -t.shape[-1] % 16))
    compile_args = [K, blocks, stride, *[1] * 8, 1, B, int(window)]
    T = width // 32
    tensors = [tiles(pool), tiles(pool), torch.zeros(16, dtype=torch.int32), pad(torch.tensor([positions], dtype=torch.int32)),
               pad(tables), tiles(out), tiles(out), tiles(mask)]
    calls = [[0, 1, 2, 3, 4, 5, 6, 7, 0, B * K // 32, K // 32]]
    with tempfile.TemporaryDirectory() as tmp:
        for core, buffers, which in (("COMPILE_FOR_BRISC", {0: 16384, 2: 4096, 3: K * 4, 4: 64, 5: 64, 6: 2048}, 5),
                                     ("COMPILE_FOR_NCRISC", {1: 16384, 7: K * 4, 8: 64, 9: 64, 10: 2048}, 6)):
            exe = compile_kernel(Path(tmp), "gather", source, 8, compile_args, buffers, f"#define {core}")
            got = run_kernel(exe, tensors, calls)
            for lane, p in enumerate(positions):
                n = p + 1
                first = (n - K + 63) // 64 * 64 if window and n > K else 0
                count = min(n - first, K)
                rows = [int(tables[lane, q // 64]) * 64 + q % 64 for q in range(first, first + count)]
                have = got[which][lane * K // 32 * T : (lane + 1) * K // 32 * T]
                want = tiles(torch.nn.functional.pad(pool[rows].float(), (0, 0, 0, -count % 32)).to(torch.bfloat16))
                full = count // 32 * T  # beyond the last row of a tile lies what the pool holds there
                if not torch.equal(have[:full], want[:full]):
                    return False
                if core == "COMPILE_FOR_BRISC":
                    line = got[7][lane * K // 32 : (lane + 1) * K // 32]
                    open_rows = torch.cat([line[:, :16], line[:, 256:272]], dim=1).reshape(-1) == 0
                    if not torch.equal(open_rows, torch.arange(K) < count):
                        return False
    return True


def test_gather_kernel() -> None:
    source = (ROOT / "ttmx" / "kernels" / "src" / "nemochonk_sparse_kv_gather.cpp").read_text()
    for window in (False, True):
        assert gather_is_right(source, window), window
    for old, new in (("(first_row + j0) >> 6", "j0 >> 6"), ("+ 63u) & ~63u) : 0u", ") & ~63u) : 0u")):
        assert source.count(old) == 1, old
        try:
            assert gather_is_right(source.replace(old, new), True)
        except AssertionError:
            continue
        raise AssertionError(f"not noticed: {old} -> {new}")


def test_mutations() -> None:
    real_step, real_commit, real_copy = brn.NemoChonkBatchedRunner.step_drafts, bd.BatchedDrafts.commit, copy_rows

    def keeps_the_state_after_the_draft(self, users, rows, **kw):
        out = real_step(self, users, rows, **kw)
        for (lane, slot, *_), (tokens, n) in zip(rows, out):
            if n:
                self._state_of[slot] = slot + self.max_slots
        return out

    def forgets_accepted_rows(self, slot, pos, bucket, rows, tokens):
        real_commit(self, slot, pos, bucket, rows, tokens)
        if slot in self._users:
            self._users[slot].states = self._users[slot].states[-1:]

    def swaps_rows(src, dst, pairs):
        real_copy(src, dst, [(s, pairs[i - 1][1]) for i, (s, _) in enumerate(pairs)])

    for name, target, attr, new, test in (
        ("a wrong draft stays in the state", brn.NemoChonkBatchedRunner, "step_drafts", keeps_the_state_after_the_draft, None),
        ("the row of an accepted token is not written", bd.BatchedDrafts, "commit", forgets_accepted_rows, test_the_head_gets_every_row),
        ("hidden states go to the wrong rows", sys.modules[__name__], "copy_rows", swaps_rows, None),
        ("the draft's position does not count", brn.NemoChonkBatchedRunner, "_draft_tier",
         lambda self, rows: self.tier_for_step([r[1] for r in rows], [r[3] for r in rows], [r[4] for r in rows]), None),
        ("the draft's tier follows the positions", brn.NemoChonkBatchedRunner, "_draft_tier",
         lambda self, rows: TIER if max(r[3] + 1 for r in rows) < TIER else SCAN, None),
    ):
        with patch.object(target, attr, new):
            try:
                (test or (lambda: on_device(lambda: check_tokens(2))))()
            except (AssertionError, KeyError, IndexError):
                continue
        raise AssertionError(f"not noticed: {name}")


def main() -> int:
    for test in (test_every_user_gets_the_tokens_of_plain_decode, test_the_head_gets_every_row, test_when_drafting_stops, test_a_lone_user_joins_the_batch,
                 test_the_server_takes_two_tokens, test_row_copy_kernel, test_gather_kernel, test_mutations):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
