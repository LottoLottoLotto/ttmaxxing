#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Features that meet for the first time in the integration branch, checked by logits on 4 chips, without a server.

One adapter with 8 slots and every flag on. The text is this repository's documentation. Decode is fed the text that
really follows, not its own output, so every path sees the same tokens and nothing repeats. Each user's reference is the
same text alone. Equal means equal bits: logits of every step and the positions chosen by the sparse top-k.

  chunks    fused GDP + conv history: two prompts prefilled in turns, chunk by chunk, on scattered blocks. The GDP states
            of all layers after the last chunk, then the logits.
  wipe      KV wipe during someone's sparse prefill, and traced decode during prefills: user 1 is between two of its
            chunks, and later decoding between the layers of other prefills, while the blocks of the next users are wiped.
  together  fused KV append + top-k: 4 users above 2,048 tokens in 8, 4 and 2 rows, changing rows as others leave.
  drafts    deferred trace capture + coupled drafts: sampled tokens with drafts against without, then the logits of the
            next step, which show whether KV and GDP state are right.
  accuracy  sparse prefill, then decode on its KV. Reference: the prompt fed token by token, which no prefill touches.
            Fast prefill may be at most 1.5 times as far from it (mean KL) as plain prefill, plus 0.0001.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402
from ttmx.core.fast_prefill import FAST_PREFILL, enable_fast_prefill  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402

DECODE_FLAGS = {"TTMX_FUSED_KV_APPEND": "1", "TTMX_ROW_POOL": "1", "TTMX_BATCHED_MINP": "1", "TTMX_COUPLED_DRAFTS": "1", "TTMX_PACK_LANES": "1"}
GREEDY = SamplingConfig(temperature=0.0, spec_k=0)
STEPS = 48
KL_FACTOR, KL_FLOOR = 1.5, 1e-4
Picked = Optional[List[int]]
Step = Tuple[torch.Tensor, Picked]  # logits [V], positions chosen by the last DSA layer


class User:
    def __init__(self, text: List[int], prompt_len: int, blocks: Sequence[int]) -> None:
        self.text, self.n, self.blocks = text, prompt_len, tuple(blocks)
        self.prefilled = 0
        self.steps: List[Step] = []

    @property
    def prompt(self) -> List[int]:
        return self.text[: self.n]

    @property
    def pos(self) -> int:
        return self.n + len(self.steps)


class Rig:
    """The adapter, reduced to what the scenarios need."""

    def __init__(self, **kw: Any) -> None:
        import ttnn
        from ttmx.models.nemochonk.adapter import NemoChonkAdapter

        self.ttnn, self.ad = ttnn, NemoChonkAdapter(**kw)
        self.pool_blocks = int(self.ad.kv_pool_blocks)
        self.gdp_ids = [b.mixer_idx for b in self.ad.model.blocks if b.mixer_type == "M"]

    def close(self) -> None:
        self.ad.close()

    def flags(self) -> Dict[str, Any]:
        return self.ad.loaded_runtime_info()["flags"]

    def wipe(self, blocks: Sequence[int]) -> None:
        self.ad.prepare_blocks(list(blocks))

    def free(self, slot: int) -> None:
        self.ad.reset_slot(slot)

    def _host(self, t) -> List[torch.Tensor]:
        return [self.ttnn.to_torch(d) for d in self.ttnn.get_device_tensors(t)]

    def _picked(self, bufs: Dict[str, Any], row: int, pos: int) -> Picked:
        if pos < 2048:
            return None
        n = int(self._host(bufs["out_len"])[0][row, 0])
        return self._host(bufs["out_idx"])[0][row, :n].tolist()

    # one user alone, in slot 0

    def alone(self, user: User, sampling: SamplingConfig = GREEDY) -> int:
        """Prefill as the server does for a lone user; returns the first token."""
        tok, _ = self.ad.prefill_chunk(0, user.prompt, 0, user.blocks, sampling, is_final=True, use_solo_spec=True,
                                       full_prompt_ids=user.prompt)
        return int(tok)

    def alone_by_steps(self, user: User) -> None:
        """Feed the prompt token by token."""
        self.ad._release_solo_traces_only()
        self.ad._solo_active = True
        self.ad.runner.reset_states()
        self.ad.runner.set_block_table(user.blocks)
        for pos, tok in enumerate(user.prompt):
            self.ad.runner.step_m1(tok, pos)

    def alone_step(self, tok: int, pos: int) -> Step:
        self.ad.runner.capture_deferred_traces()
        _, logits = self.ad.runner.step_m1(tok, pos, return_logits=True)
        return logits.clone(), self._picked(self.ad.runner.lc1_bufs[1], 0, pos)

    def alone_turn(self, user: User, tok: int, pos: int, sampling: SamplingConfig, mode: str) -> Dict[str, Any]:
        """One decode turn of the server: a plain step or a cycle with drafts."""
        res = self.ad.decode_step(StepCmd(mode=mode, slot_ids=(0,), token_ids=(tok,), logical_pos=(pos,),
                                          block_tables=(user.blocks,), sampling=(sampling,)))
        return {"tokens": list(res.emitted_tokens[0]), "drafted": res.drafted_counts[0], "accepted": res.accepted_counts[0],
                "capture_ms": self.ad.last_recapture_ms}

    def gdp_alone(self) -> List[torch.Tensor]:
        states = self.ad.runner.states
        return [x for mi in self.gdp_ids for t in (states[mi].S, states[mi].conv_packed) for x in self._host(t)]

    # several users

    def chunk(self, slot: int, user: User, during: Optional[Callable[[], None]] = None) -> None:
        """The next prefill chunk of the user, as the server cuts it. `during` runs between its layers."""
        start = user.prefilled
        size, _ = CHUNKS.next(start, user.n)
        self.ad.prefill_chunk(
            slot, user.prompt[start : start + size], start, user.blocks, GREEDY, is_final=start + size == user.n,
            full_prompt_ids=user.prompt, block_yield_cb=(lambda live: during()) if during else None, block_yield_budget_s=0.05)
        user.prefilled = start + size

    def step(self, rows: Sequence[Optional[Tuple[int, User]]], during_prefill: bool = False) -> None:
        """One batched step; `rows` holds (slot, user) or None. Every user is fed the next token of its text."""
        r, B = self.ad._batched, len(rows)
        pos = [u.pos if (u := x and x[1]) else 0 for x in rows]
        extra: Dict[str, Any] = {}
        if during_prefill:
            tier = r.tier_for_step([x[0] if x else -1 for x in rows], pos, [list(x[1].blocks) if x else [] for x in rows])
            r.assert_yield_safe(B, tier, self.ad._yield_live_tensors, shape_key=self.ad._yield_shape_key)
            extra = dict(allow_capture=False)
        _, logits = r.step_batched(
            B, [x[0] if x else -1 for x in rows], [x[1].text[p] if x else 0 for x, p in zip(rows, pos)], pos,
            block_tables=[list(x[1].blocks) if x else [] for x in rows], return_logits=True, **extra)
        if not r.last_step_traced:
            raise RuntimeError("the step was not traced")
        for i, x in enumerate(rows):
            if x:
                x[1].steps.append((logits[i].clone(), self._picked(r.lc1_bufs[B], i, pos[i])))

    def gdp_slot(self, slot: int) -> List[torch.Tensor]:
        r = self.ad._batched
        out = []
        for mi in self.gdp_ids:
            for t in (r.gdp_S_pool[mi], r.gdp_conv_pool[mi]):
                heads = int(t.shape[1]) // r.max_slots
                out += [x[:, slot * heads : (slot + 1) * heads] for x in self._host(t)]
        return out


# --- comparisons ---

def difference(steps: Sequence[Step], wanted: Sequence[Step]) -> Dict[str, Any]:
    apart = [float((a - b).abs().max()) for (a, _), (b, _) in zip(steps, wanted)]
    other = [i for i, ((_, a), (_, b)) in enumerate(zip(steps, wanted)) if a != b]
    first = next((i for i, x in enumerate(apart) if x != 0.0), None)  # also NaN
    return {"steps": len(steps), "logits_max_abs": max(apart), "first_step_that_differs": first,
            "steps_with_other_positions": len(other), "steps_above_2048": sum(p is not None for _, p in steps),
            "equal": first is None and not other}


def kl(reference: torch.Tensor, other: torch.Tensor) -> float:
    p, q = reference.double().log_softmax(-1), other.double().log_softmax(-1)
    return float((p.exp() * (p - q)).sum())


# --- scenarios ---

class Gate:
    def __init__(self, rig: Any, text: List[int]) -> None:
        self.rig, self.text = rig, text
        self.wanted: Dict[Tuple[int, int], Tuple[List[Step], List[torch.Tensor]]] = {}

    def user(self, offset: int, n: int, blocks: Sequence[int]) -> User:
        return User(self.text[offset : offset + n + STEPS + 1], n, blocks)

    @staticmethod
    def need(n: int) -> int:
        return (n + 3 * STEPS) // 64 + 1

    def scattered(self, sizes: Sequence[int]) -> List[List[int]]:
        """Blocks for users of these prompt sizes: disjoint, in random order, from the whole pool."""
        order = (torch.randperm(self.rig.pool_blocks, generator=torch.Generator().manual_seed(1)) + 1).tolist()
        return [[order.pop() for _ in range(self.need(n))] for n in sizes]

    def adjacent(self, sizes: Sequence[int]) -> List[List[int]]:
        """Blocks as an idle server gives them: 1, 2, 3 ... in the order of arrival."""
        out, at = [], 1
        for n in sizes:
            out.append(list(range(at, at + self.need(n))))
            at += self.need(n)
        return out

    def feed_alone(self, user: User, count: int = STEPS) -> List[Step]:
        return [self.rig.alone_step(user.text[user.n + i], user.n + i) for i in range(count)]

    def reference(self, offset: int, n: int) -> Tuple[List[Step], List[torch.Tensor]]:
        """(steps, GDP states after the prompt) of the text alone, on the first blocks."""
        if (offset, n) not in self.wanted:
            user = self.user(offset, n, self.adjacent([n])[0])
            self.rig.wipe(user.blocks)
            self.rig.alone(user)
            states = self.rig.gdp_alone()
            self.wanted[offset, n] = (self.feed_alone(user), states)
            self.rig.free(0)
        return self.wanted[offset, n]

    def against_reference(self, user: User, offset: int) -> Dict[str, Any]:
        return difference(user.steps, self.reference(offset, user.n)[0])

    def chunks(self) -> Dict[str, Any]:
        places = [(0, 12_500), (20_000, 9_000)]
        wanted = [self.reference(*p) for p in places]
        users = [self.user(o, n, b) for (o, n), b in zip(places, self.scattered([n for _, n in places]))]
        for u in users:
            self.rig.wipe(u.blocks)
        while any(u.prefilled < u.n for u in users):
            for slot, u in enumerate(users, start=1):
                if u.prefilled < u.n:
                    self.rig.chunk(slot, u)
        out: Dict[str, Any] = {}
        for slot, (u, (_, states)) in enumerate(zip(users, wanted), start=1):
            got = self.rig.gdp_slot(slot)
            assert len(got) == len(states)
            out[f"{u.n} tokens, GDP states"] = {
                "compared": len(got), "equal": all(torch.equal(a, b) for a, b in zip(got, states))}
        for _ in range(STEPS):
            self.rig.step([None, (1, users[0]), (2, users[1]), None])
        for slot, (u, (offset, _)) in enumerate(zip(users, places), start=1):
            out[f"{u.n} tokens"] = self.against_reference(u, offset)
            self.rig.free(slot)
        return out

    def wipe(self) -> Dict[str, Any]:
        places = [(40_000, 5_000), (50_000, 9_000), (62_000, 4_500)]
        for p in places:
            self.reference(*p)
        users = [self.user(o, n, b) for (o, n), b in zip(places, self.adjacent([n for _, n in places]))]
        first, second, third = users
        self.rig.wipe(first.blocks)
        self.rig.chunk(0, first)
        self.rig.wipe(second.blocks)  # the first user is between two chunks; the next one scores its index keys
        self.rig.chunk(0, first)
        during = 0

        def decode_first() -> None:
            nonlocal during
            if len(first.steps) < STEPS // 2:
                self.rig.step([(0, first), None], during_prefill=True)
                during += 1

        self.rig.chunk(1, second, decode_first)
        self.rig.wipe(third.blocks)  # the second user is between two chunks now, the first one decodes
        while second.prefilled < second.n:
            self.rig.chunk(1, second, decode_first)
        while third.prefilled < third.n:
            self.rig.chunk(2, third, decode_first)
        while any(len(u.steps) < STEPS for u in users):
            self.rig.step([(s, u) if len(u.steps) < STEPS else None for s, u in enumerate(users)] + [None])
        out: Dict[str, Any] = {
            f"user {s + 1}, {u.n} tokens": self.against_reference(u, places[s][0]) for s, u in enumerate(users)}
        out["steps of user 1 during prefills"] = {"steps": during, "equal": during > 0}
        for slot in range(3):
            self.rig.free(slot)
        return out

    def together(self) -> Dict[str, Any]:
        places = [(0, 12_500), (40_000, 5_000), (20_000, 9_000), (62_000, 4_500)]
        slots, lengths = (6, 1, 3, 4), (STEPS, STEPS // 2, STEPS, STEPS // 4)
        for p in places:
            self.reference(*p)
        users = [self.user(o, n, b) for (o, n), b in zip(places, self.scattered([n for _, n in places]))]
        for slot, u in zip(slots, users):
            self.rig.wipe(u.blocks)
            while u.prefilled < u.n:
                self.rig.chunk(slot, u)
        used = set()
        while live := [(s, u) for s, u, n in zip(slots, users, lengths) if len(u.steps) < n]:
            turn = min(len(u.steps) for _, u in live)
            B = 8 if turn < STEPS // 8 else 4 if len(live) > 2 else 2
            rows: List[Any] = [None] * B
            for i, x in enumerate(live):  # another row for everyone every 5 steps
                rows[(i + turn // 5) % B] = x
            self.rig.step(rows)
            used.add(B)
        out = {f"slot {s}, {u.n} tokens": self.against_reference(u, o) for s, u, (o, _) in zip(slots, users, places)}
        out["row counts used"] = {"rows": sorted(used), "equal": used == {2, 4, 8}}
        for s in slots:
            self.rig.free(s)
        return out

    def drafts(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for offset, n in ((70_000, 3_000), (80_000, 500)):
            for seed in (1, 2):
                got: Dict[int, Tuple[List[int], List[Step]]] = {}
                info: Dict[str, Any] = {"drafted": 0, "accepted": 0}
                for spec_k in (1, 0):  # with drafts first: a cycle may end after more tokens than asked
                    user = self.user(offset, n, self.adjacent([n])[0])
                    sampling = SamplingConfig(temperature=1.0, min_p=0.005, seed=seed, spec_k=spec_k)
                    self.rig.wipe(user.blocks)
                    tokens = [self.rig.alone(user, sampling)]
                    goal = len(got[1][0]) if spec_k == 0 else STEPS + 1
                    while len(tokens) < goal:
                        turn = self.rig.alone_turn(user, tokens[-1], n + len(tokens) - 1, sampling, "spec" if spec_k else "plain")
                        tokens += turn["tokens"]
                        if spec_k:
                            info["drafted"] += turn["drafted"]
                            info["accepted"] += turn["accepted"]
                            info.setdefault("first_capture_ms", round(turn["capture_ms"], 1))
                    got[spec_k] = tokens, [self.rig.alone_step(tokens[-1], n + len(tokens) - 1)]
                    self.rig.free(0)
                after = difference(got[1][1], got[0][1])
                same = got[1][0] == got[0][0]
                out[f"{n} tokens, seed {seed}"] = {
                    **info, "tokens": len(got[1][0]), "same_tokens": same, "logits_after_max_abs": after["logits_max_abs"],
                    "equal": same and after["equal"] and info["drafted"] > 0}
        # Below 2,048 tokens the traces are there from the start, so only the long prompt has captured anything late.
        late = [r["first_capture_ms"] > 0 for name, r in out.items() if name.startswith("3000")]
        out["traces captured after the first token"] = {"long_prompts": late, "equal": all(late)}
        return out

    def accuracy(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        total = {"fast": 0.0, "plain": 0.0}
        off = {name: "0" for name in FAST_PREFILL}
        for offset, n in ((90_000, 5_000), (100_000, 4_600)):
            user = self.user(offset, n, self.adjacent([n])[0])
            steps: Dict[str, List[Step]] = {}
            for how in ("steps", "fast", "plain"):
                self.rig.wipe(user.blocks)
                if how == "steps":
                    self.rig.alone_by_steps(user)
                else:
                    with patch.dict(os.environ, off if how == "plain" else {}):
                        self.rig.alone(user)
                steps[how] = self.feed_alone(user)
                self.rig.free(0)
            row: Dict[str, Any] = {}
            for how in ("fast", "plain"):
                each = [kl(r, x) for (r, _), (x, _) in zip(steps["steps"], steps[how])]
                total[how] += sum(each) / len(each) / 2
                row[how] = {"kl_mean": sum(each) / len(each), "kl_max": max(each),
                            "same_top1": sum(int(r.argmax() == x.argmax()) for (r, _), (x, _) in zip(steps["steps"], steps[how]))}
            out[f"{n} tokens"] = row
        bar = KL_FACTOR * total["plain"] + KL_FLOOR
        out["mean KL to decode"] = {**total, "bar": bar, "equal": total["fast"] <= bar}
        return out


SCENARIOS = ("chunks", "wipe", "together", "drafts", "accuracy")


def run(rig: Any, text: List[int], names: Sequence[str], save: Callable[[Dict[str, Any]], None] = lambda res: None) -> Dict[str, Any]:
    gate, res = Gate(rig, text), {}
    for name in names:
        t0 = time.monotonic()
        rows = getattr(gate, name)()
        passed = all(r["equal"] for r in rows.values() if "equal" in r)
        res[name] = {"passed": passed, "seconds": round(time.monotonic() - t0, 1), "rows": rows}
        print(f"[pairs] {name}: {json.dumps(res[name])}", flush=True)
        save(res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument("--out", default=str(ROOT / "raw" / "integration_pairs_gate.json"))
    args = ap.parse_args()
    enable_fast_prefill()
    os.environ.update(DECODE_FLAGS)

    from ttmx.models.nemochonk.tekken_fast import FastTekkenV15
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    docs = "\n\n".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))
    text = FastTekkenV15(f"{model_dir}/tekken.json").encode_text(docs)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    rig = Rig(
        model_dir=model_dir, max_seq_len=262144, max_slots=8, precision="bfp8", warmup=True,
        stock_cache=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"),
        k1_cache=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"))
    try:
        flags = rig.flags()
        off = [k for k in ("fast_prefill", "fused_kv_append", "batched_minp", "coupled_drafts", "pack_lanes") if not flags[k]]
        if off:
            raise SystemExit(f"these flags are off: {off}")

        def save(res: Dict[str, Any]) -> None:
            path.write_text(json.dumps({"flags": flags, "scenarios": res, "all_pass": all(r["passed"] for r in res.values())}, indent=2) + "\n")

        res = run(rig, text, args.only, save)
    finally:
        rig.close()
    ok = all(r["passed"] for r in res.values())
    print(f"[pairs] all_pass={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
