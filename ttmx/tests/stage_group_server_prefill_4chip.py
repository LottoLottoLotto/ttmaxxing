#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of the grouped prefill (`TTMX_GROUP_PREFILL`) in the server's adapter on 4 chips, without HTTP.

    stage_group_server_prefill_4chip.py --out raw/group_server_prefill.json

The reference is always the traced prefill of the prompt alone in the same server.

1. bits    groups of two, three (one place empty) and four, so that every length of 17 to 64 tokens is at every place: logits,
           first token, recurrent states of the slot, KV rows of the attention layers and of the draft head, what the draft
           head starts from, and three greedy tokens of the whole group. The blocks are wiped first, so the rows behind a
           prompt and the block after it must be zero.
2. garbage before a group, the blocks behind the prompts are filled with large numbers after the prefill. 80 more tokens must
           be those of a run with zeros there.
3. others  a decoding slot and one in the middle of its prompt keep their states, KV rows and next tokens when a group runs.
4. ms      a group against the same prompts one by one.
5. engine  through the server's engine, with the groups and without: the longest gap between two tokens of users who decode
           while four or eight short prompts arrive, and the time to the first and second token of eight prompts at once. All
           answers must be the same.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

os.environ["TTMX_GROUP_PREFILL"] = "1"
os.environ.setdefault("TTMX_BATCHED_MTP", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests.stage_traced_server_prefill_4chip import GREEDY, NOISE, PLAIN, Server, same  # noqa: E402  (sets the flags)

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.blocks import sampling  # noqa: E402
from ttmx.core.chunk_plan import prefill_chunks  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.core.interfaces import GroupPrompt  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402

LENGTHS = tuple(range(17, 65))
SHIFTS = (0, 13, 26, 39)  # between the lengths at the places of a group
Table = Tuple[int, ...]
Seen = Dict[str, torch.Tensor]


class Groups(Server):
    def __init__(self, adapter: NemoChonkAdapter) -> None:
        super().__init__(adapter)
        assert adapter.prefill_group == 4, "the traces of the groups are not captured"
        self.alone: Dict[int, Tuple[Seen, int, List[int]]] = {}

    def caches(self):
        yield from super().caches()
        if self.b.drafts is not None:
            yield from (("draft K", self.b.mtp_k_pool), ("draft V", self.b.mtp_v_pool))

    def state(self, slot: int, tokens: int, table: Table, lone: bool) -> Seen:
        """The draft head has no row for the last token yet, so its rows from there on do not count."""
        return {k: t[:, :, : max(0, tokens - 1 - 64 * int(k.split(" block ")[1]))] if k.startswith("draft") else t
                for k, t in super().state(slot, tokens, table, lone).items()}

    def _seen(self, run: Callable[[], Any], slots: Sequence[int]) -> Tuple[Any, List[Seen]]:
        """What `run` gives, and the logits and the start of the drafts of each slot."""
        seen: List[Seen] = [{} for _ in slots]
        rows: List[torch.Tensor] = []
        draw, drafts = sampling.draw_token, self.b.drafts

        def spy(payload, *args, **kw):
            rows.append(payload[1].float().clone())
            return draw(payload, *args, **kw)

        with patch.object(sampling, "draw_token", spy):
            if drafts is None:
                out = run()
            else:
                start = drafts.start

                def started(slot, end, last_h, token):
                    seen[list(slots).index(slot)].update(last_h=last_h.float().reshape(-1).clone(), end=torch.tensor([float(end), float(token)]))
                    start(slot, end, last_h, token)

                with patch.object(drafts, "start", started):
                    out = run()
        assert len(rows) == len(slots)
        for s, row in zip(seen, rows):
            s["logits"] = row
        return out, seen

    def one(self, slot: int, text: List[int], table: Table) -> Tuple[Seen, int]:
        self.ad.reset_slot(slot)
        self.ad.prepare_blocks(table)
        (token, info), (seen,) = self._seen(lambda: self.ad.prefill_chunk(slot, text, 0, table, NOISE, full_prompt_ids=text), [slot])
        assert info["prefill_path"] == "traced", info
        return {**seen, **self.state(slot, len(text), table, False)}, token

    def group(self, slots: Sequence[int], texts: Sequence[List[int]], tables: Sequence[Table], read: bool = True) -> Tuple[List[Seen], List[int]]:
        for slot, table in zip(slots, tables):
            self.ad.reset_slot(slot)
            self.ad.prepare_blocks(table)
        prompts = [GroupPrompt(slot, tuple(text), table, NOISE) for slot, text, table in zip(slots, texts, tables)]
        got, seen = self._seen(lambda: self.ad.prefill_together(prompts), slots)
        states = [self.state(slot, len(text), table, False) if read else {} for slot, text, table in zip(slots, texts, tables)]
        return [{**a, **b} for a, b in zip(seen, states)], [token for token, _ in got]

    def reference(self, n: int) -> Tuple[Seen, int, List[int]]:
        if n not in self.alone:
            seen, token = self.one(3, self.prompt(n), (11, 400, 7, 90))
            self.alone[n] = seen, token, [t for t, in self.steps([3], [token], [n], [(11, 400, 7, 90)])]
            self.ad.reset_slot(3)
        return self.alone[n]


def tables_of(g: int, places: int) -> List[Table]:
    """Scattered blocks, others for every group."""
    return [tuple(100 + (g * 151 + 37 * u + 601 * i) % 3000 for i in range(4)) for u in range(places)]


def slots_of(g: int, places: int) -> List[int]:
    return [(g + u * 3) % 8 for u in range(places)]


def check_bits(s: Groups, places: int, lengths: Sequence[int], save: Callable[[Any], None]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"groups": len(lengths), "different": {}}
    for g in range(len(lengths)):
        mix = [lengths[(g + shift) % len(lengths)] for shift in SHIFTS[:places]]
        want = [s.reference(n) for n in mix]
        slots, tables = slots_of(g, places), tables_of(g, places)
        got, tokens = s.group(slots, [s.prompt(n) for n in mix], tables)
        after = s.steps(slots, tokens, mix, tables)
        for u, n in enumerate(mix):
            (alone, token, steps), mine = want[u], got[u]
            assert alone.keys() == mine.keys()
            bad = [k for k in alone if not same(alone[k], mine[k])]
            bad += [f"not zero behind the prompt: {k}" for k, t in mine.items()
                    if " block " in k and not k.startswith("draft") and t[:, :, max(0, n - 64 * int(k.split(" block ")[1])):].any()]
            if bad or token != tokens[u] or steps != [row[u] for row in after]:
                out["different"][f"{n} tokens at place {u} of {mix}"] = {
                    "count": len(bad), "first": bad[:6], "tokens": [[token, *steps], [tokens[u], *(row[u] for row in after)]]}
                save(out)
        for slot in slots:
            s.ad.reset_slot(slot)
    a, b = s.reference(lengths[0])[0], s.reference(lengths[-1])[0]
    out["control_differs"] = not same(a["logits"], b["logits"])
    out["pass"] = not out["different"] and out["control_differs"]
    return out


def check_garbage(s: Groups, mixes: Sequence[Sequence[int]], new: int = 80) -> Dict[str, Any]:
    out: Dict[str, Any] = {"different": {}, "control_differs": False}
    for g, mix in enumerate(mixes):
        slots, tables, ends = slots_of(g, len(mix)), tables_of(g, len(mix)), []
        for kind in ("zeros", "garbage", "garbage in the prompt"):
            _, tokens = s.group(slots, [s.prompt(n) for n in mix], tables, read=False)
            for n, table in zip(mix, tables):
                s.fill(table, n if kind != "garbage in the prompt" else n - 1, garbage=kind != "zeros")
            steps = s.steps(slots, tokens, list(mix), tables, new, "plain", PLAIN)
            ends.append([(row, {k: v[:, :, : max(0, n + new - 64 * int(k.split(" block ")[1]))] if " block " in k else v
                                for k, v in s.state(slot, n + new, table, False).items() if not k.startswith("draft")})
                         for row, n, slot, table in zip(zip(*steps), mix, slots, tables)])
        for u, n in enumerate(mix):
            (tokens, want), (tokens2, mine), (_, control) = (end[u] for end in ends)
            bad = [k for k in want if not same(want[k], mine[k])]
            if bad or tokens != tokens2:
                out["different"][f"{n} tokens at place {u} of {list(mix)}"] = {"count": len(bad), "first": bad[:6], "tokens_equal": tokens == tokens2}
            out["control_differs"] |= any(not same(want[k], control[k]) for k in want if k.startswith("S "))
        for slot in slots:
            s.ad.reset_slot(slot)
    out["pass"] = not out["different"] and out["control_differs"]
    return out


def check_others(s: Groups, places: int) -> Dict[str, Any]:
    long, tables = s.prompt(5000), {5: (60, 61, 62), 6: tuple(range(200, 280))}
    slots, mix = [2, 0, 7, 1][:places], [43, 17, 64, 30][:places]
    ends: Dict[bool, Any] = {}
    for arrives in (False, True):
        _, token = s.one(5, s.prompt(100), tables[5])
        s.ad.reset_slot(6)
        s.ad.prepare_blocks(tables[6])
        first = None
        for start, stop, _ in prefill_chunks(0, len(long)):
            first, _ = s.ad.prefill_chunk(6, long[start:stop], start, tables[6], GREEDY, is_final=stop == len(long), full_prompt_ids=long)
            if start == 0 and arrives:
                s.group(slots, [s.prompt(n) for n in mix], [tuple(300 + 10 * u + i for i in range(4)) for u in range(places)], read=False)
        after = s.state(5, 100, tables[5], False)
        after.update({f"long {k}": v for k, v in s.state(6, 2048, tables[6], False).items()})
        ends[arrives] = (after, first, s.steps([5, 6], [token, first], [100, len(long)], [tables[5], tables[6]]))
        for slot in (*tables, *slots):
            s.ad.reset_slot(slot)
    (want, *rest), (mine, *rest2) = ends[False], ends[True]
    bad = [k for k in want if not same(want[k], mine[k])]
    return {"different": bad[:6], "count": len(bad), "tokens_equal": rest == rest2, "pass": not bad and rest == rest2}


def times(s: Groups, runs: int) -> Dict[str, Any]:
    out = {}
    for mix in ((43,) * 2, (43,) * 3, (43,) * 4, (17, 64, 30, 50)):
        ms: Dict[str, List[float]] = {"one by one": [], "together": []}
        slots, tables = slots_of(0, len(mix)), tables_of(0, len(mix))
        prompts = [GroupPrompt(slot, tuple(s.prompt(n)), table, GREEDY) for slot, n, table in zip(slots, mix, tables)]
        for _ in range(runs):
            for how in ms:
                for p in prompts:
                    s.ad.reset_slot(p.slot)
                    s.ad.prepare_blocks(p.block_table)
                ttnn.synchronize_device(s.ad.sess.mesh_device)
                t0 = time.perf_counter()
                if how == "together":
                    s.ad.prefill_together(prompts)
                else:
                    for p in prompts:
                        s.ad.prefill_chunk(p.slot, list(p.tokens), 0, p.block_table, GREEDY, full_prompt_ids=list(p.tokens))
                ms[how].append((time.perf_counter() - t0) * 1e3)
        out[str(list(mix))] = {how: round(statistics.median(x), 1) for how, x in ms.items()}
        for slot in slots:
            s.ad.reset_slot(slot)
    return out


class User(threading.Thread):
    def __init__(self, engine: InProcessEngine, text: List[int], tokens: int, **options: Any) -> None:
        super().__init__(daemon=True)
        self.engine, self.text, self.count, self.options = engine, text, tokens, {"temperature": 0.0, "prefix_reuse": False, **options}
        self.tokens: List[int] = []
        self.at: List[float] = []
        self.error: Optional[BaseException] = None
        self.leaving = False
        self.asked = time.perf_counter()
        self.start()

    def run(self) -> None:
        answer = self.engine.generate(self.text, self.count, **self.options)
        try:
            for kind, value in answer:
                if self.leaving:
                    break
                if kind == "tok":
                    self.tokens.append(value)
                    self.at.append(time.perf_counter())
        except BaseException as exc:
            self.error = exc
        finally:
            answer.close()

    def leave(self) -> None:
        self.leaving = True
        self.join(60)

    def wait_for(self, tokens: int) -> "User":
        while len(self.at) < tokens and self.is_alive():
            time.sleep(0.001)
        return self

    def done(self) -> List[int]:
        self.join(300)
        if self.is_alive() or self.error is not None:
            raise RuntimeError(f"a request of {len(self.text)} tokens failed: {self.error!r}")
        return self.tokens


def check_engine(s: Groups, engine: InProcessEngine, runs: int) -> Dict[str, Any]:
    """Prompts of 17 to 64 tokens; all users draft unless the server does not."""
    out: Dict[str, Any] = {"different": [], "with groups": {}, "one by one": {}}
    texts = [s.prompt(n) for n in (43, 20, 64, 31, 50, 17, 36, 60)]
    answers: Dict[Any, List[int]] = {}
    median = lambda xs: round(statistics.median(xs) * 1e3, 1)

    def check(key: Any, tokens: List[int]) -> None:
        if answers.setdefault(key, tokens) != tokens:
            out["different"].append(str(key))

    for text in texts:
        check(len(text), User(engine, text, 24, spec_k=0).done())
    for how, live in (("one by one", False), ("with groups", True)):
        s.ad._group_prefill.live = live
        before = engine.prompts_prefilled_together
        for decoding, arriving in ((4, 4), (1, 7), (4, 1)):
            gaps, usual, first, blocked = [], [], [], []
            for run in range(runs):
                users = [User(engine, s.prompt(100 + i), 220) for i in range(decoding)]
                for u in users:
                    u.wait_for(40)
                t0 = time.perf_counter()
                new = [User(engine, text, 24) for text in texts[:arriving]]
                for u in new:
                    check(len(u.text), u.done())
                    first.append(u.at[0] - u.asked)
                for i, u in enumerate(users):
                    check(f"decoding {i}", u.done())
                    waits = [(b, b - a) for a, b in zip(u.at[5:], u.at[6:])]
                    gaps.append(max(w for at, w in waits if at > t0))
                    usual += [w for at, w in waits if at < t0]
                    end = max(x.at[0] for x in new)
                    blocked.append(end - t0)
            out[how][f"{arriving} prompts while {decoding} decode"] = {
                "longest gap, ms": round(max(gaps) * 1e3, 1), "median of the longest gaps, ms": median(gaps), "usual gap, ms": median(usual),
                "first tokens of the new ones, median ms": median(first), "until all have a first token, ms": median(blocked)}
        for count in (2, 3, 4, 8):
            ttft, second, last = [], [], []
            for _ in range(runs):
                users = [User(engine, text, 24) for text in texts[:count]]
                for u in users:
                    check(len(u.text), u.done())
                ttft += [u.at[0] - u.asked for u in users]
                second += [u.at[1] - u.asked for u in users]
                last.append(max(u.at[0] for u in users) - min(u.asked for u in users))
            out[how][f"{count} prompts at once"] = {"first token, median ms": median(ttft), "second token, median ms": median(second), "last first token, ms": median(last)}
        out[how]["prompts prefilled together"] = engine.prompts_prefilled_together - before
    out["pass"] = not out["different"] and out["with groups"]["prompts prefilled together"] > 0 == out["one by one"]["prompts prefilled together"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=("bits", "garbage", "others", "ms", "engine"), default=["bits", "garbage", "others", "ms", "engine"])
    ap.add_argument("--places", type=int, nargs="+", choices=(2, 3, 4), default=[4, 2, 3], help="sizes of the groups in part 1")
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--engine-runs", type=int, default=5)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    enable_fast_prefill()
    path = Path(args.out or ROOT / "raw" / "group_server_prefill.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg()}

    def save(key: str, value: Any, show: bool = True) -> None:
        res[key] = value
        path.write_text(json.dumps(res, indent=2))
        if show:
            print(f"[group-server-prefill] {key}: {json.dumps(value)}", flush=True)

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    engine: Optional[InProcessEngine] = None
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=8)
        s = Groups(adapter)
        region = ttnn.device.get_memory_view(adapter.sess.mesh_device, ttnn.BufferType.TRACE)
        stats = adapter._live_arena().stats()
        spans = stats["scratch_span_bytes_per_chip"]
        mib = lambda n: round(n * region.num_banks / 2**20, 1)
        save("memory_mib_per_chip", {
            "trace_region_used": mib(region.total_bytes_allocated_per_bank), "trace_region_free": mib(region.total_bytes_free_per_bank),
            **{f"scratch, {kind}": round(max(n for name, n in spans.items() if name.startswith(kind)) / 2**20, 1) for kind in ("prefill", "group2", "group4")},
            "arena": round(stats["arena_placeholder_bytes_per_chip"] / 2**20, 1), **adapter.kv_pool_sizing_info})
        if "bits" in args.only:
            for places in args.places:
                key = f"bits, {places} prompts"
                save(key, check_bits(s, places, args.lengths, lambda r, key=key: save(key, r, show=False)))
        s.alone.clear()
        if "garbage" in args.only:
            save("garbage", check_garbage(s, ((17, 64), (43, 30, 63, 18), (32, 33, 48))))
        if "others" in args.only:
            for places in (2, 4):
                save(f"others, {places} prompts", check_others(s, places))
        if "ms" in args.only:
            save("ms", times(s, args.runs))
        if "engine" in args.only:
            engine = InProcessEngine(adapter, total_slots=8)
            save("engine", check_engine(s, engine, args.engine_runs))
        save("all_pass", all(r["pass"] for r in res.values() if isinstance(r, dict) and "pass" in r))
    finally:
        if engine is not None:
            engine.close()
        elif adapter is not None:
            adapter.close()
    print(f"[group-server-prefill] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
