#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of the guessed first token (`TTMX_GUESS_THINKING`) in the server's adapter and engine on 4 chips.

    stage_guess_thinking_4chip.py --out raw/guess_thinking.json

1. rows     a prompt with the guess behind it, untraced, from the traces, and in groups of four: both rows of logits, the
            recurrent states and the KV rows must be equal bit for bit. `before_equal` counts how often the row before the
            guess has the bits of the prompt without a guess. It decides nothing: a wrong guess starts over.
2. answers  chats with the right guess: alone, with drafts, next to one and three decoding users, four and eight at once, greedy
            and sampled. All must be the answer of a lone request without drafts. Texts whose answer does not begin with the
            guess must get the answer they get without one, in the same situations.
3. resumed  long chats that start from a saved prefix, alone and next to a neighbour, against the same without a prefix.
4. ms       time to the first and second token with and without the guess, alone and with eight at once.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["TTMX_GUESS_THINKING"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests.stage_group_server_prefill_4chip import NOISE, Groups, User, same, slots_of, tables_of  # noqa: E402  (sets the flags)

import torch  # noqa: E402
from unittest.mock import patch  # noqa: E402

from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.blocks import sampling  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.core.interfaces import GroupPrompt  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402
from ttmx.tests.stage_first_token_4chip import SHORT  # noqa: E402

GUESS = FastTekkenV15.THINK_START
Seen = Dict[str, torch.Tensor]


def prefills(s: Groups, slots: Sequence[int], texts: Sequence[List[int]], tables: Sequence[Tuple[int, ...]], how: str, guess: bool = True) -> List[Seen]:
    """The logits (`row 0`, and `row 1` for the one before a guess), states and KV rows after one prefill for all texts."""
    rows: List[torch.Tensor] = []
    draw = sampling.draw_token

    def spy(payload, *a, **kw):
        rows.append(payload[1].float().clone())
        return draw(payload, *a, **kw)

    for slot, table in zip(slots, tables):
        s.ad.reset_slot(slot)
        s.ad.prepare_blocks(table)
    s.ad._traced_prefill.live = how != "untraced"
    try:
        with patch.object(sampling, "draw_token", spy):
            if how == "group":
                s.ad.prefill_together([GroupPrompt(slot, tuple(t), table, NOISE, last_is_guess=guess) for slot, t, table in zip(slots, texts, tables)])
            else:
                for slot, t, table in zip(slots, texts, tables):
                    _, info = s.ad.prefill_chunk(slot, list(t), 0, table, NOISE, full_prompt_ids=list(t), last_is_guess=guess)
                    assert (info["prefill_path"] == "traced") == (how == "traced"), info
    finally:
        s.ad._traced_prefill.live = True
    each = 2 if guess else 1
    assert len(rows) == each * len(texts)
    out = []
    for i, (slot, t, table) in enumerate(zip(slots, texts, tables)):
        out.append({**{f"row {k}": rows[each * i + k] for k in range(each)}, **s.state(slot, len(t), table, False)})
        s.ad.reset_slot(slot)
    return out


def check_rows(s: Groups, lengths: Sequence[int]) -> Dict[str, Any]:
    """`lengths`: tokens with the guess."""
    out: Dict[str, Any] = {"lengths": len(lengths), "different": {}, "before_equal": 0}
    kept: Dict[int, Seen] = {}
    text = lambda n: [*s.prompt(n - 1), GUESS]
    for i, n in enumerate(lengths):
        a = prefills(s, [3], [text(n)], [(200, 5, 33, 34)], "untraced")[0]
        b = prefills(s, [3], [text(n)], [(11, 400, 7, 90)], "traced")[0]
        bad = [k for k in a if not same(a[k], b[k])]
        if bad:
            out["different"][f"{n} tokens, traced"] = {"count": len(bad), "first": bad[:6]}
        if n > 17:  # shorter ones do not run in chunks without the guess
            out["before_equal"] += same(prefills(s, [3], [text(n)[:-1]], [(11, 400, 7, 90)], "traced", guess=False)[0]["row 0"], b["row 1"])
        if n <= 64:
            kept[n] = b
    short = sorted(kept)
    for g in range(len(short)):
        mix = [short[(g + shift) % len(short)] for shift in (0, 13, 26, 39)]
        for u, (n, got) in enumerate(zip(mix, prefills(s, slots_of(g, 4), [text(n) for n in mix], tables_of(g, 4), "group"))):
            bad = [k for k in got if not same(kept[n][k], got[k])]
            if bad:
                out["different"][f"{n} tokens at place {u} of {mix}"] = {"count": len(bad), "first": bad[:6]}
    out["control_differs"] = not same(kept[short[0]]["row 0"], kept[short[0]]["row 1"])
    out["pass"] = not out["different"] and out["control_differs"]
    return out


Case = Tuple[str, List[int], Dict[str, Any]]


def check_answers(s: Groups, engine: InProcessEngine, chats: Sequence[List[int]], texts: Sequence[List[int]], tokens: int = 64) -> Dict[str, Any]:
    out: Dict[str, Any] = {"different": {}}
    cases: List[Case] = [("chat", t, dict(temperature=1.0, min_p=0.005, seed=i) if i % 3 == 2 else {}) for i, t in enumerate(chats)]
    cases += [("no chat", t, {}) for t in texts]
    wrong = engine.wrong_guesses
    want = [User(engine, t, tokens, spec_k=0, guess=GUESS, **o).done() for _, t, o in cases]
    out["wrong_guesses_among_the_references"] = engine.wrong_guesses - wrong
    out["answers_that_begin_with_the_guess"] = {kind: sum(w[0] == GUESS for (k, *_), w in zip(cases, want) if k == kind) for kind in ("chat", "no chat")}

    def check(what: str, i: int, got: List[int]) -> None:
        if got != want[i]:
            at = next((k for k, (a, b) in enumerate(zip(got, want[i])) if a != b), min(len(got), len(want[i])))
            out["different"][f"{what}: {cases[i][0]} {i}, {len(cases[i][1])} tokens"] = {"first_difference_at": at}

    changed = 0
    for i, (_, t, o) in enumerate(cases):
        check("with drafts", i, User(engine, t, tokens, guess=GUESS, **o).done())
        plain = User(engine, t, tokens, spec_k=0, **o).done()
        if want[i][0] != GUESS:
            check("without a guess", i, plain)
        changed += plain != want[i]
    out["answers_that_differ_from_those_without_a_guess"] = changed
    for neighbours, at_once in ((0, 4), (0, 8), (1, 7), (3, 5)):
        for first in range(0, len(cases), at_once):
            others = [User(engine, s.prompt(100 + i), 4000, spec_k=0).wait_for(3) for i in range(neighbours)]
            group = range(first, min(first + at_once, len(cases)))
            users = [User(engine, cases[i][1], tokens, spec_k=(-1, 0)[i % 2], guess=GUESS, **cases[i][2]) for i in group]
            for i, u in zip(group, users):
                check(f"{at_once} at once next to {neighbours}", i, u.done())
            for o in others:
                o.leave()
    out["cases"] = len(cases)
    out["pass"] = not out["different"]
    return out


def check_resumed(s: Groups, engine: InProcessEngine, chat: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"different": [], "hits": 0}
    base = "".join(f"Line {i}: the {i * 37 % 101}th value is {i * i % 997}.\n" for i in range(400))
    for size in (2300, 5000, 8200):
        first, second = (chat(base[: size * 2] + end) for end in ("\nWhat is in line 12?", "\nSum the first three values."))
        want = User(engine, second, 48, spec_k=0, guess=GUESS).done()
        User(engine, first, 8, guess=GUESS, prefix_reuse=True).done()
        while engine._prefixes.saving:
            time.sleep(0.005)
        for spec_k, neighbours in ((0, 0), (-1, 0), (-1, 1)):
            others = [User(engine, s.prompt(100), 4000, spec_k=0).wait_for(3) for _ in range(neighbours)]
            before = engine._prefixes.stats()["hits"]
            got = User(engine, second, 48, spec_k=spec_k, guess=GUESS, prefix_reuse=True).done()
            out["hits"] += engine._prefixes.stats()["hits"] - before
            for o in others:
                o.leave()
            if got != want:
                out["different"].append(f"{len(second)} tokens, spec_k={spec_k}, {neighbours} neighbours")
    out["pass"] = not out["different"] and out["hits"] > 0
    return out


def times(engine: InProcessEngine, chats: Sequence[List[int]], runs: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for count in (1, 2, 4, 8):
        for name, guess in (("without", None), ("with", GUESS)):
            first, second = [], []
            for _ in range(runs):
                users = [User(engine, t, 16, guess=guess) for t in chats[:count]]
                for u in users:
                    u.done()
                    first.append(u.at[0] - u.asked)
                    second.append(u.at[1] - u.asked)
            out[f"{count} at once, {name} the guess"] = {"first token": round(statistics.median(first) * 1e3, 1), "second token": round(statistics.median(second) * 1e3, 1)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = ("rows", "answers", "resumed", "ms")
    ap.add_argument("--only", nargs="+", choices=parts, default=list(parts))
    ap.add_argument("--lengths", type=int, nargs="+", default=[*range(17, 68), 95, 96, 97, 98, 126, 127, 128])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    enable_fast_prefill()
    path = Path(args.out or ROOT / "raw" / "guess_thinking.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg()}

    def save(key: str, value: Any) -> None:
        res[key] = value
        path.write_text(json.dumps(res, indent=2))
        print(f"[guess-thinking] {key}: {json.dumps(value)}", flush=True)

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    tok = FastTekkenV15(model_dir / "tekken.json")
    chat = lambda text, effort="medium": tok.format_chat([{"role": "user", "content": text}], reasoning_effort=effort)
    chats = [chat(text, effort) for i, text in enumerate(SHORT) for effort in ("medium", "high")]
    texts = [[tok.BOS_ID, *tok.encode_text(text)] for text in (
        "Once upon a time, in a small village by the sea, there lived an old man who", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n",
        "The three largest cities of France are Paris, Marseille and", "1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377,")]
    adapter: Optional[NemoChonkAdapter] = None
    engine: Optional[InProcessEngine] = None
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=8)
        s = Groups(adapter)
        if "rows" in args.only:
            save("rows", check_rows(s, args.lengths))
        engine = InProcessEngine(adapter, total_slots=8)
        if "answers" in args.only:
            save("answers", check_answers(s, engine, chats, texts))
        if "resumed" in args.only:
            save("resumed", check_resumed(s, engine, chat))
        if "ms" in args.only:
            save("ms", times(engine, chats, args.runs))
        save("all_pass", all(r["pass"] for r in res.values() if isinstance(r, dict) and "pass" in r))
    finally:
        if engine is not None:
            engine.close()
        elif adapter is not None:
            adapter.close()
    print(f"[guess-thinking] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
