#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the guessed first token of an answer: it is prefilled with the prompt and may be wrong.

  chunks           the guess is in one chunk with the last token of the prompt, and moves no saved prefix
  adapter          both tokens are drawn from the right logits at the right position, on every prefill path
  engines          a right and a wrong guess give the answer without one: alone, in groups, next to others, resumed, one slot
  requests         only chats with an effort that thinks, whose last message is the user's, get a guess
"""
from __future__ import annotations

import io
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.tests import test_group_prefill_cpu as group  # noqa: E402  (installs the ttnn stub)

import torch  # noqa: E402

from ttmx.api.protocol import run_protocol_loop  # noqa: E402
from ttmx.api.server import InProcessEngine, TTMXHTTPServer  # noqa: E402
from ttmx.backend.fake.adapter import FakeModelAdapter, FakeTokenizer  # noqa: E402
from ttmx.blocks import sampling as draws  # noqa: E402
from ttmx.core.chunk_plan import is_chunk_cut, prefill_chunks, snapshot_point, takes_guess  # noqa: E402
from ttmx.core.interfaces import GroupPrompt, SamplingConfig  # noqa: E402
from ttmx.models.nemochonk.group_prefill import GroupPrefill  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402
from ttmx.models.nemochonk.traced_prefill import TracedPrefill  # noqa: E402

lone = group.lone


def test_chunks() -> None:
    for n in (*range(2, 400), *range(2000, 2100), *range(4000, 4200), *range(6100, 6200), *range(8180, 8200)):
        if not takes_guess(n):
            assert n < 16 or n % 2048 in (0, 2047), n
            continue
        chunks = prefill_chunks(0, n + 1)
        assert chunks[-1][1] - chunks[-1][0] >= 2 and chunks[:-1] == prefill_chunks(0, n)[:-1], n
        assert snapshot_point(n) == snapshot_point(n + 1) <= n and all(is_chunk_cut(start, n + 1) for start, *_ in chunks[1:]), n


def test_adapter() -> None:
    """The last row says 5 and the row before 3, on each path; a sampled request draws them at their own positions."""
    rows = torch.zeros(2, 8)
    rows[0, 5] = rows[1, 3] = 9.0

    def logits(logit_rows: int) -> torch.Tensor:
        return rows[0] if logit_rows == 1 else rows

    def body() -> None:
        a, _ = lone.make_adapter()
        a.runner._num_kv_blocks, a.runner.mtp.k_cache_paged, a.runner.mtp.v_cache_paged = 8, "k", "v"
        a._traced_prefill = SimpleNamespace(
            live=True, serves=TracedPrefill.serves, read_last_h=lambda: torch.zeros(1, 1, 1, 3072),
            prefill=lambda tokens, table, drafts, logit_rows: logits(logit_rows))
        names = {"prefill_c64_00": 1}
        a.sess._captured_traces.update(names)
        a.runner.persistent = frozenset(names)

        def prefill_chunked(model, toks, states, *, logit_rows=1, **kw):
            states[lone.DSA].cur_len = len(toks)
            return logits(logit_rows), torch.zeros(1, 1, 1, 3072)

        def ask(n: int, sampling: SamplingConfig, guess: bool) -> Tuple[int, Dict[str, Any]]:
            ids = list(range(100, 100 + n))
            return a.prefill_chunk(0, ids, 0, (), sampling, full_prompt_ids=ids, last_is_guess=guess)

        with patch("ttmx.models.nemochonk.prefill.prefill_chunked", prefill_chunked):
            for n, path in ((40, "traced"), (400, "chunked")):
                token, info = ask(n, SamplingConfig(), True)
                assert (token, info["before"], info["prefill_path"]) == (5, 3, path)
                token, info = ask(n, SamplingConfig(), False)
                assert token == 5 and "before" not in info
                seen: List[Tuple[int, int]] = []
                with patch.object(draws, "draw_token", lambda payload, sampling, abs_pos: seen.append((int(payload[1].argmax()), abs_pos)) or 7):
                    ask(n, SamplingConfig(temperature=1.0), True)
                assert seen == [(5, n - 1), (3, n - 2)]
        a._batched = SimpleNamespace(drafts=None, live_trace_names=lambda: [], load_slot_from_group=lambda *x: None)
        asked = []
        a._group_prefill = SimpleNamespace(
            live=True, places=(2, 4), serves=GroupPrefill.serves, states=lambda *x: None,
            prefill=lambda prompts, tables, drafts, logit_rows: asked.append(logit_rows) or [logits(n) for n in logit_rows])
        got = a.prefill_together([GroupPrompt(s, (1,) * 20, (1,), SamplingConfig(), last_is_guess=g) for s, g in ((0, True), (1, False), (2, True))])
        assert asked == [[2, 1, 2]] and [(t, i.get("before")) for t, i in got] == [(5, 3), (5, None), (5, 3)]
    lone.fake_device(body)


# --- engines ---

Case = Tuple[List[int], int, float, int]  # prompt, tokens, temperature, seed


def answer(engine: InProcessEngine, case: Case, guess: Optional[int], **kw: Any) -> Tuple[List[int], Dict[str, Any]]:
    prompt, steps, temperature, seed = case
    out, done = [], {}
    for kind, v in engine.generate(list(prompt), steps, temperature=temperature, seed=seed, guess=guess, **kw):
        if kind == "tok":
            out.append(v)
        elif kind == "done":
            done = v
    return out, done


def without_guess(case: Case) -> List[int]:
    engine = InProcessEngine(FakeModelAdapter(max_seq_len=16384), total_slots=1, prefix_cache_gb=0)
    try:
        return answer(engine, case, None)[0]
    finally:
        engine.close()


def cases() -> List[Case]:
    lengths = (16, 17, 30, 45, 62, 63, 64, 100, 700, 2047, 2048, 2300, 4096, 4300)
    return [([7 * n + i for i in range(n)], steps, 0.8 * (i % 2), i) for i, n in enumerate(lengths) for steps in (1, 2, 6)]


def check(engine: InProcessEngine, case: Case, right: bool, **kw: Any) -> None:
    want = without_guess(case)
    got, done = answer(engine, case, want[0] if right else 4, **kw)
    assert got == want, (len(case[0]), case[1:], right)
    guessed = case[1] >= 2 and takes_guess(len(case[0]))
    assert done["waits"]["failed_guess"] == (guessed and not right), (case[1:], right, done)
    assert (done["generated"], done["prompt_len"], done["finish_reason"]) == (len(want), len(case[0]), "length"), done


def test_alone() -> None:
    for slots, solo in ((1, False), (8, True), (8, False)):
        engine = InProcessEngine(FakeModelAdapter(max_seq_len=16384, supports_solo_spec=solo), total_slots=slots, prefix_cache_gb=0)
        free, prefills = engine._kv_pool.num_free_blocks, []
        plain = engine.adapter.prefill_chunk
        engine.adapter.prefill_chunk = lambda *a, **kw: prefills.append(kw.get("last_is_guess")) or plain(*a, **kw)
        wrong = 0
        for case in cases():
            for right in (True, False):
                prefills.clear()
                check(engine, case, right)
                guessed = case[1] >= 2 and takes_guess(len(case[0]))
                assert any(prefills) == guessed
                wrong += guessed and not right
        assert engine.wrong_guesses == wrong > 0
        assert engine._kv_pool.num_free_blocks == free
        engine.close()


def test_the_answer_ends_with_the_second_token() -> None:
    case = ([5] * 40, 9, 0.0, 0)
    want = without_guess(case)
    for slots in (1, 8):
        engine = InProcessEngine(FakeModelAdapter(max_seq_len=4096), total_slots=slots, prefix_cache_gb=0)
        engine._eos = {want[1]}
        got, done = answer(engine, case, want[0])
        assert got == want[:2] and (done["generated"], done["finish_reason"]) == (2, "stop")
        engine.close()


def test_together() -> None:
    adapter = group.Groups()
    engine = InProcessEngine(adapter, total_slots=8, prefix_cache_gb=0)
    free = engine._kv_pool.num_free_blocks
    users = [([500 * n + i for i in range(n)], 6, 0.8 * (n % 2), n) for n in (30, 20, 63, 21, 16, 64, 22, 300)]
    want = [without_guess(c) for c in users]
    for rights in ([True] * 8, [False] * 8, [i % 2 == 0 for i in range(8)]):
        got: Dict[int, Any] = {}

        def ask(i: int) -> None:
            got[i] = answer(engine, users[i], want[i][0] if rights[i] else 4)[0]

        adapter.taken.clear()
        adapter.hold()
        threads = [threading.Thread(target=ask, args=(i,)) for i in range(8)]
        for i, t in enumerate(threads):
            t.start()
            while len(engine._req_meta) <= i:
                pass
        adapter.release()
        for t in threads:
            t.join(20)
        assert [got.get(i) for i in range(8)] == want, rights
        assert any(len(t) > 1 for t in adapter.taken), adapter.taken
    assert engine._kv_pool.num_free_blocks == free and not engine._sched.active
    engine.close()


def test_resumed() -> None:
    base = [3 * i % 5000 + 5 for i in range(4300)]
    for slots, solo in ((1, False), (8, True), (8, False)):
        engine = InProcessEngine(FakeModelAdapter(max_seq_len=16384, supports_solo_spec=solo), total_slots=slots)
        for right in (True, False, True):
            check(engine, (base, 6, 0.0, 0), right)
            while engine._prefixes.saving:
                pass
            case = (base[:4200] + [9] * 60, 6, 0.0, 0)
            want = without_guess(case)
            before = engine._prefixes.stats()["hits"]
            assert answer(engine, case, want[0] if right else 4)[0] == want
            assert engine._prefixes.stats()["hits"] == before + 1
        assert not engine._prefixes.errors
        engine.close()


def test_protocol() -> None:
    case = ([11 * i % 900 + 5 for i in range(40)], 5, 0.0, 0)
    want = without_guess(case)
    ids = ",".join(map(str, case[0]))
    out = io.StringIO()

    def lines() -> Iterator[str]:
        for g in (want[0], 4):
            yield f"GEN 5 temp=0.0 spec_k=0 guess={g} tenant=a {ids}\n"
        while out.getvalue().count("DONE") < 2 and "ERR" not in out.getvalue():
            time.sleep(0.001)
        yield "QUIT\n"

    with patch("ttmx.api.protocol.signal.signal"):
        run_protocol_loop(FakeModelAdapter(max_seq_len=4096), lines(), out, prefix_cache_gb=0)
    got = out.getvalue().splitlines()
    assert [int(x[2:]) for x in got if x.startswith("T ")] == want * 2, got
    assert [x.split()[1:3] for x in got if x.startswith("DONE ")] == [["5", "40"]] * 2


# --- requests ---


def test_which_requests() -> None:
    class Tokenizer(FakeTokenizer):
        def likely_first(self, prompt_ids: Sequence[int], effort: str) -> Optional[int]:
            return 77 if effort != "none" else None

    engine = InProcessEngine(FakeModelAdapter(max_seq_len=4096), total_slots=1)
    srv = TTMXHTTPServer(("127.0.0.1", 0), engine, Tokenizer(), "fake")
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    seen: List[Optional[int]] = []
    generate = engine.generate
    engine.generate = lambda *a, guess=None, **kw: seen.append(guess) or generate(*a, guess=guess, **kw)
    chat = {"messages": [{"role": "user", "content": "a question of more than sixteen tokens"}]}
    try:
        for path, body, want in (
                ("chat/completions", chat, 77), ("messages", chat, 77), ("responses", {"input": "a question of some length"}, 77),
                ("chat/completions", {**chat, "reasoning_effort": "none"}, None), ("completions", {"prompt": "once upon a time"}, None),
                ("chat/completions", {"prompt_token_ids": [5] * 20}, None)):
            for stream in (False, True) if path != "responses" else (False,):
                seen.clear()
                request = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/v1/{path}", json.dumps({**body, "max_tokens": 4, "stream": stream}).encode(),
                                                 {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=20) as resp:
                    assert resp.status == 200 and resp.read()
                assert seen == [want], (path, stream, seen)
    finally:
        srv.shutdown()
        engine.close()


def test_which_prompts() -> None:
    tok = object.__new__(FastTekkenV15)
    tok.encode_text = lambda text: [1000 + ord(c) for c in text]
    ask, say = {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}
    guess = lambda messages, effort: tok.likely_first(tok.format_chat(messages, effort), effort)
    assert guess([ask], "high") == guess([ask, say, ask], "high") == tok.THINK_START
    assert guess([ask, say], "high") is guess([ask], "none") is guess([ask, {"role": "system", "content": "x"}], "high") is None


def main() -> int:
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print(f"PASS {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
