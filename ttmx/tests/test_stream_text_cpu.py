#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""The text of a growing answer must be the text that decoding all its tokens gives, after every single token, and every
HTTP answer must be the one that a server sends which decodes everything again for each token.

With the real tokenizer and real answers (any files with text in them):
    test_stream_text_cpu.py <tekken.json> <file>...
"""
from __future__ import annotations

import base64
import json
import random
import re
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ttmx.api.server as server
from ttmx.core.stop import MAX_STOP_LENGTH, MAX_STOPS, StopMatcher, normalize_stop_strings
from ttmx.core.stream_text import AnswerText
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15

TEXTS = [
    "Ein Fluß, größer als die Donau: 日本語の文章、そして한국어. Preis: 5 € 🙂👩‍👩‍👧 done.\n\nEND",
    '[TOOL_CALLS]get_weather[ARGS]{"city": "Zürich", "days": 3, "note": "🌧️\\n"}\n</tool_call>STOP',
    "def f(x):\n    return x ** 2  # “quoted” – naïve\n\n\n```\nUser: stop\n",
    "[THINK]Let me see… é è ê[/THINK]The answer is **42**. \ufffd odd \ufffd\ufffd text",
]
STOPS = [(), ("\n\n",), ("STOP", "\n\nEND"), ("é", "🙂👩"), ("naïve", "</tool_call>"), ("\ufffd",), ("e", "The answer is **42**")]


def small_tokenizer(folder: str) -> FastTekkenV15:
    """All single bytes, and pieces of the texts that begin and end anywhere, also within a character."""
    rng, pieces = random.Random(1), []
    for text in TEXTS:
        raw = text.encode()
        for _ in range(60):
            at = rng.randrange(len(raw))
            pieces.append(raw[at : at + rng.randint(2, 7)])
    vocab = list(dict.fromkeys([bytes([i]) for i in range(256)] + pieces))
    path = Path(folder) / "tekken.json"
    path.write_text(json.dumps({
        "config": {"default_num_special_tokens": 1000, "default_vocab_size": 1000 + len(vocab), "pattern": r"\S+|\s+"},
        "special_tokens": [{"rank": i, "token_str": s} for i, s in ((1, "<s>"), (2, "</s>"), (34, "[THINK]"), (35, "[/THINK]"))],
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode()} for i, b in enumerate(vocab)],
    }))
    return FastTekkenV15(path)


class FullDecode:
    """What the server did before: split and decode the whole answer for every token."""

    def __init__(self, tok: Any, *, split: bool = True) -> None:
        self.tok, self.split, self.ids = tok, split, []

    def add(self, token_id: int) -> None:
        self.ids.append(token_id)

    def _text(self, part: int) -> Optional[str]:
        ids = self.tok.split_thinking_and_final(self.ids)[part] if self.split else ([], self.ids)[part]
        return self.tok.decode(ids, skip_special_tokens=True) if ids else None

    think = property(lambda self: self._text(0))
    final = property(lambda self: self._text(1))


def check_every_prefix(tok: FastTekkenV15, ids: List[int]) -> None:
    for split in (True, False):
        fast, full = AnswerText(tok, split=split), FullDecode(tok, split=split)
        for i, t in enumerate(ids):
            fast.add(t)
            full.add(t)
            assert (fast.think or "", fast.final) == (full.think or "", full.final), (split, ids[: i + 1])


def cut_anywhere(tok: FastTekkenV15, text: str, rng: random.Random) -> List[int]:
    """The text as tokens, but not the ones that the encoder would choose: byte tokens and pieces cut at random."""
    raw, ids, at, by_bytes = text.encode(), [], 0, {b: i for i, b in enumerate(tok.bpe_bytes)}
    while at < len(raw):
        n = next(n for n in range(rng.randint(1, 7), 0, -1) if raw[at : at + n] in by_bytes)
        ids.append(1000 + by_bytes[raw[at : at + n]])
        at += n
    return ids


def random_answers(tok: FastTekkenV15, count: int, seed: int) -> Iterator[List[int]]:
    rng = random.Random(seed)
    n_bytes = len(tok.bpe_bytes)
    for _ in range(count):
        body = [rng.choice((rng.randrange(1000, 1000 + n_bytes), rng.randrange(1000, 1256))) for _ in range(rng.randint(0, 40))]
        if rng.random() < 0.6:
            body[rng.randint(0, len(body)):0] = cut_anywhere(tok, rng.choice(TEXTS), rng)
        for special in rng.choices((1, 2, 34, 35, 36, 999, 1000 + n_bytes), k=rng.randint(0, 3)):
            body.insert(rng.randint(0, len(body)), special)
        yield rng.choice(([], [34], [34, *cut_anywhere(tok, rng.choice(TEXTS), rng), 35], [35])) + body


class ScriptedEngine:
    """Answers every request with the same tokens."""

    ready, has_vision, max_ctx, max_draft_k = True, False, 1 << 20, 3

    def __init__(self) -> None:
        self.ids: List[int] = []
        self.requests_served = 0

    def count_served(self) -> None:
        self.requests_served += 1

    def problem(self) -> None:
        return None

    def loaded_runtime_info(self) -> Dict[str, Any]:
        return {}

    def validate_admission(self, prompt_ids: List[int], max_new: int, **_: Any) -> int:
        return 0

    def generate(self, prompt_ids: List[int], max_new: int, **_: Any) -> Iterator[Tuple[str, Any]]:
        yield "reused", 0
        for t in self.ids:
            yield "tok", t
        yield "done", {"finish_reason": "stop" if self.ids[-1:] == [2] else "length"}


def answers_over_http(tok: FastTekkenV15, answers: List[List[int]], server_module: Any = server) -> List[Any]:
    """Every dialect's answers, streamed and whole, without what differs between two equal requests."""
    engine, out = ScriptedEngine(), []
    httpd = server_module.TTMXHTTPServer(("127.0.0.1", 0), engine, tok, "m")
    httpd.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    messages = [{"role": "user", "content": "hi"}]
    try:
        for n, ids in enumerate(answers):
            engine.ids, stops = ids, list(STOPS[n % len(STOPS)])
            for path, body, streams in (
                ("chat/completions", {"messages": messages, "stop": stops}, (True, False)),
                ("completions", {"prompt": "hi", "stop": stops}, (True, False)),
                ("messages", {"messages": messages, "stop_sequences": stops}, (True, False)),
                ("responses", {"input": "hi", "stop": stops}, (False,)),
            ):
                for stream in streams:
                    request = urllib.request.Request(
                        f"http://127.0.0.1:{httpd.server_address[1]}/v1/{path}",
                        json.dumps({**body, **({"stream": True} if stream else {})}).encode(), {"Content-Type": "application/json"})
                    with urllib.request.urlopen(request, timeout=60.0) as r:
                        text = r.read().decode()
                    text = re.sub(r'"(id|created|created_at)": ("[^"]*"|\d+)', r'"\1": 0', text)
                    out.append((n, path, stream, re.sub(r'"timings": \{[^}]*\}', "", text)))
    finally:
        httpd.shutdown()
        httpd.server_close()
    return out


def test_every_prefix(tok: FastTekkenV15) -> None:
    for ids in random_answers(tok, 1500, seed=2):
        check_every_prefix(tok, ids)


def test_nothing_of_a_stop_string_is_sent(tok: FastTekkenV15) -> None:
    """What a stream has sent by the end is what the whole answer has: the text before the stop string."""
    rng, stopped = random.Random(5), 0
    for _ in range(4000):
        text = rng.choice(TEXTS)
        at = [rng.randrange(len(text)) for _ in range(rng.randint(1, 3))]
        matcher, answer, sent = StopMatcher([text[i : i + rng.randint(1, 6)] for i in at]), AnswerText(tok, split=False), ""
        for t in cut_anywhere(tok, text, rng):
            answer.add(t)
            delta, stop = matcher.feed(answer.final)
            sent += delta
            if stop:
                stopped += 1
                break
        else:
            sent += matcher.flush(answer.final)
        assert sent == matcher.trimmed_text, (matcher.stops, sent, matcher.trimmed_text)
    assert stopped > 2000, stopped


def by_definition(stops: List[str], text: str) -> Tuple[Optional[Tuple[int, str]], int]:
    """The first stop string in a text, of several at one place the longest, and else how much of its end must wait."""
    found = [(text.find(s), -len(s), s) for s in stops if s in text]
    if found:
        at, _, stop = min(found)
        return (at, stop), 0
    begun = lambda t: max((k for s in stops for k in range(1, len(s)) if t.endswith(s[:k])), default=0)
    unfinished = len(text) - len(text.rstrip("\ufffd"))
    return None, max(unfinished, begun(text), 1 + begun(text[:-1]) if unfinished else 0)


def test_stop_strings_against_their_definition(tok: FastTekkenV15) -> None:
    rng, stopped = random.Random(6), 0
    for case in range(4000):
        letters = "aab" if case % 3 == 0 else "ab\ufffd"
        word = lambda n: "".join(rng.choice(letters) for _ in range(n))
        stops = [word(rng.randint(1, 6)) for _ in range(rng.randint(0, 4))]
        matcher, text, sent = StopMatcher(stops), "", 0
        for _ in range(10):
            if text.endswith("\ufffd") and rng.random() < 0.5:
                text = text.rstrip("\ufffd") + rng.choice("ab")  # the character is complete
            text += word(rng.randint(0, 4))
            (found, hold), (delta, hit) = by_definition(stops, text), matcher.feed(text)
            sent += len(delta)
            assert hit == (found is not None), (stops, text)
            if hit:
                assert (len(matcher.trimmed_text), matcher.matched_stop) == found, (stops, text)
                stopped += 1
                break
            assert sent >= len(text) - hold and matcher.emitted_len == sent, (stops, text)
    assert stopped > 1000, stopped


def test_too_many_stop_strings(tok: FastTekkenV15) -> None:
    normalize_stop_strings([f"{i}" * 2 for i in range(MAX_STOPS)] + ["00", ""])
    for bad in ([str(i) for i in range(MAX_STOPS + 1)], ["x" * (MAX_STOP_LENGTH + 1)], "x" * (MAX_STOP_LENGTH + 1)):
        try:
            normalize_stop_strings(bad)
        except ValueError:
            continue
        raise AssertionError(f"{len(bad)} accepted")


def test_every_http_answer(tok: FastTekkenV15) -> None:
    answers = list(random_answers(tok, 70, seed=3))
    got = answers_over_http(tok, answers)
    with patch.object(server, "AnswerText", FullDecode):
        want = answers_over_http(tok, answers)
    assert any('"stop_reason": "stop_sequence"' in text for *_, text in want), "no answer was ended by a stop string"
    for a, b in zip(got, want, strict=True):
        assert a == b, f"\n{a}\n{b}\n{answers[a[0]]}"


def main() -> int:
    if len(sys.argv) > 1:
        tok, rng, n = FastTekkenV15(sys.argv[1]), random.Random(4), 0
        for name in sys.argv[2:]:
            text = Path(name).read_text(errors="replace")[:6000]
            for ids in (tok.encode_text(text), cut_anywhere(tok, text[:1500], rng), [34, *tok.encode_text(text[:900]), 35, *tok.encode_text(text[900:2500]), 2]):
                check_every_prefix(tok, ids)
                n += len(ids)
        print(f"PASS: {len(sys.argv) - 2} texts, {n} prefixes")
        return 0
    with tempfile.TemporaryDirectory() as folder:
        tok = small_tokenizer(folder)
        for test in (test_every_prefix, test_nothing_of_a_stop_string_is_sent, test_stop_strings_against_their_definition, test_too_many_stop_strings,
                     test_every_http_answer):
            test(tok)
            print(f"PASS: {test.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
