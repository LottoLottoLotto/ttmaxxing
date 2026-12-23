#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""run_sparkdash_bench_http.py: its arithmetic on streams with known arrival times, and a whole run on a fake model."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List
from unittest.mock import patch

from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.tests import run_sparkdash_bench_http as bench

STEP_S, PREFILL_S = 0.004, 0.06


def event(**choice: Any) -> bytes:
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


USAGE = b'data: {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 5}}\n\ndata: [DONE]\n\n'
HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"


def test_times_come_from_the_visible_text() -> None:
    parts = [
        (10.1, event(delta={"role": "assistant"})),  # no text yet
        (10.5, event(delta={"reasoning_content": "a"})),
        (10.6, event(delta={"content": "b"}) + event(delta={"content": "c"})[:9]),
        (10.9, event(delta={"content": "c"})[9:]),  # an event counts when it is complete
        (11.7, USAGE),  # not text
    ]
    plain = [(10.0, HEAD + b"\r\n"), *parts]
    chunked = [(10.0, HEAD + b"Transfer-Encoding: chunked\r\n\r\n")] + [
        (t, b"%x\r\n%s\r\n" % (len(p), p)) for t, p in parts] + [(11.8, b"0\r\n\r\n")]
    # The same bytes cut elsewhere: a chunk's size line and the header end in the middle of a block.
    split = [(t, x) for t, p in chunked for x in (p[:1], p[1:])]
    for blocks in (plain, chunked, split):
        got = bench.measure(8.0, blocks)
        assert (round(got["ttft_s"], 6), got["first"], got["last"]) == (2.5, 10.5, 10.9), got
        assert abs(got["decode_tps"] - 4 / 0.4) < 1e-6 and got["prompt_tokens"] == 1000 and got["text_starts"] == "abc"


def test_failures_are_not_measured() -> None:
    error = b'data: {"error": {"message": "no such trace"}}\n\n'
    for blocks, text in (
        ([(1.0, b"HTTP/1.1 400 Bad Request\r\n\r\nunsupported parameter(s): x")], "HTTP 400: unsupported"),
        ([(1.0, HEAD + b"\r\n" + event(delta={"content": "a"}) + error)], "no such trace"),
        ([(1.0, HEAD + b"\r\n" + event(delta={"content": "a"}))], "no usage"),
        ([(1.0, HEAD + b"\r\n" + USAGE)], "no token"),
        ([], "without an answer"),
    ):
        try:
            bench.measure(0.0, blocks)
        except RuntimeError as exc:
            assert text in str(exc), exc
        else:
            raise AssertionError(f"accepted: {text}")


def test_formulas() -> None:
    # Two streams, 101 tokens each: 1 s apart, so 200 decode tokens in a window of 3 s.
    a = dict(first=1.0, last=3.0, decode_tokens=100, decode_tps=50.0, ttft_s=0.5, completion_tokens=101)
    b = dict(first=2.0, last=4.0, decode_tokens=100, decode_tps=50.0, ttft_s=1.5, completion_tokens=101)
    got = bench.wave_numbers([a, b], 101)
    assert abs(got["aggregate_tps"] - 200 / 3) < 1e-9 and (got["stream_tps"], got["ttft_ms"]) == (50.0, 1000.0)
    assert got["ended_early"] == 0 and bench.wave_numbers([a, b], 400)["ended_early"] == 2
    sample = dict(prompt_tokens=4000, cached_tokens=0, ttft_s=1.0)
    assert bench.rate(sample, 0.2) == 5000.0 and bench.rate(sample, 0.9) == 8000.0, "at most half may be taken off"
    # The published 4K row: 4,126 tokens in 1.27 s are 3,249 tok/s; 3,901.7 needs about 0.21 s of overhead.
    assert abs(bench.rate(dict(prompt_tokens=4126, cached_tokens=0, ttft_s=1.27), 0.2125) - 3901.7) < 5


def test_prompts_are_those_of_sparkdash() -> None:
    """Lengths and hashes made with sparkDash's own JavaScript (buildPrefillPrompt)."""
    salt = "00000000-0000-4000-8000-000000000000"
    for tokens, length, digest in ((16, 122, "ae27feb18667256e"), (512, 2156, "88906cbdbc06ac9b"),
                                   (4096, 17549, "c4841dda9ebf5dc7"), (262144, 1119608, "ba957323c5edc7e1")):
        prompt = bench.prefill_prompt(tokens, salt)
        assert (len(prompt), hashlib.sha256(prompt.encode()).hexdigest()[:16]) == (length, digest), tokens
    assert bench.decode_prompts(1) == [bench.PROSE] and len(set(bench.decode_prompts(8))) == 8


class Model(FakeModelAdapter):
    """A step takes 4 ms, whatever the number of users; a prefill takes 60 ms."""

    def __init__(self) -> None:
        super().__init__(max_seq_len=8192)

    def prefill_chunk(self, *a, **k):
        time.sleep(PREFILL_S)
        return super().prefill_chunk(*a, **k)

    def decode_step(self, cmd):
        time.sleep(STEP_S)
        return super().decode_step(cmd)


@contextmanager
def server(slots: int) -> Iterator[str]:
    engine = InProcessEngine(Model(), total_slots=slots)
    srv = TTMXHTTPServer(("127.0.0.1", 0), engine, FakeTokenizer(), model_name="fake")
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        engine.close()


def run(url: str, *args: str) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "bench.json"
        assert bench.main(["--base-url", url, "--out", str(out), *args]) == 0
        report = out.with_suffix(".md").read_text()
        return {**json.loads(out.read_text()), "report": report}


def test_whole_run_on_a_fake_model() -> None:
    with server(slots=4) as url:
        res = run(url, "--concurrency", "1", "4", "--sizes", "4096", "262144", "--max-tokens", "40", "--repeats", "3")
    for n in (1, 4):
        row = res["decode"][str(n)]
        assert len(row["runs"]) == 3 and all(len(r["streams"]) == n and r["load_before"] for r in row["runs"])
        assert all(s["completion_tokens"] == 40 for r in row["runs"] for s in r["streams"]) and row["ended_early"] == 0
        # A lower bound on every time, however slow this machine is just now.
        assert row["stream_tps"]["max"] < 1.05 / STEP_S and row["aggregate_tps"]["max"] < n * 1.05 / STEP_S
        assert row["ttft_ms"]["min"] >= PREFILL_S * 1000
    seeds = [s["text_starts"] for r in res["decode"]["4"]["runs"] for s in r["streams"]]
    assert all(seeds)
    sizes = res["prefill"]["sizes"]
    assert sizes["262144"]["shortened"] and not sizes["4096"]["shortened"]
    assert all(x["cached_tokens"] == 0 for x in sizes["4096"]["runs"]) and res["prefill"]["overhead_ms"] >= PREFILL_S * 1000
    assert sizes["4096"]["tps"]["median"] >= sizes["4096"]["tps_uncorrected"]["median"]
    assert "| 4 |" in res["report"] and "281.4" not in res["report"] and "3901.7" in res["report"], res["report"]


def test_wrong_runs_stop() -> None:
    with server(slots=1) as url:
        try:
            run(url, "--concurrency", "1", "2")
        except SystemExit as exc:
            assert "as many slots" in str(exc)
        else:
            raise AssertionError("two streams on one slot were accepted")
        # One slot reuses prefixes. The same prompt twice must still be cold, and a warm one must be noticed.
        client, prompt = bench.Client(url), bench.prefill_prompt(4096, "same salt")
        cold = [client.stream(prompt, max_tokens=8, temperature=0)["cached_tokens"] for _ in range(2)]
        assert cold == [0, 0], cold
        real = bench.Client.stream
        with patch.object(bench.Client, "stream", lambda self, *a, **k: {**real(self, *a, **k), "cached_tokens": 64}):
            try:
                run(url, "--only", "prefill", "--sizes", "4096")
            except RuntimeError as exc:
                assert "prefix cache" in str(exc)
            else:
                raise AssertionError("a cached prompt was measured as prefill")


def main() -> int:
    tests: List[Any] = [
        test_times_come_from_the_visible_text, test_failures_are_not_measured, test_formulas,
        test_prompts_are_those_of_sparkdash, test_whole_run_on_a_fake_model, test_wrong_runs_stop,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
