#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""run_neighbour_gate.py against the real HTTP server and engine with a fake model.

The gate must pass on a model whose answers depend on the prompt only, and notice models that depend on anything else.
Also: an engine error in a stream reaches the client as an error event.
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Sequence, Tuple

from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.tests import run_neighbour_gate as gate

POISON = 777_777


class Model(FakeModelAdapter):
    """8 slots on the live server's pool, with steps and wipes slow enough to overlap."""

    kv_pool_blocks = 6128

    def __init__(self) -> None:
        super().__init__(max_seq_len=262144, supports_solo_spec=True)

    def prepare_blocks_slice(self, pending: List[int], max_blocks: int = 128) -> int:
        time.sleep(0.02)
        done = pending[:max_blocks]
        self.prepare_blocks(done)
        del pending[:max_blocks]
        return len(done)

    def decode_step(self, cmd):
        time.sleep(0.0005)
        if POISON in cmd.token_ids or any(POISON in self._slot_history.get(s, ()) for s in cmd.slot_ids):
            raise KeyError("no such trace")
        return self.answer(cmd, super().decode_step(cmd))

    def answer(self, cmd, result):
        return result


def changed(result, lanes: Sequence[int]):
    """The step's result with other tokens for some lanes."""
    tokens = [tuple(t + 1 for t in toks) if i in lanes else toks for i, toks in enumerate(result.emitted_tokens)]
    return type(result)(**{**vars(result), "emitted_tokens": tuple(tokens)})


class NeighbourMatters(Model):
    """A lane next to one above 2,048 tokens answers differently."""

    def answer(self, cmd, result):
        far = max(cmd.logical_pos) > 2048
        return changed(result, [i for i, p in enumerate(cmd.logical_pos) if far and p == 200])


class ChunksMatter(Model):
    """The answer depends on how the prompt was cut."""

    def prefill_chunk(self, slot, token_ids, start_pos, *args, **kw):
        tok, info = super().prefill_chunk(slot, token_ids, start_pos, *args, **kw)
        odd = kw.get("is_final", True) and not kw.get("use_solo_spec") and len(kw["full_prompt_ids"]) > 64
        return tok + (1 if odd else 0), info


class HighBlocksMatter(Model):
    """A lone user loses context when its blocks lie above the first 8,192 rows."""

    def prefill_chunk(self, slot, token_ids, start_pos, block_table, *args, **kw):
        tok, info = super().prefill_chunk(slot, token_ids, start_pos, block_table, *args, **kw)
        used = block_table[: (start_pos + len(token_ids)) // 64 + 1]
        return tok + (1 if kw.get("use_solo_spec") and max(used) >= 256 else 0), info


class ResumingMatters(Model):
    """A prompt that starts from a saved prefix answers differently."""

    def prefill_chunk(self, slot, token_ids, start_pos, *args, prefix_state=None, **kw):
        tok, info = super().prefill_chunk(slot, token_ids, start_pos, *args, prefix_state=prefix_state, **kw)
        return tok + (1 if prefix_state is not None and kw.get("is_final", True) else 0), info


@contextmanager
def server(model: Model) -> Iterator[str]:
    engine = InProcessEngine(model, total_slots=8)
    srv = TTMXHTTPServer(("127.0.0.1", 0), engine, FakeTokenizer(), model_name="fake")
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        engine.close()


def failing(model: Model, *names: str, reuse: bool = False) -> List[str]:
    with server(model) as url:
        return [n for n, r in gate.run(url, names, reuse).items() if not r["passed"]]


def test_the_gate_passes_and_notices() -> None:
    assert failing(Model(), *(n for n in gate.SCENARIOS if n != "crossing")) == []  # crossing takes 10 s on a fake
    assert failing(NeighbourMatters(), "long_neighbour") == ["long_neighbour"]
    assert failing(ChunksMatter(), "short_arrival", "join") == ["join"]
    assert failing(HighBlocksMatter(), "two_users", "fragmented_pool") == ["fragmented_pool"]
    assert failing(Model(), "two_users", "fragmented_pool", reuse=True) == []
    assert failing(ResumingMatters(), "two_users") == []
    assert failing(ResumingMatters(), "two_users", reuse=True) == ["two_users"]


def stream(url: str, path: str, body: Dict[str, Any]) -> Tuple[int, List[str]]:
    host, port = url.split("//")[1].split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=20.0)
    conn.request("POST", path, json.dumps({"max_tokens": 8, "stream": True, **body}), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    lines = [raw.decode().strip() for raw in resp]
    conn.close()
    return resp.status, [x for x in lines if x]


def test_engine_error_reaches_the_client() -> None:
    chat = {"messages": [{"role": "user", "content": "hi"}]}
    with server(Model()) as url:
        status, lines = stream(url, "/v1/completions", {"prompt_token_ids": [5, POISON, 6]})
        assert status == 200 and lines[-1] == "data: [DONE]", lines
        assert "KeyError" in json.loads(lines[-2][6:])["error"]["message"], lines
        assert gate.Request(gate.Gate(url), [5, POISON, 6]).answer()["error"].startswith("RuntimeError: stream error")

        poisoned = FakeTokenizer.format_chat
        FakeTokenizer.format_chat = lambda *a, **k: [5, POISON, 6]
        try:
            status, lines = stream(url, "/v1/chat/completions", chat)
            assert status == 200 and lines[-1] == "data: [DONE]" and "KeyError" in lines[-2], lines
            status, lines = stream(url, "/v1/messages", chat)
            assert status == 200 and lines[-2] == "event: error", lines
            assert json.loads(lines[-1][6:])["error"]["type"] == "api_error", lines
        finally:
            FakeTokenizer.format_chat = poisoned
        ok = gate.Request(gate.Gate(url), [5, 6, 7]).answer()  # the server goes on
        assert ok["error"] is None and ok["text"]


def main() -> int:
    for test in (test_engine_error_reaches_the_client, test_the_gate_passes_and_notices):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
