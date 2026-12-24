#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""`reasoning_effort` in every dialect that has it: what a request says goes into the prompt, and a request that says nothing
gets the server's default, which is the model card's `high` unless the server was started with another one."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

import ttmx.cli as cli
from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.tests.test_stream_text_cpu import small_tokenizer

ASK = [{"role": "user", "content": "hi"}]
DIALECTS: Dict[str, Dict[str, Any]] = {
    "chat/completions": {"messages": ASK}, "messages": {"messages": ASK, "max_tokens": 2}, "responses": {"input": "hi"},
}


class Tokenizer(FakeTokenizer):
    def __init__(self) -> None:
        self.efforts: List[Any] = []

    def format_chat(self, messages: List[Dict[str, Any]], reasoning_effort: str) -> List[int]:
        self.efforts.append(reasoning_effort)
        return super().format_chat(messages, reasoning_effort)


@contextlib.contextmanager
def server(**options: Any) -> Iterator[Any]:
    tok, engine = Tokenizer(), InProcessEngine(FakeModelAdapter(max_seq_len=2048), total_slots=1)
    srv = TTMXHTTPServer(("127.0.0.1", 0), engine, tok, "fake", **options)
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(path: str, body: Optional[Dict[str, Any]] = None) -> Any:
        """(HTTP status, efforts that reached the prompt, answer)"""
        tok.efforts.clear()
        url = f"http://127.0.0.1:{srv.server_address[1]}/{path}"
        request = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=60.0) as r:
                return r.status, list(tok.efforts), r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, list(tok.efforts), e.read().decode()

    try:
        yield call
    finally:
        srv.shutdown()
        engine.close()


def test_every_dialect() -> None:
    for options, default in (({}, "high"), ({"default_reasoning_effort": "low"}, "low")):
        with server(**options) as call:
            assert json.loads(call("props")[2])["default_generation_settings"]["reasoning_effort"] == default
            for path, body in DIALECTS.items():
                for stream in (False, True) if path != "responses" else (False,):
                    body = {**body, **({"stream": True} if stream else {})}
                    assert call(f"v1/{path}", body)[:2] == (200, [default]), (path, stream)
                    assert call(f"v1/{path}", {**body, "reasoning_effort": None})[:2] == (200, [default]), (path, stream)
                    for effort in ("low", "high", "max", "none", "medium"):
                        assert call(f"v1/{path}", {**body, "reasoning_effort": effort})[:2] == (200, [effort]), (path, stream, effort)
                for sent, effort in (("minimal", "low"), ("xhigh", "max")):
                    with contextlib.redirect_stderr(io.StringIO()) as log:
                        assert call(f"v1/{path}", {**body, "reasoning_effort": sent})[:2] == (200, [effort]), (path, sent)
                    assert f"reasoning_effort {sent} -> {effort}\n" in log.getvalue(), log.getvalue()
                for wrong in ("ultra", "HIGH", "", 3, True, ["high"]):
                    status, efforts, text = call(f"v1/{path}", {**body, "reasoning_effort": wrong})
                    assert status == 400 and not efforts and "low, high, max, none, medium" in text, (path, wrong, status, text)


def test_what_the_model_reads() -> None:
    with tempfile.TemporaryDirectory() as folder:
        tok = small_tokenizer(folder)
        for effort in ("high", "none", "medium"):
            ids = tok.format_chat(ASK, reasoning_effort=effort)
            start, end = ids.index(tok.MODEL_SETTINGS_START), ids.index(tok.MODEL_SETTINGS_END)
            assert tok.decode(ids[start + 1 : end]) == json.dumps({"reasoning_effort": effort})


def test_the_server_option() -> None:
    def started_with(*flags: str, **env: str) -> str:
        seen: List[str] = []
        clean = {k: v for k, v in os.environ.items() if not k.startswith("TTMX_")}
        with patch.dict(os.environ, {**clean, **env}, clear=True), \
                patch.object(cli, "serve_in_process", lambda *a, **k: seen.append(k["default_reasoning_effort"]) or 0), \
                contextlib.redirect_stderr(io.StringIO()):
            cli.main(["serve", "--backend", "fake", "--in-process", "--max-seq-len", "4096", *flags])
        return seen[0]

    assert started_with() == "high"
    assert started_with(TTMX_REASONING_EFFORT="low") == "low"
    assert started_with("--reasoning-effort", "max", TTMX_REASONING_EFFORT="low") == "max"
    for flags, env in ((("--reasoning-effort", "much"), {}), ((), {"TTMX_REASONING_EFFORT": "much"})):
        try:
            started_with(*flags, **env)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("a wrong effort must stop the start")


def main() -> int:
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print(f"PASS {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
