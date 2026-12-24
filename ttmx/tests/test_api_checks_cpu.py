#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Whatever a client sends, it gets an answer in the format of its API, the model sees only valid token ids, and the next
request works. A client that leaves frees its slot at once. Against the real HTTP server with both engines and a fake model."""
from __future__ import annotations

import contextlib
import copy
import http.client
import io
import json
import os
import random
import socket
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
from unittest.mock import patch

from ttmx.api import server as server_module
from ttmx.api.server import EngineClient, InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.core.interfaces import SamplingConfig
from ttmx.tests.steady import until

COMPLETIONS, CHAT, MESSAGES, RESPONSES = PATHS = ("/v1/completions", "/v1/chat/completions", "/v1/messages", "/v1/responses")
HELLO = [{"role": "user", "content": "hello"}]
IDS = {"prompt_token_ids": [300, 301, 302], "max_tokens": 5}
VALID: Dict[str, Dict[str, Any]] = {
    COMPLETIONS: IDS,
    CHAT: {"messages": HELLO, "max_tokens": 5},
    MESSAGES: {"messages": HELLO, "max_tokens": 5},
    RESPONSES: {"input": "hello", "max_output_tokens": 5},
}
VOCABULARY, BROKEN = 262144, 177_777  # a prompt with BROKEN raises in the model


class Model(FakeModelAdapter):
    """Fails like a device for a token id without an embedding, and slowly enough to leave during an answer."""

    seen_bad: List[int] = []
    broken = False  # every request fails from now on, as when a guard finds the device's memory in another state

    def __init__(self, step_s: float = 0.0, **kw: Any) -> None:
        super().__init__(max_seq_len=4096, **kw)
        self.step_s = step_s

    def look(self, ids: Any) -> None:
        self.seen_bad += [t for t in ids if not 0 <= t < VOCABULARY]
        if BROKEN in ids or self.broken:
            raise RuntimeError("no such\ntrace")  # two lines, as tt-metal's errors have

    def prefill_chunk(self, slot, token_ids, *a, **kw):
        self.look(token_ids)
        return super().prefill_chunk(slot, token_ids, *a, **kw)

    def decode_step(self, cmd):
        self.look(cmd.token_ids)
        time.sleep(self.step_s)
        return super().decode_step(cmd)


class Thinks(FakeTokenizer):
    """The whole answer is hidden thinking."""

    THINK_START, THINK_END = -1, -2

    def stream_text(self):
        return super().stream_text()


@contextlib.contextmanager
def serve(engine: Any, tok: Any = None, **options: Any) -> Iterator[Tuple[str, int]]:
    srv = TTMXHTTPServer(("127.0.0.1", 0), engine, tok or FakeTokenizer(), model_name="fake", **options)
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        yield srv.server_address[:2]
    finally:
        srv.shutdown()
        engine.close()


def behind_the_protocol(step_s: float = 0.0) -> EngineClient:
    code = ("import sys; from ttmx.tests.test_api_checks_cpu import Model; from ttmx.api.protocol import run_protocol_loop; "
            f"run_protocol_loop(Model({step_s}), sys.stdin, sys.stdout)")
    with patch.object(sys, "stderr", open(os.devnull, "w")):
        return EngineClient([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, ready_timeout_s=60.0)


def engines(step_s: float = 0.0) -> Iterator[Any]:
    yield InProcessEngine(Model(step_s), total_slots=8)
    yield InProcessEngine(Model(step_s), total_slots=1)
    yield behind_the_protocol(step_s)


def ask(at: Tuple[str, int], path: str, body: Any, headers: Optional[Dict[str, str]] = None, conn: Optional[http.client.HTTPConnection] = None) -> Tuple[int, bytes]:
    own = conn or http.client.HTTPConnection(*at, timeout=30.0)
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    own.putrequest("POST", path)
    headers = {"Content-Type": "application/json", "Content-Length": str(len(raw)), **(headers or {})}
    for k, v in headers.items():
        if v is not None:
            own.putheader(k, v)
    own.endheaders()
    with contextlib.suppress(BrokenPipeError, ConnectionResetError):  # refused before it was sent: the answer is there
        own.send(raw)
    resp = own.getresponse()
    out = resp.status, resp.read()
    if conn is None:
        own.close()
    return out


def well_formed(path: str, status: int, raw: bytes) -> str:
    """The error message, or "" of an answer."""
    if status == 200:
        if raw.startswith((b"data: ", b"event: ")):
            events = [json.loads(line[6:]) for line in raw.split(b"\n") if line.startswith(b"data: {")]
            assert events and (raw.endswith(b"data: [DONE]\n\n") or events[-1]["type"] in ("message_stop", "error")), raw[-300:]
            return next((e["error"]["message"] for e in events if "error" in e), "")
        assert json.loads(raw)["usage"], raw
        return ""
    data = json.loads(raw)
    assert (data.get("type") == "error") == (path == MESSAGES), data
    assert data["error"]["message"] and data["error"]["type"], data
    assert path == MESSAGES or data["error"]["code"] == status, data
    return data["error"]["message"]


def works(at: Tuple[str, int]) -> None:
    status, raw = ask(at, COMPLETIONS, IDS)
    assert status == 200, raw
    assert json.loads(raw)["token_ids"] == works.want, raw


def test_token_ids() -> None:
    for engine in engines():
        with serve(engine) as at:
            for path in (COMPLETIONS, CHAT):
                for bad, where in ((-1, 2), (VOCABULARY, 0), (10**9, 1), (10**400, 1)):
                    ids = [300, 301, 302]
                    ids[where] = bad
                    for stream in (False, True):
                        raw = json.dumps({"prompt_token_ids": ids, "max_tokens": 3, "stream": stream}).encode()
                        status, answer = ask(at, path, raw)
                        assert status == 400 and f"at position {where} of" in well_formed(path, status, answer), (status, answer)
            assert ask(at, COMPLETIONS, {"prompt_token_ids": [0, VOCABULARY - 1], "max_tokens": 3})[0] == 200
            works(at)
    # a tokenizer that is wrong, and the engine alone
    engine = InProcessEngine(Model(), total_slots=8)
    with patch.object(FakeTokenizer, "format_chat", lambda *a, **k: [1, VOCABULARY, 2]), serve(engine) as at:
        assert ask(at, CHAT, VALID[CHAT])[0] == 400
        for prompt, guess in (([5, -7], None), ([5, 6], VOCABULARY)):
            try:
                list(engine.generate(prompt, 3, guess=guess))
            except server_module.AdmissionRejectedError as exc:
                assert exc.status_code == 400
            else:
                raise AssertionError((prompt, guess))
    assert not Model.seen_bad, Model.seen_bad


def test_the_line_protocol_checks_by_itself() -> None:
    engine = behind_the_protocol()
    try:
        def say(line: str) -> str:
            engine.proc.stdin.write(line + "\n")
            engine.proc.stdin.flush()
            for answer in engine.proc.stdout:
                if answer.startswith(("DONE ", "ERR ")):
                    return answer.strip()

        for line, want in (
                ("GEN 3 5,6,262144", "at position 2"), ("GEN 3 5,-6,7", "at position 1"), ("GEN 0 5,6", "at least 1"), ("GEN 3 guess=300000 5,6", "the guess"),
                ("GEN 3 temp=nan 5,6", "finite"), ("GEN 3 min_p=inf 5,6", "finite"), ("GEN 3 5", "at least 2"), (f"GEN 3 5,{BROKEN}", "no such trace")):
            got = say(line)
            assert got.startswith("ERR ") and want in got, (line, got)
        assert say("GEN 3 5,6").startswith("DONE 3 ")
    finally:
        engine.close()


WRONG: Tuple[Tuple[str, Any], ...] = tuple(
    (key, value) for key, values in {
        "max_tokens": ("x", 0, -3, 1.5, True, [], 10**30), "temperature": ("hot", -1, 1e9, True, {}, 10**400), "top_p": ("x", -0.1, 1.1, False),
        "min_p": ("x", 2, []), "top_k": ("x", -2, 1.0, True, 10**20), "seed": ("x", 1.5, True, 1 << 64), "spec_k": ("x", 99, -2, True),
        "stream": ("yes", 1), "prefix_reuse": ("no", 0), "model": (5,)}.items() for value in values)


def test_wrong_values() -> None:
    engine = InProcessEngine(Model(), total_slots=8)
    with serve(engine) as at:
        for path in PATHS:
            for key, value in WRONG:
                key = "max_output_tokens" if (path, key) == (RESPONSES, "max_tokens") else key
                status, raw = ask(at, path, {**VALID[path], key: value})
                assert status == 400 and key in well_formed(path, status, raw), (path, key, value, status, raw)
            for text in ("NaN", "Infinity", "-Infinity", "1e999"):
                raw = json.dumps({**VALID[path], "temperature": "?"}).replace('"?"', text).encode()
                status, answer = ask(at, path, raw)
                assert status == 400 and well_formed(path, status, answer), (path, text, answer)
            for body in (b"[1, 2]", b"5", b"null", b"", b"{", b"\xff\xfe", b"[" * 200_000, b'{"a":' * 100_000):
                status, raw = ask(at, path, body)
                assert status == 400 and well_formed(path, status, raw), (path, body[:20], raw)
            assert ask(at, path, {**VALID[path], "temperature": None, "seed": None, "stream": None})[0] == 200  # null: left out
            for headers, want in (({"Content-Length": None}, 411), ({"Content-Length": "x"}, 411), ({"Content-Length": "-5"}, 411),
                                  ({"Content-Length": str(10**15)}, 413), ({"Content-Length": None, "Transfer-Encoding": "chunked"}, 411)):
                status, raw = ask(at, path, VALID[path], headers)
                assert status == want and well_formed(path, status, raw), (path, headers, status, raw)
        for path, body in (
                (COMPLETIONS, {"prompt": 5}), (COMPLETIONS, {"prompt": [1, 2]}), (COMPLETIONS, {"prompt": ""}), (COMPLETIONS, {}), (COMPLETIONS, {"prompt_token_ids": 7}),
                (COMPLETIONS, {"prompt_token_ids": ["a", 3]}), (COMPLETIONS, {"prompt_token_ids": [True, 3]}), (COMPLETIONS, {"prompt_token_ids": [3.0, 3]}),
                (CHAT, {}), (CHAT, {"messages": "hello"}), (CHAT, {"messages": []}), (CHAT, {"messages": [5]}), (CHAT, {"messages": [{"role": 5, "content": "x"}]}),
                (CHAT, {"messages": [{"role": "user", "content": 5}]}), (CHAT, {"messages": [{"role": "user", "content": [5]}]}),
                (MESSAGES, {"messages": HELLO, "system": 5}), (MESSAGES, {"messages": {}}), (RESPONSES, {"input": 5}), (RESPONSES, {"input": "x", "instructions": 5}),
                (RESPONSES, {"input": "x", "stream": True})):
            status, raw = ask(at, path, body)
            assert status == 400 and well_formed(path, status, raw), (path, body, status, raw)
        big = b'{"prompt": "' + b"a" * (server_module.MAX_BODY_BYTES + 1) + b'"}'
        assert ask(at, COMPLETIONS, big)[0] == 413
        parts = [{"role": "user", "content": [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]}]
        same = [json.loads(ask(at, CHAT, {"messages": m, "max_tokens": 5})[1])["token_ids"] for m in (HELLO, parts)]
        assert same[0] == same[1], "text parts are not joined"
        assert ask(at, "/admin/tenants/x/evict", b"", {"Content-Length": None})[0] == 200
        assert ask(at, CHAT, b'{"max_tokens": 2, "messages": [{"role": "user", "content": "cut \\ud83d emoji"}]}')[0] == 200
        with patch.object(FakeTokenizer, "encode_text", lambda *a: exec("raise ValueError('Regex error')")):
            assert ask(at, COMPLETIONS, {"prompt": " "})[0] == 400
        works(at)


def test_a_body_that_does_not_come() -> None:
    engine = InProcessEngine(Model(), total_slots=8)
    with serve(engine) as at, patch.object(server_module, "BODY_TIMEOUT_S", 0.3):
        with socket.create_connection(at, timeout=10.0) as sock:
            sock.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 50\r\n\r\n{")
            assert sock.recv(100).startswith(b"HTTP/1.1 400 ")
        works(at)


def test_the_models_defaults() -> None:
    """A request that says nothing about sampling gets the model's defaults, and one that does keeps what it says."""
    used: List[Tuple[Any, ...]] = []

    class Sampled(Model):
        def prefill_chunk(self, slot, token_ids, start_pos, block_table, sampling, **kw):
            used.append((sampling.temperature, sampling.top_p, sampling.top_k, sampling.min_p))
            return super().prefill_chunk(slot, token_ids, start_pos, block_table, sampling, **kw)

    defaults = SamplingConfig(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0)
    for options, want in (({}, (0.0, 1.0, 0, 0.005)), ({"default_sampling": defaults}, (1.0, 0.95, 64, 0.0))):
        with serve(InProcessEngine(Sampled(), total_slots=1), **options) as at:
            for path in PATHS:
                for body, expected in (({}, want), ({"temperature": 0.5, "top_k": 3}, (0.5, want[1], 3, want[3]))):
                    used.clear()
                    assert ask(at, path, {**VALID[path], **body})[0] == 200
                    assert set(used) == {expected}, (path, body, used)


def test_a_kept_connection_is_as_fast() -> None:
    with serve(InProcessEngine(Model(), total_slots=8)) as at:
        conn, ms = http.client.HTTPConnection(*at, timeout=60.0), []
        for _ in range(41):
            t0 = time.perf_counter()
            assert ask(at, COMPLETIONS, IDS, conn=conn)[0] == 200
            ms.append((time.perf_counter() - t0) * 1e3)
        # 41 when the body waits for the header to be acknowledged. Other programs can slow down many, but not nearly all.
        assert sorted(ms[10:])[5] < 20.0, ms


def test_many_connect_at_once() -> None:
    """All get through although the server, busy with something else, accepts nobody for a while."""
    srv = TTMXHTTPServer(("127.0.0.1", 0), InProcessEngine(Model(), total_slots=1), FakeTokenizer(), model_name="fake")
    clients = []
    try:
        for _ in range(100):
            clients.append(socket.create_connection(srv.server_address, timeout=0.5))
    finally:
        for client in clients:
            client.close()
        srv.server_close()
        srv.engine.close()


def test_engine_errors() -> None:
    for engine in engines():
        with serve(engine) as at, contextlib.redirect_stderr(io.StringIO()):
            for path in PATHS:
                with patch.object(FakeTokenizer, "format_chat", lambda *a, **k: [5, BROKEN, 6]):
                    body = {**VALID[path], **({"prompt_token_ids": [5, BROKEN, 6]} if path == COMPLETIONS else {})}
                    for stream in (False, True) if path != RESPONSES else (False,):
                        status, raw = ask(at, path, {**body, "stream": stream})
                        assert status == (200 if stream else 500) and "trace" in well_formed(path, status, raw), (path, stream, status, raw)
                works(at)


def health(at: Tuple[str, int]) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection(*at, timeout=30.0)
    conn.request("GET", "/health")
    resp = conn.getresponse()
    out = resp.status, json.loads(resp.read())
    conn.close()
    return out


def get(at: Tuple[str, int], path: str) -> str:
    conn = http.client.HTTPConnection(*at, timeout=30.0)
    conn.request("GET", path)
    out = conn.getresponse().read().decode()
    conn.close()
    return out


def test_slots_and_times() -> None:
    for engine, slots in ((InProcessEngine(Model(step_s=0.01), total_slots=8), 8), (InProcessEngine(Model(step_s=0.01), total_slots=1), 1)):
        with serve(engine) as at:
            asked = min(slots, 2)
            users = [threading.Thread(target=ask, args=(at, COMPLETIONS, {**IDS, "max_tokens": 200})) for _ in range(asked)]
            for u in users:
                u.start()
            until(lambda: get(at, "/slots").count('"busy"') == asked)
            states = [s["state"] for s in json.loads(get(at, "/slots"))["slots"]]
            assert len(states) == slots and states.count("busy") == asked, states
            status = json.loads(get(at, "/admin/status"))
            assert (status["active_slots"], status["free_slots"]) == (asked, slots - asked) and f"ttmx_active_slots {asked}\n" in get(at, "/metrics"), status
            for u in users:
                u.join()
            whole = json.loads(ask(at, COMPLETIONS, IDS)[1])["timings"]
            last = [json.loads(line[6:]) for line in ask(at, CHAT, {**VALID[CHAT], "stream": True})[1].decode().splitlines() if line.startswith("data: {")][-1]
            for timings in (whole, last["timings"]):
                assert timings["slot_was_free"] and 0 <= timings["slot_ms"] <= timings["prefill_start_ms"] <= timings["prefill_end_ms"], timings
                assert timings["failed_guess"] is False and timings["passed_by"] == 0


def test_health() -> None:
    poisoned = {"prompt_token_ids": [5, BROKEN, 6], "max_tokens": 3}
    for slots in (8, 1):
        model = Model()
        engine = InProcessEngine(model, total_slots=slots)
        with serve(engine) as at, patch.object(server_module, "PROBE_AGAIN_S", 0.0):
            for _ in range(5):  # one client's prompt that always fails is no reason to start the server again
                assert ask(at, COMPLETIONS, poisoned)[0] == 500
            assert health(at)[0] == 200
            works(at)
            model.broken = True
            for i in range(3):
                assert health(at)[0] == 200, "it has not tried often enough to know"
                assert ask(at, COMPLETIONS, {**IDS, "stream": i == 1})[0] == (200 if i == 1 else 500)
            status, body = health(at)
            assert status == 503 and body["status"] == "failing" and "no such" in body["problem"], (status, body)
            model.broken = False
            assert health(at)[0] == 200, "it serves again, but does not say so"
            works(at)
            with patch.object(server_module, "STUCK_S", 0.5), patch.object(server_module, "STUCK_LONE_S", 0.5):
                model.hold()
                asking = threading.Thread(target=ask, args=(at, COMPLETIONS, IDS))
                asking.start()
                until(lambda: health(at)[0] == 503)
                status, body = health(at)
                assert status == 503 and "nothing has moved" in body["problem"], (status, body)
                model.release()
                asking.join()
                assert health(at)[0] == 200
    engine = InProcessEngine(Model(), total_slots=8)
    with serve(engine) as at, patch.object(InProcessEngine, "_execute_batched_decode_turn", side_effect=SystemExit):
        threading.Thread(target=leave, args=(at, COMPLETIONS, IDS, 0.5, False)).start()
        engine._worker.join(60.0)
        assert "scheduler" in health(at)[1]["problem"]
    engine = behind_the_protocol()
    with serve(engine) as at:
        assert health(at)[0] == 200
        engine.proc.kill()
        engine.proc.wait()
        assert "process has ended" in health(at)[1]["problem"]


def leave(at: Tuple[str, int], path: str, body: Dict[str, Any], after: Union[float, threading.Event], reset: bool) -> None:
    """Ask, and hang up after some seconds or at an event."""
    raw = json.dumps(body).encode()
    with socket.create_connection(at, timeout=10.0) as sock:
        sock.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(raw)}\r\n\r\n".encode() + raw)
        after.wait(60.0) if isinstance(after, threading.Event) else time.sleep(after)
        if reset:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")


def test_clients_that_leave() -> None:
    long = {"max_tokens": 3900}
    for engine in engines(step_s=0.01):  # the whole answer would take 39 s
        with serve(engine, Thinks()) as at:
            for path, more in ((COMPLETIONS, {}), (CHAT, {}), (MESSAGES, {}), (MESSAGES, {"stream": True}), (RESPONSES, {"max_output_tokens": 3900})):
                for reset in (False, True):
                    leave(at, path, {**VALID[path], **(long if path != RESPONSES else {}), **more}, 0.2, reset)
                    t0 = time.monotonic()
                    works(at)  # with one slot it waits for the one before
                    until(lambda: idle(engine))
                    assert time.monotonic() - t0 < 20.0, (path, more, reset, type(engine).__name__, engine.total_slots)
    # in the queue, and in a prefill
    model = Model(step_s=0.01)
    engine = InProcessEngine(model, total_slots=2)
    with serve(engine) as at:
        def asking(leaves: threading.Event) -> threading.Thread:
            t = threading.Thread(target=leave, args=(at, COMPLETIONS, {**IDS, **long}, leaves, False))
            t.start()
            return t

        first, third, last = threading.Event(), threading.Event(), threading.Event()
        busy = [asking(first) for _ in range(2)]
        until(lambda: len(engine._sched.active) == 2)
        waiting = asking(third)
        until(lambda: engine._sched.queued_count == 1)
        third.set()
        waiting.join()
        until(lambda: engine._sched.queued_count == 0, "nobody noticed in the queue")
        assert len(engine._sched.active) == 2
        first.set()
        for t in busy:
            t.join()
        until(lambda: idle(engine))
        model.hold()
        waiting = asking(last)
        until(lambda: engine._sched.active)
        last.set()
        waiting.join()
        until(lambda: all(r.cancelled for r in list(engine._sched.active.values())), "nobody noticed during the prefill")
        assert engine._sched.active, "the prefill was not held"
        model.release()
        works(at)


def idle(engine: Any) -> bool:
    if getattr(engine, "_sched", None) is not None:
        return not engine._sched.active and engine._kv_pool.num_free_blocks == engine._kv_pool.num_blocks - 1
    return not engine.lock.locked()


JUNK: Tuple[Any, ...] = (
    None, True, False, 0, -1, 1, 2, 30, 1.5, -0.0, 1e-300, 10**9, 10**30, -(10**30), "", "x", "é\ud83d", "\0", "none", "NaN", [], [[]], {}, [None], [1, 2, 3], ["a"], [5, -1],
    [{}], [{"type": "text"}], [{"type": "text", "text": 5}], [{"role": "user"}], [{"role": "user", "content": None}], [{"role": None, "content": "x"}],
    [{"role": "user", "content": [{"type": "image_url"}]}], [{"role": "tool", "content": "x"}], {"include_usage": True}, {"text": "x"}, "a" * 5000)
KEYS = sorted({k for keys in (server_module._SUPPORTED_COMPLETIONS_KEYS, server_module._SUPPORTED_CHAT_KEYS, server_module._SUPPORTED_MESSAGES_KEYS,
                              server_module._SUPPORTED_RESPONSES_KEYS) for k in keys} | {"", "x", "é"})


def fuzzed(g: random.Random, path: str) -> bytes:
    body = json.loads(json.dumps(VALID[path]))
    for _ in range(g.randint(0, 2)):
        what = g.random()
        if what < 0.7:
            body[g.choice(list(body) or KEYS) if g.random() < 0.4 else g.choice(KEYS)] = copy.deepcopy(g.choice(JUNK))
        elif what < 0.8 and body:
            del body[g.choice(list(body))]
        elif isinstance(body.get("messages"), list) and body["messages"] and isinstance(body["messages"][0], dict):
            body["messages"].append({**body["messages"][0], g.choice(("role", "content", "x")): copy.deepcopy(g.choice(JUNK))})
    if g.random() < 0.4:
        body["stream"] = True
    raw = bytearray(json.dumps(body).encode())
    if g.random() < 0.2:  # broken bytes
        for _ in range(g.randint(1, 4)):
            at = g.randrange(len(raw))
            raw[at : at + g.randint(0, 3)] = g.choice((b"", b"\xff", b"NaN", b"{", b"]", b'"', b"1e999", b"\\u", b"\0", b"[" * 3000))
            raw = raw or bytearray(b" ")
    return bytes(raw)


def test_fuzz() -> None:
    for number, engine in enumerate(engines()):
        g, count = random.Random(number), {}
        with serve(engine) as at:
            conn = http.client.HTTPConnection(*at, timeout=30.0)  # kept open, so that a wrong length would shift all later answers
            for i in range(1500 if number < 2 else 400):
                path, kept = g.choice(PATHS), g.random() < 0.2
                raw = fuzzed(g, path)
                try:
                    status, answer = ask(at, path, raw, conn=conn if kept else None)
                    assert status in (200, 400), status
                    message = well_formed(path, status, answer)
                    assert status != 200 or not message, message
                except Exception as exc:
                    raise AssertionError(f"engine {number}, request {i}, {path}: {raw[:1000]!r}: {type(exc).__name__}: {exc}") from exc
                count[status] = count.get(status, 0) + 1
                if i % 20 == 0:
                    works(at)
            works(at)
            assert min(count.values()) > 50 and len(count) == 2, count
            until(lambda: idle(engine), "something is left of a request")
    assert not Model.seen_bad, Model.seen_bad


def main() -> int:
    engine = InProcessEngine(FakeModelAdapter(max_seq_len=4096), total_slots=1)
    works.want = [v for k, v in engine.generate(IDS["prompt_token_ids"], IDS["max_tokens"]) if k == "tok"]
    engine.close()
    for test in (test_token_ids, test_the_line_protocol_checks_by_itself, test_wrong_values, test_a_body_that_does_not_come, test_a_kept_connection_is_as_fast, test_many_connect_at_once, test_engine_errors, test_slots_and_times, test_health,
                 test_clients_that_leave, test_fuzz):
        t0 = time.monotonic()
        with contextlib.redirect_stderr(io.StringIO()):
            test()
        print(f"PASS {test.__name__} ({time.monotonic() - t0:.0f} s)", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
