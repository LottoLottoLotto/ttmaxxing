#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""An hour of mixed use of a running multi-slot server. Nothing may leak, hang, fail, slow down or change an answer.

    run_soak_http.py --base-url http://127.0.0.1:8019 --out raw/soak [--minutes 60] [--seed 1] [--pid <server>]

The time is cut into rounds of about four minutes. In each, 1 to 8 users arrive and leave at random; each does one of these
after the other, chosen by the seed:

  prompt    2 to 60,000 token ids, often the first part of one of six documents (`--huge` times in the run 200,000 ids, next to
            short prompts only)
  chat      two to four turns, or more turns of a chat of an earlier round, on all three chat endpoints, with every effort
  burst     two to eight prompts of 17 to 64 tokens at once, of which some leave
  leave     the client disconnects: in the middle of its request, before the first token, or after some tokens
  invalid   a request that must be refused with 400 or 404

A prompt of up to 2,048 tokens must get its first token within `--max-first-s` if a slot was free, whatever else is in prefill.
Half of the gaps between two tokens must stay below `--max-gap-ms`.

Greedy and sampled, streamed or not, with and without drafts and saved prefixes, max_tokens from 1 up. After each round the
server must be idle again: all KV blocks free, no slot lost, no program compiled, no step without its trace. Then two fixed
prompts are timed alone; their texts must stay the same, and their times must not rise. At the end a sample of all requests,
also of those that left, is repeated alone, without drafts and saved prefixes, and must give the same text.

A failure names the request, for example 7.u3.2.1: round 7, user 3, its session 2, request 1. Its body is in <out>/<name>.json,
and requests.jsonl has all requests. The same seed gives the same sessions; how they overlap depends on the server's speed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import statistics
import struct
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ttmx.core.scheduler import LONG_WAIT_S as LONG_PROMPT_BOUND_S  # noqa: E402
from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402
from ttmx.tests.arena_health import assert_arena_guard_active  # noqa: E402

COMPLETIONS, CHAT, MESSAGES, RESPONSES = "/v1/completions", "/v1/chat/completions", "/v1/messages", "/v1/responses"
EFFORTS = (None, "none", "minimal", "low", "medium", "high", "xhigh", "max")
WORDS = ("the river a stone of light table green number seven walks and under old paper why machine counts slowly every window "
         "open letter from north to code value list returns true while cold engine keeps small bridge over question answer").split()
SHORT = {"max_tokens": 4, "prompt_token_ids": [300, 301, 302]}
HELLO = [{"role": "user", "content": "hello"}]
INVALID: Tuple[Tuple[str, Any, int], ...] = (  # path, body, status
    (COMPLETIONS, b'{"prompt_token_ids": [300', 400),
    (COMPLETIONS, {**SHORT, "no_such_parameter": 1}, 400),
    (COMPLETIONS, {**SHORT, "n": 2}, 400),
    (COMPLETIONS, {**SHORT, "top_k": -5}, 400),
    (COMPLETIONS, {**SHORT, "max_tokens": 10**7}, 400),
    (COMPLETIONS, {**SHORT, "prompt_token_ids": [300]}, 400),
    (COMPLETIONS, {**SHORT, "prompt_token_ids": []}, 400),
    (COMPLETIONS, {**SHORT, "temperature": 1.0, "seed": "x"}, 400),
    (COMPLETIONS, {**SHORT, "stop": 5}, 400),
    (CHAT, {"messages": HELLO, "reasoning_effort": "huge"}, 400),
    (CHAT, {"messages": []}, 400),
    (CHAT, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, 400),
    (CHAT, {"messages": HELLO, "stream_options": 3}, 400),
    (MESSAGES, {"messages": []}, 400),
    (MESSAGES, {"messages": HELLO, "no_such_parameter": 1}, 400),
    (RESPONSES, {"input": []}, 400),
    (RESPONSES, {"input": "hello", "stream": True}, 400),
    ("/v1/nothing", SHORT, 404),
    (COMPLETIONS, [1, 2], 400),
    (COMPLETIONS, {**SHORT, "max_tokens": "x"}, 400),
    (COMPLETIONS, {**SHORT, "max_tokens": 0}, 400),
    (COMPLETIONS, {**SHORT, "temperature": "hot"}, 400),
    (COMPLETIONS, {**SHORT, "top_p": "x"}, 400),
    (COMPLETIONS, {**SHORT, "spec_k": "x"}, 400),
    (COMPLETIONS, {**SHORT, "prompt_token_ids": 7}, 400),
    (COMPLETIONS, {**SHORT, "prompt_token_ids": ["a", 3]}, 400),
    (CHAT, {"messages": "hello"}, 400),
    (COMPLETIONS, {**SHORT, "prompt_token_ids": [300, 10**9, 302]}, 400),
    (COMPLETIONS, {**SHORT, "prompt_token_ids": [300, 301, -1]}, 400),
)


class Leave(NamedTuple):
    """When a client disconnects: after this many seconds, or after this many pieces of text."""

    seconds: Optional[float] = None
    pieces: Optional[int] = None
    in_request: bool = False  # sends only half of its request
    reset: bool = False


class Call(threading.Thread):
    """One request. `start` it, `join` it."""

    def __init__(self, address: Tuple[str, int], name: str, kind: str, path: str, body: Any, *, tokens: int, leave: Optional[Leave] = None,
                 status: int = 200) -> None:
        super().__init__(daemon=True, name=name)
        self.address, self.kind, self.path, self.leave, self.expected = address, kind, path, leave, status
        self.raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.body: Dict[str, Any] = body if isinstance(body, dict) else {}
        self.prompt_tokens = tokens  # the server's own number once it has answered
        self.streamed = bool(self.body.get("stream"))
        self.max_tokens = int(self.body.get("max_tokens") or self.body.get("max_output_tokens") or 0) if status == 200 else 0
        self.status, self.error, self.finish = 0, "", ""
        self.text: Dict[str, str] = {}  # "thinking" and "answer"
        self.pieces: List[float] = []  # when each piece of text came
        self.t0, self.t1 = time.monotonic(), 0.0  # t1 is 0 until it is over
        self.completion_tokens = self.cached = 0
        self.waits: Dict[str, Any] = {}
        self.left = self.late = self.recorded = False
        self.slot_free = False  # when it was sent, a slot was, and KV blocks for it
        self.allowed = 0.0  # seconds to the first piece of text, or to the end if it is not streamed
        self._sock: Optional[socket.socket] = None

    @property
    def cost(self) -> float:
        """Seconds that the server may spend on it, generously."""
        return self.prompt_tokens / 200.0 + self.max_tokens * 0.1

    def hang_up(self) -> None:
        self.left, sock = True, self._sock
        if sock is not None:
            try:
                if self.leave is not None and self.leave.reset:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # the server was faster

    def run(self) -> None:
        self.t0, timer = time.monotonic(), None
        try:
            with socket.create_connection(self.address, timeout=30.0) as sock:
                self._sock = sock
                sock.settimeout(None)  # the watchdog hangs up a request that takes too long
                head = f"POST {self.path} HTTP/1.1\r\nHost: soak\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {len(self.raw)}\r\n\r\n"
                if self.leave is not None and self.leave.in_request:
                    sock.sendall(head.encode() + self.raw[: len(self.raw) // 2])
                    self.hang_up()
                    return
                if self.leave is not None and self.leave.seconds is not None:
                    timer = threading.Timer(self.leave.seconds, self.hang_up)
                    timer.daemon = True
                    timer.start()
                sock.sendall(head.encode() + self.raw)
                with sock.makefile("rb") as answer:
                    self._read(answer)
        except Exception as exc:
            if not self.left:
                self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if timer is not None:
                timer.cancel()
            self._sock, self.t1 = None, time.monotonic()

    def _read(self, answer: Any) -> None:
        first = answer.readline().split()
        if len(first) < 2:
            raise RuntimeError("the server closed the connection without an answer")
        self.status = int(first[1])
        while answer.readline().strip():
            pass
        if self.status != 200 or not self.streamed:
            data = json.loads(answer.read())
            if self.status == 200:
                self._whole(data)
            else:
                self.error = json.dumps(data)[:300]
            return
        for line in answer:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(f"error in the stream: {event['error']}")
            self._event(event)
            if self.leave is not None and self.leave.pieces is not None and len(self.pieces) >= self.leave.pieces:
                self.hang_up()
                return
        if not self.finish:
            raise RuntimeError("the stream ended without a finish reason")

    def _add(self, part: str, text: Optional[str]) -> None:
        if text:
            self.text[part] = self.text.get(part, "") + text
            self.pieces.append(time.monotonic())

    def _usage(self, usage: Dict[str, Any]) -> None:
        self.prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", self.prompt_tokens)))
        self.completion_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)))
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        self.cached = int(usage.get("cache_read_input_tokens", details.get("cached_tokens", 0)))

    def _event(self, event: Dict[str, Any]) -> None:
        if self.path == MESSAGES:
            self._add("answer", (event.get("delta") or {}).get("text"))
            if event["type"] == "message_delta":
                self.finish = event["delta"]["stop_reason"]
                self._usage(event["usage"])
            return
        choice = event["choices"][0]
        delta = choice.get("delta") or {}
        self._add("thinking", delta.get("reasoning_content"))
        self._add("answer", delta.get("content") or choice.get("text"))
        if choice.get("finish_reason"):
            self.finish = choice["finish_reason"]
            self._usage(event["usage"])
            self._waits(event.get("timings"))

    def _waits(self, timings: Optional[Dict[str, Any]]) -> None:
        """What the server says about the time before the first token; only the chat and completion answers have it."""
        self.waits = {k: timings[k] for k in WAITS if k in timings} if timings else {}

    def _whole(self, data: Dict[str, Any]) -> None:
        self._usage(data["usage"])
        if self.path == MESSAGES:
            self.text = {"thinking" if b["type"] == "thinking" else "answer": b.get("thinking") or b.get("text") or "" for b in data["content"]}
            self.finish = data["stop_reason"]
        elif self.path == RESPONSES:
            self.text, self.finish = {"answer": data["output_text"]}, data["status"]
        else:
            choice = data["choices"][0]
            message = choice.get("message") or {}
            self.text = {"thinking": message.get("reasoning_content") or "", "answer": message.get("content") or choice.get("text") or ""}
            self.finish = choice["finish_reason"]
            self._waits(data.get("timings"))

    def summary(self, start: float) -> Dict[str, Any]:
        options = {k: v for k, v in self.body.items() if k not in ("prompt_token_ids", "messages", "input", "system", "instructions", "model")}
        return {"name": self.name, "kind": self.kind, "path": self.path, "at": round(self.t0 - start, 3), "seconds": round(self.t1 - self.t0, 3),
                "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens, "cached": self.cached, "status": self.status,
                "finish": self.finish, "left": self.left, "first_ms": round((self.pieces[0] - self.t0) * 1e3, 1) if self.pieces else None,
                "error": self.error, **self.waits, **options}


def memory_of(pid: int) -> Dict[str, float]:
    """MiB of host memory and the threads of a process and all its children."""
    parents = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                parents[int(entry)] = int(Path(f"/proc/{entry}/stat").read_text().rsplit(")", 1)[1].split()[1])
            except OSError:
                continue  # it has ended
    family = {pid}
    while more := {p for p, parent in parents.items() if parent in family} - family:
        family |= more
    out = {"mib": 0.0, "threads": 0.0}
    for p in family:
        try:
            status = dict(line.split(":", 1) for line in Path(f"/proc/{p}/status").read_text().splitlines())
        except OSError:
            if p == pid:
                raise
            continue
        out["mib"] += int(status.get("VmRSS", "0 kB").split()[0]) / 1024
        out["threads"] += int(status["Threads"])
    return out


def find_server(port: int) -> int:
    """The process whose command line has `serve` and the port. A container's processes show here as well."""
    found = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                words = Path(f"/proc/{entry}/cmdline").read_bytes().decode(errors="replace").split("\0")
                if "serve" in words and (str(port) in words or f"--port={port}" in words) and "python" in words[0]:
                    found[int(entry)] = int(Path(f"/proc/{entry}/stat").read_text().rsplit(")", 1)[1].split()[1])
            except OSError:
                continue
    top = [pid for pid, parent in found.items() if parent not in found]
    if len(top) != 1:
        raise SystemExit(f"found {len(top)} server processes for port {port}: give the server's --pid (or --pid 0 to skip its memory)")
    return top[0]


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * len(values)))], 1) if values else None


WAITS = ("slot_was_free", "slot_ms", "passed_by", "prefill_start_ms", "prefill_end_ms", "turns_waited", "long_turns_waited", "failed_guess")
LONG_WAIT_S = 3.0  # of a prompt up to 2,048 tokens: from here on the report names the reason
MANY_GAPS = 500  # so many make a median that counts


class Slot(NamedTuple):
    """Seconds: when a prompt came, had a slot, and was prefilled."""

    came: float
    got: float
    prefilled: float
    long: bool
    call: Any


def unfair_slots(calls: Sequence[Any], margin: float = 1.0) -> List[Tuple[str, List[Any]]]:
    """Slots that long prompts (more than one chunk) got too soon or too late, by what the answers say about their waits:
    a second long one before short ones that waited, or short ones without end before a long one. `margin`: seconds by which
    the clocks of client and server, and one turn of the engine, may move things."""
    slots = []
    for c in calls:
        if c.waits.get("slot_ms") is not None and c.waits.get("prefill_end_ms") is not None:
            slots.append(Slot(c.t0, c.t0 + c.waits["slot_ms"] / 1e3, c.t0 + c.waits["prefill_end_ms"] / 1e3, len(CHUNKS.split(c.cached, c.prompt_tokens)) > 1, c))
    long, short, faults = [s for s in slots if s.long], [s for s in slots if not s.long], []
    for one in long:
        busy = [o for o in long if o is not one and o.got < one.got - margin and o.prefilled > one.got + margin]
        waited = [s for s in short if s.came < one.got - margin and s.got > one.got + margin]
        if busy and waited and one.got - one.came < LONG_PROMPT_BOUND_S:
            faults.append((f"a second long prompt got a slot before {len(waited)} short ones that waited", [one.call, busy[0].call, *(s.call for s in waited)]))
        passed = [s.got for s in short if one.came + margin < s.came and s.got < one.got - margin]
        if passed:
            since = max([min(passed), *(o.got for o in long if o.got < one.got - margin)]) + LONG_PROMPT_BOUND_S + margin
            late = sum(t > since for t in passed)
            if late > 4:  # so many may pass a request whose KV blocks do not fit yet
                faults.append((f"{late} short prompts still passed a long one after its {LONG_PROMPT_BOUND_S:.0f} s", [one.call]))
    return faults


class Soak:
    def __init__(self, base_url: str, seed: int, seconds: float, out: Path, *, round_seconds: float = 240.0, shortest: int = 2, longest: int = 60_000, most_tokens: int = 800,
                 huge: int = 3, huge_tokens: int = 200_000, patience: float = 120.0, pause: float = 3.0, repeat: int = 80, max_growth_mib: float = 300.0,
                 max_drift: float = 0.10, max_first_s: float = 5.0, max_gap_ms: float = 100.0, memory: Optional[Callable[[], Dict[str, float]]] = None) -> None:
        host, port = base_url.split("//")[-1].rstrip("/").split(":")
        self.address, self.seed, self.seconds, self.out, self.shortest = (host, int(port)), seed, seconds, out, shortest
        self.round_seconds, self.longest, self.most_tokens, self.huge, self.huge_tokens = min(round_seconds, seconds), longest, most_tokens, huge, huge_tokens
        self.patience, self.pause, self.repeat = patience, pause, repeat
        self.max_growth_mib, self.max_drift, self.max_first_s, self.max_gap_ms, self.memory = max_growth_mib, max_drift, max_first_s, max_gap_ms, memory
        self.calls: List[Call] = []
        self.failures: List[Dict[str, Any]] = []
        self.idle: List[Dict[str, Any]] = []  # one entry per round
        self.chats: Dict[int, List[Dict[str, Any]]] = defaultdict(list)  # by user, to come back to
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.start = time.monotonic()
        self.round, self.round_end, self.longest_now = 0, 0.0, longest
        out.mkdir(parents=True, exist_ok=True)
        self.log = (out / "requests.jsonl").open("w")
        self.first_health: Dict[str, Any] = {}
        self.slots = self.kv_blocks = 0
        self.probe_texts: Dict[str, Dict[str, str]] = {}

    # --- requests ---

    def get(self, path: str) -> Dict[str, Any]:
        with socket.create_connection(self.address, timeout=30.0) as sock:
            sock.sendall(f"GET {path} HTTP/1.1\r\nHost: soak\r\nConnection: close\r\n\r\n".encode())
            with sock.makefile("rb") as answer:
                head, _, body = answer.read().partition(b"\r\n\r\n")
        if b" 200 " not in head.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"{path}: {head[:100]!r}")
        return json.loads(body)

    def fail(self, what: str, calls: Sequence[Call] = (), **more: Any) -> None:
        with self.lock:
            self.failures.append({"what": what, "seed": self.seed, "minute": round((time.monotonic() - self.start) / 60, 1),
                                  "requests": [c.name for c in calls], **more})
            for c in calls if len(calls) == 1 else ():
                (self.out / f"{c.name}.json").write_text(json.dumps({"path": c.path, "body": c.body or c.raw.decode(errors="replace"), "got": c.text}))
            if len(self.failures) >= 30:
                self.stop.set()
        print(f"[soak] FAIL {json.dumps(self.failures[-1])[:1500]}", flush=True)

    def send(self, name: str, kind: str, path: str, body: Any, tokens: int = 0, leave: Optional[Leave] = None, status: int = 200) -> Call:
        call = Call(self.address, name, kind, path, body, tokens=tokens, leave=leave, status=status)
        self.launch([call])
        return call

    def launch(self, calls: Sequence[Call]) -> None:
        """A request may take as long as its own work and that of all requests before it."""
        with self.lock:
            work = sum(c.cost for c in self.calls if c.t1 == 0.0)
            running = [c for c in self.calls if c.t1 == 0.0]
            for i, call in enumerate(calls):
                tokens = sum(c.prompt_tokens + c.max_tokens for c in (*running, *calls[: i + 1]))  # they must fit the KV pool, too
                call.slot_free = len(running) + i < self.slots and tokens < 0.9 * 64 * self.kv_blocks
                work += call.cost
                call.allowed = self.patience + work
                self.calls.append(call)
        for call in calls:
            call.start()

    def stuck(self, call: Call) -> bool:
        now, pieces = time.monotonic(), call.pieces
        return now - pieces[-1] > self.patience if pieces else now - call.t0 > call.allowed

    def wait(self, call: Call) -> Call:
        """Until the request is over. One that takes too long is a failure, and ends the soak: its slot may never come back."""
        while call.is_alive():
            call.join(0.5)
            if call.is_alive() and self.stuck(call):
                call.late = True
                call.hang_up()
                self.stop.set()
                self.fail(f"stuck: no end after {time.monotonic() - call.t0:.0f} s, {len(call.pieces)} pieces of text", [call])
                call.join(10.0)
                break
        self.record(call)
        if not call.late:
            self.check(call)
        return call

    def record(self, call: Call) -> None:
        with self.lock:
            call.recorded = True
            self.log.write(json.dumps(call.summary(self.start)) + "\n")
            self.log.flush()

    def check(self, call: Call) -> None:
        if call.left:
            return
        if call.status >= 500 or call.status == 0 or (call.status == 200 and call.error):
            self.fail(f"HTTP {call.status}: {call.error}", [call])
        elif call.status != call.expected:
            self.fail(f"HTTP {call.status} instead of {call.expected}: {call.error}", [call])
        elif self.waited_too_long(call):
            self.fail(f"{call.prompt_tokens} tokens got their first token after {call.pieces[0] - call.t0:.1f} s, although a slot was free: the limit is "
                      f"{self.max_first_s:.1f} s. It waited {self.why(call)}", [call], at_the_same_time=self.next_to(call))
        elif call.status == 200 and not 1 <= call.completion_tokens <= call.max_tokens:
            self.fail(f"{call.completion_tokens} tokens, max_tokens={call.max_tokens}", [call])

    def waited_too_long(self, call: Call) -> bool:
        """A short prompt may wait for the chunk of a longer one that is running, not for its end. Only what the client sees
        counts: /v1/messages does not send the thinking."""
        return (call.kind in ("prompt", "chat", "burst", "leave") and call.slot_free and call.prompt_tokens <= 2048 and call.path != MESSAGES and
                bool(call.pieces) and call.pieces[0] - call.t0 > self.max_first_s)

    def why(self, call: Call) -> str:
        """What a request has waited for until its first token."""
        w, first = call.waits, (call.pieces[0] - call.t0) * 1e3
        if not w or w.get("prefill_start_ms") is None or w.get("prefill_end_ms") is None:
            return "the answer does not say"
        slot, start, end = w["slot_ms"] or 0.0, w["prefill_start_ms"], w["prefill_end_ms"]
        parts = {
            "for the running chunk and its blocks" if w["slot_was_free"] else "for a slot": slot, "for its turn": start - slot,
            "in prefill" + ", twice because the guessed token was wrong" * w["failed_guess"]: end - start, "after its prefill": first - end}
        return (", ".join(f"{ms / 1e3:.1f} s {what}" for what, ms in parts.items() if ms >= 100.0)
                + f"; {w['turns_waited']} turns of other prompts passed, {w['long_turns_waited']} of them long ones"
                + (f"; {w['passed_by']} short prompts that came later got a slot first" if w.get("passed_by") else ""))

    def long_waits(self) -> List[Dict[str, Any]]:
        out = [{"request": c.name, "prompt_tokens": c.prompt_tokens, "first_s": round(c.pieces[0] - c.t0, 1), "why": self.why(c)} for c in self.calls
               if c.streamed and c.pieces and c.path != MESSAGES and c.prompt_tokens <= 2048 and c.pieces[0] - c.t0 > LONG_WAIT_S]
        return sorted(out, key=lambda row: -row["first_s"])

    def next_to(self, call: Call) -> List[str]:
        with self.lock:
            return [c.name for c in self.calls if c is not call and c.t0 < (call.t1 or math.inf) and (c.t1 == 0.0 or c.t1 > call.t0)][:20]

    # --- what users do ---

    def options(self, g: random.Random, path: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {"max_output_tokens" if path == RESPONSES else "max_tokens": min(self.most_tokens, g.choice((1, 1, 2, 3, 8, 20, 64, 64, 150, 300, 600))), "temperature": 0.0}
        if g.random() < 0.5:
            out.update(temperature=g.choice((0.3, 0.7, 1.0, 1.3)), min_p=g.choice((0.0, 0.005, 0.05)), top_p=g.choice((1.0, 1.0, 0.9)), seed=g.randrange(1 << 30))
        if g.random() < 0.3:
            out["spec_k"] = g.choice((0, 1, 3))
        if g.random() < 0.2:
            out["prefix_reuse"] = False
        if g.random() < 0.1:
            out["stop_sequences" if path == MESSAGES else "stop"] = [g.choice(WORDS)]
        if path != RESPONSES and g.random() < 0.8:
            out["stream"] = True
        return out

    def ids(self, g: random.Random, n: int) -> List[int]:
        few = [g.randrange(1000, 60_000) for _ in range(min(n, 400))]  # words that come back, as in a text
        return [g.choice(few) for _ in range(n)]

    def length(self, g: random.Random) -> int:
        return round(math.exp(g.uniform(math.log(self.shortest), math.log(self.longest_now))))

    def prompt(self, name: str, g: random.Random, u: int) -> Iterator[Call]:
        if g.random() < 0.4:  # one of six documents that all users ask about
            text = random.Random(f"{self.seed}.document{g.randrange(6)}")
            document = self.ids(text, round(max(self.shortest, self.longest_now * text.uniform(0.2, 1.0))))
            ids = document[: round(len(document) * g.uniform(0.8, 1.0))] + self.ids(g, g.randint(1, 300))
        else:
            ids = self.ids(g, self.length(g))
        yield self.send(f"{name}.1", "prompt", COMPLETIONS, {"prompt_token_ids": ids, **self.options(g, COMPLETIONS)}, len(ids))

    def chat(self, name: str, g: random.Random, u: int) -> Iterator[Call]:
        mine = self.chats[u]
        if mine and g.random() < 0.4:
            chat = mine[g.randrange(len(mine))]
        else:
            chat = {"path": g.choice((CHAT, CHAT, MESSAGES, RESPONSES)), "effort": g.choice(EFFORTS), "messages": []}
            mine.append(chat)
            del mine[:-6]
        for turn in range(g.randint(2, 4)):
            words = self.length(g) // 2 if not chat["messages"] else g.randint(1, 60)
            asked = [*chat["messages"], {"role": "user", "content": " ".join(g.choice(WORDS) for _ in range(max(1, words)))}]
            tokens = sum(len(m["content"]) for m in asked) // 3
            if tokens > 1.5 * self.longest_now:
                return
            path, options = chat["path"], self.options(g, chat["path"])
            if chat["effort"] is not None:
                options["reasoning_effort"] = chat["effort"]
            call = self.send(f"{name}.{turn + 1}", "chat", path, {"input" if path == RESPONSES else "messages": asked, **options}, tokens)
            yield call
            if call.status != 200 or call.left:
                return
            chat["messages"] = [*asked, {"role": "assistant", "content": call.text.get("answer") or "ok"}]
            self.stop.wait(g.expovariate(1 / self.pause))

    def burst(self, name: str, g: random.Random, u: int) -> Iterator[Call]:
        calls = []
        for i in range(g.randint(2, 8)):
            n = g.randint(17, 64)
            leave = Leave(seconds=g.uniform(0.0, 0.4), reset=g.random() < 0.5) if g.random() < 0.25 else None
            calls.append(self.send(f"{name}.{i + 1}", "burst", COMPLETIONS, {"prompt_token_ids": self.ids(g, n), **self.options(g, COMPLETIONS)}, n, leave))
        yield from calls

    def leaving(self, name: str, g: random.Random, u: int) -> Iterator[Call]:
        n, when, reset = self.length(g), g.choice(("request", "prefill", "prefill", "answer", "answer")), g.random() < 0.5
        body = {"prompt_token_ids": self.ids(g, n), **self.options(g, COMPLETIONS)}
        if when == "answer":
            body.update(stream=True, max_tokens=min(self.most_tokens, g.choice((40, 200, 800))))
            leave = Leave(pieces=g.choice((1, 2, 5, 20)), reset=reset)
        else:
            leave = Leave(in_request=True, reset=reset) if when == "request" else Leave(seconds=math.exp(g.uniform(math.log(0.002), math.log(0.1 + n / 2500))), reset=reset)
        yield self.send(f"{name}.1", "leave", COMPLETIONS, body, n, leave)

    def refused(self, name: str, g: random.Random, u: int) -> Iterator[Call]:
        path, body, status = g.choice(INVALID)
        yield self.send(f"{name}.1", "invalid", path, body, status=status)

    def user(self, u: int, arrives: float, leaves: float) -> None:
        self.stop.wait(max(0.0, arrives - time.monotonic()))
        sessions = [self.prompt, self.prompt, self.chat, self.chat, self.burst, self.leaving, self.refused]
        random.Random(f"{self.seed}.{self.round}.u{u}").shuffle(sessions)
        n = 0
        while time.monotonic() < leaves and not self.stop.is_set():
            name = f"{self.round}.u{u}.{n + 1}"
            g = random.Random(f"{self.seed}.{name}")
            try:
                for call in sessions[n % len(sessions)](name, g, u):
                    self.wait(call)
                    if self.stop.is_set():
                        return
            except Exception as exc:  # of the soak itself
                self.fail(f"the soak failed in session {name}: {type(exc).__name__}: {exc}")
                self.stop.set()
                return
            n += 1
            self.stop.wait(g.expovariate(1 / self.pause))

    # --- one round ---

    def play(self, huge: bool) -> List[Call]:
        """All requests of one round, which are over when this returns."""
        g, t0, first = random.Random(f"{self.seed}.{self.round}"), time.monotonic(), len(self.calls)
        self.longest_now = min(self.longest, 4000) if huge else self.longest
        self.round_end = t0 + self.round_seconds
        threads = []
        for u in g.sample(range(1, 9), g.randint(1, 8)):
            arrives = t0 + g.uniform(0.0, 0.5) * self.round_seconds * bool(threads)  # one is there from the start
            leaves = min(self.round_end, arrives + g.uniform(0.3, 1.0) * self.round_seconds)
            threads.append(threading.Thread(target=self.user, args=(u, arrives, leaves), daemon=True))
        if huge:
            def one() -> None:
                n = self.huge_tokens
                self.wait(self.send(f"{self.round}.huge", "huge", COMPLETIONS, {"prompt_token_ids": self.ids(g, n), "max_tokens": 64, "temperature": 0.0, "stream": True}, n))
            threads.append(threading.Thread(target=one, daemon=True))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return self.calls[first:]

    def wait_idle(self, calls: Sequence[Call]) -> Dict[str, Any]:
        """/health of the idle server. What is left of requests whose clients have gone must not go on for long."""
        limit = time.monotonic() + self.patience
        while True:
            h = self.get("/health")
            free, total, saving = h["kv_blocks_free"], h["kv_blocks_total"], (h.get("prefix_cache") or {}).get("saving", 0)
            if free == total and not saving:
                return h
            if time.monotonic() > limit:
                self.fail(f"the server is not idle: {free} of {total} KV blocks are free, {saving} prefixes are being saved",
                          [c for c in calls if c.left] or calls)
                self.stop.set()
                return h
            time.sleep(0.05)

    COUNTERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {  # must not change during the soak
        "steps without their trace in a prefill": lambda h: h.get("mid_prefill_untraced_fallbacks"),
        "programs compiled by requests": lambda h: (h.get("prog_cache_guard") or {}).get("prefill_verified_entries"),
        "compiles that took DRAM": lambda h: (h.get("trace_arena") or {}).get("prog_cache_dram_events"),
        "persistent traces": lambda h: (h.get("trace_arena") or {}).get("active_traces"),
        "errors of saved prefixes": lambda h: (h.get("prefix_cache") or {}).get("errors"),
        "KV blocks": lambda h: h["kv_blocks_total"],
        "seconds of the start": lambda h: h["startup_s"],  # another number is another server
    }

    def check_idle(self, calls: Sequence[Call]) -> None:
        h = self.wait_idle(calls)
        if self.stop.is_set():
            return
        before = self.idle[-1]["health"] if self.idle else self.first_health
        for what, read in self.COUNTERS.items():
            if read(h) != read(before):
                self.fail(f"{what}: {read(before)} -> {read(h)}", calls)
        if h.get("trace_arena"):
            try:
                assert_arena_guard_active(h)
            except AssertionError as exc:
                self.fail(str(exc), calls)
        self.check_slots(int(h["total_slots"]), calls)
        entry = {"minute": round((time.monotonic() - self.start) / 60, 2), "round": self.round, "requests": len(calls), "probe": self.probe(),
                 "prefixes_mib": round(float((h.get("prefix_cache") or {}).get("used_gb", 0.0)) * 1e9 / 2**20)}
        if self.memory is not None:
            entry.update(self.memory())
        self.wait_idle([])
        print(f"[soak] idle after round {self.round}: {json.dumps(entry)}", flush=True)
        self.idle.append({**entry, "health": h})

    def check_slots(self, slots: int, calls: Sequence[Call]) -> None:
        """As many users as the server has slots must all get tokens at the same time."""
        for attempt in range(3):  # an answer may end after a few tokens
            g = random.Random(f"{self.seed}.{self.round}.slots{attempt}")
            users = [Call(self.address, f"{self.round}.slots{attempt}.{i + 1}", "slots", COMPLETIONS, {
                "prompt_token_ids": self.ids(g, 24), "max_tokens": 96, "temperature": 0.0, "spec_k": 0, "stream": True, "prefix_reuse": False}, tokens=24)
                for i in range(slots)]
            self.launch(users)
            for c in users:
                self.wait(c)
            if self.stop.is_set() or any(not c.pieces for c in users):
                return  # reported as a failed request
            last_start, first_end = max(users, key=lambda c: c.pieces[0]), min(users, key=lambda c: c.t1)
            if last_start.pieces[0] < first_end.t1:
                return
        self.fail(f"a slot is lost: with {slots} users at once, {last_start.name} got its first token only after {first_end.name} had ended", calls)
        self.stop.set()

    def probe(self) -> Dict[str, Dict[str, Optional[float]]]:
        """Two fixed prompts alone: the median time to the first token, and ms per token after it."""
        out = {}
        for n in (43, min(3000, self.longest)):
            body = {"prompt_token_ids": self.ids(random.Random(n), n), "max_tokens": 64, "temperature": 0.0, "stream": True, "prefix_reuse": False}
            calls = []
            for i in range(3):
                calls.append(self.wait(self.send(f"{self.round}.probe{n}.{i + 1}", "probe", COMPLETIONS, body, n)))
                if self.stop.is_set() or not calls[-1].pieces:
                    return out
                want = self.probe_texts.setdefault(str(n), calls[-1].text)
                if calls[-1].text != want:
                    self.fail(f"the fixed prompt of {n} tokens gives another text than at the start", [calls[-1]], expected=want["answer"][:200])
            first = statistics.median((c.pieces[0] - c.t0) * 1e3 for c in calls)
            each = [(c.pieces[-1] - c.pieces[0]) * 1e3 / (c.completion_tokens - 1) for c in calls if c.completion_tokens >= 16]
            out[str(n)] = {"first_ms": round(first, 2), "ms_per_token": round(statistics.median(each), 3) if each else None}
        return out

    # --- the end ---

    def sample(self) -> List[Call]:
        """Requests to repeat, of all kinds and sizes. The longest prompts are few, and each is slow to repeat."""
        groups: Dict[Tuple, List[Call]] = defaultdict(list)
        for c in self.calls:
            if c.status == 200 and not c.error and not c.late and c.kind not in ("probe", "slots", "invalid") and c.text and (not c.left or c.streamed):
                size = next(s for s in (16, 64, 2048, 8192, 32768, 1 << 30) if c.prompt_tokens <= s)
                groups[(c.kind, c.path, size, c.body["temperature"] > 0, c.left, c.cached > 0)].append(c)
        g = random.Random(f"{self.seed}.sample")
        for calls in groups.values():
            g.shuffle(calls)
        order = [c for calls in zip(*(calls + [None] * self.repeat for calls in groups.values())) for c in calls if c is not None] if groups else []
        return order[: self.repeat]

    def repeat_alone(self) -> int:
        chosen = self.sample()
        for c in chosen:
            if self.stop.is_set():
                break
            again = self.wait(self.send(f"{c.name}.alone", "alone", c.path, {**c.body, "spec_k": 0, "prefix_reuse": False}, c.prompt_tokens))
            if again.status != 200 or again.error:
                continue  # reported
            parts = ("thinking", "answer")
            if c.left:
                equal = all(again.text.get(p, "").startswith(c.text.get(p, "")) for p in parts)
            else:
                equal = c.text == again.text and (c.finish, c.completion_tokens) == (again.finish, again.completion_tokens)
            if not equal:
                part = next((p for p in parts if c.text.get(p, "") != again.text.get(p, "")), "answer")
                a, b = c.text.get(part, ""), again.text.get(part, "")
                same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                self.fail("alone it gives another text", [c], equal_characters=same, of=len(b), got=a[same : same + 60], alone=b[same : same + 60],
                          at_the_same_time=self.next_to(c))
        return len(chosen)

    def check_trends(self) -> Dict[str, Any]:
        """Compares the last third of the idle times with the middle one (memory: caches fill at first) or the first (probes)."""
        third, out = len(self.idle) // 3, {}
        if third == 0:
            return out
        first, middle, last = self.idle[:third], self.idle[third : 2 * third], self.idle[-third:]
        if self.memory is not None:
            own = lambda rows: statistics.median(r["mib"] - r["prefixes_mib"] for r in rows)
            out["memory_growth_mib"] = round(own(last) - own(middle), 1)
            out["more_threads"] = statistics.median(r["threads"] for r in last) - statistics.median(r["threads"] for r in middle)
            if out["memory_growth_mib"] > self.max_growth_mib:
                self.fail(f"host memory without saved prefixes grew by {out['memory_growth_mib']} MiB from the middle third to the last")
            if out["more_threads"] > 4:
                self.fail(f"the idle server has {out['more_threads']:.0f} more threads in the last third than in the middle one")
        for n in self.probe_texts:
            for what in ("first_ms", "ms_per_token"):
                values = [[r["probe"][n][what] for r in rows if (r["probe"].get(n) or {}).get(what)] for rows in (first, last)]
                if all(values):
                    a, b = map(statistics.median, values)
                    out[f"{n} tokens, {what}"] = [a, b]
                    if b > a * (1 + self.max_drift) and b - a > 0.5:
                        self.fail(f"slower: {what} of the fixed prompt of {n} tokens rose from {a} to {b}")
        return out

    def quarters(self) -> List[Dict[str, Any]]:
        """Percentiles in ms by quarter of an hour, or of the run if it is shorter than one."""
        width, rows = min(900.0, self.seconds / 4), defaultdict(lambda: defaultdict(list))
        for c in self.calls:
            if c.kind in ("prompt", "chat", "burst", "leave", "huge") and c.path != MESSAGES and c.streamed and c.pieces:  # messages hide the thinking
                row = rows[int((c.t0 - self.start) / width)]
                size = next(s for s in (64, 2048, 16384, 1 << 30) if c.prompt_tokens <= s)
                if not c.cached:
                    row[f"first token, prompts up to {size}" if size < 1 << 30 else "first token, longer prompts"].append((c.pieces[0] - c.t0) * 1e3)
                row["gaps"] += [(b - a) * 1e3 for a, b in zip(c.pieces, c.pieces[1:])]
        return [{"from_minute": round(q * width / 60, 1), **{k: {"n": len(v), "p50": percentile(v, 0.5), "p90": percentile(v, 0.9), "p99": percentile(v, 0.99),
                                                                  "max": round(max(v), 1)} for k, v in sorted(rows[q].items()) if v}} for q in sorted(rows)]

    def coverage(self) -> Dict[str, int]:
        c = Counter(k for call in self.calls for k in (
            f"kind {call.kind}", "left before the first token" * (call.left and not call.pieces), "left in the answer" * (call.left and bool(call.pieces)),
            "started from a saved prefix" * (call.cached > 0)) if k)
        c["prefilled together"] = self.get("/health").get("prompts_prefilled_together", 0) - self.first_health.get("prompts_prefilled_together", 0)
        return dict(c)

    def run(self) -> Dict[str, Any]:
        self.first_health = self.wait_idle([])
        self.slots, self.kv_blocks = int(self.first_health["total_slots"]), int(self.first_health["kv_blocks_total"])
        res: Dict[str, Any] = {"seed": self.seed, "minutes": self.seconds / 60, "health": self.first_health}
        g = random.Random(f"{self.seed}.huge")
        huge = sorted(self.seconds * g.uniform(0.02, 0.85) for _ in range(self.huge))
        repeated = 0
        try:
            self.check_idle([])  # the first probe, before any load
            while time.monotonic() - self.start < self.seconds and not self.stop.is_set():
                self.round += 1
                now = bool(huge) and time.monotonic() - self.start >= huge[0]
                del huge[: int(now)]
                calls = self.play(now)
                if not self.stop.is_set():
                    self.check_idle(calls)
            res["trends"] = self.check_trends()
            if not self.stop.is_set():
                repeated = self.repeat_alone()
            if not self.stop.is_set():
                self.wait_idle([])
            res["coverage"] = self.coverage()
        except OSError as exc:
            self.fail(f"the server is gone: {type(exc).__name__}: {exc}", [c for c in self.calls if c.t1 == 0.0 or c.t1 > time.monotonic() - 5])
        for row in self.quarters():
            gaps = row.get("gaps")
            if gaps and gaps["n"] >= MANY_GAPS and gaps["p50"] > self.max_gap_ms:
                self.fail(f"slow: half of the gaps between tokens from minute {row['from_minute']} on are longer than {gaps['p50']} ms, limit {self.max_gap_ms}")
        for what, some in unfair_slots(self.calls):
            self.fail(what, some)
        missing = [k for k in ("left before the first token", "left in the answer", *(["prefilled together"] if (self.first_health.get("flags") or {}).get("group_prefill") else []),
                               *(["started from a saved prefix"] if (self.first_health.get("prefix_cache") or {}).get("budget_gb") else []))
                   if not res.get("coverage", {}).get(k)]
        if missing and not self.stop.is_set() and self.seconds >= 1200:
            self.fail(f"the soak never had this: {missing}")
        for c in [c for c in self.calls if not c.recorded]:  # it stopped early
            c.hang_up()
            c.join(5.0)
            self.record(c)
        res.update(repeated_alone=repeated, requests=len(self.calls), quarters=self.quarters(), long_waits=self.long_waits(),
                   passed_by=[{"request": c.name, "prompt_tokens": c.prompt_tokens, "slot_s": round(c.waits["slot_ms"] / 1e3, 1), "by": c.waits["passed_by"]}
                              for c in self.calls if c.waits.get("passed_by")], failures=self.failures, passed=not self.failures,
                   idle=[{k: v for k, v in row.items() if k != "health"} for row in self.idle])
        self.log.close()
        (self.out / "soak.json").write_text(json.dumps(res, indent=1) + "\n")
        return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8019")
    ap.add_argument("--minutes", type=float, default=60.0, help="without the repeated requests at the end")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--huge", type=int, default=3, help="prompts of 200,000 tokens in the whole run")
    ap.add_argument("--repeat", type=int, default=80, help="requests to repeat alone")
    ap.add_argument("--pid", type=int, default=None, help="the server's process on this host; default: search for it, 0: do not measure its memory")
    ap.add_argument("--max-growth-mib", type=float, default=300.0)
    ap.add_argument("--max-drift", type=float, default=0.10)
    ap.add_argument("--max-first-s", type=float, default=5.0, help="for prompts of up to 2,048 tokens when a slot is free")
    ap.add_argument("--max-gap-ms", type=float, default=100.0, help="for the median gap between two tokens in every quarter of an hour; 22 to 33 with seed 1")
    ap.add_argument("--out", required=True, help="a directory")
    args = ap.parse_args()
    pid = args.pid if args.pid is not None else find_server(int(args.base_url.rstrip("/").rsplit(":", 1)[1]))
    soak = Soak(args.base_url, args.seed, args.minutes * 60, Path(args.out), huge=args.huge, repeat=args.repeat, max_growth_mib=args.max_growth_mib,
                max_drift=args.max_drift, max_first_s=args.max_first_s, max_gap_ms=args.max_gap_ms, memory=(lambda: memory_of(pid)) if pid else None)
    slots = soak.get("/health")["total_slots"]
    if slots < 2:
        raise SystemExit(f"this needs a server with several slots, it has {slots}")
    res = soak.run()
    for row in res["quarters"]:
        print(f"[soak] {json.dumps(row)}", flush=True)
    for row in res["long_waits"]:
        print(f"[soak] {row['request']}, {row['prompt_tokens']} tokens, first token after {row['first_s']} s: {row['why']}", flush=True)
    print(f"[soak] {res['requests']} requests, coverage {res.get('coverage')}, trends {res.get('trends')}", flush=True)
    print(f"[soak] passed={res['passed']}, seed {args.seed}, {len(res['failures'])} failures -> {args.out}/soak.json", flush=True)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
