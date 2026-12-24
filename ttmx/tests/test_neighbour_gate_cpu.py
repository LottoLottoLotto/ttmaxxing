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
from types import MethodType, SimpleNamespace
from typing import Any, Dict, Iterator, List, Sequence, Tuple
from unittest.mock import patch

from ttmx.tests import test_dangling_solo_trace_fix as _stub  # noqa: F401  (installs the ttnn stub)

from ttmx.api import server as server_module
from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.tests import run_neighbour_gate as gate

POISON = 177_777


class Model(FakeModelAdapter):
    """8 slots on the live server's pool, with steps and wipes slow enough to overlap."""

    kv_pool_blocks = 6128

    def __init__(self) -> None:
        super().__init__(max_seq_len=262144, supports_solo_spec=True)
        self._batched = SimpleNamespace(kv_tiers=(2048, 32768, 131072, 262144), _top_blocks={})
        self._batched._top_block = MethodType(NemoChonkBatchedRunner._top_block, self._batched)
        self.steps_by_tier = {str(k): 0 for k in self._batched.kv_tiers}

    def loaded_runtime_info(self):
        return {"batched_steps_by_tier": dict(self.steps_by_tier)}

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
        if not self.is_solo_spec_active():
            tier = NemoChonkBatchedRunner.tier_for_step(self._batched, cmd.slot_ids, cmd.logical_pos, cmd.block_tables)
            self.steps_by_tier[str(tier)] += 1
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


class TierByPosition(Model):
    """The tier follows the positions: users on blocks above it lose context."""

    def answer(self, cmd, result):
        far = max(cmd.logical_pos)
        rows = next(k for k in self._batched.kv_tiers if far < k)
        return changed(result, [i for i, (p, t) in enumerate(zip(cmd.logical_pos, cmd.block_tables))
                                if 2048 < rows <= 131072 and max(t[: p // 64 + 1]) >= rows // 64])


class ChunksMatter(Model):
    """The answer depends on how the prompt was cut."""

    def prefill_chunk(self, slot, token_ids, start_pos, *args, **kw):
        tok, info = super().prefill_chunk(slot, token_ids, start_pos, *args, **kw)
        odd = kw.get("is_final", True) and not kw.get("use_solo_spec") and len(kw["full_prompt_ids"]) > 64
        return tok + (1 if odd else 0), info


class OneAfterTheOther(Model):
    """A prompt that runs alone holds everybody up until it is complete, and a chunk takes its time."""

    def prefill_chunk(self, slot, token_ids, *args, **kw):
        time.sleep(len(token_ids) / 4096 * 0.6)
        return super().prefill_chunk(slot, token_ids, *args, **kw)


class SlowDraws(Model):
    """The host draws from the whole vocabulary in a loop, and the whole batch waits."""

    def answer(self, cmd, result):
        time.sleep(0.15 * any(s.temperature > 0 and s.min_p == 0 and s.top_p == 1 for s in cmd.sampling))
        return result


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


class Groups(Model):
    """Prefills short prompts together, like TTMX_GROUP_PREFILL."""

    prefill_group = 4

    def groups_prefill(self, tokens: int) -> bool:
        return 17 <= tokens <= 64

    def loaded_runtime_info(self):
        return {**super().loaded_runtime_info(), "flags": {"group_prefill": True}}

    def prefill_chunk(self, *args, **kw):
        time.sleep(0.05)
        return super().prefill_chunk(*args, **kw)

    def prefill_together(self, prompts):
        time.sleep(0.1)
        return [Model.prefill_chunk(self, p.slot, p.tokens, 0, p.block_table, p.sampling, full_prompt_ids=p.tokens, last_is_guess=p.last_is_guess)
                for p in prompts]


class MatesMatter(Groups):
    """The last prompt of a group answers differently."""

    def prefill_together(self, prompts):
        *right, (token, info) = super().prefill_together(prompts)
        return [*right, (token + 1, info)]


class NeverGroups(Groups):
    def groups_prefill(self, tokens: int) -> bool:
        return False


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


def failing(model: Model, *names: str, reuse: bool = False, gap_ms: float = 1000.0) -> List[str]:
    """The gate's own limit for gaps is for cards. Here it is `gap_ms`: a busy machine takes 130 ms for a step of the fake."""
    with server(model) as url, patch.object(gate, "GAP_MS", gap_ms):
        return [n for n, r in gate.run(url, names, reuse).items() if not r["passed"]]


def test_the_gate_passes_and_notices() -> None:
    assert failing(Model(), *(n for n in gate.SCENARIOS if n != "crossing")) == []  # crossing takes 10 s on a fake
    assert failing(NeighbourMatters(), "long_neighbour") == ["long_neighbour"]
    assert failing(Groups(), "burst", "short_arrival") == []
    assert failing(MatesMatter(), "burst") == failing(NeverGroups(), "burst") == ["burst"]
    assert failing(ChunksMatter(), "short_arrival", "join") == ["join"]
    assert failing(TierByPosition(), "scan_tiers") == ["scan_tiers"]
    with patch.object(server_module.InProcessEngine, "_lone_call_tokens", lambda self, r: r.tokens_left):
        assert failing(OneAfterTheOther(), "behind_long") == ["behind_long"]
    assert failing(OneAfterTheOther(), "behind_long") == []
    assert failing(SlowDraws(), "expensive", gap_ms=100.0) == ["expensive"]
    assert failing(HighBlocksMatter(), "two_users", "fragmented_pool") == ["fragmented_pool"]
    assert failing(Model(), "two_users", "fragmented_pool", reuse=True) == []
    assert failing(ResumingMatters(), "two_users") == []
    assert failing(ResumingMatters(), "two_users", reuse=True) == ["two_users"]


def stream(url: str, path: str, body: Dict[str, Any]) -> Tuple[int, List[str]]:
    host, port = url.split("//")[1].split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=60.0)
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
    gate.LONG_PROMPT, gate.FIRST_TOKEN_S = 40_000, 3.0  # behind all of the prompt it is 4.5 s and more, else about 1
    for test in (test_engine_error_reaches_the_client, test_the_gate_passes_and_notices):
        test()
        print(f"PASS {test.__name__}", flush=True)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
