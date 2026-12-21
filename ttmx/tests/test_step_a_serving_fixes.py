#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step A Serving-Correctness Tests (all 4 items — each fails without its fix):
  1. `stop` / `stop_sequences` across token boundaries, streaming holdback, trimmed,
     correct finish_reason / stop_reason, all 4 dialects, and speculative multi-token drop.
  2. Random 64-bit seed when absent and temperature > 0; explicit seed deterministic; SamplingConfig.seed stays int.
  3. Always-on `assert_valid_step` + `assert_can_write` in `_batched_worker_loop` for prefill, decode,
     and verify rows (planted-corruption tests on fake backend).
  4. Reject image/video content parts with HTTP 400 when model has no vision across all dialects.
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.api.server import InProcessEngine, TTMXHTTPServer, _resolve_seed
from ttmx.backend.fake.adapter import FakeModelAdapter
from ttmx.core.interfaces import SamplingConfig, StepCmd, StepResult
from ttmx.core.scheduler import ScheduledRequest
from ttmx.core.stop import StopMatcher


class _ScriptedTokenizer:
    """Deterministic tokenizer mapping token IDs to controlled multi-char pieces so we can test
    cross-token stop boundaries and speculative multi-token trimming cleanly."""

    _VOCAB = {
        10: "Hel",
        11: "lo ",
        12: "wor",
        13: "ld!",
        14: " ST",
        15: "OP_",
        16: "HER",
        17: "E trailing",
        18: " extra",
    }

    def format_chat(self, messages: List[Dict[str, Any]], reasoning_effort: str = "medium") -> List[int]:
        return [1, 10, 11]

    def encode_text(self, text: str) -> List[int]:
        return [10, 11]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._VOCAB.get(int(t), f"[{t}]") for t in ids)

    def split_thinking_and_final(self, gen_ids: List[int]) -> Tuple[List[int], List[int]]:
        return [], list(gen_ids)


class _ScriptedSpecAdapter(FakeModelAdapter):
    """Fake adapter that emits a scripted token sequence in multi-token speculative batches
    (K=3 -> 4 tokens/step) AND records every seed passed in."""

    def __init__(self, script_tokens: Sequence[int], batch_emit: int = 4) -> None:
        super().__init__(max_seq_len=2048)
        self._script = list(script_tokens)
        self._batch_emit = int(batch_emit)
        self._cursor = 0
        self.seen_seeds: List[int] = []

    def prefill_chunk(self, slot, token_ids, start_pos, block_table, sampling, **kwargs):
        self.seen_seeds.append(sampling.seed)
        self._cursor = 1
        return self._script[0], {"prefill_ms": 0.1}

    def decode_step(self, cmd: StepCmd) -> StepResult:
        end = min(len(self._script), self._cursor + self._batch_emit)
        emitted = tuple(self._script[self._cursor : end]) or (2,)
        self._cursor = end
        return StepResult(
            slot_ids=cmd.slot_ids,
            emitted_tokens=(emitted,),
            drafted_counts=(len(emitted) - 1,),
            accepted_counts=(len(emitted) - 1,),
            next_draft_k=(3,),
            device_ms=0.1,
        )


def _post(url: str, body: dict) -> Tuple[int, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _post_sse(url: str, body: dict) -> List[str]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    lines = []
    with urllib.request.urlopen(req, timeout=10) as r:
        for raw in r:
            s = raw.decode("utf-8").strip()
            if s:
                lines.append(s)
    return lines


def test_stop_matcher_unit() -> None:
    m = StopMatcher(["STOP_HERE"])
    # Cross-token boundary: "Hello ST" holds back "ST"
    d1, st1 = m.feed("Hello ST")
    assert d1 == "Hello " and not st1
    # Next token adds "OP_" -> still holds back "STOP_"
    d2, st2 = m.feed("Hello STOP_")
    assert d2 == "" and not st2
    # Next speculative batch adds "HERE trailing extra" -> matches, trims trailing!
    d3, st3 = m.feed("Hello STOP_HERE trailing extra")
    assert st3 and m.matched_stop == "STOP_HERE"
    assert d1 + d2 + d3 == "Hello "
    assert m.trimmed_text == "Hello "

    # False alarm prefix flushed on end
    m2 = StopMatcher(["STOP"])
    a, _ = m2.feed("Hello ST")
    assert a == "Hello "
    b, _ = m2.feed("Hello STAR")
    assert a + b == "Hello STAR"
    assert m2.flush("Hello STAR") == ""


def test_http_all_4_dialects_stop_seed_and_vision() -> None:
    # Tokens: "Hel" "lo " "wor" "ld!" " ST" "OP_" "HER" "E trailing" " extra"
    # Stop string "STOP_HERE" spans 4 tokens (14, 15, 16, 17) AND arrives inside a 4-token spec batch!
    script = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    ad = _ScriptedSpecAdapter(script, batch_emit=4)
    eng = InProcessEngine(ad, total_slots=1)
    srv = TTMXHTTPServer(("127.0.0.1", 0), eng, _ScriptedTokenizer(), model_name="fake-model")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1a. OpenAI chat non-streaming + cross-token stop + spec trailing drop
        rc, body = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0.0, "stop": ["STOP_HERE"],
        })
        assert rc == 200, body
        assert body["choices"][0]["message"]["content"] == "Hello world! ", body
        assert body["choices"][0]["finish_reason"] == "stop", body

        # 1b. OpenAI chat streaming + holdback across token boundary
        sse = _post_sse(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0.0, "stop": "STOP_HERE", "stream": True,
        })
        chunks = [json.loads(l[6:]) for l in sse if l.startswith("data: ") and l != "data: [DONE]"]
        joined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert joined == "Hello world! ", f"got {joined!r}"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop", chunks[-1]

        # 1c. OpenAI /v1/completions
        rc, body = _post(f"{base}/v1/completions", {
            "prompt": "hi", "max_tokens": 32, "temperature": 0.0, "stop": ["STOP_HERE"],
        })
        assert rc == 200 and body["choices"][0]["text"] == "Hello world! "
        assert body["choices"][0]["finish_reason"] == "stop"

        # 1d. Anthropic /v1/messages non-streaming & streaming
        rc, body = _post(f"{base}/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0.0, "stop_sequences": ["STOP_HERE"],
        })
        assert rc == 200, body
        assert body["content"][0]["text"] == "Hello world! ", body
        assert body["stop_reason"] == "stop_sequence" and body["stop_sequence"] == "STOP_HERE", body

        sse_a = _post_sse(f"{base}/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0.0, "stop_sequences": ["STOP_HERE"], "stream": True,
        })
        a_deltas = []
        a_stop_reason = None
        a_stop_seq = None
        for l in sse_a:
            if l.startswith("data: "):
                obj = json.loads(l[6:])
                if obj.get("type") == "content_block_delta":
                    a_deltas.append(obj["delta"]["text"])
                elif obj.get("type") == "message_delta":
                    a_stop_reason = obj["delta"]["stop_reason"]
                    a_stop_seq = obj["delta"]["stop_sequence"]
        assert "".join(a_deltas) == "Hello world! ", a_deltas
        assert a_stop_reason == "stop_sequence" and a_stop_seq == "STOP_HERE"

        # 1e. OpenAI /v1/responses
        rc, body = _post(f"{base}/v1/responses", {
            "input": "hi", "max_output_tokens": 32, "temperature": 0.0, "stop": ["STOP_HERE"],
        })
        assert rc == 200 and body["output_text"] == "Hello world! ", body

        # 1f. Invalid stop type -> 400
        rc, _ = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}], "stop": 123,
        })
        assert rc == 400

        # 2. Missing seed with temperature > 0 draws random 64-bit seeds; explicit seed deterministic
        ad.seen_seeds.clear()
        for _ in range(5):
            rc, _ = _post(f"{base}/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0.7,
            })
            assert rc == 200
        assert len(set(ad.seen_seeds)) >= 4, f"Expected random seeds, got {ad.seen_seeds}"
        assert all(isinstance(s, int) and s >= 0 for s in ad.seen_seeds)
        # Explicit seed preserved
        ad.seen_seeds.clear()
        for _ in range(2):
            rc, _ = _post(f"{base}/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0.7, "seed": 777,
            })
            assert rc == 200
        assert ad.seen_seeds == [777, 777]
        assert isinstance(_resolve_seed({}, 0.8), int)

        # 4. Reject image/video content parts with 400 when has_vision=False across all dialects
        rc, _ = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}],
        })
        assert rc == 400
        rc, _ = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}]}],
        })
        assert rc == 400
        rc, _ = _post(f"{base}/v1/messages", {
            "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "AA=="}}]}],
            "max_tokens": 16,
        })
        assert rc == 400
        rc, _ = _post(f"{base}/v1/responses", {
            "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}],
        })
        assert rc == 400
    finally:
        srv.shutdown()
        srv.server_close()
        eng.close()


def test_batched_loop_kv_assertions_planted_corruption() -> None:
    """Item 3: Planted-corruption tests proving prefill, decode, and verify rows in the batched
    worker raise AssertionError loudly on sentinel 0, read-only shared, or foreign-tenant blocks."""
    ad = FakeModelAdapter(max_seq_len=512)
    eng = InProcessEngine(ad, total_slots=4)
    try:
        bs = eng.info.kv_block_size  # 64
        b_t1 = eng._kv_pool.alloc_blocks(2, "tenant_a", "r1")
        b_t2 = eng._kv_pool.alloc_blocks(2, "tenant_b", "r2")
        r1 = ScheduledRequest("r1", "tenant_a", [1] * 80, 16, SamplingConfig(), slot=0, block_ids=list(b_t1))
        r2 = ScheduledRequest("r2", "tenant_b", [2] * 80, 16, SamplingConfig(), slot=1, block_ids=list(b_t2))
        eng._sched.active[0] = r1
        eng._sched.active[1] = r2

        # Clean prefill, decode, and verify pass
        eng._assert_batched_prefill_blocks(r1, 0, 80)
        r1.prefill_pos = 80
        r1.decode_pos = 80
        eng._assert_batched_decode_blocks([r1], spec_mode=False)
        eng._assert_batched_decode_blocks([r1], spec_mode=True)

        # Planted corruption 1: sentinel block 0 during prefill
        r1.block_ids[1] = 0
        try:
            eng._assert_batched_prefill_blocks(r1, 0, 80)
            raise RuntimeError("Expected AssertionError on sentinel block 0 in prefill")
        except AssertionError:
            pass

        # Planted corruption 2: foreign tenant block during decode
        r1.block_ids[1] = b_t2[0]
        try:
            eng._assert_batched_decode_blocks([r1], spec_mode=False)
            raise RuntimeError("Expected AssertionError on foreign tenant block in decode")
        except AssertionError:
            pass

        # Planted corruption 3: verify row crosses into a read-only shared block (pos 62 + 3 verify rows -> block 1!)
        r1.block_ids = list(b_t1)
        eng._kv_pool.mark_blocks_readonly([b_t1[1]], "r1")
        r1.decode_pos = bs - 2  # plain (1 row) stays in block 0; spec verify (4 rows) crosses into read-only block 1!
        eng._assert_batched_decode_blocks([r1], spec_mode=False)  # block 0 only -> ok
        try:
            eng._assert_batched_decode_blocks([r1], spec_mode=True)
            raise RuntimeError("Expected AssertionError when verify rows cross into read-only block 1")
        except AssertionError:
            pass
    finally:
        eng.close()


if __name__ == "__main__":
    test_stop_matcher_unit()
    test_http_all_4_dialects_stop_seed_and_vision()
    test_batched_loop_kv_assertions_planted_corruption()
    print("ALL STEP A SERVING-CORRECTNESS TESTS PASSED")
