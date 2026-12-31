#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step A Serving-Correctness Tests (A1-A7 — each fails without its fix):
  A1. Real _batched_worker_loop driven over concurrent generate() calls with mid-run
      block_ids corruption (prefill, decode, verify): corrupted request errors,
      adapter is NOT called for that step, other concurrent clients finish exact,
      and zero KV blocks leak.
  A2. Verify span always asserts full 1+K rows (decode_pos=63, 1 block, K=3, rem_new=1)
      even when rem_new < 1+K, AND normal allocation reserves extra K positions.
  A3. Stop strings match ONLY final_ids in chat/messages/responses (never hidden reasoning),
      both streaming and non-streaming; /v1/completions matches all text.
  A4. cached_tokens preserved on early stop + /metrics requests_served increments on stop.
  A5. Stop sequences on batched (total_slots=4) server path + zero leaked slots/blocks.
  A6. Table-driven sweep of every accepted key across all 4 dialects + /v1/responses
      stream=true -> 400 + stream_options / n validation.
  A7. Split UTF-8 trailing U+FFFD holdback (with and without stops) + bad seed -> 400.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.api.server import (
    InProcessEngine,
    TTMXHTTPServer,
    _SUPPORTED_CHAT_KEYS,
    _SUPPORTED_COMPLETIONS_KEYS,
    _SUPPORTED_MESSAGES_KEYS,
    _SUPPORTED_RESPONSES_KEYS,
    _resolve_seed,
)
from ttmx.backend.fake.adapter import FakeModelAdapter, FakeTokenizer
from ttmx.core.interfaces import SamplingConfig, StepCmd, StepResult
from ttmx.core.stop import StopMatcher
from ttmx.core.stream_text import RedecodedText
from ttmx.tests.steady import until


class _ScriptedTokenizer:
    """Deterministic tokenizer supporting multi-char stop boundaries, thinking/final split,
    and split multi-byte UTF-8 (simulated U+FFFD on partial sequence)."""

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
        # Thinking tokens: 30..33 (31 contains "\n\n" which must NOT trigger stop in reasoning!)
        30: "think_a",
        31: "\n\nthink_b",
        32: "</think>",
        33: "Answer:",
        34: " ok",
        35: "\n\n",
        36: "after",
        # Split UTF-8 sequence: token 40 alone produces "\ufffd", [40, 41] produces "é"
        40: "<utf8_hi>",
        41: "<utf8_lo>",
    }
    THINK_START, THINK_END = 30, 32
    reasoning_efforts, default_reasoning_effort = FakeTokenizer.reasoning_efforts, "high"
    reasoning_effort_aliases = FakeTokenizer.reasoning_effort_aliases

    def format_chat(self, messages: List[Dict[str, Any]], reasoning_effort: str) -> List[int]:
        # Encode message length into prompt tokens so distinct prompts get distinct token IDs
        txt = "".join(str(m.get("content", "")) for m in messages)
        return [1, 10, 11] + [12] * (len(txt) % 3)

    def likely_first(self, prompt_ids: List[int], reasoning_effort: str) -> Optional[int]:
        return None

    def encode_text(self, text: str) -> List[int]:
        return [10, 11]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        i = 0
        while i < len(ids):
            t = int(ids[i])
            if skip_special_tokens and t in (1, 2):
                i += 1
                continue
            if t == 40:
                if i + 1 < len(ids) and int(ids[i + 1]) == 41:
                    out.append("é")
                    i += 2
                    continue
                out.append("\ufffd")
                i += 1
                continue
            out.append(self._VOCAB.get(t, f"[{t}]"))
            i += 1
        return "".join(out)

    def stream_text(self) -> RedecodedText:
        return RedecodedText(self)

    def split_thinking_and_final(self, gen_ids: List[int]) -> Tuple[List[int], List[int]]:
        if 32 in gen_ids:
            idx = gen_ids.index(32)
            return list(gen_ids[:idx]), list(gen_ids[idx + 1 :])
        if gen_ids and int(gen_ids[0]) == 30:
            return list(gen_ids), []
        return [], list(gen_ids)


class _ScriptedSpecAdapter(FakeModelAdapter):
    """Fake adapter supporting scripted multi-token batches (K=3), multi-slot batched decode,
    and seed/call recording."""

    def __init__(self, script_tokens: Sequence[int], batch_emit: int = 4, max_seq_len: int = 2048) -> None:
        super().__init__(max_seq_len=max_seq_len)
        self._script = list(script_tokens)
        self._batch_emit = int(batch_emit)
        self._slot_cursor: Dict[int, int] = {}
        self.seen_seeds: List[int] = []
        self.prefill_calls: int = 0
        self.decode_calls: int = 0

    def reset_slot(self, slot: int) -> None:
        super().reset_slot(slot)
        self._slot_cursor.pop(slot, None)

    def prefill_chunk(self, slot, token_ids, start_pos, block_table, sampling, **kwargs):
        self.prefill_calls += 1
        self.seen_seeds.append(sampling.seed)
        for cut in kwargs.get("save_at", ()):
            kwargs["on_saved"](cut, [])
        self._slot_cursor[slot] = 1
        return self._script[0], {"prefill_ms": 0.1}

    def decode_step(self, cmd: StepCmd) -> StepResult:
        self.decode_calls += 1
        emitted_all = []
        drafted_all = []
        accepted_all = []
        next_k_all = []
        for s in cmd.slot_ids:
            cur = self._slot_cursor.get(s, 0)
            step = self._batch_emit if len(cmd.slot_ids) == 1 else 1
            end = min(len(self._script), cur + step)
            em = tuple(self._script[cur:end]) or (2,)
            self._slot_cursor[s] = end
            emitted_all.append(em)
            drafted_all.append(max(0, len(em) - 1))
            accepted_all.append(max(0, len(em) - 1))
            next_k_all.append(3 if len(cmd.slot_ids) == 1 else 0)
        return StepResult(
            slot_ids=cmd.slot_ids,
            emitted_tokens=tuple(emitted_all),
            drafted_counts=tuple(drafted_all),
            accepted_counts=tuple(accepted_all),
            next_draft_k=tuple(next_k_all),
            device_ms=0.1,
        )


def _post(url: str, body: dict, headers: Optional[Dict[str, str]] = None) -> Tuple[int, Any]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60.0) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _get(url: str) -> Tuple[int, str]:
    with urllib.request.urlopen(url, timeout=60.0) as r:
        return r.status, r.read().decode("utf-8")


def _post_sse(url: str, body: dict, headers: Optional[Dict[str, str]] = None) -> List[str]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    lines = []
    with urllib.request.urlopen(req, timeout=60.0) as r:
        for raw in r:
            s = raw.decode("utf-8").strip()
            if s:
                lines.append(s)
    return lines


def test_a7_stop_matcher_and_utf8_holdback() -> None:
    # Stop across token boundary + trailing drop
    m = StopMatcher(["STOP_HERE"])
    d1, st1 = m.feed("Hello ST")
    assert d1 == "Hello " and not st1
    d2, st2 = m.feed("Hello STOP_")
    assert d2 == "" and not st2
    d3, st3 = m.feed("Hello STOP_HERE trailing extra")
    assert st3 and m.matched_stop == "STOP_HERE"
    assert d1 + d2 + d3 == "Hello "
    assert m.trimmed_text == "Hello "

    # False alarm prefix flushed cleanly
    m2 = StopMatcher(["STOP"])
    a, _ = m2.feed("Hello ST")
    assert a == "Hello "
    b, _ = m2.feed("Hello STAR")
    assert a + b == "Hello STAR"
    assert m2.flush("Hello STAR") == ""

    # A7: Trailing U+FFFD holdback EVEN WITHOUT stop strings
    m3 = StopMatcher([])
    u1, _ = m3.feed("caf\ufffd")
    assert u1 == "caf", f"Expected trailing U+FFFD held back, got {u1!r}"
    u2, _ = m3.feed("café!")
    assert u2 == "é!", f"Expected completed UTF-8 char, got {u2!r}"

    # A7: Trailing U+FFFD holdback WITH stop strings
    m4 = StopMatcher(["STOP"])
    v1, st = m4.feed("caf\ufffd")
    assert v1 == "caf" and not st
    v2, st = m4.feed("café STOP")
    assert st and v1 + v2 == "café "


def test_a1_batched_worker_loop_planted_corruption() -> None:
    """A1: Drive the REAL _batched_worker_loop with multiple concurrent clients and corrupt
    block_ids mid-run for (1) prefill, (2) decode, and (3) solo-spec verify.
    Verify: corrupted request errors, adapter is NOT called for that corrupted step,
    clean concurrent clients finish exact, and ZERO blocks leak."""

    class _CorruptingAdapter(FakeModelAdapter):
        def __init__(self) -> None:
            super().__init__(max_seq_len=512)
            self.supports_solo_spec = False
            self._solo_active = False
            self.corrupt_hook: Optional[Callable[[], bool]] = None
            self.bad_prefill_calls = 0
            self.bad_decode_calls = 0
            self.step_count = 0

        def is_solo_spec_active(self) -> bool:
            return self._solo_active

        def demote_solo_spec_to_batched(self) -> None:
            self._solo_active = False

        def prefill_chunk(self, slot, token_ids, start_pos, block_table, sampling, **kwargs):
            if 0 in block_table:
                self.bad_prefill_calls += 1
            if kwargs.get("use_solo_spec"):
                self._solo_active = True
            tok, meta = super().prefill_chunk(
                slot, token_ids, start_pos, block_table, sampling, is_final=kwargs.get("is_final", True)
            )
            if self.corrupt_hook is not None:
                if self.corrupt_hook():
                    self.corrupt_hook = None
            return tok, meta

        def decode_step(self, cmd: StepCmd) -> StepResult:
            for bt in cmd.block_tables:
                if 0 in bt:
                    self.bad_decode_calls += 1
            self.step_count += 1
            if self.corrupt_hook is not None and len(cmd.slot_ids) < 2 and self.step_count <= 4:
                time.sleep(0.01)
            res = super().decode_step(cmd)
            if self.corrupt_hook is not None and len(cmd.slot_ids) >= 2:
                if self.corrupt_hook():
                    self.corrupt_hook = None
            return res

    # Helper to compute solo exact reference tokens for clean client
    ref_ad = FakeModelAdapter(max_seq_len=512)
    ref_eng = InProcessEngine(ref_ad, total_slots=1)
    clean_prompt = [10, 11, 12, 13]
    clean_ref = [val for kind, val in ref_eng.generate(clean_prompt, 12, temperature=0.0) if kind == "tok"]
    ref_eng.close()

    # --- Case 1: Mid-run DECODE corruption with two concurrent clients ---
    ad1 = _CorruptingAdapter()
    eng1 = InProcessEngine(ad1, total_slots=4)
    free_before = eng1._kv_pool.num_free_blocks
    try:
        # Inject corruption once BOTH clients are active in the same decode batch:
        def _corrupt_decode() -> bool:
            assert eng1._sched is not None
            with eng1._sched_cond:
                for r in eng1._sched.active.values():
                    if r.tenant_id == "tenant_bad" and r.block_ids:
                        r.block_ids[0] = 0
                        return True
            return False

        ad1.corrupt_hook = _corrupt_decode
        res_clean: List[int] = []
        err_clean: List[Exception] = []
        err_bad: List[Exception] = []

        def _run_clean():
            try:
                for kind, val in eng1.generate(clean_prompt, 12, temperature=0.0, tenant_id="tenant_good"):
                    if kind == "tok":
                        res_clean.append(int(val))
            except Exception as e:
                err_clean.append(e)

        def _run_bad():
            try:
                for _ in eng1.generate([20, 21, 22, 23], 12, temperature=0.0, tenant_id="tenant_bad"):
                    pass
            except Exception as e:
                err_bad.append(e)

        t1 = threading.Thread(target=_run_clean)
        t2 = threading.Thread(target=_run_bad)
        ad1.hold()  # until both are there
        t1.start()
        t2.start()
        until(lambda: len(eng1._req_meta) == 2)
        ad1.release()
        t1.join(timeout=60.0)
        t2.join(timeout=60.0)

        assert err_bad and isinstance(err_bad[0], AssertionError), f"Expected AssertionError on bad client, got {err_bad}"
        assert not err_clean, f"Clean client must not error, got {err_clean}"
        assert res_clean == clean_ref, f"Clean client mismatch: {res_clean} != {clean_ref}"
        assert ad1.bad_decode_calls == 0, f"Adapter decode_step was called with corrupted blocks ({ad1.bad_decode_calls}x)!"
        until(lambda: eng1._kv_pool.num_free_blocks == free_before, "blocks are lost")
        assert eng1._kv_pool.num_free_blocks == free_before, (
            f"KV block leak after decode corruption: free={eng1._kv_pool.num_free_blocks} != {free_before}"
        )
    finally:
        eng1.close()

    # --- Case 2: Mid-run PREFILL corruption (second chunk of >=128-token prompt) ---
    ad2 = _CorruptingAdapter()
    eng2 = InProcessEngine(ad2, total_slots=4)
    free_before2 = eng2._kv_pool.num_free_blocks
    try:
        # Force chunk_size=64 so a 140-token prompt takes multiple prefill chunks;
        # after chunk 1, corrupt block_ids[1] = 0 before chunk 2!
        assert eng2._sched is not None
        eng2._sched.chunk_size_for = lambda req: min(64, len(req.prompt_ids) - req.prefill_pos)  # type: ignore[method-assign]

        def _corrupt_prefill() -> bool:
            assert eng2._sched is not None
            with eng2._sched_cond:
                for r in eng2._sched.active.values():
                    if r.tenant_id == "tenant_pf_bad" and len(r.block_ids) >= 2:
                        r.block_ids[1] = 0
                        return True
            return False

        ad2.corrupt_hook = _corrupt_prefill
        got_err: Optional[Exception] = None
        try:
            for _ in eng2.generate([5] * 140, 8, temperature=0.0, tenant_id="tenant_pf_bad"):
                pass
        except Exception as e:
            got_err = e
        assert isinstance(got_err, AssertionError), f"Expected AssertionError on prefill corruption, got {got_err}"
        assert ad2.bad_prefill_calls == 0, "Adapter prefill_chunk was called with corrupted blocks!"
        until(lambda: eng2._kv_pool.num_free_blocks == free_before2, "blocks are lost")
        assert eng2._kv_pool.num_free_blocks == free_before2, "KV block leak after prefill corruption!"
    finally:
        eng2.close()

    # --- Case 3: Mid-run VERIFY corruption (solo-spec K=3 crossing into a foreign block 1 at pos=63, rem_new=1!) ---
    ad3 = _CorruptingAdapter()
    ad3.supports_solo_spec = True
    eng3 = InProcessEngine(ad3, total_slots=4)
    free_before3 = eng3._kv_pool.num_free_blocks
    try:
        # Prompt of 63 tokens -> prefill emits 1st token, decode_pos=63; max_new=2 so rem_new=1!
        # With A2, solo-spec K=3 writes positions [63, 64, 65, 66] -> block 1!
        # Take block_ids[1] away after prefill -> must raise AssertionError even though rem_new == 1!
        def _corrupt_verify() -> bool:
            assert eng3._sched is not None
            with eng3._sched_cond:
                for r in eng3._sched.active.values():
                    if r.tenant_id == "tenant_ver_bad" and len(r.block_ids) >= 2:
                        eng3._kv_pool._meta[r.block_ids[1]].owner_tenant = "another tenant"
                        return True
            return False

        ad3.corrupt_hook = _corrupt_verify
        got_err3: Optional[Exception] = None
        try:
            for _ in eng3.generate([7] * 63, 2, temperature=0.0, spec_k=3, tenant_id="tenant_ver_bad"):
                pass
        except Exception as e:
            got_err3 = e
        assert isinstance(got_err3, AssertionError), (
            f"A1/A2 FAILED: verify row crossing into a foreign block 1 at decode_pos=63 rem_new=1 was NOT caught! got={got_err3}"
        )
        assert ad3.step_count == 0, "Adapter decode_step was called on corrupted verify step!"
        until(lambda: eng3._kv_pool.num_free_blocks == free_before3, "blocks are lost")
        assert eng3._kv_pool.num_free_blocks == free_before3, "KV block leak after verify corruption!"
    finally:
        eng3.close()


def test_a2_verify_span_allocation_and_bounds() -> None:
    """A2: Reproduce exact reviewer case: decode_pos=63, 1 block allocated, K=3, rem_new=1 -> MUST fail;
    and verify normal engine allocation reserves extra K positions so legitimate K=3 at pos=63 succeeds."""
    ad = FakeModelAdapter(max_seq_len=512)
    eng = InProcessEngine(ad, total_slots=4)
    try:
        from ttmx.core.scheduler import ScheduledRequest
        b1 = eng._kv_pool.alloc_blocks(1, "t1", "r1")
        r1 = ScheduledRequest("r1", "t1", [1] * 63, 2, SamplingConfig(spec_k=3), slot=0, block_ids=list(b1))
        r1.prefill_pos = 63
        r1.decode_pos = 63
        r1.generated_ids = [99]  # rem_new = 1
        assert eng._sched is not None
        eng._sched.active[0] = r1
        # Plain (1 row at pos 63 -> block 0) succeeds
        eng._assert_batched_decode_blocks([r1], spec_mode=False)
        # Spec verify (1+3=4 rows at pos 63..66 -> block 1 out-of-range!) MUST fail even though rem_new == 1!
        try:
            eng._assert_batched_decode_blocks([r1], spec_mode=True)
            raise RuntimeError("A2 FAILED: decode_pos=63 with 1 block and K=3 was not caught!")
        except AssertionError:
            pass
        eng._kv_pool.release_blocks(b1, "r1")
        eng._sched.active.pop(0, None)

        # Legitimate single-slot K=3 at prompt=63, max_new=2 allocates 2 blocks (63+2+3=68 -> 2 blocks) and succeeds
        eng_solo = InProcessEngine(FakeModelAdapter(max_seq_len=512), total_slots=1)
        try:
            toks = [v for k, v in eng_solo.generate([1] * 63, 2, temperature=0.0, spec_k=3) if k == "tok"]
            assert len(toks) == 2
        finally:
            eng_solo.close()
    finally:
        eng.close()


def test_a3_a4_a5_a6_a7_http_all_dialects_and_batched() -> None:
    # --- Part 1: 1-slot server for stop, thinking-stop (A3), cached_tokens+metrics (A4),
    #             all-key sweep (A6), UTF-8 holdback + bad seed (A7), vision 400 ---
    script = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    ad = _ScriptedSpecAdapter(script, batch_emit=4, max_seq_len=4096)
    eng = InProcessEngine(ad, total_slots=1)
    srv = TTMXHTTPServer(("127.0.0.1", 0), eng, _ScriptedTokenizer(), model_name="fake-model")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Stop across 4 tokens + spec trailing drop across all 4 dialects
        rc, body = _post(f"{base}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0.0, "stop": ["STOP_HERE"],
        })
        assert rc == 200 and body["choices"][0]["message"]["content"] == "Hello world! "
        assert body["choices"][0]["finish_reason"] == "stop"

        # Streaming chat + A4 cached_tokens + /metrics on early stop
        _, m0_txt = _get(f"{base}/metrics")
        def _metric(txt: str, name: str) -> float:
            for ln in txt.splitlines():
                if ln.startswith(name + " "):
                    return float(ln.split()[-1])
            return -1.0
        req_before = _metric(m0_txt, "ttmx_requests_served_total")

        # Save a prefix of 2,048 tokens
        p_base = [1, 10, 11] + [12] * 2065
        rc, body_p = _post(f"{base}/v1/chat/completions", {
            "prompt_token_ids": p_base, "max_tokens": 2, "temperature": 0.0, "prefix_reuse": True,
        })
        assert rc == 200, body_p
        # Second request hits prefix cache AND stops early via stop=["STOP_HERE"]
        rc, body = _post(f"{base}/v1/chat/completions", {
            "prompt_token_ids": p_base + [13], "max_tokens": 32, "temperature": 0.0,
            "prefix_reuse": True, "stop": ["STOP_HERE"],
        })
        assert rc == 200 and body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 2048, (
            f"A4 FAILED: cached_tokens lost on early stop! usage={body['usage']}"
        )
        # Streaming with include_usage + early stop also preserves cached_tokens
        sse = _post_sse(f"{base}/v1/chat/completions", {
            "prompt_token_ids": p_base + [13], "max_tokens": 32, "temperature": 0.0,
            "prefix_reuse": True, "stop": "STOP_HERE", "stream": True,
            "stream_options": {"include_usage": True},
        })
        chunks = [json.loads(l[6:]) for l in sse if l.startswith("data: ") and l != "data: [DONE]"]
        joined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
        assert joined == "Hello world! ", f"got {joined!r}"
        usage_chunks = [c for c in chunks if c.get("usage")]
        assert usage_chunks and usage_chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, usage_chunks
        _, m1_txt = _get(f"{base}/metrics")
        assert _metric(m1_txt, "ttmx_requests_served_total") == req_before + 3, "A4 FAILED: requests_served is wrong after an early stop!"

        # /v1/completions
        rc, body = _post(f"{base}/v1/completions", {
            "prompt": "hi", "max_tokens": 32, "temperature": 0.0, "stop": ["STOP_HERE"],
        })
        assert rc == 200 and body["choices"][0]["text"] == "Hello world! "
        assert body["choices"][0]["finish_reason"] == "stop"

        # /v1/messages non-streaming & streaming
        rc, body = _post(f"{base}/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0.0, "stop_sequences": ["STOP_HERE"],
        })
        assert rc == 200 and body["content"][0]["text"] == "Hello world! "
        assert body["stop_reason"] == "stop_sequence" and body["stop_sequence"] == "STOP_HERE"

        sse_a = _post_sse(f"{base}/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32, "temperature": 0.0, "stop_sequences": ["STOP_HERE"], "stream": True,
        })
        a_deltas, a_sr, a_ss = [], None, None
        for l in sse_a:
            if l.startswith("data: "):
                obj = json.loads(l[6:])
                if obj.get("type") == "content_block_delta":
                    a_deltas.append(obj["delta"]["text"])
                elif obj.get("type") == "message_delta":
                    a_sr, a_ss = obj["delta"]["stop_reason"], obj["delta"]["stop_sequence"]
        assert "".join(a_deltas) == "Hello world! " and a_sr == "stop_sequence" and a_ss == "STOP_HERE"

        # /v1/responses + A6 stream=true -> 400
        rc, body = _post(f"{base}/v1/responses", {
            "input": "hi", "max_output_tokens": 32, "temperature": 0.0, "stop": ["STOP_HERE"],
        })
        assert rc == 200 and body["output_text"] == "Hello world! "
        rc, _ = _post(f"{base}/v1/responses", {"input": "hi", "stream": True})
        assert rc == 400, f"A6 FAILED: /v1/responses stream=true returned {rc}, expected 400"
        rc, _ = _post(f"{base}/v1/responses", {"input": "hi", "stream": False, "max_output_tokens": 4})
        assert rc == 200

        # A6: Table-driven sweep of EVERY accepted key in all 4 dialects + invalid values -> 400
        chat_full = {
            "model": "fake-model", "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4, "max_completion_tokens": 4, "temperature": 0.0, "top_k": 40, "top_p": 0.9,
            "min_p": 0.05, "seed": 123, "spec_k": 0, "prefix_reuse": False, "stream": False,
            "stream_options": {"include_usage": False}, "reasoning_effort": "low",
            "stop": ["ZZZ"], "n": 1, "user": "u1",
            "tools": [], "tool_choice": "auto", "parallel_tool_calls": True,
            "logprobs": True, "top_logprobs": 5,
        }
        assert set(chat_full.keys()) | {"prompt_token_ids"} == set(_SUPPORTED_CHAT_KEYS)
        assert _post(f"{base}/v1/chat/completions", chat_full)[0] == 200
        assert _post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "n": 2})[0] == 400
        assert _post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "n": True})[0] == 400
        assert _post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream_options": {"bad": 1}})[0] == 400
        assert _post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "unknown_xyz": 1})[0] == 400
        for path, body in (
            ("chat/completions", {"messages": [{"role": "user", "content": "hi"}]}), ("completions", {"prompt": "hi"}),
            ("messages", {"messages": [{"role": "user", "content": "hi"}]}), ("responses", {"input": "hi"}),
        ):
            for bad in (-2, 1.5, True, "40"):
                assert _post(f"{base}/v1/{path}", {**body, "max_tokens": 4, "top_k": bad})[0] == 400, (path, bad)
            for off in (0, -1, None):
                assert _post(f"{base}/v1/{path}", {**body, "max_tokens": 4, "top_k": off})[0] == 200, (path, off)

        comp_full = {
            "model": "fake-model", "prompt": "hi", "max_tokens": 4, "temperature": 0.0,
            "top_k": 40, "top_p": 0.9, "min_p": 0.05, "seed": 123, "spec_k": 0, "prefix_reuse": False,
            "stream": False, "stop": ["ZZZ"], "n": 1, "user": "u1",
            "logprobs": 5, "top_logprobs": 5,
        }
        assert set(comp_full.keys()) | {"prompt_token_ids"} == set(_SUPPORTED_COMPLETIONS_KEYS)
        assert _post(f"{base}/v1/completions", comp_full)[0] == 200

        msg_full = {
            "model": "fake-model", "system": "sys", "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4, "temperature": 0.0, "top_k": 40, "top_p": 0.9, "min_p": 0.05, "seed": 123,
            "spec_k": 0, "prefix_reuse": False, "stream": False, "reasoning_effort": "low",
            "stop_sequences": ["ZZZ"], "metadata": {"user_id": "u1"},
        }
        assert set(msg_full.keys()) == set(_SUPPORTED_MESSAGES_KEYS)
        assert _post(f"{base}/v1/messages", msg_full)[0] == 200

        resp_full = {
            "model": "fake-model", "instructions": "sys", "input": "hi", "max_output_tokens": 4,
            "max_tokens": 4, "temperature": 0.0, "top_k": 40, "top_p": 0.9, "min_p": 0.05, "seed": 123,
            "spec_k": 0, "prefix_reuse": False, "reasoning_effort": "low", "stream": False,
            "stop": ["ZZZ"], "user": "u1",
        }
        assert set(resp_full.keys()) == set(_SUPPORTED_RESPONSES_KEYS)
        assert _post(f"{base}/v1/responses", resp_full)[0] == 200

        # A7: Bad seed type -> 400 on all 4 dialects; missing seed with temp>0 -> random 64-bit ints
        for bad_seed in ("abc", True, 1.5):
            assert _post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "seed": bad_seed})[0] == 400
            assert _post(f"{base}/v1/completions", {"prompt": "hi", "seed": bad_seed})[0] == 400
            assert _post(f"{base}/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "seed": bad_seed})[0] == 400
            assert _post(f"{base}/v1/responses", {"input": "hi", "seed": bad_seed})[0] == 400
        ad.seen_seeds.clear()
        for _ in range(5):
            assert _post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0.7})[0] == 200
        assert len(set(ad.seen_seeds)) >= 4 and all(isinstance(s, int) and s >= 0 for s in ad.seen_seeds)
        assert isinstance(_resolve_seed({}, 0.8), int)

        # Vision rejection -> 400 across all dialects
        assert _post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]})[0] == 400
        assert _post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}]}]})[0] == 400
        assert _post(f"{base}/v1/messages", {"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "AA=="}}]}], "max_tokens": 16})[0] == 400
        assert _post(f"{base}/v1/responses", {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}]})[0] == 400
    finally:
        srv.shutdown()
        srv.server_close()
        eng.close()

    # --- Part 2 (A3): Stop strings must NOT match inside hidden reasoning tokens ---
    # Sequence: 30="think_a", 31="\n\nthink_b", 32="</think>", 33="Answer:", 34=" ok", 35="\n\n", 36="after"
    think_script = [30, 31, 32, 33, 34, 35, 36]
    ad_t = _ScriptedSpecAdapter(think_script, batch_emit=1)
    eng_t = InProcessEngine(ad_t, total_slots=1)
    srv_t = TTMXHTTPServer(("127.0.0.1", 0), eng_t, _ScriptedTokenizer(), model_name="fake-model")
    th_t = threading.Thread(target=srv_t.serve_forever, daemon=True)
    th_t.start()
    base_t = f"http://127.0.0.1:{srv_t.server_address[1]}"
    try:
        # Chat non-streaming: "\n\n" inside reasoning (token 31) must NOT stop; stops on token 35 in final!
        rc, body = _post(f"{base_t}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16, "temperature": 0.0, "stop": ["\n\n"],
        })
        assert rc == 200
        assert body["choices"][0]["message"]["content"] == "Answer: ok", f"A3 FAILED: {body}"
        assert body["choices"][0]["message"]["reasoning_content"] == "think_a\n\nthink_b", f"A3 FAILED: {body}"
        assert body["choices"][0]["finish_reason"] == "stop"

        # Chat streaming: same guarantee!
        sse = _post_sse(f"{base_t}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16, "temperature": 0.0, "stop": ["\n\n"], "stream": True,
        })
        chunks = [json.loads(l[6:]) for l in sse if l.startswith("data: ") and l != "data: [DONE]"]
        out_c = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        out_r = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        assert out_c == "Answer: ok", f"A3 stream FAILED: content={out_c!r}"
        assert out_r == "think_a\n\nthink_b", f"A3 stream FAILED: reasoning={out_r!r}"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # Anthropic /v1/messages non-streaming & streaming
        rc, body = _post(f"{base_t}/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16, "temperature": 0.0, "stop_sequences": ["\n\n"],
        })
        txt_blocks = [b["text"] for b in body["content"] if b.get("type") == "text"]
        thk_blocks = [b["thinking"] for b in body["content"] if b.get("type") == "thinking"]
        assert rc == 200 and txt_blocks == ["Answer: ok"] and thk_blocks == ["think_a\n\nthink_b"] and body["stop_reason"] == "stop_sequence"

        # /v1/responses
        rc, body = _post(f"{base_t}/v1/responses", {
            "input": "hi", "max_output_tokens": 16, "temperature": 0.0, "stop": ["\n\n"],
        })
        assert rc == 200 and body["output_text"] == "Answer: ok"

        # /v1/completions has no reasoning split -> stops on the FIRST "\n\n" (token 31)!
        rc, body = _post(f"{base_t}/v1/completions", {
            "prompt": "hi", "max_tokens": 16, "temperature": 0.0, "stop": ["\n\n"],
        })
        assert rc == 200 and body["choices"][0]["text"] == "think_a" and body["choices"][0]["finish_reason"] == "stop"
    finally:
        srv_t.shutdown()
        srv_t.server_close()
        eng_t.close()

    # --- Part 3 (A7): Streaming split UTF-8 never emits U+FFFD mid-stream ---
    ad_u = _ScriptedSpecAdapter([10, 40, 41, 13], batch_emit=1)
    eng_u = InProcessEngine(ad_u, total_slots=1)
    srv_u = TTMXHTTPServer(("127.0.0.1", 0), eng_u, _ScriptedTokenizer(), model_name="fake-model")
    th_u = threading.Thread(target=srv_u.serve_forever, daemon=True)
    th_u.start()
    base_u = f"http://127.0.0.1:{srv_u.server_address[1]}"
    try:
        sse = _post_sse(f"{base_u}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8, "temperature": 0.0, "stream": True,
        })
        chunks = [json.loads(l[6:]) for l in sse if l.startswith("data: ") and l != "data: [DONE]"]
        deltas = [c["choices"][0]["delta"].get("content", "") for c in chunks]
        assert all("\ufffd" not in d for d in deltas), f"A7 FAILED: emitted U+FFFD in stream deltas={deltas!r}"
        assert "".join(deltas) == "Heléld!", f"A7 FAILED: got {''.join(deltas)!r}"
    finally:
        srv_u.shutdown()
        srv_u.server_close()
        eng_u.close()

    # --- Part 4 (A5): Batched server (total_slots=4) concurrent stop + zero leaked slots/blocks ---
    ad_b = _ScriptedSpecAdapter(script, batch_emit=1)
    eng_b = InProcessEngine(ad_b, total_slots=4)
    free_b0 = eng_b._kv_pool.num_free_blocks
    srv_b = TTMXHTTPServer(("127.0.0.1", 0), eng_b, _ScriptedTokenizer(), model_name="fake-model")
    th_b = threading.Thread(target=srv_b.serve_forever, daemon=True)
    th_b.start()
    base_b = f"http://127.0.0.1:{srv_b.server_address[1]}"
    try:
        results: List[Tuple[int, str, str]] = []
        n_to_stop = script.index(17) + 1  # with this limit the engine ends the answer at the token that completes the stop
        def _worker(i: int):
            if i % 2 == 0:
                rc, body = _post(f"{base_b}/v1/chat/completions", {
                    "prompt_token_ids": [1] * 64,
                    "max_tokens": n_to_stop if i > 1 else 32, "temperature": 0.0, "stop": ["STOP_HERE"],
                }, headers={"X-EMX-Tenant": f"t{i}"})
                results.append((rc, body["choices"][0]["message"]["content"], body["choices"][0]["finish_reason"]))
            else:
                sse = _post_sse(f"{base_b}/v1/chat/completions", {
                    "prompt_token_ids": [1] * 64,
                    "max_tokens": n_to_stop if i > 1 else 32, "temperature": 0.0, "stop": ["STOP_HERE"], "stream": True,
                }, headers={"X-EMX-Tenant": f"t{i}"})
                cks = [json.loads(l[6:]) for l in sse if l.startswith("data: ") and l != "data: [DONE]"]
                txt = "".join(c["choices"][0]["delta"].get("content", "") for c in cks)
                results.append((200, txt, cks[-1]["choices"][0]["finish_reason"]))

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
        assert len(results) == 4
        for rc, txt, fr in results:
            assert rc == 200 and txt == "Hello world! " and fr == "stop", f"A5 FAILED: {results}"
        until(lambda: eng_b.requests_served == 4 and not eng_b._sched.active)
        assert eng_b.requests_served == 4, f"A5 FAILED: {eng_b.requests_served} requests counted, not 4"
        assert eng_b._sched is not None and len(eng_b._sched.active) == 0, "A5 FAILED: slot leaked on batched stop!"
        assert eng_b._kv_pool.num_free_blocks == free_b0, "A5 FAILED: KV block leaked on batched stop!"
    finally:
        srv_b.shutdown()
        srv_b.server_close()
        eng_b.close()


def test_loaded_runtime_info_and_flag_mismatch_fails_startup() -> None:
    """/health + /props report loaded state; verify_loaded_config fails startup on any mismatch; CLI refuses multi-slot subprocess."""
    from ttmx.api.server import verify_loaded_config
    from ttmx.cli import main as cli_main

    class _LoadedInfoAdapter(_ScriptedSpecAdapter):
        def loaded_runtime_info(self) -> Dict[str, Any]:
            return {
                "precision": "bfp8",
                "bfp8_classes": ["gdn_in_proj", "lm_head"],
                "weight_override_sha256": "deadbeef" * 8,
                "total_slots": 4,
                "max_ctx": 33024,
                "ttnn_version": "0.86.0-dev20261221",
                "tt_metal_pin": "cand",
            }

    ad = _LoadedInfoAdapter([10, 11], batch_emit=1)
    eng = InProcessEngine(ad, total_slots=4)
    srv = TTMXHTTPServer(("127.0.0.1", 0), eng, _ScriptedTokenizer(), model_name="fake-model")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        for ep in ("/health", "/props"):
            with urllib.request.urlopen(f"{base}{ep}", timeout=60.0) as r:
                body = json.loads(r.read().decode("utf-8"))
            assert body["precision"] == "bfp8", f"{ep}: {body}"
            assert body["bfp8_classes"] == ["gdn_in_proj", "lm_head"], f"{ep}: {body}"
            assert body["weight_override_sha256"] == "deadbeef" * 8, f"{ep}: {body}"
            assert body["total_slots"] == 4, f"{ep}: {body}"
            if ep == "/health":
                assert body["max_seq_len"] == 33024, f"{ep}: {body}"
            else:
                assert body["default_generation_settings"]["n_ctx"] == 33024, f"{ep}: {body}"
            assert body["ttnn_version"] == "0.86.0-dev20261221", f"{ep}: {body}"
            assert body["tt_metal_pin"] == "cand", f"{ep}: {body}"

        # Matching expected config succeeds
        verify_loaded_config(
            eng,
            expected_precision="bfp8",
            expected_slots=4,
            expected_max_ctx=33024,
            expected_pin="cand",
        )
        # Mismatch on each field raises RuntimeError
        for kw in (
            {"expected_precision": "release"},
            {"expected_slots": 8},
            {"expected_max_ctx": 262144},
            {"expected_pin": "pinned"},
        ):
            failed = False
            try:
                verify_loaded_config(eng, **kw)  # type: ignore[arg-type]
            except RuntimeError:
                failed = True
            assert failed, f"verify_loaded_config should have failed for {kw}"
    finally:
        srv.shutdown()
        srv.server_close()
        eng.close()

    # CLI must refuse --max-num-seqs > 1 without --in-process
    refused = False
    try:
        cli_main(["serve", "--max-num-seqs", "8"])
    except SystemExit as exc:
        refused = "--in-process" in str(exc)
    assert refused, "CLI must refuse --max-num-seqs > 1 without --in-process"


if __name__ == "__main__":
    test_a7_stop_matcher_and_utf8_holdback()
    test_a1_batched_worker_loop_planted_corruption()
    test_a2_verify_span_allocation_and_bounds()
    test_a3_a4_a5_a6_a7_http_all_dialects_and_batched()
    test_loaded_runtime_info_and_flag_mismatch_fails_startup()
    print("ALL STEP A SERVING-CORRECTNESS TESTS PASSED (A1-A7 + RUNTIME-INFO)")
