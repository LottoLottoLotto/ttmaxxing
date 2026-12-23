# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# HTTP/1.1 + Strata engine protocol client adapted from Strata serve/server.py
# (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors).
"""TTMaxxing HTTP server (depends ONLY on ttmx.core and stdlib — zero model/backend imports).

Supports both:
  - InProcessEngine (for Docker / emx single-process-tree launch with clean SIGTERM teardown)
  - EngineClient (for host HTTP server driving a subprocess over Strata's stdin/stdout protocol)
"""
from __future__ import annotations

import json
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Sequence, Tuple

from ttmx import __version__
from ttmx.core.interfaces import GroupPrompt, SamplingConfig, StepCmd, TTModelAdapter
from ttmx.core.failures import free_frames
from ttmx.core.kv_pool import KVBlockPool
from ttmx.core.prefix_store import DEFAULT_BUDGET_GB, PrefixCache, PrefixStore
from ttmx.core.chunk_plan import ONE_ROW_PROMPT_LIMIT, takes_guess
from ttmx.core.scheduler import HybridScheduler, ScheduledRequest, compute_yield_policy
from ttmx.core.stop import StopMatcher, normalize_stop_strings
from ttmx.core.stream_text import AnswerText, StreamText


_SUPPORTED_CHAT_KEYS = frozenset({
    "model", "messages", "prompt_token_ids", "max_tokens", "max_completion_tokens",
    "temperature", "top_k", "top_p", "min_p", "seed", "spec_k", "prefix_reuse", "stream",
    "stream_options", "reasoning_effort", "stop", "n", "user",
})
_SUPPORTED_COMPLETIONS_KEYS = frozenset({
    "model", "prompt", "prompt_token_ids", "max_tokens", "temperature", "top_k", "top_p",
    "min_p", "seed", "spec_k", "prefix_reuse", "stream", "stop", "n", "user",
})
_SUPPORTED_MESSAGES_KEYS = frozenset({
    "model", "system", "messages", "max_tokens", "temperature", "top_k", "top_p", "min_p",
    "seed", "spec_k", "prefix_reuse", "stream", "reasoning_effort", "stop_sequences",
    "metadata",
})
_SUPPORTED_RESPONSES_KEYS = frozenset({
    "model", "instructions", "input", "max_output_tokens", "max_tokens", "temperature",
    "top_k", "top_p", "min_p", "seed", "spec_k", "prefix_reuse", "reasoning_effort", "stream",
    "stop", "user",
})

_VISION_PART_TYPES = frozenset({
    "image", "image_url", "input_image", "video", "video_url", "input_video",
})


# The efforts the model was trained with, and what clients have been sending before: these go into the prompt as they are.
REASONING_EFFORTS = ("low", "high", "max", "none", "medium")
DEFAULT_REASONING_EFFORT = "high"  # the model card's
REASONING_EFFORT_ALIASES = {"minimal": "low", "xhigh": "max"}  # other names that clients send


def _validate_request_params(req: Dict[str, Any], allowed: frozenset[str]) -> Optional[str]:
    """Strict 400 validation: reject unknown or unsupported request parameters."""
    unknown = sorted(k for k in req.keys() if k not in allowed)
    if unknown:
        return f"unsupported parameter(s): {', '.join(unknown)}"
    if "n" in req:
        if isinstance(req["n"], bool) or not isinstance(req["n"], int) or req["n"] != 1:
            return f"unsupported parameter value: n={req['n']} (only n=1 is supported)"
    top_k = req.get("top_k")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < -1):
        return f"invalid parameter: top_k must be an integer >= -1 (0 and -1 turn it off), got {top_k!r}"
    effort = req.get("reasoning_effort")
    if effort is not None and effort not in (*REASONING_EFFORTS, *REASONING_EFFORT_ALIASES):
        return f"invalid parameter: reasoning_effort must be low, high or max (none, minimal, medium and xhigh also work), got {effort!r}"
    if "stream_options" in req and req["stream_options"] is not None:
        so = req["stream_options"]
        if not isinstance(so, dict):
            return "invalid parameter: stream_options must be an object"
        bad_so = sorted(k for k in so.keys() if k not in ("include_usage",))
        if bad_so:
            return f"unsupported stream_options key(s): {', '.join(bad_so)}"
    return None


def _resolve_seed(req: Dict[str, Any], temperature: float) -> int:
    """Return explicit integer seed if given, else a fresh random 63-bit seed when sampling."""
    raw = req.get("seed")
    if raw is not None:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"seed must be an integer, got {type(raw).__name__}")
        return int(raw)
    if temperature > 0.0:
        return secrets.randbits(63)
    return 42


def _check_multimodal_parts(req: Dict[str, Any], has_vision: bool) -> Optional[str]:
    """Reject image/video content parts with 400 when the loaded model does not support vision."""
    if has_vision:
        return None

    def _scan_content(content: Any) -> Optional[str]:
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    ptype = str(part.get("type", "")).lower()
                    if ptype in _VISION_PART_TYPES or "image_url" in part or "video_url" in part:
                        return f"model does not support vision/video inputs (rejected content part type={ptype or 'media'!r})"
        return None

    for key in ("messages", "input"):
        val = req.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    err = _scan_content(item.get("content"))
                    if err:
                        return err
                    # Also handle direct part lists in OpenAI Responses `input`
                    ptype = str(item.get("type", "")).lower()
                    if ptype in _VISION_PART_TYPES:
                        return f"model does not support vision/video inputs (rejected input type={ptype!r})"
    err = _scan_content(req.get("system"))
    if err:
        return err
    return None


class TokenizerLike(Protocol):
    THINK_START: Optional[int]
    THINK_END: Optional[int]

    def format_chat(self, messages: List[Dict[str, Any]], reasoning_effort: str) -> List[int]: ...
    def likely_first(self, prompt_ids: List[int], reasoning_effort: str) -> Optional[int]: ...
    def encode_text(self, text: str) -> List[int]: ...
    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str: ...
    def split_thinking_and_final(self, gen_ids: List[int]) -> Tuple[List[int], List[int]]: ...
    def stream_text(self) -> StreamText: ...


class EngineDriver(Protocol):
    ready: bool
    max_ctx: int
    total_slots: int
    has_vision: bool
    startup_s: float
    requests_served: int
    lock: threading.Lock

    def count_served(self) -> None: ...
    def generate(self, prompt_ids: List[int], max_new: int, **kwargs: Any) -> Iterator[Tuple[str, Any]]: ...
    def loaded_runtime_info(self) -> Dict[str, Any]:
        """Return actual LOADED runtime configuration from the adapter (never CLI flags)."""
        rt_fn = getattr(self.adapter, "loaded_runtime_info", None)
        rt = dict(rt_fn()) if callable(rt_fn) else {}
        rt.setdefault("precision", str(getattr(self.adapter, "precision", "fake")))
        rt.setdefault("bfp8_classes", [])
        rt.setdefault("weight_override_sha256", None)
        rt.setdefault("total_slots", int(self.total_slots))
        rt.setdefault("max_ctx", int(self.max_ctx))
        rt.setdefault("ttnn_version", "fake")
        rt.setdefault("tt_metal_pin", "fake")
        return rt

    def evict_tenant(self, tenant_id: str) -> Tuple[int, int]: ...
    def close(self) -> None: ...


class AdmissionRejectedError(Exception):
    """Structured admission rejection (HTTP 400 invalid/oversized or HTTP 429 busy/timeout)."""

    def __init__(self, status_code: int, message: str, *, retry_after: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.message = str(message)
        self.retry_after = retry_after


class _Events(queue.SimpleQueue):
    """What a request's client gets. Clients turn tokens into text and send it, and a decode step that is about to be
    launched would wait for them (Python's global lock). With several users that costs more than a millisecond per step,
    so their tokens are held until the next step runs on the device. One user would gain nothing."""

    def __init__(self) -> None:
        self._held: List[Tuple[str, Any]] = []

    def hold(self, item: Tuple[str, Any]) -> None:
        self._held.append(item)

    def hand_out(self) -> None:
        for item in self._held:
            super().put(item)
        self._held.clear()

    def put(self, item: Optional[Tuple[str, Any]]) -> None:
        self.hand_out()
        super().put(item)


class _ServedRequests:
    """Counts every answered request once: when its client takes the end of the answer, or by the HTTP handler when a stop
    string ends it before. The engine cannot count by itself: it may reach the end while the handler finds the stop."""

    def __init__(self) -> None:
        self.requests_served = 0
        self._served_lock = threading.Lock()

    def count_served(self) -> None:
        with self._served_lock:
            self.requests_served += 1


class InProcessEngine(_ServedRequests):
    """Drives a TTModelAdapter directly in-process (ideal for Docker + emx SIGTERM lifecycle)."""

    def __init__(
        self,
        adapter: TTModelAdapter,
        total_slots: int = 1,
        *,
        max_queue_depth: Optional[int] = None,
        queue_timeout_s: Optional[float] = None,
        wipe_slice_concurrent: Optional[int] = None,
        wipe_slice_idle: Optional[int] = None,
        concurrent_decode_share: Optional[float] = None,
        prefix_cache_gb: float = DEFAULT_BUDGET_GB,
    ) -> None:
        self.adapter = adapter
        info = adapter.describe()
        self.info = info
        self.max_ctx = info.max_ctx
        self.total_slots = int(total_slots)
        self.has_vision = info.has_vision
        self.startup_s = float(getattr(adapter, "startup_s", 0.0))
        self.ready = True
        self.health_state = "ready"
        super().__init__()
        self.queue_wait_s_total = 0.0
        self.prefill_s_total = 0.0
        self.decode_s_total = 0.0
        self.prefill_tokens_total = 0
        self.decode_tokens_total = 0
        self.mid_prefill_untraced_fallbacks = 0
        self._concurrent_decode_share = max(
            0.10,
            min(
                0.85,
                float(concurrent_decode_share)
                if concurrent_decode_share is not None
                else float(os.environ.get("TTMX_CONCURRENT_DECODE_SHARE", "0.50")),
            ),
        )
        self._last_decode_step_ms: float = 30.0
        self._last_pf_slice_ms: float = 75.0
        self._yield_budget_override_s: Optional[float] = (
            float(os.environ["TTMX_PREFILL_YIELD_MS"]) / 1000.0
            if ("TTMX_PREFILL_YIELD_MS" in os.environ and concurrent_decode_share is None)
            else None
        )
        self._decode_steps_per_yield = 1
        self.concurrent_decode_time_s: float = 0.0
        self.concurrent_prefill_time_s: float = 0.0
        self.lock = threading.Lock()
        self._eos = set(info.eos_token_ids)
        blocks_per_slot = (info.max_ctx + info.kv_block_size - 1) // info.kv_block_size
        adapter_pool_blocks = getattr(adapter, "kv_pool_blocks", None)
        if adapter_pool_blocks is not None and int(adapter_pool_blocks) > 0:
            pool_num_blocks = int(adapter_pool_blocks) + 1  # +1 for reserved sentinel block 0
        else:
            pool_num_blocks = max(64, self.total_slots * blocks_per_slot + self.total_slots + 4)
        self._kv_pool = KVBlockPool(
            num_blocks=pool_num_blocks,
            block_size=info.kv_block_size,
            assert_ownership=True,
        )
        self._max_queue_depth = max(
            1,
            int(max_queue_depth) if max_queue_depth is not None else int(os.environ.get("TTMX_MAX_QUEUE_DEPTH", "64")),
        )
        self._queue_timeout_s = max(
            0.05,
            float(queue_timeout_s) if queue_timeout_s is not None else float(os.environ.get("TTMX_QUEUE_TIMEOUT_S", "300.0")),
        )
        self._wipe_slice_concurrent = max(
            1,
            int(wipe_slice_concurrent) if wipe_slice_concurrent is not None else int(os.environ.get("TTMX_WIPE_SLICE_BLOCKS", "128")),
        )
        self._wipe_slice_idle = max(
            1,
            int(wipe_slice_idle) if wipe_slice_idle is not None else int(os.environ.get("TTMX_WIPE_SLICE_IDLE_BLOCKS", "512")),
        )
        budget = prefix_cache_gb * 1e9 if adapter.supports_prefix_cache else 0
        self._batches_draft = bool(getattr(adapter, "batches_draft", False))
        self._prefixes = PrefixCache(PrefixStore(int(budget)), adapter, self._kv_pool)
        self._req_n = 0
        self.lone_requests_off_first_blocks = 0  # lone users whose KV blocks are not 1..n (see run_neighbour_gate.py)
        self.prompts_prefilled_together = 0
        self.wrong_guesses = 0
        self._closed = False
        self._sched: Optional[HybridScheduler] = None
        self._sched_cond = threading.Condition()
        self._req_meta: Dict[str, dict] = {}
        self._holding: List[_Events] = []
        self._worker: Optional[threading.Thread] = None
        if self.total_slots > 1:
            d_quant = int(os.environ.get("TTMX_DECODE_QUANTUM", "1"))
            if self._yield_budget_override_s is not None:
                self._block_yield_budget_s = self._yield_budget_override_s
                self._decode_steps_per_yield = 1
            else:
                self._block_yield_budget_s, self._decode_steps_per_yield = compute_yield_policy(
                    self._concurrent_decode_share, self._last_decode_step_ms, block_ms=self._last_pf_slice_ms
                )
            self._sched = HybridScheduler(
                max_slots=self.total_slots,
                decode_steps_per_prefill_chunk=d_quant,
            )
            self._worker = threading.Thread(target=self._batched_worker_loop, name="ttmx-batched-sched", daemon=True)
            self._worker.start()

    def _assert_batched_prefill_blocks(self, req: ScheduledRequest, start_pos: int, n_tokens: int) -> None:
        assert self._sched is not None
        if req.is_preparing:
            raise AssertionError(
                f"KV write before its blocks are ready: req={req.req_id} pending={len(req.pending_wipe_blocks)}"
            )
        bs = self.info.kv_block_size
        with self._sched_cond:
            req_blocks = {
                r.req_id: (r.tenant_id, r.block_ids, len(r.block_ids))
                for r in self._sched.active.values()
                if not r.cancelled and not r.finished and r.block_ids
            }
        self._kv_pool.assert_valid_step(req_blocks)
        if n_tokens > 0:
            b0 = start_pos // bs
            b1 = (start_pos + n_tokens - 1) // bs
            for bi in range(b0, b1 + 1):
                if bi >= len(req.block_ids):
                    raise AssertionError(f"KV write out-of-range: req={req.req_id} block_idx={bi} >= len={len(req.block_ids)}")
                self._kv_pool.assert_can_write(req.block_ids[bi], req.tenant_id, req.req_id)

    def _assert_batched_decode_blocks(
        self,
        live: Sequence[ScheduledRequest],
        *,
        spec_mode: bool,
        check_all_active: bool = True,
    ) -> None:
        assert self._sched is not None
        bs = self.info.kv_block_size
        if check_all_active:
            with self._sched_cond:
                req_blocks = {
                    r.req_id: (r.tenant_id, r.block_ids, len(r.block_ids))
                    for r in self._sched.active.values()
                    if not r.cancelled and not r.finished and r.block_ids
                }
        else:
            req_blocks = {
                r.req_id: (r.tenant_id, r.block_ids, len(r.block_ids))
                for r in live
                if not r.cancelled and not r.finished and r.block_ids
            }
        self._kv_pool.assert_valid_step(req_blocks)
        max_verify = (1 + max(0, int(self.info.max_draft_k))) if spec_mode else 1
        for r in live:
            if r.is_preparing:
                raise AssertionError(
                    f"KV write before its blocks are ready: req={r.req_id} pending={len(r.pending_wipe_blocks)}"
                )
            if r.is_prefilling:
                p0, p1 = r.prefill_pos, r.prefill_pos
            else:
                # A2: Device verify always writes the full 1+K span regardless of rem_new!
                span = max_verify if spec_mode else 1
                if not spec_mode and self._batches_draft and r.sampling.spec_k != 0 and r.decode_pos + 1 < bs * len(r.block_ids):
                    span = 2
                p0, p1 = r.decode_pos, r.decode_pos + span - 1
            for bi in range(p0 // bs, p1 // bs + 1):
                if bi >= len(r.block_ids):
                    raise AssertionError(f"KV write out-of-range: req={r.req_id} block_idx={bi} >= len={len(r.block_ids)}")
                self._kv_pool.assert_can_write(r.block_ids[bi], r.tenant_id, r.req_id)

    def _finish_batched_req(self, req: ScheduledRequest, reason: str) -> None:
        meta = self._req_meta.pop(req.req_id, None)
        slot = req.slot
        if slot >= 0:
            self.adapter.reset_slot(slot)
            assert self._sched is not None
            self._sched.release(slot)
        if req.block_ids:
            self._kv_pool.release_blocks(req.block_ids, req.req_id)
            req.block_ids = []
        req.pending_wipe_blocks.clear()
        req.restore = None
        self._kv_pool.release_req_mutable_blocks(req.req_id)
        req.finished = True
        req.finish_reason = reason
        if meta is not None and not req.cancelled:
            decode_s = max(0.0, time.perf_counter() - meta["t_dec0"]) if meta["t_dec0"] > 0 else 0.0
            self.decode_s_total += decode_s
            self.decode_tokens_total += len(req.generated_ids)
            meta["out_q"].put((
                "done",
                {
                    "generated": len(req.generated_ids),
                    "prompt_len": len(req.prompt_ids) - (req.guess is not None),
                    "prompt_ms": meta["prompt_ms"],
                    "decode_ms": decode_s * 1000.0,
                    "finish_reason": reason,
                    "accepted": meta.get("accepted", 0),
                    "drafted": meta.get("drafted", 0),
                    "reused": req.reused_tokens,
                    "device_decode_ms": meta["dev_dec_ms"],
                    "cycles": meta["cycles"],
                },
            ))
            meta["out_q"].put(None)
        elif meta is not None:
            meta["out_q"].put(None)

    def _wipe_one_slice(self, req: ScheduledRequest, max_blocks: int) -> int:
        """Wipe up to `max_blocks` from `req.pending_wipe_blocks` in-place."""
        if req.cancelled or req.finished or not req.pending_wipe_blocks:
            return 0
        prep_slice = getattr(self.adapter, "prepare_blocks_slice", None)
        if prep_slice is not None:
            return int(prep_slice(req.pending_wipe_blocks, max_blocks=max_blocks))
        prep = getattr(self.adapter, "prepare_blocks", None)
        if prep is not None:
            n = min(int(max_blocks), len(req.pending_wipe_blocks))
            chunk = req.pending_wipe_blocks[:n]
            prep(chunk)
            del req.pending_wipe_blocks[:n]
            return n
        req.pending_wipe_blocks.clear()
        return 0

    def _prepare_one_slice(self, req: ScheduledRequest, max_wipe_blocks: int) -> None:
        """One bounded step towards a request's first prefill: rows of a saved prefix, then the wipe of the other blocks."""
        if req.cancelled or req.finished:
            return
        if req.restore is None or not req.restore.writes:
            self._wipe_one_slice(req, max_wipe_blocks)
            return
        meta = self._req_meta.get(req.req_id)
        self._mark_started(meta)
        try:
            self._prefixes.restore_slice(req.restore)
        except Exception as exc:
            self._fail(req, exc)

    def _mark_started(self, meta: Optional[Dict[str, Any]]) -> None:
        """The request's waiting time ends here."""
        if meta is not None and meta["t_pre0"] == 0.0:
            meta["t_pre0"] = time.perf_counter()
            self.queue_wait_s_total += meta["t_pre0"] - meta["t_sub"]

    def _assign_blocks(self, req: ScheduledRequest, need: int, has_wipe: bool) -> None:
        """Give an admitted request its blocks, and the longest saved prefix of its prompt."""
        req.block_ids = self._kv_pool.alloc_blocks(need, req.tenant_id, req.req_id)
        if req.prefix_reuse:
            req.restore = self._prefixes.find(req.tenant_id, req.prompt_ids, req.block_ids)
            if req.restore is not None:
                req.reused_tokens = req.prefill_pos = req.restore.prefix.cut
            req.save_points = self._prefixes.store.save_points(req.tenant_id, req.prompt_ids, req.reused_tokens)
        if has_wipe:  # the rows of a prefix fill their blocks completely
            req.pending_wipe_blocks = req.block_ids[req.reused_tokens // self.info.kv_block_size :]

    def _prefix_args(self, req: ScheduledRequest, end: int, whole_prompt: bool) -> Dict[str, Any]:
        """The arguments of `prefill_chunk` that resume from a saved state and save new ones, for tokens up to `end`."""
        cuts = tuple(c for c in req.save_points if req.prefill_pos < c <= end)
        restore, req.restore = req.restore, None
        if cuts or restore is not None or whole_prompt:  # a lone user's drafts also overwrite what a save may still read
            self._prefixes.finish_state()

        def on_saved(cut: int, reads: List[Callable[[], Any]]) -> None:
            self._prefixes.start_save(req.tenant_id, req.prompt_ids, cut, req.block_ids, reads)
            if cut != cuts[-1]:
                self._prefixes.finish_state()  # the next one needs the buffer

        return {"prefix_state": restore.prefix.state if restore is not None else None, "save_at": cuts, "on_saved": on_saved}

    @staticmethod
    def _report_error(exc: Exception) -> None:
        """Log an error of the model, and free the device memory it holds before anything else runs."""
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        free_frames(exc)

    def _hand_out(self) -> None:
        """Give the clients the tokens of the last step. Called when the next step is launched, or before other work."""
        for events in self._holding:
            events.hand_out()
        self._holding.clear()

    def _start_over(self, req: ScheduledRequest) -> None:
        """The answer does not begin with the guess: prefill the prompt without it, into the same blocks."""
        self.wrong_guesses += 1
        self._prefixes.finish_state()
        self.adapter.reset_slot(req.slot)
        req.prompt_ids, req.guess = req.prompt_ids[:-1], None
        req.prefill_pos = req.reused_tokens = 0
        req.save_points = ()

    def _end_of_prompt(self, req: ScheduledRequest, tokens: int, first_tok: int, info: Dict[str, Any]) -> None:
        """The last `tokens` of a prompt are prefilled and gave the first token, or the first two if one was guessed."""
        if req.guess is not None and info["before"] != req.guess:
            self.prefill_tokens_total += tokens
            self._start_over(req)
            return
        new = [first_tok] if req.guess is None else [req.guess, first_tok]
        req.prefill_pos = req.decode_pos = len(req.prompt_ids)
        self.prefill_tokens_total += tokens
        meta, t_now = self._req_meta.get(req.req_id), time.perf_counter()
        if meta is not None:
            p_s = t_now - meta["t_pre0"]
            meta["prompt_ms"] = p_s * 1000.0
            self.prefill_s_total += p_s
            meta["t_dec0"] = t_now
            meta["out_q"].put(("reused", req.reused_tokens))
            for token in new:
                meta["out_q"].put(("tok", token))
        req.generated_ids += new
        done_reason = "stop" if first_tok in self._eos else ("length" if len(req.generated_ids) >= req.max_new_tokens else "")
        if done_reason:
            with self._sched_cond:
                self._finish_batched_req(req, done_reason)

    def _prefill_group(self, first: ScheduledRequest) -> List[ScheduledRequest]:
        """`first`, whose turn it is, and the short prompts that can be prefilled with it, in the order they came. Takes
        only requests that are here already. The wipe of their blocks may take one slice in all."""
        room = int(getattr(self.adapter, "prefill_group", 1))

        def fits(r: ScheduledRequest) -> bool:
            return (r.is_prefilling and r.prefill_pos == 0 and not r.cancelled and not r.finished and bool(r.block_ids)
                    and r.restore is None and not r.save_points and self.adapter.groups_prefill(len(r.prompt_ids)))

        if room <= 1 or not fits(first):
            return [first]
        with self._sched_cond:
            others = sorted((r for r in self._sched.active.values() if r is not first and fits(r)), key=lambda r: r.enqueued_at)
        group, wipe = [first], self._wipe_slice_concurrent
        for r in others:
            if len(group) == room:
                break
            if len(r.pending_wipe_blocks) <= wipe:
                wipe -= self._wipe_one_slice(r, wipe) if r.pending_wipe_blocks else 0
                group.append(r)
        return group

    def _prefill_together(self, group: Sequence[ScheduledRequest]) -> None:
        ready = []
        for r in group:
            self._mark_started(self._req_meta.get(r.req_id))
            try:
                if not r.cancelled:  # otherwise the next turn frees its slot and blocks
                    self._assert_batched_prefill_blocks(r, 0, len(r.prompt_ids))
                    ready.append(r)
            except Exception as exc:
                self._fail(r, exc)
        if not ready:
            return
        try:
            first_tokens = self.adapter.prefill_together([
                GroupPrompt(slot=r.slot, tokens=tuple(r.prompt_ids), block_table=tuple(r.block_ids), sampling=r.sampling,
                            last_is_guess=r.guess is not None) for r in ready])
        except Exception as exc:
            for r in ready:
                self._fail(r, exc)
            return
        self.prompts_prefilled_together += len(ready)
        for r, (token, info) in zip(ready, first_tokens, strict=True):
            self._end_of_prompt(r, len(r.prompt_ids), token, info)

    def _fail(self, req: ScheduledRequest, exc: Exception) -> None:
        self._report_error(exc)
        meta = self._req_meta.get(req.req_id)
        if meta is not None:
            meta["out_q"].put(("error", exc))
        with self._sched_cond:
            req.cancelled = True
            self._finish_batched_req(req, "error")

    def _batched_worker_loop(self) -> None:
        assert self._sched is not None
        bs = self.info.kv_block_size
        has_wipe = (
            getattr(self.adapter, "prepare_blocks_slice", None) is not None
            or getattr(self.adapter, "prepare_blocks", None) is not None
        )
        while True:
            wip_req: Optional[ScheduledRequest] = None
            with self._sched_cond:
                while not (self._closed or self._sched.active or self._sched._tenant_order or self._prefixes.saving):
                    self._sched_cond.wait(timeout=0.05)
                if self._closed:
                    self._hand_out()
                    break
                # Step B-2: Expire queued requests whose wait exceeded queue_timeout_s -> HTTP 429
                expired = self._sched.expire_timed_out_queued(time.monotonic(), self._queue_timeout_s)
                for er in expired:
                    er.finished = True
                    er.finish_reason = "timeout"
                    m_exp = self._req_meta.pop(er.req_id, None)
                    if m_exp is not None:
                        m_exp["out_q"].put(
                            (
                                "error",
                                AdmissionRejectedError(
                                    429,
                                    "server busy: KV pool capacity wait timed out",
                                    retry_after=1,
                                ),
                            )
                        )
                        m_exp["out_q"].put(None)
                for s in list(self._sched.active.keys()):
                    r = self._sched.active[s]
                    if r.cancelled:
                        self._finish_batched_req(r, "cancelled")
                kind, batch = self._sched.next_turn(
                    free_blocks=self._kv_pool.num_free_blocks,
                )
                for r in list(self._sched.active.values()):
                    if not r.block_ids and not r.cancelled:
                        extra_k = 0 if r.sampling.spec_k == 0 else max(0, int(self.info.max_draft_k))
                        total_pos = min(self.max_ctx, len(r.prompt_ids) - (r.guess is not None) + r.max_new_tokens + extra_k)
                        need = max(1, (total_pos + bs - 1) // bs)
                        try:
                            self._assign_blocks(r, need, has_wipe)
                        except RuntimeError as exc:
                            m_err = self._req_meta.get(r.req_id)
                            if m_err is not None:
                                m_err["out_q"].put(("error", exc))
                            r.cancelled = True
                            self._finish_batched_req(r, "oom")
                # Never allow a request with unwiped blocks into prefill or decode
                if batch:
                    batch = [r for r in batch if not r.is_preparing and not r.cancelled and not r.finished]
                    if not batch:
                        kind = "idle"
                for r in sorted(self._sched.active.values(), key=lambda x: x.slot):
                    if r.is_preparing and not r.cancelled and not r.finished:
                        wip_req = r
                        break
                requests_wait = bool(self._sched._tenant_order)  # perhaps for blocks that a save holds
            if kind == "idle" or not batch:
                self._hand_out()
                if wip_req is not None:
                    self._prepare_one_slice(wip_req, self._wipe_slice_idle)
                else:
                    self._prefixes.save_slice(urgent=True)
                continue

            # B7-2: If >1 request is now active while solo-spec (slot 0 MTP) was active, demote seamlessly (~0.4 ms)
            if getattr(self.adapter, "is_solo_spec_active", lambda: False)():
                with self._sched_cond:
                    n_live_all = sum(1 for r in self._sched.active.values() if not r.cancelled and not r.finished)
                if n_live_all > 1:
                    self._hand_out()
                    self.adapter.demote_solo_spec_to_batched()

            # B7-2: Lone request on slot 0 uses NemoChonkSpecRunner directly (100% parity with 1-slot!)
            if kind == "prefill" and getattr(self.adapter, "supports_solo_spec", False):
                with self._sched_cond:
                    is_truly_solo = (
                        len(self._sched.active) == 1
                        and not self._sched._tenant_order
                        and batch[0].slot == 0
                        and batch[0].prefill_pos == batch[0].reused_tokens
                    )
                if is_truly_solo:
                    req = batch[0]
                    if req.block_ids != list(range(1, len(req.block_ids) + 1)):
                        self.lone_requests_off_first_blocks += 1
                    meta = self._req_meta.get(req.req_id)
                    self._mark_started(meta)
                    rest = req.prompt_ids[req.reused_tokens :]
                    try:
                        self._assert_batched_prefill_blocks(req, req.reused_tokens, len(rest))
                        first_tok, info = self.adapter.prefill_chunk(
                            0,
                            rest,
                            req.reused_tokens,
                            req.block_ids,
                            req.sampling,
                            is_final=True,
                            use_solo_spec=True,
                            full_prompt_ids=req.prompt_ids,
                            last_is_guess=req.guess is not None,
                            **self._prefix_args(req, len(req.prompt_ids), whole_prompt=True),
                        )
                    except Exception as exc:
                        self._fail(req, exc)
                        continue
                    self._end_of_prompt(req, len(rest), first_tok, info)
                    continue

            # Short prompts join the decode steps row by row, as they do alone. The tail of a longer prompt must not:
            # alone it is a chunk.
            def _is_short_cobatch(r: ScheduledRequest) -> bool:
                return (
                    r.is_prefilling
                    and not r.cancelled
                    and not r.finished
                    and not r.is_preparing
                    and len(r.prompt_ids) < ONE_ROW_PROMPT_LIMIT
                )

            if kind == "prefill" and _is_short_cobatch(batch[0]):
                with self._sched_cond:
                    long_pf = [
                        r for r in self._sched.active.values()
                        if r.is_prefilling and not r.cancelled and not r.finished and not r.is_preparing and len(r.prompt_ids) >= ONE_ROW_PROMPT_LIMIT
                    ]
                    if long_pf:
                        batch = [long_pf[0]]
                    else:
                        kind = "decode"
                        batch = [
                            r for r in self._sched.active.values()
                            if not r.cancelled and not r.finished and not r.is_preparing and (not r.is_prefilling or _is_short_cobatch(r))
                        ]
            elif kind == "decode":
                with self._sched_cond:
                    short_pf = [
                        r for r in self._sched.active.values()
                        if _is_short_cobatch(r)
                    ]
                if short_pf:
                    seen = {r.req_id for r in batch}
                    batch = list(batch) + [r for r in short_pf if r.req_id not in seen]

            group = self._prefill_group(batch[0]) if kind == "prefill" else []
            if len(group) > 1:
                self._hand_out()
                self._prefill_together(group)
            elif kind == "prefill":
                self._hand_out()
                req = batch[0]
                if req.cancelled:
                    with self._sched_cond:
                        self._finish_batched_req(req, "cancelled")
                    continue
                meta = self._req_meta.get(req.req_id)
                self._mark_started(meta)
                chunk = req.prompt_ids[req.prefill_pos : req.prefill_pos + self._sched.chunk_size_for(req)]
                is_final = req.prefill_pos + len(chunk) == len(req.prompt_ids)

                yield_dec_s = [0.0]
                last_yield_end_t = [time.perf_counter()]

                eff_share = (
                    min(self._concurrent_decode_share, 0.35)
                    if len(req.prompt_ids) - req.prefill_pos > 32768
                    else self._concurrent_decode_share
                )
                if self._yield_budget_override_s is not None:
                    cur_yield_budget_s = self._yield_budget_override_s
                    cur_steps_per_yield = [1]
                else:
                    _b_s, _n_st = compute_yield_policy(
                        eff_share, self._last_decode_step_ms, block_ms=self._last_pf_slice_ms
                    )
                    cur_yield_budget_s = _b_s
                    cur_steps_per_yield = [_n_st]
                self._block_yield_budget_s = cur_yield_budget_s
                self._decode_steps_per_yield = cur_steps_per_yield[0]

                def _yield_to_decoders(live_tensors_named: Any = None) -> None:
                    use_traced_yield = bool(getattr(self.adapter, "supports_traced_yield", False))
                    t_yd0 = time.perf_counter()
                    pf_slice_ms = (t_yd0 - last_yield_end_t[0]) * 1000.0
                    if 5.0 <= pf_slice_ms <= 500.0:
                        self._last_pf_slice_ms = 0.6 * self._last_pf_slice_ms + 0.4 * pf_slice_ms
                        if self._yield_budget_override_s is None:
                            _, _n_st_new = compute_yield_policy(
                                eff_share, self._last_decode_step_ms, block_ms=self._last_pf_slice_ms
                            )
                            cur_steps_per_yield[0] = _n_st_new
                            self._decode_steps_per_yield = _n_st_new
                    for _ in range(cur_steps_per_yield[0]):
                        with self._sched_cond:
                            decs = [
                                r for r in self._sched.active.values()
                                if r.slot != req.slot
                                and not r.cancelled
                                and not r.finished
                                and not r.is_preparing
                                and (not r.is_prefilling or _is_short_cobatch(r))
                            ]
                        if not decs:
                            break
                        self._execute_batched_decode_turn(
                            decs,
                            force_untraced=(not use_traced_yield),
                            yield_traced=use_traced_yield,
                        )
                    self._hand_out()
                    t_yd1 = time.perf_counter()
                    yield_dec_s[0] += t_yd1 - t_yd0
                    last_yield_end_t[0] = t_yd1

                with self._sched_cond:
                    has_other_decoders = any(
                        r.slot != req.slot and not r.cancelled and not r.finished and not r.is_prefilling
                        for r in self._sched.active.values()
                    )
                # No mid-chunk yield on short chunks (C <= 256, ~120ms): lets simultaneous short
                # requests reach full steady batch B immediately without hurting ITL.
                allow_mid_chunk_yield = has_other_decoders and len(chunk) > 256
                try:
                    self._assert_batched_prefill_blocks(req, req.prefill_pos, len(chunk))
                    t_chunk_wall0 = time.perf_counter()
                    first_tok, info = self.adapter.prefill_chunk(
                        req.slot,
                        chunk,
                        req.prefill_pos,
                        req.block_ids,
                        req.sampling,
                        is_final=is_final,
                        block_yield_cb=(_yield_to_decoders if allow_mid_chunk_yield else None),
                        block_yield_budget_s=cur_yield_budget_s,
                        full_prompt_ids=req.prompt_ids,
                        last_is_guess=is_final and req.guess is not None,
                        **self._prefix_args(req, req.prefill_pos + len(chunk), whole_prompt=False),
                    )
                    if allow_mid_chunk_yield:
                        chunk_wall_s = time.perf_counter() - t_chunk_wall0
                        self.concurrent_decode_time_s += yield_dec_s[0]
                        self.concurrent_prefill_time_s += max(0.0, chunk_wall_s - yield_dec_s[0])
                except Exception as exc:
                    self._fail(req, exc)
                    continue
                if is_final:
                    self._end_of_prompt(req, len(chunk), first_tok, info)
                else:
                    req.prefill_pos += len(chunk)
                    self.prefill_tokens_total += len(chunk)
            elif kind == "decode":
                live = [r for r in batch if not r.cancelled and not r.finished and not r.is_preparing]
                if not live:
                    continue
                self._execute_batched_decode_turn(live, force_untraced=False)
            # Step B-2: Interleave at most ONE bounded wipe or restore slice (~12 ms) per active turn
            if wip_req is not None and wip_req.is_preparing:
                self._hand_out()
                self._prepare_one_slice(wip_req, self._wipe_slice_concurrent)
            if self._prefixes.saving:
                self._hand_out()
            self._prefixes.save_slice(urgent=requests_wait)

    def _execute_batched_decode_turn(
        self,
        live: List[ScheduledRequest],
        *,
        force_untraced: bool = False,
        yield_traced: bool = False,
    ) -> None:
        assert self._sched is not None
        t_now0 = time.perf_counter()
        toks_in: List[int] = []
        pos_in: List[int] = []
        samp_in: List[SamplingConfig] = []
        rem_in: List[int] = []
        for r in live:
            if r.is_prefilling:
                self._mark_started(self._req_meta.get(r.req_id))
                toks_in.append(r.prompt_ids[r.prefill_pos])
                pos_in.append(r.prefill_pos)
                is_last_pf = (r.prefill_pos == len(r.prompt_ids) - 1)
                samp_in.append(r.sampling if is_last_pf else SamplingConfig(temperature=0.0))
                rem_in.append(1)
            else:
                toks_in.append(r.generated_ids[-1])
                pos_in.append(r.decode_pos)
                samp_in.append(r.sampling)
                rem_in.append(r.max_new_tokens - len(r.generated_ids))
        supports_traced_yield = bool(getattr(self.adapter, "supports_traced_yield", False))
        with self._sched_cond:
            has_chunked_pf = force_untraced or (
                (not supports_traced_yield)
                and any(
                    r.is_prefilling and not r.cancelled and not r.finished and (len(r.prompt_ids) - r.prefill_pos) >= 64
                    for r in self._sched.active.values()
                )
            )
        max_k = max(0, int(self.info.max_draft_k))
        solo_spec_mode = (
            (not force_untraced)
            and (not yield_traced)
            and getattr(self.adapter, "is_solo_spec_active", lambda: False)()
            and len(live) == 1
            and not live[0].is_prefilling
            and live[0].sampling.spec_k != 0
            and (live[0].decode_pos + max_k) < self.max_ctx
        )
        if yield_traced:
            step_mode = "plain_yield_traced"
        elif solo_spec_mode:
            step_mode = "spec"
        elif has_chunked_pf:
            step_mode = "plain_untraced"
        else:
            step_mode = "plain"
        cmd = StepCmd(
            mode=step_mode,
            slot_ids=tuple(r.slot for r in live),
            token_ids=tuple(toks_in),
            logical_pos=tuple(pos_in),
            block_tables=tuple(tuple(r.block_ids) for r in live),
            sampling=tuple(samp_in),
            max_new_remaining=tuple(rem_in),
            on_launched=self._hand_out,
        )
        # A1: Validate each request individually first so a corrupted request errors alone
        # without killing clean concurrent clients and WITHOUT calling self.adapter.decode_step!
        bad_reqs: List[Tuple[ScheduledRequest, Exception]] = []
        solo_check_all = (len(live) == 1)
        for r in live:
            try:
                self._assert_batched_decode_blocks([r], spec_mode=solo_spec_mode, check_all_active=solo_check_all)
            except Exception as exc:
                bad_reqs.append((r, exc))
        if bad_reqs:
            with self._sched_cond:
                for r, exc in bad_reqs:
                    m_err = self._req_meta.get(r.req_id)
                    if m_err is not None:
                        m_err["out_q"].put(("error", exc))
                    r.cancelled = True
                    self._finish_batched_req(r, "error")
            return
        try:
            if len(live) > 1:
                self._assert_batched_decode_blocks(live, spec_mode=solo_spec_mode)
            t_dec_call0 = time.perf_counter()
            res = self.adapter.decode_step(cmd)
            step_ms_meas = res.device_ms if res.device_ms > 0.0 else (time.perf_counter() - t_dec_call0) * 1000.0
            if step_ms_meas > 0.0:
                self._last_decode_step_ms = float(step_ms_meas)
            if step_mode == "plain_yield_traced" and getattr(self.adapter, "last_step_traced", True) is False:
                self.mid_prefill_untraced_fallbacks += 1
        except Exception as exc:
            self._report_error(exc)
            with self._sched_cond:
                for r in live:
                    m_err = self._req_meta.get(r.req_id)
                    if m_err is not None:
                        m_err["out_q"].put(("error", exc))
                    r.cancelled = True
                    self._finish_batched_req(r, "error")
            return
        finally:
            self._hand_out()
        t_step_done = time.perf_counter()
        for idx_r, r in enumerate(live):
            meta = self._req_meta.get(r.req_id)
            if r.is_prefilling:
                r.prefill_pos += 1
                self.prefill_tokens_total += 1
                if r.prefill_pos >= len(r.prompt_ids):
                    first_tok = res.emitted_tokens[idx_r][0]
                    if meta is not None:
                        p_s = t_step_done - meta["t_pre0"]
                        meta["prompt_ms"] = p_s * 1000.0
                        self.prefill_s_total += p_s
                        meta["t_dec0"] = t_step_done
                        if not r.cancelled:
                            meta["out_q"].put(("reused", r.reused_tokens))
                            meta["out_q"].put(("tok", first_tok))
                    r.generated_ids.append(first_tok)
                    r.decode_pos = len(r.prompt_ids)
                    done_reason = "stop" if first_tok in self._eos else ("length" if len(r.generated_ids) >= r.max_new_tokens else "")
                    if done_reason or r.cancelled:
                        with self._sched_cond:
                            self._finish_batched_req(r, done_reason or "cancelled")
                elif r.cancelled:
                    with self._sched_cond:
                        self._finish_batched_req(r, "cancelled")
                continue
            if meta is not None:
                meta["dev_dec_ms"] += res.device_ms
                meta["cycles"] += 1
                if idx_r < len(res.accepted_counts):
                    meta["accepted"] = meta.get("accepted", 0) + res.accepted_counts[idx_r]
                if idx_r < len(res.drafted_counts):
                    meta["drafted"] = meta.get("drafted", 0) + res.drafted_counts[idx_r]
            done_reason = ""
            hold = len(live) > 1
            for tok_i in res.emitted_tokens[idx_r]:
                r.generated_ids.append(tok_i)
                if meta is not None and not r.cancelled:
                    (meta["out_q"].hold if hold else meta["out_q"].put)(("tok", tok_i))
                if tok_i in self._eos:
                    done_reason = "stop"
                    break
                if len(r.generated_ids) >= r.max_new_tokens:
                    done_reason = "length"
                    break
            r.decode_pos += len(res.emitted_tokens[idx_r])
            if meta is not None:
                if done_reason:
                    meta["out_q"].hand_out()
                elif hold:
                    self._holding.append(meta["out_q"])
            if done_reason or r.cancelled:
                with self._sched_cond:
                    self._finish_batched_req(r, done_reason or "cancelled")

    def validate_admission(self, prompt_ids: Sequence[int], max_new: int, *, spec_k: int = -1) -> int:
        """Check context/pool fit (400) and queue depth (429) before starting generation/SSE."""
        bs = self.info.kv_block_size
        extra_k = 0 if spec_k == 0 else max(0, int(self.info.max_draft_k))
        if len(prompt_ids) + max_new > self.max_ctx:
            raise AdmissionRejectedError(
                400,
                f"prompt_tokens ({len(prompt_ids)}) + max_tokens ({max_new}) exceeds max_model_len ({self.max_ctx})",
            )
        total_pos = min(self.max_ctx, len(prompt_ids) + max_new + extra_k)
        need_blocks = max(1, (total_pos + bs - 1) // bs)
        usable_blocks = max(0, self._kv_pool.num_blocks - 1)
        if need_blocks > usable_blocks:
            raise AdmissionRejectedError(
                400,
                f"request requires {need_blocks} KV blocks ({total_pos} tokens) > pool capacity {usable_blocks} blocks",
            )
        if self.total_slots > 1 and self._sched is not None:
            with self._sched_cond:
                if self._sched.queued_count >= self._max_queue_depth:
                    raise AdmissionRejectedError(
                        429,
                        f"server busy: admission queue full ({self._max_queue_depth})",
                        retry_after=1,
                    )
        return need_blocks

    def _generate_batched(
        self,
        prompt_ids: List[int],
        max_new: int,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        min_p: float,
        seed: int,
        spec_k: int,
        prefix_reuse: bool,
        tenant_id: str,
        guess: Optional[int],
    ) -> Iterator[Tuple[str, Any]]:
        assert self._sched is not None
        need_blocks = self.validate_admission(prompt_ids, max_new, spec_k=spec_k)
        out_q = _Events()
        with self._sched_cond:
            if self._closed:
                raise RuntimeError("engine is closed")
            if self._sched.queued_count >= self._max_queue_depth:
                raise AdmissionRejectedError(
                    429,
                    f"server busy: admission queue full ({self._max_queue_depth})",
                    retry_after=1,
                )
            self._req_n += 1
            req_id = f"req-{self._req_n}"
            req = ScheduledRequest(
                req_id=req_id,
                tenant_id=tenant_id,
                prompt_ids=list(prompt_ids) if guess is None else [*prompt_ids, guess],
                guess=guess,
                max_new_tokens=max_new,
                sampling=SamplingConfig(
                    temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, seed=seed, spec_k=spec_k),
                need_blocks=need_blocks,
                prefix_reuse=prefix_reuse,
                enqueued_at=time.monotonic(),
            )
            self._req_meta[req_id] = {
                "out_q": out_q,
                "t_sub": time.perf_counter(),
                "t_pre0": 0.0,
                "t_dec0": 0.0,
                "prompt_ms": 0.0,
                "dev_dec_ms": 0.0,
                "cycles": 0,
            }
            self._sched.submit(req)
            self._sched_cond.notify_all()
        try:
            while True:
                item = out_q.get()
                if item is None:
                    break
                if item[0] == "error":
                    raise item[1]
                if item[0] == "done":
                    self.count_served()
                yield item
        finally:
            if not req.finished:
                with self._sched_cond:
                    req.cancelled = True
                    self._sched_cond.notify_all()

    def generate(
        self,
        prompt_ids: List[int],
        max_new: int,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        seed: int = 42,
        spec_k: int = -1,
        prefix_reuse: bool = True,
        tenant_id: str = "default",
        guess: Optional[int] = None,
    ) -> Iterator[Tuple[str, Any]]:
        """`guess`: the token that the answer very likely begins with. It is prefilled with the prompt, which gives the
        second token at once, and is only an answer's token if the model really gives it."""
        if guess is not None and not (self.adapter.takes_guesses and max_new >= 2 and takes_guess(len(prompt_ids))):
            guess = None
        if self.total_slots > 1:
            yield from self._generate_batched(
                prompt_ids, max_new,
                temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                seed=seed, spec_k=spec_k, prefix_reuse=prefix_reuse, tenant_id=tenant_id, guess=guess,
            )
            return
        t_q0 = time.perf_counter()
        with self.lock:
            self.queue_wait_s_total += time.perf_counter() - t_q0
            if self._closed:
                raise RuntimeError("engine is closed")
            self._req_n += 1
            req_id = f"req-{self._req_n}"
            sampling = SamplingConfig(
                temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, seed=seed, spec_k=spec_k
            )
            bs = self.info.kv_block_size
            extra_k = 0 if spec_k == 0 else (max(0, int(self.info.max_draft_k)) if spec_k < 0 else min(int(spec_k), int(self.info.max_draft_k)))
            total_pos = min(self.max_ctx, len(prompt_ids) + max_new + extra_k)
            need_blocks = max(1, (total_pos + bs - 1) // bs)
            while self._prefixes.save_slice(urgent=True):  # this request overwrites the rows of the last one
                pass
            if guess is not None:
                prompt_ids = [*prompt_ids, guess]
            all_blocks: List[int] = []
            try:
                all_blocks = self._kv_pool.alloc_blocks(need_blocks, tenant_id, req_id)
                block_table = self._kv_pool.pad_block_table(all_blocks, need_blocks)
                self._kv_pool.assert_valid_step({req_id: (tenant_id, block_table, len(all_blocks))})
                t_pre0 = time.perf_counter()
                restore = self._prefixes.find(tenant_id, prompt_ids, all_blocks) if prefix_reuse else None
                reused = restore.prefix.cut if restore is not None else 0
                prep = getattr(self.adapter, "prepare_blocks", None)
                if prep is not None:
                    prep(all_blocks[reused // bs :])
                self.adapter.reset_slot(0)
                while restore is not None and restore.writes:
                    self._prefixes.restore_slice(restore)
                cuts = self._prefixes.store.save_points(tenant_id, prompt_ids, reused) if prefix_reuse else ()

                def on_saved(cut: int, reads: List[Callable[[], Any]]) -> None:
                    self._prefixes.start_save(tenant_id, prompt_ids, cut, all_blocks, reads)
                    if cut != cuts[-1]:
                        self._prefixes.finish_state()  # the next one needs the buffer

                first_tok, info = self.adapter.prefill_chunk(
                    0,
                    prompt_ids[reused:],
                    reused,
                    block_table,
                    sampling,
                    is_final=True,
                    full_prompt_ids=prompt_ids,
                    prefix_state=restore.prefix.state if restore is not None else None,
                    save_at=cuts,
                    on_saved=on_saved,
                    last_is_guess=guess is not None,
                )
                if guess is not None and info["before"] != guess:  # start over without it
                    self.wrong_guesses += 1
                    self._prefixes.finish_state()
                    self.adapter.reset_slot(0)
                    prompt_ids, guess, reused = prompt_ids[:-1], None, 0
                    first_tok, _ = self.adapter.prefill_chunk(
                        0, prompt_ids, 0, block_table, sampling, is_final=True, full_prompt_ids=prompt_ids)
                yield ("reused", reused)

                prompt_s = time.perf_counter() - t_pre0
                prompt_ms = prompt_s * 1000.0
                self.prefill_s_total += prompt_s
                self.prefill_tokens_total += max(0, len(prompt_ids) - reused)
                if guess is not None:
                    yield ("tok", guess)
                yield ("tok", first_tok)

                generated = 1 if guess is None else 2
                cur_tok = first_tok
                cur_pos = len(prompt_ids)
                accepted = 0
                drafted = 0
                cycles = 0
                dev_dec_ms = 0.0
                finish = "stop" if cur_tok in self._eos else ("length" if generated >= max_new else "")

                t_dec0 = time.perf_counter()
                while not finish:
                    self._kv_pool.assert_valid_step({req_id: (tenant_id, block_table, len(all_blocks))})
                    use_spec = (spec_k != 0) and (cur_pos + extra_k < self.max_ctx)
                    span = (1 + extra_k) if use_spec else 1
                    for bi in range(cur_pos // bs, (cur_pos + span - 1) // bs + 1):
                        if bi >= len(all_blocks):
                            raise AssertionError(
                                f"KV write out-of-range: req={req_id} block_idx={bi} >= len={len(all_blocks)} (pos={cur_pos}, span={span})"
                            )
                        self._kv_pool.assert_can_write(all_blocks[bi], tenant_id, req_id)
                    mode = "mtp_verify" if use_spec else "plain"
                    res = self.adapter.decode_step(
                        StepCmd(
                            mode=mode,
                            slot_ids=(0,),
                            token_ids=(cur_tok,),
                            logical_pos=(cur_pos,),
                            block_tables=(block_table,),
                            sampling=(sampling,),
                            max_new_remaining=(max_new - generated,),
                        )
                    )
                    self._prefixes.save_slice(urgent=False)
                    dev_dec_ms += res.device_ms
                    cycles += 1
                    if res.drafted_counts:
                        drafted += res.drafted_counts[0]
                    if res.accepted_counts:
                        accepted += res.accepted_counts[0]
                    for tok_i in res.emitted_tokens[0]:
                        yield ("tok", tok_i)
                        generated += 1
                        cur_tok = tok_i
                        if tok_i in self._eos:
                            finish = "stop"
                            break
                        if generated >= max_new:
                            finish = "length"
                            break
                    cur_pos += len(res.emitted_tokens[0])

                decode_s = time.perf_counter() - t_dec0
                decode_ms = decode_s * 1000.0
                self.decode_s_total += decode_s
                self.decode_tokens_total += generated
                self.count_served()
                yield (
                    "done",
                    {
                        "generated": generated,
                        "prompt_len": len(prompt_ids) - (guess is not None),
                        "prompt_ms": prompt_ms,
                        "decode_ms": decode_ms,
                        "finish_reason": finish,
                        "accepted": accepted,
                        "drafted": drafted,
                        "reused": reused,
                        "device_decode_ms": dev_dec_ms,
                        "cycles": cycles,
                    },
                )
            finally:
                self._kv_pool.release_blocks(all_blocks, req_id)
                if self._prefixes.saving:
                    threading.Thread(target=self._finish_saves, name="ttmx-prefix-save", daemon=True).start()

    def _finish_saves(self) -> None:
        """Single slot: save the rest of a prefix after its request, unless the next request does it first."""
        with self.lock:
            while not self._closed and self._prefixes.save_slice(urgent=True):
                pass

    def loaded_runtime_info(self) -> Dict[str, Any]:
        """Return actual LOADED runtime configuration from the adapter (never CLI flags)."""
        rt_fn = getattr(self.adapter, "loaded_runtime_info", None)
        rt = dict(rt_fn()) if callable(rt_fn) else {}
        rt.setdefault("precision", str(getattr(self.adapter, "precision", "fake")))
        rt.setdefault("bfp8_classes", [])
        rt.setdefault("weight_override_sha256", None)
        rt.setdefault("total_slots", int(self.total_slots))
        rt.setdefault("max_ctx", int(self.max_ctx))
        rt.setdefault("ttnn_version", "fake")
        rt.setdefault("tt_metal_pin", "fake")
        return rt

    def evict_tenant(self, tenant_id: str) -> Tuple[int, int]:
        with self.lock:
            n_s = self._prefixes.evict_tenant(tenant_id)
            n_b = self._kv_pool.evict_tenant(tenant_id)
            return n_s, n_b

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.ready = False
        self.health_state = "closing"
        with self._sched_cond:
            self._sched_cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=10.0)
        with self.lock:
            self.adapter.close()


class EngineClient(_ServedRequests):
    """Drives a resident ttmx.engine subprocess over Strata's stdin/stdout line protocol."""

    def __init__(self, cmd: List[str], env: Optional[Dict[str, str]] = None, ready_timeout_s: float = 300.0) -> None:
        self.cmd = list(cmd)
        self.env = env
        self.lock = threading.Lock()
        self.info: Dict[str, str] = {}
        self.max_ctx: int = 0
        self.total_slots: int = 1
        self.has_vision: bool = False
        self.startup_s: float = 0.0
        self.ready: bool = False
        super().__init__()
        self._closed: bool = False

        self.proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1, env=self.env
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._wait_ready(ready_timeout_s)

    def _wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        assert self.proc.stdout is not None
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"ttmx.engine exited before READY (rc={self.proc.poll()})")
            s = line.strip()
            if s.startswith("INFO "):
                for part in s[5:].split():
                    if "=" in part:
                        k, v = part.split("=", 1)
                        self.info[k] = v
                self.startup_s = float(self.info.get("startup_s", "0.0"))
            elif s.startswith("READY "):
                self.max_ctx = int(s.split()[1])
                if "total_slots" in self.info:
                    self.total_slots = int(self.info["total_slots"])
                self.ready = True
                return
        raise TimeoutError(f"ttmx.engine did not emit READY within {timeout_s}s")

    def loaded_runtime_info(self) -> Dict[str, Any]:
        sha_raw = self.info.get("weight_override_sha256", "none")
        cls_raw = self.info.get("bfp8_classes", "none")
        cls_list = [] if cls_raw in ("", "none", "None") else [c for c in cls_raw.split(",") if c]
        return {
            "precision": self.info.get("precision", "unknown"),
            "bfp8_classes": cls_list,
            "weight_override_sha256": None if sha_raw in ("", "none", "None") else sha_raw,
            "total_slots": int(self.info.get("total_slots", self.total_slots)),
            "max_ctx": int(self.max_ctx),
            "ttnn_version": self.info.get("ttnn_version", "unknown"),
            "tt_metal_pin": self.info.get("tt_metal_pin", "unknown"),
            "flags": json.loads(self.info.get("flags", "{}")),
        }

    def generate(
        self,
        prompt_ids: List[int],
        max_new: int,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        seed: int = 42,
        spec_k: int = -1,
        prefix_reuse: bool = True,
        tenant_id: str = "default",
        guess: Optional[int] = None,
    ) -> Iterator[Tuple[str, Any]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        with self.lock:
            if self._closed or self.proc.poll() is not None:
                raise RuntimeError("ttmx.engine is not running")
            ids_str = ",".join(str(int(t)) for t in prompt_ids)
            pr_flag = "1" if prefix_reuse else "0"
            guess_arg = f"guess={int(guess)} " if guess is not None else ""
            self.proc.stdin.write(
                f"GEN {int(max_new)} temp={temperature} top_k={int(top_k)} top_p={top_p} min_p={min_p} "
                f"seed={int(seed)} spec_k={int(spec_k)} prefix_reuse={pr_flag} {guess_arg}tenant={tenant_id} {ids_str}\n"
            )
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("ttmx.engine closed stdout mid-request")
                s = line.strip()
                if s.startswith("T "):
                    yield ("tok", int(s[2:]))
                elif s.startswith("REUSED "):
                    yield ("reused", int(s[7:]))
                elif s.startswith("DONE "):
                    p = s.split()
                    self.count_served()
                    yield (
                        "done",
                        {
                            "generated": int(p[1]),
                            "prompt_len": int(p[2]),
                            "prompt_ms": float(p[3]),
                            "decode_ms": float(p[4]),
                            "finish_reason": p[5],
                            "accepted": int(p[6]),
                            "drafted": int(p[7]),
                            "reused": int(p[8]),
                            "device_decode_ms": float(p[9]) if len(p) > 9 else float(p[4]),
                            "cycles": int(p[10]) if len(p) > 10 else max(0, int(p[1]) - 1),
                        },
                    )
                    return
                elif s.startswith("ERR "):
                    raise RuntimeError(s[4:])

    def evict_tenant(self, tenant_id: str) -> Tuple[int, int]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        with self.lock:
            self.proc.stdin.write(f"EVICT {tenant_id}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            parts = line.split()
            if len(parts) >= 4 and parts[0] == "EVICTED":
                return int(parts[2]), int(parts[3])
            return 0, 0

    def close(self, timeout_s: float = 50.0) -> None:
        if self._closed:
            return
        self._closed = True
        self.ready = False
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=20.0)


class TTMXHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        addr: Tuple[str, int],
        engine: EngineDriver,
        tok: TokenizerLike,
        model_name: str,
        api_key: str = "",
        default_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    ) -> None:
        if default_reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"default_reasoning_effort={default_reasoning_effort!r}: expected one of {', '.join(REASONING_EFFORTS)}")
        self.default_reasoning_effort = default_reasoning_effort
        self.engine = engine
        self.tok = tok
        self.model_name = model_name
        self.api_key = api_key
        super().__init__(addr, _Handler)

    def reasoning_effort_of(self, req: Dict[str, Any]) -> str:
        """The request's effort as the model gets it; the server's default if it leaves the field out or sends null."""
        effort = req.get("reasoning_effort")
        if effort is None:
            return self.default_reasoning_effort
        if effort in REASONING_EFFORT_ALIASES:
            sys.stderr.write(f"[ttmx.http] reasoning_effort {effort} -> {REASONING_EFFORT_ALIASES[effort]}\n")
            return REASONING_EFFORT_ALIASES[effort]
        return effort

    def format_prompt(self, messages: List[Dict[str, Any]], req: Dict[str, Any]) -> Tuple[List[int], Optional[int]]:
        """The prompt of a chat, and the token its answer very likely begins with (see `InProcessEngine.generate`)."""
        effort = self.reasoning_effort_of(req)
        ids = self.tok.format_chat(messages, reasoning_effort=effort)
        return ids, self.tok.likely_first(ids, effort)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[ttmx.http] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, status: int, obj: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_admission_error(self, exc: AdmissionRejectedError, *, anthropic: bool = False) -> None:
        hdrs = {"Retry-After": str(exc.retry_after)} if exc.retry_after is not None else None
        err_type = "rate_limit_error" if exc.status_code == 429 else "invalid_request_error"
        if anthropic:
            self._send_json(exc.status_code, {"type": "error", "error": {"type": err_type, "message": exc.message}}, extra_headers=hdrs)
        else:
            self._send_json(exc.status_code, {"error": {"message": exc.message, "type": err_type}}, extra_headers=hdrs)

    def _check_auth(self, srv: TTMXHTTPServer) -> bool:
        if not srv.api_key:
            return True
        auth = self.headers.get("Authorization", "")
        x_api = self.headers.get("x-api-key", "")
        if auth == f"Bearer {srv.api_key}" or x_api == srv.api_key:
            return True
        self._send_json(401, {"error": {"message": "unauthorized"}})
        return False

    def do_GET(self) -> None:
        srv: TTMXHTTPServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/health":
            if not srv.engine.ready:
                self._send_json(503, {"status": "starting"})
                return
            rt = srv.engine.loaded_runtime_info()
            c_dec = float(getattr(srv.engine, "concurrent_decode_time_s", 0.0))
            c_pf = float(getattr(srv.engine, "concurrent_prefill_time_s", 0.0))
            c_tot = c_dec + c_pf
            achieved_share = round(c_dec / c_tot, 4) if c_tot > 0.0 else None
            self._send_json(
                200,
                {
                    "status": "ok",
                    "engine": "ttmx",
                    "version": __version__,
                    "model": srv.model_name,
                    "max_seq_len": rt["max_ctx"],
                    "total_slots": rt["total_slots"],
                    "kv_blocks_total": max(0, getattr(getattr(srv.engine, "_kv_pool", None), "num_blocks", 1) - 1),
                    "kv_blocks_free": getattr(getattr(srv.engine, "_kv_pool", None), "num_free_blocks", -1),
                    "precision": rt["precision"],
                    "bfp8_classes": rt["bfp8_classes"],
                    "weight_override_sha256": rt["weight_override_sha256"],
                    "ttnn_version": rt["ttnn_version"],
                    "tt_metal_pin": rt["tt_metal_pin"],
                    "prog_cache_guard": rt.get("prog_cache_guard"),
                    "moe_meta_fast_loaded": rt.get("moe_meta_fast_loaded"),
                    "trace_arena": rt.get("trace_arena"),
                    "kv_pool_sizing": rt.get("kv_pool_sizing"),
                    "batched_steps_by_tier": rt.get("batched_steps_by_tier"),
                    "l1_scores": rt.get("l1_scores"),
                    "flags": rt.get("flags", {}),
                    "concurrent_decode_share_target": getattr(srv.engine, "_concurrent_decode_share", None),
                    "concurrent_decode_share_achieved": achieved_share,
                    "last_decode_step_ms": round(float(getattr(srv.engine, "_last_decode_step_ms", 0.0)), 3),
                    "mid_prefill_untraced_fallbacks": int(getattr(srv.engine, "mid_prefill_untraced_fallbacks", 0)),
                    "startup_s": srv.engine.startup_s,
                    "requests_served": srv.engine.requests_served,
                    "lone_requests_off_first_blocks": getattr(srv.engine, "lone_requests_off_first_blocks", 0),
                    "prompts_prefilled_together": getattr(srv.engine, "prompts_prefilled_together", 0),
                    "wrong_guesses": getattr(srv.engine, "wrong_guesses", 0),
                    "prefix_cache": srv.engine._prefixes.stats() if isinstance(srv.engine, InProcessEngine) else None,
                },
            )
            return
        if path == "/props":
            rt = srv.engine.loaded_runtime_info()
            self._send_json(
                200,
                {
                    "total_slots": rt["total_slots"],
                    "precision": rt["precision"],
                    "bfp8_classes": rt["bfp8_classes"],
                    "weight_override_sha256": rt["weight_override_sha256"],
                    "ttnn_version": rt["ttnn_version"],
                    "tt_metal_pin": rt["tt_metal_pin"],
                    "modalities": {"vision": srv.engine.has_vision},
                    "default_generation_settings": {"n_ctx": rt["max_ctx"], "reasoning_effort": srv.default_reasoning_effort},
                },
            )
            return
        if path == "/v1/models":
            if not self._check_auth(srv):
                return
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": srv.model_name,
                            "object": "model",
                            "owned_by": "local",
                            "max_model_len": srv.engine.max_ctx,
                        }
                    ],
                },
            )
            return
        if path == "/slots":
            self._send_json(200, {"slots": [{"id": 0, "state": "busy" if srv.engine.lock.locked() else "idle"}]})
            return
        if path == "/admin/status":
            busy = int(srv.engine.lock.locked())
            kv_free = getattr(getattr(srv.engine, "_kv_pool", None), "num_free_blocks", -1)
            kv_raw = getattr(getattr(srv.engine, "_kv_pool", None), "num_blocks", 0)
            kv_total = max(0, kv_raw - 1) if kv_raw > 0 else -1
            self._send_json(
                200,
                {
                    "free_slots": max(0, srv.engine.total_slots - busy),
                    "active_slots": busy,
                    "kv_blocks_free": kv_free,
                    "kv_blocks_total": kv_total,
                    "resident_models": [srv.model_name],
                    "max_model_len": srv.engine.max_ctx,
                    "concurrent_decode_share": getattr(srv.engine, "_concurrent_decode_share", None),
                    "mid_prefill_untraced_fallbacks": int(getattr(srv.engine, "mid_prefill_untraced_fallbacks", 0)),
                },
            )
            return
        if path == "/metrics":
            busy = int(srv.engine.lock.locked())
            kv_free = getattr(getattr(srv.engine, "_kv_pool", None), "num_free_blocks", -1)
            q_s = float(getattr(srv.engine, "queue_wait_s_total", 0.0))
            p_s = float(getattr(srv.engine, "prefill_s_total", 0.0))
            d_s = float(getattr(srv.engine, "decode_s_total", 0.0))
            p_tok = int(getattr(srv.engine, "prefill_tokens_total", 0))
            d_tok = int(getattr(srv.engine, "decode_tokens_total", 0))
            h_ok = 1 if srv.engine.ready else 0
            txt = (
                f"ttmx_health_ready {h_ok}\n"
                f"ttmx_requests_served_total {srv.engine.requests_served}\n"
                f"ttmx_max_model_len {srv.engine.max_ctx}\n"
                f"ttmx_active_slots {busy}\n"
                f"ttmx_kv_blocks_free {kv_free}\n"
                f"ttmx_queue_wait_seconds_total {q_s:.6f}\n"
                f"ttmx_prefill_seconds_total {p_s:.6f}\n"
                f"ttmx_decode_seconds_total {d_s:.6f}\n"
                f"ttmx_prefill_tokens_total {p_tok}\n"
                f"ttmx_decode_tokens_total {d_tok}\n"
                f"ttmx_mid_prefill_untraced_fallbacks_total {int(getattr(srv.engine, 'mid_prefill_untraced_fallbacks', 0))}\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(txt)))
            self.end_headers()
            self.wfile.write(txt)
            return
        self._send_json(404, {"error": {"message": f"unknown path {path}"}})

    def do_POST(self) -> None:
        srv: TTMXHTTPServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0].rstrip("/")
        if path.startswith("/admin/tenants/") and path.endswith("/evict"):
            tenant = path.split("/")[3]
            n_s, n_b = srv.engine.evict_tenant(tenant)
            self._send_json(200, {"tenant": tenant, "evicted_snapshots": n_s, "invalidated_blocks": n_b})
            return
        if path not in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
            self._send_json(404, {"error": {"message": f"unknown path {path}"}})
            return
        if not self._check_auth(srv):
            return
        if not srv.engine.ready:
            self._send_json(503, {"error": {"message": "engine not ready"}})
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            req = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"invalid JSON: {exc}"}})
            return

        if path == "/v1/messages":
            err = _validate_request_params(req, _SUPPORTED_MESSAGES_KEYS)
            if err:
                self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": err}})
                return
            self._handle_anthropic_messages(srv, req)
            return
        if path == "/v1/responses":
            err = _validate_request_params(req, _SUPPORTED_RESPONSES_KEYS)
            if err:
                self._send_json(400, {"error": {"message": err}})
                return
            self._handle_openai_responses(srv, req)
            return

        allowed_keys = _SUPPORTED_COMPLETIONS_KEYS if path == "/v1/completions" else _SUPPORTED_CHAT_KEYS
        err = _validate_request_params(req, allowed_keys)
        if err:
            self._send_json(400, {"error": {"message": err}})
            return
        mm_err = _check_multimodal_parts(req, srv.engine.has_vision)
        if mm_err:
            self._send_json(400, {"error": {"message": mm_err}})
            return
        try:
            stops = normalize_stop_strings(req.get("stop"))
        except ValueError as exc:
            self._send_json(400, {"error": {"message": str(exc)}})
            return

        t_req0 = time.perf_counter()
        guess: Optional[int] = None  # texts without the chat format may continue with anything
        if req.get("prompt_token_ids") is not None:
            prompt_ids = [int(x) for x in req["prompt_token_ids"]]
        elif path == "/v1/completions":
            p_text = str(req.get("prompt", ""))
            prompt_ids = [1] + srv.tok.encode_text(p_text)
        else:
            msgs = req.get("messages") or []
            if not msgs:
                self._send_json(400, {"error": {"message": "Provide messages or prompt_token_ids"}})
                return
            prompt_ids, guess = srv.format_prompt(msgs, req)
        t_tok_ms = (time.perf_counter() - t_req0) * 1000.0

        max_tokens = int(req.get("max_completion_tokens", req.get("max_tokens", 512)))
        if len(prompt_ids) < 2 or len(prompt_ids) + max_tokens > srv.engine.max_ctx:
            self._send_json(
                400,
                {"error": {"message": f"invalid prompt ({len(prompt_ids)}) + max_tokens ({max_tokens}) vs max_ctx={srv.engine.max_ctx}"}},
            )
            return

        temperature = float(req.get("temperature", 0.0))
        top_k = max(0, req.get("top_k") or 0)  # checked by _validate_request_params; -1 is off
        top_p = float(req.get("top_p", 1.0))
        min_p = float(req.get("min_p", 0.005))
        try:
            seed = _resolve_seed(req, temperature)
        except ValueError as exc:
            self._send_json(400, {"error": {"message": str(exc)}})
            return
        spec_k = -1 if req.get("spec_k") is None else int(req["spec_k"])
        prefix_reuse = bool(req.get("prefix_reuse", True))
        stream = bool(req.get("stream", False))
        tenant_id = self.headers.get("X-EMX-Tenant", "default").strip() or "default"
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        if stream:
            self._handle_stream(
                srv, req_id, prompt_ids, max_tokens, temperature, top_k, top_p, min_p, seed, spec_k, prefix_reuse, tenant_id,
                stops=stops, is_completions=(path == "/v1/completions"), guess=guess,
            )
            return

        generated: List[int] = []
        done_meta: Dict[str, Any] = {}
        reused_tokens = 0
        ttft_ms = 0.0
        t_first_tok = 0.0
        matcher = StopMatcher(stops)
        is_completions = (path == "/v1/completions")
        answer = AnswerText(srv.tok, split=not is_completions)
        gen_iter = srv.engine.generate(
            prompt_ids, max_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
            seed=seed, spec_k=spec_k, prefix_reuse=prefix_reuse, tenant_id=tenant_id, guess=guess,
        )
        try:
            for kind, val in gen_iter:
                if kind == "reused":
                    reused_tokens = int(val)
                elif kind == "tok":
                    if not generated:
                        t_first_tok = time.perf_counter()
                        ttft_ms = (t_first_tok - t_req0) * 1000.0
                    generated.append(int(val))
                    if stops:
                        # A3: chat matches stop strings ONLY on final answer, never hidden reasoning
                        answer.add(int(val))
                        if answer.final:
                            _, hit_stop = matcher.feed(answer.final)
                            if hit_stop:
                                break
                elif kind == "done":
                    done_meta = val
        except AdmissionRejectedError as exc:
            self._send_admission_error(exc)
            return
        except Exception as exc:
            self._send_json(500, {"error": {"message": str(exc)}})
            return
        finally:
            gen_iter.close()

        if matcher.stopped and not done_meta:
            srv.engine.count_served()

        t_end = time.perf_counter()
        wall_decode_ms = (t_end - t_first_tok) * 1000.0 if t_first_tok > 0 else 0.0
        think_ids, final_ids = srv.tok.split_thinking_and_final(generated)
        content_full = srv.tok.decode(generated, skip_special_tokens=True)
        reasoning_text = srv.tok.decode(think_ids, skip_special_tokens=True)
        final_text = srv.tok.decode(final_ids, skip_special_tokens=True)
        if matcher.stopped:
            if is_completions:
                content_full = matcher.trimmed_text
            else:
                final_text = matcher.trimmed_text
                content_full = matcher.trimmed_text
            finish_reason = "stop"
        else:
            finish_reason = done_meta.get("finish_reason", "length")

        n_gen = len(generated)
        n_dec = max(n_gen - 1, 0)
        engine_dec_ms = float(done_meta.get("decode_ms", 0.0))
        dev_dec_ms = float(done_meta.get("device_decode_ms", engine_dec_ms))
        cycles = int(done_meta.get("cycles", 0))
        reused = int(done_meta.get("reused", reused_tokens))

        choice = (
            {"index": 0, "text": content_full, "finish_reason": finish_reason}
            if path == "/v1/completions"
            else {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": final_text if final_ids else content_full,
                    "reasoning_content": reasoning_text,
                },
                "finish_reason": finish_reason,
            }
        )
        self._send_json(
            200,
            {
                "id": req_id,
                "object": "text_completion" if path == "/v1/completions" else "chat.completion",
                "created": int(time.time()),
                "model": srv.model_name,
                "choices": [choice],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": n_gen,
                    "total_tokens": len(prompt_ids) + n_gen,
                    "prompt_tokens_details": {"cached_tokens": reused},
                    "prefix_reused_tokens": reused,
                },
                "token_ids": generated,
                "timings": {
                    "tokenize_ms": round(t_tok_ms, 2),
                    "prefill_ms": round(float(done_meta.get("prompt_ms", 0.0)), 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "decode_ms": round(engine_dec_ms, 2),
                    "device_decode_ms": round(dev_dec_ms, 2),
                    "wall_decode_ms": round(wall_decode_ms, 2),
                    "host_loop_ms_per_cycle": round((wall_decode_ms - dev_dec_ms) / max(cycles, 1), 3) if cycles else 0.0,
                    "cycles": cycles,
                    "accepted": int(done_meta.get("accepted", 0)),
                    "drafted": int(done_meta.get("drafted", 0)),
                    "decode_tok_s": round(n_dec / (engine_dec_ms / 1000.0), 2) if engine_dec_ms > 0 and n_dec > 0 else 0.0,
                    "wall_decode_tok_s": round(n_dec / (wall_decode_ms / 1000.0), 2) if wall_decode_ms > 0 and n_dec > 0 else 0.0,
                },
            },
        )

    def _handle_stream(
        self,
        srv: TTMXHTTPServer,
        req_id: str,
        prompt_ids: List[int],
        max_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        min_p: float,
        seed: int,
        spec_k: int,
        prefix_reuse: bool,
        tenant_id: str,
        *,
        stops: Tuple[str, ...] = (),
        is_completions: bool = False,
        guess: Optional[int] = None,
    ) -> None:
        if hasattr(srv.engine, "validate_admission"):
            try:
                srv.engine.validate_admission(prompt_ids, max_tokens, spec_k=spec_k)
            except AdmissionRejectedError as exc:
                self._send_admission_error(exc)
                return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def _sse(payload: Dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            self.wfile.flush()

        generated: List[int] = []
        done_meta: Dict[str, Any] = {}
        reused_tokens = 0
        matcher = StopMatcher(stops)
        think_matcher = StopMatcher(())  # U+FFFD holdback only; never stops on hidden reasoning
        answer = AnswerText(srv.tok, split=not is_completions)
        full_final = ""
        full_think = ""
        gen_iter = srv.engine.generate(
            prompt_ids, max_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
            seed=seed, spec_k=spec_k, prefix_reuse=prefix_reuse, tenant_id=tenant_id, guess=guess,
        )
        try:
            for kind, val in gen_iter:
                if kind == "reused":
                    reused_tokens = int(val)
                elif kind == "tok":
                    generated.append(int(val))
                    answer.add(int(val))
                    if is_completions:
                        full_final = answer.final
                        delta, hit_stop = matcher.feed(full_final)
                        if delta:
                            _sse(
                                {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": int(time.time()),
                                    "model": srv.model_name,
                                    "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                                }
                            )
                        if hit_stop:
                            break
                    else:
                        if answer.think is not None:
                            full_think = answer.think
                            t_delta, _ = think_matcher.feed(full_think)
                            if t_delta:
                                _sse(
                                    {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": int(time.time()),
                                        "model": srv.model_name,
                                        "choices": [{"index": 0, "delta": {"reasoning_content": t_delta}, "finish_reason": None}],
                                    }
                                )
                        if answer.final is not None:
                            full_final = answer.final
                            delta, hit_stop = matcher.feed(full_final)
                            if delta:
                                _sse(
                                    {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": int(time.time()),
                                        "model": srv.model_name,
                                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                    }
                                )
                            if hit_stop:
                                break
                elif kind == "done":
                    done_meta = val

            if not matcher.stopped:
                if full_think:
                    t_tail = think_matcher.flush(full_think)
                    if t_tail:
                        _sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": srv.model_name,
                                "choices": [{"index": 0, "delta": {"reasoning_content": t_tail}, "finish_reason": None}],
                            }
                        )
                tail_delta = matcher.flush(full_final)
                if tail_delta:
                    if is_completions:
                        _sse(
                            {
                                "id": req_id,
                                "object": "text_completion",
                                "created": int(time.time()),
                                "model": srv.model_name,
                                "choices": [{"index": 0, "text": tail_delta, "finish_reason": None}],
                            }
                        )
                    else:
                        _sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": srv.model_name,
                                "choices": [{"index": 0, "delta": {"content": tail_delta}, "finish_reason": None}],
                            }
                        )

            if matcher.stopped and not done_meta:
                srv.engine.count_served()
            reused = int(done_meta.get("reused", reused_tokens))
            finish_reason = "stop" if matcher.stopped else done_meta.get("finish_reason", "length")
            _sse(
                {
                    "id": req_id,
                    "object": "text_completion" if is_completions else "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": srv.model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(generated),
                        "total_tokens": len(prompt_ids) + len(generated),
                        "prompt_tokens_details": {"cached_tokens": reused},
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except AdmissionRejectedError as exc:
            err_type = "rate_limit_error" if exc.status_code == 429 else "invalid_request_error"
            try:
                _sse({"error": {"message": exc.message, "type": err_type, "code": exc.status_code}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # status 200 is already sent, so only an event can tell the client
            traceback.print_exc()
            try:
                _sse({"error": {"message": f"{type(exc).__name__}: {exc}", "type": "server_error", "code": 500}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            gen_iter.close()

    def _normalize_anthropic_messages(self, req: Dict[str, Any]) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        sys_val = req.get("system")
        if isinstance(sys_val, str) and sys_val:
            msgs.append({"role": "system", "content": sys_val})
        elif isinstance(sys_val, list):
            txt = "\n".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
            if txt:
                msgs.append({"role": "system", "content": txt})
        for m in req.get("messages") or []:
            role = str(m.get("role", "user"))
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            msgs.append({"role": role, "content": str(content)})
        return msgs

    def _handle_anthropic_messages(self, srv: TTMXHTTPServer, req: Dict[str, Any]) -> None:
        mm_err = _check_multimodal_parts(req, srv.engine.has_vision)
        if mm_err:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": mm_err}})
            return
        try:
            stops = normalize_stop_strings(req.get("stop_sequences"))
        except ValueError as exc:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            return
        msgs = self._normalize_anthropic_messages(req)
        if not msgs:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages required"}})
            return
        prompt_ids, guess = srv.format_prompt(msgs, req)
        max_tokens = int(req.get("max_tokens", 512))
        if len(prompt_ids) < 2 or len(prompt_ids) + max_tokens > srv.engine.max_ctx:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "context limit exceeded"}})
            return
        temperature = float(req.get("temperature", 0.0))
        top_k = max(0, req.get("top_k") or 0)  # checked by _validate_request_params; -1 is off
        top_p = float(req.get("top_p", 1.0))
        min_p = float(req.get("min_p", 0.005))
        try:
            seed = _resolve_seed(req, temperature)
        except ValueError as exc:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            return
        spec_k = -1 if req.get("spec_k") is None else int(req["spec_k"])
        prefix_reuse = bool(req.get("prefix_reuse", True))
        stream = bool(req.get("stream", False))
        tenant_id = self.headers.get("X-EMX-Tenant", "default").strip() or "default"
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        matcher = StopMatcher(stops)

        if stream:
            if hasattr(srv.engine, "validate_admission"):
                try:
                    srv.engine.validate_admission(prompt_ids, max_tokens, spec_k=spec_k)
                except AdmissionRejectedError as exc:
                    self._send_admission_error(exc, anthropic=True)
                    return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _ev(name: str, payload: Dict[str, Any]) -> None:
                self.wfile.write(f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
                self.wfile.flush()

            _ev("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant", "model": srv.model_name,
                    "content": [], "stop_reason": None,
                    "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            })
            _ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
            generated: List[int] = []
            done_meta: Dict[str, Any] = {}
            reused_tokens = 0
            answer = AnswerText(srv.tok)
            full_final = ""
            gen_iter = srv.engine.generate(
                prompt_ids, max_tokens, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                seed=seed, spec_k=spec_k, prefix_reuse=prefix_reuse, tenant_id=tenant_id, guess=guess,
            )
            try:
                for kind, val in gen_iter:
                    if kind == "reused":
                        reused_tokens = int(val)
                    elif kind == "tok":
                        generated.append(int(val))
                        # A3: messages matches stop_sequences ONLY on final answer, never hidden reasoning
                        answer.add(int(val))
                        if answer.final is not None:
                            full_final = answer.final
                            delta, hit_stop = matcher.feed(full_final)
                            if delta:
                                _ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": delta}})
                            if hit_stop:
                                break
                    elif kind == "done":
                        done_meta = val
                if not matcher.stopped:
                    tail_delta = matcher.flush(full_final)
                    if tail_delta:
                        _ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": tail_delta}})
                _ev("content_block_stop", {"type": "content_block_stop", "index": 0})
                if matcher.stopped and not done_meta:
                    srv.engine.count_served()
                if matcher.stopped:
                    stop_reason = "stop_sequence"
                    stop_seq = matcher.matched_stop
                else:
                    stop_reason = "end_turn" if done_meta.get("finish_reason") == "stop" else "max_tokens"
                    stop_seq = None
                _ev("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq},
                    "usage": {
                        "input_tokens": len(prompt_ids),
                        "output_tokens": len(generated),
                        "cache_read_input_tokens": int(done_meta.get("reused", reused_tokens)),
                    },
                })
                _ev("message_stop", {"type": "message_stop"})
            except AdmissionRejectedError as exc:
                err_type = "rate_limit_error" if exc.status_code == 429 else "invalid_request_error"
                try:
                    _ev("error", {"type": "error", "error": {"type": err_type, "message": exc.message}})
                except (BrokenPipeError, ConnectionResetError):
                    pass
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                traceback.print_exc()
                try:
                    _ev("error", {"type": "error", "error": {"type": "api_error", "message": f"{type(exc).__name__}: {exc}"}})
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                gen_iter.close()
            return

        generated = []
        done_meta = {}
        reused_tokens = 0
        answer = AnswerText(srv.tok)
        gen_iter = srv.engine.generate(
            prompt_ids, max_tokens, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
            seed=seed, spec_k=spec_k, prefix_reuse=prefix_reuse, tenant_id=tenant_id, guess=guess,
        )
        try:
            for kind, val in gen_iter:
                if kind == "reused":
                    reused_tokens = int(val)
                elif kind == "tok":
                    generated.append(int(val))
                    if stops:
                        answer.add(int(val))
                        if answer.final:
                            _, hit_stop = matcher.feed(answer.final)
                            if hit_stop:
                                break
                elif kind == "done":
                    done_meta = val
        except AdmissionRejectedError as exc:
            self._send_admission_error(exc, anthropic=True)
            return
        finally:
            gen_iter.close()
        if matcher.stopped and not done_meta:
            srv.engine.count_served()
        think_ids, final_ids = srv.tok.split_thinking_and_final(generated)
        content_blocks: List[Dict[str, Any]] = []
        if think_ids:
            content_blocks.append({"type": "thinking", "thinking": srv.tok.decode(think_ids, skip_special_tokens=True)})
        final_text = srv.tok.decode(final_ids if final_ids else generated, skip_special_tokens=True)
        if matcher.stopped:
            final_text = matcher.trimmed_text
            stop_reason = "stop_sequence"
            stop_seq = matcher.matched_stop
        else:
            stop_reason = "end_turn" if done_meta.get("finish_reason") == "stop" else "max_tokens"
            stop_seq = None
        content_blocks.append({"type": "text", "text": final_text})
        self._send_json(200, {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": srv.model_name,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq,
            "usage": {
                "input_tokens": len(prompt_ids),
                "output_tokens": len(generated),
                "cache_read_input_tokens": int(done_meta.get("reused", reused_tokens)),
            },
        })

    def _handle_openai_responses(self, srv: TTMXHTTPServer, req: Dict[str, Any]) -> None:
        if req.get("stream"):
            self._send_json(400, {"error": {"message": "stream=true is not supported on /v1/responses"}})
            return
        mm_err = _check_multimodal_parts(req, srv.engine.has_vision)
        if mm_err:
            self._send_json(400, {"error": {"message": mm_err}})
            return
        try:
            stops = normalize_stop_strings(req.get("stop"))
        except ValueError as exc:
            self._send_json(400, {"error": {"message": str(exc)}})
            return
        msgs: List[Dict[str, str]] = []
        if req.get("instructions"):
            msgs.append({"role": "system", "content": str(req["instructions"])})
        inp = req.get("input", "")
        if isinstance(inp, str):
            msgs.append({"role": "user", "content": inp})
        elif isinstance(inp, list):
            for item in inp:
                if isinstance(item, dict):
                    role = str(item.get("role", "user"))
                    c = item.get("content", "")
                    if isinstance(c, list):
                        c = "".join(b.get("text", "") for b in c if isinstance(b, dict))
                    msgs.append({"role": role, "content": str(c)})
        if not msgs:
            self._send_json(400, {"error": {"message": "input is required"}})
            return
        prompt_ids, guess = srv.format_prompt(msgs, req)
        max_tokens = int(req.get("max_output_tokens", req.get("max_tokens", 512)))
        if len(prompt_ids) < 2 or len(prompt_ids) + max_tokens > srv.engine.max_ctx:
            self._send_json(400, {"error": {"message": "context limit exceeded"}})
            return
        temperature = float(req.get("temperature", 0.0))
        top_k = max(0, req.get("top_k") or 0)  # checked by _validate_request_params; -1 is off
        top_p = float(req.get("top_p", 1.0))
        min_p = float(req.get("min_p", 0.005))
        try:
            seed = _resolve_seed(req, temperature)
        except ValueError as exc:
            self._send_json(400, {"error": {"message": str(exc)}})
            return
        spec_k = -1 if req.get("spec_k") is None else int(req["spec_k"])
        prefix_reuse = bool(req.get("prefix_reuse", True))
        tenant_id = self.headers.get("X-EMX-Tenant", "default").strip() or "default"
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        matcher = StopMatcher(stops)

        generated: List[int] = []
        done_meta: Dict[str, Any] = {}
        reused_tokens = 0
        answer = AnswerText(srv.tok)
        gen_iter = srv.engine.generate(
            prompt_ids, max_tokens, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
            seed=seed, spec_k=spec_k, prefix_reuse=prefix_reuse, tenant_id=tenant_id, guess=guess,
        )
        try:
            for kind, val in gen_iter:
                if kind == "reused":
                    reused_tokens = int(val)
                elif kind == "tok":
                    generated.append(int(val))
                    if stops:
                        answer.add(int(val))
                        if answer.final:
                            _, hit_stop = matcher.feed(answer.final)
                            if hit_stop:
                                break
                elif kind == "done":
                    done_meta = val
        except AdmissionRejectedError as exc:
            self._send_admission_error(exc)
            return
        finally:
            gen_iter.close()
        if matcher.stopped and not done_meta:
            srv.engine.count_served()
        think_ids, final_ids = srv.tok.split_thinking_and_final(generated)
        out_text = srv.tok.decode(final_ids if final_ids else generated, skip_special_tokens=True)
        if matcher.stopped:
            out_text = matcher.trimmed_text
        reused = int(done_meta.get("reused", reused_tokens))
        self._send_json(200, {
            "id": resp_id,
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": srv.model_name,
            "output": [{
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": out_text, "annotations": []}],
            }],
            "output_text": out_text,
            "usage": {
                "input_tokens": len(prompt_ids),
                "output_tokens": len(generated),
                "total_tokens": len(prompt_ids) + len(generated),
                "input_tokens_details": {"cached_tokens": reused},
            },
        })


def _run_http(httpd: TTMXHTTPServer, engine: EngineDriver, host: str, port: int, model_name: str) -> int:
    def _shutdown(signum, frame) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"ttmx server READY on http://{host}:{port} (model={model_name}, max_ctx={engine.max_ctx})", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        engine.close()
    return 0


def verify_loaded_config(
    engine: EngineDriver,
    *,
    expected_precision: Optional[str] = None,
    expected_slots: Optional[int] = None,
    expected_max_ctx: Optional[int] = None,
    expected_pin: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail startup loudly if any requested CLI flag did not take effect in the loaded engine."""
    rt = engine.loaded_runtime_info()
    mismatches: List[str] = []
    if expected_precision is not None and rt.get("precision") != expected_precision:
        mismatches.append(f"precision: requested={expected_precision!r} loaded={rt.get('precision')!r}")
    if expected_slots is not None and int(rt.get("total_slots", 0)) != int(expected_slots):
        mismatches.append(f"total_slots: requested={expected_slots} loaded={rt.get('total_slots')}")
    if expected_max_ctx is not None and int(rt.get("max_ctx", 0)) != int(expected_max_ctx):
        mismatches.append(f"max_ctx: requested={expected_max_ctx} loaded={rt.get('max_ctx')}")
    if expected_pin is not None and rt.get("tt_metal_pin") != expected_pin:
        mismatches.append(f"tt_metal_pin: requested={expected_pin!r} loaded={rt.get('tt_metal_pin')!r}")
    if mismatches:
        raise RuntimeError("Startup config mismatch (flag did not reach engine): " + "; ".join(mismatches))
    return rt


def serve_in_process(
    host: str,
    port: int,
    adapter: TTModelAdapter,
    tok: TokenizerLike,
    model_name: str,
    total_slots: int = 1,
    api_key: str = "",
    expected_precision: Optional[str] = None,
    expected_max_ctx: Optional[int] = None,
    expected_pin: Optional[str] = None,
    max_queue_depth: Optional[int] = None,
    queue_timeout_s: Optional[float] = None,
    concurrent_decode_share: Optional[float] = None,
    prefix_cache_gb: float = DEFAULT_BUDGET_GB,
    default_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
) -> int:
    engine = InProcessEngine(
        adapter,
        total_slots=total_slots,
        max_queue_depth=max_queue_depth,
        queue_timeout_s=queue_timeout_s,
        concurrent_decode_share=concurrent_decode_share,
        prefix_cache_gb=prefix_cache_gb,
    )
    try:
        verify_loaded_config(
            engine,
            expected_precision=expected_precision,
            expected_slots=total_slots,
            expected_max_ctx=expected_max_ctx,
            expected_pin=expected_pin,
        )
    except Exception:
        engine.close()
        raise
    httpd = TTMXHTTPServer((host, port), engine, tok, model_name=model_name, api_key=api_key, default_reasoning_effort=default_reasoning_effort)
    return _run_http(httpd, engine, host, port, model_name)


def serve_subprocess(
    host: str,
    port: int,
    engine_cmd: List[str],
    tok: TokenizerLike,
    model_name: str,
    env: Optional[Dict[str, str]] = None,
    api_key: str = "",
    expected_precision: Optional[str] = None,
    expected_slots: Optional[int] = None,
    expected_max_ctx: Optional[int] = None,
    expected_pin: Optional[str] = None,
    default_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
) -> int:
    engine = EngineClient(engine_cmd, env=env)
    try:
        verify_loaded_config(
            engine,
            expected_precision=expected_precision,
            expected_slots=expected_slots,
            expected_max_ctx=expected_max_ctx,
            expected_pin=expected_pin,
        )
    except Exception:
        engine.close()
        raise
    httpd = TTMXHTTPServer((host, port), engine, tok, model_name=model_name, api_key=api_key, default_reasoning_effort=default_reasoning_effort)
    return _run_http(httpd, engine, host, port, model_name)
