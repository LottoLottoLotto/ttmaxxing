# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Native hybrid scheduler with stable per-sequence state slots and K-step decode interleaving."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Literal, Optional, Sequence, Tuple

from .interfaces import SamplingConfig


@dataclass(frozen=True)
class StepPlan:
    """Immutable pure-function scheduling decision (zero side effects)."""

    kind: Literal["idle", "prefill", "decode"]
    slot_ids: Tuple[int, ...] = ()
    chunk_sizes: Tuple[int, ...] = ()
    batch_bucket: int = 0
    next_decode_turns_since_prefill: int = 0
    next_prefill_rr_cursor: int = 0


PREPARED_CHUNK_LADDER: Tuple[int, ...] = (4096, 2048, 512, 256, 128, 64)


def select_prepared_chunk_size(
    remaining: int,
    cap: int,
    ladder: Tuple[int, ...] = PREPARED_CHUNK_LADDER,
) -> int:
    """Select the largest prepared chunk size <= min(remaining, cap) from `ladder`.

    Returns 0 when `remaining < min(ladder)` (e.g. < 64 tokens), signalling that the
    tail should be co-batched directly into the active traced decode step (zero serve-time
    compiles, zero ITL pause).
    """
    lim = min(int(remaining), int(cap))
    for c in ladder:
        if c <= lim:
            return c
    return 0


def select_batch_bucket(n_active: int, buckets: Tuple[int, ...] = (1, 2, 4, 8)) -> int:
    """Return smallest supported batch trace bucket >= n_active."""
    if n_active <= 0:
        return 0
    for b in buckets:
        if b >= n_active:
            return b
    return buckets[-1]


def plan_step(
    active_requests: Sequence["ScheduledRequest"],
    *,
    decode_turns_since_prefill: int,
    decode_steps_per_prefill_chunk: int,
    chunk_align: int,
    solo_large_chunk: int,
    max_seq_len: int,
    prefill_rr_cursor: int = 0,
    chunk_align_concurrent: Optional[int] = None,
    batch_buckets: Tuple[int, ...] = (1, 2, 4, 8),
) -> StepPlan:
    """Pure function returning the next StepPlan without mutating any request or scheduler state.

    Policy (M3a / survey A3):
      - One permanent slot per request, no preemption.
      - Decode first with trace bucket selection B in {1, 2, 4, 8}; prefill round-robins one
        aligned chunk per session, capped to chunk_align_concurrent (512 in HybridScheduler) while
        decode is active so p99 ITL stays <= 600 ms.
    """
    prefilling = sorted(
        [r for r in active_requests if r.is_prefilling and not r.cancelled],
        key=lambda r: r.slot,
    )
    decoding = sorted(
        [r for r in active_requests if not r.is_prefilling and not r.finished and not r.cancelled],
        key=lambda r: r.slot,
    )
    if not prefilling and not decoding:
        return StepPlan(kind="idle", batch_bucket=0, next_decode_turns_since_prefill=0, next_prefill_rr_cursor=prefill_rr_cursor)

    if prefilling and (not decoding or decode_turns_since_prefill >= decode_steps_per_prefill_chunk):
        idx = prefill_rr_cursor % len(prefilling)
        chosen = prefilling[idx]
        rem = len(chosen.prompt_ids) - chosen.prefill_pos
        if decoding:
            c_cap = chunk_align_concurrent if chunk_align_concurrent is not None else chunk_align
            c_sz = min(rem, c_cap)
        elif rem >= solo_large_chunk and max_seq_len >= solo_large_chunk:
            c_sz = solo_large_chunk
        else:
            c_sz = min(rem, chunk_align)
        return StepPlan(
            kind="prefill",
            slot_ids=(chosen.slot,),
            chunk_sizes=(c_sz,),
            batch_bucket=1,
            next_decode_turns_since_prefill=0,
            next_prefill_rr_cursor=(idx + 1) % max(len(prefilling), 1),
        )

    return StepPlan(
        kind="decode",
        slot_ids=tuple(r.slot for r in decoding),
        chunk_sizes=(1,) * len(decoding),
        batch_bucket=select_batch_bucket(len(decoding), batch_buckets),
        next_decode_turns_since_prefill=decode_turns_since_prefill + 1,
        next_prefill_rr_cursor=prefill_rr_cursor,
    )


@dataclass
class ScheduledRequest:
    req_id: str
    tenant_id: str
    prompt_ids: List[int]
    max_new_tokens: int
    sampling: SamplingConfig
    slot: int = -1
    block_ids: List[int] = field(default_factory=list)
    reused_tokens: int = 0
    prefill_pos: int = 0
    decode_pos: int = 0
    generated_ids: List[int] = field(default_factory=list)
    finished: bool = False
    cancelled: bool = False
    finish_reason: str = ""

    @property
    def is_prefilling(self) -> bool:
        return self.prefill_pos < len(self.prompt_ids)


class HybridScheduler:
    """Strict prefill-or-decode turn scheduler (NATIVE_ENGINE_DESIGN.md §1).

    - Short prompts (<= short_prompt_threshold) are admitted ahead of queued long prefills.
    - Non-final prefill chunks align to `chunk_align` (2048 default; 4096 when solo and >= 4096).
    - While decode requests are active, interleaves `decode_steps_per_prefill_chunk` (default 128)
      decode turns per prefill chunk so active users never stall behind long prompts.
    - Assigns stable physical slot IDs [0..max_slots-1] with zero row-shifting condensation.
    """

    def __init__(
        self,
        max_slots: int = 1,
        chunk_align: int = 2048,
        solo_large_chunk: int = 4096,
        short_prompt_threshold: int = 256,
        decode_steps_per_prefill_chunk: int = 128,
        chunk_align_concurrent: int = 512,
        batch_buckets: Tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        self.max_slots = int(max_slots)
        self.chunk_align = int(chunk_align)
        self.solo_large_chunk = int(solo_large_chunk)
        self.short_prompt_threshold = int(short_prompt_threshold)
        self.decode_steps_per_prefill_chunk = max(1, int(decode_steps_per_prefill_chunk))
        self.chunk_align_concurrent = int(chunk_align_concurrent)
        self.batch_buckets = tuple(int(b) for b in batch_buckets)

        self._free_slots: List[int] = list(range(self.max_slots - 1, -1, -1))
        # Per-tenant waiting queues for Deficit Round-Robin (DRR) fairness
        self._tenant_short: Dict[str, Deque[ScheduledRequest]] = {}
        self._tenant_long: Dict[str, Deque[ScheduledRequest]] = {}
        self._tenant_order: Deque[str] = deque()
        self.active: Dict[int, ScheduledRequest] = {}  # slot -> request
        self._decode_turns_since_prefill: int = 0
        self._prefill_rr_cursor: int = 0

    @property
    def free_slots(self) -> int:
        return len(self._free_slots)

    def submit(self, req: ScheduledRequest) -> None:
        tid = req.tenant_id or "default"
        if tid not in self._tenant_short:
            self._tenant_short[tid] = deque()
            self._tenant_long[tid] = deque()
        if tid not in self._tenant_order:
            self._tenant_order.append(tid)
        if len(req.prompt_ids) <= self.short_prompt_threshold:
            self._tenant_short[tid].append(req)
        else:
            self._tenant_long[tid].append(req)

    def _pop_next_waiting(self) -> Optional[ScheduledRequest]:
        """DRR across tenants: each tenant gets one admission turn before cycling, short before long."""
        while self._tenant_order:
            tid = self._tenant_order.popleft()
            sq = self._tenant_short[tid]
            lq = self._tenant_long[tid]
            req = None
            while sq and req is None:
                cand = sq.popleft()
                if not cand.cancelled:
                    req = cand
            while lq and req is None:
                cand = lq.popleft()
                if not cand.cancelled:
                    req = cand
            if sq or lq:
                self._tenant_order.append(tid)
            if req is not None:
                return req
        return None

    def _admit_waiting(self) -> None:
        while self._free_slots and self._tenant_order:
            req = self._pop_next_waiting()
            if req is None:
                break
            if not self.active and 0 in self._free_slots:
                self._free_slots.remove(0)
                slot = 0
            else:
                slot = self._free_slots.pop()
            req.slot = slot
            self.active[slot] = req

    def plan(self, max_seq_len: int = 33024) -> StepPlan:
        """Pure planning helper: returns StepPlan for current active requests."""
        return plan_step(
            list(self.active.values()),
            decode_turns_since_prefill=self._decode_turns_since_prefill,
            decode_steps_per_prefill_chunk=self.decode_steps_per_prefill_chunk,
            chunk_align=self.chunk_align,
            solo_large_chunk=self.solo_large_chunk,
            max_seq_len=max_seq_len,
            prefill_rr_cursor=self._prefill_rr_cursor,
            chunk_align_concurrent=self.chunk_align_concurrent,
            batch_buckets=self.batch_buckets,
        )

    def next_turn(self, max_seq_len: int = 33024) -> Tuple[Literal["idle", "prefill", "decode"], List[ScheduledRequest]]:
        self._admit_waiting()
        sp = self.plan(max_seq_len=max_seq_len)
        self._decode_turns_since_prefill = sp.next_decode_turns_since_prefill
        self._prefill_rr_cursor = sp.next_prefill_rr_cursor
        return (sp.kind, [self.active[s] for s in sp.slot_ids if s in self.active])

    def chunk_size_for(self, req: ScheduledRequest, max_seq_len: int) -> int:
        remaining = len(req.prompt_ids) - req.prefill_pos
        has_active_decode = any(not r.is_prefilling and not r.finished for r in self.active.values())
        if has_active_decode:
            return min(remaining, self.chunk_align_concurrent)
        if remaining >= self.solo_large_chunk and max_seq_len >= self.solo_large_chunk:
            return self.solo_large_chunk
        return min(remaining, self.chunk_align)

    def release(self, slot: int) -> Optional[ScheduledRequest]:
        req = self.active.pop(slot, None)
        if req is not None:
            req.slot = -1
            if slot not in self._free_slots:
                self._free_slots.append(slot)
        return req
