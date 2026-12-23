# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Native hybrid scheduler with stable per-sequence state slots and K-step decode interleaving."""
from __future__ import annotations

from collections import deque
import heapq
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


PREPARED_CHUNK_LADDER: Tuple[int, ...] = (4096, 2048, 1024, 512, 256, 128, 64)


def select_padded_prepared_chunk_size(
    remaining: int,
    cap: int,
    ladder: Tuple[int, ...] = PREPARED_CHUNK_LADDER,
) -> Tuple[int, int]:
    """Return `(valid_len, C_pad)` for a prepared ladder chunk.

    - If `remaining >= cap`, returns `(c, c)` where `c` is the largest ladder size <= `cap`.
    - If `remaining < cap`, returns `(remaining, C_pad)` where `C_pad` is the smallest ladder
      size >= `remaining` (so short prompts and final tails execute in a single prepared launch
      with zero serve-time JIT compiles).
    """
    rem = int(remaining)
    lim = int(cap)
    if rem <= 0:
        return 0, 0
    if rem >= lim:
        c = select_prepared_chunk_size(rem, lim, ladder=ladder)
        if c > 0:
            return c, c
    # Pick smallest ladder size >= min(rem, lim)
    target = min(rem, lim)
    for c in reversed(ladder):
        if c >= target:
            return target, c
    return target, ladder[0]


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


def compute_yield_policy(
    decode_share: float,
    measured_step_ms: float = 30.0,
    block_ms: float = 26.0,
) -> Tuple[float, int]:
    """Compute `(block_yield_budget_s, decode_steps_per_yield)` from `decode_share` in [0.10, 0.85]
    and the measured duration of the previous decode step (`measured_step_ms`).

    `budget = step * (1 - share) / share`, so B=2, 4, and 8 each receive their promised share.
    Only applies when concurrent decoders are active during a chunked prefill; lone requests
    bypass yielding completely.
    """
    share = max(0.10, min(0.85, float(decode_share)))
    step_ms = max(0.5, float(measured_step_ms))
    blk_ms = max(1.0, float(block_ms))
    target_pf_ms = step_ms * (1.0 - share) / share
    if target_pf_ms >= blk_ms:
        return round(target_pf_ms / 1000.0, 4), 1
    steps = max(1, min(8, int(round((blk_ms * share) / (step_ms * (1.0 - share))))))
    # Yield after every single prefill block (~blk_ms) rather than risking 2x blk_ms when a block finishes slightly under blk_ms.
    return round(max(10.0, blk_ms * 0.5) / 1000.0, 4), steps


class LaneAssigner:
    """Maps the slots of a batched decode step to rows (lanes) of the smallest trace bucket that holds them.

    A slot keeps its lane from step to step. It moves only if its lane does not exist in the bucket the step needs, for
    example after other users have left. Slots at `max_move_pos` or later never move; the step then keeps a bucket that
    contains their lanes.
    """

    def __init__(self, buckets: Tuple[int, ...], max_move_pos: int) -> None:
        self._buckets, self._max_move_pos = tuple(buckets), int(max_move_pos)
        self._lane_of: Dict[int, int] = {}

    def assign(self, slots: Sequence[int], positions: Sequence[int]) -> Tuple[int, List[int]]:
        """(bucket, lane of each slot). Slots that are absent give up their lane."""
        if len(slots) > self._buckets[-1] or len(set(slots)) != len(slots):
            raise ValueError(f"cannot place slots {tuple(slots)} in buckets {self._buckets}")
        old = self._lane_of
        fixed = [old[s] for s, pos in zip(slots, positions) if s in old and pos >= self._max_move_pos]
        B = select_batch_bucket(max(len(slots), 1 + max(fixed, default=0)), self._buckets)
        lanes = {s: old[s] for s in slots if s in old and old[s] < B}
        free = iter(sorted(set(range(B)) - set(lanes.values())))
        for s in slots:
            if s not in lanes:
                lanes[s] = next(free)
        self._lane_of = lanes
        return B, [lanes[s] for s in slots]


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
        [r for r in active_requests if r.is_prefilling and not r.cancelled and not r.pending_wipe_blocks],
        key=lambda r: r.slot,
    )
    decoding = sorted(
        [r for r in active_requests if not r.is_prefilling and not r.finished and not r.cancelled and not r.pending_wipe_blocks],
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
    pending_wipe_blocks: List[int] = field(default_factory=list)
    need_blocks: int = 0
    enqueued_at: float = 0.0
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

        # Min-heap of free slots so we ALWAYS allocate the lowest free slot (0, 1, 2, ...),
        # preventing 4 active users from ever landing in slots 4..7 and running the B=8 trace.
        self._free_slots: List[int] = list(range(self.max_slots))
        heapq.heapify(self._free_slots)
        # Per-tenant waiting queues for Deficit Round-Robin (DRR) fairness
        self._tenant_short: Dict[str, Deque[ScheduledRequest]] = {}
        self._tenant_long: Dict[str, Deque[ScheduledRequest]] = {}
        self._tenant_order: Deque[str] = deque()
        self.active: Dict[int, ScheduledRequest] = {}  # slot -> request
        self._decode_turns_since_prefill: int = 0
        self._prefill_rr_cursor: int = 0
        self._blocked_head_req_id: Optional[str] = None
        self._head_bypass_count: int = 0

    @property
    def free_slots(self) -> int:
        return len(self._free_slots)

    @property
    def queued_count(self) -> int:
        n = 0
        for tid in self._tenant_order:
            n += sum(1 for r in self._tenant_short.get(tid, ()) if not r.cancelled)
            n += sum(1 for r in self._tenant_long.get(tid, ()) if not r.cancelled)
        return n

    def expire_timed_out_queued(self, now: float, timeout_s: float) -> List[ScheduledRequest]:
        """Remove and return queued requests whose wait exceeded `timeout_s` (for HTTP 429)."""
        if timeout_s <= 0:
            return []
        expired: List[ScheduledRequest] = []
        keep_order: Deque[str] = deque()
        for tid in self._tenant_order:
            sq = self._tenant_short[tid]
            lq = self._tenant_long[tid]
            for q in (sq, lq):
                kept = deque()
                while q:
                    r = q.popleft()
                    if r.cancelled:
                        continue
                    if r.enqueued_at > 0.0 and (now - r.enqueued_at) >= timeout_s:
                        r.cancelled = True
                        r.finish_reason = "rate_limited"
                        expired.append(r)
                        if r.req_id == self._blocked_head_req_id:
                            self._blocked_head_req_id = None
                            self._head_bypass_count = 0
                    else:
                        kept.append(r)
                q.extend(kept)
            if sq or lq:
                keep_order.append(tid)
        self._tenant_order = keep_order
        return expired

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

    def _peek_next_waiting(self) -> Optional[ScheduledRequest]:
        """Peek the next non-cancelled waiting request in DRR order without popping."""
        while self._tenant_order:
            tid = self._tenant_order[0]
            sq = self._tenant_short[tid]
            lq = self._tenant_long[tid]
            while sq and sq[0].cancelled:
                sq.popleft()
            if sq:
                return sq[0]
            while lq and lq[0].cancelled:
                lq.popleft()
            if lq:
                return lq[0]
            self._tenant_order.popleft()
        return None

    def _pop_fitting_waiting(self, free_blocks: int) -> Optional[ScheduledRequest]:
        """Pop the first waiting request whose `need_blocks <= free_blocks` (bypassing a blocked large head)."""
        for tid in list(self._tenant_order):
            for q in (self._tenant_short[tid], self._tenant_long[tid]):
                for idx, cand in enumerate(q):
                    if not cand.cancelled and cand.need_blocks <= free_blocks:
                        del q[idx]
                        if not self._tenant_short[tid] and not self._tenant_long[tid]:
                            try:
                                self._tenant_order.remove(tid)
                            except ValueError:
                                pass
                        return cand
        return None

    def _admit_waiting(self, free_blocks: Optional[int] = None, max_bypass: int = 4) -> List[ScheduledRequest]:
        admitted: List[ScheduledRequest] = []
        rem_blocks = int(free_blocks) if free_blocks is not None else None
        while self._free_slots and self._tenant_order:
            if rem_blocks is None:
                req = self._pop_next_waiting()
            else:
                head = self._peek_next_waiting()
                if head is None:
                    break
                if head.need_blocks <= rem_blocks:
                    req = self._pop_next_waiting()
                    if req is not None and req.req_id == self._blocked_head_req_id:
                        self._blocked_head_req_id = None
                        self._head_bypass_count = 0
                else:
                    # Head request doesn't fit yet: allow bounded short-request bypass to prevent HOL stall,
                    # then hold new admissions to prevent starving the large (e.g. 250K) request!
                    if self._blocked_head_req_id != head.req_id:
                        self._blocked_head_req_id = head.req_id
                        self._head_bypass_count = 0
                    if self._head_bypass_count >= max_bypass:
                        break
                    req = self._pop_fitting_waiting(rem_blocks)
                    if req is None:
                        break
                    self._head_bypass_count += 1
            if req is None:
                break
            slot = heapq.heappop(self._free_slots)
            req.slot = slot
            self.active[slot] = req
            admitted.append(req)
            if rem_blocks is not None:
                rem_blocks = max(0, rem_blocks - max(0, int(req.need_blocks)))
        return admitted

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

    def next_turn(
        self,
        max_seq_len: int = 33024,
        *,
        free_blocks: Optional[int] = None,
        max_bypass: int = 4,
    ) -> Tuple[Literal["idle", "prefill", "decode"], List[ScheduledRequest]]:
        self._admit_waiting(free_blocks=free_blocks, max_bypass=max_bypass)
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
                heapq.heappush(self._free_slots, slot)
        return req
