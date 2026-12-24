# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Native hybrid scheduler with stable per-sequence state slots and K-step decode interleaving."""
from __future__ import annotations

from collections import deque
import heapq
import time
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Literal, Optional, Sequence, Tuple

from .chunk_plan import ChunkPlan
from .interfaces import SamplingConfig
from .prefix_store import Restore


@dataclass(frozen=True)
class StepPlan:
    """Immutable pure-function scheduling decision (zero side effects)."""

    kind: Literal["idle", "prefill", "decode"]
    slot_ids: Tuple[int, ...] = ()
    chunk_sizes: Tuple[int, ...] = ()
    batch_bucket: int = 0
    next_decode_turns_since_prefill: int = 0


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
    example after other users have left.
    """

    def __init__(self, buckets: Tuple[int, ...]) -> None:
        self._buckets = tuple(buckets)
        self._lane_of: Dict[int, int] = {}

    def assign(self, slots: Sequence[int]) -> Tuple[int, List[int]]:
        """(bucket, lane of each slot). Slots that are absent give up their lane."""
        if len(slots) > self._buckets[-1] or len(set(slots)) != len(slots):
            raise ValueError(f"cannot place slots {tuple(slots)} in buckets {self._buckets}")
        old = self._lane_of
        B = select_batch_bucket(len(slots), self._buckets)
        lanes = {s: old[s] for s in slots if s in old and old[s] < B}
        free = iter(sorted(set(range(B)) - set(lanes.values())))
        for s in slots:
            if s not in lanes:
                lanes[s] = next(free)
        self._lane_of = lanes
        return B, [lanes[s] for s in slots]


class PrefillTurns:
    """Which prompt gets the next chunk. Called between two chunks, so a prompt may have to wait for one that is running.

    Prompts of a single chunk go first. In return the longer ones get at least half of the prefill time while such prompts
    keep coming: after a chunk of theirs, as much time is free for the short ones as that chunk took. So a long prompt takes
    at most twice as long as without them. Among several long ones, every second chunk goes to the one with the least left,
    and the others in between to the one that has waited longest. Among short ones, one that takes a second less may have come
    up to a second later: that is the shortest first, but nobody waits for ever.
    """

    START_S = 1.0  # what short prompts may take before the first long chunk: about the time of one

    def __init__(self, chunks: ChunkPlan, tokens_per_s: float) -> None:
        self.chunks, self.tokens_per_s = chunks, tokens_per_s
        self._credit_s = self.START_S
        self._turns = 0  # of long prompts
        self._served: Dict[str, int] = {}  # request -> number of its last turn

    def next_tokens(self, req: "ScheduledRequest") -> int:
        """Tokens of the request's next prefill chunk."""
        return self.chunks.next(req.prefill_pos, len(req.prompt_ids))[0]

    def is_one_chunk(self, req: "ScheduledRequest") -> bool:
        """Whether one chunk is all that its prompt needs. The last chunk of a longer one does not count: it has waited."""
        return req.prefill_pos == req.reused_tokens and self.next_tokens(req) == req.tokens_left

    def choose(self, prefilling: Sequence["ScheduledRequest"]) -> "ScheduledRequest":
        """The next of `prefilling`, which is not empty. Changes nothing."""
        short = [r for r in prefilling if self.is_one_chunk(r)]
        long = [r for r in prefilling if not self.is_one_chunk(r)]
        if short and (self._credit_s > 0.0 or not long):
            return min(short, key=lambda r: (r.enqueued_at + r.tokens_left / self.tokens_per_s, r.slot))
        least = min(long, key=lambda r: (r.tokens_left, r.enqueued_at, r.slot))
        if self._turns % 2 == 0 or len(long) == 1:
            return least
        return min((r for r in long if r is not least), key=lambda r: (self._served.get(r.req_id, 0), r.enqueued_at, r.slot))

    def took(self, req: "ScheduledRequest", was_short: bool, seconds: float, others: Sequence["ScheduledRequest"]) -> None:
        """`req` had its turn, for `seconds` without the decode steps in between. `others`: the prompts that wait now."""
        if was_short:
            waiting = any(not self.is_one_chunk(r) for r in others)
            self._credit_s = self._credit_s - seconds if waiting else max(self._credit_s, self.START_S)
            return
        self._credit_s = min(self._credit_s, 0.0) + seconds
        self._turns += 1
        self._served = {r.req_id: self._served[r.req_id] for r in others if r.req_id in self._served}
        self._served[req.req_id] = self._turns


def plan_step(
    active_requests: Sequence["ScheduledRequest"],
    *,
    decode_turns_since_prefill: int,
    decode_steps_per_prefill_chunk: int,
    turns: PrefillTurns,
    batch_buckets: Tuple[int, ...] = (1, 2, 4, 8),
) -> StepPlan:
    """Pure function returning the next StepPlan without mutating any request or scheduler state.

    Policy (M3a / survey A3):
      - One permanent slot per request, no preemption.
      - Decode first with trace bucket selection B in {1, 2, 4, 8}; then one chunk of the model's plan for the
        prompt that `PrefillTurns` chooses. Its size never depends on the other requests; decode steps run in
        between the blocks of a chunk.
    """
    prefilling = sorted(
        [r for r in active_requests if r.is_prefilling and not r.cancelled and not r.is_preparing],
        key=lambda r: r.slot,
    )
    decoding = sorted(
        [r for r in active_requests if not r.is_prefilling and not r.finished and not r.cancelled and not r.is_preparing],
        key=lambda r: r.slot,
    )
    if not prefilling and not decoding:
        return StepPlan(kind="idle", batch_bucket=0, next_decode_turns_since_prefill=0)

    if prefilling and (not decoding or decode_turns_since_prefill >= decode_steps_per_prefill_chunk):
        chosen = turns.choose(prefilling)
        return StepPlan(
            kind="prefill",
            slot_ids=(chosen.slot,),
            chunk_sizes=(turns.next_tokens(chosen),),
            batch_bucket=1,
            next_decode_turns_since_prefill=0,
        )

    return StepPlan(
        kind="decode",
        slot_ids=tuple(r.slot for r in decoding),
        chunk_sizes=(1,) * len(decoding),
        batch_bucket=select_batch_bucket(len(decoding), batch_buckets),
        next_decode_turns_since_prefill=decode_turns_since_prefill + 1,
    )


@dataclass
class ScheduledRequest:
    req_id: str
    tenant_id: str
    prompt_ids: List[int]
    max_new_tokens: int
    sampling: SamplingConfig
    guess: Optional[int] = None  # the last of `prompt_ids`, if that is the expected first token of the answer
    slot: int = -1
    block_ids: List[int] = field(default_factory=list)
    pending_wipe_blocks: List[int] = field(default_factory=list)
    prefix_reuse: bool = True
    saved_tokens: int = 0  # of its prompt that need not be computed: when it came, and once it has a slot, `reused_tokens`
    passed_by: int = 0  # if it is long: how many short ones came later and got a slot before it, the first of them then:
    passed_since: Optional[float] = None
    restore: Optional[Restore] = None  # until the first prefill chunk
    save_points: Tuple[int, ...] = ()
    need_blocks: int = 0
    enqueued_at: float = 0.0
    reused_tokens: int = 0
    prefill_pos: int = 0
    decode_pos: int = 0
    generated_ids: List[int] = field(default_factory=list)
    finished: bool = False
    cancelled: bool = False
    finish_reason: str = ""
    lone: bool = False  # its prompt runs through the adapter's path for a single user

    @property
    def tokens_left(self) -> int:
        """Of its prompt."""
        return len(self.prompt_ids) - self.prefill_pos

    @property
    def is_preparing(self) -> bool:
        """Whether its KV blocks still wait to be wiped or to receive the rows of a saved prefix."""
        return bool(self.pending_wipe_blocks) or (self.restore is not None and bool(self.restore.writes))

    @property
    def is_prefilling(self) -> bool:
        return self.prefill_pos < len(self.prompt_ids)


LONG_WAIT_S = 30.0  # about the prefill of 128K tokens alone, and a tenth of what a request may wait at all


class HybridScheduler:
    """Strict prefill-or-decode turn scheduler (NATIVE_ENGINE_DESIGN.md §1).

    - Short prompts (<= short_prompt_threshold) are admitted ahead of queued long prefills.
    - Prefill chunks come from the model's `ChunkPlan`.
    - While decode requests are active, interleaves `decode_steps_per_prefill_chunk` (default 128)
      decode turns per prefill chunk so active users never stall behind long prompts.
    - Assigns stable physical slot IDs [0..max_slots-1] with zero row-shifting condensation.
    - While more requests wait than slots are free, and a long prompt (more than one chunk) is in prefill, the others that are
      long let all short ones go first, so that not all slots fill with prompts that wait for each other. Nobody loses a slot,
      and a prompt that decodes does not count. `LONG_WAIT_S` after the first short one that came later has passed it, a long
      one goes before everybody, but not sooner than `LONG_WAIT_S` after the last long one got a slot. So short ones without
      end let one long one in at least that often. The time before does not count: when long prompts hold all slots, the short
      ones wait just as long.
    """

    def __init__(
        self,
        prefill_turns: PrefillTurns,
        max_slots: int = 1,
        short_prompt_threshold: int = 256,
        decode_steps_per_prefill_chunk: int = 128,
        batch_buckets: Tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        self.max_slots = int(max_slots)
        self.short_prompt_threshold = int(short_prompt_threshold)
        self.decode_steps_per_prefill_chunk = max(1, int(decode_steps_per_prefill_chunk))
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
        self.prefill_turns = prefill_turns
        self._blocked_head_req_id: Optional[str] = None
        self._head_bypass_count: int = 0
        self._long_admitted_at = 0.0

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

    def _is_long(self, req: ScheduledRequest) -> bool:
        """Whether a prompt needs more than one chunk, after what is saved of it."""
        left = len(req.prompt_ids) - req.saved_tokens
        return self.prefill_turns.chunks.next(req.saved_tokens, len(req.prompt_ids))[0] < left

    def _drop_cancelled(self) -> None:
        for tid in list(self._tenant_order):
            for queues in (self._tenant_short, self._tenant_long):
                if any(r.cancelled for r in queues[tid]):
                    queues[tid] = deque(r for r in queues[tid] if not r.cancelled)
            if not self._tenant_short[tid] and not self._tenant_long[tid]:
                self._tenant_order.remove(tid)

    def _waiting(self) -> List[ScheduledRequest]:
        """In the order in which they get slots: tenants in turn, and of each one the short prompts before the longer ones."""
        return [r for tid in self._tenant_order for q in (self._tenant_short[tid], self._tenant_long[tid]) for r in q]

    def _next_waiting(self, may: Callable[[ScheduledRequest], bool]) -> Optional[ScheduledRequest]:
        return next(filter(may, self._waiting()), None)

    def _take(self, req: ScheduledRequest, next_tenant: bool) -> None:
        """Out of its queue. With `next_tenant` that was its tenant's turn."""
        tid = req.tenant_id or "default"
        for q in (self._tenant_short[tid], self._tenant_long[tid]):
            for i, r in enumerate(q):
                if r is req:
                    del q[i]
                    break
        left = bool(self._tenant_short[tid] or self._tenant_long[tid])
        if next_tenant or not left:
            self._tenant_order.remove(tid)
            if left:
                self._tenant_order.append(tid)

    def _held_back(self, now: float) -> Tuple[List[ScheduledRequest], Optional[ScheduledRequest]]:
        """(the long prompts that let short ones go first now, one that has waited so long that it is next)"""
        waiting = self._waiting()
        if len(waiting) <= len(self._free_slots):
            return [], None
        long = [r for r in waiting if self._is_long(r)]
        if len(long) in (0, len(waiting)):
            return [], None
        first = min((r for r in long if r.passed_since is not None), key=lambda r: r.enqueued_at, default=None)
        if first is not None and now - max(first.passed_since, self._long_admitted_at) >= LONG_WAIT_S:
            return [], first
        busy = any(r.is_prefilling and not r.cancelled and (r.prefill_pos > r.saved_tokens or self._is_long(r)) for r in self.active.values())
        return (long, None) if busy else ([], None)

    def admit(self, free_blocks: Optional[int] = None, max_bypass: int = 4, now: Optional[float] = None) -> List[ScheduledRequest]:
        """Give free slots to waiting requests whose KV blocks fit."""
        admitted: List[ScheduledRequest] = []
        rem_blocks = int(free_blocks) if free_blocks is not None else None
        now = time.monotonic() if now is None else now
        self._drop_cancelled()
        while self._free_slots and self._tenant_order:
            held, overdue = self._held_back(now)
            may = lambda r: not any(r is h for h in held)
            req = overdue or self._next_waiting(may)
            next_tenant = True
            if rem_blocks is not None:
                if req.need_blocks <= rem_blocks:
                    if req.req_id == self._blocked_head_req_id:
                        self._blocked_head_req_id = None
                        self._head_bypass_count = 0
                else:
                    # Head request doesn't fit yet: allow bounded short-request bypass to prevent HOL stall,
                    # then hold new admissions to prevent starving the large (e.g. 250K) request!
                    if self._blocked_head_req_id != req.req_id:
                        self._blocked_head_req_id = req.req_id
                        self._head_bypass_count = 0
                    if self._head_bypass_count >= max_bypass:
                        break
                    req, next_tenant = self._next_waiting(lambda r: may(r) and r.need_blocks <= rem_blocks), False
                    if req is None:
                        break
                    self._head_bypass_count += 1
            self._take(req, next_tenant)
            if self._is_long(req):
                self._long_admitted_at = now
            else:
                for r in self._waiting():
                    if r.enqueued_at < req.enqueued_at and self._is_long(r):
                        r.passed_by += 1
                        r.passed_since = now if r.passed_since is None else r.passed_since
            slot = heapq.heappop(self._free_slots)
            req.slot = slot
            self.active[slot] = req
            admitted.append(req)
            if rem_blocks is not None:
                rem_blocks = max(0, rem_blocks - max(0, int(req.need_blocks)))
        return admitted

    def plan(self) -> StepPlan:
        """Pure planning helper: returns StepPlan for current active requests."""
        return plan_step(
            list(self.active.values()),
            decode_turns_since_prefill=self._decode_turns_since_prefill,
            decode_steps_per_prefill_chunk=self.decode_steps_per_prefill_chunk,
            turns=self.prefill_turns,
            batch_buckets=self.batch_buckets,
        )

    def next_turn(
        self,
        *,
        free_blocks: Optional[int] = None,
        max_bypass: int = 4,
    ) -> Tuple[Literal["idle", "prefill", "decode"], List[ScheduledRequest]]:
        self.admit(free_blocks=free_blocks, max_bypass=max_bypass)
        return self.plan_turn()

    def plan_turn(self) -> Tuple[Literal["idle", "prefill", "decode"], List[ScheduledRequest]]:
        """What to do next with the requests that have a slot."""
        sp = self.plan()
        self._decode_turns_since_prefill = sp.next_decode_turns_since_prefill
        return (sp.kind, [self.active[s] for s in sp.slot_ids if s in self.active])

    def chunk_size_for(self, req: ScheduledRequest) -> int:
        """Tokens of the request's next prefill chunk."""
        return self.prefill_turns.next_tokens(req)

    def release(self, slot: int) -> Optional[ScheduledRequest]:
        req = self.active.pop(slot, None)
        if req is not None:
            req.slot = -1
            if slot not in self._free_slots:
                heapq.heappush(self._free_slots, slot)
        return req
