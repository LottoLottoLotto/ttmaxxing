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
    next_decode_turns_since_prefill: int = 0
    next_prefill_rr_cursor: int = 0


def plan_step(
    active_requests: Sequence["ScheduledRequest"],
    *,
    decode_turns_since_prefill: int,
    decode_steps_per_prefill_chunk: int,
    chunk_align: int,
    solo_large_chunk: int,
    max_seq_len: int,
    prefill_rr_cursor: int = 0,
) -> StepPlan:
    """Pure function returning the next StepPlan without mutating any request or scheduler state.

    Policy (survey A3):
      - One permanent slot per request, no preemption.
      - Decode first; prefill round-robins one aligned chunk per session, pausing only at chunk boundaries.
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
        return StepPlan(kind="idle", next_decode_turns_since_prefill=0, next_prefill_rr_cursor=prefill_rr_cursor)

    if prefilling and (not decoding or decode_turns_since_prefill >= decode_steps_per_prefill_chunk):
        idx = prefill_rr_cursor % len(prefilling)
        chosen = prefilling[idx]
        rem = len(chosen.prompt_ids) - chosen.prefill_pos
        if (not decoding) and rem >= solo_large_chunk and max_seq_len >= solo_large_chunk:
            c_sz = solo_large_chunk
        else:
            c_sz = min(rem, chunk_align)
        return StepPlan(
            kind="prefill",
            slot_ids=(chosen.slot,),
            chunk_sizes=(c_sz,),
            next_decode_turns_since_prefill=0,
            next_prefill_rr_cursor=(idx + 1) % max(len(prefilling), 1),
        )

    return StepPlan(
        kind="decode",
        slot_ids=tuple(r.slot for r in decoding),
        chunk_sizes=(1,) * len(decoding),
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
    ) -> None:
        self.max_slots = int(max_slots)
        self.chunk_align = int(chunk_align)
        self.solo_large_chunk = int(solo_large_chunk)
        self.short_prompt_threshold = int(short_prompt_threshold)
        self.decode_steps_per_prefill_chunk = max(1, int(decode_steps_per_prefill_chunk))

        self._free_slots: List[int] = list(range(self.max_slots - 1, -1, -1))
        self._waiting_short: Deque[ScheduledRequest] = deque()
        self._waiting_long: Deque[ScheduledRequest] = deque()
        self.active: Dict[int, ScheduledRequest] = {}  # slot -> request
        self._decode_turns_since_prefill: int = 0
        self._prefill_rr_cursor: int = 0

    @property
    def free_slots(self) -> int:
        return len(self._free_slots)

    def submit(self, req: ScheduledRequest) -> None:
        if len(req.prompt_ids) <= self.short_prompt_threshold:
            self._waiting_short.append(req)
        else:
            self._waiting_long.append(req)

    def _admit_waiting(self) -> None:
        while self._free_slots and (self._waiting_short or self._waiting_long):
            req = self._waiting_short.popleft() if self._waiting_short else self._waiting_long.popleft()
            if req.cancelled:
                continue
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
        if (not has_active_decode) and remaining >= self.solo_large_chunk and max_seq_len >= self.solo_large_chunk:
            return self.solo_large_chunk
        return min(remaining, self.chunk_align)

    def release(self, slot: int) -> Optional[ScheduledRequest]:
        req = self.active.pop(slot, None)
        if req is not None:
            req.slot = -1
            if slot not in self._free_slots:
                self._free_slots.append(slot)
        return req
