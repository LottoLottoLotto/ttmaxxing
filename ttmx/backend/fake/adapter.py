# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU fake backend & tokenizer: deterministic hash-of-history oracle + per-KV-slot canary + hold/release gate.

Zero ttnn/torch imports. Proves no cross-sequence or cross-tenant mixing across scheduler,
KVBlockPool, SnapshotStore, and speculation with 0 cards.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ttmx.core.interfaces import (
    DeviceGroup,
    MemoryPlan,
    ModelInfo,
    SamplingConfig,
    StateSnapshot,
    StepCmd,
    StepResult,
    TTModelAdapter,
)

_MASK64 = 0xFFFFFFFFFFFFFFFF


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _chain_hash(h: int, val: int) -> int:
    return _splitmix64(h ^ ((int(val) & _MASK64) * 0xD6E8FEB86659FD93 & _MASK64))


def _history_hash(tokens: Sequence[int]) -> int:
    h = 0x243F6A8885A308D3
    for idx, t in enumerate(tokens):
        h = _chain_hash(h, (idx << 24) ^ int(t))
    return h


def _oracle_token(history_h: int, abs_pos: int, sampling: SamplingConfig) -> int:
    """Deterministic position-keyed token oracle: depends ONLY on full history, abs_pos, and (seed if temp>0)."""
    h = _chain_hash(history_h, abs_pos)
    if sampling.temperature > 0.0:
        h = _chain_hash(h, sampling.seed)
    return 1000 + int(h % 50000)


class FakeTokenizer:
    """Zero-dependency byte-level tokenizer for cardless CI and emx contract tests."""

    EOS_ID = 2

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def format_chat(self, messages: List[Dict[str, Any]], reasoning_effort: str = "medium") -> List[int]:
        text = "|".join(f"{m.get('role','')}:{m.get('content','')}" for m in messages)
        return [1] + [100 + (b % 200) for b in text.encode("utf-8")[:512]] + [4]

    def encode_text(self, text: str) -> List[int]:
        return [100 + (b % 200) for b in text.encode("utf-8")]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out = [f"t{int(i)}" for i in ids if not (skip_special_tokens and int(i) < 10)]
        return " ".join(out)

    def split_thinking_and_final(self, gen_ids: Sequence[int]) -> Tuple[List[int], List[int]]:
        return [], list(gen_ids)


class FakeModelAdapter(TTModelAdapter):
    """Deterministic hash-of-history oracle + per-KV-slot chained-hash canary + hold/release gate."""

    def __init__(self, max_seq_len: int = 8192, model_id: str = "Fake-TTMX-Model", **_kwargs: Any) -> None:
        self.max_seq_len = int(max_seq_len)
        self.model_id = model_id
        self.startup_s = 0.01
        self._slot_history: Dict[int, List[int]] = {}
        self._slot_canary: Dict[int, int] = {}
        self._kv_slot_canary: Dict[int, int] = {}  # block_id -> chained canary word
        self._hold_event = threading.Event()
        self._hold_event.set()  # open by default; call hold() to pause steps for race tests

    def hold(self) -> None:
        """Pause subsequent prefill/decode steps until release() is called (for concurrency race tests)."""
        self._hold_event.clear()

    def release(self) -> None:
        """Release any held prefill/decode steps."""
        self._hold_event.set()

    def describe(self) -> ModelInfo:
        return ModelInfo(
            model_id=self.model_id,
            vocab_size=262144,
            eos_token_ids=(2,),
            max_ctx=self.max_seq_len,
            kv_block_size=64,
            n_kv_layers=8,
            has_mtp=True,
            max_draft_k=3,
            has_vision=False,
        )

    def plan_memory(self, device_group: DeviceGroup, max_seqs: int, max_ctx: int) -> MemoryPlan:
        return MemoryPlan(
            n_chips=device_group.n_chips,
            weights_bytes_per_chip=0,
            state_bytes_per_slot_per_chip=0,
            kv_bytes_per_block_per_chip=0,
            trace_region_bytes=0,
            max_slots=max_seqs,
            num_kv_blocks=max(64, (max_ctx + 63) // 64 + max_seqs),
            free_margin_bytes_per_chip=device_group.geometry.dram_bytes_allocatable,
        )

    def _stamp_blocks(self, block_table: Sequence[int], canary: int) -> None:
        for bid in block_table:
            if bid > 0:
                self._kv_slot_canary[int(bid)] = canary

    def _verify_blocks(self, block_table: Sequence[int], expected_canary: int) -> None:
        for bid in block_table:
            if bid > 0:
                got = self._kv_slot_canary.get(int(bid))
                if got is not None and got != expected_canary:
                    raise AssertionError(
                        f"KV slot canary corruption on block {bid}: expected {expected_canary:#x}, got {got:#x}"
                    )

    def prefill_chunk(
        self,
        slot: int,
        token_ids: Sequence[int],
        start_pos: int,
        block_table: Sequence[int],
        sampling: SamplingConfig,
        *,
        is_final: bool = True,
        full_prompt_ids: Optional[Sequence[int]] = None,
        snapshot_cb: Optional[Callable[[int, StateSnapshot], None]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        self._hold_event.wait(timeout=10.0)
        prompt = list(full_prompt_ids) if full_prompt_ids is not None else list(token_ids)
        if start_pos > 0:
            prev = self._slot_history.get(slot, [])
            assert prev == prompt[:start_pos], f"FakeModelAdapter slot {slot} prefix mismatch at start_pos={start_pos}"
        self._slot_history[slot] = list(prompt)
        h = _history_hash(prompt)
        self._slot_canary[slot] = h
        self._stamp_blocks(block_table, h)

        if snapshot_cb is not None and len(prompt) >= 2:
            snapshot_cb(
                len(prompt),
                StateSnapshot(length=len(prompt), owner_tokens=tuple(prompt), payload={"history_hash": h}),
            )
        first = _oracle_token(h, len(prompt) - 1, sampling)
        return first, {"prefill_path": "fake", "prefill_ms": 0.2, "chunked_prefill_ms": 0.2, "trace_recapture_ms": 0.0}

    def decode_step(self, cmd: StepCmd) -> StepResult:
        self._hold_event.wait(timeout=10.0)
        t0 = time.perf_counter()
        emitted: List[Tuple[int, ...]] = []
        drafted: List[int] = []
        accepted: List[int] = []
        next_k: List[int] = []
        for i, slot in enumerate(cmd.slot_ids):
            cur_tok = int(cmd.token_ids[i])
            cur_pos = int(cmd.logical_pos[i])
            sampling = cmd.sampling[i] if i < len(cmd.sampling) else SamplingConfig()
            if cur_pos == 0:
                hist = []
                self._slot_history[slot] = hist
            else:
                hist = self._slot_history.setdefault(slot, [])
                expected_canary = self._slot_canary.get(slot, _history_hash(hist))
                if i < len(cmd.block_tables):
                    self._verify_blocks(cmd.block_tables[i], expected_canary)
            hist.append(cur_tok)
            h = _history_hash(hist)
            self._slot_canary[slot] = h
            if i < len(cmd.block_tables):
                self._stamp_blocks(cmd.block_tables[i], h)
            nxt = _oracle_token(h, cur_pos, sampling)
            emitted.append((nxt,))
            drafted.append(0)
            accepted.append(0)
            next_k.append(0)
        return StepResult(
            slot_ids=cmd.slot_ids,
            emitted_tokens=tuple(emitted),
            drafted_counts=tuple(drafted),
            accepted_counts=tuple(accepted),
            next_draft_k=tuple(next_k),
            device_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def capture_state(self, slot: int, owner_tokens: Tuple[int, ...]) -> StateSnapshot:
        h = _history_hash(owner_tokens)
        return StateSnapshot(length=len(owner_tokens), owner_tokens=owner_tokens, payload={"history_hash": h})

    def restore_state(self, slot: int, snap: StateSnapshot, new_tokens: Sequence[int], spec_k: int = -1) -> None:
        assert tuple(new_tokens[: snap.length]) == snap.owner_tokens
        expected_h = _history_hash(snap.owner_tokens)
        if isinstance(snap.payload, dict) and "history_hash" in snap.payload:
            assert snap.payload["history_hash"] == expected_h, "Snapshot history hash mismatch"
        self._slot_history[slot] = list(snap.owner_tokens)
        self._slot_canary[slot] = expected_h

    def reset_slot(self, slot: int) -> None:
        self._slot_history.pop(slot, None)
        self._slot_canary.pop(slot, None)

    def release_traces(self) -> None:
        pass
