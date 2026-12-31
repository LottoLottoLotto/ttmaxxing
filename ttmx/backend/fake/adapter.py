# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU fake backend & tokenizer: deterministic hash-of-history oracle + per-KV-slot canary + hold/release gate.

Zero ttnn/torch imports. Proves no cross-sequence or cross-tenant mixing across scheduler,
KVBlockPool, PrefixStore, and speculation with 0 cards.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ttmx.core.chunk_plan import ChunkPlan
from ttmx.core.interfaces import (
    DeviceGroup,
    MemoryPlan,
    ModelInfo,
    SamplingConfig,
    StepCmd,
    StepResult,
    TTModelAdapter,
)
from ttmx.core.prefix_store import Part
from ttmx.core.stream_text import RedecodedText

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


def _oracle_logprobs(
    history_h: int,
    abs_pos: int,
    chosen_tok: int,
    top_k: int,
) -> Tuple[float, Tuple[Tuple[int, float], ...]]:
    """Deterministic synthetic log-probabilities normalized over top candidates for cardless tests."""
    import math

    k = max(1, min(20, int(top_k) if top_k > 0 else 1))
    h = _chain_hash(history_h, abs_pos)
    # Chosen token has highest logit; alternatives have deterministic slightly lower logits
    raw_logits: List[Tuple[int, float]] = [(int(chosen_tok), 4.0 + ((h & 0xFF) / 512.0))]
    seen = {int(chosen_tok)}
    for j in range(1, max(k, 5) + 1):
        hj = _chain_hash(h, j * 131)
        alt = 1000 + int(hj % 50000)
        while alt in seen:
            alt = 1000 + ((alt - 999) % 50000)
        seen.add(alt)
        gap = 0.35 * j + ((hj & 0xFF) / 256.0)
        raw_logits.append((alt, raw_logits[0][1] - gap))
    m = raw_logits[0][1]
    lse = m + math.log(sum(math.exp(v - m) for _, v in raw_logits) + 0.05)
    normed = [(tid, float(v - lse)) for tid, v in raw_logits]
    top_out = tuple(normed[: int(top_k)]) if top_k > 0 else ()
    return normed[0][1], top_out


class FakeTokenizer:
    """Zero-dependency byte-level tokenizer for cardless CI and emx contract tests."""

    EOS_ID = 2
    THINK_START = THINK_END = None  # every token belongs to the final answer
    reasoning_efforts = ("low", "high", "max", "none", "medium")
    default_reasoning_effort = "high"
    reasoning_effort_aliases = {"minimal": "low", "xhigh": "max"}

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def format_chat(self, messages: List[Dict[str, Any]], reasoning_effort: str) -> List[int]:
        text = "|".join(f"{m.get('role','')}:{m.get('content','')}" for m in messages)
        return [1] + [100 + (b % 200) for b in text.encode("utf-8")[:512]] + [4]

    def encode_text(self, text: str) -> List[int]:
        return [100 + (b % 200) for b in text.encode("utf-8")]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out = [f"t{int(i)}" for i in ids if not (skip_special_tokens and int(i) < 10)]
        return " ".join(out)

    def stream_text(self) -> RedecodedText:
        return RedecodedText(self)

    def likely_first(self, prompt_ids: Sequence[int], reasoning_effort: str) -> Optional[int]:
        return None

    def split_thinking_and_final(self, gen_ids: Sequence[int]) -> Tuple[List[int], List[int]]:
        return [], list(gen_ids)


class FakeModelAdapter(TTModelAdapter):
    """Deterministic hash-of-history oracle + per-KV-slot chained-hash canary + hold/release gate."""

    supports_prefix_cache = True
    takes_guesses = True

    def __init__(
        self,
        max_seq_len: int = 8192,
        model_id: str = "Fake-TTMX-Model",
        *,
        supports_solo_spec: bool = False,
        **_kwargs: Any,
    ) -> None:
        self.max_seq_len = int(max_seq_len)
        self.model_id = model_id
        self.startup_s = 0.01
        self.supports_solo_spec = bool(supports_solo_spec)
        self._solo_active = False
        self._slot_history: Dict[int, List[int]] = {}
        self._slot_canary: Dict[int, int] = {}
        self._kv_slot_canary: Dict[int, int] = {}  # block_id -> chained canary word
        # Real block-indexed KV storage: (phys_block_id, offset_in_block) -> token_id
        self._kv_mem: Dict[Tuple[int, int], int] = {}
        self._saved_state: Any = None  # one buffer, as on a device: (number of the save, hash of the history)
        self._hold_event = threading.Event()
        self._hold_event.set()  # open by default; call hold() to pause steps for race tests

    def is_solo_spec_active(self) -> bool:
        return self._solo_active

    def demote_solo_spec_to_batched(self) -> None:
        self._solo_active = False

    def prepare_blocks(self, block_ids: Sequence[int]) -> None:
        """Zero physical KV blocks on allocation (never called on slot release)."""
        bs = 64
        for raw_bid in block_ids:
            bid = int(raw_bid)
            if bid <= 0:
                continue
            self._kv_slot_canary.pop(bid, None)
            for off in range(bs):
                self._kv_mem[(bid, off)] = 0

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
            chunks=ChunkPlan(sizes=(4096, 2048, 1024, 512, 256, 128, 64), one_row_limit=17),
            prefill_tokens_per_s=4096.0,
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
        use_solo_spec: bool = False,
        block_yield_cb: Optional[Callable[[], None]] = None,
        block_yield_budget_s: float = 0.045,
        full_prompt_ids: Optional[Sequence[int]] = None,
        prefix_state: Optional[Sequence[Any]] = None,
        save_at: Sequence[int] = (),
        on_saved: Optional[Callable[[int, List[Callable[[], Any]]], None]] = None,
        last_is_guess: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        self._hold_event.wait(timeout=10.0)
        if use_solo_spec and self.supports_solo_spec:
            self._solo_active = True
        bs = 64
        chunk = [int(t) for t in token_ids]
        end_pos = start_pos + len(chunk)
        has_bt = bool(block_table) and any(int(b) > 0 for b in block_table)
        if has_bt:
            for i, tid in enumerate(chunk):
                p = start_pos + i
                bid = int(block_table[p // bs])
                assert bid > 0, f"FakeModelAdapter prefill wrote sentinel block 0 at pos={p}"
                self._kv_mem[(bid, p % bs)] = tid
            hist = [self._kv_mem.get((int(block_table[p // bs]), p % bs), -1) for p in range(end_pos)]
            if prefix_state is not None:  # like a recurrent state: it knows its tokens without the KV rows
                self._saved_state = None
                assert [p.data for p in prefix_state] == [_history_hash(hist[:start_pos])] * 2, "state and KV rows differ"
        else:
            prompt = list(full_prompt_ids) if full_prompt_ids is not None else list(chunk)
            if start_pos > 0:
                prev = self._slot_history.get(slot, [])
                assert prev == prompt[:start_pos], f"FakeModelAdapter slot {slot} prefix mismatch at start_pos={start_pos}"
            hist = list(prompt[:end_pos])
        self._slot_history[slot] = list(hist)
        h = _history_hash(hist)
        self._slot_canary[slot] = h
        self._stamp_blocks(block_table, h)

        for cut in save_at:
            assert start_pos < cut <= end_pos, (start_pos, cut, end_pos)
            saved = self._saved_state = (object(), _history_hash(hist[:cut]))

            def read() -> Part:
                assert self._saved_state is saved, "the state was overwritten before it was read"
                return Part(saved[1], 1000)

            on_saved(cut, [read, read])
        first = _oracle_token(h, end_pos - 1, sampling) if is_final else -1
        before = {"before": _oracle_token(_history_hash(hist[:-1]), end_pos - 2, sampling)} if last_is_guess else {}
        lp_meta: Dict[str, Any] = {}
        if is_final and sampling.top_logprobs >= 0:
            lp_meta["first_logprob"] = _oracle_logprobs(h, end_pos - 1, first, sampling.top_logprobs)
            if last_is_guess:
                lp_meta["before_logprob"] = _oracle_logprobs(
                    _history_hash(hist[:-1]), end_pos - 2, before["before"], sampling.top_logprobs
                )
        return first, {**before, **lp_meta, "prefill_path": "fake", "prefill_ms": 0.2, "chunked_prefill_ms": 0.2, "trace_recapture_ms": 0.0}

    def decode_step(self, cmd: StepCmd) -> StepResult:
        self._hold_event.wait(timeout=10.0)
        cmd.on_launched()
        t0 = time.perf_counter()
        bs = 64
        emitted: List[Tuple[int, ...]] = []
        drafted: List[int] = []
        accepted: List[int] = []
        next_k: List[int] = []
        tok_lps: List[Tuple[Tuple[float, Tuple[Tuple[int, float], ...]], ...]] = []
        any_lp = False
        for i, slot in enumerate(cmd.slot_ids):
            cur_tok = int(cmd.token_ids[i])
            cur_pos = int(cmd.logical_pos[i])
            sampling = cmd.sampling[i] if i < len(cmd.sampling) else SamplingConfig()
            bt = cmd.block_tables[i] if i < len(cmd.block_tables) else ()
            has_bt = bool(bt) and any(int(b) > 0 for b in bt)
            if cur_pos == 0:
                self._slot_history[slot] = []
            elif has_bt:
                hist_prev = self._slot_history.setdefault(slot, [])
                expected_canary = self._slot_canary.get(slot, _history_hash(hist_prev))
                self._verify_blocks(bt, expected_canary)
            if has_bt:
                bid = int(bt[cur_pos // bs])
                assert bid > 0, f"FakeModelAdapter decode wrote sentinel block 0 at pos={cur_pos}"
                self._kv_mem[(bid, cur_pos % bs)] = cur_tok
                # Next token strictly depends on real block-indexed KV storage!
                kv_hist = [self._kv_mem.get((int(bt[p // bs]), p % bs), -1) for p in range(cur_pos + 1)]
                self._slot_history[slot] = kv_hist
                h = _history_hash(kv_hist)
            else:
                hist = self._slot_history.setdefault(slot, [])
                hist.append(cur_tok)
                h = _history_hash(hist)
            self._slot_canary[slot] = h
            if has_bt:
                self._stamp_blocks(bt, h)
            nxt = _oracle_token(h, cur_pos, sampling)
            emitted.append((nxt,))
            drafted.append(0)
            accepted.append(0)
            next_k.append(0)
            if sampling.top_logprobs >= 0:
                any_lp = True
                tok_lps.append((_oracle_logprobs(h, cur_pos, nxt, sampling.top_logprobs),))
            else:
                tok_lps.append(())
        return StepResult(
            slot_ids=cmd.slot_ids,
            emitted_tokens=tuple(emitted),
            drafted_counts=tuple(drafted),
            accepted_counts=tuple(accepted),
            next_draft_k=tuple(next_k),
            device_ms=(time.perf_counter() - t0) * 1000.0,
            token_logprobs=tuple(tok_lps) if any_lp else (),
        )

    def kv_parts(self, n_blocks: int) -> int:
        return 2

    def _part_rows(self, blocks: Sequence[int], part: int) -> List[Tuple[int, int]]:
        half = len(blocks) // 2
        return [(int(b), off) for b in (blocks[half:] if part else blocks[:half]) for off in range(64)]

    def read_kv(self, first: int, blocks: Sequence[int], part: int) -> Part:
        rows = self._part_rows(blocks, part)
        return Part([self._kv_mem[at] for at in rows], 100 * len(rows))

    def write_kv(self, first: int, blocks: Sequence[int], part: int, data: Part) -> None:
        for at, token in zip(self._part_rows(blocks, part), data.data, strict=True):
            self._kv_mem[at] = token
            self._kv_slot_canary.pop(at[0], None)

    def reset_slot(self, slot: int) -> None:
        self._slot_history.pop(slot, None)
        self._slot_canary.pop(slot, None)

    def release_traces(self) -> None:
        pass
