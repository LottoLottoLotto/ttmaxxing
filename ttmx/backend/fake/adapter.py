# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU fake backend & tokenizer so core, scheduler, API, and emx contract tests run with 0 cards."""
from __future__ import annotations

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
    """Deterministic CPU-only TTModelAdapter with zero ttnn/torch imports."""

    def __init__(self, max_seq_len: int = 8192, model_id: str = "Fake-TTMX-Model", **_kwargs: Any) -> None:
        self.max_seq_len = int(max_seq_len)
        self.model_id = model_id
        self.startup_s = 0.01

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
        prompt = list(full_prompt_ids) if full_prompt_ids is not None else list(token_ids)
        if snapshot_cb is not None and len(prompt) >= 2:
            snapshot_cb(len(prompt), StateSnapshot(length=len(prompt), owner_tokens=tuple(prompt), payload=None))
        first = 1000 + (sum(prompt) % 500)
        return first, {"prefill_path": "fake", "prefill_ms": 0.2, "chunked_prefill_ms": 0.2, "trace_recapture_ms": 0.0}

    def decode_step(self, cmd: StepCmd) -> StepResult:
        t0 = time.perf_counter()
        cur = int(cmd.token_ids[0])
        nxt = 2 if (cur % 17 == 16) else (cur + 1)
        return StepResult(
            slot_ids=cmd.slot_ids,
            emitted_tokens=((nxt,),),
            drafted_counts=(0,),
            accepted_counts=(0,),
            next_draft_k=(0,),
            device_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def capture_state(self, slot: int, owner_tokens: Tuple[int, ...]) -> StateSnapshot:
        return StateSnapshot(length=len(owner_tokens), owner_tokens=owner_tokens, payload=None)

    def restore_state(self, slot: int, snap: StateSnapshot, new_tokens: Sequence[int], spec_k: int = -1) -> None:
        assert tuple(new_tokens[: snap.length]) == snap.owner_tokens

    def reset_slot(self, slot: int) -> None:
        pass

    def release_traces(self) -> None:
        pass
