# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Five frozen N-chip interfaces for TTMaxxing (NATIVE_ENGINE_DESIGN.md §3 & §10).

1. DeviceGroup & ChipGeometry
2. WeightShardPlan(N)
3. CollectivePlan(N)
4. TTModelAdapter (with optional ExpertTier / HostTableTier hooks)
5. StepCmd / StepResult
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from .chunk_plan import ChunkPlan

INTERFACE_VERSION = 3


# ---------------------------------------------------------------------------
# 1. DeviceGroup & ChipGeometry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChipGeometry:
    arch: Literal["blackhole", "wormhole"]
    dram_bytes_usable: int
    dram_bytes_allocatable: int
    dram_channels: int
    worker_grid: Tuple[int, int]  # (cols, rows)

    @classmethod
    def blackhole_p300c(cls) -> "ChipGeometry":
        return cls(
            arch="blackhole",
            dram_bytes_usable=int(31.83 * (1024**3)),
            dram_bytes_allocatable=int(31.0 * (1024**3)),
            dram_channels=8,
            worker_grid=(11, 10),
        )


@dataclass(frozen=True)
class DeviceGroup:
    chip_ids: Tuple[int, ...]
    mesh_shape: Tuple[int, int]
    geometry: ChipGeometry
    interconnect: Literal["eth_ring", "pcie_p2p", "host_bounce"] = "eth_ring"
    lock_fds: Tuple[int, ...] = ()

    @property
    def n_chips(self) -> int:
        return len(self.chip_ids)

    @classmethod
    def p300x2(cls, lock_fds: Sequence[int] = ()) -> "DeviceGroup":
        return cls(
            chip_ids=(0, 1, 2, 3),
            mesh_shape=(1, 4),
            geometry=ChipGeometry.blackhole_p300c(),
            interconnect="eth_ring",
            lock_fds=tuple(lock_fds),
        )


@dataclass(frozen=True)
class GroupPrompt:
    """One prompt of `TTModelAdapter.prefill_together`."""

    slot: int
    tokens: Tuple[int, ...]
    block_table: Tuple[int, ...]
    sampling: "SamplingConfig"
    last_is_guess: bool = False


# ---------------------------------------------------------------------------
# 2. WeightShardPlan(N)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WeightShardPlan:
    """Dynamic per-rank tile sharding across arbitrary N chips (never assumes N == 4)."""

    n_chips: int
    tile_size: int = 32

    def tile_range(self, total_tiles: int, rank: int) -> Tuple[int, int]:
        if not (0 <= rank < self.n_chips):
            raise ValueError(f"rank {rank} out of [0, {self.n_chips})")
        base = total_tiles // self.n_chips
        rem = total_tiles % self.n_chips
        start = rank * base + min(rank, rem)
        count = base + (1 if rank < rem else 0)
        return (start, start + count)

    def dim_range(self, dim: int, rank: int) -> Tuple[int, int]:
        total_tiles = math.ceil(dim / self.tile_size)
        t0, t1 = self.tile_range(total_tiles, rank)
        return (t0 * self.tile_size, min(t1 * self.tile_size, dim))


# ---------------------------------------------------------------------------
# 3. CollectivePlan(N)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CollectivePlan:
    """Deterministic rank-ordered (0..N-1) collective policy with payload-aware link count."""

    n_chips: int
    rank_order: Tuple[int, ...]
    decode_max_bytes_1link: int = 262_144  # <= 256 KB uses 1 link (51-58 us measured)
    prefill_links: int = 2                 # >= 4 MB uses 2 links (28.1 GB/s measured)

    @classmethod
    def default_ring(cls, n_chips: int) -> "CollectivePlan":
        return cls(n_chips=n_chips, rank_order=tuple(range(n_chips)))

    def num_links_for_bytes(self, payload_bytes: int) -> int:
        if self.n_chips <= 1:
            return 0
        return 1 if payload_bytes <= self.decode_max_bytes_1link else self.prefill_links


# ---------------------------------------------------------------------------
# 4. Model metadata, memory plan, tier configs, and wire structs (5)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExpertTierConfig:
    """Optional hybrid card/CPU expert tier (None for all-on-card models like NemoChonk)."""

    total_experts: int
    card_resident_experts: int
    card_dtype: str      # "bfp8_b" | "bfp4_b" | "mxfp4_native" | "codebook_2b"
    cpu_dtype: str       # "mxfp4" | "iq3_s"
    cpu_threads: int = 8


@dataclass(frozen=True)
class HostTableTierConfig:
    """Optional host/NVMe lookup table tier (e.g., DeepSeek Engram or Qwen PLE)."""

    name: str
    layer_ids: Tuple[int, ...]
    total_bytes: int
    backing: Literal["nvme", "host_ram"]


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    vocab_size: int
    eos_token_ids: Tuple[int, ...]
    max_ctx: int
    kv_block_size: int
    n_kv_layers: int
    chunks: ChunkPlan
    prefill_tokens_per_s: float  # about; the engine weighs waiting prompts by it
    has_mtp: bool = False
    max_draft_k: int = 0
    has_vision: bool = False
    dram_weights_bytes: int = 0
    expert_tier: Optional[ExpertTierConfig] = None
    host_table_tier: Optional[HostTableTierConfig] = None


@dataclass(frozen=True)
class MemoryPlan:
    n_chips: int
    weights_bytes_per_chip: int
    state_bytes_per_slot_per_chip: int
    kv_bytes_per_block_per_chip: int
    trace_region_bytes: int
    max_slots: int
    num_kv_blocks: int
    free_margin_bytes_per_chip: int
    host_ram_bytes_required: int = 0


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0  # 0 = off; order of the filters: temperature, top_k, top_p, min_p
    min_p: float = 0.005
    seed: int = 42
    spec_k: int = -1  # -1 = adaptive, 0 = plain M=1, 1..3 = fixed K
    repetition_penalty: float = 1.0
    top_logprobs: int = -1  # -1 = off, 0..20 = return chosen token logprob + top-K alternatives


def _nothing() -> None:
    pass


@dataclass
class StepCmd:
    """5. Fixed-size per-step command wire struct (host -> device)."""

    # plain: one token per slot. spec, mtp_verify: with drafts, for one slot. The other two are plain steps within the
    # prefill of another user: plain_yield_traced from a trace, if the adapter `supports_traced_yield`, else plain_untraced.
    mode: Literal["plain", "spec", "mtp_verify", "plain_yield_traced", "plain_untraced"]
    slot_ids: Tuple[int, ...]
    token_ids: Tuple[int, ...]            # current committed token per active slot
    logical_pos: Tuple[int, ...]          # position to write next per active slot
    block_tables: Tuple[Tuple[int, ...], ...] = ()
    sampling: Tuple[SamplingConfig, ...] = ()
    max_new_remaining: Tuple[int, ...] = ()
    return_logits: bool = False
    # In a step of several users the adapter calls it as soon as the device works and the host only waits, and before any
    # other long work of the host, such as a trace capture. The engine then does what would have delayed the launch.
    on_launched: Callable[[], None] = _nothing


@dataclass
class StepResult:
    """5. Fixed-size per-step result wire struct (device -> host)."""

    slot_ids: Tuple[int, ...]
    emitted_tokens: Tuple[Tuple[int, ...], ...]  # 1..(K+1) emitted token IDs per slot
    drafted_counts: Tuple[int, ...] = ()
    accepted_counts: Tuple[int, ...] = ()
    next_draft_k: Tuple[int, ...] = ()
    device_ms: float = 0.0
    host_logits: Optional[Any] = None
    # Optional per-slot, per-emitted-token (chosen_logprob, ((alt_token_id, alt_logprob), ...))
    token_logprobs: Tuple[Tuple[Tuple[float, Tuple[Tuple[int, float], ...]], ...], ...] = ()


@dataclass
class DraftOut:
    slot_ids: Tuple[int, ...]
    draft_tokens: Tuple[Tuple[int, ...], ...]
    device_ms: float = 0.0


# ---------------------------------------------------------------------------
# 4. TTModelAdapter
# ---------------------------------------------------------------------------
class TTModelAdapter(ABC):
    """Narrow model-port interface shared across NemoChonk, DeepSeek, and Glimmer."""

    startup_s = 0.0  # what loading took
    kv_pool_blocks: Optional[int] = None  # usable blocks of the KV pool; None: enough for every slot at `max_ctx`

    @abstractmethod
    def describe(self) -> ModelInfo:
        ...

    def loaded_runtime_info(self) -> Dict[str, Any]:
        """What was really loaded, for /health and the checks at the start: precision, total_slots, max_ctx, tt_metal_pin..."""
        return {}

    @abstractmethod
    def plan_memory(self, device_group: DeviceGroup, max_seqs: int, max_ctx: int) -> MemoryPlan:
        ...

    @abstractmethod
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
        prefix_state: Optional[Sequence[Any]] = None,
        save_at: Sequence[int] = (),
        on_saved: Optional[Callable[[int, List[Callable[[], Any]]], None]] = None,
        last_is_guess: bool = False,
        use_solo_spec: bool = False,
        block_yield_cb: Optional[Callable[..., None]] = None,
        block_yield_budget_s: float = 0.045,
    ) -> Tuple[int, Dict[str, Any]]:
        """Prefill the prompt's tokens from `start_pos` on, `token_ids`, into slot.

        `prefix_state` is the saved state of the tokens before `start_pos`, whose KV rows are already in the blocks. At
        each of the `save_at` cuts the model sets its state aside and calls `on_saved(cut, reads)`; the reads return
        the `prefix_store.Part`s of the state and are valid until the next state is set aside or resumed from.

        `last_is_guess`: the last token is not the client's but the expected first one of the answer. `before` in the result
        is then the token that the model gives in its place. If it is another one, the caller starts over without the guess.

        `use_solo_spec`: the request is alone, in slot 0; see `supports_solo_spec`.

        `block_yield_cb` runs decode steps of other users. A model whose chunks take long calls it between two parts of the
        chunk whenever `block_yield_budget_s` have passed since the last call.

        Returns (first_generated_token_id_or_-1_if_not_final, timing_metadata_dict).
        """
        ...

    # A path of its own for a user who is alone, with drafts. `prefill_chunk` enters it with `use_solo_spec`, and before
    # somebody else gets a turn the engine calls `demote_solo_spec_to_batched`, also in the middle of a prompt.
    supports_solo_spec = False

    def is_solo_spec_active(self) -> bool:
        return False

    def demote_solo_spec_to_batched(self) -> None:
        pass

    takes_guesses = False  # whether `prefill_chunk` and `prefill_together` know `last_is_guess`

    # Short prompts that can be prefilled together, with the result each has alone.
    prefill_group = 1  # how many

    def groups_prefill(self, tokens: int) -> bool:
        """Whether a whole prompt of that many tokens, from an empty slot, can be in a group."""
        return False

    def prefill_together(self, prompts: Sequence["GroupPrompt"]) -> List[Tuple[int, Dict[str, Any]]]:
        """Prefill up to `prefill_group` whole prompts; returns what `prefill_chunk` returns for each."""
        raise NotImplementedError

    # New blocks of a request, before anything is written to them.
    def prepare_blocks(self, block_ids: Sequence[int]) -> None:
        pass

    def prepare_blocks_slice(self, pending_blocks: List[int], max_blocks: int = 128) -> int:
        """Prepare up to `max_blocks` of `pending_blocks` and take them off the list. Returns how many."""
        blocks = pending_blocks[:max_blocks]
        self.prepare_blocks(blocks)
        del pending_blocks[: len(blocks)]
        return len(blocks)

    batches_draft = False  # whether plain steps may also write the KV row after the current one, for a drafted token
    supports_traced_yield = False  # whether decode steps within the prefill of another user can run from a trace
    last_step_traced = True  # whether the last "plain_yield_traced" step did

    @abstractmethod
    def decode_step(self, cmd: StepCmd) -> StepResult:
        ...

    def draft_step(
        self,
        slot_ids: Sequence[int],
        token_ids: Sequence[int],
        logical_pos: Sequence[int],
        block_tables: Sequence[Sequence[int]],
    ) -> DraftOut:
        raise NotImplementedError("Model does not support standalone draft_step")

    # An engine that saves prompts itself. It reports what it reused as `cached_tokens` of `prefill_chunk`.
    def begin_prompt(self, tenant_id: str, reuse: bool) -> None:
        """Whose prompt the next `prefill_chunk` is, and whether it may continue from a saved one of theirs."""

    def drop_saved_prompts(self, tenant_id: str) -> int:
        """Forget the tenant's saved prompts. Returns how many there were."""
        return 0

    # Saved prefixes (core/prefix_store.py). `blocks` hold the rows of the logical blocks `first`, `first` + 1, ...
    supports_prefix_cache = False

    def kv_parts(self, n_blocks: int) -> int:
        """In how many parts the KV rows of `n_blocks` blocks are read and written."""
        raise NotImplementedError

    def read_kv(self, first: int, blocks: Sequence[int], part: int) -> Any:
        """One `prefix_store.Part` of the KV rows in `blocks`."""
        raise NotImplementedError

    def write_kv(self, first: int, blocks: Sequence[int], part: int, data: Any) -> None:
        raise NotImplementedError

    def encode_images(self, images: Sequence[Any]) -> Any:
        raise NotImplementedError("Model does not support vision inputs")

    @abstractmethod
    def reset_slot(self, slot: int) -> None:
        ...

    @abstractmethod
    def release_traces(self) -> None:
        ...

    def close(self) -> None:
        self.release_traces()
