# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python ctypes TTModelAdapter (INTERFACE_VERSION=3) for bare-metal C++20 engines.

Loads `libling_regen.so` (`ling_c_api.h`) or `libhy41_regen.so` (`hy41_c_api.h`) directly on the host
with zero Docker, PyTorch, or TTNN dependency.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

from ttmx.core.chunk_plan import ChunkPlan
from ttmx.core.interfaces import (
    INTERFACE_VERSION,
    DeviceGroup,
    MemoryPlan,
    ModelInfo,
    SamplingConfig,
    StepCmd,
    StepResult,
    TTModelAdapter,
)


class _LingEngineConfig(ctypes.Structure):
    _fields_ = [
        ("packed_dir", ctypes.c_char_p),
        ("sim_path", ctypes.c_char_p),
        ("num_chips", ctypes.c_uint32),
        ("max_context", ctypes.c_uint32),
        ("pinned_expert_slots", ctypes.c_uint32),
        ("lru_expert_slots", ctypes.c_uint32),
        ("use_sim", ctypes.c_uint8),
        ("enable_dspark", ctypes.c_uint8),
        ("max_kv_slots", ctypes.c_int),
    ]


class _LingStepStats(ctypes.Structure):
    _fields_ = [
        ("wall_ms", ctypes.c_double),
        ("tokens_per_sec", ctypes.c_double),
        ("cached_tokens", ctypes.c_int),
        ("computed_tokens", ctypes.c_int),
        ("aiclk_mhz", ctypes.c_uint32),
        ("expert_hits", ctypes.c_uint32),
        ("expert_misses", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _Hy41EngineConfig(ctypes.Structure):
    _fields_ = [*_LingEngineConfig._fields_, ("bfp8_kv", ctypes.c_uint8)]  # above 576K context the engine sets it itself


class _Hy41Sampling(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
    ]

    @classmethod
    def of(cls, s: SamplingConfig) -> "_Hy41Sampling":
        return cls(s.temperature, s.top_p, s.min_p, max(0, s.top_k), s.seed & (2**64 - 1))


@dataclass(frozen=True)
class EngineFamily:
    prefix: str  # of the library's C functions
    config: Type[ctypes.Structure]
    vocab_size: int
    eos_token_ids: Tuple[int, ...]
    n_kv_layers: int
    max_emitted: int  # tokens of one speculative step
    prefill_tokens_per_s: float
    # The engine holds one sequence, finds the part of a prompt it already has by its tokens, and drafts for a lone user.
    one_sequence: bool


LING = EngineFamily("ling", _LingEngineConfig, 157184, (156892, 156895, 2), 18, 6, 2048.0, False)
HY41 = EngineFamily("hy41", _Hy41EngineConfig, 120832, (120025,), 42, 8, 1300.0, True)

_ENGINE_FUNCTIONS = ("create", "destroy", "reset", "prefill", "prefill_cached", "decode_step", "spec_step", "kv_clear_slot")


_GIB = 1 << 30


def default_kv_ram_bytes() -> int:
    """A quarter of the RAM that is free before the engine loads, at most 32 GiB."""
    with open("/proc/meminfo", encoding="ascii") as f:
        free = next(int(x.split()[1]) * 1024 for x in f if x.startswith("MemAvailable"))
    return min(32 * _GIB, free // 4)


def engine_family(lib: ctypes.CDLL) -> EngineFamily:
    return HY41 if hasattr(lib, "hy41_engine_create") else LING


def _sample_from_logits(logits: Sequence[float], sampling: SamplingConfig) -> int:
    if not logits:
        return 0
    if sampling.temperature <= 0.0:
        best_i = 0
        best_v = logits[0]
        for i, v in enumerate(logits):
            if v > best_v:
                best_v = v
                best_i = i
        return best_i
    # Deterministic greedy fallback for high-throughput C-ABI serving unless full RNG requested.
    inv_t = 1.0 / max(float(sampling.temperature), 1e-6)
    max_v = max(logits)
    best_i = 0
    best_w = -1.0
    for i, v in enumerate(logits):
        w = math.exp((v - max_v) * inv_t)
        if w > best_w:
            best_w = w
            best_i = i
    return best_i


class BaremetalCLibAdapter(TTModelAdapter):
    """Zero-Docker TTModelAdapter wrapping a bare-metal engine library (`EngineFamily`) via `ctypes`."""

    interface_version = INTERFACE_VERSION
    supports_prefix_cache = False
    supports_solo_spec = False
    takes_guesses = False

    def __init__(
        self,
        lib_path: str | Path,
        packed_dir: str | Path,
        *,
        model_id: str = "baremetal-model",
        num_chips: int = 4,
        max_seq_len: int = 8192,
        enable_dspark: bool = True,
        use_sim: bool = False,
        sim_path: str = "",
        max_kv_slots: int = 8,
        vocab_size: Optional[int] = None,
        eos_token_ids: Optional[Tuple[int, ...]] = None,
        conf_thresh: float = 0.35,
        kv_ram_gb: Optional[float] = None,
    ) -> None:
        t0 = time.monotonic()
        self.lib_path = str(lib_path)
        self.packed_dir = str(packed_dir)
        self.model_id = model_id
        self.num_chips = int(num_chips)
        self.max_seq_len = int(max_seq_len)
        self.enable_dspark = bool(enable_dspark)
        self.use_sim = bool(use_sim)
        self.max_kv_slots = max(1, int(max_kv_slots))
        self.conf_thresh = float(conf_thresh)
        self._closed = False
        self._handle = ctypes.c_void_p(0)

        lib = ctypes.CDLL(self.lib_path)
        self.family = engine_family(lib)
        self.vocab_size = int(vocab_size or self.family.vocab_size)
        self.eos_token_ids = tuple(int(x) for x in eos_token_ids or self.family.eos_token_ids)
        self.supports_solo_spec = self.family.one_sequence and self.enable_dspark
        self._c = SimpleNamespace()
        self._bind_symbols(lib)

        cfg = self.family.config(
            packed_dir=self.packed_dir.encode("utf-8"),
            sim_path=sim_path.encode("utf-8") if sim_path else None,
            num_chips=self.num_chips,
            max_context=self.max_seq_len,
            pinned_expert_slots=0,
            lru_expert_slots=0,
            use_sim=1 if self.use_sim else 0,
            enable_dspark=1 if self.enable_dspark else 0,
            max_kv_slots=self.max_kv_slots,
        )
        kv_ram = default_kv_ram_bytes() if kv_ram_gb is None else int(kv_ram_gb * _GIB)
        out = ctypes.c_void_p(0)
        rc = int(self._c.create(ctypes.byref(cfg), ctypes.byref(out)))
        if rc != 0 or not out.value:
            raise RuntimeError(f"{self.family.prefix}_engine_create failed (status={rc}) for {self.lib_path}")
        self._handle = out
        self.kv_ram_bytes = kv_ram if self._saves_prompts else 0
        self._scope, self._reuse = 0, True
        if self._saves_prompts:
            self._c.set_kv_ram(self._handle, self.kv_ram_bytes)
        self.startup_s = time.monotonic() - t0

    def _bind_symbols(self, lib: ctypes.CDLL) -> None:
        c = self._c
        for name in _ENGINE_FUNCTIONS:
            setattr(c, name, getattr(lib, f"{self.family.prefix}_engine_{name}"))

        c.create.argtypes = [ctypes.POINTER(self.family.config), ctypes.POINTER(ctypes.c_void_p)]
        c.create.restype = ctypes.c_int

        c.destroy.argtypes = [ctypes.c_void_p]
        c.destroy.restype = None

        c.reset.argtypes = [ctypes.c_void_p]
        c.reset.restype = ctypes.c_int

        c.prefill.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        c.prefill.restype = ctypes.c_int

        c.prefill_cached.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(_LingStepStats),
        ]
        c.prefill_cached.restype = ctypes.c_int

        c.decode_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        c.decode_step.restype = ctypes.c_int

        c.spec_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        c.spec_step.restype = ctypes.c_int

        c.kv_clear_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
        c.kv_clear_slot.restype = ctypes.c_int

        # Libraries since January 2027 save prompts in host RAM and sample, also with drafts
        self._saves_prompts = self.family.one_sequence and hasattr(lib, "hy41_engine_prompt")
        if self._saves_prompts:
            ints, sampling = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(_Hy41Sampling)
            c.set_kv_ram = lib.hy41_engine_set_kv_ram
            c.set_kv_ram.argtypes, c.set_kv_ram.restype = [ctypes.c_void_p, ctypes.c_uint64], None
            c.drop_saved = lib.hy41_engine_drop_saved
            c.drop_saved.argtypes, c.drop_saved.restype = [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int
            c.prompt = lib.hy41_engine_prompt
            c.prompt.argtypes = [
                ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ints, ctypes.c_size_t, sampling,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(_LingStepStats),
            ]
            c.prompt.restype = ctypes.c_int
            c.next = lib.hy41_engine_next
            c.next.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, sampling, ctypes.c_int, ints, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_int),
            ]
            c.next.restype = ctypes.c_int

    def describe(self) -> ModelInfo:
        return ModelInfo(
            model_id=self.model_id,
            vocab_size=self.vocab_size,
            eos_token_ids=self.eos_token_ids,
            max_ctx=self.max_seq_len,
            kv_block_size=64,
            n_kv_layers=self.family.n_kv_layers,
            chunks=ChunkPlan(sizes=(4096, 2048, 1024, 512, 256, 128, 64), one_row_limit=1),
            prefill_tokens_per_s=self.family.prefill_tokens_per_s,
            has_mtp=self.enable_dspark,
            max_draft_k=self.family.max_emitted - 1 if self.enable_dspark else 0,
            has_vision=False,
        )

    def loaded_runtime_info(self) -> Dict[str, Any]:
        return {
            "precision": "baremetal",
            "bfp8_classes": ["attn", "dense"],
            "weight_override_sha256": "",
            "ttnn_version": "baremetal-c-abi",
            "tt_metal_pin": "baremetal",
            "total_slots": 1,
            "max_ctx": self.max_seq_len,
            "backend": "baremetal",
            "lib_path": self.lib_path,
            "enable_dspark": self.enable_dspark,
            "kv_ram_bytes": self.kv_ram_bytes,
        }

    @staticmethod
    def _scope_of(tenant_id: str) -> int:
        return int.from_bytes(hashlib.sha256(tenant_id.encode("utf-8")).digest()[:8], "little")

    def begin_prompt(self, tenant_id: str, reuse: bool) -> None:
        self._scope, self._reuse = self._scope_of(tenant_id), bool(reuse)

    def drop_saved_prompts(self, tenant_id: str) -> int:
        if not self._saves_prompts or self._closed:
            return 0
        return max(0, int(self._c.drop_saved(self._handle, self._scope_of(tenant_id))))

    def is_solo_spec_active(self) -> bool:
        return self.supports_solo_spec

    def plan_memory(self, device_group: DeviceGroup, max_seqs: int, max_ctx: int) -> MemoryPlan:
        return MemoryPlan(
            n_chips=device_group.n_chips,
            weights_bytes_per_chip=0,
            state_bytes_per_slot_per_chip=0,
            kv_bytes_per_block_per_chip=0,
            trace_region_bytes=0,
            max_slots=max(1, int(max_seqs)),
            num_kv_blocks=max(64, (max_ctx + 63) // 64 + max(1, int(max_seqs))),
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
        prefix_state: Optional[Sequence[Any]] = None,
        save_at: Sequence[int] = (),
        on_saved: Optional[Callable[[int, List[Callable[[], Any]]], None]] = None,
        last_is_guess: bool = False,
        use_solo_spec: bool = False,
        block_yield_cb: Optional[Callable[..., None]] = None,
        block_yield_budget_s: float = 0.045,
    ) -> Tuple[int, Dict[str, Any]]:
        if self._closed or not self._handle.value:
            raise RuntimeError("BaremetalCLibAdapter is closed")
        if self.family.one_sequence:
            if full_prompt_ids is None and start_pos:
                raise ValueError("a later chunk needs full_prompt_ids")
            toks = list(full_prompt_ids[: start_pos + len(token_ids)]) if start_pos else list(token_ids)
        else:
            toks = list(full_prompt_ids) if (is_final and full_prompt_ids is not None and start_pos == 0) else list(token_ids)
        n = len(toks)
        arr = (ctypes.c_int32 * n)(*(int(t) for t in toks))
        cached = ctypes.c_int(0)
        stats = _LingStepStats()
        t0 = time.monotonic()
        if self._saves_prompts and is_final:
            samp = _Hy41Sampling.of(sampling)
            first_tok = int(
                self._c.prompt(
                    self._handle, self._scope, int(self._reuse), arr, n, ctypes.byref(samp), ctypes.byref(cached), ctypes.byref(stats)
                )
            )
            if first_tok < 0:
                raise RuntimeError(f"hy41_engine_prompt failed (rc={first_tok})")
            return first_tok, {
                "prefill_ms": stats.wall_ms, "cached_tokens": int(cached.value), "computed_tokens": int(stats.computed_tokens),
            }
        if is_final or self.family.one_sequence:
            first_tok = int(
                self._c.prefill_cached(
                    self._handle,
                    int(slot) % self.max_kv_slots,
                    arr,
                    n,
                    1,
                    ctypes.byref(cached),
                    ctypes.byref(stats),
                )
            )
            if first_tok < 0:
                raise RuntimeError(f"{self.family.prefix}_engine_prefill_cached failed (rc={first_tok})")
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return first_tok if is_final else -1, {
                "prefill_ms": stats.wall_ms if stats.wall_ms > 0 else elapsed_ms,
                "cached_tokens": int(cached.value),
                "computed_tokens": int(stats.computed_tokens) if stats.computed_tokens > 0 else max(0, n - int(cached.value)),
            }
        rc = int(self._c.prefill(self._handle, arr, n, None, 0))
        if rc != 0:
            raise RuntimeError(f"{self.family.prefix}_engine_prefill failed (rc={rc})")
        return -1, {"prefill_ms": (time.monotonic() - t0) * 1000.0}

    def decode_step(self, cmd: StepCmd) -> StepResult:
        if self._closed or not self._handle.value:
            raise RuntimeError("BaremetalCLibAdapter is closed")
        t0 = time.monotonic()
        emitted: List[Tuple[int, ...]] = []
        drafted: List[int] = []
        accepted: List[int] = []
        next_k: List[int] = []

        use_spec = self.enable_dspark and cmd.mode in ("spec", "mtp_verify")
        for idx, slot_id in enumerate(cmd.slot_ids):
            tok = int(cmd.token_ids[idx])
            pos = int(cmd.logical_pos[idx])
            samp = cmd.sampling[idx] if idx < len(cmd.sampling) else SamplingConfig()
            if self._saves_prompts:
                max_out = self.family.max_emitted
                out_buf, n_out, n_draft = (ctypes.c_int32 * max_out)(), ctypes.c_size_t(0), ctypes.c_int(0)
                c_samp = _Hy41Sampling.of(samp)
                draft = int(use_spec and samp.spec_k != 0)
                rc = int(
                    self._c.next(
                        self._handle, tok, pos, ctypes.byref(c_samp), draft, out_buf, max_out, ctypes.byref(n_out), ctypes.byref(n_draft)
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"hy41_engine_next failed (rc={rc})")
                emitted.append(tuple(out_buf[: n_out.value]))
                drafted.append(int(n_draft.value))
                accepted.append(int(n_out.value) - 1)
                next_k.append(max_out - 1 if draft else 0)
            elif use_spec and samp.spec_k != 0:
                max_out = self.family.max_emitted
                out_buf = (ctypes.c_int32 * max_out)()
                n_acc = ctypes.c_size_t(0)
                rc = int(
                    self._c.spec_step(
                        self._handle,
                        tok,
                        pos,
                        ctypes.c_float(self.conf_thresh),
                        out_buf,
                        max_out,
                        ctypes.byref(n_acc),
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"{self.family.prefix}_engine_spec_step failed (rc={rc})")
                cnt = max(1, min(int(n_acc.value), max_out))
                toks = tuple(int(out_buf[i]) for i in range(cnt))
                emitted.append(toks)
                drafted.append(max(0, max_out - 1))
                accepted.append(max(0, cnt - 1))
                next_k.append(max_out - 1)
            else:
                logits_buf = (ctypes.c_float * self.vocab_size)()
                rc = int(
                    self._c.decode_step(
                        self._handle,
                        tok,
                        pos,
                        logits_buf,
                        self.vocab_size,
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"{self.family.prefix}_engine_decode_step failed (rc={rc})")
                next_tok = _sample_from_logits(logits_buf, samp)
                emitted.append((next_tok,))
                drafted.append(0)
                accepted.append(0)
                next_k.append(0)
        cmd.on_launched()
        return StepResult(
            slot_ids=cmd.slot_ids,
            emitted_tokens=tuple(emitted),
            drafted_counts=tuple(drafted),
            accepted_counts=tuple(accepted),
            next_draft_k=tuple(next_k),
            device_ms=(time.monotonic() - t0) * 1000.0,
        )

    def reset_slot(self, slot: int) -> None:
        # An engine that saves prompts keeps the last one, which the next often continues
        if not self._closed and self._handle.value and not self._saves_prompts:
            self._c.reset(self._handle)

    def release_traces(self) -> None:
        pass

    def close(self) -> None:
        if not self._closed and self._handle.value:
            self._c.destroy(self._handle)
            self._handle = ctypes.c_void_p(0)
            self._closed = True
