# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""TTModelAdapter wrapping the bare-metal Blackhole P150 Qwen4-35B-A3B engine (`libqwen4_regen.so`).

Zero TT-Metal, zero Docker, zero PyTorch: calls `q4_open_ex` / `q4_prefill` / `q4_decode_step` /
`q4_dflash_spec_step_batch` directly over ctypes and honors per-request KVBlockPool block IDs for B=1..32.
"""
from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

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
from ttmx.core.spec_stats import AdaptiveSpecController
from ttmx.models.qwen4_baremetal.tokenizer import load_eos_token_ids


_DEFAULT_Q4Q_PATH = "/var/tmp/qwen4-baremetal/qwen4_40L_bfp4_gptq_strict.q4q"
_DEFAULT_PLE_DIR = "/var/tmp/qwen4-35b-a3b/ple_int8"
_DEFAULT_DFLASH_PATH = "/var/tmp/qwen4-baremetal/qwen4_dflash2.q4q"

_KV_BLOCK_SIZE = 64
_KV_LAYER_BYTES = 69632  # 10 FA layers x 68 KiB = 680 KiB/block (BFP8 paged KV)
_N_KV_LAYERS = 10
_MAX_SLOTS_HW = 32
_MAX_FULL_LOGITS_SLOTS = 8
_MAX_BLOCKS_PER_SEQ = 2048  # 131,072 tokens max per sequence


def _resolve_default_lib_path() -> str:
    env = os.environ.get("QWEN4_LIB_PATH")
    if env:
        return env
    repo_root = Path(__file__).resolve().parents[3]
    candidates = (
        repo_root / "baremetal" / "_out" / "libqwen4_regen.so",
        Path.home() / "work" / "p150-regen" / "_out" / "libqwen4_regen.so",
        Path("/var/tmp/qwen4-baremetal/libqwen4_regen.so"),
    )
    for c in candidates:
        if c.is_file():
            return str(c)
    return str(candidates[0])


class _Q4StepStats(ctypes.Structure):
    _fields_ = [
        ("wall_ms", ctypes.c_double),
        ("dev_ms", ctypes.c_double),
        ("hc_ms", ctypes.c_double),
        ("ple_ms", ctypes.c_double),
        ("gdn_ms", ctypes.c_double),
        ("fa_ms", ctypes.c_double),
        ("moe_gu_ms", ctypes.c_double),
        ("moe_dn_ms", ctypes.c_double),
        ("lmh_ms", ctypes.c_double),
        ("misc_ms", ctypes.c_double),
        ("sub_ms", ctypes.c_double * 16),
    ]


class _Q4DFlashStats(ctypes.Structure):
    _fields_ = [
        ("total_ms", ctypes.c_double),
        ("draft_ms", ctypes.c_double),
        ("verify_ms", ctypes.c_double),
        ("commit_ms", ctypes.c_double),
        ("append_ms", ctypes.c_double),
        ("n_accepted", ctypes.c_uint32),
        ("verify_detail", _Q4StepStats),
    ]


def _sample_from_logits(
    logits: np.ndarray,
    cfg: SamplingConfig,
    rng: np.random.Generator,
    seen_tokens: Optional[Sequence[int]] = None,
) -> int:
    """Sample one token ID from float32 logits with temperature, top-k, top-p, min-p, rep penalty."""
    if cfg.temperature <= 0.0:
        return int(np.argmax(logits))

    x = logits.astype(np.float32, copy=True)
    if cfg.repetition_penalty != 1.0 and seen_tokens:
        rp = float(cfg.repetition_penalty)
        idx = np.fromiter(set(seen_tokens), dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < x.shape[0])]
        vals = x[idx]
        x[idx] = np.where(vals < 0.0, vals * rp, vals / rp)

    x /= float(cfg.temperature)
    x -= float(np.max(x))

    top_k = int(cfg.top_k) if cfg.top_k and cfg.top_k > 0 else 0
    k_sel = min(top_k, x.shape[0]) if top_k > 0 else min(512, x.shape[0])
    part = np.argpartition(x, -k_sel)[-k_sel:]
    sub_logits = x[part]
    probs = np.exp(sub_logits)
    probs /= float(np.sum(probs))
    cand_ids = part

    order = np.argsort(probs)[::-1]
    probs = probs[order]
    cand_ids = cand_ids[order]

    if cfg.min_p > 0.0:
        thresh = float(cfg.min_p) * float(probs[0])
        keep = probs >= thresh
        if np.any(keep):
            probs = probs[keep]
            cand_ids = cand_ids[keep]

    if 0.0 < cfg.top_p < 1.0:
        csum = np.cumsum(probs)
        cutoff = max(1, min(int(np.searchsorted(csum, float(cfg.top_p))) + 1, probs.shape[0]))
        probs = probs[:cutoff]
        cand_ids = cand_ids[:cutoff]

    probs = probs / float(np.sum(probs))
    return int(cand_ids[int(rng.choice(len(cand_ids), p=probs))])


def _extract_top_logprobs(
    logits: np.ndarray,
    chosen_tok: int,
    top_k: int,
) -> Tuple[float, Tuple[Tuple[int, float], ...]]:
    """Compute exact log-softmax for chosen_tok and top-K alternatives in float64."""
    x = logits.astype(np.float64, copy=False)
    m = float(np.max(x))
    lse = m + float(np.log(np.sum(np.exp(x - m))))
    chosen_lp = float(x[int(chosen_tok)] - lse)
    k = max(0, min(20, int(top_k)))
    if k == 0:
        return chosen_lp, ()
    k_sel = min(k, x.shape[0])
    part = np.argpartition(x, -k_sel)[-k_sel:]
    order = part[np.argsort(x[part])[::-1]]
    alts = tuple((int(idx), float(x[int(idx)] - lse)) for idx in order)
    return chosen_lp, alts


# Regime-transition token IDs in Qwen4 vocab (248,320): </think>, <tool_call>, ``` code fences
_QWEN4_REGIME_RESET_TOKENS = (248069, 248058, 73594, 13872)


class Qwen4BaremetalAdapter(TTModelAdapter):
    """Bare-metal 1x Blackhole P150 adapter for Qwen4-35B-A3B (`B=1..32`, DFlash-2 at `B=1..4`)."""

    supports_solo_spec = True

    def __init__(
        self,
        model_dir: str = "/var/tmp/qwen4-35b-a3b/hf",
        *,
        max_seq_len: int = 131072,
        max_slots: int = 1,
        precision: str = "bfp8",
        kv_pool_blocks: Optional[int] = None,
        tt_metal_pin: Optional[str] = None,
        q4q_path: Optional[str] = None,
        ple_dir: Optional[str] = None,
        dflash_q4q_path: Optional[str] = None,
        lib_path: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.model_dir = Path(model_dir)
        self.precision = precision
        self._tt_metal_pin = tt_metal_pin or os.environ.get("TTMX_TT_METAL_PIN", "cand")
        self.max_slots = max(1, min(int(max_slots), _MAX_SLOTS_HW))
        self._eos_token_ids = load_eos_token_ids(self.model_dir)

        resolved_lib = lib_path or _resolve_default_lib_path()
        resolved_q4q = q4q_path or os.environ.get("QWEN4_Q4Q_PATH") or _DEFAULT_Q4Q_PATH
        resolved_ple = ple_dir or os.environ.get("QWEN4_PLE_DIR") or _DEFAULT_PLE_DIR

        df_env = dflash_q4q_path if dflash_q4q_path is not None else os.environ.get("QWEN4_DFLASH_Q4Q_PATH", "")
        if df_env.strip().lower() in ("off", "none", "0", "false"):
            resolved_dflash = ""
        elif df_env:
            resolved_dflash = df_env
        else:
            resolved_dflash = _DEFAULT_DFLASH_PATH if Path(_DEFAULT_DFLASH_PATH).is_file() else ""

        if not Path(resolved_lib).is_file():
            raise FileNotFoundError(f"libqwen4_regen.so not found at {resolved_lib}")
        if not Path(resolved_q4q).is_file():
            raise FileNotFoundError(f"Q4Q weights not found at {resolved_q4q}")

        # Physical KV budget on 1x P150 (32 GiB GDDR6) with BFP8 KV (680 KiB/block):
        # up to 8192 physical blocks (524,288 KV tokens) across 32 slots.
        default_phys_blks = 8192
        max_phys_blocks = int(os.environ.get("QWEN4_MAX_KV_BLOCKS", str(default_phys_blks)))
        if kv_pool_blocks is not None and int(kv_pool_blocks) > 0:
            max_phys_blocks = min(max_phys_blocks, ((int(kv_pool_blocks) + 1 + 7) // 8) * 8)
        max_phys_blocks = max(64, (max_phys_blocks // 8) * 8)
        max_ctx_single = max(1024, min(_MAX_BLOCKS_PER_SEQ, max_phys_blocks - 4) * _KV_BLOCK_SIZE)
        self._max_ctx = max(1024, min(int(max_seq_len), 131072, max_ctx_single))
        blocks_per_slot = (self._max_ctx + _KV_BLOCK_SIZE - 1) // _KV_BLOCK_SIZE
        req_blocks = max(64, self.max_slots * blocks_per_slot + self.max_slots + 4)
        self._max_kv_blocks = min(max_phys_blocks, ((req_blocks + 7) // 8) * 8)
        # KVBlockPool reserves block 0 as sentinel and allocates 1..kv_pool_blocks (< _max_kv_blocks)
        self.kv_pool_blocks = (
            min(int(kv_pool_blocks), self._max_kv_blocks - 1)
            if (kv_pool_blocks is not None and int(kv_pool_blocks) > 0)
            else (self._max_kv_blocks - 1)
        )

        ple_mmap = int(os.environ.get("QWEN4_PLE_MMAP", "1"))
        self._dflash_max_prompt = int(os.environ.get("QWEN4_DFLASH_MAX_PROMPT", "65536"))

        self._lib = self._load_lib(resolved_lib)
        self._handle = self._lib.q4_open_ex(
            resolved_q4q.encode("utf-8"),
            resolved_ple.encode("utf-8") if resolved_ple else None,
            ctypes.c_uint32(self._max_kv_blocks),
            ctypes.c_uint32(self.max_slots),
            ctypes.c_int(ple_mmap),
            resolved_dflash.encode("utf-8") if resolved_dflash else None,
        )
        if not self._handle:
            raise RuntimeError(f"q4_open_ex({resolved_q4q}) failed")

        self._num_layers = int(self._lib.q4_num_layers(self._handle))
        self._vocab_size = int(self._lib.q4_vocab_size(self._handle))
        self._has_dflash = bool(self._lib.q4_has_dflash(self._handle))
        self.startup_s = float(self._lib.q4_startup_ms(self._handle)) / 1000.0
        self.supports_solo_spec = bool(self._has_dflash)
        self._weights_bytes = int(19.74 * (1024**3))

        self._lock = threading.Lock()
        self._closed = False
        self._slot_rngs: Dict[int, np.random.Generator] = {}
        self._slot_history: Dict[int, List[int]] = {}
        self._slot_bt_cache: Dict[int, Any] = {}
        self._slot_bt_arr: Dict[int, np.ndarray] = {}
        self._dflash_valid: Dict[int, bool] = {}
        self._dflash_ctx_len: Dict[int, int] = {}
        self._spec_ctrl: Dict[int, AdaptiveSpecController] = {}
        self._logits_buf = np.empty((_MAX_FULL_LOGITS_SLOTS, self._vocab_size), dtype=np.float32)
        self._b1_s = (ctypes.c_uint32 * 1)(0)
        self._b1_t = (ctypes.c_uint32 * 1)(0)
        self._b1_p = (ctypes.c_uint32 * 1)(0)
        self._b1_top1 = (ctypes.c_uint32 * 1)(0)
        self._b1_val = (ctypes.c_float * 1)(0.0)
        self._b1_st = _Q4StepStats()
        self._b1_null_f32 = ctypes.POINTER(ctypes.c_float)()

    @staticmethod
    def _load_lib(path: str) -> ctypes.CDLL:
        lib = ctypes.CDLL(path)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u16_p = ctypes.POINTER(ctypes.c_uint16)
        f32_p = ctypes.POINTER(ctypes.c_float)
        st_p = ctypes.POINTER(_Q4StepStats)
        df_p = ctypes.POINTER(_Q4DFlashStats)

        lib.q4_open_ex.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_char_p,
        ]
        lib.q4_open_ex.restype = ctypes.c_void_p

        lib.q4_close.argtypes = [ctypes.c_void_p]
        lib.q4_close.restype = None

        lib.q4_num_layers.argtypes = [ctypes.c_void_p]
        lib.q4_num_layers.restype = ctypes.c_uint32

        lib.q4_vocab_size.argtypes = [ctypes.c_void_p]
        lib.q4_vocab_size.restype = ctypes.c_uint32

        lib.q4_max_kv_blocks.argtypes = [ctypes.c_void_p]
        lib.q4_max_kv_blocks.restype = ctypes.c_uint32

        lib.q4_has_dflash.argtypes = [ctypes.c_void_p]
        lib.q4_has_dflash.restype = ctypes.c_int

        lib.q4_startup_ms.argtypes = [ctypes.c_void_p]
        lib.q4_startup_ms.restype = ctypes.c_double

        lib.q4_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.q4_reset_slot.restype = None

        lib.q4_set_page_table.argtypes = [ctypes.c_void_p, ctypes.c_uint32, u16_p, ctypes.c_uint32]
        lib.q4_set_page_table.restype = None

        lib.q4_prefill.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            u32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            u32_p,
            f32_p,
            f32_p,
            ctypes.c_int,
            st_p,
        ]
        lib.q4_prefill.restype = ctypes.c_int

        lib.q4_prefill_with_taps.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            u32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            u32_p,
            f32_p,
            f32_p,
            ctypes.c_int,
            st_p,
        ]
        lib.q4_prefill_with_taps.restype = ctypes.c_int

        lib.q4_decode_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            u32_p,
            u32_p,
            u32_p,
            u32_p,
            f32_p,
            f32_p,
            ctypes.c_int,
            f32_p,
            st_p,
        ]
        lib.q4_decode_step.restype = ctypes.c_int

        lib.q4_decode_step_taps.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            u32_p,
            u32_p,
            u32_p,
            u32_p,
            f32_p,
            ctypes.c_int,
            ctypes.c_int,
            st_p,
        ]
        lib.q4_decode_step_taps.restype = ctypes.c_int

        if hasattr(lib, "q4_dflash_append_ctx_slot"):
            lib.q4_dflash_append_ctx_slot.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                u32_p,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.q4_dflash_append_ctx_slot.restype = ctypes.c_int

        lib.q4_dflash_spec_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            u32_p,
            u32_p,
            df_p,
        ]
        lib.q4_dflash_spec_step.restype = ctypes.c_int

        lib.q4_dflash_spec_step_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            u32_p,
            u32_p,
            u32_p,
            u32_p,
            ctypes.c_uint32,
            u32_p,
            u32_p,
            df_p,
        ]
        lib.q4_dflash_spec_step_batch.restype = ctypes.c_int
        return lib

    def loaded_runtime_info(self) -> Dict[str, Any]:
        return {
            "backend": "qwen4_baremetal",
            "precision": self.precision,
            "total_slots": self.max_slots,
            "max_ctx": self._max_ctx,
            "tt_metal_pin": self._tt_metal_pin,
            "kv_pool_blocks": self.kv_pool_blocks,
            "max_kv_blocks": self._max_kv_blocks,
            "has_dflash": self._has_dflash,
        }

    def is_solo_spec_active(self) -> bool:
        return bool(self._has_dflash and any(self._dflash_valid.values()))

    def demote_solo_spec_to_batched(self) -> None:
        return None

    def describe(self) -> ModelInfo:
        return ModelInfo(
            model_id="qwen4_baremetal",
            vocab_size=self._vocab_size,
            eos_token_ids=self._eos_token_ids,
            max_ctx=self._max_ctx,
            kv_block_size=_KV_BLOCK_SIZE,
            n_kv_layers=_N_KV_LAYERS,
            chunks=ChunkPlan(sizes=(4096, 2048, 1024, 512, 256, 128, 64), one_row_limit=1),
            prefill_tokens_per_s=1730.0,
            has_mtp=self._has_dflash,
            max_draft_k=7 if self._has_dflash else 0,
            has_vision=False,
            dram_weights_bytes=self._weights_bytes,
        )

    def plan_memory(self, device_group: DeviceGroup, max_seqs: int, max_ctx: int) -> MemoryPlan:
        del max_ctx
        kv_bytes_per_block = _N_KV_LAYERS * _KV_LAYER_BYTES
        state_bytes_per_slot = 64 * 1024 * 1024
        used = self._weights_bytes + self._max_kv_blocks * kv_bytes_per_block + self.max_slots * state_bytes_per_slot
        free_margin = max(0, device_group.geometry.dram_bytes_allocatable - used)
        return MemoryPlan(
            n_chips=1,
            weights_bytes_per_chip=self._weights_bytes,
            state_bytes_per_slot_per_chip=state_bytes_per_slot,
            kv_bytes_per_block_per_chip=kv_bytes_per_block,
            trace_region_bytes=0,
            max_slots=min(max_seqs, _MAX_SLOTS_HW),
            num_kv_blocks=self._max_kv_blocks,
            free_margin_bytes_per_chip=free_margin,
            host_ram_bytes_required=int(21.0 * (1024**3)),
        )

    @staticmethod
    def _clean_block_table(block_table: Sequence[int]) -> np.ndarray:
        valid = [int(b) for b in block_table if int(b) > 0]
        if len(valid) > _MAX_BLOCKS_PER_SEQ:
            valid = valid[:_MAX_BLOCKS_PER_SEQ]
        return np.asarray(valid, dtype=np.uint16)

    def _sync_page_table_locked(self, slot: int, block_table: Sequence[int]) -> np.ndarray:
        if isinstance(block_table, tuple) and self._slot_bt_cache.get(slot) == block_table:
            return self._slot_bt_arr[slot]
        blks = self._clean_block_table(block_table)
        key = block_table if isinstance(block_table, tuple) else blks.tobytes()
        if self._slot_bt_cache.get(slot) != key and len(blks) > 0:
            self._lib.q4_set_page_table(
                self._handle,
                ctypes.c_uint32(slot),
                blks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_uint32(len(blks)),
            )
            self._slot_bt_cache[slot] = key
            self._slot_bt_arr[slot] = blks
        return blks

    def _rng_for(self, slot: int, seed: int) -> np.random.Generator:
        rng = self._slot_rngs.get(slot)
        if rng is None:
            rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
            self._slot_rngs[slot] = rng
        return rng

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
        **kwargs: Any,
    ) -> Tuple[int, Dict[str, Any]]:
        del (
            full_prompt_ids,
            prefix_state,
            save_at,
            on_saved,
            last_is_guess,
            use_solo_spec,
            block_yield_cb,
            block_yield_budget_s,
            kwargs,
        )
        if not token_ids:
            raise ValueError("prefill_chunk received empty token_ids")

        toks = np.asarray(token_ids, dtype=np.uint32)
        need_logits = bool(is_final and (sampling.temperature > 0.0 or sampling.top_logprobs >= 0))
        out_top1 = ctypes.c_uint32(0)
        out_val = ctypes.c_float(0.0)
        stats = _Q4StepStats()
        lg_ptr = (
            self._logits_buf[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if need_logits
            else ctypes.POINTER(ctypes.c_float)()
        )

        with self._lock:
            if self._closed or not self._handle:
                raise RuntimeError("Qwen4BaremetalAdapter is closed")
            if start_pos == 0:
                self._lib.q4_reset_slot(self._handle, ctypes.c_uint32(slot))
                self._slot_bt_cache.pop(slot, None)
                self._slot_bt_arr.pop(slot, None)
                self._slot_rngs[slot] = np.random.default_rng(int(sampling.seed) & 0xFFFFFFFFFFFFFFFF)
                self._slot_history[slot] = []
                self._dflash_valid[slot] = False
                self._dflash_ctx_len[slot] = 0
            self._slot_history.setdefault(slot, []).extend(int(t) for t in token_ids)
            self._sync_page_table_locked(slot, block_table)

            want_dflash_taps = (
                self._has_dflash
                and slot < 4
                and sampling.temperature <= 0.0
                and sampling.spec_k != 0
                and start_pos == 0
                and is_final
                and len(toks) <= self._dflash_max_prompt
            )
            if want_dflash_taps:
                rc = self._lib.q4_prefill_with_taps(
                    self._handle,
                    ctypes.c_uint32(slot),
                    toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.c_uint32(len(toks)),
                    ctypes.c_uint32(start_pos),
                    ctypes.byref(out_top1),
                    ctypes.byref(out_val),
                    lg_ptr,
                    ctypes.c_int(0 if is_final else 1),
                    ctypes.byref(stats),
                )
            else:
                self._dflash_valid[slot] = False
                rc = self._lib.q4_prefill(
                    self._handle,
                    ctypes.c_uint32(slot),
                    toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.c_uint32(len(toks)),
                    ctypes.c_uint32(start_pos),
                    ctypes.byref(out_top1),
                    ctypes.byref(out_val),
                    lg_ptr,
                    ctypes.c_int(0 if is_final else 1),
                    ctypes.byref(stats),
                )
            if rc != 0:
                raise RuntimeError(f"q4_prefill failed (rc={rc})")

            if want_dflash_taps:
                self._dflash_valid[slot] = True
                self._dflash_ctx_len[slot] = start_pos + len(toks)
                self._spec_ctrl[slot] = AdaptiveSpecController(
                    max_k=7,
                    regime_reset_tokens=_QWEN4_REGIME_RESET_TOKENS,
                )

            first_tok = -1
            meta_out: Dict[str, Any] = {"prefill_ms": float(stats.wall_ms)}
            if is_final:
                if sampling.temperature > 0.0:
                    rng = self._rng_for(slot, sampling.seed)
                    first_tok = _sample_from_logits(self._logits_buf[0], sampling, rng, self._slot_history.get(slot))
                else:
                    first_tok = int(out_top1.value)
                if sampling.top_logprobs >= 0:
                    meta_out["first_logprob"] = _extract_top_logprobs(
                        self._logits_buf[0], first_tok, sampling.top_logprobs
                    )
                self._slot_history.setdefault(slot, []).append(first_tok)

        return first_tok, meta_out

    def decode_step(self, cmd: StepCmd) -> StepResult:
        m_rows = len(cmd.slot_ids)
        if m_rows == 0 or m_rows > _MAX_SLOTS_HW:
            raise ValueError(f"decode_step m_rows={m_rows} out of [1..{_MAX_SLOTS_HW}]")

        samplings = cmd.sampling if cmd.sampling else tuple(SamplingConfig() for _ in range(m_rows))
        any_logprobs = any(s.top_logprobs >= 0 for s in samplings)

        # Shared greedy DFlash-2 speculative decode across B=1..4 with statistical K* + CUSUM regime control
        if (
            self._has_dflash
            and 1 <= m_rows <= 4
            and cmd.mode not in ("plain", "plain_yield_traced", "plain_untraced")
            and not cmd.return_logits
            and not any_logprobs
            and all(s.temperature <= 0.0 and s.spec_k != 0 for s in samplings)
            and (not cmd.max_new_remaining or all(rem > 1 for rem in cmd.max_new_remaining))
        ):
            cap_k = 7 if m_rows == 1 else 3
            with self._lock:
                if self._closed or not self._handle:
                    raise RuntimeError("Qwen4BaremetalAdapter is closed")
                all_ready = True
                chosen_ks: List[int] = []
                for r in range(m_rows):
                    sl = int(cmd.slot_ids[r])
                    bt = cmd.block_tables[r] if r < len(cmd.block_tables) else ()
                    blks = self._sync_page_table_locked(sl, bt)
                    avail_toks = len(blks) * _KV_BLOCK_SIZE - int(cmd.logical_pos[r])
                    if not self._dflash_valid.get(sl, False) or avail_toks < (cap_k + 1):
                        all_ready = False
                        break
                    req_k = samplings[r].spec_k
                    if req_k > 0:
                        chosen_ks.append(min(int(req_k), cap_k))
                    else:
                        ctrl = self._spec_ctrl.setdefault(
                            sl,
                            AdaptiveSpecController(max_k=7, regime_reset_tokens=_QWEN4_REGIME_RESET_TOKENS),
                        )
                        chosen_ks.append(ctrl.choose_k(cap_k=cap_k))
                k_draft = max(chosen_ks) if (all_ready and chosen_ks) else 0
                if all_ready and k_draft > 0:
                    cmd.on_launched()
                    s_arr = np.asarray(cmd.slot_ids, dtype=np.uint32)
                    a_arr = np.asarray(cmd.token_ids, dtype=np.uint32)
                    p_arr = np.asarray(cmd.logical_pos, dtype=np.uint32)
                    c_arr = np.asarray(
                        [self._dflash_ctx_len.get(int(sl), int(cmd.logical_pos[r])) for r, sl in enumerate(cmd.slot_ids)],
                        dtype=np.uint32,
                    )
                    em_flat = np.zeros(m_rows * 8, dtype=np.uint32)
                    n_em_arr = np.zeros(m_rows, dtype=np.uint32)
                    df_stats = _Q4DFlashStats()
                    rc = self._lib.q4_dflash_spec_step_batch(
                        self._handle,
                        ctypes.c_uint32(m_rows),
                        s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        ctypes.c_uint32(k_draft),
                        em_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        n_em_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        ctypes.byref(df_stats),
                    )
                    if rc != 0:
                        raise RuntimeError(f"q4_dflash_spec_step_batch(B={m_rows}) failed (rc={rc})")
                    emitted_all = []
                    drafted_all = []
                    accepted_all = []
                    for r in range(m_rows):
                        sl = int(cmd.slot_ids[r])
                        n_em = int(n_em_arr[r])
                        em_list = [int(em_flat[r * 8 + j]) for j in range(n_em)]
                        self._dflash_ctx_len[sl] = int(cmd.logical_pos[r]) + n_em
                        ctrl = self._spec_ctrl.get(sl)
                        if ctrl is not None:
                            ctrl.observe_spec_step(
                                k_draft,
                                max(0, n_em - 1),
                                total_ms=float(df_stats.total_ms),
                                draft_ms=float(df_stats.draft_ms),
                                verify_ms=float(df_stats.verify_ms),
                                emitted_tokens=em_list,
                            )
                        self._slot_history.setdefault(sl, []).extend(em_list)
                        emitted_all.append(tuple(em_list))
                        drafted_all.append(k_draft)
                        accepted_all.append(max(0, n_em - 1))
                    return StepResult(
                        slot_ids=cmd.slot_ids,
                        emitted_tokens=tuple(emitted_all),
                        drafted_counts=tuple(drafted_all),
                        accepted_counts=tuple(accepted_all),
                        device_ms=float(df_stats.total_ms),
                    )
                if (
                    all_ready
                    and k_draft == 0
                    and m_rows == 1
                    and hasattr(self._lib, "q4_dflash_append_ctx_slot")
                ):
                    # K* == 0: run fast single-token decode WITH tap capture so DFlash-2 KV ring stays warm
                    # for instant re-entry on periodic probe or </think> / <tool_call> regime transition!
                    sl0 = int(cmd.slot_ids[0])
                    cmd.on_launched()
                    self._b1_s[0] = sl0
                    self._b1_t[0] = int(cmd.token_ids[0])
                    self._b1_p[0] = int(cmd.logical_pos[0])
                    rc = self._lib.q4_decode_step_taps(
                        self._handle,
                        ctypes.c_uint32(1),
                        self._b1_s,
                        self._b1_t,
                        self._b1_p,
                        self._b1_top1,
                        self._b1_val,
                        ctypes.c_int(0),
                        ctypes.c_int(1),
                        ctypes.byref(self._b1_st),
                    )
                    if rc != 0:
                        raise RuntimeError(f"q4_decode_step_taps(M=1) failed (rc={rc})")
                    ams = ctypes.c_double(0.0)
                    rc_app = self._lib.q4_dflash_append_ctx_slot(
                        self._handle,
                        ctypes.c_uint32(sl0),
                        ctypes.c_uint32(1),
                        self._b1_p,
                        ctypes.byref(ams),
                    )
                    if rc_app == 0:
                        self._dflash_ctx_len[sl0] = int(cmd.logical_pos[0]) + 1
                    else:
                        self._dflash_valid[sl0] = False
                    tok = int(self._b1_top1[0])
                    ctrl0 = self._spec_ctrl.get(sl0)
                    if ctrl0 is not None:
                        ctrl0.observe_plain_step(
                            step_ms=float(self._b1_st.wall_ms),
                            emitted_tokens=(tok,),
                        )
                    self._slot_history.setdefault(sl0, []).append(tok)
                    return StepResult(
                        slot_ids=cmd.slot_ids,
                        emitted_tokens=((tok,),),
                        device_ms=float(self._b1_st.dev_ms) + float(ams.value),
                    )

        any_sampled = any(s.temperature > 0.0 for s in samplings)
        need_full_logits = bool(cmd.return_logits or any_sampled or any_logprobs)

        with self._lock:
            if self._closed or not self._handle:
                raise RuntimeError("Qwen4BaremetalAdapter is closed")
            for sl in cmd.slot_ids:
                self._dflash_valid[int(sl)] = False
            for r in range(m_rows):
                if r < len(cmd.block_tables):
                    self._sync_page_table_locked(int(cmd.slot_ids[r]), cmd.block_tables[r])
            cmd.on_launched()

            if m_rows == 1 and not need_full_logits:
                self._b1_s[0] = int(cmd.slot_ids[0])
                self._b1_t[0] = int(cmd.token_ids[0])
                self._b1_p[0] = int(cmd.logical_pos[0])
                rc = self._lib.q4_decode_step(
                    self._handle,
                    ctypes.c_uint32(1),
                    self._b1_s,
                    self._b1_t,
                    self._b1_p,
                    self._b1_top1,
                    self._b1_val,
                    self._b1_null_f32,
                    ctypes.c_int(0),
                    self._b1_null_f32,
                    ctypes.byref(self._b1_st),
                )
                if rc != 0:
                    raise RuntimeError(f"q4_decode_step(M=1) failed (rc={rc})")
                tok = int(self._b1_top1[0])
                self._slot_history.setdefault(int(cmd.slot_ids[0]), []).append(tok)
                return StepResult(
                    slot_ids=cmd.slot_ids,
                    emitted_tokens=((tok,),),
                    device_ms=float(self._b1_st.dev_ms),
                )

            out_top1 = np.zeros(m_rows, dtype=np.uint32)
            out_vals = np.zeros(m_rows, dtype=np.float32)
            dev_ms_total = 0.0
            host_logits_chunks: List[np.ndarray] = []
            tok_lps: List[Tuple[Tuple[float, Tuple[Tuple[int, float], ...]], ...]] = [() for _ in range(m_rows)]

            if need_full_logits and m_rows > _MAX_FULL_LOGITS_SLOTS:
                for off in range(0, m_rows, _MAX_FULL_LOGITS_SLOTS):
                    sub_m = min(_MAX_FULL_LOGITS_SLOTS, m_rows - off)
                    s_arr = np.asarray(cmd.slot_ids[off : off + sub_m], dtype=np.uint32)
                    t_arr = np.asarray(cmd.token_ids[off : off + sub_m], dtype=np.uint32)
                    p_arr = np.asarray(cmd.logical_pos[off : off + sub_m], dtype=np.uint32)
                    sub_top1 = np.zeros(sub_m, dtype=np.uint32)
                    sub_vals = np.zeros(sub_m, dtype=np.float32)
                    st = _Q4StepStats()
                    rc = self._lib.q4_decode_step(
                        self._handle,
                        ctypes.c_uint32(sub_m),
                        s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        sub_top1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        sub_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        self._logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_int(0),
                        ctypes.POINTER(ctypes.c_float)(),
                        ctypes.byref(st),
                    )
                    if rc != 0:
                        raise RuntimeError(f"q4_decode_step(sub_m={sub_m}) failed (rc={rc})")
                    dev_ms_total += float(st.dev_ms)
                    for k in range(sub_m):
                        r = off + k
                        sc = samplings[r]
                        slot = int(cmd.slot_ids[r])
                        if sc.temperature > 0.0:
                            rng = self._rng_for(slot, sc.seed)
                            out_top1[r] = _sample_from_logits(self._logits_buf[k], sc, rng, self._slot_history.get(slot))
                        else:
                            out_top1[r] = int(sub_top1[k])
                        if sc.top_logprobs >= 0:
                            tok_lps[r] = (_extract_top_logprobs(self._logits_buf[k], int(out_top1[r]), sc.top_logprobs),)
                    if cmd.return_logits:
                        host_logits_chunks.append(self._logits_buf[:sub_m].copy())
                emitted = []
                for r in range(m_rows):
                    tok = int(out_top1[r])
                    self._slot_history.setdefault(int(cmd.slot_ids[r]), []).append(tok)
                    emitted.append((tok,))
                host_logits = np.concatenate(host_logits_chunks, axis=0) if host_logits_chunks else None
            else:
                s_arr = np.asarray(cmd.slot_ids, dtype=np.uint32)
                t_arr = np.asarray(cmd.token_ids, dtype=np.uint32)
                p_arr = np.asarray(cmd.logical_pos, dtype=np.uint32)
                st = _Q4StepStats()
                lg_ptr = (
                    self._logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    if need_full_logits
                    else ctypes.POINTER(ctypes.c_float)()
                )
                rc = self._lib.q4_decode_step(
                    self._handle,
                    ctypes.c_uint32(m_rows),
                    s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_top1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    lg_ptr,
                    ctypes.c_int(0),
                    ctypes.POINTER(ctypes.c_float)(),
                    ctypes.byref(st),
                )
                if rc != 0:
                    raise RuntimeError(f"q4_decode_step(M={m_rows}) failed (rc={rc})")
                dev_ms_total = float(st.dev_ms)
                emitted = []
                for r in range(m_rows):
                    slot = int(cmd.slot_ids[r])
                    sc = samplings[r]
                    if sc.temperature > 0.0:
                        rng = self._rng_for(slot, sc.seed)
                        tok = _sample_from_logits(self._logits_buf[r], sc, rng, self._slot_history.get(slot))
                    else:
                        tok = int(out_top1[r])
                    if sc.top_logprobs >= 0:
                        tok_lps[r] = (_extract_top_logprobs(self._logits_buf[r], tok, sc.top_logprobs),)
                    self._slot_history.setdefault(slot, []).append(tok)
                    emitted.append((tok,))
                host_logits = self._logits_buf[:m_rows].copy() if cmd.return_logits else None

        return StepResult(
            slot_ids=cmd.slot_ids,
            emitted_tokens=tuple(emitted),
            device_ms=dev_ms_total,
            host_logits=host_logits,
            token_logprobs=tuple(tok_lps) if any_logprobs else (),
        )

    def reset_slot(self, slot: int) -> None:
        with self._lock:
            if not self._closed and self._handle:
                self._lib.q4_reset_slot(self._handle, ctypes.c_uint32(slot))
            self._slot_rngs.pop(slot, None)
            self._slot_history.pop(slot, None)
            self._slot_bt_cache.pop(slot, None)
            self._slot_bt_arr.pop(slot, None)
            self._dflash_valid.pop(slot, None)
            self._dflash_ctx_len.pop(slot, None)
            self._spec_ctrl.pop(slot, None)

    def release_traces(self) -> None:
        return None

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._handle:
                self._lib.q4_close(self._handle)
                self._handle = None
            self._closed = True
