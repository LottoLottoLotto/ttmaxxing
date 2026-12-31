# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Canonical TTModelAdapter for NemoChonk-Nano-95B-A7B-Preview on 4x Blackhole (TP=4)."""
from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import math
import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
import ttnn

from ttmx.core.failures import free_frames
from ttmx.core.kv_pool import size_kv_pool_from_free_dram
from ttmx.blocks.spec_dispatch import execute_spec_decode_step, feed_prompt_to_drafter
from ttmx.core.lookup_drafter import (
    DraftDepthPolicy,
    DraftStats,
    SuffixLookupDrafter,
)
from ttmx.core.fast_prefill import fast_prefill_enabled
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S
from ttmx.core.scheduler import LaneAssigner, select_batch_bucket
from ttmx.models.nemochonk.batched_drafts import draft_bytes_per_block
from ttmx.models.nemochonk.batched_runner import NemoChonkBatchedRunner
from ttmx.models.nemochonk.group_prefill import PLACES, GroupPrefill
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.blocks.dsa import L1_SCORE_MARGIN, l1_score_bytes, l1_score_rows
from ttmx.blocks.ops import env_flag, fused_wide_prefill_mode
from ttmx.kernels.grouped_experts import check_server_expert_flags, expert_batch, expert_rows, moe_meta_backend
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.prefix_io import PrefixIO
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner
from ttmx.models.nemochonk.traced_prefill import TracedPrefill
from ttmx.backend.ttnn import ChipLockManager, DeviceSession
from ttmx.backend.ttnn.lifecycle import get_free_dram_bytes
from ttmx.backend.ttnn.trace_arena import TraceScratchArena, corruptible_allocation_scope
from ttmx.blocks import sampling as _sampling
from ttmx.core.interfaces import (
    DeviceGroup,
    GroupPrompt,
    MemoryPlan,
    ModelInfo,
    SamplingConfig,
    StepCmd,
    StepResult,
    TTModelAdapter,
)

EOS_ID = 2
MODEL_ID = "NemoChonk-Nano-95B-A7B-Preview"
BATCH_BUCKETS = (2, 4, 8)  # rows of a batched step
DEFAULT_BFP8_CLASSES = frozenset({
    "lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn",
    "dsa_proj", "latent_proj", "gdp_wo", "router_gate", "mtp_head",
})
DEFAULT_Q4_WEIGHTS_CANDIDATES = (
    "/opt/q4_nonexpert_bfp8.pt",
    "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt",
)


@dataclass
class _SlotDecodeState:
    gen: Optional[torch.Generator] = None
    cur_k: int = 1
    adaptive_k: bool = True
    ema_acc: float = 0.72
    mtp_h_primed: bool = False
    sampling: SamplingConfig = SamplingConfig()
    supported_verify_k: Tuple[int, ...] = (1,)
    mtp_ready: bool = True  # whether the draft head knows the whole prompt
    mtp_rows: bool = False  # whether the single-user draft head has a row for every token of the prompt
    drafter: SuffixLookupDrafter = field(default_factory=SuffixLookupDrafter)
    draft_stats: DraftStats = field(default_factory=DraftStats)


class _SoloPart(NamedTuple):
    """How far a lone user's prompt has come."""

    end: int  # tokens in the states of the lone runner
    tokens: int  # of the whole prompt
    blocks: Tuple[int, ...]
    draft_rows: bool  # whether the draft head has a row for each token so far


def _detect_loaded_ttnn_pin() -> Tuple[str, str]:
    """Derive (ttnn_version, tt_metal_pin) strictly from the imported ttnn module (never env vars)."""
    ver = getattr(ttnn, "__version__", None)
    if not ver:
        try:
            import importlib.metadata as _imd
            ver = _imd.version("ttnn")
        except Exception:
            ver = "unknown"
    ver_s = str(ver)
    if "0.73" in ver_s:
        pin = "pinned"
    elif any(k in ver_s for k in ("0.85", "0.86", "0.87")):
        pin = "cand"
    else:
        # Wheel-built v0.86+ containers report importlib metadata "0.1.dev1" with
        # bundled headers under site-packages/ttnn/tt_metal/hw/inc/api/compute/
        # and removed copy_tile_to_dst_init_short from tile_move_copy.h.
        ttnn_file = getattr(ttnn, "__file__", None)
        is_v86_wheel = False
        if ttnn_file:
            hdr = Path(ttnn_file).resolve().parent / "tt_metal/hw/inc/api/compute/tile_move_copy.h"
            if hdr.is_file():
                try:
                    is_v86_wheel = "copy_tile_to_dst_init_short" not in hdr.read_text(errors="ignore")
                except Exception:
                    is_v86_wheel = False
        pin = "cand" if is_v86_wheel else f"other:{ver_s}"
    return ver_s, pin


def _first_token(logits: torch.Tensor, sampling: SamplingConfig, end: int) -> Tuple[int, Dict[str, int]]:
    """The token after a prompt of `end` tokens. With logits [2, V], whose second row belongs to the token before the last
    one, also `before`: what the model gives in place of the last one."""
    if sampling.temperature > 0.0:
        draw = lambda row, tokens: _sampling.draw_token(("dense", row.float()), sampling, abs_pos=tokens - 1)
    else:
        draw = lambda row, tokens: int(row.argmax())
    if logits.dim() == 1:
        return draw(logits, end), {}
    return draw(logits[0], end), {"before": draw(logits[1], end - 1)}


class NemoChonkAdapter(TTModelAdapter):
    """Wraps our verified NemoChonk runtime behind TTModelAdapter (single source of truth)."""

    takes_guesses = True
    _lanes: Optional[LaneAssigner] = None  # None: a slot's row in a batched step is its slot number
    _solo_h: Optional[torch.Tensor] = None  # hidden state of a lone user who was moved into the batch

    def __init__(
        self,
        model_dir: Path | str,
        stock_cache: str,
        k1_cache: str,
        max_seq_len: int = 32768,
        device_group: Optional[DeviceGroup] = None,
        lock_mode: str = "self",
        bfp8_classes: Optional[set[str]] = None,
        rep_shared_bfp8: bool = False,
        q4_weights_path: Optional[str] = None,
        warmup: bool = True,
        max_slots: int = 1,
        precision: Optional[str] = None,
        kv_pool_blocks: Optional[int] = None,
        enable_lookup_draft: Optional[bool] = None,
        moe_device_topk: Optional[bool] = None,
        tt_metal_pin: Optional[str] = None,  # the one asked for; the server compares it with the loaded one
    ) -> None:
        check_server_expert_flags()
        eff_prec = (precision or os.environ.get("NEMOCHONK_PRECISION", "bfp8")).strip().lower()
        if eff_prec not in ("bfp8", "release"):
            raise ValueError(f"Unsupported NemoChonk precision {eff_prec!r}; expected 'bfp8' or 'release'")

        if enable_lookup_draft is None:
            env_lk = os.environ.get("NEMOCHONK_LOOKUP_DRAFT", "1").strip().lower()
            enable_lookup_draft = env_lk not in ("0", "false", "no", "off")
        env_mtp_pol = os.environ.get("NEMOCHONK_MTP_POLICY", "fixed_k1").strip().lower()
        adaptive_mtp = env_mtp_pol == "adaptive"
        self._draft_policy = DraftDepthPolicy(
            default_mtp_k=(3 if adaptive_mtp else 1),
            max_lookup_k=3,
            min_lookup_match=4,
            min_lookup_match_long=4,
            mtp_k1_cap_pos=16384,
            mtp_disable_pos=32768,
            enable_lookup=bool(enable_lookup_draft),
            adaptive_mtp=adaptive_mtp,
        )
        self._lookup_only_policy = copy.copy(self._draft_policy)
        self._lookup_only_policy.default_mtp_k, self._lookup_only_policy.adaptive_mtp = 0, False
        self.l1_scores: Dict[str, int] = {"rows": 0}  # see `_place_scores`

        if bfp8_classes is None:
            env_bfp8 = os.environ.get("NEMOCHONK_BFP8_CLASSES", "").strip()
            if env_bfp8:
                bfp8_classes = {c.strip() for c in env_bfp8.split(",") if c.strip()}
            elif eff_prec == "bfp8":
                bfp8_classes = set(DEFAULT_BFP8_CLASSES)
        if q4_weights_path is None:
            env_q4 = os.environ.get("NEMOCHONK_Q4_WEIGHTS", "").strip()
            if env_q4:
                q4_weights_path = env_q4
            elif eff_prec == "bfp8":
                for cand in DEFAULT_Q4_WEIGHTS_CANDIDATES:
                    if Path(cand).is_file():
                        q4_weights_path = cand
                        break
        if max_slots == 1:
            env_slots = os.environ.get("NEMOCHONK_MAX_SLOTS", "").strip()
            if env_slots.isdigit() and int(env_slots) > 1:
                max_slots = int(env_slots)
        if not 1 <= max_slots <= BATCH_BUCKETS[-1]:
            raise ValueError(f"{max_slots} slots (--max-num-seqs): this model serves 1 to {BATCH_BUCKETS[-1]} users at once")

        self._default_mtp_policy = os.environ.get("NEMOCHONK_MTP_POLICY", "fixed_k1").strip().lower()
        self._weight_override_sha256: Optional[str] = None
        if q4_weights_path is not None and Path(q4_weights_path).is_file():
            h_sha = hashlib.sha256()
            with open(q4_weights_path, "rb") as fq:
                for chunk in iter(lambda: fq.read(1 << 20), b""):
                    h_sha.update(chunk)
            self._weight_override_sha256 = h_sha.hexdigest()
        self._loaded_bfp8_classes = sorted(bfp8_classes) if bfp8_classes else []
        self._loaded_precision = "bfp8" if (self._loaded_bfp8_classes or self._weight_override_sha256) else "release"
        self._loaded_ttnn_version, self._loaded_tt_metal_pin = _detect_loaded_ttnn_pin()
        self.precision = self._loaded_precision

        self.model_dir = Path(model_dir)
        self.stock_cache = stock_cache
        self.k1_cache = k1_cache
        self.max_seq_len = int(max_seq_len)
        self.max_slots = int(max_slots)
        self._kv_pool_blocks_cap: Optional[int] = int(kv_pool_blocks) if kv_pool_blocks is not None else None
        self.kv_pool_blocks: Optional[int] = None
        self.kv_pool_sizing_info: Dict[str, Any] = {}
        self.device_group = device_group or DeviceGroup.p300x2()
        self._lock_mgr = ChipLockManager(self.device_group.chip_ids, lock_mode=lock_mode)  # type: ignore[arg-type]
        self._lock_mgr.acquire()

        t0 = time.perf_counter()
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        trace_mb = 256 if self.max_slots > 1 else 128
        self.sess = DeviceSession(trace_region_size=trace_mb * 1024 * 1024, deadline_s=None)
        self.sess.__enter__()
        signal.signal(signal.SIGTERM, prev_sigterm)

        md = self.sess.mesh_device
        self.model = NemoChonkModelTT(
            md,
            self.model_dir,
            cache_dir=self.stock_cache,
            max_seq_len=self.max_seq_len,
            session=self.sess,
            use_k1=True,
            k1_cache_dir=self.k1_cache,
            bfp8_classes=bfp8_classes,
            rep_shared_bfp8=rep_shared_bfp8,
            q4_weights_path=q4_weights_path,
            moe_device_topk=moe_device_topk,
        )
        self.model.sparse_prefill_workspace()  # before the KV pool takes the free memory and before any trace
        self._batched: Optional[NemoChonkBatchedRunner] = None
        self._slot_prefill_states: Dict[int, dict] = {}
        self._solo_active: bool = False
        self._pf_gdp_pool: Dict[int, object] = {}
        self._pf_z0_S = None
        self._pf_z0_cp = None
        if self.max_slots > 1:
            self.runner = None
            self.mtp = None
            slot_ctx = self.max_seq_len
            # Pre-allocate ONE reusable GDP prefill state pool (8.4 MB/chip) so concurrent prefill
            # never allocates/deallocates 32 GDPStateTTs per request!
            rep_m = ttnn.ReplicateTensorToMesh(md)
            self._pf_z0_S = ttnn.from_torch(torch.zeros((1, 6, 128, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep_m)
            self._pf_z0_cp = ttnn.from_torch(torch.zeros((1, 6, 96, 32), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep_m)
            for blk in self.model.blocks:
                if blk.mixer_type == "M":
                    self._pf_gdp_pool[blk.mixer_idx] = self.model.mixers[blk.mixer_idx].init_state(include_legacy_conv=False)
            # Allocate MTPHeadTT BEFORE measuring live free DRAM so its 262K KV is already accounted for
            self.mtp = MTPHeadTT(
                md,
                self.model.store,
                self.model.params,
                self.model.cfgs,
                self.model.emb_w,
                self.model.lm_head_w,
                self.model.pc_lm_head,
                max_seq_len=slot_ctx,
                k1_cache_dir=self.k1_cache,
                use_bfp8=bool(bfp8_classes and "mtp_head" in bfp8_classes),
            )
            # Live startup DRAM sizing: NemoChonkBatchedRunner allocates lc1_bufs + GDP pools first,
            # then reads GetMemoryView(DRAM) and sizes the shared DSA KV pool from true layer dims
            # (655,360 B/block: K=256 + V=256 + idx_K=128 BF16 x 64 x 8 layers).
            mem_plan = self.plan_memory(self.device_group, self.max_slots, slot_ctx)
            buckets = tuple(b for b in BATCH_BUCKETS if b < 2 * self.max_slots)  # up to the first that has room for all
            # A step with drafts has two rows per user, so it needs the step for four, and it picks from min_p candidates.
            batched_mtp = env_flag("TTMX_BATCHED_MTP") and 4 in buckets and env_flag("TTMX_BATCHED_MINP", default=True)
            self._batched = NemoChonkBatchedRunner(
                self.model,
                self.sess,
                max_slots=self.max_slots,
                slot_ctx_len=slot_ctx,
                batch_buckets=buckets,
                pool_blocks=self._kv_pool_blocks_cap,
                auto_size_reserve_bytes=self._prefill_reserve_bytes(),
                bytes_per_block=mem_plan.kv_bytes_per_block_per_chip + (draft_bytes_per_block(self.mtp) if batched_mtp else 0),
                defer_trace_capture=True,
                mtp=self.mtp if batched_mtp else None,
                min_arena_bytes=0 if not env_flag("TTMX_TRACED_PREFILL") else max(
                    TracedPrefill.ARENA_BYTES, GroupPrefill.ARENA_BYTES if env_flag("TTMX_GROUP_PREFILL") else 0),
            )
            if env_flag("TTMX_PACK_LANES"):
                self._lanes = LaneAssigner(buckets)
            self.kv_pool_blocks = int(self._batched.usable_pool_blocks)
            self.kv_pool_sizing_info = dict(self._batched.kv_pool_sizing_info)
            # B7-2: Share slot 0's DSA KV pool with NemoChonkSpecRunner (0 extra KV!)
            # so a lone client on an 8-slot server runs the exact same adaptive-MTP path as 1-slot!
            self.runner = NemoChonkSpecRunner(
                self.model,
                self.mtp,
                self.sess,
                max_seq_len=slot_ctx,
                verify_widths=(2, 4),
                external_dsa_states=self._batched.dsa_states[0],
                defer_trace_capture=True,
            )
            if slot_ctx > CHUNKS.half_block:
                self._prefix_io = PrefixIO(
                    self.runner, (self._batched.mtp_k_pool, self._batched.mtp_v_pool) if batched_mtp else None)
            if warmup:
                # Set block_table BEFORE prefill warmup so pooled copy_tiles_to_paged_kv
                # (head_dim=256 and head_dim=128) warms before persistent batched traces go live!
                self.runner.set_block_table(list(range(1, min(135, self._batched._blocks_per_slot + 1))))
                self._warm_prefill()
            if warmup and env_flag("TTMX_TRACED_PREFILL"):
                self._traced_prefill = TracedPrefill(self.runner)
                if env_flag("TTMX_GROUP_PREFILL"):
                    self._group_prefill = GroupPrefill(self.runner, [p for p in PLACES if p <= self.max_slots])
            self._place_scores()
            self.sess.compile_for_capture(self._run_all_graphs)
            if warmup:
                # Warm solo block-1 direct-offset short traces + sparse long trace BEFORE persistent batched traces go live!
                self.runner.set_block_table(list(range(1, min(135, self._batched._blocks_per_slot + 1))))
                self.runner.reset_states()
                for need_s, c_end, cap_s, vw in (
                    (True, 0, False, None),
                    (True, 0, True, (2, 4)),
                    (False, 8192, False, None),
                ):
                    self.runner.recapture_traces(
                        preserve_state=True,
                        need_short=need_s,
                        cur_end=c_end,
                        capture_spec=cap_s,
                        verify_widths_override=vw,
                    )
                    self.sess.release_all_traces()
                self.runner.reset_states()
            # Capture the batched traces of every tier and the solo traces up to 2,048 tokens once, into one shared
            # DRAM arena, after all warmups. Requests beyond that capture their solo traces on demand.
            self.runner.set_block_table(range(1, min(33, self._batched._blocks_per_slot + 1)))
            solo_traces = self.runner.persistent_traces()
            if self._traced_prefill is not None:
                solo_traces = [*solo_traces, *self._traced_prefill.traces()]
            if self._group_prefill is not None:
                solo_traces = [*solo_traces, *self._group_prefill.traces()]
            if self._batched.capture_persistent_traces(solo_traces):
                self.runner.persistent = frozenset(name for name, _ in solo_traces)
                for traced in (self._traced_prefill, self._group_prefill):
                    if traced is not None:
                        traced.live = True
            self.runner.reset_states()
            self._slot_state: Dict[int, _SlotDecodeState] = {s: _SlotDecodeState() for s in range(self.max_slots)}
            if warmup:
                self.kv_pool_sizing_info.update(self._check_prefill_memory())
                self._check_l1()
        else:
            self.mtp = MTPHeadTT(
                md,
                self.model.store,
                self.model.params,
                self.model.cfgs,
                self.model.emb_w,
                self.model.lm_head_w,
                self.model.pc_lm_head,
                max_seq_len=self.max_seq_len,
                k1_cache_dir=self.k1_cache,
                use_bfp8=bool(bfp8_classes and "mtp_head" in bfp8_classes),
            )
            self.runner = NemoChonkSpecRunner(
                self.model,
                self.mtp,
                self.sess,
                max_seq_len=self.max_seq_len,
                verify_widths=(2, 4),
                defer_trace_capture=bool(warmup),
            )
            if warmup and self.max_seq_len > CHUNKS.half_block:
                self._prefix_io = PrefixIO(self.runner)
            self._slot_state = {0: _SlotDecodeState()}
        self._closed = False
        self._yield_live_tensors: Optional[Sequence[Tuple[str, Any]]] = None
        self._yield_shape_key: Optional[Any] = None
        self._slot_extra_live: Dict[int, List[Tuple[str, Any]]] = {}
        self.last_step_traced: bool = False
        self.last_recapture_ms: float = 0.0

        if warmup and self._batched is None:
            self._warm_prefill()
            if env_flag("TTMX_TRACED_PREFILL"):
                self._traced_prefill = TracedPrefill(self.runner)
            self._place_scores()
            self.sess.compile_for_capture(self._run_all_graphs)
            if self._traced_prefill is not None:
                self._capture_traced_prefill()
            # Capture short-prompt traces (verify_m2_short + verify_m4_short) at end of warmup
            # so the first real request does not pay the one-time +31..45 ms first short capture.
            self.runner.reset_states()
            self.runner.recapture_traces(
                preserve_state=False,
                need_short=True,
                cur_end=0,
                capture_spec=True,
                verify_widths_override=(2, 4),
            )
            self.runner.reset_states()
            self._check_l1()

        self.startup_s = round(time.perf_counter() - t0, 2)

    # MiB of DRAM per chip. Found with tt-metal's allocator on a mock device with all 40 blocks: the least that must be free
    # after the start for eight prompts in prefill at once, each with its state on the device and one at a depth of 254K.
    PREFILL_NEEDS_MIB = {"fast": 720, "plain": 1040}
    PREFILL_MARGIN_MIB = 120  # programs that requests compile (at most 32, see the trace arena), and other fragmentation
    # What the server allocates after the KV pool: the runner of a lone user, buffers that prefill keeps, sealed holes
    # (280 on the mock device, 47 more on cards), and the binaries of about 3,000 programs (63).
    START_NEEDS_MIB = 400

    @classmethod
    def _prefill_needs_mib(cls) -> int:
        return cls.PREFILL_NEEDS_MIB["fast" if fast_prefill_enabled() else "plain"]

    @classmethod
    def _prefill_reserve_bytes(cls) -> int:
        """DRAM per chip that the KV pool leaves free, with a trace arena of 32 MiB."""
        return (cls._prefill_needs_mib() + cls.PREFILL_MARGIN_MIB + cls.START_NEEDS_MIB + 32) * 1024 ** 2

    def _check_prefill_memory(self) -> Dict[str, int]:
        """Fail at the start, not at the first long prompt next to others, if the free DRAM is too small."""
        free, need = get_free_dram_bytes(self.model.md) // 1024 ** 2, self._prefill_needs_mib() + 32
        if free < need:
            raise RuntimeError(
                f"{free} MiB of DRAM per chip are free after the start, but prompts in prefill can need {need} MiB. "
                f"The KV pool has {self.kv_pool_blocks} blocks of 640 KiB: use a smaller --kv-pool-blocks"
            )
        return {"free_after_start_mib_per_chip": free, "prefill_needs_mib_per_chip": need}

    def _free_l1(self) -> Tuple[int, int]:
        """(bytes per core that are free in one piece, cores that hold L1 buffers)."""
        view = ttnn.device.get_memory_view(self.model.md, ttnn.BufferType.L1)
        return int(view.largest_contiguous_bytes_free_per_bank), int(view.num_banks)

    def _place_scores(self) -> None:
        """Decide which tiers above 2,048 tokens keep their scores in L1. Call it when everything that stays in L1 exists,
        before a graph is compiled or captured: a trace replays the choice, so no step makes it again."""
        r = self.runner
        pool = r.states[r.dsa_ids[0]].idx_k_cache_paged
        rows = int(pool.shape[0]) * int(pool.shape[2])
        tiers = {rows, *r._sparse_buckets, *r._verify_sparse_buckets, r._verify_max_len, *(self._batched.kv_tiers if self._batched is not None else ())}
        tiers = {min(t, rows) for t in tiers if t > 2048} if r.use_lc1_sparse and env_flag("TTMX_L1_SCORES", default=True) else set()
        free, banks = self._free_l1()
        limit = l1_score_rows(free, banks, tiers)
        for mi in r.dsa_ids:
            self.model.mixers[mi].l1_score_rows = limit
        self.l1_scores = {"rows": limit, "largest_tier": rows, "free_bytes_per_core": free, "needed_bytes_per_core": l1_score_bytes(limit, banks) if limit else 0}
        print(f"[NemoChonkAdapter] scores in L1: {self.l1_scores}", flush=True)

    def _check_l1(self) -> None:
        """Fail at the start if something came to L1 after `_place_scores` that the scores have no room for."""
        free, need = self._free_l1()[0], self.l1_scores["needed_bytes_per_core"] + L1_SCORE_MARGIN // 2
        if self.l1_scores["rows"] and free < need:
            raise RuntimeError(f"{free} bytes of L1 per core are free after the start, but scoring needs {need}. TTMX_L1_SCORES=0 scores in DRAM")

    def _run_all_graphs(self) -> None:
        """Run the graph of every trace this server can capture, now or on demand, then clear what they wrote."""
        if self._batched is not None:
            self._batched.run_all_graphs()
            for slot in range(self.max_slots):
                self._batched.zero_slot(slot)
        self.runner._write_dummy_inputs()
        self.runner.run_all_graphs()
        if self._traced_prefill is not None:
            self._traced_prefill.run_graphs()
        if self._group_prefill is not None:
            self._group_prefill.run_graphs(self._batched.load_slot_from_group)
            self._batched.zero_slot(0)
        if self._prefix_io is not None:
            self._prefix_io.warm_up()
        self.runner.reset_states()

    def _capture_traced_prefill(self) -> None:
        """In a server with one slot: capture the prefill traces for its whole life, with an arena of their own."""
        self._own_arena = TraceScratchArena(self.model.md, arena_shape=(1, 1, TracedPrefill.ARENA_BYTES // 8192, 4096))

        def capture(name: str, graph: Callable[[], None]) -> None:
            with self.sess.capture_trace(name):
                graph()

        traces = self._traced_prefill.traces()
        self._own_arena.capture_batch_into_shared_arena(
            [(n, functools.partial(capture, n, g), functools.partial(self.sess.release_trace, n)) for n, g in traces],
            rep_mapper=self.runner.rep)
        self.runner.persistent = frozenset(n for n, _ in traces)
        self._traced_prefill.live = True

    # (tokens, with logits and draft rows). Every size of a last chunk, full and padded. 4,095 and 8,191 end with two chunks of
    # 2,048, the second one padded. A last chunk below 32 tokens takes its history from the chunk before, too.
    WARM_PROMPTS = ((2048, True), (1024, True), (512, True), (256, True), (600, True), (300, True), (200, True), (64, True), (63, True), (32, True),
                    (20, True), (4095, False), (8191, False), (8292, True))

    def _warm_prefill(self) -> None:
        """Compile every program that a prompt can need (test_no_new_programs_mock.py), before any trace is captured."""
        longest = self.runner.max_seq_len - 1  # a short context has shorter prompts, whose last chunks are padded to the same sizes
        prompts = list(dict.fromkeys((min(tokens, longest), draft_rows, None) for tokens, draft_rows in self.WARM_PROMPTS))
        usual = self.runner._last_block_table
        if usual is not None:  # a shared pool can give a prompt scattered blocks
            prompts += [(200, True, (1, 3, 2, 4)), (600, False, (1, 3, 2, *range(4, 11)))]  # copied by few cores, and by all
        for tokens, draft_rows, blocks in prompts:
            if tokens <= longest:
                if usual is not None:
                    self.runner.set_block_table(blocks or usual)
                self.runner.reset_states()
                self.runner.prefill_chunked_suffix(
                    [1] * tokens,
                    mtp_next_tokens=[1] * (tokens - 1) if draft_rows else None,
                    return_last_h_norm=draft_rows,
                    compute_logits=draft_rows,
                    aligned_wy_split=True,
                    pad_to_prepared_ladder=True,
                    skip_recapture=True,
                )
        if usual is not None:
            self.runner.set_block_table(usual)
        self._warm_sparse_chunk_sizes()

    def _warm_sparse_chunk_sizes(self) -> None:
        """Compile sparse prefill for the chunk sizes that the other warmups reach only below 2,048 tokens."""
        def prompt(*chunks: int) -> None:  # one prompt, a chunk per call
            self.runner.reset_states()
            for size in chunks:
                self.runner.prefill_chunked_suffix(
                    [1] * size, aligned_wy_split=True, pad_to_prepared_ladder=True, skip_recapture=True,
                )

        longest, half = self.runner.max_seq_len - 1, CHUNKS.half_block
        if longest >= max(tokens for tokens, _ in self.WARM_PROMPTS):  # they have the other sizes
            prompt(4096, 1024, 512, 256, 64)
            return
        if longest >= CHUNKS.block:
            prompt(CHUNKS.block)
        for size in CHUNKS.sizes[1:]:
            if longest - half > size // 2:  # else no prompt has a last chunk of this size
                prompt(half, min(size, longest - half))

    def loaded_runtime_info(self) -> Dict[str, Any]:
        """Return actual LOADED runtime configuration (never CLI flags or env vars)."""
        actual_slots = self._batched.max_slots if self._batched is not None else 1
        from ttmx.kernels.grouped_experts import _MOE_META_LIB
        info: Dict[str, Any] = {
            "precision": self._loaded_precision,
            "bfp8_classes": list(self._loaded_bfp8_classes),
            "weight_override_sha256": self._weight_override_sha256,
            "total_slots": int(actual_slots),
            "max_ctx": int(self.max_seq_len),
            "ttnn_version": self._loaded_ttnn_version,
            "tt_metal_pin": self._loaded_tt_metal_pin,
            "flags": {  # shown by /health
                "fast_prefill": fast_prefill_enabled(),
                "moe_device_topk": self.model.moe_device_topk,
                "moe_meta_backend": moe_meta_backend(),
                "fused_wide_prefill": fused_wide_prefill_mode(),
                "fused_gdp_prefill": env_flag("TTMX_FUSED_GDP_PREFILL"),
                "expert_batch": expert_batch(),
                "expert_rows": expert_rows(),
                "group_prefill": bool(self._group_prefill is not None and self._group_prefill.live),
                "traced_prefill": bool(self._traced_prefill is not None and self._traced_prefill.live),
                "fused_ffn_act": env_flag("TTMX_FUSED_FFN_ACT"),
                "row_pool": env_flag("TTMX_ROW_POOL"),
                "l1_scores": self.l1_scores["rows"] > 0,
                "lone_fused_append": bool(self.runner is not None and self.runner.use_fused_append),
                "coupled_drafts": bool(self.runner is not None and self.runner.coupled_drafts),
                "draft_window": bool(self.runner is not None and self.runner._mtp_window),
                "pack_lanes": self._lanes is not None,
                "batched_minp": bool(self._batched is not None and self._batched.use_minp),
                "scan_tiers": bool(self._batched is not None and len(self._batched.kv_tiers) > 2),
                "batched_mtp": bool(self._batched is not None and self._batched.drafts is not None),
                "fused_kv_append": bool(self._batched is not None and self._batched.use_fused_append),
            },
            "l1_scores": dict(self.l1_scores),
            "prog_cache_guard": self.sess.prog_cache_guard_stats(),
            "moe_meta_fast_loaded": (_MOE_META_LIB is not None),
        }
        if self._batched is not None and getattr(self._batched, "kv_pool_sizing_info", None):
            info["kv_pool_sizing"] = dict(self.kv_pool_sizing_info)
            info["batched_steps_by_tier"] = {str(k): self._batched.steps_by_tier[k] for k in self._batched.kv_tiers}
        if self._batched is not None and getattr(self._batched, "_trace_arena", None) is not None:
            info["trace_arena"] = self._batched._trace_arena.stats()
            info["trace_arena"]["trace_region_mib_per_chip"] = self._batched.trace_region_mib_per_chip
        return info

    def describe(self) -> ModelInfo:
        return ModelInfo(
            model_id=MODEL_ID,
            vocab_size=262144,
            eos_token_ids=(EOS_ID,),
            max_ctx=self.max_seq_len,
            kv_block_size=64,
            n_kv_layers=8,
            chunks=CHUNKS,
            prefill_tokens_per_s=PREFILL_TOKENS_PER_S,
            has_mtp=True,
            max_draft_k=3,
            has_vision=False,
            dram_weights_bytes=int(99.6 * (1024**3)),
        )

    def plan_memory(self, device_group: DeviceGroup, max_seqs: int, max_ctx: int) -> MemoryPlan:
        n = device_group.n_chips
        weights_per_chip = int(99.6 * (1024**3)) // n
        state_per_slot = int(49.5 * (1024**2))
        # Derive exact KV bytes/block directly from loaded DSA layers when available
        # (8 layers x 64 tok x (K=256 + V=256 + idx_K=128) x 2 B BF16 = 655,360 B/block).
        if getattr(self, "model", None) is not None:
            dsa_mixers = [self.model.mixers[b.mixer_idx] for b in self.model.blocks if b.mixer_type != "M"]
            kv_per_block = sum(64 * (2 * int(mx.head_dim) + int(mx.idx_head_dim)) * 2 for mx in dsa_mixers)
        else:
            kv_per_block = 8 * 64 * (256 + 256 + 128) * 2  # 655,360 B/block
        trace_bytes = 512 * (1024**2)
        num_blocks = max(64, (max_ctx + 63) // 64 + max_seqs)
        used = weights_per_chip + max_seqs * state_per_slot + num_blocks * kv_per_block + trace_bytes
        margin = device_group.geometry.dram_bytes_allocatable - used
        if margin < 0:
            raise RuntimeError(f"NemoChonk MemoryPlan exceeds chip DRAM by {-margin / (1024**3):.2f} GiB")
        return MemoryPlan(
            n_chips=n,
            weights_bytes_per_chip=weights_per_chip,
            state_bytes_per_slot_per_chip=state_per_slot,
            kv_bytes_per_block_per_chip=kv_per_block,
            trace_region_bytes=trace_bytes,
            max_slots=max_seqs,
            num_kv_blocks=num_blocks,
            free_margin_bytes_per_chip=margin,
        )

    def _zero_pf_gdp_pool(self) -> None:
        for mi, st in self._pf_gdp_pool.items():
            st.pos = 0
            ttnn.copy(self._pf_z0_S, st.S)
            if st.conv_packed is not None:
                ttnn.copy(self._pf_z0_cp, st.conv_packed)
            if getattr(st, "conv_tail3_rm", None) is not None:
                if not getattr(st, "_tail3_borrowed", False):
                    st.conv_tail3_rm.deallocate(True)
                st.conv_tail3_rm = None
                st._tail3_borrowed = False

    def _new_prefill_states(self, slot: int, block_table: Sequence[int]) -> Dict[int, object]:
        """Empty states for a prompt of a batch, until its last chunk. The first such prompt gets those that always exist, the
        others new ones: DRAM for eight prompts at once is kept free from the start (PREFILL_NEEDS_MIB)."""
        in_use = {id(st) for states in self._slot_prefill_states.values() for st in states.values()}
        reuse_pool = bool(self._pf_gdp_pool) and not any(id(st) in in_use for st in self._pf_gdp_pool.values())
        if reuse_pool:
            self._zero_pf_gdp_pool()
        live_traces = self.supports_traced_yield and bool(self._batched._trace_names)
        states: Dict[int, object] = {}
        extra_live: List[Tuple[str, Any]] = []
        for blk in self.model.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type != "M":  # the KV rows go to the user's blocks of the pool at once
                states[mi] = self._batched.dsa_states[slot][mi]
                states[mi].block_table = tuple(int(x) for x in block_table) if block_table else None
            elif reuse_pool:
                states[mi] = self._pf_gdp_pool[mi]
            else:
                with (corruptible_allocation_scope(self.model.md, ttnn) if live_traces else contextlib.nullcontext()):
                    states[mi] = self.model.mixers[mi].init_state(include_legacy_conv=False)
                extra_live += [(f"non_pool_gdp[{mi}].S", states[mi].S), (f"non_pool_gdp[{mi}].conv_packed", states[mi].conv_packed)]
        self._slot_prefill_states[slot] = states
        if extra_live:
            self._slot_extra_live[slot] = extra_live
        return states

    def _free_gdp_only_states(self, st_pf: Dict[int, object]) -> None:
        for blk in self.model.blocks:
            if blk.mixer_type == "M":
                st = st_pf.get(blk.mixer_idx)
                if st is None:
                    continue
                if getattr(st, "conv_tail3_rm", None) is not None:
                    if not getattr(st, "_tail3_borrowed", False):
                        st.conv_tail3_rm.deallocate(True)
                    st.conv_tail3_rm = None
                    st._tail3_borrowed = False
                if st is not self._pf_gdp_pool.get(blk.mixer_idx):
                    st.deallocate()

    def _conv_histories(self, except_slot: Optional[int] = None) -> List[Tuple[str, Any]]:
        """The conv histories that prompts between two of their chunks hold on the device, for the arena checks."""
        return [
            (f"slot{slot}.states[{mi}].conv_tail3_rm", st.conv_tail3_rm)
            for slot, states in self._slot_prefill_states.items() if slot != except_slot
            for mi, st in states.items()
            if getattr(st, "conv_tail3_rm", None) is not None and not getattr(st, "_tail3_borrowed", False)
        ]

    def _release_solo_traces_only(self) -> None:
        """Release the solo traces captured on demand; persistent batched and solo traces and their arena stay."""
        keep = set(self._batched.live_trace_names()) if self._batched is not None else set()
        if self.runner is not None:
            keep |= self.runner.persistent
        for name in list(self.sess._captured_traces.keys()):
            if name not in keep:
                self.sess.release_trace(name)

    def _release_dangling_solo_traces(self) -> None:
        """Ensure no solo spec_runner trace (decode_m1 / verify_m*) remains live when entering batched mode."""
        self._release_solo_traces_only()

    @property
    def supports_solo_spec(self) -> bool:
        return self.runner is not None

    @property
    def supports_traced_yield(self) -> bool:
        return self._batched is not None and getattr(self._batched, "_trace_arena", None) is not None

    @property
    def batches_draft(self) -> bool:
        """Whether batched steps can write a drafted token's KV row after the current one."""
        return self._batched is not None and self._batched.drafts is not None

    _solo_part: Optional[_SoloPart] = None  # of a lone user's prompt that is not complete yet

    def is_solo_spec_active(self) -> bool:
        return self._solo_active

    def demote_solo_spec_to_batched(self) -> None:
        """Hand off an active lone request on slot 0 from NemoChonkSpecRunner to NemoChonkBatchedRunner (~0.4 ms).

        In the middle of its prompt, it goes on like any other prompt of a batch, with states of its own: short prompts that
        prefill from traces use those of the lone runner."""
        if not self._solo_active or self._batched is None or self.runner is None:
            return
        self._release_solo_traces_only()
        self.runner.drop_deferred_traces()
        part, self._solo_part = self._solo_part, None
        if part is not None:
            states = self._new_prefill_states(0, part.blocks)
            for mi in self.runner.gdp_ids:
                src, dst = self.runner.states[mi], states[mi]
                ttnn.copy(src.S, dst.S)
                ttnn.copy(src.conv_packed, dst.conv_packed)
                dst.conv_tail3_rm, dst._tail3_borrowed = src.conv_tail3_rm, getattr(src, "_tail3_borrowed", False)
                src.conv_tail3_rm, src._tail3_borrowed, dst.pos = None, False, src.pos
            drafts = self._batched.drafts
            if drafts is not None and part.draft_rows and part.tokens < self._draft_policy.mtp_disable_pos:
                drafts.take_over(part.blocks, part.end + 1)
                drafts.follow(0)
            self._solo_active = False
            return
        self._batched.load_slot_from_states(0, self.runner.states, copy_dsa=False)
        st = self._slot_state.get(0)
        if self._batched.drafts is not None and st is not None and st.mtp_rows:
            h = self.runner.mtp_h_in if st.mtp_h_primed else self.runner.h_norm_m1
            self._solo_h = ttnn.to_torch(ttnn.get_device_tensors(h)[0])[0, 0, 0].float()
        self._solo_active = False

    def prepare_blocks(self, block_ids: Sequence[int]) -> None:
        """Allocation-free on-device zeroing of newly allocated physical KV blocks (safe under live traces)."""
        if self._batched is not None and block_ids:
            self._batched.prepare_blocks(block_ids)

    def prepare_blocks_slice(self, pending_blocks: List[int], max_blocks: int = 128) -> int:
        """Wipe up to `max_blocks` from `pending_blocks` in-place (bounded latency under live traces)."""
        if self._batched is not None and pending_blocks:
            return self._batched.prepare_blocks_slice(pending_blocks, max_blocks=max_blocks)
        return 0

    def reset_slot(self, slot: int) -> None:
        if self._batched is not None:
            st_pf = self._slot_prefill_states.pop(slot, None)
            if st_pf is not None:  # cancelled in the middle of its prompt
                self._free_gdp_only_states(st_pf)
            self._slot_extra_live.pop(slot, None)
            if slot == 0:
                self._solo_h = None
            if slot == 0 and self._solo_active and self.runner is not None:
                self.runner.reset_states()
                self._solo_active, self._solo_part = False, None
                self._slot_state[slot] = _SlotDecodeState()
                return
            self._batched.zero_slot(slot)
            self._slot_state[slot] = _SlotDecodeState()
            return
        if slot != 0:
            raise NotImplementedError("Single-slot NemoChonkAdapter supports slot 0 only; pass max_slots>1 for batched")
        self.runner.reset_states()
        self._slot_state[slot] = _SlotDecodeState()

    _traced_prefill: Optional[TracedPrefill] = None  # with TTMX_TRACED_PREFILL
    _group_prefill: Optional[GroupPrefill] = None  # with TTMX_GROUP_PREFILL
    _own_arena: Optional[TraceScratchArena] = None  # of the traces that stay live in a server with one slot

    def _live_arena(self) -> Optional[TraceScratchArena]:
        """The arena of the traces that stay live while prompts are prefilled."""
        if self._batched is None:
            return self._own_arena
        return self._batched._trace_arena if self._batched._trace_names else None

    def _prefills_from_traces(self, start: int, tokens: int, prompt: int, save_at: Sequence[int]) -> bool:
        """Whether these `tokens` from `start` on are a whole prompt that the traces serve."""
        traced = self._traced_prefill
        return traced is not None and traced.live and start == 0 and tokens == prompt and not save_at and traced.serves(prompt)

    _prefix_io: Optional[PrefixIO] = None  # None: prompts always start from their first token

    @property
    def supports_prefix_cache(self) -> bool:
        return self._prefix_io is not None

    def kv_parts(self, n_blocks: int) -> int:
        return self._prefix_io.kv_parts(n_blocks)

    def read_kv(self, first: int, blocks: Sequence[int], part: int) -> Any:
        return self._prefix_io.read_kv(first, blocks, part)

    def write_kv(self, first: int, blocks: Sequence[int], part: int, data: Any) -> None:
        self._prefix_io.write_kv(first, blocks, part, data)

    def prefill_chunk(
        self, slot: int, token_ids: Sequence[int], start_pos: int, block_table: Sequence[int], sampling: SamplingConfig, **options: Any
    ) -> Tuple[int, Dict[str, Any]]:
        """See `TTModelAdapter` and `_prefill_chunk`. After an error the slot has nothing left on the device."""
        try:
            return self._prefill_chunk(slot, token_ids, start_pos, block_table, sampling, **options)
        except Exception as exc:
            free_frames(exc)
            states = self._slot_prefill_states.pop(slot, None)
            if states is not None:
                self._free_gdp_only_states(states)
            self._slot_extra_live.pop(slot, None)
            if self.runner is not None and (self._batched is None or self._solo_active):
                self.runner.drop_deferred_traces()
                self.runner.reset_states()
                self._solo_part = None
            self._check_after_prefill()  # programs compiled before the error are accounted for as well
            raise

    def _prefill_chunk(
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
        logit_rows = 2 if last_is_guess else 1
        if self._batched is not None and use_solo_spec and slot == 0 and self.runner is not None:
            if not self._solo_active:
                self._release_solo_traces_only()
                self.runner.reset_states()
                self._solo_active = True
            if block_table:
                self.runner.set_block_table(block_table)
        elif self._batched is not None:
            if self._solo_active:
                self.demote_solo_spec_to_batched()
            else:
                self._release_dangling_solo_traces()
            t_pre0 = time.perf_counter()
            toks_chunk = list(token_ids)
            recap_ms = 0.0
            chunked_prefill_ms = 0.0
            full_len = len(full_prompt_ids) if full_prompt_ids is not None else (start_pos + len(toks_chunk))
            if full_len < CHUNKS.one_row_limit:
                # This user is alone in the step, so with lane packing it always takes row 0 of the smallest bucket.
                lane = 0 if self._lanes is not None else slot
                B_pre = select_batch_bucket(max(2, lane + 1), self._batched.batch_buckets)
                recap_ms = self._batched.ensure_trace(B_pre) * 1000.0
                if start_pos == 0:
                    self._batched.zero_slot(slot)
                cur_tok = -1
                bt_rows: List[Tuple[int, ...]] = [() for _ in range(B_pre)]
                bt_rows[lane] = tuple(int(x) for x in block_table)
                for i, tid in enumerate(toks_chunk):
                    pos_i = start_pos + i
                    is_last = is_final and (i == len(toks_chunk) - 1)
                    sids = [-1] * B_pre; sids[lane] = slot
                    t_in = [0] * B_pre; t_in[lane] = tid
                    p_in = [0] * B_pre; p_in[lane] = pos_i
                    rows: List[Optional[SamplingConfig]] = [None] * B_pre
                    if is_last:
                        rows[lane] = sampling
                    out_t, lg_b = self._batched.step_batched(
                        B_pre, sids, t_in, p_in, block_tables=bt_rows, **self._logits_request(rows),
                    )
                    cur_tok = out_t[lane]
                    if is_last:
                        cur_tok = self._pick_token(lane, cur_tok, lg_b, sampling, abs_pos=full_len - 1)
                return cur_tok, {
                    "prefill_path": "batched_traced",
                    "prefill_ms": (time.perf_counter() - t_pre0) * 1000.0,
                    "chunked_prefill_ms": 0.0,
                    "trace_recapture_ms": recap_ms,
                }

            if is_final and prefix_state is None and self._prefills_from_traces(start_pos, len(toks_chunk), full_len, save_at):
                return self._prefill_batched_from_traces(slot, toks_chunk, block_table, sampling, t_pre0, logit_rows)

            keep_live_traces = (
                self.supports_traced_yield
                and bool(self._batched._trace_names)
            )
            if not keep_live_traces:
                self._batched.release_all_traces()
            t_cp0 = time.perf_counter()
            if start_pos == 0 or slot not in self._slot_prefill_states:
                self._slot_prefill_states.pop(slot, None)
                self._slot_extra_live.pop(slot, None)
                self._batched.zero_slot(slot)
                st_new = self._new_prefill_states(slot, block_table)
                if prefix_state is not None:
                    self._prefix_io.resume(st_new, start_pos, prefix_state)
                if self._batched.drafts is not None and sampling.spec_k != 0 and full_len < self._draft_policy.mtp_disable_pos:
                    if prefix_state is None:
                        self._batched.drafts.follow(slot)
                    elif self._prefix_io.has_draft_rows(prefix_state):
                        self._prefix_io.resume_draft_rows(start_pos, prefix_state, block_table)
                        self._batched.drafts.follow(slot)
            st_pf = self._slot_prefill_states[slot]
            if block_table:
                bt_tup = tuple(int(x) for x in block_table)
                for mi in self._batched.dsa_ids:
                    st_pf[mi].block_table = bt_tup
            eff_yield_cb = block_yield_cb
            if keep_live_traces and block_yield_cb is not None:
                extra_all: List[Tuple[str, Any]] = []
                for ex in self._slot_extra_live.values():
                    extra_all.extend(ex)
                extra_all += self._conv_histories(except_slot=slot)
                cur_shape_key = len(toks_chunk)

                def _arena_guarded_yield(live_tensors_named: Sequence[Tuple[str, Any]]) -> None:
                    self._yield_live_tensors = list(live_tensors_named) + extra_all
                    self._yield_shape_key = cur_shape_key
                    try:
                        self._account_for_prefill_programs()
                        block_yield_cb(self._yield_live_tensors)
                    finally:
                        self._yield_live_tensors = None
                        self._yield_shape_key = None

                eff_yield_cb = _arena_guarded_yield
            pf_scope = corruptible_allocation_scope(self.model.md, ttnn) if keep_live_traces else contextlib.nullcontext()
            last_h = None
            draft_kw: Dict[str, Any] = {}
            if self._batched.drafts is not None and self._batched.drafts.follows(slot):
                draft_kw = dict(
                    mtp_head=self._batched.drafts.prefill_sink(block_table), return_last_h_norm=is_final or bool(save_at),
                    mtp_next_tokens=list(full_prompt_ids[start_pos + 1 : start_pos + len(toks_chunk) + 1]))
            try:
                with pf_scope:
                    lg = prefill_chunked(
                        self.model, toks_chunk, st_pf,
                        session=self.sess,
                        sync_final_device_state=is_final,
                        compute_logits=is_final,
                        aligned_wy_split=True,
                        pad_to_prepared_ladder=True,
                        block_yield_cb=eff_yield_cb,
                        block_yield_budget_s=block_yield_budget_s,
                        logit_rows=logit_rows,
                        **draft_kw,
                    )
                    if draft_kw.get("return_last_h_norm"):
                        lg, last_h = lg
            finally:
                self._yield_live_tensors = None
                self._yield_shape_key = None
            chunked_prefill_ms = (time.perf_counter() - t_cp0) * 1000.0
            for cut in save_at:  # the server passes one chunk at a time, so this is its end
                self.runner.snapshot_gdp_on_device(st_pf)
                on_saved(cut, self._prefix_io.state_reads(cut, last_h, block_table))
            cur_tok, before = -1, {}
            if is_final:
                self._batched.load_slot_from_states(slot, st_pf, copy_dsa=False)
                self._free_gdp_only_states(st_pf)
                self._slot_prefill_states.pop(slot, None)
                self._slot_extra_live.pop(slot, None)
            if keep_live_traces:
                self._check_after_prefill()
            if is_final:
                cur_tok, before = _first_token(lg, sampling, full_len)
                if last_h is not None:
                    self._batched.drafts.start(slot, full_len, last_h, cur_tok)
            return cur_tok, {
                "prefill_path": "batched_chunked",
                "prefill_ms": (time.perf_counter() - t_pre0) * 1000.0,
                "chunked_prefill_ms": chunked_prefill_ms,
                "trace_recapture_ms": recap_ms,
                **before,
            }

        if slot != 0:
            raise NotImplementedError("Single-slot NemoChonkAdapter supports slot 0 only")

        prompt_ids = list(full_prompt_ids) if full_prompt_ids is not None else list(token_ids)
        reused, end = int(start_pos), int(start_pos) + len(token_ids)
        part, self._solo_part = self._solo_part, None  # what an earlier call has done of this prompt
        if part is not None and part.end != reused:
            raise ValueError(f"the prompt goes on at {reused}, but its states are at {part.end}")
        sampled = sampling.temperature > 0.0
        is_auto = (sampling.spec_k < 0)
        adaptive_k = is_auto and (self._default_mtp_policy == "adaptive")
        if is_auto:
            K = 3 if adaptive_k else 1
        else:
            K = int(sampling.spec_k)

        st = _SlotDecodeState(
            gen=torch.Generator().manual_seed(sampling.seed),
            cur_k=(self._draft_policy.default_mtp_k if is_auto else int(sampling.spec_k)),
            adaptive_k=adaptive_k,
            ema_acc=0.72,
            mtp_h_primed=False,
            sampling=sampling,
        )
        self._slot_state[slot] = st

        t_pre0 = time.perf_counter()
        cur_tok, before = -1, {}
        pos = reused
        prefill_path = "decode_m4"
        self.runner.drop_deferred_traces()  # of a request that ended with its first token
        chunked_prefill_ms = 0.0

        # Policy-driven verify widths (zero mid-stream recapture; no M=4 TTFT tax unless needed)
        verify_allowed = self.runner.can_verify(len(prompt_ids))
        need_mtp = verify_allowed and (K > 0) and not (is_auto and len(prompt_ids) >= self._draft_policy.mtp_disable_pos)
        if prefix_state is not None:
            self._prefix_io.resume(self.runner.states, reused, prefix_state)
            if not self._prefix_io.has_draft_rows(prefix_state):  # saved next to other users, whose steps draft nothing
                need_mtp, st.mtp_ready = False, False
            elif need_mtp:
                self._prefix_io.resume_drafts(reused, prefix_state, prompt_ids[reused])
        elif part is not None and not part.draft_rows:
            st.mtp_ready = st.mtp_ready and not need_mtp
            need_mtp = False
        st.mtp_rows = need_mtp
        lookup_on = verify_allowed and is_auto and self._draft_policy.enable_lookup
        if not need_mtp and not lookup_on:
            req_verify_widths: Tuple[int, ...] = ()
            st.supported_verify_k = ()
        elif adaptive_k:
            req_verify_widths = (2, 4)
            st.supported_verify_k = (1, 3)
        elif not is_auto:
            req_verify_widths = (2,) if K == 1 else (4,)
            st.supported_verify_k = (1,) if K == 1 else (3,)
        elif lookup_on:
            # Capture verify_m4 up front for prompts >= 100 tokens (avoids mid-stream recapture hitch
            # and avoids M=4 TTFT tax on very short prompts).
            want_m4_upfront = len(prompt_ids) >= 100
            if not need_mtp:
                req_verify_widths = (4,) if want_m4_upfront else ()
                st.supported_verify_k = (3,) if want_m4_upfront else ()
            elif want_m4_upfront:
                req_verify_widths = (2, 4)
                st.supported_verify_k = (1, 3)
            else:
                req_verify_widths = (2,)
                st.supported_verify_k = (1,)
        else:
            req_verify_widths = (2,)
            st.supported_verify_k = (1,)

        if len(prompt_ids) >= CHUNKS.one_row_limit:
            prefill_path = "chunked"
            t_cp0 = time.perf_counter()
            verify_arena = None
            if self._live_arena() is not None:
                shape = ("solo_post_prefill", len(prompt_ids) >= CHUNKS.block)
                verify_arena = lambda: self._verify_post_prefill_arena(shape_key=shape)

            def prefill(start: int, stop: int, verify=verify_arena, more=False, **kw):
                return self.runner.prefill_chunked_suffix(
                    prompt_ids[start:stop],
                    mtp_next_tokens=prompt_ids[start + 1 : stop + 1] if need_mtp else None,
                    return_last_h_norm=not more,  # nobody needs them in the middle of a prompt, and to read them is to wait
                    compute_logits=not more,
                    aligned_wy_split=True,
                    pad_to_prepared_ladder=True,
                    capture_spec=(need_mtp or bool(req_verify_widths)),
                    verify_widths_override=req_verify_widths,
                    post_prefill_verify_cb=verify,
                    defer_recapture=True,  # the first token goes out first; decode_step captures
                    **kw,
                )

            if prefix_state is None and self._prefills_from_traces(pos, len(prompt_ids), len(prompt_ids), save_at):
                prefill_path = "traced"
                last_lg, last_h_pt = self.runner.prefill_from_traces(
                    self._traced_prefill, prompt_ids, draft_rows=need_mtp, logit_rows=logit_rows, capture_spec=(need_mtp or bool(req_verify_widths)),
                    verify_widths_override=req_verify_widths)
                pos = len(prompt_ids)
            for cut in save_at:
                more = cut < len(prompt_ids)  # then the conv histories stay on the device, which the check would report
                last_lg, last_h_pt, _ = prefill(pos, cut, snapshot_gdp=True, skip_recapture=more, verify=None if more else verify_arena)
                on_saved(cut, self._prefix_io.state_reads(cut, last_h_pt if need_mtp else None))
                pos = cut
            if end < len(prompt_ids):  # the conv histories stay on the device for the next chunk
                if pos < end:
                    prefill(pos, end, skip_recapture=True, verify=None, more=True)
                self._solo_part = _SoloPart(end, len(prompt_ids), tuple(int(b) for b in block_table or ()), need_mtp)
                ms = (time.perf_counter() - t_pre0) * 1000.0
                return -1, {"prefill_path": "chunked", "prefill_ms": ms, "chunked_prefill_ms": ms, "trace_recapture_ms": 0.0}
            if pos < len(prompt_ids):
                last_lg, last_h_pt, _ = prefill(pos, len(prompt_ids), logit_rows=logit_rows)
            cur_tok, before = _first_token(last_lg, sampling, len(prompt_ids))
            chunked_prefill_ms = (time.perf_counter() - t_cp0) * 1000.0
            self.runner.set_last_h(last_h_pt)
            pos = len(prompt_ids)

        while pos < len(prompt_ids):
            is_last = (pos == len(prompt_ids) - 1)
            cur_tok, last_lg = self.runner.step_m1(prompt_ids[pos], pos, return_logits=(is_last and sampled))
            if not is_last and K > 0:
                self.runner._set_mtp_h_from_m1()
                self.runner.step_mtp_kv_only(prompt_ids[pos + 1], pos)
            if is_last and sampled:
                cur_tok, _ = _first_token(last_lg, sampling, len(prompt_ids))
            pos += 1

        # Prime host-side suffix lookup drafter with FULL prompt (incl. chunked & cached-prefix) + first emitted token
        feed_prompt_to_drafter(
            st.drafter,
            token_ids=token_ids,
            start_pos=start_pos,
            is_final=is_final,
            full_prompt_ids=full_prompt_ids,
            first_emitted=cur_tok,
        )

        return cur_tok, {
            "prefill_path": prefill_path,
            "prefill_ms": (time.perf_counter() - t_pre0) * 1000.0,
            "chunked_prefill_ms": chunked_prefill_ms,
            "trace_recapture_ms": 0.0,  # see last_recapture_ms after the first decode_step
            **before,
        }

    def _prefill_batched_from_traces(
        self, slot: int, tokens: List[int], block_table: Sequence[int], sampling: SamplingConfig, t0: float, logit_rows: int
    ) -> Tuple[int, Dict[str, Any]]:
        """A whole short prompt for a slot of a batch. Allocates nothing, so what other prompts hold stays as it is."""
        n, drafts = len(tokens), self._batched.drafts
        draft_rows = drafts is not None and sampling.spec_k != 0 and n < self._draft_policy.mtp_disable_pos
        pools = (self._batched.mtp_k_pool, self._batched.mtp_v_pool, block_table) if draft_rows else None
        logits = self._traced_prefill.prefill(tokens, block_table, pools, logit_rows)
        self._batched.load_slot_from_states(slot, self.runner.states, copy_dsa=False)
        token, before = _first_token(logits, sampling, n)
        if draft_rows:
            drafts.follow(slot)
            drafts.start(slot, n, self._traced_prefill.read_last_h(), token)
        ms = (time.perf_counter() - t0) * 1000.0
        return token, {"prefill_path": "traced", "prefill_ms": ms, "chunked_prefill_ms": ms, "trace_recapture_ms": 0.0, **before}

    @property
    def prefill_group(self) -> int:
        return max(self._group_prefill.places) if self._group_prefill is not None and self._group_prefill.live else 1

    def groups_prefill(self, tokens: int) -> bool:
        return self.prefill_group > 1 and self._group_prefill.serves(tokens)

    def prefill_together(self, prompts: Sequence[GroupPrompt]) -> List[Tuple[int, Dict[str, Any]]]:
        """See `TTModelAdapter`. Allocates nothing, like `_prefill_batched_from_traces`."""
        t0, group, drafts = time.perf_counter(), self._group_prefill, self._batched.drafts
        if self._solo_active:
            self.demote_solo_spec_to_batched()
        else:
            self._release_dangling_solo_traces()
        pools = [
            (self._batched.mtp_k_pool, self._batched.mtp_v_pool, p.block_table) if drafts is not None and p.sampling.spec_k != 0 else None
            for p in prompts]
        try:
            logits = group.prefill([p.tokens for p in prompts], [p.block_table for p in prompts], pools,
                                   [2 if p.last_is_guess else 1 for p in prompts])
            last_h = group.read_last_h() if any(pools) else None
            first = []
            for place, (p, row) in enumerate(zip(prompts, logits)):
                self._batched.load_slot_from_group(p.slot, group.states(len(prompts), place), place)
                first.append(_first_token(row, p.sampling, len(p.tokens)))
                if pools[place] is not None:
                    drafts.follow(p.slot)
                    drafts.start(p.slot, len(p.tokens), last_h[place], first[-1][0])
        except Exception as exc:
            free_frames(exc)
            self._check_after_prefill()
            raise
        ms = (time.perf_counter() - t0) * 1000.0
        info = {"prefill_path": "group", "prefill_ms": ms, "chunked_prefill_ms": ms, "trace_recapture_ms": 0.0}
        return [(token, {**info, **before}) for token, before in first]

    def _assign_lanes(self, slots: Sequence[int]) -> Tuple[int, List[int]]:
        """(bucket, row of each slot) for a batched step. Without TTMX_PACK_LANES the row is the slot number."""
        if self._lanes is not None:
            return self._lanes.assign(slots)
        return select_batch_bucket(max(2, max(slots) + 1), self._batched.batch_buckets), list(slots)

    def _logits_request(self, rows: Sequence[Optional[SamplingConfig]]) -> Dict[str, Any]:
        """`step_batched` arguments that make it return what each row (None: unused) needs to pick its token."""
        if not self._batched.use_minp:
            return {"return_logits": any(sc is not None and sc.temperature > 0.0 for sc in rows)}
        return {"row_sampling": [sc if sc is not None and sc.temperature > 0.0 else None for sc in rows]}

    def _pick_token(self, row: int, top1: int, logits: Any, sc: SamplingConfig, abs_pos: int) -> int:
        """The token of `row` from what `step_batched` returned. The draw depends on seed and position, not the row."""
        if sc.temperature <= 0.0 or logits is None:
            return int(top1)
        payload = logits[row] if self._batched.use_minp else ("dense", logits[row])
        return _sampling.draw_token(payload, sc, abs_pos)

    def decode_step(self, cmd: StepCmd) -> StepResult:
        if self._batched is not None and not (self._solo_active and len(cmd.slot_ids) == 1 and cmd.slot_ids[0] == 0 and self.runner is not None):
            if self._solo_active:
                self.demote_solo_spec_to_batched()
            else:
                self._release_dangling_solo_traces()
            t0 = time.perf_counter()
            B, lanes = self._assign_lanes(cmd.slot_ids)
            if self._solo_h is not None and 0 in cmd.slot_ids:  # its first step in the batch, whatever kind that is
                i = cmd.slot_ids.index(0)
                self._batched.drafts.take_over(cmd.block_tables[i], int(cmd.logical_pos[i]))
                self._batched.drafts.start(0, int(cmd.logical_pos[i]), self._solo_h, int(cmd.token_ids[i]))
                self._solo_h = None
            drafted = self._draft_cycle(cmd, B, lanes, t0)
            if drafted is not None:
                return drafted
            sids = [-1] * B
            tids = [0] * B
            poss = [0] * B
            has_bts = bool(cmd.block_tables) and all(bool(bt) for bt in cmd.block_tables)
            bt_rows: Optional[List[Tuple[int, ...]]] = [() for _ in range(B)] if has_bts else None
            rows: List[Optional[SamplingConfig]] = [None] * B
            for i, (s, b) in enumerate(zip(cmd.slot_ids, lanes)):
                sids[b] = s
                rows[b] = cmd.sampling[i] if i < len(cmd.sampling) else SamplingConfig()
                tids[b] = int(cmd.token_ids[i])
                poss[b] = int(cmd.logical_pos[i])
                if bt_rows is not None:
                    bt_rows[b] = tuple(int(x) for x in cmd.block_tables[i])
            want = dict(self._logits_request(rows), on_launched=cmd.on_launched)
            if cmd.mode == "plain_yield_traced":
                kv_lim = self._batched.tier_for_step(sids, poss, bt_rows)
                if (
                    self._batched.has_live_trace(B, kv_lim)
                    and self._yield_live_tensors is not None
                ):
                    self._batched.assert_yield_safe(
                        B, kv_lim, self._yield_live_tensors, shape_key=self._yield_shape_key
                    )
                    out_toks, lgs = self._batched.step_batched(
                        B, sids, tids, poss, block_tables=bt_rows, **want,
                        skip_trace=False, allow_capture=False,
                    )
                else:
                    # Mid-prefill membership/kv-tier change: safe untraced fallback (never capture under prefill!)
                    out_toks, lgs = self._batched.step_batched(
                        B, sids, tids, poss, block_tables=bt_rows, **want,
                        skip_trace=True, allow_capture=False,
                    )
                self.last_step_traced = bool(self._batched.last_step_traced)
            else:
                out_toks, lgs = self._batched.step_batched(
                    B, sids, tids, poss, block_tables=bt_rows, **want,
                    skip_trace=(cmd.mode == "plain_untraced"),
                )
                self.last_step_traced = bool(self._batched.last_step_traced)
            emitted = [
                (self._pick_token(b, out_toks[b], lgs, rows[b], abs_pos=poss[b]),) for b in lanes
            ]
            if self._batched.drafts is not None:
                for s, b, toks in zip(cmd.slot_ids, lanes, emitted):
                    self._batched.drafts.commit(s, poss[b], B, [b], toks)
            return StepResult(
                slot_ids=tuple(cmd.slot_ids),
                emitted_tokens=tuple(emitted),
                drafted_counts=(0,) * len(cmd.slot_ids),
                accepted_counts=(0,) * len(cmd.slot_ids),
                next_draft_k=(0,) * len(cmd.slot_ids),
                device_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if len(cmd.slot_ids) != 1 or cmd.slot_ids[0] != 0:
            raise NotImplementedError("Single-slot NemoChonkAdapter supports slot 0 only")

        slot = cmd.slot_ids[0]
        if self._batched is not None and cmd.block_tables and cmd.block_tables[0]:
            self.runner.set_block_table(cmd.block_tables[0])
        cur_tok = int(cmd.token_ids[0])
        cur_pos = int(cmd.logical_pos[0])
        st = self._slot_state[slot]
        sampling = cmd.sampling[0] if cmd.sampling else st.sampling
        sampled = sampling.temperature > 0.0

        self.last_recapture_ms = self.runner.capture_deferred_traces() * 1000.0
        eff_verify_k = st.supported_verify_k if self.runner.can_verify(cur_pos) else ()
        t0 = time.perf_counter()
        committed, cur_K, n_acc, next_k, next_ema, primed, _src = execute_spec_decode_step(
            self.runner,
            st.drafter,
            self._draft_policy if st.mtp_ready else self._lookup_only_policy,
            st.draft_stats,
            cur_tok=cur_tok,
            cur_pos=cur_pos,
            max_seq_len=self.max_seq_len,
            sampling=sampling,
            mode=cmd.mode,
            cur_mtp_k=st.cur_k,
            adaptive_k=st.adaptive_k,
            ema_acc=st.ema_acc,
            mtp_h_primed=st.mtp_h_primed,
            supported_verify_k=eff_verify_k,
            eos_id=EOS_ID,
        )
        st.cur_k = next_k
        st.ema_acc = next_ema
        st.mtp_h_primed = primed

        return StepResult(
            slot_ids=(slot,),
            emitted_tokens=(committed,),
            drafted_counts=(cur_K,),
            accepted_counts=(n_acc,),
            next_draft_k=(st.cur_k,),
            device_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _draft_cycle(self, cmd: StepCmd, B: int, lanes: Sequence[int], t0: float) -> Optional[StepResult]:
        """A batched step in which users with drafts can get two tokens. None if plain decode must do it: too many users,
        nobody has a draft state, or a trace is missing."""
        drafts = self._batched.drafts
        yielding = cmd.mode == "plain_yield_traced"
        if drafts is None or B not in drafts.sizes or not (yielding or cmd.mode == "plain"):
            return None
        rows, room = [], cmd.max_new_remaining or [self.max_seq_len] * len(lanes)
        for i, (slot, lane) in enumerate(zip(cmd.slot_ids, lanes)):
            token, pos, table = int(cmd.token_ids[i]), int(cmd.logical_pos[i]), cmd.block_tables[i]
            sampling = cmd.sampling[i]
            wanted = (
                sampling.spec_k != 0 and room[i] > 1 and pos < self._draft_policy.mtp_disable_pos
                and pos + 1 < min(self.max_seq_len, 64 * len(table)) and drafts.ready(slot, pos, token)
            )
            rows.append((lane, slot, token, pos, table, sampling, wanted))
        traces = self._batched.draft_traces(B, rows)
        if traces is None or not any(r[-1] for r in rows) or (yielding and self._yield_live_tensors is None):
            return None
        if yielding:
            self._batched.assert_traces_safe(traces, self._yield_live_tensors, shape_key=self._yield_shape_key)
        got = self._batched.step_drafts(B, rows, on_launched=cmd.on_launched)
        self.last_step_traced = True
        return StepResult(
            slot_ids=tuple(cmd.slot_ids),
            emitted_tokens=tuple(tokens for tokens, _ in got),
            drafted_counts=tuple(n for _, n in got),
            accepted_counts=tuple(len(tokens) - 1 for tokens, _ in got),
            next_draft_k=(1,) * len(got),
            device_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _account_for_prefill_programs(self) -> None:
        """Before other users' steps run between the layers of a prefill: if its programs are too much, it fails, not they."""
        if self.sess.prog_cache_grew():
            arena, live = self._batched._trace_arena, self._yield_live_tensors
            arena.account_for_programs(self.sess, lambda new: arena.assert_yield_accounting(next(iter(arena.entries)), live, prog_cache_grew=new))

    def _check_after_prefill(self) -> None:
        """With batched traces live: a prefill has left no L1 behind, and in DRAM only what other prompts hold and the
        programs it has compiled, which are acknowledged."""
        arena = self._live_arena()
        if arena is None:
            return
        live = [named for ex in self._slot_extra_live.values() for named in ex] + self._conv_histories()
        arena.account_for_programs(self.sess, lambda new: arena.assert_post_prefill_zero_leak(extra_live_tensors=live, prog_cache_grew=new))

    def _verify_post_prefill_arena(self, *, shape_key: Optional[Any] = None) -> None:
        arena = self._live_arena()
        if arena is None:
            return
        arena.account_for_programs(self.sess, lambda new: arena.assert_post_prefill_zero_leak(prog_cache_grew=new, shape_key=shape_key))

    def slot_draft_stats(self, slot: int = 0) -> Dict[str, Any]:
        st = self._slot_state.get(slot)
        return st.draft_stats.as_dict() if st is not None else DraftStats().as_dict()

    def release_traces(self) -> None:
        if getattr(self, "_batched", None) is not None and not self._closed:
            self._batched.release_all_traces()
        if getattr(self, "runner", None) is not None and not self._closed:
            self.runner.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._prefix_io is not None:
                self._prefix_io.deallocate()
            for traced in (self._traced_prefill, self._group_prefill):
                if traced is not None:
                    traced.deallocate()
            if getattr(self, "runner", None) is not None:
                self.runner.close()
            if getattr(self, "_batched", None) is not None:
                self._batched.close()
            for st in getattr(self, "_pf_gdp_pool", {}).values():
                st.deallocate()
            if getattr(self, "_pf_z0_S", None) is not None:
                self._pf_z0_S.deallocate(True)
            if getattr(self, "_pf_z0_cp", None) is not None:
                self._pf_z0_cp.deallocate(True)
            if getattr(self, "mtp", None) is not None:
                self.mtp.deallocate()
            if getattr(self, "model", None) is not None:
                self.model.deallocate()
            if getattr(self, "sess", None) is not None:
                self.sess.__exit__(None, None, None)
        finally:
            self._lock_mgr.release()
