# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Traced Batched Decode Runner (B in {2, 4, 8}, max_slots=8) for NemoChonk-Nano-95B.

Strict bit-identity contract:
  - Every active lane b in B in {2, 4, 8} executes the exact same arithmetic as solo B=1
    (max_abs(logits_batched - logits_solo) == 0.0 on full-vocab FP32 logits).
  - GDP layers use indexed S_pool / conv_pool via NemoChonkGDPSuper(batch_size=B, max_slots=8)
    with kernel-side bounds clamping and inactive-lane write skip.
  - DSA layers run batched wq/wk/wv/wo + per-lane [1, 1, 4, K] exact FP32 attention over each
    slot's own paged KV cache so ttnn.softmax always sees row 0..3.
  - Zero allocations under trace (TT_METAL_TRACE_ALLOC_TRACKING=1 verified).
"""
from __future__ import annotations

import collections
import functools
import itertools
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession, get_free_dram_bytes
from ttmx.backend.ttnn.trace_arena import TraceScratchArena
from ttmx.blocks.dsa import DSAStateTT, alloc_lc1_scratch_bufs
from ttmx.blocks.moe import ShortcutMoETT
from ttmx.blocks.ops import all_gather_tp, env_flag, rep_mapper
from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
from ttmx.kernels.d3_ops import (
    NemoChonkClampedRelu2,
    NemoChonkLogitRow,
    NemoChonkShardArgmax,
    MinPRow,
    NemoChonkShardMinPFilter,
    decode_minp_rows,
)
from ttmx.kernels.k1_moe import NemoChonkFusedRouter
from ttmx.blocks.spec_sample import candidates_suffice, draw_token
from ttmx.core.interfaces import SamplingConfig
from ttmx.core.kv_pool import coalesce_block_runs, size_kv_pool_from_free_dram
from ttmx.kernels.kv_tile_copy import copy_tiles_to_paged_kv
from ttmx.kernels.pool_slot_op import copy_pool_slots, run_pool_slot_op
from ttmx.models.nemochonk.batched_drafts import DRAFT_SIZES, BatchedDrafts, draft_bytes_per_block
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked


class NemoChonkBatchedRunner:
    """Traced multi-sequence decode runner for B in {2, 4, 8} with max_slots=8."""

    # Above 2,048 tokens a step scores the first rows of the KV pool, as many as the smallest of these tiers that holds
    # all blocks in use, or else the whole pool. The time of a step grows with the rows, the result does not depend on them.
    SCAN_TIERS = (32768, 131072)
    # min_p candidates reach this far below the largest logit; the same as in NemoChonkSpecRunner.
    MINP_MARGIN = 5.5
    drafts: Optional[BatchedDrafts] = None  # with TTMX_BATCHED_MTP
    mtp_k_pool: Optional[ttnn.Tensor] = None
    mtp_v_pool: Optional[ttnn.Tensor] = None
    MIN_ARENA_BYTES = 32 * 1024 * 1024
    _min_arena_bytes = MIN_ARENA_BYTES

    def __init__(
        self,
        model: NemoChonkModelTT,
        session: DeviceSession,
        *,
        max_slots: int = 8,
        slot_ctx_len: int = 2048,
        batch_buckets: Sequence[int] = (2, 4, 8),
        use_batched_paged_sdpa: bool = False,
        pool_blocks: Optional[int] = None,
        auto_size_reserve_bytes: Optional[int] = None,
        bytes_per_block: Optional[int] = None,
        use_trace_arena: bool = True,
        trace_arena_shape: Optional[Tuple[int, int, int, int]] = None,
        min_arena_bytes: int = MIN_ARENA_BYTES,
        strict_yield_accounting: Optional[bool] = None,
        defer_trace_capture: bool = False,
        mtp: Optional[Any] = None,
    ) -> None:
        """`mtp`: the draft head, if batched decode shall draft (TTMX_BATCHED_MTP). `min_arena_bytes`: DRAM scratch that
        the traces of others need, which `capture_persistent_traces` puts into the same arena."""
        self._min_arena_bytes = max(int(min_arena_bytes), self.MIN_ARENA_BYTES)
        import os
        self.model = model
        self.md = model.md
        self.session = session
        self.max_slots = int(max_slots)
        self.slot_ctx_len = int(slot_ctx_len)
        self.use_batched_paged_sdpa = bool(use_batched_paged_sdpa)
        self.use_lc1_sparse = not self.use_batched_paged_sdpa
        # Sampled rows read a short candidate list instead of all logits of all rows (TTMX_BATCHED_MINP).
        self.use_minp = env_flag("TTMX_BATCHED_MINP") or mtp is not None
        # All lanes append their K, V and indexer rows in one launch per DSA layer (TTMX_FUSED_KV_APPEND).
        self.use_fused_append = env_flag("TTMX_FUSED_KV_APPEND") and self.use_lc1_sparse
        self.use_trace_arena = bool(use_trace_arena)
        self._defer_trace_capture = bool(defer_trace_capture)
        strict_acc = (
            bool(strict_yield_accounting)
            if strict_yield_accounting is not None
            else (os.environ.get("TTMX_STRICT_YIELD_ACCOUNTING", "0") == "1")
        )
        self.last_step_traced: bool = False
        self.trace_region_mib_per_chip: Dict[str, float] = {}
        self.dsa_ids = [b.mixer_idx for b in model.blocks if b.mixer_type != "M"]
        if self.use_batched_paged_sdpa:
            self.kv_tiers = (self.slot_ctx_len,)
        else:
            # Up to 2,048 tokens every row is found through the block table; the last tier scores the whole pool.
            # `SCAN_TIERS` come between them when the size of the pool is known.
            self.kv_tiers = (2048, self.slot_ctx_len) if 2048 < self.slot_ctx_len else (self.slot_ctx_len,)
        self.fast_kv_len: int = self.kv_tiers[0]
        self.batch_buckets = tuple(int(b) for b in batch_buckets)
        self.lc1_bufs: Dict[int, dict] = (
            {B: alloc_lc1_scratch_bufs(self.md, B, K=2048, layer_keys=self.dsa_ids) for B in self.batch_buckets}
            if self.use_lc1_sparse else {}
        )
        self.rep = rep_mapper(self.md)
        self._head_shard_mapper = ttnn.ShardTensor2dMesh(self.md, self.md.shape, dims=(None, 1))

        # A verify step stores the state after the first token of slot s as state s, and after the draft as state
        # s + max_slots. The next step starts from the one that counts, so a wrong draft needs no rollback.
        self.gdp_states: int = self.max_slots * (2 if mtp is not None else 1)
        self._state_of: List[int] = list(range(self.max_slots))
        # 1. Per-layer indexed GDP state pools: [1, gdp_states * 6, 128, 64] FP32 and [1, gdp_states * 6, 96, 32] FP32
        self.gdp_S_pool: Dict[int, ttnn.Tensor] = {}
        self.gdp_conv_pool: Dict[int, ttnn.Tensor] = {}
        # 2. Shared paged DSA KV + indexer K pools (1-launch batched LC1 sparse decode!)
        self.dsa_states: List[Dict[int, object]] = [{} for _ in range(self.max_slots)]
        self.dsa_k_pool: Dict[int, ttnn.Tensor] = {}
        self.dsa_v_pool: Dict[int, ttnn.Tensor] = {}
        self.dsa_idx_k_pool: Dict[int, ttnn.Tensor] = {}
        self._blocks_per_slot = (self.slot_ctx_len + 63) // 64
        self._aligned_slot_len = self._blocks_per_slot * 64
        self._use_shared_dsa_pool = self.use_batched_paged_sdpa or self.use_lc1_sparse
        # Block 0 is permanently reserved as the null/padding sentinel (matching KVBlockPool).
        # No physical block is ever derived from a slot number; all accesses use explicit block_tables.
        self._pool_blocks_arg = int(pool_blocks) if pool_blocks is not None else None
        self._auto_size_reserve_bytes = auto_size_reserve_bytes
        self._bytes_per_block_arg = bytes_per_block
        self.kv_pool_sizing_info: Dict[str, Any] = {}
        self.usable_pool_blocks = self._pool_blocks_arg if self._pool_blocks_arg is not None else (self.max_slots * self._blocks_per_slot)
        self._total_pool_blocks = self.usable_pool_blocks + 1
        self._zero_chunk_rows = min(2048, self._aligned_slot_len)
        self._zero_kv_chunk = ttnn.from_torch(
            torch.zeros((1, 1, self._zero_chunk_rows, 256), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._idx_head_dim = int(model.mixers[self.dsa_ids[0]].idx_head_dim)
        self._zero_ik_chunk = ttnn.from_torch(
            torch.zeros((1, 1, self._zero_chunk_rows, self._idx_head_dim), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # Pre-allocated reusable page-table buffer for unaligned-tail prefill (0 device allocs!)
        self._pt_tail_buf = ttnn.from_torch(
            torch.zeros((1, self._blocks_per_slot), dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # 1a. Allocate all GDP pools FIRST so live GetMemoryView(DRAM) reflects 100% of static state
        for blk in model.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                mx = model.mixers[mi]
                self.gdp_S_pool[mi] = ttnn.zeros(
                    (1, self.gdp_states * mx.H, mx.Dk, mx.Dv),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                self.gdp_conv_pool[mi] = ttnn.zeros(
                    (1, self.gdp_states * mx.H, 3 * 32, 32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

        # 1b. If auto-sizing from live GetMemoryView(DRAM), compute pool_blocks from actual layer dims
        layer_bpb = sum(
            64 * (2 * int(model.mixers[mi].head_dim) + (int(model.mixers[mi].idx_head_dim) if self.use_lc1_sparse else 0)) * 2
            for mi in self.dsa_ids
        )
        if mtp is not None:
            layer_bpb += draft_bytes_per_block(mtp)
        if self._use_shared_dsa_pool and self._auto_size_reserve_bytes is not None:
            bpb = int(self._bytes_per_block_arg) if self._bytes_per_block_arg is not None else layer_bpb
            if bpb != layer_bpb:
                raise ValueError(f"bytes_per_block mismatch: caller passed {bpb}, layer dims require {layer_bpb}")
            free_dram = get_free_dram_bytes(self.md)
            scratch_per_token = self._trace_scratch_bytes_per_token()
            # The reserve covers an arena of MIN_ARENA_BYTES; a long tier needs OTHER_SCRATCH_BYTES and scratch per token.
            covered = self.MIN_ARENA_BYTES - self.OTHER_SCRATCH_BYTES if scratch_per_token else 0
            sizing = size_kv_pool_from_free_dram(
                free_dram,
                bpb,
                self.slot_ctx_len,
                block_size=64,
                reserve_bytes=int(self._auto_size_reserve_bytes) - covered,
                max_blocks_cap=self._pool_blocks_arg,
                scratch_bytes_per_block=64 * scratch_per_token,
            )
            self.usable_pool_blocks = int(sizing["pool_blocks"])
            self._total_pool_blocks = self.usable_pool_blocks + 1
            self.kv_pool_sizing_info = dict(sizing)

        if self.use_lc1_sparse and len(self.kv_tiers) == 2 and env_flag("TTMX_SCAN_TIERS", default=True):
            rows = min(self.slot_ctx_len, self._total_pool_blocks * 64)
            self.kv_tiers = (self.kv_tiers[0], *(k for k in self.SCAN_TIERS if k < rows), self.kv_tiers[1])
        self.steps_by_tier: Dict[int, int] = collections.Counter()
        self._top_blocks: Dict[int, Tuple[Tuple[int, ...], List[int]]] = {}  # slot -> (block table, see `_top_block`)

        self._trace_arena: Optional[TraceScratchArena] = (
            TraceScratchArena(
                self.md, arena_shape=trace_arena_shape or self._trace_arena_shape(), strict_accounting=strict_acc
            )
            if self.use_trace_arena else None
        )

        # 1c. Allocate shared DSA KV + idx_K pools directly on device (ttnn.zeros: 0 transient copy!)
        free_before_kv = get_free_dram_bytes(self.md) if self._use_shared_dsa_pool else 0
        for blk in model.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type != "M":
                mx = model.mixers[mi]
                if self._use_shared_dsa_pool:
                    tot_b = self._total_pool_blocks
                    self.dsa_k_pool[mi] = ttnn.zeros(
                        (tot_b, 1, 64, mx.head_dim),
                        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    self.dsa_v_pool[mi] = ttnn.zeros(
                        (tot_b, 1, 64, mx.head_dim),
                        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    if self.use_lc1_sparse:
                        self.dsa_idx_k_pool[mi] = ttnn.zeros(
                            (tot_b, 1, 64, mx.idx_head_dim),
                            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                    for s in range(self.max_slots):
                        st_dsa = DSAStateTT(
                            k_cache_paged=self.dsa_k_pool[mi],
                            v_cache_paged=self.dsa_v_pool[mi],
                            page_table=None,
                            idx_k_cache_paged=self.dsa_idx_k_pool.get(mi),
                            k_flat_host=torch.zeros(self._aligned_slot_len, mx.head_dim, dtype=torch.bfloat16),
                            v_flat_host=torch.zeros(self._aligned_slot_len, mx.head_dim, dtype=torch.bfloat16),
                            idx_k_cache=torch.zeros(self._aligned_slot_len, mx.idx_head_dim, dtype=torch.float32),
                            cur_len=0,
                            block_size=64,
                        )
                        st_dsa.pt_tail_buf = self._pt_tail_buf
                        self.dsa_states[s][mi] = st_dsa
                else:
                    for s in range(self.max_slots):
                        self.dsa_states[s][mi] = mx.init_state(max_seq_len=self.slot_ctx_len)

        if mtp is not None:
            self.mtp_k_pool, self.mtp_v_pool = (
                ttnn.zeros((self._total_pool_blocks, 1, 64, mtp.head_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for _ in range(2))

        if self._use_shared_dsa_pool and free_before_kv > 0:
            free_after_kv = get_free_dram_bytes(self.md)
            from ttmx.core.kv_pool import verify_measured_kv_pool_bytes
            measured_kv_bytes = free_before_kv - free_after_kv
            planned_kv_bytes = self._total_pool_blocks * layer_bpb
            rel_err = verify_measured_kv_pool_bytes(measured_kv_bytes, planned_kv_bytes, max_rel_err=0.01)
            self.kv_pool_sizing_info["measured_kv_pool_bytes"] = int(measured_kv_bytes)
            self.kv_pool_sizing_info["planned_kv_pool_bytes"] = int(planned_kv_bytes)
            self.kv_pool_sizing_info["measured_vs_planned_rel_err"] = round(rel_err, 6)

        # Reusable dummy source for pre-warming pool_slot_op mode=1 before trace capture
        self._warm_S_src = ttnn.from_torch(
            torch.zeros(1, 6, 128, 64, dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._warm_conv_src = ttnn.from_torch(
            torch.zeros(1, 6, 96, 32, dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # 3. Per-bucket persistent buffers & kernels for B in batch_buckets
        self.bufs: Dict[int, dict] = {}
        self.d2_k: Dict[int, dict] = {}
        self.k1_bufs: Dict[int, dict] = {}
        self.k2_bufs: Dict[int, dict] = {}
        self.cr2_dense_k: Dict[int, NemoChonkClampedRelu2] = {}
        self.cr2_dense_out: Dict[int, ttnn.Tensor] = {}
        self._trace_names: Dict[Tuple[int, int], str] = {}
        self._verify_names: Dict[Tuple[int, int], str] = {}  # by (users, tier)
        self._draft_names: Dict[int, str] = {}

        first_moe = next(m for m in model.ffns.values() if isinstance(m, ShortcutMoETT))
        need_dense_masks = (not self.use_batched_paged_sdpa and not self.use_lc1_sparse)
        arange_by_k = (
            {
                k: ttnn.from_torch(
                    torch.arange(k, dtype=torch.float32).view(1, 1, 1, k),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for k in self.kv_tiers
            }
            if need_dense_masks else {}
        )

        for B in self.batch_buckets:
            self.d2_k[B] = {
                "r1": NemoChonkWideRMSNorm(self.md, dim=3072, rows=B, do_write=False, num_outs=1, eps=model.norm_eps, out_fp32=True),
                "w1": NemoChonkWideRMSNorm(self.md, dim=3072, rows=B, do_write=True, num_outs=1, eps=model.norm_eps, out_fp32=True),
                "w2": NemoChonkWideRMSNorm(self.md, dim=3072, rows=B, do_write=True, num_outs=2, eps=model.norm_eps, out_fp32=True),
                "in0": ttnn.from_torch(
                    torch.zeros(1, 1, B, 3072, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "in1": ttnn.from_torch(
                    torch.zeros(1, 1, B, 3072, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
            }
            r_b, e_b = first_moe.get_k1_for_rows(B)
            sel_b, rw_b = r_b.alloc_outputs()
            h_b, out_b = e_b.alloc_buffers()
            self.k1_bufs[B] = {
                "scores": ttnn.empty([1, 1, B, first_moe.num_experts], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                "keys": ttnn.empty([1, 1, B, first_moe.num_experts], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                "sel": sel_b, "rw": rw_b, "h": h_b, "out": out_b,
                "rf_k": NemoChonkFusedRouter(self.md, num_experts=first_moe.num_experts, latent=768, top_k=first_moe.topk, rows=B, routed_scale=first_moe.routed_scale),
                "lat": ttnn.empty([1, 1, B, 768], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                "su_in": ttnn.empty([1, 1, B, 4864 if getattr(model, "rep_shared_bfp8", False) else 1792], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                "cr2_k": NemoChonkClampedRelu2(self.md, dim=4096 if getattr(model, "rep_shared_bfp8", False) else 1024, clamp_scale=first_moe.clamp_scale, grid_x=8, grid_y=4, out_fp32=True),
                "rnorm_k": NemoChonkWideRMSNorm(self.md, dim=768, rows=B, do_write=False, num_outs=1, eps=model.norm_eps, grid_x=8, grid_y=3, out_fp32=True),
            }
            self.cr2_dense_k[B] = NemoChonkClampedRelu2(self.md, dim=3072, clamp_scale=first_moe.clamp_scale, grid_x=8, grid_y=4)
            self.cr2_dense_out[B] = ttnn.empty([1, 1, B, 3072], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.k2_bufs[B] = {
                "d3_norm": ttnn.from_torch(
                    torch.zeros(1, 1, B, 384, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.L1_MEMORY_CONFIG,
                ),
            }
            self.bufs[B] = {
                "toks": ttnn.from_torch(
                    torch.zeros((1, B), dtype=torch.int32),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "slot_ids": ttnn.from_torch(
                    torch.arange(32, dtype=torch.int32).view(1, 1, 1, 32),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "slot_ids_out": ttnn.from_torch(
                    torch.arange(32, dtype=torch.int32).view(1, 1, 1, 32),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ) if mtp is not None else None,
                "uses": 0,  # steps run with these buffers
                "pos_list": [
                    ttnn.from_torch(
                        torch.zeros((1,), dtype=torch.int32),
                        dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                        mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for _ in range(B)
                ],
                "pos_f_list": [
                    ttnn.from_torch(
                        torch.zeros((1, 1, 1, 1), dtype=torch.float32),
                        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                        mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for _ in range(B)
                ],
                "pos_B": ttnn.from_torch(
                    torch.zeros((B,), dtype=torch.int32),
                    dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "pt_B": ttnn.from_torch(
                    torch.zeros((B, self._blocks_per_slot), dtype=torch.int32),
                    dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "pt_rows": [
                    ttnn.from_torch(
                        torch.zeros((1, self._blocks_per_slot), dtype=torch.int32),
                        dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                        mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for _ in range(B)
                ],
                "last_pt_key": None,
                "arange_by_k": arange_by_k,
                "mask_list_by_k": (
                    {
                        k: [
                            ttnn.from_torch(
                                torch.zeros(1, 1, 1, k, dtype=torch.float32),
                                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                                mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            )
                            for _ in range(B)
                        ]
                        for k in self.kv_tiers
                    }
                    if need_dense_masks else {}
                ),
                "dsa_o_flat": ttnn.from_torch(
                    torch.zeros(1, 1, B, 1024, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "streams": [
                    ttnn.from_torch(
                        torch.zeros(1, 1, B, 3072, dtype=torch.float32),
                        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                        mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for _ in range(3)
                ],
                "h_norm": ttnn.from_torch(
                    torch.zeros(1, 1, B, 3072, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "logits": ttnn.from_torch(
                    torch.zeros(1, 1, B, 65536, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
            }
            if self.use_minp:
                # Twice the cores of the argmax, because it scans the logits twice.
                pick_k = NemoChonkShardMinPFilter(
                    self.md, vocab_shard=65536, rows=B, margin=self.MINP_MARGIN, grid_x=8, grid_y=4)
                pick_shape = (1, 1, B, 256)
            else:
                pick_k = NemoChonkShardArgmax(self.md, vocab_shard=65536, rows=B, grid_x=8, grid_y=2)
                pick_shape = (1, 1, 1, 16)
            self.bufs[B]["pick_k"] = pick_k
            self.bufs[B]["pick_out"] = ttnn.from_torch(
                torch.zeros(pick_shape, dtype=torch.int32),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                mesh_mapper=self.rep, memory_config=ttnn.L1_MEMORY_CONFIG,
            )

        if self.use_minp:
            self._logit_row_k = NemoChonkLogitRow()
            self._logit_row = ttnn.from_torch(
                torch.zeros(self._logit_row_k.shape, dtype=torch.float32),
                dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        if mtp is not None:
            self.drafts = BatchedDrafts(self, mtp, [B for B in DRAFT_SIZES if B in self.batch_buckets and 2 * B in self.batch_buckets])

        # Pre-warm DSA KV zeroing + on-device pool_slot_op BEFORE trace capture (0 alloc warns!)
        first_dsa = next(b.mixer_idx for b in model.blocks if b.mixer_type != "M")
        first_gdp = next(b.mixer_idx for b in model.blocks if b.mixer_type == "M")
        if self._use_shared_dsa_pool:
            # Warm all power-of-2 block counts up to _zero_chunk_rows so prepare_blocks
            # NEVER triggers a JIT compile or allocation under live traces!
            warm_cs = [c for c in (64, 128, 256, 512, 1024, 2048) if c <= self._zero_chunk_rows]
            if self._zero_chunk_rows not in warm_cs:
                warm_cs.append(self._zero_chunk_rows)
            rem_tail = self._aligned_slot_len % self._zero_chunk_rows
            if rem_tail > 0 and rem_tail not in warm_cs:
                warm_cs.append(rem_tail)
            for wc in warm_cs:
                copy_tiles_to_paged_kv(self._zero_kv_chunk, self.dsa_k_pool[first_dsa], pos0=0, C=wc, head_dim=256)
                if first_dsa in self.dsa_idx_k_pool:
                    copy_tiles_to_paged_kv(self._zero_ik_chunk, self.dsa_idx_k_pool[first_dsa], pos0=0, C=wc, head_dim=self._idx_head_dim)
        else:
            ttnn.mul(self.dsa_states[0][first_dsa].k_cache_paged, 0.0, output_tensor=self.dsa_states[0][first_dsa].k_cache_paged)
            if getattr(self.dsa_states[0][first_dsa], "idx_k_cache_paged", None) is not None:
                ttnn.mul(self.dsa_states[0][first_dsa].idx_k_cache_paged, 0.0, output_tensor=self.dsa_states[0][first_dsa].idx_k_cache_paged)
        run_pool_slot_op(self.md, mode=0, src=self.gdp_S_pool[first_gdp], dst=self.gdp_S_pool[first_gdp], dst_tile_offset=0, num_tiles=48, max_tiles=64)
        run_pool_slot_op(self.md, mode=1, src=self._warm_S_src, dst=self.gdp_S_pool[first_gdp], dst_tile_offset=0, num_tiles=48, max_tiles=64)
        run_pool_slot_op(self.md, mode=0, src=self.gdp_conv_pool[first_gdp], dst=self.gdp_conv_pool[first_gdp], dst_tile_offset=0, num_tiles=18, max_tiles=64)
        run_pool_slot_op(self.md, mode=1, src=self._warm_conv_src, dst=self.gdp_conv_pool[first_gdp], dst_tile_offset=0, num_tiles=18, max_tiles=64)
        ttnn.synchronize_device(self.md)
        self._compile_all_traces()

    # DRAM scratch of the traces, per chip. All of it must fit the arena: capture fails otherwise.
    OTHER_SCRATCH_BYTES = 16 * 1024 * 1024  # everything that does not grow with the KV pool (10.4 MiB at B=8)

    def _trace_scratch_bytes_per_token(self) -> int:
        """Scratch per token of the KV pool: the tier above 2,048 scores every position of the pool in each DSA layer.

        Alive at the same time: the transposed BF16 indexer keys, and the BF16 head scores twice (32 rows for up to 8
        lanes with 4 indexer heads each).
        """
        if not self.use_lc1_sparse or self.kv_tiers[-1] <= 2048:
            return 0
        idx_dim = int(self.model.mixers[self.dsa_ids[0]].idx_head_dim)
        score_rows = -(-4 * max(self.batch_buckets) // 32) * 32
        return 2 * idx_dim + 2 * 2 * score_rows

    def _trace_arena_shape(self) -> Tuple[int, int, int, int]:
        """Shape of a BF16 tensor that holds the scratch of every (B, tier) trace."""
        per_token = self._trace_scratch_bytes_per_token()
        need = self.OTHER_SCRATCH_BYTES + self._total_pool_blocks * 64 * per_token if per_token else 0
        rows = -(-max(need, self._min_arena_bytes) // (4096 * 2))
        return (1, 1, -(-rows // 256) * 256, 4096)

    def _run_batched_graph(self, B: int, kv_len_limit: Optional[int] = None, users: Optional[int] = None) -> None:
        """Full 72-sublayer batched decode graph for B lanes at attention length `kv_len_limit`.

        A verify step has B = 2 `users` rows: each user's current token, then each user's draft (see `BatchedDrafts`).
        Only the recurrent layers treat it differently, because the state of a second row depends on the first.
        """
        m = self.model
        vb = self.bufs[B]
        kv_lim = self.fast_kv_len if kv_len_limit is None else int(kv_len_limit)
        arange_t = vb["arange_by_k"].get(kv_lim)
        mask_list = vb["mask_list_by_k"].get(kv_lim)
        if not self.use_batched_paged_sdpa and not self.use_lc1_sparse:
            for b in range(B):
                gt_v = ttnn.gt(arange_t, vb["pos_f_list"][b])
                ttnn.mul(gt_v, -1e9, output_tensor=mask_list[b])
                gt_v.deallocate(True)

        emb_sh = ttnn.embedding(vb["toks"], m.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, B, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
        for i in range(3):
            ttnn.copy(emb_fp32, vb["streams"][i])
        emb_fp32.deallocate(True)

        dk = self.d2_k[B]
        r1, w1, w2, in0, in1 = dk["r1"], dk["w1"], dk["w2"], dk["in0"], dk["in1"]
        pending_delta = None
        pending_wfacs = None

        for blk in m.blocks:
            mi = blk.mixer_idx
            has_sc = (blk.ffn_type == "E")
            if pending_delta is None:
                r1.run(vb["streams"], m.attn_norm_w[mi], in0, m.attn_read_facs[mi])
                if has_sc:
                    r1.run(vb["streams"], m.sc_norm_w[blk.ffn_idx], in1, m.sc_read_facs[blk.ffn_idx])
            else:
                if has_sc:
                    fi = blk.ffn_idx
                    w2.run(
                        vb["streams"], m.attn_norm_w[mi], in0, m.attn_read_facs[mi],
                        delta=pending_delta, write_facs=pending_wfacs,
                        w1=m.sc_norm_w[fi], out1=in1, r1_facs=m.sc_read_facs[fi],
                    )
                else:
                    w1.run(
                        vb["streams"], m.attn_norm_w[mi], in0, m.attn_read_facs[mi],
                        delta=pending_delta, write_facs=pending_wfacs,
                    )
                pending_delta.deallocate(False)
                pending_delta = None

            if blk.mixer_type == "M":
                mixer_out = m.mixers[mi].forward_d3_batched_inplace(
                    in0, self.gdp_S_pool[mi], self.gdp_conv_pool[mi], vb["slot_ids"],
                    B, self.gdp_states, self.k2_bufs[B], slot_ids_out_tt=vb["slot_ids_out"], users=users,
                )
            else:
                if self.use_batched_paged_sdpa:
                    mixer_out = m.mixers[mi].forward_batched_paged_sdpa_inplace(
                        in0, self.dsa_k_pool[mi], self.dsa_v_pool[mi], B,
                        vb["pos_list"], vb["pt_rows"], vb["pos_B"], vb["pt_B"],
                    )
                elif self.use_lc1_sparse:
                    mixer_out = m.mixers[mi].forward_sparse_decode_inplace(
                        in0, self.dsa_k_pool[mi], self.dsa_v_pool[mi], self.dsa_idx_k_pool[mi],
                        B, vb["pos_list"], vb["pt_rows"], vb["pos_B"], vb["pt_B"],
                        self.lc1_bufs[B], kv_len_limit=(kv_lim if kv_lim <= 2048 or kv_lim < self.kv_tiers[-1] else None), layer_key=mi,
                        fused_append=self.use_fused_append,
                    )
                else:
                    slot_states = [self.dsa_states[b][mi] for b in range(B)]
                    mixer_out = m.mixers[mi].forward_batched_decode_inplace(
                        in0, slot_states, B, vb["pos_list"], mask_list, vb["dsa_o_flat"],
                        kv_len_limit=kv_lim,
                    )

            if blk.ffn_idx is not None:
                fi = blk.ffn_idx
                w1.run(
                    vb["streams"], m.ffn_norm_w[fi], in0, m.ffn_read_facs[fi],
                    delta=mixer_out, write_facs=m.attn_write_facs[mi],
                )
                mixer_out.deallocate(False)
                if blk.ffn_type == "-":
                    ffn_out = m.ffns[fi].forward(in0, cr2_k=self.cr2_dense_k[B], cr2_out=self.cr2_dense_out[B])
                else:
                    ffn_out = m.ffns[fi].forward_k1_verify_M_inplace(in0, in1, B, self.k1_bufs[B])
                pending_delta = ffn_out
                pending_wfacs = m.ffn_write_facs[fi]
            else:
                pending_delta = mixer_out
                pending_wfacs = m.attn_write_facs[mi]

        w1.run(
            vb["streams"], m.final_norm_w, vb["h_norm"], m.readout_facs,
            delta=pending_delta, write_facs=pending_wfacs,
        )
        pending_delta.deallocate(False)
        lg_sh = ttnn.linear(
            vb["h_norm"], m.lm_head_w, dtype=ttnn.float32,
            program_config=m.pc_lm_head, compute_kernel_config=m.cfgs["hifi4_fp32"],
        )
        vb["pick_k"].run(lg_sh, vb["pick_out"])
        ttnn.copy(lg_sh, vb["logits"])
        lg_sh.deallocate(True)

    def _capture_trace_entry(self, B: int, kv_lim: int, tname: str) -> None:
        if self._trace_arena is not None:
            def _cap() -> None:
                with self.session.capture_trace(tname):
                    self._run_batched_graph(B, kv_lim)

            self._trace_arena.capture_with_arena(
                tname,
                _cap,
                rep_mapper=self.rep,
                release_on_fail=lambda: self.session.release_trace(tname),
            )
        else:
            with self.session.capture_trace(tname):
                self._run_batched_graph(B, kv_lim)

    def run_all_graphs(self) -> None:
        """Run the graph of every (B, kv_lim) trace, and what runs between traces. Dirties the slots."""
        for B in self.batch_buckets:
            for kv_lim in self.kv_tiers:
                self._run_batched_graph(B, kv_lim)
                ttnn.synchronize_device(self.md)
            if self.use_minp:
                self._read_logit_row(B, 0)
        if self.drafts is not None:
            for B in self.drafts.sizes:
                self.drafts.run_graph(B)
                for kv_lim in self.kv_tiers:
                    self._run_batched_graph(2 * B, kv_lim, users=B)
                    ttnn.synchronize_device(self.md)
            self.drafts.warm_up()

    def _compile_all_traces(self) -> None:
        t0 = time.perf_counter()
        self.run_all_graphs()  # program-cache buffers must be allocated before any capture
        if not self._defer_trace_capture:
            self.capture_persistent_traces()
        for s in range(self.max_slots):
            self.zero_slot(s)
        print(
            f"[BatchedRunner] warmed {list(self.batch_buckets)} (tiers={self.kv_tiers}, "
            f"trace_arena={self.use_trace_arena}, deferred_capture={self._defer_trace_capture}) "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    def capture_persistent_traces(self, solo: Sequence[Tuple[str, Callable[[], None]]] = ()) -> bool:
        """Capture every (B, kv_lim) batched trace, and the solo runner's (name, graph) list, once for the life of the
        server. All of them share one DRAM arena, which keeps prefill off their scratch. Returns whether the solo traces
        were captured: without an arena they would not survive a prefill.
        """
        t0 = time.perf_counter()
        graphs: List[Tuple[str, Callable[[], None]]] = []
        for B in self.batch_buckets:
            for kv_lim in self.kv_tiers:
                name = f"m3a_batched_B{B}_K{kv_lim}"
                graphs.append((name, functools.partial(self._run_batched_graph, B, kv_lim)))
                self._trace_names[(B, kv_lim)] = name
        for B in self.drafts.sizes if self.drafts is not None else ():
            self._draft_names[B] = f"m3a_batched_draft_B{B}"
            graphs.append((self._draft_names[B], functools.partial(self.drafts.run_graph, B)))
            for kv_lim in self.kv_tiers:
                self._verify_names[(B, kv_lim)] = f"m3a_batched_verify_B{B}_K{kv_lim}"
                graphs.append((self._verify_names[(B, kv_lim)], functools.partial(self._run_batched_graph, 2 * B, kv_lim, B)))
        if self._trace_arena is not None:
            graphs += solo

        def capture(name: str, graph: Callable[[], None]) -> None:
            with self.session.capture_trace(name):
                graph()

        if self._trace_arena is not None:
            self._trace_arena.capture_batch_into_shared_arena(
                [(n, functools.partial(capture, n, g), functools.partial(self.session.release_trace, n)) for n, g in graphs],
                rep_mapper=self.rep,
            )
        else:
            for name, graph in graphs:
                capture(name, graph)
        ttnn.synchronize_device(self.md)
        region = ttnn.device.get_memory_view(self.md, ttnn.BufferType.TRACE)
        self.trace_region_mib_per_chip = {
            "used": round(region.total_bytes_allocated_per_bank * region.num_banks / 2**20, 1),
            "size": round(region.total_bytes_per_bank * region.num_banks / 2**20, 1),
        }
        print(f"[BatchedRunner] captured {len(graphs)} persistent traces in {time.perf_counter() - t0:.2f}s, "
              f"trace region MiB per chip: {self.trace_region_mib_per_chip}", flush=True)
        return self._trace_arena is not None

    def live_trace_names(self) -> List[str]:
        return [*self._trace_names.values(), *self._verify_names.values(), *self._draft_names.values()]

    def release_all_traces(self) -> None:
        for tname in self.live_trace_names():
            self.session.release_trace(tname)
        for names in (self._trace_names, self._verify_names, self._draft_names):
            names.clear()
        if self._trace_arena is not None:
            self._trace_arena.release_all()

    def has_live_trace(self, B: int, kv_lim: int) -> bool:
        return (int(B), int(kv_lim)) in self._trace_names

    def active_trace_name(self, B: int, kv_lim: int) -> Optional[str]:
        return self._trace_names.get((int(B), int(kv_lim)))

    def assert_yield_safe(
        self,
        B: int,
        kv_lim: int,
        live_tensors_named: Sequence[Tuple[str, Any]],
        *,
        shape_key: Optional[Any] = None,
        force_mem_view: bool = False,
    ) -> None:
        """Hard guard before replaying a live batched trace at a prefill yield point.

        Enforces all-chip disjointness on every yield, and full capture-time DRAM/L1 accounting
        on first yield per shape (and after any recapture), or on every yield when strict_accounting
        or force_mem_view is set.
        """
        tname = self._trace_names.get((int(B), int(kv_lim)))
        if tname is None:
            raise RuntimeError(f"HARD GUARD: no live trace for (B={B}, kv_lim={kv_lim})")
        self.assert_traces_safe([tname], live_tensors_named, shape_key=shape_key, force_mem_view=force_mem_view)

    def assert_traces_safe(
        self,
        tnames: Sequence[str],
        live_tensors_named: Sequence[Tuple[str, Any]],
        *,
        shape_key: Optional[Any] = None,
        force_mem_view: bool = False,
    ) -> None:
        """`assert_yield_safe` for traces by name."""
        if self._trace_arena is None:
            raise RuntimeError("HARD GUARD: traced yield requested without active TraceScratchArena")
        grew = bool(hasattr(self.session, "prog_cache_grew") and self.session.prog_cache_grew() > 0)
        for tname in tnames:
            self._trace_arena.assert_yield_accounting(
                tname,
                live_tensors_named,
                shape_key=shape_key,
                force_mem_view=force_mem_view,
                prog_cache_grew=grew,
            )
        # Option 1 Rules 1-2: ONLY after mechanical DRAM+L1 accounting proves 0 L1 growth and
        # bounded outside-arena persistent DRAM, and ONLY when every live trace is arena-protected,
        # advance the program-cache baseline so decode execute_trace stays guarded.
        if grew and hasattr(self.session, "acknowledge_verified_prefill_programs"):
            self.session.acknowledge_verified_prefill_programs(
                arena_protected_traces=self._trace_arena.arena_protected_trace_names()
            )

    def tier_for_step(
        self, slot_ids: Sequence[int], positions: Sequence[int], block_tables: Optional[Sequence[Sequence[int]]]
    ) -> int:
        """The tier of a step that appends to `positions`: the smallest one whose graph sees every row in use.

        Above 2,048 tokens the highest block decides, not the position: the top-k kernel takes the scores of block 0 for a
        block beyond the scored rows, without an error. Blocks that a user has but not reached yet do not count.
        """
        users = [(int(s), int(p), i) for i, (s, p) in enumerate(zip(slot_ids, positions)) if int(s) >= 0]
        if max((p for _, p, _ in users), default=0) < self.kv_tiers[0]:
            return self.kv_tiers[0]
        scans = self.kv_tiers[1:-1]
        if not scans:
            return self.kv_tiers[-1]
        if block_tables is None:
            raise ValueError("a step above 2,048 tokens needs block tables")
        rows = 64 * (1 + max(self._top_block(s, block_tables[i], p // 64) for s, p, i in users))
        return next((k for k in scans if rows <= k), self.kv_tiers[-1])

    def _top_block(self, slot: int, table: Sequence[int], last: int) -> int:
        """The highest of the blocks 0..`last` of `table`."""
        known = self._top_blocks.get(slot)
        table = tuple(table)
        if known is None or known[0] != table:
            known = self._top_blocks[slot] = (table, list(itertools.accumulate(table, max)))
        return int(known[1][last])

    def ensure_trace(self, B: int, kv_len_limit: Optional[int] = None) -> float:
        """Capture trace for (B, kv_lim) if not active (program cache already warm -> ~180 ms)."""
        kv_lim = self.fast_kv_len if kv_len_limit is None else int(kv_len_limit)
        key = (B, kv_lim)
        if key in self._trace_names:
            return 0.0
        # Keep at most 1 active kv_lim per bucket B so trace region stays tiny
        for old_key in [k for k in list(self._trace_names.keys()) if k[0] == B]:
            old_tname = self._trace_names.pop(old_key)
            self.session.release_trace(old_tname)
            if self._trace_arena is not None:
                self._trace_arena.release(old_tname)
        t0 = time.perf_counter()
        tname = f"m3a_batched_B{B}_K{kv_lim}"
        self._capture_trace_entry(B, kv_lim, tname)
        self._trace_names[key] = tname
        return time.perf_counter() - t0

    def load_slot_from_states(
        self,
        slot: int,
        states: Dict[int, object],
        *,
        copy_dsa: bool = True,
        block_table: Optional[Sequence[int]] = None,
    ) -> None:
        """Copy a freshly prefilled single-slot state dict into slot `slot` of the batched pools ON-DEVICE (~1 ms!)."""
        assert 0 <= slot < self.max_slots
        s_off = slot * 48
        c_off = slot * 18
        self._state_of[slot] = slot
        for blk in self.model.blocks:
            mi = blk.mixer_idx
            st = states[mi]
            if blk.mixer_type == "M":
                run_pool_slot_op(self.md, mode=1, src=st.S, dst=self.gdp_S_pool[mi], dst_tile_offset=s_off, num_tiles=48, max_tiles=64)
                run_pool_slot_op(self.md, mode=1, src=st.conv_packed, dst=self.gdp_conv_pool[mi], dst_tile_offset=c_off, num_tiles=18, max_tiles=64)
            elif copy_dsa:
                dst = self.dsa_states[slot][mi]
                if st is not dst:
                    if self._use_shared_dsa_pool:
                        bt = block_table if block_table is not None else getattr(st, "block_table", None)
                        if not bt:
                            raise ValueError("load_slot_from_states(copy_dsa=True) requires explicit block_table")
                        cap_s = st.k_cache_paged.shape[0] * st.block_size
                        n_blk_need = max(1, (st.cur_len + 63) // 64)
                        runs = coalesce_block_runs([int(bt[i]) for i in range(n_blk_need)])
                        kf = ttnn.reshape(st.k_cache_paged, (1, 1, cap_s, 256))
                        vf = ttnn.reshape(st.v_cache_paged, (1, 1, cap_s, 256))
                        has_ik = getattr(st, "idx_k_cache_paged", None) is not None and mi in self.dsa_idx_k_pool
                        ikf = None
                        dim_ik = 64
                        if has_ik:
                            cap_ik = int(st.idx_k_cache_paged.shape[0]) * int(st.idx_k_cache_paged.shape[2])
                            dim_ik = int(st.idx_k_cache_paged.shape[3])
                            ikf = ttnn.reshape(st.idx_k_cache_paged, (1, 1, cap_ik, dim_ik))
                        l_off = 0
                        for p_start, n_b in runs:
                            c_rows = n_b * 64
                            k_sub = ttnn.slice(kf, [0, 0, l_off, 0], [1, 1, l_off + c_rows, 256])
                            v_sub = ttnn.slice(vf, [0, 0, l_off, 0], [1, 1, l_off + c_rows, 256])
                            copy_tiles_to_paged_kv(k_sub, self.dsa_k_pool[mi], pos0=p_start * 64, C=c_rows, head_dim=256)
                            copy_tiles_to_paged_kv(v_sub, self.dsa_v_pool[mi], pos0=p_start * 64, C=c_rows, head_dim=256)
                            k_sub.deallocate(True); v_sub.deallocate(True)
                            if ikf is not None:
                                ik_sub = ttnn.slice(ikf, [0, 0, l_off, 0], [1, 1, l_off + c_rows, dim_ik])
                                copy_tiles_to_paged_kv(ik_sub, self.dsa_idx_k_pool[mi], pos0=p_start * 64, C=c_rows, head_dim=dim_ik)
                                ik_sub.deallocate(True)
                            l_off += c_rows
                        kf.deallocate(False); vf.deallocate(False)
                        if ikf is not None:
                            ikf.deallocate(False)
                    else:
                        ttnn.copy(st.k_cache_paged, dst.k_cache_paged)
                        ttnn.copy(st.v_cache_paged, dst.v_cache_paged)
                        if getattr(st, "idx_k_cache_paged", None) is not None and getattr(dst, "idx_k_cache_paged", None) is not None:
                            ttnn.copy(st.idx_k_cache_paged, dst.idx_k_cache_paged)
                    dst.cur_len = st.cur_len
        ttnn.synchronize_device(self.md)

    def load_slot_from_group(self, slot: int, states: Dict[int, Tuple[ttnn.Tensor, ttnn.Tensor]], place: int) -> None:
        """The recurrent state of a prompt that was prefilled at `place` of a group: `states` holds, by layer, the S of all
        places in one tensor and the conv history of this one."""
        self._state_of[slot] = slot
        copies = []
        for mi, (S, conv) in states.items():
            copies += [(S, place * 48, self.gdp_S_pool[mi], slot * 48, 48), (conv, 0, self.gdp_conv_pool[mi], slot * 18, 18)]
        copy_pool_slots(copies)

    def prepare_blocks(self, block_ids: Sequence[int]) -> None:
        """Allocation-free on-device zeroing of physical KV+idx_K blocks safe under live traces.

        Coalesces contiguous runs and decomposes each run into pre-warmed power-of-2 block
        counts (32, 16, 8, 4, 2, 1 blocks = 2048..64 rows) using pre-allocated zero buffers.
        Zero device allocations, zero JIT compiles under TT_METAL_TRACE_ALLOC_TRACKING=1.
        """
        if not self._use_shared_dsa_pool or not block_ids:
            return
        runs = coalesce_block_runs(block_ids)
        if not runs:
            return
        max_chunk_blocks = max(1, self._zero_chunk_rows // 64)
        pools = [(self._zero_kv_chunk, pool, 256) for mi in self.dsa_ids for pool in (self.dsa_k_pool[mi], self.dsa_v_pool[mi])]
        pools += [(self._zero_ik_chunk, pool, self._idx_head_dim) for pool in self.dsa_idx_k_pool.values()]
        if self.mtp_k_pool is not None:
            pools += [(self._zero_kv_chunk, pool, 256) for pool in (self.mtp_k_pool, self.mtp_v_pool)]
        for zeros, pool, width in pools:
            for p_start, n_blk in runs:
                cur_b = p_start
                rem_b = n_blk
                while rem_b > 0:
                    # Pick largest power-of-2 <= min(rem_b, max_chunk_blocks) (all pre-warmed!)
                    cap_b = min(rem_b, max_chunk_blocks)
                    step_b = 1 << (cap_b.bit_length() - 1)
                    c_rows = step_b * 64
                    pos0 = cur_b * 64
                    copy_tiles_to_paged_kv(zeros, pool, pos0=pos0, C=c_rows, head_dim=width)
                    cur_b += step_b
                    rem_b -= step_b
        ttnn.synchronize_device(self.md)

    def prepare_blocks_slice(self, pending_blocks: List[int], max_blocks: int = 128) -> int:
        """Wipe up to `max_blocks` from the front of `pending_blocks` in-place (bounded latency).

        Returns the number of blocks wiped in this slice.
        """
        if not pending_blocks or max_blocks <= 0:
            return 0
        n = min(int(max_blocks), len(pending_blocks))
        chunk = pending_blocks[:n]
        self.prepare_blocks(chunk)
        del pending_blocks[:n]
        return n

    def zero_slot(self, slot: int) -> None:
        """Zero per-slot recurrent GDP state (S_pool, conv_pool) and reset DSA metadata ON-DEVICE.

        NEVER wipes shared physical KV pool blocks (those are zeroed strictly on allocation via
        `prepare_blocks(block_ids)` so finishing one request never corrupts other clients' KV).
        """
        assert 0 <= slot < self.max_slots
        s_off = slot * 48
        c_off = slot * 18
        for blk in self.model.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                run_pool_slot_op(self.md, mode=0, src=self.gdp_S_pool[mi], dst=self.gdp_S_pool[mi], dst_tile_offset=s_off, num_tiles=48, max_tiles=64)
                run_pool_slot_op(self.md, mode=0, src=self.gdp_conv_pool[mi], dst=self.gdp_conv_pool[mi], dst_tile_offset=c_off, num_tiles=18, max_tiles=64)
            else:
                st = self.dsa_states[slot].get(mi)
                if st is not None:
                    st.cur_len = 0
                    st.block_table = None
        self._state_of[slot] = slot
        if self.drafts is not None:
            self.drafts.forget(slot)
        ttnn.synchronize_device(self.md)

    def read_logits(self, B: int) -> torch.Tensor:
        """The full logits [B, V] of the last step (8 MB per chip, whatever B is)."""
        return torch.cat(
            [ttnn.to_torch(t)[0, 0, :B, :].float() for t in ttnn.get_device_tensors(self.bufs[B]["logits"])], dim=-1)

    def _read_logit_row(self, B: int, row: int) -> torch.Tensor:
        """The full logits [V] of one row of the last step. Allocates nothing, so it is safe under live traces."""
        self._logit_row_k.run(self.bufs[B]["logits"], row, self._logit_row)
        return torch.cat([ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(self._logit_row)]).float()

    def _pick(self, B: int, row: int, picks: Sequence[MinPRow], sampling: SamplingConfig) -> Tuple[str, object]:
        """What a sampled row needs to draw its token: ("sparse", (ids, logits)) or ("dense", logits [V])."""
        got = picks[row]
        if not got.overflow and candidates_suffice(got.values, sampling, self.MINP_MARGIN):
            return "sparse", (got.ids, got.values)
        return "dense", self._read_logit_row(B, row)

    def _read_picks(self, B: int) -> List[MinPRow]:
        raw = [ttnn.to_torch(t).reshape(B, 256).tolist() for t in ttnn.get_device_tensors(self.bufs[B]["pick_out"])]
        return decode_minp_rows(raw, B, self.MINP_MARGIN)

    def _write_inputs(
        self, B: int, states: Sequence[int], states_out: Sequence[int], token_ids: Sequence[int], positions: Sequence[int],
        block_tables: Optional[Sequence[Sequence[int]]],
    ) -> None:
        """Put the rows of a step on the device. A row with state -1 stores nothing, one with position -1 appends nothing."""
        vb = self.bufs[B]
        tok_h = ttnn.from_torch(
            torch.tensor([list(token_ids)], dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
        )
        ttnn.copy_host_to_device_tensor(tok_h, vb["toks"])

        for name, numbers in (("slot_ids", states), ("slot_ids_out", states_out)):
            if vb[name] is None:
                continue
            sids_arr = torch.full((1, 1, 1, 32), -1, dtype=torch.int32)
            sids_arr[0, 0, 0, :B] = torch.tensor(list(numbers), dtype=torch.int32)
            sids_h = ttnn.from_torch(sids_arr, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
            ttnn.copy_host_to_device_tensor(sids_h, vb[name])

        for b, eff_pos in enumerate(positions) if not self.use_fused_append else ():  # the fused append reads pos_B
            ph = ttnn.from_torch(torch.tensor([eff_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
            ttnn.copy_host_to_device_tensor(ph, vb["pos_list"][b])
            if not self.use_batched_paged_sdpa and not self.use_lc1_sparse:
                pf = ttnn.from_torch(torch.full((1, 1, 1, 1), float(max(eff_pos, 0)), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
                ttnn.copy_host_to_device_tensor(pf, vb["pos_f_list"][b])
        if self._use_shared_dsa_pool:
            pb_h = ttnn.from_torch(torch.tensor(list(positions), dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
            ttnn.copy_host_to_device_tensor(pb_h, vb["pos_B"])
            bps = self._blocks_per_slot
            if block_tables is None:
                raise ValueError("step_batched requires explicit block_tables (no slot-derived physical blocks)")
            assert len(block_tables) == B
            pt_key = tuple(tuple(int(x) for x in bt[:bps]) for bt in block_tables)
            if vb["last_pt_key"] != pt_key:
                pt_rows_pt = []
                for b, bt in enumerate(pt_key):
                    row = torch.zeros((1, bps), dtype=torch.int32)
                    if bt:
                        row[0, : len(bt)] = torch.tensor(bt, dtype=torch.int32)
                    pt_rows_pt.append(row)
                    rh = ttnn.from_torch(row, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
                    ttnn.copy_host_to_device_tensor(rh, vb["pt_rows"][b])
                pt_b_h = ttnn.from_torch(torch.cat(pt_rows_pt, dim=0), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
                ttnn.copy_host_to_device_tensor(pt_b_h, vb["pt_B"])
                vb["last_pt_key"] = pt_key

    def step_batched(
        self,
        B: int,
        slot_ids: Sequence[int],
        token_ids: Sequence[int],
        positions: Sequence[int],
        *,
        block_tables: Optional[Sequence[Sequence[int]]] = None,
        return_logits: bool = False,
        row_sampling: Optional[Sequence[Optional[SamplingConfig]]] = None,
        skip_trace: bool = False,
        allow_capture: bool = True,
        on_launched: Callable[[], None] = lambda: None,
    ) -> Tuple[List[int], object]:
        """Execute one B-row decode step (traced by default; untraced when skip_trace=True
        or when allow_capture=False and no trace exists for (B, kv_lim) mid-prefill).

        Returns the argmax of every row and None, all logits [B, V] with `return_logits`, or, with TTMX_BATCHED_MINP
        and `row_sampling` (None for rows that need only the argmax), what `_pick` returns for each row.
        `on_launched`: see `StepCmd`."""
        assert len(slot_ids) == B and len(token_ids) == B and len(positions) == B
        kv_lim = self.tier_for_step(slot_ids, positions, block_tables)
        self.steps_by_tier[kv_lim] += 1
        has_trace = (B, kv_lim) in self._trace_names
        if skip_trace:
            use_traced = False
        elif has_trace:
            use_traced = True
        elif allow_capture:
            on_launched()
            self.ensure_trace(B, kv_lim)
            use_traced = True
        else:
            use_traced = False
        self.last_step_traced = use_traced
        vb = self.bufs[B]
        slots = [int(s) for s in slot_ids]
        # Inactive/padded lanes (slot_id < 0) pass update_idx = -1 so paged_update_cache skips writing!
        self._write_inputs(
            B, [self._state_of[s] if s >= 0 else -1 for s in slots], [s if s >= 0 else -1 for s in slots],
            token_ids, [int(p) if s >= 0 else -1 for s, p in zip(slots, positions)], block_tables)
        vb["uses"] += 1
        if use_traced:
            self.session.execute_trace(self._trace_names[(B, kv_lim)], blocking=False)
            on_launched()
        else:
            on_launched()
            self._run_batched_graph(B, kv_lim)
        for s in slots:
            if s >= 0:
                self._state_of[s] = s

        if return_logits:
            full_lg = self.read_logits(B)
            toks_out = [int(full_lg[b].argmax().item()) for b in range(B)]
            return toks_out, full_lg

        if self.use_minp:
            picks = self._read_picks(B)
            payloads = None if row_sampling is None else [
                self._pick(B, r, picks, sc) if sc is not None else None for r, sc in enumerate(row_sampling)]
            return [p.top1 for p in picks], payloads
        return self._read_argmax(B), None

    def _read_argmax(self, B: int) -> List[int]:
        # Fast path: on-device NemoChonkShardArgmax (64 B x 4 chips = 256 B D2H instead of 8 MB!)
        shard_u32 = [ttnn.to_torch(t).reshape(-1).tolist() for t in ttnn.get_device_tensors(self.bufs[B]["pick_out"])]
        toks_out = []
        for b in range(B):
            best_v = float("-inf")
            best_t = 0
            for cid, arr in enumerate(shard_u32):
                loc_idx = int(arr[2 * b]) & 0xFFFFFFFF
                bits = int(arr[2 * b + 1]) & 0xFFFFFFFF
                val = struct.unpack("<f", struct.pack("<I", bits))[0]
                if val > best_v:
                    best_v = val
                    best_t = cid * 65536 + loc_idx
            toks_out.append(best_t)
        return toks_out

    def _draft_tier(self, rows: Sequence[Tuple]) -> int:
        """The tier of the verify step of a cycle for the `rows` of `step_drafts`. A draft takes one more position."""
        return self.tier_for_step([r[1] for r in rows], [r[3] + bool(r[6]) for r in rows], [r[4] for r in rows])

    def draft_traces(self, users: int, rows: Sequence[Tuple]) -> Optional[List[str]]:
        """The traces of a cycle with drafts for `users` lanes and the `rows` of `step_drafts`, None if they are not live."""
        names = [self._draft_names.get(users), self._verify_names.get((users, self._draft_tier(rows)))]
        return names if all(names) else None

    def step_drafts(
        self,
        users: int,
        rows: Sequence[Tuple[int, int, int, int, Sequence[int], SamplingConfig, bool]],
        on_launched: Callable[[], None] = lambda: None,
    ) -> List[Tuple[Tuple[int, ...], int]]:
        """One cycle with drafts: for each user (lane, slot, current token, its position, block table, sampling, whether
        to draft) its new tokens and how many drafts it had. The tokens are those that plain steps give. `on_launched`
        (see `StepCmd`) is called after the second launch: the host has work between the two."""
        assert self.drafts is not None and self.use_minp
        traces = self.draft_traces(users, rows)
        assert traces is not None
        self.steps_by_tier[self._draft_tier(rows)] += 1
        B, vb = 2 * users, self.bufs[2 * users]
        drafts = self.drafts.draft(
            users, [(lane, slot, table, sc) for lane, slot, _, _, table, sc, wanted in rows if wanted],
            lambda: self.session.execute_trace(traces[0], blocking=False))
        states, states_out, toks, pos = [-1] * B, [-1] * B, [0] * B, [-1] * B
        tables: List[Sequence[int]] = [()] * B
        for lane, slot, token, at, table, _, _ in rows:
            tables[lane] = tables[users + lane] = table
            states[lane], states_out[lane], toks[lane], pos[lane] = self._state_of[slot], slot, token, at
            if lane in drafts:
                second = users + lane
                states[second], states_out[second], toks[second], pos[second] = slot, slot + self.max_slots, drafts[lane], at + 1
        self._write_inputs(B, states, states_out, toks, pos, tables)
        vb["uses"] += 1
        self.session.execute_trace(traces[1], blocking=False)
        on_launched()
        self.last_step_traced = True
        picks = self._read_picks(B)

        def token(row: int, sc: SamplingConfig, at: int) -> int:
            return picks[row].top1 if sc.temperature <= 0.0 else draw_token(self._pick(B, row, picks, sc), sc, at)

        out = []
        for lane, slot, _, at, _, sc, _ in rows:
            tokens, own = [token(lane, sc, at)], [lane]
            if drafts.get(lane) == tokens[0]:
                own.append(users + lane)
                tokens.append(token(own[1], sc, at + 1))
            self._state_of[slot] = states_out[own[-1]]
            self.drafts.commit(slot, at, B, own, tokens)
            out.append((tuple(tokens), int(lane in drafts)))
        return out

    def close(self) -> None:
        self.release_all_traces()
        if self._trace_arena is not None:
            self._trace_arena.release_hole_plugs()
