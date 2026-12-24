"""NemoChonkSpecRunner: Plain M=1 + Multi-Row Verify (M=2, M=4) + MTP-3 Draft Head on 4 Blackhole Chips.

All paths execute inside captured traces with ZERO host round trips per layer and ZERO allocations
under active traces:
  - `decode_m1`: 1-token full 72-sublayer K1 mega-trace (also saves post-final_norm h_norm -> h_norm_m1_buf)
  - `verify_m2`: 2-token full 72-sublayer K1 mega-trace (K=1 spec decode) + GDP snapshot[0]
  - `verify_m4`: 4-token full 72-sublayer K1 mega-trace (K=2 or K=3 spec decode) + GDP snapshots[0..2]
  - `mtp_step`:  1-token MTP-3 draft step (`mtp_layers.0` DSA + K1 MoE + shared lm_head)
  - `rollback_0..2`: traced on-device GDP state restore from snapshot `r` (~0.3 ms)
"""
from __future__ import annotations

import contextlib
import math
import struct
import os
import time
from itertools import accumulate
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import torch
import ttnn

from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
from ttmx.kernels.d3_ops import (
    MinPRow,
    NemoChonkClampedRelu2,
    NemoChonkLogitRow,
    NemoChonkShardArgmax,
    NemoChonkShardMinPFilter,
    decode_minp_rows,
)
from ttmx.kernels.k1_moe import NemoChonkFusedRouter
from ttmx.kernels.kv_block_copy import holds_rows
from ttmx.blocks.dsa import alloc_first_rows, alloc_lc1_scratch_bufs
from ttmx.backend.ttnn.lifecycle import TraceAllocationAuditor
from ttmx.backend.ttnn.trace_arena import corruptible_allocation_scope
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.moe import ShortcutMoETT
from ttmx.blocks.mtp import DRAFT_WINDOW, MTPHeadTT
from ttmx.blocks.ops import all_gather_tp, col_mapper, env_flag, exact_rmsnorm, rep_mapper, wide_read_tt
from ttmx.blocks.spec_sample import (
    candidates_suffice,
    coupled_draft,
    filter_logits_to_probs,
    sample_from_probs,
    verify_draft_sampled,
    verify_draft_sampled_sparse,
)
from ttmx.core.interfaces import SamplingConfig
from ttmx.models.nemochonk.traced_runner import _wide_write_inplace


class NemoChonkSpecRunner:
    def __init__(
        self,
        model: NemoChonkModelTT,
        mtp: MTPHeadTT,
        session,
        verify_widths: Tuple[int, ...] = (2, 4),
        max_seq_len: int = 2048,
        external_dsa_states: Optional[Dict[int, object]] = None,
        defer_trace_capture: bool = False,
    ):
        assert model.use_k1, "NemoChonkSpecRunner requires model loaded with use_k1=True"
        self.model = model
        self.mtp = mtp
        self.sess = session
        self.md = model.md
        self.rep = rep_mapper(self.md)
        self._am_comp = ttnn.ConcatMeshToTensor(self.md, dim=0)
        self._pos_h_cache: Dict[int, ttnn.Tensor] = {}
        self._pos_f_cache: Dict[int, ttnn.Tensor] = {}
        self.verify_widths = tuple(verify_widths)
        self.max_M = max(self.verify_widths) if self.verify_widths else 1
        self.max_seq_len = max_seq_len
        self._external_dsa_states = external_dsa_states
        self._defer_trace_capture = bool(defer_trace_capture)
        self._deferred_capture: Optional[dict] = None  # recapture_traces arguments, see capture_deferred_traces
        self._last_h_host = None
        self.persistent: FrozenSet[str] = frozenset()  # traces captured once at startup, protected by the trace arena
        session.assert_no_active_trace("NemoChonkSpecRunner.__init__")

        if external_dsa_states is not None:
            self.states = {}
            for blk in model.blocks:
                mi = blk.mixer_idx
                if blk.mixer_type == "M":
                    self.states[mi] = model.mixers[mi].init_state(include_legacy_conv=False)
                else:
                    self.states[mi] = external_dsa_states[mi]
        else:
            self.states = {
                blk.mixer_idx: model.mixers[blk.mixer_idx].init_state(include_legacy_conv=False) if blk.mixer_type == "M"
                else model.mixers[blk.mixer_idx].init_state(max_seq_len=max_seq_len, block_size=64, in_rows=env_flag("TTMX_ROW_POOL")) for blk in model.blocks}
        self.gdp_ids = [blk.mixer_idx for blk in model.blocks if blk.mixer_type == "M"]
        self.dsa_ids = [blk.mixer_idx for blk in model.blocks if blk.mixer_type == "*"]

        # Pre-allocate M=1 buffers (LC1 unified sparse top-2048 FP32-MQA is default; dense paged_sdpa is opt-in only!)
        self.use_paged_sdpa: bool = (os.environ.get("NEMOCHONK_EXPERIMENTAL_DENSE_PAGED_SDPA", "0") == "1")
        self.use_lc1_sparse: bool = not self.use_paged_sdpa
        self.use_fused_append: bool = self.use_lc1_sparse and env_flag("TTMX_LONE_FUSED_APPEND", default=True)
        self._first_block = 0 if external_dsa_states is None else 1  # block 0 of a shared pool is the padding block
        self._short_kv_len: Optional[int] = (2048 if (max_seq_len > 2048 and not self.use_paged_sdpa) else None)
        self._sparse_buckets: List[int] = [b for b in (8192, 32768, 65536, 131072) if b < max_seq_len] if self.use_lc1_sparse else []
        self._verify_max_len: int = min(max_seq_len, 33024) if self.use_lc1_sparse else max_seq_len
        self._verify_sparse_buckets: List[int] = [b for b in (8192,) if b < self._verify_max_len] if self.use_lc1_sparse else []
        mask_alloc_len = 32 if (self.use_paged_sdpa or self.use_lc1_sparse) else max_seq_len
        self.lc1_bufs: Dict[int, dict] = (
            {M: alloc_lc1_scratch_bufs(self.md, M, K=2048, layer_keys=self.dsa_ids) for M in (1, *self.verify_widths)}
            if self.use_lc1_sparse else {}
        )
        if holds_rows(self.states[self.dsa_ids[0]].k_cache_paged):
            if not self.use_fused_append:
                raise ValueError("TTMX_ROW_POOL needs TTMX_LONE_FUSED_APPEND and sparse attention: without them set TTMX_ROW_POOL=0 too")
            if self._short_kv_len is not None:
                first_rows = alloc_first_rows(self.md, self._short_kv_len)
                for bufs in self.lc1_bufs.values():
                    bufs["first_rows"] = first_rows
        self.tok_m1 = ttnn.from_torch(torch.zeros((1, 1), dtype=torch.int32), device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.pos_m1 = ttnn.from_torch(torch.zeros((1,), dtype=torch.int32), device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.pos_f_m1 = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._arange_m1 = ttnn.from_torch(torch.arange(mask_alloc_len, dtype=torch.float32).reshape(1, 1, 1, mask_alloc_len), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.mask_m1 = ttnn.from_torch(torch.full((1, 1, 1, mask_alloc_len), -1e9, dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        if self._short_kv_len is not None:
            sl = self._short_kv_len
            self._arange_m1_short = ttnn.from_torch(torch.arange(sl, dtype=torch.float32).reshape(1, 1, 1, sl), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
            self.mask_m1_short = ttnn.from_torch(torch.full((1, 1, 1, sl), -1e9, dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        else:
            self._arange_m1_short = None
            self.mask_m1_short = None
        self._mask_m1_pt = torch.full((1, 1, 1, mask_alloc_len), -1e9, dtype=torch.float32)
        self.streams_m1 = [
            ttnn.from_torch(
                torch.zeros((1, 1, 1, 3072), dtype=torch.float32), device=self.md,
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            for _ in range(3)
        ]
        self.h_norm_m1 = ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.logits_m1 = ttnn.from_torch(torch.zeros((1, 1, 1, 262144), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_mapper(self.md))
        self.am_idx_m1 = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.am_val_m1 = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.am_out_m1 = ttnn.empty([1, 1, 1, 16], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.minp_out_m1 = ttnn.empty([1, 1, 1, 256], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.am_k: Dict[int, NemoChonkShardArgmax] = {
            M: NemoChonkShardArgmax(self.md, vocab_shard=65536, rows=M, grid_x=8, grid_y=2)
            for M in (1, *self.verify_widths)
        }
        self._minp_margin = 5.5
        self.minp_k: Dict[int, NemoChonkShardMinPFilter] = {
            M: NemoChonkShardMinPFilter(self.md, vocab_shard=65536, rows=M, margin=self._minp_margin, grid_x=8, grid_y=2)
            for M in (1, *self.verify_widths)
        }

        self._logit_row_k = NemoChonkLogitRow()
        self._logit_row = ttnn.from_torch(
            torch.zeros(self._logit_row_k.shape, dtype=torch.float32), device=self.md, dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Shared K1 + D3-MoE L1 buffers per row width (1, 2, 4)
        first_moe = next(m for m in model.ffns.values() if isinstance(m, ShortcutMoETT))
        self.k1_bufs: Dict[int, dict] = {}
        self.cr2_dense_k: Dict[int, NemoChonkClampedRelu2] = {}
        self.cr2_dense_out: Dict[int, ttnn.Tensor] = {}
        for M in (1, *self.verify_widths):
            r_m, e_m = first_moe.get_k1_for_rows(M)
            sel_b, rw_b = r_m.alloc_outputs()
            h_b, out_b = e_m.alloc_buffers()
            self.k1_bufs[M] = {
                "scores": ttnn.empty([1, 1, M, first_moe.num_experts], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "keys": ttnn.empty([1, 1, M, first_moe.num_experts], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "sel": sel_b, "rw": rw_b, "h": h_b, "out": out_b,
                "rf_k": NemoChonkFusedRouter(self.md, num_experts=first_moe.num_experts, latent=768, top_k=first_moe.topk, rows=M, routed_scale=first_moe.routed_scale),
                "lat": ttnn.empty([1, 1, M, 768], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "su_in": ttnn.empty([1, 1, M, 4864 if getattr(model, "rep_shared_bfp8", False) else 1792], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "cr2_k": NemoChonkClampedRelu2(self.md, dim=4096 if getattr(model, "rep_shared_bfp8", False) else 1024, clamp_scale=first_moe.clamp_scale, grid_x=8, grid_y=4, out_fp32=True),
                "rnorm_k": NemoChonkWideRMSNorm(self.md, dim=768, rows=M, do_write=False, num_outs=1, eps=model.norm_eps, grid_x=8, grid_y=3, out_fp32=True),
            }
            self.cr2_dense_k[M] = NemoChonkClampedRelu2(self.md, dim=3072, clamp_scale=first_moe.clamp_scale, grid_x=8, grid_y=4)
            self.cr2_dense_out[M] = ttnn.empty([1, 1, M, 3072], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)
        if getattr(model, "rep_shared_bfp8", False):
            self.mtp_k1_bufs = dict(self.k1_bufs[1])
            self.mtp_k1_bufs["su_in"] = ttnn.empty([1, 1, 1, 1792], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)
            self.mtp_k1_bufs["cr2_k"] = NemoChonkClampedRelu2(self.md, dim=1024, clamp_scale=first_moe.clamp_scale, grid_x=8, grid_y=4, out_fp32=True)
        else:
            self.mtp_k1_bufs = self.k1_bufs[1]

        # Pre-allocate per-width verify buffers
        self.vbufs: Dict[int, dict] = {}
        first_dsa_st = self.states[self.dsa_ids[0]]
        if getattr(first_dsa_st, "page_table", None) is not None:
            num_kv_blocks = int(first_dsa_st.page_table.shape[1])
        else:
            num_kv_blocks = max(1, (self.max_seq_len + 63) // 64)
        self._num_kv_blocks = num_kv_blocks
        # Finding 3 fix: real mutable page table buffers for M=1 and verify widths M,
        # populated from KVBlockPool block_tables via set_block_table()!
        init_pt_1 = torch.arange(num_kv_blocks, dtype=torch.int32).reshape(1, num_kv_blocks)
        self._pt_m1 = ttnn.from_torch(
            init_pt_1, device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
        )
        self._last_block_table: Optional[Tuple[int, ...]] = None
        self._highest_block: List[int] = []  # per table entry: the highest block up to it
        for M in self.verify_widths:
            ar_v = torch.empty((1, M, 1, mask_alloc_len), dtype=torch.float32)
            base_ar = torch.arange(mask_alloc_len, dtype=torch.float32)
            for r in range(M):
                ar_v[0, r, 0, :] = base_ar - float(r)
            ar_v_short = None
            if self._short_kv_len is not None:
                sl = self._short_kv_len
                ar_v_short = torch.empty((1, M, 1, sl), dtype=torch.float32)
                base_ar_s = torch.arange(sl, dtype=torch.float32)
                for r in range(M):
                    ar_v_short[0, r, 0, :] = base_ar_s - float(r)
            self.vbufs[M] = {
                "toks": ttnn.from_torch(torch.zeros((1, M), dtype=torch.int32), device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep),
                "pos_list": [
                    ttnn.from_torch(torch.zeros((1,), dtype=torch.int32), device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
                    for _ in range(M)
                ],
                "pos_B": ttnn.from_torch(torch.zeros((M,), dtype=torch.int32), device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep),
                "pt_row": ttnn.from_torch(
                    init_pt_1.clone(),
                    device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
                ),
                "pt_B": ttnn.from_torch(
                    init_pt_1.repeat(M, 1),
                    device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
                ),
                "pos_f": ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep),
                "arange": ttnn.from_torch(ar_v, device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep),
                "mask": ttnn.from_torch(torch.full((1, M, 1, mask_alloc_len), -1e9, dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep),
                "mask_pt": torch.full((1, M, 1, mask_alloc_len), -1e9, dtype=torch.float32),
                "arange_short": ttnn.from_torch(ar_v_short, device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep) if ar_v_short is not None else None,
                "mask_short": ttnn.from_torch(torch.full((1, M, 1, self._short_kv_len), -1e9, dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep) if self._short_kv_len is not None else None,
                "streams": [
                    ttnn.from_torch(
                        torch.zeros((1, 1, M, 3072), dtype=torch.float32), device=self.md,
                        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
                        memory_config=(ttnn.DRAM_MEMORY_CONFIG if self._external_dsa_states is not None else ttnn.L1_MEMORY_CONFIG),
                    )
                    for _ in range(3)
                ],
                "h_norm": ttnn.from_torch(torch.zeros((1, 1, M, 3072), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep),
                "logits": ttnn.from_torch(torch.zeros((1, 1, M, 262144), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_mapper(self.md)),
                "am_idx": ttnn.from_torch(torch.zeros((1, 1, M, 1), dtype=torch.int32), device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep),
                "am_val": ttnn.from_torch(torch.zeros((1, 1, M, 1), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep),
                "am_out": ttnn.empty([1, 1, 1, 16], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "minp_out": ttnn.empty([1, 1, M, 256], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            }

        # Pre-allocate MTP buffers (MTP uses dense MQA up to 33K; adaptive guard falls back to plain >=32K)
        mtp_mask_len = 32 if self.use_paged_sdpa else min(max_seq_len, 33024)
        self._mtp_full_len: Optional[int] = (mtp_mask_len if (not self.use_paged_sdpa and max_seq_len > mtp_mask_len) else None)
        self.mtp_tok = ttnn.from_torch(torch.zeros((1, 1), dtype=torch.int32), device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.mtp_pos = ttnn.from_torch(torch.zeros((1,), dtype=torch.int32), device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.mtp_pos_f = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._arange_mtp_full = ttnn.from_torch(torch.arange(mtp_mask_len, dtype=torch.float32).reshape(1, 1, 1, mtp_mask_len), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.mtp_mask = ttnn.from_torch(torch.full((1, 1, 1, mtp_mask_len), -1e9, dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._mtp_mask_pt = torch.full((1, 1, 1, mtp_mask_len), -1e9, dtype=torch.float32)
        # Q4: Context-bucketed MTP ladder (2048, 8192) for dense path; paged SDPA is O(cur_pos) natively!
        self._mtp_buckets: List[int] = [] if self.use_paged_sdpa else [b for b in (2048, 8192) if b < mtp_mask_len]
        # Beyond the first tier a draft step attends to the last rows only, so that it costs the same at every position.
        self._mtp_window = None
        if DRAFT_WINDOW in self._mtp_buckets and env_flag("TTMX_DRAFT_WINDOW", default=True):
            self._mtp_buckets, self._mtp_window = [DRAFT_WINDOW], self.mtp.alloc_window()
        self._arange_mtp_b: Dict[int, ttnn.Tensor] = {}
        self._mtp_mask_b: Dict[int, ttnn.Tensor] = {}
        for b in self._mtp_buckets:
            self._arange_mtp_b[b] = ttnn.from_torch(
                torch.arange(b, dtype=torch.float32).reshape(1, 1, 1, b),
                device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
            )
            self._mtp_mask_b[b] = ttnn.from_torch(
                torch.full((1, 1, 1, b), -1e9, dtype=torch.float32),
                device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
            )
        self.mtp_h_in = ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.bfloat16), device=self.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.mtp_h_out = ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.bfloat16), device=self.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.mtp_logits = ttnn.from_torch(torch.zeros((1, 1, 1, 262144), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_mapper(self.md))
        self.mtp_am_idx = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.mtp_am_val = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        # Sampled requests draft with the target's noise (TTMX_COUPLED_DRAFTS); that needs candidates, not the argmax.
        self.coupled_drafts = env_flag("TTMX_COUPLED_DRAFTS")
        self.mtp_am_out = ttnn.empty([1, 1, 1, 256 if self.coupled_drafts else 16], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.k1_bufs[1]["am_k"] = (
            NemoChonkShardMinPFilter(self.md, vocab_shard=65536, rows=1, margin=self._minp_margin, grid_x=8, grid_y=2)
            if self.coupled_drafts else self.am_k[1]
        )
        self.k1_bufs[1]["mtp_am_out"] = self.mtp_am_out

        # Pre-allocated K2/D3 GDP L1 scratch buffers per width M (shared across all 32 GDP layers)
        self.use_d3_gdp = True
        self.k2_bufs: Dict[int, dict] = {}
        for M in (1, *self.verify_widths):
            self.k2_bufs[M] = {
                "q_c": ttnn.empty([1, 6, M, 128], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "k_c": ttnn.empty([1, 6, M * 3, 128], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "v_c": ttnn.empty([1, 6, M * 3, 64], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "k2_out": ttnn.empty([1, 6, M, 64], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "d3_norm": ttnn.empty([1, 1, M, 384], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            }
        # K2 snapshot tensors per GDP layer for verify rollback (row r in 0..max_M-2)
        n_snaps = max(self.max_M - 1, 1)
        self.gdp_snaps_S: Dict[int, object] = {
            mi: ttnn.from_torch(torch.zeros((n_snaps, 6, 128, 64), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
            for mi in self.gdp_ids
        }
        self.gdp_snaps_C: Dict[int, object] = {
            mi: ttnn.from_torch(torch.zeros((n_snaps, 6, 96, 32), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
            for mi in self.gdp_ids
        }

        # Pre-allocated D2 fused wide-residual + exact FP32 RMSNorm kernels & L1 buffers per width M
        self.use_d2 = True
        self.d2_k: Dict[int, dict] = {}
        for M in (1, *self.verify_widths):
            self.d2_k[M] = {
                "r1": NemoChonkWideRMSNorm(self.md, dim=3072, rows=M, do_write=False, num_outs=1, eps=model.norm_eps, out_fp32=True),
                "w1": NemoChonkWideRMSNorm(self.md, dim=3072, rows=M, do_write=True, num_outs=1, eps=model.norm_eps, out_fp32=True),
                "w2": NemoChonkWideRMSNorm(self.md, dim=3072, rows=M, do_write=True, num_outs=2, eps=model.norm_eps, out_fp32=True),
                "in0": ttnn.empty([1, 1, M, 3072], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "in1": ttnn.empty([1, 1, M, 3072], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            }

        # Pre-allocated device buffers for zero-D2H reset, prefix snapshot, and trace recapture (~2.9 MiB/chip)
        # Cloned from live sharded GDP states so MeshTensor logical shape & sharding match 100% identically!
        first_gdp_st = self.states[self.gdp_ids[0]]
        self._z0_S_dev = ttnn.clone(first_gdp_st.S)
        self._z0_cp_dev = ttnn.clone(first_gdp_st.conv_packed)
        self._snap_S = {mi: ttnn.clone(self.states[mi].S) for mi in self.gdp_ids}
        self._snap_cp = {mi: ttnn.clone(self.states[mi].conv_packed) for mi in self.gdp_ids}
        self._snap_tail3 = {
            mi: ttnn.zeros((1, 1, 32, 4224), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md)
            for mi in self.gdp_ids
        }
        self._snap_has_tail3 = False
        # Pre-warm CopyDeviceOperation program-cache entries before trace capture so
        # snapshot_gdp_on_device / restore_gdp_on_device never allocate under live traces.
        _mi0 = self.gdp_ids[0]
        ttnn.copy(self.states[_mi0].S, self._snap_S[_mi0])
        if self.states[_mi0].conv_packed is not None:
            ttnn.copy(self.states[_mi0].conv_packed, self._snap_cp[_mi0])
        ttnn.copy(self._snap_tail3[_mi0], self._snap_tail3[self.gdp_ids[-1]])
        self._recap_S = {mi: ttnn.clone(self.states[mi].S) for mi in self.gdp_ids}
        self._recap_cp = {mi: ttnn.clone(self.states[mi].conv_packed) for mi in self.gdp_ids}

        self._compile_all_traces()

    def _run_m1_graph(self, kv_len_limit: Optional[int] = None):
        m = self.model
        use_short = (kv_len_limit is not None and self._short_kv_len is not None and kv_len_limit <= self._short_kv_len)
        ar_buf = self._arange_m1_short if use_short else self._arange_m1
        mask_buf = self.mask_m1_short if use_short else self.mask_m1
        if (not self.use_paged_sdpa and not self.use_lc1_sparse) or (self.use_lc1_sparse and use_short):
            # On-device causal mask: 0.0 for k <= pos_f_m1, -1e9 for k > pos_f_m1 (eliminates 1.1 ms host mask tilize!)
            gt_m = ttnn.gt(ar_buf, self.pos_f_m1)
            ttnn.mul(gt_m, -1e9, output_tensor=mask_buf)
            gt_m.deallocate(True)

        emb_sh = ttnn.embedding(self.tok_m1, m.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
        for i in range(3):
            ttnn.copy(emb_fp32, self.streams_m1[i])
        emb_fp32.deallocate(True)

        if self.use_d2:
            dk = self.d2_k[1]
            r1, w1, w2, in0, in1 = dk["r1"], dk["w1"], dk["w2"], dk["in0"], dk["in1"]
            pending_delta = None
            pending_wfacs = None
            for blk in m.blocks:
                mi = blk.mixer_idx
                has_sc = (blk.ffn_type == "E")
                if pending_delta is None:
                    r1.run(self.streams_m1, m.attn_norm_w[mi], in0, m.attn_read_facs[mi])
                    if has_sc:
                        r1.run(self.streams_m1, m.sc_norm_w[blk.ffn_idx], in1, m.sc_read_facs[blk.ffn_idx])
                else:
                    if has_sc:
                        fi = blk.ffn_idx
                        w2.run(
                            self.streams_m1, m.attn_norm_w[mi], in0, m.attn_read_facs[mi],
                            delta=pending_delta, write_facs=pending_wfacs,
                            w1=m.sc_norm_w[fi], out1=in1, r1_facs=m.sc_read_facs[fi],
                        )
                    else:
                        w1.run(
                            self.streams_m1, m.attn_norm_w[mi], in0, m.attn_read_facs[mi],
                            delta=pending_delta, write_facs=pending_wfacs,
                        )
                    pending_delta.deallocate(False)
                    pending_delta = None

                if blk.mixer_type == "M":
                    if self.use_d3_gdp:
                        mixer_out = m.mixers[mi].forward_d3_inplace(in0, self.states[mi], 1, self.k2_bufs[1], save_snaps=False)
                    else:
                        mixer_out = m.mixers[mi].forward_k2_k3_inplace(in0, self.states[mi], 1, self.k2_bufs[1], save_snaps=False)
                else:
                    if self.use_lc1_sparse:
                        st = self.states[mi]
                        d_off = self._direct_row_offset_for_short(kv_len_limit) if use_short else None
                        mixer_out = m.mixers[mi].forward_sparse_decode_inplace(
                            in0, st.k_cache_paged, st.v_cache_paged, st.idx_k_cache_paged,
                            1, [self.pos_m1], [self._pt_m1], self.pos_m1, self._pt_m1,
                            self.lc1_bufs[1], kv_len_limit=kv_len_limit, layer_key=mi,
                            direct_mask_buf=(mask_buf if d_off is not None else None),
                            direct_row_offset=(d_off or 0),
                            fused_append=self.use_fused_append, first_block=self._first_block,
                        )
                    else:
                        mixer_out = m.mixers[mi].forward_decode_inplace(in0, self.states[mi], self.pos_m1, mask_buf, kv_len_limit=kv_len_limit, use_paged_sdpa=self.use_paged_sdpa)

                if blk.ffn_idx is not None:
                    fi = blk.ffn_idx
                    w1.run(
                        self.streams_m1, m.ffn_norm_w[fi], in0, m.ffn_read_facs[fi],
                        delta=mixer_out, write_facs=m.attn_write_facs[mi],
                    )
                    mixer_out.deallocate(False)
                    if blk.ffn_type == "-":
                        ffn_out = m.ffns[fi].forward(in0, cr2_k=self.cr2_dense_k[1], cr2_out=self.cr2_dense_out[1])
                    else:
                        ffn_out = m.ffns[fi].forward_k1_inplace(in0, in1, self.k1_bufs[1])
                    pending_delta = ffn_out
                    pending_wfacs = m.ffn_write_facs[fi]
                else:
                    pending_delta = mixer_out
                    pending_wfacs = m.attn_write_facs[mi]

            w1.run(
                self.streams_m1, m.final_norm_w, self.h_norm_m1, m.readout_facs,
                delta=pending_delta, write_facs=pending_wfacs,
            )
            pending_delta.deallocate(False)
            lg_sh = ttnn.linear(
                self.h_norm_m1, m.lm_head_w, dtype=ttnn.float32,
                program_config=m.pc_lm_head, compute_kernel_config=m.cfgs["hifi4_fp32"],
            )
        else:
            for blk in m.blocks:
                mi = blk.mixer_idx
                a_read = wide_read_tt(self.streams_m1, m.attn_read_facs[mi])
                attn_in = exact_rmsnorm(a_read, m.attn_norm_w[mi], m.norm_eps, out_dtype=ttnn.bfloat16)
                a_read.deallocate(True)

                shortcut_in = None
                if blk.ffn_type == "E":
                    fi = blk.ffn_idx
                    sc_read = wide_read_tt(self.streams_m1, m.sc_read_facs[fi])
                    shortcut_in = exact_rmsnorm(sc_read, m.sc_norm_w[fi], m.norm_eps, out_dtype=ttnn.bfloat16)
                    sc_read.deallocate(True)

                if blk.mixer_type == "M":
                    mixer_out = m.mixers[mi].forward_k2_k3_inplace(attn_in, self.states[mi], 1, self.k2_bufs[1], save_snaps=False)
                else:
                    mixer_out = m.mixers[mi].forward_decode_inplace(attn_in, self.states[mi], self.pos_m1, self.mask_m1)
                attn_in.deallocate(True)

                ws, rets = m.attn_write_facs[mi]
                _wide_write_inplace(self.streams_m1, mixer_out, ws, rets)
                mixer_out.deallocate(True)

                if blk.ffn_idx is not None:
                    fi = blk.ffn_idx
                    f_read = wide_read_tt(self.streams_m1, m.ffn_read_facs[fi])
                    ffn_in = exact_rmsnorm(f_read, m.ffn_norm_w[fi], m.norm_eps, out_dtype=ttnn.bfloat16)
                    f_read.deallocate(True)
                    if blk.ffn_type == "-":
                        ffn_out = m.ffns[fi].forward(ffn_in)
                        ffn_in.deallocate(True)
                    else:
                        ffn_out = m.ffns[fi].forward_k1_inplace(ffn_in, shortcut_in, self.k1_bufs[1])
                        ffn_in.deallocate(True); shortcut_in.deallocate(True)
                    ws_f, rets_f = m.ffn_write_facs[fi]
                    _wide_write_inplace(self.streams_m1, ffn_out, ws_f, rets_f)
                    ffn_out.deallocate(True)

            h_read = wide_read_tt(self.streams_m1, m.readout_facs)
            h_norm = exact_rmsnorm(h_read, m.final_norm_w, m.norm_eps, out_dtype=ttnn.bfloat16)
            h_read.deallocate(True)
            ttnn.copy(h_norm, self.h_norm_m1)
            lg_sh = ttnn.linear(
                h_norm, m.lm_head_w, dtype=ttnn.float32,
                program_config=m.pc_lm_head, compute_kernel_config=m.cfgs["hifi4_fp32"],
            )
            h_norm.deallocate(True)
        ttnn.copy(lg_sh, self.logits_m1)
        self.minp_k[1].run(lg_sh, self.minp_out_m1)
        lg_sh.deallocate(False)

    def _run_verify_M_graph(self, M: int, kv_len_limit: Optional[int] = None):
        m = self.model
        vb = self.vbufs[M]
        use_short = (kv_len_limit is not None and self._short_kv_len is not None and kv_len_limit <= self._short_kv_len)
        ar_buf = vb["arange_short"] if use_short else vb["arange"]
        mask_buf = vb["mask_short"] if use_short else vb["mask"]
        if (not self.use_paged_sdpa and not self.use_lc1_sparse) or (self.use_lc1_sparse and use_short):
            # On-device causal mask for all M rows (eliminates 1.1 ms host mask tilize!)
            gt_v = ttnn.gt(ar_buf, vb["pos_f"])
            ttnn.mul(gt_v, -1e9, output_tensor=mask_buf)
            gt_v.deallocate(True)

        emb_sh = ttnn.embedding(vb["toks"], m.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, M, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
        for i in range(3):
            ttnn.copy(emb_fp32, vb["streams"][i])
        emb_fp32.deallocate(True)

        if self.use_d2:
            dk = self.d2_k[M]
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
                    if self.use_d3_gdp:
                        mixer_out = m.mixers[mi].forward_d3_inplace(
                            in0, self.states[mi], M, self.k2_bufs[M],
                            save_snaps=True, snaps_S=self.gdp_snaps_S[mi], snaps_conv=self.gdp_snaps_C[mi],
                        )
                    else:
                        mixer_out = m.mixers[mi].forward_k2_k3_inplace(
                            in0, self.states[mi], M, self.k2_bufs[M],
                            save_snaps=True, snaps_S=self.gdp_snaps_S[mi], snaps_conv=self.gdp_snaps_C[mi],
                        )
                else:
                    if self.use_lc1_sparse:
                        st = self.states[mi]
                        d_off = self._direct_row_offset_for_short(kv_len_limit) if use_short else None
                        mixer_out = m.mixers[mi].forward_sparse_decode_inplace(
                            in0, st.k_cache_paged, st.v_cache_paged, st.idx_k_cache_paged,
                            M, vb["pos_list"], [vb["pt_row"]] * M, vb["pos_B"], vb["pt_B"],
                            self.lc1_bufs[M], kv_len_limit=kv_len_limit, layer_key=mi,
                            direct_mask_buf=(mask_buf if d_off is not None else None),
                            direct_row_offset=(d_off or 0),
                            fused_append=self.use_fused_append, first_block=self._first_block,
                        )
                    else:
                        mixer_out = m.mixers[mi].forward_verify_M_inplace(in0, self.states[mi], M, vb["pos_list"], mask_buf, kv_len_limit=kv_len_limit, use_paged_sdpa=self.use_paged_sdpa)

                if blk.ffn_idx is not None:
                    fi = blk.ffn_idx
                    w1.run(
                        vb["streams"], m.ffn_norm_w[fi], in0, m.ffn_read_facs[fi],
                        delta=mixer_out, write_facs=m.attn_write_facs[mi],
                    )
                    mixer_out.deallocate(False)
                    if blk.ffn_type == "-":
                        ffn_out = m.ffns[fi].forward(in0, cr2_k=self.cr2_dense_k[M], cr2_out=self.cr2_dense_out[M])
                    else:
                        ffn_out = m.ffns[fi].forward_k1_verify_M_inplace(in0, in1, M, self.k1_bufs[M])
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
        else:
            for blk in m.blocks:
                mi = blk.mixer_idx
                a_read = wide_read_tt(vb["streams"], m.attn_read_facs[mi])
                attn_in = exact_rmsnorm(a_read, m.attn_norm_w[mi], m.norm_eps, out_dtype=ttnn.bfloat16)
                a_read.deallocate(True)

                shortcut_in = None
                if blk.ffn_type == "E":
                    fi = blk.ffn_idx
                    sc_read = wide_read_tt(vb["streams"], m.sc_read_facs[fi])
                    shortcut_in = exact_rmsnorm(sc_read, m.sc_norm_w[fi], m.norm_eps, out_dtype=ttnn.bfloat16)
                    sc_read.deallocate(True)

                if blk.mixer_type == "M":
                    mixer_out = m.mixers[mi].forward_k2_k3_inplace(
                        attn_in, self.states[mi], M, self.k2_bufs[M],
                        save_snaps=True, snaps_S=self.gdp_snaps_S[mi], snaps_conv=self.gdp_snaps_C[mi],
                    )
                else:
                    mixer_out = m.mixers[mi].forward_verify_M_inplace(attn_in, self.states[mi], M, vb["pos_list"], vb["mask"])
                attn_in.deallocate(True)

                ws, rets = m.attn_write_facs[mi]
                _wide_write_inplace(vb["streams"], mixer_out, ws, rets)
                mixer_out.deallocate(True)

                if blk.ffn_idx is not None:
                    fi = blk.ffn_idx
                    f_read = wide_read_tt(vb["streams"], m.ffn_read_facs[fi])
                    ffn_in = exact_rmsnorm(f_read, m.ffn_norm_w[fi], m.norm_eps, out_dtype=ttnn.bfloat16)
                    f_read.deallocate(True)
                    if blk.ffn_type == "-":
                        ffn_out = m.ffns[fi].forward(ffn_in)
                        ffn_in.deallocate(True)
                    else:
                        ffn_out = m.ffns[fi].forward_k1_verify_M_inplace(ffn_in, shortcut_in, M, self.k1_bufs[M])
                        ffn_in.deallocate(True); shortcut_in.deallocate(True)
                    ws_f, rets_f = m.ffn_write_facs[fi]
                    _wide_write_inplace(vb["streams"], ffn_out, ws_f, rets_f)
                    ffn_out.deallocate(True)

            h_read = wide_read_tt(vb["streams"], m.readout_facs)
            h_norm = exact_rmsnorm(h_read, m.final_norm_w, m.norm_eps, out_dtype=ttnn.bfloat16)
            h_read.deallocate(True)
            ttnn.copy(h_norm, vb["h_norm"])
            lg_sh = ttnn.linear(
                h_norm, m.lm_head_w, dtype=ttnn.float32,
                program_config=m.pc_lm_head, compute_kernel_config=m.cfgs["hifi4_fp32"],
            )
            h_norm.deallocate(True)
        ttnn.copy(lg_sh, vb["logits"])
        self.minp_k[M].run(lg_sh, vb["minp_out"])
        lg_sh.deallocate(False)

    def _run_mtp_graph(self, kv_len_limit: Optional[int] = None):
        eff_lim = kv_len_limit if kv_len_limit is not None else self._mtp_full_len
        arange_t = self._arange_mtp_b[kv_len_limit] if kv_len_limit is not None else self._arange_mtp_full
        mask_t = self._mtp_mask_b[kv_len_limit] if kv_len_limit is not None else self.mtp_mask
        window = self._mtp_window if kv_len_limit is None else None
        if not self.use_paged_sdpa and window is None:
            gt_mtp = ttnn.gt(arange_t, self.mtp_pos_f)
            ttnn.mul(gt_mtp, -1e9, output_tensor=mask_t)
            gt_mtp.deallocate(True)
        self.mtp.forward_step_inplace(
            self.mtp_tok, self.mtp_h_in, self.mtp_pos, mask_t, self.mtp_k1_bufs,
            self.mtp_h_out, self.mtp_logits, self.mtp_am_idx, self.mtp_am_val,
            kv_len_limit=eff_lim, use_paged_sdpa=self.use_paged_sdpa, window=window,
        )
        # Chain mtp_h_out -> mtp_h_in on device (eliminates host D2H+tilize+H2D round-trip!)
        ttnn.copy(self.mtp_h_out, self.mtp_h_in)

    def _run_set_mtp_h_m1(self):
        ttnn.typecast(self.h_norm_m1, ttnn.bfloat16, output_tensor=self.mtp_h_in)

    def _run_set_mtp_h_verify(self, M: int, r: int):
        row = ttnn.slice(self.vbufs[M]["h_norm"], [0, 0, r, 0], [1, 1, r + 1, 3072])
        ttnn.typecast(row, ttnn.bfloat16, output_tensor=self.mtp_h_in)
        row.deallocate(True)

    def _run_rollback_graph(self, r: int):
        for mi in self.gdp_ids:
            st = self.states[mi]
            s_r = ttnn.slice(self.gdp_snaps_S[mi], [r, 0, 0, 0], [r + 1, 6, 128, 64])
            ttnn.copy(s_r, st.S); s_r.deallocate(False)
            c_r = ttnn.slice(self.gdp_snaps_C[mi], [r, 0, 0, 0], [r + 1, 6, 96, 32])
            ttnn.copy(c_r, st.conv_packed); c_r.deallocate(False)

    def _run_mtp_kv_only_graph(self):
        self.mtp.forward_kv_only_inplace(self.mtp_tok, self.mtp_h_in, self.mtp_pos)

    def run_all_graphs(self) -> None:
        """Run the graph of every trace this runner can capture, and what runs between traces. Dirties the states."""
        prev_bt, self._last_block_table = self._last_block_table, None  # short contexts away from the home blocks
        self.sess.check_health("spec_warmup_m1")
        self._run_m1_graph()
        if self._short_kv_len is not None:
            self._run_m1_graph(kv_len_limit=self._short_kv_len)
        for b in self._sparse_buckets:
            self._run_m1_graph(kv_len_limit=b)
        for M in self.verify_widths:
            self.sess.check_health(f"spec_warmup_m{M}")
            self._run_verify_M_graph(M, kv_len_limit=self._verify_max_len if self._verify_max_len < self.max_seq_len else None)
            if self._short_kv_len is not None:
                self._run_verify_M_graph(M, kv_len_limit=self._short_kv_len)
            for b in self._verify_sparse_buckets:
                self._run_verify_M_graph(M, kv_len_limit=b)
        self.sess.check_health("spec_warmup_mtp")
        self._run_mtp_graph()
        for b in self._mtp_buckets:
            self._run_mtp_graph(kv_len_limit=b)
        self._run_mtp_kv_only_graph()
        self._run_set_mtp_h_m1()
        for M in self.verify_widths:
            for r in range(M):
                self._run_set_mtp_h_verify(M, r)
        for r in range(max(self.max_M - 1, 1)):
            self._run_rollback_graph(r)
        if self._external_dsa_states is not None and self._short_kv_len is not None:
            # Warm the direct short-context path on the home blocks
            self._last_block_table = tuple(range(1, 33))
            self._run_m1_graph(kv_len_limit=self._short_kv_len)
            for M in self.verify_widths:
                self._run_verify_M_graph(M, kv_len_limit=self._short_kv_len)
        self._last_block_table = prev_bt
        ttnn.synchronize_device(self.md)

        # The row copy runs between traces, so it must be compiled before any is captured.
        self._read_logit_row(self.logits_m1, 0)
        for M in self.verify_widths:
            self._read_logit_row(self.vbufs[M]["logits"], 0)
        ttnn.synchronize_device(self.md)

    def _compile_all_traces(self):
        t0 = time.perf_counter()
        # 1. Warmup compile ALL graphs untraced
        self.run_all_graphs()

        # 2. Zero-trace allocation audit on M=2 verify (or first width)
        if self.verify_widths:
            M0 = self.verify_widths[0]
            v_lim0 = self._verify_max_len if self._verify_max_len < self.max_seq_len else None
            aud = TraceAllocationAuditor(self.sess, f"spec_verify_m{M0}", self._run_verify_M_graph)
            aud.check_op(f"verify_m{M0}", lambda: self._run_verify_M_graph(M0, kv_len_limit=v_lim0))
            audit_dir = Path(os.environ.get("TTMX_AUDIT_DIR", "/tmp/ttmx_audit"))
            rep = aud.finalize(audit_dir / f"alloc_audit_verify_m{M0}.json")
            print(f"[SpecRunner audit M={M0}] max_dram_delta={rep['max_dram_delta_per_bank']} "
                  f"max_l1_delta={rep['max_l1_delta_per_bank']} passed={rep['passed']}", flush=True)
            if not rep["passed"]:
                raise RuntimeError(f"Verify M={M0} audit FAILED: {rep}")

        # 3. Reset states, capture all traces cleanly (unless deferred for 8-slot shared-trace mode)
        self.reset_states()
        if self._defer_trace_capture:
            self.capture_s = round(time.perf_counter() - t0, 2)
            print(f"NemoChonkSpecRunner: warmed M=1, verify={self.verify_widths}, mtp, rollback (deferred capture) in {self.capture_s}s.", flush=True)
            return
        with self.sess.capture_trace("decode_m1", cq_id=0):
            self._run_m1_graph()
        if self._short_kv_len is not None:
            self.reset_states()
            with self.sess.capture_trace("decode_m1_short", cq_id=0):
                self._run_m1_graph(kv_len_limit=self._short_kv_len)
        for b in self._sparse_buckets:
            self.reset_states()
            with self.sess.capture_trace(f"decode_m1_b{b}", cq_id=0):
                self._run_m1_graph(kv_len_limit=b)
        for M in self.verify_widths:
            self.reset_states()
            with self.sess.capture_trace(f"verify_m{M}", cq_id=0):
                self._run_verify_M_graph(M, kv_len_limit=self._verify_max_len if self._verify_max_len < self.max_seq_len else None)
            if self._short_kv_len is not None:
                self.reset_states()
                with self.sess.capture_trace(f"verify_m{M}_short", cq_id=0):
                    self._run_verify_M_graph(M, kv_len_limit=self._short_kv_len)
            for b in self._verify_sparse_buckets:
                self.reset_states()
                with self.sess.capture_trace(f"verify_m{M}_b{b}", cq_id=0):
                    self._run_verify_M_graph(M, kv_len_limit=b)
        self.reset_states()
        with self.sess.capture_trace("mtp_step", cq_id=0):
            self._run_mtp_graph()
        for b in self._mtp_buckets:
            self.reset_states()
            with self.sess.capture_trace(f"mtp_step_b{b}", cq_id=0):
                self._run_mtp_graph(kv_len_limit=b)
        with self.sess.capture_trace("mtp_kv_only", cq_id=0):
            self._run_mtp_kv_only_graph()
        for M in self.verify_widths:
            for r in range(M):
                with self.sess.capture_trace(f"set_mtp_h_v{M}_{r}", cq_id=0):
                    self._run_set_mtp_h_verify(M, r)
        for r in range(max(self.max_M - 1, 1)):
            with self.sess.capture_trace(f"rollback_{r}", cq_id=0):
                self._run_rollback_graph(r)

        self.reset_states()
        self.capture_s = round(time.perf_counter() - t0, 2)
        print(f"NemoChonkSpecRunner: captured M=1, verify={self.verify_widths}, mtp, rollback in {self.capture_s}s.", flush=True)

    def _direct_row_offset_for_short(self, kv_len_limit: Optional[int]) -> Optional[int]:
        """First pool row of the request's first 2,048 positions if they sit in the home blocks, else None (gather).

        The home blocks are 1..32: a request that starts on an idle pool gets the lowest free run, so they are never
        reserved. Traces and programs hold this offset, so no other one is used: it would compile while traces are live.
        """
        if self._external_dsa_states is None:
            return 0
        bt = self._last_block_table
        if not bt or kv_len_limit is None:
            return None
        st0 = self.states[self.dsa_ids[0]]
        bs = int(st0.block_size)
        n = int(kv_len_limit) // bs
        if any(block != 1 + i for i, block in enumerate(bt[:n])) or n >= int(st0.k_cache_paged.shape[0]):
            return None
        return bs

    def _short_trace(self, base: str) -> str:
        """Name of a trace of the tier up to 2,048 tokens for the current block table."""
        direct = self._direct_row_offset_for_short(self._short_kv_len) is not None
        return f"{base}_short" if direct else f"{base}_short_gather"

    def _release_own_traces(self) -> None:
        """Release the solo traces captured on demand; persistent solo traces and m3a_batched_* traces stay."""
        for name in list(self.sess._captured_traces.keys()):
            if not name.startswith("m3a_batched_") and name not in self.persistent:
                self.sess.release_trace(name)

    def persistent_traces(self) -> List[Tuple[str, Callable[[], None]]]:
        """(name, graph) of the traces a request up to 2,048 tokens needs, for one capture that lasts.

        Call with the home blocks bound. The graphs write to dummy positions; call `reset_states` after the capture.
        """
        if self._short_kv_len is None:
            return []
        if self._direct_row_offset_for_short(self._short_kv_len) is None:
            raise RuntimeError("persistent solo traces must be captured on the home blocks")
        self._write_dummy_inputs()
        return self._trace_plan(need_short=True, cur_end=0, with_m1=True, capture_mtp_kv_only=True)

    def _rows_needed(self, end: int, strict: bool = True) -> int:
        """How many rows of the shared index-key pool must be scored to cover positions 0..end-1.

        A tier of b rows scores the pool's first b rows only, and the top-k kernel takes the scores of block 0 for any
        block above them, without an error. So the highest block in use decides, not the position. With `strict` the
        block table must reach `end`; otherwise the table's last block stands in for the positions after it.
        """
        if self._external_dsa_states is None:
            return end
        top = self._highest_block
        if not top:
            if strict:
                raise RuntimeError("a decode step needs a block table")
            return end
        bs = int(self.states[self.dsa_ids[0]].block_size)
        blocks = (end + bs - 1) // bs
        if strict and blocks > len(top):
            raise RuntimeError(f"position {end - 1} is beyond the block table ({len(top)} blocks)")
        return (top[min(blocks, len(top)) - 1] + 1) * bs if blocks else 0

    @property
    def _verify_rows(self) -> Optional[int]:
        """Rows the full-length verify trace scores, None for the whole pool."""
        return self._verify_max_len if self._verify_max_len < self.max_seq_len else None

    def can_verify(self, pos: int) -> bool:
        """Whether verify steps can run at `pos`, with a margin of one block."""
        if pos >= self._verify_max_len - 64:
            return False
        return self._verify_rows is None or self._rows_needed(pos + 65, strict=False) <= self._verify_rows

    def _tier_trace(self, base: str, end: int, full_rows: Optional[int]) -> str:
        """Name of the live trace of `base` for a step that ends at `end`; the full-length one if no tier is live."""
        live = self.sess._captured_traces
        if self._short_kv_len is not None and end <= self._short_kv_len and self._short_trace(base) in live:
            return self._short_trace(base)  # finds every row through the block table and scores nothing
        rows = self._rows_needed(end)
        for b in self._sparse_buckets:
            if rows <= b and f"{base}_b{b}" in live:
                return f"{base}_b{b}"
        if full_rows is not None and rows > full_rows:
            raise RuntimeError(f"{base} scores {full_rows} rows of the pool, this step needs {rows}")
        return base

    def set_block_table(self, block_table: Sequence[int]) -> None:
        """Bind a real physical block_table from KVBlockPool into solo M=1, verify M, and prefill states.

        Allocation-free H2D into pre-allocated _pt_m1 / vbufs[M][pt_row, pt_B] buffers so solo
        speculation works with any non-empty pool and hands off seamlessly on demotion to batched.
        """
        bt_key = tuple(int(x) for x in block_table[: self._num_kv_blocks])
        for mi in self.dsa_ids:
            self.states[mi].block_table = bt_key
        if self._last_block_table == bt_key:
            return
        row = torch.zeros((1, self._num_kv_blocks), dtype=torch.int32)
        if bt_key:
            row[0, : len(bt_key)] = torch.tensor(bt_key, dtype=torch.int32)
        rh = ttnn.from_torch(row, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(rh, self._pt_m1)
        for M, vb in self.vbufs.items():
            ttnn.copy_host_to_device_tensor(rh, vb["pt_row"])
            rb = ttnn.from_torch(row.repeat(M, 1), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
            ttnn.copy_host_to_device_tensor(rb, vb["pt_B"])
        self._last_block_table = bt_key
        self._highest_block = list(accumulate(bt_key, max))

    def reset_states(self):
        self.drop_deferred_traces()
        for mi in self.gdp_ids:
            st = self.states[mi]
            st.pos = 0
            ttnn.copy(self._z0_S_dev, st.S)
            if st.conv_packed is not None:
                ttnn.copy(self._z0_cp_dev, st.conv_packed)
            if getattr(st, "conv_tail3_rm", None) is not None:
                if not getattr(st, "_tail3_borrowed", False):
                    st.conv_tail3_rm.deallocate(True)
                st.conv_tail3_rm = None
                st._tail3_borrowed = False
        for mi in self.dsa_ids:
            st = self.states[mi]
            st.cur_len = 0
            st._host_synced_len = 0
            if getattr(st, "_k_dev_chunks", None):
                for t in st._k_dev_chunks:
                    t.deallocate(True)
                st._k_dev_chunks = []
            if getattr(st, "_v_dev_chunks", None):
                for t in st._v_dev_chunks:
                    t.deallocate(True)
                st._v_dev_chunks = []
            if getattr(st, "_ik_dev_chunks", None):
                for t in st._ik_dev_chunks:
                    t.deallocate(True)
                st._ik_dev_chunks = []
        self._mask_m1_pt.fill_(-1e9)
        self._mtp_mask_pt.fill_(-1e9)
        for M in self.verify_widths:
            self.vbufs[M]["mask_pt"].fill_(-1e9)
        self.mtp.reset_state()

    def snapshot_gdp_on_device(self, states: Optional[Dict[int, object]] = None) -> None:
        """Copy all 32 GDP (S, conv_packed, conv_tail3_rm) states, by default this runner's, into pre-allocated device snapshot buffers (zero D2H, zero alloc)."""
        has_tail3 = True
        for mi in self.gdp_ids:
            st = (states or self.states)[mi]
            ttnn.copy(st.S, self._snap_S[mi])
            if st.conv_packed is not None:
                ttnn.copy(st.conv_packed, self._snap_cp[mi])
            if getattr(st, "conv_tail3_rm", None) is not None:
                if st.conv_tail3_rm is not self._snap_tail3[mi]:
                    ttnn.copy(st.conv_tail3_rm, self._snap_tail3[mi])
            else:
                has_tail3 = False
        self._snap_has_tail3 = has_tail3

    def restore_gdp_on_device(self, length: int) -> None:
        """Restore all 32 GDP (S, conv_packed, conv_tail3_rm) states from pre-allocated device snapshot buffers (zero alloc)."""
        for mi in self.gdp_ids:
            st = self.states[mi]
            st.pos = length
            if self._snap_has_tail3:
                self.borrow_tail(st, mi)
            else:
                self._drop_tail(st)
            ttnn.copy(self._snap_S[mi], st.S)
            if st.conv_packed is not None:
                ttnn.copy(self._snap_cp[mi], st.conv_packed)

    @staticmethod
    def _drop_tail(st) -> None:
        if getattr(st, "conv_tail3_rm", None) is not None and not getattr(st, "_tail3_borrowed", False):
            st.conv_tail3_rm.deallocate(True)
        st.conv_tail3_rm = None
        st._tail3_borrowed = False

    def borrow_tail(self, st, layer: int) -> None:
        """Let a GDP state use the snapshot buffer as its conv history until its next chunk brings a new one."""
        self._drop_tail(st)
        st.conv_tail3_rm = self._snap_tail3[layer]
        st._tail3_borrowed = True

    def _trace_plan(
        self,
        *,
        need_short: bool,
        cur_end: Optional[int],
        capture_spec: bool = True,
        include_verify_m2: bool = True,
        verify_widths_override: Optional[Tuple[int, ...]] = None,
        capture_mtp_kv_only: bool = False,
        with_m1: bool = False,
    ) -> List[Tuple[str, Callable[[], None]]]:
        """(name, graph) of the traces to have after a prompt of `cur_end` tokens (None: all tiers).

        Only the one tier reachable from `cur_end` is included. Up to 16K tokens decode uses verify and MTP, so the
        1-row trace is left to the first `step_m1`, unless `with_m1`.
        """
        need_short = need_short and self._short_kv_len is not None
        plan: List[Tuple[str, Callable[[], None]]] = []

        def add(name: str, graph: Callable[..., None], *args: int, **kw: Optional[int]) -> None:
            plan.append((name, lambda: graph(*args, **kw)))

        def fits(b: int, margin: int) -> bool:
            return cur_end is None or self._rows_needed(cur_end + margin, strict=False) < b

        sparse = [b for b in self._sparse_buckets if fits(b, 64)]
        if cur_end is not None and sparse:
            sparse = [] if need_short else sparse[:1]
        need_verify = capture_spec and (cur_end is None or self.can_verify(cur_end))
        if with_m1 or not (need_verify and cur_end is not None and cur_end < 16384):
            if cur_end is None or (not need_short and (not sparse or not fits(sparse[-1], 512))):
                add("decode_m1", self._run_m1_graph)
            if need_short:
                add(self._short_trace("decode_m1"), self._run_m1_graph, kv_len_limit=self._short_kv_len)
            for b in sparse:
                add(f"decode_m1_b{b}", self._run_m1_graph, kv_len_limit=b)
        if verify_widths_override is not None:
            widths = [M for M in self.verify_widths if M in verify_widths_override]
        else:
            widths = [M for M in self.verify_widths if cur_end is None or include_verify_m2 or M == max(self.verify_widths)]
        if need_verify:
            verify_sparse = [b for b in self._verify_sparse_buckets if fits(b, 64)]
            full = self._verify_max_len if self._verify_max_len < self.max_seq_len else None
            for M in widths:
                if need_short:
                    add(self._short_trace(f"verify_m{M}"), self._run_verify_M_graph, M, kv_len_limit=self._short_kv_len)
                elif cur_end is not None and verify_sparse and fits(verify_sparse[0], 512):
                    add(f"verify_m{M}_b{verify_sparse[0]}", self._run_verify_M_graph, M, kv_len_limit=verify_sparse[0])
                else:
                    add(f"verify_m{M}", self._run_verify_M_graph, M, kv_len_limit=full)
                    for b in verify_sparse:
                        add(f"verify_m{M}_b{b}", self._run_verify_M_graph, M, kv_len_limit=b)
        if capture_spec:
            mtp_buckets = [b for b in self._mtp_buckets if cur_end is None or cur_end < b - 64]
            if cur_end is None or not mtp_buckets:
                add("mtp_step", self._run_mtp_graph)
            for b in mtp_buckets if cur_end is None else mtp_buckets[:1]:
                add(f"mtp_step_b{b}", self._run_mtp_graph, kv_len_limit=b)
            if cur_end is None or capture_mtp_kv_only:
                add("mtp_kv_only", self._run_mtp_kv_only_graph)
            for M in widths:
                for r in range(M):
                    add(f"set_mtp_h_v{M}_{r}", self._run_set_mtp_h_verify, M, r)
            for r in range(max(widths, default=1) - 1):  # M rows need rollback to rows 0..M-2
                add(f"rollback_{r}", self._run_rollback_graph, r)
        return plan

    def _write_dummy_inputs(self) -> None:
        """Point every position input at the last, reserved positions, so that captured graphs touch no live KV."""
        dummy_pos = self.max_seq_len - max(self.max_M, 4)
        ttnn.copy_host_to_device_tensor(self._get_pos_h(dummy_pos), self.pos_m1)
        ttnn.copy_host_to_device_tensor(self._get_pos_f(dummy_pos), self.pos_f_m1)
        ttnn.copy_host_to_device_tensor(self._get_pos_h(dummy_pos), self.mtp_pos)
        ttnn.copy_host_to_device_tensor(self._get_pos_f(dummy_pos), self.mtp_pos_f)
        for M in self.verify_widths:
            vb = self.vbufs[M]
            ttnn.copy_host_to_device_tensor(self._get_pos_f(dummy_pos), vb["pos_f"])
            for r in range(M):
                ttnn.copy_host_to_device_tensor(self._get_pos_h(dummy_pos + r), vb["pos_list"][r])
            pb_h = ttnn.from_torch(torch.tensor([dummy_pos + r for r in range(M)], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
            ttnn.copy_host_to_device_tensor(pb_h, vb["pos_B"])

    def recapture_traces(self, preserve_state: bool = True, need_short: bool = True, cur_end: Optional[int] = None, **plan) -> float:
        """Capture the traces of `_trace_plan` that are not live, and return the seconds this took (0 if all are).

        With `preserve_state` the 32 GDP states are saved and restored on the device; KV is safe because the captured
        graphs write to reserved positions only.
        """
        t0 = time.perf_counter()
        if self.sess._capturing_trace_id is not None:
            raise RuntimeError("HARD GUARD: 'recapture_traces' called while trace capture is OPEN!")
        live = self.sess._captured_traces
        on_demand = [k for k in live if not k.startswith("m3a_batched_") and k not in self.persistent]
        if on_demand:
            raise RuntimeError(f"HARD GUARD: 'recapture_traces' called while solo trace(s) {sorted(on_demand)} are active!")
        missing = [(k, g) for k, g in self._trace_plan(need_short=need_short, cur_end=cur_end, **plan) if k not in live]
        if not missing:
            return 0.0
        if preserve_state:
            for mi in self.gdp_ids:
                st = self.states[mi]
                ttnn.copy(st.S, self._recap_S[mi])
                if st.conv_packed is not None:
                    ttnn.copy(st.conv_packed, self._recap_cp[mi])
        self._write_dummy_inputs()
        for name, graph in missing:
            with self.sess.capture_trace(name, cq_id=0):
                graph()
        if preserve_state:
            for mi in self.gdp_ids:
                st = self.states[mi]
                ttnn.copy(self._recap_S[mi], st.S)
                if st.conv_packed is not None:
                    ttnn.copy(self._recap_cp[mi], st.conv_packed)
        ttnn.synchronize_device(self.md)
        return time.perf_counter() - t0

    def set_last_h(self, h_norm: torch.Tensor) -> None:
        """Put the prompt's last hidden state [1, 1, 1, 3072] where the first draft reads it."""
        dt = self.h_norm_m1.dtype
        self._last_h_host = ttnn.from_torch(
            h_norm.float() if dt == ttnn.float32 else h_norm.to(torch.bfloat16),
            dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
        )
        ttnn.copy_host_to_device_tensor(self._last_h_host, self.h_norm_m1)

    def capture_deferred_traces(self) -> float:
        """Capture the traces that `prefill_chunked_suffix(defer_recapture=True)` left out; return the seconds."""
        deferred, self._deferred_capture = self._deferred_capture, None
        if deferred is None:
            return 0.0
        seconds = self.recapture_traces(preserve_state=True, **deferred)
        if self._last_h_host is not None:  # captured graphs may have written h_norm_m1
            ttnn.copy_host_to_device_tensor(self._last_h_host, self.h_norm_m1)
        return seconds

    def drop_deferred_traces(self) -> None:
        self._deferred_capture = None
        self._last_h_host = None

    def _capture_after(self, cur_end: int, **plan) -> Dict[str, object]:
        """`recapture_traces` arguments after a prompt that ends at `cur_end`."""
        need_short = self._short_kv_len is not None and cur_end < self._short_kv_len - 128
        return dict(need_short=need_short, cur_end=cur_end, **plan)

    def prefill_from_traces(self, traced, token_ids: List[int], *, draft_rows: bool, logit_rows: int = 1, **plan) -> Tuple[torch.Tensor, torch.Tensor]:
        """A whole short prompt through `traced` (`TracedPrefill`); returns (logits, last hidden state). As with
        `prefill_chunked_suffix(defer_recapture=True)`, call `capture_deferred_traces` before the next step."""
        self._release_own_traces()
        self.drop_deferred_traces()
        n = len(token_ids)
        blocks = self._last_block_table or range(self._num_kv_blocks)
        drafts = (self.mtp.k_cache_paged, self.mtp.v_cache_paged, range(self._num_kv_blocks)) if draft_rows else None
        logits = traced.prefill(token_ids, blocks, drafts, logit_rows)
        for mi in self.gdp_ids:
            self._drop_tail(self.states[mi])
            self.states[mi].pos = n
        for mi in self.dsa_ids:
            self.states[mi].cur_len = n
        self._deferred_capture = self._capture_after(n, **plan)
        return logits, traced.read_last_h()

    def prefill_chunked_suffix(
        self,
        token_ids: List[int],
        mtp_next_tokens: Optional[List[int]] = None,
        chunk_size: int = 2048,
        return_last_h_norm: bool = True,
        compute_logits: bool = False,
        aligned_wy_split: bool = True,
        timers: Optional[Dict[str, float]] = None,
        snapshot_gdp: bool = False,
        pad_to_prepared_ladder: bool = False,
        moe_shape_log: Optional[List] = None,
        capture_spec: bool = True,
        skip_recapture: bool = False,
        defer_recapture: bool = False,
        verify_widths_override: Optional[Tuple[int, ...]] = None,
        capture_mtp_kv_only: bool = False,
        post_prefill_verify_cb=None,
        logit_rows: int = 1,
    ):
        """Run untraced `prefill_chunked` into this runner's live states, then recapture traces.

        Safe against the allocation-under-trace hang class: releases all active traces first,
        runs `prefill_chunked` (which allocates/frees chunk temporaries cleanly), then recaptures
        traces while preserving all GDP/DSA/MTP state. With `defer_recapture` the caller gets the first token before
        that, and must call `capture_deferred_traces` before the next step.
        """
        from ttmx.models.nemochonk.prefill import prefill_chunked

        self._release_own_traces()
        self.drop_deferred_traces()
        pf_scope = corruptible_allocation_scope(self.md, ttnn) if self.sess._captured_traces else contextlib.nullcontext()
        try:
            with pf_scope:
                res = prefill_chunked(
                    self.model,
                    token_ids,
                    self.states,
                    chunk_size=chunk_size,
                    session=self.sess,
                    sync_final_device_state=True,
                    use_k3=True,
                    aligned_wy_split=aligned_wy_split,
                    mtp_head=self.mtp if mtp_next_tokens is not None else None,
                    mtp_next_tokens=mtp_next_tokens,
                    return_last_h_norm=return_last_h_norm,
                    compute_logits=compute_logits,
                    timers=timers,
                    pad_to_prepared_ladder=pad_to_prepared_ladder,
                    moe_shape_log=moe_shape_log,
                    logit_rows=logit_rows,
                )
            if return_last_h_norm:
                last_logits, last_h_norm_pt = res
            else:
                last_logits, last_h_norm_pt = res, None
            if snapshot_gdp:
                self.snapshot_gdp_on_device()
            for mi in self.gdp_ids if not skip_recapture else ():  # without a recapture the prompt goes on
                st_g = self.states[mi]
                if getattr(st_g, "conv_tail3_rm", None) is not None:
                    if not getattr(st_g, "_tail3_borrowed", False):
                        st_g.conv_tail3_rm.deallocate(True)
                    st_g.conv_tail3_rm = None
                    st_g._tail3_borrowed = False
            if post_prefill_verify_cb is not None:
                post_prefill_verify_cb()
        finally:
            if skip_recapture:
                recap_s = 0.0
            else:
                cur_end = self.states[self.dsa_ids[0]].cur_len
                capture = self._capture_after(
                    cur_end, capture_spec=capture_spec, verify_widths_override=verify_widths_override,
                    capture_mtp_kv_only=capture_mtp_kv_only,
                )
                if defer_recapture:
                    self._deferred_capture, recap_s = capture, 0.0
                else:
                    recap_s = self.recapture_traces(preserve_state=True, **capture)
        if compute_logits:
            return last_logits, last_h_norm_pt, recap_s
        return last_h_norm_pt, recap_s

    def _get_pos_h(self, pos: int):
        t = self._pos_h_cache.get(pos)
        if t is None:
            t = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
            self._pos_h_cache[pos] = t
        return t

    def _get_pos_f(self, pos: int):
        t = self._pos_f_cache.get(pos)
        if t is None:
            t = ttnn.from_torch(torch.tensor([[[[float(pos)]]]], dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
            self._pos_f_cache[pos] = t
        return t

    def _read_logit_row(self, logits, row: int) -> torch.Tensor:
        """One row [V] of the last step's logits: 256 KB per chip instead of the whole 8 MB tile row."""
        self._logit_row_k.run(logits, row, self._logit_row)
        return torch.cat([ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(self._logit_row)]).float()

    def _read_picks(self, minp_out, M: int) -> List[MinPRow]:
        raw = ttnn.to_torch(minp_out, mesh_composer=self._am_comp).reshape(4, M, 256).to(torch.int64).tolist()
        return decode_minp_rows(raw, M, self._minp_margin)

    def _row_reader(
        self, rows: List[MinPRow], logits, sampling: SamplingConfig
    ) -> Callable[[int], Tuple[str, object]]:
        """read(r): what row r needs to pick its token, ("sparse", (ids, logits)) or ("dense", logits [V]).

        Dense rows are read from the device when asked for, so a verify step pays only for the rows it gets to."""
        def read(r: int) -> Tuple[str, object]:
            if not rows[r].overflow and candidates_suffice(rows[r].values, sampling, self._minp_margin):
                return "sparse", (rows[r].ids, rows[r].values)
            return "dense", self._read_logit_row(logits, r)
        return read

    def _live_mtp_tier(self, pos: int) -> str:
        live = self.sess._captured_traces
        return next((f"mtp_step_b{b}" for b in self._mtp_buckets if pos < b and f"mtp_step_b{b}" in live), "mtp_step")

    def step_m1(self, token_id: int, pos: int, return_logits: bool = False, return_minp: bool = False,
                sampling: Optional[SamplingConfig] = None):
        """One plain step. Returns (argmax, None), or as second value the logits [V] (`return_logits`), the candidates
        (`return_minp`), or a `_row_reader` for a request with `sampling`."""
        th = ttnn.from_torch(torch.tensor([[token_id]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(th, self.tok_m1)
        ttnn.copy_host_to_device_tensor(self._get_pos_h(pos), self.pos_m1)
        ttnn.copy_host_to_device_tensor(self._get_pos_f(pos), self.pos_f_m1)

        t_name = self._tier_trace("decode_m1", pos + 1, None)
        if t_name not in self.sess._captured_traces:
            self._release_own_traces()
            need_s = (self._short_kv_len is not None) and (pos < self._short_kv_len - 128)
            self.recapture_traces(preserve_state=True, need_short=need_s, cur_end=pos, capture_spec=False)
            ttnn.copy_host_to_device_tensor(th, self.tok_m1)
            ttnn.copy_host_to_device_tensor(self._get_pos_h(pos), self.pos_m1)
            ttnn.copy_host_to_device_tensor(self._get_pos_f(pos), self.pos_f_m1)
            t_name = self._tier_trace("decode_m1", pos + 1, None)
        self.sess.execute_trace(t_name, cq_id=0, blocking=False)

        if return_logits:
            shards = [ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(self.logits_m1)]
            logits = torch.cat(shards, dim=-1)
            return int(logits.argmax().item()), logits

        row = self._read_picks(self.minp_out_m1, 1)[0]
        if sampling is not None:
            return row.top1, self._row_reader([row], self.logits_m1, sampling)
        if return_minp:
            if row.overflow:
                return row.top1, ("dense", self._read_logit_row(self.logits_m1, 0))
            return row.top1, ("sparse", (row.ids, row.values))
        return row.top1, None

    def step_verify_M(
        self,
        token_ids: List[int],
        start_pos: int,
        M: int,
        return_logits: bool = False,
        return_minp: bool = False,
        sampling: Optional[SamplingConfig] = None,
    ) -> Tuple[List[int], Optional[object]]:
        assert len(token_ids) == M and M in self.vbufs
        vb = self.vbufs[M]
        th = ttnn.from_torch(torch.tensor([token_ids], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(th, vb["toks"])
        ttnn.copy_host_to_device_tensor(self._get_pos_f(start_pos), vb["pos_f"])
        for r in range(M) if not self.use_fused_append else ():  # the fused append reads pos_B
            ttnn.copy_host_to_device_tensor(self._get_pos_h(start_pos + r), vb["pos_list"][r])
        pb_h = ttnn.from_torch(torch.tensor([start_pos + r for r in range(M)], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(pb_h, vb["pos_B"])

        t_name = self._tier_trace(f"verify_m{M}", start_pos + M, self._verify_rows)
        if t_name not in self.sess._captured_traces:
            self._release_own_traces()
            need_s = (self._short_kv_len is not None) and (start_pos + M <= self._short_kv_len - 128)
            self.recapture_traces(
                preserve_state=True, need_short=need_s, cur_end=start_pos,
                capture_spec=True, include_verify_m2=(M == 2),
            )
            ttnn.copy_host_to_device_tensor(th, vb["toks"])
            ttnn.copy_host_to_device_tensor(self._get_pos_f(start_pos), vb["pos_f"])
            for r in range(M) if not self.use_fused_append else ():
                ttnn.copy_host_to_device_tensor(self._get_pos_h(start_pos + r), vb["pos_list"][r])
            ttnn.copy_host_to_device_tensor(pb_h, vb["pos_B"])
            t_name = self._tier_trace(f"verify_m{M}", start_pos + M, self._verify_rows)
        self.sess.execute_trace(t_name, cq_id=0, blocking=False)

        if return_logits:
            shards = [ttnn.to_torch(d)[0, 0, :M, :].float() for d in ttnn.get_device_tensors(vb["logits"])]
            logits = torch.cat(shards, dim=-1)  # [M, 262144]
            top1s = [int(logits[r].argmax().item()) for r in range(M)]
            return top1s, logits

        rows = self._read_picks(vb["minp_out"], M)
        top1s = [row.top1 for row in rows]
        if sampling is not None:
            return top1s, self._row_reader(rows, vb["logits"], sampling)
        if return_minp:
            if any(row.overflow for row in rows):
                return top1s, ("dense", torch.stack([self._read_logit_row(vb["logits"], r) for r in range(M)]))
            return top1s, ("sparse", [(row.ids, row.values) for row in rows])
        return top1s, None

    def rollback_gdp(self, row_idx: int):
        self.sess.execute_trace(f"rollback_{row_idx}", cq_id=0, blocking=False)

    def _set_mtp_h_from_m1(self):
        self._run_set_mtp_h_m1()  # one launch into a fixed buffer: no trace, and nothing allocated

    def _set_mtp_h_from_verify(self, M: int, row_idx: int):
        self.sess.execute_trace(f"set_mtp_h_v{M}_{row_idx}", cq_id=0, blocking=False)

    def _chain_mtp_h(self):
        # Already chained on-device at the end of mtp_step trace!
        pass

    def step_mtp_kv_only(self, token_id: int, mtp_pos: int) -> None:
        """Fast traced MTP KV-only update for short-prompt prefill (~0.25 ms, zero attn/MoE/lm_head)."""
        th = ttnn.from_torch(torch.tensor([[token_id]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(th, self.mtp_tok)
        ttnn.copy_host_to_device_tensor(self._get_pos_h(mtp_pos), self.mtp_pos)
        if "mtp_kv_only" not in self.sess._captured_traces:
            with self.sess.capture_trace("mtp_kv_only", cq_id=0):  # writes the row that the replay writes again
                self._run_mtp_kv_only_graph()
        self.sess.execute_trace("mtp_kv_only", cq_id=0, blocking=False)

    def step_mtp(self, token_id: int, mtp_pos: int, sampling: Optional[SamplingConfig] = None) -> int:
        """Draft the token after `token_id`. With `coupled_drafts` and `sampling` it is drawn with the noise that the
        target will use for the same token (position `mtp_pos + 1`), otherwise it is the argmax."""
        th = ttnn.from_torch(torch.tensor([[token_id]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(th, self.mtp_tok)
        ttnn.copy_host_to_device_tensor(self._get_pos_h(mtp_pos), self.mtp_pos)
        ttnn.copy_host_to_device_tensor(self._get_pos_f(mtp_pos), self.mtp_pos_f)

        tname = self._live_mtp_tier(mtp_pos)
        if tname not in self.sess._captured_traces:
            self._release_own_traces()
            need_s = (self._short_kv_len is not None) and (mtp_pos < self._short_kv_len - 128)
            self.recapture_traces(preserve_state=True, need_short=need_s, cur_end=mtp_pos)
            ttnn.copy_host_to_device_tensor(th, self.mtp_tok)
            ttnn.copy_host_to_device_tensor(self._get_pos_h(mtp_pos), self.mtp_pos)
            ttnn.copy_host_to_device_tensor(self._get_pos_f(mtp_pos), self.mtp_pos_f)
            tname = self._live_mtp_tier(mtp_pos)
        self.sess.execute_trace(tname, cq_id=0, blocking=False)

        raw4 = ttnn.to_torch(self.mtp_am_out, mesh_composer=self._am_comp).reshape(4, -1).to(torch.int64).tolist()
        if self.coupled_drafts:
            row = decode_minp_rows([[chip] for chip in raw4], 1, self._minp_margin)[0]
            if sampling is None or sampling.temperature <= 0.0:
                return row.top1
            return coupled_draft(row.ids, row.values, sampling, abs_pos=mtp_pos + 1)
        best_tok, best_val = 0, float("-inf")
        for c in range(4):
            idx_c = int(raw4[c][0])
            val_c = struct.unpack("<f", struct.pack("<I", int(raw4[c][1]) & 0xFFFFFFFF))[0]
            if val_c > best_val:
                best_val = val_c
                best_tok = c * 65536 + idx_c
        return best_tok

    def generate_mtp(
        self,
        prompt_ids: List[int],
        *,
        K: int = 1,
        max_new_tokens: int = 256,
        eos_id: int = 2,
        sampled: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        seed: int = 42,
    ) -> dict:
        """End-to-end MTP speculative generation (greedy or distribution-exact sampled)."""
        assert K in (1, 2, 3)
        M = 2 if K == 1 else 4
        assert M in self.vbufs
        self.reset_states()
        gen = torch.Generator().manual_seed(seed)

        # Prefill prompt via M=1, also populating MTP KV cache on positions 0 .. T-2
        t_pre = time.perf_counter()
        cur_tok = -1
        last_lg = None
        for pos, tid in enumerate(prompt_ids):
            is_last = (pos == len(prompt_ids) - 1)
            cur_tok, last_lg = self.step_m1(tid, pos, return_logits=(is_last and sampled))
            if pos < len(prompt_ids) - 1:
                self._set_mtp_h_from_m1()
                self.step_mtp(prompt_ids[pos + 1], pos)
        pre_s = time.perf_counter() - t_pre

        if sampled:
            p0 = filter_logits_to_probs(last_lg, temperature=temperature, top_p=top_p, min_p=min_p)
            cur_tok = sample_from_probs(p0, gen)

        generated = [cur_tok]
        if cur_tok == eos_id or max_new_tokens <= 1:
            return {"tokens": generated, "hit_eos": (cur_tok == eos_id), "cycles": 0, "accepted_hist": {}, "tok_per_s": 0.0}

        # Seed MTP h_in with last prompt token's post-final_norm hidden state
        self._set_mtp_h_from_m1()
        cur_pos = len(prompt_ids)
        cycles = 0
        acc_hist = {i: 0 for i in range(K + 1)}

        t_dec = time.perf_counter()
        while len(generated) < max_new_tokens and generated[-1] != eos_id:
            # 1. Draft K tokens sequentially with MTP head
            drafts: List[int] = []
            d_in = cur_tok
            for d_i in range(K):
                d_tok = self.step_mtp(d_in, cur_pos - 1 + d_i)
                drafts.append(d_tok)
                if d_i + 1 < K:
                    self._chain_mtp_h()
                    d_in = d_tok

            # 2. Verify M tokens ([cur_tok, d_0, ..., d_{K-1}] + padding if K==2 & M==4)
            v_in = [cur_tok] + drafts
            while len(v_in) < M:
                v_in.append(eos_id)
            use_fast_minp = sampled and candidates_suffice(
                (), SamplingConfig(temperature=temperature, top_p=top_p, min_p=min_p), self._minp_margin)
            if use_fast_minp:
                top1s, v_payload = self.step_verify_M(v_in, cur_pos, M, return_minp=True)
            else:
                top1s, v_logits = self.step_verify_M(v_in, cur_pos, M, return_logits=sampled)

            # 3. Accept/reject
            if not sampled:
                n_acc = 0
                for d_i in range(K):
                    if top1s[d_i] == drafts[d_i]:
                        n_acc += 1
                    else:
                        break
                committed = drafts[:n_acc] + [top1s[n_acc]]
            elif use_fast_minp and v_payload[0] == "sparse":
                committed, n_acc = verify_draft_sampled_sparse(
                    drafts, v_payload[1][: K + 1], gen, temperature=temperature, top_p=top_p, min_p=min_p
                )
            else:
                lg_dense = v_payload[1] if use_fast_minp else v_logits
                committed, n_acc = verify_draft_sampled(
                    drafts, lg_dense[: K + 1], gen, temperature=temperature, top_p=top_p, min_p=min_p
                )

            acc_hist[n_acc] += 1
            cycles += 1

            # 4. Rollback GDP state to row n_acc if n_acc < M - 1
            if n_acc < M - 1:
                self.rollback_gdp(n_acc)

            # 5. Append committed tokens up to EOS / max_new_tokens
            stop = False
            for tok in committed:
                generated.append(tok)
                if tok == eos_id or len(generated) >= max_new_tokens:
                    stop = True
                    break
            if stop:
                break

            # 6. Prepare next cycle: seed MTP with row n_acc's target h_norm, advance pos,
            #    and mask out any rejected MTP KV slots >= cur_pos + n_acc.
            self._mtp_mask_pt[0, 0, 0, cur_pos + n_acc :] = -1e9
            self._set_mtp_h_from_verify(M, n_acc)
            cur_tok = committed[-1]
            cur_pos += n_acc + 1

        dec_s = time.perf_counter() - t_dec
        n_dec = max(len(generated) - 1, 1)
        return {
            "K": K,
            "M": M,
            "tokens": generated,
            "gen_len": len(generated),
            "hit_eos": (generated[-1] == eos_id),
            "cycles": cycles,
            "tok_per_cycle": round(n_dec / max(cycles, 1), 3),
            "accepted_hist": acc_hist,
            "prefill_s": round(pre_s, 3),
            "decode_s": round(dec_s, 3),
            "ms_per_cycle": round(dec_s * 1000.0 / max(cycles, 1), 2),
            "ms_per_tok": round(dec_s * 1000.0 / n_dec, 2),
            "tok_per_s": round(n_dec / dec_s, 2) if dec_s > 0 else 0.0,
        }

    def close(self):
        self._release_own_traces()
        for t in (self.tok_m1, self.pos_m1, self.pos_f_m1, self._arange_m1, self.mask_m1, self.h_norm_m1, self.logits_m1, self.am_idx_m1, self.am_val_m1, self.am_out_m1, self.minp_out_m1, self._logit_row):
            t.deallocate(True)
        if self._arange_m1_short is not None:
            self._arange_m1_short.deallocate(True)
            self.mask_m1_short.deallocate(True)
        for s in self.streams_m1:
            s.deallocate(True)
        for kb in self.k1_bufs.values():
            for t in kb.values():
                if hasattr(t, "deallocate"):
                    t.deallocate(True)
        for kb2 in self.k2_bufs.values():
            for t in kb2.values():
                t.deallocate(True)
        for t in (self._z0_S_dev, self._z0_cp_dev, *self._snap_S.values(), *self._snap_cp.values(), *self._snap_tail3.values(), *self._recap_S.values(), *self._recap_cp.values()):
            t.deallocate(True)
        for t in (*self.gdp_snaps_S.values(), *self.gdp_snaps_C.values()):
            t.deallocate(True)
        for vb in self.vbufs.values():
            for k in ("toks", "pos_f", "arange", "mask", "h_norm", "logits", "am_idx", "am_val", "am_out", "minp_out"):
                vb[k].deallocate(True)
            if vb["arange_short"] is not None:
                vb["arange_short"].deallocate(True)
                vb["mask_short"].deallocate(True)
            for p in vb["pos_list"]:
                p.deallocate(True)
            for s in vb["streams"]:
                s.deallocate(True)
        for b in self._mtp_buckets:
            self._arange_mtp_b[b].deallocate(True)
            self._mtp_mask_b[b].deallocate(True)
        for t in (self.mtp_tok, self.mtp_pos, self.mtp_pos_f, self.mtp_mask, self.mtp_h_in, self.mtp_h_out, self.mtp_logits, self.mtp_am_idx, self.mtp_am_val, self.mtp_am_out):
            t.deallocate(True)
        for t in (self._mtp_window or {}).values():
            t.deallocate(True)
        if self._external_dsa_states is not None:
            for mi in self.gdp_ids:
                self.states[mi].deallocate()
        else:
            self.model.free_states(self.states)
