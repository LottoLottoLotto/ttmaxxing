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

import struct
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.moe import ShortcutMoETT
from ttmx.blocks.ops import all_gather_tp, rep_mapper
from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
from ttmx.kernels.d3_ops import NemoChonkClampedRelu2, NemoChonkShardArgmax
from ttmx.kernels.k1_moe import NemoChonkFusedRouter
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked


class NemoChonkBatchedRunner:
    """Traced multi-sequence decode runner for B in {2, 4, 8} with max_slots=8."""

    def __init__(
        self,
        model: NemoChonkModelTT,
        session: DeviceSession,
        *,
        max_slots: int = 8,
        slot_ctx_len: int = 2048,
        batch_buckets: Sequence[int] = (2, 4, 8),
    ) -> None:
        self.model = model
        self.md = model.md
        self.session = session
        self.max_slots = int(max_slots)
        self.slot_ctx_len = int(slot_ctx_len)
        self.batch_buckets = tuple(int(b) for b in batch_buckets)
        self.rep = rep_mapper(self.md)
        self._head_shard_mapper = ttnn.ShardTensor2dMesh(self.md, self.md.shape, dims=(None, 1))

        # 1. Per-layer indexed GDP state pools: [1, max_slots * 6, 128, 64] FP32 and [1, max_slots * 6, 96, 32] FP32
        self.gdp_S_pool: Dict[int, ttnn.Tensor] = {}
        self.gdp_conv_pool: Dict[int, ttnn.Tensor] = {}
        # 2. Per-slot DSA states: dsa_states[slot][mi]
        self.dsa_states: List[Dict[int, object]] = [{} for _ in range(self.max_slots)]

        for blk in model.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                mx = model.mixers[mi]
                self.gdp_S_pool[mi] = ttnn.from_torch(
                    torch.zeros(1, self.max_slots * mx.H, mx.Dk, mx.Dv, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                self.gdp_conv_pool[mi] = ttnn.from_torch(
                    torch.zeros(1, self.max_slots * mx.H, 3 * 32, 32, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            else:
                mx = model.mixers[mi]
                for s in range(self.max_slots):
                    self.dsa_states[s][mi] = mx.init_state(max_seq_len=self.slot_ctx_len)

        # Reusable zero buffers for zero_slot() (DRAM zeroing readback guarantee)
        self._zero_S_slot = ttnn.from_torch(
            torch.zeros(1, 6, 128, 64, dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._zero_conv_slot = ttnn.from_torch(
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
        self._trace_names: Dict[int, str] = {}

        first_moe = next(m for m in model.ffns.values() if isinstance(m, ShortcutMoETT))
        arange_pt = torch.arange(self.slot_ctx_len, dtype=torch.float32).view(1, 1, 1, self.slot_ctx_len)

        for B in self.batch_buckets:
            self.d2_k[B] = {
                "r1": NemoChonkWideRMSNorm(self.md, dim=3072, rows=B, do_write=False, num_outs=1, eps=model.norm_eps, out_fp32=True),
                "w1": NemoChonkWideRMSNorm(self.md, dim=3072, rows=B, do_write=True, num_outs=1, eps=model.norm_eps, out_fp32=True),
                "w2": NemoChonkWideRMSNorm(self.md, dim=3072, rows=B, do_write=True, num_outs=2, eps=model.norm_eps, out_fp32=True),
                "in0": ttnn.from_torch(
                    torch.zeros(1, 1, B, 3072, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.L1_MEMORY_CONFIG,
                ),
                "in1": ttnn.from_torch(
                    torch.zeros(1, 1, B, 3072, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.L1_MEMORY_CONFIG,
                ),
            }
            r_b, e_b = first_moe.get_k1_for_rows(B)
            sel_b, rw_b = r_b.alloc_outputs()
            h_b, out_b = e_b.alloc_buffers()
            self.k1_bufs[B] = {
                "scores": ttnn.empty([1, 1, B, first_moe.num_experts], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "keys": ttnn.empty([1, 1, B, first_moe.num_experts], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "sel": sel_b, "rw": rw_b, "h": h_b, "out": out_b,
                "rf_k": NemoChonkFusedRouter(self.md, num_experts=first_moe.num_experts, latent=768, top_k=first_moe.topk, rows=B, routed_scale=first_moe.routed_scale),
                "lat": ttnn.empty([1, 1, B, 768], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "su_in": ttnn.empty([1, 1, B, 4864 if getattr(model, "rep_shared_bfp8", False) else 1792], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
                "cr2_k": NemoChonkClampedRelu2(self.md, dim=4096 if getattr(model, "rep_shared_bfp8", False) else 1024, clamp_scale=first_moe.clamp_scale, grid_x=8, grid_y=4, out_fp32=True),
                "rnorm_k": NemoChonkWideRMSNorm(self.md, dim=768, rows=B, do_write=False, num_outs=1, eps=model.norm_eps, grid_x=8, grid_y=3, out_fp32=True),
            }
            self.cr2_dense_k[B] = NemoChonkClampedRelu2(self.md, dim=3072, clamp_scale=first_moe.clamp_scale, grid_x=8, grid_y=4)
            self.cr2_dense_out[B] = ttnn.empty([1, 1, B, 3072], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)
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
                "arange": ttnn.from_torch(
                    arange_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "mask_list": [
                    ttnn.from_torch(
                        torch.zeros(1, 1, 1, self.slot_ctx_len, dtype=torch.float32),
                        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                        mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for _ in range(B)
                ],
                "dsa_o_flat": ttnn.from_torch(
                    torch.zeros(1, 1, B, 1024, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "streams": [
                    ttnn.from_torch(
                        torch.zeros(1, 1, B, 3072, dtype=torch.float32),
                        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                        mesh_mapper=self.rep, memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    for _ in range(3)
                ],
                "h_norm": ttnn.from_torch(
                    torch.zeros(1, 1, B, 3072, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.L1_MEMORY_CONFIG,
                ),
                "logits": ttnn.from_torch(
                    torch.zeros(1, 1, B, 65536, dtype=torch.float32),
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                "argmax_k": NemoChonkShardArgmax(self.md, vocab_shard=65536, rows=B, grid_x=8, grid_y=2),
                "argmax_out": ttnn.from_torch(
                    torch.zeros(1, 1, 1, 16, dtype=torch.int32),
                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md,
                    mesh_mapper=self.rep, memory_config=ttnn.L1_MEMORY_CONFIG,
                ),
            }

        # Pre-warm DSA KV zeroing op before trace capture so program cache is populated
        first_dsa = next(b.mixer_idx for b in model.blocks if b.mixer_type != "M")
        ttnn.mul(self.dsa_states[0][first_dsa].k_cache_paged, 0.0, output_tensor=self.dsa_states[0][first_dsa].k_cache_paged)
        ttnn.synchronize_device(self.md)
        self._compile_all_traces()

    def _run_batched_graph(self, B: int) -> None:
        """Full 72-sublayer batched decode graph for B lanes (fixed slot mapping 0..B-1 in DSA;
        indexed slot_ids in GDP). Note: for M3a, slot_ids[b] = b for active lanes or 0xFFFFFFFF
        for padded inactive lanes (DSA reads/writes slot b's isolated KV cache; padded lanes'
        slot b is unused)."""
        m = self.model
        vb = self.bufs[B]
        for b in range(B):
            gt_v = ttnn.gt(vb["arange"], vb["pos_f_list"][b])
            ttnn.mul(gt_v, -1e9, output_tensor=vb["mask_list"][b])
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
                    B, self.max_slots, self.k2_bufs[B],
                )
            else:
                slot_states = [self.dsa_states[b][mi] for b in range(B)]
                mixer_out = m.mixers[mi].forward_batched_decode_inplace(
                    in0, slot_states, B, vb["pos_list"], vb["mask_list"], vb["dsa_o_flat"],
                    kv_len_limit=self.slot_ctx_len,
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
        vb["argmax_k"].run(lg_sh, vb["argmax_out"])
        ttnn.copy(lg_sh, vb["logits"])
        lg_sh.deallocate(True)

    def _compile_all_traces(self) -> None:
        t0 = time.perf_counter()
        # 1. Warmup ALL buckets first so all program-cache buffers allocate BEFORE any trace capture!
        for B in self.batch_buckets:
            self._run_batched_graph(B)
            ttnn.synchronize_device(self.md)
        # 2. Now capture all traces cleanly
        for B in self.batch_buckets:
            tname = f"m3a_batched_B{B}"
            with self.session.capture_trace(tname):
                self._run_batched_graph(B)
            self._trace_names[B] = tname
        ttnn.synchronize_device(self.md)
        print(f"[BatchedRunner] compiled traces {list(self.batch_buckets)} in {time.perf_counter() - t0:.2f}s", flush=True)

    def release_all_traces(self) -> None:
        for tname in list(self._trace_names.values()):
            self.session.release_trace(tname)
        self._trace_names.clear()

    def ensure_trace(self, B: int) -> float:
        """Capture trace for bucket B if released (program cache already warm -> ~180 ms)."""
        if B in self._trace_names:
            return 0.0
        t0 = time.perf_counter()
        tname = f"m3a_batched_B{B}"
        with self.session.capture_trace(tname):
            self._run_batched_graph(B)
        ttnn.synchronize_device(self.md)
        self._trace_names[B] = tname
        return time.perf_counter() - t0

    def _set_gdp_pool_slot(self, mi: int, slot: int, S_per_chip: Optional[List[torch.Tensor]], C_per_chip: Optional[List[torch.Tensor]]) -> None:
        """Update [slot*6 : (slot+1)*6] independently on each of the 4 TP chips (preserves per-chip heads!)."""
        pool_S_chips = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(self.gdp_S_pool[mi])]
        pool_C_chips = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(self.gdp_conv_pool[mi])]
        for cid in range(len(pool_S_chips)):
            if S_per_chip is None:
                pool_S_chips[cid][:, slot * 6 : (slot + 1) * 6, :, :] = 0.0
                pool_C_chips[cid][:, slot * 6 : (slot + 1) * 6, :, :] = 0.0
            else:
                pool_S_chips[cid][:, slot * 6 : (slot + 1) * 6, :, :] = S_per_chip[cid]
                pool_C_chips[cid][:, slot * 6 : (slot + 1) * 6, :, :] = C_per_chip[cid]
        cat_S = torch.cat(pool_S_chips, dim=1).contiguous()
        cat_C = torch.cat(pool_C_chips, dim=1).contiguous()
        host_S = ttnn.from_torch(cat_S, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._head_shard_mapper)
        host_C = ttnn.from_torch(cat_C, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._head_shard_mapper)
        ttnn.copy_host_to_device_tensor(host_S, self.gdp_S_pool[mi])
        ttnn.copy_host_to_device_tensor(host_C, self.gdp_conv_pool[mi])

    def load_slot_from_states(self, slot: int, states: Dict[int, object]) -> None:
        """Copy a freshly prefilled single-slot state dict into slot `slot` of the batched pools."""
        assert 0 <= slot < self.max_slots
        for blk in self.model.blocks:
            mi = blk.mixer_idx
            st = states[mi]
            if blk.mixer_type == "M":
                S_chips = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(st.S)]
                C_chips = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(st.conv_packed)]
                self._set_gdp_pool_slot(mi, slot, S_chips, C_chips)
            else:
                dst = self.dsa_states[slot][mi]
                ttnn.copy(st.k_cache_paged, dst.k_cache_paged)
                ttnn.copy(st.v_cache_paged, dst.v_cache_paged)
                dst.cur_len = st.cur_len
        ttnn.synchronize_device(self.md)

    def zero_slot(self, slot: int) -> None:
        """Explicitly zero all device state (GDP S_pool, conv_pool, DSA KV) for `slot` on release."""
        assert 0 <= slot < self.max_slots
        for blk in self.model.blocks:
            mi = blk.mixer_idx
            if blk.mixer_type == "M":
                self._set_gdp_pool_slot(mi, slot, None, None)
            else:
                dst = self.dsa_states[slot][mi]
                ttnn.mul(dst.k_cache_paged, 0.0, output_tensor=dst.k_cache_paged)
                ttnn.mul(dst.v_cache_paged, 0.0, output_tensor=dst.v_cache_paged)
                dst.cur_len = 0
        ttnn.synchronize_device(self.md)

    def step_batched(
        self,
        B: int,
        slot_ids: Sequence[int],
        token_ids: Sequence[int],
        positions: Sequence[int],
        *,
        return_logits: bool = False,
    ) -> Tuple[List[int], Optional[torch.Tensor]]:
        """Execute one traced B-row decode step. Inactive/padded lanes pass slot_id = -1 (0xFFFFFFFF)."""
        assert B in self._trace_names
        assert len(slot_ids) == B and len(token_ids) == B and len(positions) == B
        vb = self.bufs[B]

        tok_h = ttnn.from_torch(
            torch.tensor([list(token_ids)], dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
        )
        ttnn.copy_host_to_device_tensor(tok_h, vb["toks"])

        sids_arr = torch.full((1, 1, 1, 32), -1, dtype=torch.int32)
        for b, s in enumerate(slot_ids):
            sids_arr[0, 0, 0, b] = int(s)
        sids_h = ttnn.from_torch(sids_arr, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(sids_h, vb["slot_ids"])

        for b, pos in enumerate(positions):
            # Inactive/padded lanes (slot_id < 0) pass update_idx = -1 so paged_update_cache skips writing!
            eff_pos = -1 if int(slot_ids[b]) < 0 else int(pos)
            ph = ttnn.from_torch(torch.tensor([eff_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
            pf = ttnn.from_torch(torch.full((1, 1, 1, 1), float(max(eff_pos, 0)), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
            ttnn.copy_host_to_device_tensor(ph, vb["pos_list"][b])
            ttnn.copy_host_to_device_tensor(pf, vb["pos_f_list"][b])

        self.session.execute_trace(self._trace_names[B], blocking=False)

        if return_logits:
            shards = [ttnn.to_torch(t)[0, 0, :B, :].float() for t in ttnn.get_device_tensors(vb["logits"])]
            full_lg = torch.cat(shards, dim=-1)  # [B, 262144]
            toks_out = [int(full_lg[b].argmax().item()) for b in range(B)]
            return toks_out, full_lg

        # Fast path: on-device NemoChonkShardArgmax (64 B x 4 chips = 256 B D2H instead of 8 MB!)
        shard_u32 = [ttnn.to_torch(t).reshape(-1).tolist() for t in ttnn.get_device_tensors(vb["argmax_out"])]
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
        return toks_out, None

    def close(self) -> None:
        for tname in list(self._trace_names.values()):
            self.session.release_trace(tname)
        self._trace_names.clear()
