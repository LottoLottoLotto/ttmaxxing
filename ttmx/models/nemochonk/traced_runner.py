"""NemoChonkTracedRunner: 29-segment traced full-72-sublayer decode engine (100% STOCK ttnn, DeviceSession guarded).

Architecture:
  - All 32 GDP layers, 8 DSA layers (CoreCoord(1,1) paged SDPA), 4 Dense FFNs, 100 exact FP32 RMSNorms,
    72 wide_residual reads/writes, 28 MoE shared+router+down+norm+up, embedding, and LM head + on-device argmax
    are captured into 29 static traces (`seg_0` .. `seg_28`) with ALL persistent buffers pre-allocated.
  - Between `seg_k` and `seg_{k+1}` (k = 0..27), only the dynamic 10-of-512 BFP8_B expert step runs in L1
    with batched `clamped_relu2` (5 ops instead of 50).
  - State reset between requests uses `ttnn.copy_host_to_device_tensor` into pre-allocated buffers
    (ZERO trace recapture per request!).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import ttnn

from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
from ttmx.kernels.d3_ops import NemoChonkClampedRelu2
from ttmx.kernels.k1_moe import NemoChonkFusedRouter
from ttmx.backend.ttnn.lifecycle import assert_dynamic_segment_audited
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.moe import ShortcutMoETT
from ttmx.blocks.ops import all_gather_tp, col_mapper, exact_rmsnorm, rep_mapper, wide_read_tt


def _wide_write_inplace(streams_buf: List, update, ws: List[float], rets: List[float]):
    """Update 3 pre-allocated FP32 stream buffers in-place via ttnn.copy (trace-safe)."""
    for i in range(3):
        a = ttnn.mul(streams_buf[i], rets[i])
        b = ttnn.mul(update, ws[i])
        c = ttnn.add(a, b)
        a.deallocate(True); b.deallocate(True)
        ttnn.copy(c, streams_buf[i])
        c.deallocate(True)


class NemoChonkTracedRunner:
    def __init__(
        self,
        model: NemoChonkModelTT,
        session,
        max_seq_len: int = 2048,
        alloc_audit_path: Path = Path("/workspace/nemochonk/raw/alloc_audit_moe_dynamic.json"),
    ):
        self.model = model
        self.sess = session
        self.md = model.md
        self.rep = rep_mapper(self.md)
        self.max_seq_len = max_seq_len

        session.assert_no_active_trace("NemoChonkTracedRunner.__init__")
        # Mechanical Hard Gate (Hang #5): refuse to capture or execute traces unless the interleaved
        # dynamic MoE segment has a passing zero-DRAM-allocation audit matching its current source hash!
        assert_dynamic_segment_audited(
            "ShortcutMoETT.run_dynamic_experts_batched",
            ShortcutMoETT.run_dynamic_experts_batched,
            Path(alloc_audit_path),
        )
        self.states = model.init_states(max_seq_len=max_seq_len)

        # Pre-allocate ALL persistent DRAM buffers before ANY trace capture
        self.tok_id_buf = ttnn.from_torch(torch.zeros((1, 1), dtype=torch.int32), device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.pos_buf = ttnn.from_torch(torch.zeros((1,), dtype=torch.int32), device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.mask_buf = ttnn.from_torch(torch.full((1, 1, 1, max_seq_len), -1e9, dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.streams_buf = [
            ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
            for _ in range(3)
        ]
        self.shared_out_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 3072), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.r_logits_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 512), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.z_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 768), dtype=torch.bfloat16), device=self.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.acc_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 768), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.w_moe_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 10), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        # Pre-allocated BFP8_B scratch buffers for zero-allocation Concat-MoE (8.3 MiB each, allocated BEFORE traces!)
        self.w1_cat_buf = ttnn.from_torch(torch.zeros((1, 1, 768, 10240), dtype=torch.bfloat16), device=self.md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.w2_cat_buf = ttnn.from_torch(torch.zeros((1, 1, 10240, 768), dtype=torch.bfloat16), device=self.md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self.logits_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 262144), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_mapper(self.md))
        self.argmax_idx_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.int32), device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        self.argmax_val_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)

        # Reusable host zero templates for fast state reset without device allocation
        self._z0_q = ttnn.from_torch(torch.zeros((1, 1, 1, 768), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._z0_k = ttnn.from_torch(torch.zeros((1, 1, 1, 2304), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._z0_v = ttnn.from_torch(torch.zeros((1, 1, 1, 1152), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._z0_S = ttnn.from_torch(torch.zeros((1, 6, 128, 64), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)

        # Partition 40 blocks into 29 static segments split at the 28 MoE ("E") layers
        self.moe_layer_ids: List[int] = []
        self.seg_trace_names: List[str] = []
        self._compile_traces()

    def _run_block_prefix(self, blk):
        """Run mixer + (dense FFN or MoE pre-experts) for a block using persistent buffers."""
        m = self.model
        mi = blk.mixer_idx
        a_read = wide_read_tt(self.streams_buf, m.attn_read_facs[mi])
        attn_in = exact_rmsnorm(a_read, m.attn_norm_w[mi], m.norm_eps, out_dtype=ttnn.bfloat16)
        a_read.deallocate(True)

        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            sc_read = wide_read_tt(self.streams_buf, m.sc_read_facs[fi])
            shortcut_in = exact_rmsnorm(sc_read, m.sc_norm_w[fi], m.norm_eps, out_dtype=ttnn.bfloat16)
            sc_read.deallocate(True)

        if blk.mixer_type == "M":
            mixer_out = m.mixers[mi].forward_step_inplace(attn_in, self.states[mi])
        else:
            mixer_out = m.mixers[mi].forward_decode_inplace(attn_in, self.states[mi], self.pos_buf, self.mask_buf)
        attn_in.deallocate(True)

        ws, rets = m.attn_write_facs[mi]
        _wide_write_inplace(self.streams_buf, mixer_out, ws, rets)
        mixer_out.deallocate(True)

        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            f_read = wide_read_tt(self.streams_buf, m.ffn_read_facs[fi])
            ffn_in = exact_rmsnorm(f_read, m.ffn_norm_w[fi], m.norm_eps, out_dtype=ttnn.bfloat16)
            f_read.deallocate(True)
            if blk.ffn_type == "-":
                ffn_out = m.ffns[fi].forward(ffn_in)
                ffn_in.deallocate(True)
                ws_f, rets_f = m.ffn_write_facs[fi]
                _wide_write_inplace(self.streams_buf, ffn_out, ws_f, rets_f)
                ffn_out.deallocate(True)
            else:
                m.ffns[fi].pre_experts_inplace(ffn_in, shortcut_in, self.shared_out_buf, self.r_logits_buf, self.z_buf)
                ffn_in.deallocate(True)
                shortcut_in.deallocate(True)

    def _run_moe_suffix(self, fi: int):
        m = self.model
        ffn_out = m.ffns[fi].post_experts_inplace(self.acc_buf, self.shared_out_buf)
        ws_f, rets_f = m.ffn_write_facs[fi]
        _wide_write_inplace(self.streams_buf, ffn_out, ws_f, rets_f)
        ffn_out.deallocate(True)

    def _run_embed(self):
        m = self.model
        emb_sh = ttnn.embedding(self.tok_id_buf, m.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
        for i in range(3):
            ttnn.copy(emb_fp32, self.streams_buf[i])
        emb_fp32.deallocate(True)

    def _run_lm_head(self):
        m = self.model
        h_read = wide_read_tt(self.streams_buf, m.readout_facs)
        h_norm = exact_rmsnorm(h_read, m.final_norm_w, m.norm_eps, out_dtype=ttnn.bfloat16)
        h_read.deallocate(True)
        lg_sh = ttnn.linear(
            h_norm, m.lm_head_w, dtype=ttnn.float32,
            program_config=m.pc_lm_head, compute_kernel_config=m.cfgs["hifi4_fp32"],
        )
        h_norm.deallocate(True)
        ttnn.copy(lg_sh, self.logits_buf)
        am = ttnn.argmax(lg_sh, dim=-1, keepdim=True)
        mv = ttnn.max(lg_sh, dim=-1, keepdim=True)
        lg_sh.deallocate(True)
        ttnn.copy(am, self.argmax_idx_buf); am.deallocate(True)
        ttnn.copy(mv, self.argmax_val_buf); mv.deallocate(True)

    def _compile_traces(self):
        t0 = time.perf_counter()
        blocks = self.model.blocks
        # Build segment list: each segment is (prev_moe_fi_or_None, list_of_blocks_to_run, is_first, is_last)
        segments = []
        cur_blocks = []
        prev_moe_fi = None
        for blk in blocks:
            cur_blocks.append(blk)
            if blk.ffn_type == "E":
                segments.append((prev_moe_fi, cur_blocks, len(segments) == 0, False))
                self.moe_layer_ids.append(blk.ffn_idx)
                prev_moe_fi = blk.ffn_idx
                cur_blocks = []
        # Final tail segment (after last MoE -> remaining dense blocks -> LM head + argmax)
        segments.append((prev_moe_fi, cur_blocks, False, True))
        assert len(segments) == 29 and len(self.moe_layer_ids) == 28

        def _exec_seg(seg):
            prev_fi, blks, is_first, is_last = seg
            if is_first:
                self._run_embed()
            if prev_fi is not None:
                self._run_moe_suffix(prev_fi)
            for b in blks:
                self._run_block_prefix(b)
            if is_last:
                self._run_lm_head()

        # 1. Warmup compile all 29 segments untraced first!
        for s_idx, seg in enumerate(segments):
            self.sess.check_health(f"warmup_seg_{s_idx}")
            _exec_seg(seg)
        ttnn.synchronize_device(self.md)

        # 2. Reset states to zero, then capture all 29 traces cleanly
        self.reset_states()
        for s_idx, seg in enumerate(segments):
            self.sess.check_health(f"capture_seg_{s_idx}")
            tname = f"nemo_seg_{s_idx}"
            with self.sess.capture_trace(tname, cq_id=0):
                _exec_seg(seg)
            self.seg_trace_names.append(tname)

        self.reset_states()
        self.capture_s = round(time.perf_counter() - t0, 2)
        print(f"NemoChonkTracedRunner: captured {len(self.seg_trace_names)} traces in {self.capture_s}s.", flush=True)

    def reset_states(self):
        """Zero all 32 GDP recurrent states without allocating on device (safe while traces are active)."""
        for blk in self.model.blocks:
            mi = blk.mixer_idx
            st = self.states[mi]
            if blk.mixer_type == "M":
                for b in st.conv_q:
                    ttnn.copy_host_to_device_tensor(self._z0_q, b)
                for b in st.conv_k:
                    ttnn.copy_host_to_device_tensor(self._z0_k, b)
                for b in st.conv_v:
                    ttnn.copy_host_to_device_tensor(self._z0_v, b)
                ttnn.copy_host_to_device_tensor(self._z0_S, st.S)
                if st.conv_packed is not None and hasattr(self, "_z0_cp"):
                    ttnn.copy_host_to_device_tensor(self._z0_cp, st.conv_packed)
                if getattr(st, "conv_tail3_rm", None) is not None:
                    st.conv_tail3_rm.deallocate(True)
                    st.conv_tail3_rm = None
            else:
                st.cur_len = 0
        ttnn.synchronize_device(self.md)

    def step(
        self,
        token_id: int,
        pos: int,
        return_logits: bool = False,
        record_routing: bool = False,
    ) -> Tuple[int, Optional[torch.Tensor], Dict[int, List[int]]]:
        """Execute one full 72-sublayer token step using the 29 captured traces + 28 dynamic L1 MoE steps."""
        # Upload scalar token_id, pos, and causal mask into pre-allocated buffers (zero device allocation)
        th = ttnn.from_torch(torch.tensor([[token_id]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ph = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        mh_pt = torch.full((1, 1, 1, self.max_seq_len), -1e9, dtype=torch.float32)
        mh_pt[0, 0, 0, : pos + 1] = 0.0
        mh = ttnn.from_torch(mh_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(th, self.tok_id_buf)
        ttnn.copy_host_to_device_tensor(ph, self.pos_buf)
        ttnn.copy_host_to_device_tensor(mh, self.mask_buf)

        routing: Dict[int, List[int]] = {}
        for k, fi in enumerate(self.moe_layer_ids):
            self.sess.execute_trace(self.seg_trace_names[k], cq_id=0, blocking=False)
            ids_k = self.model.ffns[fi].run_dynamic_experts_batched(
                self.z_buf, self.r_logits_buf, self.acc_buf, self.w_moe_buf, self.rep,
                w1_cat_buf=self.w1_cat_buf, w2_cat_buf=self.w2_cat_buf,
            )
            if record_routing:
                routing[fi] = ids_k

        # Final tail trace (last MoE suffix + dense blocks 38-39 + LM head + on-device argmax)
        self.sess.execute_trace(self.seg_trace_names[-1], cq_id=0, blocking=False)

        if return_logits:
            shards = [ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(self.logits_buf)]
            logits = torch.cat(shards, dim=-1)
            next_tok = int(logits.argmax().item())
            return next_tok, logits, routing

        # Fast greedy path: read back ONLY 4 ints + 4 floats from on-device argmax!
        idxs = [int(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(self.argmax_idx_buf)]
        vals = [float(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(self.argmax_val_buf)]
        best_c = max(range(4), key=lambda c: vals[c])
        next_tok = best_c * 65536 + idxs[best_c]
        return next_tok, None, routing

    def close(self):
        self.sess.release_all_traces()
        for t in (
            self.tok_id_buf, self.pos_buf, self.mask_buf, self.shared_out_buf, self.r_logits_buf,
            self.z_buf, self.acc_buf, self.w_moe_buf, self.w1_cat_buf, self.w2_cat_buf,
            self.logits_buf, self.argmax_idx_buf, self.argmax_val_buf,
        ):
            t.deallocate(True)
        for s in self.streams_buf:
            s.deallocate(True)
        self.model.free_states(self.states)


class NemoChonkK1MegaRunner:
    """Single mega-trace full-72-sublayer decode engine using K1 custom MoE kernels.

    ZERO dynamic host segments, ZERO host round trips per token, ZERO device allocations during decode!
    All 32 GDP layers, 8 FP32-MQA DSA layers, 4 Dense FFNs, 28 K1 MoE layers (on-device FP32 routing +
    streamed bank-shuffled w1/clamped_relu2/w2), 72 wide residuals, embedding, LM head, and argmax
    execute inside ONE single captured trace (`decode_mega`).
    """

    def __init__(
        self,
        model: NemoChonkModelTT,
        session,
        max_seq_len: int = 2048,
        audit_out_path: Optional[Path] = None,
        capture_now: bool = True,
    ):
        assert model.use_k1, "NemoChonkK1MegaRunner requires model loaded with use_k1=True"
        self.model = model
        self.sess = session
        self.md = model.md
        self.rep = rep_mapper(self.md)
        self.max_seq_len = max_seq_len
        session.assert_no_active_trace("NemoChonkK1MegaRunner.__init__")

        self.states = model.init_states(max_seq_len=max_seq_len)

        # Pre-allocate ALL persistent buffers BEFORE warmup / audit / trace capture
        self.tok_id_buf = ttnn.from_torch(
            torch.zeros((1, 1), dtype=torch.int32), device=self.md,
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
        )
        self.pos_buf = ttnn.from_torch(
            torch.zeros((1,), dtype=torch.int32), device=self.md,
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
        )
        self.mask_buf = ttnn.from_torch(
            torch.full((1, 1, 1, max_seq_len), -1e9, dtype=torch.float32), device=self.md,
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
        )
        self._mask_pt = torch.full((1, 1, 1, max_seq_len), -1e9, dtype=torch.float32)

        self.streams_buf = [
            ttnn.from_torch(
                torch.zeros((1, 1, 1, 3072), dtype=torch.float32), device=self.md,
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            for _ in range(3)
        ]
        self.logits_buf = ttnn.from_torch(
            torch.zeros((1, 1, 1, 262144), dtype=torch.float32), device=self.md,
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_mapper(self.md),
        )
        self.argmax_idx_buf = ttnn.from_torch(
            torch.zeros((1, 1, 1, 1), dtype=torch.int32), device=self.md,
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
        )
        self.argmax_val_buf = ttnn.from_torch(
            torch.zeros((1, 1, 1, 1), dtype=torch.float32), device=self.md,
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
        )

        # Shared L1 scratch buffers for all 28 K1 MoE layers (pre-allocated once, reused sequentially)
        first_moe = next(m for m in model.ffns.values() if isinstance(m, ShortcutMoETT))
        sel_buf, rw_buf = first_moe.k1_router.alloc_outputs()
        h_buf, out_buf = first_moe.k1_experts.alloc_buffers()
        self.k1_bufs = {
            "scores": ttnn.empty(
                [1, 1, 1, first_moe.num_experts], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG,
            ),
            "keys": ttnn.empty(
                [1, 1, 1, first_moe.num_experts], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG,
            ),
            "sel": sel_buf,
            "rw": rw_buf,
            "h": h_buf,
            "out": out_buf,
            "rf_k": NemoChonkFusedRouter(self.md, num_experts=first_moe.num_experts, latent=768, top_k=first_moe.topk, rows=1, routed_scale=first_moe.routed_scale),
            "lat": ttnn.empty([1, 1, 1, 768], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "su_in": ttnn.empty([1, 1, 1, 4864 if getattr(model, "rep_shared_bfp8", False) else 1792], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "cr2_k": NemoChonkClampedRelu2(self.md, dim=4096 if getattr(model, "rep_shared_bfp8", False) else 1024, clamp_scale=first_moe.clamp_scale, grid_x=8, grid_y=4, out_fp32=True),
            "rnorm_k": NemoChonkWideRMSNorm(self.md, dim=768, rows=1, do_write=False, num_outs=1, eps=model.norm_eps, grid_x=8, grid_y=3, out_fp32=True),
        }

        # Pre-allocated K2/D3 GDP L1 scratch buffers (shared across all 32 GDP layers, zero alloc under trace)
        self.use_k2 = True
        self.use_d3_gdp = True
        self.k2_bufs = {
            "q_c": ttnn.empty([1, 6, 1, 128], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "k_c": ttnn.empty([1, 6, 3, 128], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "v_c": ttnn.empty([1, 6, 3, 64], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "k2_out": ttnn.empty([1, 6, 1, 64], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "d3_norm": ttnn.empty([1, 1, 1, 384], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG),
        }

        # Pre-allocated D2 fused wide-residual + exact FP32 RMSNorm kernels & L1 output buffers
        self.use_d2 = True
        self.d2_r1 = NemoChonkWideRMSNorm(self.md, dim=3072, rows=1, do_write=False, num_outs=1, eps=model.norm_eps, out_fp32=True)
        self.d2_w1 = NemoChonkWideRMSNorm(self.md, dim=3072, rows=1, do_write=True, num_outs=1, eps=model.norm_eps, out_fp32=True)
        self.d2_w2 = NemoChonkWideRMSNorm(self.md, dim=3072, rows=1, do_write=True, num_outs=2, eps=model.norm_eps, out_fp32=True)
        self.d2_in0 = ttnn.empty([1, 1, 1, 3072], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.d2_in1 = ttnn.empty([1, 1, 1, 3072], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md, memory_config=ttnn.L1_MEMORY_CONFIG)

        # Host zero templates for zero-allocation state reset
        self._z0_q = ttnn.from_torch(torch.zeros((1, 1, 1, 768), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._z0_k = ttnn.from_torch(torch.zeros((1, 1, 1, 2304), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._z0_v = ttnn.from_torch(torch.zeros((1, 1, 1, 1152), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._z0_S = ttnn.from_torch(torch.zeros((1, 6, 128, 64), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        self._z0_cp = ttnn.from_torch(torch.zeros((1, 6, 96, 32), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)

        self.mega_trace_name = "nemo_k1_mega"
        self.audit_report: Optional[dict] = None
        self._audit_out_path = audit_out_path
        self._trace_captured = False
        self.capture_s = 0.0
        if capture_now:
            self.capture_mega_trace()

    def _run_full_step_graph(self, record_routing: Optional[Dict[int, List[int]]] = None):
        m = self.model
        # 1. Embedding -> 3 FP32 wide-residual streams
        emb_sh = ttnn.embedding(self.tok_id_buf, m.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
        for i in range(3):
            ttnn.copy(emb_fp32, self.streams_buf[i])
        emb_fp32.deallocate(True)

        # 2. All 40 blocks (72 sublayers)
        if self.use_d2:
            pending_delta = None
            pending_wfacs = None
            for blk in m.blocks:
                mi = blk.mixer_idx
                has_sc = (blk.ffn_type == "E")
                if pending_delta is None:
                    if has_sc:
                        fi = blk.ffn_idx
                        self.d2_r1.run(self.streams_buf, m.attn_norm_w[mi], self.d2_in0, m.attn_read_facs[mi])
                        self.d2_r1.run(self.streams_buf, m.sc_norm_w[fi], self.d2_in1, m.sc_read_facs[fi])
                    else:
                        self.d2_r1.run(self.streams_buf, m.attn_norm_w[mi], self.d2_in0, m.attn_read_facs[mi])
                else:
                    if has_sc:
                        fi = blk.ffn_idx
                        self.d2_w2.run(
                            self.streams_buf, m.attn_norm_w[mi], self.d2_in0, m.attn_read_facs[mi],
                            delta=pending_delta, write_facs=pending_wfacs,
                            w1=m.sc_norm_w[fi], out1=self.d2_in1, r1_facs=m.sc_read_facs[fi],
                        )
                    else:
                        self.d2_w1.run(
                            self.streams_buf, m.attn_norm_w[mi], self.d2_in0, m.attn_read_facs[mi],
                            delta=pending_delta, write_facs=pending_wfacs,
                        )
                    pending_delta.deallocate(False)
                    pending_delta = None

                if blk.mixer_type == "M":
                    if self.use_d3_gdp:
                        mixer_out = m.mixers[mi].forward_d3_inplace(self.d2_in0, self.states[mi], 1, self.k2_bufs, save_snaps=False)
                    elif self.use_k2:
                        mixer_out = m.mixers[mi].forward_k2_k3_inplace(self.d2_in0, self.states[mi], 1, self.k2_bufs, save_snaps=False)
                    else:
                        mixer_out = m.mixers[mi].forward_step_inplace(self.d2_in0, self.states[mi])
                else:
                    mixer_out = m.mixers[mi].forward_decode_inplace(self.d2_in0, self.states[mi], self.pos_buf, self.mask_buf)

                if blk.ffn_idx is not None:
                    fi = blk.ffn_idx
                    self.d2_w1.run(
                        self.streams_buf, m.ffn_norm_w[fi], self.d2_in0, m.ffn_read_facs[fi],
                        delta=mixer_out, write_facs=m.attn_write_facs[mi],
                    )
                    mixer_out.deallocate(False)
                    if blk.ffn_type == "-":
                        ffn_out = m.ffns[fi].forward(self.d2_in0)
                    else:
                        ffn_out = m.ffns[fi].forward_k1_inplace(self.d2_in0, self.d2_in1, self.k1_bufs)
                        if record_routing is not None:
                            sel_h = ttnn.to_torch(ttnn.get_device_tensors(self.k1_bufs["sel"])[0]).reshape(-1).to(torch.int64)
                            ucnt = int(sel_h[-1].item())
                            record_routing[fi] = sel_h[:ucnt].tolist()
                    pending_delta = ffn_out
                    pending_wfacs = m.ffn_write_facs[fi]
                else:
                    pending_delta = mixer_out
                    pending_wfacs = m.attn_write_facs[mi]

            # 3. Final fused write + readout + final norm -> LM head -> on-device argmax
            self.d2_w1.run(
                self.streams_buf, m.final_norm_w, self.d2_in0, m.readout_facs,
                delta=pending_delta, write_facs=pending_wfacs,
            )
            pending_delta.deallocate(False)
            lg_sh = ttnn.linear(
                self.d2_in0, m.lm_head_w, dtype=ttnn.float32,
                program_config=m.pc_lm_head, compute_kernel_config=m.cfgs["hifi4_fp32"],
            )
        else:
            for blk in m.blocks:
                mi = blk.mixer_idx
                a_read = wide_read_tt(self.streams_buf, m.attn_read_facs[mi])
                attn_in = exact_rmsnorm(a_read, m.attn_norm_w[mi], m.norm_eps, out_dtype=ttnn.bfloat16)
                a_read.deallocate(True)

                shortcut_in = None
                if blk.ffn_type == "E":
                    fi = blk.ffn_idx
                    sc_read = wide_read_tt(self.streams_buf, m.sc_read_facs[fi])
                    shortcut_in = exact_rmsnorm(sc_read, m.sc_norm_w[fi], m.norm_eps, out_dtype=ttnn.bfloat16)
                    sc_read.deallocate(True)

                if blk.mixer_type == "M":
                    if self.use_k2:
                        mixer_out = m.mixers[mi].forward_k2_k3_inplace(attn_in, self.states[mi], 1, self.k2_bufs, save_snaps=False)
                    else:
                        mixer_out = m.mixers[mi].forward_step_inplace(attn_in, self.states[mi])
                else:
                    mixer_out = m.mixers[mi].forward_decode_inplace(attn_in, self.states[mi], self.pos_buf, self.mask_buf)
                attn_in.deallocate(True)

                ws, rets = m.attn_write_facs[mi]
                _wide_write_inplace(self.streams_buf, mixer_out, ws, rets)
                mixer_out.deallocate(True)

                if blk.ffn_idx is not None:
                    fi = blk.ffn_idx
                    f_read = wide_read_tt(self.streams_buf, m.ffn_read_facs[fi])
                    ffn_in = exact_rmsnorm(f_read, m.ffn_norm_w[fi], m.norm_eps, out_dtype=ttnn.bfloat16)
                    f_read.deallocate(True)
                    if blk.ffn_type == "-":
                        ffn_out = m.ffns[fi].forward(ffn_in)
                        ffn_in.deallocate(True)
                    else:
                        ffn_out = m.ffns[fi].forward_k1_inplace(ffn_in, shortcut_in, self.k1_bufs)
                        ffn_in.deallocate(True)
                        shortcut_in.deallocate(True)
                        if record_routing is not None:
                            sel_h = ttnn.to_torch(ttnn.get_device_tensors(self.k1_bufs["sel"])[0]).reshape(-1).to(torch.int64)
                            ucnt = int(sel_h[-1].item())
                            record_routing[fi] = sel_h[:ucnt].tolist()
                    ws_f, rets_f = m.ffn_write_facs[fi]
                    _wide_write_inplace(self.streams_buf, ffn_out, ws_f, rets_f)
                    ffn_out.deallocate(True)

            # 3. Readout -> final norm -> LM head -> on-device argmax
            h_read = wide_read_tt(self.streams_buf, m.readout_facs)
            h_norm = exact_rmsnorm(h_read, m.final_norm_w, m.norm_eps, out_dtype=ttnn.bfloat16)
            h_read.deallocate(True)
            lg_sh = ttnn.linear(
                h_norm, m.lm_head_w, dtype=ttnn.float32,
                program_config=m.pc_lm_head, compute_kernel_config=m.cfgs["hifi4_fp32"],
            )
            h_norm.deallocate(True)
        ttnn.copy(lg_sh, self.logits_buf)
        am = ttnn.argmax(lg_sh, dim=-1, keepdim=True)
        mv = ttnn.max(lg_sh, dim=-1, keepdim=True)
        lg_sh.deallocate(True)
        ttnn.copy(am, self.argmax_idx_buf); am.deallocate(True)
        ttnn.copy(mv, self.argmax_val_buf); mv.deallocate(True)

    def capture_mega_trace(self):
        if self._trace_captured:
            return
        self._compile_mega_trace(self._audit_out_path)
        self._trace_captured = True

    def _compile_mega_trace(self, audit_out_path: Optional[Path]):
        from ttmx.backend.ttnn.lifecycle import TraceAllocationAuditor

        t0 = time.perf_counter()
        # 1. Warmup untraced run (compiles all kernels + caches all 28 K1 ProgramDescriptors)
        self.sess.check_health("k1_mega_warmup")
        self._run_full_step_graph()
        ttnn.synchronize_device(self.md)

        # 2. Zero-trace allocation audit of the full 72-sublayer K1 step
        if audit_out_path is not None:
            aud = TraceAllocationAuditor(self.sess, "k1_mega_full_step", self._run_full_step_graph)
            aud.check_op("full_72_sublayer_k1_step", self._run_full_step_graph)
            self.audit_report = aud.finalize(audit_out_path, allow_l1_scratch=False)
            print(
                f"K1 Mega Audit: max_dram_delta={self.audit_report['max_dram_delta_per_bank']} "
                f"max_l1_delta={self.audit_report['max_l1_delta_per_bank']} passed={self.audit_report['passed']}",
                flush=True,
            )
            if not self.audit_report["passed"]:
                raise RuntimeError(f"K1 Mega allocation audit FAILED: {self.audit_report}")

        # 3. Reset states and capture ONE SINGLE MEGA-TRACE!
        self.reset_states()
        self.sess.check_health("k1_mega_capture")
        with self.sess.capture_trace(self.mega_trace_name, cq_id=0):
            self._run_full_step_graph()
        self.reset_states()
        self.capture_s = round(time.perf_counter() - t0, 2)
        print(f"NemoChonkK1MegaRunner: captured 1 single mega-trace in {self.capture_s}s.", flush=True)

    def reset_states(self):
        for blk in self.model.blocks:
            mi = blk.mixer_idx
            st = self.states[mi]
            if blk.mixer_type == "M":
                for b in st.conv_q:
                    ttnn.copy_host_to_device_tensor(self._z0_q, b)
                for b in st.conv_k:
                    ttnn.copy_host_to_device_tensor(self._z0_k, b)
                for b in st.conv_v:
                    ttnn.copy_host_to_device_tensor(self._z0_v, b)
                ttnn.copy_host_to_device_tensor(self._z0_S, st.S)
                if st.conv_packed is not None and hasattr(self, "_z0_cp"):
                    ttnn.copy_host_to_device_tensor(self._z0_cp, st.conv_packed)
                if getattr(st, "conv_tail3_rm", None) is not None:
                    st.conv_tail3_rm.deallocate(True)
                    st.conv_tail3_rm = None
            else:
                st.cur_len = 0
        self._mask_pt.fill_(-1e9)
        ttnn.synchronize_device(self.md)

    def step(
        self,
        token_id: int,
        pos: int,
        return_logits: bool = False,
        record_routing: bool = False,
    ) -> Tuple[int, Optional[torch.Tensor], Dict[int, List[int]]]:
        th = ttnn.from_torch(torch.tensor([[token_id]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ph = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        if pos == 0:
            self._mask_pt.fill_(-1e9)
        self._mask_pt[0, 0, 0, : pos + 1] = 0.0
        mh = ttnn.from_torch(self._mask_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(th, self.tok_id_buf)
        ttnn.copy_host_to_device_tensor(ph, self.pos_buf)
        ttnn.copy_host_to_device_tensor(mh, self.mask_buf)

        routing: Dict[int, List[int]] = {}
        if record_routing:
            # Untraced execution with identical kernels to read back per-layer K1 routing IDs
            self._run_full_step_graph(record_routing=routing)
        else:
            self.sess.execute_trace(self.mega_trace_name, cq_id=0, blocking=False)

        if return_logits:
            shards = [ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(self.logits_buf)]
            logits = torch.cat(shards, dim=-1)
            next_tok = int(logits.argmax().item())
            return next_tok, logits, routing

        idxs = [int(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(self.argmax_idx_buf)]
        vals = [float(ttnn.to_torch(d).reshape(-1)[0].item()) for d in ttnn.get_device_tensors(self.argmax_val_buf)]
        best_c = max(range(4), key=lambda c: vals[c])
        next_tok = best_c * 65536 + idxs[best_c]
        return next_tok, None, routing

    def close(self):
        self.sess.release_all_traces()
        for t in (
            self.tok_id_buf, self.pos_buf, self.mask_buf,
            self.logits_buf, self.argmax_idx_buf, self.argmax_val_buf,
            self.d2_in0, self.d2_in1,
            *self.k1_bufs.values(), *self.k2_bufs.values(),
        ):
            if hasattr(t, "deallocate"):
                t.deallocate(True)
        for s in self.streams_buf:
            s.deallocate(True)
        self.model.free_states(self.states)
