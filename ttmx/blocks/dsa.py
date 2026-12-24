"""Stock-ttnn-only DSA (DeepSeek-style Sparse MQA) layer + Top-2048 Indexer for NemoChonk-Nano-95B (TP=4).

Exact architecture per mistral-nemochonk-vllm (sparse_mqa.py:1-25):
  - n_heads = 16 (4 Q heads/chip, TP=4), n_kv_heads = 1 (replicated), head_dim = 256, NoPE (no RoPE)
  - Scale = 1 / sqrt(256) = 0.0625
  - Indexer (replicated): dim=3072, n_heads=4, head_dim=64, topk=2048, norm_eps=1e-6
    - idx_k = LayerNorm(Linear(x, indexer.wk), k_norm)
    - idx_q = Linear(LayerNorm(x, q_input_norm), indexer.wq_b) -> [T, 4, 64]
    - idx_w = Linear(x, indexer.weights_proj) -> [T, 4]
    - score(s) = sum_h idx_w[h] * relu(idx_q[h] . idx_k[s])
    - When cur_len > 2048, attend only to top-2048 tokens by score.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import ttnn

from ttmx.blocks.ops import (
    all_reduce_tp,
    exact_layernorm,
    make_1d_mcast_cfg,
    rep_mapper,
    to_norm_weight_fp32,
    to_weight_tile,
)
from ttmx.kernels.dsa_topk_indices import (
    run_dsa_iw_pack,
    run_dsa_topk_pipeline,
    topk_l1_bytes,
    workers_per_lane_for_B,
)
from ttmx.kernels.kv_block_copy import holds_rows
from ttmx.kernels.kv_row_append import append_kv_rows
from ttmx.kernels.row_kv_gather import gather_rows
from ttmx.kernels.sparse_kv_gather import run_sparse_kv_gather


def _make_idx_1d_pc(S: int, in0_block_w: int, relu: bool = False):
    """110-core 1D-mcast program config for indexer matmuls over S rows (saturates ~286 GB/s DRAM at 262K)."""
    per_core_N = max(1, -(-S // (32 * 110)))
    blocks = -(-per_core_N // 40)  # computed one after the other, so that the buffers fit L1
    out_block_w = -(-per_core_N // blocks)
    osw = next(w for w in (4, 3, 2, 1) if out_block_w % w == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=osw,
        out_block_h=1,
        out_block_w=out_block_w,
        per_core_M=1,
        per_core_N=blocks * out_block_w,
        fuse_batch=True,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if relu else None,
        mcast_in0=True,
    )


# What a step may hold in L1 next to the scores, and what may still be allocated after `l1_score_rows` was called.
L1_SCORE_MARGIN = 32 * 1024


def l1_score_bytes(rows: int, banks: int) -> int:
    """L1 per core to score `rows` rows of the indexer pool for up to 8 lanes with both results of `index_scores` in L1.

    Both are one tile high and lie page by page on all `banks` cores: the scores of each head in BF16, then those of each
    lane in FP32, which stay until the top-k has read them. The rest is circular buffers, which tt-metal puts at the other
    end of L1: of the first matmul next to the first result, of the second matmul and the top-k next to both.
    """
    pages = -(-rows // (32 * banks))
    block = min(40, -(-rows // (32 * 110)))  # at most, see `_make_idx_1d_pc`
    first = pages * 2048 + block * (2 * 2 * 2048 + 2048 + 4096)
    second = pages * (2048 + 4096) + max(block * (2 * 2048 + 4096) + 2 * 4096, topk_l1_bytes())
    return max(first, second)


def l1_score_rows(free: int, banks: int, tiers: Iterable[int]) -> int:
    """The largest of `tiers` (numbers of rows that steps score) that is scored in L1 when `free` bytes per core are free in
    one piece; every smaller one is too. 0 if none is."""
    limit = 0
    for rows in sorted(r for r in tiers if r >= 8192):
        if l1_score_bytes(rows, banks) + L1_SCORE_MARGIN > free:
            break
        limit = rows
    return limit


def alloc_lc1_scratch_bufs(mesh_device, B: int, K: int = 2048, layer_keys=None) -> dict:
    """Pre-allocate trace-safe LC1 sparse-decode scratch buffers (shared across DSA layers,
    with per-layer 64B `meta_by_layer` so each DSA layer tracks its own exact 17-bit pivot)."""
    rep = rep_mapper(mesh_device)
    n_w = workers_per_lane_for_B(B, max_s=262144)
    meta_default = ttnn.from_torch(torch.zeros((B, 16), dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    meta_by_layer = {}
    if layer_keys is not None:
        for lk in layer_keys:
            meta_by_layer[lk] = ttnn.from_torch(torch.zeros((B, 16), dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    return {
        "w_iw": ttnn.from_torch(torch.zeros((1, 1, B, B * 4), dtype=torch.float32), device=mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "coarse_hist": ttnn.from_torch(torch.zeros((B * n_w, 1024), dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
        "meta": meta_default,
        "meta_by_layer": meta_by_layer,
        "cand": ttnn.from_torch(torch.zeros((B * n_w, 2048 * 2), dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
        "counts": ttnn.from_torch(torch.zeros((B * n_w, 16), dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
        "out_idx": ttnn.from_torch(torch.zeros((B, K), dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
        "out_len": ttnn.from_torch(torch.zeros((B, 16), dtype=torch.int32), device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
        "k_sel": ttnn.from_torch(torch.zeros((1, B, K, 256), dtype=torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "v_sel": ttnn.from_torch(torch.zeros((1, B, K, 256), dtype=torch.bfloat16), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "mask_sel": ttnn.from_torch(torch.zeros((1, B, 1, K), dtype=torch.float32), device=mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
    }


def alloc_first_rows(mesh_device, rows: int) -> dict:
    """Buffers to gather a user's first `rows` rows of K and V, whatever its position is: `last` is the last of them."""
    make = lambda t, dtype, layout: ttnn.from_torch(t, device=mesh_device, dtype=dtype, layout=layout, mesh_mapper=rep_mapper(mesh_device))
    return {
        "last": make(torch.tensor([rows - 1], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        **{name: make(torch.zeros((1, 1, rows, 256), dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT) for name in ("k", "v")},
        "mask": make(torch.zeros((1, 1, 1, rows), dtype=torch.float32), ttnn.float32, ttnn.TILE_LAYOUT),
    }


def _pad_cols_rep(w_2d: torch.Tensor, pad_to: int = 32) -> torch.Tensor:
    out_dim, in_dim = w_2d.shape
    if out_dim >= pad_to:
        return w_2d
    pad = torch.zeros((pad_to - out_dim, in_dim), dtype=w_2d.dtype)
    return torch.cat([w_2d, pad], dim=0)


@dataclass
class DSAStateTT:
    # Paged BF16 KV cache for paged_update_cache + LC1 sparse gather
    k_cache_paged: object     # [num_blocks, 1, block_size, 256] BF16 TILE, or ROW_MAJOR with TTMX_ROW_POOL
    v_cache_paged: object     # as k_cache_paged
    page_table: object        # [1, num_blocks] int32 ROW_MAJOR
    idx_k_cache_paged: Optional[object] = None  # [num_blocks, 1, block_size, 64] BF16 TILE (LC1 on-device indexer K)
    # Flat host-mirrored or device caches for indexer & >2048 gather
    k_flat_host: Optional[torch.Tensor] = None      # [max_seq, 256] BF16 (CPU mirror for fast gather/prefill)
    v_flat_host: Optional[torch.Tensor] = None      # [max_seq, 256] BF16
    idx_k_cache: Optional[torch.Tensor] = None      # [cur_len, 64] FP32 (on device or host)
    cur_len: int = 0
    block_size: int = 64
    slot_row_offset: int = 0

    def deallocate(self):
        self.k_cache_paged.deallocate(True)
        self.v_cache_paged.deallocate(True)
        self.page_table.deallocate(True)
        if self.idx_k_cache_paged is not None:
            self.idx_k_cache_paged.deallocate(True)


class DSALayerTT:
    """Single NemoChonk DSA sparse-MQA layer on 1x4 P300x2 mesh (TP=4, 4 Q heads/chip, 1 KV head replicated)."""

    def __init__(self, mesh_device, store, layer_idx: int, params: dict, cfgs: dict, bfp8_classes: Optional[set] = None):
        self.md = mesh_device
        self.idx = layer_idx
        self.cfgs = cfgs
        self.bfp8_classes = bfp8_classes or set()
        dt_dsa = ttnn.bfloat8_b if "dsa_proj" in self.bfp8_classes else ttnn.bfloat16
        self.n_heads_total = params["n_heads"]   # 16
        self.n_heads = self.n_heads_total // 4   # 4
        self.head_dim = params["head_dim"]       # 256
        self.scale = self.head_dim ** -0.5

        dsa = params["dsa"]
        self.idx_n_heads = dsa["n_heads"]        # 4
        self.idx_head_dim = dsa["head_dim"]      # 64
        self.topk = dsa["topk"]                  # 2048
        self.idx_norm_eps = dsa["norm_eps"]      # 1e-6

        p = f"layers.{layer_idx}.attention"
        self.wq = to_weight_tile(mesh_device, store.get(f"{p}.wq.weight"), shard="col", dtype=dt_dsa)
        self.wk = to_weight_tile(mesh_device, store.get(f"{p}.wk.weight"), shard="rep", dtype=dt_dsa)
        self.wv = to_weight_tile(mesh_device, store.get(f"{p}.wv.weight"), shard="rep", dtype=dt_dsa)
        self.wo = to_weight_tile(mesh_device, store.get(f"{p}.wo.weight"), shard="row", dtype=dt_dsa)
        self.pc_wq = make_1d_mcast_cfg(3072, 1024, in0_block_w=12)
        self.pc_wkv = make_1d_mcast_cfg(3072, 256, in0_block_w=12)
        self.pc_idx_wk = make_1d_mcast_cfg(3072, 64, in0_block_w=12)
        self.pc_idx_wproj = make_1d_mcast_cfg(3072, 32, in0_block_w=12)
        self.pc_wo = make_1d_mcast_cfg(1024, 3072)
        self.kv_sh_mem = ttnn.create_sharded_memory_config(
            shape=(32, self.head_dim),
            core_grid=ttnn.CoreGrid(x=1, y=1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.idx_kv_sh_mem = ttnn.create_sharded_memory_config(
            shape=(32, self.idx_head_dim),
            core_grid=ttnn.CoreGrid(x=1, y=1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        # CoreCoord(1, 1): NO split-K across cores (fixes the pos >= 64 split-K reduction bug!)
        self.sdpa_pc_1x1 = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(1, 1),
            q_chunk_size=32,
            k_chunk_size=64,
            exp_approx_mode=False,
        )
        self.sdpa_pc_8x4 = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 4),
            q_chunk_size=32,
            k_chunk_size=64,
            exp_approx_mode=False,
        )
        # Constant 4 cores per lane across B in {1, 2, 4, 8} -> 0.0 bit-identical split-K tree!
        self.sdpa_pc_by_B = {
            b: ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(4, b),
                q_chunk_size=32,
                k_chunk_size=64,
                exp_approx_mode=False,
            )
            for b in (1, 2, 4, 8)
        }

        ip = f"{p}.indexer"
        self.idx_wk = to_weight_tile(mesh_device, store.get(f"{ip}.wk.weight"), shard="rep", dtype=dt_dsa)
        self.idx_k_norm_w = to_norm_weight_fp32(mesh_device, store.get(f"{ip}.k_norm.weight"))
        self.idx_k_norm_b = to_norm_weight_fp32(mesh_device, store.get(f"{ip}.k_norm.bias"))
        self.idx_q_norm_w = to_norm_weight_fp32(mesh_device, store.get(f"{ip}.q_input_norm.weight"))
        self.idx_q_norm_b = to_norm_weight_fp32(mesh_device, store.get(f"{ip}.q_input_norm.bias"))
        self.idx_wq_b = to_weight_tile(mesh_device, store.get(f"{ip}.wq_b.weight"), shard="rep", dtype=dt_dsa)
        self.idx_w_proj = to_weight_tile(
            mesh_device, _pad_cols_rep(store.get(f"{ip}.weights_proj.weight"), 32), shard="rep", dtype=dt_dsa
        )

    def init_state(self, max_seq_len: int = 4096, block_size: int = 64, in_rows: bool = False) -> DSAStateTT:
        """An empty state. With `in_rows` the K and V caches are row-major, a page for every row (see `gather_rows`)."""
        rep = rep_mapper(self.md)
        kv_layout = ttnn.ROW_MAJOR_LAYOUT if in_rows else ttnn.TILE_LAYOUT
        num_blocks = (max_seq_len + block_size - 1) // block_size
        k_paged = ttnn.from_torch(
            torch.zeros((num_blocks, 1, block_size, self.head_dim), dtype=torch.bfloat16),
            device=self.md,
            dtype=ttnn.bfloat16,
            layout=kv_layout,
            mesh_mapper=rep,
        )
        v_paged = ttnn.from_torch(
            torch.zeros((num_blocks, 1, block_size, self.head_dim), dtype=torch.bfloat16),
            device=self.md,
            dtype=ttnn.bfloat16,
            layout=kv_layout,
            mesh_mapper=rep,
        )
        idx_k_paged = ttnn.from_torch(
            torch.zeros((num_blocks, 1, block_size, self.idx_head_dim), dtype=torch.bfloat16),
            device=self.md,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep,
        )
        pt = ttnn.from_torch(
            torch.arange(num_blocks, dtype=torch.int32).reshape(1, num_blocks),
            device=self.md,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep,
        )
        return DSAStateTT(
            k_cache_paged=k_paged,
            v_cache_paged=v_paged,
            page_table=pt,
            idx_k_cache_paged=idx_k_paged,
            k_flat_host=torch.zeros((max_seq_len, self.head_dim), dtype=torch.bfloat16),
            v_flat_host=torch.zeros((max_seq_len, self.head_dim), dtype=torch.bfloat16),
            idx_k_cache=torch.zeros((max_seq_len, self.idx_head_dim), dtype=torch.float32),
            cur_len=0,
            block_size=block_size,
        )

    def compute_indexer_k_decode(self, x_bf16):
        """Fast 2-op BF16 L1 LayerNorm indexer key [1, 1, B, 64] BF16 for decode."""
        cfg = self.cfgs["hifi4_fp32"]
        ik = ttnn.linear(
            x_bf16, self.idx_wk, dtype=ttnn.bfloat16,
            program_config=self.pc_idx_wk, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        ik_n = ttnn.layer_norm(
            ik, weight=self.idx_k_norm_w, bias=self.idx_k_norm_b, epsilon=self.idx_norm_eps,
            memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        ik.deallocate(True)
        return ik_n

    def compute_indexer_k(self, x_bf16, linear=None):
        """Compute normalized indexer keys [1, 1, T, 64] FP32 on device."""
        cfg = self.cfgs["hifi4_fp32"]
        ik = (linear or ttnn.linear)(x_bf16, self.idx_wk, dtype=ttnn.float32, compute_kernel_config=cfg)
        ik_n = exact_layernorm(ik, self.idx_k_norm_w, self.idx_k_norm_b, self.idx_norm_eps, out_dtype=ttnn.float32)
        ik.deallocate(True)
        return ik_n

    def compute_indexer_scores_step(self, x_bf16, idx_k_all_tt, cur_len: int):
        """Compute indexer scores for a single query token x_bf16 [1, 1, 1, 3072] against idx_k_all_tt [1, 1, S, 64].
        Returns FP32 scores tensor [cur_len] on host (tiny: cur_len * 4 bytes).
        """
        cfg = self.cfgs["hifi4_fp32"]
        qn = exact_layernorm(x_bf16, self.idx_q_norm_w, self.idx_q_norm_b, self.idx_norm_eps, out_dtype=ttnn.bfloat16)
        iq_flat = ttnn.linear(qn, self.idx_wq_b, dtype=ttnn.float32, compute_kernel_config=cfg)  # [1, 1, 1, 256]
        qn.deallocate(True)
        iq = ttnn.reshape(iq_flat, (1, 1, self.idx_n_heads, self.idx_head_dim))  # [1, 1, 4, 64]
        iq_flat.deallocate(True)

        iw_pad = ttnn.linear(x_bf16, self.idx_w_proj, dtype=ttnn.float32, compute_kernel_config=cfg)  # [1, 1, 1, 32]
        iw = ttnn.slice(iw_pad, [0, 0, 0, 0], [1, 1, 1, self.idx_n_heads])  # [1, 1, 1, 4]
        iw_pad.deallocate(True)

        # scores_h = relu(iq @ idx_k_all^T) -> [1, 1, 4, S]
        ik_t = ttnn.transpose(idx_k_all_tt, -2, -1)  # [1, 1, 64, S]
        raw_sc = ttnn.matmul(iq, ik_t, dtype=ttnn.float32, compute_kernel_config=cfg)  # [1, 1, 4, S]
        iq.deallocate(True); ik_t.deallocate(True)
        rel_sc = ttnn.relu(raw_sc)
        raw_sc.deallocate(True)

        # weighted sum over 4 heads: iw [1, 1, 1, 4] @ rel_sc [1, 1, 4, S] -> [1, 1, 1, S]
        tot_sc = ttnn.matmul(iw, rel_sc, dtype=ttnn.float32, compute_kernel_config=cfg)
        iw.deallocate(True); rel_sc.deallocate(True)
        sc_host = ttnn.to_torch(ttnn.get_device_tensors(tot_sc)[0])[0, 0, 0, :cur_len].float()
        tot_sc.deallocate(True)
        return sc_host

    def forward_decode_step(self, x_bf16, state: DSAStateTT, use_paged_sdpa_if_short: bool = True, return_debug: bool = False):
        """Single-token DSA step for x_bf16 [1, 1, 1, 3072] BF16 TILE_LAYOUT. Returns [1, 1, 1, 3072] FP32."""
        cfg = self.cfgs["hifi4_fp32"]
        rep = rep_mapper(self.md)
        dbg = {}
        pos = state.cur_len
        cur_len = pos + 1
        fast_short = cur_len <= self.topk and use_paged_sdpa_if_short and not return_debug

        # 1. Q, K, V projections (11x10 1D-mcast; Q in DRAM for unsharded sdpa_decode)
        q_flat = ttnn.linear(x_bf16, self.wq, dtype=ttnn.bfloat16, program_config=self.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
        k_tok = ttnn.linear(x_bf16, self.wk, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        v_tok = ttnn.linear(x_bf16, self.wv, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)

        if fast_short:
            # 100% device-resident O(1) KV update + CoreCoord(1, 1) paged SDPA (ZERO host KV copies!)
            pos_tt = ttnn.from_torch(
                torch.tensor([pos], dtype=torch.int32),
                device=self.md,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=rep,
            )
            k_sh = ttnn.to_memory_config(k_tok, self.kv_sh_mem)
            v_sh = ttnn.to_memory_config(v_tok, self.kv_sh_mem)
            k_tok.deallocate(True); v_tok.deallocate(True)
            ttnn.experimental.paged_update_cache(state.k_cache_paged, k_sh, update_idxs_tensor=pos_tt, page_table=state.page_table)
            ttnn.experimental.paged_update_cache(state.v_cache_paged, v_sh, update_idxs_tensor=pos_tt, page_table=state.page_table)
            k_sh.deallocate(True); v_sh.deallocate(True)

            q_4h = ttnn.reshape(q_flat, (1, 1, self.n_heads, self.head_dim))
            q_flat.deallocate(True)
            o_4h = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_4h,
                state.k_cache_paged,
                state.v_cache_paged,
                cur_pos_tensor=pos_tt,
                page_table_tensor=state.page_table,
                scale=self.scale,
                program_config=self.sdpa_pc_1x1,
                compute_kernel_config=cfg,
            )
            q_4h.deallocate(True); pos_tt.deallocate(True)
            o_flat = ttnn.reshape(o_4h, (1, 1, 1, self.n_heads * self.head_dim))
            o_4h.deallocate(True)
            state.cur_len = cur_len
            y_partial = ttnn.linear(o_flat, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            o_flat.deallocate(True)
            y = all_reduce_tp(y_partial, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
            return y

        # Long-context (>2048) or debug path: mirror K/V/idx_K and run sparse top-2048 indexer + FP32 MQA
        k_host_row = ttnn.to_torch(ttnn.get_device_tensors(k_tok)[0])[0, 0, 0, :].to(torch.bfloat16)
        v_host_row = ttnn.to_torch(ttnn.get_device_tensors(v_tok)[0])[0, 0, 0, :].to(torch.bfloat16)
        state.k_flat_host[pos] = k_host_row
        state.v_flat_host[pos] = v_host_row
        k_tok.deallocate(True); v_tok.deallocate(True)

        ik_tok = self.compute_indexer_k(x_bf16)
        state.idx_k_cache[pos] = ttnn.to_torch(ttnn.get_device_tensors(ik_tok)[0])[0, 0, 0, :].float()
        ik_tok.deallocate(True)

        q_4h = ttnn.reshape(q_flat, (1, 1, self.n_heads, self.head_dim))
        q_flat.deallocate(True)

        if cur_len > self.topk:
            ik_all_tt = ttnn.from_torch(
                state.idx_k_cache[:cur_len].reshape(1, 1, cur_len, self.idx_head_dim),
                device=self.md,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=rep,
            )
            sc_host = self.compute_indexer_scores_step(x_bf16, ik_all_tt, cur_len)
            ik_all_tt.deallocate(True)
            sel = torch.topk(sc_host, k=self.topk, dim=-1).indices
            if return_debug:
                dbg["indexer_scores"] = sc_host
                dbg["topk_indices"] = sel
            k_sel_h = state.k_flat_host[sel]
            v_sel_h = state.v_flat_host[sel]
            sel_len = self.topk
        else:
            k_sel_h = state.k_flat_host[:cur_len]
            v_sel_h = state.v_flat_host[:cur_len]
            sel_len = cur_len

        # Sparse top-2048 MQA attention over selected [sel_len, 256] (exact FP32; avoids L1 CB clash on [4, 2048] softmax)
        q_host = torch.cat([ttnn.to_torch(d)[0, 0, : self.n_heads, :].float() for d in ttnn.get_device_tensors(q_4h)], dim=0)  # [16, 256]
        q_4h.deallocate(True)
        kf = k_sel_h.float()  # [sel_len, 256]
        vf = v_sel_h.float()  # [sel_len, 256]
        probs_h = torch.softmax((q_host @ kf.T) * self.scale, dim=-1)  # [16, sel_len]
        o_host = (probs_h @ vf).reshape(1, 1, 1, self.n_heads_total * self.head_dim).to(torch.bfloat16)
        col_m = ttnn.ShardTensor2dMesh(self.md, self.md.shape, dims=(None, -1))
        o_flat = ttnn.from_torch(o_host, device=self.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m)

        state.cur_len = cur_len
        y_partial = ttnn.linear(o_flat, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, compute_kernel_config=cfg)
        o_flat.deallocate(True)
        y = all_reduce_tp(y_partial, consume_input=True)
        return (y, dbg) if return_debug else y

    def forward_decode_inplace(self, x_bf16, state: DSAStateTT, pos_buf, mask_buf, kv_len_limit: Optional[int] = None, use_paged_sdpa: bool = False):
        """Trace-safe exact MQA decode: paged_update_cache + FP32 matmul/softmax (<=32K) or paged SDPA (65K-262K)."""
        cfg = self.cfgs["hifi4_fp32"]
        q_flat = ttnn.linear(x_bf16, self.wq, dtype=ttnn.bfloat16 if use_paged_sdpa else ttnn.float32, program_config=self.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
        k_tok = ttnn.linear(x_bf16, self.wk, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        v_tok = ttnn.linear(x_bf16, self.wv, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        k_sh = ttnn.to_memory_config(k_tok, self.kv_sh_mem)
        v_sh = ttnn.to_memory_config(v_tok, self.kv_sh_mem)
        k_tok.deallocate(True); v_tok.deallocate(True)
        ttnn.experimental.paged_update_cache(state.k_cache_paged, k_sh, update_idxs_tensor=pos_buf, page_table=state.page_table)
        ttnn.experimental.paged_update_cache(state.v_cache_paged, v_sh, update_idxs_tensor=pos_buf, page_table=state.page_table)
        k_sh.deallocate(True); v_sh.deallocate(True)

        q_4h = ttnn.reshape(q_flat, (1, 1, self.n_heads, self.head_dim))
        q_flat.deallocate(True)
        if use_paged_sdpa:
            o_4h = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_4h, state.k_cache_paged, state.v_cache_paged,
                cur_pos_tensor=pos_buf, page_table_tensor=state.page_table,
                scale=self.scale, program_config=self.sdpa_pc_8x4, compute_kernel_config=cfg,
            )
            q_4h.deallocate(True)
            o_flat = ttnn.reshape(o_4h, (1, 1, 1, self.n_heads * self.head_dim))
            o_4h.deallocate(True)
            y_partial = ttnn.linear(o_flat, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            o_flat.deallocate(True)
            return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
        max_len = state.k_cache_paged.shape[0] * state.block_size
        k2 = ttnn.reshape(state.k_cache_paged, (1, 1, max_len, self.head_dim))
        v2 = ttnn.reshape(state.v_cache_paged, (1, 1, max_len, self.head_dim))
        own_kv = False
        if kv_len_limit is not None and kv_len_limit < max_len:
            k2 = ttnn.slice(k2, [0, 0, 0, 0], [1, 1, kv_len_limit, self.head_dim])
            v2 = ttnn.slice(v2, [0, 0, 0, 0], [1, 1, kv_len_limit, self.head_dim])
            own_kv = True
        kt = ttnn.transpose(k2, -2, -1)
        if own_kv:
            k2.deallocate(True)
        sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
        q_4h.deallocate(True); kt.deallocate(True)
        scs = ttnn.mul(sc, self.scale); sc.deallocate(True)
        scm = ttnn.add(scs, mask_buf); scs.deallocate(True)
        pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
        o_4h_f = ttnn.matmul(pr, v2, dtype=ttnn.float32, compute_kernel_config=cfg)
        pr.deallocate(True)
        if own_kv:
            v2.deallocate(True)
        o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
        o_flat = ttnn.reshape(o_4h, (1, 1, 1, self.n_heads * self.head_dim))
        o_4h.deallocate(True)
        y_partial = ttnn.linear(o_flat, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        o_flat.deallocate(True)
        return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def forward_batched_paged_sdpa_inplace(
        self,
        x_bf16,
        k_pool,
        v_pool,
        B: int,
        pos_bufs: list,
        pt_rows: list,
        pos_B_buf,
        pt_B_buf,
    ):
        """M3b-2 Step A: 1-launch batched paged_scaled_dot_product_attention_decode across B lanes
        with fixed 4 cores/lane (CoreCoord(4, B)) -> 0.46 ms / 8 layers at B=8 (55x faster!),
        0.0 bit-identical to solo B=1 (CoreCoord(4, 1))."""
        cfg = self.cfgs["hifi4_fp32"]
        q_flat = ttnn.linear(
            x_bf16, self.wq, dtype=ttnn.bfloat16,
            program_config=self.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        k_tok = ttnn.linear(
            x_bf16, self.wk, dtype=ttnn.bfloat16,
            program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        v_tok = ttnn.linear(
            x_bf16, self.wv, dtype=ttnn.bfloat16,
            program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )

        q_lanes = []
        for b in range(B):
            kb = ttnn.slice(k_tok, [0, 0, b, 0], [1, 1, b + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            vb = ttnn.slice(v_tok, [0, 0, b, 0], [1, 1, b + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            k_sh = ttnn.to_memory_config(kb, self.kv_sh_mem)
            v_sh = ttnn.to_memory_config(vb, self.kv_sh_mem)
            kb.deallocate(True); vb.deallocate(True)
            ttnn.experimental.paged_update_cache(k_pool, k_sh, update_idxs_tensor=pos_bufs[b], page_table=pt_rows[b])
            ttnn.experimental.paged_update_cache(v_pool, v_sh, update_idxs_tensor=pos_bufs[b], page_table=pt_rows[b])
            k_sh.deallocate(True); v_sh.deallocate(True)

            qb = ttnn.slice(q_flat, [0, 0, b, 0], [1, 1, b + 1, self.n_heads * self.head_dim], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            q_4h = ttnn.reshape(qb, (1, 1, self.n_heads, self.head_dim))
            qb.deallocate(True)
            q_lanes.append(q_4h)

        q_flat.deallocate(True); k_tok.deallocate(True); v_tok.deallocate(True)
        q_B = ttnn.concat(q_lanes, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for ql in q_lanes:
            ql.deallocate(True)

        o_B = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q_B, k_pool, v_pool,
            cur_pos_tensor=pos_B_buf, page_table_tensor=pt_B_buf,
            scale=self.scale, program_config=self.sdpa_pc_by_B[B], compute_kernel_config=cfg,
        )
        q_B.deallocate(True)

        o_rows = []
        for b in range(B):
            ob = ttnn.slice(o_B, [0, b, 0, 0], [1, b + 1, self.n_heads, self.head_dim], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            o_1 = ttnn.reshape(ob, (1, 1, 1, self.n_heads * self.head_dim))
            ob.deallocate(True)
            o_rows.append(o_1)
        o_B.deallocate(True)

        o_flat = ttnn.concat(o_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for o_1 in o_rows:
            o_1.deallocate(True)
        y_partial = ttnn.linear(
            o_flat, self.wo, dtype=ttnn.float32,
            program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        o_flat.deallocate(True)
        return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def forward_batched_decode_inplace(
        self,
        x_bf16,
        slot_states: list,
        B: int,
        pos_bufs: list,
        mask_bufs: list,
        o_flat_buf,
        kv_len_limit: Optional[int] = None,
    ):
        """M3a trace-safe batched decode DSA (B in {2, 4, 8}):
        Batched wq/wk/wv/wo + per-lane [1, 1, 4, K] exact FP32 attention over each slot's own
        paged KV cache so softmax ALWAYS sees row 0..3 -> 0.0 bit-identical to solo B=1.
        """
        cfg = self.cfgs["hifi4_fp32"]
        q_flat = ttnn.linear(
            x_bf16, self.wq, dtype=ttnn.float32,
            program_config=self.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        k_tok = ttnn.linear(
            x_bf16, self.wk, dtype=ttnn.bfloat16,
            program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        v_tok = ttnn.linear(
            x_bf16, self.wv, dtype=ttnn.bfloat16,
            program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )

        o_rows = []
        for b in range(B):
            st = slot_states[b]
            kb = ttnn.slice(k_tok, [0, 0, b, 0], [1, 1, b + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            vb = ttnn.slice(v_tok, [0, 0, b, 0], [1, 1, b + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            k_sh = ttnn.to_memory_config(kb, self.kv_sh_mem)
            v_sh = ttnn.to_memory_config(vb, self.kv_sh_mem)
            kb.deallocate(True); vb.deallocate(True)
            ttnn.experimental.paged_update_cache(st.k_cache_paged, k_sh, update_idxs_tensor=pos_bufs[b], page_table=st.page_table)
            ttnn.experimental.paged_update_cache(st.v_cache_paged, v_sh, update_idxs_tensor=pos_bufs[b], page_table=st.page_table)
            k_sh.deallocate(True); v_sh.deallocate(True)

            qb = ttnn.slice(q_flat, [0, 0, b, 0], [1, 1, b + 1, self.n_heads * self.head_dim])
            q_4h = ttnn.reshape(qb, (1, 1, self.n_heads, self.head_dim))
            qb.deallocate(True)

            max_len = st.k_cache_paged.shape[0] * st.block_size
            k2 = ttnn.reshape(st.k_cache_paged, (1, 1, max_len, self.head_dim))
            v2 = ttnn.reshape(st.v_cache_paged, (1, 1, max_len, self.head_dim))
            own_kv = False
            if kv_len_limit is not None and kv_len_limit < max_len:
                k2 = ttnn.slice(k2, [0, 0, 0, 0], [1, 1, kv_len_limit, self.head_dim])
                v2 = ttnn.slice(v2, [0, 0, 0, 0], [1, 1, kv_len_limit, self.head_dim])
                own_kv = True
            kt = ttnn.transpose(k2, -2, -1)
            if own_kv:
                k2.deallocate(True)
            sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
            q_4h.deallocate(True); kt.deallocate(True)
            scs = ttnn.mul(sc, self.scale); sc.deallocate(True)
            scm = ttnn.add(scs, mask_bufs[b]); scs.deallocate(True)
            pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
            o_4h_f = ttnn.matmul(pr, v2, dtype=ttnn.float32, compute_kernel_config=cfg)
            pr.deallocate(True)
            if own_kv:
                v2.deallocate(True)
            o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
            o_1 = ttnn.reshape(o_4h, (1, 1, 1, self.n_heads * self.head_dim))
            o_4h.deallocate(True)
            o_rows.append(o_1)

        q_flat.deallocate(True); k_tok.deallocate(True); v_tok.deallocate(True)
        o_flat = ttnn.concat(o_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for o_1 in o_rows:
            o_1.deallocate(True)
        y_partial = ttnn.linear(
            o_flat, self.wo, dtype=ttnn.float32,
            program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        o_flat.deallocate(True)
        return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def forward_verify_M_inplace(self, x_bf16, state: DSAStateTT, M: int, pos_bufs: list, mask_M_buf, kv_len_limit: Optional[int] = None, use_paged_sdpa: bool = False):
        """Trace-safe M-row exact MQA verify (M in {2, 4}): bit-identical with M=1."""
        cfg = self.cfgs["hifi4_fp32"]
        q_flat = ttnn.linear(x_bf16, self.wq, dtype=ttnn.bfloat16 if use_paged_sdpa else ttnn.float32, program_config=self.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
        k_tok = ttnn.linear(x_bf16, self.wk, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        v_tok = ttnn.linear(x_bf16, self.wv, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)

        for r in range(M):
            kr = ttnn.slice(k_tok, [0, 0, r, 0], [1, 1, r + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            vr = ttnn.slice(v_tok, [0, 0, r, 0], [1, 1, r + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            k_sh = ttnn.to_memory_config(kr, self.kv_sh_mem)
            v_sh = ttnn.to_memory_config(vr, self.kv_sh_mem)
            kr.deallocate(True); vr.deallocate(True)
            ttnn.experimental.paged_update_cache(state.k_cache_paged, k_sh, update_idxs_tensor=pos_bufs[r], page_table=state.page_table)
            ttnn.experimental.paged_update_cache(state.v_cache_paged, v_sh, update_idxs_tensor=pos_bufs[r], page_table=state.page_table)
            k_sh.deallocate(True); v_sh.deallocate(True)
        k_tok.deallocate(True); v_tok.deallocate(True)

        if use_paged_sdpa:
            o_rows = []
            for r in range(M):
                qr = ttnn.slice(q_flat, [0, 0, r, 0], [1, 1, r + 1, self.n_heads * self.head_dim], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                q_4h = ttnn.reshape(qr, (1, 1, self.n_heads, self.head_dim)); qr.deallocate(True)
                o_4h = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    q_4h, state.k_cache_paged, state.v_cache_paged,
                    cur_pos_tensor=pos_bufs[r], page_table_tensor=state.page_table,
                    scale=self.scale, program_config=self.sdpa_pc_8x4, compute_kernel_config=cfg,
                )
                q_4h.deallocate(True)
                o_1 = ttnn.reshape(o_4h, (1, 1, 1, self.n_heads * self.head_dim)); o_4h.deallocate(True)
                o_rows.append(o_1)
            q_flat.deallocate(True)
            o_flat = ttnn.concat(o_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for o_1 in o_rows:
                o_1.deallocate(True)
            y_partial = ttnn.linear(o_flat, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            o_flat.deallocate(True)
            return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

        q_4h = ttnn.reshape(q_flat, (1, M, self.n_heads, self.head_dim))
        q_flat.deallocate(True)
        max_len = state.k_cache_paged.shape[0] * state.block_size
        k2 = ttnn.reshape(state.k_cache_paged, (1, 1, max_len, self.head_dim))
        v2 = ttnn.reshape(state.v_cache_paged, (1, 1, max_len, self.head_dim))
        own_kv = False
        if kv_len_limit is not None and kv_len_limit < max_len:
            k2 = ttnn.slice(k2, [0, 0, 0, 0], [1, 1, kv_len_limit, self.head_dim])
            v2 = ttnn.slice(v2, [0, 0, 0, 0], [1, 1, kv_len_limit, self.head_dim])
            own_kv = True
        kt = ttnn.transpose(k2, -2, -1)
        if own_kv:
            k2.deallocate(True)
        sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
        q_4h.deallocate(True); kt.deallocate(True)
        scs = ttnn.mul(sc, self.scale); sc.deallocate(True)
        scm = ttnn.add(scs, mask_M_buf); scs.deallocate(True)
        pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
        o_4h_f = ttnn.matmul(pr, v2, dtype=ttnn.float32, compute_kernel_config=cfg)
        pr.deallocate(True)
        if own_kv:
            v2.deallocate(True)
        o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
        o_flat = ttnn.reshape(o_4h, (1, 1, M, self.n_heads * self.head_dim))
        o_4h.deallocate(True)
        y_partial = ttnn.linear(o_flat, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        o_flat.deallocate(True)
        return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def _append_per_lane(self, k_tok, v_tok, ik_tok, k_pool, v_pool, idx_k_pool, B: int, pos_bufs, pt_rows) -> None:
        """Append row b of the new K, V and indexer rows for every lane, one stock update per row; frees the rows."""
        if B == 1:
            k_sh = ttnn.to_memory_config(k_tok, self.kv_sh_mem)
            v_sh = ttnn.to_memory_config(v_tok, self.kv_sh_mem)
            ik_sh = ttnn.to_memory_config(ik_tok, self.idx_kv_sh_mem)
            k_tok.deallocate(True); v_tok.deallocate(True); ik_tok.deallocate(True)
            ttnn.experimental.paged_update_cache(k_pool, k_sh, update_idxs_tensor=pos_bufs[0], page_table=pt_rows[0])
            ttnn.experimental.paged_update_cache(v_pool, v_sh, update_idxs_tensor=pos_bufs[0], page_table=pt_rows[0])
            ttnn.experimental.paged_update_cache(idx_k_pool, ik_sh, update_idxs_tensor=pos_bufs[0], page_table=pt_rows[0])
            k_sh.deallocate(True); v_sh.deallocate(True); ik_sh.deallocate(True)
        else:
            for b in range(B):
                kb = ttnn.slice(k_tok, [0, 0, b, 0], [1, 1, b + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
                vb = ttnn.slice(v_tok, [0, 0, b, 0], [1, 1, b + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
                ikb = ttnn.slice(ik_tok, [0, 0, b, 0], [1, 1, b + 1, self.idx_head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
                k_sh = ttnn.to_memory_config(kb, self.kv_sh_mem)
                v_sh = ttnn.to_memory_config(vb, self.kv_sh_mem)
                ik_sh = ttnn.to_memory_config(ikb, self.idx_kv_sh_mem)
                kb.deallocate(True); vb.deallocate(True); ikb.deallocate(True)
                ttnn.experimental.paged_update_cache(k_pool, k_sh, update_idxs_tensor=pos_bufs[b], page_table=pt_rows[b])
                ttnn.experimental.paged_update_cache(v_pool, v_sh, update_idxs_tensor=pos_bufs[b], page_table=pt_rows[b])
                ttnn.experimental.paged_update_cache(idx_k_pool, ik_sh, update_idxs_tensor=pos_bufs[b], page_table=pt_rows[b])
                k_sh.deallocate(True); v_sh.deallocate(True); ik_sh.deallocate(True)
            k_tok.deallocate(True); v_tok.deallocate(True); ik_tok.deallocate(True)

    l1_score_rows = 0  # up to this many rows the results of `index_scores` lie in L1, see the function of this name

    def index_scores(self, iq, w_iw, idx_k_pool, rows: int, inner_blocks: int = 1):
        """FP32 scores of the first `rows` rows of the indexer pool for every lane; frees `iq`.

        The sum over a key must run in one inner block for every number of rows. In several blocks each gets a sum of its
        own, and adding those rounds differently: now and then a score has another last bit, which can change which rows
        are selected, and then a request's tokens would depend on the tier. `inner_blocks` is there to check that.
        """
        cfg, pool_len = self.cfgs["hifi4_fp32"], int(idx_k_pool.shape[0]) * int(idx_k_pool.shape[2])
        ik_2d = ttnn.reshape(idx_k_pool, (1, 1, pool_len, self.idx_head_dim))
        own_ik = rows < pool_len
        ik_use = ttnn.slice(ik_2d, [0, 0, 0, 0], [1, 1, rows, self.idx_head_dim]) if own_ik else ik_2d
        ik_2d.deallocate(False)
        fits = rows >= 8192
        place = ttnn.L1_MEMORY_CONFIG if fits and rows <= self.l1_score_rows else ttnn.DRAM_MEMORY_CONFIG
        inner = -(-self.idx_head_dim // 32)
        rel_sc = ttnn.matmul(
            iq, ik_use, transpose_b=True, dtype=ttnn.bfloat16, memory_config=place,
            activation=None if fits else "relu",
            program_config=_make_idx_1d_pc(rows, in0_block_w=inner // inner_blocks, relu=True) if fits else None, compute_kernel_config=cfg,
        )
        iq.deallocate(True)
        if own_ik:
            ik_use.deallocate(True)
        tot_sc = ttnn.matmul(
            w_iw, rel_sc, dtype=ttnn.float32, memory_config=place,
            program_config=_make_idx_1d_pc(rows, in0_block_w=1) if fits else None, compute_kernel_config=cfg)
        rel_sc.deallocate(True)
        return tot_sc

    def forward_sparse_decode_inplace(
        self,
        x_bf16,
        k_pool,
        v_pool,
        idx_k_pool,
        B: int,
        pos_bufs: list,
        pt_rows: list,
        pos_B_buf,
        pt_B_buf,
        lc1_bufs: dict,
        kv_len_limit: Optional[int] = None,
        layer_key=None,
        direct_mask_buf=None,
        direct_row_offset: int = 0,
        fused_append: bool = False,
        first_block: int = 1,
    ):
        """LC1 Unified On-Device Sparse Top-2048 Exact FP32 MQA Decode for ALL callers
        (B=1 plain, M=2/4 verify, and B=2/4/8 batched lanes) and ALL context lengths (0..262K).

        - At cur_len <= 2048: attends 0..cur_len-1 identically (0.0 vs dense FP32 MQA).
        - At cur_len > 2048: scores idx_k_pool on-device, selects top-2048 in strictly ascending
          order, gathers K/V from fragmented paged pools, and runs exact FP32 MQA in O(2048).
        - 0.0 bit-identical across B=1, verify M=2/4, and B=2/4/8!
        - `fused_append` writes the new K, V and indexer rows of all lanes in one launch instead of 9 per lane.
          `first_block`: see `append_kv_rows`.
        - The K and V pools hold tiles or rows. Rows need `fused_append`.
        """
        in_rows = holds_rows(k_pool)
        gather = gather_rows if in_rows else run_sparse_kv_gather
        cfg = self.cfgs["hifi4_fp32"]
        q_flat = ttnn.linear(
            x_bf16, self.wq, dtype=ttnn.float32,
            program_config=self.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        k_tok = ttnn.linear(
            x_bf16, self.wk, dtype=ttnn.bfloat16,
            program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        v_tok = ttnn.linear(
            x_bf16, self.wv, dtype=ttnn.bfloat16,
            program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        ik_tok = self.compute_indexer_k_decode(x_bf16)

        if fused_append:
            append_kv_rows([(k_tok, k_pool), (v_tok, v_pool), (ik_tok, idx_k_pool)], pos_B_buf, pt_B_buf, rows=B, first_block=first_block)
            k_tok.deallocate(True); v_tok.deallocate(True); ik_tok.deallocate(True)
        elif in_rows:
            raise ValueError("a KV pool of rows needs the fused append")
        else:
            self._append_per_lane(k_tok, v_tok, ik_tok, k_pool, v_pool, idx_k_pool, B, pos_bufs, pt_rows)

        num_blocks = int(idx_k_pool.shape[0])
        block_size = int(idx_k_pool.shape[2])
        pool_len = num_blocks * block_size
        skip_sparse = (kv_len_limit is not None and kv_len_limit <= self.topk)

        if not skip_sparse:
            qn = ttnn.layer_norm(
                x_bf16, weight=self.idx_q_norm_w, bias=self.idx_q_norm_b, epsilon=self.idx_norm_eps,
                memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
            )
            iq_flat = ttnn.linear(
                qn, self.idx_wq_b, dtype=ttnn.bfloat16,
                program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
            )
            qn.deallocate(True)
            if B == 1:
                iq = ttnn.reshape(iq_flat, (1, 1, self.idx_n_heads, self.idx_head_dim))
                iq_flat.deallocate(True)
            else:
                iq_rm = ttnn.to_layout(iq_flat, ttnn.ROW_MAJOR_LAYOUT)
                iq_flat.deallocate(True)
                iq_rm_r = ttnn.reshape(iq_rm, (1, 1, B * self.idx_n_heads, self.idx_head_dim))
                iq_rm.deallocate(False)
                iq = ttnn.to_layout(iq_rm_r, ttnn.TILE_LAYOUT)
                iq_rm_r.deallocate(True)

            iw_pad = ttnn.linear(
                x_bf16, self.idx_w_proj, dtype=ttnn.float32,
                program_config=self.pc_idx_wproj, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
            )
            run_dsa_iw_pack(iw_pad, lc1_bufs["w_iw"], B=B)
            iw_pad.deallocate(True)

            tot_sc = self.index_scores(iq, lc1_bufs["w_iw"], idx_k_pool, min(kv_len_limit or pool_len, pool_len))

            meta_t = lc1_bufs.get("meta_by_layer", {}).get(layer_key, lc1_bufs["meta"])
            run_dsa_topk_pipeline(
                tot_sc, pos_B_buf, pt_B_buf,
                lc1_bufs["coarse_hist"], meta_t, lc1_bufs["cand"], lc1_bufs["counts"],
                lc1_bufs["out_idx"], lc1_bufs["out_len"],
                B=B, K=self.topk, max_blocks=num_blocks, max_seq_len=pool_len,
                skip_sparse_stages=False,
            )
            tot_sc.deallocate(True)
            gather(
                k_pool, v_pool, lc1_bufs["out_idx"], lc1_bufs["out_len"], pt_B_buf,
                lc1_bufs["k_sel"], lc1_bufs["v_sel"], lc1_bufs["mask_sel"],
                B=B, K=self.topk, direct_pos=False,
            )
        else:
            if direct_mask_buf is not None:
                own_kv = False
            if direct_mask_buf is not None and in_rows:  # the rows of a verify step are one user's: they share K and V
                first = lc1_bufs["first_rows"]
                gather_rows(k_pool, v_pool, first["last"], first["last"], pt_B_buf, first["k"], first["v"], first["mask"], B=1, K=int(kv_len_limit), direct_pos=True)
                k_use, v_use = first["k"], first["v"]
            elif direct_mask_buf is not None:
                # Zero-copy <= 2048 fast path for contiguous single-stream page tables (skips gather kernel!)
                k2 = ttnn.reshape(k_pool, (1, 1, pool_len, self.head_dim))
                v2 = ttnn.reshape(v_pool, (1, 1, pool_len, self.head_dim))
                r0 = int(direct_row_offset)
                if r0 == 0 and kv_len_limit >= pool_len:
                    k_use, v_use = k2, v2
                else:
                    k_use = ttnn.slice(k2, [0, 0, r0, 0], [1, 1, r0 + kv_len_limit, self.head_dim])
                    v_use = ttnn.slice(v2, [0, 0, r0, 0], [1, 1, r0 + kv_len_limit, self.head_dim])
                    own_kv = True
                k2.deallocate(False); v2.deallocate(False)
            if direct_mask_buf is not None:
                q_4h = ttnn.reshape(q_flat, (1, B, self.n_heads, self.head_dim))
                q_flat.deallocate(True)
                kt = ttnn.transpose(k_use, -2, -1)
                if own_kv:
                    k_use.deallocate(True)
                sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
                q_4h.deallocate(True); kt.deallocate(True)
                scs = ttnn.mul(sc, self.scale); sc.deallocate(True)
                scm = ttnn.add(scs, direct_mask_buf); scs.deallocate(True)
                pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
                o_4h_f = ttnn.matmul(pr, v_use, dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
                if own_kv:
                    v_use.deallocate(True)
                o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
                o_flat = ttnn.reshape(o_4h, (1, 1, B, self.n_heads * self.head_dim))
                o_4h.deallocate(True)
                y_partial = ttnn.linear(
                    o_flat, self.wo, dtype=ttnn.float32,
                    program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
                )
                o_flat.deallocate(True)
                return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
            gather(
                k_pool, v_pool, lc1_bufs["out_idx"], pos_B_buf, pt_B_buf,
                lc1_bufs["k_sel"], lc1_bufs["v_sel"], lc1_bufs["mask_sel"],
                B=B, K=self.topk, direct_pos=True,
            )

        q_4h = ttnn.reshape(q_flat, (1, B, self.n_heads, self.head_dim))
        q_flat.deallocate(True)
        kt = ttnn.transpose(lc1_bufs["k_sel"], -2, -1)
        sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
        q_4h.deallocate(True); kt.deallocate(True)
        scs = ttnn.mul(sc, self.scale); sc.deallocate(True)
        scm = ttnn.add(scs, lc1_bufs["mask_sel"]); scs.deallocate(True)
        pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
        o_4h_f = ttnn.matmul(pr, lc1_bufs["v_sel"], dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
        o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
        o_flat = ttnn.reshape(o_4h, (1, 1, B, self.n_heads * self.head_dim))
        o_4h.deallocate(True)
        y_partial = ttnn.linear(
            o_flat, self.wo, dtype=ttnn.float32,
            program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        o_flat.deallocate(True)
        return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def forward_batched_sparse_decode_inplace(
        self,
        x_bf16,
        slot_states: list,
        B: int,
        pos_bufs: list,
        lc1_b1_bufs: dict,
        kv_len_limit: Optional[int] = None,
    ):
        """LC1 Unified Sparse Top-2048 Exact FP32 MQA for per-slot batched decode (B in {2, 4, 8}).
        Uses batched wq/wk/wv/idx_k/idx_q/idx_w/wo + exact B=1 LC1 sparse topk/gather/MQA per lane
        so every lane is 0.0 bit-identical to solo B=1 at ALL context lengths (0..262K) with zero
        KV memory doubling!"""
        cfg = self.cfgs["hifi4_fp32"]
        q_flat = ttnn.linear(
            x_bf16, self.wq, dtype=ttnn.float32,
            program_config=self.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        k_tok = ttnn.linear(
            x_bf16, self.wk, dtype=ttnn.bfloat16,
            program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        v_tok = ttnn.linear(
            x_bf16, self.wv, dtype=ttnn.bfloat16,
            program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        ik_tok = self.compute_indexer_k_decode(x_bf16)

        skip_sparse = (kv_len_limit is not None and kv_len_limit <= self.topk)
        iq_flat_all = None
        iw_pad_all = None
        if not skip_sparse:
            qn = exact_layernorm(x_bf16, self.idx_q_norm_w, self.idx_q_norm_b, self.idx_norm_eps, out_dtype=ttnn.bfloat16)
            iq_flat_all = ttnn.linear(qn, self.idx_wq_b, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
            qn.deallocate(True)
            iw_pad_all = ttnn.linear(x_bf16, self.idx_w_proj, dtype=ttnn.float32, compute_kernel_config=cfg)

        o_rows = []
        for b in range(B):
            st = slot_states[b]
            kb = ttnn.slice(k_tok, [0, 0, b, 0], [1, 1, b + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            vb = ttnn.slice(v_tok, [0, 0, b, 0], [1, 1, b + 1, self.head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            ikb = ttnn.slice(ik_tok, [0, 0, b, 0], [1, 1, b + 1, self.idx_head_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
            k_sh = ttnn.to_memory_config(kb, self.kv_sh_mem)
            v_sh = ttnn.to_memory_config(vb, self.kv_sh_mem)
            ik_sh = ttnn.to_memory_config(ikb, self.idx_kv_sh_mem)
            kb.deallocate(True); vb.deallocate(True); ikb.deallocate(True)
            ttnn.experimental.paged_update_cache(st.k_cache_paged, k_sh, update_idxs_tensor=pos_bufs[b], page_table=st.page_table)
            ttnn.experimental.paged_update_cache(st.v_cache_paged, v_sh, update_idxs_tensor=pos_bufs[b], page_table=st.page_table)
            ttnn.experimental.paged_update_cache(st.idx_k_cache_paged, ik_sh, update_idxs_tensor=pos_bufs[b], page_table=st.page_table)
            k_sh.deallocate(True); v_sh.deallocate(True); ik_sh.deallocate(True)

            num_blocks = int(st.idx_k_cache_paged.shape[0])
            block_size = int(st.idx_k_cache_paged.shape[2])
            pool_len = num_blocks * block_size

            if not skip_sparse:
                iq_row = ttnn.slice(iq_flat_all, [0, 0, b, 0], [1, 1, b + 1, self.idx_n_heads * self.idx_head_dim])
                iq_b = ttnn.reshape(iq_row, (1, 1, self.idx_n_heads, self.idx_head_dim))
                iq_row.deallocate(True)
                iw_row = ttnn.slice(iw_pad_all, [0, 0, b, 0], [1, 1, b + 1, 32])
                run_dsa_iw_pack(iw_row, lc1_b1_bufs["w_iw"], B=1)
                iw_row.deallocate(True)

                ik_2d = ttnn.reshape(st.idx_k_cache_paged, (1, 1, pool_len, self.idx_head_dim))
                own_ik = False
                if kv_len_limit is not None and kv_len_limit < pool_len:
                    ik_use = ttnn.slice(ik_2d, [0, 0, 0, 0], [1, 1, kv_len_limit, self.idx_head_dim])
                    own_ik = True
                else:
                    ik_use = ik_2d
                ik_t = ttnn.transpose(ik_use, -2, -1)
                if own_ik:
                    ik_use.deallocate(True)
                ik_2d.deallocate(False)

                S_eff = int(ik_t.shape[3])
                pc_mm1 = _make_idx_1d_pc(S_eff, in0_block_w=2, relu=True) if S_eff >= 8192 else None
                pc_mm2 = _make_idx_1d_pc(S_eff, in0_block_w=1, relu=False) if S_eff >= 8192 else None
                rel_sc = ttnn.matmul(
                    iq_b, ik_t, dtype=ttnn.float32,
                    activation=None if pc_mm1 is not None else "relu",
                    program_config=pc_mm1, compute_kernel_config=cfg,
                )
                iq_b.deallocate(True); ik_t.deallocate(True)
                tot_sc = ttnn.matmul(lc1_b1_bufs["w_iw"], rel_sc, dtype=ttnn.float32, program_config=pc_mm2, compute_kernel_config=cfg)
                rel_sc.deallocate(True)
                run_dsa_topk_pipeline(
                    tot_sc, pos_bufs[b], st.page_table,
                    lc1_b1_bufs["coarse_hist"], lc1_b1_bufs["meta"], lc1_b1_bufs["cand"], lc1_b1_bufs["counts"],
                    lc1_b1_bufs["out_idx"], lc1_b1_bufs["out_len"],
                    B=1, K=self.topk, max_blocks=num_blocks, max_seq_len=pool_len, skip_sparse_stages=False,
                )
                tot_sc.deallocate(True)
                run_sparse_kv_gather(
                    st.k_cache_paged, st.v_cache_paged, lc1_b1_bufs["out_idx"], lc1_b1_bufs["out_len"], st.page_table,
                    lc1_b1_bufs["k_sel"], lc1_b1_bufs["v_sel"], lc1_b1_bufs["mask_sel"],
                    B=1, K=self.topk, direct_pos=False,
                )
            else:
                run_sparse_kv_gather(
                    st.k_cache_paged, st.v_cache_paged, lc1_b1_bufs["out_idx"], pos_bufs[b], st.page_table,
                    lc1_b1_bufs["k_sel"], lc1_b1_bufs["v_sel"], lc1_b1_bufs["mask_sel"],
                    B=1, K=self.topk, direct_pos=True,
                )

            qb = ttnn.slice(q_flat, [0, 0, b, 0], [1, 1, b + 1, self.n_heads * self.head_dim])
            q_4h = ttnn.reshape(qb, (1, 1, self.n_heads, self.head_dim))
            qb.deallocate(True)
            kt = ttnn.transpose(lc1_b1_bufs["k_sel"], -2, -1)
            sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
            q_4h.deallocate(True); kt.deallocate(True)
            scs = ttnn.mul(sc, self.scale); sc.deallocate(True)
            scm = ttnn.add(scs, lc1_b1_bufs["mask_sel"]); scs.deallocate(True)
            pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
            o_4h_f = ttnn.matmul(pr, lc1_b1_bufs["v_sel"], dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
            o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
            o_1 = ttnn.reshape(o_4h, (1, 1, 1, self.n_heads * self.head_dim))
            o_4h.deallocate(True)
            o_rows.append(o_1)

        if iq_flat_all is not None:
            iq_flat_all.deallocate(True)
        if iw_pad_all is not None:
            iw_pad_all.deallocate(True)
        q_flat.deallocate(True); k_tok.deallocate(True); v_tok.deallocate(True); ik_tok.deallocate(True)
        o_flat = ttnn.concat(o_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for o_1 in o_rows:
            o_1.deallocate(True)
        y_partial = ttnn.linear(
            o_flat, self.wo, dtype=ttnn.float32,
            program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        o_flat.deallocate(True)
        return all_reduce_tp(y_partial, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def deallocate(self):
        for t in (
            self.wq, self.wk, self.wv, self.wo,
            self.idx_wk, self.idx_k_norm_w, self.idx_k_norm_b,
            self.idx_q_norm_w, self.idx_q_norm_b, self.idx_wq_b, self.idx_w_proj,
        ):
            t.deallocate(True)
