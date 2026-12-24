# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Prefill attention above 2,048 tokens through tt-metal's sparse ops.

`indexer_score_dsa` scores the prompt so far, `topk_large_indices` takes the best 2,048 keys of every query, and
`sparse_sdpa` attends to them in HiFi4 with FP32 accumulation. The queries of a chunk are split over the four chips.

The ops need keys and values in token order. A workspace of fixed size holds them, filled from the paged cache through
the prompt's block table before each layer. Its size and the shapes of all ops depend on the chunk size only, never on
the position or on where the blocks lie, so no prompt compiles a program that the warmup has not compiled.
"""
from __future__ import annotations

from typing import List, Sequence

import ttnn

from ttmx.blocks.ops import all_gather_tp, exact_layernorm, safe_reshape_tile
from ttmx.kernels.kv_block_copy import BLOCK_ROWS, copy_blocks, holds_rows

MAX_TOKENS = 262144
QUERY_STEP = 1024  # queries scored at once: the score rows of 1,024 queries take 128 MiB per chip
QUERY_UNIT = 128  # one tile row of queries per chip
_SLAB = 4096  # rows of [V | K] untilized at once


def write_chunk(chunk: ttnn.Tensor, cache: ttnn.Tensor, blocks: Sequence[int]) -> None:
    """Write [1, 1, 64 n, D] to the n given blocks of a paged cache."""
    copy_blocks(chunk, cache, list(enumerate(blocks)))


class SparsePrefillWorkspace:
    """Indexer keys (tiles) and [V | K] (row-major) of one prompt in token order: 324 MiB per chip, used layer by layer.

    Create it before any trace is captured. It lives as long as the model, so it never overlaps trace scratch.
    """

    def __init__(self, md) -> None:
        def empty(rows: int, width: int, layout):
            return ttnn.empty([1, 1, rows, width], dtype=ttnn.bfloat16, layout=layout, device=md,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)

        self.index_keys = empty(MAX_TOKENS, 128, ttnn.TILE_LAYOUT)
        self.values_keys = empty(MAX_TOKENS, 512, ttnn.ROW_MAJOR_LAYOUT)
        self._slab = empty(_SLAB, 512, ttnn.TILE_LAYOUT)

    def fill(self, state, blocks: Sequence[int]) -> None:
        """Copy the given blocks of the paged caches here, in this order. Rows after them keep old data."""
        if len(blocks) * BLOCK_ROWS > MAX_TOKENS:
            raise ValueError(f"{len(blocks)} blocks do not fit in the {MAX_TOKENS} rows of the sparse prefill workspace")
        copy_blocks(state.idx_k_cache_paged, self.index_keys, [(b, i) for i, b in enumerate(blocks)])
        if holds_rows(state.k_cache_paged):
            pairs = [(b, i) for i, b in enumerate(blocks)]
            copy_blocks(state.v_cache_paged, self.values_keys, pairs)
            copy_blocks(state.k_cache_paged, self.values_keys, pairs, dst_col=256)
            return
        per_slab = _SLAB // BLOCK_ROWS
        for first in range(0, len(blocks), per_slab):
            pairs = [(b, i) for i, b in enumerate(blocks[first : first + per_slab])]
            copy_blocks(state.v_cache_paged, self._slab, pairs)
            copy_blocks(state.k_cache_paged, self._slab, pairs, dst_col=256)
            rows = ttnn.to_layout(self._slab, ttnn.ROW_MAJOR_LAYOUT)
            row = first * BLOCK_ROWS
            ttnn.experimental.slice_write(rows, self.values_keys, [0, 0, row, 0], [1, 1, row + _SLAB, 512], [1, 1, 1, 1])
            rows.deallocate(True)


def sparse_attention(layer, workspace: SparsePrefillWorkspace, state, q_tt, x_bf16, *, pos0: int, kv_len: int,
                     blocks: Sequence[int]) -> ttnn.Tensor:
    """Attention output [1, 1, C, 1024] per chip (its 4 heads), BF16, for the C queries at `pos0`. Frees `q_tt`.

    `blocks` hold the caches of tokens 0..kv_len-1, this chunk included. Queries at or after `kv_len` are padding.
    """
    C, hd = int(x_bf16.shape[2]), layer.idx_head_dim
    cfg = layer.cfgs["hifi4_fp32"]
    workspace.fill(state, blocks)

    weights = ttnn.linear(x_bf16, layer.idx_w_proj, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
    normed = exact_layernorm(x_bf16, layer.idx_q_norm_w, layer.idx_q_norm_b, layer.idx_norm_eps, out_dtype=ttnn.bfloat16)
    index_q = ttnn.linear(normed, layer.idx_wq_b, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
    normed.deallocate(True)
    q_local = ttnn.typecast(q_tt, ttnn.bfloat16)
    q_tt.deallocate(True)
    q_all = all_gather_tp(q_local, dim=3)  # all 16 heads on every chip
    q_local.deallocate(True)

    queries = -(-C // QUERY_UNIT) * QUERY_UNIT
    if queries != C:  # a chunk of 64: every chip needs a whole tile row
        pad = [(0, 0), (0, 0), (0, queries - C), (0, 0)]
        padded = [ttnn.pad(t, pad, 0.0) for t in (index_q, weights, q_all)]
        for t in (index_q, weights, q_all):
            t.deallocate(True)
        index_q, weights, q_all = padded

    sdpa_cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    kv_format = getattr(ttnn.transformer.SparseKVFormat, "BFLOAT16", None) or ttnn.transformer.SparseKVFormat.BF16
    parts: List[ttnn.Tensor] = []
    for start in range(0, queries, QUERY_STEP):
        stop = min(queries, start + QUERY_STEP)
        n = (stop - start) // 4  # queries per chip

        def shard(t, width: int):
            """Rows start..stop, split over the chips."""
            if stop - start == queries:
                return ttnn.mesh_partition(t, dim=2, cluster_axis=1)
            rows = ttnn.slice(t, [0, 0, start, 0], [1, 1, stop, width])
            out = ttnn.mesh_partition(rows, dim=2, cluster_axis=1)
            rows.deallocate(True)
            return out

        flat = shard(index_q, 4 * hd)
        by_row = safe_reshape_tile(flat, (1, n, 4, hd))
        flat.deallocate(False)
        iq = ttnn.permute(by_row, (0, 2, 1, 3))
        by_row.deallocate(True)
        flat = shard(weights, 32)
        iw = ttnn.slice(flat, [0, 0, 0, 0], [1, 1, n, 4])
        flat.deallocate(True)
        flat = shard(q_all, 4096)
        rm = ttnn.to_layout(flat, ttnn.ROW_MAJOR_LAYOUT)
        flat.deallocate(True)
        heads = ttnn.permute(ttnn.reshape(rm, (1, n, 16, 256)), (0, 2, 1, 3))
        rm.deallocate(True)
        q = ttnn.pad(heads, [(0, 0), (0, 16), (0, 0), (256, 0)], value=0.0)  # 32 heads; zeros where kv holds V
        heads.deallocate(True)

        scores = ttnn.experimental.indexer_score_dsa(
            iq, workspace.index_keys, iw, chunk_start_idx=pos0 + start, kv_len=kv_len, seq_shard_axes=[1])
        iq.deallocate(True); iw.deallocate(True)
        best = ttnn.experimental.topk_large_indices(scores, k=layer.topk, valid_length=kv_len)
        scores.deallocate(True)
        out = ttnn.transformer.sparse_sdpa(
            q, workspace.values_keys, best, 256, kv_format=kv_format, scale=layer.scale, compute_kernel_config=sdpa_cfg)
        q.deallocate(True); best.deallocate(True)

        used = ttnn.slice(out, [0, 0, 0, 0], [1, 16, n, 256])
        out.deallocate(True)
        rm = ttnn.reshape(ttnn.permute(used, (0, 2, 1, 3)), (1, 1, n, 4096))
        used.deallocate(True)
        tiles = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
        rm.deallocate(True)
        everything = all_gather_tp(tiles, dim=2)
        tiles.deallocate(True)
        parts.append(ttnn.mesh_partition(everything, dim=3, cluster_axis=1))
        everything.deallocate(True)

    for t in (index_q, weights, q_all):
        t.deallocate(True)
    result = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
    if queries != C:
        parts.append(result)
        result = ttnn.slice(result, [0, 0, 0, 0], [1, 1, C, 1024])
    for t in parts:
        if t is not result:
            t.deallocate(True)
    return result
