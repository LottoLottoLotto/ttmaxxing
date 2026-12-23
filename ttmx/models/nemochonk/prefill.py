"""Chunked Prefill Engine for NemoChonk-Nano-95B on 2x P300c (4 chips, 100% STOCK ttnn ops).

Key design (applying P150 lessons #6, #13, #14):
  - Batches all projections, norms, wide_residual, dense FFN, shared experts, and router across chunk C (e.g. 256).
  - GDP (32 layers): batched projections on device -> exact FP32 conv1d + L2-norm + 3x Householder recurrence
    in host L2 cache (~3-4 ms/layer for C=256!) -> writes final conv_q/k/v[-3:] and S directly back into
    device GDPStateTT so traced decode resumes seamlessly with zero drift!
  - DSA (8 layers): batched Q/K/V/idx_K projections on device -> dense causal attention for depth <= 2048
    (P150 lesson #13) and top-2048 sparse indexer for depth > 2048 -> populates device paged KV cache
    so traced decode resumes seamlessly!
  - Shortcut MoE (28 layers): batched shared expert + router + down/up_proj on device; routed experts grouped
    by unique active expert across the chunk (P150 lesson #6: at most 512 weight reads per chunk instead of 10*C).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import ttnn

from nemochonk_ref import sigmoid_bias_topk
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.ops import (
    PrefillWide,
    all_gather_tp,
    all_reduce_tp,
    clamped_relu2_tt,
    exact_rmsnorm,
    rep_mapper,
    safe_reshape_tile,
)


@torch.jit.script
def _gdp_recurrence_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    exp_g: torch.Tensor,
    beta: torch.Tensor,
    S: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compiled FP32 3-Householder GDP recurrence over chunk C (zero Python loop overhead)."""
    C = q.shape[0]
    H = q.shape[1]
    Dv = v.shape[3]
    outs = torch.empty((C, H, Dv), dtype=torch.float32)
    for t in range(C):
        S = S * exp_g[t].view(H, 1, 1)
        kt = k[t]
        vt = v[t]
        bt = beta[t]
        for hh in range(3):
            kh = kt[:, hh, :]
            v_pred = torch.bmm(kh.unsqueeze(1), S).squeeze(1)
            delta = bt[:, hh].unsqueeze(-1) * (vt[:, hh, :] - v_pred)
            S = S + torch.bmm(kh.unsqueeze(2), delta.unsqueeze(1))
        outs[t] = torch.bmm(q[t].unsqueeze(1), S).squeeze(1)
    return outs, S


def _gdp_chunk_prefill(
    gdp_layer,
    x_bf16,
    state_tt,
    C: int,
    rep,
    write_device_state: bool = True,
    timers: Optional[dict] = None,
):
    """Chunked GDP prefill for x_bf16 [1, 1, C, 3072] BF16 -> returns [1, 1, C, 3072] FP32 on device."""
    t_dev0 = time.perf_counter()
    cfg = gdp_layer.cfgs["hifi4_fp32"]
    H = gdp_layer.H_total  # 24
    Dk = gdp_layer.Dk      # 128
    Dv = gdp_layer.Dv      # 64
    Nh = gdp_layer.Nh      # 3

    # 1. Batched projections on all 4 chips (2 launches for all C tokens!)
    qkvg = ttnn.linear(x_bf16, gdp_layer.wqkvg, dtype=ttnn.float32, compute_kernel_config=cfg)  # [1, 1, C, 4608]/chip
    db = ttnn.linear(x_bf16, gdp_layer.w_db, dtype=ttnn.float32, compute_kernel_config=cfg)     # [1, 1, C, 64]/chip

    # Gather 4 chip shards to host for exact FP32 conv1d + 3x Householder recurrence
    qkvg_shards = [ttnn.to_torch(d)[0, 0, :C, :].float() for d in ttnn.get_device_tensors(qkvg)]
    db_shards = [ttnn.to_torch(d)[0, 0, :C, :].float() for d in ttnn.get_device_tensors(db)]
    qkvg.deallocate(True); db.deallocate(True)
    t_host0 = time.perf_counter()
    if timers is not None:
        timers["gdp_dev"] = timers.get("gdp_dev", 0.0) + (t_host0 - t_dev0)

    q_lin = torch.cat([s[:, 0:768] for s in qkvg_shards], dim=-1)          # [C, 3072]
    k_lin = torch.cat([s[:, 768:3072] for s in qkvg_shards], dim=-1)       # [C, 9216]
    v_lin = torch.cat([s[:, 3072:4224] for s in qkvg_shards], dim=-1)      # [C, 4608]
    gate_lin = torch.cat([s[:, 4224:4608] for s in qkvg_shards], dim=-1)   # [C, 1536]
    decay_lin = torch.cat([s[:, 0:6] for s in db_shards], dim=-1)          # [C, 24]
    beta_lin = torch.cat([s[:, 32:50] for s in db_shards], dim=-1)         # [C, 72]

    # Read current conv buffers & S state from device (or host mirror on state_tt)
    if not hasattr(state_tt, "_host_S") or state_tt._host_S is None:
        state_tt._host_conv_q = torch.cat(
            [torch.stack([ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(b)], dim=0).reshape(-1)
             for b in state_tt.conv_q],
            dim=0,
        ).reshape(3, 3072)
        state_tt._host_conv_k = torch.cat(
            [torch.stack([ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(b)], dim=0).reshape(-1)
             for b in state_tt.conv_k],
            dim=0,
        ).reshape(3, 9216)
        state_tt._host_conv_v = torch.cat(
            [torch.stack([ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(b)], dim=0).reshape(-1)
             for b in state_tt.conv_v],
            dim=0,
        ).reshape(3, 4608)
        state_tt._host_S = torch.cat(
            [ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(state_tt.S)], dim=0
        )  # [24, 128, 64]

    # Cache conv/decay/o_norm host weights on gdp_layer once
    if not hasattr(gdp_layer, "_host_q_cw"):
        def _gather_cw(cw_list):
            cols = [torch.cat([ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(w)], dim=0) for w in cw_list]
            return torch.stack(cols, dim=1)  # [C_tot, 4]
        gdp_layer._host_q_cw = _gather_cw(gdp_layer.q_conv)
        gdp_layer._host_k_cw = _gather_cw(gdp_layer.k_conv)
        gdp_layer._host_v_cw = _gather_cw(gdp_layer.v_conv)
        gdp_layer._host_neg_exp_A = torch.cat([ttnn.to_torch(d)[0, :, 0, 0].float() for d in ttnn.get_device_tensors(gdp_layer.neg_exp_A)], dim=0)
        gdp_layer._host_dt_bias = torch.cat([ttnn.to_torch(d)[0, :, 0, 0].float() for d in ttnn.get_device_tensors(gdp_layer.dt_bias)], dim=0)
        gdp_layer._host_o_norm_w = torch.cat([ttnn.to_torch(d)[0, :, 0, :].float() for d in ttnn.get_device_tensors(gdp_layer.o_norm_w)], dim=0)

    def _conv1d_cpu(x_in, w_ck, prev3):
        seq = torch.cat([prev3, x_in], dim=0)
        out = F.conv1d(seq.T.unsqueeze(0), w_ck.unsqueeze(1), groups=x_in.shape[1]).squeeze(0).T
        return F.silu(out), seq[-3:].clone()

    q_c, state_tt._host_conv_q = _conv1d_cpu(q_lin, gdp_layer._host_q_cw, state_tt._host_conv_q)
    k_c, state_tt._host_conv_k = _conv1d_cpu(k_lin, gdp_layer._host_k_cw, state_tt._host_conv_k)
    v_c, state_tt._host_conv_v = _conv1d_cpu(v_lin, gdp_layer._host_v_cw, state_tt._host_conv_v)

    q = F.normalize(q_c.view(C, H, Dk), p=2, dim=-1, eps=1e-6) * (Dk ** -0.5)
    k = F.normalize(k_c.view(C, H, Nh, Dk), p=2, dim=-1, eps=1e-6)
    v = v_c.view(C, H, Nh, Dv)
    exp_g = torch.exp(gdp_layer._host_neg_exp_A.unsqueeze(0) * F.softplus(decay_lin + gdp_layer._host_dt_bias.unsqueeze(0)))  # [C, 24]
    beta = torch.sigmoid(beta_lin.view(C, H, Nh))  # [C, 24, 3]

    outs, S = _gdp_recurrence_fp32(q, k, v, exp_g, beta, state_tt._host_S)
    state_tt._host_S = S

    # RMSNormGated (gate first, then per-head RMSNorm) -> upload [1, 1, C, 1536] col-sharded -> wo + all_reduce!
    gated = outs.reshape(C, H * Dv) * F.silu(gate_lin)
    gh = gated.view(C, H, Dv)
    normed = (gh * torch.rsqrt((gh * gh).mean(dim=-1, keepdim=True) + gdp_layer.norm_eps) * gdp_layer._host_o_norm_w.unsqueeze(0)).reshape(1, 1, C, H * Dv)
    t_dev1 = time.perf_counter()
    if timers is not None:
        timers["gdp_host"] = timers.get("gdp_host", 0.0) + (t_dev1 - t_host0)

    if write_device_state:
        # Sync final conv_q/k/v[-3:] and S back into device state_tt so traced decode resumes seamlessly!
        col_m = ttnn.ShardTensor2dMesh(gdp_layer.md, gdp_layer.md.shape, dims=(None, -1))
        h_m = ttnn.ShardTensor2dMesh(gdp_layer.md, gdp_layer.md.shape, dims=(None, 1))
        for i in range(3):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(state_tt._host_conv_q[i : i + 1].reshape(1, 1, 1, 3072), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m), state_tt.conv_q[i])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(state_tt._host_conv_k[i : i + 1].reshape(1, 1, 1, 9216), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m), state_tt.conv_k[i])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(state_tt._host_conv_v[i : i + 1].reshape(1, 1, 1, 4608), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m), state_tt.conv_v[i])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(S.unsqueeze(0), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=h_m), state_tt.S)

    col_m = ttnn.ShardTensor2dMesh(gdp_layer.md, gdp_layer.md.shape, dims=(None, -1))
    normed_tt = ttnn.from_torch(normed.to(torch.bfloat16), device=gdp_layer.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m)
    y_partial = ttnn.linear(normed_tt, gdp_layer.wo, dtype=ttnn.float32, compute_kernel_config=cfg)
    normed_tt.deallocate(True)
    out_tt = all_reduce_tp(y_partial, consume_input=True)
    if timers is not None:
        timers["gdp_dev"] = timers.get("gdp_dev", 0.0) + (time.perf_counter() - t_dev1)
    return out_tt


def sync_paged_kv_to_host_for_tail(
    state_tt,
    idx_head_dim: int,
    pos0: int,
    *,
    ttnn_mod=None,
) -> None:
    """Sync logical rows [0..pos0) from paged device K/V/idx_K caches into host mirrors.

    Slices only the active coalesced physical runs on-device before D2H (32x less D2H than
    pulling the full pool), works for contiguous, fragmented, and unpooled (`block_table=None`)
    states, and handles `pos0` not aligned to `block_size` (partial last block).
    """
    _ttnn = ttnn if ttnn_mod is None else ttnn_mod
    from ttmx.core.kv_pool import coalesce_block_runs

    bt = getattr(state_tt, "block_table", None)
    bs = int(state_tt.block_size)
    cap = int(state_tt.k_cache_paged.shape[0]) * bs
    has_ik = (getattr(state_tt, "idx_k_cache_paged", None) is not None and state_tt.idx_k_cache is not None)
    n_blk = (pos0 + bs - 1) // bs
    if bt is not None:
        sync_runs = coalesce_block_runs([int(bt[i]) for i in range(n_blk)])
    else:
        sync_runs = [(0, n_blk)]
    k_flat = _ttnn.reshape(state_tt.k_cache_paged, (1, 1, cap, 256))
    v_flat = _ttnn.reshape(state_tt.v_cache_paged, (1, 1, cap, 256))
    ik_flat = _ttnn.reshape(state_tt.idx_k_cache_paged, (1, 1, cap, idx_head_dim)) if has_ik else None
    l_off = 0
    for p_start, n_b in sync_runs:
        r0 = p_start * bs
        r_rows = min(pos0 - l_off, n_b * bs)
        # Align slice end up to 32 (tile height) for fast on-device slice, then trim to r_rows on host
        r_aligned = min(cap - r0, ((r_rows + 31) // 32) * 32)
        ks = _ttnn.slice(k_flat, [0, 0, r0, 0], [1, 1, r0 + r_aligned, 256])
        vs = _ttnn.slice(v_flat, [0, 0, r0, 0], [1, 1, r0 + r_aligned, 256])
        state_tt.k_flat_host[l_off : l_off + r_rows] = _ttnn.to_torch(_ttnn.get_device_tensors(ks)[0])[0, 0, :r_rows, :].to(torch.bfloat16)
        state_tt.v_flat_host[l_off : l_off + r_rows] = _ttnn.to_torch(_ttnn.get_device_tensors(vs)[0])[0, 0, :r_rows, :].to(torch.bfloat16)
        ks.deallocate(True); vs.deallocate(True)
        if ik_flat is not None:
            iks = _ttnn.slice(ik_flat, [0, 0, r0, 0], [1, 1, r0 + r_aligned, idx_head_dim])
            state_tt.idx_k_cache[l_off : l_off + r_rows] = _ttnn.to_torch(_ttnn.get_device_tensors(iks)[0])[0, 0, :r_rows, :].float()
            iks.deallocate(True)
        l_off += r_rows
    k_flat.deallocate(False); v_flat.deallocate(False)
    if ik_flat is not None:
        ik_flat.deallocate(False)
    state_tt._host_synced_len = pos0


_SPARSE_PREFILL_WORKSPACES: Dict[int, Tuple[int, object, object]] = {}


def _get_sparse_prefill_workspace(md, T_buf: int = 262144):
    """Return fixed-shape (T_buf, ik_buf [1,1,T_buf,128] TILE, kv_rm_buf [1,1,T_buf,512] RM)
    shared sequentially across all 8 DSA layers (320 MiB/chip total, 0 per-kv_len compiles)."""
    key = id(md)
    cur = _SPARSE_PREFILL_WORKSPACES.get(key)
    if cur is not None and cur[0] >= T_buf:
        return cur
    if cur is not None:
        cur[1].deallocate(True)
        cur[2].deallocate(True)
    ik_buf = ttnn.empty(
        [1, 1, T_buf, 128],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    kv_rm_buf = ttnn.empty(
        [1, 1, T_buf, 512],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=md,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    _SPARSE_PREFILL_WORKSPACES[key] = (T_buf, ik_buf, kv_rm_buf)
    return _SPARSE_PREFILL_WORKSPACES[key]


def _fill_fixed_sparse_workspace(
    dsa_layer,
    state_tt,
    k_tt,
    v_tt,
    ik_bf16,
    *,
    pos0: int,
    pos1: int,
    C: int,
    is_padded: bool,
    bt,
    bs: int,
    cap: int,
):
    """Gather logical [0..pos1) K, V, idx_K into fixed-shape (ik_buf, kv_rm_buf) using ONLY
    prepared-ladder slab sizes {4096,2048,1024,512,256,128,64} -> 0 per-kv_len compiles."""
    from ttmx.core.kv_pool import coalesce_block_runs
    from ttmx.kernels.kv_tile_copy import copy_tiles_to_paged_kv
    T_buf = max(262144, ((pos1 + 4095) // 4096) * 4096)
    _, ik_buf, kv_rm_buf = _get_sparse_prefill_workspace(dsa_layer.md, T_buf=T_buf)

    k_flat = ttnn.reshape(state_tt.k_cache_paged, (1, 1, cap, 256))
    v_flat = ttnn.reshape(state_tt.v_cache_paged, (1, 1, cap, 256))
    ik_flat = ttnn.reshape(state_tt.idx_k_cache_paged, (1, 1, cap, dsa_layer.idx_head_dim))

    # Build list of (is_paged, src_row0, n_rows) covering logical [0..pos1)
    segments: List[Tuple[bool, int, int]] = []
    if pos0 == 0:
        segments.append((False, 0, pos1))
    else:
        n_paged = pos0 if is_padded else pos1
        if bt is not None:
            n_blk = (n_paged + bs - 1) // bs
            rem_r = n_paged
            for p_start, nb in coalesce_block_runs([int(bt[i]) for i in range(n_blk)]):
                rr = min(rem_r, nb * bs)
                segments.append((True, p_start * bs, rr))
                rem_r -= rr
        else:
            segments.append((True, 0, n_paged))
        if is_padded:
            segments.append((False, 0, C))

    _SLABS = (4096, 2048, 1024, 512, 256, 128, 64)
    l_cur = 0
    for is_paged, s_row0, n_rows in segments:
        off = 0
        while off < n_rows:
            rem = n_rows - off
            slab = next((s for s in _SLABS if s <= rem), rem)
            if is_paged:
                r0 = s_row0 + off
                k_s = ttnn.slice(k_flat, [0, 0, r0, 0], [1, 1, r0 + slab, 256])
                v_s = ttnn.slice(v_flat, [0, 0, r0, 0], [1, 1, r0 + slab, 256])
                ik_s = ttnn.slice(ik_flat, [0, 0, r0, 0], [1, 1, r0 + slab, dsa_layer.idx_head_dim])
            else:
                if off == 0 and slab == n_rows:
                    k_s, v_s, ik_s = k_tt, v_tt, ik_bf16
                else:
                    r0 = s_row0 + off
                    k_s = ttnn.slice(k_tt, [0, 0, r0, 0], [1, 1, r0 + slab, 256])
                    v_s = ttnn.slice(v_tt, [0, 0, r0, 0], [1, 1, r0 + slab, 256])
                    ik_s = ttnn.slice(ik_bf16, [0, 0, r0, 0], [1, 1, r0 + slab, dsa_layer.idx_head_dim])

            copy_tiles_to_paged_kv(ik_s, ik_buf, pos0=l_cur, C=slab, head_dim=dsa_layer.idx_head_dim)
            vk_s = ttnn.concat([v_s, k_s], dim=3)
            vk_rm = ttnn.to_layout(vk_s, ttnn.ROW_MAJOR_LAYOUT)
            vk_s.deallocate(True)
            ttnn.experimental.slice_write(
                vk_rm, kv_rm_buf, [0, 0, l_cur, 0], [1, 1, l_cur + slab, 512], [1, 1, 1, 1]
            )
            vk_rm.deallocate(True)
            if is_paged or not (off == 0 and slab == n_rows):
                k_s.deallocate(True); v_s.deallocate(True); ik_s.deallocate(True)
            l_cur += slab
            off += slab

    k_flat.deallocate(False); v_flat.deallocate(False); ik_flat.deallocate(False)
    return ik_buf, kv_rm_buf


def _dsa_chunk_prefill(
    dsa_layer,
    x_bf16,
    state_tt,
    C: int,
    rep,
    write_paged_kv: bool = True,
    timers: Optional[Dict[str, float]] = None,
    valid_len: Optional[int] = None,
    dsa_valid_mask_bf16=None,
    dsa_valid_mask_ik_bf16=None,
):
    """Chunked DSA prefill for x_bf16 [1, 1, C, 3072] BF16 -> returns [1, 1, C, 3072] FP32 on device.
    For tile-aligned chunks (C % 32 == 0 and pos0 % 32 == 0), runs QK^T, indexer, softmax, and PV
    100% on-device in HiFi4 FP32 (4 Q heads per chip in parallel). Tiny unaligned tail chunks fall back
    to exact CPU MQA.
    When `valid_len < C` (padded prepared-ladder chunk): writes only `ceil(valid_len/32)` tiles to
    paged KV / idx_K (with rows `>= valid_len` zeroed), never indexes `block_table` past `pos0+valid_len`,
    and advances `state_tt.cur_len` to `pos0 + valid_len`.
    """
    vlen = C if valid_len is None else int(valid_len)
    if not (1 <= vlen <= C):
        raise ValueError(f"_dsa_chunk_prefill: invalid valid_len={vlen} for C={C}")
    is_padded = vlen < C
    cfg = dsa_layer.cfgs["hifi4_fp32"]
    cfg_pf = dsa_layer.cfgs["hifi2_fp32"] if C >= 64 else cfg
    pos0 = state_tt.cur_len
    pos1 = pos0 + C
    pos1_valid = pos0 + vlen
    use_dev_dsa = (C % 32 == 0) and (pos0 % 32 == 0)

    # Only pull k_cache_paged -> k_flat_host if we are actually entering the tiny CPU tail path
    bt = getattr(state_tt, "block_table", None)
    bs = int(state_tt.block_size)
    if (not use_dev_dsa) and pos0 > 0 and getattr(state_tt, "_host_synced_len", 0) < pos0:
        sync_paged_kv_to_host_for_tail(state_tt, dsa_layer.idx_head_dim, pos0)

    # 1. Batched Q (FP32 to match decode), K, V projections on device
    q_tt = ttnn.linear(x_bf16, dsa_layer.wq, dtype=ttnn.float32, compute_kernel_config=cfg_pf)  # [1, 1, C, 1024]/chip
    k_tt = ttnn.linear(x_bf16, dsa_layer.wk, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf)  # [1, 1, C, 256]
    v_tt = ttnn.linear(x_bf16, dsa_layer.wv, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf)  # [1, 1, C, 256]

    # Indexer K cache update (only needed if total seq may exceed 2048)
    ik_tt = None
    if state_tt.idx_k_cache is not None and state_tt.idx_k_cache.shape[0] >= pos1_valid:
        ik_tt = dsa_layer.compute_indexer_k(x_bf16)

    # Only sync K/V/ik to host immediately on tiny unaligned chunks (for tile-aligned dev chunks, defer to write_paged_kv!)
    if not use_dev_dsa:
        k_h = ttnn.to_torch(ttnn.get_device_tensors(k_tt)[0])[0, 0, :vlen, :].to(torch.bfloat16)
        v_h = ttnn.to_torch(ttnn.get_device_tensors(v_tt)[0])[0, 0, :vlen, :].to(torch.bfloat16)
        state_tt.k_flat_host[pos0:pos1_valid] = k_h
        state_tt.v_flat_host[pos0:pos1_valid] = v_h
        state_tt._host_synced_len = pos1_valid
        if ik_tt is not None:
            state_tt.idx_k_cache[pos0:pos1_valid] = ttnn.to_torch(ttnn.get_device_tensors(ik_tt)[0])[0, 0, :vlen, :].float()

    if use_dev_dsa:
        from ttmx.core.kv_pool import coalesce_block_runs
        from ttmx.kernels.kv_tile_copy import copy_tiles_to_paged_kv
        cap = state_tt.k_cache_paged.shape[0] * bs
        ik_bf16 = ttnn.typecast(ik_tt, ttnn.bfloat16) if (ik_tt is not None and getattr(state_tt, "idx_k_cache_paged", None) is not None) else None
        if is_padded:
            # Zero padded rows [vlen .. C-1] before writing paged KV so unwritten tail rows stay 0.0!
            own_dm = False
            if dsa_valid_mask_bf16 is None:
                mv = torch.zeros((1, 1, C, 1), dtype=torch.bfloat16)
                mv[0, 0, :vlen, 0] = 1.0
                dsa_valid_mask_bf16 = ttnn.from_torch(mv, device=dsa_layer.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                own_dm = True
            k_z = ttnn.mul(k_tt, dsa_valid_mask_bf16); k_tt.deallocate(True); k_tt = k_z
            v_z = ttnn.mul(v_tt, dsa_valid_mask_bf16); v_tt.deallocate(True); v_tt = v_z
            if ik_bf16 is not None:
                own_ikm = False
                if dsa_valid_mask_ik_bf16 is None:
                    mv_ik = torch.zeros((1, 1, C, dsa_layer.idx_head_dim), dtype=torch.bfloat16)
                    mv_ik[0, 0, :vlen, :] = 1.0
                    dsa_valid_mask_ik_bf16 = ttnn.from_torch(mv_ik, device=dsa_layer.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                    own_ikm = True
                ik_z = ttnn.mul(ik_bf16, dsa_valid_mask_ik_bf16); ik_bf16.deallocate(True); ik_bf16 = ik_z
                if own_ikm:
                    dsa_valid_mask_ik_bf16.deallocate(True)
            if own_dm:
                dsa_valid_mask_bf16.deallocate(True)

        v_tiles_rows = ((vlen + 31) // 32) * 32 if is_padded else C
        pos1_write = pos0 + v_tiles_rows

        if bt is not None:
            b0_w = pos0 // bs
            b1_w = (pos1_write - 1) // bs
            write_blocks = [int(bt[i]) for i in range(b0_w, b1_w + 1)]
            write_runs = coalesce_block_runs(write_blocks)
            if len(write_runs) == 1:
                p_pos0 = write_runs[0][0] * bs + (pos0 % bs)
                copy_tiles_to_paged_kv(k_tt, state_tt.k_cache_paged, pos0=p_pos0, C=v_tiles_rows, head_dim=256)
                copy_tiles_to_paged_kv(v_tt, state_tt.v_cache_paged, pos0=p_pos0, C=v_tiles_rows, head_dim=256)
                if ik_bf16 is not None:
                    copy_tiles_to_paged_kv(ik_bf16, state_tt.idx_k_cache_paged, pos0=p_pos0, C=v_tiles_rows, head_dim=dsa_layer.idx_head_dim)
            else:
                # Fragmented physical blocks: copy per coalesced physical run (exact tile-aligned slices)
                l_cur = pos0
                for p_start, n_blk in write_runs:
                    in_blk_off = l_cur % bs
                    run_cap = n_blk * bs - in_blk_off
                    run_rows = min(pos1_write - l_cur, run_cap)
                    src_off = l_cur - pos0
                    p_pos0 = p_start * bs + in_blk_off
                    k_sub = ttnn.slice(k_tt, [0, 0, src_off, 0], [1, 1, src_off + run_rows, 256])
                    v_sub = ttnn.slice(v_tt, [0, 0, src_off, 0], [1, 1, src_off + run_rows, 256])
                    copy_tiles_to_paged_kv(k_sub, state_tt.k_cache_paged, pos0=p_pos0, C=run_rows, head_dim=256)
                    copy_tiles_to_paged_kv(v_sub, state_tt.v_cache_paged, pos0=p_pos0, C=run_rows, head_dim=256)
                    k_sub.deallocate(True); v_sub.deallocate(True)
                    if ik_bf16 is not None:
                        ik_sub = ttnn.slice(ik_bf16, [0, 0, src_off, 0], [1, 1, src_off + run_rows, dsa_layer.idx_head_dim])
                        copy_tiles_to_paged_kv(ik_sub, state_tt.idx_k_cache_paged, pos0=p_pos0, C=run_rows, head_dim=dsa_layer.idx_head_dim)
                        ik_sub.deallocate(True)
                    l_cur += run_rows
        else:
            if pos1_write > cap:
                raise ValueError(
                    f"DSA prefill pos1={pos1_write} exceeds paged KV cache capacity {cap}; "
                    f"initialize model/runner with max_seq_len >= {pos1_write}."
                )
            # Standalone single-slot unpooled prefill (logical 0..pos1_write)
            copy_tiles_to_paged_kv(k_tt, state_tt.k_cache_paged, pos0=pos0, C=v_tiles_rows, head_dim=256)
            copy_tiles_to_paged_kv(v_tt, state_tt.v_cache_paged, pos0=pos0, C=v_tiles_rows, head_dim=256)
            if ik_bf16 is not None:
                copy_tiles_to_paged_kv(ik_bf16, state_tt.idx_k_cache_paged, pos0=pos0, C=v_tiles_rows, head_dim=dsa_layer.idx_head_dim)
        # Keep ik_bf16 alive if needed for padded concat OR fixed-workspace sparse prefill!
        import os as _os
        use_sparse_prefill_early = (
            (_os.environ.get("TTMX_SPARSE_PREFILL", "0") == "1")
            and (pos1 > dsa_layer.topk)
            and (C >= 128)
            and (C % 128 == 0)
            and (getattr(state_tt, "idx_k_cache_paged", None) is not None)
        )
        need_ik_bf16_concat = (
            (is_padded and pos0 > 0 and pos1 > dsa_layer.topk and ik_bf16 is not None)
            or (use_sparse_prefill_early and (pos0 == 0 or is_padded) and ik_bf16 is not None)
        )
        if ik_bf16 is not None and not need_ik_bf16_concat:
            ik_bf16.deallocate(True)
            ik_bf16 = None

        sparse_ik_buf = None
        sparse_kv_rm_buf = None
        if use_sparse_prefill_early:
            sparse_ik_buf, sparse_kv_rm_buf = _fill_fixed_sparse_workspace(
                dsa_layer, state_tt, k_tt, v_tt, ik_bf16,
                pos0=pos0, pos1=pos1, C=C, is_padded=is_padded, bt=bt, bs=bs, cap=cap,
            )
            k_tt.deallocate(True); v_tt.deallocate(True)
            if ik_bf16 is not None:
                ik_bf16.deallocate(True); ik_bf16 = None
            k_all = None; v_all = None; own_kv = False
        elif pos0 == 0:
            k_all = k_tt
            v_all = v_tt
            own_kv = True
        elif is_padded:
            # Padded chunk with pos0 > 0: read [0..pos0) from paged KV and concat with current chunk k_tt/v_tt
            # so k_all/v_all have tile-aligned length pos0 + C without ever indexing bt past pos0 + vlen!
            k_flat = ttnn.reshape(state_tt.k_cache_paged, (1, 1, cap, 256))
            v_flat = ttnn.reshape(state_tt.v_cache_paged, (1, 1, cap, 256))
            if bt is not None:
                n_blk_prev = (pos0 + bs - 1) // bs
                prev_runs = coalesce_block_runs([int(bt[i]) for i in range(n_blk_prev)])
                k_parts, v_parts = [], []
                rem_r = pos0
                for p_start, n_blk in prev_runs:
                    r_rows = min(rem_r, n_blk * bs)
                    r0 = p_start * bs
                    k_parts.append(ttnn.slice(k_flat, [0, 0, r0, 0], [1, 1, r0 + r_rows, 256]))
                    v_parts.append(ttnn.slice(v_flat, [0, 0, r0, 0], [1, 1, r0 + r_rows, 256]))
                    rem_r -= r_rows
                k_parts.append(k_tt); v_parts.append(v_tt)
                k_all = ttnn.concat(k_parts, dim=2)
                v_all = ttnn.concat(v_parts, dim=2)
                for t in k_parts:
                    t.deallocate(True)
                for t in v_parts:
                    t.deallocate(True)
            else:
                k_prev = ttnn.slice(k_flat, [0, 0, 0, 0], [1, 1, pos0, 256])
                v_prev = ttnn.slice(v_flat, [0, 0, 0, 0], [1, 1, pos0, 256])
                k_all = ttnn.concat([k_prev, k_tt], dim=2)
                v_all = ttnn.concat([v_prev, v_tt], dim=2)
                k_prev.deallocate(True); v_prev.deallocate(True)
                k_tt.deallocate(True); v_tt.deallocate(True)
            k_flat.deallocate(False); v_flat.deallocate(False)
            own_kv = True
        else:
            k_tt.deallocate(True); v_tt.deallocate(True)
            k_flat = ttnn.reshape(state_tt.k_cache_paged, (1, 1, cap, 256))
            v_flat = ttnn.reshape(state_tt.v_cache_paged, (1, 1, cap, 256))
            if bt is not None:
                n_blk_r = (pos1 + bs - 1) // bs
                read_runs = coalesce_block_runs([int(bt[i]) for i in range(n_blk_r)])
                if len(read_runs) == 1:
                    r0 = read_runs[0][0] * bs
                    k_all = ttnn.slice(k_flat, [0, 0, r0, 0], [1, 1, r0 + pos1, 256])
                    v_all = ttnn.slice(v_flat, [0, 0, r0, 0], [1, 1, r0 + pos1, 256])
                else:
                    # Exact-arithmetic gather in logical order (0.0 bit-exact vs contiguous!)
                    k_parts, v_parts = [], []
                    rem_r = pos1
                    for p_start, n_blk in read_runs:
                        r_rows = min(rem_r, n_blk * bs)
                        r0 = p_start * bs
                        k_parts.append(ttnn.slice(k_flat, [0, 0, r0, 0], [1, 1, r0 + r_rows, 256]))
                        v_parts.append(ttnn.slice(v_flat, [0, 0, r0, 0], [1, 1, r0 + r_rows, 256]))
                        rem_r -= r_rows
                    k_all = ttnn.concat(k_parts, dim=2)
                    v_all = ttnn.concat(v_parts, dim=2)
                    for t in k_parts:
                        t.deallocate(True)
                    for t in v_parts:
                        t.deallocate(True)
            else:
                k_all = ttnn.slice(k_flat, [0, 0, 0, 0], [1, 1, pos1, 256])
                v_all = ttnn.slice(v_flat, [0, 0, 0, 0], [1, 1, pos1, 256])
            k_flat.deallocate(False); v_flat.deallocate(False)
            own_kv = True

        # Keep indexer K chunks on device ONLY when idx_k_cache_paged is absent;
        # when idx_k_cache_paged is present, ik_bf16 is already stored in paged DRAM (0 accumulation/fragmentation!).
        has_paged_ik = getattr(state_tt, "idx_k_cache_paged", None) is not None
        if has_paged_ik:
            if ik_tt is not None:
                ik_tt.deallocate(True)
                ik_tt = None
        else:
            if not hasattr(state_tt, "_ik_dev_chunks") or state_tt._ik_dev_chunks is None:
                state_tt._ik_dev_chunks = []
                if pos0 > 0 and state_tt.idx_k_cache is not None and state_tt.idx_k_cache.shape[0] >= pos1:
                    state_tt._ik_dev_chunks.append(
                        ttnn.from_torch(state_tt.idx_k_cache[:pos0].reshape(1, 1, pos0, dsa_layer.idx_head_dim), device=dsa_layer.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                    )
            if ik_tt is not None:
                state_tt._ik_dev_chunks.append(ik_tt)

        # Reshape local 4 Q heads: [1, 1, C, 1024] -> [1, 4, C, 256] BF16 for FlashAttention-2 SDPA
        q_r = safe_reshape_tile(q_tt, (1, C, 4, 256))
        q_tt.deallocate(False)
        q4_f = ttnn.permute(q_r, (0, 2, 1, 3))
        q_r.deallocate(True)
        q4 = ttnn.typecast(q4_f, ttnn.bfloat16)
        q4_f.deallocate(True)

        use_causal_fast = (pos0 == 0) and (pos1 <= dsa_layer.topk)
        mask_tt = None
        o4 = None
        o_tt_sparse = None
        if use_causal_fast:
            mask_h = None
        elif pos1 <= dsa_layer.topk:
            q_pos = torch.arange(pos0, pos1).unsqueeze(1)
            k_pos = torch.arange(0, pos1).unsqueeze(0)
            mask_h = torch.where(k_pos > q_pos, -1e4, 0.0).to(torch.bfloat16).reshape(1, 1, C, pos1)
        else:
            ti0 = time.perf_counter()
            import os as _os
            use_dev_topk = _os.environ.get("NEMOCHONK_DSA_DEV_TOPK", "1") == "1"
            qn_tt = ttnn.linear(x_bf16, dsa_layer.idx_w_proj, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
            from ttmx.blocks.ops import exact_layernorm
            q_in_n = exact_layernorm(x_bf16, dsa_layer.idx_q_norm_w, dsa_layer.idx_q_norm_b, dsa_layer.idx_norm_eps, out_dtype=ttnn.bfloat16)
            iq_tt = ttnn.linear(q_in_n, dsa_layer.idx_wq_b, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
            q_in_n.deallocate(True)

            if sparse_ik_buf is not None:
                ik_bf = sparse_ik_buf
            elif has_paged_ik:
                ik_flat = ttnn.reshape(state_tt.idx_k_cache_paged, (1, 1, cap, dsa_layer.idx_head_dim))
                if is_padded and pos0 > 0 and ik_bf16 is not None:
                    if bt is not None:
                        n_blk_prev = (pos0 + bs - 1) // bs
                        prev_runs = coalesce_block_runs([int(bt[i]) for i in range(n_blk_prev)])
                        ik_parts = []
                        rem_r = pos0
                        for p_start, n_blk in prev_runs:
                            r_rows = min(rem_r, n_blk * bs)
                            r0 = p_start * bs
                            ik_parts.append(ttnn.slice(ik_flat, [0, 0, r0, 0], [1, 1, r0 + r_rows, dsa_layer.idx_head_dim]))
                            rem_r -= r_rows
                        ik_parts.append(ik_bf16)
                        ik_bf = ttnn.concat(ik_parts, dim=2)
                        for t in ik_parts:
                            t.deallocate(True)
                    else:
                        ik_prev = ttnn.slice(ik_flat, [0, 0, 0, 0], [1, 1, pos0, dsa_layer.idx_head_dim])
                        ik_bf = ttnn.concat([ik_prev, ik_bf16], dim=2)
                        ik_prev.deallocate(True); ik_bf16.deallocate(True)
                    ik_bf16 = None
                elif bt is not None:
                    n_blk_r = (pos1 + bs - 1) // bs
                    read_runs = coalesce_block_runs([int(bt[i]) for i in range(n_blk_r)])
                    if len(read_runs) == 1:
                        r0 = read_runs[0][0] * bs
                        ik_bf = ttnn.slice(ik_flat, [0, 0, r0, 0], [1, 1, r0 + pos1, dsa_layer.idx_head_dim])
                    else:
                        ik_parts = []
                        rem_r = pos1
                        for p_start, n_blk in read_runs:
                            r_rows = min(rem_r, n_blk * bs)
                            r0 = p_start * bs
                            ik_parts.append(ttnn.slice(ik_flat, [0, 0, r0, 0], [1, 1, r0 + r_rows, dsa_layer.idx_head_dim]))
                            rem_r -= r_rows
                        ik_bf = ttnn.concat(ik_parts, dim=2)
                        for t in ik_parts:
                            t.deallocate(True)
                else:
                    ik_bf = ttnn.slice(ik_flat, [0, 0, 0, 0], [1, 1, pos1, dsa_layer.idx_head_dim])
                ik_flat.deallocate(False)
            else:
                if len(state_tt._ik_dev_chunks) == 1:
                    ik_all = state_tt._ik_dev_chunks[0]
                    own_ik = False
                else:
                    ik_all = ttnn.concat(state_tt._ik_dev_chunks, dim=2)
                    own_ik = True
                ik_bf = ttnn.typecast(ik_all, ttnn.bfloat16)
                if own_ik:
                    ik_all.deallocate(True)
            hd_idx = dsa_layer.idx_head_dim
            use_sparse_prefill = (
                (_os.environ.get("TTMX_SPARSE_PREFILL", "0") == "1")
                and (C >= 128)
                and (C % 128 == 0)
            )
            if use_sparse_prefill:
                # P1 Split-Q sparse DSA prefill: indexer_score_dsa + topk_large_indices + sparse_sdpa (HiFi4+FP32)
                # Splits queries 4 ways across the 1x4 mesh (seq_shard_axes=[1]), giving 16 heads/chip (2x pad vs 8x)
                # and 4x faster scorer + topk + sparse_sdpa across all 4 chips.
                op_idx = ttnn.experimental.indexer_score_dsa
                op_topk = ttnn.experimental.topk_large_indices
                op_sdpa = ttnn.transformer.sparse_sdpa
                kv_fmt = getattr(ttnn.transformer.SparseKVFormat, "BFLOAT16", None) or getattr(
                    ttnn.transformer.SparseKVFormat, "BF16", None
                )
                cfg_sparse_sdpa = ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=True,
                )
                # Gather all 16 Q heads [1, 1, C, 4096] BF16 TILE across the 4 chips
                q_p_sp = ttnn.permute(q4, (0, 2, 1, 3))
                q_loc_sp = safe_reshape_tile(q_p_sp, (1, 1, C, 1024))
                q_p_sp.deallocate(False)
                q_all_sp = all_gather_tp(q_loc_sp, dim=3)
                q_loc_sp.deallocate(True)

                # Contiguous [V | K] ROW_MAJOR [1, 1, T_buf, 512] BF16 (fixed buffer -> 0 compiles!)
                if sparse_kv_rm_buf is not None:
                    kv_rm = sparse_kv_rm_buf
                    own_kv_rm = False
                else:
                    vk_tile = ttnn.concat([v_all, k_all], dim=3)
                    kv_rm = ttnn.to_layout(vk_tile, ttnn.ROW_MAJOR_LAYOUT)
                    vk_tile.deallocate(True)
                    own_kv_rm = True

                c_step = 1024 if C >= 1024 else C
                o_local_parts = []
                for c0 in range(0, C, c_step):
                    c1 = min(C, c0 + c_step)
                    cq = c1 - c0
                    sq = cq // 4
                    iq_c = iq_tt if (c0 == 0 and c1 == C) else ttnn.slice(iq_tt, [0, 0, c0, 0], [1, 1, c1, 4 * hd_idx])
                    qn_c = qn_tt if (c0 == 0 and c1 == C) else ttnn.slice(qn_tt, [0, 0, c0, 0], [1, 1, c1, 32])
                    q_c = q_all_sp if (c0 == 0 and c1 == C) else ttnn.slice(q_all_sp, [0, 0, c0, 0], [1, 1, c1, 4096])

                    iq_sh_lin = ttnn.mesh_partition(iq_c, dim=2, cluster_axis=1)
                    qn_sh = ttnn.mesh_partition(qn_c, dim=2, cluster_axis=1)
                    q_sh = ttnn.mesh_partition(q_c, dim=2, cluster_axis=1)
                    if not (c0 == 0 and c1 == C):
                        iq_c.deallocate(True); qn_c.deallocate(True); q_c.deallocate(True)

                    iq_sh_r = safe_reshape_tile(iq_sh_lin, (1, sq, 4, hd_idx))
                    iq_sh_lin.deallocate(False)
                    iq_sh = ttnn.permute(iq_sh_r, (0, 2, 1, 3))
                    iq_sh_r.deallocate(True)
                    iw_sh = ttnn.slice(qn_sh, [0, 0, 0, 0], [1, 1, sq, 4])
                    qn_sh.deallocate(True)

                    q_sh_rm = ttnn.to_layout(q_sh, ttnn.ROW_MAJOR_LAYOUT)
                    q_sh.deallocate(True)
                    q_16 = ttnn.permute(ttnn.reshape(q_sh_rm, (1, sq, 16, 256)), (0, 2, 1, 3))
                    q_sh_rm.deallocate(True)
                    q_pad = ttnn.pad(q_16, [(0, 0), (0, 16), (0, 0), (256, 0)], value=0.0)
                    q_16.deallocate(True)

                    ti_s0 = time.perf_counter()
                    sc_sp = op_idx(iq_sh, ik_bf, iw_sh, chunk_start_idx=pos0 + c0, kv_len=pos1, seq_shard_axes=[1])
                    iq_sh.deallocate(True); iw_sh.deallocate(True)
                    ti_s1 = time.perf_counter()
                    ix_sp = op_topk(sc_sp, k=dsa_layer.topk, valid_length=pos1)
                    sc_sp.deallocate(True)
                    ti_s2 = time.perf_counter()
                    oo_sp = op_sdpa(
                        q_pad, kv_rm, ix_sp, 256, kv_format=kv_fmt, scale=dsa_layer.scale,
                        compute_kernel_config=cfg_sparse_sdpa,
                    )
                    q_pad.deallocate(True); ix_sp.deallocate(True)
                    ti_s3 = time.perf_counter()
                    if timers is not None:
                        timers["dsa_idx_dev"] = timers.get("dsa_idx_dev", 0.0) + (ti_s1 - ti_s0)
                        timers["dsa_topk_dev"] = timers.get("dsa_topk_dev", 0.0) + (ti_s2 - ti_s1)
                        timers["dsa_sdpa"] = timers.get("dsa_sdpa", 0.0) + (ti_s3 - ti_s2)

                    o_16 = ttnn.slice(oo_sp, [0, 0, 0, 0], [1, 16, sq, 256])
                    oo_sp.deallocate(True)
                    o_sh_rm = ttnn.reshape(ttnn.permute(o_16, (0, 2, 1, 3)), (1, 1, sq, 4096))
                    o_16.deallocate(True)
                    o_sh_tl = ttnn.to_layout(o_sh_rm, ttnn.TILE_LAYOUT)
                    o_sh_rm.deallocate(True)
                    o_c_all = all_gather_tp(o_sh_tl, dim=2)
                    o_sh_tl.deallocate(True)
                    o_c_loc = ttnn.mesh_partition(o_c_all, dim=3, cluster_axis=1)
                    o_c_all.deallocate(True)
                    o_local_parts.append(o_c_loc)

                iq_tt.deallocate(True); qn_tt.deallocate(True); q_all_sp.deallocate(True)
                if sparse_ik_buf is None:
                    ik_bf.deallocate(True)
                if own_kv_rm:
                    kv_rm.deallocate(True)
                if len(o_local_parts) == 1:
                    o_tt_sparse = o_local_parts[0]
                else:
                    o_tt_sparse = ttnn.concat(o_local_parts, dim=2)
                    for t_p in o_local_parts:
                        t_p.deallocate(True)
                mask_h = None

            elif use_dev_topk and (C * pos1 > 4096 * 8192):
                ikT = ttnn.permute(ik_bf, (0, 1, 3, 2))
                ik_bf.deallocate(True)
                # Sub-chunk queries & indexer heads whenever 4*C*pos1*2B > 256 MiB so peak DRAM
                # stays < 600 MiB across all lengths (12K..262K) even at C=4096!
                from ttmx.kernels.dsa_topk_mask import run_dsa_topk_mask
                q_sub = 256 if pos1 > 131072 else (512 if pos1 > 65536 else 1024)
                sdpa_cfg = ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi2,
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    packer_l1_acc=True,
                )
                o4_parts = []
                for q0 in range(0, C, q_sub):
                    q1 = min(C, q0 + q_sub)
                    cq = q1 - q0
                    iq_sub = ttnn.slice(iq_tt, [0, 0, q0, 0], [1, 1, q1, 4 * hd_idx])
                    qn_sub = ttnn.slice(qn_tt, [0, 0, q0, 0], [1, 1, q1, 32])
                    tot_sc_sub = None
                    for h_i in range(4):
                        iq_h = ttnn.slice(iq_sub, [0, 0, 0, h_i * hd_idx], [1, 1, cq, (h_i + 1) * hd_idx])
                        sc_raw = ttnn.matmul(iq_h, ikT, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf)
                        iq_h.deallocate(True)
                        sc_r = ttnn.relu(sc_raw); sc_raw.deallocate(True)
                        iw_h = ttnn.slice(qn_sub, [0, 0, 0, h_i], [1, 1, cq, h_i + 1])
                        sc_w = ttnn.multiply(sc_r, iw_h)
                        sc_r.deallocate(True); iw_h.deallocate(True)
                        if tot_sc_sub is None:
                            tot_sc_sub = sc_w
                        else:
                            nxt = ttnn.add(tot_sc_sub, sc_w)
                            tot_sc_sub.deallocate(True); sc_w.deallocate(True)
                            tot_sc_sub = nxt
                    iq_sub.deallocate(True); qn_sub.deallocate(True)
                    mask_sub = ttnn.empty(
                        [1, 1, cq, pos1], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=dsa_layer.md, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    run_dsa_topk_mask(tot_sc_sub, mask_sub, pos0=pos0 + q0, K=dsa_layer.topk)
                    tot_sc_sub.deallocate(True)
                    q4_sub = ttnn.slice(q4, [0, 0, q0, 0], [1, 4, q1, 256])
                    sdpa_pc_sub = ttnn.SDPAProgramConfig(
                        compute_with_storage_grid_size=dsa_layer.md.compute_with_storage_grid_size(),
                        q_chunk_size=min(128, cq),
                        k_chunk_size=128,
                        exp_approx_mode=False,
                    )
                    o4_sub = ttnn.transformer.scaled_dot_product_attention(
                        q4_sub, k_all, v_all, attn_mask=mask_sub, is_causal=False, scale=dsa_layer.scale,
                        program_config=sdpa_pc_sub, compute_kernel_config=sdpa_cfg,
                    )
                    q4_sub.deallocate(True); mask_sub.deallocate(True)
                    o4_parts.append(o4_sub)
                iq_tt.deallocate(True); qn_tt.deallocate(True); ikT.deallocate(True)
                o4 = o4_parts[0] if len(o4_parts) == 1 else ttnn.concat(o4_parts, dim=2)
                if len(o4_parts) > 1:
                    for p_t in o4_parts:
                        p_t.deallocate(True)
                mask_h = None

            elif use_dev_topk:
                ikT = ttnn.permute(ik_bf, (0, 1, 3, 2))
                ik_bf.deallocate(True)
                from ttmx.kernels.dsa_topk_mask import run_dsa_topk_mask
                iq_r = safe_reshape_tile(iq_tt, (1, C, 4, hd_idx))
                iq_tt.deallocate(False)
                iq4 = ttnn.permute(iq_r, (0, 2, 1, 3))
                iq_r.deallocate(True)
                sc4_raw = ttnn.matmul(iq4, ikT, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf)
                iq4.deallocate(True); ikT.deallocate(True)
                sc4_r = ttnn.relu(sc4_raw)
                sc4_raw.deallocate(True)
                iw4_s = ttnn.slice(qn_tt, [0, 0, 0, 0], [1, 1, C, 4])
                qn_tt.deallocate(True)
                iw4 = ttnn.permute(iw4_s, (0, 3, 2, 1))
                iw4_s.deallocate(True)
                sc4_w = ttnn.multiply(sc4_r, iw4)
                sc4_r.deallocate(True); iw4.deallocate(True)
                tot_sc_tt = ttnn.sum(sc4_w, dim=1, keepdim=True)
                sc4_w.deallocate(True)
                ti1 = time.perf_counter()

                mask_tt = ttnn.empty(
                    [1, 1, C, pos1], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                    device=dsa_layer.md, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                run_dsa_topk_mask(tot_sc_tt, mask_tt, pos0=pos0, K=dsa_layer.topk)
                tot_sc_tt.deallocate(True)
                mask_h = None
                ti2 = time.perf_counter()
                if timers is not None:
                    timers["dsa_idx_dev"] = timers.get("dsa_idx_dev", 0.0) + (ti1 - ti0)
                    timers["dsa_topk_dev"] = timers.get("dsa_topk_dev", 0.0) + (ti2 - ti1)
            else:
                ikT = ttnn.permute(ik_bf, (0, 1, 3, 2))
                ik_bf.deallocate(True)
                tot_sc_tt = None
                for h_i in range(4):
                    iq_h = ttnn.slice(iq_tt, [0, 0, 0, h_i * hd_idx], [1, 1, C, (h_i + 1) * hd_idx])
                    sc_raw = ttnn.matmul(iq_h, ikT, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf)
                    iq_h.deallocate(True)
                    sc_r = ttnn.relu(sc_raw)
                    sc_raw.deallocate(True)
                    iw_h_tt = ttnn.slice(qn_tt, [0, 0, 0, h_i], [1, 1, C, h_i + 1])
                    sc_w = ttnn.multiply(sc_r, iw_h_tt)
                    sc_r.deallocate(True); iw_h_tt.deallocate(True)
                    if tot_sc_tt is None:
                        tot_sc_tt = sc_w
                    else:
                        nxt = ttnn.add(tot_sc_tt, sc_w)
                        tot_sc_tt.deallocate(True); sc_w.deallocate(True)
                        tot_sc_tt = nxt
                qn_tt.deallocate(True); iq_tt.deallocate(True); ikT.deallocate(True)
                ti1 = time.perf_counter()

                tot_sc = ttnn.to_torch(ttnn.get_device_tensors(tot_sc_tt)[0])[0, 0, :C, :pos1].float()
                tot_sc_tt.deallocate(True)
                ti2 = time.perf_counter()

                q_pos = torch.arange(pos0, pos1).unsqueeze(1)
                k_pos = torch.arange(0, pos1).unsqueeze(0)
                tot_sc = tot_sc.masked_fill(k_pos > q_pos, float("-inf"))
                mask_h = torch.full((C, pos1), -1e4, dtype=torch.bfloat16)
                valid_lens = torch.arange(pos0 + 1, pos1 + 1)
                le_rows = (valid_lens <= dsa_layer.topk).nonzero(as_tuple=True)[0]
                gt_rows = (valid_lens > dsa_layer.topk).nonzero(as_tuple=True)[0]
                for r_i in le_rows.tolist():
                    mask_h[r_i, : pos0 + r_i + 1] = 0.0
                if gt_rows.numel() > 0:
                    sel = torch.topk(tot_sc[gt_rows], k=dsa_layer.topk, dim=-1, sorted=False).indices
                    mask_h[gt_rows] = mask_h[gt_rows].scatter(1, sel, 0.0)
                mask_h = mask_h.reshape(1, 1, C, pos1)
                ti3 = time.perf_counter()
                if timers is not None:
                    timers["dsa_idx_dev"] = timers.get("dsa_idx_dev", 0.0) + (ti1 - ti0)
                    timers["dsa_idx_d2h"] = timers.get("dsa_idx_d2h", 0.0) + (ti2 - ti1)
                    timers["dsa_topk_cpu"] = timers.get("dsa_topk_cpu", 0.0) + (ti3 - ti2)

        # S3/S9: Single fused FlashAttention-2 SDPA kernel (causal fast path for pos0==0 & pos1<=topk!)
        ts0 = time.perf_counter()
        sdpa_cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        sdpa_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=dsa_layer.md.compute_with_storage_grid_size(),
            q_chunk_size=min(128, C),
            k_chunk_size=128,
            exp_approx_mode=False,
        )
        if o_tt_sparse is not None:
            q4.deallocate(True)
            if own_kv:
                k_all.deallocate(True); v_all.deallocate(True)
            o_tt = o_tt_sparse
        else:
            if o4 is not None:
                pass
            elif use_causal_fast:
                o4 = ttnn.transformer.scaled_dot_product_attention(
                    q4, k_all, v_all, is_causal=True, scale=dsa_layer.scale,
                    program_config=sdpa_pc, compute_kernel_config=sdpa_cfg,
                )
                ts1 = time.perf_counter()
                if timers is not None:
                    timers["dsa_sdpa"] = timers.get("dsa_sdpa", 0.0) + (ts1 - ts0)
            else:
                if mask_tt is None:
                    mask_rm = ttnn.from_torch(mask_h, device=dsa_layer.md, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
                    mask_tt = ttnn.tilize(mask_rm)
                    mask_rm.deallocate(True)
                ts1 = time.perf_counter()
                o4 = ttnn.transformer.scaled_dot_product_attention(
                    q4, k_all, v_all, attn_mask=mask_tt, is_causal=False, scale=dsa_layer.scale,
                    program_config=sdpa_pc, compute_kernel_config=sdpa_cfg,
                )
                mask_tt.deallocate(True)
                ts2 = time.perf_counter()
                if timers is not None:
                    timers["dsa_mask_h2d"] = timers.get("dsa_mask_h2d", 0.0) + (ts1 - ts0)
                    timers["dsa_sdpa"] = timers.get("dsa_sdpa", 0.0) + (ts2 - ts1)
            q4.deallocate(True)
            if own_kv:
                k_all.deallocate(True); v_all.deallocate(True)

            o_p = ttnn.permute(o4, (0, 2, 1, 3))
            o4.deallocate(True)
            o_tt = safe_reshape_tile(o_p, (1, 1, C, 1024))
            o_p.deallocate(False)
    else:
        # Tiny unaligned tail (< 32 tokens): update paged KV and idx_K directly on device via paged_update_cache!
        # Finding 2 + Condition 2 fix: ALWAYS use state_tt.block_table into pre-allocated pt_tail_buf (0 device allocs!)
        pt_tail = None
        if bt is not None:
            pre_pt = getattr(state_tt, "pt_tail_buf", None)
            if pre_pt is not None:
                n_blk_t = int(pre_pt.shape[1])
                if len(bt) > n_blk_t:
                    raise ValueError(f"Unaligned-tail block_table len {len(bt)} exceeds pt_tail_buf capacity {n_blk_t}")
                pt_row_t = torch.zeros((1, n_blk_t), dtype=torch.int32)
                for bi, bid in enumerate(bt):
                    pt_row_t[0, bi] = int(bid)
                rh = ttnn.from_torch(pt_row_t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
                ttnn.copy_host_to_device_tensor(rh, pre_pt)
                active_pt = pre_pt
            else:
                n_blk_t = max(len(bt), (pos1 + bs - 1) // bs)
                pt_row_t = torch.zeros((1, n_blk_t), dtype=torch.int32)
                for bi, bid in enumerate(bt):
                    pt_row_t[0, bi] = int(bid)
                pt_tail = ttnn.from_torch(pt_row_t, device=dsa_layer.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
                active_pt = pt_tail
        else:
            active_pt = state_tt.page_table
        ik_bf16_tail = ttnn.typecast(ik_tt, ttnn.bfloat16) if (ik_tt is not None and getattr(state_tt, "idx_k_cache_paged", None) is not None) else None
        for r_i in range(vlen):
            k_row = ttnn.slice(k_tt, [0, 0, r_i, 0], [1, 1, r_i + 1, 256])
            v_row = ttnn.slice(v_tt, [0, 0, r_i, 0], [1, 1, r_i + 1, 256])
            k_sh = ttnn.to_memory_config(k_row, dsa_layer.kv_sh_mem)
            v_sh = ttnn.to_memory_config(v_row, dsa_layer.kv_sh_mem)
            k_row.deallocate(True); v_row.deallocate(True)
            p_tt = ttnn.from_torch(torch.tensor([pos0 + r_i], dtype=torch.int32), device=dsa_layer.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            ttnn.experimental.paged_update_cache(state_tt.k_cache_paged, k_sh, update_idxs_tensor=p_tt, page_table=active_pt)
            ttnn.experimental.paged_update_cache(state_tt.v_cache_paged, v_sh, update_idxs_tensor=p_tt, page_table=active_pt)
            k_sh.deallocate(True); v_sh.deallocate(True)
            if ik_bf16_tail is not None:
                ik_row = ttnn.slice(ik_bf16_tail, [0, 0, r_i, 0], [1, 1, r_i + 1, dsa_layer.idx_head_dim])
                ik_sh = ttnn.to_memory_config(ik_row, dsa_layer.idx_kv_sh_mem)
                ik_row.deallocate(True)
                ttnn.experimental.paged_update_cache(state_tt.idx_k_cache_paged, ik_sh, update_idxs_tensor=p_tt, page_table=active_pt)
                ik_sh.deallocate(True)
            p_tt.deallocate(True)
        if pt_tail is not None:
            pt_tail.deallocate(True)
        k_tt.deallocate(True); v_tt.deallocate(True)
        if ik_bf16_tail is not None:
            ik_bf16_tail.deallocate(True)
        if ik_tt is not None:
            ik_tt.deallocate(True)
        # Flush any deferred device ik chunks to host mirror before CPU tail reads them
        if hasattr(state_tt, "_ik_dev_chunks") and state_tt._ik_dev_chunks:
            if state_tt.idx_k_cache is not None:
                off = 0
                for ikc in state_tt._ik_dev_chunks:
                    cl = ikc.shape[2]
                    state_tt.idx_k_cache[off : off + cl] = ttnn.to_torch(ttnn.get_device_tensors(ikc)[0])[0, 0, :cl, :].float()
                    off += cl
            for ikc in state_tt._ik_dev_chunks:
                ikc.deallocate(True)
            state_tt._ik_dev_chunks = []
        # Gather Q shards [vlen, 16, 256] and compute exact causal dense/sparse MQA on CPU (unaligned suffix/tail)
        q_h = torch.cat([ttnn.to_torch(d)[0, 0, :vlen, :].float() for d in ttnn.get_device_tensors(q_tt)], dim=-1).view(vlen, 16, 256)
        q_tt.deallocate(True)

        if pos1_valid <= dsa_layer.topk:
            kf = state_tt.k_flat_host[:pos1_valid].float()
            vf = state_tt.v_flat_host[:pos1_valid].float()
            scores = torch.einsum("chd,sd->hcs", q_h, kf) * dsa_layer.scale
            q_pos = torch.arange(pos0, pos1_valid).unsqueeze(1)
            k_pos = torch.arange(0, pos1_valid).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            o_valid = torch.einsum("hcs,sd->chd", probs, vf).reshape(vlen, 4096)
        else:
            qn_tt = ttnn.linear(x_bf16, dsa_layer.idx_w_proj, dtype=ttnn.float32, compute_kernel_config=cfg)
            iw_h = ttnn.to_torch(ttnn.get_device_tensors(qn_tt)[0])[0, 0, :vlen, :4].float()
            qn_tt.deallocate(True)
            from ttmx.blocks.ops import exact_layernorm
            q_in_n = exact_layernorm(x_bf16, dsa_layer.idx_q_norm_w, dsa_layer.idx_q_norm_b, dsa_layer.idx_norm_eps, out_dtype=ttnn.bfloat16)
            iq_tt = ttnn.linear(q_in_n, dsa_layer.idx_wq_b, dtype=ttnn.float32, compute_kernel_config=cfg)
            q_in_n.deallocate(True)
            iq_h = ttnn.to_torch(ttnn.get_device_tensors(iq_tt)[0])[0, 0, :vlen, :].float().view(vlen, 4, dsa_layer.idx_head_dim)
            iq_tt.deallocate(True)
            ik_all = state_tt.idx_k_cache[:pos1_valid]
            isc = F.relu(torch.einsum("chd,sd->chs", iq_h, ik_all))
            tot_sc = torch.einsum("ch,chs->cs", iw_h, isc)
            q_pos = torch.arange(pos0, pos1_valid).unsqueeze(1)
            k_pos = torch.arange(0, pos1_valid).unsqueeze(0)
            tot_sc = tot_sc.masked_fill(k_pos > q_pos, float("-inf"))
            kf = state_tt.k_flat_host[:pos1_valid].float()
            vf = state_tt.v_flat_host[:pos1_valid].float()
            o_list = []
            for i in range(vlen):
                valid_i = pos0 + i + 1
                if valid_i <= dsa_layer.topk:
                    ks = kf[:valid_i]
                    vs = vf[:valid_i]
                else:
                    sel_i = torch.topk(tot_sc[i, :valid_i], k=dsa_layer.topk, dim=-1).indices
                    ks = kf[sel_i]
                    vs = vf[sel_i]
                sc_i = torch.einsum("hd,sd->hs", q_h[i], ks) * dsa_layer.scale
                pr_i = torch.softmax(sc_i, dim=-1)
                o_list.append(torch.einsum("hs,sd->hd", pr_i, vs).reshape(4096))
            o_valid = torch.stack(o_list, dim=0)
        if vlen < C:
            o_h = torch.zeros((1, 1, C, 4096), dtype=torch.float32)
            o_h[0, 0, :vlen, :] = o_valid
        else:
            o_h = o_valid.reshape(1, 1, C, 4096)
        col_m = ttnn.ShardTensor2dMesh(dsa_layer.md, dsa_layer.md.shape, dims=(None, -1))
        o_tt = ttnn.from_torch(o_h.to(torch.bfloat16), device=dsa_layer.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_m)

    state_tt.cur_len = pos1_valid
    if write_paged_kv:
        twk0 = time.perf_counter()
        # k_cache_paged and v_cache_paged are ALREADY updated directly on device (ZERO host KV round-trip!).
        # Sync _ik_dev_chunks to host idx_k_cache before freeing so subsequent prefix-reuse suffix prefills
        # (> topk=2048) have exact indexer K history for all cached prefix positions!
        if hasattr(state_tt, "_ik_dev_chunks") and state_tt._ik_dev_chunks:
            if state_tt.idx_k_cache is not None:
                off = 0
                for ikc in state_tt._ik_dev_chunks:
                    cl = ikc.shape[2]
                    if off + cl <= state_tt.idx_k_cache.shape[0]:
                        state_tt.idx_k_cache[off : off + cl] = ttnn.to_torch(ttnn.get_device_tensors(ikc)[0])[0, 0, :cl, :].float()
                    off += cl
            for ikc in state_tt._ik_dev_chunks:
                ikc.deallocate(True)
            state_tt._ik_dev_chunks = []
        if timers is not None:
            timers["write_paged_kv"] = timers.get("write_paged_kv", 0.0) + (time.perf_counter() - twk0)

    y_partial = ttnn.linear(o_tt, dsa_layer.wo, dtype=ttnn.float32, compute_kernel_config=cfg_pf)
    o_tt.deallocate(True)
    return all_reduce_tp(y_partial, num_links=2 if C >= 64 else 1, consume_input=True)


def _moe_chunk_prefill(
    moe_layer,
    ffn_in_bf16,
    shortcut_in_bf16,
    C: int,
    rep,
    k1_prefill_bufs: Optional[dict] = None,
    routing_log: Optional[List[List[int]]] = None,
    timers: Optional[Dict[str, float]] = None,
    hessian_hook=None,
    valid_len: Optional[int] = None,
    moe_shape_log: Optional[List[Tuple[int, int, int, int]]] = None,
):
    """Chunked Shortcut MoE prefill for [1, 1, C, 3072] BF16 -> [1, 1, C, 3072] FP32.
    When moe_layer.use_k1 is True: runs K1 (rows=8) directly on device (ZERO host expert loop!).
    Otherwise: falls back to stock grouped-by-expert path.
    When `valid_len < C`: padded rows `valid_len .. C-1` are EXCLUDED from routing/grouping so they
    never enlarge the active expert union or alter grouped matmul shapes.
    """
    vlen = C if valid_len is None else int(valid_len)
    if not (1 <= vlen <= C):
        raise ValueError(f"_moe_chunk_prefill: invalid valid_len={vlen} for C={C}")
    cfg = moe_layer.cfgs["hifi2_fp32"] if C >= 64 else moe_layer.cfgs["hifi4_fp32"]
    out_dt = ttnn.bfloat16 if C >= 64 else ttnn.float32

    # 1. Batched router + latent down_proj FIRST so rl_tt D2H starts before shared_expert!
    if C >= 64 and (C % 32 == 0):
        gd_tt = ttnn.linear(shortcut_in_bf16, moe_layer.w_gd, dtype=ttnn.float32, compute_kernel_config=cfg)
        rl_tt = ttnn.slice(gd_tt, [0, 0, 0, 0], [1, 1, C, 512])
        z_f = ttnn.slice(gd_tt, [0, 0, 0, 512], [1, 1, C, 1280])
        gd_tt.deallocate(True)
        z_tt = ttnn.typecast(z_f, ttnn.bfloat16)
        z_f.deallocate(True)
    else:
        rl_tt = ttnn.linear(shortcut_in_bf16, moe_layer.gate_w, dtype=ttnn.float32, compute_kernel_config=cfg)
        z_tt = ttnn.linear(shortcut_in_bf16, moe_layer.down_proj, dtype=ttnn.bfloat16, compute_kernel_config=cfg)

    def _launch_shared_expert():
        sh_h = ttnn.linear(ffn_in_bf16, moe_layer.sh_w1, dtype=out_dt, compute_kernel_config=cfg)
        sh_a = clamped_relu2_tt(sh_h, clamp_scale=moe_layer.clamp_scale, out_dtype=ttnn.bfloat16)
        sh_h.deallocate(True)
        sh_p = ttnn.linear(sh_a, moe_layer.sh_w2, dtype=out_dt, compute_kernel_config=cfg)
        sh_a.deallocate(True)
        return sh_p if getattr(moe_layer, "rep_shared_bfp8", False) else all_reduce_tp(sh_p, consume_input=True)

    if moe_layer.use_k1 and C > 16:
        # S3: Expert-grouped prefill (handles any C > 16 cleanly without unaligned B=16 tile slice/concat!)
        from ttmx.kernels.grouped_experts import (
            build_group_metadata_cpu,
            expert_batch,
            expert_rows,
            grouped_combine,
            grouped_pack,
        )
        router_topk = moe_layer.prefill_router_topk
        if router_topk is not None and C not in router_topk.bias_tt:
            router_topk = None  # not a prepared chunk size
        t_m0 = time.perf_counter()
        # Mandatory skip of padded rows: only read & route rows 0 .. vlen - 1!
        if router_topk is not None:
            cand_ids, cand_logits = router_topk.read_candidates(rl_tt, vlen)
        else:
            r_logits = ttnn.to_torch(ttnn.get_device_tensors(rl_tt)[0])[0, 0, :vlen, :].float()
            rl_tt.deallocate(True)
        t_m1 = time.perf_counter()
        # Lever P4: launch shared_expert on device IMMEDIATELY after rl_tt D2H so the 4 chips execute
        # sh_w1 -> clamped_relu2 -> sh_w2 -> all_reduce IN PARALLEL while host computes topk + metadata!
        shared_out = _launch_shared_expert()
        if router_topk is not None:
            G = router_topk.build(cand_ids, cand_logits, rl_tt)
            rl_tt.deallocate(True)
            meta_tt, gmap_tt, inv_tt = router_topk.buffers.upload(C)
            if routing_log is not None or hessian_hook is not None:
                topk_ids = router_topk.buffers.ids[:vlen].to(torch.int64)  # the buffer is reused by the next layer
        else:
            topk_ids, topk_weights = sigmoid_bias_topk(
                r_logits, moe_layer.router_biases, topk=moe_layer.topk, routed_scale=moe_layer.routed_scale
            )
            if vlen < C:
                # Build metadata strictly from valid rows [0..vlen), then pad inverse_idx to C with -1 (0xffffffff)
                meta_h, gmap_h, inv_v, G = build_group_metadata_cpu(topk_ids, topk_weights, moe_layer.num_experts)
                inv_h = torch.full((1, 1, C, 32), -1, dtype=torch.int32)
                inv_h[:, :, :vlen, :] = inv_v
            else:
                meta_h, gmap_h, inv_h, G = build_group_metadata_cpu(topk_ids, topk_weights, moe_layer.num_experts)
            meta_tt = ttnn.from_torch(meta_h, device=moe_layer.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            gmap_tt = ttnn.from_torch(gmap_h, device=moe_layer.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            inv_tt = ttnn.from_torch(inv_h, device=moe_layer.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        if routing_log is not None:
            for r_i in range(vlen):
                routing_log.append(topk_ids[r_i].tolist())
        if moe_shape_log is not None:
            moe_shape_log.append((moe_layer.idx, C, vlen, int(G)))
        t_m2 = time.perf_counter()

        if hessian_hook is not None:
            sc_h_cap = ttnn.to_torch(ttnn.get_device_tensors(shortcut_in_bf16)[0])[0, 0, :C, :].float()
            z_h_cap = ttnn.to_torch(ttnn.get_device_tensors(z_tt)[0])[0, 0, :C, :].float()
        xp, rp = grouped_pack(z_tt, gmap_tt, meta_tt, G)
        z_tt.deallocate(False)
        if router_topk is None:  # otherwise the metadata lives in the model's fixed buffers
            gmap_tt.deallocate(False)
        t_m3 = time.perf_counter()
        max_batch, rows = expert_batch(), expert_rows()
        if max_batch:
            experts = moe_layer.get_expert_batches(max_batch, rows)
            y_buf = experts.run(xp, rp, meta_tt, experts.empty_output(G))
        else:
            y_buf = ttnn.empty([1, 1, G * 32, 768], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=moe_layer.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            h_buf = ttnn.empty([1, 1, G * 32, 1024], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=moe_layer.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            moe_layer.get_grouped_experts().run(xp, rp, meta_tt, h_buf, y_buf)
            h_buf.deallocate(False)
        xp.deallocate(False); rp.deallocate(False)
        if router_topk is None:
            meta_tt.deallocate(False)
        t_m4 = time.perf_counter()

        rlat_p = grouped_combine(y_buf, inv_tt, selected=moe_layer.topk)
        y_buf.deallocate(False)
        if router_topk is None:
            inv_tt.deallocate(False)
        t_m5 = time.perf_counter()
        rlat_tt = all_reduce_tp(rlat_p, num_links=2, memory_config=ttnn.DRAM_MEMORY_CONFIG, consume_input=True)
        rlat_n_f = ttnn.rms_norm(rlat_tt, epsilon=moe_layer.norm_eps, weight=moe_layer.routed_norm_w, compute_kernel_config=moe_layer.cfgs["hifi4_fp32"])
        rlat_tt.deallocate(True)
        rlat_n = ttnn.typecast(rlat_n_f, ttnn.bfloat16)
        rlat_n_f.deallocate(True)
        if hessian_hook is not None:
            rlat_h_cap = ttnn.to_torch(ttnn.get_device_tensors(rlat_n)[0])[0, 0, :C, :].float()
            hessian_hook("moe", moe_layer.idx, sc_h_cap, z_h_cap, topk_ids, rlat_h_cap)
        routed_out = ttnn.linear(rlat_n, moe_layer.up_proj, dtype=out_dt, compute_kernel_config=cfg)
        rlat_n.deallocate(True)
        out_b = ttnn.add(routed_out, shared_out)
        routed_out.deallocate(True); shared_out.deallocate(True)
        out = ttnn.typecast(out_b, ttnn.float32) if out_dt == ttnn.bfloat16 else out_b
        if out_dt == ttnn.bfloat16:
            out_b.deallocate(True)
        t_m6 = time.perf_counter()
        if timers is not None:
            timers["moe_d2h_sync"] = timers.get("moe_d2h_sync", 0.0) + (t_m1 - t_m0)
            timers["moe_meta_h2d"] = timers.get("moe_meta_h2d", 0.0) + (t_m2 - t_m1)
            timers["moe_pack"] = timers.get("moe_pack", 0.0) + (t_m3 - t_m2)
            timers["moe_experts"] = timers.get("moe_experts", 0.0) + (t_m4 - t_m3)
            timers["moe_combine"] = timers.get("moe_combine", 0.0) + (t_m5 - t_m4)
            timers["moe_up"] = timers.get("moe_up", 0.0) + (t_m6 - t_m5)
        return out

    shared_out = _launch_shared_expert()
    if moe_layer.use_k1:
        B = 16
        router_b, experts_b = moe_layer.get_k1_for_rows(B)
        assert k1_prefill_bufs is not None
        scores_all = ttnn.sigmoid(rl_tt)
        rl_tt.deallocate(True)
        keys_all = ttnn.add(scores_all, moe_layer.router_biases_tt)

        # Pad C up to multiple of B=8 if needed (handles non-tile-multiple tail chunks cleanly!)
        rem = C % B
        C_pad = C + (B - rem if rem else 0)
        if rem:
            pad_z = ttnn.pad(z_tt, [(0, 0), (0, 0), (0, B - rem), (0, 0)], 0.0)
            z_tt.deallocate(True); z_tt = pad_z
            pad_s = ttnn.pad(scores_all, [(0, 0), (0, 0), (0, B - rem), (0, 0)], 0.0)
            scores_all.deallocate(True); scores_all = pad_s
            pad_k = ttnn.pad(keys_all, [(0, 0), (0, 0), (0, B - rem), (0, 0)], 0.0)
            keys_all.deallocate(True); keys_all = pad_k

        out_blocks = []
        for s0 in range(0, C_pad, B):
            ks_b = ttnn.slice(keys_all, [0, 0, s0, 0], [1, 1, s0 + B, 512], memory_config=ttnn.L1_MEMORY_CONFIG)
            sc_b = ttnn.slice(scores_all, [0, 0, s0, 0], [1, 1, s0 + B, 512], memory_config=ttnn.L1_MEMORY_CONFIG)
            z_b = ttnn.slice(z_tt, [0, 0, s0, 0], [1, 1, s0 + B, 768], memory_config=ttnn.L1_MEMORY_CONFIG)
            router_b.run(ks_b, sc_b, k1_prefill_bufs["sel"], k1_prefill_bufs["rw"])
            ks_b.deallocate(False); sc_b.deallocate(False)
            if routing_log is not None:
                sel_h = ttnn.to_torch(ttnn.get_device_tensors(k1_prefill_bufs["sel"])[0]).reshape(-1).to(torch.int32)
                cnt = int(sel_h[-1].item())
                u_ids = sel_h[:cnt].tolist()
                rw_h = ttnn.to_torch(ttnn.get_device_tensors(k1_prefill_bufs["rw"])[0])[0, 0, :B, :cnt].float()
                for r_i in range(min(B, C - s0)):
                    picked = [u_ids[j] for j in range(cnt) if rw_h[r_i, j].item() > 0.0]
                    routing_log.append(picked)
            experts_b.run(z_b, k1_prefill_bufs["sel"], k1_prefill_bufs["rw"], k1_prefill_bufs["h"], k1_prefill_bufs["out"])
            z_b.deallocate(False)
            rlat_b = ttnn.all_reduce(
                k1_prefill_bufs["out"], cluster_axis=1, num_links=1, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            out_blocks.append(rlat_b)
        scores_all.deallocate(True); keys_all.deallocate(True); z_tt.deallocate(True)

        rlat_pad = ttnn.concat(out_blocks, dim=2) if len(out_blocks) > 1 else out_blocks[0]
        if len(out_blocks) > 1:
            for ob in out_blocks:
                ob.deallocate(True)
        if rem:
            rlat_tt = ttnn.slice(rlat_pad, [0, 0, 0, 0], [1, 1, C, 768])
            rlat_pad.deallocate(True)
        else:
            rlat_tt = rlat_pad

        rlat_n = exact_rmsnorm(rlat_tt, moe_layer.routed_norm_w, moe_layer.norm_eps, out_dtype=ttnn.bfloat16)
        rlat_tt.deallocate(True)
        routed_out = ttnn.linear(rlat_n, moe_layer.up_proj, dtype=ttnn.float32, compute_kernel_config=cfg)
        rlat_n.deallocate(True)
        out = ttnn.add(routed_out, shared_out)
        routed_out.deallocate(True); shared_out.deallocate(True)
        return out

    r_logits = ttnn.to_torch(ttnn.get_device_tensors(rl_tt)[0])[0, 0, :C, :].float()
    rl_tt.deallocate(True)
    topk_ids, topk_weights = sigmoid_bias_topk(r_logits, moe_layer.router_biases, topk=moe_layer.topk, routed_scale=moe_layer.routed_scale)
    z_host = ttnn.to_torch(ttnn.get_device_tensors(z_tt)[0])[0, 0, :C, :].to(torch.bfloat16)
    z_tt.deallocate(True)

    # 3. Group tokens by unique active expert across chunk C -> 1 batched w1+act+w2 per active expert!
    routed_lat_host = torch.zeros((C, 768), dtype=torch.float32)
    unique_e = topk_ids.unique().tolist()
    for e_id in unique_e:
        tok_idxs, k_idxs = torch.where(topk_ids == e_id)
        n_e = int(tok_idxs.numel())
        ze_tt = ttnn.from_torch(z_host[tok_idxs].reshape(1, 1, n_e, 768), device=moe_layer.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        eh = ttnn.linear(ze_tt, moe_layer.exp_w1[e_id], dtype=ttnn.float32, compute_kernel_config=cfg)
        ze_tt.deallocate(True)
        ea = clamped_relu2_tt(eh, clamp_scale=moe_layer.clamp_scale, out_dtype=ttnn.bfloat16)
        eh.deallocate(True)
        ey_p = ttnn.linear(ea, moe_layer.exp_w2[e_id], dtype=ttnn.float32, compute_kernel_config=cfg)
        ea.deallocate(True)
        # Sum 4 TP partial shards on host (tiny: n_e x 768) and scatter-add with routing weights!
        ey_sum = sum(ttnn.to_torch(d)[0, 0, :n_e, :].float() for d in ttnn.get_device_tensors(ey_p))
        ey_p.deallocate(True)
        w_e = topk_weights[tok_idxs, k_idxs].unsqueeze(-1)
        routed_lat_host.index_add_(0, tok_idxs, ey_sum * w_e)

    # 4. Upload routed_lat [1, 1, C, 768] -> routed_expert_norm -> up_proj + shared_out
    rlat_tt = ttnn.from_torch(routed_lat_host.reshape(1, 1, C, 768), device=moe_layer.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    rlat_n = exact_rmsnorm(rlat_tt, moe_layer.routed_norm_w, moe_layer.norm_eps, out_dtype=ttnn.bfloat16)
    rlat_tt.deallocate(True)
    routed_out = ttnn.linear(rlat_n, moe_layer.up_proj, dtype=ttnn.float32, compute_kernel_config=cfg)
    rlat_n.deallocate(True)
    out = ttnn.add(routed_out, shared_out)
    routed_out.deallocate(True); shared_out.deallocate(True)
    return out


def _collect_yield_live_tensors(
    streams: Sequence[object],
    k3_bufs_cache: Dict[int, dict],
    k1_prefill_bufs: Optional[dict],
    gdp_valid_masks: Any,
    dsa_valid_mask_bf16: Any,
    dsa_valid_mask_ik_bf16: Any,
    states: Dict[int, object],
) -> List[Tuple[str, Any]]:
    """Collect every device tensor alive at a prefill yield point for arena disjointness checks."""
    out: List[Tuple[str, Any]] = []
    for i, s in enumerate(streams):
        if s is not None:
            out.append((f"streams[{i}]", s))
    for c_key, c_dict in k3_bufs_cache.items():
        if isinstance(c_dict, dict):
            for k, v in c_dict.items():
                if v is not None:
                    out.append((f"k3_bufs[{c_key}].{k}", v))
    if isinstance(k1_prefill_bufs, dict):
        for k, v in k1_prefill_bufs.items():
            if v is not None:
                out.append((f"k1_prefill_bufs.{k}", v))
    if gdp_valid_masks is not None:
        if isinstance(gdp_valid_masks, dict):
            for k, v in gdp_valid_masks.items():
                if v is not None:
                    out.append((f"gdp_valid_masks.{k}", v))
        elif isinstance(gdp_valid_masks, (list, tuple)):
            for i, v in enumerate(gdp_valid_masks):
                if v is not None:
                    out.append((f"gdp_valid_masks[{i}]", v))
        else:
            for attr in vars(gdp_valid_masks).items() if hasattr(gdp_valid_masks, "__dict__") else ():
                if attr[1] is not None and hasattr(attr[1], "buffer_address"):
                    out.append((f"gdp_valid_masks.{attr[0]}", attr[1]))
    if dsa_valid_mask_bf16 is not None:
        out.append(("dsa_valid_mask_bf16", dsa_valid_mask_bf16))
    if dsa_valid_mask_ik_bf16 is not None:
        out.append(("dsa_valid_mask_ik_bf16", dsa_valid_mask_ik_bf16))
    for mi, st in states.items():
        if st is None:
            continue
        # Include tensors allocated dynamically during prefill (conv_tail3_rm when not borrowed,
        # and DSA _ik_dev_chunks / _k_dev_chunks / _v_dev_chunks); persistent pool states
        # (S, conv_packed, paged KV) are pre-allocated before trace capture.
        t_tail = getattr(st, "conv_tail3_rm", None)
        if t_tail is not None and not getattr(st, "_tail3_borrowed", False) and hasattr(t_tail, "buffer_address"):
            out.append((f"states[{mi}].conv_tail3_rm", t_tail))
        for attr in ("_ik_dev_chunks", "_k_dev_chunks", "_v_dev_chunks"):
            chunks = getattr(st, attr, None)
            if chunks:
                for ci, ct in enumerate(chunks):
                    if ct is not None and hasattr(ct, "buffer_address"):
                        out.append((f"states[{mi}].{attr}[{ci}]", ct))
    return out


def prefill_chunked(
    model: NemoChonkModelTT,
    token_ids: List[int],
    states: Dict[int, object],
    chunk_size: int = 256,
    session=None,
    sync_final_device_state: bool = True,
    timers: Optional[dict] = None,
    routing_log_by_layer: Optional[Dict[int, List[List[int]]]] = None,
    use_k3: bool = True,
    hessian_hook=None,
    return_all_logits: bool = False,
    aligned_wy_split: bool = False,
    layer_hook=None,
    mtp_head=None,
    mtp_next_tokens: Optional[List[int]] = None,
    return_last_h_norm: bool = False,
    compute_logits: bool = True,
    block_yield_cb=None,
    block_yield_budget_s: float = 0.045,
    use_prepared_ladder: bool = False,
    pad_to_prepared_ladder: bool = False,
    moe_shape_log: Optional[List[Tuple[int, int, int, int]]] = None,
    pad_token_id: int = 1,
):
    """Prefill `token_ids` in chunks of `chunk_size`, updating `states`, and return last-position FP32 logits [262144].
    When use_k3=True (default): GDP conv1d + 3x Householder recurrence runs 100% on-device via K3 (zero host CPU!).
    When pad_to_prepared_ladder=True: pads any final chunk (or short prompt) up to the smallest prepared ladder
    size C_pad in (64, 128, 256, 512, 1024, 2048, 4096) with exact valid_len masking across GDP, DSA, MoE,
    LM head, and MTP (zero serve-time JIT compiles, single-launch short/tail prefill).
    """
    md = model.md
    rep = rep_mapper(md)
    T = len(token_ids)
    base_pos = getattr(states[model.blocks[0].mixer_idx], "pos", 0)
    last_h_norm_pt = None
    # Clear any stale host mirrors on GDP states and dev chunk lists on DSA states
    for blk in model.blocks:
        if blk.mixer_type == "M":
            states[blk.mixer_idx]._host_S = None
        else:
            st = states[blk.mixer_idx]
            st._k_dev_chunks = None
            st._v_dev_chunks = None
            st._ik_dev_chunks = None

    k3_bufs_cache: Dict[int, dict] = {}
    def _get_k3_bufs(C_cur: int) -> dict:
        if C_cur not in k3_bufs_cache:
            k3_bufs_cache[C_cur] = {
                "q_c": ttnn.from_torch(torch.zeros((1, 6, C_cur, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                "k_c": ttnn.from_torch(torch.zeros((1, 6, C_cur * 3, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                "v_c": ttnn.from_torch(torch.zeros((1, 6, C_cur * 3, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                "k2_out": ttnn.from_torch(torch.zeros((1, 6, C_cur, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            }
        return k3_bufs_cache[C_cur]

    k1_prefill_bufs = None
    if getattr(model, "use_k1", False) and (not pad_to_prepared_ladder) and (T < 64 or (T % 32 != 0)):
        from ttmx.blocks.moe import ShortcutMoETT
        first_moe = next(m for m in model.ffns.values() if isinstance(m, ShortcutMoETT))
        r16, e16 = first_moe.get_k1_for_rows(16)
        sel_b, rw_b = r16.alloc_outputs()
        h_b, out_b = e16.alloc_buffers()
        k1_prefill_bufs = {"sel": sel_b, "rw": rw_b, "h": h_b, "out": out_b}

    last_logits = None
    all_logits_chunks = [] if return_all_logits else None
    spans: List[Tuple[int, int, int]] = []
    pos_s = 0
    while pos_s < T:
        rem = min(chunk_size, T - pos_s)
        if pad_to_prepared_ladder:
            from ttmx.core.scheduler import select_padded_prepared_chunk_size
            v_sel, c_pad = select_padded_prepared_chunk_size(T - pos_s, chunk_size)
            spans.append((pos_s, pos_s + v_sel, c_pad))
            pos_s += v_sel
            continue
        if use_prepared_ladder:
            from ttmx.core.scheduler import select_prepared_chunk_size
            c_sel = select_prepared_chunk_size(T - pos_s, chunk_size)
            if c_sel > 0:
                spans.append((pos_s, pos_s + c_sel, c_sel))
                pos_s += c_sel
                continue
        if aligned_wy_split and rem > 64 and (rem % 32 != 0):
            aligned = (rem // 32) * 32
            spans.append((pos_s, pos_s + aligned, aligned))
            pos_s += aligned
        else:
            spans.append((pos_s, pos_s + rem, rem))
            pos_s += rem
    if timers is not None:
        for _tk in ("embed", "wide_norm", "gdp_32", "dsa_8", "dense_4", "moe_28", "lm_head", "write_paged_kv", "mtp_prefill"):
            timers.setdefault(_tk, 0.0)
    try:
      for start, end, C_pad in spans:
        if session is not None:
            session.check_health(f"prefill_chunk_{start}")
        vlen = end - start
        C = C_pad
        is_padded = vlen < C
        is_last_chunk = end == T

        gdp_valid_masks = None
        dsa_valid_mask_bf16 = None
        dsa_valid_mask_ik_bf16 = None
        if is_padded:
            from ttmx.blocks.gdp import build_gdp_valid_masks
            gdp_valid_masks = build_gdp_valid_masks(md, C, vlen, rep)
            mv_dsa = torch.zeros((1, 1, C, 1), dtype=torch.bfloat16)
            mv_dsa[0, 0, :vlen, 0] = 1.0
            dsa_valid_mask_bf16 = ttnn.from_torch(
                mv_dsa, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep
            )
            idx_hd = next(
                (model.mixers[b.mixer_idx].idx_head_dim for b in model.blocks if b.mixer_type == "S"),
                128,
            )
            dsa_valid_mask_ik_bf16 = ttnn.from_torch(
                mv_dsa.expand(1, 1, C, idx_hd).contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep
            )

        t0 = time.perf_counter()
        chunk_toks = token_ids[start:end] + ([int(pad_token_id)] * (C - vlen) if is_padded else [])
        ids_tt = ttnn.from_torch(torch.tensor([chunk_toks], dtype=torch.int32), device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        emb_sh = ttnn.embedding(ids_tt, model.emb_w, layout=ttnn.TILE_LAYOUT)
        ids_tt.deallocate(True)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, C, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3); emb_4d.deallocate(True)
        emb_fp32 = ttnn.typecast(emb_bf16, ttnn.float32); emb_bf16.deallocate(True)
        wide = PrefillWide(md, C)
        streams = wide.start(emb_fp32)
        if layer_hook is not None:
            wide.call_hook(layer_hook, "embed", streams[0], vlen)
        if timers is not None:
            timers["embed"] += time.perf_counter() - t0

        t_last_yield = time.perf_counter()
        for blk_i, blk in enumerate(model.blocks):
            mi = blk.mixer_idx
            tw0 = time.perf_counter()
            a_read = wide.read(streams, model.attn_read_facs[mi])
            if C >= 64 and (C % 32 == 0):
                an_f = ttnn.rms_norm(a_read, epsilon=model.norm_eps, weight=model.attn_norm_w[mi], compute_kernel_config=model.cfgs["hifi4_fp32"])
                attn_in = ttnn.typecast(an_f, ttnn.bfloat16); an_f.deallocate(True)
            else:
                attn_in = exact_rmsnorm(a_read, model.attn_norm_w[mi], model.norm_eps, out_dtype=ttnn.bfloat16)
            a_read.deallocate(True)
            attn_in = wide.full_rows(attn_in)
            shortcut_in = None
            if blk.ffn_type == "E":
                fi = blk.ffn_idx
                sc_read = wide.read(streams, model.sc_read_facs[fi])
                if C >= 64 and (C % 32 == 0):
                    sn_f = ttnn.rms_norm(sc_read, epsilon=model.norm_eps, weight=model.sc_norm_w[fi], compute_kernel_config=model.cfgs["hifi4_fp32"])
                    shortcut_in = ttnn.typecast(sn_f, ttnn.bfloat16); sn_f.deallocate(True)
                else:
                    shortcut_in = exact_rmsnorm(sc_read, model.sc_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
                sc_read.deallocate(True)
                shortcut_in = wide.full_rows(shortcut_in)
            if timers is not None:
                timers["wide_norm"] += time.perf_counter() - tw0

            tm0 = time.perf_counter()
            if blk.mixer_type == "M":
                if use_k3:
                    mixer_out = model.mixers[mi].forward_k2_k3_inplace(
                        attn_in, states[mi], C, _get_k3_bufs(C), save_snaps=False,
                        gdp_wo_hook=hessian_hook,
                        debug_hook=(lambda k, t: layer_hook(k, t, vlen)) if (layer_hook is not None and mi == 0) else None,
                        valid_len=vlen if is_padded else None,
                        valid_masks=gdp_valid_masks,
                    )
                    if timers is not None:
                        timers["gdp_dev"] = timers.get("gdp_dev", 0.0) + (time.perf_counter() - tm0)
                else:
                    mixer_out = _gdp_chunk_prefill(
                        model.mixers[mi], attn_in, states[mi], C, rep,
                        write_device_state=(is_last_chunk and sync_final_device_state),
                        timers=timers,
                    )
                if timers is not None:
                    timers["gdp_32"] += time.perf_counter() - tm0
            else:
                mixer_out = _dsa_chunk_prefill(
                    model.mixers[mi], attn_in, states[mi], C, rep,
                    write_paged_kv=(is_last_chunk and sync_final_device_state),
                    timers=timers,
                    valid_len=vlen if is_padded else None,
                    dsa_valid_mask_bf16=dsa_valid_mask_bf16,
                    dsa_valid_mask_ik_bf16=dsa_valid_mask_ik_bf16,
                )
                if timers is not None:
                    timers["dsa_8"] += time.perf_counter() - tm0
            attn_in.deallocate(True)

            tw1 = time.perf_counter()
            ws, rets = model.attn_write_facs[mi]
            streams = wide.write(streams, mixer_out, ws, rets)
            mixer_out.deallocate(True)
            if layer_hook is not None:
                wide.call_hook(layer_hook, f"after_mixer_{mi}", streams[0], C)
            if timers is not None:
                timers["wide_norm"] += time.perf_counter() - tw1

            if blk.ffn_idx is not None:
                fi = blk.ffn_idx
                tw2 = time.perf_counter()
                f_read = wide.read(streams, model.ffn_read_facs[fi])
                if C >= 64 and (C % 32 == 0):
                    fn_f = ttnn.rms_norm(f_read, epsilon=model.norm_eps, weight=model.ffn_norm_w[fi], compute_kernel_config=model.cfgs["hifi4_fp32"])
                    ffn_in = ttnn.typecast(fn_f, ttnn.bfloat16); fn_f.deallocate(True)
                else:
                    ffn_in = exact_rmsnorm(f_read, model.ffn_norm_w[fi], model.norm_eps, out_dtype=ttnn.bfloat16)
                f_read.deallocate(True)
                ffn_in = wide.full_rows(ffn_in)
                if timers is not None:
                    timers["wide_norm"] += time.perf_counter() - tw2

                tf0 = time.perf_counter()
                if blk.ffn_type == "-":
                    ffn_out = model.ffns[fi].forward(ffn_in)
                    if timers is not None:
                        timers["dense_4"] += time.perf_counter() - tf0
                else:
                    rlog = routing_log_by_layer.setdefault(fi, []) if routing_log_by_layer is not None else None
                    ffn_out = _moe_chunk_prefill(
                        model.ffns[fi], ffn_in, shortcut_in, C, rep,
                        k1_prefill_bufs=k1_prefill_bufs, routing_log=rlog, timers=timers,
                        hessian_hook=hessian_hook,
                        valid_len=vlen if is_padded else None,
                        moe_shape_log=moe_shape_log,
                    )
                    shortcut_in.deallocate(True)
                    if timers is not None:
                        timers["moe_28"] += time.perf_counter() - tf0
                ffn_in.deallocate(True)

                tw3 = time.perf_counter()
                ws_f, rets_f = model.ffn_write_facs[fi]
                streams = wide.write(streams, ffn_out, ws_f, rets_f)
                ffn_out.deallocate(True)
                if layer_hook is not None:
                    wide.call_hook(layer_hook, f"after_ffn_{fi}", streams[0], vlen)
                if timers is not None:
                    timers["wide_norm"] += time.perf_counter() - tw3
            if block_yield_cb is not None and (blk_i + 1) < len(model.blocks):
                if (time.perf_counter() - t_last_yield) >= block_yield_budget_s:
                    live_named = _collect_yield_live_tensors(
                        streams, k3_bufs_cache, k1_prefill_bufs,
                        gdp_valid_masks, dsa_valid_mask_bf16, dsa_valid_mask_ik_bf16,
                        states,
                    )
                    block_yield_cb(live_named)
                    t_last_yield = time.perf_counter()

        if is_padded:
            from ttmx.blocks.gdp import free_gdp_valid_masks
            free_gdp_valid_masks(gdp_valid_masks)
            if dsa_valid_mask_bf16 is not None:
                dsa_valid_mask_bf16.deallocate(True)
            if dsa_valid_mask_ik_bf16 is not None:
                dsa_valid_mask_ik_bf16.deallocate(True)

        need_full_h_norm = return_all_logits or (mtp_head is not None and mtp_next_tokens is not None)
        need_last_h = is_last_chunk and (return_last_h_norm or (compute_logits and not return_all_logits))
        if need_full_h_norm or need_last_h:
            tl0 = time.perf_counter()
            h_read = wide.full_rows(wide.read(streams, model.readout_facs))
            for s in streams:
                s.deallocate(True)
            streams = None
            h_norm = exact_rmsnorm(h_read, model.final_norm_w, model.norm_eps, out_dtype=ttnn.bfloat16)
            h_read.deallocate(True)
            if mtp_head is not None and mtp_next_tokens is not None:
                tmtp0 = time.perf_counter()
                mtp_head.prefill_kv_chunk(
                    mtp_next_tokens[start:end], h_norm, base_pos + start,
                    sync_paged=(is_last_chunk and sync_final_device_state),
                )
                if timers is not None:
                    timers["mtp_prefill"] = timers.get("mtp_prefill", 0.0) + (time.perf_counter() - tmtp0)
            if need_last_h:
                # One-hot select matmul: shape depends ONLY on ladder C (NEVER on vlen or t0_last!),
                # so 0 new program-cache entries ever compile for any prompt length under live traces!
                if C >= 32 and (C % 32 == 0):
                    sel_pt = torch.zeros((1, 1, 32, C), dtype=torch.bfloat16)
                    sel_pt[0, 0, 0, vlen - 1] = 1.0
                    sel_tt = ttnn.from_torch(sel_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                    h_tile = ttnn.matmul(sel_tt, h_norm, dtype=ttnn.bfloat16, compute_kernel_config=model.cfgs["hifi4_fp32"])
                    sel_tt.deallocate(True)
                    last_h_norm_pt = (
                        ttnn.to_torch(ttnn.get_device_tensors(h_tile)[0])[0, 0, :1, :]
                        .to(torch.bfloat16)
                        .reshape(1, 1, 1, 3072)
                        .contiguous()
                    )
                    h_tile.deallocate(True)
                else:
                    h_last_s = ttnn.slice(h_norm, [0, 0, vlen - 1, 0], [1, 1, vlen, 3072]) if C > 1 else h_norm
                    last_h_norm_pt = (
                        ttnn.to_torch(ttnn.get_device_tensors(h_last_s)[0])[0, 0, :1, :]
                        .to(torch.bfloat16)
                        .reshape(1, 1, 1, 3072)
                        .contiguous()
                    )
                    if C > 1:
                        h_last_s.deallocate(True)
            if return_all_logits:
                pc = model.pc_lm_head if C == 1 else None
                lg_sh = ttnn.linear(h_norm, model.lm_head_w, dtype=ttnn.float32, program_config=pc, compute_kernel_config=model.cfgs["hifi4_fp32"])
                h_norm.deallocate(True)
                shards = [ttnn.to_torch(d)[0, 0, :vlen, :].float() for d in ttnn.get_device_tensors(lg_sh)]
                lg_sh.deallocate(True)
                chunk_logits = torch.cat(shards, dim=-1)  # [vlen, 262144]
                all_logits_chunks.append(chunk_logits)
                last_logits = chunk_logits[-1]
            elif is_last_chunk and compute_logits:
                h_norm.deallocate(True)
                h_last_dev = ttnn.from_torch(
                    last_h_norm_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep
                )
                lg_sh = ttnn.linear(h_last_dev, model.lm_head_w, dtype=ttnn.float32, program_config=model.pc_lm_head, compute_kernel_config=model.cfgs["hifi4_fp32"])
                h_last_dev.deallocate(True)
                shards = [ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(lg_sh)]
                lg_sh.deallocate(True)
                last_logits = torch.cat(shards, dim=-1)
            else:
                h_norm.deallocate(True)
            if timers is not None:
                timers["lm_head"] += time.perf_counter() - tl0
        else:
            for s in streams:
                s.deallocate(True)
        streams = None
    finally:
        if streams is not None:
            for s in streams:
                try:
                    s.deallocate(True)
                except Exception:
                    pass
        if k1_prefill_bufs is not None:
            for t in k1_prefill_bufs.values():
                t.deallocate(True)
        for bd in k3_bufs_cache.values():
            for t in bd.values():
                t.deallocate(True)
        for blk in model.blocks:
            if blk.mixer_type == "M":
                if not sync_final_device_state:
                    st_g = states[blk.mixer_idx]
                    if getattr(st_g, "conv_tail3_rm", None) is not None:
                        st_g.conv_tail3_rm.deallocate(True)
                        st_g.conv_tail3_rm = None
            else:
                st = states[blk.mixer_idx]
                for attr in ("_k_dev_chunks", "_v_dev_chunks", "_ik_dev_chunks"):
                    lst = getattr(st, attr, None)
                    if lst:
                        for t in lst:
                            t.deallocate(True)
                    setattr(st, attr, None)

    out_lg = torch.cat(all_logits_chunks, dim=0) if return_all_logits else last_logits
    if return_last_h_norm:
        return out_lg, last_h_norm_pt
    return out_lg
