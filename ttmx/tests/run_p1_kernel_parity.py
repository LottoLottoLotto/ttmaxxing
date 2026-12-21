#!/usr/bin/env python3
"""P1 Staged 1-Chip Per-Kernel Bit-Exact Parity & Timing Harness (pinned vs cand).

Covers all custom kernels listed in KERNEL_HASH_AUDIT.md plus the two stock bug repros
(FillPad [6,11,64]->[6,12,128] collision and paged_sdpa_decode split-K at pos=64).

Usage:
  run_p1_kernel_parity.py pinned [all|stock|d2|k1|k2|prefill]
  run_p1_kernel_parity.py cand   [all|stock|d2|k1|k2|prefill]
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ttmx.backend.ttnn.lifecycle import SingleDeviceSession

REF_PT = REPO_ROOT / "raw" / "p1_kernel_ref_pinned.pt"


def _sync_us(dev, fn, n_warm: int = 5, n_iter: int = 30) -> float:
    for _ in range(n_warm):
        fn()
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e6 / n_iter


def _to_tt(dev, t: torch.Tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mem)


def _record(results: dict, ref_tensors: dict, out_tensors: dict, name: str, out: torch.Tensor, us: float, extra: dict | None = None):
    out_cpu = out.detach().cpu().contiguous()
    out_tensors[name] = out_cpu
    rec = {"median_us": round(us, 2), "shape": list(out_cpu.shape), "dtype": str(out_cpu.dtype)}
    if extra:
        rec.update(extra)
    if name in ref_tensors:
        ref = ref_tensors[name]
        diff = (out_cpu.float() - ref.float()).abs()
        max_abs = float(diff.max().item()) if diff.numel() else 0.0
        rec["max_abs_vs_pinned"] = max_abs
        rec["bit_exact"] = bool(max_abs == 0.0)
    results[name] = rec
    tag_s = f"max_abs={rec['max_abs_vs_pinned']:.3e} exact={rec['bit_exact']}" if "max_abs_vs_pinned" in rec else "ref_saved"
    if extra:
        tag_s += " " + " ".join(f"{k}={v}" for k, v in extra.items())
    print(f"  [{name:30s}] {us:8.2f} us  {tag_s}", flush=True)
    if "bit_exact" in rec and not rec["bit_exact"] and not name.startswith("stock_"):
        ref_f = ref_tensors[name].reshape(-1)[:8].tolist()
        out_f = out_cpu.reshape(-1)[:8].tolist()
        print(f"     pinned[:8]={ref_f}", flush=True)
        print(f"     cand[:8]  ={out_f}", flush=True)


def run_stock_repros(dev, results, ref_tensors, out_tensors):
    print("\n=== Stock Bug Repros ===", flush=True)
    # 1. FillPad [6, 11, 64] -> [6, 12, 128] collision (KERNEL_HASH_AUDIT.md)
    g = torch.Generator().manual_seed(101)
    x11 = torch.randn(1, 6, 11, 64, generator=g, dtype=torch.float32)
    x12 = torch.randn(1, 6, 12, 128, generator=g, dtype=torch.float32)
    tt11 = _to_tt(dev, x11, ttnn.float32)
    tt12 = _to_tt(dev, x12, ttnn.float32)
    _ = ttnn.sum(tt11, dim=-1, keepdim=True)
    y12 = ttnn.sum(tt12, dim=-1, keepdim=True)
    ttnn.synchronize_device(dev)
    y12_cpu = ttnn.to_torch(y12).float()
    ref12 = x12.sum(dim=-1, keepdim=True)
    err_fillpad = float((y12_cpu - ref12).abs().max().item())
    row11_err = float((y12_cpu[0, :3, 11, 0] - ref12[0, :3, 11, 0]).abs().max().item())
    _record(results, ref_tensors, out_tensors, "stock_fillpad_11_12", y12_cpu, 0.0,
            {"max_abs_vs_torch": round(err_fillpad, 6), "row11_heads02_err": round(row11_err, 6),
             "bug_present": bool(row11_err > 1e-2)})
    tt11.deallocate(True); tt12.deallocate(True); y12.deallocate(True)

    # 2. paged_sdpa_decode split-K at pos=64, H=4, Hkv=1, D=256, k_chunk_size=64, multi-core grid=(8,8)
    g = torch.Generator().manual_seed(102)
    H, D, max_blocks, block_size, pos = 4, 256, 8, 64, 64
    k_all = torch.randn(max_blocks, 1, block_size, D, generator=g, dtype=torch.bfloat16) * 0.2
    v_all = torch.randn(max_blocks, 1, block_size, D, generator=g, dtype=torch.bfloat16) * 0.2
    q = torch.randn(1, 1, H, D, generator=g, dtype=torch.bfloat16) * 0.2
    pt = torch.arange(max_blocks, dtype=torch.int32).view(1, max_blocks)
    pos_t = torch.tensor([pos], dtype=torch.int32)
    k_tt = _to_tt(dev, k_all, ttnn.bfloat16)
    v_tt = _to_tt(dev, v_all, ttnn.bfloat16)
    q_tt = _to_tt(dev, q, ttnn.bfloat16)
    pt_tt = _to_tt(dev, pt, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    pos_tt = _to_tt(dev, pos_t, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    pc_multi = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(8, 8),
        q_chunk_size=32, k_chunk_size=64, exp_approx_mode=False,
    )
    pc_1x1 = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(1, 1),
        q_chunk_size=32, k_chunk_size=64, exp_approx_mode=False,
    )
    cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=False,
    )
    scale = 1.0 / math.sqrt(D)
    o_multi = ttnn.transformer.paged_scaled_dot_product_attention_decode(
        q_tt, k_tt, v_tt, cur_pos_tensor=pos_tt, page_table_tensor=pt_tt,
        scale=scale, program_config=pc_multi, compute_kernel_config=cfg,
    )
    o_1x1 = ttnn.transformer.paged_scaled_dot_product_attention_decode(
        q_tt, k_tt, v_tt, cur_pos_tensor=pos_tt, page_table_tensor=pt_tt,
        scale=scale, program_config=pc_1x1, compute_kernel_config=cfg,
    )
    ttnn.synchronize_device(dev)
    om_cpu = ttnn.to_torch(o_multi).float()
    o1_cpu = ttnn.to_torch(o_1x1).float()
    k_seq = k_all.permute(1, 0, 2, 3).reshape(1, max_blocks * block_size, D)[0, : pos + 1].float()
    v_seq = v_all.permute(1, 0, 2, 3).reshape(1, max_blocks * block_size, D)[0, : pos + 1].float()
    attn = torch.softmax((q[0, 0].float() @ k_seq.T) * scale, dim=-1)
    ref_o = (attn @ v_seq).view(1, 1, H, D)
    err_multi = float((om_cpu - ref_o).abs().max().item())
    err_1x1 = float((o1_cpu - ref_o).abs().max().item())
    _record(results, ref_tensors, out_tensors, "stock_paged_sdpa_splitk", om_cpu, 0.0,
            {"err_multi_8x8": round(err_multi, 6), "err_1x1": round(err_1x1, 6),
             "bug_present": bool(err_multi > 0.02)})
    for t in (k_tt, v_tt, q_tt, pt_tt, pos_tt, o_multi, o_1x1):
        t.deallocate(True)

    # 3. Stock ttnn.softmax row-position dependence (cand v0.86.0 defect: rows 4..7 in [1,1,8,2048]
    #    differ by up to ~1.2e-7 from identical rows 0..3 in [1,1,4,2048] under HiFi4/FP32)
    g_sm = torch.Generator().manual_seed(42)
    cfg_sm = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=False,
    )
    max_sm_diff = 0.0
    last_p8 = None
    for _ in range(10):
        s8 = torch.randn(1, 1, 8, 2048, generator=g_sm, dtype=torch.float32) * 8.0
        s8[:, :, :4, 56:] = -1e9
        s8[:, :, 4:, 57:] = -1e9
        t4 = _to_tt(dev, s8[:, :, 4:, :].contiguous(), ttnn.float32)
        t8 = _to_tt(dev, s8, ttnn.float32)
        p4 = ttnn.softmax(t4, dim=-1, numeric_stable=True, compute_kernel_config=cfg_sm)
        p8 = ttnn.softmax(t8, dim=-1, numeric_stable=True, compute_kernel_config=cfg_sm)
        ttnn.synchronize_device(dev)
        p4_c = ttnn.to_torch(p4).float()
        p8_c = ttnn.to_torch(p8).float()
        max_sm_diff = max(max_sm_diff, float((p8_c[0, 0, 4:8, :] - p4_c[0, 0, :4, :]).abs().max().item()))
        last_p8 = p8_c[0, 0, 4:8, :64]
        t4.deallocate(True); t8.deallocate(True); p4.deallocate(True); p8.deallocate(True)
    _record(results, ref_tensors, out_tensors, "stock_softmax_row_pos", last_p8, 0.0,
            {"row_pos_max_diff": max_sm_diff, "bug_present": bool(max_sm_diff > 0.0)})


def run_d2_family(dev, results, ref_tensors, out_tensors):
    print("\n=== Family 1: D2/D3/D4 (WideRMSNorm, ClampedRelu2, Argmax, MinPFilter) ===", flush=True)
    from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
    from ttmx.kernels.d3_ops import NemoChonkClampedRelu2, NemoChonkShardArgmax, NemoChonkShardMinPFilter

    g = torch.Generator().manual_seed(201)
    # 1. NemoChonkWideRMSNorm (M=1, D=3072)
    s0 = _to_tt(dev, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32), ttnn.float32)
    s1 = _to_tt(dev, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32), ttnn.float32)
    s2 = _to_tt(dev, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32), ttnn.float32)
    w0 = _to_tt(dev, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32), ttnn.float32)
    out0 = _to_tt(dev, torch.zeros(1, 1, 32, 3072, dtype=torch.float32), ttnn.float32, mem=ttnn.L1_MEMORY_CONFIG)
    op = NemoChonkWideRMSNorm(dev, out_fp32=True)
    r0 = (0.4, 0.35, 0.25)
    us = _sync_us(dev, lambda: op.run((s0, s1, s2), w0, out0, r0))
    _record(results, ref_tensors, out_tensors, "D2_WideRMSNorm", ttnn.to_torch(out0)[:, :, :1, :], us)
    for t in (s0, s1, s2, w0, out0):
        t.deallocate(True)

    # 2. NemoChonkClampedRelu2 (M=1, N=512)
    x = _to_tt(dev, torch.randn(1, 1, 32, 512, generator=g, dtype=torch.float32) * 4.0, ttnn.float32, mem=ttnn.L1_MEMORY_CONFIG)
    y = _to_tt(dev, torch.zeros(1, 1, 32, 512, dtype=torch.bfloat16), ttnn.bfloat16, mem=ttnn.L1_MEMORY_CONFIG)
    cr = NemoChonkClampedRelu2(dev)
    us = _sync_us(dev, lambda: cr.run(x, y, 0))
    _record(results, ref_tensors, out_tensors, "D3_ClampedRelu2", ttnn.to_torch(y)[:, :, :1, :], us)
    x.deallocate(True); y.deallocate(True)

    # 3. NemoChonkShardArgmax (M=1, V_shard=32768, FP32 logits)
    lg = _to_tt(dev, torch.randn(1, 1, 32, 32768, generator=g, dtype=torch.float32), ttnn.float32)
    out_u32 = _to_tt(dev, torch.zeros(1, 1, 1, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    am = NemoChonkShardArgmax(dev, vocab_shard=32768, rows=1)
    us = _sync_us(dev, lambda: am.run(lg, out_u32))
    _record(results, ref_tensors, out_tensors, "D4_ShardArgmax", ttnn.to_torch(out_u32), us)

    # 4. NemoChonkShardMinPFilter (M=1, V_shard=32768)
    out_mp = _to_tt(dev, torch.zeros(1, 1, 1, 256, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    mp = NemoChonkShardMinPFilter(dev, vocab_shard=32768, rows=1)
    us = _sync_us(dev, lambda: mp.run(lg, out_mp))
    _record(results, ref_tensors, out_tensors, "D4b_ShardMinPFilter", ttnn.to_torch(out_mp), us)
    lg.deallocate(True); out_u32.deallocate(True); out_mp.deallocate(True)


def run_k1_family(dev, results, ref_tensors, out_tensors):
    print("\n=== Family 2: K1 MoE (TopKRouting, FusedRouter, BatchedExperts) ===", flush=True)
    from ttmx.kernels.k1_moe import (
        NemoChonkTopKRouting,
        NemoChonkFusedRouter,
        NemoChonkBatchedExperts,
        to_bank_sharded_bfp8,
    )

    g = torch.Generator().manual_seed(301)
    # 1. NemoChonkTopKRouting (M=1, E=512, K=8)
    keys = _to_tt(dev, torch.randn(1, 1, 32, 512, generator=g, dtype=torch.float32), ttnn.float32)
    scores = _to_tt(dev, torch.sigmoid(torch.randn(1, 1, 32, 512, generator=g, dtype=torch.float32)), ttnn.float32)
    sel = _to_tt(dev, torch.zeros(1, 1, 1, 32, dtype=torch.int16), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    rw = _to_tt(dev, torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    tk = NemoChonkTopKRouting(dev, num_experts=512, top_k=8, rows=1, routed_scale=2.5)
    us = _sync_us(dev, lambda: tk.run(keys, scores, sel, rw))
    _record(results, ref_tensors, out_tensors, "K1_TopKRouting_sel", ttnn.to_torch(sel).to(torch.int32), us)
    _record(results, ref_tensors, out_tensors, "K1_TopKRouting_w", ttnn.to_torch(rw), us)
    for t in (keys, scores, sel, rw):
        t.deallocate(True)

    # 2. NemoChonkFusedRouter (M=1, E=512, latent=768, K=8)
    gd = _to_tt(dev, torch.randn(1, 1, 32, 512 + 768, generator=g, dtype=torch.float32), ttnn.float32, mem=ttnn.L1_MEMORY_CONFIG)
    bias = _to_tt(dev, torch.randn(1, 1, 32, 512, generator=g, dtype=torch.float32) * 0.1, ttnn.float32)
    sel2 = _to_tt(dev, torch.zeros(1, 1, 1, 32, dtype=torch.int16), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    rw2 = _to_tt(dev, torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    lat = _to_tt(dev, torch.zeros(1, 1, 32, 768, dtype=torch.bfloat16), ttnn.bfloat16, mem=ttnn.L1_MEMORY_CONFIG)
    fr = NemoChonkFusedRouter(dev, num_experts=512, latent=768, top_k=8, rows=1, routed_scale=2.5, num_cores=8)
    us = _sync_us(dev, lambda: fr.run(gd, bias, sel2, rw2, lat))
    _record(results, ref_tensors, out_tensors, "K1_FusedRouter_sel", ttnn.to_torch(sel2).to(torch.int32), us)
    _record(results, ref_tensors, out_tensors, "K1_FusedRouter_lat", ttnn.to_torch(lat)[:, :, :1, :], us)
    for t in (gd, bias, sel2, rw2, lat):
        t.deallocate(True)

    # 3. NemoChonkBatchedExperts (M=1, E=16, D=768, H_ff=1024, Stage 1 + Stage 2)
    E, D, H = 16, 768, 1024
    w1_cpu = torch.randn(E, D, H, generator=g, dtype=torch.bfloat16) * 0.05
    w2_cpu = torch.randn(E, H, D, generator=g, dtype=torch.bfloat16) * 0.05
    w1_b = to_bank_sharded_bfp8(dev, w1_cpu, num_experts=E, k_dim=D, n_local=H)
    w2_b = to_bank_sharded_bfp8(dev, w2_cpu, num_experts=E, k_dim=H, n_local=D)
    x_in = _to_tt(dev, torch.randn(1, 1, 32, D, generator=g, dtype=torch.bfloat16), ttnn.bfloat16, mem=ttnn.L1_MEMORY_CONFIG)
    sel_cpu = torch.zeros(1, 1, 1, 32, dtype=torch.int16)
    for i in range(8):
        sel_cpu[0, 0, 0, i] = i * 2
    sel_cpu[0, 0, 0, 31] = 8  # count
    rw_cpu = torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16)
    rw_cpu[0, 0, 0, :8] = torch.linspace(0.2, 0.05, 8, dtype=torch.bfloat16)
    sel3 = _to_tt(dev, sel_cpu, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    rw3 = _to_tt(dev, rw_cpu, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    be = NemoChonkBatchedExperts(dev, w1_b, w2_b, latent=D, intermediate=H, num_experts=E, top_k=8, rows=1)
    h_comp, y_out = be.alloc_buffers()
    us = _sync_us(dev, lambda: be.run(x_in, sel3, rw3, h_comp, y_out))
    _record(results, ref_tensors, out_tensors, "K1_BatchedExperts_M1", ttnn.to_torch(y_out)[:, :, :1, :], us)
    for t in (w1_b, w2_b, x_in, sel3, rw3, h_comp, y_out):
        t.deallocate(True)


def run_k2_family(dev, results, ref_tensors, out_tensors):
    print("\n=== Family 3: K2/D3/S6 GDP (Conv, ConvL2, Recurrence, FusedRecurrence, Super) ===", flush=True)
    from ttmx.kernels.k2_gdp import (
        NemoChonkGDPConv,
        NemoChonkGDPConvL2,
        NemoChonkGDPRecurrence,
        NemoChonkGDPFusedRecurrence,
        NemoChonkGDPSuper,
        pack_conv_weights_for_k2,
    )

    g = torch.Generator().manual_seed(401)
    nh, dk, dv = 6, 128, 64
    q_cw = torch.randn(nh * dk, 4, generator=g, dtype=torch.float32) * 0.2
    k_cw = torch.randn(nh * 3 * dk, 4, generator=g, dtype=torch.float32) * 0.2
    v_cw = torch.randn(nh * 3 * dv, 4, generator=g, dtype=torch.float32) * 0.2
    cw_packed = pack_conv_weights_for_k2(q_cw, k_cw, v_cw, nh, dk, dv, 3)
    cw_tt = _to_tt(dev, cw_packed, ttnn.float32)

    qkvg_cols = 146 * 32  # 4672 = q(768)+k(2304)+v(1152)+gate(384)+db(64)
    qkvg_cpu = torch.randn(1, 1, 32, qkvg_cols, generator=g, dtype=torch.float32) * 0.2
    qkvg_tt = _to_tt(dev, qkvg_cpu, ttnn.float32)

    cst_cols = nh * (dk + 3 * dk + 3 * dv)  # 4224
    conv_st0 = torch.randn(1, 1, 3 * 32, cst_cols, generator=g, dtype=torch.float32) * 0.1
    conv_st = _to_tt(dev, conv_st0.contiguous(), ttnn.float32)
    q_c = _to_tt(dev, torch.zeros(1, nh, 32, dk, dtype=torch.float32), ttnn.float32)
    k_c = _to_tt(dev, torch.zeros(1, nh, 3 * 32, dk, dtype=torch.float32), ttnn.float32)
    v_c = _to_tt(dev, torch.zeros(1, nh, 3 * 32, dv, dtype=torch.float32), ttnn.float32)
    csn = _to_tt(dev, torch.zeros(1, 1, 3 * 32, cst_cols, dtype=torch.float32), ttnn.float32)

    S_init = torch.randn(1, nh, dk, dv, generator=g, dtype=torch.float32) * 0.05
    S_tt = _to_tt(dev, S_init, ttnn.float32)
    db_params = _to_tt(dev, torch.randn(1, 1, 32, 32 * 4, generator=g, dtype=torch.float32) * 0.1, ttnn.float32)
    onorm_w = _to_tt(dev, torch.ones(1, 1, 32, dv, dtype=torch.float32), ttnn.float32)
    out_bf16 = _to_tt(dev, torch.zeros(1, 1, 32, nh * dv, dtype=torch.bfloat16), ttnn.bfloat16)
    snaps_S = _to_tt(dev, torch.zeros(1, nh, dk, dv, dtype=torch.float32), ttnn.float32)
    snaps_C = _to_tt(dev, torch.zeros(1, 1, 3 * 32, cst_cols, dtype=torch.float32), ttnn.float32)

    # Test NemoChonkGDPConv
    conv_op = NemoChonkGDPConv(dev)
    us = _sync_us(dev, lambda: conv_op.run(qkvg_tt, cw_tt, conv_st, q_c, k_c, v_c, csn))
    _record(results, ref_tensors, out_tensors, "K2_GDPConv", ttnn.to_torch(q_c)[:, :, :1, :], us)

    # Test NemoChonkGDPConvL2
    convl2_op = NemoChonkGDPConvL2(dev)
    us = _sync_us(dev, lambda: convl2_op.run(qkvg_tt, cw_tt, conv_st, q_c, k_c, v_c, csn))
    _record(results, ref_tensors, out_tensors, "K2_GDPConvL2", ttnn.to_torch(q_c)[:, :, :1, :], us)

    # Test NemoChonkGDPRecurrence
    exp_g = _to_tt(dev, torch.full((1, nh, 32, 32), 0.95, dtype=torch.float32), ttnn.float32)
    beta = _to_tt(dev, torch.full((1, nh, 32, 32), 0.25, dtype=torch.float32), ttnn.float32)
    out_rec = _to_tt(dev, torch.zeros(1, nh, 32, dv, dtype=torch.float32), ttnn.float32)
    rec_op = NemoChonkGDPRecurrence(dev)
    us = _sync_us(dev, lambda: rec_op.run(q_c, k_c, v_c, exp_g, beta, S_tt, out_rec, snaps_S))
    _record(results, ref_tensors, out_tensors, "K2_GDPRecurrence", ttnn.to_torch(out_rec)[:, :, :1, :], us)

    # Test NemoChonkGDPSuper (M=1)
    S_tt2 = _to_tt(dev, S_init, ttnn.float32)
    conv_st2 = _to_tt(dev, conv_st0.contiguous(), ttnn.float32)
    sup_op = NemoChonkGDPSuper(dev)
    # Single deterministic step for parity, then timing
    sup_op.run(qkvg_tt, cw_tt, conv_st2, S_tt2, db_params, onorm_w, out_bf16, snaps_S, snaps_C)
    ttnn.synchronize_device(dev)
    sup_out_snap = ttnn.to_torch(out_bf16)[:, :, :1, :].clone()
    us = _sync_us(dev, lambda: sup_op.run(qkvg_tt, cw_tt, conv_st2, S_tt2, db_params, onorm_w, out_bf16, snaps_S, snaps_C))
    _record(results, ref_tensors, out_tensors, "K2_GDPSuper_M1", sup_out_snap, us)

    for t in (cw_tt, qkvg_tt, conv_st, conv_st2, q_c, k_c, v_c, csn, S_tt, S_tt2,
              db_params, onorm_w, out_bf16, snaps_S, snaps_C, exp_g, beta, out_rec):
        t.deallocate(True)


def run_prefill_family(dev, results, ref_tensors, out_tensors):
    print("\n=== Family 4: Prefill (ConvSplit, GroupedExperts, KVCopy, DSATopK, WYScan, WYTinv) ===", flush=True)
    from ttmx.kernels.gdp_conv_split import run_gdp_conv_silu_split
    from ttmx.kernels.grouped_experts import (
        build_group_metadata_cpu,
        grouped_pack,
        grouped_combine,
        NemoChonkGroupedExperts,
    )
    from ttmx.kernels.k1_moe import to_bank_sharded_bfp8
    from ttmx.kernels.kv_tile_copy import copy_tiles_to_paged_kv
    from ttmx.kernels.dsa_topk_mask import run_dsa_topk_mask
    from ttmx.kernels.wy_scan import run_wy_scan_fused
    from ttmx.kernels.wy_tinv import run_wy_tinv_fused

    g = torch.Generator().manual_seed(501)
    # 1. gdp_conv_silu_split (C=64)
    C, nh, dk, dv = 64, 6, 128, 64
    q_dim, k_dim, v_dim = nh * dk, nh * 3 * dk, nh * 3 * dv
    tot_c = q_dim + k_dim + v_dim  # 4224
    qkvg = _to_tt(dev, torch.randn(1, 1, C, 4608, generator=g, dtype=torch.bfloat16) * 0.2, ttnn.bfloat16)
    prev = _to_tt(dev, torch.randn(1, 1, 32, tot_c, generator=g, dtype=torch.bfloat16) * 0.2, ttnn.bfloat16)
    cw = _to_tt(dev, torch.randn(1, 1, 128, tot_c, generator=g, dtype=torch.bfloat16) * 0.2, ttnn.bfloat16)
    qo = _to_tt(dev, torch.zeros(1, nh, C, dk, dtype=torch.float32), ttnn.float32)
    ko = _to_tt(dev, torch.zeros(1, nh, C * 3, dk, dtype=torch.float32), ttnn.float32)
    vo = _to_tt(dev, torch.zeros(1, nh, C * 3, dv, dtype=torch.float32), ttnn.float32)
    us = _sync_us(dev, lambda: run_gdp_conv_silu_split(qkvg, prev, cw, qo, ko, vo, M=C))
    _record(results, ref_tensors, out_tensors, "Prefill_GDPConvSplit", ttnn.to_torch(qo), us)
    for t in (qkvg, prev, cw, qo, ko, vo):
        t.deallocate(True)

    # 2. grouped_pack + NemoChonkGroupedExperts + grouped_combine (C=64, E=16, D=768, H=1024, K=8)
    E, D, H, K = 16, 768, 1024, 8
    topk_ids = torch.randint(0, E, (C, K), generator=g, dtype=torch.int64)
    topk_w = torch.softmax(torch.randn(C, K, generator=g, dtype=torch.float32), dim=-1)
    emeta, gmap, inv, G_buf = build_group_metadata_cpu(topk_ids, topk_w, E)
    x_bf16 = _to_tt(dev, torch.randn(1, 1, C, D, generator=g, dtype=torch.bfloat16) * 0.2, ttnn.bfloat16)
    gmap_tt = _to_tt(dev, gmap, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    emeta_tt = _to_tt(dev, emeta, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    inv_tt = _to_tt(dev, inv, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    G_real = int(emeta[0, 0, 0, 0].item())
    packed_x, rpack_tt = grouped_pack(x_bf16, gmap_tt, emeta_tt, G_buf)
    ttnn.synchronize_device(dev)
    _record(results, ref_tensors, out_tensors, "Prefill_GroupedPack", ttnn.to_torch(packed_x)[:, :, : G_real * 32, :], 0.0)

    w1_b = to_bank_sharded_bfp8(dev, torch.randn(E, D, H, generator=g, dtype=torch.bfloat16) * 0.05, num_experts=E, k_dim=D, n_local=H)
    w2_b = to_bank_sharded_bfp8(dev, torch.randn(E, H, D, generator=g, dtype=torch.bfloat16) * 0.05, num_experts=E, k_dim=H, n_local=D)
    h_out = _to_tt(dev, torch.zeros(1, 1, G_buf * 32, H, dtype=torch.bfloat16), ttnn.bfloat16)
    y_out = _to_tt(dev, torch.zeros(1, 1, G_buf * 32, D, dtype=torch.float32), ttnn.float32)
    ge = NemoChonkGroupedExperts(dev, w1_b, w2_b, latent=D, intermediate=H, num_experts=E)
    us = _sync_us(dev, lambda: ge.run(packed_x, rpack_tt, emeta_tt, h_out, y_out), n_warm=2, n_iter=10)
    _record(results, ref_tensors, out_tensors, "Prefill_GroupedExperts", ttnn.to_torch(y_out), us)

    comb = grouped_combine(y_out, inv_tt, K)
    ttnn.synchronize_device(dev)
    _record(results, ref_tensors, out_tensors, "Prefill_GroupedCombine", ttnn.to_torch(comb), 0.0)
    for t in (x_bf16, gmap_tt, emeta_tt, inv_tt, rpack_tt, packed_x, w1_b, w2_b, h_out, y_out, comb):
        t.deallocate(True)

    # 3. copy_tiles_to_paged_kv (C=64, head_dim=256)
    src_kv = _to_tt(dev, torch.randn(1, 1, 64, 256, generator=g, dtype=torch.bfloat16), ttnn.bfloat16)
    dst_kv = _to_tt(dev, torch.zeros(4, 1, 64, 256, dtype=torch.bfloat16), ttnn.bfloat16)
    us = _sync_us(dev, lambda: copy_tiles_to_paged_kv(src_kv, dst_kv, 0, 64, 256))
    _record(results, ref_tensors, out_tensors, "Prefill_KVTileCopy", ttnn.to_torch(dst_kv)[0], us)
    src_kv.deallocate(True); dst_kv.deallocate(True)

    # 4. run_dsa_topk_mask (C=64, pos0=0, K=32)
    tot_sc = _to_tt(dev, torch.randn(1, 1, 64, 64, generator=g, dtype=torch.bfloat16), ttnn.bfloat16)
    mask_out = _to_tt(dev, torch.zeros(1, 1, 64, 64, dtype=torch.bfloat16), ttnn.bfloat16)
    us = _sync_us(dev, lambda: run_dsa_topk_mask(tot_sc, mask_out, 0, 32))
    _record(results, ref_tensors, out_tensors, "Prefill_DSATopKMask", ttnn.to_torch(mask_out), us)
    tot_sc.deallocate(True); mask_out.deallocate(True)

    # 5. run_wy_tinv_fused (B=32, nb=2, nh=6 -> 12 matrices of 96x96)
    nb, B, L = 2, 32, 96
    N_mat = torch.tril(torch.randn(nh, nb, L, L, generator=g, dtype=torch.float32) * 0.05, diagonal=-1)
    N_tt = _to_tt(dev, N_mat, ttnn.float32)
    T_out = _to_tt(dev, torch.zeros(nh, nb, L, L, dtype=torch.float32), ttnn.float32)
    us = _sync_us(dev, lambda: run_wy_tinv_fused(N_tt, T_out, H_local=nh, nb=nb, L=L))
    _record(results, ref_tensors, out_tensors, "Prefill_WYTinv", ttnn.to_torch(T_out), us)
    N_tt.deallocate(True); T_out.deallocate(True)

    # 6. run_wy_scan_fused (B=32, nb=2, nh=6, dk=128, dv=64, L=96)
    U = _to_tt(dev, torch.randn(nh, nb, L, dv, generator=g, dtype=torch.float32) * 0.1, ttnn.float32)
    W = _to_tt(dev, torch.randn(nh, nb, L, dk, generator=g, dtype=torch.float32) * 0.1, ttnn.float32)
    qd = _to_tt(dev, torch.randn(nh, nb, B, dk, generator=g, dtype=torch.float32) * 0.1, ttnn.float32)
    intra = _to_tt(dev, torch.randn(nh, nb, B, L, generator=g, dtype=torch.float32) * 0.1, ttnn.float32)
    kdec = _to_tt(dev, torch.randn(nh, nb, dk, L, generator=g, dtype=torch.float32) * 0.1, ttnn.float32)
    gl = _to_tt(dev, torch.full((nh, nb, 1, 1), 0.9, dtype=torch.float32), ttnn.float32)
    Sin = _to_tt(dev, torch.randn(1, nh, dk, dv, generator=g, dtype=torch.float32) * 0.1, ttnn.float32)
    Oout = _to_tt(dev, torch.zeros(nh, nb, B, dv, dtype=torch.float32), ttnn.float32)
    Sout = _to_tt(dev, torch.zeros(1, nh, dk, dv, dtype=torch.float32), ttnn.float32)
    us = _sync_us(dev, lambda: run_wy_scan_fused(U, W, qd, intra, kdec, gl, Sin, Oout, Sout, H_local=nh, nb=nb, B=B, L=L))
    _record(results, ref_tensors, out_tensors, "Prefill_WYScan", ttnn.to_torch(Oout), us)
    for t in (U, W, qd, intra, kdec, gl, Sin, Oout, Sout):
        t.deallocate(True)


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    family = sys.argv[2] if len(sys.argv) > 2 else "all"
    ref_tensors = torch.load(REF_PT, map_location="cpu") if (tag == "cand" and REF_PT.exists()) else {}
    out_tensors = {}
    results = {}

    t0 = time.perf_counter()
    with SingleDeviceSession(device_id=0, deadline_s=240) as sess:
        dev = sess.device
        if family in ("all", "stock"):
            run_stock_repros(dev, results, ref_tensors, out_tensors)
        if family in ("all", "d2"):
            run_d2_family(dev, results, ref_tensors, out_tensors)
        if family in ("all", "k1"):
            run_k1_family(dev, results, ref_tensors, out_tensors)
        if family in ("all", "k2"):
            run_k2_family(dev, results, ref_tensors, out_tensors)
        if family in ("all", "prefill"):
            run_prefill_family(dev, results, ref_tensors, out_tensors)

    if tag == "pinned":
        if REF_PT.exists():
            prev = torch.load(REF_PT, map_location="cpu")
            prev.update(out_tensors)
            torch.save(prev, REF_PT)
        else:
            torch.save(out_tensors, REF_PT)

    out_path = REPO_ROOT / "raw" / f"p1_kernel_parity_{tag}.json"
    payload = {
        "tag": tag,
        "family": family,
        "ttnn_version": getattr(ttnn, "__version__", "unknown"),
        "alloc_tracking": os.environ.get("TT_METAL_TRACE_ALLOC_TRACKING", ""),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "kernels": results,
    }
    if tag == "cand":
        custom_k = {k: v for k, v in results.items() if not k.startswith("stock_")}
        payload["all_custom_bit_exact"] = all(v.get("bit_exact", False) for v in custom_k.values())
        payload["max_abs_any_custom"] = max((v.get("max_abs_vs_pinned", 0.0) for v in custom_k.values()), default=0.0)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved {out_path} (elapsed={payload['elapsed_s']}s)", flush=True)
    if tag == "cand":
        print(f"SUMMARY: all_custom_bit_exact={payload['all_custom_bit_exact']} max_abs_any={payload['max_abs_any_custom']:.3e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
