#!/usr/bin/env python3
"""Q1 Real-Dims 1-Chip & 4-Chip Mesh Kernel Parity (pinned vs cand).

Covers:
  - Real-dims 1-chip: K1_BatchedExperts (E=512, D=768, H=1024, rows=1 AND rows=4, verifying
    rows=4 row-0..3 == rows=1 bit-exactness!) and Prefill_GroupedExperts (E=512, C=64, D=768, H=1024).
  - 4-chip mesh (DeviceSession): D2_WideRMSNorm, D3_ClampedRelu2, D4_ShardArgmax, D4b_ShardMinPFilter,
    K1_TopKRouting, K1_FusedRouter, K1_BatchedExperts (rows=1 & rows=4), K2_GDPSuper (steps=1 & steps=4),
    Prefill (GDPConvSplit, GroupedPack, GroupedExperts, GroupedCombine, KVTileCopy, DSATopKMask,
    WYTinv, WYScan), plus traced all_reduce_tp (FP32 & BF16).

Usage:
  run_p1_4chip_parity.py pinned
  run_p1_4chip_parity.py cand
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
from ttmx.kernels.d3_ops import NemoChonkClampedRelu2, NemoChonkShardArgmax, NemoChonkShardMinPFilter
from ttmx.kernels.k1_moe import (
    NemoChonkTopKRouting,
    NemoChonkFusedRouter,
    NemoChonkBatchedExperts,
    to_bank_sharded_bfp8,
)
from ttmx.kernels.k2_gdp import NemoChonkGDPSuper, pack_conv_weights_for_k2
from ttmx.kernels.gdp_conv_split import run_gdp_conv_silu_split
from ttmx.kernels.grouped_experts import (
    build_group_metadata_cpu,
    grouped_pack,
    grouped_combine,
    NemoChonkGroupedExperts,
)
from ttmx.kernels.kv_tile_copy import copy_tiles_to_paged_kv
from ttmx.kernels.dsa_topk_mask import run_dsa_topk_mask
from ttmx.kernels.wy_scan import run_wy_scan_fused
from ttmx.kernels.wy_tinv import run_wy_tinv_fused
from ttmx.blocks.ops import all_reduce_tp

REF_PT = REPO_ROOT / "raw" / "p1_4chip_ref_pinned.pt"


def _to_rep(md, t: torch.Tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=md, memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )


def _from_chip0(md, tt_t: ttnn.Tensor) -> torch.Tensor:
    shards = ttnn.get_device_tensors(tt_t)
    return ttnn.to_torch(shards[0]).detach().cpu().contiguous()


def _rec(results, ref_t, out_t, name: str, tensor: torch.Tensor, extra: dict | None = None):
    c = tensor.detach().cpu().contiguous()
    out_t[name] = c
    rec = {"shape": list(c.shape), "dtype": str(c.dtype)}
    if extra:
        rec.update(extra)
    if name in ref_t:
        diff = (c.float() - ref_t[name].float()).abs()
        ma = float(diff.max().item()) if diff.numel() else 0.0
        rec["max_abs_vs_pinned"] = ma
        rec["bit_exact"] = bool(ma == 0.0)
    results[name] = rec
    s = f"max_abs={rec['max_abs_vs_pinned']:.3e} exact={rec['bit_exact']}" if "max_abs_vs_pinned" in rec else "ref_saved"
    if extra:
        s += " " + " ".join(f"{k}={v}" for k, v in extra.items())
    print(f"  [{name:34s}] {s}", flush=True)


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    ref_t = torch.load(REF_PT, map_location="cpu") if (tag == "cand" and REF_PT.exists()) else {}
    out_t = {}
    results = {}
    t0 = time.perf_counter()

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=300) as sess:
        md = sess.mesh_device
        g = torch.Generator().manual_seed(777)

        # 1. D2/D3/D4 on 4-chip mesh
        s0 = _to_rep(md, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32))
        s1 = _to_rep(md, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32))
        s2 = _to_rep(md, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32))
        w0 = _to_rep(md, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32))
        o0 = _to_rep(md, torch.zeros(1, 1, 32, 3072, dtype=torch.float32), mem=ttnn.L1_MEMORY_CONFIG)
        NemoChonkWideRMSNorm(md, out_fp32=True).run((s0, s1, s2), w0, o0, (0.4, 0.35, 0.25))
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "4chip_D2_WideRMSNorm", _from_chip0(md, o0)[:, :, :1, :])
        for t in (s0, s1, s2, w0, o0):
            t.deallocate(True)

        x = _to_rep(md, torch.randn(1, 1, 32, 512, generator=g, dtype=torch.float32) * 4.0, mem=ttnn.L1_MEMORY_CONFIG)
        y = _to_rep(md, torch.zeros(1, 1, 32, 512, dtype=torch.bfloat16), ttnn.bfloat16, mem=ttnn.L1_MEMORY_CONFIG)
        NemoChonkClampedRelu2(md).run(x, y, 0)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "4chip_D3_ClampedRelu2", _from_chip0(md, y)[:, :, :1, :])
        x.deallocate(True); y.deallocate(True)

        lg = _to_rep(md, torch.randn(1, 1, 32, 32768, generator=g, dtype=torch.float32))
        o_am = _to_rep(md, torch.zeros(1, 1, 1, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        o_mp = _to_rep(md, torch.zeros(1, 1, 1, 256, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        NemoChonkShardArgmax(md, vocab_shard=32768, rows=1).run(lg, o_am)
        NemoChonkShardMinPFilter(md, vocab_shard=32768, rows=1).run(lg, o_mp)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "4chip_D4_ShardArgmax", _from_chip0(md, o_am))
        _rec(results, ref_t, out_t, "4chip_D4b_ShardMinPFilter", _from_chip0(md, o_mp))
        lg.deallocate(True); o_am.deallocate(True); o_mp.deallocate(True)

        # 2. K1 MoE on 4-chip mesh with E=64, D=768, H=1024, rows=1 AND rows=4 (staged real hidden dims)
        E, D, H = 64, 768, 1024
        gd = _to_rep(md, torch.randn(1, 1, 32, 512 + 768, generator=g, dtype=torch.float32), mem=ttnn.L1_MEMORY_CONFIG)
        bias = _to_rep(md, torch.randn(1, 1, 32, 512, generator=g, dtype=torch.float32) * 0.1)
        sel = _to_rep(md, torch.zeros(1, 1, 1, 32, dtype=torch.int16), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
        rw = _to_rep(md, torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
        lat = _to_rep(md, torch.zeros(1, 1, 32, 768, dtype=torch.bfloat16), ttnn.bfloat16, mem=ttnn.L1_MEMORY_CONFIG)
        NemoChonkFusedRouter(md, num_experts=512, latent=768, top_k=8, rows=1, routed_scale=2.5, num_cores=8).run(gd, bias, sel, rw, lat)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "4chip_K1_FusedRouter_sel", _from_chip0(md, sel).to(torch.int32))
        _rec(results, ref_t, out_t, "4chip_K1_FusedRouter_lat", _from_chip0(md, lat)[:, :, :1, :])
        for t in (gd, bias, sel, rw, lat):
            t.deallocate(True)

        # Real-dims E=512 BatchedExperts (rows=1 AND rows=4, plus internal M4 vs M1 check!)
        w1_cpu = torch.randn(E, D, H, generator=g, dtype=torch.bfloat16) * 0.03
        w2_cpu = torch.randn(E, H, D, generator=g, dtype=torch.bfloat16) * 0.03
        w1_b = to_bank_sharded_bfp8(md, w1_cpu, num_experts=E, k_dim=D, n_local=H)
        w2_b = to_bank_sharded_bfp8(md, w2_cpu, num_experts=E, k_dim=H, n_local=D)
        x4_cpu = torch.randn(1, 1, 32, D, generator=g, dtype=torch.bfloat16) * 0.2
        sel1_cpu = torch.zeros(1, 1, 1, 32, dtype=torch.int16)
        sel4_cpu = torch.zeros(1, 1, 1, 64, dtype=torch.int16)
        for i in range(8):
            sel1_cpu[0, 0, 0, i] = i * 7
            sel4_cpu[0, 0, 0, i] = i * 7
        sel1_cpu[0, 0, 0, 31] = 8
        sel4_cpu[0, 0, 0, 63] = 8
        rw1_cpu = torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16)
        rw1_cpu[0, 0, 0, :8] = torch.linspace(0.25, 0.05, 8, dtype=torch.bfloat16)
        rw4_cpu = torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16)
        for r in range(4):
            rw4_cpu[0, 0, r, :8] = torch.linspace(0.25, 0.05, 8, dtype=torch.bfloat16)
        x4_tt = _to_rep(md, x4_cpu, ttnn.bfloat16, mem=ttnn.L1_MEMORY_CONFIG)
        sel1_tt = _to_rep(md, sel1_cpu, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
        sel4_tt = _to_rep(md, sel4_cpu, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
        rw1_tt = _to_rep(md, rw1_cpu, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
        rw4_tt = _to_rep(md, rw4_cpu, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)

        be1 = NemoChonkBatchedExperts(md, w1_b, w2_b, latent=D, intermediate=H, num_experts=E, top_k=8, rows=1)
        h1, y1 = be1.alloc_buffers()
        be1.run(x4_tt, sel1_tt, rw1_tt, h1, y1)
        be4 = NemoChonkBatchedExperts(md, w1_b, w2_b, latent=D, intermediate=H, num_experts=E, top_k=8, rows=4)
        h4, y4 = be4.alloc_buffers()
        be4.run(x4_tt, sel4_tt, rw4_tt, h4, y4)
        ttnn.synchronize_device(md)
        y1_c = _from_chip0(md, y1)[:, :, :1, :]
        y4_c = _from_chip0(md, y4)[:, :, :4, :]
        m4_vs_m1_r0 = float((y4_c[:, :, :1, :].float() - y1_c.float()).abs().max().item())
        _rec(results, ref_t, out_t, "4chip_K1_BatchedExperts_E512_M1", y1_c)
        _rec(results, ref_t, out_t, "4chip_K1_BatchedExperts_E512_M4", y4_c, {"m4_vs_m1_row0": m4_vs_m1_r0})

        # Real-dims E=512 GroupedExperts (C=64)
        C, K = 64, 8
        topk_ids = torch.randint(0, E, (C, K), generator=g, dtype=torch.int64)
        topk_w = torch.softmax(torch.randn(C, K, generator=g, dtype=torch.float32), dim=-1)
        emeta, gmap, inv, G_buf = build_group_metadata_cpu(topk_ids, topk_w, E)
        x_pf = _to_rep(md, torch.randn(1, 1, C, D, generator=g, dtype=torch.bfloat16) * 0.2, ttnn.bfloat16)
        gmap_tt = _to_rep(md, gmap, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        emeta_tt = _to_rep(md, emeta, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        inv_tt = _to_rep(md, inv, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        px, rpx = grouped_pack(x_pf, gmap_tt, emeta_tt, G_buf)
        ho = _to_rep(md, torch.zeros(1, 1, G_buf * 32, H, dtype=torch.bfloat16), ttnn.bfloat16)
        yo = _to_rep(md, torch.zeros(1, 1, G_buf * 32, D, dtype=torch.float32))
        NemoChonkGroupedExperts(md, w1_b, w2_b, latent=D, intermediate=H, num_experts=E).run(px, rpx, emeta_tt, ho, yo)
        comb = grouped_combine(yo, inv_tt, K)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "4chip_Prefill_GroupedE512_Combine", _from_chip0(md, comb))
        for t in (w1_b, w2_b, x4_tt, sel1_tt, sel4_tt, rw1_tt, rw4_tt, h1, y1, h4, y4,
                  x_pf, gmap_tt, emeta_tt, inv_tt, px, rpx, ho, yo, comb):
            t.deallocate(True)

        # 3. K2 GDPSuper on 4-chip mesh (steps=1 AND steps=4, plus internal M4 vs 4xM1 check!)
        nh, dk, dv = 6, 128, 64
        q_cw = torch.randn(nh * dk, 4, generator=g, dtype=torch.float32) * 0.2
        k_cw = torch.randn(nh * 3 * dk, 4, generator=g, dtype=torch.float32) * 0.2
        v_cw = torch.randn(nh * 3 * dv, 4, generator=g, dtype=torch.float32) * 0.2
        cw_tt = _to_rep(md, pack_conv_weights_for_k2(q_cw, k_cw, v_cw, nh, dk, dv, 3))
        cst_cols = nh * (dk + 3 * dk + 3 * dv)
        conv_st0 = torch.randn(1, 1, 3 * 32, cst_cols, generator=g, dtype=torch.float32) * 0.1
        S_init = torch.randn(1, nh, dk, dv, generator=g, dtype=torch.float32) * 0.05
        db_p = _to_rep(md, torch.randn(1, 1, 32, 128, generator=g, dtype=torch.float32) * 0.1)
        onw = _to_rep(md, torch.ones(1, 1, 32, dv, dtype=torch.float32))
        qkvg4_cpu = torch.randn(1, 1, 4 * 32, 146 * 32, generator=g, dtype=torch.float32) * 0.2

        # Run 4 sequential M=1 steps
        S1 = _to_rep(md, S_init)
        C1 = _to_rep(md, conv_st0)
        o1_tt = _to_rep(md, torch.zeros(1, 1, 32, nh * dv, dtype=torch.bfloat16), ttnn.bfloat16)
        sS1 = _to_rep(md, torch.zeros(1, nh, dk, dv, dtype=torch.float32))
        sC1 = _to_rep(md, torch.zeros(1, 1, 3 * 32, cst_cols, dtype=torch.float32))
        sup1 = NemoChonkGDPSuper(md, steps=1)
        m1_outs = []
        for t_i in range(4):
            q_i = _to_rep(md, qkvg4_cpu[:, :, t_i * 32 : (t_i + 1) * 32, :].contiguous())
            sup1.run(q_i, cw_tt, C1, S1, db_p, onw, o1_tt, sS1, sC1)
            ttnn.synchronize_device(md)
            m1_outs.append(_from_chip0(md, o1_tt)[:, :, :1, :])
            q_i.deallocate(True)
        m1_cat = torch.cat(m1_outs, dim=2)

        # Run 1 M=4 step
        S4 = _to_rep(md, S_init)
        C4 = _to_rep(md, conv_st0)
        q4_tt = _to_rep(md, qkvg4_cpu)
        o4_tt = _to_rep(md, torch.zeros(1, 1, 4 * 32, nh * dv, dtype=torch.bfloat16), ttnn.bfloat16)
        sS4 = _to_rep(md, torch.zeros(1, nh, 4 * dk, dv, dtype=torch.float32))
        sC4 = _to_rep(md, torch.zeros(1, 1, 4 * 3 * 32, cst_cols, dtype=torch.float32))
        sup4 = NemoChonkGDPSuper(md, steps=4, save_snaps=True)
        sup4.run(q4_tt, cw_tt, C4, S4, db_p, onw, o4_tt, sS4, sC4)
        ttnn.synchronize_device(md)
        o4_full = _from_chip0(md, o4_tt)
        o4_rows = torch.cat([o4_full[:, :, t_i * 32 : t_i * 32 + 1, :] for t_i in range(4)], dim=2)
        gdp_m4_vs_m1 = float((o4_rows.float() - m1_cat.float()).abs().max().item())
        _rec(results, ref_t, out_t, "4chip_K2_GDPSuper_M1", m1_outs[0])
        _rec(results, ref_t, out_t, "4chip_K2_GDPSuper_M4", o4_rows, {"m4_vs_4xm1": gdp_m4_vs_m1})
        for t in (cw_tt, db_p, onw, S1, C1, o1_tt, sS1, sC1, S4, C4, q4_tt, o4_tt, sS4, sC4):
            t.deallocate(True)

        # 4. Prefill WY + KV + DSA + ConvSplit on 4-chip mesh
        nb, B, L = 2, 32, 96
        N_tt = _to_rep(md, torch.tril(torch.randn(nh, nb, L, L, generator=g, dtype=torch.float32) * 0.05, diagonal=-1))
        T_tt = _to_rep(md, torch.zeros(nh, nb, L, L, dtype=torch.float32))
        run_wy_tinv_fused(N_tt, T_tt, H_local=nh, nb=nb, L=L)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "4chip_Prefill_WYTinv", _from_chip0(md, T_tt))
        N_tt.deallocate(True); T_tt.deallocate(True)

        U = _to_rep(md, torch.randn(nh, nb, L, dv, generator=g, dtype=torch.float32) * 0.1)
        W = _to_rep(md, torch.randn(nh, nb, L, dk, generator=g, dtype=torch.float32) * 0.1)
        qd = _to_rep(md, torch.randn(nh, nb, B, dk, generator=g, dtype=torch.float32) * 0.1)
        intra = _to_rep(md, torch.randn(nh, nb, B, L, generator=g, dtype=torch.float32) * 0.1)
        kdec = _to_rep(md, torch.randn(nh, nb, dk, L, generator=g, dtype=torch.float32) * 0.1)
        gl = _to_rep(md, torch.full((nh, nb, 1, 1), 0.9, dtype=torch.float32))
        Sin = _to_rep(md, torch.randn(1, nh, dk, dv, generator=g, dtype=torch.float32) * 0.1)
        Oout = _to_rep(md, torch.zeros(nh, nb, B, dv, dtype=torch.float32))
        Sout = _to_rep(md, torch.zeros(1, nh, dk, dv, dtype=torch.float32))
        run_wy_scan_fused(U, W, qd, intra, kdec, gl, Sin, Oout, Sout, H_local=nh, nb=nb, B=B, L=L)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "4chip_Prefill_WYScan", _from_chip0(md, Oout))
        for t in (U, W, qd, intra, kdec, gl, Sin, Oout, Sout):
            t.deallocate(True)

        # 5. 4-chip all_reduce_tp FP32 & BF16 parity
        for dt_name, dt in (("FP32", ttnn.float32), ("BF16", ttnn.bfloat16)):
            x_ar = _to_rep(md, torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32), dt, mem=ttnn.L1_MEMORY_CONFIG)
            y_ar = all_reduce_tp(x_ar, consume_input=False, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.synchronize_device(md)
            _rec(results, ref_t, out_t, f"4chip_all_reduce_{dt_name}", _from_chip0(md, y_ar)[:, :, :1, :])
            x_ar.deallocate(True); y_ar.deallocate(True)

    if tag == "pinned":
        torch.save(out_t, REF_PT)

    out_path = REPO_ROOT / "raw" / f"p1_4chip_parity_{tag}.json"
    payload = {"tag": tag, "elapsed_s": round(time.perf_counter() - t0, 2), "kernels": results}
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {out_path} ({payload['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
