#!/usr/bin/env python3
"""Addendum A item 3: Real-dims 4-chip parity for EVERY prefill kernel at actual prefill sizes
(C=2048, E=512, G~512+, B=32 nb=64) on pinned vs cand.

Usage:
  run_p1_prefill_realdims_parity.py pinned
  run_p1_prefill_realdims_parity.py cand
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

REPO_ROOT = Path("/home/ttuser/work/nemochonk")
sys.path.insert(0, str(REPO_ROOT))

from ttmx.kernels.dsa_topk_mask import run_dsa_topk_mask
from ttmx.kernels.gdp_conv_split import run_gdp_conv_silu_split
from ttmx.kernels.grouped_experts import (
    NemoChonkGroupedExperts,
    build_group_metadata_cpu,
    grouped_combine,
    grouped_pack,
)
from ttmx.kernels.k1_moe import to_bank_sharded_bfp8
from ttmx.kernels.kv_tile_copy import copy_tiles_to_paged_kv
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.kernels.wy_scan import run_wy_scan_fused
from ttmx.kernels.wy_tinv import run_wy_tinv_fused

REF_PT = REPO_ROOT / "raw" / "p1_prefill_realdims_pinned_ref.pt"


def _to_rep(md, t: torch.Tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=md,
        memory_config=mem, mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )


def _from_chip0(md, t: ttnn.Tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).cpu()


def _rec(results, ref_t, out_t, name: str, t_cpu: torch.Tensor, extra: dict | None = None):
    c = t_cpu.detach().cpu()
    out_t[name] = c
    rec = {"shape": list(c.shape), "dtype": str(c.dtype)}
    if extra:
        rec.update(extra)
    if name in ref_t:
        diff = (c.float() - ref_t[name].float()).abs()
        ma = float(diff.max().item()) if diff.numel() else 0.0
        me = float(diff.mean().item()) if diff.numel() else 0.0
        rec["max_abs_vs_pinned"] = ma
        rec["mean_abs_vs_pinned"] = me
        rec["bit_exact"] = bool(ma == 0.0)
    results[name] = rec
    s = f"max_abs={rec['max_abs_vs_pinned']:.3e} mean={rec['mean_abs_vs_pinned']:.3e} exact={rec['bit_exact']}" if "max_abs_vs_pinned" in rec else "ref_saved"
    if extra:
        s += " " + " ".join(f"{k}={v}" for k, v in extra.items())
    print(f"  [{name:34s}] {s}", flush=True)


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "pinned"
    ref_t = torch.load(REF_PT, map_location="cpu", weights_only=False) if (tag == "cand" and REF_PT.exists()) else {}
    out_t = {}
    results = {}
    t0 = time.perf_counter()

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=360) as sess:
        md = sess.mesh_device
        g = torch.Generator().manual_seed(2048)

        # 1. Prefill GDPConvSplit at C=2048, nh=6, dk=128, dv=64
        C, nh, dk, dv = 2048, 6, 128, 64
        q_dim, k_dim, v_dim = nh * dk, nh * 3 * dk, nh * 3 * dv
        tot_c = q_dim + k_dim + v_dim
        qkvg = _to_rep(md, torch.randn(1, 1, C, 4608, generator=g, dtype=torch.bfloat16) * 0.2, ttnn.bfloat16)
        prev = _to_rep(md, torch.randn(1, 1, 32, tot_c, generator=g, dtype=torch.bfloat16) * 0.2, ttnn.bfloat16)
        cw = _to_rep(md, torch.randn(1, 1, 128, tot_c, generator=g, dtype=torch.bfloat16) * 0.2, ttnn.bfloat16)
        qo = _to_rep(md, torch.zeros(1, nh, C, dk, dtype=torch.float32))
        ko = _to_rep(md, torch.zeros(1, nh, C * 3, dk, dtype=torch.float32))
        vo = _to_rep(md, torch.zeros(1, nh, C * 3, dv, dtype=torch.float32))
        run_gdp_conv_silu_split(qkvg, prev, cw, qo, ko, vo, M=C)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "Real_GDPConvSplit_C2048_q", _from_chip0(md, qo)[:, :, -64:, :])
        _rec(results, ref_t, out_t, "Real_GDPConvSplit_C2048_k", _from_chip0(md, ko)[:, :, -64:, :])
        _rec(results, ref_t, out_t, "Real_GDPConvSplit_C2048_v", _from_chip0(md, vo)[:, :, -64:, :])
        for t in (qkvg, prev, cw, qo, ko, vo):
            t.deallocate(True)

        # 2. Prefill WYTinv + WYScan at B=32, nb=64 (C=2048), nh=6, L=96
        nb, B, L = 64, 32, 96
        N_tt = _to_rep(md, torch.tril(torch.randn(nh, nb, L, L, generator=g, dtype=torch.float32) * 0.05, diagonal=-1))
        T_tt = _to_rep(md, torch.zeros(nh, nb, L, L, dtype=torch.float32))
        run_wy_tinv_fused(N_tt, T_tt, H_local=nh, nb=nb, L=L)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "Real_WYTinv_nb64_B32", _from_chip0(md, T_tt)[:, -4:, :, :])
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
        _rec(results, ref_t, out_t, "Real_WYScan_nb64_O", _from_chip0(md, Oout)[:, -4:, :, :])
        _rec(results, ref_t, out_t, "Real_WYScan_nb64_S", _from_chip0(md, Sout))
        for t in (U, W, qd, intra, kdec, gl, Sin, Oout, Sout):
            t.deallocate(True)

        # 3. Prefill GroupedPack + GroupedExperts + GroupedCombine at C=2048, E=512, K=8 (G~512+)
        E, D, H, K = 512, 768, 1024, 8
        topk_ids = torch.randint(0, E, (C, K), generator=g, dtype=torch.int64)
        topk_w = torch.softmax(torch.randn(C, K, generator=g, dtype=torch.float32), dim=-1)
        emeta, gmap, inv, G_buf = build_group_metadata_cpu(topk_ids, topk_w, E)
        G_real = int(emeta[0, 0, 0, 0].item())
        w1_b = to_bank_sharded_bfp8(md, torch.randn(E, D, H, generator=g, dtype=torch.bfloat16) * 0.03, num_experts=E, k_dim=D, n_local=H)
        w2_b = to_bank_sharded_bfp8(md, torch.randn(E, H, D, generator=g, dtype=torch.bfloat16) * 0.03, num_experts=E, k_dim=H, n_local=D)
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
        _rec(results, ref_t, out_t, "Real_GroupedPack_C2048", _from_chip0(md, px)[:, :, :64, :], {"G_real": G_real, "G_buf": G_buf})
        _rec(results, ref_t, out_t, "Real_GroupedExperts_C2048", _from_chip0(md, yo)[:, :, :64, :], {"G_real": G_real, "G_buf": G_buf})
        _rec(results, ref_t, out_t, "Real_GroupedCombine_C2048", _from_chip0(md, comb)[:, :, -128:, :], {"G_real": G_real, "G_buf": G_buf})
        for t in (w1_b, w2_b, x_pf, gmap_tt, emeta_tt, inv_tt, px, rpx, ho, yo, comb):
            t.deallocate(True)

        # 4. Prefill KVTileCopy at C=2048, head_dim=256
        src_kv = _to_rep(md, torch.randn(1, 1, C, 256, generator=g, dtype=torch.bfloat16), ttnn.bfloat16)
        dst_kv = _to_rep(md, torch.zeros(64, 1, 64, 256, dtype=torch.bfloat16), ttnn.bfloat16)
        copy_tiles_to_paged_kv(src_kv, dst_kv, 0, C, 256)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "Real_KVTileCopy_C2048", _from_chip0(md, dst_kv)[31])
        src_kv.deallocate(True); dst_kv.deallocate(True)

        # 5. Prefill DSATopKMask at C=2048, pos0=2048, K=2048 (4096 cols)
        tot_sc = _to_rep(md, torch.randn(1, 1, C, 4096, generator=g, dtype=torch.bfloat16), ttnn.bfloat16)
        mask_out = _to_rep(md, torch.zeros(1, 1, C, 4096, dtype=torch.bfloat16), ttnn.bfloat16)
        run_dsa_topk_mask(tot_sc, mask_out, 2048, 2048)
        ttnn.synchronize_device(md)
        _rec(results, ref_t, out_t, "Real_DSATopKMask_C2048", _from_chip0(md, mask_out)[:, :, -32:, :256])
        tot_sc.deallocate(True); mask_out.deallocate(True)

    if tag == "pinned":
        torch.save(out_t, REF_PT)

    out_path = REPO_ROOT / "raw" / f"p1_prefill_realdims_parity_{tag}.json"
    payload = {"tag": tag, "elapsed_s": round(time.perf_counter() - t0, 2), "kernels": results}
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {out_path} ({payload['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
