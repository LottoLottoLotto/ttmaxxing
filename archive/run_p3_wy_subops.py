#!/usr/bin/env python3
"""25s line-by-line sub-op breakdown of wy_prep_N, wy_UW_intra, and parallel_conv_split at C=4096 (B=32 vs B=64)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.gdp_wy_prefill import _get_wy_constants
from nemochonk_tt.wy_tinv import run_wy_tinv_fused
from nemochonk_tt.wy_scan import run_wy_scan_fused
from nemochonk_tt.ops import safe_reshape_tile

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"


def sm(md, fn):
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    r = fn()
    ttnn.synchronize_device(md)
    return (time.perf_counter() - t0) * 1000.0, r


def main():
    C = 4096
    Nh = 3
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180.0) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        model = NemoChonkModelTT(md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=8320, session=sess, use_k1=True, k1_cache_dir=K1_CACHE)
        gdp = model.mixers[0]
        wy_cfg = gdp.cfgs["hifi2_fp32"]

        q_n = ttnn.from_torch(torch.randn((1, 6, C, 128), dtype=torch.float32) * 0.1, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        k_n = ttnn.from_torch(torch.randn((1, 6, C * 3, 128), dtype=torch.float32) * 0.1, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        v_c = ttnn.from_torch(torch.randn((1, 6, C * 3, 64), dtype=torch.float32) * 0.1, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        g_m = ttnn.from_torch(-torch.rand((1, 6, C, 1), dtype=torch.float32) * 0.1, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        b_all = ttnn.from_torch(torch.rand((1, 6, C * 3, 1), dtype=torch.float32) * 0.1, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        S = ttnn.from_torch(torch.zeros((1, 6, 128, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        for B in (32, 64):
            L = B * Nh
            nb = C // B
            stril_tt, eye_tt, q_mask_tt, g_cum_mat_T, q_cum_mat_T, g_last_mat_T, g_last_1_T, m2_tt, moff_tts = _get_wy_constants(md, B=B, Nh=Nh, mesh_mapper=rep)
            for it in range(2):
                d = {}
                k_sub = ttnn.reshape(k_n, (6, nb, L, 128))
                v_sub = ttnn.reshape(v_c, (6, nb, L, 64))
                q_blk = ttnn.reshape(q_n, (6, nb, B, 128))
                d["reshape_g_beta"], (g_blk_T, beta_sub) = sm(md, lambda: (safe_reshape_tile(g_m, (6, nb, 1, B)), safe_reshape_tile(b_all, (6, nb, L, 1))))
                d["g_cum_4mm"], (g_cum_T, q_g_T, g_last_L_T, g_last_s) = sm(md, lambda: (
                    ttnn.matmul(g_blk_T, g_cum_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg),
                    ttnn.matmul(g_blk_T, q_cum_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg),
                    ttnn.matmul(g_blk_T, g_last_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg),
                    ttnn.matmul(g_blk_T, g_last_1_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg),
                ))
                d["g_perm_exp"], (g_cum_tt, q_g_tt, g_exp_tt, q_exp_tt, k_dec_sc_tt, g_last_exp_tt) = sm(md, lambda: (
                    (gc := ttnn.permute(g_cum_T, (0, 1, 3, 2))),
                    (qg := ttnn.permute(q_g_T, (0, 1, 3, 2))),
                    ttnn.exp(gc, fast_and_approximate_mode=False),
                    ttnn.exp(qg, fast_and_approximate_mode=False),
                    ttnn.exp(ttnn.subtract(ttnn.permute(g_last_L_T, (0, 1, 3, 2)), gc), fast_and_approximate_mode=False),
                    ttnn.exp(g_last_s, fast_and_approximate_mode=False),
                ))
                d["kv_beta"], (k_beta, v_beta) = sm(md, lambda: (ttnn.multiply(k_sub, beta_sub), ttnn.multiply(v_sub, beta_sub)))
                d["lmask_exp"], lmask = sm(md, lambda: ttnn.multiply(ttnn.exp(ttnn.clamp(ttnn.subtract(g_cum_tt, g_cum_T), max=0.0), fast_and_approximate_mode=False), stril_tt))
                d["kk_mm_N"], (k_sub_T_bf, N) = sm(md, lambda: (
                    (ksT := ttnn.permute(ttnn.typecast(k_sub, ttnn.bfloat16), (0, 1, 3, 2))),
                    ttnn.multiply(ttnn.matmul(ttnn.typecast(k_beta, ttnn.bfloat16), ksT, dtype=ttnn.float32, compute_kernel_config=wy_cfg), lmask),
                ))
                d["wy_tinv"], T = sm(md, lambda: (
                    (Tout := ttnn.empty((6, nb, L, L), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md)),
                    run_wy_tinv_fused(N, Tout, H_local=6, nb=nb, L=L),
                )[0])
                d["U_W_mm"], (U, W) = sm(md, lambda: (
                    (Tbf := ttnn.typecast(T, ttnn.bfloat16)),
                    ttnn.matmul(Tbf, ttnn.typecast(v_beta, ttnn.bfloat16), dtype=ttnn.float32, compute_kernel_config=wy_cfg),
                    ttnn.matmul(Tbf, ttnn.typecast(ttnn.multiply(k_beta, g_exp_tt), ttnn.bfloat16), dtype=ttnn.float32, compute_kernel_config=wy_cfg),
                )[1:])
                d["q_lm_exp"], q_lm = sm(md, lambda: ttnn.multiply(ttnn.exp(ttnn.clamp(ttnn.subtract(q_g_tt, g_cum_T), max=0.0), fast_and_approximate_mode=False), q_mask_tt))
                d["qk_intra"], intra = sm(md, lambda: ttnn.multiply(ttnn.matmul(ttnn.typecast(q_blk, ttnn.bfloat16), k_sub_T_bf, dtype=ttnn.float32, compute_kernel_config=wy_cfg), q_lm))
                d["qdec_kdec"], (q_decay, k_dec_t) = sm(md, lambda: (ttnn.multiply(q_blk, q_exp_tt), ttnn.permute(ttnn.multiply(k_sub, k_dec_sc_tt), (0, 1, 3, 2))))
                d["wy_scan"], (O_out, S_out) = sm(md, lambda: (
                    (Oo := ttnn.empty((6, nb, B, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md)),
                    (So := ttnn.empty((1, 6, 128, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md)),
                    run_wy_scan_fused(U, W, q_decay, intra, k_dec_t, g_last_exp_tt, S, Oo, So, H_local=6, nb=nb, B=B, L=L),
                )[:2])
                for x in [g_blk_T, beta_sub, g_cum_T, q_g_T, g_last_L_T, g_last_s, g_cum_tt, q_g_tt, g_exp_tt, q_exp_tt, k_dec_sc_tt, g_last_exp_tt, k_beta, v_beta, lmask, k_sub_T_bf, N, T, U, W, q_lm, intra, q_decay, k_dec_t, O_out, S_out]:
                    x.deallocate(False)
            print(f"\n=== WY C=4096 B={B} (nb={nb}, L={L}) TOTAL = {sum(d.values()):.3f} ms/L ({sum(d.values())*64/1000:.3f}s @ 8K) ===", flush=True)
            for k, v in d.items():
                print(f"  {k:16s}: {v:6.3f} ms/L ({v*64/1000:.3f}s @ 8K)", flush=True)


if __name__ == "__main__":
    main()
