#!/usr/bin/env python3
"""30s synchronized budget of the current P2c+P4+P3a 8K (C=4096, B=32) prefill step."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.gdp import _l2_normalize_fp32
from nemochonk_tt.gdp_wy_prefill import _get_wy_constants
from nemochonk_tt.wy_tinv import run_wy_tinv_fused
from nemochonk_tt.wy_scan import run_wy_scan_fused
from nemochonk_tt.ops import all_reduce_tp, clamped_relu2_tt, exact_rmsnorm, safe_reshape_tile, wide_read_tt, wide_write_tt
from nemochonk_tt.grouped_experts import build_group_metadata_cpu, grouped_combine, grouped_pack
from nemochonk_tt.moe import sigmoid_bias_topk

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
    B = 32
    Nh = 3
    L = B * Nh
    nb = C // B
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180.0) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        model = NemoChonkModelTT(md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=8320, session=sess, use_k1=True, k1_cache_dir=K1_CACHE)
        gdp = model.mixers[0]
        moe = model.ffns[5]
        x_bf = ttnn.from_torch(torch.randn((1, 1, C, 3072), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        # Warmup 1 pass then measure GDP layer at C=4096, B=32
        out = {}
        for rep_i in range(2):
            st = gdp.init_state()
            t = {}
            cfg = gdp.cfgs["hifi4_fp32"]
            wy_cfg = gdp.cfgs["hifi2_fp32"]
            t["wqkvg"], qkvg = sm(md, lambda: ttnn.linear(x_bf, gdp.wqkvg, dtype=ttnn.bfloat16, compute_kernel_config=cfg))
            t["w_db"], db = sm(md, lambda: ttnn.linear(x_bf, gdp.w_db, dtype=ttnn.float32, compute_kernel_config=cfg))

            def _pconv():
                qkv_bf = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, C, 4224])
                qkv_rm = ttnn.to_layout(qkv_bf, ttnn.ROW_MAJOR_LAYOUT); qkv_bf.deallocate(True)
                prev3 = ttnn.zeros((1, 1, 3, 4224), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=md)
                qkv_ext = ttnn.concat([prev3, qkv_rm], dim=2); prev3.deallocate(True); qkv_rm.deallocate(True)
                acc = None
                for tap in range(4):
                    sl_rm = ttnn.slice(qkv_ext, [0, 0, tap, 0], [1, 1, tap + C, 4224])
                    sl_t = ttnn.tilize(sl_rm); sl_rm.deallocate(True)
                    prod = ttnn.mul(sl_t, gdp.qkv_conv_4[tap]); sl_t.deallocate(True)
                    acc = prod if acc is None else ttnn.add(acc, prod)
                qkv_ext.deallocate(True)
                qkv_c_b = ttnn.silu(acc); acc.deallocate(True)
                qkv_c_rm = ttnn.to_layout(qkv_c_b, ttnn.ROW_MAJOR_LAYOUT); qkv_c_b.deallocate(True)
                q_sl = ttnn.slice(qkv_c_rm, [0, 0, 0, 0], [1, 1, C, 768])
                q_c = ttnn.typecast(ttnn.to_layout(ttnn.transpose(ttnn.reshape(q_sl, (1, C, 6, 128)), 1, 2), ttnn.TILE_LAYOUT), ttnn.float32)
                k_sl = ttnn.slice(qkv_c_rm, [0, 0, 0, 768], [1, 1, C, 3072])
                k_c = ttnn.typecast(ttnn.to_layout(ttnn.reshape(ttnn.transpose(ttnn.reshape(k_sl, (1, C, 6, 384)), 1, 2), (1, 6, C * 3, 128)), ttnn.TILE_LAYOUT), ttnn.float32)
                v_sl = ttnn.slice(qkv_c_rm, [0, 0, 0, 3072], [1, 1, C, 4224]); qkv_c_rm.deallocate(False)
                v_c = ttnn.typecast(ttnn.to_layout(ttnn.reshape(ttnn.transpose(ttnn.reshape(v_sl, (1, C, 6, 192)), 1, 2), (1, 6, C * 3, 64)), ttnn.TILE_LAYOUT), ttnn.float32)
                return q_c, k_c, v_c
            t["parallel_conv_split"], (q_c, k_c, v_c) = sm(md, _pconv)

            def _l2_db():
                q_n = _l2_normalize_fp32(q_c, eps=1e-6, scale=gdp.q_scale)
                k_n = _l2_normalize_fp32(k_c, eps=1e-6, scale=1.0)
                decay_M = ttnn.slice(db, [0, 0, 0, 0], [1, 1, C, 6])
                g_m = ttnn.mul(gdp.neg_exp_A, ttnn.softplus(ttnn.add(ttnn.transpose(safe_reshape_tile(decay_M, (1, C, 6, 1)), 1, 2), gdp.dt_bias)))
                beta_M = ttnn.slice(db, [0, 0, 0, 32], [1, 1, C, 50])
                b_all = safe_reshape_tile(ttnn.transpose(safe_reshape_tile(ttnn.sigmoid(beta_M), (1, C, 6, 3)), 1, 2), (1, 6, C * 3, 1))
                return q_n, k_n, g_m, b_all
            t["l2_decay_beta"], (q_n, k_n, g_m, b_all) = sm(md, _l2_db)

            stril_tt, eye_tt, q_mask_tt, g_cum_mat_T, q_cum_mat_T, g_last_mat_T, g_last_1_T, m2_tt, moff_tts = _get_wy_constants(md, B=B, Nh=Nh, mesh_mapper=rep)

            def _prep_N():
                k_sub = ttnn.reshape(k_n, (6, nb, L, 128))
                v_sub = ttnn.reshape(v_c, (6, nb, L, 64))
                q_blk = ttnn.reshape(q_n, (6, nb, B, 128))
                g_blk_T = safe_reshape_tile(g_m, (6, nb, 1, B))
                beta_sub = safe_reshape_tile(b_all, (6, nb, L, 1))
                g_cum_T = ttnn.matmul(g_blk_T, g_cum_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
                q_g_T = ttnn.matmul(g_blk_T, q_cum_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
                g_last_L_T = ttnn.matmul(g_blk_T, g_last_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
                g_last_s = ttnn.matmul(g_blk_T, g_last_1_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
                g_cum_tt = ttnn.permute(g_cum_T, (0, 1, 3, 2))
                q_g_tt = ttnn.permute(q_g_T, (0, 1, 3, 2))
                g_last_L = ttnn.permute(g_last_L_T, (0, 1, 3, 2))
                g_exp_tt = ttnn.exp(g_cum_tt, fast_and_approximate_mode=False)
                q_exp_tt = ttnn.exp(q_g_tt, fast_and_approximate_mode=False)
                k_dec_sc_tt = ttnn.exp(ttnn.subtract(g_last_L, g_cum_tt), fast_and_approximate_mode=False)
                g_last_exp_tt = ttnn.exp(g_last_s, fast_and_approximate_mode=False)
                k_beta = ttnn.multiply(k_sub, beta_sub)
                v_beta = ttnn.multiply(v_sub, beta_sub)
                lmask = ttnn.multiply(ttnn.exp(ttnn.clamp(ttnn.subtract(g_cum_tt, g_cum_T), max=0.0), fast_and_approximate_mode=False), stril_tt)
                k_sub_T_bf = ttnn.permute(ttnn.typecast(k_sub, ttnn.bfloat16), (0, 1, 3, 2))
                N = ttnn.multiply(ttnn.matmul(ttnn.typecast(k_beta, ttnn.bfloat16), k_sub_T_bf, dtype=ttnn.float32, compute_kernel_config=wy_cfg), lmask)
                return k_sub, v_sub, q_blk, k_beta, v_beta, g_exp_tt, q_exp_tt, k_dec_sc_tt, g_last_exp_tt, q_g_tt, g_cum_T, k_sub_T_bf, N
            t["wy_prep_N"], prep = sm(md, _prep_N)
            k_sub, v_sub, q_blk, k_beta, v_beta, g_exp_tt, q_exp_tt, k_dec_sc_tt, g_last_exp_tt, q_g_tt, g_cum_T, k_sub_T_bf, N = prep

            def _tinv():
                T = ttnn.empty((6, nb, L, L), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md)
                run_wy_tinv_fused(N, T, H_local=6, nb=nb, L=L)
                return T
            t["wy_tinv_fused"], T = sm(md, _tinv)

            def _uw_intra():
                T_bf = ttnn.typecast(T, ttnn.bfloat16)
                U = ttnn.matmul(T_bf, ttnn.typecast(v_beta, ttnn.bfloat16), dtype=ttnn.float32, compute_kernel_config=wy_cfg)
                W = ttnn.matmul(T_bf, ttnn.typecast(ttnn.multiply(k_beta, g_exp_tt), ttnn.bfloat16), dtype=ttnn.float32, compute_kernel_config=wy_cfg)
                q_lm = ttnn.multiply(ttnn.exp(ttnn.clamp(ttnn.subtract(q_g_tt, g_cum_T), max=0.0), fast_and_approximate_mode=False), q_mask_tt)
                intra = ttnn.multiply(ttnn.matmul(ttnn.typecast(q_blk, ttnn.bfloat16), k_sub_T_bf, dtype=ttnn.float32, compute_kernel_config=wy_cfg), q_lm)
                q_decay = ttnn.multiply(q_blk, q_exp_tt)
                k_dec_t = ttnn.permute(ttnn.multiply(k_sub, k_dec_sc_tt), (0, 1, 3, 2))
                return U, W, intra, q_decay, k_dec_t
            t["wy_UW_intra"], (U, W, intra, q_decay, k_dec_t) = sm(md, _uw_intra)

            def _scan():
                O_out = ttnn.empty((6, nb, B, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md)
                S_out = ttnn.empty((1, 6, 128, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md)
                run_wy_scan_fused(U, W, q_decay, intra, k_dec_t, g_last_exp_tt, st.S, O_out, S_out, H_local=6, nb=nb, B=B, L=L)
                return O_out, S_out
            t["wy_scan_fused"], (O_out, S_out) = sm(md, _scan)

            t["gdp_total_measured"] = round(sum(t.values()), 3)
            out["gdp_C4096"] = {k: round(v, 3) for k, v in t.items()}
            # Free
            for x in [qkvg, db, q_c, k_c, v_c, q_n, k_n, g_m, b_all, N, T, U, W, intra, q_decay, k_dec_t, O_out, S_out, st.S, st.conv_packed]:
                x.deallocate(False)

        print("GDP C=4096 B=32 (ms/layer, x64 = 8K total):", flush=True)
        for k, v in out["gdp_C4096"].items():
            print(f"  {k:22s}: {v:7.3f} ms/L  ({v*64/1000.0:.3f}s @ 8K)", flush=True)
        Path("/home/ttuser/work/nemochonk/raw/p3_budget_4096.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
