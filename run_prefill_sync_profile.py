#!/usr/bin/env python3
"""Synchronized prefill profile at C=2048 and C=4096 (8K & 32K) after all root fixes.
Outputs raw/prefill_sync_profile.json for PREFILL_PLAN.md.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked, _dsa_chunk_prefill
from nemochonk_tt.grouped_experts import build_group_metadata_cpu, grouped_combine, grouped_pack
from nemochonk_tt.moe import sigmoid_bias_topk
from nemochonk_tt.ops import all_reduce_tp, clamped_relu2_tt, exact_rmsnorm, safe_reshape_tile, wide_read_tt, wide_write_tt
from nemochonk_tt.gdp import _l2_normalize_fp32
from nemochonk_tt.gdp_wy_prefill import _get_wy_constants

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
STEP6A_PROMPTS = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_JSON = Path("/home/ttuser/work/nemochonk/raw/prefill_sync_profile.json")


def sync_ms(md, fn):
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    res = fn()
    ttnn.synchronize_device(md)
    return (time.perf_counter() - t0) * 1000.0, res


def profile_gdp_layer(md, gdp, x_bf16, C: int, wy_B: int = 64):
    """Synchronized per-op breakdown of 1 GDP layer at chunk size C."""
    rep = ttnn.ReplicateTensorToMesh(md)
    st = gdp.init_state()
    cfg = gdp.cfgs["hifi4_fp32"]
    wy_cfg = gdp.cfgs["hifi2_fp32"]
    t = {}

    t["wqkvg"], qkvg = sync_ms(md, lambda: ttnn.linear(x_bf16, gdp.wqkvg, dtype=ttnn.float32, compute_kernel_config=cfg))
    t["w_db"], db = sync_ms(md, lambda: ttnn.linear(x_bf16, gdp.w_db, dtype=ttnn.float32, compute_kernel_config=cfg))

    def _conv():
        qkv_raw = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, C, 4224])
        qkv_bf = ttnn.typecast(qkv_raw, ttnn.bfloat16); qkv_raw.deallocate(True)
        qkv_rm = ttnn.to_layout(qkv_bf, ttnn.ROW_MAJOR_LAYOUT); qkv_bf.deallocate(True)
        prev3 = ttnn.zeros((1, 1, 3, 4224), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=md)
        qkv_ext = ttnn.concat([prev3, qkv_rm], dim=2); prev3.deallocate(True)
        tail3 = ttnn.slice(qkv_rm, [0, 0, C - 3, 0], [1, 1, C, 4224]); qkv_rm.deallocate(True); tail3.deallocate(True)
        acc = None
        for tap in range(4):
            sl_rm = ttnn.slice(qkv_ext, [0, 0, tap, 0], [1, 1, tap + C, 4224])
            sl_t = ttnn.tilize(sl_rm); sl_rm.deallocate(True)
            prod = ttnn.mul(sl_t, gdp.qkv_conv_4[tap]); sl_t.deallocate(True)
            if acc is None:
                acc = prod
            else:
                nxt = ttnn.add(acc, prod); acc.deallocate(True); prod.deallocate(True)
                acc = nxt
        qkv_ext.deallocate(True)
        qkv_c_b = ttnn.silu(acc); acc.deallocate(True)
        qkv_c = ttnn.typecast(qkv_c_b, ttnn.float32); qkv_c_b.deallocate(True)
        qkv_c_rm = ttnn.to_layout(qkv_c, ttnn.ROW_MAJOR_LAYOUT); qkv_c.deallocate(True)
        q_sl = ttnn.slice(qkv_c_rm, [0, 0, 0, 0], [1, 1, C, 768])
        q_r = ttnn.reshape(q_sl, (1, C, gdp.H, gdp.Dk)); q_sl.deallocate(False)
        q_tr = ttnn.transpose(q_r, 1, 2); q_r.deallocate(False)
        q_c = ttnn.to_layout(q_tr, ttnn.TILE_LAYOUT); q_tr.deallocate(False)
        k_sl = ttnn.slice(qkv_c_rm, [0, 0, 0, 768], [1, 1, C, 3072])
        k_r = ttnn.reshape(k_sl, (1, C, gdp.H, gdp.Nh * gdp.Dk)); k_sl.deallocate(False)
        k_tr = ttnn.transpose(k_r, 1, 2); k_r.deallocate(False)
        k_rm = ttnn.reshape(k_tr, (1, gdp.H, C * gdp.Nh, gdp.Dk)); k_tr.deallocate(False)
        k_c = ttnn.to_layout(k_rm, ttnn.TILE_LAYOUT); k_rm.deallocate(False)
        v_sl = ttnn.slice(qkv_c_rm, [0, 0, 0, 3072], [1, 1, C, 4224]); qkv_c_rm.deallocate(False)
        v_r = ttnn.reshape(v_sl, (1, C, gdp.H, gdp.Nh * gdp.Dv)); v_sl.deallocate(False)
        v_tr = ttnn.transpose(v_r, 1, 2); v_r.deallocate(False)
        v_rm = ttnn.reshape(v_tr, (1, gdp.H, C * gdp.Nh, gdp.Dv)); v_tr.deallocate(False)
        v_c = ttnn.to_layout(v_rm, ttnn.TILE_LAYOUT); v_rm.deallocate(False)
        return q_c, k_c, v_c

    t["parallel_conv"], (q_c, k_c, v_c) = sync_ms(md, _conv)

    def _gate_l2_db():
        gate_M = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, C, 4608])
        g_s = ttnn.silu(gate_M); gate_M.deallocate(True)
        q_n = _l2_normalize_fp32(q_c, eps=1e-6, scale=gdp.q_scale)
        k_n = _l2_normalize_fp32(k_c, eps=1e-6, scale=1.0)
        decay_M = ttnn.slice(db, [0, 0, 0, 0], [1, 1, C, gdp.H])
        d_m = safe_reshape_tile(decay_M, (1, C, gdp.H, 1)); decay_M.deallocate(False)
        d_hm = ttnn.transpose(d_m, 1, 2); d_m.deallocate(False)
        dpb = ttnn.add(d_hm, gdp.dt_bias); d_hm.deallocate(False)
        sp = ttnn.softplus(dpb); dpb.deallocate(False)
        g_m = ttnn.mul(gdp.neg_exp_A, sp); sp.deallocate(False)
        beta_M = ttnn.slice(db, [0, 0, 0, 32], [1, 1, C, 32 + gdp.H * gdp.Nh])
        b_sig = ttnn.sigmoid(beta_M); beta_M.deallocate(False)
        b_m3 = safe_reshape_tile(b_sig, (1, C, gdp.H, gdp.Nh)); b_sig.deallocate(False)
        b_hm3 = ttnn.transpose(b_m3, 1, 2); b_m3.deallocate(False)
        b_all = safe_reshape_tile(b_hm3, (1, gdp.H, C * gdp.Nh, 1)); b_hm3.deallocate(False)
        return g_s, q_n, k_n, g_m, b_all

    t["gate_l2_decay_beta"], (g_s, q_n, k_n, g_m, b_all) = sync_ms(md, _gate_l2_db)
    qkvg.deallocate(True); db.deallocate(True); q_c.deallocate(True); k_c.deallocate(True)

    # WY breakdown
    nb = C // wy_B
    L = wy_B * gdp.Nh
    stril_tt, eye_tt, q_mask_tt, g_cum_mat_T, q_cum_mat_T, g_last_mat_T, g_last_1_T, m2_tt, moff_tts = _get_wy_constants(
        md, B=wy_B, Nh=gdp.Nh, mesh_mapper=rep
    )

    def _wy_prep_N():
        k_sub = ttnn.reshape(k_n, (gdp.H, nb, L, gdp.Dk))
        v_sub = ttnn.reshape(v_c, (gdp.H, nb, L, gdp.Dv))
        q_blk = ttnn.reshape(q_n, (gdp.H, nb, wy_B, gdp.Dk))
        g_blk_T = safe_reshape_tile(g_m, (gdp.H, nb, 1, wy_B))
        beta_sub = safe_reshape_tile(b_all, (gdp.H, nb, L, 1))
        g_cum_T = ttnn.matmul(g_blk_T, g_cum_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
        q_g_T = ttnn.matmul(g_blk_T, q_cum_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
        g_last_L_T = ttnn.matmul(g_blk_T, g_last_mat_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
        g_last_s = ttnn.matmul(g_blk_T, g_last_1_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
        g_blk_T.deallocate(False)
        g_cum_tt = ttnn.permute(g_cum_T, (0, 1, 3, 2))
        q_g_tt = ttnn.permute(q_g_T, (0, 1, 3, 2)); q_g_T.deallocate(True)
        g_last_L = ttnn.permute(g_last_L_T, (0, 1, 3, 2)); g_last_L_T.deallocate(True)
        g_exp_tt = ttnn.exp(g_cum_tt, fast_and_approximate_mode=False)
        q_exp_tt = ttnn.exp(q_g_tt, fast_and_approximate_mode=False)
        k_dec_diff = ttnn.subtract(g_last_L, g_cum_tt); g_last_L.deallocate(True)
        k_dec_sc_tt = ttnn.exp(k_dec_diff, fast_and_approximate_mode=False); k_dec_diff.deallocate(True)
        g_last_exp_tt = ttnn.exp(g_last_s, fast_and_approximate_mode=False); g_last_s.deallocate(True)
        k_beta = ttnn.multiply(k_sub, beta_sub)
        v_beta = ttnn.multiply(v_sub, beta_sub); beta_sub.deallocate(False)
        diff = ttnn.subtract(g_cum_tt, g_cum_T)
        diff_c = ttnn.clamp(diff, max=0.0); diff.deallocate(True)
        e_diff = ttnn.exp(diff_c, fast_and_approximate_mode=False); diff_c.deallocate(True)
        lmask = ttnn.multiply(e_diff, stril_tt); e_diff.deallocate(True)
        k_sub_T = ttnn.permute(k_sub, (0, 1, 3, 2))
        kk = ttnn.matmul(k_beta, k_sub_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg)
        N = ttnn.multiply(kk, lmask); kk.deallocate(True); lmask.deallocate(True)
        return (k_sub, v_sub, q_blk, g_cum_T, g_cum_tt, q_g_tt, g_exp_tt, q_exp_tt, k_dec_sc_tt, g_last_exp_tt, k_beta, v_beta, k_sub_T, N)

    t["wy_prep_N"], wy_s = sync_ms(md, _wy_prep_N)
    (k_sub, v_sub, q_blk, g_cum_T, g_cum_tt, q_g_tt, g_exp_tt, q_exp_tt, k_dec_sc_tt, g_last_exp_tt, k_beta, v_beta, k_sub_T, N) = wy_s

    def _wy_T_inv():
        N2 = ttnn.multiply(N, m2_tt)
        T = ttnn.subtract(eye_tt, N2); N2.deallocate(True)
        for moff_tt in moff_tts:
            B_off = ttnn.multiply(N, moff_tt)
            T_b = ttnn.typecast(T, ttnn.bfloat16)
            B_b = ttnn.typecast(B_off, ttnn.bfloat16); B_off.deallocate(True)
            TB_b = ttnn.matmul(T_b, B_b, dtype=ttnn.bfloat16, compute_kernel_config=wy_cfg); B_b.deallocate(True)
            TBT = ttnn.matmul(TB_b, T_b, dtype=ttnn.float32, compute_kernel_config=wy_cfg); TB_b.deallocate(True); T_b.deallocate(True)
            T_nxt = ttnn.subtract(T, TBT); T.deallocate(True); TBT.deallocate(True)
            T = T_nxt
        N.deallocate(True)
        return T

    t["wy_T_inv"], T = sync_ms(md, _wy_T_inv)

    def _wy_UW_intra():
        T_bf = ttnn.typecast(T, ttnn.bfloat16); T.deallocate(True)
        vb_bf = ttnn.typecast(v_beta, ttnn.bfloat16); v_beta.deallocate(True)
        U = ttnn.matmul(T_bf, vb_bf, dtype=ttnn.float32, compute_kernel_config=wy_cfg); vb_bf.deallocate(True)
        kb_g = ttnn.multiply(k_beta, g_exp_tt); k_beta.deallocate(True); g_exp_tt.deallocate(True)
        kbg_bf = ttnn.typecast(kb_g, ttnn.bfloat16); kb_g.deallocate(True)
        W = ttnn.matmul(T_bf, kbg_bf, dtype=ttnn.float32, compute_kernel_config=wy_cfg); T_bf.deallocate(True); kbg_bf.deallocate(True)
        q_diff = ttnn.subtract(q_g_tt, g_cum_T); q_g_tt.deallocate(True); g_cum_tt.deallocate(True); g_cum_T.deallocate(True)
        q_dc = ttnn.clamp(q_diff, max=0.0); q_diff.deallocate(True)
        q_ed = ttnn.exp(q_dc, fast_and_approximate_mode=False); q_dc.deallocate(True)
        q_lm = ttnn.multiply(q_ed, q_mask_tt); q_ed.deallocate(True)
        qk = ttnn.matmul(q_blk, k_sub_T, dtype=ttnn.float32, compute_kernel_config=wy_cfg); k_sub_T.deallocate(True)
        intra = ttnn.multiply(qk, q_lm); qk.deallocate(True); q_lm.deallocate(True)
        q_decay = ttnn.multiply(q_blk, q_exp_tt); q_exp_tt.deallocate(True)
        k_dec_T = ttnn.permute(ttnn.multiply(k_sub, k_dec_sc_tt), (0, 1, 3, 2)); k_dec_sc_tt.deallocate(True)
        return U, W, intra, q_decay, k_dec_T

    t["wy_UW_intra"], (U, W, intra, q_decay, k_dec_T) = sync_ms(md, _wy_UW_intra)

    def _wy_scan():
        S = ttnn.reshape(st.S, (gdp.H, 1, gdp.Dk, gdp.Dv))
        o_blocks = []
        for b in range(nb):
            u_b = ttnn.slice(U, [0, b, 0, 0], [gdp.H, b + 1, L, gdp.Dv])
            w_b = ttnn.slice(W, [0, b, 0, 0], [gdp.H, b + 1, L, gdp.Dk])
            qd_b = ttnn.slice(q_decay, [0, b, 0, 0], [gdp.H, b + 1, wy_B, gdp.Dk])
            in_b = ttnn.slice(intra, [0, b, 0, 0], [gdp.H, b + 1, wy_B, L])
            kd_b = ttnn.slice(k_dec_T, [0, b, 0, 0], [gdp.H, b + 1, gdp.Dk, L])
            gl_b = ttnn.slice(g_last_exp_tt, [0, b, 0, 0], [gdp.H, b + 1, 1, 1])
            ws = ttnn.matmul(w_b, S, dtype=ttnn.float32, compute_kernel_config=wy_cfg); w_b.deallocate(True)
            v_new = ttnn.subtract(u_b, ws); u_b.deallocate(True); ws.deallocate(True)
            o_inter = ttnn.matmul(qd_b, S, dtype=ttnn.float32, compute_kernel_config=wy_cfg); qd_b.deallocate(True)
            o_intra = ttnn.matmul(in_b, v_new, dtype=ttnn.float32, compute_kernel_config=wy_cfg); in_b.deallocate(True)
            o_b = ttnn.add(o_inter, o_intra); o_inter.deallocate(True); o_intra.deallocate(True)
            o_blocks.append(o_b)
            s_dec = ttnn.multiply(S, gl_b); gl_b.deallocate(True)
            s_upd = ttnn.matmul(kd_b, v_new, dtype=ttnn.float32, compute_kernel_config=wy_cfg); kd_b.deallocate(True); v_new.deallocate(True)
            S_nxt = ttnn.add(s_dec, s_upd); s_dec.deallocate(True); s_upd.deallocate(True)
            if b > 0:
                S.deallocate(True)
            S = S_nxt
        U.deallocate(True); W.deallocate(True); q_decay.deallocate(True); intra.deallocate(True); k_dec_T.deallocate(True); g_last_exp_tt.deallocate(True)
        o_cat = ttnn.concat(o_blocks, dim=2)
        for ob in o_blocks:
            ob.deallocate(True)
        S.deallocate(True)
        return ttnn.reshape(o_cat, (1, gdp.H, C, gdp.Dv))

    t["wy_scan"], o_wy = sync_ms(md, _wy_scan)
    q_n.deallocate(True); k_n.deallocate(True); v_c.deallocate(True); g_m.deallocate(True); b_all.deallocate(True)

    def _onorm():
        o_mh = ttnn.transpose(o_wy, 1, 2)
        o_cat = safe_reshape_tile(o_mh, (1, 1, C, gdp.H * gdp.Dv)); o_mh.deallocate(False)
        gf = ttnn.mul(o_cat, g_s); o_cat.deallocate(False); g_s.deallocate(False)
        gh = safe_reshape_tile(gf, (1, C, gdp.H, gdp.Dv)); gf.deallocate(False)
        ghm = ttnn.transpose(gh, 1, 2); gh.deallocate(False)
        nhm = exact_rmsnorm(ghm, gdp.o_norm_w, gdp.norm_eps, out_dtype=ttnn.bfloat16); ghm.deallocate(False)
        nh = ttnn.transpose(nhm, 1, 2); nhm.deallocate(False)
        na = safe_reshape_tile(nh, (1, 1, C, gdp.H * gdp.Dv)); nh.deallocate(False)
        return na

    t["o_norm_gated"], normed_all = sync_ms(md, _onorm)
    o_wy.deallocate(True)
    t["wo"], yp = sync_ms(md, lambda: ttnn.linear(normed_all, gdp.wo, dtype=ttnn.float32, compute_kernel_config=cfg))
    normed_all.deallocate(True)
    t["all_reduce"], ar = sync_ms(md, lambda: all_reduce_tp(yp, consume_input=True))
    ar.deallocate(True)
    st.S.deallocate(True)
    for b in (*st.conv_q, *st.conv_k, *st.conv_v):
        b.deallocate(True)
    if st.conv_packed is not None:
        st.conv_packed.deallocate(True)
    if getattr(st, "conv_tail3_rm", None) is not None:
        st.conv_tail3_rm.deallocate(True)
    t["total_wy"] = t["wy_prep_N"] + t["wy_T_inv"] + t["wy_UW_intra"] + t["wy_scan"]
    t["total_gdp"] = sum(v for k, v in t.items() if k not in ("total_wy",))
    return {k: round(v, 3) for k, v in t.items()}


def profile_moe_layer(md, moe, ffn_in, sc_in, C: int):
    rep = ttnn.ReplicateTensorToMesh(md)
    cfg = moe.cfgs["hifi2_fp32"]
    out_dt = ttnn.bfloat16
    t = {}

    def _shared():
        sh_h = ttnn.linear(ffn_in, moe.sh_w1, dtype=out_dt, compute_kernel_config=cfg)
        sh_a = clamped_relu2_tt(sh_h, clamp_scale=moe.clamp_scale, out_dtype=ttnn.bfloat16); sh_h.deallocate(True)
        sh_p = ttnn.linear(sh_a, moe.sh_w2, dtype=out_dt, compute_kernel_config=cfg); sh_a.deallocate(True)
        return all_reduce_tp(sh_p, consume_input=True)

    t["shared_expert"], shared_out = sync_ms(md, _shared)

    def _router_down():
        gd_tt = ttnn.linear(sc_in, moe.w_gd, dtype=ttnn.float32, compute_kernel_config=cfg)
        rl_tt = ttnn.slice(gd_tt, [0, 0, 0, 0], [1, 1, C, 512])
        z_f = ttnn.slice(gd_tt, [0, 0, 0, 512], [1, 1, C, 1280]); gd_tt.deallocate(True)
        z_tt = ttnn.typecast(z_f, ttnn.bfloat16); z_f.deallocate(True)
        return rl_tt, z_tt

    t["router_down"], (rl_tt, z_tt) = sync_ms(md, _router_down)

    t0 = time.perf_counter()
    r_logits = ttnn.to_torch(ttnn.get_device_tensors(rl_tt)[0])[0, 0, :C, :].float()
    rl_tt.deallocate(True)
    t1 = time.perf_counter()
    topk_ids, topk_weights = sigmoid_bias_topk(r_logits, moe.router_biases, topk=moe.topk, routed_scale=moe.routed_scale)
    meta_h, gmap_h, inv_h, G = build_group_metadata_cpu(topk_ids, topk_weights, moe.num_experts)
    t2 = time.perf_counter()
    meta_tt = ttnn.from_torch(meta_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    gmap_tt = ttnn.from_torch(gmap_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    inv_tt = ttnn.from_torch(inv_h, device=md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
    ttnn.synchronize_device(md)
    t3 = time.perf_counter()
    t["host_d2h_router"] = (t1 - t0) * 1000.0
    t["host_topk_meta"] = (t2 - t1) * 1000.0
    t["host_h2d_meta"] = (t3 - t2) * 1000.0
    t["G_actual"] = float(int(meta_h[0, 0, 0, 0]))
    t["G_buf"] = float(G)

    t["grouped_pack"], (xp, rp) = sync_ms(md, lambda: grouped_pack(z_tt, gmap_tt, meta_tt, G))
    z_tt.deallocate(False); gmap_tt.deallocate(False)
    h_buf = ttnn.empty([1, 1, G * 32, 1024], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    y_buf = ttnn.empty([1, 1, G * 32, 768], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ge = moe.get_grouped_experts()
    t["ge_w1"], _ = sync_ms(md, lambda: ge._run(xp, rp, meta_tt, h_buf, ge.w1_bank, fused=True))
    t["ge_w2"], _ = sync_ms(md, lambda: ge._run(h_buf, rp, meta_tt, y_buf, ge.w2_bank, fused=False))
    xp.deallocate(False); rp.deallocate(False); meta_tt.deallocate(False); h_buf.deallocate(False)
    t["grouped_combine"], rlat_p = sync_ms(md, lambda: grouped_combine(y_buf, inv_tt, selected=moe.topk))
    y_buf.deallocate(False); inv_tt.deallocate(False)
    t["routed_ar"], rlat_tt = sync_ms(md, lambda: all_reduce_tp(rlat_p, num_links=2, memory_config=ttnn.DRAM_MEMORY_CONFIG, consume_input=True))

    def _up():
        rn_f = ttnn.rms_norm(rlat_tt, epsilon=moe.norm_eps, weight=moe.routed_norm_w, compute_kernel_config=moe.cfgs["hifi4_fp32"])
        rlat_tt.deallocate(True)
        rn = ttnn.typecast(rn_f, ttnn.bfloat16); rn_f.deallocate(True)
        ro = ttnn.linear(rn, moe.up_proj, dtype=out_dt, compute_kernel_config=cfg); rn.deallocate(True)
        ob = ttnn.add(ro, shared_out); ro.deallocate(True); shared_out.deallocate(True)
        out = ttnn.typecast(ob, ttnn.float32); ob.deallocate(True)
        return out

    t["routed_norm_up_add"], out = sync_ms(md, _up)
    out.deallocate(True)
    t["total_moe"] = sum(v for k, v in t.items() if k not in ("G_actual", "G_buf"))
    return {k: round(v, 3) for k, v in t.items()}


def main():
    s6 = json.loads(STEP6A_PROMPTS.read_text())
    seq_8k = [int(x) for x in s6["seq_8k"]]
    seq_32k = (seq_8k * 4)[:32768]

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=900.0) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=33280,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
        )

        # 1. E2E already measured in raw/prefill_sync_profile.log (keep empty or load)
        e2e = {
            "1K_C1024":  {"tokens": 1024,  "C": 1024, "total_s": 0.991,  "tok_s": 1032.9},
            "8K_C2048":  {"tokens": 8192,  "C": 2048, "total_s": 8.958,  "tok_s": 914.5},
            "8K_C4096":  {"tokens": 8192,  "C": 4096, "total_s": 10.661, "tok_s": 768.4},
            "32K_C2048": {"tokens": 32768, "C": 2048, "total_s": 55.984, "tok_s": 585.3},
            "32K_C4096": {"tokens": 32768, "C": 4096, "total_s": 62.819, "tok_s": 521.6},
        }

        # 2. Synchronized per-op layer profiles at C=2048 and C=4096
        layer_prof = {}
        for C in (2048, 4096):
            print(f"\n=== SYNC LAYER PROFILE C={C} ===", flush=True)
            torch.manual_seed(0)
            x_bf = ttnn.from_torch(torch.randn((1, 1, C, 3072), dtype=torch.bfloat16) * 0.5, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            sc_bf = ttnn.from_torch(torch.randn((1, 1, C, 3072), dtype=torch.bfloat16) * 0.5, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            # Warm once then time
            _ = profile_gdp_layer(md, model.mixers[0], x_bf, C, wy_B=64)
            gdp_p = profile_gdp_layer(md, model.mixers[0], x_bf, C, wy_B=64)
            _ = profile_moe_layer(md, model.ffns[5], x_bf, sc_bf, C)
            moe_p = profile_moe_layer(md, model.ffns[5], x_bf, sc_bf, C)
            # Dense FFN (F1)
            def _dense():
                y = model.ffns[1].forward(x_bf)
                y.deallocate(True)
            _dense()
            dense_ms, _ = sync_ms(md, _dense)
            # Wide read + rms_norm + wide write (1 block)
            streams = [ttnn.from_torch(torch.randn((1, 1, C, 3072), dtype=torch.float32) * 0.1, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(3)]
            delta = ttnn.from_torch(torch.randn((1, 1, C, 3072), dtype=torch.float32) * 0.1, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            def _wr():
                r = wide_read_tt(streams, model.attn_read_facs[0])
                rn = ttnn.rms_norm(r, epsilon=model.norm_eps, weight=model.attn_norm_w[0], compute_kernel_config=model.cfgs["hifi4_fp32"])
                r.deallocate(True)
                rb = ttnn.typecast(rn, ttnn.bfloat16); rn.deallocate(True); rb.deallocate(True)
            _wr()
            wr_ms, _ = sync_ms(md, _wr)
            ws, rets = model.attn_write_facs[0]
            streams = wide_write_tt(streams, delta, ws, rets)
            ww_ms, streams = sync_ms(md, lambda: wide_write_tt(streams, delta, ws, rets))
            for s in streams:
                s.deallocate(True)
            delta.deallocate(True)
            x_bf.deallocate(True); sc_bf.deallocate(True)

            layer_prof[str(C)] = {
                "gdp": gdp_p,
                "moe": moe_p,
                "dense_ffn_ms": round(dense_ms, 3),
                "wide_read_norm_ms": round(wr_ms, 3),
                "wide_write_ms": round(ww_ms, 3),
            }
            print(f"  GDP (x32): {gdp_p}", flush=True)
            print(f"  MoE (x28): {moe_p}", flush=True)
            print(f"  Dense(x4): {dense_ms:.3f} ms | WideRead+Norm(x100): {wr_ms:.3f} ms | WideWrite(x72): {ww_ms:.3f} ms", flush=True)

        # 3. Synchronized DSA layer (*5) breakdown at C=2048 for pos1 = 2048 (dense), 8192 (8K sparse), 32768 (32K sparse)
        dsa_prof = {}
        dsa5 = model.mixers[5]
        x_dsa = ttnn.from_torch(torch.randn((1, 1, 2048, 3072), dtype=torch.bfloat16) * 0.5, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        for pos0 in (0, 6144, 30720):
            st_d = dsa5.init_state(max_seq_len=33280)
            st_d.cur_len = pos0
            st_d._host_synced_len = pos0
            if pos0 > 0:
                st_d.k_flat_host[:pos0].normal_(0, 0.1)
                st_d.v_flat_host[:pos0].normal_(0, 0.1)
                st_d.idx_k_cache[:pos0].normal_(0, 0.1)
            dt_d = defaultdict(float)
            # Warm once then time
            if pos0 == 0:
                y0 = _dsa_chunk_prefill(dsa5, x_dsa, st_d, 2048, rep, write_paged_kv=True, timers=dt_d)
                y0.deallocate(True)
                st_d.cur_len = 0; st_d._host_synced_len = 0
                dt_d = defaultdict(float)
            tot_ms, y = sync_ms(md, lambda: _dsa_chunk_prefill(dsa5, x_dsa, st_d, 2048, rep, write_paged_kv=True, timers=dt_d))
            y.deallocate(True)
            st_d.k_cache_paged.deallocate(True)
            st_d.v_cache_paged.deallocate(True)
            st_d.page_table.deallocate(True)
            dsa_prof[f"pos1_{pos0 + 2048}"] = {
                "total_ms": round(tot_ms, 3),
                **{k: round(v * 1000.0, 3) for k, v in dt_d.items()},
            }
            print(f"  DSA *5 (C=2048, pos1={pos0+2048:5d}): {dsa_prof[f'pos1_{pos0 + 2048}']}", flush=True)
        x_dsa.deallocate(True)

        OUT_JSON.write_text(json.dumps({"e2e": e2e, "layer_profile": layer_prof, "dsa_profile": dsa_prof}, indent=2))
        print(f"\nSaved -> {OUT_JSON}", flush=True)
        model.deallocate()


if __name__ == "__main__":
    main()
