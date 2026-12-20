#!/usr/bin/env python3
"""15-second 1-layer bisect: compare GDPLayerTT.forward_k2_k3_inplace on M=11/12 and M=43/44,
checking EVERY intermediate tensor to pinpoint the EXACT colliding op!
"""
import json, sys, torch, ttnn
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import WeightStore
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.gdp import GDPLayerTT, _l2_normalize_fp32
from nemochonk_tt.ops import exact_rmsnorm, make_compute_configs, rep_mapper

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
params = json.loads((MODEL_DIR / "params.json").read_text())
store = WeightStore(MODEL_DIR)

def dump_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

def run_gdp_traced(gdp, x_bf16, st, M, md):
    rep = rep_mapper(md)
    cfg = gdp.cfgs["hifi4_fp32"]
    bufs = {
        "q_c": ttnn.from_torch(torch.zeros((1, 6, M, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k_c": ttnn.from_torch(torch.zeros((1, 6, M * 3, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "v_c": ttnn.from_torch(torch.zeros((1, 6, M * 3, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k2_out": ttnn.from_torch(torch.zeros((1, 6, M, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
    }
    qkvg = ttnn.linear(x_bf16, gdp.wqkvg, dtype=ttnn.float32, compute_kernel_config=cfg)
    db = ttnn.linear(x_bf16, gdp.w_db, dtype=ttnn.float32, compute_kernel_config=cfg)
    gdp.get_k2_conv(M, save_snaps=False).run(qkvg, gdp.conv_w_k2, st.conv_packed, bufs["q_c"], bufs["k_c"], bufs["v_c"], None)
    q_c_t, k_c_t, v_c_t = bufs["q_c"], bufs["k_c"], bufs["v_c"]
    gate_M = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, M, 4608]); qkvg.deallocate(False)
    g_s_M = ttnn.silu(gate_M); gate_M.deallocate(False)
    q_n = _l2_normalize_fp32(q_c_t, eps=1e-6, scale=gdp.q_scale)
    k_n = _l2_normalize_fp32(k_c_t, eps=1e-6, scale=1.0)
    decay_M = ttnn.slice(db, [0, 0, 0, 0], [1, 1, M, gdp.H])
    d_m = ttnn.reshape(decay_M, (1, M, gdp.H, 1)); decay_M.deallocate(False)
    d_hm = ttnn.transpose(d_m, 1, 2); d_m.deallocate(False)
    dpb = ttnn.add(d_hm, gdp.dt_bias); d_hm.deallocate(False)
    sp = ttnn.softplus(dpb); dpb.deallocate(False)
    g_m = ttnn.mul(gdp.neg_exp_A, sp); sp.deallocate(False)
    beta_M = ttnn.slice(db, [0, 0, 0, 32], [1, 1, M, 32 + gdp.H * gdp.Nh]); db.deallocate(False)
    b_sig_M = ttnn.sigmoid(beta_M); beta_M.deallocate(False)
    b_m3 = ttnn.reshape(b_sig_M, (1, M, gdp.H, gdp.Nh)); b_sig_M.deallocate(False)
    b_hm3 = ttnn.transpose(b_m3, 1, 2); b_m3.deallocate(False)
    b_all_M = ttnn.reshape(b_hm3, (1, gdp.H, M * gdp.Nh, 1)); b_hm3.deallocate(False)
    exp_g_hm = ttnn.exp(g_m, fast_and_approximate_mode=False); g_m.deallocate(False)
    gdp.get_k2(M, save_snaps=False).run(q_n, k_n, v_c_t, exp_g_hm, b_all_M, st.S, bufs["k2_out"], None)
    o_mh = ttnn.transpose(bufs["k2_out"], 1, 2)
    o_cat = ttnn.reshape(o_mh, (1, 1, M, 384))
    gated_flat = ttnn.mul(o_cat, g_s_M)
    gated_h = ttnn.reshape(gated_flat, (1, M, 6, 64))
    gated_hm = ttnn.transpose(gated_h, 1, 2)
    n_hm = exact_rmsnorm(gated_hm, gdp.o_norm_w, gdp.norm_eps, out_dtype=ttnn.bfloat16)
    n_h = ttnn.transpose(n_hm, 1, 2)
    normed_all = ttnn.reshape(n_h, (1, 1, M, 384))
    snaps = {
        "q_c": dump_t(q_c_t)[:, :, :M, :],
        "k_c": dump_t(k_c_t)[:, :, :M * 3, :],
        "v_c": dump_t(v_c_t)[:, :, :M * 3, :],
        "q_n": dump_t(q_n)[:, :, :M, :],
        "k_n": dump_t(k_n)[:, :, :M * 3, :],
        "exp_g_hm": dump_t(exp_g_hm)[:, :, :M, :1],
        "b_all_M": dump_t(b_all_M)[:, :, :M * 3, :1],
        "k2_out": dump_t(bufs["k2_out"])[:, :, :M, :],
        "o_cat": dump_t(o_cat)[:, :, :M, :],
        "normed_all": dump_t(normed_all)[:, :, :M, :],
    }
    for t in [g_s_M, q_n, k_n, exp_g_hm, b_all_M, o_mh, o_cat, gated_flat, gated_h, gated_hm, n_hm, n_h, normed_all] + list(bufs.values()):
        t.deallocate(True)
    return snaps

torch.manual_seed(0)
x44_h = torch.randn(1, 1, 44, 3072, dtype=torch.bfloat16) * 0.2

with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=120.0) as sess:
    md = sess.mesh_device
    cfgs = make_compute_configs(md)
    gdp = GDPLayerTT(md, store, 0, params, cfgs)
    rep = rep_mapper(md)

    for m_a, m_b in [(11, 12), (43, 44)]:
        xa = ttnn.from_torch(x44_h[:, :, :m_a, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        xb = ttnn.from_torch(x44_h[:, :, :m_b, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        st1 = gdp.init_state(); sa1 = run_gdp_traced(gdp, xa, st1, m_a, md); st1.deallocate()
        st2 = gdp.init_state(); sb1 = run_gdp_traced(gdp, xb, st2, m_b, md); st2.deallocate()
        st3 = gdp.init_state(); sa2 = run_gdp_traced(gdp, xa, st3, m_a, md); st3.deallocate()
        for tag, s in [(f"{m_a}_1", sa1), (f"{m_b}_1", sb1), (f"{m_a}_2", sa2)]:
            qn_ref = torch.nn.functional.normalize(s["q_c"], p=2, dim=-1, eps=1e-6) * gdp.q_scale
            err = (s["q_n"] - qn_ref).abs()
            bad = (err.max(dim=-1).values > 1e-4).nonzero().tolist()
            print(f"  CHECK {tag}: max_err(q_n vs F.normalize(q_c))={err.max().item():.6e} bad_count={len(bad)} first={bad[:5]}", flush=True)
        print(f"=== PAIR ({m_a} -> {m_b}): DIFF({m_a}_before vs {m_a}_after) AND CAUSAL({m_b}[:{m_a}] vs {m_a}_before) ===", flush=True)
        for k in sa1:
            d_rep = (sa1[k] - sa2[k]).abs().max().item()
            b_sl = sb1[k][:, :, :m_a * 3, :] if k in ("k_c", "v_c", "k_n", "b_all_M") else sb1[k][:, :, :m_a, :]
            d_cau = (sa1[k] - b_sl).abs().max().item()
            print(f"  {k:12s}: rep_diff={d_rep:.6f} | causal_diff={d_cau:.6f}", flush=True)
