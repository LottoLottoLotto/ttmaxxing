#!/usr/bin/env python3
"""10-second diagnostic: print exact values of q_c and sq at bad rows for M=12,
and test (A) synchronize_device after k2_conv, (B) clear_program_cache before sq!"""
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

def run_step(gdp, x_bf16, M, md, sync_before_sq=False, clear_cache_before_sq=False):
    rep = rep_mapper(md)
    cfg = gdp.cfgs["hifi4_fp32"]
    st = gdp.init_state()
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
    if sync_before_sq:
        ttnn.synchronize_device(md)
    if clear_cache_before_sq:
        md.clear_program_cache()
    sq = ttnn.mul(q_c_t, q_c_t)
    qc_r = dump_t(q_c_t)[:, :, :M, :]
    sq_d = dump_t(sq)[:, :, :M, :]
    err = (sq_d - qc_r * qc_r).abs()
    print(f"  M={M} sync={sync_before_sq} clear={clear_cache_before_sq}: sq_max_err={err.max().item():.6e}", flush=True)
    if err.max().item() > 1e-5:
        b, h, p, c = (err == err.max()).nonzero()[0].tolist()
        print(f"    worst (h={h}, p={p}, c={c}): qc={qc_r[b,h,p,c]:.6f}, qc^2={(qc_r[b,h,p,c]**2):.6f}, sq_d={sq_d[b,h,p,c]:.6f}", flush=True)
        print(f"    row (h={h}, p={p}) qc[:4]={qc_r[b,h,p,:4].tolist()} sq_d[:4]={sq_d[b,h,p,:4].tolist()}", flush=True)
    sq.deallocate(True)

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
    for t in [g_s_M, q_n, k_n, exp_g_hm, b_all_M, o_mh, o_cat, gated_flat, gated_h, gated_hm, n_hm] + list(bufs.values()):
        t.deallocate(True)
    st.deallocate()

torch.manual_seed(0)
x44_h = torch.randn(1, 1, 44, 3072, dtype=torch.bfloat16) * 0.2

with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=120.0) as sess:
    md = sess.mesh_device
    cfgs = make_compute_configs(md)
    gdp = GDPLayerTT(md, store, 0, params, cfgs)
    rep = rep_mapper(md)
    x11 = ttnn.from_torch(x44_h[:, :, :11, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    x12 = ttnn.from_torch(x44_h[:, :, :12, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    print("--- Case 1: baseline 11 -> 12 ---", flush=True)
    run_step(gdp, x11, 11, md)
    run_step(gdp, x12, 12, md)
    print("--- Case 2: 11 -> 12 with sync_before_sq=True ---", flush=True)
    run_step(gdp, x11, 11, md)
    run_step(gdp, x12, 12, md, sync_before_sq=True)
    print("--- Case 3: 11 -> 12 with clear_cache_before_sq=True ---", flush=True)
    run_step(gdp, x11, 11, md)
    run_step(gdp, x12, 12, md, clear_cache_before_sq=True)
