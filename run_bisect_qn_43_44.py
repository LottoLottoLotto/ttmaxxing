#!/usr/bin/env python3
"""10-second check: why did q_n differ by 0.069828 between M=43 and M=44 when q_c had diff 0.000000?"""
import json, sys, torch, torch.nn.functional as F, ttnn
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import WeightStore
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.gdp import GDPLayerTT, _l2_normalize_fp32
from nemochonk_tt.ops import make_compute_configs, rep_mapper

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
params = json.loads((MODEL_DIR / "params.json").read_text())
store = WeightStore(MODEL_DIR)

def dump_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

def run_one(gdp, x_bf16, M, md):
    rep = rep_mapper(md)
    cfg = gdp.cfgs["hifi4_fp32"]
    st = gdp.init_state()
    bufs = {
        "q_c": ttnn.from_torch(torch.zeros((1, 6, M, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k_c": ttnn.from_torch(torch.zeros((1, 6, M * 3, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "v_c": ttnn.from_torch(torch.zeros((1, 6, M * 3, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
    }
    qkvg = ttnn.linear(x_bf16, gdp.wqkvg, dtype=ttnn.float32, compute_kernel_config=cfg)
    gdp.get_k2_conv(M, save_snaps=False).run(qkvg, gdp.conv_w_k2, st.conv_packed, bufs["q_c"], bufs["k_c"], bufs["v_c"], None)
    qkvg.deallocate(False)
    q_c_t = bufs["q_c"]
    q_n = _l2_normalize_fp32(q_c_t, eps=1e-6, scale=gdp.q_scale)

    qc = dump_t(q_c_t)[:, :, :M, :]
    qn = dump_t(q_n)[:, :, :M, :]
    qn_ref = F.normalize(qc, p=2, dim=-1, eps=1e-6) * gdp.q_scale
    err = (qn - qn_ref).abs()
    print(f"M={M}: max_err(qn vs F.normalize(qc)) = {err.max().item():.6e}", flush=True)
    if err.max().item() > 1e-4:
        bad = (err.max(dim=-1).values > 1e-4).nonzero()
        print(f"  bad (b,h,pos) count={len(bad)}, first 10: {bad[:10].tolist()}", flush=True)
        b, h, p = bad[0].tolist()
        print(f"  sample (h={h}, p={p}): qc[:4]={qc[b,h,p,:4].tolist()} qn[:4]={qn[b,h,p,:4].tolist()} ref[:4]={qn_ref[b,h,p,:4].tolist()}", flush=True)
        print(f"  qc norm={qc[b,h,p].norm().item():.6f}, qn norm={qn[b,h,p].norm().item():.6f}, ref norm={qn_ref[b,h,p].norm().item():.6f}", flush=True)
    # Also check raw padded shape of q_c_t and q_n!
    print(f"  q_c_t shape={q_c_t.shape} padded={q_c_t.padded_shape} | q_n shape={q_n.shape} padded={q_n.padded_shape}", flush=True)
    q_n.deallocate(True)
    for t in bufs.values():
        t.deallocate(True)
    st.deallocate()
    return qc, qn

torch.manual_seed(0)
x44_h = torch.randn(1, 1, 44, 3072, dtype=torch.bfloat16) * 0.2

with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=120.0) as sess:
    md = sess.mesh_device
    cfgs = make_compute_configs(md)
    gdp = GDPLayerTT(md, store, 0, params, cfgs)
    rep = rep_mapper(md)
    for M in [43, 44, 43, 11, 12, 11]:
        x = ttnn.from_torch(x44_h[:, :, :M, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        run_one(gdp, x, M, md)
        x.deallocate(True)
