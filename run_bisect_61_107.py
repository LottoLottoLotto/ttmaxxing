#!/usr/bin/env python3
"""12-second bisect: check if L=61 (after 62) and L=107 (after 108 or 191..2048) collide inside GDPLayerTT Layer 0!"""
import json, sys, torch, ttnn
from pathlib import Path
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import WeightStore
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.gdp import GDPLayerTT
from nemochonk_tt.ops import make_compute_configs, rep_mapper

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
params = json.loads((MODEL_DIR / "params.json").read_text())
store = WeightStore(MODEL_DIR)

def dump_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

def run_gdp(gdp, x_h, M, md):
    rep = rep_mapper(md)
    x = ttnn.from_torch(x_h[:, :, :M, :].contiguous(), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    st = gdp.init_state()
    bufs = {
        "q_c": ttnn.from_torch(torch.zeros((1, 6, M, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k_c": ttnn.from_torch(torch.zeros((1, 6, M * 3, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "v_c": ttnn.from_torch(torch.zeros((1, 6, M * 3, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        "k2_out": ttnn.from_torch(torch.zeros((1, 6, M, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
    }
    y = gdp.forward_k2_k3_inplace(x, st, M, bufs, save_snaps=False)
    out = dump_t(y)[:, :, :M, :].clone()
    y.deallocate(True); x.deallocate(True)
    for t in bufs.values():
        t.deallocate(True)
    st.deallocate()
    return out

torch.manual_seed(0)
x_h = torch.randn(1, 1, 260, 3072, dtype=torch.bfloat16) * 0.2

with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=120.0) as sess:
    md = sess.mesh_device
    cfgs = make_compute_configs(md)
    gdp = GDPLayerTT(md, store, 0, params, cfgs)

    y61_a = run_gdp(gdp, x_h, 61, md)
    y107_a = run_gdp(gdp, x_h, 107, md)
    # Run potential polluters (including 60 and 106!)
    for m_pol in [20, 60, 62, 106, 108]:
        _ = run_gdp(gdp, x_h, m_pol, md)
    y61_b = run_gdp(gdp, x_h, 61, md)
    y107_b = run_gdp(gdp, x_h, 107, md)
    print(f"GDP L0 M=61  before vs after: max_abs={(y61_a - y61_b).abs().max().item():.6e}", flush=True)
    print(f"GDP L0 M=107 before vs after: max_abs={(y107_a - y107_b).abs().max().item():.6e}", flush=True)
