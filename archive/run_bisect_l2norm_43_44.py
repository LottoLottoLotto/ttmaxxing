#!/usr/bin/env python3
"""10-second bisect of _l2_normalize_fp32 on M=11, 12, 43, 44 vs PyTorch FP32!"""
import sys, torch, torch.nn.functional as F, ttnn
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.ops import rep_mapper

def dump_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

def test_l2(md, x_h, M, scale=128.0 ** -0.5, eps=1e-6):
    rep = rep_mapper(md)
    x = ttnn.from_torch(x_h[:, :, :M, :].contiguous(), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    sq = ttnn.mul(x, x)
    s = ttnn.sum(sq, dim=-1, keepdim=True)
    n = ttnn.sqrt(s)
    n_c = ttnn.maximum(n, eps)
    inv_n = ttnn.reciprocal(n_c)
    inv_n_s = ttnn.mul(inv_n, scale)
    out = ttnn.mul(x, inv_n_s)

    # PyTorch ref
    xr = x_h[:, :, :M, :].float()
    sq_r = xr * xr
    s_r = sq_r.sum(dim=-1, keepdim=True)
    n_r = torch.sqrt(s_r)
    nc_r = torch.clamp(n_r, min=eps)
    inv_r = 1.0 / nc_r
    invs_r = inv_r * scale
    out_r = xr * invs_r

    diffs = {
        "sq": (dump_t(sq)[:, :, :M, :] - sq_r).abs().max().item(),
        "s": (dump_t(s)[:, :, :M, :1] - s_r).abs().max().item(),
        "n": (dump_t(n)[:, :, :M, :1] - n_r).abs().max().item(),
        "n_c": (dump_t(n_c)[:, :, :M, :1] - nc_r).abs().max().item(),
        "inv_n": (dump_t(inv_n)[:, :, :M, :1] - inv_r).abs().max().item(),
        "inv_n_s": (dump_t(inv_n_s)[:, :, :M, :1] - invs_r).abs().max().item(),
        "out": (dump_t(out)[:, :, :M, :] - out_r).abs().max().item(),
    }
    # Check which positions/heads differ if out > 1e-4
    out_d = (dump_t(out)[:, :, :M, :] - out_r).abs()
    bad_rows = (out_d.max(dim=-1).values > 1e-4).nonzero().tolist() if out_d.max().item() > 1e-4 else []
    for t in (x, sq, s, n, n_c, inv_n, inv_n_s, out):
        t.deallocate(True)
    return diffs, bad_rows

torch.manual_seed(0)
x_h = torch.randn(1, 6, 80, 128, dtype=torch.float32)

with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=90.0) as sess:
    md = sess.mesh_device
    for M in [11, 12, 11, 43, 44, 43, 44, 75, 76, 75]:
        diffs, bad = test_l2(md, x_h, M)
        print(f"M={M:2d}: " + " ".join(f"{k}={v:.2e}" for k, v in diffs.items()) + (f" bad_rows[:8]={bad[:8]} (total={len(bad)})" if bad else ""), flush=True)
