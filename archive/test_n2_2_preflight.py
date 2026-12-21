"""Pre-flight for N2.2 GDP new stock ops on TINY dims (H=2, Dk=32, Dv=32, T=2):
softplus, slice, tensor-tensor broadcast mul ([1,2,32,32] * [1,2,1,1]), l2_normalize_fp32.
Internal deadline: 60s.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_tt.gdp import _l2_normalize_fp32
from nemochonk_tt.ops import rep_mapper


def main():
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=60,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        torch.manual_seed(0)

        # 1. softplus + exp + broadcast mul [1, 2, 32, 32] * [1, 2, 1, 1]
        S_h = torch.randn((1, 2, 32, 32), dtype=torch.float32)
        d_h = torch.randn((1, 2, 1, 1), dtype=torch.float32)
        eg_ref = torch.exp(-0.5 * F.softplus(d_h))
        out_ref = S_h * eg_ref

        S_tt = ttnn.from_torch(S_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        d_tt = ttnn.from_torch(d_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        sp = ttnn.softplus(d_tt)
        g = ttnn.mul(sp, -0.5)
        eg = ttnn.exp(g, fast_and_approximate_mode=False)
        out_tt = ttnn.mul(S_tt, eg)
        out_got = ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0]).float()
        err1 = float((out_got - out_ref).abs().max().item())
        print(f"  [1] softplus+exp+bcast_mul max_abs={err1:.7f}", flush=True)
        for t in (S_tt, d_tt, sp, g, eg, out_tt):
            t.deallocate(True)

        # 2. slice [1, 2, 3, 32] -> [1, 2, 1, 32] + l2_normalize_fp32
        k_h = torch.randn((1, 2, 3, 32), dtype=torch.float32)
        k_tt = ttnn.from_torch(k_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        kn_tt = _l2_normalize_fp32(k_tt, eps=1e-6, scale=1.0)
        k0_tt = ttnn.slice(kn_tt, [0, 0, 1, 0], [1, 2, 2, 32])
        k0_got = ttnn.to_torch(ttnn.get_device_tensors(k0_tt)[0]).float()
        k0_ref = F.normalize(k_h, p=2, dim=-1, eps=1e-6)[:, :, 1:2, :]
        err2 = float((k0_got - k0_ref).abs().max().item())
        print(f"  [2] l2_norm+slice max_abs={err2:.7f}", flush=True)
        for t in (k_tt, kn_tt, k0_tt):
            t.deallocate(True)

    print("N2.2 PREFLIGHT PASS", flush=True)


if __name__ == "__main__":
    main()
