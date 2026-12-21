#!/usr/bin/env python3
"""10-second isolate: which single stock op inside DSA differs between M=1 and M=2 on cand?"""
from __future__ import annotations

import sys
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.ops import all_reduce_tp

def _r0(t, row):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1, t.shape[-1])[row].cpu()

def main() -> int:
    with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=120) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        g = torch.Generator().manual_seed(99)
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False,
        )

        # 1. Test ttnn.linear [1,1,1,1024] vs [1,1,2,1024] -> [1,1,M,3072]
        x2_c = torch.randn(1, 1, 2, 1024, generator=g, dtype=torch.bfloat16)
        w_c = torch.randn(1, 1, 1024, 3072, generator=g, dtype=torch.bfloat16) * 0.05
        x1 = ttnn.from_torch(x2_c[:, :, 1:2, :].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        x2 = ttnn.from_torch(x2_c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        w = ttnn.from_torch(w_c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        y1 = ttnn.linear(x1, w, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        y2 = ttnn.linear(x2, w, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        ttnn.synchronize_device(md)
        print(f"linear M2[1] vs M1[0]: {(_r0(y2, 1) - _r0(y1, 0)).abs().max().item():.8f}", flush=True)

        # 2. Test all_reduce_tp on y1 [1,1,1,3072] vs y2 [1,1,2,3072]
        ar1 = all_reduce_tp(y1, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False)
        ar2 = all_reduce_tp(y2, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False)
        ttnn.synchronize_device(md)
        print(f"all_reduce_tp FP32 M2[1] vs M1[0]: {(_r0(ar2, 1) - _r0(ar1, 0)).abs().max().item():.8f}", flush=True)

        # 3. Test ttnn.softmax [1,1,4,2048] vs [1,1,8,2048]
        s8_c = torch.randn(1, 1, 8, 2048, generator=g, dtype=torch.float32) * 3.0
        s8_c[:, :, :4, 56:] = -1e9
        s8_c[:, :, 4:, 57:] = -1e9
        s4 = ttnn.from_torch(s8_c[:, :, 4:, :].contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        s8 = ttnn.from_torch(s8_c, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        p4 = ttnn.softmax(s4, dim=-1)
        p8 = ttnn.softmax(s8, dim=-1)
        ttnn.synchronize_device(md)
        d_sm = (ttnn.to_torch(ttnn.get_device_tensors(p8)[0]).float()[0, 0, 4:8, :] - ttnn.to_torch(ttnn.get_device_tensors(p4)[0]).float()[0, 0, :4, :]).abs().max().item()
        print(f"softmax M2[4:8] vs M1[0:4]: {d_sm:.8f}", flush=True)

        # 4. Test matmul(pr, v2) [1,1,4,2048]@[1,1,2048,256] vs [1,1,8,2048]@[1,1,2048,256]
        v_c = torch.randn(1, 1, 2048, 256, generator=g, dtype=torch.bfloat16) * 0.2
        v_tt = ttnn.from_torch(v_c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        o4 = ttnn.matmul(p4, v_tt, dtype=ttnn.float32, compute_kernel_config=cfg)
        o8 = ttnn.matmul(p8, v_tt, dtype=ttnn.float32, compute_kernel_config=cfg)
        ttnn.synchronize_device(md)
        d_pv = (ttnn.to_torch(ttnn.get_device_tensors(o8)[0]).float()[0, 0, 4:8, :] - ttnn.to_torch(ttnn.get_device_tensors(o4)[0]).float()[0, 0, :4, :]).abs().max().item()
        print(f"matmul(pr,v) M2[4:8] vs M1[0:4]: {d_pv:.8f}", flush=True)

        # 5. Test matmul(q_4h, kt) [1,1,4,256]@[1,1,256,2048] vs [1,1,8,256]@[1,1,256,2048]
        q8_c = torch.randn(1, 1, 8, 256, generator=g, dtype=torch.float32) * 0.2
        kt_c = torch.randn(1, 1, 256, 2048, generator=g, dtype=torch.bfloat16) * 0.2
        q4 = ttnn.from_torch(q8_c[:, :, 4:, :].contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        q8 = ttnn.from_torch(q8_c, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        kt = ttnn.from_torch(kt_c, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        sc4 = ttnn.matmul(q4, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
        sc8 = ttnn.matmul(q8, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
        ttnn.synchronize_device(md)
        d_qk = (ttnn.to_torch(ttnn.get_device_tensors(sc8)[0]).float()[0, 0, 4:8, :] - ttnn.to_torch(ttnn.get_device_tensors(sc4)[0]).float()[0, 0, :4, :]).abs().max().item()
        print(f"matmul(q,kt) M2[4:8] vs M1[0:4]: {d_qk:.8f}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
