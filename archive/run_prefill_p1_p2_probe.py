#!/usr/bin/env python3
"""5-second synchronized DSA micro-probe at C=2048, pos1=2048/8192/32768 (no model load needed)."""
from __future__ import annotations

import math
import sys
import time

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession


def main():
    torch.set_num_threads(8)
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=120.0) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        C = 2048
        scale = 1.0 / math.sqrt(256.0)
        cfg_pf = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        sdpa_cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
        )
        sdpa_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=md.compute_with_storage_grid_size(),
            q_chunk_size=128, k_chunk_size=128, exp_approx_mode=False,
        )
        for pos1 in (2048, 8192, 32768):
            q4 = ttnn.from_torch(torch.randn(1, 4, C, 256, dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            k_all = ttnn.from_torch(torch.randn(1, 1, pos1, 256, dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            v_all = ttnn.from_torch(torch.randn(1, 1, pos1, 256, dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            ikT = ttnn.from_torch(torch.randn(1, 1, 64, pos1, dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            iq4 = ttnn.from_torch(torch.randn(1, 4, C, 64, dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            mask_tt = ttnn.from_torch(torch.zeros(1, 1, C, pos1, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) if pos1 > 2048 else None

            for _ in range(2):
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                sc = ttnn.matmul(iq4, ikT, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf)
                ttnn.synchronize_device(md)
                t_idx_mm = (time.perf_counter() - t0) * 1000.0
                sc.deallocate(True)

                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                if mask_tt is None:
                    o4 = ttnn.transformer.scaled_dot_product_attention(q4, k_all, v_all, is_causal=True, scale=scale, program_config=sdpa_pc, compute_kernel_config=sdpa_cfg)
                else:
                    o4 = ttnn.transformer.scaled_dot_product_attention(q4, k_all, v_all, attn_mask=mask_tt, is_causal=False, scale=scale, program_config=sdpa_pc, compute_kernel_config=sdpa_cfg)
                ttnn.synchronize_device(md)
                t_sdpa = (time.perf_counter() - t0) * 1000.0
                o4.deallocate(True)

            tot_sc = torch.randn(C, pos1, dtype=torch.float32)
            t0 = time.perf_counter()
            _ = torch.topk(tot_sc, k=2048, dim=-1, sorted=False)
            t_cpu8 = (time.perf_counter() - t0) * 1000.0

            print(f"[DSA SYNC C=2048 pos1={pos1:5d}] batched_idx_mm={t_idx_mm:.2f}ms sdpa={t_sdpa:.2f}ms cpu8_topk={t_cpu8:.2f}ms", flush=True)
            q4.deallocate(True); k_all.deallocate(True); v_all.deallocate(True); ikT.deallocate(True); iq4.deallocate(True)
            if mask_tt is not None:
                mask_tt.deallocate(True)


if __name__ == "__main__":
    main()
