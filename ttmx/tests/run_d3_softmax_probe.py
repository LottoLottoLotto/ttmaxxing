#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""D3 1-chip 15s probe: stock matmul+softmax vs paged_scaled_dot_product_attention_decode at K=32K/65K/131K/262K."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn


def _alarm(s, f):
    raise TimeoutError("30s deadline exceeded")


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(45)
    dev = ttnn.open_device(device_id=0)
    results = {}
    try:
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        sdpa_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 4),
            q_chunk_size=32,
            k_chunk_size=64,
            exp_approx_mode=False,
        )
        torch.manual_seed(42)
        for K in (32768, 65536, 131072, 262144):
            row = {"K": K}
            nb = K // 64
            q_pt = torch.randn(1, 1, 4, 256, dtype=torch.bfloat16) * 0.1
            k_pt = torch.randn(nb, 1, 64, 256, dtype=torch.bfloat16) * 0.1
            v_pt = torch.randn(nb, 1, 64, 256, dtype=torch.bfloat16) * 0.1

            k_tt = ttnn.from_torch(k_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            v_tt = ttnn.from_torch(v_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            pt_tt = ttnn.from_torch(torch.arange(nb, dtype=torch.int32).reshape(1, nb), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            pos_tt = ttnn.from_torch(torch.tensor([K - 1], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            q_bf = ttnn.from_torch(q_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            q_f32 = ttnn.from_torch(q_pt.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

            # CPU FP32 reference on the actual K
            kf = k_pt.reshape(K, 256).float()
            vf = v_pt.reshape(K, 256).float()
            sc_ref = (q_pt[0, 0].float() @ kf.T) * (256.0 ** -0.5)
            o_ref = torch.softmax(sc_ref, dim=-1) @ vf

            # 1. paged_scaled_dot_product_attention_decode
            o_sdpa = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_bf, k_tt, v_tt, cur_pos_tensor=pos_tt, page_table_tensor=pt_tt,
                scale=256.0 ** -0.5, program_config=sdpa_pc, compute_kernel_config=cfg,
            )
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(5):
                o_sdpa.deallocate(True)
                o_sdpa = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    q_bf, k_tt, v_tt, cur_pos_tensor=pos_tt, page_table_tensor=pt_tt,
                    scale=256.0 ** -0.5, program_config=sdpa_pc, compute_kernel_config=cfg,
                )
            ttnn.synchronize_device(dev)
            sdpa_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            got_sdpa = ttnn.to_torch(o_sdpa)[0, 0, :4, :].float()
            o_sdpa.deallocate(True)
            row["paged_sdpa_ms"] = round(sdpa_ms, 3)
            row["paged_sdpa_max_abs"] = round(float((got_sdpa - o_ref).abs().max().item()), 6)

            # 2. dense matmul + softmax
            k2 = ttnn.reshape(k_tt, (1, 1, K, 256))
            v2 = ttnn.reshape(v_tt, (1, 1, K, 256))
            mask = ttnn.from_torch(torch.zeros(1, 1, 1, K, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            def _run_dense():
                kt = ttnn.transpose(k2, -2, -1)
                sc = ttnn.matmul(q_f32, kt, dtype=ttnn.float32, compute_kernel_config=cfg); kt.deallocate(True)
                scs = ttnn.mul(sc, 256.0 ** -0.5); sc.deallocate(True)
                scm = ttnn.add(scs, mask); scs.deallocate(True)
                pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
                o = ttnn.matmul(pr, v2, dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
                return o
            o_d = _run_dense()
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(3):
                o_d.deallocate(True)
                o_d = _run_dense()
            ttnn.synchronize_device(dev)
            dense_ms = (time.perf_counter() - t0) * 1000.0 / 3.0
            got_d = ttnn.to_torch(o_d)[0, 0, :4, :].float()
            o_d.deallocate(True)
            mask.deallocate(True)
            row["dense_ms"] = round(dense_ms, 3)
            row["dense_max_abs"] = round(float((got_d - o_ref).abs().max().item()), 6)

            k_tt.deallocate(True); v_tt.deallocate(True); pt_tt.deallocate(True); pos_tt.deallocate(True); q_bf.deallocate(True); q_f32.deallocate(True)
            results[str(K)] = row
            print(json.dumps(row), flush=True)
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)
    Path("/home/ttuser/work/nemochonk/raw/d3_softmax_probe.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
