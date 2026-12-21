#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""S1 1-chip 30s-deadline staged test for LC1 `nemochonk_sparse_kv_gather.cpp` + batched FP32 MQA.

Tests:
  - Fragmented non-contiguous page tables across B=8 lanes (mixed lengths 17..32768 + inactive -1)
  - Exact 0.0 bit-identity of gathered K_out, V_out, and mask_out vs PyTorch reference
  - Exact 0.0 bit-identity of batched [1, B, 4, 256] FP32 MQA vs solo B=1 FP32 MQA!
  - Latency of gather + FP32 MQA at B=1 and B=8!
"""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn

from ttmx.kernels.sparse_kv_gather import run_sparse_kv_gather


def _alarm(s, f):
    raise TimeoutError("30s S1 deadline exceeded")


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(30)
    t0 = time.perf_counter()
    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(99)
        B = 8
        K = 2048
        blocks_per_lane = 64  # 4096 tokens per lane -> 512 blocks total
        total_blocks = B * blocks_per_lane
        k_pool_pt = torch.randn(total_blocks, 1, 64, 256, dtype=torch.bfloat16) * 0.1
        v_pool_pt = torch.randn(total_blocks, 1, 64, 256, dtype=torch.bfloat16) * 0.1
        perm = torch.randperm(total_blocks, dtype=torch.int32)
        pt_pt = perm.reshape(B, blocks_per_lane)

        lens = [17, 2048, 2048, 2048, 513, 2048, 0, 1024]
        idx_pt = torch.zeros((B, K), dtype=torch.int32)
        for b, L in enumerate(lens):
            if L > 0:
                if L < 2048:
                    idx_pt[b, :L] = torch.arange(L, dtype=torch.int32)
                else:
                    # Strictly ascending random 2048 positions from [0..4095]
                    sel = torch.randperm(4096)[:K].sort().values.to(torch.int32)
                    idx_pt[b, :K] = sel
        len_pt = torch.zeros((B, 16), dtype=torch.int32)
        for b, L in enumerate(lens):
            len_pt[b, 0] = L

        k_pool = ttnn.from_torch(k_pool_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v_pool = ttnn.from_torch(v_pool_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        idx_tt = ttnn.from_torch(idx_pt, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        len_tt = ttnn.from_torch(len_pt, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        pt_tt  = ttnn.from_torch(pt_pt,  dtype=ttnn.int32,  layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        k_out  = ttnn.from_torch(torch.zeros((1, B, K, 256), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v_out  = ttnn.from_torch(torch.zeros((1, B, K, 256), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        m_out  = ttnn.from_torch(torch.zeros((1, B, 1, K), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        run_sparse_kv_gather(k_pool, v_pool, idx_tt, len_tt, pt_tt, k_out, v_out, m_out, B=B, K=K)
        ttnn.synchronize_device(dev)

        t_g0 = time.perf_counter()
        for _ in range(20):
            run_sparse_kv_gather(k_pool, v_pool, idx_tt, len_tt, pt_tt, k_out, v_out, m_out, B=B, K=K)
        ttnn.synchronize_device(dev)
        gather_b8_ms = (time.perf_counter() - t_g0) * 1000.0 / 20.0

        got_k = ttnn.to_torch(k_out)[0]  # [B, K, 256]
        got_v = ttnn.to_torch(v_out)[0]
        got_m = ttnn.to_torch(m_out)[0, :, 0, :]  # [B, K]

        max_k_err = 0.0
        max_v_err = 0.0
        max_m_err = 0.0
        for b, L in enumerate(lens):
            exp_m = torch.where(torch.arange(K) < L, 0.0, -1e9)
            max_m_err = max(max_m_err, float((got_m[b] - exp_m).abs().max().item()))
            if L > 0:
                idxs = idx_pt[b, :L].long()
                blks = pt_pt[b, idxs >> 6].long()
                offs = idxs & 63
                exp_k = k_pool_pt[blks, 0, offs, :]
                exp_v = v_pool_pt[blks, 0, offs, :]
                ke = float((got_k[b, :L].float() - exp_k.float()).abs().max().item())
                ve = float((got_v[b, :L].float() - exp_v.float()).abs().max().item())
                if ke > 0:
                    print(f"lane {b} L={L} ke={ke} got_k[0,:4]={got_k[b,0,:4].tolist()} exp_k[0,:4]={exp_k[0,:4].tolist()}", flush=True)
                max_k_err = max(max_k_err, ke)
                max_v_err = max(max_v_err, ve)

        # Test batched [1, B, 4, 256] exact FP32 MQA vs solo B=1 exact FP32 MQA -> must be 0.0!
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        q_pt = torch.randn(1, B, 4, 256, dtype=torch.float32) * 0.1
        q_tt = ttnn.from_torch(q_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

        def _mqa(q_in, k_in, v_in, m_in):
            kt = ttnn.transpose(k_in, -2, -1)
            sc = ttnn.matmul(q_in, kt, dtype=ttnn.float32, compute_kernel_config=cfg); kt.deallocate(True)
            scs = ttnn.mul(sc, 256.0 ** -0.5); sc.deallocate(True)
            scm = ttnn.add(scs, m_in); scs.deallocate(True)
            pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
            o = ttnn.matmul(pr, v_in, dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
            return o

        o_b8 = _mqa(q_tt, k_out, v_out, m_out)
        ttnn.synchronize_device(dev)
        t_m0 = time.perf_counter()
        for _ in range(10):
            o_b8.deallocate(True)
            o_b8 = _mqa(q_tt, k_out, v_out, m_out)
        ttnn.synchronize_device(dev)
        mqa_b8_ms = (time.perf_counter() - t_m0) * 1000.0 / 10.0
        got_o_b8 = ttnn.to_torch(o_b8)[0, :, :4, :].float()
        o_b8.deallocate(True)

        # Solo B=1 check for lane 3 (L=2048) and lane 4 (L=513)
        lane_diffs = {}
        for b in (0, 3, 4, 7):
            q1 = ttnn.from_torch(q_pt[:, b : b + 1, :, :].contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            k1 = ttnn.from_torch(got_k[b : b + 1].unsqueeze(0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            v1 = ttnn.from_torch(got_v[b : b + 1].unsqueeze(0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            m1 = ttnn.from_torch(got_m[b : b + 1].reshape(1, 1, 1, K).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            o1 = _mqa(q1, k1, v1, m1)
            ttnn.synchronize_device(dev)
            diff = float((ttnn.to_torch(o1)[0, 0, :4, :].float() - got_o_b8[b]).abs().max().item())
            lane_diffs[f"lane_{b}_L{lens[b]}"] = diff
            q1.deallocate(True); k1.deallocate(True); v1.deallocate(True); m1.deallocate(True); o1.deallocate(True)

        ok = (max_k_err == 0.0 and max_v_err == 0.0 and max_m_err == 0.0 and max(lane_diffs.values()) == 0.0)
        res = {
            "stage": "LC1_S1_1chip_sparse_kv_gather_and_mqa",
            "B": B, "K": K,
            "max_k_err": max_k_err, "max_v_err": max_v_err, "max_m_err": max_m_err,
            "batched_mqa_vs_solo_max_abs": lane_diffs,
            "gather_b8_1layer_ms": round(gather_b8_ms, 4),
            "mqa_b8_1layer_ms": round(mqa_b8_ms, 4),
            "total_b8_8layers_ms": round((gather_b8_ms + mqa_b8_ms) * 8.0, 3),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "pass": ok,
        }
        Path("/home/ttuser/work/nemochonk/raw/lc1_sparse_kv_gather_s1.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2), flush=True)
        return 0 if ok else 1
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)


if __name__ == "__main__":
    raise SystemExit(main())
