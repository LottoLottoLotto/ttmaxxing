#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""S1 1-chip 30s-deadline staged test for LC1 `nemochonk_dsa_score_reduce.cpp` + `nemochonk_dsa_topk_indices.cpp`."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn

from ttmx.kernels.dsa_topk_indices import run_dsa_score_reduce, run_dsa_topk_indices


def _alarm(s, f):
    raise TimeoutError("30s S1 deadline exceeded")


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(30)
    t0 = time.perf_counter()
    dev = ttnn.open_device(device_id=0)
    try:
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        torch.manual_seed(2026)
        S = 32768
        K = 2048
        B = 8
        block_size = 64
        num_blocks = S // block_size  # 512

        # Fragmented per-lane page tables (random permutations of physical blocks!)
        pt_pt = torch.stack([torch.randperm(num_blocks, dtype=torch.int32) for _ in range(B)], dim=0)
        # Physical idx_k pool [num_blocks * 64, 64]
        k_pool_fp32 = torch.randn(S, 64, dtype=torch.float32)
        k_pool_fp32 = (k_pool_fp32 - k_pool_fp32.mean(-1, keepdim=True)) / (k_pool_fp32.std(-1, keepdim=True) + 1e-6)
        iq_pt = torch.randn(1, 1, 32, 64, dtype=torch.float32)
        iw_pt = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
        iw_pt[0, 0, :B, :4] = torch.randn(B, 4).abs() * 0.5 + 0.1
        pos_list = [17, 2047, 2048, 8191, 16383, 32767, -1, 30000]

        iq_tt = ttnn.from_torch(iq_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        kt_tt = ttnn.from_torch(k_pool_fp32.T.contiguous().reshape(1, 1, 64, S), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        iw_tt = ttnn.from_torch(iw_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        pos_tt = ttnn.from_torch(torch.tensor(pos_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        pt_tt = ttnn.from_torch(pt_pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tot_sc_rm = ttnn.from_torch(torch.zeros((B, S), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        coarse_hist = ttnn.from_torch(torch.zeros((B * 8, 256), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_idx_tt = ttnn.from_torch(torch.zeros((B, K), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_len_tt = ttnn.from_torch(torch.zeros((B, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        # Warmup
        rel_sc = ttnn.matmul(iq_tt, kt_tt, dtype=ttnn.bfloat16, activation="relu", compute_kernel_config=cfg)
        run_dsa_score_reduce(rel_sc, iw_tt, pos_tt, pt_tt, tot_sc_rm, coarse_hist, B=B, K=K, max_blocks=num_blocks)
        run_dsa_topk_indices(tot_sc_rm, coarse_hist, pos_tt, out_idx_tt, out_len_tt, B=B, K=K)
        ttnn.synchronize_device(dev)

        # Time reduce + topk
        t_b0 = time.perf_counter()
        for _ in range(10):
            run_dsa_score_reduce(rel_sc, iw_tt, pos_tt, pt_tt, tot_sc_rm, coarse_hist, B=B, K=K, max_blocks=num_blocks)
            run_dsa_topk_indices(tot_sc_rm, coarse_hist, pos_tt, out_idx_tt, out_len_tt, B=B, K=K)
        ttnn.synchronize_device(dev)
        ms_red_topk = (time.perf_counter() - t_b0) * 1000.0 / 10.0

        got_idx = ttnn.to_torch(out_idx_tt).to(torch.int64)
        got_len = ttnn.to_torch(out_len_tt)[:, 0].to(torch.int64).tolist()

        # Verify against exact FP32 logical reference per lane
        k_blocks = k_pool_fp32.reshape(num_blocks, block_size, 64)
        lane_rows = []
        all_ok = True
        for b, p in enumerate(pos_list):
            exp_len = 0 if p < 0 else min(p + 1, K)
            gl = got_len[b]
            idxs = got_idx[b, :gl].tolist()
            strictly_asc = all(idxs[i] < idxs[i + 1] for i in range(len(idxs) - 1))
            in_bounds = all(0 <= x <= p for x in idxs) if p >= 0 else (gl == 0)
            if p < 0:
                overlap = 0
                ok = (gl == 0)
            elif p + 1 <= K:
                overlap = sum(1 for i, x in enumerate(idxs) if x == i)
                ok = (gl == exp_len and overlap == exp_len and strictly_asc)
            else:
                k_logical = k_blocks[pt_pt[b].long()].reshape(S, 64)[: p + 1]
                q_b = iq_pt[0, 0, b * 4 : (b + 1) * 4, :]
                w_b = iw_pt[0, 0, b, :4]
                sc_ref = (w_b[:, None] * torch.relu(q_b @ k_logical.T)).sum(0)
                ref_top = set(torch.topk(sc_ref, k=K, dim=-1).indices.tolist())
                overlap = len(set(idxs) & ref_top)
                ok = (gl == K and strictly_asc and in_bounds and overlap >= 2040)
            all_ok = all_ok and ok
            lane_rows.append({
                "lane": b, "pos": p, "exp_len": exp_len, "got_len": gl,
                "strictly_ascending": strictly_asc, "in_bounds": in_bounds,
                "overlap_vs_fp32_topk": overlap, "pass": ok,
            })

        # Verify B=1 solo bit-exactness against lane 5 (pos=32767) of B=8!
        iq_1_pt = torch.zeros(1, 1, 32, 64, dtype=torch.float32)
        iq_1_pt[0, 0, :4, :] = iq_pt[0, 0, 5 * 4 : 6 * 4, :]
        iw_1_pt = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
        iw_1_pt[0, 0, 0, :4] = iw_pt[0, 0, 5, :4]
        iq_1 = ttnn.from_torch(iq_1_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        iw_1 = ttnn.from_torch(iw_1_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        pos_1 = ttnn.from_torch(torch.tensor([32767], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        pt_1 = ttnn.from_torch(pt_pt[5:6].contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tot_1 = ttnn.from_torch(torch.zeros((1, S), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        hist_1 = ttnn.from_torch(torch.zeros((8, 256), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        idx_1 = ttnn.from_torch(torch.zeros((1, K), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        len_1 = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        rel_1 = ttnn.matmul(iq_1, kt_tt, dtype=ttnn.bfloat16, activation="relu", compute_kernel_config=cfg)
        run_dsa_score_reduce(rel_1, iw_1, pos_1, pt_1, tot_1, hist_1, B=1, K=K, max_blocks=num_blocks)
        run_dsa_topk_indices(tot_1, hist_1, pos_1, idx_1, len_1, B=1, K=K)
        ttnn.synchronize_device(dev)
        solo_eq_b8 = bool(torch.equal(ttnn.to_torch(idx_1)[0, :K].to(torch.int64), got_idx[5, :K]))
        all_ok = all_ok and solo_eq_b8

        results = {
            "stage": "LC1_S1_1chip_score_reduce_and_topk",
            "S": S, "B": B, "K": K,
            "ms_b8_32k_reduce_plus_topk": round(ms_red_topk, 4),
            "solo_b1_eq_b8_lane5": solo_eq_b8,
            "lanes": lane_rows,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "pass": all_ok,
        }
        Path("/home/ttuser/work/nemochonk/raw/lc1_topk_indices_s1.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2), flush=True)
        return 0 if all_ok else 1
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)


if __name__ == "__main__":
    raise SystemExit(main())
