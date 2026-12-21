#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3b-2 Step A (1-chip, 30s deadline): Staged row-invariance probe of stock batched
`ttnn.transformer.paged_scaled_dot_product_attention_decode` for B in {2, 4, 8}."""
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
        # Fixed 4 cores per lane across B in {1, 2, 4, 8} so every lane has the EXACT same split-K tree!
        def _pc_for_B(B_val: int):
            return ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(4, B_val),
                q_chunk_size=32,
                k_chunk_size=64,
                exp_approx_mode=False,
            )
        torch.manual_seed(2026)
        block_size = 64
        max_blocks_per_seq = 32  # 2048 tokens per seq
        total_blocks = 8 * max_blocks_per_seq
        k_pool = torch.randn(total_blocks, 1, block_size, 256, dtype=torch.bfloat16) * 0.1
        v_pool = torch.randn(total_blocks, 1, block_size, 256, dtype=torch.bfloat16) * 0.1
        k_tt = ttnn.from_torch(k_pool, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v_tt = ttnn.from_torch(v_pool, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        # 8 distinct queries & mixed context lengths (e.g., 17, 129, 511, 1024, 2000, 64, 777, 1500)
        q_all = torch.randn(8, 4, 256, dtype=torch.bfloat16) * 0.1
        lens = [17, 129, 511, 1024, 2000, 64, 777, 1500]
        # Fragmented non-contiguous page tables per lane
        perm = torch.randperm(total_blocks, dtype=torch.int32)
        pts = [perm[b * max_blocks_per_seq : (b + 1) * max_blocks_per_seq] for b in range(8)]

        # 1. Solo reference for each of the 8 lanes individually (B=1)
        solo_outs = []
        for b in range(8):
            qb = ttnn.from_torch(q_all[b : b + 1].unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # [1, 1, 4, 256]
            ptb = ttnn.from_torch(pts[b].reshape(1, max_blocks_per_seq), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            posb = ttnn.from_torch(torch.tensor([lens[b]], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            ob = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                qb, k_tt, v_tt, cur_pos_tensor=posb, page_table_tensor=ptb,
                scale=256.0 ** -0.5, program_config=_pc_for_B(1), compute_kernel_config=cfg,
            )
            ttnn.synchronize_device(dev)
            solo_outs.append(ttnn.to_torch(ob)[0, 0, :4, :].float())
            qb.deallocate(True); ptb.deallocate(True); posb.deallocate(True); ob.deallocate(True)

        # 2. Batched B in {2, 4, 8}: q shape [1, B, 4, 256] -> wait: paged_sdpa_decode expects [1, B, H, D]!
        for B in (2, 4, 8):
            q_b = ttnn.from_torch(q_all[:B].unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # [1, B, 4, 256]
            pt_b = ttnn.from_torch(torch.stack(pts[:B], dim=0), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            pos_b = ttnn.from_torch(torch.tensor(lens[:B], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            # warmup
            o_b = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_b, k_tt, v_tt, cur_pos_tensor=pos_b, page_table_tensor=pt_b,
                scale=256.0 ** -0.5, program_config=_pc_for_B(B), compute_kernel_config=cfg,
            )
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(20):
                o_b.deallocate(True)
                o_b = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    q_b, k_tt, v_tt, cur_pos_tensor=pos_b, page_table_tensor=pt_b,
                    scale=256.0 ** -0.5, program_config=_pc_for_B(B), compute_kernel_config=cfg,
                )
            ttnn.synchronize_device(dev)
            ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            got = ttnn.to_torch(o_b)[0, :B, :4, :].float()
            lane_diffs = [float((got[b] - solo_outs[b]).abs().max().item()) for b in range(B)]
            o_b.deallocate(True); q_b.deallocate(True); pt_b.deallocate(True); pos_b.deallocate(True)

            # Also test padded inactive lane (cur_pos = -1) at B=8
            pad_ok = None
            if B == 8:
                lens_pad = list(lens[:5]) + [-1, -1, -1]
                q_b = ttnn.from_torch(q_all[:8].unsqueeze(0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                pt_b = ttnn.from_torch(torch.stack(pts[:8], dim=0), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
                pos_p = ttnn.from_torch(torch.tensor(lens_pad, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
                o_p = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    q_b, k_tt, v_tt, cur_pos_tensor=pos_p, page_table_tensor=pt_b,
                    scale=256.0 ** -0.5, program_config=_pc_for_B(8), compute_kernel_config=cfg,
                )
                ttnn.synchronize_device(dev)
                got_p = ttnn.to_torch(o_p)[0, :5, :4, :].float()
                pad_diffs = [float((got_p[b] - solo_outs[b]).abs().max().item()) for b in range(5)]
                pad_ok = (max(pad_diffs) == 0.0)
                o_p.deallocate(True); q_b.deallocate(True); pt_b.deallocate(True); pos_p.deallocate(True)

            results[f"B{B}"] = {
                "ms_1layer": round(ms, 4),
                "ms_8layers": round(ms * 8.0, 3),
                "max_abs_vs_solo": max(lane_diffs),
                "per_lane_max_abs": lane_diffs,
                "bit_exact_0": (max(lane_diffs) == 0.0),
                "padded_lanes_bit_exact_0": pad_ok,
            }
            print(f"[M3b-2 Step A B={B}]", json.dumps(results[f"B{B}"]), flush=True)

        k_tt.deallocate(True); v_tt.deallocate(True)
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)
    Path("/home/ttuser/work/nemochonk/raw/m3b2_step_a_batched_sdpa_probe.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
