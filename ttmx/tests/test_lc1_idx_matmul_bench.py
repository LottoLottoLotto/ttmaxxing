#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""1-chip microbenchmark of LC1 indexer matmul (BF16 vs FP32 idx_k, FP32 vs BF16 out) at 8K/32K/262K."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn


def _alarm(s, f):
    raise TimeoutError("60s deadline exceeded")


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(60)
    dev = ttnn.open_device(device_id=0)
    out = {}
    try:
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        torch.manual_seed(42)
        iq_pt = torch.randn(1, 1, 32, 64, dtype=torch.float32)
        iw_pt = torch.randn(4).abs() * 0.5 + 0.1

        for S in [8192, 32768, 262144]:
            k_fp32 = torch.randn(S, 64, dtype=torch.float32)
            k_fp32 = (k_fp32 - k_fp32.mean(-1, keepdim=True)) / (k_fp32.std(-1, keepdim=True) + 1e-6)
            sc_ref = (iw_pt[:, None] * torch.relu(iq_pt[0, 0, :4, :] @ k_fp32.T)).sum(0)
            top_ref = set(torch.topk(sc_ref, 2048).indices.tolist())

            kt_pt = k_fp32.T.contiguous().reshape(1, 1, 64, S)
            row_res = {}
            for k_dt_name, k_dt in [("bf16", ttnn.bfloat16), ("fp32", ttnn.float32)]:
                for out_dt_name, out_dt in [("bf16", ttnn.bfloat16), ("fp32", ttnn.float32)]:
                    iq_tt = ttnn.from_torch(iq_pt, dtype=k_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    kt_tt = ttnn.from_torch(kt_pt, dtype=k_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    # Warmup
                    y = ttnn.matmul(iq_tt, kt_tt, dtype=out_dt, activation="relu", compute_kernel_config=cfg)
                    ttnn.synchronize_device(dev)
                    # Check overlap on first 4 rows
                    y_host = ttnn.to_torch(y)[0, 0, :4, :].float()
                    sc_dev = (iw_pt[:, None] * y_host).sum(0)
                    ov = len(top_ref & set(torch.topk(sc_dev, 2048).indices.tolist()))
                    y.deallocate(True)

                    iters = 20 if S <= 32768 else 10
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        y = ttnn.matmul(iq_tt, kt_tt, dtype=out_dt, activation="relu", compute_kernel_config=cfg)
                        y.deallocate(True)
                    ttnn.synchronize_device(dev)
                    ms = (time.perf_counter() - t0) * 1000.0 / iters
                    iq_tt.deallocate(True)
                    kt_tt.deallocate(True)
                    row_res[f"k_{k_dt_name}_out_{out_dt_name}"] = {
                        "ms_1layer": round(ms, 4),
                        "ms_8layers": round(ms * 8.0, 3),
                        "overlap_2048": ov,
                    }
            out[f"S_{S}"] = row_res
            print(f"S={S}: {json.dumps(row_res)}", flush=True)

        Path("/home/ttuser/work/nemochonk/raw/lc1_idx_matmul_bench.json").write_text(json.dumps(out, indent=2) + "\n")
        return 0
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)


if __name__ == "__main__":
    raise SystemExit(main())
