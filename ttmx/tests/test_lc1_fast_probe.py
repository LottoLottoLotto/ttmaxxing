#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Quick 1-chip probe: 110-core 1D-mcast matmul for LC1 indexer at 262K."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn


def _alarm(s, f):
    raise TimeoutError("45s deadline exceeded")


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(45)
    dev = ttnn.open_device(device_id=0)
    out = {}
    try:
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        S = 262144
        Nt = S // 32  # 8192
        per_core_N = (Nt + 109) // 110  # 75
        pc_110 = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=3,
            out_block_h=1,
            out_block_w=per_core_N,
            per_core_M=1,
            per_core_N=per_core_N,
            fuse_batch=True,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
            mcast_in0=True,
        )
        iq = ttnn.from_torch(torch.randn(1, 1, 4, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        kt = ttnn.from_torch(torch.randn(1, 1, 64, S, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for name, dt in [("bf16", ttnn.bfloat16), ("fp32", ttnn.float32)]:
            y = ttnn.matmul(iq, kt, dtype=dt, program_config=pc_110, compute_kernel_config=cfg)
            ttnn.synchronize_device(dev)
            y.deallocate(True)
            t0 = time.perf_counter()
            for _ in range(10):
                y = ttnn.matmul(iq, kt, dtype=dt, program_config=pc_110, compute_kernel_config=cfg)
                y.deallocate(True)
            ttnn.synchronize_device(dev)
            out[f"mm1_110c_{name}_262k_ms"] = round((time.perf_counter() - t0) * 1000.0 / 10.0, 4)
        iq.deallocate(True); kt.deallocate(True)

        print(json.dumps(out, indent=2), flush=True)
        Path("/home/ttuser/work/nemochonk/raw/lc1_fast_probe.json").write_text(json.dumps(out, indent=2) + "\n")
        return 0
    finally:
        ttnn.close_device(dev)
        signal.alarm(0)


if __name__ == "__main__":
    raise SystemExit(main())
