"""S8 1-Chip Matmul Config Sweep (Release Precision BF16 weights):
Compare current 11x10 1D-mcast (in0_block_w=4) vs:
  (a) 1D-mcast with in0_block_w=8, 12, 16, 32
  (b) DRAM-sharded matmul (WIDTH_SHARDED DRAM weights + MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig)
on the 3 MoE BF16 matmuls: sh_w1 (3072x1024), w_gd (3072x1280), w_su (1792x3072), and wqkvgdb (3072x4672).
"""
from __future__ import annotations

import json
import time

import torch
import ttnn

from nemochonk_tt.lifecycle import SingleDeviceSession
from nemochonk_tt.ops import make_1d_mcast_cfg, make_compute_configs


def bench(sess, name, fn, iters=60):
    fn()
    ttnn.synchronize_device(sess.device)
    with sess.capture_trace(name):
        fn()
    for _ in range(5):
        sess.execute_trace(name, blocking=False)
    ttnn.synchronize_device(sess.device)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.execute_trace(name, blocking=False)
    ttnn.synchronize_device(sess.device)
    us = (time.perf_counter() - t0) * 1e6 / iters
    sess.release_trace(name)
    return round(us, 2)


def main():
    torch.manual_seed(0)
    results = {}
    shapes = [
        ("sh_w1", 3072, 1024),
        ("w_gd", 3072, 1280),
        ("w_su", 1792, 3072),
        ("wqkvgdb", 3072, 4672),
    ]
    with SingleDeviceSession(deadline_s=90, trace_region_size=8 * 1024 * 1024) as sess:
        dev = sess.device
        cfg = make_compute_configs(dev)["hifi4_fp32"]
        banks = dev.dram_grid_size().x  # 8

        for label, K, N in shapes:
            x_fp32 = ttnn.from_torch(torch.randn(1, 1, 1, K, dtype=torch.float32) * 0.1, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            x_bf16 = ttnn.from_torch(torch.randn(1, 1, 1, K, dtype=torch.bfloat16) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            w_pt = torch.randn(1, 1, K, N, dtype=torch.bfloat16) * 0.02
            w_int = ttnn.from_torch(w_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

            row = {"bytes_MB": round(K * N * 2 / 1e6, 2)}
            Kt = K // 32
            for bw in (4, 8, 12, 16, 24, 32):
                if Kt % bw != 0:
                    continue
                pc = make_1d_mcast_cfg(K, N, in0_block_w=bw)
                # Note: make_1d_mcast_cfg caches without bw, so construct directly!
                Nt = N // 32
                per_core_N = max(1, (Nt + 109) // 110)
                osw = min(4, per_core_N)
                while per_core_N % osw != 0 and osw > 1:
                    osw -= 1
                pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                    in0_block_w=bw, out_subblock_h=1, out_subblock_w=osw,
                    per_core_M=1, per_core_N=per_core_N, fuse_batch=True, fused_activation=None, mcast_in0=True,
                )
                us_f = bench(sess, f"{label}_bw{bw}_f", lambda pc=pc: ttnn.linear(x_fp32, w_int, dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
                row[f"mcast_bw{bw}_fp32in"] = us_f
                us_b = bench(sess, f"{label}_bw{bw}_b", lambda pc=pc: ttnn.linear(x_bf16, w_int, dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg).deallocate(True))
                row[f"mcast_bw{bw}_bf16in"] = us_b

            # Try DRAM-sharded matmul (WIDTH_SHARDED across 8 DRAM banks)
            if N % (banks * 32) == 0 and K % 256 == 0:
                dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
                w_mem = ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                    ttnn.BufferType.DRAM,
                    ttnn.ShardSpec(dram_grid, (K, N // banks), ttnn.ShardOrientation.ROW_MAJOR),
                )
                w_sh = ttnn.from_torch(w_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=w_mem)
                n_per_bank = (N // banks) // 32
                in_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
                in_mem = ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                    ttnn.ShardSpec(in_grid, (32, K // 8), ttnn.ShardOrientation.ROW_MAJOR),
                )
                out_mem = ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                    ttnn.ShardSpec(in_grid, (32, N // 8), ttnn.ShardOrientation.ROW_MAJOR),
                )
                x_sh = ttnn.to_memory_config(x_bf16, in_mem)
                for bw in (2, 4):
                    if (K // 256) % bw != 0:
                        continue
                    pc_d = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                        in0_block_w=bw, per_core_M=1, per_core_N=n_per_bank, fused_activation=None,
                    )
                    us_d = bench(sess, f"{label}_ds_bw{bw}", lambda pc_d=pc_d: ttnn.linear(x_sh, w_sh, dtype=ttnn.float32, program_config=pc_d, memory_config=out_mem, compute_kernel_config=cfg).deallocate(True))
                    row[f"dramsh_bw{bw}_bf16in"] = us_d
                x_sh.deallocate(True)
                w_sh.deallocate(True)

            w_int.deallocate(True); x_fp32.deallocate(True); x_bf16.deallocate(True)
            results[label] = row
            print(f"[{label} {K}x{N}] {row}", flush=True)

    with open("/home/ttuser/work/nemochonk/raw/s8_matmul_sweep.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
