"""Pure-device traced microbenchmark of NemoChonk non-expert matmuls: BF16 vs BFP8_B + in0_block_w sweep.

Measures exact device us/op and achieved GB/s (zero host readback inside timed loop,
immune to background CPU load) for the Stage 1.4 Pareto speed prediction model.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.ops import make_1d_mcast_cfg, make_compute_configs

SHAPES = [
    ("gdp_wqkvgdb", 3072, 4672, [2, 4, 8, 12]),
    ("gdp_wo", 384, 3072, [2, 4, 6, 12]),
    ("dsa_wq", 3072, 1024, [4, 8, 12]),
    ("dsa_wkv", 3072, 256, [4, 8, 12]),
    ("dsa_wo", 1024, 3072, [2, 4, 8]),
    ("moe_sh_w1_tp4", 3072, 1024, [4, 8, 12]),
    ("moe_w_gd", 3072, 1280, [4, 8, 12]),
    ("moe_w_su_tp4", 1792, 3072, [2, 4, 7, 14]),
    ("moe_sh_w1_rep", 3072, 4096, [4, 8, 12]),
    ("moe_w_su_rep", 4864, 3072, [4, 8, 16]),
    ("dense_w1", 3072, 4096, [4, 8, 12]),
    ("dense_w2", 4096, 3072, [4, 8, 16]),
    ("lm_head", 3072, 65536, [2, 4, 8]),
]


def bench_one(sess: DeviceSession, md, K: int, N: int, dtype, bw: int, cfg, iters: int = 200):
    rep = ttnn.ReplicateTensorToMesh(md)
    x = ttnn.from_torch(torch.randn((1, 1, 32, K), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG)
    w = ttnn.from_torch(torch.randn((1, 1, K, N), dtype=torch.bfloat16) * 0.1, device=md, dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pc = make_1d_mcast_cfg(K, N, in0_block_w=bw)
    # Warmup
    y = ttnn.linear(x, w, dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
    y.deallocate(True)
    ttnn.synchronize_device(md)

    with sess.capture_trace("bench", cq_id=0):
        for _ in range(10):
            y = ttnn.linear(x, w, dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            y.deallocate(True)
    # Warm trace
    sess.execute_trace("bench", cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(iters // 10):
        sess.execute_trace("bench", cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    us = (time.perf_counter() - t0) * 1e6 / iters
    sess.release_trace("bench")
    x.deallocate(True); w.deallocate(True)
    bpe = 2.0 if dtype == ttnn.bfloat16 else 1.0625
    gb_s = (K * N * bpe) / (us * 1e3)
    return round(us, 2), round(gb_s, 1)


def main():
    out = {}
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180) as sess:
        md = sess.mesh_device
        cfgs = make_compute_configs(md)
        cfg = cfgs["hifi4_fp32"]
        for name, K, N, bws in SHAPES:
            out[name] = {"K": K, "N": N, "bf16": {}, "bfp8_b": {}}
            for dt_name, dt in (("bf16", ttnn.bfloat16), ("bfp8_b", ttnn.bfloat8_b)):
                best = (1e9, 0.0, 0)
                for bw in bws:
                    if (K // 32) % bw != 0:
                        continue
                    us, gbs = bench_one(sess, md, K, N, dt, bw, cfg)
                    out[name][dt_name][f"bw{bw}"] = {"us": us, "gb_s": gbs}
                    if us < best[0]:
                        best = (us, gbs, bw)
                out[name][dt_name]["best"] = {"us": best[0], "gb_s": best[1], "bw": best[2]}
            b16 = out[name]["bf16"]["best"]
            b8 = out[name]["bfp8_b"]["best"]
            print(
                f"{name:15s} ({K:4d}x{N:5d}): BF16={b16['us']:6.2f}us ({b16['gb_s']:5.1f} GB/s, bw={b16['bw']}) | "
                f"BFP8={b8['us']:6.2f}us ({b8['gb_s']:5.1f} GB/s, bw={b8['bw']}) | delta={b8['us']-b16['us']:+6.2f}us",
                flush=True,
            )

    p = Path("/home/ttuser/work/nemochonk/raw/q_bfp8_matmul_bench.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p}", flush=True)


if __name__ == "__main__":
    main()
