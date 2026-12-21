#!/usr/bin/env python3
"""Q2b Microbenchmark: ttnn.experimental.all_reduce_async(..., one_shot=True) with persistent L1
WIDTH_SHARDED buffers (FP32 and BF16, fp32_dest_acc=True/False) vs stock ttnn.all_reduce.

Measures on 4 chips (v0.86.0 default pin):
  1. Accuracy vs exact torch 4*x (max_abs, mean_abs, rel_max)
  2. Traced 100x latency (ms/100 calls, us/call) — including optional interleaved <-> sharded cost!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.ops import all_reduce_tp


def main() -> int:
    out_path = Path("/home/ttuser/work/nemochonk/raw/q2b_oneshot_ar_bench.json")
    res = {}

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=240) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        g = torch.Generator().manual_seed(123)
        x_cpu = torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32) * 10.0
        ref_sum = x_cpu * 4.0

        # Create multi-device global semaphore for persistent-buffer all_reduce_async
        compute_grid = md.compute_with_storage_grid_size()
        all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(compute_grid.x - 1, compute_grid.y - 1))})
        sem = ttnn.create_global_semaphore(md, all_cores, 0)

        # 1. Stock baseline (L1 interleaved FP32 and BF16)
        for dt_name, dt in (("fp32", ttnn.float32), ("bf16", ttnn.bfloat16)):
            x_il = ttnn.from_torch(x_cpu, dtype=dt, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep)
            y0 = all_reduce_tp(x_il, consume_input=False, num_links=2, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.synchronize_device(md)
            y0_c = ttnn.to_torch(ttnn.get_device_tensors(y0)[0]).float()
            err = (y0_c - ref_sum).abs()
            y0.deallocate(True)

            tname = f"stock_{dt_name}"
            with sess.capture_trace(tname):
                for _ in range(100):
                    o = all_reduce_tp(x_il, consume_input=False, num_links=2, memory_config=ttnn.L1_MEMORY_CONFIG)
                    o.deallocate(True)
            for _ in range(3):
                sess.execute_trace(tname, blocking=True)
            t0 = time.perf_counter()
            for _ in range(20):
                sess.execute_trace(tname, blocking=True)
            ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            sess.release_trace(tname)
            x_il.deallocate(True)
            res[f"stock_interleaved_{dt_name}"] = {
                "max_abs": round(float(err.max().item()), 7),
                "rel_max": round(float(err.max().item() / ref_sum.abs().max().item()), 7),
                "ms_per_100": round(ms, 3),
                "us_per_call": round(ms * 10.0, 2),
            }
            print(f"[stock_interleaved_{dt_name}] {res[f'stock_interleaved_{dt_name}']}", flush=True)

        # 2. Persistent-buffer L1 WIDTH_SHARDED one_shot=True (16 cores = 4x4, 6 tiles/core = 192 cols/core)
        #    Note: 16 cores is multiple of 4 devices, 1 tile row (32) per shard, row-major shards!
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))})  # 16 cores
        in_spec = ttnn.ShardSpec(shard_grid, (32, 3072 // 16), ttnn.ShardOrientation.ROW_MAJOR)
        in_mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, in_spec)
        # Buffer tensor has 4x height (num_devices * 32 = 128) or 4x width; check 4*32=128 height per core!
        buf_spec = ttnn.ShardSpec(shard_grid, (32 * 4, 3072 // 16), ttnn.ShardOrientation.ROW_MAJOR)
        buf_mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, buf_spec)

        for dt_name, dt, fp32_acc, nl in (
            ("bf16_acc0_l2", ttnn.bfloat16, False, 2),
            ("bf16_acc1_l2", ttnn.bfloat16, True, 2),
            ("fp32_acc1_l2", ttnn.float32, True, 2),
            ("bf16_acc1_l1", ttnn.bfloat16, True, 1),
        ):
            x_sh = ttnn.from_torch(x_cpu, dtype=dt, layout=ttnn.TILE_LAYOUT, device=md, memory_config=in_mem, mesh_mapper=rep)
            buf_sh = ttnn.from_torch(torch.zeros(1, 1, 128, 3072, dtype=torch.float32), dtype=dt, layout=ttnn.TILE_LAYOUT, device=md, memory_config=buf_mem, mesh_mapper=rep)
            y0 = ttnn.experimental.all_reduce_async(
                x_sh, buf_sh, cluster_axis=1, mesh_device=md, multi_device_global_semaphore=sem,
                num_links=nl, memory_config=in_mem, topology=ttnn.Topology.Ring,
                fp32_dest_acc=fp32_acc, one_shot=True,
            )
            ttnn.synchronize_device(md)
            y0_c = ttnn.to_torch(ttnn.get_device_tensors(y0)[0]).float()
            err = (y0_c - ref_sum).abs()
            y0.deallocate(True)

            tname = f"os_{dt_name}"
            with sess.capture_trace(tname):
                for _ in range(100):
                    o = ttnn.experimental.all_reduce_async(
                        x_sh, buf_sh, cluster_axis=1, mesh_device=md, multi_device_global_semaphore=sem,
                        num_links=nl, memory_config=in_mem, topology=ttnn.Topology.Ring,
                        fp32_dest_acc=fp32_acc, one_shot=True,
                    )
                    o.deallocate(True)
            for _ in range(3):
                sess.execute_trace(tname, blocking=True)
            t0 = time.perf_counter()
            for _ in range(20):
                sess.execute_trace(tname, blocking=True)
            ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            sess.release_trace(tname)

            # Also time with interleaved -> sharded -> one_shot -> interleaved round-trip (warm up first!)
            x_il = ttnn.from_torch(x_cpu, dtype=dt, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep)
            xs_w = ttnn.to_memory_config(x_il, in_mem)
            o_w = ttnn.experimental.all_reduce_async(
                xs_w, buf_sh, cluster_axis=1, mesh_device=md, multi_device_global_semaphore=sem,
                num_links=nl, memory_config=in_mem, topology=ttnn.Topology.Ring,
                fp32_dest_acc=fp32_acc, one_shot=True,
            )
            oi_w = ttnn.to_memory_config(o_w, ttnn.L1_MEMORY_CONFIG)
            xs_w.deallocate(True); o_w.deallocate(True); oi_w.deallocate(True)
            ttnn.synchronize_device(md)
            tname_rt = f"os_rt_{dt_name}"
            with sess.capture_trace(tname_rt):
                for _ in range(100):
                    xs = ttnn.to_memory_config(x_il, in_mem)
                    o = ttnn.experimental.all_reduce_async(
                        xs, buf_sh, cluster_axis=1, mesh_device=md, multi_device_global_semaphore=sem,
                        num_links=nl, memory_config=in_mem, topology=ttnn.Topology.Ring,
                        fp32_dest_acc=fp32_acc, one_shot=True,
                    )
                    xs.deallocate(True)
                    oi = ttnn.to_memory_config(o, ttnn.L1_MEMORY_CONFIG)
                    o.deallocate(True)
                    oi.deallocate(True)
            for _ in range(3):
                sess.execute_trace(tname_rt, blocking=True)
            t0 = time.perf_counter()
            for _ in range(20):
                sess.execute_trace(tname_rt, blocking=True)
            ms_rt = (time.perf_counter() - t0) * 1000.0 / 20.0
            sess.release_trace(tname_rt)

            x_il.deallocate(True); x_sh.deallocate(True); buf_sh.deallocate(True)
            res[f"oneshot_{dt_name}"] = {
                "max_abs": round(float(err.max().item()), 7),
                "rel_max": round(float(err.max().item() / ref_sum.abs().max().item()), 7),
                "ms_per_100_sharded": round(ms, 3),
                "us_per_call_sharded": round(ms * 10.0, 2),
                "ms_per_100_with_il_rt": round(ms_rt, 3),
                "us_per_call_with_il_rt": round(ms_rt * 10.0, 2),
            }
            print(f"[oneshot_{dt_name}] {res[f'oneshot_{dt_name}']}", flush=True)

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
