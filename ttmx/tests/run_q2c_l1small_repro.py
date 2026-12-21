#!/usr/bin/env python3
"""Check L1_SMALL usage of ttnn.all_reduce vs ttnn.experimental.all_reduce_async on v0.86.0."""
import sys
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession


def l1s_bytes(md):
    v = ttnn.get_memory_view(md, ttnn.BufferType.L1_SMALL)
    return int(v.total_bytes_allocated_per_bank)


def main():
    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=90) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        grid = md.compute_with_storage_grid_size()
        all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        sem = ttnn.create_global_semaphore(md, all_cores, 0)
        x = ttnn.from_torch(
            torch.randn(1, 1, 64, 3072, dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        print("start L1_SMALL/bank:", l1s_bytes(md), flush=True)
        for i in range(1, 21):
            y = ttnn.all_reduce(x, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            y.deallocate(True)
            if i in (1, 5, 10, 20):
                ttnn.synchronize_device(md)
                print(f"after {i:2d}x ttnn.all_reduce (same shape): L1_SMALL/bank={l1s_bytes(md)}", flush=True)
        # Test different shapes
        for m in (33, 34, 35, 36, 37):
            xm = ttnn.from_torch(
                torch.randn(1, 1, m, 3072, dtype=torch.float32),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ym = ttnn.all_reduce(xm, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ym.deallocate(True)
            xm.deallocate(True)
            ttnn.synchronize_device(md)
            print(f"after M={m} ttnn.all_reduce: L1_SMALL/bank={l1s_bytes(md)}", flush=True)
        # Test all_reduce_async with persistent semaphore (DRAM interleaved)
        b0 = l1s_bytes(md)
        for i in range(1, 6):
            y = ttnn.experimental.all_reduce_async(
                x, cluster_axis=1, mesh_device=md,
                multi_device_global_semaphore=sem,
                num_links=2, topology=ttnn.Topology.Ring,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            y.deallocate(True)
        ttnn.synchronize_device(md)
        print(f"all_reduce_async(sem, DRAM) delta: {l1s_bytes(md) - b0} B", flush=True)
        x.deallocate(True)


if __name__ == "__main__":
    main()
