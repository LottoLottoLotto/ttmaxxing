"""Placement Study Part A.1 (PCIe H2D/D2H) & Part A.3 (Chip-to-Chip CCL Ring) plumbing benchmarks.

100% stock ttnn ops, DeviceSession guarded, internal deadline 90s.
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
from nemochonk_tt.ops import rep_mapper

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/placement_a1_a3_plumbing.json")


def bench_pcie_single_chip() -> dict:
    dev = ttnn.open_device(device_id=0)
    res = {"single_chip_device0": {}}
    try:
        for label, nbytes in (("1MB", 1024**2), ("16MB", 16 * 1024**2), ("256MB", 256 * 1024**2), ("1GB", 1024**3)):
            n_elems = nbytes // 2  # BF16
            rows = 32
            cols = n_elems // rows
            host_pt = torch.ones((rows, cols), dtype=torch.bfloat16)
            host_tt = ttnn.from_torch(host_pt, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            dev_tt = ttnn.empty((rows, cols), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            # Warm
            ttnn.copy_host_to_device_tensor(host_tt, dev_tt)
            ttnn.synchronize_device(dev)
            _ = ttnn.to_torch(dev_tt)

            iters = 20 if nbytes <= 16 * 1024**2 else (5 if nbytes <= 256 * 1024**2 else 3)
            t0 = time.perf_counter()
            for _ in range(iters):
                ttnn.copy_host_to_device_tensor(host_tt, dev_tt)
                ttnn.synchronize_device(dev)
            h2d_s = (time.perf_counter() - t0) / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = ttnn.to_torch(dev_tt)
            d2h_s = (time.perf_counter() - t0) / iters

            dev_tt.deallocate(True)
            res["single_chip_device0"][label] = {
                "bytes": nbytes,
                "h2d_ms": round(h2d_s * 1000, 3),
                "h2d_GB_s": round((nbytes / 1e9) / h2d_s, 3),
                "d2h_ms": round(d2h_s * 1000, 3),
                "d2h_GB_s": round((nbytes / 1e9) / d2h_s, 3),
            }
            print(f"[A.1 1-chip {label}] H2D={h2d_s*1000:.2f}ms ({(nbytes/1e9)/h2d_s:.2f} GB/s), "
                  f"D2H={d2h_s*1000:.2f}ms ({(nbytes/1e9)/d2h_s:.2f} GB/s)", flush=True)
    finally:
        ttnn.close_device(dev)
    return res


def bench_mesh_pcie_and_ccl() -> dict:
    res = {"all_4_chips_simultaneous": {}, "ccl_ring_1x4": {}}
    with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=90) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)

        # A.1: 4-chip simultaneous H2D and D2H
        for label, nbytes_per_chip in (("1MB", 1024**2), ("16MB", 16 * 1024**2), ("256MB", 256 * 1024**2), ("1GB", 1024**3)):
            n_elems = nbytes_per_chip // 2
            rows = 32
            cols = n_elems // rows
            host_pt = torch.ones((rows, cols), dtype=torch.bfloat16)
            host_tt = ttnn.from_torch(host_pt, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            dev_tt = ttnn.empty((rows, cols), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.copy_host_to_device_tensor(host_tt, dev_tt)
            ttnn.synchronize_device(md)
            _ = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(dev_tt)]

            iters = 10 if nbytes_per_chip <= 16 * 1024**2 else 3
            t0 = time.perf_counter()
            for _ in range(iters):
                ttnn.copy_host_to_device_tensor(host_tt, dev_tt)
                ttnn.synchronize_device(md)
            h2d_s = (time.perf_counter() - t0) / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(dev_tt)]
            d2h_s = (time.perf_counter() - t0) / iters

            dev_tt.deallocate(True)
            tot_bytes = nbytes_per_chip * 4
            res["all_4_chips_simultaneous"][label] = {
                "bytes_per_chip": nbytes_per_chip,
                "total_bytes_4chips": tot_bytes,
                "h2d_ms": round(h2d_s * 1000, 3),
                "h2d_agg_GB_s": round((tot_bytes / 1e9) / h2d_s, 3),
                "h2d_per_chip_GB_s": round((nbytes_per_chip / 1e9) / h2d_s, 3),
                "d2h_ms": round(d2h_s * 1000, 3),
                "d2h_agg_GB_s": round((tot_bytes / 1e9) / d2h_s, 3),
            }
            print(f"[A.1 4-chip {label}/chip] H2D={h2d_s*1000:.2f}ms (agg {(tot_bytes/1e9)/h2d_s:.2f} GB/s), "
                  f"D2H={d2h_s*1000:.2f}ms (agg {(tot_bytes/1e9)/d2h_s:.2f} GB/s)", flush=True)

        # A.3: Chip-to-chip all_reduce & all_gather traced latency across payload sizes & link counts
        ccl_shapes = [
            ("6KB_1x3072_bf16", (1, 1, 1, 3072), ttnn.bfloat16, 6144),
            ("12KB_1x3072_fp32", (1, 1, 1, 3072), ttnn.float32, 12288),
            ("256KB_32x4096_bf16", (1, 1, 32, 4096), ttnn.bfloat16, 262144),
            ("4MB_512x4096_bf16", (1, 1, 512, 4096), ttnn.bfloat16, 4 * 1024**2),
        ]
        for label, shp, dt, nbytes in ccl_shapes:
            for links in (1, 2):
                x = ttnn.from_torch(
                    torch.ones(shp, dtype=torch.bfloat16 if dt == ttnn.bfloat16 else torch.float32),
                    device=md, dtype=dt, layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                # Warm
                y = ttnn.all_reduce(x, cluster_axis=1, num_links=links, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                y.deallocate(True)
                ttnn.synchronize_device(md)

                tname = f"ar_{label}_{links}L"
                with sess.capture_trace(tname, cq_id=0):
                    y = ttnn.all_reduce(x, cluster_axis=1, num_links=links, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    y.deallocate(True)
                tid = sess.get_trace_id(tname)
                for _ in range(10):
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                N = 100
                t0 = time.perf_counter()
                for _ in range(N):
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(md)
                us = (time.perf_counter() - t0) * 1e6 / N
                sess.release_trace(tname)
                x.deallocate(True)
                res["ccl_ring_1x4"][f"all_reduce_{label}_{links}L"] = {
                    "bytes": nbytes,
                    "us": round(us, 2),
                    "eff_GB_s": round((nbytes / 1e9) / (us / 1e6), 3),
                }
                print(f"[A.3 all_reduce {label} {links}L] {us:.1f} us ({(nbytes/1e9)/(us/1e6):.2f} GB/s)", flush=True)
    return res


def main():
    t0 = time.perf_counter()
    r1 = bench_pcie_single_chip()
    r2 = bench_mesh_pcie_and_ccl()
    out = {**r1, **r2, "elapsed_s": round(time.perf_counter() - t0, 2)}
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_PATH} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
