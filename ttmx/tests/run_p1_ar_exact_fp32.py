#!/usr/bin/env python3
"""Microbenchmark: exact FP32 all_reduce (all_gather_tp + HiFi4/fp32_dest_acc_en=True sum)
vs stock ttnn.all_reduce on 4 chips (cand / pinned).

Measures:
  1. Accuracy vs torch exact 4*x (max_abs, mean_abs, rel_max)
  2. Traced latency for 100 calls (ms/100 calls, us/call)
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
from ttmx.blocks.ops import all_gather_tp, all_reduce_tp


def exact_fp32_all_reduce(x_tt, cfg_fp32, mem=ttnn.DRAM_MEMORY_CONFIG):
    # Gather along dim=3 (4 shards of [1,1,32,3072] -> [1,1,32,12288] in DRAM), then 3 exact FP32 adds!
    g = ttnn.all_gather(x_tt, dim=3, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring, memory_config=mem)
    s0 = ttnn.slice(g, [0, 0, 0, 0], [1, 1, 32, 3072], memory_config=mem)
    s1 = ttnn.slice(g, [0, 0, 0, 3072], [1, 1, 32, 6144], memory_config=mem)
    s2 = ttnn.slice(g, [0, 0, 0, 6144], [1, 1, 32, 9216], memory_config=mem)
    s3 = ttnn.slice(g, [0, 0, 0, 9216], [1, 1, 32, 12288], memory_config=mem)
    g.deallocate(True)
    a01 = ttnn.add(s0, s1, memory_config=mem)
    s0.deallocate(True); s1.deallocate(True)
    a23 = ttnn.add(s2, s3, memory_config=mem)
    s2.deallocate(True); s3.deallocate(True)
    y = ttnn.add(a01, a23, memory_config=mem)
    a01.deallocate(True); a23.deallocate(True)
    return y


def main() -> int:
    pin = sys.argv[1] if len(sys.argv) > 1 else "cand"
    out_path = Path(f"/home/ttuser/work/nemochonk/raw/p1_ar_exact_fp32_{pin}.json")
    res = {"pin": pin}

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        cfg_fp32 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        g = torch.Generator().manual_seed(123)
        x_cpu = torch.randn(1, 1, 32, 3072, generator=g, dtype=torch.float32) * 10.0
        ref_sum = x_cpu * 4.0
        x_tt = ttnn.from_torch(
            x_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=md, memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep,
        )

        # 1. Stock all_reduce_tp accuracy + traced 100x latency
        y_st = all_reduce_tp(x_tt, consume_input=False, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(md)
        y_st_c = ttnn.to_torch(ttnn.get_device_tensors(y_st)[0]).float()
        err_st = (y_st_c - ref_sum).abs()
        y_st.deallocate(True)

        with sess.capture_trace("ar_st"):
            for _ in range(100):
                o = all_reduce_tp(x_tt, consume_input=False, memory_config=ttnn.L1_MEMORY_CONFIG)
                o.deallocate(True)

        for _ in range(3):
            sess.execute_trace("ar_st", blocking=True)
        t0 = time.perf_counter()
        for _ in range(20):
            sess.execute_trace("ar_st", blocking=True)
        ms_st = (time.perf_counter() - t0) * 1000.0 / 20.0
        sess.release_trace("ar_st")
        res["stock_all_reduce_fp32"] = {
            "max_abs": float(err_st.max().item()),
            "mean_abs": float(err_st.mean().item()),
            "rel_max": float(err_st.max().item() / ref_sum.abs().max().item()),
            "ms_per_100": round(ms_st, 3),
            "us_per_call": round(ms_st * 10.0, 2),
        }

        # 2. Exact FP32 all_gather + sum(HiFi4/fp32_dest_acc_en=True)
        # First check pure all_gather_tp wire exactness
        ag = ttnn.all_gather(x_tt, dim=3, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.synchronize_device(md)
        ag_c = ttnn.to_torch(ttnn.get_device_tensors(ag)[0]).float()
        wire_err = max(float((ag_c[:, :, :, i * 3072 : (i + 1) * 3072] - x_cpu).abs().max().item()) for i in range(4))
        ag.deallocate(True)
        res["all_gather_wire_max_abs"] = wire_err

        y_ex = exact_fp32_all_reduce(x_tt, cfg_fp32)
        ttnn.synchronize_device(md)
        y_ex_c = ttnn.to_torch(ttnn.get_device_tensors(y_ex)[0]).float()
        err_ex = (y_ex_c - ref_sum).abs()
        y_ex.deallocate(True)

        with sess.capture_trace("ar_ex"):
            for _ in range(100):
                o = exact_fp32_all_reduce(x_tt, cfg_fp32)
                o.deallocate(True)

        for _ in range(3):
            sess.execute_trace("ar_ex", blocking=True)
        t0 = time.perf_counter()
        for _ in range(20):
            sess.execute_trace("ar_ex", blocking=True)
        ms_ex = (time.perf_counter() - t0) * 1000.0 / 20.0
        sess.release_trace("ar_ex")
        res["exact_ag_sum_fp32"] = {
            "max_abs": float(err_ex.max().item()),
            "mean_abs": float(err_ex.mean().item()),
            "rel_max": float(err_ex.max().item() / ref_sum.abs().max().item()),
            "ms_per_100": round(ms_ex, 3),
            "us_per_call": round(ms_ex * 10.0, 2),
        }

        x_tt.deallocate(True)

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
