"""Pre-flight for N4A Lever 6 (10s, 100% STOCK ttnn, internal deadline 60s):
  1. 1-op FP32 ttnn.rms_norm vs 7-op exact_rmsnorm (accuracy + speed on dim=3072).
  2. Batched MoE weighted sum: concat([1,1,1,768] x 10) + matmul([1,1,1,10], [1,1,10,768]) vs 10 mul + 9 add.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import rms_norm
from nemochonk_tt.ops import compare_tensors, exact_rmsnorm, make_compute_configs, rep_mapper


def main():
    results = {}
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=60,
    ) as sess:
        md = sess.mesh_device
        rep = rep_mapper(md)
        hifi4 = make_compute_configs(md)["hifi4_fp32"]
        torch.manual_seed(0)

        # 1. 1-op FP32 ttnn.rms_norm vs 7-op exact_rmsnorm
        x_h = torch.randn((1, 1, 1, 3072), dtype=torch.float32) * 2.0
        w_h = torch.randn((3072,), dtype=torch.float32) * 0.5 + 1.0
        y_ref = rms_norm(x_h[0, 0], w_h, 1e-5)

        x_tt = ttnn.from_torch(x_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        w_tt = ttnn.from_torch(w_h.reshape(1, 1, 1, 3072), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        y1 = ttnn.rms_norm(x_tt, weight=w_tt, epsilon=1e-5, compute_kernel_config=hifi4)
        y1_b = ttnn.typecast(y1, ttnn.bfloat16)
        y1_got = ttnn.to_torch(ttnn.get_device_tensors(y1_b)[0])[0, 0, :1, :].float()
        results["fp32_rms_norm_1op_acc"] = compare_tensors(y1_got, y_ref)
        y1.deallocate(True); y1_b.deallocate(True)

        # Benchmark inside trace (50x)
        def run_1op():
            a = ttnn.rms_norm(x_tt, weight=w_tt, epsilon=1e-5, compute_kernel_config=hifi4)
            b = ttnn.typecast(a, ttnn.bfloat16)
            a.deallocate(True); b.deallocate(True)

        def run_7op():
            b = exact_rmsnorm(x_tt, w_tt, 1e-5, out_dtype=ttnn.bfloat16)
            b.deallocate(True)

        run_1op(); run_7op(); ttnn.synchronize_device(md)
        with sess.capture_trace("n1") as c1:
            for _ in range(10): run_1op()
        with sess.capture_trace("n7") as c7:
            for _ in range(10): run_7op()

        t0 = time.perf_counter()
        for _ in range(20): ttnn.execute_trace(md, c1.trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        us_1op = (time.perf_counter() - t0) * 1e6 / 200

        t0 = time.perf_counter()
        for _ in range(20): ttnn.execute_trace(md, c7.trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        us_7op = (time.perf_counter() - t0) * 1e6 / 200
        sess.release_all_traces()
        results["rmsnorm_traced_us"] = {"1op_us": round(us_1op, 1), "7op_us": round(us_7op, 1), "save_160_norms_ms": round((us_7op - us_1op) * 160 / 1000, 2)}
        print("  [1] rms_norm:", results["fp32_rms_norm_1op_acc"], results["rmsnorm_traced_us"], flush=True)
        x_tt.deallocate(True); w_tt.deallocate(True)

        # 2. Batched MoE weighted sum (concat + matmul vs 10 mul + 9 add)
        eys_h = [torch.randn((1, 1, 1, 768), dtype=torch.float32) * 0.5 for _ in range(10)]
        ws_h = torch.rand((10,), dtype=torch.float32) * 0.5
        ref_sum = sum(e * w for e, w in zip(eys_h, ws_h.tolist()))
        eys_tt = [ttnn.from_torch(e, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG) for e in eys_h]
        w_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 10), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        w_host = ttnn.from_torch(ws_h.reshape(1, 1, 1, 10), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(w_host, w_buf)
        cat = ttnn.concat(eys_tt, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
        out = ttnn.matmul(w_buf, cat, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
        got_sum = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
        results["moe_matmul_reduce"] = compare_tensors(got_sum, ref_sum)
        print("  [2] moe_matmul_reduce:", results["moe_matmul_reduce"], flush=True)
        cat.deallocate(True); out.deallocate(True); w_buf.deallocate(True)
        for e in eys_tt: e.deallocate(True)

    Path("/workspace/nemochonk/raw/n4a_lever6_preflight.json").write_text(json.dumps(results, indent=2))
    print("LEVER 6 PREFLIGHT DONE", flush=True)


if __name__ == "__main__":
    main()
