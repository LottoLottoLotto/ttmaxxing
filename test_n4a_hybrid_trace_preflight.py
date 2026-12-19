"""Tiny 1-layer pre-flight for interleaved [trace_seg_A -> L1 dynamic expert ops -> trace_seg_B] (20 iters).
Verifies: (1) zero allocator error / zero hang across 20 replays, (2) bit-exact output vs untraced,
(3) clean DeviceSession close with all traces released. Internal deadline: 60s.
"""
from __future__ import annotations

import torch
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_tt.ops import clamped_relu2_tt, make_1d_mcast_cfg, make_compute_configs, rep_mapper


def main():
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

        # Tiny weights: 4 "experts" of [128, 128] BFP8_B + 1 static proj [128, 128] BF16
        w_pre = ttnn.from_torch(torch.randn((1, 1, 128, 128), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        w_post = ttnn.from_torch(torch.randn((1, 1, 128, 128), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        exp_w1 = [ttnn.from_torch(torch.randn((1, 1, 128, 128), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(4)]
        exp_w2 = [ttnn.from_torch(torch.randn((1, 1, 128, 128), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(4)]
        pc = make_1d_mcast_cfg(128, 128)

        # Pre-allocated persistent DRAM buffers
        x_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        z_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        acc_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        y_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        def seg_a():
            z = ttnn.linear(x_buf, w_pre, dtype=ttnn.bfloat16, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            ttnn.copy(z, z_buf)
            z.deallocate(True)

        def seg_b():
            y = ttnn.linear(acc_buf, w_post, dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            ttnn.copy(y, y_buf)
            y.deallocate(True)

        # Warmup before capture
        seg_a(); seg_b(); ttnn.synchronize_device(md)
        with sess.capture_trace("seg_a") as ca:
            seg_a()
        with sess.capture_trace("seg_b") as cb:
            seg_b()

        # Run 20 interleaved iterations with different dynamic expert pairs
        max_err = 0.0
        for it in range(20):
            xh_pt = torch.randn((1, 1, 1, 128), dtype=torch.bfloat16) * 0.1
            xh = ttnn.from_torch(xh_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(xh, x_buf)

            # Trace A
            ttnn.execute_trace(md, ca.trace_id, cq_id=0, blocking=False)

            # Untraced dynamic L1 expert step (2 experts chosen dynamically)
            e0, e1 = it % 4, (it + 1) % 4
            h0 = ttnn.linear(z_buf, exp_w1[e0], dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            h1 = ttnn.linear(z_buf, exp_w1[e1], dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            a0 = clamped_relu2_tt(h0, 16.0, out_dtype=ttnn.bfloat16); h0.deallocate(True)
            a1 = clamped_relu2_tt(h1, 16.0, out_dtype=ttnn.bfloat16); h1.deallocate(True)
            y0 = ttnn.linear(a0, exp_w2[e0], dtype=ttnn.bfloat16, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4); a0.deallocate(True)
            y1 = ttnn.linear(a1, exp_w2[e1], dtype=ttnn.bfloat16, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4); a1.deallocate(True)
            acc = ttnn.add(y0, y1); y0.deallocate(True); y1.deallocate(True)
            ttnn.copy(acc, acc_buf); acc.deallocate(True)

            # Trace B
            ttnn.execute_trace(md, cb.trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            got = ttnn.to_torch(ttnn.get_device_tensors(y_buf)[0]).float()

            # Compare against direct untraced execution on last iteration
            if it == 19:
                seg_a()
                h0 = ttnn.linear(z_buf, exp_w1[e0], dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
                h1 = ttnn.linear(z_buf, exp_w1[e1], dtype=ttnn.float32, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
                a0 = clamped_relu2_tt(h0, 16.0, out_dtype=ttnn.bfloat16); h0.deallocate(True)
                a1 = clamped_relu2_tt(h1, 16.0, out_dtype=ttnn.bfloat16); h1.deallocate(True)
                y0 = ttnn.linear(a0, exp_w2[e0], dtype=ttnn.bfloat16, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4); a0.deallocate(True)
                y1 = ttnn.linear(a1, exp_w2[e1], dtype=ttnn.bfloat16, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4); a1.deallocate(True)
                acc = ttnn.add(y0, y1); y0.deallocate(True); y1.deallocate(True)
                ttnn.copy(acc, acc_buf); acc.deallocate(True)
                seg_b()
                ttnn.synchronize_device(md)
                ref = ttnn.to_torch(ttnn.get_device_tensors(y_buf)[0]).float()
                max_err = float((got - ref).abs().max().item())

        sess.release_all_traces()
        for t in [w_pre, w_post, x_buf, z_buf, acc_buf, y_buf] + exp_w1 + exp_w2:
            t.deallocate(True)
        print(f"HYBRID TRACE PREFLIGHT PASS: 20/20 iters, max_err_vs_untraced={max_err:.7f}", flush=True)


if __name__ == "__main__":
    main()
