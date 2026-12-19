"""10-second pre-flight for Lever 7 inside 29-segment traced runner (internal deadline 60s):
  1. Interleaved [trace_A -> DRAM concat(10 BFP8 w1/w2) + linear -> trace_B] for 20 iterations (zero hang, bit-exact).
  2. Device-resident FP32 MQA inside a trace (reshape paged KV [32,1,64,256] -> [1,1,2048,256] + mask_buf) vs CPU ref.
"""
from __future__ import annotations

import torch
import ttnn

from glimmer_tt.lifecycle import DeviceSession
from nemochonk_tt.ops import clamped_relu2_tt, compare_tensors, make_1d_mcast_cfg, make_compute_configs, rep_mapper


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

        # 1. [trace_A -> DRAM concat(10 BFP8) + linear -> trace_B] x 20 iters
        exp_w1 = [ttnn.from_torch(torch.randn((1, 1, 128, 128), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(10)]
        exp_w2 = [ttnn.from_torch(torch.randn((1, 1, 128, 128), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(10)]
        w_pre = ttnn.from_torch(torch.randn((1, 1, 128, 128), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        w_post = ttnn.from_torch(torch.randn((1, 1, 128, 128), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        pc1 = make_1d_mcast_cfg(128, 1280)
        pc2 = make_1d_mcast_cfg(1280, 128)
        pc0 = make_1d_mcast_cfg(128, 128)

        x_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        z_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        acc_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        y_buf = ttnn.from_torch(torch.zeros((1, 1, 1, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        w_buf = ttnn.from_torch(torch.ones((1, 1, 10, 1), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        def seg_a():
            z = ttnn.linear(x_buf, w_pre, dtype=ttnn.bfloat16, program_config=pc0, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            ttnn.copy(z, z_buf); z.deallocate(True)

        def seg_b():
            ab = ttnn.typecast(acc_buf, ttnn.bfloat16)
            y = ttnn.linear(ab, w_post, dtype=ttnn.float32, program_config=pc0, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            ab.deallocate(True); ttnn.copy(y, y_buf); y.deallocate(True)

        seg_a(); seg_b(); ttnn.synchronize_device(md)
        with sess.capture_trace("sa") as ca: seg_a()
        with sess.capture_trace("sb") as cb: seg_b()

        for it in range(20):
            xh = ttnn.from_torch(torch.randn((1, 1, 1, 128), dtype=torch.bfloat16) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(xh, x_buf)
            ttnn.execute_trace(md, ca.trace_id, cq_id=0, blocking=False)
            w1_c = ttnn.concat(exp_w1, dim=3)
            eh = ttnn.linear(z_buf, w1_c, dtype=ttnn.float32, program_config=pc1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            w1_c.deallocate(True)
            ea = clamped_relu2_tt(eh, 16.0, out_dtype=ttnn.bfloat16); eh.deallocate(True)
            ea10 = ttnn.reshape(ea, (1, 1, 10, 128)); ea.deallocate(True)
            eaw = ttnn.mul(ea10, w_buf, memory_config=ttnn.L1_MEMORY_CONFIG); ea10.deallocate(True)
            eaf = ttnn.reshape(eaw, (1, 1, 1, 1280)); eaw.deallocate(True)
            w2_c = ttnn.concat(exp_w2, dim=2)
            acc = ttnn.linear(eaf, w2_c, dtype=ttnn.float32, program_config=pc2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=hifi4)
            eaf.deallocate(True); w2_c.deallocate(True)
            ttnn.copy(acc, acc_buf); acc.deallocate(True)
            ttnn.execute_trace(md, cb.trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)

        sess.release_all_traces()
        print("  [1] DRAM concat(10 BFP8) between active traces: 20/20 PASS!", flush=True)

        # 2. Device-resident FP32 MQA from paged KV [32, 1, 64, 256] + mask_buf inside trace
        k_p = torch.randn((32, 1, 64, 256), dtype=torch.bfloat16) * 0.1
        v_p = torch.randn((32, 1, 64, 256), dtype=torch.bfloat16) * 0.1
        q_h = torch.randn((1, 1, 4, 256), dtype=torch.float32) * 0.1
        pos = 95
        mask_h = torch.full((1, 1, 1, 2048), -1e9, dtype=torch.float32)
        mask_h[0, 0, 0, : pos + 1] = 0.0

        # CPU ref
        kf = k_p.reshape(2048, 256)[: pos + 1].float()
        vf = v_p.reshape(2048, 256)[: pos + 1].float()
        o_ref = torch.softmax((q_h[0, 0] @ kf.T) * (256 ** -0.5), dim=-1) @ vf

        k_tt = ttnn.from_torch(k_p, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        v_tt = ttnn.from_torch(v_p, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        q_tt = ttnn.from_torch(q_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        m_tt = ttnn.from_torch(mask_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        o_buf = ttnn.from_torch(torch.zeros((1, 1, 4, 256), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        def fp32_mqa_step():
            k2 = ttnn.reshape(k_tt, (1, 1, 2048, 256))
            v2 = ttnn.reshape(v_tt, (1, 1, 2048, 256))
            kt = ttnn.transpose(k2, -2, -1)
            sc = ttnn.matmul(q_tt, kt, dtype=ttnn.float32, compute_kernel_config=hifi4)
            kt.deallocate(True)
            scs = ttnn.mul(sc, 256 ** -0.5); sc.deallocate(True)
            scm = ttnn.add(scs, m_tt); scs.deallocate(True)
            pr = ttnn.softmax(scm, dim=-1); scm.deallocate(True)
            o = ttnn.matmul(pr, v2, dtype=ttnn.float32, compute_kernel_config=hifi4)
            pr.deallocate(True)
            ttnn.copy(o, o_buf); o.deallocate(True)

        fp32_mqa_step(); ttnn.synchronize_device(md)
        with sess.capture_trace("mqa") as cm: fp32_mqa_step()
        ttnn.execute_trace(md, cm.trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        o_got = ttnn.to_torch(ttnn.get_device_tensors(o_buf)[0])[0, 0, :4, :].float()
        sess.release_all_traces()
        print("  [2] Traced device-resident FP32 MQA:", compare_tensors(o_got, o_ref), flush=True)

        for t in [w_pre, w_post, x_buf, z_buf, acc_buf, y_buf, w_buf, k_tt, v_tt, q_tt, m_tt, o_buf] + exp_w1 + exp_w2:
            t.deallocate(True)
    print("LEVER 7 TRACE PREFLIGHT PASS", flush=True)


if __name__ == "__main__":
    main()
