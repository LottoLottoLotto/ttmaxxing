#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Step 2: Kernel-level row-invariance byte-equality test (max_abs == 0.0).

Tests every decode kernel / stock op widened to B in {2, 4, 8} on 1 Blackhole chip:
  - Target row x0 placed solo (B=1), in lane 0 of B in {2,4,8}, and in lane B-1 of B in {2,4,8}
    with completely distinct random neighbour rows.
  - Strict requirement: max_abs == 0.0 (bit-identical) vs solo B=1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.ops import make_1d_mcast_cfg
from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
from ttmx.kernels.d3_ops import NemoChonkClampedRelu2, NemoChonkShardArgmax, NemoChonkShardMinPFilter
from ttmx.kernels.k1_moe import NemoChonkBatchedExperts, NemoChonkFusedRouter, to_bank_sharded_bfp8

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/m3a_kernel_row_invariance.json")


def _make_batch(x0: torch.Tensor, B: int, lane: int, g: torch.Generator) -> torch.Tensor:
    # x0: [1, 1, 1, D]
    D = x0.shape[-1]
    out = torch.randn(1, 1, B, D, generator=g, dtype=x0.dtype) * 2.5
    out[:, :, lane : lane + 1, :] = x0
    return out


def main() -> int:
    g = torch.Generator().manual_seed(20261221)
    res: dict = {"kernels": {}}
    all_pass = True

    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=120) as sess:
        dev = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(dev)

        def to_dev(pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
            return ttnn.from_torch(pt, dtype=dtype, layout=layout, device=dev, mesh_mapper=rep, memory_config=mem)

        def to_cpu(t):
            return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

        # 1. NemoChonkClampedRelu2 (B in 1, 2, 4, 8)
        D = 1024
        x0 = torch.randn(1, 1, 1, D, generator=g, dtype=torch.float32) * 3.0
        op_relu = NemoChonkClampedRelu2(dev, dim=D, out_fp32=True)
        t_in1 = to_dev(x0)
        t_out1 = to_dev(torch.zeros_like(x0))
        op_relu.run(t_in1, t_out1)
        ttnn.synchronize_device(dev)
        ref_relu = to_cpu(t_out1)[0, 0, 0, :].float().clone()
        t_in1.deallocate(True); t_out1.deallocate(True)

        relu_diffs = {}
        for B in (2, 4, 8):
            for lane in (0, B - 1):
                xb = _make_batch(x0, B, lane, g)
                ti = to_dev(xb)
                to = to_dev(torch.zeros_like(xb))
                op_relu.run(ti, to)
                ttnn.synchronize_device(dev)
                got = to_cpu(to)[0, 0, lane, :].float()
                d = float((got - ref_relu).abs().max().item())
                relu_diffs[f"B{B}_lane{lane}"] = d
                ti.deallocate(True); to.deallocate(True)
        ok = all(v == 0.0 for v in relu_diffs.values())
        res["kernels"]["NemoChonkClampedRelu2"] = {"max_abs": relu_diffs, "bit_exact": ok}
        all_pass = all_pass and ok

        # 2. NemoChonkWideRMSNorm (B in 1, 2, 4, 8)
        D_w = 3072
        S0_pt = [torch.randn(1, 1, 1, D_w, generator=g, dtype=torch.float32) for _ in range(3)]
        rmix = torch.randn(3, generator=g, dtype=torch.float32)
        nw = torch.ones(1, 1, 1, D_w, dtype=torch.float32) + torch.randn(1, 1, 1, D_w, generator=g) * 0.1
        t_nw = to_dev(nw)

        def run_wide(streams_pt, B_val):
            op = NemoChonkWideRMSNorm(dev, dim=D_w, rows=B_val, do_write=False, num_outs=1, out_fp32=True)
            tS = [to_dev(s) for s in streams_pt]
            to = to_dev(torch.zeros(1, 1, B_val, D_w, dtype=torch.float32))
            op.run(tS, t_nw, to, rmix.tolist())
            ttnn.synchronize_device(dev)
            y = to_cpu(to).float().clone()
            for t in tS:
                t.deallocate(True)
            to.deallocate(True)
            return y

        ref_w = run_wide(S0_pt, 1)[0, 0, 0, :]
        w_diffs = {}
        for B in (2, 4, 8):
            for lane in (0, B - 1):
                Sb = [_make_batch(s, B, lane, g) for s in S0_pt]
                yb = run_wide(Sb, B)[0, 0, lane, :]
                w_diffs[f"B{B}_lane{lane}"] = float((yb - ref_w).abs().max().item())
        t_nw.deallocate(True)
        ok = all(v == 0.0 for v in w_diffs.values())
        res["kernels"]["NemoChonkWideRMSNorm"] = {"max_abs": w_diffs, "bit_exact": ok}
        all_pass = all_pass and ok

        # 3. NemoChonkFusedRouter + NemoChonkBatchedExperts (E=256, L=768, I=1024, top_k=10, B in 1,2,4,8)
        E_t, L_t, I_t, K_t = 256, 768, 1024, 10
        gd0 = torch.randn(1, 1, 1, E_t + L_t, generator=g, dtype=torch.float32) * 0.5
        bias_pt = torch.randn(1, 1, 1, E_t, generator=g, dtype=torch.float32).expand(1, 1, 32, E_t).contiguous() * 0.05
        t_bias = to_dev(bias_pt)
        w1_pt = torch.randn(E_t, L_t, I_t, generator=g, dtype=torch.bfloat16) * 0.02
        w2_pt = torch.randn(E_t, I_t, L_t, generator=g, dtype=torch.bfloat16) * 0.02
        w1_b = to_bank_sharded_bfp8(dev, w1_pt, num_experts=E_t, k_dim=L_t, n_local=I_t, mesh_mapper=rep)
        w2_b = to_bank_sharded_bfp8(dev, w2_pt, num_experts=E_t, k_dim=I_t, n_local=L_t, mesh_mapper=rep)

        def run_router_and_moe(gd_pt, B_val):
            rt = NemoChonkFusedRouter(dev, num_experts=E_t, latent=L_t, top_k=K_t, rows=B_val)
            sel = to_dev(torch.zeros(1, 1, 1, rt.width, dtype=torch.int16), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mem=ttnn.L1_MEMORY_CONFIG)
            wts = to_dev(torch.zeros(1, 1, B_val, rt.width, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mem=ttnn.L1_MEMORY_CONFIG)
            lat = to_dev(torch.zeros(1, 1, B_val, L_t, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=ttnn.L1_MEMORY_CONFIG)
            tgd = to_dev(gd_pt)
            rt.run(tgd, t_bias, sel, wts, lat)
            moe = NemoChonkBatchedExperts(
                dev, w1_b, w2_b, latent=L_t, intermediate=I_t, num_experts=E_t, top_k=K_t,
                rows=B_val, math_fidelity=ttnn.MathFidelity.HiFi4, out_fp32=True,
            )
            h_buf, out_buf = moe.alloc_buffers()
            moe.run(lat, sel, wts, h_buf, out_buf)
            ttnn.synchronize_device(dev)
            sel_pt = to_cpu(sel).reshape(-1).to(torch.int64).clone()
            wts_pt = to_cpu(wts)[0, 0, :B_val, :].float().clone()
            out_pt = to_cpu(out_buf).float().clone()
            for t in (sel, wts, lat, tgd, h_buf, out_buf):
                t.deallocate(True)
            return sel_pt, wts_pt, out_pt

        def row_routing_map(sel_pt, wts_pt, lane):
            n_u = int(sel_pt[-1].item()) & 0xFFFF
            mp = {}
            for k in range(n_u):
                w_val = float(wts_pt[lane, k].item())
                if w_val != 0.0:
                    mp[int(sel_pt[k].item()) & 0xFFFF] = w_val
            return mp

        ref_sel, ref_wts, ref_moe = run_router_and_moe(gd0, 1)
        ref_rmap = row_routing_map(ref_sel, ref_wts, 0)
        rt_diffs = {}
        moe_diffs = {}
        for B in (2, 4, 8):
            for lane in (0, B - 1):
                gdb = _make_batch(gd0, B, lane, g)
                sb, wb, ob = run_router_and_moe(gdb, B)
                lmap = row_routing_map(sb, wb, lane)
                idx_exact = set(lmap.keys()) == set(ref_rmap.keys())
                wt_max = max((abs(lmap.get(k, 0.0) - ref_rmap.get(k, 0.0)) for k in set(lmap) | set(ref_rmap)), default=0.0)
                rt_diffs[f"B{B}_lane{lane}"] = {"idx_exact": idx_exact, "wt_max_abs": wt_max}
                moe_diffs[f"B{B}_lane{lane}"] = float((ob[0, 0, lane, :] - ref_moe[0, 0, 0, :]).abs().max().item())
        t_bias.deallocate(True); w1_b.deallocate(True); w2_b.deallocate(True)
        ok_rt = all(v["idx_exact"] and v["wt_max_abs"] == 0.0 for v in rt_diffs.values())
        ok_moe = all(v == 0.0 for v in moe_diffs.values())
        res["kernels"]["NemoChonkFusedRouter"] = {"diffs": rt_diffs, "bit_exact": ok_rt}
        res["kernels"]["NemoChonkBatchedExperts"] = {"max_abs": moe_diffs, "bit_exact": ok_moe}
        all_pass = all_pass and ok_rt and ok_moe

        # 4. Stock ttnn.matmul (make_1d_mcast_cfg, B in 1, 2, 4, 8)
        K_m, N_m = 3072, 1024
        xm0 = torch.randn(1, 1, 1, K_m, generator=g, dtype=torch.bfloat16)
        wm = torch.randn(1, 1, K_m, N_m, generator=g, dtype=torch.bfloat16) * 0.02
        twm = to_dev(wm, dtype=ttnn.bfloat16)
        pc_mm = make_1d_mcast_cfg(K_m, N_m)
        ck_hifi4 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        tx1 = to_dev(xm0, dtype=ttnn.bfloat16)
        ty1 = ttnn.matmul(tx1, twm, dtype=ttnn.float32, program_config=pc_mm, compute_kernel_config=ck_hifi4)
        ttnn.synchronize_device(dev)
        ref_mm = to_cpu(ty1)[0, 0, 0, :].float().clone()
        tx1.deallocate(True); ty1.deallocate(True)

        mm_diffs = {}
        for B in (2, 4, 8):
            for lane in (0, B - 1):
                xmb = _make_batch(xm0, B, lane, g)
                txb = to_dev(xmb, dtype=ttnn.bfloat16)
                tyb = ttnn.matmul(txb, twm, dtype=ttnn.float32, program_config=pc_mm, compute_kernel_config=ck_hifi4)
                ttnn.synchronize_device(dev)
                yb = to_cpu(tyb)[0, 0, lane, :].float()
                mm_diffs[f"B{B}_lane{lane}"] = float((yb - ref_mm).abs().max().item())
                txb.deallocate(True); tyb.deallocate(True)
        twm.deallocate(True)
        ok_mm = all(v == 0.0 for v in mm_diffs.values())
        res["kernels"]["stock_matmul_1d_mcast"] = {"max_abs": mm_diffs, "bit_exact": ok_mm}
        all_pass = all_pass and ok_mm

        # 5. Stock ttnn.softmax (numeric_stable=True, HiFi4/fp32, B in 1, 2, 4, 8)
        xs0 = torch.randn(1, 1, 1, 2048, generator=g, dtype=torch.float32) * 3.0
        txs1 = to_dev(xs0)
        tys1 = ttnn.softmax(txs1, dim=-1, numeric_stable=True, compute_kernel_config=ck_hifi4)
        ttnn.synchronize_device(dev)
        ref_sm = to_cpu(tys1)[0, 0, 0, :].float().clone()
        txs1.deallocate(True); tys1.deallocate(True)

        sm_diffs = {}
        for B in (2, 4, 8):
            for lane in (0, B - 1):
                xsb = _make_batch(xs0, B, lane, g)
                txsb = to_dev(xsb)
                tysb = ttnn.softmax(txsb, dim=-1, numeric_stable=True, compute_kernel_config=ck_hifi4)
                ttnn.synchronize_device(dev)
                yb = to_cpu(tysb)[0, 0, lane, :].float()
                sm_diffs[f"B{B}_lane{lane}"] = float((yb - ref_sm).abs().max().item())
                txsb.deallocate(True); tysb.deallocate(True)
        ok_sm = all(v == 0.0 for v in sm_diffs.values())
        res["kernels"]["stock_softmax_fp32"] = {"max_abs": sm_diffs, "bit_exact": ok_sm}

    res["custom_and_matmul_all_bit_exact"] = all_pass
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
