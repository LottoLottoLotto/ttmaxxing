"""S6-MoE 1-Chip Pre-Flight:
  1. NemoChonkFusedRouter (M=1, M=4) vs PyTorch exact sigmoid_bias_topk + RNE BF16 lat
  2. NemoChonkBatchedExperts(out_fp32=True) (M=1, M=4) vs PyTorch FP32 reference
  3. Zero-concat su_in (cr2_k -> tiles 0..31, rnorm_k -> tiles 32..55) + linear(su_in, w_su)
  4. Traced 1-chip latency comparison: old 14-op MoE vs new 8-op S6-MoE (M=1 and M=4).
"""
from __future__ import annotations

import json
import time

import torch
import ttnn

from nemochonk_ref import clamped_relu2, rms_norm, sigmoid_bias_topk
from nemochonk_tt.d2_wide import NemoChonkWideRMSNorm
from nemochonk_tt.d3_ops import NemoChonkClampedRelu2
from nemochonk_tt.k1_moe import (
    NemoChonkBatchedExperts,
    NemoChonkFusedRouter,
    NemoChonkTopKRouting,
    to_bank_sharded_bfp8,
)
from nemochonk_tt.lifecycle import SingleDeviceSession
from nemochonk_tt.ops import make_1d_mcast_cfg, make_compute_configs


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    return float(torch.corrcoef(torch.stack([af, bf]))[0, 1].item())


def main():
    torch.manual_seed(42)
    results = {}
    with SingleDeviceSession(deadline_s=90, trace_region_size=8 * 1024 * 1024) as sess:
        dev = sess.device
        cfgs = make_compute_configs(dev)
        cfg = cfgs["hifi4_fp32"]

        # 1. Test NemoChonkFusedRouter (M=1, M=4)
        bias = torch.randn(512, dtype=torch.float32) * 0.1
        bias32_tt = ttnn.from_torch(
            bias.view(1, 1, 1, 512).expand(1, 1, 32, 512).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        results["router"] = {}
        for M in (1, 4):
            gd_pt = torch.randn(M, 1280, dtype=torch.float32) * 0.5
            gd_tt = ttnn.from_torch(
                gd_pt.view(1, 1, M, 1280),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            rf = NemoChonkFusedRouter(dev, num_experts=512, latent=768, top_k=10, rows=M, routed_scale=3.16)
            sel_tt = ttnn.empty([1, 1, 1, rf.width], dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            wt_tt = ttnn.empty([1, 1, M, rf.width], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            lat_tt = ttnn.empty([1, 1, M, 768], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            rf.run(gd_tt, bias32_tt, sel_tt, wt_tt, lat_tt)
            ttnn.synchronize_device(dev)

            sel_out = ttnn.to_torch(sel_tt)[0, 0, 0].to(torch.int32)
            wt_out = ttnn.to_torch(wt_tt)[0, 0, :M].float()
            lat_out = ttnn.to_torch(lat_tt)[0, 0, :M, :768]

            # Reference
            ref_ids, ref_wts = sigmoid_bias_topk(gd_pt[:, :512], bias, topk=10, routed_scale=3.16)
            ref_union = sorted(set(ref_ids.flatten().tolist()))
            cnt = int(sel_out[-1].item())
            got_union = sel_out[:cnt].tolist()
            ids_exact = (got_union == ref_union)
            ref_wt_mat = torch.zeros(M, rf.width, dtype=torch.float32)
            pos_map = {eid: i for i, eid in enumerate(ref_union)}
            for r in range(M):
                for k in range(10):
                    ref_wt_mat[r, pos_map[int(ref_ids[r, k])]] = ref_wts[r, k]
            wt_max_abs = float((wt_out - ref_wt_mat.bfloat16().float()).abs().max().item())
            lat_ref = gd_pt[:, 512:].to(torch.bfloat16)
            lat_max_abs = float((lat_out.float() - lat_ref.float()).abs().max().item())
            results["router"][f"M{M}"] = {
                "ids_exact": ids_exact,
                "count": cnt,
                "wt_max_abs": wt_max_abs,
                "lat_max_abs": lat_max_abs,
            }
            print(f"[Router M={M}] ids_exact={ids_exact} cnt={cnt} wt_max={wt_max_abs:.6f} lat_max={lat_max_abs:.6f}")
            assert ids_exact and wt_max_abs < 0.02 and lat_max_abs == 0.0, results["router"][f"M{M}"]

        # 2. Test NemoChonkBatchedExperts(out_fp32=True) (M=1, M=4)
        E_test = 32
        w1_pt = torch.randn(E_test, 768, 1024, dtype=torch.float32) * 0.02
        w2_pt = torch.randn(E_test, 1024, 768, dtype=torch.float32) * 0.02
        w1_bank = to_bank_sharded_bfp8(dev, w1_pt, num_experts=E_test, k_dim=768, n_local=1024)
        w2_bank = to_bank_sharded_bfp8(dev, w2_pt, num_experts=E_test, k_dim=1024, n_local=768)
        results["experts_fp32"] = {}
        for M in (1, 4):
            e_fp32 = NemoChonkBatchedExperts(
                dev, w1_bank, w2_bank, latent=768, intermediate=1024, num_experts=E_test, top_k=4,
                rows=M, up_splits=3 if M > 1 else 2, down_splits=None, out_fp32=True,
            )
            h_b, out_b = e_fp32.alloc_buffers()
            assert out_b.dtype == ttnn.float32
            x_pt = torch.randn(M, 768, dtype=torch.bfloat16)
            x_tt = ttnn.from_torch(x_pt.view(1, 1, M, 768), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            sel_pt = torch.zeros(1, 1, 1, e_fp32.metadata_width, dtype=torch.int16)
            wt_pt = torch.zeros(1, 1, M, e_fp32.metadata_width, dtype=torch.bfloat16)
            chosen = [1, 5, 11, 27]
            for i, c in enumerate(chosen):
                sel_pt[0, 0, 0, i] = c
            sel_pt[0, 0, 0, -1] = len(chosen)
            for r in range(M):
                for i in range(len(chosen)):
                    wt_pt[0, 0, r, i] = float(0.25 * (i + 1) / (r + 1))
            sel_tt = ttnn.from_torch(sel_pt.view(torch.uint16), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            wt_tt = ttnn.from_torch(wt_pt, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            e_fp32.run(x_tt, sel_tt, wt_tt, h_b, out_b)
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out_b)[0, 0, :M, :768].float()

            ref = torch.zeros(M, 768, dtype=torch.float32)
            for r in range(M):
                for i, c in enumerate(chosen):
                    h_r = clamped_relu2(x_pt[r].float() @ w1_pt[c], 16.0)
                    ref[r] += float(wt_pt[0, 0, r, i]) * (h_r @ w2_pt[c])
            p = pcc(got, ref)
            ma = float((got - ref).abs().max().item())
            results["experts_fp32"][f"M{M}"] = {"pcc": p, "max_abs": ma}
            print(f"[Experts FP32 M={M}] pcc={p:.7f} max_abs={ma:.6f}")
            assert p > 0.999, results["experts_fp32"][f"M{M}"]

        # 3. Test zero-concat su_in (cr2_k -> 0..31, rnorm_k -> 32..55) + linear(su_in, w_su)
        sh_w2_pt = torch.randn(1024, 3072, dtype=torch.bfloat16) * 0.02
        up_q4_pt = torch.randn(768, 3072, dtype=torch.bfloat16) * 0.02
        w_su_pt = torch.cat([sh_w2_pt, up_q4_pt], dim=0)
        sh_w2_tt = ttnn.from_torch(sh_w2_pt.view(1, 1, 1024, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        up_q4_tt = ttnn.from_torch(up_q4_pt.view(1, 1, 768, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        w_su_tt = ttnn.from_torch(w_su_pt.view(1, 1, 1792, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rn_w_pt = torch.ones(768, dtype=torch.float32) + torch.randn(768) * 0.1
        rn_w_tt = ttnn.from_torch(rn_w_pt.view(1, 1, 1, 768).expand(1, 1, 32, 768).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        pc_sh2 = make_1d_mcast_cfg(1024, 3072)
        pc_up = make_1d_mcast_cfg(768, 3072)
        pc_su = make_1d_mcast_cfg(1792, 3072)

        results["w_su"] = {}
        for M in (1, 4):
            sh_h_pt = torch.randn(M, 1024, dtype=torch.float32) * 2.0
            rl_pt = torch.randn(M, 768, dtype=torch.float32) * 1.0
            sh_h_tt = ttnn.from_torch(sh_h_pt.view(1, 1, M, 1024), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            rl_tt = ttnn.from_torch(rl_pt.view(1, 1, M, 768), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

            cr2_fp32 = NemoChonkClampedRelu2(dev, dim=1024, clamp_scale=16.0, grid_x=8, grid_y=4, out_fp32=True)
            rn_fp32 = NemoChonkWideRMSNorm(dev, dim=768, rows=M, do_write=False, num_outs=1, eps=1e-5, grid_x=8, grid_y=3, out_fp32=True)
            su_in = ttnn.empty([1, 1, M, 1792], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            cr2_fp32.run(sh_h_tt, su_in, out_tile_offset=0)
            rn_fp32.run([rl_tt, rl_tt, rl_tt], rn_w_tt, su_in, (1.0, 0.0, 0.0), out0_tile_offset=32)
            comb_fused = ttnn.linear(su_in, w_su_tt, dtype=ttnn.float32, program_config=pc_su, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            ttnn.synchronize_device(dev)

            got = ttnn.to_torch(comb_fused)[0, 0, :M, :3072].float()
            ref = clamped_relu2(sh_h_pt, 16.0) @ sh_w2_pt.float() + rms_norm(rl_pt, rn_w_pt, 1e-5) @ up_q4_pt.float()
            p = pcc(got, ref)
            ma = float((got - ref).abs().max().item())
            results["w_su"][f"M{M}"] = {"pcc": p, "max_abs": ma}
            print(f"[w_su zero-concat M={M}] pcc={p:.7f} max_abs={ma:.6f}")
            assert p > 0.99999, results["w_su"][f"M{M}"]

        # 4. Traced 1-chip latency comparison (old vs new, no all-reduces)
        sh_w1_tt = ttnn.from_torch(torch.randn(1, 1, 3072, 1024, dtype=torch.bfloat16) * 0.02, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gate_w_tt = ttnn.from_torch(torch.randn(1, 1, 3072, 512, dtype=torch.bfloat16) * 0.02, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        down_w_tt = ttnn.from_torch(torch.randn(1, 1, 3072, 768, dtype=torch.bfloat16) * 0.02, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        w_gd_tt = ttnn.from_torch(torch.randn(1, 1, 3072, 1280, dtype=torch.bfloat16) * 0.02, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        bias1_tt = ttnn.from_torch(bias.view(1, 1, 1, 512), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        pc_sh1 = make_1d_mcast_cfg(3072, 1024)
        pc_gate = make_1d_mcast_cfg(3072, 512)
        pc_down = make_1d_mcast_cfg(3072, 768)
        pc_gd = make_1d_mcast_cfg(3072, 1280)

        results["bench_us"] = {}
        for M in (1, 4):
            ffn_in = ttnn.from_torch(torch.randn(1, 1, M, 3072, dtype=torch.float32) * 0.1, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            sc_in = ttnn.from_torch(torch.randn(1, 1, M, 3072, dtype=torch.float32) * 0.1, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

            # Old buffers
            r_old = NemoChonkTopKRouting(dev, num_experts=512, top_k=10, rows=M, routed_scale=3.16)
            sel_o, rw_o = r_old.alloc_outputs()
            scores_o = ttnn.empty([1, 1, M, 512], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            keys_o = ttnn.empty([1, 1, M, 512], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            sh_a_o = ttnn.empty([1, 1, M, 1024], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            r_norm_o = ttnn.empty([1, 1, M, 768], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            e_out_bf16 = ttnn.empty([1, 1, M, 768], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            cr2_o = NemoChonkClampedRelu2(dev, dim=1024, clamp_scale=16.0, grid_x=8, grid_y=4, out_fp32=False)
            rn_o = NemoChonkWideRMSNorm(dev, dim=768, rows=M, do_write=False, num_outs=1, eps=1e-5, grid_x=8, grid_y=3, out_fp32=True)

            def _old_step():
                sh_h = ttnn.linear(ffn_in, sh_w1_tt, dtype=ttnn.float32, program_config=pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                cr2_o.run(sh_h, sh_a_o); sh_h.deallocate(False)
                sh_p = ttnn.linear(sh_a_o, sh_w2_tt, dtype=ttnn.float32, program_config=pc_sh2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                lg = ttnn.linear(sc_in, gate_w_tt, dtype=ttnn.float32, program_config=pc_gate, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                ttnn.sigmoid(lg, output_tensor=scores_o); lg.deallocate(True)
                ttnn.add(scores_o, bias1_tt, output_tensor=keys_o)
                r_old.run(keys_o, scores_o, sel_o, rw_o)
                lat = ttnn.linear(sc_in, down_w_tt, dtype=ttnn.bfloat16, program_config=pc_down, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                lat.deallocate(True)
                rl_f = ttnn.typecast(e_out_bf16, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
                rn_o.run([rl_f, rl_f, rl_f], rn_w_tt, r_norm_o, (1.0, 0.0, 0.0)); rl_f.deallocate(False)
                rq4 = ttnn.linear(r_norm_o, up_q4_tt, dtype=ttnn.float32, program_config=pc_up, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                comb = ttnn.add(sh_p, rq4, memory_config=ttnn.L1_MEMORY_CONFIG)
                sh_p.deallocate(True); rq4.deallocate(True); comb.deallocate(True)

            # New buffers
            rf_n = NemoChonkFusedRouter(dev, num_experts=512, latent=768, top_k=10, rows=M, routed_scale=3.16)
            lat_n = ttnn.empty([1, 1, M, 768], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            su_in_n = ttnn.empty([1, 1, M, 1792], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            e_out_fp32 = ttnn.empty([1, 1, M, 768], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            cr2_n = NemoChonkClampedRelu2(dev, dim=1024, clamp_scale=16.0, grid_x=8, grid_y=4, out_fp32=True)
            rn_n = NemoChonkWideRMSNorm(dev, dim=768, rows=M, do_write=False, num_outs=1, eps=1e-5, grid_x=8, grid_y=3, out_fp32=True)

            def _new_step():
                sh_h = ttnn.linear(ffn_in, sh_w1_tt, dtype=ttnn.float32, program_config=pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                cr2_n.run(sh_h, su_in_n, out_tile_offset=0); sh_h.deallocate(False)
                gd = ttnn.linear(sc_in, w_gd_tt, dtype=ttnn.float32, program_config=pc_gd, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                rf_n.run(gd, bias32_tt, sel_o, rw_o, lat_n); gd.deallocate(False)
                rn_n.run([e_out_fp32, e_out_fp32, e_out_fp32], rn_w_tt, su_in_n, (1.0, 0.0, 0.0), out0_tile_offset=32)
                comb = ttnn.linear(su_in_n, w_su_tt, dtype=ttnn.float32, program_config=pc_su, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                comb.deallocate(True)

            _old_step(); _new_step(); ttnn.synchronize_device(dev)
            nm_o, nm_n = f"old_M{M}", f"new_M{M}"
            with sess.capture_trace(nm_o):
                _old_step()
            with sess.capture_trace(nm_n):
                _new_step()
            N_IT = 50
            for _ in range(5):
                sess.execute_trace(nm_o, blocking=False)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(N_IT):
                sess.execute_trace(nm_o, blocking=False)
            ttnn.synchronize_device(dev)
            old_us = (time.perf_counter() - t0) * 1e6 / N_IT

            for _ in range(5):
                sess.execute_trace(nm_n, blocking=False)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(N_IT):
                sess.execute_trace(nm_n, blocking=False)
            ttnn.synchronize_device(dev)
            new_us = (time.perf_counter() - t0) * 1e6 / N_IT

            sess.release_trace(nm_o)
            sess.release_trace(nm_n)
            results["bench_us"][f"M{M}"] = {
                "old_glue_us": round(old_us, 2),
                "new_glue_us": round(new_us, 2),
                "saved_us": round(old_us - new_us, 2),
                "saved_28L_ms": round((old_us - new_us) * 28 / 1000.0, 2),
            }
            print(f"[Glue Bench M={M}] old={old_us:.2f} us -> new={new_us:.2f} us (saved {old_us - new_us:.2f} us/L = {(old_us - new_us)*28/1000:.2f} ms/tok!)")

    with open("/home/ttuser/work/nemochonk/raw/s6_moe_1chip_pf.json", "w") as f:
        json.dump(results, f, indent=2)
    print("S6-MoE 1-chip preflight PASS!")


if __name__ == "__main__":
    main()
