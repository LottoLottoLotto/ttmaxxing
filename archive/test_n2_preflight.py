"""N2 Pre-Flight: Test every new stock-ttnn op / op-configuration on a TINY config (1 layer, small dims, T=8)
before any model-scale run. Zero custom kernels, zero generic_op, zero overlay; internal deadline 90s.
"""
from __future__ import annotations

import json
import torch
import torch.nn.functional as F
import ttnn
from glimmer_tt.lifecycle import DeviceSession
from nemochonk_ref import clamped_relu2, wide_read, wide_write


def main():
    results = {}
    with DeviceSession(
        fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
        num_command_queues=2,
        trace_region_size=32 * 1024 * 1024,
        deadline_s=90,
    ) as sess:
        rep = ttnn.ReplicateTensorToMesh(sess.mesh_device)
        fp32_cfg = ttnn.init_device_compute_kernel_config(
            sess.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        torch.manual_seed(0)

        # 1. Wide residual (3 FP32 streams, D=128)
        r_h = [torch.randn((1, 1, 32, 128), dtype=torch.float32) for _ in range(3)]
        u_h = torch.randn((1, 1, 32, 128), dtype=torch.float32)
        rl = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32)
        wl = torch.tensor([-2.0, -1.5, -2.5], dtype=torch.float32)
        retl = torch.tensor([3.0, 2.5, 4.0], dtype=torch.float32)
        # CPU ref
        st_ref = torch.stack([x[0, 0] for x in r_h], dim=1)  # [32, 3, 128]
        mix_ref = wide_read(st_ref, rl)
        st_ref2 = wide_write(st_ref, u_h[0, 0], wl, retl, max_forget=0.1)
        # TT stock ops
        r_tt = [ttnn.from_torch(x, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for x in r_h]
        u_tt = ttnn.from_torch(u_h, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        facs = torch.sigmoid(rl).tolist()
        ws = (2.0 * torch.sigmoid(wl)).tolist()
        rets = (1.0 - 0.1 * torch.sigmoid(-retl)).tolist()
        m0 = ttnn.mul(r_tt[0], facs[0])
        m1 = ttnn.mul(r_tt[1], facs[1])
        m2 = ttnn.mul(r_tt[2], facs[2])
        m01 = ttnn.add(m0, m1)
        mix_tt = ttnn.add(m01, m2)
        mix_got = ttnn.to_torch(ttnn.get_device_tensors(mix_tt)[0])[0, 0]
        wr_err = float((mix_got - mix_ref).abs().max().item())
        w_errs = []
        for i in range(3):
            a = ttnn.mul(r_tt[i], rets[i])
            b = ttnn.mul(u_tt, ws[i])
            out_i = ttnn.add(a, b)
            got_i = ttnn.to_torch(ttnn.get_device_tensors(out_i)[0])[0, 0]
            w_errs.append(float((got_i - st_ref2[:, i, :]).abs().max().item()))
            a.deallocate(True); b.deallocate(True); out_i.deallocate(True)
        for t in r_tt + [u_tt, m0, m1, m2, m01, mix_tt]:
            t.deallocate(True)
        results["wide_residual_fp32"] = {"read_max_abs": round(wr_err, 7), "write_max_abs": round(max(w_errs), 7)}
        print("  [1] wide_residual_fp32:", results["wide_residual_fp32"], flush=True)

        # 2. Clamped squared-ReLU (stock ops)
        x_h = torch.randn((1, 1, 32, 128), dtype=torch.float32) * 10.0
        y_ref = clamped_relu2(x_h, 16.0)
        x_tt = ttnn.from_torch(x_h, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        t1 = ttnn.mul(x_tt, 1.0 / 16.0)
        t2 = ttnn.tanh(t1, fast_and_approximate_mode=False)
        t3 = ttnn.mul(t2, 16.0)
        t4 = ttnn.relu(t3)
        t5 = ttnn.square(t4)
        y_got = ttnn.to_torch(ttnn.get_device_tensors(t5)[0])
        c_err = float((y_got - y_ref).abs().max().item())
        for t in (x_tt, t1, t2, t3, t4, t5):
            t.deallocate(True)
        results["clamped_relu2_fp32"] = {"max_abs": round(c_err, 6)}
        print("  [2] clamped_relu2_fp32:", results["clamped_relu2_fp32"], flush=True)

        # 3. GDP FP32 state update (1 step, 6 heads, [128, 64] state, 3 Householder updates)
        H, Dk, Dv = 6, 128, 64
        S_h = torch.randn((1, H, Dk, Dv), dtype=torch.float32) * 0.1
        k_h = F.normalize(torch.randn((1, H, 32, Dk), dtype=torch.float32), p=2, dim=-1)
        v_h = torch.randn((1, H, 32, Dv), dtype=torch.float32) * 0.1
        q_h = F.normalize(torch.randn((1, H, 32, Dk), dtype=torch.float32), p=2, dim=-1) * (Dk ** -0.5)
        # Only row 0 active for M=1 decode
        k_h[:, :, 1:, :] = 0.0; v_h[:, :, 1:, :] = 0.0; q_h[:, :, 1:, :] = 0.0
        beta_val = 0.35
        exp_g_val = 0.95
        # CPU ref
        S_ref = S_h * exp_g_val
        v_pred_ref = torch.matmul(k_h[:, :, :1, :], S_ref)  # [1, H, 1, Dv]
        delta_ref = beta_val * (v_h[:, :, :1, :] - v_pred_ref)
        S_ref = S_ref + torch.matmul(k_h[:, :, :1, :].transpose(-2, -1), delta_ref)
        o_ref = torch.matmul(q_h[:, :, :1, :], S_ref)
        # TT stock ops (FP32)
        S_tt = ttnn.from_torch(S_h, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        k_tt = ttnn.from_torch(k_h, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        v_tt = ttnn.from_torch(v_h, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        q_tt = ttnn.from_torch(q_h, device=sess.mesh_device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        S_dec = ttnn.mul(S_tt, exp_g_val)
        vp = ttnn.matmul(k_tt, S_dec, compute_kernel_config=fp32_cfg)  # [1, H, 32, Dv]
        err = ttnn.sub(v_tt, vp)
        delt = ttnn.mul(err, beta_val)
        kt = ttnn.transpose(k_tt, -2, -1)  # [1, H, Dk, 32]
        upd = ttnn.matmul(kt, delt, compute_kernel_config=fp32_cfg)  # [1, H, Dk, Dv]
        S_new = ttnn.add(S_dec, upd)
        o_tt = ttnn.matmul(q_tt, S_new, compute_kernel_config=fp32_cfg)
        S_got = ttnn.to_torch(ttnn.get_device_tensors(S_new)[0])
        o_got = ttnn.to_torch(ttnn.get_device_tensors(o_tt)[0])[:, :, :1, :]
        s_err = float((S_got - S_ref).abs().max().item())
        o_err = float((o_got - o_ref).abs().max().item())
        for t in (S_tt, k_tt, v_tt, q_tt, S_dec, vp, err, delt, kt, upd, S_new, o_tt):
            t.deallocate(True)
        results["gdp_state_update_fp32"] = {"state_max_abs": round(s_err, 7), "out_max_abs": round(o_err, 7)}
        print("  [3] gdp_state_update_fp32:", results["gdp_state_update_fp32"], flush=True)

        # 4. DSA MQA with head_dim=256 (n_q=4/chip, n_kv=1, paged_scaled_dot_product_attention_decode)
        k_cache_h = torch.randn((4, 1, 64, 256), dtype=torch.bfloat16) * 0.1
        v_cache_h = torch.randn((4, 1, 64, 256), dtype=torch.bfloat16) * 0.1
        q_dsa_h = torch.randn((1, 1, 4, 256), dtype=torch.bfloat16) * 0.1
        k_cache = ttnn.from_torch(k_cache_h, device=sess.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        v_cache = ttnn.from_torch(v_cache_h, device=sess.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        q_dsa = ttnn.from_torch(q_dsa_h, device=sess.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        pt = ttnn.from_torch(torch.arange(4, dtype=torch.int32).reshape(1, 4), device=sess.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cp = ttnn.from_torch(torch.tensor([31], dtype=torch.int32), device=sess.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        try:
            sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(4, 1), q_chunk_size=32, k_chunk_size=64, exp_approx_mode=False)
            o_dsa = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_dsa, k_cache, v_cache, cur_pos_tensor=cp, page_table_tensor=pt,
                scale=256 ** -0.5, program_config=sdpa_pc, compute_kernel_config=fp32_cfg,
            )
            o_dsa_got = ttnn.to_torch(ttnn.get_device_tensors(o_dsa)[0])[0, 0, :4, :].float()
            o_dsa.deallocate(True)
            # CPU ref
            kf = k_cache_h[0, 0, :32, :].float()
            vf = v_cache_h[0, 0, :32, :].float()
            qf = q_dsa_h[0, 0, :4, :].float()
            o_dsa_ref = torch.softmax((qf @ kf.T) * (256 ** -0.5), dim=-1) @ vf
            dsa_err = float((o_dsa_got - o_dsa_ref).abs().max().item())
            results["dsa_mqa_head256"] = {"supported": True, "max_abs": round(dsa_err, 6)}
        except RuntimeError as e:
            results["dsa_mqa_head256"] = {"supported": False, "error": str(e)[:160]}
        for t in (k_cache, v_cache, q_dsa, pt, cp):
            t.deallocate(True)
        print("  [4] dsa_mqa_head256:", results["dsa_mqa_head256"], flush=True)

    with open("/workspace/nemochonk/raw/n2_preflight.json", "w") as f:
        json.dump(results, f, indent=2)
    print("N2_PREFLIGHT: DONE", flush=True)


if __name__ == "__main__":
    main()
