"""Step 1 card proof for N4-1 + N6: GDP WY identity-update masking (`valid_len < C_pad`).

Tests layers.0 (GDPLayerTT) on 4 chips for valid_len in {1, 13, 31, 32, 33, 63, 64} at C_pad=64,
plus continuation chunks valid_len in {1, 2, 13} after a 64-token prefix (proving prev_tile splice).
Compares:
  1. Padded WY (C_pad=64, valid_len) vs exact-length K2/K3 prefill (0.0 target on y, S, conv_packed, next-step y)
  2. Padded WY (C_pad=64, valid_len) vs FP32 CPU reference
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

from nemochonk_ref import WeightStore
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.gdp import GDPLayerTT, GDPStateTT, build_gdp_valid_masks, free_gdp_valid_masks
from ttmx.blocks.ops import make_compute_configs, rep_mapper, init_oneshot_ar_pool, deallocate_oneshot_ar_pool
from ttmx.models.nemochonk.prefill import _gdp_recurrence_fp32


def _zero_state(gdp: GDPLayerTT, st: GDPStateTT, md, rep):
    st.pos = 0
    z_S = ttnn.from_torch(torch.zeros((1, gdp.H, gdp.Dk, gdp.Dv), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    ttnn.copy_host_to_device_tensor(z_S, st.S)
    z_cp = ttnn.from_torch(torch.zeros((1, gdp.H, 96, 32), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    ttnn.copy_host_to_device_tensor(z_cp, st.conv_packed)
    if st.conv_tail3_rm is not None:
        st.conv_tail3_rm.deallocate(True)
        st.conv_tail3_rm = None


def _read_S(st: GDPStateTT) -> torch.Tensor:
    return torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st.S)], dim=0)


def _read_cp(st: GDPStateTT) -> torch.Tensor:
    return torch.cat([ttnn.to_torch(d)[0].float() for d in ttnn.get_device_tensors(st.conv_packed)], dim=0)


def _read_tail3(st: GDPStateTT) -> torch.Tensor:
    return torch.cat([ttnn.to_torch(d)[0, 0, 29:32, :].float() for d in ttnn.get_device_tensors(st.conv_tail3_rm)], dim=-1)


def _cpu_ref_gdp(gdp: GDPLayerTT, x_pt: torch.Tensor):
    """Exact FP32 CPU reference using the loaded device weights."""
    # Gather weights from device once
    if not hasattr(gdp, "_ref_wqkvg"):
        # wqkvg is [1, 1, 3072, 4608]/chip (col-sharded across 4 chips)
        gdp._ref_wqkvg = [ttnn.to_torch(d)[0, 0].float() for d in ttnn.get_device_tensors(gdp.wqkvg)]
        gdp._ref_wdb = [ttnn.to_torch(d)[0, 0].float() for d in ttnn.get_device_tensors(gdp.w_db)]
        gdp._ref_wo = [ttnn.to_torch(d)[0, 0].float() for d in ttnn.get_device_tensors(gdp.wo)]
        def _gather_cw(cw_list):
            cols = [torch.cat([ttnn.to_torch(d)[0, 0, 0, :].float() for d in ttnn.get_device_tensors(w)], dim=0) for w in cw_list]
            return torch.stack(cols, dim=1)
        gdp._ref_q_cw = _gather_cw(gdp.q_conv)
        gdp._ref_k_cw = _gather_cw(gdp.k_conv)
        gdp._ref_v_cw = _gather_cw(gdp.v_conv)
        gdp._ref_neg_exp_A = torch.cat([ttnn.to_torch(d)[0, :, 0, 0].float() for d in ttnn.get_device_tensors(gdp.neg_exp_A)], dim=0)
        gdp._ref_dt_bias = torch.cat([ttnn.to_torch(d)[0, :, 0, 0].float() for d in ttnn.get_device_tensors(gdp.dt_bias)], dim=0)
        gdp._ref_o_norm_w = torch.cat([ttnn.to_torch(d)[0, :, 0, :].float() for d in ttnn.get_device_tensors(gdp.o_norm_w)], dim=0)

    C = x_pt.shape[0]
    xf = x_pt.to(torch.bfloat16).float()
    qkvg_shards = [xf @ w for w in gdp._ref_wqkvg]
    db_shards = [xf @ w for w in gdp._ref_wdb]
    q_lin = torch.cat([s[:, 0:768] for s in qkvg_shards], dim=-1)
    k_lin = torch.cat([s[:, 768:3072] for s in qkvg_shards], dim=-1)
    v_lin = torch.cat([s[:, 3072:4224] for s in qkvg_shards], dim=-1)
    gate_lin = torch.cat([s[:, 4224:4608] for s in qkvg_shards], dim=-1)
    decay_lin = torch.cat([s[:, 0:6] for s in db_shards], dim=-1)
    beta_lin = torch.cat([s[:, 32:50] for s in db_shards], dim=-1)

    def _conv1d(x_in, w_ck):
        seq = torch.cat([torch.zeros((3, x_in.shape[1]), dtype=torch.float32), x_in], dim=0)
        out = F.conv1d(seq.T.unsqueeze(0), w_ck.unsqueeze(1), groups=x_in.shape[1]).squeeze(0).T
        return F.silu(out)

    q_c = _conv1d(q_lin, gdp._ref_q_cw)
    k_c = _conv1d(k_lin, gdp._ref_k_cw)
    v_c = _conv1d(v_lin, gdp._ref_v_cw)
    H, Dk, Dv, Nh = 24, 128, 64, 3
    q = F.normalize(q_c.view(C, H, Dk), p=2, dim=-1, eps=1e-6) * (Dk ** -0.5)
    k = F.normalize(k_c.view(C, H, Nh, Dk), p=2, dim=-1, eps=1e-6)
    v = v_c.view(C, H, Nh, Dv)
    exp_g = torch.exp(gdp._ref_neg_exp_A.unsqueeze(0) * F.softplus(decay_lin + gdp._ref_dt_bias.unsqueeze(0)))
    beta = torch.sigmoid(beta_lin.view(C, H, Nh))
    S0 = torch.zeros((H, Dk, Dv), dtype=torch.float32)
    outs, S = _gdp_recurrence_fp32(q, k, v, exp_g, beta, S0)
    gated = outs.reshape(C, H * Dv) * F.silu(gate_lin)
    gh = gated.view(C, H, Dv)
    normed = (gh * torch.rsqrt((gh * gh).mean(dim=-1, keepdim=True) + gdp.norm_eps) * gdp._ref_o_norm_w.unsqueeze(0)).reshape(C, H * Dv)
    y = sum(normed[:, c * 384 : (c + 1) * 384] @ gdp._ref_wo[c] for c in range(4))
    return y, S


def main():
    model_dir = os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/nemochonk-nano-95b")
    params = json.loads((Path(model_dir) / "params.json").read_text())
    store = WeightStore(Path(model_dir))

    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=180.0) as sess:
        md = sess.mesh_device
        init_oneshot_ar_pool(md)
        rep = rep_mapper(md)
        cfgs = make_compute_configs(md)
        gdp = GDPLayerTT(md, store, 0, params, cfgs)

        st_pad = gdp.init_state()
        st_ref = gdp.init_state()
        bufs_1 = {
            "q_c": ttnn.empty([1, 6, 1, 128], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "k_c": ttnn.empty([1, 6, 3, 128], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "v_c": ttnn.empty([1, 6, 3, 64], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG),
            "k2_out": ttnn.empty([1, 6, 1, 64], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.L1_MEMORY_CONFIG),
        }

        torch.manual_seed(1234)
        x_all = torch.randn((140, 3072), dtype=torch.bfloat16) * 0.5
        x_next = torch.randn((1, 3072), dtype=torch.bfloat16) * 0.5
        x_next_tt = ttnn.from_torch(x_next.reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        results = []
        C_pad = 64

        # 1. From pos=0: valid_len in {1, 13, 31, 32, 33, 63, 64}
        for vlen in (1, 13, 31, 32, 33, 63, 64):
            x_seq = x_all[:vlen]
            # Pad with non-zero adversarial garbage (not zeros!) to prove padding cannot leak
            x_pad = torch.cat([x_seq, torch.randn((C_pad - vlen, 3072), dtype=torch.bfloat16) * 2.0], dim=0) if vlen < C_pad else x_seq

            # A. Padded WY forward (C_pad=64, valid_len=vlen)
            _zero_state(gdp, st_pad, md, rep)
            x_pad_tt = ttnn.from_torch(x_pad.reshape(1, 1, C_pad, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            vm = build_gdp_valid_masks(md, C_pad, vlen, rep)
            y_pad_tt = gdp.forward_k2_k3_inplace(x_pad_tt, st_pad, C_pad, {}, save_snaps=False, valid_len=vlen, valid_masks=vm)
            free_gdp_valid_masks(vm)
            x_pad_tt.deallocate(True)
            y_pad = ttnn.to_torch(ttnn.get_device_tensors(y_pad_tt)[0])[0, 0, :vlen, :].float()
            y_pad_tt.deallocate(True)
            S_pad = _read_S(st_pad)
            cp_pad = _read_cp(st_pad)
            tail3_pad = _read_tail3(st_pad)
            assert st_pad.pos == vlen, f"pos mismatch: {st_pad.pos} != {vlen}"
            # Next decode step (M=1)
            yn_pad_tt = gdp.forward_k2_k3_inplace(x_next_tt, st_pad, 1, bufs_1, save_snaps=False)
            yn_pad = ttnn.to_torch(ttnn.get_device_tensors(yn_pad_tt)[0])[0, 0, 0, :].float()
            yn_pad_tt.deallocate(True)

            # B. Exact-length K2/K3 forward (M=vlen when vlen==64, else M=1 step-by-step exact recurrence)
            _zero_state(gdp, st_ref, md, rep)
            if vlen == 64:
                x_ref_tt = ttnn.from_torch(x_seq.reshape(1, 1, 64, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                y_ref_tt = gdp.forward_k2_k3_inplace(x_ref_tt, st_ref, 64, {}, save_snaps=False)
                x_ref_tt.deallocate(True)
                y_ref = ttnn.to_torch(ttnn.get_device_tensors(y_ref_tt)[0])[0, 0, :vlen, :].float()
                y_ref_tt.deallocate(True)
            else:
                y_rows = []
                for t in range(vlen):
                    xt = ttnn.from_torch(x_seq[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                    yt = gdp.forward_k2_k3_inplace(xt, st_ref, 1, bufs_1, save_snaps=False)
                    y_rows.append(ttnn.to_torch(ttnn.get_device_tensors(yt)[0])[0, 0, 0, :].float())
                    xt.deallocate(True); yt.deallocate(True)
                y_ref = torch.stack(y_rows, dim=0)
            S_ref = _read_S(st_ref)
            cp_ref = _read_cp(st_ref)
            yn_ref_tt = gdp.forward_k2_k3_inplace(x_next_tt, st_ref, 1, bufs_1, save_snaps=False)
            yn_ref = ttnn.to_torch(ttnn.get_device_tensors(yn_ref_tt)[0])[0, 0, 0, :].float()
            yn_ref_tt.deallocate(True)

            # C. Also compare against a SECOND padded run with DIFFERENT adversarial pad rows -> MUST be 0.0 bit-identical!
            x_pad2 = torch.cat([x_seq, torch.randn((C_pad - vlen, 3072), dtype=torch.bfloat16) * -3.0], dim=0) if vlen < C_pad else x_seq
            _zero_state(gdp, st_pad, md, rep)
            x_pad2_tt = ttnn.from_torch(x_pad2.reshape(1, 1, C_pad, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            vm2 = build_gdp_valid_masks(md, C_pad, vlen, rep)
            y_pad2_tt = gdp.forward_k2_k3_inplace(x_pad2_tt, st_pad, C_pad, {}, save_snaps=False, valid_len=vlen, valid_masks=vm2)
            free_gdp_valid_masks(vm2)
            x_pad2_tt.deallocate(True)
            y_pad2 = ttnn.to_torch(ttnn.get_device_tensors(y_pad2_tt)[0])[0, 0, :vlen, :].float()
            y_pad2_tt.deallocate(True)
            S_pad2 = _read_S(st_pad)
            cp_pad2 = _read_cp(st_pad)
            tail3_pad2 = _read_tail3(st_pad)
            yn_pad2_tt = gdp.forward_k2_k3_inplace(x_next_tt, st_pad, 1, bufs_1, save_snaps=False)
            yn_pad2 = ttnn.to_torch(ttnn.get_device_tensors(yn_pad2_tt)[0])[0, 0, 0, :].float()
            yn_pad2_tt.deallocate(True)

            # D. FP32 CPU reference
            y_cpu, S_cpu = _cpu_ref_gdp(gdp, x_seq)

            row = {
                "case": f"pos0_v{vlen}",
                "C_pad": C_pad,
                "valid_len": vlen,
                "pad_invariance_y": float((y_pad - y_pad2).abs().max().item()),
                "pad_invariance_S": float((S_pad - S_pad2).abs().max().item()),
                "pad_invariance_cp": float((cp_pad - cp_pad2).abs().max().item()),
                "pad_invariance_tail3": float((tail3_pad - tail3_pad2).abs().max().item()),
                "pad_invariance_next_y": float((yn_pad - yn_pad2).abs().max().item()),
                "vs_exact_k2_y_max": float((y_pad - y_ref).abs().max().item()),
                "vs_exact_k2_S_max": float((S_pad - S_ref).abs().max().item()),
                "vs_exact_k2_cp_max": float((cp_pad - cp_ref).abs().max().item()),
                "vs_exact_k2_next_y_max": float((yn_pad - yn_ref).abs().max().item()),
                "vs_cpu_ref_y_max": float((y_pad - y_cpu).abs().max().item()),
                "vs_cpu_ref_S_max": float((S_pad - S_cpu).abs().max().item()),
            }
            results.append(row)
            print(json.dumps(row), flush=True)

        # 2. Continuation after 64-token prefix: valid_len in {1, 2, 13} (tests prev_tile splice!)
        x_pre = x_all[:64]
        x_pre_tt = ttnn.from_torch(x_pre.reshape(1, 1, 64, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        for vlen in (1, 2, 13):
            x_suf = x_all[64 : 64 + vlen]
            x_pad = torch.cat([x_suf, torch.randn((C_pad - vlen, 3072), dtype=torch.bfloat16) * 2.0], dim=0)
            x_pad2 = torch.cat([x_suf, torch.randn((C_pad - vlen, 3072), dtype=torch.bfloat16) * -3.0], dim=0)

            _zero_state(gdp, st_pad, md, rep)
            yp0 = gdp.forward_k2_k3_inplace(x_pre_tt, st_pad, 64, {}, save_snaps=False); yp0.deallocate(True)
            xp_tt = ttnn.from_torch(x_pad.reshape(1, 1, C_pad, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            vm = build_gdp_valid_masks(md, C_pad, vlen, rep)
            y_pad_tt = gdp.forward_k2_k3_inplace(xp_tt, st_pad, C_pad, {}, save_snaps=False, valid_len=vlen, valid_masks=vm)
            free_gdp_valid_masks(vm); xp_tt.deallocate(True)
            y_pad = ttnn.to_torch(ttnn.get_device_tensors(y_pad_tt)[0])[0, 0, :vlen, :].float(); y_pad_tt.deallocate(True)
            S_pad = _read_S(st_pad); cp_pad = _read_cp(st_pad); tail3_pad = _read_tail3(st_pad)
            yn_pad_tt = gdp.forward_k2_k3_inplace(x_next_tt, st_pad, 1, bufs_1, save_snaps=False)
            yn_pad = ttnn.to_torch(ttnn.get_device_tensors(yn_pad_tt)[0])[0, 0, 0, :].float(); yn_pad_tt.deallocate(True)

            # Second padded run with different adversarial padding
            _zero_state(gdp, st_pad, md, rep)
            yp0 = gdp.forward_k2_k3_inplace(x_pre_tt, st_pad, 64, {}, save_snaps=False); yp0.deallocate(True)
            xp2_tt = ttnn.from_torch(x_pad2.reshape(1, 1, C_pad, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            vm2 = build_gdp_valid_masks(md, C_pad, vlen, rep)
            y_pad2_tt = gdp.forward_k2_k3_inplace(xp2_tt, st_pad, C_pad, {}, save_snaps=False, valid_len=vlen, valid_masks=vm2)
            free_gdp_valid_masks(vm2); xp2_tt.deallocate(True)
            y_pad2 = ttnn.to_torch(ttnn.get_device_tensors(y_pad2_tt)[0])[0, 0, :vlen, :].float(); y_pad2_tt.deallocate(True)
            S_pad2 = _read_S(st_pad); cp_pad2 = _read_cp(st_pad); tail3_pad2 = _read_tail3(st_pad)
            yn_pad2_tt = gdp.forward_k2_k3_inplace(x_next_tt, st_pad, 1, bufs_1, save_snaps=False)
            yn_pad2 = ttnn.to_torch(ttnn.get_device_tensors(yn_pad2_tt)[0])[0, 0, 0, :].float(); yn_pad2_tt.deallocate(True)

            # Exact reference: 64-chunk + vlen step-by-step K2
            _zero_state(gdp, st_ref, md, rep)
            yr0 = gdp.forward_k2_k3_inplace(x_pre_tt, st_ref, 64, {}, save_snaps=False); yr0.deallocate(True)
            y_rows = []
            for t in range(vlen):
                xt = ttnn.from_torch(x_suf[t : t + 1].reshape(1, 1, 1, 3072), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
                yt = gdp.forward_k2_k3_inplace(xt, st_ref, 1, bufs_1, save_snaps=False)
                y_rows.append(ttnn.to_torch(ttnn.get_device_tensors(yt)[0])[0, 0, 0, :].float())
                xt.deallocate(True); yt.deallocate(True)
            y_ref = torch.stack(y_rows, dim=0)
            S_ref = _read_S(st_ref); cp_ref = _read_cp(st_ref)
            yn_ref_tt = gdp.forward_k2_k3_inplace(x_next_tt, st_ref, 1, bufs_1, save_snaps=False)
            yn_ref = ttnn.to_torch(ttnn.get_device_tensors(yn_ref_tt)[0])[0, 0, 0, :].float(); yn_ref_tt.deallocate(True)

            y_cpu, S_cpu = _cpu_ref_gdp(gdp, x_all[: 64 + vlen])
            row = {
                "case": f"pos64_v{vlen}",
                "C_pad": C_pad,
                "valid_len": vlen,
                "pad_invariance_y": float((y_pad - y_pad2).abs().max().item()),
                "pad_invariance_S": float((S_pad - S_pad2).abs().max().item()),
                "pad_invariance_cp": float((cp_pad - cp_pad2).abs().max().item()),
                "pad_invariance_tail3": float((tail3_pad - tail3_pad2).abs().max().item()),
                "pad_invariance_next_y": float((yn_pad - yn_pad2).abs().max().item()),
                "vs_exact_k2_y_max": float((y_pad - y_ref).abs().max().item()),
                "vs_exact_k2_S_max": float((S_pad - S_ref).abs().max().item()),
                "vs_exact_k2_cp_max": float((cp_pad - cp_ref).abs().max().item()),
                "vs_exact_k2_next_y_max": float((yn_pad - yn_ref).abs().max().item()),
                "vs_cpu_ref_y_max": float((y_pad - y_cpu[64:]).abs().max().item()),
                "vs_cpu_ref_S_max": float((S_pad - S_cpu).abs().max().item()),
            }
            results.append(row)
            print(json.dumps(row), flush=True)

        x_pre_tt.deallocate(True)
        x_next_tt.deallocate(True)
        out_path = Path("/home/ttuser/work/nemochonk-n4/raw/n4_gdp_valid_len_proof.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        all_pad_inv = all(
            r["pad_invariance_y"] == 0.0
            and r["pad_invariance_S"] == 0.0
            and r["pad_invariance_cp"] == 0.0
            and r["pad_invariance_tail3"] == 0.0
            and r["pad_invariance_next_y"] == 0.0
            for r in results
        )
        out_path.write_text(json.dumps({"all_pad_invariance_zero": all_pad_inv, "rows": results}, indent=2))
        print(f"DONE all_pad_invariance_zero={all_pad_inv}", flush=True)
        assert all_pad_inv, "Pad invariance failed!"


if __name__ == "__main__":
    main()
