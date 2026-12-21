"""Synchronized per-op breakdown of 1 GDP layer at C=2048 (to pinpoint the 45.18 ms)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.blocks.gdp import _l2_normalize_fp32
from ttmx.blocks.gdp_wy_prefill import _get_wy_constants, gdp_wy_recurrence_pure_device
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.ops import all_reduce_tp, exact_rmsnorm

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")


def sync_t(md, fn):
    ttnn.synchronize_device(md)
    t0 = time.perf_counter()
    r = fn()
    ttnn.synchronize_device(md)
    return r, (time.perf_counter() - t0) * 1000.0


def main():
    with DeviceSession(deadline_s=120) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        model = NemoChonkModelTT(
            md, MODEL_DIR, max_seq_len=8192, use_k1=True,
            cache_dir="/home/ttuser/work/scratch/nemochonk_tt_cache",
            k1_cache_dir="/home/ttuser/work/scratch/nemochonk_k1_cache",
        )
        states = model.init_states()
        C = 2048
        x_bf16 = ttnn.from_torch(torch.randn((1, 1, C, 3072), dtype=torch.bfloat16) * 0.1, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        gdp0 = model.mixers[0]
        state = states[0]
        bufs = {
            "q_c": ttnn.from_torch(torch.zeros((1, 6, C, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            "k_c": ttnn.from_torch(torch.zeros((1, 6, C * 3, 128), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            "v_c": ttnn.from_torch(torch.zeros((1, 6, C * 3, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            "k2_out": ttnn.from_torch(torch.zeros((1, 6, C, 64), dtype=torch.float32), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
        }

        def run_gdp_timed(wy_B: int):
            cfg = gdp0.cfgs["hifi4_fp32"]
            t = {}
            qkvgdb, t["wqkvgdb_ms"] = sync_t(md, lambda: ttnn.linear(x_bf16, gdp0.wqkvgdb, dtype=ttnn.float32, compute_kernel_config=cfg))

            def s_slices():
                g_M = ttnn.slice(qkvgdb, [0, 0, 0, 4224], [1, 1, C, 4608])
                g_s_M = ttnn.silu(g_M); g_M.deallocate(True)
                db = ttnn.slice(qkvgdb, [0, 0, 0, 4608], [1, 1, C, 4672])
                return g_s_M, db
            (g_s_M, db), t["gate_db_slice_ms"] = sync_t(md, s_slices)

            _, t["k2_conv_ms"] = sync_t(md, lambda: gdp0.get_k2_conv(C, save_snaps=False).run(
                qkvgdb, gdp0.conv_w_k2, state.conv_packed, bufs["q_c"], bufs["k_c"], bufs["v_c"], None
            ))
            qkvgdb.deallocate(True)

            def s_l2_db():
                q_n = _l2_normalize_fp32(bufs["q_c"], eps=1e-6, scale=gdp0.q_scale)
                k_n = _l2_normalize_fp32(bufs["k_c"], eps=1e-6, scale=1.0)
                decay_M = ttnn.slice(db, [0, 0, 0, 0], [1, 1, C, gdp0.H])
                d_m = ttnn.reshape(decay_M, (1, C, gdp0.H, 1)); decay_M.deallocate(False)
                d_hm = ttnn.transpose(d_m, 1, 2); d_m.deallocate(False)
                dpb = ttnn.add(d_hm, gdp0.dt_bias); d_hm.deallocate(False)
                sp = ttnn.softplus(dpb); dpb.deallocate(False)
                g_m = ttnn.mul(gdp0.neg_exp_A, sp); sp.deallocate(False)
                beta_M = ttnn.slice(db, [0, 0, 0, 32], [1, 1, C, 32 + gdp0.H * gdp0.Nh])
                db.deallocate(True)
                b_sig_M = ttnn.sigmoid(beta_M); beta_M.deallocate(False)
                b_m3 = ttnn.reshape(b_sig_M, (1, C, gdp0.H, gdp0.Nh)); b_sig_M.deallocate(False)
                b_hm3 = ttnn.transpose(b_m3, 1, 2); b_m3.deallocate(False)
                b_all_M = ttnn.reshape(b_hm3, (1, gdp0.H, C * gdp0.Nh, 1)); b_hm3.deallocate(False)
                return q_n, k_n, g_m, b_all_M
            (q_n, k_n, g_m, b_all_M), t["l2_decay_beta_ms"] = sync_t(md, s_l2_db)

            o_wy, t[f"wy_B{wy_B}_ms"] = sync_t(md, lambda: gdp_wy_recurrence_pure_device(
                q_n, k_n, bufs["v_c"], g_m, b_all_M, state.S, gdp0.cfgs["hifi2_fp32"],
                H_local=gdp0.H, Dk=gdp0.Dk, Dv=gdp0.Dv, B=wy_B, Nh=gdp0.Nh, rep_mapper=rep,
            ))
            q_n.deallocate(True); k_n.deallocate(True); g_m.deallocate(True); b_all_M.deallocate(True)

            def s_out():
                o_mh = ttnn.transpose(o_wy, 1, 2); o_wy.deallocate(True)
                o_cat = ttnn.reshape(o_mh, (1, 1, C, gdp0.H * gdp0.Dv)); o_mh.deallocate(False)
                gated_flat = ttnn.mul(o_cat, g_s_M); o_cat.deallocate(False); g_s_M.deallocate(True)
                gated_h = ttnn.reshape(gated_flat, (1, C, gdp0.H, gdp0.Dv)); gated_flat.deallocate(False)
                gated_hm = ttnn.transpose(gated_h, 1, 2); gated_h.deallocate(False)
                n_hm = exact_rmsnorm(gated_hm, gdp0.o_norm_w, gdp0.norm_eps, out_dtype=ttnn.bfloat16); gated_hm.deallocate(False)
                n_h = ttnn.transpose(n_hm, 1, 2); n_hm.deallocate(False)
                normed_all = ttnn.reshape(n_h, (1, 1, C, gdp0.H * gdp0.Dv)); n_h.deallocate(False)
                yp = ttnn.linear(normed_all, gdp0.wo, dtype=ttnn.float32, compute_kernel_config=cfg); normed_all.deallocate(False)
                out = all_reduce_tp(yp, consume_input=True)
                out.deallocate(True)
            _, t["norm_wo_ar_ms"] = sync_t(md, s_out)
            t["total_ms"] = round(sum(t.values()), 2)
            return {k: round(v, 2) for k, v in t.items()}

        _ = run_gdp_timed(64)
        r64 = run_gdp_timed(64)
        _ = run_gdp_timed(32)
        r32 = run_gdp_timed(32)
        res = {"C": C, "B64": r64, "B32": r32}
        print(json.dumps(res, indent=2), flush=True)
        Path("/home/ttuser/work/nemochonk/raw/s9_gdp_profile.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
