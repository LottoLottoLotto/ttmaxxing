#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M3a Step 3 Stages 2 & 3 (S2/S3): Real-dims batched NemoChonkGDPSuper (H=6, Dk=128, Dv=64, Nh=3,
B in {2, 4, 8}, max_slots=8, 4 chips, 60s deadline).

Verifies strict 0.0 bit-identity on ALL lanes 0..B-1 (out_bf16, S_pool, conv_pool) and measures
per-call latency in microseconds for B=1, 2, 4, 8.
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
from ttmx.kernels.k2_gdp import NemoChonkGDPSuper

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/m3a_gdp_s2_s3_real.json")


def main() -> int:
    g = torch.Generator().manual_seed(20261221)
    H, Dk, Dv, Nh = 6, 128, 64, 3
    dkt, dvt = Dk // 32, Dv // 32
    max_slots = 8
    gate_col_tile0 = H * (1 + Nh) * dkt + H * Nh * dvt  # 6*4*4 + 6*3*2 = 96 + 36 = 132
    db_col_tile0 = gate_col_tile0 + H * dvt              # 144
    qkvg_col_tiles = db_col_tile0 + 2                    # 146
    qkvg_cols = qkvg_col_tiles * 32

    qkvg_pt = torch.randn(1, 1, max_slots, qkvg_cols, generator=g, dtype=torch.float32) * 0.5
    conv_w_pt = torch.randn(1, H, 4 * 32, 32, generator=g, dtype=torch.float32) * 0.2
    conv_pool_pt = torch.randn(1, max_slots * H, 3 * 32, 32, generator=g, dtype=torch.float32) * 0.2
    S_pool_pt = torch.randn(1, max_slots * H, Dk, Dv, generator=g, dtype=torch.float32) * 0.1
    db_params_pt = torch.randn(1, 1, 32, 32, generator=g, dtype=torch.float32) * 0.2
    o_norm_w_pt = torch.ones(1, H, 32, Dv, dtype=torch.float32) + torch.randn(1, H, 32, Dv, generator=g) * 0.05

    res: dict = {"dims": {"H": H, "Dk": Dk, "Dv": Dv, "Nh": Nh, "max_slots": max_slots}, "batches": {}}
    all_pass = True

    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=60) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)

        def to_dev(pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
            return ttnn.from_torch(pt, dtype=dtype, layout=layout, device=md, mesh_mapper=rep, memory_config=mem)

        def to_cpu(t):
            return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

        t_cw = to_dev(conv_w_pt)
        t_dbp = to_dev(db_params_pt)
        t_onw = to_dev(o_norm_w_pt)

        # Solo B=1 reference for all 8 slots (and timing)
        op_b1 = NemoChonkGDPSuper(
            md, num_heads=H, d_k=Dk, d_v=Dv, num_householder=Nh, steps=1,
            qkvg_col_tiles=qkvg_col_tiles, gate_col_tile0=gate_col_tile0, db_col_tile0=db_col_tile0,
        )
        refs = {}
        for slot in range(max_slots):
            t_qkvg = to_dev(qkvg_pt[:, :, slot : slot + 1, :].contiguous())
            t_cst = to_dev(conv_pool_pt[:, slot * H : (slot + 1) * H, :, :].contiguous())
            t_S = to_dev(S_pool_pt[:, slot * H : (slot + 1) * H, :, :].contiguous())
            t_out = to_dev(torch.zeros(1, 1, 1, H * Dv, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
            op_b1.run(t_qkvg, t_cw, t_cst, t_S, t_dbp, t_onw, t_out)
            ttnn.synchronize_device(md)
            refs[slot] = (to_cpu(t_out)[0, 0, 0, :].float().clone(), to_cpu(t_S).float().clone(), to_cpu(t_cst).float().clone())
            if slot == 0:
                # Warmed B=1 timing (50 iters)
                for _ in range(5):
                    op_b1.run(t_qkvg, t_cw, t_cst, t_S, t_dbp, t_onw, t_out)
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                for _ in range(50):
                    op_b1.run(t_qkvg, t_cw, t_cst, t_S, t_dbp, t_onw, t_out)
                ttnn.synchronize_device(md)
                res["B1_us"] = round((time.perf_counter() - t0) * 1e6 / 50.0, 2)
            for t in (t_qkvg, t_cst, t_S, t_out):
                t.deallocate(True)

        # Permuted slot orders for B in {2, 4, 8}
        perms = {
            2: [7, 2],
            4: [5, 1, 7, 0],
            8: [3, 7, 0, 5, 2, 6, 1, 4],
        }
        for B in (2, 4, 8):
            perm = perms[B]
            op_b = NemoChonkGDPSuper(
                md, num_heads=H, d_k=Dk, d_v=Dv, num_householder=Nh, steps=1,
                qkvg_col_tiles=qkvg_col_tiles, gate_col_tile0=gate_col_tile0, db_col_tile0=db_col_tile0,
                batch_size=B, max_slots=max_slots,
            )
            # Assemble qkvg rows in permuted order so lane l corresponds to slot perm[l]
            qkvg_b = torch.cat([qkvg_pt[:, :, s : s + 1, :] for s in perm], dim=2).contiguous()
            t_qkvg_b = to_dev(qkvg_b)
            t_cst_pool = to_dev(conv_pool_pt.clone())
            t_S_pool = to_dev(S_pool_pt.clone())
            t_out_b = to_dev(torch.zeros(1, 1, B, H * Dv, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
            sids_pt = torch.full((1, 1, 1, 32), -1, dtype=torch.int32)
            for lane, s in enumerate(perm):
                sids_pt[0, 0, 0, lane] = s
            t_sids = to_dev(sids_pt, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

            op_b.run(t_qkvg_b, t_cw, t_cst_pool, t_S_pool, t_dbp, t_onw, t_out_b, slot_ids=t_sids)
            ttnn.synchronize_device(md)
            out_c = to_cpu(t_out_b).float()
            S_c = to_cpu(t_S_pool).float()
            cst_c = to_cpu(t_cst_pool).float()

            max_out = 0.0
            max_S = 0.0
            max_c = 0.0
            for lane, s in enumerate(perm):
                ro, rS, rc = refs[s]
                max_out = max(max_out, float((out_c[0, 0, lane, :] - ro).abs().max().item()))
                max_S = max(max_S, float((S_c[:, s * H : (s + 1) * H] - rS).abs().max().item()))
                max_c = max(max_c, float((cst_c[:, s * H : (s + 1) * H] - rc).abs().max().item()))

            # Warmed timing (50 iters)
            for _ in range(5):
                op_b.run(t_qkvg_b, t_cw, t_cst_pool, t_S_pool, t_dbp, t_onw, t_out_b, slot_ids=t_sids)
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            for _ in range(50):
                op_b.run(t_qkvg_b, t_cw, t_cst_pool, t_S_pool, t_dbp, t_onw, t_out_b, slot_ids=t_sids)
            ttnn.synchronize_device(md)
            us_b = round((time.perf_counter() - t0) * 1e6 / 50.0, 2)

            ok = (max_out == 0.0 and max_S == 0.0 and max_c == 0.0)
            all_pass = all_pass and ok
            res["batches"][f"B{B}"] = {
                "cores": B * H * 2,
                "perm": perm,
                "out_max_abs": max_out,
                "S_max_abs": max_S,
                "conv_max_abs": max_c,
                "us": us_b,
                "bit_exact": ok,
            }
            for t in (t_qkvg_b, t_cst_pool, t_S_pool, t_out_b, t_sids):
                t.deallocate(True)

        for t in (t_cw, t_dbp, t_onw):
            t.deallocate(True)

    res["all_pass"] = all_pass
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
