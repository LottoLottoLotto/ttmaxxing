#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Itemise LC1 sparse decode per-op latency at 2K / 8K / 32K / 262K on 4 chips (traced)."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.dsa import _make_idx_1d_pc
from ttmx.kernels.dsa_topk_indices import run_dsa_iw_pack, run_dsa_topk_pipeline, workers_per_lane_for_B
from ttmx.kernels.sparse_kv_gather import run_sparse_kv_gather


def _alarm(s, f):
    raise TimeoutError("90s deadline exceeded")


def _time_trace(sess, md, name, fn, iters=20):
    fn()
    ttnn.synchronize_device(md)
    with sess.capture_trace(name):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.execute_trace(name)
    ttnn.synchronize_device(md)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    sess.release_trace(name)
    return ms


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(90)
    out = {}
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=90.0) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        torch.manual_seed(42)
        B, K, block_size = 1, 2048, 64
        scale = 256 ** -0.5

        for S, pos in [(2048, 1023), (8192, 8191), (32768, 32767), (262144, 250000)]:
            num_blocks = S // block_size
            n_w = workers_per_lane_for_B(B, max_s=S)
            iq_tt = ttnn.from_torch(torch.randn(1, 1, 4, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            kt_tt = ttnn.from_torch(torch.randn(1, 1, 64, S, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            iw_tt = ttnn.from_torch(torch.randn(1, 1, 1, 32, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            w_iw_tt = ttnn.from_torch(torch.zeros(1, 1, 1, 4, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            pos_tt = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            pt_tt = ttnn.from_torch(torch.arange(num_blocks, dtype=torch.int32).reshape(1, num_blocks), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            coarse_hist = ttnn.from_torch(torch.zeros((n_w, 1024), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            meta_buf = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            cand_buf = ttnn.from_torch(torch.zeros((n_w, 4096), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            counts_buf = ttnn.from_torch(torch.zeros((n_w, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            out_idx = ttnn.from_torch(torch.arange(K, dtype=torch.int32).reshape(1, K), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            out_len = ttnn.from_torch(torch.full((1, 16), min(pos + 1, K), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            k_pool = ttnn.from_torch(torch.randn(num_blocks, 1, block_size, 256, dtype=torch.bfloat16) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            v_pool = ttnn.from_torch(torch.randn(num_blocks, 1, block_size, 256, dtype=torch.bfloat16) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            k_sel = ttnn.from_torch(torch.zeros(1, 1, K, 256, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            v_sel = ttnn.from_torch(torch.zeros(1, 1, K, 256, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            mask_sel = ttnn.from_torch(torch.zeros(1, 1, 1, K, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            q_tt = ttnn.from_torch(torch.randn(1, 1, 4, 256, dtype=torch.float32) * 0.1, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

            iters = 20 if S <= 32768 else 10
            row = {}
            if S > K:
                pc1 = _make_idx_1d_pc(S, in0_block_w=2, relu=True)
                pc2 = _make_idx_1d_pc(S, in0_block_w=1, relu=False)
                def _mm1():
                    r = ttnn.matmul(iq_tt, kt_tt, dtype=ttnn.float32, program_config=pc1, compute_kernel_config=cfg)
                    r.deallocate(True)
                row["mm1_iq_kt_fp32_ms"] = round(_time_trace(sess, md, f"mm1_{S}", _mm1, iters), 4)

                rel_sc = ttnn.matmul(iq_tt, kt_tt, dtype=ttnn.float32, program_config=pc1, compute_kernel_config=cfg)
                run_dsa_iw_pack(iw_tt, w_iw_tt, B=1)
                def _mm2():
                    t = ttnn.matmul(w_iw_tt, rel_sc, dtype=ttnn.float32, program_config=pc2, compute_kernel_config=cfg)
                    t.deallocate(True)
                row["mm2_wiw_rel_fp32_ms"] = round(_time_trace(sess, md, f"mm2_{S}", _mm2, iters), 4)

                tot_sc = ttnn.matmul(w_iw_tt, rel_sc, dtype=ttnn.float32, program_config=pc2, compute_kernel_config=cfg)
                rel_sc.deallocate(True)
                def _topk():
                    run_dsa_topk_pipeline(tot_sc, pos_tt, pt_tt, coarse_hist, meta_buf, cand_buf, counts_buf, out_idx, out_len, B=1, K=K, max_blocks=num_blocks, max_seq_len=S, skip_sparse_stages=False)
                row["topk_4stage_ms"] = round(_time_trace(sess, md, f"topk_{S}", _topk, iters), 4)
                tot_sc.deallocate(True)

            def _gather():
                run_sparse_kv_gather(k_pool, v_pool, out_idx, pos_tt if S <= K else out_len, pt_tt, k_sel, v_sel, mask_sel, B=1, K=K, direct_pos=(S <= K))
            row["gather_ms"] = round(_time_trace(sess, md, f"gath_{S}", _gather, iters), 4)

            def _mqa():
                kt = ttnn.transpose(k_sel, -2, -1)
                sc = ttnn.matmul(q_tt, kt, dtype=ttnn.float32, compute_kernel_config=cfg); kt.deallocate(True)
                scs = ttnn.mul(sc, scale); sc.deallocate(True)
                scm = ttnn.add(scs, mask_sel); scs.deallocate(True)
                pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
                o_f = ttnn.matmul(pr, v_sel, dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
                o_b = ttnn.typecast(o_f, ttnn.bfloat16); o_f.deallocate(True); o_b.deallocate(True)
            row["mqa_fp32_ms"] = round(_time_trace(sess, md, f"mqa_{S}", _mqa, iters), 4)
            row["sum_1layer_ms"] = round(sum(row.values()), 4)
            row["sum_8layers_ms"] = round(row["sum_1layer_ms"] * 8.0, 3)
            out[f"S_{S}"] = row
            print(f"S={S}: {json.dumps(row)}", flush=True)

            for t in (iq_tt, kt_tt, iw_tt, w_iw_tt, pos_tt, pt_tt, coarse_hist, meta_buf, cand_buf, counts_buf, out_idx, out_len, k_pool, v_pool, k_sel, v_sel, mask_sel, q_tt):
                t.deallocate(True)

        Path("/home/ttuser/work/nemochonk/raw/lc1_itemise_4chip.json").write_text(json.dumps(out, indent=2) + "\n")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
