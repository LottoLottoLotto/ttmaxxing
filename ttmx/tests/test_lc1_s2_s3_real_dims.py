#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""S2 (4-chip 262K traced) + S3 (4-chip real dims) staged test for LC1 zero-soft-float sparse decode kernels."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.kernels.dsa_topk_indices import run_dsa_iw_pack, run_dsa_topk_pipeline, workers_per_lane_for_B
from ttmx.kernels.sparse_kv_gather import run_sparse_kv_gather


def _alarm(s, f):
    raise TimeoutError("120s S2/S3 deadline exceeded")


def _run_mqa_fp32(q_tt, k_sel, v_sel, mask_sel, scale: float, cfg):
    kt = ttnn.transpose(k_sel, -2, -1)
    sc = ttnn.matmul(q_tt, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
    kt.deallocate(True)
    scs = ttnn.mul(sc, scale); sc.deallocate(True)
    scm = ttnn.add(scs, mask_sel); scs.deallocate(True)
    pr = ttnn.softmax(scm, dim=-1, numeric_stable=True, compute_kernel_config=cfg); scm.deallocate(True)
    o_f = ttnn.matmul(pr, v_sel, dtype=ttnn.float32, compute_kernel_config=cfg); pr.deallocate(True)
    o_bf16 = ttnn.typecast(o_f, ttnn.bfloat16); o_f.deallocate(True)
    return o_bf16


def main() -> int:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(120)
    t0 = time.perf_counter()
    results = {"s2_s3_traced": {}}

    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=120.0) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        cfg = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        torch.manual_seed(2026)
        K = 2048
        block_size = 64
        scale = 256 ** -0.5

        for label, S, B, pos_list in [
            ("B1_S2048_short", 2048, 1, [1023]),
            ("B1_S8192", 8192, 1, [8191]),
            ("B1_S32768", 32768, 1, [32767]),
            ("B1_S262144", 262144, 1, [250000]),
            ("B8_S32768_mixed", 32768, 8, [17, 2047, 2048, 8191, 16383, 32767, -1, 30000]),
        ]:
            num_blocks = S // block_size
            pt_pt = torch.stack([torch.randperm(num_blocks, dtype=torch.int32) for _ in range(B)], dim=0)
            k_idx_fp32 = torch.randn(S, 64, dtype=torch.float32)
            k_idx_fp32 = (k_idx_fp32 - k_idx_fp32.mean(-1, keepdim=True)) / (k_idx_fp32.std(-1, keepdim=True) + 1e-6)
            iq_pt = torch.randn(1, 1, 32, 64, dtype=torch.float32)
            iw_pt = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
            iw_pt[0, 0, :B, :4] = torch.randn(B, 4).abs() * 0.5 + 0.1

            k_pool_pt = torch.randn(num_blocks, 1, block_size, 256, dtype=torch.bfloat16) * 0.1
            v_pool_pt = torch.randn(num_blocks, 1, block_size, 256, dtype=torch.bfloat16) * 0.1
            q_pt = torch.randn(1, B, 4, 256, dtype=torch.float32) * 0.1

            iq_tt = ttnn.from_torch(iq_pt[:, :, : B * 4, :].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            kt_tt = ttnn.from_torch(k_idx_fp32.T.contiguous().reshape(1, 1, 64, S), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            iw_tt = ttnn.from_torch(iw_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            w_iw_tt = ttnn.from_torch(torch.zeros((1, 1, B, B * 4), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            pos_tt = ttnn.from_torch(torch.tensor(pos_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            pt_tt = ttnn.from_torch(pt_pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

            n_w = workers_per_lane_for_B(B, max_s=S)
            coarse_hist = ttnn.from_torch(torch.zeros((B * n_w, 1024), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            meta_buf = ttnn.from_torch(torch.zeros((B, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            cand_buf = ttnn.from_torch(torch.zeros((B * n_w, 2048 * 2), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            counts_buf = ttnn.from_torch(torch.zeros((B * n_w, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            out_idx_tt = ttnn.from_torch(torch.zeros((B, K), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            out_len_tt = ttnn.from_torch(torch.zeros((B, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

            k_pool_tt = ttnn.from_torch(k_pool_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            v_pool_tt = ttnn.from_torch(v_pool_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            k_sel_tt = ttnn.from_torch(torch.zeros((1, B, K, 256), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            v_sel_tt = ttnn.from_torch(torch.zeros((1, B, K, 256), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            mask_sel_tt = ttnn.from_torch(torch.zeros((1, B, 1, K), dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
            q_tt = ttnn.from_torch(q_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

            def _run_once():
                if S > K:
                    run_dsa_iw_pack(iw_tt, w_iw_tt, B=B)
                    rel_sc = ttnn.matmul(iq_tt, kt_tt, dtype=ttnn.float32, activation="relu", compute_kernel_config=cfg)
                    tot_sc = ttnn.matmul(w_iw_tt, rel_sc, dtype=ttnn.float32, compute_kernel_config=cfg)
                    rel_sc.deallocate(True)
                    run_dsa_topk_pipeline(
                        tot_sc, pos_tt, pt_tt, coarse_hist, meta_buf, cand_buf, counts_buf, out_idx_tt, out_len_tt,
                        B=B, K=K, max_blocks=num_blocks, max_seq_len=S, skip_sparse_stages=False,
                    )
                    tot_sc.deallocate(True)
                else:
                    run_dsa_topk_pipeline(
                        w_iw_tt, pos_tt, pt_tt, coarse_hist, meta_buf, cand_buf, counts_buf, out_idx_tt, out_len_tt,
                        B=B, K=K, max_blocks=num_blocks, max_seq_len=S, skip_sparse_stages=True,
                    )
                run_sparse_kv_gather(k_pool_tt, v_pool_tt, out_idx_tt, out_len_tt, pt_tt, k_sel_tt, v_sel_tt, mask_sel_tt, B=B, K=K)
                o = _run_mqa_fp32(q_tt, k_sel_tt, v_sel_tt, mask_sel_tt, scale, cfg)
                return o

            o0 = _run_once()
            ttnn.synchronize_device(md)
            o0.deallocate(True)

            with sess.capture_trace(label):
                o_tr = _run_once()
                o_tr.deallocate(True)
            iters = 20 if S <= 32768 else 10
            t_b0 = time.perf_counter()
            for _ in range(iters):
                sess.execute_trace(label)
            ttnn.synchronize_device(md)
            traced_ms = (time.perf_counter() - t_b0) * 1000.0 / iters
            sess.release_trace(label)

            got_idx_chips = [ttnn.to_torch(d).to(torch.int64) for d in ttnn.get_device_tensors(out_idx_tt)]
            got_len = ttnn.to_torch(ttnn.get_device_tensors(out_len_tt)[0])[:, 0].to(torch.int64).tolist()
            chips_eq = all(torch.equal(got_idx_chips[0], g) for g in got_idx_chips[1:])

            overlaps = []
            k_blocks = k_idx_fp32.reshape(num_blocks, block_size, 64)
            lane_ok = True
            for b, p in enumerate(pos_list):
                gl = got_len[b]
                idxs = got_idx_chips[0][b, :gl].tolist()
                assert all(idxs[i] < idxs[i + 1] for i in range(len(idxs) - 1)), f"{label} lane {b} not strictly ascending!"
                if p > K - 1:
                    k_logical = k_blocks[pt_pt[b].long()].reshape(S, 64)[: p + 1]
                    q_b = iq_pt[0, 0, b * 4 : (b + 1) * 4, :]
                    w_b = iw_pt[0, 0, b, :4]
                    sc_ref = (w_b[:, None] * torch.relu(q_b @ k_logical.T)).sum(0)
                    ref_top = set(torch.topk(sc_ref, k=K, dim=-1).indices.tolist())
                    ov = len(set(idxs) & ref_top)
                    overlaps.append(ov)
                    lane_ok = lane_ok and (gl == K and ov >= 2040)
                elif p >= 0:
                    lane_ok = lane_ok and (gl == p + 1 and idxs == list(range(p + 1)))
                else:
                    lane_ok = lane_ok and (gl == 0)

            results["s2_s3_traced"][label] = {
                "S": S, "B": B,
                "traced_ms_1layer": round(traced_ms, 4),
                "traced_ms_8layers": round(traced_ms * 8.0, 3),
                "min_sparse_overlap": min(overlaps) if overlaps else None,
                "all_4_chips_equal": chips_eq,
                "pass": chips_eq and lane_ok,
            }
            print(f"{label}: {json.dumps(results['s2_s3_traced'][label])}", flush=True)

            for t in (iq_tt, kt_tt, iw_tt, w_iw_tt, pos_tt, pt_tt, coarse_hist, meta_buf, cand_buf, counts_buf, out_idx_tt, out_len_tt, k_pool_tt, v_pool_tt, k_sel_tt, v_sel_tt, mask_sel_tt, q_tt):
                t.deallocate(True)

        results["all_pass"] = all(v["pass"] for v in results["s2_s3_traced"].values())
        results["elapsed_s"] = round(time.perf_counter() - t0, 3)
        Path("/home/ttuser/work/nemochonk/raw/lc1_s2_s3_real_dims.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2), flush=True)
        return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
