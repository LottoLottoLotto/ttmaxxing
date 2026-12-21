#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Prove 17-bit speculative-threshold fast path produces the IDENTICAL selected top-2048 set
as the full coarse_hist fallback over 512 consecutive decode steps at 32K."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.kernels.dsa_topk_indices import run_dsa_topk_pipeline, workers_per_lane_for_B


def main() -> int:
    signal.alarm(120)
    t0 = time.perf_counter()
    with DeviceSession(trace_region_size=32 * 1024 * 1024, deadline_s=120.0) as sess:
        md = sess.mesh_device
        rep = ttnn.ReplicateTensorToMesh(md)
        torch.manual_seed(2026)
        S, B, K, bs = 32768, 1, 2048, 64
        nb = S // bs
        n_w = workers_per_lane_for_B(B, max_s=S)

        # Realistic autoregressive score stream: base score profile + smooth per-step query drift + occasional regime jumps
        base_sc = torch.randn(S, dtype=torch.float32) * 2.5 + 1.5
        pt_tt = ttnn.from_torch(torch.arange(nb, dtype=torch.int32).reshape(1, nb), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        ch = ttnn.from_torch(torch.zeros((n_w, 1024), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        meta_on = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        meta_off = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        zero_meta_h = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cand = ttnn.from_torch(torch.zeros((n_w, 4096), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        cnts = ttnn.from_torch(torch.zeros((n_w, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        oi_on = ttnn.from_torch(torch.zeros((1, K), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        ol_on = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        oi_off = ttnn.from_torch(torch.zeros((1, K), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        ol_off = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        pos_tt = ttnn.from_torch(torch.tensor([32000], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        sc_tt = ttnn.from_torch(torch.zeros(1, 1, 32, S, dtype=torch.float32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)

        hits = 0
        misses = 0
        exact_matches = 0
        first_mismatch = None
        cur_sc = base_sc.clone()
        sc_pad = torch.zeros(1, 1, 32, S, dtype=torch.float32)

        for step in range(512):
            pos = 32000 + step
            # Drift scores slightly each step; every 64 steps inject a sharp downward/upward shift to force fallback misses!
            if step > 0 and step % 64 == 0:
                shift = -4.0 if (step // 64) % 2 == 1 else +3.5
                cur_sc = cur_sc + shift + torch.randn(S) * 0.4
            else:
                cur_sc = cur_sc + torch.randn(S) * 0.15
            sc_pad[0, 0, 0, :] = cur_sc
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), pos_tt)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(sc_pad, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep), sc_tt)

            # Fast path ON (persistent meta_on carries prev_tau17)
            run_dsa_topk_pipeline(sc_tt, pos_tt, pt_tt, ch, meta_on, cand, cnts, oi_on, ol_on, B=1, K=K, max_blocks=nb, max_seq_len=S)
            # Fast path OFF (zero meta_off so Stage 2 always falls back to coarse_hist + Stage 3 + Stage 4)
            ttnn.copy_host_to_device_tensor(zero_meta_h, meta_off)
            run_dsa_topk_pipeline(sc_tt, pos_tt, pt_tt, ch, meta_off, cand, cnts, oi_off, ol_off, B=1, K=K, max_blocks=nb, max_seq_len=S)
            ttnn.synchronize_device(md)

            m_on = ttnn.to_torch(ttnn.get_device_tensors(meta_on)[0])[0, :4].tolist()
            if int(m_on[2]) == 1:
                hits += 1
            else:
                misses += 1
            idx_on = ttnn.to_torch(ttnn.get_device_tensors(oi_on)[0])[0].to(torch.int64).tolist()
            idx_off = ttnn.to_torch(ttnn.get_device_tensors(oi_off)[0])[0].to(torch.int64).tolist()
            if idx_on == idx_off:
                exact_matches += 1
            elif first_mismatch is None:
                first_mismatch = {"step": step, "pos": pos, "meta_on": m_on, "set_equal": set(idx_on) == set(idx_off)}

    out = {
        "steps": 512,
        "start_pos": 32000,
        "end_pos": 32511,
        "exact_order_and_set_matches": exact_matches,
        "mismatches": 512 - exact_matches,
        "fast_path_hits": hits,
        "fallback_misses": misses,
        "hit_rate_pct": round(100.0 * hits / 512.0, 2),
        "first_mismatch": first_mismatch,
        "pass": (exact_matches == 512 and hits > 400 and misses > 0),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    Path("raw/lc1_tau17_512step_exactness.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
