#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""LC1 Breakdown + Point D Ring Collectives + Point F Pinned Host DMA Microbench.

Measures in one clean run (~2 min):
  1. LC1 Prefill chunk (C=4096) per-op breakdown at pos0 in {0, 57344, 122880, 249856}:
     gdp, moe, dense, wide_norm, dsa_qkv, dsa_idx_matmul, dsa_topk_mask, dsa_sdpa, dsa_wo_ar
  2. LC1 Decode step (M=1, M=4, MTP) total + DSA-only breakdown at pos in {2000, 59000, 122000, 250000}
  3. Point D Ring collectives: 2.0 MiB all_gather (num_links=1,2) vs 4 KB all_gather (num_links=1)
  4. Point F Pinned vs Unpinned host memory H2D/D2H (1 MB, 16 MB, 256 MB) + PinnedMemory API check
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.blocks.mtp import MTPHeadTT
from ttmx.blocks.ops import rep_mapper
from ttmx.models.nemochonk.adapter import DEFAULT_BFP8_CLASSES
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked
from ttmx.models.nemochonk.spec_runner import NemoChonkSpecRunner

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"


def bench_ring_and_pinned(md) -> dict:
    rep = rep_mapper(md)
    out = {"ring": {}, "pinned_host": {}}

    # 1. Ring collectives: 2 MB (all_gather 512 KB/chip -> 2 MB) vs 4 KB (all_gather 1 KB/chip -> 4 KB)
    # 512 KB/chip = [1, 1, 512, 512] BF16 -> all_gather dim=2 -> [1, 1, 2048, 512] BF16 (2.0 MiB)
    for label, local_shape, dim, dt in [
        ("ag_2MiB_bf16", (1, 1, 512, 512), 2, ttnn.bfloat16),
        ("ag_4KiB_fp32", (1, 1, 32, 32), 2, ttnn.float32),
    ]:
        t_in = ttnn.from_torch(
            torch.zeros(local_shape, dtype=torch.bfloat16 if dt == ttnn.bfloat16 else torch.float32),
            dtype=dt, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for nl in (1, 2):
            # warmup
            y = ttnn.all_gather(t_in, dim=dim, num_links=nl, topology=ttnn.Topology.Ring)
            ttnn.synchronize_device(md); y.deallocate(True)
            t0 = time.perf_counter()
            iters = 30
            for _ in range(iters):
                y = ttnn.all_gather(t_in, dim=dim, num_links=nl, topology=ttnn.Topology.Ring)
                y.deallocate(True)
            ttnn.synchronize_device(md)
            us = (time.perf_counter() - t0) * 1e6 / iters
            out["ring"][f"{label}_links{nl}_us"] = round(us, 2)
        t_in.deallocate(True)

    # 2. Pinned (mlock + ttnn.experimental.PinnedMemory check) vs unpinned host memory H2D (4 chips simultaneous)
    import ctypes
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    out["pinned_host"]["has_ttnn_experimental_PinnedMemory"] = hasattr(ttnn.experimental, "PinnedMemory")
    out["pinned_host"]["has_ttnn_PinnedMemory"] = hasattr(ttnn, "PinnedMemory")
    out["pinned_host"]["ttnn_pinned_attrs"] = [a for a in dir(ttnn) if "pin" in a.lower()] + [
        f"experimental.{a}" for a in dir(ttnn.experimental) if "pin" in a.lower()
    ]
    for mb in (1, 16, 256):
        n_elem = (mb * 1024 * 1024) // 2
        shape = (1, 1, n_elem // 1024, 1024)
        dev_t = ttnn.from_torch(
            torch.zeros(shape, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, mesh_mapper=rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for pinned in (False, True):
            pt = torch.zeros(shape, dtype=torch.bfloat16)
            mlock_ok = False
            if pinned:
                rc = libc.mlock(ctypes.c_void_p(pt.data_ptr()), ctypes.c_size_t(pt.numel() * pt.element_size()))
                mlock_ok = (rc == 0)
            h_tt = ttnn.from_torch(pt, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            # warmup
            ttnn.copy_host_to_device_tensor(h_tt, dev_t)
            ttnn.synchronize_device(md)
            iters = 5 if mb <= 16 else 2
            t0 = time.perf_counter()
            for _ in range(iters):
                ttnn.copy_host_to_device_tensor(h_tt, dev_t)
            ttnn.synchronize_device(md)
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            if mlock_ok:
                libc.munlock(ctypes.c_void_p(pt.data_ptr()), ctypes.c_size_t(pt.numel() * pt.element_size()))
            gb_s_agg = (4.0 * mb / 1024.0) / (ms / 1000.0)
            key = f"{mb}MB_{'mlock' if pinned else 'unpinned'}"
            out["pinned_host"][key] = {
                "mlock_ok": mlock_ok if pinned else None,
                "h2d_ms": round(ms, 3),
                "h2d_agg_gb_s": round(gb_s_agg, 2),
                "h2d_per_chip_gb_s": round(gb_s_agg / 4.0, 2),
            }
        dev_t.deallocate(True)
    return out


def measure_dsa_prefill_ops_at_pos(model: NemoChonkModelTT, pos0: int, C: int = 4096) -> dict:
    """Measure exact per-op breakdown of ONE DSA layer prefill chunk (C=4096) at pos0."""
    md = model.md
    rep = rep_mapper(md)
    dsa_id = next(b.mixer_idx for b in model.blocks if b.mixer_type != "M")
    dsa = model.mixers[dsa_id]
    cfg = dsa.cfgs["hifi4_fp32"]
    cfg_pf = dsa.cfgs["hifi2_fp32"]
    pos1 = pos0 + C

    x_bf16 = ttnn.from_torch(torch.zeros((1, 1, C, 3072), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
    k_all = ttnn.from_torch(torch.zeros((1, 1, pos1, 256), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
    v_all = ttnn.from_torch(torch.zeros((1, 1, pos1, 256), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
    ik_all = ttnn.from_torch(torch.zeros((1, 1, pos1, 64), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
    ttnn.synchronize_device(md)

    from ttmx.blocks.ops import exact_layernorm, safe_reshape_tile, all_reduce_tp
    from ttmx.kernels.dsa_topk_mask import run_dsa_topk_mask

    # 1. QKV + idx_K + idx_Q projections
    t0 = time.perf_counter()
    q_tt = ttnn.linear(x_bf16, dsa.wq, dtype=ttnn.float32, compute_kernel_config=cfg_pf)
    k_tt = ttnn.linear(x_bf16, dsa.wk, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf)
    v_tt = ttnn.linear(x_bf16, dsa.wv, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf)
    ik_new = dsa.compute_indexer_k(x_bf16)
    qn_tt = ttnn.linear(x_bf16, dsa.idx_w_proj, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
    q_in_n = exact_layernorm(x_bf16, dsa.idx_q_norm_w, dsa.idx_q_norm_b, dsa.idx_norm_eps, out_dtype=ttnn.bfloat16)
    iq_tt = ttnn.linear(q_in_n, dsa.idx_wq_b, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
    q_in_n.deallocate(True); k_tt.deallocate(True); v_tt.deallocate(True); ik_new.deallocate(True)
    q_r = safe_reshape_tile(q_tt, (1, C, 4, 256)); q_tt.deallocate(False)
    q4_f = ttnn.permute(q_r, (0, 2, 1, 3)); q_r.deallocate(True)
    q4 = ttnn.typecast(q4_f, ttnn.bfloat16); q4_f.deallocate(True)
    ikT = ttnn.permute(ik_all, (0, 1, 3, 2))
    ttnn.synchronize_device(md)
    t_proj = (time.perf_counter() - t0) * 1000.0

    # 2. Sub-chunked indexer matmul + topk_mask + SDPA (exact prefill.py path!)
    q_sub = 512 if pos1 > 65536 else (1024 if pos1 > 32768 else C)
    sdpa_cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True)
    t_idx_mm = 0.0
    t_topk = 0.0
    t_sdpa = 0.0
    o4_parts = []
    for q0 in range(0, C, q_sub):
        q1 = min(C, q0 + q_sub); cq = q1 - q0
        ta = time.perf_counter()
        iq_sub = ttnn.slice(iq_tt, [0, 0, q0, 0], [1, 1, q1, 256])
        qn_sub = ttnn.slice(qn_tt, [0, 0, q0, 0], [1, 1, q1, 32])
        tot_sc_sub = None
        for h_i in range(4):
            iq_h = ttnn.slice(iq_sub, [0, 0, 0, h_i * 64], [1, 1, cq, (h_i + 1) * 64])
            sc_raw = ttnn.matmul(iq_h, ikT, dtype=ttnn.bfloat16, compute_kernel_config=cfg_pf); iq_h.deallocate(True)
            sc_r = ttnn.relu(sc_raw); sc_raw.deallocate(True)
            iw_h = ttnn.slice(qn_sub, [0, 0, 0, h_i], [1, 1, cq, h_i + 1])
            sc_w = ttnn.multiply(sc_r, iw_h); sc_r.deallocate(True); iw_h.deallocate(True)
            if tot_sc_sub is None:
                tot_sc_sub = sc_w
            else:
                nxt = ttnn.add(tot_sc_sub, sc_w); tot_sc_sub.deallocate(True); sc_w.deallocate(True); tot_sc_sub = nxt
        iq_sub.deallocate(True); qn_sub.deallocate(True)
        ttnn.synchronize_device(md)
        tb = time.perf_counter()
        t_idx_mm += (tb - ta) * 1000.0

        mask_sub = ttnn.empty([1, 1, cq, pos1], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        run_dsa_topk_mask(tot_sc_sub, mask_sub, pos0=pos0 + q0, K=2048)
        tot_sc_sub.deallocate(True)
        ttnn.synchronize_device(md)
        tc = time.perf_counter()
        t_topk += (tc - tb) * 1000.0

        q4_sub = ttnn.slice(q4, [0, 0, q0, 0], [1, 4, q1, 256])
        sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=md.compute_with_storage_grid_size(), q_chunk_size=min(128, cq), k_chunk_size=128, exp_approx_mode=False)
        o4_sub = ttnn.transformer.scaled_dot_product_attention(
            q4_sub, k_all, v_all, attn_mask=mask_sub, is_causal=False, scale=dsa.scale,
            program_config=sdpa_pc, compute_kernel_config=sdpa_cfg,
        )
        q4_sub.deallocate(True); mask_sub.deallocate(True)
        ttnn.synchronize_device(md)
        td = time.perf_counter()
        t_sdpa += (td - tc) * 1000.0
        o4_parts.append(o4_sub)

    t_wo0 = time.perf_counter()
    o4 = o4_parts[0] if len(o4_parts) == 1 else ttnn.concat(o4_parts, dim=2)
    if len(o4_parts) > 1:
        for p_t in o4_parts: p_t.deallocate(True)
    o_p = ttnn.permute(o4, (0, 2, 1, 3)); o4.deallocate(True)
    o_tt = safe_reshape_tile(o_p, (1, 1, C, 1024)); o_p.deallocate(False)
    y_p = ttnn.linear(o_tt, dsa.wo, dtype=ttnn.float32, compute_kernel_config=cfg); o_tt.deallocate(True)
    y = all_reduce_tp(y_p, consume_input=True)
    ttnn.synchronize_device(md)
    t_wo = (time.perf_counter() - t_wo0) * 1000.0

    y.deallocate(True); iq_tt.deallocate(True); qn_tt.deallocate(True); ikT.deallocate(True); q4.deallocate(True)
    x_bf16.deallocate(True); k_all.deallocate(True); v_all.deallocate(True); ik_all.deallocate(True)

    tot_1l = t_proj + t_idx_mm + t_topk + t_sdpa + t_wo
    return {
        "pos0": pos0, "pos1": pos1, "C": C, "q_sub": q_sub,
        "dsa_1layer_ms": {
            "proj": round(t_proj, 1),
            "idx_matmul": round(t_idx_mm, 1),
            "topk_mask": round(t_topk, 1),
            "sdpa_masked": round(t_sdpa, 1),
            "wo_ar": round(t_wo, 1),
            "total": round(tot_1l, 1),
        },
        "dsa_8layers_ms": round(tot_1l * 8.0, 1),
    }


def main() -> int:
    t0 = time.perf_counter()
    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=360.0) as sess:
        md = sess.mesh_device
        # 1. Ring & pinned microbench
        micro = bench_ring_and_pinned(md)
        print("[MICRO]", json.dumps(micro, indent=2), flush=True)

        # 2. Load default BFP8+GPTQ model
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=262144, session=sess,
            use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=set(DEFAULT_BFP8_CLASSES), q4_weights_path=Q4_WEIGHTS,
        )

        # 3. Measure 1 full C=4096 prefill chunk at pos0=0 to get fixed non-DSA cost (GDP+MoE+Dense+Wide)
        st_pf = model.init_states(max_seq_len=4096)
        timers = {}
        prefill_chunked(model, [1] * 4096, st_pf, chunk_size=4096, session=sess, sync_final_device_state=True, compute_logits=True, aligned_wy_split=True, timers=timers)
        model.free_states(st_pf)
        ttnn.synchronize_device(md)

        # 4. Measure DSA 1-layer prefill op breakdown at 59K, 122K, 250K (warm: run twice, keep 2nd)
        pf_breakdown = []
        for pos0 in (57344, 122880, 249856):
            _ = measure_dsa_prefill_ops_at_pos(model, pos0, C=4096)
            row = measure_dsa_prefill_ops_at_pos(model, pos0, C=4096)
            pf_breakdown.append(row)
            print("[PF BREAKDOWN]", json.dumps(row), flush=True)

        # 5. Measure decode step (M=1, M=4, MTP) at pos in {2000, 59000, 122000, 250000}
        mtp = MTPHeadTT(md, model.store, model.params, model.cfgs, model.emb_w, model.lm_head_w, model.pc_lm_head, max_seq_len=262144, k1_cache_dir=K1_CACHE, use_bfp8=True)
        runner = NemoChonkSpecRunner(model, mtp, sess, max_seq_len=262144, verify_widths=(2, 4))
        dec_breakdown = []
        for pos in (2000, 59000, 122000, 250000):
            # warmup
            runner.step_m1(1, pos, return_logits=False)
            runner.step_verify_M([1, 2, 3, 4], pos, 4, return_logits=False)
            runner.step_mtp(1, pos)
            ttnn.synchronize_device(md)

            t_m1 = time.perf_counter()
            for _ in range(10):
                runner.step_m1(1, pos, return_logits=False)
            ttnn.synchronize_device(md)
            m1_ms = (time.perf_counter() - t_m1) * 1000.0 / 10.0

            t_m4 = time.perf_counter()
            for _ in range(10):
                runner.step_verify_M([1, 2, 3, 4], pos, 4, return_logits=False)
            ttnn.synchronize_device(md)
            m4_ms = (time.perf_counter() - t_m4) * 1000.0 / 10.0

            t_mtp = time.perf_counter()
            for _ in range(10):
                runner.step_mtp(1, pos)
            ttnn.synchronize_device(md)
            mtp_ms = (time.perf_counter() - t_mtp) * 1000.0 / 10.0

            row = {
                "pos": pos,
                "m1_ms": round(m1_ms, 2),
                "m1_tok_s": round(1000.0 / m1_ms, 2),
                "m4_ms": round(m4_ms, 2),
                "mtp_1draft_ms": round(mtp_ms, 2),
                "k3_cycle_ms": round(3 * mtp_ms + m4_ms, 2),
            }
            dec_breakdown.append(row)
            print("[DEC BREAKDOWN]", json.dumps(row), flush=True)

        runner.close(); mtp.deallocate(); model.deallocate()

    out = {
        "microbench": micro,
        "prefill_c4096_pos0_timers_s": {k: round(v, 4) for k, v in timers.items()},
        "prefill_dsa_breakdown": pf_breakdown,
        "decode_depth_breakdown": dec_breakdown,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path("/home/ttuser/work/nemochonk/raw/lc1_breakdown_and_microbench.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
