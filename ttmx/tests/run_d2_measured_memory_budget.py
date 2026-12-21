#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""D2: Measured per-chip DRAM memory budget for Release vs BFP8+GPTQ (Q4(h)).

Measures actual allocator bytes via `ttnn._ttnn.device.GetMemoryView(md, BufferType.DRAM)`
at every allocation stage (not formulas!):
  - Total allocatable DRAM per chip & trace region impact
  - Main model weights per chip
  - MTP head weights per chip
  - Per-slot GDP S + conv state per chip (32 layers)
  - DSA K cache, DSA V cache, indexer K (host vs device) bytes per token per chip
  - MTP KV cache bytes per token per chip
  - Peak prefill scratch at C=2048 and C=4096 (sampled per-block during prefill_chunked)
  - Resulting max single-stream context and shared-pool total tokens at B=1/2/4/8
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
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.models.nemochonk.prefill import prefill_chunked

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache_cand"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache_cand"
Q4_WEIGHTS = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"
Q4_CLASSES = {
    "lm_head", "gdp_qkvgdb", "dense_ffn", "shared_ffn",
    "dsa_proj", "latent_proj", "gdp_wo", "router_gate", "mtp_head",
}


def dram_view(md) -> dict:
    dv = ttnn._ttnn.device.GetMemoryView(md, ttnn.BufferType.DRAM)
    nb = int(dv.num_banks)
    return {
        "num_banks": nb,
        "total_bytes": nb * int(dv.total_bytes_per_bank),
        "alloc_bytes": nb * int(dv.total_bytes_allocated_per_bank),
        "free_bytes": nb * int(dv.total_bytes_free_per_bank),
        "largest_contig_bytes": nb * int(dv.largest_contiguous_bytes_free_per_bank),
    }


def measure_build(build_name: str) -> dict:
    is_bfp8 = (build_name == "bfp8_q4h")
    bfp8_classes = Q4_CLASSES if is_bfp8 else None
    q4_path = Q4_WEIGHTS if is_bfp8 else None
    trace_region = 128 * 1024 * 1024

    t0 = time.perf_counter()
    with DeviceSession(trace_region_size=trace_region, deadline_s=300.0) as sess:
        md = sess.mesh_device
        v_empty = dram_view(md)

        # 1. Load main model weights
        model = NemoChonkModelTT(
            md, MODEL_DIR,
            cache_dir=STOCK_CACHE,
            max_seq_len=33024,
            session=sess,
            use_k1=True,
            k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_classes,
            q4_weights_path=q4_path,
        )
        ttnn.synchronize_device(md)
        v_model = dram_view(md)
        weights_main_bytes = v_model["alloc_bytes"] - v_empty["alloc_bytes"]

        # 2. Measure 1 slot of GDP/conv state (32 layers)
        gdp_states = {}
        for blk in model.blocks:
            if blk.mixer_type == "M":
                gdp_states[blk.mixer_idx] = model.mixers[blk.mixer_idx].init_state()
        ttnn.synchronize_device(md)
        v_gdp = dram_view(md)
        gdp_slot_bytes = v_gdp["alloc_bytes"] - v_model["alloc_bytes"]
        for st in gdp_states.values():
            st.S.deallocate(True)
            st.conv_packed.deallocate(True)
        ttnn.synchronize_device(md)
        v_after_gdp = dram_view(md)

        # 3. Measure DSA K + V per token (at L=4096 and L=32768, 8 DSA layers)
        dsa_k_only = []
        dsa_v_only = []
        dsa_ids = [b.mixer_idx for b in model.blocks if b.mixer_type != "M"]
        v_pre_dsa = dram_view(md)
        # Allocate DSA states at 4096 and 32768 to measure exact delta per token
        st_4k = {mi: model.mixers[mi].init_state(max_seq_len=4096) for mi in dsa_ids}
        ttnn.synchronize_device(md)
        v_dsa_4k = dram_view(md)
        dsa_kv_4k_bytes = v_dsa_4k["alloc_bytes"] - v_pre_dsa["alloc_bytes"]
        # Deallocate only K to split K vs V!
        for st in st_4k.values():
            st.k_cache_paged.deallocate(True)
        ttnn.synchronize_device(md)
        v_dsa_4k_no_k = dram_view(md)
        dsa_k_4k_bytes = v_dsa_4k["alloc_bytes"] - v_dsa_4k_no_k["alloc_bytes"]
        for st in st_4k.values():
            st.v_cache_paged.deallocate(True)
            st.page_table.deallocate(True)
        ttnn.synchronize_device(md)
        v_dsa_4k_freed = dram_view(md)
        dsa_v_4k_bytes = v_dsa_4k_no_k["alloc_bytes"] - v_dsa_4k_freed["alloc_bytes"]

        st_32k = {mi: model.mixers[mi].init_state(max_seq_len=32768) for mi in dsa_ids}
        ttnn.synchronize_device(md)
        v_dsa_32k = dram_view(md)
        dsa_kv_32k_bytes = v_dsa_32k["alloc_bytes"] - v_dsa_4k_freed["alloc_bytes"]
        for st in st_32k.values():
            st.k_cache_paged.deallocate(True)
            st.v_cache_paged.deallocate(True)
            st.page_table.deallocate(True)
        ttnn.synchronize_device(md)

        # 4. Measure MTP head weights + MTP KV at 4096 vs 32768
        v_pre_mtp = dram_view(md)
        mtp_4k = MTPHeadTT(
            md, model.store, model.params, model.cfgs,
            model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=4096, k1_cache_dir=K1_CACHE,
            use_bfp8=is_bfp8,
        )
        ttnn.synchronize_device(md)
        v_mtp_4k = dram_view(md)
        mtp_4k_total_bytes = v_mtp_4k["alloc_bytes"] - v_pre_mtp["alloc_bytes"]
        mtp_4k.deallocate()
        ttnn.synchronize_device(md)

        v_pre_mtp32 = dram_view(md)
        mtp_32k = MTPHeadTT(
            md, model.store, model.params, model.cfgs,
            model.emb_w, model.lm_head_w, model.pc_lm_head,
            max_seq_len=32768, k1_cache_dir=K1_CACHE,
            use_bfp8=is_bfp8,
        )
        ttnn.synchronize_device(md)
        v_mtp_32k = dram_view(md)
        mtp_32k_total_bytes = v_mtp_32k["alloc_bytes"] - v_pre_mtp32["alloc_bytes"]
        mtp_kv_bytes_per_tok = (mtp_32k_total_bytes - mtp_4k_total_bytes) / float(32768 - 4096)
        mtp_weights_bytes = mtp_4k_total_bytes - int(round(mtp_kv_bytes_per_tok * 4096))
        mtp_32k.deallocate()
        ttnn.synchronize_device(md)

        # 5. Measure peak prefill scratch at C=2048 and C=4096 by hooking ttnn.linear / mixer calls
        scratch_peaks = {}
        for C in (2048, 4096):
            st_pf = model.init_states(max_seq_len=C + 64)
            ttnn.synchronize_device(md)
            v_base = dram_view(md)["alloc_bytes"]
            peak_alloc = [v_base]
            orig_linear = ttnn.linear
            def _hooked_linear(*args, **kwargs):
                out = orig_linear(*args, **kwargs)
                a = dram_view(md)["alloc_bytes"]
                if a > peak_alloc[0]:
                    peak_alloc[0] = a
                return out
            ttnn.linear = _hooked_linear
            try:
                prefill_chunked(
                    model, [1] * C, st_pf,
                    chunk_size=C, session=sess,
                    sync_final_device_state=True, compute_logits=True, aligned_wy_split=True,
                )
            finally:
                ttnn.linear = orig_linear
            ttnn.synchronize_device(md)
            scratch_peaks[f"C{C}"] = peak_alloc[0] - v_base
            model.free_states(st_pf)
            ttnn.synchronize_device(md)

        model.deallocate()

    # Exact derived capacities from measured bytes
    GiB = float(1024 ** 3)
    MiB = float(1024 ** 2)
    dsa_kv_bpt = dsa_kv_32k_bytes / 32768.0
    dsa_k_bpt = dsa_k_4k_bytes / 4096.0
    dsa_v_bpt = dsa_v_4k_bytes / 4096.0
    # Indexer K: currently on HOST RAM (8 layers x 64 dims x 4B FP32 = 2,048 B/tok host; 0 B/tok device during decode;
    # if kept on device: 8 layers x 64 dims x 4B FP32 = 2,048 B/tok, or 1,024 B/tok BF16)
    idx_k_host_bpt = 8 * 64 * 4  # 2,048 B/tok FP32 on host

    total_dram = v_empty["total_bytes"]
    # Note: trace_region is carved out BEFORE GetMemoryView total_bytes_per_bank; verify!
    safety_margin = int(512 * MiB)

    def _max_ctx_for(with_mtp: bool, scratch_bytes: int, n_slots: int) -> int:
        fixed = weights_main_bytes + (mtp_weights_bytes if with_mtp else 0) + n_slots * gdp_slot_bytes + scratch_bytes + safety_margin
        avail = total_dram - fixed
        bpt = dsa_kv_bpt + (mtp_kv_bytes_per_tok if with_mtp else 0.0)
        if avail <= 0:
            return 0
        # Align down to 64-token KV block
        return (int(avail // bpt) // 64) * 64

    out = {
        "build": build_name,
        "dram_banks_per_chip": v_empty["num_banks"],
        "allocatable_dram_per_chip_bytes": total_dram,
        "allocatable_dram_per_chip_gib": round(total_dram / GiB, 3),
        "trace_region_bytes": trace_region,
        "trace_region_mib": round(trace_region / MiB, 1),
        "weights_main_bytes": weights_main_bytes,
        "weights_main_gib": round(weights_main_bytes / GiB, 3),
        "weights_mtp_bytes": mtp_weights_bytes,
        "weights_mtp_gib": round(mtp_weights_bytes / GiB, 3),
        "weights_total_with_mtp_gib": round((weights_main_bytes + mtp_weights_bytes) / GiB, 3),
        "gdp_conv_per_slot_bytes": gdp_slot_bytes,
        "gdp_conv_per_slot_mib": round(gdp_slot_bytes / MiB, 2),
        "dsa_k_bytes_per_tok": round(dsa_k_bpt, 1),
        "dsa_v_bytes_per_tok": round(dsa_v_bpt, 1),
        "dsa_kv_bytes_per_tok": round(dsa_kv_bpt, 1),
        "dsa_kv_sharding": "REPLICATED across all 4 chips (n_kv_heads=1)",
        "indexer_k_host_bytes_per_tok": idx_k_host_bpt,
        "indexer_k_device_bytes_per_tok": 0,
        "indexer_k_sharding": "Host RAM FP32 (2,048 B/tok across 8 layers); if moved on-card: 2,048 B/tok FP32 or 1,024 B/tok BF16 replicated",
        "mtp_kv_bytes_per_tok": round(mtp_kv_bytes_per_tok, 1),
        "mtp_kv_sharding": "REPLICATED across all 4 chips (n_kv_heads=1)",
        "prefill_scratch_bytes": scratch_peaks,
        "prefill_scratch_mib": {k: round(v / MiB, 1) for k, v in scratch_peaks.items()},
        "derived_capacity_tokens": {
            "single_stream_with_mtp_C4096": _max_ctx_for(True, scratch_peaks["C4096"], 1),
            "single_stream_with_mtp_C2048": _max_ctx_for(True, scratch_peaks["C2048"], 1),
            "single_stream_no_mtp_C4096": _max_ctx_for(False, scratch_peaks["C4096"], 1),
            "shared_pool_total_no_mtp_C2048": {
                f"B{b}": _max_ctx_for(False, scratch_peaks["C2048"], b)
                for b in (1, 2, 4, 8)
            },
            "shared_pool_total_no_mtp_C4096": {
                f"B{b}": _max_ctx_for(False, scratch_peaks["C4096"], b)
                for b in (1, 2, 4, 8)
            },
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return out


def main() -> int:
    build = sys.argv[1] if len(sys.argv) > 1 else "release"
    res = measure_build(build)
    out = Path(f"/home/ttuser/work/nemochonk/raw/d2_mem_budget_{build}.json")
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
