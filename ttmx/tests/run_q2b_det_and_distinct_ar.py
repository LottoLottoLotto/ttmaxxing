#!/usr/bin/env python3
"""Check why 100-prompt routing agreement between one_shot FP32 and interleaved FP32 was 99.9974%:
  1. Distinct-shard op test: 4 DIFFERENT random FP32 tensors across the 4 chips (one_shot vs interleaved).
  2. Same-build-twice determinism test: run prefill_chunked twice on the exact same build & prompt -> max_abs.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.models.nemochonk.model import NemoChonkModelTT
from ttmx.blocks.ops import all_reduce_tp, deallocate_oneshot_ar_pool, init_oneshot_ar_pool
from ttmx.models.nemochonk.prefill import prefill_chunked

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache_cand")
K1_CACHE = os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache_cand")


def main() -> int:
    out_path = Path("/home/ttuser/work/nemochonk/raw/q2b_det_and_distinct_ar.json")
    res = {}
    with DeviceSession(trace_region_size=64 * 1024 * 1024, deadline_s=180) as sess:
        md = sess.mesh_device
        g = torch.Generator().manual_seed(999)
        # 1. 4 DISTINCT shards across the 4 chips ([1, 1, 32, 4*3072] sharded along dim=3)
        x4 = torch.randn(1, 1, 32, 4 * 3072, generator=g, dtype=torch.float32) * 5.0
        ref_sum = sum(x4[:, :, :, i * 3072 : (i + 1) * 3072] for i in range(4))
        x_tt = ttnn.from_torch(
            x4, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=md,
            memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(md, dim=3),
        )
        y_il = all_reduce_tp(x_tt, consume_input=False, num_links=2, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(md)
        y_il_c = ttnn.to_torch(ttnn.get_device_tensors(y_il)[0]).float()
        y_il.deallocate(True)

        init_oneshot_ar_pool(md)
        y_os = all_reduce_tp(x_tt, consume_input=False, num_links=2, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(md)
        y_os_c = ttnn.to_torch(ttnn.get_device_tensors(y_os)[0]).float()
        y_os.deallocate(True)
        deallocate_oneshot_ar_pool(md)
        x_tt.deallocate(True)

        res["distinct_4shards_op"] = {
            "oneshot_vs_interleaved_max_abs": float((y_os_c - y_il_c).abs().max().item()),
            "oneshot_vs_interleaved_mean_abs": float((y_os_c - y_il_c).abs().mean().item()),
            "interleaved_vs_torch_max_abs": float((y_il_c - ref_sum).abs().max().item()),
            "oneshot_vs_torch_max_abs": float((y_os_c - ref_sum).abs().max().item()),
            "bit_exact": bool(float((y_os_c - y_il_c).abs().max().item()) == 0.0),
        }
        print("[distinct_4shards_op]", res["distinct_4shards_op"], flush=True)

        # 2. Same-build-twice determinism on prefill_chunked (two lengths: unaligned 177 + aligned 256)
        m = NemoChonkModelTT(md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=1024, session=sess, use_k1=True, k1_cache_dir=K1_CACHE)
        s6 = json.loads(Path("/home/ttuser/work/scratch/step6a_prompts.json").read_text())
        det = {}
        for L in (177, 256):
            seq = s6["seq_8k"][:L]
            lgs = []
            for _ in range(2):
                st = m.init_states(max_seq_len=1024)
                lg = prefill_chunked(m, seq, st, chunk_size=min(L, 256), session=sess, sync_final_device_state=False, return_all_logits=True, use_k3=True, aligned_wy_split=True).float().cpu()
                lgs.append(lg)
                for s in st.values():
                    s.deallocate()
            d = float((lgs[0] - lgs[1]).abs().max().item())
            det[f"L{L}"] = {"max_abs_run1_vs_run2": d, "bit_identical": bool(d == 0.0)}
            print(f"[same_build_twice L={L}] {det[f'L{L}']}", flush=True)
        res["same_build_twice_prefill"] = det
        m.deallocate()

    out_path.write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
