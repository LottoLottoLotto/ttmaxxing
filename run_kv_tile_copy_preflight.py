#!/usr/bin/env python3
"""Staged pre-flight for `nemochonk_kv_tile_copy.cpp` (1-chip tiny + 4-chip real + dispatch ping)."""
from __future__ import annotations

import sys
import time
import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.kv_tile_copy import copy_tiles_to_paged_kv
from nemochonk_tt.lifecycle import DeviceSession


def test_copy(dev, rep, max_seq: int, pos0: int, C: int, D: int, dtype, label: str):
    num_blocks = max_seq // 64
    pt_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    dst_ref = torch.zeros((max_seq, D), dtype=pt_dtype)
    src_pt = torch.randn((C, D), dtype=pt_dtype)
    dst_ref[pos0 : pos0 + C] = src_pt

    dst_tt = ttnn.from_torch(
        torch.zeros((num_blocks, 1, 64, D), dtype=pt_dtype),
        device=dev, dtype=dtype, layout=ttnn.TILE_LAYOUT,
        mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    src_tt = ttnn.from_torch(
        src_pt.reshape(1, 1, C, D),
        device=dev, dtype=dtype, layout=ttnn.TILE_LAYOUT,
        mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.synchronize_device(dev)
    copy_tiles_to_paged_kv(src_tt, dst_tt, pos0=pos0, C=C, head_dim=D)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    copy_tiles_to_paged_kv(src_tt, dst_tt, pos0=pos0, C=C, head_dim=D)
    ttnn.synchronize_device(dev)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    got_t = ttnn.to_torch(ttnn.get_device_tensors(dst_tt)[0] if rep is not None else dst_tt).reshape(max_seq, D)
    max_diff = float((got_t.float() - dst_ref.float()).abs().max().item())
    assert max_diff == 0.0, f"[{label}] max_diff={max_diff}"
    print(f"[{label}] EXACT 0.0 in {dt_ms:.3f} ms (pos0={pos0}, C={C}, D={D})", flush=True)
    src_tt.deallocate(True); dst_tt.deallocate(True)


def main():
    # Stage 1: 1-chip tiny
    d0 = ttnn.open_device(device_id=0)
    try:
        test_copy(d0, None, max_seq=256, pos0=0, C=64, D=256, dtype=ttnn.bfloat16, label="S1_tiny_bf16_pos0")
        test_copy(d0, None, max_seq=256, pos0=96, C=64, D=256, dtype=ttnn.bfloat16, label="S1_tiny_bf16_pos96")
        test_copy(d0, None, max_seq=256, pos0=64, C=64, D=128, dtype=ttnn.bfloat16, label="S1_tiny_mtp128")
        test_copy(d0, None, max_seq=256, pos0=32, C=64, D=64, dtype=ttnn.float32, label="S1_tiny_ik_fp32")
    finally:
        ttnn.synchronize_device(d0)
        ttnn.close_device(d0)

    # Stage 3: 4-chip real (32K cache, C=2048) + dispatch ping
    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=120.0) as sess:
        md = sess.mesh_device
        rep4 = ttnn.ReplicateTensorToMesh(md)
        test_copy(md, rep4, max_seq=33280, pos0=6144, C=2048, D=256, dtype=ttnn.bfloat16, label="S3_4chip_dsa_2048")
        test_copy(md, rep4, max_seq=33280, pos0=6144, C=2048, D=128, dtype=ttnn.bfloat16, label="S3_4chip_mtp_2048")
        a = ttnn.from_torch(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep4)
        b = ttnn.add(a, a)
        ttnn.synchronize_device(md)
        for ci, d in enumerate(ttnn.get_device_tensors(b)):
            assert float(ttnn.to_torch(d)[0, 0, 0, 0].item()) == 2.0
        a.deallocate(True); b.deallocate(True)
        print("[DISPATCH PING 4/4 CHIPS] PASS", flush=True)


if __name__ == "__main__":
    main()
