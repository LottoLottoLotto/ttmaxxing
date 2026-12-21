# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Staged S1 (1-chip, 30s deadline) + S3 (4-chip) test for nemochonk_pool_slot_op."""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import torch
import ttnn

from ttmx.backend.ttnn.lifecycle import DeviceSession
from ttmx.kernels.pool_slot_op import run_pool_slot_op

os.environ["TT_METAL_TRACE_ALLOC_TRACKING"] = "1"


def _alarm_handler(signum, frame):
    raise TimeoutError("S1 30s internal deadline exceeded!")


def run_s1_1chip() -> dict:
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(30)
    t0 = time.perf_counter()
    dev = ttnn.open_device(device_id=0)
    try:
        # Test S-like shape [1, 8*6, 128, 64] (48 tiles/slot) and conv-like [1, 8*6, 96, 32] (18 tiles/slot)
        torch.manual_seed(1234)
        pool_pt = torch.randn(1, 8 * 6, 128, 64, dtype=torch.float32)
        src_pt = torch.randn(1, 6, 128, 64, dtype=torch.float32)

        pool_tt = ttnn.from_torch(pool_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        src_tt = ttnn.from_torch(src_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        # 1. mode=0: zero slot 3
        run_pool_slot_op(dev, mode=0, src=pool_tt, dst=pool_tt, dst_tile_offset=3 * 48, num_tiles=48, max_tiles=64)
        ttnn.synchronize_device(dev)
        got0 = ttnn.to_torch(pool_tt).float()
        exp0 = pool_pt.clone()
        exp0[:, 3 * 6 : 4 * 6, :, :] = 0.0
        err_zero = float((got0 - exp0).abs().max().item())

        # 2. mode=1: copy src into slot 5
        run_pool_slot_op(dev, mode=1, src=src_tt, dst=pool_tt, dst_tile_offset=5 * 48, num_tiles=48, max_tiles=64)
        ttnn.synchronize_device(dev)
        got1 = ttnn.to_torch(pool_tt).float()
        exp1 = exp0.clone()
        exp1[:, 5 * 6 : 6 * 6, :, :] = src_pt
        err_copy = float((got1 - exp1).abs().max().item())

        # 3. conv-like shape [1, 8*6, 96, 32] (18 tiles/slot)
        conv_pt = torch.randn(1, 8 * 6, 96, 32, dtype=torch.float32)
        csrc_pt = torch.randn(1, 6, 96, 32, dtype=torch.float32)
        conv_tt = ttnn.from_torch(conv_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        csrc_tt = ttnn.from_torch(csrc_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        run_pool_slot_op(dev, mode=0, src=conv_tt, dst=conv_tt, dst_tile_offset=7 * 18, num_tiles=18, max_tiles=64)
        run_pool_slot_op(dev, mode=1, src=csrc_tt, dst=conv_tt, dst_tile_offset=2 * 18, num_tiles=18, max_tiles=64)
        ttnn.synchronize_device(dev)
        gotc = ttnn.to_torch(conv_tt).float()
        expc = conv_pt.clone()
        expc[:, 7 * 6 : 8 * 6, :, :] = 0.0
        expc[:, 2 * 6 : 3 * 6, :, :] = csrc_pt
        err_conv = float((gotc - expc).abs().max().item())
    finally:
        ttnn.close_device(dev)

    signal.alarm(0)
    return {
        "stage": "S1_1chip",
        "err_zero_S": err_zero,
        "err_copy_S": err_copy,
        "err_conv": err_conv,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pass": (err_zero == 0.0 and err_copy == 0.0 and err_conv == 0.0),
    }


def run_s3_4chip() -> dict:
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(60)
    t0 = time.perf_counter()
    with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=60.0) as sess:
        md = sess.mesh_device
        shard_mapper = ttnn.ShardTensor2dMesh(md, md.shape, dims=(None, 1))
        torch.manual_seed(5678)
        # 4 chips x 8 slots x 6 heads = 192 dim-1 channels total (48 per chip)
        pool_chips = [torch.randn(1, 8 * 6, 128, 64, dtype=torch.float32) for _ in range(4)]
        src_chips = [torch.randn(1, 6, 128, 64, dtype=torch.float32) for _ in range(4)]
        pool_tt = ttnn.from_torch(
            torch.cat(pool_chips, dim=1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=md, mesh_mapper=shard_mapper, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        src_tt = ttnn.from_torch(
            torch.cat(src_chips, dim=1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=md, mesh_mapper=shard_mapper, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        run_pool_slot_op(md, mode=0, src=pool_tt, dst=pool_tt, dst_tile_offset=1 * 48, num_tiles=48, max_tiles=64)
        run_pool_slot_op(md, mode=1, src=src_tt, dst=pool_tt, dst_tile_offset=6 * 48, num_tiles=48, max_tiles=64)
        ttnn.synchronize_device(md)
        got_chips = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(pool_tt)]
        max_err = 0.0
        for c in range(4):
            exp = pool_chips[c].clone()
            exp[:, 1 * 6 : 2 * 6, :, :] = 0.0
            exp[:, 6 * 6 : 7 * 6, :, :] = src_chips[c]
            max_err = max(max_err, float((got_chips[c] - exp).abs().max().item()))

        # Time 32 layers x (S + conv) = 64 launches
        t_bench0 = time.perf_counter()
        for _ in range(32):
            run_pool_slot_op(md, mode=0, src=pool_tt, dst=pool_tt, dst_tile_offset=0, num_tiles=48, max_tiles=64)
            run_pool_slot_op(md, mode=0, src=pool_tt, dst=pool_tt, dst_tile_offset=0, num_tiles=18, max_tiles=64)
        ttnn.synchronize_device(md)
        zero_32l_ms = (time.perf_counter() - t_bench0) * 1000.0

    signal.alarm(0)
    return {
        "stage": "S3_4chip",
        "max_err_4chip": max_err,
        "zero_32layers_ms": round(zero_32l_ms, 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pass": (max_err == 0.0),
    }


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "s1"
    res = run_s1_1chip() if stage == "s1" else run_s3_4chip()
    print(json.dumps(res, indent=2), flush=True)
    out = Path(f"/home/ttuser/work/nemochonk/raw/m3a_pool_slot_op_{stage}.json")
    out.write_text(json.dumps(res, indent=2) + "\n")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
