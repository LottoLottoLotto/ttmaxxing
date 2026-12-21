#!/usr/bin/env python3
"""D4b 1-chip tiny + real-dims pre-flight for NemoChonkShardMinPFilter."""
from __future__ import annotations

import json
import math
import signal
import struct
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.d3_ops import NemoChonkShardMinPFilter

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d4b_minp_tiny.json")


def decode_minp_row(row_u32: list[int]):
    max_idx = int(row_u32[0])
    max_val = struct.unpack("<f", struct.pack("<I", int(row_u32[1]) & 0xFFFFFFFF))[0]
    cnt = int(row_u32[2])
    ovf = int(row_u32[3])
    cands = {}
    for j in range(cnt):
        idx = int(row_u32[4 + 2 * j])
        val = struct.unpack("<f", struct.pack("<I", int(row_u32[4 + 2 * j + 1]) & 0xFFFFFFFF))[0]
        cands[idx] = val
    return max_idx, max_val, cnt, ovf, cands


def main():
    signal.alarm(60)
    dev = ttnn.open_device(device_id=0, trace_region_size=32 * 1024 * 1024)
    res = {"stage": "D4b NemoChonkShardMinPFilter 1-chip pre-flight"}
    try:
        # 1. Tiny (vocab=512, 4x2=8 cores, M=4) + Real (vocab=65536, 8x2=16 cores, M=4)
        for tag, V, gx, gy, M in [("tiny_512_M4", 512, 4, 2, 4), ("real_65536_M4", 65536, 8, 2, 4)]:
            torch.manual_seed(123)
            # Realistic peaked logits + 1 row that forces overflow (>126 tokens within 5.5 of max)
            lg = torch.randn(1, 1, M, V, dtype=torch.float32) * 2.5 - 10.0
            for r in range(M - 1):
                peaks = torch.randperm(V)[: (r + 1) * 7]
                lg[0, 0, r, peaks] = torch.linspace(4.0, 9.0, len(peaks))
            # Last row: 150 tokens within 5.5 of max -> must set overflow=1!
            lg[0, 0, M - 1, :150] = 8.0

            lg_tt = ttnn.from_torch(lg, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out_tt = ttnn.empty([1, 1, M, 256], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

            k = NemoChonkShardMinPFilter(dev, vocab_shard=V, rows=M, margin=5.5, grid_x=gx, grid_y=gy)
            k.run(lg_tt, out_tt)
            ttnn.synchronize_device(dev)

            # Repeat 10x to verify semaphore reset & measure latency
            t0 = time.perf_counter()
            for _ in range(10):
                k.run(lg_tt, out_tt)
            ttnn.synchronize_device(dev)
            avg_us = (time.perf_counter() - t0) * 1e6 / 10.0

            raw = ttnn.to_torch(out_tt)[0, 0].to(torch.int64).tolist()
            ok = True
            row_info = []
            for r in range(M):
                max_idx, max_val, cnt, ovf, cands = decode_minp_row(raw[r])
                ref_row = lg[0, 0, r]
                ref_max_val, ref_max_idx = float(ref_row.max().item()), int(ref_row.argmax().item())
                thresh = ref_max_val - 5.5
                ref_mask = ref_row >= thresh
                ref_idxs = set(ref_mask.nonzero(as_tuple=True)[0].tolist())
                if r < M - 1:
                    exact_set = (ovf == 0) and (set(cands.keys()) == ref_idxs) and (max_idx == ref_max_idx)
                    exact_vals = all(cands[i] == float(ref_row[i].item()) for i in ref_idxs) if exact_set else False
                    ok = ok and exact_set and exact_vals
                    row_info.append({"r": r, "cnt": cnt, "ref_cnt": len(ref_idxs), "ovf": ovf, "exact": exact_set and exact_vals})
                else:
                    ovf_ok = (ovf == 1) and (max_idx == ref_max_idx)
                    ok = ok and ovf_ok
                    row_info.append({"r": r, "cnt": cnt, "ref_cnt": len(ref_idxs), "ovf": ovf, "ovf_ok": ovf_ok})

            res[tag] = {"pass": ok, "avg_us": round(avg_us, 1), "rows": row_info}
            print(f"[{tag}] pass={ok} avg={avg_us:.1f} us rows={row_info}", flush=True)
            lg_tt.deallocate(True); out_tt.deallocate(True)
    finally:
        ttnn.close_device(dev)

    OUT_PATH.write_text(json.dumps(res, indent=2))
    assert all(res[k]["pass"] for k in ("tiny_512_M4", "real_65536_M4"))
    print("D4b MINP PREFLIGHT PASS", flush=True)


if __name__ == "__main__":
    main()
