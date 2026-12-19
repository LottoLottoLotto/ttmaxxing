"""D3-MoE & D4 1-chip tiny + real-dims pre-flight for NemoChonkClampedRelu2 and NemoChonkShardArgmax."""
from __future__ import annotations

import json
import signal
import struct
import time
from pathlib import Path

import torch
import ttnn

from nemochonk_tt.d3_ops import NemoChonkClampedRelu2, NemoChonkShardArgmax
from nemochonk_tt.lifecycle import SingleDeviceSession

OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/d3_moe_d4_tiny.json")


def main():
    signal.alarm(45)
    res = {"stage": "D3-MoE ClampedRelu2 + D4 ShardArgmax 1-chip pre-flight"}
    with SingleDeviceSession(device_id=0, trace_region_size=32 * 1024 * 1024, deadline_s=45) as sess:
        dev = sess.device
        # 1. ClampedRelu2 tiny (dim=256, 4x2) & real (dim=1024, 8x4, M=4)
        for tag, dim, gx, gy, M in [("tiny_256", 256, 4, 2, 1), ("real_1024_M4", 1024, 8, 4, 4)]:
            torch.manual_seed(0)
            x_t = torch.randn(1, 1, M, dim, dtype=torch.float32) * 8.0
            ref = (torch.relu(16.0 * torch.tanh(x_t / 16.0)).pow(2)).to(torch.bfloat16).float()
            x_tt = ttnn.from_torch(x_t, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
            o_tt = ttnn.empty([1, 1, M, dim], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            k = NemoChonkClampedRelu2(dev, dim=dim, clamp_scale=16.0, grid_x=gx, grid_y=gy)
            k.run(x_tt, o_tt)
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(o_tt)[0, 0, :M, :dim].float()
            da, db = got.reshape(-1) - got.mean(), ref.reshape(-1) - ref.mean()
            pcc = float((da * db).sum() / (da.norm() * db.norm() + 1e-12))
            max_abs = float((got - ref).abs().max().item())
            res[f"cr2_{tag}"] = {"pcc": round(pcc, 7), "max_abs": round(max_abs, 5)}
            print(f"[CR2 {tag}] PCC={pcc:.7f} max_abs={max_abs:.5f}", flush=True)
            assert pcc >= 0.99999

        # 2. ShardArgmax tiny (V=1024, M=4) & real (V=65536, M=1 & M=4) + traced latency
        for tag, V, M in [("tiny_1024_M4", 1024, 4), ("real_65536_M1", 65536, 1), ("real_65536_M4", 65536, 4)]:
            torch.manual_seed(17)
            lg_t = torch.randn(1, 1, M, V, dtype=torch.float32) * 5.0
            # Include negative-only row to test negative IEEE-754 ordering!
            lg_t[0, 0, 0, :] = -torch.abs(lg_t[0, 0, 0, :]) - 1.0
            ref_idx = lg_t[0, 0, :M, :].argmax(dim=-1).tolist()
            ref_val = lg_t[0, 0, :M, :].max(dim=-1).values.tolist()

            lg_tt = ttnn.from_torch(lg_t, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out_tt = ttnn.empty([1, 1, 1, 16], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            ka = NemoChonkShardArgmax(dev, vocab_shard=V, rows=M, grid_x=8, grid_y=2)
            ka.run(lg_tt, out_tt)
            ttnn.synchronize_device(dev)
            raw = ttnn.to_torch(out_tt).reshape(-1).to(torch.int64).tolist()
            got_idx = [int(raw[2 * r]) for r in range(M)]
            got_val = [struct.unpack("<f", struct.pack("<I", raw[2 * r + 1] & 0xFFFFFFFF))[0] for r in range(M)]
            exact_idx = (got_idx == ref_idx)
            exact_val = all(abs(a - b) == 0.0 for a, b in zip(got_val, ref_val))
            res[f"am_{tag}"] = {"exact_idx": exact_idx, "exact_val": exact_val, "got_idx": got_idx, "ref_idx": ref_idx}
            print(f"[Argmax {tag}] exact_idx={exact_idx} exact_val={exact_val}", flush=True)
            assert exact_idx and exact_val

            if tag == "real_65536_M1":
                with sess.capture_trace("am_m1", cq_id=0):
                    for _ in range(32):
                        ka.run(lg_tt, out_tt)
                try:
                    for _ in range(3):
                        sess.execute_trace("am_m1", cq_id=0, blocking=False)
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    for _ in range(50):
                        sess.execute_trace("am_m1", cq_id=0, blocking=False)
                    ttnn.synchronize_device(dev)
                    us = (time.perf_counter() - t0) * 1e6 / (50 * 32)
                finally:
                    sess.release_trace("am_m1")
                res["am_real_65536_M1_traced_us"] = round(us, 2)
                print(f"[Argmax 65536 M=1 traced] {us:.2f} us/call", flush=True)

        OUT_PATH.write_text(json.dumps(res, indent=2))
        print("D3-MoE & D4 1-CHIP PRE-FLIGHT PASSED!", flush=True)


if __name__ == "__main__":
    main()
