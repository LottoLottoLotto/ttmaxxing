#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage 1-chip check of the fused wide-residual read/write for chunked prefill (`TTMX_FUSED_WIDE_PREFILL`).

For C = 64, 512, 4096 rows of 3 FP32 streams [1, 1, C, 3072], against the current ops:
  - streams after the write, the read mix and the BF16 normed output: bit equality and max_abs;
  - ms per op (median, synchronized) and the DRAM rate this implies;
  - no program-cache growth when the read/write factors change (each layer has its own).

Last, a trial that is not in the engine: read + norm in row blocks with the intermediates in interleaved L1. It is
reported but does not affect the result; running out of L1 there is recorded, not fatal. It is not bit-equal,
probably because rms_norm picks a streaming kernel with other rounding when less L1 is free.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import SingleDeviceSession  # noqa: E402
from ttmx.blocks.ops import (  # noqa: E402
    make_compute_configs,
    to_norm_weight_fp32,
    wide_read_fused_tt,
    wide_read_tt,
    wide_write_fused_tt,
    wide_write_tt,
)

DIM, EPS = 3072, 1e-5
CHUNKS = (64, 512, 4096)
L1_BLOCK_ROWS = (1024, 2048)
# (read, write, retention) per simulated layer
FACTORS = (
    ([0.8131, 0.2718, 0.0931], [1.9137, 0.7123, 0.0117], [0.9531, 0.9017, 0.9999]),
    ([0.5, 0.31415927, 0.62], [1.0, 1.3333333, 0.25], [0.91, 0.975, 0.93]),
)
# DRAM bytes per stream element (FP32 = 4, BF16 = 2) that each step reads plus writes
STREAM_TRANSFERS = {"read": 12, "read_fused": 6, "write": 21, "write_fused": 9, "norm": 2, "typecast": 1.5}


def _host(t) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _compare(a: torch.Tensor, b: torch.Tensor) -> Dict[str, Any]:
    ints = torch.int32 if a.dtype == torch.float32 else torch.int16
    return {
        "bit_equal": torch.equal(a.contiguous().view(ints), b.contiguous().view(ints)),
        "max_abs": float((a.float() - b.float()).abs().max()),
    }


def _norm(x, weight, cfg):
    y = ttnn.rms_norm(x, epsilon=EPS, weight=weight, compute_kernel_config=cfg)
    out = ttnn.typecast(y, ttnn.bfloat16)
    y.deallocate(True)
    return out


def _read_norm_l1_blocks(streams: List, factors: List[float], weight, cfg, out, block_rows: int) -> None:
    """Fused read + rms_norm + typecast per row block, writing BF16 rows straight into `out`."""
    l1 = ttnn.L1_MEMORY_CONFIG
    for r0 in range(0, out.shape[2], block_rows):
        rows = [ttnn.narrow(s, 2, r0, block_rows) for s in streams]
        scale = [[ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, f)] for f in factors]
        m01 = ttnn.add(rows[0], rows[1], input_tensor_a_activations=scale[0], input_tensor_b_activations=scale[1],
                       memory_config=l1)
        x = ttnn.add(m01, rows[2], input_tensor_b_activations=scale[2], memory_config=l1)
        m01.deallocate(True)
        y = ttnn.rms_norm(x, epsilon=EPS, weight=weight, memory_config=l1, compute_kernel_config=cfg)
        x.deallocate(True)
        ttnn.typecast(y, ttnn.bfloat16, output_tensor=ttnn.narrow(out, 2, r0, block_rows))
        y.deallocate(True)


def run_chunk(dev, sess, C: int, weight, cfg, reps: int) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(C)

    def upload(scale: float):
        return ttnn.from_torch(
            torch.randn((1, 1, C, DIM), generator=g) * scale, device=dev, dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    ms: Dict[str, List[float]] = {}

    def timed(name: str, fn: Callable):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(dev)
        ms.setdefault(name, []).append((time.perf_counter() - t0) * 1000.0)
        return out

    base = [upload(s) for s in (1.0, 30.0, 0.05)]
    update = upload(3.0)

    def one_pass(read, write, suffix: str, factors):
        r, w, ret = factors
        streams = [ttnn.clone(s) for s in base]  # the write frees its input streams
        new = timed("write" + suffix, lambda: write(streams, update, w, ret))
        x = timed("read" + suffix, lambda: read(new, r))
        y = timed("norm", lambda: ttnn.rms_norm(x, epsilon=EPS, weight=weight, compute_kernel_config=cfg))
        out = timed("typecast", lambda: ttnn.typecast(y, ttnn.bfloat16))
        y.deallocate(True)
        return new, x, out

    results = []
    programs = None
    for i in range(reps + 1):
        factors = FACTORS[i % len(FACTORS)]
        tensors = {}
        for suffix, read, write in (("", wide_read_tt, wide_write_tt),
                                    ("_fused", wide_read_fused_tt, wide_write_fused_tt)):
            tensors[suffix] = one_pass(read, write, suffix, factors)
        if i == 0:  # compiled everything; later passes use other factors and must not compile again
            programs = int(dev.num_program_cache_entries())
            ms.clear()
        if i < len(FACTORS):
            (new_a, x_a, out_a), (new_b, x_b, out_b) = tensors[""], tensors["_fused"]
            for name, a, b in [(f"stream{k}", new_a[k], new_b[k]) for k in range(3)] + [("mix", x_a, x_b),
                                                                                      ("normed", out_a, out_b)]:
                results.append({"factors": i, "tensor": name, **_compare(_host(a), _host(b))})
        for new, x, out in tensors.values():
            for t in (*new, x, out):
                t.deallocate(True)
        sess.check_health(f"C={C} pass {i}")
    programs_after = int(dev.num_program_cache_entries())

    med = {k: round(statistics.median(v), 3) for k, v in ms.items()}
    stream_bytes = C * DIM * 4
    row = {
        "ms_median": med,
        "dram_gb_s": {k: round(STREAM_TRANSFERS[k] * stream_bytes / (med[k] * 1e6), 1) for k in med},
        "ms_read_norm": [round(med[k] + med["norm"] + med["typecast"], 3) for k in ("read", "read_fused")],
        # 100 read+norm and 72 writes per chunk
        "ms_per_chunk": [round(100 * (med["read" + s] + med["norm"] + med["typecast"]) + 72 * med["write" + s], 1)
                         for s in ("", "_fused")],
        "max_abs": max(r["max_abs"] for r in results),
        "compare": results,
        "program_cache": [programs, programs_after],
        "pass": all(r["bit_equal"] for r in results) and programs == programs_after,
    }
    for t in (*base, update):
        t.deallocate(True)
    return row


def run_l1_trial(dev, sess, C: int, weight, cfg, reps: int) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(1)
    streams = [
        ttnn.from_torch(torch.randn((1, 1, C, DIM), generator=g), device=dev, dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(3)
    ]
    x = wide_read_fused_tt(streams, FACTORS[0][0])
    ref_tt = _norm(x, weight, cfg)
    ref = _host(ref_tt)
    trial: Dict[str, Any] = {}
    for block_rows in L1_BLOCK_ROWS:
        out = ttnn.empty([1, 1, C, DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ts = []
        try:
            for _ in range(reps + 1):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                _read_norm_l1_blocks(streams, FACTORS[0][0], weight, cfg, out, block_rows)
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
        except RuntimeError as e:  # does not fit in L1; nothing was launched for the failed op
            trial[str(block_rows)] = {"error": str(e)[:300]}
            break
        trial[str(block_rows)] = {"ms_read_norm": round(statistics.median(ts[1:]), 3), **_compare(ref, _host(out))}
        out.deallocate(True)
        sess.check_health(f"L1 trial {block_rows}")
    return trial


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "raw" / "fused_wide_1chip.json"))
    ap.add_argument("--deadline", type=float, default=120.0)
    ap.add_argument("--no-l1-trial", action="store_true")
    args = ap.parse_args()

    out: Dict[str, Any] = {"stage": "fused_wide_1chip", "chunks": {}}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with SingleDeviceSession(device_id=0, deadline_s=args.deadline) as sess:
        dev = sess.device
        cfg = make_compute_configs(dev)["hifi4_fp32"]
        weight = to_norm_weight_fp32(dev, torch.rand(DIM, generator=torch.Generator().manual_seed(9)) + 0.5)
        for C in CHUNKS:
            row = run_chunk(dev, sess, C, weight, cfg, args.reps)
            out["chunks"][str(C)] = row
            print(f"[fused-wide-1chip] C={C}: {json.dumps({k: v for k, v in row.items() if k != 'compare'})}", flush=True)
        out["all_pass"] = all(r["pass"] for r in out["chunks"].values())
        out_path.write_text(json.dumps(out, indent=2))
        if not args.no_l1_trial:
            out["l1_block_trial_c4096"] = run_l1_trial(dev, sess, max(CHUNKS), weight, cfg, args.reps)
            print(f"[fused-wide-1chip] L1 trial: {json.dumps(out['l1_block_trial_c4096'])}", flush=True)
            out_path.write_text(json.dumps(out, indent=2))
    print(f"[fused-wide-1chip] all_pass={out['all_pass']} -> {out_path}", flush=True)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
