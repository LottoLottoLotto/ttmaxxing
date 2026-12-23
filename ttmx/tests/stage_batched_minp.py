#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of the logit kernels behind `TTMX_BATCHED_MINP`, on 1 or 4 chips, without the model.

For 1 (single user), 2, 4, 8 and 16 rows of generated logits: the min_p filter must report the exact argmax and exactly
the values of every token within its margin, flag an overflowing row and only that one, and the row copy must return
one row bit for bit. Also reports ms per launch, and ms to read one row against all rows as today.

Run with --chips 1 first. Every launch is killed after --deadline seconds.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession, SingleDeviceSession  # noqa: E402
from ttmx.kernels.d3_ops import (  # noqa: E402
    VOCAB_SHARD,
    NemoChonkLogitRow,
    NemoChonkShardArgmax,
    NemoChonkShardMinPFilter,
    decode_minp_rows,
)

MARGIN = 5.5


def make_logits(rows: int, vocab: int, g: torch.Generator) -> torch.Tensor:
    lg = torch.randn((rows, vocab), generator=g) - 6.0
    for r in range(rows):
        hot = torch.randint(0, vocab, (4 + 5 * r,), generator=g)
        lg[r, hot] = 12.0 - torch.rand((len(hot),), generator=g) * 6.0
    lg[0, 5] = lg[0, 70] = 20.0  # tied maximum: the lower token must win
    if rows > 1:
        lg[1, :400] = 11.5  # more candidates than fit
    return lg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips", type=int, choices=(1, 4), default=1)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--deadline", type=int, default=30)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    g = torch.Generator().manual_seed(0)
    vocab = args.chips * VOCAB_SHARD
    results: Dict[str, Any] = {}
    with (SingleDeviceSession(device_id=0) if args.chips == 1 else DeviceSession()) as sess:
        dev = sess.device if args.chips == 1 else sess.mesh_device
        shard = None if args.chips == 1 else ttnn.ShardTensor2dMesh(dev, dev.shape, dims=(None, -1))
        rep = None if args.chips == 1 else ttnn.ReplicateTensorToMesh(dev)

        def buffer(shape, dtype, memory):
            return ttnn.from_torch(torch.zeros(shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.int32),
                                   dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=rep,
                                   memory_config=memory)

        def launch(fn: Callable[[], Any]) -> float:
            """ms until `fn` has finished on the device, median of --reps after one warm-up."""
            times = []
            for i in range(args.reps + 1):
                ttnn.synchronize_device(dev)
                signal.alarm(args.deadline)
                t0 = time.perf_counter()
                fn()
                ttnn.synchronize_device(dev)
                times.append((time.perf_counter() - t0) * 1000.0)
                signal.alarm(0)
            return round(statistics.median(times[1:]), 4)

        row_k = NemoChonkLogitRow()
        row_out = buffer(row_k.shape, ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)

        def read_row() -> torch.Tensor:
            return torch.cat([ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(row_out)])

        for rows, grid_y in ((1, 2), (4, 2), (2, 4), (4, 4), (8, 4), (16, 4)):
            logits = make_logits(rows, vocab, g)
            lg = ttnn.from_torch(logits[None, None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                 mesh_mapper=shard, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = buffer((1, 1, rows, 256), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
            minp = NemoChonkShardMinPFilter(dev, vocab_shard=VOCAB_SHARD, rows=rows, margin=MARGIN, grid_x=8, grid_y=grid_y)
            ms = {"minp": launch(lambda: minp.run(lg, out))}
            raw = [ttnn.to_torch(t).reshape(rows, 256).tolist() for t in ttnn.get_device_tensors(out)]
            got = decode_minp_rows(raw, rows, MARGIN)
            checks = {
                "argmax": all(r.top1 == int((logits[i] == logits[i].max()).nonzero()[0]) for i, r in enumerate(got)),
                "values": all(logits[i, t].item() == v for i, r in enumerate(got) for t, v in zip(r.ids, r.values)),
                "complete": all(
                    r.overflow or set((logits[i] >= logits[i].max() - MARGIN).nonzero().flatten().tolist()) <= set(r.ids)
                    for i, r in enumerate(got)),
                "overflow": [i for i, r in enumerate(got) if r.overflow] == ([1] if rows > 1 else []),
            }
            if rows <= 8:
                am_out = buffer((1, 1, 1, 16), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
                argmax = NemoChonkShardArgmax(dev, vocab_shard=VOCAB_SHARD, rows=rows, grid_x=8, grid_y=2)
                ms["argmax"] = launch(lambda: argmax.run(lg, am_out))
                am_out.deallocate(True)
            same = []
            for r in sorted({0, rows - 1}):
                ms["row_copy"] = launch(lambda: row_k.run(lg, r, row_out))
                same.append(torch.equal(read_row(), logits[r]))
            checks["row_copy"] = all(same)
            ms["row_copy_and_read"] = launch(lambda: (row_k.run(lg, 0, row_out), read_row()))
            ms["read_all_rows"] = launch(lambda: [ttnn.to_torch(t) for t in ttnn.get_device_tensors(lg)])
            name = f"{rows} rows, {8 * grid_y} cores"
            results[name] = {**checks, "ms": ms, "pass": all(checks.values())}
            print(f"[batched-minp] {name}: {json.dumps(results[name])}", flush=True)
            for t in (lg, out):
                t.deallocate(True)
    ok = all(r["pass"] for r in results.values())
    path = Path(args.out or ROOT / "raw" / f"batched_minp_{args.chips}chip.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": "batched_minp", "chips": args.chips, "all_pass": ok, "rows": results}, indent=2))
    print(f"[batched-minp] {args.chips} chip(s): all_pass={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
