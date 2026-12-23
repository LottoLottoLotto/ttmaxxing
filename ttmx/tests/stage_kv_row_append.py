#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of the one-launch cache append against tt-metal's update, one row at a time.

Two sets of K, V and indexer caches start with the same random contents. For B = 2, 4 and 8 users, with scattered
blocks and one unused lane at B >= 4, both paths append the same rows for 70 steps, which takes every user across tile
(32), block (64) and page-table (1,024) borders; then the whole caches must be bit-equal. Then one, two and four
consecutive positions of one user in one step, as plain and verify steps do, in a shared pool and in the cache of a server
with one slot, which begins with block 0. Also reports traced ms per append of one DSA layer.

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
from types import SimpleNamespace
from typing import Any, Dict, List

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession, SingleDeviceSession  # noqa: E402
from ttmx.blocks.dsa import DSALayerTT  # noqa: E402
from ttmx.kernels.kv_row_append import append_kv_rows  # noqa: E402

BLOCKS, TABLE = 200, 33  # pool blocks and blocks per user; 33 entries do not fill a whole 64-byte chunk
WIDTHS = (256, 256, 128)  # K, V, indexer
STARTS = (0, 31, 63, 1000, 27, 1023, 60, 2040)  # first position of each user
TRACED = 16


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips", type=int, choices=(1, 4), default=1)
    ap.add_argument("--steps", type=int, default=70)
    ap.add_argument("--deadline", type=int, default=30)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    g = torch.Generator().manual_seed(0)
    results: Dict[str, Any] = {}
    with (SingleDeviceSession(device_id=0) if args.chips == 1 else DeviceSession()) as sess:
        dev = sess.device if args.chips == 1 else sess.mesh_device
        rep = None if args.chips == 1 else ttnn.ReplicateTensorToMesh(dev)

        def tile(data: torch.Tensor, memory):
            return ttnn.from_torch(data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep,
                                   memory_config=memory)

        def ints(data):
            return ttnn.from_torch(torch.tensor(data, dtype=torch.int32), dtype=ttnn.int32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=rep,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def random_rows(*shape) -> torch.Tensor:
            t = torch.randn(shape, generator=g) * 10.0 ** torch.randint(-3, 3, (*shape[:-1], 1), generator=g)
            t[..., ::37] = 0.0
            return t.to(torch.bfloat16)

        def shard(width: int):
            return ttnn.create_sharded_memory_config(
                shape=(32, width), core_grid=ttnn.CoreGrid(x=1, y=1), strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)

        layer = SimpleNamespace(head_dim=WIDTHS[0], idx_head_dim=WIDTHS[2], kv_sh_mem=shard(WIDTHS[0]),
                                idx_kv_sh_mem=shard(WIDTHS[2]))

        def today(rows, pools, B, buf):
            DSALayerTT._append_per_lane(layer, *rows, *pools, B, buf["pos_rows"], buf["table_rows"])

        def fused(rows, pools, B, buf):
            append_kv_rows(list(zip(rows, pools)), buf["pos"], buf["table"], rows=B, first_block=buf["first_block"])
            for t in rows:
                t.deallocate(True)

        def buffers(positions: List[int], tables: List[List[int]], first_block: int):
            return {"first_block": first_block, "pos": ints(positions), "table": ints(tables), "pos_rows": [ints([p]) for p in positions],
                    "table_rows": [ints([t]) for t in tables]}

        def free(buf) -> None:
            for name, v in buf.items():
                for t in v if isinstance(v, list) else [v] if name != "first_block" else []:
                    t.deallocate(True)

        def guarded(fn) -> None:
            signal.alarm(args.deadline)
            fn()
            ttnn.synchronize_device(dev)
            signal.alarm(0)

        cases = [(f"B={B}", B, False, 1) for B in (2, 4, 8)] + [(f"{B} rows of one user", B, True, 1) for B in (1, 2, 4)]
        cases += [(f"{B} rows of one user, own cache", B, True, 0) for B in (1, 2, 4)]
        for name, B, one_user, first_block in cases:
            start = [random_rows(BLOCKS, 1, 64, w) for w in WIDTHS]
            pools = {k: [tile(t, ttnn.DRAM_MEMORY_CONFIG) for t in start] for k in ("today", "fused")}
            order = (torch.randperm(BLOCKS - 1, generator=g) + 1).tolist()
            tables = [[0] * TABLE for _ in range(B)]
            first = [STARTS[0 if one_user else b] + (b if one_user else 0) for b in range(B)]
            stride = B if one_user else 1
            for b in range(B):
                for blk in range(first[b] // 64, (first[b] + args.steps * stride) // 64 + 1):
                    tables[b][blk] = blk if first_block == 0 else tables[0][blk] if one_user and tables[0][blk] else order.pop()
            for step in range(args.steps):
                positions = [p + step * stride for p in first]
                if not one_user and B >= 4:
                    positions[2] = -1
                buf = buffers(positions, tables, first_block)
                new = [random_rows(1, 1, B, w) for w in WIDTHS]
                for which, append in (("today", today), ("fused", fused)):
                    guarded(lambda: append([tile(t, ttnn.L1_MEMORY_CONFIG) for t in new], pools[which], B, buf))
                free(buf)
            equal, changed = True, False
            for i in range(len(WIDTHS)):
                a, b = ([ttnn.to_torch(t) for t in ttnn.get_device_tensors(pools[k][i])] for k in ("today", "fused"))
                equal &= all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(a, b))
                changed |= not torch.equal(a[0], start[i])

            # Traced, as in the engine: TRACED appends of the same rows (each path frees its own copy of them).
            buf = buffers([p + 1 for p in first], tables, first_block)
            source = [tile(random_rows(1, 1, B, w), ttnn.L1_MEMORY_CONFIG) for w in WIDTHS]
            ms = {}
            clones = {"clone only": lambda rows, *_: [t.deallocate(True) for t in rows], "today": today, "fused": fused}
            for which, append in clones.items():
                def body(pool=pools["fused" if which == "fused" else "today"], append=append) -> None:
                    for _ in range(TRACED):
                        append([ttnn.clone(t) for t in source], pool, B, buf)
                guarded(body)
                with sess.capture_trace(which):
                    body()
                times = []
                for _ in range(12):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    guarded(lambda: sess.execute_trace(which, blocking=False))
                    times.append((time.perf_counter() - t0) * 1000.0)
                sess.release_trace(which)
                ms[which] = statistics.median(times) / TRACED
            row = {
                "bit_equal": equal, "caches_changed": changed,
                "traced_ms_per_layer": {k: round(ms[k] - ms["clone only"], 4) for k in ("today", "fused")},
                "pass": equal and changed,
            }
            results[name] = row
            print(f"[kv-row-append] {name}: {json.dumps(row)}", flush=True)
            free(buf)
            for t in (*source, *pools["today"], *pools["fused"]):
                t.deallocate(True)
    ok = all(r["pass"] for r in results.values())
    path = Path(args.out or ROOT / "raw" / f"kv_row_append_{args.chips}chip.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": "kv_row_append", "chips": args.chips, "all_pass": ok, "cases": results}, indent=2))
    print(f"[kv-row-append] {args.chips} chip(s): all_pass={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
