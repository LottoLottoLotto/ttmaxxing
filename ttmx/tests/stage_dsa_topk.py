#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check: the sparse top-k of decode is exact for every score distribution and every start threshold.

For 1, 4 and 8 lanes and contexts of 32K, 122K and 250K, with scattered blocks: every distribution of
test_dsa_topk_cpu.py, and real indexer scores if --scores exists (captured at 32K; longer contexts repeat them with 2%
noise). Each is searched from adversarial thresholds, and right after the same lane has served a 50-token prompt and
after another long context. The selected positions must equal the CPU's selection from the same FP32 scores. Reports ms
of a step that starts from a good threshold (hit) and from none (miss).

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
from typing import Any, Dict, List

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import numpy as np
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.backend.ttnn.lifecycle import DeviceSession, SingleDeviceSession  # noqa: E402
from ttmx.kernels.dsa_topk_indices import MAX_WORKER_CAND, run_dsa_topk_pipeline, workers_per_lane_for_B  # noqa: E402
from ttmx.tests.test_dsa_topk_cpu import K, THRESHOLDS, best_positions, scatter, score_cases  # noqa: E402

BLOCKS = 4096  # 262,144 positions, the engine's full pool per user
LENGTHS = (32_700, 122_000, 250_000)


def real_scores(path: Path, n: int) -> np.ndarray:
    d = torch.load(path, weights_only=False, mmap=True)[32768]
    head = torch.relu(torch.einsum("hd,sd->hs", d["idx_q_tail"][0], d["idx_k"].float()))
    one = torch.einsum("h,hs->s", d["idx_w_tail"][0], head)[: d["pos0"]].numpy()
    rng = np.random.default_rng(0)
    parts = [one * (np.exp(rng.normal(size=len(one)) * 0.02) if i else 1.0) for i in range(-(-n // len(one)))]
    return np.concatenate(parts)[:n].astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips", type=int, choices=(1, 4), default=1)
    ap.add_argument("--lanes", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--deadline", type=int, default=30)
    ap.add_argument("--scores", default="/home/ttuser/work/scratch/p1_real_dsa_8k_32k.pt")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    results: Dict[str, Any] = {}
    with (SingleDeviceSession(device_id=0) if args.chips == 1 else DeviceSession()) as sess:
        dev = sess.device if args.chips == 1 else sess.mesh_device
        rep = None if args.chips == 1 else ttnn.ReplicateTensorToMesh(dev)

        def host(data, dtype=ttnn.uint32):
            if dtype == ttnn.float32:
                return ttnn.from_torch(torch.from_numpy(data)[None, None], dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            return ttnn.from_torch(torch.from_numpy(np.asarray(data, dtype=np.int32)), dtype=dtype,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)

        def device(shape, dtype=ttnn.uint32):
            fill = np.zeros(shape, dtype=np.float32 if dtype == ttnn.float32 else np.int32)
            return ttnn.to_device(host(fill, dtype), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def read(t) -> List[np.ndarray]:
            return [ttnn.to_torch(x).numpy().astype(np.int64) for x in ttnn.get_device_tensors(t)]

        for B in args.lanes:
            W = workers_per_lane_for_B(B, max_s=BLOCKS * 64)
            scores, pos = device((32, BLOCKS * 64), ttnn.float32), device((B,), ttnn.int32)
            table, coarse, meta = device((B, BLOCKS), ttnn.int32), device((B * W, 1024)), device((B, 16))
            cand, counts = device((B * W, MAX_WORKER_CAND * 2)), device((B * W, 16))
            idx, length = device((B, K)), device((B, 16))

            def load(lanes: List[np.ndarray]) -> None:
                rows, blocks = scatter(lanes, BLOCKS)
                ttnn.copy_host_to_device_tensor(host(rows, ttnn.float32), scores)
                ttnn.copy_host_to_device_tensor(host(blocks, ttnn.int32), table)
                ttnn.copy_host_to_device_tensor(host([len(s) - 1 for s in lanes], ttnn.int32), pos)

            def set_threshold(tau: int) -> None:
                state = np.zeros((B, 16), dtype=np.int32)
                state[:, 3] = tau
                ttnn.copy_host_to_device_tensor(host(state), meta)

            def search() -> float:
                ttnn.synchronize_device(dev)
                signal.alarm(args.deadline)
                t0 = time.perf_counter()
                run_dsa_topk_pipeline(scores, pos, table, coarse, meta, cand, counts, idx, length, B=B, K=K,
                                      max_blocks=BLOCKS, max_seq_len=BLOCKS * 64)
                ttnn.synchronize_device(dev)
                signal.alarm(0)
                return (time.perf_counter() - t0) * 1000.0

            for n in LENGTHS:
                cases = score_cases(n, seed=n)
                if Path(args.scores).is_file():
                    cases["real"] = real_scores(Path(args.scores), n)
                failed: List[str] = []
                rounding = 0

                def check(want: List[np.ndarray], what: str) -> None:
                    for chip, (sel, lens) in enumerate(zip(read(idx), read(length))):
                        for b in range(B):
                            if not np.array_equal(sel[b, : lens[b, 0]], want[b]):
                                failed.append(f"{what}, lane {b}, chip {chip}")

                row: Dict[str, Any] = {"ms": {}}
                names = list(cases)
                for i, name in enumerate(names):
                    lanes = [cases[names[(i + b) % len(names)]][: n - 7 * b] for b in range(B)]
                    want = [best_positions(s) for s in lanes]
                    for s, w in zip(lanes, want):  # does ignoring the last 6 mantissa bits ever matter?
                        full = np.lexsort((np.arange(len(s)), -s.astype(np.float64)))[:K]
                        rounding += len(np.setdiff1d(full, w)) > 0
                    for tau in THRESHOLDS:
                        load(lanes)
                        set_threshold(tau)
                        search()
                        check(want, f"{name}, threshold {tau}")
                    # The lane serves a short prompt, then this context; then another context, then this one again.
                    for past in ([s[:50] for s in lanes], [s[::-1].copy() for s in lanes]):
                        load(past)
                        search()
                        load(lanes)
                        search()
                        check(want, f"{name}, after {len(past[0])} other tokens")
                    if name in ("real", "smooth", "one coarse bin, rising"):
                        hit = statistics.median(search() for _ in range(args.reps))
                        miss = []
                        for _ in range(args.reps):
                            set_threshold(0)
                            miss.append(search())
                        row["ms"][name] = {"hit": round(hit, 3), "miss": round(statistics.median(miss), 3)}
                    sess.check_health(f"B={B} n={n} {name}")
                row.update(cases=len(names), failed=failed[:10], failures=len(failed),
                           lanes_where_fp32_order_differs=rounding)
                row["pass"] = not failed
                results[f"B={B}, {n} tokens"] = row
                print(f"[dsa-topk] B={B}, {n} tokens: {json.dumps(row)}", flush=True)
            for t in (scores, pos, table, coarse, meta, cand, counts, idx, length):
                t.deallocate(True)
    ok = all(r["pass"] for r in results.values())
    path = Path(args.out or ROOT / "raw" / f"dsa_topk_{args.chips}chip.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": "dsa_topk", "chips": args.chips, "all_pass": ok, "rows": results}, indent=2))
    print(f"[dsa-topk] {args.chips} chip(s): all_pass={ok} -> {path}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
