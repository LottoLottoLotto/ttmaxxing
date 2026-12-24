#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Clearing the KV blocks of a new request: the right ones, all of them, nothing else, and how long it takes. 8 slots, 4 chips.

    stage_wipe_4chip.py --out raw/wipe.json

Every pool (K, V and indexer keys of 8 layers, K and V of the draft head) gets noise in the blocks of a request and in their
neighbours. After `prepare_blocks` the request's blocks must be zero on all chips, bit for bit, and the neighbours as they
were. The time is compared with a launch for every pool, as in release-1. Runs before any trace is captured.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL  # noqa: E402
from ttmx.kernels.kv_block_copy import copy_blocks, copy_lists_of, holds_rows  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.tests.stage_lone_append_4chip import chips, same  # noqa: E402
from ttmx.tests.stage_programs import run_before_capture  # noqa: E402

BLOCKS = 1100  # of the pool that the test uses


def lists() -> Dict[str, List[int]]:
    g = random.Random(4)
    out = {f"{n} in one piece": list(range(40, 40 + n)) for n in (1, 6, 8, 32, 128, 160, 512)}
    return {**out, **{f"{n} scattered": sorted(g.sample(range(1, BLOCKS), n)) for n in (8, 128, 512)}}


class Wipe:
    def __init__(self, adapter: NemoChonkAdapter) -> None:
        self.b, self.md = adapter._batched, adapter.sess.mesh_device
        kv = [pool for mi in self.b.dsa_ids for pool in (self.b.dsa_k_pool[mi], self.b.dsa_v_pool[mi])]
        self.pools = [*kv, *self.b.dsa_idx_k_pool.values(), self.b.mtp_k_pool, self.b.mtp_v_pool]
        self.noise = []
        for i, pool in enumerate(self.pools):
            numbers = torch.randn((1, 1, 64, int(pool.shape[-1])), generator=torch.Generator().manual_seed(i)).to(torch.bfloat16)
            self.noise.append(ttnn.from_torch(numbers, dtype=ttnn.bfloat16, layout=pool.layout, device=self.md, mesh_mapper=self.b.rep,
                                              memory_config=ttnn.DRAM_MEMORY_CONFIG))

    def one_launch_per_pool(self, blocks: Sequence[int]) -> None:
        for pool in self.pools:
            copy_blocks(self.b._empty_blocks[int(pool.shape[-1]), pool.layout], pool, [(0, b) for b in blocks])
        ttnn.synchronize_device(self.md)

    def ms(self, wipe: Callable[[Sequence[int]], None], blocks: Sequence[int], runs: int) -> float:
        wipe(blocks)  # compiles
        times = []
        for _ in range(runs):
            ttnn.synchronize_device(self.md)
            t0 = time.perf_counter()
            wipe(blocks)
            times.append((time.perf_counter() - t0) * 1e3)
        return round(statistics.median(times), 3)

    def wrong(self, blocks: Sequence[int]) -> List[str]:
        """What `prepare_blocks` leaves in these blocks, and changes in those next to them."""
        mine = set(blocks)
        others = sorted({n for b in blocks for n in (b - 1, b + 1) if 0 < n < BLOCKS} - mine)
        copy_lists_of([(noise, pool, [(0, b) for b in (*blocks, *others)]) for noise, pool in zip(self.noise, self.pools)])
        self.b.prepare_blocks(list(blocks))
        look = lambda some: some if len(some) <= 12 else [*some[:4], *some[len(some) // 2 : len(some) // 2 + 4], *some[-4:]]
        out = []
        for i, (noise, pool) in enumerate(zip(self.noise, self.pools)):
            full = chips(noise)
            for b in (*look(list(blocks)), *look(others)):
                for c, (got, was) in enumerate(zip(chips(ttnn.narrow(pool, 0, int(b), 1)), full)):
                    want = torch.zeros_like(was) if b in mine else was
                    if not same(got.reshape(want.shape), want):
                        out.append(f"pool {i}, block {b}, chip {c}: {'not zero' if b in mine else 'changed'}")
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default=str(ROOT / "raw" / "wipe.json"))
    args = ap.parse_args()
    os.environ.update({**SERVE_PREFILL, **SERVE_DECODE})
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg(), "cases": {}}

    def test(started: NemoChonkAdapter) -> None:
        if res["cases"]:
            return
        w = Wipe(started)
        res["rows"] = holds_rows(w.pools[0])
        for name, blocks in lists().items():
            wrong = w.wrong(blocks)
            res["cases"][name] = {"wrong": wrong[:8], "n_wrong": len(wrong), "ms": w.ms(w.b.prepare_blocks, blocks, args.runs),
                                  "ms_one_launch_per_pool": w.ms(w.one_launch_per_pool, blocks, args.runs)}
            print(f"[wipe] {name}: {json.dumps(res['cases'][name])}", flush=True)

    adapter: Optional[NemoChonkAdapter] = None
    try:
        with run_before_capture(test):
            adapter = NemoChonkAdapter(model_dir=os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"),
                                       stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=65536, max_slots=8, kv_pool_blocks=1200)
    finally:
        if adapter is not None:
            adapter.close()
    res["all_pass"] = len(res["cases"]) == len(lists()) and not any(c["n_wrong"] for c in res["cases"].values())
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(f"[wipe] all_pass={res['all_pass']}, wrote {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
