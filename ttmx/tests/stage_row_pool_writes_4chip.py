#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Prefill into a KV pool of rows against one of tiles, in the whole model. 8-slot server, 4 chips.

    stage_row_pool_writes_4chip.py --out raw/row_pool_writes.json

A second pool for K and V, in rows, lies next to the server's own, and every prompt is prefilled into both in turn: by the traces
of short prompts, in chunks, padded or not, alone and next to other users' slots, with KV blocks in one piece and scattered. Equal
must be, bit for bit: the first token, K, V and index keys of all layers on all chips, and the recurrent states of the first, a
middle and the last layer. Above 2,048 tokens the prompt reads its own rows back, so those also stand for the reads of prefill.

Rule: the median time of the whole prefill is not longer by more than 1% (and 1 ms, for the noise of short ones). No program may
be added, since the traces stay live. Also printed: ms to wipe blocks.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.tests.stage_fixed_programs_4chip import Prefills  # noqa: E402
from ttmx.tests.stage_lone_append_4chip import chips, same  # noqa: E402
from ttmx.tests.stage_programs import run_before_capture  # noqa: E402

LENGTHS = (40, 100, 200, 256, 600, 1100, 2016, 2049, 2600, 4200, 8192, 30016)


class Both(Prefills):
    def __init__(self, adapter: NemoChonkAdapter) -> None:
        super().__init__(adapter)
        b = self.b = adapter._batched
        self.pools = {"tiles": {mi: (b.dsa_k_pool[mi], b.dsa_v_pool[mi]) for mi in b.dsa_ids}}
        self.pools["rows"] = {mi: (b.row_pool(), b.row_pool()) for mi in b.dsa_ids}

    def compile(self) -> None:
        """Run once everything that a prompt can need with the pool of rows."""
        ad = self.ad
        with self.pool("rows"):
            for blocks in (1, 6, 32, 200):
                ad.prepare_blocks(range(1, 1 + blocks))
            ad._warm_prefill()
            ad._traced_prefill.run_graphs()
            ad._group_prefill.run_graphs(ad._batched.load_slot_from_group)

    @contextlib.contextmanager
    def pool(self, kind: str) -> Iterator[None]:
        def put(kind: str) -> None:
            for mi, (k, v) in self.pools[kind].items():
                self.b.dsa_k_pool[mi], self.b.dsa_v_pool[mi] = k, v
                for state in (self.r.states[mi], *(slot[mi] for slot in self.b.dsa_states)):
                    state.k_cache_paged, state.v_cache_paged = k, v
        put(kind)
        try:
            yield
        finally:
            put("tiles")

    def bits(self, n: int, table: Tuple[int, ...], alone: bool) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        ids = self.r.gdp_ids
        for mi in (ids[0], ids[len(ids) // 2], ids[-1]):
            tensors = (self.r.states[mi].S, self.r.states[mi].conv_packed) if alone else (self.b.gdp_S_pool[mi], self.b.gdp_conv_pool[mi])
            for name, t in zip(("S", "conv"), tensors):
                out.update({f"{name} {mi} chip{c}": x for c, x in enumerate(chips(t))})
        used = table[: -(-n // 64)]
        for name, cache in self.caches():
            for block in used if len(used) < 40 else (*used[:4], *used[len(used) // 2 : len(used) // 2 + 4], *used[-4:]):
                for c, x in enumerate(chips(ttnn.narrow(cache, 0, block, 1))):
                    out[f"{name} block {block} chip{c}"] = x.reshape(64, -1)
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    ap.add_argument("--runs", type=int, default=15, help="timed prefills of each; a third of them above 4,096 tokens")
    ap.add_argument("--max-seq-len", type=int, default=65536)
    ap.add_argument("--kv-pool-blocks", type=int, default=1200, help="small, so that both pools fit")
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default=str(ROOT / "raw" / "row_pool_writes.json"))
    args = ap.parse_args()
    os.environ.update({**SERVE_PREFILL, **SERVE_DECODE, "TTMX_ROW_POOL": "0"})  # the pool of rows comes on top
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg(), "prefills": {}, "wipe_ms": {}}
    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    pools: List[Both] = []

    def before_the_traces(started: NemoChonkAdapter) -> None:
        if not pools:
            pools.append(Both(started))
        pools[0].compile()

    try:
        with run_before_capture(before_the_traces):
            adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=8,
                                       kv_pool_blocks=args.kv_pool_blocks)
        (p,) = pools
        count = adapter.sess.mesh_device.num_program_cache_entries
        started = count()
        for blocks in (1, 32, 128, 512):
            ms: Dict[str, List[float]] = {"tiles": [], "rows": []}
            for _ in range(10):
                for kind in ms:
                    with p.pool(kind):
                        ttnn.synchronize_device(adapter.sess.mesh_device)
                        t0 = time.perf_counter()
                        adapter.prepare_blocks(list(range(1, 1 + 2 * blocks, 2)))
                        ms[kind].append((time.perf_counter() - t0) * 1e3)
            res["wipe_ms"][f"{blocks} scattered blocks"] = {kind: round(statistics.median(x), 2) for kind, x in ms.items()}
        print(f"[row-pool-writes] wipe, ms: {json.dumps(res['wipe_ms'])}", flush=True)
        for alone in (True, False):
            for scattered in (False, True):
                for n in args.lengths:
                    table = p.blocks(n, scattered)
                    got: Dict[str, Any] = {}
                    programs = count()
                    ms = {"tiles": [], "rows": []}
                    for kind in ms:
                        with p.pool(kind):
                            token, _ = p.prefill(n, table, alone)
                            got[kind] = token, p.bits(n, table, alone)
                    for run in range(args.runs if n <= 4096 else max(1, args.runs // 3)):
                        for kind in (("tiles", "rows"), ("rows", "tiles"))[run % 2]:
                            with p.pool(kind):
                                ms[kind].append(p.prefill(n, table, alone)[1])
                    (token, old), (token2, new) = got["tiles"], got["rows"]
                    wrong = [k for k in old if not same(old[k], new[k])]
                    was, now = (statistics.median(ms[kind]) for kind in ("tiles", "rows"))
                    key = f"{n} tokens, {'alone' if alone else 'batched'}, {'scattered' if scattered else 'one piece'}"
                    value = {"tokens_equal": token == token2, "different": wrong[:5], "compared": len(old), "ms": {"tiles": round(was, 2), "rows": round(now, 2)},
                             "new_programs": count() - programs, "not_slower": now <= was * 1.01 + (1.0 if was < 1000 else 0.0)}
                    value["pass"] = value["tokens_equal"] and not wrong and value["not_slower"] and any(x.any() for k, x in old.items() if " block " in k)
                    res["prefills"][key] = value
                    path.write_text(json.dumps(res, indent=1))
                    print(f"[row-pool-writes] {key}: {json.dumps(value)}", flush=True)
        res["new_programs"] = count() - started
        res["bits_equal"] = all(v["tokens_equal"] and not v["different"] for v in res["prefills"].values())
        res["all_pass"] = res["new_programs"] == 0 and all(v["pass"] for v in res["prefills"].values())
        path.write_text(json.dumps(res, indent=1))
    finally:
        if adapter is not None:
            adapter.sess.release_all_traces()
            adapter.close()
    print(f"[row-pool-writes] bits_equal={res['bits_equal']} new_programs={res['new_programs']} all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
