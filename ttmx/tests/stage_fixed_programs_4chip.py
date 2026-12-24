#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Prefill with copies that need no program of their own, against the slices and copies of before. 8-slot server, 4 chips.

    stage_fixed_programs_4chip.py --out raw/fixed_programs.json

The lengths that had programs of their own: last chunks of 129 to 2,048 tokens, padded or not, alone and next to other users'
slots, with KV blocks in one piece and scattered. Both ways prefill the same prompt in turn. Equal must be, bit for bit on all
chips: the first token, the KV rows of all layers, and the recurrent states of the first, a middle and the last layer. And the
median time of the whole prefill of each; the new way fails if it is slower by more than 1% and 1 ms.

Then the new way must not have added a program after its first run: `new_programs` counts them over all lengths.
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
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.blocks import gdp  # noqa: E402
from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL  # noqa: E402
from ttmx.core.interfaces import SamplingConfig  # noqa: E402
from ttmx.core.kv_pool import coalesce_block_runs  # noqa: E402
from ttmx.kernels import kv_tile_copy  # noqa: E402
from ttmx.models.nemochonk import prefill  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.tests.stage_lone_append_4chip import Lone, chips, same  # noqa: E402

LENGTHS = (130, 200, 224, 256, 300, 416, 600, 992, 1100, 1120, 1900, 2016, 2049, 2600)
GREEDY = SamplingConfig(temperature=0.0, spec_k=0)
COPY = kv_tile_copy.copy_rows_of_tiles


def copy_as_before(src: Any, dst: Any, *, rows: int, src_row: int = 0, dst_row: int = 0) -> None:
    """A slice if it is not the whole source, and as many cores as there are tiles."""
    width = int(src.shape[-1])
    part = src if src_row == 0 and rows == int(src.shape[-2]) else ttnn.slice(src, [0, 0, src_row, 0], [1, 1, src_row + rows, width])
    tiles, grid = rows * width // 1024, src.device().compute_with_storage_grid_size()
    if tiles >= grid.x * grid.y:
        COPY(part, dst, rows=rows, dst_row=dst_row)
    else:
        cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(tiles)]
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        w = width // 32
        ttnn.generic_op([part, dst], ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=kv_tile_copy.KERNEL_PATH, core_ranges=core_set,
                compile_time_args=ttnn.TensorAccessorArgs(part).get_compile_time_args() + ttnn.TensorAccessorArgs(dst).get_compile_time_args(),
                runtime_args=[(c, [part.buffer_address(), dst.buffer_address(), i, i + 1, dst_row // 32 * w, 2048, 0, w, w]) for i, c in enumerate(cores)],
                config=ttnn.WriterConfigDescriptor())],
            semaphores=[], cbs=[ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(0, src.dtype, 2048)])]))
    if part is not src:
        part.deallocate(True)


def scattered_as_before(copies: Any) -> None:
    """A slice and a copy for every tensor and run of neighbouring blocks."""
    for rows, cache, pairs in copies:
        at = 0
        for start, n in coalesce_block_runs([block for _, block in pairs]):
            copy_as_before(rows, cache, rows=64 * n, src_row=at, dst_row=64 * start)
            at += 64 * n


@contextlib.contextmanager
def way(before: bool) -> Iterator[None]:
    if not before:
        yield
        return
    with patch.object(gdp.GDPLayerTT, "_rows_at", lambda self, t, row, rows, width: ttnn.slice(t, [0, 0, row, 0], [1, 1, row + rows, width])), \
            patch.object(kv_tile_copy, "copy_rows_of_tiles", copy_as_before), patch.object(prefill, "copy_blocks_of", scattered_as_before):
        yield


class Prefills(Lone):
    def blocks(self, n: int, scattered: bool) -> Tuple[int, ...]:
        """Block numbers for n tokens and one more block: in one piece, or in runs of one to five."""
        need, out, at, run = n // 64 + 2, [], 40, 1
        while len(out) < need:
            out += range(at, at + run)
            at, run = at + run + 1, run % 5 + 1
        return tuple(out[:need]) if scattered else tuple(range(1, 1 + need))

    def prefill(self, n: int, table: Tuple[int, ...], alone: bool) -> Tuple[int, float]:
        ad, prompt = self.ad, self.prompt(n)
        slot = 0 if alone else 3
        ad.reset_slot(slot)
        ad.prepare_blocks(table)
        ttnn.synchronize_device(ad.sess.mesh_device)
        t0, at = time.perf_counter(), 0
        while at < n:  # the server gives a batched prompt in whole chunks
            stop = n if alone else min(n, at + 4096)
            token, _ = ad.prefill_chunk(slot, prompt[at:stop], at, table, GREEDY, is_final=stop == n, use_solo_spec=alone, full_prompt_ids=prompt)
            at = stop
        ttnn.synchronize_device(ad.sess.mesh_device)
        return token, (time.perf_counter() - t0) * 1e3

    def bits(self, n: int, table: Tuple[int, ...], alone: bool) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        ids, b = self.r.gdp_ids, self.ad._batched
        for mi in (ids[0], ids[len(ids) // 2], ids[-1]):
            tensors = (self.r.states[mi].S, self.r.states[mi].conv_packed) if alone else (b.gdp_S_pool[mi], b.gdp_conv_pool[mi])
            for name, t in zip(("S", "conv"), tensors):
                out.update({f"{name} {mi} chip{c}": x for c, x in enumerate(chips(t))})
        for name, cache in self.caches():
            for block in table[: -(-n // 64)]:
                out[f"{name} block {block}"] = chips(ttnn.narrow(cache, 0, block, 1))[0]  # the same on all chips
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default=str(ROOT / "raw" / "fixed_programs.json"))
    args = ap.parse_args()
    os.environ.update({**SERVE_PREFILL, **SERVE_DECODE, "TTMX_ROW_POOL": "0"})  # the copies of before write tiles
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg(), "prefills": {}, "new_programs": 0}
    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=8)
        p = Prefills(adapter)
        count = adapter.sess.mesh_device.num_program_cache_entries
        started = count()
        for alone in (True, False):  # with the traces of the server live, as when prompts arrive
            for scattered in (False, True):
                for n in args.lengths:
                    p.prefill(n, p.blocks(n, scattered), alone)
        res["new_programs"] = count() - started
        print(f"[fixed-programs] the new way added {res['new_programs']} programs to {started}", flush=True)
        p.use(True)  # without these traces, so that the way of before may compile
        for alone in (True, False):
            for scattered in (False, True):
                for n in args.lengths:
                    table = p.blocks(n, scattered)
                    got: Dict[bool, Any] = {}
                    ms: Dict[bool, List[float]] = {True: [], False: []}
                    for before in (True, False):
                        with way(before):
                            token, _ = p.prefill(n, table, alone)
                            got[before] = token, p.bits(n, table, alone)
                    for run in range(args.runs):
                        for before in ((True, False), (False, True))[run % 2]:
                            with way(before):
                                ms[before].append(p.prefill(n, table, alone)[1])
                    (token, old), (token2, new) = got[True], got[False]
                    wrong = [k for k in old if not same(old[k], new[k])]
                    was, now = statistics.median(ms[True]), statistics.median(ms[False])
                    key = f"{n} tokens, {'alone' if alone else 'batched'}, {'scattered' if scattered else 'one piece'}"
                    value = {"tokens_equal": token == token2, "different": wrong[:5], "compared": len(old), "ms": {"before": round(was, 2), "now": round(now, 2)},
                             "not_slower": now <= was * 1.01 + 1.0}
                    value["pass"] = value["tokens_equal"] and not wrong and value["not_slower"] and any(x.any() for k, x in old.items() if " block " in k)
                    res["prefills"][key] = value
                    path.write_text(json.dumps(res, indent=1))
                    print(f"[fixed-programs] {key}: {json.dumps(value)}", flush=True)
        res["all_pass"] = res["new_programs"] == 0 and all(v["pass"] for v in res["prefills"].values())
        path.write_text(json.dumps(res, indent=1))
    finally:
        if adapter is not None:
            adapter.sess.release_all_traces()
            adapter.close()
    print(f"[fixed-programs] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
