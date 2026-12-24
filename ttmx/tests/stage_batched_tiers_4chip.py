#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of the scan tiers of batched decode on 4 chips, with the adapter of an 8-slot server and no HTTP.

    stage_batched_tiers_4chip.py --fast-prefill --out raw/batched_tiers_4chip.json

For 2, 4 and 8 users at 2,500, 6,000, 30,000 and 100,000 tokens, the same steps run in every tier that holds the blocks in
use, and over the whole pool. The logits of every user and step, the positions that the last attention layer selected and
the recurrent states must be equal bit for bit. Also gives the time of a step in each tier.

One prompt per length is prefilled, onto scattered blocks that reach up to the last block of the smallest possible tier.
All users share its blocks, but each stops at another one and goes on in blocks of its own with tokens of its own. Up to
the first step they have the recurrent state of the whole prompt, which is fine here: every tier starts from the same.

Then users whose next block is the first above a limit: the tier must change with the step that writes there.

Few steps cannot show a rare difference: a score with another last bit seldom changes what is selected. So
before the traces are captured, every score of a pool with random keys is compared too, each tier with the whole pool.
The control is the sum in two or four blocks, as the tiers had it at first: that must be noticed.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking
for name in ("TTMX_BATCHED_MINP", "TTMX_FUSED_KV_APPEND", "TTMX_ROW_POOL", "TTMX_PACK_LANES", "TTMX_COUPLED_DRAFTS"):
    os.environ.setdefault(name, "1")

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.core.interfaces import SamplingConfig  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402
from ttmx.tests.stage_programs import no_new_programs, run_before_capture  # noqa: E402

OWN = 2  # blocks of its own for each user


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def chips(t: Any) -> List[torch.Tensor]:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


class Prompt:
    """A prefilled prompt whose state stays on the device, and users that go on from blocks near its end."""

    def __init__(self, adapter: NemoChonkAdapter, text: List[int], rng: random.Random) -> None:
        self.ad, self.r, self.text = adapter, adapter._batched, text
        n = -(-len(text) // 64)
        need = n + 8 * OWN
        pool = self.r.usable_pool_blocks
        self.limit = next((k // 64 for k in self.r.kv_tiers[1:-1] if need < k // 64), pool + 1)  # blocks 1..limit-1
        chosen = rng.sample(range(1, self.limit - 1), need - 1)
        chosen.insert(rng.randrange(n // 2), self.limit - 1)  # the last block that the tier holds, in use by everybody
        self.table, self.own = tuple(chosen[:n]), chosen[n:]
        adapter.reset_slot(0)
        adapter.prepare_blocks(chosen)
        for start, stop, _ in CHUNKS.split(0, len(text)):  # never the final chunk: that one frees the state
            adapter.prefill_chunk(0, text[start:stop], start, self.table, SamplingConfig(temperature=0.0), is_final=False,
                                  full_prompt_ids=text)
        self.state = adapter._slot_prefill_states[0]

    def users(self, B: int) -> List[Tuple[Tuple[int, ...], int]]:
        """(block table, position of the next token) of B users."""
        whole = len(self.text) // 64
        out = []
        for u in range(B):
            keep = whole - u
            out.append(((*self.table[:keep], *self.own[u * OWN : (u + 1) * OWN]), keep * 64))
        return out

    def run(self, B: int, tier: int, steps: int, tokens: Sequence[Sequence[int]], look: bool) -> Dict[str, Any]:
        """`steps` steps of B users in the given tier, from the state of the prompt."""
        r, users = self.r, self.users(B)
        for slot in range(B):
            r.load_slot_from_states(slot, self.state, copy_dsa=False)
        out: Dict[str, Any] = {"logits": [], "ms": []}
        slots, tables = list(range(B)), [table for table, _ in users]
        with patch.object(r, "tier_for_step", lambda *a: tier):
            for i in range(steps):
                t0 = time.perf_counter()
                r.step_batched(B, slots, list(tokens[i][:B]), [p + i for _, p in users], block_tables=tables)
                out["ms"].append((time.perf_counter() - t0) * 1e3)
                assert r.last_step_traced
                if look:
                    out["logits"].append([r._read_logit_row(B, u) for u in range(B)])
        if look:
            # of a page of `out_len` only the first word is the length, the others are what was in L1
            out["picked"] = chips(r.lc1_bufs[B]["out_idx"]) + [t[:, :1] for t in chips(r.lc1_bufs[B]["out_len"])]
            layers = (min(r.gdp_S_pool), max(r.gdp_S_pool))
            out["state"] = [t for mi in layers for pool in (r.gdp_S_pool, r.gdp_conv_pool) for t in chips(pool[mi])]
        return out

    def free(self) -> None:
        self.ad.reset_slot(0)


def differences(got: Dict[str, Any], want: Dict[str, Any]) -> Dict[str, Any]:
    rows = [(i, u, float((a - b).abs().max())) for i, (x, y) in enumerate(zip(got["logits"], want["logits"], strict=True))
            for u, (a, b) in enumerate(zip(x, y, strict=True)) if not torch.equal(bits(a), bits(b))]
    same = {k: all(torch.equal(bits(a), bits(b)) for a, b in zip(got[k], want[k], strict=True)) for k in ("picked", "state")}
    return {"rows_different": len(rows), "first": rows[:3], **{f"{k}_equal": v for k, v in same.items()},
            "bit_equal": not rows and all(same.values())}


def check_scores(r: Any) -> Dict[str, Any]:
    """The scores of all lanes for every number of rows that a server scores, lone requests included."""
    mixer, pool = r.model.mixers[r.dsa_ids[0]], r.dsa_idx_k_pool[r.dsa_ids[0]]
    g = torch.Generator().manual_seed(0)
    host = lambda t, dtype: ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=r.rep)
    rows = int(pool.shape[0]) * 64
    keys = torch.randn(tuple(pool.shape), generator=g).to(torch.bfloat16)
    keys[0] = 0  # the padding block
    ttnn.copy_host_to_device_tensor(host(keys, ttnn.bfloat16), pool)
    out: Dict[str, Any] = {}
    for B in r.batch_buckets:
        queries = host(torch.randn((1, 1, 4 * B, mixer.idx_head_dim), generator=g).to(torch.bfloat16), ttnn.bfloat16)
        weights = torch.zeros((1, 1, B, 4 * B))
        for b in range(B):
            weights[0, 0, b, 4 * b : 4 * b + 4] = torch.rand(4, generator=g)
        w_iw = host(weights, ttnn.float32).to(r.md, ttnn.DRAM_MEMORY_CONFIG)

        def scores(n: int, **split: int) -> List[torch.Tensor]:
            t = mixer.index_scores(queries.to(r.md, ttnn.L1_MEMORY_CONFIG), w_iw, pool, n, **split)
            got = [x[0, 0, :B] for x in chips(t)]
            t.deallocate(True)
            return got

        whole = scores(rows)
        count = lambda got: sum(int((bits(a) != bits(b[:, : a.shape[1]])).sum()) for a, b in zip(got, whole, strict=True))
        sizes = [n for n in (8192, 32768, 65536, 131072, 262144) if n < rows]
        out[f"{B} lanes"] = row = {"compared": {str(n): n * B * len(whole) for n in sizes},
                                   "different": {str(n): count(scores(n)) for n in sizes}}
        row["different_if_split"] = {str(k): count(scores(sizes[-1], inner_blocks=k)) for k in (2, 4)}
        row["pass"] = bool(whole[0].any()) and not any(row["different"].values())
        w_iw.deallocate(True)
    out["control"] = {"pass": any(n for row in out.values() for n in row["different_if_split"].values())}
    ttnn.copy_host_to_device_tensor(host(torch.zeros_like(keys), ttnn.bfloat16), pool)
    return out


def check(adapter: NemoChonkAdapter, tok: FastTekkenV15, args: argparse.Namespace, save) -> Dict[str, Any]:
    r, rng = adapter._batched, random.Random(1)
    source = tok.encode_text("\n".join(p.read_text() for p in sorted((ROOT / "ttmx").rglob("*.py"))))
    out: Dict[str, Any] = {}
    for length in args.lengths:
        at = rng.randrange(max(1, len(source) - length))
        text = [1, 3, *(source * (1 + (at + length) // len(source)))[at : at + length - 3], 4]
        t0 = time.perf_counter()
        prompt = Prompt(adapter, text, rng)
        print(f"[batched-tiers] {length} tokens prefilled in {time.perf_counter() - t0:.1f} s", flush=True)
        for B in args.users:
            tokens = [[rng.randrange(1000, 100_000) for _ in range(B)] for _ in range(max(args.steps, args.timed))]
            users = prompt.users(B)
            chosen = r.tier_for_step(range(B), [p for _, p in users], [t for t, _ in users])
            whole = r.kv_tiers[-1]
            row: Dict[str, Any] = {"tier": chosen, "expected_tier": prompt.limit * 64 if prompt.limit <= r.usable_pool_blocks else whole}
            with no_new_programs(adapter.sess.mesh_device, f"{B} users at {length} tokens"):
                want = prompt.run(B, whole, args.steps, tokens, look=True)
                other = prompt.run(B, whole, args.steps, [[t + 1 for t in ts] for ts in tokens], look=True)
                row["repeat"] = differences(prompt.run(B, whole, args.steps, tokens, look=True), want)
                row["other_tokens_differ"] = not differences(other, want)["bit_equal"]
                tiers = [k for k in r.kv_tiers[1:-1] if k >= chosen]
                row["against_whole_pool"] = {str(k): differences(prompt.run(B, k, args.steps, tokens, look=True), want) for k in tiers}
                row["ms_per_step"] = {
                    str(k): round(statistics.median(prompt.run(B, k, args.timed, tokens, look=False)["ms"][2:]), 2)
                    for k in (*tiers, whole)}
            row["pass"] = (chosen == row["expected_tier"] and row["repeat"]["bit_equal"] and row["other_tokens_differ"]
                           and all(d["bit_equal"] for d in row["against_whole_pool"].values()))
            out[f"{B} users, {length} tokens"] = row
            save(out)
            print(f"[batched-tiers] {B} users, {length} tokens: {json.dumps(row)}", flush=True)
        prompt.free()
    return out


def check_crossing(adapter: NemoChonkAdapter) -> Dict[str, Any]:
    """Two users decode over the edge of each tier, with tiers and over the whole pool."""
    r, out = adapter._batched, {}
    for low, high in zip(r.kv_tiers[1:-1], r.kv_tiers[2:]):
        limit = low // 64
        # 40 blocks below the limit and one above it; the second user stays far below
        tables = [tuple([*range(limit - 40, limit), limit]), tuple(range(1, 45))]
        start = [40 * 64 - 6, 2300]
        got = {}
        for name in ("tiers", "whole pool"):
            adapter.prepare_blocks([b for t in tables for b in t])
            for slot in (0, 1):
                r.zero_slot(slot)
            chosen: List[int] = []
            real = r.tier_for_step

            def pick(*a: Any) -> int:
                chosen.append(real(*a) if name == "tiers" else r.kv_tiers[-1])
                return chosen[-1]

            with patch.object(r, "tier_for_step", pick), no_new_programs(adapter.sess.mesh_device, "the crossing"):
                logits = []
                for i in range(12):
                    r.step_batched(2, [0, 1], [1000 + i, 2000 + i], [p + i for p in start], block_tables=tables)
                    logits.append([r._read_logit_row(2, u) for u in (0, 1)])
            got[name] = (logits, chosen)
        same = all(torch.equal(bits(a), bits(b)) for x, y in zip(got["tiers"][0], got["whole pool"][0]) for a, b in zip(x, y))
        tiers = got["tiers"][1]
        out[f"{low} to {high}"] = {"tiers": tiers, "bit_equal": same, "pass": same and tiers == [low] * 6 + [high] * 6}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=[2500, 6000, 30000, 100000])
    ap.add_argument("--users", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--steps", type=int, default=6, help="compared steps")
    ap.add_argument("--timed", type=int, default=20)
    ap.add_argument("--fast-prefill", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default=str(ROOT / "raw" / "batched_tiers_4chip.json"))
    args = ap.parse_args()
    if args.fast_prefill:
        enable_fast_prefill()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {}

    def save(key: str, value: Any) -> None:
        res[key] = value
        path.write_text(json.dumps(res, indent=2))

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    try:
        with run_before_capture(lambda started: save("scores", check_scores(started._batched))):
            adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache,
                                       max_seq_len=args.max_seq_len, max_slots=8)
        print(f"[batched-tiers] scores: {json.dumps(res['scores'])}", flush=True)
        info = adapter.loaded_runtime_info()
        save("server", {"flags": info["flags"], "kv_pool_sizing": info["kv_pool_sizing"], "kv_tiers": adapter._batched.kv_tiers,
                        "trace_region_mib_per_chip": adapter._batched.trace_region_mib_per_chip})
        save("crossing", check_crossing(adapter))
        print(f"[batched-tiers] crossing: {json.dumps(res['crossing'])}", flush=True)
        rows = check(adapter, FastTekkenV15(model_dir / "tekken.json"), args, lambda r: save("users", r))
        save("all_pass", all(r["pass"] for r in (*res["scores"].values(), *res["crossing"].values(), *rows.values())))
    finally:
        if adapter is not None:
            adapter.close()
    print(f"[batched-tiers] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
