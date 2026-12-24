#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of batched drafting (`TTMX_BATCHED_MTP`) on 4 chips, with the engine of an 8-slot server and no HTTP.

1. kernels  The row copy, and the KV gather with a window of the last 2,048 rows, against the same on the host.
2. logits   2 and 4 users, all rows filled. Plain steps give the logits of every position. Then the same with verify steps
            whose drafts are right, wrong, or right, wrong and absent at random, on blocks that need the first, the second
            and the last scan tier; the last steps are plain again. Every row
            whose token counts must have the logits of the plain step at its position, bit for bit. Prompts end just
            before tile, block and 2,048-token limits, and KV blocks are scattered.
3. engine   Real prompts with real drafts, 2 and 4 users at once, greedy and sampled: the tokens of plain decode. Reports
            the share of accepted drafts, the time per step and the speed, with and without drafts.

Stops after a part that fails, because the next one would only repeat the failure.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking
FLAGS = ("TTMX_BATCHED_MTP", "TTMX_BATCHED_MINP", "TTMX_FUSED_KV_APPEND", "TTMX_ROW_POOL", "TTMX_PACK_LANES", "TTMX_COUPLED_DRAFTS")
for name in FLAGS:
    os.environ[name] = "1"

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.core.interfaces import SamplingConfig  # noqa: E402
from ttmx.kernels.kv_block_copy import copy_blocks  # noqa: E402
from ttmx.kernels.row_copy import copy_rows  # noqa: E402
from ttmx.kernels.sparse_kv_gather import run_sparse_kv_gather  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.models.nemochonk.batched_drafts import WINDOW  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402
from ttmx.tests.run_batched_decode_flag_gate import PROMPTS  # noqa: E402
from ttmx.tests.stage_programs import no_new_programs, run_before_capture  # noqa: E402

GREEDY = SamplingConfig(temperature=0.0, spec_k=1)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def chips(t: Any) -> List[torch.Tensor]:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


# --- 1. kernels ---

def check_kernels(runner: Any) -> Dict[str, bool]:
    """Before any request, and once before the traces are captured: it writes to the draft head's pool, whose blocks are
    wiped when a request gets them."""
    g, d = torch.Generator().manual_seed(0), runner.drafts
    put = lambda t, dev, dtype, layout: ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=runner.rep), dev)
    B = max(d.sizes)
    vb, out = d.bufs[B], {}

    src, dst = torch.randn((1, 1, 32, 3072), generator=g), torch.randn((1, 1, 2 * B, 3072), generator=g)
    put(src, d._inbox, ttnn.float32, ttnn.TILE_LAYOUT)
    put(dst, vb["h"], ttnn.float32, ttnn.TILE_LAYOUT)
    pairs = [(31, 0), (0, 2 * B - 1), (17, 1), (5, 3)]
    copy_rows(d._inbox, vb["h"], pairs)
    for s, t in pairs:
        dst[0, 0, t] = src[0, 0, s]
    out["row_copy"] = all(torch.equal(bits(t), bits(dst)) for t in chips(vb["h"]))

    # every row of the pool that the lanes can see holds its own number
    positions = [100, WINDOW - 1, WINDOW, 9000][:B] + [-1] * B
    used = 200
    blocks = (torch.randperm(runner.usable_pool_blocks, generator=g)[: used * B] + 1).reshape(B, used)
    values = torch.randn((used * 64, 256), generator=g).to(torch.bfloat16)
    chunk = ttnn.from_torch(values.reshape(1, 1, used * 64, 256), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=d.md, mesh_mapper=d.rep)
    for lane in range(B):
        for pool in (runner.mtp_k_pool, runner.mtp_v_pool):
            copy_blocks(chunk, pool, list(enumerate(blocks[lane].tolist())))
    chunk.deallocate(True)
    tables = torch.zeros((2 * B, runner._blocks_per_slot), dtype=torch.int32)
    tables[:B, :used] = blocks
    put(tables, vb["tables"], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    put(torch.tensor(positions, dtype=torch.int32), vb["pos"], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    vb["table_key"] = None
    run_sparse_kv_gather(runner.mtp_k_pool, runner.mtp_v_pool, vb["pos"], vb["pos"], vb["tables"], vb["k_sel"], vb["v_sel"],
                         vb["mask"], B=B, K=WINDOW, direct_pos=True, window=True)
    ok = True
    for name in ("k_sel", "v_sel"):
        for got in chips(vb[name]):
            for lane, p in enumerate(positions[:B]):
                n = p + 1
                first = (n - WINDOW + 63) // 64 * 64 if n > WINDOW else 0
                ok &= torch.equal(bits(got[0, lane, : n - first]), bits(values[first:n]))
    for got in chips(vb["mask"]):
        for lane, p in enumerate(positions[:B]):
            n = p + 1
            count = n - ((n - WINDOW + 63) // 64 * 64 if n > WINDOW else 0)
            ok &= bool(((got[0, lane, 0] == 0) == (torch.arange(WINDOW) < count)).all())
    out["gather_window"] = ok
    return out


# --- 2. logits ---

class Users:
    """B users with given prompts in slots 0..B-1, on scattered blocks of their own, all below `limit`."""

    def __init__(self, adapter: NemoChonkAdapter, prompts: Sequence[List[int]], room: int, seed: int, limit: int = 1 << 30) -> None:
        self.ad, self.r, self.prompts, self.B = adapter, adapter._batched, prompts, len(prompts)
        free = torch.randperm(min(limit - 1, self.r.usable_pool_blocks), generator=torch.Generator().manual_seed(seed)).add(1).tolist()
        self.tables = [tuple(free.pop() for _ in range((len(p) + room) // 64 + 1)) for p in prompts]

    def prefill(self) -> None:
        self.tokens: List[List[int]] = []
        for slot, (text, table) in enumerate(zip(self.prompts, self.tables)):
            self.ad.reset_slot(slot)
            self.ad.prepare_blocks(table)
            for start, stop, _ in CHUNKS.split(0, len(text)):
                first, _ = self.ad.prefill_chunk(slot, text[start:stop], start, table, GREEDY, is_final=stop == len(text), full_prompt_ids=text)
            self.tokens.append([first])
        self.logits: List[Dict[int, torch.Tensor]] = [{} for _ in self.prompts]

    def position(self, u: int) -> int:
        return len(self.prompts[u]) + len(self.tokens[u]) - 1

    def plain(self) -> None:
        at = [self.position(u) for u in range(self.B)]
        top1, _ = self.r.step_batched(self.B, list(range(self.B)), [t[-1] for t in self.tokens], at, block_tables=self.tables)
        for u in range(self.B):
            self.logits[u][at[u]] = self.r._read_logit_row(self.B, u)
            self.tokens[u].append(top1[u])

    def verify(self, drafts: Dict[int, int]) -> int:
        """One verify step with the given drafts; returns how many were accepted."""
        at = [self.position(u) for u in range(self.B)]
        rows = [(u, u, self.tokens[u][-1], at[u], self.tables[u], GREEDY, u in drafts) for u in range(self.B)]
        with patch.object(self.r.drafts, "draft", lambda *a: dict(drafts)):
            got = self.r.step_drafts(self.B, rows)
        for u, (tokens, _) in enumerate(got):
            for i in range(len(tokens)):
                self.logits[u][at[u] + i] = self.r._read_logit_row(2 * self.B, u + i * self.B)
            self.tokens[u] += tokens
        return sum(len(tokens) - 1 for tokens, _ in got)

    def leave(self) -> None:
        for slot in range(self.B):
            self.ad.reset_slot(slot)


def check_logits(adapter: NemoChonkAdapter, steps: int, save: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    ends = {  # the first new positions cross a tile, a block, or the 2,048 tokens above which rows are selected
        "short": [30, 60, 700, 1980], "across 2,048": [2030, 2040, 100, 1990], "long": [4200, 9000, 3000, 40],
    }
    out: Dict[str, Any] = {}
    for B in adapter._batched.drafts.sizes:
        for kind, lengths in ends.items():
            rng = random.Random(B)
            prompts = [[250 + (n * 97 + i * 29) % 15000 for i in range(n)] for n in lengths[:B]]
            want = Users(adapter, prompts, steps + 16, seed=B)
            want.prefill()
            for _ in range(steps + 4):
                want.plain()
            # the blocks decide how many rows of the KV pool a step above 2,048 tokens scores: 32K, 128K, all
            for pattern, limit in (("right", 512), ("wrong", 2048), ("mixed", 1 << 30)):
                got = Users(adapter, prompts, steps + 16, B + 100, limit)
                before = dict(adapter._batched.steps_by_tier)
                got.prefill()
                accepted = offered = 0
                while min(len(t) for t in got.tokens) < steps:
                    drafts = {}
                    for u in range(B):
                        i = len(got.tokens[u])
                        if i + 1 >= len(want.tokens[u]):
                            continue
                        right = want.tokens[u][i]
                        choice = {"right": 0, "wrong": 1}.get(pattern, rng.randrange(3))
                        if choice < 2:
                            drafts[u] = right if choice == 0 else (right + 1) % 262144
                    offered += len(drafts)
                    accepted += got.verify(drafts)
                for _ in range(2):  # plain steps start from the state the last verify step left
                    if max(len(t) for t in got.tokens) + 1 < len(want.tokens[0]):
                        got.plain()
                different, compared = [], 0
                for u in range(B):
                    for p, mine in got.logits[u].items():
                        if p in want.logits[u]:
                            compared += 1
                            if not torch.equal(bits(mine), bits(want.logits[u][p])):
                                different.append((u, p, float((mine - want.logits[u][p]).abs().max())))
                same = all(t[: len(w)] == w[: len(t)] for t, w in zip(got.tokens, want.tokens))
                row = out[f"{B} users, {kind}, drafts {pattern}"] = {
                    "compared": compared, "different": len(different), "first": different[:4], "tokens_equal": same,
                    "steps_by_tier": {str(k): n - before.get(k, 0) for k, n in adapter._batched.steps_by_tier.items()},
                    "offered": offered, "accepted": accepted, "pass": not different and same and compared >= steps * B // 2}
                save(out)
                print(f"[batched-drafts] {list(out)[-1]}: {json.dumps(row)}", flush=True)
            got.leave()
    return out


# --- 3. engine ---

def check_engine(engine: InProcessEngine, prompts: List[List[int]], tokens: int, save: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    kinds = {"greedy": dict(temperature=0.0), "sampled": dict(temperature=1.0, min_p=0.005)}
    out: Dict[str, Any] = {}
    for users in engine.adapter._batched.drafts.sizes:
        for kind, options in kinds.items():
            texts: Dict[int, List[List[int]]] = {}
            for spec_k in (0, 1):
                got: Dict[int, Tuple[List[int], Dict[str, Any], float, float]] = {}

                def ask(u: int) -> None:
                    mine, first, done = [], 0.0, {}
                    for name, value in engine.generate(prompts[u], tokens, seed=u, spec_k=spec_k, prefix_reuse=False, **options):
                        if name == "tok":
                            first = first or time.perf_counter()
                            mine.append(value)
                        elif name == "done":
                            done = value
                    got[u] = (mine, done, first, time.perf_counter())

                threads = [threading.Thread(target=ask, args=(u,), daemon=True) for u in range(users)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(600.0)
                if len(got) != users:
                    raise RuntimeError(f"{users - len(got)} of {users} requests failed")
                texts[spec_k] = [got[u][0] for u in range(users)]
                # from the first token of the last user to the last token of the first one, everybody decodes
                a, b = max(g[2] for g in got.values()), min(g[3] for g in got.values())
                row = out[f"{users} users, {kind}, {'drafts' if spec_k else 'plain'}"] = {
                    "tok_s_total": round(sum(len(g[0]) for g in got.values()) / (max(g[3] for g in got.values()) - min(g[2] for g in got.values())), 1),
                    "all_decode_for_s": round(b - a, 2),
                    "ms_per_step": round(max(g[1]["device_decode_ms"] / max(1, g[1]["cycles"]) for g in got.values()), 2),
                }
                if spec_k:
                    offered = sum(g[1]["drafted"] for g in got.values())
                    row.update(offered=offered, accepted=round(sum(g[1]["accepted"] for g in got.values()) / max(1, offered), 3),
                               identical_to_plain=texts[1] == texts[0])
                    row["pass"] = row["identical_to_plain"] and offered > 0
                save(out)
                print(f"[batched-drafts] {list(out)[-1]}: {json.dumps(row)}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--fast-prefill", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default=str(ROOT / "raw" / "batched_drafts_4chip.json"))
    args = ap.parse_args()
    if args.fast_prefill:
        enable_fast_prefill()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"passed": {}}

    def save(key: str, value: Any) -> None:
        res[key] = value
        path.write_text(json.dumps(res, indent=2))

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    engine: Optional[InProcessEngine] = None
    try:
        with run_before_capture(lambda started: check_kernels(started._batched)):
            adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache,
                                       max_seq_len=args.max_seq_len, max_slots=8)
        info = adapter.loaded_runtime_info()
        save("server", {k: info.get(k) for k in ("flags", "kv_pool_sizing", "trace_arena")})
        with no_new_programs(adapter.sess.mesh_device, "check_kernels"):
            save("kernels", check_kernels(adapter._batched))
        print(f"[batched-drafts] kernels: {json.dumps(res['kernels'])}", flush=True)
        res["passed"]["kernels"] = all(res["kernels"].values())
        if res["passed"]["kernels"]:
            rows = check_logits(adapter, args.steps, lambda r: save("logits", r))
            res["passed"]["logits"] = all(r["pass"] for r in rows.values())
        if res["passed"].get("logits"):
            tok = FastTekkenV15(model_dir / "tekken.json")
            prompts = [tok.format_chat([{"role": "user", "content": p}], reasoning_effort="medium") for p in PROMPTS]
            engine = InProcessEngine(adapter, total_slots=8, prefix_cache_gb=0)
            rows = check_engine(engine, prompts, args.tokens, lambda r: save("engine", r))
            res["passed"]["engine"] = all(r.get("pass", True) for r in rows.values())
    finally:
        if engine is not None:
            engine.close()
        elif adapter is not None:
            adapter.close()
    save("all_pass", len(res["passed"]) == 3 and all(res["passed"].values()))
    print(f"[batched-drafts] all_pass={res['all_pass']} {json.dumps(res['passed'])} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
