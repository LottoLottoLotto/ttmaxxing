#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""The whole model with a KV pool of rows (TTMX_ROW_POOL=1) against one of tiles, in two starts of the server. 4 chips.

    TTMX_ROW_POOL=0 stage_row_pool_4chip.py --out raw/row_pool_tiles.json
    TTMX_ROW_POOL=1 stage_row_pool_4chip.py --out raw/row_pool_rows.json --against raw/row_pool_tiles.json        (and with --slots 1)

Both runs do the same and keep a hash of all they compute; the second compares. Equal must be, bit for bit:

lone      one user, plain, with one and with three drafts per step, across tiles, blocks and 2,048 and 8,192 tokens, and at 30,000:
          the tokens, the recurrent states on all chips, and K, V and index keys of the blocks that the answer has written
batch     2, 4 and 8 users on scattered blocks, plain, and 2 and 4 users with drafts that are right, wrong or absent, below and above
          2,048 tokens and with blocks in every scan tier: the tokens, the full logits of every row that counts, the recurrent
          states, and the rows of every user
engine    several users at once through the server's engine, with group prefill, drafts and saved prefixes: the tokens

Times: median ms per step for each case. A case fails if a step takes more than 0.3 ms longer than with tiles.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402
from ttmx.kernels.kv_block_copy import holds_rows  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402

LIMIT_MS = 0.3


def words(n: int, seed: int) -> List[int]:
    g = random.Random(seed)
    some = [g.randrange(1000, 60_000) for _ in range(300)]  # words that come back, so that drafts are right now and then
    return [g.choice(some) for _ in range(n)]


class Hash:
    def __init__(self) -> None:
        self.sha = hashlib.sha256()

    def add(self, t: torch.Tensor) -> None:
        self.sha.update(t.contiguous().view(torch.uint8).numpy().tobytes())

    def chips(self, t: Any) -> None:
        for d in ttnn.get_device_tensors(t):
            self.add(ttnn.to_torch(d))

    def __str__(self) -> str:
        return self.sha.hexdigest()[:20]


class Case:
    def __init__(self, adapter: NemoChonkAdapter) -> None:
        self.ad, self.r, self.b = adapter, adapter.runner, adapter._batched

    def rows(self, blocks: Sequence[int]) -> str:
        """K, V and index keys of these blocks in all layers. The numbers of a block come in the same order from both layouts."""
        h = Hash()
        for mi in self.r.dsa_ids:
            st = self.r.states[mi]
            for cache in (st.k_cache_paged, st.v_cache_paged, st.idx_k_cache_paged):
                for block in blocks:
                    h.add(ttnn.to_torch(ttnn.get_device_tensors(ttnn.narrow(cache, 0, int(block), 1))[0]).reshape(64, -1))
        return str(h)

    def lone(self, n: int, new: int, spec_k: int) -> Dict[str, Any]:
        ad, prompt, first = self.ad, words(n, n), 0 if self.b is None else 1
        config = SamplingConfig(temperature=0.0, spec_k=spec_k)
        table = tuple(range(first, first + (n + new + 8) // 64 + 1))
        ad.reset_slot(0)
        ad.prepare_blocks(table)
        token, _ = ad.prefill_chunk(0, prompt, 0, table, config, is_final=True, use_solo_spec=self.b is not None, full_prompt_ids=prompt)
        tokens, ms = [token], []
        while len(tokens) < new:
            t0 = time.perf_counter()
            res = ad.decode_step(StepCmd(mode="mtp_verify" if spec_k else "plain", slot_ids=(0,), token_ids=(tokens[-1],), logical_pos=(n + len(tokens) - 1,),
                                         block_tables=(table,), sampling=(config,)))
            ms.append((time.perf_counter() - t0) * 1e3)
            tokens += res.emitted_tokens[0]
        ttnn.synchronize_device(ad.sess.mesh_device)
        states = Hash()
        for mi in self.r.gdp_ids:
            states.chips(self.r.states[mi].S)
            states.chips(self.r.states[mi].conv_packed)
        end = n + len(tokens) - 1
        full = [table[i] for i in range(n // 64, end // 64)] or [table[0]]  # what lies behind an answer's end depends on what was there before
        return {"tokens": tokens, "states": str(states), "rows": self.rows(full), "ms": round(statistics.median(ms[2:] or ms), 3)}

    def batch(self, lengths: Sequence[int], new: int, drafts: bool, limit: int) -> Dict[str, Any]:
        """`limit`: all blocks lie below it, which decides the scan tier."""
        ad, B = self.ad, len(lengths)
        config = SamplingConfig(temperature=0.0, spec_k=1 if drafts else 0)
        free = torch.randperm(min(limit, self.b.usable_pool_blocks) - 1, generator=torch.Generator().manual_seed(B)).add(1).tolist()
        tables = [tuple(free.pop() for _ in range((n + 2 * new + 8) // 64 + 1)) for n in lengths]
        prompts, g = [words(n, 100 + u) for u, n in enumerate(lengths)], random.Random(B)
        got: List[List[int]] = []
        for u, (prompt, table) in enumerate(zip(prompts, tables)):
            ad.reset_slot(u)
            ad.prepare_blocks(table)
            at, token = 0, -1
            while at < len(prompt):
                stop = min(len(prompt), at + 4096)
                token, _ = ad.prefill_chunk(u, prompt[at:stop], at, table, config, is_final=stop == len(prompt), full_prompt_ids=prompt)
                at = stop
            got.append([token])
        logits, ms = Hash(), []
        for step in range(new):
            at = [len(p) + len(t) - 1 for p, t in zip(prompts, got)]
            last = [t[-1] for t in got]
            t0 = time.perf_counter()
            if drafts:
                guess = {u: g.randrange(1000, 60_000) if g.random() < 0.3 else words(1, 100 + u)[0] for u in range(B) if g.random() < 0.8}
                real = self.b.drafts.draft
                if step % 2:  # every other step takes the head's own drafts
                    self.b.drafts.draft = lambda *a, **k: dict(guess)
                try:
                    rows = [(u, u, last[u], at[u], tables[u], config, step % 2 == 1 and u in guess or self.b.drafts.ready(u, at[u], last[u])) for u in range(B)]
                    result = self.b.step_drafts(B, rows)
                finally:
                    self.b.drafts.draft = real
                new_tokens = [list(tokens) for tokens, _ in result]
            else:
                top1, _ = self.b.step_batched(B, list(range(B)), last, at, block_tables=tables)
                new_tokens = [[int(t)] for t in top1[:B]]
            ms.append((time.perf_counter() - t0) * 1e3)
            for u, tokens in enumerate(new_tokens):
                for i in range(len(tokens)):
                    logits.add(self.b._read_logit_row((2 if drafts else 1) * B, u + i * B))
                got[u] += tokens
        ttnn.synchronize_device(ad.sess.mesh_device)
        states = Hash()
        for mi in self.r.gdp_ids:
            for pool in (self.b.gdp_S_pool[mi], self.b.gdp_conv_pool[mi]):
                per = int(pool.shape[1]) // self.b.gdp_states
                for d in ttnn.get_device_tensors(pool):
                    whole = ttnn.to_torch(d)
                    for u in range(B):
                        states.add(whole[:, self.b._state_of[u] * per : (self.b._state_of[u] + 1) * per])
        full = [table[i] for table, p, t in zip(tables, prompts, got) for i in range((len(p) + len(t) - 1) // 64)]
        out = {"tokens": got, "logits": str(logits), "states": str(states), "rows": self.rows(full[:: max(1, len(full) // 60)]), "ms": round(statistics.median(ms[2:] or ms), 3)}
        for u in range(B):
            ad.reset_slot(u)
        return out


def through_the_engine(adapter: NemoChonkAdapter, slots: int) -> Dict[str, Any]:
    engine, out = InProcessEngine(adapter, total_slots=slots), {}
    try:
        base = words(5000, 7)
        rounds = {  # sent at once; the later ones find saved prefixes
            "short prompts together": [words(n, n) for n in (40, 43, 50, 60, 100, 300, 2040, 2500)],
            "long prompts and short": [base, words(9000, 8), words(33, 9), words(600, 10)],
            "saved prefixes": [base[:4900] + words(77, 1), base + words(200, 2), words(9000, 8)[:8300] + words(40, 3), words(70, 4)],
        }
        for spec_k in (0, -1):
            for name, prompts in rounds.items():
                got: Dict[int, List[int]] = {}

                def ask(u: int) -> None:
                    got[u] = [v for kind, v in engine.generate(list(prompts[u]), 60, temperature=0.0, spec_k=spec_k) if kind == "tok"]

                threads = [threading.Thread(target=ask, args=(u,), daemon=True) for u in range(len(prompts))]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(300.0)
                if len(got) != len(prompts):
                    raise RuntimeError(f"{name}: {len(prompts) - len(got)} requests failed")
                while engine._prefixes.saving:
                    time.sleep(0.005)
                out[f"{name}, {'drafts' if spec_k else 'plain'}"] = {"tokens": [got[u] for u in range(len(prompts))]}
        out["prefix hits"] = {"tokens": engine._prefixes.stats()["hits"]}
    finally:
        engine._closed = True  # the adapter is closed by the caller
        if engine._worker is not None:
            engine._worker.join(10)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, choices=(1, 8), default=8)
    ap.add_argument("--new", type=int, default=40)
    ap.add_argument("--against", default="", help="the file of the run with tiles")
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = os.environ.get("TTMX_ROW_POOL", "1")
    os.environ.update({**SERVE_PREFILL, **SERVE_DECODE, "TTMX_ROW_POOL": rows})
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    want: Optional[Dict[str, Any]] = json.loads(Path(args.against).read_text()) if args.against else None
    res: Dict[str, Any] = {"load_average": os.getloadavg(), "cases": {}, "different": [], "slower": {}}
    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=args.slots)
        res["rows"] = holds_rows(adapter.runner.states[adapter.runner.dsa_ids[0]].k_cache_paged)
        res["kv_pool_blocks"] = adapter.kv_pool_blocks
        if want is not None and want["rows"] == res["rows"]:
            raise ValueError("both runs have the same kind of pool")

        def keep(name: str, value: Dict[str, Any]) -> None:
            res["cases"][name] = value
            line = {"ms": value.get("ms")}
            if want is not None:
                other = want["cases"][name]
                parts = [k for k in value if k != "ms" and value[k] != other[k]]
                line.update(different=parts, ms_with_tiles=other.get("ms"))
                if parts:
                    res["different"].append(f"{name}: {parts}")
                if "ms" in value and value["ms"] - other["ms"] > LIMIT_MS:
                    res["slower"][name] = round(value["ms"] - other["ms"], 3)
            path.write_text(json.dumps(res))
            print(f"[row-pool] {name}: {json.dumps(line)}", flush=True)

        case = Case(adapter)
        for n in (40, 440, 2030, 2496, 8170, 30000):
            for kind, spec_k in (("plain", 0), ("one draft", 1), ("three drafts", 3)):
                keep(f"lone, {n} tokens, {kind}", case.lone(n, args.new, spec_k))
        if adapter._batched is not None:
            lengths = (440, 2030, 700, 60, 1990, 130, 2047, 300)
            for limit in (512, 2048, 1 << 30):
                for B in (2, 4, 8):
                    for kind, some in (("short", lengths[:B]), ("long", [n + 2100 for n in lengths[:B]]), ("mixed", [n + 9000 * (u % 2) for u, n in enumerate(lengths[:B])])):
                        if sum((n + 2 * args.new + 8) // 64 + 1 for n in some) >= limit:
                            continue  # they do not fit below it
                        for drafts in (False, True) if B < 8 else (False,):
                            keep(f"batch, {B} users, {kind}, blocks below {limit}, {'drafts' if drafts else 'plain'}", case.batch(some, args.new, drafts, limit))
            adapter.reset_slot(0)
            for name, value in through_the_engine(adapter, args.slots).items():
                keep(f"engine, {name}", value)
        res["complete"] = True
        res["pass"] = want is None or not res["different"] and not res["slower"]
        path.write_text(json.dumps(res))
    finally:
        if adapter is not None:
            adapter.sess.release_all_traces()
            adapter.close()
    print(f"[row-pool] rows={res['rows']}, {len(res['cases'])} cases, different: {res['different'][:6]}, slower by more than {LIMIT_MS} ms: {res['slower']}, "
          f"pass={res['pass']} -> {path}", flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
