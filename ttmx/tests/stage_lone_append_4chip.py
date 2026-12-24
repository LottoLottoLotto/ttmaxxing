#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""One user's new KV rows written by the one-launch append against tt-metal's update, in the whole model on 4 chips.

    stage_lone_append_4chip.py --slots 8 --out raw/lone_append_8slot.json       then --slots 1

answers   the same requests with both, plain, with one drafted token per step and with three, on prompts whose answers cross a
          block, 2,048 and 8,192 tokens, and at 30,000. Equal must be: the tokens, and after the last step the recurrent states
          and the KV rows of the blocks that the answer has written, bit for bit, on all chips. Also ms per step.
resumed   through the server's engine: a prompt that starts from a saved prefix gives the answer of a prompt that does not.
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
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402

KINDS = {"plain": 0, "one draft": 1, "three drafts": 3}  # spec_k
Bits = Dict[str, torch.Tensor]


def chips(t: Any) -> List[torch.Tensor]:
    return [ttnn.to_torch(d).clone() for d in ttnn.get_device_tensors(t)]


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


class Lone:
    def __init__(self, adapter: NemoChonkAdapter) -> None:
        self.ad, self.r, self.pooled = adapter, adapter.runner, adapter._batched is not None

    def use(self, fused: bool) -> None:
        """Write rows with this append from now on. Requests then capture their traces themselves."""
        if self.pooled:
            self.ad._batched.release_all_traces()
        elif self.ad._own_arena is not None:
            self.ad._own_arena.release_all()
        for traced in (self.ad._traced_prefill, self.ad._group_prefill):
            if traced is not None:
                traced.live = False
        self.r.drop_deferred_traces()
        self.ad.sess.release_all_traces()
        self.r.persistent, self.r.use_fused_append = frozenset(), fused
        self.r.run_all_graphs()  # so that no capture compiles anything
        self.r.reset_states()

    def prompt(self, n: int) -> List[int]:
        g = random.Random(n)
        words = [g.randrange(1000, 60_000) for _ in range(300)]  # words that come back, so that drafts are right now and then
        return [g.choice(words) for _ in range(n)]

    def answer(self, n: int, new: int, spec_k: int) -> Tuple[List[int], Bits, float]:
        ad, prompt = self.ad, self.prompt(n)
        config, first = SamplingConfig(temperature=0.0, spec_k=spec_k), 1 if self.pooled else 0
        table = tuple(range(first, first + (n + new + 8) // 64 + 1))
        ad.reset_slot(0)
        ad.prepare_blocks(table)
        for _, cache in self.caches():  # a server with one slot does not wipe: start both answers from the same rows
            for block in self.written(table, n, new):
                view = ttnn.narrow(cache, 0, block, 1)
                zeros = torch.zeros(tuple(int(x) for x in view.shape), dtype=torch.bfloat16)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(zeros, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.r.rep), view)
        token, _ = ad.prefill_chunk(0, prompt, 0, table, config, is_final=True, use_solo_spec=self.pooled, full_prompt_ids=prompt)
        tokens, ms = [token], []
        while len(tokens) < new:
            t0 = time.perf_counter()
            res = ad.decode_step(StepCmd(mode="mtp_verify" if spec_k else "plain", slot_ids=(0,), token_ids=(tokens[-1],), logical_pos=(n + len(tokens) - 1,),
                                         block_tables=(table,), sampling=(config,)))
            ms.append((time.perf_counter() - t0) * 1e3)
            tokens += res.emitted_tokens[0]
        ttnn.synchronize_device(ad.sess.mesh_device)
        bits: Bits = {}
        for mi in self.r.gdp_ids:
            for name, t in (("S", self.r.states[mi].S), ("conv", self.r.states[mi].conv_packed)):
                bits.update({f"{name} {mi} chip{c}": x for c, x in enumerate(chips(t))})
        for name, cache in self.caches():
            for block in self.written(table, n, new):
                bits.update({f"{name} block {block} chip{c}": x for c, x in enumerate(chips(ttnn.narrow(cache, 0, block, 1)))})
        return tokens, bits, statistics.median(ms[2:])

    def caches(self) -> List[Tuple[str, Any]]:
        return [(f"{name} {mi}", getattr(self.r.states[mi], attr)) for mi in self.r.dsa_ids
                for name, attr in (("K", "k_cache_paged"), ("V", "v_cache_paged"), ("index K", "idx_k_cache_paged"))]

    @staticmethod
    def written(table: Tuple[int, ...], n: int, new: int) -> Tuple[int, ...]:
        return table[n // 64 : (n + new + 8) // 64 + 1]


def check_resumed(adapter: NemoChonkAdapter, lone: Lone, slots: int) -> Dict[str, Any]:
    lone.use(True)
    engine = InProcessEngine(adapter, total_slots=slots)
    out: Dict[str, Any] = {"different": [], "hits": 0}
    try:
        for n in (2300, 5000):
            base = lone.prompt(n)
            asked = base[: n - 100] + lone.prompt(77)
            for spec_k in (0, -1):
                ask = lambda ids, reuse: [v for kind, v in engine.generate(list(ids), 40, spec_k=spec_k, prefix_reuse=reuse) if kind == "tok"]
                want = ask(asked, False)
                ask(base, True)
                while engine._prefixes.saving:
                    time.sleep(0.005)
                before = engine._prefixes.stats()["hits"]
                if ask(asked, True) != want:
                    out["different"].append(f"{n} tokens, spec_k={spec_k}")
                out["hits"] += engine._prefixes.stats()["hits"] - before
    finally:
        engine._closed = True  # the adapter is closed by the caller
        if engine._worker is not None:
            engine._worker.join(10)
    out["pass"] = not out["different"] and out["hits"] > 0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, choices=(1, 8), default=8)
    ap.add_argument("--lengths", type=int, nargs="+", default=[40, 440, 2030, 2496, 8170, 30000])
    ap.add_argument("--new", type=int, default=48)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    os.environ.update({**SERVE_PREFILL, **SERVE_DECODE, "TTMX_ROW_POOL": "0"})  # the append of before writes tiles
    path = Path(args.out or ROOT / "raw" / f"lone_append_{args.slots}slot.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg(), "answers": {}}

    def show(key: str, value: Any) -> None:
        path.write_text(json.dumps(res, indent=1))
        print(f"[lone-append] {key}: {json.dumps(value)}", flush=True)

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=args.slots)
        lone = Lone(adapter)
        kept: Dict[Tuple[int, str], Any] = {}
        for fused in (False, True):
            lone.use(fused)
            for n in args.lengths:
                for kind, spec_k in KINDS.items():
                    got = lone.answer(n, args.new, spec_k)
                    if not fused:
                        kept[n, kind] = got
                        continue
                    (tokens, bits, ms), (tokens2, bits2, ms2) = kept.pop((n, kind)), got
                    wrong = [k for k in bits if not same(bits[k], bits2[k])]
                    value = {"tokens_equal": tokens == tokens2, "different": len(wrong), "first": wrong[:5], "compared": len(bits),
                             "rows_written": any(bits[k].any() for k in bits if " block " in k), "ms": {"tt-metal's": round(ms, 2), "one launch": round(ms2, 2)}}
                    value["pass"] = value["tokens_equal"] and not wrong and value["rows_written"]
                    res["answers"][f"{n} tokens, {kind}"] = value
                    show(f"{n} tokens, {kind}", value)
        res["resumed"] = check_resumed(adapter, lone, args.slots)
        res["all_pass"] = res["resumed"]["pass"] and all(v["pass"] for v in res["answers"].values())
        show("resumed", res["resumed"])
    finally:
        if adapter is not None:
            adapter.sess.release_all_traces()
            adapter.close()
    print(f"[lone-append] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
