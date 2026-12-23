#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of saved prefixes (`core/prefix_store.py`) on 4 chips, with the engine of an 8-slot server and no HTTP.

1. copy     KV rows: random tiles in the pool, saved, written to other blocks, and read back from every chip.
            State: what `resume` puts on each chip against what was saved. Both must be equal bit for bit.
2. logits   A resumed prompt must give the logits of the same prompt computed from its start, bit for bit, and the same
            64 tokens: alone, next to another user, and saved in one situation and resumed in the other.
3. gaps     The time between two tokens of a user while the prompt of another one is computed, saved and resumed, against
            the same without saving. For information, with the time to the first token.

Run `stage_sparse_prefill_4chip.py` first: this uses the same copy kernel. `TTMX_...` flags apply as in a server.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ttmx.models.nemochonk.adapter as adapter_module  # noqa: E402
import ttmx.models.nemochonk.prefill as prefill_module  # noqa: E402
from ttmx.api.server import InProcessEngine  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.core.prefix_store import Part  # noqa: E402
from ttmx.tests.run_neighbour_gate import prompt  # noqa: E402
from ttmx.tests.stage_programs import no_new_programs, run_before_capture  # noqa: E402

CHIPS = 4


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def chips(t: Any) -> List[torch.Tensor]:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


# --- 1. copy ---

def check_copy(adapter: Any) -> Dict[str, Any]:
    """Uses blocks of the empty pool. A server wipes blocks before a request gets them, so nothing is left behind."""
    io, runner = adapter._prefix_io, adapter.runner
    g = torch.Generator().manual_seed(0)
    n = 64
    numbers = (torch.randperm(adapter.kv_pool_blocks, generator=g)[: 2 * n] + 1).tolist()
    source, target = numbers[:n], numbers[n:]
    parts, sent, ms = io.kv_parts(n), [], {"write": [], "read": []}
    for i in range(parts):
        # every BF16 pattern but NaN and infinity, 10.5 MB, the same on all chips
        raw = torch.randint(-32768, 32768, (1, 1, 5120, 1024), dtype=torch.int16, generator=g)
        raw = torch.where((raw >> 7) & 0xFF == 0xFF, raw & 0x7F, raw)
        sent.append(Part(raw.view(torch.bfloat16), raw.nbytes))
        io.write_kv(0, source, i, sent[i])
    saved = []
    for i in range(parts):
        t0 = time.perf_counter()
        saved.append(io.read_kv(0, source, i))
        ms["read"].append((time.perf_counter() - t0) * 1e3)
    for i in range(parts):
        t0 = time.perf_counter()
        io.write_kv(0, target, i, saved[i])
        ttnn.synchronize_device(io.md)
        ms["write"].append((time.perf_counter() - t0) * 1e3)
    result: Dict[str, Any] = {"host_round_trip": all(torch.equal(bits(a.data), bits(b.data)) for a, b in zip(sent, saved))}
    # The device's own view, untilized by tt-metal: source and target blocks on each chip, in the first and last layer
    equal, same_on_chips = True, True
    for layer in (runner.dsa_ids[0], runner.dsa_ids[-1]):
        for cache in (runner.states[layer].k_cache_paged, runner.states[layer].v_cache_paged, runner.states[layer].idx_k_cache_paged):
            width = int(cache.shape[-1])
            for a, b in list(zip(source, target))[:: n // 4]:
                rows = [ttnn.slice(cache, [x, 0, 0, 0], [x + 1, 1, 64, width]) for x in (a, b)]
                first, second = (chips(t) for t in rows)
                for t in rows:
                    t.deallocate(True)
                equal &= all(torch.equal(bits(x), bits(y)) for x, y in zip(first, second))
                same_on_chips &= all(torch.equal(bits(first[0]), bits(x)) for x in first)
    result.update(blocks_equal_on_every_chip=equal, chips_agree=same_on_chips,
                  ms_per_part={k: round(statistics.median(v), 2) for k, v in ms.items()}, mb_per_part=round(sent[0].nbytes / 1e6, 1))
    return result


def check_state(adapter: Any, state: List[Any], cut: int) -> Dict[str, Any]:
    """Resume a saved state into the solo runner and compare each chip with what the store holds."""
    io, runner = adapter._prefix_io, adapter.runner
    t0 = time.perf_counter()
    io.resume(runner.states, cut, state)
    ttnn.synchronize_device(io.md)
    ms = (time.perf_counter() - t0) * 1e3
    layers = [tensors for part in state[1:] if isinstance(part.data, list) for tensors in part.data]
    equal = {"S": True, "conv_packed": True, "conv_history": True}
    differs_between_chips = False
    for mi, (S, conv, tail) in zip(runner.gdp_ids, layers, strict=True):
        st = runner.states[mi]
        for name, got, want in (("S", chips(st.S), chips(S)), ("conv_packed", chips(st.conv_packed), chips(conv)),
                                ("conv_history", [t[..., -3:, :] for t in chips(st.conv_tail3_rm)], list(tail))):
            equal[name] &= all(torch.equal(bits(a), bits(b.reshape(a.shape))) for a, b in zip(got, want))
        differs_between_chips |= not torch.equal(chips(st.S)[0], chips(st.S)[1])
    runner.reset_states()
    return {**equal, "differs_between_chips": differs_between_chips, "ms": round(ms, 2),
            "mb": round(sum(p.nbytes for p in state) / 1e6, 1)}


# --- 2. logits ---

class Recorder:
    """Keeps the logits of the last chunk of every prompt, by its length."""

    def __init__(self) -> None:
        self.real, self.logits = prefill_module.prefill_chunked, {}

    def __call__(self, model, token_ids, states, **kw):
        out = self.real(model, token_ids, states, **kw)
        if kw.get("compute_logits", True):
            end = states[model.mixer_ids_of_attention[0]].cur_len
            self.logits[end] = (out[0] if isinstance(out, tuple) else out).clone()
        return out


def ask(engine: InProcessEngine, tokens: List[int], n: int, **options: Any) -> Dict[str, Any]:
    got: Dict[str, Any] = {"tokens": [], "at": []}
    t0 = time.perf_counter()
    for kind, value in engine.generate(tokens, n, temperature=0.0, **options):
        if kind == "tok":
            got["tokens"].append(value)
            got["at"].append(time.perf_counter())
        elif kind == "reused":
            got["reused"] = value
    got["ttft_ms"] = round((got["at"][0] - t0) * 1e3, 1)
    return got


def wait_for_saves(engine: InProcessEngine) -> None:
    deadline = time.monotonic() + 120.0
    while engine._prefixes.saving or engine._kv_pool.num_free_blocks != engine._kv_pool.num_blocks - 1:
        if time.monotonic() > deadline:
            raise RuntimeError("a save did not end, or KV blocks are missing")
        time.sleep(0.002)


class Neighbour:
    """Another user who decodes all the time."""

    def __init__(self, engine: InProcessEngine) -> None:
        self.stop, self.at = threading.Event(), []
        started = threading.Event()

        def run() -> None:
            for kind, _ in engine.generate(prompt(40, 999), 20_000, temperature=0.0, spec_k=0, prefix_reuse=False):
                if kind == "tok":
                    self.at.append(time.perf_counter())
                    started.set()
                if self.stop.is_set():
                    return

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        if not started.wait(60.0):
            raise RuntimeError("the neighbour did not start")

    def __enter__(self) -> "Neighbour":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop.set()
        self.thread.join(60.0)


def check_logits(engine: InProcessEngine, recorder: Recorder, lengths: List[int], save: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for n in lengths:
        for saved_next_to, resumed_next_to in ((False, False), (False, True), (True, False), (True, True)):
            seed = 7 * n + 2 * saved_next_to + resumed_next_to
            first, second = prompt(n, seed), prompt(n, seed)[: n - 1] + [777]  # the last token differs
            row = out[f"{n}, saved {'next to a user' if saved_next_to else 'alone'}, "
                      f"resumed {'next to a user' if resumed_next_to else 'alone'}"] = {}

            def situation(neighbour: bool, tokens: List[int], **options: Any) -> Tuple[Dict[str, Any], torch.Tensor]:
                wait_for_saves(engine)
                if neighbour:
                    with Neighbour(engine):
                        got = ask(engine, tokens, 64, **options)
                else:
                    got = ask(engine, tokens, 64, **options)
                return got, recorder.logits.pop(n)

            cold, want = situation(resumed_next_to, second, prefix_reuse=False)
            situation(saved_next_to, first)
            resumed, got = situation(resumed_next_to, second)
            row.update(reused=resumed["reused"], logits_equal=torch.equal(bits(want), bits(got)),
                       max_difference=float((want - got).abs().max()), tokens_equal=cold["tokens"] == resumed["tokens"],
                       ttft_ms={"cold": cold["ttft_ms"], "resumed": resumed["ttft_ms"]})
            row["pass"] = row["logits_equal"] and row["tokens_equal"] and row["reused"] > 0
            save(out)
            print(f"[prefix-store] {list(out)[-1]}: {json.dumps(row)}", flush=True)
    wait_for_saves(engine)
    return out


# --- 3. gaps ---

def gaps(engine: InProcessEngine, length: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    tokens = prompt(length, 31)
    for name, options in (("not saved", {"prefix_reuse": False}), ("saved", {}), ("resumed", {})):
        wait_for_saves(engine)
        with Neighbour(engine) as user:
            saving, done = [], threading.Event()

            def watch() -> None:
                while not done.is_set() or engine._prefixes.saving:
                    if engine._prefixes.saving:
                        saving.append(time.perf_counter())
                    time.sleep(0.002)

            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            t0 = time.perf_counter()
            got = ask(engine, tokens, 200, **options)
            end = time.perf_counter()
            done.set()
            watcher.join(120.0)
        at = user.at
        apart = lambda a, b: sorted((y - x) * 1e3 for x, y in zip(at, at[1:]) if a <= x and y <= b)
        first = got["at"][0]
        out[name] = {"reused": got["reused"], "ttft_ms": got["ttft_ms"], "saving_ms": round((saving[-1] - saving[0]) * 1e3, 1) if saving else 0.0}
        for phase, a, b in (("during the prompt", t0, first), ("while both decode", first, end)):
            g = apart(a, b)
            if g:
                out[name][phase] = {"p50": round(statistics.median(g), 1), "p99": round(g[int(0.99 * (len(g) - 1))], 1), "max": round(g[-1], 1)}
        print(f"[prefix-store] gaps, {name}: {json.dumps(out[name])}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=[2300, 4200, 8300, 20600])
    ap.add_argument("--gap-length", type=int, default=32100)
    ap.add_argument("--fast-prefill", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default=str(ROOT / "raw" / "prefix_store_4chip.json"))
    args = ap.parse_args()
    if args.fast_prefill:
        enable_fast_prefill()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {}

    def save(key: str, value: Any) -> None:
        res[key] = value
        path.write_text(json.dumps(res, indent=2))

    recorder = Recorder()
    adapter: Optional[Any] = None
    engine: Optional[InProcessEngine] = None
    try:
        with run_before_capture(check_copy):
            adapter = adapter_module.NemoChonkAdapter(
                model_dir=os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"),
                stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=8)
        adapter.model.mixer_ids_of_attention = adapter.runner.dsa_ids
        save("flags", adapter.loaded_runtime_info()["flags"])
        with no_new_programs(adapter.sess.mesh_device, "check_copy"):
            save("copy", check_copy(adapter))
        print(f"[prefix-store] copy: {json.dumps(res['copy'])}", flush=True)
        with patch.object(prefill_module, "prefill_chunked", recorder), patch.object(adapter_module, "prefill_chunked", recorder):
            engine = InProcessEngine(adapter, total_slots=8, prefix_cache_gb=16)
            save("logits", check_logits(engine, recorder, args.lengths, lambda rows: save("logits", rows)))
            save("gaps", gaps(engine, args.gap_length))
            wait_for_saves(engine)
            save("store", engine._prefixes.stats())
            found = engine._prefixes.store.find("default", prompt(args.gap_length, 31))
            save("state", check_state(adapter, found.state, found.cut))
            print(f"[prefix-store] state: {json.dumps(res['state'])}", flush=True)
    finally:
        if engine is not None:
            engine.close()
        elif adapter is not None:
            adapter.close()
    ok = {"copy": all(res["copy"][k] for k in ("host_round_trip", "blocks_equal_on_every_chip", "chips_agree")),
          "logits": all(r["pass"] for r in res["logits"].values()),
          "state": all(res["state"][k] for k in ("S", "conv_packed", "conv_history", "differs_between_chips")),
          "no_errors": res["store"]["errors"] == 0}
    save("passed", ok)
    save("all_pass", all(ok.values()))
    print(f"[prefix-store] all_pass={res['all_pass']} {json.dumps(ok)} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
