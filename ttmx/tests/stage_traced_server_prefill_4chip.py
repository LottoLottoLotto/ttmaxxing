#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Stage check of the traced prefill in the server's adapter on 4 chips, without HTTP.

    stage_traced_server_prefill_4chip.py --slots 8 --out raw/traced_server_prefill_8slot.json      then --slots 1

1. bits    every prompt of 17 to 128 tokens, untraced and from the traces: the logits, the last hidden state, the recurrent
           states of the slot and the KV rows must be equal bit for bit, and so must three greedy tokens after them. In a
           server with 8 slots as a lone user and as one of a batch, there with scattered KV blocks. A third prefill, untraced
           into blocks that nothing has used, tells which side is wrong. A difference is given with its row numbers.
           A server with one slot does not wipe its blocks, and the two paths clear different numbers of rows behind a prompt.
           What earlier requests left there is listed under `behind_the_prompt`. It counts as harmless only if 2 and 3 pass.
2. wiped   the same with the blocks wiped before each prefill: all rows must be equal, and zero behind the prompt, also in
           the block after it. A stray write shows here.
3. garbage rows behind the prompt, of the draft head too, are filled with large numbers before the first step. After 80 more
           tokens, tokens, recurrent states and KV rows must be those of a run with zeros there: no step may read them.
4. others  8 slots: while another prompt is between two of its chunks and a third slot has decoded, a traced prefill must
           leave their states, KV rows and next tokens alone.
5. ms      both paths, and where the time of the traced one goes. The traces are also timed one by one, which shows what a
           recurrent, an attention and a MoE layer cost.

It also prints the DRAM scratch and the trace region in use.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")  # a hung kernel raises instead of blocking
for name in ("TTMX_BATCHED_MINP", "TTMX_FUSED_KV_APPEND", "TTMX_ROW_POOL", "TTMX_PACK_LANES", "TTMX_COUPLED_DRAFTS", "TTMX_TRACED_PREFILL"):
    os.environ.setdefault(name, "1")

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.blocks import sampling  # noqa: E402
from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402
from ttmx.core.fast_prefill import enable_fast_prefill  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.models.nemochonk.traced_prefill import read_candidates  # noqa: E402

NOISE = SamplingConfig(temperature=1.0, seed=7)  # a sampled first token shows its logits to `draw_token`
GREEDY = SamplingConfig(temperature=0.0)
PLAIN = SamplingConfig(temperature=0.0, spec_k=0)
EDGES = (17, 31, 32, 33, 43, 61, 62, 63, 64, 65, 66, 95, 96, 97, 125, 126, 127, 128)  # around tiles and blocks


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    kind = {4: torch.int32, 2: torch.int16}[a.element_size()]
    return a.shape == b.shape and torch.equal(a.contiguous().view(kind), b.contiguous().view(kind))


def chips(t: Any) -> List[torch.Tensor]:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


class Server:
    def __init__(self, adapter: NemoChonkAdapter) -> None:
        self.ad, self.r, self.b = adapter, adapter.runner, adapter._batched
        assert adapter._traced_prefill is not None and adapter._traced_prefill.live, "the traces are not captured"

    def prompt(self, n: int) -> List[int]:
        g = random.Random(n)
        return [g.randrange(1000, 100_000) for _ in range(n)]

    def blocks(self, table: Tuple[int, ...]) -> Tuple[int, ...]:
        """The KV blocks a prompt really gets. With one slot the adapter ignores the table: they are 0, 1, 2, ..."""
        return table if self.b is not None else self.r._last_block_table or tuple(range(self.r._num_kv_blocks))

    @contextlib.contextmanager
    def elsewhere(self, table: Tuple[int, ...]) -> Iterator[None]:
        """Let a server with one slot use other blocks for a while."""
        if self.b is None:
            self.r.set_block_table(table)
        try:
            yield
        finally:
            if self.b is None:
                self.r.set_block_table(range(self.r._num_kv_blocks))
                self.r._last_block_table, self.r._highest_block = None, []
                for mi in self.r.dsa_ids:
                    self.r.states[mi].block_table = None

    def caches(self) -> Iterator[Tuple[str, Any]]:
        for mi in self.r.dsa_ids:
            st = self.r.states[mi]
            yield from ((f"K {mi}", st.k_cache_paged), (f"V {mi}", st.v_cache_paged), (f"index K {mi}", st.idx_k_cache_paged))

    def fill(self, blocks: Sequence[int], tokens: int, garbage: bool, drafts: bool = False) -> None:
        """Overwrite the rows from position `tokens` on in four blocks of the KV caches, or of the lone draft head's."""
        g = torch.Generator().manual_seed(tokens)
        for _, cache in (("", self.r.mtp.k_cache_paged), ("", self.r.mtp.v_cache_paged)) if drafts else self.caches():
            for i, block in enumerate(blocks):
                first = tokens - 64 * i
                if first >= 64:
                    continue
                view = ttnn.narrow(cache, 0, int(block), 1)  # no program and no allocation
                rows = ttnn.to_torch(ttnn.get_device_tensors(view)[0]).clone()
                noise = torch.randn(rows[:, :, max(first, 0):].shape, generator=g) * 100 if garbage else torch.zeros(())
                rows[:, :, max(first, 0):] = noise.to(rows.dtype)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(rows, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.r.rep), view)
                if not same(ttnn.to_torch(ttnn.get_device_tensors(view)[-1]), rows):
                    raise RuntimeError("the stage could not write a KV block")

    def prefill(self, slot: int, text: Sequence[int], table: Tuple[int, ...], lone: bool, traced: bool) -> Tuple[Dict[str, torch.Tensor], int]:
        """Prefill into an empty slot. Returns everything that later steps read, and the first token."""
        ad = self.ad
        ad._traced_prefill.live = traced
        ad.reset_slot(slot)
        ad.prepare_blocks(table)
        seen: Dict[str, torch.Tensor] = {}
        draw = sampling.draw_token

        def spy(payload, *args, **kw):
            seen["logits"] = payload[1].float().clone()
            return draw(payload, *args, **kw)

        with patch.object(sampling, "draw_token", spy):
            token, info = ad.prefill_chunk(slot, list(text), 0, table, NOISE, is_final=True, use_solo_spec=lone, full_prompt_ids=list(text))
        assert (info["prefill_path"] == "traced") == traced, info
        ad._traced_prefill.live = True
        if lone or self.b is None:
            seen["last_h"] = ttnn.to_torch(ttnn.get_device_tensors(self.r.h_norm_m1)[0])[0, 0, 0].clone()
        seen.update(self.state(slot, len(text), table, lone))
        return seen, token

    def state(self, slot: int, tokens: int, table: Tuple[int, ...], lone: bool) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for mi in self.r.gdp_ids:
            if lone or self.b is None:
                st = self.r.states[mi]
                tensors, first = (st.S, st.conv_packed), 0
            else:
                tensors, first = (self.b.gdp_S_pool[mi], self.b.gdp_conv_pool[mi]), self.b._state_of[slot] * self.ad.model.mixers[mi].H
            for name, t in zip(("S", "conv"), tensors):
                for c, x in enumerate(chips(t)):
                    out[f"{name} {mi} chip{c}"] = x[:, first : first + self.ad.model.mixers[mi].H].clone()
        for name, t in self.caches():  # one block more than the prompt has
            for i, block in enumerate(self.blocks(table)[: -(-tokens // 64) + 1]):
                view = ttnn.narrow(t, 0, int(block), 1)
                out[f"{name} block {i}"] = ttnn.to_torch(ttnn.get_device_tensors(view)[0]).clone()
        return out

    def steps(self, slots: Sequence[int], tokens: List[int], positions: List[int], tables: Sequence[Tuple[int, ...]], n: int = 3,
              mode: str = "plain", config: SamplingConfig = GREEDY) -> List[List[int]]:
        out = []
        for _ in range(n):
            res = self.ad.decode_step(StepCmd(
                mode=mode, slot_ids=tuple(slots), token_ids=tuple(tokens), logical_pos=tuple(positions), block_tables=tuple(tables),
                sampling=(config,) * len(slots)))
            tokens = [t[-1] for t in res.emitted_tokens]
            positions = [p + len(t) for p, t in zip(positions, res.emitted_tokens)]
            out.append(tokens if mode == "plain" else [t for new in res.emitted_tokens for t in new])
        return out


def wrong_rows(a: torch.Tensor, b: torch.Tensor) -> List[int]:
    bits = lambda t: t.contiguous().view(torch.int16)
    return (bits(a) != bits(b)).any(dim=-1).reshape(-1).nonzero().flatten().tolist()


def compare(want: Dict[str, torch.Tensor], got: Dict[str, torch.Tensor], fresh: Dict[str, torch.Tensor], tokens: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(differences that count, differences in rows behind the prompt), by tensor. Rows are positions in the prompt."""
    counts: Dict[str, Any] = {}
    behind: Dict[str, Any] = {}
    assert want.keys() == got.keys() == fresh.keys()
    for name in want:
        a, b, ref = want[name], got[name], fresh[name]
        if " block " not in name:
            if not (same(a, b) and same(a, ref)):
                counts[name] = {"untraced_is_right": same(a, ref), "traced_is_right": same(b, ref)}
            continue
        first = 64 * int(name.split(" block ")[1])
        inside = lambda rows: [first + r for r in rows if first + r < tokens]
        beyond = lambda rows: [first + r for r in rows if first + r >= tokens]
        sides = {"untraced_and_traced": wrong_rows(a, b), "untraced_and_unused_blocks": wrong_rows(a, ref), "traced_and_unused_blocks": wrong_rows(b, ref)}
        if any(inside(rows) for rows in sides.values()):
            counts[name] = {k: inside(rows) for k, rows in sides.items()}
        if beyond(sides["untraced_and_traced"]):
            behind[name] = {k: beyond(rows) for k, rows in sides.items()}
    return counts, behind


def check_bits(s: Server, lone: bool, lengths: Sequence[int], save: Callable[[Any], None], wipe: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {"lengths": len(lengths), "different": {}, "behind_the_prompt": {}}
    slot = 0 if lone or s.b is None else 3
    for i, n in enumerate(lengths):
        text = s.prompt(n)
        got = []
        for traced in (False, True):
            table = tuple(range(1, 5)) if lone or s.b is None else ((11, 400, 7, 90) if traced else (200, 5, 33, 34))
            if wipe:
                s.fill(s.blocks(table)[:4], 0, garbage=False)
            state, token = s.prefill(slot, text, table, lone, traced)
            got.append((state, token, s.steps([slot], [token], [n], [table])))
        unused = tuple(range(1000 + 4 * i, 1004 + 4 * i)) if not wipe else tuple(range(2000 + 4 * i, 2004 + 4 * i))
        with s.elsewhere(unused):
            fresh, token = s.prefill(slot, text, unused, lone, False)
            s.ad.reset_slot(slot)
        (want, t0, next0), (mine, t1, next1) = got
        counts, behind = compare(want, mine, fresh, n)
        if wipe:
            counts.update({f"behind the prompt: {k}": v for k, v in behind.items()})
            left = [k for k, t in mine.items() if " block " in k and t[:, :, max(0, n - 64 * int(k.split(" block ")[1])):].any()]
            counts.update({f"not zero behind the prompt: {k}": True for k in left})
        elif behind:
            rows = sorted({r for v in behind.values() for r in v["untraced_and_traced"]})
            out["behind_the_prompt"][str(n)] = {"tensors": len(behind), "rows": rows[:8], "last_row": rows[-1], "first": dict([next(iter(behind.items()))])}
        if counts or not t0 == t1 == token or next0 != next1:
            out["different"][str(n)] = {"count": len(counts), "tensors": dict(list(counts.items())[:6]), "tokens": [[t0, *next0], [t1, *next1], [token]]}
            save(out)
    a, b = (s.prefill(slot, s.prompt(n), tuple(range(1, 5)), lone, True)[0] for n in (43, 44))
    out["control_differs"] = not same(a["logits"], b["logits"])
    out["pass"] = not out["different"] and out["control_differs"]
    return out


def check_garbage(s: Server, lone: bool, lengths: Sequence[int], new: int = 80) -> Dict[str, Any]:
    """Does any step read a row behind the text? With plain steps, and for a lone user also with drafts."""
    out: Dict[str, Any] = {"different": {}, "control_differs": True}
    slot, table = (0, (1, 2, 3, 4)) if lone or s.b is None else (3, (11, 400, 7, 90))
    solo = lone or s.b is None
    for n in lengths:
        for mode in ("plain", "spec") if solo else ("plain",):
            for traced in (False, True):
                ends = []
                for kind in ("zeros", "garbage", "garbage in the prompt") if (n, mode, traced) == (lengths[0], "plain", True) else ("zeros", "garbage"):
                    _, token = s.prefill(slot, s.prompt(n), table, lone, traced)
                    s.fill(s.blocks(table)[:4], n if kind != "garbage in the prompt" else n - 1, garbage=kind != "zeros")
                    if solo:  # its caches start at block 0, and it has no row for the last token yet
                        s.fill(range(4), n - 1, garbage=kind != "zeros", drafts=True)
                    got, at = [token], n
                    while len(got) < new:
                        # the last steps without drafts: other drafts may be accepted, but both runs must end at the same token
                        now = mode if new - len(got) >= 8 else "plain"
                        got += [t for step in s.steps([slot], got[-1:], [at], [table], 1, now, PLAIN if now == "plain" else GREEDY) for t in step]
                        at = n + len(got) - 1
                    assert len(got) == new, len(got)
                    end = s.state(slot, at, table, lone)
                    ends.append((got, {k: v[:, :, : max(0, at - 64 * int(k.split(" block ")[1]))] if " block " in k else v for k, v in end.items()}))
                (tokens, want), (tokens2, mine), *control = ends
                bad = [k for k in want if not same(want[k], mine[k])]
                if bad or tokens != tokens2:
                    out["different"][f"{n} tokens, {mode}, {'traced' if traced else 'untraced'}"] = {"tensors": bad[:6], "count": len(bad), "tokens_equal": tokens == tokens2}
                for _, other in control:  # garbage in one row of the text itself must show
                    out["control_differs"] = any(not same(want[k], other[k]) for k in want if k.startswith("S "))
    out["pass"] = not out["different"] and out["control_differs"]
    return out


def check_others(s: Server) -> Dict[str, Any]:
    """Slot 5 decodes and slot 6 is in the middle of its prompt, when a prompt arrives in slot 2."""
    long, tables = s.prompt(5000), {5: (60, 61, 62), 6: tuple(range(100, 180)), 2: (20, 300, 21)}
    ends: Dict[bool, Any] = {}
    for arrives in (False, True):
        _, token = s.prefill(5, s.prompt(100), tables[5], False, True)
        s.ad.reset_slot(6)
        s.ad.prepare_blocks(tables[6])
        first = None
        for start, stop, _ in CHUNKS.split(0, len(long)):
            first, _ = s.ad.prefill_chunk(6, long[start:stop], start, tables[6], GREEDY, is_final=stop == len(long), full_prompt_ids=long)
            if start == 0 and arrives:
                s.prefill(2, s.prompt(43), tables[2], False, True)
        after = s.state(5, 100, tables[5], False)
        after.update({f"long {k}": v for k, v in s.state(6, 2048, tables[6], False).items()})
        ends[arrives] = (after, first, s.steps([5, 6], [token, first], [100, len(long)], [tables[5], tables[6]]))
        for slot in tables:
            s.ad.reset_slot(slot)
    (want, *rest), (mine, *rest2) = ends[False], ends[True]
    bad = [k for k in want if not same(want[k], mine[k])]
    return {"different": bad[:6], "count": len(bad), "tokens_equal": rest == rest2, "pass": not bad and rest == rest2}


def times(s: Server, lone: bool, lengths: Sequence[int], runs: int) -> Dict[str, Any]:
    slot, table, out = 0 if lone or s.b is None else 3, (1, 2, 3, 4), {}
    traced = s.ad._traced_prefill
    for n in lengths:
        text, ms = s.prompt(n), {False: [], True: []}
        phases: Dict[str, List[float]] = {}
        for _ in range(runs):
            for mode in (False, True):
                traced.live = mode
                s.ad.reset_slot(slot)
                s.ad.prepare_blocks(table)
                ttnn.synchronize_device(s.ad.sess.mesh_device)
                spent = {"host: upload": 0.0, "host: choosing experts": 0.0, "device, waited for": 0.0}
                t0 = time.perf_counter()
                with patch.object(traced, "_route", timed_route(traced, spent)), patch.object(traced, "_write", timed(traced._write, spent, "host: upload")):
                    s.ad.prefill_chunk(slot, text, 0, table, GREEDY, is_final=True, use_solo_spec=lone, full_prompt_ids=text)
                total = (time.perf_counter() - t0) * 1e3
                ms[mode].append(total)
                if mode:
                    spent["last trace, copies and the rest"] = total - sum(spent.values())
                    for k, v in spent.items():
                        phases.setdefault(k, []).append(v)
        traced.live = True
        median = lambda xs: round(statistics.median(xs), 1)
        out[str(n)] = {"untraced": median(ms[False]), "traced": median(ms[True]), "saved": round(median(ms[False]) - median(ms[True]), 1),
                       "split": {k: median(v) for k, v in phases.items()}}
    return out


def timed(fn: Callable, spent: Dict[str, float], key: str) -> Callable:
    def call(*args):
        t0 = time.perf_counter()
        out = fn(*args)
        spent[key] += (time.perf_counter() - t0) * 1e3
        return out
    return call


def timed_route(traced: Any, spent: Dict[str, float]) -> Callable:
    """`_route`, with the wait for the device apart from the work of the host."""
    route = traced._route

    def call(layer, C: int, tokens: int, candidates: Callable) -> None:
        t0 = time.perf_counter()
        got = candidates()
        t1 = time.perf_counter()
        route(layer, C, tokens, lambda: got)
        spent["device, waited for"] += (t1 - t0) * 1e3
        spent["host: choosing experts"] += (time.perf_counter() - t1) * 1e3
    return call


def layer_times(s: Server, C: int, runs: int) -> Dict[str, Any]:
    """Device ms of each trace alone. One holds the shared expert of a MoE layer, the next one its other
    experts and the layers up to the next router."""
    traced, sess, md = s.ad._traced_prefill, s.ad.sess, s.ad.sess.mesh_device
    text, names = s.prompt(C - 5), traced._names(C)
    kinds: List[str] = [""]
    for blk in s.ad.model.blocks:
        kinds[-1] += "R" if blk.mixer_type == "M" else "A"
        if blk.ffn_type == "E":
            kinds += ["S", "E"]
        elif blk.ffn_idx is not None:
            kinds[-1] += "D"
    kinds[-1] += "L"  # the last norm and the logits
    ms = [[] for _ in names]
    traced._write(C, text)
    for _ in range(runs):
        for i, name in enumerate(names):
            ttnn.synchronize_device(md)
            t0 = time.perf_counter()
            sess.execute_trace(name, blocking=True)
            ms[i].append((time.perf_counter() - t0) * 1e3)
            if i % 2 == 1:
                traced._route(traced.moe_layers[i // 2], C, len(text), read_candidates(md, traced.out[C]))
    each = [statistics.median(x) for x in ms]
    by_kind: Dict[str, List[float]] = {}
    for kind, x in zip(kinds, each, strict=True):
        by_kind.setdefault(kind, []).append(x)
    return {"sum": round(sum(each), 1), "legend": "S shared expert, E other experts, R recurrent, A attention, D dense, L logits; in the order they run",
            "traces": {k: {"count": len(v), "ms": round(statistics.mean(v), 2)} for k, v in by_kind.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, choices=(1, 8), default=8)
    ap.add_argument("--lengths", type=int, nargs="+", default=list(range(17, 129)))
    ap.add_argument("--time-lengths", type=int, nargs="+", default=[17, 43, 64, 65, 100, 128])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    enable_fast_prefill()
    path = Path(args.out or ROOT / "raw" / f"traced_server_prefill_{args.slots}slot.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg()}

    def save(key: str, value: Any) -> None:
        res[key] = value
        path.write_text(json.dumps(res, indent=2))

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    adapter: Optional[NemoChonkAdapter] = None
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache,
                                   max_seq_len=args.max_seq_len, max_slots=args.slots)
        s = Server(adapter)
        region = ttnn.device.get_memory_view(adapter.sess.mesh_device, ttnn.BufferType.TRACE)
        spans = adapter._live_arena().stats()["scratch_span_bytes_per_chip"]
        mib = lambda n: round(n * region.num_banks / 2**20, 1)
        save("memory_mib_per_chip", {
            "trace_region_used": mib(region.total_bytes_allocated_per_bank), "trace_region_free": mib(region.total_bytes_free_per_bank),
            "prefill_scratch": round(max(n for name, n in spans.items() if name.startswith("prefill")) / 2**20, 1),
            "arena": round(adapter._live_arena().stats()["arena_placeholder_bytes_per_chip"] / 2**20, 1), **adapter.kv_pool_sizing_info})
        print(f"[traced-server-prefill] memory: {json.dumps(res['memory_mib_per_chip'])}", flush=True)
        modes = {"lone": True, "batch": False} if args.slots > 1 else {"lone": False}
        for name, lone in modes.items():
            save(f"bits, {name}", check_bits(s, lone, args.lengths, lambda r, name=name: save(f"bits, {name}", r)))
            print(f"[traced-server-prefill] bits, {name}: {json.dumps(res[f'bits, {name}'])}", flush=True)
            edges = [n for n in EDGES if n in args.lengths]
            save(f"wiped, {name}", check_bits(s, lone, edges, lambda r, name=name: save(f"wiped, {name}", r), wipe=True))
            print(f"[traced-server-prefill] wiped, {name}: {json.dumps(res[f'wiped, {name}'])}", flush=True)
            save(f"garbage, {name}", check_garbage(s, lone, [n for n in (17, 43, 64, 65, 96, 128) if n in args.lengths]))
            print(f"[traced-server-prefill] garbage, {name}: {json.dumps(res[f'garbage, {name}'])}", flush=True)
        if args.slots > 1:
            save("others", check_others(s))
            print(f"[traced-server-prefill] others: {json.dumps(res['others'])}", flush=True)
        for name, lone in modes.items():
            save(f"ms, {name}", times(s, lone, args.time_lengths, args.runs))
            print(f"[traced-server-prefill] ms, {name}: {json.dumps(res[f'ms, {name}'])}", flush=True)
        save("ms of each trace", {str(C): layer_times(s, C, args.runs) for C in (64, 128)})
        print(f"[traced-server-prefill] traces: {json.dumps(res['ms of each trace'])}", flush=True)
        save("all_pass", all(r["pass"] for k, r in res.items() if k.startswith(("bits", "wiped", "garbage", "others"))))
    finally:
        if adapter is not None:
            adapter.close()
    print(f"[traced-server-prefill] all_pass={res['all_pass']} -> {path}", flush=True)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
