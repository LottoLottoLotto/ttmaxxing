#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Where the time of a decode step goes, in an 8-slot server with the default flags, on 4 chips.

    stage_step_profile_4chip.py --out raw/step_profile.json

real   steps through the server's adapter with its own traces: one user plain and with drafts, two and four users (with
       drafts, as by default, and plain) and eight, at about 450, 2,500, 30,000 and 100,000 tokens. Wall time with the host.
parts  how long each part of the same graphs takes. A part's time is what the step gets longer when the trace holds each op of
       that part twice. The second run writes the same results into the same buffers, and the recurrent kernel's into spare
       states, so every other op sees the data of a real step: leaving a part out would change what the others compute, for
       example how many different experts a step reads. Each trace is replayed from the same states and inputs, one at a
       time and in turn. `everything` holds all parts twice and checks that the parts add up.
short  a tier of 512 rows for contexts up to 512 tokens against the one of 2,048: ms, and the bits of the last hidden state and
       of all logits over some steps.

Users of long contexts share the blocks of one prompt, but each has blocks of its own for its new rows, and they lie where
they would without sharing. So the pool is scored as far as in reality. What does not fit the pool is left out and said so.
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
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import patch

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "10")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import ttnn  # noqa: E402

from ttmx.blocks import dsa, gdp, moe  # noqa: E402
from ttmx.blocks.dsa import alloc_lc1_scratch_bufs  # noqa: E402
from ttmx.models.nemochonk.chunks import CHUNKS  # noqa: E402
from ttmx.core.fast_prefill import SERVE_DECODE, SERVE_PREFILL  # noqa: E402
from ttmx.core.interfaces import SamplingConfig, StepCmd  # noqa: E402
from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm  # noqa: E402
from ttmx.kernels.d3_ops import NemoChonkClampedRelu2, NemoChonkShardMinPFilter  # noqa: E402
from ttmx.kernels.k1_moe import NemoChonkBatchedExperts, NemoChonkFusedRouter  # noqa: E402
from ttmx.kernels.k2_gdp import NemoChonkGDPSuper  # noqa: E402
from ttmx.models.nemochonk.adapter import NemoChonkAdapter  # noqa: E402
from ttmx.models.nemochonk.tekken_fast import FastTekkenV15  # noqa: E402

DRAFTS, PLAIN = SamplingConfig(temperature=0.0), SamplingConfig(temperature=0.0, spec_k=0)
CONTEXTS = (448, 2496, 30016, 100032)  # whole blocks, so that users can share them
ROOM = 640  # tokens a user may write in this stage
REAL_STEPS, WARM_STEPS, OWN_STEPS = 20, 4, 8

PARTS = (
    "norms", "recurrent: input matmul", "recurrent: kernel", "recurrent: output matmul", "recurrent: all-reduce",
    "experts: input matmuls", "experts: router, activation, norm", "experts: the experts", "experts: output matmul", "experts: all-reduces",
    "attention: projections", "attention: append", "attention: scoring", "attention: selecting", "attention: gathering",
    "attention: itself", "attention: all-reduce", "dense layers", "output: matmul", "output: picking",
)
ALL = "everything"
Graph = Callable[[], None]


class Twice:
    """Runs the ops of `part` twice while a graph is built."""

    def __init__(self, model: Any, b: Any, r: Any) -> None:
        self.part, self.scope, self.in_dense, self.ops = "", "", False, {}
        self.logits = {id(b.bufs[B]["logits"]) for B in b.bufs} | {id(r.logits_m1)} | {id(vb["logits"]) for vb in r.vbufs.values()}
        self.of: Dict[int, str] = {id(model.lm_head_w): "output: matmul"}
        for layer in model.mixers.values():
            if hasattr(layer, "wqkvgdb"):
                self.of.update({id(layer.wqkvgdb): PARTS[1], id(layer.wo): PARTS[3]})
            else:
                self.of.update({id(w): "attention: projections" for w in (layer.wq, layer.wk, layer.wv, layer.wo, layer.idx_wk, layer.idx_k_norm_w)})
                self.of.update({id(w): "attention: scoring" for w in (layer.idx_q_norm_w, layer.idx_wq_b, layer.idx_w_proj)})
        for ffn in model.ffns.values():
            if hasattr(ffn, "w_gd"):
                self.of.update({id(ffn.w_gd): "experts: input matmuls", id(ffn.sh_w1): "experts: input matmuls", id(ffn.w_su): "experts: output matmul"})
        spare = lambda like: ttnn.from_torch(torch.zeros(tuple(int(n) for n in like.shape)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=b.md,
                                             mesh_mapper=b.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        mi = r.gdp_ids[0]
        self.states = {tuple(t.shape): spare(t) for t in (b.gdp_S_pool[mi], b.gdp_conv_pool[mi], r.states[mi].S, r.states[mi].conv_packed)}

    def on(self, label: str) -> bool:
        """Whether an op of the part `label` runs twice now."""
        yes = self.part in (label, ALL) and not self.in_dense
        self.ops[label] = self.ops.get(label, 0) + yes
        return yes

    @contextlib.contextmanager
    def doubled(self, part: str) -> Iterator[None]:
        self.part, self.ops = part, {}  # how many ops of each part ran twice
        try:
            with contextlib.ExitStack() as stack:
                for owner, name, wrapper in self._wrappers():
                    stack.enter_context(patch.object(owner, name, wrapper(getattr(owner, name))))
                yield
        finally:
            self.part = ""

    def _wrappers(self) -> List[Tuple[Any, str, Callable]]:
        def in_place(label: str) -> Callable:
            """An op that writes into buffers it is given."""
            def wrapper(real: Callable) -> Callable:
                def call(*a, **kw):
                    if self.on(label):
                        real(*a, **kw)
                    return real(*a, **kw)
                return call
            return wrapper

        def by_weight(real: Callable) -> Callable:
            """`linear(x, w)` and `layer_norm(x, weight=w)`."""
            def call(x, *a, **kw):
                label = self.of.get(id(a[0] if a else kw.get("weight")))
                if label and self.on(label):
                    real(x, *a, **kw).deallocate(True)
                return real(x, *a, **kw)
            return call

        def by_scope(real: Callable) -> Callable:
            """Ops inside an attention layer that no other wrapper knows."""
            def call(*a, **kw):
                if self.scope and self.on(self.scope):
                    real(*a, **kw).deallocate(True)
                return real(*a, **kw)
            return call

        def scoped(label: str) -> Callable:
            def wrapper(real: Callable) -> Callable:
                def call(*a, **kw):
                    before, self.scope = self.scope, label
                    try:
                        return real(*a, **kw)
                    finally:
                        self.scope = before
                return call
            return wrapper

        def reduce(label: str) -> Callable:
            def wrapper(real: Callable) -> Callable:
                def call(t, *a, **kw):
                    if self.on(label):
                        real(t, *a, **{**kw, "consume_input": False}).deallocate(True)
                    return real(t, *a, **kw)
                return call
            return wrapper

        def norm(real: Callable) -> Callable:
            def call(kernel, streams, w0, out0, facs, **kw):
                if self.on("norms" if kernel.dim == 3072 else "experts: router, activation, norm"):
                    neutral = {**kw, "write_facs": ((0.0,) * 3, (1.0,) * 3)} if kernel.do_write else kw  # leaves the streams as they are
                    real(kernel, streams, w0, out0, facs, **neutral)
                return real(kernel, streams, w0, out0, facs, **kw)
            return call

        def recurrent(real: Callable) -> Callable:
            def call(kernel, x, conv_w, conv, S, *a, **kw):
                if self.on("recurrent: kernel"):
                    real(kernel, x, conv_w, self.states[tuple(conv.shape)], self.states[tuple(S.shape)], *a, **kw)
                return real(kernel, x, conv_w, conv, S, *a, **kw)
            return call

        def dense(real: Callable) -> Callable:
            def call(*a, **kw):
                twice, self.in_dense = self.on("dense layers"), True
                try:
                    if twice:
                        real(*a, **kw).deallocate(True)
                    return real(*a, **kw)
                finally:
                    self.in_dense = False
            return call

        def copy(real: Callable) -> Callable:
            def call(src, dst, *a, **kw):
                if id(dst) in self.logits and self.on("output: picking"):
                    real(src, dst, *a, **kw)
                return real(src, dst, *a, **kw)
            return call

        def append_one(real: Callable) -> Callable:
            def call(layer, k, v, ik, *a, **kw):  # frees k, v and ik
                before, self.scope = self.scope, ""  # its slices are not the attention's
                try:
                    if self.on("attention: append"):
                        real(layer, *(ttnn.clone(t, memory_config=ttnn.L1_MEMORY_CONFIG) for t in (k, v, ik)), *a, **kw)
                    return real(layer, k, v, ik, *a, **kw)
                finally:
                    self.scope = before
            return call

        found = [
            (ttnn, "linear", by_weight), (ttnn, "layer_norm", by_weight), (ttnn, "copy", copy),
            (NemoChonkWideRMSNorm, "run", norm), (NemoChonkGDPSuper, "run", recurrent), (moe.DenseFFNTT, "forward", dense),
            (NemoChonkFusedRouter, "run", in_place("experts: router, activation, norm")),
            (NemoChonkClampedRelu2, "run", in_place("experts: router, activation, norm")),
            (NemoChonkBatchedExperts, "run", in_place("experts: the experts")),
            (NemoChonkShardMinPFilter, "run", in_place("output: picking")),
            (gdp, "all_reduce_tp", reduce("recurrent: all-reduce")), (moe, "all_reduce_tp", reduce("experts: all-reduces")),
            (dsa, "all_reduce_tp", reduce("attention: all-reduce")), (dsa, "append_kv_rows", in_place("attention: append")),
            (dsa.DSALayerTT, "_append_per_lane", append_one), (dsa, "run_dsa_iw_pack", in_place("attention: scoring")),
            (dsa, "run_dsa_topk_pipeline", in_place("attention: selecting")), (dsa, "run_sparse_kv_gather", in_place("attention: gathering")), (dsa, "gather_rows", in_place("attention: gathering")),
            (dsa.DSALayerTT, "forward_sparse_decode_inplace", scoped("attention: itself")), (dsa.DSALayerTT, "index_scores", scoped("attention: scoring")),
            (dsa.DSALayerTT, "compute_indexer_k_decode", scoped("")),
        ]
        found += [(ttnn, name, by_scope) for name in ("slice", "matmul", "transpose", "mul", "add", "softmax", "typecast")]
        return found


class User:
    def __init__(self, slot: int, table: Tuple[int, ...], text: List[int], pos: int, token: int) -> None:
        self.slot, self.table, self.text, self.pos, self.token = slot, table, text, pos, token


class Profile:
    def __init__(self, adapter: NemoChonkAdapter, corpus: List[int], deadline: float) -> None:
        self.ad, self.b, self.r, self.sess, self.md = adapter, adapter._batched, adapter.runner, adapter.sess, adapter.sess.mesh_device
        self.corpus, self.deadline = corpus, deadline
        self.twice: Optional[Twice] = None
        self.pool = int(self.b.usable_pool_blocks)

    def late(self) -> bool:
        return time.monotonic() > self.deadline

    # --- users ---

    def table(self, context: int, user: int) -> Tuple[int, ...]:
        """Blocks of a user: every user's blocks lie behind those of the users before."""
        size = (context + ROOM) // 64
        own = tuple(range(1 + user * size, 1 + (user + 1) * size))
        return own if context <= 2496 or user == 0 else self.table(context, 0)[: context // 64] + own[context // 64 :]

    def fit(self, context: int) -> int:
        return min(8, (self.pool - 1) // ((context + ROOM) // 64))

    def text(self, user: int) -> List[int]:
        return self.corpus[user * 7001 :]

    def lone_user(self, context: int) -> User:
        ad, table, text = self.ad, self.table(context, 0), self.text(0)
        for slot in range(8):
            ad.reset_slot(slot)
        ad.prepare_blocks(table)
        prompt = text[:context]
        token, _ = ad.prefill_chunk(0, prompt, 0, table, DRAFTS, is_final=True, use_solo_spec=True, full_prompt_ids=prompt)
        return User(0, table, text[context:], context, token)

    def share(self, first: User, context: int, users: int) -> List[User]:
        """The states of the lone user, who has just got its prompt, for the other slots."""
        out = []
        for u in range(1, users):
            self.b.load_slot_from_states(u, self.r.states, copy_dsa=False)
            out.append(User(u, self.table(context, u), self.text(u), context, first.token))
        h = ttnn.to_torch(ttnn.get_device_tensors(self.r.h_norm_m1)[0])[0, 0, 0].float()
        for user in out if self.b.drafts is not None and context < 32000 else ():
            self.b.drafts.follow(user.slot)
            self.b.drafts.start(user.slot, context, h, first.token)
        self.ad._check_after_prefill()
        return out

    def other_users(self, context: int, users: int) -> List[User]:
        out = []
        for u in range(1, users):
            table, text = self.table(context, u), self.text(u)
            self.ad.prepare_blocks(table)
            prompt, token = text[:context], -1
            for start, stop, _ in CHUNKS.split(0, context):
                token, _ = self.ad.prefill_chunk(u, prompt[start:stop], start, table, DRAFTS, is_final=stop == context, full_prompt_ids=prompt)
            out.append(User(u, table, text[context:], context, token))
        return out

    def step(self, users: Sequence[User], config: SamplingConfig, own_text: bool = False) -> int:
        """One step of the server; returns the number of new tokens. With `own_text` everybody goes on with a text of their own."""
        res = self.ad.decode_step(StepCmd(
            mode="plain" if len(users) > 1 or config is PLAIN else "mtp_verify", slot_ids=tuple(u.slot for u in users), token_ids=tuple(u.token for u in users),
            logical_pos=tuple(u.pos for u in users), block_tables=tuple(u.table for u in users), sampling=(config,) * len(users)))
        for u, tokens in zip(users, res.emitted_tokens):
            u.pos += len(tokens)
            u.token = u.text.pop(0) if own_text else tokens[-1]
        return sum(len(t) for t in res.emitted_tokens)

    # --- real steps ---

    def real(self, users: Sequence[User], config: SamplingConfig) -> Dict[str, Any]:
        ran: List[str] = []
        execute = self.sess.execute_trace

        def spy(name, *a, **kw):
            ran.append(name)
            return execute(name, *a, **kw)

        ms: Dict[str, List[float]] = {}
        tokens = 0
        with patch.object(self.sess, "execute_trace", spy):
            for i in range(WARM_STEPS + REAL_STEPS):
                ran.clear()
                t0 = time.perf_counter()
                n = self.step(users, config)
                spent = (time.perf_counter() - t0) * 1e3
                if i >= WARM_STEPS:
                    tokens += n
                    ms.setdefault(", ".join(ran), []).append(spent)
        usual = max(ms, key=lambda k: len(ms[k]))
        return {"ms": round(statistics.median([x for xs in ms.values() for x in xs]), 2), "tokens_per_step": round(tokens / REAL_STEPS, 2),
                "traces": {k: {"steps": len(v), "ms": round(statistics.median(v), 2)} for k, v in ms.items()}, "usual": usual}

    def real_steps(self, context: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        t0 = time.perf_counter()
        first, fit = self.lone_user(context), self.fit(context)
        others = self.share(first, context, fit) if context > 2496 else []
        out["seconds to prefill one"] = round(time.perf_counter() - t0, 1)
        if self.r.can_verify(first.pos + 100):
            out["1 user, drafts"] = self.real([first], DRAFTS)
        out["1 user, plain"] = self.real([first], PLAIN)
        if context <= 2496:
            others = self.other_users(context, fit)
        users = [first, *others]
        for _ in range(OWN_STEPS):
            self.step(users, PLAIN, own_text=True)
        for n in (2, 4, 8):
            if n > fit:
                out[f"{n} users"] = f"{n} contexts of {context} tokens do not fit the pool of {self.pool} blocks"
                continue
            if n in (self.b.drafts.sizes if self.b.drafts is not None else ()) and context < 32000:
                out[f"{n} users, drafts"] = self.real(users[:n], DRAFTS)
            out[f"{n} users, plain"] = self.real(users[:n], PLAIN)
        return out

    # --- replays ---

    def no_traces(self) -> None:
        """From here on nothing of the server's is replayed, so whatever a prefill allocates may lie anywhere."""
        for traced in (self.ad._traced_prefill, self.ad._group_prefill):
            if traced is not None:
                traced.live = False
        self.r.drop_deferred_traces()
        self.b.release_all_traces()
        self.sess.release_all_traces()
        self.r.persistent = frozenset()

    def replay(self, graphs: Dict[str, Graph], runs: int, restore: Graph = lambda: None) -> Dict[str, float]:
        """Median ms of each graph as a trace, each from the same states."""
        self.no_traces()
        restore()
        for graph in graphs.values():  # nothing may compile during a capture
            graph()
            ttnn.synchronize_device(self.md)
        restore()
        ms: Dict[str, List[float]] = {name: [] for name in graphs}
        try:
            for name, graph in graphs.items():
                with self.sess.capture_trace(name):
                    graph()
            names = list(graphs)
            for run in range(runs + 1):
                for name in names[run % len(names) :] + names[: run % len(names)]:
                    restore()
                    ttnn.synchronize_device(self.md)
                    t0 = time.perf_counter()
                    self.sess.execute_trace(name, blocking=True)
                    if run:
                        ms[name].append((time.perf_counter() - t0) * 1e3)
        finally:
            for name in graphs:
                self.sess.release_trace(name)
            restore()
        return {name: statistics.median(x) for name, x in ms.items()}

    def split(self, graph: Graph, h_norm: Any, scans: bool, runs: int, restore: Graph = lambda: None, more: Optional[Dict[str, Graph]] = None) -> Dict[str, Any]:
        def twice(part: str) -> None:
            with self.twice.doubled(part):
                graph()

        self.no_traces()
        kept = []
        for run in (graph, lambda: twice(ALL)):
            restore()
            run()
            kept.append(torch.cat([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(h_norm)]))
        ops = {p: n for p, n in self.twice.ops.items() if n}
        parts = [p for p in PARTS if p in ops]
        missing = set(PARTS) - set(parts) - {"attention: gathering"} - (set() if scans else {"attention: scoring", "attention: selecting"})
        if missing:
            raise RuntimeError(f"the stage did not find the ops of {sorted(missing)}")
        graphs: Dict[str, Graph] = {"step": graph, **{p: lambda p=p: twice(p) for p in (*parts, ALL)}, "step again": graph, **(more or {})}
        ms = self.replay(graphs, runs, restore)
        step = (ms["step"] + ms["step again"]) / 2
        found = {p: ms[p] - step for p in parts}
        total = sum(found.values())
        return {"ms": round(step, 3), "ms_again": round(ms["step again"], 3), "parts": {p: round(v, 3) for p, v in found.items()}, "ops": ops,
                "running_ops_twice_changes_nothing": torch.equal(*kept),
                "sum_of_parts": round(total, 3), "rest": round(step - total, 3), "sum_is_percent_of_step": round(100 * total / step, 1),
                "everything_twice_adds": round(ms[ALL] - step, 3), "other_traces": {k: round(ms[k], 3) for k in more or {}}}

    def host(self, t: torch.Tensor, dtype: Any, to: Any, layout: Any = None) -> None:
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dtype, layout=layout or ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.b.rep), to)

    def lone_inputs(self, pos: int, token: int, draft: int) -> None:
        r, ints = self.r, lambda xs: torch.tensor(xs, dtype=torch.int32)
        self.host(ints([[token]]), ttnn.uint32, r.tok_m1)
        for name, at in (("pos_m1", pos), ("mtp_pos", pos - 1)):
            ttnn.copy_host_to_device_tensor(r._get_pos_h(at), getattr(r, name))
        for name, at in (("pos_f_m1", pos), ("mtp_pos_f", pos - 1)):
            ttnn.copy_host_to_device_tensor(r._get_pos_f(at), getattr(r, name))
        self.host(ints([[token]]), ttnn.uint32, r.mtp_tok)
        vb = r.vbufs[2]
        self.host(ints([[token, draft]]), ttnn.uint32, vb["toks"])
        ttnn.copy_host_to_device_tensor(r._get_pos_f(pos), vb["pos_f"])
        for row in range(2):
            ttnn.copy_host_to_device_tensor(r._get_pos_h(pos + row), vb["pos_list"][row])
        self.host(ints([pos, pos + 1]), ttnn.int32, vb["pos_B"])

    def lone_graphs(self, pos: int) -> Dict[str, Graph]:
        """The traces that the server would have for a lone user at `pos`."""
        return dict(self.r._trace_plan(**self.r._capture_after(pos, verify_widths_override=(2,)), with_m1=True))

    def batch_inputs(self, users: Sequence[User], drafts: bool, keep: bool = False) -> Tuple[int, int]:
        """Put a step for `users` on the device. It stores its states where no user's are, unless `keep`: then the users go
        on from them, with the next token of their text. Returns (rows, tier)."""
        b, n = self.b, len(users)
        now = [b._state_of[u.slot] for u in users]
        free = [s for s in range(b.gdp_states) if s not in {b._state_of[s] for s in range(8)}]
        out = free[:n]
        states, outs = list(now), list(out)
        tokens, at, tables = [u.token for u in users], [u.pos for u in users], [u.table for u in users]
        if drafts:
            states, outs = states + out, outs + free[n : 2 * n]
            tokens, at, tables = tokens + [u.text[0] for u in users], at + [p + 1 for p in at], tables * 2
        b._write_inputs(len(states), states, outs, tokens, at, tables)
        tier = b.tier_for_step([u.slot for u in users], [p + 1 for p in at[:n]] if drafts else at, tables[:n])
        if drafts and b.drafts is not None:
            vb = b.drafts.bufs[n]
            rows = torch.zeros((2 * n, int(vb["tables"].shape[1])), dtype=torch.int32)
            for i, table in enumerate(tables):
                rows[i, : len(table)] = torch.tensor(table, dtype=torch.int32)
            self.host(torch.tensor([tokens], dtype=torch.int32), ttnn.uint32, vb["toks"])
            self.host(torch.tensor([p - 1 for p in at], dtype=torch.int32), ttnn.int32, vb["pos"])
            self.host(rows, ttnn.int32, vb["tables"])
            vb["table_key"] = None
        if keep:
            for u, state in zip(users, outs[-n:]):
                b._state_of[u.slot] = state
                u.pos += 2 if drafts else 1
                u.token = u.text.pop(0) if not drafts else (u.text.pop(0), u.text.pop(0))[1]
        return len(states), tier

    def profile_users(self, context: int, need: int) -> Tuple[User, List[User], Graph]:
        """(the lone user, the others, a function that joins them into a batch). Without traces of the server."""
        self.no_traces()
        first = self.lone_user(context)
        self.r.drop_deferred_traces()
        others = self.share(first, context, need) if context > 2496 else []

        def join() -> None:
            others.extend(self.other_users(context, need) if context <= 2496 else [])
            for _ in range(OWN_STEPS):
                self.step([first, *others], PLAIN, own_text=True)
            self.no_traces()
        return first, others, join

    def parts(self, context: int, runs: int, save: Callable[[str, Any], None]) -> None:
        r, fit = self.r, self.fit(context)
        if self.twice is None:
            self.twice = Twice(self.ad.model, self.b, r)
        first, others, join = self.profile_users(context, fit)
        r.snapshot_gdp_on_device()
        restore = lambda: r.restore_gdp_on_device(first.pos)
        self.lone_inputs(first.pos, first.token, first.text[0])
        plan = self.lone_graphs(first.pos)
        verify = next((name for name in plan if name.startswith("verify_m2")), None)
        plain = next(name for name in plan if name.startswith("decode_m1"))
        if verify is not None:
            small = {name: graph for name, graph in plan.items() if name.startswith(("mtp_step", "set_mtp_h", "rollback"))}
            save("1 user, drafts", {"trace": verify, **self.split(plan[verify], r.vbufs[2]["h_norm"], context > 2048, runs, restore, small)})
        save("1 user, plain", {"trace": plain, **self.split(plan[plain], r.h_norm_m1, context > 2048, runs, restore)})
        join()
        users = [first, *others]
        for n in (2, 4, 8):
            if n > fit or self.late():
                save(f"{n} users", "does not fit the KV pool" if n > fit else "left out: no time")
                continue
            drafts = self.b.drafts is not None and n in self.b.drafts.sizes and context < 32000
            rows, tier = self.batch_inputs(users[:n], drafts)
            graph = lambda: self.b._run_batched_graph(rows, tier, users=n if drafts else None)
            more = {"draft head": lambda: self.b.drafts.run_graph(n)} if drafts else {}
            save(f"{n} users, {'drafts' if drafts else 'plain'}", {"rows": rows, "tier": tier, **self.split(graph, self.b.bufs[rows]["h_norm"], context > 2048, runs, more=more)})

    # --- 512 rows ---

    def short_tier(self, runs: int, steps: int, save: Callable[[str, Any], None]) -> None:
        r, b = self.r, self.b
        first, others, join = self.profile_users(CONTEXTS[0], 8)
        position, K = first.pos, 512
        cut = lambda t: ttnn.slice(t, [0, 0, 0, 0], [*(int(n) for n in t.shape)][:3] + [K])
        vb = r.vbufs[2]
        small = {name: cut(t) for name, t in (("arange", r._arange_m1_short), ("mask", r.mask_m1_short), ("arange 2", vb["arange_short"]), ("mask 2", vb["mask_short"]))}
        attention = [self.ad.model.mixers[mi] for mi in b.dsa_ids]

        def lone(rows: int, limit: int) -> None:
            with contextlib.ExitStack() as stack:
                if limit == K:
                    stack.enter_context(patch.object(r, "_arange_m1_short", small["arange"]))
                    stack.enter_context(patch.object(r, "mask_m1_short", small["mask"]))
                    stack.enter_context(patch.dict(vb, arange_short=small["arange 2"], mask_short=small["mask 2"]))
                r._run_m1_graph(kv_len_limit=limit) if rows == 1 else r._run_verify_M_graph(rows, kv_len_limit=limit)

        for rows, name in ((1, "1 user, plain"), (2, "1 user, drafts")):
            out = r.h_norm_m1 if rows == 1 else vb["h_norm"]
            logits = r.logits_m1 if rows == 1 else vb["logits"]
            r.snapshot_gdp_on_device()
            self.lone_inputs(position, first.token, first.text[0])
            ms = self.replay({f"tier {k}": lambda k=k: lone(rows, k) for k in (2048, K)}, runs, lambda: r.restore_gdp_on_device(position))
            different = self.compare_tiers(
                lambda k: lone(rows, k), out, logits, rows, steps,
                write=lambda i: self.lone_inputs(position + rows * i, first.text[rows * i], first.text[rows * i + 1]),
                before=r.snapshot_gdp_on_device, between=lambda i: r.restore_gdp_on_device(position + rows * i))
            r.restore_gdp_on_device(position)
            save(name, {"ms": {k: round(v, 3) for k, v in ms.items()}, "saved": round(ms["tier 2048"] - ms[f"tier {K}"], 3), **different})
            # the comparison has moved the states: start the next one from the prompt again
            token = self.lone_user(CONTEXTS[0]).token
            r.drop_deferred_traces()
            first.token = token

        join()
        users = [first, *others]
        for n, drafts in ((2, True), (8, False)):
            drafts = drafts and b.drafts is not None
            rows, _ = self.batch_inputs(users[:n], drafts)
            bufs = alloc_lc1_scratch_bufs(self.md, rows, K=K, layer_keys=b.dsa_ids)

            def batch(limit: int) -> None:
                with contextlib.ExitStack() as stack:
                    if limit == K:
                        stack.enter_context(patch.dict(b.lc1_bufs, {rows: bufs}))
                        for layer in attention:
                            stack.enter_context(patch.object(layer, "topk", K))
                    b._run_batched_graph(rows, limit, users=n if drafts else None)

            ms = self.replay({f"tier {k}": lambda k=k: batch(k) for k in (2048, K)}, runs)
            different = self.compare_tiers(batch, b.bufs[rows]["h_norm"], b.bufs[rows]["logits"], rows, steps,
                                           write=lambda i: self.batch_inputs(users[:n], drafts, keep=True))
            save(f"{n} users, {'drafts' if drafts else 'plain'}", {"ms": {k: round(v, 3) for k, v in ms.items()}, "saved": round(ms["tier 2048"] - ms[f"tier {K}"], 3), **different})

    def compare_tiers(self, graph: Callable[[int], None], h_norm: Any, logits: Any, rows: int, steps: int, *, write: Callable[[int], Any],
                      before: Graph = lambda: None, between: Callable[[int], None] = lambda i: None) -> Dict[str, Any]:
        """Untraced steps with both tiers from the same states. The states go on from the tier of 2,048."""
        read = lambda t: torch.cat([ttnn.to_torch(d)[0, 0, :rows].float() for d in ttnn.get_device_tensors(t)], dim=-1)
        found = {"steps": steps, "rows": steps * rows, "rows_with_other_hidden_state": 0, "rows_with_other_logits": 0, "rows_with_other_token": 0, "largest_logit_difference": 0.0,
                 "steps_like_the_one_before": 0}
        last = None
        for i in range(steps):
            write(i)
            before()
            got = {}
            for k in (512, 2048):
                graph(k)
                got[k] = (read(h_norm), read(logits))
                if k == 512:
                    between(i)
            (h, lg), (h2, lg2) = got[512], got[2048]
            found["steps_like_the_one_before"] += last is not None and torch.equal(last, h2)  # must stay 0, or nothing was compared
            last = h2
            other = lambda a, b: int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).any(dim=-1).sum())
            found["rows_with_other_hidden_state"] += other(h, h2)
            found["rows_with_other_logits"] += other(lg, lg2)
            found["rows_with_other_token"] += int((lg.argmax(-1) != lg2.argmax(-1)).sum())
            found["largest_logit_difference"] = max(found["largest_logit_difference"], float((lg - lg2).abs().max()))
        return found


def table(context: int, real: Dict[str, Any], parts: Dict[str, Any]) -> str:
    """One table per context: a column for each number of users."""
    columns = [k for k, v in parts.items() if isinstance(v, dict)]
    if not columns:
        return f"{context} tokens: no parts measured"
    cell = lambda v: f"{v:>9.2f}" if isinstance(v, (int, float)) else f"{'-':>9}"
    line = lambda name, get: f"{name:<36}" + "".join(cell(get(k)) + " " * (max(len(k), 9) - 9 + 2) for k in columns)
    out = [f"--- {context} tokens, ms ---", f"{'':<36}" + "".join(f"{k:>{max(len(k), 9)}}  " for k in columns)]
    out += [line(p, lambda k: parts[k]["parts"].get(p)) for p in PARTS]
    out += [line("sum of the parts", lambda k: parts[k]["sum_of_parts"]), line("not attributed", lambda k: parts[k]["rest"]),
            line("the trace", lambda k: parts[k]["ms"]), line("draft head", lambda k: next((v for n, v in parts[k]["other_traces"].items() if n.startswith(("mtp_step", "draft"))), None)),
            line("real step with host", lambda k: real.get(k, {}).get("ms") if isinstance(real.get(k), dict) else None)]
    return "\n".join(out + [f"{k}: {v}" for k, v in parts.items() if not isinstance(v, dict)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=("real", "parts", "short"), default=["real", "parts", "short"])
    ap.add_argument("--contexts", type=int, nargs="+", choices=CONTEXTS, default=list(CONTEXTS))
    ap.add_argument("--runs", type=int, default=8, help="replays of each trace")
    ap.add_argument("--bit-steps", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=13.0, help="after this nothing new is begun")
    ap.add_argument("--max-seq-len", type=int, default=262144)
    ap.add_argument("--stock-cache", default=os.environ.get("NEMOCHONK_STOCK_CACHE", "/home/ttuser/work/scratch/nemochonk_tt_cache"))
    ap.add_argument("--k1-cache", default=os.environ.get("NEMOCHONK_K1_CACHE", "/home/ttuser/work/scratch/nemochonk_k1_cache"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    deadline = time.monotonic() + 60 * args.minutes
    os.environ.update({**SERVE_PREFILL, **SERVE_DECODE})  # the defaults of `ttmx serve`, whatever the container sets
    path = Path(args.out or ROOT / "raw" / "step_profile.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {"load_average": os.getloadavg(), "real": {}, "parts": {}, "short": {}}

    def save(part: str, context: Any, key: str, value: Any) -> None:
        (res[part].setdefault(str(context), {}) if context is not None else res[part])[key] = value
        path.write_text(json.dumps(res, indent=1))
        print(f"[step-profile] {part}{f' {context}' if context is not None else ''}: {key}: {json.dumps(value)}", flush=True)

    model_dir = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    tok = FastTekkenV15(model_dir / "tekken.json")
    files = [ROOT / "STATUS.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "ttmx").rglob("*.py"))]
    corpus: List[int] = []
    for file in files:
        if len(corpus) < max(CONTEXTS) + 9 * 7001:
            corpus += tok.encode_text(file.read_text(encoding="utf-8", errors="replace"))
    adapter: Optional[NemoChonkAdapter] = None
    failed = False
    try:
        adapter = NemoChonkAdapter(model_dir=model_dir, stock_cache=args.stock_cache, k1_cache=args.k1_cache, max_seq_len=args.max_seq_len, max_slots=8)
        p = Profile(adapter, corpus, deadline)
        res["flags"], res["pool_blocks"] = adapter.loaded_runtime_info()["flags"], p.pool
        for context in args.contexts if "real" in args.only else ():
            if p.late():
                save("real", context, "left out", "no time")
                continue
            for key, value in p.real_steps(context).items():
                save("real", context, key, value)
        if "short" in args.only:
            p.short_tier(args.runs, args.bit_steps, lambda key, value: save("short", None, key, value))
        for context in args.contexts if "parts" in args.only else ():
            if p.late():
                save("parts", context, "left out", "no time")
                continue
            p.parts(context, args.runs, lambda key, value, context=context: save("parts", context, key, value))
        for context, parts in res["parts"].items():
            text = table(int(context), res["real"].get(context, {}), parts)
            res.setdefault("tables", {})[context] = text.split("\n")
            print(text, flush=True)
        res["minutes"] = round((time.monotonic() - deadline) / 60 + args.minutes, 1)
        path.write_text(json.dumps(res, indent=1))
    except BaseException:
        failed = True
        raise
    finally:
        if adapter is not None:
            if failed:
                adapter.sess.release_all_traces()
            adapter.close()
    print(f"[step-profile] {res['minutes']} minutes -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
