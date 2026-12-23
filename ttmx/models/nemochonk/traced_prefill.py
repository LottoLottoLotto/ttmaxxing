# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Prefill of short prompts from traces (`TTMX_TRACED_PREFILL`): whole prompts of 17 to 128 tokens, from an empty slot.

The device ops are those of `prefill_chunked`. The host has work after every MoE router, and meanwhile the device runs the
shared expert. So a prompt is two traces per MoE layer and one for the rest: 57 for each prepared size. One set of traces serves every length of a size, because nothing in
them depends on the length:
  - tokens and the masks of padded rows come from fixed buffers, and the masks are applied also when nothing is padded
  - the experts get buffers for the largest number of groups; the kernels read the real one from the metadata
  - keys and values go to two blocks of its own. One launch then copies them to the user's blocks

The recurrent states are written straight into those of the lone runner, which no request uses while another prompt is in
prefill. The scratch of the traces lies in the trace arena. Nothing else may run between the traces of a prompt.
"""
from __future__ import annotations

import dataclasses
import functools
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import ttnn

from ttmx.blocks.moe import PrefillRouterTopk
from ttmx.blocks.ops import PrefillWide, exact_rmsnorm
from ttmx.core.chunk_plan import ONE_ROW_PROMPT_LIMIT
from ttmx.kernels.d3_ops import NemoChonkLogitRow
from ttmx.kernels.grouped_experts import PrefillRouteBuffers, max_group_rows
from ttmx.kernels.kv_block_copy import BLOCK_ROWS, copy_blocks_of
from ttmx.models.nemochonk.prefill import (
    _dsa_chunk_prefill,
    embed_tokens,
    moe_grouped_output,
    moe_route_inputs,
    moe_shared_expert,
    sublayer_input,
)

SIZES = (64, 128)
Trace = Tuple[str, Callable[[], None]]
DraftRows = Tuple[Any, Any, Sequence[int]]  # the draft head's pools of keys and values, and the prompt's blocks in them


def host_inputs(tokens: Sequence[int], C: int, idx_head_dim: int) -> Dict[str, torch.Tensor]:
    """The arrays of a prompt padded to C rows."""
    n = len(tokens)
    valid = (torch.arange(C) < n).float().view(1, 1, C, 1)
    last_rows = torch.zeros((1, 1, 32, C), dtype=torch.bfloat16)  # the conv history: the last three rows, in rows 29-31
    last_rows[0, 0, [29, 30, 31], [n - 3, n - 2, n - 1]] = 1.0
    last_row = torch.zeros((1, 1, 32, C), dtype=torch.bfloat16)
    last_row[0, 0, [0, 1], [n - 1, n - 2]] = 1.0  # the second for a prompt whose last token is a guess
    pad = lambda ids: torch.tensor([[*ids, *[1] * (C - len(ids))]], dtype=torch.int32)
    return {
        "tokens": pad(tokens), "next_tokens": pad(tokens[1:]), "mask_g": valid, "mask_b": valid.expand(1, 1, C, 3).contiguous(),
        "mask_kv": valid.to(torch.bfloat16), "mask_ik": valid.expand(1, 1, C, idx_head_dim).contiguous().to(torch.bfloat16),
        "history_sel": last_rows, "last_row": last_row,
    }


def read_candidates(md: Any, out: Dict[str, Any]) -> Callable[[], Tuple[torch.Tensor, torch.Tensor]]:
    """Start reading the candidates of a MoE layer. The call that is returned waits for (ids, logits) [rows, candidates],
    but not for what the device does after the read."""
    hosts = [ttnn.get_device_tensors(out[name])[0].cpu(blocking=False) for name in ("ids", "logits")]
    done = ttnn.record_event(md)

    def wait() -> Tuple[torch.Tensor, torch.Tensor]:
        ttnn.event_synchronize(done)
        ids, logits = (ttnn.to_torch(t)[0, 0] for t in hosts)
        return ids, logits

    return wait


class TracedPrefill:
    ARENA_BYTES = 128 * 1024 * 1024  # room for the DRAM scratch of the traces, per chip (100 MiB on the mock device)

    def __init__(self, runner: Any) -> None:
        """`runner`: the lone runner, whose recurrent states and KV caches are the targets."""
        self.runner, self.model, self.mtp, self.sess = runner, runner.model, runner.mtp, runner.sess
        self.md, self.rep = self.model.md, runner.rep
        self.live = False  # whether the traces are captured
        self.moe_layers = [self.model.ffns[blk.ffn_idx] for blk in self.model.blocks if blk.ffn_type == "E"]
        first = self.moe_layers[0]
        self.route = PrefillRouteBuffers(self.md, first.num_experts, first.topk, chunk_sizes=SIZES)
        self.topk = {m.idx: PrefillRouterTopk(self.md, m.router_biases, m.topk, m.routed_scale, self.route) for m in self.moe_layers}
        dsa = [self.model.mixers[mi] for mi in runner.dsa_ids]
        self.idx_head_dim = dsa[0].idx_head_dim
        # own state objects: the graph leaves nothing in those of the runner but the contents of S and conv_packed
        self.states: Dict[int, Any] = {mi: dataclasses.replace(runner.states[mi], conv_tail3_rm=None, pos=0) for mi in runner.gdp_ids}
        self.states.update({mi: self.model.mixers[mi].init_state(max_seq_len=max(SIZES)) for mi in runner.dsa_ids})
        self.inputs = {C: {name: self._zeros_like(t) for name, t in host_inputs([1] * C, C, self.idx_head_dim).items()} for C in SIZES}
        row = NemoChonkLogitRow()
        self._logit_row = row
        self.logits = [self._zeros_like(torch.zeros(row.shape), ttnn.ROW_MAJOR_LAYOUT) for _ in range(2)]  # last row, row before
        self.last_h = self._zeros_like(torch.zeros((1, 1, 32, 3072), dtype=torch.bfloat16))
        candidates = self.route.candidates
        self.out = {C: {
            "ids": self._zeros((1, 1, C, candidates), ttnn.uint16), "logits": self._zeros((1, 1, C, candidates), ttnn.float32),
            "router": self._zeros((1, 1, C, first.num_experts), ttnn.float32), "h_norm": self._zeros((1, 1, C, 3072), ttnn.bfloat16),
            "draft_k": self._zeros((1, 1, C, self.mtp.head_dim), ttnn.bfloat16),
            "draft_v": self._zeros((1, 1, C, self.mtp.head_dim), ttnn.bfloat16),
        } for C in SIZES}

    def _zeros(self, shape, dtype) -> Any:
        kind = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16}.get(dtype, torch.int32)
        return ttnn.from_torch(torch.zeros(shape, dtype=kind), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.md,
                               mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _zeros_like(self, t: torch.Tensor, layout=None) -> Any:
        return ttnn.from_torch(torch.zeros_like(t), device=self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG, **self._format(t, layout))

    def _format(self, t: torch.Tensor, layout=None) -> Dict[str, Any]:
        dtype = {torch.float32: ttnn.float32, torch.bfloat16: ttnn.bfloat16, torch.int32: ttnn.uint32}[t.dtype]
        return dict(dtype=dtype, layout=layout or (ttnn.ROW_MAJOR_LAYOUT if t.dtype == torch.int32 else ttnn.TILE_LAYOUT),
                    mesh_mapper=self.rep)

    @staticmethod
    def serves(tokens: int) -> bool:
        return ONE_ROW_PROMPT_LIMIT <= tokens <= SIZES[-1]

    # --- the graph ---

    def _graph(self, C: int) -> Iterator[None]:
        """The device ops for C rows. Yields twice for each of the `moe_layers`: when the candidates are in `out[C]`, and,
        after the shared expert, where the host must have routed the tokens. So it routes while the shared expert runs."""
        m, x, out = self.model, self.inputs[C], self.out[C]
        for mi in self.runner.gdp_ids:
            st = self.states[mi]
            ttnn.copy(self.runner._z0_S_dev, st.S)
            ttnn.copy(self.runner._z0_cp_dev, st.conv_packed)
        # Any length that is neither full nor a multiple of 32 takes the general path, which is right for all of them.
        masked = dict(valid_len=C - 1)
        gdp_masks = {name: x[name] for name in ("mask_g", "mask_b", "history_sel")}
        G = max_group_rows(C, self.route.topk, self.route.num_experts)

        wide = PrefillWide(self.md, C)
        streams = wide.start(embed_tokens(m, x["tokens"], C))
        for blk in m.blocks:
            mi, fi = blk.mixer_idx, blk.ffn_idx
            st, mixer = self.states[mi], m.mixers[mi]
            attn_in = sublayer_input(m, wide, streams, C, m.attn_read_facs[mi], m.attn_norm_w[mi])
            shortcut_in = sublayer_input(m, wide, streams, C, m.sc_read_facs[fi], m.sc_norm_w[fi]) if blk.ffn_type == "E" else None
            if blk.mixer_type == "M":
                mixed = mixer.forward_k2_k3_inplace(attn_in, st, C, {}, valid_masks=gdp_masks, **masked)
                st.conv_tail3_rm.deallocate(True)
                st.conv_tail3_rm, st.pos = None, 0
            else:
                mixed = _dsa_chunk_prefill(mixer, attn_in, st, C, self.rep, write_paged_kv=False, dsa_valid_mask_bf16=x["mask_kv"],
                                           dsa_valid_mask_ik_bf16=x["mask_ik"], sparse=None, **masked)
                st.cur_len = 0
            attn_in.deallocate(True)
            streams = wide.write(streams, mixed, *m.attn_write_facs[mi])
            mixed.deallocate(True)
            if fi is None:
                continue
            ffn, ffn_in = m.ffns[fi], sublayer_input(m, wide, streams, C, m.ffn_read_facs[fi], m.ffn_norm_w[fi])
            if blk.ffn_type == "E":
                router, z = moe_route_inputs(ffn, shortcut_in, C)
                shortcut_in.deallocate(True)
                ids, logits = self.topk[ffn.idx].launch_candidates(router)
                for name, t in (("ids", ids), ("logits", logits), ("router", router)):
                    ttnn.copy(t, out[name])
                    t.deallocate(True)
                yield
                shared = moe_shared_expert(ffn, ffn_in, C)
                yield
                y = moe_grouped_output(ffn, z, self.route.device_buffers(C), G, shared, C)
            else:
                y = ffn.forward(ffn_in)
            ffn_in.deallocate(True)
            streams = wide.write(streams, y, *m.ffn_write_facs[fi])
            y.deallocate(True)

        h_read = wide.full_rows(wide.read(streams, m.readout_facs))
        for s in streams:
            s.deallocate(True)
        h_norm = exact_rmsnorm(h_read, m.final_norm_w, m.norm_eps, out_dtype=ttnn.bfloat16)
        h_read.deallocate(True)
        ttnn.copy(h_norm, out["h_norm"])
        cfg = m.cfgs["hifi4_fp32"]
        last = ttnn.matmul(x["last_row"], h_norm, dtype=ttnn.bfloat16, compute_kernel_config=cfg)  # zeros below row 1
        h_norm.deallocate(True)
        ttnn.copy(last, self.last_h)
        logits = ttnn.linear(last, m.lm_head_w, dtype=ttnn.float32, program_config=m.pc_lm_head, compute_kernel_config=cfg)
        last.deallocate(True)
        for row, to in enumerate(self.logits):
            self._logit_row.run(logits, row, to)
        logits.deallocate(True)

    def _draft_graph(self, C: int) -> None:
        """The draft head's keys and values of the prompt, for requests that use it."""
        for name, t in zip(("draft_k", "draft_v"), self.mtp.rows_of(self.inputs[C]["next_tokens"], self.out[C]["h_norm"])):
            ttnn.copy(t, self.out[C][name])
            t.deallocate(True)

    # --- start-up ---

    def _names(self, C: int) -> List[str]:
        return [f"prefill_c{C}_{i:02d}" for i in range(2 * len(self.moe_layers) + 1)]

    def run_graphs(self) -> None:
        """Run everything untraced once, so that a capture compiles nothing. Dirties the lone runner's states."""
        for C in SIZES:
            tokens = [1] * (C - 1)
            self._write(C, tokens)
            graph = self._graph(C)
            for layer in self.moe_layers:
                next(graph)
                candidates = read_candidates(self.md, self.out[C])
                next(graph)
                self._route(layer, C, len(tokens), candidates)
            for _ in graph:
                raise RuntimeError("the prefill graph has more parts than MoE layers")
            self._draft_graph(C)
            blocks = range(1, 1 + C // BLOCK_ROWS)
            for drafts in (None, (self.mtp.k_cache_paged, self.mtp.v_cache_paged, blocks)):
                self._copy_kv(C, len(tokens), blocks, drafts)

    def traces(self) -> List[Trace]:
        """(name, graph) of all traces. They must be captured in this order, with nothing in between that allocates."""
        found: List[Trace] = []
        for C in SIZES:
            parts: List[Iterator[None]] = []

            def part(C: int, parts: List[Iterator[None]], last: bool) -> None:
                if not parts:
                    parts.append(self._graph(C))
                ended = next(parts[0], self) is self
                if ended != last:
                    raise RuntimeError(f"the prefill graph of {C} rows has another number of parts than MoE layers")

            names = self._names(C)
            found += [(name, functools.partial(part, C, parts, name == names[-1])) for name in names]
            found.append((f"prefill_c{C}_drafts", functools.partial(self._draft_graph, C)))
        return found

    # --- a prompt ---

    def _write(self, C: int, tokens: Sequence[int]) -> None:
        for name, t in host_inputs(tokens, C, self.idx_head_dim).items():
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, **self._format(t)), self.inputs[C][name])

    def _route(self, layer: Any, C: int, tokens: int, candidates: Callable[[], Tuple[torch.Tensor, torch.Tensor]]) -> None:
        """Wait for a layer's candidates, choose the experts and give the next trace their metadata."""
        ids, logits = candidates()
        self.topk[layer.idx].build(ids[:tokens], logits[:tokens], self.out[C]["router"])
        self.route.upload(C)

    def _copy_kv(self, C: int, tokens: int, blocks: Sequence[int], drafts: Optional[DraftRows]) -> None:
        caches = lambda st: (st.k_cache_paged, st.v_cache_paged, st.idx_k_cache_paged)
        pairs = lambda to: [(i, int(to[i])) for i in range(-(-tokens // BLOCK_ROWS))]
        copies = [(src, dst, pairs(blocks)) for mi in self.runner.dsa_ids
                  for src, dst in zip(caches(self.states[mi]), caches(self.runner.states[mi]))]
        if drafts is not None:
            *pools, draft_blocks = drafts
            copies += [(self.out[C][name], pool, pairs(draft_blocks)) for name, pool in zip(("draft_k", "draft_v"), pools)]
        copy_blocks_of(copies)

    def prefill(self, tokens: Sequence[int], blocks: Sequence[int], drafts: Optional[DraftRows] = None, logit_rows: int = 1) -> torch.Tensor:
        """Prefill a whole prompt; returns the logits [V] of its last token, or [2, V] with those of the token before.

        Its KV rows go to `blocks` of the KV pool, and with `drafts` those of the draft head to the blocks given there.
        The recurrent states are left in the lone runner. `read_last_h` gives the last hidden state.
        """
        n = len(tokens)
        if not self.live or not self.serves(n):
            raise ValueError(f"no traces for a prompt of {n} tokens")
        C = next(size for size in SIZES if n <= size)
        self._write(C, tokens)
        *routed, last = self._names(C)
        for name, shared, layer in zip(routed[::2], routed[1::2], self.moe_layers, strict=True):
            self.sess.execute_trace(name, blocking=False)
            candidates = read_candidates(self.md, self.out[C])
            self.sess.execute_trace(shared, blocking=False)
            self._route(layer, C, n, candidates)
        self.sess.execute_trace(last, blocking=False)
        if drafts is not None:
            self.sess.execute_trace(f"prefill_c{C}_drafts", blocking=False)
        self._copy_kv(C, n, blocks, drafts)
        rows = [torch.cat([ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(row)]).float() for row in self.logits[:logit_rows]]
        return rows[0] if logit_rows == 1 else torch.stack(rows)

    def read_last_h(self) -> torch.Tensor:
        """The last token's hidden state [1, 1, 1, 3072] BF16."""
        return ttnn.to_torch(ttnn.get_device_tensors(self.last_h)[0])[0, 0, :1].to(torch.bfloat16).reshape(1, 1, 1, 3072).contiguous()

    def deallocate(self) -> None:
        for topk in self.topk.values():
            topk.deallocate()
        self.route.deallocate()
        for mi in self.runner.dsa_ids:
            self.states[mi].deallocate()
        for group in (*self.inputs.values(), *self.out.values()):
            for t in group.values():
                t.deallocate(True)
        for t in (*self.logits, self.last_h):
            t.deallocate(True)
