# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Prefill of two to four short prompts in one chunk, from traces (`TTMX_GROUP_PREFILL`).

Every prompt of 17 to 64 tokens gets a place of 64 rows. The recurrent layers see the prompts as more heads and the attention
sees them as a batch, so nothing passes from one to the other. The matmuls with weights and the experts work on all rows. A
prompt gets the bits it has alone, whoever is next to it, because:
  - ttnn chooses the blocking of a matmul's inner dimension by the number of rows, and sums round differently with another
    one. Here every matmul gets the blocking it has for 64 rows (`_WIDTHS`, found by stage_group_prefill_4chip.py)
  - the ring reduction adds the chips in an order that depends on a tile's place in the tensor. In BF16 that shows, so the
    shared expert is reduced prompt by prompt. FP32 is gathered and summed in one order
  - the host routes the rows of each prompt as if it were alone
With eight places the sum of the experts rounds differently, so four is the most.

As in `traced_prefill`, there is one trace per MoE layer and one for the rest, and nothing may run between them.
"""
from __future__ import annotations

import functools
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import ttnn

from ttmx.blocks.gdp import _l2_normalize_unscaled
from ttmx.blocks.gdp_wy_prefill import gdp_wy_recurrence_pure_device
from ttmx.blocks.moe import PrefillRouterTopk
from ttmx.blocks.ops import PrefillWide, activation, all_reduce_tp, clamped_relu2_tt, exact_rmsnorm, safe_reshape_tile
from ttmx.core.chunk_plan import ONE_ROW_PROMPT_LIMIT
from ttmx.kernels.d3_ops import NemoChonkLogitRow
from ttmx.kernels.gdp_conv_split import run_gdp_conv_silu_split
from ttmx.kernels.grouped_experts import PrefillRouteBuffers, max_group_rows
from ttmx.kernels.kv_block_copy import copy_blocks_of
from ttmx.models.nemochonk.prefill import _dsa_output, embed_tokens, moe_grouped_output, moe_route_inputs, sublayer_input
from ttmx.models.nemochonk.traced_prefill import DraftRows, Trace, host_inputs, read_candidates

ROWS = 64  # of a place
PLACES = (2, 4)
# Tiles of the inner dimension that a 64-row matmul sums at a time, by columns of the result.
_WIDTHS = {64: 1, 128: 1, 256: 1, 1024: 2, 1280: 2, 3072: 2, 4608: 2}


def linear(x: Any, weight: Any, *, program_config: Any = None, **kw: Any) -> Any:
    """`ttnn.linear` for the rows of several places, with the bits of 64 rows alone."""
    rows, columns = int(x.shape[-2]) // 32, int(weight.shape[-1]) // 32
    per_core_M, per_core_N = -(-rows // 10), -(-columns // 11)
    config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=_WIDTHS[int(weight.shape[-1])], out_subblock_h=1,
        out_subblock_w=next(w for w in (4, 3, 2, 1) if per_core_N % w == 0), out_block_h=per_core_M, out_block_w=per_core_N,
        per_core_M=per_core_M, per_core_N=per_core_N, transpose_mcast=False, fused_activation=None, fuse_batch=True)
    return ttnn.linear(x, weight, program_config=config, **kw)


def reduce_by_place(t: Any) -> Any:
    """`all_reduce_tp`, consuming `t`, with the order of additions that every place has alone."""
    C = int(t.shape[-2])
    parts = [ttnn.slice(t, [0, 0, r, 0], [1, 1, r + ROWS, int(t.shape[-1])]) for r in range(0, C, ROWS)]
    t.deallocate(True)
    sums = [all_reduce_tp(part, consume_input=True) for part in parts]
    out = ttnn.concat(sums, dim=2)
    for s in sums:
        s.deallocate(True)
    return out


def group_inputs(prompts: Sequence[Sequence[int]], places: int, idx_head_dim: int) -> Dict[str, torch.Tensor]:
    """The arrays of the prompts, each as if alone, put together as the graph needs them. Places at the end can be empty."""
    empty = {n: torch.zeros_like(t) for n, t in host_inputs([1] * ROWS, ROWS, idx_head_dim).items()}
    for name in ("tokens", "next_tokens"):
        empty[name] = torch.ones_like(empty[name])
    each = [host_inputs(p, ROWS, idx_head_dim) for p in prompts] + [empty] * (places - len(prompts))
    last = torch.zeros((1, 1, 32, places * ROWS), dtype=torch.bfloat16)
    for u, p in enumerate(prompts):
        last[0, 0, [u, places + u], [u * ROWS + len(p) - 1, u * ROWS + len(p) - 2]] = 1.0  # the second for a guess
    heads = lambda name: torch.cat([e[name].expand(1, 6, ROWS, -1) for e in each], dim=1).contiguous()
    rows = lambda name, dim: torch.cat([e[name] for e in each], dim=dim)
    return {"tokens": rows("tokens", 1), "next_tokens": rows("next_tokens", 1), "mask_g": heads("mask_g"), "mask_b": heads("mask_b"),
            "mask_kv": rows("mask_kv", 2), "mask_ik": rows("mask_ik", 2), "last": last,
            **{f"history_sel{u}": e["history_sel"] for u, e in enumerate(each)}}


class _Chunk:
    """The graph for `places` prompts and its buffers."""

    def __init__(self, group: "GroupPrefill", places: int) -> None:
        self.g, self.places, self.C = group, places, places * ROWS
        self.model, self.route = group.model, group.route
        H, C, put = 6 * places, self.C, group.zeros
        fp32, bf16 = ttnn.float32, ttnn.bfloat16
        self.S = {mi: put((1, H, 128, 64), fp32) for mi in group.gdp_ids}
        self.conv = {mi: [put((1, 6, 96, 32), fp32) for _ in range(places)] for mi in group.gdp_ids}
        self.zero_S = put((1, H, 128, 64), fp32)
        self.kv = {mi: [put((1, 1, C, w), bf16) for w in (256, 256, group.idx_head_dim)] for mi in group.dsa_ids}
        self.out = {"ids": put((1, 1, C, self.route.candidates), ttnn.uint16), "logits": put((1, 1, C, self.route.candidates), fp32),
                    "router": put((1, 1, C, self.route.num_experts), fp32), "h_norm": put((1, 1, C, 3072), bf16),
                    "draft_k": put((1, 1, C, group.mtp.head_dim), bf16), "draft_v": put((1, 1, C, group.mtp.head_dim), bf16)}
        self.x = {name: group.put(torch.zeros_like(t)) for name, t in group_inputs([], places, group.idx_head_dim).items()}
        self.per_head = {mi: [ttnn.repeat(t, (1, places, 1, 1)) for t in (layer.dt_bias, layer.neg_exp_A, layer.o_norm_w)]
                         for mi, layer in ((mi, self.model.mixers[mi]) for mi in group.gdp_ids)}

    def _recurrent(self, mi: int, x: Any) -> Any:
        """`forward_k2_k3_inplace` with the prompts as more heads."""
        layer, U, C = self.model.mixers[mi], self.places, self.C
        H, cfg = layer.H * U, layer.cfgs["hifi4_fp32"]
        dt_bias, neg_exp_A, o_norm_w = self.per_head[mi]
        qkvg = linear(x, layer.wqkvg, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
        db = linear(x, layer.w_db, dtype=ttnn.float32, compute_kernel_config=cfg)
        split: List[List[Any]] = [[], [], []]
        for u in range(U):  # the convolution must not look at the prompt before
            part = ttnn.slice(qkvg, [0, 0, u * ROWS, 0], [1, 1, (u + 1) * ROWS, 4608])
            out = [ttnn.empty((1, layer.H, ROWS * n, w), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.g.md)
                   for n, w in ((1, layer.Dk), (layer.Nh, layer.Dk), (layer.Nh, layer.Dv))]
            run_gdp_conv_silu_split(part, layer._zero_prev_tile, layer._conv_w_4tile, *out, M=ROWS)
            window = ttnn.slice(part, [0, 0, 0, 0], [1, 1, ROWS, 4224])
            tail = ttnn.matmul(self.x[f"history_sel{u}"], window, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
            tail_all = ttnn.concat([tail, layer._zero_gate32], dim=3)
            tail_f = ttnn.typecast(tail_all, ttnn.float32)
            layer.get_k2_conv(32, save_snaps=False).run(tail_f, layer.conv_w_k2, self.conv[mi][u], *layer._conv32_dummy, None)
            for t in (part, window, tail, tail_all, tail_f):
                t.deallocate(False)
            for ts, t in zip(split, out):
                ts.append(t)
        q, k, v = (ttnn.concat(ts, dim=1) for ts in split)
        for t in (t for ts in split for t in ts):
            t.deallocate(True)

        gate = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, C, 4608])
        qkvg.deallocate(False)
        by_prompt = ttnn.reshape(gate, (U, 1, ROWS, 384))
        gate_heads = ttnn.experimental.nlp_create_qkv_heads(by_prompt, num_heads=layer.H, num_kv_heads=0, transpose_k_heads=False)[0]
        gate_f = ttnn.typecast(ttnn.reshape(gate_heads, (1, H, ROWS, layer.Dv)), ttnn.float32)
        gate.deallocate(True); gate_heads.deallocate(True)
        q_n, q_factor = _l2_normalize_unscaled(q, 1e-6, layer.q_scale, cfg)
        k_n, k_factor = _l2_normalize_unscaled(k, 1e-6, 1.0, cfg)
        q.deallocate(True); k.deallocate(True)

        def scalars(first: int, width: int) -> Any:
            """Columns of `db` as [1, H, 64, width]."""
            part = ttnn.slice(db, [0, 0, 0, first], [1, 1, C, first + layer.H * width])
            if width > 1:
                raw, part = part, ttnn.sigmoid(part)
                raw.deallocate(False)
            t = safe_reshape_tile(part, (U, ROWS, layer.H, width)); part.deallocate(False)
            out = ttnn.transpose(t, 1, 2); t.deallocate(False)
            return safe_reshape_tile(out, (1, H, ROWS, width))

        decay, beta = scalars(0, 1), scalars(32, layer.Nh)
        db.deallocate(False)
        soft = ttnn.add(decay, dt_bias, activations=activation(ttnn.UnaryOpType.SOFTPLUS, 1.0, 20.0)); decay.deallocate(False)
        g_all = ttnn.mul(neg_exp_A, soft); soft.deallocate(False)
        g = ttnn.mul(g_all, self.x["mask_g"]); g_all.deallocate(True)
        b = ttnn.mul(beta, self.x["mask_b"]); beta.deallocate(True)
        o = gdp_wy_recurrence_pure_device(
            q_n, k_n, v, g, b, self.S[mi], layer.cfgs["hifi2_fp32"], H_local=H, Dk=layer.Dk, Dv=layer.Dv, B=32, Nh=layer.Nh,
            rep_mapper=self.g.rep, unscaled_qk=(q_factor, k_factor))
        for t in (v, q_n, k_n, g, b):
            t.deallocate(False)
        gated = ttnn.mul(o, gate_f, input_tensor_b_activations=activation(ttnn.UnaryOpType.SILU))
        gate_f.deallocate(False); o.deallocate(True)
        unit = ttnn.rms_norm(gated, epsilon=layer.norm_eps, compute_kernel_config=cfg); gated.deallocate(False)
        normed = ttnn.mul(unit, o_norm_w, dtype=ttnn.bfloat16); unit.deallocate(True)
        flat = ttnn.experimental.nlp_concat_heads(ttnn.reshape(normed, (U, layer.H, ROWS, layer.Dv)))
        normed.deallocate(False)
        y = linear(ttnn.reshape(flat, (1, 1, C, layer.H * layer.Dv)), layer.wo, dtype=ttnn.float32, compute_kernel_config=cfg)
        flat.deallocate(False)
        return all_reduce_tp(y, consume_input=True)

    def _attention(self, mi: int, x: Any) -> Any:
        """`_dsa_chunk_prefill` with the prompts as a batch."""
        layer, U, C = self.model.mixers[mi], self.places, self.C
        cfg = layer.cfgs["hifi2_fp32"]
        q = linear(x, layer.wq, dtype=ttnn.float32, compute_kernel_config=cfg)
        k_all = linear(x, layer.wk, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
        v_all = linear(x, layer.wv, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
        ik_f = layer.compute_indexer_k(x, linear)
        ik_all = ttnn.typecast(ik_f, ttnn.bfloat16); ik_f.deallocate(True)
        k, v, ik = ttnn.mul(k_all, self.x["mask_kv"]), ttnn.mul(v_all, self.x["mask_kv"]), ttnn.mul(ik_all, self.x["mask_ik"])
        for t in (k_all, v_all, ik_all):
            t.deallocate(True)
        for t, to in zip((k, v, ik), self.kv[mi]):
            ttnn.copy(t, to)
        ik.deallocate(True)
        q_r = safe_reshape_tile(q, (U, ROWS, 4, 256)); q.deallocate(False)
        q_f = ttnn.permute(q_r, (0, 2, 1, 3)); q_r.deallocate(True)
        q4 = ttnn.typecast(q_f, ttnn.bfloat16); q_f.deallocate(True)
        batch = lambda t: ttnn.reshape(t, (U, 1, ROWS, 256))
        o4 = ttnn.transformer.scaled_dot_product_attention(
            q4, batch(k), batch(v), is_causal=True, scale=layer.scale,
            program_config=ttnn.SDPAProgramConfig(compute_with_storage_grid_size=self.g.md.compute_with_storage_grid_size(),
                                                  q_chunk_size=ROWS, k_chunk_size=128, exp_approx_mode=False),
            compute_kernel_config=ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True))
        for t in (q4, k, v):
            t.deallocate(True)
        o_p = ttnn.permute(o4, (0, 2, 1, 3)); o4.deallocate(True)
        o = safe_reshape_tile(o_p, (1, 1, C, 1024)); o_p.deallocate(False)
        return _dsa_output(layer, o, ROWS, cfg, linear)

    def _shared_expert(self, ffn: Any, x: Any) -> Any:
        """`moe_shared_expert` reduced place by place."""
        cfg = ffn.cfgs["hifi2_fp32"]
        h = linear(x, ffn.sh_w1, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
        a = clamped_relu2_tt(h, clamp_scale=ffn.clamp_scale, out_dtype=ttnn.bfloat16); h.deallocate(True)
        p = linear(a, ffn.sh_w2, dtype=ttnn.bfloat16, compute_kernel_config=cfg); a.deallocate(True)
        return p if getattr(ffn, "rep_shared_bfp8", False) else reduce_by_place(p)

    def graph(self) -> Iterator[None]:
        """All device ops. Yields twice for each MoE layer, as `TracedPrefill._graph` does."""
        m, x, C, out = self.model, self.x, self.C, self.out
        for mi in self.g.gdp_ids:
            ttnn.copy(self.zero_S, self.S[mi])
            for t in self.conv[mi]:
                ttnn.copy(self.g.zero_conv, t)
        G = max_group_rows(C, self.route.topk, self.route.num_experts)
        wide = PrefillWide(self.g.md, C)
        streams = wide.start(embed_tokens(m, x["tokens"], C))
        for blk in m.blocks:
            mi, fi = blk.mixer_idx, blk.ffn_idx
            attn_in = sublayer_input(m, wide, streams, C, m.attn_read_facs[mi], m.attn_norm_w[mi])
            shortcut_in = sublayer_input(m, wide, streams, C, m.sc_read_facs[fi], m.sc_norm_w[fi]) if blk.ffn_type == "E" else None
            mixed = (self._recurrent if blk.mixer_type == "M" else self._attention)(mi, attn_in)
            attn_in.deallocate(True)
            streams = wide.write(streams, mixed, *m.attn_write_facs[mi])
            mixed.deallocate(True)
            if fi is None:
                continue
            ffn, ffn_in = m.ffns[fi], sublayer_input(m, wide, streams, C, m.ffn_read_facs[fi], m.ffn_norm_w[fi])
            if blk.ffn_type == "E":
                router, z = moe_route_inputs(ffn, shortcut_in, C, linear)
                shortcut_in.deallocate(True)
                ids, logits = self.g.topk[ffn.idx].launch_candidates(router)
                for name, t in (("ids", ids), ("logits", logits), ("router", router)):
                    ttnn.copy(t, out[name])
                    t.deallocate(True)
                yield
                shared = self._shared_expert(ffn, ffn_in)
                yield
                y = moe_grouped_output(ffn, z, self.route.device_buffers(C), G, shared, C, linear=linear)
            else:
                y = ffn.forward(ffn_in, linear=linear)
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
        last = ttnn.matmul(x["last"], h_norm, dtype=ttnn.bfloat16, compute_kernel_config=cfg)  # rows u and places + u: see `group_inputs`
        h_norm.deallocate(True)
        ttnn.copy(last, self.g.last_h)
        logits = ttnn.linear(last, m.lm_head_w, dtype=ttnn.float32, program_config=m.pc_lm_head, compute_kernel_config=cfg)
        last.deallocate(True)
        for row in range(2 * self.places):
            self.g.logit_row.run(logits, row, self.g.logits[row])
        logits.deallocate(True)

    def draft_graph(self) -> None:
        """The draft head's keys and values of all prompts."""
        for name, t in zip(("draft_k", "draft_v"), self.g.mtp.rows_of(self.x["next_tokens"], self.out["h_norm"], linear)):
            ttnn.copy(t, self.out[name])
            t.deallocate(True)

    def deallocate(self) -> None:
        for t in (*self.S.values(), self.zero_S, *self.out.values(), *self.x.values(),
                  *(t for group in (self.conv, self.kv, self.per_head) for ts in group.values() for t in ts)):
            t.deallocate(True)


class GroupPrefill:
    ARENA_BYTES = 128 * 1024 * 1024  # room for the DRAM scratch of the traces, per chip

    def __init__(self, runner: Any, places: Sequence[int] = PLACES) -> None:
        """`runner`: the lone runner, for the model and the KV pools. Its states are not touched."""
        self.runner, self.model, self.mtp, self.sess = runner, runner.model, runner.mtp, runner.sess
        self.md, self.rep = self.model.md, runner.rep
        self.live = False  # whether the traces are captured
        self.places = tuple(places)
        self.gdp_ids, self.dsa_ids = runner.gdp_ids, runner.dsa_ids
        self.idx_head_dim = self.model.mixers[self.dsa_ids[0]].idx_head_dim
        self.moe_layers = [self.model.ffns[blk.ffn_idx] for blk in self.model.blocks if blk.ffn_type == "E"]
        first = self.moe_layers[0]
        self.route = PrefillRouteBuffers(self.md, first.num_experts, first.topk, chunk_sizes=[p * ROWS for p in self.places])
        self.topk = {m.idx: PrefillRouterTopk(self.md, m.router_biases, m.topk, m.routed_scale, self.route) for m in self.moe_layers}
        self.logit_row = NemoChonkLogitRow()
        self.logits = [self.put(torch.zeros(self.logit_row.shape), ttnn.ROW_MAJOR_LAYOUT) for _ in range(2 * max(self.places))]
        self.last_h = self.zeros((1, 1, 32, 3072), ttnn.bfloat16)
        self.zero_conv = self.zeros((1, 6, 96, 32), ttnn.float32)
        self.chunks = {p: _Chunk(self, p) for p in self.places}

    def _format(self, t: torch.Tensor, layout: Any = None) -> Dict[str, Any]:
        dtype = {torch.float32: ttnn.float32, torch.bfloat16: ttnn.bfloat16, torch.int32: ttnn.uint32}[t.dtype]
        return dict(dtype=dtype, layout=layout or (ttnn.ROW_MAJOR_LAYOUT if t.dtype == torch.int32 else ttnn.TILE_LAYOUT), mesh_mapper=self.rep)

    def put(self, t: torch.Tensor, layout: Any = None) -> Any:
        return ttnn.from_torch(t, device=self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG, **self._format(t, layout))

    def zeros(self, shape: Sequence[int], dtype: Any) -> Any:
        kind = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16}.get(dtype, torch.int32)
        return ttnn.from_torch(torch.zeros(tuple(shape), dtype=kind), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.md,
                               mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    @staticmethod
    def serves(tokens: int) -> bool:
        return ONE_ROW_PROMPT_LIMIT <= tokens <= ROWS

    # --- start-up ---

    def _names(self, places: int) -> List[str]:
        return [f"group{places}_{i:02d}" for i in range(2 * len(self.moe_layers) + 1)]

    def run_graphs(self, load_slot: Callable[[int, Dict[int, Tuple[Any, Any]], int], None]) -> None:
        """Run everything untraced once, so that a capture compiles nothing. Dirties slot 0 and the first blocks."""
        for places, chunk in self.chunks.items():
            prompts = [[1] * (ROWS - 1)] * places
            self._write(chunk, prompts)
            graph = chunk.graph()
            for layer in self.moe_layers:
                next(graph)
                candidates = read_candidates(self.md, chunk.out)
                next(graph)
                self._route(chunk, layer, prompts, candidates)
            for _ in graph:
                raise RuntimeError("the group graph has more parts than MoE layers")
            chunk.draft_graph()
            for used in range(1, places + 1):  # the number of tensors of a launch may be part of its program
                for drafts in range(used + 1):
                    rows = [(self.mtp.k_cache_paged, self.mtp.v_cache_paged, [1 + u]) if u < drafts else None for u in range(used)]
                    self._copy_kv(chunk, [[1 + u] for u in range(used)], rows)
            load_slot(0, self.states(places, 0), 0)

    def traces(self) -> List[Trace]:
        """(name, graph) of all traces. They must be captured in this order, with nothing in between that allocates."""
        found: List[Trace] = []
        for places, chunk in self.chunks.items():
            parts: List[Iterator[None]] = []

            def part(chunk: _Chunk, parts: List[Iterator[None]], last: bool) -> None:
                if not parts:
                    parts.append(chunk.graph())
                if (next(parts[0], self) is self) != last:
                    raise RuntimeError("the group graph has another number of parts than MoE layers")

            names = self._names(places)
            found += [(name, functools.partial(part, chunk, parts, name == names[-1])) for name in names]
            found.append((f"group{places}_drafts", chunk.draft_graph))
        return found

    # --- a group ---

    def _write(self, chunk: _Chunk, prompts: Sequence[Sequence[int]]) -> None:
        for name, t in group_inputs(prompts, chunk.places, self.idx_head_dim).items():
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, **self._format(t)), chunk.x[name])

    def _route(self, chunk: _Chunk, layer: Any, prompts: Sequence[Sequence[int]],
               candidates: Callable[[], Tuple[torch.Tensor, torch.Tensor]]) -> None:
        where = torch.cat([torch.arange(u * ROWS, u * ROWS + len(p)) for u, p in enumerate(prompts)])
        ids, logits = candidates()
        ids = ids.contiguous().view(torch.int16)[where].view(torch.uint16)  # torch cannot index UINT16
        self.topk[layer.idx].build(ids, logits[where], chunk.out["router"], where)
        self.route.upload(chunk.C)

    def _copy_kv(self, chunk: _Chunk, tables: Sequence[Sequence[int]], drafts: Sequence[Optional[DraftRows]]) -> None:
        """A prompt has at most 64 tokens, so its rows are one block."""
        pools = lambda st: (st.k_cache_paged, st.v_cache_paged, st.idx_k_cache_paged)
        to = [(u, int(table[0])) for u, table in enumerate(tables)]
        copies = [(src, dst, to) for mi in self.dsa_ids for src, dst in zip(chunk.kv[mi], pools(self.runner.states[mi]))]
        for u, rows in enumerate(drafts):
            if rows is not None:
                k_pool, v_pool, table = rows
                copies += [(chunk.out["draft_k"], k_pool, [(u, int(table[0]))]), (chunk.out["draft_v"], v_pool, [(u, int(table[0]))])]
        copy_blocks_of(copies)

    def prefill(self, prompts: Sequence[Sequence[int]], tables: Sequence[Sequence[int]], drafts: Sequence[Optional[DraftRows]],
                logit_rows: Sequence[int]) -> List[torch.Tensor]:
        """Prefill whole prompts together; returns for each what `TracedPrefill.prefill` returns.

        The KV rows go to the blocks of `tables`, and for prompts with `drafts` those of the draft head to the pools given
        there. `states` has the recurrent states and `read_last_h` the last hidden states, until the next group.
        """
        if not self.live or not all(self.serves(len(p)) for p in prompts) or not 1 <= len(prompts) <= max(self.places):
            raise ValueError(f"no traces for prompts of {[len(p) for p in prompts]} tokens together")
        chunk = self.chunks[next(p for p in self.places if len(prompts) <= p)]
        self._write(chunk, prompts)
        *routed, last = self._names(chunk.places)
        for name, shared, layer in zip(routed[::2], routed[1::2], self.moe_layers, strict=True):
            self.sess.execute_trace(name, blocking=False)
            candidates = read_candidates(self.md, chunk.out)
            self.sess.execute_trace(shared, blocking=False)
            self._route(chunk, layer, prompts, candidates)
        self.sess.execute_trace(last, blocking=False)
        if any(rows is not None for rows in drafts):
            self.sess.execute_trace(f"group{chunk.places}_drafts", blocking=False)
        self._copy_kv(chunk, tables, drafts)
        read = lambda row: torch.cat([ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(self.logits[row])]).float()
        return [read(u) if n == 1 else torch.stack([read(u), read(chunk.places + u)]) for u, n in enumerate(logit_rows)]

    def states(self, prompts: int, place: int) -> Dict[int, Tuple[Any, Any]]:
        """By layer (S of all places, conv history of `place`) of the last group, which had that many prompts."""
        chunk = self.chunks[next(p for p in self.places if prompts <= p)]
        return {mi: (chunk.S[mi], chunk.conv[mi][place]) for mi in self.gdp_ids}

    def read_last_h(self) -> torch.Tensor:
        """The last hidden states [places, 3072] BF16."""
        return ttnn.to_torch(ttnn.get_device_tensors(self.last_h)[0])[0, 0].to(torch.bfloat16)

    def deallocate(self) -> None:
        for topk in self.topk.values():
            topk.deallocate()
        self.route.deallocate()
        for chunk in self.chunks.values():
            chunk.deallocate()
        for t in (*self.logits, self.last_h, self.zero_conv):
            t.deallocate(True)
