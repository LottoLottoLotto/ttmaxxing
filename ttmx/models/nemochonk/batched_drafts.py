# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""One drafted token per user and step in batched decode (`TTMX_BATCHED_MTP`).

A cycle for B users is a draft step and a verify step. The draft head proposes the token after each user's current one.
The verify step is the plain decode graph with 2 B rows: rows 0..B-1 hold the current tokens, rows B..2B-1 the drafts at
the next position. Row b gives the token plain decode would give. If that is the draft, row B + b has computed the
following token with the right history, and the user gets two tokens.

The draft head attends to keys and values of its own, a paged pool with the blocks of the KV pool. The row of position p
is made from the model's hidden state at p and the token at p + 1. It can only be written one step later, so a draft step
writes up to two rows per user: one for each token of the last step. What the head computes decides how often drafts are
right, never which token a user gets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Sequence, Set, Tuple, Union

import torch
import ttnn

from ttmx.blocks.mtp import DRAFT_WINDOW
from ttmx.blocks.ops import all_gather_tp, all_reduce_tp, exact_rmsnorm, make_1d_mcast_cfg
from ttmx.blocks.sparse_prefill import write_chunk
from ttmx.blocks.spec_sample import coupled_draft
from ttmx.core.interfaces import SamplingConfig
from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
from ttmx.kernels.d3_ops import NemoChonkClampedRelu2, NemoChonkShardMinPFilter, decode_minp_rows
from ttmx.kernels.k1_moe import NemoChonkBatchedExperts, NemoChonkFusedRouter, NemoChonkTopKRouting
from ttmx.kernels.kv_block_copy import copy_blocks
from ttmx.kernels.kv_row_append import append_kv_rows
from ttmx.kernels.row_copy import copy_rows
from ttmx.kernels.sparse_kv_gather import run_sparse_kv_gather

DIM = 3072
WINDOW = DRAFT_WINDOW
MAX_GAPS = 64  # rows that may be missing among a user's before drafting stops for it
DRAFT_SIZES = (2, 4)  # users per draft step


def draft_bytes_per_block(mtp: Any) -> int:
    """What the draft head's keys and values add to a block of the KV pool."""
    return 64 * 2 * int(mtp.head_dim) * 2


class _State(NamedTuple):
    """A hidden state on the device whose row is not written yet."""

    position: int
    buffer: Union[int, str]  # the decode bucket with that many rows, or "inbox"
    use: int  # the bucket's step that made it; the next one overwrites it
    row: int
    token: int  # at position + 1


@dataclass
class _User:
    """What the draft head knows of the user in a slot."""

    end: int = 0  # the rows of the positions before this one are written, but for `gaps`
    gaps: int = 0
    states: List[_State] = field(default_factory=list)  # one for each token of the last step


class BatchedDrafts:
    def __init__(self, runner: Any, mtp: Any, users: Sequence[int]) -> None:
        """`users`: the batch sizes that draft. Each needs a decode bucket with twice as many rows."""
        self.runner, self.mtp, self.md, self.rep = runner, mtp, runner.md, runner.rep
        self.sizes = tuple(users)
        self._users: Dict[int, _User] = {}
        self._prompts: Set[int] = set()  # slots whose prompt the head follows
        # hidden states that come from the host, one row per slot
        self._inbox_h = torch.zeros((1, 1, 32, DIM))
        self._inbox = self._zeros((1, 1, 32, DIM))
        self.bufs = {B: self._buffers(B) for B in self.sizes}

    def _zeros(self, shape, dtype=None, layout=None, memory=None) -> ttnn.Tensor:
        dtype = ttnn.float32 if dtype is None else dtype
        torch_type = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16}.get(dtype, torch.int32)
        return ttnn.from_torch(
            torch.zeros(shape, dtype=torch_type), dtype=dtype, layout=ttnn.TILE_LAYOUT if layout is None else layout,
            device=self.md, mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG if memory is None else memory)

    def _buffers(self, B: int) -> Dict[str, Any]:
        h, rm = self.mtp, ttnn.ROW_MAJOR_LAYOUT
        router = NemoChonkTopKRouting(self.md, num_experts=h.num_experts, top_k=h.topk, rows=B, routed_scale=h.routed_scale)
        experts = NemoChonkBatchedExperts(
            self.md, h.w1_bank, h.w2_bank, latent=768, intermediate=1024, num_experts=h.num_experts, top_k=h.topk,
            rows=B, up_splits=3, down_splits=None, out_fp32=True)
        sel, weights = router.alloc_outputs()
        hidden, out = experts.alloc_buffers()
        norm = lambda rows, outs=1, dim=DIM, y=4, fp32=False: NemoChonkWideRMSNorm(
            self.md, dim=dim, rows=rows, do_write=False, num_outs=outs, eps=h.eps, grid_x=8, grid_y=y, out_fp32=fp32)
        bf16 = ttnn.bfloat16
        return {
            "toks": self._zeros((1, 2 * B), ttnn.uint32, rm), "h": self._zeros((1, 1, 2 * B, DIM)),
            "pos": self._zeros((2 * B,), ttnn.int32, rm), "tables": self._zeros((2 * B, self.runner._blocks_per_slot), ttnn.int32, rm),
            "table_key": None,
            "k_sel": self._zeros((1, B, WINDOW, h.head_dim), bf16), "v_sel": self._zeros((1, B, WINDOW, h.head_dim), bf16),
            "mask": self._zeros((1, B, 1, WINDOW)),
            "norm_in": norm(2 * B), "norm": norm(B), "routed_norm": norm(B, dim=768, y=3, fp32=True),
            "attn_in": self._zeros((1, 1, 2 * B, DIM), bf16), "ffn_in": self._zeros((1, 1, B, DIM), bf16),
            "routed_in": self._zeros((1, 1, B, DIM), bf16), "h_out": self._zeros((1, 1, B, DIM), bf16),
            "router": NemoChonkFusedRouter(self.md, num_experts=h.num_experts, latent=768, top_k=h.topk, rows=B, routed_scale=h.routed_scale),
            "experts": experts, "sel": sel, "weights": weights, "hidden": hidden, "out": out,
            "latent": self._zeros((1, 1, B, 768), bf16), "up_in": self._zeros((1, 1, B, 1792)),
            "act": NemoChonkClampedRelu2(self.md, dim=1024, clamp_scale=h.clamp_scale, grid_x=8, grid_y=4, out_fp32=True),
            "pick": NemoChonkShardMinPFilter(self.md, vocab_shard=65536, rows=B, margin=self.runner.MINP_MARGIN, grid_x=8, grid_y=4),
            "picks": self._zeros((1, 1, B, 256), ttnn.uint32, rm, ttnn.L1_MEMORY_CONFIG),
        }

    # --- the graph ---

    def run_graph(self, B: int) -> None:
        """Rows 0..B-1 of the inputs are the users' newest rows, from which it drafts; rows B..2B-1 only fill the pool."""
        h, vb, cfg = self.mtp, self.bufs[B], self.mtp.cfgs["hifi4_fp32"]
        l1 = dict(memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        only = (1.0, 0.0, 0.0)  # the norm kernel mixes three streams; here there is one

        emb = ttnn.embedding(vb["toks"], h.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb, (1, 1, 2 * B, DIM // 4)); emb.deallocate(False)
        emb_all = all_gather_tp(emb_4d, dim=3)
        e_norm = exact_rmsnorm(emb_all, h.norm_e_w, h.eps, out_dtype=ttnn.bfloat16); emb_all.deallocate(True)
        state = ttnn.typecast(vb["h"], ttnn.bfloat16)
        h_norm = exact_rmsnorm(state, h.norm_h_w, h.eps, out_dtype=ttnn.bfloat16); state.deallocate(True)
        xe = ttnn.linear(e_norm, h.mtp_lin_e, dtype=ttnn.float32, program_config=h.pc_lin, **l1); e_norm.deallocate(True)
        xh = ttnn.linear(h_norm, h.mtp_lin_h, dtype=ttnn.float32, program_config=h.pc_lin, **l1); h_norm.deallocate(True)
        both = ttnn.add(xe, xh, memory_config=ttnn.L1_MEMORY_CONFIG)
        xe.deallocate(True); xh.deallocate(True)

        vb["norm_in"].run([both] * 3, h.attn_norm_w, vb["attn_in"], only)
        k = ttnn.linear(vb["attn_in"], h.wk, dtype=ttnn.bfloat16, program_config=h.pc_wkv, **l1)
        v = ttnn.linear(vb["attn_in"], h.wv, dtype=ttnn.bfloat16, program_config=h.pc_wkv, **l1)
        append_kv_rows([(k, self.runner.mtp_k_pool), (v, self.runner.mtp_v_pool)], vb["pos"], vb["tables"], rows=2 * B)
        k.deallocate(True); v.deallocate(True)

        # from here on only the rows that draft
        first = ttnn.slice(vb["attn_in"], [0, 0, 0, 0], [1, 1, B, DIM])
        res = ttnn.slice(both, [0, 0, 0, 0], [1, 1, B, DIM]); both.deallocate(True)
        q = ttnn.linear(first, h.wq, dtype=ttnn.float32, program_config=h.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
        first.deallocate(True)
        run_sparse_kv_gather(
            self.runner.mtp_k_pool, self.runner.mtp_v_pool, vb["pos"], vb["pos"], vb["tables"], vb["k_sel"], vb["v_sel"], vb["mask"],
            B=B, K=WINDOW, direct_pos=True, window=True)
        q_heads = ttnn.reshape(q, (1, B, h.n_heads_local, h.head_dim)); q.deallocate(True)
        kt = ttnn.transpose(vb["k_sel"], -2, -1)
        score = ttnn.matmul(q_heads, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
        q_heads.deallocate(True); kt.deallocate(True)
        scaled = ttnn.mul(score, h.scale); score.deallocate(True)
        masked = ttnn.add(scaled, vb["mask"]); scaled.deallocate(True)
        prob = ttnn.softmax(masked, dim=-1, numeric_stable=True, compute_kernel_config=cfg); masked.deallocate(True)
        o32 = ttnn.matmul(prob, vb["v_sel"], dtype=ttnn.float32, compute_kernel_config=cfg); prob.deallocate(True)
        o16 = ttnn.typecast(o32, ttnn.bfloat16); o32.deallocate(True)
        o = ttnn.reshape(o16, (1, 1, B, h.n_heads_local * h.head_dim)); o16.deallocate(True)
        y = ttnn.linear(o, h.wo, dtype=ttnn.float32, program_config=h.pc_wo, **l1); o.deallocate(True)
        attn = all_reduce_tp(y, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

        vb["norm"].run([res] * 3, h.sc_norm_w, vb["routed_in"], only)
        mid = ttnn.add(res, attn, memory_config=ttnn.L1_MEMORY_CONFIG)
        res.deallocate(True); attn.deallocate(True)
        vb["norm"].run([mid] * 3, h.ffn_norm_w, vb["ffn_in"], only)
        shared = ttnn.linear(vb["ffn_in"], h.sh_w1, dtype=ttnn.float32, program_config=h.pc_sh1, **l1)
        vb["act"].run(shared, vb["up_in"], out_tile_offset=0); shared.deallocate(False)
        gate = ttnn.linear(vb["routed_in"], h.w_gd, dtype=ttnn.float32, program_config=h.pc_gd, **l1)
        vb["router"].run(gate, h.router_biases_32_tt, vb["sel"], vb["weights"], vb["latent"]); gate.deallocate(False)
        vb["experts"].run(vb["latent"], vb["sel"], vb["weights"], vb["hidden"], vb["out"])
        routed = all_reduce_tp(vb["out"], num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False)
        vb["routed_norm"].run([routed] * 3, h.routed_norm_w, vb["up_in"], only, out0_tile_offset=32); routed.deallocate(False)
        up = ttnn.linear(vb["up_in"], h.w_su, dtype=ttnn.float32, program_config=h.pc_su, **l1)
        ffn = all_reduce_tp(up, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
        last = ttnn.add(mid, ffn, memory_config=ttnn.L1_MEMORY_CONFIG)
        mid.deallocate(True); ffn.deallocate(True)
        vb["norm"].run([last] * 3, h.mtp_norm_w, vb["h_out"], only); last.deallocate(False)
        logits = ttnn.linear(vb["h_out"], h.lm_head_w, dtype=ttnn.float32, program_config=h.pc_lm_head, compute_kernel_config=cfg)
        vb["pick"].run(logits, vb["picks"]); logits.deallocate(False)

    def warm_up(self) -> None:
        """Compile what runs between traces."""
        for B in self.sizes:
            copy_rows(self._inbox, self.bufs[B]["h"], [(0, 0)])
        for rows in {r for B in self.sizes for r in (B, 2 * B)}:
            copy_rows(self.runner.bufs[rows]["h_norm"], self.bufs[self.sizes[0]]["h"], [(0, 0)])
        self.take_over((1,), 2)  # writes a block as `_PromptRows` does. In long contexts sparse prefill does it, too.

    # --- which rows the head has ---

    def forget(self, slot: int) -> None:
        self._users.pop(slot, None)
        self._prompts.discard(slot)

    def follow(self, slot: int) -> None:
        """From now on every chunk of the slot's prompt passes through `prefill_sink`."""
        self._prompts.add(slot)

    def follows(self, slot: int) -> bool:
        return slot in self._prompts

    def start(self, slot: int, end: int, last_h: torch.Tensor, token: int) -> None:
        """A prompt of `end` tokens is over: its rows 0..end-2 are in the pool, `last_h` is the hidden state of its last
        token, and `token` the first one the model wrote."""
        self._inbox_h[0, 0, slot] = last_h.float().reshape(-1)
        host = ttnn.from_torch(self._inbox_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(host, self._inbox)
        self._users[slot] = _User(end - 1, states=[_State(end - 1, "inbox", 0, slot, token)])

    def commit(self, slot: int, pos: int, bucket: int, rows: Sequence[int], tokens: Sequence[int]) -> None:
        """A step has fed the token at `pos` in the first of `rows` and given `tokens`, one for each row that counts."""
        if pos == 0:
            self._users[slot] = _User()
        user = self._users.get(slot)
        if user is None:  # the head did not follow its prompt
            return
        user.gaps += pos - user.end  # states of the step before that no draft step has used
        user.end = pos
        use = self.runner.bufs[bucket]["uses"]
        user.states = [_State(pos + i, bucket, use, row, token) for i, (row, token) in enumerate(zip(rows, tokens, strict=True))]

    def ready(self, slot: int, pos: int, token: int) -> bool:
        """Whether the head can draft for a user whose current token is `token` at `pos`."""
        user = self._users.get(slot)
        if user is None or user.gaps > MAX_GAPS or not user.states:
            return False
        last = user.states[-1]
        # In a prompt that is fed token by token, the model's own choice is not what follows.
        return (last.position, last.token) == (pos - 1, token) and all(
            st.buffer == "inbox" or st.use == self.runner.bufs[st.buffer]["uses"] for st in user.states)

    # --- a draft step ---

    def draft(self, B: int, users: Sequence[Tuple[int, int, Sequence[int], SamplingConfig]], execute: Callable[[], None]) -> Dict[int, int]:
        """The drafts by lane for `users`, (lane, slot, block table, sampling) each, all of them `ready`. `execute` runs
        the graph for B lanes."""
        vb = self.bufs[B]
        toks, pos = [0] * (2 * B), [-1] * (2 * B)
        tables: List[Tuple[int, ...]] = [()] * (2 * B)
        copies: Dict[Union[int, str], List[Tuple[int, int]]] = {}
        drawn_at = {}
        for lane, slot, table, _ in users:
            user = self._users[slot]
            tables[lane] = tables[B + lane] = tuple(int(b) for b in table)
            for st, row in zip(reversed(user.states), (lane, B + lane)):
                toks[row], pos[row] = st.token, st.position
                copies.setdefault(st.buffer, []).append((st.row, row))
            drawn_at[lane] = user.end = user.states[-1].position + 1
            user.states = []
        for source, pairs in copies.items():
            copy_rows(self._inbox if source == "inbox" else self.runner.bufs[source]["h_norm"], vb["h"], pairs)
        rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([toks], dtype=torch.int32), dtype=ttnn.uint32, **rm), vb["toks"])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(pos, dtype=torch.int32), dtype=ttnn.int32, **rm), vb["pos"])
        if vb["table_key"] != tables:
            full = torch.zeros((2 * B, self.runner._blocks_per_slot), dtype=torch.int32)
            for row, table in enumerate(tables):
                full[row, : len(table)] = torch.tensor(table, dtype=torch.int32)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(full, dtype=ttnn.int32, **rm), vb["tables"])
            vb["table_key"] = tables
        execute()
        raw = [ttnn.to_torch(t).reshape(B, 256).tolist() for t in ttnn.get_device_tensors(vb["picks"])]
        rows = decode_minp_rows(raw, B, self.runner.MINP_MARGIN)
        # A sampled draft is drawn with the noise that the model's own token at this position will get.
        return {
            lane: rows[lane].top1 if s.temperature <= 0.0
            else coupled_draft(rows[lane].ids, rows[lane].values, s, abs_pos=drawn_at[lane])
            for lane, _, _, s in users}

    # --- prompts ---

    def prefill_sink(self, blocks: Sequence[int]) -> "_PromptRows":
        return _PromptRows(self, blocks)

    def take_over(self, blocks: Sequence[int], end: int) -> None:
        """Copy the rows of positions 0..end-2 that the single-user draft head wrote for its request to its blocks."""
        n = (end - 1 + 63) // 64
        pairs = [(i, int(blocks[i])) for i in range(n)]
        if pairs:
            copy_blocks(self.mtp.k_cache_paged, self.runner.mtp_k_pool, pairs)
            copy_blocks(self.mtp.v_cache_paged, self.runner.mtp_v_pool, pairs)


class _PromptRows:
    """Takes the place of the draft head in `prefill_chunked`: the rows of a prompt go to the user's blocks."""

    def __init__(self, drafts: BatchedDrafts, blocks: Sequence[int]) -> None:
        self.drafts, self.blocks = drafts, [int(b) for b in blocks]

    def prefill_kv_chunk(self, tok_ids_next: List[int], h_in_bf16, pos_start: int, sync_paged: bool = True) -> None:
        if not tok_ids_next:
            return
        k, v = self.drafts.mtp.prompt_rows(tok_ids_next, h_in_bf16)
        mine = self.blocks[pos_start // 64 : (pos_start + len(tok_ids_next) + 63) // 64]
        write_chunk(k, self.drafts.runner.mtp_k_pool, mine)
        write_chunk(v, self.drafts.runner.mtp_v_pool, mine)
        k.deallocate(True); v.deallocate(True)
