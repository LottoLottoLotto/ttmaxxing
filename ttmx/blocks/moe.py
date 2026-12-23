"""Stock-ttnn-only Dense FFN and Shortcut Latent MoE (512 MXFP4->BFP8_B experts, TP=4) for NemoChonk-Nano-95B.

Exact architecture per mistral-nemochonk-vllm (mlp.py:32-109, moe.py:50-100, 424-453):
  - DenseFFNTT: w1 [3072, 12288] col-sharded -> clamped_relu2(16.0) -> w2 [12288, 3072] row-sharded -> all_reduce
  - ShortcutMoETT:
      * Shared expert on ffn_in: w1 [3072, 4096] col -> clamped_relu2(16.0) -> w2 [4096, 3072] row -> all_reduce
      * Router on shortcut_in: gate [3072, 512] FP32 -> host exact sigmoid_bias_topk (k=10, scale=3.16)
      * Latent down-proj on shortcut_in: [3072, 768] replicated BF16
      * 512 routed experts (MXFP4 decoded -> BFP8_B 100.0% bit-exact, TP=4 across hidden=4096 -> 1024/chip):
          lockstep SPMD on same 10 active experts across all 4 chips -> FP32 weighted sum -> all_reduce
      * routed_expert_norm (RMSNorm on 768) AFTER routed experts, BEFORE routed_expert_up_proj [768, 3072]
      * Final output = routed_out + shared_out (FP32)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import ttnn

from nemochonk_ref import decode_mxfp4, sigmoid_bias_topk
from ttmx.kernels.grouped_experts import NemoChonkExpertBatches, PrefillRouteBuffers, moe_meta_backend
from ttmx.kernels.k1_moe import (
    NemoChonkBatchedExperts,
    NemoChonkFusedRouter,
    NemoChonkTopKRouting,
    shuffle_for_banks,
    to_bank_sharded_bfp8,
)
from ttmx.blocks.ops import (
    all_reduce_tp,
    clamped_relu2_tt,
    exact_rmsnorm,
    make_1d_mcast_cfg,
    rep_mapper,
    row_mapper,
    to_norm_weight_fp32,
    to_weight_tile,
)


class DenseFFNTT:
    """Dense clamped squared-ReLU FFN (layers 1, 3, 69, 71), BF16 TP=4."""

    def __init__(self, mesh_device, store, layer_idx: int, params: dict, cfgs: dict, bfp8_classes: Optional[set] = None):
        self.md = mesh_device
        self.idx = layer_idx
        self.cfgs = cfgs
        self.clamp_scale = params["squared_relu_tanh_clamp_scale"]
        dt_dense = ttnn.bfloat8_b if (bfp8_classes and "dense_ffn" in bfp8_classes) else ttnn.bfloat16
        p = f"layers.{layer_idx}.ffn.ffn"
        self.w1 = to_weight_tile(mesh_device, store.get(f"{p}.w1.weight"), shard="col", dtype=dt_dense)
        self.w2 = to_weight_tile(mesh_device, store.get(f"{p}.w2.weight"), shard="row", dtype=dt_dense)
        self.pc_w1 = make_1d_mcast_cfg(3072, 3072)
        self.pc_w2 = make_1d_mcast_cfg(3072, 3072)

    def forward(self, x_bf16, cr2_k=None, cr2_out=None, linear=None):
        cfg, linear = self.cfgs["hifi4_fp32"], linear or ttnn.linear
        is_small = x_bf16.shape[2] <= 32
        pc1 = self.pc_w1 if is_small else None
        pc2 = self.pc_w2 if is_small else None
        mem = ttnn.L1_MEMORY_CONFIG if is_small else ttnn.DRAM_MEMORY_CONFIG
        h = linear(x_bf16, self.w1, dtype=ttnn.float32, program_config=pc1, memory_config=mem, compute_kernel_config=cfg)
        if is_small and cr2_k is not None and cr2_out is not None:
            cr2_k.run(h, cr2_out)
            h.deallocate(False)
            y_partial = ttnn.linear(cr2_out, self.w2, dtype=ttnn.float32, program_config=pc2, memory_config=mem, compute_kernel_config=cfg)
        else:
            a = clamped_relu2_tt(h, clamp_scale=self.clamp_scale, out_dtype=ttnn.bfloat16)
            h.deallocate(True)
            y_partial = linear(a, self.w2, dtype=ttnn.float32, program_config=pc2, memory_config=mem, compute_kernel_config=cfg)
            a.deallocate(True)
        return all_reduce_tp(y_partial, num_links=1 if is_small else 2, memory_config=mem, consume_input=True)

    def deallocate(self):
        self.w1.deallocate(True)
        self.w2.deallocate(True)


def _sigmoid_without_tail(numel: int) -> bool:
    """Whether torch.sigmoid over `numel` contiguous floats runs its vector body on every element.

    torch splits the range into equal shares of at least 32768 elements, one per thread, and handles the last
    `share % (2 * vector width)` elements of a share with scalar code, whose last bit can differ.
    """
    shares = min(torch.get_num_threads(), -(-numel // 32768))
    return -(-numel // shares) % 32 == 0


class PrefillRouterTopk:
    """Prefill routing for one MoE layer that reads back 32 candidates per row instead of all 512 logits.

    The device only proposes candidates: it ranks experts by its own sigmoid(logits) + bias and gathers the raw
    logits of its top 32. The host recomputes the keys from those raw logits, so ids, id order and weights are
    bit-identical to `sigmoid_bias_topk` on the full logits. Rows where 32 candidates cannot prove that are re-read
    in full:
      - equal keys within the top k+1: torch.topk's choice and order then depend on the whole row;
      - rank-k key within device error of the weakest candidate: a better expert may have been left out.

    The host work stays on the calling thread. Torch's thread pool costs more than it saves here, and stalls for
    milliseconds when another process holds one of the cores.
    """

    # Bound on |device key - host key|. stage_moe_device_topk_1chip.py measured 1.2e-7 on real logits.
    KEY_ERR = 2.0 ** -16
    # Above this many tile rows, one read of the whole span is cheaper than one read per tile row.
    MAX_SEPARATE_READS = 32

    def __init__(
        self, mesh_device, router_biases: torch.Tensor, topk: int, routed_scale: float, buffers: PrefillRouteBuffers
    ):
        self._grouped_topk = ttnn.experimental.deepseek_prefill.moe_grouped_topk
        self.router_biases = router_biases.contiguous()
        self.topk = topk
        self.routed_scale = routed_scale
        self.buffers = buffers
        self.reread_rows = 0
        num_experts = router_biases.shape[0]
        max_c = max(buffers.chunk_sizes)
        # The op does not broadcast the bias. One buffer (8 MB per layer and chip) holds the largest chunk; smaller
        # chunks are zero-copy views of it.
        self._bias_full_tt = ttnn.from_torch(
            router_biases.view(1, 1, 1, num_experts).expand(1, 1, max_c, num_experts).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep_mapper(mesh_device),
        )
        self.bias_tt = {c: ttnn.narrow(self._bias_full_tt, 2, 0, c) for c in buffers.chunk_sizes}

    def launch_candidates(self, rl_tt):
        """Enqueue the search on router logits [1, 1, C, E] FP32; return (ids UINT16, raw logits FP32) [1, 1, C, 32]."""
        w_tt, ids_tt = self._grouped_topk(
            rl_tt, self.bias_tt[rl_tt.shape[2]],
            n_groups=1, summed_experts_per_group=1, topk_groups=1,
            n_activated_experts=self.buffers.candidates, score_func="sigmoid",
        )
        w_tt.deallocate(True)
        return ids_tt, ttnn.gather(rl_tt, -1, ids_tt)

    def read_candidates(self, rl_tt, valid_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return host (ids uint16, raw logits FP32), both [valid_len, 32]."""
        ids_tt, logits_tt = self.launch_candidates(rl_tt)
        ids = ttnn.to_torch(ttnn.get_device_tensors(ids_tt)[0])[0, 0, :valid_len, :]
        logits = ttnn.to_torch(ttnn.get_device_tensors(logits_tt)[0])[0, 0, :valid_len, :]
        ids_tt.deallocate(True)
        logits_tt.deallocate(True)
        return ids, logits

    def build(self, cand_ids: torch.Tensor, cand_logits: torch.Tensor, rl_tt, where: Optional[torch.Tensor] = None) -> int:
        """Route the candidate rows into `self.buffers` (ids, weights, group metadata); return the padded group count.

        `rl_tt` is only read for rows the candidates cannot decide. `where`: the rows of the chunk that the candidate rows
        are, for prompts of up to 64 rows each that share it; without it they are the first ones. Every prompt gets the
        experts and weights it has alone.
        """
        G = self._route(cand_ids, cand_logits, rl_tt, where)
        if where is not None:
            self.buffers.place_rows(where, rl_tt.shape[2])
        return G

    def _route(self, cand_ids: torch.Tensor, cand_logits: torch.Tensor, rl_tt, where: Optional[torch.Tensor]) -> int:
        buf = self.buffers
        rows, C = cand_ids.shape[0], rl_tt.shape[2]
        # Scores must have the bits of a sigmoid over the full [rows, E] logits; up to 64 rows that never has a tail.
        in_place = where is None and not _sigmoid_without_tail(rows * buf.num_experts)
        if in_place:
            ids64 = cand_ids.to(torch.int64)
            full = buf.full_logits[:rows].scatter_(1, ids64, cand_logits)  # other entries are stale and never read
            buf.cand_scores[:rows] = torch.sigmoid(full).gather(1, ids64)
        else:
            for r in range(0, rows, 512):  # small enough that torch stays on this thread
                torch.sigmoid(cand_logits[r : r + 512], out=buf.cand_scores[r : min(r + 512, rows)])

        if moe_meta_backend() == "c":
            unproven, G = buf.route(cand_ids, self.router_biases, C, 2 * self.KEY_ERR, self.routed_scale)
            if not unproven.numel():
                return G
        else:
            unproven = self._select_numpy(cand_ids)
        if unproven.numel():
            logits = self._read_full_rows(rl_tt, unproven if where is None else where[unproven])
            if in_place:
                full[unproven] = logits
                scores = torch.sigmoid(full)[unproven]
            else:
                scores = torch.cat([torch.sigmoid(x) for x in logits.split(32)])
            ids = torch.topk(scores + self.router_biases, self.topk, dim=-1, sorted=True).indices
            buf.ids[unproven] = ids.to(torch.int32)
            buf.scores[unproven] = scores.gather(1, ids)
            self.reread_rows += unproven.numel()
        return buf.finish(rows, C, self.routed_scale)

    def _select_numpy(self, cand_ids: torch.Tensor) -> torch.Tensor:
        """`moe_select_c` without the C helper: fill `ids` and `scores`, return the undecided rows."""
        buf, k = self.buffers, self.topk
        ids, scores = cand_ids.to(torch.int64), buf.cand_scores[: cand_ids.shape[0]]
        keys = scores + self.router_biases[ids]
        top = torch.topk(keys, k + 1, dim=-1, sorted=True)
        best = top.indices[:, :k]
        buf.ids[: len(ids)] = ids.gather(1, best).to(torch.int32)
        buf.scores[: len(ids)] = scores.gather(1, best)
        distinct = (top.values[:, :-1] > top.values[:, 1:]).all(dim=-1)
        covered = top.values[:, k - 1] > keys.amin(dim=-1) + 2 * self.KEY_ERR
        return (~(distinct & covered)).nonzero().flatten()

    def _read_full_rows(self, rl_tt, rows: torch.Tensor) -> torch.Tensor:
        """Read the full logits of some rows, [len(rows), E], through `ttnn.narrow` views (no device program)."""
        def read(first: int, count: int) -> torch.Tensor:
            view = ttnn.narrow(rl_tt, 2, first * 32, count * 32)  # shares rl_tt's buffer: nothing to free
            return ttnn.to_torch(ttnn.get_device_tensors(view)[0])[0, 0]

        tile_rows, where = torch.unique(rows // 32, return_inverse=True)
        if tile_rows.numel() > self.MAX_SEPARATE_READS:
            first = int(tile_rows[0])
            return read(first, int(tile_rows[-1]) - first + 1)[rows - first * 32]
        tiles = torch.stack([read(t, 1) for t in tile_rows.tolist()])
        return tiles[where, rows % 32]

    def deallocate(self):
        self.bias_tt.clear()
        self._bias_full_tt.deallocate(True)


class ShortcutMoETT:
    """Shortcut Latent MoE with 512 BFP8_B experts (TP=4) + BF16 shared expert + FP32 router."""

    def __init__(
        self,
        mesh_device,
        store,
        layer_idx: int,
        params: dict,
        cfgs: dict,
        cache_dir: Optional[str] = None,
        use_k1: bool = False,
        k1_cache_dir: Optional[str] = None,
        bfp8_classes: Optional[set] = None,
        rep_shared_bfp8: bool = False,
        route_buffers: Optional[PrefillRouteBuffers] = None,
    ):
        self.md = mesh_device
        self.idx = layer_idx
        self.cfgs = cfgs
        self.use_k1 = use_k1
        self.bfp8_classes = bfp8_classes or set()
        self.rep_shared_bfp8 = bool(rep_shared_bfp8)
        self.norm_eps = params["norm_eps"]
        self.clamp_scale = params["squared_relu_tanh_clamp_scale"]
        moe = params["moe"]
        self.num_experts = moe["num_experts"]               # 512
        self.topk = moe["num_experts_per_tok"]              # 10
        self.routed_scale = moe["routed_scale"]             # 3.16

        dt_sh = ttnn.bfloat8_b if ("shared_ffn" in self.bfp8_classes or self.rep_shared_bfp8) else ttnn.bfloat16
        dt_gate = ttnn.bfloat8_b if "router_gate" in self.bfp8_classes else ttnn.bfloat16
        dt_lat = ttnn.bfloat8_b if "latent_proj" in self.bfp8_classes else ttnn.bfloat16
        dt_gd = ttnn.bfloat8_b if ("router_gate" in self.bfp8_classes and "latent_proj" in self.bfp8_classes) else ttnn.bfloat16
        dt_su = ttnn.bfloat8_b if (("shared_ffn" in self.bfp8_classes or self.rep_shared_bfp8) and "latent_proj" in self.bfp8_classes) else ttnn.bfloat16

        p = f"layers.{layer_idx}"
        # Shared expert (TP=4 by default; replicated BFP8 when rep_shared_bfp8=True to drop MoE ar_3072!)
        sh_w1_raw = store.get(f"{p}.shared_experts.w1.weight")  # [4096, 3072]
        sh_w2_raw = store.get(f"{p}.shared_experts.w2.weight")  # [3072, 4096]
        if self.rep_shared_bfp8:
            self.sh_w1 = to_weight_tile(mesh_device, sh_w1_raw, shard="rep", dtype=dt_sh)
            self.sh_w2 = to_weight_tile(mesh_device, sh_w2_raw, shard="rep", dtype=dt_sh)
        else:
            self.sh_w1 = to_weight_tile(mesh_device, sh_w1_raw, shard="col", dtype=dt_sh)
            self.sh_w2 = to_weight_tile(mesh_device, sh_w2_raw, shard="row", dtype=dt_sh)

        # Router (FP32 logits & bias)
        gate_raw = store.get(f"{p}.gate.weight")  # [512, 3072]
        self.gate_w = to_weight_tile(mesh_device, gate_raw, shard="rep", dtype=dt_gate)
        self.router_biases = store.get(f"{p}.router_biases").float().clone()

        # Latent projections & post-routed norm
        down_raw = store.get(f"{p}.routed_expert_down_proj.weight")  # [768, 3072]
        up_raw = store.get(f"{p}.routed_expert_up_proj.weight")      # [3072, 768]
        self.down_proj = to_weight_tile(mesh_device, down_raw, shard="rep", dtype=dt_lat)
        self.routed_norm_w = to_norm_weight_fp32(mesh_device, store.get(f"{p}.routed_expert_norm.weight"))
        self.up_proj = to_weight_tile(mesh_device, up_raw, shard="rep", dtype=dt_lat)

        # S6-MoE stacked weights:
        self.w_gd = to_weight_tile(mesh_device, torch.cat([gate_raw, down_raw], dim=0), shard="rep", dtype=dt_gd)
        sh_w2_t = sh_w2_raw.t().to(torch.bfloat16)           # [4096, 3072]
        if self.rep_shared_bfp8:
            up_full_t = up_raw.t().to(torch.bfloat16)        # [768, 3072] (full 1.0x, no ar_3072!)
            w_su_rep = torch.cat([sh_w2_t, up_full_t], dim=0).reshape(1, 1, 4864, 3072).contiguous()
            self.w_su = ttnn.from_torch(
                w_su_rep, dtype=dt_su, layout=ttnn.TILE_LAYOUT,
                device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
        else:
            up_q4_t = (up_raw.float() * 0.25).t().to(torch.bfloat16)  # [768, 3072]
            w_su_full = torch.cat([torch.cat([sh_w2_t[c * 1024 : (c + 1) * 1024], up_q4_t], dim=0) for c in range(4)], dim=0)
            self.w_su = ttnn.from_torch(
                w_su_full.reshape(1, 1, 4 * 1792, 3072).contiguous(),
                dtype=dt_su, layout=ttnn.TILE_LAYOUT,
                device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=row_mapper(mesh_device),
            )
        self.up_proj_q4 = None

        # 11x10 1D-mcast configs for M=1 decode (S8 tuned in0_block_w + measured BFP8 optimal bw)
        self.pc_sh1 = make_1d_mcast_cfg(3072, 4096 if self.rep_shared_bfp8 else 1024, in0_block_w=4 if self.rep_shared_bfp8 else 12)
        self.pc_sh2 = make_1d_mcast_cfg(4096 if self.rep_shared_bfp8 else 1024, 3072)
        self.pc_gate = make_1d_mcast_cfg(3072, 512)
        self.pc_down = make_1d_mcast_cfg(3072, 768)
        self.pc_up = make_1d_mcast_cfg(768, 3072)
        self.pc_gd = make_1d_mcast_cfg(3072, 1280, in0_block_w=12 if dt_gd == ttnn.bfloat8_b else 8)
        self.pc_su = make_1d_mcast_cfg(4864 if self.rep_shared_bfp8 else 1792, 3072, in0_block_w=8 if self.rep_shared_bfp8 else (14 if dt_su == ttnn.bfloat8_b else 2))
        self.pc_ew1 = make_1d_mcast_cfg(768, 1024)
        self.pc_ew2 = make_1d_mcast_cfg(1024, 768)
        self.pc_ew1_cat = make_1d_mcast_cfg(768, 10240)
        self.pc_ew2_cat = make_1d_mcast_cfg(10240, 768)

        # 512 routed experts: K1 bank-shuffled (2 buffers/layer) OR stock (1,024 buffers/layer)
        self.exp_w1: List = []
        self.exp_w2: List = []
        self.w1_bank = None
        self.w2_bank = None
        self.router_biases_tt = None
        self.k1_router = None
        self.k1_experts = None
        self.prefill_router_topk: Optional[PrefillRouterTopk] = None
        self._expert_batches: Dict[Tuple[int, bool], NemoChonkExpertBatches] = {}

        if use_k1:
            if route_buffers is not None:
                self.prefill_router_topk = PrefillRouterTopk(
                    mesh_device, self.router_biases, self.topk, self.routed_scale, route_buffers
                )
            self.router_biases_tt = ttnn.from_torch(
                self.router_biases.view(1, 1, 1, self.num_experts),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep_mapper(mesh_device),
            )
            self.router_biases_32_tt = ttnn.from_torch(
                self.router_biases.view(1, 1, 1, self.num_experts).expand(1, 1, 32, self.num_experts).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep_mapper(mesh_device),
            )
            shard_col_mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=(None, 1), mesh_shape=tuple(mesh_device.shape))
            kc1 = f"{k1_cache_dir}/L{layer_idx}_k1_w1" if k1_cache_dir else None
            kc2 = f"{k1_cache_dir}/L{layer_idx}_k1_w2" if k1_cache_dir else None

            def _load_k1_w1():
                w1_full = torch.empty((self.num_experts, 768, 4096), dtype=torch.float32)
                for e_idx in range(self.num_experts):
                    raw = store.get(f"{p}.experts.{e_idx}.w1.weight")
                    w = decode_mxfp4(raw, store.get(f"{p}.experts.{e_idx}.w1.weight_scale")) if raw.dtype == torch.uint8 else raw.float()
                    w1_full[e_idx] = w.t()
                return torch.cat(
                    [shuffle_for_banks(w1_full[:, :, c * 1024 : (c + 1) * 1024], banks=8) for c in range(4)], dim=1
                )

            def _load_k1_w2():
                w2_full = torch.empty((self.num_experts, 4096, 768), dtype=torch.float32)
                for e_idx in range(self.num_experts):
                    raw = store.get(f"{p}.experts.{e_idx}.w2.weight")
                    w = decode_mxfp4(raw, store.get(f"{p}.experts.{e_idx}.w2.weight_scale")) if raw.dtype == torch.uint8 else raw.float()
                    w2_full[e_idx] = w.t()
                return torch.cat(
                    [shuffle_for_banks(w2_full[:, c * 1024 : (c + 1) * 1024, :], banks=8) for c in range(4)], dim=1
                )

            self.w1_bank = to_bank_sharded_bfp8(
                mesh_device, None, num_experts=self.num_experts, k_dim=768, n_local=1024,
                mesh_mapper=shard_col_mapper, cache_file_name=kc1, loader_fn=_load_k1_w1,
            )
            self.w2_bank = to_bank_sharded_bfp8(
                mesh_device, None, num_experts=self.num_experts, k_dim=1024, n_local=768,
                mesh_mapper=shard_col_mapper, cache_file_name=kc2, loader_fn=_load_k1_w2,
            )
            self.k1_router = NemoChonkTopKRouting(
                mesh_device, num_experts=self.num_experts, top_k=self.topk, rows=1, routed_scale=self.routed_scale
            )
            self.k1_experts = NemoChonkBatchedExperts(
                mesh_device, self.w1_bank, self.w2_bank,
                latent=768, intermediate=1024, num_experts=self.num_experts, top_k=self.topk,
                rows=1, up_splits=2, down_splits=1, out_fp32=True,
            )
            self._k1_verify: Dict[int, Tuple[NemoChonkTopKRouting, NemoChonkBatchedExperts]] = {
                1: (self.k1_router, self.k1_experts)
            }
        else:
            for e in range(self.num_experts):
                c1 = f"{cache_dir}/L{layer_idx}/e{e}_w1" if cache_dir else None
                c2 = f"{cache_dir}/L{layer_idx}/e{e}_w2" if cache_dir else None

                def _load_w1(e_idx=e):
                    raw = store.get(f"{p}.experts.{e_idx}.w1.weight")
                    return decode_mxfp4(raw, store.get(f"{p}.experts.{e_idx}.w1.weight_scale")) if raw.dtype == torch.uint8 else raw.float()

                def _load_w2(e_idx=e):
                    raw = store.get(f"{p}.experts.{e_idx}.w2.weight")
                    return decode_mxfp4(raw, store.get(f"{p}.experts.{e_idx}.w2.weight_scale")) if raw.dtype == torch.uint8 else raw.float()

                self.exp_w1.append(to_weight_tile(mesh_device, None, shard="col", dtype=ttnn.bfloat8_b, cache_file_name=c1, loader_fn=_load_w1))
                self.exp_w2.append(to_weight_tile(mesh_device, None, shard="row", dtype=ttnn.bfloat8_b, cache_file_name=c2, loader_fn=_load_w2))

    def forward_step(self, ffn_in_bf16, shortcut_in_bf16, return_debug: bool = False):
        """Single-token ShortcutMoE step for [1, 1, 1, 3072] BF16 inputs. Returns [1, 1, 1, 3072] FP32."""
        cfg = self.cfgs["hifi4_fp32"]
        dbg = {}

        # 1. Shared expert on ffn_in (11x10 1D-mcast, L1 intermediates)
        sh_h = ttnn.linear(ffn_in_bf16, self.sh_w1, dtype=ttnn.float32, program_config=self.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        sh_a = clamped_relu2_tt(sh_h, clamp_scale=self.clamp_scale, out_dtype=ttnn.bfloat16)
        sh_h.deallocate(True)
        sh_partial = ttnn.linear(sh_a, self.sh_w2, dtype=ttnn.float32, program_config=self.pc_sh2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        sh_a.deallocate(True)
        shared_out = all_reduce_tp(sh_partial, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

        # 2. Router on shortcut_in (exact FP32 top-10 on host: 2 KB readback)
        r_logits_tt = ttnn.linear(shortcut_in_bf16, self.gate_w, dtype=ttnn.float32, program_config=self.pc_gate, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        r_logits = ttnn.to_torch(ttnn.get_device_tensors(r_logits_tt)[0])[0, 0, :1, :].float()  # [1, 512]
        r_logits_tt.deallocate(True)
        topk_ids, topk_weights = sigmoid_bias_topk(
            r_logits, self.router_biases, topk=self.topk, routed_scale=self.routed_scale
        )
        ids_list = topk_ids[0].tolist()
        w_list = topk_weights[0].tolist()
        if return_debug:
            dbg["router_logits"] = r_logits[0]
            dbg["topk_ids"] = ids_list
            dbg["topk_weights"] = w_list
            dbg["shared_out"] = ttnn.to_torch(ttnn.get_device_tensors(shared_out)[0])[0, 0, 0, :].float()

        # 3. Latent down-proj [1, 1, 1, 768] BF16 in L1
        z = ttnn.linear(shortcut_in_bf16, self.down_proj, dtype=ttnn.bfloat16, program_config=self.pc_down, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)

        # 4. 10 active BFP8_B experts in lockstep TP=4 (11x10 1D-mcast, L1 intermediates, FP32 accumulation)
        acc_partial = None
        for e_id, w_val in zip(ids_list, w_list):
            eh = ttnn.linear(z, self.exp_w1[e_id], dtype=ttnn.float32, program_config=self.pc_ew1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            ea = clamped_relu2_tt(eh, clamp_scale=self.clamp_scale, out_dtype=ttnn.bfloat16)
            eh.deallocate(True)
            ey = ttnn.linear(ea, self.exp_w2[e_id], dtype=ttnn.float32, program_config=self.pc_ew2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            ea.deallocate(True)
            ey_w = ttnn.mul(ey, w_val)
            ey.deallocate(True)
            if acc_partial is None:
                acc_partial = ey_w
            else:
                nxt = ttnn.add(acc_partial, ey_w)
                acc_partial.deallocate(True)
                ey_w.deallocate(True)
                acc_partial = nxt
        z.deallocate(True)

        # 5. All-reduce [1, 1, 1, 768] FP32 -> routed_expert_norm -> up_proj -> + shared_out
        routed_lat = all_reduce_tp(acc_partial, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
        if return_debug:
            dbg["routed_lat_pre_norm"] = ttnn.to_torch(ttnn.get_device_tensors(routed_lat)[0])[0, 0, 0, :].float()
        routed_lat_n = exact_rmsnorm(routed_lat, self.routed_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16)
        routed_lat.deallocate(True)
        routed_out = ttnn.linear(routed_lat_n, self.up_proj, dtype=ttnn.float32, program_config=self.pc_up, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        routed_lat_n.deallocate(True)

        out = ttnn.add(routed_out, shared_out)
        routed_out.deallocate(True)
        shared_out.deallocate(True)
        return (out, dbg) if return_debug else out

    def pre_experts_inplace(self, ffn_in_bf16, shortcut_in_bf16, shared_out_buf, r_logits_buf, z_buf):
        """Trace-safe Part 1: shared expert + router logits + latent down_proj -> pre-allocated DRAM buffers."""
        cfg = self.cfgs["hifi4_fp32"]
        sh_h = ttnn.linear(ffn_in_bf16, self.sh_w1, dtype=ttnn.float32, program_config=self.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        sh_a = clamped_relu2_tt(sh_h, clamp_scale=self.clamp_scale, out_dtype=ttnn.bfloat16)
        sh_h.deallocate(True)
        sh_p = ttnn.linear(sh_a, self.sh_w2, dtype=ttnn.float32, program_config=self.pc_sh2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        sh_a.deallocate(True)
        sh_out = all_reduce_tp(sh_p, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
        ttnn.copy(sh_out, shared_out_buf)
        sh_out.deallocate(True)

        rl = ttnn.linear(shortcut_in_bf16, self.gate_w, dtype=ttnn.float32, program_config=self.pc_gate, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        ttnn.copy(rl, r_logits_buf)
        rl.deallocate(True)

        z = ttnn.linear(shortcut_in_bf16, self.down_proj, dtype=ttnn.bfloat16, program_config=self.pc_down, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        ttnn.copy(z, z_buf)
        z.deallocate(True)

    def run_dynamic_experts_batched(
        self,
        z_buf,
        r_logits_buf,
        acc_buf,
        w_moe_buf,
        rep,
        w1_cat_buf=None,
        w2_cat_buf=None,
        auditor=None,
    ) -> List[int]:
        """Lever-6 L1-only dynamic 10-of-512 BFP8_B expert step (ZERO DRAM allocation).
        Uses L1 scratch for all intermediates and writes output into pre-allocated `acc_buf` via `optional_output_tensor=`.
        """
        cfg = self.cfgs["hifi4_fp32"]
        r_logits = ttnn.to_torch(ttnn.get_device_tensors(r_logits_buf)[0])[0, 0, :1, :].float()
        topk_ids, topk_weights = sigmoid_bias_topk(r_logits, self.router_biases, topk=self.topk, routed_scale=self.routed_scale)
        ids_list = topk_ids[0].tolist()

        def _wrap(name, fn):
            return auditor.check_op(name, fn) if auditor is not None else fn()

        # Upload 10 routing weights into pre-allocated [1, 1, 1, 10] FP32 buffer
        w_host = ttnn.from_torch(topk_weights.reshape(1, 1, 1, self.topk).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        _wrap("copy_w_moe", lambda: ttnn.copy_host_to_device_tensor(w_host, w_moe_buf))

        # 10 w1 projections in L1 -> L1 concat [1, 1, 10, 1024] -> ONE batched clamped_relu2!
        def _w1_and_act():
            eh_list = [
                ttnn.linear(z_buf, self.exp_w1[e_id], dtype=ttnn.float32, program_config=self.pc_ew1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                for e_id in ids_list
            ]
            eh_cat = ttnn.concat(eh_list, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
            for t in eh_list:
                t.deallocate(True)
            ea_cat = clamped_relu2_tt(eh_cat, clamp_scale=self.clamp_scale, out_dtype=ttnn.bfloat16)
            eh_cat.deallocate(True)
            return ea_cat

        ea_cat = _wrap("w1_concat_relu2_L1", _w1_and_act)

        # 10 w2 projections in L1 -> L1 concat [1, 1, 10, 768] -> ONE matmul weighted reduce -> acc_buf!
        def _w2_and_reduce():
            ey_list = []
            for idx_k, e_id in enumerate(ids_list):
                ea_k = ttnn.slice(ea_cat, [0, 0, idx_k, 0], [1, 1, idx_k + 1, 1024], memory_config=ttnn.L1_MEMORY_CONFIG)
                ey = ttnn.linear(ea_k, self.exp_w2[e_id], dtype=ttnn.float32, program_config=self.pc_ew2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
                ea_k.deallocate(True)
                ey_list.append(ey)
            ea_cat.deallocate(True)
            ey_cat = ttnn.concat(ey_list, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
            for t in ey_list:
                t.deallocate(True)
            ttnn.matmul(w_moe_buf, ey_cat, dtype=ttnn.float32, compute_kernel_config=cfg, optional_output_tensor=acc_buf)
            ey_cat.deallocate(True)

        _wrap("w2_concat_matmul_reduce_L1", _w2_and_reduce)
        return ids_list

    def post_experts_inplace(self, acc_buf, shared_out_buf):
        """Trace-safe Part 3: all_reduce(acc_buf) -> routed_expert_norm -> up_proj + shared_out_buf."""
        cfg = self.cfgs["hifi4_fp32"]
        acc_c = ttnn.clone(acc_buf, memory_config=ttnn.L1_MEMORY_CONFIG)
        routed_lat = all_reduce_tp(acc_c, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
        routed_lat_n = exact_rmsnorm(routed_lat, self.routed_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16)
        routed_lat.deallocate(True)
        routed_out = ttnn.linear(routed_lat_n, self.up_proj, dtype=ttnn.float32, program_config=self.pc_up, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        routed_lat_n.deallocate(True)
        out = ttnn.add(routed_out, shared_out_buf)
        routed_out.deallocate(True)
        return out

    def forward_k1_inplace(self, ffn_in_bf16, shortcut_in_bf16, k1_bufs: dict):
        """Fully on-device K1 ShortcutMoE step (ZERO host round trips, ZERO DRAM allocations, mega-trace safe!)."""
        return self.forward_k1_verify_M_inplace(ffn_in_bf16, shortcut_in_bf16, 1, k1_bufs)

    def get_k1_for_rows(self, M: int) -> Tuple[NemoChonkTopKRouting, NemoChonkBatchedExperts]:
        if M not in self._k1_verify:
            r = NemoChonkTopKRouting(
                self.md, num_experts=self.num_experts, top_k=self.topk, rows=M, routed_scale=self.routed_scale
            )
            e = NemoChonkBatchedExperts(
                self.md, self.w1_bank, self.w2_bank,
                latent=768, intermediate=1024, num_experts=self.num_experts, top_k=self.topk,
                rows=M, up_splits=3 if M > 1 else 2, down_splits=None, out_fp32=True,
            )
            self._k1_verify[M] = (r, e)
        return self._k1_verify[M]

    def get_grouped_experts(self):
        if not hasattr(self, "_grouped_experts") or self._grouped_experts is None:
            from ttmx.kernels.grouped_experts import NemoChonkGroupedExperts
            self._grouped_experts = NemoChonkGroupedExperts(
                self.md, self.w1_bank, self.w2_bank,
                latent=768, intermediate=1024, num_experts=self.num_experts, splits=4,
            )
        return self._grouped_experts

    def get_expert_batches(self, max_batch: int, rows: bool) -> NemoChonkExpertBatches:
        """The expert kernel for TTMX_EXPERT_BATCH and TTMX_EXPERT_ROWS, kept so that its program is built once."""
        if (max_batch, rows) not in self._expert_batches:
            self._expert_batches[max_batch, rows] = NemoChonkExpertBatches(
                self.md, self.w1_bank, self.w2_bank, max_batch=max_batch,
                latent=768, intermediate=1024, num_experts=self.num_experts, rows=rows,
            )
        return self._expert_batches[max_batch, rows]

    def forward_k1_verify_M_inplace(self, ffn_in_bf16, shortcut_in_bf16, M: int, k1_bufs: dict):
        """Fully on-device M-row S6-MoE / K1 ShortcutMoE verify (M in {1, 2, 4}; 10 launches/layer)."""
        cfg = self.cfgs["hifi4_fp32"]
        router_m, experts_m = self.get_k1_for_rows(M)

        if "rf_k" in k1_bufs and "su_in" in k1_bufs:
            # S6-MoE fused path: 10 launches (was 16), zero concat, zero typecast, zero add!
            sh_h = ttnn.linear(ffn_in_bf16, self.sh_w1, dtype=ttnn.float32, program_config=self.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            k1_bufs["cr2_k"].run(sh_h, k1_bufs["su_in"], out_tile_offset=0)
            sh_h.deallocate(False)

            gd = ttnn.linear(shortcut_in_bf16, self.w_gd, dtype=ttnn.float32, program_config=self.pc_gd, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            k1_bufs["rf_k"].run(gd, self.router_biases_32_tt, k1_bufs["sel"], k1_bufs["rw"], k1_bufs["lat"])
            gd.deallocate(False)

            experts_m.run(k1_bufs["lat"], k1_bufs["sel"], k1_bufs["rw"], k1_bufs["h"], k1_bufs["out"])
            routed_lat = all_reduce_tp(
                k1_bufs["out"], num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False
            )
            k1_bufs["rnorm_k"].run([routed_lat, routed_lat, routed_lat], self.routed_norm_w, k1_bufs["su_in"], (1.0, 0.0, 0.0), out0_tile_offset=128 if self.rep_shared_bfp8 else 32)
            routed_lat.deallocate(False)

            comb = ttnn.linear(k1_bufs["su_in"], self.w_su, dtype=ttnn.float32, program_config=self.pc_su, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            if self.rep_shared_bfp8:
                return comb
            return all_reduce_tp(comb, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

        # Fallback non-S6 path (e.g. traced_runner without su_in)
        sh_h = ttnn.linear(ffn_in_bf16, self.sh_w1, dtype=ttnn.float32, program_config=self.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        sh_a = clamped_relu2_tt(sh_h, clamp_scale=self.clamp_scale, out_dtype=ttnn.bfloat16)
        sh_h.deallocate(True)
        sh_p = ttnn.linear(sh_a, self.sh_w2, dtype=ttnn.float32, program_config=self.pc_sh2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        sh_a.deallocate(True)

        lg = ttnn.linear(shortcut_in_bf16, self.gate_w, dtype=ttnn.float32, program_config=self.pc_gate, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        ttnn.sigmoid(lg, output_tensor=k1_bufs["scores"])
        lg.deallocate(True)
        ttnn.add(k1_bufs["scores"], self.router_biases_tt, output_tensor=k1_bufs["keys"])
        router_m.run(k1_bufs["keys"], k1_bufs["scores"], k1_bufs["sel"], k1_bufs["rw"])

        lat = ttnn.linear(shortcut_in_bf16, self.down_proj, dtype=ttnn.bfloat16, program_config=self.pc_down, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        experts_m.run(lat, k1_bufs["sel"], k1_bufs["rw"], k1_bufs["h"], k1_bufs["out"])
        lat.deallocate(True)

        routed_lat = all_reduce_tp(
            k1_bufs["out"], num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=False
        )
        routed_lat_n = exact_rmsnorm(routed_lat, self.routed_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16)
        routed_lat.deallocate(True)
        routed_out = ttnn.linear(routed_lat_n, self.up_proj, dtype=ttnn.float32, program_config=self.pc_up, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        routed_lat_n.deallocate(True)
        routed_q4 = ttnn.mul(routed_out, 0.25, memory_config=ttnn.L1_MEMORY_CONFIG)
        routed_out.deallocate(True)
        comb = ttnn.add(sh_p, routed_q4, memory_config=ttnn.L1_MEMORY_CONFIG)
        sh_p.deallocate(True)
        routed_q4.deallocate(True)
        return all_reduce_tp(comb, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def deallocate(self):
        for t in (self.sh_w1, self.sh_w2, self.gate_w, self.down_proj, self.routed_norm_w, self.up_proj, self.w_gd, self.w_su):
            if t is not None:
                t.deallocate(True)
        for t in self.exp_w1:
            t.deallocate(True)
        for t in self.exp_w2:
            t.deallocate(True)
        for t in (self.w1_bank, self.w2_bank, self.router_biases_tt, getattr(self, "router_biases_32_tt", None)):
            if t is not None:
                t.deallocate(True)
        if self.prefill_router_topk is not None:
            self.prefill_router_topk.deallocate()
