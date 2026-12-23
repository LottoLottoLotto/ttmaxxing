"""NemoChonk-Nano-95B MTP-3 Draft Head (CPU FP32 reference + 4-chip TP=4 TT implementation with K1 MoE).

Exact upstream specification:
  mistral-nemochonk-vllm/vllm/models/mistral/mistral_large5/nvidia/mtp.py:
    - Lines 104-118: MistralLarge5MTPInputProjection: cat([e, h], dim=-1) -> mtp_linear [6144 -> 3072]
    - Lines 165-192: MistralLarge5MTPDecoderLayer: single residual stream, NoPE DSA + Shortcut Latent MoE
    - Lines 276-297: MistralLarge5MTPModel.forward (norm_strategy='megatron'):
        e = rms_norm(tok_embeddings(tok), mtp_norm_e, eps)
        h = rms_norm(hidden_states, mtp_norm_h, eps)
        x = mtp_linear(cat([e, h], dim=-1))
        residual = x
        attn_out = mtp_dsa(rms_norm(x, mtp_layers.0.attention_norm, eps))
        residual = residual + attn_out
        ffn_out = mtp_moe(rms_norm(residual, ffn_norm), rms_norm(x, shortcut_moe_pre_norm))
        h_out = rms_norm(residual + ffn_out, mtp_norm, eps)
        logits = lm_head(h_out)
  - Target hidden_states fed into MTP is POST-final_norm (model.py:831).
  - For depth > 1, h_out (post-mtp_norm) feeds into the next draft step along with the drafted token.
  - MTP KV cache reset explicitly zeros/invalidates cache positions on request reset and rollback
    (P150 mtp_holes_REPORT.md lesson).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import ttnn

from nemochonk_ref import decode_mxfp4, rms_norm, sigmoid_bias_topk
from ttmx.kernels.d2_wide import NemoChonkWideRMSNorm
from ttmx.blocks.dsa import DSAStateTT
from ttmx.kernels.k1_moe import (
    NemoChonkBatchedExperts,
    NemoChonkTopKRouting,
    shuffle_for_banks,
    to_bank_sharded_bfp8,
)
from ttmx.kernels.sparse_kv_gather import run_sparse_kv_gather
from ttmx.blocks.ops import (
    all_gather_tp,
    all_reduce_tp,
    clamped_relu2_tt,
    col_mapper,
    exact_rmsnorm,
    make_1d_mcast_cfg,
    rep_mapper,
    row_mapper,
    to_norm_weight_fp32,
    to_weight_tile,
)


DRAFT_WINDOW = 2048  # rows a draft step can attend to at any position: the last ones of the context


def _clamped_relu2_ref(x: torch.Tensor, scale: float = 16.0) -> torch.Tensor:
    y = torch.relu(scale * torch.tanh(x.float() / scale))
    return y * y


class MTPHeadRef:
    """Pure PyTorch FP32 reference for NemoChonk MTP-3 draft head (mtp.py:165-297)."""

    def __init__(self, store, params: dict):
        self.store = store
        self.params = params
        self.eps = params["norm_eps"]
        self.clamp_scale = params["squared_relu_tanh_clamp_scale"]
        self.n_heads = params["n_heads"]          # 32
        self.head_dim = params["head_dim"]        # 128
        self.topk = params["moe"]["num_experts_per_tok"]  # 10
        self.routed_scale = params["moe"]["routed_scale"] # 3.16
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.emb_w = store.get("tok_embeddings.weight").float()
        self.lm_head_w = store.get("output.weight").float()
        self.norm_e = store.get("mtp_norm_e.weight").float()
        self.norm_h = store.get("mtp_norm_h.weight").float()
        self.mtp_linear = store.get("mtp_linear.weight").float()
        self.mtp_norm = store.get("mtp_norm.weight").float()

        p = "mtp_layers.0"
        self.attn_norm = store.get(f"{p}.attention_norm.weight").float()
        self.wq = store.get(f"{p}.attention.wq.weight").float()
        self.wk = store.get(f"{p}.attention.wk.weight").float()
        self.wv = store.get(f"{p}.attention.wv.weight").float()
        self.wo = store.get(f"{p}.attention.wo.weight").float()

        self.ffn_norm = store.get(f"{p}.ffn_norm.weight").float()
        self.sc_norm = store.get(f"{p}.shortcut_moe_pre_norm.weight").float()
        self.sh_w1 = store.get(f"{p}.shared_experts.w1.weight").float()
        self.sh_w2 = store.get(f"{p}.shared_experts.w2.weight").float()
        self.gate_w = store.get(f"{p}.gate.weight").float()
        self.router_biases = store.get(f"{p}.router_biases").float()
        self.down_proj = store.get(f"{p}.routed_expert_down_proj.weight").float()
        self.routed_norm = store.get(f"{p}.routed_expert_norm.weight").float()
        self.up_proj = store.get(f"{p}.routed_expert_up_proj.weight").float()

        self.k_cache: List[torch.Tensor] = []
        self.v_cache: List[torch.Tensor] = []

    def reset(self):
        self.k_cache = []
        self.v_cache = []

    def step(self, token_id: int, hidden_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one MTP step on (token_id, hidden_state [3072]). Returns (h_out [3072], logits [262144])."""
        e = rms_norm(self.emb_w[token_id].unsqueeze(0), self.norm_e, self.eps)
        h = rms_norm(hidden_state.float().unsqueeze(0), self.norm_h, self.eps)
        x = F.linear(torch.cat([e, h], dim=-1), self.mtp_linear)  # [1, 3072]

        residual = x
        shortcut_in = residual
        normed_attn = rms_norm(x, self.attn_norm, self.eps)

        q = F.linear(normed_attn, self.wq).view(self.n_heads, self.head_dim)  # [32, 128]
        k = F.linear(normed_attn, self.wk).view(1, self.head_dim)             # [1, 128]
        v = F.linear(normed_attn, self.wv).view(1, self.head_dim)             # [1, 128]
        self.k_cache.append(k)
        self.v_cache.append(v)
        K = torch.cat(self.k_cache, dim=0)  # [T, 128]
        V = torch.cat(self.v_cache, dim=0)  # [T, 128]
        scores = (q @ K.t()) * self.scale   # [32, T]
        probs = F.softmax(scores, dim=-1)
        attn_v = (probs @ V).reshape(1, self.n_heads * self.head_dim)
        attn_out = F.linear(attn_v, self.wo)  # [1, 3072]

        residual = residual + attn_out
        normed_ffn = rms_norm(residual, self.ffn_norm, self.eps)
        routed_in = rms_norm(shortcut_in, self.sc_norm, self.eps)

        # Shared expert
        sh_out = F.linear(_clamped_relu2_ref(F.linear(normed_ffn, self.sh_w1), self.clamp_scale), self.sh_w2)
        # Routed experts (on-demand decode from WeightStore)
        r_logits = F.linear(routed_in, self.gate_w)
        ids, rw = sigmoid_bias_topk(r_logits, self.router_biases, topk=self.topk, routed_scale=self.routed_scale)
        lat = F.linear(routed_in, self.down_proj)
        routed_lat = torch.zeros_like(lat)
        for k_i in range(self.topk):
            eid = int(ids[0, k_i].item())
            wv = float(rw[0, k_i].item())
            raw1 = self.store.get(f"mtp_layers.0.experts.{eid}.w1.weight")
            w1 = decode_mxfp4(raw1, self.store.get(f"mtp_layers.0.experts.{eid}.w1.weight_scale")) if raw1.dtype == torch.uint8 else raw1.float()
            raw2 = self.store.get(f"mtp_layers.0.experts.{eid}.w2.weight")
            w2 = decode_mxfp4(raw2, self.store.get(f"mtp_layers.0.experts.{eid}.w2.weight_scale")) if raw2.dtype == torch.uint8 else raw2.float()
            routed_lat += F.linear(_clamped_relu2_ref(F.linear(lat, w1), self.clamp_scale) * wv, w2)
        routed_normed = rms_norm(routed_lat, self.routed_norm, self.eps)
        routed_out = F.linear(routed_normed, self.up_proj)

        h_out = rms_norm(residual + routed_out + sh_out, self.mtp_norm, self.eps)
        logits = F.linear(h_out, self.lm_head_w)
        return h_out[0], logits[0]


class MTPHeadTT:
    """4-chip TP=4 on-device MTP-3 draft head using K1 MoE + exact FP32 MQA DSA."""

    def __init__(
        self,
        mesh_device,
        store,
        params: dict,
        cfgs: dict,
        emb_w,
        lm_head_w,
        pc_lm_head,
        k1_cache_dir: Optional[str] = "/home/ttuser/work/scratch/nemochonk_k1_cache",
        max_seq_len: int = 2048,
        use_bfp8: bool = False,
    ):
        self.md = mesh_device
        self.cfgs = cfgs
        self.rep = rep_mapper(mesh_device)
        self.eps = params["norm_eps"]
        self.clamp_scale = params["squared_relu_tanh_clamp_scale"]
        self.n_heads_local = params["n_heads"] // 4  # 4 heads/chip
        self.head_dim = params["head_dim"]           # 256
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.num_experts = params["moe"]["num_experts"]       # 512
        self.topk = params["moe"]["num_experts_per_tok"]      # 10
        self.routed_scale = params["moe"]["routed_scale"]     # 3.16
        self.max_seq_len = max_seq_len
        self.block_size = 64

        # Shared target embeddings & lm_head
        self.emb_w = emb_w
        self.lm_head_w = lm_head_w
        self.pc_lm_head = pc_lm_head

        dt = ttnn.bfloat8_b if use_bfp8 else ttnn.bfloat16
        # MTP input norms + projection (mtp_linear [3072, 6144] -> col/rep; split into 2x [3072, 3072]!)
        self.norm_e_w = to_norm_weight_fp32(mesh_device, store.get("mtp_norm_e.weight"))
        self.norm_h_w = to_norm_weight_fp32(mesh_device, store.get("mtp_norm_h.weight"))
        mtp_lin = store.get("mtp_linear.weight")  # [3072, 6144]
        self.mtp_lin_e = to_weight_tile(mesh_device, mtp_lin[:, :3072], shard="rep", dtype=dt)
        self.mtp_lin_h = to_weight_tile(mesh_device, mtp_lin[:, 3072:], shard="rep", dtype=dt)
        self.mtp_norm_w = to_norm_weight_fp32(mesh_device, store.get("mtp_norm.weight"))

        # MTP layer 0 DSA (TP=4: wq col, wk/wv rep, wo row)
        p = "mtp_layers.0"
        self.attn_norm_w = to_norm_weight_fp32(mesh_device, store.get(f"{p}.attention_norm.weight"))
        self.wq = to_weight_tile(mesh_device, store.get(f"{p}.attention.wq.weight"), shard="col", dtype=dt)
        self.wk = to_weight_tile(mesh_device, store.get(f"{p}.attention.wk.weight"), shard="rep", dtype=dt)
        self.wv = to_weight_tile(mesh_device, store.get(f"{p}.attention.wv.weight"), shard="rep", dtype=dt)
        self.wo = to_weight_tile(mesh_device, store.get(f"{p}.attention.wo.weight"), shard="row", dtype=dt)

        self.kv_sh_mem = ttnn.create_sharded_memory_config(
            shape=(32, self.head_dim),
            core_grid=ttnn.CoreGrid(x=1, y=1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.sdpa_pc_8x4 = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 4),
            q_chunk_size=32,
            k_chunk_size=64,
            exp_approx_mode=False,
        )

        # MTP layer 0 MoE (K1 + S6-MoE!)
        self.ffn_norm_w = to_norm_weight_fp32(mesh_device, store.get(f"{p}.ffn_norm.weight"))
        self.sc_norm_w = to_norm_weight_fp32(mesh_device, store.get(f"{p}.shortcut_moe_pre_norm.weight"))
        sh_w2_raw = store.get(f"{p}.shared_experts.w2.weight")
        gate_raw = store.get(f"{p}.gate.weight")
        down_raw = store.get(f"{p}.routed_expert_down_proj.weight")
        up_raw = store.get(f"{p}.routed_expert_up_proj.weight")
        rb_raw = store.get(f"{p}.router_biases").float()
        self.sh_w1 = to_weight_tile(mesh_device, store.get(f"{p}.shared_experts.w1.weight"), shard="col", dtype=dt)
        self.sh_w2 = to_weight_tile(mesh_device, sh_w2_raw, shard="row", dtype=dt)
        self.gate_w = to_weight_tile(mesh_device, gate_raw, shard="rep", dtype=dt)
        self.router_biases_tt = ttnn.from_torch(
            rb_raw.view(1, 1, 1, self.num_experts),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self.rep,
        )
        self.router_biases_32_tt = ttnn.from_torch(
            rb_raw.view(1, 1, 1, self.num_experts).expand(1, 1, 32, self.num_experts).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self.rep,
        )
        self.down_proj = to_weight_tile(mesh_device, down_raw, shard="rep", dtype=dt)
        self.routed_norm_w = to_norm_weight_fp32(mesh_device, store.get(f"{p}.routed_expert_norm.weight"))
        self.up_proj = to_weight_tile(mesh_device, up_raw, shard="rep", dtype=dt)
        self.up_proj_q4 = ttnn.mul(self.up_proj, 0.25)
        self.w_gd = to_weight_tile(mesh_device, torch.cat([gate_raw, down_raw], dim=0), shard="rep", dtype=dt)
        sh_w2_t = sh_w2_raw.t().to(torch.bfloat16)
        up_q4_t = (up_raw.float() * 0.25).t().to(torch.bfloat16)
        w_su_full = torch.cat([torch.cat([sh_w2_t[c * 1024 : (c + 1) * 1024], up_q4_t], dim=0) for c in range(4)], dim=0)
        self.w_su = ttnn.from_torch(
            w_su_full.reshape(1, 1, 4 * 1792, 3072).contiguous(),
            dtype=dt, layout=ttnn.TILE_LAYOUT,
            device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=row_mapper(mesh_device),
        )

        shard_col_mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=(None, 1), mesh_shape=tuple(mesh_device.shape))
        kc1 = f"{k1_cache_dir}/mtp0_k1_w1" if k1_cache_dir else None
        kc2 = f"{k1_cache_dir}/mtp0_k1_w2" if k1_cache_dir else None

        def _load_w1():
            w1_full = torch.empty((self.num_experts, 768, 4096), dtype=torch.float32)
            for e_idx in range(self.num_experts):
                raw = store.get(f"{p}.experts.{e_idx}.w1.weight")
                w = decode_mxfp4(raw, store.get(f"{p}.experts.{e_idx}.w1.weight_scale")) if raw.dtype == torch.uint8 else raw.float()
                w1_full[e_idx] = w.t()
            return torch.cat([shuffle_for_banks(w1_full[:, :, c * 1024 : (c + 1) * 1024], banks=8) for c in range(4)], dim=1)

        def _load_w2():
            w2_full = torch.empty((self.num_experts, 4096, 768), dtype=torch.float32)
            for e_idx in range(self.num_experts):
                raw = store.get(f"{p}.experts.{e_idx}.w2.weight")
                w = decode_mxfp4(raw, store.get(f"{p}.experts.{e_idx}.w2.weight_scale")) if raw.dtype == torch.uint8 else raw.float()
                w2_full[e_idx] = w.t()
            return torch.cat([shuffle_for_banks(w2_full[:, c * 1024 : (c + 1) * 1024, :], banks=8) for c in range(4)], dim=1)

        self.w1_bank = to_bank_sharded_bfp8(
            mesh_device, None, num_experts=self.num_experts, k_dim=768, n_local=1024,
            mesh_mapper=shard_col_mapper, cache_file_name=kc1, loader_fn=_load_w1,
        )
        self.w2_bank = to_bank_sharded_bfp8(
            mesh_device, None, num_experts=self.num_experts, k_dim=1024, n_local=768,
            mesh_mapper=shard_col_mapper, cache_file_name=kc2, loader_fn=_load_w2,
        )
        self.k1_router = NemoChonkTopKRouting(
            mesh_device, num_experts=self.num_experts, top_k=self.topk, rows=1, routed_scale=self.routed_scale
        )
        self.k1_experts = NemoChonkBatchedExperts(
            mesh_device, self.w1_bank, self.w2_bank,
            latent=768, intermediate=1024, num_experts=self.num_experts, top_k=self.topk,
            rows=1, up_splits=2, down_splits=1, out_fp32=True,
        )

        # 1D-mcast configs for M=1 (S8 tuned in0_block_w)
        self.pc_lin = make_1d_mcast_cfg(3072, 3072)
        self.pc_wq = make_1d_mcast_cfg(3072, 1024, in0_block_w=12)
        self.pc_wkv = make_1d_mcast_cfg(3072, 128, in0_block_w=12)
        self.pc_wo = make_1d_mcast_cfg(1024, 3072)
        self.pc_sh1 = make_1d_mcast_cfg(3072, 1024, in0_block_w=12)
        self.pc_sh2 = make_1d_mcast_cfg(1024, 3072)
        self.pc_gd = make_1d_mcast_cfg(3072, 1280, in0_block_w=8)
        self.pc_su = make_1d_mcast_cfg(1792, 3072)
        # D2 fused RMSNorm kernels for MTP FP32 residuals (cuts 20 stock norm launches -> 3!)
        self.d2_r1 = NemoChonkWideRMSNorm(mesh_device, dim=3072, rows=1, do_write=False, num_outs=1, eps=self.eps, out_fp32=False)
        self.d2_r2 = NemoChonkWideRMSNorm(mesh_device, dim=3072, rows=1, do_write=False, num_outs=2, eps=self.eps, out_fp32=False)
        self._mtp_n0 = ttnn.empty([1, 1, 1, 3072], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.L1_MEMORY_CONFIG)
        self._mtp_n1 = ttnn.empty([1, 1, 1, 3072], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.pc_gate = make_1d_mcast_cfg(3072, 512)
        self.pc_down = make_1d_mcast_cfg(3072, 768)
        self.pc_up = make_1d_mcast_cfg(768, 3072)

        # MTP paged KV cache
        num_blocks = (max_seq_len + self.block_size - 1) // self.block_size
        self.k_cache_paged = ttnn.from_torch(
            torch.zeros((num_blocks, 1, self.block_size, self.head_dim), dtype=torch.bfloat16),
            device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.v_cache_paged = ttnn.from_torch(
            torch.zeros((num_blocks, 1, self.block_size, self.head_dim), dtype=torch.bfloat16),
            device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.page_table = ttnn.from_torch(
            torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0),
            device=mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=self.rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._zero_kv_host = ttnn.from_torch(
            torch.zeros((num_blocks, 1, self.block_size, self.head_dim), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.rep,
        )
        self._kv_cap = num_blocks * self.block_size
        self.k_flat_host = torch.zeros((self._kv_cap, self.head_dim), dtype=torch.bfloat16)
        self.v_flat_host = torch.zeros((self._kv_cap, self.head_dim), dtype=torch.bfloat16)
        self._host_synced_len = 0

    def reset_state(self):
        """Reset MTP host-side metadata (causal mask masks all pos >= cur_pos; KV written on device)."""
        self._host_synced_len = 0

    def prompt_rows(self, tok_ids_next: list, h_in_bf16):
        """(K, V) [1, 1, rows, head_dim] for hidden states of a prompt and the tokens after them. Rows past them are padding."""
        C = len(tok_ids_next)
        h_rows = int(h_in_bf16.shape[2])
        h_src = h_in_bf16
        own_h = False
        # Pad tok_ids_next up to h_rows when h_rows is already on the prepared ladder (>= C)
        # so MTP prefill never triggers serve-time JIT compiles on awkward lengths (e.g. C=99 -> 128).
        if h_rows >= C and (h_rows % 32 == 0):
            C_run = h_rows
            if C_run > C:
                tok_ids_run = list(tok_ids_next) + [1] * (C_run - C)
            else:
                tok_ids_run = tok_ids_next
        else:
            C_run = C
            tok_ids_run = tok_ids_next
            if h_rows > C:
                h_src = ttnn.slice(h_in_bf16, [0, 0, 0, 0], [1, 1, C, 3072])
                own_h = True

        ids_tt = ttnn.from_torch(
            torch.tensor([tok_ids_run], dtype=torch.int32),
            device=self.md, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
        )
        rows = self.rows_of(ids_tt, h_src)
        ids_tt.deallocate(True)
        if own_h:
            h_src.deallocate(True)
        return rows

    def rows_of(self, ids_tt, h_src, linear=None):
        """(K, V) for the tokens [1, C] on the device and the hidden states [1, 1, C, 3072] before them."""
        cfg, C_run, linear = self.cfgs["hifi4_fp32"], int(ids_tt.shape[-1]), linear or ttnn.linear
        emb_sh = ttnn.embedding(ids_tt, self.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, C_run, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        e_norm = exact_rmsnorm(emb_bf16, self.norm_e_w, self.eps, out_dtype=ttnn.bfloat16)
        emb_bf16.deallocate(True)
        h_norm = exact_rmsnorm(h_src, self.norm_h_w, self.eps, out_dtype=ttnn.bfloat16)

        xe = linear(e_norm, self.mtp_lin_e, dtype=ttnn.float32, compute_kernel_config=cfg)
        e_norm.deallocate(True)
        xh = linear(h_norm, self.mtp_lin_h, dtype=ttnn.float32, compute_kernel_config=cfg)
        h_norm.deallocate(True)
        residual = ttnn.add(xe, xh)
        xe.deallocate(True); xh.deallocate(True)

        normed_attn = exact_rmsnorm(residual, self.attn_norm_w, self.eps, out_dtype=ttnn.bfloat16)
        residual.deallocate(True)
        k_chunk = linear(normed_attn, self.wk, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
        v_chunk = linear(normed_attn, self.wv, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
        normed_attn.deallocate(True)
        return k_chunk, v_chunk

    def prefill_kv_chunk(
        self,
        tok_ids_next: list,
        h_in_bf16,
        pos_start: int,
        sync_paged: bool = True,
    ) -> None:
        """100% on-device chunked MTP KV-cache prefill (ZERO host KV round-trip!).

        MTPHeadTT has no recurrent state; its only cross-position state is (k_cache_paged, v_cache_paged),
        which depends only on (tok_ids[p+1], target_h_norm[p]) through the input norms + mtp_linear + attn_norm + wk/wv.
        """
        C = len(tok_ids_next)
        if C == 0:
            return
        pos_end = pos_start + C
        if pos_end > self._kv_cap:
            raise ValueError(f"MTP prefill pos_end={pos_end} exceeds kv_cap={self._kv_cap}")

        from ttmx.kernels.kv_tile_copy import copy_tiles_to_paged_kv

        k_chunk, v_chunk = self.prompt_rows(tok_ids_next, h_in_bf16)

        # Write directly into k_cache_paged / v_cache_paged on device (ZERO D2H/H2D!)
        if pos_start % 32 == 0:
            # TILE_LAYOUT already pads k_chunk/v_chunk height to C_pad = ceil(C/32)*32;
            # positions >= pos_end are masked out and overwritten by subsequent step_mtp.
            C_pad = ((C + 31) // 32) * 32
            copy_tiles_to_paged_kv(k_chunk, self.k_cache_paged, pos0=pos_start, C=C_pad, head_dim=self.head_dim)
            copy_tiles_to_paged_kv(v_chunk, self.v_cache_paged, pos0=pos_start, C=C_pad, head_dim=self.head_dim)
        else:
            lead = min((32 - (pos_start % 32)) % 32, C)
            mid = ((C - lead) // 32) * 32
            tail_start = lead + mid

            def _update_row(r_i: int):
                kr = ttnn.slice(k_chunk, [0, 0, r_i, 0], [1, 1, r_i + 1, self.head_dim])
                vr = ttnn.slice(v_chunk, [0, 0, r_i, 0], [1, 1, r_i + 1, self.head_dim])
                k_sh = ttnn.to_memory_config(kr, self.kv_sh_mem)
                v_sh = ttnn.to_memory_config(vr, self.kv_sh_mem)
                kr.deallocate(True); vr.deallocate(True)
                pt = ttnn.from_torch(
                    torch.tensor([pos_start + r_i], dtype=torch.int32),
                    device=self.md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep,
                )
                ttnn.experimental.paged_update_cache(self.k_cache_paged, k_sh, update_idxs_tensor=pt, page_table=self.page_table)
                ttnn.experimental.paged_update_cache(self.v_cache_paged, v_sh, update_idxs_tensor=pt, page_table=self.page_table)
                k_sh.deallocate(True); v_sh.deallocate(True); pt.deallocate(True)

            for r_i in range(lead):
                _update_row(r_i)
            if mid > 0:
                km = ttnn.slice(k_chunk, [0, 0, lead, 0], [1, 1, lead + mid, self.head_dim])
                vm = ttnn.slice(v_chunk, [0, 0, lead, 0], [1, 1, lead + mid, self.head_dim])
                copy_tiles_to_paged_kv(km, self.k_cache_paged, pos0=pos_start + lead, C=mid, head_dim=self.head_dim)
                copy_tiles_to_paged_kv(vm, self.v_cache_paged, pos0=pos_start + lead, C=mid, head_dim=self.head_dim)
                km.deallocate(True); vm.deallocate(True)
            for r_i in range(tail_start, C):
                _update_row(r_i)

        k_chunk.deallocate(True); v_chunk.deallocate(True)
        self._host_synced_len = pos_end

    def forward_kv_only_inplace(self, tok_id_buf, h_in_buf, pos_buf):
        """Traced MTP KV-only update for prompt prefill (~0.25 ms vs ~3.5 ms: skips attn, MoE, lm_head!)."""
        cfg = self.cfgs["hifi4_fp32"]
        emb_sh = ttnn.embedding(tok_id_buf, self.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        e_norm = exact_rmsnorm(emb_bf16, self.norm_e_w, self.eps, out_dtype=ttnn.bfloat16)
        emb_bf16.deallocate(True)
        h_norm = exact_rmsnorm(h_in_buf, self.norm_h_w, self.eps, out_dtype=ttnn.bfloat16)

        xe = ttnn.linear(e_norm, self.mtp_lin_e, dtype=ttnn.float32, program_config=self.pc_lin, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        e_norm.deallocate(True)
        xh = ttnn.linear(h_norm, self.mtp_lin_h, dtype=ttnn.float32, program_config=self.pc_lin, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        h_norm.deallocate(True)
        residual = ttnn.add(xe, xh, memory_config=ttnn.L1_MEMORY_CONFIG)
        xe.deallocate(True); xh.deallocate(True)

        self.d2_r1.run([residual, residual, residual], self.attn_norm_w, self._mtp_n0, (1.0, 0.0, 0.0))
        residual.deallocate(False)
        normed_attn = self._mtp_n0

        k_tok = ttnn.linear(normed_attn, self.wk, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        v_tok = ttnn.linear(normed_attn, self.wv, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        k_sh = ttnn.to_memory_config(k_tok, self.kv_sh_mem)
        v_sh = ttnn.to_memory_config(v_tok, self.kv_sh_mem)
        k_tok.deallocate(True); v_tok.deallocate(True)
        ttnn.experimental.paged_update_cache(self.k_cache_paged, k_sh, update_idxs_tensor=pos_buf, page_table=self.page_table)
        ttnn.experimental.paged_update_cache(self.v_cache_paged, v_sh, update_idxs_tensor=pos_buf, page_table=self.page_table)
        k_sh.deallocate(True); v_sh.deallocate(True)

    def forward_step_inplace(
        self,
        tok_id_buf,
        h_in_buf,
        pos_buf,
        mask_buf,
        k1_bufs: dict,
        h_out_buf,
        logits_out_buf,
        argmax_idx_buf,
        argmax_val_buf,
        kv_len_limit: Optional[int] = None,
        use_paged_sdpa: bool = False,
        window: Optional[Dict[str, object]] = None,
    ):
        """Single traced MTP step: (tok_id_buf, h_in_buf) -> updates h_out_buf, logits_out_buf, argmax_*.

        With `window` (see `alloc_window`) it attends to the last `DRAFT_WINDOW` rows, like the draft head of a batch, and
        costs the same at every position. Otherwise to the first `kv_len_limit` rows, under `mask_buf`."""
        cfg = self.cfgs["hifi4_fp32"]

        # 1. Embedding + megatron input norms + mtp_linear
        emb_sh = ttnn.embedding(tok_id_buf, self.emb_w, layout=ttnn.TILE_LAYOUT)
        emb_4d = ttnn.reshape(emb_sh, (1, 1, 1, 768)); emb_sh.deallocate(False)
        emb_bf16 = all_gather_tp(emb_4d, dim=3)
        e_norm = exact_rmsnorm(emb_bf16, self.norm_e_w, self.eps, out_dtype=ttnn.bfloat16)
        emb_bf16.deallocate(True)
        h_norm = exact_rmsnorm(h_in_buf, self.norm_h_w, self.eps, out_dtype=ttnn.bfloat16)

        xe = ttnn.linear(e_norm, self.mtp_lin_e, dtype=ttnn.float32, program_config=self.pc_lin, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        e_norm.deallocate(True)
        xh = ttnn.linear(h_norm, self.mtp_lin_h, dtype=ttnn.float32, program_config=self.pc_lin, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        h_norm.deallocate(True)
        residual = ttnn.add(xe, xh, memory_config=ttnn.L1_MEMORY_CONFIG)
        xe.deallocate(True); xh.deallocate(True)

        # 2. MTP DSA layer (NoPE, exact FP32 MQA; 1-launch D2 dual RMSNorm!)
        self.d2_r2.run(
            [residual, residual, residual], self.attn_norm_w, self._mtp_n0, (1.0, 0.0, 0.0),
            w1=self.sc_norm_w, out1=self._mtp_n1, r1_facs=(1.0, 0.0, 0.0),
        )
        normed_attn = self._mtp_n0
        routed_in = self._mtp_n1

        q_flat = ttnn.linear(normed_attn, self.wq, dtype=ttnn.bfloat16 if use_paged_sdpa else ttnn.float32, program_config=self.pc_wq, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
        k_tok = ttnn.linear(normed_attn, self.wk, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        v_tok = ttnn.linear(normed_attn, self.wv, dtype=ttnn.bfloat16, program_config=self.pc_wkv, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)

        k_sh = ttnn.to_memory_config(k_tok, self.kv_sh_mem)
        v_sh = ttnn.to_memory_config(v_tok, self.kv_sh_mem)
        k_tok.deallocate(True); v_tok.deallocate(True)
        ttnn.experimental.paged_update_cache(self.k_cache_paged, k_sh, update_idxs_tensor=pos_buf, page_table=self.page_table)
        ttnn.experimental.paged_update_cache(self.v_cache_paged, v_sh, update_idxs_tensor=pos_buf, page_table=self.page_table)
        k_sh.deallocate(True); v_sh.deallocate(True)

        q_4h = ttnn.reshape(q_flat, (1, 1, self.n_heads_local, self.head_dim)); q_flat.deallocate(False)
        if use_paged_sdpa:
            o_4h = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_4h, self.k_cache_paged, self.v_cache_paged,
                cur_pos_tensor=pos_buf, page_table_tensor=self.page_table,
                scale=self.scale, program_config=self.sdpa_pc_8x4, compute_kernel_config=cfg,
            )
            q_4h.deallocate(True)
        else:
            max_len = self.k_cache_paged.shape[0] * self.block_size
            k2 = ttnn.reshape(self.k_cache_paged, (1, 1, max_len, self.head_dim)) if window is None else None
            v2 = ttnn.reshape(self.v_cache_paged, (1, 1, max_len, self.head_dim)) if window is None else None
            if window is not None:
                run_sparse_kv_gather(
                    self.k_cache_paged, self.v_cache_paged, pos_buf, pos_buf, self.page_table, window["k"], window["v"], window["mask"],
                    B=1, K=DRAFT_WINDOW, direct_pos=True, window=True)
                k_use, v_use, mask_buf, own_kv_use = window["k"], window["v"], window["mask"], False
            elif kv_len_limit is not None and kv_len_limit < max_len:
                k_use = ttnn.slice(k2, [0, 0, 0, 0], [1, 1, kv_len_limit, self.head_dim])
                v_use = ttnn.slice(v2, [0, 0, 0, 0], [1, 1, kv_len_limit, self.head_dim])
                k2.deallocate(False); v2.deallocate(False)
                own_kv_use = True
            else:
                k_use, v_use, own_kv_use = k2, v2, False
            kt = ttnn.transpose(k_use, -2, -1)
            if own_kv_use:
                k_use.deallocate(True)
            sc = ttnn.matmul(q_4h, kt, dtype=ttnn.float32, compute_kernel_config=cfg)
            q_4h.deallocate(True); kt.deallocate(True)
            scs = ttnn.mul(sc, self.scale); sc.deallocate(True)
            scm = ttnn.add(scs, mask_buf); scs.deallocate(True)
            pr = ttnn.softmax(scm, dim=-1); scm.deallocate(True)
            o_4h_f = ttnn.matmul(pr, v_use, dtype=ttnn.float32, compute_kernel_config=cfg)
            pr.deallocate(True)
            if own_kv_use:
                v_use.deallocate(True)
            o_4h = ttnn.typecast(o_4h_f, ttnn.bfloat16); o_4h_f.deallocate(True)
        o_flat = ttnn.reshape(o_4h, (1, 1, 1, self.n_heads_local * self.head_dim)); o_4h.deallocate(False)
        y_p = ttnn.linear(o_flat, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        o_flat.deallocate(True)
        attn_out = all_reduce_tp(y_p, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

        res2 = ttnn.add(residual, attn_out, memory_config=ttnn.L1_MEMORY_CONFIG)
        residual.deallocate(True); attn_out.deallocate(True)

        # 3. MTP S6-MoE / K1 MoE layer (1-launch D2 RMSNorm!)
        self.d2_r1.run([res2, res2, res2], self.ffn_norm_w, self._mtp_n0, (1.0, 0.0, 0.0))
        normed_ffn = self._mtp_n0
        if "rf_k" in k1_bufs and "su_in" in k1_bufs:
            sh_h = ttnn.linear(normed_ffn, self.sh_w1, dtype=ttnn.float32, program_config=self.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            k1_bufs["cr2_k"].run(sh_h, k1_bufs["su_in"], out_tile_offset=0)
            sh_h.deallocate(False)
            gd = ttnn.linear(routed_in, self.w_gd, dtype=ttnn.float32, program_config=self.pc_gd, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            k1_bufs["rf_k"].run(gd, self.router_biases_32_tt, k1_bufs["sel"], k1_bufs["rw"], k1_bufs["lat"])
            gd.deallocate(False)
            self.k1_experts.run(k1_bufs["lat"], k1_bufs["sel"], k1_bufs["rw"], k1_bufs["h"], k1_bufs["out"])
            routed_lat = ttnn.all_reduce(
                k1_bufs["out"], cluster_axis=1, num_links=1, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG
            )
            k1_bufs["rnorm_k"].run([routed_lat, routed_lat, routed_lat], self.routed_norm_w, k1_bufs["su_in"], (1.0, 0.0, 0.0), out0_tile_offset=32)
            routed_lat.deallocate(False)
            comb = ttnn.linear(k1_bufs["su_in"], self.w_su, dtype=ttnn.float32, program_config=self.pc_su, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            ffn_out = all_reduce_tp(comb, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
        else:
            sh_h = ttnn.linear(normed_ffn, self.sh_w1, dtype=ttnn.float32, program_config=self.pc_sh1, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            sh_a = clamped_relu2_tt(sh_h, clamp_scale=self.clamp_scale, out_dtype=ttnn.bfloat16); sh_h.deallocate(True)
            sh_p = ttnn.linear(sh_a, self.sh_w2, dtype=ttnn.float32, program_config=self.pc_sh2, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            sh_a.deallocate(True)
            lg = ttnn.linear(routed_in, self.gate_w, dtype=ttnn.float32, program_config=self.pc_gate, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            ttnn.sigmoid(lg, output_tensor=k1_bufs["scores"]); lg.deallocate(True)
            ttnn.add(k1_bufs["scores"], self.router_biases_tt, output_tensor=k1_bufs["keys"])
            self.k1_router.run(k1_bufs["keys"], k1_bufs["scores"], k1_bufs["sel"], k1_bufs["rw"])
            lat = ttnn.linear(routed_in, self.down_proj, dtype=ttnn.bfloat16, program_config=self.pc_down, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            self.k1_experts.run(lat, k1_bufs["sel"], k1_bufs["rw"], k1_bufs["h"], k1_bufs["out"])
            lat.deallocate(True)
            routed_lat = ttnn.all_reduce(
                k1_bufs["out"], cluster_axis=1, num_links=1, topology=ttnn.Topology.Ring, memory_config=ttnn.L1_MEMORY_CONFIG
            )
            routed_lat_n = exact_rmsnorm(routed_lat, self.routed_norm_w, self.eps, out_dtype=ttnn.bfloat16)
            routed_lat.deallocate(True)
            routed_q4 = ttnn.linear(routed_lat_n, self.up_proj_q4, dtype=ttnn.float32, program_config=self.pc_up, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
            routed_lat_n.deallocate(True)
            comb = ttnn.add(sh_p, routed_q4, memory_config=ttnn.L1_MEMORY_CONFIG)
            sh_p.deallocate(True); routed_q4.deallocate(True)
            ffn_out = all_reduce_tp(comb, num_links=1, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
        res3 = ttnn.add(res2, ffn_out, memory_config=ttnn.L1_MEMORY_CONFIG)
        res2.deallocate(True); ffn_out.deallocate(True)

        # 4. mtp_norm (1-launch D2!) -> h_out_buf + shared lm_head -> argmax
        self.d2_r1.run([res3, res3, res3], self.mtp_norm_w, h_out_buf, (1.0, 0.0, 0.0))
        res3.deallocate(False)

        lg_sh = ttnn.linear(
            h_out_buf, self.lm_head_w, dtype=ttnn.float32,
            program_config=self.pc_lm_head, compute_kernel_config=cfg,
        )
        if "am_k" in k1_bufs and "mtp_am_out" in k1_bufs:
            k1_bufs["am_k"].run(lg_sh, k1_bufs["mtp_am_out"])
            lg_sh.deallocate(False)
        else:
            ttnn.copy(lg_sh, logits_out_buf)
            am = ttnn.argmax(lg_sh, dim=-1, keepdim=True)
            mv = ttnn.max(lg_sh, dim=-1, keepdim=True)
            lg_sh.deallocate(True)
            ttnn.copy(am, argmax_idx_buf); am.deallocate(True)
            ttnn.copy(mv, argmax_val_buf); mv.deallocate(True)

    def alloc_window(self) -> Dict[str, object]:
        """Buffers for the rows that a windowed step attends to."""
        zeros = lambda shape, kind, dtype: ttnn.from_torch(
            torch.zeros(shape, dtype=kind), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.md, mesh_mapper=rep_mapper(self.md),
            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rows = (1, 1, DRAFT_WINDOW, self.head_dim)
        return {"k": zeros(rows, torch.bfloat16, ttnn.bfloat16), "v": zeros(rows, torch.bfloat16, ttnn.bfloat16),
                "mask": zeros((1, 1, 1, DRAFT_WINDOW), torch.float32, ttnn.float32)}

    def deallocate(self):
        for t in (
            self.norm_e_w, self.norm_h_w, self.mtp_lin_e, self.mtp_lin_h, self.mtp_norm_w,
            self.attn_norm_w, self.wq, self.wk, self.wv, self.wo,
            self.ffn_norm_w, self.sc_norm_w, self.sh_w1, self.sh_w2, self.gate_w,
            self.router_biases_tt, self.down_proj, self.routed_norm_w, self.up_proj, self.up_proj_q4,
            self.w1_bank, self.w2_bank, self.k_cache_paged, self.v_cache_paged, self.page_table,
        ):
            t.deallocate(True)
