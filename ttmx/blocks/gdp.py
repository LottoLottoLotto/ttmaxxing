"""Stock-ttnn-only GDP (Gated DeltaProduct) recurrent layer for NemoChonk-Nano-95B on 2x P300c (TP=4).

Exact architecture per mistral-nemochonk-vllm (gdp.py:121-139, 792-798, 930-970, 1314):
  - 24 heads total -> 6 heads/chip (TP=4), qk_head_dim=128, v_head_dim=64, num_householder=3
  - Causal depthwise conv1d (k=4) + SiLU on q, k, v
  - L2-normalize q (scaled by 1/sqrt(128)) and k (eps=1e-6)
  - Decay g = -exp(A_log) * softplus(decay + dt_bias) applied on Householder step 0 only (FP32)
  - 3 Householder updates on FP32 state S [1, 6, 128, 64]; readout on step 2 only
  - RMSNormGated (group_size=64, norm_before_gate=False, activation="silu"): gate FIRST, then per-head RMSNorm
  - wo [384, 3072]/chip -> all_reduce_tp
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import ttnn

from ttmx.kernels.kv_tile_copy import copy_rows_of_tiles
from ttmx.kernels.k2_gdp import (
    NemoChonkGDPConv,
    NemoChonkGDPConvL2,
    NemoChonkGDPFusedRecurrence,
    NemoChonkGDPRecurrence,
    NemoChonkGDPSuper,
    pack_conv_weights_for_k2,
)
from ttmx.blocks.ops import (
    activation,
    all_reduce_tp,
    col_mapper,
    env_flag,
    exact_rmsnorm,
    make_1d_mcast_cfg,
    rep_mapper,
    safe_reshape_tile,
    safe_sum_last_dim_fp32,
    to_norm_weight_fp32,
    to_weight_tile,
)


def _fuse_tp_projs(weights: List[torch.Tensor], tp: int = 4, pad_each_to: Optional[int] = None) -> torch.Tensor:
    """Interleave-fuse multiple [out_i, in] weights per TP chip so each chip gets [sum(out_i/tp), in]."""
    parts = []
    for c in range(tp):
        for w in weights:
            chunk = w.shape[0] // tp
            sl = w[c * chunk : (c + 1) * chunk, :]
            if pad_each_to is not None and chunk < pad_each_to:
                sl = torch.cat([sl, torch.zeros((pad_each_to - chunk, w.shape[1]), dtype=w.dtype)], dim=0)
            parts.append(sl)
    return torch.cat(parts, dim=0)


def _pad_tp_cols(w_2d: torch.Tensor, tp: int = 4, pad_to: int = 32) -> torch.Tensor:
    """Shard [out, in] into tp chunks along dim 0, pad each chunk's out-dim to pad_to, re-concat -> [tp*pad_to, in]."""
    out_dim, in_dim = w_2d.shape
    assert out_dim % tp == 0
    chunk = out_dim // tp
    assert chunk <= pad_to
    parts = []
    for c in range(tp):
        sl = w_2d[c * chunk : (c + 1) * chunk, :]
        if chunk < pad_to:
            pad = torch.zeros((pad_to - chunk, in_dim), dtype=w_2d.dtype)
            sl = torch.cat([sl, pad], dim=0)
        parts.append(sl)
    return torch.cat(parts, dim=0)


def _shard_1d_to_heads_fp32(mesh_device, vec_1d: torch.Tensor, tp: int = 4):
    """Upload [H] FP32 vector sharded across tp chips as [1, H/tp, 1, 1] FP32 TILE_LAYOUT."""
    H = vec_1d.shape[0]
    assert H % tp == 0
    v4 = vec_1d.to(torch.float32).reshape(1, H, 1, 1)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, 1))
    return ttnn.from_torch(
        v4,
        device=mesh_device,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=mapper,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _upload_conv_weights(mesh_device, w_ck: torch.Tensor) -> List:
    """Upload conv1d weight [C, K=4] as K tensors each [1, 1, 1, C/4] FP32 TILE_LAYOUT (col-sharded)."""
    K = w_ck.shape[1]
    out = []
    for k in range(K):
        wk = w_ck[:, k].to(torch.float32).reshape(1, 1, 1, -1)
        out.append(
            ttnn.from_torch(
                wk,
                device=mesh_device,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=col_mapper(mesh_device),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
    return out


def _l2_normalize_fp32(x, eps: float = 1e-6, scale: float = 1.0, cfg=None):
    """Exact PyTorch F.normalize(x, p=2, dim=-1, eps=1e-6) * scale in FP32 (collision-safe)."""
    if cfg is not None and x.shape[-2] >= 64 and (x.shape[-2] % 32 == 0):
        D = int(x.shape[-1])
        # rms_norm(x, eps^2/D) = sqrt(D) * x / sqrt(sum(x^2) + eps^2) -> 2 ops instead of 8!
        u = ttnn.rms_norm(x, epsilon=(eps * eps) / float(D), compute_kernel_config=cfg)
        out = ttnn.mul(u, scale * (float(D) ** -0.5))
        u.deallocate(True)
        return out
    sq = ttnn.mul(x, x)
    s = safe_sum_last_dim_fp32(sq, scale=1.0)
    sq.deallocate(True)
    n = ttnn.sqrt(s)
    s.deallocate(True)
    n_clamped = ttnn.maximum(n, eps)
    n.deallocate(True)
    inv_n = ttnn.reciprocal(n_clamped)
    n_clamped.deallocate(True)
    if scale != 1.0:
        inv_n_s = ttnn.mul(inv_n, scale)
        inv_n.deallocate(True)
        inv_n = inv_n_s
    out = ttnn.mul(x, inv_n)
    inv_n.deallocate(True)
    return out


def _l2_normalize_unscaled(x, eps: float, scale: float, cfg) -> Tuple[object, float]:
    """`_l2_normalize_fp32` for M >= 64 without its last multiply: returns (tensor, factor still to apply)."""
    D = int(x.shape[-1])
    return ttnn.rms_norm(x, epsilon=(eps * eps) / float(D), compute_kernel_config=cfg), scale * (float(D) ** -0.5)


def _split_heads(x, heads: int):
    """[1, 1, M, heads * D] -> [1, heads, M, D] by moving whole tiles (D is a multiple of 32)."""
    return ttnn.experimental.nlp_create_qkv_heads(x, num_heads=heads, num_kv_heads=0, transpose_k_heads=False)[0]


@dataclass
class GDPStateTT:
    conv_q: List  # 3 tensors [1, 1, 1, 768] FP32
    conv_k: List  # 3 tensors [1, 1, 1, 2304] FP32
    conv_v: List  # 3 tensors [1, 1, 1, 1152] FP32
    S: object     # [1, 6, 128, 64] FP32
    conv_packed: Optional[object] = None  # [1, 6, 96, 32] FP32 for K2/K3 fused conv1d
    conv_tail3_rm: Optional[object] = None  # [1, 1, 3, 4224] FP32 RM for parallel chunked prefill conv1d
    pos: int = 0  # number of tokens processed into this state (guards parallel conv1d when conv_tail3_rm is None)

    def deallocate(self):
        for lst in (self.conv_q, self.conv_k, self.conv_v):
            for t in lst:
                t.deallocate(True)
        self.S.deallocate(True)
        if self.conv_packed is not None:
            self.conv_packed.deallocate(True)
        if self.conv_tail3_rm is not None:
            self.conv_tail3_rm.deallocate(True)
            self.conv_tail3_rm = None


class GDPLayerTT:
    """Single NemoChonk GDP recurrent layer on 1x4 P300x2 mesh (TP=4, 6 heads/chip)."""

    def __init__(self, mesh_device, store, layer_idx: int, params: dict, cfgs: dict, bfp8_classes: Optional[set] = None):
        self.md = mesh_device
        self.idx = layer_idx
        self.cfgs = cfgs
        self.bfp8_classes = bfp8_classes or set()
        self.norm_eps = params["norm_eps"]
        gdp = params["gdp"]
        self.H_total = gdp["n_qk_heads"]  # 24
        self.H = self.H_total // 4        # 6
        self.Dk = gdp["qk_head_dim"]      # 128
        self.Dv = gdp["v_head_dim"]       # 64
        self.Nh = gdp["num_householder"]  # 3
        self.q_scale = self.Dk ** -0.5

        p = f"layers.{layer_idx}.attention"
        # Fused projections (BF16 exact, 11x10 1D-mcast):
        #   wqkvg: [3072, 768+2304+1152+384 = 4608]/chip (1 launch instead of 4!)
        #   w_db : [3072, 32+32 = 64]/chip (1 launch instead of 2!)
        wqkvg_h = _fuse_tp_projs(
            [
                store.get(f"{p}.wq.weight"),
                store.get(f"{p}.wk.weight"),
                store.get(f"{p}.wv.weight"),
                store.get(f"{p}.wo_gate.weight"),
            ],
            tp=4,
        )
        w_db_h = _fuse_tp_projs(
            [store.get(f"{p}.w_decay.weight"), store.get(f"{p}.w_beta.weight")],
            tp=4,
            pad_each_to=32,
        )
        dt_qkv = ttnn.bfloat8_b if "gdp_qkvgdb" in self.bfp8_classes else ttnn.bfloat16
        dt_wo = ttnn.bfloat8_b if "gdp_wo" in self.bfp8_classes else ttnn.bfloat16
        self.wqkvg = to_weight_tile(mesh_device, wqkvg_h, shard="col", dtype=dt_qkv)
        self.w_db = to_weight_tile(mesh_device, w_db_h, shard="col", dtype=dt_qkv)
        wqkvgdb_h = torch.cat(
            [torch.cat([wqkvg_h[c * 4608 : (c + 1) * 4608], w_db_h[c * 64 : (c + 1) * 64]], dim=0) for c in range(4)],
            dim=0,
        )
        self.wqkvgdb = to_weight_tile(mesh_device, wqkvgdb_h, shard="col", dtype=dt_qkv)
        self.wo = to_weight_tile(mesh_device, store.get(f"{p}.wo.weight"), shard="row", dtype=dt_wo)
        self.pc_qkvg = make_1d_mcast_cfg(3072, 4608, in0_block_w=4 if dt_qkv == ttnn.bfloat8_b else 2)
        self.pc_db = make_1d_mcast_cfg(3072, 64)
        self.pc_qkvgdb = make_1d_mcast_cfg(3072, 4672, in0_block_w=4 if dt_qkv == ttnn.bfloat8_b else 2)
        self.pc_wo = make_1d_mcast_cfg(384, 3072, in0_block_w=6 if dt_wo == ttnn.bfloat8_b else 2)

        # Conv1d weights [C, 4] -> 4 tensors of [1, 1, 1, C/4] FP32
        self.q_conv = _upload_conv_weights(mesh_device, store.get(f"{p}.q_conv1d.weight"))
        self.k_conv = _upload_conv_weights(mesh_device, store.get(f"{p}.k_conv1d.weight"))
        self.v_conv = _upload_conv_weights(mesh_device, store.get(f"{p}.v_conv1d.weight"))
        self.qkv_conv_4 = [ttnn.typecast(ttnn.concat([self.q_conv[k], self.k_conv[k], self.v_conv[k]], dim=3), ttnn.bfloat16) for k in range(4)]
        self._conv32_dummy = None

        # Decay params: precompute -exp(A_log) [1, 6, 1, 1] and dt_bias [1, 6, 1, 1] FP32
        neg_exp_A = -torch.exp(store.get(f"{p}.decay.A_log").float())
        dt_bias = store.get(f"{p}.decay.dt_bias").float()
        self.neg_exp_A = _shard_1d_to_heads_fp32(mesh_device, neg_exp_A, tp=4)
        self.dt_bias = _shard_1d_to_heads_fp32(mesh_device, dt_bias, tp=4)

        # D3-GDP packed per-chip [1, 1, 32, 32] FP32 db_params (row 0 = dt_bias[0..5], row 1 = neg_exp_A[0..5])
        dbp_full = torch.zeros((1, 4, 32, 32), dtype=torch.float32)
        for c in range(4):
            dbp_full[0, c, 0, : self.H] = dt_bias[c * self.H : (c + 1) * self.H]
            dbp_full[0, c, 1, : self.H] = neg_exp_A[c * self.H : (c + 1) * self.H]
        mapper_h = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, 1))
        self.db_params_tt = ttnn.from_torch(
            dbp_full,
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper_h,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # o_norm weight [1536] -> per-chip [1, 6, 1, 64] FP32
        o_norm_w = store.get(f"{p}.o_norm.weight").float().reshape(1, self.H_total, 1, self.Dv)
        self.o_norm_w = ttnn.from_torch(
            o_norm_w,
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper_h,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # Packed K2/K3 conv weights: [1, 24, 128, 32] sharded across heads -> [1, 6, 128, 32] FP32/chip
        cw_packed = pack_conv_weights_for_k2(
            store.get(f"{p}.q_conv1d.weight"),
            store.get(f"{p}.k_conv1d.weight"),
            store.get(f"{p}.v_conv1d.weight"),
            num_heads_total=self.H_total, dk=self.Dk, dv=self.Dv, nh=self.Nh,
        )
        self.conv_w_k2 = ttnn.from_torch(
            cw_packed,
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper_h,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._k2_kernels: dict[tuple[int, bool], NemoChonkGDPRecurrence] = {}
        self._k2_conv_kernels: dict[tuple[int, bool], NemoChonkGDPConv] = {}
        self._d3_conv_kernels: dict[tuple[int, bool], NemoChonkGDPConvL2] = {}
        self._d3_rec_kernels: dict[tuple[int, bool], NemoChonkGDPFusedRecurrence] = {}
        self._s6_super_kernels: dict[tuple[int, bool], NemoChonkGDPSuper] = {}

    def get_s6_super(self, steps: int, save_snaps: bool = False) -> NemoChonkGDPSuper:
        key = (steps, bool(save_snaps and steps > 1))
        if key not in self._s6_super_kernels:
            self._s6_super_kernels[key] = NemoChonkGDPSuper(
                self.md, num_heads=self.H, d_k=self.Dk, d_v=self.Dv, num_householder=self.Nh,
                steps=steps, qkvg_col_tiles=146, gate_col_tile0=132, db_col_tile0=144,
                save_snaps=key[1], l2_eps=1e-6, norm_eps=self.norm_eps,
            )
        return self._s6_super_kernels[key]

    def get_d3_conv(self, steps: int, save_snaps: bool = False) -> NemoChonkGDPConvL2:
        key = (steps, bool(save_snaps and steps > 1))
        if key not in self._d3_conv_kernels:
            self._d3_conv_kernels[key] = NemoChonkGDPConvL2(
                self.md, num_heads=self.H, dk=self.Dk, dv=self.Dv, nh=self.Nh,
                steps=steps, save_snaps=key[1], q_scale=self.q_scale, l2_eps=1e-6,
                qkvg_col_tiles=146,
            )
        return self._d3_conv_kernels[key]

    def get_d3_rec(self, steps: int, save_snaps: bool = False) -> NemoChonkGDPFusedRecurrence:
        key = (steps, bool(save_snaps and steps > 1))
        if key not in self._d3_rec_kernels:
            self._d3_rec_kernels[key] = NemoChonkGDPFusedRecurrence(
                self.md, num_heads=self.H, dk=self.Dk, dv=self.Dv, nh=self.Nh,
                steps=steps, save_snaps=key[1], norm_eps=self.norm_eps,
                qkvg_col_tiles=146, db_col_tile0=144,
            )
        return self._d3_rec_kernels[key]

    def get_k2(self, steps: int, save_snaps: bool = False) -> NemoChonkGDPRecurrence:
        key = (steps, bool(save_snaps and steps > 1))
        if key not in self._k2_kernels:
            self._k2_kernels[key] = NemoChonkGDPRecurrence(
                self.md, num_heads=self.H, dk=self.Dk, dv=self.Dv, nh=self.Nh,
                steps=steps, save_snaps=key[1],
            )
        return self._k2_kernels[key]

    def get_k2_conv(self, steps: int, save_snaps: bool = False) -> NemoChonkGDPConv:
        key = (steps, bool(save_snaps and steps > 1))
        if key not in self._k2_conv_kernels:
            self._k2_conv_kernels[key] = NemoChonkGDPConv(
                self.md, num_heads=self.H, dk=self.Dk, dv=self.Dv, nh=self.Nh,
                steps=steps, save_snaps=key[1],
            )
        return self._k2_conv_kernels[key]

    def init_state(self, *, include_legacy_conv: bool = True) -> GDPStateTT:
        rep = rep_mapper(self.md)
        if include_legacy_conv:
            z_q = [ttnn.from_torch(torch.zeros((1, 1, 1, self.H * self.Dk), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(3)]
            z_k = [ttnn.from_torch(torch.zeros((1, 1, 1, self.H * self.Nh * self.Dk), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(3)]
            z_v = [ttnn.from_torch(torch.zeros((1, 1, 1, self.H * self.Nh * self.Dv), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(3)]
        else:
            z_q, z_k, z_v = [], [], []
        S = ttnn.from_torch(torch.zeros((1, self.H, self.Dk, self.Dv), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        conv_packed = ttnn.from_torch(torch.zeros((1, self.H, 96, 32), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        return GDPStateTT(conv_q=z_q, conv_k=z_k, conv_v=z_v, S=S, conv_packed=conv_packed)

    def _conv1d_step_silu(self, x_fp32, conv_w: List, buf: List):
        """Depthwise causal conv1d (k=4) + SiLU for a single token [1, 1, 1, C_local] FP32."""
        t0 = ttnn.mul(buf[0], conv_w[0])
        t1 = ttnn.mul(buf[1], conv_w[1])
        t2 = ttnn.mul(buf[2], conv_w[2])
        t3 = ttnn.mul(x_fp32, conv_w[3])
        s01 = ttnn.add(t0, t1)
        t0.deallocate(True); t1.deallocate(True)
        s23 = ttnn.add(t2, t3)
        t2.deallocate(True); t3.deallocate(True)
        acc = ttnn.add(s01, s23)
        s01.deallocate(True); s23.deallocate(True)
        out = ttnn.silu(acc)
        acc.deallocate(True)
        # Shift rolling buffer (caller owns x_fp32; we keep it in buf[2] and free old buf[0])
        buf[0].deallocate(True)
        new_buf = [buf[1], buf[2], x_fp32]
        return out, new_buf

    def forward_step(self, x_bf16, state: GDPStateTT, return_debug: bool = False):
        """Single-token forward pass for x_bf16 [1, 1, 1, 3072] BF16 TILE_LAYOUT. Returns [1, 1, 1, 3072] FP32."""
        cfg = self.cfgs["hifi4_fp32"]
        dbg = {}

        # 1. Fused projections -> FP32 (2 launches instead of 6, 11x10 1D-mcast)
        qkvg = ttnn.linear(x_bf16, self.wqkvg, dtype=ttnn.float32, program_config=self.pc_qkvg, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        q_lin = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, 1, 768])
        k_lin = ttnn.slice(qkvg, [0, 0, 0, 768], [1, 1, 1, 3072])
        v_lin = ttnn.slice(qkvg, [0, 0, 0, 3072], [1, 1, 1, 4224])
        gate_lin = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, 1, 4608])
        qkvg.deallocate(True)

        db = ttnn.linear(x_bf16, self.w_db, dtype=ttnn.float32, program_config=self.pc_db, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        decay_6 = ttnn.slice(db, [0, 0, 0, 0], [1, 1, 1, self.H])
        beta_18 = ttnn.slice(db, [0, 0, 0, 32], [1, 1, 1, 32 + self.H * self.Nh])
        db.deallocate(True)

        # 2. Causal conv1d (k=4) + SiLU
        q_c, state.conv_q = self._conv1d_step_silu(q_lin, self.q_conv, state.conv_q)
        k_c, state.conv_k = self._conv1d_step_silu(k_lin, self.k_conv, state.conv_k)
        v_c, state.conv_v = self._conv1d_step_silu(v_lin, self.v_conv, state.conv_v)

        # 3. Reshape q -> [1, 6, 1, 128], k -> [1, 6, 3, 128], v -> [1, 6, 3, 64]
        q_h = ttnn.reshape(q_c, (1, self.H, 1, self.Dk))
        q_c.deallocate(True)
        k_h_all = ttnn.reshape(k_c, (1, self.H, self.Nh, self.Dk))
        k_c.deallocate(True)
        v_h_all = ttnn.reshape(v_c, (1, self.H, self.Nh, self.Dv))
        v_c.deallocate(True)

        # L2-normalize q (with 1/sqrt(128)) and k
        q_norm = _l2_normalize_fp32(q_h, eps=1e-6, scale=self.q_scale)
        q_h.deallocate(True)
        k_norm_all = _l2_normalize_fp32(k_h_all, eps=1e-6, scale=1.0)
        k_h_all.deallocate(True)

        # 4. Decay exp_g [1, 6, 1, 1] and beta [1, 6, 3, 1] in FP32
        decay_h = ttnn.reshape(decay_6, (1, self.H, 1, 1))
        decay_6.deallocate(True)
        d_plus_b = ttnn.add(decay_h, self.dt_bias)
        decay_h.deallocate(True)
        sp = ttnn.softplus(d_plus_b)
        d_plus_b.deallocate(True)
        g = ttnn.mul(self.neg_exp_A, sp)
        sp.deallocate(True)
        exp_g = ttnn.exp(g, fast_and_approximate_mode=False)
        g.deallocate(True)

        beta_sig = ttnn.sigmoid(beta_18)
        beta_18.deallocate(True)
        beta_h_all = ttnn.reshape(beta_sig, (1, self.H, self.Nh, 1))
        beta_sig.deallocate(True)

        if return_debug:
            dbg["q_norm"] = ttnn.to_torch(ttnn.get_device_tensors(q_norm)[0]).float()
            dbg["exp_g"] = ttnn.to_torch(ttnn.get_device_tensors(exp_g)[0]).float()
            dbg["beta"] = ttnn.to_torch(ttnn.get_device_tensors(beta_h_all)[0]).float()

        # 5. State update in FP32: step 0 decay, then 3 Householder updates
        S_new = ttnn.mul(state.S, exp_g)
        state.S.deallocate(True)
        exp_g.deallocate(True)

        for hh in range(self.Nh):
            kh = ttnn.slice(k_norm_all, [0, 0, hh, 0], [1, self.H, hh + 1, self.Dk])  # [1, 6, 1, 128]
            vh = ttnn.slice(v_h_all, [0, 0, hh, 0], [1, self.H, hh + 1, self.Dv])     # [1, 6, 1, 64]
            bh = ttnn.slice(beta_h_all, [0, 0, hh, 0], [1, self.H, hh + 1, 1])        # [1, 6, 1, 1]

            v_pred = ttnn.matmul(kh, S_new, dtype=ttnn.float32, compute_kernel_config=cfg)  # [1, 6, 1, 64]
            err = ttnn.sub(vh, v_pred)
            vh.deallocate(True); v_pred.deallocate(True)
            delta = ttnn.mul(err, bh)
            err.deallocate(True); bh.deallocate(True)
            kh_t = ttnn.transpose(kh, -2, -1)  # [1, 6, 128, 1]
            kh.deallocate(True)
            upd = ttnn.matmul(kh_t, delta, dtype=ttnn.float32, compute_kernel_config=cfg)  # [1, 6, 128, 64]
            kh_t.deallocate(True); delta.deallocate(True)
            S_next = ttnn.add(S_new, upd)
            S_new.deallocate(True); upd.deallocate(True)
            S_new = S_next

        k_norm_all.deallocate(True)
        v_h_all.deallocate(True)
        beta_h_all.deallocate(True)
        state.S = S_new

        # 6. Readout on step 2 only
        o_h = ttnn.matmul(q_norm, state.S, dtype=ttnn.float32, compute_kernel_config=cfg)  # [1, 6, 1, 64]
        q_norm.deallocate(True)

        # 7. RMSNormGated (norm_before_gate=False): gate FIRST, then per-head RMSNorm
        gate_h = ttnn.reshape(gate_lin, (1, self.H, 1, self.Dv))
        gate_lin.deallocate(True)
        gate_silu = ttnn.silu(gate_h)
        gate_h.deallocate(True)
        gated = ttnn.mul(o_h, gate_silu)
        o_h.deallocate(True); gate_silu.deallocate(True)
        normed_h = exact_rmsnorm(gated, self.o_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16)  # [1, 6, 1, 64] BF16
        gated.deallocate(True)
        normed = ttnn.reshape(normed_h, (1, 1, 1, self.H * self.Dv))
        normed_h.deallocate(True)

        # 8. wo + all_reduce -> FP32
        y_partial = ttnn.linear(normed, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        normed.deallocate(True)
        y = all_reduce_tp(y_partial, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)
        return (y, dbg) if return_debug else y

    def forward_step_inplace(self, x_bf16, state: GDPStateTT):
        """Trace-safe single-token GDP forward: updates state.conv_{q,k,v} and state.S in-place via ttnn.copy."""
        cfg = self.cfgs["hifi4_fp32"]
        qkvg = ttnn.linear(x_bf16, self.wqkvg, dtype=ttnn.float32, program_config=self.pc_qkvg, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        q_lin = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, 1, 768])
        k_lin = ttnn.slice(qkvg, [0, 0, 0, 768], [1, 1, 1, 3072])
        v_lin = ttnn.slice(qkvg, [0, 0, 0, 3072], [1, 1, 1, 4224])
        gate_lin = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, 1, 4608])
        qkvg.deallocate(True)

        db = ttnn.linear(x_bf16, self.w_db, dtype=ttnn.float32, program_config=self.pc_db, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        decay_6 = ttnn.slice(db, [0, 0, 0, 0], [1, 1, 1, self.H])
        beta_18 = ttnn.slice(db, [0, 0, 0, 32], [1, 1, 1, 32 + self.H * self.Nh])
        db.deallocate(True)

        def _conv_ip(x_in, cw, buf):
            t0 = ttnn.mul(buf[0], cw[0]); t1 = ttnn.mul(buf[1], cw[1])
            t2 = ttnn.mul(buf[2], cw[2]); t3 = ttnn.mul(x_in, cw[3])
            s01 = ttnn.add(t0, t1); t0.deallocate(True); t1.deallocate(True)
            s23 = ttnn.add(t2, t3); t2.deallocate(True); t3.deallocate(True)
            acc = ttnn.add(s01, s23); s01.deallocate(True); s23.deallocate(True)
            out = ttnn.silu(acc); acc.deallocate(True)
            ttnn.copy(buf[1], buf[0])
            ttnn.copy(buf[2], buf[1])
            ttnn.copy(x_in, buf[2])
            x_in.deallocate(True)
            return out

        q_c = _conv_ip(q_lin, self.q_conv, state.conv_q)
        k_c = _conv_ip(k_lin, self.k_conv, state.conv_k)
        v_c = _conv_ip(v_lin, self.v_conv, state.conv_v)

        q_h = ttnn.reshape(q_c, (1, self.H, 1, self.Dk)); q_c.deallocate(False)
        k_all = ttnn.reshape(k_c, (1, self.H, self.Nh, self.Dk)); k_c.deallocate(False)
        v_all = ttnn.reshape(v_c, (1, self.H, self.Nh, self.Dv)); v_c.deallocate(False)
        q_n = _l2_normalize_fp32(q_h, eps=1e-6, scale=self.q_scale); q_h.deallocate(True)
        k_n = _l2_normalize_fp32(k_all, eps=1e-6, scale=1.0); k_all.deallocate(True)

        d_h = ttnn.reshape(decay_6, (1, self.H, 1, 1)); decay_6.deallocate(False)
        dpb = ttnn.add(d_h, self.dt_bias); d_h.deallocate(True)
        sp = ttnn.softplus(dpb); dpb.deallocate(True)
        g = ttnn.mul(self.neg_exp_A, sp); sp.deallocate(True)
        exp_g = ttnn.exp(g, fast_and_approximate_mode=False); g.deallocate(True)
        b_sig = ttnn.sigmoid(beta_18); beta_18.deallocate(True)
        b_all = ttnn.reshape(b_sig, (1, self.H, self.Nh, 1)); b_sig.deallocate(False)

        S_cur = ttnn.mul(state.S, exp_g); exp_g.deallocate(True)
        for hh in range(self.Nh):
            kh = ttnn.slice(k_n, [0, 0, hh, 0], [1, self.H, hh + 1, self.Dk])
            vh = ttnn.slice(v_all, [0, 0, hh, 0], [1, self.H, hh + 1, self.Dv])
            bh = ttnn.slice(b_all, [0, 0, hh, 0], [1, self.H, hh + 1, 1])
            vp = ttnn.matmul(kh, S_cur, dtype=ttnn.float32, compute_kernel_config=cfg)
            err = ttnn.sub(vh, vp); vh.deallocate(True); vp.deallocate(True)
            delt = ttnn.mul(err, bh); err.deallocate(True); bh.deallocate(True)
            kht = ttnn.transpose(kh, -2, -1); kh.deallocate(True)
            upd = ttnn.matmul(kht, delt, dtype=ttnn.float32, compute_kernel_config=cfg)
            kht.deallocate(True); delt.deallocate(True)
            S_nxt = ttnn.add(S_cur, upd); S_cur.deallocate(True); upd.deallocate(True)
            S_cur = S_nxt
        k_n.deallocate(True); v_all.deallocate(True); b_all.deallocate(True)
        ttnn.copy(S_cur, state.S); S_cur.deallocate(True)

        o_h = ttnn.matmul(q_n, state.S, dtype=ttnn.float32, compute_kernel_config=cfg); q_n.deallocate(True)
        g_h = ttnn.reshape(gate_lin, (1, self.H, 1, self.Dv)); gate_lin.deallocate(False)
        g_s = ttnn.silu(g_h); g_h.deallocate(True)
        gated = ttnn.mul(o_h, g_s); o_h.deallocate(True); g_s.deallocate(True)
        n_h = exact_rmsnorm(gated, self.o_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16); gated.deallocate(True)
        normed = ttnn.reshape(n_h, (1, 1, 1, self.H * self.Dv)); n_h.deallocate(False)
        yp = ttnn.linear(normed, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        normed.deallocate(True)
        return all_reduce_tp(yp, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def forward_verify_M_inplace(self, x_bf16, state: GDPStateTT, M: int, snaps: List[GDPStateTT]):
        """Trace-safe M-row verify (M in {2, 4}): batched wqkvg/w_db/decay/beta/gate/o_norm/wo
        + exact sequential per-row conv & Householder updates with per-row state snapshots."""
        cfg = self.cfgs["hifi4_fp32"]
        qkvg = ttnn.linear(x_bf16, self.wqkvg, dtype=ttnn.float32, program_config=self.pc_qkvg, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        db = ttnn.linear(x_bf16, self.w_db, dtype=ttnn.float32, program_config=self.pc_db, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)

        # Hoisted batched decay, beta, and gate_silu across all M rows (1 launch each instead of M!)
        decay_M = ttnn.slice(db, [0, 0, 0, 0], [1, 1, M, self.H])
        d_m = ttnn.reshape(decay_M, (1, M, self.H, 1)); decay_M.deallocate(False)
        # dt_bias & neg_exp_A are [1, H, 1, 1]; transpose d_m to [1, H, M, 1] for broadcast
        d_hm = ttnn.transpose(d_m, 1, 2); d_m.deallocate(True)
        dpb = ttnn.add(d_hm, self.dt_bias); d_hm.deallocate(True)
        sp = ttnn.softplus(dpb); dpb.deallocate(True)
        g_m = ttnn.mul(self.neg_exp_A, sp); sp.deallocate(True)
        exp_g_hm = ttnn.exp(g_m, fast_and_approximate_mode=False); g_m.deallocate(True)  # [1, H, M, 1]

        beta_M = ttnn.slice(db, [0, 0, 0, 32], [1, 1, M, 32 + self.H * self.Nh])
        b_sig_M = ttnn.sigmoid(beta_M); beta_M.deallocate(True)  # [1, 1, M, H*Nh]
        db.deallocate(True)

        gate_M = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, M, 4608])
        g_s_M = ttnn.silu(gate_M); gate_M.deallocate(True)  # [1, 1, M, H*Dv]

        def _conv_ip(x_in, cw, buf):
            t0 = ttnn.mul(buf[0], cw[0]); t1 = ttnn.mul(buf[1], cw[1])
            t2 = ttnn.mul(buf[2], cw[2]); t3 = ttnn.mul(x_in, cw[3])
            s01 = ttnn.add(t0, t1); t0.deallocate(True); t1.deallocate(True)
            s23 = ttnn.add(t2, t3); t2.deallocate(True); t3.deallocate(True)
            acc = ttnn.add(s01, s23); s01.deallocate(True); s23.deallocate(True)
            out = ttnn.silu(acc); acc.deallocate(True)
            ttnn.copy(buf[1], buf[0])
            ttnn.copy(buf[2], buf[1])
            ttnn.copy(x_in, buf[2])
            x_in.deallocate(True)
            return out

        o_rows = []
        for r in range(M):
            q_lin = ttnn.slice(qkvg, [0, 0, r, 0], [1, 1, r + 1, 768])
            k_lin = ttnn.slice(qkvg, [0, 0, r, 768], [1, 1, r + 1, 3072])
            v_lin = ttnn.slice(qkvg, [0, 0, r, 3072], [1, 1, r + 1, 4224])

            q_c = _conv_ip(q_lin, self.q_conv, state.conv_q)
            k_c = _conv_ip(k_lin, self.k_conv, state.conv_k)
            v_c = _conv_ip(v_lin, self.v_conv, state.conv_v)

            q_h = ttnn.reshape(q_c, (1, self.H, 1, self.Dk)); q_c.deallocate(False)
            k_all = ttnn.reshape(k_c, (1, self.H, self.Nh, self.Dk)); k_c.deallocate(False)
            v_all = ttnn.reshape(v_c, (1, self.H, self.Nh, self.Dv)); v_c.deallocate(False)
            q_n = _l2_normalize_fp32(q_h, eps=1e-6, scale=self.q_scale); q_h.deallocate(True)
            k_n = _l2_normalize_fp32(k_all, eps=1e-6, scale=1.0); k_all.deallocate(True)

            exp_g = ttnn.slice(exp_g_hm, [0, 0, r, 0], [1, self.H, r + 1, 1])
            b_r = ttnn.slice(b_sig_M, [0, 0, r, 0], [1, 1, r + 1, self.H * self.Nh])
            b_all = ttnn.reshape(b_r, (1, self.H, self.Nh, 1)); b_r.deallocate(False)

            S_cur = ttnn.mul(state.S, exp_g); exp_g.deallocate(True)
            for hh in range(self.Nh):
                kh = ttnn.slice(k_n, [0, 0, hh, 0], [1, self.H, hh + 1, self.Dk])
                vh = ttnn.slice(v_all, [0, 0, hh, 0], [1, self.H, hh + 1, self.Dv])
                bh = ttnn.slice(b_all, [0, 0, hh, 0], [1, self.H, hh + 1, 1])
                vp = ttnn.matmul(kh, S_cur, dtype=ttnn.float32, compute_kernel_config=cfg)
                err = ttnn.sub(vh, vp); vh.deallocate(True); vp.deallocate(True)
                delt = ttnn.mul(err, bh); err.deallocate(True); bh.deallocate(True)
                kht = ttnn.transpose(kh, -2, -1); kh.deallocate(True)
                upd = ttnn.matmul(kht, delt, dtype=ttnn.float32, compute_kernel_config=cfg)
                kht.deallocate(True); delt.deallocate(True)
                S_nxt = ttnn.add(S_cur, upd); S_cur.deallocate(True); upd.deallocate(True)
                S_cur = S_nxt
            k_n.deallocate(True); v_all.deallocate(True); b_all.deallocate(True)
            ttnn.copy(S_cur, state.S); S_cur.deallocate(True)

            if r < M - 1:
                ttnn.copy(state.S, snaps[r].S)
                for c_i in range(3):
                    ttnn.copy(state.conv_q[c_i], snaps[r].conv_q[c_i])
                    ttnn.copy(state.conv_k[c_i], snaps[r].conv_k[c_i])
                    ttnn.copy(state.conv_v[c_i], snaps[r].conv_v[c_i])

            o_h = ttnn.matmul(q_n, state.S, dtype=ttnn.float32, compute_kernel_config=cfg); q_n.deallocate(True)
            o_flat_r = ttnn.reshape(o_h, (1, 1, 1, self.H * self.Dv)); o_h.deallocate(False)
            o_rows.append(o_flat_r)

        qkvg.deallocate(True)
        exp_g_hm.deallocate(True)
        b_sig_M.deallocate(True)

        # Hoisted batched gate multiply + o_norm across all M rows (1 launch instead of M!)
        o_cat = ttnn.concat(o_rows, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
        for orow in o_rows:
            orow.deallocate(True)
        gated_flat = ttnn.mul(o_cat, g_s_M); o_cat.deallocate(True); g_s_M.deallocate(True)
        gated_h = ttnn.reshape(gated_flat, (1, M, self.H, self.Dv)); gated_flat.deallocate(False)
        gated_hm = ttnn.transpose(gated_h, 1, 2); gated_h.deallocate(True)
        n_hm = exact_rmsnorm(gated_hm, self.o_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16); gated_hm.deallocate(True)
        n_h = ttnn.transpose(n_hm, 1, 2); n_hm.deallocate(True)
        normed_all = ttnn.reshape(n_h, (1, 1, M, self.H * self.Dv)); n_h.deallocate(False)
        yp = ttnn.linear(normed_all, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        normed_all.deallocate(True)
        return all_reduce_tp(yp, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def forward_step_k2_inplace(self, x_bf16, state: GDPStateTT, k2_out_1):
        """Trace-safe K2 single-token GDP forward: fused FP32 3-Householder recurrence + readout in 1 launch."""
        cfg = self.cfgs["hifi4_fp32"]
        qkvg = ttnn.linear(x_bf16, self.wqkvg, dtype=ttnn.float32, program_config=self.pc_qkvg, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        q_lin = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, 1, 768])
        k_lin = ttnn.slice(qkvg, [0, 0, 0, 768], [1, 1, 1, 3072])
        v_lin = ttnn.slice(qkvg, [0, 0, 0, 3072], [1, 1, 1, 4224])
        gate_lin = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, 1, 4608])
        qkvg.deallocate(True)

        db = ttnn.linear(x_bf16, self.w_db, dtype=ttnn.float32, program_config=self.pc_db, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        decay_6 = ttnn.slice(db, [0, 0, 0, 0], [1, 1, 1, self.H])
        beta_18 = ttnn.slice(db, [0, 0, 0, 32], [1, 1, 1, 32 + self.H * self.Nh])
        db.deallocate(True)

        def _conv_ip(x_in, cw, buf):
            t0 = ttnn.mul(buf[0], cw[0]); t1 = ttnn.mul(buf[1], cw[1])
            t2 = ttnn.mul(buf[2], cw[2]); t3 = ttnn.mul(x_in, cw[3])
            s01 = ttnn.add(t0, t1); t0.deallocate(True); t1.deallocate(True)
            s23 = ttnn.add(t2, t3); t2.deallocate(True); t3.deallocate(True)
            acc = ttnn.add(s01, s23); s01.deallocate(True); s23.deallocate(True)
            out = ttnn.silu(acc); acc.deallocate(True)
            ttnn.copy(buf[1], buf[0])
            ttnn.copy(buf[2], buf[1])
            ttnn.copy(x_in, buf[2])
            x_in.deallocate(True)
            return out

        q_c = _conv_ip(q_lin, self.q_conv, state.conv_q)
        k_c = _conv_ip(k_lin, self.k_conv, state.conv_k)
        v_c = _conv_ip(v_lin, self.v_conv, state.conv_v)

        q_h = ttnn.reshape(q_c, (1, self.H, 1, self.Dk)); q_c.deallocate(False)
        k_all = ttnn.reshape(k_c, (1, self.H, self.Nh, self.Dk)); k_c.deallocate(False)
        v_all = ttnn.reshape(v_c, (1, self.H, self.Nh, self.Dv)); v_c.deallocate(False)
        q_n = _l2_normalize_fp32(q_h, eps=1e-6, scale=self.q_scale); q_h.deallocate(True)
        k_n = _l2_normalize_fp32(k_all, eps=1e-6, scale=1.0); k_all.deallocate(True)

        d_h = ttnn.reshape(decay_6, (1, self.H, 1, 1)); decay_6.deallocate(False)
        dpb = ttnn.add(d_h, self.dt_bias); d_h.deallocate(True)
        sp = ttnn.softplus(dpb); dpb.deallocate(True)
        g = ttnn.mul(self.neg_exp_A, sp); sp.deallocate(True)
        exp_g = ttnn.exp(g, fast_and_approximate_mode=False); g.deallocate(True)
        b_sig = ttnn.sigmoid(beta_18); beta_18.deallocate(True)
        b_all = ttnn.reshape(b_sig, (1, self.H, self.Nh, 1)); b_sig.deallocate(False)

        # Single fused K2 FP32 3-Householder update + readout (updates state.S in-place, writes k2_out_1)
        self.get_k2(1, save_snaps=False).run(q_n, k_n, v_all, exp_g, b_all, state.S, k2_out_1)
        q_n.deallocate(False); k_n.deallocate(False); v_all.deallocate(False)
        exp_g.deallocate(False); b_all.deallocate(False)

        g_h = ttnn.reshape(gate_lin, (1, self.H, 1, self.Dv)); gate_lin.deallocate(False)
        g_s = ttnn.silu(g_h); g_h.deallocate(True)
        gated = ttnn.mul(k2_out_1, g_s); g_s.deallocate(True)
        n_h = exact_rmsnorm(gated, self.o_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16); gated.deallocate(True)
        normed = ttnn.reshape(n_h, (1, 1, 1, self.H * self.Dv)); n_h.deallocate(False)
        yp = ttnn.linear(normed, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        normed.deallocate(True)
        return all_reduce_tp(yp, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def forward_verify_M_k2_inplace(self, x_bf16, state: GDPStateTT, M: int, snaps: List[GDPStateTT], k2_out_M, k2_snaps_M):
        """Trace-safe K2 M-row verify (M in {2, 4}): 1 single K2 launch for all M rows + snapshots, bit-exact with M x M=1."""
        cfg = self.cfgs["hifi4_fp32"]
        qkvg = ttnn.linear(x_bf16, self.wqkvg, dtype=ttnn.float32, program_config=self.pc_qkvg, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        db = ttnn.linear(x_bf16, self.w_db, dtype=ttnn.float32, program_config=self.pc_db, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)

        decay_M = ttnn.slice(db, [0, 0, 0, 0], [1, 1, M, self.H])
        d_m = ttnn.reshape(decay_M, (1, M, self.H, 1)); decay_M.deallocate(False)
        d_hm = ttnn.transpose(d_m, 1, 2); d_m.deallocate(True)
        dpb = ttnn.add(d_hm, self.dt_bias); d_hm.deallocate(True)
        sp = ttnn.softplus(dpb); dpb.deallocate(True)
        g_m = ttnn.mul(self.neg_exp_A, sp); sp.deallocate(True)
        exp_g_hm = ttnn.exp(g_m, fast_and_approximate_mode=False); g_m.deallocate(True)  # [1, H, M, 1]

        beta_M = ttnn.slice(db, [0, 0, 0, 32], [1, 1, M, 32 + self.H * self.Nh])
        b_sig_M = ttnn.sigmoid(beta_M); beta_M.deallocate(True)  # [1, 1, M, H*Nh]
        db.deallocate(True)
        b_m3 = ttnn.reshape(b_sig_M, (1, M, self.H, self.Nh)); b_sig_M.deallocate(False)
        b_hm3 = ttnn.transpose(b_m3, 1, 2); b_m3.deallocate(True)  # [1, H, M, Nh]
        b_all_M = ttnn.reshape(b_hm3, (1, self.H, M * self.Nh, 1)); b_hm3.deallocate(False)

        gate_M = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, M, 4608])
        g_s_M = ttnn.silu(gate_M); gate_M.deallocate(True)  # [1, 1, M, H*Dv]

        def _conv_ip(x_in, cw, buf):
            t0 = ttnn.mul(buf[0], cw[0]); t1 = ttnn.mul(buf[1], cw[1])
            t2 = ttnn.mul(buf[2], cw[2]); t3 = ttnn.mul(x_in, cw[3])
            s01 = ttnn.add(t0, t1); t0.deallocate(True); t1.deallocate(True)
            s23 = ttnn.add(t2, t3); t2.deallocate(True); t3.deallocate(True)
            acc = ttnn.add(s01, s23); s01.deallocate(True); s23.deallocate(True)
            out = ttnn.silu(acc); acc.deallocate(True)
            ttnn.copy(buf[1], buf[0])
            ttnn.copy(buf[2], buf[1])
            ttnn.copy(x_in, buf[2])
            x_in.deallocate(True)
            return out

        q_rows, k_rows, v_rows = [], [], []
        for r in range(M):
            q_lin = ttnn.slice(qkvg, [0, 0, r, 0], [1, 1, r + 1, 768])
            k_lin = ttnn.slice(qkvg, [0, 0, r, 768], [1, 1, r + 1, 3072])
            v_lin = ttnn.slice(qkvg, [0, 0, r, 3072], [1, 1, r + 1, 4224])
            q_c = _conv_ip(q_lin, self.q_conv, state.conv_q)
            k_c = _conv_ip(k_lin, self.k_conv, state.conv_k)
            v_c = _conv_ip(v_lin, self.v_conv, state.conv_v)
            if r < M - 1:
                for c_i in range(3):
                    ttnn.copy(state.conv_q[c_i], snaps[r].conv_q[c_i])
                    ttnn.copy(state.conv_k[c_i], snaps[r].conv_k[c_i])
                    ttnn.copy(state.conv_v[c_i], snaps[r].conv_v[c_i])
            q_h = ttnn.reshape(q_c, (1, self.H, 1, self.Dk)); q_c.deallocate(False)
            k_h = ttnn.reshape(k_c, (1, self.H, self.Nh, self.Dk)); k_c.deallocate(False)
            v_h = ttnn.reshape(v_c, (1, self.H, self.Nh, self.Dv)); v_c.deallocate(False)
            q_rows.append(_l2_normalize_fp32(q_h, eps=1e-6, scale=self.q_scale)); q_h.deallocate(True)
            k_rows.append(_l2_normalize_fp32(k_h, eps=1e-6, scale=1.0)); k_h.deallocate(True)
            v_rows.append(v_h)
        qkvg.deallocate(True)

        q_n_M = ttnn.concat(q_rows, dim=2)
        k_n_M = ttnn.concat(k_rows, dim=2)
        v_M = ttnn.concat(v_rows, dim=2)
        for lst in (q_rows, k_rows, v_rows):
            for x in lst:
                x.deallocate(True)

        # Single fused K2 launch for all M rows + M-1 state snapshots!
        self.get_k2(M, save_snaps=True).run(q_n_M, k_n_M, v_M, exp_g_hm, b_all_M, state.S, k2_out_M, k2_snaps_M)
        q_n_M.deallocate(False); k_n_M.deallocate(False); v_M.deallocate(False)
        exp_g_hm.deallocate(False); b_all_M.deallocate(False)

        # k2_out_M is [1, H, M, Dv] FP32 -> transpose to [1, M, H, Dv] -> [1, 1, M, H*Dv]
        o_mh = ttnn.transpose(k2_out_M, 1, 2)
        o_cat = ttnn.reshape(o_mh, (1, 1, M, self.H * self.Dv)); o_mh.deallocate(False)
        gated_flat = ttnn.mul(o_cat, g_s_M); o_cat.deallocate(True); g_s_M.deallocate(True)
        gated_h = ttnn.reshape(gated_flat, (1, M, self.H, self.Dv)); gated_flat.deallocate(False)
        gated_hm = ttnn.transpose(gated_h, 1, 2); gated_h.deallocate(True)
        n_hm = exact_rmsnorm(gated_hm, self.o_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16); gated_hm.deallocate(True)
        n_h = ttnn.transpose(n_hm, 1, 2); n_hm.deallocate(True)
        normed_all = ttnn.reshape(n_h, (1, 1, M, self.H * self.Dv)); n_h.deallocate(False)
        yp = ttnn.linear(normed_all, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        normed_all.deallocate(True)
        return all_reduce_tp(yp, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def _rows_at(self, t, row: int, rows: int, width: int):
        """`ttnn.slice` of whole tile rows, but with one program for every `row`, which follows from the prompt's length."""
        out = ttnn.empty((1, 1, rows, width), dtype=t.dtype, layout=ttnn.TILE_LAYOUT, device=self.md)
        copy_rows_of_tiles(t, out, rows=rows, src_row=row)
        return out

    def forward_k2_k3_inplace(
        self,
        x_bf16,
        state: GDPStateTT,
        M: int,
        bufs: dict,
        save_snaps: bool = False,
        snaps_S=None,
        snaps_conv=None,
        gdp_wo_hook=None,
        debug_hook=None,
        valid_len: Optional[int] = None,
        valid_masks: Optional[dict] = None,
    ):
        """Unified K2 (M=1 decode, M=2/4 verify) & K3 (M=C prefill) fused FP32 GDP forward.
        Uses NemoChonkGDPConv + NemoChonkGDPRecurrence (100% on device, zero per-row Python loop,
        bit-exact across M=1, M=2/4, and M=C).
        bufs must contain pre-allocated FP32 TILE tensors: q_c [1,6,M,128], k_c [1,6,M*3,128],
        v_c [1,6,M*3,64], k2_out [1,6,M,64].
        """
        vlen = M if valid_len is None else int(valid_len)
        if not (1 <= vlen <= M):
            raise ValueError(f"GDPLayerTT.forward_k2_k3_inplace: invalid valid_len={vlen} for M={M}")
        is_padded = vlen < M

        cfg = self.cfgs["hifi4_fp32"]
        is_small = M <= 32
        pc_qkvg = self.pc_qkvg if is_small else None
        pc_db = self.pc_db if is_small else None
        pc_wo = self.pc_wo if is_small else None
        mem_act = ttnn.L1_MEMORY_CONFIG if is_small else ttnn.DRAM_MEMORY_CONFIG

        use_parallel_conv = (not save_snaps) and M >= 64 and (M % 32 == 0) and (state.pos == 0 or state.conv_tail3_rm is not None)
        qkvg_dt = ttnn.bfloat16 if use_parallel_conv else ttnn.float32
        qkvg = ttnn.linear(x_bf16, self.wqkvg, dtype=qkvg_dt, program_config=pc_qkvg, memory_config=mem_act, compute_kernel_config=cfg)
        db = ttnn.linear(x_bf16, self.w_db, dtype=ttnn.float32, program_config=pc_db, memory_config=mem_act, compute_kernel_config=cfg)
        if debug_hook is not None:
            debug_hook("g0_xin", x_bf16)
            debug_hook("g0_qkvg", qkvg)
            debug_hook("g0_db", db)

        # 1. Causal conv1d (k=4) + SiLU: 110-core parallel for prefill (M>=64), 6-core fused K2 for decode/verify!
        # Guard: parallel conv1d uses state.conv_tail3_rm (3-row RM history); if state already has tokens
        # (state.pos > 0) from a non-parallel path and conv_tail3_rm is None, fall back to K2 conv1d
        # which reads the exact 3-token history from state.conv_packed!
        if use_parallel_conv:
            from ttmx.kernels.gdp_conv_split import run_gdp_conv_silu_split
            if getattr(self, "_conv_w_4tile", None) is None:
                self._conv_w_4tile = ttnn.concat(
                    [ttnn.repeat(self.qkv_conv_4[k], (1, 1, 32, 1)) for k in range(4)], dim=2
                )
                self._zero_prev_tile = ttnn.zeros((1, 1, 32, 4224), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md)
                self._zero_gate32 = ttnn.zeros((1, 1, 32, 384), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.md)
            prev_tile = self._zero_prev_tile if state.conv_tail3_rm is None else state.conv_tail3_rm
            q_c_t = ttnn.empty((1, self.H, M, self.Dk), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md)
            k_c_t = ttnn.empty((1, self.H, M * self.Nh, self.Dk), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md)
            v_c_t = ttnn.empty((1, self.H, M * self.Nh, self.Dv), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.md)
            run_gdp_conv_silu_split(qkvg, prev_tile, self._conv_w_4tile, q_c_t, k_c_t, v_c_t, M=M)

            if self._conv32_dummy is None:
                rep = ttnn.ReplicateTensorToMesh(self.md)
                self._conv32_dummy = (
                    ttnn.from_torch(torch.zeros((1, self.H, 32, self.Dk), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                    ttnn.from_torch(torch.zeros((1, self.H, 96, self.Dk), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                    ttnn.from_torch(torch.zeros((1, self.H, 96, self.Dv), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                )

            if not is_padded:
                new_tail3_rm = ttnn.slice(qkvg, [0, 0, M - 32, 0], [1, 1, M, 4224])
                qkvg_tail32_b = ttnn.slice(qkvg, [0, 0, M - 32, 0], [1, 1, M, 4608])
            elif vlen >= 32 and (vlen % 32 == 0):
                qkvg_tail32_b = self._rows_at(qkvg, vlen - 32, 32, 4608)
                new_tail3_rm = ttnn.slice(qkvg_tail32_b, [0, 0, 0, 0], [1, 1, 32, 4224])
            elif valid_masks is not None and "history_sel" in valid_masks:
                # Traced prefill: one selection over all M rows serves every valid_len from 3 on. A one-hot row copies the
                # bits. (`tail_sel` below counts from another row, depending on valid_len, and can be as wide.)
                window = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, M, 4224])
                new_tail3_rm = ttnn.matmul(valid_masks["history_sel"], window, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
                window.deallocate(True)
                qkvg_tail32_b = ttnn.concat([new_tail3_rm, self._zero_gate32], dim=3)
            else:
                # Fixed-shape [1, 1, 32, 64] @ [1, 1, 64, 4224] one-hot selection (0 serve-time compiles, bit-exact):
                # extracts rows [vlen-3, vlen-2, vlen-1] into rows [29, 30, 31] (splicing prev_tile when vlen < 3).
                if vlen < 32:
                    q_first32 = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, 32, 4224])
                    win64 = ttnn.concat([prev_tile, q_first32], dim=2)
                    q_first32.deallocate(True)
                else:
                    t0 = ((vlen - 3) // 32) * 32
                    if t0 + 64 > M:
                        t0 = M - 64
                    win64 = self._rows_at(qkvg, t0, 64, 4224)
                own_sel = False
                if valid_masks is not None and valid_masks.get("tail_sel") is not None:
                    tail_sel = valid_masks["tail_sel"]
                else:
                    sel_pt = torch.zeros((1, 1, 32, 64), dtype=torch.bfloat16)
                    if vlen < 32:
                        base_r = 32 + vlen - 3
                    else:
                        t0_c = min(((vlen - 3) // 32) * 32, M - 64)
                        base_r = vlen - 3 - t0_c
                    sel_pt[0, 0, 29, base_r] = 1.0
                    sel_pt[0, 0, 30, base_r + 1] = 1.0
                    sel_pt[0, 0, 31, base_r + 2] = 1.0
                    tail_sel = ttnn.from_torch(
                        sel_pt, device=self.md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
                    )
                    own_sel = True
                new_tail3_rm = ttnn.matmul(tail_sel, win64, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
                win64.deallocate(True)
                if own_sel:
                    tail_sel.deallocate(True)
                qkvg_tail32_b = ttnn.concat([new_tail3_rm, self._zero_gate32], dim=3)

            if state.conv_tail3_rm is not None and not getattr(state, "_tail3_borrowed", False):
                state.conv_tail3_rm.deallocate(False)
            state._tail3_borrowed = False
            state.conv_tail3_rm = new_tail3_rm

            # Sync state.conv_packed from the 3-row tail at valid_len so post-prefill decode/verify is bit-exact!
            qkvg_tail32 = ttnn.typecast(qkvg_tail32_b, ttnn.float32); qkvg_tail32_b.deallocate(True)
            self.get_k2_conv(32, save_snaps=False).run(
                qkvg_tail32, self.conv_w_k2, state.conv_packed,
                self._conv32_dummy[0], self._conv32_dummy[1], self._conv32_dummy[2], None,
            )
            qkvg_tail32.deallocate(False)
        else:
            self.get_k2_conv(M, save_snaps=save_snaps).run(
                qkvg, self.conv_w_k2, state.conv_packed,
                bufs["q_c"], bufs["k_c"], bufs["v_c"], snaps_conv,
            )
            q_c_t, k_c_t, v_c_t = bufs["q_c"], bufs["k_c"], bufs["v_c"]

        # Slice gate [1, 1, M, 384] -> silu, then free qkvg (force=False so in-flight generic_op finishes!)
        gate_M_raw = ttnn.slice(qkvg, [0, 0, 0, 4224], [1, 1, M, 4608])
        qkvg.deallocate(False)
        # Same arithmetic in fewer launches; only the WY path below has a fused op list.
        fused = use_parallel_conv and env_flag("TTMX_FUSED_GDP_PREFILL")
        if fused:
            gate_heads = _split_heads(gate_M_raw, self.H)  # [1, H, M, Dv]
            gate_M_raw.deallocate(True)
            gate_M_raw = gate_heads
        gate_M = ttnn.typecast(gate_M_raw, ttnn.float32) if use_parallel_conv else gate_M_raw
        if use_parallel_conv:
            gate_M_raw.deallocate(True)
        if fused:
            g_s_M = gate_M  # the SiLU runs inside the gate product below
        else:
            g_s_M = ttnn.silu(gate_M); gate_M.deallocate(False)

        # 2. Batched L2-norm on q_c [1, 6, M, 128] and k_c [1, 6, M*3, 128]
        if debug_hook is not None:
            debug_hook("g0_qc", q_c_t)
            debug_hook("g0_kc", k_c_t)
            debug_hook("g0_vc", v_c_t)
            debug_hook("g0_gs", g_s_M)
        unscaled_qk = None
        if fused:
            # q_n and k_n stay unscaled here; their consumers apply the factors.
            q_n, q_factor = _l2_normalize_unscaled(q_c_t, 1e-6, self.q_scale, self.cfgs["hifi4_fp32"])
            k_n, k_factor = _l2_normalize_unscaled(k_c_t, 1e-6, 1.0, self.cfgs["hifi4_fp32"])
            unscaled_qk = (q_factor, k_factor)
        else:
            q_n = _l2_normalize_fp32(q_c_t, eps=1e-6, scale=self.q_scale, cfg=self.cfgs["hifi4_fp32"])
            k_n = _l2_normalize_fp32(k_c_t, eps=1e-6, scale=1.0, cfg=self.cfgs["hifi4_fp32"])
        if debug_hook is not None:
            debug_hook("g0_qn", q_n)
            debug_hook("g0_kn", k_n)
        if use_parallel_conv:
            q_c_t.deallocate(True); k_c_t.deallocate(True)

        # 3. Batched FP32 decay exp_g [1, 6, M, 1] and beta [1, 6, M*3, 1]
        decay_M = ttnn.slice(db, [0, 0, 0, 0], [1, 1, M, self.H])
        d_m = safe_reshape_tile(decay_M, (1, M, self.H, 1)); decay_M.deallocate(False)
        d_hm = ttnn.transpose(d_m, 1, 2); d_m.deallocate(False)
        if fused:
            sp = ttnn.add(d_hm, self.dt_bias, activations=activation(ttnn.UnaryOpType.SOFTPLUS, 1.0, 20.0))
        else:
            dpb = ttnn.add(d_hm, self.dt_bias)
            sp = ttnn.softplus(dpb); dpb.deallocate(False)
        d_hm.deallocate(False)
        g_m = ttnn.mul(self.neg_exp_A, sp); sp.deallocate(False)

        beta_M = ttnn.slice(db, [0, 0, 0, 32], [1, 1, M, 32 + self.H * self.Nh])
        db.deallocate(False)
        b_sig_M = ttnn.sigmoid(beta_M); beta_M.deallocate(False)
        b_m3 = safe_reshape_tile(b_sig_M, (1, M, self.H, self.Nh)); b_sig_M.deallocate(False)
        b_hm3 = ttnn.transpose(b_m3, 1, 2); b_m3.deallocate(False)

        # 4. Fused FP32 3-Householder recurrence + readout (or Chunked WY Parallel for M >= 64!)
        if (not save_snaps) and M >= 64 and (M % 32 == 0):
            if is_padded:
                # Force padded rows t >= vlen to identity updates (g = 0 -> exp(0) = 1, beta = 0)
                # so T = I, W = U = 0 on padded rows and wy_scan leaves state.S bit-identically untouched!
                own_gm = False
                if valid_masks is not None and valid_masks.get("mask_g") is not None and valid_masks.get("mask_b") is not None:
                    mask_g = valid_masks["mask_g"]
                    mask_b = valid_masks["mask_b"]
                else:
                    m_vec = torch.zeros((1, 1, M, 1), dtype=torch.float32)
                    m_vec[0, 0, :vlen, 0] = 1.0
                    rep_m = ttnn.ReplicateTensorToMesh(self.md)
                    mask_g = ttnn.from_torch(m_vec, device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep_m)
                    mask_b = ttnn.from_torch(m_vec.expand(1, 1, M, self.Nh).contiguous(), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep_m)
                    own_gm = True
                g_m_masked = ttnn.mul(g_m, mask_g); g_m.deallocate(True); g_m = g_m_masked
                b_hm3_masked = ttnn.mul(b_hm3, mask_b); b_hm3.deallocate(True); b_hm3 = b_hm3_masked
                if own_gm:
                    mask_g.deallocate(True); mask_b.deallocate(True)
            from ttmx.blocks.gdp_wy_prefill import gdp_wy_recurrence_pure_device
            import os as _os
            _wy_b_env = int(_os.environ.get("NEMOCHONK_WY_B", "64"))
            wy_B = 64 if (_wy_b_env == 64 and M >= 512 and M % 64 == 0) else 32
            wy_cfg = self.cfgs["hifi2_fp32"]
            # Pass b_hm3 [1, 6, M, 3] directly -> skips redundant intermediate safe_reshape_tile!
            o_wy = gdp_wy_recurrence_pure_device(
                q_n, k_n, v_c_t, g_m, b_hm3, state.S, wy_cfg,
                H_local=self.H, Dk=self.Dk, Dv=self.Dv, B=wy_B, Nh=self.Nh,
                rep_mapper=ttnn.ReplicateTensorToMesh(self.md),
                unscaled_qk=unscaled_qk,
            )
            if debug_hook is not None:
                debug_hook("g0_gm", g_m)
                debug_hook("g0_bm", b_hm3)
                debug_hook("g0_owy", o_wy)
            if use_parallel_conv:
                v_c_t.deallocate(True)
            q_n.deallocate(False); k_n.deallocate(False)
            g_m.deallocate(False); b_hm3.deallocate(False)
            o_rec = o_wy
            free_o_rec = True
        else:
            b_all_M = safe_reshape_tile(b_hm3, (1, self.H, M * self.Nh, 1)); b_hm3.deallocate(False)
            exp_g_hm = ttnn.exp(g_m, fast_and_approximate_mode=False); g_m.deallocate(False)
            self.get_k2(M, save_snaps=save_snaps).run(
                q_n, k_n, bufs["v_c"], exp_g_hm, b_all_M, state.S, bufs["k2_out"], snaps_S,
            )
            q_n.deallocate(False); k_n.deallocate(False)
            exp_g_hm.deallocate(False); b_all_M.deallocate(False)
            o_rec = bufs["k2_out"]
            free_o_rec = False

        # 5. RMSNormGated + wo + all_reduce (gate directly in [1, H, M, Dv] -> skips 1 copy + 1 transpose + 1 RM round-trip!)
        if fused:
            gated_hm = ttnn.mul(o_rec, g_s_M, input_tensor_b_activations=activation(ttnn.UnaryOpType.SILU))
            g_s_M.deallocate(False)
        else:
            g_s_h = safe_reshape_tile(g_s_M, (1, M, self.H, self.Dv)); g_s_M.deallocate(False)
            g_s_hm = ttnn.transpose(g_s_h, 1, 2); g_s_h.deallocate(False)
            gated_hm = ttnn.mul(o_rec, g_s_hm); g_s_hm.deallocate(False)
        if free_o_rec:
            o_rec.deallocate(True)
        if M >= 64 and (M % 32 == 0):
            # o_norm_w is per-head [1, 6, 1, 64]: normalize unit RMS with 1-op ttnn.rms_norm, then apply per-head weight!
            n_unit = ttnn.rms_norm(gated_hm, epsilon=self.norm_eps, compute_kernel_config=self.cfgs["hifi4_fp32"])
            gated_hm.deallocate(False)
            if fused:
                n_hm = ttnn.mul(n_unit, self.o_norm_w, dtype=ttnn.bfloat16)
            else:
                n_hm_f = ttnn.mul(n_unit, self.o_norm_w)
                n_hm = ttnn.typecast(n_hm_f, ttnn.bfloat16); n_hm_f.deallocate(True)
            n_unit.deallocate(True)
        else:
            n_hm = exact_rmsnorm(gated_hm, self.o_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16); gated_hm.deallocate(False)
        if fused:
            normed_all = ttnn.experimental.nlp_concat_heads(n_hm)
        else:
            n_h = ttnn.transpose(n_hm, 1, 2)
            normed_all = safe_reshape_tile(n_h, (1, 1, M, self.H * self.Dv)); n_h.deallocate(False)
        n_hm.deallocate(False)
        if gdp_wo_hook is not None:
            shards = [ttnn.to_torch(d)[0, 0, :vlen, :].float() for d in ttnn.get_device_tensors(normed_all)]
            gdp_wo_hook("gdp_wo", self.idx, torch.cat(shards, dim=-1))
        yp = ttnn.linear(normed_all, self.wo, dtype=ttnn.float32, program_config=pc_wo, memory_config=mem_act, compute_kernel_config=cfg)
        if debug_hook is not None:
            debug_hook("g0_normed", normed_all)
            debug_hook("g0_yp", yp)
        normed_all.deallocate(False)
        state.pos += vlen
        ar_out = all_reduce_tp(yp, memory_config=mem_act, consume_input=True)
        if debug_hook is not None:
            debug_hook("g0_ar", ar_out)
        return ar_out

    def forward_d3_inplace(
        self,
        x_bf16,
        state: GDPStateTT,
        M: int,
        bufs: dict,
        save_snaps: bool = False,
        snaps_S=None,
        snaps_conv=None,
        ar_links: int = 1,
    ):
        """S6-GDP: 4-launch fully fused FP32 GDP forward (wqkvgdb + 12-core super + wo + ar1!)."""
        cfg = self.cfgs["hifi4_fp32"]
        is_small = M <= 32
        pc_qkvgdb = self.pc_qkvgdb if is_small else None
        pc_wo = self.pc_wo if is_small else None
        mem_act = ttnn.L1_MEMORY_CONFIG if is_small else ttnn.DRAM_MEMORY_CONFIG

        qkvgdb = ttnn.linear(x_bf16, self.wqkvgdb, dtype=ttnn.float32, program_config=pc_qkvgdb, memory_config=mem_act, compute_kernel_config=cfg)

        # 1. Single 12-core Dv-split Super-Kernel: Conv1d+SiLU+L2 + Decay+3xHH+Readout+GatedRMSNorm -> L1 BF16 d3_norm!
        self.get_s6_super(M, save_snaps=save_snaps).run(
            qkvgdb, self.conv_w_k2, state.conv_packed, state.S, self.db_params_tt, self.o_norm_w,
            bufs["d3_norm"], snaps_S=snaps_S, snaps_C=snaps_conv,
        )
        qkvgdb.deallocate(False)

        # 2. Output projection + TP all-reduce
        yp = ttnn.linear(bufs["d3_norm"], self.wo, dtype=ttnn.float32, program_config=pc_wo, memory_config=mem_act, compute_kernel_config=cfg)
        return all_reduce_tp(yp, num_links=ar_links if is_small else 2, memory_config=mem_act, consume_input=True)

    def get_s6_super_batched(self, B: int, max_slots: int, first_row: int = 0) -> NemoChonkGDPSuper:
        if not hasattr(self, "_s6_super_batched"):
            self._s6_super_batched = {}
        key = (int(B), int(max_slots), int(first_row))
        op = self._s6_super_batched.get(key)
        if op is None:
            op = NemoChonkGDPSuper(
                self.md,
                num_heads=self.H,
                d_k=self.Dk,
                d_v=self.Dv,
                num_householder=self.Nh,
                steps=1,
                qkvg_col_tiles=146,
                gate_col_tile0=132,
                db_col_tile0=144,
                save_snaps=False,
                l2_eps=1e-6,
                norm_eps=self.norm_eps,
                batch_size=B,
                max_slots=max_slots,
                first_row=first_row,
            )
            self._s6_super_batched[key] = op
        return op

    def forward_d3_batched_inplace(
        self,
        x_bf16,
        S_pool,
        conv_pool,
        slot_ids_tt,
        B: int,
        max_slots: int,
        bufs: dict,
        ar_links: int = 1,
        slot_ids_out_tt=None,
        users: Optional[int] = None,
    ):
        """M3a batched decode GDP: wqkvgdb + B*12-core indexed NemoChonkGDPSuper + wo + all_reduce.

        Row b starts from state `slot_ids[b]` of the pools and stores its state as `slot_ids_out[b]` (default: the same).
        With `users`, rows 0..users-1 hold one token per user and the next `users` rows the token after it. These run
        after the first ones, so they can start from the states that those have stored.
        """
        cfg = self.cfgs["hifi4_fp32"]
        qkvgdb = ttnn.linear(
            x_bf16, self.wqkvgdb, dtype=ttnn.float32,
            program_config=self.pc_qkvgdb, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        lanes = users or B
        for first_row in range(0, B, lanes):
            self.get_s6_super_batched(lanes, max_slots, first_row).run(
                qkvgdb, self.conv_w_k2, conv_pool, S_pool, self.db_params_tt, self.o_norm_w,
                bufs["d3_norm"], slot_ids=slot_ids_tt, slot_ids_out=slot_ids_out_tt,
            )
        qkvgdb.deallocate(False)
        yp = ttnn.linear(
            bufs["d3_norm"], self.wo, dtype=ttnn.float32,
            program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg,
        )
        return all_reduce_tp(yp, num_links=ar_links, memory_config=ttnn.L1_MEMORY_CONFIG, consume_input=True)

    def deallocate(self):
        for t in (self.wqkvg, self.w_db, self.wqkvgdb, self.wo, self.neg_exp_A, self.dt_bias, self.db_params_tt, self.o_norm_w, self.conv_w_k2):
            t.deallocate(True)
        for lst in (self.q_conv, self.k_conv, self.v_conv):
            for t in lst:
                t.deallocate(True)


def build_gdp_valid_masks(md, M: int, valid_len: int, rep_mapper=None, Nh: int = 3) -> dict:
    """Build shared device masks (mask_g, mask_b, tail_sel) once per padded chunk for all 32 GDP layers."""
    if valid_len >= M:
        return {}
    rep = ttnn.ReplicateTensorToMesh(md) if rep_mapper is None else rep_mapper
    m_vec = torch.zeros((1, 1, M, 1), dtype=torch.float32)
    m_vec[0, 0, :valid_len, 0] = 1.0
    mask_g = ttnn.from_torch(m_vec, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    mask_b = ttnn.from_torch(m_vec.expand(1, 1, M, Nh).contiguous(), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    tail_sel = None
    if valid_len < 32 or (valid_len % 32 != 0):
        sel_pt = torch.zeros((1, 1, 32, 64), dtype=torch.bfloat16)
        if valid_len < 32:
            base_r = 32 + valid_len - 3
        else:
            t0 = min(((valid_len - 3) // 32) * 32, M - 64)
            base_r = valid_len - 3 - t0
        sel_pt[0, 0, 29, base_r] = 1.0
        sel_pt[0, 0, 30, base_r + 1] = 1.0
        sel_pt[0, 0, 31, base_r + 2] = 1.0
        tail_sel = ttnn.from_torch(sel_pt, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    return {"mask_g": mask_g, "mask_b": mask_b, "tail_sel": tail_sel}


def free_gdp_valid_masks(valid_masks: Optional[dict]) -> None:
    if not valid_masks:
        return
    for t in valid_masks.values():
        if t is not None:
            t.deallocate(True)
