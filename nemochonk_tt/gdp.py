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

from nemochonk_tt.ops import (
    all_reduce_tp,
    col_mapper,
    exact_rmsnorm,
    make_1d_mcast_cfg,
    rep_mapper,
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


def _l2_normalize_fp32(x, eps: float = 1e-6, scale: float = 1.0):
    """Exact PyTorch F.normalize(x, p=2, dim=-1, eps=1e-6) * scale in FP32."""
    sq = ttnn.mul(x, x)
    s = ttnn.sum(sq, dim=-1, keepdim=True)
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


@dataclass
class GDPStateTT:
    conv_q: List  # 3 tensors [1, 1, 1, 768] FP32
    conv_k: List  # 3 tensors [1, 1, 1, 2304] FP32
    conv_v: List  # 3 tensors [1, 1, 1, 1152] FP32
    S: object     # [1, 6, 128, 64] FP32

    def deallocate(self):
        for lst in (self.conv_q, self.conv_k, self.conv_v):
            for t in lst:
                t.deallocate(True)
        self.S.deallocate(True)


class GDPLayerTT:
    """Single NemoChonk GDP recurrent layer on 1x4 P300x2 mesh (TP=4, 6 heads/chip)."""

    def __init__(self, mesh_device, store, layer_idx: int, params: dict, cfgs: dict):
        self.md = mesh_device
        self.idx = layer_idx
        self.cfgs = cfgs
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
        self.wqkvg = to_weight_tile(mesh_device, wqkvg_h, shard="col", dtype=ttnn.bfloat16)
        self.w_db = to_weight_tile(mesh_device, w_db_h, shard="col", dtype=ttnn.bfloat16)
        self.wo = to_weight_tile(mesh_device, store.get(f"{p}.wo.weight"), shard="row", dtype=ttnn.bfloat16)
        self.pc_qkvg = make_1d_mcast_cfg(3072, 4608)
        self.pc_db = make_1d_mcast_cfg(3072, 64)
        self.pc_wo = make_1d_mcast_cfg(384, 3072)

        # Conv1d weights [C, 4] -> 4 tensors of [1, 1, 1, C/4] FP32
        self.q_conv = _upload_conv_weights(mesh_device, store.get(f"{p}.q_conv1d.weight"))
        self.k_conv = _upload_conv_weights(mesh_device, store.get(f"{p}.k_conv1d.weight"))
        self.v_conv = _upload_conv_weights(mesh_device, store.get(f"{p}.v_conv1d.weight"))

        # Decay params: precompute -exp(A_log) [1, 6, 1, 1] and dt_bias [1, 6, 1, 1] FP32
        neg_exp_A = -torch.exp(store.get(f"{p}.decay.A_log").float())
        dt_bias = store.get(f"{p}.decay.dt_bias").float()
        self.neg_exp_A = _shard_1d_to_heads_fp32(mesh_device, neg_exp_A, tp=4)
        self.dt_bias = _shard_1d_to_heads_fp32(mesh_device, dt_bias, tp=4)

        # o_norm weight [1536] -> per-chip [1, 6, 1, 64] FP32
        o_norm_w = store.get(f"{p}.o_norm.weight").float().reshape(1, self.H_total, 1, self.Dv)
        mapper_h = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, 1))
        self.o_norm_w = ttnn.from_torch(
            o_norm_w,
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper_h,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def init_state(self) -> GDPStateTT:
        rep = rep_mapper(self.md)
        z_q = [ttnn.from_torch(torch.zeros((1, 1, 1, self.H * self.Dk), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(3)]
        z_k = [ttnn.from_torch(torch.zeros((1, 1, 1, self.H * self.Nh * self.Dk), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(3)]
        z_v = [ttnn.from_torch(torch.zeros((1, 1, 1, self.H * self.Nh * self.Dv), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep) for _ in range(3)]
        S = ttnn.from_torch(torch.zeros((1, self.H, self.Dk, self.Dv), dtype=torch.float32), device=self.md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
        return GDPStateTT(conv_q=z_q, conv_k=z_k, conv_v=z_v, S=S)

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
        y = all_reduce_tp(y_partial, memory_config=ttnn.L1_MEMORY_CONFIG)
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

        q_h = ttnn.reshape(q_c, (1, self.H, 1, self.Dk)); q_c.deallocate(True)
        k_all = ttnn.reshape(k_c, (1, self.H, self.Nh, self.Dk)); k_c.deallocate(True)
        v_all = ttnn.reshape(v_c, (1, self.H, self.Nh, self.Dv)); v_c.deallocate(True)
        q_n = _l2_normalize_fp32(q_h, eps=1e-6, scale=self.q_scale); q_h.deallocate(True)
        k_n = _l2_normalize_fp32(k_all, eps=1e-6, scale=1.0); k_all.deallocate(True)

        d_h = ttnn.reshape(decay_6, (1, self.H, 1, 1)); decay_6.deallocate(True)
        dpb = ttnn.add(d_h, self.dt_bias); d_h.deallocate(True)
        sp = ttnn.softplus(dpb); dpb.deallocate(True)
        g = ttnn.mul(self.neg_exp_A, sp); sp.deallocate(True)
        exp_g = ttnn.exp(g, fast_and_approximate_mode=False); g.deallocate(True)
        b_sig = ttnn.sigmoid(beta_18); beta_18.deallocate(True)
        b_all = ttnn.reshape(b_sig, (1, self.H, self.Nh, 1)); b_sig.deallocate(True)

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
        g_h = ttnn.reshape(gate_lin, (1, self.H, 1, self.Dv)); gate_lin.deallocate(True)
        g_s = ttnn.silu(g_h); g_h.deallocate(True)
        gated = ttnn.mul(o_h, g_s); o_h.deallocate(True); g_s.deallocate(True)
        n_h = exact_rmsnorm(gated, self.o_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16); gated.deallocate(True)
        normed = ttnn.reshape(n_h, (1, 1, 1, self.H * self.Dv)); n_h.deallocate(True)
        yp = ttnn.linear(normed, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        normed.deallocate(True)
        return all_reduce_tp(yp, memory_config=ttnn.L1_MEMORY_CONFIG)

    def forward_verify_M_inplace(self, x_bf16, state: GDPStateTT, M: int, snaps: List[GDPStateTT]):
        """Trace-safe M-row verify (M in {2, 4}): batched wqkvg/w_db/decay/beta/gate/o_norm/wo
        + exact sequential per-row conv & Householder updates with per-row state snapshots."""
        cfg = self.cfgs["hifi4_fp32"]
        qkvg = ttnn.linear(x_bf16, self.wqkvg, dtype=ttnn.float32, program_config=self.pc_qkvg, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        db = ttnn.linear(x_bf16, self.w_db, dtype=ttnn.float32, program_config=self.pc_db, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)

        # Hoisted batched decay, beta, and gate_silu across all M rows (1 launch each instead of M!)
        decay_M = ttnn.slice(db, [0, 0, 0, 0], [1, 1, M, self.H])
        d_m = ttnn.reshape(decay_M, (1, M, self.H, 1)); decay_M.deallocate(True)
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

            q_h = ttnn.reshape(q_c, (1, self.H, 1, self.Dk)); q_c.deallocate(True)
            k_all = ttnn.reshape(k_c, (1, self.H, self.Nh, self.Dk)); k_c.deallocate(True)
            v_all = ttnn.reshape(v_c, (1, self.H, self.Nh, self.Dv)); v_c.deallocate(True)
            q_n = _l2_normalize_fp32(q_h, eps=1e-6, scale=self.q_scale); q_h.deallocate(True)
            k_n = _l2_normalize_fp32(k_all, eps=1e-6, scale=1.0); k_all.deallocate(True)

            exp_g = ttnn.slice(exp_g_hm, [0, 0, r, 0], [1, self.H, r + 1, 1])
            b_r = ttnn.slice(b_sig_M, [0, 0, r, 0], [1, 1, r + 1, self.H * self.Nh])
            b_all = ttnn.reshape(b_r, (1, self.H, self.Nh, 1)); b_r.deallocate(True)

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
            o_flat_r = ttnn.reshape(o_h, (1, 1, 1, self.H * self.Dv)); o_h.deallocate(True)
            o_rows.append(o_flat_r)

        qkvg.deallocate(True)
        exp_g_hm.deallocate(True)
        b_sig_M.deallocate(True)

        # Hoisted batched gate multiply + o_norm across all M rows (1 launch instead of M!)
        o_cat = ttnn.concat(o_rows, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
        for orow in o_rows:
            orow.deallocate(True)
        gated_flat = ttnn.mul(o_cat, g_s_M); o_cat.deallocate(True); g_s_M.deallocate(True)
        gated_h = ttnn.reshape(gated_flat, (1, M, self.H, self.Dv)); gated_flat.deallocate(True)
        gated_hm = ttnn.transpose(gated_h, 1, 2); gated_h.deallocate(True)
        n_hm = exact_rmsnorm(gated_hm, self.o_norm_w, self.norm_eps, out_dtype=ttnn.bfloat16); gated_hm.deallocate(True)
        n_h = ttnn.transpose(n_hm, 1, 2); n_hm.deallocate(True)
        normed_all = ttnn.reshape(n_h, (1, 1, M, self.H * self.Dv)); n_h.deallocate(True)
        yp = ttnn.linear(normed_all, self.wo, dtype=ttnn.float32, program_config=self.pc_wo, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=cfg)
        normed_all.deallocate(True)
        return all_reduce_tp(yp, memory_config=ttnn.L1_MEMORY_CONFIG)

    def deallocate(self):
        for t in (self.wqkvg, self.w_db, self.wo, self.neg_exp_A, self.dt_bias, self.o_norm_w):
            t.deallocate(True)
        for lst in (self.q_conv, self.k_conv, self.v_conv):
            for t in lst:
                t.deallocate(True)
