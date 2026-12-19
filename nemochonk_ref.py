"""Standalone pure-PyTorch CPU reference for NemoChonk-Nano-95B-A7B-Preview (text stack).

Written directly from Mistral's reference vLLM fork:
  https://github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3
  (/home/ttuser/work/upstream/mistral-nemochonk-vllm)

Status: UNVALIDATED until cross-checked against an independent implementation
(e.g. llama.cpp PR #35028 on CPU or Mistral's vLLM fork on GPU).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

# OCP MXFP4 E2M1 table (vllm/model_executor/layers/quantization/online/mxfp4.py:50-60)
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def decode_mxfp4(w_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode packed OCP MXFP4 (U8 [R, C/2]) + UE8M0 scale (U8 [R, C/32]) to exact float32 [R, C]."""
    R, C_half = w_u8.shape
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.empty((R, C_half * 2), dtype=torch.float32)
    vals[:, 0::2] = FP4_LUT[lo]
    vals[:, 1::2] = FP4_LUT[hi]
    scales = torch.ldexp(torch.ones(scale_u8.shape, dtype=torch.float32), scale_u8.to(torch.int32) - 127)
    return vals * scales.repeat_interleave(32, dim=1)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Standard RMSNorm in FP32 (wide_residual.py:73-77)."""
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)) * weight.float()


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Non-gated tanh-clamped squared-ReLU (mlp.py:32-38)."""
    xf = x.float()
    c = clamp_scale * torch.tanh(xf / clamp_scale)
    r = F.relu(c)
    return r * r


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    """Mix [T, R, D] streams via sigmoid(read_logit) (wide_residual.py:441-444)."""
    factors = torch.sigmoid(read_logit.float())  # [R]
    return torch.einsum("r,trd->td", factors, streams.float())


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    """Update [T, R, D] streams (wide_residual.py:472-482)."""
    w = (2.0 * torch.sigmoid(write_logit.float())).view(1, -1, 1)
    ret = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(1, -1, 1)
    return streams.float() * ret + update.float().unsqueeze(1) * w


def sigmoid_bias_topk(
    logits: torch.Tensor,
    router_biases: torch.Tensor,
    topk: int = 10,
    routed_scale: float = 3.16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Score-space sigmoid routing with load-balancing bias (moe.py:50-100)."""
    lf = logits.float()
    scores = torch.sigmoid(lf)
    keys = scores + router_biases.float().unsqueeze(0)  # bias_space="score"
    _, topk_ids = torch.topk(keys, k=topk, dim=-1, sorted=True)
    sel_scores = torch.gather(scores, -1, topk_ids)
    weights = sel_scores / sel_scores.sum(dim=-1, keepdim=True) * routed_scale
    return topk_ids, weights


@dataclass
class SublayerBlock:
    """Grouped sublayer block matching blocks_of_sublayers(hybrid_layer_pattern) in model.py:1196."""
    mixer_idx: int          # sublayer index for mixer ('M' or '*')
    mixer_type: str         # 'M' (gdp) or '*' (dsa)
    ffn_idx: Optional[int]  # sublayer index for following FFN ('-' or 'E'), or None
    ffn_type: Optional[str] # '-' (dense) or 'E' (shortcut_moe), or None


def parse_sublayer_blocks(pattern: str) -> List[SublayerBlock]:
    """Group consecutive (mixer, optional ffn) sublayers from hybrid_layer_pattern."""
    blocks: List[SublayerBlock] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        assert ch in ("M", "*"), f"Expected mixer 'M' or '*' at {i}, got {ch!r}"
        if i + 1 < n and pattern[i + 1] == "E":
            # Shortcut MoE shares its mixer's checkpoint layer index (e.g. *E at 5,6 -> layers.5.*)
            blocks.append(SublayerBlock(i, ch, i, "E"))
            i += 2
        elif i + 1 < n and pattern[i + 1] == "-":
            # Dense FFN has its own checkpoint layer index (e.g. M- at 0,1 -> layers.0.* and layers.1.*)
            blocks.append(SublayerBlock(i, ch, i + 1, "-"))
            i += 2
        else:
            blocks.append(SublayerBlock(i, ch, None, None))
            i += 1
    return blocks


@dataclass
class LayerState:
    # GDP recurrent state
    conv_q: Optional[torch.Tensor] = None   # [3, q_dim]
    conv_k: Optional[torch.Tensor] = None   # [3, k_dim]
    conv_v: Optional[torch.Tensor] = None   # [3, v_dim]
    ssm_state: Optional[torch.Tensor] = None  # [n_heads, qk_dim, v_dim] FP32
    # DSA KV + indexer K cache
    k_cache: Optional[torch.Tensor] = None  # [seq, head_dim]
    v_cache: Optional[torch.Tensor] = None  # [seq, head_dim]
    idx_k_cache: Optional[torch.Tensor] = None  # [seq, idx_head_dim]


class WeightStore:
    """Abstraction over either in-memory dict (tiny unit tests) or memory-mapped safetensors shards."""

    def __init__(self, model_dir: Optional[Path] = None, tensors: Optional[Dict[str, torch.Tensor]] = None):
        self._mem = tensors
        self._handles = {}
        self._wmap = {}
        if model_dir is not None:
            idx = json.loads((model_dir / "consolidated.safetensors.index.json").read_text())
            self._wmap = idx["weight_map"]
            for sp in sorted(model_dir.glob("consolidated-*.safetensors")):
                self._handles[sp.name] = safe_open(str(sp), framework="pt", device="cpu")
        self.accessed: set[str] = set()

    def keys(self):
        return self._mem.keys() if self._mem is not None else self._wmap.keys()

    def has(self, name: str) -> bool:
        return (name in self._mem) if self._mem is not None else (name in self._wmap)

    def get(self, name: str) -> torch.Tensor:
        self.accessed.add(name)
        if self._mem is not None:
            return self._mem[name]
        return self._handles[self._wmap[name]].get_tensor(name)


def audit_checkpoint_keys(wmap_keys: set[str], loaded_keys: set[str]) -> dict:
    """Strict key audit: every unloaded key must be in an explicit justified non-text allow-list."""
    allow_prefixes = (
        "vision_encoder.",
        "vision_language_adapter.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "mtp_",
    )
    unloaded = sorted(wmap_keys - loaded_keys)
    unexpected = []
    allowed_counts = {"vision": 0, "mtp": 0, "qscale_weight": 0, "unused_experts": 0}
    for k in unloaded:
        if k.startswith(allow_prefixes):
            if k.startswith("mtp_"):
                allowed_counts["mtp"] += 1
            else:
                allowed_counts["vision"] += 1
        elif k.endswith(".qscale_weight"):
            allowed_counts["qscale_weight"] += 1
        elif ".experts." in k:
            allowed_counts["unused_experts"] += 1
        else:
            unexpected.append(k)
    return {"allowed_unloaded": allowed_counts, "unexpected_unloaded": unexpected, "passed": len(unexpected) == 0}


class NemoChonkRef:
    """Standalone pure-PyTorch CPU reference for NemoChonk-Nano-95B text stack."""

    def __init__(self, params: dict, store: WeightStore):
        self.p = params
        self.store = store
        self.dim = params["dim"]
        self.n_heads = params["n_heads"]
        self.n_kv_heads = params["n_kv_heads"]
        self.head_dim = params["head_dim"]
        self.norm_eps = params["norm_eps"]
        self.num_residuals = params["residual"]["wide_residual"]["num_residuals"]
        self.max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
        self.clamp_scale = params["squared_relu_tanh_clamp_scale"]
        self.gdp_cfg = params["gdp"]
        self.dsa_cfg = params["dsa"]
        self.moe_cfg = params["moe"]
        self.blocks = parse_sublayer_blocks(params["hybrid_layer_pattern"])

    def init_states(self) -> Dict[int, LayerState]:
        return {b.mixer_idx: LayerState() for b in self.blocks}

    def _causal_conv1d_silu(
        self, x: torch.Tensor, w: torch.Tensor, prev: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal depthwise conv1d (kernel_size=4) + SiLU (gdp.py:1314). x: [T, C], w: [C, K]."""
        T, C = x.shape
        K = w.shape[1]
        if prev is None:
            prev = torch.zeros((K - 1, C), dtype=torch.float32)
        seq = torch.cat([prev.float(), x.float()], dim=0)  # [T + K - 1, C]
        # F.conv1d expects [B, C, L], weight [C, 1, K]
        out = F.conv1d(seq.T.unsqueeze(0), w.float().unsqueeze(1), groups=C).squeeze(0).T  # [T, C]
        out = F.silu(out)
        new_prev = seq[-(K - 1) :].clone()
        return out, new_prev

    def _gdp_forward(self, idx: int, x: torch.Tensor, st: LayerState) -> torch.Tensor:
        """Gated DeltaProduct recurrent mixer with num_householder=3 (gdp.py:121-139, 792-798, 930-970)."""
        p = f"layers.{idx}.attention"
        T = x.shape[0]
        H = self.gdp_cfg["n_qk_heads"]
        Dk = self.gdp_cfg["qk_head_dim"]
        Dv = self.gdp_cfg["v_head_dim"]
        Nh = self.gdp_cfg["num_householder"]

        q_lin = F.linear(x.float(), self.store.get(f"{p}.wq.weight").float())
        k_lin = F.linear(x.float(), self.store.get(f"{p}.wk.weight").float())
        v_lin = F.linear(x.float(), self.store.get(f"{p}.wv.weight").float())
        gate = F.linear(x.float(), self.store.get(f"{p}.wo_gate.weight").float())
        decay_lin = F.linear(x.float(), self.store.get(f"{p}.w_decay.weight").float())  # [T, H]
        beta_lin = F.linear(x.float(), self.store.get(f"{p}.w_beta.weight").float())    # [T, H*Nh]

        q_c, st.conv_q = self._causal_conv1d_silu(q_lin, self.store.get(f"{p}.q_conv1d.weight"), st.conv_q)
        k_c, st.conv_k = self._causal_conv1d_silu(k_lin, self.store.get(f"{p}.k_conv1d.weight"), st.conv_k)
        v_c, st.conv_v = self._causal_conv1d_silu(v_lin, self.store.get(f"{p}.v_conv1d.weight"), st.conv_v)

        q = q_c.view(T, H, Dk)
        k = k_c.view(T, H, Nh, Dk)
        v = v_c.view(T, H, Nh, Dv)
        # L2-normalize q and k per head (gdp.py:200, 351), scale q by 1/sqrt(Dk) (gdp.py:344)
        q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (Dk ** -0.5)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)

        A_log = self.store.get(f"{p}.decay.A_log").float()
        dt_bias = self.store.get(f"{p}.decay.dt_bias").float()
        # g = -exp(A_log) * softplus(decay + dt_bias), beta = sigmoid(beta_logits) (gdp.py:934-936)
        g = -torch.exp(A_log).unsqueeze(0) * F.softplus(decay_lin + dt_bias.unsqueeze(0))  # [T, H]
        exp_g = torch.exp(g)  # [T, H]
        beta = torch.sigmoid(beta_lin.view(T, H, Nh))  # [T, H, Nh]

        if st.ssm_state is None:
            st.ssm_state = torch.zeros((H, Dk, Dv), dtype=torch.float32)
        S = st.ssm_state

        outs = []
        for t in range(T):
            # Step 0 applies token decay; steps 1..Nh-1 apply zero log-decay (gdp.py:137-138)
            S = S * exp_g[t].view(H, 1, 1)
            for h in range(Nh):
                kh = k[t, :, h, :]   # [H, Dk]
                vh = v[t, :, h, :]   # [H, Dv]
                bh = beta[t, :, h]   # [H]
                v_pred = torch.einsum("hd,hdv->hv", kh, S)
                delta = bh.unsqueeze(-1) * (vh - v_pred)
                S = S + torch.einsum("hd,hv->hdv", kh, delta)
            # Only final Householder step reads state with q (gdp.py:136)
            o_t = torch.einsum("hd,hdv->hv", q[t], S)  # [H, Dv]
            outs.append(o_t.reshape(H * Dv))
        st.ssm_state = S
        o = torch.stack(outs, dim=0)  # [T, H*Dv]

        # RMSNormGated(group_size=Dv, norm_before_gate=False, activation="silu") (gdp.py:792-798)
        gated = o * F.silu(gate)
        o_norm_w = self.store.get(f"{p}.o_norm.weight").float().view(H, Dv)
        gated_h = gated.view(T, H, Dv)
        var = (gated_h * gated_h).mean(dim=-1, keepdim=True)
        normed = (gated_h * torch.rsqrt(var + self.norm_eps) * o_norm_w.unsqueeze(0)).view(T, H * Dv)
        return F.linear(normed, self.store.get(f"{p}.wo.weight").float())

    def _dsa_forward(self, idx: int, x: torch.Tensor, st: LayerState) -> torch.Tensor:
        """Sparse MQA (n_heads=16, n_kv_heads=1, head_dim=256, nope) + top-2048 indexer (sparse_mqa.py:1-25)."""
        p = f"layers.{idx}.attention"
        T = x.shape[0]
        q = F.linear(x.float(), self.store.get(f"{p}.wq.weight").float()).view(T, self.n_heads, self.head_dim)
        k = F.linear(x.float(), self.store.get(f"{p}.wk.weight").float())  # [T, head_dim] (n_kv_heads=1)
        v = F.linear(x.float(), self.store.get(f"{p}.wv.weight").float())  # [T, head_dim]

        prev_len = 0 if st.k_cache is None else st.k_cache.shape[0]
        st.k_cache = k if st.k_cache is None else torch.cat([st.k_cache, k], dim=0)
        st.v_cache = v if st.v_cache is None else torch.cat([st.v_cache, v], dim=0)
        S_len = st.k_cache.shape[0]

        # Indexer K cache update
        ip = f"{p}.indexer"
        if self.store.has(f"{ip}.wk.weight"):
            idx_k = F.linear(x.float(), self.store.get(f"{ip}.wk.weight").float())
            idx_k = F.layer_norm(
                idx_k, (self.dsa_cfg["head_dim"],),
                self.store.get(f"{ip}.k_norm.weight").float(),
                self.store.get(f"{ip}.k_norm.bias").float(),
                self.dsa_cfg["norm_eps"],
            )
            st.idx_k_cache = idx_k if st.idx_k_cache is None else torch.cat([st.idx_k_cache, idx_k], dim=0)
            # Only need indexer topk when S_len > topk
            use_topk = S_len > self.dsa_cfg["topk"]
            if use_topk:
                qn = F.layer_norm(
                    x.float(), (self.dim,),
                    self.store.get(f"{ip}.q_input_norm.weight").float(),
                    self.store.get(f"{ip}.q_input_norm.bias").float(),
                    self.dsa_cfg["norm_eps"],
                )
                idx_q = F.linear(qn, self.store.get(f"{ip}.wq_b.weight").float()).view(
                    T, self.dsa_cfg["n_heads"], self.dsa_cfg["head_dim"]
                )
                idx_w = F.linear(x.float(), self.store.get(f"{ip}.weights_proj.weight").float())  # [T, n_idx_heads]
        else:
            use_topk = False

        scale = self.head_dim ** -0.5
        outs = []
        for t in range(T):
            cur_len = prev_len + t + 1
            if use_topk and cur_len > self.dsa_cfg["topk"]:
                # Indexer score: sum_h w_h * relu(q_h @ k_cache[:cur_len]^T)
                isc = F.relu(torch.einsum("hd,sd->hs", idx_q[t], st.idx_k_cache[:cur_len]))
                tot_sc = torch.einsum("h,hs->s", idx_w[t], isc)
                sel = torch.topk(tot_sc, k=self.dsa_cfg["topk"], dim=-1).indices
                kt = st.k_cache[sel]
                vt = st.v_cache[sel]
            else:
                kt = st.k_cache[:cur_len]
                vt = st.v_cache[:cur_len]
            attn_logits = torch.einsum("hd,sd->hs", q[t], kt) * scale
            probs = torch.softmax(attn_logits, dim=-1)
            o_t = torch.einsum("hs,sd->hd", probs, vt).reshape(self.n_heads * self.head_dim)
            outs.append(o_t)
        o = torch.stack(outs, dim=0)
        return F.linear(o, self.store.get(f"{p}.wo.weight").float())

    def _dense_ffn(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """Dense clamped squared-ReLU FFN (mlp.py:66-109)."""
        p = f"layers.{idx}.ffn.ffn"
        h = clamped_relu2(F.linear(x.float(), self.store.get(f"{p}.w1.weight").float()), self.clamp_scale)
        return F.linear(h, self.store.get(f"{p}.w2.weight").float())

    def _shortcut_moe(self, idx: int, ffn_in: torch.Tensor, shortcut_in: torch.Tensor) -> torch.Tensor:
        """Shortcut Latent MoE (moe.py:424-453): shared on ffn_in, routed on pre-mixer shortcut_in."""
        p = f"layers.{idx}"
        # 1. Shared expert on ffn_in
        sh_h = clamped_relu2(F.linear(ffn_in.float(), self.store.get(f"{p}.shared_experts.w1.weight").float()), self.clamp_scale)
        shared_out = F.linear(sh_h, self.store.get(f"{p}.shared_experts.w2.weight").float())

        # 2. Router & latent bottleneck on shortcut_in (moe.py:446-452)
        router_logits = F.linear(shortcut_in.float(), self.store.get(f"{p}.gate.weight").float())
        router_biases = self.store.get(f"{p}.router_biases").float()
        topk_ids, topk_weights = sigmoid_bias_topk(
            router_logits, router_biases,
            topk=self.moe_cfg["num_experts_per_tok"],
            routed_scale=self.moe_cfg["routed_scale"],
        )
        z = F.linear(shortcut_in.float(), self.store.get(f"{p}.routed_expert_down_proj.weight").float())  # [T, 768]

        T = z.shape[0]
        routed_lat = torch.zeros_like(z)
        # Group by unique active experts to minimize MXFP4 decode calls
        unique_experts = topk_ids.unique().tolist()
        for e in unique_experts:
            w1_raw = self.store.get(f"{p}.experts.{e}.w1.weight")
            w2_raw = self.store.get(f"{p}.experts.{e}.w2.weight")
            if w1_raw.dtype == torch.uint8:
                w1 = decode_mxfp4(w1_raw, self.store.get(f"{p}.experts.{e}.w1.weight_scale"))
                w2 = decode_mxfp4(w2_raw, self.store.get(f"{p}.experts.{e}.w2.weight_scale"))
            else:
                w1, w2 = w1_raw.float(), w2_raw.float()
            # Find all (token, k) pairs selecting expert e
            mask = (topk_ids == e)
            tok_idxs, k_idxs = torch.where(mask)
            h_e = clamped_relu2(F.linear(z[tok_idxs], w1), self.clamp_scale)
            y_e = F.linear(h_e, w2)
            w_e = topk_weights[tok_idxs, k_idxs].unsqueeze(-1)
            routed_lat.index_add_(0, tok_idxs, y_e * w_e)

        # Latent RMSNorm AFTER routed experts, BEFORE up_proj (moe.py:450-451)
        routed_lat = rms_norm(routed_lat, self.store.get(f"{p}.routed_expert_norm.weight"), self.norm_eps)
        routed_out = F.linear(routed_lat, self.store.get(f"{p}.routed_expert_up_proj.weight").float())
        return routed_out + shared_out

    def forward(self, token_ids: List[int], states: Optional[Dict[int, LayerState]] = None) -> Tuple[torch.Tensor, Dict[int, LayerState]]:
        """Forward pass returning last-position FP32 logits [vocab_size] and updated states."""
        if states is None:
            states = self.init_states()
        ids = torch.tensor(token_ids, dtype=torch.long)
        emb = self.store.get("tok_embeddings.weight")[ids].float()  # [T, dim]
        # Wide residual stream init: repeat across num_residuals=3 (model.py:798)
        streams = emb.unsqueeze(1).repeat(1, self.num_residuals, 1)  # [T, 3, dim]

        for blk in self.blocks:
            mi = blk.mixer_idx
            # Pre-mixer read for attention/GDP
            attn_in = rms_norm(
                wide_read(streams, self.store.get(f"layers.{mi}.attention_connection.reader.read_logit")),
                self.store.get(f"layers.{mi}.attention_norm.weight"),
                self.norm_eps,
            )
            # If followed by shortcut MoE, read shortcut BEFORE mixer updates streams (model.py:553-655)
            shortcut_in = None
            if blk.ffn_type == "E":
                fi = blk.ffn_idx
                shortcut_in = rms_norm(
                    wide_read(streams, self.store.get(f"layers.{fi}.shortcut_moe_reader.read_logit")),
                    self.store.get(f"layers.{fi}.shortcut_moe_pre_norm.weight"),
                    self.norm_eps,
                )

            if blk.mixer_type == "M":
                mixer_out = self._gdp_forward(mi, attn_in, states[mi])
            else:
                mixer_out = self._dsa_forward(mi, attn_in, states[mi])

            streams = wide_write(
                streams,
                mixer_out,
                self.store.get(f"layers.{mi}.attention_connection.writer.write_logit"),
                self.store.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"),
                self.max_forget,
            )

            if blk.ffn_idx is not None:
                fi = blk.ffn_idx
                ffn_in = rms_norm(
                    wide_read(streams, self.store.get(f"layers.{fi}.ffn_connection.reader.read_logit")),
                    self.store.get(f"layers.{fi}.ffn_norm.weight"),
                    self.norm_eps,
                )
                if blk.ffn_type == "-":
                    ffn_out = self._dense_ffn(fi, ffn_in)
                else:
                    ffn_out = self._shortcut_moe(fi, ffn_in, shortcut_in)
                streams = wide_write(
                    streams,
                    ffn_out,
                    self.store.get(f"layers.{fi}.ffn_connection.writer.write_logit"),
                    self.store.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                    self.max_forget,
                )

        # Final wide residual readout + norm + untied LM head (FP32 logits, params.json unemb_logits_in_fp32=true)
        h_final = rms_norm(
            wide_read(streams[-1:], self.store.get("wide_residual_readout.read_logit")),
            self.store.get("norm.weight"),
            self.norm_eps,
        )
        logits = F.linear(h_final, self.store.get("output.weight").float()).squeeze(0)
        return logits, states
