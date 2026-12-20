"""Stage 1.2 supplement: MTP head BF16 -> BFP8_B CPU simulation.

Measures on-disk weight exactness stats for all MTP non-expert linear weights
(mtp_linear, mtp_layers.0.attention.*, shared_experts.*, gate, down/up_proj)
and compares MTPHeadRef in FP32/BF16 vs BFP8_B over 32 sequential draft steps.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import NemoChonkRef, WeightStore, clamped_relu2, decode_mxfp4, rms_norm, sigmoid_bias_topk, wide_read, wide_write
from quant.bfp_sim import quantize_bfp8_b


class MTPHeadRefPure:
    def __init__(self, store, params: dict):
        self.store = store
        self.eps = params["norm_eps"]
        self.clamp_scale = params["squared_relu_tanh_clamp_scale"]
        self.n_heads = params["n_heads"]
        self.head_dim = params["head_dim"]
        self.topk = params["moe"]["num_experts_per_tok"]
        self.routed_scale = params["moe"]["routed_scale"]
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
        self.k_cache, self.v_cache = [], []

    def step(self, token_id: int, hidden_state: torch.Tensor):
        e = rms_norm(self.emb_w[token_id].unsqueeze(0), self.norm_e, self.eps)
        h = rms_norm(hidden_state.float().unsqueeze(0), self.norm_h, self.eps)
        x = F.linear(torch.cat([e, h], dim=-1), self.mtp_linear)
        residual = x
        normed_attn = rms_norm(x, self.attn_norm, self.eps)
        q = F.linear(normed_attn, self.wq).view(self.n_heads, self.head_dim)
        k = F.linear(normed_attn, self.wk).view(1, self.head_dim)
        v = F.linear(normed_attn, self.wv).view(1, self.head_dim)
        self.k_cache.append(k); self.v_cache.append(v)
        K = torch.cat(self.k_cache, dim=0); V = torch.cat(self.v_cache, dim=0)
        probs = F.softmax((q @ K.t()) * self.scale, dim=-1)
        attn_out = F.linear((probs @ V).reshape(1, self.n_heads * self.head_dim), self.wo)
        residual = residual + attn_out
        normed_ffn = rms_norm(residual, self.ffn_norm, self.eps)
        routed_in = rms_norm(x, self.sc_norm, self.eps)
        sh_out = F.linear(clamped_relu2(F.linear(normed_ffn, self.sh_w1), self.clamp_scale), self.sh_w2)
        ids, rw = sigmoid_bias_topk(F.linear(routed_in, self.gate_w), self.router_biases, topk=self.topk, routed_scale=self.routed_scale)
        lat = F.linear(routed_in, self.down_proj)
        routed_lat = torch.zeros_like(lat)
        for k_i in range(self.topk):
            eid = int(ids[0, k_i].item()); wv = float(rw[0, k_i].item())
            raw1 = self.store.get(f"mtp_layers.0.experts.{eid}.w1.weight")
            w1 = decode_mxfp4(raw1, self.store.get(f"mtp_layers.0.experts.{eid}.w1.weight_scale")) if raw1.dtype == torch.uint8 else raw1.float()
            raw2 = self.store.get(f"mtp_layers.0.experts.{eid}.w2.weight")
            w2 = decode_mxfp4(raw2, self.store.get(f"mtp_layers.0.experts.{eid}.w2.weight_scale")) if raw2.dtype == torch.uint8 else raw2.float()
            routed_lat += F.linear(clamped_relu2(F.linear(lat, w1), self.clamp_scale) * wv, w2)
        routed_out = F.linear(rms_norm(routed_lat, self.routed_norm, self.eps), self.up_proj)
        h_out = rms_norm(residual + routed_out + sh_out, self.mtp_norm, self.eps)
        return h_out[0], F.linear(h_out, self.lm_head_w)[0]

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
EVAL_SET = Path("/home/ttuser/work/nemochonk/quant/eval_set_v1.json")
OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/stage1_mtp_results.json")

MTP_LINEAR_KEYS = [
    ("mtp_linear.weight", 1),
    ("mtp_layers.0.attention.wq.weight", 4),
    ("mtp_layers.0.attention.wk.weight", 1),
    ("mtp_layers.0.attention.wv.weight", 1),
    ("mtp_layers.0.attention.wo.weight", 4),
    ("mtp_layers.0.shared_experts.w1.weight", 4),
    ("mtp_layers.0.shared_experts.w2.weight", 4),
    ("mtp_layers.0.gate.weight", 1),
    ("mtp_layers.0.routed_expert_down_proj.weight", 1),
    ("mtp_layers.0.routed_expert_up_proj.weight", 1),
]


class MTPBfp8Store:
    def __init__(self, base: WeightStore, quant_keys: set):
        self.base = base
        self.quant_keys = quant_keys
        self.cache = {}

    def get(self, key: str) -> torch.Tensor:
        if key in self.quant_keys:
            if key not in self.cache:
                self.cache[key] = quantize_bfp8_b(self.base.get(key), block_dim=0).to(torch.bfloat16)
            return self.cache[key]
        return self.base.get(key)


def main():
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    params = json.loads((MODEL_DIR / "params.json").read_text())
    base = WeightStore(MODEL_DIR)

    # 1. On-disk stats
    tot_params, tot_sig, tot_err, max_a, exact_n = 0, 0.0, 0.0, 0.0, 0
    bytes_bf16_chip, bytes_bfp8_chip = 0.0, 0.0
    per_key = {}
    for k, div in MTP_LINEAR_KEYS:
        w = base.get(k)
        wq = quantize_bfp8_b(w, block_dim=0).to(torch.bfloat16)
        r, q = w.float(), wq.float()
        diff = r - q
        sp = float(r.pow(2).sum().item())
        ep = float(diff.pow(2).sum().item())
        tot_params += int(w.numel())
        tot_sig += sp
        tot_err += ep
        max_a = max(max_a, float(diff.abs().max().item()))
        exact_n += int((diff == 0).sum().item())
        bytes_bf16_chip += (w.numel() * 2.0) / div
        bytes_bfp8_chip += (w.numel() * 1.0625) / div
        per_key[k] = {
            "shape": list(w.shape),
            "tp_div": div,
            "sqnr_db": round(10.0 * math.log10(sp / max(ep, 1e-30)), 2),
        }

    # 2. Extract 32 real target hidden states from prompt 0 of eval_set_v1
    ev = json.loads(EVAL_SET.read_text())
    toks = ev["prompts"][0]["token_ids"][:33]
    # Run base model on 32 tokens to get real pre-norm hidden states
    model = NemoChonkRef(params, base)
    states = model.init_states()
    ids = torch.tensor(toks[:32], dtype=torch.long)
    emb = base.get("tok_embeddings.weight")[ids].float()
    streams = emb.unsqueeze(1).repeat(1, model.num_residuals, 1).contiguous()
    for blk in model.blocks:
        mi = blk.mixer_idx
        attn_in = rms_norm(wide_read(streams, base.get(f"layers.{mi}.attention_connection.reader.read_logit")), base.get(f"layers.{mi}.attention_norm.weight"), model.norm_eps)
        sc_in = rms_norm(wide_read(streams, base.get(f"layers.{blk.ffn_idx}.shortcut_moe_reader.read_logit")), base.get(f"layers.{blk.ffn_idx}.shortcut_moe_pre_norm.weight"), model.norm_eps) if blk.ffn_type == "E" else None
        mo = model._gdp_forward(mi, attn_in, states[mi]) if blk.mixer_type == "M" else model._dsa_forward(mi, attn_in, states[mi])
        from nemochonk_ref import wide_write
        streams = wide_write(streams, mo, base.get(f"layers.{mi}.attention_connection.writer.write_logit"), base.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"), model.max_forget)
        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            fi_in = rms_norm(wide_read(streams, base.get(f"layers.{fi}.ffn_connection.reader.read_logit")), base.get(f"layers.{fi}.ffn_norm.weight"), model.norm_eps)
            fo = model._dense_ffn(fi, fi_in) if blk.ffn_type == "-" else model._shortcut_moe(fi, fi_in, sc_in)
            streams = wide_write(streams, fo, base.get(f"layers.{fi}.ffn_connection.writer.write_logit"), base.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"), model.max_forget)
    h_all = wide_read(streams, base.get("wide_residual_readout.read_logit"))  # [32, 3072]

    # 3. Compare MTPHeadRef (exact vs BFP8_B non-expert) over all 32 steps
    mtp_ref = MTPHeadRefPure(base, params)
    qkeys = {k for k, _ in MTP_LINEAR_KEYS}
    mtp_q = MTPHeadRefPure(MTPBfp8Store(base, qkeys), params)

    kls, pccs, top1_hits = [], [], 0
    for t in range(32):
        _, lg_r = mtp_ref.step(toks[t + 1], h_all[t])
        _, lg_q = mtp_q.step(toks[t + 1], h_all[t])
        if int(lg_r.argmax().item()) == int(lg_q.argmax().item()):
            top1_hits += 1
        lp = F.log_softmax(lg_r.float(), dim=-1)
        lq = F.log_softmax(lg_q.float(), dim=-1)
        kl = float((lp.exp() * (lp - lq)).sum().clamp(min=0.0).item())
        kls.append(kl)
        da, db = lg_r - lg_r.mean(), lg_q - lg_q.mean()
        pccs.append(float((da * db).sum() / (da.norm() * db.norm() + 1e-12)))

    kls_t = torch.tensor(kls, dtype=torch.float64)
    res = {
        "on_disk": {
            "num_tensors": len(MTP_LINEAR_KEYS),
            "total_params": tot_params,
            "sqnr_db": round(10.0 * math.log10(tot_sig / max(tot_err, 1e-30)), 2),
            "max_abs": round(max_a, 6),
            "exact_frac": round(exact_n / max(tot_params, 1), 4),
            "bf16_MB_per_chip": round(bytes_bf16_chip / 1e6, 2),
            "bfp8_MB_per_chip": round(bytes_bfp8_chip / 1e6, 2),
            "saved_MB_per_tok_per_chip": round((bytes_bf16_chip - bytes_bfp8_chip) / 1e6, 2),
            "per_key": per_key,
        },
        "eval_32_steps_vs_fp32": {
            "top1_agree_pct": round(100.0 * top1_hits / 32.0, 2),
            "mean_kl": round(float(kls_t.mean().item()), 6),
            "p95_kl": round(float(torch.quantile(kls_t, 0.95).item()), 6),
            "pcc_min": round(min(pccs), 6),
            "pcc_med": round(sorted(pccs)[len(pccs) // 2], 6),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res["eval_32_steps_vs_fp32"], indent=2))
    print(f"Saved {OUT_JSON} in {res['elapsed_s']}s")


if __name__ == "__main__":
    main()
