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
from nemochonk_ref import NemoChonkRef, WeightStore, rms_norm, wide_read
from nemochonk_tt.mtp import MTPHeadRef
from quant.bfp_sim import quantize_bfp8_b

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
    mtp_ref = MTPHeadRef(base, params)
    qkeys = {k for k, _ in MTP_LINEAR_KEYS}
    mtp_q = MTPHeadRef(MTPBfp8Store(base, qkeys), params)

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
