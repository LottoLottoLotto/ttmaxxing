"""Stage 1.1 + 1.2 CPU Quantization Simulation (Baselines + Non-Expert BF16 -> BFP8_B).

Runs on the frozen eval set (quant/eval_set_v1.json: 14 prompts, 1,560 tokens):
  1. Baselines: ref_fp32 (release FP32) and ref_bf16_iface (upstream Mistral vLLM BF16-interface).
  2. Non-expert BF16 -> BFP8_B per weight class separately (gdp_qkvgdb, gdp_wo, dsa_proj,
     shared_ffn, router_gate, latent_proj, dense_ffn, lm_head), then combined.
  3. Reports on-disk weight exactness stats, bytes/tok/chip saved, and full quality metrics
     (routing_agree_pct, tf_top1_pct, mean_kl, p95_kl, last_pos_pcc min/med/mean) against
     BOTH ref_fp32 and ref_bf16_iface.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_ref import (
    LayerState,
    NemoChonkRef,
    WeightStore,
    clamped_relu2,
    decode_mxfp4,
    rms_norm,
    sigmoid_bias_topk,
    wide_read,
    wide_write,
)
from quant.bfp_sim import classify_nonexpert_key, quantize_bfp8_b, weight_error_stats

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
EVAL_SET = Path("/home/ttuser/work/nemochonk/quant/eval_set_v1.json")
REF_CACHE = Path("/home/ttuser/work/scratch/quant_stage1_refs.pt")
OUT_JSON = Path("/home/ttuser/work/nemochonk/quant/stage1_nonexpert_results.json")

NONEXPERT_CLASSES = [
    "gdp_qkvgdb",
    "gdp_wo",
    "dsa_proj",
    "shared_ffn",
    "router_gate",
    "latent_proj",
    "dense_ffn",
    "lm_head",
]

# TP=4 factor per class (how many chips shard the weight matrix: 4 = sharded, 1 = replicated)
CLASS_TP = {
    "gdp_qkvgdb": 4,
    "gdp_wo": 4,
    "dsa_proj": 4,  # wq/wo sharded 4-way, wk/wv/idx replicated (computed per-key below)
    "shared_ffn": 4,
    "router_gate": 1,
    "latent_proj": 1,
    "dense_ffn": 4,
    "lm_head": 4,
}


def key_tp_divisor(key: str, gdp_layers: Set[int]) -> int:
    if key == "output.weight":
        return 4
    if ".shared_experts." in key or ".ffn.ffn." in key:
        return 4
    if ".attention." in key:
        layer_idx = int(key.split(".")[1])
        if layer_idx in gdp_layers:
            return 4  # all GDP projections (wqkvgdb, wo) sharded 4-way
        if ".wq.weight" in key or ".wo.weight" in key:
            return 4  # DSA wq/wo sharded 4-way; wk/wv/indexer replicated
    return 1


class OverlayStore:
    """Wraps WeightStore with an in-RAM cache and optional per-class BFP8_B weight overlay."""

    def __init__(self, base: WeightStore, gdp_layers: Set[int]):
        self.base = base
        self.gdp_layers = gdp_layers
        self.bfp8_cache: Dict[str, torch.Tensor] = {}
        self.active_classes: Set[str] = set()
        self.key_class: Dict[str, str] = {}
        self.class_stats: Dict[str, dict] = {}
        self._precompute_bfp8()

    def _precompute_bfp8(self):
        t0 = time.perf_counter()
        by_cls: Dict[str, List[Tuple[str, torch.Tensor, torch.Tensor]]] = {c: [] for c in NONEXPERT_CLASSES}
        for k in self.base.keys():
            cls = classify_nonexpert_key(k, self.gdp_layers)
            if not cls:
                continue
            self.key_class[k] = cls
            w = self.base.get(k)
            if w.ndim != 2:
                continue
            wq = quantize_bfp8_b(w, block_dim=0).to(torch.bfloat16)
            self.bfp8_cache[k] = wq
            by_cls[cls].append((k, w, wq))

        for cls in NONEXPERT_CLASSES:
            entries = by_cls[cls]
            tot_params = sum(int(w.numel()) for _, w, _ in entries)
            tot_sig, tot_err, max_a, exact_n = 0.0, 0.0, 0.0, 0
            bytes_bf16_chip = 0.0
            bytes_bfp8_chip = 0.0
            for k, w, wq in entries:
                r, q = w.float(), wq.float()
                diff = r - q
                tot_sig += float(r.pow(2).sum().item())
                tot_err += float(diff.pow(2).sum().item())
                max_a = max(max_a, float(diff.abs().max().item()))
                exact_n += int((diff == 0).sum().item())
                div = key_tp_divisor(k, self.gdp_layers)
                bytes_bf16_chip += (w.numel() * 2.0) / div
                bytes_bfp8_chip += (w.numel() * 1.0625) / div  # 17 bytes per 16 elements
            sqnr = 10.0 * math.log10(tot_sig / max(tot_err, 1e-30)) if tot_sig > 0 else 99.0
            self.class_stats[cls] = {
                "num_tensors": len(entries),
                "total_params": tot_params,
                "sqnr_db": round(sqnr, 2),
                "rel_l2": round(math.sqrt(tot_err / max(tot_sig, 1e-30)), 6),
                "max_abs": round(max_a, 6),
                "exact_frac": round(exact_n / max(tot_params, 1), 4),
                "bf16_MB_per_chip": round(bytes_bf16_chip / 1e6, 2),
                "bfp8_MB_per_chip": round(bytes_bfp8_chip / 1e6, 2),
                "saved_MB_per_tok_per_chip": round((bytes_bf16_chip - bytes_bfp8_chip) / 1e6, 2),
            }
        print(f"Precomputed BFP8_B overlay for {len(self.bfp8_cache)} tensors in {time.perf_counter()-t0:.1f}s.", flush=True)

    def set_classes(self, classes: Set[str]):
        self.active_classes = set(classes)

    def keys(self):
        return self.base.keys()

    def has(self, name: str) -> bool:
        return self.base.has(name)

    def get(self, name: str) -> torch.Tensor:
        if self.active_classes and name in self.bfp8_cache:
            if self.key_class[name] in self.active_classes:
                return self.bfp8_cache[name]
        return self.base.get(name)


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def run_eval_pass(
    model: NemoChonkRef,
    prompts: List[dict],
    bf16_iface: bool = False,
) -> Dict[str, dict]:
    """Layer-by-layer batched evaluation across all prompts (decodes each MXFP4 expert ONCE/layer!)."""
    slices: List[Tuple[str, int, int]] = []
    all_ids: List[int] = []
    for item in prompts:
        s0 = len(all_ids)
        all_ids.extend(item["token_ids"])
        slices.append((item["id"], s0, len(all_ids)))

    ids = torch.tensor(all_ids, dtype=torch.long)
    emb = model.store.get("tok_embeddings.weight")[ids].float()
    if bf16_iface:
        emb = _bf16(emb)
    streams = emb.unsqueeze(1).repeat(1, model.num_residuals, 1).contiguous()
    routing_by_pid: Dict[str, Dict[int, torch.Tensor]] = {pid: {} for pid, _, _ in slices}

    for blk in model.blocks:
        mi = blk.mixer_idx
        a_read = wide_read(streams, model.store.get(f"layers.{mi}.attention_connection.reader.read_logit"))
        a_w = model.store.get(f"layers.{mi}.attention_norm.weight")
        attn_in = _bf16(rms_norm(_bf16(a_read), _bf16(a_w.float()), model.norm_eps)) if bf16_iface else rms_norm(a_read, a_w, model.norm_eps)

        shortcut_in = None
        if blk.ffn_type == "E":
            fi = blk.ffn_idx
            sc_read = wide_read(streams, model.store.get(f"layers.{fi}.shortcut_moe_reader.read_logit"))
            sc_w = model.store.get(f"layers.{fi}.shortcut_moe_pre_norm.weight")
            shortcut_in = _bf16(rms_norm(_bf16(sc_read), _bf16(sc_w.float()), model.norm_eps)) if bf16_iface else rms_norm(sc_read, sc_w, model.norm_eps)

        # Per-prompt mixer (independent causal state per prompt)
        m_parts = []
        for _, s0, s1 in slices:
            st = LayerState()
            mo = model._gdp_forward(mi, attn_in[s0:s1], st) if blk.mixer_type == "M" else model._dsa_forward(mi, attn_in[s0:s1], st)
            m_parts.append(mo)
        mixer_out = torch.cat(m_parts, dim=0)
        if bf16_iface:
            mixer_out = _bf16(mixer_out)

        streams = wide_write(
            streams, mixer_out,
            model.store.get(f"layers.{mi}.attention_connection.writer.write_logit"),
            model.store.get(f"layers.{mi}.attention_connection.writer.discount.retention_logit"),
            model.max_forget,
        )

        if blk.ffn_idx is not None:
            fi = blk.ffn_idx
            f_read = wide_read(streams, model.store.get(f"layers.{fi}.ffn_connection.reader.read_logit"))
            f_w = model.store.get(f"layers.{fi}.ffn_norm.weight")
            ffn_in = _bf16(rms_norm(_bf16(f_read), _bf16(f_w.float()), model.norm_eps)) if bf16_iface else rms_norm(f_read, f_w, model.norm_eps)

            if blk.ffn_type == "-":
                ffn_out = model._dense_ffn(fi, ffn_in)
            else:
                p = f"layers.{fi}"
                gate_w = model.store.get(f"{p}.gate.weight").float()
                if bf16_iface:
                    gate_w = _bf16(gate_w)
                r_lg = F.linear(shortcut_in.float(), gate_w)
                topk_ids, _ = sigmoid_bias_topk(
                    r_lg, model.store.get(f"{p}.router_biases").float(),
                    topk=model.moe_cfg["num_experts_per_tok"],
                    routed_scale=model.moe_cfg["routed_scale"],
                )
                topk_i16 = topk_ids.to(torch.int16)
                for pid, s0, s1 in slices:
                    routing_by_pid[pid][fi] = topk_i16[s0:s1]
                # ONE batched _shortcut_moe across all prompts -> each MXFP4 expert decoded ONCE!
                ffn_out = model._shortcut_moe(fi, ffn_in, shortcut_in)
            if bf16_iface:
                ffn_out = _bf16(ffn_out)

            streams = wide_write(
                streams, ffn_out,
                model.store.get(f"layers.{fi}.ffn_connection.writer.write_logit"),
                model.store.get(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                model.max_forget,
            )

    h_read = wide_read(streams, model.store.get("wide_residual_readout.read_logit"))
    fn_w = model.store.get("norm.weight")
    h_norm = _bf16(rms_norm(_bf16(h_read), _bf16(fn_w.float()), model.norm_eps)) if bf16_iface else rms_norm(h_read, fn_w, model.norm_eps)
    lm_w = model.store.get("output.weight").float()
    if bf16_iface:
        lm_w = _bf16(lm_w)
    logits_all = F.linear(h_norm, lm_w)  # [N_tot, V] FP32

    out: Dict[str, dict] = {}
    for pid, s0, s1 in slices:
        lg = logits_all[s0:s1]
        out[pid] = {
            "logits": lg,
            "top1": lg.argmax(dim=-1).to(torch.int32),
            "last_logits": lg[-1].clone(),
            "routing": routing_by_pid[pid],
        }
    return out


def compute_metrics(cand: Dict[str, dict], ref: Dict[str, dict]) -> dict:
    """Compute routing_agree_pct, tf_top1_pct, mean_kl, p95_kl, last_pos_pcc (min/med/mean)."""
    tot_picks, hit_picks = 0, 0
    tot_pos, hit_top1 = 0, 0
    all_kls: List[float] = []
    last_pccs: List[float] = []

    for pid, r in ref.items():
        c = cand[pid]
        # Routing agreement over all picks
        for fi, r_rt in r["routing"].items():
            c_rt = c["routing"][fi]
            # Vectorized set overlap per position
            T = r_rt.shape[0]
            for t in range(T):
                hit_picks += len(set(r_rt[t].tolist()) & set(c_rt[t].tolist()))
                tot_picks += 10

        # Top-1 agreement
        hit_top1 += int((c["top1"] == r["top1"]).sum().item())
        tot_pos += int(r["top1"].numel())

        # Full-vocab KL(ref || cand) per position
        r_lg = r["logits"].float()
        c_lg = c["logits"].float()
        log_p = F.log_softmax(r_lg, dim=-1)
        log_q = F.log_softmax(c_lg, dim=-1)
        p = log_p.exp()
        kl = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)  # [T]
        all_kls.extend(kl.tolist())

        # Last-position PCC
        a, b = r["last_logits"].float(), c["last_logits"].float()
        da, db = a - a.mean(), b - b.mean()
        pcc_v = float((da * db).sum() / (da.norm() * db.norm() + 1e-12))
        last_pccs.append(pcc_v)

    all_kls_t = torch.tensor(all_kls, dtype=torch.float64)
    pccs_s = sorted(last_pccs)
    return {
        "routing_agree_pct": round(100.0 * hit_picks / max(tot_picks, 1), 3),
        "tf_top1_pct": round(100.0 * hit_top1 / max(tot_pos, 1), 3),
        "mean_kl": round(float(all_kls_t.mean().item()), 6),
        "p95_kl": round(float(torch.quantile(all_kls_t, 0.95).item()), 6),
        "last_pcc_min": round(pccs_s[0], 6),
        "last_pcc_med": round(pccs_s[len(pccs_s) // 2], 6),
        "last_pcc_mean": round(sum(pccs_s) / len(pccs_s), 6),
    }


def main():
    torch.set_num_threads(8)
    ev = json.loads(EVAL_SET.read_text())
    prompts = ev["prompts"]
    print(f"Loaded {ev['version']}: {len(prompts)} prompts, {ev['total_tokens']} tokens, sha256={ev['sha256'][:16]}...", flush=True)

    params = json.loads((MODEL_DIR / "params.json").read_text())
    base_store = WeightStore(MODEL_DIR)
    tmp_model = NemoChonkRef(params, base_store)
    gdp_layers = {b.mixer_idx for b in tmp_model.blocks if b.mixer_type == "M"}
    store = OverlayStore(base_store, gdp_layers)
    model = NemoChonkRef(params, store)

    results = {
        "eval_set": {"version": ev["version"], "sha256": ev["sha256"], "num_prompts": len(prompts), "total_tokens": ev["total_tokens"]},
        "class_weight_stats": store.class_stats,
        "candidates": {},
    }

    # 1. Baselines (reuse cached refs if already computed!)
    if REF_CACHE.exists():
        cached = torch.load(REF_CACHE, weights_only=False)
        ref_fp32 = cached["ref_fp32"]
        ref_bf16 = cached["ref_bf16"]
        print(f"Loaded cached ref_fp32 + ref_bf16 from {REF_CACHE}", flush=True)
    else:
        t0 = time.perf_counter()
        store.set_classes(set())
        print("Running baseline: ref_fp32 ...", flush=True)
        ref_fp32 = run_eval_pass(model, prompts, bf16_iface=False)
        print(f"  ref_fp32 done in {time.perf_counter()-t0:.1f}s", flush=True)

        t0 = time.perf_counter()
        print("Running baseline: ref_bf16_iface ...", flush=True)
        ref_bf16 = run_eval_pass(model, prompts, bf16_iface=True)
        print(f"  ref_bf16_iface done in {time.perf_counter()-t0:.1f}s", flush=True)

        compact_refs = {
            "ref_fp32": {k: {"logits": v["logits"].to(torch.float16), "top1": v["top1"], "last_logits": v["last_logits"], "routing": v["routing"]} for k, v in ref_fp32.items()},
            "ref_bf16": {k: {"logits": v["logits"].to(torch.float16), "top1": v["top1"], "last_logits": v["last_logits"], "routing": v["routing"]} for k, v in ref_bf16.items()},
        }
        torch.save(compact_refs, REF_CACHE)
        print(f"Saved reference cache to {REF_CACHE}", flush=True)

    results["candidates"]["ref_bf16_iface"] = {
        "classes": [],
        "saved_MB_per_tok_per_chip": 0.0,
        "vs_fp32": compute_metrics(ref_bf16, ref_fp32),
        "vs_bf16": compute_metrics(ref_bf16, ref_bf16),
    }
    print(f"[ref_bf16_iface] vs_fp32={results['candidates']['ref_bf16_iface']['vs_fp32']}", flush=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))

    # 2. Per-class BFP8_B + combined
    plan = [(cls, {cls}) for cls in NONEXPERT_CLASSES] + [
        ("combined_all_nonexpert_bfp8", set(NONEXPERT_CLASSES)),
        ("combined_no_router_gate", set(NONEXPERT_CLASSES) - {"router_gate"}),
    ]
    for name, cls_set in plan:
        t0 = time.perf_counter()
        store.set_classes(cls_set)
        cand = run_eval_pass(model, prompts, bf16_iface=False)
        saved_mb = round(sum(store.class_stats[c]["saved_MB_per_tok_per_chip"] for c in cls_set), 2)
        m_fp32 = compute_metrics(cand, ref_fp32)
        m_bf16 = compute_metrics(cand, ref_bf16)
        results["candidates"][name] = {
            "classes": sorted(cls_set),
            "saved_MB_per_tok_per_chip": saved_mb,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "vs_fp32": m_fp32,
            "vs_bf16": m_bf16,
        }
        print(f"[{name}] saved={saved_mb} MB/tok/chip | vs_fp32: rt={m_fp32['routing_agree_pct']}% top1={m_fp32['tf_top1_pct']}% kl={m_fp32['mean_kl']} p95={m_fp32['p95_kl']} pcc_med={m_fp32['last_pcc_med']} | vs_bf16: rt={m_bf16['routing_agree_pct']}% kl={m_bf16['mean_kl']} ({time.perf_counter()-t0:.1f}s)", flush=True)
        OUT_JSON.write_text(json.dumps(results, indent=2))
        del cand

    print("Stage 1.1 + 1.2 non-expert BFP8 simulation COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
