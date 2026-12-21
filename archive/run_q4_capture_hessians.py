#!/usr/bin/env python3
"""Q4 Stage 1: Card-accelerated Hessian & routed-activation capture on cal_corpus_v1.json.

Runs release-precision NemoChonkModelTT (BF16 non-experts, lossless BFP8 experts) on all 4 Blackhole
chips via untraced prefill_chunked(chunk_size=512, use_k3=True) over 256 x 512 = 131,072 tokens of
the frozen, disjoint 7-domain calibration corpus (quant/cal_corpus_v1.json).

Outputs (under /home/ttuser/work/scratch/):
  - q4_nonexpert_hessians.pt:
      * H_gdp_wo:    dict[layer_idx -> FP64 [1536, 1536]]  (32 GDP layers)
      * H_gate_down: dict[layer_idx -> FP64 [3072, 3072]]  (28 MoE layers; shared input to router_gate & down_proj)
      * H_up_proj:   dict[layer_idx -> FP64 [768, 768]]    (28 MoE layers)
      * expert_counts: dict[layer_idx -> int64 [512]]
      * n_tokens, corpus_sha256
  - q4_cal_acts/layer_{fi:02d}.pt (28 files, ~195 MiB each = 5.3 GiB total):
      * z_bf16:        BF16 [131072, 768]  (exact routed-expert w1 input)
      * topk_ids:      int16 [131072, 10]  (exact top-10 routed expert indices)
      * expert_counts: int64 [512]
  - /home/ttuser/work/nemochonk/raw/q4_capture_summary.json:
      * timing, coverage quantiles, cold-expert counts (<64 for w1, <128 for w2) per layer.
"""
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.prefill import prefill_chunked

MODEL_DIR = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"
CORPUS_PATH = "/home/ttuser/work/nemochonk/quant/cal_corpus_v1.json"
NONEXPERT_OUT = "/home/ttuser/work/scratch/q4_nonexpert_hessians.pt"
ACTS_DIR = "/home/ttuser/work/scratch/q4_cal_acts"
SUMMARY_OUT = "/home/ttuser/work/nemochonk/raw/q4_capture_summary.json"


def main():
    t0_all = time.perf_counter()
    with open(CORPUS_PATH, "rb") as f:
        raw_bytes = f.read()
    corpus_sha = hashlib.sha256(raw_bytes).hexdigest()
    corpus = json.loads(raw_bytes.decode("utf-8"))
    seqs = corpus["sequences"]
    n_seqs = len(seqs)
    seq_len = len(seqs[0]["token_ids"])
    total_tokens = n_seqs * seq_len
    print(f"Loaded {CORPUS_PATH}: {n_seqs} seqs x {seq_len} tok = {total_tokens} tok (sha256={corpus_sha[:16]}...)", flush=True)

    os.makedirs(ACTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_OUT), exist_ok=True)

    # Pre-allocate accumulators in host RAM (~8.1 GiB total)
    H_gdp_wo = {}
    H_gate_down = {}
    H_up_proj = {}
    expert_counts = {}
    z_acts = {}
    topk_acts = {}

    cur_seq_idx = [0]

    def hessian_hook(kind, layer_idx, *args):
        if kind == "gdp_wo":
            (x,) = args  # [C, 1536] FP32
            if layer_idx not in H_gdp_wo:
                H_gdp_wo[layer_idx] = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64)
            H_gdp_wo[layer_idx].add_((x.T @ x).double())
        elif kind == "moe":
            sc_h, z_h, topk_ids, rlat_h = args
            if layer_idx not in H_gate_down:
                H_gate_down[layer_idx] = torch.zeros((sc_h.shape[1], sc_h.shape[1]), dtype=torch.float64)
                H_up_proj[layer_idx] = torch.zeros((rlat_h.shape[1], rlat_h.shape[1]), dtype=torch.float64)
                expert_counts[layer_idx] = torch.zeros((512,), dtype=torch.int64)
                z_acts[layer_idx] = torch.empty((total_tokens, z_h.shape[1]), dtype=torch.bfloat16)
                topk_acts[layer_idx] = torch.empty((total_tokens, topk_ids.shape[1]), dtype=torch.int16)
            H_gate_down[layer_idx].add_((sc_h.T @ sc_h).double())
            H_up_proj[layer_idx].add_((rlat_h.T @ rlat_h).double())
            expert_counts[layer_idx].add_(torch.bincount(topk_ids.reshape(-1).long(), minlength=512))
            s0 = cur_seq_idx[0] * seq_len
            s1 = s0 + seq_len
            z_acts[layer_idx][s0:s1] = z_h.to(torch.bfloat16)
            topk_acts[layer_idx][s0:s1] = topk_ids.to(torch.int16)
        else:
            raise ValueError(f"Unknown hessian_hook kind: {kind}")

    with DeviceSession(deadline_s=1800.0) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md,
            MODEL_DIR,
            max_seq_len=seq_len,
            session=sess,
            use_k1=True,
            k1_cache_dir="/scratch/nemochonk_k1_cache",
        )
        t_cap0 = time.perf_counter()

        for si, seq in enumerate(seqs):
            sess.check_health(stage=f"seq_{si}")
            cur_seq_idx[0] = si
            states = model.init_states(max_seq_len=seq_len)
            _ = prefill_chunked(
                model,
                seq["token_ids"],
                states,
                chunk_size=seq_len,
                use_k3=True,
                hessian_hook=hessian_hook,
            )
            model.free_states(states)

            if (si + 1) % 16 == 0 or si == 0 or (si + 1) == n_seqs:
                dt = time.perf_counter() - t_cap0
                tok_done = (si + 1) * seq_len
                tps = tok_done / dt
                eta = (total_tokens - tok_done) / max(tps, 1e-6)
                # Quick coverage snapshot across all 28 MoE layers
                all_c = torch.stack([expert_counts[k] for k in sorted(expert_counts.keys())])
                cold64 = int((all_c < 64).sum().item())
                print(
                    f"[{si+1:3d}/{n_seqs}] {tok_done:6d}/{total_tokens} tok | "
                    f"{tps:6.1f} tok/s | elapsed {dt:6.1f}s | ETA {eta:5.1f}s | "
                    f"expert_cnt min={int(all_c.min())} med={int(all_c.median())} max={int(all_c.max())} cold<64={cold64}/14336",
                    flush=True,
                )

        t_cap_s = time.perf_counter() - t_cap0

    # Save after releasing device cleanly
    t_save0 = time.perf_counter()
    print(f"Saving non-expert Hessians -> {NONEXPERT_OUT} ...", flush=True)
    torch.save(
        {
            "H_gdp_wo": H_gdp_wo,
            "H_gate_down": H_gate_down,
            "H_up_proj": H_up_proj,
            "expert_counts": expert_counts,
            "n_tokens": total_tokens,
            "corpus_sha256": corpus_sha,
        },
        NONEXPERT_OUT,
    )

    print(f"Saving 28 per-layer routed activations -> {ACTS_DIR}/ ...", flush=True)
    per_layer_stats = {}
    for fi in sorted(z_acts.keys()):
        out_p = os.path.join(ACTS_DIR, f"layer_{fi:02d}.pt")
        torch.save(
            {
                "layer_idx": fi,
                "z_bf16": z_acts[fi],
                "topk_ids": topk_acts[fi],
                "expert_counts": expert_counts[fi],
                "n_tokens": total_tokens,
                "corpus_sha256": corpus_sha,
            },
            out_p,
        )
        c = expert_counts[fi].float()
        per_layer_stats[str(fi)] = {
            "min": int(c.min().item()),
            "p5": float(torch.quantile(c, 0.05).item()),
            "p10": float(torch.quantile(c, 0.10).item()),
            "median": float(c.median().item()),
            "mean": float(c.mean().item()),
            "max": int(c.max().item()),
            "cold_lt_64": int((c < 64).sum().item()),
            "cold_lt_128": int((c < 128).sum().item()),
            "zero": int((c == 0).sum().item()),
        }

    all_c = torch.stack([expert_counts[k] for k in sorted(expert_counts.keys())]).float()
    t_save_s = time.perf_counter() - t_save0
    summary = {
        "corpus_path": CORPUS_PATH,
        "corpus_sha256": corpus_sha,
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "total_tokens": total_tokens,
        "n_gdp_wo_hessians": len(H_gdp_wo),
        "n_moe_layers": len(H_gate_down),
        "capture_s": round(t_cap_s, 2),
        "capture_tok_s": round(total_tokens / t_cap_s, 2),
        "save_s": round(t_save_s, 2),
        "total_s": round(time.perf_counter() - t0_all, 2),
        "global_expert_coverage": {
            "total_experts": int(all_c.numel()),
            "min": int(all_c.min().item()),
            "p5": float(torch.quantile(all_c, 0.05).item()),
            "p10": float(torch.quantile(all_c, 0.10).item()),
            "median": float(all_c.median().item()),
            "mean": float(all_c.mean().item()),
            "max": int(all_c.max().item()),
            "cold_lt_64": int((all_c < 64).sum().item()),
            "cold_lt_64_pct": round(100.0 * float((all_c < 64).sum().item()) / all_c.numel(), 3),
            "cold_lt_128": int((all_c < 128).sum().item()),
            "cold_lt_128_pct": round(100.0 * float((all_c < 128).sum().item()) / all_c.numel(), 3),
            "zero": int((all_c == 0).sum().item()),
        },
        "per_layer_coverage": per_layer_stats,
    }
    with open(SUMMARY_OUT, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE in {summary['total_s']}s (capture={summary['capture_s']}s @ {summary['capture_tok_s']} tok/s, save={summary['save_s']}s).", flush=True)
    print("Global expert coverage:", json.dumps(summary["global_expert_coverage"]), flush=True)


if __name__ == "__main__":
    main()
