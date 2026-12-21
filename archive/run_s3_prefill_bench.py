#!/usr/bin/env python3
"""S3 Prefill Gate & 1K / 8K / 32K Benchmark (GroupedExperts + FlashAttention-2 SDPA + K3 GDP)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.model import NemoChonkModelTT
from nemochonk_tt.ops import compare_tensors
from nemochonk_tt.prefill import prefill_chunked
from nemochonk_tt.tekken_fast import FastTekkenV15
from nemochonk_tt.traced_runner import NemoChonkK1MegaRunner

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
STOCK_CACHE = "/home/ttuser/work/scratch/nemochonk_tt_cache"
K1_CACHE = "/home/ttuser/work/scratch/nemochonk_k1_cache"
REF_SHORT_PATH = Path("/home/ttuser/work/scratch/n3_ref_short.pt")
NEEDLE_BENIGN_PATH = Path("/home/ttuser/work/scratch/step5_needle_benign.json")
STEP6A_PROMPTS_PATH = Path("/home/ttuser/work/scratch/step6a_prompts.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/raw/s9_prefill_v7.json")
EOS_ID = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", type=str, default="")
    ap.add_argument("--q4-weights", type=str, default="")
    ap.add_argument("--out", type=str, default=str(OUT_PATH))
    ap.add_argument("--include-32k", action="store_true")
    ap.add_argument("--only-32k", action="store_true")
    args = ap.parse_args()
    bfp8_classes = {c.strip() for c in args.classes.split(",") if c.strip()} if args.classes.strip() else None
    q4_weights = args.q4_weights.strip() or None
    out_path = Path(args.out)

    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    ref_data = torch.load(REF_SHORT_PATH, map_location="cpu", weights_only=False)
    prompt_16 = [int(x) for x in ref_data["prompt_ids"]]
    ref_logits_16 = ref_data["prefill_logits"].float()

    nb_meta = json.loads(NEEDLE_BENIGN_PATH.read_text())
    nb_ids = [int(x) for x in nb_meta["token_ids"]]
    p256_inst = [int(x) for x in (nb_ids[:240] + nb_ids[-16:])]

    s6_data = json.loads(STEP6A_PROMPTS_PATH.read_text())
    seq_8k = [int(x) for x in s6_data["seq_8k"]]
    seq_32k = (seq_8k * 4)[:32768]

    results = {
        "stage": "S9 v7 (GroupedExperts + FlashSDPA + K3 WY GDP, chunk_size=2048)",
        "bfp8_classes": sorted(bfp8_classes) if bfp8_classes else [],
        "q4_weights": q4_weights,
    }

    with DeviceSession(trace_region_size=128 * 1024 * 1024, deadline_s=480) as sess:
        md = sess.mesh_device
        model = NemoChonkModelTT(
            md, MODEL_DIR, cache_dir=STOCK_CACHE, max_seq_len=8192,
            session=sess, use_k1=True, k1_cache_dir=K1_CACHE,
            bfp8_classes=bfp8_classes, q4_weights_path=q4_weights,
        )
        runner = NemoChonkK1MegaRunner(model, sess, max_seq_len=8192, capture_now=False)

        # 1. T=16 vs CPU FP32 ref
        runner.reset_states()
        lg_16 = prefill_chunked(model, prompt_16, runner.states, chunk_size=16, session=sess, use_k3=True)
        cmp16 = compare_tensors(lg_16, ref_logits_16)
        r5 = ref_logits_16.topk(5).indices.tolist()
        g5 = lg_16.topk(5).indices.tolist()
        results["t16_vs_ref"] = {**cmp16, "top1_match": (g5[0] == r5[0]), "top5_exact": (g5 == r5)}
        print(f"[S3 T=16 vs Ref] PCC={cmp16['pcc']:.7f} top1={g5[0]==r5[0]} top5={g5==r5}", flush=True)

        # 2. T=256 determinism (exercises GroupedExperts + FlashSDPA!)
        runner.reset_states()
        lg_256_a = prefill_chunked(model, p256_inst, runner.states, chunk_size=256, session=sess, use_k3=True)
        runner.reset_states()
        lg_256_b = prefill_chunked(model, p256_inst, runner.states, chunk_size=256, session=sess, use_k3=True)
        det_256 = float((lg_256_a - lg_256_b).abs().max().item())
        results["t256_det"] = {"max_abs_repeat": det_256, "top1": int(lg_256_a.argmax().item())}
        print(f"[S3 T=256 det] repeat max_abs={det_256:.8f} top1={int(lg_256_a.argmax().item())}", flush=True)

        # 3. Needle-2504 (sparse DSA > 2048, chunk_size=1024)
        runner.reset_states()
        t0 = time.perf_counter()
        lg_n1 = prefill_chunked(model, nb_ids, runner.states, chunk_size=2048, session=sess, use_k3=True)
        dt_n1 = time.perf_counter() - t0
        gen_n = [int(lg_n1.argmax().item())]
        for s in range(128):
            if gen_n[-1] == EOS_ID:
                break
            lg_s = prefill_chunked(model, [gen_n[-1]], runner.states, chunk_size=1, session=sess, sync_final_device_state=False, use_k3=True)
            gen_n.append(int(lg_s.argmax().item()))
        txt_n = tok.decode(gen_n)
        needle_hit = "ORBITAL-VELVET-9412" in txt_n

        runner.reset_states()
        lg_n2 = prefill_chunked(model, nb_ids, runner.states, chunk_size=2048, session=sess, use_k3=True)
        det_needle = float((lg_n1 - lg_n2).abs().max().item())
        results["needle_2504"] = {
            "pass": needle_hit,
            "prefill_s": round(dt_n1, 3),
            "tok_s": round(len(nb_ids) / dt_n1, 1),
            "repeat_max_abs": det_needle,
            "decoded": txt_n,
        }
        print(f"[S3 Needle-2504] pass={needle_hit} {len(nb_ids)/dt_n1:.1f} tok/s ({dt_n1:.2f}s) repeat_max_abs={det_needle:.8f} text={txt_n!r}", flush=True)

        # 4. Benchmarks: 1K (1024), 8K (8192), 32K (32768) with chunk_size=512
        # Expand host mirrors for 32K
        for blk in model.blocks:
            if blk.mixer_type != "M":
                st = runner.states[blk.mixer_idx]
                st.k_flat_host = torch.zeros((32768, 256), dtype=torch.bfloat16)
                st.v_flat_host = torch.zeros((32768, 256), dtype=torch.bfloat16)
                st.idx_k_cache = torch.zeros((32768, st.idx_k_cache.shape[1]), dtype=torch.float32)

        bench = {}
        if args.only_32k:
            bench_items = [("32K", seq_32k, False)]
        elif args.include_32k:
            bench_items = [("1K", seq_8k[:1024], True), ("8K_cold", seq_8k[:8192], True), ("8K", seq_8k[:8192], True), ("32K", seq_32k, False)]
        else:
            bench_items = [("1K", seq_8k[:1024], True), ("8K_cold", seq_8k[:8192], True), ("8K", seq_8k[:8192], True)]
        for label, seq, sync_kv in bench_items:
            timers = {"embed": 0.0, "wide_norm": 0.0, "gdp_32": 0.0, "gdp_dev": 0.0, "dsa_8": 0.0, "dense_4": 0.0, "moe_28": 0.0, "lm_head": 0.0}
            runner.reset_states()
            t0 = time.perf_counter()
            lg_b = prefill_chunked(
                model, seq, runner.states, chunk_size=2048, session=sess,
                sync_final_device_state=sync_kv, timers=timers, use_k3=True,
            )
            ttnn.synchronize_device(md)
            dt = time.perf_counter() - t0
            tps = len(seq) / dt
            bench[label] = {
                "tokens": len(seq),
                "total_s": round(dt, 3),
                "tok_s": round(tps, 1),
                "top1": int(lg_b.argmax().item()),
                "timers_s": {k: round(v, 3) for k, v in timers.items()},
                "shares_pct": {k: round(100.0 * v / dt, 1) for k, v in timers.items() if k != "gdp_dev"},
            }
            print(f"[S3 Bench {label:3s}] {tps:7.1f} tok/s ({dt:5.2f}s) | { {k: round(v, 2) for k, v in timers.items() if k != 'gdp_dev'} }", flush=True)
        results["bench_prefill"] = bench

    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
