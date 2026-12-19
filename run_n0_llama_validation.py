"""N0 Independent Reference Validation Harness: nemochonk_ref.py (FP32) vs llama.cpp PR #35028 (F32/MXFP4).

Enforces the fixed thresholds written in N0_LLAMA_VALIDATION_PLAN.md BEFORE running:
  - Exact tokenizer cross-check (llama-debug tokens.bin == mistral-common Tekkenizer)
  - Short checkpoints (9 total: 3 prompts x 3 lengths): PCC>=0.9999, max_abs<=0.10, mean_abs<=0.005, KL<=1e-4, top1, top5_exact
  - Long checkpoint (>2048 tokens, exercising DSA top-2048 sparse indexer): PCC>=0.9995, max_abs<=0.50, mean_abs<=0.02, KL<=1e-3, top1
  - Key audit on long checkpoint: 0 unexpected unloaded keys
  - Routing cross-check: llama-debug ffn_moe_topk-* (6 printed ordered positions [0,1,2,7,8,9] x 28 layers = 168 slots)
The harness's own `all_pass` flag is the result.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

from nemochonk_ref import NemoChonkRef, WeightStore, audit_checkpoint_keys, parse_sublayer_blocks, sigmoid_bias_topk

LLAMA_DEBUG = "/home/ttuser/work/upstream/llama-cpp-pr35028/build/bin/llama-debug"
GGUF_PATH = "/home/ttuser/work/scratch/nemochonk-nano-95b-f32-mxfp4.gguf"
MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
OUT_BASE = Path("/home/ttuser/work/scratch/n0_llama_val")


def pcc_f64(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    return float((af @ bf / (af.norm() * bf.norm())).clamp(-1.0, 1.0).item())


def kl_div(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    p = F.softmax(p_logits.double(), dim=-1)
    lp = F.log_softmax(p_logits.double(), dim=-1)
    lq = F.log_softmax(q_logits.double(), dim=-1)
    return float((p * (lp - lq)).sum().clamp_min(0.0).item())


def run_llama_logits(name: str, text: str, ctx: int, threads: int = 8):
    out_dir = OUT_BASE / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pfile = out_dir / "prompt.txt"
    pfile.write_text(text)
    cmd = [
        LLAMA_DEBUG,
        "-m", GGUF_PATH,
        "-c", str(ctx),
        "-b", str(max(2048, ctx)),
        "-t", str(threads),
        "-tb", str(threads),
        "--no-warmup",
        "--save-logits",
        "--logits-output-dir", str(out_dir),
        "-f", str(pfile),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 2)
    (out_dir / "llama_debug.log").write_text(proc.stdout + "\n" + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-debug failed on {name} (rc={proc.returncode}): {proc.stderr[-500:]}")
    logits_np = np.fromfile(out_dir / "llamacpp-nemochonk-nano-95b-f32-mxfp4.bin", dtype=np.float32)
    toks_np = np.fromfile(out_dir / "llamacpp-nemochonk-nano-95b-f32-mxfp4-tokens.bin", dtype=np.int32)
    return torch.from_numpy(logits_np.copy()), toks_np.tolist(), dt


def run_llama_routing(name: str, text: str, ctx: int, threads: int = 8) -> dict[int, list[int]]:
    """Dump ffn_moe_topk-* via llama-debug and parse the last token's 6 printed indices [0,1,2,7,8,9] per block."""
    out_dir = OUT_BASE / f"{name}_routing"
    out_dir.mkdir(parents=True, exist_ok=True)
    pfile = out_dir / "prompt.txt"
    pfile.write_text(text)
    cmd = [
        LLAMA_DEBUG,
        "-m", GGUF_PATH,
        "-c", str(ctx),
        "-t", str(threads),
        "-tb", str(threads),
        "--no-warmup",
        "--tensor-filter", "^ffn_moe_topk-",
        "-f", str(pfile),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log = proc.stdout + "\n" + proc.stderr
    (out_dir / "routing.log").write_text(log)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-debug routing failed on {name}")
    # Parse each ffn_moe_topk-<bid> block; take the LAST row (last token)
    parsed = {}
    blocks = re.split(r"common_debug_cb_eval:\s+ffn_moe_topk-(\d+)\s*=", log)
    for i in range(1, len(blocks), 2):
        bid = int(blocks[i])
        body = blocks[i + 1]
        rows = re.findall(r"\[\s*([0-9.\s,eE+-]+,\s*\.\.\.,\s*[0-9.\s,eE+-]+)\s*\]", body)
        if rows:
            last_row = rows[-1]
            nums = [int(round(float(x))) for x in re.findall(r"[0-9]+\.[0-9]+", last_row)]
            if len(nums) == 6:
                parsed[bid] = nums
    return parsed


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    tok = Tekkenizer.from_file(str(MODEL_DIR / "tekken.json"))
    params = json.loads((MODEL_DIR / "params.json").read_text())

    # Deterministic prompts: 3 short x 3 lengths + 1 long (>2048)
    needle_filler = [
        f"Log entry {i:04d}: Ambient sensor telemetry nominal across sector {i%17}, pressure {1010 + (i%19)} hPa, wind {5 + (i%11)} kt."
        for i in range(1, 88)
    ]
    needle_doc = "\n".join(
        needle_filler[:6]
        + ["CRITICAL RECORD: The secret verification code for Observatory Station 7 is QUARTZ-8472-FALCON."]
        + needle_filler[6:]
    )
    long_text = f"Read the telemetry log carefully.\n\n{needle_doc}\n\nQuestion: What is the secret verification code for Observatory Station 7?"

    checkpoints = [
        ("p1_t1", "What is the capital", False, 512),
        ("p1_t2", "What is the capital of France? Answer", False, 512),
        ("p1_full", "What is the capital of France? Answer in one short sentence.", False, 512),
        ("p2_t1", "How many primes are", False, 512),
        ("p2_t2", "How many primes are there below 100?", False, 512),
        ("p2_full", "How many primes are there below 100? Explain briefly.", False, 512),
        ("p3_t1", "Write a Python function to check", False, 512),
        ("p3_t2", "Write a Python function to check if a string is a palindrome,", False, 512),
        ("p3_full", "Write a Python function to check if a string is a palindrome, ignoring spaces and punctuation.", False, 512),
        ("p4_long_2400", long_text, True, 4096),
    ]

    # Map llama.cpp block index -> HF checkpoint layer index for MoE routing comparison
    sub_blocks = parse_sublayer_blocks(params["hybrid_layer_pattern"])
    bid_to_hf_moe = {bid: blk.ffn_idx for bid, blk in enumerate(sub_blocks) if blk.ffn_type == "E"}

    store = WeightStore(model_dir=MODEL_DIR)
    ref = NemoChonkRef(params, store)

    results = {
        "llama_commit": "14e7c7a",
        "gguf_path": GGUF_PATH,
        "checkpoints": {},
        "routing": {},
        "key_audit": None,
        "all_pass": True,
    }

    for name, text, is_long, ctx in checkpoints:
        llama_logits, llama_toks, llama_s = run_llama_logits(name, text, ctx=ctx, threads=8)
        tekken_toks = tok.encode(text, bos=True, eos=False)
        tok_match = llama_toks == tekken_toks

        # Instrument MoE routing on p1_full and p4_long_2400
        ref_routing = {}
        orig_moe = ref._shortcut_moe
        if name in ("p1_full", "p4_long_2400"):
            def wrapped_moe(idx, ffn_in, shortcut_in, _orig=orig_moe, _rr=ref_routing):
                p = f"layers.{idx}"
                rl = F.linear(shortcut_in[-1:].float(), store.get(f"{p}.gate.weight").float())
                tk, _ = sigmoid_bias_topk(rl, store.get(f"{p}.router_biases").float(), params["moe"]["num_experts_per_tok"], params["moe"]["routed_scale"])
                _rr[idx] = tk[0].tolist()
                return _orig(idx, ffn_in, shortcut_in)
            ref._shortcut_moe = wrapped_moe

        t_r0 = time.perf_counter()
        ref_logits, _ = ref.forward(llama_toks)
        ref_s = round(time.perf_counter() - t_r0, 2)
        ref._shortcut_moe = orig_moe

        diff = (llama_logits - ref_logits).abs()
        pcc_v = round(pcc_f64(llama_logits, ref_logits), 7)
        max_v = round(float(diff.max().item()), 6)
        mean_v = round(float(diff.mean().item()), 6)
        kl_v = round(kl_div(llama_logits, ref_logits), 7)
        t5_l = llama_logits.topk(5).indices.tolist()
        t5_r = ref_logits.topk(5).indices.tolist()
        top1_ok = t5_l[0] == t5_r[0]
        top5_ok = t5_l == t5_r

        if is_long:
            passed = tok_match and (pcc_v >= 0.9995) and (max_v <= 0.50) and (mean_v <= 0.02) and (kl_v <= 1e-3) and top1_ok
        else:
            passed = tok_match and (pcc_v >= 0.9999) and (max_v <= 0.10) and (mean_v <= 0.005) and (kl_v <= 1e-4) and top1_ok and top5_ok

        rec = {
            "n_tokens": len(llama_toks),
            "is_long": is_long,
            "tokenizer_exact_match": tok_match,
            "llama_s": llama_s,
            "ref_s": ref_s,
            "pcc": pcc_v,
            "max_abs": max_v,
            "mean_abs": mean_v,
            "kl_llama_ref": kl_v,
            "top1_match": top1_ok,
            "top5_exact_order": top5_ok,
            "top5_llama": t5_l,
            "top5_ref": t5_r,
            "pass": passed,
        }
        results["checkpoints"][name] = rec
        if not passed:
            results["all_pass"] = False
        print(
            f"[{name:12s}] T={len(llama_toks):4d} tok={tok_match} pcc={pcc_v:.7f} max={max_v:.5f} "
            f"mean={mean_v:.6f} kl={kl_v:.7f} top1={top1_ok} top5={top5_ok} -> {'PASS' if passed else 'FAIL'}",
            flush=True,
        )

        # Routing comparison on p1_full (short)
        if name == "p1_full":
            llama_r = run_llama_routing(name, text, ctx=ctx, threads=8)
            slot_matches = 0
            total_slots = 0
            exact_layers = 0
            for bid, hf_idx in sorted(bid_to_hf_moe.items()):
                if bid in llama_r and hf_idx in ref_routing:
                    l6 = llama_r[bid]
                    r10 = ref_routing[hf_idx]
                    r6 = r10[:3] + r10[-3:]
                    m = sum(1 for a, b in zip(l6, r6) if a == b)
                    slot_matches += m
                    total_slots += 6
                    if l6 == r6:
                        exact_layers += 1
            r_rate = slot_matches / total_slots if total_slots else 0.0
            r_pass = total_slots == 168 and r_rate >= 0.98
            results["routing"][name] = {
                "printed_ordered_slots_match": f"{slot_matches}/{total_slots} ({100.0 * r_rate:.2f}%)",
                "exact_6of6_layers": f"{exact_layers}/{len(bid_to_hf_moe)}",
                "pass": r_pass,
            }
            if not r_pass:
                results["all_pass"] = False
            print(f"  [routing {name}] {results['routing'][name]}", flush=True)

    # Strict key audit after running p4_long_2400 (all text tensors including all 8 DSA indexers exercised)
    ka = audit_checkpoint_keys(set(store.keys()), store.accessed)
    results["key_audit"] = ka
    if not ka["passed"]:
        results["all_pass"] = False
    print(f"KEY AUDIT: passed={ka['passed']} unexpected={len(ka['unexpected_unloaded'])} allowed={ka['allowed_unloaded']}", flush=True)
    print(f"OVERALL HARNESS all_pass={results['all_pass']}", flush=True)

    out_json = Path("/home/ttuser/work/nemochonk/raw/n0_llama_validation.json")
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
