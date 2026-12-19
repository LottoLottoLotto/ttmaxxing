"""Part 2b & 2c: On-disk MXFP4/FP8 raw-byte decode check + BFP8/BFP4/BF16 exactness measurement
on real NemoChonk-Nano-95B-A7B-Preview weights (CPU only, streaming via safetensors).

Uses the verified tt-metal blockfloat_common.cpp rounding rule:
  - 16-value blocks along the last dimension (matching 32x32 tile face rows)
  - shared_exp = floor(log2(max_abs_in_block))
  - BFP8_B: 7-bit unsigned magnitude mantissa (0..127), step = 2^(exp - 6), round-half-away-from-zero
  - BFP4_B: 3-bit unsigned magnitude mantissa (0..7),   step = 2^(exp - 2), round-half-away-from-zero
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
OUT_DIR = Path("/home/ttuser/work/nemochonk/raw")

# OCP MXFP4 E2M1 lookup table (4-bit signed: bit 3 = sign, bits 2..0 = magnitude index)
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def decode_mxfp4(w_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode packed OCP MXFP4 (U8 [R, C/2], low nibble = even col, high nibble = odd col)
    + UE8M0 scale (U8 [R, C/32], value = 2^(s - 127)) to exact float32 [R, C]."""
    R, C_half = w_u8.shape
    C = C_half * 2
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.empty((R, C), dtype=torch.float32)
    vals[:, 0::2] = FP4_LUT[lo]
    vals[:, 1::2] = FP4_LUT[hi]
    # UE8M0 scale: 2^(scale_u8 - 127), repeated 32x along columns
    exp = scale_u8.to(torch.int32) - 127
    scales = torch.ldexp(torch.ones(scale_u8.shape, dtype=torch.float32), exp)
    return vals * scales.repeat_interleave(32, dim=1)


def quant_dequant_bfp(x: torch.Tensor, mant_bits: int, block_size: int = 16) -> torch.Tensor:
    """Blockfloat round-trip using blockfloat_common.cpp round-half-away-from-zero rule."""
    orig_shape = x.shape
    xf = x.float()
    last = xf.shape[-1]
    pad = (block_size - (last % block_size)) % block_size
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad), value=0.0)
    blocks = xf.reshape(-1, block_size)
    abs_b = blocks.abs()
    max_abs = abs_b.max(dim=-1, keepdim=True).values
    nonzero = max_abs > 0
    safe_max = torch.where(nonzero, max_abs, torch.ones_like(max_abs))
    exp = torch.floor(torch.log2(safe_max)).clamp(-126.0, 127.0)
    shift = float(mant_bits - 1)  # 6 for BFP8 (7-bit mag), 2 for BFP4 (3-bit mag)
    max_q = float((1 << mant_bits) - 1)  # 127 for BFP8, 7 for BFP4
    step = torch.ldexp(torch.ones_like(exp), (exp - shift).to(torch.int32))
    inv_step = torch.ldexp(torch.ones_like(exp), (shift - exp).to(torch.int32))
    # Round half away from zero: floor(abs * inv_step + 0.5)
    q_mag = torch.floor(abs_b * inv_step + 0.5).clamp(0.0, max_q)
    deq = torch.copysign(q_mag * step, blocks)
    deq = torch.where(nonzero, deq, torch.zeros_like(deq))
    deq = deq.reshape(*xf.shape)
    if pad:
        deq = deq[..., :last]
    return deq.reshape(orig_shape)


def eval_format(ref: torch.Tensor, approx: torch.Tensor, block_size: int = 16) -> dict:
    diff = (ref - approx).abs()
    exact_elem = int((diff == 0).sum().item())
    n_elem = ref.numel()
    # Exact 16-value blocks
    b_diff = diff.reshape(-1, block_size).max(dim=-1).values
    exact_blk = int((b_diff == 0).sum().item())
    n_blk = b_diff.numel()
    sq_err = float((diff * diff).sum().item())
    sq_ref = float((ref * ref).sum().item())
    return {
        "n_elem": n_elem,
        "exact_elem": exact_elem,
        "n_blk": n_blk,
        "exact_blk": exact_blk,
        "max_abs": float(diff.max().item()),
        "sum_abs": float(diff.sum().item()),
        "sq_err": sq_err,
        "sq_ref": sq_ref,
    }


def merge_stats(acc: dict, s: dict):
    acc["n_elem"] += s["n_elem"]
    acc["exact_elem"] += s["exact_elem"]
    acc["n_blk"] += s["n_blk"]
    acc["exact_blk"] += s["exact_blk"]
    acc["max_abs"] = max(acc["max_abs"], s["max_abs"])
    acc["sum_abs"] += s["sum_abs"]
    acc["sq_err"] += s["sq_err"]
    acc["sq_ref"] += s["sq_ref"]


def finalize_stats(acc: dict) -> dict:
    ne = max(acc["n_elem"], 1)
    nb = max(acc["n_blk"], 1)
    rmse = (acc["sq_err"] / ne) ** 0.5
    sqnr_db = 10.0 * np.log10((acc["sq_ref"] + 1e-30) / (acc["sq_err"] + 1e-30)) if acc["sq_err"] > 0 else float("inf")
    return {
        "n_elem": acc["n_elem"],
        "exact_elem_pct": round(100.0 * acc["exact_elem"] / ne, 6),
        "exact_blk_pct": round(100.0 * acc["exact_blk"] / nb, 6),
        "max_abs": round(acc["max_abs"], 6),
        "mean_abs": round(acc["sum_abs"] / ne, 7),
        "rmse": round(rmse, 7),
        "sqnr_db": round(float(sqnr_db), 2) if np.isfinite(sqnr_db) else "inf",
    }


def empty_acc():
    return {"n_elem": 0, "exact_elem": 0, "n_blk": 0, "exact_blk": 0, "max_abs": 0.0, "sum_abs": 0.0, "sq_err": 0.0, "sq_ref": 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["validate_1layer", "all"], required=True)
    ap.add_argument("--expert-stride", type=int, default=1, help="Evaluate every Nth expert per layer (1=all 512)")
    args = ap.parse_args()

    index = json.loads((MODEL_DIR / "consolidated.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    handles = {s.name: safe_open(str(s), framework="pt", device="cpu") for s in sorted(MODEL_DIR.glob("consolidated-*.safetensors"))}

    def get_t(name: str) -> torch.Tensor:
        return handles[wmap[name]].get_tensor(name)

    # 1. Raw byte sample (Part 2b)
    if args.mode == "validate_1layer":
        w_u8 = get_t("layers.12.experts.0.w1.weight")
        s_u8 = get_t("layers.12.experts.0.w1.weight_scale")
        dec = decode_mxfp4(w_u8[:1, :16], s_u8[:1, :1])
        w_ffn = get_t("layers.1.ffn.ffn.w1.weight")
        s_ffn = get_t("layers.1.ffn.ffn.w1.qscale_weight")
        # Verify qscale_weight is exact power of 2
        s_bits = s_ffn.view(torch.int32)
        all_pow2 = bool(torch.all((s_bits & 0x807FFFFF) == 0).item())
        print("=== RAW BYTE SAMPLE (Part 2b) ===")
        print(f"  layers.12.experts.0.w1.weight: shape={list(w_u8.shape)} dtype={w_u8.dtype} first 8 bytes={w_u8[0, :8].tolist()}")
        print(f"  layers.12.experts.0.w1.weight_scale: shape={list(s_u8.shape)} dtype={s_u8.dtype} first 4 scales={s_u8[0, :4].tolist()} (2^(s-127)={[2.0**(x-127) for x in s_u8[0,:4].tolist()]})")
        print(f"  decoded first 8 floats: {[round(x, 6) for x in dec[0, :8].tolist()]}")
        print(f"  layers.1.ffn.ffn.w1.weight: shape={list(w_ffn.shape)} dtype={w_ffn.dtype} first 4={w_ffn[0, :4].float().tolist()}")
        print(f"  layers.1.ffn.ffn.w1.qscale_weight: shape={list(s_ffn.shape)} dtype={s_ffn.dtype} all_pow2={all_pow2} first 4={s_ffn[0, :4].tolist()}")

        # Validate exactness on layer 12 experts (first 16 experts) + layer 0 GDP + layer 5 DSA + layer 1 dense FFN
        mxfp4_bfp8 = empty_acc()
        mxfp4_bfp4 = empty_acc()
        for e in range(16):
            for proj in ("w1", "w2"):
                w = decode_mxfp4(get_t(f"layers.12.experts.{e}.{proj}.weight"), get_t(f"layers.12.experts.{e}.{proj}.weight_scale"))
                merge_stats(mxfp4_bfp8, eval_format(w, quant_dequant_bfp(w, 7)))
                merge_stats(mxfp4_bfp4, eval_format(w, quant_dequant_bfp(w, 3)))
        print("\n=== 1-LAYER VALIDATION (L12 first 16 experts, 100.7M params) ===")
        print("  MXFP4 -> BFP8:", finalize_stats(mxfp4_bfp8))
        print("  MXFP4 -> BFP4:", finalize_stats(mxfp4_bfp4))

        for cls, key in [
            ("gdp_wq (L0)", "layers.0.attention.wq.weight"),
            ("dsa_wq (L5)", "layers.5.attention.wq.weight"),
            ("dense_ffn_w1 (L1)", "layers.1.ffn.ffn.w1.weight"),
            ("shared_exp_w1 (L12)", "layers.12.shared_experts.w1.weight"),
        ]:
            w = get_t(key).float()
            print(f"  {cls:20s} BF16 -> BFP8:", finalize_stats(eval_format(w, quant_dequant_bfp(w, 7))))
        return

    # Full sweep across ALL layers & ALL tensor classes
    t0 = time.perf_counter()
    mxfp4_bfp8_total = empty_acc()
    mxfp4_bfp4_total = empty_acc()
    mxfp4_by_layer_bfp8 = {}
    mxfp4_by_layer_bfp4 = {}

    # Find all MoE layer prefixes (28 main + 1 mtp)
    moe_prefixes = sorted({
        k.split(".experts.")[0] for k in wmap.keys() if ".experts." in k and k.endswith(".w1.weight")
    }, key=lambda p: (0 if p.startswith("layers.") else 1, int(p.split(".")[1])))

    print(f"Sweeping {len(moe_prefixes)} MoE layers (stride={args.expert_stride} experts/layer)...", flush=True)
    for pref in moe_prefixes:
        acc8 = empty_acc()
        acc4 = empty_acc()
        for e in range(0, 512, args.expert_stride):
            for proj in ("w1", "w2"):
                w = decode_mxfp4(get_t(f"{pref}.experts.{e}.{proj}.weight"), get_t(f"{pref}.experts.{e}.{proj}.weight_scale"))
                s8 = eval_format(w, quant_dequant_bfp(w, 7))
                s4 = eval_format(w, quant_dequant_bfp(w, 3))
                merge_stats(acc8, s8)
                merge_stats(acc4, s4)
                merge_stats(mxfp4_bfp8_total, s8)
                merge_stats(mxfp4_bfp4_total, s4)
        mxfp4_by_layer_bfp8[pref] = finalize_stats(acc8)
        mxfp4_by_layer_bfp4[pref] = finalize_stats(acc4)
        print(f"  {pref:14s}: BFP8 exact_elem={mxfp4_by_layer_bfp8[pref]['exact_elem_pct']}% | BFP4 exact_elem={mxfp4_by_layer_bfp4[pref]['exact_elem_pct']}% exact_blk={mxfp4_by_layer_bfp4[pref]['exact_blk_pct']}% sqnr={mxfp4_by_layer_bfp4[pref]['sqnr_db']}dB", flush=True)

    # Sweep ALL non-expert 2D BF16 weight matrices (with and without qscale_weight)
    nonexp_bfp8 = defaultdict(empty_acc)
    nonexp_bf16 = defaultdict(empty_acc)
    for name in sorted(wmap.keys()):
        if ".experts." in name or not name.endswith(".weight"):
            continue
        t = get_t(name)
        if t.ndim != 2 or t.dtype != torch.bfloat16:
            continue
        if name.startswith("vision") or name.startswith("patch_merger"):
            cls = "vision"
        elif name.startswith("mtp"):
            cls = "mtp_non_expert"
        elif name == "tok_embeddings.weight":
            cls = "embeddings"
        elif name == "output.weight":
            cls = "lm_head"
        elif ".shared_experts." in name:
            cls = "shared_experts"
        elif ".routed_expert_" in name:
            cls = "routed_latent_proj"
        elif ".gate." in name:
            cls = "router"
        elif ".indexer." in name:
            cls = "dsa_indexer"
        elif ".ffn.ffn." in name:
            cls = "dense_ffn"
        elif ".attention." in name:
            # Distinguish GDP vs DSA by checking if layer has decay.A_log
            lpref = name.split(".attention.")[0]
            cls = "gdp_recurrent" if f"{lpref}.attention.decay.A_log" in wmap else "dsa_attention"
        else:
            cls = "other"
        wf = t.float()
        merge_stats(nonexp_bfp8[cls], eval_format(wf, quant_dequant_bfp(wf, 7)))
        merge_stats(nonexp_bf16[cls], eval_format(wf, t.to(torch.bfloat16).float()))

    res = {
        "expert_stride": args.expert_stride,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "mxfp4_to_bfp8_overall": finalize_stats(mxfp4_bfp8_total),
        "mxfp4_to_bfp4_overall": finalize_stats(mxfp4_bfp4_total),
        "mxfp4_to_bfp8_by_layer": mxfp4_by_layer_bfp8,
        "mxfp4_to_bfp4_by_layer": mxfp4_by_layer_bfp4,
        "non_expert_bf16_to_bfp8_by_class": {k: finalize_stats(v) for k, v in sorted(nonexp_bfp8.items())},
        "non_expert_bf16_to_bf16_by_class": {k: finalize_stats(v) for k, v in sorted(nonexp_bf16.items())},
    }
    out_path = OUT_DIR / "exactness_results.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nDONE in {res['elapsed_s']}s -> {out_path}", flush=True)
    print("MXFP4 -> BFP8 overall:", res["mxfp4_to_bfp8_overall"])
    print("MXFP4 -> BFP4 overall:", res["mxfp4_to_bfp4_overall"])
    print("Non-expert BF16 -> BFP8:")
    for k, v in res["non_expert_bf16_to_bfp8_by_class"].items():
        print(f"  {k:20s}: exact_elem={v['exact_elem_pct']:7.3f}% max_abs={v['max_abs']:.5f} sqnr={v['sqnr_db']} dB")


if __name__ == "__main__":
    main()
