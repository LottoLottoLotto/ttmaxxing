"""Exact Tenstorrent BFP8_B and BFP4_B block-16 software quantizers (matching TT-Metal TILE_LAYOUT).

In TT-Metal TILE_LAYOUT, a 32x32 tile is 4 faces of 16x16; each 16-element row along the
last (column) dimension of the device tensor shares ONE 8-bit IEEE-754 exponent (biased +127).
Since `to_weight_tile` transposes PyTorch linear weights [N_out, K_in] -> device [K_in, N_out],
the 16-element shared-exponent blocks lie along dim=0 (N_out) of the PyTorch [N_out, K_in] tensor!
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


def quantize_bfp_blocks(
    w: torch.Tensor,
    mantissa_bits: int,
    block_dim: int = 0,
    block_size: int = 16,
    min_mse: bool = False,
) -> torch.Tensor:
    """Quantize a 2D tensor along `block_dim` in groups of `block_size` with shared 8-bit exponent.

    mantissa_bits:
      - BFP8_B: 7 (signed magnitude: 1 sign + 7-bit mantissa -> integer in [-127, 127], step = 2^(exp-6))
      - BFP4_B: 3 (signed magnitude: 1 sign + 3-bit mantissa -> integer in [-7, 7], step = 2^(exp-2))
    Wait: TT BFP8_B uses 1 sign bit + 7 mantissa bits (values 0..127 * 2^(exp-7) in [0, 2 - 2^-6)*2^exp,
    i.e. max representable magnitude = (127/64) * 2^exp = 1.984375 * 2^exp when shared_exp = floor(log2(max_abs))).
    For BFP4_B: 1 sign + 3 mantissa bits -> 0..7 * 2^(exp-2) (step = 2^(exp-2), max = 7/4 * 2^exp = 1.75 * 2^exp).
    """
    orig_shape = w.shape
    wf = w.float()
    if block_dim == 0:
        wf = wf.t().contiguous()  # now block dim is last dim (-1)
    rows, cols = wf.shape
    pad = (block_size - (cols % block_size)) % block_size
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))
    blk = wf.view(rows, -1, block_size)  # [R, B, 16]

    qmax = (1 << mantissa_bits) - 1  # 127 for BFP8_B, 7 for BFP4_B
    # Shared exponent = floor(log2(max_abs)) of block; scale = 2^(exp - (mantissa_bits - 1))
    max_abs = blk.abs().amax(dim=-1, keepdim=True)  # [R, B, 1]
    nonzero = max_abs > 0
    # frexp: max_abs = m * 2^e with m in [0.5, 1.0) -> floor(log2(max_abs)) = e - 1
    _, exp_i = torch.frexp(torch.where(nonzero, max_abs, torch.ones_like(max_abs)))
    shared_exp = (exp_i - 1).float()  # floor(log2(max_abs))

    def _quant_with_exp(exp_f: torch.Tensor) -> torch.Tensor:
        step = torch.ldexp(torch.ones_like(exp_f), (exp_f - (mantissa_bits - 1)).to(torch.int32))
        q = torch.round(blk / step).clamp(-qmax, qmax)
        return torch.where(nonzero, q * step, torch.zeros_like(blk))

    out = _quant_with_exp(shared_exp)
    if min_mse:
        best_err = (blk - out).pow(2).sum(dim=-1, keepdim=True)
        for delta in (-2.0, -1.0, 1.0):
            cand = _quant_with_exp(shared_exp + delta)
            err = (blk - cand).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            out = torch.where(better, cand, out)
            best_err = torch.where(better, err, best_err)

    out = out.view(rows, -1)
    if pad:
        out = out[:, :cols]
    if block_dim == 0:
        out = out.t().contiguous()
    return out.view(orig_shape)


def quantize_bfp8_b(w: torch.Tensor, block_dim: int = 0) -> torch.Tensor:
    return quantize_bfp_blocks(w, mantissa_bits=7, block_dim=block_dim, block_size=16, min_mse=False)


def quantize_bfp4_b(w: torch.Tensor, block_dim: int = 0, min_mse: bool = False) -> torch.Tensor:
    return quantize_bfp_blocks(w, mantissa_bits=3, block_dim=block_dim, block_size=16, min_mse=min_mse)


def weight_error_stats(w_ref: torch.Tensor, w_q: torch.Tensor) -> Dict[str, float]:
    r, q = w_ref.float(), w_q.float()
    diff = r - q
    sig_p = float(r.pow(2).sum().item())
    err_p = float(diff.pow(2).sum().item())
    sqnr_db = 10.0 * math.log10(sig_p / max(err_p, 1e-30)) if sig_p > 0 else 99.0
    rel_l2 = math.sqrt(err_p / max(sig_p, 1e-30))
    exact_frac = float((diff == 0).float().mean().item())
    return {
        "sqnr_db": round(sqnr_db, 2),
        "rel_l2": round(rel_l2, 6),
        "max_abs": round(float(diff.abs().max().item()), 6),
        "exact_frac": round(exact_frac, 4),
    }


def classify_nonexpert_key(key: str, gdp_layers: set | None = None) -> str:
    """Map a NemoChonk checkpoint key to its non-expert weight class (or '' if excluded)."""
    if key == "output.weight":
        return "lm_head"
    if not key.startswith("layers.") or not key.endswith(".weight"):
        return ""
    if ".experts." in key:
        return ""  # routed experts (MXFP4)
    if "norm" in key or "conv" in key or "embeddings" in key:
        return ""  # norms, conv1d, embeddings stay exact
    parts = key.split(".")
    layer_idx = int(parts[1])
    if ".attention." in key:
        if gdp_layers is not None and layer_idx in gdp_layers:
            if ".wo.weight" in key:
                return "gdp_wo"
            return "gdp_qkvgdb"
        return "dsa_proj"
    if ".shared_experts." in key:
        return "shared_ffn"
    if ".gate.weight" in key:
        return "router_gate"
    if ".routed_expert_down_proj." in key or ".routed_expert_up_proj." in key:
        return "latent_proj"
    if ".ffn.ffn." in key:
        return "dense_ffn"
    return ""
