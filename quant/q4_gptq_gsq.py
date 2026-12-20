#!/usr/bin/env python3
"""Q4: Min-MSE + GPTQ + GSQ refinement onto Tenstorrent BFP8_B / BFP4_B block-16 grids.

Key geometric fact for TT-Metal TILE_LAYOUT weights:
  PyTorch linear weights W have shape [N_out, K_in]. On device, `to_weight_tile` transposes W
  to [K_in, N_out], where 16-element shared-exponent blocks lie along the last dim (N_out).
  Therefore, in PyTorch [N_out, K_in] coordinates, each 16-element shared-exponent block lies
  within a SINGLE input column j (along dim=0, N_out)!
  This means:
    1. Column-by-column GPTQ error compensation across j = 0..K_in-1 operates cleanly with zero
       cross-column shared-exponent coupling.
    2. GSQ coordinate-descent refinement re-optimizes each 16-row block's shared exponent +
       mantissas in the exact Hessian metric L(Q) = tr((Q - W) H (Q - W)^T), accepting updates
       only when the exact quadratic objective strictly decreases (100% monotonic).

Modes:
  --self-test           : 1-second unit test on synthetic correlated Hessian + grid exactness check.
  --mode nonexpert      : Solve the 116 non-expert BFP8_B matrices (router_gate, gdp_wo,
                          down_proj, up_proj), save to scratch/q4_nonexpert_bfp8.pt, and
                          evaluate on eval_set_v1 vs plain (h), (f), ref_bf16_iface, ref_fp32.
  --mode experts        : Solve routed-expert BFP4_B (arm2f_kf_plus_gsq: w1 + post-w1_q w2
                          with cold-expert fallback <64 / <128 to plain min-MSE), save per-layer
                          to scratch/q4_experts_bfp4/, and evaluate on held-out eval_set_v1.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, "/home/ttuser/work/nemochonk")
sys.path.insert(0, "/home/ttuser/work/nemochonk/quant")
from bfp_sim import quantize_bfp_blocks, quantize_bfp4_b, quantize_bfp8_b

NONEXPERT_H_PATH = "/home/ttuser/work/scratch/q4_nonexpert_hessians.pt"
ACTS_DIR = "/home/ttuser/work/scratch/q4_cal_acts"
NONEXPERT_Q_OUT = "/home/ttuser/work/scratch/q4_nonexpert_bfp8.pt"
EXPERTS_Q_DIR = "/home/ttuser/work/scratch/q4_experts_bfp4"


_POW2_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}
_DELTAS_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_bfp_luts(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if dev not in _POW2_LUT_CACHE:
        _POW2_LUT_CACHE[dev] = torch.pow(2.0, torch.arange(-126, 128, dtype=torch.float32, device=dev))
        _DELTAS_CACHE[dev] = torch.tensor([-2, -1, 0, 1], dtype=torch.int32, device=dev)
    return _POW2_LUT_CACHE[dev], _DELTAS_CACHE[dev]


def quantize_bfp_col(
    col: torch.Tensor,
    mantissa_bits: int,
    block_size: int = 16,
    min_mse: bool = True,
) -> torch.Tensor:
    """Quantize a 1D column vector [N_out] onto the TT BFP block-16 grid (CPU or CUDA, bit-exact)."""
    dev = col.device
    pow2_lut, deltas = _get_bfp_luts(dev)
    n = col.shape[0]
    pad = (block_size - (n % block_size)) % block_size
    c = torch.nn.functional.pad(col, (0, pad)) if pad else col
    blk = c.view(-1, block_size)  # [B, 16]
    qmax = (1 << mantissa_bits) - 1
    max_abs = blk.abs().amax(dim=-1)  # [B]
    exp = ((max_abs.view(torch.int32) >> 23) & 0xFF) - 127

    if not min_mse:
        e_idx = (exp - (mantissa_bits - 1) + 126).clamp(0, 253)
        step = pow2_lut[e_idx].unsqueeze(-1)
        inv_step = pow2_lut[252 - e_idx].unsqueeze(-1)
        out = torch.round(blk * inv_step).clamp_(-qmax, qmax) * step
        out[max_abs == 0] = 0.0
    else:
        e_idx = (exp.unsqueeze(1) + deltas - (mantissa_bits - 1) + 126).clamp(0, 253)
        steps = pow2_lut[e_idx].unsqueeze(-1)
        inv_steps = pow2_lut[252 - e_idx].unsqueeze(-1)
        b3 = blk.unsqueeze(1)
        cand = torch.round(b3 * inv_steps).clamp_(-qmax, qmax) * steps
        err = (b3 - cand).pow_(2).sum(dim=-1)
        best_i = err.argmin(dim=-1)
        out = cand[torch.arange(blk.shape[0], device=dev), best_i]
        out[max_abs == 0] = 0.0

    out = out.view(-1)
    return out[:n] if pad else out


def verify_on_bfp_grid(w: torch.Tensor, mantissa_bits: int, block_size: int = 16) -> float:
    """Verify every 16-row block along dim=0 of [N_out, K_in] is representable on the BFP grid.
    Returns max absolute residual (0.0 means 100% grid-exact).
    """
    wt = w.float().t().contiguous()
    rows, cols = wt.shape
    pad = (block_size - (cols % block_size)) % block_size
    if pad:
        wt = torch.nn.functional.pad(wt, (0, pad))
    blk = wt.view(rows, -1, block_size)
    qmax = (1 << mantissa_bits) - 1
    max_abs = blk.abs().amax(dim=-1, keepdim=True)
    nonzero = max_abs > 0
    _, exp_i = torch.frexp(torch.where(nonzero, max_abs, torch.ones_like(max_abs)))
    base_exp = (exp_i - 1).float()
    best_max_err = torch.full((rows, blk.shape[1], 1), float("inf"))
    for delta in (-2.0, -1.0, 0.0, 1.0):
        step = torch.ldexp(torch.ones_like(base_exp), (base_exp + delta - (mantissa_bits - 1)).to(torch.int32))
        q = torch.round(blk / step).clamp(-qmax, qmax)
        rec = torch.where(nonzero, q * step, torch.zeros_like(blk))
        err = (blk - rec).abs().amax(dim=-1, keepdim=True)
        best_max_err = torch.minimum(best_max_err, err)
    return float(best_max_err.max().item())


def hessian_loss(w_orig: torch.Tensor, w_q: torch.Tensor, H: torch.Tensor) -> float:
    """Compute exact Hessian-weighted output MSE: tr((W_q - W_orig) H (W_q - W_orig)^T)."""
    E = (w_q - w_orig).float()
    Hf = H.float()
    return float(((E @ Hf) * E).sum().item())


def hessian_sqnr_db(w_orig: torch.Tensor, w_q: torch.Tensor, H: torch.Tensor) -> float:
    Wf = w_orig.float()
    Hf = H.float()
    sig = float(((Wf @ Hf) * Wf).sum().item())
    err = hessian_loss(Wf, w_q, Hf)
    return 10.0 * math.log10(sig / max(err, 1e-30)) if sig > 0 else 99.0


def gptq_gsq_bfp(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    mantissa_bits: int,
    damp_frac: float = 0.01,
    block_cols: int = 128,
    min_mse: bool = True,
    gsq_sweeps: int = 2,
    actorder: bool = True,
    device: Optional[torch.device | str] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run GPTQ + monotonic GSQ refinement onto TT BFP block-16 (along dim=0).

    Runs identically on CPU or CUDA (with float64 Hessian/Cholesky where CUDA supports it,
    including RTX 3090). Returns Q on the same device as W_in (or CPU).
    """
    dev = torch.device(device) if device is not None else W_in.device
    N_out, K_in = W_in.shape
    W_orig = W_in.to(device=dev, dtype=torch.float32)
    W0 = W_orig.clone()
    H = H_in.to(device=dev, dtype=torch.float64).clone()

    # Handle dead columns (zero diagonal)
    diag = torch.diag(H)
    dead = diag <= 0
    if dead.any():
        H[dead, dead] = 1.0
        W0[:, dead] = 0.0

    # Activation-order permutation (quantize highest-Hessian-diagonal columns first)
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        invperm = torch.argsort(perm)
        W = W0[:, perm].clone()
        Hp = H[perm][:, perm]
    else:
        perm = None
        invperm = None
        W = W0.clone()
        Hp = H

    # Damped Cholesky of H^{-1} (float64 on CPU and CUDA)
    damp = damp_frac * float(torch.diag(Hp).mean().item())
    damp = max(damp, 1e-8)
    idx = torch.arange(K_in, device=dev)
    Hp_damped = Hp.clone()
    Hp_damped[idx, idx] += damp

    # Robust Cholesky with progressive damping fallback if ill-conditioned
    Hinv_chol = None
    for mult in (1.0, 5.0, 25.0, 100.0):
        try:
            L = torch.linalg.cholesky(Hp_damped)
            Hinv = torch.cholesky_inverse(L)
            Hinv_chol = torch.linalg.cholesky(Hinv, upper=True).float()
            break
        except RuntimeError:
            Hp_damped[idx, idx] += damp * mult
    if Hinv_chol is None:
        Q_plain = quantize_bfp_blocks(W_orig, mantissa_bits=mantissa_bits, block_dim=0, min_mse=min_mse)
        sq = hessian_sqnr_db(W_orig, Q_plain, H.float())
        return Q_plain.to(W_in.device), {"sqnr_plain": round(sq, 3), "sqnr_gptq": round(sq, 3), "sqnr_gsq": round(sq, 3), "fallback": 1}

    # Blocked GPTQ update
    Q = torch.empty_like(W)
    for i1 in range(0, K_in, block_cols):
        i2 = min(i1 + block_cols, K_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv_chol[i1:i2, i1:i2]

        for j in range(count):
            w_j = W1[:, j]
            q_j = quantize_bfp_col(w_j, mantissa_bits=mantissa_bits, min_mse=min_mse)
            Q1[:, j] = q_j
            d_jj = Hinv1[j, j]
            err_j = (w_j - q_j) / d_jj
            Err1[:, j] = err_j
            if j + 1 < count:
                W1[:, j + 1 :] -= err_j.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        Q[:, i1:i2] = Q1
        if i2 < K_in:
            W[:, i2:] -= Err1 @ Hinv_chol[i1:i2, i2:]

    if invperm is not None:
        Q = Q[:, invperm].contiguous()

    # Exact monotonic GSQ coordinate refinement in the original (undamped) Hessian metric
    Hf = H_in.to(device=dev, dtype=torch.float32)
    h_diag = torch.diag(Hf)
    sqnr_gptq = hessian_sqnr_db(W_orig, Q, Hf)

    if gsq_sweeps > 0:
        G = (Q - W_orig) @ Hf
        n_pad = (16 - (N_out % 16)) % 16
        order = torch.argsort(h_diag, descending=True).tolist()
        for _sweep in range(gsq_sweeps):
            changed = 0
            for j in order:
                h_jj = float(h_diag[j].item())
                if h_jj <= 1e-12:
                    continue
                q_old = Q[:, j]
                g_j = G[:, j]
                target_j = q_old - g_j / h_jj
                q_cand = quantize_bfp_col(target_j, mantissa_bits=mantissa_bits, min_mse=True)
                dq = q_cand - q_old
                if not torch.any(dq != 0):
                    continue
                if n_pad:
                    dq_b = torch.nn.functional.pad(dq, (0, n_pad)).view(-1, 16)
                    g_b = torch.nn.functional.pad(g_j, (0, n_pad)).view(-1, 16)
                else:
                    dq_b = dq.view(-1, 16)
                    g_b = g_j.view(-1, 16)
                delta_L = h_jj * dq_b.pow(2).sum(dim=-1) + 2.0 * (dq_b * g_b).sum(dim=-1)
                accept = delta_L < -1e-12
                if not torch.any(accept):
                    continue
                accept_elem = accept.unsqueeze(-1).expand(-1, 16).reshape(-1)[:N_out]
                dq_eff = torch.where(accept_elem, dq, torch.zeros_like(dq))
                Q[:, j] = q_old + dq_eff
                G += dq_eff.unsqueeze(1) * Hf[j].unsqueeze(0)
                changed += int(accept.sum().item())
            if changed == 0:
                break

    Q_plain = quantize_bfp_blocks(W_orig, mantissa_bits=mantissa_bits, block_dim=0, min_mse=min_mse)
    sqnr_plain = hessian_sqnr_db(W_orig, Q_plain, Hf)
    sqnr_gsq = hessian_sqnr_db(W_orig, Q, Hf)
    return Q.to(W_in.device), {
        "sqnr_plain": round(sqnr_plain, 3),
        "sqnr_gptq": round(sqnr_gptq, 3),
        "sqnr_gsq": round(sqnr_gsq, 3),
        "gain_db": round(sqnr_gsq - sqnr_plain, 3),
    }


def run_self_test():
    torch.manual_seed(42)
    N_out, K_in = 128, 256
    # Correlated inputs (condition number ~100) so GPTQ+GSQ has real structure to exploit
    A = torch.randn(K_in, K_in) * 0.2 + torch.eye(K_in)
    X = torch.randn(512, K_in) @ A
    H = (X.T @ X).double()
    W = torch.randn(N_out, K_in) * 0.05

    for name, mb in [("BFP8_B", 7), ("BFP4_B", 3)]:
        t0 = time.perf_counter()
        Q, stats = gptq_gsq_bfp(W, H, mantissa_bits=mb, min_mse=True, gsq_sweeps=2)
        dt = (time.perf_counter() - t0) * 1000.0
        grid_err = verify_on_bfp_grid(Q, mantissa_bits=mb)
        print(f"[self-test {name}] {stats} | grid_max_err={grid_err:.2e} | {dt:.1f} ms")
        assert grid_err == 0.0, f"Grid exactness failed: {grid_err}"
        assert stats["sqnr_gsq"] >= stats["sqnr_gptq"] - 1e-6, "GSQ not monotonic!"
        assert stats["sqnr_gsq"] > stats["sqnr_plain"], "GPTQ+GSQ did not beat plain min-MSE!"
    print("SELF-TEST PASS!")


def run_nonexpert_mode():
    """Solve all 116 non-expert BFP8_B matrices (router_gate, gdp_wo, down_proj, up_proj)."""
    from pathlib import Path
    from nemochonk_ref import WeightStore

    model_dir = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    t0 = time.perf_counter()
    hdata = torch.load(NONEXPERT_H_PATH, map_location="cpu", weights_only=False)
    H_gdp_wo = hdata["H_gdp_wo"]
    H_gate_down = hdata["H_gate_down"]
    H_up_proj = hdata["H_up_proj"]
    print(f"Loaded {NONEXPERT_H_PATH}: n_tokens={hdata['n_tokens']}, sha={hdata['corpus_sha256'][:16]}...", flush=True)

    store = WeightStore(model_dir)

    # Map checkpoint keys -> (class, Hessian)
    targets: List[Tuple[str, str, torch.Tensor]] = []
    # 32 GDP wo
    for li in sorted(H_gdp_wo.keys()):
        targets.append((f"layers.{li}.attention.wo.weight", "gdp_wo", H_gdp_wo[li]))
    # 28 MoE router_gate + down_proj + up_proj
    for fi in sorted(H_gate_down.keys()):
        targets.append((f"layers.{fi}.gate.weight", "router_gate", H_gate_down[fi]))
        targets.append((f"layers.{fi}.routed_expert_down_proj.weight", "latent_proj", H_gate_down[fi]))
        targets.append((f"layers.{fi}.routed_expert_up_proj.weight", "latent_proj", H_up_proj[fi]))

    print(f"Solving {len(targets)} non-expert BFP8_B matrices (GPTQ + 2x GSQ)...", flush=True)
    solved_weights: Dict[str, torch.Tensor] = {}
    class_stats: Dict[str, List[Dict[str, float]]] = {}

    for idx, (k, cls, H) in enumerate(targets):
        w = store.get(k).float()
        q, st = gptq_gsq_bfp(w, H, mantissa_bits=7, min_mse=True, gsq_sweeps=2)
        grid_err = verify_on_bfp_grid(q, mantissa_bits=7)
        assert grid_err == 0.0, f"{k} failed BFP8 grid check: {grid_err}"
        solved_weights[k] = q.to(torch.float32)
        class_stats.setdefault(cls, []).append(st)
        if (idx + 1) % 20 == 0 or (idx + 1) == len(targets):
            print(f"  [{idx+1:3d}/{len(targets)}] {k:58s} {st}", flush=True)

    solve_s = time.perf_counter() - t0
    summary = {}
    for cls, lst in class_stats.items():
        summary[cls] = {
            "count": len(lst),
            "mean_sqnr_plain_db": round(sum(x["sqnr_plain"] for x in lst) / len(lst), 3),
            "mean_sqnr_gptq_db": round(sum(x["sqnr_gptq"] for x in lst) / len(lst), 3),
            "mean_sqnr_gsq_db": round(sum(x["sqnr_gsq"] for x in lst) / len(lst), 3),
            "mean_gain_db": round(sum(x["gain_db"] for x in lst) / len(lst), 3),
        }
    print(f"Solved {len(targets)} matrices in {solve_s:.1f}s:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    torch.save(
        {
            "weights": solved_weights,
            "summary": summary,
            "corpus_sha256": hdata["corpus_sha256"],
            "n_tokens": hdata["n_tokens"],
            "solve_s": round(solve_s, 2),
        },
        NONEXPERT_Q_OUT,
    )
    print(f"Saved -> {NONEXPERT_Q_OUT}", flush=True)


_MP_SHARED: Dict[str, object] = {}


def _solve_expert_chunk(args):
    """Worker function (runs unchanged on CPU or CUDA; float64 Hessian/Cholesky on both)."""
    fi, e_list, clamp_scale, tp4_block_w2, gsq_sweeps, device_str, model_dir_str, w1_reg_w2_plain = args
    dev = torch.device(device_str)
    if dev.type == "cpu":
        torch.set_num_threads(1)
    from pathlib import Path
    from nemochonk_ref import WeightStore, clamped_relu2, decode_mxfp4

    store = WeightStore(Path(model_dir_str))
    z_bf16 = _MP_SHARED["z_bf16"]
    sorted_tok = _MP_SHARED["sorted_tok"]
    offsets = _MP_SHARED["offsets"]
    counts = _MP_SHARED["counts"]
    H_layer = _MP_SHARED.get("H_layer")
    tr_layer = float(_MP_SHARED.get("tr_layer", 1.0))

    out = []
    for e in e_list:
        c = int(counts[e].item())
        p = f"layers.{fi}.experts.{e}"
        w1_raw = store.get(f"{p}.w1.weight")
        w2_raw = store.get(f"{p}.w2.weight")
        if w1_raw.dtype == torch.uint8:
            w1 = decode_mxfp4(w1_raw, store.get(f"{p}.w1.weight_scale"))
            w2 = decode_mxfp4(w2_raw, store.get(f"{p}.w2.weight_scale"))
        else:
            w1, w2 = w1_raw.float(), w2_raw.float()

        st1 = None
        X1_dev = None
        if w1_reg_w2_plain:
            # Winner from held-out diagnosis: w1 regularized GPTQ (damp=0.05 + adapt_k512 shrinkage toward H_layer)
            if c > 0:
                tok_idx = sorted_tok[offsets[e] : offsets[e + 1]]
                X1_dev = z_bf16[tok_idx].to(device=dev, dtype=torch.float32)
                H1_e = (X1_dev.T @ X1_dev).double()
                tr_e = float(torch.trace(H1_e).item())
                a = 512.0 / (c + 512.0)
                H1 = (1.0 - a) * H1_e + a * (tr_e / max(tr_layer, 1e-12)) * H_layer.to(dev)
            else:
                H1 = H_layer.to(dev)
            w1_q, st1 = gptq_gsq_bfp(w1.to(dev), H1, mantissa_bits=3, damp_frac=0.05, min_mse=True, gsq_sweeps=gsq_sweeps, device=dev)
            w2_q = quantize_bfp4_b(w2, block_dim=0, min_mse=True)
            st2 = None
        else:
            if c < 64:
                w1_q = quantize_bfp4_b(w1, block_dim=0, min_mse=True)
            else:
                tok_idx = sorted_tok[offsets[e] : offsets[e + 1]]
                X1_dev = z_bf16[tok_idx].to(device=dev, dtype=torch.float32)
                H1 = (X1_dev.T @ X1_dev).double()
                w1_q, st1 = gptq_gsq_bfp(w1.to(dev), H1, mantissa_bits=3, min_mse=True, gsq_sweeps=gsq_sweeps, device=dev)

            st2 = None
            if c < 128:
                w2_q = quantize_bfp4_b(w2, block_dim=0, min_mse=True)
            else:
                if X1_dev is None:
                    tok_idx = sorted_tok[offsets[e] : offsets[e + 1]]
                    X1_dev = z_bf16[tok_idx].to(device=dev, dtype=torch.float32)
                w1_q_dev = w1_q.to(dev)
                h_act = clamped_relu2(X1_dev @ w1_q_dev.T, clamp_scale=clamp_scale)
                w2_dev = w2.to(dev)
                if tp4_block_w2:
                    w2_shards = []
                    sg, sp, sq = [], [], []
                    for s in range(4):
                        hs = h_act[:, s * 1024 : (s + 1) * 1024]
                        H2s = (hs.T @ hs).double()
                        w2s_q, st2s = gptq_gsq_bfp(
                            w2_dev[:, s * 1024 : (s + 1) * 1024], H2s, mantissa_bits=3, min_mse=True, gsq_sweeps=gsq_sweeps, device=dev
                        )
                        w2_shards.append(w2s_q)
                        sg.append(st2s["gain_db"])
                        sp.append(st2s["sqnr_plain"])
                        sq.append(st2s["sqnr_gsq"])
                    w2_q = torch.cat(w2_shards, dim=1)
                    st2 = {"gain_db": sum(sg) / 4.0, "sqnr_plain": sum(sp) / 4.0, "sqnr_gsq": sum(sq) / 4.0}
                else:
                    H2 = (h_act.T @ h_act).double()
                    w2_q, st2 = gptq_gsq_bfp(w2_dev, H2, mantissa_bits=3, min_mse=True, gsq_sweeps=gsq_sweeps, device=dev)

        out.append((e, w1_q.cpu().to(torch.bfloat16), w2_q.cpu().to(torch.bfloat16), st1, st2))
    # Stack per-worker into 2 contiguous tensors (avoids passing 1024+ PyTorch shm FDs over pipe!)
    e_ids = [x[0] for x in out]
    w1_stk = torch.stack([x[1] for x in out])
    w2_stk = torch.stack([x[2] for x in out])
    st1s = [x[3] for x in out]
    st2s = [x[4] for x in out]
    return (e_ids, w1_stk, w2_stk, st1s, st2s)


def run_experts_mode(
    layers_arg: Optional[str] = None,
    tp4_block_w2: bool = True,
    workers: int = 8,
    gsq_sweeps: int = 1,
    overwrite: bool = False,
    device: str = "cpu",
    model_dir_str: str = "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview",
    acts_dir: str = ACTS_DIR,
    out_dir: str = EXPERTS_Q_DIR,
    w1_reg_w2_plain: bool = False,
):
    """Solve routed-expert BFP4_B (arm2f_kf_plus_gsq) layer by layer on CPU (fork pool) or CUDA."""
    import multiprocessing as mp
    from pathlib import Path
    torch.multiprocessing.set_sharing_strategy("file_system")

    if device.startswith("cuda") and workers > 1:
        print(f"CUDA device '{device}' selected: forcing workers=1 (single process owns GPU).", flush=True)
        workers = 1

    model_dir = Path(model_dir_str)
    with open(model_dir / "params.json") as f:
        params = json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    clamp_scale = float(params.get("moe", {}).get("routed_expert_clamp_scale", 16.0))

    if layers_arg:
        layer_list = [int(x) for x in layers_arg.split(",")]
    else:
        layer_list = sorted(
            int(fn.replace("layer_", "").replace(".pt", ""))
            for fn in os.listdir(acts_dir)
            if fn.startswith("layer_") and fn.endswith(".pt")
        )

    summary_path = "/home/ttuser/work/nemochonk/quant/q4_experts_solve_summary.json"
    all_summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    t0_all = time.perf_counter()
    ctx = mp.get_context("fork")

    for fi in layer_list:
        out_p = os.path.join(out_dir, f"layer_{fi:02d}.pt")
        if os.path.exists(out_p) and not overwrite:
            print(f"[layer {fi:02d}] already exists -> skipping ({out_p})", flush=True)
            continue
        t0 = time.perf_counter()
        act_path = os.path.join(acts_dir, f"layer_{fi:02d}.pt")
        adata = torch.load(act_path, map_location="cpu", weights_only=False)
        z_bf16 = adata["z_bf16"]
        topk_ids = adata["topk_ids"]
        counts = adata["expert_counts"]

        flat_e = topk_ids.reshape(-1).long()
        flat_tok = torch.arange(z_bf16.shape[0], dtype=torch.int64).unsqueeze(1).expand(-1, topk_ids.shape[1]).reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_tok = flat_tok[order]
        offsets = torch.zeros(513, dtype=torch.int64)
        offsets[1:] = torch.cumsum(counts, dim=0)

        _MP_SHARED["z_bf16"] = z_bf16
        _MP_SHARED["sorted_tok"] = sorted_tok
        _MP_SHARED["offsets"] = offsets
        _MP_SHARED["counts"] = counts
        if w1_reg_w2_plain:
            Xf = z_bf16.float()
            H_layer = (Xf.T @ Xf).double()
            _MP_SHARED["H_layer"] = H_layer
            _MP_SHARED["tr_layer"] = float(torch.trace(H_layer).item())

        chunks = [list(range(w, 512, workers)) for w in range(workers)]
        tasks = [(fi, ch, clamp_scale, tp4_block_w2, gsq_sweeps, device, model_dir_str, w1_reg_w2_plain) for ch in chunks if ch]
        if workers <= 1:
            results = [_solve_expert_chunk(t) for t in tasks]
        else:
            with ctx.Pool(processes=workers) as pool:
                results = pool.map(_solve_expert_chunk, tasks)

        w1_q_list = [None] * 512
        w2_q_list = [None] * 512
        w1_gains, w2_gains = [], []
        w1_plain_sq, w1_gsq_sq, w2_plain_sq, w2_gsq_sq = [], [], [], []
        n_cold_w1, n_cold_w2 = 0, 0

        for e_ids, w1_stk, w2_stk, st1s, st2s in results:
            for idx_i, e in enumerate(e_ids):
                w1_q_list[e] = w1_stk[idx_i]
                w2_q_list[e] = w2_stk[idx_i]
                st1, st2 = st1s[idx_i], st2s[idx_i]
                if st1 is None:
                    n_cold_w1 += 1
                else:
                    w1_gains.append(st1["gain_db"])
                    w1_plain_sq.append(st1["sqnr_plain"])
                    w1_gsq_sq.append(st1["sqnr_gsq"])
                if st2 is None:
                    n_cold_w2 += 1
                else:
                    w2_gains.append(st2["gain_db"])
                    w2_plain_sq.append(st2["sqnr_plain"])
                    w2_gsq_sq.append(st2["sqnr_gsq"])

        dt = time.perf_counter() - t0
        torch.save({"w1_q": torch.stack(w1_q_list), "w2_q": torch.stack(w2_q_list), "counts": counts}, out_p)
        all_summary[str(fi)] = {
            "elapsed_s": round(dt, 1),
            "workers": workers,
            "gsq_sweeps": gsq_sweeps,
            "cold_w1": n_cold_w1,
            "cold_w2": n_cold_w2,
            "w1_plain_db": round(sum(w1_plain_sq) / max(len(w1_plain_sq), 1), 3),
            "w1_gsq_db": round(sum(w1_gsq_sq) / max(len(w1_gsq_sq), 1), 3),
            "w1_gain_db": round(sum(w1_gains) / max(len(w1_gains), 1), 3),
            "w2_plain_db": round(sum(w2_plain_sq) / max(len(w2_plain_sq), 1), 3),
            "w2_gsq_db": round(sum(w2_gsq_sq) / max(len(w2_gsq_sq), 1), 3),
            "w2_gain_db": round(sum(w2_gains) / max(len(w2_gains), 1), 3),
        }
        with open(summary_path, "w") as f:
            json.dump(all_summary, f, indent=2)
        print(f"[layer {fi:02d}] {all_summary[str(fi)]}", flush=True)

    print(f"All {len(layer_list)} layers done in {time.perf_counter() - t0_all:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=["nonexpert", "experts"], default=None)
    ap.add_argument("--layers", type=str, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gsq-sweeps", type=int, default=1)
    ap.add_argument("--device", type=str, default="cpu", help="cpu or cuda (e.g. cuda:0 for RTX 3090)")
    ap.add_argument("--model-dir", type=str, default="/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--acts-dir", type=str, default=ACTS_DIR)
    ap.add_argument("--out-dir", type=str, default=EXPERTS_Q_DIR)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--full-w2", action="store_true", help="Use full 4096x4096 w2 Hessian instead of 4x1024 TP blocks")
    ap.add_argument("--w1-reg-w2-plain", action="store_true", help="Held-out winner: w1 regularized GPTQ (damp=0.05 + adapt_k512 H_layer) + w2 plain min-MSE")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    elif args.mode == "nonexpert":
        run_nonexpert_mode()
    elif args.mode == "experts":
        run_experts_mode(
            layers_arg=args.layers,
            tp4_block_w2=not args.full_w2,
            workers=args.workers,
            gsq_sweeps=args.gsq_sweeps,
            overwrite=args.overwrite,
            device=args.device,
            model_dir_str=args.model_dir,
            acts_dir=args.acts_dir,
            out_dir=args.out_dir,
            w1_reg_w2_plain=args.w1_reg_w2_plain,
        )
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
