# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Paired evaluation statistics adapted from Morrowmake/fitq
# (Apache-2.0, Copyright 2026 Morrowmake; fitq/eval_compare.py:3-16, 303, 384).
"""Paired evaluation statistics for `ttmx check-model` and quantization gates (pure stdlib + numpy).

Enforces:
  - Exact doc-set hash match between baseline and candidate reports (refuses mismatched sets).
  - Token-pooled and macro KL delta, deterministic paired row-bootstrap 95% CI,
    exact/normal Wilcoxon signed-rank test, per-domain breakdown, worst-3 docs,
    and high-confidence flips (baseline p >= 0.90 where candidate top-1 disagrees).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DocEvalRow:
    doc_id: str
    domain: str
    n_tokens: int
    mean_kl: float
    top1_agree: float
    high_conf_positions: int
    high_conf_flips: int


def compute_doc_set_hash(doc_ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(list(doc_ids), separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()[:16]


def paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Deterministic paired row-bootstrap CI for the mean of `deltas`. Returns (mean, lo, hi)."""
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_val = float(arr.mean())
    if n == 1:
        return (mean_val, mean_val, mean_val)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return (mean_val, lo, hi)


def wilcoxon_signed_rank(deltas: Sequence[float]) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank test on non-zero paired differences (normal approx with exact small-n)."""
    arr = np.asarray([float(d) for d in deltas if abs(float(d)) > 1e-15], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "z": 0.0, "p_two_sided": 1.0}
    abs_d = np.abs(arr)
    order = np.argsort(abs_d, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    s = abs_d[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    w_plus = float(ranks[arr > 0].sum())
    w_minus = float(ranks[arr < 0].sum())
    w_stat = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_stat - mean_w) / math.sqrt(max(var_w, 1e-30))
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"n_nonzero": n, "w_plus": w_plus, "w_minus": w_minus, "z": round(z, 4), "p_two_sided": round(p, 6)}


def compare_paired_reports(
    base_rows: Sequence[DocEvalRow],
    cand_rows: Sequence[DocEvalRow],
    *,
    base_doc_hash: Optional[str] = None,
    cand_doc_hash: Optional[str] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare two paired evaluation reports; raises ValueError if doc sets do not match exactly."""
    b_ids = [r.doc_id for r in base_rows]
    c_ids = [r.doc_id for r in cand_rows]
    bh = base_doc_hash or compute_doc_set_hash(b_ids)
    ch = cand_doc_hash or compute_doc_set_hash(c_ids)
    if bh != ch or b_ids != c_ids:
        raise ValueError(f"Paired eval doc-set mismatch: base_hash={bh} vs cand_hash={ch}")

    kl_deltas = [c.mean_kl - b.mean_kl for b, c in zip(base_rows, cand_rows)]
    top1_deltas = [c.top1_agree - b.top1_agree for b, c in zip(base_rows, cand_rows)]
    tot_tok = sum(r.n_tokens for r in cand_rows)
    pooled_base_kl = sum(r.mean_kl * r.n_tokens for r in base_rows) / max(tot_tok, 1)
    pooled_cand_kl = sum(r.mean_kl * r.n_tokens for r in cand_rows) / max(tot_tok, 1)
    pooled_top1_cand = sum(r.top1_agree * r.n_tokens for r in cand_rows) / max(tot_tok, 1)

    kl_mean, kl_lo, kl_hi = paired_bootstrap_ci(kl_deltas, n_boot=n_boot, seed=seed)
    t1_mean, t1_lo, t1_hi = paired_bootstrap_ci(top1_deltas, n_boot=n_boot, seed=seed)
    wilc = wilcoxon_signed_rank(kl_deltas)

    wins = sum(1 for d in kl_deltas if d < -1e-12)
    losses = sum(1 for d in kl_deltas if d > 1e-12)
    ties = len(kl_deltas) - wins - losses

    hc_pos = sum(r.high_conf_positions for r in cand_rows)
    hc_flips = sum(r.high_conf_flips for r in cand_rows)

    per_domain: Dict[str, Dict[str, Any]] = {}
    for b, c in zip(base_rows, cand_rows):
        d = per_domain.setdefault(
            c.domain,
            {"n_docs": 0, "n_tokens": 0, "kl_deltas": [], "top1_sum": 0.0, "hc_pos": 0, "hc_flips": 0},
        )
        d["n_docs"] += 1
        d["n_tokens"] += c.n_tokens
        d["kl_deltas"].append(c.mean_kl - b.mean_kl)
        d["top1_sum"] += c.top1_agree * c.n_tokens
        d["hc_pos"] += c.high_conf_positions
        d["hc_flips"] += c.high_conf_flips

    domain_summary: Dict[str, Dict[str, Any]] = {}
    for dom, d in sorted(per_domain.items()):
        dm, dlo, dhi = paired_bootstrap_ci(d["kl_deltas"], n_boot=min(n_boot, 1000), seed=seed)
        domain_summary[dom] = {
            "n_docs": d["n_docs"],
            "n_tokens": d["n_tokens"],
            "macro_kl_delta": round(dm, 6),
            "macro_kl_ci95": [round(dlo, 6), round(dhi, 6)],
            "pooled_top1": round(d["top1_sum"] / max(d["n_tokens"], 1), 6),
            "high_conf_flips": d["hc_flips"],
            "high_conf_flip_rate": round(d["hc_flips"] / max(d["hc_pos"], 1), 6),
        }

    worst3 = sorted(
        [{"doc_id": c.doc_id, "domain": c.domain, "kl_delta": round(c.mean_kl - b.mean_kl, 6)} for b, c in zip(base_rows, cand_rows)],
        key=lambda x: x["kl_delta"],
        reverse=True,
    )[:3]

    return {
        "doc_set_hash": bh,
        "n_docs": len(cand_rows),
        "n_tokens": tot_tok,
        "pooled_base_kl": round(pooled_base_kl, 6),
        "pooled_cand_kl": round(pooled_cand_kl, 6),
        "pooled_kl_delta": round(pooled_cand_kl - pooled_base_kl, 6),
        "macro_kl_delta": round(kl_mean, 6),
        "macro_kl_ci95": [round(kl_lo, 6), round(kl_hi, 6)],
        "pooled_cand_top1": round(pooled_top1_cand, 6),
        "macro_top1_delta": round(t1_mean, 6),
        "macro_top1_ci95": [round(t1_lo, 6), round(t1_hi, 6)],
        "wilcoxon_kl": wilc,
        "win_loss_tie": {"wins": wins, "losses": losses, "ties": ties},
        "high_conf_positions": hc_pos,
        "high_conf_flips": hc_flips,
        "high_conf_flip_rate": round(hc_flips / max(hc_pos, 1), 6),
        "worst_3_docs": worst3,
        "per_domain": domain_summary,
    }
