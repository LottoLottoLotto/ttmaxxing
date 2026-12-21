# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
# Multiple-choice knapsack DP, read-probability formula, and routing-census stop rule
# adapted from Morrowmake/fitq (Apache-2.0, Copyright 2026 Morrowmake;
# fitq/budget/solver.py:68-111, fitq/budget/tools/perexpert.py:13-16, fitq/budget/probe_math.py:60-64).
"""Exact multiple-choice knapsack (MCKP) memory/precision/tier planner for `ttmx` (CPU-only, zero ttnn/torch).

Designed for multi-chip placement (NemoChonk, DeepSeek-V4.1-Flash M5):
  - Options per expert / tensor unit: e.g. {"on_card_bfp8", "on_card_bfp4", "on_card_lowbit", "cpu_mxfp4"}.
  - Exact DP minimizes sum_u damage[u][opt] subject to per-chip DRAM byte budget (with local polish).
  - Read probability model: P(expert e read in batch of n users) = 1 - (1 - f_e)^n, f_e = min(1, topk * share_e).
  - Adaptive routing census stop rule: <= 5% experts under 10 hits AND Spearman rank correlation >= 0.99.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PlanUnit:
    uid: str
    chip_id: int  # owning chip index (or -1 for replicated across all chips)
    role: str  # "attn", "shared", "expert", "router", "table"


def expert_read_prob(share: float, topk: int, n_users: int = 1) -> float:
    """Probability an expert with routing share `share` is read in a step of `n_users` concurrent users."""
    f_e = min(1.0, max(0.0, float(topk) * float(share)))
    return 1.0 - ((1.0 - f_e) ** max(1, int(n_users)))


def spearman_rank_corr(a: Sequence[float], b: Sequence[float]) -> float:
    """Pure-numpy Spearman rank correlation (handles ties via average ranks)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.size != xb.size or xa.size < 2:
        return 0.0

    def _avg_ranks(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty_like(x, dtype=np.float64)
        s = x[order]
        n = x.size
        i = 0
        while i < n:
            j = i
            while j + 1 < n and s[j + 1] == s[i]:
                j += 1
            r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = r
            i = j + 1
        return ranks

    ra = _avg_ranks(xa)
    rb = _avg_ranks(xb)
    da = ra - ra.mean()
    db = rb - rb.mean()
    denom = float(np.sqrt((da * da).sum() * (db * db).sum()))
    return float((da * db).sum() / denom) if denom > 0.0 else 0.0


@dataclass(frozen=True)
class CensusStatus:
    stop: bool
    tail_frac: float
    spearman: float
    reason: str


def check_routing_census_stop(
    prev_counts: Sequence[int],
    cur_counts: Sequence[int],
    *,
    min_hits: int = 10,
    max_tail_frac: float = 0.05,
    spearman_target: float = 0.99,
    dead_expert_spearman: float = 0.995,
    consecutive_dead_ok: int = 0,
) -> CensusStatus:
    """FITQ adaptive routing census stop rule (fitq/budget/probe_math.py:60-64)."""
    cur = np.asarray(cur_counts, dtype=np.int64)
    n_exp = max(1, int(cur.size))
    tail_frac = float((cur < int(min_hits)).sum()) / float(n_exp)
    rho = spearman_rank_corr(prev_counts, cur_counts)
    if tail_frac <= max_tail_frac and rho >= spearman_target:
        return CensusStatus(True, tail_frac, rho, "tail_and_spearman_met")
    if rho >= dead_expert_spearman and consecutive_dead_ok >= 2:
        return CensusStatus(True, tail_frac, rho, "dead_expert_escape")
    return CensusStatus(False, tail_frac, rho, "continue")


def solve_mckp_dp(
    units: Sequence[PlanUnit],
    damage: Mapping[str, Mapping[str, float]],
    cost_bytes: Callable[[str, str], int],
    allowed: Mapping[str, Sequence[str]],
    budget_bytes: int,
    fixed_bytes: int = 0,
    quantum: Optional[int] = None,
) -> Dict[str, str]:
    """Exact multiple-choice knapsack DP minimizing sum_u damage[u][opt] under budget_bytes.

    Adapted from fitq/budget/solver.py:68-111 with exact local upgrade polish.
    """
    ids = [u.uid for u in units]
    if not ids:
        return {}
    base = {uid: min(int(cost_bytes(uid, opt)) for opt in allowed[uid]) for uid in ids}
    slack = int(budget_bytes) - int(fixed_bytes) - sum(base.values())
    if slack < 0:
        raise ValueError(
            f"budget {budget_bytes} below cheapest feasible assignment {fixed_bytes + sum(base.values())} "
            f"(short by {-slack} bytes)"
        )
    q_step = int(quantum) if quantum is not None else max(1, slack // 200_000)
    M = int(slack // q_step)
    inf = np.inf
    f = np.full(M + 1, inf, dtype=np.float64)
    f[0] = 0.0
    choice = np.zeros((len(ids), M + 1), dtype=np.int16)
    opts_list: List[List[str]] = []

    for k, uid in enumerate(ids):
        ws = sorted(allowed[uid], key=lambda w: (int(cost_bytes(uid, w)), float(damage[uid][w])))
        opts_list.append(ws)
        g = np.full(M + 1, inf, dtype=np.float64)
        for j, w in enumerate(ws):
            delta = int(cost_bytes(uid, w)) - base[uid]
            q = (delta + q_step - 1) // q_step
            if q > M:
                continue
            cand = np.full(M + 1, inf, dtype=np.float64)
            cand[q:] = f[: M + 1 - q] + float(damage[uid][w])
            better = cand < g
            g[better] = cand[better]
            choice[k][better] = j
        f = g

    jbest = int(np.argmin(f))
    if not np.isfinite(f[jbest]):
        raise ValueError("no feasible MCKP assignment found")

    out: Dict[str, str] = {}
    j = jbest
    for k in range(len(ids) - 1, -1, -1):
        uid = ids[k]
        w = opts_list[k][int(choice[k][j])]
        out[uid] = w
        delta = int(cost_bytes(uid, w)) - base[uid]
        j -= (delta + q_step - 1) // q_step
    assert j == 0, f"MCKP backtrack residual j={j}"

    # Exact local upgrade polish: spend any unquantized leftover bytes on best damage drop
    used = int(fixed_bytes) + sum(int(cost_bytes(uid, out[uid])) for uid in ids)
    rem = int(budget_bytes) - used
    while rem > 0:
        best_gain = 0.0
        best_move: Optional[Tuple[str, str, int]] = None
        for uid in ids:
            cur_w = out[uid]
            cur_c = int(cost_bytes(uid, cur_w))
            cur_d = float(damage[uid][cur_w])
            for w in allowed[uid]:
                dc = int(cost_bytes(uid, w)) - cur_c
                if dc <= 0 or dc > rem:
                    continue
                gain = cur_d - float(damage[uid][w])
                if gain > best_gain:
                    best_gain = gain
                    best_move = (uid, w, dc)
        if best_move is None:
            break
        uid, w, dc = best_move
        out[uid] = w
        rem -= dc

    return out


def plan_per_chip_tiers(
    units: Sequence[PlanUnit],
    damage: Mapping[str, Mapping[str, float]],
    cost_bytes: Callable[[str, str], int],
    allowed: Mapping[str, Sequence[str]],
    per_chip_budget_bytes: Mapping[int, int],
    per_chip_fixed_bytes: Optional[Mapping[int, int]] = None,
) -> Dict[str, str]:
    """Solve independent exact MCKP per chip (chip_id >= 0); replicated units (chip_id == -1) solved against min budget."""
    fixed = per_chip_fixed_bytes or {}
    out: Dict[str, str] = {}
    chips = sorted(per_chip_budget_bytes.keys())
    rep_units = [u for u in units if u.chip_id < 0]
    if rep_units:
        min_budget = min(int(per_chip_budget_bytes[c]) - int(fixed.get(c, 0)) for c in chips)
        rep_sol = solve_mckp_dp(rep_units, damage, cost_bytes, allowed, budget_bytes=min_budget, fixed_bytes=0)
        out.update(rep_sol)
        rep_cost = sum(int(cost_bytes(u.uid, rep_sol[u.uid])) for u in rep_units)
    else:
        rep_cost = 0

    for c in chips:
        c_units = [u for u in units if u.chip_id == c]
        if not c_units:
            continue
        sol_c = solve_mckp_dp(
            c_units,
            damage,
            cost_bytes,
            allowed,
            budget_bytes=int(per_chip_budget_bytes[c]),
            fixed_bytes=int(fixed.get(c, 0)) + rep_cost,
        )
        out.update(sol_c)
    return out
