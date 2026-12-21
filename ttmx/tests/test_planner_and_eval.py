# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ttmx.core.planner (MCKP + read prob + census stop) and ttmx.core.eval_stats."""
from __future__ import annotations

from ttmx.core.eval_stats import DocEvalRow, compare_paired_reports, compute_doc_set_hash
from ttmx.core.planner import (
    PlanUnit,
    check_routing_census_stop,
    expert_read_prob,
    plan_per_chip_tiers,
    solve_mckp_dp,
)


def test_mckp_and_tiers() -> None:
    # 4 experts on chip 0, options: cpu_mxfp4 (0 card bytes, high latency/damage), bfp4 (10 MB, med), bfp8 (20 MB, 0)
    units = [PlanUnit(f"e{i}", chip_id=0, role="expert") for i in range(4)]
    costs = {"cpu_mxfp4": 0, "on_card_bfp4": 10_000_000, "on_card_bfp8": 20_000_000}
    # Hot experts e0, e1 have high damage if offloaded; cold e2, e3 have tiny damage
    damage = {
        "e0": {"cpu_mxfp4": 10.0, "on_card_bfp4": 2.0, "on_card_bfp8": 0.0},
        "e1": {"cpu_mxfp4": 8.0, "on_card_bfp4": 1.5, "on_card_bfp8": 0.0},
        "e2": {"cpu_mxfp4": 0.5, "on_card_bfp4": 0.2, "on_card_bfp8": 0.0},
        "e3": {"cpu_mxfp4": 0.2, "on_card_bfp4": 0.1, "on_card_bfp8": 0.0},
    }
    allowed = {u.uid: ("cpu_mxfp4", "on_card_bfp4", "on_card_bfp8") for u in units}
    # Budget = 30 MB -> optimal is e0=bfp8 (20 MB, d=0), e1=bfp4 (10 MB, d=1.5), e2=cpu (0, d=0.5), e3=cpu (0, d=0.2) -> total d=2.2
    # vs e0=bfp4, e1=bfp4, e2=bfp4 -> d=2.0+1.5+0.2+0.2=3.9 (worse!)
    sol = solve_mckp_dp(units, damage, lambda u, w: costs[w], allowed, budget_bytes=30_000_000)
    assert sol == {"e0": "on_card_bfp8", "e1": "on_card_bfp4", "e2": "cpu_mxfp4", "e3": "cpu_mxfp4"}, sol

    # Multi-chip per-chip budgets
    units2 = [
        PlanUnit("rep_attn", chip_id=-1, role="attn"),
        PlanUnit("c0_e0", chip_id=0, role="expert"),
        PlanUnit("c1_e0", chip_id=1, role="expert"),
    ]
    d2 = {
        "rep_attn": {"bfp8": 0.0, "bfp4": 5.0},
        "c0_e0": {"bfp8": 0.0, "cpu": 2.0},
        "c1_e0": {"bfp8": 0.0, "cpu": 2.0},
    }
    c2 = {"bfp8": 10_000_000, "bfp4": 5_000_000, "cpu": 0}
    a2 = {"rep_attn": ("bfp8", "bfp4"), "c0_e0": ("bfp8", "cpu"), "c1_e0": ("bfp8", "cpu")}
    sol2 = plan_per_chip_tiers(units2, d2, lambda u, w: c2[w], a2, per_chip_budget_bytes={0: 20_000_000, 1: 10_000_000})
    assert sol2["rep_attn"] == "bfp8" and sol2["c0_e0"] == "bfp8" and sol2["c1_e0"] == "cpu", sol2

    # Read probability formula 1 - (1 - f_e)^n
    p1 = expert_read_prob(share=0.01, topk=8, n_users=1)
    p8 = expert_read_prob(share=0.01, topk=8, n_users=8)
    assert abs(p1 - 0.08) < 1e-9
    assert abs(p8 - (1.0 - 0.92**8)) < 1e-9

    # Routing census stop rule
    prev = [100 - i for i in range(100)]
    cur_ok = [105 - i for i in range(100)]
    cur_ok[-4:] = [5, 4, 3, 2]  # 4% < 5% tail
    st_ok = check_routing_census_stop(prev, cur_ok)
    assert st_ok.stop and st_ok.tail_frac <= 0.05 and st_ok.spearman >= 0.99, st_ok

    cur_bad = list(cur_ok)
    cur_bad[-10:] = [1] * 10  # 10% > 5% tail
    st_bad = check_routing_census_stop(prev, cur_bad)
    assert not st_bad.stop, st_bad
    print("  [PASS] MCKP planner, per-chip tiers, read probability, routing census stop rule")


def test_paired_eval_stats() -> None:
    base = [
        DocEvalRow(f"doc_{i}", "code" if i < 5 else "chat", 100, 0.20 + 0.01 * i, 0.90, 40, 1)
        for i in range(10)
    ]
    cand = [
        DocEvalRow(f"doc_{i}", "code" if i < 5 else "chat", 100, 0.25 + 0.01 * i, 0.88, 40, 3)
        for i in range(10)
    ]
    rep = compare_paired_reports(base, cand, n_boot=1000, seed=42)
    assert rep["doc_set_hash"] == compute_doc_set_hash([r.doc_id for r in base])
    assert abs(rep["pooled_kl_delta"] - 0.05) < 1e-6
    assert rep["macro_kl_ci95"][0] > 0.04 and rep["macro_kl_ci95"][1] < 0.06
    assert rep["wilcoxon_kl"]["p_two_sided"] < 0.01
    assert rep["high_conf_flips"] == 30 and rep["high_conf_positions"] == 400
    assert set(rep["per_domain"].keys()) == {"chat", "code"}

    # Mismatched doc-set hash must raise ValueError
    raised = False
    try:
        compare_paired_reports(base, cand[:-1] + [DocEvalRow("wrong_doc", "chat", 100, 0.2, 0.9, 40, 0)])
    except ValueError:
        raised = True
    assert raised, "compare_paired_reports failed to reject mismatched doc set"
    print("  [PASS] paired eval stats (doc hash guard, bootstrap CI, Wilcoxon, per-domain, HC flips)")


def main() -> int:
    test_mckp_and_tiers()
    test_paired_eval_stats()
    print("ALL PLANNER & PAIRED EVAL STATS TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
