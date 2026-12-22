# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Reusable solo speculative-decode dispatcher (host lookup -> on-device MTP -> plain M=1)."""
from __future__ import annotations

import math
from typing import Any, List, Tuple

from ttmx.blocks import spec_sample as _sampling
from ttmx.core.interfaces import SamplingConfig
from ttmx.core.lookup_drafter import (
    DraftDecision,
    DraftDepthPolicy,
    DraftStats,
    SuffixLookupDrafter,
)


def execute_spec_decode_step(
    runner: Any,
    drafter: SuffixLookupDrafter,
    policy: DraftDepthPolicy,
    stats: DraftStats,
    *,
    cur_tok: int,
    cur_pos: int,
    max_seq_len: int,
    sampling: SamplingConfig,
    mode: str = "spec",
    cur_mtp_k: int = 1,
    adaptive_k: bool = True,
    ema_acc: float = 0.72,
    mtp_h_primed: bool = False,
    eos_id: int = 2,
) -> Tuple[Tuple[int, ...], int, int, int, float, bool, str]:
    """Execute one solo decode cycle using DraftDepthPolicy (lookup -> MTP -> plain) + exact verify.

    Hardware-agnostic: duck-types `runner` so both real `NemoChonkSpecRunner` and CPU mock
    runners execute the exact same verification, rollback, and drafter-feed logic.

    Returns:
      (emitted_tokens, drafted_count, accepted_count, next_mtp_k, next_ema_acc, mtp_h_primed, source)
    """
    sampled = sampling.temperature > 0.0
    remaining_budget = max(1, int(max_seq_len) - int(cur_pos))

    if mode == "plain":
        dec = DraftDecision(source="none", mtp_k=0)
    else:
        dec = policy.decide(
            drafter,
            cur_pos=cur_pos,
            remaining_budget=remaining_budget,
            spec_k=sampling.spec_k,
            cur_mtp_k=cur_mtp_k,
            supported_verify_k=(1, 3),
        )

    if dec.source == "none":
        use_fast_minp_m1 = (
            sampled
            and (sampling.min_p > 0.0)
            and (sampling.temperature > 0.0)
            and (sampling.temperature * (-math.log(sampling.min_p)) <= runner._minp_margin)
        )
        if use_fast_minp_m1:
            nxt, m1_pay = runner.step_m1(cur_tok, cur_pos, return_minp=True)
            if m1_pay[0] == "sparse":
                c_ids, c_vals = m1_pay[1]
                ids_t, p_t = _sampling.filter_sparse_to_probs(
                    c_ids, c_vals, temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p
                )
                nxt = _sampling.sample_position_keyed_sparse(ids_t, p_t, seed=sampling.seed, abs_pos=cur_pos)
            else:
                p = _sampling.filter_logits_to_probs(
                    m1_pay[1], temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p
                )
                nxt = _sampling.sample_position_keyed(p, seed=sampling.seed, abs_pos=cur_pos)
        else:
            nxt, lg = runner.step_m1(cur_tok, cur_pos, return_logits=sampled)
            if sampled:
                p = _sampling.filter_logits_to_probs(
                    lg, temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p
                )
                nxt = _sampling.sample_position_keyed(p, seed=sampling.seed, abs_pos=cur_pos)
        drafter.feed([nxt])
        stats.plain_cycles += 1
        return (int(nxt),), 0, 0, cur_mtp_k, ema_acc, mtp_h_primed, "none"

    if dec.source == "lookup":
        drafts = list(dec.draft_tokens)
        cur_K = len(drafts)
        M = 2 if cur_K == 1 else 4
    else:
        if not mtp_h_primed:
            runner._set_mtp_h_from_m1()
            mtp_h_primed = True
        cur_K = dec.mtp_k
        M = 2 if cur_K == 1 else 4
        drafts = []
        d_in = cur_tok
        for d_i in range(cur_K):
            d_tok = runner.step_mtp(d_in, cur_pos - 1 + d_i)
            drafts.append(d_tok)
            if d_i + 1 < cur_K:
                runner._chain_mtp_h()
                d_in = d_tok

    v_in = [cur_tok] + drafts
    while len(v_in) < M:
        v_in.append(eos_id)

    use_fast_minp = (
        sampled
        and (sampling.min_p > 0.0)
        and (sampling.temperature > 0.0)
        and (sampling.temperature * (-math.log(sampling.min_p)) <= runner._minp_margin)
    )
    if use_fast_minp:
        top1s, v_payload = runner.step_verify_M(v_in, cur_pos, M, return_minp=True)
    else:
        top1s, v_logits = runner.step_verify_M(v_in, cur_pos, M, return_logits=sampled)

    if not sampled:
        n_acc = 0
        for d_i in range(cur_K):
            if top1s[d_i] == drafts[d_i]:
                n_acc += 1
            else:
                break
        committed = drafts[:n_acc] + [top1s[n_acc]]
    elif use_fast_minp and v_payload[0] == "sparse":
        committed, n_acc = _sampling.verify_draft_position_keyed_sparse(
            drafts, v_payload[1][: cur_K + 1], seed=sampling.seed, start_pos=cur_pos,
            temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p,
        )
    else:
        lg_dense = v_payload[1] if use_fast_minp else v_logits
        committed, n_acc = _sampling.verify_draft_position_keyed(
            drafts, lg_dense[: cur_K + 1], seed=sampling.seed, start_pos=cur_pos,
            temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p,
        )

    if dec.source == "lookup":
        stats.lookup_cycles += 1
        stats.lookup_drafted += cur_K
        stats.lookup_accepted += n_acc
    else:
        stats.mtp_cycles += 1
        stats.mtp_drafted += cur_K
        stats.mtp_accepted += n_acc
        if adaptive_k and policy.adaptive_mtp:
            ema_acc = 0.75 * ema_acc + 0.25 * (n_acc / float(cur_K))
            if cur_mtp_k == 3 and ema_acc < 0.58:
                cur_mtp_k = 1
            elif cur_mtp_k == 1 and ema_acc >= 0.68:
                cur_mtp_k = 3

    if n_acc < M - 1:
        runner.rollback_gdp(n_acc)

    runner._mtp_mask_pt[0, 0, 0, cur_pos + n_acc :] = -1e9
    runner._set_mtp_h_from_verify(M, n_acc)
    mtp_h_primed = True

    drafter.feed(committed)
    return tuple(int(t) for t in committed), cur_K, n_acc, cur_mtp_k, ema_acc, mtp_h_primed, dec.source
