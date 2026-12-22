# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Reusable solo speculative-decode dispatcher (host lookup -> on-device MTP -> plain M=1)."""
from __future__ import annotations

import math
import time
from typing import Any, List, Optional, Sequence, Tuple

from ttmx.blocks import spec_sample as _sampling
from ttmx.core.interfaces import SamplingConfig
from ttmx.core.lookup_drafter import (
    DraftDecision,
    DraftDepthPolicy,
    DraftStats,
    SuffixLookupDrafter,
)


def feed_prompt_to_drafter(
    drafter: SuffixLookupDrafter,
    *,
    token_ids: Sequence[int],
    start_pos: int,
    is_final: bool,
    full_prompt_ids: Optional[Sequence[int]] = None,
    first_emitted: Optional[int] = None,
) -> None:
    """Ensure `drafter` receives the FULL prompt even when prefill arrives in chunks or with a cached prefix."""
    if full_prompt_ids is not None:
        if is_final:
            drafter.reset()
            drafter.feed(full_prompt_ids)
            if first_emitted is not None:
                drafter.feed([int(first_emitted)])
        return
    if int(start_pos) == 0:
        drafter.reset()
    drafter.feed(token_ids)
    if is_final and first_emitted is not None:
        drafter.feed([int(first_emitted)])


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
    fill_mtp_holes: bool = False,
    supported_verify_k: Sequence[int] = (1, 3),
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
            supported_verify_k=supported_verify_k,
        )

    t_cyc0 = time.perf_counter()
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
        stats.plain_time_s += time.perf_counter() - t_cyc0
        # Plain M=1 step advances h_norm_m1 without syncing mtp_h_buf -> must return mtp_h_primed=False!
        return (int(nxt),), 0, 0, cur_mtp_k, ema_acc, False, "none"

    if dec.source == "lookup":
        drafts = list(dec.draft_tokens)
        cur_K = len(drafts)
        M = 2 if (cur_K == 1 and 1 in supported_verify_k) else 4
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

    if n_acc < M - 1:
        runner.rollback_gdp(n_acc)

    # Optional MTP KV-cache hole filling (~0.25 ms/hole via existing set_mtp_h_v{M}_{row} + mtp_kv_only)
    if fill_mtp_holes and hasattr(runner, "step_mtp_kv_only"):
        if dec.source == "lookup":
            if not mtp_h_primed:
                runner._set_mtp_h_from_m1()
            if cur_pos >= 1:
                runner.step_mtp_kv_only(cur_tok, cur_pos - 1)
            for r_i in range(n_acc):
                runner._set_mtp_h_from_verify(M, r_i)
                runner.step_mtp_kv_only(committed[r_i], cur_pos + r_i)
        elif dec.source == "mtp" and n_acc >= cur_K and cur_K > 0:
            # step_mtp wrote cur_pos-1 .. cur_pos-1+cur_K-1; when all cur_K drafts accepted,
            # position cur_pos+cur_K-1 (hidden state from verify row cur_K-1) was skipped.
            r_hole = cur_K - 1
            runner._set_mtp_h_from_verify(M, r_hole)
            runner.step_mtp_kv_only(committed[r_hole], cur_pos + r_hole)

    runner._mtp_mask_pt[0, 0, 0, cur_pos + n_acc :] = -1e9
    runner._set_mtp_h_from_verify(M, n_acc)
    mtp_h_primed = True

    cyc_elapsed = time.perf_counter() - t_cyc0
    if dec.source == "lookup":
        stats.record_lookup(dec.matched_ngram, cur_K, n_acc, elapsed_s=cyc_elapsed)
    else:
        stats.mtp_cycles += 1
        stats.mtp_drafted += cur_K
        stats.mtp_accepted += n_acc
        stats.mtp_time_s += cyc_elapsed
        if adaptive_k and policy.adaptive_mtp:
            ema_acc = 0.75 * ema_acc + 0.25 * (n_acc / float(cur_K))
            if cur_mtp_k == 3 and ema_acc < 0.58:
                cur_mtp_k = 1
            elif cur_mtp_k == 1 and ema_acc >= 0.68:
                cur_mtp_k = 3

    drafter.feed(committed)
    return tuple(int(t) for t in committed), cur_K, n_acc, cur_mtp_k, ema_acc, mtp_h_primed, dec.source
