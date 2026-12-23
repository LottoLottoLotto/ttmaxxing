# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Reusable solo speculative-decode dispatcher (host lookup -> on-device MTP -> plain M=1)."""
from __future__ import annotations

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
    want = None
    if sampled:
        enough = _sampling.candidates_suffice(sampling.temperature, sampling.top_p, sampling.min_p, runner._minp_margin)
        want = "sparse" if enough else "dense"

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
        nxt, read = runner.step_m1(cur_tok, cur_pos, row_logits=want)
        if sampled:
            nxt = _sampling.draw_token(read(0), sampling, abs_pos=cur_pos)
        drafter.feed([nxt])
        stats.plain_cycles += 1
        stats.plain_time_s += time.perf_counter() - t_cyc0
        # Plain M=1 step advances h_norm_m1 without syncing mtp_h_buf -> must return mtp_h_primed=False!
        return (int(nxt),), 0, 0, cur_mtp_k, ema_acc, False, "none"

    if dec.source == "lookup":
        drafts = list(dec.draft_tokens)
        cur_K = len(drafts)
        M = 4
    else:
        if not mtp_h_primed:
            runner._set_mtp_h_from_m1()
            mtp_h_primed = True
        cur_K = dec.mtp_k
        M = 2 if cur_K == 1 else 4
        drafts = []
        d_in = cur_tok
        for d_i in range(cur_K):
            d_tok = runner.step_mtp(d_in, cur_pos - 1 + d_i, sampling)
            drafts.append(d_tok)
            if d_i + 1 < cur_K:
                runner._chain_mtp_h()
                d_in = d_tok

    v_in = [cur_tok] + drafts
    while len(v_in) < M:
        v_in.append(eos_id)

    top1s, read = runner.step_verify_M(v_in, cur_pos, M, row_logits=want)
    committed = []
    for row in range(cur_K + 1):  # up to the first draft that is not the target's own token, or one token past the last
        committed.append(
            _sampling.draw_token(read(row), sampling, abs_pos=cur_pos + row) if sampled else int(top1s[row]))
        if row == cur_K or committed[row] != drafts[row]:
            break
    n_acc = len(committed) - 1

    if n_acc < M - 1:
        runner.rollback_gdp(n_acc)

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
