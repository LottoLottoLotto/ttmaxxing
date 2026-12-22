# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU unit, integration, and mutation tests for N5 SuffixLookupDrafter + DraftDepthPolicy."""
from __future__ import annotations

import hashlib
import struct
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.blocks.spec_dispatch import execute_spec_decode_step, feed_prompt_to_drafter
from ttmx.core.interfaces import SamplingConfig
from ttmx.core.lookup_drafter import (
    DraftDepthPolicy,
    DraftStats,
    SuffixLookupDrafter,
)


class _MockSpecRunner:
    """Stateful hash-of-history mock runner exercising execute_spec_decode_step end-to-end.

    Maintains a mutable recurrent state `history` so any missing rollback immediately
    corrupts subsequent logits (just like real GDP state on cards).
    """

    def __init__(self, vocab_size: int = 128, scripted_tail: List[int] | None = None) -> None:
        self.vocab_size = vocab_size
        self.scripted_tail = list(scripted_tail or [])
        self.history: List[int] = []
        self._snaps: List[List[int]] = []
        self._mtp_mask_pt = torch.zeros((1, 1, 1, 65536), dtype=torch.float32)
        self._minp_margin = 99.0  # force dense logits path unless sparse tested
        self.m1_calls = 0
        self.mtp_calls = 0
        self.verify_calls = 0
        self.rollback_calls = 0
        self.mtp_h_set_calls = 0
        self.mtp_h_from_m1_calls = 0
        self.mtp_kv_only_calls: List[Tuple[int, int]] = []

    def reset(self, prompt: List[int]) -> None:
        self.history = list(prompt)
        self._snaps = []
        self.m1_calls = 0
        self.mtp_calls = 0
        self.verify_calls = 0
        self.rollback_calls = 0
        self.mtp_h_set_calls = 0
        self.mtp_h_from_m1_calls = 0
        self.mtp_kv_only_calls = []

    def _logits_for_state(self, hist: List[int]) -> torch.Tensor:
        # Deterministic logits from full state history; if scripted_tail has an entry for
        # this step index, make that token the clear argmax (with realistic non-zero tail
        # probabilities so sampled decoding also exercises stochastic acceptance/rejection).
        h = hashlib.blake2b(struct.pack(f"<{len(hist)}I", *[x & 0xFFFFFFFF for x in hist]), digest_size=32).digest()
        seed_u64 = int.from_bytes(h[:8], "little")
        g = torch.Generator().manual_seed(seed_u64 & 0x7FFFFFFFFFFFFFFF)
        lg = torch.randn((self.vocab_size,), generator=g, dtype=torch.float32) * 0.8
        pos = len(hist)
        if pos < len(self.scripted_tail):
            tgt = self.scripted_tail[pos] % self.vocab_size
            lg[tgt] += 6.0
        return lg

    def step_m1(self, tok: int, pos: int, return_logits: bool = False, return_minp: bool = False):
        self.m1_calls += 1
        self.history.append(int(tok))
        lg = self._logits_for_state(self.history)
        nxt = int(lg.argmax().item())
        if return_minp:
            return nxt, ("dense", lg)
        return nxt, (lg if return_logits else None)

    def step_mtp(self, tok: int, pos: int) -> int:
        self.mtp_calls += 1
        # Imperfect drafter: agrees ~50% with oracle
        return (int(tok) + 1) % self.vocab_size

    def step_verify_M(
        self, v_in: List[int], pos: int, M: int, return_logits: bool = False, return_minp: bool = False
    ):
        self.verify_calls += 1
        self._snaps = []
        top1s: List[int] = []
        lgs: List[torch.Tensor] = []
        for r in range(M):
            self.history.append(int(v_in[r]))
            self._snaps.append(list(self.history))
            lg = self._logits_for_state(self.history)
            top1s.append(int(lg.argmax().item()))
            lgs.append(lg)
        lg_stack = torch.stack(lgs, dim=0)
        if return_minp:
            return top1s, ("dense", lg_stack)
        return top1s, (lg_stack if return_logits else None)

    def rollback_gdp(self, r: int) -> None:
        self.rollback_calls += 1
        self.history = list(self._snaps[r])

    def _set_mtp_h_from_m1(self) -> None:
        self.mtp_h_set_calls += 1
        self.mtp_h_from_m1_calls += 1

    def _set_mtp_h_from_verify(self, M: int, r: int) -> None:
        self.mtp_h_set_calls += 1

    def step_mtp_kv_only(self, tok: int, mtp_pos: int) -> None:
        self.mtp_kv_only_calls.append((int(tok), int(mtp_pos)))

    def _chain_mtp_h(self) -> None:
        pass


def test_suffix_lookup_basic_and_recency() -> None:
    d = SuffixLookupDrafter(min_ngram=2, max_ngram=5)
    d.feed([1, 2, 10, 20, 30, 40, 50, 9, 10, 20, 99, 88, 77, 10, 20])
    toks, mlen = d.draft(max_k=3)
    assert mlen == 2 and toks == [99, 88, 77], f"Expected recency [99,88,77], got {(toks, mlen)}"

    d.feed([30, 40])
    toks2, mlen2 = d.draft(max_k=3)
    assert mlen2 == 4 and toks2 == [50, 9, 10], f"Expected longest match 4 [50,9,10], got {(toks2, mlen2)}"

    d.feed([777, 888, 999])
    assert d.draft(max_k=3) == ([], 0)

    # Rolling ring-buffer window: evicts expired keys in O(1), keeps recent matches working
    d_small = SuffixLookupDrafter(min_ngram=2, max_ngram=4, max_window=16)
    d_small.feed([100, 101, 102, 103, 104, 105])  # early tokens that will roll out
    d_small.feed(list(range(200, 220)))  # 20 more tokens -> early 100..105 evicted
    assert d_small.length == 16
    d_small.feed([100, 101])
    assert d_small.draft(max_k=3) == ([], 0), "Expired n-gram should be evicted!"
    d_small.feed([215, 216])
    toks_r, mlen_r = d_small.draft(max_k=3)
    assert mlen_r == 2 and toks_r == [217, 218, 219], f"Recent rolling match failed: {(toks_r, mlen_r)}"


def test_rolling_window_250k_prompt_and_zero_rebuild_stall() -> None:
    """Measure 250K prompt feed latency (without tracemalloc overhead) + peak memory + 20K wrap stall."""
    import tracemalloc

    big_prompt = [(i * 2654435761) & 0xFFFF for i in range(250_000)]
    # 1. Measure wall-clock feed latency cleanly (no tracemalloc slowdown)
    d = SuffixLookupDrafter(min_ngram=2, max_ngram=5, max_window=8192)
    t0 = time.perf_counter()
    d.feed(big_prompt)
    feed_250k_ms = (time.perf_counter() - t0) * 1000.0
    assert d.length == 8192

    # 2. Measure peak Python memory separately via tracemalloc
    tracemalloc.start()
    d_mem = SuffixLookupDrafter(min_ngram=2, max_ngram=5, max_window=8192)
    d_mem.feed(big_prompt)
    _cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert feed_250k_ms < 50.0, f"250K prompt feed too slow: {feed_250k_ms:.2f} ms (must be < 50 ms)"
    assert peak_bytes < 16 * 1024 * 1024, f"250K prompt memory too high: {peak_bytes / (1024**2):.2f} MiB"

    # Stream 20,000 more tokens past max_window (2.4x wrap-around) -> zero rebuild stall!
    step_us: List[float] = []
    for i in range(20_000):
        ts = time.perf_counter()
        d.feed([30000 + (i % 5000)])
        d.draft(3)
        step_us.append((time.perf_counter() - ts) * 1e6)
    step_us.sort()
    mean_us = sum(step_us) / len(step_us)
    p999_us = step_us[int(0.999 * len(step_us))]
    max_step_ms = step_us[-1] / 1000.0
    total_entries = sum(len(tbl) for tbl in d._index.values())
    assert total_entries <= 4 * 8192, f"Unbounded dict growth: {total_entries} entries"
    assert p999_us < 100.0, f"Streaming wrap-around p99.9 too high: {p999_us:.2f} us"
    assert max_step_ms < 20.0, f"Streaming wrap-around stall detected: max_step={max_step_ms:.3f} ms"
    print(
        f"  [PASS] Rolling window (W=8192): 250K prompt feed={feed_250k_ms:.2f} ms, "
        f"peak_mem={peak_bytes / (1024**2):.2f} MiB, 20K wrap mean={mean_us:.2f} us / "
        f"p99.9={p999_us:.2f} us / max={max_step_ms:.3f} ms, entries={total_entries}"
    )


def test_draft_depth_policy_and_crossover() -> None:
    pol = DraftDepthPolicy(
        default_mtp_k=1,
        max_lookup_k=3,
        min_lookup_match=4,
        min_lookup_match_long=4,
        mtp_k1_cap_pos=16384,
        mtp_disable_pos=32768,
        enable_lookup=True,
        adaptive_mtp=True,
    )
    d = SuffixLookupDrafter(min_ngram=4, max_ngram=5)
    d.feed([10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30])

    # 3-gram match MUST NOT fire lookup (min_lookup_match=4 everywhere) -> falls back to MTP
    dec_3 = pol.decide(d, cur_pos=100, remaining_budget=50, spec_k=-1, cur_mtp_k=1, supported_verify_k=(1, 3))
    assert dec_3.source == "mtp" and dec_3.mtp_k == 1, f"3-gram must not trigger lookup: {dec_3}"

    # 4-gram match -> fires lookup K=3 (M=4)
    d.feed([40])
    dec = pol.decide(d, cur_pos=100, remaining_budget=50, spec_k=-1, cur_mtp_k=3, supported_verify_k=(1, 3))
    assert dec.source == "lookup" and dec.draft_tokens == (50, 60, 70) and dec.mtp_k == 0 and dec.matched_ngram == 4

    # Lookup miss at short context -> falls back to MTP
    d.feed([901, 902, 903, 904])
    dec2 = pol.decide(d, cur_pos=100, remaining_budget=50, spec_k=-1, cur_mtp_k=3, supported_verify_k=(1, 3))
    assert dec2.source == "mtp" and dec2.mtp_k == 3

    # 16K..32K caps adaptive MTP to K=1
    dec_mid = pol.decide(d, cur_pos=20000, remaining_budget=50, spec_k=-1, cur_mtp_k=3, supported_verify_k=(1, 3))
    assert dec_mid.source == "mtp" and dec_mid.mtp_k == 1

    # >=32K disables MTP on miss
    dec3 = pol.decide(d, cur_pos=35000, remaining_budget=50, spec_k=-1, cur_mtp_k=3, supported_verify_k=(1, 3))
    assert dec3.source == "none" and dec3.mtp_k == 0

    # >=32K requires min_lookup_match_long=4
    d.feed([10, 20, 30])
    dec_l3 = pol.decide(d, cur_pos=35000, remaining_budget=50, spec_k=-1, cur_mtp_k=1, supported_verify_k=(1, 3))
    assert dec_l3.source == "none", f"3-gram should not fire >=32K, got {dec_l3}"
    d.feed([40])
    dec_l4 = pol.decide(d, cur_pos=35000, remaining_budget=50, spec_k=-1, cur_mtp_k=1, supported_verify_k=(1, 3))
    assert dec_l4.source == "lookup" and dec_l4.draft_tokens == (901, 902, 903) and dec_l4.matched_ngram == 4

    # Explicit spec_k=0 disables everything even on lookup hit
    dec4 = pol.decide(d, cur_pos=100, remaining_budget=50, spec_k=0, supported_verify_k=(1, 3))
    assert dec4.source == "none" and dec4.mtp_k == 0

    # Explicit spec_k=3 uses MTP K=3
    dec5 = pol.decide(d, cur_pos=100, remaining_budget=50, spec_k=3, supported_verify_k=(1, 3))
    assert dec5.source == "mtp" and dec5.mtp_k == 3

    # M=2-only lookup is removed: supported_verify_k=(1,) without lazy M=4 falls back to MTP K=1
    dec_no_m4 = pol.decide(d, cur_pos=100, remaining_budget=50, spec_k=-1, cur_mtp_k=1, supported_verify_k=(1,), allow_lazy_m4=False)
    assert dec_no_m4.source == "mtp" and dec_no_m4.mtp_k == 1
    # With allow_lazy_m4=True, triggers lookup K=3 so caller lazily recaptures M=4 once
    dec_lazy = pol.decide(d, cur_pos=100, remaining_budget=50, spec_k=-1, cur_mtp_k=1, supported_verify_k=(1,), allow_lazy_m4=True)
    assert dec_lazy.source == "lookup" and len(dec_lazy.draft_tokens) == 3


def _run_mock_generation(
    prompt: List[int],
    first_tok: int,
    n_gen: int,
    sampling: SamplingConfig,
    policy: DraftDepthPolicy,
    scripted_tail: List[int],
    mode: str = "spec",
    max_seq_len: int = 4096,
    start_pos_offset: int = 0,
) -> Tuple[List[int], List[int], DraftStats, _MockSpecRunner]:
    runner = _MockSpecRunner(vocab_size=128, scripted_tail=scripted_tail)
    runner.reset(prompt)
    drafter = SuffixLookupDrafter(min_ngram=2, max_ngram=5)
    drafter.feed(prompt)
    drafter.feed([first_tok])
    stats = DraftStats()

    out = [first_tok]
    cur_tok = first_tok
    cur_pos = len(prompt) + start_pos_offset
    cur_k = policy.default_mtp_k if sampling.spec_k < 0 else sampling.spec_k
    ema_acc = 0.72
    primed = False

    while len(out) < n_gen:
        emitted, _d, _a, cur_k, ema_acc, primed, _src = execute_spec_decode_step(
            runner,
            drafter,
            policy,
            stats,
            cur_tok=cur_tok,
            cur_pos=cur_pos,
            max_seq_len=max_seq_len,
            sampling=sampling,
            mode=mode,
            cur_mtp_k=cur_k,
            adaptive_k=(sampling.spec_k < 0),
            ema_acc=ema_acc,
            mtp_h_primed=primed,
        )
        for t in emitted:
            if len(out) < n_gen:
                out.append(t)
        cur_tok = emitted[-1]
        cur_pos += len(emitted)
    return out, runner.history[: len(prompt) + n_gen - 1], stats, runner


def test_execute_spec_decode_step_greedy_and_sampled_bit_exact() -> None:
    """Exercise production execute_spec_decode_step vs plain M=1 across greedy + 3 sampled seeds."""
    # Code-edit style prompt where target copies large spans verbatim + novel spans
    prompt = [10 + (i % 19) for i in range(96)]
    scripted = prompt + [0] + prompt[16:80] + [(70 + i) % 128 for i in range(32)] + prompt[32:96]
    first_tok = prompt[16]
    n_gen = 128
    pol = DraftDepthPolicy(default_mtp_k=1, max_lookup_k=3, min_lookup_match=4, min_lookup_match_long=4, enable_lookup=True)

    # 1. Greedy: auto (lookup+MTP), fixed K=1, fixed K=3 MUST all equal plain bit-for-bit
    plain_g, plain_hist, st_plain, r_plain = _run_mock_generation(
        prompt, first_tok, n_gen, SamplingConfig(temperature=0.0, spec_k=0), pol, scripted, mode="plain"
    )
    assert st_plain.plain_cycles == n_gen - 1 and r_plain.mtp_calls == 0

    t0 = time.perf_counter()
    auto_g, auto_hist, st_auto, r_auto = _run_mock_generation(
        prompt, first_tok, n_gen, SamplingConfig(temperature=0.0, spec_k=-1), pol, scripted, mode="spec"
    )
    dt_us = (time.perf_counter() - t0) * 1e6 / n_gen
    assert auto_g == plain_g, "Auto lookup+MTP greedy diverged from plain!"
    assert auto_hist == plain_hist, "Recurrent state history diverged from plain!"
    assert st_auto.lookup_cycles >= 15 and st_auto.lookup_accepted >= 35, f"Expected high lookup hits, got {st_auto.as_dict()}"
    assert st_auto.mtp_cycles > 0, f"Expected MTP fallback on novel span, got {st_auto.as_dict()}"
    # Lookup cycles must NOT call step_mtp!
    assert r_auto.mtp_calls == st_auto.mtp_drafted, (
        f"step_mtp called {r_auto.mtp_calls} times != mtp_drafted {st_auto.mtp_drafted} (lookup should use 0 MTP calls!)"
    )

    # Explicit spec_k=0 must run plain with 0 lookup/MTP cycles
    k0_g, _, st_k0, r_k0 = _run_mock_generation(
        prompt, first_tok, n_gen, SamplingConfig(temperature=0.0, spec_k=0), pol, scripted, mode="spec"
    )
    assert k0_g == plain_g and st_k0.lookup_cycles == 0 and st_k0.mtp_cycles == 0 and r_k0.verify_calls == 0

    # Explicit spec_k=1 and spec_k=3 must equal plain
    for sk in (1, 3):
        sk_g, sk_hist, st_sk, _ = _run_mock_generation(
            prompt, first_tok, n_gen, SamplingConfig(temperature=0.0, spec_k=sk), pol, scripted, mode="spec"
        )
        assert sk_g == plain_g and sk_hist == plain_hist, f"spec_k={sk} diverged from plain!"
        assert st_sk.lookup_cycles == 0 and st_sk.mtp_cycles > 0

    # 2. Position-keyed sampled decoding (3 seeds): auto (lookup+MTP) MUST equal plain bit-for-bit!
    for seed in (101, 2026, 999991):
        sc_p = SamplingConfig(temperature=1.0, top_p=0.95, min_p=0.005, seed=seed, spec_k=0)
        sc_a = SamplingConfig(temperature=1.0, top_p=0.95, min_p=0.005, seed=seed, spec_k=-1)
        out_p, hist_p, _, _ = _run_mock_generation(prompt, first_tok, n_gen, sc_p, pol, scripted, mode="plain")
        out_a, hist_a, st_sa, _ = _run_mock_generation(prompt, first_tok, n_gen, sc_a, pol, scripted, mode="spec")
        assert out_a == out_p, f"Sampled seed={seed} auto lookup+MTP diverged from plain!"
        assert hist_a == hist_p, f"Sampled seed={seed} recurrent state diverged from plain!"
        assert st_sa.lookup_cycles > 0, f"Expected lookup cycles in sampled mode for seed={seed}"

    print(
        f"  [PASS] execute_spec_decode_step exact (greedy + 3 sampled seeds): "
        f"lookup_cyc={st_auto.lookup_cycles}, lookup_acc={st_auto.lookup_accepted}/{st_auto.lookup_drafted}, "
        f"mtp_cyc={st_auto.mtp_cycles}, mtp_calls={r_auto.mtp_calls}, {dt_us:.1f} us/tok (mock incl. blake2b)"
    )


def test_mutations_caught() -> None:
    """Verify our tests fail when key N5 invariants are broken."""
    # Mutant 1: disable SuffixLookupDrafter.feed -> lookup_cycles drops to 0
    orig_feed = SuffixLookupDrafter.feed
    try:
        SuffixLookupDrafter.feed = lambda self, tokens: None  # type: ignore[method-assign]
        caught_m1 = False
        try:
            test_execute_spec_decode_step_greedy_and_sampled_bit_exact()
        except AssertionError:
            caught_m1 = True
        assert caught_m1, "Mutation M1 (no drafter.feed) was NOT caught!"
    finally:
        SuffixLookupDrafter.feed = orig_feed  # type: ignore[method-assign]

    # Mutant 2: disable rollback_gdp -> stateful history diverges from plain
    orig_rb = _MockSpecRunner.rollback_gdp
    try:
        _MockSpecRunner.rollback_gdp = lambda self, r: None  # type: ignore[method-assign]
        caught_m2 = False
        try:
            test_execute_spec_decode_step_greedy_and_sampled_bit_exact()
        except AssertionError:
            caught_m2 = True
        assert caught_m2, "Mutation M2 (no rollback_gdp) was NOT caught!"
    finally:
        _MockSpecRunner.rollback_gdp = orig_rb  # type: ignore[method-assign]

    # Mutant 3: ignore spec_k=0 in DraftDepthPolicy.decide
    orig_decide = DraftDepthPolicy.decide
    try:
        def _bad_decide(self, drafter, *, cur_pos, remaining_budget, spec_k=-1, cur_mtp_k=None, supported_verify_k=(1, 3), **kw):
            return orig_decide(
                self, drafter, cur_pos=cur_pos, remaining_budget=remaining_budget,
                spec_k=(-1 if spec_k == 0 else spec_k), cur_mtp_k=cur_mtp_k, supported_verify_k=supported_verify_k, **kw,
            )
        DraftDepthPolicy.decide = _bad_decide  # type: ignore[method-assign]
        caught_m3 = False
        try:
            test_execute_spec_decode_step_greedy_and_sampled_bit_exact()
        except AssertionError:
            caught_m3 = True
        assert caught_m3, "Mutation M3 (ignore spec_k=0) was NOT caught!"
    finally:
        DraftDepthPolicy.decide = orig_decide  # type: ignore[method-assign]

    print("  [PASS] All 3 N5 mutations caught (M1 no-feed, M2 no-rollback, M3 ignore-spec_k=0)")


def test_plain_step_clears_mtp_h_primed_and_re_primes() -> None:
    """Item 3: after a plain M=1 step, mtp_h_primed MUST return False so a later MTP draft re-primes from m1."""
    runner = _MockSpecRunner(vocab_size=128)
    runner.reset([1, 2, 3, 4])
    drafter = SuffixLookupDrafter()
    drafter.feed([1, 2, 3, 4])
    pol = DraftDepthPolicy(default_mtp_k=1, enable_lookup=False)
    stats = DraftStats()
    sc = SamplingConfig(temperature=0.0, spec_k=-1)

    # Start with mtp_h_primed=True (simulating previous verify step), run a PLAIN step
    emitted, _, _, _, _, primed_after_plain, src = execute_spec_decode_step(
        runner, drafter, pol, stats,
        cur_tok=5, cur_pos=4, max_seq_len=1024, sampling=sc,
        mode="plain", mtp_h_primed=True,
    )
    assert src == "none"
    assert primed_after_plain is False, "Plain step MUST return mtp_h_primed=False!"

    # Next MTP step MUST call _set_mtp_h_from_m1() because primed_after_plain is False
    m1_set_before = runner.mtp_h_from_m1_calls
    _, _, _, _, _, primed_after_mtp, src2 = execute_spec_decode_step(
        runner, drafter, pol, stats,
        cur_tok=emitted[-1], cur_pos=5, max_seq_len=1024, sampling=sc,
        mode="spec", mtp_h_primed=primed_after_plain,
    )
    assert src2 == "mtp" and primed_after_mtp is True
    assert runner.mtp_h_from_m1_calls == m1_set_before + 1, "MTP step after plain MUST re-prime from m1!"
    print("  [PASS] plain step clears mtp_h_primed=False and next MTP step re-primes from m1")


def test_chunked_and_cached_prefix_full_prompt_feed() -> None:
    """Item 4: drafter receives the FULL prompt on chunked prefill AND cached-prefix restore."""
    # Case A: prompt arrives in 3 chunks (no full_prompt_ids)
    d_chunk = SuffixLookupDrafter(min_ngram=2, max_ngram=5)
    c1 = [10, 20, 30, 40, 50]
    c2 = [60, 70, 80, 90]
    c3 = [10, 20]
    feed_prompt_to_drafter(d_chunk, token_ids=c1, start_pos=0, is_final=False)
    feed_prompt_to_drafter(d_chunk, token_ids=c2, start_pos=5, is_final=False)
    feed_prompt_to_drafter(d_chunk, token_ids=c3, start_pos=9, is_final=True, first_emitted=30)
    # Suffix [20, 30] matches chunk 1 -> predicts [40, 50, 60]
    toks_c, mlen_c = d_chunk.draft(3)
    assert mlen_c == 3 and toks_c == [40, 50, 60], f"Chunked feed missed earlier chunk: {(toks_c, mlen_c)}"

    # Case B: cached prefix (2048 tokens reused, only tiny suffix passed as token_ids, full_prompt_ids provided)
    d_cache = SuffixLookupDrafter(min_ngram=2, max_ngram=5)
    cached_prefix = [500 + (i % 400) for i in range(2048)]
    # Plant a unique 3-gram in the cached prefix
    cached_prefix[100:106] = [9001, 9002, 9003, 9004, 9005, 9006]
    suffix = [777, 9001, 9002]
    full_prompt = cached_prefix + suffix
    feed_prompt_to_drafter(
        d_cache, token_ids=suffix, start_pos=2048, is_final=True,
        full_prompt_ids=full_prompt, first_emitted=9003,
    )
    toks_p, mlen_p = d_cache.draft(3)
    assert mlen_p == 3 and toks_p == [9004, 9005, 9006], f"Cached-prefix feed missed prefix: {(toks_p, mlen_p)}"
    print("  [PASS] drafter receives full prompt across chunked prefill and cached-prefix restore")


def test_per_ngram_stats_and_lazy_m4_trigger() -> None:
    """Per-match-length stats (4,5) and on_first_hit lazy M=4 recapture callback."""
    runner = _MockSpecRunner(vocab_size=128)
    prompt = [1, 2, 10, 20, 30, 40, 50, 60, 70, 10, 20, 30, 40]
    runner.reset(prompt)
    drafter = SuffixLookupDrafter(min_ngram=4, max_ngram=5)
    drafter.feed(prompt)
    pol = DraftDepthPolicy(default_mtp_k=1, max_lookup_k=3, min_lookup_match=4, min_lookup_match_long=4, enable_lookup=True)
    stats = DraftStats()
    sc = SamplingConfig(temperature=0.0, spec_k=-1)

    recap_calls = [0]
    def _ensure_m4():
        recap_calls[0] += 1

    emitted, dr, acc, _, _, primed, src = execute_spec_decode_step(
        runner, drafter, pol, stats,
        cur_tok=40, cur_pos=len(prompt), max_seq_len=1024, sampling=sc,
        mode="spec", mtp_h_primed=True, supported_verify_k=(1,), ensure_m4_cb=_ensure_m4,
    )
    assert src == "lookup" and dr == 3 and recap_calls[0] == 1
    sd = stats.as_dict()
    assert "4" in sd["lookup_by_ngram"] and sd["lookup_by_ngram"]["4"]["cycles"] == 1
    print(f"  [PASS] per-ngram stats ({sd['lookup_by_ngram']}) & on_first_hit lazy M=4 trigger (calls={recap_calls[0]})")


def test_lookup_1tok_draft_uses_m4_when_only_m4_captured() -> None:
    """Regression: >= 32K verify_max_len disables verify traces (supported_verify_k=()) -> clean plain M=1 fallback."""
    runner = _MockSpecRunner(vocab_size=128)
    prompt = [1, 2, 10, 20, 30, 40, 50, 60, 10, 20, 30]
    runner.reset(prompt)
    drafter = SuffixLookupDrafter(min_ngram=2, max_ngram=5)
    drafter.feed(prompt)
    pol = DraftDepthPolicy(default_mtp_k=1, max_lookup_k=3, min_lookup_match=2, enable_lookup=True)
    stats = DraftStats()
    sc = SamplingConfig(temperature=0.0, spec_k=-1)

    def _forbid_verify(*a, **kw):
        raise AssertionError("step_verify_M must not be called when supported_verify_k=()")
    runner.step_verify_M = _forbid_verify

    emitted, dr, acc, _, _, primed, src = execute_spec_decode_step(
        runner, drafter, pol, stats,
        cur_tok=40, cur_pos=33000, max_seq_len=40960, sampling=sc,
        mode="spec", mtp_h_primed=False, supported_verify_k=(),
    )
    assert src == "none" and dr == 0 and len(emitted) == 1 and not primed
    print("  [PASS] >32K supported_verify_k=() cleanly falls back to plain M=1 even on lookup match")


if __name__ == "__main__":
    test_suffix_lookup_basic_and_recency()
    test_rolling_window_250k_prompt_and_zero_rebuild_stall()
    test_draft_depth_policy_and_crossover()
    test_execute_spec_decode_step_greedy_and_sampled_bit_exact()
    test_plain_step_clears_mtp_h_primed_and_re_primes()
    test_chunked_and_cached_prefix_full_prompt_feed()
    test_per_ngram_stats_and_lazy_m4_trigger()
    test_lookup_1tok_draft_uses_m4_when_only_m4_captured()
    test_mutations_caught()
    print("ALL N5 LOOKUP DRAFTER + DRAFT-DEPTH POLICY CPU TESTS PASSED")
