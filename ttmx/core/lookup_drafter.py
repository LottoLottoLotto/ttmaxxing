# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic host-side suffix n-gram lookup drafter and draft-depth policy (N5 / H1a).

Zero card time (< 2 us/step on CPU). Every proposed draft token is verified by the
exact on-device verify kernel, so correctness is strictly preserved (0.0 bit-identical
to plain decode for both greedy and position-keyed sampled decoding).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


class SuffixLookupDrafter:
    """Per-request streaming suffix n-gram index over prompt + generated tokens.

    Maintains the most recent occurrence position for every n-gram of length
    `min_ngram..max_ngram`. On `draft(max_k)`, probes longest n-gram first
    (`max_ngram` down to `min_ngram`) and returns up to `max_k` continuation tokens
    immediately following the most recent prior match.
    """

    def __init__(self, min_ngram: int = 2, max_ngram: int = 5, max_history: int = 65536) -> None:
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError(f"Invalid ngram bounds: min={min_ngram}, max={max_ngram}")
        self.min_ngram = int(min_ngram)
        self.max_ngram = int(max_ngram)
        self.max_history = int(max_history)
        self._tokens: List[int] = []
        # Map: n -> {ngram_tuple: start_index_of_continuation}
        self._index: Dict[int, Dict[Tuple[int, ...], int]] = {
            n: {} for n in range(self.min_ngram, self.max_ngram + 1)
        }

    @property
    def length(self) -> int:
        return len(self._tokens)

    def reset(self) -> None:
        self._tokens.clear()
        for tbl in self._index.values():
            tbl.clear()

    def feed(self, tokens: Sequence[int]) -> None:
        """Append new tokens and update the suffix n-gram tables incrementally.

        Note: the very last n-gram ending at `len(self._tokens) - 1` has no continuation
        yet, so we index n-grams ending at `i` when token `i + 1` arrives.
        """
        toks = self._tokens
        idx = self._index
        min_n = self.min_ngram
        max_n = self.max_ngram
        for t in tokens:
            cur_pos = len(toks)
            # Before appending t at cur_pos, every n-gram ending at cur_pos - 1 now has continuation at cur_pos!
            if cur_pos >= min_n:
                lim = min(max_n, cur_pos)
                for n in range(min_n, lim + 1):
                    key = tuple(toks[cur_pos - n : cur_pos])
                    idx[n][key] = cur_pos
            toks.append(int(t))
        if len(toks) > self.max_history:
            # Keep suffix window bounded for very long contexts; rebuild index on trimmed tail
            keep = self.max_history // 2
            tail = toks[-keep:]
            self.reset()
            self.feed(tail)

    def draft(self, max_k: int) -> Tuple[List[int], int]:
        """Return `(draft_tokens, matched_ngram_len)` up to `max_k` tokens.

        Returns `([], 0)` on miss.
        """
        if max_k <= 0 or len(self._tokens) < self.min_ngram:
            return [], 0
        toks = self._tokens
        n_tok = len(toks)
        lim = min(self.max_ngram, n_tok)
        for n in range(lim, self.min_ngram - 1, -1):
            key = tuple(toks[n_tok - n : n_tok])
            cont_pos = self._index[n].get(key)
            if cont_pos is None or cont_pos >= n_tok:
                continue
            avail = min(max_k, n_tok - cont_pos)
            if avail > 0:
                return toks[cont_pos : cont_pos + avail], n
        return [], 0


@dataclass(frozen=True)
class DraftDecision:
    """Per-cycle draft decision combining host lookup and on-device MTP."""

    source: str  # "lookup", "mtp", or "none"
    draft_tokens: Tuple[int, ...] = ()
    mtp_k: int = 0
    matched_ngram: int = 0


@dataclass
class DraftStats:
    """Per-request or aggregate draft source telemetry."""

    lookup_cycles: int = 0
    lookup_drafted: int = 0
    lookup_accepted: int = 0
    mtp_cycles: int = 0
    mtp_drafted: int = 0
    mtp_accepted: int = 0
    plain_cycles: int = 0

    def as_dict(self) -> Dict[str, int | float]:
        tot_cyc = self.lookup_cycles + self.mtp_cycles + self.plain_cycles
        return {
            "lookup_cycles": self.lookup_cycles,
            "lookup_drafted": self.lookup_drafted,
            "lookup_accepted": self.lookup_accepted,
            "lookup_accept_rate": (self.lookup_accepted / self.lookup_drafted) if self.lookup_drafted else 0.0,
            "lookup_cycle_share": (self.lookup_cycles / tot_cyc) if tot_cyc else 0.0,
            "mtp_cycles": self.mtp_cycles,
            "mtp_drafted": self.mtp_drafted,
            "mtp_accepted": self.mtp_accepted,
            "mtp_accept_rate": (self.mtp_accepted / self.mtp_drafted) if self.mtp_drafted else 0.0,
            "plain_cycles": self.plain_cycles,
        }


class DraftDepthPolicy:
    """Draft-depth policy combining zero-card-time SuffixLookupDrafter with on-device MTP.

    Measured defaults on 4x Blackhole (NemoChonk):
      - When lookup matches (`match_len >= min_lookup_match`), use lookup tokens (0 ms draft cost).
      - Otherwise fall back to on-device MTP (`default_mtp_k=1` beats adaptive on open text,
        or adaptive `cur_mtp_k` when enabled) up to `mtp_disable_pos` (`32,768`, grounded in
        LC1 cycle-cost measurements; capped to `K=1` above `mtp_k1_cap_pos=16,384`).
      - Above `mtp_disable_pos`, lookup requires a stricter `min_lookup_match_long` (`3`) so
        only high-confidence verbatim spans pay for verify_M.
      - Respects explicit `spec_k >= 0` override (`spec_k == 0` disables all speculation;
        `spec_k > 0` runs explicit fixed MTP K).
    """

    def __init__(
        self,
        *,
        default_mtp_k: int = 1,
        max_lookup_k: int = 3,
        min_lookup_match: int = 2,
        min_lookup_match_long: int = 3,
        mtp_k1_cap_pos: int = 16384,
        mtp_disable_pos: int = 32768,
        enable_lookup: bool = True,
        adaptive_mtp: bool = False,
    ) -> None:
        self.default_mtp_k = int(default_mtp_k)
        self.max_lookup_k = int(max_lookup_k)
        self.min_lookup_match = int(min_lookup_match)
        self.min_lookup_match_long = int(min_lookup_match_long)
        self.mtp_k1_cap_pos = int(mtp_k1_cap_pos)
        self.mtp_disable_pos = int(mtp_disable_pos)
        self.enable_lookup = bool(enable_lookup)
        self.adaptive_mtp = bool(adaptive_mtp)

    def decide(
        self,
        drafter: SuffixLookupDrafter,
        *,
        cur_pos: int,
        remaining_budget: int,
        spec_k: int = -1,
        cur_mtp_k: int | None = None,
        supported_verify_k: Sequence[int] = (1, 3),
    ) -> DraftDecision:
        if spec_k == 0 or remaining_budget <= 1:
            return DraftDecision(source="none", mtp_k=0)

        max_supported = max(supported_verify_k) if supported_verify_k else 0
        cap_k = min(max_supported, remaining_budget - 1)
        if cap_k <= 0:
            return DraftDecision(source="none", mtp_k=0)

        # Explicit fixed MTP K > 0: honor explicit spec_k without lookup interference
        if spec_k > 0:
            k_eff = min(int(spec_k), cap_k)
            return DraftDecision(source="mtp", mtp_k=k_eff)

        # Auto policy (spec_k < 0): try zero-cost host lookup first
        if self.enable_lookup:
            lk_cap = min(self.max_lookup_k, cap_k)
            cand, mlen = drafter.draft(lk_cap)
            req_match = self.min_lookup_match_long if cur_pos >= self.mtp_disable_pos else self.min_lookup_match
            if mlen >= req_match and cand:
                valid_ks = [k for k in supported_verify_k if k <= len(cand) and k <= cap_k]
                if valid_ks:
                    k_use = max(valid_ks)
                    return DraftDecision(
                        source="lookup",
                        draft_tokens=tuple(cand[:k_use]),
                        mtp_k=0,
                        matched_ngram=mlen,
                    )

        # Fallback to on-device MTP (disabled beyond long-context crossover)
        eff_mtp_k = self.default_mtp_k if (cur_mtp_k is None or not self.adaptive_mtp) else int(cur_mtp_k)
        if cur_pos >= self.mtp_disable_pos or eff_mtp_k <= 0:
            return DraftDecision(source="none", mtp_k=0)
        if cur_pos >= self.mtp_k1_cap_pos and eff_mtp_k > 1:
            eff_mtp_k = 1
        k_mtp = min(eff_mtp_k, cap_k)
        return DraftDecision(source="mtp", mtp_k=k_mtp)
