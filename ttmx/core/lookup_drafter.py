# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic host-side suffix n-gram lookup drafter and draft-depth policy (N5 / H1a).

Zero card time (< 3 us/step on CPU). Every proposed draft token is verified by the
exact on-device verify kernel, so correctness is strictly preserved (0.0 bit-identical
to plain decode for both greedy and position-keyed sampled decoding).

Bounded O(1) rolling ring-buffer window (`max_window=8192` default):
  - Feeding a 250K-token prompt slices to the trailing `max_window` tokens (~5 ms, < 4 MB).
  - Streaming beyond `max_window` evicts expired keys in O(1) per token (zero rebuild stalls).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


def prompt_has_repetition(tokens: Sequence[int], *, ngram: int = 3, min_repeats: int = 2, max_scan: int = 8192) -> bool:
    """Fast O(N) host check (< 0.1 ms) for repeated n-grams in the prompt (guides conditional M=4 capture)."""
    n = int(ngram)
    m = len(tokens)
    if m < n + 1:
        return False
    tail = tokens[-max_scan:] if m > max_scan else tokens
    seen = set()
    repeats = 0
    for i in range(len(tail) - n + 1):
        g = tuple(tail[i : i + n])
        if g in seen:
            repeats += 1
            if repeats >= min_repeats:
                return True
        else:
            seen.add(g)
    return False


class SuffixLookupDrafter:
    """Per-request O(1) rolling-window suffix n-gram index over prompt + generated tokens.

    Maintains the most recent occurrence position (logical monotonic index) for every
    n-gram of length `min_ngram..max_ngram` within the trailing `max_window` tokens.
    On `draft(max_k)`, probes longest n-gram first (`max_ngram` down to `min_ngram`)
    and returns up to `max_k` continuation tokens immediately following the most recent
    prior match still resident in the ring buffer.
    """

    def __init__(self, min_ngram: int = 2, max_ngram: int = 5, max_window: int = 8192) -> None:
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError(f"Invalid ngram bounds: min={min_ngram}, max={max_ngram}")
        if max_window < max_ngram + 2:
            raise ValueError(f"max_window ({max_window}) must be >= max_ngram + 2 ({max_ngram + 2})")
        self.min_ngram = int(min_ngram)
        self.max_ngram = int(max_ngram)
        self.max_window = int(max_window)
        self._buf: List[int] = [0] * self.max_window
        self._total_fed: int = 0
        # Map: n -> {ngram_tuple: logical_start_index_of_continuation}
        self._index: Dict[int, Dict[Tuple[int, ...], int]] = {
            n: {} for n in range(self.min_ngram, self.max_ngram + 1)
        }

    @property
    def length(self) -> int:
        """Number of tokens currently resident in the rolling window (<= max_window)."""
        return min(self._total_fed, self.max_window)

    @property
    def total_fed(self) -> int:
        return self._total_fed

    def reset(self) -> None:
        self._total_fed = 0
        for tbl in self._index.values():
            tbl.clear()

    def _slice_ring(self, start_pos: int, count: int) -> Tuple[int, ...]:
        W = self.max_window
        buf = self._buf
        s = start_pos % W
        if s + count <= W:
            return tuple(buf[s : s + count])
        first = W - s
        return tuple(buf[s:]) + tuple(buf[: count - first])

    def feed(self, tokens: Sequence[int]) -> None:
        """Append new tokens in O(1) amortized time per token (bounded to trailing `max_window`).

        If `len(tokens) >= max_window`, resets and indexes only the trailing `max_window`
        tokens so a 250K prompt never allocates > `max_window` entries or stalls the loop.
        """
        n_in = len(tokens)
        if n_in == 0:
            return
        W = self.max_window
        buf = self._buf
        idx = self._index
        min_n = self.min_ngram
        max_n = self.max_ngram

        # Fast C-speed bulk path when starting empty or replacing entire window (e.g. prompt feed)
        if n_in >= W or self._total_fed == 0:
            tail = [int(t) for t in (tokens[-W:] if n_in > W else tokens)]
            m = len(tail)
            self.reset()
            buf[:m] = tail
            self._total_fed = m
            # Build n-gram -> continuation_pos in C via zip + dict (zero Python loop over tokens!)
            for n in range(min_n, min(max_n, m - 1) + 1):
                slices = [tail[k : m - n + k] for k in range(n)]
                idx[n] = dict(zip(zip(*slices), range(n, m)))
            return

        for t in tokens:
            cur_pos = self._total_fed
            # 1. Evict n-grams whose key starts at the slot about to be overwritten (O(max_n - min_n))
            if cur_pos >= W:
                evict_start = cur_pos - W
                for n in range(min_n, max_n + 1):
                    cont_old = evict_start + n
                    old_key = self._slice_ring(evict_start, n)
                    tbl = idx[n]
                    if tbl.get(old_key) == cont_old:
                        del tbl[old_key]

            # 2. Index n-grams ending at cur_pos - 1 (their continuation now starts at cur_pos)
            avail_hist = min(cur_pos, W)
            if avail_hist >= min_n:
                lim = min(max_n, avail_hist)
                for n in range(min_n, lim + 1):
                    key = self._slice_ring(cur_pos - n, n)
                    idx[n][key] = cur_pos

            # 3. Write token into circular ring buffer
            buf[cur_pos % W] = int(t)
            self._total_fed = cur_pos + 1

    def draft(self, max_k: int) -> Tuple[List[int], int]:
        """Return `(draft_tokens, matched_ngram_len)` up to `max_k` tokens.

        Returns `([], 0)` on miss.
        """
        cur_len = self._total_fed
        avail_hist = min(cur_len, self.max_window)
        if max_k <= 0 or avail_hist < self.min_ngram:
            return [], 0
        min_valid_pos = cur_len - avail_hist
        lim = min(self.max_ngram, avail_hist)
        W = self.max_window
        buf = self._buf
        for n in range(lim, self.min_ngram - 1, -1):
            key = self._slice_ring(cur_len - n, n)
            cont_pos = self._index[n].get(key)
            if cont_pos is None or cont_pos < min_valid_pos or cont_pos >= cur_len:
                continue
            avail = min(max_k, cur_len - cont_pos)
            if avail > 0:
                s = cont_pos % W
                if s + avail <= W:
                    return list(buf[s : s + avail]), n
                first = W - s
                return list(buf[s:]) + list(buf[: avail - first]), n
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
    """Per-request or aggregate draft source telemetry, including per-match-length breakdown."""

    lookup_cycles: int = 0
    lookup_drafted: int = 0
    lookup_accepted: int = 0
    lookup_time_s: float = 0.0
    mtp_cycles: int = 0
    mtp_drafted: int = 0
    mtp_accepted: int = 0
    mtp_time_s: float = 0.0
    plain_cycles: int = 0
    plain_time_s: float = 0.0
    # Per matched n-gram length (e.g. 2, 3, 4, 5): {n: [cycles, drafted, accepted, time_s]}
    lookup_by_ngram: Dict[int, List[float]] | None = None

    def record_lookup(self, matched_ngram: int, drafted: int, accepted: int, elapsed_s: float = 0.0) -> None:
        self.lookup_cycles += 1
        self.lookup_drafted += int(drafted)
        self.lookup_accepted += int(accepted)
        self.lookup_time_s += float(elapsed_s)
        if self.lookup_by_ngram is None:
            self.lookup_by_ngram = {}
        rec = self.lookup_by_ngram.get(int(matched_ngram))
        if rec is None:
            self.lookup_by_ngram[int(matched_ngram)] = [1.0, float(drafted), float(accepted), float(elapsed_s)]
        else:
            rec[0] += 1.0
            rec[1] += float(drafted)
            rec[2] += float(accepted)
            rec[3] += float(elapsed_s)

    def as_dict(self) -> Dict[str, object]:
        tot_cyc = self.lookup_cycles + self.mtp_cycles + self.plain_cycles
        by_ng: Dict[str, Dict[str, float | int]] = {}
        for n in sorted((self.lookup_by_ngram or {}).keys()):
            cyc, dr, acc, ts = (self.lookup_by_ngram or {})[n]
            committed = cyc + acc
            by_ng[str(n)] = {
                "cycles": int(cyc),
                "drafted": int(dr),
                "accepted": int(acc),
                "accept_rate": round(acc / dr, 4) if dr else 0.0,
                "mean_accepted_per_cycle": round(acc / cyc, 4) if cyc else 0.0,
                "net_ms_per_tok": round((ts * 1000.0) / committed, 3) if (ts > 0 and committed > 0) else 0.0,
                "total_ms": round(ts * 1000.0, 2),
            }
        return {
            "lookup_cycles": self.lookup_cycles,
            "lookup_drafted": self.lookup_drafted,
            "lookup_accepted": self.lookup_accepted,
            "lookup_accept_rate": (self.lookup_accepted / self.lookup_drafted) if self.lookup_drafted else 0.0,
            "lookup_cycle_share": (self.lookup_cycles / tot_cyc) if tot_cyc else 0.0,
            "lookup_net_ms_per_tok": round((self.lookup_time_s * 1000.0) / max(self.lookup_cycles + self.lookup_accepted, 1), 3) if self.lookup_time_s > 0 else 0.0,
            "lookup_by_ngram": by_ng,
            "mtp_cycles": self.mtp_cycles,
            "mtp_drafted": self.mtp_drafted,
            "mtp_accepted": self.mtp_accepted,
            "mtp_accept_rate": (self.mtp_accepted / self.mtp_drafted) if self.mtp_drafted else 0.0,
            "mtp_net_ms_per_tok": round((self.mtp_time_s * 1000.0) / max(self.mtp_cycles + self.mtp_accepted, 1), 3) if self.mtp_time_s > 0 else 0.0,
            "plain_cycles": self.plain_cycles,
            "plain_net_ms_per_tok": round((self.plain_time_s * 1000.0) / max(self.plain_cycles, 1), 3) if self.plain_time_s > 0 else 0.0,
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
