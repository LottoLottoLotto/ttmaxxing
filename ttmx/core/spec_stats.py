# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Statistical optimal draft-length (K*) and CUSUM regime-switching controller for speculative decoding."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple


@dataclass
class AdaptiveSpecController:
    """Discounted Beta-Binomial + CUSUM regime controller for speculative decoding.

    Tracks conditional acceptance probabilities p_k = P(accept draft k | accepted 1..k-1)
    under an exponentially discounted Beta(alpha_k, beta_k) posterior, combined with
    online EWMA estimates of plain decode, draft proposal, and verify step latencies.

    Chooses K* in {0, 1, ..., max_k} minimizing expected milliseconds per emitted token:
        E[ms/tok | K=0] = plain_ms
        E[ms/tok | K>0] = (draft_ms + verify_ms(K)) / (1 + sum_{j=1}^K prod_{i=1}^j p_i)

    When K* == 0 (high-entropy regime such as free-form chain-of-thought), periodic probe
    steps and structural regime-transition triggers (e.g. </think>, <tool_call>, code fences)
    re-probe speculation without permanently disabling it for the rest of the request.
    """

    max_k: int = 7
    discount: float = 0.90
    prior_alpha: float = 1.6
    prior_beta: float = 1.0
    probe_interval: int = 8
    plain_ms: float = 9.1
    draft_ms: float = 2.8
    verify_base_ms: float = 9.3
    verify_per_row_ms: float = 0.85
    regime_reset_tokens: Tuple[int, ...] = ()

    _alpha: List[float] = field(init=False)
    _beta: List[float] = field(init=False)
    _plain_streak: int = field(default=0, init=False)
    _force_probe: bool = field(default=True, init=False)
    _cusum_pos: float = field(default=0.0, init=False)
    _ewma_spec_ms: float = field(default=13.5, init=False)
    _ewma_emitted: float = field(default=3.0, init=False)
    rounds: int = field(default=0, init=False)
    regime_resets: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.max_k = max(1, int(self.max_k))
        self.reset_to_prior()

    def reset_to_prior(self) -> None:
        # Mildly optimistic decaying prior across positions 1..max_k
        self._alpha = [max(0.8, self.prior_alpha - 0.08 * k) for k in range(self.max_k)]
        self._beta = [self.prior_beta for _ in range(self.max_k)]
        self._plain_streak = 0
        self._force_probe = True
        self._cusum_pos = 0.0
        self._ewma_spec_ms = 13.5
        self._ewma_emitted = 3.0

    def conditional_probs(self) -> List[float]:
        return [a / max(a + b, 1e-9) for a, b in zip(self._alpha, self._beta)]

    def expected_tokens(self, k: int) -> float:
        if k <= 0:
            return 1.0
        probs = self.conditional_probs()
        surv = 1.0
        total = 1.0
        for idx in range(min(k, self.max_k)):
            surv *= probs[idx]
            total += surv
        return total

    def expected_ms_per_token(self, k: int) -> float:
        if k <= 0:
            return self.plain_ms
        step_ms = self.draft_ms + self.verify_base_ms + self.verify_per_row_ms * float(k)
        return step_ms / max(self.expected_tokens(k), 1.0)

    def choose_k(self, *, cap_k: int | None = None) -> int:
        """Return optimal draft length K* in {0, ..., limit_k} for the next step."""
        limit_k = self.max_k if cap_k is None else max(0, min(int(cap_k), self.max_k))
        if limit_k == 0:
            return 0
        if self._force_probe:
            return limit_k

        emp_ms_per_tok = self._ewma_spec_ms / max(self._ewma_emitted, 1.0)
        if self.rounds >= 4 and emp_ms_per_tok > self.plain_ms * 1.12:
            if self.probe_interval > 0 and self._plain_streak >= self.probe_interval:
                return min(3, limit_k)
            return 0

        # When empirical speculative ms/tok beats plain decode, give the C++ per-token survival pruner
        # full headroom `limit_k` (since DFlash-2 proposes all 7 rows in one fixed-cost 8-row pass).
        if emp_ms_per_tok <= self.plain_ms * 1.02:
            return limit_k

        best_k = 0
        best_cost = self.plain_ms * 1.02
        for k in range(1, limit_k + 1):
            c = self.expected_ms_per_token(k)
            if c < best_cost:
                best_cost = c
                best_k = k
        if best_k == 0 and self.probe_interval > 0 and self._plain_streak >= self.probe_interval:
            return min(3, limit_k)
        return best_k

    def observe_spec_step(
        self,
        drafted_k: int,
        accepted_k: int,
        *,
        total_ms: float = 0.0,
        draft_ms: float = 0.0,
        verify_ms: float = 0.0,
        emitted_tokens: Sequence[int] = (),
    ) -> None:
        """Update discounted Beta-Binomial posteriors and cost model after a speculative step."""
        k_d = max(0, min(int(drafted_k), self.max_k))
        k_a = max(0, min(int(accepted_k), k_d))
        self.rounds += 1
        self._plain_streak = 0
        self._force_probe = False

        # Position j in 0..k_a-1 succeeded; position k_a (if k_a < k_d) failed; later positions were censored!
        g = self.discount
        for j in range(k_a):
            self._alpha[j] = g * self._alpha[j] + 1.0
            self._beta[j] = g * self._beta[j]
        if k_a < k_d:
            self._alpha[k_a] = g * self._alpha[k_a]
            self._beta[k_a] = g * self._beta[k_a] + 1.0

        # Positive CUSUM detector for sudden jump into high-acceptance regime (e.g. n-gram copy hit)
        frac = (float(k_a) / float(k_d)) if k_d > 0 else 0.0
        self._cusum_pos = max(0.0, self._cusum_pos + (frac - 0.55))
        if self._cusum_pos >= 0.85:
            # Boost posteriors toward high-acceptance regime
            for j in range(self.max_k):
                self._alpha[j] = max(self._alpha[j], self.prior_alpha + 1.0)
                self._beta[j] = min(self._beta[j], 0.8)
            self._cusum_pos = 0.0

        if total_ms > 0.5:
            self._ewma_spec_ms = 0.60 * self._ewma_spec_ms + 0.40 * float(total_ms)
        self._ewma_emitted = 0.60 * self._ewma_emitted + 0.40 * float(1 + k_a)
        if draft_ms > 0.05:
            self.draft_ms = 0.80 * self.draft_ms + 0.20 * float(draft_ms)
        if verify_ms > 0.5 and k_d > 0:
            est_base = max(4.0, float(verify_ms) - self.verify_per_row_ms * float(k_d))
            self.verify_base_ms = 0.85 * self.verify_base_ms + 0.15 * est_base
        elif total_ms > 0.5 and k_d > 0 and draft_ms <= 0.05:
            # 0-ms copy-drafter hit: total_ms is predominantly verify + append
            pass

        if emitted_tokens:
            self.observe_tokens(emitted_tokens)

    def observe_plain_step(self, step_ms: float = 0.0, emitted_tokens: Sequence[int] = ()) -> None:
        """Record a K=0 plain decode step and check for regime-transition tokens."""
        self._plain_streak += 1
        if step_ms > 0.5:
            self.plain_ms = 0.85 * self.plain_ms + 0.15 * float(step_ms)
        if emitted_tokens:
            self.observe_tokens(emitted_tokens)

    def observe_tokens(self, token_ids: Sequence[int]) -> None:
        """Reset posterior to optimistic prior when leaving <think> or entering tool/code blocks."""
        if not self.regime_reset_tokens:
            return
        triggers = set(self.regime_reset_tokens)
        if any(int(t) in triggers for t in token_ids):
            self.reset_to_prior()
            self.regime_resets += 1
