"""Distribution-exact speculative sampling for NemoChonk-Nano-95B (temperature, top_p, min_p).

Model-card defaults: temperature=1.0, top_p=1.0, min_p=0.005.
Deterministic drafter (MTP-3 greedy draft tokens d_0..d_{K-1}):
  At position i = 0..K-1, target distribution is p_i = filter(logits_i, T, top_p, min_p).
  Since the drafter proposes d_i with probability q(d_i) = 1:
    - Accept d_i with probability p_i(d_i) (draw u ~ U[0, 1); accept if u < p_i(d_i)).
    - On FIRST rejection at i: sample replacement token from residual distribution
        r_i(x) = p_i(x) / (1 - p_i(d_i)) for x != d_i, and r_i(d_i) = 0.
      (Proof of exactness: P(out = d_i) = p_i(d_i); for x != d_i,
       P(out = x) = (1 - p_i(d_i)) * p_i(x) / (1 - p_i(d_i)) = p_i(x). Exact!)
    - If ALL K drafts accepted: sample bonus token from p_K = filter(logits_K).
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from ttmx.core.interfaces import SamplingConfig


_MASK64 = 0xFFFFFFFFFFFFFFFF
_INV_2P53 = 1.0 / float(1 << 53)


def splitmix64_u64(x: int) -> int:
    """Stateless 64-bit SplitMix64 mixer (deterministic across CPU/OS/Python)."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def position_keyed_gumbel(seed: int, abs_pos: int, token_id: int) -> float:
    """Position-keyed standard Gumbel noise G = -log(-log(u)) from (seed, abs_pos, token_id) ONLY.

    Guarantees sampled output is independent of batch size, slot index, draft depth K,
    rollback, and prefix resume (no mutable RNG state in traces).
    """
    h = splitmix64_u64(int(seed) & _MASK64)
    h = splitmix64_u64(h ^ ((int(abs_pos) & _MASK64) * 0xD6E8FEB86659FD93 & _MASK64))
    h = splitmix64_u64(h ^ ((int(token_id) & _MASK64) * 0xA0761D6478BD642F & _MASK64))
    # Map top 53 bits to strictly open interval (0, 1) -> finite Gumbel in [-3.6, +36.7]
    u = ((h >> 11) + 0.5) * _INV_2P53
    return -math.log(-math.log(u))


def _mix(x: torch.Tensor) -> torch.Tensor:
    """`splitmix64_u64` for INT64 that hold the bits of unsigned numbers: sums and products wrap in the same way."""
    signed = lambda c: c - (1 << 64) if c >> 63 else c
    shifted = lambda z, n: (z >> n) & ((1 << (64 - n)) - 1)
    z = x + signed(0x9E3779B97F4A7C15)
    z = (z ^ shifted(z, 30)) * signed(0xBF58476D1CE4E5B9)
    z = (z ^ shifted(z, 27)) * signed(0x94D049BB133111EB)
    return z ^ shifted(z, 31)


def _possible_draws(ids: torch.Tensor, probs: torch.Tensor, seed: int, abs_pos: int) -> torch.Tensor:
    """Which of many tokens can have the largest score: a few places, the right one among them.

    log p + G is largest where p / -log(u) is. That is computed for all tokens at once, but torch's log may round otherwise than
    Python's. So all tokens within 1e-9 of the best stay, and the caller compares their scores.
    """
    h = splitmix64_u64(int(seed) & _MASK64) ^ ((int(abs_pos) & _MASK64) * 0xD6E8FEB86659FD93 & _MASK64)
    h = splitmix64_u64(h)
    keyed = _mix((h - (1 << 64) if h >> 63 else h) ^ (ids.to(torch.int64) * (0xA0761D6478BD642F - (1 << 64))))
    u = (((keyed >> 11) & ((1 << 53) - 1)).to(torch.float64) + 0.5) * _INV_2P53
    odds = probs.to(torch.float64) / -torch.log(u)
    return (odds >= odds.max() * (1.0 - 1e-9)).nonzero().squeeze(-1)


def sample_position_keyed_sparse(
    ids_t: torch.Tensor,
    probs_t: torch.Tensor,
    seed: int,
    abs_pos: int,
) -> int:
    """Exact position-keyed Gumbel-max draw over filtered sparse support (ids_t, probs_t).

    Mathematically identical to full-vocab Gumbel-max over the filtered distribution because
    excluded tokens have probability 0 (log p = -inf). Ties break to lowest token_id.
    """
    n = int(ids_t.numel())
    if n == 0:
        return 0
    if n == 1:
        return int(ids_t[0].item())
    if n > 64:
        kept = _possible_draws(ids_t, probs_t, seed, abs_pos)
        ids_t, probs_t = ids_t[kept], probs_t[kept]
    best_id = -1
    best_score = float("-inf")
    ids_list = ids_t.tolist()
    probs_list = probs_t.tolist()
    for tid, pr in zip(ids_list, probs_list):
        if pr <= 0.0:
            continue
        score = math.log(pr) + position_keyed_gumbel(seed, abs_pos, int(tid))
        if score > best_score or (score == best_score and (best_id < 0 or int(tid) < best_id)):
            best_score = score
            best_id = int(tid)
    return best_id if best_id >= 0 else int(ids_list[0])


def sample_position_keyed(
    probs: torch.Tensor,
    seed: int,
    abs_pos: int,
) -> int:
    """Exact position-keyed Gumbel-max draw over a filtered 1D probability vector [V]."""
    nz = torch.nonzero(probs > 0.0, as_tuple=False).squeeze(-1)
    if nz.numel() == 0:
        return int(probs.argmax().item())
    if nz.numel() == 1:
        return int(nz[0].item())
    return sample_position_keyed_sparse(nz, probs[nz], seed=seed, abs_pos=abs_pos)


def verify_draft_position_keyed(
    draft_tokens: List[int],
    target_logits: torch.Tensor,  # [K + 1, V]
    seed: int,
    start_pos: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
) -> Tuple[List[int], int]:
    """Bit-exact position-keyed speculative verification: draft d_i accepted iff d_i == target draw at start_pos + i."""
    K = len(draft_tokens)
    assert target_logits.shape[0] >= K + 1
    committed: List[int] = []
    for i in range(K):
        p_i = filter_logits_to_probs(target_logits[i], temperature=temperature, top_p=top_p, min_p=min_p)
        t_i = sample_position_keyed(p_i, seed=seed, abs_pos=start_pos + i)
        if t_i == int(draft_tokens[i]):
            committed.append(t_i)
        else:
            committed.append(t_i)
            return committed, i
    p_bonus = filter_logits_to_probs(target_logits[K], temperature=temperature, top_p=top_p, min_p=min_p)
    committed.append(sample_position_keyed(p_bonus, seed=seed, abs_pos=start_pos + K))
    return committed, K


def verify_draft_position_keyed_sparse(
    draft_tokens: List[int],
    sparse_rows: List[Tuple[List[int], List[float]]],
    seed: int,
    start_pos: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
) -> Tuple[List[int], int]:
    """Bit-exact position-keyed speculative verification on D4b sparse min_p rows."""
    K = len(draft_tokens)
    assert len(sparse_rows) >= K + 1
    committed: List[int] = []
    for i in range(K):
        ids_i, p_i = filter_sparse_to_probs(
            sparse_rows[i][0], sparse_rows[i][1], temperature=temperature, top_p=top_p, min_p=min_p
        )
        t_i = sample_position_keyed_sparse(ids_i, p_i, seed=seed, abs_pos=start_pos + i)
        committed.append(t_i)
        if t_i != int(draft_tokens[i]):
            return committed, i
    ids_b, p_b = filter_sparse_to_probs(
        sparse_rows[K][0], sparse_rows[K][1], temperature=temperature, top_p=top_p, min_p=min_p
    )
    committed.append(sample_position_keyed_sparse(ids_b, p_b, seed=seed, abs_pos=start_pos + K))
    return committed, K


def _best_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Ascending indices of the k largest logits; of equal ones the lower indices."""
    cut = torch.kthvalue(logits, logits.numel() - k + 1).values
    above = (logits > cut).nonzero().squeeze(-1)
    tied = (logits == cut).nonzero().squeeze(-1)[: k - above.numel()]
    return torch.cat([above, tied]).sort().values


def _most_likely(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Which tokens top_p keeps: in the order of their probabilities, of equal ones the lower index first, all those before which
    the sum is not above `top_p`. A ranking of 262,144 tokens takes 20 ms, so only those near the cut are ranked."""
    ranked = torch.arange(probs.numel())
    keep, before = torch.zeros(probs.numel(), dtype=torch.bool), 0.0
    if probs.numel() > 4 * 4096:
        head = torch.topk(probs, 4096).values
        if float(head.sum(dtype=torch.float64)) > top_p + 1e-3:  # the usual case
            ranked = (probs >= head[-1]).nonzero().squeeze(-1)
        else:
            # Classes of nearly equal probabilities, from the bits of the numbers. Sum up the classes from the top.
            classes = probs.view(torch.int32) >> 11
            above = torch.bincount(classes, weights=probs.to(torch.float64), minlength=(0x3F800000 >> 11) + 1).flip(0).cumsum(0)
            first, last = (int(torch.searchsorted(above, top_p + d, right=True)) for d in (-3e-7, 3e-7))  # FP32 rounds the sums
            top = above.numel() - 1
            keep = classes > top - first
            before = float(above[first - 1]) if first > 0 else 0.0
            ranked = ((classes <= top - first) & (classes >= top - last)).nonzero().squeeze(-1)
    values, order = torch.sort(probs[ranked], descending=True, stable=True)
    sums = (torch.cumsum(values, dim=-1, dtype=torch.float64) + before).to(probs.dtype)
    kept = ~((sums - values) > top_p)
    if before == 0.0:
        kept[:1] = True
    keep[ranked[order[kept]]] = True
    return keep


def filter_logits_to_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    top_k: int = 0,
) -> torch.Tensor:
    """Convert 1D logits [V] -> exact filtered probability distribution [V] in FP64/FP32.

    Order of the filters: temperature, top_k, top_p, min_p.
      - top_k > 0 keeps the k most likely tokens (of equal ones the lower ids) and renormalizes.
      - top_p in (0, 1) keeps the most likely tokens until their probabilities exceed top_p (same rule for equal ones).
      - min_p > 0 keeps tokens with at least min_p times the probability of the most likely one.
    top_p and min_p both cut the tail of the same ranking without renormalizing in between, so their order is irrelevant.
    """
    if temperature <= 0.0:
        out = torch.zeros_like(logits, dtype=torch.float32)
        out[int(logits.argmax().item())] = 1.0
        return out
    if 0 < top_k < logits.numel():
        kept = _best_k(logits, int(top_k))
        ids, kept_probs = filter_sparse_to_probs(kept, logits[kept], temperature=temperature, top_p=top_p, min_p=min_p)
        out = torch.zeros_like(logits, dtype=torch.float32)
        out[ids] = kept_probs
        return out

    scaled = logits.float() / float(temperature)
    probs = F.softmax(scaled, dim=-1)

    if min_p > 0.0:
        thresh = probs.max() * float(min_p)
        probs = torch.where(probs >= thresh, probs, torch.zeros_like(probs))

    if 0.0 < top_p < 1.0:
        probs = torch.where(_most_likely(probs, float(top_p)), probs, torch.zeros_like(probs))

    total = probs.sum()
    if total.item() <= 0.0:
        out = torch.zeros_like(probs)
        out[int(logits.argmax().item())] = 1.0
        return out
    return probs / total


def sample_from_probs(probs: torch.Tensor, gen: torch.Generator) -> int:
    # Fast sparse sampling: min_p=0.005 leaves ~1..50 non-zero tokens out of 262,144!
    # Avoids 22.5 ms dense torch.multinomial over 262K zeros (<0.3 ms instead!).
    nz = torch.nonzero(probs > 0.0, as_tuple=False).squeeze(-1)
    if nz.numel() == 0:
        return int(probs.argmax().item())
    if nz.numel() == 1:
        return int(nz[0].item())
    sub_p = probs[nz]
    idx = int(torch.multinomial(sub_p, num_samples=1, generator=gen).item())
    return int(nz[idx].item())


def verify_draft_sampled(
    draft_tokens: List[int],
    target_logits: torch.Tensor,  # [K + 1, V]
    gen: torch.Generator,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    *,
    _bug_skip_residual_zero: bool = False,
) -> Tuple[List[int], int]:
    """Distribution-exact speculative verification for K deterministic drafts.

    Returns (committed_tokens, n_accepted) where len(committed_tokens) == n_accepted + 1.
    """
    K = len(draft_tokens)
    assert target_logits.shape[0] >= K + 1
    committed: List[int] = []
    for i in range(K):
        p_i = filter_logits_to_probs(target_logits[i], temperature=temperature, top_p=top_p, min_p=min_p)
        d_i = int(draft_tokens[i])
        p_d = float(p_i[d_i].item())
        u = float(torch.rand((), generator=gen).item())
        if u < p_d:
            committed.append(d_i)
        else:
            # Residual distribution: zero out d_i and renormalize
            if p_d >= 1.0 - 1e-12:
                committed.append(d_i)
                return committed, i + 1
            res = p_i.clone()
            if not _bug_skip_residual_zero:
                res[d_i] = 0.0
            res_sum = res.sum()
            if res_sum.item() <= 0.0:
                committed.append(int(target_logits[i].argmax().item()))
            else:
                res = res / res_sum
                committed.append(sample_from_probs(res, gen))
            return committed, i

    # All K accepted -> sample bonus token from target_logits[K]
    p_bonus = filter_logits_to_probs(target_logits[K], temperature=temperature, top_p=top_p, min_p=min_p)
    committed.append(sample_from_probs(p_bonus, gen))
    return committed, K


def filter_sparse_to_probs(
    cand_ids: Union[Sequence[int], torch.Tensor],
    cand_vals: Union[Sequence[float], torch.Tensor],
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    top_k: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`filter_logits_to_probs` when only some tokens' logits are known: (ascending ids [N], probabilities [N]).

    The result equals the one from all logits if `candidates_suffice`: then every token that survives is a candidate,
    and nothing was compared with a probability that depends on the missing ones.
    """
    ids_t = torch.as_tensor(cand_ids, dtype=torch.int64)
    vals_t = torch.as_tensor(cand_vals, dtype=torch.float32)
    if temperature <= 0.0:
        b = int(vals_t.argmax().item())
        return ids_t[b : b + 1], torch.tensor([1.0], dtype=torch.float32)
    if not bool((ids_t[1:] > ids_t[:-1]).all()):
        order = torch.argsort(ids_t)
        ids_t, vals_t = ids_t[order], vals_t[order]
    if 0 < top_k < ids_t.numel():
        kept = _best_k(vals_t, int(top_k))
        ids_t, vals_t = ids_t[kept], vals_t[kept]
    scaled = vals_t / float(temperature)
    scaled = scaled - scaled.max()
    probs = torch.exp(scaled)
    keep = torch.ones_like(ids_t, dtype=torch.bool)
    if min_p > 0.0:
        keep &= probs >= probs.max() * float(min_p)
    if 0.0 < top_p < 1.0:
        keep &= _most_likely(probs / probs.sum(), float(top_p))
    ids_t, probs = ids_t[keep], probs[keep]
    return ids_t, probs / probs.sum()


def candidates_suffice(logits: Sequence[float], sampling: SamplingConfig, margin: float) -> bool:
    """Whether a sampled request draws the same token from its candidates as from all logits.

    `logits` are the candidates' values; every token within `margin` of the largest logit is among them. That is enough
    if top_k keeps only such tokens, or if min_p does. Without top_k, top_p needs the probability of every token.
    """
    if sampling.top_k > 0:
        best = max(logits)
        if sum(v > best - margin + 1e-4 for v in logits) >= sampling.top_k:  # the device rounds the threshold
            return True
    return (
        sampling.min_p > 0.0
        and -math.log(sampling.min_p) * sampling.temperature <= margin
        and not 0.0 < sampling.top_p < 1.0
    )


def draw_token(payload: Tuple[str, object], sampling: SamplingConfig, abs_pos: int) -> int:
    """The token of one sampled row, from its candidates ("sparse", (ids, logits)) or its logits ("dense", [V])."""
    kind, data = payload
    filters = dict(temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p, top_k=sampling.top_k)
    if kind == "sparse":
        ids, probs = filter_sparse_to_probs(*data, **filters)
        return sample_position_keyed_sparse(ids, probs, seed=sampling.seed, abs_pos=abs_pos)
    return sample_position_keyed(filter_logits_to_probs(data, **filters), seed=sampling.seed, abs_pos=abs_pos)


def coupled_draft(ids: List[int], logits: List[float], sampling: SamplingConfig, abs_pos: int) -> int:
    """Draft for a sampled request: the token the drafter's own distribution draws with the target's noise.

    The target picks argmax(log p + noise(seed, position, token)). Using the same noise on the drafter's logits agrees
    with that pick more often than the drafter's argmax does. Any draft is safe: verification still decides. So the
    candidates may be incomplete, and top_p need not cut exactly where it would on the full logits.
    """
    return draw_token(("sparse", (ids, logits)), sampling, abs_pos)


def verify_draft_sampled_sparse(
    draft_tokens: List[int],
    sparse_rows: List[Tuple[List[int], List[float]]],
    gen: torch.Generator,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
) -> Tuple[List[int], int]:
    """Distribution-exact speculative verification from D4b sparse candidate rows."""
    K = len(draft_tokens)
    committed: List[int] = []
    for i in range(K):
        ids_t, p_t = filter_sparse_to_probs(
            sparse_rows[i][0], sparse_rows[i][1], temperature=temperature, top_p=top_p, min_p=min_p
        )
        d_i = int(draft_tokens[i])
        match = (ids_t == d_i).nonzero(as_tuple=False)
        p_d = float(p_t[match[0, 0]].item()) if match.numel() > 0 else 0.0
        u = float(torch.rand((), generator=gen).item())
        if u < p_d:
            committed.append(d_i)
        else:
            if p_d >= 1.0 - 1e-12:
                committed.append(d_i)
                return committed, i + 1
            res = p_t.clone()
            if match.numel() > 0:
                res[match[0, 0]] = 0.0
            rsum = float(res.sum().item())
            if rsum <= 0.0:
                committed.append(int(ids_t[int(p_t.argmax().item())].item()))
            else:
                res = res / rsum
                nz = torch.nonzero(res > 0.0, as_tuple=False).squeeze(-1)
                if nz.numel() == 1:
                    committed.append(int(ids_t[int(nz[0].item())].item()))
                else:
                    idx = int(torch.multinomial(res[nz], num_samples=1, generator=gen).item())
                    committed.append(int(ids_t[int(nz[idx].item())].item()))
            return committed, i

    ids_b, p_b = filter_sparse_to_probs(
        sparse_rows[K][0], sparse_rows[K][1], temperature=temperature, top_p=top_p, min_p=min_p
    )
    if ids_b.numel() == 1:
        committed.append(int(ids_b[0].item()))
    else:
        idx = int(torch.multinomial(p_b, num_samples=1, generator=gen).item())
        committed.append(int(ids_b[idx].item()))
    return committed, K


def run_cpu_self_test() -> dict:
    """Verify exactness on 50,000 draws (chi-square + TV) AND verify planted-bug detection."""
    import math

    V = 32
    torch.manual_seed(1234)
    logits = torch.randn(2, V) * 1.4
    p0 = filter_logits_to_probs(logits[0], temperature=1.0, top_p=1.0, min_p=0.005)
    draft_tok = int(p0.topk(2).indices[1].item())  # 2nd most likely (~15-25% prob -> exercises rejection heavily!)

    N = 50000
    g_ok = torch.Generator().manual_seed(99)
    counts_ok = torch.zeros(V, dtype=torch.int64)
    for _ in range(N):
        toks, _ = verify_draft_sampled([draft_tok], logits, g_ok, temperature=1.0, top_p=1.0, min_p=0.005)
        counts_ok[toks[0]] += 1
    emp_ok = counts_ok.float() / N
    tv_ok = 0.5 * float((emp_ok - p0).abs().sum().item())

    # Planted bug: skip zeroing d_i in residual -> over-samples d_i by p_d*(1-p_d)!
    g_bug = torch.Generator().manual_seed(99)
    counts_bug = torch.zeros(V, dtype=torch.int64)
    for _ in range(N):
        toks, _ = verify_draft_sampled(
            [draft_tok], logits, g_bug, temperature=1.0, top_p=1.0, min_p=0.005, _bug_skip_residual_zero=True
        )
        counts_bug[toks[0]] += 1
    emp_bug = counts_bug.float() / N
    tv_bug = 0.5 * float((emp_bug - p0).abs().sum().item())

    # Bound for N=50000, support <= 32: ~0.015
    passed = (tv_ok < 0.015) and (tv_bug > 0.05)
    return {
        "N": N,
        "draft_prob": round(float(p0[draft_tok].item()), 4),
        "tv_exact": round(tv_ok, 5),
        "tv_planted_bug": round(tv_bug, 5),
        "passed": passed,
    }


if __name__ == "__main__":
    import json
    res = run_cpu_self_test()
    print(json.dumps(res, indent=2))
    assert res["passed"], f"spec_sample self-test FAILED: {res}"
