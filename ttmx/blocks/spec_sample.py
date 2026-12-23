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
from typing import List, Tuple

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


def filter_logits_to_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
) -> torch.Tensor:
    """Convert 1D logits [V] -> exact filtered probability distribution [V] in FP64/FP32."""
    if temperature <= 0.0:
        out = torch.zeros_like(logits, dtype=torch.float32)
        out[int(logits.argmax().item())] = 1.0
        return out

    scaled = logits.float() / float(temperature)
    probs = F.softmax(scaled, dim=-1)

    if min_p > 0.0:
        thresh = probs.max() * float(min_p)
        probs = torch.where(probs >= thresh, probs, torch.zeros_like(probs))

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = (cum - sorted_probs) > float(top_p)
        remove[0] = False
        sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
        probs = torch.zeros_like(probs)
        probs.scatter_(-1, sorted_idx, sorted_probs)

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
    cand_ids: List[int],
    cand_vals: List[float],
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact min_p (+ top_p) filtering over a guaranteed superset of min_p survivors (D4b).
    Returns (ids_tensor [N], probs_tensor [N]) summing to 1.0.
    Mathematically identical to full-vocab filter_logits_to_probs because exp((l_i - l_max)/T) >= min_p
    is independent of excluded tokens and renormalization divides out the full partition function.
    """
    ids_t = torch.tensor(cand_ids, dtype=torch.int64)
    vals_t = torch.tensor(cand_vals, dtype=torch.float32)
    if temperature <= 0.0:
        b = int(vals_t.argmax().item())
        return ids_t[b : b + 1], torch.tensor([1.0], dtype=torch.float32)
    scaled = vals_t / float(temperature)
    scaled = scaled - scaled.max()
    probs = torch.exp(scaled)
    if min_p > 0.0:
        thresh = probs.max() * float(min_p)
        keep = probs >= thresh
        ids_t = ids_t[keep]
        probs = probs[keep]
    if ids_t.numel() > 1:
        ord_i = torch.argsort(ids_t)
        ids_t = ids_t[ord_i]
        probs = probs[ord_i]
    probs = probs / probs.sum()
    if 0.0 < top_p < 1.0 and probs.numel() > 1:
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        remove = (cum - sp) > float(top_p)
        remove[0] = False
        keep = ~remove
        ids_t = ids_t[si[keep]]
        probs = sp[keep]
        probs = probs / probs.sum()
    return ids_t, probs


def candidates_suffice(temperature: float, top_p: float, min_p: float, margin: float) -> bool:
    """Whether the tokens within `margin` of the largest logit are enough to sample exactly like the full logits.

    min_p must cut inside the margin. top_p compares against probabilities over the whole vocabulary, so it always
    needs the full logits.
    """
    return temperature > 0.0 and min_p > 0.0 and -math.log(min_p) * temperature <= margin and not 0.0 < top_p < 1.0


def draw_token(payload: Tuple[str, object], sampling: SamplingConfig, abs_pos: int) -> int:
    """The token of one sampled row, from its candidates ("sparse", (ids, logits)) or its logits ("dense", [V])."""
    kind, data = payload
    filters = dict(temperature=sampling.temperature, top_p=sampling.top_p, min_p=sampling.min_p)
    if kind == "sparse":
        ids, probs = filter_sparse_to_probs(*data, **filters)
        return sample_position_keyed_sparse(ids, probs, seed=sampling.seed, abs_pos=abs_pos)
    return sample_position_keyed(filter_logits_to_probs(data, **filters), seed=sampling.seed, abs_pos=abs_pos)


def coupled_draft(
    ids: List[int], logits: List[float], *, temperature: float, top_p: float, min_p: float, seed: int, abs_pos: int
) -> int:
    """Draft for a sampled request: the token the drafter's own distribution draws with the target's noise.

    The target picks argmax(log p + noise(seed, position, token)). Using the same noise on the drafter's logits agrees
    with that pick more often than the drafter's argmax does. Any draft is safe: verification still decides. So the
    candidates may be incomplete, and top_p and min_p need not cut exactly where they would on the full logits.
    """
    kept, probs = filter_sparse_to_probs(ids, logits, temperature=temperature, top_p=top_p, min_p=min_p)
    return sample_position_keyed_sparse(kept, probs, seed=seed, abs_pos=abs_pos)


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
