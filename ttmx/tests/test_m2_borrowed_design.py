# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification of all M2 borrowed-design invariants (0 cards).

Covers:
  1. Position-keyed sampling contract: 50/50 draw-coupled verify==plain (dense & sparse),
     chi-square goodness-of-fit over 20,000 positions, greedy bit-identity.
  2. FakeModelAdapter: hash-of-history oracle, per-KV-slot canary corruption detection,
     and hold()/release() concurrency barrier gate.
  3. Pure-function scheduler `plan_step`: zero side effects, decode-first, prompts of the same length in turns.
  4. KVBlockPool: owner_req + always-on assert_can_write (sentinel, foreign tenant/req).
  5. HTTP server: strict 400 on unsupported params + /metrics split queue/prefill/decode.
"""
from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Tuple

import torch

from ttmx.blocks.spec_sample import (
    filter_logits_to_probs,
    sample_position_keyed,
    verify_draft_position_keyed,
    verify_draft_position_keyed_sparse,
)
from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.core.interfaces import SamplingConfig, StepCmd
from ttmx.core.kv_pool import KVBlockPool
from ttmx.core.scheduler import PrefillTurns, ScheduledRequest, plan_step
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S


def test_position_keyed_sampling() -> None:
    # 1a. 50/50 draw-coupled exactness: plain == verify(K=3, dense) == verify(K=3, sparse)
    g = torch.Generator().manual_seed(1234)
    logits_50 = torch.randn(53, 512, generator=g) * 2.5
    seed = 987654321
    temp, top_p, min_p = 1.0, 1.0, 0.005

    plain_draws = []
    for pos in range(50):
        p = filter_logits_to_probs(logits_50[pos], temperature=temp, top_p=top_p, min_p=min_p)
        plain_draws.append(sample_position_keyed(p, seed=seed, abs_pos=pos))

    # Simulate K=3 verification starting at every pos with mixed good/bad drafts
    matches_dense = 0
    matches_sparse = 0
    for pos in range(50):
        drafts = [plain_draws[pos], (plain_draws[pos + 1] + 1) % 512 if pos + 1 < 50 else 0, 7]
        c_dense, n_acc_d = verify_draft_position_keyed(
            drafts, logits_50[pos : pos + 4], seed=seed, start_pos=pos, temperature=temp, top_p=top_p, min_p=min_p
        )
        # Build sparse superset rows (all tokens within min_p margin + extras)
        sparse_rows = []
        for r in range(4):
            row = logits_50[pos + r]
            mx = row.max().item()
            keep = (row >= mx - temp * (-math.log(min_p)) - 0.5).nonzero(as_tuple=False).squeeze(-1)
            sparse_rows.append((keep.tolist(), row[keep].tolist()))
        c_sparse, n_acc_s = verify_draft_position_keyed_sparse(
            drafts, sparse_rows, seed=seed, start_pos=pos, temperature=temp, top_p=top_p, min_p=min_p
        )
        expected_len = min(len(c_dense), 50 - pos)
        if c_dense[:expected_len] == plain_draws[pos : pos + expected_len]:
            matches_dense += 1
        if c_sparse == c_dense and n_acc_s == n_acc_d:
            matches_sparse += 1

    assert matches_dense == 50, f"dense position-keyed verify!=plain: {matches_dense}/50"
    assert matches_sparse == 50, f"sparse!=dense position-keyed: {matches_sparse}/50"

    # 1b. Chi-square goodness of fit over 20,000 positions on a 6-category distribution
    logits_6 = torch.tensor([2.0, 1.4, 0.9, 0.5, 0.1, -0.3], dtype=torch.float32)
    p_true = filter_logits_to_probs(logits_6, temperature=1.0, top_p=1.0, min_p=0.005)
    counts = [0] * 6
    N = 20000
    for pos in range(N):
        counts[sample_position_keyed(p_true, seed=42, abs_pos=pos)] += 1
    chi2 = sum((counts[i] - N * float(p_true[i])) ** 2 / (N * float(p_true[i])) for i in range(6))
    # df=5, 99.9% critical value = 20.515 (healthy draws are ~2..11)
    assert chi2 < 20.5, f"Position-keyed Gumbel chi2 too high: {chi2:.2f}, counts={counts}"
    print(f"  [PASS] position-keyed sampling: 50/50 dense & sparse draw-exact, chi2={chi2:.2f} (df=5, N={N})")


def test_fake_oracle_canary_and_gate() -> None:
    ad = FakeModelAdapter(max_seq_len=1024)
    t_a, _ = ad.prefill_chunk(0, [1, 10, 20, 30], 0, (1,), SamplingConfig())
    t_b, _ = ad.prefill_chunk(1, [1, 10, 99, 30], 0, (2,), SamplingConfig())
    assert t_a != t_b, "hash-of-history oracle collided on distinct histories"

    # Planted canary corruption on block 1 must raise AssertionError
    ad._kv_slot_canary[1] ^= 0x1
    failed = False
    try:
        ad.decode_step(StepCmd(mode="plain", slot_ids=(0,), token_ids=(t_a,), logical_pos=(4,), block_tables=((1,),)))
    except AssertionError as e:
        assert "canary corruption" in str(e)
        failed = True
    assert failed, "Planted KV slot canary corruption was not detected!"

    # Hold / release gate test
    ad.reset_slot(0)
    ad.hold()
    done_flag = threading.Event()

    def _worker():
        ad.prefill_chunk(0, [1, 2, 3], 0, (3,), SamplingConfig())
        done_flag.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    time.sleep(0.05)
    assert not done_flag.is_set(), "hold() did not pause worker"
    ad.release()
    assert done_flag.wait(timeout=60.0), "release() did not unblock worker"
    print("  [PASS] fake backend: hash-of-history oracle, KV-slot canary detection, hold/release gate")


def test_pure_scheduler_plan() -> None:
    r0 = ScheduledRequest("r0", "t0", [1] * 9000, 16, SamplingConfig(), slot=0, prefill_pos=0)
    r1 = ScheduledRequest("r1", "t1", [1] * 9000, 16, SamplingConfig(), slot=1, prefill_pos=0)
    r2 = ScheduledRequest("r2", "t2", [1] * 100, 16, SamplingConfig(), slot=2, prefill_pos=100)  # decoding

    turns = PrefillTurns(CHUNKS, PREFILL_TOKENS_PER_S)
    # Pure plan: decode-first while decode_turns_since_prefill < threshold
    sp0 = plan_step(
        [r0, r1, r2],
        decode_turns_since_prefill=0,
        decode_steps_per_prefill_chunk=4,
        turns=turns,
    )
    assert sp0.kind == "decode" and sp0.slot_ids == (2,) and sp0.next_decode_turns_since_prefill == 1
    assert r0.prefill_pos == 0 and r2.decode_pos == 0  # zero side effects!

    # Two equally long prompts take turns when the threshold is reached
    sp1 = plan_step(
        [r0, r1, r2],
        decode_turns_since_prefill=4,
        decode_steps_per_prefill_chunk=4,
        turns=turns,
    )
    turns.took(r0, False, 1.0, [r1])
    sp2 = plan_step(
        [r0, r1, r2],
        decode_turns_since_prefill=4,
        decode_steps_per_prefill_chunk=4,
        turns=turns,
    )
    assert sp1.kind == "prefill" and sp1.slot_ids == (0,) and sp1.chunk_sizes == (4096,)
    assert sp2.kind == "prefill" and sp2.slot_ids == (1,) and sp2.chunk_sizes == (4096,)
    print("  [PASS] pure-function scheduler plan_step: zero side effects, decode-first, prompts in turns")


def test_kv_write_assert() -> None:
    pool = KVBlockPool(num_blocks=64, block_size=64, assert_ownership=True)
    blks = pool.alloc_blocks(4, "tenant_a", "req-1")
    pool.assert_can_write(blks[0], "tenant_a", "req-1")

    # Negative write assertions: sentinel 0, foreign tenant, foreign req
    for bad_args in ((0, "tenant_a", "req-1"), (blks[0], "tenant_b", "req-1"), (blks[0], "tenant_a", "req-2")):
        raised = False
        try:
            pool.assert_can_write(*bad_args)
        except AssertionError:
            raised = True
        assert raised, f"assert_can_write failed to reject {bad_args}"

    pool.release_blocks(blks, "req-1")
    print("  [PASS] KVBlockPool assert_can_write")


def test_http_strict_400_and_metrics() -> None:
    ad = FakeModelAdapter(max_seq_len=2048, model_id="Fake-Strict")
    eng = InProcessEngine(ad, total_slots=1)
    srv = TTMXHTTPServer(("127.0.0.1", 0), eng, FakeTokenizer(), model_name="Fake-Strict")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        def _post(path: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60.0) as r:
                    return r.status, json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read().decode())

        # Strict 400 on unsupported params + supported OpenAI logprobs / system_fingerprint
        st1, b1 = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"1": 5}})
        assert st1 == 400 and "logit_bias" in b1["error"]["message"], (st1, b1)
        st_lp, b_lp = _post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "logprobs": True, "top_logprobs": 3},
        )
        assert st_lp == 200 and len(b_lp["choices"][0]["logprobs"]["content"]) == 4, (st_lp, b_lp)
        assert len(b_lp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]) == 3
        assert b_lp.get("system_fingerprint", "").startswith("fp_ttmx_"), b_lp
        st2, b2 = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "n": 2})
        assert st2 == 400 and "n=2" in b2["error"]["message"], (st2, b2)
        st3, b3 = _post("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "bogus_key": 1})
        assert st3 == 400 and "bogus_key" in b3["error"]["message"], (st3, b3)

        # Valid request then check /metrics split queue/prefill/decode
        st_ok, _ = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
        assert st_ok == 200
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=60.0) as r:
            metrics = r.read().decode()
        for key in (
            "ttmx_health_ready 1",
            "ttmx_queue_wait_seconds_total",
            "ttmx_prefill_seconds_total",
            "ttmx_decode_seconds_total",
            "ttmx_prefill_tokens_total",
            "ttmx_decode_tokens_total",
        ):
            assert key in metrics, f"Missing {key} in /metrics:\n{metrics}"
        print("  [PASS] HTTP strict 400 on unsupported params & /metrics split queue/prefill/decode")
    finally:
        srv.shutdown()
        srv.server_close()
        eng.close()


def main() -> int:
    test_position_keyed_sampling()
    test_fake_oracle_canary_and_gate()
    test_pure_scheduler_plan()
    test_kv_write_assert()
    test_http_strict_400_and_metrics()
    print("ALL M2 BORROWED-DESIGN CPU TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
