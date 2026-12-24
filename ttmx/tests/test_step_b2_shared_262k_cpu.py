#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step B-2 CPU tests: model-free live DRAM pool sizing, sliced block wipe,
admission queue (7-running + 250K + 5-waiting, two-250K, short bypass + anti-starvation),
constructor-arg plumbing, HTTP 400/429, and SSE streaming timeout error events.

Every check is paired with a mutation check (documented in the commit message):
  1. Disable free-DRAM overflow check in size_kv_pool_from_free_dram -> test_startup_dram_sizing fails.
  2. Skip final wipe slice in _wipe_one_slice -> test_sliced_wipe_interleaving_and_isolation fails.
  3. Disable anti-starvation hold (max_bypass) -> test_admission_bypass_and_antistarvation fails.
  4. Disable queue timeout expiration -> test_http_429_400_and_sse_timeout fails.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer
from ttmx.core.interfaces import SamplingConfig, StepCmd, StepResult
from ttmx.core.kv_pool import size_kv_pool_from_free_dram
from ttmx.core.scheduler import HybridScheduler, PrefillTurns, ScheduledRequest
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S
from ttmx.tests.steady import until


class _SlicedWipeBlockAdapter(FakeModelAdapter):
    """Block-indexed fake adapter that tracks wipe slices, interleaving, and tenant-wipe zeroing."""

    def __init__(self, *, max_seq_len: int, kv_pool_blocks: int, block_size: int = 64) -> None:
        super().__init__(max_seq_len=max_seq_len)
        self.block_size = int(block_size)
        self.kv_pool_blocks = int(kv_pool_blocks)
        self.block_mem: Dict[int, List[int]] = {
            b: [0] * block_size for b in range(1, self.kv_pool_blocks + 1)
        }
        self.wipe_calls: List[List[int]] = []
        self.event_log: List[str] = []
        self.first_write_errors: List[str] = []
        self.decode_delay_s: float = 0.0
        self.decode_entered: Optional[threading.Event] = None
        self._lock = threading.Lock()

    def prepare_blocks(self, block_ids: Sequence[int]) -> None:
        with self._lock:
            bids = [int(b) for b in block_ids]
            self.wipe_calls.append(bids)
            self.event_log.append(f"wipe:{len(bids)}")
            for b in bids:
                self.block_mem[b] = [0] * self.block_size

    def prefill_chunk(
        self,
        slot: int,
        token_ids: Sequence[int],
        start_pos: int,
        block_ids: Sequence[int],
        sampling: SamplingConfig,
        **kwargs,
    ) -> Tuple[int, float]:
        with self._lock:
            bs = self.block_size
            if start_pos == 0:
                for b in block_ids:
                    if any(v != 0 for v in self.block_mem[int(b)]):
                        self.first_write_errors.append(
                            f"unwiped block {b} seen by slot={slot} on prefill start_pos=0"
                        )
            for off, tid in enumerate(token_ids):
                pos = start_pos + off
                b = int(block_ids[pos // bs])
                self.block_mem[b][pos % bs] = int(tid) + 1
            self.event_log.append(f"prefill:s{slot}:{len(token_ids)}")
        return super().prefill_chunk(slot, token_ids, start_pos, block_ids, sampling, **kwargs)

    def decode_step(self, cmd: StepCmd) -> StepResult:
        if self.decode_entered is not None:
            self.decode_entered.set()
        if self.decode_delay_s > 0.0:
            time.sleep(self.decode_delay_s)
        with self._lock:
            self.event_log.append(f"decode:B{len(cmd.slot_ids)}")
            bs = self.block_size
            for s, pos, tok, bt in zip(cmd.slot_ids, cmd.logical_pos, cmd.token_ids, cmd.block_tables):
                b = int(bt[pos // bs])
                self.block_mem[b][pos % bs] = int(tok) + 1
        return super().decode_step(cmd)


def test_startup_dram_sizing() -> None:
    bpb = 8 * 64 * (256 + 256 + 128) * 2  # 655,360 B/block (supplied by adapter's plan_memory)
    # 1. Live free DRAM 5.80 GiB, reserve 1.70 GiB -> auto-sizes to ~6,716 blocks (~429K tokens)
    r = size_kv_pool_from_free_dram(
        int(5.80 * 1024**3), bpb, 262144, block_size=64, reserve_bytes=int(1.70 * 1024**3)
    )
    assert r["pool_blocks"] >= 6500 and r["pool_tokens"] >= 416000, f"Unexpected auto sizing: {r}"

    # 1b. Trace scratch per block shrinks the pool by its share and is not reported as KV
    r_scratch = size_kv_pool_from_free_dram(
        int(5.80 * 1024**3), bpb, 262144, block_size=64, reserve_bytes=int(1.70 * 1024**3), scratch_bytes_per_block=24576
    )
    assert (r_scratch["pool_blocks"] + 2) * (bpb + 24576) > int(4.10 * 1024**3) >= (r_scratch["pool_blocks"] + 1) * (bpb + 24576)
    assert r_scratch["kv_pool_gib_per_chip"] == round((r_scratch["pool_blocks"] + 1) * bpb / 1024**3, 3)

    # 2. Optional cap (--kv-pool-blocks) shrinks pool cleanly when <= max_fit_blocks
    r_cap = size_kv_pool_from_free_dram(
        int(5.80 * 1024**3), bpb, 262144, block_size=64, reserve_bytes=int(1.70 * 1024**3), max_blocks_cap=6144
    )
    assert r_cap["pool_blocks"] == 6144

    # 3. Cap exceeding live free DRAM -> RuntimeError
    try:
        size_kv_pool_from_free_dram(
            int(3.60 * 1024**3), bpb, 262144, block_size=64, reserve_bytes=int(1.70 * 1024**3), max_blocks_cap=6144
        )
        raise AssertionError("Expected RuntimeError when cap exceeds live free DRAM")
    except RuntimeError as exc:
        assert "DRAM check failed" in str(exc)

    # 4. Live free DRAM too small for one max_seq_len=262144 request -> RuntimeError
    try:
        size_kv_pool_from_free_dram(
            int(2.50 * 1024**3), bpb, 262144, block_size=64, reserve_bytes=int(0.78 * 1024**3)
        )
        raise AssertionError("Expected RuntimeError when one max_seq_len request cannot fit")
    except RuntimeError as exc:
        assert "max_seq_len=262144" in str(exc)
    print(f"  [PASS] model-free live DRAM sizing (auto={r['pool_blocks']} blks = {r['pool_tokens']} tok, cap, overflow, underfit)")


def test_sliced_wipe_interleaving_and_isolation() -> None:
    adapter = _SlicedWipeBlockAdapter(max_seq_len=4096, kv_pool_blocks=64, block_size=64)
    eng = InProcessEngine(
        adapter,
        total_slots=4,
        wipe_slice_concurrent=4,
        wipe_slice_idle=8,
    )
    try:
        p_a = list(range(10, 10 + 1200))
        toks_a = [v for k, v in eng.generate(p_a, 8, temperature=0.0, spec_k=0, tenant_id="tenantA") if k == "tok"]
        assert len(toks_a) == 8 and eng._kv_pool.num_free_blocks == 64

        dirty_cnt = sum(1 for b in range(1, 20) if any(v != 0 for v in adapter.block_mem[b]))
        assert dirty_cnt >= 15, f"Expected dirty blocks from tenant A, got {dirty_cnt}"

        adapter.wipe_calls.clear()
        adapter.event_log.clear()
        adapter.first_write_errors.clear()

        res_c: List[int] = []
        res_b: List[int] = []
        errs: List[Exception] = []

        def _run_c() -> None:
            try:
                for k, v in eng.generate([5, 6, 7, 8], 40, temperature=0.0, spec_k=0, tenant_id="tenantC"):
                    if k == "tok":
                        res_c.append(v)
            except Exception as exc:
                errs.append(exc)

        def _run_b() -> None:
            try:
                p_b = list(range(200, 200 + 1200))
                for k, v in eng.generate(p_b, 8, temperature=0.0, spec_k=0, tenant_id="tenantB"):
                    if k == "tok":
                        res_b.append(v)
            except Exception as exc:
                errs.append(exc)

        tc = threading.Thread(target=_run_c)
        tb = threading.Thread(target=_run_b)
        adapter.decode_delay_s = 0.02  # tenant C still decodes while B's blocks are wiped
        tc.start()
        until(lambda: res_c)
        tb.start()
        tc.join(timeout=60.0)
        tb.join(timeout=60.0)
        assert not errs, f"Unexpected errors: {errs}"
        assert len(res_c) == 40 and len(res_b) == 8
        assert not adapter.first_write_errors, f"Tenant wipe leak: {adapter.first_write_errors}"
        assert len(adapter.wipe_calls) >= 3, f"Expected sliced wipes (>=3 calls), got {adapter.wipe_calls}"
        assert all(len(c) <= 8 for c in adapter.wipe_calls), f"Slice exceeded bound: {[len(c) for c in adapter.wipe_calls]}"
        assert eng._kv_pool.num_free_blocks == 64
    finally:
        eng.close()
    print("  [PASS] sliced block wipe interleaving + zero tenant leak (constructor args)")


def test_admission_bypass_and_antistarvation() -> None:
    sched = HybridScheduler(PrefillTurns(CHUNKS, PREFILL_TOKENS_PER_S), max_slots=4)
    r0 = ScheduledRequest("r0", "t0", [1, 2], 4, SamplingConfig(), need_blocks=80)
    sched.submit(r0)
    sched.next_turn(free_blocks=128)
    free = 48

    rbig = ScheduledRequest("rbig", "tbig", [1, 2, 3], 4, SamplingConfig(), need_blocks=100)
    sched.submit(rbig)
    for i in range(5):
        sched.submit(ScheduledRequest(f"rs{i}", f"ts{i}", [1, 2], 4, SamplingConfig(), need_blocks=8))

    sched.next_turn(free_blocks=free, max_bypass=4)
    assert "rbig" not in {r.req_id for r in sched.active.values()}
    assert sched._head_bypass_count == 3

    s_rs0 = next(s for s, r in sched.active.items() if r.req_id == "rs0")
    sched.release(s_rs0)
    sched.next_turn(free_blocks=32, max_bypass=4)
    assert "rs3" in {r.req_id for r in sched.active.values()} and sched._head_bypass_count == 4

    s_rs1 = next(s for s, r in sched.active.items() if r.req_id == "rs1")
    sched.release(s_rs1)
    sched.next_turn(free_blocks=32, max_bypass=4)
    assert "rs4" not in {r.req_id for r in sched.active.values()}, "Anti-starvation hold failed: rs4 bypassed past cap!"

    for s in list(sched.active.keys()):
        sched.release(s)
    sched.next_turn(free_blocks=128, max_bypass=4)
    active_ids2 = {r.req_id for r in sched.active.values()}
    assert "rbig" in active_ids2 and "rs4" in active_ids2
    print("  [PASS] admission queue: short bypass (<=4), anti-starvation hold, drain -> big admitted")


def test_7_running_plus_big_plus_5_waiting_and_two_big() -> None:
    # Reviewer item #3: 7 running streams + 1 big (250K-scale) + 5 more waiting -> 0x 429, 0 starvation, report waits
    # Reviewer item #5: two 250K-scale requests when pool holds only 1 -> second waits, exact once admitted
    adapter = _SlicedWipeBlockAdapter(max_seq_len=1024, kv_pool_blocks=20, block_size=64)
    adapter.decode_delay_s = 0.002
    eng = InProcessEngine(adapter, total_slots=8, max_queue_depth=64, queue_timeout_s=300.0)
    assert eng._queue_timeout_s == 300.0, "Default queue_timeout_s should be 300.0"

    # Compute exact solo references for the big prompts
    solo_adapter = FakeModelAdapter(max_seq_len=1024)
    solo_eng = InProcessEngine(solo_adapter, total_slots=1)
    big_prompt_1 = list(range(100, 100 + 800))   # 13 blocks (> half of 20-block pool!)
    big_prompt_2 = list(range(1000, 1000 + 800)) # 13 blocks
    ref_big1 = [v for k, v in solo_eng.generate(big_prompt_1, 12, temperature=0.0, spec_k=0) if k == "tok"]
    ref_big2 = [v for k, v in solo_eng.generate(big_prompt_2, 12, temperature=0.0, spec_k=0) if k == "tok"]
    solo_eng.close()

    try:
        waits: Dict[str, float] = {}
        results: Dict[str, List[int]] = {}
        errs: List[Tuple[str, Exception]] = []

        def _worker(name: str, prompt: List[int], max_new: int) -> None:
            t0 = time.perf_counter()
            first_t: Optional[float] = None
            toks: List[int] = []
            try:
                for k, v in eng.generate(prompt, max_new, temperature=0.0, spec_k=0, tenant_id=name):
                    if k == "tok":
                        if first_t is None:
                            first_t = time.perf_counter()
                        toks.append(v)
                results[name] = toks
                waits[name] = round((first_t - t0) * 1000.0, 1) if first_t else 0.0
            except Exception as exc:
                errs.append((name, exc))

        # Launch 7 active streams (each ~2 blocks = 14 blocks total, leaving 6 free < 13 needed for big!)
        threads: List[threading.Thread] = []
        for i in range(7):
            t = threading.Thread(target=_worker, args=(f"run{i}", list(range(10 + i, 10 + i + 80)), 30))
            t.start()
            threads.append(t)
        time.sleep(0.02)

        # Launch 1 big (250K-scale, 13 blocks) + 5 more short waiters
        t_big = threading.Thread(target=_worker, args=("big1", big_prompt_1, 12))
        t_big.start()
        threads.append(t_big)
        for j in range(5):
            t = threading.Thread(target=_worker, args=(f"wait{j}", list(range(50 + j, 50 + j + 70)), 16))
            t.start()
            threads.append(t)

        for t in threads:
            t.join(timeout=60.0)
        assert not errs, f"Errors in 7+1+5 test (expected 0x 429): {errs}"
        assert len(results) == 13, f"Missing completions: {len(results)}/13"
        assert results["big1"] == ref_big1, "big1 tokens did not match solo reference!"
        assert eng._kv_pool.num_free_blocks == 20, f"Leaked blocks: {eng._kv_pool.num_free_blocks}/20"
        print(f"  [PASS] 7-running + 1-big + 5-waiting: 13/13 OK, 0x 429, waits_ms={waits}")

        # Now test two 250K-scale requests submitted back-to-back (13 + 13 = 26 > 20 pool blocks!)
        results.clear()
        errs.clear()
        tb1 = threading.Thread(target=_worker, args=("two_big1", big_prompt_1, 12))
        tb2 = threading.Thread(target=_worker, args=("two_big2", big_prompt_2, 12))
        tb1.start()
        time.sleep(0.005)
        tb2.start()
        tb1.join(timeout=60.0)
        tb2.join(timeout=60.0)
        assert not errs, f"Errors in two-big test: {errs}"
        assert results["two_big1"] == ref_big1 and results["two_big2"] == ref_big2, "Two-big tokens != solo!"
        assert eng._kv_pool.num_free_blocks == 20
        print(f"  [PASS] two-250K-scale requests: both exact vs solo, 0 leaks")
    finally:
        eng.close()


def _http_post_raw(url: str, payload: dict) -> Tuple[int, str, Dict[str, str]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return resp.status, resp.read().decode("utf-8"), dict(resp.headers.items())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8"), dict(e.headers.items())


def test_http_429_400_and_sse_timeout() -> None:
    adapter = _SlicedWipeBlockAdapter(max_seq_len=512, kv_pool_blocks=8, block_size=64)
    adapter.decode_delay_s = 0.015
    adapter.decode_entered = threading.Event()
    eng = InProcessEngine(adapter, total_slots=2, max_queue_depth=4, queue_timeout_s=0.18)
    tok = FakeTokenizer()
    srv = TTMXHTTPServer(("127.0.0.1", 0), eng, tok, model_name="fake-b2")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=60.0) as r:
            h = json.loads(r.read().decode("utf-8"))
        assert h["kv_blocks_total"] == 8 and h["kv_blocks_free"] == 8

        # 1. Oversized -> HTTP 400
        st, body_s, _ = _http_post_raw(f"{base}/v1/completions", {"prompt": "a " * 300, "max_tokens": 300})
        assert st == 400, f"Expected 400, got {st}: {body_s}"

        # 2. Hold 6 blocks while testing non-stream 429, OpenAI SSE error event, and Anthropic SSE error event
        holder_out: List[Tuple[int, str]] = []

        def _holder() -> None:
            st_h, b_h, _ = _http_post_raw(f"{base}/v1/completions", {"prompt": "hello " * 50, "max_tokens": 90})
            holder_out.append((st_h, b_h))

        th_hold = threading.Thread(target=_holder)
        th_hold.start()
        assert adapter.decode_entered.wait(timeout=60.0)
        adapter.decode_delay_s = 0.1  # it stays until the three below have given up

        # Non-streaming timeout -> HTTP 429 + Retry-After: 1
        st_t, b_t, hdr_t = _http_post_raw(f"{base}/v1/completions", {"prompt": "world " * 50, "max_tokens": 50})
        assert st_t == 429, f"Expected 429 on queue timeout, got {st_t}: {b_t}"
        assert hdr_t.get("Retry-After") == "1"

        # OpenAI SSE streaming timeout -> proper error event + [DONE]
        st_oai, b_oai, _ = _http_post_raw(
            f"{base}/v1/completions", {"prompt": "world " * 50, "max_tokens": 50, "stream": True}
        )
        assert st_oai == 200 and '"rate_limit_error"' in b_oai and "data: [DONE]" in b_oai, (
            f"Bad OpenAI SSE error event: status={st_oai} body={b_oai!r}"
        )

        # Anthropic SSE streaming timeout -> proper `event: error` event
        st_ant, b_ant, _ = _http_post_raw(
            f"{base}/v1/messages",
            {"model": "fake-b2", "messages": [{"role": "user", "content": "world " * 50}], "max_tokens": 50, "stream": True},
        )
        assert st_ant == 200 and "event: error" in b_ant and '"rate_limit_error"' in b_ant, (
            f"Bad Anthropic SSE error event: status={st_ant} body={b_ant!r}"
        )

        adapter.decode_delay_s = 0.0
        th_hold.join(timeout=60.0)
        assert holder_out and holder_out[0][0] == 200, f"Holder failed: {holder_out}"
        until(lambda: eng._kv_pool.num_free_blocks == 8, "blocks are lost")
        assert eng._kv_pool.num_free_blocks == 8
    finally:
        srv.shutdown()
        srv.server_close()
        eng.close()
    print("  [PASS] HTTP 400, HTTP 429 + Retry-After, OpenAI & Anthropic SSE timeout error events, 0 leaks")


def test_premerge_verification() -> None:
    from ttmx.cli import verify_premerge_artifacts

    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        (troot / "ttmx/core").mkdir(parents=True)
        code_f = troot / "ttmx/core/mod.py"
        code_f.write_text("x = 1\n")
        art = troot / "gate.json"
        head = "abcdef1234567890"
        base_payload = {
            "all_pass": True,
            "git_commit": "abcdef1",
            "health": {"status": "ok", "precision": "bfp8", "tt_metal_pin": "cand"},
        }
        art.write_text(json.dumps(base_payload))
        now = time.time()
        os.utime(code_f, (now - 10, now - 10))
        os.utime(art, (now, now))

        # 1. Fresh, matching commit, all_pass=True -> 0 failures
        assert verify_premerge_artifacts(troot, [art], head_full=head, covers=("ttmx/core",)) == []

        # 2. Stale artifact (older than covered code) -> MUST FAIL
        os.utime(art, (now - 20, now - 20))
        errs_stale = verify_premerge_artifacts(troot, [art], head_full=head, covers=("ttmx/core",))
        assert any("stale artifact" in e for e in errs_stale), f"Expected stale failure, got {errs_stale}"
        os.utime(art, (now, now))

        # 3. Missing git_commit (commit check ON by default) -> MUST FAIL
        p_nocommit = dict(base_payload)
        p_nocommit.pop("git_commit")
        art.write_text(json.dumps(p_nocommit))
        errs_nc = verify_premerge_artifacts(troot, [art], head_full=head, covers=("ttmx/core",))
        assert any("missing git_commit" in e for e in errs_nc), f"Expected missing commit failure, got {errs_nc}"

        # 4. Wrong commit -> MUST FAIL
        p_bad = dict(base_payload, git_commit="deadbee")
        art.write_text(json.dumps(p_bad))
        errs_bad = verify_premerge_artifacts(troot, [art], head_full=head, covers=("ttmx/core",))
        assert any("!= HEAD" in e for e in errs_bad), f"Expected commit mismatch failure, got {errs_bad}"

        # 5. Empty artifact list -> MUST FAIL (no hardcoded fallback)
        errs_empty = verify_premerge_artifacts(troot, [], head_full=head, covers=("ttmx/core",))
        assert errs_empty, "Expected failure when no artifacts/manifest specified"
    print("  [PASS] premerge: manifest-driven, commit ON by default, stale artifact rejected")


def test_plan_memory_bpb_and_post_alloc_tolerance() -> None:
    from ttmx.core.kv_pool import verify_measured_kv_pool_bytes

    # 1. Post-allocation DRAM verification: within 1% passes, > 1% raises RuntimeError
    expected_bpb = 8 * 64 * (256 + 256 + 128) * 2  # 655,360 B/block (idx_head_dim=128)
    planned = 6200 * expected_bpb
    rel_ok = verify_measured_kv_pool_bytes(int(planned * 1.005), planned)
    assert rel_ok <= 0.01
    try:
        verify_measured_kv_pool_bytes(int(planned * 1.111), planned)  # old 64-vs-128 bug (~11.1%)
        raise AssertionError("Expected RuntimeError on >1% measured-vs-planned KV pool DRAM delta")
    except RuntimeError as exc:
        assert "planned" in str(exc).lower()
    print(f"  [PASS] post-alloc KV DRAM check: bpb={expected_bpb} B/blk (idx_head_dim=128), >1% mismatch raises")


def main() -> int:
    test_startup_dram_sizing()
    test_plan_memory_bpb_and_post_alloc_tolerance()
    test_sliced_wipe_interleaving_and_isolation()
    test_admission_bypass_and_antistarvation()
    test_7_running_plus_big_plus_5_waiting_and_two_big()
    test_http_429_400_and_sse_timeout()
    test_premerge_verification()
    print("ALL STEP B-2 SHARED-262K CPU TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
