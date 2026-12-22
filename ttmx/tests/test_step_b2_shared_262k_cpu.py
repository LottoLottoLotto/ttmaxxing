#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step B-2 CPU tests: shared 262K pool, startup DRAM check, sliced block wipe,
admission queue + short bypass + anti-starvation + HTTP 429/400.

Every check is paired with a mutation check (documented in the commit message):
  1. Disable validate_kv_pool_budget -> test_startup_dram_budget fails.
  2. Skip final wipe slice in _wipe_one_slice -> test_sliced_wipe_interleaving_and_isolation fails.
  3. Disable anti-starvation hold (max_bypass) -> test_admission_bypass_and_antistarvation fails.
  4. Disable queue timeout expiration -> test_http_429_and_400_admission fails.
"""
from __future__ import annotations

import json
import os
import sys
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
from ttmx.core.kv_pool import (
    DRAM_KV_BUDGET_BYTES,
    KV_BYTES_PER_BLOCK_NEMOCHONK,
    default_kv_pool_blocks,
    validate_kv_pool_budget,
)
from ttmx.core.scheduler import HybridScheduler, ScheduledRequest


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
            # On first write to a request's blocks, verify every allocated block was wiped to 0!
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


def test_startup_dram_budget() -> None:
    # 1. Defaults for 262,144 pass on both builds
    b_bfp8 = default_kv_pool_blocks("bfp8", 262144)
    b_rel = default_kv_pool_blocks("release", 262144)
    assert b_bfp8 == 6144, f"Expected 6144 bfp8 blocks, got {b_bfp8}"
    assert b_rel == 4608, f"Expected 4608 release blocks, got {b_rel}"
    r1 = validate_kv_pool_budget("bfp8", b_bfp8, 262144)
    r2 = validate_kv_pool_budget("release", b_rel, 262144)
    assert r1["pool_tokens"] == 393216 and r2["pool_tokens"] == 294912

    # 2. Pool too small for 1 max_seq_len request -> RuntimeError
    try:
        validate_kv_pool_budget("bfp8", 2048, 262144)
        raise AssertionError("Expected RuntimeError for pool_blocks < max_seq_len/64")
    except RuntimeError as exc:
        assert "pool_blocks=2048" in str(exc)

    # 3. Pool exceeds measured DRAM budget -> RuntimeError
    too_many_rel = (DRAM_KV_BUDGET_BYTES["release"] // KV_BYTES_PER_BLOCK_NEMOCHONK) + 10
    try:
        validate_kv_pool_budget("release", too_many_rel, 262144)
        raise AssertionError("Expected RuntimeError for release pool exceeding DRAM budget")
    except RuntimeError as exc:
        assert "DRAM check failed" in str(exc)

    too_many_bfp8 = (DRAM_KV_BUDGET_BYTES["bfp8"] // KV_BYTES_PER_BLOCK_NEMOCHONK) + 10
    try:
        validate_kv_pool_budget("bfp8", too_many_bfp8, 262144)
        raise AssertionError("Expected RuntimeError for bfp8 pool exceeding DRAM budget")
    except RuntimeError as exc:
        assert "DRAM check failed" in str(exc)
    print("  [PASS] startup DRAM budget check (defaults, under-sized, over-budget)")


def test_sliced_wipe_interleaving_and_isolation() -> None:
    os.environ["TTMX_WIPE_SLICE_BLOCKS"] = "4"
    os.environ["TTMX_WIPE_SLICE_IDLE_BLOCKS"] = "8"
    try:
        adapter = _SlicedWipeBlockAdapter(max_seq_len=4096, kv_pool_blocks=64, block_size=64)
        eng = InProcessEngine(adapter, total_slots=4)
        try:
            # 1. Tenant A dirties blocks 1..20 and finishes
            p_a = list(range(10, 10 + 1200))
            toks_a = [v for k, v in eng.generate(p_a, 8, temperature=0.0, spec_k=0, tenant_id="tenantA") if k == "tok"]
            assert len(toks_a) == 8
            assert eng._kv_pool.num_free_blocks == 64

            # Verify blocks 1..19 actually contain dirty non-zero values now
            dirty_cnt = sum(1 for b in range(1, 20) if any(v != 0 for v in adapter.block_mem[b]))
            assert dirty_cnt >= 15, f"Expected dirty blocks from tenant A, got {dirty_cnt}"

            # 2. Run Tenant C (active decoder) + Tenant B (needs 20 blocks -> 5 slices of 4!) concurrently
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
                    p_b = list(range(200, 200 + 1200))  # 19-20 blocks -> 5 wipe slices of <=4
                    for k, v in eng.generate(p_b, 8, temperature=0.0, spec_k=0, tenant_id="tenantB"):
                        if k == "tok":
                            res_b.append(v)
                except Exception as exc:
                    errs.append(exc)

            tc = threading.Thread(target=_run_c)
            tb = threading.Thread(target=_run_b)
            tc.start()
            time.sleep(0.01)
            tb.start()
            tc.join(timeout=10.0)
            tb.join(timeout=10.0)
            assert not errs, f"Unexpected errors: {errs}"
            assert len(res_c) == 40 and len(res_b) == 8
            assert not adapter.first_write_errors, f"Tenant wipe leak: {adapter.first_write_errors}"
            # Verify bounded slices (every wipe call <= 8, and multiple slices happened)
            assert len(adapter.wipe_calls) >= 3, f"Expected sliced wipes (>=3 calls), got {adapter.wipe_calls}"
            assert all(len(c) <= 8 for c in adapter.wipe_calls), f"Slice exceeded bound: {[len(c) for c in adapter.wipe_calls]}"
            assert eng._kv_pool.num_free_blocks == 64, "Leaked KV blocks after sliced wipe!"
        finally:
            eng.close()
    finally:
        os.environ.pop("TTMX_WIPE_SLICE_BLOCKS", None)
        os.environ.pop("TTMX_WIPE_SLICE_IDLE_BLOCKS", None)
    print("  [PASS] sliced block wipe interleaving + zero tenant leak")


def test_admission_bypass_and_antistarvation() -> None:
    sched = HybridScheduler(max_slots=4)
    # Pool has 128 blocks total. Active request r0 holds 80 blocks -> 48 free.
    r0 = ScheduledRequest("r0", "t0", [1, 2], 4, SamplingConfig(), need_blocks=80)
    sched.submit(r0)
    sched.next_turn(free_blocks=128)
    assert len(sched.active) == 1
    free = 48

    # Submit big 250K-like request (needs 100 blocks > 48 free)
    rbig = ScheduledRequest("rbig", "tbig", [1, 2, 3], 4, SamplingConfig(), need_blocks=100)
    sched.submit(rbig)

    # Submit 5 short requests (each needs 8 blocks <= 48 free)
    shorts = [ScheduledRequest(f"rs{i}", f"ts{i}", [1, 2], 4, SamplingConfig(), need_blocks=8) for i in range(5)]
    for rs in shorts:
        sched.submit(rs)

    # Admit 3 short requests into remaining 3 slots (bypass_count = 3)
    sched.next_turn(free_blocks=free, max_bypass=4)
    active_ids = {r.req_id for r in sched.active.values()}
    assert "rbig" not in active_ids, "rbig should stay queued while only 48 blocks free"
    assert len(active_ids) == 4  # r0 + rs0, rs1, rs2
    assert sched._head_bypass_count == 3

    # Release rs0 -> rs3 bypasses (bypass_count = 4, cap reached!)
    s_rs0 = next(s for s, r in sched.active.items() if r.req_id == "rs0")
    sched.release(s_rs0)
    sched.next_turn(free_blocks=32, max_bypass=4)
    assert "rs3" in {r.req_id for r in sched.active.values()}
    assert sched._head_bypass_count == 4

    # Release rs1 -> rs4 MUST NOT bypass because max_bypass=4 reached (anti-starvation!)
    s_rs1 = next(s for s, r in sched.active.items() if r.req_id == "rs1")
    sched.release(s_rs1)
    sched.next_turn(free_blocks=32, max_bypass=4)
    assert "rs4" not in {r.req_id for r in sched.active.values()}, "Anti-starvation hold failed: rs4 bypassed past cap!"

    # Now drain r0, rs2, rs3 -> 128 blocks free -> rbig MUST be admitted immediately!
    for s in list(sched.active.keys()):
        sched.release(s)
    sched.next_turn(free_blocks=128, max_bypass=4)
    active_ids2 = {r.req_id for r in sched.active.values()}
    assert "rbig" in active_ids2, f"rbig not admitted after drain: {active_ids2}"
    assert "rs4" in active_ids2, f"rs4 not admitted alongside rbig: {active_ids2}"
    print("  [PASS] admission queue: short bypass (<=4), anti-starvation hold, drain -> big admitted")


def _http_post(url: str, payload: dict) -> Tuple[int, dict, Dict[str, str]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers.items())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8")), dict(e.headers.items())


def test_http_429_and_400_admission() -> None:
    os.environ["TTMX_MAX_QUEUE_DEPTH"] = "1"
    os.environ["TTMX_QUEUE_TIMEOUT_S"] = "0.20"
    try:
        adapter = _SlicedWipeBlockAdapter(max_seq_len=512, kv_pool_blocks=8, block_size=64)
        adapter.decode_delay_s = 0.015
        adapter.decode_entered = threading.Event()
        eng = InProcessEngine(adapter, total_slots=2)
        tok = FakeTokenizer()
        srv = TTMXHTTPServer(("127.0.0.1", 0), eng, tok, model_name="fake-b2")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # 1. /health reports real kv_blocks_total and kv_blocks_free
            with urllib.request.urlopen(f"{base}/health", timeout=5.0) as r:
                h = json.loads(r.read().decode("utf-8"))
            assert h["kv_blocks_total"] == 8 and h["kv_blocks_free"] == 8, f"Bad /health kv_blocks: {h}"

            # 2. Oversized request (> max_ctx=512) -> HTTP 400
            st, body, _ = _http_post(f"{base}/v1/completions", {"prompt": "a " * 300, "max_tokens": 300})
            assert st == 400, f"Expected 400 for oversized request, got {st}: {body}"

            # 3. Hold 6 blocks in an active request (~0.75s at 15ms/step) so only 2 blocks remain free
            holder_out: List[Tuple[int, dict]] = []

            def _holder() -> None:
                st_h, b_h, _ = _http_post(f"{base}/v1/completions", {"prompt": "hello " * 50, "max_tokens": 50})
                holder_out.append((st_h, b_h))

            th_hold = threading.Thread(target=_holder)
            th_hold.start()
            assert adapter.decode_entered.wait(timeout=3.0), "Holder never entered decode"

            # 4. Submit a request needing 6 blocks (> 2 free) -> queued, then times out after 0.20s -> HTTP 429!
            st_t, b_t, hdr_t = _http_post(f"{base}/v1/completions", {"prompt": "world " * 50, "max_tokens": 50})
            assert st_t == 429, f"Expected 429 on queue timeout, got {st_t}: {b_t}"
            assert hdr_t.get("Retry-After") == "1", f"Expected Retry-After: 1, got {hdr_t}"

            # Wait for holder to finish cleanly and verify zero leaks
            th_hold.join(timeout=5.0)
            assert holder_out and holder_out[0][0] == 200, f"Holder failed: {holder_out}"
            time.sleep(0.05)
            assert eng._kv_pool.num_free_blocks == 8, f"Leaked blocks: free={eng._kv_pool.num_free_blocks}/8"
        finally:
            srv.shutdown()
            srv.server_close()
            eng.close()
    finally:
        os.environ.pop("TTMX_MAX_QUEUE_DEPTH", None)
        os.environ.pop("TTMX_QUEUE_TIMEOUT_S", None)
    print("  [PASS] HTTP 400 (oversized), HTTP 429 + Retry-After (queue timeout), /health kv_blocks, 0 leaks")


def main() -> int:
    test_startup_dram_budget()
    test_sliced_wipe_interleaving_and_isolation()
    test_admission_bypass_and_antistarvation()
    test_http_429_and_400_admission()
    print("ALL STEP B-2 SHARED-262K CPU TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
