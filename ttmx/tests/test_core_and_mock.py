# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit and mock-server integration tests for ttmx core and HTTP server."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ttmx.core.interfaces import CollectivePlan, DeviceGroup, SamplingConfig, StateSnapshot, WeightShardPlan
from ttmx.core.kv_pool import KVBlockPool
from ttmx.core.scheduler import HybridScheduler, ScheduledRequest
from ttmx.core.snapshots import SnapshotStore


def test_frozen_interfaces() -> None:
    dg = DeviceGroup.p300x2()
    assert dg.n_chips == 4 and dg.mesh_shape == (1, 4)

    # Arbitrary N sharding incl. N=3 non-power-of-two
    for n in (1, 2, 3, 4, 8):
        sp = WeightShardPlan(n_chips=n)
        tiles = [sp.tile_range(96, r) for r in range(n)]
        assert tiles[0][0] == 0 and tiles[-1][1] == 96
        for i in range(n - 1):
            assert tiles[i][1] == tiles[i + 1][0]

    cp = CollectivePlan.default_ring(4)
    assert cp.rank_order == (0, 1, 2, 3)
    assert cp.num_links_for_bytes(12_288) == 1
    assert cp.num_links_for_bytes(4_194_304) == 2


def test_kv_pool_and_tenant_isolation() -> None:
    pool = KVBlockPool(num_blocks=32, block_size=64, assert_ownership=True)
    b_a = pool.alloc_blocks(4, "tenant_a", "req_1")
    b_b = pool.alloc_blocks(4, "tenant_b", "req_2")
    t_a = pool.pad_block_table(b_a, 8)
    t_b = pool.pad_block_table(b_b, 8)
    pool.assert_valid_step({"req_1": ("tenant_a", t_a, 4), "req_2": ("tenant_b", t_b, 4)})

    # Cross-tenant violation must fail loudly
    try:
        pool.assert_valid_step({"req_1": ("tenant_b", t_a, 4)})
        raise RuntimeError("expected AssertionError on cross-tenant access")
    except AssertionError:
        pass

    # Stale non-zero tail must fail loudly
    bad_tail = tuple(b_a) + (b_b[0], 0, 0, 0)
    try:
        pool.assert_valid_step({"req_1": ("tenant_a", bad_tail, 4)})
        raise RuntimeError("expected AssertionError on stale tail")
    except AssertionError:
        pass

    # Snapshots + tenant eviction
    store = SnapshotStore(align=64, max_snapshots=4)
    pool.mark_blocks_readonly(b_a, "req_1")
    toks = list(range(10, 10 + 300))
    store.put("tenant_a", "m", toks, 256, b_a, pool, StateSnapshot(256, tuple(toks[:256]), None))
    pool.release_blocks(b_a, "req_1")

    # Tenant B must NOT hit Tenant A's snapshot
    assert store.lookup("tenant_b", "m", toks, pool) is None
    # Tenant A hits
    hit = store.lookup("tenant_a", "m", toks, pool)
    assert hit is not None and hit[0] == 256
    pool.release_blocks(b_a, "req_3")

    # Evict Tenant A -> snapshot gone and block epochs bumped
    assert store.evict_tenant("tenant_a") == 1
    assert pool.evict_tenant("tenant_a") == 4
    assert store.lookup("tenant_a", "m", toks, pool) is None


def test_scheduler() -> None:
    sched = HybridScheduler(max_slots=2, chunk_align=2048, short_prompt_threshold=256, decode_steps_per_prefill_chunk=2)
    r_long = ScheduledRequest("r1", "t1", [1] * 4096, 16, SamplingConfig())
    r_short = ScheduledRequest("r2", "t1", [1] * 64, 16, SamplingConfig())
    sched.submit(r_long)
    sched.submit(r_short)
    # Short prompt admitted first and scheduled first
    mode, reqs = sched.next_turn()
    assert mode == "prefill" and reqs[0].req_id == "r2"
    r_short.prefill_pos = 64
    mode, reqs = sched.next_turn()
    assert mode == "decode" and reqs[0].req_id == "r2"
    mode, reqs = sched.next_turn()
    assert mode == "decode" and reqs[0].req_id == "r2"
    # After 2 decode turns, long prefill gets a turn
    mode, reqs = sched.next_turn()
    assert mode == "prefill" and reqs[0].req_id == "r1"


def test_mock_http_server() -> None:
    port = 18019
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/ttuser/work/nemochonk"
    proc = subprocess.Popen(
        [sys.executable, "-m", "ttmx.cli", "serve", "--adapter", "mock", "--port", str(port), "--max-seq-len", "4096"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("mock ttmx server did not become healthy")

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as r:
            m = json.loads(r.read().decode())
            assert m["data"][0]["max_model_len"] == 4096

        # Non-streaming request
        req_body = json.dumps({
            "messages": [{"role": "user", "content": "Hello ttmx"}],
            "max_tokens": 8,
            "temperature": 0.0,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json", "X-EMX-Tenant": "tenant_a"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            resp = json.loads(r.read().decode())
            assert len(resp["token_ids"]) == 8
            assert "cached_tokens" in resp["usage"]["prompt_tokens_details"]
            assert "host_loop_ms_per_cycle" in resp["timings"]

        # Streaming SSE request
        req_body2 = json.dumps({
            "messages": [{"role": "user", "content": "Hello ttmx stream"}],
            "max_tokens": 5,
            "stream": True,
        }).encode()
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=req_body2,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=5.0) as r:
            sse_text = r.read().decode()
            assert "data: [DONE]" in sse_text
            assert "chat.completion.chunk" in sse_text
    finally:
        proc.terminate()
        rc = proc.wait(timeout=15)
        assert rc == 0, f"expected clean SIGTERM exit 0, got {rc}"


if __name__ == "__main__":
    test_frozen_interfaces()
    test_kv_pool_and_tenant_isolation()
    test_scheduler()
    test_mock_http_server()
    print("ALL TTMX CPU UNIT & MOCK-SERVER TESTS PASSED")
