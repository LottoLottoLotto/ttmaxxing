# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit, registry, import-lint, and fake-backend HTTP/emx contract tests."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from ttmx.check_model import check_model
from ttmx.core.interfaces import CollectivePlan, DeviceGroup, INTERFACE_VERSION, SamplingConfig, WeightShardPlan
from ttmx.core.kv_pool import KVBlockPool
from ttmx.core.registry import ModelManifest, default_registry
from ttmx.core.scheduler import HybridScheduler, PrefillTurns, ScheduledRequest
from ttmx.models.nemochonk.chunks import CHUNKS, PREFILL_TOKENS_PER_S
from ttmx.tests.test_import_lint import check_imports


def test_import_lint() -> None:
    v = check_imports()
    assert not v, f"Import lint violations: {v}"


def test_registry_and_version_check() -> None:
    reg = default_registry()
    m = reg.get("nemochonk")
    assert m.interface_version == INTERFACE_VERSION
    assert m.supported_chips == (4,)
    assert "safetensors" in m.formats
    assert m.recurrent_state and m.spec_decode and not m.vision
    assert m.default_sampling == SamplingConfig(temperature=0.0, top_p=1.0, top_k=0, min_p=0.005)

    # Interface version mismatch must be refused loudly
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "model.toml"
        bad.write_text(
            '[model]\nname="bad"\narch="x"\ninterface_version=999\nadapter="a:B"\ntokenizer="a:C"\n'
            'supported_chips=[1]\nformats=["safetensors"]\n[capabilities]\nmax_ctx=1024\n',
            encoding="utf-8",
        )
        try:
            ModelManifest.from_toml(bad)
            raise RuntimeError("expected ValueError on interface_version mismatch")
        except ValueError:
            pass

    rep = check_model("nemochonk", mode="fake")
    assert rep["all_pass"], f"check_model fake failed: {rep}"


def test_frozen_interfaces() -> None:
    dg = DeviceGroup.p300x2()
    assert dg.n_chips == 4 and dg.mesh_shape == (1, 4)
    for n in (1, 2, 3, 4, 8):
        sp = WeightShardPlan(n_chips=n)
        tiles = [sp.tile_range(96, r) for r in range(n)]
        assert tiles[0][0] == 0 and tiles[-1][1] == 96
        for i in range(n - 1):
            assert tiles[i][1] == tiles[i + 1][0]
    cp = CollectivePlan.default_ring(4)
    assert cp.num_links_for_bytes(12_288) == 1
    assert cp.num_links_for_bytes(4_194_304) == 2


def test_kv_pool_and_scheduler() -> None:
    pool = KVBlockPool(num_blocks=32, block_size=64, assert_ownership=True)
    b_a = pool.alloc_blocks(4, "tenant_a", "req_1")
    b_b = pool.alloc_blocks(4, "tenant_b", "req_2")
    t_a = pool.pad_block_table(b_a, 8)
    t_b = pool.pad_block_table(b_b, 8)
    pool.assert_valid_step({"req_1": ("tenant_a", t_a, 4), "req_2": ("tenant_b", t_b, 4)})
    try:
        pool.assert_valid_step({"req_1": ("tenant_b", t_a, 4)})
        raise RuntimeError("expected AssertionError")
    except AssertionError:
        pass

    pool.release_blocks(b_a, "req_3")
    assert pool.num_free_blocks == 31 - 8, "only the request that uses a block gives it back"
    pool.hold_blocks(b_a[:2])
    pool.release_blocks(b_a, "req_1")
    pool.release_blocks(b_a, "req_1")
    assert pool.num_free_blocks == 31 - 6 and not set(b_a[:2]) & set(pool.alloc_blocks(25, "tenant_c", "req_4"))
    pool.release_held_blocks(b_a[:2])
    assert pool.num_free_blocks == 2 and pool.evict_tenant("tenant_a") == 2

    sched = HybridScheduler(PrefillTurns(CHUNKS, PREFILL_TOKENS_PER_S), max_slots=2, short_prompt_threshold=256, decode_steps_per_prefill_chunk=2)
    r_long = ScheduledRequest("r1", "t1", [1] * 4096, 16, SamplingConfig())
    r_short = ScheduledRequest("r2", "t1", [1] * 64, 16, SamplingConfig())
    sched.submit(r_long)
    sched.submit(r_short)
    mode, reqs = sched.next_turn()
    assert mode == "prefill" and reqs[0].req_id == "r2"


def test_fake_backend_http_and_emx_contract() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    env["TTMX_API_KEY"] = "test-secret-key"
    proc = subprocess.Popen(
        [sys.executable, "-m", "ttmx.cli", "serve", "--backend", "fake", "--model", "nemochonk", "--port", str(port), "--max-seq-len", "4096"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=60.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("fake ttmx server did not become healthy")

        # /props discovery (emx slots + vision)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=60.0) as r:
            props = json.loads(r.read().decode())
            assert props["total_slots"] == 1 and props["modalities"]["vision"] is False

        # Auth enforced on /v1/models
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=60.0)
            raise RuntimeError("expected 401 without Bearer token")
        except urllib.error.HTTPError as e:
            assert e.code == 401

        auth_hdr = {"Authorization": "Bearer test-secret-key", "Content-Type": "application/json"}
        req_m = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers=auth_hdr)
        with urllib.request.urlopen(req_m, timeout=60.0) as r:
            m = json.loads(r.read().decode())
            assert m["data"][0]["max_model_len"] == 4096

        # /v1/chat/completions + /v1/completions + SSE
        req_c = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 6}).encode(),
            headers=auth_hdr,
        )
        with urllib.request.urlopen(req_c, timeout=60.0) as r:
            resp = json.loads(r.read().decode())
            assert len(resp["token_ids"]) == 6
            assert "cached_tokens" in resp["usage"]["prompt_tokens_details"]

        req_t = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps({"prompt": "Hello world", "max_tokens": 4}).encode(),
            headers=auth_hdr,
        )
        with urllib.request.urlopen(req_t, timeout=60.0) as r:
            resp2 = json.loads(r.read().decode())
            assert resp2["object"] == "text_completion" and len(resp2["token_ids"]) == 4
    finally:
        proc.terminate()
        assert proc.wait(timeout=60.0) == 0


if __name__ == "__main__":
    test_import_lint()
    test_registry_and_version_check()
    test_frozen_interfaces()
    test_kv_pool_and_scheduler()
    test_fake_backend_http_and_emx_contract()
    print("ALL TTMX MODULAR + IMPORT-LINT + FAKE-BACKEND + EMX-CONTRACT CPU TESTS PASSED")
