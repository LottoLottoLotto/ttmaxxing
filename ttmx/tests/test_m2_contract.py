# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""M2 CPU/fake-backend contract test suite (zero card access).

Verifies:
  1. /health, /props (total_slots, modalities.vision), /v1/models (max_model_len)
  2. TTMX_API_KEY auth (Authorization: Bearer and x-api-key; 401 when missing/wrong)
  3. Multi-dialect APIs:
     - OpenAI /v1/chat/completions (non-stream + SSE stream, prompt_tokens_details.cached_tokens)
     - OpenAI /v1/completions
     - Anthropic /v1/messages (non-stream + SSE stream, cache_read_input_tokens)
     - OpenAI /v1/responses (input_tokens_details.cached_tokens)
  4. Prefix reuse (2048+512, 4096+256) with cached_tokens > 0 and exact continuation
  5. Tenant isolation (X-EMX-Tenant: tenant_a vs tenant_b -> 0 cross-tenant hits;
     POST /admin/tenants/tenant_a/evict scrubs snapshots and idle KV blocks)
  6. 20 mid-stream client aborts -> 0 leaked KV blocks and 0 leaked slots
"""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple

from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.fake import FakeModelAdapter, FakeTokenizer


def _http_req(
    port: int,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _http_stream(
    port: int,
    path: str,
    body: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, str]:
    data = json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        return resp.status, resp.read().decode("utf-8")


def main() -> int:
    api_key = "test-secret-m2-key"
    adapter = FakeModelAdapter(max_seq_len=8192, model_id="Fake-M2-Model")
    tok = FakeTokenizer()
    engine = InProcessEngine(adapter, total_slots=1)
    srv = TTMXHTTPServer(("127.0.0.1", 0), engine, tok, model_name="Fake-M2-Model", api_key=api_key)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    bearer = {"Authorization": f"Bearer {api_key}"}
    xkey = {"x-api-key": api_key}

    try:
        # 1. /health, /props, /v1/models (auth + no-auth)
        st, h = _http_req(port, "GET", "/health")
        assert st == 200 and h["status"] == "ok" and h["max_seq_len"] == 8192, h
        st, p = _http_req(port, "GET", "/props")
        assert st == 200 and p["total_slots"] == 1 and p["modalities"]["vision"] is False, p
        st, _ = _http_req(port, "GET", "/v1/models")
        assert st == 401, f"expected 401 without key, got {st}"
        st, m = _http_req(port, "GET", "/v1/models", headers=bearer)
        assert st == 200 and m["data"][0]["max_model_len"] == 8192, m
        st, m2 = _http_req(port, "GET", "/v1/models", headers=xkey)
        assert st == 200 and m2["data"][0]["id"] == "Fake-M2-Model", m2

        # Baseline admin status
        for path in ("/slots", "/admin/status"):
            st, _ = _http_req(port, "GET", path)
            assert st == 401, f"expected 401 on {path} without key, got {st}"
        st, adm0 = _http_req(port, "GET", "/admin/status", headers=bearer)
        assert st == 200 and adm0["active_slots"] == 0 and adm0["free_slots"] == 1, adm0
        init_free_blocks = adm0["kv_blocks_free"]
        assert init_free_blocks > 0, adm0

        # 2. OpenAI /v1/chat/completions (non-stream + stream) + /v1/completions
        st, r = _http_req(
            port, "POST", "/v1/chat/completions",
            {"model": "Fake-M2-Model", "messages": [{"role": "user", "content": "Hello M2"}], "max_tokens": 8},
            headers=bearer,
        )
        assert st == 200 and r["usage"]["completion_tokens"] == 8, r
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, r

        st, sse = _http_stream(
            port, "/v1/chat/completions",
            {"model": "Fake-M2-Model", "messages": [{"role": "user", "content": "Hello M2"}], "max_tokens": 6, "stream": True},
            headers=bearer,
        )
        assert st == 200 and "data: [DONE]" in sse and "chat.completion.chunk" in sse, sse[:200]

        st, rc = _http_req(
            port, "POST", "/v1/completions",
            {"model": "Fake-M2-Model", "prompt": "Complete this", "max_tokens": 6},
            headers=bearer,
        )
        assert st == 200 and rc["object"] == "text_completion" and rc["usage"]["completion_tokens"] == 6, rc

        # 3. Anthropic /v1/messages (non-stream + stream) with x-api-key
        st, am = _http_req(
            port, "POST", "/v1/messages",
            {"model": "Fake-M2-Model", "system": "Be brief.", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6},
            headers=xkey,
        )
        assert st == 200 and am["type"] == "message" and am["usage"]["output_tokens"] == 6, am
        assert "cache_read_input_tokens" in am["usage"], am

        st, am_sse = _http_stream(
            port, "/v1/messages",
            {"model": "Fake-M2-Model", "messages": [{"role": "user", "content": "Stream hi"}], "max_tokens": 6, "stream": True},
            headers=xkey,
        )
        assert st == 200 and "event: message_start" in am_sse and "event: message_stop" in am_sse, am_sse[:300]

        # 4. OpenAI /v1/responses
        st, resp = _http_req(
            port, "POST", "/v1/responses",
            {"model": "Fake-M2-Model", "instructions": "Be brief.", "input": "Ping", "max_output_tokens": 6},
            headers=bearer,
        )
        assert st == 200 and resp["object"] == "response" and resp["status"] == "completed", resp
        assert resp["usage"]["output_tokens"] == 6 and "cached_tokens" in resp["usage"]["input_tokens_details"], resp

        # 5. Prefix reuse (2048+512, 4096+256) + tenant isolation
        for prefix_len, suffix_len in ((2048, 512), (4096, 256)):
            p_base = [100 + (i % 150) for i in range(prefix_len)]
            p_full = p_base + [200 + (i % 50) for i in range(suffix_len)]

            # Fresh baseline (prefix_reuse=False)
            st, r_fresh = _http_req(
                port, "POST", "/v1/chat/completions",
                {"prompt_token_ids": p_full, "max_tokens": 16, "prefix_reuse": False},
                headers={**bearer, "X-EMX-Tenant": "tenant_a"},
            )
            assert st == 200 and r_fresh["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, r_fresh

            # Prime prefix for tenant_a
            st, r_prime = _http_req(
                port, "POST", "/v1/chat/completions",
                {"prompt_token_ids": p_base, "max_tokens": 4, "prefix_reuse": True},
                headers={**bearer, "X-EMX-Tenant": "tenant_a"},
            )
            assert st == 200, r_prime

            # Reuse by tenant_a -> cached_tokens == prefix_len, identical token_ids
            st, r_hit = _http_req(
                port, "POST", "/v1/chat/completions",
                {"prompt_token_ids": p_full, "max_tokens": 16, "prefix_reuse": True},
                headers={**bearer, "X-EMX-Tenant": "tenant_a"},
            )
            assert st == 200 and r_hit["usage"]["prompt_tokens_details"]["cached_tokens"] == prefix_len, r_hit
            assert r_hit["token_ids"] == r_fresh["token_ids"], "prefix reuse tokens diverged from fresh"

            # Re-prime tenant_a, then query same prefix as tenant_b -> MUST be 0 cached_tokens!
            _http_req(
                port, "POST", "/v1/chat/completions",
                {"prompt_token_ids": p_base, "max_tokens": 4, "prefix_reuse": True},
                headers={**bearer, "X-EMX-Tenant": "tenant_a"},
            )
            st, r_b = _http_req(
                port, "POST", "/v1/chat/completions",
                {"prompt_token_ids": p_full, "max_tokens": 4, "prefix_reuse": True},
                headers={**bearer, "X-EMX-Tenant": "tenant_b"},
            )
            assert st == 200 and r_b["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, r_b

        # Explicit tenant eviction
        _http_req(
            port, "POST", "/v1/chat/completions",
            {"prompt_token_ids": [100 + (i % 50) for i in range(2100)], "max_tokens": 4, "prefix_reuse": True},
            headers={**bearer, "X-EMX-Tenant": "tenant_evict"},
        )
        for hdrs in (None, {"Authorization": "Bearer wrong"}):
            st, _ = _http_req(port, "POST", "/admin/tenants/tenant_evict/evict", headers=hdrs)
            assert st == 401, f"expected 401 on evict without the key, got {st}"
        # The snapshot is still there: the refused calls evicted nothing
        st, ev = _http_req(port, "POST", "/admin/tenants/tenant_evict/evict", headers=xkey)
        assert st == 200 and ev["evicted_snapshots"] == 1, ev

        # 6. 20 mid-stream client aborts -> 0 leaked KV blocks, 0 leaked slots
        for i in range(20):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60.0)
            payload = json.dumps({
                "model": "Fake-M2-Model",
                "prompt_token_ids": [100 + ((i + j) % 80) for j in range(128)],
                "max_tokens": 256,
                "stream": True,
            })
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Content-Type": "application/json", **bearer},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            # Read just a few bytes of the first SSE chunk, then abruptly close TCP socket
            _ = resp.read(64)
            conn.close()

        # Give server handler threads a moment to observe BrokenPipe and run finally:
        deadline = time.monotonic() + 60.0
        adm_end: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            st, adm_end = _http_req(port, "GET", "/admin/status", headers=bearer)
            if adm_end.get("active_slots") == 0 and adm_end.get("kv_blocks_free") == init_free_blocks:
                break
            time.sleep(0.05)

        assert adm_end["active_slots"] == 0 and adm_end["free_slots"] == 1, adm_end
        assert adm_end["kv_blocks_free"] == init_free_blocks, (
            f"KV block leak after 20 aborts: {adm_end['kv_blocks_free']} != {init_free_blocks}"
        )

        print("M2 CPU/FAKE CONTRACT TEST PASS (auth, /props, /v1/models, chat, completions, messages, responses, prefix reuse, tenant isolation, evict, 20-abort leak=0)")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
