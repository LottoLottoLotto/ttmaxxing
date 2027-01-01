# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Cardless CPU test for ttmx.backend.baremetal (ctypes C-ABI + HTTP server auth & tenant eviction)."""
from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

from ttmx.api.server import InProcessEngine, TTMXHTTPServer
from ttmx.backend.baremetal import BaremetalCLibAdapter, BaremetalTokenizer
from ttmx.core.interfaces import INTERFACE_VERSION, DeviceGroup, SamplingConfig, StepCmd

_MOCK_C_SRC = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *packed_dir;
    const char *sim_path;
    uint32_t num_chips;
    uint32_t max_context;
    uint32_t pinned_expert_slots;
    uint32_t lru_expert_slots;
    uint8_t use_sim;
    uint8_t enable_dspark;
    int max_kv_slots;
} ling_engine_config_t;

typedef struct {
    double wall_ms;
    double tokens_per_sec;
    int cached_tokens;
    int computed_tokens;
    uint32_t aiclk_mhz;
    uint32_t expert_hits;
    uint32_t expert_misses;
    uint32_t reserved;
} ling_step_stats_t;

typedef struct {
    int last_tok;
    int32_t slot_len[8];
} mock_eng_t;

int ling_engine_create(const ling_engine_config_t *cfg, void **out) {
    if (!cfg || !out) return -1;
    mock_eng_t *e = (mock_eng_t *)calloc(1, sizeof(mock_eng_t));
    e->last_tok = 42;
    *out = e;
    return 0;
}

void ling_engine_destroy(void *e) { free(e); }
int ling_engine_reset(void *e) { if (e) ((mock_eng_t *)e)->last_tok = 42; return 0; }

int ling_engine_prefill(void *e, const int32_t *toks, size_t n, float *logits, size_t cap) {
    (void)logits; (void)cap;
    if (e && n > 0) ((mock_eng_t *)e)->last_tok = (toks[n - 1] + 1) % 256;
    return 0;
}

int ling_engine_prefill_cached(void *e, int slot, const int32_t *toks, int n, int save_after,
                               int *out_cached, ling_step_stats_t *out_stats) {
    mock_eng_t *me = (mock_eng_t *)e;
    if (!me || n <= 0) return -1;
    int c = (slot >= 0 && slot < 8 && me->slot_len[slot] > 0 && me->slot_len[slot] < n) ? me->slot_len[slot] : 0;
    if (out_cached) *out_cached = c;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->wall_ms = 0.5;
        out_stats->cached_tokens = c;
        out_stats->computed_tokens = n - c;
    }
    if (save_after && slot >= 0 && slot < 8) me->slot_len[slot] = n;
    me->last_tok = 100 + ((toks[n - 1] + 7) % 100);
    return me->last_tok;
}

int ling_engine_decode_step(void *e, int32_t tok, uint32_t pos, float *logits, size_t cap) {
    (void)e;
    if (!logits || cap < 256) return -1;
    for (size_t i = 0; i < cap; ++i) logits[i] = -10.0f;
    size_t target = (size_t)((tok + (int32_t)pos + 1) % 200) + 20;
    logits[target] = 10.0f;
    return 0;
}

int ling_engine_spec_step(void *e, int32_t tok, uint32_t pos, float conf,
                          int32_t *out_toks, size_t max_out, size_t *out_n) {
    (void)e; (void)conf;
    if (!out_toks || max_out < 3 || !out_n) return -1;
    out_toks[0] = 20 + ((tok + (int32_t)pos + 1) % 200);
    out_toks[1] = 20 + ((tok + (int32_t)pos + 2) % 200);
    out_toks[2] = 20 + ((tok + (int32_t)pos + 3) % 200);
    *out_n = 3;
    return 0;
}

int ling_engine_kv_clear_slot(void *e, int slot) {
    mock_eng_t *me = (mock_eng_t *)e;
    if (me && slot >= 0 && slot < 8) me->slot_len[slot] = 0;
    return 0;
}
"""


def _http(url: str, method: str = "GET", body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        return e.code, json.loads(raw) if raw else {}


_MOCK_HY41_SRC = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
typedef struct { const char *dir, *sim; uint32_t chips, ctx, a, b; uint8_t use_sim, spec; int slots; uint8_t bfp8_kv; } cfg_t;
typedef struct { double ms, tps; int cached, computed; uint32_t r[4]; } stats_t;
typedef struct { int n; int32_t h[100000]; } eng_t;
int hy41_engine_create(const cfg_t *c, void **o) { if (c->bfp8_kv) return -1; *o = calloc(1, sizeof(eng_t)); return 0; }
void hy41_engine_destroy(void *e) { free(e); }
int hy41_engine_reset(void *e) { ((eng_t *)e)->n = 0; return 0; }
int hy41_engine_kv_clear_slot(void *e, int s) { return hy41_engine_reset(e); }
int hy41_engine_prefill(void *e, const int32_t *t, size_t n, float *l, size_t c) { return -1; }
int hy41_engine_prefill_cached(void *v, int slot, const int32_t *t, int n, int save, int *cached, stats_t *st) {
    eng_t *e = v; int k = e->n < n ? e->n : 0;
    for (int i = 0; i < k; ++i) if (e->h[i] != t[i]) k = 0;
    for (int i = k; i < n; ++i) e->h[i] = t[i];
    e->n = n; *cached = k; st->ms = 1; st->cached = k; st->computed = n - k;
    return 1000 + n;
}
int hy41_engine_decode_step(void *v, int32_t t, uint32_t p, float *l, size_t c) { return -1; }
int hy41_engine_spec_step(void *v, int32_t t, uint32_t p, float conf, int32_t *o, size_t cap, size_t *n) {
    eng_t *e = v; if (p != (uint32_t)e->n || cap < 8) return -1;
    for (int i = 0; i < 8; ++i) o[i] = t + 1 + i;
    e->n += 8; *n = 8; return 0;
}
#ifdef SAVES_PROMPTS
typedef struct { float temp, top_p, min_p; int32_t top_k; uint64_t seed; } samp_t;
static uint64_t ram, scope_of[16]; static int len_of[16], n_saved;
void hy41_engine_set_kv_ram(void *e, uint64_t b) { ram = b; }
int hy41_engine_drop_saved(void *e, uint64_t s) {
    int k = 0;
    for (int i = 0; i < n_saved; ++i) if (scope_of[i] == s && len_of[i]) { len_of[i] = 0; ++k; }
    return k;
}
int hy41_engine_prompt(void *v, uint64_t s, int reuse, const int32_t *t, size_t n, const samp_t *p, int *cached, stats_t *st) {
    int k = 0;
    for (int i = 0; reuse && i < n_saved; ++i) if (scope_of[i] == s && len_of[i] > k && len_of[i] <= (int)n) k = len_of[i];
    scope_of[n_saved] = s; len_of[n_saved++] = (int)n;
    ((eng_t *)v)->n = (int)n; *cached = k; st->ms = 1; st->cached = k; st->computed = (int)n - k;
    return (int)(p->temp * 10 + 0.5f) * 100 + p->top_k;
}
int hy41_engine_next(void *v, int32_t t, uint32_t p, const samp_t *s, int draft, int32_t *o, size_t cap, size_t *n, int *drafted) {
    eng_t *e = v; if (p != (uint32_t)e->n || cap < 8 || ram != (uint64_t)2 << 30) return -1;
    *n = draft ? 3 : 1; *drafted = draft ? 5 : 0;
    for (size_t i = 0; i < *n; ++i) o[i] = t + 1 + (int)i;
    e->n += (int)*n; return 0;
}
#endif
"""


def _hy41_saves_prompts() -> None:
    """Tenants do not see each other's saved prompts, an eviction drops them, and the engine gets the sampling values."""
    with tempfile.TemporaryDirectory(prefix="ttmx_hy41_ram_test_") as td:
        src, so = Path(td) / "mock_hy41.c", Path(td) / "libmock_hy41_ram_regen.so"
        src.write_text(_MOCK_HY41_SRC, encoding="utf-8")
        subprocess.check_call(["gcc", "-DSAVES_PROMPTS", "-shared", "-fPIC", "-O2", str(src), "-o", str(so)])
        eng = InProcessEngine(BaremetalCLibAdapter(so, td, max_seq_len=16384, kv_ram_gb=2), total_slots=1, prefix_cache_gb=0.0)

        def ask(n: int, tenant: str, **kw: object) -> tuple[list[int], dict]:
            events = list(eng.generate(list(range(5, 5 + n)), 8, tenant_id=tenant, **kw))
            return [v for k, v in events if k == "tok"], next(v for k, v in events if k == "done")

        try:
            toks, done = ask(300, "a", temperature=0.7, top_k=40)
            assert toks == list(range(740, 748)), toks
            assert done["reused"] == 0 and done["drafted"] % 5 == 0 and done["drafted"] > 0, done
            assert ask(300, "a")[1]["reused"] == 300 and ask(400, "a")[1]["reused"] == 300
            assert ask(300, "b")[1]["reused"] == 0
            assert ask(400, "a", prefix_reuse=False)[1]["reused"] == 0
            assert eng.evict_tenant("a")[0] > 0 and ask(300, "a")[1]["reused"] == 0
            assert ask(300, "b")[1]["reused"] == 300
            assert ask(300, "b", spec_k=0)[1]["drafted"] == 0
        finally:
            eng.close()


def _hy41() -> None:
    """One sequence on the cards: chunks of a long prompt build on each other, and a lone user's answer is drafted."""
    with tempfile.TemporaryDirectory(prefix="ttmx_hy41_test_") as td:
        src, so = Path(td) / "mock_hy41.c", Path(td) / "libmock_hy41_regen.so"
        src.write_text(_MOCK_HY41_SRC, encoding="utf-8")
        subprocess.check_call(["gcc", "-shared", "-fPIC", "-O2", str(src), "-o", str(so)])
        adapter = BaremetalCLibAdapter(so, td, max_seq_len=16384)
        eng = InProcessEngine(adapter, total_slots=1, prefix_cache_gb=0.0)
        httpd = TTMXHTTPServer(("127.0.0.1", 0), eng, BaremetalTokenizer(), model_name="hy41-mock")
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            for n in (39, 4096, 9000):  # one call, exactly one block, three chunks
                body = json.dumps({"prompt_token_ids": [5 + i % 90 for i in range(n)], "max_tokens": 20}).encode("utf-8")
                st, resp = _http(f"http://127.0.0.1:{httpd.server_address[1]}/v1/completions", "POST", body, {"Content-Type": "application/json"})
                assert st == 200, resp
                want = " ".join(f"t{1000 + n + i}" for i in range(20))  # the first token shows how much context it saw
                assert resp["choices"][0]["text"] == want, (n, resp["choices"][0]["text"][:80])
        finally:
            httpd.shutdown()
            httpd.server_close()
            eng.close()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ttmx_bm_test_") as td:
        src = Path(td) / "mock_ling.c"
        so = Path(td) / "libmock_ling_regen.so"
        src.write_text(_MOCK_C_SRC, encoding="utf-8")
        subprocess.check_call(["gcc", "-shared", "-fPIC", "-O2", str(src), "-o", str(so)])

        adapter = BaremetalCLibAdapter(
            so,
            td,
            model_id="Ling-Mock-Baremetal",
            num_chips=4,
            max_seq_len=2048,
            enable_dspark=True,
            vocab_size=256,
        )
        assert adapter.interface_version == INTERFACE_VERSION == 3
        info = adapter.describe()
        assert info.model_id == "Ling-Mock-Baremetal" and info.has_mtp and info.max_draft_k == 5
        plan = adapter.plan_memory(DeviceGroup.p300x2(), max_seqs=1, max_ctx=2048)
        assert plan.free_margin_bytes_per_chip > 0

        t0, meta = adapter.prefill_chunk(0, [11, 22, 33], 0, (1,), SamplingConfig())
        assert t0 >= 100 and meta["cached_tokens"] == 0
        r_plain = adapter.decode_step(StepCmd(mode="plain", slot_ids=(0,), token_ids=(t0,), logical_pos=(3,)))
        assert len(r_plain.emitted_tokens[0]) == 1
        r_spec = adapter.decode_step(StepCmd(mode="mtp_verify", slot_ids=(0,), token_ids=(t0,), logical_pos=(3,)))
        assert len(r_spec.emitted_tokens[0]) == 3 and r_spec.accepted_counts == (2,)

        # Live loopback TTMXHTTPServer with API key enforcement & tenant eviction
        tok = BaremetalTokenizer()
        eng = InProcessEngine(adapter, total_slots=1, prefix_cache_gb=0.0)
        httpd = TTMXHTTPServer(("127.0.0.1", 0), eng, tok, model_name="Ling-Mock-Baremetal", api_key="secret-bm-key")
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # /health and /props stay open for emx readiness/capability probes
            st, h = _http(f"{base}/health")
            assert st == 200 and h["status"] == "ok"
            st, pr = _http(f"{base}/props")
            assert st == 200 and pr["total_slots"] == 1 and pr["modalities"]["vision"] is False

            st, _ = _http(f"{base}/v1/models")
            assert st == 401

            auth = {"Authorization": "Bearer secret-bm-key", "Content-Type": "application/json", "X-EMX-Tenant": "team-alpha"}
            st, m = _http(f"{base}/v1/models", headers=auth)
            assert st == 200 and m["data"][0]["id"] == "Ling-Mock-Baremetal"

            chat_body = json.dumps({
                "model": "Ling-Mock-Baremetal",
                "messages": [{"role": "user", "content": "hello baremetal"}],
                "max_tokens": 4,
            }).encode("utf-8")
            st, resp = _http(f"{base}/v1/chat/completions", method="POST", body=chat_body, headers=auth)
            assert st == 200 and resp["choices"][0]["message"]["content"]

            msg_body = json.dumps({
                "model": "Ling-Mock-Baremetal",
                "messages": [{"role": "user", "content": "hello anthropic"}],
                "max_tokens": 4,
            }).encode("utf-8")
            st, mresp = _http(f"{base}/v1/messages", method="POST", body=msg_body, headers=auth)
            assert st == 200 and mresp["type"] == "message" and mresp["content"][0]["text"]

            st, ev = _http(f"{base}/admin/tenants/team-alpha/evict", method="POST", body=b"", headers={"Authorization": "Bearer secret-bm-key"})
            assert st == 200 and ev["tenant"] == "team-alpha"
        finally:
            httpd.shutdown()
            httpd.server_close()
            eng.close()
    _hy41()
    _hy41_saves_prompts()
    print("BAREMETAL BACKEND CPU TEST PASSED")


if __name__ == "__main__":
    main()
