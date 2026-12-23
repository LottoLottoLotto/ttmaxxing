# TTMaxxing (`ttmx`) Architecture

## 1. Design Goals
TTMaxxing (`ttmx`) is a Tenstorrent-native, Apache-2.0 inference engine designed for large multi-chip Blackhole models (starting with **NemoChonk-Nano-95B**, with **DeepSeek-V4.1-Flash-1214** parked until NemoChonk M3 is complete) and managed by **`LottoLottoLotto/endpointmaxxing` (`emx`)**.

Core invariants:
- **Purpose-built Tenstorrent engine (no vLLM fork required):** multi-chip TP=4/N-chip control, native recurrent state (GDP/conv) and adaptive MTP speculation without upstream forks, CPU/NVMe tiering, and direct session/snapshot control (host-loop overhead is `13–19 µs/cycle` `[measured]` vs `0.45–0.49 ms/cycle` / `~3%` `[measured on P150 Qwen4 r7.2]` in vLLM — the motivation for `ttmx` is architectural control, not host-loop overhead).
- **Strict one-way package boundaries** (mechanically enforced by `ttmx/tests/test_import_lint.py`).
- **Five frozen `N`-chip interfaces (`INTERFACE_VERSION = 1`)** in `ttmx/core/interfaces.py`.
- **Single source of truth per model:** model plugins declare capabilities in `ttmx/models/<name>/model.toml`.

## 2. Package Layout & Current Implementation Status (M2)

```text
ttmx/api/       -->  ttmx/core/        (NO imports of ttnn, torch, backend, blocks, or models)
ttmx/models/*   -->  ttmx/core/, ttmx/blocks/, ttmx/backend/
ttmx/blocks/    -->  nemochonk_tt/*    (lazy re-exports today; physical migration scheduled after P1 pin trial)
ttmx/backend/   -->  ttnn (backend/ttnn) OR pure Python (backend/fake)
```

| Package | Current Status (M2) |
|---|---|
| `ttmx/core/` | **Active on served path:** `TTModelAdapter`, `StepCmd`/`StepResult`, `ModelRegistry`, `PrefixStore` (saved prompt prefixes per tenant), `KVBlockPool` (**host-side epoch/ownership bookkeeping only today** — `NemoChonkAdapter` uses a contiguous device KV buffer; true device-level paged block ownership and device block zeroing with readback gate are M3). **Defined & unit-tested, unused on served path until M3:** `HybridScheduler` / `plan_step`, `WeightShardPlan`, `CollectivePlan`, `planner` (MCKP), `eval_stats`. Zero `ttnn`/`torch` imports. |
| `ttmx/api/` | **Active on served path:** HTTP/1.1 server (`/health`, `/props`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`, `/slots`, `/admin/status`, `/admin/tenants/*/evict`, `/metrics` split queue/prefill/decode, strict `400` on unsupported params, `TTMX_API_KEY` Bearer & `x-api-key`) + Strata stdin/stdout protocol (`api/protocol.py`). |
| `ttmx/backend/ttnn/` | **Active on served path:** pinned `tt-metal` image digest (`pin.py`), `DeviceSession` (zero-allocation-under-trace guard, `capture_trace` in `try/finally`), and `ChipLockManager` (`lock: emx` vs standalone `flock(2)`). |
| `ttmx/backend/fake/` | **Active in CPU CI:** deterministic hash-of-history token oracle + per-KV-slot chained-hash canary + `hold()`/`release()` barrier gate + `FakeTokenizer` (runs all CPU suites in `< 2 s` with 0 cards). |
| `ttmx/blocks/` | **Wrapper / alias table today:** lazy re-exports of verified layer modules in `nemochonk_tt/` (`gdp`, `dsa`, `moe`, `wide_norm`, `mtp`, `sampling`). Physical migration of shared blocks & kernels under `ttmx/blocks/` + `ttmx/kernels/` (and removal of `nemochonk_tt/ttmx_adapter.py` and `server/app.py`) is deferred until right after the P1 candidate `tt-metal` pin trial, gated by M1 gate + 276-length sweep + `verify == plain`. |
| `ttmx/kernels/` | **Stub today** — custom Tensix C++ kernels currently live in `nemochonk_tt/kernels/` and are checked by `preflight_check.py`. Moves here post-P1. |
| `ttmx/tiers/` | **Stub today (parked until M4/M5, after NemoChonk M3)** — will hold `CpuExpertTier` and `EngramTier` for models larger than card DRAM. |
| `ttmx/models/nemochonk/` | **Active on served path:** `model.toml`, `loader.py`, `adapter.py` (`NemoChonkAdapter`). |

## 3. `endpointmaxxing` (`emx`) Integration
`deploy/emx/ttmx.yaml` implements `spec: emx.engine/v1` (with `deploy/emx/ttmx-cand.yaml` for side-by-side P1 candidate-pin evaluation):
- Foreground Docker container (`--rm --init --name emx-{instance} --publish 127.0.0.1:{port}:8000`) running `ttmx.cli serve --in-process`.
- `accelerator: {kind: tenstorrent, devices: 4, lock: emx, reset_on_kill: true}` (`TTMX_LOCK_MODE=emx` skips self-locking because `emx` passes inherited `flock(2)` FDs).
- `stop_signal: SIGTERM`, `stop_timeout: 60s`: `ttmx` releases all traces and closes the mesh in `~2.0 s` `[measured]`, avoiding `emx`'s `SIGKILL` fallback.
- Discovery: `GET /health` (`200` only when ready), `GET /v1/models` (`data.0.max_model_len`), `GET /props` (`total_slots`, `modalities.vision`), `api_key_env: TTMX_API_KEY`.
