# TTMaxxing (`ttmx`) Architecture

## 1. Design Goals
TTMaxxing (`ttmx`) is a Tenstorrent-native, Apache-2.0 inference engine designed for large multi-chip Blackhole models (**NemoChonk-Nano-95B**, **DeepSeek-V4.1-Flash-1214**, **Muse-Glimmer-1.5-30B**) and managed by **`LottoLottoLotto/endpointmaxxing` (`emx`)**.

Core invariants:
- **Zero vLLM runtime dependency:** thin host loop (`12–17 µs/cycle` `[measured]` on 4-chip NemoChonk vs `~2.2 ms/step` `[reported]` in vLLM).
- **Strict one-way package boundaries** (mechanically enforced by `ttmx/tests/test_import_lint.py`).
- **Five frozen `N`-chip interfaces (`INTERFACE_VERSION = 1`)** in `ttmx/core/interfaces.py`.
- **Single source of truth per model & shared layer library:** models compose reusable blocks from `ttmx/blocks/` and declare capabilities in `ttmx/models/<name>/model.toml`.

## 2. Package Layout & Dependency Direction

```text
ttmx/api/       -->  ttmx/core/        (NO imports of ttnn, torch, backend, blocks, or models)
ttmx/models/*   -->  ttmx/core/, ttmx/blocks/, ttmx/backend/, ttmx/tiers/
ttmx/blocks/    -->  ttmx/kernels/, ttmx/backend/ttnn/
ttmx/backend/   -->  ttnn (backend/ttnn) OR pure Python (backend/fake)
```

| Package | Responsibility |
|---|---|
| `ttmx/core/` | Frozen `N`-chip interfaces (`DeviceGroup`, `ChipGeometry`, `WeightShardPlan`, `CollectivePlan`, `TTModelAdapter`, `StepCmd`/`StepResult`), `ModelRegistry` (`model.toml` + `interface_version` check), `KVBlockPool` (sentinel block `0`, tenant isolation, always-on ownership asserts), `SnapshotStore` (2,048-aligned), `HybridScheduler`. Zero `ttnn`/`torch` imports. |
| `ttmx/api/` | HTTP/1.1 server (`/health`, `/props`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/slots`, `/metrics`, optional `TTMX_API_KEY` Bearer auth & proposed `emx` extensions) + Strata stdin/stdout engine protocol (`api/protocol.py`). |
| `ttmx/backend/ttnn/` | Owns the pinned `tt-metal` image digest (`pin.py`), `DeviceSession` (zero-allocation-under-trace guard, `capture_trace` in `try/finally`), and `ChipLockManager` (`lock: emx` vs standalone `flock(2)`). |
| `ttmx/backend/fake/` | Pure-CPU `FakeModelAdapter` + `FakeTokenizer` so core, scheduler, API, and `emx` contract tests run in `< 2 s` with zero cards. |
| `ttmx/blocks/` | Shared reusable Tenstorrent layer library (`gdp`, `dsa`, `moe`, `wide_norm`, `mtp`, `sampling`). |
| `ttmx/kernels/` | Custom Tensix C++ kernels with DM-RISC `<= 256 B` stack preflight metadata (`preflight_check.py`) and staged S1/S2/S3 tests. |
| `ttmx/tiers/` | Hybrid execution tiers for models larger than card DRAM: `CpuExpertTier` (host AVX-512/AVX2 MXFP4) and `EngramTier` (NVMe n-gram tables). |
| `ttmx/models/<name>/` | Self-contained model plugin: `model.toml`, `loader.py`, `adapter.py`. |

## 3. `endpointmaxxing` (`emx`) Integration
`deploy/emx/ttmx.yaml` implements `spec: emx.engine/v1`:
- Foreground Docker container (`--rm --init --name emx-{instance} --publish 127.0.0.1:{port}:8000`) running `ttmx.cli serve --in-process`.
- `accelerator: {kind: tenstorrent, devices: 4, lock: emx, reset_on_kill: true}` (`TTMX_LOCK_MODE=emx` skips self-locking because `emx` passes inherited `flock(2)` FDs).
- `stop_signal: SIGTERM`, `stop_timeout: 60s`: `ttmx` releases all traces and closes the mesh in `~3–5 s` `[measured]`, avoiding `emx`'s `SIGKILL` fallback.
- Discovery: `GET /health` (`200` only when ready), `GET /v1/models` (`data.0.max_model_len`), `GET /props` (`total_slots`, `modalities.vision`), `api_key_env: TTMX_API_KEY`.
