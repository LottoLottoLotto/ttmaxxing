# TTMaxxing (`ttmx`) Engine & NemoChonk Concurrency Plan

**Status:** PLAN — awaiting reviewer sign-off before building M1 (CPU-only, zero card access taken).
**Replaces:** `VLLM_PORT_PLAN.md` (removed; Lotto's direction is our own Tenstorrent-specific native engine `ttmx`, not a vLLM port. `VLLM_PLUGIN_FEASIBILITY.md` Section 5 remains as a historical record of Lotto's P150 vLLM forks.)
**Design sources:** `handoff/ref/native_engine__NATIVE_ENGINE_DESIGN.md` (Apache-2.0, CLI `ttmx`, designed for `N` chips) and `handoff/ref/ttbundles__CONTRACT.md`.
**Repo & publishing rule:** All work is local under `/home/ttuser/work/nemochonk/` (new `ttmx/` package + `nemochonk_tt/ttmx_adapter.py`). Nothing pushed, no forks/PRs, no uploads. All new files carry `SPDX-FileCopyrightText: © 2026 Lottolabs` + `SPDX-License-Identifier: Apache-2.0` and zero internal paths/secrets. Our existing `server/app.py` remains untouched as the reference baseline until M1 passes.

---

## 1. Architecture & How Existing NemoChonk Runtime Plugs Into `ttmx`

Following `NATIVE_ENGINE_DESIGN.md` §3 & §9, we build **Stage A (`ttmaxxing-core` in Python + `backends/ttnn/`)** with the five `N`-chip interfaces frozen from day 1, and make **NemoChonk-Nano-95B-A7B-Preview on 4× Blackhole (`2× p300c`)** the **first model behind `ttmx`**:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 4: emx Adapter (`ttmx/adapters/emx/nemochonk-p300x2.yaml`)        │
│  • spec: emx.engine/v1, flock(2) FD inheritance, X-EMX-Tenant, /admin/* │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 3: Standalone Server & CLI (`ttmx/server.py`, `ttmx/cli.py`)      │
│  • FastAPI/uvicorn OpenAI HTTP/UDS (/v1/chat/completions, /v1/models,   │
│    /v1/sessions, /health, /metrics, /admin/*)                           │
│  • Off-critical-path streamer thread: FastTekkenV15 incremental decode, │
│    stop strings, [THINK]...[/THINK] & [TOOL_CALLS] parser, SSE writer   │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Model Adapter (`nemochonk_tt/ttmx_adapter.py: NemoChonkAdapter`)│
│  • Implements TTModelAdapter (§3) wrapping our verified runtime:        │
│    NemoChonkModelTT + prefill_chunked + NemoChonkSpecRunner +           │
│    DeviceSession + nemochonk_shard_minp.cpp + FastTekkenV15             │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Core Runtime (`ttmx/core/`)                                    │
│  • DeviceGroup(N) & ChipGeometry   • WeightShardPlan(N) & CollectivePlan│
│  • Tenant-Isolated KV Block Pool   • 2048-Aligned Snapshot/Session Store│
│  • Native Hybrid Scheduler (~300 LOC, K-interleave, short-prompt fast)  │
│  • StepCmd / StepResult Wire Struct + Unified Exact Sampler Dispatch    │
└─────────────────────────────────────────────────────────────────────────┘
```

### Mapping Existing NemoChonk Components to `TTModelAdapter` (`NATIVE_ENGINE_DESIGN.md` §3)

| `TTModelAdapter` Method (§3) | Existing NemoChonk Component Wrapped | Exact Behavior |
|---|---|---|
| **`describe() -> ModelInfo`** | `params.json` + `NemoChonkModelTT` | `vocab_size=262144`, `max_ctx=131072`, `kv_block_size=64`, `n_kv_layers=8` (DSA) + `1` (MTP co-paged), `has_mtp=True` (`K ∈ {1, 3}`), `has_vision=False` (text-only), `dram_weights_gib=99.6` (`24.9/chip` @ `N=4`). |
| **`plan_memory(N, max_seqs, max_ctx) -> MemoryPlan`** | `NemoChonkModelTT` + `HARDWARE.md` | Computes exact per-chip DRAM budget: weights (`99.6/N` GiB) + per-slot GDP `S` & `conv_packed` (`49.5 MiB/slot/chip`) + co-paged KV (`128 KB/block` DSA KV + `128 KB/block` DSA indexer-K FP32 + `32 KB/block` MTP KV = `288 KB/block/chip`) + trace region (`512 MiB`). Refuses configs that exceed `31.0 GiB/chip` allocatable. |
| **`prefill_chunk(slot, token_ids, pos, block_table, snapshot_cb?) -> Logits`** | `nemochonk_tt/prefill.py` (`prefill_chunked`) | Runs our verified P3 prefill (`2,040 tok/s` 8K / `1,890 tok/s` 32K, `C=4096`/`2048`, `aligned_wy_split=True`) writing DSA K/V, DSA indexer-K, and MTP K/V directly into the engine's tenant-owned `block_table` (zero KV D2H). Invokes `snapshot_cb(boundary_pos, state_payload)` at every completed 2,048-token boundary. |
| **`decode_step(active_slots[], step_cmd) -> StepResult`** | `nemochonk_tt/traced_runner.py` + `spec_runner.py` + `nemochonk_shard_minp.cpp` | Dispatches traced `B=1` plain (`19.54 ms`), traced `B=1` MTP-3 adaptive-K (`verify_m2`/`verify_m4` + exact rollback + `min_p` rejection sampling), or (in M3) batched `B=2/4/8` traced decode. Returns tiny `StepResult` (`[accepted_count, tok_ids[], next_k]` per slot); falls back to read-only FP32 host logits only when `logprobs`/grammar/bias is requested. |
| **`draft_step(active_slots[], tokens, pos, block_table) -> DraftOut`** | `nemochonk_tt/mtp.py` (`MTPHeadTT`) | Runs traced MTP head (`K=1` or `K=3` adaptive) reading/writing the slot's co-paged MTP KV blocks (`block_table`). |
| **`capture_state(slot)` / `restore_state(slot, snap)`** | `NemoChonkSpecRunner` / `gdp.py` | Captures/restores slot `slot`'s 32-layer GDP `S` (`48.0 MiB/chip`) + `conv_packed` (`1.5 MiB/chip`) + MTP hidden (`12 KB`) to/from pinned/host RAM (`~8.4 ms` H2D restore at `23.5 GB/s`, `~26 ms` D2H capture only at snapshot publish). |
| **`encode_images(images)`** | No-op (`has_vision=False`) | Returns `NotImplementedError` cleanly (text-only scope; slot reserved for future multimodal models). |
| **`release_traces()` / `reset_slot(slot)`** | `nemochonk_tt/lifecycle.py` (`DeviceSession`) | `release_traces()` unwinds every captured trace via `DeviceSession` before `close_mesh_device`; `reset_slot(slot)` zeroes slot `slot`'s GDP `S` and `conv_packed` in-place (zero device allocation). |

---

## 2. The Five Frozen Interfaces (`NATIVE_ENGINE_DESIGN.md` §10)

Frozen in `ttmx/core/interfaces.py` before writing M1 so future `N`-chip ports (`Qwen4-35B/27B`, `Qwen3.8-Flash-Next`) and a future bare-metal decode backend (`backends/baremetal/`) plug in with zero core redesign:

1. **`DeviceGroup` & `ChipGeometry`** (`ttmx/core/device_group.py`):
   - `ChipGeometry`: `arch` (`blackhole`/`wormhole`), `dram_bytes` (`34.18e9` usable / `33.29e9` allocatable), `dram_channels` (`8`), `worker_grid` (`11×10` on p300c).
   - `DeviceGroup`: `chip_ids: tuple[int, ...]`, `n_chips: int`, `mesh_shape: tuple[int, int]` (`(1, 4)` on `2× p300c`), `interconnect: Literal["eth_ring", "pcie_p2p", "host_bounce"]`, `lock_fds: tuple[int, ...]` (inherited from `emx` or acquired by `ttmx`). Partitions heterogeneous cards into homogeneous pools.
2. **`WeightShardPlan(N)`** (`ttmx/core/sharding.py`):
   - Dynamic per-rank `[tile_start, tile_end)` slicing (`ceil(T / N)` tiles per chip, never hardcoding `N=4` or `T % N == 0`) from a single canonical checkpoint. Maps NemoChonk's TP=4 layout (`n_heads=32 -> 8/chip`, `gdp_v_heads=24 -> 6/chip`, `moe_inter=4096 -> 1024/chip`, `n_kv_heads=1` replicated) as an instance of `WeightShardPlan(N=4)`.
3. **`CollectivePlan(N)`** (`ttmx/core/collectives.py`):
   - Rank-ordered (`0 → 1 → ... → N-1`, deterministic) `all_reduce` / `all_gather` descriptors with payload-aware link selection: **`num_links=1` for decode (`<= 256 KB`, `51–58 µs`)** and **`num_links=2` for prefill (`>= 4 MB`, `28.1 GB/s`)** — directly encoding our `PLACEMENT_STUDY.md` A.3 measurement.
4. **`TTModelAdapter`** (`ttmx/core/adapter.py`):
   - Exact 8-method protocol from Section 1 above — zero `N=1` assumptions in KV/snapshot layouts, zero vLLM types.
5. **`StepCmd` / `StepResult`** (`ttmx/core/wire.py`):
   - Fixed-size, allocation-free per-step command/result dataclasses (mirroring C struct layout for Stage B bare-metal compatibility):
     - `StepCmd`: `mode` (`plain | mtp_verify | batched_decode`), `slot_ids[B]`, `token_ids[B, M]`, `logical_pos[B]`, `block_table_refs[B]`, `seeds[B]`, `sampling_params[B]`.
     - `StepResult`: `emitted_counts[B]`, `emitted_tokens[B, M]`, `next_draft_k[B]`, `device_ms: float`, `optional_host_logits`.

---

## 3. Contract With EndpointMaxxing (`emx`) (`NATIVE_ENGINE_DESIGN.md` §2 & `ttbundles__CONTRACT.md`)

1. **Manifest (`ttmx/adapters/emx/nemochonk-p300x2.yaml`, `spec: emx.engine/v1`):**
   - `accelerator: {kind: tenstorrent, count: 4, lock: emx}`
   - `memory: {mode: exclusive}`, `slots: {count: 1}` (M1/M2) -> `{count: 8}` (M3)
   - `health: {path: /health}`, `context: {path: /v1/models, field: data.0.max_model_len}`
   - `launch: {command: [...], env: {...}, api_key_env: TTMX_API_KEY, stop_signal: SIGTERM, stop_timeout: 300s}` (matching `ttbundles__CONTRACT.md`: clean `SIGTERM` stop with traces released & mesh closed, never `SIGKILL`).
2. **Chip Lock & PID Hygiene:**
   - When launched by `emx` (`lock: emx`), `ttmx` inherits per-chip `flock(2)` FDs via `ExtraFiles` (refusing symlinks, verifying `/proc/driver/tenstorrent/{0..3}/pids` are empty before opening the mesh). When run standalone (`ttmx serve`), `ttmx` acquires its own `flock(2)` locks and verifies empty `pids`.
3. **OpenAI & Metering Surface (localhost HTTP/1.1 keep-alive OR UDS `unix:///run/emx/tt-0.sock`):**
   - `GET /health` -> `200 {"status": "ok", "model": "...", "chips": 4, "active_slots": ...}` (returns `503` during warmup/shutdown).
   - `GET /v1/models` -> `{"object": "list", "data": [{"id": "nemochonk", "max_model_len": 131072, ...}]}` (`data.0.max_model_len` required by `emx`).
   - `POST /v1/chat/completions` & `POST /v1/completions` (streaming SSE & non-streaming): honors `stream_options.include_usage = true`, always emits exact `usage: {prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details: {cached_tokens}}`, plus `timings` (`prefill_ms`, `decode_ms`, `drafted_tokens`, `accepted_tokens`).
   - **Per-tenant header (`X-EMX-Tenant: <tenant_id>`, default `"default"`):** Every request, KV block, and prefix snapshot is tagged with an immutable `tenant_id`. Cross-tenant prefix hits are **impossible by construction**.
4. **Admin & Session Surface (`/admin/*` + `/v1/sessions`):**
   - `GET /admin/status` (`free_slots`, `active_slots`, `dram_free_mib`, `kv_blocks_free`, `prefill_in_progress`, `prefill_eta_ms`, `resident_models`).
   - `GET /admin/models`, `GET /admin/memory`, `POST /admin/load`, `POST /admin/unload` (matching `tt-multihost` contract).
   - `POST /admin/tenants/{tenant_id}/evict` (immediately scrubs all prefix snapshots and zeroes/reclaims any idle KV blocks belonging to `tenant_id`).
   - `POST /v1/sessions`, `POST /v1/sessions/{id}/park`, `POST /v1/sessions/{id}/resume`, `DELETE /v1/sessions/{id}` (explicit session parking to host RAM).
   - `GET /metrics` (Prometheus metrics: TTFT, TPOT, queue depth, KV utilization, prefix hit rate, MTP acceptance rate).

---

## 4. Native Scheduler, Per-Sequence State Slots & Tenant-Isolated KV (Concurrency Phase)

Directly implements the native replacements for every vLLM pain point listed in `NATIVE_ENGINE_DESIGN.md` §1:

1. **Tenant-Isolated KV Block Pool (`ttmx/core/kv_pool.py`):**
   - `block_size = 64` tokens. Each physical block ID `b ∈ [0, num_blocks)` co-indexes DSA `(K, V)`, DSA indexer-K (`FP32`), and MTP `(K, V)` (`288 KB/block/chip` -> `288 MiB/chip` for 64K pooled tokens).
   - Every block records `(owner_tenant_id, ref_count, epoch)`. Tail entries of every `block_table` are explicitly zero-initialised to sentinel block `0` (reserved null block, never allocated to a request).
   - **Always-on ownership assertion (`assert_block_ownership`, enabled in CI & debug builds):** verifies before every prefill/decode step that every active block in `req.block_table` belongs to `req.tenant_id` and no two active requests share a mutable block — permanently closing the `r5.1` cross-user KV corruption class.
2. **2,048-Aligned Immutable Snapshot Store (`ttmx/core/snapshots.py`):**
   - Keyed by `(tenant_id, model_id, sha256(tokens[:S]))` where `S` is a multiple of `2048`.
   - Stores `(block_ids, block_epochs, host_gdp_conv_payload)` with LRU cap (`max_snapshots = 32` -> `6.3 GiB` of `249 GiB` host RAM).
   - On lookup: matches longest `S` with identical `tenant_id` whose every block's current `epoch == saved_epoch`; increments block `ref_count` (read-only shared prefix blocks), H2D-restores GDP `S` + `conv_packed` (`~8.4 ms`), and prefills only `tokens[S:]` into fresh mutable blocks.
3. **Native Hybrid Scheduler (`ttmx/core/scheduler.py`, ~300 LOC):**
   - Strict prefill-or-decode turns (matching our traced decode graphs), with:
     - **Hard 2,048/4,096-aligned prefill chunking** (solo long prompts use `C=4096` for `2,040 tok/s` 8K / `1,890 tok/s` 32K; interleaved prefill while decode is active uses `C=2048` chunks).
     - **Immediate short-prompt admission (`<= 256` tokens)** ahead of queued multi-chunk prefills.
     - **Explicit `K`-step decode interleaving** (`K=128` decode steps per prefill chunk, configurable) so active decode users never stall behind an incoming 32K prompt.
     - **Stable per-sequence state slots (`slot ∈ [0, max_slots)`):** assigned on admission, retained across chunked prefill and decode, reclaimed immediately on EOS / error / client disconnect (`reset_slot` + block release). Zero `InputBatch.condense` row-shifting bugs because `StepCmd.slot_ids` passes the physical slot IDs directly!
4. **Off-Critical-Path Host Streamer Thread (`ttmx/core/streamer.py`):**
   - Engine loop does only: submit `StepCmd` -> read 8–32 B `StepResult` -> push `(req_id, emitted_tok_ids)` to a lock-free queue -> immediately submit next `StepCmd` (target host overhead **`<= 0.25 ms/step`** vs vLLM's `~2.2 ms/step`).
   - Streamer thread runs incremental `FastTekkenV15` detokenization, stop-string checking, `[THINK]...[/THINK]` & `[TOOL_CALLS]` streaming parser, and SSE emission in parallel with device execution.

---

## 5. `N` as a First-Class Parameter & 4-Chip Batched Placement Model

### 5.1 Measured 4-Chip (`N = 4`, `2× p300c`) Baseline
- **Hardware:** `4× Blackhole` (`1×4` 2-link Ring), `31.83 GiB/chip` usable (`31.0 GiB/chip` allocatable = `124 GiB`), `23.5 GB/s` 4-chip H2D, `1.9 GB/s` D2H, `51–58 µs` decode `all_reduce` (`num_links=1`), `28.1 GB/s` prefill `all_reduce` (`num_links=2`).
- **Release-precision NemoChonk (`server/app.py` baseline):**
  - Weights: `99.6 GiB` (`24.9 GiB/chip`), `6.1 GiB/chip` free.
  - Single-stream decode: **`19.54 ms/step`** runner / **`49.9 tok/s`** plain, **`69.2 tok/s`** adaptive-K greedy MTP, **`64.3 tok/s`** adaptive-K sampled MTP (`min_p`).
  - Live API prefill: **`2,040.1 tok/s`** at 8K (`4.02 s`), **`1,890.4 tok/s`** at 32K (`17.33 s`), `563 ms` TTFT at `L=64`.

### 5.2 Placement Comparison for Batched Decode (`B = 1, 2, 4, 8`) `[INFERRED]`

| Placement | Fits Release Precision (`99.6 GiB`)? | Per-Chip DRAM (`B=8`, 64K KV) | Est. `B=1` Latency | Est. `B=4` Per-Stream / Agg | Est. `B=8` Per-Stream / Agg | Verdict |
|---|---|---|---:|---:|---:|---|
| **TP=4 (`N=4`, current)** | **Yes** (`24.9 GiB/chip`) | `24.9 + 0.40 (GDP) + 0.29 (KV) = 25.6 GiB/chip` (`5.4 GiB` free) | **`19.5 ms` (`51 tok/s`)** (measured) | `~26–30 ms` -> **`~33–38 / 133–154 tok/s`** | `~36–44 ms` -> **`~23–28 / 182–222 tok/s`** | **Winner for M3:** Reuses 100% of our TP=4 weights/kernels, amortizes dense/GDP/LM-head across `B`, splits MoE streaming across `1.4 TB/s` aggregate DRAM BW. |
| **PP=4 (18 sublayers/chip)** | **Yes** (`24.9 GiB/chip`) | `25.6 GiB/chip` | `~27–32 ms` (`31–37 tok/s`, **-40% slower** on `B=1`!) | `~30–35 ms` -> `~28–33 / 114–133 tok/s` | `~45–55 ms` -> `~18–22 / 145–178 tok/s` | **Reject:** Hurts `B=1` latency by ~40% with no throughput edge over TP=4 and requires unsharded single-chip rewrites. |
| **2×2 (DP=2 × TP=2)** | **NO — OOM!** (`49.8 GiB/chip > 31.0 GiB`) | Infeasible at release precision (only fits if experts are quantized to BFP4: `~28 GiB/chip`) | N/A | Viable only post-BFP4 quant (`~2×` independent TP=2 lanes) | Viable only post-BFP4 quant | **Deferred to Quant Phase** (if BFP4 experts pass quality gates). |

- **Future `N`-chip path (Stage B from §11):** Because `StepCmd` / `StepResult` and `TTModelAdapter` are frozen in M1, replacing `backends/ttnn/` decode with a persistent single-command bare-metal decode backend later (while keeping `backends/ttnn/` for our `2,040 tok/s` prefill) requires **zero changes** to `ttmaxxing-core`, the scheduler, KV pool, snapshots, or `emx` adapter.

---

## 6. Reused From `NATIVE_ENGINE_DESIGN.md` vs Changed by `tt-quietbox` Lessons

| Area | Reused Directly From `NATIVE_ENGINE_DESIGN.md` | Changed / Added From Our `tt-quietbox` Experience |
|---|---|---|
| **Core architecture** | 4-layer stack (`ttmaxxing-core`, `TTModelAdapter`, standalone `ttmx` server, `emx.engine/v1` adapter), 5 frozen interfaces (§10), Stage A Python core -> Stage B bare-metal decode (§11), Apache-2.0. | **NemoChonk is Model #1** (instead of Qwen4-35B on 1× P150), exercising `N=4` TP=4 on real 4-chip hardware from day 1 (`WeightShardPlan(4)`, `CollectivePlan(4)`). |
| **Trace & hang safety** | `release_traces()` in adapter (§3). | **Hardened from Hangs #1–#7:** Mandatory `DeviceSession` (`capture_trace` in `try/finally`, `assert_no_active_trace()`, zero-allocation audit with `0` `allocator.cpp:110` warnings before any traced run), descending prefill warmup `(4096, 2048, 1024, 512, 64)`, static `preflight_check.py` (`<= 256 B` DM-RISC local stack + paper CB protocol table), and staged kernel protocol (`S1` tiny 30s -> `S2` 1-chip -> `S3` 4-chip -> full model). |
| **Kernel & cache hygiene** | Deterministic rank-ordered collectives (§7.5). | **Hardened from our `43<->44` & static-VC bisects:** Every custom op must hash all logical-M parameters or pass them as runtime args (`override_runtime_arguments` refreshing every buffer address), and **never** latch `noc_async_read_one_packet_set_state<true>` on shared worker cores (`<false>` mandatory). |
| **Correctness gates (§5)** | Always-on block-ownership assert, `K7` prefix-reuse matrix, tenant-isolation suite, cross-mode seeded reproducibility, soak & abort-leak checks. | **Added permanent 276-length two-pass sweep gate** (prefix + suffix, served config, automatic CPU router-margin noise classifier) — catches silent shape/chunk-boundary bugs like our `33–63` and `C >= 608` (`grouped_combine`) finds. |
| **Model & hardware specifics** | Native scheduler (`2048` alignment, `K`-step interleave), `PrefixResume` snapshots, off-critical-path streamer thread. | (a) **Adaptive `K ∈ {1, 3}` MTP-3** (not fixed `K=1`); (b) **`FastTekkenV15`** (tiktoken-backed Tekken v15, zero `mistral_common` dependency); (c) **Payload-aware CCL links** (`num_links=1` decode vs `num_links=2` prefill); (d) **Works on `tt-kmd 2.9.0`** (`backends/ttnn/` needs no KMD upgrade, unlike §8.2's `2.11.0` note for bare-metal `O_EXCL`). |

---

## 7. Staged Milestones & Quantitative Gates

All card runs obey standing rules: 1 process on cards, pinned image digest (`8c48a109`), `DeviceSession` lifecycle, zero allocation under trace (`allocator.cpp:110` warnings = `0`), staged kernel protocol for any kernel change, **3-reset budget for this phase (0 used; reviewer performs all recoveries)**, local commits only.

### M1: NemoChonk Single-Sequence Behind `ttmx`
- Build `ttmx/core/` (the 5 frozen interfaces, `KVBlockPool` with ownership assert, `SnapshotStore`, `HybridScheduler`, `StreamerThread`), `nemochonk_tt/ttmx_adapter.py` (`NemoChonkAdapter`), and `ttmx/server.py` + `ttmx/cli.py` (`ttmx serve`).
- **Gates M1:**
  1. **Exactness (plain + MTP-3 adaptive-K + sampled `min_p`):** First token AND 64-token greedy continuation **100% token-for-token identical** to current `server/app.py` on all 8 benchmark prompts (plain and MTP-3); 8/8 MTP-3 == plain; `min_p` exactness preserved.
  2. **Long-context needle:** 8K needle (`COBALT-7392841`) **PASS** over `ttmx` HTTP `/v1/chat/completions`.
  3. **Speed (within 5% of `server/app.py`):**
     - Decode: **`>= 47.4 tok/s`** plain (vs `49.9`), **`>= 65.7 tok/s`** adaptive greedy MTP (vs `69.2`), **`>= 61.1 tok/s`** adaptive sampled MTP (vs `64.3`); report host-loop overhead separately (target `<= 0.35 ms/step`).
     - Prefill TTFT: **`<= 1.30 s`** at 2K (vs `1.24 s`), **`<= 4.22 s`** at 8K (vs `4.02 s`), **`<= 18.20 s`** at 32K (vs `17.33 s`), **`<= 591 ms`** at `L=64` (vs `563 ms`).
  4. **Safety:** `0` `allocator.cpp:110` warnings, clean `SIGTERM` stop (`all traces released`, all 4 `/proc/driver/tenstorrent/{0..3}/pids` empty).

### M2: `emx` Contract Conformance & Recurrent-State Prefix Caching
- Add `ttmx/adapters/emx/nemochonk-p300x2.yaml` (`spec: emx.engine/v1`), inherited `flock(2)` chip-lock FD support, `X-EMX-Tenant` isolation, `/admin/{status,models,load,unload,memory,tenants/{id}/evict}`, `/v1/sessions`, `/metrics`, and 2,048-aligned `SnapshotStore` integration.
- **Gates M2:**
  1. **Contract suite (`tests/test_emx_contract.py`):** Verifies `GET /health` (503 during boot -> 200 ready), `GET /v1/models` (`data.0.max_model_len`), `slots`, inherited `flock(2)` lock behavior, `stream_options.include_usage=true` with exact `usage.prompt_tokens_details.cached_tokens`, and all `/admin/*` endpoints.
  2. **Prefix-reuse exactness:** Shared prefixes (`2048+512`, `4096+256`, `8192+128`) produce **100% identical** 64-token greedy continuation to fresh uncached runs, with TTFT reduced to suffix-only + `~8.4 ms` H2D restore.
  3. **Tenant isolation (`emx-rentals` gate):** Tenant A and Tenant B submit identical 4K/8K prompts -> **0 shared KV blocks**, **0 cross-tenant prefix hits** (`cached_tokens == 0` for B); `POST /admin/tenants/A/evict` zeroes & reclaims 100% of A's snapshots and idle blocks.
  4. **Disconnect/abort leak check:** Aborted mid-stream requests immediately free slot + KV blocks (`0` leaks over 20 aborts).

### M3: Concurrency (`B = 2, 4, 8` on TP=4)
- Extend `NemoChonkModelTT` decode ops (GDP `k2_gdp`, DSA `dsa.py`, MoE `k1_moe`, wide `d2_wide`) to batched `B ∈ {2, 4, 8}` indexed by `StepCmd.slot_ids` — every kernel change passes `preflight_check.py` (`<= 256 B` DM-RISC stack + CB protocol table) and staged protocol (`S1` tiny 30s -> `S2` 1-chip -> `S3` 4-chip -> full model + alloc audit + dispatch ping).
- Enable chunked prefill interleaving (`C=2048`, `K=128` decode steps per chunk) and capture per-bucket decode traces (`B=1, 2, 4, 8`, plus `B=2 × MTP-1` if beneficial).
- **Gates M3:**
  1. **Per-sequence bit-identity:** Every sequence in concurrent `B = 2`, `B = 4`, and `B = 8` batches (mixed prompt lengths, staggered arrivals, mid-batch completions & new admissions, interleaved chunked prefill) produces **100% bit-identical** 64-token greedy output to running that sequence alone at `B = 1` (and seeded sampled output identical under the same seed).
  2. **Block-ownership & tenant isolation under load:** Ownership assert ON throughout; multi-tenant concurrent `B=4/8` load produces `0` ownership violations and `0` cross-tenant hits.
  3. **Measured throughput & latency:** Report per-stream `tok/s`, aggregate `tok/s`, TTFT under load, host-loop overhead (`ms/step`), `0` `allocator.cpp:110` warnings, `0` leaked slots on clean `SIGTERM` stop.
