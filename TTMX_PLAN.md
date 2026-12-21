# TTMaxxing (`ttmx`) Engine, Concurrency & Large-Model Plan

**Status:** PLAN — awaiting reviewer sign-off before building M1 (CPU-only; zero card access taken).
**Decision (Lotto, 2026-12-20):** `"okay its ttmx time then."` Large quietbox models (**NemoChonk-Nano-95B**, **DeepSeek-V4.1-Flash-1214**, and **Muse-Glimmer-1.5-30B** if prioritized) run on our own Tenstorrent-specific engine and server (**TTMaxxing**, CLI **`ttmx`** — never `tt`), not the vLLM plugin. Single-chip Qwen releases stay on vLLM for now.
**Sources inspected:** `handoff/TTMX_BRIEF.md`, `handoff/ref/native_engine__NATIVE_ENGINE_DESIGN.md`, `handoff/ref/ttbundles__CONTRACT.md`, `LottoLottoLotto/Strata` (`lottolabs/qwen3.8-flash-next-coder-p150` @ `da3fbdd`, MIT), `Niko1221/Strata` (`v0.2.13` @ `d2f0964`, MIT + Project Maya MIT), and read-only headers of `/home/ttuser/work/models/DeepSeek-V4.1-Flash-1214/` (40/48 shards landed; download untouched).
**Evidence labels:** Every number below is labelled `[measured]`, `[reported]`, or `[inference]`.
**Publishing & repo rule:** All work is strictly local under `/home/ttuser/work/nemochonk/` (`ttmx/` package + adapters). Nothing pushed, no forks/PRs, no uploads. All new files carry `SPDX-FileCopyrightText: © 2026 Lottolabs` + `SPDX-License-Identifier: Apache-2.0`; any code adapted from Strata preserves its upstream MIT copyright & license notice. Existing `server/app.py` stays untouched as the NemoChonk baseline until M1 passes.

---

## 1. Starting Code & Licence Verification (Read-Only Clones)

| Upstream Source | Local Read-Only Clone | Verified Licence | What We Reuse vs Reference |
|---|---|---|---|
| `LottoLottoLotto/Strata` (`lottolabs/qwen3.8-flash-next-coder-p150` @ `da3fbdd`) | `/home/ttuser/work/upstream/strata-fnx` | **MIT** (`LICENSE:1-21`, `Copyright (c) 2026 Niko1221 and the Strata contributors`) | **Reuse (with MIT notice):** `serve/` HTTP/API & engine protocol (`READY`/`GEN`/`BGEN`/`T`/`DONE`/`STOP`/`QUIT`), `tt/fnx/cpu_experts.py` + `tt/cpu_experts/` persistent CPU expert pool, `tt/fnx/tt/trace.py` program-cache growth detector, `tt/fnx/usage.py` served-routing counter. |
| `Niko1221/Strata` (`v0.2.13` @ `d2f0964`) | `/home/ttuser/work/upstream/strata-dsv41` | **MIT** (`LICENSE:1-21` + `third_party/project-maya/LICENSE:1-10`, `Copyright (c) 2026 Peasant Smith and the Project Maya contributors`) | **Reference & reuse (M4/M5):** `src/dsv41/` (CSA + two-level indexer, Sinkhorn HC, DSpark, `ds4_mx_kern.inc` AVX-512/AVX2 MXFP4 CPU kernels, `ds4_engram_io.hpp` NVMe engram reader), `data/dsv41/profile-*.bin` hot-expert profiles, `docs/DEEPSEEK41.md` layout numbers. |
| `native_engine__NATIVE_ENGINE_DESIGN.md` | `handoff/ref/` | **Apache-2.0** (Lottolabs design) | Core 4-layer architecture, 5 frozen `N`-chip interfaces (§10), `emx` contract (§2), native tenant-isolated KV & hybrid scheduler (§1, §5). |

**Licence compatibility:** MIT is 100% compatible with Apache-2.0; reused Strata/Maya modules keep their original MIT headers and are credited in `NOTICE`.

---

## 2. Server Layer Decision: What `ttmx` Adopts From Strata `serve/` vs Our Own Code

**Decision:** Adopt **Strata's engine stdin/stdout protocol and multi-dialect HTTP front-end (`serve/`)** as the host-side API server, and **extend it cleanly with our `emx` gateway contract and tenant-isolation layer** — instead of rebuilding Anthropic/Responses/tool-call/reasoning/MCP from scratch or embedding HTTP inside the TT container.

| Layer / Feature | Owner | Why |
|---|---|---|
| **Process boundary & engine protocol** (`READY <ctx> stop`, `GEN` / `BGEN <slot>`, `PP`, `T <id>` / `BT <slot> <id>`, `DONE`, `STOP`, `QUIT`, `ERR`) | **Adopted from Strata** (`strata-fnx/tt/fnx/serve_engine.py`, `serve/server.py:556-1440`) | Keeps the HTTP/API server on the host and the `ttmx` engine inside the TT container. Engine emits only tiny token-ID lines -> **zero** HTTP/SSE/detokenizer work on the device critical path (`<= 0.25 ms/step` host loop `[inference]` vs vLLM's `~2.2 ms/step` `[reported, NATIVE_ENGINE_DESIGN.md:17]`). Already supports multi-slot `BGEN`! |
| **Multi-dialect APIs & streaming parsers** (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/models`, `/health`, `/slots`, `/metrics`, tool calls, reasoning, structured JSON, `prompt_tokens_details.cached_tokens`) | **Adopted from Strata `serve/`** (`serve/server.py`, `frontend.py`, `responses.py`, `prometheus.py`, `structured.py`) | Eliminates weeks of API/parser boilerplate; already battle-tested across Claude Code, OpenAI clients, and Strata's 25-file `serve/test_*.py` suite. |
| **`emx` contract & tenant isolation** (`spec: emx.engine/v1`, inherited `flock(2)` chip locks, `data.0.max_model_len`, `X-EMX-Tenant`, `/admin/{status,models,load,unload,memory,tenants/{id}/evict}`, `/v1/sessions`) | **Built in `ttmx` (`ttmx/adapters/emx/`)** | Strata `serve/` has no multi-tenant isolation (`emx-rentals`), no `/admin/*` surface, and uses a self-acquired lock file rather than `emx`'s inherited `flock(2)` FDs (`ExtraFiles`). Adding a thin `emx` shim over `serve/` gives full `emx` compliance without forking Strata's core HTTP code. |
| **Core TT engine runtime** (`DeviceGroup(N)`, `WeightShardPlan(N)`, `CollectivePlan(N)`, `KVBlockPool` with ownership asserts, `SnapshotStore`, `HybridScheduler`, `DeviceSession`) | **Built in `ttmx/core/`** | Owns all 4-chip TP=4 scheduling, tenant-isolated KV blocks, 2,048-aligned recurrent snapshots, and our `tt-quietbox` hang-prevention guards. |
| **Existing NemoChonk `server/app.py`** | **Kept untouched as baseline** | Serves as our exactness and latency oracle for M1 (`8/8` token identity + `<= 5%` speed delta). |

---

## 3. Unified `TTModelAdapter` & Five Frozen Interfaces (`NATIVE_ENGINE_DESIGN.md` §3 & §10)

### 3.1 The Five Frozen Interfaces (`ttmx/core/interfaces.py`)
Frozen before M1 so NemoChonk, DeepSeek-V4.1-Flash, Glimmer, and a future bare-metal decode backend (`Stage B`, `NATIVE_ENGINE_DESIGN.md` §11) share one core with zero redesign:

1. **`DeviceGroup` & `ChipGeometry`:** `chip_ids`, `n_chips`, `mesh_shape` (`(1, 4)` on `2× p300c`), `dram_bytes` (`31.83 GiB` usable / `31.0 GiB` allocatable `[measured, HARDWARE.md]`), `dram_channels` (`8`), `worker_grid` (`11×10`), `interconnect` (`eth_ring | pcie_p2p | host_bounce`), `lock_fds` (inherited from `emx` or self-acquired).
2. **`WeightShardPlan(N)`:** Dynamic per-rank `[tile_start, tile_end)` slicing (`ceil(T / N)` tiles per chip, never hardcoded `N=4`).
3. **`CollectivePlan(N)`:** Deterministic rank-ordered (`0 -> 1 -> ... -> N-1`) `all_reduce` / `all_gather` descriptors with payload-aware link count: **`num_links=1` for decode (`<= 256 KB`, `51.3–57.7 µs` `[measured, raw/placement_a1_a3_plumbing.json]`)** and **`num_links=2` for prefill (`>= 4 MB`, `28.13 GB/s` `[measured]`)**.
4. **`TTModelAdapter`:** The 8-method model protocol (§3) plus two optional tier hooks for hybrid card/CPU/NVMe models (Section 3.2).
5. **`StepCmd` / `StepResult`:** Fixed-size, allocation-free per-step command/result wire structs (`mode`, `slot_ids[B]`, `token_ids[B, M]`, `logical_pos[B]`, `block_table_refs[B]`, `seeds[B]`, `sampling_params[B]` -> `emitted_counts[B]`, `emitted_tokens[B, M]`, `next_draft_k[B]`, `device_ms`).

### 3.2 How One `TTModelAdapter` Fits NemoChonk, DeepSeek-V4.1-Flash, and Glimmer

| Adapter Capability | **NemoChonk-Nano-95B** (All on card, TP=4) | **DeepSeek-V4.1-Flash-1214** (TP=4 + CPU experts + NVMe engram) | **Muse-Glimmer-1.5-30B** (Optional, dense TP=4) |
|---|---|---|---|
| **`describe()` / `plan_memory(N)`** | `72` sublayers (`32` GDP, `8` DSA, `28` MoE, `4` dense), `99.6 GiB` (`24.9/chip` `[measured]`), `block_size=64` | `40` layers (`384` experts, `6` active), dense `~16 GiB` (`4.0/chip`), `~5,500` BFP4 hot experts on card (`~102 GiB`), `~9,860` MXFP4 cold experts in host RAM (`185 GB`), `203 GB` engram on NVMe | `52` dense layers (`39` sliding + `13` global), `~30 GiB` BFP8 (`7.5/chip` `[measured]`), DFlash-2 drafter |
| **`prefill_chunk(slot, ...)`** | `prefill_chunked` (`C=4096`/`2048`, `2,040 tok/s` 8K `[measured]`), writes DSA KV + indexer-K + MTP KV into tenant `block_table` | Pipelined chunked prefill (overlapping card dense/hot-experts with `CpuExpertTier` group calls, `fnx` pattern `[reported, tt/CONTRACT.md]`) + NVMe `EngramTier` prefetch | Traced/chunked prefill (`~2,170 tok/s` 8K `[measured]`) |
| **`decode_step(slots, cmd)`** | Single mega-trace (`19.54 ms` plain / `69.2 tok/s` adaptive MTP-3 `[measured]`), `nemochonk_shard_minp.cpp` on-device | Traced TP=4 dense + hot-expert segments interleaved with `CpuExpertTier` MXFP4 matvec (overlapped with shared expert on card) + DSpark verify | Single traced decode + DFlash-2 verify |
| **`capture_state` / `restore_state`** | `32L` GDP `S` + `conv_packed` (`49.5 MiB/slot/chip` `[measured]`; `~8.4 ms` H2D restore `[inference]`) | Positional CSA KV + indexer state (no recurrent state; tiny slot metadata `~0.01–0.17 GB` `[reported, docs/DEEPSEEK41.md:155]`) | Positional sliding + global KV (no recurrent state) |
| **Optional `ExpertTier` hook** | `None` (100% resident on 4 chips) | **`CpuExpertTier`** (hot BFP4 on 4 chips + cold MXFP4 on Ryzen 7 9700X, routed via `fnx.usage` / `profile-2.25.bin`) | `None` (dense model) |
| **Optional `HostTableTier` hook** | `None` | **`EngramTier`** (`engram_layer_ids=[1,14]`, `768M × 256`, `203 GB` on NVMe via `ds4_engram_io.hpp`) | `None` |

---

## 4. DeepSeek-V4.1-Flash-1214 Capacity Plan & Measured CPU-Expert Floor

### 4.1 Checkpoint Inventory (Read-Only Header Inspection of 40/48 Landed Shards + `config.json`)
- **Geometry (`config.json` `[measured]`):** `40` layers, `hidden=5120`, `moe_inter=2304`, `384` routed experts/layer (`15,360` total), `6` active/tok (`240` expert evals/tok), `1` shared expert/layer (`F8_E4M3` + `F8_E8M0`), `n_heads=64`, `n_kv_heads=1`, `head_dim=512`, `engram_layer_ids=[1, 14]` (`384,006,168 + 384,016,682 = 768,022,850` rows × `256` dim), `dspark` (`3` MTP layers, `128` experts, `3` active/tok), vision tower (`0.97 GB` `[measured]`).
- **Per-expert exact size (`model-00003-of-00048.safetensors` `[measured]`):** `w1/w2/w3` stored as packed MXFP4 (`I8` `5,898,240 B` + `F8_E8M0` `368,640 B` = `6,266,880 B` each) -> **`18.80064 MB` (`17.93 MiB`) per routed expert** -> `15,360 × 18.80 MB =` **`288.78 GB` (`268.95 GiB`) total** (`268.43 GB` landed across the first 40 shards `[measured]`; matches `docs/DEEPSEEK41.md:16` `288.8 GB` `[reported]`).

### 4.2 Quietbox Placement vs Strata's 4× R9700 Layout (`4 × 31.0 GiB = 124.0 GiB` Card DRAM, `249 GiB` Host RAM, `2.3 TB` NVMe)

| Component | Checkpoint Size | Strata 4× R9700 (`[reported, DEEPSEEK41.md:16-20]`) | Quietbox `ttmx` TP=4 Plan (`[inference]` from `[measured]` sizes) |
|---|---:|---|---|
| **Dense + attn + shared + embed/head + DSpark** | `~16.8 GB` (`15.6 GiB` `[reported]`) | `~3.9 GB/card` (1 layer-block/card over PCIe) | **TP=4 across 4 chips (`~4.0 GiB/chip`)** — uses the closed dual-link Ethernet ring (`28.1 GB/s` `[measured]`) |
| **KV cache + traces + scratch** | — | In card reserve | `~1.5 GiB/chip` (`6.0 GiB` total; fits `128K` context + traces) |
| **Hot routed experts (on cards)** | `288.8 GB` total | `6,197` MXFP4 experts (`116.5 GB`) | **`~5,500` BFP4_B experts (`102 GiB` = `25.5 GiB/chip`, `18.54 MiB/expert` in BFP4_B)** (`5,300–5,600` depending on context reserve) |
| **Cold routed experts (on CPU RAM)** | Remainder | `9,163` experts (`172.3 GB` in 251 GB RAM) | **`~9,860` exact MXFP4 experts (`185.4 GB` / `172.7 GiB` in `249 GiB` RAM)** — **`~76 GiB` RAM free**, zero SSD expert spilling |
| **Engram n-gram tables** | `202.8 GB` `[reported]` | NVMe SSD (few rows read/tok) | **NVMe SSD (`2.3 TB` free `[measured]`)** via `ds4_engram_io.hpp` |
| **Vision tower** | `0.97 GB` `[measured]` | Host RAM, lent card reserve on image turn | Host RAM (`~1 GiB`), loaded on demand |

### 4.3 Measured Host DDR5 Bandwidth & DeepSeek CPU-Expert Floor
Measured on this Ryzen 7 9700X host with a 512 MiB STREAM-style C/OpenMP benchmark (`raw/cpu_ddr5_bw_bench.json`, `[measured]`):

| Threads | Sequential Read (`GB/s`, matvec pattern) | Copy (`GB/s`) | Triad (`GB/s`) |
|---:|---:|---:|---:|
| `1` | `28.83` | `30.11` | `33.46` |
| `2` | `45.41` | `30.10` | `33.73` |
| **`4`** | **`46.43`** (peak) | `29.70` | `32.58` |
| `8` | `45.73` | `28.86` | `31.66` |
| `16` (SMT) | `35.85` | `28.15` | `31.32` |

Combining **`46.43 GB/s` `[measured]`** with exact hot-expert hit rates computed from `strata-dsv41/data/dsv41/profile-2.25.bin` (`[measured]` over `15,360` experts, `240` active experts/tok × `18.80 MB` = `4.512 GB`/tok):

| Card-Resident Experts | Profile Hit Rate (`[measured]`) | CPU Experts / tok | CPU MXFP4 Bytes / tok | **Pure DDR5 Read Floor (`[inference]`)** | Notes |
|---:|---:|---:|---:|---:|---|
| `5,300` (`34.5%`) | `64.27%` | `85.8` | `1.612 GB` | **`34.7 ms/tok`** (`28.8 tok/s` ceiling) | Conservative `128K` ctx reserve |
| **`5,600` (`36.5%`)** | **`66.18%`** | **`81.2`** | **`1.526 GB`** | **`32.9 ms/tok`** (`30.4 tok/s` ceiling) | Target `32K–64K` ctx (`~104 GiB` card experts) |
| `5,600` + `--experts 5` | `66.18%` | `67.6` | `1.272 GB` | **`27.4 ms/tok`** (`36.5 tok/s` ceiling) | Strata "Faster" mode (`5/6` experts) |
| `6,197` (`40.3%`) | `69.80%` | `72.5` | `1.363 GB` | **`29.4 ms/tok`** (`34.0 tok/s` ceiling) | Matches Strata 4× R9700 count |
| *Contrast: PCIe x4 stream* | *66.18%* | *81.2* | *1.526 GB* | *`64.9 ms/tok` H2D alone* (`23.5 GB/s` `[measured]`) | **2× slower than CPU compute** — proves cold experts MUST compute on CPU (`TTMX_BRIEF.md` §4). |

*(Note: CPU-expert floor is the bandwidth floor before DSpark speculation; with DSpark verifying 3–4 tokens/pass, CPU expert weights are read once per multi-token batch, amortizing DDR5 traffic! Also note that `profile-2.25.bin` is in-distribution; held-out domain shift can lower hit rate as `fnx` saw, mitigated by `fnx.usage` served-traffic re-ranking.)*

---

## 5. Concurrency, Tenant-Isolated KV & `tt-quietbox` Engineering Rules

- **Native Scheduler & Tenant-Isolated KV (`ttmx/core/`):**
  - `KVBlockPool` (`block_size=64`): every physical block records `(owner_tenant_id, ref_count, epoch)` with zero-initialised tail sentinel block `0` and **always-on ownership assertions** (`NATIVE_ENGINE_DESIGN.md` §1 & `TTMX_BRIEF.md` §3.1). On NemoChonk, one block ID co-indexes DSA `(K, V)`, DSA indexer-K (`FP32`), and MTP `(K, V)` (`288 KB/block/chip` `[measured]`).
  - `SnapshotStore`: 2,048-aligned immutable `(block_ids, block_epochs, host_state_payload)` keyed by `(tenant_id, model_id, sha256(tokens[:S]))`, LRU-capped (`32` snapshots = `6.3 GiB` RAM for NemoChonk).
  - `HybridScheduler` (~300 LOC): strict prefill-or-decode turns, hard `2048`/`4096`-aligned prefill chunks, immediate `<= 256`-tok admission, explicit `K=128` decode steps per prefill chunk, stable physical slot IDs (`BGEN <slot>`).
- **4-Chip Batched Placement (`N=4`, NemoChonk release precision):**
  - **TP=4 wins** (`25.6 GiB/chip` at `B=8` + 64K KV, `5.4 GiB/chip` free `[measured/inference]`; est. `B=4`: `~133–154 agg tok/s`, `B=8`: `~182–222 agg tok/s` `[inference]`).
  - `2×2` (DP=2 × TP=2) **OOMs** at release precision (`49.8 GiB/chip > 31.0 GiB`; deferred to BFP4 quant); `PP=4` degrades `B=1` latency by ~40% with no throughput edge over TP=4.
- **Carried-Over `tt-quietbox` & `TTMX_BRIEF.md` §3 Constraints (Mandatory on Every Milestone):**
  1. **Exactness contract:** multi-row verify == plain decode bit-for-bit; resumed session == fresh prefill; ownership assert always ON.
  2. **K10 long-decode gate:** teacher-forced decode vs prefill to full context + 8,192-token free-running drift gate on every state-carrying kernel (FP32 state & decay factors; no FPU add into BF16).
  3. **Reference first:** every new model/kernel compared against a validated CPU reference before speed work.
  4. **Hang & trace safety (from Hangs #1–#7 + `fnx` `Tracer`):** mandatory `DeviceSession` (`capture_trace` in `try/finally`, `assert_no_active_trace()`, `0` `allocator.cpp:110` warnings), program-cache growth check (`tt/fnx/tt/trace.py` pattern), descending prefill warmup `(4096..64)`, `preflight_check.py` (`<= 256 B` DM-RISC local stack + CB protocol table), `override_runtime_arguments` refreshing all buffer addresses, static-VC `<false>`, and permanent 276-length two-pass sweep gate.
  5. **Clean shutdown & lock hygiene:** `SIGTERM` only (release all traces before `close_mesh_device`, verify all 4 `/proc/driver/tenstorrent/{0..3}/pids` empty), never `SIGKILL` mid-kernel, **3-reset budget for this phase (0 used; reviewer performs all recoveries)**.
  6. **Packaging note:** `tt-model` labels non-vLLM `http-server` bundles `openai_compatible: false` even when OpenAI-compatible — document explicitly on any future bundle card.

---

## 6. Staged Milestones & Quantitative Gates

| Milestone | Scope | Pass / Fail Gates |
|---|---|---|
| **M1: `ttmx` Skeleton + NemoChonk Single-Sequence** | Freeze the 5 `N`-chip interfaces (`ttmx/core/`), implement `NemoChonkAdapter` wrapping existing runtime (`spec_runner`, `prefill_chunked`, `DeviceSession`, `nemochonk_shard_minp.cpp`, `FastTekkenV15`), wire Strata stdin/stdout engine protocol + `serve/` host server (`ttmx serve`). | (1) First token & 64-tok greedy continuation **100% identical** to `server/app.py` on all 8 benchmark prompts (plain + adaptive MTP-3); (2) 8K needle HTTP PASS; (3) **TTFT & decode within 5%** of `server/app.py` (`>= 47.4` plain / `>= 65.7` greedy MTP / `>= 61.1` sampled MTP; 8K TTFT `<= 4.22 s`, 32K `<= 18.20 s`), host loop measured separately (`<= 0.35 ms/step`); (4) K10 8K drift + 276-length sweep intact; (5) `0` alloc warnings, clean `SIGTERM` stop. |
| **M2: `emx` Gateway Contract + Multi-Dialect API + Prefix Reuse** | Add `emx.engine/v1` manifest, inherited `flock(2)` chip locks, `data.0.max_model_len`, `X-EMX-Tenant`, `/admin/{status,models,load,unload,memory,tenants/{id}/evict}`, `/v1/sessions`, 2,048-aligned `SnapshotStore`, and Anthropic `/v1/messages` + `/v1/responses` smoke. | (1) `tests/test_emx_contract.py` PASS (health 503->200, `max_model_len`, `slots`, `flock`, `usage.prompt_tokens_details.cached_tokens`, all `/admin/*`); (2) Prefix reuse (`2048+512`, `4096+256`, `8192+128`) **100% identical** to fresh prefill; (3) **Tenant isolation:** 0 shared KV blocks & `cached_tokens == 0` across tenants A/B + `/admin/tenants/A/evict` scrubs 100%; (4) 20 aborted streams -> `0` leaked slots/blocks; (5) OpenAI + Anthropic streaming PASS. |
| **M3: Concurrency (`B = 2, 4, 8` on TP=4)** | Extend NemoChonk decode ops (`k2_gdp`, `dsa`, `k1_moe`, `d2_wide`) to batched `B ∈ {2, 4, 8}` via staged kernel protocol (`preflight_check.py` -> S1 tiny 30s -> S2 1-chip -> S3 4-chip -> full model), wire `HybridScheduler` + `BGEN <slot>` + 2,048-aligned prefill interleaving. | (1) **Per-sequence bit-identity:** every sequence in concurrent `B=2/4/8` (mixed lengths, staggered arrivals, mid-batch completions, interleaved prefill) **100% identical** to solo `B=1` (greedy + seeded sampled); (2) Ownership assert ON: `0` violations, `0` cross-tenant hits; (3) Report per-stream & aggregate `tok/s`, TTFT under load, `0` alloc warnings, `0` leaked slots. |
| **M4: CPU-Expert & NVMe Engram Tiers (CPU-First)** | Port `CpuExpertTier` (Strata `cpu_experts/` pool + `ds4_mx_kern.inc` AVX-512/AVX2 MXFP4 kernels) and `EngramTier` (`ds4_engram_io.hpp` NVMe reader) into `ttmx/tiers/`. | (1) Bitwise parity vs pure-PyTorch/FP32 MXFP4 reference and `strata-dsv41` CPU outputs; (2) Measured single-token and multi-token CPU expert throughput vs our `46.43 GB/s` `[measured]` DDR5 ceiling (`>= 75%` BW efficiency = `>= 35 GB/s`); (3) NVMe engram lookup latency measured (`< 1 ms/tok` target on quietbox NVMe). |
| **M5: DeepSeek-V4.1-Flash-1214 Bring-Up (After Download Completes)** | Reference-first: validate CPU reference against `strata-dsv41` -> 1-layer TP=4 -> 40-layer TP=4 dense (`~4 GiB/chip`) + `~5,500` BFP4 hot experts on 4 chips + `~9,860` MXFP4 cold experts in RAM + 203 GB NVMe engram + DSpark drafter. *(Optional: Glimmer-1.5-30B pure-attention TP=4 adapter if prioritized.)* | (1) 1-layer & full-stack logits match `strata-dsv41` reference (KL/top-1 gate); (2) DSpark verify == plain decode bit-for-bit; (3) K10 long-decode + needle over HTTP; (4) Measured decode & prefill `tok/s` vs `32.9 ms/tok` DDR5 floor; (5) `0` alloc warnings, clean shutdown. |

---

## 7. Key Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Strata `serve/` coupling to single-process/GGUF assumptions** | Tokenizer/chat-template hooks in `serve/server.py` assume GGUF packs or Qwen templates. | Keep `FastTekkenV15` (NemoChonk) and DeepSeek's `encoding.py` behind a thin tokenizer/template plugin in `ttmx`; run M1 exactness gate against `server/app.py` before switching default. |
| **Batched kernel hangs during M3 (`B=2/4/8`)** | Could consume the 3-reset budget. | Strict staged protocol (`preflight_check.py` `<= 256 B` DM-RISC stack + paper CB table -> S1 tiny 30s -> S2 1-chip -> S3 4-chip -> full model + zero-alloc audit + dispatch ping). |
| **DeepSeek hot-expert hit rate shift off calibration profile** | Lower hit rate raises CPU MXFP4 bytes/tok above `1.53 GB` (`> 35 ms/tok`). | Integrate `fnx.usage` served-traffic routing counter from day 1 of M5; support DSpark multi-token batching (amortizes CPU expert reads across 3–4 tokens) and optional `--experts 5` (`27.4 ms` floor). |
| **DeepSeek BFP4_B conversion of MXFP4 hot experts** | Shared exponent per 16 vs per 32 (MXFP4) is near-exact but must be verified on DeepSeek's Sinkhorn HC + CSA layers. | Gate BFP4_B hot experts against `strata-dsv41` MXFP4 reference on 1-layer and full-stack KL/top-1 before enabling; fall back to BFP8_B for sensitive early layers if needed. |
| **NVMe engram tail latency under concurrent reads** | Uncached random 4 KB SSD reads could stall decode steps. | Use `O_DIRECT`/preadv prefetching (`ds4_engram_io.hpp` pattern) overlapping engram reads with layer 0 / layers 2–13 device compute, and pin hottest engram buckets in free host RAM (`~40–60 GiB` spare). |
