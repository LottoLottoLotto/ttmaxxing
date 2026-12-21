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
| **Hot routed experts (on cards)** | `288.8 GB` total | `6,197` MXFP4 experts (`116.5 GB`) | **Sized for `>= 1.0 GiB/chip` DRAM margin** (`31.0 - 4.0 dense - 1.5 KV/traces - 1.0 margin = 24.5 GiB/chip` = **`98.0 GiB` max** for experts; see §4.4 options (a)–(d): `2,750` BFP8_B / `5,400` BFP4_B / `5,550` native MXFP4 / `10,500` 2-bit codebook) |
| **Cold routed experts (on CPU RAM)** | Remainder | `9,163` experts (`172.3 GB` in 251 GB RAM) | **Remainder in exact MXFP4 (`18.80 MB/expert`) in `249 GiB` RAM:** `~184–187 GB` (`171–174 GiB`) for options (a)/(c) (`~75 GiB` RAM free); `237.1 GB` (`220.8 GiB`) for (b) BFP8_B (tight: `~28 GiB` RAM free); `91.4 GB` (`85.1 GiB`) for (d) 2-bit (`~164 GiB` RAM free). |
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

### 4.4 DeepSeek Hot-Expert Format Design Decision (Sized for `>= 1.0 GiB/chip` Margin)

**Why `MXFP4 -> BFP4_B` is NOT near-exact:** On NemoChonk's identical `MXFP4 -> BFP4_B` format pair (`[measured]`, `quant/run_stage1_experts.py`), only **~82%** of MXFP4 values are representable on Blackhole's `BFP4_B` grid (shared exponent per 16 vs per 32), plain min-MSE `BFP4_B` dropped routing to **`90.4%`** / top-1 **`80.6%`** (vs **`96.9%`** / **`89.9%`** yardstick), and GPTQ did not close the gap. Hot-expert format is therefore an explicit design decision with **four costed options**, all sized to keep **`>= 1.0 GiB/chip` free DRAM margin** (`<= 24.5 GiB/chip` = `98.0 GiB` total for hot experts, plus `4.0 GiB/chip` dense + `1.5 GiB/chip` KV/traces <= `30.0 GiB/chip` out of `31.0 GiB/chip` allocatable):

| Option | Card Experts (`<= 98 GiB`, Margin/Chip) | `profile-2.25.bin` Hit Rate (`[measured]`) | CPU Experts / tok (MXFP4 GB) | **DDR5 Read Floor (`[inference]` @ `46.43 GB/s`)** | Quality, Feasibility & Staged-Protocol Cost |
|---|---:|---:|---:|---:|---|
| **(a) `BFP4_B` re-grid** (`18.54 MiB/exp`) | `5,400` (`24.45 GiB/chip`, **`1.05 GiB` margin**) | `64.91%` | `84.2` (`1.583 GB`) | **`34.1 ms/tok`** (`29.3 tok/s`) | **LOSSY** (NemoChonk `[measured]` cost above). Reuses stock/K1 BFP4 path; zero new kernel risk, but likely fails quality gate without calibration/hybrid layers. |
| **(b) `BFP8_B` exact** (`35.86 MiB/exp`) | `2,750` (`24.08 GiB/chip`, **`1.42 GiB` margin**) | `44.66%` | `132.8` (`2.497 GB`) | **`53.8 ms/tok`** (`18.6 tok/s`) | **100% exact** (MXFP4 fits in BFP8_B 7-bit mantissa). Zero new kernel risk, **best bring-up default for M5 correctness**, but slowest CPU floor (`53.8 ms/tok`) and tight host RAM (`221 GiB` cold experts in `249 GiB`). |
| **(c) Custom native MXFP4 kernel** (`17.93 MiB/exp`) | `5,550` (`24.30 GiB/chip`, **`1.20 GiB` margin**) | `65.87%` | `81.9` (`1.540 GB`) | **`33.2 ms/tok`** (`30.1 tok/s`) | **100% exact at MXFP4 size.** Reader/SFPU unpacks `e2m1` nibbles + `E8M0` per-32 scale into BF16/FP32 tiles on the fly. Feasible on Blackhole (~1–2 wks staged protocol: S1 tiny 30s -> S2 1-chip -> S3 4-chip, `<= 256 B` DM-RISC stack guard); risk: unpack throughput vs DRAM BW and reset-budget exposure. |
| **(d) 2-bit codebook experts** (`~9.49 MiB/exp` @ `2.25 bpw`) | `10,500` (`24.33 GiB/chip`, **`1.17 GiB` margin**) | `89.61%` | `24.9` (`0.469 GB`) | **`10.1 ms/tok`** (`99.0 tok/s`) | **Highest speed unlock** (drops CPU floor `3.3×`!), **quality UNKNOWN on DeepSeek-V4.1-Flash** until simulated on CPU against the reference (cf. `docs/DEEPSEEK41.md` `2.25 bpw` IQ2_XS KL `0.107` / PPL `+7.3%` `[reported]`). Blackhole has no native codebook format -> requires custom LUT dequant kernel (~2 wks staged protocol, L1 LUT banking & unpack cost). |
| *Contrast: PCIe x4 stream* | *5,550* | *65.87%* | *81.9* (`1.540 GB`) | *`65.5 ms/tok` H2D alone* (`23.5 GB/s` `[measured]`) | **2× slower than CPU compute** — proves cold experts MUST compute on CPU (`TTMX_BRIEF.md` §4). |

**DSpark multi-token union effect on the CPU-expert floor (`[inference]`):**
- Verifying `M = 4` tokens (`1 + 3` drafts) reads the **union** of cold experts routed by all 4 tokens, NOT a single token's set.
- Using NemoChonk's `[measured]` temporal locality (`raw/placement_a4_usage.json`: lag-1 reuse `33.3%`, lag-4 reuse `50.4%`), a 4-token verify window touches **`~2.7×`** (`1 + 0.67 + 0.55 + 0.50`) as many unique experts as a 1-token step `[inference]` — and cold-tail experts (the ones on CPU) have equal or lower temporal reuse than hot experts.
- Therefore, at `2.5` accepted tokens/window, CPU bytes per accepted token are `~2.7 / 2.5 ≈ 1.08×` (roughly neutral); even at `3.3` accepted tokens/window, CPU bytes drop only `~18%` (`2.7 / 3.3 = 0.82×`) `[inference]`. DSpark primarily amortizes **on-card dense/attention/shared-expert compute**, giving at most modest (`~0–20%`) relief on the CPU cold-expert floor.
- **Recommended M5 progression:** Bring up DeepSeek on **(b) `BFP8_B` exact** first for bit-exact reference verification -> build **(c) native MXFP4 kernel** for exact `33.2 ms` floor -> simulate **(d) 2-bit codebook** on CPU against the reference before investing in a Blackhole LUT kernel.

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
| **DeepSeek hot-expert format (`BFP4_B` vs native MXFP4 vs 2-bit LUT)** | `BFP4_B` re-grid is lossy (`~82%` exact values, NemoChonk `[measured]` routing `90.4%` vs `96.9%`); native MXFP4 and 2-bit LUT require custom Blackhole kernels. | Start M5 on exact `BFP8_B` (`2,750` residents, `1.42 GiB/chip` margin) for correctness; then gate custom native MXFP4 kernel (`5,550` residents) under staged protocol, and simulate 2-bit codebook on CPU before any LUT kernel. |
| **NVMe engram tail latency under concurrent reads** | Uncached random 4 KB SSD reads could stall decode steps. | Use `O_DIRECT`/preadv prefetching (`ds4_engram_io.hpp` pattern) overlapping engram reads with layer 0 / layers 2–13 device compute, and pin hottest engram buckets in free host RAM (`~40–60 GiB` spare). |
