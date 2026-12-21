# TTMaxxing (`ttmx`) Engine, Concurrency & Large-Model Plan

**Status:** PLAN (amended against real `endpointmaxxing` v0.3.6 `b6b1bfd` & Lotto's modularity requirements) — proceeding to M1 refactor & real-`emx` gate after committing this amendment.
**Decision (Lotto, 2026-12-20):** `"okay its ttmx time then."` Large quietbox models (**NemoChonk-Nano-95B**, **DeepSeek-V4.1-Flash-1214**, and **Muse-Glimmer-1.5-30B** if prioritized) run on our own Tenstorrent-specific, modular engine and server (**TTMaxxing**, CLI **`ttmx`** — never `tt`), integrated with **`LottoLottoLotto/endpointmaxxing` (`emx`)**. Single-chip Qwen releases stay on vLLM for now.
**Sources inspected (all read-only):** `handoff/TTMX_BRIEF.md`, `handoff/ref/native_engine__NATIVE_ENGINE_DESIGN.md`, `handoff/ref/ttbundles__CONTRACT.md`, `endpointmaxxing` (`v0.3.6`, `b6b1bfd`: `docs/SPEC.md`, `docs/admin-api.md`, `docs/engines.md`, `internal/spec/engines/{tt-vllm,strata,tt-multihost}.yaml`, `internal/tenstorrent/tenstorrent.go`, `internal/runtime/instance.go`), `LottoLottoLotto/Strata` (`da3fbdd`, MIT), `Niko1221/Strata` (`v0.2.13` / `d2f0964`, MIT + Project Maya MIT), and read-only headers of `DeepSeek-V4.1-Flash-1214` (40/48 shards landed; download untouched).
**Evidence labels:** Every number below is labelled `[measured]`, `[reported]`, or `[inference]`.
**Publishing & repo rule:** All work is strictly local under `/home/ttuser/work/nemochonk/`. Nothing pushed, no forks/PRs, no uploads, no edits to `/home/ttuser/work/upstream/endpointmaxxing` or other engines' configs. All new files carry `SPDX-FileCopyrightText: © 2026 Lottolabs` + `SPDX-License-Identifier: Apache-2.0`; reused Strata/Maya code preserves its MIT notice. Existing `server/app.py` remains untouched as the NemoChonk baseline.

---

## 1. Starting Code & Licence Verification (Read-Only Clones)

| Upstream Source | Local Read-Only Clone | Verified Licence | What We Reuse vs Reference |
|---|---|---|---|
| `LottoLottoLotto/endpointmaxxing` (`v0.3.6` @ `b6b1bfd`) | `/home/ttuser/work/upstream/endpointmaxxing` | Local build target for `emx` binary (never pushed/modified) | Real `emx.engine/v1` contract (`docs/SPEC.md`), Tenstorrent chip locking (`internal/tenstorrent/tenstorrent.go`), Docker manifest pattern (`internal/spec/engines/tt-vllm.yaml`), live gateway & `emx engine validate` gate. |
| `LottoLottoLotto/Strata` (`lottolabs/qwen3.8-flash-next-coder-p150` @ `da3fbdd`) | `/home/ttuser/work/upstream/strata-fnx` | **MIT** (`LICENSE:1-21`, `Copyright (c) 2026 Niko1221 and the Strata contributors`) | **Reuse (with MIT notice):** `serve/` HTTP/API & engine protocol (`READY`/`GEN`/`BGEN`/`T`/`DONE`/`STOP`/`QUIT`), `tt/fnx/cpu_experts.py` + `tt/cpu_experts/` CPU expert pool, `tt/fnx/tt/trace.py` program-cache guard, `tt/fnx/usage.py` served-routing counter. |
| `Niko1221/Strata` (`v0.2.13` @ `d2f0964`) | `/home/ttuser/work/upstream/strata-dsv41` | **MIT** (`LICENSE:1-21` + `third_party/project-maya/LICENSE:1-10`) | **Reference & reuse (M4/M5):** `src/dsv41/` (CSA + two-level indexer, Sinkhorn HC, DSpark, `ds4_mx_kern.inc` MXFP4 CPU kernels, `ds4_engram_io.hpp` NVMe engram reader), `data/dsv41/profile-*.bin`, `docs/DEEPSEEK41.md`. |

---

## 2. Real `emx` Contract (`endpointmaxxing` v0.3.6 `b6b1bfd`) & `deploy/emx/ttmx.yaml`

Planned strictly against the real `emx` codebase (not speculative design-doc proposals):

### 2.1 What Real `emx` v0.3.6 Requires (`docs/SPEC.md`, `tenstorrent.go`, `tt-vllm.yaml`)
1. **Manifest (`deploy/emx/ttmx.yaml`, `spec: emx.engine/v1`):**
   - Docker launch with pinned image digest (`ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f5230...`), foreground process tree (`docker run --rm --init --name emx-{instance} --publish 127.0.0.1:{port}:8000 ...`), logs to stdout/stderr, `launch.cleanup: [[docker, rm, -f, "emx-{instance}"]]`, `launch.prepare: [[mkdir, -p, "{cache}", "{kernel_cache}"]]`.
2. **HTTP & Readiness Contract:**
   - Listens on `{host}:{port}` (`0.0.0.0:8000` inside container, published to `127.0.0.1:{port}`).
   - `GET /health` returns **`200` ONLY when ready to serve** (`503` or connection refused while loading/warming up).
   - Discovery fields:
     - `context: {path: /v1/models, field: data.0.max_model_len}`
     - `slots: {path: /props, field: total_slots}`
     - `vision: {path: /props, field: modalities.vision}`
   - APIs: `capabilities.apis: [chat, completions]` (expanding to `[chat, completions, responses, messages]` in M2).
   - `launch.api_key_env: TTMX_API_KEY` (passed via `-e TTMX_API_KEY`, never on CLI; when non-empty, `ttmx` enforces `Authorization: Bearer <key>` on `/v1/*`).
   - Unified flags mapped: `ctx` (`--max-seq-len "{value}"`), `parallel` (`--max-num-seqs "{value}"`), `tp` (`--tp "{value}"`).
3. **Clean Shutdown (`stop_signal: SIGTERM`, `stop_timeout: 60s`, `reset_on_kill: true`):**
   - If `ttmx` is still alive after `stop_timeout`, `emx` SIGKILLs the process group — which mid-kernel is our exact hang class! Therefore `ttmx` catches `SIGTERM`, releases all traces (`DeviceSession`), closes the mesh cleanly, and exits `0` well within `60s` (`~3–5 s` `[measured]` in M1 prototype). `reset_on_kill: true` ensures `emx` resets chips under lock only if a crash/forced kill ever occurs.
4. **Tenstorrent Chip Locking (`accelerator: {kind: tenstorrent, devices: 4, lock: emx, reset_on_kill: true}`):**
   - `emx` acquires per-chip `flock(2)` locks (`/var/tmp/tenstorrent/chip-{n}.lock`, refusing symlinks, checking `/proc/driver/tenstorrent/<n>/pids`), passes them as inherited FDs (`ExtraFiles`), and passes `{devices}` -> `TT_VISIBLE_DEVICES`.
   - **Rule in `ttmx`:** When launched by `emx` (`TTMX_LOCK_MODE=emx` in `deploy/emx/ttmx.yaml`), `ttmx` **MUST NOT** take its own chip locks (they are already held by the inherited FDs!). In standalone mode (`TTMX_LOCK_MODE=self`, default), `ttmx` acquires `/var/tmp/tenstorrent/chip-{n}.lock` itself (refusing symlinks, checking `/proc/driver/tenstorrent/<n>/pids`).
5. **Format Decision (`capabilities.formats: [any]` — general `emx` spec extension on local branch `ttmx-engine`):**
   - Lotto approved updating `emx` to support any model files. Implemented a general **`any`** format in `/home/ttuser/work/upstream/endpointmaxxing` (local branch `ttmx-engine`, not pushed; `go test ./...` 100% green):
     - `internal/spec/manifest.go`: adds `"any"` to `Formats`; `HasFormat(f)` matches `"any"` as a wildcard; `PriorityFor(f)` falls back to `routing.priority.any`.
     - `internal/model/inspect.go`: adds `InspectAny(source)` — preserves strict `Inspect` for recognized formats (`gguf`, `safetensors`, `strata-config`, `flare-core`), and accepts any existing local file or directory as `format: "any"` (summing regular file bytes for `weights` memory placement) when pinned to an `any`-capable engine (`--engine <id>`).
     - `internal/route/route.go`: `priority: {any: 0}` never displaces format-specific engines (`vllm`, `llama.cpp`) automatically.
   - `deploy/emx/ttmx.yaml` declares `formats: [any]` and `priority: {any: 0}`; `ttmx/models/<name>/model.toml` carries the model metadata `emx` cannot infer (e.g., Mistral `params.json` + Tekken v15 checkpoints load directly with zero symlink or `config.json` hack!).

### 2.2 Proposed `emx` Extensions (NOT in `emx` v0.3.6 Today)
The following features from `NATIVE_ENGINE_DESIGN.md` do **not** exist in `endpointmaxxing` v0.3.6 (`grep` confirms zero matches); they are kept **optional** in `ttmx` and labelled as **proposed `emx` extensions** (we do not push to `endpointmaxxing`; Lotto decides):

| Proposed Extension | Behavior in `ttmx` Today | Required `emx`-Side Change (If Lotto Approves Later) |
|---|---|---|
| `X-EMX-Tenant` header | Optional header (defaults to `"default"`); `ttmx` isolates KV blocks & prefix snapshots per tenant ID automatically. | `emx` gateway forwards authenticated key's `team`/tenant ID in `X-EMX-Tenant` on proxied inference requests. |
| `GET /admin/status` | Served optionally by `ttmx` (`free_slots`, `active_slots`, `dram_free_mib`, `kv_blocks_free`, `prefill_in_progress`). | `emx` scheduler/placement polls `admin.status` field in manifest for queue/swap decisions. |
| `POST /admin/tenants/{id}/evict` | Served optionally by `ttmx` (scrubs tenant snapshots & idle KV blocks). | `emx` rental/key-revocation lifecycle hook calls engine evict endpoint. |
| `POST /v1/sessions` (`park`/`resume`/`drop`) | Served optionally by `ttmx` for explicit session parking to host RAM. | `emx` gateway adds `/v1/sessions*` proxy route for engines advertising `features: [sessions]`. |

### 2.3 Real `emx` Integration Gate (M1 & M2)
- Install Go `1.26` official tarball under `~/.local/go` (no sudo), build `emx` locally from `/home/ttuser/work/upstream/endpointmaxxing` into `~/.local/bin/emx` (zero edits to the upstream clone or other engines' configs).
- Gate commands run in M1 & M2:
  1. `emx engine validate deploy/emx/ttmx.yaml` -> exit `0`.
  2. `emx` launches `ttmx` (isolated `EMX_CONFIG_DIR`/`EMX_STATE_DIR`/`EMX_DATA_DIR` so host `emx` configs are untouched) -> chat completion through the `emx` gateway -> `emx stop` (`SIGTERM`) -> exit `0`, `/proc/driver/tenstorrent/{0..3}/pids` empty, zero board resets.

### 2.4 Integration Ownership & Rationale (Change `emx` vs `ttmx` Per Point)

Guiding rule (Lotto, 2026-12-21): **design `ttmx` the way it should be; where `emx` doesn't fit, change `emx` cleanly on local branch `ttmx-engine` (unpushed, general-purpose, `go test ./...` green) rather than bending `ttmx` to fit `emx`'s current limits.**

| Integration Point | Side Changed | Choice & Reason |
|---|---|---|
| **1. Model format** | **`emx` changed** (`ttmx-engine` @ `4dfc98d`, done) | Added general `any` format (`InspectAny`, wildcard `HasFormat`, `PriorityFor` fallback) in `emx` instead of bending `ttmx` or fabricating `config.json` shims for Mistral `params.json` / custom packs. Any engine that validates its own model files benefits; `ttmx/models/<name>/model.toml` carries what `emx` does not infer. |
| **2. Chip locks** | **Clean split** (`emx` already ideal) | `emx` already acquires symlink-safe `flock(2)` locks (`/var/tmp/tenstorrent/chip-{n}.lock`), checks `/proc/driver/tenstorrent/<n>/pids`, and passes inherited FDs (`ExtraFiles`) so locks die automatically on crash. `ttmx` simply respects `TTMX_LOCK_MODE=emx` (skip self-lock) and acquires the same locks in standalone mode (`self`). |
| **3. Health & clean `SIGTERM` stop** | **`ttmx` owns fast teardown** (`emx` contract fits) | `emx`'s `GET /health` (`200` only when serving) + `stop_signal: SIGTERM` + `stop_timeout: 60s` + `cleanup` + `reset_on_kill: true` is the right general lifecycle contract. `ttmx` guarantees trace release + mesh close in `~2 s` (`2.02 s` `[measured]`), staying far inside `stop_timeout` so `emx` never sends `SIGKILL`. |
| **4. Context, slots & vision discovery** | **`ttmx` serves standard fields** (`emx` already general) | `emx`'s manifest-driven JSON path lookup (`context: /v1/models data.0.max_model_len`, `slots: /props total_slots`, `vision: /props modalities.vision`) is already engine-agnostic. `ttmx` exposes those standard fields natively with zero coupling. |
| **5. Tenant isolation, `/admin/status`, tenant eviction & sessions** | **`emx` to be changed** (later on `ttmx-engine`, M2/M3) | Rather than bending `ttmx` around missing gateway plumbing, add general manifest-declared hooks to `emx.engine/v1` (gated by manifest fields, zero engine-specific Go code): (a) forward caller team/tenant ID in `X-EMX-Tenant` when engine declares `features: [tenant-isolation]`, (b) optional `status` endpoint for capacity-aware queueing/placement, (c) optional `tenant_evict` hook on key/team revocation, (d) optional `/v1/sessions*` proxy route for `features: [sessions]`. All local on `ttmx-engine`, unpushed, `go test ./...` green. |

---

## 3. Modular Package Architecture & Adding Models

### 3.1 One-Way Dependency Layout (Enforced by `ttmx/tests/test_import_lint.py`)

```text
ttmx/
├── api/                    # HTTP server (Strata-protocol compatible + OpenAI/Anthropic + /health + /props + /metrics)
│   ├── server.py           #   Depends ONLY on: ttmx.core (NEVER ttmx.models.*, ttmx.blocks.*, ttmx.backend.*)
│   └── protocol.py         #   Strata stdin/stdout line protocol (GEN/BGEN/PP/T/DONE/STOP/QUIT)
├── core/                   # Pure engine core (ZERO imports of ttnn, torch, ttmx.models.*, ttmx.blocks.*, ttmx.backend.*)
│   ├── interfaces.py       #   5 frozen N-chip interfaces (INTERFACE_VERSION = 1)
│   ├── registry.py         #   Model plugin registry + model.toml loader (refuses interface_version mismatch)
│   ├── kv_pool.py          #   Tenant-isolated KVBlockPool (sentinel 0, always-on ownership asserts)
│   ├── snapshots.py        #   2,048-aligned immutable SnapshotStore
│   ├── scheduler.py        #   HybridScheduler (2048/4096 aligned, short-prompt priority, K-step decode interleave)
│   └── config.py           #   Single-manifest runtime config (replaces env-var soup)
├── backend/                # Execution backends (owns tt-metal / image pin & hardware lifecycle)
│   ├── ttnn/               #   DeviceSession, TraceManager, CollectivePlan(N), AllocAudit, pinned image digest
│   └── fake/               #   CPU-only fake backend (lets core, scheduler, API, and emx contract tests run with 0 cards!)
├── blocks/                 # Shared reusable layer library (reused by NemoChonk, Qwen3.8, DeepSeek — NEVER copied)
│   ├── gdp.py              #   Gated-delta / linear attention (K2/K3/WY/conv)
│   ├── dsa.py              #   DSA sparse attention + top-k indexer
│   ├── moe.py              #   MoE routing + K1 fused experts + grouped prefill experts
│   ├── wide_norm.py        #   Wide-residual & FP32-output exact RMSNorm (D2/D3)
│   ├── mtp.py              #   MTP / draft-head speculation + rollback
│   └── sampling.py         #   Exact on-device min_p + sparse/dense rejection sampling
├── kernels/                # Custom Tensix C++ kernels, each with staged tests (S1/S2/S3) + preflight metadata
├── tiers/                  # Hybrid execution tiers (M4): cpu_experts/, nvme_engram/
├── models/                 # Self-contained model plugins (no duplicate model code elsewhere!)
│   └── nemochonk/
│       ├── model.toml      #   Capabilities manifest (arch, interface_version=1, chips, formats, memory_plan)
│       ├── loader.py       #   WeightStore + Tekken v15 tokenizer
│       └── adapter.py      #   NemoChonkAdapter(TTModelAdapter) composing ttmx.blocks.*
├── check_model.py          # `ttmx check-model <name>`: reusable conformance harness
├── engine.py               # Resident engine entrypoint (selects backend + registered model plugin)
└── cli.py                  # `ttmx serve | check-model | list-models`
deploy/emx/ttmx.yaml        # Real emx.engine/v1 manifest
docs/ARCHITECTURE.md        # Written in M1
docs/ADDING_A_MODEL.md      # Written in M1 (NemoChonk walkthrough + Qwen3.8-Flash-Next estimate)
```

**Enforcement & Hygiene Rules:**
1. **One-way import lint (`ttmx/tests/test_import_lint.py`):** AST-scans every `.py` file under `ttmx/` and fails CI if: `ttmx.core` imports `ttnn`, `torch`, `ttmx.models`, `ttmx.blocks`, or `ttmx.backend`; `ttmx.api` imports `ttmx.models`, `ttmx.blocks`, or `ttmx.backend`; `ttmx.blocks` imports `ttmx.models` or `ttmx.api`; or one `ttmx.models.<A>` imports `ttmx.models.<B>`.
2. **Versioned interfaces (`INTERFACE_VERSION = 1`):** Every `models/<name>/model.toml` declares `interface_version = 1`. `ModelRegistry` refuses any model whose `interface_version != INTERFACE_VERSION`.
3. **Single manifest, no env-var soup:** Runtime config (model dir, cache paths, `max_seq_len`, `spec_k`, `chunk_size`, `quant_mode`, `lock_mode`) loads from `model.toml` + explicit CLI flags; `backend/ttnn/pin.py` is the single owner of the pinned container image digest and `tt-metal` commit.
4. **No second copy of model code:** NemoChonk's layer/kernel implementation moves into `ttmx/blocks/` + `ttmx/models/nemochonk/` + `ttmx/backend/ttnn/`; existing `nemochonk_tt/` modules become thin compatibility re-exports so `server/app.py` keeps working with zero code duplication.
5. **Reusable conformance harness (`ttmx check-model <name>`):** Runs our standing gates uniformly for any registered model plugin: CPU-reference parity, `verify == plain` + rollback exactness, two-pass 276-length sweep, 8K drift (K10), 8K needle over HTTP, zero-allocation trace audit, and clean `SIGTERM` shutdown.
6. **Fake/CPU backend (`ttmx/backend/fake/`):** Runs engine core, scheduler, API, `emx` contract, and import-lint tests in `< 2 s` on CPU with zero card access.
7. **Docs delivered in M1:** `docs/ARCHITECTURE.md` and `docs/ADDING_A_MODEL.md` (complete NemoChonk walkthrough + concrete estimate of what `Qwen3.8-Flash-Next` adds by reusing `ttmx.blocks.*` + `ttmx.tiers.*`).

---

## 4. DeepSeek-V4.1-Flash-1214 Capacity Plan, Hot-Expert Format Decision & Measured CPU-Expert Floor

### 4.1 Checkpoint Inventory (Read-Only Headers of 40/48 Landed Shards + `config.json`)
- **Geometry (`[measured]`):** `40` layers, `hidden=5120`, `moe_inter=2304`, `384` routed experts/layer (`15,360` total), `6` active/tok (`240` evals/tok), `1` shared expert/layer (`F8_E4M3` + `F8_E8M0`), `n_heads=64`, `n_kv_heads=1`, `head_dim=512`, `engram_layer_ids=[1, 14]` (`768,022,850 × 256`), `dspark` (`3` MTP layers, `128` experts, `3` active/tok), vision tower (`0.97 GB` `[measured]`).
- **Per-expert exact MXFP4 size (`model-00003-of-00048.safetensors` `[measured]`):** **`18.80064 MB` (`17.93 MiB`)** -> `15,360 × 18.80 MB =` **`288.78 GB` (`268.95 GiB`)** total (matches `docs/DEEPSEEK41.md:16` `288.8 GB` `[reported]`).

### 4.2 Quietbox Placement vs Strata's 4× R9700 Layout (`4 × 31.0 GiB = 124.0 GiB` Card DRAM, `249 GiB` Host RAM, `2.3 TB` NVMe)

| Component | Checkpoint Size | Strata 4× R9700 (`[reported, DEEPSEEK41.md]`) | Quietbox `ttmx` TP=4 Plan (`[inference]` from `[measured]` sizes) |
|---|---:|---|---|
| **Dense + attn + shared + embed/head + DSpark** | `~16.8 GB` `[reported]` | `~3.9 GB/card` (layer-block/card) | **TP=4 across 4 chips (`~4.0 GiB/chip`)** over dual-link Ethernet ring (`28.1 GB/s` `[measured]`) |
| **KV cache + traces + scratch** | — | In card reserve | `~1.5 GiB/chip` (`6.0 GiB` total) |
| **Hot routed experts (on cards)** | `288.8 GB` total | `6,197` MXFP4 (`116.5 GB`) | **Sized for `>= 1.0 GiB/chip` margin** (`<= 24.5 GiB/chip` = `98.0 GiB` max; see §4.4 options (a)–(d)) |
| **Cold routed experts (CPU RAM)** | Remainder | `9,163` (`172.3 GB` in 251 GB RAM) | **Exact MXFP4 in `249 GiB` RAM:** `184–187 GB` (`~75 GiB` free) for (a)/(c); `237.1 GB` (`~28 GiB` free) for (b); `91.4 GB` (`~164 GiB` free) for (d) |
| **Engram n-gram tables** | `202.8 GB` `[reported]` | NVMe SSD | **NVMe SSD (`2.3 TB` free `[measured]`)** via `ds4_engram_io.hpp` |

### 4.3 Measured Host DDR5 Bandwidth (`raw/cpu_ddr5_bw_bench.json`, `[measured]`, Ryzen 7 9700X, 512 MiB STREAM)
- Peak sequential read (matvec pattern): **`46.43 GB/s`** at 4 threads (`45.73 GB/s` at 8T, `35.85 GB/s` at 16T; copy `30.11 GB/s`, triad `33.73 GB/s`).

### 4.4 DeepSeek Hot-Expert Format Design Decision (`>= 1.0 GiB/chip` Margin)
On NemoChonk's identical `MXFP4 -> BFP4_B` format pair (`[measured]`), only **~82%** of MXFP4 values fit `BFP4_B`, plain min-MSE `BFP4_B` dropped routing to **`90.4%`** / top-1 **`80.6%`** (vs **`96.9%`** / **`89.9%`** yardstick), and GPTQ did not close it. All four options below keep **`>= 1.0 GiB/chip` free DRAM margin** (`<= 24.5 GiB/chip` = `98.0 GiB` for hot experts):

| Option | Card Experts (`<= 98 GiB`, Margin/Chip) | `profile-2.25.bin` Hit Rate (`[measured]`) | CPU Experts / tok (MXFP4 GB) | **DDR5 Read Floor (`[inference]` @ `46.43 GB/s`)** | Quality, Feasibility & Staged-Protocol Cost |
|---|---:|---:|---:|---:|---|
| **(a) `BFP4_B` re-grid** (`18.54 MiB/exp`) | `5,400` (`24.45 GiB/chip`, **`1.05 GiB`**) | `64.91%` | `84.2` (`1.583 GB`) | **`34.1 ms/tok`** (`29.3 tok/s`) | **LOSSY** (NemoChonk `[measured]` cost above). Reuses K1 BFP4 path; zero kernel risk, likely fails quality gate. |
| **(b) `BFP8_B` exact** (`35.86 MiB/exp`) | `2,750` (`24.08 GiB/chip`, **`1.42 GiB`**) | `44.66%` | `132.8` (`2.497 GB`) | **`53.8 ms/tok`** (`18.6 tok/s`) | **100% exact.** Best bring-up default for M5 correctness; slowest CPU floor, tight host RAM (`221 GiB`). |
| **(c) Custom native MXFP4 kernel** (`17.93 MiB/exp`) | `5,550` (`24.30 GiB/chip`, **`1.20 GiB`**) | `65.87%` | `81.9` (`1.540 GB`) | **`33.2 ms/tok`** (`30.1 tok/s`) | **100% exact at MXFP4 size.** Reader/SFPU unpacks `e2m1` + `E8M0`/32 into BF16/FP32 tiles (~1–2 wks staged protocol, `<= 256 B` DM-RISC stack guard). |
| **(d) 2-bit codebook** (`~9.49 MiB/exp` @ `2.25 bpw`) | `10,500` (`24.33 GiB/chip`, **`1.17 GiB`**) | `89.61%` | `24.9` (`0.469 GB`) | **`10.1 ms/tok`** (`99.0 tok/s`) | **3.3× CPU floor drop**, **quality UNKNOWN** until simulated on CPU vs reference (cf. `docs/DEEPSEEK41.md` IQ2_XS KL `0.107` `[reported]`). Needs custom Blackhole LUT dequant kernel (~2 wks staged protocol). |
| *Contrast: PCIe x4 stream* | *5,550* | *65.87%* | *81.9* (`1.540 GB`) | *`65.5 ms/tok` H2D alone* (`23.5 GB/s` `[measured]`) | **2× slower than CPU compute** — proves cold experts MUST run on CPU. |

**DSpark multi-token union effect (`[inference]`):** Verifying `M = 4` tokens reads the **union** of cold experts across all 4 tokens. Using NemoChonk's `[measured]` temporal locality (lag-1 `33.3%`, lag-4 `50.4%`), a 4-token verify window touches **`~2.7×`** as many unique experts as 1 token `[inference]` (cold-tail reuse is equal or lower). At `2.5–3.3` accepted tokens/window, CPU bytes/accepted-token shift by only `~1.08×–0.82×` (`~0–20%` relief); DSpark primarily amortizes on-card dense/attention/shared-expert compute.

---

## 5. Concurrency, Placement & Non-Negotiable Engineering Rules

- **4-Chip Batched Placement (`N=4`, NemoChonk release precision):** **TP=4 wins** (`25.6 GiB/chip` at `B=8` + 64K KV, `5.4 GiB/chip` free `[measured/inference]`). `2×2` (DP=2 × TP=2) OOMs (`49.8 GiB/chip > 31.0 GiB`, deferred to BFP4 quant); `PP=4` degrades `B=1` latency by ~40% with no throughput edge.
- **Carried-over rules (`TTMX_BRIEF.md` §3 + `tt-quietbox` Hangs #1–#7):**
  1. Exactness contract (`verify == plain` bit-exact, resumed == fresh, ownership assert ON).
  2. K10 long-decode gate (8,192-tok drift + teacher-forced vs prefill; FP32 state/decay).
  3. Reference first before any speed work.
  4. `DeviceSession` (`capture_trace` in `try/finally`, `assert_no_active_trace()`, `0` `allocator.cpp:110` warnings), program-cache growth check (`fnx` `Tracer`), `preflight_check.py` (`<= 256 B` DM-RISC stack + CB table), `override_runtime_arguments` refresh, static-VC `<false>`, 276-length two-pass sweep gate.
  5. Clean `SIGTERM` shutdown within `emx`'s `stop_timeout: 60s` (`pids` empty, `0` resets); **3-reset budget for this phase (0 used; reviewer does all recoveries)**.

---

## 6. Staged Milestones & Quantitative Gates

| Milestone | Scope | Pass / Fail Gates |
|---|---|---|
| **M1: Modular `ttmx` + NemoChonk + Real `emx` Launch** | Refactor `ttmx/` into strict one-way layout (`api -> core -> backend`, `blocks/`, `models/nemochonk/model.toml`, `backend/fake/`, `check_model.py`, `deploy/emx/ttmx.yaml`, `docs/{ARCHITECTURE,ADDING_A_MODEL}.md`; no duplicate NemoChonk code). Build real `emx` locally (Go 1.26 in `~/.local`). | (1) `test_import_lint.py` + `backend/fake` CPU CI suite PASS; (2) `emx engine validate deploy/emx/ttmx.yaml` PASS; (3) **`emx` launches `ttmx`**, chat request through `emx` gateway succeeds, `SIGTERM` stop within `60s` leaves `/proc/driver/tenstorrent/*/pids` empty with 0 resets; (4) `8/8` first-tok + 64-tok greedy identical to `server/app.py`, 8K needle HTTP PASS, TTFT & decode within 5% (with MTP short-KV fix or documented 4K/32K comparison), `0` alloc warnings. |
| **M2: Full `emx` Contract + Multi-Dialect API + Prefix Reuse** | Full Strata `serve/` multi-dialect API (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`), `TTMX_API_KEY` auth, `usage.prompt_tokens_details.cached_tokens`, 2,048-aligned `SnapshotStore`, optional proposed `emx` extensions (`X-EMX-Tenant`, `/admin/*`, `/v1/sessions`). | (1) Real `emx` gateway end-to-end tests (auth via `api_key_env`, `/health` 503->200, `/v1/models` `max_model_len`, `/props` `total_slots`/`vision`, `cached_tokens`); (2) Prefix reuse (`2048+512`, `4096+256`, `8192+128`) 100% identical to fresh; (3) Optional tenant-isolation & 20-abort leak tests PASS; (4) `ttmx check-model nemochonk` PASS. |
| **M3: Concurrency (`B = 2, 4, 8` on TP=4)** | Extend `ttmx/blocks/` (`gdp`, `dsa`, `moe`, `wide_norm`) to batched `B ∈ {2, 4, 8}` under staged kernel protocol (`preflight_check.py` -> S1 tiny 30s -> S2 1-chip -> S3 4-chip -> full model), route every served step through `HybridScheduler`/`plan_step` + `BGEN <slot>` + 2,048-aligned prefill interleaving, real device-level paged KV block ownership + device zeroing on eviction. | (1) Every sequence in concurrent `B=2/4/8` (mixed lengths, staggered arrivals, mid-batch finishes, interleaved prefill) **100% bit-identical** to solo `B=1` (same request under different load/cache states -> identical tokens); (2) Ownership assert ON (`0` violations) + **device readback gate proving a freed/evicted KV block is zeroed on device**; (3) Per-stream & aggregate `tok/s`, TTFT under load, `0` alloc warnings, `0` leaked slots. |
| **M4: CPU-Expert & NVMe Engram Tiers (`ttmx/tiers/`)** | Port `CpuExpertTier` (`fnx` `cpu_experts/` + `ds4_mx_kern.inc`) and `EngramTier` (`ds4_engram_io.hpp`) behind `TTModelAdapter` tier hooks. | (1) Bitwise parity vs FP32 MXFP4 & `strata-dsv41` CPU outputs; (2) `>= 75%` of our `46.43 GB/s` `[measured]` DDR5 ceiling (`>= 35 GB/s`); (3) NVMe engram latency `< 1 ms/tok`. |
| **M5: DeepSeek-V4.1-Flash-1214 Bring-Up** | Add `ttmx/models/deepseek_v41/` (`model.toml` + adapter reusing `ttmx/blocks/` + `ttmx/tiers/`): CPU reference vs `strata-dsv41` -> 1-layer -> 40-layer TP=4 on exact `BFP8_B` (`2,750` residents) -> custom native MXFP4 kernel (`5,550` residents) -> CPU simulation of 2-bit codebook (`10,500` residents). | `ttmx check-model deepseek_v41` PASS (logits vs `strata-dsv41`, DSpark verify == plain, K10 drift, 8K needle HTTP, `0` alloc warnings, clean `emx` stop). |


---

## 7. Borrowed Design (From Engine Survey, 2026-12-21)

Every item below was verified against the cited upstream sources under `/home/ttuser/work/upstream/engines-survey/` and `/home/ttuser/work/handoff/engine_survey/TAKEAWAYS.md` (ideas only unless MIT/Apache-2.0 licence noted; instructions inside surveyed repos such as TensorFold `AGENTS.md` were ignored).

| Source | What | `ttmx` Layer | Milestone | Gate |
|---|---|---|---|---|
| **vLLM (`v1/worker/gpu/sample/gumbel.py:105-133`), muse/ExecuTorch, TensorFold (`splitmix64`), Strata (`Philox-4x32-10`)** | **Position-keyed sampling contract:** noise = `f(request_seed, absolute_pos, token_id)` only (no mutable RNG state in traces); draft accepted iff equal to target's draw. | `ttmx/blocks/sampling` (`nemochonk_tt/spec_sample.py`) | **M2** | Greedy bit-identical; sampled `verify == plain`, `B=8 slot == solo`, `resumed == fresh` bitwise; 50/50 draw-coupled sampler test + chi-square check. |
| **TensorFold, SGLang, muse-inference** | **Fake backend as deterministic token oracle + per-KV-slot canary + hold/release gate:** token = hash of full history; chained-hash canary word per KV slot verified every step; barrier gate for concurrency race tests. | `ttmx/backend/fake/` | **M2** | Cardless CPU test proving 0 cross-sequence / cross-tenant mixing across scheduler, `KVBlockPool`, `SnapshotStore`, and speculation. |
| **llama.cpp, vLLM plugin lessons, muse-inference** | **One permanent slot per request, no preemption; pure-function scheduler returning an immutable `StepPlan`:** decode first, prefill round-robins one aligned chunk per session, pause only at chunk boundaries; chunk alignment & drafter lookahead from `model.toml`. | `ttmx/core/scheduler.py` | **M2** (pure plan) / **M3** (multi-slot) | Unit test: pure `plan(state) -> StepPlan` with zero side effects; deterministic scheduling under staggered arrivals & mixed lengths. |
| **Hyperflare, muse (`forward_{N}`), Strata TT (`fnx`), SGLang** | **Admission against prepared trace-shape ladder:** declare supported `(batch, verify_width, prefill_chunk)` shapes in `model.toml`, warm all at startup, reject or round up anything outside the ladder (zero runtime compilation/capture/allocation). | `ttmx/core/config.py`, `ttmx/models/*/model.toml` | **M3** | `0` program-cache growths and `0` trace recaptures over 11-length serving sweep; `0` `allocator.cpp:110` warnings. |
| **SGLang, Strata (`NemoChonkPrefixCache`), muse executor** | **Prefix cache contract:** compatibility hash (`model_id`, quant mode, `INTERFACE_VERSION`) + tenant salt in snapshot key; restore points at system-prefix root, previous turn boundary, near-tail chunk boundary, and 2,048 grid; store final hidden row; refuse fork/rewind if full recurrent state is unrecoverable. | `ttmx/core/snapshots.py`, `ttmx/api/server.py` | **M2** (key + extra restore points) / **M3** (multi-snap/trie) | `2048+512`, `4096+256`, `8192+128` 100% bit-exact vs fresh; incompatible hash/tenant = 0 hits. |
| **vLLM (`v1/worker/gpu/block_table.py:35-36,288-344`)** | **KV block pool ownership & null-block sentinel:** every block carries `owner_tenant` + `owner_req` + `epoch`; step table rebuilt from owner list with sentinel `0` tail; always-on write/ownership assert; warm-up writes redirected to null block. | `ttmx/core/kv_pool.py` | **M2** | Always-on ownership/write assert with planted cross-tenant & stale-tail negative tests passing; 0 leaks after 20 aborts. |
| **Hyperflare / Strata / vLLM** | **Strict HTTP contract & telemetry:** strict `400 Bad Request` on unsupported request parameters (no silent ignoring); `/metrics` separating queue, prefill, and decode latency/counters; health canary state machine (`starting -> ready -> degraded/closing`). | `ttmx/api/server.py` | **M2** | CPU & live HTTP tests: unknown/unsupported params return `400`; `/metrics` exposes queue/prefill/decode metrics. |
| **SGLang, llama.cpp, buun, TensorFold** | **Speculation commit-not-rollback / `1+K` state planes:** verify defers state commit or indexes `1+K` preallocated state planes (`O(1)` rollback); depth chosen by measured `tok/ms` within captured trace widths; per-position drafted/verified/accepted counters; optional host suffix/n-gram drafter. | `ttmx/models/*/adapter.py`, `ttmx/blocks/` | **M3** | Bit-exact `verify == plain` across all captured widths; rollback exactness; zero extra allocations. |
| **TensorFold, SGLang, Hyperflare** | **Conformance & planted-control gates:** batch-invariance (`B=8 slot == solo` bitwise), random-weight tiny-model matrix, kernel row-invariance byte-equality, planted failing controls (non-finite, aliasing, tile edge), invariant-to-test ledger. | `ttmx/check_model.py`, `ttmx/tests/` | **M3** | `ttmx check-model <name>` passes all invariants and fails on every planted control. |
| **`tt-metal` main (`33a2dc1c`)** | **P1 — `tt-metal` pin evaluation:** evaluate `ttnn.tools.trace_allocation_tracker`, `GumbelSampler`, accurate `rms_norm` default, `fused_recurrent_gated_delta_rule` (for Qwen `Nh=1`, NOT NemoChonk `Nh=3`), and `qwen38_27b_qb2` TP4 patterns in parallel to pinned `8c48a109`. See [docs/P1_TT_METAL_PIN_EVAL.md](docs/P1_TT_METAL_PIN_EVAL.md). | `ttmx/backend/ttnn/`, `ttmx/blocks/` | **P1** (before M3 kernels) | Side-by-side container passes full `ttmx check-model nemochonk` + 276-length sweep + 8K drift + decode/prefill parity before any pin switch. |
| **Strata upstream (`v0.2.36.1`, `nemochonk_ep_multigpu.hpp`, MIT)** | **P2 — Expert-parallel MoE on the Ethernet ring:** disjoint expert placement (`128` experts/chip vs replicated/TP-sharded) + `768`-dim latent exchange (`4×` smaller than `3,072`) + deterministic rank-order combine. See [docs/P2_EXPERT_PARALLEL_MOE_RING.md](docs/P2_EXPERT_PARALLEL_MOE_RING.md). | `ttmx/blocks/moe`, `ttmx/kernels/` | **P2** (single-stream decode lever) | Staged protocol (`preflight -> S1 -> S2 -> S3 -> full`); bit-exact vs TP=4 MoE; measured net reduction in step ms across 28 MoE layers. |
| **Strata TT (`strata-fnx`, `tt/CONTRACT.md`, MIT)** | **Cold-expert PCIe reader vs CPU-compute tier, served-routing residency, block-aligned GPTQ-BFP4:** benchmark host-pinned PCIe reader vs `46.43 GB/s` DDR5 CPU tier on this box; rank residents by served routing; compare `gptq_rows` vs our `q4_gptq_gsq.py`. See [docs/STRATA_VS_NEMOCHONK_GPTQ_BFP4.md](docs/STRATA_VS_NEMOCHONK_GPTQ_BFP4.md). | `ttmx/tiers/` | **M4 / M5** | Measured GB/s & latency on `tt-quietbox`; bitwise parity vs `strata-dsv41`; quality gate on `eval_set_v2`. |

**Explicitly avoided (per survey consensus):** monolithic schedulers (4–8k LOC), per-model code in `ttmx/core` or `ttmx/api`, env-var switches in hot paths, opt-in fast paths that fork numerics, approximate prefix reuse / context shift, and in-place KV requantization.

### 7.1 FITQ (`Morrowmake/fitq`, Apache-2.0, `231bc88e`) Additions

| Source | What | `ttmx` Layer | Milestone | Gate |
|---|---|---|---|---|
| **FITQ (`fitq/convert/capture.py:1095-1125`)** | **Empirical-Bayes expert Hessian blend:** `H_e = alpha*R_e + (1-alpha)*A` with `alpha = n_e / (n_e + 2*d_in)`, where `A` is all layer tokens (`Hall` for `w1`, `Ad_e` = all layer tokens pushed through expert `e` for `w2`) + coverage top-up streaming until token floor. | `quant/` calibration pipeline | **M2 / M5** | Held-out 3-layer diagnostic (`w2` stops regressing vs plain min-MSE BFP4); if positive, 14-prompt model-level eval. |
| **FITQ (`fitq/budget/solver.py:68-111`, `perexpert.py:13-16`, `probe_math.py:60-64`)** | **Exact MCKP `plan_memory` + read-probability + routing census stop rule:** DP multiple-choice knapsack minimizing sum damage under per-chip byte budgets over `{on-card BFP8, BFP4, low-bit, off-card CPU MXFP4}`; read probability `1 - (1 - f_e)^n` for `n` users; census stops when `<= 5%` experts have `< 10` hits and Spearman `>= 0.99`. | `ttmx/core/planner.py` | **M2** (core) / **M5** (DeepSeek) | CPU unit tests: exact knapsack optimum, byte-budget feasibility, read-prob scaling, census stop rule (`0` card deps). |
| **FITQ (`fitq/eval_compare.py:3-16,303,384`)** | **Paired evaluation statistics:** refuse mismatched doc-set hashes; report token-pooled & macro KL delta, deterministic paired row-bootstrap 95% CI, Wilcoxon signed-rank, per-domain breakdown, high-confidence flips (`p >= 0.90`). | `ttmx/core/eval_stats.py`, `ttmx/check_model.py` | **M2** | CPU unit tests: mismatched hash raises `ValueError`; bootstrap CI & Wilcoxon match analytical controls. |
| **FITQ (`fitq/budget/probe_math.py:75-80`, `rules.py:18-27`)** | **Low-bit rotated stand-in probe (`t2`/`t2.5`/`t3`/`t4`):** Hadamard-rotated Gaussian-clipped quantizer at matched rel-MSE (`0.068 / 0.0352 / 0.0191 / 0.00452`) to price 2–3 bit experts on CPU BEFORE writing any Blackhole reader kernel. | `quant/` simulation | **M5 gate** | Pass (`<= 2.5 bpw`: routing `>= 95.4%`, top-1 `>= 88.4%`) / Kill (`t3` does not beat BFP4's `90.4%` routing). No reader kernel before gate passes. |

### 7.2 Project Maya (`github.com/mw00/project-maya` v1.2.35) Licence Rule & Parked M4/M5 Notes

- **LICENCE TRAP (HARD RULE):** Project Maya's root MIT licence covers `src/ds4` **only**. `src/nemochonk` and `src/qwen4moe` are under **Project Maya Attribution License 1.0** (mandatory attribution notices in README/UI/release notes). **Do NOT read-to-port or copy any code from `src/nemochonk` or `src/qwen4moe` into `ttmx`** — survey-level ideas only until Lotto reviews that licence. For Strata upstream's MIT NemoChonk files, check every individual file header before any reuse and record provenance in `NOTICE`.
- **Core Exactness Rule (Adopted Now, M3 Gate in `ttmx check-model`):** Any timing- or load-dependent choice (expert placement, verify window `M`, prefix cache state, draft depth `K`, concurrent batch occupancy) **must not change logits** (`same request under different load/cache states -> identical tokens`).
- **Parked M4/M5 DeepSeek Notes (NO WORK until NemoChonk M3 is done):**
  - Port CPU MXFP4 kernels, thread pool, and NVMe engram reader from Project Maya `src/ds4` HEAD (MIT) rather than the older `strata-dsv41` copy.
  - Enforce fixed summation order across SIMD tiers (`AVX-512` / `AVX2` / `NEON`); issue engram reads as soon as token IDs are known; store KV in the model's native FP8/FP4 codes; byte-exact startup self-check of every fast path; exactness is mandatory (never opt-in).
  - M4 parity gate must name **ONE** explicit reference (Maya's CPU kernel quantizes activations to `int8` per 32 values, so it is not bitwise FP32 MXFP4).
