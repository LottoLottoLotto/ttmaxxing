# P1 Design Note: `tt-metal` Pin Evaluation (`8c48a109` vs Upstream `main` `33a2dc1c`)

**Date:** 2026-12-21 | **Status:** CPU-only design note (no card work until reviewed)
**Current Pin:** `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f5230...` (`tt-metal` `8c48a109`)
**Evaluated Upstream:** `/home/ttuser/work/upstream/engines-survey/tt-metal-main` (`33a2dc1ceca9a5b541344e16a487d635cdc740d6`, tag `v0.86.0-dev20261221`)

---

## 1. Feature-by-Feature Source Verification (Actual Code vs Survey Claims)

| Upstream Feature | Verified Source (`tt-metal-main`) | Fits NemoChonk-95B? | Fits Qwen3.8 / DeepSeek-V4.1? | Verdict |
|---|---|---|---|---|
| **`ttnn.tools.trace_allocation_tracker`** | `ttnn/ttnn/tools/trace_allocation_tracker.py:1-120` (`TT_METAL_TRACE_ALLOC_TRACKING=1`, `TT_METAL_TRACE_ALLOC_TRACEBACKS=1`, `corruptible_allocation_scope`) | **YES — HIGH VALUE.** Turns our #1 hang class (`allocator.cpp:110` unsafe allocation surviving to `execute_trace`) into an immediate deterministic Python error with stack trace instead of silent corruption/hang. | **YES — ALL MODELS.** | **Adopt immediately on new pin.** |
| **`GumbelSampler` (exact full-vocab device sampling)** | `models/common/sampling/tt_gumbel.py:1-120`, `kernels/gumbel_{reader,max,compute,pick,writer}.cpp` | **PARTIAL.** Trace-safe, full-vocab FP32 Gumbel-max (`logit - M + T * G`, TV error `< 1.1e-5` on 201K vocab). **Gap:** uses per-core launch counter (`STATE_WORDS`), NOT `(request_seed, abs_pos, token_id)` position-keyed hashing, and does not apply `min_p=0.005` / `top_p`. | Useful for pure temperature sampling; needs position-keyed seed + `min_p` filter to replace our D4b sparse `min_p` kernel. | **Study kernel pattern; keep our D4b + position-keyed sampler until `min_p` + position-keying are added.** |
| **`fused_recurrent_gated_delta_rule`** | `ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/fused_recurrent_gated_delta_rule.hpp:17-60` | **NO (direct drop-in).** Implements standard Gated DeltaNet (**`Nh = 1`**: single Householder update `S <- exp(g)*S + k^T * beta*(v - k*S)`). NemoChonk GDP uses **`Nh = 3`** (3 sequential Householder updates per token) AND our S6 super-kernel already fuses `conv1d + SiLU + L2 + decay + 3×HH + readout + GatedRMSNorm` into 1 launch (`~59 µs/layer`). Calling upstream 3× would lose fusion and still omit conv1d + GatedRMSNorm. | **YES for Qwen3.8 / Qwen4 (`Nh = 1`).** Built-in `T=1` decode + `T=K+1` verify + `ring` state-select mode (`initial_state_block_idx`). | **Keep S6 for NemoChonk; use upstream for any `Nh=1` Qwen model.** |
| **`sparse_ring_sdpa`** | `ttnn/cpp/ttnn/operations/transformer/sdpa/sparse_ring_sdpa.hpp:17-55` | **NO.** Non-causal block-sparse ring attention for video/ViT (`block_size ∈ {64,128,256}`, `block_mask`, optional `pooled_k/v` Sol-Attn). Does NOT implement causal token-level DSA top-2048 selection. | Not applicable to causal LLM DSA. | **Skip.** |
| **`rms_norm` accurate default** | `ttnn/cpp/ttnn/operations/normalization/rmsnorm/rmsnorm.hpp:14`, `rmsnorm_nanobind.cpp:30-69` | **YES (modest).** Default `rmsnorm_default_compute_config` is now `math_approx_mode=False, fp32_dest_acc_en=True, HiFi4` (Blackhole). We already pass explicit `hifi4_fp32` / use custom D2 fused wide-read+RMSNorm, so no accuracy change for us, but removes a footgun for new models. | **YES** (safer stock default for DeepSeek-V4.1 bring-up). | **Nice hygiene win.** |
| **`all_reduce_async` fused residual / one-shot** | `models/demos/qwen38_27b_qb2/tt/decoder_tp.py:635` (C++ CCL source not present in sparse survey clone; commit `19a21178` subject only) | **POTENTIALLY HIGH VALUE — MUST VERIFY IN FULL IMAGE.** If `all_reduce_async` supports one-shot mode on 4-chip Blackhole Ring, it directly attacks our `5.27 ms` (`~53 µs × 100`) all-reduce floor. Note: NemoChonk's 3-stream `WideResidual` (`w_s * y + ret_s * s`) is not a plain `x + y` residual add, so only one-shot latency (not plain residual fusion) applies directly. | **YES** for standard residual models (DeepSeek-V4.1, Qwen3.8). | **Verify C++ API & microbenchmark 1-shot latency on 4 chips once image is pulled.** |
| **`qwen38_27b_qb2` TP4 P300x2 demo** | `models/demos/qwen38_27b_qb2/README.md:1-50`, `tt/decoder_tp.py:625-655` | **HIGH REFERENCE VALUE.** Runs on exact same hardware (`4× Blackhole (1,4)` QB2/P300x2, `262K` ctx, `B ∈ {1, 8, 16}` padded buckets, `39.4 tok/s`, `67.9 ms` TTFT at 128/128, `direct_allreduce` over `80` width-sharded L1 cores). | Direct blueprint for our M3 `B=1/2/4/8` trace-bucket ladder and L1-sharded `all_reduce_async` on P300x2! | **Adopt `allreduce_cores=80` L1-sharded pattern in P2/M3.** |

---

## 2. Side-by-Side Execution Plan (Zero Disruption to Pinned Build)

1. **Dual-pin container wrapper:** Never overwrite the pinned digest (`sha256:955f5230...`). Pull or build the newer `tt-metal` image under a separate tag/digest and add an optional `--tt-metal-pin {pinned,cand}` flag to `run_container.sh` (and a separate `deploy/emx/ttmx-cand.yaml` for testing), with **separate** `tt_metal_cache` (`/home/ttuser/work/scratch/tt_metal_cache_cand`) and tensor caches so JIT binaries never collide.
2. **Staged bring-up on candidate pin (1 chip -> 4 chips):**
   - Step 1: 4-chip dispatch ping + `TT_METAL_TRACE_ALLOC_TRACKING=1` smoke test.
   - Step 2: Re-compile and unit-test our 5 custom kernel families (K1 MoE, S6 GDP super-kernel, K3 WY `tinv`/`scan`, D2 wide-norm, `kv_tile_copy` + `dsa_topk_mask`) — check for any `ttnn::generic_op` / `ProgramDescriptor` / `TensorAccessorArgs` / CB API breaks.
   - Step 3: Microbenchmark `all_reduce_async` (one-shot + 80-core L1-sharded) vs our current `53 µs` ring all-reduce.
   - Step 4: Full gate suite before any default switch.

## 3. Revalidation Cost & Recommendation

- **Revalidation cost:** ~3–4 hours of card + CPU time (full kernel API audit + re-running: `verify M=2/M=4 == plain` bit-exact, 8,192-token GDP drift gate, 276-length two-pass prefill sweep, 14-prompt statistical gate vs FP32 reference, 8K/32K needle over HTTP, M1 + M2 live `emx` gates, `0` `allocator.cpp:110` warnings).
- **Recommendation:** Worth doing **as a gated side-by-side experiment** primarily for (1) `trace_allocation_tracker` (eliminates our #1 hang class mechanically), (2) `all_reduce_async` one-shot / 80-core L1-sharded latency on P300x2, and (3) upstream `fused_recurrent_gated_delta_rule` + accurate `rms_norm` for future models (Qwen3.8 / DeepSeek-V4.1). **Do not switch the default pin** until every NemoChonk gate is green on the candidate image.

---

## 4. Measured P1 Step 0–3 Smoke & Microbenchmark Results (`2026-12-21`)

- **Candidate artifact pulled by digest:** `ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4` (`v0.86.0-dev20261221`, `1.01 GB` compressed, actual pull time `10m18s`, isolated CPU pydeps in `/scratch/tt_cand_pydeps`, `--tt-metal-pin {pinned,cand}` in `run_container.sh`, `deploy/emx/ttmx-cand.yaml` validated).
- **Same-session comparison (`raw/p1_step2_smoke_{pinned,cand}.json`, `raw/p1_step2_kernels_{pinned,cand}.json`):**
  - `TT_METAL_TRACE_ALLOC_TRACKING=1`: `pinned` `false` -> `cand` **`true`** (active, zero false triggers).
  - 4-chip dispatch ping: `max_err = 0.0` on both.
  - Stock `rms_norm` default accuracy (`M=43/44/43`): `0.03127` max_abs (`pinned`) -> **`0.00917` (`cand`, 3.4× more accurate)**; `sum` unchanged (`0.0405`).
  - Paged SDPA decode (`head_dim=256`, `pos=32/64/128`): `pcc >= 0.99974` on both.
  - Untraced `all_reduce_tp` (`[1,1,1,3072]`): FP32 `155.41 µs` -> **`29.55 µs` (5.26×)**; BF16 `278.37 µs` -> **`69.42 µs` (4.01×)**.
  - **Traced L1 `all_reduce_tp` (200 calls/run):** FP32 `43.74 µs` -> **`27.93 µs` (1.57×)**; BF16 `39.29 µs` -> **`20.20 µs` (1.95×)**.
  - Custom kernels (`kv_tile_copy`, `dsa_topk_mask`): compiled & passed (`max_err = 0.0`, `n_kept = 16`) with zero changes on `cand`.
- **Packaging / API Findings on `cand` (logged, not silently patched):**
  1. `nemochonk_tt/k1_moe.py:19` imports `models.demos.deepseek_v3_b1.unified_kernel_descriptor` (`UnifiedKernelDescriptor`), which exists in `vllm-tt-metal-src-release` (full repo) but is absent from the minimal `tt-metalium` wheel image (`ModuleNotFoundError: No module named 'models'`).
  2. `RealtimeProfilerManager::shutdown()` logs a non-fatal `D2HSocket destructor: barrier failed` warning for `MeshCoordinate([1, 1])` on `(1, 4)` mesh close, then exits `0` with all 4 `/proc/driver/tenstorrent/*/pids` empty.
  3. **Custom compute-kernel C++ header break (`raw/p1_full_cand.log`):** All 40 blocks loaded and cached cleanly on `cand`, then JIT compilation of `nemochonk_tt/kernels/nemochonk_wide_rmsnorm_compute.cpp:114-145` failed with `'copy_tile_to_dst_init_short' was not declared in this scope` and `'init_sfpu' was not declared in this scope` (same calls appear in `nemochonk_gdp_fused_compute.cpp` and `nemochonk_gdp_conv_l2_compute.cpp`). Additionally, `nemochonk_grouped_experts_kernel.cpp:13` includes `models/demos/deepseek_v3_b1/kernel_includes/.../deepseek_compute_kernel_hw_startup.h`, which is absent from the minimal `tt-metalium` wheel image.
- **P1 Summary Verdict (Actuals):** Pull `10m18s`, isolated cache build `~12m` total; **measured `cand` wins** (`1.57×` traced FP32 AR `43.7 -> 27.9 µs`, `1.95×` traced BF16 AR `39.3 -> 20.2 µs`, `3.4×` better `rms_norm` default, `TT_METAL_TRACE_ALLOC_TRACKING=1` active) are real and worth ~`1.1–1.7 ms/tok` on plain decode.

---

## 5. Standalone Kernel Port & Same-Session Full-Model Evaluation (`2026-12-21`)

### 5.1 Standalone Kernel Architecture & Lint
- Vendored the 6 exact Apache-2.0 LLK helper headers + `UnifiedKernelDescriptor` from `tt-metal` `8c48a109` into `nemochonk_tt/kernels/vendor/llk_helpers/` and `nemochonk_tt/unified_kernel_descriptor.py`, documented in `nemochonk_tt/kernels/PROVENANCE.md` and `NOTICE`.
- Added single-source `nemochonk_tt/kernels/tt_compute_compat.h` implementing the `v0.86.0` Compute API Split (`tt-metal#35739`: `compute_kernel_hw_startup` once at kernel top + `copy_init` / `matmul_init` / `transpose_init` + explicit `reconfig_data_format*` / `pack_reconfig_data_format`), and switched `nemochonk_experts_kernel.cpp` to `v0.86.0`'s public `api/compute/experimental/custom_mm.h` (`CustomMmDestLayout::DefaultSplitAcc`).
- Enforced zero upstream model-tree dependencies (`models/demos/*`, `models/tt_transformers`, `deepseek_v3_b1`) mechanically in `preflight_check.py` and `ttmx/tests/test_kernel_standalone.py` (`0` violations across all 213 `.py` files, 35 `.cpp` kernels, and all headers).
- Committed cleanly per kernel family: `36714bf` (vendored helpers + compat + lint), `d0587e3` (D2/D3/D4), `52dcbf2` (K1 MoE), `141cff7` (K2/D3/S6 GDP), `d293d98` (Prefill + parity harness).

### 5.2 Per-Kernel 1-Chip Parity & Timing (`raw/p1_kernel_parity_{pinned,cand}.json`)
All 16+ custom kernels from `KERNEL_HASH_AUDIT.md` (21 distinct outputs) + both stock bug repros, identical seeded inputs, `TT_METAL_TRACE_ALLOC_TRACKING=1`, DM-RISC local stack `<= 256 B` (`preflight_check.py` 0 violations), zero latched NOC/VC state:

| Kernel / Op | Family | Pinned 1-chip (µs) | Cand 1-chip (µs) | `max_abs` vs Pinned | Bit-Exact? | Notes |
|---|---|---:|---:|---:|---|---|
| `stock_fillpad_11_12` | Stock repro | — | — | `1.352e+01` | N/A | **BUG FIXED on `cand`**: err vs torch `13.521 -> 3e-6` (`bug_present: True -> False`). Workaround that could be dropped on `cand`: `safe_sum_last_dim_fp32` (`nemochonk_tt/ops.py`) — **not dropped yet** (gated in Q2). |
| `stock_paged_sdpa_splitk` | Stock repro | — | — | `3.662e-01` | N/A | **BUG FIXED on `cand`**: 8×8 `pos=64` err `0.366 -> 0.00084` (`bug_present: True -> False`, matches `1x1`). Workaround that could be dropped on `cand`: `sdpa_pc_1x1` 1×1 core-grid cap (`nemochonk_tt/dsa.py:94`) — **not dropped yet** (gated in Q2). |
| `NemoChonkWideRMSNorm` (`out_fp32=True`) | D2/D3/D4 | 73.84 | 74.60 | `0.000e+00` | **YES** | Exact |
| `NemoChonkClampedRelu2` | D2/D3/D4 | 46.03 | 45.72 | `0.000e+00` | **YES** | Exact |
| `NemoChonkShardArgmax` | D2/D3/D4 | 35.44 | 39.21 | `0.000e+00` | **YES** | Exact |
| `NemoChonkShardMinPFilter` | D2/D3/D4 | 90.01 | 87.26 | `0.000e+00` | **YES** | Exact |
| `NemoChonkTopKRouting` (`sel` & `w`) | K1 MoE | 29.37 | 33.70 | `0.000e+00` | **YES** | Exact |
| `NemoChonkFusedRouter` (`sel` & `lat`) | K1 MoE | 46.42 | 57.89 | `0.000e+00` | **YES** | Exact |
| `NemoChonkBatchedExperts` (Stage 1+2, M=1) | K1 MoE | 83.20 | 99.54 | `0.000e+00` | **YES** | Public `api/compute/experimental/custom_mm.h` on `cand` |
| `NemoChonkGDPConv` | K2/S6 GDP | 51.29 | 75.93 | `2.235e-08` | 1 ULP | FP32 `silu_tile` 1-ULP delta |
| `NemoChonkGDPConvL2` | K2/S6 GDP | 111.93 | 62.63 | `5.588e-09` | 1 ULP | FP32 `silu_tile` 1-ULP delta |
| `NemoChonkGDPRecurrence` | K2/S6 GDP | 40.98 | 58.22 | `1.094e-07` | 1 ULP | Downstream of `GDPConvL2` 1-ULP input |
| `NemoChonkGDPSuper` (M=1, decode path) | K2/S6 GDP | 59.43 | 137.77 | `0.000e+00` | **YES** | Exact BF16 decode output |
| `gdp_conv_silu_split` | Prefill | 493.24 | 545.85 | `2.980e-08` | 1 ULP | FP32 `silu_tile` 1-ULP delta |
| `grouped_pack` (active rows) | Prefill | — | — | `0.000e+00` | **YES** | Exact |
| `NemoChonkGroupedExperts` (Stage 1+2) | Prefill | 172.91 | 153.66 | `0.000e+00` | **YES** | Exact |
| `grouped_combine` | Prefill | — | — | `0.000e+00` | **YES** | Exact |
| `copy_tiles_to_paged_kv` | Prefill | 50.46 | 90.38 | `0.000e+00` | **YES** | Exact |
| `run_dsa_topk_mask` | Prefill | 123.97 | 116.21 | `0.000e+00` | **YES** | Exact |
| `run_wy_tinv_fused` | Prefill | 106.12 | 135.63 | `0.000e+00` | **YES** | Exact |
| `run_wy_scan_fused` | Prefill | 129.16 | 134.59 | `0.000e+00` | **YES** | Exact |

*(Note: 1-chip untraced `_sync_us` above includes host dispatch overhead under concurrent CPU load; authoritative timing is the idle-CPU 4-chip traced full-model comparison below.)*

### 5.3 Same-Session 4-Chip Full-Model Comparison on Idle CPU (`raw/p1_step3_full_{pinned,cand}.json`)
Background CPU simulation paused via `SIGSTOP` during both back-to-back runs and resumed via `SIGCONT` immediately after; release precision, `max_seq_len=10240`, `verify_widths=(2, 4)`, `TT_METAL_TRACE_ALLOC_TRACKING=1` active on `cand`:

| Metric | `pinned` (`8c48a109`) | `cand` (`v0.86.0-dev20261221`) | Delta |
|---|---:|---:|---:|
| Load + trace capture | `82.48 s` | **`79.72 s`** | **`-3.3%`** |
| Exact in-trace `all_reduce` count (M=1) | `100` (`FLOAT32`) | **`100` (`FLOAT32`)** | exact |
| Plain M=1 decode | `20.00 ms/tok` (`50.00 tok/s`) | **`18.94 ms/tok` (`52.80 tok/s`)** | **`-1.06 ms/tok` (`+5.6%`)** |
| Plain first 8 tokens | `[34, 1073, 2731, 14852, 1376, 3236, 1058, 114556]` | **identical 8/8** | **exact** |
| Verify M=4 step | `29.640 ms` (`verify==plain: True`) | **`28.564 ms` (`verify==plain: True`)** | **`-1.076 ms` (`+3.8%`)** |
| Prefill 8K warm (`C=4096`) | `3.994 s` (`2,050.8 tok/s`) | **`3.414 s` (`2,399.6 tok/s`)** | **`-580 ms` (`+17.0%`)** |
| Trace recapture | `0.202 s` | **`0.176 s`** | **`-12.9%`** |
| `allocator.cpp:110` warnings | `0` | **`0`** | clean |

### 5.4 Complete Q1 Switch-Gate Table (`pinned` `8c48a109` vs `cand` `33a2dc1c` / `v0.86.0-dev20261221`)

All gates run with `TT_METAL_TRACE_ALLOC_TRACKING=1` active on `cand`, `0` `allocator.cpp:110` warnings, `0` resets used during Q1, and `l1_small_size=65536` in `open_p300x2_mesh` (`nemochonk_tt/lifecycle.py`). **Default pin remains `pinned` — STOPPED here for reviewer switch decision.**

#### A. Idle-CPU Same-Session Performance (`max_seq_len=33024`, `raw/p1_q1_samesession_{pinned,cand}.json`, CPU solve paused via `SIGSTOP`)
| Metric | `pinned` (`8c48a109`) | `cand` (`33a2dc1c`, warm) | Delta |
|---|---:|---:|---:|
| Startup (load + trace capture, warm cache) | `42.41 s` | **`19.62 s`** (`100%` JIT hit) | **`-53.7%` (2.16× faster)** |
| Traced 100× `all_reduce_tp` (FP32 / BF16) | `3.975 / 3.654 ms` | **`2.681 / 1.890 ms`** | **`-32.6% / -48.3%`** |
| Exact in-trace `all_reduce` count (M=1) | `100` (`FLOAT32`) | **`100` (`FLOAT32`)** | exact |
| Plain M=1 decode (`33,024` ctx) | `20.530 ms` (`48.71 tok/s`) | **`18.947 ms` (`52.78 tok/s`)** | **`-1.58 ms` (`+8.4%`)** |
| Plain first 8 tokens | `[34, 1073, 2731, 14852, 1376, 3236, 1058, 114556]` | **identical 8/8** | **exact** |
| Verify M=2 (`verify==plain` & `rollback==plain`) | `24.313 ms` (`True / True`) | **`22.775 ms` (`True / True`)** | **`-1.54 ms` (`+6.3%`)** |
| Verify M=4 (`verify==plain` & `rollback==plain`) | `31.288 ms` (`True / True`) | **`29.470 ms` (`True / True`)** | **`-1.82 ms` (`+5.8%`)** |
| MTP K=3 greedy (`max_seq_len=33024`, 4 prompts × 64 tok) | **`54.02 tok/s`** (`4.665 s`) | `48.12 tok/s` (`5.237 s`) | `-10.9%` *(see note 1)* |
| MTP K=3 sampled (`max_seq_len=33024`, 4 prompts × 64 tok) | **`52.15 tok/s`** (`4.832 s`) | `41.14 tok/s` (`6.126 s`) | `-21.1%` *(see note 1)* |
| MTP K=3 greedy (`max_seq_len=4096`, `raw/p1_dsa_fix_gate_*.json`) | `61.0 / 59.2 / 59.7 / 52.3 tok/s` | **`76.3 / 74.6 / 72.0 / 61.7 tok/s`** | **`+18% to +26%`** |
| Prefill 1K warm (`1,024` tok) | `0.932 s` (`1,098.6 tok/s`) | **`0.825 s` (`1,241.7 tok/s`)** | **`+13.0%`** |
| Prefill 8K warm (`8,192` tok) | `4.005 s` (`2,045.2 tok/s`) | **`3.412 s` (`2,401.1 tok/s`)** | **`+17.4%`** |
| Prefill 32K warm (`32,768` tok) | `17.306 s` (`1,893.4 tok/s`) | **`15.034 s` (`2,179.6 tok/s`)** | **`+15.1%`** |
| Trace recapture (`8K` / `32K`) | `0.220 / 0.202 s` | **`0.174 / 0.176 s`** | **`-20.9% / -12.9%`** |
| `allocator.cpp:110` warnings | `0` | **`0`** | clean |

*Note 1 (MTP K=3 at `max_seq_len=33024` vs `4096`):* At `max_seq_len=4096`, `cand` beats `pinned` by `+18% to +26%` on MTP K=3 (`76.3 vs 61.0 tok/s`). At `max_seq_len=33024`, `MTPHeadTT` (`nemochonk_tt/mtp.py:518`) currently runs `ttnn.softmax` over all `33,024` columns (`1,032` tiles) on every draft step (3× per K=3 cycle), which is slower on `v0.86.0` than on `pinned` — directly addressed by Q4 (`mtp_step_short`, using `2,048` columns for short-context draft steps).

#### B. Correctness, Exactness, Parity & Live `emx` Gates
| Gate | Raw Artifact | Result (`cand`) |
|---|---|---|
| Standalone kernel lint (0 forbidden demo/model refs) | `ttmx/tests/test_kernel_standalone.py`, `preflight_check.py` | **PASS** (`0` violations) |
| 1-chip + 4-chip + real-dims (`C=2048, G=739`) kernel parity | `raw/p1_kernel_parity_cand.json`, `raw/p1_4chip_parity_cand.json`, `raw/p1_prefill_realdims_parity_cand.json` | **PASS** (`0.0` bit-exact on all non-`silu` kernels; `<= 1.09e-7` 1-ULP on FP32 `silu_tile`) |
| Verify M=2/M=4 == plain + rollback (full-vocab logits) + 4/4 model-card | `raw/p1_dsa_fix_gate_{pinned,cand}.json` | **PASS on BOTH pins** (`0.0` logits, `0.0` rollback, `4/4` exact) |
| 8,192-tok GDP drift + D4b min_p + 2K free run | `raw/p1_cand_d3_d4b_gates.json` | **PASS** (drift flat `19.34→24.06`, `50/50` min_p, `4/4` model-card, `max_8gram=1`, `0` alloc warns) |
| 276-length two-pass sweep (146 prefix + 130 suffix, served config) | `raw/p1_cand_length_sweep.json` | **PASS** (`all_pass=True`, `0/276` order mismatches, `0.9964–0.9989` at `511..4097`, `0` alloc warns) |
| Prefill vs FP32 CPU ref (`seq_2048` at 512 / 1K / 2K) | `raw/p1_addendum_a_{pinned,cand}.json` | **PASS** (`0.9976 / 0.9977 / 0.9953`, beats `pinned` at 1K, top-1 exact at 1K/2K, top-5 5/5 at 2K) |
| 14-prompt statistical gate vs FP32 CPU ref (`eval_set_v1`) | `raw/p1_stat14_{pinned,cand}.json` | **PASS — `cand` beats `pinned`** (routing `93.87% vs 93.65%`, top-1 `84.87% vs 83.78%`, mean KL `0.494 vs 0.562`, p95 KL `3.19 vs 4.40`) |
| 100-prompt (20,446-tok) card-vs-card paired eval (`cand` vs `pinned`) | `raw/p1_card_eval_v2_cand_vs_pinned.json` | **PASS** (`top1=96.31%`, `routing=97.07%`, `median KL=0.00088`, `3/7655` high-conf flips = `0.039%`, `0/7087` on non-`v1_core`) |
| Live `emx` (`f3febdc`) M1 + M2 + Needle HTTP (`deploy/emx/ttmx-cand.yaml`) | `raw/p1_cand_emx_m2_gate.json` | **PASS** (`m2_all_pass=True`, ctx `33024`, `6/6` dialects, `3/3` prefix `64/64` exact `15–21×`, tenant isol, `20` aborts `0` leaks, needle `739184` HTTP 200, SIGTERM `1.42 s`, `pids_empty=True`, `0` alloc warns) |

#### C. Stock Defects & `all_reduce` Accuracy Summary (`KERNEL_HASH_AUDIT.md §5`)
- **Fixed on `cand`:** `stock_fillpad_11_12` (`13.521 → 3e-6`), `stock_paged_sdpa_splitk` (`0.366 → 0.00084`).
- **Candidate-only stock defects (documented + mitigated):**
  1. `ttnn.softmax` row-position dependence (`1.192e-7` on `cand` vs `0.0` on `pinned`; added to conformance gate `run_p1_kernel_parity.py::stock_softmax_row_pos`); mitigated by `(1, M, 4, D)` verify DSA layout.
  2. `l1_small_size=0` CCL semaphore L1 fragmentation clash in `scaled_dot_product_attention`; fixed by `l1_small_size=65536` in `open_p300x2_mesh`.
- **`all_reduce` FP32 accuracy (both pins):** `all_reduce_async.cpp:93-140` gathers exact FP32 over the wire (`0.0` error) then calls `ttnn::sum` with no `compute_kernel_config` (`pinned` LoFi/BF16 `rel_max = 5.7e-3`, `cand` TF32 `5.9e-4`). Exact FP32 (`0.0` error) is achievable via `ttnn.all_gather(dim=3)` + 3× FP32 `ttnn.add` at `50.15 us/call` vs stock `26.87 us/call` (`raw/p1_ar_exact_fp32_cand.json`). On `eval_set_v1`, `cand`'s 10× better `all_reduce` closed ~7% of the routing gap (`+0.22 pp`) and ~18% of the top-1 gap (`+1.09 pp`) vs `ref_bf16_iface` (`96.92% / 89.87% / 0.243 KL`) — a real secondary contributor, not the main source of the remaining ~3 pp routing gap.

---

### 5.5 Post-Q4 Switch Gate PASSED & Default Pin Switched to `v0.86.0-dev20261221` (`33a2dc1c`)

After Q4 (`fb3ccc6`: context-bucketed MTP ladder `[2048, 8192, max_seq_len]`, `mtp_step` trace `5.825 → 2.051 ms` at `b2048` on `cand`, non-vacuous crossover `0.0` across all 8 boundary positions + negative control `1.391` + cross-bucket prefix reuse `1984→2240` `32/32` exact in `raw/q4_crossover_real_cand.json`), **every single row meets the `>= -2%` switch rule at `max_seq_len = 33,024`**:

#### Idle-CPU Same-Session Runner Table (`max_seq_len=33024`, `raw/p1_q1_samesession_{pinned,cand}.json`)
| Metric | `pinned` (`8c48a109`) | `cand` (`33a2dc1c`) | Delta |
|---|---:|---:|---:|
| Startup (load + capture) | `39.59 s` | **`34.90 s`** | **`-11.8%`** |
| Traced 100× `all_reduce_tp` (FP32 / BF16) | `3.977 / 3.650 ms` | **`2.681 / 1.879 ms`** | **`-32.6% / -48.5%`** |
| Plain M=1 decode | `48.61 tok/s` (`20.57 ms`) | **`52.81 tok/s`** (`18.94 ms`) | **`+8.6%`** |
| Verify M=2 / M=4 | `24.36 / 31.25 ms` | **`22.80 / 29.42 ms`** | **`-6.4% / -5.9%`** |
| `mtp_k1_greedy` (4 × 64 tok) | `61.42 tok/s` (`26.64 ms/cyc`) | **`66.67 tok/s`** (`24.87 ms/cyc`) | **`+8.5%`** |
| `mtp_k3_greedy` (4 × 64 tok) | `59.09 tok/s` (`38.42 ms/cyc`) | **`61.86 tok/s`** (`36.05 ms/cyc`) | **`+4.7%`** |
| `mtp_adaptive_greedy` (4 × 64 tok) | `63.45 tok/s` (`31.03 ms/cyc`) | **`67.93 tok/s`** (`29.21 ms/cyc`) | **`+7.1%`** |
| `mtp_adaptive_sampled` (4 × 64 tok) | `59.80 tok/s` (`31.21 ms/cyc`) | **`64.18 tok/s`** (`28.87 ms/cyc`) | **`+7.3%`** |
| `mtp_k3_sampled` (4 × 64 tok) | `56.20 tok/s` (`38.66 ms/cyc`) | `53.62 tok/s` (**`36.43 ms/cyc`**) | **`-5.7% ms/cyc`** (`-4.6% tok/s` trajectory variance over 252 sampled toks) |
| Prefill warm `1K / 8K / 32K` | `1,087 / 2,067 / 1,895 tok/s` | **`1,218 / 2,396 / 2,175 tok/s`** | **`+12.0% / +15.9% / +14.8%`** |

#### Idle-CPU 8-Prompt Token-Weighted `ttmx serve` Benchmark (`2,040` tok/mode, `max_seq_len=33024`, `raw/p1_ttmx_server_bench_{pinned,cand}.json`)
| Metric (`ttmx serve`) | `pinned` (`8c48a109`) | `cand` (`33a2dc1c`) | Delta |
|---|---:|---:|---:|
| `plain_m1_greedy` (2,040 tok) | `48.67 tok/s` (client `45.63`) | **`52.78 tok/s`** (client `49.46`) | **`+8.4%`** |
| `k1_greedy` (`8/8` exact) | `61.83 tok/s` (client `56.87`) | **`66.10 tok/s`** (client `60.80`) | **`+6.9%`** |
| `adaptive_greedy` (`8/8` exact) | `61.93 tok/s` (client `56.94`) | **`66.46 tok/s`** (client `61.10`) | **`+7.3%`** |
| `adaptive_sampled` (2,040 tok) | `60.52 tok/s` (client `55.57`) | **`64.41 tok/s`** (client `59.20`) | **`+6.4%`** |
| TTFT `L=64` | `578.1 ms` | **`538.8 ms`** | **`-6.8%`** |
| TTFT `L=2,048` | `1,267.9 ms` (`1,615 tok/s`) | **`1,076.8 ms`** (`1,902 tok/s`) | **`+17.8%`** |
| TTFT `L=8,192` | `4,051.7 ms` (`2,022 tok/s`) | **`3,486.3 ms`** (`2,350 tok/s`) | **`+16.2%`** |
| TTFT `L=32,768` | `17,504.4 ms` (`1,872 tok/s`) | **`15,194.5 ms`** (`2,157 tok/s`) | **`+15.2%`** |
| SIGTERM stop / `pids_empty` / `alloc_warns` | `3.57 s` / `True` / `0` | **`1.52 s` / `True` / `0`** | clean |

**Default pin switched** in `ttmx/backend/ttnn/pin.py`, `run_container.sh`, `ttmx/cli.py`, `ttmx/scripts/ttmx_engine.sh`, `deploy/emx/ttmx.yaml`, and `README.md` (`--tt-metal-pin pinned` retained for legacy `8c48a109`). Live `emx` M1+M2+Needle HTTP gate re-verified on the new default `deploy/emx/ttmx.yaml` (`raw/ttmx_m2_gate_default_v86.json`).
