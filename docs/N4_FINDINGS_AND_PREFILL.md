# NemoChonk-Nano-95B — N4 Findings (Accuracy Bisection, Hybrid Prefill Disclosure & Allocation Audit)

---

## 1. Finding 1 — Accuracy Erosion Bisection & Router Key Margins (`raw/n4_bisect_accuracy.json`)

**Question:** Why did full-stack 72-sublayer logits PCC vs `nemochonk_ref.py` drop from `0.99924` (N3) → `0.99866` (traced 29-seg) → `0.99721` (Lever 6) and routing from `279/280` → `276/280`?

### Controlled Bisection Table (16-token gate prompt, `/scratch/n3_ref_short.pt`)

| Config | DSA Path (`cur_len <= 2048`) | MoE Reduce | Norms | Logits `PCC` | `max_abs` | `top-5` exact | Routing (`/280`) | Exact Layers (`/28`) | Decode Speed (`ms/tok` / `tok/s`) |
|---|---|---|---|---:|---:|:---:|---:|---:|---|
| **N3 baseline** (`raw/n3_full_short.json`) | `exact_fp32` (host mirror) | Seq `mul+add` | `exact_rmsnorm` | **`0.9992409`** | `0.3555` | `True` | **`279/280 (99.64%)`** | `27/28` | `297.87 ms` (`3.36 tok/s`) |
| **A (`bisect_n4_accuracy.py`)** | `paged_sdpa_1x1` (BF16) | Seq `mul+add` | `exact_rmsnorm` | `0.9957175` | `0.8590` | `True` | `275/280 (98.21%)` | `24/28` | `~273 ms` (`3.66 tok/s`) |
| **B (`bisect_n4_accuracy.py`)** | **`exact_fp32`** | Seq `mul+add` | `exact_rmsnorm` | **`0.9990393`** | `0.3870` | `True` | **`277/280 (98.93%)`** | `25/28` | untraced bisection |
| **C (Lever 6, `raw/n4a_lever6_moe_mm.json`)** | `paged_sdpa_1x1` (BF16) | `matmul` reduce | `exact_rmsnorm` | `0.9972137` | `0.6726` | `True` | `276/280 (98.57%)` | `25/28` | **`96.46 ms` (`10.37 tok/s`)** |
| **Pre-flight FP32 MQA (`raw/n4a_concat_trace_pf.log`)** | **Traced device FP32 MQA** (`reshape(k_cache_paged)` + `mask_buf`) | — | — | **`0.9999971`** (1-layer vs CPU ref) | `8.9e-5` | — | — | — | ~`0.5–1.0 ms` across 8 DSA layers |

### Exact CPU-Computed Router Key Margins at Every Miss Layer (`task-3479`)

| Layer | Ref Rank-10 Expert (`key`) | Ref Rank-11 Expert (`key`) | `margin(10 − 11)` | Missed In | Assessment |
|---:|---|---|---:|---|---|
| **14** | `466` (`0.076114`) | `470` (`0.075913`) | **`0.000201`** | `B` | True near-tie (`2e-4` margin; K-reduction order of `11×10` mcast flips 10/11) |
| **41** | `133` (`0.293626`) | `110` (`0.289410`) | `0.004217` | `A, C` | Caused by `paged_sdpa_1x1` BF16 error |
| **50** | `368` (`0.281173`) | `27` (`0.277162`) | **`0.004011`** | `N3, A, B, C` | Known near-tie (also missed in N3 `279/280`); `A, C` missed a 2nd slot (`207` vs `78`) |
| **61** | `407` (`0.246336`) | `479` (`0.230147`) | `0.016189` | `B` | Downstream cascade after Layer 14 + Layer 50 flipped |
| **64** | `160` (`0.207332`) | `466` (`0.194233`) | `0.013100` | `A, C` | Caused by `paged_sdpa_1x1` BF16 error |
| **66** | `73` (`0.376128`) | `225` (`0.353595`) | `0.022532` | `A` | Caused by `paged_sdpa_1x1` BF16 error |

**Conclusion:**
1. **Primary cause of `0.99904 → 0.99572`:** stock `paged_scaled_dot_product_attention_decode` computes softmax/accumulation in **BF16 intermediates** (exact same root cause as Glimmer Stage 10).
2. **Trace segmentation and `matmul` MoE reduce did NOT cause the drop** (`C` was higher than `A`).
3. **Fix:** Replace `paged_sdpa_decode` inside the 29 traces with **traced device-resident FP32 MQA** (`reshape(k_cache_paged)` + `mask_buf` + FP32 `matmul`/`softmax`, pre-flighted at `PCC = 0.9999971`, `max_abs = 8.9e-5`), holding the reviewer's **`PCC >= 0.9990`** floor.

---

## 2. Finding 2 — N4B Chunked Prefill Disclosure & Analysis (`nemochonk_tt/prefill.py`, `raw/n4b_prefill_bench.json`)

> **MANDATORY DISCLOSURE:** Every N4B prefill figure below is **HYBRID HOST/DEVICE (`GDP recurrence on host CPU`)**: `nemochonk_tt/prefill.py` runs all linear projections (`wqkvg`, `w_db`, `wo`), norms, wide-residual, dense FFN, shared experts, router, and grouped BFP8 routed experts on the 4 Blackhole chips, while gathering `qkvg` / `db` shards to the host CPU to execute `conv1d + L2-norm + 3× Householder FP32 recurrence` under `@torch.jit.script` (and host CPU causal MQA in `_dsa_chunk_prefill`).

### Measured Hybrid Host/Device Prefill Budget (`raw/n4b_prefill_bench.json`)

| Prompt Length | Chunk Size | Total Wall | Effective tok/s (**hybrid host/device**) | `moe_28` (device grouped experts + host scatter) | `gdp_32` (device projs + **host CPU recurrence**) | `dsa_8` (device projs + **host CPU MQA**) | `wide_norm + dense_4 + embed + lm_head` (device) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16` (gate) | `16` | `2.49 s` | `6.4 tok/s` | — | — | — | `PCC = 0.99642`, `top5_exact = True`, **`12/12` decode handoff** |
| **`1,024` (1K)** | `1,024` | `41.35 s` | **`24.8 tok/s`** | `20.84 s` (50.4%) | `16.16 s` (39.1%) | `2.09 s` (5.1%) | `2.27 s` (5.5%) |
| **`2,424` (needle)** | `1,024` | `59.52 s` | **`40.7 tok/s`** | — | — | — | Prefill succeeded; decoded text flagged corruption bug (see below) |
| **`8,192` (8K)** | `2,048` | `220.25 s` | **`37.2 tok/s`** | `89.10 s` (40.5%) | `112.86 s` (51.2%) | `15.52 s` (7.0%) | `2.76 s` (1.3%) |

### Device-Only Stock-Op Ceiling & Chunkwise WY-Form Feasibility
- **Device-only sequential GDP prefill ceiling (stock ops):** Our traced single-token `GDPLayerTT` takes `0.71 ms/layer × 32 = 22.8 ms/token`, giving a hard **`~44 tok/s`** ceiling for sequential token-by-token GDP on device (before MoE, DSA, or norms).
- **Can GDP be restructured for a chunk with stock ops?** Mathematically **yes** via the **chunkwise WY representation** of Gated DeltaProduct (`gdp.py`, `num_householder = 3`): within a chunk of `C` tokens (`3C` Householder steps), the product of `3C` rank-1 updates $(I - \beta_i k_i k_i^T)$ with decay $e^{g_t}$ can be expressed as a `[3C, 3C]` lower-triangular solve $(I + L)^{-1}$ (Neumann series or triangular matmul) followed by batched inter-chunk `ttnn.matmul` state updates (`[H, Dk, 3C] @ [H, 3C, Dv]`). For `C = 64` (`3C = 192`), `[192, 192]` triangular inversion + batched matmuls are feasible with stock `ttnn.matmul` (or custom kernel `K3` in `CUSTOM_KERNEL_OPTIONS.md`).

### CPU Analysis of `needle_2424` (`"Log corrupted with control chars"`)
- Verified `/home/ttuser/work/scratch/n3_needle_2450.json` on CPU: `2,424` tokens, contains `"QUARTZ-8472-FALCON"` verbatim near the start, clean Tekken v15 encoding.
- Code inspection of `nemochonk_tt/prefill.py` identified two prime suspects to bisect once cards resume:
  1. **Non-tile-multiple chunk tail (`C = 376`, `376 % 32 = 24`)** on Chunk 2 (`2048..2424`) in `ttnn.embedding(ids_tt, emb_w, layout=TILE_LAYOUT)` → `ttnn.reshape(emb_sh, (1, 1, C, 768))` and `ttnn.slice(s, [0, 0, C-1, 0], [1, 1, C, 3072])`.
  2. **`_moe_chunk_prefill` non-tile-multiple `n_e`** (`z_host[tok_idxs].reshape(1, 1, n_e, 768)` where `n_e` is not padded to 32) — which also explains why `t16_prefill_gate` (`C = 16`) had `PCC = 0.9964` instead of `0.9992`!
- **Next card check (once released):** Pad `ze_tt` / `ids_tt` height to a multiple of 32 before `ttnn.linear` / `ttnn.reshape`, re-gate `T=16` (`PCC >= 0.9990`), verify `S` state handoff at `1K` against `nemochonk_ref.py`, and re-run `needle_2424`.

---

## 3. Structural Closure of Hang #5 (Allocation Under Active Traces)
- Ported `DeviceSession`, `assert_no_active_trace`, `SigtermInterrupt`, `DeadlineExceeded`, and added **`TraceAllocationAuditor`** + **`assert_dynamic_segment_audited`** wholesale in [nemochonk_tt/lifecycle.py](file:///home/ttuser/work/nemochonk/nemochonk_tt/lifecycle.py).
- Updated [nemochonk_tt/moe.py](file:///home/ttuser/work/nemochonk/nemochonk_tt/moe.py) (`output_tensor=w1_cat_buf / w2_cat_buf`, `optional_output_tensor=acc_buf`) and [nemochonk_tt/traced_runner.py](file:///home/ttuser/work/nemochonk/nemochonk_tt/traced_runner.py) (pre-allocates `w1_cat_buf`/`w2_cat_buf` before trace capture and mechanically refuses to capture/execute traces unless `raw/alloc_audit_moe_dynamic.json` exists, passes with zero allocation delta, and matches the current source SHA-256).
- Wrote zero-hang-risk full-scale auditor [audit_moe_allocations.py](file:///home/ttuser/work/nemochonk/audit_moe_allocations.py) (`trace_region_size=0`), ready to run as the first step after card work is released.
- Updated [glimmer-tt/HANGS.md](file:///home/ttuser/work/glimmer-tt/HANGS.md) (`d27fdb0`) with Hang #5 and Rule 6.
