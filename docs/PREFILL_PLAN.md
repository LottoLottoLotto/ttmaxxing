# NemoChonk-Nano-95B Prefill Optimization Plan (`PREFILL_PLAN.md`)

**Target (Release Precision, 4× Blackhole p300c, TP=4):** **`>= 2,000 tok/s` at 8K (`<= 4.10s`)** and **`>= 1,500 tok/s` at 32K (`<= 21.85s`)** — both in the runner AND through the live HTTP server API (`server/app.py`).

---

## 1. Measured Progress & Current Baseline (Lever P1a, `2508c9a`)

> **Superseding notice:** Every prefill speed measurement taken at `C >= 608` prior to commit `0e80d66` (`nemochonk_grouped_combine.cpp` multi-item TRISC `unary_op_init_common` fix) ran with half of the MoE rows corrupted and is superseded. The table below tracks the clean fixed-build baseline (`0e80d66`, `raw/prefill_sync_profile.json`), the server API overhead fix (`21d5a7f`), and the **current measured Lever P1a state (`2508c9a`, `raw/p1a_full_gate.json`, `raw/p1a_server_ttft_short_fix.json`)**, all at release precision with `0` `allocator.cpp:110` warnings.

| Prompt Length | Fixed Baseline Runner (`0e80d66`) | Fixed Baseline API (`2c043a5`) | **Current P1a Runner (`2508c9a`)** | **Current P1a Live HTTP API (`2508c9a`)** | Target (Release Precision) |
|---|---:|---:|---:|---:|---:|
| **64** | — | `1,062 ms` (`60 tok/s`) | — | **`558.3 ms`** (`114.6 tok/s`, `recap=0.0 ms`) | `<= 460 ms` |
| **1K (`1,024`)** | `1,032.9 tok/s` (`0.991s`) | — | `852.2 tok/s` (`1.202s`, `C=1024`) | — | `>= 1,500 tok/s` |
| **2K (`2,048`)** | — | `6,321 ms` (`324 tok/s`) | — | **`2,202.3 ms`** (`929.9 tok/s`, `recap=392.9 ms`) | — |
| **8K (`8,192`)** | `914.5 tok/s` (`8.958s`, `C=2048`) | `16.419s` (`498.9 tok/s`) | **`1,131.3 tok/s`** (`7.241s`, `C=2048`)<br>**`1,180.1 tok/s`** (`6.942s`, `C=4096`) | **`1,075.9 tok/s`** (`7.614s`, `chunked=7.229s + recap=0.381s`) | **`>= 2,000 tok/s`** (`<= 4.096s`) |
| **32K (`32,768`)** | `585.3 tok/s` (`55.984s`, `C=2048`) | `62.225s` (`526.6 tok/s`) | **`1,031.0 tok/s`** (`31.784s`, `C=2048`) | **`1,033.5 tok/s`** (`31.706s`, `chunked=31.314s + recap=0.387s`) | **`>= 1,500 tok/s`** (`<= 21.845s`) |

**What P1a (`2508c9a`) already removed:** `dsa_8` dropped `19.4×` at 32K (`32.58s -> 1.68s` runner / `0.79s` API) and `14.5×` at 8K (`2.88s -> 0.084s` runner / `0.198s` API); host KV round-trips (`write_paged_kv` / `mtp_prefill` / `_snapshot_prefix`) are eliminated (`< 0.04s` total). Remaining 8K API time (`7.614s`) is now `~60%` GDP WY + glue, `~23%` MoE (host routing + DRAM experts), `~5%` per-request trace recapture (`0.381s`), and `~12%` wide/norm/DSA/LM head.

---

## 2. Synchronized Profile Breakdown (`C=2048` & `C=4096`)

All numbers measured on the 4 Blackhole chips with `ttnn.synchronize_device(md)` barriers in `run_prefill_sync_profile.py` (`raw/prefill_sync_profile.json`, `raw/prefill_sync_profile.log`).

### 2.1 End-to-End Unsynchronized Wall-Time Attribution (`E2E`)

In the E2E run, host dispatch overlaps with device execution until a D2H sync barrier (`moe_d2h_sync` absorbs pending GDP/wide device queues; `dsa_idx_d2h` absorbs pending DSA device queues).

| Bucket | 8K (`C=2048`, `8.958s`) | Share of 8K | 32K (`C=2048`, `55.984s`) | Share of 32K | 8K (`C=4096`, `10.661s`) | 32K (`C=4096`, `62.819s`) |
|---|---:|---:|---:|---:|---:|---:|
| **GDP (32 layers, device + queue)** | `2.399s` (+queue in `moe_d2h_sync`) | ~`47–55%` (sync) | `9.778s` (+queue) | ~`35–40%` (sync) | `2.202s` | `8.940s` |
| **MoE (28 layers, incl. `moe_d2h_sync`)** | `3.407s` (`2.640s` sync) | ~`19%` (sync) | `12.689s` (`9.644s` sync) | ~`12.6%` (sync) | `3.130s` | `12.722s` |
| **DSA (8 layers, total)** | **`2.877s`** | **`32.1%`** | **`32.580s`** | **`58.2%`** | `5.111s` | `40.578s` |
| — `dsa_topk_cpu` (host single-thread) | `1.060s` | `11.8%` | **`14.606s`** | **`26.1%`** | `1.347s` | `14.694s` |
| — `dsa_idx_d2h` (PCIe D2H `[C, pos1]`) | `0.389s` | `4.3%` | **`7.559s`** | **`13.5%`** | `1.209s` | `8.345s` |
| — `dsa_mask_h2d` (PCIe H2D + tilize) | `0.182s` | `2.0%` | `2.454s` | `4.4%` | `0.588s` | `5.173s` |
| — `dsa_idx_dev` + `dsa_sdpa` + KV concat/flush | `1.246s` | `13.9%` | `7.961s` | `14.2%` | `1.967s` | `12.366s` |
| **Wide/Norm + Dense(4) + Embed + LM Head** | `0.272s` | `3.0%` | `0.921s` | `1.6%` | `0.217s` | `0.560s` |
| **TOTAL E2E** | **`8.958s`** | **100%** | **`55.984s`** | **100%** | **`10.661s`** | **`62.819s`** |

### 2.2 Synchronized Per-Op Profile: GDP Recurrent Layer (`×32` layers)

| Sub-op (`nemochonk_tt/prefill.py`, `gdp_wy_prefill.py`) | `C=2048` (ms/layer) | `×32 × 4` (8K sync) | `C=4096` (ms/layer) | Bottleneck Class | Notes |
|---|---:|---:|---:|---|---|
| **`wy_T_inv`** (`B=64`, `L=192` Neumann inv) | **`16.264`** | **`2.082s`** | `32.520` | **Compute + Launch** | 6 FP32 `ttnn.matmul`s + add/mul/sub on `[6, 32, 192, 192]` |
| **`wy_scan`** (`nb=32` sequential blocks) | **`11.513`** | **`1.474s`** | `22.480` | **Launch Overhead** | `32` blocks × `~14` stock ops = **448 launches/layer** (`14,336`/chunk!) |
| **`parallel_conv`** (stock slice/concat/mul/add/silu) | **`3.964`** | **`0.507s`** | `7.371` | **Launch + BW** | Multi-op stock depthwise conv1d + SiLU + split |
| **`wy_prep_N`** (build `[6, nb, 192, 192]` `N`) | **`3.961`** | **`0.507s`** | `7.497` | **Launch + BW** | Stock matmuls + masks + scaling |
| **`wy_UW_intra`** (`U, W` + intra-chunk attn) | **`3.534`** | **`0.452s`** | `6.732` | **Compute + Launch** | Batched matmuls on `[6, nb, 192, 128]` |
| `gate_l2_decay_beta` | `1.742` | `0.223s` | `2.863` | Launch | Stock L2 norm + softplus + exp + sigmoid |
| `o_norm_gated` | `1.016` | `0.130s` | `1.797` | Launch | Stock RMSNorm + SiLU gate |
| `wqkvg` + `w_db` + `wo` | `1.303` | `0.167s` | `2.244` | Compute (fast) | Only **3.0%** of GDP! |
| `all_reduce` (TP=4 Ring, 2 links) | `0.793` | `0.102s` | `1.460` | Fabric BW | Only **1.8%** of GDP! |
| **Total GDP (1 layer / 32 layers)** | **`44.089`** | **`5.643s`** | **`84.965`** | **95% WY + Glue** | Projections + AR are only `2.10 ms/layer` (`4.8%`) |

*(Note: synchronized per-op sum includes 11 `synchronize_device` barriers per layer × 32 × 4 = 1,408 syncs, adding ~0.5–0.8s over async E2E execution.)*

### 2.3 Synchronized Per-Op Profile: Shortcut MoE Layer (`×28` layers)

| Sub-op (`nemochonk_tt/prefill.py`, `grouped_experts.py`) | `C=2048` (ms/layer) | `×28 × 4` (8K sync) | `C=4096` (ms/layer) | Bottleneck Class | Notes |
|---|---:|---:|---:|---|---|
| `ge_w1` (`nemochonk_grouped_experts_kernel`) | `3.076` | `0.345s` | `4.947` | **DRAM BW** | `G_actual=905` (`C=2048`), `1530` (`C=4096`: **-20%/tok!**) |
| `ge_w2` (`nemochonk_grouped_experts_kernel`) | `3.039` | `0.340s` | `4.834` | **DRAM BW** | Combined `w1+w2` reads `~756 MB/chip` -> **`~248 GB/s`** (69% of 360 GB/s peak) |
| **`host_topk_meta`** (`sigmoid_bias_topk` + `build_group_metadata_cpu`) | **`2.399`** | **`0.269s`** | **`4.889`** | **Host CPU (1T)** | Single-threaded Python/PyTorch loop serializes device! |
| **`host_h2d_meta`** (4 metadata tensors H2D) | **`1.405`** | **`0.157s`** | `0.879` | **PCIe H2D** | Replicated to 4 chips |
| **`host_d2h_router`** (router logits D2H sync) | **`1.204`** | **`0.135s`** | `2.568` | **PCIe D2H Sync** | Stalls pipeline every MoE layer (`5.01 ms = 32%` host!) |
| `grouped_pack` + `grouped_combine` | `2.289` | `0.256s` | `2.927` | DRAM Gather/Scatter | `1.159 + 1.130 ms` at `C=2048` (`-36%/tok` at `C=4096`) |
| `shared_expert` + `router_down` + `routed_ar` + `routed_norm_up_add` | `2.279` | `0.255s` | `3.818` | Compute + Fabric | `1.038 + 0.371 + 0.356 + 0.514 ms` |
| **Total MoE (1 layer / 28 layers)** | **`15.692`** | **`1.758s`** | **`24.862`** | **39% BW / 32% Host** | `C=4096` cuts MoE per-token cost by **21%** (`12.43 vs 15.69 ms/2048 tok`) |

### 2.4 Synchronized Per-Op Profile: DSA Sparse Attention Layer (`×8` layers, `C=2048`)

| Context `pos1` | `total_ms` (1 layer) | `×8` layers | `idx_dev` | `idx_d2h` | `topk_cpu` | `mask_h2d` | `sdpa` | Un-timed (`concat`, KV flush, `qkv/wo/ar`) | Bottleneck Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pos1 = 2,048` (causal fast) | `19.32` | `0.155s` | `0` | `0` | `0` | `0` | `0.04` | `19.28` | Launch/KV |
| `pos1 = 8,192` | **`189.80`** | **`1.518s`** | `21.05` | `22.28` | **`58.22`** | **`30.26`** | `4.61` | `53.38` | **Host CPU TopK + PCIe + Dense Mask** |
| `pos1 = 32,768` | **`985.50`** | **`7.884s`** | `4.63` | **`115.09`** | **`216.35`** | **`52.87`** | `2.63` | **`593.93`** | **Host CPU TopK + PCIe + Dense `[C,32K]` SDPA/Concat** |

### 2.5 Dense FFN, Wide Residual & LM Head
- **Dense FFN (`×4`):** `2.522 ms/layer` (`C=2048`), `4.876 ms/layer` (`C=4096`) -> `0.040s` of 8K (`0.4%`, compute-bound).
- **Wide Read+Norm (`×100`):** `1.288 ms/op` (`0.200s` E2E of 8K = `2.2%`).
- **Wide Write (`×72`):** `1.616 ms/op`.
- **LM Head:** `0.063s` of 8K (`0.7%`).

---

## 3. Layout Analysis: TP=4 vs Data-Parallel (DP) Rows Across 4 Chips

1. **MoE (28 layers):** 512 experts × 28 layers in BFP8 occupy `~84 GiB` (`21 GiB/chip` at TP=4). Replicating MoE weights for DP=4 requires `> 84 GiB/chip` against `31.83 GiB/chip` usable DRAM — **physically impossible**. TP=4 MUST stay for MoE.
2. **GDP (32 layers):** 24 value/key heads sharded 4 ways = **6 heads/chip**. Every expensive GDP op (`parallel_conv`, `gate_l2_decay_beta`, `wy_prep_N`, `wy_T_inv`, `wy_UW_intra`, `wy_scan`, `o_norm_gated` = **95.2% of GDP**) is **already 100% chip-independent with zero cross-chip communication**. The single `all_reduce` after `wo` is only `0.79 ms/layer` (`1.8%` of GDP). DP=4 would save at most `0.79 ms/layer` while requiring `4×` GDP weight copies (`+6 GiB/chip`) and full-chunk all-gathers at every MoE boundary -> **TP=4 is strictly optimal for GDP**.
3. **DSA (8 layers):** 16 Q heads sharded 4 ways = 4 heads/chip, while K/V has only 1 head (replicated). Crucially, the **DSA indexer (`iq @ ik^T` -> `[C, pos1]` -> top-2048)** is currently computed redundantly on ALL 4 chips (all 4 chips compute the exact same `[C, pos1]` scores, then chip 0 transfers it to CPU)! Sharding the indexer/top-k by query rows (`C/4 = 512` rows per chip) gives a **4× speedup on DSA indexer compute & top-k** with zero extra weight memory, followed by a tiny `all_gather` of the `[C, 2048]` indices (or mask)!

---

## 4. Ranked Optimization Levers & Quantitative Projections

### Lever P1 — DSA Sparse Prefill Overhaul (#1 32K Win, #2 8K Win)
**Current cost:** `2.88s` at 8K (`32.1%`), **`32.58s` at 32K (`58.2%`)**.
**Why it is slow:**
1. Host single-threaded `torch.topk` on `[2048, pos1]` (`1.06s` at 8K, `14.61s` at 32K).
2. PCIe D2H of `[2048, pos1]` FP32/BF16 scores (`0.39s` at 8K, `7.56s` at 32K) + PCIe H2D + tilize of dense `[2048, pos1]` BF16 `-1e4/0` mask (`0.18s` at 8K, `2.45s` at 32K).
3. `ttnn.concat` of `k/v/ik` device chunks on every chunk + dense `[C, pos1]` SDPA scanning ALL `pos1` keys (even though 93.75% are masked `-1e4` at 32K!) + `write_paged_kv` D2H/H2D round-trip at final chunk (`~8s` at 32K).

**Plan (two clean sub-steps):**
- **P1a (Immediate — On-device DSA top-2048 + pre-allocated K/V/iK buffer + direct device paged-KV write, ZERO host top-k / D2H / H2D):**
  - Replace `ttnn.concat` of chunk lists with a pre-allocated device buffer (`k_dev`, `v_dev`, `ik_dev` of `[1, 1, max_seq, 256/64]`) updated in-place per chunk (or write directly into `k_cache_paged`/`v_cache_paged` on device -> eliminates `write_paged_kv` D2H+H2D flush completely!).
  - Replace the 4-head Python loop in `prefill.py:293-307` with a single batched `[1, 4, C, 64] @ [1, 1, 64, pos1]` matmul (4× fewer launches) + on-device causal mask + **on-device top-2048 mask builder** (using `ttnn.topk` or a custom all-core Blackhole top-2048 threshold/mask kernel sharded `C/4` across the 4 chips, so each chip processes only `512` rows!).
  - **Est. P1a savings:** Eliminates `100%` of `dsa_topk_cpu`, `dsa_idx_d2h`, `dsa_mask_h2d`, and `concat`!
    - 8K DSA: `2.88s -> ~0.45s` (**`-2.43s`** -> 8K `8.96s -> ~6.53s`, `1,255 tok/s`).
    - 32K DSA: `32.58s -> ~4.50s` (**`-28.08s`** -> 32K `55.98s -> ~27.9s`, `1,175 tok/s`).
- **P1b (Sparse 2048-Key SDPA Gather for `pos1 > 4096`):**
  - At 32K, dense masked SDPA still multiplies `[C, 256] @ [256, 32768]` (16× wasted FLOPs/BW over masked keys). A custom all-core sparse-KV FlashAttention kernel (or per-row gathered `[2048, 256]` K/V attention) makes DSA **`O(C × 2048)` constant-time in context length** for all `pos1 > 2048`!
  - **Est. P1b savings:** 32K DSA `4.50s -> ~1.50s` (**`-3.0s`** more).

### Lever P2 — GDP WY `T_inv` + `wy_scan` Fused Kernels (#1 8K Win)
**Current cost:** `wy_T_inv (16.26 ms)` + `wy_scan (11.51 ms)` + `wy_prep_N (3.96 ms)` + `wy_UW_intra (3.53 ms)` = **`35.27 ms/layer`** (`~4.5s` sync at 8K, `~18.0s` sync at 32K).
**Plan:**
- **P2a (Block-size sweep `B=32` vs `B=64` + stock cleanup):** At `B=32`, `L = 3*32 = 96` (`3×3` tiles instead of `6×6` tiles -> **4× less L1/DRAM and 8× fewer matmul FLOPs in `wy_T_inv`**; `wy_T_inv` alone should drop `~3–4×`!). Test `B=32` immediately on the fixed build with the full length-sweep & needle gates.
- **P2b (Fused all-core `wy_scan` custom kernel):** Replace `nb` (`32` or `64`) sequential Python loops (`448–896` stock launches/layer!) with **1 single fused all-core Blackhole kernel** across the `6` local heads (each head split across `16` cores along `D=128` -> `96` cores active, `S` stays resident in L1 across all `nb` blocks with ZERO DRAM round-trips for state `S`!).
  - **Math check:** State `S` per head is `128 × 128` FP32 = `64 KB`. Split across 16 cores along V (`128 × 8` = `4 KB/core` -> **fits 100% in L1!**). Each block reads `W, U, K, Q` (`~32 KB/core`) and updates `S` in L1 registers/CBs!
  - **Est. `wy_scan`:** `11.51 ms -> ~1.0 ms/layer` (**11× faster**, **`-1.35s` at 8K**, **`-5.4s` at 32K**!).
- **P2c (Fused all-core `wy_T_inv` custom kernel):** Each `(head, block)` (`6 × 32 = 192` or `6 × 64 = 384` independent triangular `96×96` or `192×192` inversions) runs completely in L1 on 110 cores in **1 launch**!
  - **Est. `wy_T_inv`:** `16.26 ms -> ~1.5 ms/layer` (**10× faster**, **`-1.90s` at 8K**, **`-7.6s` at 32K**!).
- **Combined P2 savings:** 8K `-3.25s`, 32K `-13.0s`!

### Lever P3 — GDP 1-Launch `parallel_conv + SiLU + split` & Glue Fusion
**Current cost:** `parallel_conv (3.96 ms)` + `gate_l2_decay_beta (1.74 ms)` + `o_norm_gated (1.02 ms)` = **`6.72 ms/layer`** (`0.86s` at 8K, `3.44s` at 32K).
**Plan:**
- 1-launch 110-core `nemochonk_gdp_conv_silu_split` kernel (reads `qkv` `[C, 2048]` + `conv_tail3` + `conv_w`, applies depthwise conv1d + SiLU, writes `q, k, v` directly in tiled layout) -> `3.96 ms -> ~0.35 ms/layer` (`-0.46s` at 8K, `-1.85s` at 32K).
- Fused `gate_l2_decay_beta` + `o_norm_gated` -> `-0.25s` at 8K, `-1.0s` at 32K.

### Lever P4 — MoE Host Routing + Overlap + `C=4096` Chunk Size
**Current cost:** `host_d2h_router (1.20)` + `host_topk_meta (2.40)` + `host_h2d_meta (1.41)` = **`5.01 ms/layer`** (`0.56s` at 8K, `2.24s` at 32K).
**Plan:**
- **P4a:** Multi-threaded C++ / vectorized NumPy-PyTorch `build_group_metadata_cpu` (`2.40 ms -> ~0.35 ms`) + **launch `shared_expert` on device BEFORE `host_d2h_router` sync** so the `1.04 ms` shared-expert matmul overlaps with host top-k & metadata H2D! (`-0.35s` at 8K, `-1.4s` at 32K).
- **P4b:** Once P1 removes DSA's `C=4096` blowup, evaluate `C=4096` (`ge_w1 + ge_w2` drops `20%` per token: `6.12 -> 4.89 ms/2048 tok`, `pack+combine` drops `36%` per token -> `-0.25s` at 8K, `-1.0s` at 32K).

### Lever P6 — Server HTTP API TTFT Overhead (`16.4s` vs `8.96s` at 8K)
**Current cost:** `~7.4s` extra in `server/app.py` at 8K (and `~6.2s` at 32K).
**Plan:** Profile `prefill_chunked_suffix` vs `prefill_chunked` (`MTPHeadTT.prefill_kv_chunk` + `write_paged_kv` + `recapture_traces`), optimize `MTPHeadTT.prefill_kv_chunk` and direct device KV writes so API TTFT tracks runner prefill within `< 0.5s` (`recapture_traces = 0.24s` + HTTP/tokenize `< 0.05s`).

---

## 5. Predicted 8K & 32K Live HTTP API Throughput by Lever (Decision Table)

Starting from the **measured P1a live HTTP API baseline** (`raw/p1a_server_ttft_short_fix.json`: **8K = `7.614s` / `1,075.9 tok/s`** = `7.229s` chunked + `0.381s` trace recapture + `0.004s` misc; **32K = `31.706s` / `1,033.5 tok/s`** = `31.314s` chunked + `0.387s` trace recapture + `0.005s` misc).

Savings below are computed directly from the measured synchronized profile (`raw/prefill_sync_profile.json`, `C=2048`: `128` GDP layer calls and `112` MoE layer calls at 8K; `512` GDP and `448` MoE calls at 32K) and measured 4-chip S3 kernel timings (`raw/p2b_wy_scan_s3.log`). Because GDP device ops stall `moe_d2h_sync` in each subsequent MoE layer, `~90–100%` of sync savings transfer to E2E wall time; a conservative `-10%` overlap discount is noted alongside each point estimate.

### 5.1 Per-Lever Breakdown (Standalone Savings & Risk)

| Lever | What Changes | Sync Profile Source (`C=2048`) | Est. 8K API Saving | Est. 32K API Saving | Status & Risk |
|---|---|---|---:|---:|---|
| **P2b** (`wy_scan`) | Wire already-verified `nemochonk_wy_scan.cpp` into `gdp_wy_prefill.py` | `11.513 -> 1.091 ms/layer` (**measured S3** `raw/p2b_wy_scan_s3.log`, `10.6×`) | **`-1.334s`** (`-1.20s` @ 90%) | **`-5.336s`** | **LOW RISK.** Passed S1, S2, and 4-chip S3 (`O rel=1.50e-3`, `S rel=1.20e-3`, 4/4 dispatch ping PASS, `0 B` DM-RISC local stack). Zero new kernel bring-up. |
| **P4** (MoE host + `C=4096`) | Vectorized/C++ `build_group_metadata_cpu` (`2.40 -> 0.35 ms`) + overlap `shared_expert` (`1.04 ms`) behind router D2H + `C=4096` for `L <= 8192` | `host_topk_meta` + overlap (`-3.05 ms/layer`); `C=4096` **measured** `-0.299s` at 8K (`raw/p1a_full_gate.json`) | **`-0.641s`** (`-0.342s` host + `-0.299s` `C=4096`) | **`-1.366s`** (keep `C=2048` at 32K) | **VERY LOW RISK.** Pure CPU/Python/stock scheduling; **zero custom device kernels**. |
| **P2a** (Stock `B=32` fallback for `wy_T_inv`) | Optional zero-custom-kernel alternative to P2c: set WY block size `B=32` (`L=96`, `3×3` tiles = `4×` fewer matmul FLOPs in stock `wy_T_inv`) paired with `P2b` at `B=32` (`1.225 ms` **measured S3**) | Stock `wy_T_inv`: `16.264 -> ~5.5–7.0 ms/layer` (est., to measure); `wy_scan(B=32)` **measured** `1.225 ms` | **`-1.15s` to `-1.35s`** (net of `+0.017s` `wy_scan`) | **`-4.6s` to `-5.4s`** | **LOW RISK.** Stock ops only for `wy_T_inv` + already-verified `P2b` (`B=32` passed S3 in `raw/p2b_wy_scan_s3.log`). |
| **P2c** (`wy_T_inv`) | Fused all-core `nemochonk_wy_tinv.cpp` (192 independent `192×192` triangular inversions in L1) | `16.264 -> ~1.5 ms/layer` (target `~1.0–1.5 ms`) | **`-1.890s`** (`-1.70s` @ 90%) | **`-7.559s`** | **MEDIUM-HIGH RISK.** Custom 3-RISC kernel; caused HANG #6 & #7 at S1. Both causes fixed on CPU (private TRISC `cb_T` + L1 CB `cb_nc_scratch` replacing `8,192 B` NCRISC stack array; `preflight_check.py` `0 B` verified), **not yet passed S1 on silicon**. |
| **P3** (`parallel_conv` + GDP glue) | Fused 1-launch `parallel_conv + SiLU + split` (`3.964 -> 0.35 ms`) + fused `gate_l2_decay_beta` / `o_norm_gated` (`2.758 -> 0.80 ms`) | `6.722 -> ~1.15 ms/layer` (`-5.57 ms/layer`) | **`-0.713s`** (`-0.64s` @ 90%) | **`-2.852s`** | **MEDIUM RISK.** New custom device kernel(s); simpler elementwise/sliding-window dataflow than `wy_T_inv`, guarded by static `<= 256 B` DM-RISC stack check. |
| **Recap=0** (Zero-recapture chunked prefill) | Keep decode trace buffers at fixed addresses so chunked prefill writes in place without `recapture_traces()` | **Measured** `trace_recapture_ms = 381.1 ms` (8K) / `386.5 ms` (32K) (`raw/p1a_server_ttft_short_fix.json`) | **`-0.381s`** (also cuts `L=512` by `40%`!) | **`-0.387s`** | **LOW-MEDIUM RISK.** Pure buffer-lifecycle engineering; must pass zero-allocation audit (no allocations under active trace). |

### 5.2 Cumulative API Paths Toward `>= 2,000 tok/s` (8K) and `>= 1,500 tok/s` (32K)

| Cumulative Path (Live HTTP API) | New Custom Kernels? | Predicted 8K API Time | Predicted 8K API tok/s (90%–100% transfer) | Predicted 32K API Time | Predicted 32K API tok/s | Hits Targets? |
|---|---|---:|---:|---:|---:|---|
| **Current Measured Baseline (P1a, `2508c9a`)** | — | **`7.614s`** | **`1,076 tok/s`** | **`31.706s`** | **`1,034 tok/s`** | No |
| **Path 1 (Zero-New-Kernel Fast Wins): `P1a + P2b`** | None (S3 passed) | `6.280s` | **`1,278–1,304 tok/s`** | `26.370s` | **`1,243 tok/s`** | No |
| **Path 1b: `P1a + P2b + P4`** | None | `5.639s` | **`1,412–1,453 tok/s`** | `25.004s` | **`1,311 tok/s`** | No |
| **Path 1c (Zero-New-Kernel + Stock `B=32`): `P1a + P2b(B=32) + P2a(stock) + P4`** | None | `~4.29–4.49s` | **`~1,825–1,910 tok/s`** (`~2,000–2,095` w/ `Recap=0`) | `~19.6–20.4s` | **`~1,605–1,670 tok/s`** | **32K YES**; 8K ~at target w/ `Recap=0` |
| **Path 2 (With P2c): `P1a + P2b + P2c`** | 1 (`wy_tinv`, S1 pending) | `4.390s` | **`1,740–1,866 tok/s`** | `18.811s` | **`1,742 tok/s`** | **32K YES** (`+16%`) |
| **Path 2b: `P1a + P2b + P2c + P4`** | 1 (`wy_tinv`, S1 pending) | **`3.749s`** | **`2,010–2,185 tok/s`** | **`17.445s`** | **`1,878 tok/s`** | **BOTH YES (8K & 32K!)** |
| **Path 3 (Full Plan): `P1a + P2b + P2c + P4 + P3`** | 2–3 (`wy_tinv` + `conv`/glue) | **`3.036s`** | **`2,440–2,698 tok/s`** (`~3,080` w/ `Recap=0`) | **`14.593s`** | **`2,245 tok/s`** | **BOTH YES (+35% / +50%)** |
| **Targets (Release Precision, Live HTTP API)** | — | **`<= 4.096s`** | **`>= 2,000 tok/s`** | **`<= 21.845s`** | **`>= 1,500 tok/s`** | — |

**Key takeaway for Lotto's decision:**
- **Zero-risk immediate gain (`P2b + P4` + optional stock `P2a B=32` + `Recap=0`)** requires **zero new custom kernel bring-up**, takes 8K API from `1,076 -> ~1,453 tok/s` (`P2b + P4`), and with stock `B=32` + `Recap=0` can reach **`~1,825–2,050 tok/s` at 8K** and **`~1,600+ tok/s` at 32K** without touching `wy_tinv`.
- **Reaching `>= 2,000 tok/s` at 8K cleanly with margin (`~2,185 tok/s` API, `1,878 tok/s` 32K API)** without relying on `B=32` stock speed requires **`P2c` (`wy_tinv`)** on top of `P2b + P4`.
- **`P3` (`parallel_conv` + glue)** pushes 8K API to **`~2,700 tok/s`** (`32K ~2,245 tok/s`) once `P2b + P2c + P4` are landed.

---

## 6. Verification & Safety Protocol (Every Lever)

1. **Custom-kernel staged protocol** (all P1/P2/P3 kernels): Design -> 1-chip 1-layer tiny dims (30s deadline) -> 1-chip 1-layer real dims -> 4-chip 1-layer -> full model -> zero-allocation audit -> dispatch ping.
2. **Correctness gates per lever:**
   - Permanent length-sweep gate (`run_prefill_length_sweep_gate.py`): `0/146` prefix & `0/130` suffix Pass 2 bit-identical, `0` `allocator.cpp:110` warnings, `>= 0.99` PCC / `>= 92%` routing (with automatic BF16 router-margin check).
   - 8K Needle gate (runner & HTTP API).
   - Server handoff continuation gate (`128 / 256 / 1K / 8K`, `spec_k3_eq_plain = True`).
3. **Commit & report** speed (1K / 8K / 32K runner + API TTFT) and all gate results together after each lever.
