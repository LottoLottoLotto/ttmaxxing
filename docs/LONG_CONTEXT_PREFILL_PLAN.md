# Task P1 — Long-Context Prefill Scaling Analysis & Design Plan (`4K` → `250K`)

**Date:** 2026-12-22
**Scope:** Paper analysis from existing `raw/` artifacts and current prefill code ([prefill.py](file:///home/ttuser/work/nemochonk-b7/ttmx/models/nemochonk/prefill.py), [dsa_topk_mask.py](file:///home/ttuser/work/nemochonk-b7/ttmx/kernels/dsa_topk_mask.py), [nemochonk_dsa_topk_mask.cpp](file:///home/ttuser/work/nemochonk-b7/ttmx/kernels/src/nemochonk_dsa_topk_mask.cpp)). No engine code changes in this document.
**Benchmark Gap:** Public self-reported numbers for MiaAI-Lab `nemochonk-engine` (Apache-2.0, single DGX Spark GB10, ~273 GB/s LPDDR5X) hold **`~3,440–3,900 tok/s` flat from 4K to 256K** (`250K` in **`~76 s`**). Our 4× P300c (`4 × ~300 GB/s = ~1.2 TB/s` aggregate DRAM bandwidth) drops from **`2,314–2,400 tok/s` at 8K** → **`2,216 tok/s` at 32K** → **`1,292 tok/s` at 122K** → **`817 tok/s` at 250K (`305.7 s`)**.

> **Tagging convention:** Every figure below is explicitly marked **[measured]** (with its `raw/` artifact), **[computed]** (derived from measured sub-timings or exact tensor shapes), or **[estimate]** (projected performance of proposed designs).

---

## (a) Per-Stage Time Budget at `8K`, `32K`, `122K`, `250K`

### 1. End-to-End Observed Prefill Scaling (`C = 4,096` chunks, `Q4(h)` BFP8+GPTQ default)

| Prompt Length | Chunks (`C=4,096`) | Total TTFT **[measured]** | Mean `tok/s` **[measured]** | Mean `s / 4K chunk` **[computed]** | Marginal Final-Chunk `s` **[computed]** | Raw Artifact |
|---:|---:|---:|---:|---:|---:|---|
| **`8K`** (`8,192` tok) | `2` | **`3.54 s`** (`3.45 s` @ `8,175` N4) | **`2,314`** (`2,370` N4) | `1.77 s` | `~1.77 s` | `raw/lc1_262k_server_bench_bfp8.json`, `raw/n4_zero_compile_latency_gate.json` |
| **`32K`** (`32,768` tok) | `8` | **`14.79 s`** | **`2,216`** | `1.85 s` | `~2.08 s` | `raw/lc1_262k_server_bench_bfp8.json` |
| **`59K`** (`58,721` tok) | `14.3` | **`31.97 s`** | **`1,837`** | `2.23 s` | `~2.59 s` | `raw/d3_ctx_65k_131k.json` |
| **`122K`** (`122,417` tok) | `29.9` | **`94.72 s`** | **`1,292`** | `3.17 s` | `~5.05 s` | `raw/d3_ctx_65k_131k.json` |
| **`250K`** (`249,761` tok) | `61.0` | **`305.70 s`** | **`817`** | `5.01 s` | `~8.70 s` | `raw/d3_ctx_262k.json` |

### 2. Per-Stage Breakdown for One `C = 4,096` Chunk at Depth `L` (All 72 Sublayers)

Baseline `O(L)` per-chunk sublayer costs come from `raw/lc1_breakdown_and_microbench.json` (`prefill_c4096_pos0_timers_s`, `pos0 = 0`, total `1.71 s`). Depth-scaling DSA costs come from `raw/lc1_breakdown_and_microbench.json` (`prefill_dsa_breakdown` at `pos1 = 61,440 / 126,976 / 253,952`) combined with `raw/topk_110c_s2_250k.json` (110-core `topk_mask` = `3,838.0 ms` across 8 layers at `250K`, `4.27×` faster than the old 16-core `16,379 ms`).

| Stage (all layers per `C=4,096` chunk) | Scaling w/ `L` | `8K` (`pos1=8K`) | `32K` (`pos1=32K`) | `122K` (`pos1=127K`) | `250K` (`pos1=254K`) | Basis |
|---|---|---:|---:|---:|---:|---|
| **GDP (32 layers)** | `O(1)` | `318 ms` | `318 ms` | `318 ms` | `318 ms` | **[measured]** `lc1_breakdown` (`gdp_32`) |
| **MoE device (28 layers: pack+experts+combine+up+shared)** | `O(1)` | `~118 ms` | `~118 ms` | `~118 ms` | `~118 ms` | **[measured]** `lc1_breakdown` (`moe_28 - d2h - h2d`) |
| **MoE host sync (`moe_d2h_sync` + `moe_meta_h2d`, 28 layers)** | `O(1)` | **`772 ms`** | **`772 ms`** | **`772 ms`** | **`772 ms`** | **[measured]** `lc1_breakdown` (`686.6 + 85.4 ms`) |
| **Dense FFN (4 layers) + Wide Norm + Embed + LM Head** | `O(1)` | `131 ms` | `131 ms` | `131 ms` | `131 ms` | **[measured]** `lc1_breakdown` (`8.8+43.2+10.0+69.4`) |
| **DSA `proj` + `wo` + `all_reduce` (8 layers)** | `O(1)` | `~56 ms` | `~56 ms` | `56 ms` | `57 ms` | **[measured]** `lc1_breakdown` (`5.1–5.2 + 1.9–2.0 ms/L`) |
| **DSA KV/idx_K paged write + host sync (8 layers)** | `O(1)` | `~100–290 ms`\* | `~100–290 ms`\* | `~100–290 ms`\* | `~100–290 ms`\* | **[measured]** `290 ms` pre-B2 (`_ik_dev_chunks` D2H); **[gap]** post-B2 |
| **DSA Indexer Scoring (`idx_matmul` + `relu`/`mul`/`add`, 8L)** | **`O(L)`** | `~32 ms` | `~175 ms` | **`730 ms`** | **`1,614 ms`** | **[measured]** `122K/250K` (`91.3 / 201.7 ms/L`); **[computed]** `8K/32K` |
| **DSA Top-2048 Mask (`nemochonk_dsa_topk_mask`, 8L, 110c)** | **`O(L)`** | `~5 ms` | `~220 ms` | **`~1,906 ms`** | **`3,838 ms`** | **[measured]** `250K` (`topk_110c_s2_250k.json`); **[computed]** `32K/122K` |
| **DSA Masked SDPA (dense FlashAttn-2 over all `L`, 8L)** | **`O(L)`** | `~5 ms` | `~100 ms` | **`854 ms`** | **`1,696 ms`** | **[measured]** `8K/122K/250K` (`106.8 / 212.0 ms/L`); **[computed]** `32K` |
| **Total Marginal Chunk (`C = 4,096`)** | — | **`~1.71 s`** | **`~2.08 s`** | **`~5.05 s`** | **`~8.70 s`** | Integral check vs measured TTFT below |

\*Note on `write_paged_kv`: `289.6 ms` in `lc1_breakdown_and_microbench.json` included the old `_ik_dev_chunks` D2H sync to host RAM, which was removed in B-2 (`prefill.py:445`) when `idx_k_cache_paged` is present. Re-measuring `write_paged_kv` on current `master` is listed in Profile Gaps below.

**Integral reconciliation against measured full-prompt TTFT:**
- Integrating `O(1) ≈ 1.50 s/chunk` + linear-in-depth DSA (`0.5 × final_chunk_DSA` average across chunks):
  - **`122K` (`30` chunks):** `30 × 1.50 + 30 × (0.5 × 3.49) = 45.0 + 52.4 = 97.4 s` vs **`94.72 s` [measured]** (`2.8%` delta).
  - **`250K` (`61` chunks):** `61 × 1.50 + 61 × (0.5 × 7.15) = 91.5 + 218.1 = 309.6 s` vs **`305.70 s` [measured]** (`1.3%` delta).
- **Headline diagnosis:** At `250K`, **`~70%` (`~214 s` of `305.7 s`) is O(L²) DSA prefill overhead** (`topk_mask ~117 s`, `sdpa_masked ~52 s`, `idx_matmul ~49 s`), and **`~30%` (`~91 s`) is O(L) fixed cost** — of which **`~47 s` (`>50%` of the O(L) cost!) is `moe_d2h_sync + moe_meta_h2d`**.

### 3. Why Each Depth-Scaling Term Costs What It Does (Bytes, Cores, GB/s at `250K`, `C=4,096`, `q_sub=512`)

| Term | Exact Code Path | DRAM Traffic per Layer (`×8` = per chunk) **[computed]** | Cores Used | Achieved DRAM BW **[computed]** | Bottleneck |
|---|---|---|---|---|---|
| **`idx_matmul` (`1,614 ms`)** | `prefill.py:537-554`: Python loop over `8` `q_sub=512` × `4` heads (`32` matmuls), unfused `matmul` → `relu` → `mul` → `add` | `K_idx` read `32×64 MB = 2.05 GB` + score `[512, 254K]` BF16 round-trips (`29 × 2.05 GB = 59.4 GB`) = **`61.5 GB/L` (`492 GB/chunk`)** | 110 (Tensix) | **`~305 GB/s/chip`** | **100% DRAM-BW bound** shuffling `[q_sub, L]` score intermediates 29 times! |
| **`topk_mask` (`3,838 ms`)** | `nemochonk_dsa_topk_mask.cpp`: 3-pass scalar RISC-V histogram (coarse → fine → write dense BF16 mask) | `3 × 2.05 GB` read + `1 × 2.05 GB` write = **`8.19 GB/L` (`65.5 GB/chunk`)** | **`110`** @ `q_sub=512`; **ONLY `64`** @ `q_sub=256`!\*\* | **`17.1 GB/s/chip`** | **RISC-V scalar compute + 64B NoC-packet bound**; writes a `2.05 GB/L` dense mask! |
| **`sdpa_masked` (`1,696 ms`)** | `prefill.py:567-571`: dense FlashAttention-2 (`q_chunk=128`, `k_chunk=128`) over all `254K` K/V + dense mask | `32 × 256 MB` (K+V) + `2.05 GB` (mask) = **`10.24 GB/L` (`81.9 GB/chunk`)** | 110 (Tensix) | **`48.3 GB/s/chip`** | **Wasted compute & bandwidth:** computes `33.5 TFLOPs` QK^T+PV where **`99.2%` is masked out**! |
| **Bonus: B-2 `q_sub=256` regression\*\*** | `prefill.py:527`: `q_sub = 256 if pos1 > 131072` (added in B-2 to save 256 MiB DRAM peak) | Doubles `K_idx` reads (`32→64` passes) and halves `topk_mask` units (`Ht=8 → 64` units) | **Drops `110 → 64` cores** (`-42%`) | Even worse than `d3_ctx_262k` | Must be measured in P1 profile run; `d3_ctx_262k` was measured at `q_sub=512`. |

### 4. Profile Runs Needed to Fill Gaps (Before Writing Any P1 Code)
1. **Current `master` (`e4731c8`) per-chunk breakdown at `8K, 32K, 122K, 250K`:** Measure `proj`, `idx_matmul`, `topk_mask` (with `q_sub=256` vs `q_sub=512`), `sdpa_masked`, `write_paged_kv`, `gdp_32`, `moe_d2h_sync`, `moe_device`, and `all_reduce` on current code (post-B2 `idx_k_cache_paged` and `q_sub=256`).
2. **Query-group top-2048 union size on real text (`8K, 32K, 122K, 250K`):** Offline CPU/device measurement of `|∪_{i=0}^{G-1} TopK(q_{t+i})|` for query group sizes `G ∈ {16, 32, 64, 128}` and page/block sizes `B ∈ {32, 64}` on real long prompts (code, prose, needle). This directly determines the exact DRAM read multiplier for union-gathered sparse attention and shared-prefix scoring.
3. **`idx_K` and `K/V` BFP8 accuracy probe:** Measure `top-2048` overlap vs FP32 reference and `stat14` + `8K/32K` long-context PCC/top-1 when `idx_K` is stored in `BFP8_B` vs `BF16`, and when `K/V` are `BFP8_B` vs `BF16`.

---

## (b) Theoretical Hardware Floor at `250K` (`C = 4,096`, 8 DSA Layers)

Hardware budget: **`4 × P300c`**, `~300 GB/s` sustained DRAM bandwidth per chip (`~1.2 TB/s` aggregate; measured `lm_head` achieved `328.8 GB/s/chip`), `~150 TFLOPs/chip` sustained BF16 HiFi2 (`~600 TFLOPs` aggregate).
Model dimensions per DSA layer: `4` Q heads/chip (`16` total), `1` KV head (`head_dim = 256`), `4` indexer Q heads (`idx_head_dim = 128`), `1` indexer K head (`idx_head_dim = 128`), `K_sel = 2,048`.

### 1. Bytes That MUST Be Read Per `C = 4,096` Chunk at `L = 250,000` (8 Layers)

| Component | Exact Tensor Bytes (8 Layers, `BF16`) | Exact Tensor Bytes (8 Layers, `BFP8_B`, `0.531×`) | Floor @ `300 GB/s` (1 chip, replicated) | Floor @ `1,200 GB/s` (4 chips, pos-sharded) | Compute Floor (HiFi2 BF16) |
|---|---:|---:|---:|---:|---:|
| **Indexer `K_idx` (1 pass, full Q reuse)** | `8 × 250K × 128 × 2 B` = **`512 MB`** | **`272 MB`** (`-46.9%`) | `1.71 ms` (`0.91 ms` BFP8) | `0.43 ms` (`0.23 ms` BFP8) | **`~56 ms`** (1 chip) / **`~14 ms`** (4-chip sharded) for `8.39 TFLOPs` |
| **Indexer `K_idx` (realistic `q_tile=512`, `8` passes, 4 heads fused in L1)** | `8 × 512 MB` = **`4.10 GB`** | **`2.18 GB`** (`-46.9%`) | `13.7 ms` (`7.3 ms` BFP8) | `3.4 ms` (`1.8 ms` BFP8) | **`~56 ms`** (1 chip) / **`~14 ms`** (4-chip sharded) |
| **Selected K/V (`2,048` rows, per-query independent — worst case, 0% overlap)** | `8 × 4096 × 2048 × 512 × 2 B` = **`68.7 GB`** | **`36.5 GB`** (`-46.9%`) | `229 ms` (`122 ms` BFP8) | `57 ms` (`30 ms` BFP8) | **`~2 ms`** (1 chip) for `0.275 TFLOPs` |
| **Selected K/V (`32`-query tile union, est. `2.5×` = `5,120` unique rows/tile)** | `8 × 128 × 5120 × 512 × 2 B` = **`5.37 GB`** | **`2.85 GB`** (`-46.9%`) | **`17.9 ms`** (`9.5 ms` BFP8) | **`4.5 ms`** (`2.4 ms` BFP8) | **`~5 ms`** (1 chip) |
| **Full `250K` KV cache (1 pass upper bound)** | `8 × 250K × 512 × 2 B` = **`2.05 GB`** | **`1.09 GB`** (`-46.9%`) | `6.8 ms` (`3.6 ms` BFP8) | `1.7 ms` (`0.9 ms` BFP8) | — |

### 2. Key Takeaways from the Floor Calculation
1. **DSA is NOT fundamentally memory-bound at `250K`!** The true DSA floor per 4K chunk at `250K` is **`~75–90 ms`** (replicated, union-gathered) or **`~20–30 ms`** (4-chip position-sharded) — vs **`7,204 ms` today** (a **`80×–250×` gap**).
2. **What `BFP8_B` saves for `idx_K` and `K/V`:**
   - **Bandwidth & traffic:** Exactly **`-46.9%`** (`1,088 B/tile` vs `2,048 B/tile`), cutting `idx_K` from `64 → 34 MB/layer` and `K+V` from `256 → 136 MB/layer`.
   - **KV pool capacity (major bonus for concurrency):** Per-block cost drops from `655,360 B` (`256K` K + `256K` V + `128K` `idx_K`) to `348,160 B` — nearly **doubling (`1.88×`) the shared KV pool** from `~416K` tokens to **`~780K` tokens** on the same 4 chips!
   - **Important nuance:** In prefill today, `BFP8` alone without fixing the `29×` score round-trip and dense `sdpa_masked` would barely move the needle (`topk_mask` is RISC-V bound at `17 GB/s`). `BFP8` pays off **after** we eliminate the dense mask and score round-trips, AND it immediately cuts decode-at-depth `idx_K` scan time by `~45%` and doubles KV pool capacity.
3. **Once DSA drops below `~300 ms/chunk`, the `O(1)` floor (`~1.50 s/chunk`) becomes the new ceiling:**
   - `moe_d2h_sync + moe_meta_h2d` alone is **`772 ms/chunk`** (`45%` of short-context prefill!). Moving MoE router top-k + group metadata build onto the device (or pipelining/overlapping it) cuts the `O(1)` chunk time from `~1.50 s` → **`~0.85 s/chunk` (`~4,800 tok/s` short-context, `~3,600–4,000 tok/s` at 250K → `~62–70 s` TTFT)**.

---

## (c) Candidate Designs Ranked by Gain / Risk

### Rank 1 (Highest Gain, Bit-Exact / Low Accuracy Risk): **Fused Tiled Indexer + Sparse-Index Attention + `kv_len`-Invariant Programs (Eliminate Dense Mask, Score Round-Trips, and Per-Chunk Program Creation)**
- **Core idea:** Replace the 3-stage dense pipeline (`4×` unfused `idx_matmul` → `3`-pass dense `topk_mask` → dense `sdpa_masked` over `250K` rows) with two fused stages whose **device programs are `kv_len`-invariant** (all `kv_len` / `pos0` / `pos1` / page-table bounds passed as runtime args, zero shape-keyed program cache growth across chunks):
  1. **Fused 4-Head Tiled Indexer + Streaming Top-2048 Indices Kernel (`kv_len`-invariant):** Tile over `q_tile = 64–128` queries and `k_tile = 256–512` keys in L1. Accumulate `sum_{h=0..3} w_h * ReLU(Q_h @ K^T)` in L1/DST across all 4 heads so `[q_tile, L]` **never hits DRAM**. Pass `kv_len` / `num_pages` as runtime args so ONE compiled program serves every chunk from `4K` to `262K` (zero per-`kv_len` program cache entries and zero persistent program-table DRAM growth). Maintain a running top-2048 index set outputting `[C, 2048]` `uint32` (`33.6 MB/layer`, `61×` smaller than the `2.05 GB/layer` dense mask).
  2. **Sparse-Gather FlashAttention-2 (Read Only Selected `2,048` Rows, `kv_len`-invariant):** For each `32`-query tile, gather only the selected `2,048` K/V rows (or query-tile union) directly from `k_cache_paged`/`v_cache_paged` via `block_table` runtime args, and run FlashAttention-2 over fixed width `K_sel = 2,048` (instead of variable `pos1 = 8K..254K`!). Because `K_sel = 2,048` is constant, **both the gather and SDPA programs are 100% `kv_len`-invariant** — eliminating the ~60 distinct `kv_len` program sets (`slice`, `permute`, `matmul`, `relu`, `multiply`, `add`, `sdpa`) currently created across a `250K` prompt (which also eliminates host program-factory overhead and persistent program-table DRAM accumulation; exact host time and persistent DRAM bytes for those ~60 program sets will be measured in Profile Gap #1).
- **Expected gain **[estimate]**:**
  - DSA at `250K`: `7,204 ms` → **`~350–550 ms/chunk`** (`~13×–20×` faster DSA).
  - Full `250K` TTFT: **`305.7 s` (`817 tok/s`) → `~105–120 s` (`~2,100–2,400 tok/s`)** — **flat from `8K` to `250K`!**
- **Exactness / Accuracy:** **Exact top-2048 set** (same mathematical definition as reference; `0` extra unselected keys, `>= 2,040/2,048` overlap). Must pass full `276`-length sweep, `8K/32K/122K/250K` needles, and `decode == prefill == CPU ref` semantics gate.
- **Risk:** Medium (2 new C++ Metalium kernels; must follow staged protocol: 1-chip tiny → 1-chip real dims → 4-chip).
- **Immediate quick-win sub-step (Zero new C++, 1 day):** Before the fused kernels land, fix the `q_sub=256` 64-core drop in `prefill.py:527` by either restoring `q_sub=512` (`110` cores) with `sc_raw` freed early, or splitting each `32`-row tile into `16` units in `nemochonk_dsa_topk_mask.cpp` so `q_sub=256` still uses all `110` cores (`~1.7×` immediate speedup on `topk_mask` at `>128K`).

### Rank 2 (High Gain on Both `8K` and `250K`, Bit-Exact): **Device-Side MoE Router + Group Metadata (Eliminate `moe_d2h_sync` `772 ms/chunk`)**
- **Core idea:** Move `sigmoid_bias_topk` + `build_group_metadata_cpu` (`prefill.py:890-915`) from host Python/CPU to a small on-device kernel (or overlap layer `l`'s host metadata build behind layer `l`'s `shared_expert` + next layer's norm). Today, `moe_d2h_sync` (`686.6 ms`) + `moe_meta_h2d` (`85.4 ms`) = **`772 ms` per 4K chunk** is pure pipeline drain + host sync overhead across 28 MoE layers.
- **Expected gain **[estimate]**:**
  - Saves **`~600–650 ms` per 4K chunk** at EVERY context length (`8K` → `250K`)!
  - `8K` TTFT: `3.45 s` (`2,370 tok/s`) → **`~2.2 s` (`~3,700 tok/s`)**.
  - Combined with Rank 1 at `250K`: **`~105–120 s` → `~68–80 s` (`~3,100–3,650 tok/s`)** — matching or beating DGX Spark (`76 s`) on 4× P300c!
- **Exactness / Accuracy:** **Bit-exact (`0.0` max_abs)** if the device top-k matches `sigmoid_bias_topk` tie-breaking, or exact routing match (`100%` expert set agreement) verified by `stat14` + `276`-length sweep.
- **Risk:** Low–Medium (small self-contained routing/prefix-sum kernel on `C=4,096 × 512` logits, no attention math touched).

### Rank 3 (Medium Prefill Gain + Major Decode & Capacity Gain, Needs Accuracy Gate): **`BFP8_B` Storage for `idx_K` and `K/V` + 4-Chip Position-Sharded Indexer**
- **Core idea:**
  1. Store `idx_k_cache_paged` (and optionally `k_cache_paged`/`v_cache_paged`) in **`BFP8_B`** instead of `BF16` (`-46.9%` bytes read & stored).
  2. Shard `idx_K` (and K/V) by **position** across the 4 chips (each chip scores `L/4` positions in parallel and exchanges only the top-2048 candidate scores/indices across the 2-link ring — `23.5 us` for `2 MiB` measured in `lc1_breakdown`), giving `4×` compute and `4×` DRAM bandwidth for the indexer (`~56 ms → ~14 ms` compute floor!).
- **Expected gain **[estimate]**:**
  - Prefill: cuts Rank 1's residual DSA cost by another **`2×–3×`** at `250K` (making `250K` prefill nearly identical in speed to `8K`).
  - **Decode at `250K`:** cuts `idx_K` scan time by `~45%` (BFP8) or `~4×` (position-sharded), pushing `250K` plain decode back toward `55–60 tok/s`.
  - **Concurrency:** `BFP8` KV nearly doubles the shared KV pool (`416K → ~780K` tokens).
- **Exactness / Accuracy:** **NOT bit-exact** (quantizing `idx_K` and `K/V` from BF16 to BFP8 introduces small score perturbations). Requires full accuracy gate: `top-2048` overlap (`>= 2,040/2,048`), `stat14`, long-context `8K/16K/32K` vs FP32 CPU reference (`N4-2`), `9/9` needles, and IFEval spot-check.
- **Risk:** Medium–High (accuracy risk on `idx_K` BFP8 at `250K` + ring merge synchronization complexity). Best sequenced **after** Rank 1 (exact sparse attention) and Rank 2 (MoE sync removal), and gated on Profile Gap #3 first.

---

## Recommended Execution Sequence (After B7 Merges)
1. **Profile Runs (1 short card session):** Run the 3 profile gaps above (`master` breakdown at `8K/32K/122K/250K`, real-text query-group union sizes, and `idx_K`/`K/V` BFP8 overlap probe).
2. **Rank 1 (Exact Fused Indexer + Sparse-Gather SDPA):** Eliminates the `O(L²)` wall (`306 s → ~110 s` at `250K`, flat scaling).
3. **Rank 2 (Eliminate `moe_d2h_sync`):** Eliminates the `772 ms/chunk` `O(1)` host-sync wall (`8K: 3.45 s → ~2.2 s`; `250K: ~110 s → ~72 s`).
4. **Rank 3 (`BFP8_B` `idx_K`/KV + Position-Sharded Indexer):** Only if Profile Gap #3 passes accuracy, for `1.88×` KV pool capacity and faster `250K` decode.

---

## (d) Unified Storage Design: Pool Capacity, Long-Context Prefill & Host-RAM Parking

Lotto's requirement: treat **on-card shared KV pool capacity**, **long-context prefill speed**, and **host-RAM parking** as **one unified storage format** (format in host RAM == format on card, so parking/restoring a context block is a pure DMA/memcpy with zero transcoding).

### 1. Position-Sharded K/V + Index (`e1-ring-cp` from `docs/KV_TIERING.md`)
Today every chip holds a full replicated copy of `K`, `V`, and `idx_K` (`655,360 B/block` = `10,240 B/token` per chip across 8 DSA layers). Under `e1-ring-cp`, logical block `b` (`64` tokens) is stored on **one chip** (`chip = b % 4`, round-robin striping):
- **Capacity:** Immediately **`4×`** on-card KV pool capacity (`416K → 1.66M` tokens in BF16) with zero quantization loss.
- **Prefill & decode bandwidth:** Each chip stores and scans only **`1/4`** of `idx_K` and `K/V` per chunk (`4×` effective DRAM bandwidth = `1.2 TB/s` aggregate, `4×` indexer compute = `~14 ms` floor at `250K`!).
- **Exact global top-2048 across 4 chips:**
  1. Each chip `c ∈ {0..3}` scores only its own `L/4` local positions and selects its local top-`2,048` `(score_bf16, global_pos_u32)` pairs (`<= 16 KiB/query`).
  2. All-gather the 4 chips' local top-2048 pairs over the 2-link ring:
     - **Decode (`B=1`):** `4 × 2,048 × 8 B = 64 KiB` → **`~14 us/layer`** (`~0.11 ms` / 8 layers; calibrated from `raw/lc1_breakdown_and_microbench.json`: `4 KiB = 12.8 us`, `2 MiB = 23.5 us`).
     - **Prefill (`q_tile=256`):** `256 × 64 KiB = 16 MiB` (or `8 MiB` with `uint16` local index + chip id) → **`~0.2–0.4 ms/layer`** (`~2–3 ms` / 8 layers).
  3. Each chip deterministically merges the `8,192` candidates (tie-breaking by `global_pos` ascending) to obtain the **exact same global top-2048 set** as the replicated reference.
- **Load balance & skew handling:**
  - Round-robin striping by 64-token block splits any contiguous window (local window, sink, needle paragraph) **evenly `512 / 512 / 512 / 512`** across the 4 chips.
  - **Worst-case adversarial skew** (all `2,048` selected rows on 1 chip):
    - *Decode:* Gather-and-all-gather of the selected `2,048` K/V rows (`2 MiB` = **`23.5 us`** measured) or local partial attention + FP32 LSE ring-merge (`16 KiB` = `~13 us`). Even at 100% skew, the busiest chip reads at most `2,048` rows — **never slower than today's replicated path**, and **`4×` faster** when balanced.
    - *Prefill:* Local partial FlashAttention-2 over each chip's owned subset `S_c` followed by deterministic FP32 LSE ring-merge (`(o_c, m_c, l_c)` in fixed chip order `c = 0, 1, 2, 3`).
- **Merge precision & exactness contract:**
  - *Decode gather + all-gather K/V:* **`0.0` bit-exact** vs replicated AND `solo == batched == verify` is `0.0` bit-exact.
  - *Local partial attention + FP32 LSE merge:* Within `~1e-5` FP32 of replicated (different summation order across chips), while **`solo == batched == verify == prefill` remains `0.0` bit-exact** because every path executes the identical deterministic `c = 0, 1, 2, 3` FP32 LSE reduction.

### 2. `BFP8_B` K/V + Index
- **Bytes:** `1,088 B / 1,024-elem tile = 1.0625 B/val` (`0.531×` BF16). Cuts per-token storage from `10,240 B` → **`5,440 B/token`** (`348,160 B/block`), increasing pool capacity by **`1.88×`** (`416K → 782K` replicated; **`3.13M` tokens** when combined with `e1-ring-cp`).
- **Speed:** Cuts `idx_K` and `K/V` DRAM traffic by **`46.9%`** (directly helping `250K` decode `idx_K` scan and `250K` prefill after Rank 1 removes the dense mask).
- **Gate:** Not bit-exact; requires `top-2048` overlap (`>= 2,040/2,048`), `stat14`, `N4-2` long-context CPU-ref (`8K/16K/32K`), `9/9` needles, and IFEval spot-check.

### 3. `BFP4_B` K/V with Orthogonal Rotation `R` (TurboQuant-Style) — Code Audit
Checked directly against [nemochonk_ref.py](file:///home/ttuser/work/nemochonk/nemochonk_ref.py#L290-L350) and our TP=4 layout:
- **`Q` and `K` (`head_dim = 256`, NoPE, 16 Q heads sharded 4/chip, 1 KV head):**
  - `q = x @ W_q^T`, `k = x @ W_k^T` — **NO RoPE, NO Q/K norm, NO gate, NO TP split inside `head_dim=256`, NO shared projection.**
  - An orthogonal `256 × 256` matrix `R_K` (`R_K R_K^T = I`, e.g., Walsh-Hadamard or random orthogonal) folds **100% cleanly into `W_q` (per head) and `W_k` at load time with ZERO runtime cost**: `q'_h · k' = (q_h R_K)(k R_K)^T = q_h · k` (exact).
- **`V` and `W_o` (`head_dim = 256`, 1 KV head → 16 heads → `W_o [3072, 4096]` sharded by head `[3072, 1024]`/chip):**
  - `v = x @ W_v^T`, `o_h = probs_h @ V`, `y = sum_h o_h @ W_{o,h}^T` — **NO V norm, NO output gate, NO TP split inside `head_dim=256`, NO shared projection.**
  - An orthogonal `256 × 256` matrix `R_V` folds **100% cleanly into `W_v` and `W_o` (per head) at load time with ZERO runtime cost**: `(probs_h @ (V R_V)) @ (R_V^T W_{o,h}^T) = (probs_h @ V) @ W_{o,h}^T` (exact).
- **`idx_Q` and `idx_K` (`idx_head_dim = 128`) — BREAKS ZERO-COST FOLDING:**
  - In [nemochonk_ref.py](file:///home/ttuser/work/nemochonk/nemochonk_ref.py#L305-L311), `idx_k` passes through **`F.layer_norm(idx_k, (128,), k_norm.weight, k_norm.bias, norm_eps)`** *after* `wk.weight`! Because elementwise learned `gamma`/`beta` do not commute with an orthogonal rotation `R_idx`, `R_idx` **cannot** be folded into `wk.weight`.
  - `idx_q` (`nemochonk_ref.py:322`) has `q_input_norm` *before* `wq_b` and no norm after, so `R_idx` *can* fold into `wq_b`, while `idx_k` would need a tiny runtime `[T, 128] @ [128, 128]` (or FWHT) right after `k_norm` (`~1 us` decode, `~0.1 ms` prefill). Alternatively, since `idx_k` is already LayerNorm-ed (unit variance) and only `128` dims (`20%` of KV bytes), keeping `idx_k` in **`BFP8_B`** while applying `BFP4_B + R` to `K/V` avoids any runtime rotation and protects top-2048 recall.
- **Planned CPU accuracy experiment (when CPU cores are free):** Run on real `K/V/idx_K` activations from our FP32 CPU reference: `BFP4_B` (no `R`), `BFP4_B + Hadamard R`, `BFP4_B + random orthogonal R`, with `BFP8_B` as control — reporting attention output PCC, top-2048 overlap, and last-token KL. **Policy:** Given mixed public 4-bit TurboQuant results (vLLM study: `+1.17%` ppl for 8b K + 4b V, `+2.7%` for 4b both), nothing below 8 bits becomes default without passing our full task accuracy gate (IFEval/GSM8K/HumanEval + long-context needles).

### 4. Host-RAM Parking (`format in host RAM == format on card`)
With identical tile/block layout in host RAM and device DRAM, parking or restoring a 64-token block is a raw DMA copy (no dequant/requant or layout conversion). At measured unpinned PCIe H2D (`26.6 GB/s` aggregate across 4 chips from `raw/lc1_breakdown_and_microbench.json`):
- Restoring a **full 250K context** from host RAM takes: `96 ms` (`BF16`, `2.56 GB`) → **`51 ms`** (`BFP8`, `1.36 GB`) → **`32 ms`** (`BFP4 K/V + BFP8 idx_K`, `0.85 GB`)!

### 5. Unified Storage Comparison Table (`4 × P300c`, `4.05 GiB/chip` KV Pool Budget)

| Storage Design | Bytes/tok (8L total / per chip) | On-Card Pool Tokens | Tokens per `100 GB` Host RAM | Decode `ms/tok` @ `32K` / `250K` | Prefill `250K` TTFT (`tok/s`) | Exactness / Gate Required |
|---|---:|---:|---:|---|---|---|
| **0. Current (`BF16` replicated + dense prefill)** | `10,240` / `10,240` | **`416K`** **[measured]** | `9.77M` (`37× 262K`) | **`21.0` / `28.9 ms`** **[measured]** | **`305.7 s` (`817/s`)** **[measured]** | Baseline (exact) |
| **1. `e1-ring-cp` (`BF16` pos-sharded) + Rank 1 sparse prefill** | `10,240` / `2,560` | **`1.66M`** (`4.0×`) **[computed]** | `9.77M` (`37× 262K`) | **`~17.0` / `~19.5 ms`** **[estimate]** | **`~95–105 s` (`~2,400–2,600/s`)** **[estimate]** | **Exact** (`0.0` gather-AG; `0.0` solo==batched==verify w/ LSE) |
| **2. `e1-ring-cp` + Rank 1 + Rank 2 (no `moe_d2h_sync`)** | `10,240` / `2,560` | **`1.66M`** (`4.0×`) **[computed]** | `9.77M` (`37× 262K`) | **`~17.0` / `~19.5 ms`** **[estimate]** | **`~58–68 s` (`~3,700–4,300/s`)** **[estimate]** | **Exact** (routing parity verified) |
| **3. `BFP8_B` K/V + `idx_K` (replicated) + Rank 1+2** | `5,440` / `5,440` | **`782K`** (`1.9×`) **[computed]** | `18.38M` (`70× 262K`) | **`~18.5` / `~23.0 ms`** **[estimate]** | **`~65–75 s` (`~3,300–3,800/s`)** **[estimate]** | Needs accuracy gate (`stat14`, `N4-2`, needles, IFEval) |
| **4. `e1-ring-cp` + `BFP8_B` K/V + `idx_K` + Rank 1+2** | `5,440` / `1,360` | **`3.13M`** (`7.5×`) **[computed]** | `18.38M` (`70× 262K`) | **`~16.5` / `~18.0 ms`** **[estimate]** | **`~55–63 s` (`~4,000–4,500/s`)** **[estimate]** | Needs accuracy gate (`stat14`, `N4-2`, needles, IFEval) |
| **5. `e1-ring-cp` + `BFP4_B+R` K/V + `BFP8_B` `idx_K` + Rank 1+2** | `3,392` / `848` | **`5.02M`** (`12.1×`) **[computed]** | `29.48M` (`112× 262K`) | **`~16.3` / `~17.5 ms`** **[estimate]** | **`~54–62 s` (`~4,000–4,600/s`)** **[estimate]** | **Full task accuracy gate required** (CPU `R` study first; opt-in until proven) |
| **6. `e1-ring-cp` + `BFP4_B+R` all (`K/V` + `idx_K` w/ runtime `R_idx`)** | `2,880` / `720` | **`5.91M`** (`14.2×`) **[computed]** | `34.72M` (`132× 262K`) | **`~16.2` / `~17.2 ms`** **[estimate]** | **`~53–61 s` (`~4,100–4,700/s`)** **[estimate]** | **Full task accuracy gate required** (high risk on `idx_K` 4b recall) |

---

## (e) Approved Quick Win & Lessons from Tenstorrent's QB2 Reference (`muse_glimmer_30b_qb2`)

### 1. Approved First P1 Commit (Bit-Exact Quick Win + Core-Utilization Audit)
- **Fix `nemochonk_dsa_topk_mask.cpp` for `q_sub = 256`:** Split each 32-row tile into **16 units** (1 row BRISC + 1 row NCRISC per unit, `32 B`-aligned or `2 × 16`-col halves) so `q_sub = 256` (`Ht = 8`) yields `128` units → **110/110 cores active** (recovering the `110 → 64` core regression introduced when `c5bb688` lowered `q_sub` from `512` to `256` at `> 128K`). Bit-exact (`0.0`), measured at `250K`.
- **Heavy-kernel core-utilization guard:** Add a startup/gate check listing any heavy kernel (prefill/decode matmul, `topk_mask`, `grouped_experts`, `sparse_kv_gather`) launched on `< 80%` (`< 88/110`) of Tensix cores so regressions like `64/110` cannot slip in silently.

### 2. End-State Architecture Informed by Tenstorrent's QB2 Reference
Audited read-only from `~/work/bfp4-quant/upstream/tt-metal/models/demos/muse_glimmer_30b_qb2/tt/{generator,prepared_prefill,multichip_decoder}.py` (Apache-2.0):

1. **Traced Prefill as the P1 End State (`Rank 1 + Rank 2 → Traced Prefill`):**
   - `MuseGlimmerGenerator` pre-allocates persistent buffers for `BUCKETS = (32..4096)` with `start` as a device tensor (`[1]` `int32`), captures ALL prefill, head, decode, and sampling traces **once** at startup (`24` traces, live for server life), and performs **zero compiles and zero allocations in service** — eliminating the entire B7 allocation-under-live-traces problem by construction.
   - Our exact two blockers to reach this end state are **Rank 1** (`kv_len`-invariant DSA programs taking `pos0`/`pos1`/`block_table` as device/runtime args) and **Rank 2** (on-device MoE router + group metadata, removing the 28 host syncs).
   - **Yielding decode during traced prefill:** A traced `C=4,096` chunk (`~0.8–1.0 s`) cannot yield mid-trace. Two clean designs keep concurrent decode ITL `<= 150 ms`:
     - *Small traced chunks (`C = 512`):* `~100–130 ms` per full 40-block trace; zero mid-chunk state handoff, `~10–15%` lower prefill throughput due to more MoE/dense weight reads.
     - *Sub-group traces (`8` traces of `5` blocks each at `C = 4,096`):* Keeps full `C = 4,096` MoE weight reuse (`~100–125 ms` per 5-block trace), writing `streams[0..2]` into pre-allocated persistent DRAM between sub-group traces and interleaving 1–2 traced decode steps in between.
2. **`BFP8` K/V Support:** QB2 Muse-Glimmer passes release evals (`AIME 93.3`, `GPQA 83.75` vs `83.5` card) with `BFP8` K/V (even with BFP4 weights). Supports our Rank 3 gate; does not replace our NemoChonk task gate.
3. **Scaling Batch `8 → 16 / 32` (1 Tile = 32 Rows):**
   - *GDP state (`10.8 MiB/slot/chip`):* `8 → 32` adds only `+259 MiB/chip` (`< 1%` DRAM) — not a blocker.
   - *KV pool:* `B = 32 × 32K = 1M` tokens requires `e1-ring-cp` (`1.66M` BF16 / `3.13M` BFP8).
   - *MoE expert union (the real bound, `512` experts, `top-10`, `1.65 MiB/expert/chip`, `28` layers):* Coupon-collector expected unique experts/layer grows `74.6` (`B=8`, `3.45 GiB/step`, **`267 tok/s @ 30 ms`** [measured]) → `138.2` (`B=16`, `6.39 GiB/step`, **`~355 tok/s @ ~45 ms`** [estimate]) → `239.2` (`B=32`, `11.06 GiB/step`, **`~445 tok/s @ ~72 ms`** [estimate]). Unlike dense Muse-Glimmer (`17.2 → 32.1 ms` for `B=1→32`), NemoChonk's 512-expert MoE makes **`B = 16`** the latency/throughput sweet spot.
4. **Device Token Feedback & Async Readback:** Today `batched_runner.step_batched` does synchronous H2D (`toks`, `slot_ids`, `pos_B`) + blocking D2H (`argmax_out`) every step, costing **`~1.0–1.5 ms/step`** (`~3–5%` at `B=8`, `~6–10%` at `B=1` [computed] from `29.95 ms` runner vs `30.9 ms` `emx` p50). On-device `Sampling1D` feedback + async D2H of step `t-1` recovers `~0.8–1.2 ms/step`.
5. **Collectives (`BFP8` + Persistent CCL Buffers):**
   - *Persistent CCL buffers (`MultichipDecoder.ccl_buffers`):* **`0.0` bit-exact**, removes per-op CCL buffer setup; safe for all `72` reductions.
   - *`BFP8_B` collectives:* Not bit-exact (needs accuracy gate). Lowest-risk targets are MoE `routed_lat` (immediately RMSNorm-ed) and FFN `w2` (`dense_ffn`/`shared_ffn`), mirroring Muse-Glimmer (`bfloat8_b` on `mlp.down_proj`, `bfloat16` on sensitive `sliding_attention`); keep `GDP wo` and `DSA wo` in `BF16/FP32` unless gated.
6. **Additional QB2 Hybrid-Model Patterns (`qwen38_27b_qb2`, Apache-2.0):**
   - *Fused comm+matmul (`S1` candidate):* `ttnn.experimental.all_gather_minimal_matmul_async` and `minimal_matmul_strided_reduce_scatter_async` (`decoder_tp.py _linear`) fuse communication + matmul with persistent buffers for `wqkvgdb`/`wo`/shared FFN (verify presence, precision, and fixed summation order in our image).
   - *Recurrent traced-prefill retention (`P1` end state):* `_release_traces(keep_prefill=True)` keeps prefill traces of a recurrent model live while decode traces are swapped.
   - *Device-side grammar mask (`JSON/tool calls` later):* in-sampler grammar masking (`tests/unit/test_device_grammar.py`) avoids host-side vocab masking overhead.
   - *Batched padded short prefill (`P1` short-prompt wall throughput):* pack several waiting short prompts (`17–64` tokens) as independent rows of one padded chunk launch (same WY/SDPA math as lone padded prefill → `0.0` bit-identical regardless of load, recovering 8-client wall throughput `180.6 → ~210+ tok/s` without deviating from the lone path).
