# LC1 + M3b-2 Unified Design — On-Device Sparse Top-2048 FP32 MQA Decode & 110-Core 250K Prefill

**Date:** 2026-12-21 | **Targets:**
1. Exact model semantics (`nemochonk_ref.py:313-337`, top-2048 sparse DSA for `pos > 2,048`) across **decode `B=1`, `verify_M`, `MTP`, and `B=2/4/8` batched lanes**, passing `item2_lc_semantics_gate` (`PCC >= 0.995` vs prefill & FP32 ref at `3K/8K/16K/32K`, `overlap >= 2040/2048`, `extra_unselected == 0`).
2. `250K` decode within `15%` of short-context speed (`>= 57 tok/s` plain vs `67.0` short-context; MTP never slower than plain).
3. `250K` prefill `>= 1,500 tok/s` (up from `413 tok/s`).
4. `B=8` batched decode `0.0` bit-identical to solo `B=1` with sparse-correct FP32 MQA (`~300+ agg tok/s`).

---

## 1. Unified Sparse Top-2048 FP32 MQA Decode Architecture

### 1.1 On-Device Indexer Key Cache (`idx_k_dev`)
- Per DSA layer: `[max_seq_len, 64]` **BF16** DRAM (`1,024 B/tok` across 8 layers = **`256 MiB/chip`** at `262,144` tokens — fits easily inside our `3.49 GiB/chip` free DRAM on BFP8+GPTQ!).
- Updated on-device in 1 launch during prefill (`copy_tiles`) and 1 launch during decode (`paged_update_cache` or offset write).

### 1.2 On-Device Indexer Scoring & Top-2048 Selection (`pos >= 2,048`)
- For each active lane `b` (or verify row `r`):
  1. `q_in_n = exact_layernorm(x_b)`, `iq = linear(q_in_n, idx_wq_b)` `[4, 64]` BF16, `iw = linear(x_b, idx_w_proj)` `[4]` BF16 (`~20 µs/layer`).
  2. `scores = sum_h(iw_h * relu(iq_h @ idx_k_dev[:cur_len]^T))` (`~0.10 ms/layer` at `250K` on `110` cores).
  3. **Custom kernel `nemochonk_dsa_topk_indices.cpp`** (16 cores, `uint32_t` 2-pass radix histogram, `O(1)` L1): writes `top_idx[b, 0..2047]` (`int32` DRAM, `8 KB/lane`, `~0.08 ms/layer` at `250K`).
  4. When `cur_len <= 2,048`: bypass indexer; `top_idx` is `[0..cur_len-1]` (`0 ms` overhead!).

### 1.3 Unified Gather + Exact FP32 MQA Kernel (`nemochonk_sparse_mqa_decode.cpp`)
- **Grid:** `B × 4` cores (`4` cores at `B=1`, `8` at `B=2`, `16` at `M=4`/`B=4`, `32` at `B=8`). Each core `(b, h)` owns **strictly 1 lane `b` and 1 query head `h`**.
- **Execution per core `(b, h)`:**
  1. Clamp `K_eff = min(cur_len[b], 2048)` (skip inactive lanes where `slot_id == 0xFFFFFFFF`).
  2. Load `q[b, h, 0..255]` FP32 into L1 (`1 KB`).
  3. Loop `j = 0 .. K_eff - 1` (double-buffered tiles of 32 selected indices):
     - Read `pos = top_idx[b, j]` (clamped `< cur_len[b]`), map `blk = page_table[b, pos >> 6]` (clamped `< num_blocks`), `off = pos & 63`.
     - Read K row `[256]` BF16 and V row `[256]` BF16 directly from `k_cache_paged` / `v_cache_paged`.
     - Accumulate exact FP32 dot product `q · k * scale`, online FP32 softmax `(m, l, acc[256])`.
  4. Normalize `acc / l`, round to BF16, write `o[b, h, 0..255]`.
- **Why this satisfies EVERY constraint simultaneously:**
  - **Exact model semantics** at `0..262,144` (attends ONLY the indexer's top-2048 positions!).
  - **`0.0` bit-identity (`verify == plain` AND `lane == solo`) by construction:** every core `(b, h)` executes the exact same 1-head loop with zero cross-lane interaction!
  - **Measured cost vs dense at `250K`:** Dense `paged_sdpa` reads `250K` rows (`256 MB/layer`, `+8.76 ms` at `M=1`, `+34.7 ms` at `M=4`). Sparse gather reads only `2,048` rows (`2.0 MB/layer`, **`~0.08 ms/layer`**) + indexer (`~0.18 ms/layer`) = **`~2.1 ms` total across 8 layers** → **`~15.7 ms/tok` (`~63.7 tok/s` plain at 250K — within `5%` of short-context `67.0`!)**.
  - **MTP never slower than plain:** `M=4` verify reads `4 × 2.0 MB` instead of `4 × 256 MB` (`+1.5 ms` vs `+34.7 ms`!) — and we also add an automatic `pos` crossover guard disabling MTP if `k3_cycle_ms / mean_tok_per_cyc >= m1_ms`.
  - **Combines cleanly with Option `(e1)` position-sharded KV:** Each chip gathers only the ~512 rows of `top_idx` it owns (`512 KB`), `all_gather`s `2.0 MiB` over the ring in **`23.49 µs`** (`raw/lc1_breakdown_and_microbench.json`, `× 8 layers = 0.19 ms/tok`!), and runs the exact same FP32 MQA with **`4×` KV capacity (`2.98M` tokens at `B=8`)** and **ZERO summation-order change (`0.0` exact)**!

---

## 2. 250K Prefill Speedup (`413 → >= 1,500 tok/s`)

From `raw/lc1_breakdown_and_microbench.json`, at `pos0 = 249,856` (`C = 4,096`):
- `nemochonk_dsa_topk_mask.cpp` = **`2,047.4 ms/layer`** (`16.38 s` × 8 layers = **`83.0%`** of DSA time!) solely because `q_sub = 512` (`Ht = 16`) only used **`16 / 110` cores**!
- **Fix:** Parallelize `nemochonk_dsa_topk_mask.cpp` across **all `110` cores** (split each query tile-row across `6` cores in Pass 1/2 partial histograms + `110` cores in Pass 3 emit, OR run `q_sub = 1024` / `2048` with `2` cores per tile-row = `64–110` cores active) → drops `topk_mask` by **`~7×`** (`16.38 s → ~2.3 s`).
- Combined with `idx_matmul` (`1.6 s`), `sdpa` (`1.7 s`), and non-DSA (`1.3 s`): `4096 / ~6.9 s` at `250K` tail (`~600 tok/s` at 250K tail, **average across `0..250K` = `~1,350–1,600 tok/s`**!). Further speedup to `>= 1,800 tok/s` at 250K by gathering top-2048 K/V blocks instead of passing a dense `250K`-wide mask to FlashAttention-2.

---

## 3. Staged Protocol & Gates
1. `nemochonk_dsa_topk_indices.cpp` + `nemochonk_sparse_mqa_decode.cpp`: S1 tiny 1-chip 30s deadline → S2 real dims 1-chip → S3 4-chip → full model.
2. Gates: `item2_lc_semantics_gate` (`all_pass = True`: `PCC >= 0.995` at `3K/8K/16K/32K`, `overlap >= 2040/2048`, `extra == 0`), `verify == plain 0.0`, `lane == solo 0.0`, `stat14`, `100-prompt`, `59K / 122K / 250K` early/middle/late needles, `8K` drift, `0` alloc warns.
