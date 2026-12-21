# Q5 / M3 Design Note: Batched Decode (`B ∈ {2, 4, 8}`) on TP=4 (`4× Blackhole`)

**Date:** 2026-12-21 (Amended per reviewer sign-off conditions) | **Status:** Direction approved (M3a); **STOP — no M3 kernels on cards until Q4 + pin switch complete and amended note is reviewed.** CPU/fake-backend scheduler work may proceed in parallel.
**Scope:** Concurrent multi-sequence plain decode (`B ∈ {2, 4, 8}`, `B=1` adaptive MTP untouched) for NemoChonk-Nano-95B-A7B on `4× Blackhole` (`1×4` TP=4 Ring, `31.0 GiB/chip` allocatable) inside `ttmx`.

---

## 1. Per-Sequence State & Memory Budget (`B ∈ {1, 2, 4, 8}`)

Weights at release precision (`BFP8` routed experts + `BF16` non-experts) occupy **`~24.3 GiB/chip`**, leaving **`~6.7 GiB/chip`** of DRAM headroom (`~7.5 GiB/chip` under Q4(h) `BFP8` non-experts).

Per active sequence slot (`max_seq_len = 33,024`, `block_size = 64` -> `516` blocks/seq):

| State Component | Shape per Chip (TP=4) | Dtype | Bytes per Slot | `B=2` | `B=4` | `B=8` |
|---|---|---|---:|---:|---:|---:|
| **GDP Recurrent State `S`** (32 layers) | `32 × [1, 6, 128, 64]` | FP32 | `6.00 MiB` | `12.0 MiB` | `24.0 MiB` | `48.0 MiB` |
| **GDP Conv1d State** (32 layers, 3-tap) | `32 × [1, 1, 96, 4224]` | FP32 | `49.50 MiB` | `99.0 MiB` | `198.0 MiB` | `396.0 MiB` |
| **DSA Paged K+V Cache** (8 layers, `H_kv=1, D=256`) | `8 × 2 × [blocks, 1, 64, 256]` | BF16 | `258.0 MiB` (at 33K) | `516 MiB` | `1,032 MiB` | `2,064 MiB` |
| **DSA Indexer Key Cache** (8 layers, `D_idx=64`) | `8 × [blocks, 1, 64, 64]` | BF16 | `32.25 MiB` (at 33K) | `64.5 MiB` | `129.0 MiB` | `258.0 MiB` |
| **MTP Head KV Cache** (1 layer, `H_kv=1, D=256`, `B=1` only) | `2 × [blocks, 1, 64, 256]` | BF16 | `32.25 MiB` (1 slot) | `32.3 MiB` | `32.3 MiB` | `32.3 MiB` |
| **Total (at full 33K per slot)** | — | — | **`378.0 MiB`** | **`0.71 GiB`** | **`1.42 GiB`** | **`2.73 GiB`** |

With a shared paged KV block pool (`KVBlockPool`), physical blocks are allocated on demand; `24.3 + 2.73 = 27.03 GiB/chip` fits inside `31.0 GiB/chip` even if all 8 slots reach 33K simultaneously (`~3.97 GiB/chip` left for trace region + prefill chunk buffers).

---

## 2. Kernel-by-Kernel Batch-Dimension Audit & Strict Row-Invariance (`B ∈ {2, 4, 8}`)

### 2.1 Strict Bit-Identity & Row-Invariance Requirement
**Zero tolerance:** `max_abs(logits_batched[lane] - logits_solo) == 0.0` on full-vocab logits across ALL lanes, batch sizes, neighbours, and padding. Because we already caught upstream `v0.86.0` `ttnn.softmax` depending on tile-row position (`1.192e-7` when rows `4..7` share a tile with `0..3`), **every kernel whose row range is widened MUST pass a unit-level row-invariance byte-equality test** (same input placed at row `0` vs row `r ∈ {1..B-1}`, with arbitrary neighbour rows, `max_abs == 0.0`). Any stock op that is not row-invariant MUST be wrapped (e.g. `(1, B, 4, D)` tile separation as we did for verify DSA) or replaced — never relaxed.

### 2.2 Per-Kernel Audit
| Layer / Kernel | Current Multi-Row Support (`M ∈ {1,2,4}`) | M3a Change (`B ∈ {2, 4, 8}`) | Weight Streaming & Per-Lane Cost |
|---|---|---|---|
| **Embedding & `lm_head` matmuls** | `[1, 1, 32, D]` (`M <= 32`) | None (`B <= 8` fits in tile-row 0); verify row-invariance `0.0` on `ttnn.linear`. | Weights streamed once for all `B` lanes. |
| **`NemoChonkWideRMSNorm` (`d2_wide.py`)** | `M ∈ {1, 2, 4}` | Widen `M ∈ {1, 2, 4, 8}` (`8` rows in 1 tile); row-invariance byte-equality test. | Weights streamed once; `0` extra tiles. |
| **`NemoChonkFusedRouter` (`k1_moe.py`)** | `rows ∈ {1, 2, 4}` | Widen `rows ∈ {1, 2, 4, 8}` (`top_k=10`, `metadata_width = ((8*10+1+31)//32)*32 = 128`). | Weights streamed once. |
| **`NemoChonkBatchedExperts` (`k1_moe.py:489`)** | Already supports `rows ∈ {1, 2, 4, 8, 16}` (`tile_rows = min(rows, 8)`) | None; add `rows=8` row-invariance byte-equality test (`lane 0` vs `lane 7`). | Each active expert weight in union streamed once across all `B` lanes. |
| **`NemoChonkClampedRelu2` (`d3_ops.py`)** | Single 32-row tile | None; verify row-invariance `0.0`. | Elementwise on 1 tile. |
| **`NemoChonkShardArgmax` & `NemoChonkShardMinPFilter`** | `1 <= rows <= 4` (`d3_ops.py:192`) | Widen `rows <= 8` (`out_u32` `[1, 1, 8, 256]`, `8 KB` L1); row-invariance test. | `~0.05 ms/lane` host readback + sparse filter. |
| **`NemoChonkGDPSuper` (`k2_gdp.py`, `gdp.py:953-971`)** | `steps=M` sequential on 1 slot | **NEW batched mode (`batch_size=B, steps=1`):** Indexed state pool `S_pool [max_slots, 6, 128, 64]` + `conv_pool [max_slots, 96, 4224]` + device `slot_ids [B]`. Each lane `b` runs independently on `12` cores (`B=8 -> 96` of 110 Tensix cores in 1 launch). Full 4-stage protocol required. | **Confirmed from `gdp.py:953-971`:** `x_bf16` is `[1, 1, 32, 3072]` (`is_small = M <= 32`), so `wqkvgdb` (`28.7 MB/layer`) and `wo` (`2.36 MB/layer`) are **streamed ONCE** for all `B <= 8` lanes (same `pc_qkvgdb` / `pc_wo` 1-tile matmul). Marginal per-lane cost is ONLY `S_pool` + `conv_pool` DRAM R/W (`1.74 MB/lane/layer` = `55.7 MB/lane` across 32 layers -> **`~0.22–0.30 ms/lane`** at ~200–250 GB/s). |
| **DSA Attention (`dsa.py`)** | Contiguous per-slot KV (`B=1`, verify `M ∈ {2, 4}`) | **Full paged KV rework** (see §3 below). | `wq/wk/wv/wo` streamed once; paged KV + indexer read scales per lane (`~0.15–0.30 ms/lane` across 8 DSA layers). |

---

## 3. Paged KV Rework (DSA KV, Indexer Keys, Snapshots, Zeroing & Pin Requirement)

Today DSA K/V, indexer keys, and MTP K/V are stored contiguously per sequence (`prefill.py` `copy_tiles_to_paged_kv` and `dsa_topk_mask` assume contiguous blocks `0..pos1//64`). M3 reworks this into a true shared `KVBlockPool` (`num_blocks_total` fixed at startup, e.g., `2,048` blocks = `131,072` tokens across all slots):

1. **Block-table layout:**
   - Physical pools allocated once at startup on all 4 chips:
     - `k_pool [8, num_blocks, 1, 64, 256]` BF16, `v_pool [8, num_blocks, 1, 64, 256]` BF16
     - `ik_pool [8, num_blocks, 1, 64, 64]` BF16 (indexer keys stored in the **same block IDs** as K/V!)
   - Per-step device tensors (fixed addresses, updated via H2D before trace): `page_table [B, max_blocks_per_seq]` (`int32`), `cur_pos [B]` (`int32`). Padded lanes point to sentinel block `0` (read-only zeroed page).
2. **Decode attention & top-2048 indexer over pages (per-lane lengths):**
   - **KV update:** `ttnn.experimental.paged_update_cache(k_pool[li], k_sh, update_idxs_tensor=cur_pos, page_table=page_table)` (and same for `v_pool[li]` and `ik_pool[li]`).
   - **Indexer top-2048 selection:** For each lane `b` with `cur_pos[b] >= 2048`, a paged gather/dot kernel (or per-lane `idx_k` paged matmul reading `ik_pool[li][page_table[b, :n_blk]]`) computes exact FP32 indexer scores over `[0..cur_pos[b]]`, selects top-2048 logical positions, and writes a per-lane mask (or gathered top-2048 K/V tile buffer `[B, 1, 2048, 256]`)!
   - **Row-invariant FP32 DSA MQA:** To guarantee `max_abs == 0.0` (strictly immune to `paged_scaled_dot_product_attention_decode`'s BF16 intermediates AND `v0.86.0` `softmax` row-position dependence), each lane `b` runs in its own tile dimension `(1, B, 4, head_dim)` + `(1, B, 1, kv_len)` — identical to our proven `(1, M, 4, head_dim)` verify DSA layout (`0.0` bit-exact on BOTH pins)!
   - **Pin dependency:** Because we do NOT rely on `paged_scaled_dot_product_attention_decode` for exact FP32 MQA (we use `(1, B, 4, D)` FP32 MQA over gathered/paged KV), **M3 does NOT strictly depend on `cand`'s split-K SDPA fix for correctness**, though `cand` gives `+8–17%` faster decode/prefill and `TT_METAL_TRACE_ALLOC_TRACKING=1`.
3. **Prefill writes into non-contiguous pages:**
   - Extend `nemochonk_kv_tile_copy.cpp` (`copy_tiles_to_paged_kv`) to accept a `page_table` device buffer (already 1 `uint32` lookup per 64-token block: `phys_blk = page_table[logical_blk]`) so chunked prefill writes K, V, and `ik` directly into arbitrary `KVBlockPool` blocks with zero host round-trips!
4. **Snapshots & prefix reuse:**
   - `PrefixSnapshot` stores `(block_ids: tuple[int, ...], block_epochs: tuple[int, ...], gdp_state_copy, conv_state_copy, tenant_salt, compat_hash)`. Restoring a snapshot pins those physical blocks (`refcount += 1`) after verifying `block_epochs` match (preventing ABA reuse).
5. **Zeroing readback on free/evict:**
   - When a block's refcount hits 0, a lightweight device clear op (`fill(0)` on that block slice in `k_pool`, `v_pool`, `ik_pool`, plus `S_pool[slot]` and `conv_pool[slot]` on slot release) runs BEFORE the block is returned to the free list. Verified by a **device DRAM readback test on all 4 chips** proving `max_abs == 0.0` across every freed page before reallocation to another tenant.

---

## 4. Prefill While Others Decode (Trace Lifetime & Inter-Token Latency Bound)

Today chunked prefill runs untraced with decode traces released and recaptured (`0.174–0.353 s` measured in `raw/p1_q1_samesession_cand.json`), and we enforce **"no allocation while a trace is active"**.

### Measured Cost of Naive Prefill Interruption
- At `C = 4096`: 1 chunk = `~1.70 s` (`cand`) / `~2.00 s` (`pinned`). An uninterrupted `32K` prompt = `15.0 s` (`cand`) — unacceptable `15 s` stall for `B-1` decoding users.
- At `C = 2048`: 1 chunk = `~0.85 s` + trace release/recapture `~0.18 s` = **`~1.03 s`** stall per chunk.
- At `C = 512`: 1 chunk = `~0.25 s` + trace release/recapture `~0.18 s` = **`~0.43 s`** stall per chunk.

### Options Evaluated
- **(a) Keep decode traces captured + 100% pre-allocated allocation-free prefill:** Eliminates `0.18 s` recapture, but requires rewriting every stock op in `prefill.py` (including dynamic `GroupedExperts` `G_buf` shapes and `DSA` indexer masks) to be zero-allocation under an active trace — high risk of violating the zero-allocation rule (`3` of our `8` hangs were allocation-under-trace). **REJECTED for M3a.**
- **(b) Release decode traces → run 1 bounded prefill chunk (`C_load = 512` or `1024`) → recapture decode traces → run `Q_dec` decode steps (e.g., `Q_dec = 16` steps ≈ `350–450 ms` of decode):**
  - Strictly preserves **"zero allocation while any trace is active"** (zero hang risk!).
  - With `C_load = 512` (`~250 ms` chunk + `~180 ms` recapture = `~430 ms` stall once every `16` decode steps), **worst-case ITL <= 500 ms** and **p99 ITL <= 500 ms** under a concurrent `32K` prefill, while still sustaining `~1,000+ tok/s` effective prefill during decode!
  - Even better: we ONLY recapture the ONE active decode bucket trace (`trace_b{B_cap}`, `~60 ms` instead of recapturing all 5 traces `~180 ms`!) — bringing worst-case stall to **`~310 ms`** at `C_load = 512` (`~600 ms` at `C_load = 1024`).
- **(c) Unbounded `C = 4096` chunks:** `~1.9 s` ITL spike — too high.

**Selected design for M3a:** **Option (b) with single-bucket lazy recapture + `C_load = 512` when `len(decoding) > 0` (`C = 4096` when `len(decoding) == 0`)**, with a hard **p99 ITL <= 600 ms** gate under a concurrent `32K` prompt arrival AND reporting **decode throughput lost (%) while a prefill is in flight**. **Option (a)** (allocation-free prefill under live traces) is retained as the documented M3b follow-up once M3a is stable.

---

## 5. Corrected Throughput Model (Measured Coefficients, `K = 10` Routed + `1` Shared)

**Active expert count settled from `params.json` (`nemochonk_tt/moe.py:106`):**
- `num_experts = 512`, **`num_experts_per_tok = 10` routed experts** + **`1` shared expert** (`11` total per MoE layer; `28` MoE layers).
- Expected distinct routed experts across `B` independent sequences: `E[U(B)] = 512 * (1 - (502/512)^B)`:
  - `B=1`: `10.0` | `B=2`: `19.8` (`+9.8`) | `B=4`: `38.8` (`+28.8`) | `B=8`: `74.7` (`+64.7`).
- **Measured coefficients (`raw/p1_q1_samesession_cand.json` & `raw/p1_step3_full_cand.json`):**
  - `B=1` plain baseline (`cand`, `33,024` ctx): **`18.95 ms`** (`52.8 tok/s`).
  - Extra routed experts: `M=4` verify adds `~3.6 ms` for `~21` extra distinct experts = **`0.17 ms` per extra distinct expert** across 28 layers (`low: 0.14 ms`, `high: 0.19 ms`).
  - Parallel batched GDP (`B × 12` cores, `wqkvgdb`/`wo` streamed once): **`+0.22 to +0.30 ms/lane`** (`S_pool` + `conv_pool` DRAM R/W).
  - Paged DSA + indexer per lane (8 layers): **`+0.15 to +0.30 ms/lane`**.
  - Sampler + host packing (`B` rows): **`+0.05 to +0.10 ms/lane`**.

| Batch `B` | `E[U(B)]` Distinct Routed Experts | Projected Step Time (`cand`, ms) `[low – high]` | Per-User (`tok/s`) `[high – low]` | Aggregate (`tok/s`) `[high – low]` | Scaling vs `B=1` |
|---:|---:|---:|---:|---:|---:|
| `1` *(measured plain)* | `10.0` | **`18.95`** | `52.8` | `52.8` | `1.00×` |
| `2` *(projected)* | `19.8` (`+9.8`) | `20.7 – 21.5` | `48.2 – 46.5` | **`96 – 93`** | `1.76–1.83×` |
| `4` *(projected)* | `38.8` (`+28.8`) | `24.2 – 26.5` | `41.3 – 37.7` | **`165 – 151`** | `2.86–3.13×` |
| `8` *(projected)* | `74.7` (`+64.7`) | `30.9 – 36.1` | `32.4 – 27.7` | **`259 – 222`** | `4.20–4.90×` |

*(All `B >= 2` rows are **[projected]** from measured `B=1` / `M=4` coefficients; actual numbers will be measured on cards after M3a bring-up.)*

---

## 6. Admission Control, Shared-Pool Limits, `emx` Discovery & Fairness

- **Admission & backpressure:** Requests enter a bounded waiting queue (`max_queue_depth = 64`, configurable). If the waiting queue is full OR a single request's prompt exceeds `max_model_len`, return HTTP **`429 Too Many Requests`** with `Retry-After` header (or `400` if `prompt_tokens > max_model_len`). A queued request is admitted to an active slot only when `free_slots >= 1` AND `kv_blocks_free >= ceil((prompt_tokens + min_decode_reserve) / 64)` (`min_decode_reserve = 256` tokens).
- **Per-request max context under shared pool:** `max_model_len = 33,024` (`516` blocks) remains available to any single request; if `kv_blocks_free` runs low mid-decode, new admissions pause first, and if still exhausted, the lowest-priority / newest un-checkpointed request is cleanly paused (or returns `finish_reason="length"` if single-request pool limit hit) without ever corrupting another tenant's blocks.
- **`emx` discovery:** `/props` reports `total_slots: 8` (matching `deploy/emx/ttmx.yaml` `slots: 8`), `/v1/models` reports `max_model_len: 33024`, and `/admin/status` reports live `active_slots`, `free_slots`, `kv_blocks_free`, `kv_blocks_total`, `queued_requests`.
- **Tenant fairness:** Deficit round-robin (DRR) across `X-EMX-Tenant` in the admission queue and prefill chunk scheduler so one tenant submitting 8 long prompts cannot starve another tenant's interactive requests; per-tenant active-slot soft cap (`max_slots_per_tenant`, default `4` when other tenants are waiting).

---

## 7. Mandatory M3 Acceptance Gates (All Must Pass)

1. **Strict Bit-Identity & Row-Invariance Gate (`max_abs == 0.0`):**
   - Full-vocab `max_abs(logits_batched - logits_solo) == 0.0` for: (a) same sequence in lane `0` vs lane `B-1`; (b) with different neighbours; (c) with padded lanes; (d) `B ∈ {2, 4, 8}` vs solo `B=1`; (e) after a neighbour finishes mid-stream.
   - Unit-level row-invariance byte-equality test (`max_abs == 0.0`) for EVERY kernel widened to `B=8` (`WideRMSNorm`, `FusedRouter`, `BatchedExperts`, `ShardArgmax`, `ShardMinPFilter`, `GDPSuper`, paged DSA).
2. **Single-Stream Non-Regression Gate (every M3 commit):**
   - `B=1` plain, verify `M=2/M=4`, and adaptive MTP logits bit-identical (`0.0`) and speeds within `2%` of pre-M3 baseline.
   - **8,192-token GDP drift gate** re-passed on the batched `GDPSuper` mode (`0` NaN/Inf, flat `S_norm`).
   - **Sampled `B`-invariance:** same `(seed, position)` produces **100% identical sampled tokens** solo vs any lane `0..B-1` across `B ∈ {1, 2, 4, 8}`.
3. **No-Timing-Dependence Gate (`ttmx check-model`):**
   - Replay the **same 8 requests under 5 different arrival schedules** (simultaneous, staggered, reverse order, interleaved with aborts, mixed with prefix cache hits) and assert **100% identical output tokens** per request across all 5 schedules.
4. **Concurrent Prefill ITL Gate:**
   - With `B=4` decoding streams active, submit a `32K` prompt; assert **p99 ITL <= 600 ms**, `0` `allocator.cpp:110` warnings, `0` leaked blocks.
5. **Device Block Ownership & Zeroing Readback Gate:**
   - Write non-zero sentinel for tenant A, free/abort, read back freed device pages from DRAM on all 4 chips -> **`max_abs == 0.0`** before reuse by tenant B.
6. **Staged Protocol for Batched `NemoChonkGDPSuper`:**
   - S1 (1 chip, 1 layer, tiny dims, `B=2`, 30s deadline) -> S2 (1 chip, real dims, `B=2,4,8`) -> S3 (4 chips, 1 layer, `B=2,4,8`, dispatch ping) -> S4 (full 40-block model, `TT_METAL_TRACE_ALLOC_TRACKING=1`, `0` alloc warnings).
7. **Live `emx` Concurrency Gate:**
   - 8 concurrent HTTP streaming clients through `emx` (`slots: 8`), mixed lengths + mid-stream aborts + cross-tenant prefix reuse -> `0` errors, `0` leaked blocks, clean SIGTERM stop (`pids_empty=True`).

**STOP GATE:** Committed amended note for reviewer sign-off; no M3 kernels will run on cards until Q4 + pin switch are complete and M3a kernel work is released.
