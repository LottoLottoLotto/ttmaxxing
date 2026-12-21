# Q5 / M3 Design Note: Batched Decode (`B ∈ {2, 4, 8}`) on TP=4 (`4× Blackhole`)

**Date:** 2026-12-21 | **Status:** CPU-only design note — **STOP for reviewer sign-off before any M3 kernel runs on the cards.**
**Scope:** Concurrent multi-sequence decode for NemoChonk-Nano-95B-A7B on `4× Blackhole` (`1×4` TP=4 Ring, `31.0 GiB/chip` allocatable) inside `ttmx`.

---

## 1. Per-Sequence State & Memory Budget (`B ∈ {1, 2, 4, 8}`)

Weights at release precision (`BFP8` routed experts + `BF16` non-experts) occupy **`~24.3 GiB/chip`**, leaving **`~6.7 GiB/chip`** of DRAM headroom for KV caches, recurrent GDP/conv states, trace buffers, and scratchpad (and **`~7.5 GiB/chip`** under Q4(h) `BFP8` non-experts).

Per active sequence slot (`max_seq_len = 33,024`, `block_size = 64` -> `516` blocks/seq):

| State Component | Shape per Chip (TP=4) | Dtype | Bytes per Slot | `B=2` | `B=4` | `B=8` |
|---|---|---|---:|---:|---:|---:|
| **GDP Recurrent State `S`** (32 layers) | `32 × [1, 6, 128, 64]` | FP32 | `6.00 MiB` | `12.0 MiB` | `24.0 MiB` | `48.0 MiB` |
| **GDP Conv1d State** (32 layers, 3-tap) | `32 × [1, 1, 96, 4224]` | FP32 | `49.50 MiB` | `99.0 MiB` | `198.0 MiB` | `396.0 MiB` |
| **DSA Paged K+V Cache** (8 layers, `H_kv=1, D=256`) | `8 × 2 × [blocks, 1, 64, 256]` | BF16 | `258.0 MiB` (at 33K) | `516 MiB` | `1,032 MiB` | `2,064 MiB` |
| **DSA Indexer Key Cache** (8 layers, `D_idx=64`) | `8 × [blocks, 1, 64, 64]` | BF16 | `32.25 MiB` (at 33K) | `64.5 MiB` | `129.0 MiB` | `258.0 MiB` |
| **MTP Head KV Cache** (1 layer, `H_kv=1, D=256`) | `2 × [blocks, 1, 64, 256]` | BF16 | `32.25 MiB` (at 33K) | `64.5 MiB` | `129.0 MiB` | `258.0 MiB` |
| **Total per-slot state (at full 33K)** | — | — | **`378.0 MiB`** | **`0.74 GiB`** | **`1.48 GiB`** | **`2.95 GiB`** |

**Memory verdict:** Even with **all 8 slots filled to 33K simultaneously** (`2.95 GiB/chip` total state), `24.3 + 2.95 = 27.25 GiB/chip` fits comfortably inside `31.0 GiB/chip` with `~3.75 GiB/chip` left for trace region (`128 MiB`) + prefill chunk buffers (`~1.5 GiB` at `C=4096`) + shared paged KV pool! With a **shared paged KV block pool** (`KVBlockPool`), physical blocks are allocated on demand per sequence rather than statically per slot, so `B=8` with typical `4K–8K` active contexts uses `< 1.2 GiB/chip`.

---

## 2. Kernel-by-Kernel Batch-Dimension Audit (`B ∈ {2, 4, 8}`)

Good news: because our decode verify path (`M ∈ {2, 4}`) ALREADY executes multi-row steps (`rows=M`) through every dense, norm, router, and MoE kernel, **most kernels already support `rows = B` with zero or minimal changes!**

| Layer / Kernel | Current Multi-Row Support (`M ∈ {1,2,4}`) | What Needs a Batch Dimension `B ∈ {2, 4, 8}` | Risk |
|---|---|---|---|
| **Embedding & `lm_head` matmuls** | Stock `ttnn.embedding` / `ttnn.linear` on `[1, 1, B, D]` (padded to `[1, 1, 32, D]`) | **None** — already handles `B <= 32` in the exact same single tile-row! | Zero |
| **`NemoChonkWideRMSNorm` (`d2_wide.py`)** | Supports `M ∈ {1, 2, 4}` (each row has its own 3 streams `[1, 1, 32, 3072]` or packed `M` rows in tile-row 0) | **Minor:** extend `M` parameter from `{1,2,4}` to `{1,2,4,8}` (all 8 rows still fit inside a SINGLE 32-row tile — `M <= 8` costs ZERO extra tiles!). | Low |
| **`NemoChonkFusedRouter` & `NemoChonkTopKRouting` (`k1_moe.py`)** | Supports `rows ∈ {1, 2, 4}` | **Minor:** extend `rows ∈ {1, 2, 4, 8}` (`metadata_width = ((8*8+1+31)//32)*32 = 96`, still 1 tile-row of metadata). | Low |
| **`NemoChonkBatchedExperts` (`k1_moe.py`)** | **ALREADY supports `rows ∈ {1, 2, 4, 8, 16}`** (`k1_moe.py:489`, `tile_rows = min(rows, 8)`)! | **None** — kernel already computes expert union across all `B` rows and streams each active expert weight ONCE across all `B` rows! | Zero |
| **`NemoChonkClampedRelu2` (`d3_ops.py`)** | Operates on `[1, 1, 32, N]` tiles (rows `0..B-1` in tile 0) | **None** — `B <= 32` is already a single tile! | Zero |
| **`NemoChonkShardArgmax` & `NemoChonkShardMinPFilter` (`d3_ops.py`)** | Currently `1 <= rows <= 4` (`d3_ops.py:192`) | **Minor:** widen `rows <= 8` (`out_u32` `[1, 1, 8, 256]`, still `8 KB` L1). | Low |
| **`NemoChonkGDPSuper` (`k2_gdp.py`) — KEY KERNEL CHANGE** | Currently runs `steps=M` **sequentially on 1 slot's `(S, conv_st)`** (for MTP verify of 1 sequence) | **NEW batched mode (`batch_size=B, steps=1`):** Instead of 1 state iterated `M` times, pass an **indexed state pool** `S_pool [max_slots, nh, dk, dv]` + `conv_pool [max_slots, 3*32, 4224]` + `slot_ids [B]` RT/device-tensor! Each batch element `b in 0..B-1` reads/updates `S_pool[slot_ids[b]]` and `conv_pool[slot_ids[b]]` **independently** (no sequential dependency across `b` -> can parallelize across `B × 12` cores, e.g., `B=8 -> 96` of 110 Tensix cores in 1 launch!!). | **Medium** (new kernel mode -> full staged protocol!) |
| **DSA Attention (`dsa.py`)** | Currently `paged_update_cache` + `paged_scaled_dot_product_attention_decode` for `B=1` (1 sequence) | **Stock `ttnn` batched paged decode!** `paged_update_cache` and `paged_scaled_dot_product_attention_decode` natively accept `batch = B`, `cur_pos_tensor [B]`, `page_table [B, max_blocks]` (and on `cand` `v0.86.0` the split-K bug is fixed!). Indexer `q_idx @ k_idx^T` runs per-slot or batched `[B, 1, 1, D_idx]` against paged `idx_k_cache`. | Low–Med |
| **MTP Speculation under `B > 1`** | Single-slot `B=1` adaptive `K ∈ {1, 3}` | **Phase M3a:** Plain batched decode for `B ∈ {2, 4, 8}` (no MTP when `B > 1`; keep adaptive MTP for `B = 1` so single-stream latency is untouched!). **Phase M3b (optional):** `B=2 × M=2` (`4` total rows) if needed. | Low |

---

## 3. Trace-Bucket Ladder & Zero-Allocation Guarantee

Following the `qwen38_27b_qb2` pattern (`P1_TT_METAL_PIN_EVAL.md §1`), capture a fixed trace ladder at startup (before serving):
- **`B = 1` (solo):** Existing `M=1` plain + `verify M=2, M=4` + `MTP` + `rollback` traces (100% unchanged; zero regression for single-stream latency!).
- **`B ∈ {2, 4, 8}` (batched plain decode):** One pre-captured trace per bucket (`trace_b2`, `trace_b4`, `trace_b8`), with pre-allocated pinned I/O buffers (`tok_ids [B]`, `slot_ids [B]`, `cur_pos [B]`, `page_table [B, max_blocks]`, `streams_b [3 × [1,1,32,3072]]`, `minp_out [B, 256]`).
- **Padding rule:** Active batch size `b_act` selects the smallest bucket `B_cap >= b_act` (`1 -> 1`, `2 -> 2`, `3..4 -> 4`, `5..8 -> 8`). Padded lanes point to **sentinel slot 0** (read-only zeroed state/block, never written to any tenant's KV block; verified by `KVBlockPool.assert_can_write`).
- **Trace region:** `128 MiB` -> `192 MiB` (still `< 0.6%` of DRAM), audited with `TraceAllocationAuditor` (`max_dram_delta = 0, max_l1_delta = 0`) and `TT_METAL_TRACE_ALLOC_TRACKING=1` on `cand`.

---

## 4. Scheduler Integration (`ttmx/core/scheduler.py`)

`HybridScheduler.plan_step(...) -> StepPlan` is ALREADY a pure function returning frozen `StepPlan`! M3 extends it cleanly without changing the contract:
1. **Decode-first priority:** Whenever `len(decoding_slots) >= 1`, pack up to `max_batch = 8` decoding requests into a single `StepCmd(mode="batched_decode", slot_ids=..., token_ids=..., logical_pos=..., block_tables=..., sampling=...)` when `len >= 2` (or existing `mode="mtp_verify"` when `len == 1` and `spec_k != 0`).
2. **Interleaved chunked prefill:** Waiting prefill requests run in bounded chunks (`C <= 2048`) between decode steps (round-robin fairness, configurable `max_prefill_chunk_during_decode`) so decode ITL stays bounded while new prompts join the active batch.
3. **Preemption / abort:** Aborted requests immediately release their slot + KV blocks via `KVBlockPool.free_request(req_id)` (zeroing released physical blocks before reuse — see §5).

---

## 5. Correctness, Isolation & Security Gates (Required Before M3 Acceptance)

1. **Bit-Identity Gate (`slot in batch == solo`, core invariance rule):**
   - Run 4 diverse prompts solo (`B=1`, `spec_k=0`) to record reference tokens & logits.
   - Run the same 4 prompts concurrently in `B=2`, `B=4`, and `B=8` (with 4 dummy/padded slots and staggered arrival/lengths).
   - **Pass criterion:** **100% bit-identical tokens** (greedy AND position-keyed sampled `seed=42, temp=1.0, min_p=0.005`) for every prompt across `B ∈ {1, 2, 4, 8}`, and `max_abs(logits_batched - logits_solo) == 0.0` (or documented FP32 tolerance if matmul reduction order differs, with 100% token equality).
2. **Device-Level Block Ownership & Zeroing Readback Gate:**
   - Allocate blocks for tenant A, write known non-zero sentinel pattern into device KV/indexer/GDP buffers, free/abort tenant A, verify `KVBlockPool` refuses any cross-tenant write (`assert_can_write`), and **read back the freed device pages from DRAM on all 4 chips** to prove zero stale tenant A bytes survive before reallocation to tenant B.
3. **Staged Protocol for Batched `NemoChonkGDPSuper` (`batch_size=B`):**
   - Stage 1: 1 chip, 1 layer, tiny dims (`B=2`, 30s deadline) vs sequential `B=1` (`max_abs == 0.0`).
   - Stage 2: 1 chip, real dims (`B=2, 4, 8`) vs sequential `B=1` (`max_abs == 0.0`).
   - Stage 3: 4 chips, 1 layer (`B=2, 4, 8`), zero alloc warnings, dispatch ping after.
   - Stage 4: Full 40-block model, `TT_METAL_TRACE_ALLOC_TRACKING=1`, `0` `allocator.cpp:110` warnings.
4. **Live `emx` Concurrency Gate:**
   - 8 concurrent HTTP streaming clients through `emx` (`ttmx.yaml` with `slots: 8`), mixed lengths + mid-stream aborts + cross-tenant prefix reuse -> 0 errors, 0 leaked blocks, clean SIGTERM stop.

---

## 6. Projected Aggregate Throughput (`B ∈ {1, 2, 4, 8}`) from Measured Verify-Row Costs

All projections below are **[projected]** from our measured idle-CPU 4-chip step times (`raw/p1_step3_full_cand.json` on `cand` `v0.86.0` and `raw/p1_step3_full_pinned.json` on `pinned` `8c48a109`):
- Measured `B=1` (`M=1`) plain step: **`18.94 ms`** (`cand`) / `20.00 ms` (`pinned`).
- Measured `M=4` verify step (4 rows through all dense/norm/router/MoE + sequential 4-step GDP): **`28.56 ms`** (`cand`) / `29.64 ms` (`pinned`).
  - Marginal cost of 3 extra rows in `M=4` = `9.62 ms`, of which **`~6.0 ms`** is sequential `4×` GDP recurrence (`32 × 3 × ~62 µs`) and **`~3.6 ms`** is extra routed experts (union of 4 rows activates ~28–31 distinct experts/layer vs 8 for 1 row -> ~`+1.2 ms/row`).
- In **parallel batched GDP** (`B` slots across `B × 12` cores in 1 launch), GDP stays **`~2.1 ms` flat** for `B=2, 4, 8` instead of growing `B×`!
- Expert union growth across `B` independent sequences (`E=512, K=8`): expected distinct experts `E[U(B)] = 512 * (1 - (504/512)^B)` = `8.0` (`B=1`), `15.9` (`B=2`), `31.3` (`B=4`), `60.6` (`B=8`). At `~0.10 ms` per extra expert across 28 layers (`28 × 3.5 µs` streamed BFP8):

| Batch `B` | Est. Distinct Experts / Layer | Projected Step Time (`cand`, ms) | Projected Per-User (`tok/s`) | Projected Aggregate (`tok/s`) | Scaling vs `B=1` |
|---:|---:|---:|---:|---:|---:|
| `1` (measured plain) | `8.0` | `18.94` *(measured)* | `52.8` | `52.8` | `1.00×` |
| `1` (measured MTP-K3) | `~18` | `~13.3/tok` *(measured)* | `~75` | `~75` | `1.42×` |
| `2` *(projected)* | `15.9` | `~20.2` | `~49.5` | **`~99`** | `1.88×` |
| `4` *(projected)* | `31.3` | `~22.8` | `~43.9` | **`~175`** | `3.32×` |
| `8` *(projected)* | `60.6` | `~28.0` | `~35.7` | **`~286`** | `5.41×` |

*(With Q2 BF16-wire `all_reduce` / `all_reduce_async` saving `~2.5–3.5 ms/step`, `B=8` projects to **`~320–335 tok/s` aggregate** at release precision, and `~360+ tok/s` with Q4(h) BFP8 non-experts.)*

**STOP GATE:** Awaiting reviewer approval on this design note before writing or running any M3 batched kernel on the cards.
