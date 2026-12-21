# Step B Design Note — Real Device Page Tables, 262K Shared Pool, and Safe Multi-Snapshot Prefix Cache

**Date:** 2026-12-21 (Rev 3 — incorporates reviewer's 4 implementation conditions) | **Status:** Approved to implement on branch `step-b-page-tables` (4 gated commits: B-1 -> B-2 -> B-3 -> B-4).

---

## 1. Why Enlarging `SnapshotStore` Alone Was Unsafe
As confirmed in `handoff/TTMX_SHARED_CHANGES_REPLY.md`:
1. `NemoChonkAdapter.prefill_chunk` and `decode_step` ignored `block_table` / `StepCmd.block_tables`; `batched_runner.py` built fixed per-slot page tables (`dsa_pt_rows[s] = arange(s * bps, (s+1) * bps)`), and `adapter.py:147` capped `slot_ctx = min(max_seq_len, 33024)` for `max_slots > 1`.
2. `spec_runner.snapshot_gdp_on_device()` wrote all 32 GDP `(S, conv_packed)` states into a single shared device buffer (`_snap_S`, `_snap_cp`) overwritten on every new snapshot — and omitted `conv_tail3_rm` (B1).
3. Without real device page tables, per-snapshot host state objects (including `conv_tail3_rm` and MTP/indexer state), and eviction-time block zeroing, removing `self._snaps.clear()` would return cache hits on overwritten KV pages and corrupted recurrent state.

---

## 2. Measured Device Memory Budget, Shared Pool Sizing & Startup Check (B4, B7, Cond. 4)

From D2 measured allocations (`raw/d2_memory_budget.json`, `31.742 GiB/chip` allocatable after `128 MiB` trace region):

| Component (per chip, BFP8+GPTQ default, 8 slots) | Measured Size |
|---|---|
| Weights + MTP + LM head | `25.603 GiB` |
| 8-slot GDP + conv state (`8 × 60.03 MiB/chip`) | `0.469 GiB` |
| Prefill scratch (`C=4096`) | `0.328 GiB` |
| MTP KV cache (`33,024` tokens, BF16, 1 layer) | `0.032 GiB` |
| Safety margin (program scratch / alignment) | `0.512 GiB` |
| **Free per chip for shared DSA KV + `idx_k` pool** | **`4.798 GiB`** |

- **Per-token DSA pool footprint (per chip, replicated across 4 chips):**
  - `dsa_k_pool`: `8 layers × 256 × 2 B (BF16) = 4,096 B/token`
  - `dsa_v_pool`: `8 layers × 256 × 2 B (BF16) = 4,096 B/token`
  - `dsa_idx_k_pool`: `8 layers × 64 × 2 B (BF16) = 1,024 B/token` (stored in the **same** shared block-table pool as K/V!)
  - **Total = `9,216 B/token/chip` = `576 KiB / 64-token block / chip`.**
- **Shared pool capacity (BFP8+GPTQ default):**
  - `4.798 GiB / 576 KiB = 8,728` allocatable blocks (`558,646` tokens) + block `0` reserved sentinel = **`8,729` physical blocks** (`~4.80 GiB/chip`).
  - **Concurrency at 262K:** a single `250K`-token request consumes `3,907` blocks (`~2.15 GiB/chip`), leaving **`4,821` blocks (`308,544` tokens)** for 7 concurrent requests on the same 8-slot server!
  - *(Release precision: `27.33 GiB` weights leaves `3.07 GiB/chip` -> `5,588` allocatable blocks = `357,632` tokens, still fitting one `250K` request + `107K` concurrent tokens.)*
- **Startup Pool-Size Verification (Condition 4):**
  - At startup, after allocating the shared KV pool (`num_blocks` from `adapter.plan_memory`), trace buffers, and prefill scratch, verify the actual measured DRAM allocation (`ttnn.device` memory report / `allocator` headroom) leaves `>= safety_margin` (`512 MiB/chip`) free and zero OOM; if the requested `num_blocks` or `max_ctx` exceeds measured device capacity, **refuse to start cleanly** with a clear error rather than OOMing mid-serve.
- **Admission & Eviction Policy (B7):**
  - **Active prefix-cache capacity is bounded by on-card KV blocks (`8,728` blocks = `558K` tokens)**, NOT the `16 GiB` host RAM budget. Evicting a snapshot in `SnapshotStore` unpins its read-only KV blocks immediately; if a new request needs blocks while idle read-only cached blocks exist, `KVBlockPool` evicts LRU idle snapshots to reclaim blocks before admitting.
  - **Short-pool admission:** if total free + evictable blocks are still below `need_blocks`, the request waits in the DRR waiting queue up to `--queue-timeout-s` (default `60 s`), then returns HTTP `429 Too Many Requests` (`Retry-After`) instead of 500 or starving active requests.
  - Remove the `slot_ctx = min(self.max_seq_len, 33024)` cap in `adapter.py:147`. `emx` `/v1/models` and `/props` report `max_model_len = 262,144` and `total_slots = 8`.

---

## 3. Real Device Page Tables, Exact Fragmented Prefill & Allocation-Free Zeroing (B3, B6, Cond. 1 & 2)

1. **`decode_step` (`step_batched` & `spec_runner`):**
   - Write each active lane's `StepCmd.block_tables[i]` (zero-padded with sentinel `0` to `max_blocks`) into `vb["pt_B"]` and `vb["pt_rows"][b]`. Every `paged_update_cache` and `nemochonk_sparse_kv_gather` kernel already indexes through `page_table`.
2. **Exact-Arithmetic Fragmented Prefill — Zero Arithmetic Change (`0.0` Bit-Exact) (Condition 1):**
   - **Contiguous-run preference:** `KVBlockPool.alloc_blocks` prefers allocating a contiguous run of physical blocks when available (using a sorted free-list / first-fit run search), falling back to non-contiguous blocks only when fragmented.
   - **Writes (K, V, `idx_k`):** iterate over logical 64-token blocks `b_i` in `[pos0 // 64 .. (pos1 - 1) // 64]`, coalesce contiguous physical runs `[p_start .. p_end]`, and write each run directly into physical blocks `p_start * 64` via `copy_tiles_to_paged_kv` (0 extra launches for contiguous runs).
   - **Reads during `_dsa_chunk_prefill` (NO online softmax LSE merge!):**
     - Do **NOT** change the attention arithmetic (no online softmax log-sum-exp merge).
     - When `block_table[:n_blocks]` is contiguous (common case), keep the existing zero-copy `ttnn.slice`.
     - When `block_table[:n_blocks]` is fragmented:
       - For `cur_len <= 2,048` (`<= 32` blocks, `<= 1 MiB` per K/V tensor): gather those `<= 32` blocks in logical order via coalesced `ttnn.slice` / `concat` into a `<= 1 MiB` contiguous slice and run the **exact same** attention op.
       - For `cur_len > 2,048`: DSA sparse attention already attends **only the top-2,048 positions**! Score `idx_k` through the page table (block-wise coalesced slices, `<= 4 MiB` scratch), select the exact top-2,048 logical positions, and gather **only those 2,048 K/V rows** (`1 MiB`!) via `page_table` into the exact same `[1, 1, 2048, 256]` tensor fed to the exact same attention op -> **zero 2 GB temp buffer AND 100% identical arithmetic (`0.0` bit-exact) to the contiguous path!**
3. **Allocation-Free `prepare_blocks` Safe Under Live Traces (Condition 2 & B3):**
   - `zero_slot(slot)` clears ONLY the slot's private recurrent `(S, conv_packed, conv_tail3_rm)` state; it **NEVER** wipes KV blocks that are pinned read-only (`ref_count > 0` or cached in `SnapshotStore`).
   - Physical KV blocks (`dsa_k_pool`, `dsa_v_pool`, `dsa_idx_k_pool`) are zeroed strictly **on reallocation** via `adapter.prepare_blocks(new_block_ids)` right before handing blocks to a new request/tenant.
   - **Allocation-free under live traces:** `prepare_blocks` uses a **pre-allocated zero-tile source tensor** (`zero_kv_block_buf` = `64 × 256` BF16 = `32 KiB`, `zero_idx_block_buf` = `64 × 64` BF16 = `8 KiB`, allocated once at startup) and writes zeros in-place into each physical block via `copy_tiles_to_paged_kv` (no temporary tensor allocations, **tracker-verified `0` allocations under `TT_METAL_TRACE_ALLOC_TRACKING=1`**, safe while other lanes' decode traces are live!).
   - **Measured/estimated cost for `3,907` blocks (`250K` tokens):** `3,907 × 576 KiB = 2.15 GiB/chip`; at `~300 GB/s` DRAM write bandwidth, coalesced runs take **`~7.2 ms`** (`~15–25 ms` worst-case fully fragmented, amortized over `~110 s` 250K prefill = `< 0.03%`).
4. **Interface Hygiene:**
   - Do **not** alter `ttmx/core/interfaces.py` signatures without reviewer sign-off; `prepare_blocks` has a no-op default on `TTModelAdapter` and `device_block_tables: bool = False` on `ModelInfo`.

---

## 4. Per-Snapshot Host-RAM State Objects & Restore-Point Capture (B1, B2, B5, Cond. 3)

1. **Exact Per-Snapshot State Size & Transfer Latency (B1, B2):**
   - Measured D2 GDP+conv state per slot is **`60.03 MiB/chip` (`240.12 MiB` across all 4 chips)** — comprising `S` (FP32 recurrent state), `conv_packed`, and **`conv_tail3_rm` (B1)**.
   - At `~1.9 GB/s` unpinned PCIe D2H/H2D (measured in D5), transferring `240.12 MiB` takes **`~126 ms` per capture or restore**.
   - `16 GiB` default `--prefix-cache-gb` holds **`~68` snapshots** (`16,384 MiB / 240.12 MiB`).
2. **Capture ONLY at Restore Points — Never Every 2,048 Tokens (Condition 3):**
   - Capturing at every 2,048 boundary on a 250K prompt would cost `122 × 126 ms ≈ 15.4 s`.
   - Instead, wire `compute_restore_points(prompt_len, align=2048, prev_turn_len=...)` so prefill captures **only at the 2–3 meaningful restore points** (system prefix boundary, previous turn boundary, and near-tail aligned boundary): total capture cost is **`~0.25–0.38 s`** regardless of prompt length!
3. **MTP KV Cache & Indexer Keys Across Slot Switches (B5):**
   - `dsa_idx_k_pool` lives in the exact same `8,729`-block shared paged pool as `dsa_k_pool`/`dsa_v_pool`.
   - For solo slot 0 MTP (`snap_len <= 33,024`), store the compact `[snap_len, 1, 256]` BF16 MTP K/V slice (`<= 16 MiB` at `8K`, `<= 64 MiB` at `32K`) in `StateSnapshot.payload` and restore it on hit into slot 0's MTP KV cache (0 bytes for `snap_len > 33,024` where MTP is inactive).
4. **Full-Block Read-Only Pinning & Abort Safety:**
   - Call `self._kv_pool.mark_blocks_readonly(all_blocks[: snap.length // bs], req_id)` (full blocks only) before `SnapshotStore.put(...)`.
   - A failed or aborted prefill before `put()` only ever writes to its own mutable suffix blocks and slot GDP state; existing cached snapshots and their pinned read-only blocks remain untouched.

---

## 5. Phased Implementation Plan (One Gated Commit Each, Mutation Check + Review Before Merge)

1. **Commit B-1 — Device Page Tables + Allocation-Free `prepare_blocks` Zeroing + Fragmented Gate:**
   - Wire `StepCmd.block_tables` into `batched_runner.py` (`pt_B`, `pt_rows`) and `prefill.py` (coalesced block writes + exact-arithmetic fragmented reads).
   - Add contiguous-run preference in `KVBlockPool.alloc_blocks` + allocation-free `prepare_blocks` zeroing (tracker-verified under live traces; measure cost for 3,907 blocks).
   - Relabel old `m3a` `fragmented_blocks` -> `fragmented_blocks_host_pool_only` and add **device-level** `fragmented_blocks_device_page_table` gate (`0.0` bit-exact vs contiguous solo) + mutation check.
2. **Commit B-2 — 262K Multi-Slot & Startup Pool-Size Check:**
   - Size `KVBlockPool` from `adapter.plan_memory`; remove `33,024` multi-slot cap in `adapter.py:147`; add startup measured-memory verification (refuse to start if pool doesn't fit).
   - Gate: `0(c)` `emx` `--parallel 8` reports `max_model_len = 262,144`, serves `8×256` exact (`~256 tok/s` steady), lone-request parity at `262,144`, AND a `250K` single-stream needle + concurrent decoders on the same 8-slot server.
3. **Commit B-3 — Per-Snapshot Host-RAM Objects (`conv_tail3_rm` + MTP KV) + Byte-Budgeted LRU + Restore-Point Capture:**
   - Capture/restore `conv_tail3_rm` + MTP KV in per-snapshot host `StateSnapshot.payload`; wire `compute_restore_points`; replace `max_snapshots=1` with byte-budgeted LRU; eviction-time zeroing (`zero_slot` never wipes shared blocks).
   - Gate: cross-slot `conv_tail3_rm` + MTP KV restore `64/64` `0.0` exact, multi-tenant device KV readback before/after + eviction zeroing readback == `0.0`, abort-safety gate, mutation check.
4. **Commit B-4 — Batched Multi-Slot Prefix Reuse:**
   - Enable prefix snapshot lookup/restore/capture on the `_batched_worker_loop` path with full-block read-only pinning.
   - Gate: alternating multi-conversation / multi-tenant batched requests (`cached_tokens > 0`, `64/64` exact, zero cross-tenant leakage), mutation check.
