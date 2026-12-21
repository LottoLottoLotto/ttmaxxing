# Step B Design Note — Real Device Page Tables, 262K Shared Pool, and Safe Multi-Snapshot Prefix Cache

**Date:** 2026-12-21 (Rev 2 — addresses reviewer findings B1–B7) | **Status:** Design for review (joins 0(c) 262K multi-slot + safe multi-snapshot LRU).

---

## 1. Why Enlarging `SnapshotStore` Alone Was Unsafe
As confirmed in `handoff/TTMX_SHARED_CHANGES_REPLY.md`:
1. `NemoChonkAdapter.prefill_chunk` and `decode_step` ignored `block_table` / `StepCmd.block_tables`; `batched_runner.py` built fixed per-slot page tables (`dsa_pt_rows[s] = arange(s * bps, (s+1) * bps)`), and `adapter.py:147` capped `slot_ctx = min(max_seq_len, 33024)` for `max_slots > 1`.
2. `spec_runner.snapshot_gdp_on_device()` wrote all 32 GDP `(S, conv_packed)` states into a single shared device buffer (`_snap_S`, `_snap_cp`) overwritten on every new snapshot — and omitted `conv_tail3_rm` (B1).
3. Without real device page tables, per-snapshot host state objects (including `conv_tail3_rm` and MTP/indexer state), and eviction-time block zeroing, removing `self._snaps.clear()` would return cache hits on overwritten KV pages and corrupted recurrent state.

---

## 2. Measured Device Memory Budget & Shared Pool Sizing (B4, B7)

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
  - `dsa_idx_k_pool`: `8 layers × 64 × 2 B (BF16) = 1,024 B/token` (B5: stored in the **same** shared block-table pool as K/V!)
  - **Total = `9,216 B/token/chip` = `576 KiB / 64-token block / chip`.**
- **Shared pool capacity (BFP8+GPTQ default):**
  - `4.798 GiB / 576 KiB = 8,728` allocatable blocks (`558,646` tokens) + block `0` reserved sentinel = **`8,729` physical blocks** (`~4.80 GiB/chip`).
  - **Concurrency at 262K:** a single `250K`-token request consumes `3,907` blocks (`~2.15 GiB/chip`), leaving **`4,821` blocks (`308,544` tokens)** for 7 concurrent requests on the same 8-slot server!
  - *(Release precision: `27.33 GiB` weights leaves `3.07 GiB/chip` -> `5,588` allocatable blocks = `357,632` tokens, still fitting one `250K` request + `107K` concurrent tokens.)*
- **Admission & Eviction Policy (B7):**
  - `KVBlockPool` is sized directly from `adapter.plan_memory(device_group, max_seqs, max_ctx)`.
  - **Active prefix-cache capacity is bounded by on-card KV blocks (`8,728` blocks = `558K` tokens)**, NOT the `16 GiB` host RAM budget! Host RAM (`16 GiB`, `~68` snapshots) only holds the recurrent state payloads corresponding to resident read-only KV blocks; evicting a snapshot in `SnapshotStore` unpins its read-only KV blocks immediately, and if a new request needs blocks while idle read-only cached blocks exist, `KVBlockPool` evicts the LRU idle snapshot(s) to reclaim their blocks before admitting the request.
  - **Short-pool admission:** if total free + evictable blocks are still below `need_blocks` for a waiting request, the scheduler keeps the request in the DRR waiting queue (up to `--queue-timeout-s`, default `60 s`, then returns HTTP `429 Too Many Requests` / `Retry-After`) instead of failing immediately with 500 or starving active requests.
  - Remove the `slot_ctx = min(self.max_seq_len, 33024)` cap in `adapter.py:147`. `emx` `/v1/models` and `/props` report `max_model_len = 262,144` and `total_slots = 8` honestly.

---

## 3. Real Device Page Tables & Fragmented-Block Prefill (B3, B6)

1. **`decode_step` (`step_batched` & `spec_runner`):**
   - Write each active lane's `StepCmd.block_tables[i]` (zero-padded with sentinel `0` to `max_blocks`) into `vb["pt_B"]` and `vb["pt_rows"][b]`. Every `paged_update_cache` and `nemochonk_sparse_kv_gather` kernel already indexes through `page_table`.
2. **`prefill_chunk` Write & Read Without a 2 GB Contiguous Temp (B6):**
   - **Writes (K, V, `idx_k`):** iterate over logical 64-token blocks `b_i` in `[pos0 // 64 .. (pos1 - 1) // 64]`, coalesce contiguous physical runs `[p_start .. p_end]`, and write each run directly into physical blocks `p_start * 64` via `copy_tiles_to_paged_kv` (0 extra launches for contiguous blocks).
   - **Reads during `_dsa_chunk_prefill` (B6):** do **NOT** allocate a 2 GB temp buffer to gather a fragmented 250K KV cache! Instead:
     - When `block_table[:n_blocks]` is contiguous (common case), keep the existing zero-copy `ttnn.slice`.
     - When `block_table[:n_blocks]` is fragmented, process DSA attention in **page-table-indexed KV tiles / bounded chunked block gathers** (`<= 128 MiB` fixed scratch, `<= 16,384` tokens per KV tile with online softmax log-sum-exp merge, matching FlashAttention / paged prefill) — **never** allocating `O(context_len)` temporary DRAM!
3. **Zeroing on Eviction/Reallocation, NOT on Slot Release (B3):**
   - `zero_slot(slot)` clears ONLY the slot's private recurrent `(S, conv_packed, conv_tail3_rm)` state and per-slot metadata; it **NEVER** wipes KV blocks that are pinned read-only (`ref_count > 0` or cached in `SnapshotStore`).
   - Physical KV blocks (`dsa_k_pool`, `dsa_v_pool`, `dsa_idx_k_pool`) are zeroed strictly **on reallocation** (`adapter.prepare_blocks(new_block_ids)`) right before being handed to a new request/tenant (proven by device readback). `prepare_blocks` runs outside live traces (never allocates under trace).
4. **Interface Hygiene:**
   - Do **not** alter `ttmx/core/interfaces.py` signatures without reviewer sign-off; add `prepare_blocks` and `device_block_tables: bool` only after approval, and fold `use_solo_spec`, `finalize_to_decode`, `block_yield_cb` cleanly into `TTModelAdapter.prefill_chunk`.

---

## 4. Per-Snapshot Host-RAM State Objects (B1, B2, B5)

1. **Exact Per-Snapshot State Size & Transfer Latency (B1, B2):**
   - Every snapshot captures the COMPLETE recurrent state for all 32 GDP layers across all 4 chips:
     - Measured D2 GDP+conv state per slot is **`60.03 MiB/chip` (`240.12 MiB` across all 4 chips)** — comprising `S` (FP32 recurrent state), `conv_packed`, and **`conv_tail3_rm` (B1)**.
     - `conv_tail3_rm` (B1): MUST be captured into `StateSnapshot.payload` and restored on hit! Omitting `conv_tail3_rm` was a latent M2 prefix-reuse defect whenever the causal depthwise conv tapped the last 3 tokens across the snapshot boundary.
   - **Measured transfer cost (B2):** at `~1.9 GB/s` unpinned PCIe D2H/H2D (measured in D5), transferring `240.12 MiB` takes **`~126 ms` per capture or restore** (not `4 ms`!).
     - Mitigations: (a) capture asynchronously / only at `align=2048` boundaries (never on `< 2048`-token prompts, where `126 ms` would hurt TTFT); (b) reuse pinned host buffers (`~6–8 GB/s` -> `~35 ms`) as a follow-up if capture/restore shows up in multi-turn latency.
   - **Host RAM capacity (B2):** `16 GiB` default `--prefix-cache-gb` holds **`~68` snapshots** (`16,384 MiB / 240.12 MiB`).
2. **MTP KV Cache & Indexer Keys Across Slot Switches (B5):**
   - **`dsa_idx_k_pool`:** lives in the exact same `8,729`-block shared paged pool as `dsa_k_pool` / `dsa_v_pool`, indexed by the exact same `block_table` — zero extra host copy or slot-switch drift!
   - **MTP KV cache (`33,024` tokens, `32.25 MiB/chip` = `129 MiB` across 4 chips, used only on solo slot 0):**
     - On a snapshot hit that restores onto slot 0 for solo-spec decoding, MTP KV must match the restored prefix (`0..snap_len-1`).
     - **Design choice:** when `snap_len <= 33,024` and MTP is enabled, store the compact `[snap_len, 1, 256]` BF16 MTP K/V slice (`<= 16 MiB` total at `snap_len = 8K`, `<= 64 MiB` at `32K`) in `StateSnapshot.payload` alongside GDP state and restore it into slot 0's MTP KV cache on hit (for `snap_len > 33,024`, MTP is already disabled / draft-free, so 0 bytes needed). This guarantees 100% bit-exact MTP draft logits after any cross-slot snapshot restore!
3. **Full-Block Read-Only Pinning & Abort Safety:**
   - Before `SnapshotStore.put(...)`, call `self._kv_pool.mark_blocks_readonly(all_blocks[: snap.length // bs], req_id)` — full blocks only (never the partial last block).
   - A failed or aborted prefill before `put()` only ever writes to its own newly allocated mutable suffix blocks and its own slot's live GDP state; all cached snapshots and their pinned read-only blocks remain untouched.

---

## 5. Verification Gates (Required Before Closing Step B)
1. **Relabel old `m3a` case:** rename `fragmented_blocks` in `run_m3a_hardened_gate.py` to `fragmented_blocks_host_pool_only` and add a new **device-level** `fragmented_blocks_device_page_table` test (interleaved non-contiguous physical blocks in `pt_B` -> `0.0` bit-exact vs solo contiguous).
2. **`conv_tail3_rm` + MTP KV cross-slot restore gate:** capture snapshot on slot 0 at `L=2048`, run a completely different prompt on slot 0 (overwriting `S`, `conv_packed`, `conv_tail3_rm`, and MTP KV), then restore snapshot on slot 1 (batched) AND back on slot 0 (solo-spec K=3) -> require **64/64 tokens `0.0` bit-exact** vs fresh prefill!
3. **Eviction-time zeroing & read-only preservation gate:** Conversation A (tenant 1) -> Conversation B (tenant 2) -> Conversation A again: verify cache hit (`cached_tokens > 0`), 64/64 exact, direct device KV readback proving A's read-only blocks are bit-identical before/after B, AND after evicting A, reallocating A's blocks zeroes them on device (readback == `0.0`).
4. **Abort-safety gate:** cache Conversation A, abort Conversation C mid-prefill before `put()`, re-query Conversation A -> cache hit and 64/64 exact.
5. **0(c) 262K multi-slot gate:** `emx` gateway with `--parallel 8` reports `max_model_len = 262,144`, serves `8×256` exact (`~256 tok/s` steady) AND serves a `250K` single-stream needle + concurrent decoders on the same 8-slot server!
6. **Mutation check** on every new gate (remove fix -> gate fails -> restore -> gate passes).
