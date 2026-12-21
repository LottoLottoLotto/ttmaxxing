# Step B Design Note — Real Device Page Tables, 262K Shared Pool, and Safe Multi-Snapshot Prefix Cache

**Date:** 2026-12-21 | **Status:** Design for review (joins 0(c) 262K multi-slot + safe multi-snapshot LRU; supersedes enlarging `SnapshotStore` alone).

---

## 1. Why Enlarging `SnapshotStore` Alone Was Unsafe
As confirmed in `handoff/TTMX_SHARED_CHANGES_REPLY.md`:
1. `NemoChonkAdapter.prefill_chunk` and `decode_step` ignored `block_table` / `StepCmd.block_tables`; `batched_runner.py` built fixed per-slot page tables (`dsa_pt_rows[s] = arange(s * bps, (s+1) * bps)`), and `adapter.py:147` capped `slot_ctx = min(max_seq_len, 33024)` for `max_slots > 1`.
2. `spec_runner.snapshot_gdp_on_device()` wrote all 32 GDP `(S, conv_packed)` states into a single shared device buffer (`_snap_S`, `_snap_cp`) overwritten on every new snapshot.
3. Without real device page tables and per-snapshot state objects, removing `self._snaps.clear()` would return cache hits on overwritten KV pages and overwritten recurrent state.

---

## 2. Real Device Page Tables Driven by `KVBlockPool` (Closes 0(c) & 262K Multi-Slot)
1. **Shared Physical KV Pool (`4,140` blocks × `64` tokens = `264,960` tokens, block `0` reserved sentinel):**
   - `KVBlockPool` is sized from `adapter.plan_memory(device_group, max_seqs, max_ctx)` (replacing the ad-hoc formula in `server.py:108`).
   - `NemoChonkBatchedRunner` allocates `dsa_k_pool`, `dsa_v_pool`, `dsa_idx_k_pool` with `num_blocks = pool.num_blocks` (`4,140`, identical DRAM footprint to today's `8 × 516` = `4,128` blocks -> **0 extra device DRAM!**).
   - Remove the `slot_ctx = min(self.max_seq_len, 33024)` cap in `adapter.py:147`: **a single request on an 8-slot server can allocate up to `4,096` blocks (`262,144` tokens), OR up to 8 concurrent requests can dynamically share the same `4,140`-block pool.**
   - `emx` `/v1/models` and `/props` report `max_model_len = 262,144` and `total_slots = 8` honestly.
2. **Device Page Table Wiring (`decode_step` & `prefill_chunk`):**
   - `decode_step`: `NemoChonkBatchedRunner.step_batched` and `NemoChonkSpecRunner` write each active lane's `StepCmd.block_tables[i]` (zero-padded with sentinel `0` to `max_blocks`) directly into `vb["pt_B"]` and `vb["pt_rows"][b]`. Every `paged_update_cache` and `nemochonk_sparse_kv_gather` kernel already indexes through `page_table`!
   - `prefill_chunk`:
     - Writing K/V/idx_K into paged cache: instead of `pos0 = slot_row_offset + pos0`, iterate over logical 64-token blocks `b_i` in `[pos0 // 64 .. (pos1 - 1) // 64]` and copy each 64-row slice into physical block `block_table[b_i] * 64` (merging contiguous physical runs into a single `copy_tiles_to_paged_kv` call so contiguous prefills have 0 extra launches!).
     - Reading K/V/idx_K during `_dsa_chunk_prefill`: when `block_table[:n_blocks]` is contiguous, keep the existing zero-copy `ttnn.slice`; when fragmented, gather physical blocks in logical order into a temporary contiguous buffer (allocated only outside live traces).
   - Add `prepare_blocks(block_ids: Sequence[int]) -> None` (no-op default) on `TTModelAdapter` (never allocates under live traces) so core keeps zero device callbacks, and declare `device_block_tables: bool` capability on `ModelInfo` (`True` once Step B lands).
   - Fold `use_solo_spec`, `finalize_to_decode`, `block_yield_cb` cleanly into `TTModelAdapter.prefill_chunk` (no `**kwargs` swallowing).

---

## 3. Per-Snapshot Host-RAM State Objects & Abort Safety
1. **Per-Snapshot Host-RAM Payload (`~34 MB` per snapshot in `249 GiB` host RAM):**
   - `capture_state` reads the 32 GDP `(S, conv_packed)` tensors (~`33.6 MB` across 4 chips, `~4 ms` D2H) + `mtp_mask_pt` + `last_h_norm` into a **new, immutable per-snapshot host-RAM `StateSnapshot.payload`**.
   - `restore_state` uploads the snapshot's `(S, conv_packed)` directly into the target slot's device GDP state (`~4 ms` H2D) and binds the pinned read-only KV `shared_blocks` into the request's `block_table`!
   - **Zero overwritten device snapshot buffers:** a new request's prefill NEVER touches any cached snapshot's host tensors or read-only KV blocks.
2. **Full-Block Read-Only Pinning (`mark_blocks_readonly`):**
   - Before `SnapshotStore.put(...)`, call `self._kv_pool.mark_blocks_readonly(all_blocks[: snap.length // bs], req_id)` — marking **full blocks only** (never the partial last block `snap.length // bs`, which is still being written by decode!).
   - Only after real device page tables + per-snapshot host objects + full-block read-only pinning are active: remove `self._snaps.clear()`, replace `max_snapshots=1` with byte-budgeted LRU (`max_bytes`, configurable via `--prefix-cache-gb`, default `16 GiB`), wire `compute_restore_points`, and enable prefix reuse on the batched multi-slot path!
3. **Abort / Failure Safety Invariant:**
   - If a prefill fails or is aborted mid-flight before `put()`, it has only written to its own newly allocated mutable suffix blocks and its own slot's live GDP state. All existing `SnapshotStore` entries and their pinned read-only physical blocks remain untouched and continue to hit cleanly.

---

## 4. Verification Gates (Required Before Closing Step B)
1. **Relabel old `m3a` case:** rename `fragmented_blocks` in `run_m3a_hardened_gate.py` to `fragmented_blocks_host_pool_only` and add a new **device-level** `fragmented_blocks_device_page_table` test (interleaved non-contiguous physical blocks in `pt_B` -> `0.0` bit-exact vs solo contiguous).
2. **Multi-conversation / multi-tenant prefix cache gate:**
   - Run Conversation A (tenant 1) -> Conversation B (tenant 2, different slot) -> Conversation A again (on a third slot): verify cache hit (`cached_tokens > 0`), **64-token continuation == fresh `0.0` exact**, AND direct device KV readback confirming A's read-only physical blocks are bit-identical before and after B!
3. **Abort-safety gate:** cache Conversation A, launch Conversation C and abort/fail it mid-prefill before `put()`, then re-query Conversation A -> verify cache hit and **64/64 exact continuation**!
4. **0(c) 262K multi-slot gate:** `emx` gateway with `--parallel 8` reports `max_model_len = 262,144`, serves `8×256` exact (`~256 tok/s` steady) AND serves a `250K` single-stream needle on the same 8-slot server!
