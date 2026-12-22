# Step B-2 Design Note: Shared 262K Multi-Slot Pool, Sliced Block Wipe, Startup Memory Check & Admission

**Branch:** `step-b2-shared-262k` (off `master` @ `d4af040`)  
**Scope:** Lift the multi-slot per-request context cap from `33,024` to `262,144` backed by one shared physical KV block pool sized from measured per-chip DRAM, with bounded-slice block wiping, startup DRAM validation, and queue/429 admission control.

---

## 1. Slicing of the Block Wipe (`prepare_blocks`)
- **Problem measured in Step B-1 (`raw/step_b1_card_gate.json`):** Wiping `3,907` blocks (a `250K`-token allocation) in one synchronous call takes **`361 ms`** (`1 blk = 1.65 ms`, `64 blks = 6.49 ms`), which stalls every active decoding stream well past the `200 ms` p99 ITL gate.
- **Design:**
  - Add `pending_wipe_blocks: List[int]` on `ScheduledRequest` (initialized to `list(r.block_ids)` immediately after `KVBlockPool.alloc_blocks`).
  - Add `prepare_blocks_slice(block_ids, max_blocks=128) -> int` on `NemoChonkBatchedRunner` / `NemoChonkAdapter` (default `max_blocks=128` blocks = `~12 ms` per slice, well inside the `45 ms` prefill yield budget; uses the same pre-warmed power-of-2 `copy_tiles_to_paged_kv` zero buffers under live traces -> `0` device allocs, `0` JIT compiles).
  - In `_batched_worker_loop`:
    - Any request with `r.pending_wipe_blocks` is **NOT eligible for prefill or decode** (and `assert_can_write` / prefill guard asserts `not r.pending_wipe_blocks`).
    - On each scheduler turn, if active decoders are running, run **at most one `<= 128`-block wipe slice** (`~12 ms`) interleaved between decode steps (for a `3,907`-block request: `31` slices × `~12 ms` interleaved with `31` decode turns -> active decoders keep `p99 ITL <= 60 ms` instead of a `361 ms` stall!). When no decoders are active, wipe up to `512` blocks/turn (`~45 ms`).
  - **Verification:** Card gate re-verifies all-4-chip readback `max_abs == 0.0` on K, V, and `idx_K` after sliced wiping under live traces, plus mutation check (skipping the final slice fails the tenant-wipe test).

## 2. Startup Memory Check (Measured D2 Per-Chip DRAM Budget)
- **Measured per-chip DRAM constants (from D2, `31.742 GiB` allocatable after `128 MiB` trace):**
  - Static weights + GDP pools (8 slots) + MTP KV (`262K` = `256 MiB`) + prefill scratch (`C=4096` = `1.05 GiB`):
    - `bfp8` default: `25.60 + 0.10 + 0.25 + 1.05 = 27.00 GiB` -> **`4.74 GiB` (`5,090 MB`)** available for shared DSA K/V/`idx_K` pool.
    - `release`: `27.33 + 0.10 + 0.25 + 1.05 = 28.73 GiB` -> **`3.01 GiB` (`3,230 MB`)** available for shared DSA K/V/`idx_K` pool.
  - Per-block cost (64 tokens, 8 DSA layers, replicated across 4 chips):
    - `K` (`262,144 B`) + `V` (`262,144 B`) + `idx_K` (`65,536 B`) = **`589,824 B/block` (`576 KiB/block`)** (+ `1` sentinel block 0).
- **Default auto-sized shared pool (preserving `>= 0.5 GiB` safety margin beyond `C=4096` scratch):**
  - `bfp8` default: **`6,144` usable blocks (`393,216` tokens, `3.46 GiB/chip`)** — holds `1 × 250K` (`3,907` blocks) + `7 × 20K` (`2,237` blocks) simultaneously!
  - `release` default: **`4,608` usable blocks (`294,912` tokens, `2.59 GiB/chip`)** — holds `1 × 250K` (`3,907` blocks) + `7 × 6.4K` (`701` blocks) simultaneously!
  - Configurable via `--kv-pool-blocks` / `TTMX_KV_POOL_BLOCKS`.
- **Startup validation (`validate_kv_pool_budget(precision, pool_blocks, max_seq_len)`):**
  - Fails startup loudly (`RuntimeError`) if:
    1. `pool_blocks < (max_seq_len + 63) // 64` (pool cannot fit a single `max_seq_len` request), OR
    2. `pool_blocks * 589_824 > free_dram_budget_bytes` (exceeds measured per-chip DRAM budget).
  - `/health` and `/admin/status` report `max_seq_len=262144`, `kv_blocks_total`, and `kv_blocks_free` from the actual allocated pool.
- **Page tables & sparse KV tiers:**
  - `pt_B`, `pt_rows`, `_pt_tail_buf`, `_pt_m1`, `vbufs[M][pt_row, pt_B]` sized to `max_blocks_per_req = (max_seq_len + 63) // 64` (`4,096` for `262,144`).
  - `BatchedRunner` sparse KV tiers: `(2048, 33024, 262144)` (3 tiers; keeps trace-capture startup fast and avoids scanning `262K` when all active lanes are `<= 33K`).

## 3. Admission Control & HTTP 429 / 400
- **At HTTP request entry (`submit`):**
  1. Compute `need_blocks = ceil(min(max_ctx, prompt_len + max_tokens + extra_k) / 64)`.
  2. If `prompt_len + max_tokens > max_ctx` or `need_blocks > kv_pool.num_blocks`: return **HTTP 400** immediately (cannot ever fit even on an empty pool).
  3. If total queued requests `>= max_queue_depth` (default `64`, env `TTMX_MAX_QUEUE_DEPTH`): return **HTTP 429** (`{"error": {"message": "server busy: admission queue full", "type": "rate_limit_error"}}`) immediately with `Retry-After: 1`.
- **In `_batched_worker_loop` admission (`try_admit`):**
  - A queued request is admitted ONLY when **both** a free slot (`< max_slots`) **AND** `kv_pool.num_free_blocks >= need_blocks` are available.
  - If a queued request waits longer than `queue_timeout_s` (default `30.0 s`, env `TTMX_QUEUE_TIMEOUT_S`) without being admitted, remove it from the queue and return **HTTP 429** (`{"error": {"message": "server busy: KV pool capacity wait timed out"}}`) cleanly with zero leaked slots or blocks.
  - If a client disconnects/cancels while queued, remove it immediately (zero leaks).

## 4. What Happens to a 250K Request When the Pool Is Held by Others
- **Case A — Pool has `>= 3,907` free blocks (`bfp8` default `6,144` blocks with up to `2,237` blocks = `143K` tokens held by active requests):**
  - The 250K request is admitted immediately, allocates `3,907` blocks, wipes them in `31` bounded `<= 128`-block slices interleaved with active decoders, and prefills with decode yields — active streams continue uninterrupted.
- **Case B — Pool has `< 3,907` free blocks (e.g., 7 concurrent `32K` requests holding `3,584` blocks, leaving `2,560` free):**
  - The 250K request **stays in the admission queue** (no preemption of running requests, no OOM crash).
  - **Anti-starvation & no head-of-line deadlock:**
    - While the 250K request is waiting at the head of the queue, **shorter requests that fit in the remaining free blocks may bypass it** up to a bounded bypass cap (e.g., `max_bypass = 4`) so the server does not stall idle slots; once `bypass_count >= max_bypass`, new admissions pause until running requests drain and free `>= 3,907` blocks for the 250K request!
    - If `queue_timeout_s` elapses before enough blocks free up, the 250K request receives a clean **HTTP 429** (and releases its bypass hold immediately), leaving all running clients unaffected with zero leaked slots/blocks.

---

## 5. Planned Gates (Before Merge)
1. **CPU tests + mutation checks (`test_step_b2_shared_262k_cpu.py`):**
   - Sliced wipe (`3,907` blocks -> `31` slices, decoders interleave between every slice, tenant-wipe exactness; mutant: skip final slice -> fails).
   - Startup memory check (pool > DRAM budget or pool < `max_seq_len` raises `RuntimeError`; mutant: disable check -> fails).
   - 250K request queued while pool held -> short bypass + anti-starvation drain -> 250K admitted; timeout -> HTTP 429; oversized -> HTTP 400; zero leaked slots/blocks.
2. **Card gate through `emx` (`/health` embedded):**
   - All-4-chip sliced-wipe exactness (`max_abs == 0.0`) + active decoder p99 ITL during `3,907`-block wipe (`<= 60 ms` vs `361 ms` unsliced).
   - 8 concurrent clients (`8/8` exact vs solo, speeds within 2% of `master`).
   - **250K needle request while 4 other clients decode concurrently** through `emx`: needle exact, all 4 survivors `0.0` vs solo, zero leaks, clean SIGTERM stop.
