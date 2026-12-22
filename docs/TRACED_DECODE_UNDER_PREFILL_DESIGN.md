# Design: Traced Decode Under Concurrent Prefill (Live-at-Yield Disjointness & DRAM Arena)

**Branch base:** `n5-lookup-drafter` (`e4731c8`) | **Status:** Design only — no engine code or card runs before approval.

---

## 1. Core Invariant & Live-at-Yield Device Tensor Table

A trace replay only writes into its own captured scratch address ranges. Prefill temporaries allocated and freed *between* two yields are dead during replay, and the trace's own inputs/weights/KV/states are permanently allocated so the allocator never hands them to prefill. Only device tensors **alive at the yield point (`prefill.py:1315`)** can be damaged by a replay.

Audit of `prefill_chunked` (`prefill.py:1104–1315`) and `NemoChonkAdapter.prefill_chunk` (`adapter.py:610–645`) at line 1315:

| Tensor(s) alive at `prefill.py:1315` | Memory | Shape & Dtype (per chip) | Size @ `C=512` | Size @ `C=2048` | Lifetime / Notes |
|---|---|---|---:|---:|---|
| `streams[0..2]` (`prefill.py:1203,1308`) | **DRAM** | `3 × [1,1,C,3072]` FP32 TILE | `18.00 MiB` | `72.00 MiB` | Live across all 40 blocks (replaced by `wide_write_tt`) |
| `k3_bufs_cache[C]` (`prefill.py:1116–1126`) | **DRAM** | `q_c, k_c, v_c, k2_out` FP32 TILE | `45.00 MiB` | `180.00 MiB` | Dead scratch between blocks (overwritten every GDP layer; free before yield or pre-allocate) |
| `gdp_valid_masks` (`gdp.py:1103–1124`) | **DRAM** | `mask_g, mask_b` FP32 + `tail_sel` BF16 | `0.13 MiB` | `0.50 MiB` | Padded chunks only (`is_padded=True`) |
| `dsa_valid_mask_{bf16,ik_bf16}` (`prefill.py:1182–1193`) | **DRAM** | `[1,1,C,32]` + `[1,1,C,128]` BF16 TILE | `0.16 MiB` | `0.63 MiB` | Padded chunks only (`is_padded=True`) |
| `st_pf` (`_pf_gdp_pool` + `dsa_states`, `adapter.py:225–232`) | **DRAM** | `32×` GDP `(S, conv)` + paged KV views | `8.40 MiB` + KV | `8.40 MiB` + KV | **Pre-allocated at startup before trace capture** (disjoint by construction) |
| **L1 tensors alive at line 1315** | **L1** | *(none)* | **`0 B`** | **`0 B`** | `attn_in, shortcut_in, mixer_out, ffn_in, ffn_out` all `.deallocate(True)`'d before line 1313 |

---

## 2. Two Designs Compared: Fixed Pre-Capture Buffers vs. DRAM Trace Scratch Arena

| Criterion | Option A: Pre-Capture Live-at-Yield Buffers | Option B: DRAM Trace Scratch Arena *(Recommended)* |
|---|---|---|
| **Mechanism** | Pre-allocate `streams_save[0..2]` + mask slots + `k3_bufs` before capture; copy `streams` into `streams_save` at yield (or write in-place). | Before capturing `m3a_batched_B{B}_K{kv_lim}`, allocate a DRAM arena of size `S_dram` (bottom-up allocator), free it, capture the trace (trace DRAM scratch lands inside `[arena_lo, arena_hi)`), then immediately re-allocate a placeholder tensor covering `[arena_lo, arena_hi)` while the trace lives. |
| **DRAM cost/chip** | `~73 MiB` (`C=2048` streams+masks) or `~253 MiB` (incl. `k3_bufs`). | **`S_dram` only (`~16–32 MiB/chip`)** — bounded by `B=8` decode scratch, independent of prefill `C`! |
| **L1 & CB safety** | `0 B` L1 held across yield. | **DRAM-only arena (`0 B` L1 placeholder):** L1 allocates top-down and prefill has **`0 B` L1 live at yield**; circular buffers (CBs) are ephemeral per kernel launch and synced before yield. Holding an L1 placeholder would shrink L1 for prefill CBs and is unnecessary. |
| **Prefill code diff** | Touches `wide_write_tt`, mask builders, and `k3_bufs`. | **Zero changes to prefill math or tensor layouts** — only add an exact address-disjointness assertion at line 1315. |

---

## 3. Exact Safety Check & Mid-Prefill Membership Changes

1. **Zero compiles while traces live:** All prepared prefill shapes (`C ∈ {64, 128, 256, 512, 1024, 2048, 4096}`, short & sparse) are warmed before capture; enforced automatically by our **`DeviceSession` `num_program_cache_entries()` hard guard** (`lifecycle.py`, `~8 us/check`).
2. **Real captured scratch ranges (Condition 1):** During `capture_trace`, wrap capture in `ttnn.graph.begin_graph_capture(RunMode.NORMAL)` and extract every real DRAM and L1 `(addr, size)` `buffer_allocate` node (per-bank DRAM span; excluding top trace command-buffer region). Fail capture immediately if ANY captured DRAM scratch allocation lies outside `[arena_lo, arena_hi)` (e.g. landed in an older fragmentation hole).
3. **Exact live-at-yield disjointness & mechanical dump (Conditions 1 & 2):** Check every live-at-yield DRAM buffer against the **real recorded** trace DRAM scratch ranges (not `[arena_lo, arena_hi)`), and verify `live_l1_delta_per_bank == 0` via `get_memory_view(L1)` (accounting mechanically for `k1_prefill_bufs`, router/bias, page tables, and any first-use model caches).
4. **Mid-prefill membership changes (Condition 3):** If active `B` or `kv_lim` changes mid-prefill (decoder finishes, request cancelled, or KV tier crossed), **do not recapture mid-prefill** — fall back cleanly to untraced decode for the remainder of that prefill chunk and increment `mid_prefill_untraced_fallbacks` (reported in `/metrics` and gate JSON).

---

## 4. Decode Time-Share Policy, Long-Prompt TTFT & Lone-Request Invariance

- **Policy knob:** `--concurrent-decode-share` (default **`0.50`**, range `0.10–0.85`), completely decoupled from trace mechanics.
- **Yield budget:** `block_yield_budget_s = traced_step_ms * (1 - share) / share` (using measured `traced_step_ms ≈ 30 ms` for `B=4`). For `share > 0.50` where `budget < 1 block (~26 ms)`, run `N_dec = round(block_ms * share / (traced_step_ms * (1 - share)))` traced decode steps per yield.
- **Projected curve (`B=4` decoders + 8K / 32K / 239K prefill, `30 ms` traced step):**
  - `share = 0.35`: 8K TTFT `~6.8 s`, decode loss `~65%`, ITL p99 `~85 ms`.
  - `share = 0.50` (**default**): 8K TTFT **`~8.4–9.0 s`** (vs `11.5 s` today), decode loss **`~50%`** (vs `65%`), ITL p99 **`~65 ms`** (vs `163 ms`). S4 will also measure **32K TTFT** and **239K TTFT** at `share = 0.50` (today's 239K under load is `373 s`).
  - `share = 0.65`: 8K TTFT `~12.0 s`, decode loss `~35%`, ITL p99 `~60 ms`.
- **Lone-request invariance:** When `has_other_decoders == False` (`server.py:571`), `block_yield_cb = None`, solo `C=4096` path is untouched -> **0 ms change to lone-request TTFT**.

---

## 5. Staged Verification Plan & S1/S2 Results

- **S1 PASS (`stage_s1_trace_arena_1chip.py`, 1-chip tiny, `1.45 s` / `30 s` deadline):**
  - Control A (guard OFF, no placeholder): canary corrupted (`max_abs_diff = 38.5000`).
  - Control B (guard ON, no placeholder): raised `HARD GUARD` before replay.
  - Positive (guard ON, DRAM arena `[0x1c0080, 0x3c0080)`): all 3 real captured DRAM scratch ranges inside arena, `0.0` canary & output diff across 5 replays, `0` program-cache growth.
- **S2 PASS (`stage_s2_real_dims_1chip.py`, 1-chip real dims, `17.11 s` / `60 s` deadline, `raw/b7_s2_real_dims_1chip.json`):**
  - Recorded real `B=4` trace DRAM ranges (all 4 inside `[0x4c1880, 0x8c1880)`) and L1 ranges (`0x17e000`/`0x17f000`).
  - Mechanical yield dump (`get_memory_view`): `C=512` `live_dram = 19.50 MiB`, **`live_l1 = 0 B`**; `C=2048` `live_dram = 78.00 MiB`, **`live_l1 = 0 B`**; `b4_decode_max_abs_diff = 0.0`, `prefill_streams_max_abs_diff = 0.0`, `prog_cache_growth = 0`.
- **S3 (HOLDING FOR REVIEWER APPROVAL):** 4-chip `TP=4` (`120 s` deadline), all-4-chip `buffer_address()` disjointness + `0.0` logits vs solo + real `NemoChonkBatchedRunner` mechanical DRAM/L1 dump at yield.
- **S4:** Server / `emx` gate: 8K curve at `share ∈ {0.35, 0.50, 0.65}`, 32K & 239K TTFT at `0.50`, lone-request parity, `mid_prefill_untraced_fallbacks` counter, `0` guard trips, `0` leaks.
