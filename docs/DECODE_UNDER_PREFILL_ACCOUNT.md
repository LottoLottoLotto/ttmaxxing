# One-Page Measured Account: Decode During a Long Prefill (B7)

**Scope:** Measured breakdown of `B=4` active decoders during a concurrent 8,192-token prefill on `4× Blackhole` (`TP=4`, default BFP8 build), using quiet-CPU gate artifacts ([m3a_emx_8client_gate.json](file:///home/ttuser/work/nemochonk/raw/m3a_emx_8client_gate.json), [step_b1_emx_8client_gate.json](file:///home/ttuser/work/nemochonk/raw/step_b1_emx_8client_gate.json), [m3a_prefill_tradeoff_33k.json](file:///home/ttuser/work/nemochonk/raw/m3a_prefill_tradeoff_33k.json)) and exact code paths. **No code changes.**

---

## 1. Current Behaviour & Where the Milliseconds Go

When an 8K prompt arrives while 4 clients are decoding (`B=4`):
1. **Trace release (`adapter.py:609`):** `self._batched.release_all_traces()` releases active batched decode traces before each `C=2048` prefill chunk (`< 1 ms` host call).
2. **Intra-chunk block yields (`prefill.py:1313-1315`, `server.py:546-554`):** Every `block_yield_budget_s = 0.080 s` (`~3–4` transformer blocks, `~80–120 ms` prefill slice), prefill invokes `_yield_to_decoders()` -> `_execute_batched_decode_turn(decs, force_untraced=True)`.
3. **Untraced decode step (`batched_runner.py:698-746`):** With `skip_trace=True` and traces released, decoders run `_run_batched_graph(B=4, kv_lim)` **untraced** (`~40–44 ms/step` vs `~29–31 ms/step` traced — **`+10–13 ms/step` host dispatch overhead**).
4. **Post-prefill recapture (`batched_runner.py:548`):** Once prefill finishes, the next normal decode turn calls `ensure_trace(B, kv_lim)` once (`72.4 ms` for `B=4`).

### Measured Breakdown (8K Prefill Under 4 Active Decoders, Quiet CPU)

| Metric | Measured Value | Source |
|---|---:|---|
| Baseline `B=4` traced decode (idle) | `134.3–138.2 agg tok/s` (`28.9–29.8 ms/step`, ITL p50 `31.0 ms`) | `step_b1_emx_8client_gate.json` |
| Idle 8K prefill TTFT (`C=2048` / `C=4096`) | `4.217 s` (`C=4096`) / `5.481 s` (`C=2048`) | `step_b1` / `m3a_emx_8client_gate.json` |
| Concurrent 8K TTFT under 4 decoders | **`11.46–11.54 s`** (`2.09–2.74×` idle) | `m3a` / `step_b1_emx_8client_gate.json` |
| `B=4` decode throughput during 8K prefill | **`48.0–48.3 agg tok/s`** (**`64.3–65.1%` lost**) | `m3a` / `step_b1_emx_8client_gate.json` |
| Decoder ITL during 8K prefill (p50 / p95 / p99 / max) | `40.1–43.9` / `128.7–129.9` / `156.4–163.1` / `171.3–180.1 ms` | `m3a` / `step_b1_emx_8client_gate.json` |
| Single-bucket trace recapture (`B=2 / B=4 / B=8`, `K=2048`) | **`59.1` / `72.4` / `98.3 ms`** | `m3a_prefill_tradeoff_33k.json` |
| Trace release (`release_all_traces()`) | `< 1 ms` (1 call per chunk) | `batched_runner.py:526` |

### Decomposition of the `65.1%` Decode Throughput Loss (`11.54 s` Window, ~139 `B=4` Steps)

1. **Chip time-sharing with 8K prefill compute (`~4.22 s`, `36.6%` of wall):** Unavoidable floor when prefill uses all 4 chips / 110 cores; even with `0 ms` decode overhead, 4 decoders lose `>= 37%` throughput while an 8K prefill runs in `11.5 s`.
2. **Untraced `B=4` decode dispatch tax (`+12 ms/step × ~139 steps ≈ 1.67 s`, `14.5%` of wall):** Running `_run_batched_graph` eagerly without trace costs `+10–13 ms` per decode step.
3. **Chunking (`C=2048` vs `C=4096`) + yield syncs + final recapture (`~1.43 s`, `12.4%` of wall):** Includes `72.4 ms` recapture (`0.6%`) plus `C=2048` prefill overhead and yield boundary syncs.

> **Key finding:** Trace release/recapture (`72.4 ms`) is **not** the cause of the `65%` loss (B7 already avoided per-yield recapture by running untraced). The avoidable part is the **`+12 ms/step` untraced dispatch tax (`~14.5%` of wall)** plus `C=2048` chunking overhead.

---

## 2. Which Traces Could Stay Alive If Prefill Allocates Nothing

Under `TT_METAL_TRACE_ALLOC_TRACKING=1` and our new `DeviceSession` live-trace `num_program_cache_entries()` hard guard (`lifecycle.py`), a trace may stay alive during prefill **if and only if** prefill performs **0 device allocations** and **0 new program compiles**:

- **Traces to keep alive:** The active batched decode bucket trace **`m3a_batched_B{B}_K{kv_lim}`** (`B ∈ {2, 4, 8}`, `~12–18 MiB` inside the `128 MiB` trace region; at most 1 active `kv_lim` per `B`, `batched_runner.py:541`). Solo traces (`verify_m2_short` / `mtp_step`) are already released on solo->batched transition and do not need to stay live concurrently with batched prefill.
- **What blocks keeping `m3a_batched_B{B}_K{kv_lim}` alive today:**
  1. **Transient prefill tensor allocations (`prefill.py`):** Every layer in `prefill_chunked` allocates & frees ~15–20 intermediate DRAM/L1 tensors (`streams[0..2]`, `qkvgdb`, `wy_tinv`, `lat`, `ge_h`, `q/k/v`, `sc4_raw`; `~85–150 MiB/chip` at `C=256/512`, up to `~2.15 GiB` at `C=4096`). Under live traces, any of these can collide with trace scratch buffers (`allocator.cpp:110` hang class).
  2. **Fix required:** Pre-allocate ONE reusable `PrefillScratchSet(C_max=512)` (~`120 MiB/chip`) before trace capture, route prefill ops via `output_tensor=` / in-place kernels, and warm every prepared shape (`C ∈ {64, 128, 256, 512}`, short & sparse) before the first `capture_trace` — verified to `0` DRAM/L1 delta and `0` `num_program_cache_entries()` growth.
- **Realistic payoff (estimate):** Eliminates the `~1.67 s` untraced decode tax + `72.4 ms` recapture -> concurrent 8K TTFT `11.5 s -> ~9.5–9.8 s`, decode throughput loss **`65% -> ~48–52%`**, `p99 ITL <= 130 ms` (approaching the `~37%` full-chip time-sharing floor). Cutting loss below `~37%` requires either a larger decode-to-prefill ratio (slower TTFT) or spatial core partitioning.
