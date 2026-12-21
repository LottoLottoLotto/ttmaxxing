# M3b Design Note — Allocation-Free Concurrent Prefill, Batched Paged-DSA Kernel, and 8-Slot Lone-Request Parity

**Date:** 2026-12-21 | **Target:** Close M3a's two open items + take `B=8` aggregate decode from `194 tok/s` (`41.2 ms/step`) toward **`~340+ tok/s` (`~23 ms/step`)** without sacrificing `0.0` bit-identity or `TT_METAL_TRACE_ALLOC_TRACKING=1` compliance.

---

## 1. M3b-1: Allocation-Free Prefill Under Live Traces (Option (a))

### 1.1 Why Option (b) (Release + Recapture) Failed the Concurrent Prefill Target
- In `raw/m3a_prefill_tradeoff_33k.json` & `raw/m3a_emx_8client_gate.json`, releasing decode traces before each 512-token prefill chunk and recapturing after cost `72–98 ms` recapture + `~480 ms` prefill chunk = **`~560–594 ms` p99 ITL** and **`64–82%` decode throughput loss**, plus a **`6.4 s` cold tail-chunk compile** when an unaligned prompt hit a non-512 tail!
- Under `TT_METAL_TRACE_ALLOC_TRACKING=1`, running untraced `prefill_chunked` while decode traces remain live is forbidden if ANY prefill op allocates/frees device buffers inside the DRAM/L1 regions captured by the decode traces (Hang #5 `allocator.cpp:110` class).

### 1.2 Allocation-Free Design (Zero Releases, Zero Recaptures, Zero Serve-Time Compiles)
1. **Prepared Chunk-Size Ladder (`C ∈ {64, 128, 256, 512}`):**
   - **Rule:** Never compile a new shape at serve time! Any concurrent prefill chunk is rounded to `C ∈ {64, 128, 256, 512}` (with final `< 64` tail tokens co-batched directly into the active `B`-row decode step — **0 ms ITL pause**, already proven in `eeb73b8`!).
   - At startup (BEFORE any decode trace is captured), warm EVERY `C ∈ {64, 128, 256, 512}` at both short (`pos1 <= 2048`) and sparse (`pos1 > 2048`) so ALL program-cache entries are populated before trace capture!
2. **Pre-Allocated Persistent Prefill Scratch Pool (`PrefillScratchSet(C_max=512)`):**
   - Pre-allocate ONE reusable set of DRAM/L1 tensors sized for `C_max = 512` (~`85 MiB/chip`, allocated ONCE before trace capture):
     - `pf_streams[0..2]` `[1, 1, 512, 3072]` FP32 DRAM
     - `pf_x_norm` `[1, 1, 512, 3072]` BF16, `pf_sc_norm` `[1, 1, 512, 3072]` BF16
     - GDP scratch: `pf_qkvgdb` `[1, 1, 512, 4736]` FP32, `pf_q_c`, `pf_k_c`, `pf_v_c`, `pf_wy_tinv`, `pf_wy_out`
     - MoE scratch: `pf_router_logits`, `pf_lat` `[1, 1, 512, 768]`, `pf_ge_h`, `pf_ge_out`
     - DSA scratch: `pf_q` `[1, 1, 512, 1024]`, `pf_k`, `pf_v` `[1, 1, 512, 256]`, `pf_ik` `[1, 1, 512, 64]`, `pf_sc` `[1, 1, 512, max_pos]`, `pf_mask`
   - Capture ONE traced `prefill_chunk_C{512}` (or audit every op with `TraceAllocationAuditor` asserting `dram_delta == 0` and `l1_delta == 0` under `TT_METAL_TRACE_ALLOC_TRACKING=1`)!
3. **Projected Latency & Throughput (`inference`):**
   - Eliminates `72–98 ms` trace recapture per chunk AND eliminates the `6.4 s` tail compile!
   - With `C = 256` (~`115 ms` warm, `0 ms` recapture) interleaved every `4` decode steps (`4 × 31 ms = 124 ms`):
     - **Decode p99 ITL:** **`~115–130 ms`** (vs `594 ms` today — **4.8× better**!)
     - **8K TTFT under 4 decoders (32 chunks):** `32 × (0.115 + 0.124) = ~7.6 s` (`2.1×` idle!)
     - **Decode throughput lost during 8K prefill:** **`~48%`** (vs `82%` today!).
4. **Gate:** `TraceAllocationAuditor` `0` DRAM/L1 delta + `0` `allocator.cpp:110` warnings under `TT_METAL_TRACE_ALLOC_TRACKING=1`, `276/276` length-sweep pass, concurrent 8K `p99 ITL <= 200 ms`, `TTFT <= 2.5×` idle, `0` cold compiles during serving.

---

## 2. M3b-2: Batched 1-Launch Paged-DSA Attention Kernel (`B=8` `194 → ~340+ agg tok/s`)

### 2.1 Bottleneck Breakdown (`raw/m3a_b8_step_breakdown.json`)
- At `B=8`, `traced_device_ms = 42.2 ms` (`41.2 ms` BFP8), of which **DSA is `25.40 ms` (`60.2%` of the entire step and `71%` of `B=2→8` growth!)** because `forward_batched_decode_inplace` runs `8` serial per-lane loops of `transpose + matmul + mul + add + softmax + matmul` (`~48` op launches × `8` DSA layers = `384` launches!).

### 2.2 Two-Step Path to `~340+ agg tok/s`
1. **Step A (Fast win — stock `paged_scaled_dot_product_attention_decode` batched across `B` slots!):**
   - `ttnn.transformer.paged_scaled_dot_product_attention_decode` natively supports `batch_size = B` (`q` shape `[1, B, 4, 256]`, shared `k_cache_paged` / `v_cache_paged` pool, `cur_pos_tensor` `[B]`, `page_table_tensor` `[B, max_blocks]`) in **ONE kernel launch per DSA layer** across `B × 4 = 32` cores!
   - **Critical check (staged protocol):** Test row-invariance (`max_abs(lane_b - solo) == 0.0` for `B ∈ {2, 4, 8}`, mixed contexts, padded lanes `cur_pos = -1`) on 1 chip first! If stock batched `paged_sdpa_decode` is `0.0` bit-exact across lanes, it drops DSA from `25.4 ms` to **`~2.5–3.5 ms`** (`-22 ms/step` → **`B=8` ~`20 ms/step` = `~400 agg tok/s`!!**) with **zero custom C++**!
2. **Step B (Fallback if stock batched `paged_sdpa_decode` has any cross-lane diff > 0.0):**
   - Custom 32-core (`B × 4` heads) FP32 FlashAttention-decode kernel (`nemochonk_batched_paged_dsa.cpp`): each core `(b, h)` owns **strictly 1 lane `b` and 1 head `h`**, reads `cur_pos[b]` and `page_table[b, blk]` with kernel-side bounds clamp (`cur_pos[b] < max_ctx`, `blk_id < num_blocks`), skips inactive lanes (`slot_id == 0xFFFFFFFF`), runs online FP32 softmax in L1, and writes `[b, h, 256]` BF16!
   - Because each core `(b, h)` is 100% isolated from all other lanes, **row-invariance is guaranteed `0.0` bit-exact by construction**!
   - **Staged protocol:** S1 tiny 1-chip 30s deadline → S2 real dims 1-chip → S3 4-chip → full model `0.0` hardened gate + `B=8` 8K drift + `0` alloc warns.

---

## 3. M3b-3: 8-Slot Server Lone-Request Parity (Open Item #2)

### 3.1 Why 8-Slot Was Slower for a Lone Request
1. `NemoChonkAdapter.__init__` disabled `NemoChonkSpecRunner` + `MTPHeadTT` whenever `max_slots > 1`, so a lone request ran plain `B=2` (`46 tok/s`) instead of `B=1` adaptive MTP (`79.8 tok/s`)!
2. Idle 8K TTFT was `5.6–10.9 s` (vs `3.5 s`) because `adapter.py` clamped `chunk_size` to `2048` and did not warm `C=4096` + short-tail shapes.
3. Startup was `447 s` in `m3a_prefill_tradeoff_33k` solely due to a wrong `K1_CACHE` path in that test script (fixed in `eeb73b8`; real warm startup in `m3a_emx_8client_gate.json` was **`31.1 s`**).

### 3.2 Fix & Parity Gate
- When `max_slots > 1`, ALSO instantiate `MTPHeadTT` (`0.85 GiB/chip` on BFP8 — fits easily with `> 3.5 GiB` free!) and a `B=1` `verify_M` trace (`M ∈ {2, 4}`) backed by `slot 0`'s GDP/DSA pool!
- In `InProcessEngine._batched_worker_loop`: whenever `len(active) == 1` and the sole request is on `slot 0` (or any single active slot), dispatch **adaptive MTP (`K=1..3`)**; as soon as a 2nd request arrives, seamlessly drop to plain batched `B ∈ {2, 4, 8}` decode on the very next step (identical state in `gdp_S_pool` and `dsa_states[slot]` — zero state migration!).
- **Gate:** Server started with `--max-num-seqs 8` serving ONE client matches `--max-num-seqs 1` within **`<= 2%`** on plain tok/s, adaptive greedy tok/s, adaptive sampled tok/s, TTFT at `64 / 2K / 8K / 32K`, and startup time!
