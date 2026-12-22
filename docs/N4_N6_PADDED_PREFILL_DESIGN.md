# N4-1 + N6 Design Note: Valid-Length Padded Prefill on a Fixed Prepared Ladder

**Branch:** `n4-reopened-checks`  
**Goal:** Serve ANY prompt length `L in [1, 262144]` with **zero serve-time JIT compiles** AND fast single-launch short/tail prefill:
- `64–100` tokens: **`<= 300 ms`** TTFT (currently `470–919 ms`)
- `1,000` tokens: **`<= 800 ms`** TTFT (currently `1,744 ms`)
- `8,175` tokens: **`<= 3.7 s`** TTFT (currently `4.78 s` on `de8c95a`, `3.87 s` before)
- `33,001` tokens: **`<= 15.5 s`** TTFT (currently `16.77 s`)

---

## 1. Core Idea: Pad Up to Prepared Ladder Size `C_pad`, Stop State/Output at `valid_len`

Prepared chunk ladder (warmed once at startup):
```
PREPARED_LADDER = (64, 128, 256, 512, 1024, 2048, 4096)
```
For a prompt (or remaining tail) of length `valid_len <= 4096`:
- Choose the smallest `C_pad in PREPARED_LADDER` with `C_pad >= valid_len` (e.g., `L=100 -> C_pad=128`, `L=1000 -> C_pad=1024`, `L=8175 -> 4096 + (C_pad=4096, valid_len=4079)` = **2 launches instead of 8**, `L=33001 -> 8×4096 + (C_pad=256, valid_len=233)` = **9 launches**!).
- Pad `token_ids` on host with valid token `1` (BOS) to length `C_pad`.
- Every token-wise projection (`embedding`, `wide_residual`, `exact_rmsnorm`, `wqkvg`, `w_db`, `wq/wk/wv`, `idx_wq/wk`, `dense_ffn`, `shared_ffn`, `wo`) runs at prepared shape `C_pad` with **zero cross-token dependency**, so padded rows `valid_len .. C_pad-1` never contaminate rows `0 .. valid_len-1`.

---

## 2. Exact Per-Kernel / Per-Op `valid_len` Requirements

| Component | File / Kernel | What Needs `valid_len` | Bit-Identity Guarantee vs Unpadded `C = valid_len` |
|---|---|---|---|
| **1. GDP Conv + 3-Householder Recurrence (K3)** | `ttmx/kernels/k3_gdp.py` + `src/nemochonk_gdp_conv_reader.cpp`, `nemochonk_gdp_wy_compute.cpp`, `nemochonk_gdp_writer.cpp` | Pass `valid_len` as a **runtime arg** (`1 <= valid_len <= C_pad`, clamped in kernel to `<= C_pad`). Conv + recurrence loop stops at `t = valid_len - 1`; final `S` and `conv_tail3` (`t = valid_len-3..valid_len-1`) are written from `valid_len - 1` (never updated by padded tokens `>= valid_len`). | **Exact (`0.0`)** on `y[0:valid_len]`, final `S`, and `conv_tail3`. (Note: `C_pad` stays a compile-time arg so 0 new JIT compiles for any `valid_len`!) |
| **2. DSA Paged KV + Indexer K Write** | `ttmx/models/nemochonk/prefill.py` (`_dsa_chunk_prefill`) + `ttmx/kernels/kv_tile_copy.py` | Only copy `n_tiles_valid = ceil(valid_len / 32)` tiles (`valid_rows = n_tiles_valid * 32`) into `k_cache_paged`, `v_cache_paged`, `idx_k_cache_paged` (zeroing padded rows `valid_len .. valid_rows-1` in the last partial tile if `valid_len % 32 != 0`), and advance `state_tt.cur_len = pos0 + valid_len`. | **Exact (`0.0`)** on all K, V, `idx_K` rows `0 .. pos0+valid_len-1`; unwritten tail rows remain `0.0` (never read by decode since decode masks `pos >= cur_len`). |
| **3. DSA Attention & Indexer Top-2048** | `ttmx/models/nemochonk/prefill.py` (`_dsa_chunk_prefill`), `ttmx/kernels/dsa_topk_mask.py` | Causal SDPA (`is_causal=True` for `pos0==0, pos1<=2048`) and `run_dsa_topk_mask` (`pos0`, `K=2048`) are strictly causal: query row `r < valid_len` only attends to keys `0 .. pos0+r < pos0+valid_len`, never to padded keys `>= pos0+valid_len`. | **Exact (`0.0`)** on `o[0:valid_len]`. |
| **4. Shortcut MoE** | `ttmx/models/nemochonk/prefill.py` (`_moe_chunk_prefill`), `ttmx/kernels/grouped_experts.py` | Token-wise routing & expert matmuls: rows `< valid_len` are mathematically independent of rows `>= valid_len`. Optional optimization: pass `valid_len` to `build_group_metadata_cpu` so padded tokens are skipped from expert groups (saves wasted MoE work when `valid_len << C_pad`). | **Exact (`0.0`)** on `ffn_out[0:valid_len]`. |
| **5. Final RMSNorm + LM Head** | `ttmx/models/nemochonk/prefill.py:1215-1245` | Slice row **`valid_len - 1`** (not `C_pad - 1`) for `last_h_norm` and `lm_head`. | **Exact (`0.0`)** on `last_h_norm` and full-vocab FP32 logits. |
| **6. MTP KV Prefill** | `ttmx/blocks/mtp.py` (`prefill_kv_only`) | Pass `valid_len` (and `mtp_next_tokens[:valid_len - 1]`) so MTP KV writes stop at `pos0 + valid_len - 2`. | **Exact (`0.0`)** on MTP KV rows `0 .. pos0+valid_len-2`. |

---

## 3. Why `64–100` Tokens Currently Takes `470–919 ms` (N6 Breakdown & Path to `<= 300 ms`)

On `2ca0d4b`, a 64-token prompt takes `~470 ms` TTFT:
- `prefill_chunked(C=64)` itself: **`~140–170 ms`**
- `recapture_traces()` after `prefill_chunked_suffix`: **`~250–300 ms`** (releases and re-captures `decode_m1`, `verify_m2`, `verify_m4`, `mtp_step`, `mtp_kv_only`, `rollback_*`)!

To hit **`<= 300 ms`** for `64–100` tokens:
1. **For `L <= 128` on solo:** Option A (zero-recapture): feed `L <= 64` (or `<= 100`) through the **already-traced `verify_m4` graph** (`4` tokens per `~21 ms` step? Wait: `100 / 4 = 25 × 21 ms = 525 ms` — too slow for `100` tokens, and `64 / 4 = 16 × 21 ms = 336 ms`!).
2. **Option B (fast selective recapture + padded `C_pad=64/128`):**
   - `prefill_chunked(C_pad=64/128, valid_len=L)` runs in **`~140–175 ms`**.
   - During `recapture_traces()`, we currently recapture ALL verify widths `(2, 4)` + ALL MTP buckets + `rollback_0..2` synchronously *before* returning the first token (`~250 ms`)!
   - **Defer recapture until AFTER emitting the first token** (or emit the first token from `prefill_chunked` immediately — TTFT stops at token 0! — and recapture decode traces before step 1, OR keep a lightweight trace capture of only `decode_m1_short` + `mtp_step_b2048` + `verify_m4` = `~90 ms`):
     - `prefill_chunked(C_pad=128, valid_len=100)` (`~170 ms`) + emitting token 0 **before** `recapture_traces` -> **`TTFT ~170–220 ms`** (well under `<= 300 ms`!) while step-1 recapture (`~180 ms`) happens cleanly before token 1!
     - Even better: if we also check **non-streaming** vs **streaming**, emitting token 0 right after `prefill_chunked` (before `recapture_traces`) cuts streaming TTFT for ALL prompt lengths by `~200–250 ms` with zero risk to trace safety (no allocations ever occur under a live trace)!

---

## 4. Verification & Gate Plan (Staged Protocol)

1. **K3 kernel (`valid_len` runtime arg) staged protocol:**
   - Tiny dims (`C_pad=64, valid_len in {1, 13, 31, 32, 33, 47, 64}`) on 1 chip with internal deadline -> `0.0` bit-exact vs exact-length K3 and FP32 CPU ref for `y[:valid_len]`, final `S`, and `conv_tail3`.
   - Real dims (`C_pad in {64, 128, 256, 1024, 4096}`, non-aligned `valid_len`) on 1 chip -> 4 chips -> `0.0` bit-exact.
2. **Full-model padded-vs-exact `0.0` gate:**
   - For `L in {64, 100, 127, 1000, 4111, 8175, 8187, 33001}`: compare `prefill_chunked(C_pad, valid_len=L)` vs unpadded exact-length `prefill_chunked(C=L)` -> **`max_abs == 0.0`** on full-vocab logits, GDP `S` & `conv_tail3`, DSA K/V/`idx_K`, and `64/64` exact greedy continuation!
3. **Zero-compile + TTFT target gate (`n4_b7_zero_compile_gate.json`):**
   - `0` JIT compiles after ready, `0` `allocator.cpp:110` warnings across `(64, 100, 1000, 4111, 8175, 8187, 33001)`.
   - Targets: `64–100 <= 300 ms`, `1,000 <= 800 ms`, `8,175 <= 3.7 s`, `33,001 <= 15.5 s`.
