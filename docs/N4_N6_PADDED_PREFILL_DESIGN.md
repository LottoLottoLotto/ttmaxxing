# N4-1 + N6 Design Note: Valid-Length Padded Prefill on a Fixed Prepared Ladder

**Branch:** `n4-reopened-checks`  
**Goal:** Serve any prompt length `L in [1, 262144]` with **zero serve-time JIT compiles** and single-launch short/tail prefill:
- `64–100` tokens: **`<= 300 ms`** to token 0 AND **`<= 330 ms`** to **token 1** (TTFT + time-to-second-token)
- `1,000` tokens: **`<= 800 ms`** TTFT
- `8,175` tokens: **`<= 3.7 s`** TTFT (`4096 + (C_pad=4096, valid_len=4079)`)
- `33,001` tokens: **`<= 15.5 s`** TTFT (`8×4096 + (C_pad=256, valid_len=233)`)

---

## 1. Core Design: Pad Up to Prepared Ladder Size `C_pad`, Bound State & Compute at `valid_len`

Prepared chunk ladder (warmed once at startup across both `<= 2048` and `> 2048`):
```
PREPARED_LADDER = (64, 128, 256, 512, 1024, 2048, 4096)
```
For a prompt (or remaining tail) of length `valid_len <= 4096`:
- Pick the smallest `C_pad in PREPARED_LADDER` with `C_pad >= valid_len` (`L=100 -> C_pad=128`, `L=1000 -> C_pad=1024`, `L=8175 -> 4096 + (C_pad=4096, valid_len=4079)`, `L=33001 -> 8×4096 + (C_pad=256, valid_len=233)`).
- Pad `token_ids` on host to `C_pad` with valid token `1` (BOS).
- All token-wise projections (`embedding`, `wide_residual`, `exact_rmsnorm`, `wqkvg`, `w_db`, `wq/wk/wv`, `idx_wq/wk`, `dense_ffn`, `shared_ffn`, `wo`) are strictly row-independent, so padded rows `valid_len .. C_pad-1` never contaminate rows `0 .. valid_len-1`.

---

## 2. Per-Component `valid_len` Mechanics (Zero New C++ Kernels First)

| Component | Real Source Files | Exact `valid_len` Behaviour | Bit-Identity Guarantee vs Unpadded `C = valid_len` |
|---|---|---|---|
| **1. GDP WY Block Prefill** | `ttmx/models/nemochonk/prefill.py` (`_gdp_chunk_prefill_wy`), `ttmx/kernels/gdp_conv_split.py`, `ttmx/kernels/wy_tinv.py` (`src/nemochonk_wy_tinv.cpp`), `ttmx/kernels/wy_scan.py` (`src/nemochonk_wy_scan.cpp`) | Force padded rows `t >= valid_len` to **identity updates** (`beta = 0.0`, `g = 0.0` / `exp_g = 1.0`) via a pre-allocated device mask before `wy_tinv` and `wy_scan`. Then `T = I` on padded rows, `W = U = 0` on padded rows, and `wy_scan` leaves `S` bit-identically untouched (`S_final == S_{valid_len-1}`). Extract `conv_tail3` at rows `[valid_len-3 : valid_len]` (handling `valid_len < 3` by splicing from the prior `conv_tail3`), never at `C_pad`. Only write custom C++ if the identity-mask proof fails `0.0`. | **Exact (`0.0`)** on `y[0:valid_len]`, final `S`, and `conv_tail3` (verified for `valid_len in {1, 13, 31, 32, 33, 63, 64}` against both exact-length prefill and the FP32 CPU reference). |
| **2. DSA Paged KV + Indexer K Write** | `ttmx/models/nemochonk/prefill.py` (`_dsa_chunk_prefill`), `ttmx/kernels/kv_tile_copy.py` | Copy only `ceil(valid_len / 32)` tiles (`valid_rows = ceil(valid_len / 32) * 32`) into `k_cache_paged`, `v_cache_paged`, `idx_k_cache_paged`; zero padded rows `valid_len .. valid_rows - 1` in the last partial tile when `valid_len % 32 != 0`; set `state_tt.cur_len = pos0 + valid_len`. | **Exact (`0.0`)** on all K, V, `idx_K` rows `0 .. pos0+valid_len-1`; unwritten tail rows stay `0.0`. |
| **3. DSA Attention & Indexer Top-2048** | `ttmx/models/nemochonk/prefill.py` (`_dsa_chunk_prefill`), `ttmx/kernels/dsa_topk_mask.py` | Strictly causal (`is_causal=True` for `pos0==0, pos1<=2048`, causal mask in `run_dsa_topk_mask` for `>2048`): query row `r < valid_len` only attends to keys `0 .. pos0+r`, never to padded keys `>= pos0+valid_len`. | **Exact (`0.0`)** on `o[0:valid_len]`. |
| **4. Shortcut MoE (Mandatory Skip)** | `ttmx/models/nemochonk/prefill.py` (`_moe_chunk_prefill`), `ttmx/kernels/grouped_experts.py` (`build_group_metadata_cpu`, `grouped_pack`, `grouped_combine`) | **Mandatory:** pass `valid_len` to `build_group_metadata_cpu` so padded rows `>= valid_len` are excluded from routing/grouping. Padded rows never enlarge the active expert union, never alter grouped matmul shapes (which stay strictly on the prepared set), and never waste expert compute. | **Exact (`0.0`)** on `ffn_out[0:valid_len]` with zero new grouped-kernel shapes. |
| **5. Final RMSNorm + LM Head** | `ttmx/models/nemochonk/prefill.py` | Slice row `valid_len - 1` (not `C_pad - 1`) of `streams` for `last_h_norm` and `lm_head`. | **Exact (`0.0`)** on `last_h_norm` and full-vocab FP32 logits. |
| **6. MTP KV Prefill** | `ttmx/blocks/mtp.py` (`prefill_kv_only`) | Pass `valid_len` and `mtp_next_tokens[:valid_len - 1]` so MTP KV writes stop at `pos0 + valid_len - 2`. | **Exact (`0.0`)** on MTP KV rows `0 .. pos0+valid_len-2`. |

---

## 3. Hitting `<= 330 ms` to Token 1 for `64–100` Tokens (N6)

Today a 64-token prompt takes `~470 ms` to token 0 because `prefill_chunked(C=64)` (`~150 ms`) is followed by a synchronous `recapture_traces()` (`~250–300 ms`) before emitting token 0.

1. **Emitting token 0 before trace recapture** reduces TTFT (`~170 ms`), but the user still waits for `recapture_traces()` before token 1 (`~420 ms` to token 1). Therefore we measure and gate **both TTFT and time-to-token-1**, with the hard target **`<= 330 ms` to token 1**.
2. **What blocks keeping decode traces live during a prepared prefill chunk (allocation-free prefill under live traces):**
   - `TT_METAL_TRACE_ALLOC_TRACKING=1` forbids any device DRAM/L1 allocation while a trace is captured in the trace region.
   - `prefill_chunked` currently allocates transient per-chunk DRAM tensors (`streams[0..2]`, `wqkvg`, `w_db`, `q/k/v/ik`, `k_all`/`v_all`/`ikT`, `o4`, `grouped_pack` `x_buf`/`y_buf`/`rows_rm`, `k3_bufs_cache`).
   - Eliminating `recapture_traces()` completely requires pre-allocating a fixed scratch arena for `C_pad in {64, 128}` (only `~18 MiB/chip` for `C_pad=128`!) and passing `output_tensor=` to the stock ops inside `prefill_chunked` (or tracing `C_pad=64/128` directly into the trace region alongside decode).
   - **Interim step (before full allocation-free prefill):** trim `recapture_traces()` for short contexts (`cur_end < 2048`) to capture only the active short traces (`decode_m1_short`, `verify_m4`, `mtp_step_b2048`, `mtp_kv_only`, `set_mtp_h_*`, `rollback_*`), skipping unused `33K`/`262K` traces (`~250 ms -> ~110 ms`), so `150 ms` prefill + `110 ms` recapture + `15 ms` step 1 = **`~275 ms` to token 1** (`<= 330 ms`).

---

## 4. Verification & Mutation Plan

1. **GDP WY identity-mask exactness gate:** `valid_len in {1, 13, 31, 32, 33, 63, 64}` at `C_pad=64` (and `valid_len=100` at `C_pad=128`, `4079` at `4096`) -> **`0.0` max_abs** on `y[:valid_len]`, final `S`, and `conv_tail3` vs exact-length prefill AND vs FP32 CPU reference.
2. **Full-model padded-vs-exact `0.0` gate + MoE shape audit:** `L in {64, 100, 127, 1000, 4111, 8175, 8187, 33001}` -> `0.0` on full-vocab logits, GDP `S`/`conv_tail3`, DSA K/V/`idx_K`, `64/64` exact greedy continuation, and verified prepared grouped-MoE shapes.
3. **Zero-compile + latency gate:** `0` JIT compiles after ready, `0` alloc warnings; `64–100 <= 300 ms` TTFT and `<= 330 ms` to token 1, `1,000 <= 800 ms`, `8,175 <= 3.7 s`, `33,001 <= 15.5 s`.
4. **Required mutation checks (each must fail the gate):**
   - Take `conv_tail3` at `C_pad` instead of `valid_len` -> fails `conv_tail3` / continuation exactness.
   - Let padded rows update `S` (remove `beta=0, g=0` mask) -> fails final `S` / logits exactness.
   - Include padded rows in MoE routing/grouping -> fails MoE expert-union / prepared-shape check.
