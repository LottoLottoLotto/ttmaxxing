# K2 & K3 Design: Fused FP32 GDP Recurrent Step (Decode + Verify) and Device-Side Chunked Prefill

**Status:** Design document (pre-implementation, approved by Lotto 2026-12-19).
**Scope:** K2 (fused GDP recurrent step for `M=1` decode and `M=2/4` verify) and K3 (device-side chunked GDP prefill replacing host-CPU `torch.jit.script` recurrence). K4 is NOT approved; everything outside K1/K2/K3 remains stock `ttnn`.

---

## 1. Exact Mathematical Specification (Derived from `nemochonk_ref.py`)

From `/home/ttuser/work/nemochonk/nemochonk_ref.py:216-286` (which matches `mistral-nemochonk-vllm` `gdp.py:121-139, 792-798, 930-970`):

Per GDP layer (`32` layers total, `H_total = 24` heads, TP=4 -> **`H = 6` heads/chip**), `Dk = 128`, `Dv = 64`, `Nh = 3` (`num_householder = 3`), `conv_kernel = 4`, `norm_eps = 1e-6`:

1. **Projections (stock `ttnn.linear`, HiFi4 + FP32 acc, 11×10 1D-mcast for small `T`):**
   - `wqkvg`: `[T, 3072] -> [T, 4608]/chip` = `q_lin [T, 768] | k_lin [T, 2304] | v_lin [T, 1152] | gate_lin [T, 384]` (FP32)
   - `w_db`: `[T, 3072] -> [T, 64]/chip` = `decay_lin [T, 6]` (cols `0..5`) and `beta_lin [T, 18]` (cols `32..49`) (FP32)
2. **Causal depthwise `conv1d (k=4)` + `SiLU` (`nemochonk_ref.py:203-214`, `236-238`):**
   - Rolling state `conv_q [3, 768]`, `conv_k [3, 2304]`, `conv_v [3, 1152]` (FP32 per chip).
   - For each token `t`: `y[t] = silu(w[0]*buf[0] + w[1]*buf[1] + w[2]*buf[2] + w[3]*x[t])`, then shift `buf = [buf[1], buf[2], x[t]]`.
3. **L2-normalization (`nemochonk_ref.py:244-245`):**
   - `q[t, h, :] = (q_c[t, h, :] / max(||q_c[t, h, :]||_2, 1e-6)) * (1 / sqrt(128))` (`Dk = 128`)
   - `k[t, h, hh, :] = k_c[t, h, hh, :] / max(||k_c[t, h, hh, :]||_2, 1e-6)` for `hh in {0, 1, 2}`
   - `v[t, h, hh, :] = v_c[t, h, hh, :]` (`Dv = 64`)
4. **Decay & beta (`nemochonk_ref.py:249-251`):**
   - `exp_g[t, h] = exp((-exp(A_log[h])) * softplus(decay_lin[t, h] + dt_bias[h]))` (FP32 — decay near `1.0` MUST stay in FP32!)
   - `beta[t, h, hh] = sigmoid(beta_lin[t, h, hh])` (FP32)
5. **3× Householder recurrent state update (`nemochonk_ref.py:258-274`):**
   - State `S[h]` has shape `[128, 64]` in **FP32** (`32 KB/head`, `192 KB/chip`).
   - For each token `t = 0 .. T-1`:
     - **Decay (step 0 only; steps 1, 2 have zero log-decay):** `S[h] = S[h] * exp_g[t, h]`
     - **3 Householder updates (`hh = 0, 1, 2`):**
       - `v_pred = k[t, h, hh] @ S[h]` (`[1, 128] @ [128, 64] -> [1, 64]`, FP32)
       - `delta = beta[t, h, hh] * (v[t, h, hh] - v_pred)` (`[1, 64]`, FP32)
       - `S[h] = S[h] + k[t, h, hh]^T @ delta` (`[128, 1] @ [1, 64] -> [128, 64]`, FP32)
     - **Readout (after `hh = 2` only):**
       - `o[t, h] = q[t, h] @ S[h]` (`[1, 128] @ [128, 64] -> [1, 64]`, FP32)
6. **RMSNormGated + `wo` + `all_reduce` (`nemochonk_ref.py:279-284`):**
   - `gated = o * silu(gate_lin)` -> per-head RMSNorm (`eps = 1e-6`, `o_norm_w [6, 64]`) -> cast once to BF16 -> `wo [384, 3072]` -> `all_reduce_tp`.

---

## 2. Comparison with P150 Fork GDN Kernels & Why NemoChonk Fits 100% in L1 FP32

Reference files inspected in `/home/ttuser/work/upstream/p150-tt-metal` (`835b7db9`):
- `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/compute/recurrent_gated_delta_rule.cpp` (lines 1–250)
- `models/demos/blackhole/qwen36/tt/gdn/batched_recurrent_{reader,compute,writer}.cpp`
- `models/demos/blackhole/qwen36/tt/gdn/batched_recurrent_verify2_{reader,writer}.cpp`

| Aspect | P150 Qwen4-35B-A3B (`1` chip) | NemoChonk-Nano-95B (`4` chips, TP=4) |
|---|---|---|
| Local heads per chip | `32` value heads | **`6` heads** (`24 / 4`) |
| State shape per head | `[128, 128]` = `32 KB` BF16 | **`[128, 64]` = `32 KB` FP32** (8 FP32 tiles!) |
| Householder steps `Nh` | `1` | **`3`** |
| Cores used | `32` cores (or batched jobs) | **`6` cores (`(0,0)..(5,0)`, 1 core per head, rectangular `6×1` grid)** |
| State precision | BF16 in DRAM, FP32 SFPU update (`ew_decay_add_sfpu`), 1 rounding/step | **True 32-bit IEEE FP32 in DRAM AND L1** (ZERO state rounding!) |
| Verify `M > 1` state reuse | L1 CB 11 handoff between step 1 & step 2 | **State `S` stays in L1 across ALL `T` steps** (`T = 1, 2, 4` or `C = 256..2048`)! |

**Critical P150 numerical traps avoided (P150 notes §8.1–8.2):**
1. **No FPU add into BF16:** All `S *= exp_g` and `S += upd` run in **FP32 SFPU** (`mul_binary_tile` / `add_binary_tile` with `fp32_dest_acc_en=True`, `DataFormat::Float32` CBs), never Blackhole FPU `ELWADD` into BF16 (which rounds away from zero).
2. **Decay near `1.0` stays in FP32:** `exp_g` is computed and stored in FP32 (`softplus` + `mul` + `exp` in FP32 SFPU, `fast_and_approximate_mode=False`), never truncated to BF16.
3. **Bit-exact multi-row verify & chunked prefill:** Because `T = 1` (decode), `T = 2, 4` (MTP verify), and `T = C` (K3 chunked prefill) all execute the **identical** per-step loop on L1-resident FP32 `S` in the exact same arithmetic order, `verify(M)` vs `M × decode(1)` and `prefill(C)` vs `C × decode(1)` are **bit-for-bit identical (`max_abs = 0.0`)** by construction!

---

## 3. Kernel Architecture (`nemochonk_gdp_step` — Unified K2 + K3)

We split the fused GDP core into **two clean `ttnn.generic_op` kernels** (both running on the same rectangular `6×1` core grid `(0,0)..(5,0)`, 1 core per local head `h = 0..5`, zero host round-trips, zero device allocations):

### 3.1 Kernel A: `nemochonk_gdp_conv_silu` (Fused Causal Conv1d `k=4` + SiLU + L2-Norm + Decay/Beta)
Wait — or even simpler: keep `conv1d + SiLU` in **FP32 on the 6 cores** inside a dedicated 1-launch kernel (or right inside the reader/compute of `nemochonk_gdp_step`)!
Let's compare complexity vs launch count:
- **Option 1 (Cleanest, lowest hang risk — 2 small kernels or 1 unified kernel):**
  - **Kernel 1 (`nemochonk_gdp_recurrence`):** Takes pre-normalized `q_n [1, H, T, 128]` FP32, `k_n [1, H, T*3, 128]` FP32, `v [1, H, T*3, 64]` FP32, `exp_g [1, H, T, 1]` FP32, `beta [1, H, T*3, 1]` FP32, `S [1, H, 128, 64]` FP32 -> updates `S` in-place (plus optional `snap_S[0..T-2]` when `T in {2, 4}` and `save_snaps=1`) and writes `o [1, H, T, 64]` FP32!
  - **Kernel 2 (`nemochonk_gdp_conv_prep`):** Takes `qkvg [1, 1, T, 4608]` FP32, `db [1, 1, T, 64]` FP32, rolling `conv_{q,k,v}` (`[3, 768/2304/1152]` FP32) + `conv_w`, `neg_exp_A`, `dt_bias` -> updates rolling `conv_{q,k,v}` (plus optional `snap_conv[0..T-2]` for verify rollback!) and outputs `q_n`, `k_n`, `v`, `exp_g`, `beta` directly in the exact `[1, H, ...]` FP32 layout consumed by Kernel 1!
  - **Why splitting into 2 tiny, single-responsibility kernels is strictly better:**
    1. **Kernel 1 (`nemochonk_gdp_recurrence`)** is the entire inner loop (`~120` lines of TRISC C++: `decay -> 3× (v_pred, delta, upd, S+=upd) -> o = q@S`), eliminates **~55 stock launches/layer** (`1,760` launches/step), keeps `S` in L1 across all `T` steps, and works identically for `T=1`, `T=2/4`, and `T=C` (`1024/2048`)!
    2. **Kernel 2 (`nemochonk_gdp_conv_prep`)** is a pure elementwise/1D BRISC+SFPU kernel (`~100` lines), eliminates the remaining **~30 stock launches/layer** (`960` launches/step) AND replaces host-CPU `_conv1d_cpu` for K3 prefill!
    3. Each kernel can be unit-tested independently at tiny dims (30s deadline) against `nemochonk_ref.py` before combining!

### 3.2 Exact CB Layout & L1 Footprint of Kernel 1 (`nemochonk_gdp_recurrence`)

Per core `h in 0..5` (all CBs `DataFormat::Float32`, tile size `4096 B`):
- `cb_S_in` (CB 0): `8` tiles (`32 KB`) — read ONCE from DRAM `state.S[h]` before `t = 0`
- `cb_q` (CB 1): `4` tiles (`16 KB`, double-buffered -> `8` tiles = `32 KB`) — `q_n[t, h]` (`[1, 128]` in row 0 of 4 tiles)
- `cb_k` (CB 2): `12` tiles (`48 KB`) — `k_n[t, h, 0..2]` (`3 × 4` tiles, each `[1, 128]` in row 0)
- `cb_v` (CB 3): `6` tiles (`24 KB`) — `v[t, h, 0..2]` (`3 × 2` tiles, each `[1, 64]` in row 0)
- `cb_g` (CB 4): `1` tile (`4 KB`) — `exp_g[t, h]` broadcast scalar (or element `[0,0]` broadcast via `unary_bcast<SCALAR>`)
- `cb_beta` (CB 5): `3` tiles (`12 KB`) — `beta[t, h, 0..2]` (each element `[0,0]` broadcast)
- `cb_S_a` / `cb_S_b` (CB 16, CB 17): `8` tiles each (`32 KB × 2 = 64 KB`) — ping-pong L1 state `S` across steps and Householder iterations
- `cb_vpred` (CB 18): `2` tiles (`8 KB`) — `k_hh @ S`
- `cb_delta` (CB 19): `2` tiles (`8 KB`) — `beta_hh * (v_hh - v_pred)`
- `cb_kt` (CB 20): `4` tiles (`16 KB`) — `transpose(k_hh)` (`[128, 1]` in col 0 of 4 tiles)
- `cb_upd` (CB 21): `8` tiles (`32 KB`) — `k_hh^T @ delta` (`[128, 64]`)
- `cb_out` (CB 24): `2` tiles (`8 KB`, double-buffered -> `4` tiles = `16 KB`) — `o[t, h]` streamed to DRAM/L1 output
- `cb_S_out` (CB 25): `8` tiles (`32 KB`) — final `S` (and optional snapshots `t = 0..T-2` when `save_snaps == 1`) streamed to DRAM

**Total L1 per core:** `~292 KB` (less than 20% of Blackhole's `1.5 MB` L1!).
**Compute config:** `MathFidelity::HiFi4`, `fp32_dest_acc_en = true`, `math_approx_mode = false`, `UnpackToDestMode::UnpackToDestFp32` for all FP32 SFPU CBs (`cb_S_a`, `cb_S_b`, `cb_g`, `cb_beta`, `cb_v`, `cb_vpred`, `cb_delta`, `cb_upd`).

### 3.3 Expected Performance (Analytical Estimate — To Be Measured)

- **Plain `M=1` decode (32 GDP layers):**
  - Stock GDP recurrence + conv1d: `~27.2 ms` (`~850 µs/layer`).
  - Fused K2: `~25–40 µs/layer × 32 = ~0.8–1.3 ms` (**saving `~26 ms/step`**!).
  - Full 95B plain `M=1` step: `53.8 ms -> ~28 ms` (**`~35–37 tok/s` plain greedy!**).
- **MTP Verify (`M=2, M=4`):**
  - Stock GDP verify overhead: `~27 ms/row`.
  - Fused K2 verify overhead: `~0.5–1.0 ms/row` (state `S` stays in L1 across all `M` rows!).
  - `K=1 (M=2)`: `~31 ms/cyc` + `5.4 ms` MTP = `~36.5 ms/cyc` -> **`~48+ tok/s` greedy**!
  - `K=3 (M=4)`: `~36 ms/cyc` + `16.3 ms` MTP = `~52.3 ms/cyc` -> **`~55–62 tok/s` sampled**!
- **K3 Chunked Prefill (`1K / 8K / 32K`):**
  - Host CPU GDP recurrence today: `13.02 s` (`75.8%`) at `1K`, `106.11 s` (`66.5%`) at `8K`.
  - Device K3 (`~15 µs/tok/layer × 32 = ~0.48 ms/tok`): **`~0.5 s` at `1K`** (`26×` faster!), **`~3.9 s` at `8K`** (`27×` faster!).
  - Total `1K` prefill drops from `17.16 s (59.7 tok/s)` to **`~4.5 s (~225+ tok/s)`** (then bounded by K1 MoE `1.93 s` + GDP/DSA projections!).

---

## 4. Staged Verification Protocol (No Shortcuts)

Every stage is a separate run with its own internal `DeviceSession` deadline, `TraceAllocationAuditor` (`max_dram_delta = 0, max_l1_delta = 0`), and a post-run 4-chip dispatch ping:

1. **K2.1 (Tiny, 1 chip, 1 layer, `H=2, Dk=64, Dv=64, Nh=3`, 30 s deadline):**
   - `T = 1`, `T = 2` (verify == `2× T=1`, `max_abs = 0.0`), `T = 4` (verify == `4× T=1`, `max_abs = 0.0`), `T = 32` (K3 chunk == `32× T=1`, `max_abs = 0.0`), vs PyTorch FP32 reference (`PCC >= 0.999999`), zero-alloc audit, dispatch ping.
2. **K2.2 (Real dims `H=6, Dk=128, Dv=64, Nh=3`, 1 chip, `layers.0`):**
   - `T = 1, 2, 4, 256` vs `nemochonk_ref.py` (`PCC >= 0.999999`), `8,192`-token single-layer drift gate (`S PCC >= 0.999999` flat, zero NaN/Inf), traced `µs/layer`, zero-alloc audit, dispatch ping.
3. **K2.3 (4 chips, `layers.0`, full `H=24` TP=4):**
   - Full `GDPLayerTT` with `wqkvg`, `w_db`, K2, `o_norm`, `wo + all_reduce`; `T = 1, 2, 4` vs `nemochonk_ref.py`, zero-alloc audit, dispatch ping.
4. **K2.4 (Full 95B model on 4 chips):**
   - Full-model floor (`PCC >= 0.9990`, routing `>= 279/280`), 4 prompts × 128 teacher-forced tokens with per-layer routing, 4/4 model-card prompts to EOS, traced vs untraced equality, `8,192`-token full-stack drift gate.
   - Multi-row verify `M=2, M=4` bit-exact (`max_abs = 0.0` on full-vocab logits) + rollback exact (`max_abs = 0.0`) + full MTP table (`K = 1, 2, 3`, greedy & sampled) + new measured plain-step budget.
5. **K3 (Device-side chunked prefill on 4 chips):**
   - State `S` & conv buffers at chunk end vs sequential K2 decode, prefill -> decode handoff at `256, 1K, 8K` (logits + next 64 teacher-forced tokens), `2,504`-token benign needle (`ORBITAL-VELVET-9412`).
   - Prefill `tok/s` at `1K / 8K / 32K` with per-layer-type share and new bottleneck analysis.
6. **Server + Server-Path Benchmark (Step 6b):**
   - Run through `server/start_server.sh` + `bench_server.py` (with K1 + K2 + K3 + MTP + prefix reuse).
