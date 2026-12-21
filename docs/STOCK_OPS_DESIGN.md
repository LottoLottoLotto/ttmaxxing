# NemoChonk-Nano-95B — Zero-Custom-Kernel (Stock-`ttnn`-Ops-Only) Bring-Up Design

**Principle (from [glimmer-tt/HANGS.md](file:///home/ttuser/work/glimmer-tt/HANGS.md)):** Stock `ttnn` ops produced **0 hangs** across all Glimmer bring-up, 200-request soak, and 131K runs; custom `generic_op` kernels hung on first mesh test. Therefore, **NemoChonk N2–N3 reach full end-to-end correctness using 100% stock `ttnn` ops and zero custom kernels.**

---

## 1. `gdp` Recurrent Layer (`num_householder = 3`, `32` layers)
- **Sharding (`TP=4`):** `n_qk_heads = 24`, `n_v_heads = 24` → **`6` heads/chip** (`qk_head_dim=128`, `v_head_dim=64`).
- **Projections:** `wq [3072, 768]`, `wk [3072, 2304]`, `wv [3072, 1152]`, `w_beta [3072, 18]`, `w_decay [3072, 6]`, `wo_gate [3072, 384]`, `wo [384, 3072]` via stock `ttnn.linear` (`BF16`, `11×10` 1D-mcast).
- **Depthwise `conv1d` (`k = 4`):** Maintain 4-slot rolling state `[1, 1, 4, C_local]` in BF16; compute `sum_{t=0..3} w_conv[t] * state[t]` with 4 stock `ttnn.mul` + `ttnn.add` + slice shift (zero custom conv1d kernel).
- **Decay (`softplus`, FP32):** `g = ttnn.neg(ttnn.mul(exp_A_log_fp32, ttnn.softplus(ttnn.add(decay_fp32, dt_bias_fp32))))`, `exp_g = ttnn.exp(g, fast_and_approximate_mode=False)` — all **FP32**.
- **3 Householder state updates (`S [1, 6, 128, 64]` in **FP32**, `192 KiB/layer`):**
  1. `S = ttnn.mul(S, exp_g)` (step 0 only; steps 1–2 have zero log-decay per `gdp.py:137-138`).
  2. For `h in (0, 1, 2)`:
     - `v_pred = ttnn.matmul(k_h, S, compute_kernel_config=fp32_cfg)` (`[1, 6, 1, 128] @ [1, 6, 128, 64] -> [1, 6, 1, 64]`, **FP32**).
     - `err = ttnn.sub(v_h, v_pred)` (FP32); `delta = ttnn.mul(beta_h, err)` (FP32).
     - `S = ttnn.add(S, ttnn.matmul(k_h_T, delta, compute_kernel_config=fp32_cfg))` (**FP32** — never BF16 `ELWADD`!).
  3. Readout (step 2 only): `o = ttnn.matmul(q, S, compute_kernel_config=fp32_cfg)` → stock `exact_rmsnorm(o, o_norm)` × `ttnn.silu(gate)` → `wo` → `ttnn.all_reduce`.
- **K10 gate:** Verify sequential decode vs prefill over `>= 4,096` tokens on 1 `gdp` layer before full-stack N3.

## 2. `dsa` Sparse Attention & Top-2048 Indexer (`8` layers)
- **Sharding (`TP=4`):** `n_heads = 16` → `4` Q heads/chip (`head_dim = 256`, `nope`); `n_kv_heads = 1` replicated across 4 chips.
- **Short/medium bring-up (`T <= 2048`):** All tokens `0..T-1` lie inside `topk = 2048`, so sparse MQA is **mathematically identical** to stock `ttnn.transformer.paged_scaled_dot_product_attention_decode` (no RoPE, `scale = 1/sqrt(256)`, `fp32_dest_acc_en=True`).
- **Long context (`T > 2048`):**
  1. Indexer projections (`wq_b`, `wk`, `weights_proj`) via stock `ttnn.linear`; `k_norm` / `q_input_norm` via stock `ttnn.layer_norm`; indexer K-cache updated via `paged_update_cache`.
  2. Score `s = ttnn.matmul(q_idx, k_idx_T)` → `ttnn.relu(s)` → weighted sum over 4 indexer heads (`weights_proj`) → read back `T` BF16 scores (`256 KB` at 131K, `< 0.5 ms`) to host `torch.topk(2048)` (zero custom radix-topk kernel!).
  3. Gather the 2048 selected `[K | V]` rows via stock `ttnn.embedding` (or `ttnn.gather`) into a `[1, 1, 2048, 256]` buffer and run stock `ttnn.transformer.scaled_dot_product_attention`.

## 3. `shortcut_moe` (Clamped Squared-ReLU + Score-Space Sigmoid Routing, `28` layers)
- **Router (`moe.py:50-100`):** `logits = ttnn.linear(x, gate_w)` (`[1, 1, 1, 512]` FP32) → read back `512` floats (`2 KB`, `< 0.05 ms`) to host for exact FP32 `keys = sigmoid(logits) + router_biases`, `topk_ids = topk(keys, 10)`, `weights = sigmoid(logits[topk_ids]) / sum(...) * 3.16`. Guarantees 100% routing parity with the reference without any custom topk kernel.
- **Latent bottleneck:** `z = exact_rmsnorm(ttnn.linear(x, routed_expert_down_proj), routed_expert_norm)` (`[1, 1, 1, 768]`, replicated).
- **Clamped squared-ReLU (`mlp.py:32-38`):** 5 stock ops: `t = ttnn.mul(h, 1.0/16.0)` → `t = ttnn.tanh(t, fast_and_approximate_mode=False)` → `t = ttnn.mul(t, 16.0)` → `t = ttnn.relu(t)` → `t = ttnn.square(t)`.
- **Shared expert:** `w1 [3072, 1024]`/chip → clamped squared-ReLU → `w2 [1024, 3072]`/chip; summed with routed output before one `ttnn.all_reduce`.

## 4. Expert Gather Over 512 Experts (`28` layers)
- **Sharding (`TP=4` across `expert_hidden_dim = 4096` → `1024`/chip!):**
  - Every chip stores all `512` experts sliced 4 ways (`w1[e]: [768, 1024]`, `w2[e]: [1024, 768]` in **BFP8_B** — 100% bit-exact from MXFP4, `22.31 GiB/chip` total for all 28 main layers!).
  - **Why `TP=4` beats `EP=4` for stock-ops bring-up:** All 4 chips execute the **exact same 10 selected expert IDs** in lockstep (zero dynamic load imbalance, zero token all-to-all dispatch, 100% SPMD!).
  - For each of the 10 selected experts `e` (`k = 0..9`): `h = ttnn.linear(z, w1[e])` → clamped squared-ReLU → `y_k = ttnn.linear(h, w2[e])` → accumulate `acc = ttnn.add(acc, ttnn.mul(y_k, weight_k))` (FP32) → one `ttnn.all_reduce(acc)` on `[1, 1, 1, 768]` → `routed_expert_up_proj [768, 3072]`.
  - **Zero custom gather kernels** (just Python-indexed pre-allocated DRAM BFP8 tensors for untraced bring-up; once N3 passes, trace via indexed DRAM offset or `ttnn.embedding`-style lookup).

## 5. `wide_residual` (`num_residuals = 3`)
- Maintain 3 **FP32** residual stream tensors `[r0, r1, r2]`, each `[1, 1, M, 3072]`.
- Pre-compute the scalar read/write/retention coefficients from the 3-element `read_logit`, `write_logit`, `retention_logit` vectors on host at model load (they are fixed learned parameters, not input-dependent!).
- **Read:** `mix = r0 * c0 + r1 * c1 + r2 * c2` (3 stock `ttnn.mul` + 2 `ttnn.add` in **FP32**).
- **Write:** `r_i = r_i * ret_i + branch_out * w_i` for `i = 0, 1, 2` (stock `ttnn.mul` + `ttnn.add` in **FP32**).
- **Zero custom kernels, 100% FP32 residual arithmetic.**
