# NemoChonk-Nano-95B Fusion & High-Speed Design (D1 / D2 / D3 / D4 / P1)

## 1. Current Launch & Time Budget (`M=1` Plain Decode, `raw/k2_4_step_budget.json`)

Measured plain `M=1` step today: **`43.70 ms` (`22.8 tok/s`)**, vs pure weight-streaming floor `~3.5 ms`. Total launches today: **`~4,360` launches/step** (almost all stock glue ops between our 3 custom kernels).

| Component | Count | Launches/layer (today) | Total launches (today) | Measured ms (today) | Target launches | Projected ms | Main lever |
|---|---:|---:|---:|---:|---:|---:|---|
| `wide_read_rmsnorm` | 101 | 13 | 1,313 | **11.85 ms** (27.1%) | **73** (fused w/ write) | **1.10 ms** | **D2:** Fused `wide_write_read_rmsnorm` (FP32, 16 cores) |
| `wide_write` | 72 | 9 | 648 | **5.30 ms** (12.1%) | *(folded into D2)* | *(in D2)* | **D2:** Folded into `wide_write_read_rmsnorm` |
| `gdp_32L` | 32 | ~46 | ~1,472 | **12.34 ms** (28.2%) | **192** (6/L) | **4.80 ms** | **D3:** Fold L2-norm into K2-Conv; fold decay/beta/gate-norm into K2-Rec; `1L` CCL |
| `moe_k1_28L` | 28 | ~23 | ~644 | **8.52 ms** (19.5%) | **280** (10/L) | **5.20 ms** | **D3:** Fused `clamped_relu2`, `routed_norm_768`, fold `sigmoid+bias` into K1-Router, `1L` CCL |
| `embed + lm_head + argmax` | 1 | ~15 | ~15 | **4.35 ms** (10.0%) | **6** | **1.20 ms** | **D4 (K4):** On-device argmax (32 B D2H) & exact `min_p` sampler |
| `dsa_8L` | 8 | ~28 | ~224 | **2.00 ms** (4.6%) | ~224 | **2.00 ms** | Keep stock FP32 MQA (`1L` CCL) |
| `dense_4L` | 4 | ~11 | ~44 | **0.69 ms** (1.6%) | **20** | **0.50 ms** | Fused `clamped_relu2` + `1L` CCL |
| **Total** | **72 sub** | — | **~4,360** | **43.70 ms** (`22.8 t/s`) | **~795** (`-82%`) | **~14.8 ms (`~67 t/s`)** | **Target: `<= 20 ms` (`>= 50 t/s`)** |

*MTP projection after D2–D4:* Plain `~15 ms`, `M=4` verify `~26–28 ms`, 3× draft `~9 ms` -> `~35–37 ms/cycle` -> **`~75–90+ tok/s` greedy** (`2.7–3.0 tok/cyc`), **`~60–75 tok/s` sampled** (`2.3–2.7 tok/cyc`).

---

## 2. Kernel Designs & L1 Residency

### D2 — Fused Wide-Residual `wide_read_rmsnorm` & `wide_write_read_rmsnorm` (Target: `-16 ms`)
- **Math (exact FP32 throughout, BF16 normed output):**
  - `wide_write` (when fused): `S[i] = S[i] * ret[i] + delta * w[i]` for `i in {0, 1, 2}` (in-place update of the 3 FP32 residual streams `[1, 1, M, 3072]`).
  - `wide_read_rmsnorm`: `x = r0*S[0] + r1*S[1] + r2*S[2]`; `inv_rms = rsqrt(mean(x^2) + 1e-5)`; `out_bf16 = (x * inv_rms) * norm_w`.
  - For pre-mixer blocks followed by Shortcut MoE (28 blocks): compute **both** `attn_in` and `shortcut_in` in ONE pass over the 3 streams (saving 28 extra reads of `S[0..2]`)!
- **Core layout (modeled on P150 `hc_combine_rmsnorm_kernel.cpp`):**
  - 16 cores `(0,0)..(15,0)` (or 32 cores `(0,0)..(7,3)`): each core owns `96 / 16 = 6` FP32 tiles (`192` cols) of `S[0..2]`, `delta`, and `norm_w`.
  - Each core computes local partial `sum(x^2)` across its 6 tiles in 32-bit IEEE FP32 (`UnpackToDestFp32`), NOC-writes 1 scalar tile to reducer core `(0,0)`, reducer sums 16 partials + `rsqrt(sum / 3072 + 1e-5)` in FP32 and NOC-multicasts `inv_rms` back to all 16 cores, which scale + multiply by `norm_w` + pack BF16 to L1!
  - Works identically for `M = 1, 2, 4` (rows `0..M-1` packed in tile rows `0..M-1`, bit-exact across `M=1, 2, 4`!).
  - **L1 residency:** All 3 streams (`3 × 96 × 4 KB = 1.125 MB` across 110 cores = `10 KB/core`) stay in L1!

### D3 — Fold Glue Around K2 (GDP) & K1 (MoE) + `num_links=1` Small CCL (Target: `-10.8 ms`)
1. **Small-payload CCL (`num_links=1`):** Per `PLACEMENT_STUDY.md` Part A.3, `6–256 KB` `all_reduce` is `2–4 µs` faster with `num_links=1` than `num_links=2` (~0.4 ms across 100 reductions).
2. **GDP K2-Pre / K2-Post fusion (`12.34 ms -> ~4.8 ms`):**
   - Fold **L2-normalize (`q_n`, `k_n`, `eps=1e-6`, `q_scale=1/sqrt(128)`)** directly into `nemochonk_gdp_conv_compute.cpp` (each head's `q` [4 tiles] and `k[0..2]` [12 tiles] are ALREADY in L1 on the head's single core!). Eliminates 12 stock ops/layer = 384 launches!
   - Fold **`exp_g` (`softplus + mul + exp`) + `beta` (`sigmoid`)** into `nemochonk_gdp_reader/compute.cpp` (reading `db` directly). Eliminates 12 stock ops/layer = 384 launches!
   - Fold **`silu(gate) * o` + per-head `o_norm` (BF16 out)** into `nemochonk_gdp_compute/writer.cpp`. Eliminates 15 stock ops/layer = 480 launches!
   - Result: 6 launches/layer (`wqkvg`, `w_db`, `K2-Conv+L2`, `K2-Rec+Decay+GateNorm`, `wo`, `all_reduce(1L)`).
3. **MoE K1 glue fusion (`8.52 ms -> ~5.2 ms`):**
   - Single-launch fused `clamped_relu2` (replaces 4 stock ops × 32 FFN layers = 128 launches).
   - Fold `sigmoid + add(bias)` into `K1-Router` (replaces 2 stock ops × 28 layers = 56 launches).
   - Single-launch fused `routed_expert_norm_768` (8 cores × 3 tiles = 24 tiles, FP32 -> BF16; replaces 8 stock ops × 28 layers = 224 launches).

### D4 — K4 On-Device Argmax & Exact `min_p` Sampler (Target: `-3.2 ms` greedy, `-11 ms` sampled)
- **Argmax (`~20 µs`):** 16 cores per chip scan `65,536` FP32 logits (`2,048` tiles = `128` tiles/core), reduce to `(max_val, local_idx)` on core `(0,0)`. Host reads 4 `(val, idx)` pairs (`32 bytes`!) and takes global argmax in `< 1 µs`.
- **Exact `min_p` sampler (matching `nemochonk_ref.py` / `spec_sample.py`):**
  - On-device global max (`all_gather` or 4-scalar D2H + H2D), on-device `exp((x - max)/T)` + threshold `p >= min_p * p_max` + Gumbel-max / CDF draw, gated by our CPU distribution test with planted bugs before any card use.

### P1 — Prefill `>= 1,000 tok/s` at 8K (Currently `191.5 tok/s`)
- **Current 8K bottleneck (`42.77 s`):** `dsa_8 = 23.53 s (55%, host CPU!)`, `moe_28 = 18.24 s (43%, K1 rows=8)`, `gdp_k3 = 0.45 s`, `wide_norm = 0.30 s`.
- **P1(a) Stock-op on-device DSA prefill (8 layers):**
  - Dense causal (`pos1 <= 2048`): `q [1, 4, C, 256] @ k^T [1, 1, 256, pos1]` via `ttnn.matmul` (`HiFi4`, `fp32_dest_acc_en=True`) + causal mask + `ttnn.softmax` + `@ v` — **zero `to_torch`!** Estimated `~0.15 s/layer × 8 = ~1.2 s` at 8K (vs `23.5 s` on host!).
  - Sparse top-2048 (`pos1 > 2048`): on-device indexer `ReLU(iq @ ik^T) * iw` -> top-2048 gather on device (or tiled block-sparse), writing directly to paged KV cache.
- **P1(b) Wider K1 prefill rows (`rows=32` or `64`):** Cuts K1 launches by 4–8× and increases per-expert token reuse across the chunk (`18.24 s -> ~4.5–5.5 s`).
- **Layout note (TP=4 vs DP):** Single-stream decode stays **TP=4** (pipeline adds latency, zero speedup). For **2–4 concurrent sequences or bulk prefill**, TP=4 keeps all 95B weights resident (`~28 GiB/chip` used of `31 GiB/chip` allocatable — a single chip cannot hold 95B, so DP across chips is impossible without offloading; TP=4 with continuous batching / multi-row verify is the only resident layout).
