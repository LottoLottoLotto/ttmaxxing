# Q4 Design & Honest Compute-Cost Analysis: Min-MSE + Kronecker-Factored GPTQ + GSQ Refinement (`arm2f_kf_plus_gsq`)

**Date:** 2026-12-20
**Status:** Calibration corpus `quant/cal_corpus_v1.json` frozen & hashed; card-accelerated Hessian capture script ready.

---

## 1. What Q4 Buys on NemoChonk-Nano-95B (Honest Accounting)

Unlike Qwen4-35B-A3B on a single P150 (where BFP4 experts were required just to fit the model in 32 GiB), NemoChonk's 90.19B routed experts are natively MXFP4 and **already fit losslessly in exact `BFP8_B`** across our 4× Blackhole chips (`22.31 GiB/chip` of `31.83 GiB/chip` usable, leaving `~3.3 GiB/chip` free). Therefore, on this box:

1. **Routed Experts `BFP8_B -> BFP4_B` (Q4 main target):**
   - **Memory lever (primary):** `22.31 GiB/chip -> 11.81 GiB/chip` = **`10.50 GiB/chip` freed (`42.0 GiB` total across 4 chips)** — triples free DRAM headroom (`~3.3 -> ~13.8 GiB/chip`), unlocking long-context KV caches (`128K+`) and high-batch concurrency.
   - **Decode speed lever (modest):** In `M=1` decode, `k1_experts` streams only `10` active experts per layer (`16.7 MB/layer/chip` @ `314 GB/s` = `53.15 us/layer × 28 = 1.49 ms/tok`). Halving expert bytes to `BFP4_B` (`8.85 MB/layer/chip`) saves **`~0.60–0.70 ms/tok`** (`16.97 ms -> ~16.3 ms` = `~61.3 tok/s` plain).
   - **Prefill lever:** Halves `grouped_experts` DRAM streaming across all 512 experts per chunk (`5.74 ms -> ~3.0 ms/layer` at `C=2048`).
2. **Non-Expert `BFP8_B` Error Compensation (`router_gate`, `gdp_wo`, `latent_proj` — cheap Q4 target):**
   - Our Stage 1.2 / 1.2b results showed that keeping `router_gate` + `gdp_wo` in BF16 (variant `(f)`) recovered `+1.57%` on-card routing over `(h)` at a cost of only `+0.19 ms/tok`.
   - Applying GPTQ/Cholesky error compensation onto the `BFP8_B` grid for those **116 non-expert matrices** (`28 router_gate`, `28 down_proj`, `28 up_proj`, `32 gdp_wo`) takes **`< 30 seconds` on CPU** and tests whether we can recover `(f)`'s routing quality at `(h)`'s full `16.78 ms` speed.

---

## 2. Calibration Corpus (`quant/cal_corpus_v1.json`)

- **Size:** `256` sequences × `512` tokens = **`131,072` tokens** across **7 balanced domains** (`chat_instruct: 36`, `code: 38`, `creative_prose: 36`, `math_stem: 36`, `qa_factual: 36`, `structured_json_sql: 36`, `technical_docs: 38`).
- **Hash:** `sha256=5f3606b73af69c5ffa0037d32e3f847d820416b3024f23d58a5825cfeb4c1110`.
- **Disjointness:** Exhaustively verified **`0` overlapping 16-token n-grams** against BOTH `eval_set_v1.json` and `eval_set_v2.json` (`14,206` forbidden 16-grams checked).
- **Expected Expert Coverage:** `131,072 tokens × 10 active experts/token = 1,310,720 selections/layer` across `512` experts -> **mean `2,560` tokens/expert** (exact per-layer min/p10/median/mean/cold histogram recorded during capture).
- **Cold-Expert Fallback:** Any routed expert with `< 64` tokens (for `w1`, `K=768`) or `< 128` tokens (for `w2`, `K=1024/shard`) falls back cleanly to **plain min-MSE `BFP4_B` rounding** (`21.11 dB` SQNR, `82.06%` element-exact) rather than inverting a rank-deficient Hessian; intermediate counts use adaptive ridge damping `lambda = damp * trace(H) / K * max(1, K / count)`.

---

## 3. Honest Compute-Cost & Card-Acceleration Budget (No GPU on This Box)

| Phase | CPU-Only (`nemochonk_ref.py`, 10T, `~6.5 tok/s`) | 4× Blackhole Card-Accelerated (`prefill_chunked`, `~800 tok/s`) | Recommendation |
|---|---:|---:|---|
| **A. Activation / Hessian Capture (`131,072` tokens)** | **`~5.6 hours`** (`131K / 6.5 tok/s`) | **`~3–5 minutes`** (`131K / 800 tok/s`, accumulating FP64 `X^T X` on host per `C=512` chunk!) | **Use 4× Blackhole cards** (release-precision prefill, `~100×` faster!) |
| **B. Non-Expert BFP8 GPTQ Solve (`116` matrices: `router_gate`, `gdp_wo`, `latent_proj`)** | **`< 30 seconds`** (116 Cholesky solves on 10T) | N/A (CPU already instant) | **Run immediately on CPU** |
| **C. Routed-Expert `w1` BFP4 GPTQ+GSQ (`14,336 × [4096, 768]`, `H: 768×768`)** | **`~8–10 minutes`** (`~35 ms/expert` on 10T) | N/A | **CPU** |
| **D. Routed-Expert `w2` BFP4 GPTQ+GSQ (`14,336 × 4 × [768, 1024]` TP-sharded `H: 1024×1024`)** | **`~20–25 minutes`** (`~90 ms/expert` on 10T) | N/A | **CPU** |
| **Total End-to-End Q4 Pipeline** | `~6.2 hours` | **`~35–40 minutes`** | **Card capture + CPU solve** |

---

## 4. Exact Algorithm (`arm2f_kf_plus_gsq`, adapted from `calib2__CALIB2_REPORT.md:16,120`)

Because TT `BFP4_B` / `BFP8_B` shares one 8-bit exponent per 16-element block along `dim=0` (`N_out`, i.e., **across 16 output rows** for a fixed input column `j`!), GPTQ column-by-column error compensation aligns **naturally** with the TT block axis:
1. **Input Hessian `H = (1/N) X^T X + lambda * I`** (`[K_in, K_in]`, FP64 Cholesky `H^-1 = L L^T`).
2. **Min-MSE Shared Exponent per 16-Row Block (`dim=0`)**: For each column `j` (or block of 16 columns) and each 16-row group along `N_out`, search `exp in {max_exp - 2, max_exp - 1, max_exp, max_exp + 1}` minimizing weighted squared error `|| (W_blk - Q_blk) ||^2` (or Kronecker output-weighted error `tr(G_out (W-Q)(W-Q)^T)`).
3. **GPTQ Column-Block Error Propagation**: After quantizing column `j` to `Q[:, j]`, propagate residual error `E = (W[:, j] - Q[:, j]) / H^-1[j, j]` to remaining unquantized columns `W[:, j+1:] -= E @ H^-1[j, j+1:]` (standard block-128 lazy batch update).
4. **GSQ Coordinate Refinement (1–2 passes)**: Holding the block-16 shared exponents fixed (or re-testing `±1`), test integer mantissa nudges `q_ij ± 1` that strictly reduce the Hessian-weighted objective `tr((W_orig - Q) H (W_orig - Q)^T)`.
5. **Evaluation:** Evaluate on held-out `eval_set_v1` (and `eval_set_v2`) against plain min-MSE `BFP4_B` (`q1_bfp4_minmse`) and release `ref_fp32` / `ref_bf16_iface`.
