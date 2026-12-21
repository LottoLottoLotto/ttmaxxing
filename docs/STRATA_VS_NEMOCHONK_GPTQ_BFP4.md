# Comparison: Strata TT Block-Aligned GPTQ-BFP4 vs NemoChonk Expert GPTQ-BFP4

**Date:** 2026-12-21 | **Status:** CPU-only analysis (1-page comparison)
**Sources:**
- Strata TT (`strata-fnx`): `/home/ttuser/work/upstream/strata-fnx/tt/CONTRACT.md:310-321` and `tt/fnx/quant/methods.py:1-200` (`gptq`, `gptq_rows`, `blockq`, `block_step`).
- NemoChonk (`nemochonk`): `quant/q4_gptq_gsq.py:135-250`, `quant/Q4_DESIGN_AND_COST.md`, `quant/q4_experts_diagnosis.json`.

---

## 1. Side-by-Side Comparison

| Dimension | Strata TT (`strata-fnx` Qwen3.8 / IQ3_S) | NemoChonk (`quant/q4_gptq_gsq.py`) | Same or Different? |
|---|---|---|---|
| **Source weights** | **Non-MXFP4 continuous/high-bit weights** (BF16/FP16 or IQ3_S dequantized to float) -> quantized to `BFP4_B`. | **Already natively MXFP4** (`E2M1` + `UE8M0` per 32) -> re-gridded to TT `BFP4_B` (`3`-bit mantissa + `8`-bit exp per 16). | **DIFFERENT (critical).** Re-gridding already-4-bit MXFP4 onto an incompatible block-16 grid compounds quantization noise (`82.06%` exact, `21.1 dB` plain). |
| **BFP4 block axis & layout** | **Two solvers:** (1) `gptq()` (`methods.py:86-124`) for `W.T = [in, out]` (blocks of 16 along `out`, whole blocks per input col `j`, standard act-order); (2) `gptq_rows()` (`methods.py:147-198`) for `W = [out, in]` held un-transposed (blocks of 16 along `in`, `group_order` over whole 16-col blocks, exponent fixed at `j % 16 == 0`). | `gptq_gsq_bfp()` (`q4_gptq_gsq.py:135-250`) quantizes `W = [N_out, K_in]` with blocks of 16 along `dim=0` (`N_out`, matching `ttnn` `W.T` layout), column-by-column in `actorder` with block-128 lazy updates and optional GSQ sweeps. | **SAME block alignment** as Strata's `gptq()` (both align block-16 along `out`, so every column `j` quantizes whole BFP4 blocks without cross-column exponent coupling!). |
| **Exponent search (`clips`)** | `CLIPS["bfp4"] = (-1, 0, 1, 2)` (`E_max - c`, `c=-1` allows saturating max to round up). | `{max_exp - 2, max_exp - 1, max_exp, max_exp + 1}` (identical 4-candidate set!). | **IDENTICAL.** |
| **Calibration corpus & tokens/expert** | Multi-domain `seqs.json`, unweighted Hessians, **8,192-row prior** (`CONTRACT.md:315`), `1%` damping (`damp=0.01`). Only the **8,823 hottest resident experts** were GPTQ-solved (cold experts stayed on CPU in native IQ3_S!). | `quant/cal_corpus_v1.json` (`131,072` tokens across 7 domains, `0` n-gram overlap with eval). Mean `2,560` tokens/expert, **no pooled prior** in initial run (`damp=0.01`, cold fallback `< 64` for `w1` / `< 128` for `w2`). Solved **all 14,336 experts** (including sparse/cold experts with `64–500` tokens). | **DIFFERENT (key cause of our `w2` overfit!).** Strata had an **8,192-row prior** AND only solved the **hottest residents** (high token counts); we solved sparse `w2` (`K=1024/shard`, ReLU²-sparse inputs!) with only `64–2000` tokens and no prior. |
| **Held-out layer-level gain** | `-30%..-55%` output error vs min-MSE (`+3.1..+6.9 dB`) on residents. | **`w1`:** `+5.3..+6.0 dB` held-out gain across all buckets (`20.9 -> 26.2 dB` L5, `21.7 -> 27.7 dB` L66). **`w2`:** **`-2.3..-3.6 dB` WORSE** than plain min-MSE (`22.4 -> 20.1 dB` L5, `22.8 -> 19.2 dB` L34) due to rank-deficient ReLU²-sparse `H`! Net e2e: `+0.26..+0.70 dB`. | **DIAGNOSED:** `w1` matched Strata's `+5–6 dB` win; `w2` overfit on sparse ReLU² activations! |
| **Model-level quality gate** | `all dPPL -0.66%`, `top-1 0.942`, `KL 0.0279`, `GSM8K-50 45/50` (vs min-MSE `-2.21%`, `0.925`, `0.0437`, `45/50`). | `eval_set_v1` (`14` prompts): `90.80%` routing / `81.5%` top-1 / `KL 0.65` vs plain min-MSE `90.44% / 80.6% / 0.65` and yardstick `96.9% / 89.9% / 0.24`. | **Gate & regime differed:** Strata only replaced the hot residents (not all experts) and measured against continuous weights; our `w2` overfit cancelled `w1`'s `+5.5 dB` gain. |

---

## 2. Takeaway for NemoChonk & DeepSeek-V4.1 (M5)

1. **Our solver math was NOT broken** — our block-16 alignment and 4-candidate `E_max - c` search match Strata's `gptq()` identically, and `w1` gained `+5.3..+6.0 dB` held-out!
2. **Why our NemoChonk `BFP4` expert solve failed to beat plain min-MSE at model level:** Two compounding causes:
   - **(a) `w2` Hessian overfitting on sparse Clamped-ReLU² activations** (without Strata's 8,192-row pooled prior and solving cold/medium experts down to `64` tokens).
   - **(b) MXFP4 -> BFP4_B double-quantization floor:** Even with perfect `w1`, keeping `w2` exact `BFP8_B` (candidate A from our diagnosis) or reading native MXFP4 directly on device (DeepSeek M5 option (c)) avoids the `w2` BFP4 cliff entirely.
3. **Rule for DeepSeek-V4.1 (M5):** If we ever use `BFP4_B` residents on DeepSeek, (1) only GPTQ-solve the **hot card-resident experts** (cold experts stay native MXFP4 on CPU), (2) use Strata's **pooled prior (`8,192`-row equivalent) + `damp=0.01..0.05`**, and (3) require held-out layer-level gain on BOTH `w1` and `w2` before running model-level eval. Even better, native MXFP4 unpacking in the reader/SFPU (M5 option (c)) gives **0.0-ULP exactness** at `BFP4` size with zero calibration needed.

---

## 3. Verified Fix: FITQ Empirical-Bayes Hessian Blend (`quant/fitq_blend_diag.json`)

Tested FITQ's exact empirical-Bayes Hessian blend (`fitq/convert/capture.py:1095-1125`: `H_e = alpha * R_e + (1 - alpha) * A` with `alpha = n_e / (n_e + 2 * d_in)`, `A = Hall` for `w1` and `A = Ad_e` = all 32,768 strided layer tokens pushed through expert `e` for `w2`) on **72 stratified experts across layers 5, 34, 66** evaluated on held-out `eval_set_v2` (zero extra card capture required — computed directly from cached `q4_cal_acts/layer_*.pt` in `414.9 s` on CPU):

| Arm | Overall `w1` dB | Overall `w2` dB | Overall `e2e` dB | `64–500` `w2` dB | `500–2000` `w2` dB | `>2000` `w2` dB |
|---|---:|---:|---:|---:|---:|---:|
| **`plain_bfp4`** | `21.60` | `25.43` | `19.87` | `23.22` | `24.62` | `25.64` |
| **`routed_gptq`** (`alpha=1`) | `27.47` | `25.04` (`-0.39`) | `22.78` | `16.68` (`-6.55`) | `19.22` (`-5.40`) | `28.82` |
| **`fitq_blend`** (`alpha=n/(n+2d)`) | **`28.20` (`+6.60`)** | **`28.82` (`+3.39`)** | **`24.95` (`+5.07`)** | **`24.11` (`+0.88`)** | **`24.66` (`+0.04`)** | **`30.34` (`+4.70`)** |
| **`fitq_all`** (`alpha=0`, EXL3) | `28.06` | `28.52` | `24.62` | `23.96` | `24.34` | `30.04` |

**Finding (held-out `eval_set_v2`, 20,446 tokens — NOT calibration):** Pushing all layer tokens through expert `e` to form the full-rank `Ad_e` prior + `alpha = n_e / (n_e + 2*d_in)` is a real improvement over routed GPTQ, **but does not uniformly cure `w2` overfit across all layers**:
- **Per-layer `w2` (`fitq_blend` vs `plain_bfp4`):** L5 **`+1.08 dB`** (`22.47 -> 23.55`), **L34 `-1.45 dB`** (`23.14 -> 21.69`, still worse than plain rounding), L66 **`+3.58 dB`** (`25.49 -> 29.07`).
- **Bucket `500–2000` `w2`:** `+0.04 dB` (`24.62 -> 24.66`, essentially flat vs plain).
- **Per-layer e2e (`fitq_blend` vs `plain_bfp4`):** L5 `+2.13 dB` (`17.67 -> 19.80`), L34 `+1.94 dB` (`17.12 -> 19.07`), L66 `+5.21 dB` (`19.93 -> 25.14`). The pooled `+5.07 dB` e2e (`19.87 -> 24.95 dB`) is dominated by L66.
- Follow-up (`quant/run_fitq_blend_l34_and_select.py`): test (a) per-expert calibration-split selector `{plain, blend}` for `w2` (chosen on held-out calibration split, never eval) and (b) L34 prior strength (`N = 4*d_in, 8*d_in`) before deciding on a full 28-layer solve.
