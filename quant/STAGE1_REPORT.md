# NemoChonk-Nano-95B Quantization Phase — Stage 1 Report & Non-Expert Pareto Frontier

**Date:** 2026-12-20
**Status:** Stage 1.1, 1.2, 1.2b, Matmul Microbenchmark, and Card Variant Gates COMPLETE. Stage 1.3 (Routed Experts Q1–Q3, `task-7140`) running on CPU; Stage 1.2c (`eval_set_v2`, 100 prompts / 20.4K tokens paired comparison) built & queued right behind Stage 1.3. **Release precision remains the server default until Lotto approves a variant.**

---

## 1. Evaluation Sets & Baselines

- **`quant/eval_set_v1.json`** (frozen): 14 prompts, 1,560 tokens, `sha256=0772e2f7de623df926fa7f27be89f7bdf09efba3efc04e7ee8561f15d9d46ecf`.
  - **Upstream BF16-interface yardstick (`ref_bf16_iface` vs `ref_fp32`):** `routing_agree=96.915%`, `tf_top1=89.872%`, `mean_kl=0.2429`, `p95_kl=1.2312`, `last_pcc_med=0.996729`.
  - **14-prompt 2,000-sample bootstrap spread of `ref_bf16_iface`:**
    - `routing_agree_pct`: `97.04% ± 1.11%` (`95% CI [94.91%, 99.08%]`)
    - `tf_top1_pct`: `90.42% ± 4.63%` (`95% CI [81.50%, 99.06%]`)
    - `mean_kl`: `0.2277 ± 0.1268` (`95% CI [0.0012, 0.4706]`)
    - `last_pcc_med`: `0.9956 ± 0.0037` (`95% CI [0.9888, 0.9996]`)
- **`quant/eval_set_v2.json`** (frozen for paired discrimination): 100 prompts, 20,446 tokens (`code: 20, math_reasoning: 26, qa_explain: 20, technical: 20, v1_core: 14`), `sha256=c720f3eb703d5797255c86d91cf520bf14352339f49083cfaccb251b64f87d2d`. Runner: `quant/run_stage1_paired_v2.py` (paired per-prompt deltas & 95% CIs for `ref_bf16_iface`, `(f)`, `(g)`, `(h)` vs `ref_fp32`).

---

## 2. On-Disk Non-Expert `BF16 -> BFP8_B` Exactness & Measured Matmul Deltas

Every non-expert linear weight class has **`41.4–42.6 dB` SQNR** (`rel_l2 = 0.0074–0.0077`, `exact_frac = 19.4–20.7%`) under exact TT `BFP8_B` block-16 quantization along `dim=0` (`N_out`). Pure-device traced matmul deltas measured on 4× Blackhole (`raw/q_bfp8_matmul_bench.json`):

| Weight Class | Tensors | BF16 MB/chip | BFP8 MB/chip | Saved MB/tok/chip | SQNR (dB) | Measured Matmul Δ (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|
| `gdp_qkvgdb` | 192 | `910.69` | `483.80` | `426.89` | `42.39` | `-1.056` (`80.70 -> 47.71 us × 32`) |
| `lm_head` | 1 | `402.65` | `213.91` | `188.74` | `42.37` | `-0.449` (`1054.1 -> 605.5 us × 1`) |
| `shared_ffn` | 56 | `352.32` | `187.17` | `165.15` | `42.43` | `-0.140` (`sh_w1`) + `-0.380` (`w_su` w/ `latent`) |
| `latent_proj` | 56 | `264.24` | `140.38` | `123.86` | `42.61` | *(unlocks `w_su` `-0.380` & `w_gd` `-0.312`)* |
| `dsa_proj` | 56 | `157.48` | `83.66` | `73.82` | `42.56` | `-0.105` (`wq/wkv/wo × 8`) |
| `dense_ffn` | 8 | `150.99` | `80.22` | `70.78` | `42.22` | `-0.233` (`w1+w2 × 4`) |
| `router_gate` | 28 | `88.08` | `46.79` | `41.29` | `42.38` | *(unlocks `w_gd` `-0.312`)* |
| `gdp_wo` | 32 | `75.50` | `40.11` | `35.39` | `42.41` | `-0.036` (`9.81 -> 8.70 us × 32`) |
| **Total Main Non-Expert** | **429** | **`2,401.95`** | **`1,276.03`** | **`1,125.92`** | **`~42.4`** | **`-2.711`** |
| `mtp_head` (draft only) | 10 | `78.64` | `41.78` | `36.86` | `41.44` | `-0.73 / draft` (`2.25 -> 1.51 ms`) |

---

## 3. Cumulative Non-Expert Pareto Frontier `(a)–(h)`: Predicted vs Measured on 4 Chips

All card measurements are pure-device traced latencies (`dev_M1`, `dev_M4`, `dev_MTP`), immune to background CPU load, with `verify_m4 == plain (0.0)` and `rollback (0.0)` verified on every variant (`raw/q_var_*.json`).

| Config (Flagged, NOT default) | Saved MB/tok/chip | CPU `eval_set_v1` vs `ref_fp32` (rt% / top1% / KL / PCC) | Pred. dev M=1 | Meas. dev M=1 (`tok/s`) | dev M=4 | dev MTP | Card `p256_inst` / `p256` rt% (agg) |
|---|---:|---|---:|---:|---:|---:|---|
| **Release BF16 (DEFAULT)** | `0.00` | `100% / 100% / 0.0 / 1.0` (`bf16_if: 96.9% / 89.9% / 0.243`) | `~19.1 ms` | `~19.1 ms` (`52.4`) | `28.53 ms` | `2.25 ms` | `90.0% / 89.9%` (`89.98%`) |
| `(a)` `lm_head` | `188.74` | `100.00% / 99.42% / 0.0001 / 0.99995` | `18.65 ms` | — | — | — | — |
| **`(b)` `+ gdp_qkvgdb` (+ MTP)** | `615.63` | `96.51% / 89.30% / 0.3191 / 0.99887` | `17.60 ms` | **`17.801 ms` (`56.18`)** | `27.119 ms` | `1.515 ms` | **`89.85% / 88.83%` (`89.34%`)** |
| `(c)` `+ dense_ffn` | `686.41` | `96.59% / 89.62% / 0.2567 / 0.99471` | `17.36 ms` | — | — | — | — |
| `(d)` `+ shared_ffn` | `851.56` | `95.98% / 88.08% / 0.3022 / 0.99825` | `17.22 ms` | — | — | — | — |
| `(e)` `+ dsa_proj` | `925.38` | `95.83% / 87.05% / 0.3504 / 0.99824` | `17.12 ms` | — | — | — | — |
| **`(f)` `+ latent_proj` (+ MTP)** | **`1,049.24`** | **`95.54% / 87.89% / 0.3365 / 0.99856`** | **`16.74 ms`** | **`16.969 ms` (`58.93`)** | **`26.309 ms`** | **`1.511 ms`** | **`89.97% / 88.70%` (`89.34%`)** |
| **`(g)` `+ gdp_wo` (+ MTP)** | `1,084.63` | `95.06% / 86.15% / 0.4195 / 0.99642` | `16.70 ms` | **`16.884 ms` (`59.23`)** | `26.234 ms` | `1.512 ms` | `89.01% / 88.01%` (`88.51%`) |
| **`(h)` `+ router_gate` (+ MTP)** | `1,125.92` | `94.85% / 86.80% / 0.4447 / 0.99695` | `16.39 ms` | **`16.781 ms` (`59.59`)** | `26.161 ms` | `1.518 ms` | `88.36% / 87.18%` (`87.77%`) |
| `(h)` + `rep_shared_bfp8=True` | `751.92`* | *(same weights as `(h)`)* | `16.26 ms` | `17.050 ms` (`58.65`) | `26.455 ms` | `4.696 ms` | `88.61% / 87.42%` (`88.01%`) |

### Key Conclusions So Far
1. **Non-expert Pareto sweet spot = `(f)`** (all non-expert linear weights in `BFP8_B` EXCEPT `gdp_wo` and `router_gate` kept in `BF16`, plus `mtp_head` in `BFP8_B`):
   - Captures `93.2%` of total non-expert byte savings (`1,049.24 MB/tok/chip` -> `16.969 ms` / `58.93 tok/s` plain, `26.31 ms` M=4, `1.51 ms` MTP-1 — only `+0.19 ms` behind `(h)`).
   - Preserves **`89.34%` on-card aggregate routing** (identical to `(b)` and `+1.57%` above `(h)`, with `p256_inst = 89.97%` matching release BF16's `90.0%`).
2. **Replicated-shared-expert BFP8 settled by measurement:** TP=4 wins on both speed (`16.781 ms` vs `17.050 ms`) and DRAM (`-374 MB/chip`) because `cr2_k` processes 4× more tiles when replicated.
3. **Stability & Sampler Exactness CLOSED:**
   - 8,192-token GDP drift gate on `(h)` PASS (`S_norm=[8.302, 89.842] mean=24.051`, 0 NaN/Inf; 2K free-run `max_rep_8g=2`).
   - `d4b_minp_exactness` zero-strip draw-coupling fix in `nemochonk_tt/spec_sample.py`: **`250/250` (`50/50` × 5 prompts) exact draws + `TV <= 1e-7`** verified on BOTH release precision and variant `(g)`.
4. **Live HTTP Server (`(g)`, `raw/q_var_g_server_bench.json`):** `8/8` exact across `K=1`, `K=3`, and adaptive greedy; prefix reuse `exact=True`; clean stop (`pids` empty).

---

## 4. Pending Stage 1 Items (Running / Queued on CPU)

- **Stage 1.3 Routed Experts (Q1–Q3, `quant/run_stage1_experts.py`, `task-7140`):** currently running uncontended on CPU (past layer 39/66 of on-disk BFP4 max-exp vs min-MSE stats; Q1, Q2 hybrid 25/50/75% by exact-block / error / disjoint usage, and Q3 28-layer sensitivity sweep follow automatically).
- **Stage 1.2c Paired 100-Prompt / 20.4K-Token Evaluation (`quant/run_stage1_paired_v2.py`):** queued immediately after `task-7140` to produce tight paired 95% CIs for `(f)`, `(g)`, and `(h)` vs `ref_bf16_iface` and vs each other.
- **Stage 3 Task-Accuracy Gate (`quant/TASK_EVAL_PLAN.md`):** ready for Lotto's approval before promoting any quantized variant to default.
