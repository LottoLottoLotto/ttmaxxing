# NemoChonk-Nano-95B Quantisation Plan (Queued After Release-Precision Speed Work)

**Status:** PLAN ONLY — **do not start until release-precision speed work (D3, D4, MTP, P1, server benchmark) is complete and accepted.** Release-precision (BFP8 exact experts + BF16 non-expert weights, `Layout A`) remains the default until a quantised variant passes every gate in Section 4.

---

## 1. What Qwen4-35B-A3B Did & Found (Source Citations & Labels Preserved)

All findings below are from `/home/ttuser/work/handoff/ref/` and `/home/ttuser/work/handoff/P150_OPTIMIZATION_KNOWLEDGE.md`, with original evidence labels preserved:

| Finding | Label | Source (`file:line`) |
|---|---|---|
| **Error budget:** Leave-one-out from `r7_shipped_full` showed **routed `BFP4_B` (~88–89%) + shared `BFP4_B` (~8.5%) = ~96.5%** of total marginal held-out KL; every `BFP8`/`INT8` component (`PLE`, `KV`, `dense`, `HC`, `LM head`) is `< 1%` each. | `[measured]` | `calib2__CALIB2_REPORT.md:13`, `P150_OPTIMIZATION_KNOWLEDGE.md:76` |
| **GPTQ overfitting on in-distribution calibration:** GPTQ calibrated on in-distribution text overfits and is no better than plain rounding on held-out text; switching to a balanced 7-domain calibration set (`229K` tokens) cut `HO_7dom` KL by `-12.2%` (`0.07994 -> 0.07019`). | `[measured]` | `calib2__CALIB2_REPORT.md:79`, `P150_OPTIMIZATION_KNOWLEDGE.md:74` |
| **Min-MSE exponent selection:** Choosing each 16-element BFP4 block's shared exponent by min-MSE instead of max-exponent cut RTN `HO_7dom` KL by `-6.0%` (`0.08733 -> 0.08212`, median `-8.3%`), whereas BFP8 min-MSE alone did not help. | `[measured]` | `calib2__CALIB2_REPORT.md:73` |
| **Min-MSE + Kronecker-factored GPTQ + GSQ refinement (`arm2f_kf_plus_gsq`):** Cut `HO_7dom` mean KL by **`-19.2%`** (`0.07994 -> 0.06461`), median KL by `-30.5%`, high-confidence flips by `-33%`, beating published `GSQ-RCO IQ3_S` (`0.08933`) by `-27.7%`. | `[measured]` | `calib2__CALIB2_REPORT.md:16,80,82` |
| **Shared experts at BFP8 is a cheap strict win:** Upgrading all 40 shared experts `BFP4 -> BFP8` cost only `+60–67 MiB` DRAM and cut `42K` KL by `-9.1%` / `depth` KL by `-20.5%` — a strict Pareto win across all 3 views. | `[measured]` | `calib2__CALIB2_REPORT.md:18,104,212,216`, `P150_OPTIMIZATION_KNOWLEDGE.md:75` |
| **Early layers are far more sensitive:** Early layers `L0–L3` carried a `4.8×` higher sensitivity band; upgrading `L0–L3` routed experts to BFP8 cost `+1.50 GiB` DRAM. | `[measured]` | `calib2__CALIB2_REPORT.md:18,111` |
| **BFP4 vs codebook formats at equal quality:** `BFP4_B` (4.5 bpw) is `~1.4 bits/weight` less efficient than codebook formats (`IQ3_S` / `EXL3`-class) at equal quality, though `r7` GPTQ-BFP4 beat `IQ3_S` (`0.03375` vs `0.04504` assistant KL in Cond 2 sim; real P150 `0.05730`). | `[measured]` | `gsq_rco__LIKE_FOR_LIKE_REPORT.md:42-43,85-90`, `P150_OPTIMIZATION_KNOWLEDGE.md:73` |
| **What shipped in `r7.1`:** Routed experts `GPTQ BFP4_B` (`17.3 GiB`), shared experts `GPTQ BFP4_B` (`67.55 MiB`, later shown `+67 MiB` BFP8 is strict win), dense/attention `BFP8`, `HC` `BFP8`, `LM head` `BFP8`, `PLE` `INT8` (`19.4 GiB`), vision tower `BF16` (BFP8 vision fell to `0.935` cosine). | `[measured]` | `r71__tt-model.yaml:14-16,104-105,129-130,236`, `P150_OPTIMIZATION_KNOWLEDGE.md:67,71-72` |
| **Task accuracy over KL for MoE:** KL alone is a poor release yardstick for MoE (`~0.01` KL between two correct engines from routing near-ties). Final judgement used **AIME25 (`avg@10`)** and **LiveCodeBench v6 (`pass@1`, sandboxed Docker)** at upstream sampling settings (`r7.1` AIME25 `96.0%` on first 101 problems vs base `95.3%` on 300). | `[measured]` | `task_bench__PLAN.md:1-45`, `P150_OPTIMIZATION_KNOWLEDGE.md:68,86-89` |

---

## 2. What Is Different Here (NemoChonk-Nano-95B)

1. **Experts are natively 4-bit (MXFP4, trained that way):**
   - NemoChonk's 28 MoE layers × 512 routed experts (`~89.4B` of `94.7B` text params) are stored in **MXFP4** (`E2M1`: `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` × one shared power-of-2 E8M0 scale per 32 weights).
   - **Exactness in TT formats (measured in Phase 0 / N1 `EXACTNESS.md`):**
     - **BFP8 (`1` exp / `16` + `7`-bit mantissa):** **`100.0%` bit-exact** (zero quantisation error — every MXFP4 value fits in 7 mantissa bits across the 16-element sub-block!).
     - **BFP4 (`1` exp / `16` + `3`-bit mantissa, max-exponent):** **`74.6%` element-exact**, **`15.5%` of 16-element blocks completely exact**, **`18.1 dB` SNR**. The error comes purely from the **grid mismatch** between MXFP4's non-uniform `E2M1` levels (`0.5, 1, 1.5, 2, 3, 4, 6` spanning 3.6 bits of dynamic range) and BFP4's uniform 3-bit linear grid (`0..7` × `2^(e-3)`).
2. **Therefore, the optimisation problem is NOT "quantise BF16 to 4 bits", it is "re-express a native 4-bit model on a different 4-bit grid with minimal damage":**
   - **Candidate Q1 — Per-block min-MSE exponent selection (zero calibration, zero overfitting risk):** For each 16-element BFP4 block, search `e in {e_max, e_max - 1}` (clipping rare `±6` outliers to gain 2× resolution on `{0.5, 1, 1.5, 2, 3}`). Measure SNR gain over `18.1 dB` and held-out KL/routing in CPU sim first.
   - **Candidate Q2 — Free exact-block promotion (hybrid BFP4/BFP8):** `15.5%` of 16-element blocks are already `100%` exact in BFP4 (cost: `0` error!). At the expert or layer granularity, promote high-error experts or **hot experts** (using our A.4 expert-usage statistics from `PLACEMENT_STUDY.md`: top 25%/50% hottest experts by token frequency) to exact BFP8 while keeping cold experts in min-MSE BFP4.
   - **Candidate Q3 — Per-layer sensitivity (early/late layers in BFP8):** Test (do not assume) whether NemoChonk's early MoE layers (layers `6, 8, 10, 13`, right after the 2 dense FFN layers) show the same `4.8×` sensitivity band as Qwen4; keep sensitive layers in exact BFP8.
   - **Candidate Q4 — Balanced-corpus GPTQ / KF+GSQ compensation on the BFP4 grid:** Apply Kronecker-factored GPTQ + min-MSE + GSQ rounding refinement using a **balanced multi-domain calibration corpus** (explicitly avoiding in-distribution overfitting per `calib2__CALIB2_REPORT.md:79`), evaluated strictly on a disjoint held-out set.
   - **Non-expert weights (`~5.3B` params: embeddings, LM head, GDP/DSA projections, shared experts, dense FFNs):** Keep dense/attention/shared-experts/LM-head at **BF16 or BFP8** (`calib2` proved shared experts at BFP8 is a cheap strict win; dense/attention/LM-head at BFP8 is `< 1%` of KL). Never put shared experts, routers, norms, or GDP/DSA in BFP4.

---

## 3. What Quantisation Buys (Memory & Speed Arithmetic)

Current release-precision `Layout A` (`4 chips`, `31.0 GiB/chip` allocatable = `124.0 GiB` total):
- Routed experts (BFP8, `9/8` B/param): `~89.4B × 1.125 B = 100.6 GB = 93.7 GiB` (`23.4 GiB/chip`).
- Non-expert weights (BF16, `2` B/param): `~5.3B × 2 B = 10.6 GB = 9.9 GiB` (`2.5 GiB/chip`, TP-sharded + replicated norms/biases).
- **Total weights today:** `~25.9 GiB/chip` -> `~5.1 GiB/chip` left for KV cache, GDP state, traces, scratch.

| Candidate | Routed Experts Format | Non-Expert Format | Weights / Chip (GiB) | Total Weights (GiB) | Free Headroom / Chip (GiB) | What It Unlocks |
|---|---|---|---:|---:|---:|---|
| **Release (Layout A)** | 100% BFP8 (exact) | BF16 | `25.9` | `103.6` | `5.1` | Exact MXFP4 weights; `~128K` context |
| **Q-DenseBFP8** | 100% BFP8 (exact) | BFP8 (excl. norms/emb/router) | `24.8` | `99.2` | `6.2` | `+1.1 GiB/chip` free, exact experts |
| **Q-Mixed-50/50** | 50% hot/early BFP8 + 50% BFP4 | BF16 / BFP8 | `19.0–20.1` | `76.0–80.4` | `10.9–12.0` | `2×` headroom: long context (`256K+`), batch-2/4 serving, or co-resident vision tower |
| **Q-AllBFP4** | 100% BFP4 (`9/16` B/param) | BF16 / BFP8 | `13.2–14.3` | `52.8–57.2` | `16.7–17.8` | **Fits on 2 chips (single P300c!)** (`26.4–28.6 GiB/chip`) OR 4 chips with `~17 GiB/chip` free for huge batch/context |

**Speed impact (honest):**
- Each decode step streams `10` active routed experts per MoE layer × `28` layers × `2 × 768 × 1024` per chip = `440.4M` params/chip/step:
  - In **BFP8**: `495 MB/chip/step` -> at `~350 GB/s` peak DRAM streaming = **`1.41 ms/step`** pure streaming floor (and at `M=4` verify with ~28 unique experts/layer, `~3.9 ms/step`).
  - In **BFP4**: `248 MB/chip/step` -> **`0.71 ms/step`** pure streaming floor (`~2.0 ms/step` at `M=4` verify).
- **Therefore, BFP4 saves only `~0.7 ms/step` at `M=1` (and `~1.9 ms/step` at `M=4` verify) — it ONLY moves speed visibly ONCE our D2/D3/D4 fusion brings the total step down to `~15–20 ms` (`~4–5%` at `M=1`, `~8–10%` at `M=4` verify)!** The primary win of BFP4 on NemoChonk is **DRAM capacity (`+11–12 GiB/chip`, or fitting on 2 chips)**; speed is a secondary bonus after fusion.

---

## 4. Quality Evaluation Protocol (Fixed Before Any Run)

Per handoff Section 6 and Fable's statistical-gate standard:
1. **Stage 1 — Software Simulation First (CPU Reference, Zero Card Time):**
   - Use our verified TT `BFP4_B` / `BFP8_B` packer simulator on `nemochonk_ref.py` (exact tile packing + shared-exponent rule verified against `ttnn.bfloat4_b`).
   - Compare each candidate (`Q1`–`Q4`) against the **release-precision reference** (and against the upstream BF16-interface reference) on a **held-out evaluation set strictly disjoint from any calibration corpus**:
     - Fixed 4×128 teacher-forced chat prompts + `p256_inst` + `p256` haystack (all 28 MoE layers): **per-position routing agreement %**, **teacher-forced top-1 agreement %**, **mean & p95 KL**, and **last-position logit PCC distribution**.
     - **Gate to advance to cards:** candidate must stay within a pre-stated degradation budget vs release-precision (to be set from `Q1`–`Q4` sim Pareto frontier and approved by Lotto before card build).
2. **Stage 2 — Card Verification (Statistical Gate + Long-Generation Behaviour):**
   - Re-run the exact statistical gate (`4×128` + `p256_inst` + `p256`), `verify M=2/4 == plain` (`max_abs=0.0`), `8,192`-token GDP drift gate, `needle_2504`, and `>= 2,048`-token free-running generation loop/repetition check.
3. **Stage 3 — Task Accuracy (Final Release Gate):**
   - Evaluate release-precision vs quantised candidate on the **same harness** (and against published NemoChonk model-card benchmarks where feasible, e.g. AIME25 / GSM8K / LiveCodeBench in sandboxed Docker) at the model card's documented sampling settings (`temperature=1.0, top_p=1.0, min_p=0.005`), reporting mean ± SE and completion-length distributions.
   - **Default policy:** Release-precision `Layout A` remains the default until a quantised candidate passes Stages 1–3 and is explicitly approved by Lotto.
