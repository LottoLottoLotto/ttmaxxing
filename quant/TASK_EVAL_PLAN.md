# NemoChonk-Nano-95B Quantization Stage 3 — Task-Accuracy Evaluation Plan

**Date:** 2026-12-20
**Status:** DRAFT (for reviewer & Lotto approval before any Stage 3 card run)
**Rule Applied:** Handoff §5 lesson 5 — *Task accuracy over KL for MoE*: two correct MoE engines naturally diverge in routing at thin margins, so KL/PCC alone cannot judge whether a quantized variant preserves real model capability. Every candidate promoted from Stage 1–2 is judged head-to-head on real tasks against our **release-precision baseline on the same 4-chip server** (`BF16` non-expert, exact `BFP8_B` MXFP4 experts, `FP32` streams/norms/GDP state).

---

## 1. Benchmarks, Datasets, & Official Scorers

All evaluations run through the **live HTTP server** (`/v1/chat/completions`, `server/start_server.sh`, release-precision default vs quantized variant flag — *gate what ships*).

| Benchmark | Dataset (pinned revision recorded at run time) | Subset / Size | Runs per problem | Total completions | Metric & Scorer |
|---|---|---:|---:|---:|---|
| **GSM8K** (fast sanity + math reasoning) | `openai/gsm8k` (`main`, `test`) | First 100 problems (deterministic slice) | `1` (greedy + `1` sampled) | 100–200 | Exact numeric match (final answer after `####` / boxed) ± SE |
| **MATH-500** (competition math) | `HuggingFaceH4/MATH-500` (`test`) | 100-problem stratified slice (levels 1–5) | `1` (sampled) | 100 | Symbolic/numeric equivalence (`sympy` / LightEval MATH scorer) ± SE |
| **AIME25** (hard multi-step reasoning) | `math-ai/aime25` (`test`) | All 30 problems | `4` (`avg@4`) | 120 | Exact integer match (0–999) ± SE across problems |
| **HumanEval+ / MBPP+** (code generation) | `evalplus/humanevalplus` | All 164 problems | `1` (greedy `pass@1`) | 164 | Sandboxed unit-test `pass@1` (`--network none`, non-root, CPU/mem/PID limits) |
| **Long-Context Needle Suite** (GDP + DSA sparse > 2048) | Local deterministic suite (`2.5K`, `8K`, `16K`) | 6 needles (2 per length) | `1` (greedy) | 6 | Verbatim needle retrieval (`6/6` required) |

*(Optional expansion if Lotto wants full parity with Qwen4 `task_bench`: AIME25 `avg@10` = 300 completions and LiveCodeBench v6 50-problem subset = 150 completions, once concurrency or quant speedup brings decode to ~80+ tok/s.)*

---

## 2. Exact Decoding & Server Parameters (Zero Hacks)

- **Sampling settings** (from NemoChonk model card):
  - Sampled runs: `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`, explicit deterministic `seed = base + problem_idx * 100 + run_idx` so release-precision and quantized variants draw on identical problems and seeds.
  - Greedy runs (HumanEval+, Needle): `temperature = 0.0`.
  - Chat template: `FastTekkenV15` with `reasoning_effort = "medium"` (default) and `current_date` pinned to a fixed value; `[THINK]...[/THINK]` parsed by the server so scorers grade only the final answer `content`.
- **Context & max_tokens:** `max_seq_len = 16384` (for AIME25/MATH-500/code; `max_tokens = 8192` so long `[THINK]` chains are not prematurely clipped; full completion-length distribution reported for both baseline and variant).
- **Failure & retry policy** (per `task_bench__PLAN.md`):
  - Genuine model outcomes (`stop`, `length` without answer, or per-request timeout `600 s`) are **never retried** and count as `0`.
  - Infrastructure errors (HTTP `5xx`, connection reset) are retried up to `3` times with the exact same seed and logged; any unresolved infra error **blocks the gate**.
- **Sandboxed code grading (mandatory):** HumanEval+ / any model-written code executes strictly inside an isolated Docker container (`--network none --user 65534:65534 --cpus 4 --memory 4g --pids-limit 128`), never on the bare host.
- **Checkpointing & auditability:** Every completion (`problem_id`, `seed`, `prompt_tokens`, `completion_tokens`, `finish_reason`, `reasoning_content`, `content`, `wall_s`, `score`) is appended to `quant/stage3_outputs/<variant>_<bench>.jsonl` after each sample; harness script SHA-256 is recorded in the final report.

---

## 3. Pass / Promotion Criteria (Proposed Degradation Budget)

Compared head-to-head against the **release-precision baseline** on the exact same server and seeds:
1. **Hard correctness gates (must pass 100%):**
   - Long-context needle suite: **`6/6` verbatim** (zero regression).
   - 8,192-token GDP state drift gate: `0 NaN/Inf`, bounded `S_norm`.
   - Speculative verify `M=4 == plain` bit-exact (`max_abs = 0.0`) and `rollback max_abs = 0.0`.
   - `8/8` server exactness (`K=1`, `K=3`, `Adaptive K` vs `plain` of the same variant).
2. **Task-accuracy degradation budget (paired McNemar / bootstrap SE):**
   - **Tier 1 (Non-expert BFP8 speed variant):** within **`<= 1.0` percentage point** (and within 1 SE) of release precision on GSM8K, MATH-500, and HumanEval+, and within **`<= 1` problem** on AIME25 `avg@4`.
   - **Tier 2 (Mixed BFP4/BFP8 routed-expert memory+speed variant):** within **`<= 1.5` percentage points** of release precision on GSM8K, MATH-500, and HumanEval+, and within **`<= 2` problems** on AIME25 `avg@4`.
3. **Approval gate:** No quantized variant replaces release precision as the server default until Lotto approves the Pareto table (Stage 1), on-device speed/correctness gate (Stage 2), and Stage 3 task-accuracy report.
