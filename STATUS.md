# NemoChonk-Nano-95B-A7B-Preview — Status Log

## 2026-12-19 — CPU Groundwork (a)–(e) & N1 Layout Decided; Blocked on Card Recovery for N2
- **Parts 2a, 2b, 2c (COMPLETE, CPU-only):**
  - Header-only audit of all 4 shards (`60,861` tensors, `58.938 GiB`, `100.162B` logical params incl. MTP `3.32B` + vision `1.67B`): [WEIGHTS_AND_EXACTNESS.md](file:///home/ttuser/work/nemochonk/WEIGHTS_AND_EXACTNESS.md), [raw/header_audit.json](file:///home/ttuser/work/nemochonk/raw/header_audit.json).
  - Fetched Mistral reference repo `https://github.com/mistral/Mistral5-NemoChonk-Preview.git` @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3` read-only into `/home/ttuser/work/upstream/mistral-nemochonk-vllm`.
  - Verified on real weights (`11.68B` expert elements across all 29 MoE layers + 100% of non-expert 2D weights, `raw/exactness_results.json`):
    - **MXFP4 routed experts → `BFP8_B`:** **`100.000000%` exact elements & blocks (`max_abs = 0.0`, `sqnr = inf`)** on all 29 MoE layers!
    - **MXFP4 routed experts → `BFP4_B`:** `74.60%` exact elements, `15.52%` exact blocks, `18.13 dB` SQNR.
    - **Non-expert weights:** stored on disk as **`BF16`** (+ `F32` exact-power-of-2 `qscale_weight`), so **`BF16 → BF16` is 100% exact** (`BF16 → BFP8_B` is `41.6–42.7 dB` SQNR).
- **Part 2d / N1 (COMPLETE — Layout A Decided):** [MEMORY_PLAN.md](file:///home/ttuser/work/nemochonk/MEMORY_PLAN.md).
  - **Layout A fits 100% on device across 4× P300c (`124 GiB` allocatable) with ZERO quantization loss on BOTH experts AND non-experts:** `23.11 GiB/chip` routed experts (main+MTP, BFP8 = 100% exact) + `2.42 GiB/chip` non-expert text + embed + LM head (BF16 = 100% exact) + `1.41 GiB/chip` 131K state (`1.125 GiB` BF16 DSA KV + `0.281 GiB` indexer K + `0.007 GiB` FP32 GDP state) + `~0.8 GiB` overhead = **`27.74 GiB/chip`** (`+3.26 GiB/chip` headroom).
- **Part 2e (COMPLETE):** [ARCHITECTURE.md](file:///home/ttuser/work/nemochonk/ARCHITECTURE.md) with `file:line` citations and P150 Qwen4 equivalence mapping for `gdp`, `dsa`, `shortcut_moe`, `wide_residual`, and `mtp`.
- **N0 Reference Status:** Mistral's vLLM fork (`vllm/models/mistral/mistral_large5/nvidia/`) requires CUDA/Triton (`triton` kernels in `mlp.py`, `moe.py`, `wide_residual.py`, `sparse_mqa.py`) and cannot run on CPU. Next step (CPU-only, no card access needed): write the standalone pure-PyTorch CPU reference (`nemochonk_ref.py`) directly from `mistral-nemochonk-vllm` with `file:line` citations, plus Tekken v15 tokenizer (`tekken.json`), and validate coherence on the model card's example prompts.
- **Card Block for N2:** Before any NemoChonk card work (`N2`) can begin, hung Glimmer microbenchmark container `088411afd0f4` (`glimmer_bench_packed_mm_544681`, `glimmer-tt/raw/packed_mm_hang_state.txt`, `therm_trip = 0`, all 4 heartbeats alive) must be recovered by the reviewer (resets used: `3 / 5`; per card rules, a 4th reset stops card work and is left to the reviewer).
