# N0 Independent Reference Validation Plan (`nemochonk_ref.py` vs `llama.cpp` PR #35028)

**Goal:** Independently validate `nemochonk_ref.py` (currently labelled `UNVALIDATED`) and cross-check our 4-chip TT engine against `llama.cpp` PR #35028 (`refs/pull/35028/head` @ `14e7c7a`, `/home/ttuser/work/upstream/llama-cpp-pr35028`, CPU-only build).

---

## 1. Conversion Details (Exact Weights, F32 Compute)
- Source: `/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview` (read-only).
- Converter: `convert_hf_to_gguf.py` (`conversion/nemochonk.py:132`):
  - **Routed MXFP4 experts (28 main MoE layers × 512 experts):** written verbatim with `raw_dtype=GGMLQuantizationType.MXFP4` (100% bit-exact preservation; zero re-quantisation).
  - **Non-expert weights (`tok_embeddings`, `output.weight`, 32 GDP, 8 DSA + indexers, 4 Dense FFN, 28 shared/router/latent, norms):** `--outtype f32` converts the on-disk BF16 tensors losslessly to `F32` so `llama.cpp` runs F32 CPU kernels (avoiding the BF16-kernel noise observed in Glimmer F1).
  - **`.qscale_weight`:** skipped by `conversion/nemochonk.py:106-109` whenever the paired weight is `bfloat16`.
  - **MTP (`mtp_*`) & Vision (`vision_*`):** excluded from the trunk GGUF (`conversion/nemochonk.py:42-45`).
- Output: `/home/ttuser/work/scratch/nemochonk-nano-95b-f32-mxfp4.gguf` (~65 GiB).
- Command:
  ```bash
  PYTHONPATH=/home/ttuser/work/upstream/llama-cpp-pr35028/gguf-py \
    /home/ttuser/work/venvs/llama-build/bin/python3 \
    /home/ttuser/work/upstream/llama-cpp-pr35028/convert_hf_to_gguf.py \
    /home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview \
    --outfile /home/ttuser/work/scratch/nemochonk-nano-95b-f32-mxfp4.gguf \
    --outtype f32
  ```

---

## 2. Prompt Set & Tokenizer Cross-Check
All prompts are saved with exact text + Tekken v15 token IDs in `/home/ttuser/work/scratch/n0_val_prompts.json`:
1. **Tokenizer cross-check:** Every prompt's token IDs produced by `llama-debug` (via `gguf` Tekken vocab) must match `mistral-common 1.13.1` (`Tekkenizer.from_file(tekken.json)`) **token-for-token (100% exact)**; any mismatch is a hard failure.
2. **Short prompts with truncation points** (testing GDP + DSA dense + MoE routing):
   - `p1_france` (28 tok, plus truncations at 10, 18)
   - `p2_primes` (24 tok, plus truncations at 10, 16)
   - `p3_code` (38 tok, plus truncations at 12, 24)
3. **Long prompt > 2,048 tokens** (exercising the DSA top-2048 sparse indexer):
   - `p4_long_2424` (the deterministic 2,424-token needle prompt from `/home/ttuser/work/scratch/n3_needle_2450.json`, crossing `topk = 2048` by 376 tokens).
4. **Long prompt > 8K tokens** (if CPU time allows):
   - `p5_long_8300` (~8,300 tokens, same deterministic telemetry generator).

---

## 3. Fixed Pass Criteria (Frozen Before Any Run — Harness `all_pass` Flag Is the Result)
Thresholds are fixed now and will NOT be adjusted after seeing results:

### A. Logits Comparison (`nemochonk_ref.py` FP32 vs `llama-debug` F32/MXFP4)
- **Short prompts (all 9 checkpoints, `T <= 38`):**
  - `PCC >= 0.9999`
  - `max_abs <= 0.10`
  - `mean_abs <= 0.005`
  - `KL(llama || ref) <= 1e-4`
  - `top1_match == True`
  - `top5_exact_order == True`
- **Long prompt (`T = 2,424 > 2048`, sparse DSA active):**
  - `PCC >= 0.9995`
  - `max_abs <= 0.50`
  - `mean_abs <= 0.02`
  - `KL(llama || ref) <= 1e-3`
  - `top1_match == True`
- **Key audit:** `audit_checkpoint_keys()` must report `0` unexpected unloaded keys on `p4_long_2424` (every text tensor including all 8 DSA indexers is exercised).

### B. Routing Agreement (`nemochonk_ref.py` vs `llama-debug` tensor dump of router top-k indices)
- Dump per-layer MoE selected expert indices (`ffn_moe_topk-*` or router logits `ffn_moe_logits-*`) via `llama-debug -f` on `p1_france` and `p4_long_2424`.
- Report per-layer overlap `/10` across all 28 MoE layers and exact-set layer count.
- **Pass bar:** `>= 98%` total expert-slot overlap (`>= 274/280`) on short prompt and `>= 95%` (`>= 266/280`) on `p4_long_2424`.

### C. Greedy Continuation (`llama-cli` CPU vs 4-Chip TT Engine)
- 3 prompts (`p1_france`, `p2_primes`, `p3_code`), 64 greedy tokens each (`--temp 0`).
- Report exact token agreement, first divergence step (if any), and the reference top-2 logit margin at the first divergence.

### D. Failure Protocol
- If any gate fails, do NOT tune thresholds. Use `llama-debug -f <tensor_pattern>` to bisect layer-by-layer (`l_out-*`, `attn_out-*`, `ffn_out-*`, `ffn_moe_logits-*`) to the first diverging sublayer/op, record the finding in `N0_LLAMA_VALIDATION_RESULTS.md`, and stop.
