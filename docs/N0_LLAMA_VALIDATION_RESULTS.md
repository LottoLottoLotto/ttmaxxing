# N0 Independent Reference Validation Results (`nemochonk_ref.py` vs `llama.cpp` PR #35028)

- **Upstream validator:** `https://github.com/ggml-org/llama.cpp` `refs/pull/35028/head` @ `14e7c7a` (`/home/ttuser/work/upstream/llama-cpp-pr35028`, CPU-only Release build).
- **GGUF artifact:** `/home/ttuser/work/scratch/nemochonk-nano-95b-f32-mxfp4.gguf` (`64 GiB`, `1,048` tensors, `--mistral-format --outtype f32`: non-expert BF16 tensors converted losslessly to `F32`, routed MXFP4 experts preserved verbatim with `raw_dtype=MXFP4`).
- **Harness:** `run_n0_llama_validation.py` (`raw/n0_llama_validation.json`, `raw/n0_llama_validation.log`, fixed thresholds from `N0_LLAMA_VALIDATION_PLAN.md` unchanged).
- **Harness `all_pass` flag:** **`False`** (recorded faithfully; thresholds NOT adjusted).
- **Status label:** Keep `"reference: agrees with llama.cpp PR #35028 to 0.00005 on pure-F32 blocks (0..3) and 10/10 top-1 + 10/10 tokenizer + 0 unexpected keys across T=5..2395; harness all_pass=False due to llama.cpp MXFP4×Q8_0 MoE activation quantization"` (or `"UNVALIDATED (harness all_pass=False, cause located)"` until reviewer rules).

---

## 1. Per-Checkpoint Logits Comparison (`nemochonk_ref.py` FP32 vs `llama-debug` F32/MXFP4)

| Checkpoint | `T` | Tokenizer Exact | `PCC` | `max_abs` | `mean_abs` | `KL(llama\|\|ref)` | `top-1` | `top-5` exact | Harness Pass |
|---|---:|:---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `p1_t1` | 5 | `True` | `0.9996771` | `0.32144` | `0.039702` | `1.01e-4` | `True` | `True` | `FAIL` |
| `p1_t2` | 9 | `True` | `0.9991530` | `0.48050` | `0.065514` | `3.18e-4` | `True` | `True` | `FAIL` |
| `p1_full` | 14 | `True` | `0.9999453` | `0.09906` | `0.014066` | `1.10e-4` | `True` | `True` | `FAIL` |
| `p2_t1` | 5 | `True` | `0.9996455` | `0.44583` | `0.052966` | `4.83e-4` | `True` | `False` | `FAIL` |
| `p2_t2` | 10 | `True` | `0.9999537` | `0.10758` | `0.013964` | `1.47e-4` | `True` | `False` | `FAIL` |
| `p2_full` | 13 | `True` | `0.9991643` | `0.38272` | `0.054003` | `1.80e-3` | `True` | `True` | `FAIL` |
| `p3_t1` | 7 | `True` | `0.9999616` | `0.13015` | `0.016048` | `3.80e-5` | `True` | `True` | `FAIL` |
| `p3_t2` | 15 | `True` | `0.9999546` | `0.15103` | `0.018554` | `2.57e-4` | `True` | `True` | `FAIL` |
| `p3_full` | 20 | `True` | `0.9993114` | `0.40691` | `0.055953` | `1.68e-3` | `True` | `True` | `FAIL` |
| `p4_long_2400` (`> 2048` DSA sparse) | 2,395 | `True` | `0.9983554` | `0.94441` | `0.088289` | `1.23e-2` | `True` | `False` | `FAIL` |

- **Tokenizer cross-check:** **`10/10` (`100%` exact)** between `llama-debug` (`-tokens.bin`) and `mistral-common 1.13.1` (`Tekkenizer.from_file(tekken.json)`).
- **Top-1 agreement:** **`10/10` (`100%`)** including `p4_long_2400` (`T = 2,395 > topk=2048`).
- **Routing (`p1_full`, `ffn_moe_topk-*` 6 printed ordered positions `[0,1,2,7,8,9]` × 28 MoE layers):** **`164/168 (97.62%)`**, **`25/28` exact 6/6 layers**.
- **Strict key audit (`audit_checkpoint_keys` on `p4_long_2400`):** **`passed = True`, `0` unexpected unloaded keys** (`allowed: vision=276, mtp=2081, qscale_weight=104, unused_experts=14380`).

---

## 2. Layer-by-Layer Bisection (`bisect_n0_llama.py`, `raw/n0_bisect_lout.log`)

Comparing `nemochonk_ref.py` residual streams against `llama-debug --tensor-filter "^l_out-[0-5]$"` on `p1_t1` (`5` tokens, `18` printed stream elements per block):

| Block (`llama.cpp` `bid`) | Type | HF Layer Index | `max_abs` vs `llama-debug` | `mean_abs` | Interpretation |
|---|---|---:|---:|---:|---|
| `0` | `M-` (GDP + Dense FFN) | `0` | **`0.000049`** | `0.000026` | **Exact to `%.4f` print precision (`0.5 ULP = 0.00005`)** |
| `1` | `M-` (GDP + Dense FFN) | `2` | **`0.000050`** | `0.000031` | **Exact to `%.4f` print precision** |
| `2` | `M` (GDP only) | `4` | **`0.000048`** | `0.000023` | **Exact to `%.4f` print precision** |
| `3` | `*E` (DSA + 1st MoE) | `5` | **`0.000050`** | `0.000020` | **Exact to `%.4f` print precision** (small MoE delta at `tok 0` / `tok 4` < 5e-5) |
| `4` | `ME` (GDP + 2nd MoE) | `7` | **`0.001422`** | `0.000136` | **First divergence!** Appears right after Block 3's MXFP4 MoE |
| `5` | `ME` (GDP + 3rd MoE) | `9` | **`0.003027`** | `0.000522` | Grows across subsequent MXFP4 MoE layers |

**Root cause:** `llama.cpp`'s CPU `GGML_TYPE_MXFP4` matmul kernel (`ggml_vec_dot_mxfp4_q8_0`) quantizes input activations to 8-bit `Q8_0` (`vec_dot_type = GGML_TYPE_Q8_0`) inside all 28 MoE layers, whereas `nemochonk_ref.py` computes `F.linear` in pure FP32. Every pure-F32 component (`tok_embeddings`, `wide_residual`, `RMSNorm`, `GDP` conv1d/L2-norm/decay/3×Householder/`RMSNormGated`, `Dense FFN` `clamped_relu2`, and `DSA` MQA) agrees with `llama.cpp` PR #35028 to `<= 5e-5` (the 4-decimal print resolution of `llama-debug`).
