# NemoChonk-Nano-95B-A7B-Preview — Weights, Storage Format & Exactness Audit

**Model Directory (read-only):** `/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview/` (`4` shards, `58.938 GiB`, `60,861` tensors)  
**Reference Repo (read-only):** `https://github.com/mistral/Mistral5-NemoChonk-Preview.git` @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (`/home/ttuser/work/upstream/mistral-nemochonk-vllm`)  
**Raw Captures:** `/home/ttuser/work/nemochonk/raw/header_audit.json`, `/home/ttuser/work/nemochonk/raw/exactness_results.json`, `/home/ttuser/work/nemochonk/raw/exactness_all.log`

---

## 1. Handoff / `MODELS.md` Verification Against Real `params.json` & Headers (Part 2a)

| Claim | Real Value (`params.json` + Shard Headers) | Status |
|---|---|---|
| Total / active params (`95.2B / 6.7B`) | `100.162B` logical params total incl. MTP (`3.32B`) + Vision (`1.67B`); main text + vision without MTP ≈ **`95.2B`** | **VERIFIED** |
| Layers & pattern | `n_layers = 72`, `hybrid_layer_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"` (`32` GDP `M`, `8` DSA `*`, `28` MoE `E`, `4` dense FFN `-`) + `1` MTP MoE layer | **VERIFIED** |
| Dims | `dim = 3072`, `head_dim = 256`, `hidden_dim = 12288`, `n_heads = 16`, `n_kv_heads = 1` (MQA!), `vocab_size = 262144` (untied), `max_position_embeddings = 1048576` | **VERIFIED** |
| MoE | `512` routed experts, top-`10`, `routed_scale = 3.16`, `expert_hidden_dim = 4096`, `expert_latent_dim = 768` (`expert_latent_rms_norm = true`), `1` shared expert, `shortcut_moe_pos1 = true`, `ffn_type = squared_relu` (`tanh_clamp_scale = 16.0`, **2 matrices `w1, w2` only, no `w3`**), `experts_fake_quant = "mxfp4"`, `NORMALIZED_SIGMOID` + `router_biases` in score space | **VERIFIED** |
| Non-expert weight storage | **CORRECTION vs `phase0/PLAN.md`:** non-expert weights are stored on disk as **`BF16`** (`weight`) paired with `F32` exact-power-of-2 block scales (`qscale_weight`, `block_size_in = 32`), NOT pre-quantized `F8_E4M3`. Mistral's vLLM fork (`model.py:916-975`) quantizes `(BF16, qscale_weight)` to MXFP8 on the fly during GPU load. | **SETTLED (mismatch corrected)** |
| `gdp` recurrent | `n_qk_heads = 24`, `n_v_heads = 24`, `qk_head_dim = 128`, `v_head_dim = 64`, `conv_kernel_size = 4`, `output_gate = "mamba2"`, `decay = softplus`, `num_householder = 3` | **VERIFIED** |
| `dsa` sparse attn | `topk = 2048`, `n_heads = 4`, `head_dim = 128`, `nope = "nope"`, `fp8_indexer = true`, `fp8_kv_cache = true`, `sharing = "full"` on all `8` `*` layers | **VERIFIED** |
| `wide_residual` | `num_residuals = 3`, `wide_embedding = false`, `write_init_scale = 0.01`, `retention = {init: 0.999, max_forget: 0.1}` | **VERIFIED** |
| `mtp` | `n_layers = 1`, `depth = 3`, `is_moe = true`, `shortcut_moe = true`, `dsa` (`fp8_kv_cache = false`) | **VERIFIED** |
| `vision_encoder` | `30` layers, `hidden_size = 2048`, `intermediate_size = 6144`, `patch_size = 14`, `spatial_merge_size = 2` (`patch_merge`) | **VERIFIED** |

---

## 2. On-Disk Representation & Decoding Rule (Part 2b)

- **Routed Experts (`59,392` tensors = `29` MoE layers × `512` experts × `{w1, w2}` × `{weight, weight_scale}`):**
  - `params.json`: `"converted": {"PackMxfp4RoutedExperts": true}`.
  - `w1.weight`: `U8 [4096, 384]` (packed 2× FP4 E2M1 nibbles per byte → `[4096, 768]`), `w1.weight_scale`: `U8 [4096, 24]` (UE8M0, `768 / 32 = 24`).
  - `w2.weight`: `U8 [768, 2048]` (packed → `[768, 4096]`), `w2.weight_scale`: `U8 [768, 128]` (`4096 / 32 = 128`).
  - **Decoding rule (`vllm/model_executor/layers/quantization/online/mxfp4.py:50-60`):** low nibble = even col, high nibble = odd col, OCP FP4 E2M1 table `±{0, 0.5, 1, 1.5, 2, 3, 4, 6}` multiplied by `2^(scale_u8 - 127)` repeated 32× along columns.
  - **Raw sample (`layers.12.experts.0.w1`):** first 8 weight bytes `[149, 17, 48, 144, 22, 180, 36, 193]`, first 4 scales `[121, 120, 121, 120]` (`2^(s-127) = [0.015625, 0.0078125, ...]`), decoded floats `[0.046875, -0.0078125, 0.0078125, 0.0078125, 0.0, 0.0234375, 0.0, -0.0078125]`.
- **Non-Expert Linear Weights (`qscale_weight` pairs):**
  - Stored as `BF16` (`layers.1.ffn.ffn.w1.weight [12288, 3072]`) + `F32` `qscale_weight [12288, 96]` (verified `all_pow2 = True`, i.e. `(bits & 0x807FFFFF) == 0`, matching `vllm/models/mistral/mistral_large5/nvidia/model.py:140-156`).

---

## 3. Exactness Measurement on Real Weights (Part 2c, CPU)

Using the verified `tt-metal` `blockfloat_common.cpp` round-half-away-from-zero packer rule (`16`-value blocks along last dim, `7`-bit mag for `BFP8_B`, `3`-bit mag for `BFP4_B`), swept across **all 29 MoE layers** (`stride=8` = `64` experts/layer = **`11.68B` expert elements**) and **100% of all non-expert 2D matrices** (`raw/exactness_results.json`):

### Routed Experts (MXFP4 → TT Blockfloat)
| Target Format | Elements Tested | Exact Elements (%) | Exact 16-Val Blocks (%) | Max Abs | Mean Abs | RMSE | SQNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BFP8_B`** | `11,676,942,336` | **`100.000000%`** | **`100.000000%`** | **`0.0`** | **`0.0`** | **`0.0`** | **`inf`** |
| **`BFP4_B`** | `11,676,942,336` | `74.598187%` | `15.522633%` | `0.250000` | `0.0011904` | `0.002540` | `18.13 dB` |

- Every single one of the 29 MoE layers (`layers.5..66` + `mtp_layers.0`) is **`100.0%` bit-exact in `BFP8_B`** (`0` errors across `11.68B` elements).
- `BFP4_B` loses ~`18.1 dB` SQNR (`74.6%` exact elements, `15.5%` exact blocks) because MXFP4 E2M1 spans `0.5..6.0` (dynamic range `12×`), whereas BFP4's 3-bit linear mantissa spans `1..7` (`7×`), rounding `0.5` and `1.5` whenever `6.0` appears in the same 16-value block.

### Non-Expert Weights (On-Disk `BF16` → `BF16` vs `BFP8_B`)
- **`BF16 → BF16`:** **`100.0%` exact** (`0.0` error) across all classes — and fits comfortably in **Layout A** (`2.42 GiB/chip` for all non-expert text + embed + LM head + MTP non-expert!).
- **`BF16 → BFP8_B` (`raw/exactness_results.json`):**

| Tensor Class | Exact Elements (%) | Max Abs | SQNR (dB) |
|---|---:|---:|---:|
| `gdp_recurrent` | `20.199%` | `0.00781` | `42.57 dB` |
| `dsa_attention` | `20.364%` | `0.00781` | `42.55 dB` |
| `dsa_indexer` | `21.397%` | `0.00195` | `42.65 dB` |
| `dense_ffn` | `19.369%` | `0.00781` | `42.23 dB` |
| `shared_experts` | `19.775%` | `0.00781` | `42.50 dB` |
| `routed_latent_proj` | `20.620%` | `0.00391` | `42.59 dB` |
| `router` | `20.197%` | `0.00098` | `42.43 dB` |
| `embeddings` | `20.143%` | `0.00195` | `42.68 dB` |
| `lm_head` | `20.087%` | `0.00195` | `42.32 dB` |
| `mtp_non_expert` | `20.209%` | `0.02930` | `41.57 dB` |
| `vision` | `19.595%` | `0.01562` | `42.25 dB` |
