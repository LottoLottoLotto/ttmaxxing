# NemoChonk-Nano-95B-A7B-Preview — Architecture Brief

**Reference Repository (fetched read-only):** `https://github.com/mistral/Mistral5-NemoChonk-Preview.git`  
**Local Path:** `/home/ttuser/work/upstream/mistral-nemochonk-vllm`  
**Commit SHA:** `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (`NEMOCHONK!!`)  
**Model Config:** `/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview/params.json`

---

## 1. Trunk Topology & Sublayer Pattern

`params.json` specifies `n_layers = 72`, `dim = 3072`, `vocab_size = 262144` (untied `tok_embeddings` & `output`), `max_position_embeddings = 1048576`, `unemb_logits_in_fp32 = true`, and:
```
hybrid_layer_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
```
Exact sublayer counts (`len = 72`):
- **`32 × M` (`gdp`):** Gated DeltaProduct recurrent mixer (`num_householder = 3`).
- **`8 × *` (`dsa`):** Sparse Multi-Query Attention (`n_heads=16, n_kv_heads=1, head_dim=256, nope`) with top-2048 FP8 indexer.
- **`28 × E` (`shortcut_moe`):** Latent Shortcut MoE (`512` routed MXFP4 experts, top-10 + 1 shared expert).
- **`4 × -` (`dense_ffn`):** Dense non-gated clamped squared-ReLU FFN (`hidden_dim = 12288`) at sublayers `1, 3, 69, 71`.
- **Plus `1` MTP layer** (`mtp_layers.0.*`, `depth = 3`): 1 DSA + Shortcut MoE layer.

*(Note: `model.py:1196` groups consecutive sublayers via `blocks_of_sublayers(hybrid_layer_pattern)`, which is why MoE weights appear under `layers.{5,7,9,12,14,...}.experts.*`.)*

---

## 2. Component-by-Component Brief & P150 Qwen4 Mapping

### 2.1 `gdp` Recurrent Layer (Gated DeltaProduct) — **Has equivalent in P150 Qwen4 (`qwen36/tt/gdn/`), extended for `num_householder=3`**
- **Source:** `vllm/models/mistral/mistral_large5/nvidia/gdp.py:1-140`.
- **Params (`params.json`):** `n_qk_heads = 24`, `n_v_heads = 24`, `qk_head_dim = 128`, `v_head_dim = 64`, `conv_kernel_size = 4`, `output_gate = "mamba2"`, `decay.activation = "softplus"`, `num_householder = 3`.
- **Per-token arithmetic (`gdp.py:121-139`):**
  1. Projections: `wq [3072, 3072]` (`24 × 128`), `wk [9216, 3072]` (`3 × 24 × 128`, 3 Householder keys!), `wv [4608, 3072]` (`3 × 24 × 64`, 3 Householder values!), `w_beta [72, 3072]` (`3 × 24`), `w_decay [24, 3072]`, `wo_gate [1536, 3072]`, `wo [3072, 1536]`.
  2. Depthwise causal `conv1d` (`kernel_size = 4`) on Q (`3072`), K (`9216`), V (`4608`).
  3. **3 consecutive gated-delta-rule updates per token (`_expand_householder_updates`, `gdp.py:121-139`):**
     - Step 0 applies the token's softplus log-decay `g = -exp(A_log) * softplus(decay + dt_bias)` (`expanded_g[:, 0] = g`); steps 1 and 2 have `log_decay = 0` (pure Householder reflections without additional decay).
     - Each step `h ∈ {0, 1, 2}` updates the `24 × [128, 64]` recurrent state `S` via `S ← exp(g_h) * S + beta_h * k_h ⊗ (v_h - S^T k_h)`.
     - Only step 2 (`expanded_q[:, -1] = q`) reads out `o = S^T q`, followed by `RMSNormGated` (`o_norm [1536]`, Mamba2 SiLU gate from `wo_gate`) and `wo`.
- **Precision hazard (K10 long-decode gate mandatory!):** Identical to the P150 Qwen4 GDN bug (`835b7db9` in `p150-tt-metal`): Blackhole BF16 `ELWADD` rounds away from zero and truncates small decays `exp(g)` near `1.0`, causing state drift over long decodes. Recurrent state `S` (`24 × 128 × 64` = `196,608` floats/layer) and decay/Householder updates **MUST** stay in **FP32**.

### 2.2 `dsa` Sparse Attention & FP8 Indexer — **Has equivalent in P150 Qwen4 (`qwen4/qsa_indexer.py`)**
- **Source:** `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py:1-90`, `indexer.py`.
- **Params (`params.json`):** `n_heads = 16`, `n_kv_heads = 1` (MQA!), `head_dim = 256`, `nope = "nope"` (no RoPE), `dsa.topk = 2048`, `dsa.n_heads = 4`, `dsa.head_dim = 128`, `dsa.norm_eps = 1e-6`, `dsa.fp8_indexer = true`, `dsa.fp8_kv_cache = true`, `dsa.sharing = "full"` on all 8 `*` layers (sublayers `5, 12, 21, 30, 39, 48, 57, 64`).
- **Arithmetic:**
  1. Indexer (`indexer.q_input_norm`, `wq_b [512, 3072]` = `4 × 128`, `wk [128, 3072]`, `k_norm [128]`, `weights_proj [4, 3072]`) scores all past tokens in FP8/BF16 and selects the top-2048 positions (`topk_indices_buffer [tokens, 2048]`, `sparse_mqa.py:5-8`).
  2. MQA (`wq [4096, 3072]`, `wk [256, 3072]`, `wv [256, 3072]`, `wo [3072, 4096]`) attends ONLY to the `<= 2048` selected `[K | V]` rows (`sparse_mqa.py:10-20`).
  3. Because `n_kv_heads = 1`, KV cache is tiny (`528 B/tok/layer` in FP8 or `1,024 B/tok/layer` in BF16; only 8 layers!).

### 2.3 Shortcut Latent MoE + Clamped Squared-ReLU — **NEW (differs from P150 Qwen4 MoE)**
- **Source:** `vllm/models/mistral/mistral_large5/nvidia/moe.py:1-135`, `mlp.py:17-65`.
- **Params (`params.json`):** `num_experts = 512`, `num_experts_per_tok = 10`, `routed_scale = 3.16`, `expert_latent_dim = 768`, `expert_latent_rms_norm = true`, `expert_hidden_dim = 4096`, `num_shared_experts = 1`, `shortcut_moe_pos1 = true`, `experts_fake_quant = "mxfp4"`, `renorm_strategy = "NORMALIZED_SIGMOID"`, `router_bias_space = "score"`, `ffn_type = "squared_relu"`, `squared_relu_tanh_clamp_scale = 16.0`.
- **Arithmetic:**
  1. **Routing (`_sigmoid_bias_topk_kernel`, `moe.py:50-100`):** FP32 router logits `gate(x) [512]`, selection key = `sigmoid(logits) + router_biases` (score space!), top-10 selected; weights = `sigmoid(logits[topk]) / sum(sigmoid(logits[topk])) * 3.16` (note: bias is used for selection ONLY, not in the output weights!).
  2. **Latent bottleneck:** Input `x [3072]` → `routed_expert_down_proj [768, 3072]` → `routed_expert_norm [768]` → 10 selected experts (`w1 [4096, 768]`, `clamped_relu2`, `w2 [768, 4096]`) → weighted sum → `routed_expert_up_proj [3072, 768]` + `shared_experts` (`w1 [4096, 3072]`, `clamped_relu2`, `w2 [3072, 4096]`).
  3. **Activation (`_clamped_relu2`, `mlp.py:32-38`):** `relu(16.0 * tanh(x.float() / 16.0)).square()` — non-gated (ONLY 2 matrices `w1, w2` per expert, no `w3`!).
  4. **Shortcut MoE (`shortcut_moe_pos1 = true`):** Reads directly from the wide residual stream via `shortcut_moe_reader.read_logit` + `shortcut_moe_pre_norm` (`model.py:120-124, 249-250`), enabling overlap with the preceding attention/GDP branch.

### 2.4 Wide Residual Streams — **Has equivalent in P150 Qwen4 (`qwen4/hyper_connection.py`), simpler here**
- **Source:** `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py:1-120`, `model.py:120-124, 241-244`.
- **Params (`params.json`):** `num_residuals = 3`, `wide_embedding = false`, `write_init_scale = 0.01`, `retention = {init: 0.999, max_forget: 0.1}`.
- **Arithmetic:** Maintains 3 parallel residual streams `[B, 3, 3072]` (FP32 recommended on Blackhole!). Each branch reads a learned scalar linear combination (`read_logit [3]`) before RMSNorm, and writes back with learned scalar `write_logit [3]` and per-stream retention discount `retention_logit [3]`. Final readout uses `wide_residual_readout.read_logit [3]`. Much simpler than Qwen4's dynamic token-dependent Hyper-Connections (fixed 3-element scalar weights per branch!).

### 2.5 Multi-Token Prediction (`mtp`) — **Has equivalent in P150 Qwen4 (`qwen4/mtp.py`)**
- **Source:** `vllm/models/mistral/mistral_large5/nvidia/mtp.py:1-120`.
- **Params (`params.json`):** `n_layers = 1`, `depth = 3`, `is_moe = true`, `shortcut_moe = true`, `dsa` (`topk = 2048, fp8_kv_cache = false`).
- **Arithmetic:** Eagle-style sequential 3-step drafter: concatenates `[mtp_norm_e(embed(tok)), mtp_norm_h(hidden)]` (`6144`) → `mtp_linear [3072, 6144]` → 1 DSA + Shortcut MoE decoder layer (`mtp_layers.0.*`, 512 MXFP4 experts) → `mtp_norm` → shared `output.weight` LM head.
