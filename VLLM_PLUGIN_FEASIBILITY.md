# Feasibility Study: Porting NemoChonk-Nano-95B to `vllm-tt-plugin` vs Extending Our Own Server

**Pinned image inspected (CPU-only, zero card access):**
`ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe`

**Exact software versions in image (verified):**
- `vllm`: `0.1.dev14163+gf52987ac0` (`/home/container_app_user/vllm/vllm/__init__.py`)
- `vllm-tt-plugin`: `/home/container_app_user/vllm/plugins/vllm-tt-plugin/src/vllm_tt_plugin/` (12 modules)
- `transformers`: `4.57.1`
- `mistral_common`: `1.11.4`

---

## Executive Summary & Recommendation

**Verdict:** Using `vllm-tt-plugin` **as-is** in the pinned image is **blocked on four hard architectural walls** for NemoChonk-Nano-95B:
1. **Speculative decoding is hard-asserted OFF** in `vllm_tt_plugin/platform.py:342-344` (`assert not vllm_config.speculative_config`) — adopting the plugin without forking it would **forfeit MTP-3 speculative decoding** (`69.2 / 64.3 tok/s` greedy/sampled vs `49.9 tok/s` plain, a **39% single-stream decode regression**).
2. **Recurrent / Mamba state (`MambaSpec`) is hard-rejected** in `vllm_tt_plugin/model_runner.py:444-448` (`if not isinstance(group.kv_cache_spec, AttentionSpec): raise ValueError(...)`), and `prefill_forward` / `decode_forward` do not receive request/slot lifecycle hooks for per-sequence recurrent GDP/conv states (`slot_remap` is only passed inside `if perform_device_sampling:` in `async_decode.py:434-454`).
3. **Chunked prefill is disabled** (`platform.py:339-341`, `model_runner.py:252`: `assert self.scheduler_config.enable_chunked_prefill is False`) and `TTScheduler` (`scheduler.py:67-100`) enforces strict prefill-only or decode-only steps — so the plugin's scheduler does not even give mixed prefill+decode chunking.
4. **NemoChonk checkpoint format (`params.json` + `tekken.json` v15, no HF `config.json` with `architectures`)** cannot pass `TTPlatform.check_and_update_config` (`platform.py:394-411`, which mutates `hf_config.architectures` in-place to `"TT" + arch`) without a custom HF config shim and `mistral_common` / `Tekkenizer` compatibility verification (NemoChonk uses Tekken v15; `vllm/tokenizers/mistral.py:15` imports `InstructTokenizerV13`).

**Recommended route `[INFERRED]`:** **Extend our own server (`server/app.py`)** with a lightweight continuous-batching scheduler (`max_num_seqs = 2..8`, strict prefill-only / decode-only turns — the exact same scheduling policy `TTScheduler` uses!), per-slot GDP/DSA/MTP state pool, and batch-size traces. That preserves **100% of our release-precision decode/MTP/prefill performance (`69 tok/s` decode, `2,040 tok/s` 8K prefill, `1,890 tok/s` 32K prefill)** at ~1/3 the engineering risk and zero upstream plugin fork maintenance. Only revisit `vllm-tt-plugin` if Lotto specifically requires full vLLM OpenAI ecosystem parity (structured outputs / xgrammar, Prometheus metrics, LoRA, multi-node DP) AND is willing to fork `vllm-tt-plugin` to add `MambaSpec` + `speculative_config` + `TTNemoChonkForCausalLM`.

---

## 0. Actual `vllm-tt-plugin` & Generator Interface (Verified from Source)

### Plugin Registration & Worker Lifecycle
- **Entry points** (`plugins/vllm-tt-plugin/pyproject.toml:25-30`, `entrypoints.py:9-25`):
  - `vllm.general_plugins`: `vllm_tt_plugin.entrypoints:register` -> `register_tt_models_from_plugin()` (`model_registry.py:17-21`)
  - `vllm.platform_plugins`: `vllm_tt_plugin.entrypoints:platform_plugin` -> `"vllm_tt_plugin.platform.TTPlatform"`
- **Architecture resolution** (`platform.py:394-411`): prepends `"TT"` to `vllm_config.model_config.hf_config.architectures` and verifies registration in `ModelRegistry`.
- **Hard platform assertions** (`platform.py:339-349`):
  - `enable_chunked_prefill` forced `False` (`platform.py:339-341`; asserted `False` in `model_runner.py:252`)
  - `assert not vllm_config.speculative_config` (`platform.py:342-344`)
  - `assert tensor_parallel_size == 1 and pipeline_parallel_size == 1` (`platform.py:345-348`; TT models handle TP internally over `mesh_device`)
  - `assert not vllm_config.lora_config` (`platform.py:349`)
- **Scheduler** (`platform.py:27`, `scheduler.py:67-142`): `TTScheduler` overrides `schedule()` to run **strictly prefill-only OR decode-only batches** (`_schedule_prefill_only` hides `self.running`, `_schedule_decode_only` hides `self.waiting`).
- **Model loading** (`loader.py:15-47`): `TTModelLoader.load_model()` calls:
  ```python
  model_class.initialize_vllm_model(
      model_config.hf_config,
      device_config.device,          # ttnn MeshDevice opened by TTWorker.init_device (worker.py:99)
      max_batch_size,                # scheduler_config.max_num_seqs * data_parallel
      max_seq_len=model_config.max_model_len,
      tt_data_parallel=data_parallel,
      optimizations=optimizations,   # "performance" | "accuracy" | None
  )
  ```
- **KV cache spec & allocation** (`worker.py:130-220`, `model_runner.py:351-580`):
  - Model may implement `@classmethod def get_kv_cache_spec(cls, vllm_config) -> dict[str, KVCacheSpec] | None` (`worker.py:141-204`; e.g., `HybridAttentionForCausalLM.get_kv_cache_spec` in `tt_transformers/tt/generator_vllm.py:159`, `Gemma4ForCausalLM.get_kv_cache_spec` in `gemma4/tt/generator_vllm.py:285`).
  - `TTModelRunner._validate_kv_cache_groups()` (`model_runner.py:441-449`) enforces **`isinstance(group.kv_cache_spec, AttentionSpec)`** on every group.
  - Allocation calls `model.allocate_kv_cache_per_layer(per_layer_specs)` (`model_runner.py:482-483`) or legacy `model.allocate_kv_cache(shape, dtype, num_layers)` (`model_runner.py:497`).
- **Execution & warmup interface** (`model_runner.py:1947-2004, 2545-2593`, `async_decode.py:421-496`):
  - `model.prefill_forward(tokens, page_table, kv_cache, enable_trace, prompt_lens, start_pos, [page_tables_per_layer], [sampling_params], [empty_slots])` (`model_runner.py:1957-2004`)
  - `model.decode_forward(tokens, page_table, kv_cache, start_pos, enable_trace, read_from_device, [page_tables_per_layer], [sampling_params], [prompt_tokens], [output_tokens], [reset_batch], [slot_remap])` (`async_decode.py:421-478`)
  - Optional `model.read_decode_output(tt_out, async_read=True)` for async D2H overlap (`async_decode.py:481-485`)
  - `model.warmup_model_prefill(enable_trace=..., ...)` and `model.warmup_model_decode(enable_trace=..., ...)` (`model_runner.py:2582-2593`)

---

## 1. What Maps Directly for NemoChonk

| Component | Mapping to `vllm-tt-plugin` | Code Evidence | Caveats |
|---|---|---|---|
| **Paged KV cache for DSA (8 layers) & MTP (1 layer)** | **Maps directly** via `get_kv_cache_spec()` + `allocate_kv_cache_per_layer()` (`FullAttentionSpec` for the 8 DSA layers + 1 MTP layer, `num_kv_heads=1, head_size=256`). | `worker.py:141-204`, `model_runner.py:482-483`, `gemma4/tt/generator_vllm.py:285, 479` | Our DSA and MTP caches are already paged (`k_cache_paged`/`v_cache_paged`, block size 64). |
| **Sampling (host or on-device)** | **Maps mostly directly.** Host `Sampler` (`model_runner.py:313`) supports temperature, top-p, top-k, min-p, penalties, logprobs, and xgrammar bitmasks. On-device sampling (`sample_on_device_mode`, `platform.py:420-428`) passes `TTSamplingParams` (`temperature, top_k, top_p, penalties, seed`) to `decode_forward`. | `model_runner.py:313, 1080-1135`, `async_decode.py:434-454` | `TTSamplingParams` does **not** include `min_p` (our NemoChonk default is `min_p=0.05` on device in `nemochonk_shard_minp.cpp`), so `min_p` would fall back to host logits D2H (`262K` vocab × `B` floats/step) unless `TTSamplingParams` is extended. |
| **Chat template & Mistral tokenizer** | **Partial.** Upstream vLLM has `vllm/tokenizers/mistral.py` (`Tekkenizer`, `mistral_common 1.11.4`), `mistral_tool_parser.py`, and `mistral_reasoning_parser.py`. | `vllm/tokenizers/mistral.py:15-19, 259`, `vllm/tool_parsers/mistral_tool_parser.py`, `vllm/reasoning/mistral_reasoning_parser.py` | **UNVERIFIED for NemoChonk's Tekken v15:** `vllm/tokenizers/mistral.py:15` imports `InstructTokenizerV13` and `transformers==4.57.1` predates NemoChonk's model class; would need verification that `mistral_common 1.11.4` + vLLM's Mistral parser match our verified `FastTekkenV15` token IDs and `[THINK]...[/THINK]` tags. |
| **Strict prefill-or-decode scheduling** | **Maps directly.** `TTScheduler` never mixes prefill and decode in one step, matching our separate `prefill_chunked` and traced decode graphs. | `scheduler.py:67-142` | — |

---

## 2. What Has NO Slot in `vllm-tt-plugin` (and How Each Could Be Carried)

| NemoChonk Feature | Why It Has No Slot in `vllm-tt-plugin` | Upstream vLLM v1 Capability at `f52987ac0` | How It Could Be Carried (If Porting) |
|---|---|---|---|
| **Per-sequence recurrent GDP state (`32 × [1,6,128,64]` FP32 `S`) & conv state (`32 × conv_packed`)** | `TTModelRunner._validate_kv_cache_groups()` (`model_runner.py:444-448`) **raises `ValueError`** on anything other than `AttentionSpec`. Neither `prefill_forward` (`model_runner.py:1957-2004`) nor `decode_forward` (when host-sampling, `async_decode.py:434-454`) receives slot IDs or `slot_remap` after `InputBatch.condense()` (`input_batch.py:371-407`) compacts finished requests! | Upstream vLLM v1 **does** define `MambaSpec` (`vllm/v1/kv_cache_interface.py:274-301`, with `shapes`, `dtypes`, `mamba_cache_mode="none"|"align"|"all"`, `num_speculative_blocks`) for hybrid SSM+Attention models (e.g., Jamba/Bamba/Qwen3-Next). | **Must fork `vllm-tt-plugin`**: (a) relax `_validate_kv_cache_groups` (`model_runner.py:445`) to allow `MambaSpec`; (b) pass `mamba_block_table` (or always pass `slot_remap` + `reset_slots` unconditionally, not only under `perform_device_sampling`) into both `prefill_forward` and `decode_forward`; (c) allocate a `[max_batch, ...]` pool of GDP `S` and `conv_packed` tensors on device indexed by slot/block ID. |
| **DSA Indexer Key Cache (`8 × [max_seq, 64]` FP32 `ik_dev` + paged indexer)** | `FullAttentionSpec` only tracks `(K, V)` with uniform `head_size=256`; DSA also needs a separate `head_size=64` indexer-K cache per layer. | Multi-group `KVCacheConfig` supports distinct `FullAttentionSpec` groups with different `head_size` (`worker.py:137-150`, `model_runner.py:368-381`). | **Workable via a second `FullAttentionSpec` group** (`head_size=64, num_kv_heads=1`) in `get_kv_cache_spec()`, or kept inside the model's `allocate_kv_cache_per_layer()` alongside the DSA KV cache (`~256 MiB` total for 32K × 8 layers, small). |
| **MTP-3 Speculative Decode (`verify_m2/m4`, adaptive K, GDP/conv/DSA rollback)** | **Hard-blocked:** `platform.py:342-344` executes `assert not vllm_config.speculative_config`. `TTModelRunner` has **zero** proposer/verifier loop, assumes 1 token per request per decode step (`model_runner.py:1035`: `# no speculative decoding in this path`), and returns `[B, 1]` tokens. | Upstream vLLM v1 has `vllm/v1/spec_decode/` (`EagleProposer`, `DraftModelProposer`, `SpecDecodeMetadata`), which runs on GPU via `GPUModelRunner` — **not** wired into `TTModelRunner`. | **Two options, both heavy:** (a) Hide MTP-3 *inside* `decode_forward`? **Cannot work cleanly** because vLLM's scheduler advances each sequence by **1 token** per `execute_model()` step (unless `num_speculative_tokens` is enabled in `SchedulerOutput`, which triggers the `speculative_config` assert); (b) **Fork `vllm-tt-plugin`** to lift `platform.py:342`, wire `SpecDecodeMetadata` through `TTModelInput` / `TTScheduler` / `TTModelRunner`, and pass per-request `num_draft_tokens` + `accepted_counts` for rollback. |
| **Our Prefix Reuse (GDP `S` + `conv_packed` + DSA KV + MTP KV snapshot)** | `platform.py:496-525` disables prefix caching unless `model_capabilities["supports_prefix_caching"]` is True; even if enabled, vLLM's block-hash prefix cache only shares **KV blocks**, NOT recurrent GDP `S` / `conv_packed` states (unless `MambaSpec` with `mamba_cache_mode="align"`/`"all"` is also ported into `TTModelRunner`). | Upstream `MambaSpec` supports `mamba_cache_mode="align"` / `"all"` (`kv_cache_interface.py:294-298`) for prefix caching of recurrent states. | **Must fork `vllm-tt-plugin`** to integrate `MambaSpec` block tables with vLLM's `KVCacheManager` prefix-caching allocator. |
| **Trace Capture per Batch Size & Allocation Guard** | `TTModelRunner` expects the model to manage its own traces inside `warmup_model_prefill`/`warmup_model_decode` (`model_runner.py:2582-2593`) and **always pads decode to `max_batch_size`** (`input_batch.py`, `model_runner.py:1205`). | Not applicable (TT-specific). | Fits the plugin's fixed-`max_batch_size` decode trace pattern *for plain decode*, **but** our `prefill_chunked` allocates temporary DRAM buffers (releasing/recapturing decode traces around chunked prefill). In `vllm-tt-plugin`, `prefill_forward` would either need fixed-shape pre-allocated traced prefill OR trace release/recapture inside `prefill_forward` (which works, as `TTModelRunner` doesn't hold traces itself — the model does). |

---

## 3. Effort & Risk Comparison `[INFERRED]`

| Dimension | Route A: Port to `vllm-tt-plugin` (Forked) | Route B: Extend Our Own Server (`server/app.py`) |
|---|---|---|
| **Core engine work (needed in BOTH routes)** | Batching `NemoChonkModelTT` + `NemoChonkSpecRunner` for `B = 2..4` (or `8`): batched GDP/DSA/MoE/MTP decode kernels & traces, per-slot `S`/`conv`/KV pool. | **Identical core device work** (`B = 2..4` batched decode + per-slot `S`/`conv`/KV pool). |
| **Extra integration / plumbing effort** | **High (~1–2 weeks):** Fork `vllm-tt-plugin` (`platform.py`, `worker.py`, `model_runner.py`, `async_decode.py`, `scheduler.py`) to add: (1) `MambaSpec` + recurrent slot lifecycle & `slot_remap`, (2) `speculative_config` + multi-token `SchedulerOutput` + MTP-3 rollback, (3) `TTNemoChonkForCausalLM` + HF `config.json` shim + Tekken v15 verification, (4) `min_p` in `TTSamplingParams`, (5) `prefill_chunked` trace lifecycle compatibility. | **Low (~2–3 days):** Add a ~200-line continuous-batching scheduler loop (`waiting` + `running`, strict prefill-only / decode-only turns — identical to `TTScheduler`) + `asyncio.Queue` per request + `/metrics` endpoint + tool-call / reasoning-parser polish in `server/app.py`. |
| **Risk to our hard-won performance & accuracy** | **Medium-High:** Any regression in vLLM's `InputBatch.condense` / `slot_remap` silently corrupts GDP recurrent state across concurrent users; host-sampling fallback for `min_p` would add `262K`-vocab D2H every step; `speculative_config` plumbing in `TTModelRunner` is completely untested upstream. | **Low:** Every kernel, trace guard (`DeviceSession`), zero-allocation audit, `min_p` exactness (`250/250`), MTP-3 adaptive K (`8/8` exact), and 276-length prefill gate (`all_pass=True`) stays untouched and directly testable. |
| **Upgrade / maintenance burden** | **High:** Carrying a private fork of `vllm-tt-plugin` against fast-moving `tt-inference-server` images. | **Low:** Self-contained ~1,000-line server depending only on stock `ttnn` + FastAPI/uvicorn (already in the pinned image). |

---

## 4. What Each Route Gives Lotto

| Capability | Route A: `vllm-tt-plugin` (Forked) | Route B: Extending `server/app.py` |
|---|---|---|
| **Continuous batching (prefill-or-decode turns)** | Built-in (`TTScheduler`, `scheduler.py:67-142`) — **no** mixed chunked prefill+decode in this image (`enable_chunked_prefill=False`). | Straightforward (~200 LOC async scheduler with identical prefill-or-decode policy, plus our **existing** `prefill_chunked` at `2,040 tok/s` 8K / `1,890 tok/s` 32K!). |
| **MTP-3 Speculative Decode (`69 tok/s` greedy / `64 tok/s` sampled)** | **Blocked** unless `vllm-tt-plugin` is forked to add `speculative_config` + multi-token verify/rollback. | **Works day 1** (already gated `8/8` exact with adaptive K and `250/250` `min_p` exactness). |
| **OpenAI API coverage** | Full upstream vLLM OpenAI server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, streaming SSE, `logprobs`, `n > 1`, `best_of`, `stop`, `response_format` / xgrammar structured outputs, cancellation). | Core OpenAI `/v1/chat/completions` (streaming & non-streaming, `reasoning_content`, `usage`, `timings`, `stop`, `temperature`/`top_p`/`min_p`, prefix reuse). Adding `logprobs` / `/v1/completions` / client disconnect cancellation is ~100 LOC; full xgrammar structured outputs would be extra work if needed. |
| **Tool calling** | Built-in `mistral_tool_parser.py` (needs Tekken v15 verification against NemoChonk's `[TOOL_CALLS]` format). | Not yet wired in `server/app.py`; adding NemoChonk's `[TOOL_CALLS]` parser from our verified `FastTekkenV15` is ~80 LOC. |
| **Metrics & observability** | Built-in Prometheus `/metrics` (TTFT, TPOT, queue depth, KV cache utilization, prefix cache hit rate). | Currently returns per-request JSON `timings` + `/health`; adding a Prometheus `/metrics` endpoint is ~50 LOC. |
| **Multi-model reuse (Glimmer, Qwen3.8 Flash-Next)** | Helpful *only* for standard attention models without custom recurrent/MTP paths (e.g., Glimmer plain decode, though Glimmer's DFlash-2 drafter hits the same `assert not speculative_config` wall!). Qwen3.8 Flash-Next (hybrid GDN + sparse attn + MoE + MTP + host-offloaded experts) hits the exact same `MambaSpec` + `speculative_config` walls as NemoChonk. | Our server architecture (per-slot recurrent + paged-KV + MTP + `DeviceSession` lifecycle) transfers directly to Qwen3.8 Flash-Next. |
