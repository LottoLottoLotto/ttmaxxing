# Feasibility Study: Porting NemoChonk-Nano-95B to `vllm-tt-plugin` vs Extending Our Own Server

**Pinned image inspected (CPU-only, zero card access):**
`ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe`

**Exact software versions in image (verified):**
- `vllm`: `0.1.dev14163+gf52987ac0` (`/home/container_app_user/vllm/vllm/__init__.py`)
- `vllm-tt-plugin`: `/home/container_app_user/vllm/plugins/vllm-tt-plugin/src/vllm_tt_plugin/` (12 modules)
- `transformers`: `4.57.1`
- `mistral_common`: `1.11.4`

---

## Executive Summary & Recommendation (Revised After Inspecting Lotto's P150 Forks)

**Verdict (two-part):**
1. **Stock `vllm-tt-plugin` in the pinned image (Sections 0–4):** Blocked on four hard walls (`assert not speculative_config`, `AttentionSpec`-only KV groups, `enable_chunked_prefill=False`, no `min_p` in `TTSamplingParams`). Do **not** port to the stock plugin.
2. **Lotto's P150 forks (`LottoLottoLotto/tt-model-plugins` @ `d2c9d04` + `LottoLottoLotto/vllm` @ `637ba0880a`, Section 5):** **Already solved all four walls** for Qwen4-35B-A3B (the same hybrid GDN-recurrent + sparse-attention + MoE + MTP family):
   - Per-request recurrent state slots (`_req_state_slot`, `_alloc_prefill_state_slots`, `_decode_state_slot_remap`, `_release_dead_state_slots` — no `MambaSpec` needed).
   - MTP-1/2/3 + batch-2 MTP (`mtp_step_b2`) + sampled MTP verification (only `+110/-35` lines in `LottoLottoLotto/vllm` across 4 files).
   - 2,048-aligned chunked prefill with decode interleaving (`_mamba_block_aligned_split`, `QWEN4_DECODE_STEPS_PER_PREFILL_CHUNK`).
   - Exact recurrent-state prefix caching (`prefix_resume.py` `PrefixResume` / `REGISTRY` with block-epoch verification).
   - Exact on-device sampling including `min_p` (`_exact_sampling_request`), plus `"P300x2": (1, 4)` already in `worker.py:741`!

**Revised Recommendation `[INFERRED]`:**
- **The core device work (`B=2..4` batched GDP/DSA/MoE/MTP decode kernels + per-slot `S`/`conv`/KV pool) is 100% identical under both routes — build and gate that inside `NemoChonkModelTT` first.**
- **For the serving layer:**
  - **Choose Route A (Lotto's P150 forks)** if Lotto wants NemoChonk packaged as a standard Lottolabs `tt-model` bundle behind `emx` with full OpenAI API, tool calling, structured outputs, Prometheus `/metrics`, and `PrefixResume` parity (~3–5 days integration on top of the forks; `~5–11%` host-loop tax at NemoChonk's `16.8–38 ms` step time).
  - **Choose Route B (extend `server/app.py`)** only if Lotto prioritizes minimum time to first batched benchmark (~2–3 days, zero `vllm` wheel rebuild / Tekken v15 shim) or maximum single-stream decode speed (`~0.2 ms` vs `~2.2 ms` host loop, keeping adaptive K).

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


---

## 5. Analysis of Lotto's P150 Forks (`LottoLottoLotto/tt-model-plugins` & `LottoLottoLotto/vllm`)

**Repos & commits inspected read-only under `/home/ttuser/work/upstream/lotto-forks/`:**
- `LottoLottoLotto/tt-model-plugins`, branch `lottolabs/qwen4-35b-a3b-p150`, commit `d2c9d04`
- `LottoLottoLotto/vllm`, branch `lottolabs/qwen4-35b-a3b-p150`, commit `637ba0880a` (only **4 files, +110/-35 lines** on top of `tenstorrent/vllm 03fa3af2e1`: `vllm/config/speculative.py` `+59/-1`, `vllm/v1/core/sched/scheduler.py` `+2/-1`, `vllm/v1/engine/detokenizer.py` `+20/-21`, `vllm/v1/engine/output_processor.py` `+30/-12`)
- `LottoLottoLotto/tt-model-bundles` (`qwen3.6-35b-a3b-batched/tt-model.yaml`, `handoff/ref/r71__tt-model.yaml`)
- `handoff/P150_OPTIMIZATION_KNOWLEDGE.md:140-205` and `handoff/ref/native_engine__NATIVE_ENGINE_DESIGN.md:15-54`

### 5.1 How Lotto's Fork Solves Every Wall Found in the Stock Plugin

| Capability | How Lotto's Fork Implements It (Verified `file:line`) | Single-Chip-Specific vs Reusable on 4-Chip TP=4 |
|---|---|---|
| **Recurrent GDP & conv state slots** | Avoids `MambaSpec` entirely. `TTModelRunner._req_state_slot: dict[str, int]` (`model_runner.py:243-246`) tracks `req_id -> device_slot` (`0..tt_per_lane_max_num_seqs-1`): `_release_dead_state_slots()` (`model_runner.py:915-939`) frees slots on both `finished_req_ids` AND `preempted_req_ids`; `_alloc_prefill_state_slots()` (`model_runner.py:941-977`) retains continuation slots across chunked prefill and passes `prefill_empty_slots` (`model_runner.py:1555`); `_decode_state_slot_remap()` (`model_runner.py:1006-1047`) emits `slot_remap` whenever `InputBatch.condense()` moves rows. Tested in `tests/test_state_slots.py`. | **100% reusable as-is for 4-chip TP=4.** Slot ownership is purely host-side `req_id -> int` independent of chip count; each chip holds its sharded `S` (`[B, 6, 128, 64]`) & `conv_packed` indexed by slot. |
| **MTP / speculative decode** | `platform.py:676-777` enables `SpeculativeConfig(method="mtp", num_speculative_tokens in {1, 2, 3})` and `method="dflash"` (`{3, 7}`). `model_runner.py:137-151, 1269-1334, 2819-2827` passes `speculative_drafts` for single-sequence (`len(req_indices) == 1`) AND **batch-2 MTP** (`mtp_step_b2`, `len(req_indices) == 2`, `depth == 1`), plus sampled MTP (`sampled_mtp_available`, `model_runner.py:311-316`). Core `vllm` overlay `e56f609bc7` fixes stop strings under multi-token speculation (`detokenizer.py`, `output_processor.py`). | **Plumbing is chip-agnostic; Qwen checks are hardcoded.** `platform.py:748-775` checks Qwen4/Qwen3.6 geometry tuples and `QWEN36_MTP=1` (~15 LOC to generalize for NemoChonk). **Gap:** `speculative_depth` is static (`model_runner.py:150`), so our per-step **adaptive K** (`K=1` vs `K=3`) is not built in (fixed `K=3` works out of the box; adaptive K would need variable-length draft reporting). |
| **Chunked prefill & alignment** | `_apply_chunked_prefill_policy()` (`platform.py:50-92`) enables `enable_chunked_prefill=True` when `supports_chunked_prefill_single_device_batched=True`, `max_num_seqs > 1`, and `data_parallel_size == 1`. `TTScheduler._mamba_block_aligned_split()` (`scheduler.py:133-160`) aligns every non-final chunk to exact `2,048`-token boundaries so interleaved prefill runs the exact same chunk schedule as solo prefill, interleaved with `QWEN4_DECODE_STEPS_PER_PREFILL_CHUNK` (`128`) decode steps (`scheduler.py:129-132`). | **Reusable for 4-chip TP=4** because vLLM sees `DP=1, TP=1` (internal TP=4 across the `(1, 4)` mesh). Only the hardcoded `2048` boundary (`scheduler.py:156`) needs generalizing to `2048`/`4096` for NemoChonk's `C=4096` fast path. |
| **Prefix caching of recurrent state** | `prefix_resume.py:1-120` (`PrefixResume` / `REGISTRY`, attached in `scheduler.py:122`) wraps `kv_cache_manager`: model publishes `(length S, block_ids, block_epochs, host_payload)` keyed by SHA-256 of `tokens[:S]` (+ multimodal items); scheduler verifies untouched block epochs and hands out read-only KV blocks with `num_computed_tokens = S`; model calls `take()` at `S`. Supports up to `QWEN4_PREFIX_MAX_SNAPSHOTS` (`32`) snapshots (`r71__tt-model.yaml:106`). | **100% reusable for 4-chip TP=4.** Matches our exact NemoChonk prefix-reuse design (DSA/MTP KV blocks + GDP `S`/`conv` host payload), with multi-snapshot LRU and block-epoch safety already built! Note: requires `--enable-prompt-tokens-details` for `cached_tokens` reporting (`P150_OPTIMIZATION_KNOWLEDGE.md:155`). |
| **`min_p` & exact on-device sampling** | `model_runner.py:305-316, 1430-1436, 1561-1605` (`supports_exact_device_sampling`, `_exact_sampling_request`, `_exact_sampling_rows`) passes `SamplingRequest` (penalties, temperature, **`min_p`**, top-k, top-p, counter-based RNG) directly to the device sampler for decode and sampled MTP, falling back cleanly to host `Sampler` for `logprobs`/grammar/logit_bias/min_tokens. | **Mostly reusable; 1 Qwen import to decouple.** `model_runner.py:1563` hard-imports `models.demos.blackhole.qwen36.tt.device_sampling`; swapping to a model-provided adapter (~10 LOC) lets our `nemochonk_shard_minp.cpp` plug directly in. |
| **4-chip mesh & block budget** | `worker.py:726-786` (`get_mesh_grid`, `open_mesh_device`) **already includes `"P300x2": (1, 4)`** (`worker.py:741`) and opens the 4-chip mesh on local DP rank 0 while keeping `vllm` at `TP=1, DP=1`. | **Reusable as-is** for mesh open; `get_num_available_blocks_tt()` (`worker.py:515`) needs a NemoChonk entry (or env override like `QWEN4_KV_NUM_BLOCKS`). |
| **NemoChonk tokenizer & config** | `tt-model-plugins` includes a custom tokenizer hook (`src/vllm_tt_plugin/toks_tokenizer.py`) and `r71__tt-model.yaml` uses `--hf-config-path` + `--tokenizer`. | **Still needs work:** NemoChonk uses `params.json` + `tekken.json` v15 (no HF `config.json`), so we need a lightweight HF `config.json` shim (`architectures: ["NemoChonkForCausalLM"]`) + Tekken v15 verification against `FastTekkenV15`. |

### 5.2 Measured vLLM Host-Loop Overhead & Impact on NemoChonk

- **Source measurements:** `ref/native_engine__NATIVE_ENGINE_DESIGN.md:17, 44` and `P150_OPTIMIZATION_KNOWLEDGE.md:199` report vLLM's per-step host loop (`AsyncLLM` + IPC + `OutputProcessor` + SSE) at **`~2.2–2.3 ms/step`** vs **`~0.2 ms/step`** for a thin Python loop (`+2.0 ms/step` overhead) `[reported]`.
- **Quantitative impact on NemoChonk (`[INFERRED]` from our measured step times):**
  - **Single-stream plain decode (`19.5 ms` release / `16.8 ms` `Q4(h)`):** `+2.0 ms/step` = **`10.2%` tax (release: `51.2 -> ~46.5 tok/s`)** / **`11.9%` tax (`Q4(h)`: `59.6 -> ~53.2 tok/s`)**. (Note: `AsyncScheduler` decode overlap hides part of the scheduling half on plain decode, `docs/SCHEDULING.md:107-120`.)
  - **Single-stream MTP-3 decode (`37.8 ms/cycle` release, `~2.45 tok/cycle`):** `+2.0 ms/cycle` = **`5.3%` tax** (`64.8 -> ~61.6 tok/s`, amortized over `~2.45` tokens/cycle).
  - **Batched decode (`B = 2..4`, est. `~22–30 ms/step` across 2–4 concurrent streams):** `+2.0 ms/step` = **`6.7%–9.1%`** of step time, amortized across `B` users (`~0.5–1.0 ms/user-token`).
  - **Prefill (`4.02s` 8K / `17.33s` 32K):** `< 0.1%` (negligible).
- **Takeaway:** Unlike a 5 ms multi-chip Qwen4 step where `2.2 ms` is >40% (`P150_OPTIMIZATION_KNOWLEDGE.md:199`), at NemoChonk's `16.8–38 ms` step time the vLLM host loop is a **5%–11% tax** — noticeable on single-stream plain decode, small on MTP-3 and batched decode.

### 5.3 Revised Effort Estimate & Decision Matrix `[INFERRED]`

| Dimension | Route A (Revised): Port onto Lotto's P150 Forks (`tt-model-plugins` `d2c9d04` + `vllm` `637ba0880a`) | Route B: Extend Our Own Server (`server/app.py`) |
|---|---|---|
| **Shared device work (required either way)** | `B=2..4` batched decode kernels/traces + per-slot `S`/`conv`/KV pool inside `NemoChonkModelTT`. | **Identical** (100% reusable if we later switch from B to A). |
| **Serving / integration effort** | **~3–5 days** (down from 1–2 weeks on stock plugin): write `TTNemoChonkForCausalLM` adapter (`initialize_vllm_model`, `prefill_forward`, `decode_forward`, `mtp_step`, `allocate_kv_cache_per_layer`), generalize ~100 LOC of Qwen-specific allowlists/imports in `platform.py`/`model_runner.py`/`scheduler.py`, add HF `config.json` + Tekken v15 shim, build/install the 4-file `LottoLottoLotto/vllm` wheel overlay. | **~2–3 days**: ~200 LOC continuous-batching scheduler (same prefill-or-decode turn policy) + multi-slot `PrefixResume` + `[TOOL_CALLS]` parser + Prometheus `/metrics`. |
| **Risk** | **Medium:** vLLM wheel + `transformers 4.57.1` / Tekken v15 integration friction; fixed `K=3` (no adaptive K out of the box); `~5–11%` host-loop tax. | **Low:** Zero wheel/tokenizer friction; preserves adaptive K and `~0.2 ms` host loop; **but** diverges from Lottolabs' `tt-model` bundle + `emx` vLLM stack (must maintain custom OpenAI/tool/metrics/structured-output parity). |
| **Ecosystem / `emx` value** | **High:** Drop-in `tt-model` bundle format (`kind: vllm-plugin`), full OpenAI API, xgrammar structured outputs, Prometheus `/metrics`, proven `PrefixResume` with block-epoch safety, and `emx` compatibility. | **Moderate:** Fast, self-contained OpenAI `/v1/chat/completions` + `/metrics`, and a direct stepping stone toward `NATIVE_ENGINE_DESIGN.md` (`ttmx`) if Lotto later retires vLLM across all models. |
