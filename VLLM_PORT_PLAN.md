# NemoChonk-Nano-95B vLLM + Tenstorrent Plugin Port & Concurrency Plan

**Status:** PLAN — awaiting reviewer sign-off before building M1 (zero card access taken).
**Scope:** Local branches in local clones only. Nothing pushed, no GitHub forks/PRs, no uploads. Our existing `server/app.py` remains the default server and is untouched except where code is shared cleanly.

---

## 1. Base Chosen & Why

**Chosen base:** **Lotto's P150 forks** (not the stock plugin in the pinned image):
1. `LottoLottoLotto/tt-model-plugins`, branch `lottolabs/qwen4-35b-a3b-p150` (`d2c9d04`), local read-only clone at `/home/ttuser/work/upstream/lotto-forks/tt-model-plugins` -> create local working branch `local/nemochonk-p300x2`.
2. `LottoLottoLotto/vllm`, branch `lottolabs/qwen4-35b-a3b-p150` (`637ba0880a`), which adds only **4 files (`+110/-35` lines)** on top of `tenstorrent/vllm 03fa3af2e1` (`vllm/config/speculative.py`, `vllm/v1/core/sched/scheduler.py`, `vllm/v1/engine/detokenizer.py`, `vllm/v1/engine/output_processor.py`) -> apply as a local patch/overlay on a local working copy (or build local wheel) inside the pinned container image (`ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe`), keeping the pinned `tt-metal` / `ttnn` runtime (`8c48a109`) completely unchanged.

**Why this base (verified in `VLLM_PLUGIN_FEASIBILITY.md` Section 5):**
- The stock plugin in the pinned image hard-blocks every NemoChonk feature (`assert not speculative_config`, `AttentionSpec`-only KV, `enable_chunked_prefill=False`, no recurrent slot lifecycle, no `min_p`).
- Lotto's `lottolabs/qwen4-35b-a3b-p150` branch **already implements and tests** all five mechanisms needed by NemoChonk:
  - Host-side per-sequence recurrent state slots (`_req_state_slot`, `_alloc_prefill_state_slots`, `_release_dead_state_slots`, `_decode_state_slot_remap` in `model_runner.py:243-246, 915-1047`) — 100% chip-agnostic.
  - MTP speculative decode (`platform.py:676-777`, `model_runner.py:1269-1334, 3320-3425`, plus multi-token stop-string fixes in `LottoLottoLotto/vllm` `e56f609bc7`).
  - Block-aligned chunked prefill interleaved with decode (`platform.py:50-92`, `scheduler.py:124-160`).
  - Exact recurrent-state prefix caching with block-epoch verification (`prefix_resume.py:1-362`, `scheduler.py:122`).
  - Exact on-device `min_p` sampling (`model_runner.py:305-316, 1561-1605`) and `"P300x2": (1, 4)` mesh support (`worker.py:741`).

---

## 2. Model Wrapper: `TTNemoChonkForCausalLM`

Located in `/home/ttuser/work/nemochonk/nemochonk_tt/vllm_model.py` (imported by `vllm_tt_plugin` when `/home/ttuser/work/nemochonk` is on `PYTHONPATH`). Wraps `NemoChonkModelTT` + `NemoChonkSpecRunner` + `prefill_chunked` without duplicating kernel or layer code.

### 2.1 Class Capabilities & Lifecycle
- `model_capabilities = {`
  - `"supports_chunked_prefill_batched": True` (generalized from `supports_chunked_prefill_single_device_batched`),
  - `"supports_exact_device_sampling": True`,
  - `"supports_sampled_speculation": True`,
  - `"supports_prefix_caching": True`,
  - `}`
- `_HYBRID_KV_CACHE_GROUPS_ENABLED = False` (all 8 DSA layers share one uniform `FullAttentionSpec` group, so vLLM emits one `block_ids[0]` per request).

### 2.2 Required Interface Methods

| Method | Signature (matches `loader.py` / `model_runner.py` / `worker.py`) | Behavior for NemoChonk |
|---|---|---|
| **`initialize_vllm_model`** | `@classmethod (cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None)` | Wraps `mesh_device` in `DeviceSession.adopt(mesh_device)` (tracks traces/guards without closing `TTWorker`'s device), loads `NemoChonkModelTT` (release precision default; optional `NEMOCHONK_QUANT_MODE=q4h` env), allocates per-slot GDP `S` & `conv_packed` pools (`max_batch_size` slots), instantiates `NemoChonkSpecRunner`, configures `prefix_resume.REGISTRY.configure(align=2048, block_size=64, max_snapshots=32)`. |
| **`get_max_tokens_all_users`** | `@classmethod (cls, model_name, num_devices, tt_data_parallel, max_model_len, max_num_seqs)` | Returns total paged-KV token budget fitting cleanly inside our `~6.0 GiB/chip` free DRAM headroom after weights + per-slot GDP states (e.g. `max(max_model_len, 65536)` for `B=1`, `65536`–`131072` for `B=2..8`; `block_size=64`, MQA `1 × 128` BF16 = `16 KB/block/layer` -> `128 KB/block` across 8 DSA layers = `256 MiB` for 131K tokens total!). |
| **`get_kv_cache_spec`** | `(self) -> dict[str, KVCacheSpec]` | Returns 8 uniform `FullAttentionSpec(block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)` entries (`dsa_0`..`dsa_7`). One uniform group means vLLM assigns a single `block_ids[0]` list per request. |
| **`allocate_kv_cache_per_layer`** | `(self, per_layer_specs)` | Allocates on the `(1, 4)` mesh (replicated): (a) 8 DSA paged `(K, V)` pools `[num_blocks, 1, 64, 128]` BF16, (b) 8 DSA paged indexer-K pools `[num_blocks, 1, 64, 64]` FP32, and (c) 1 MTP paged `(K, V)` pool `[num_blocks, 1, 64, 128]` BF16 — all sharing the **same `num_blocks` index space** (`block_ids[0]`). Binds them into `NemoChonkModelTT` and `MTPHeadTT`. |
| **`warmup_model_prefill`** | `(self, kv_cache, enable_trace=False, can_sample_on_device=False)` | Phase 1 (`enable_trace=False`): compiles chunked prefill shapes in descending order `(4096, 2048, 1024, 512, 64)` (our proven P4 fix keeping `verify_m4_short` hot) and runs zero-allocation audit on `step_verify_M`. Phase 2 (`enable_trace=True`): no-op for prefill (prefill uses untraced dynamic chunks with fixed-address decode buffers, avoiding per-request trace recapture). |
| **`warmup_model_decode`** | `(self, kv_cache, max_batch_size, num_blocks, enable_trace=False, can_sample_on_device=False)` | Phase 1 (`enable_trace=False`): runs untraced compile + zero-allocation audit for `M=1` plain decode, `M=2`/`M=4` verify, MTP draft head, and (in M4) `B=2/4/8` batched decode. Phase 2 (`enable_trace=True`): captures decode/verify/MTP traces via `DeviceSession.capture_trace()` after all buffers are pre-allocated. |
| **`prefill_forward`** | `(self, tokens, page_table, kv_cache, prompt_lens, empty_slots=None, ...)` | Maps each request row `i` to device state slot `s = empty_slots[i]`. Checks `prefix_resume.REGISTRY.take()` if starting at `start_pos > 0` (restores GDP `S` + `conv_packed` into slot `s`). Selects chunk size (`_choose_chunk_size`, 2048/4096 aligned) and runs `prefill_chunked` directly into the vLLM-owned `page_table` blocks (`block_ids[0]`), writing DSA K/V, DSA indexer-K, and MTP K/V in place on device (zero KV D2H). Publishes `prefix_resume.REGISTRY.put()` at completed 2,048-token boundaries. For final chunk, updates MTP hidden state for slot `s` and returns last-position logits (or device-sampled token). |
| **`decode_forward`** | `(self, tokens, start_pos, page_table, kv_cache, enable_trace=True, slot_remap=None, exact_sampling=None, ...)` | Applies `slot_remap` (updating logical row -> physical device slot mapping, zero tensor copies!). Runs traced `M=1` (M1) or `B=2/4/8` (M4) decode reading/writing slot `s`'s GDP `S`/`conv_packed` and `page_table` blocks. If `exact_sampling` is provided, runs `nemochonk_shard_minp.cpp` on-device and returns sampled token IDs; otherwise returns `[B, 1, vocab]` logits for host `Sampler` (logprobs / structured output fallback). |
| **`mtp_step`** | `(self, token_id, drafts, position, block_ids, request=None, req_id=None, slot_remap=None)` | Runs our verified `NemoChonkSpecRunner` cycle for slot `s`: verifies `[token_id, *drafts]` (`M = 1 + K`, `K ∈ {1, 3}`) via traced `verify_m2` / `verify_m4`, applies exact greedy or exact `min_p` rejection sampling (`spec_sample.py` with `request.spec` counter-based RNG), performs bit-exact GDP/conv/DSA/MTP rollback to `pos + n_accept`, computes adaptive next `K ∈ {1, 3}`, drafts `next_drafts` (`len = K`), and returns `(emitted, next_drafts)`. |
| **`exact_sampling_available` / `sampled_mtp_available`** | `() -> bool` | Both return `True` once `nemochonk_shard_minp.cpp` is bound (M1/M2). |

---

## 3. How Key NemoChonk Subsystems Are Carried

### 3.1 Per-Sequence Recurrent State (GDP `S` + `conv_packed`)
- **Memory per slot per chip:** `32 layers × [1, 6, 128, 64]` FP32 `S` = **`48.0 MiB/slot/chip`** + `32 × conv_packed` (`~1.5 MiB/slot/chip`) + MTP hidden (`~12 KB`) = **`~49.5 MiB/slot/chip`**.
  - At `B = 8` slots: **`396 MiB/chip`** (`< 7%` of our `6.0 GiB/chip` free DRAM headroom!).
- **Slot lifecycle:** `TTModelRunner._req_state_slot` (`model_runner.py:243-246`) assigns each `req_id` a stable integer slot `s ∈ [0, max_num_seqs)`.
  - On prefill: `prefill_empty_slots` tells `prefill_forward` which slot `s` to write (resetting `S` & `conv_packed` to zero for `start_pos == 0`, or continuing slot `s` for multi-chunk prefill).
  - On decode: `slot_remap` tells `decode_forward` / `mtp_step` which slots occupy rows `0..B-1` after `InputBatch.condense()` removes finished requests — we index the `[max_slots, ...]` state pool by slot ID (zero state copying).
  - On finish/preemption: `_release_dead_state_slots()` (`model_runner.py:915-939`) returns the slot to the free list.

### 3.2 DSA Indexer Cache & MTP KV Cache
- Both are co-paged with the 8 DSA `(K, V)` caches using the **exact same `num_blocks` and `block_ids[0]`** (`block_size = 64`):
  - `dsa_ik_paged[l]`: `[num_blocks, 1, 64, 64]` FP32 (`16 KB/block/layer`, `128 KB/block` across 8 layers).
  - `mtp_k_paged`, `mtp_v_paged`: `[num_blocks, 1, 64, 128]` BF16 (`32 KB/block` total).
- At `65,536` total pooled tokens (`1,024` blocks): DSA KV (`128 MiB`) + DSA indexer K (`128 MiB`) + MTP KV (`32 MiB`) = **`288 MiB/chip`** total!
- Because every block ID `b` owns all three caches together, vLLM's `KVCacheManager` eviction, preemption, and `PrefixResume` block-epoch validation protect all three automatically.

### 3.3 MTP Adaptive-K Speculation with Rollback
- In M2, `TTNemoChonkForCausalLM` exposes `mtp_step()` returning `(emitted, next_drafts)` where `len(next_drafts) ∈ {1, 3}` (our existing adaptive-K policy: `K=3` after `>=2` accepted, `K=1` after `0–1` accepted).
- In `model_runner.py`, 4 equality checks (`len(drafts) == self.speculative_depth` at lines `1280, 2854, 2886, 2954`) are relaxed to `1 <= len(drafts) <= self.speculative_depth`, using `k = len(drafts)` for `needed_pages`, `num_sched`, and `_speculation_remaining`. Upstream `vllm/v1/core/sched/scheduler.py` already schedules `len(req.spec_token_ids)` speculative tokens per step, so adaptive K works cleanly through vLLM without touching vLLM's core scheduler!
- Rollback remains inside `NemoChonkSpecRunner` (our already bit-exact GDP/conv snapshot + DSA/MTP position rewind).

### 3.4 Prefix Reuse of Recurrent State
- Uses `vllm_tt_plugin.prefix_resume.REGISTRY` (`prefix_resume.py:1-362`, attached in `scheduler.py:122`):
  - `align = 2048` (exact multiple of `block_size = 64`), `max_snapshots = 32` (host RAM: `32 × 198 MiB = 6.3 GiB` out of `249 GiB` host RAM).
  - During `prefill_forward`, after every completed `2,048`-token boundary `S`, `TTNemoChonkForCausalLM` snapshots slot `s`'s GDP `S` + `conv_packed` to host RAM (D2H `~49.5 MiB/chip` -> `~26 ms` at `1.9 GB/s` only at cache-publish time, off decode critical path; or async/selective at fork hints) and calls `REGISTRY.put(tokens[:S], block_ids[:S//64], payload)`.
  - On a subsequent request sharing `tokens[:S]`, `REGISTRY` verifies every KV block's epoch is untouched (proving DSA K/V, DSA indexer-K, and MTP K/V in those blocks are intact), grants read-only `block_ids[:S//64]` with `num_computed_tokens = S`, and `prefill_forward` calls `REGISTRY.take()` to H2D-restore GDP `S` + `conv_packed` (`~8.4 ms` at `23.5 GB/s` 4-chip H2D!) and prefill only the suffix `tokens[S:]`.

### 3.5 Exact On-Device `min_p` Sampling
- `model_runner.py:1563` currently hard-imports `models.demos.blackhole.qwen36.tt.device_sampling`.
- We decouple this via a 10-line model hook (`self.model.build_exact_sampling_request(params, owner, seed, outputs, prompt)`), falling back to the Qwen import when absent.
- `TTNemoChonkForCausalLM` maps vLLM's `SamplingParams` (`temperature`, `top_p`, `min_p`, `top_k`, `seed`, penalties) to our verified `nemochonk_shard_minp.cpp` + `spec_sample.py` (`250/250` draw-exact), while seamlessly falling back to vLLM's host `Sampler` whenever `logprobs`, `logit_bias`, `structured_outputs` (xgrammar), or `allowed_token_ids` are requested.

### 3.6 `DeviceSession` & Zero-Allocation-Under-Trace Rules
- **Lifecycle adoption:** `TTWorker` owns `open_mesh_device` / `close_mesh_device` (`worker.py:780-813`). We add `DeviceSession.adopt(mesh_device)` in `nemochonk_tt/lifecycle.py` so `TTNemoChonkForCausalLM` enforces all trace safety invariants without double-closing the device:
  - Every trace capture uses `DeviceSession.capture_trace()` (`try/finally` guarantees `end_trace_capture` on any exception).
  - `assert_no_active_trace()` guards every dynamic allocation path.
  - `release_all_traces()` is registered on `atexit`, `SIGTERM` handler, and `TTWorker.__del__` / `close_mesh_device` (`worker.py:505-510`) so **no trace is ever open when `close_mesh_device` runs**.
- **Prefill & trace coexistence:** Decode/verify traces use fixed pre-allocated input/output buffers; `prefill_chunked` writes KV/state in place and never runs while a trace capture is active. Before enabling `trace_mode: decode_only` in M1/M2/M4, every new traced path passes the zero-allocation audit (`allocator.cpp:110` warnings = `0`).
- **Static pre-flight:** Any new or modified custom kernel (e.g. batched decode kernels in M4) passes `preflight_check.py` (`<= 256 B` DM-RISC local stack + paper CB protocol table) and the staged protocol (`S1` tiny 30s -> `S2` 1-chip -> `S3` 4-chip -> full model + dispatch ping).

---

## 4. Config & Tokenizer Shim (`params.json` + Tekken v15)

The NemoChonk checkpoint directory (`/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview/`) contains `params.json` and `tekken.json` (v15) — **no HF `config.json`**, and the pinned container's `mistral_common 1.11.4` predates Tekken v15 `ModelSettingsBuilder`.

1. **HF Config Shim (`/home/ttuser/work/nemochonk/vllm_config/config.json`, generated deterministically from `params.json`):**
   - Passed via `--hf-config-path /home/ttuser/work/nemochonk/vllm_config` (model directory stays read-only).
   - Fields: `model_type: "nemochonk"`, `architectures: ["TTNemoChonkForCausalLM"]`, `vocab_size: 262144`, `hidden_size: 3072`, `num_hidden_layers: 8` (attention layers for KV accounting), `num_attention_heads: 32`, `num_key_value_heads: 1`, `head_dim: 128`, `max_position_embeddings: 131072`, `bos_token_id: 1`, `eos_token_id: 2`, `nemochonk_model_dir: "/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview"`.
   - Registered in `transformers.AutoConfig` (`CONFIG_MAPPING.register("nemochonk", NemoChonkConfig)`) inside `TTPlatform.register_models()`.
2. **Tokenizer Shim (`nemochonk_tt/vllm_tokenizer.py` — `NemoChonkTokenizer(TokenizerLike)`):**
   - Registered via vLLM's built-in `TokenizerRegistry.register("nemochonk", "nemochonk_tt.vllm_tokenizer", "NemoChonkTokenizer")` (`vllm/tokenizers/registry.py:45`), invoked with `--tokenizer-mode nemochonk`.
   - Wraps our already-verified `FastTekkenV15` (`nemochonk_tt/tekken_fast.py`) directly — **zero dependency on `mistral_common 1.11.4` and zero lossy conversion to HF `tokenizer.json`**.
   - Implements `TokenizerLike`: `encode`, `decode`, `convert_tokens_to_ids`, `convert_ids_to_tokens`, `get_vocab`, `all_special_ids`, `all_special_tokens`, `apply_chat_template` (supporting `reasoning_effort` via `chat_template_kwargs`), and incremental detokenization for streaming SSE.
   - Companion parsers: `NemoChonkReasoningParser` (`[THINK]` id=34 ... `[/THINK]` id=35) and `NemoChonkToolParser` (`[TOOL_CALLS]`).
3. **Mandatory CPU Pre-M1 Gate (`scripts/test_vllm_tokenizer_eq.py`):**
   - Before touching the cards for M1, assert **100% exact token-ID equality** between `NemoChonkTokenizer` (loaded through `vllm.tokenizers.get_tokenizer(..., tokenizer_mode="nemochonk")`) and `FastTekkenV15` on:
     - All 8 server-benchmark prompts (chat-formatted with `reasoning_effort="medium"` and `"high"`),
     - All 4 model-card prompts,
     - Multi-turn conversations (system + user + assistant + user),
     - Special tokens (`[BOS]`, `[EOS]`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `[MODEL_SETTINGS]`, `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`), Unicode/emoji/code, and round-trip incremental streaming decode.

---

## 5. Exact List of Plugin & vLLM Changes Needed (`file:line`)

### 5.1 Local `tt-model-plugins` Changes (branch `local/nemochonk-p300x2` from `d2c9d04`)

| File : Line | Current Code | Required Change |
|---|---|---|
| `src/vllm_tt_plugin/platform.py:45-92` | `_apply_chunked_prefill_policy()` only enables chunked prefill when `mesh in {"N150", "P100", "P150"}` or `(1, 1)` and caps `max_num_batched_tokens` at `2048`. | Allow `mesh in {"P300x2", "(1, 4)"}` when `model_capabilities.get("supports_chunked_prefill_batched", False)` (and allow `max_num_batched_tokens` up to `4096` for NemoChonk's `C=4096` chunk). |
| `src/vllm_tt_plugin/platform.py:465-480` | `register_models()` registers Qwen/Mistral/Gemma/Llama architectures. | Register `"TTNemoChonkForCausalLM"` / `"NemoChonkForCausalLM"` -> `"nemochonk_tt.vllm_model:TTNemoChonkForCausalLM"`, register `NemoChonkConfig` in `AutoConfig`, and call `TokenizerRegistry.register("nemochonk", "nemochonk_tt.vllm_tokenizer", "NemoChonkTokenizer")`. |
| `src/vllm_tt_plugin/platform.py:676-777` | Speculative config gate hardcodes `QWEN36_MTP=1`, Qwen geometry allowlist (`(2048,16,32,...)`, etc.), and `is_qwen4_batched_mtp`. | Add a clean branch for `model_type == "nemochonk"`: allow `method="mtp"`, `num_speculative_tokens in (1, 2, 3)` on `P300x2` (`DP=1`), without requiring `QWEN36_MTP=1` or Qwen geometry tuples. |
| `src/vllm_tt_plugin/scheduler.py:133-160` | `_mamba_block_aligned_split()` hardcodes `2048` alignment and `_tt_qwen_batched_prefill` flag. | Read alignment from `additional_config.get("_tt_chunk_align", 2048)` (default `2048`, supporting `2048`/`4096` for NemoChonk). |
| `src/vllm_tt_plugin/model_runner.py:1279-1285, 2854, 2886, 2954` | Requires exact `len(drafts) == self.speculative_depth` for single-seq MTP. | Relax to `1 <= len(drafts) <= self.speculative_depth` (using `k = len(drafts)` for `needed_pages`, `num_sched`, and `_speculation_remaining`) so NemoChonk's **adaptive K (`K ∈ {1, 3}`)** works natively. |
| `src/vllm_tt_plugin/model_runner.py:1561-1565` | Hard-imports `models.demos.blackhole.qwen36.tt.device_sampling`. | Check `getattr(self.model, "build_exact_sampling_request", None)` first; fall back to Qwen import only if absent. |
| `src/vllm_tt_plugin/worker.py:505-510` | `TTWorker.__del__` calls `close_mesh_device` directly. | Call `self.model_runner.model.release_all_traces()` (if present) BEFORE `close_mesh_device` so traces are always released cleanly on shutdown/error. |

### 5.2 Local `vllm` Overlay Changes (`LottoLottoLotto/vllm` `637ba0880a`)
- Only the 4 upstream-overlay files from `LottoLottoLotto/vllm` (`637ba0880a`, `+110/-35` lines):
  - `vllm/config/speculative.py` (`+59/-1`: allow `method="mtp"` / `"dflash"` on TT platform)
  - `vllm/v1/core/sched/scheduler.py` (`+2/-1`: expose `_mamba_block_aligned_split` / speculative scheduling)
  - `vllm/v1/engine/detokenizer.py` (`+20/-21`) & `vllm/v1/engine/output_processor.py` (`+30/-12`: fix stop-string trimming under multi-token speculation)
- Zero additional core `vllm` edits needed!

---

## 6. Batch Sizes, Trace Capture & M4 Placement Model (TP=4 vs PP=4 vs 2×2)

### 6.1 Batch Sizes & Trace Capture Plan
- **M1–M3 (`max_num_seqs=1`):** Capture 3 fixed traces at startup (all buffers pre-allocated, zero alloc audit):
  - `decode_b1_m1` (`B=1, M=1` plain decode)
  - `verify_b1_m2` (`B=1, M=2` MTP `K=1` verify)
  - `verify_b1_m4` (`B=1, M=4` MTP `K=3` verify) + `mtp_draft_b1`
- **M4 (`max_num_seqs ∈ {2, 4, 8}`):**
  - Capture one decode trace per configured `max_num_seqs` bucket (`decode_b2`, `decode_b4`, `decode_b8`; padded to bucket size as `TTModelRunner` expects).
  - For `B=2`, also evaluate `mtp_step_b2` (`K=1`, `M=2` per seq = 4 rows total, matching our existing `verify_m4` compute shape!).
  - **Trace DRAM budget:** each trace program descriptor is `~20–40 MiB` inside `trace_region_size = 512 MiB` (fits comfortably inside our `6.0 GiB/chip` free headroom).

### 6.2 M4 Across-Card Placement Model: TP=4 vs PP=4 vs 2×2 (DP=2 × TP=2) `[INFERRED]`

**Hardware & memory facts (verified in `HARDWARE.md` & `PLACEMENT_STUDY.md`):**
- `4` Blackhole chips (`1×4` 2-link Ring), `31.0 GiB/chip` allocatable (`124.0 GiB` total).
- NemoChonk release-precision weights: **`99.6 GiB` total** (`24.9 GiB/chip` at TP=4 or PP=4).
- Current measured single-stream `B=1` TP=4 decode: **`19.54 ms/step`** (`51.2 tok/s` runner; `49.9 tok/s` server), of which ~`5.3 ms` is CCL `all_reduce` (`~100` calls), ~`6.8 ms` GDP, ~`7.3 ms` MoE+dense+DSA+wide.

| Placement | Fits Release Precision (`99.6 GiB`)? | Per-Chip Memory (`B=8`, 64K KV) | Est. `B=1` Latency (`tok/s`) | Est. `B=4` Per-Stream / Agg (`tok/s`) | Est. `B=8` Per-Stream / Agg (`tok/s`) | vLLM Plugin Fit & Kernel Cost |
|---|---|---|---|---|---|---|
| **1. TP=4 (current)** | **Yes** (`24.9 GiB/chip`) | `24.9 + 0.40 (GDP) + 0.29 (KV) = 25.6 GiB/chip` (`5.4 GiB` free) | **`19.5 ms` (`51 tok/s`)** (measured) | `~26–30 ms` -> **`~33–38 / 133–154 tok/s`** (dense weights amortized `4×`; MoE reads `~2.5×` unique experts via `40–50%` overlap; CCL still `~5.3 ms`!) | `~36–44 ms` -> **`~23–28 / 182–222 tok/s`** | **Native fit:** `vllm` sees `DP=1, TP=1` on `P300x2 (1,4)`. Reuses 100% of our existing TP=4 kernels, only adding `B`-row batching to GDP/DSA/MoE! |
| **2. PP=4 (18 sublayers/chip, 4 micro-batches)** | **Yes** (`24.9 GiB/chip`) | `24.9 + 0.40 + 0.29 = 25.6 GiB/chip` (`5.4 GiB` free) | `~27–32 ms` (`31–37 tok/s` — **slower**: saves `5.3 ms` CCL but `4×` weight bytes/chip/layer!) | `~30–35 ms` / 4 micro-batches -> **`~28–33 / 114–133 tok/s`** (bubble-free at `B >= 4`; 1/4 active chips at `B=1`!) | `~45–55 ms` -> **`~18–22 / 145–178 tok/s`** (4× weight streaming per chip still limits MoE at `B=8`!) | **Poor fit:** Requires rewriting every layer for single-chip unsharded shapes + inter-chip P2P pipeline scheduler + breaks single-stream latency by `~40%`. |
| **3. 2×2 (DP=2 × TP=2)** | **NO — OOM!** (`99.6 / 2 = 49.8 GiB/chip > 31.0 GiB`!) | Infeasible at release precision (`BFP8` experts). Only feasible if experts are quantized to **BFP4** (`~56 GiB / 2 = 28.0 GiB/chip`, tight `3.0 GiB` free). | N/A at release precision | Only viable in **Quant Phase (BFP4 experts)**: 2 independent TP=2 lanes (`~2×` throughput, `~30 ms` latency). | Only viable with BFP4 experts | Requires `vllm_tt_plugin` lane-DP mode (`tt_data_parallel=2`) + BFP4 expert quality gate first. |

**M4 Placement Verdict:**
- **TP=4 is the clear winner for release-precision concurrency (`B = 2, 4, 8`)**: `2×2` does not fit in DRAM at release precision, and `PP=4` hurts `B=1` latency by ~40% while offering no throughput advantage over TP=4 (in fact, TP=4 amortizes dense/GDP/LM-head weight reads across `B` rows *and* splits MoE weight streaming `4×` across all 4 chips' DRAM bandwidth = `1.4 TB/s` aggregate!).
- Revisit `2×2 (DP=2 × TP=2)` only *if* a future BFP4 expert quantization passes quality gates and brings total model footprint under `~55 GiB`.

---

## 7. Staged Milestones & Quantitative Gates

All card runs obey standing rules: 1 process on cards, pinned image digest, `DeviceSession` lifecycle, zero allocation under trace (`allocator.cpp:110` warnings = `0`), staged kernel protocol, **3-reset budget for this phase (0 used; reviewer performs all recoveries)**.

### M0 (CPU-only, before touching cards)
- Create local working branches in `/home/ttuser/work/upstream/lotto-forks/tt-model-plugins` (`local/nemochonk-p300x2`) and local `vllm` 4-file overlay.
- Generate `/home/ttuser/work/nemochonk/vllm_config/config.json` shim from `params.json`.
- Implement `nemochonk_tt/vllm_tokenizer.py` (`NemoChonkTokenizer`) + `NemoChonkReasoningParser` + `NemoChonkToolParser`.
- **Gate M0:** `scripts/test_vllm_tokenizer_eq.py` passes **100% token-ID equality** vs `FastTekkenV15` across all 8 benchmark prompts, 4 model-card prompts, multi-turn chats, and special-token edge cases.

### M1: Single-Sequence Plain Decode + Chunked Prefill via vLLM OpenAI Server
- Apply the 7 plugin edits (Section 5.1) on local branch `local/nemochonk-p300x2`.
- Implement `TTNemoChonkForCausalLM` (`nemochonk_tt/vllm_model.py`) with `prefill_forward`, `decode_forward` (`B=1`), `warmup_*`, and `DeviceSession.adopt()`.
- Launch vLLM OpenAI server (`--served-model-name nemochonk --tokenizer-mode nemochonk --max-num-seqs 1 --max-model-len 32768`).
- **Gates M1:**
  1. **Exactness:** First token AND 64-token greedy continuation **100% token-for-token identical** to `server/app.py` on all 8 benchmark prompts.
  2. **Long-context needle:** 8K needle (`COBALT-7392841`) **PASS** over vLLM's `/v1/chat/completions` HTTP endpoint.
  3. **TTFT:** Within **10%** of `server/app.py` at `2K` (`<= 1.36 s` vs `1.24 s`), `8K` (`<= 4.42 s` vs `4.02 s`), and `32K` (`<= 19.07 s` vs `17.33 s`).
  4. **Decode speed & host-loop isolation:** Within **10%** of `server/app.py` plain decode (`>= 44.9 tok/s` vs `49.9 tok/s`), AND report **vLLM host-loop overhead separately** (`step_wall_ms - device_trace_ms`, expected `~2.0–2.3 ms/step`).
  5. **Safety:** `0` `allocator.cpp:110` warnings, clean `SIGTERM` shutdown with all traces released and all 4 `/proc/driver/tenstorrent/{0..3}/pids` empty.

### M2: MTP-3 Adaptive-K Speculation + Exact On-Device `min_p` via vLLM
- Wire `mtp_step` (with adaptive `K ∈ {1, 3}`) and `build_exact_sampling_request` (`nemochonk_shard_minp.cpp`) into `TTNemoChonkForCausalLM`.
- **Gates M2:**
  1. **Greedy exactness:** **8/8** benchmark prompts 100% token-for-token identical to M1 plain decode through vLLM HTTP API.
  2. **Sampled exactness:** `min_p` on-device sampling matches host reference (`50/50` or distributionally exact) and passes stop-string / reasoning-tag checks under multi-token emission.
  3. **Decode speed:** Within **10%** of `server/app.py` (`>= 62.3 tok/s` greedy vs `69.2`; `>= 57.9 tok/s` sampled vs `64.3`).
  4. **Safety:** `0` `allocator.cpp:110` warnings, clean shutdown.

### M3: Exact Prefix Caching (Including Recurrent GDP State) via vLLM
- Wire `prefix_resume.REGISTRY` (`put` at 2,048-token boundaries, `take` on suffix resume) in `prefill_forward`.
- **Gates M3:**
  1. **Exactness vs fresh:** For shared prefixes (`2048+512`, `4096+256`, `8192+128`), 64-token greedy continuation on the cached-prefix request is **100% identical** to a fresh uncached request.
  2. **Reporting & safety:** `usage.prompt_tokens_details.cached_tokens` reports the exact cached boundary (`2048`/`4096`/`8192`), TTFT drops to suffix-only + `~8.4 ms` H2D state restore, and evicted/overwritten KV blocks are caught by epoch checks (tested explicitly by forcing eviction).

### M4: Concurrency (`B = 2, 4, 8`) with Per-Sequence State (TP=4)
- Extend `NemoChonkModelTT` decode path (GDP `k2_gdp`, DSA `dsa.py`, MoE `k1_moe`, wide residual `d2_wide`) to batched `B ∈ {2, 4, 8}` with per-slot state indexing (`slot_ids` from `_req_state_slot` + `slot_remap`) — every kernel change follows the staged protocol (`preflight_check.py` -> S1 tiny 30s -> S2 1-chip -> S3 4-chip -> full model).
- Enable chunked prefill interleaving (`enable_chunked_prefill=True`, 2,048-aligned chunks) so incoming long prompts do not stall active decode batches.
- **Gates M4:**
  1. **Per-sequence isolation (bit-exactness):** Every sequence in a concurrent `B = 2`, `B = 4`, and `B = 8` batch (mixed lengths, staggered arrivals, mid-batch completions triggering `InputBatch.condense` + `slot_remap`) produces **100% identical** 64-token greedy output to running that sequence alone at `B = 1`.
  2. **Throughput & latency:** Report per-stream `tok/s`, aggregate `tok/s`, TTFT under load, and `B=2` MTP-1 (`mtp_step_b2`) if enabled.
  3. **Safety:** Zero allocation warnings across all batch sizes and transitions, clean shutdown, `0` leaked slots.
