# Adding a Model to TTMaxxing (`ttmx`)

## 1. Walkthrough: How `nemochonk` Plugs In Today
A model plugin lives in `ttmx/models/<name>/` with three files and **zero edits** to `ttmx/core/` or `ttmx/api/`:

1. **`ttmx/models/nemochonk/model.toml`** — Declares capabilities, `interface_version = 1`, supported chip counts (`[4]`), checkpoint format (`["safetensors"]`), memory plan, and adapter/tokenizer entry points. `ModelRegistry` discovers it automatically and refuses any `interface_version` mismatch.
2. **`ttmx/models/nemochonk/loader.py`** — Exposes `NemoChonkTokenizer` (wrapping `FastTekkenV15`) implementing `format_chat`, `encode_text`, `decode`, and `split_thinking_and_final`.
3. **`ttmx/models/nemochonk/adapter.py`** — Implements `NemoChonkAdapter(TTModelAdapter)` using `ttmx.backend.ttnn` (`DeviceSession`, `ChipLockManager`) and `ttmx.blocks` (currently lazy re-exports onto `nemochonk_tt/*`; physical migration into `ttmx/blocks/` and `ttmx/kernels/` is scheduled after the P1 `tt-metal` pin trial).

## 2. Verification: `ttmx test`, `ttmx check-model <name>` & Gates
Run the full cardless CPU test suite (import lint, core/mock, M2 contract, M2 borrowed-design invariants, MCKP planner & paired eval stats, `preflight_check.py`) with a single command:

```bash
ttmx test          # or: make test
```

A new model is only considered "done" when it passes:
1. `ttmx test` (all CPU suites + one-way import lint + `preflight_check.py` `0` violations).
2. `ttmx check-model <name> --mode fake` (manifest, `interface_version`, memory plan, API contract).
3. Card conformance gates: CPU-reference parity, `verify == plain` + rollback exactness, two-pass 276-length sweep, K10 8K drift, 8K needle over HTTP, `0` `allocator.cpp:110` warnings, and clean `emx` launch + chat + `SIGTERM` stop.

## 3. Honest Status of Reusable Components Today
- **Ready & reused 100% as-is today:** `ttmx/core/` (`interfaces`, `registry`, `snapshots`, `kv_pool`, `scheduler`, `planner`, `eval_stats`), `ttmx/api/` (OpenAI + Anthropic + Responses HTTP server, auth, strict `400`, `/metrics`), `ttmx/backend/ttnn/` (`DeviceSession`, `ChipLockManager`), `ttmx/backend/fake/`, and `deploy/emx/ttmx.yaml`.
- **Exists in `nemochonk_tt/` (aliased via `ttmx/blocks/` today, migrating post-P1):** GDP (`Nh=3`), DSA (`16:1` NoPE + top-2048 indexer), K1 MoE (`clamped_relu2`, 2-matrix), D2 wide-residual RMSNorm, MTP head, and position-keyed `spec_sample`.
- **Does NOT exist yet (stubbed / parked until M4/M5 after NemoChonk M3):** `ttmx/tiers/CpuExpertTier` (host MXFP4 CPU experts), `ttmx/tiers/EngramTier` (NVMe n-gram tables), SwiGLU 3-matrix MoE, and QSA block-score attention. Do not estimate reuse percentages against unbuilt modules; add each new model only after its required blocks/tiers exist and pass staged S1/S2/S3 gates.
