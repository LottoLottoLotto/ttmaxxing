# Adding a Model to TTMaxxing (`ttmx`)

## 1. Walkthrough: How `nemochonk` Plugs In
A model plugin lives in `ttmx/models/<name>/` with three files and **zero edits** to `ttmx/core/` or `ttmx/api/`:

1. **`ttmx/models/nemochonk/model.toml`** — Declares capabilities, `interface_version = 1`, supported chip counts (`[4]`), checkpoint format (`["safetensors"]`), memory plan, and adapter/tokenizer entry points. `ModelRegistry` discovers it automatically and refuses any `interface_version` mismatch.
2. **`ttmx/models/nemochonk/loader.py`** — Exposes `NemoChonkTokenizer` (wrapping `FastTekkenV15`) implementing `format_chat`, `encode_text`, `decode`, and `split_thinking_and_final`.
3. **`ttmx/models/nemochonk/adapter.py`** — Implements `NemoChonkAdapter(TTModelAdapter)` composing shared blocks from `ttmx.blocks` (`gdp`, `dsa`, `moe`, `wide_norm`, `mtp`, `sampling`) and `ttmx.backend.ttnn` (`DeviceSession`, `ChipLockManager`).

## 2. Verification: `ttmx check-model <name>` & Gates
A new model is only considered "done" when it passes:
1. `python3 ttmx/tests/test_import_lint.py` (strict one-way dependency check).
2. `python3 preflight_check.py ttmx/models/<name>/adapter.py` (no raw trace calls, DM-RISC kernel stack `<= 256 B`).
3. `python3 -m ttmx.cli check-model <name> --mode fake` (manifest, `interface_version`, memory plan, API contract).
4. Card conformance gates (`--mode card` / model gate): CPU-reference parity, `verify == plain` + rollback exactness, two-pass 276-length sweep, K10 8K drift, 8K needle over HTTP, `0` `allocator.cpp:110` warnings, and clean `emx` launch + chat + `SIGTERM` stop.

## 3. Concrete Estimate: Adding `Qwen3.8-Flash-Next`
Because `ttmx/blocks/` and `ttmx/tiers/` already own the hard primitives, adding `ttmx/models/qwen38_flash_next/` reuses ~80% of the stack:

| Component | Reused As-Is From `ttmx` | New Code Needed for `Qwen3.8-Flash-Next` |
|---|---|---|
| Engine core, HTTP API, `emx` manifest, KV pool, snapshots, scheduler | **100% reused** (`ttmx/core/`, `ttmx/api/`, `deploy/emx/ttmx.yaml`) | `0 LOC` |
| GDN linear attention, K1 MoE, wide/HC norms, MTP, exact `min_p` | **~85% reused** (`ttmx/blocks/{gdp,moe,wide_norm,mtp,sampling}`) | ~300 LOC for Qwen3.8 SwiGLU (3-matrix `gate/up/down` vs NemoChonk's 2-matrix squared-ReLU) + Hyper-Connection `hc_read`/`hc_write` |
| Sparse attention (QSA) & host PLE n-gram table | Reuses `ttmx/blocks/dsa` pattern + `ttmx/tiers/EngramTier` | ~350 LOC for QSA block-score selection + PLE host row gather (ported from MIT `strata-fnx/tt/fnx/tt/{qsa,ple}.py`) |
| Hybrid card/CPU routed experts (if using all 512 in BFP8) | Reuses `ttmx/tiers/CpuExpertTier` (M4) | ~100 LOC placement config in `model.toml` |
| Plugin glue (`model.toml`, `loader.py`, `adapter.py`) | Template from `ttmx/models/nemochonk/` | ~250 LOC (`HF` tokenizer wrapper + `Qwen38Adapter`) |
| **Total new code** | — | **~1,000 LOC** (vs ~15,000 LOC from scratch) |
