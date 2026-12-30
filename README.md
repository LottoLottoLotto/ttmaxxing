
# TTMaxxing (`ttmx`) — NemoChonk-Nano-95B on `4× Blackhole` (`2× P300c`)

## Default `tt-metal` Pin
- **Default (`cand`):** `ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4` (`v0.86.0-dev20261221`, commit `33a2dc1c`, `TT_METAL_TRACE_ALLOC_TRACKING=1`).
- **Legacy fallback (`--tt-metal-pin pinned`):** `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe` (`8c48a109`, v0.17.0).

## Running `ttmx` Cardless Tests
```bash
pip install --no-build-isolation --no-deps -e .
ttmx test          # or: make test (runs all 6 CPU suites + import lint + standalone kernel lint + preflight_check)
```

## Pulling & Serving Bare-Metal HF Bundles (`ttx.bundle/v1`)
```bash
# Pull any Tenstorrent bare-metal bundle from HuggingFace into ~/.cache/ttmx/bundles/
ttmx pull Lottolabs/DiffusionGemma-26B-A4B-TT-Baremetal-P150
ttmx list-bundles

# Serve directly (auto-pulls if not cached; supports full 256K context & OpenAI tool calling)
ttmx serve Lottolabs/DiffusionGemma-26B-A4B-TT-Baremetal-P150 --port 18098 --max-ctx 262144
```

### OpenAI Tool Calling (`tools`, `tool_choice`, `tool_calls`)
Both the standard `ttmx` server (`ttmx/api/server.py`) and the native bare-metal diffusion server (`ttmx/backend/diffusion.py`) support OpenAI `tools`, `tool_choice` (`"auto"`, `"none"`, `"required"`, or `{"type": "function", "function": {"name": "..."}}`), multi-turn `role: "tool"` messages, structured `tool_calls` (non-streaming & SSE), and `reasoning_content` separation (`<think>`, `<|thought|>`, Gemma `thought\n`).

## Serving via `ttmx` / `emx`
```bash
ttmx serve --model nemochonk --port 8010 --max-seq-len 262144
ttmx serve --model nemochonk --tt-metal-pin pinned --port 8010 --max-seq-len 33024  # legacy pin
emx engine validate deploy/emx/ttmx.yaml
```
