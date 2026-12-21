
# TTMaxxing (`ttmx`) — NemoChonk-Nano-95B on `4× Blackhole` (`2× P300c`)

## Default `tt-metal` Pin
- **Default (`cand`):** `ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4` (`v0.86.0-dev20261221`, commit `33a2dc1c`, `TT_METAL_TRACE_ALLOC_TRACKING=1`).
- **Legacy fallback (`--tt-metal-pin pinned`):** `ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe` (`8c48a109`, v0.17.0).

## Running `ttmx` Cardless Tests
```bash
pip install --no-build-isolation --no-deps -e .
ttmx test          # or: make test (runs all 6 CPU suites + import lint + standalone kernel lint + preflight_check)
```

## Serving via `ttmx` / `emx`
```bash
ttmx serve --model nemochonk --port 8010 --max-seq-len 262144
ttmx serve --model nemochonk --tt-metal-pin pinned --port 8010 --max-seq-len 33024  # legacy pin
emx engine validate deploy/emx/ttmx.yaml
```
