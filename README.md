# TTMaxxing (`ttmx`)

**Tenstorrent-native bare-metal and TT-NN inference engine** for Blackhole hardware (`1× P150a` and `4× Blackhole QuietBox 2`).

`ttmx` provides a single CLI and OpenAI-compatible HTTP/SSE server for pulling, managing, and serving Tenstorrent bare-metal **`ttx.bundle/v1`** and community **`tt-regen/v1`** models (zero TT-Metal / zero Docker / zero PyTorch on device), **[Drednauts RapidTT](https://github.com/drednauts-engineering/rapidtt)** multi-card P150a models, and TT-NN model plugins.

---

## Why `ttmx`? (`ttmx` vs `tt-cli` vs `vllm-tt-plugin`)

| Dimension | `tt-cli` (`tt` / `tt-model-manager`) | `vllm-tt-plugin` (vLLM + TT-NN) | `ttmx` (TTMaxxing) |
|---|---|---|---|
| **Role** | Bundle & Docker container launcher (not an inference engine) | Inference backend inside vLLM / TT-Metalium | **All-in-one CLI, bundle manager, and native bare-metal / TT-NN inference engine** |
| **Runtime Stack** | Launches Docker containers wrapping `vllm-tt-plugin` + TT-Metalium | Python vLLM + PyTorch + TT-NN + TT-Metalium + Docker | **Direct C++20 + 5-RISC Blackhole firmware** over KMD (**zero TT-Metal, zero Docker, zero PyTorch on device** for bare-metal bundles) |
| **Pull & Serve UX** | `tt serve Lottolabs/<model>-tt-model` (requires Docker + TT-Metal image) | Manual container + vLLM CLI flags + plugin branch | **`ttmx pull diffusiongemma-26b` → `ttmx serve diffusiongemma-26b`** (built-in catalog + `ttx.bundle/v1`) |
| **Cold Boot Time** | Minutes (Docker + TT-NN compile + trace capture) | Minutes (TT-NN graph compile + trace capture) | **`~1.9 s`** bare-metal cold boot to ready (self-heals even after `kill -9`) |
| **Block Diffusion LLMs** | Depends on wrapped engine (no native diffusion engine) | Not supported natively (autoregressive scheduler) | **First-class native engine** (`DiffusionGemma-26B-A4B`: `132–135 ms/step`, up to `207.7 tok/s`, **256K** ctx in `18.36 / 32 GiB`) |
| **Kernel Fusion & Quantization** | Delegated to wrapped container | Coarse TT-NN dtypes, op-by-op host dispatch | **Custom L1 mega-fusions, Dual-NOC multicast, per-op BFP4/BFP8** |
| **OpenAI API & Tool Calling** | Delegated to vLLM inside container | Full vLLM OpenAI server (tools, guided decoding, continuous batching) | **Built-in OpenAI `/v1/chat/completions`, SSE streaming, `tools`/`tool_calls`, `reasoning_content`, Prometheus `/metrics`** |
| **Prefix Caching** | Delegated to vLLM | vLLM paged KV prefix cache | **Bit-exact 64-token KV prefix cache + SWA ring snapshotting** (`16k` repeat prefill `9.1 s → 315 ms`, **`28.8×`** faster) |

> **Strictly a superset — you don't give up anything from `tt-cli` or `vllm-tt-plugin`:**
> - **TT-NN & Docker models still work natively:** `ttmx` includes full TT-NN / containerized TT-Metalium plugin serving (`ttmx serve --model nemochonk --tt-metal-pin cand|pinned`, `run_container.sh`, and `emx` integration).
> - **Any `ttx.bundle/v1` launcher works:** For non-diffusion bundles, `ttmx serve <bundle>` executes whatever `serve.command` (`run.sh`) is declared in `tt-bundle.yaml` — whether that launches a bare-metal `lib*_regen.so` engine, a TT-NN runtime, or a Dockerized `vllm-tt-plugin` container.
> - **Zero lock-in:** Keep TT-NN/Docker compatibility whenever you need it, and use zero-Docker, `<2 s`-boot bare-metal kernels + native block diffusion whenever you want maximum Blackhole performance.

---

## Features

- **Built-in Bare-Metal Model Catalog (`ttx.bundle/v1` & `tt-regen/v1`):** `ttmx list-models`, `ttmx pull <model-or-hf-repo>`, `ttmx list-bundles`, `ttmx remove-bundle`, and 1-command `ttmx serve <model>` covering 12 pre-registered P150a & QuietBox 2 bundles (`Lottolabs`, `tt-hous`, and `moconnor`).
- **RapidTT Multi-Card P150a Support (`drednauts-engineering/rapidtt`):** First-class `ttmx rapidtt` & `--backend rapidtt` integration for all 5 RapidTT models (`Qwen4-35B-A3B`, `Muse Glimmer 1.5`, `DeepSeek V4.1 Flash`, `Mistral 5 Nano`, `Mistral 5 Flash`) across 1, 2, or 4 Blackhole P150a cards (1–2 hosts) with vision, continuous batching (up to 32 users), host-RAM expert offloading, and OpenAI + Anthropic APIs.
- **Native Block-Diffusion Backend (`libdg_regen.so`):** Bare-metal C++20 + 5-RISC Blackhole firmware for `DiffusionGemma-26B-A4B-it` on 1× P150a (`132–135 ms/step`, up to `207.7 tok/s`, full **256K** context in `18.36 / 32 GiB` DRAM, bit-exact 64-token KV prefix caching + SWA ring snapshotting).
- **OpenAI-Compatible API:** `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`, `/v1/models`, `/v1/diffusion/stats`, `/tokenize`, `/metrics` (Prometheus), and `/health`. With `TTMX_API_KEY` set, `/slots`, `/admin/status` and `POST /admin/tenants/<id>/evict` need the key too.
- **OpenAI Tool Calling & Reasoning Separation:** Supports `tools`, `tool_choice` (`auto`, `none`, `required`, or forced function), multi-turn `role: "tool"` messages, structured `tool_calls` (non-streaming & SSE, Qwen/Hermes `<tool_call>` + Gemma `call:func{...}` + JSON), and `reasoning_content` extraction (`<think>`, `<|thought|>`, Gemma `thought\n`).
- **TT-NN & `emx` Integration:** Native 1-command **[EndpointMaxxing (`emx`)](https://github.com/LottoLottoLotto/endpointmaxxing)** integration (`ttmx emx setup && ttmx emx sync` using `emx`'s declarative `tt-bundle` format detection), plus full TT-NN plugin support for `NemoChonk-Nano-95B` on `4× Blackhole` (`2× P300c`).

---

## Installation

### Option 1 — Install via `pip`
```bash
pip install "git+https://github.com/LottoLottoLotto/ttmaxxing.git#egg=ttmx[bundles]"
```

### Option 2 — Prebuilt Standalone Binaries (P150 & QuietBox)
Download the target archive from [GitHub Releases](https://github.com/LottoLottoLotto/ttmaxxing/releases) (`ttmx-*-p150-linux-x86_64.tar.gz` or `ttmx-*-quietbox-linux-x86_64.tar.gz`), extract, and run `./install.sh`.

### Option 3 — From Source
```bash
git clone https://github.com/LottoLottoLotto/ttmaxxing.git
cd ttmaxxing
pip install --no-build-isolation --no-deps -e ".[bundles]"
```

Requires Python `>= 3.10`, `numpy`, and (for HF bundle pulling & tokenizers) `huggingface_hub` + `transformers`.

---

## Quick Start: Bare-Metal Models on P150a / QB2

```bash
# List built-in bare-metal bundles and registered model plugins
ttmx list-models

# Pull DiffusionGemma-26B-A4B-it bare-metal bundle from HuggingFace
ttmx pull diffusiongemma-26b

# Serve DiffusionGemma-26B natively on 1x Blackhole P150a (full 256K context)
ttmx serve diffusiongemma-26b --host 127.0.0.1 --port 18098 --max-ctx 262144

# Or pull & serve community tt-regen/v1 bundles (P150a or QuietBox 2)
ttmx serve qwen4-35b-p150 --port 20000
ttmx serve dory2-4b-p150 --port 20000
ttmx serve qwen4-35b-qb2 --port 20000
```

You can also pass any HuggingFace `ttx.bundle/v1` / `tt-regen/v1` repo ID or local bundle directory directly:

```bash
ttmx serve Lottolabs/DiffusionGemma-26B-A4B-TT-Baremetal-P150 --port 18098 --max-ctx 262144
ttmx serve /path/to/local/bundle --port 18098
```

### Built-In Bare-Metal Catalog (`ttx.bundle/v1` & `tt-regen/v1`)

| Alias | HuggingFace Bundle | Hardware | Mode | Max Context |
|---|---|---|---|---:|
| `diffusiongemma-26b` | `Lottolabs/DiffusionGemma-26B-A4B-TT-Baremetal-P150` | 1× Blackhole P150a | Diffusion (BFP4/BFP8) | `262,144` |
| `qwen4-35b-p150` | `tt-hous/qwen4-35b-a3b-p150-regen` | 1× Blackhole P150a | Autoregressive (regen/ttq) | `262,144` |
| `dory2-4b-p150` | `moconnor/dory2.0-4b-p150-regen` | 1× Blackhole P150a | Autoregressive (regen/ttq) | `262,144` |
| `qwen4-35b-qb2` | `moconnor/qwen4-35b-a3b-qb2-regen` | 4× Blackhole QB2 | Autoregressive (regen/ttq) | `1,048,576` |
| `qwen3.8-flash-next-qb2` | `apbernalTT/qwen3.8-flash-next-qb2-regen` | 4× Blackhole QB2 | Autoregressive (regen/MTP) | `262,144` |
| `qwen3.8-27b-qb2` | `moconnor/qwen3.8-27b-qb2-regen` | 4× Blackhole QB2 | Autoregressive (regen/dflash2) | `262,144` |
| `gemma4-31b-qb2` | `moconnor/gemma4-31b-qb2-regen` | 4× Blackhole QB2 | Autoregressive (regen/MTP) | `131,072` |
| `inkling2-mini-qb2` | `moconnor/inkling2-mini-qb2-regen` | 4× Blackhole QB2 | Autoregressive (regen/MTP) | `131,072` |
| `glimmer-1.5-30b-qb2` | `moconnor/muse-glimmer-1.5-30b-qb2-regen` | 4× Blackhole QB2 | Autoregressive (regen/dflash2) | `131,072` |
| `nemochonk-95b-qb2` | `moconnor/nemochonk-nano-95b-a7b-preview-qb2-regen` | 4× Blackhole QB2 | Autoregressive (regen) | `262,144` |
| `gpt-oss-120b-qb2` | `moconnor/gpt-oss-120b-qb2-regen` | 4× Blackhole QB2 | Autoregressive (regen/dflash) | `131,072` |
| `xylo-ornith-1.5-9b` | `Xylolabs/Ornith-1.5-9B-tt-model` | 1× Blackhole P150a | TT-NN v6 (BFP4 Tensix) | `4,224` |
| `kev-9b` | `tt-hous/kev-9b` | 1× Blackhole P150a | TT-NN v5.1 (tt-model-catalog) | `32,768` |
| `glimmer-1.5-30b` | `Lottolabs/Muse-Glimmer-1.5-30B-TT-QB2-Experimental` | 4× Blackhole QB2 | Autoregressive (BFP4/BFP8) | `32,768` |
| `deepseek-v4.1-flash` | `Lottolabs/DeepSeek-V4.1-Flash-TT-Baremetal-QB2-Experimental` | 4× Blackhole QB2 | Autoregressive (MXFP4/BFP8) | `131,072` |
| `hy4.1-flash` | `Lottolabs/Hy4.1-Flash-TT-Baremetal-QB2-Experimental` | 4× Blackhole QB2 | Autoregressive (K-BFP4/BFP8 + DFly2.1) | `1,048,576` |

### Switching models

```bash
ttmx serve hy4.1-flash          # start a model
ttmx switch nemochonk-95b-qb2   # from another terminal: stop it, reset the boards if needed, start this one
ttmx stop
```

`switch` takes the same options as `serve` and uses the same default port, so clients keep their URL. If the weights are not where the bundle looks for them, add `--weights DIR` once; `ttmx` remembers it for that model. `ttmx` only stops what it started: a model that runs in `emx` needs `emx stop`.

`ttmx doctor` finds missing and changed files. It compares bundles with the published files, and weights with their names, sizes and dates at the first check or start (`--accept` after an intended change). It does not read the contents of weights. `serve` and `switch` do the same check first: missing files stop the start before the running model is touched, changed ones give a warning.

Some bare-metal bundles bring their own server without API key support. `ttmx` warns when `TTMX_API_KEY` is set and such a model starts.

Every bare-metal engine leaves its own firmware on the chips, and so does TT-Metal. Another engine that starts on top of it can crash or hang. `ttmx serve` therefore resets the boards (`tt-smi -r`) when the model changes, says so, and starts about a minute later:

```
ttmx: the chips last ran nemochonk-95b-qb2. Switching to hy4.1-flash needs a board reset: about a minute ...
```

- Restarting the same model, or going from one TT-NN model to another, needs no reset. The first start after a boot gets one, because `ttmx` cannot know what ran before.
- `ttmx` does not reset boards that a process is using, and does not reset when a model takes only some of the chips. It tells you what to do instead.
- `ttmx` only knows what it started itself. After running other Tenstorrent software, or after a hang: `ttmx chips reset`.
- `ttmx serve --no-chip-reset` turns it off. `ttmx chips status` shows what ran last.

### Hy4.1-Flash on QuietBox 2

The bundle has the engine but no weights. Pack them once (about 450 GB download, 160 GB packed), then serve:

```bash
ttmx pull hy4.1-flash          # prints where the bundle is
hf download tencent/Hy4.1-flash --local-dir Hy4.1-flash
<bundle-dir>/run.sh --prepare-only --src-dir Hy4.1-flash
ttmx serve hy4.1-flash --port 8010 --max-seq-len 16384
```

- One request at a time, text only. Sampling settings work, also with drafts.
- Earlier prompts stay in host RAM, so the next turn of a chat starts at once: 0.2 s instead of 6 s for 7.7K tokens. Up to a quarter of the free RAM, at most 32 GB; change it with `--kv-ram-gb`. Evicting a tenant deletes theirs.
- Needs `ttmx` v0.3.10 and the bundle of January 2027. Update an older one with `ttmx pull hy4.1-flash`.
- `reasoning_effort`: `none` (default) or `high`.
- Prefill: 1,233 to 1,536 t/s for 2K to 32K tokens. Decode with drafts: 57 to 137 t/s on real text, 77 on average over eight prompts; about 50 to 58 on long reasoning.

---

## RapidTT Multi-Card P150a Backend (`drednauts-engineering/rapidtt`)

`ttmx` natively wraps **[RapidTT](https://github.com/drednauts-engineering/rapidtt)** (Apache-2.0, by [Drednauts](https://drednauts.com/en/news/rapidtt.html)) for running 1, 2, or 4 Blackhole P150a cards across 1–2 hosts with OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs, vision (image inputs), host-RAM expert offloading, and continuous batching (8–32 concurrent users).

```bash
# 1. Clone RapidTT (if not installed) and run runtime/machine setup
ttmx rapidtt setup

# 2. Check which precision levels fit on your card(s) + host RAM
ttmx rapidtt levels qwen4-35b-a3b

# 3. Download converted weights (automatically downloads only files needed for your card count)
ttmx pull rapidtt/qwen4-35b-a3b --cards 1
# Or DeepSeek V4.1 Flash compact on 1x P150a:
ttmx pull rapidtt/deepseek-v4.1-flash-1214:compact --cards 1

# 4. Serve via `ttmx serve` (auto-forwards TTMX_API_KEY -> RAPIDTT_API_KEY)
ttmx serve rapidtt/qwen4-35b-a3b --cards 1 --port 8010
ttmx serve mistral-5-nano:standard --backend rapidtt --cards 2 --no-images --port 8010
```

| `ttmx` Alias | HuggingFace Weights | Precision Levels | Cards (P150a) | Modalities | Max Context |
|---|---|---|---|---|---:|
| `rapidtt/qwen4-35b-a3b` | `Drednauts/rapidtt-qwen4-35b-a3b` | `standard`, `high` | 1, 2, 4 | Text + Image | `1,048,576` |
| `rapidtt/muse-glimmer-1.5` | `Drednauts/rapidtt-muse-glimmer-1.5` | `standard`, `high` | 1, 2, 4 | Text + Image | `1,048,576` |
| `rapidtt/deepseek-v4.1-flash-1214` | `Drednauts/rapidtt-deepseek-v4.1-flash-1214` | `compact`, `standard`, `high`, `max` | 1, 2, 4 | Text + Image | `1,048,576` |
| `rapidtt/mistral-5-nano` | `Drednauts/rapidtt-mistral-5-nano` | `compact`, `standard` | 1, 2, 4 | Text + Image | `1,048,576` |
| `rapidtt/mistral-5-flash` | `Drednauts/rapidtt-mistral-5-flash` | `compact`, `standard` | 4 | Text + Image | `1,048,576` |

---

## OpenAI Tool Calling & Streaming Examples

```bash
# Chat completion with OpenAI tool calling
curl -s http://127.0.0.1:18098/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "google/diffusiongemma-26B-A4B-it",
    "messages": [{"role": "user", "content": "What is the current weather in Austin, TX?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
          "type": "object",
          "properties": {"location": {"type": "string"}},
          "required": ["location"]
        }
      }
    }],
    "tool_choice": "required",
    "max_tokens": 256
  }'
```

---

## Native EndpointMaxxing (`emx`) Integration

`ttmx` integrates natively with **[EndpointMaxxing (`emx` >= v0.3.9)](https://github.com/LottoLottoLotto/endpointmaxxing)** via declarative `tt-bundle` format detection — unifying Tenstorrent Blackhole cards alongside NVIDIA/AMD/Apple GPUs and multi-host meshes behind a single OpenAI `/v1` endpoint:

```bash
# 1. Register ttmx as a native emx engine (auto-detects chip count: 1x P150 or 4x QB2)
ttmx emx setup

# 2. Register all locally pulled ttmx bundles in emx (auto-detected as format: tt-bundle)
ttmx emx sync
```

All `deploy/emx/*.yaml` manifests (`ttmx-p150.yaml`, `ttmx.yaml`, `ttmx-cand.yaml`) also validate cleanly via `emx engine validate deploy/emx/*.yaml`.

---

## TT-NN Plugin Serving (`NemoChonk-Nano-95B` on `4× Blackhole`)

- **Default `tt-metal` pin (`cand`):** `ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:44e142d934b709a7a91290e68c2fc2d44aab2a601003bc865367fc2830b1bfd4` (`v0.86.0-dev20261221`, commit `33a2dc1c`)
- **Legacy fallback (`--tt-metal-pin pinned`):** `v0.17.0` (`8c48a109`)

```bash
ttmx serve --model nemochonk --port 8010 --max-seq-len 262144
emx engine validate deploy/emx/ttmx.yaml
```

---

## Bare-Metal C++20 / RISC-V Source (`baremetal/`)

Full source for all five bare-metal Blackhole inference engines lives in [`baremetal/`](baremetal/README.md) (compiled directly with `g++` + Tenstorrent SFPI `riscv-tt-elf-g++`, zero TT-Metal):

- **DiffusionGemma-26B-A4B-it** (`brisc_dg.cpp`, `worker_dg.cpp`, `dg_runtime.cpp`, `libdg_regen.so`)
- **Qwen4-35B-A3B** (`brisc_q4_dec.cpp`, `worker_q4_dec.cpp`, `q4_runtime.cpp`, `libqwen4_regen.so`)
- **Inkling-2-Mini + 3L MTP** (`brisc_ink_dec.cpp`, `worker_ink_dec.cpp`, `ink_runtime.cpp`, `libinkling2_regen.so`)
- **Muse-Glimmer-1.5-30B** (`brisc_gl_dec.cpp`, `worker_gl_dec.cpp`, `gl_runtime.cpp`, `libglimmer_regen.so`)
- **NemoChonk-Nano-95B** (`brisc_nc_{dec,pf,vis}.cpp`, `worker_nc_dec.cpp`, `nc_runtime.cpp`)
- **4-Metric Quantization Evaluator** (`baremetal/tools/quant_quality_eval.py` — TV, CVaR 1%/10%, LDD, Confident Flips)

---

## CLI Reference

```bash
ttmx list-models                        # List registered plugins, bare-metal bundles & RapidTT models
ttmx pull <alias-or-hf-repo>            # Download a bare-metal bundle or rapidtt/<model>[:<level>] weights
ttmx list-bundles                       # Show locally cached bundles
ttmx remove-bundle <name>               # Delete a cached bundle
ttmx serve <target> [options]           # Serve a bare-metal bundle, RapidTT model, or registered plugin
ttmx switch <model>                     # Like serve, but stops the running model first (ttmx stop only stops it)
ttmx doctor [model]                     # Find missing or changed bundle and weight files
ttmx chips <status|reset>               # See what ran on the chips last, or reset the boards
ttmx rapidtt <list|setup|levels|get|serve>  # Direct Drednauts RapidTT management & serving
ttmx emx <setup|sync|manifest>          # Register ttmx & pulled bundles natively in EndpointMaxxing (emx)
ttmx sync-catalog [--include-community] # Sync live Tenstorrent regen & tt-model repos from HuggingFace
ttmx update [--check] [--catalog] [--rapidtt]  # Self-update ttmx, HF catalog, and RapidTT
ttmx check-model <name> [--mode fake]   # Run conformance harness
ttmx test                               # Run all cardless CPU test suites + import lint + preflight
```

---

## License

Apache-2.0 (see `NOTICE`). Model weights pulled from HuggingFace are governed by their respective upstream model licenses.
