# NemoChonk-Nano-95B — N0 Reference & Independent Validation Options

## 1. Validation Options Surveyed (CPU-Only Box, 249 GiB RAM, No Discrete GPU)

| Option | Supports NemoChonk? | Runs on This Box (CPU)? | Status / Notes |
|---|---|---|---|
| **(a) `llama.cpp` PR #35028** (`github.com/ggml-org/llama.cpp`, `refs/pull/35028/head` @ `14e7c7ad`) | **YES** ("model: add Mistral NemoChonk Nano and Flash support", incl. GDP Householder + MoE + converter) | **YES** (CPU-only build using existing `/home/ttuser/work/venvs/llama-build` cmake; ~59 GiB GGUF fits easily in 249 GiB RAM) | **RECOMMENDED independent validator** (same proven F1/F1b path as Glimmer; needs approval to fetch PR #35028 & build CPU-only). |
| **(b) Mistral vLLM fork** (`Mistral5-NemoChonk-Preview` @ `16916ca8`) | **YES** (upstream reference) | **NO** — `mlp.py`, `moe.py`, `wide_residual.py`, `sparse_mqa.py` all invoke CUDA/Triton kernels (`@triton.jit`, `flashinfer.cake_gdp`); requires 1× H100/H200 GPU. | Can be run by Lotto on Colab (GPU) for cross-checking saved prompt/output vectors from our CPU ref. |
| **(c) `Niko1221/Strata`** | **UNVERIFIED** (hybrid `llama.cpp` fork with host MoE offloading; whether PR #35028 / NemoChonk GDP+DSA+Shortcut MoE is merged is unverified) | N/A | Secondary; third-party engine, not upstream. |
| **(d) Standalone pure-PyTorch CPU reference (`nemochonk_ref.py`)** | **YES** (written directly from `mistral-nemochonk-vllm` @ `16916ca8` with `file:line` citations) | **YES** (249 GiB RAM easily holds the `58.9 GiB` checkpoint on-demand / packed MXFP4, decoding only the 10 active experts per layer on the fly!) | **Built now in N0** — stays labelled **`UNVALIDATED`** until checked against `llama.cpp` PR #35028 (option a) or GPU vLLM (option b). |

## 2. Tokenizer (`tekken.json`, Mistral Tekken v15)
- `tekken.json` (`32 MB`, `262,144` vocab = `1,000` special tokens + `261,144` BPE tokens, version `v15`).
- Installed `mistral-common` alongside CPU `torch`, `safetensors`, `numpy` in `/home/ttuser/work/venvs/nemochonk-cpu` (`nemochonk-cpu.freeze.txt`), which natively loads `tekken.json` with Mistral's exact chat & special-token formatting.
