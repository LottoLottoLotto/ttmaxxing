# NemoChonk-Nano-95B-A7B-Preview — 4-Chip (`2× p300c`) Memory Plan

**Hardware Budget (measured on `tt-quietbox`, `phase1/probe/raw/`):**
- `4` Blackhole chips (`1×4` Ring 2-link), **`31.83 GiB/chip`** usable DRAM, **`31.0 GiB/chip`** allocatable on an empty device (**`124.0 GiB`** total allocatable).

---

## 1. Real Parameter & Byte Inventory (Header-Only Audit, `raw/header_audit.json`)

Replaces the `5–15B` non-expert placeholder in `phase0/PLAN.md` with exact counts from all 4 shards (`60,861` tensors, `58.938 GiB` on disk):

| Weight Class | Logical Params | On-Disk Dtype | On-Disk Size (GiB) | 4-Chip BF16 (GiB/chip) | 4-Chip BFP8 (GiB/chip) | 4-Chip BFP4 (GiB/chip) |
|---|---:|---|---:|---:|---:|---:|
| **Main Routed Experts (`28` MoE × `512` × `w1,w2`)** | **`90.194B`** | Packed MXFP4 (`U8`+`U8` scale) | `44.625` | `42.00` (doesn't fit) | **`22.31`** (**100% exact!**) | `11.81` (`75%` exact, `18 dB`) |
| **MTP Routed Experts (`1` MoE × `512` × `w1,w2`)** | **`3.221B`** | Packed MXFP4 (`U8`+`U8` scale) | `1.594` | `1.50` | **`0.80`** (**100% exact!**) | `0.42` |
| **Non-Expert Text (`32` GDP + `8` DSA + `4` Dense + `28` Shared + Latent + Router + Indexer + Norms)** | **`3.471B`** | `BF16` (+ `F32` qscale) | `~6.52` | **`1.62`** | **`0.86`** | — |
| **Embeddings (`262144 × 3072`)** | `0.805B` | `BF16` | `1.500` | **`0.375`** | — (keep BF16) | — |
| **LM Head (`262144 × 3072`, untied)** | `0.805B` | `BF16` | `1.500` | **`0.375`** | `0.20` | — |
| **MTP Non-Expert (`mtp_linear`, DSA, Shared, Latent)** | `~0.10B` | `BF16` | `~0.19` | **`0.05`** | `0.03` | — |
| **Vision Encoder + Projector (`30` layers, optional)** | `1.670B` | `BF16` | `3.110` | `0.78` | `0.41` | — |
| **TOTAL (Text + MTP, no vision)** | **`98.59B`** | Mixed | **`55.83`** | — | — | — |
| **TOTAL (All incl. Vision)** | **`100.16B`** | Mixed | **`58.94`** | — | — | — |

---

## 2. KV Cache & Recurrent State Budget at `max_seq_len = 131,072` (Batch 1)

- **DSA Sparse Attention KV (`8` main layers + `1` MTP layer, `n_kv_heads = 1`, `head_dim = 256`):**
  - **BF16 KV (replicated across 4 chips since `n_kv_heads = 1`):** `9 × 2 (K+V) × 1 × 256 × 2 B × 131,072 = 1.125 GiB/chip` (main 8 layers only: `1.00 GiB/chip`).
  - **FP8/BFP8 KV (if validated):** `~0.56 GiB/chip`.
  - **Indexer K cache (`9` layers × `128` dim × BF16):** `9 × 128 × 2 B × 131,072 = 0.281 GiB/chip` (`0.14 GiB/chip` in FP8).
- **GDP Recurrent State (`32` layers, `24` heads × `128 × 64` FP32 = `6` heads/chip TP=4):**
  - State `S` (FP32): `32 × 6 × 128 × 64 × 4 B = 6.0 MiB/chip` (`0.006 GiB/chip`)!
  - Conv1d state (`32` layers × `(3072 + 9216 + 4608)/4 × 4 × 2 B`): `1.0 MiB/chip` (`0.001 GiB/chip`)!
  - **Total Recurrent State:** **`0.007 GiB/chip`** (negligible, O(1) independent of context length!).
- **Total State at `131,072` (BF16 KV + FP32 GDP):** **`1.41 GiB/chip`**!

---

## 3. Candidate 4-Chip Layouts vs `31.0 GiB/chip` Allocatable

| Layout | Weights / chip | 131K State / chip | Trace + Runtime Overhead* | **Total / chip** | **Headroom / chip** | Fits All-On-Device? |
|---|---:|---:|---:|---:|---:|---|
| **A (Recommended — Zero-Loss Experts + Exact BF16 Non-Experts):** Main + MTP Routed Experts **BFP8** (`23.11 GiB`), ALL Non-Experts + Embed + LM Head **BF16** (`2.42 GiB`), no vision | **`25.53 GiB`** | `1.41 GiB` | `~0.8 GiB` | **`27.74 GiB`** | **`+3.26 GiB`** | **YES — 100% on device, ZERO expert quant loss, ZERO non-expert quant loss!** |
| **B (Max Headroom / Vision Included):** Main + MTP Routed Experts **BFP8** (`23.11 GiB`), Non-Expert linears **BFP8** (`1.09 GiB`), Embed+LM Head BF16 (`0.75 GiB`), Vision BFP8 (`0.41 GiB`) | **`25.36 GiB`** | `1.41 GiB` | `~0.8 GiB` | **`27.57 GiB`** | **`+3.43 GiB`** | **YES — full multimodal + MTP on device!** |
| **C (EP=4 Experts in BFP4, speed-only optional profile):** Main + MTP Experts **BFP4** (`12.23 GiB`), Non-Experts **BF16** (`2.42 GiB`) | **`14.65 GiB`** | `1.41 GiB` | `~0.8 GiB` | **`16.86 GiB`** | **`+14.14 GiB`** | **YES — huge headroom, but BFP4 loses `18 dB` SQNR (`75%` exact elem) vs MXFP4; must be task-accuracy gated!** |
| **D (All BF16)** | `45.9 GiB` | `1.41 GiB` | `~0.8 GiB` | `48.1 GiB` | `-17.1 GiB` | **NO** (exceeds `31.0 GiB/chip`) |

*\*Runtime + trace buffer overhead measured on Glimmer (`256 MiB` trace region + intermediates ≈ `0.5–0.8 GiB/chip`).*

---

## 4. Applying Glimmer's Measured P300x2 Lessons to NemoChonk

1. **No host offloading needed:** Unlike a single P150 (`31 GiB` total), 4× P300c (`124 GiB` allocatable) holds **ALL 95B parameters + MTP on device in Layout A** with **zero quantization loss on both MXFP4 experts (BFP8 exact) and BF16 non-experts**!
2. **Active decode bandwidth per token (Layout A, `EP=4` or `TP=4`):**
   - Active routed experts: `28` layers × `10` active experts × `6.29M` params × `1.0625 B` (BFP8) = `1.87 GB` total = **`0.468 GB/chip`**!
   - Non-expert text (BF16): `3.47B` × `2 B / 4` + `LM head` `0.40 GB/chip` = **`2.14 GB/chip`** (or **`1.14 GB/chip`** in Layout B BFP8)!
   - **Total weight reads per decode token per chip:** **`~1.6–2.6 GB/chip`** (vs **`7.09 GB/chip`** on dense Glimmer 30B!!).
   - At Glimmer's measured `11×10` 1D-mcast bandwidth (`300–355 GB/s`), the pure weight-streaming floor is **`4.5–7.5 ms/tok`** (`3–4×` smaller than Glimmer's `19.2 ms` floor)!
3. **What will actually bound NemoChonk on P300x2 (per Glimmer's measured budget):**
   - **Small-matrix per-launch floor:** Each routed expert matrix is tiny (`[4096, 768]` and `[768, 4096]`, only `3.34 MB` in BFP8!). Launching 10 separate small matmuls per layer via stock `ttnn.linear` will hit the `~50–125 us/op` launch floor we measured on Glimmer (`wqkvg` at `129 GB/s` before 1D-mcast) → **batched/grouped MoE dispatch or `EP=4` (128 experts/chip, `~2.5` active experts/chip)** + explicit `11×10` 1D-mcast configs will be essential.
   - **All-reduce latency (`40 us/op` on 2-link Ring):** `72` sublayers × `1` all-reduce = `~2.9 ms/step` (fewer than Glimmer's `104` all-reduces = `4.1 ms`).
   - **GDP FP32 state precision:** Enforce K10 long-decode gate from day one on the 32 GDP layers (FP32 state `S` + FP32 decay + FP32 wide residual streams) — never let Blackhole BF16 `ELWADD` touch recurrent state.
   - **Lifecycle:** Use `DeviceSession` (`try/finally: end_trace_capture`, `assert_no_active_trace`, startup-captured traces) from day one.
