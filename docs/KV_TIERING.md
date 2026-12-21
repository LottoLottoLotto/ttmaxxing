# KV Cache Tiering & High-Concurrency Context Design (`docs/KV_TIERING.md`)

**Date:** 2026-12-21 | **Hardware:** `4 × P300c` (`31.742 GiB/chip` allocatable = `126.97 GiB` total) + `249 GiB` host DDR5 + `WD Blue SN5000 4TB` NVMe.
**Baseline (Measured D2, `raw/d2_mem_budget_bfp8_q4h.json` & `raw/d2_mem_budget_release.json`):**
- **BFP8+GPTQ (default):** `25.603 GiB/chip` weights (with MTP) / `24.753 GiB/chip` (no MTP), `60.03 MiB/slot` GDP+conv, `336.2 MiB` `C=4096` scratch, `512 MiB` margin → **`611,520` tokens** single-stream (w/ MTP), **`745,472` tokens** shared pool at `B=8` (no MTP, `93.2K`/slot).
- **Release (`--precision release`):** `27.333 GiB/chip` weights (with MTP) / `26.438 GiB/chip` (no MTP) → **`410,176` tokens** single-stream (w/ MTP), **`524,864` tokens** shared pool at `B=8` (`65.6K`/slot).
- **Critical D2 fact:** DSA K (`4,096 B/tok`), DSA V (`4,100 B/tok`), and MTP KV (`1,024 B/tok`) are **REPLICATED 4×** across all 4 chips (`n_kv_heads = 1`). Indexer K (`2,048 B/tok` FP32 across 8 layers) lives in **host RAM** (`0 B/tok` on device during decode).

---

## Option (a) — KV Precision Reduction & Dropping MTP KV on Non-Speculating Lanes

| Lever | Bytes / Tok / Chip | Memory Freed / Chip (at `262K` / `B=8` pool) | Speed Cost | Exactness Impact | Engineering Work |
|---|---:|---|---|---|---|
| **(a1) DSA K & V in `BFP8_B` instead of `BF16`** | `8,197 → ~4,352 B/tok` (`1.88×` smaller; 1B mantissa + 1B/16 shared exp) | **`~0.95 GiB`** at `262K`; **`~1.88×` total KV capacity** (`745K → ~1.40M` tok at `B=8`) | `~-10–15%` KV read time at `>= 131K` (halves DRAM reads) | **Lossy** — requires full `stat14` + `100-prompt` + needle at `65K/131K/262K`. | `2–3 days` (update `paged_update_cache` + `paged_sdpa_decode` dtype; gate) |
| **(a2) Why Glimmer's stock `BFP8` paged-SDPA failed, and whether our path avoids it** | — | — | — | On Glimmer (`v0.17.0`), `paged_scaled_dot_product_attention_decode` with `BFP8_B` KV corrupted softmax scores because stock `paged_update_cache` shared 1 exponent across 16 values spanning token/head boundaries + `v0.17.0` split-K bug. Our **`v0.86.0` `paged_sdpa_decode` (`exp_approx_mode=False`, `HiFi4/fp32`)** fixed split-K (`raw/d3_softmax_probe.json`: `2.0e-5` at `262K` in BF16), and our own FP32 MQA path (`forward_decode_inplace`) unpacks `BFP8_B` to FP32 cleanly — **still needs a 1-chip `BFP8_B` `paged_update_cache` + `paged_sdpa` accuracy probe before adoption.** | `0.5 day` probe |
| **(a3) Drop MTP KV for non-speculating lanes (`B > 1`)** | `1,024 → 0 B/tok` on batched lanes | **Already done in `NemoChonkBatchedRunner`!** (`0 B/tok` MTP KV for `B=2/4/8`; saves `256 MiB` per `262K` lane) | `0` | Exact (`0.0`) | **Done (`eeb73b8`)** |

---

## Option (b) — Host-RAM K/V Tier (Indexer on Card / Host) + Parked Sessions

### (b1) How DSA Sparse Selection Works & Where It Runs Today
- **Prefill (`cur_len > 2048`):** Runs 100% on-device via `nemochonk_dsa_topk_mask.cpp` (`32-bit` radix histogram, `O(1)` L1) selecting exact top-`2048` keys per query row across all `cur_len` tokens.
- **Decode today (`spec_runner.py` & `batched_runner.py`):** Uses **dense `paged_scaled_dot_product_attention_decode`** over all `0..cur_pos` tokens (`1.20 ms/layer = 9.6 ms` across 8 layers at `262K`, `raw/d3_softmax_probe.json`). Indexer K (`2,048 B/tok` FP32) is mirrored to host RAM at the end of prefill for prefix-reuse suffix prefills, and is **not** scanned during decode today.
- **If we enable sparse top-2048 during decode at `262K`:**
  - Keeping indexer K on-card in `BF16` costs `8 × 64 × 2 B = 1,024 B/tok` (`256 MiB` at `262K`, `1.0 GiB` at `1M` — `8×` smaller than K/V!).
  - Scanning `262K × 64` BF16 indexer keys on-card (`32 MB/layer`) takes `~0.10 ms/layer × 8 = ~0.8 ms/tok` (vs `~10 ms` on host CPU at `24.3 GB/s` RAM BW).

### (b2) Hot-Window-On-Card + Cold-Blocks-In-Host-RAM (incl. vLLM "HiSparse" Split)
- **Design:** Keep the most recent `W` tokens (e.g. `W = 8K` or `16K` = `64–128 MiB/slot`) + an on-card **LRU block cache** (`C_hot` blocks of 64 tokens, e.g. `256` blocks = `16K` tokens = `128 MiB`) in card DRAM; store all older `64`-token K/V blocks (`512 KB/block` across 8 layers) in **pinned host RAM** (`249 GiB` holds **`~500,000` blocks = `32M` tokens!**).
- **Exactness:** **100% bit-identical (`0.0`)** — identical BF16 K/V bytes pulled on demand!
- **PCIe cost per miss (measured `raw/placement_a1_a3_plumbing.json`):**
  - `1` block (all 8 layers) = `512 KB` replicated to 4 chips (`2 MB` total PCIe) at `23.5 GB/s` agg H2D = **`~85 µs` per block miss** (`~22 µs` if position-sharded to 1 chip!).
  - Break-even: if token-to-token top-2048 churn outside window `W` is `<= 20` new blocks/step across 8 layers (`~1.7 ms/step`), live host-KV tiering stays within `< 10%` of on-card speed at **`1M+` context**!
  - **Locality measurement (`PENDING` — scheduled right after D3):** Capture per-step, per-layer fraction of selected top-2048 inside `W ∈ {4K, 8K, 16K, 32K}`, distinct cold 64-token blocks outside `W`, and token-to-token Jaccard churn on real `32K / 131K / 262K` prompts.
- **vLLM "HiSparse" alignment:** Mirrors vLLM's hybrid sparse-attention split (keep dense indexer + sliding/recent window on accelerator, evict cold KV pages to host pinned memory, prefetch selected pages asynchronously).

### (b3) Cheaper Variant: Parked / Idle Sessions in Host RAM or NVMe (Active Slots 100% On-Card)
- **Design:** Active `B <= 8` slots stay 100% on-card (`745K` tokens total on BFP8+GPTQ). Idle / multi-turn sessions are evicted to `249 GiB` host RAM (holds **~700 parked 32K sessions** at `320 MB` each!) or `1.5 TB` NVMe (survives restarts).
- **Measured swap latency (`raw/placement_a1_a3_plumbing.json`):**
  - `8K` session (`60 MB` GDP + `64 MB` KV = `124 MB`): **`~18 ms` H2D restore**, `~65 ms` D2H save.
  - `32K` session (`60 MB` GDP + `258 MB` KV = `318 MB`): **`~48 ms` H2D restore** (replicated) / **`~14 ms`** (if sharded), `~65 ms` NVMe read.
- **Exactness:** **`0.0` bit-exact** (same bytes). **Effort:** `2–3 days`.

---

## Option (c) — Freeing Weight DRAM Instead of Shrinking KV

| Lever | DRAM Freed / Chip | Resulting `B=8` Pool (tok) | Accuracy / Speed Cost | Verdict |
|---|---:|---:|---|---|
| **(c1) Routed experts `BFP8 → BFP4`** | **`+10.5 GiB/chip`** | `~2.1M` tokens | **REJECTED by Lotto/Reviewer** unless quality floor is lowered: measured `90.4%` routing / `80.6%` top-1 / `0.65` KL vs `93.4% / 84.6% / 0.54` (`Q4(h)`), EXL3/FITQ blend only recovered `+1.1` top-1 on 6 layers (`quant/exl3_6layer_eval_v1.json`). | **SKIP** |
| **(c2) Cold routed experts on host RAM (PCIe streaming)** | `+4.5 GiB/chip` (offload 20% coldest) | `~1.33M` tokens | `~4.0 ms/tok` PCIe overhead at `80%` hit rate (`docs/PLACEMENT_STUDY.md` §C) → `-20%` decode speed (`67 → ~53 tok/s`); exact bits. | Fallback only (better for DeepSeek-V4.1) |
| **(c3) Smaller trace (`64 MiB`) + `C=2048` prefill scratch (`230.5 MiB`)** | `+0.17 GiB/chip` | `+21K` tokens (`766K` total) | `-5%` 32K prefill speed (`C=2048` vs `4096`). | Minor (`+2.8%`) |

---

## Option (e) — Store K/V Once Instead of 4× Across the 4 Chips (Zero Quant Loss, Zero PCIe!)

Because `n_kv_heads = 1`, we currently store **4 identical copies** of DSA K/V (`8,197 B/tok/chip × 4 = 32.8 KB/tok` cluster-wide). Removing the 4× replication multiplies on-card KV capacity by **4×** (`2,049 B/tok/chip` effective!).

### (e1) Position-Sharded K/V (Each Chip Owns 1/4 of Physical KV Blocks)
Two sub-variants for executing attention over position-sharded K/V:
1. **(e1-gather) Gather selected top-2048 K/V rows over the 1×4 Ethernet Ring:**
   - Payload per DSA layer per step: `2,048 × 256 × 2 tensors (K+V) × 2 B (BF16) = 2.0 MiB` (`512 KB` contributed by each chip).
   - Measured ring `all_reduce`/`all_gather` BW at `2–4 MB` (`raw/placement_a1_a3_plumbing.json`): `28.1 GB/s` (2 links) → `~75–100 µs/layer × 8 layers = ~0.6–0.8 ms/tok` (exact 2 MB `all_gather` bench scheduled post-D3).
   - **Capacity:** **`4×` (`2.98M` tokens at `B=8` on BFP8+GPTQ; `2.10M` on Release!)**. **Exactness:** `0.0` (identical bytes!). **Work:** `4–5 days` (needs sparse top-2048 gather in decode + ring `all_gather`).
2. **(e1-ring-cp) Context-Parallel / Ring Online-Softmax Merge (EVEN CHEAPER — ZERO 2 MB GATHER!):**
   - Each chip runs `paged_scaled_dot_product_attention_decode` over **ONLY its own `1/4` of the KV blocks** (`0.30 ms/layer` at `262K` — **4× faster DSA attention too!!**), outputting its local `(O_c [4, 256], lse_c [4])` = **`4 KB + 16 B` per chip**!
   - One tiny ring `all_gather` of `4 KB` (`~15–20 µs/layer × 8 = ~0.15 ms/tok`!) + 4-way exact FP32 online-softmax merge (`O = sum_c exp(lse_c - lse_max) * O_c / sum_c exp(lse_c - lse_max)`)!
   - **Capacity:** **`4×` (`2.98M` tokens at `B=8` on BFP8+GPTQ = `372K/slot × 8`!!)**.
   - **Speed:** **NET FASTER at long context!** (`-7.2 ms` from 4× shorter local SDPA at `262K`, `+0.15 ms` for `4 KB` ring gather = **`-7.0 ms/tok` faster** at 262K!).
   - **Exactness:** Exact BF16 K/V bytes, **NOT bit-identical to single-pass attention** because cross-chip online-softmax merge changes floating-point summation order. Acceptable **only if solo, verify, and batched all use the exact same merge** (preserving `verify == plain 0.0` and `lane == solo 0.0`) and it passes the full gate set (`stat14`, `100-prompt`, length sweep, drift, needles at depth). **Work:** `3–4 days`.

### (e2) Regrouping 16 Query Heads onto Fewer Chips
- Today `16` query heads are TP-sharded `4` heads/chip across all 4 chips (`wq` col-sharded, `wo` row-sharded).
- If all `16` query heads run on **1 chip** (holding 1 copy of K/V) while the other 3 chips stay idle during DSA: saves `3/4` of K/V DRAM on chips 1–3, **but** chip 0 still holds `100%` of K/V — so chip 0 remains the DRAM bottleneck (`1×` capacity, NOT `4×`) AND `wq`/`wo` become `4×` slower on chip 0!
- If we assign **2 DSA layers per chip** (8 DSA layers / 4 chips = 2 layers/chip, all 16 Q heads on that layer's owner chip): **each chip stores K/V for only 2 of the 8 DSA layers → `4×` KV capacity (`2.98M` tokens at `B=8`)!**
  - Cost: `wq` (`3072×4096`) and `wo` (`4096×3072`) are `4×` larger on the owning chip (`+0.3 ms/layer × 8 = +2.4 ms/tok`), plus 1 `broadcast` of `x [1, 3072]` (`6 KB`, `~15 µs`).
  - **Verdict vs (e1-ring-cp):** **(e1-ring-cp) strictly dominates (e2)** — same `4×` capacity, **keeps `wq`/`wo` 4-way TP-sharded**, AND makes long-context attention `4×` faster instead of `4×` slower!

### (e3) Combining (e) + (b): Host-RAM Indexer / Cold Blocks + 1-Chip Owner
- Indexer K (`2,048 B/tok` FP32) is already in host RAM (`0 B/tok` on device).
- In decode today, dense `paged_sdpa_decode` runs on device with `0` host indexer scans. If we combine **(e1-ring-cp)** (4× on-card KV = `2.98M` tokens across 8 slots) with **(b3) parked sessions in 249 GiB host RAM**, we get **`372K` active context per slot × 8 concurrent slots on-card + hundreds of parked sessions in host RAM** — with **ZERO lossy KV quantization** and **ZERO live PCIe stalls**!

---

## Option (d) — Resulting Capacity Comparison Table (Measured D2 Base)

| Configuration (BFP8+GPTQ Default, `C=4096`, `512 MiB` Margin) | Effective KV Bytes / Tok / Chip | Single-Stream Max Context (w/ MTP) | Total Concurrent Tokens at `B=8` (no MTP) | Per-Slot Avg at `B=8` | Decode Speed Impact | Exactness | Effort |
|---|---:|---:|---:|---:|---|---|---|
| **0. Current Baseline (BF16 KV, 4× replicated)** | `8,197` (`+1,024` MTP) | **`611,520`** | **`745,472`** | `93,184` | Baseline (`67.0` / `79.8` tok/s) | Exact (`0.0`) | Shipped |
| **(a) BFP8 KV (4× replicated)** | `~4,352` (`+544` MTP) | `~1,150,000` | `~1,400,000` | `175,000` | `+5–10%` at `>= 131K` | Lossy (needs gate) | `2–3 d` |
| **(e1-ring-cp) Position-Sharded BF16 KV + Ring Online-Softmax** | **`2,049`** (`+256` MTP) | **`~2,440,000`** *(>1M model max!)* | **`~2,980,000`** | **`372,500`** | **`+15–25%` faster at `262K`!** (`-7 ms` SDPA, `+0.15 ms` AR) | **Exact K/V bytes; new sum order (must gate `stat14`/100p; `0.0` verify/lane)** | **`3–4 d`** |
| **(e1-ring-cp) + (a) Position-Sharded BFP8 KV** | `~1,088` | `1,048,576` *(model max)* | **`~5,600,000`** | `700,000` | Fastest at `>= 262K` | Lossy (needs gate) | `5–6 d` |
| **(b3) Baseline + Parked Sessions in `249 GiB` Host RAM / NVMe** | `8,197` active / `0` parked | `611,520` active | `745,472` active + **`~20M` parked in RAM** | `93K` active + `~700` parked 32K | `0` active (`~48 ms` 32K resume) | **Exact (`0.0`)** | `2–3 d` |
| **(b2) Live Hot-Window (`16K`) + Cold Host-RAM Blocks** | `8,197` hot + `1,024` idx | **`1,048,576`** *(model max)* | **`~1.5M–4M+`** (host-backed) | `128K–512K` | `-5 to -15%` (pending locality measure) | **Exact (`0.0`)** | `5–7 d` |

**Recommendation:** **(e1-ring-cp) Position-Sharded BF16 KV + Ring Online-Softmax Merge** is the highest-leverage architecture win — it gives **4× on-card capacity (`~2.98M` tokens at `B=8` = `372K`/slot!)**, **speeds up** `131K–262K` decode instead of slowing it down, keeps **exact BF16 K/V**, and pairs cleanly with **(b3) host-RAM/NVMe parked sessions**.
