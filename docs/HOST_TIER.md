# Host Tier Design & Measured Evaluation (`docs/HOST_TIER.md`)

**Date:** 2026-12-21 | **Host Hardware:** AMD Ryzen 7 9700X (`8c / 16t`, AVX-512, up to `5.58 GHz`, `~42.4 GB/s` measured BF16 streaming BW on 8 cores), `249 GiB` DDR5 (`~181 GiB` free), `16 × 1 GiB` hugepages (`12 GiB` free), `WD Blue SN5000 4TB` NVMe (`1.5 TB` free), `26.65 GB/s` 4-chip H2D (`raw/lc1_breakdown_and_microbench.json`).

---

## H1 — Zero-Card-Time Draft Sources (All Verified Through Exact Card `verify_M`, So Correctness Is Free)

### H1a — Suffix-Copy / N-Gram Lookup (Per-Request Suffix Table, `n = 2..5`, `1.0–2.4 µs/pos`)
**Measured offline (`raw/h1_host_drafter_eval.json`, teacher-forced `P(accept >= 1, 2, 3, 4, 8)` + simulated `K=3 (M=4)` and `K=7 (M=8)` cycles):**

| Workload | Tokens | Hit Rate | `P(>=1)` | `P(>=2)` | `P(>=3)` | `P(>=4)` | `P(>=8)` | `tok/cyc` (`K=3`) | `tok/cyc` (`K=7`) | CPU Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Code Editing (`scheduler.py`)** | `2,329` | **`99.9%`** | **`92.3%`** | **`87.8%`** | **`85.3%`** | **`83.1%`** | **`79.6%`** | **`3.628`** | **`6.654`** | `1.3 µs` |
| **JSON / Tool-Call Output** | `81` | `67.9%` | `46.9%` | `32.1%` | `24.7%` | `21.0%` | `9.9%` | `1.653` | `1.800` | `1.0 µs` |
| **RAG / Quote-Heavy** | `180` | `61.7%` | `42.8%` | `33.3%` | `26.1%` | `19.4%` | `4.4%` | `1.579` | `1.731` | `2.4 µs` |
| **`v2` Code (`20` prompts)** | `2,240` | `38.3%` | `25.3%` | `19.1%` | `15.3%` | `12.6%` | `6.6%` | `1.360` | `1.491` | `0.8 µs` |
| **`v2` Math/Reasoning (`26` prompts)** | `2,808` | `33.8%` | `19.3%` | `11.4%` | `7.1%` | `5.2%` | `0.3%` | `1.221` | `1.244` | `0.8 µs` |
| **`v2` QA/Explain (`20` prompts)** | `2,155` | `26.4%` | `19.6%` | `16.8%` | `15.4%` | `14.1%` | `10.0%` | `1.186` | `1.221` | `0.7 µs` |
| **`v2` Technical (`20` prompts)** | `2,240` | `23.3%` | `14.9%` | `10.6%` | `8.3%` | `6.7%` | `3.6%` | `1.188` | `1.241` | `0.7 µs` |
| **`v1_core` (`8` prompts)** | `664` | `37.9%` | `30.2%` | `28.1%` | `26.6%` | `25.3%` | `23.1%` | `1.684` | `2.367` | `1.0 µs` |

- **Complementarity with MTP:** On-card MTP achieves `P(>=1/2/3) = 66.8% / 39.1% / 21.6%` (`~2.3 tok/cyc`) on open-ended text, but struggles on verbatim identifier/path/code copies and costs `3 × 1.39 = 4.2 ms` of card draft time. Suffix lookup costs **`0.002 ms`** (`0 ms` card time!), beats MTP massively on code-editing (`85.3%` vs `21.6%` at `>=3`!) and verbatim JSON/RAG spans, and cleanly fills `M=8` verify windows (`6.65 tok/cyc` → **`~185 tok/s` projected** on code editing!).
- **Verdict:** **BUILD FIRST** (trivial, `< 100` lines, zero card risk, massive win on code/RAG/tools!).

### H1b — NemoChonk MTP Draft Head on CPU (Overlapped With Card `verify_M`, `26 ms` Window)
**Measured on Ryzen 7 9700X (`8` physical cores, `raw/h1_host_drafter_eval.json`):**

| Component (Exact NemoChonk MTP-0 Dims) | BF16 Size | Measured BF16 Latency (`GB/s`) | Q4_K_M / AVX-512 Projected (`@ 42 GB/s`, `inference`) |
|---|---:|---:|---:|
| **MTP Body** (`mtp_linear` + DSA `qkv/o` + shared FFN + router/down/up + 10 routed experts) | `177.0 MB` | **`4.59 ms`** (`40.42 GB/s`) | **`~1.2 ms`** (`~50 MB`) |
| **`lm_head` Full `262,144` vocab** | `1,536.0 MB` | `38.02 ms` (`42.36 GB/s`) | `~10.2 ms` (`~430 MB`) |
| **`lm_head` Trimmed `65,536` vocab** | `384.0 MB` | **`9.67 ms`** (`41.62 GB/s`) | **`~2.6 ms`** (`~108 MB`) |
| **`lm_head` Trimmed `32,768` vocab** | `192.0 MB` | **`4.89 ms`** (`41.14 GB/s`) | **`~1.3 ms`** (`~54 MB`) |
| **Total 1-Token CPU MTP Draft** (`body + 65K head`) | `561 MB` BF16 / `158 MB` Q4 | **`14.26 ms`** (BF16) | **`~3.8 ms`** (Q4_K_M AVX-512) |

- *(Note: PyTorch `torch.ao.quantization` `qint8` fbgemm achieved only `6.6 GB/s` — `6.4×` slower than BF16; real CPU quantization must use AVX-512 `llama.cpp`/ggml Q4_K_M/Q8_0 kernels!)*
- **Overlap & Cycle-Time Gain (`inference`):**
  - Today on-card `K=3` cycle at short context (`raw/lc1_breakdown_and_microbench.json`): `3 × 1.39 ms` (draft) + `26.01 ms` (`verify_M4`) = **`30.18 ms`** (`~76–80 tok/s`).
  - **BF16 CPU MTP (`14.26 ms/tok` @ 65K):** Fits `1` draft token (`K=1`, `14.3 ms <= 26 ms` verify) overlapped with `verify_M` (assuming speculative next-cycle drafting on the predicted accepted token, discarded on reject; requires only `6 KB` `h_norm` D2H). Saves `~1.4–2.0 ms/cycle` (`~+6%`).
  - **Q4_K_M AVX-512 CPU MTP (`~3.8 ms/tok` @ 65K):** Fits **ALL `3` draft tokens (`11.4 ms <= 26 ms` verify!)** overlapped completely behind `verify_M4`! Removes `4.2–6.0 ms/cycle` of card draft time → `26.0 ms` cycle → **`~88–94 tok/s` (`+14–18%`)**!
- **Verdict:** **BUILD AFTER H1a** (requires AVX-512 Q4_K_M matvec kernel via `ggml`/C++ + `65K` top-freq vocab map; BF16 PyTorch alone is only fast enough for `K=1`).

### H1c — Small Independent Draft Model in Host RAM (`llama.cpp` CPU, `0.5–3B` Class)
- **Tokenizer constraint:** NemoChonk uses **Tekken v15 (`262,144` vocab)** — Mistral-specific. Candidate small draft models with the **same tokenizer family** (zero token-alignment loss):
  - `Ministral-3B-Instruct-2410` (Q4_K_M `~1.9 GB`, Tekken v3/v7 — requires vocab ID remap table; `~25–30 tok/s` on 8c Ryzen 9700X = `33–40 ms/tok`, **slower than our `26 ms` verify window** and `~9×` slower than Q4 CPU MTP!).
  - `Qwen2.5-0.5B` / `Llama-3.2-1B` (Q4_K_M `~0.4–0.8 GB`, `~80–120 tok/s` = `8–12 ms/tok`, but **different tokenizer** → byte-level re-tokenization mismatch drops acceptance well below MTP's `66.8 / 39.1 / 21.6%`).
- **Verdict:** **SKIP** — NemoChonk's own 1-layer MTP head (`H1b`) has exact Tekken v15 alignment, `66.8%` acceptance, and `3.8 ms/tok` in Q4_K_M (`3–10×` faster than any `0.5–3B` multi-layer draft model on CPU!).

### H1d — Combination Policy & Wider Verify Windows (`M` up to `8`)
- **Per-cycle policy:**
  1. Query **H1a suffix-copy drafter** (`< 2 µs` on CPU).
  2. If suffix match length `>= 4` tokens (high-confidence verbatim span, `P(>=4) = 83%` on code-edit!): dispatch **`M = 8` verify** (`7` lookup draft tokens, `0 ms` draft time, `~36 ms` verify → **`~150–185 tok/s`**!).
  3. If suffix match length `2..3` tokens: dispatch **`M = 4` verify** (`3` lookup draft tokens, `0 ms` draft time → **`~95–115 tok/s`**!).
  4. If suffix lookup misses: fall back to **MTP (`K=1..3` adaptive)** (on-card now, or overlapped CPU Q4 MTP in H1b), and **auto-disable MTP above the measured crossover (`pos >= 96K`)** where `verify_M4` becomes slower than plain `M=1`!

---

## H2 — Host RAM (`249 GiB`) & NVMe (`1.5 TB` Free) Uses

| Use Case | Size / Capacity | Measured / Projected Latency | Card DRAM Freed / Chip | Build Priority |
|---|---|---|---:|---|
| **H2a. Large Host-RAM Prefix Snapshot Store + NVMe Persistence** | `32K` snapshot = `60 MB` GDP + `258 MB` KV = `318 MB`; `64 GiB` RAM holds **`~200` 32K prefixes**; `500 GiB` NVMe holds **`~1,500`** surviving restarts | `318 MB` H2D @ `26.65 GB/s` = **`12 ms`** (sharded) / **`48 ms`** (replicated); NVMe read `~65 ms` (vs `15.3 s` 32K prefill = **`~240×` faster**!) | `0` (reuses active slot) | **1st** (`1–2 d`) |
| **H2b. Parked Sessions (KV + GDP State to Host RAM)** | `8K`: `124 MB`, `32K`: `318 MB`, `131K`: `1.08 GB`; `128 GiB` RAM holds **`~400` parked 32K** or **`~118` parked 131K** sessions | Measured H2D (`26.65 GB/s` agg): `8K` **`19 ms`**, `32K` **`48 ms`**, `131K` **`162 ms`** (D2H save `@ 1.9 GB/s`: `65 / 167 / 570 ms` — async off critical path!) | Keeps `B=8` active slots 100% on-card | **2nd** (`2–3 d`) |
| **H2c. Offload Embedding Table & Vision Tower to Host RAM** | `tok_embeddings` (`262K×3072` BF16 = `1.50 GiB` total = `0.38 GiB/chip`); Vision tower (`~1.6 GiB` — already NOT loaded on cards!) | Embedding lookup 1 row (`6 KB`) on CPU + H2D (`~15 µs`) = **FREE** (`< 0.02 ms/tok`) | **`+0.38 GiB/chip`** (`+48K` KV tokens!) | **3rd** (`0.5 d`) |
| **H2d. Pinned Host Memory Direct Kernel Read** | **Measured on `v0.86.0` (`raw/lc1_breakdown_and_microbench.json`):** `ttnn.experimental.PinnedMemory` is **NOT exposed** in Python `ttnn` on this image; unpinned 4-chip H2D already hits **`26.65 GB/s`** (`6.66 GB/s/chip`). | `26.65 GB/s` agg H2D | N/A until upstream exposes `PinnedMemory` | **Measured & Closed** |

---

## H3 — Idle-CPU Correctness Monitor
- **Design:** Background low-priority CPU worker (`1–2` threads, `nice 19`) samples `1` in `N` served requests (e.g. `1` per 5 min), runs teacher-forced FP32 CPU reference on the last `16–32` tokens, computes `top-1` agreement and `KL(ref || served)`, and exports `ttmx_shadow_top1_agreement` and `ttmx_shadow_mean_kl` on `/metrics`.
- **Cost:** `0 ms` card time, `~28 s` on 2 idle CPU cores per sample, `0` impact on serving latency. **Build priority:** after H1a + H2a.
