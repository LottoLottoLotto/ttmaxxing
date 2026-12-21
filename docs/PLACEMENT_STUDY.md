# Placement Study — Across Cards, Host RAM, and Host CPU on `tt-quietbox`

**Hardware:** `2× p300c` = 4 Blackhole chips (`1×4` 2-link Ring, `31.83 GiB/chip` usable, `31.0 GiB/chip` allocatable = `124 GiB` total), PCIe Gen4 x4 per chip, 16-thread host CPU, `249 GiB` host RAM.
**Evidence discipline:** Every number on this box cites its raw file; P150 numbers keep their original labels (`measured`/`reported`/`inference`); every projection is explicitly labelled `inference`.

---

## Part A — Measured Plumbing on `tt-quietbox`

### A.1 PCIe Host↔Device Throughput (`raw/placement_a1_a3_plumbing.json`, stock `copy_host_to_device_tensor` / `to_torch`, unpinned PyTorch host tensors)

| Payload | 1-Chip H2D (`ms` / `GB/s`) | 1-Chip D2H (`ms` / `GB/s`) | 4-Chip Simultaneous H2D (`ms` / agg `GB/s` / per-chip) | 4-Chip Simultaneous D2H (`ms` / agg `GB/s`) |
|---|---:|---:|---:|---:|
| **1 MB** | `0.163 ms` / `6.42 GB/s` | `0.228 ms` / `4.59 GB/s` | `0.331 ms` / `12.66 GB/s` (`3.17`) | `0.950 ms` / `4.42 GB/s` |
| **16 MB** | `2.395 ms` / `7.01 GB/s` | `8.543 ms` / `1.96 GB/s` | `2.852 ms` / `23.53 GB/s` (`5.88`) | `28.279 ms` / `2.37 GB/s` |
| **256 MB** | `40.095 ms` / `6.70 GB/s` | `147.263 ms` / `1.82 GB/s` | `48.888 ms` / `21.96 GB/s` (`5.49`) | `577.830 ms` / `1.86 GB/s` |
| **1 GB** | `158.679 ms` / `6.77 GB/s` | `554.707 ms` / `1.94 GB/s` | `184.631 ms` / `23.26 GB/s` (`5.82`) | `2281.558 ms` / `1.88 GB/s` |

- **Takeaways:**
  - **H2D scales cleanly to all 4 chips at once:** **`23.5 GB/s` aggregate** (`5.88 GB/s/chip`, ~90% of PCIe Gen4 x4 payload ceiling), fixed overhead `~10–30 µs` at 1 MB.
  - **D2H via unpinned `ttnn.to_torch` is ~1.9 GB/s** (host page-copy limited). Never put large D2H reads on the per-token critical path; keep readbacks to tiny metadata (4 B argmax, 6 KB hidden state).
  - **Pinned host memory (`ttnn.experimental.PinnedMemory` / host-DMA inside traces):** Used by Strata `fnx` on P150 (`sibling_audit__FLASH_NEXT_TRANSFER.md:27, 73`, `reported`), not yet benchmarked on `8c48a109` here (marked `UNVERIFIED` for this image).

### A.2 Host RAM Bandwidth & 16-Thread CPU Compute (`raw/placement_a2_cpu.json`)

| Operation (16 threads, PyTorch CPU) | Measured Time / Bandwidth | Implication for NemoChonk |
|---|---:|---|
| 1 GiB RAM-to-RAM copy | `88.28 ms` (`24.33 GB/s` R+W, `12.16 GB/s` payload) | Host RAM is ~`15×` slower than 1 Blackhole chip's DRAM (`~360 GB/s`) and ~`60×` slower than 4 chips (`~1.4 TB/s`). |
| 1 expert pair (`768×4096×768`, BF16/FP32, `M=1`) | `5.05 ms` (BF16) / `5.11 ms` (FP32) | 10 experts × 1 layer = `50.5 ms` on CPU vs **`0.068 ms`** on K1 (`740×` slower on CPU!). **Never compute routed experts on CPU.** |
| GDP recurrence (`24H × 128×64`, 3 Householder, FP32, `1 tok × 1 layer`) | **`0.125 ms`** (`4.0 ms/tok` for 32 layers) | **`5.8×` faster than stock-op sequential GDP on device (`~23 ms/tok` for 32 layers)**! Explains why hybrid host-CPU GDP prefill is faster than stock device prefill until K3 exists. |
| Router top-10 (`512` experts, FP32) | `0.0076 ms` (`7.6 µs`) | Negligible on CPU, but host round-trip breaks mega-trace — on-device `NemoChonkTopKRouting` wins by enabling 1 mega-trace. |
| `min_p=0.005` sampling on `262,144` vocab (dense `torch.multinomial`) | **`22.531 ms`** | **Major catch:** dense `multinomial` over 262K zeros wasted `22.5 ms/tok`! Filtering to `probs > 0` before `multinomial` (`spec_sample.py`) cuts this to `<0.3 ms`. |

### A.3 Chip-to-Chip CCL Ring (`raw/placement_a1_a3_plumbing.json`, traced `ttnn.all_reduce` on `1×4` Ring)

| Payload | `num_links=1` (`µs` / eff `GB/s`) | `num_links=2` (`µs` / eff `GB/s`) | Notes |
|---|---:|---:|---|
| `6 KB` (`[1,1,1,3072]` BF16) | **`51.27 µs`** (`0.12 GB/s`) | `55.89 µs` (`0.11 GB/s`) | Latency-bound; 1 link is `4.6 µs` faster! |
| `12 KB` (`[1,1,1,3072]` FP32) | **`57.73 µs`** (`0.21 GB/s`) | `59.48 µs` (`0.21 GB/s`) | Latency-bound; 100 all-reduces/step = **`~5.8 ms/step`**. |
| `256 KB` (`[1,1,32,4096]` BF16) | **`54.50 µs`** (`4.81 GB/s`) | `57.73 µs` (`4.54 GB/s`) | Still latency-bound up to 256 KB! |
| `4 MB` (`[1,1,512,4096]` BF16) | `217.89 µs` (`19.25 GB/s`) | **`149.08 µs`** (`28.13 GB/s`) | Bandwidth-bound in prefill; 2 links give `1.46×` speedup. |

- **Immediate free lever discovered (`inference`):** Switching decode `all_reduce_tp` (`<= 12 KB`) from `num_links=2` to `num_links=1` saves `~2–4 µs × 100 = ~0.2–0.4 ms/step`, and keeping `num_links=2` for prefill (`>= 4 MB`) keeps `28.1 GB/s`!

### A.4 Expert Usage Statistics (`UNVERIFIED — scheduled after Step 5/6`)
- Full 50K-token mixed-prompt expert usage histogram (concentration of hottest 25%/50%, stability across code/math/prose, adjacent-token locality) will be captured directly from our K1 on-device router (`k1_bufs["sel"]`) during the Step 6 long-context / benchmark runs and appended here.

---

## Part B — Across-Card Layouts for NemoChonk-Nano-95B (Arithmetic from Part A + Measured Budgets)

Current measured baseline (**TP=4 + K1 single mega-trace**, `raw/k1_4_full.json` & `raw/step4_2_mtp_full.json`):
- **Memory:** `24.9 GiB/chip` (`22.3 GiB` K1 experts + `2.4 GiB` dense BF16 + `0.2 GiB` states/KV), `6.1 GiB/chip` free.
- **Reductions/token:** `32 (GDP) + 8 (DSA) + 4 (Dense) + 28×2 (MoE shared + routed) = 100` `all_reduce`s × `58 µs` = **`5.8 ms/tok`**.
- **Measured `M=1` decode:** **`53.8 ms/tok` (`18.6 tok/s`)** — of which K1 MoE experts are **`1.91 ms`** (`245 GB/s`), full 28 MoE layers are **`8.53 ms`**, 32 GDP layers are **`~23 ms`** (stock sequential), `all_reduce`s are `5.8 ms`, wide-residual/norms/DSA/lm_head are `~16.5 ms`.

| Layout | Reductions / tok | Bytes read / chip / tok (MoE) | Memory / chip | Projected `M=1` `ms/tok` (`inference`) | Exactness (`verify == plain`) | Verdict |
|---|---:|---:|---:|---:|---|---|
| **1. Current TP=4 everywhere (K1 mega-trace)** | `100` (`5.8 ms`) | `468 MB` (`1.91 ms`) | `24.9 GiB` | **`53.8 ms` (measured)** | **Bit-exact (`max_abs=0.0`)** | **Best for single-stream decode now.** |
| **2. Expert-Parallel (EP=4, 128 whole experts/chip)** | `72` (`4.2 ms`) + `28` all-gathers (`1.6 ms`) = `5.8 ms` | `~468 MB` avg, **`~936–1400 MB` worst-case straggler** (`3.8–5.7 ms`) | `24.9 GiB` | `~56–58 ms` (**slower** due to straggler imbalance: 10 experts land unevenly across 4 chips!) | Same if FP32 sum | **Reject for `M=1` decode.** Wins only at large prefill batch (`C >= 256`) where load balances. |
| **3. Pipeline Parallel (PP=4, 10 blocks/chip)** | **`0`** (`0 ms`, only 3 P2P hops = `~0.15 ms`) | **`1,872 MB`/chip** (`4×` bytes/layer on 1 chip -> `7.6 ms` K1 MoE!) | `24.9 GiB` | `~55–57 ms` (`-5.6 ms` CCL, `+5.7 ms` 4× MoE + `+2 ms` 4× dense reads) for `B=1`; **~`3.5×` throughput at `B=4` concurrent sequences or 4 prefill chunks!** | Exact (no TP split!) | **Neutral for `B=1` latency; strong winner for `B >= 4` concurrency or chunked prefill.** |
| **4. Hybrid: Replicate small dense/attn, TP=4 on MoE + LM head** | `~60` (`3.5 ms`, saves 40 ARs = **`2.3 ms`**) | Same `468 MB` K1 MoE; `+1.5 GiB/chip` dense weights (`26.4 GiB/chip` fits!) | `26.4 GiB` | `~52.5 ms` (`-2.3 ms` CCL, `+1.0 ms` 4× larger DSA/GDP projections) -> net **`~1.3 ms` (~2.4%)** | Bit-exact | Marginal gain (`~2.4%`), not worth the complexity before K3. |
| **5. Role-Split (3 chips target + 1 chip MTP drafter)** | N/A — target weights (`99.6 GiB`) do **not** fit on 3 chips (`93 GiB` allocatable)! | — | `33.2 GiB` (**OOM!**) | Impossible without host-spilling experts | — | **Infeasible** for 95B on 4× 31 GiB chips. |

- **Key conclusion for NemoChonk across cards:** **TP=4 everywhere with K1 is already near-optimal for single-stream latency.** The dominant bottleneck is **NOT** CCL (`5.8 ms`) or MoE (`1.91 ms`) — it is **stock-op sequential GDP recurrence (`~23 ms` at `M=1`, `+27 ms/row` in MTP verify)**!

---

## Part C — Host RAM & Host CPU Offload Rules (Quantitative Break-Even)

From Part A (`23.5 GB/s` 4-chip H2D, `5.88 GB/s/chip` H2D, `24.3 GB/s` host RAM, `0.125 ms/tok/layer` CPU GDP, `5.05 ms` CPU expert):

| Component | Device Size | Host Offload Cost (`measured` / `inference`) | Decision |
|---|---:|---|---|
| **Token Embedding Table (`262,144 × 3072` BF16)** | `1.50 GiB` total (`0.38 GiB/chip`) | Lookup 1 row (`6 KB`) on CPU + H2D (`~15 µs`) = **FREE** (`<0.02 ms/tok`) | **Offload to host RAM whenever DRAM is tight** (saves `0.38 GiB/chip`, zero speed cost, exact bits!). |
| **Cold Routed Experts (Strata PCIe streaming)** | `1.67 MB/expert` (4 chips, BFP8) or `0.88 MB/expert` (BFP4) | At `23.5 GB/s` 4-chip H2D: **`0.071 ms` per BFP8 expert miss** (`0.038 ms` BFP4). Over 28 layers × 10 experts = 280 lookups/tok: at `80%` device hit rate (`56` misses/tok), added PCIe cost = **`4.0 ms/tok` (BFP8) / `2.1 ms/tok` (BFP4)** (`inference`, assuming pinned DMA). | **Viable and cheap when a model exceeds 124 GiB** (like Qwen3.8 Flash-Next!), **unnecessary for NemoChonk** (fits 100% resident). Exactness is **0% affected** (identical weight bits!). |
| **Idle-Session KV + GDP State Parking** | `~20 MB` GDP + `~512 MB` KV @ 8K | `532 MB` H2D @ `23.5 GB/s` = **`22.6 ms`** restore; D2H @ `1.9 GB/s` = `280 ms` save (P150 `reported`: `~10 ms` for recurrent state alone). | **Great for multi-session server** (parks dozens of sessions in 249 GiB host RAM at ~25 ms swap). |
| **Vision Tower** | `~1–2 GiB` | Only runs once per image at prefill, never in decode. | **Keep in host RAM** (or load on chip 0 on demand); never pin in decode DRAM. |
| **GDP Recurrence in Prefill** | — | **`0.125 ms/tok/layer` = `4.0 ms/tok` (32L)** on 16-thread CPU vs `~23 ms/tok` stock device sequential (`5.8×` faster on CPU!). | **Keep on host CPU for prefill** unless/until K3 (fused device GDP chunk kernel) is built. |
| **Routed Expert Compute / MTP Head on CPU** | — | `50.5 ms/layer` on CPU vs `0.068 ms/layer` on K1 (`740×` slower). | **NEVER compute experts or MTP on CPU.** |

**Rule of Thumb for `tt-quietbox`:**
- **Put on Host RAM:** lookup-only tables (embeddings, PLE), cold experts (when model > 110 GiB), idle session states, vision weights.
- **Put on Host CPU:** sequential-in-time tiny-state recurrences during **prefill** (GDP/GDN), sparse `min_p` sampling (`<0.3 ms`), router/prefill scheduling.
- **Keep on the 4 Blackhole Chips:** ALL active streamed weights (hot experts, dense projections, LM head, MTP head) and ALL per-token decode ops inside a single mega-trace. Never add a `>0.5 ms` host round-trip inside the per-token decode critical path.

---

## Part D — Qwen3.8-Flash-Next Sizing & 4-Chip Placement Candidates (Metadata-Only, No Weights Downloaded)

Sources: `/home/ttuser/work/models-meta/qwen38-flash-next-fp8/{config.json,model.safetensors.index.json}`, `/home/ttuser/work/models-meta/qwen38-flash-next-p150-tt-model/README.md`, `handoff/ref/sibling_audit__FLASH_NEXT_TRANSFER.md`.

### D.1 Parameter & Byte Inventory (`Qwen/Qwen3.8-Flash-Next-FP8`, `185.50 GB` / `172.76 GiB` across 131 shards)
- **Architecture (`config.json`):** `model_type=qwen4_exp_text`, `48` layers (`36` GDN linear attention + `12` QSA full attention), `hidden=2560`, `vocab=248,320`, `512` routed experts (`top_k=10`, `moe_inter=640`, SwiGLU 3 matrices `gate/up/down`), `shared_inter=640`, `1` MTP layer (`512` experts), vision encoder.
- **Parameter split (`inference` from `config.json` dims + `152,089` index keys):**
  - **Routed experts (48L × 512 × 3 × 2560 × 640):** `120.80B` params (`112.5 GiB` FP8 / **`119.5 GiB` BFP8_B** / **`63.3 GiB` BFP4_B**).
  - **MTP routed experts (1L × 512 × 3 × 2560 × 640):** `2.52B` params (`2.34 GiB` FP8 / `2.49 GiB` BFP8_B / `1.32 GiB` BFP4_B).
  - **Embeddings + LM Head (`2 × 248,320 × 2560`):** `1.27B` params (`2.37 GiB` BF16 / `1.26 GiB` BFP8_B).
  - **Dense attn/GDN/shared/HC/PLE/vision:** `~10–12B` params (`~20 GiB` BF16 / `~11 GiB` BFP8_B; P150 `sibling_audit` notes PLE INT8 is `~19.4 GiB` host RAM on Qwen4, exact Flash-Next PLE table size `UNVERIFIED` until shard headers are inspected).
- **What P150 (`Lottolabs/Qwen3.8-Flash-Next-Coder-P150-tt-model`) does (`README.md:17, 45, 76`, `reported`):**
  - Pruned to 256 experts (GSQ-RCO) + IQ1_M dense + GPTQ-BFP4 experts (`8,680 / 12,288` = `24.0 GB` in P150 DRAM, `3,608` = `14 GB` pinned host RAM read over PCIe inside trace; `41.1–50.9 tok/s` with MTP).

### D.2 Three Candidate Placements on `tt-quietbox` (4 Blackhole Chips = `124 GiB` Allocatable + `249 GiB` Host RAM)

| Candidate | Routed Experts (all 512, unpruned!) | Dense + Attn + LM Head + MTP | Host RAM Used | Device DRAM / Chip | Projected Offload Cost (`inference`) | Trade-off & First Measurement Needed |
|---|---|---|---|---|---|---|
| **P1: Full-512 GPTQ-BFP4 100% Resident (TP=4)** | **100% on-chip** (`63.3 GiB` BFP4_B = `15.8 GiB/chip`) | `~15 GiB` BFP8/BF16 (`3.8 GiB/chip`) + MTP (`0.4 GiB/chip`) | `~10–20 GiB` (PLE + embed + vision) | **`~20.0 GiB/chip`** (`11 GiB/chip` free for 131K KV!) | **`0 ms/tok` PCIe expert misses!** | **Best speed + zero pruning!** Requires validating BFP4_B (or GPTQ-BFP4) accuracy vs FP8 reference first. |
| **P2: Full-512 Exact BFP8_B Tiered (80% On-Chip + 20% Pinned Host RAM)** | `80%` hot on-chip (`95.6 GiB` = `23.9 GiB/chip`), `20%` cold in host RAM (`23.9 GiB`) | `~15 GiB` (`3.8 GiB/chip`) + embed/PLE on host | `~45 GiB` pinned | **`~28.0 GiB/chip`** (`3 GiB/chip` free) | At `~85–90%` dynamic hit rate (`48–72` misses/tok × `5.0 MB` BFP8 / `23.5 GB/s`): **`~10–15 ms/tok`** (`inference`) | **Near-exact FP8 quality without pruning!** Must measure real expert hotness curve (A.4) & pinned-DMA inside trace on `8c48a109` first. |
| **P3: Pruned-256 Exact BFP8_B 100% Resident (TP=4)** | **100% on-chip** (`59.8 GiB` BFP8_B = `14.9 GiB/chip`) | `~15 GiB` (`3.8 GiB/chip`) + MTP (`0.7 GiB/chip`) | `~10–20 GiB` (PLE + embed) | **`~19.4 GiB/chip`** (`11.6 GiB/chip` free!) | **`0 ms/tok` PCIe misses!** | Exact BFP8_B on all 256 Coder experts, zero host-expert complexity; trades general-domain pruned experts for zero quant loss. |

- **Recommendation for Qwen3.8-Flash-Next on `tt-quietbox` (`inference`):** **P1 (all 512 experts 100% resident in BFP4_B, TP=4, ~20 GiB/chip)** is uniquely enabled by having 4 Blackhole chips (`124 GiB` vs P150's `31 GiB`) — zero expert pruning AND zero PCIe expert misses! If FP8-level precision is required, **P2 (80/20 tiered BFP8_B)** is the fallback.


---

## Part A.4 — Measured Expert Usage Statistics (`raw/placement_a4_usage.json`)

Captured from exact on-device K1 routing across 4 distinct prompt categories (`code`, `math`, `prose`, `qa`, `512` tokens each = `2,048` tokens × `28` MoE layers = **`57,344` token-layer routing events = `573,440` expert selections**):

| Metric (across 28 MoE layers) | Mean | Min (layer) | Max (layer) | Placement Implication |
|---|---|---|---|---|
| **Hottest 25% of experts (128 / 512) coverage** | **`70.7%`** | (see raw JSON) | (see raw JSON) | Strong skew: a 128-expert device cache covers ~71% of picks |
| **Hottest 50% of experts (256 / 512) coverage** | **`90.0%`** | (see raw JSON) | (see raw JSON) | 256 resident experts cover 90% of traffic; remaining 256 are cold tail (10%) |
| **Cross-category Jaccard of top-25% (`code/math/prose/qa`)** | **`0.329`** | — | — | Hot set shifts materially by domain -> dynamic LRU/LFU cache beats static pruning |
| **Temporal locality: reuse from `t-1` (lag 1)** | **`33.3%`** | — | — | 1/3 of experts repeat on the immediately next token |
| **Temporal locality: reuse within last 4 tokens (lag 4)** | **`50.4%`** | — | — | Half of routed experts repeat within an MTP-3 (`M=4`) verify window! |
| **Temporal locality: reuse within last 16 tokens (lag 16)** | **`70.1%`** | — | — | High short-window locality -> small DRAM/L1 expert cache absorbs >70% of misses |

**Takeaway for host-offload models (e.g., Qwen3.8-Flash-Next BF16 / larger MoEs):**
- Keeping the hottest 50% of experts resident in device DRAM (dynamic LRU/LFU) captures **90.0%** of selections, leaving only **10%** (1.0 expert/layer/token) to fetch over PCIe (`23.53 GB/s` agg = `~134 µs` per 3.15 MB BF16 expert or `~34 µs` per 0.8 MB BFP4 expert).
- For `Qwen3.8-Flash-Next-FP8` specifically, however, **all 512 experts fit 100% resident on our 4 Blackhole chips in `BFP4_B`** (`63.3 GiB = 15.8 GiB/chip`), eliminating PCIe offload entirely.


---

## Addendum (Reviewer Audit): Lossy BFP4 Disclosure & Hot-Set Break-Even Arithmetic

### 1. Qwen3.8-Flash-Next-FP8: Lossy `FP8 -> BFP4_B` vs Exact-Format Offload
- **Explicit lossiness disclosure:** The official `Qwen3.8-Flash-Next-FP8` checkpoint stores its 512 routed experts (`48` layers × `512` experts × `3 × 2560 × 640` SwiGLU = `120.80B` expert params) in **FP8 E4M3** (3-bit mantissa + 4-bit exponent + per-block scale). Converting FP8 E4M3 weights into Blackhole **`BFP4_B`** (3-bit mantissa + shared 8-bit exponent per 16 elements) is **LOSSY** (shared exponent per 16 elements drops per-element dynamic range; unlike NemoChonk's MXFP4, FP8 E4M3 is NOT provably exact in BFP4_B).
  - **Analogy only (UNVERIFIED for Qwen3.8-Flash-Next):** On NemoChonk's MXFP4 weights, converting to `BFP4_B` measured `~1e-2` per-layer error and required `BFP8_B` (`7-bit` mantissa) for `100.0%` exactness; on Glimmer's BF16 weights, `BFP4_B` MLP dropped full-model PCC below the BFP8 floor. The actual accuracy cost of `FP8 -> BFP4_B` on `Qwen3.8-Flash-Next-FP8` is **UNVERIFIED** and must be measured on CPU/1-layer before adopting.
- **Comparison of Resident Lossy vs Exact-Format Offload on 4 Blackhole Chips (`124.0 GiB` allocatable, `~15 GiB` non-expert + KV/state -> `~109 GiB` available for experts):**

| Option | Expert Format | Expert Footprint (Total / Per-Chip) | Fits 100% Resident? | Exactness vs FP8 Checkpoint |
|---|---|---|---|---|
| **Option 1 (Resident, Lossy)** | `BFP4_B` (4.5 b/w) | `63.3 GiB` / `15.8 GiB` | **Yes** (`~11 GiB/chip` free) | **LOSSY** (UNVERIFIED accuracy cost) |
| **Option 2 (Exact-ish, Offload)** | `BFP8_B` (8.5 b/w) | `119.5 GiB` / `29.9 GiB` | **No** (exceeds `109 GiB` budget by `~10.5 GiB` -> `~91%` resident / `~9%` in host RAM!) | Near-exact (7-bit mantissa > FP8's 3-bit, shared exp/16; UNVERIFIED) |
| **Option 3 (Exact, Offload)** | `BF16` (16 b/w) | `225.0 GiB` / `56.3 GiB` | **No** (`~48%` = `248/512` experts resident in `109 GiB`, `52%` in host RAM) | **100% Exact** (BF16 contains FP8 E4M3 exactly) |

### 2. Break-Even Arithmetic for a Device-Resident Hot Set (Using Measured Numbers)
Using our measured `tt-quietbox` numbers (`raw/placement_a1_a3_plumbing.json`, `raw/placement_a2_cpu.json`, `raw/placement_a4_usage.json`):
- **PCIe H2D (all 4 chips simultaneous):** `23.53 GB/s` aggregate (**`5.88 GB/s/chip`**).
- **Host CPU expert compute (16T, 1 NemoChonk expert `768×4096×768`):** **`5.05 ms`** (`~4.5 ms` for a Qwen3.8 SwiGLU expert `2560×640×3` = `4.92M` params).
- **K1 device expert compute (`BFP8_B`, 10 experts/layer):** `68.2 µs/layer` = **`~6.8 µs/expert`**.
- **Measured expert skew (`57,344` events):** hottest **25% (`128/512`)** cover **`70.7%`** of picks; hottest **50% (`256/512`)** cover **`90.0%`**; lag-1 reuse is **`33.3%`**.

**Break-even per cold-expert miss (Qwen3.8 SwiGLU expert = `4.92M` params):**
- **PCIe fetch to device (TP=4 -> `1.23M` params/chip):**
  - In `BFP8_B` (`1.31 MB/chip`): `1.31 MB / 5.88 GB/s = 0.223 ms` (`223 µs`) + `6.8 µs` K1 compute = **`0.230 ms/miss`**!
  - In `BF16` (`2.46 MB/chip`): `2.46 MB / 5.88 GB/s = 0.418 ms` (`418 µs`) + `~14 µs` compute = **`0.432 ms/miss`**!
- **Compute cold miss on host CPU instead of PCIe fetch:** **`~4.5–5.05 ms/miss`** -> **`10×–20× SLOWER` than PCIe H2D fetch + device compute!** (CPU compute only breaks even if `>= 10–20` misses can be hidden strictly in parallel behind device work of `>= 5 ms`, which does not hold within a single `~0.5–1.0 ms` layer!).
- **Decode cost of a 50% resident hot set (`256/512` experts -> `90.0%` hit rate, `1.0` miss/layer out of `10` active experts) on Qwen3.8 (`48` layers):**
  - `BFP8_B` hot set (`91%` resident = `~466/512` experts -> `~98%+` hit rate, `<= 0.2` misses/layer): `48 × 0.2 × 0.23 ms = 2.2 ms/token` total PCIe miss overhead!
  - `BF16` 50% resident hot set (`256/512` experts -> `90.0%` hit rate, `1.0` miss/layer): `48 × 1.0 × 0.43 ms = 20.6 ms/token` PCIe miss overhead (vs `~100 ms` if 100% streamed, or `~216 ms` if computed on CPU!).
  - **25% resident hot set (`128/512` experts -> `70.7%` hit rate, `2.93` misses/layer):** `48 × 2.93 × 0.43 ms = 60.5 ms/token` (`BF16`) or `32.3 ms/token` (`BFP8_B`).
  - **Conclusion:** On `tt-quietbox`, **PCIe fetch-to-device beats host-CPU expert matmul by `10×–20×` per miss**, and a **50%–91% device-resident dynamic LRU hot set in `BFP8_B`** keeps exact-ish Qwen3.8-Flash-Next-FP8 PCIe miss overhead down to **`~2–10 ms/token`**, avoiding lossy `BFP4_B` unless `BFP4_B` passes accuracy gates.
