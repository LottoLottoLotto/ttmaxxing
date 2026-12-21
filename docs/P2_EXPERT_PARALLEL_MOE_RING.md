# P2 Design Note: Expert-Parallel MoE on the 4-Chip Ethernet Ring

**Date:** 2026-12-21 | **Status:** CPU-only design note (no card work until reviewed)
**Reference:** Strata upstream `v0.2.36.1` (`69332f6`) — `/home/ttuser/work/upstream/engines-survey/strata/engine/include/strata/nemochonk/nemochonk_ep_multigpu.hpp:1-180` (MIT) and `docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md:94-100`.

---

## 1. What Strata's Latent-768 Expert Parallelism Does

In NemoChonk's `ShortcutMoE` (`28` layers), the routed branch operates in a **`768`-dim latent bottleneck** (`down_proj: 3072 -> 768`, `512` routed experts with `w1: 768 -> 1024`, `w2: 1024 -> 768`, top-`10` active per token, then `up_proj: 768 -> 3072`), while the shared expert operates directly in `3072`-dim (`sh_w1: 3072 -> 4096`, `sh_w2: 4096 -> 3072`).

Strata's `EP-4` design (`nemochonk_ep_multigpu.hpp:6-44`):
1. **Disjoint expert placement (`EpDisjointPlanner`):** Each of the 4 chips owns `512 / 4 = 128` **complete** experts per layer (`w1 [1024, 768]` + `w2 [768, 1024]`, unsharded!), placed disjointly using `STRP` heat + byte 2-opt balancing (`< 2%` skew). Total expert DRAM across 4 chips is **unchanged** (`22.31 GiB/chip` in exact `BFP8_B`).
2. **Latent-768 exchange (`LatentEpTransport`):** Each chip computes only the active routed experts it owns, sums their weighted `768`-dim latent outputs locally, and exchanges **`768`-dim** (`1,536 B/row` BF16 or `3,072 B/row` FP32 — **`4×` smaller** than `3,072`-dim) across the ring with deterministic rank-order reduction (`0 + 1 + 2 + 3`, bit-identical to `EP-1`).
3. **Replicated `up_proj` (`768 -> 3072`):** After the `768`-dim latent all-reduce, each chip projects `up_proj` locally (`28 × 768 × 3072 × 2 B = 132 MB/chip` — tiny!).

---

## 2. How It Maps to Our K1 Kernel, Memory Layout & All-Reduce Floor

### Current TP=4 MoE Layout (`nemochonk_tt/moe.py`, `nemochonk_tt/k1_moe.py`)
- Each chip holds **all 512 experts TP-sharded 4 ways** (`w1 [256, 768]`, `w2 [768, 256]` per chip) and **shared expert TP-sharded 4 ways** (`sh_w1 [1024, 3072]`, `sh_w2 [3072, 1024]`).
- Per MoE layer (`28` layers), we currently run **1 combined `all_reduce_tp` of `[1, 1, 1, 3072]` FP32** (`12,288 B`, `~53–57 µs` per call; `28 × 55 µs = 1.54 ms` out of our `5.27 ms` total all-reduce budget across ~100 calls/step).
  - *Note:* In our S6/S7 build we ALREADY fused the MoE routed + shared reductions into **one** `ar_3072` per MoE layer (`28` calls total, NOT `56`).

### What EP-4 Changes & What It Actually Saves
1. **Payload vs latency on Blackhole 2-link Ring (`1×4`):**
   - At `M = 1` decode, `ar_3072` FP32 is only `12 KiB` (`24` tiles); `ar_768` FP32 is `3 KiB` (`6` tiles) and `ar_768` BF16 is `1.5 KiB` (`3` tiles).
   - On the 4-chip Blackhole Ethernet ring, `53 µs` for `12 KiB` is **latency-bound, NOT bandwidth-bound** (at `~100 GB/s` 2-link wire speed, `12 KiB` transfer time is `< 0.2 µs`; the remaining `~52 µs` is kernel launch + 3-hop fabric barrier latency!).
   - **CRITICAL FINDING:** Replacing `ar_3072` with `ar_768` **cannot eliminate the barrier** if the shared expert is still TP-sharded (`sh_w2` still produces a `[1, 1, 1, 3072]` partial that needs `ar_3072`!).
   - To actually eliminate `ar_3072` in MoE layers (`1.54 ms` out of `5.27 ms`), you must **BOTH**:
     - (a) Exchange the `768`-dim routed latent (`ar_768`), AND
     - (b) **Replicate** the shared expert (`sh_w1` + `sh_w2`: `28 × 2 × 3072 × 4096 × 1.0625 B = 0.75 GB/chip` in BFP8 or `1.41 GB/chip` in BF16 — **fits in our 3.3 GiB/chip headroom**, and our earlier S8/Q2 measurement showed replicated shared expert costs `+0.3 ms` matmul compute on 1 chip vs TP=4).
   - Even then, you STILL pay **one** `ar_768` barrier per MoE layer (`28 × ~45–50 µs ≈ 1.3 ms`) — so the net all-reduce savings at `M = 1` is only **`~0.1–0.25 ms/tok`**, NOT `1.54 ms`!

### What Breaks or Degrades Under EP-4 on Our 4-Chip Ring
1. **Dynamic per-token expert load imbalance (THE DEALBREAKER AT `M = 1`):**
   - Each token routes to `top_k = 10` of `512` experts. Under disjoint `EP-4`, the expected number of active experts per chip is `10 / 4 = 2.5`, **but the maximum across 4 chips per token is `max(Multinomial(10; 1/4, 1/4, 1/4, 1/4))` with `E[max] ≈ 4.3` and `P(max >= 5) ≈ 35%`!**
   - Under **TP=4**, every chip executes **exactly `10 × 256 = 2,560` hidden rows** (`100%` balanced every single token, `53 µs/layer`).
   - Under **EP-4**, the slowest chip executes `4–6` full experts (`4,096–6,144` hidden rows) = **`1.6×–2.4×` MORE DRAM bytes streamed on the critical path** (`53 µs -> 85–127 µs/layer` -> **`+0.9 to +2.1 ms/tok` SLOWER**, wiping out any collective savings by `5–10×`!).
   - *Why Strata's `EP-4` works on GPUs with `2×24 GB` / `4×16 GB`:* Strata's primary goal for `EP-4` is **avoiding PCIe host-RAM misses** when `14,336` experts don't fit on 1 GPU, and amortizing load skew across `C1–C8` batches (`M = 8..64`). On our `4×32 GB` Blackhole box, **100% of experts already fit in TP=4 DRAM with zero host misses and 0% load skew!**
2. **K1 kernel rewrite + trace incompatibility:**
   - Current `k1_experts` runs a fixed static loop of `10` experts × `256` hidden rows (constant tile count -> 100% trace-friendly). Under EP-4, each chip has a **variable** number of local hits (`0..10`), requiring dynamic skip logic inside the trace and `4×` wider L1 intermediate buffer (`[1024]` instead of `[256]` hidden dim).
3. **Verify rows (`M = 2, 4`) & shared expert:**
   - At `M = 4` verify (`40` routed picks/layer), `E[max]` improves (`~13.5` vs `10` mean = `1.35×` skew), still worse than TP=4's `1.00×` perfect balance.
   - Shared expert either stays TP-sharded (requiring `ar_3072`, defeating EP-4) or is replicated (`+1.41 GB/chip` BF16 / `+0.75 GB/chip` BFP8 and `4×` slower shared matmul per chip).

---

## 3. Verdict & Where EP-4 *Does* Belong

- **For NemoChonk `M = 1` single-stream decode on `4× Blackhole`:** **DO NOT replace TP=4 with EP-4.** TP=4 has `0%` dynamic load skew (`2,560` hidden rows/chip), whereas EP-4 suffers `1.6×–2.4×` per-token skew (`+0.9–2.1 ms/tok` regression) for at most `~0.1–0.25 ms` of payload reduction on a latency-bound ring.
- **Better attack on the `5.27 ms` all-reduce floor:** Upstream `tt-metal` one-shot `all_reduce_async` over L1-sharded cores (from P1 / `qwen38_27b_qb2`), BF16 wire format behind the 8K drift gate (buun), and keeping TP=4's perfect balance.
- **Where EP-4 *is* worth revisiting:** **M3 high-batch concurrency (`B = 8`, `80` routed picks/layer -> skew drops to `~1.18×`)** or **M5 DeepSeek-V4.1-Flash** if disjoint card-resident expert placement doubles unique card-resident experts across 4 chips (`4×` larger hot set, cutting CPU-tier misses — which *does* pay off massively on DeepSeek because DeepSeek is host-DDR5 bound!).

---

## 4. Complete 100-Reduction Breakdown Table (What Can Be Removed vs What Remains)

Accounting for all **`100`** `FLOAT32` `all_reduce` calls measured inside the actual M=1 decode trace on BOTH pins (`raw/p1_step3_full_{pinned,cand}.json`: `m1_trace_all_reduce_total = 100`, `DataType.FLOAT32: 100`; microbench `43.74 µs` L1 FP32 / `39.29 µs` L1 BF16 on pinned `8c48a109`, and `27.93 µs` L1 FP32 / `20.20 µs` L1 BF16 on candidate `v0.86.0-dev20261221` — `raw/p1_step2_kernels_{pinned,cand}.json`):

| Reduction Group | In-Trace Count (M=1) | (a) Expert-Parallel EP-4 | (b) Replicate Weights Instead of TP=4 (Extra DRAM/Chip & Streaming Cost) | (c) Merge Adjacent Reductions | (d) Candidate Pin `v0.86.0` AR (`43.7 -> 27.9 µs` FP32 / `20.2 µs` BF16) | Best Verdict |
|---|---:|---|---|---|---|---|
| **MoE routed latent (`28` layers, `768`-dim)** | `28` | Still needs `28 × ar_768` + causes `1.6×–2.4×` dynamic load skew (`+0.9..2.1 ms` slower at `M=1`). **No.** | Impossible (`+66.9 GiB/chip` in BFP8). | Could merge with MoE shared (`ar_3072`) by projecting `up_proj` before reduce (`-28` calls, `-0.78 ms` cand) — gated in Q2/P2. | **FP32:** `1.22 -> 0.78 ms` (`-0.44 ms`). **BF16 wire:** `0.57 ms` (`-0.66 ms`). | **Merge with shared or use (d).** |
| **MoE shared (`28` layers, `3072`-dim)** | `28` | Replacing with `ar_768` requires replicating shared expert (`+0.75 GiB` BFP8) & adds `+0.9..2.1 ms` skew. **Net worse.** | Replicating shared costs `+0.75 GiB` BFP8 and `+0.3 ms` compute vs `-0.78 ms` AR. | Merges with MoE routed above (`56 -> 28` MoE calls); cannot merge across `WideResidual` + next mixer. | **FP32:** `1.22 -> 0.78 ms` (`-0.44 ms`). **BF16 wire:** `0.57 ms` (`-0.66 ms`). | **Use (d) candidate pin.** |
| **GDP `wo` (`32` layers)** | `32` | N/A (not MoE). | Replicating 32 GDP layers costs **`+2.85 GiB/chip` BF16 (`+1.58 GiB` BFP8)** AND **`4×` GDP streaming + recurrence (`+4.5 ms`)**. **Hard no.** | Cannot merge across `WideResidual` + next FFN norm/nonlinearity. | **FP32:** `1.40 -> 0.89 ms` (`-0.51 ms`). **BF16 wire:** `0.65 ms` (`-0.75 ms`). | **Use (d) candidate pin.** |
| **DSA `wo` (`8` layers)** | `8` | N/A (not MoE). | Replicating `wq`+`wo` across 8 DSA layers costs **`+288 MiB/chip` BF16 (`+160 MiB` BFP8)**, adds `+0.30 ms` matmul streaming vs `-0.22 ms` cand AR saved. **Net ~0 / slightly worse.** | Cannot merge across `WideResidual` + next FFN. | **FP32:** `0.35 -> 0.22 ms` (`-0.13 ms`). **BF16 wire:** `0.16 ms` (`-0.19 ms`). | **Use (d) candidate pin.** |
| **Dense FFN `w2` (`4` layers)** | `4` | N/A (not MoE). | Replicating 4 Dense FFNs costs **`+432 MiB/chip` BF16 (`+240 MiB` BFP8)**, adds `+0.40 ms` streaming vs `-0.11 ms` cand AR saved. **Net worse.** | Cannot merge across `WideResidual` + next mixer. | **FP32:** `0.17 -> 0.11 ms` (`-0.06 ms`). **BF16 wire:** `0.08 ms` (`-0.09 ms`). | **Use (d) candidate pin.** |
| **TOTAL** | **`100`** (`FLOAT32`) | **Rejected at `M=1`** (`+0.9..2.1 ms` skew regression) | **Rejected** (`+0.7..4.5 ms` extra compute/streaming exceeds AR saved) | **`-28` possible** if MoE routed+shared merged (`100 -> 72`) | **Measured full-model delta: `-1.06 ms`** (`20.00 -> 18.94 ms` release); **BF16 wire projected extra `-0.77 ms`** | **Candidate pin (d) + BF16 wire + `all_reduce_async` (Q2).** |

### Resulting Plain Decode Step Time (Measured Release Precision & Projected Q4(h) BFP8)

| Scenario | Weight Streaming | `100` All-Reduces | Other Ops / Launch Overhead | Total Step (ms) | Plain `tok/s` |
|---|---:|---:|---:|---:|---:|
| **Release precision on pinned `8c48a109`** | `~7.0 ms` | `~4.37 ms` (`43.7 µs` L1 FP32) | `~8.6 ms` | **`20.00 ms`** `[measured]` | **`50.0`** |
| **Release precision on candidate `v0.86.0` (FP32 AR)** | `~7.0 ms` | `~2.79 ms` (`27.9 µs` L1 FP32) | `~9.1 ms` | **`18.94 ms`** `[measured, -1.06 ms]` | **`52.8`** |
| **Release precision + Q2 BF16 wire AR (`20.2 µs`, gated)** | `~7.0 ms` | `~2.02 ms` (`-0.77 ms`) | `~9.1 ms` | **`~18.2 ms`** `[projected]` | **`~55.0`** |
| **Q4(h) BFP8 on pinned `8c48a109`** | `~5.8 ms` | `~4.37 ms` | `~6.6 ms` | **`16.78 ms`** `[measured]` | **`59.6`** |
| **Q4(h) BFP8 on candidate `v0.86.0` (FP32 AR)** | `~5.8 ms` | `~2.79 ms` (`-1.06 ms` measured rel delta) | `~7.1 ms` | **`~15.7 ms`** `[projected]` | **`~63.6`** |
| **Q4(h) BFP8 on candidate `v0.86.0` (BF16 wire AR, gated)** | `~5.8 ms` | `~2.02 ms` | `~7.1 ms` | **`~14.9 ms`** `[projected]` | **`~67.0`** |

**Conclusion for M3-era kernel work:** A bandwidth-only estimate of `120–250 tok/s` (`4–8 ms`) ignores the `72` irreducible inter-chip barriers (`1.45–2.01 ms` even on the `1.6–1.95×` faster candidate pin) and per-layer op-launch glue (`~5.6–7.5 ms`). Neither EP-4 nor weight replication beats TP=4 at `M=1`. The two highest-ROI decode levers are **(1) qualifying the `v0.86.0` candidate pin (`-1.14 to -1.69 ms` immediately on AR, plus faster host/device dispatch)** and **(2) M3 concurrency (`B = 2, 4, 8`)**, which amortizes both weight streaming and the `72` barriers across multiple users!
