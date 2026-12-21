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
