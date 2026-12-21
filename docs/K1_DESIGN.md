# K1 Design — On-Device Routed-Expert Selection + Fused Streamed MoE Kernel

**Status:** Approved by Lotto (2026-12-19). Only K1 is approved as a custom kernel; K2/K3/K4 remain unapproved and all other model ops remain stock `ttnn`.
**Reference sources read:**
- `/home/ttuser/work/upstream/p150-tt-metal` (`lottolabs/qwen4-35b-a3b-p150` @ `835b7db9`):
  - `models/common/modules/moe/selected_experts.py` (`TopKRouting`, `BatchedTopKRouting`)
  - `models/common/modules/moe/kernels/batched_routing.cpp`, `topk_routing.cpp`, `routing_math.hpp`
  - `models/common/modules/moe/batched_experts.py`, `streaming_experts.py` (`shuffle_for_banks`)
  - `models/common/modules/moe/kernels/streaming/batched_experts_kernel.cpp`, `experts_matmul.hpp`
- Pinned container (`8c48a109`):
  - `models/demos/deepseek_v3_b1/unified_kernel_descriptor.py` (present)
  - `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/custom_mm.h` (present)
  - `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/deepseek_compute_kernel_hw_startup.h` (present)
  - `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h` (uses exact `_sfpu_sigmoid_<true>`)

---

## 1. NemoChonk Shortcut MoE Geometry (TP=4 on 4× Blackhole, 8 DRAM Banks/Chip)

Per MoE layer (28 layers total):
- `num_experts (E) = 512`, `top_k = 10`, `routed_scale = 3.16`, `clamp_scale = 16.0`
- `latent (K_in) = 768` (`24` tiles = `3` tiles/bank across 8 DRAM banks)
- `intermediate_total = 4096` -> TP=4 sharded to **`intermediate_local = 1024`/chip** (`32` tiles = `4` tiles/bank across 8 DRAM banks)
- **Non-gated FFN**: only `w1` (`[768, 1024]`) and `w2` (`[1024, 768]`) per expert — no `w3` gate projection!
- **Weights format:** MXFP4 decoded on host -> exact FP32 -> `BFP8_B` (`1088 B/tile`, 100.0% bit-exact to MXFP4; `1088 = 17 × 64`, 64-byte DRAM-aligned).
- **Bank-shuffled resident DRAM tensors (`WIDTH_SHARDED` across 8 DRAM banks, 2 tensors per layer instead of 1,024):**
  - `w1_bank`: `[E * 768, 1024]` (`[512 * 24, 32]` tiles) -> per bank: `4` output columns (`per_core_n = 4`), `24 × 4 = 96` tiles/expert = `104,448 B` (~102 KiB/expert), `51.0 MiB/bank` total (`408 MiB/chip`).
  - `w2_bank`: `[E * 1024, 768]` (`[512 * 32, 24]` tiles) -> per bank: `3` output columns (`per_core_n = 3`), `32 × 3 = 96` tiles/expert = `104,448 B` (~102 KiB/expert), `51.0 MiB/bank` total (`408 MiB/chip`).
  - Layout inside each bank shard (`shuffle_for_banks`): column-major tiles `(expert, nt, kt)` so each output column's `kt` tiles are contiguous in DRAM.
  - Maximum byte offset within a bank: `511 × 104,448 = 53,372,928 B` (~51 MiB) << 4 GiB (`uint32_t` safe).
  - Total 28-layer expert DRAM footprint: `28 × 2 × 408 MiB = 22.3 GiB/chip` (same bytes as stock, 56 buffers instead of 28,672).

---

## 2. Two Custom Kernels (Both `ttnn.generic_op`, Zero Allocations Inside Forward)

### 2.1 `NemoChonkTopKRouting` (On-Device Score-Space Sigmoid + Bias Top-K)
Matches `nemochonk_ref.py:sigmoid_bias_topk` (`moe.py:50-100`) exactly:
1. **Stock FP32 Tensix prelude (2 L1 ops, ~5 µs):**
   - `scores = ttnn.sigmoid(logits_fp32, fast_and_approximate_mode=False)` (`[1, 1, rows, E]` FP32, L1)
   - `keys = ttnn.add(scores, router_biases_fp32)` (`[1, 1, rows, E]` FP32, L1)
   - Keeping `logits`, `scores`, `router_biases`, and `keys` in **FP32** avoids BF16 rounding on near-ties (e.g., Layer 14 had key margin `0.000201`).
2. **Custom BRISC kernel (`nemochonk_routing.cpp`)** supporting `rows in (1, 2, 4, 8, 16)`:
   - Each row worker core reads its row of `keys` (FP32) and `scores` (FP32) from L1 (`E / 32` tiles × 128 B/tile = 2 KiB each for `E=512`).
   - **Exact FP32 top-k selection with integer bit-order (no soft-float in the 512-element scan):**
     `f32_order_key(u) = (u & 0x80000000u) ? ~u : (u | 0x80000000u)`
     Exact IEEE-754 ordering for finite values. Insertion into descending `top_k` list with `key <= threshold` skip and `best_key[pos - 1] < key` shift -> **ties strictly keep the lower expert ID**, matching `torch.topk(..., sorted=True)`.
   - **Exact FP32 normalization on the `top_k` (10) selected scores:**
     `total = sum(scores[id_k])`; `w_k = scores[id_k] * (routed_scale / total)` in FP32, rounded once (round-to-nearest-even) to BF16.
   - **Ascending union merge (core 0):**
     - `rows == 1`: single core writes `selection` (`UINT16 [1, 1, 1, width]`, ascending IDs, `selection[width - 1] = top_k`) and `weights` (`BF16 [1, 1, 1, width]`, zero-padded).
     - `rows > 1`: each row worker posts its `(id, weight_bf16)` record to core 0 via NOC + semaphore; core 0 builds the ascending expert union across all rows (`selection[width - 1] = union_count`) and writes per-row `weights[r, pos]` (`0.0` where row `r` did not select that expert).
   - **Pre-allocated outputs:** `selection` and `weights` are passed in as pre-allocated L1 ROW_MAJOR tensors (zero allocations during forward/trace).

### 2.2 `NemoChonkBatchedExperts` (Fused Streamed `w1 -> clamped_relu2 * weight -> w2 -> sum`)
Adapted from P150's `BatchedExperts` (`batched_experts.py` / `batched_experts_kernel.cpp`) for NemoChonk's non-gated `clamped_relu2` MoE and BFP8_B weights:

- **Stage 1 (`w1` + fused `clamped_relu2` + routing weight):**
  - `up_splits` worker cores per DRAM bank (2 or 3; `16` or `24` cores total; optimal DRAM bank core + row neighbours, packed via `_row_ranges`).
  - Experts in the union (`0 .. count-1`) are split round-robin across each bank's `up_splits` cores (`s = part; s < count; s += splits`).
  - Each core streams one expert's bank block (`kt = 24`, `per_core_n = 4`, `96` BFP8_B tiles = `104,448 B`, `8 × 13,056 B` NOC bursts, double-buffered in `cb_w` = `204 KiB` L1).
  - Compute (`TRISC`): `custom_mm_block<true, /*read_transposed=*/true>(cb_x, cb_w, g * kt, 0, 0, kt, per_core_n)` computes all `per_core_n = 4` output tiles directly into FP32 DEST slots `0..3` (`fp32_dest_acc_en = True`, `LoFi`).
  - **Why `LoFi` is exact here:** `reconfig_data_format<SrcOrder::Reverse, true>(cb_x, cb_w)` places `cb_x` (BF16 activations, 7-bit mantissa) in `SrcA` (7-bit mantissa in LoFi) and `cb_w` (MXFP4-derived BFP8_B weights, <=3-bit mantissa) in `SrcB` (5-bit mantissa in LoFi). Zero mantissa truncation on either operand; accumulation is FP32 in DEST.
  - **Fused SFPU `clamped_relu2(x) * weight` on PACK thread (in-place in FP32 DEST before packing):**
    - Avoids Blackhole's coarse 3-piece linear `_calculate_tanh_` LUT by using the exact non-approx SFPU sigmoid (`sigmoid_init<false>()`, `_sfpu_sigmoid_<true>`):
      $$\text{for } x \le 0: \quad 0$$
      $$\text{for } x > 0: \quad y = 32 \cdot \sigma(x \cdot 0.125) - 16 = 16 \cdot \tanh(x / 16), \quad \text{out} = y \cdot y \cdot w_r$$
    - Note `0.125`, `16.0`, `32.0` are exact powers of 2. Per-row weight `w_r` is loaded from `cb_route` (exact `0.0` if row `r` did not select expert `s`).
  - Writes compact L1-interleaved hidden tensor `h_compact`: `[1, 1, max_selected * row_groups * banks, per_core_n * tile_rows * 32]` (`ROW_MAJOR` BF16). For `rows=1, top_k=10`: `10 × 1 × 8 = 80` pages × `4 × 64 = 256 B` = **20 KiB** total L1!

- **Stage 2 (`w2` + fused expert sum in FP32 DEST):**
  - `down_splits` worker cores per DRAM bank (`1` -> `cols = 3` tiles/core, `8` cores; or `3` -> `cols = 1` tile/core, `24` cores; `groups * cols <= 4` FP32 DEST slots).
  - Every core iterates over all `count` selected experts (`s = 0 .. count-1`), reading `h_compact[s]` and streaming its `cols` columns of `w2_bank[e_s]` (`32 × cols` BFP8_B tiles).
  - Accumulates across all `count` experts directly in FP32 DEST (`finalize = (s + 1 == count)`), then packs `cols * groups` BF16 tiles once to pre-allocated output tensor `out [1, 1, rows, 768]` (L1 TILE).
  - **Exactness:** Every row accumulates in identical ascending union order; unselected experts contribute exact `0.0` (since `w_r == 0.0` in Stage 1).

- **SPMD on 4 chips (`TP=4`):**
  - `NemoChonkTopKRouting` runs identically on all 4 chips (replicated FP32 router logits/biases) -> identical `selection` and `weights` on all 4 chips.
  - `NemoChonkBatchedExperts` runs via `ttnn.ProgramDescriptor` in SPMD mode on each chip's local TP=4 `w1_bank` / `w2_bank` shard -> produces partial `[1, 1, rows, 768]` on each chip -> followed by stock `all_reduce_tp` + `routed_expert_norm` + `routed_expert_up_proj` + `+ shared_out`.

---

## 3. Safety, Lifecycle, and Staged Verification Protocol

### P150 Hazards Explicitly Addressed
1. **No allocations under trace:** All K1 intermediate & output tensors (`selection`, `routing_weights`, `h_compact`, `out`) are pre-allocated once before trace capture. Verified by `TraceAllocationAuditor` (`max_dram_delta == 0`).
2. **Rectangular / row-contiguous core ranges:** `_row_ranges(...)` merges contiguous cores per row; no invalid non-rectangular `CoreRange`s.
3. **`ProgramDescriptor` lifetime hazard:** Program descriptors are built fresh and cached per address signature (never mutated in-place). If ever edited, Python list/loop references are `del`eted before `generic_op`.
4. **DeviceSession + internal deadline:** Every stage script uses `nemochonk_tt.lifecycle.DeviceSession`, internal `deadline_s`, and `SIGTERM`-only outer watchdog. Never `SIGKILL`.

### Staged Bring-Up Order (No Shortcuts; Dispatch Ping After Every Stage)
- **K1.1 (Single chip `open_device(0)`, tiny dims, `deadline_s=30`):**
  - `E=16, top_k=2, latent=256 (8 tiles = 1/bank), intermediate=256 (8 tiles = 1/bank)`, `rows=1` and `rows=2`.
  - Compare `NemoChonkTopKRouting` against `sigmoid_bias_topk` (exact IDs + weights, including explicit tie-breaking test).
  - Compare `NemoChonkBatchedExperts` against PyTorch FP32 reference (`PCC`, `max_abs`, `mean_abs`).
  - Post-run 4-chip dispatch ping.
- **K1.2 (Single chip `open_device(0)`, real dims, `deadline_s=60`):**
  - `E=512, top_k=10, latent=768, intermediate=1024`, real `layers.5` chip-0 MXFP4->BFP8_B weights, `rows=1` (and `rows=2, 4` for MTP planning).
  - Compare against stock `ShortcutMoETT` chip-0 routed path & PyTorch FP32 reference; benchmark `up_splits in (2, 3)` and `down_splits in (1, 3)` (`µs/layer`, achieved GB/s).
  - Post-run 4-chip dispatch ping.
- **K1.3 (4 chips `1×4` mesh, 1 full MoE layer `layers.5`, `deadline_s=90`):**
  - Full TP=4 `ShortcutMoEK1` (`NemoChonkTopKRouting` + `NemoChonkBatchedExperts` + `all_reduce_tp` + `routed_norm` + `up_proj` + `shared_expert`) vs stock `ShortcutMoETT` and CPU ref.
  - Zero-trace `TraceAllocationAuditor` check (`max_dram_delta == 0`), traced execution check, and post-run dispatch ping.
- **K1.4 (Full 95B 72-sublayer model, single mega-trace, `deadline_s=600`):**
  - Build bank-shuffled BFP8_B cache under `/home/ttuser/work/scratch/nemochonk_k1_cache/`.
  - Replace all 28 MoE layers with K1 -> collapse all 29 trace segments into **ONE single mega-trace** (zero host round trips, zero `allocator.cpp:110` warnings).
  - Also restore traced full-stack PCC (`>= 0.9990`) by fixing the `0.996` gap from `step1_2_audited_fp32dsa`.
  - Gate on widened set (`4 prompts × 128 teacher-forced tokens`, per-layer routing over all positions, floor `PCC >= 0.9990`, routing `>= 279/280`-equivalent, 4 model-card prompts to EOS) and report speed + accuracy in one table.
