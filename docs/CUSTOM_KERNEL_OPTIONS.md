# Custom Kernel Options for NemoChonk-Nano-95B on 2× P300c (For Lotto's Decision)

**Status:** Proposal only. **Zero custom kernels will be built or run without Lotto's explicit approval for a named experiment.** All current results (`10.37 tok/s` plain, `96.5 ms/tok`) are 100% stock `ttnn` ops.

---

## 1. Where the Remaining `96.5 ms/tok` (Synced `104.0 ms`) Goes on This Box

Measured on `2× p300c` (`1×4` Ring, 4 Blackhole chips, `raw/n4a_lever6_moe_mm.json` + `raw/n4a_trace_preflight.json`):

| Component | Measured ms/tok (Stock Ops) | Theoretical Streaming Floor (`350 GB/s`) | Gap (Custom Kernel Opportunity) |
|---|---:|---:|---:|
| **28 MoE dynamic expert steps** (`10/512` BFP8 experts + host router sync) | `46.35 ms` | `~1.3 ms` (`0.46 GiB/chip`) | **`~45 ms`** (28 host syncs + ~900 untraced L1 launches) |
| **32 GDP recurrent layers** (inside 29 traces: conv1d + L2-norm + softplus + 3×Householder + gated norm) | `~22.8 ms` (`711 µs/lyr`) | `~0.6 ms` (`0.21 GiB/chip`) | **`~22 ms`** (~1,600 traced micro-ops, serial L1 traffic) |
| **Rest of 29 static traces** (8 DSA + 4 Dense + 28 MoE shared/pre/post + 72 wide_res + 100 norms + LM head + argmax) | `~32.4 ms` (`lm_head+argmax = 5.4 ms`) | `~1.6 ms` (`0.55 GiB/chip`) | **`~25–28 ms`** (norms + wide_res + argmax on 1 core) |
| **TOTAL (plain M=1)** | **`96.5 ms` (`10.37 tok/s`)** | **`~3.5 ms`** | **Stock-ops ceiling ~70–95 ms; custom kernels target ~12–20 ms (`50–80 tok/s` plain, `100+ tok/s` w/ MTP)** |

---

## 2. Candidate Custom Kernels (Ordered by Expected Gain on This Box)

### Option K1: On-Device Routed-Expert Gather + Fused `w1 -> clamped_relu2 -> w2 -> weighted_sum` (MoE Block)
- **What it replaces:** The entire `dynamic_moe_28` (`46.35 ms`) + 28 host router round-trips, AND unlocks **1 single mega-trace** for all 72 sublayers!
- **Evidence of expected gain on THIS box:**
  - Active expert weights per chip = `28 × 10 × 2 × (768 × 1024 × 1.0625 B) = 0.46 GiB/chip`.
  - At `250–350 GB/s` streamed (measured on Glimmer `11×10` mcast and P150 K1 `350 GB/s`), streaming `0.46 GiB` takes **`~1.5–2.0 ms`** (plus `~2 ms` router/overhead = **`~4 ms` total vs `46.35 ms` today → `-42 ms/tok`!**).
  - Eliminating 28 host syncs also removes the barrier between the 29 traces so all 72 sublayers run in **1 trace**!
- **Starting code:** P150 fork `github.com/LottoLottoLotto/tt-metal` branch `lottolabs/qwen4-35b-a3b-p150` (`GroupedExperts` / streamed MoE expert kernel for Blackhole, replacing SwiGLU with `clamped_relu2`).
- **Hang risk:** **High** (custom NOC DRAM-table gather + multi-core multicast; Hang #4 on Glimmer was a custom `generic_op` matmul).
- **Smallest pre-flight:** **1 chip** (single-device `open_device(0)`), **1 MoE layer**, tiny dims (`num_experts=16, topk=2, latent=64, hidden=128`), `deadline_s=30`, bit-exact vs stock `ShortcutMoETT` before scaling to 4 chips.
- **Honest effort estimate:** 2–4 days (porting + BFP8 tile addressing + 4-chip TP=4 sync + K10/accuracy re-gate).

### Option K2: Fused All-Core `GDP` Recurrent Step Kernel (`conv1d + L2-norm + softplus + 3×Householder FP32 + RMSNormGated`)
- **What it replaces:** ~50 traced stock micro-ops per GDP layer (`32 × 711 µs = 22.8 ms`).
- **Evidence of expected gain on THIS box:**
  - Each chip holds `6` heads (`S [6, 128, 64]` FP32 = `192 KiB`, fits **100% in L1 of 6 cores**, `32 KiB/core`!).
  - Fusing the post-projection recurrence (conv1d + L2-norm + softplus + 3×Householder + gated norm) into 1 kernel on 6 cores cuts `711 µs → ~150 µs/layer` (**`22.8 ms → ~4.8 ms`, saving `-18 ms/tok`!**).
- **Starting code:** P150 fork `lottolabs/qwen4-35b-a3b-p150` GDN recurrent step kernel (FP32 state with single rounding — `P150_OPTIMIZATION_KNOWLEDGE.md` §8.1), extended from 1 Householder update to `num_householder = 3`.
- **Hang risk:** **Medium** (pure 6-core local L1 compute, no cross-chip fabric or dynamic NOC gather; must still enforce strict FP32 accumulation and pass the 8,192-token K10 drift gate).
- **Smallest pre-flight:** **1 chip**, **1 GDP layer**, tiny dims (`H=2, Dk=32, Dv=32`), 16 steps + 4,096-step K10 drift check vs `nemochonk_ref.py`, `deadline_s=30`.
- **Honest effort estimate:** 1.5–2.5 days.

### Option K3: Device-Side Chunked `GDP` Prefill Kernel (WY-Form / Batched Recurrence)
- **What it replaces:** Host CPU `torch.jit.script` GDP recurrence in `nemochonk_tt/prefill.py` (`~14.7 s` at 1K before TorchScript; ~3–5 s after TorchScript) + chip-to-host shard transfers.
- **Evidence of expected gain on THIS box:** Eliminates 32× host↔device transfers of `[C, 4608]` FP32 per chunk (`~280 MiB/chunk` at `C=512`), pushing 1K–8K prefill completely on-device (`> 500 tok/s`).
- **Starting code:** P150 fork `lottolabs/qwen4-35b-a3b-p150` GDN chunked prefill kernel (`B2` in `PREFILL_OPT_REPORT.md:12`), adapted for `num_householder = 3`.
- **Hang risk:** **Medium** (must pass decode-vs-prefill state `S` consistency at 1K & 8K).
- **Smallest pre-flight:** **1 chip**, **1 GDP layer**, `C=32`, tiny dims (`H=2, Dk=32, Dv=32`), comparing final `S` and outputs against `GDPLayerTT.forward_step`, `deadline_s=30`.
- **Honest effort estimate:** 2–3 days.

### Option K4: On-Device Exact Sampler (Multi-Core `argmax` + Gumbel-Max with `min_p = 0.005`)
- **What it replaces:** Single-core `ttnn.argmax + ttnn.max` (`~4.3 ms` of `lm_head`'s `5.42 ms`!) for greedy, AND the `11.9 ms` 1 MB FP32 logits readback + host `min_p` sampling (`109.8 ms` vs `96.5 ms` = `+13.3 ms/tok` penalty for sampled requests!).
- **Evidence of expected gain on THIS box:**
  - Greedy: **`-4 ms/tok`** (`5.4 ms → ~1.4 ms`).
  - Sampled (`T=1.0, top_p=1.0, min_p=0.005`, model card default): **`-13 ms/tok`** (`109.8 → ~96 ms` on stock path; essential once step `< 25 ms`).
- **Starting code:** P150 fork `lottolabs/qwen4-35b-a3b-p150` on-device Gumbel-max sampler (`ref2/ondevice_sampling_PLAN.md`), adding `min_p` threshold filter.
- **Hang risk:** **Low–Medium** (tile-scan over `[1, 1, 1, 65536]` FP32 on each chip + 16-byte readback).
- **Smallest pre-flight:** **1 chip**, tiny vocab (`V=1024`), 10,000-seed CPU distribution-exactness harness vs `sample_min_p`, `deadline_s=30`.
- **Honest effort estimate:** 1.5–2 days.

---

## 3. Recommended Order (If Lotto Approves Custom Kernels)
1. **K1 (MoE Gather + Compute):** Largest single win (**`-42 ms/tok`**, unlocks 1 mega-trace).
2. **K2 (Fused GDP Step):** Second largest (**`-18 ms/tok`**, brings plain decode to **~20–30 ms = `33–50 tok/s`**).
3. **K4 (On-Device `min_p` Sampler):** Closes the `+13 ms` sampled penalty once plain decode is fast.
4. **K3 (Device Chunked GDP Prefill):** Moves prefill 100% on-device.
