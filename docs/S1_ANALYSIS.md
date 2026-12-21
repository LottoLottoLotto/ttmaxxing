# S1 Analysis: Launch-by-Launch Micro-Profile & Multi-Chip Layout Re-Evaluation

Source data: [s1_microprofile.json](file:///home/ttuser/work/nemochonk/raw/s1_microprofile.json) (100% traced on 4× Blackhole P300c, `ALLOC_WARN=0`).

## 1. Launch-by-Launch Breakdown (`M=1` Decode)

### GDP Layer (32 layers/step; traced layer total = `263.42 us` -> `8.43 ms`)
| # | Launch | Shape / Dtype | Bytes/Chip | Traced `us` | Achieved GB/s | Notes |
|---:|---|---|---:|---:|---:|---|
| 1 | `wqkvgdb` | `[1,3072]×[3072,4672]` BF16 | `28.70 MB` | `89.40` | `321.1 GB/s` | Near DRAM peak (~350 GB/s) |
| 2 | `d3_conv_l2` | 6-core Conv1d+SiLU+SFPU L2 | L1 | `54.86` | — | **Target: fuse into #3** |
| 3 | `d3_fused_rec` | 6-core 3-HH Rec+Gate+RMSNorm | L1 | `68.34` | — | **Target: fuse with #2 + in-reg M=4** |
| 4 | `wo` | `[1,384]×[384,3072]` BF16 | `2.36 MB` | `19.06` | `123.8 GB/s` | Launch-floor bound |
| 5 | `all_reduce_tp` | `[1,3072]` FP32, 1-link Ring | `12 KB` | `56.44` | — | 4-chip ring latency floor |
| | **Isolated sum / Traced layer** | 5 launches | `31.06 MB` | `288.1 / 263.4` | — | `24.7 us` L1 pipeline overlap |

### Shortcut MoE Layer (28 layers/step; traced layer total = `277.93 us` -> `7.79 ms`)
| # | Launch | Shape / Dtype | Bytes/Chip | Traced `us` | Achieved GB/s | Notes |
|---:|---|---|---:|---:|---:|---|
| 1 | `sh_w1` | `[1,3072]×[3072,1024]` BF16 | `6.29 MB` | `34.99` | `179.8 GB/s` | |
| 2 | `cr2_1024` | 32-core SFPU clamped_relu2 | L1 | `13.86` | — | |
| 3 | `sh_w2` | `[1,1024]×[1024,3072]` BF16 | `6.29 MB` | `30.33` | `207.4 GB/s` | |
| 4 | `gate_w` | `[1,3072]×[3072,512]` BF16 | `3.15 MB` | `30.32` | `103.8 GB/s` | **Target: fuse with #8 (`w_gate_down`)** |
| 5 | `sigmoid` | `[1,512]` FP32 | L1 | `10.89` | — | **Target: fuse #5+#6** |
| 6 | `add_bias` | `[1,512]` FP32 | L1 | `10.10` | — | **Target: fuse #5+#6** |
| 7 | `k1_router` | 1-core BRISC top-10 | L1 | `17.51` | — | |
| 8 | `down_proj` | `[1,3072]×[3072,768]` BF16 | `4.72 MB` | `31.78` | `148.5 GB/s` | **Target: fuse with #4 (`w_gate_down`)** |
| 9 | `k1_experts` | 10× `(768×1024+1024×768)` BFP8 | `16.78 MB` | `53.41` | **`314.1 GB/s`** | Already at 90% of DRAM peak |
| 10 | `all_reduce_768` | `[1,768]` BF16, 1-link Ring | `1.5 KB` | `42.96` | — | Required before nonlinear `routed_norm` |
| 11 | `typecast_768` | BF16 -> FP32 | L1 | `7.29` | — | **Target: native BF16 in `rnorm_k`** |
| 12 | `rnorm_768` | 24-core exact RMSNorm | L1 | `15.29` | — | |
| 13 | `up_proj_q4` | `[1,768]×[768,3072]` BF16 | `4.72 MB` | `25.69` | `183.7 GB/s` | |
| 14 | `add_3072` | `sh_p + routed_q4` FP32 | L1 | `10.99` | — | |
| 15 | `all_reduce_3072` | `[1,3072]` FP32, 1-link Ring | `12 KB` | `56.44` | — | Combines shared + routed into 1 AR |
| | **Isolated sum / Traced layer** | 15 launches | `41.95 MB` | `391.6 / 277.9` | — | `113.7 us` pipeline overlap |

### `all_reduce` Variants (4-chip 2-link Ring, L1)
- `[1, 3072]` FP32: `num_links=1`: **`56.44 us`**, `num_links=2`: `59.18 us`.
- `[1, 3072]` BF16: `num_links=1`: `50.68 us` (`-5.76 us`).
- `[1, 768]` BF16: `num_links=1`: **`42.96 us`**, `num_links=2`: `50.54 us`.
- Total `all_reduce` per token (100 calls: 32 GDP + 8 DSA + 4 Dense + 28×2 MoE): **`5.27 ms` (`24.2%` of `21.77 ms` pure trace)**.

---

## 2. Multi-Chip Layout Re-Evaluation (Release-Precision BF16 Non-Expert Weights)

Total streamed weights per token across 4 chips at release precision:
- `32 GDP`: `32 × 124.2 MB = 3.98 GB`
- `8 DSA`: `8 × 62.9 MB = 0.50 GB`
- `4 Dense`: `4 × 151.0 MB = 0.60 GB`
- `28 MoE`: `28 × (50.3 MB shared + 12.6 MB gate/down/up + 67.1 MB 10×K1 BFP8) = 3.64 GB`
- `LM head`: `1.61 GB`
- **Total unique weights read per token = `10.33 GB`** (`2.85 GB/chip` under `TP=4` with replicated `wk/wv/gate/down/up`).

| Layout | Active Chips / Banks | Pure DRAM Floor (`350 GB/s/chip`) | Comm Cost (AR / Hops) | Projected Pure `M=1` | Delta vs `TP=4` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`TP=4` (current)** | `4 chips (32 banks)` | **`8.14 ms`** | `5.27 ms` (100 AR) | **`21.77 ms` (measured)** | `0.0 ms` | **OPTIMAL at release BF16** |
| **`PP=4` (10 blk/chip)** | `1 chip (8 banks)` | `29.51 ms` | `0.09 ms` (3 sends) | `~39–42 ms` | `+17–20 ms` | **REJECTED** (4× less DRAM BW) |
| **`TP=2 × PP=2`** | `2 chips (16 banks)` | `15.00 ms` | `~3.0 ms` (intra-board AR) | `~26–27 ms` | `+4.5 ms` | **REJECTED** (2× less DRAM BW) |
| **Mixed: Replicate `Dense` (4L)** | `4 chips` | `+0.45 ms` (`432` vs `177 us`) | `-0.23 ms` (4 AR) | `+0.22 ms` | `+0.22 ms` | **REJECTED** |
| **Mixed: Replicate `DSA` (8L)** | `4 chips` | `+0.63 ms` | `-0.45 ms` (8 AR) | `+0.18 ms` | `+0.18 ms` | **REJECTED** |
| **Mixed: Replicate `MoE shared` (28L)** | `4 chips` | `+2.02 ms` (`158` vs `85 us`) | `-1.58 ms` (28 AR) | `+0.44 ms` | `+0.44 ms` (+1.4 GiB/chip) | **REJECTED at BF16** *(revisit at BFP8 quant: `-1.4 ms` win!)* |

**Conclusion:** At release-precision BF16 non-expert weights, **no layout change beats `TP=4`**. The real release-precision wins are:
1. **Fusing `d3_conv_l2 + d3_fused_rec` into 1 kernel** (cuts 32 launches + L1 round-trip on `M=1`, and keeps `S` in-register across `t=0..M-1` on `M=2/M=4` verify where GDP is currently **66% (`+7.62 ms`)** of the `M=4` verify delta!).
2. **Fusing `gate_w + down_proj` -> `w_gate_down` (`[3072, 1280]`)** (`-28` launches) + **fusing `sigmoid + add_bias`** (`-28` launches) + **native BF16 input in `rnorm_k`** (`-28` launches).
3. **Removing `ttnn.copy(lg_sh, logits_m1)` on greedy `M=1`** + **batched `verify_m4` prompt prefill in `server/app.py`** (for S4).
