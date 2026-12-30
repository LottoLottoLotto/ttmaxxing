// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Shared L1 memory map and host<->device descriptors for Qwen4-35B-A3B 1-chip bare-metal engine.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define Q4_RISC_NCRISC 1u
#define Q4_RISC_TRISC0 2u
#define Q4_RISC_TRISC1 3u
#define Q4_RISC_TRISC2 4u

// Model geometry constants (must match q4_spec.h)
#define Q4_NUM_LAYERS       40u
#define Q4_NUM_GDN_LAYERS   30u
#define Q4_NUM_FA_LAYERS    10u
#define Q4_DIM              2048u
#define Q4_DIM_STRIPS       128u
#define Q4_DIM_SPB          16u
#define Q4_HC_STREAMS       4u
#define Q4_HC_DIM           8192u
#define Q4_HC_STRIPS        512u
#define Q4_HC_SPB           64u
#define Q4_HC_LOWRANK       256u
#define Q4_HC_LOW_STRIPS    16u
#define Q4_HC_LOW_SPB       2u

#define Q4_GDN_K_HEADS      16u
#define Q4_GDN_V_HEADS      32u
#define Q4_GDN_HDIM         128u
#define Q4_GDN_CONV_K       4u
#define Q4_GDN_QKV_DIM      8192u
#define Q4_GDN_Z_DIM        4096u
#define Q4_GDN_QKVZ_DIM     12288u
#define Q4_GDN_QKVZ_SPB     96u
#define Q4_GDN_OUT_DIM      4096u

#define Q4_FA_Q_HEADS       16u
#define Q4_FA_KV_HEADS      2u
#define Q4_FA_GQA_GROUP     8u
#define Q4_FA_HDIM          256u
#define Q4_FA_ROPE_DIM      64u
#define Q4_FA_Q_DIM         4096u
#define Q4_FA_KV_DIM        512u
#define Q4_FA_IDX_DIM       640u
#define Q4_FA_MERGED_DIM    9856u   // q(4096) + gate(4096) + k(512) + v(512) + idx_qk(640)
#define Q4_FA_MERGED_SPB    77u     // 616 / 8

#define Q4_NUM_EXPERTS      256u
#define Q4_TOP_K            8u
#define Q4_MOE_INTER        512u
#define Q4_MOE_GU_SPB       8u      // 64 strips / 8 banks (4 gate+up pairs/bank)
#define Q4_MOE_DN_SPB       16u     // 128 strips / 8 banks
#define Q4_ROUTER_SPB       2u      // 16 strips / 8 banks

#define Q4_VOCAB_SIZE       248320u
#define Q4_VOCAB_SPB        1940u   // 15520 / 8

#define Q4_KV_BLOCK_SIZE    64u
// Exact BF16 Paged KV Cache (64 tokens/block, 2 KV heads, head_dim=256):
//   K = 64 * 256 * 2 B = 32,768 B/head, V = 32,768 B/head -> 131,072 B (128 KiB)/layer -> 1.25 MiB/block (10 FA layers)
//   2,048 blocks (131K tokens) = 2.50 GiB total (320 MiB/bank) — zero KV quantization loss & 512 B single-write!
// Full-attention paged KV cache block layout (BFP8 strip-major, 64B-aligned!):
// Per head (64 tokens, 256 dim):
//   K: 4 strips (ks=0..3) x 4,352 B = 17,408 B (per strip: 256 B exp [16 ds][16 kr] + 4,096 B dat [16 ds][16 kr][16 B])
//   V: 16 strips (ds=0..15) x 1,088 B = 17,408 B (per strip: 64 B exp [64 tok] + 1,024 B dat [64 tok][16 B])
#define Q4_KV_HEAD_BYTES    17408u
#define Q4_KV_LAYER_BYTES   69632u  // 2 heads * (K+V) = 68 KiB/layer (1.88x smaller than BF16!)

// Per-slot GDN FP32 state sizes (bank-striped: 4 V-heads/bank, 1024 conv channels/bank!)
#define Q4_GDN_HEAD_STATE_BYTES (128u * 128u * 4u)  // 65,536 B (64 KiB) FP32 per head
#define Q4_GDN_LAYER_STATE_BANK (4u * Q4_GDN_HEAD_STATE_BYTES) // 256 KiB/bank/layer (4 heads/bank)
#define Q4_GDN_CONV_HIST        3u
#define Q4_GDN_LAYER_CONV_BANK  (Q4_GDN_CONV_HIST * 1024u * 4u) // 12 KiB/bank/layer
#define Q4_PLE_CONV_HIST        9u
#define Q4_PLE_CONV_BANK        (Q4_PLE_CONV_HIST * 1024u * 4u) // 36 KiB/bank

#define Q4_MAX_M            8u
#define Q4_MAX_M32          32u
#define Q4_MAX_CORES        128u
#define Q4_TOP_LOGITS       256u
#define Q4_TOP_SAMPLE_K     64u

// Weight formats (identical to GL_WFMT_* so worker_q4_dec matches hardware encoding)
#define Q4_WFMT_BFP8        0u
#define Q4_WFMT_BFP4        1u
#define Q4_WFMT_BF16_T      2u
#define Q4_WFMT_BF16_NT     3u
#define Q4_WFMT_BFP4_NT     4u
#define Q4_WFMT_BFP8_NT     5u

// Host -> BRISC Core 0 commands
#define Q4_CMD_STOP              0xFFFFFFFFu
#define Q4_CMD_PING              1u
#define Q4_CMD_DECODE_STEP       2u      // M=1..8 decode (plain or speculative verify: flags&16)
#define Q4_CMD_RESET_SLOT        3u      // Zero GDN recurrent + conv + PLE conv state for one slot
#define Q4_CMD_PREFILL           4u      // Multi-token prefill (chunked)
#define Q4_CMD_COMMIT_VERIFY     5u      // Commit rollback snapshot acc_idx -> slot_id[0]
#define Q4_CMD_DFLASH_APPEND_CTX 6u      // Project 5 target taps -> DFlash2 sliding KV ring
#define Q4_CMD_DFLASH_STEP       7u      // 5-layer DFlash2 + shared lm_head top-16
#define Q4_CMD_DECODE_STEP_B32   8u      // M=1..32 MVMUL_MT batched decode (L1-resident X_HC)

// DFlash-2 drafter geometry (RadixArk/Qwen4-35B-A3B-Dflash2: 5L, D=2048, I=6144, 16Q/2KV, hd=128, W=2048)
#define Q4_DF_LAYERS          5u
#define Q4_DF_Q_HEADS         16u
#define Q4_DF_KV_HEADS        2u
#define Q4_DF_HDIM            128u
#define Q4_DF_INTER           6144u
#define Q4_DF_INTER_STRIPS    384u
#define Q4_DF_INTER_SPB       48u
#define Q4_DF_CONV_SPB        4u
#define Q4_DF_QKV_SPB         20u
#define Q4_DF_RING_SIZE       2048u
#define Q4_DF_LAYER_KV_BYTES  (Q4_DF_RING_SIZE * Q4_DF_HDIM * 2u * 2u) // 1 MiB/layer/head (512K K + 512K V)
#define Q4_DF_TOP_K           16u

// Worker mailbox commands (BRISC -> NCRISC/TRISC0..2)
#define Q4_WCMD_STOP        0xFFFFFFFFu
#define Q4_WCMD_MVMUL       1u
#define Q4_WCMD_VEC         2u
#define Q4_WCMD_MVMUL_MT    3u
#define Q4_WCMD_GDN_SFPU    4u
#define Q4_WCMD_HC_MIX      5u
#define Q4_WCMD_PF_HELPER   6u

// Hardware semaphores
#define Q4_SEM_EMPTY        (1u << 1)
#define Q4_SEM_FILLED       (1u << 2)
#define Q4_SEM_PACKED       (1u << 3)
#define Q4_SEM_BLK_FREE     (1u << 4)

// ---- L1 Memory Map (1,536 KiB = 0x180000; ARC [0x10..0x20), nc_tramp [0x17F000..0x180000)) ----
#define Q4_CFG_ADDR         0x024000u //  2 KiB: Q4DecCfg
#define Q4_CMD_ADDR         0x024800u //  6 KiB: Q4DecCmd
#define Q4_LAYERS_ADDR      0x026000u //  8 KiB: Q4LayerDesc[40] (40 x 192 B = 7,680 B)
#define Q4_SYNC_ARR_ADDR    0x028000u //  2 KiB: 128 x 16 B arrival flags on Core 0
#define Q4_SYNC_GO_ADDR     0x028800u //  1 KiB: sync release + broadcast top-8 experts/weights/scalars
#define Q4_MB_ADDR          0x028C00u //  1 KiB: Q4Mailbox (BRISC <-> 4 workers)
#define Q4_X_HC_SHARD_ADDR  0x029000u // 16 KiB: per-core FP32 X_HC shard (max 4 KiB used)
#define Q4_DFLASH_DESC_ADDR 0x02D000u //  4 KiB: Q4DflashDesc (5 drafter layers + fc + kv ring base)
#define Q4_REDUCE_BUF_ADDR  0x02E000u // 16 KiB: Core 0 reduction staging (128 x 64 B = 8 KiB + scratch)
#define Q4_AUX_L1_ADDR      0x032000u // 24 KiB: norm_w, router logits, GDN head vectors, Q/K/V staging

#define Q4_X_ACT_ADDR       0x038000u // 320 KiB (0x038000..0x088000): X_ACT tiled BF16 (max 8x8192x2 = 128 KiB)
#define Q4_W_RING_ADDR      0x088000u // 672 KiB (0x088000..0x130000): weight streaming ring + GDN S[128][128] FP32
#define Q4_W_RING_BYTES     0x0A8000u // 672 KiB

#define Q4_LOCAL_OUT_ADDR   0x130000u // 112 KiB (0x130000..0x14C000): TRISC2 FP32 packed outputs
#define Q4_KV_SCRATCH_ADDR  0x14C000u //  48 KiB (0x14C000..0x158000): K/V block staging (17.4K + 17.4K = 34.8K!)

#define Q4_NCRISC_ADDR      0x158000u //  32 KiB
#define Q4_TRISC0_ADDR      0x160000u //  40 KiB
#define Q4_TRISC1_ADDR      0x16A000u //  44 KiB
#define Q4_TRISC2_ADDR      0x175000u //  36 KiB

// DRAM scratch layout (relative to cfg.scratch_dram_addr on all 8 banks; 64 MiB reserved per bank)
#define Q4_DSCR_X_IN        0x000000u // 256 KiB: [8, 2048] FP32 embed_tokens input (ch 0)
#define Q4_DSCR_PLE_IN      0x040000u // 256 KiB: [8, 2048] FP32 PLE host embedding input (ch 0)
#define Q4_DSCR_MIX_BUF     0x080000u // 512 KiB: [8, 12288] FP32 intermediate staging (ch 0)
#define Q4_DSCR_FA_PART     0x100000u // 4 MiB  : 120-core FA partial (m, l, o[256]) FP32 (ch 0)
#define Q4_DSCR_PAGE_TABLE  0x500000u // 64 KiB : uint16_t page_table[8][2048] (ch 0)
#define Q4_DSCR_LOGITS      0x520000u // 8 MiB  : [8, 248320] FP32 full logits (ch 0, optional debug/KL!)
#define Q4_DSCR_LAYER_NORM  0xD20000u // 16 KiB : per-layer last-token X_HC L2 norm debug (40 floats, ch 0)
#define Q4_DSCR_B32_DESC    0xD24000u // 48 KiB : Q4B32Desc for M=1..32 batched decode (ch 0)
#define Q4_DSCR_EXPERT_H    0xD30000u // 256 KiB: [8 rows][9 experts][512] FP32/BF16 expert hidden staging (ch 0)
#define Q4_DSCR_TAPS        0xD70000u // 512 KiB: DFlash-2 5 target taps [5][8][2048] FP32 (ch 0)
#define Q4_DSCR_TAP_STRIDE  0x010000u //  64 KiB per tap (8 * 2048 * 4 B)
#define Q4_DSCR_TOP_OUT     0xDF0000u // 128 KiB: 120 cores * 7 draft rows * 16 Q4Top16Entry (107,520 B)

// Prefill DRAM scratch layout (relative to cfg.scratch_dram_addr; 72 MiB reserved per bank, disjoint from decode!)
#define Q4_PF_MAX_N         2048u     // max tokens per Q4_CMD_PREFILL chunk (32 x 64-token sub-chunks)
#define Q4_PF_SUB_N         64u       // sub-chunk width for MVMUL_MT (rg <= 8 = full 64-row FPU!)
#define Q4_PF_XHC_BASE      0x01000000u // 8 MiB/bank (bank-sharded): [32 sc][16 local_ds][4 st][64][16] FP32
#define Q4_PF_MIXED_BASE    0x01800000u // 2 MiB/bank (bank-sharded): [2048 tok][16 local_ds][16] BF16 (1 MiB used)
#define Q4_PF_INJ_BASE      0x01A00000u // 32 KiB/bank (replicated):  [2048 tok][4 st] FP32
#define Q4_PF_ROUTE_BASE    0x01A10000u // 128 KiB (ch 0):            [2048 tok] Q4PfRoute (64 B/tok)
#define Q4_PF_XIN_BASE      0x01B00000u // 16 MiB (ch 0):             [2048 tok][2048] FP32 embed_tokens
#define Q4_PF_PLE_BASE      0x02B00000u // 16 MiB (ch 0):             [2048 tok][2048] FP32 PLE input
#define Q4_PF_ROPE_BASE     0x03B00000u // 512 KiB (ch 0):            [2048 tok][2][32] FP32 cos/sin
#define Q4_DSCR_B32_TAPS    0x03C00000u // 1.25 MiB (ch 0):           DFlash-2 batched taps [5][32][2048] FP32
#define Q4_DSCR_B32_TAP_STRIDE 0x00040000u // 256 KiB per tap (32 * 2048 * 4 B)
#define Q4_PF_TAPS_BASE     0x03E00000u // 5.00 MiB (ch 0):           DFlash-2 prefill taps [5][128][2048] FP32
#define Q4_PF_TAP_STRIDE    0x00100000u // 1 MiB per tap (128 * 2048 * 4 B)

#ifdef __cplusplus
extern "C" {
#endif

// Per-layer weight & metadata DRAM offsets (192 B per layer x 40 = 7,680 B < 8 KiB)
struct Q4LayerDesc {
    uint32_t is_full_attn;       // 0 = GDN, 1 = Full Attention
    uint32_t sub_idx;            // 0..29 for GDN, 0..9 for FA
    uint32_t kv_layer_stride;    // sub_idx * Q4_KV_LAYER_BYTES (FA only)
    uint32_t pad0;

    // Attention Hyper-Connection
    uint32_t ahc_norm_dram;      // [8192] F32 (ch 0, 1+w pre-added)
    uint32_t ahc_w_down_dram;    // bank-major BFP8 [256, 8192] (2 spb)
    uint32_t ahc_w_up_dram;      // bank-major BFP8 [8192, 256] (64 spb)
    uint32_t ahc_w_inj_dram;     // [4, 8192] F32 (ch 0, /4 pre-applied)

    // MLP Hyper-Connection
    uint32_t mhc_norm_dram;      // [8192] F32 (ch 0)
    uint32_t mhc_w_down_dram;    // bank-major BFP8 [256, 8192] (2 spb)
    uint32_t mhc_w_up_dram;      // bank-major BFP8 [8192, 256] (64 spb)
    uint32_t mhc_w_inj_dram;     // [4, 8192] F32 (ch 0)

    // Mixer (GDN or Full Attention)
    uint32_t mix_proj_dram;      // GDN: qkvz [12288,2048] (96 spb) | FA: qkvg_idx [9856,2048] (77 spb)
    uint32_t mix_out_dram;       // GDN out / FA o [2048, 4096] (16 spb)
    uint32_t mix_aux0_dram;      // GDN: ab BF16 [64,2048] (ch 0) | FA: q_norm [256] F32 (ch 0)
    uint32_t mix_aux1_dram;      // GDN: conv1d [8192,4] F32 (ch 0) | FA: k_norm [256] F32 (ch 0)
    uint32_t mix_aux2_dram;      // GDN: neg_exp_a [32] F32 (ch 0) | FA: idx_q_norm [128] F32 (ch 0)
    uint32_t mix_aux3_dram;      // GDN: dt_bias [32] F32 (ch 0) | FA: idx_k_norm [128] F32 (ch 0)
    uint32_t mix_aux4_dram;      // GDN: norm [128] F32 (ch 0) | FA: 0
    uint32_t pad1;

    // MoE
    uint32_t moe_router_dram;    // bank-major BF16 [256, 2048] (2 spb)
    uint32_t moe_shared_gu_dram; // bank-major BFP8 [1024, 2048] (8 spb, interleaved g/u)
    uint32_t moe_shared_dn_dram; // bank-major BFP8 [2048, 512] (16 spb)
    uint32_t moe_shared_gate_dram; // [2048] F32 (ch 0)
    uint32_t moe_exp_gu_dram;    // bank-major BFP4_NT [256][8 strips][18432 B]
    uint32_t moe_exp_dn_dram;    // bank-major BFP4_NT [256][16 strips][4608 B]
    uint32_t moe_exp_gu_stride;  // 8 * 18432 = 147,456 B per expert per bank
    uint32_t moe_exp_dn_stride;  // 16 * 4608 = 73,728 B per expert per bank

    // PLE (Layer 1 only; 0 for all other layers)
    uint32_t ple_key_dram;       // bank-major BFP8 [8192, 2048] (64 spb)
    uint32_t ple_val_dram;       // bank-major BFP8 [2048, 2048] (16 spb)
    uint32_t ple_norm_key_dram;  // [8192] F32 (ch 0)
    uint32_t ple_norm_qry_dram;  // [8192] F32 (ch 0)
    uint32_t ple_norm_conv_dram; // [8192] F32 (ch 0)
    uint32_t ple_conv1d_dram;    // [8192, 4] F32 (ch 0)
    // 8-bank local split-K copies of HC w_down & w_inj for zero-mcast paired prefill!
    uint32_t ahc_w_down_k_dram;  // bank b: [16 out_strips][64 local K-tiles] BFP8 (278,528 B/bank)
    uint32_t ahc_w_inj_k_dram;   // bank b: [1 strip (4 streams)][64 local K-tiles] BF16_T (32,768 B/bank)
    uint32_t mhc_w_down_k_dram;  // bank b: [16 out_strips][64 local K-tiles] BFP8/BFP4
    uint32_t mhc_w_inj_k_dram;   // bank b: [1 strip (4 streams)][64 local K-tiles] BF16_T (32,768 B/bank)
    uint32_t mix_proj_fmt;       // Q4_WFMT_BFP8 or Q4_WFMT_BFP4
    uint32_t mix_out_fmt;        // Q4_WFMT_BFP8 or Q4_WFMT_BFP4
    uint32_t hc_fmt;             // Q4_WFMT_BFP8 or Q4_WFMT_BFP4 (attn_hc & mlp_hc w_down/w_down_k/w_up)
    uint32_t shared_fmt;         // Q4_WFMT_BFP8 or Q4_WFMT_BFP4 (moe.shared_gu & moe.shared_dn)
    uint32_t pad2[6];
};
static_assert(sizeof(Q4LayerDesc) == 192u, "Q4LayerDesc size");

struct Q4DecCfg {
    uint32_t core_rank;          // 0..num_cores-1 (per-core!)
    uint32_t num_cores;
    uint32_t is_silicon;
    uint32_t my_noc0;
    uint32_t my_noc1;
    uint32_t core0_noc0;
    uint32_t dram_bank;          // 0..7
    uint32_t bank_sub;           // 0..bank_workers-1
    uint32_t bank_workers;       // cores assigned to dram_bank
    uint32_t dram_noc0;          // dram_ch_noc0[dram_bank]
    uint32_t dram_noc1;          // dram_ch_noc1[dram_bank]
    uint32_t num_layers;
    uint32_t num_gdn_layers;
    uint32_t num_fa_layers;

    uint32_t lmhead_fmt;         // Q4_WFMT_BFP8 or Q4_WFMT_BFP4
    uint32_t lmhead_sb;          // 2048*17 or 2048*9
    uint32_t lmhead_dram;        // bank-major [248320, 2048] (1940 spb)
    uint32_t lmhead_bfp4_dram;   // optional BFP4 copy of lm_head for 100%-lossless 2-stage screening (0=off)

    // Final Hyper-Connection mixer (use_combine=false)
    uint32_t fhc_norm_dram;
    uint32_t fhc_w_down_dram;
    uint32_t fhc_w_up_dram;
    uint32_t pad1;

    // DRAM region bases (per bank)
    uint32_t kv_dram_base;
    uint32_t kv_block_stride;    // Q4_NUM_FA_LAYERS * Q4_KV_LAYER_BYTES = 696,320 B (aligned 64B)
    uint32_t max_kv_blocks;
    uint32_t gdn_state_base;     // [max_slots][30 GDN layers][4 heads/bank][128*128 FP32]
    uint32_t gdn_slot_stride;    // 30 * 256 KiB = 7.5 MiB/bank per slot
    uint32_t gdn_conv_base;      // [max_slots][30 GDN layers][3][1024 FP32]
    uint32_t gdn_conv_slot_stride; // 30 * 12 KiB = 360 KiB/bank per slot
    uint32_t ple_conv_base;      // [max_slots][9][1024 FP32] (36 KiB/bank per slot)
    uint32_t gdn_rb_state_base;  // [8][30 GDN layers][256 KiB] rollback snapshots (60 MiB/bank)
    uint32_t gdn_rb_conv_base;   // [8][30 GDN layers][12 KiB] rollback snapshots (2.8 MiB/bank)
    uint32_t ple_rb_conv_base;   // [8][36 KiB] rollback snapshots (288 KiB/bank)
    uint32_t max_slots;
    uint32_t scratch_dram_addr;

    uint32_t num_rects;
    uint32_t rects[8][4];        // disjoint column-run rectangles [x0, y0, x1, y1]
    uint32_t dram_ch_noc0[8];
    uint32_t dram_ch_noc1[8];
    uint32_t all_coords[Q4_MAX_CORES];
};
static_assert(sizeof(Q4DecCfg) <= 2048u, "Q4DecCfg fits in 2 KiB");

struct Q4DecCmd {
    volatile uint32_t cmd;
    volatile uint32_t go;
    volatile uint32_t done;
    uint32_t num_rows;           // M (1..8)
    uint32_t slot_id[Q4_MAX_M];
    uint32_t pos[Q4_MAX_M];      // logical token position (0, 1, 2, ...)
    uint32_t seq_len[Q4_MAX_M];  // pos + 1
    uint32_t flags;              // bit0: full logits, bit1: skip LM head / DF lmh, bit2: layer norms, bit3: capture taps, bit4: causal single-seq verify
    uint32_t reset_slot_id;      // for Q4_CMD_RESET_SLOT (slot) or Q4_CMD_COMMIT_VERIFY (acc_idx 0..7)
    uint32_t pt_stride_u16;      // 2048

    // Precomputed RoPE cos/sin for each row (32 pairs for target FA, 64 pairs for DFlash-2!)
    float rope_cos[Q4_MAX_M][64];
    float rope_sin[Q4_MAX_M][64];

    // Outputs written by Core 0 before done = go
    uint32_t argmax_id[Q4_MAX_M];
    float argmax_val[Q4_MAX_M];
    uint32_t dev_cycles;
    uint32_t stage_cycles[8];    // [0]=hc, [1]=ple, [2]=gdn, [3]=fa, [4]=moe_route+gu, [5]=moe_dn, [6]=lmh, [7]=misc
    uint32_t sub_cycles[16];     // fine-grained sub-stage cycles (Core 0)
};
static_assert(sizeof(Q4DecCmd) <= 6144u, "Q4DecCmd fits in 6 KiB");

struct Q4Mailbox {
    volatile uint32_t heartbeat[5];
    volatile uint32_t go;
    volatile uint32_t done[5];
    uint32_t cmd;
    uint32_t num_strips;
    uint32_t k_tiles;
    uint32_t wfmt;
    uint32_t num_rows;
    uint32_t w_ring_slots;
    uint32_t w_ring_stride;
    uint32_t out_base_l1;
    uint32_t out_stride;
    uint32_t x_act_addr;
    uint32_t w_base_l1;
    uint32_t num_sub;
    uint32_t x_sub_stride;
    uint32_t vec_mode;
    uint32_t vec_src0;
    uint32_t vec_src1;
    uint32_t vec_out;
    uint32_t vec_stride0;
    uint32_t vec_stride1;
    uint32_t pack_l1_acc;
    volatile uint32_t sem_init_done;
    volatile uint32_t w_ready;
    volatile uint32_t w_free;
    volatile uint32_t out_ready;
};
static_assert(sizeof(Q4Mailbox) <= 1024u, "Q4Mailbox fits in 1 KiB");

struct alignas(16) Q4DflashLayerDesc {
    uint32_t qkv_dram;           // bank-major BFP8 [2560, 2048] (20 spb: Q=0..15, K=16..17, V=18..19)
    uint32_t o_proj_dram;        // bank-major BFP8 [2048, 2048] (16 spb)
    uint32_t mlp_gu_dram;        // bank-major BFP8 [12288, 2048] (96 spb, interleaved gate/up)
    uint32_t mlp_down_dram;      // bank-major BFP8 [2048, 6144] (16 spb)
    uint32_t attn_conv_proj_dram;// bank-major BFP8 [512, 2048] (4 spb)
    uint32_t mlp_conv_proj_dram; // bank-major BFP8 [512, 2048] (4 spb)
    uint32_t attn_conv_base_dram;// ch 0 F32 [2][2][2048] (32 KiB)
    uint32_t mlp_conv_base_dram; // ch 0 F32 [2][2][2048] (32 KiB)
    uint32_t norm_in_dram;       // ch 0 F32 [2048]
    uint32_t norm_post_attn_dram;// ch 0 F32 [2048]
    uint32_t q_norm_dram;        // ch 0 F32 [128]
    uint32_t k_norm_dram;        // ch 0 F32 [128]
};
static_assert(sizeof(Q4DflashLayerDesc) == 48u, "Q4DflashLayerDesc size");

struct alignas(64) Q4DflashDesc {
    uint32_t enabled;
    uint32_t num_layers;         // 5
    uint32_t kv_ring_base;       // per-bank offset on banks 0..1 (5 MiB/bank)
    uint32_t hidden_norm_dram;   // ch 0 F32 [2048]
    uint32_t norm_dram;          // ch 0 F32 [2048]
    uint32_t fc_dram[5];         // bank-major BFP8 [2048, 2048] (16 spb each)
    uint32_t kv_ring_slot_stride;// per-slot stride on banks 0..1 (5 MiB)
    uint32_t max_df_slots;       // number of DFlash KV ring slots allocated
    uint32_t lmhead_bfp4_dram;   // optional lossless BFP4 copy of lm_head for DFlash-2 drafting only (0 = use target lmhead)
    uint32_t pad_df0;
    Q4DflashLayerDesc layers[Q4_DF_LAYERS];
};
static_assert(sizeof(Q4DflashDesc) <= 4096u, "Q4DflashDesc fits in 4 KiB");

struct alignas(8) Q4Top16Entry {
    uint32_t id;
    float val;
};

struct alignas(64) Q4B32Desc {
    uint32_t slot_id[Q4_MAX_M32];      // 128 B
    uint32_t pos[Q4_MAX_M32];          // 128 B
    uint32_t seq_len[Q4_MAX_M32];      // 128 B
    uint32_t pad0[32];                 // 128 B
    float rope_cos[Q4_MAX_M32][32];    // 4,096 B
    float rope_sin[Q4_MAX_M32][32];    // 4,096 B
    uint32_t argmax_id[Q4_MAX_M32];    // 128 B
    float argmax_val[Q4_MAX_M32];      // 128 B
};
static_assert(sizeof(Q4B32Desc) <= 16384u, "Q4B32Desc fits in 16 KiB");

#ifdef __cplusplus
}
#endif
