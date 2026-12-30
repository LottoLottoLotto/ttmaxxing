// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Shared L1 memory map and host<->device descriptors for Muse-Glimmer-1.5-30B 1-chip bare-metal decode.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define GL_RISC_NCRISC 1u
#define GL_RISC_TRISC0 2u
#define GL_RISC_TRISC1 3u
#define GL_RISC_TRISC2 4u

// Model geometry constants (must match gl_spec.h)
#define GL_NUM_LAYERS 52u
#define GL_DIM 6656u
#define GL_DIM_STRIPS 416u
#define GL_DIM_SPB 52u
#define GL_INTER 19968u
#define GL_INTER_STRIPS 1248u
#define GL_INTER_SPB 156u
#define GL_Q_HEADS 32u
#define GL_KV_HEADS 2u
#define GL_GQA_GROUP 16u
#define GL_HEAD_DIM 128u
#define GL_Q_DIM 4096u
#define GL_Q_STRIPS 256u
#define GL_KV_DIM 256u
#define GL_QKVG_DIM 8704u
#define GL_QKVG_STRIPS 544u
#define GL_QKVG_SPB 68u
#define GL_VOCAB_SIZE 202048u
#define GL_VOCAB_PADDED 202112u
#define GL_VOCAB_SPB 1579u
#define GL_KV_BLOCK_SIZE 64u
#define GL_SWA_WINDOW 2048u
#define GL_MAX_M 8u
#define GL_MAX_M32 64u
#define GL_MAX_CORES 128u
#define GL_TOP_LOGITS 256u
#define GL_TOP_SAMPLE_K 64u

// Formats
#define GL_WFMT_BFP8 0u
#define GL_WFMT_BFP4 1u
#define GL_WFMT_BF16_T 2u   // [N_strip, K] BF16 -> Unpack0 transpose=1 (for Q @ K^T)
#define GL_WFMT_BF16_NT 3u  // [K, N_strip] BF16 -> Unpack0 transpose=0 (for P @ V)
#define GL_WFMT_BFP4_NT 4u  // [K, N_strip] BFP4 -> Unpack0 transpose=0 (lossless GPTQ BFP4 / Global BFP4 V!)
#define GL_WFMT_BFP8_NT 5u  // [K, N_strip] BFP8 -> Unpack0 transpose=0 (SWA BFP8 V!)

// Compressed Paged KV Cache Block Sizes (64 tokens/block, 2 KV heads, head_dim=128):
//   All 52 layers (SWA + Global): BFP8 K (4*2176=8704 B/head) + BFP8_NT V (8*1088=8704 B/head) -> 34,816 B/layer
#define GL_KV_HEAD_BYTES 8704u
#define GL_KV_LAYER_BYTES 34816u
#define GL_KV_SWA_HEAD_BYTES GL_KV_HEAD_BYTES
#define GL_KV_SWA_LAYER_BYTES GL_KV_LAYER_BYTES

// Commands (host -> BRISC Core 0)
#define GL_CMD_STOP 0xFFFFFFFFu
#define GL_CMD_PING 1u
#define GL_CMD_DECODE_STEP 2u
#define GL_CMD_MVMUL_TEST 3u
#define GL_CMD_DFLASH_APPEND_CTX 4u
#define GL_CMD_DFLASH_STEP 5u
#define GL_CMD_PREFILL_64 6u
#define GL_CMD_DECODE_BATCH32 7u
#define GL_CMD_DFLASH_APPEND_CTX_BATCH 8u
#define GL_CMD_DFLASH_STEP_BATCH 9u

#define GL_PF_MAX_C 128u
#define GL_PF_MAX_NB 16u
#define GL_PF_SUPER_C 1024u
#define GL_PF_MAX_H 8u
#define GL_PF_ACT_HALF_STRIDE 0x140000u // 10 chunks x 128 KiB/bank = 1.25 MiB per 128-tok half (8 halves = 10 MiB)

// DFlash2 drafter geometry
#define GL_DFLASH_LAYERS 5u
#define GL_DFLASH_KV_HEADS 8u
#define GL_DFLASH_QKV_SPB 48u       // 6144 / 16 / 8
#define GL_DFLASH_CONV_SPB 13u      // 1664 / 16 / 8
#define GL_DFLASH_RING_SIZE 2048u
#define GL_DFLASH_TOP_K 16u
#define GL_DFLASH_LAYER_KV_BYTES (2u * GL_DFLASH_RING_SIZE * 256u) // 1 MiB per layer per bank (head-striped!)
#define GL_DFLASH_BATCH_SLOTS 16u
#define GL_DFLASH_BATCH_RING_SIZE 512u
#define GL_DFLASH_BATCH_SLOT_KV_BYTES (2u * GL_DFLASH_BATCH_RING_SIZE * 256u) // 256 KiB/slot/layer/bank (K+V)
#define GL_DFLASH_BATCH_LAYER_KV_BYTES (GL_DFLASH_BATCH_SLOTS * GL_DFLASH_BATCH_SLOT_KV_BYTES) // 4 MiB/layer/bank

// Worker mailbox commands (BRISC -> NCRISC/TRISC0..2)
#define GL_WCMD_STOP 0xFFFFFFFFu
#define GL_WCMD_MVMUL 1u
#define GL_WCMD_VEC 2u
#define GL_WCMD_MVMUL_MT 3u
#define GL_WCMD_FA_LOOP 4u

// Vector SFPU sub-ops (GlMailbox::vec_mode)
#define GL_VEC_ADD_F32      0u // out = src0 + src1 (FP32 -> FP32)
#define GL_VEC_SWIGLU_BF16  1u // out = RNE_BF16(silu(src0) * src1)
#define GL_VEC_GATED_O_F32  2u // out = src0 * sigmoid(src1) (FP32 -> FP32)
#define GL_VEC_GATED_O_BF16 3u // out = RNE_BF16(src0 * sigmoid(src1))
#define GL_VEC_SUMSQ_16       4u // out[r][0] = sum_{s,k} src0[s][r][k]^2 (FP32, count<=4, n_rows<=64)
#define GL_VEC_RMS_RESID      5u // out[s] += src0[s] * ir_bcast * w[s] (FP32 -> FP32, count<=4, n_rows<=64)
#define GL_VEC_RMS_BF16       6u // out[s]  = RNE_BF16(src0[s] * ir_bcast * w[s]) (FP32 -> BF16, count<=4, n_rows<=64)
#define GL_VEC_FA_SOFTMAX_BF16 7u // P_bf16[ks]=RNE_BF16(exp(S[ks]*scale - m_bcast)), l_out[r][0]=sum(exp) (count<=4, n_rows<=24)
#define GL_VEC_O_ACCUM_F32          8u // O_acc[ds] = O_acc[ds] * alpha_bcast + O_blk[ds] (FP32 -> FP32, count=8, n_rows<=24)
#define GL_VEC_O_SCALE_F32          9u // O_acc[ds] = O_acc[ds] * scale_bcast (FP32 -> FP32, count=8, n_rows<=24)
#define GL_VEC_FA_SOFTMAX_AUTO_BF16 10u // Fused SFPU row-max + m/l update + alpha_bcast + P_tiled BF16 (count=4, n_rows<=24)
#define GL_VEC_QKNORM_ROPE_BF16     11u // Fused SFPU QK-RMSNorm + RoPE/NoPE + RNE_BF16 kQTiledL1 pack (n_rows<=24)
#define GL_VEC_KV_PACK_BFP8         12u // Fused SFPU K-RMSNorm + RoPE/NoPE + HW RNE PACR BFP8 for K (Dst[0..127]) & V (Dst[256..383])
#define GL_VEC_RMS_BFP8             13u // Exact FP32 RMSNorm -> HW RNE PACR BFP8 (1088 B per 64-row block, up to 2 blocks)
#define GL_VEC_SWIGLU_BFP8          14u // Exact FP32 SwiGLU -> HW RNE PACR BFP8 (1088 B per 64-row block, up to 2 blocks)
#define GL_VEC_RMS_RESID_SUMSQ      15u // Fused out = resid_in + src*ir*w (FP32) AND ss_out[r][0] = sum_s out^2 (L1_ACC)
#define GL_VEC_REDUCE_SUM           16u // Sum `count` contiguous n_rows-row FP32 vectors in Dst (count*n_rows <= 512)
#define GL_VEC_REDUCE_RSQRT         17u // Sum `count` contiguous vectors + 2-NR exact FP32 rsqrt(sum*inv_dim + eps)
#define GL_VEC_O_SCALE_GATED_BF16   18u // Fused RNE_BF16((O_acc[ds] * inv_l_bcast) * sigmoid(Gate[ds])) (count=8, n_rows<=24)

// Hardware semaphores
#define GL_SEM_EMPTY (1u << 1)
#define GL_SEM_FILLED (1u << 2)
#define GL_SEM_PACKED (1u << 3)
#define GL_SEM_BLK_FREE (1u << 4)

// ---- L1 Memory Map (1,536 KiB = 0x180000; zero overlap with ARC [0x10..0x20) or nc_tramp [0x17F000..0x180000)) ----
#define GL_CFG_ADDR         0x024000u //  2 KiB: GlDecCfg
#define GL_CMD_ADDR         0x024800u //  6 KiB: GlDecCmd (includes inline RoPE cos/sin + block table ptrs)
#define GL_LAYERS_ADDR      0x026000u //  4 KiB: GlLayerDesc[52] (52 x 64 B = 3,328 B)
#define GL_DFLASH_DESC_ADDR 0x027000u //  4 KiB: GlDflashDesc (5 drafter layers + fc + kv ring base)
#define GL_SYNC_ARR_ADDR    0x028000u //  2 KiB: 128 x 16B arrival flags on Core 0
#define GL_SYNC_GO_ADDR     0x028800u // 256 B : broadcast sync release + scalar flags
#define GL_MB_ADDR          0x028C00u //  1 KiB: GlMailbox (BRISC <-> 4 workers)
#define GL_RESID_SHARD_ADDR 0x029000u //  4 KiB: per-core FP32 residual shard [8, 64] = 2 KiB
#define GL_NORM_SHARD_ADDR  0x02A000u //  1 KiB: per-core FP32 norm_w shard [64] = 256 B
#define GL_REDUCE_BUF_ADDR  0x02A400u //  8 KiB (0x02A400..0x02C400): Core 0 sum_sq / argmax reduce staging (128 x 64 B)
#define GL_QKV_L1_ADDR      0x02C400u // 47 KiB (0x02C400..0x038000): Q/K/V/Gate + FA local staging

#define GL_X_ACT_ADDR       0x038000u // 320 KiB (0x038000..0x088000): X_ACT tiled BF16 (max 8x19968x2 = 312 KiB)
#define GL_W_RING_ADDR      0x088000u // 672 KiB (0x088000..0x130000): dynamic weight streaming ring
#define GL_W_RING_BYTES     0x0A8000u // 672 KiB

#define GL_LOCAL_OUT_ADDR   0x130000u // 112 KiB (0x130000..0x14C000): TRISC2 FP32 packed outputs (max 106*512 = 54 KiB)
#define GL_KV_SCRATCH_ADDR  0x14C000u //  48 KiB (0x14C000..0x158000): K[64,128] (16K) + V[64,128] (16K) + temp (16K)

#define GL_NCRISC_ADDR      0x158000u //  24 KiB (0x158000..0x15E000)
#define GL_TRISC0_ADDR      0x15E000u //  32 KiB (0x15E000..0x166000)
#define GL_TRISC1_ADDR      0x166000u //  64 KiB (0x166000..0x176000)
#define GL_TRISC2_ADDR      0x176000u //  32 KiB (0x176000..0x17E000)
// 0x17E000..0x17F000: 4 KiB spare
// 0x17F000..0x180000: 4 KiB resident nc_tramp

// DRAM channel 0 scratch layout (relative to cfg.scratch_dram_addr, 96 MiB reserved across all 8 banks)
#define GL_DSCR_X_IN        0x000000u // 256 KiB: [8, 6656] FP32 host input embeddings (or hidden out)
#define GL_DSCR_QKV_BUF     0x040000u // 512 KiB: [8, 8704] FP32 Q/K/V/Gate staging
#define GL_DSCR_FA_PART     0x0C0000u // 4 MiB: 120-core FA partial (m, l, o[128]) FP32
#define GL_DSCR_PAGE_TABLE  0x4C0000u // 64 KiB: uint16_t page_table[8][2048] (up to 131K ctx per slot!)
#define GL_DSCR_LOGITS      0x500000u // 8 MiB: [8, 202112] FP32 full logits (optional debug/KL!)
#define GL_DSCR_TOP_OUT     0xD00000u // 128 KiB: DFlash2 per-core top-16 (120 x 7 x 16 x 8 B = 107.5 KiB)
#define GL_DSCR_TAPS        0xD20000u // 2 MiB: 5 target taps [5][8][6656] FP32 (1.02 MiB)
#define GL_DSCR_TAP_STRIDE  (GL_MAX_M * GL_DIM * 4u) // 212,992 B per tap layer
#define GL_DSCR_PF_ROPE     0x0E0000u // 64 KiB (inside GL_DSCR_FA_PART unused space!): [128][64] cos + [128][64] sin FP32
#define GL_DSCR_PF_ROPE_SIN_OFF 0x8000u // 32 KiB offset for sin table
#define GL_DSCR_B32_META    0x0F0000u //  4 KiB (inside GL_DSCR_FA_PART unused space!): GlBatch32Meta (pos/seq/top1)
#define GL_DSCR_PF_X_IN     0xF20000u // 4 MiB: [128][6656] FP32 prefill input embeddings (3.25 MiB, ends 0x1260000)
#define GL_DSCR_PF_ACT      0x1400000u // 10 MiB: [8 halves][10 chunks x 128 KiB/bank] BFP8/BF16 prefill activations (ends 0x1E00000)
#define GL_DSCR_PF_ACT_ALT  0x1E00000u //  4 MiB: [8 halves][4 chunks x 128 KiB/bank] norm_pre_ff input (ends 0x2200000)
#define GL_DSCR_PF_TAPS     0x2200000u // 18 MiB: [5][128][6656] FP32 prefill target taps (16.25 MiB, ends 0x3240000)
#define GL_DSCR_PF_TAP_STRIDE (GL_PF_MAX_C * GL_DIM * 4u) // 3,407,872 B per tap layer
#define GL_DSCR_PF512_X_IN  0x3400000u // 26 MiB: [1024][6656] FP32 prefill embeddings (ends 0x4E00000)
#define GL_DSCR_PF512_ROPE  0x4E00000u // 512 KiB: [8 halves][4 strips][128][16] cos (+0) + sin (+0x40000) FP32
#define GL_DSCR_PF512_ROPE_SIN_OFF 0x40000u
#define GL_DSCR_PF512_RESID 0x4E80000u // 4 MiB/bank: [8 halves][16 bank_sub][32 KiB] FP32 resid spill (ends 0x5280000 < 0x6000000!)

struct alignas(16) GlLayerDesc {
    uint32_t qkvg_dram;          // per-bank offset (identical across all 8 banks!)
    uint32_t o_proj_dram;        // per-bank offset
    uint32_t mlp_gu_dram;        // per-bank offset (strip-pair interleaved [gate, up])
    uint32_t mlp_down_dram;      // per-bank offset

    uint32_t norm_in_dram;       // channel 0 DRAM addr ([6656] FP32, pre-centered 1+w)
    uint32_t norm_post_attn_dram;
    uint32_t norm_pre_ff_dram;
    uint32_t norm_post_ff_dram;

    uint32_t kv_layer_stride;    // offset of layer l inside a KV block (l * 65536)
    uint32_t is_global;          // 1 if (l+1)%4 == 0 (full attention, NoPE), 0 if SWA+RoPE
    uint32_t attn_fmt;           // GL_WFMT_BFP8 or GL_WFMT_BFP4
    uint32_t mlp_fmt;            // GL_WFMT_BFP4 or GL_WFMT_BFP8

    uint32_t qkvg_sb;            // strip bytes
    uint32_t o_sb;
    uint32_t gu_sb;
    uint32_t down_sb;
};
static_assert(sizeof(GlLayerDesc) == 64u);

struct alignas(16) GlDflashLayerDesc {
    uint32_t qkv_dram;           // per-bank offset ([6144, 6656], Q=0..31, K=32..39, V=40..47 strips/bank)
    uint32_t o_proj_dram;        // per-bank offset ([6656, 4096])
    uint32_t mlp_gu_dram;        // per-bank offset ([39936, 6656])
    uint32_t mlp_down_dram;      // per-bank offset ([6656, 19968])

    uint32_t attn_conv_proj_dram; // per-bank offset ([1664, 6656])
    uint32_t mlp_conv_proj_dram;  // per-bank offset ([1664, 6656])
    uint32_t attn_conv_base_dram; // ch 0 ([2, 2, 6656] FP32)
    uint32_t mlp_conv_base_dram;  // ch 0 ([2, 2, 6656] FP32)

    uint32_t norm_in_dram;       // ch 0 ([6656] FP32, uncentered)
    uint32_t norm_post_attn_dram;// ch 0 ([6656] FP32, uncentered)
    uint32_t q_norm_dram;        // ch 0 ([128] FP32, uncentered)
    uint32_t k_norm_dram;        // ch 0 ([128] FP32, uncentered)

    uint32_t attn_fmt;
    uint32_t mlp_fmt;
    uint32_t qkv_sb;
    uint32_t o_sb;

    uint32_t gu_sb;
    uint32_t down_sb;
    uint32_t conv_sb;
    uint32_t pad0;
};
static_assert(sizeof(GlDflashLayerDesc) == 80u);

struct alignas(64) GlDflashDesc {
    uint32_t enabled;
    uint32_t num_layers;         // 5
    uint32_t kv_ring_base;       // per-bank offset (head-striped: bank = kv_head 0..7, 5 MiB/bank)
    uint32_t hidden_norm_dram;   // ch 0 ([6656] FP32)
    uint32_t norm_dram;          // ch 0 ([6656] FP32)
    uint32_t fc_dram[5];         // per-bank offset for fc.0 .. fc.4 ([6656, 6656] each)
    uint32_t fc_fmt;
    uint32_t fc_sb;
    uint32_t kv_ring_batch_base; // per-bank offset for 8-slot batched DFlash2 rings (10 MiB/bank)
    uint32_t pad[3];
    GlDflashLayerDesc layers[GL_DFLASH_LAYERS];
};
static_assert(sizeof(GlDflashDesc) <= 4096u);

struct alignas(8) GlTop16Entry {
    uint32_t id;
    float val;
};
static_assert(sizeof(GlTop16Entry) == 8u);

struct alignas(64) GlBatch32Meta {
    uint32_t pos[GL_MAX_M32];
    uint32_t seq_len[GL_MAX_M32];
    uint32_t top1_token[GL_MAX_M32];
    float top1_logit[GL_MAX_M32];
    uint32_t pt_stride_u16;                       // stride (in uint16_t) between slot page tables in GL_DSCR_PAGE_TABLE
    uint32_t num_slots;                           // 0=legacy; 1..8 = independent causal user slots (batched DFlash2!)
    uint32_t slot_ctx_len[GL_DFLASH_BATCH_SLOTS]; // per-slot DFlash2 ctx_len
    uint8_t slot_id[GL_MAX_M32];                  // slot index [0..num_slots-1] for each row r in [0..m_rows)
    uint8_t slot_r0[GL_DFLASH_BATCH_SLOTS];       // first contiguous row index for slot s
    uint8_t slot_rc[GL_DFLASH_BATCH_SLOTS];       // row count for slot s (e.g. 4 for B=8x4)
    uint8_t slot_ring_id[GL_DFLASH_BATCH_SLOTS];  // physical DFlash2 batch ring index [0..7] for slot s
};
static_assert(sizeof(GlBatch32Meta) <= 2048u);

struct alignas(64) GlDecCfg {
    uint32_t core_rank;          // 0..119
    uint32_t num_cores;          // 120
    uint32_t dram_bank;          // core_rank & 7
    uint32_t bank_sub;           // core_rank >> 3 (0..14)
    uint32_t bank_workers;       // number of cores assigned to this dram_bank (15)

    uint32_t my_noc0;
    uint32_t my_noc1;
    uint32_t lead_noc0;
    uint32_t lead_noc1;
    uint32_t dram_noc0;          // nearest NOC0 endpoint for this core's dram_bank
    uint32_t dram_noc1;          // NOC1 endpoint for this core's dram_bank
    uint32_t dram0_noc0;         // nearest NOC0 endpoint for DRAM channel 0 (scratch/norms/page_table)
    uint32_t dram0_noc1;         // NOC1 endpoint for DRAM channel 0

    uint32_t dram_ch_noc0[8];    // nearest NOC0 endpoint for each DRAM channel 0..7 (for paged KV reads!)
    uint32_t dram_ch_noc1[8];    // NOC1 endpoint for each DRAM channel 0..7 (for paged KV writes!)

    uint32_t num_rects;
    uint32_t is_silicon;
    uint32_t rects[4][4];        // [ri] = {x0, y0, x1, y1}

    uint32_t num_layers;         // 1..52
    uint32_t scratch_dram_addr;  // channel 0 scratch base
    uint32_t kv_dram_base;       // per-bank KV pool base (identical across banks 0..7)
    uint32_t kv_block_stride;    // bytes per local KV block on a bank (num_layers * 65536)

    uint32_t norm_final_dram;    // channel 0 ([6656] FP32, uncentered!)
    uint32_t lmhead_dram;        // per-bank offset
    uint32_t lmhead_fmt;         // GL_WFMT_BFP8 or GL_WFMT_BFP4
    uint32_t lmhead_sb;          // strip bytes
    uint32_t lmhead_bfp4_dram;   // optional BFP4 copy of lm_head for lossless 2-stage screening & 2x DFlash2 (0=off)

    uint32_t all_coords[GL_MAX_CORES]; // NOC0 coords of all active cores
};
static_assert(sizeof(GlDecCfg) <= 2048u);

struct alignas(64) GlDecCmd {
    uint32_t go;
    uint32_t done;
    uint32_t cmd;
    uint32_t m_rows;             // active rows 1..8 (hardware uses R=1 if m_rows==1 else R=8!)
    uint32_t layer_start;
    uint32_t layer_count;
    uint32_t flags;              // bit 0: write KV, bit 1: run final norm + lm_head, bit 2: dump full logits, bit 3: dump hidden
    uint32_t cycles;

    uint32_t pos[GL_MAX_M];      // current logical position being decoded per slot (0-based)
    uint32_t seq_len[GL_MAX_M];  // total valid tokens including current (= pos + 1)

    // Precomputed FP32 RoPE cos/sin for each slot's pos (half_dim = 64 -> 4 KiB total!)
    float rope_cos[GL_MAX_M][64];
    float rope_sin[GL_MAX_M][64];

    // MVMUL standalone test fields (for GL_CMD_MVMUL_TEST)
    uint32_t test_dram_addr;
    uint32_t test_spb;
    uint32_t test_k_tiles;
    uint32_t test_strip_bytes;
    uint32_t test_wfmt;
    uint32_t test_pad[3];

    // Output telemetry (written by Core 0 before setting done = go)
    uint32_t top1_token[GL_MAX_M];
    float top1_logit[GL_MAX_M];
    uint32_t stage_cycles[8];    // 0=norm, 1=qkvg, 2=attn, 3=o_proj, 4=mlp_gu, 5=mlp_down, 6=lm_head, 7=sync
};
static_assert(sizeof(GlDecCmd) <= 6144u);

struct alignas(64) GlMailbox {
    uint32_t go;
    uint32_t cmd;
    uint32_t num_strips;
    uint32_t k_tiles;
    uint32_t wfmt;
    uint32_t num_rows;           // 1 or 8
    uint32_t w_ring_slots;       // 2, 3, or 4
    uint32_t w_ring_stride;      // bytes per slot in GL_W_RING_ADDR
    uint32_t out_base_l1;        // base addr in L1 where TRISC2 packs strips (e.g. GL_LOCAL_OUT_ADDR)
    uint32_t out_stride;         // bytes per packed strip (num_rows * 64)
    uint32_t x_act_addr;         // GL_X_ACT_ADDR
    uint32_t w_base_l1;          // GL_W_RING_ADDR (or local L1 addr for BF16 FPU FlashAttention)
    uint32_t num_sub;            // sub-batches of num_rows per streamed weight strip (1 for decode, 1..8 for PF64)
    uint32_t x_sub_stride;       // byte stride between sub-batches in x_act_addr (k_tiles * x_tile_bytes)
    uint32_t vec_mode;           // GL_VEC_*
    uint32_t vec_count;          // number of strided items (e.g. n_pairs for SwiGLU, 1 for flat)
    uint32_t vec_rows;           // rows of 16 FP32 per item (multiple of 4)
    uint32_t vec_src0;           // L1 base of src0 FP32
    uint32_t vec_src1;           // L1 base of src1 FP32
    uint32_t vec_out;            // L1 base of out (FP32 or BF16)
    uint32_t vec_stride0;        // byte stride between items in src0
    uint32_t vec_stride1;        // byte stride between items in src1
    uint32_t vec_out_stride;     // byte stride between items in out
    uint32_t pack_l1_acc;        // 1 = HW FP32 PACR L1_ACC (+= into L1 directly, zero GL_VEC_ADD_F32!)

    alignas(16) uint32_t w_ready; // BRISC -> TRISC0
    uint32_t _pad1[3];
    alignas(16) uint32_t w_free;  // TRISC0 -> BRISC
    uint32_t _pad2[3];
    alignas(16) uint32_t out_ready; // TRISC2 -> BRISC
    uint32_t _pad3[3];
    alignas(16) uint32_t done[5];
    alignas(16) uint32_t heartbeat[5];
    alignas(16) uint32_t sem_init_done;
};
static_assert(sizeof(GlMailbox) <= 1024u);
