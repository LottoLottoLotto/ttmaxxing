#pragma once
// Shared host/device definitions for bare-metal DiffusionGemma-26B-A4B-it on 1x Tenstorrent Blackhole P150a.
// Zero TT-Metal / zero Docker / zero forbidden RV32F insns.

#include <cstdint>

// ---- Model Geometry (google/diffusiongemma-26B-A4B-it) ----
#define DG_DIM              2816u   // 176 tiles of 16 (22 strips/bank across 8 banks!)
#define DG_DIM_TILES        176u
#define DG_DIM_SPB          22u
#define DG_NUM_LAYERS       30u     // 25 SWA + 5 FA (layers 5, 11, 17, 23, 29)
#define DG_NUM_SWA_LAYERS   25u
#define DG_NUM_FA_LAYERS    5u

#define DG_Q_HEADS          16u
#define DG_SWA_KV_HEADS     8u
#define DG_SWA_HDIM         256u    // 16 tiles
#define DG_SWA_WIN          1024u   // 16 blocks of 64 tokens
#define DG_FA_KV_HEADS      2u
#define DG_FA_HDIM          512u    // 32 tiles (k_eq_v = true!)
#define DG_FA_ROPE_ANGLES   64u     // partial_rotary_factor = 0.25 -> pairs (i, 256+i) for i=0..63
#define DG_SWA_ROPE_ANGLES  128u    // full RoPE -> pairs (i, 128+i) for i=0..127

#define DG_DENSE_INTER      2112u   // 132 tiles (pairs: banks 0..3 get 17, banks 4..7 get 16)
#define DG_DENSE_TILES      132u
#define DG_MOE_INTER        704u    // 44 tiles (pairs: banks 0..3 get 6, banks 4..7 get 5)
#define DG_MOE_TILES        44u
#define DG_NUM_EXPERTS      128u
#define DG_TOP_K            8u

#define DG_VOCAB_SIZE       262144u // 16,384 strips = 2,048 spb!
#define DG_VOCAB_SPB        2048u
#define DG_CANVAS_LEN       256u    // 4 sub-chunks of 64 tokens!
#define DG_SUB_N            64u     // MVMUL_MT sub-chunk width (rg = 8 -> full 64-row FPU!)
#define DG_MAX_N            256u    // Max tokens per command (encoder chunk or 256-tok canvas)
#define DG_MAX_CORES        128u
#define DG_TOP_SAMPLE_K     64u     // Top-64 logits/probs returned per token for exact soft_embeddings!

// ---- BFP8 Paged KV Cache Layout (64 tokens/block, 64B-aligned!) ----
#define DG_KV_BLK_SIZE      64u
// SWA head (64 tok, hd=256): K = 4*4352 = 17,408 B, V = 16*1088 = 17,408 B
//   8 KV heads * (K+V) = 16 * 17,408 = 278,528 B/layer (272 KiB/layer)
//   SWA ring = 16 blocks (1024 tokens) per layer = 4,456,448 B/layer (~4.25 MiB/layer)
//   25 SWA layers = 106.25 MiB/slot total (~13.3 MiB/bank/slot)!
#define DG_SWA_HEAD_BYTES   17408u
#define DG_SWA_LAYER_BLK_B  (16u * DG_SWA_HEAD_BYTES) // 278,528 B (8K + 8V)
#define DG_SWA_RING_BLKS    16u                       // 1024 tokens

// FA head (64 tok, hd=512): K = 4*8704 = 34,816 B, V = 32*1088 = 34,816 B
//   2 KV heads * (K+V) = 4 * 34,816 = 139,264 B/layer (136 KiB/layer)
//   5 FA layers = 696,320 B/block (680 KiB/block across 8 banks!)
#define DG_FA_HEAD_BYTES    34816u
#define DG_FA_LAYER_BLK_B   (4u * DG_FA_HEAD_BYTES)   // 139,264 B (2K + 2V)
#define DG_FA_ALL_LAYERS_B  (DG_NUM_FA_LAYERS * DG_FA_LAYER_BLK_B) // 696,320 B/block

// ---- Weight Formats ----
#define DG_WFMT_BFP8        0u
#define DG_WFMT_BFP4        1u
#define DG_WFMT_BF16_T      2u
#define DG_WFMT_BF16_NT     3u
#define DG_WFMT_BFP4_NT     4u
#define DG_WFMT_BFP8_NT     5u

// ---- Host -> BRISC Core 0 Commands ----
#define DG_CMD_STOP          0xFFFFFFFFu
#define DG_CMD_PING          1u
#define DG_CMD_ENCODE        2u  // Causal encoder forward on N<=256 tokens (writes SWA+FA KV cache)
#define DG_CMD_DECODE_CANVAS 3u  // Bidirectional decoder forward on 256-tok canvas + fused LM-head/sampler

// ---- Command Flags ----
#define DG_FLAG_DEBUG_NORMS  (1u << 0)
#define DG_FLAG_IGNORE_EOS   (1u << 1) // Mask <pad>/<eos>/<end_of_turn> logits before sampling

// ---- Worker Mailbox Commands (BRISC -> NCRISC/TRISC0..2) ----
#define DG_WCMD_STOP         0xFFFFFFFFu
#define DG_WCMD_MVMUL_MT     1u  // 4-strip x (rg*8)-row FPU GEMM (BFP8/BFP4/BFP8_NT/BF16)
#define DG_WCMD_SFPU         2u  // 32-wide SFPU ops (FA softmax, FA OAcc, GeGLU, RMSNorm, softcap)
#define DG_WCMD_CPU_PAR      3u  // 4-RISC CPU parallel helpers (norm, RoPE, KV pack, topk, zero)

// Hardware semaphores
#define DG_SEM_EMPTY         (1u << 1)
#define DG_SEM_FILLED        (1u << 2)
#define DG_SEM_PACKED        (1u << 3)
#define DG_SEM_BLK_FREE      (1u << 4)

// ---- L1 Memory Map (1,536 KiB = 0x180000; ARC [0x10..0x20), nc_tramp [0x17F000..0x180000)) ----
#define DG_CFG_ADDR          0x024000u //  2 KiB: DgCfg
#define DG_CMD_ADDR          0x024800u //  6 KiB: DgCmd
#define DG_LAYERS_ADDR       0x026000u //  8 KiB: DgLayerDesc[30] (30 * 128 B = 3,840 B)
#define DG_SYNC_ARR_ADDR     0x028000u //  2 KiB: 128 x 16 B arrival flags on Core 0
#define DG_SYNC_GO_ADDR      0x028800u //  1 KiB: sync release + broadcast scalars
#define DG_MB_ADDR           0x028C00u //  1 KiB: DgMailbox (BRISC <-> 4 workers)
#define DG_AUX_L1_ADDR       0x02A000u // 56 KiB (0x02A000..0x038000): norms, pt, rope, SFPU state, staging

#define DG_X_ACT_ADDR        0x038000u // 384 KiB (0x038000..0x098000): X_ACT tiled BF16 (64 rows * 2816 * 2B = 352 KiB!)
#define DG_W_RING_ADDR       0x098000u // 576 KiB (0x098000..0x128000): weight streaming ring + FA KV double-buf
#define DG_W_RING_BYTES      0x090000u // 576 KiB

#define DG_LOCAL_OUT_ADDR    0x128000u // 192 KiB (0x128000..0x158000): TRISC2 FP32 packed outputs (48 strips * 64 * 64B = 192 KiB)

#define DG_NCRISC_ADDR       0x158000u //  32 KiB
#define DG_TRISC0_ADDR       0x160000u //  40 KiB
#define DG_TRISC1_ADDR       0x16A000u //  44 KiB
#define DG_TRISC2_ADDR       0x175000u //  36 KiB

// ---- DRAM Scratch Layout (relative to cfg.scratch_dram_addr, 64 MiB reserved on bank 0 + bank-sharded!) ----
// Bank 0 host/device exchange buffers (all 64B-aligned):
#define DG_DSCR_X_IN         0x00000000u //  4 MiB: [256, 2816] FP32 inputs_embeds (2,883,584 B)
#define DG_DSCR_SOFT_IN      0x00400000u //  4 MiB: [256, 2816] FP32 soft_embeds for self_conditioning
#define DG_DSCR_X_RES        0x00800000u //  4 MiB: [256, 2816] FP32 residual hidden states
#define DG_DSCR_X_TMP        0x00C00000u //  4 MiB: [256, 2816] FP32 temp / h1 / normed
#define DG_DSCR_X_TMP2       0x01000000u //  4 MiB: [256, 2816] FP32 temp2 / h2 (MoE out)
#define DG_DSCR_X_BF16       0x01400000u //  2 MiB: [4 sc][176 kt][64][16] BF16 tiled X (1,441,792 B)
#define DG_DSCR_ATTN_QKV     0x01600000u // 10 MiB: [256, 9216] FP32 QKV/QK staging (9,437,184 B)
#define DG_DSCR_ATTN_OUT     0x02000000u //  9 MiB: [256, 8192] FP32 attention output -> O_proj (8,388,608 B)
#define DG_DSCR_MLP_H        0x02900000u //  3 MiB: [4 sc][132 kt][64][16] BF16 dense MLP GeGLU hidden
#define DG_DSCR_MOE_IDX      0x02C00000u // 64 KiB: uint16_t topk_idx[256][8] + float topk_w[256][8]
#define DG_DSCR_MOE_GRP      0x02C10000u // 256 KiB: grouped expert metadata + token lists
#define DG_DSCR_MOE_X        0x02C50000u //  2 MiB: [256, 2816] BF16 pre_ff_ln2(residual) for MoE
#define DG_DSCR_CANVAS_KV    0x02E50000u //  3 MiB: Canvas 256-tok BFP8 K+V for current layer (4 blocks!)
#define DG_DSCR_ROPE_SWA     0x03150000u // 512 KiB: [256][128] cos + sin FP32 for SWA
#define DG_DSCR_ROPE_FA      0x031D0000u // 256 KiB: [256][64]  cos + sin FP32 for FA
#define DG_DSCR_PAGE_TABLE   0x03210000u //  64 KiB: uint16_t fa_page_table[4096]
#define DG_DSCR_LMH_PART     0x03220000u //  8 MiB: 120-core LM-head partial (max, sum_exp, sum_x_exp, argmax, gumbel, top64)
#define DG_DSCR_LMH_OUT      0x03A20000u //  1 MiB: final merged sampler output (sampled_id, argmax_id, entropy, top64 id+prob)
#define DG_DSCR_LAYER_NORM   0x03B20000u //  16 KiB: 30 layer norms debug

struct alignas(64) DgLayerDesc {
    uint32_t is_fa;            // 0 = SWA (hd=256, 8 KV), 1 = FA (hd=512, 2 KV, k_eq_v)
    uint32_t sub_idx;          // 0..24 for SWA, 0..4 for FA
    uint32_t qkv_dram;         // bank-striped BFP8: SWA 64 spb, FA 72 spb
    uint32_t o_dram;           // bank-striped BFP8: 22 spb (k=256 SWA or 512 FA)
    uint32_t mlp_gu_dram;      // bank-paired BFP8: banks 0..3 34 strips, banks 4..7 32 strips
    uint32_t mlp_dn_dram;      // bank-striped BFP8: 22 spb (k=132)
    uint32_t router_dram;      // bank-striped BFP8: 1 spb (k=176)
    uint32_t exp_gu_dram;      // bank-paired BFP4: [128 exp][12 or 10 strips] (k=176)
    uint32_t exp_dn_dram;      // bank-striped BFP4: [128 exp][22 strips] (k=44)
    uint32_t norms_dram;       // replicated FP32 norms blob on bank 0
    float    enc_layer_scalar; // encoder.language_model.layers[l].layer_scalar
    float    dec_layer_scalar; // decoder.layers[l].layer_scalar
    uint32_t kv_layer_off;     // offset within SWA ring or FA block
    uint32_t qkv_fmt;          // DG_WFMT_BFP8 or DG_WFMT_BFP4
    uint32_t o_fmt;            // DG_WFMT_BFP8 or DG_WFMT_BFP4
    uint32_t mlp_fmt;          // DG_WFMT_BFP8 or DG_WFMT_BFP4
};
static_assert(sizeof(DgLayerDesc) == 64, "DgLayerDesc must be 64B");

struct alignas(64) DgCfg {
    uint32_t num_cores;
    uint32_t core_rank;
    uint32_t dram_bank;
    uint32_t bank_sub;
    uint32_t bank_workers;
    uint32_t dram_noc0;
    uint32_t dram_noc1;
    uint32_t core0_noc0;
    uint32_t core0_noc1;
    uint32_t bank_head_noc0;
    uint32_t num_rects;
    uint32_t rects[8][4];      // [x0, y0, x1, y1] per harvested col_run
    uint32_t dram_ch_noc0[8];
    uint32_t dram_ch_noc1[8];
    uint32_t scratch_dram_addr;
    uint32_t swa_kv_base;      // bank-0..7 SWA ring base
    uint32_t fa_kv_base;       // bank-0..7 FA paged KV base
    uint32_t fa_kv_blk_stride; // DG_FA_ALL_LAYERS_B = 696,320
    uint32_t lm_head_dram;     // bank-striped BFP8 [262144, 2816] (2048 spb)
    uint32_t final_norm_dram;  // bank 0 FP32 [2816]
    uint32_t sc_norm_dram;     // bank 0 FP32 [2816]
    uint32_t sc_gu_dram;       // bank-paired BFP8 [4224, 2816]
    uint32_t sc_dn_dram;       // bank-striped BFP8 [2816, 2112]
    uint32_t all_coords[DG_MAX_CORES];
    uint32_t lm_head_fmt;      // DG_WFMT_BFP8 or DG_WFMT_BFP4
    uint32_t pad[2];
};

struct alignas(64) DgCmd {
    volatile uint32_t seq;
    volatile uint32_t cmd;          // DG_CMD_*
    volatile uint32_t done_seq;
    volatile uint32_t status;
    uint32_t num_tokens;            // 1..256 (encoder) or 256 (decoder)
    uint32_t start_pos;             // encoder start_pos or decoder canvas start_pos (= cached_len)
    uint32_t cached_len;            // encoder prefix length already in KV cache
    uint32_t use_self_cond;         // 0 on step 0 (skip sc GeGLU), 1 on step > 0
    float    inv_temperature;       // 1.0f / T for EntropyBoundScheduler
    uint32_t rng_seed;              // per-step seed for on-device Gumbel-max sampling
    uint32_t flags;                 // bit 0: record layer norms
    uint32_t reserved[5];
    volatile uint32_t cyc_total;
    volatile uint32_t cyc_sc;
    volatile uint32_t cyc_attn_qkv;
    volatile uint32_t cyc_attn_fa;
    volatile uint32_t cyc_attn_o;
    volatile uint32_t cyc_mlp;
    volatile uint32_t cyc_moe_rtr;
    volatile uint32_t cyc_moe_exp;
    volatile uint32_t cyc_lmh;
    volatile uint32_t cyc_sub[7]; // [0]=kv_pack, [1]=fa_1d, [2]=rtr_norm, [3]=exp_gath, [4]=exp_gu, [5]=exp_dn, [6]=exp_3c
};

struct alignas(64) DgMailbox {
    volatile uint32_t go;
    volatile uint32_t cmd;          // DG_WCMD_*
    volatile uint32_t num_strips;
    volatile uint32_t k_tiles;
    volatile uint32_t wfmt;
    volatile uint32_t num_rows;
    volatile uint32_t w_ring_slots;
    volatile uint32_t w_ring_stride;
    volatile uint32_t out_base_l1;
    volatile uint32_t out_stride;
    volatile uint32_t x_act_addr;
    volatile uint32_t w_base_l1;
    volatile uint32_t vec_mode;
    volatile uint32_t vec_src0;
    volatile uint32_t vec_src1;
    volatile uint32_t vec_out;
    volatile uint32_t num_sub;      // rg (1..8) for MVMUL_MT, or n_sub for SFPU
    volatile uint32_t x_sub_stride;
    volatile uint32_t pack_l1_acc;
    volatile uint32_t w_ready;
    volatile uint32_t w_free;
    volatile uint32_t out_ready;
    volatile uint32_t sem_init_done;
    volatile uint32_t pad0;
    volatile uint32_t heartbeat[5];
    volatile uint32_t done[5];
    volatile uint32_t pad1[6];
};

// Per-token sampler output written by Core 0 to DG_DSCR_LMH_OUT (stride = 576 B/token, 64B-aligned!)
struct alignas(64) DgTokenSample {
    uint32_t sampled_id;
    uint32_t argmax_id;
    float    entropy;
    float    max_logit;
    uint32_t top_id[DG_TOP_SAMPLE_K];
    float    top_prob[DG_TOP_SAMPLE_K];
    uint32_t pad[12];
};
static_assert(sizeof(DgTokenSample) == 576, "DgTokenSample must be 576B (64B-aligned)");
