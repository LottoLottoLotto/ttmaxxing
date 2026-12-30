// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Shared L1 memory map and host<->device descriptors for Inkling-2-Mini 1-chip bare-metal engine.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define INK_RISC_NCRISC 1u
#define INK_RISC_TRISC0 2u
#define INK_RISC_TRISC1 3u
#define INK_RISC_TRISC2 4u

// Model geometry constants (must match ink_spec.h)
#define INK_NUM_LAYERS       24u
#define INK_LOOP_START       6u
#define INK_LOOP_END         18u
#define INK_LOOP_NUM_LAYERS  12u
#define INK_LOOP_NUM_PASSES  3u
#define INK_NUM_APPS         48u
#define INK_NUM_FULL_SLOTS   8u
#define INK_NUM_SWA_SLOTS    40u

#define INK_DIM              2304u
#define INK_DIM_STRIPS       144u
#define INK_DIM_SPB          18u

#define INK_Q_HEADS          24u
#define INK_KV_HEADS         8u
#define INK_GQA_GROUP        3u
#define INK_HDIM             128u
#define INK_Q_DIM            3072u
#define INK_Q_SPB            24u
#define INK_KV_DIM           1024u
#define INK_KV_SPB           8u
#define INK_D_REL            16u
#define INK_REL_EXTENT       1024u
#define INK_SWA_WINDOW       1024u
#define INK_R_DIM            384u
#define INK_RSINK_DIM        512u
#define INK_RSINK_SPB        4u
#define INK_CONV_K           4u
#define INK_CONV_HIST        3u
#define INK_GATE_RANK        64u

#define INK_NUM_EXPERTS      128u
#define INK_TOP_K            8u
#define INK_MOE_INTER        1152u
#define INK_MOE_GU_SPB       18u     // 144 strips / 8 banks (9 gate+up pairs/bank)
#define INK_MOE_DN_SPB       18u     // 144 strips / 8 banks
#define INK_ROUTER_SPB       1u      // 8 strips / 8 banks

#define INK_VOCAB_UNPADDED   200058u
#define INK_VOCAB_PADDED     200064u
#define INK_VOCAB_SPB        1563u   // 12504 / 8

#define INK_KV_BLOCK_SIZE    64u
// Tile-packed KV cache (1 KV head per bank, head_dim=128):
//   Full paged (BFP8): 64 tok * (4*8*272 K + 8*4*272 V) = 17,408 B/bank/slot -> 136 KiB/bank/block (8 full slots, 1.88x smaller!)
//   SWA ring  (BF16): 1024 tok * 128 * 2 B * 2 (K+V) = 524,288 B/bank/slot -> 20 MiB/bank/user (40 SWA slots)
#define INK_FULL_KV_SLOT_BYTES   17408u
#define INK_FULL_KV_BLOCK_BANK   (INK_NUM_FULL_SLOTS * INK_FULL_KV_SLOT_BYTES) // 139,264 B (136 KiB)
#define INK_SWA_KV_SLOT_BYTES    524288u
#define INK_SWA_KV_USER_BANK     (INK_NUM_SWA_SLOTS * INK_SWA_KV_SLOT_BYTES)   // 20,971,520 B (20 MiB)

// Conv state per user (per bank):
//   K/V conv history: 48 apps * 3 * 128 * 2 (K+V) * 4 B (FP32) = 147,456 B (~144 KiB/bank/user)
//   Post-attn & post-MLP conv history: 48 apps * 2 * 3 * (18*16) * 4 B = 331,776 B (~324 KiB/bank/user)
#define INK_KV_CONV_APP_BANK     (INK_CONV_HIST * INK_HDIM * 2u * 4u)          // 3,072 B/bank/app
#define INK_HID_CONV_APP_BANK    (2u * INK_CONV_HIST * (INK_DIM_SPB * 16u) * 4u) // 6,912 B/bank/app
#define INK_CONV_USER_BANK       (INK_NUM_APPS * (INK_KV_CONV_APP_BANK + INK_HID_CONV_APP_BANK)) // 479,232 B

#define INK_MAX_M            8u
#define INK_MAX_M32          32u
#define INK_MAX_M64          64u
#define INK_MAX_M128         128u
#define INK_MAX_PF_N         2048u
#define INK_MAX_CORES        128u

// Weight formats (match worker FPU unpack)
#define INK_WFMT_BFP8        0u
#define INK_WFMT_BFP4        1u
#define INK_WFMT_BF16_T      2u
#define INK_WFMT_BF16_NT     3u
#define INK_WFMT_BFP4_NT     4u
#define INK_WFMT_BFP8_NT     5u

// Host -> BRISC Core 0 commands
#define INK_CMD_STOP         0xFFFFFFFFu
#define INK_CMD_PING         1u
#define INK_CMD_DECODE_STEP  2u   // M=1 B=1 fast decode
#define INK_CMD_RESET_SLOT   3u   // Zero conv states for one slot
#define INK_CMD_STEP_MT      4u   // Unified M=1..32 MVMUL_MT step (prefill, spec verify, OR B=1..32 batched decode!)
#define INK_CMD_COMMIT_CONV  5u   // Commit conv_snap[src_row[u]] -> conv_state[slot_id[u]] & last_feat for U users
#define INK_CMD_MTP_CTX      6u   // Write MTP context K/V for N<=32 committed rows from INK_DSCR_MTP_TAPS
#define INK_CMD_MTP_DRAFT    7u   // Run 3-layer MTP Block-8 + K Markov steps for U=1..4 users!
#define INK_CMD_PREFILL64    8u   // High-speed M=33..128 multi-pass (x_pass_n=2..4) chunked prefill!
#define INK_MTP_TAP_STRIP_B  65536u // 2048 rows * 32 B/row (strip-major in INK_DSCR_MTP_TAPS, 4*18*64 KiB = 4.50 MiB)

#define INK_MTP_NUM_LAYERS   3u
#define INK_MTP_INTER        9216u
#define INK_MTP_INTER_SPB    72u  // 9216 / 128
#define INK_MTP_RANK         256u
#define INK_MTP_BLOCK        8u
#define INK_MTP_SWA_RING     2048u
#define INK_MTP_SWA_SLOT_BYTES  (INK_MTP_SWA_RING * INK_HDIM * 2u * 2u) // 1,048,576 B (1 MiB/bank/layer)
#define INK_MTP_SWA_USER_BANK   (2u * INK_MTP_SWA_SLOT_BYTES)           // 2 MiB/bank/user (layers 0 & 2)
#define INK_MTP_FULL_BLOCK_BANK (INK_KV_BLOCK_SIZE * INK_HDIM * 2u * 2u) // 32 KiB/bank/block (layer 1)

// Worker mailbox commands (BRISC -> NCRISC/TRISC0..2)
#define INK_WCMD_STOP        0xFFFFFFFFu
#define INK_WCMD_MVMUL       1u
#define INK_WCMD_MVMUL_MT    2u
#define INK_WCMD_SFPU        3u
#define INK_WCMD_CPU_PAR     4u

// INK_WCMD_CPU_PAR modes (5-RISC parallel CPU kernels, zero Tensix reconfig!)
#define INK_CPU_MOE_ACC          1u
#define INK_CPU_FA2_RELADD       2u
#define INK_CPU_FA2_MASK_REL     3u
#define INK_CPU_SCONV_PROJ       4u
#define INK_CPU_MOE_TRANSPOSE_2A 5u
#define INK_CPU_FA2_OPACK        6u
#define INK_CPU_FA2_TRANSPOSE_CH 7u
#define INK_CPU_ROUTER_TOP8      8u
#define INK_CPU_FA2_PACK_QR      9u
#define INK_CPU_SCONV_PREP      10u
#define INK_CPU_WO_TRANSPOSE    11u
#define INK_CPU_PACK_X_MLP      12u
#define INK_CPU_KV_TRANSPOSE    13u
#define INK_CPU_MT_MSGGATE      14u
#define INK_CPU_MT_SWIGLU       15u
#define INK_CPU_MT_BRES_MIX     16u
#define INK_CPU_MT_PACK_NORM    17u
#define INK_CPU_MT_DN_ACC       18u
#define INK_CPU_MT_SCONV        19u
#define INK_CPU_MT_BRES_DOT     20u
#define INK_CPU_MT_UNORM        21u
#define INK_CPU_MT_ATTN         22u

// INK_WCMD_SFPU modes (in InkMailbox::vec_mode)
#define INK_SFPU_SWIGLU        1u // SoftcappedSwiGLU(g, u, f13) -> RNE BF16
#define INK_SFPU_TANH_INPLACE  2u // tanh(x) FP32 -> FP32 (chunked 128 blocks)
#define INK_SFPU_FA2_SOFTMAX   3u // Online FA2 softmax + RNE BF16 P[0..ns_k-1]
#define INK_SFPU_FA2_OACC      4u // o_acc = o_acc * alpha + pv_out across 8 strips
#define INK_SFPU_SUMSQ         5u // Per-row sum-of-squares across dsn<=2 strips (1 or 2 tensors!)
#define INK_SFPU_SCALE_OUT     6u // out = in * inv_bcast (* opt nw_bcast) -> FP32 or RNE BF16
#define INK_SFPU_MSGGATE_APPLY 7u // x = (1 - tanh(fg)) * x + tanh(gn) * m_vec in ONE pass!
#define INK_SFPU_ADD_OUT       8u // out = a + b -> FP32 or RNE BF16 (up to 64 blocks)
#define INK_SFPU_SCONV4        9u // 4-tap non-recurrent ShortConv (+ optional resid add) across 64 rows!
#define INK_SFPU_BRES_DOT     10u // BlockRes dot(in[0..ns-1], res_q) -> ldot_bcast[ns][64][16]
#define INK_SFPU_BRES_MIX     11u // BlockRes / MsgInterp sum_{j=0..ns-1} w[j] * in[j] -> out[dsn][64][16]
#define INK_SFPU_SIGMOID_INP  12u // sigmoid(x) FP32 -> FP32 in-place (chunked 128 blocks)
#define INK_SFPU_REDUCE_SUM   13u // Sum n_sub arrays (stride 1024 B) of n_blk<=4 FP32 blocks -> out_base_l1!

// Async NCRISC helper commands (independent of TRISC m.go so NCRISC runs concurrently with MVMUL_MT!)
#define INK_NCCMD_GATHER_X      1u
#define INK_NCCMD_REPACK_V      2u
#define INK_NCCMD_FA2_SOFTMAX   3u
#define INK_NCCMD_FA2_OACC      4u
#define INK_NCCMD_PF64_BRES     5u
#define INK_NCCMD_PF64_MSG_TANH 6u
#define INK_NCCMD_SWIGLU        7u
#define INK_NCCMD_MOE_ACC       8u
#define INK_NCCMD_FA2_RELADD    9u
#define INK_NCCMD_FA2_OPACK    10u

// Hardware semaphores
#define INK_SEM_EMPTY        (1u << 1)
#define INK_SEM_FILLED       (1u << 2)
#define INK_SEM_PACKED       (1u << 3)
#define INK_SEM_BLK_FREE     (1u << 4)

// ---- L1 Memory Map (1,536 KiB = 0x180000; ARC [0x10..0x20), nc_tramp [0x17F000..0x180000)) ----
#define INK_CFG_ADDR         0x024000u //  2 KiB: InkDecCfg
#define INK_CMD_ADDR         0x024800u //  6 KiB: InkDecCmd
#define INK_LAYERS_ADDR      0x026000u //  8 KiB: InkLayerDesc[24] (4,608 B) + InkMtpCfg (at +0x1200, 3,584 B)
#define INK_MTP_CFG_ADDR     0x027200u //  ~512 B: InkMtpCfg (inside INK_LAYERS_ADDR 8 KiB window!)
#define INK_SYNC_ARR_ADDR    0x028000u //  2 KiB: 128 * 16 B arrival flags on Core 0
#define INK_SYNC_GO_ADDR     0x028800u //  1 KiB: sync release + broadcast scalars/top-8
#define INK_MB_ADDR          0x028C00u //  1 KiB: InkMailbox
#define INK_REDUCE_BUF_ADDR  0x029000u // 24 KiB: Core 0 / bank-leader reduction staging
#define INK_STATE_L1_ADDR    0x02F000u // 64 KiB: sharded h, block_states[4], pre_loop_h, prev_s0/s1, msg[4]
#define INK_AUX_L1_ADDR      0x03F000u // 44 KiB: rel_proj (32 KiB) + norms/conv taps/router scratch (12 KiB)

#define INK_X_ACT_ADDR       0x04A000u // 256 KiB (0x04A000..0x08A000): X_ACT tiled BF16 (M=1..64)
#define INK_W_RING_ADDR      0x08A000u // 640 KiB (0x08A000..0x12A000): weight streaming ring
#define INK_W_RING_BYTES     0x0A0000u // 640 KiB

#define INK_LOCAL_OUT_ADDR   0x12A000u // 128 KiB (0x12A000..0x14A000): TRISC2 FP32 packed outputs
#define INK_KV_SCRATCH_ADDR  0x14A000u //  56 KiB (0x14A000..0x158000): K/V block staging

#define INK_NCRISC_ADDR      0x158000u //  32 KiB
#define INK_TRISC0_ADDR      0x160000u //  40 KiB
#define INK_TRISC1_ADDR      0x16A000u //  44 KiB
#define INK_TRISC2_ADDR      0x175000u //  36 KiB

// DRAM scratch layout (relative to cfg.scratch_dram_addr on all 8 banks; 64 MiB reserved per bank)
#define INK_DSCR_X_IN        0x000000u //  1 MiB : [64, 2304] FP32 pre-normed embed input (ch 0)
#define INK_DSCR_PAGE_TABLE  0x100000u // 128 KiB: uint16_t page_table[64][1024] (ch 0, 65K ctx/slot)
#define INK_PT_SLOT_BYTES    2048u     // 1024 blocks * 2 B = 65,536 tokens/slot (supports up to 64 slots!)
#define INK_DSCR_LOGITS      0x120000u // 26 MiB : [32, 200064] FP32 full logits (ch 0, optional debug/KL)
#define INK_DSCR_APP_HIDDEN  0x1B20000u // 512 KiB: [48, 2304] FP32 per-app output hidden debug (ch 0)
#define INK_DSCR_MT_DESC     0x1BA0000u // 16 KiB : InkMtDesc for M=1..64 unified step (ch 0)
#define INK_DSCR_MTP_DESC    0x1BA4000u // 16 KiB : InkMtpDesc for COMMIT_CONV / MTP_CTX / MTP_DRAFT (ch 0)
#define INK_DSCR_MT_WORK     0x1C00000u //  8 MiB/bank: per-bank MT attention/state scratch (disjoint!)
#define INK_DSCR_MTP_TAPS    0x7B00000u //  4.5 MiB/bank: [4 taps][18 strips][2048 rows][16 BF16] (in 0x7B00000..0x8000000!)
#define INK_DSCR_MTP_LAST_F  0x2480000u // 512 KiB/bank: [32 slots][4 taps][18 strips][64 B] (147,456 B)
#define INK_DSCR_MTP_BASE    0x2500000u //  2 MiB/bank: [28 rows][1563*16] BF16 base logits (1.40 MiB)
#define INK_DSCR_CONV_SNAP   0x2700000u // 16 MiB/bank: [32 rows] conv snapshots (32 * 479,232 B = 14.62 MiB!)
#define INK_DSCR_PF_X_IN     0x4000000u // 10 MiB (ch0): [2048, 2304] BF16 pre-normed embed input (9.0 MiB)
#define INK_DSCR_PF_ROUTE    0x4A00000u // 256 KiB (ch0): InkPfRoute[2048] (64 B/tok = 128 KiB)
#define INK_DSCR_PF_DESC     0x4A40000u //  4 KiB (ch0): InkPfDesc (64 B)
#define INK_DSCR_PF_WORK     0x4B00000u // 10 MiB/bank: Phase A Q/G/R/S/K/V/DV/O scratch (N <= 2048)
#define INK_DSCR_PF_STATE    0x5500000u // 42 MiB/bank: d_X_MLP (2 MiB) + 15 cores * 10 * 256 KiB state (37.5 MiB)

struct alignas(64) InkPfDesc {
    uint32_t N;         // 33..1024 active tokens in this Phase A/B prefill chunk
    uint32_t slot_id;   // sequence slot
    uint32_t pos0;      // starting token position (positions are pos0 .. pos0+N-1)
    uint32_t flags;     // bit0: write_logits, bit1: skip_lmh, bit4: capture_taps (N<=128)
    uint32_t argmax_id; // output: last token argmax
    float argmax_val;   // output: last token argmax value
    uint32_t pad[10];
};
static_assert(sizeof(InkPfDesc) == 64u);

struct alignas(64) InkPfRoute {
    uint8_t idx[INK_TOP_K];
    uint32_t pad[2];
    float w[INK_TOP_K];
    uint16_t w_bf16[INK_TOP_K];
};
static_assert(sizeof(InkPfRoute) == 64u);

struct InkPfExpTask {
    uint16_t eid;
    uint16_t off;
    uint8_t m0;
    uint8_t m1;
    uint8_t rg;
    uint8_t xpn;
};

struct alignas(64) InkMtDesc {
    uint32_t M;                  // 1..128 active rows (M > 32 uses multi-pass x_pass_n=2..4!)
    uint32_t flags;              // bit0: write_logits, bit1: skip_lmh, bit3: causal_seq, bit4: capture_taps, bit5: snap_conv
    uint32_t lmh_row_mask;       // bitmask for M<=32; or (1u<<31)|row_idx for single-row lmh when M>32!
    uint32_t group_len;          // 0 or 1: plain B=M decode; M: prefill; 4 or 8: U=M/group_len concurrent spec verify!
    uint32_t slot_id[INK_MAX_M128];
    uint32_t pos[INK_MAX_M128];
    // Outputs written by Core 0 before done_seq = seq
    uint32_t argmax_id[INK_MAX_M128];
    float argmax_val[INK_MAX_M128];
};

struct InkMtpLayerDesc {
    uint32_t in_norm_dram;       // [2304] BF16 (bank-striped: 288 BF16/bank)
    uint32_t post_norm_dram;     // [2304] BF16
    uint32_t dflare_norm_dram;   // [2304] BF16
    uint32_t q_norm_dram;        // [128] FP32 (ch 0)
    uint32_t k_norm_dram;        // [128] FP32 (ch 0)
    uint32_t k_norm_ctx_dram;    // [128] FP32 (ch 0)
    uint32_t wq_dram;            // [3072, 2304] BFP8 (24 spb, head-per-bank)
    uint32_t wk_dram;            // [1024, 2304] BFP8 (8 spb, head-per-bank)
    uint32_t wv_dram;            // [1024, 2304] BFP8 (8 spb, head-per-bank)
    uint32_t wk_ctx_dram;        // [1024, 2304] BFP8 (8 spb, head-per-bank)
    uint32_t wv_ctx_dram;        // [1024, 2304] BFP8 (8 spb, head-per-bank)
    uint32_t wo_dram;            // [2304, 3072] BFP8 (18 spb)
    uint32_t wgate_dram;         // [9216, 2304] BFP8 (72 spb)
    uint32_t wup_dram;           // [9216, 2304] BFP8 (72 spb)
    uint32_t wdown_dram;         // [2304, 9216] BFP8 (18 spb)
    uint32_t is_local;           // 1 for layers 0 & 2, 0 for layer 1
};

struct alignas(64) InkMtpCfg {
    uint32_t has_mtp;
    uint32_t mtp_swa_kv_base;    // per-bank DRAM base of MTP local KV rings (2 MiB/bank/slot)
    uint32_t mtp_full_kv_base;   // per-bank DRAM base of MTP full KV pool (32 KiB/bank/block)
    uint32_t fuse_alpha_dram;    // [4, 4] FP32 (ch 0)
    uint32_t mask_embed_dram;    // [2304] BF16 (ch 0)
    uint32_t final_norm_dram;    // [2304] BF16 (bank-striped)
    uint32_t markov_dflare_dram; // [2304] BF16 (bank-striped)
    uint32_t rnn_w_h_dram;       // [768, 2304] BF16_T (6 spb)
    uint32_t rnn_w_f_dram;       // [768, 2304] BF16_T (6 spb)
    uint32_t rnn_w_sp_dram;      // [768, 512]  BF16_T (6 spb)
    uint32_t rnn_bias_dram;      // [768] FP32 (bank-striped: 96 floats/bank)
    uint32_t markov_w1_dram;     // [200058, 256] BF16 (ch 0)
    uint32_t fold_w_dram;        // [200064, 256] BFP8 (1563 spb)
    uint32_t fold_b_dram;        // [200064] FP32 (bank-striped: 1563*16 floats/bank)
    uint32_t pad0[2];
    InkMtpLayerDesc layers[INK_MTP_NUM_LAYERS];
};
static_assert(sizeof(InkMtpCfg) <= 3584u, "InkMtpCfg fits in INK_MTP_CFG_ADDR");

struct alignas(64) InkMtpDesc {
    uint32_t count;              // COMMIT_CONV: U users; MTP_CTX: N<=32 rows; MTP_DRAFT: U=1..4 users
    uint32_t steps;              // MTP_DRAFT: 1..7 Markov steps (K_draft)
    uint32_t flags;              // MTP_CTX: bit0 = use INK_DSCR_MTP_LAST_F instead of MTP_TAPS
    uint32_t pad0;
    uint32_t slot_id[INK_MAX_M32];
    uint32_t pos[INK_MAX_M32];
    uint32_t src_row[INK_MAX_M32]; // COMMIT_CONV / MTP_CTX: row index in MTP_TAPS / CONV_SNAP
    uint32_t anchor_id[8];         // MTP_DRAFT: anchor token id per user u=0..U-1
    // Outputs written by Core 0 (MTP_DRAFT: drafts[u][0..steps-1])
    uint32_t drafts[8][8];
};

struct alignas(64) InkLayerDesc {
    // Attention projections (bank-major strip-packed)
    uint32_t wq_dram;        // [3072, 2304] BFP4_NT (24 spb, q_scale folded)
    uint32_t wgate_dram;     // [3072, 2304] BFP4_NT (24 spb)
    uint32_t wk_dram;        // [1024, 2304] BFP8 (8 spb)
    uint32_t wv_dram;        // [1024, 2304] BFP8 (8 spb)
    uint32_t wo_dram;        // [2304, 3072] BFP8 (18 spb)
    uint32_t wr_sink_dram;   // [512, 2304]  BFP8 (4 spb: 384 r + 24 sink)
    uint32_t rel_proj_dram;  // [16, 1024]   BF16 (32 KiB, ch 0 / replicated)

    // K/V short convs
    uint32_t k_sconv_dram;      // [4, 1024] FP32 (bank-striped: [4, 128] per bank)
    uint32_t v_sconv_dram;      // [4, 1024] FP32 (bank-striped: [4, 128] per bank)
    uint32_t k_sconv_proj_dram; // [32, 2304] FP32 (full layers only, else 0)
    uint32_t v_sconv_proj_dram; // [32, 2304] FP32 (full layers only, else 0)

    // Glue: attn-res queries, norms, post-attn/post-MLP convs
    uint32_t attn_res_q_dram; // [1 or 3, 2304] FP32 (0 for layer 0; bank-striped [nq, 288])
    uint32_t mlp_res_q_dram;  // [2304] FP32 (bank-striped [288])
    uint32_t norm0_dram;      // SWA: attn_norm [2304] BF16; Full: q_norm [2304] BF16 (bank-striped)
    uint32_t norm1_dram;      // Full: k_norm [2304] BF16 (else 0)
    uint32_t norm2_dram;      // Full: v_norm [2304] BF16 (else 0)
    uint32_t mlp_norm_dram;   // [2304] BF16 (bank-striped)
    uint32_t attn_sconv_dram; // [4, 2304] FP32 (bank-striped [4, 288])
    uint32_t mlp_sconv_dram;  // [4, 2304] FP32 (bank-striped [4, 288])

    // Loop message gates (layers 6..17, 4 kinds: 0=q, 1=k, 2=v, 3=mlp; 0 for non-loop)
    uint32_t ctrl_down_dram[4];   // [128, 2304] BF16_T (1 spb: 64 down_x + 64 down_m)
    uint32_t ctrl_forget_dram[4]; // [2304, 64]  BF16_T (18 spb)
    uint32_t ctrl_gain_dram[4];   // [2304, 64]  BF16_T (18 spb)

    // MoE
    uint32_t router_dram;      // [128, 2304] BF16_T (1 spb)
    uint32_t router_bias_dram; // [128] FP32 (ch 0)
    uint32_t moe_f13_dram;     // [128] FP32 (ch 0)
    uint32_t moe_f2_dram;      // [128] FP32 (ch 0)
    uint32_t moe_gu_dram;      // [128, 2304, 2304] BFP4_NT (18 spb/expert)
    uint32_t moe_dn_dram;      // [128, 2304, 1152] BFP4_NT (18 spb/expert)
    uint32_t moe_gu_exp_stride; // 18 * 2304 * 9 = 373,248 B/bank/expert
    uint32_t moe_dn_exp_stride; // 18 * 1152 * 9 = 186,624 B/bank/expert

    uint32_t is_full;
    uint32_t is_loop;
    uint32_t is_boundary;
    uint32_t pad[3];
};
static_assert(sizeof(InkLayerDesc) == 192);

struct alignas(64) InkDecCfg {
    uint32_t core_rank;       // 0..num_cores-1
    uint32_t num_cores;
    uint32_t is_silicon;
    uint32_t my_noc0;
    uint32_t my_noc1;
    uint32_t core0_noc0;
    uint32_t dram_bank;       // 0..7
    uint32_t bank_sub;        // 0..bank_workers-1
    uint32_t bank_workers;    // 15
    uint32_t dram_noc0;
    uint32_t dram_noc1;

    uint32_t num_layers;
    uint32_t max_kv_blocks;
    uint32_t max_slots;
    uint32_t full_kv_base;    // per-bank DRAM base of full paged KV pool
    uint32_t swa_kv_base;     // per-bank DRAM base of SWA KV rings
    uint32_t conv_state_base; // per-bank DRAM base of conv states (KV + hidden)
    uint32_t scratch_dram_addr;

    uint32_t final_norm_dram;    // [2304] BF16 (bank-striped: 288 BF16/bank)
    uint32_t output_res_q_dram;  // [2304] FP32 (bank-striped: 288 FP32/bank)
    uint32_t msg_queries_dram;   // [48, 2304] FP32 (bank-striped: [48, 288] FP32/bank)
    uint32_t lmhead_dram;        // [200064, 2304] BFP8 (1563 spb)

    uint32_t num_rects;
    uint32_t rects[8][4];        // disjoint column-run rectangles [x0, y0, x1, y1]
    uint32_t dram_ch_noc0[8];
    uint32_t dram_ch_noc1[8];
    uint32_t all_coords[INK_MAX_CORES];
};
static_assert(sizeof(InkDecCfg) <= 2048u, "InkDecCfg fits in 2 KiB");

struct alignas(64) InkDecCmd {
    volatile uint32_t seq;
    volatile uint32_t cmd;
    uint32_t M;
    uint32_t flags;           // bit0: write_logits, bit1: skip_lmhead, bit2: dump_app_hidden
    uint32_t slot_id[INK_MAX_M];
    uint32_t pos[INK_MAX_M];
    uint32_t pad0[4];

    volatile uint32_t done_seq;
    volatile uint32_t status;
    uint32_t argmax_id[INK_MAX_M];
    float argmax_val[INK_MAX_M];
    uint32_t cycles_total;
    uint32_t cycles_attn;
    uint32_t cycles_moe_gu;
    uint32_t cycles_moe_dn;
    uint32_t cycles_glue;
    uint32_t cycles_lmh;
    uint32_t cycles_misc;
    uint32_t pad1[3];
};

struct alignas(64) InkSyncGo {
    volatile uint32_t seq;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t top_idx[INK_TOP_K];
    float top_w[INK_TOP_K];     // route_weight * f2[e]
    float top_f13[INK_TOP_K];   // f13[e]
    float scalars[16];
};

struct InkMailbox {
    volatile uint32_t heartbeat[5];
    volatile uint32_t go;
    volatile uint32_t cpu_go;    // Dedicated doorbell for NCRISC (CPU_PAR & STOP only; never raced by MVMUL/SFPU!)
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
    uint32_t pack_l1_acc;
    uint32_t x_pass_n;           // 1..4 for MVMUL_MT multi-pass weight reuse (0 -> fallback to vec_src0?2:1)
    uint32_t x_pass_addrs[4];    // L1 bases for pass 0..3 when x_pass_n > 0
    volatile uint32_t sem_init_done;
    volatile uint32_t w_ready;
    volatile uint32_t w_free;
    volatile uint32_t out_ready;

    // Async NCRISC helper mailbox (runs concurrently with TRISC0/1/2 MVMUL_MT!)
    volatile uint32_t nc_go;
    volatile uint32_t nc_done;
    uint32_t nc_cmd;
    uint32_t nc_src;
    uint32_t nc_src2;
    uint32_t nc_src3;
    uint32_t nc_src4;
    uint32_t nc_dst;
    uint32_t nc_cnt;
    uint32_t nc_src_stride_u32;
    uint32_t nc_dst_stride_u32;
    uint32_t nc_k_tiles;
    uint32_t nc_row_off[24]; // bits[31:30]: pass 0..3 (nc_src..nc_src4), bits[29:0]: u32 offset within tile
};
static_assert(sizeof(InkMailbox) <= 1024u, "InkMailbox fits in 1 KiB");
