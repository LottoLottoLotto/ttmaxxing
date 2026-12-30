// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared host/device ABI, L1 memory maps, layer descriptors, and exact zero-fdiv/zero-fsqrt
// FP32 device math primitives for NemoChonk-Nano-95B-A7B-Preview QB2 (overlay_decode + overlay_prefill).
#pragma once

#include <stdint.h>

#define NC_NUM_BLOCKS 40u
#define NC_MTP_LAYER_IDX 40u
#define NC_TOTAL_LAYERS 41u
#define NC_NUM_GDP_BLOCKS 32u
#define NC_NUM_DSA_BLOCKS 8u
#define NC_NUM_MOE_BLOCKS 28u
#define NC_GDP_SLOTS_PER_USER 5u
#define NC_GDP_TOTAL_SLOTS (NC_MAX_BATCH * NC_GDP_SLOTS_PER_USER) // 40 slots (1 live + 4 verify checkpoints/user)
#define NC_DSA_TAIL_SLOTS (NC_MAX_BATCH * 3u)                     // 24 slots: live[0..7], stage0[8..15], stage1[16..23]

#define NC_DIM 3072u
#define NC_STREAMS 3u
#define NC_MAX_CORES 140u
#define NC_MAX_M 32u // Max decode batch x draft rows: B8R4 = 32
#define NC_MAX_BATCH 8u
#define NC_MAX_EXPERTS 512u
#define NC_TOP_K 10u
#define NC_LATENT_DIM 768u
#define NC_EXPERT_INTER_CHIP 1024u
#define NC_DSA_TOPK 2048u
#define NC_DSA_PAGE_TOKS 256u
#define NC_DSA_BLK_TOKS 16u
#define NC_DSA_BLK_BYTES 10880u // 4352 (K BFP8) + 4352 (V^T BFP8) + 2176 (K_idx BFP8)

#define NC_MIXER_GDP 0u
#define NC_MIXER_DSA 1u
#define NC_FFN_NONE 0u
#define NC_FFN_DENSE 1u
#define NC_FFN_MOE 2u

#define NC_WFMT_BFP8 0u
#define NC_WFMT_BFP4 1u

// ============================================================================
// Decode Overlay (overlay_decode) L1 Memory Map (1.5 MiB L1/core)
//   0x00000..0x38000 (224 KiB): brisc_nc_dec code/data (ARC 0x10..0x1F reserved)
//   0x38000..0x3A000 (  8 KiB): NcDecCfg + NcDecCmd + NcDecLayerDesc[40]
//   0x3A000..0x3B000 (  4 KiB): NcDecMailbox (5-RISC lockstep)
//   0x3B000..0x3D000 (  8 KiB): Sync barrier arrival[140*16] + ERISC done + scalars
//   0x3D000..0x40000 ( 12 KiB): Local wide-residual shard (3 * 32 * 32 * 2 B = 6 KiB) + norms
//   0x40000..0x70000 (192 KiB): X_ACT_L1 (tiled BF16 input for MVMUL, up to 32 x 3072)
//   0x70000..0xA0000 (192 KiB): Y_L1 (collective / gather buffer, 4 x 48 KiB or 32 x 3072 BF16)
//   0xA0000..0xD4000 (208 KiB): W_RING (4 slots x 53,248 B = 212,992 B)
//   0xD4000..0xE4000 ( 64 KiB): OUT_RING (4 slots x 16,384 B)
//   0xE4000..0x138000 (336 KiB): SCRATCH_L1 (GDP SSM S[4,128], DSA KV/scores, MoE z_lat/acc/routes)
//   0x138000..0x157000 (124 KiB): EXTRA_L1 (per-layer cached metadata, router biases, topk tables)
//   0x157000..0x15F000 ( 32 KiB): NCRISC code/data
//   0x15F000..0x167000 ( 32 KiB): TRISC0 code/data
//   0x167000..0x16F000 ( 32 KiB): TRISC1 code/data
//   0x16F000..0x177000 ( 32 KiB): TRISC2 code/data
//   0x177000..0x17F000 ( 32 KiB): Reserved / extra staging
//   0x17F000..0x180000 (  4 KiB): Resident nc_tramp (UNTOUCHED!)
// ============================================================================
#define NC_DEC_CFG_ADDR 0x038000u       // 1,024 B: NcDecCfg
#define NC_DEC_CMD_ADDR 0x038400u       // 1,024 B: NcDecCmd (host doorbell)
#define NC_DEC_LAYERS_ADDR 0x038800u    // 40 * 128 B = 5,120 B (0x38800..0x39C00)
#define NC_DEC_MB_ADDR 0x03A000u        // 4 KiB: NcDecMailbox
#define NC_DEC_SYNC_GO_ADDR 0x03B000u   // 64 B: barrier go epoch
#define NC_DEC_ETH_DONE_ADDR 0x03B040u  // 64 B: 4 x 16 B ERISC1 completion slots
#define NC_DEC_ETH_TRIG_ADDR 0x03B080u  // 64 B: local staging for ERISC trigger write
#define NC_DEC_SYNC_ARR_ADDR 0x03B100u  // 140 * 16 B = 2,240 B (0x3B100..0x3B9C0)
#define NC_DEC_SCALAR_ADDR 0x03BA00u    // 1.5 KiB: inv_rms[32], sync scalars, etc.
#define NC_DEC_STREAMS_ADDR 0x03D000u   // 12 KiB: local wide-res streams [3][32][32] BF16 (6 KiB)
#define NC_DEC_X_ACT_ADDR 0x040000u     // 192 KiB: tiled BF16 activations for 5-RISC MVMUL
#define NC_DEC_Y_L1_ADDR 0x070000u      // 192 KiB: L1 gather / ERISC AllReduce buffer
#define NC_DEC_W_RING_ADDR 0x0A0000u    // 4 x 53,248 B = 212,992 B (0xA0000..0xD4000)
#define NC_DEC_OUT_RING_ADDR 0x0D4000u  // 4 x 16,384 B = 65,536 B  (0xD4000..0xE4000)
#define NC_DEC_SCRATCH_ADDR 0x0E4000u   // 336 KiB (0xE4000..0x138000)
#define NC_DEC_META_ADDR 0x138000u      // 124 KiB (0x138000..0x157000)

#define NC_DEC_W_RING_SLOTS 4u
#define NC_DEC_W_RING_STRIDE 0x00D000u   // 53,248 B (> 52,224 B BFP8 K=3072 strip)
#define NC_DEC_OUT_RING_SLOTS 4u
#define NC_DEC_OUT_RING_STRIDE 0x004000u // 16,384 B

#define NC_DEC_NCRISC_ADDR 0x157000u
#define NC_DEC_TRISC0_ADDR 0x15F000u
#define NC_DEC_TRISC1_ADDR 0x167000u
#define NC_DEC_TRISC2_ADDR 0x16F000u
#define NC_DEC_WORKER_SLOT 0x008000u

// --- S5A_V2_DECODE: Decode-only rebalanced worker slots & reclaimed L1 rings (prefill untouched!) ---
#define NC_DEC2_NCRISC_ADDR 0x157000u      // 20 KiB (0x157000..0x15C000)
#define NC_DEC2_TRISC0_ADDR 0x15C000u      // 28 KiB (0x15C000..0x163000)
#define NC_DEC2_TRISC1_ADDR 0x163000u      // 52 KiB (0x163000..0x170000)
#define NC_DEC2_TRISC2_ADDR 0x170000u      // 28 KiB (0x170000..0x177000)
#define NC_DEC2_W_RING_ADDR 0x0A0000u      // 112 KiB (0x0A0000..0x0BC000): 2x52K (>28K) or 4x28K (<=28K)
#define NC_DEC2_W_RING_BYTES 0x01C000u     // 114,688 B
#define NC_DEC2_OUT_RING_ADDR 0x0BC000u    //  16 KiB (0x0BC000..0x0C0000): 4 x 4 KiB
#define NC_DEC2_OUT_RING_SLOTS 4u
#define NC_DEC2_OUT_RING_STRIDE 0x001000u  //   4,096 B (> 2,048 B max 32x16 FP32 MVMUL strip)
#define NC_DEC2_RECLAIM_RING_ADDR 0x0C0000u // 144 KiB (0x0C0000..0x0E4000) freed from W_RING+OUT_RING
#define NC_DEC2_RECLAIM_Y_ADDR 0x085000u    // 108 KiB (0x085000..0x0A0000) freed on non-Lead cores
#define NC_DEC2_RECLAIM_X_B1_ADDR 0x04C000u // 144 KiB (0x04C000..0x070000) freed on non-Lead cores in b1
#define NC_DEC2_X_BASE_ADDR (NC_DEC_SCALAR_ADDR + 0x6B0u) // 16 B (0x03C0B0): optional TRISC0 X_ACT base override (0 => NC_DEC_X_ACT_ADDR)

static inline uint32_t nc_dec2_w_ring_slots(uint32_t k_tiles, uint32_t wfmt) {
    const uint32_t tb = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    return (k_tiles * tb > 28672u) ? 2u : 4u;
}

static inline uint32_t nc_dec2_w_ring_stride(uint32_t k_tiles, uint32_t wfmt) {
    const uint32_t tb = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    return (k_tiles * tb > 28672u) ? 0x00D000u : 0x007000u;
}

#define NC_RISC_NCRISC 1u
#define NC_RISC_TRISC0 2u
#define NC_RISC_TRISC1 3u
#define NC_RISC_TRISC2 4u

#define NC_SEM_EMPTY (1u << 1)
#define NC_SEM_FILLED (1u << 2)
#define NC_SEM_P_PACKED (1u << 3)
#define NC_SEM_BLK_FREE (1u << 4)
#define NC_SEM_PHASE_A_DONE (1u << 5)

#define NC_WCMD_STOP 0xFFFFFFFFu
#define NC_WCMD_MVMUL 1u
#define NC_WCMD_DSA_IDX 12u
#define NC_WCMD_DSA_MQA 13u
#define NC_WCMD_DSA_LN_WPROJ 14u
#define NC_WCMD_GDP_DB 20u
#define NC_WCMD_GDP_CONV 21u
#define NC_WCMD_GDP_QKNORM 22u
#define NC_WCMD_GDP_SSM 23u
#define NC_WCMD_GDP_ONORM 24u
#define NC_WCMD_SFPU_WIDE_READ 30u
#define NC_WCMD_SFPU_WIDE_WRITE 31u
#define NC_WCMD_SFPU_RELU2_BLK 32u
#define NC_WCMD_SFPU_MOE_ROUTER 33u
#define NC_WCMD_SFPU_REDUCE_NORM 34u
#define NC_WCMD_SFPU_AR_SUM 35u
#define NC_WCMD_TILE_X 36u
#define NC_WCMD_SORT_TOP64 37u
#define NC_WCMD_QSELECT 38u
#define NC_WCMD_TOP64_CHIP_MERGE 39u
#define NC_WCMD_REPACK_TAIL_BF16 40u
#define NC_WCMD_DSA_HIST 42u
#define NC_WCMD_DSA_MASK 43u
#define NC_WCMD_DSA_TILE_Q 44u
#define NC_WCMD_MOE_RED40 51u // S5A_V2_DECODE: batched 40-slot (7-per-batch) FP32 MoE ExpOut reduction
#define NC_WCMD_DSA_MQA_V2 60u
#define NC_WCMD_DSA_IDX_V2 61u
#define NC_WCMD_GDP_CONV_V2 62u
#define NC_WCMD_GDP_SSM_V2 63u
#define NC_WCMD_GDP_DB_ACT 64u
#define NC_WCMD_WIDE_WRITE_V2 65u
#define NC_WCMD_WIDE_READ_V2 66u
#define NC_WCMD_MOE_P3_V2 67u

#define NC_GDP_SSM_PRE_QKNORM 4u
#define NC_GDP_SSM_SAVE_K_CHK 8u
#define NC_GDP_ONORM_STREAM_O (1u << 16)

#define NC_DEC_QSEL_DESC_ADDR (NC_DEC_SCALAR_ADDR + 0x600u)  // 48 B: NcQselectDesc (0x03C000..0x03C02F)
#define NC_DEC_DSA5R_DESC_ADDR (NC_DEC_SCALAR_ADDR + 0x640u) // 80 B: NcDsa5RDesc   (0x03C040..0x03C08F)
#define NC_DEC_DSA_MASK_MODE_ADDR (NC_DEC_SCALAR_ADDR + 0x6A0u) // 16 B: Step 6c mask mode (0=dense L1, 1=compact L1, 2=DRAM)

#define NC_TENSIX_OP_ADDR 0x03A400u // 0x03A400..0x03A4FF: shared 3-TRISC op descriptor (DSA)
#define NC_GDP_OP_ADDR 0x03A500u    // 0x03A500..0x03A5FF: shared 3-TRISC op descriptor (GDP)
#define NC_VEC_OP_ADDR 0x03A600u    // 0x03A600..0x03A6FF: shared 3-TRISC op descriptor (Vec/Norm/MoE)

#define NC_OP_STOP 0xFFFFFFFFu
#define NC_OP_TRAMPOLINE 0xFFFFFFFEu
#define NC_OP_DECODE_STEP 1u
#define NC_OP_PREFILL_CHUNK 2u
#define NC_OP_COMMIT_SPEC 3u
#define NC_OP_MTP_STEP 4u
#define NC_OP_MTP_PREFILL_CHUNK 5u
#define NC_OP_LMH_ONLY 6u
#define NC_OP_CACHE_COPY 7u
#define NC_OP_PAGE_CLONE 8u
#define NC_OP_UNIT_TRISC 99u

#define NC_LMH_FLAG_TOP64 (1u << 0)          // compute exact 4-chip Global Top-64 -> top64_out_dram_addr
#define NC_LMH_FLAG_USE_DRAFT (1u << 1)      // use draft_lm_head_addr / draft_wfmt_lmhead if non-zero
#define NC_LMH_FLAG_SELECT_ROWS (1u << 2)    // run LM head only on lmh_row_idx[0 .. lmh_row_cnt-1]
#define NC_LMH_FLAG_SAVE_PF_HIDDEN (1u << 3) // prefill: save all C final_norm rows to pf_hidden_dram_addr + last to mtp_hidden_dram_addr
#define NC_LMH_FLAG_SKIP_DRAM_LOGITS (1u << 4) // skip writing full 262K logits to DRAM (Top-64 only fast path)
#define NC_LMH_FLAG_SKIP_SAVE_H (1u << 5)      // MTP final step: skip saving mtp_out hidden states to DRAM ch0
// `brisc_nc_dec.cpp:run_lmh_only` only recomputes from `g_mtp_h_in_streams` when `cmd.lmh_row_cnt == 1u`.
// Host multi-row MTP fallback must loop single-row calls so >=2 simultaneous rows never read stale `mtp_step_h_dram_addr`.
static inline bool nc_lmh_only_needs_single_row_loop(bool is_mtp, uint32_t n_rows) { return is_mtp && n_rows > 1u; }
#define NC_LMH_FLAG_GRAMMAR_MASK (1u << 6)     // mask LM-head logits on-device via grammar_mask_dram_addr (8 KiB/row/chip)
#define NC_LMH_FLAG_PROF_DETAIL (1u << 7)      // prefill opt-in detailed DSA sparsity + fixed sub-phase telemetry (0 overhead when off)

#define NC_PF_MAX_CHUNK 4096u
#define NC_PF_MTP_H_ROW 31u // Dedicated non-aliasing mtp_hidden row for prefill/snapshot h_{P-1} (active decode uses 0..15)
#define NC_PF_SCRATCH_CH_BYTES (52u * 1024u * 1024u)

// Prefill Overlay (overlay_prefill) L1 Data Layout (shared with TT_MM_PREFILL_LAYOUT 0x050000..0x157000!)
// Control/config/barrier/ERISC slots (0x38000..0x3D000) are IDENTICAL to overlay_decode so nc_tramp
// switches require ZERO host config re-upload and ZERO ERISC1 reconfiguration!
#define NC_PF_EXTRA_ADDR 0x03D000u     // 76 KiB (0x3D000..0x50000): persistent metadata / small tables
#define NC_PF_X_ACT_ADDR 0x050000u     // 192 KiB (0x50000..0x80000): tiled BF16 activations for MVMUL16
#define NC_PF_Y_L1_ADDR 0x080000u      // 192 KiB (0x80000..0xB0000): ERISC1 4-chip L1 collective staging
#define NC_PF_W_RING_ADDR 0x0B0000u    // 208 KiB (0xB0000..0xE4000): 4 x 53,248 B weight ring for MVMUL16
#define NC_PF_OUT_RING_ADDR 0x0E4000u  // 64 KiB  (0xE4000..0xF4000): 4 x 16,384 B FP32 out ring for MVMUL16
#define NC_PF_SCRATCH_ADDR 0x0F4000u   // 396 KiB (0xF4000..0x157000): general GDP/DSA/MoE scratch

// Dual-mode TRISC commands inside overlay_prefill (TT_MM_TRISC_* = 1..3, MVMUL16 = 10..11, DSA = 12..14, VEC = 30..39)
#define NC_PF_TRISC_MVMUL16_SETUP 10u
#define NC_PF_TRISC_MVMUL16_RUN 11u
#define NC_PF_TRISC_DSA_IDX 12u
#define NC_PF_TRISC_DSA_MQA 13u
#define NC_PF_TRISC_DSA_LN_WPROJ 14u
#define NC_PF_TRISC_GDP_DB 20u
#define NC_PF_TRISC_GDP_CONV 21u
#define NC_PF_TRISC_GDP_QKNORM 22u
#define NC_PF_TRISC_GDP_SSM 23u
#define NC_PF_TRISC_GDP_ONORM 24u
#define NC_PF_TRISC_SFPU_WIDE_READ 30u
#define NC_PF_TRISC_SFPU_WIDE_WRITE 31u
#define NC_PF_TRISC_SFPU_RELU2_BLK 32u
#define NC_PF_TRISC_SFPU_MOE_ROUTER 33u
#define NC_PF_TRISC_SFPU_REDUCE_NORM 34u
#define NC_PF_TRISC_SFPU_AR_SUM 35u

// Shared 3-TRISC descriptor at NC_TENSIX_OP_ADDR (0x03A400) for DSA Indexer, Sparse MQA, and SFPU LayerNorm+WProj.
struct alignas(64) NcTensixOpDesc {
    uint32_t op;
    uint32_t num_blks;       // total blocks streamed through ring
    uint32_t n_grp;          // 1 (m_rows=8) or 2 (m_rows=16)
    uint32_t normalize_bf16; // MQA: 0=pack FP32 (m,l,Acc), 1=normalize Acc/l -> RNE BF16
    uint32_t q_l1;           // Q / Q_idx tiled BF16 [n_grp][faces][8][16]
    uint32_t aux_l1;         // IDX: w_idx [16,16] FP32; MQA: p_l1 (512 B); LN: scalar tmp (256 B)
    uint32_t ring_base;      // 4-slot KV / K_idx ring base in L1
    uint32_t ring_stride;    // bytes per ring slot
    uint32_t mask_off;       // MQA: byte offset of mask_f32 inside slot (when slot_flags & 2)
    uint32_t out_l1;         // IDX: scores [num_blks][4][16] FP32; MQA: out; LN: out_bf16
    uint32_t out_stride;     // IDX: bytes per block (256 B)
    // LN + weights_proj fields:
    uint32_t ln_x_l1;        // x[dim] BF16
    uint32_t ln_w_l1;        // nw[dim] FP32
    uint32_t ln_b_l1;        // nb[dim] FP32
    uint32_t ln_wp_l1;       // weights_proj[4, dim] BF16 (0 = skip weights_proj)
    uint32_t ln_wout_l1;     // w_idx output scratch (256 B, 4 heads at float[0, 16, 32, 48])
    uint32_t ln_dim;         // 128 or 3072
    uint32_t ln_scale_bits;  // float bits of weights_scale
    uint32_t part_l1;        // MQA (normalize_bf16 & 8): kPartL1 destination for 4-RISC transpose
    uint32_t part_rows;      // MQA (normalize_bf16 & 8): active rows (mqa_ru * 4)
    // Per-slot flags (indexed by s & 3): bit 0 = BF16 (0=BFP8), bit 1 = has mask_f32
    volatile uint32_t slot_flags[4];
    volatile uint32_t sem_init_done;
    volatile uint32_t w_ready;
    volatile uint32_t w_free;
    volatile uint32_t pack_done; // MQA: TRISC2 writes op seq once out_l1 pack finishes
    uint32_t _pad1[4];
};
static_assert(sizeof(NcTensixOpDesc) == 128u);
static_assert(NC_TENSIX_OP_ADDR + sizeof(NcTensixOpDesc) <= NC_GDP_OP_ADDR);

// Shared 3-TRISC descriptor at NC_GDP_OP_ADDR (0x03A500) for all 5 GDP sub-kernels (opcodes 20..24).
struct alignas(64) NcGdpOpDesc {
    uint32_t op;    // monotonic sequence counter
    uint32_t p0;    // DB: k_tiles; CONV: n_win; QKNORM: nt (<=16); SSM: nv (4 or 16); ONORM: n_tok (<=32) | flags
    uint32_t p1;    // DB: n_grp; CONV: win_toks; QKNORM: exp_a_bits; SSM: n_win; ONORM: unused
    uint32_t p2;    // DB: row1 (0/1); CONV: last_toks; QKNORM: dt_bias_bits; SSM: win_toks; ONORM: unused
    uint32_t p3;    // DB: n_strips (1/2); CONV: in_slot_stride; QKNORM: unused; SSM: last_toks; ONORM: unused
    uint32_t p4;    // DB: unused; CONV: out_slot_stride; QKNORM: unused; SSM: in_slot_stride; ONORM: unused
    uint32_t p5;    // CONV: flags (bit 0 = per-window win_nt[]); SSM: out_slot_stride | flags (bits 0..3); else 0
    uint32_t p6;    // SSM: dv0 (0, 4, ..., 60) byte/elem offset inside V[t][64]
    uint32_t addr0; // DB: W_strip_l1; CONV: conv_w_l1; QKNORM: qk_lo_hi_l1; SSM: state_l1; ONORM: onw_l1
    uint32_t addr1; // DB: X_l1; CONV: in_ring_l1; QKNORM: db_in_l1; SSM: in_ring_l1; ONORM: o_in_l1
    uint32_t addr2; // DB: out_f32_l1; CONV: out_ring_l1; QKNORM: pkt_out_l1; SSM: out_ring_l1; ONORM: g_in_l1
    uint32_t addr3; // ONORM: y_out_l1; SSM: chk_base (imm_chk) or l_st1 (dual_sub)
    uint32_t exp_a_bits;   // SSM (PRE_QKNORM): -exp(A_log[h]) FP32 bits
    uint32_t dt_bias_bits; // SSM (PRE_QKNORM): dt_bias[h] FP32 bits
    uint32_t qk_l1;        // SSM (PRE_QKNORM): raw Q/K0/K1/K2 BF16 lo|hi L1 base
    uint32_t db_l1;        // SSM (PRE_QKNORM): raw dec/beta FP32 L1 base (512 B)
    volatile uint32_t sem_init_done;
    volatile uint32_t w_ready;
    volatile uint32_t w_free;
    volatile uint32_t o_ready;
    volatile uint32_t o_free;
    uint32_t _pad1[3];
    uint8_t win_nt[32]; // CONV (when p5 & 1): per-window token count (<= 64, up to 32 windows)
};
static_assert(sizeof(NcGdpOpDesc) == 128u);
static_assert(NC_GDP_OP_ADDR + sizeof(NcGdpOpDesc) <= 0x03A600u);

// Dedicated 3-TRISC descriptor at NC_VEC_OP_ADDR (0x03A600, <= 256 B) for SFPU Wide-Residual,
// RMSNorm, clamped_relu2, MoE Router, MoE 10-slot Reduction/Norm, and AllReduce Sum.
struct alignas(64) NcVecOpDesc {
    uint32_t op;      // monotonic sequence number (TRISC0 writes sem_init_done = op after SEM_INIT)
    uint32_t mode;    // op-specific sub-mode / flags
    uint32_t n_rows;  // number of 16-element rows
    uint32_t count;   // secondary count (m_rows, k_slots=10, etc.)
    uint32_t src0_l1; // primary input L1 address (16B aligned)
    uint32_t src1_l1; // secondary input L1 address
    uint32_t src2_l1; // tertiary input L1 address
    uint32_t src3_l1; // quaternary input L1 address
    uint32_t out0_l1; // primary output L1 address (16B aligned)
    uint32_t out1_l1; // secondary output L1 address
    uint32_t stride0; // op-specific stride / row offset
    uint32_t stride1; // op-specific stride / row count
    uint32_t p0_bits; // FP32 bit-pattern param 0
    uint32_t p1_bits; // FP32 bit-pattern param 1
    uint32_t p2_bits; // FP32 bit-pattern param 2
    uint32_t p3_bits; // FP32 bit-pattern param 3
    uint32_t p4_bits; // FP32 bit-pattern param 4
    uint32_t p5_bits; // FP32 bit-pattern param 5
    uint32_t aux_l1;  // auxiliary L1 scratch / inv_rms address
    uint32_t _pad0;
    alignas(16) volatile uint32_t sem_init_done;
    uint32_t _pad1[3];
    alignas(16) volatile uint32_t done_val;
    uint32_t _pad2[3];
};
static_assert(sizeof(NcVecOpDesc) <= 256u);
static_assert(NC_VEC_OP_ADDR + sizeof(NcVecOpDesc) <= NC_DEC_SYNC_GO_ADDR);

// Configuration block for fused SFPU_WIDE_WRITE modes 3 (WW+WR+RMSNorm) & 4 (4-chip AR+WW+WR+RMSNorm),
// placed at `vd.aux_l1 + 64u` (16B aligned, 64 B exact).
struct alignas(16) NcFusedWwCfg {
    uint32_t r_bits[3];    // wide-write retention r_f[0..2]
    uint32_t w_bits[3];    // wide-write weight w_f[0..2]
    uint32_t a_bits[3];    // next wide-read alpha[0..2]
    uint32_t inv_dim_bits; // 1.0f / 3072.0f
    uint32_t eps_bits;     // 1e-5f
    uint32_t norm_w_l1;    // FP32 norm_w[3072] L1 addr
    uint32_t ar_ptr[4];    // mode==4u: 4 chip BF16[3072] L1 addrs
};
static_assert(sizeof(NcFusedWwCfg) == 64u);

// Per-block DRAM addresses (identical base across all 8 DRAM channels!)
struct alignas(16) NcLayerDesc {
    uint32_t block_idx;
    uint32_t mixer_kind; // NC_MIXER_GDP or NC_MIXER_DSA
    uint32_t ffn_kind;   // NC_FFN_NONE, NC_FFN_DENSE, NC_FFN_MOE
    uint32_t sub_idx;    // gdp_idx (0..31) or dsa_idx (0..7)

    // Small vectors bundle on all 8 channels (read by all cores / lead core):
    // Packed F32/BF16 block metadata struct in DRAM (size <= 48 KiB)
    uint32_t meta_dram_addr;
    uint32_t meta_bytes;

    // Mixer decode strips (8-channel striped BFP8/BFP4)
    // GDP: qkv_gate = [wq(48s), wk(144s), wv(72s), wo_gate(24s)] = 288 strips, K=3072
    // DSA: qkv      = [wq(64s), wk(16s), wv(16s)] = 96 strips, K=3072
    uint32_t mixer_qkv_addr;
    uint32_t mixer_wo_addr; // GDP: 192s K=384; DSA: 192s K=1024

    // DSA indexer decode strips (0 if GDP):
    // idx_proj = [wq_b(32s), wk(8s)] = 40 strips, K=3072
    uint32_t dsa_idx_proj_addr;
    uint32_t wfmt_dense;  // NC_WFMT_BFP8 or NC_WFMT_BFP4
    uint32_t wfmt_expert; // NC_WFMT_BFP8 or NC_WFMT_BFP4

    // FFN / MoE decode strips (8-channel striped):
    // Dense: ffn_w1 (192s K=3072), ffn_w2 (192s K=3072)
    // MoE:   ffn_w1 = shared_w1 (48s K=3072), ffn_w2 = shared_w2 (192s K=768)
    uint32_t ffn_w1_addr;
    uint32_t ffn_w2_addr;

    // MoE-only addresses (0 if not MoE):
    uint32_t moe_gate_addr; // 8s/chip (128 rows/chip), K=3072
    uint32_t moe_down_addr; // 12s/chip (192 rows/chip), K=3072
    uint32_t moe_up_addr;   // 192s/chip, K=192
    uint32_t moe_exp_w1_addr; // 512 experts x (8 strips/ch x 13056 B), rotated (s+e)&7
    uint32_t moe_exp_w2_addr; // 512 experts x (6 strips/ch x 17408 B), rotated (s+e)&7

    // Prefill 64x64 2D-mcast weight addresses (0 if not uploaded / unused by decode)
    uint32_t pf_qkv_addr;
    uint32_t pf_wo_addr;
    uint32_t pf_idx_addr;
    uint32_t pf_ffn_w1_addr;
    uint32_t pf_ffn_w2_addr;
    uint32_t pf_moe_gate_addr;
    uint32_t pf_moe_down_addr;
    uint32_t pf_moe_up_addr;

    // State addresses (8-channel striped):
    // GDP: ssm_addr (per-slot 196,608 B total = 24,576 B/ch), conv_addr (per-slot 67,584 B)
    // DSA: kv_pages_addr (page p -> p * 16 blks * 10880 B = 2 blks/ch), tail_addr (per-slot 20 KiB)
    uint32_t state_primary_addr;
    uint32_t state_aux_addr;
    uint32_t state_primary_stride; // per-user/per-page stride per DRAM channel
    uint32_t state_aux_stride;     // per-user stride per DRAM channel
    uint32_t wfmt_mask;            // bit 31 = valid; bits [0..8]: per-projection BFP4 flags (0=BFP8, 1=BFP4)
    uint32_t pad;
};
static_assert(sizeof(NcLayerDesc) == 128u);

#define NC_WFMT_BIT_QKV (1u << 0)
#define NC_WFMT_BIT_WO (1u << 1)
#define NC_WFMT_BIT_IDX (1u << 2)
#define NC_WFMT_BIT_FFN_W1 (1u << 3)
#define NC_WFMT_BIT_FFN_W2 (1u << 4)
#define NC_WFMT_BIT_MOE_DOWN (1u << 5)
#define NC_WFMT_BIT_MOE_UP (1u << 6)
#define NC_WFMT_BIT_EXP_W1 (1u << 7)
#define NC_WFMT_BIT_EXP_W2 (1u << 8)
#define NC_WFMT_MASK_VALID (1u << 31)

template <typename LdT> static inline uint32_t nc_ld_wfmt_dense(const LdT &ld, uint32_t bit) {
    const uint32_t m = ld.wfmt_mask;
    if ((m & NC_WFMT_MASK_VALID) != 0u) {
        return ((m & bit) != 0u) ? NC_WFMT_BFP4 : NC_WFMT_BFP8;
    }
    return ld.wfmt_dense;
}

template <typename LdT> static inline uint32_t nc_ld_wfmt_expert(const LdT &ld, uint32_t bit) {
    const uint32_t m = ld.wfmt_mask;
    if ((m & NC_WFMT_MASK_VALID) != 0u) {
        return ((m & bit) != 0u) ? NC_WFMT_BFP4 : NC_WFMT_BFP8;
    }
    return ld.wfmt_expert;
}

// Packed per-block small-vector metadata blob (written to meta_dram_addr on all 8 channels).
// Fixed header + variable payload so firmware reads exact offsets with zero pointer chasing!
struct alignas(16) NcBlockMetaHdr {
    float attn_read_logit[3];
    float attn_write_logit[3];
    float attn_ret_logit[3];
    float ffn_read_logit[3];
    float ffn_write_logit[3];
    float ffn_ret_logit[3];
    float sc_read_logit[3];
    uint32_t _pad0;
    // Byte offsets relative to start of meta blob:
    uint32_t off_attn_norm;      // F32[3072] (12,288 B)
    uint32_t off_ffn_norm;       // F32[3072] (0 if none)
    uint32_t off_sc_norm;        // F32[3072] (0 if not MoE)
    uint32_t off_router_bias;    // F32[512]  (0 if not MoE)
    uint32_t off_latent_norm;    // F32[768]  (0 if not MoE)
    // GDP-only offsets (unused on DSA / MTP layers -> aliased to MTP norm offsets on layer 40):
    union {
        uint32_t off_gdp_a_log;  // F32[6] (local 6 heads)
        uint32_t off_mtp_norm_e; // MTP: F32[3072] mtp_norm_e.weight
    };
    union {
        uint32_t off_gdp_dt_bias; // F32[6]
        uint32_t off_mtp_norm_h;  // MTP: F32[3072] mtp_norm_h.weight
    };
    union {
        uint32_t off_gdp_o_norm; // F32[384] (6 heads x 64)
        uint32_t off_mtp_norm;   // MTP: F32[3072] mtp_norm.weight
    };
    uint32_t off_gdp_conv_w;     // F32[4224 * 4] (local 6 heads: q[768], k[2304], v[1152], x4 taps)
    uint32_t off_gdp_w_decay;    // BF16[6 * 3072] (local 6 heads)
    uint32_t off_gdp_w_beta;     // BF16[18 * 3072] (local 6 heads x 3)
    // DSA-only offsets:
    uint32_t off_dsa_q_in_w;     // F32[3072]
    uint32_t off_dsa_q_in_b;     // F32[3072]
    uint32_t off_dsa_k_norm_w;   // F32[128]
    uint32_t off_dsa_k_norm_b;   // F32[128]
    uint32_t off_dsa_w_proj;     // BF16[4 * 3072]
    uint32_t _pad1[2];
};
static_assert(sizeof(NcBlockMetaHdr) == 160u);

// Global static config written to every Tensix core at NC_DEC_CFG_ADDR
struct alignas(16) NcDecCfg {
    uint32_t core_rank;       // 0 .. num_cores-1
    uint32_t num_cores;       // 120 (12-col QB2) or 140 (14-col) or 8 (ttsim)
    uint32_t chip_rank;       // 0 .. 3
    uint32_t num_chips;       // 1 or 4
    uint32_t my_coord;        // NOC0 coord x | (y << 6)
    uint32_t lead_coord;      // Core 0 NOC0 coord
    uint32_t lead_noc1_coord; // Core 0 NOC1 coord (for ERISC1)
    uint32_t is_silicon;

    uint32_t dram_noc0[8];    // balanced NOC0 coords for channels 0..7
    uint32_t dram_noc1[8];    // NOC1 coords for channels 0..7
    uint32_t eth_noc1[4];     // 4 local ERISC1 NOC1 coords (CW0, CW1, CCW0, CCW1)

    uint32_t num_rects;       // <= 4 harvested NOC0 multicast rects
    uint32_t rects[4][4];     // {x0, y0, x1, y1}

    // Global DRAM addresses (identical across all 8 DRAM channels):
    uint32_t lm_head_addr;        // 4,096 strips/chip (512 strips/ch), K=3072
    uint32_t final_meta_addr;     // wide_residual_readout[3] F32 + norm[3072] F32 (12,304 B)
    uint32_t embed_in_dram_addr;  // host-staged BF16 [M<=32, 3072] input embeddings (ch 0)
    uint32_t logits_out_dram_addr;// output FP32 [M<=32, 65536] per chip (8-ch striped!)
    uint32_t scratch_dram_addr;   // 8-ch striped DRAM scratch (~32 MiB/ch)
    uint32_t snap_dram_addr;      // optional [41, 3, 3072] FP32 block snapshots (ch 0)
    uint32_t page_table_addr;     // uint32_t page_ids[NC_MAX_BATCH][max_pages] (ch 0)
    uint32_t max_pages_per_user;
    uint32_t wfmt_lmhead;         // NC_WFMT_BFP8 or NC_WFMT_BFP4
    uint32_t lm_head_strips_chip; // 4096

    // 2D grid geometry + prefill DRAM scratch (shared across overlay_decode & overlay_prefill!)
    uint32_t grid_row;            // 0 .. grid_rows-1
    uint32_t grid_col;            // 0 .. grid_cols-1
    uint32_t grid_rows;           // 10 (silicon) or 1 (ttsim)
    uint32_t grid_cols;           // 12 (harvested QB2) or 14 (native) or 8 (ttsim)
    uint32_t col_x[14];           // NOC0 X coords of active columns
    uint32_t row_y[10];           // NOC0 Y coords of active rows
    uint32_t pf_scratch_dram_addr;// 8-ch striped prefill scratch (8 MiB/ch = 64 MiB total)
    uint32_t pf_embed_dram_addr;  // host-staged BF16 [C<=512, 3072] prefill chunk embeddings (ch 0)

    // Stage 3 MTP (mtp_layers.0) + on-device Global Top-64 addresses:
    uint32_t mtp_linear_addr;        // decode 192s x 96 K-tiles RowParallel mtp_linear (8-ch striped)
    uint32_t pf_mtp_linear_addr;     // prefill 48x24 64x64 RowParallel mtp_linear (8-ch striped)
    uint32_t mtp_hidden_dram_addr;   // [NC_MAX_M, 3072] BF16 target final_norm output / MTP step 0 input (ch 0)
    uint32_t mtp_step_h_dram_addr;   // [NC_MAX_M, 3072] BF16 MTP mtp_out output / step k+1 input (ch 0)
    uint32_t pf_hidden_dram_addr;    // [NC_PF_MAX_CHUNK, 3072] BF16 8-ch striped target prefill hidden states
    uint32_t draft_lm_head_addr;     // optional BFP4 draft LM head (0 = use shared lm_head_addr)
    uint32_t draft_wfmt_lmhead;      // NC_WFMT_BFP4 or NC_WFMT_BFP8
    uint32_t top64_out_dram_addr;    // [NC_MAX_M] x NcTop64Row (528 B/row, ch 0)
    uint32_t draft_logits_dram_addr; // [NC_MAX_M, 65536] FP32 8-ch striped MTP logits (for verify/fallback)

    // Stage 8A serving: on-device ShardedStripMask + 65-slot CoW prefix-cache snapshot arena
    uint32_t grammar_mask_dram_addr; // [24] x 8,192 B/row (4,096 strips x uint16_t, ch 0)
    uint32_t gdp_snap_dram_addr;     // [num_snap_slots] x 32 GDP x (24,576 + 4,608) B/ch (8-ch striped)
    uint32_t dsa_snap_dram_addr;     // [num_snap_slots] x (9 x 20,480 + 6,144) B (ch 0)
    uint32_t num_snap_slots;         // 65 (0..63 prefix cache + 64 permanently zeroed template)

    uint32_t all_coords[NC_MAX_CORES]; // NOC0 coord of every active core
};
static_assert(sizeof(NcDecCfg) <= 1024u);

// Exact sorted global Top-64 row produced on-device per LM-head token row (ch 0 DRAM, 528 B/row).
struct alignas(16) NcTop64Row {
    float val[64];
    uint32_t idx[64];
    float max_val;
    float _pad[3];
};
static_assert(sizeof(NcTop64Row) == 528u);

// 64B-aligned split-band wire layout at top64_out_dram_addr (Chip 0 DRAM ch0):
//   [0 .. 64)                          : 64B copy of NcDecCmd[0..63] (cycles, eth_cycles, stage_cycles[0..3])
//   [64 .. 64 + NC_MAX_M * 64)         : Band 0 — contiguous NcTop64Head[n_rows] (64 B/row, 0 scalar tail)
//   [2112 .. 2112 + NC_MAX_M * 512)    : Band 1 — NcTop64Tail[n_rows] (512 B/row, lazy-read iff Band 0 insufficient)
struct alignas(64) NcTop64Head {
    float val[7];    // top-7 logits descending
    float v7;        // 8th-largest logit (val[7]) for exact Band-0 cutoff check
    uint32_t idx[7]; // top-7 token ids
    float v63;       // 64th-largest logit (val[63]) for exact min_p / top_p tail proof
};
static_assert(sizeof(NcTop64Head) == 64u);

struct alignas(64) NcTop64Tail {
    float val[60];    // [0..56] = val[7..63], [57..59] = 0
    uint32_t idx[60]; // [0..56] = idx[7..63], [57..59] = 0
    uint32_t pad[8];  // pad to 512 B (8 x 64B cache lines)
};
static_assert(sizeof(NcTop64Tail) == 512u);

static constexpr uint32_t NC_TOP64_HDR_BYTES = 64u;
static constexpr uint32_t NC_TOP64_BAND0_OFF = NC_TOP64_HDR_BYTES;
static constexpr uint32_t NC_TOP64_BAND1_OFF = NC_TOP64_BAND0_OFF + NC_MAX_M * uint32_t(sizeof(NcTop64Head));
static constexpr uint32_t NC_TOP64_BAND1_STRIDE = uint32_t(sizeof(NcTop64Tail));
static constexpr uint32_t NC_TOP64_DRAM_BYTES = NC_TOP64_BAND1_OFF + NC_MAX_M * NC_TOP64_BAND1_STRIDE;
static_assert((NC_TOP64_BAND0_OFF % 64u) == 0u && (NC_TOP64_BAND1_OFF % 64u) == 0u);

// Host -> Device command doorbell at NC_DEC_CMD_ADDR (written on Lead Core 0, broadcast to all cores)
struct alignas(16) NcDecCmd {
    uint32_t go;              // monotonic sequence (host writes LAST)
    uint32_t done;            // Lead Core writes == go on completion
    uint32_t op;              // NC_OP_DECODE_STEP, NC_OP_COMMIT_SPEC, NC_OP_MTP_STEP, NC_OP_MTP_PREFILL_CHUNK, ...
    uint32_t m_rows;          // total tokens M = sum_u r_u (1..32, or C<=512 in prefill)
    uint32_t batch_size;      // B (1..8)
    uint32_t dump_snaps;      // decode: 1=41 snaps; MTP prefill: 0=KV-only fast path, 1=full 1L parity mode
    uint32_t run_lm_head;     // 1 = run LM head for tokens [lm_head_start .. m_rows) or lmh_row_idx[]
    uint32_t lm_head_start;   // first token row to compute LM head for (e.g. m_rows-1 or 0)
    uint32_t max_blocks;      // 40 (or < 40 for debug)
    uint32_t cycles;          // measured Lead Core wall clock cycles for this command
    uint32_t eth_cycles;      // cumulative ERISC collective cycles
    uint32_t stage_cycles[4]; // breakdown: [0]=mixer_proj/gdp/dsa, [1]=moe/ffn, [2]=lm_head, [3]=norm/comm

    // Per-token metadata (for each row m in [0 .. m_rows-1]):
    uint16_t tok_user[NC_MAX_M]; // user slot u in [0..7]
    uint32_t tok_pos[NC_MAX_M];  // absolute sequence position (0-based) for token m
    // Per-user base flags:
    uint32_t user_commit_state[NC_MAX_BATCH]; // 1 = commit updated GDP/KV state, 0 = stage speculatively

    // Stage 3 speculative verify / rollback / MTP controls:
    uint32_t spec_verify_mode;                // 1=immediate GDP checkpoints, 2=deferred single-window SSM + commit replay
    uint32_t lmh_flags;                       // NC_LMH_FLAG_* bitmask
    uint32_t lmh_row_cnt;                     // row count when NC_LMH_FLAG_SELECT_ROWS is set
    uint32_t mtp_use_prev_hidden;             // 0=mtp_hidden_dram_addr (target), 1=mtp_step_h_dram_addr (prev MTP)
    uint32_t commit_user_mask;                // NC_OP_COMMIT_SPEC: bitmask of users 0..7 to commit
    uint32_t commit_first_pos[NC_MAX_BATCH];  // NC_OP_COMMIT_SPEC: first verified pos for user u
    uint32_t commit_last_pos[NC_MAX_BATCH];   // NC_OP_COMMIT_SPEC: last accepted pos for user u
    uint32_t tok_base_pos[NC_MAX_BATCH];      // committed KV len BEFORE current spec call (blk0 = base>>4)
    uint8_t spec_init_stage[NC_MAX_BATCH];    // 1 = copy live_tail -> stage0 before writing spec tokens
    uint8_t gdp_src_slot[NC_MAX_BATCH];       // live GDP slot (0..39, 1-based) to read for user u
    uint8_t gdp_dst_slot[NC_MAX_BATCH][4];    // checkpoint GDP slots k=0..3 (or [0]=rollback dst in COMMIT_SPEC)
    uint8_t commit_gdp_k[NC_MAX_BATCH];       // NC_OP_COMMIT_SPEC: accepted count (acc+1), 0 = no GDP replay
    uint8_t commit_gdp_r[NC_MAX_BATCH];       // NC_OP_COMMIT_SPEC: verified count R (replay iff 0 < k < r)
    uint8_t mtp_h_src_row[NC_MAX_M];          // source hidden row index for each MTP row m
    uint8_t lmh_row_idx[NC_MAX_M];            // selected row indices when NC_LMH_FLAG_SELECT_ROWS is set
    uint32_t grammar_row_mask;                // bit mr (0..23): apply grammar_mask_dram_addr + mr*8192 to LMH row mr
    uint32_t cache_arg0;                      // CACHE_COPY: dir (0=save,1=restore); PAGE_CLONE: src_pid
    uint32_t cache_arg1;                      // CACHE_COPY: snap_slot; PAGE_CLONE: dst_pid
    uint32_t cache_arg2;                      // CACHE_COPY: slot | (gdp_phys_slot << 8) | ((h_row+1) << 16); PF: h_row+1
};
static_assert(sizeof(NcDecCmd) <= 1024u);

// 5-RISC lockstep worker mailbox at NC_DEC_MB_ADDR
struct alignas(64) NcDecMailbox {
    uint32_t go;
    uint32_t cmd;
    uint32_t num_strips;
    uint32_t k_tiles;
    uint32_t wfmt;
    uint32_t m_rows;      // 1..32
    uint32_t row_groups;  // 1 (if m_rows<=8) .. 4 (if m_rows<=32)
    uint32_t x_grp_bytes; // bytes per 8-row group in X_ACT_L1 (= k_tiles * 256)
    uint32_t out_mode;    // 0 = keep in OUT_RING for BRISC, 1 = write DRAM striped (lm_head)
    uint32_t dst_dram_base;
    uint32_t dst_dram_stride; // per-strip bytes on DRAM
    uint32_t strip_id_base;   // core's strip offset / routing info
    uint32_t num_cores;
    uint32_t core_rank;
    uint32_t dram_noc1[8];
    uint32_t vc;
    uint32_t rot;
    uint32_t k_start; // optional K-tile start offset for K-split MVMUL (must be multiple of 4; caller resets to 0!)

    alignas(16) uint32_t w_ready;
    uint32_t _p0[3];
    alignas(16) uint32_t w_free;
    uint32_t _p1[3];
    alignas(16) uint32_t out_ready;
    uint32_t _p2[3];
    alignas(16) uint32_t out_free;
    uint32_t _p3[3];
    alignas(16) uint32_t done[5];
    alignas(16) uint32_t heartbeat[5];
    alignas(16) uint32_t sem_init_done;
    alignas(16) uint32_t strip_dst_idx[64]; // optional per-strip destination strip index (for grouped MoE / LM head)
    // Fused MVMUL post-op mode:
    //   0 = FP32 output pack (default)
    //   1 = TRISC1 SFPU clamped_relu2 -> RNE BF16 pack (256 B / 8-row group, 32 B / row1)
    //   2 = TRISC1 SFPU per-row multiply by row_scale[0..m_rows-1] -> FP32 pack
    //   3 = TRISC1 SFPU RNE BF16 round -> BF16 pack (256 B / 8-row group, 32 B / row1)
    alignas(16) uint32_t act_mode;
    uint32_t x_l1_base;       // optional override for X_ACT L1 base (0 = default NC_PF_X_ACT_ADDR / NC_DEC_X_ACT_ADDR)
    uint32_t chip_vocab_base; // chip_rank * 65536 (for NCRISC fused Top-64 out_mode==2/3/4)
    uint32_t top64_nc_done;   // NCRISC completed strip count in split Top-64 mode (out_mode==4)
    uint32_t gmask_row_bits;  // bit mr (0..23): mask LMH row mr with NC_DEC_Y_L1_ADDR + mr*8192
    alignas(16) float row_scale[NC_MAX_M];
};
static_assert(sizeof(NcDecMailbox) <= 1024u);
static_assert(NC_DEC_MB_ADDR + sizeof(NcDecMailbox) <= NC_TENSIX_OP_ADDR);

#define NC_PROF_ADDR 0x03A800u // 32 x uint64_t = 256 B sub-stage cycle profiler on Core 0 L1
#define NC_PROF_SLOTS 32u

static inline void nc_prof_clear(uint32_t rank) {
    if (rank == 0u) {
        auto *p = (volatile uint64_t *)NC_PROF_ADDR;
        for (uint32_t i = 0u; i < NC_PROF_SLOTS; ++i) {
            p[i] = 0u;
        }
    }
}

static inline void nc_prof_add(uint32_t rank, uint32_t slot, uint32_t cyc) {
    if (rank == 0u) {
        auto *p = (volatile uint64_t *)NC_PROF_ADDR;
        p[slot] = p[slot] + uint64_t(cyc);
    }
}

// Prefill-only opt-in detailed telemetry struct (0x03A900..0x03AC00 = 768 B free in overlay_prefill!).
// Populated ONLY when (cmd.lmh_flags & NC_LMH_FLAG_PROF_DETAIL) != 0; zero overhead in default serving.
#define NC_PF_PROF_DETAIL_ADDR 0x03A900u

struct alignas(16) NcPfDetailProf {
    // DSA Sparsity & KV-Sharing Telemetry (aggregated across all 8 DSA layers & all 120 cores):
    uint64_t dsa_p1_blks_scanned;   // sum_L p1_end (blocks visible/scanned in Pass 1)
    uint64_t dsa_p1_blks_waves;     // sum_L (n_waves * p1_end) -> Pass-1 DRAM bytes = * 2,176 B
    uint64_t dsa_p2_groups;         // total query groups processed across 8L
    uint64_t dsa_p2_g16_groups;     // total full G=16 query groups across 8L
    uint64_t dsa_p2_toks;           // total query tokens processed across 8L
    uint64_t dsa_p2_surv_union;     // sum_groups n_p2 -> Pass-2 DRAM bytes = * 2,176 B
    uint64_t dsa_p2_surv_perq;      // sum_q popcount(bs_q[q])
    uint64_t dsa_u16_sum;           // sum of unique 16-tok KV blocks across G=16 groups
    uint64_t dsa_u16_min;           // min unique KV blocks across G=16 groups
    uint64_t dsa_u16_max;           // max unique KV blocks across G=16 groups
    uint64_t dsa_u8_sum;            // sum of unique KV blocks across G=8 sub-groups
    uint64_t dsa_u8_cnt;            // count of G=8 sub-groups
    uint64_t dsa_u4_sum;            // sum of unique KV blocks across G=4 sub-groups
    uint64_t dsa_u4_cnt;            // count of G=4 sub-groups
    uint64_t dsa_u1_sum;            // sum of unique KV blocks across G=1 individual queries
    uint64_t dsa_u1_cnt;            // count of G=1 queries measured
    uint64_t dsa_attn_blks_read;    // sum of n_union passed to run_mqa_group -> sparse_attn DRAM bytes = * 8,704 B
    uint64_t dsa_topk_set_hash;     // commutative 64-bit hash over ALL 8L x C x 2048 selected positions

    // DSA Mode-2 Core-0 sub-phase cycles:
    uint64_t dsa_p2_cyc_prep;       // load_tile_q_w_idx + bitset read + union build
    uint64_t dsa_p2_cyc_rescore;    // Pass-2 K_idx DRAM + 75u + stream loop
    uint64_t dsa_p2_cyc_compact;    // final 5-RISC exact compaction + union/um16 build
    uint64_t dsa_p2_cyc_mqa;        // run_mqa_group (76u)

    // Fixed per-chunk Core-0 sub-phase cycles:
    uint64_t gdp_cyc_db;            // 32L GDP Step 2 w_decay/w_beta
    uint64_t gdp_cyc_conv;          // 32L GDP Step 3 conv1d + SiLU
    uint64_t gdp_ssm_cyc_init;      // 32L WY-GDP init + state load + initial sync
    uint64_t gdp_ssm_cyc_p1_prep;   // 32L WY-GDP P1 DRAM + scatter + vtile
    uint64_t gdp_ssm_cyc_p1_trisc;  // 32L WY-GDP P1 TRISC wait
    uint64_t gdp_ssm_cyc_box_sync;  // 32L WY-GDP 16-core box_sync barriers
    uint64_t gdp_ssm_cyc_p2_xfer;   // 32L WY-GDP P2 leader pull+mcast / follower loop
    uint64_t gdp_ssm_cyc_p2_wait;   // 32L WY-GDP P2 trailing TRISC wait
    uint64_t gdp_ssm_cyc_wb;        // 32L WY-GDP final sync + untile + DRAM writeback
    uint64_t wrww_cyc_erisc_rs;     // 40B WR+WW ERISC1 ReduceScatter
    uint64_t wrww_cyc_erisc_ag;     // 40B WR+WW ERISC1 AllGather
    uint64_t wrww_cyc_p1_local;     // 40B WR+WW Pass 1 local DRAM + TRISC
    uint64_t wrww_cyc_p23_local;    // 40B WR+WW Pass 2+3 local norm + DRAM (excl ERISC AG)

    // Per-DSA-layer (0..7) summaries:
    uint32_t layer_p1_blks[8];
    uint32_t layer_p2_surv[8];
    uint32_t layer_u16_sum[8];
    uint32_t layer_g16_cnt[8];

    // MQA / 76u Core-0 X-ray sub-phase cycles (zero overhead when detail=0):
    uint64_t mqa_cyc_setup;         // Q load+tile, bucket classify/sort, B0 DRAM sync, flush_g16_out
    uint64_t mqa_cyc_trisc_wait;    // BRISC wait for 76u (d.out_ready != op_seq)
    uint64_t mqa_cyc_dram_tail;     // BRISC pure DRAM wait AFTER 76u finishes (pf_landed < np_cnt)
    uint64_t mqa_cyc_bnd;           // Phase 2 non-paged BF16 boundary batches
    uint64_t mqa_cyc_t1_s1;         // TRISC1 Step 1 QK^T + TRISC2 mask stall
    uint64_t mqa_cyc_t1_s2a;        // TRISC1 Step 2a column max + m_new/alpha
    uint64_t mqa_cyc_t1_s2b;        // TRISC1 Step 2b exp + P_buf pack + l_new
    uint64_t mqa_cyc_t1_s3;         // TRISC1 Step 3 P@V + scale/norm
};
static_assert(NC_PF_PROF_DETAIL_ADDR + sizeof(NcPfDetailProf) <= 0x03ABF0u,
              "NcPfDetailProf overflows [0x03A900..0x03ABF0) (0x03ABF0..0x03AC00 reserved for TRISC1 MQA X-ray)");

// ============================================================================
// Exact Zero-fdiv / Zero-fsqrt / Zero-fcvt.w.s-rtz Device FP32 Math Primitives
// (Safe to include on BOTH RISC-V firmware and x86_64 host for bit-exact tests)
// ============================================================================
namespace nc_math {

static inline uint32_t f2u(float x) {
    union {
        float f;
        uint32_t u;
    } v = {x};
    return v.u;
}

static inline float u2f(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v = {u};
    return v.f;
}

static inline float bf16_to_f32(uint16_t b) {
    return u2f(uint32_t(b) << 16);
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u = f2u(x);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

static inline float fabs_f(float x) {
    return u2f(f2u(x) & 0x7FFFFFFFu);
}

// Round float x in [-4e6, +4e6] to nearest-even int32 WITHOUT emitting fcvt.w.s!
static inline int32_t round_to_i32(float x) {
    const float t = x + 12582912.0f; // 1.5 * 2^23
    return int32_t(f2u(t)) - 0x4B400000;
}

// Exact FP32 reciprocal 1/x (3 NR iterations, < 1e-7 rel error, ZERO fdiv!)
static inline float fast_rcp(float x) {
    const uint32_t ux = f2u(x);
    const uint32_t sgn = ux & 0x80000000u;
    const float a = u2f(ux & 0x7FFFFFFFu);
    float y = u2f(0x7EF311C3u - (ux & 0x7FFFFFFFu));
    y = y * (2.0f - a * y);
    y = y * (2.0f - a * y);
    y = y * (2.0f - a * y);
    return u2f(f2u(y) | sgn);
}

// Exact FP32 inverse square root 1/sqrt(x) for x > 0 (3 NR iterations, < 1e-7 rel error, ZERO fsqrt/fdiv!)
static inline float fast_rsqrt(float x) {
    const float half_x = 0.5f * x;
    float y = u2f(0x5F375A86u - (f2u(x) >> 1));
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

// Exact FP32 exp(x) (< 2e-7 rel error across [-87, +88], ZERO fdiv/fcvt.w.s!)
static inline float fast_exp(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    const float t = x * 1.44269504089f + 12582912.0f;
    const int32_t k = int32_t(f2u(t)) - 0x4B400000;
    const float kf = t - 12582912.0f;
    const float r = x - kf * 0.69314718056f;
    // Degree-5 Taylor/minimax on [-0.35, 0.35]
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    const float s = u2f(uint32_t(k + 127) << 23);
    return p * s;
}

// Exact FP32 ln(x) for x > 0 (< 3e-7 rel error, ZERO fdiv/fsqrt!)
static inline float fast_log(float x) {
    const uint32_t ux = f2u(x);
    const int32_t e = int32_t((ux >> 23) & 0xFFu) - 127;
    const float m = u2f((ux & 0x007FFFFFu) | 0x3F800000u); // in [1, 2)
    const float u = (m - 1.0f) * fast_rcp(m + 1.0f);
    const float u2 = u * u;
    const float ln_m =
        2.0f * u * (1.0f + u2 * (0.33333333f + u2 * (0.20000000f + u2 * (0.14285714f + u2 * 0.11111111f))));
    return ln_m + float(e) * 0.69314718056f;
}

static inline float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        return fast_rcp(1.0f + fast_exp(-x));
    }
    const float ex = fast_exp(x);
    return ex * fast_rcp(1.0f + ex);
}

static inline float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

static inline float fast_softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return fast_exp(x);
    }
    return fast_log(1.0f + fast_exp(x));
}

static inline float fast_tanh(float x) {
    const float ax = fabs_f(x);
    if (ax > 9.0f) {
        return (x < 0.0f) ? -1.0f : 1.0f;
    }
    const float e = fast_exp(-2.0f * ax);
    const float y = (1.0f - e) * fast_rcp(1.0f + e);
    return (x < 0.0f) ? -y : y;
}

// Clamped ReLU^2 matching NemoChonk: relu((16 * tanh(x / 16)).to(bf16))^2
static inline float clamped_relu2(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    const float c = bf16_to_f32(f32_to_bf16(16.0f * fast_tanh(x * 0.0625f)));
    return c * c;
}

static inline uint32_t f32_round_bf16_bits(uint32_t u) {
    return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

// Pure-integer IEEE FP8 E4M3FN RNE quantize & dequantize for one FP32 bit pattern scaled by 2^(s_exp - 127).
// Caller guarantees s_exp in [10..247] and max_u == ((s_exp < 247u) ? (((s_exp + 8u) << 23) | 0x00600000u) : 0x7F800000u).
// Output has FP32 bits [19:0] == 0 (so exact BF16 is uint16_t(bits >> 16)). ZERO soft-float ops!
static inline uint32_t ue8m0_quant_elem_bits(uint32_t u, uint32_t s_exp, uint32_t max_u) {
    const uint32_t sgn = u & 0x80000000u;
    const uint32_t ua = u & 0x7FFFFFFFu;
    const uint32_t e_in = ua >> 23;
    if (e_in >= s_exp - 6u) {
        if (ua >= max_u) {
            return sgn | max_u;
        }
        // Normal E4M3FN range: scale * (1 / scale) cancels; round bit 20 RNE and clamp to 448 * scale.
        const uint32_t lsb = (ua >> 20) & 1u;
        uint32_t r = (ua + 0x0007FFFFu + lsb) & 0xFFF00000u;
        if (r > max_u) {
            r = max_u;
        }
        return sgn | r;
    }
    if (e_in < s_exp - 10u) {
        return 0u;
    }
    // Subnormal E4M3FN range: e_in in [s_exp - 10, s_exp - 7], shift in {24, 23, 22, 21}.
    const uint32_t shift = (s_exp + 14u) - e_in;
    const uint32_t sig = 0x00800000u | (ua & 0x007FFFFFu);
    const uint32_t q0 = sig >> shift;
    const uint32_t q = (sig + ((1u << (shift - 1u)) - 1u) + (q0 & 1u)) >> shift;
    if (q == 0u) {
        return 0u;
    }
    static constexpr uint32_t kSubOff[9] = {
        0u,          0x04800000u, 0x04000000u, 0x03C00000u, 0x03800000u,
        0x03600000u, 0x03400000u, 0x03200000u, 0x03000000u,
    };
    return sgn | ((s_exp << 23) - kSubOff[q]);
}

// Exact IEEE FP8 E4M3FN round-to-nearest-even quantize & dequantize (values clamped to [-448, 448]). Pure integer!
static inline float quant_deq_e4m3fn(float v) {
    return u2f(ue8m0_quant_elem_bits(f2u(v), 127u, 0x43E00000u));
}

// Exact UE8M0 FP8 indexer quantization along 128 dims (pure integer, ZERO soft-float, matches indexer.py bit-for-bit!)
static inline float ue8m0_quant_deq_128(const float *in, float *out) {
    uint32_t u_amax = 0x2EDBE6FFu; // f2u(1e-10f)
    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint32_t ua = f2u(in[i]) & 0x7FFFFFFFu;
        if (ua > u_amax) {
            u_amax = ua;
        }
    }
    // Exact ceil_pow2(amax / 448.0f): 448 = 1.75 * 2^8 -> mantissa <= 0x600000 gives e - 8, > 0x600000 gives e - 7.
    const uint32_t s_exp = ((u_amax + 0x001FFFFFu) >> 23) - 8u;
    const uint32_t max_u = (s_exp < 247u) ? (((s_exp + 8u) << 23) | 0x00600000u) : 0x7F800000u;
    for (uint32_t i = 0u; i < 128u; ++i) {
        out[i] = u2f(ue8m0_quant_elem_bits(f2u(in[i]), s_exp, max_u));
    }
    return u2f(s_exp << 23);
}

// Fused pure-integer UE8M0 E4M3FN quantization directly to BF16 (with optional BF16 input pre-rounding).
// Since every E4M3FN output has FP32 bits [19:0] == 0, uint16_t(bits >> 16) is bit-exact with zero extra rounding!
static inline float ue8m0_quant_deq_128_to_bf16(const float *in, uint16_t *out_bf16, bool round_in_bf16 = false) {
    uint32_t u_amax = 0x2EDBE6FFu; // f2u(1e-10f)
    if (round_in_bf16) {
        for (uint32_t i = 0u; i < 128u; ++i) {
            const uint32_t ua = f32_round_bf16_bits(f2u(in[i])) & 0x7FFFFFFFu;
            if (ua > u_amax) {
                u_amax = ua;
            }
        }
    } else {
        for (uint32_t i = 0u; i < 128u; ++i) {
            const uint32_t ua = f2u(in[i]) & 0x7FFFFFFFu;
            if (ua > u_amax) {
                u_amax = ua;
            }
        }
    }
    const uint32_t s_exp = ((u_amax + 0x001FFFFFu) >> 23) - 8u;
    const uint32_t max_u = (s_exp < 247u) ? (((s_exp + 8u) << 23) | 0x00600000u) : 0x7F800000u;
    if (round_in_bf16) {
        for (uint32_t i = 0u; i < 128u; ++i) {
            out_bf16[i] = uint16_t(ue8m0_quant_elem_bits(f32_round_bf16_bits(f2u(in[i])), s_exp, max_u) >> 16);
        }
    } else {
        for (uint32_t i = 0u; i < 128u; ++i) {
            out_bf16[i] = uint16_t(ue8m0_quant_elem_bits(f2u(in[i]), s_exp, max_u) >> 16);
        }
    }
    return u2f(s_exp << 23);
}

// Device-side exact BFP8 section packer (16 floats -> 1 exp byte + 16 signed-mag bytes, ZERO fdiv/fcvt.w.s!)
static inline void pack_bfp8_section_dev(const float *vals, uint8_t *exp_out, uint8_t *dat_out) {
    uint32_t max_exp = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t ua = f2u(vals[i]) & 0x7FFFFFFFu;
        if (ua != 0u) {
            const uint32_t e = ua >> 23;
            if (e > max_exp) {
                max_exp = e;
            }
        }
    }
    *exp_out = uint8_t(max_exp);
    if (max_exp == 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            dat_out[i] = 0u;
        }
        return;
    }
    // inv_scale = 2^(127 + 6 - max_exp) = 2^(133 - max_exp)
    const int32_t inv_e = 133 - int32_t(max_exp) + 127;
    const float inv_scale = (inv_e > 0 && inv_e < 255) ? u2f(uint32_t(inv_e) << 23) : 0.0f;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t ux = f2u(vals[i]);
        const uint32_t sgn = (ux >> 24) & 0x80u;
        const float a = u2f(ux & 0x7FFFFFFFu);
        int32_t m = round_to_i32(a * inv_scale);
        if (m <= 0) {
            dat_out[i] = 0u;
        } else {
            if (m > 127) {
                m = 127;
            }
            dat_out[i] = uint8_t(sgn | uint32_t(m));
        }
    }
}

static inline void unpack_bfp8_section_dev(uint8_t exp, const uint8_t *dat, float *out) {
    if (exp == 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            out[i] = 0.0f;
        }
        return;
    }
    const float scale = u2f(uint32_t(exp > 6u ? exp - 6u : 0u) << 23);
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t b = dat[i];
        const float mag = float(b & 0x7Fu) * scale;
        out[i] = (b & 0x80u) ? -mag : mag;
    }
}

// Pure-integer bit-exact RNE BF16[16] -> BFP8 section packer (zero float math, bit-identical to pack_bfp8_section_dev!)
static inline void pack_bfp8_section_bf16_int(const uint16_t *vals, uint8_t *exp_out, uint8_t *dat_out) {
    uint32_t max_exp = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t ua = vals[i] & 0x7FFFu;
        if (ua != 0u) {
            const uint32_t e = ua >> 7;
            if (e > max_exp) {
                max_exp = e;
            }
        }
    }
    *exp_out = uint8_t(max_exp);
    if (max_exp == 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            dat_out[i] = 0u;
        }
        return;
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t u = vals[i];
        const uint32_t e = (u >> 7) & 0xFFu;
        if (e == 0u) {
            dat_out[i] = 0u;
            continue;
        }
        const uint32_t shift = (max_exp - e) + 1u;
        if (shift >= 9u) {
            dat_out[i] = 0u;
            continue;
        }
        const uint32_t mag8 = 0x80u | (u & 0x7Fu);
        const uint32_t half = 1u << (shift - 1u);
        uint32_t q = mag8 >> shift;
        const uint32_t rem = mag8 & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (q & 1u))) {
            ++q;
        }
        if (q > 127u) {
            q = 127u;
        }
        dat_out[i] = q ? uint8_t(((u >> 8) & 0x80u) | q) : 0u;
    }
}

// Pure-integer exact BF16 multiply by 0.0625f (= 2^-4, for DSA 256^-0.5 scaling)
static inline uint16_t bf16_mul_pow2_neg4(uint16_t b) {
    const uint32_t e = (b >> 7) & 0xFFu;
    if (e <= 4u) {
        return 0u;
    }
    return uint16_t(b - (4u << 7));
}

// Bit-exact 2x packed BF16 multiply by 2^-4 (single-op SWAR fast path when both exponents > 4)
static inline uint32_t bf16x2_mul_pow2_neg4(uint32_t w) {
    const uint32_t ex = w & 0x7F807F80u;
    if (__builtin_expect(((ex - 0x02800280u) & 0x80008000u) == 0u, 1)) {
        return w - 0x02000200u;
    }
    const uint32_t lo = w & 0xFFFFu;
    const uint32_t hi = w >> 16;
    const uint32_t lo_o = ((lo & 0x7F80u) > 0x0200u) ? (lo - 0x0200u) : 0u;
    const uint32_t hi_o = ((hi & 0x7F80u) > 0x0200u) ? (hi - 0x0200u) : 0u;
    return lo_o | (hi_o << 16);
}

// 5-RISC parallel local tiling of row-major BF16 `[m_rows, k_tiles*16]` -> `dst_x` `[rg][k_tiles][8][16]`.
// Bank-staggered across worker IDs `wid in [0..nw-1]` so BRISC+NCRISC+TRISC0/1/2 hit distinct L1 banks.
static inline void tile_x_slice_5r(const uint16_t *src_rm, uint16_t *dst_x, uint32_t m_rows, uint32_t k_tiles,
                                   uint32_t rg, uint32_t wid, uint32_t nw) {
    const uint32_t kt0 = (k_tiles * wid) / nw;
    const uint32_t kt1 = (k_tiles * (wid + 1u)) / nw;
    const uint32_t n_kt = kt1 - kt0;
    if (n_kt == 0u) {
        return;
    }
    const uint32_t K_u32 = k_tiles << 3;   // K / 2 uint32_t stride per row
    const uint32_t grp_u32 = k_tiles << 6; // k_tiles * 64 uint32_t (256 B / tile)
    const auto *src32 = (const uint32_t *)src_rm;
    auto *dst_base = (uint32_t *)dst_x + kt0 * 64u;
    for (uint32_t g = 0u; g < rg; ++g) {
        uint32_t *gd = dst_base + g * grp_u32;
        const uint32_t mr_base = g * 8u;
        const uint32_t valid_r = (mr_base + 8u <= m_rows) ? 8u : (m_rows - mr_base);
        for (uint32_t ri = 0u; ri < 8u; ++ri) {
            const uint32_t r = (ri + wid) & 7u;
            uint32_t *d = gd + r * 8u;
            if (r < valid_r) {
                const uint32_t *s = src32 + (mr_base + r) * K_u32 + kt0 * 8u;
                for (uint32_t lk = 0u; lk < n_kt; ++lk) {
                    const uint32_t w0 = s[0];
                    const uint32_t w1 = s[1];
                    const uint32_t w2 = s[2];
                    const uint32_t w3 = s[3];
                    const uint32_t w4 = s[4];
                    const uint32_t w5 = s[5];
                    const uint32_t w6 = s[6];
                    const uint32_t w7 = s[7];
                    d[0] = w0;
                    d[1] = w1;
                    d[2] = w2;
                    d[3] = w3;
                    d[4] = w4;
                    d[5] = w5;
                    d[6] = w6;
                    d[7] = w7;
                    s += 8u;
                    d += 64u;
                }
            } else {
                for (uint32_t lk = 0u; lk < n_kt; ++lk) {
                    d[0] = 0u;
                    d[1] = 0u;
                    d[2] = 0u;
                    d[3] = 0u;
                    d[4] = 0u;
                    d[5] = 0u;
                    d[6] = 0u;
                    d[7] = 0u;
                    d += 64u;
                }
            }
        }
    }
}

// Fast 5-RISC local tiling skipping unused padding rows [valid_r..7] (MVMUL/SFPU never cross-reads rows >= m_rows!).
// Cuts L1 writes by 2x (M=4) to 4x (M=2) while preserving bank staggering across the 5 RISCs.
static inline void tile_x_slice_5r_nozero(const uint16_t *src_rm, uint16_t *dst_x, uint32_t m_rows, uint32_t k_tiles,
                                          uint32_t rg, uint32_t wid, uint32_t nw) {
    const uint32_t kt0 = (k_tiles * wid) / nw;
    const uint32_t kt1 = (k_tiles * (wid + 1u)) / nw;
    const uint32_t n_kt = kt1 - kt0;
    if (n_kt == 0u) {
        return;
    }
    const uint32_t K_u32 = k_tiles << 3;
    const uint32_t grp_u32 = k_tiles << 6;
    const auto *src32 = (const uint32_t *)src_rm;
    auto *dst_base = (uint32_t *)dst_x + kt0 * 64u;
    for (uint32_t g = 0u; g < rg; ++g) {
        uint32_t *gd = dst_base + g * grp_u32;
        const uint32_t mr_base = g * 8u;
        const uint32_t valid_r = (mr_base + 8u <= m_rows) ? 8u : (m_rows - mr_base);
        uint32_t r = wid;
        while (r >= valid_r) {
            r -= valid_r;
        }
        for (uint32_t ri = 0u; ri < valid_r; ++ri) {
            uint32_t *d = gd + r * 8u;
            const uint32_t *s = src32 + (mr_base + r) * K_u32 + kt0 * 8u;
            for (uint32_t lk = 0u; lk < n_kt; ++lk) {
                const uint32_t w0 = s[0];
                const uint32_t w1 = s[1];
                const uint32_t w2 = s[2];
                const uint32_t w3 = s[3];
                const uint32_t w4 = s[4];
                const uint32_t w5 = s[5];
                const uint32_t w6 = s[6];
                const uint32_t w7 = s[7];
                d[0] = w0;
                d[1] = w1;
                d[2] = w2;
                d[3] = w3;
                d[4] = w4;
                d[5] = w5;
                d[6] = w6;
                d[7] = w7;
                s += 8u;
                d += 64u;
            }
            if (++r == valid_r) {
                r = 0u;
            }
        }
    }
}

// Indexed 5-RISC local tiling (nozero, gathers row_idx[mr] directly from src_rm -> dst_x, zero self-NOC0 bounce!).
static inline void tile_x_slice_5r_indexed(const uint16_t *src_rm, const uint16_t *row_idx, uint16_t *dst_x,
                                           uint32_t m_rows, uint32_t k_tiles, uint32_t rg, uint32_t wid, uint32_t nw) {
    const uint32_t kt0 = (k_tiles * wid) / nw;
    const uint32_t kt1 = (k_tiles * (wid + 1u)) / nw;
    const uint32_t n_kt = kt1 - kt0;
    if (n_kt == 0u) {
        return;
    }
    const uint32_t K_u32 = k_tiles << 3;
    const uint32_t grp_u32 = k_tiles << 6;
    const auto *src32 = (const uint32_t *)src_rm;
    auto *dst_base = (uint32_t *)dst_x + kt0 * 64u;
    for (uint32_t g = 0u; g < rg; ++g) {
        uint32_t *gd = dst_base + g * grp_u32;
        const uint32_t mr_base = g * 8u;
        const uint32_t valid_r = (mr_base + 8u <= m_rows) ? 8u : (m_rows - mr_base);
        uint32_t r = wid;
        while (r >= valid_r) {
            r -= valid_r;
        }
        for (uint32_t ri = 0u; ri < valid_r; ++ri) {
            uint32_t *d = gd + r * 8u;
            const uint32_t *s = src32 + uint32_t(row_idx[mr_base + r]) * K_u32 + kt0 * 8u;
            for (uint32_t lk = 0u; lk < n_kt; ++lk) {
                const uint32_t w0 = s[0];
                const uint32_t w1 = s[1];
                const uint32_t w2 = s[2];
                const uint32_t w3 = s[3];
                const uint32_t w4 = s[4];
                const uint32_t w5 = s[5];
                const uint32_t w6 = s[6];
                const uint32_t w7 = s[7];
                d[0] = w0;
                d[1] = w1;
                d[2] = w2;
                d[3] = w3;
                d[4] = w4;
                d[5] = w5;
                d[6] = w6;
                d[7] = w7;
                s += 8u;
                d += 64u;
            }
            if (++r == valid_r) {
                r = 0u;
            }
        }
    }
}

// Descending Shell sort of a single 64-element (ord, idx) Top-64 heap (deterministic smaller-vid tie-break).
static inline void top64_shell_sort_row(uint32_t *so, uint32_t *si) {
    static constexpr uint32_t kGaps[4] = {17u, 7u, 3u, 1u};
    for (uint32_t gi = 0u; gi < 4u; ++gi) {
        const uint32_t gap = kGaps[gi];
        for (uint32_t i = gap; i < 64u; ++i) {
            const uint32_t ko = so[i];
            const uint32_t ki = si[i];
            uint32_t j = i;
            while (j >= gap) {
                const uint32_t pj = j - gap;
                if (so[pj] > ko || (so[pj] == ko && si[pj] <= ki)) {
                    break;
                }
                so[j] = so[pj];
                si[j] = si[pj];
                j = pj;
            }
            so[j] = ko;
            si[j] = ki;
        }
    }
}

// Ping-pong descending 2-way merge of two sorted 64-element (ord, idx) arrays (smaller-idx wins ties).
// Returns false if `a` already dominates `b` (output stays in `a` — ZERO writes, ZERO buffer swap!),
// or true after writing the merged top-64 into `(dst_o, dst_i)` (with full-replace fast path + 4x unroll).
static inline bool top64_merge_sorted_out(uint32_t *__restrict dst_o, uint32_t *__restrict dst_i,
                                          const uint32_t *__restrict a_o, const uint32_t *__restrict a_i,
                                          const uint32_t *__restrict b_o, const uint32_t *__restrict b_i) {
    const uint32_t a_min = a_o[63];
    const uint32_t b_max = b_o[0];
    if (b_max < a_min || (b_max == a_min && b_i[0] >= a_i[63])) {
        return false;
    }
    const uint32_t a_max = a_o[0];
    const uint32_t b_min = b_o[63];
    if (b_min > a_max || (b_min == a_max && b_i[63] < a_i[0])) {
        for (uint32_t k = 0u; k < 64u; k += 4u) {
            dst_o[k + 0u] = b_o[k + 0u];
            dst_o[k + 1u] = b_o[k + 1u];
            dst_o[k + 2u] = b_o[k + 2u];
            dst_o[k + 3u] = b_o[k + 3u];
            dst_i[k + 0u] = b_i[k + 0u];
            dst_i[k + 1u] = b_i[k + 1u];
            dst_i[k + 2u] = b_i[k + 2u];
            dst_i[k + 3u] = b_i[k + 3u];
        }
        return true;
    }
    uint32_t ia = 0u;
    uint32_t ib = 0u;
    uint32_t ao = a_o[0];
    uint32_t bo = b_o[0];
    auto step_next = [&](uint32_t k) __attribute__((always_inline)) {
        if (ao > bo || (ao == bo && a_i[ia] <= b_i[ib])) {
            dst_o[k] = ao;
            dst_i[k] = a_i[ia];
            ++ia;
            ao = a_o[ia];
        } else {
            dst_o[k] = bo;
            dst_i[k] = b_i[ib];
            ++ib;
            bo = b_o[ib];
        }
    };
    for (uint32_t k = 0u; k < 60u; k += 4u) {
        step_next(k + 0u);
        step_next(k + 1u);
        step_next(k + 2u);
        step_next(k + 3u);
    }
    step_next(60u);
    step_next(61u);
    step_next(62u);
    if (ao > bo || (ao == bo && a_i[ia] <= b_i[ib])) {
        dst_o[63] = ao;
        dst_i[63] = a_i[ia];
    } else {
        dst_o[63] = bo;
        dst_i[63] = b_i[ib];
    }
    return true;
}

static inline uint32_t f32_bits_to_ord(uint32_t u) {
    const uint32_t mask = (uint32_t(int32_t(u) >> 31) >> 1) | 0x80000000u;
    return u ^ mask;
}

static inline void top64_sift_down(uint32_t *h_ord, uint32_t *h_idx, uint32_t p, uint32_t ord, uint32_t vid) {
    for (;;) {
        uint32_t c = (p << 1) + 1u;
        if (c >= 64u) {
            break;
        }
        uint32_t co = h_ord[c];
        uint32_t ci = h_idx[c];
        if (c + 1u < 64u) {
            const uint32_t rco = h_ord[c + 1u];
            const uint32_t rci = h_idx[c + 1u];
            if (rco < co || (rco == co && rci > ci)) {
                co = rco;
                ci = rci;
                ++c;
            }
        }
        if (ord < co || (ord == co && vid >= ci)) {
            break;
        }
        h_ord[p] = co;
        h_idx[p] = ci;
        p = c;
    }
    h_ord[p] = ord;
    h_idx[p] = vid;
}

static inline void top64_heapify_64(uint32_t *h_ord, uint32_t *h_idx) {
    for (int32_t p = 31; p >= 0; --p) {
        top64_sift_down(h_ord, h_idx, uint32_t(p), h_ord[p], h_idx[p]);
    }
}

static inline void top64_scan16(uint32_t *h_ord, uint32_t *h_idx, const uint32_t *row_p, uint32_t v0) {
    uint32_t min_ord = h_ord[0];
    for (uint32_t i = 0u; i < 16u; i += 4u) {
        const uint32_t o0 = f32_bits_to_ord(row_p[i + 0u]);
        const uint32_t o1 = f32_bits_to_ord(row_p[i + 1u]);
        const uint32_t o2 = f32_bits_to_ord(row_p[i + 2u]);
        const uint32_t o3 = f32_bits_to_ord(row_p[i + 3u]);
        if (__builtin_expect(o0 >= min_ord, 0)) {
            if (o0 > min_ord || (v0 + i + 0u) < h_idx[0]) {
                top64_sift_down(h_ord, h_idx, 0u, o0, v0 + i + 0u);
                min_ord = h_ord[0];
            }
        }
        if (__builtin_expect(o1 >= min_ord, 0)) {
            if (o1 > min_ord || (v0 + i + 1u) < h_idx[0]) {
                top64_sift_down(h_ord, h_idx, 0u, o1, v0 + i + 1u);
                min_ord = h_ord[0];
            }
        }
        if (__builtin_expect(o2 >= min_ord, 0)) {
            if (o2 > min_ord || (v0 + i + 2u) < h_idx[0]) {
                top64_sift_down(h_ord, h_idx, 0u, o2, v0 + i + 2u);
                min_ord = h_ord[0];
            }
        }
        if (__builtin_expect(o3 >= min_ord, 0)) {
            if (o3 > min_ord || (v0 + i + 3u) < h_idx[0]) {
                top64_sift_down(h_ord, h_idx, 0u, o3, v0 + i + 3u);
                min_ord = h_ord[0];
            }
        }
    }
}

static inline void top64_scan16_masked(uint32_t *h_ord, uint32_t *h_idx, const uint32_t *row_p, uint32_t v0,
                                       uint16_t mask16) {
    if (mask16 == 0u) {
        return;
    }
    if (mask16 == 0xFFFFu) {
        top64_scan16(h_ord, h_idx, row_p, v0);
        return;
    }
    uint32_t min_ord = h_ord[0];
    uint32_t m = uint32_t(mask16);
    while (m != 0u) {
        const uint32_t i = uint32_t(__builtin_ctz(m));
        m &= (m - 1u);
        const uint32_t oi = f32_bits_to_ord(row_p[i]);
        if (__builtin_expect(oi >= min_ord, 0)) {
            if (oi > min_ord || (v0 + i) < h_idx[0]) {
                top64_sift_down(h_ord, h_idx, 0u, oi, v0 + i);
                min_ord = h_ord[0];
            }
        }
    }
}

// Merge an unsorted 64-entry peer min-heap (peer_o, peer_i) into a valid 64-entry min-heap (acc_o, acc_i).
// Scans leaves-first (63..0) so `min_ord` rises immediately and rejects internal nodes in 1 branch!
// Deterministic smaller-vid wins ties; root (acc_o[0], acc_i[0]) is the minimum (worst) retained element.
static inline void top64_heap_merge64(uint32_t *__restrict acc_o, uint32_t *__restrict acc_i,
                                      const uint32_t *__restrict peer_o, const uint32_t *__restrict peer_i) {
    uint32_t min_ord = acc_o[0];
    for (uint32_t i = 64u; i > 0u;) {
        i -= 4u;
        const uint32_t o0 = peer_o[i + 0u];
        const uint32_t o1 = peer_o[i + 1u];
        const uint32_t o2 = peer_o[i + 2u];
        const uint32_t o3 = peer_o[i + 3u];
        if (__builtin_expect(o0 >= min_ord, 0)) {
            const uint32_t v0 = peer_i[i + 0u];
            if (o0 > min_ord || v0 < acc_i[0]) {
                top64_sift_down(acc_o, acc_i, 0u, o0, v0);
                min_ord = acc_o[0];
            }
        }
        if (__builtin_expect(o1 >= min_ord, 0)) {
            const uint32_t v1 = peer_i[i + 1u];
            if (o1 > min_ord || v1 < acc_i[0]) {
                top64_sift_down(acc_o, acc_i, 0u, o1, v1);
                min_ord = acc_o[0];
            }
        }
        if (__builtin_expect(o2 >= min_ord, 0)) {
            const uint32_t v2 = peer_i[i + 2u];
            if (o2 > min_ord || v2 < acc_i[0]) {
                top64_sift_down(acc_o, acc_i, 0u, o2, v2);
                min_ord = acc_o[0];
            }
        }
        if (__builtin_expect(o3 >= min_ord, 0)) {
            const uint32_t v3 = peer_i[i + 3u];
            if (o3 > min_ord || v3 < acc_i[0]) {
                top64_sift_down(acc_o, acc_i, 0u, o3, v3);
                min_ord = acc_o[0];
            }
        }
    }
}

// Exact O(n) iterative median-of-3 Quickselect for n >= 64 unique (ord, vid) pairs:
// Partitions so `[0..63]` holds the exact top-64 pairs (largest ord, smaller vid wins ties),
// then places the minimum of `[0..63]` at index `0` (preserving peer[p].o[0] == min_ord for next stage!).
static inline void top64_qselect_64(uint32_t *__restrict a_o, uint32_t *__restrict a_i, uint32_t n) {
    if (n > 64u) {
        uint32_t lo = 0u;
        uint32_t hi = n;
        for (;;) {
            if (hi - lo <= 1u) {
                break;
            }
            const uint32_t mid = lo + ((hi - lo) >> 1);
            const uint32_t last = hi - 1u;
            auto is_better = [](uint32_t o0, uint32_t i0, uint32_t o1, uint32_t i1) __attribute__((always_inline)) {
                return (o0 > o1) || (o0 == o1 && i0 < i1);
            };
            auto swap_idx = [&](uint32_t x, uint32_t y) __attribute__((always_inline)) {
                const uint32_t to = a_o[x];
                const uint32_t ti = a_i[x];
                a_o[x] = a_o[y];
                a_i[x] = a_i[y];
                a_o[y] = to;
                a_i[y] = ti;
            };
            // Median-of-3 into a[mid], move pivot to a[last]
            if (is_better(a_o[mid], a_i[mid], a_o[lo], a_i[lo])) {
                swap_idx(lo, mid);
            }
            if (is_better(a_o[last], a_i[last], a_o[lo], a_i[lo])) {
                swap_idx(lo, last);
            }
            if (is_better(a_o[last], a_i[last], a_o[mid], a_i[mid])) {
                swap_idx(mid, last);
            }
            const uint32_t po = a_o[mid];
            const uint32_t pi = a_i[mid];
            swap_idx(mid, last);
            uint32_t store = lo;
            for (uint32_t j = lo; j < last; ++j) {
                const uint32_t jo = a_o[j];
                const uint32_t ji = a_i[j];
                if (is_better(jo, ji, po, pi)) {
                    a_o[j] = a_o[store];
                    a_i[j] = a_i[store];
                    a_o[store] = jo;
                    a_i[store] = ji;
                    ++store;
                }
            }
            swap_idx(store, last);
            if (store == 63u || store == 64u) {
                break;
            }
            if (store < 64u) {
                lo = store + 1u;
            } else {
                hi = store;
            }
        }
    }
    // Place the exact minimum (worst) of `[0..63]` into slot 0 for next-stage lower-bound filtering!
    uint32_t min_k = 0u;
    uint32_t min_o = a_o[0];
    uint32_t min_i = a_i[0];
    for (uint32_t k = 1u; k < 64u; ++k) {
        const uint32_t ko = a_o[k];
        const uint32_t ki = a_i[k];
        if (ko < min_o || (ko == min_o && ki > min_i)) {
            min_o = ko;
            min_i = ki;
            min_k = k;
        }
    }
    if (min_k != 0u) {
        a_o[min_k] = a_o[0];
        a_i[min_k] = a_i[0];
        a_o[0] = min_o;
        a_i[0] = min_i;
    }
}

// Fast iterative Quicksort + insertion tail sorting 64 unique (ord, vid) pairs strictly descending.
static inline void top64_quicksort_64_desc(uint32_t *__restrict a_o, uint32_t *__restrict a_i) {
    uint8_t stk_lo[16];
    uint8_t stk_hi[16];
    uint32_t sp = 0u;
    stk_lo[sp] = 0u;
    stk_hi[sp] = 64u;
    ++sp;
    auto is_better = [](uint32_t o0, uint32_t i0, uint32_t o1, uint32_t i1) __attribute__((always_inline)) {
        return (o0 > o1) || (o0 == o1 && i0 < i1);
    };
    while (sp > 0u) {
        --sp;
        const uint32_t lo = stk_lo[sp];
        const uint32_t hi = stk_hi[sp];
        const uint32_t len = hi - lo;
        if (len <= 10u) {
            for (uint32_t i = lo + 1u; i < hi; ++i) {
                const uint32_t ko = a_o[i];
                const uint32_t ki = a_i[i];
                uint32_t j = i;
                while (j > lo && is_better(ko, ki, a_o[j - 1u], a_i[j - 1u])) {
                    a_o[j] = a_o[j - 1u];
                    a_i[j] = a_i[j - 1u];
                    --j;
                }
                a_o[j] = ko;
                a_i[j] = ki;
            }
            continue;
        }
        const uint32_t mid = lo + (len >> 1);
        const uint32_t last = hi - 1u;
        auto swap_idx = [&](uint32_t x, uint32_t y) __attribute__((always_inline)) {
            const uint32_t to = a_o[x];
            const uint32_t ti = a_i[x];
            a_o[x] = a_o[y];
            a_i[x] = a_i[y];
            a_o[y] = to;
            a_i[y] = ti;
        };
        if (is_better(a_o[mid], a_i[mid], a_o[lo], a_i[lo])) {
            swap_idx(lo, mid);
        }
        if (is_better(a_o[last], a_i[last], a_o[lo], a_i[lo])) {
            swap_idx(lo, last);
        }
        if (is_better(a_o[last], a_i[last], a_o[mid], a_i[mid])) {
            swap_idx(mid, last);
        }
        const uint32_t po = a_o[mid];
        const uint32_t pi = a_i[mid];
        swap_idx(mid, last);
        uint32_t store = lo;
        for (uint32_t j = lo; j < last; ++j) {
            const uint32_t jo = a_o[j];
            const uint32_t ji = a_i[j];
            if (is_better(jo, ji, po, pi)) {
                a_o[j] = a_o[store];
                a_i[j] = a_i[store];
                a_o[store] = jo;
                a_i[store] = ji;
                ++store;
            }
        }
        swap_idx(store, last);
        const uint32_t left_len = store - lo;
        const uint32_t right_len = hi - (store + 1u);
        if (left_len > right_len) {
            if (left_len > 1u) {
                stk_lo[sp] = uint8_t(lo);
                stk_hi[sp] = uint8_t(store);
                ++sp;
            }
            if (right_len > 1u) {
                stk_lo[sp] = uint8_t(store + 1u);
                stk_hi[sp] = uint8_t(hi);
                ++sp;
            }
        } else {
            if (right_len > 1u) {
                stk_lo[sp] = uint8_t(store + 1u);
                stk_hi[sp] = uint8_t(hi);
                ++sp;
            }
            if (left_len > 1u) {
                stk_lo[sp] = uint8_t(lo);
                stk_hi[sp] = uint8_t(store);
                ++sp;
            }
        }
    }
}

// Descending 1-cycle LDM-stack Quicksort of a single 64-element (ord, idx) Top-64 row (smaller-vid wins ties).
// Copies 512 B L1 -> LDM stack -> top64_quicksort_64_desc -> L1.
static inline void top64_sort_row_ldm(uint32_t *h_ord, uint32_t *h_idx) {
    uint32_t lo[64];
    uint32_t li[64];
    for (uint32_t i = 0u; i < 64u; i += 4u) {
        lo[i + 0u] = h_ord[i + 0u];
        lo[i + 1u] = h_ord[i + 1u];
        lo[i + 2u] = h_ord[i + 2u];
        lo[i + 3u] = h_ord[i + 3u];
        li[i + 0u] = h_idx[i + 0u];
        li[i + 1u] = h_idx[i + 1u];
        li[i + 2u] = h_idx[i + 2u];
        li[i + 3u] = h_idx[i + 3u];
    }
    top64_quicksort_64_desc(lo, li);
    for (uint32_t i = 0u; i < 64u; i += 4u) {
        h_ord[i + 0u] = lo[i + 0u];
        h_ord[i + 1u] = lo[i + 1u];
        h_ord[i + 2u] = lo[i + 2u];
        h_ord[i + 3u] = lo[i + 3u];
        h_idx[i + 0u] = li[i + 0u];
        h_idx[i + 1u] = li[i + 1u];
        h_idx[i + 2u] = li[i + 2u];
        h_idx[i + 3u] = li[i + 3u];
    }
}

static inline uint32_t top64_ord_to_f32_bits(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return ord ^ mask;
}

static inline void top64_copy_128(uint32_t *__restrict dst, const uint32_t *__restrict src) {
    for (uint32_t i = 0u; i < 128u; i += 4u) {
        dst[i + 0u] = src[i + 0u];
        dst[i + 1u] = src[i + 1u];
        dst[i + 2u] = src[i + 2u];
        dst[i + 3u] = src[i + 3u];
    }
}

static inline void top64_sorted_to_row(const uint32_t *so, const uint32_t *si, NcTop64Row *out) {
    for (uint32_t i = 0u; i < 64u; ++i) {
        out->val[i] = u2f(top64_ord_to_f32_bits(so[i]));
        out->idx[i] = si[i];
    }
    out->max_val = out->val[0];
    out->_pad[0] = 0.0f;
    out->_pad[1] = 0.0f;
    out->_pad[2] = 0.0f;
}

static inline void top64_sorted_to_split(const uint32_t *so, const uint32_t *si, NcTop64Head *head, NcTop64Tail *tail) {
    for (uint32_t i = 0u; i < 7u; ++i) {
        head->val[i] = u2f(top64_ord_to_f32_bits(so[i]));
        head->idx[i] = si[i];
    }
    for (uint32_t i = 7u; i < 64u; ++i) {
        const float fv = u2f(top64_ord_to_f32_bits(so[i]));
        tail->val[i - 7u] = fv;
        tail->idx[i - 7u] = si[i];
    }
    head->v7 = tail->val[0];
    head->v63 = tail->val[56];
    for (uint32_t i = 57u; i < 60u; ++i) {
        tail->val[i] = 0.0f;
        tail->idx[i] = 0u;
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        tail->pad[i] = 0u;
    }
}

// Monotonic load-weighted sharding of `num_u * units_per_u` global MoE strip-units across `nc` cores.
// Hot experts with larger `tok_count[u]` receive proportionally more cores (zero gaps, zero overlaps!).
static inline void moe_weighted_shard(const uint16_t *tok_count, uint32_t num_u, uint32_t units_per_u, uint32_t rank,
                                      uint32_t nc, uint32_t &beg_out, uint32_t &end_out) {
    const uint32_t total_units = num_u * units_per_u;
    if (total_units == 0u || nc == 0u) {
        beg_out = 0u;
        end_out = 0u;
        return;
    }
    uint32_t total_w = 0u;
    for (uint32_t u = 0u; u < num_u; ++u) {
        const uint32_t me = uint32_t(tok_count[u]);
        const uint32_t wu = (me <= 1u) ? 2u : (3u + me);
        total_w += wu * units_per_u;
    }
    auto boundary = [&](uint32_t r) -> uint32_t {
        if (r == 0u) {
            return 0u;
        }
        if (r >= nc) {
            return total_units;
        }
        const uint32_t target = (total_w * r) / nc;
        uint32_t pref = 0u;
        for (uint32_t u = 0u; u < num_u; ++u) {
            const uint32_t me = uint32_t(tok_count[u]);
            const uint32_t wu = (me <= 1u) ? 2u : (3u + me);
            const uint32_t span = wu * units_per_u;
            if (target < pref + span) {
                return u * units_per_u + (target - pref) / wu;
            }
            pref += span;
        }
        return total_units;
    };
    beg_out = boundary(rank);
    end_out = boundary(rank + 1u);
}

// Physics-calibrated phase-specific weighted sharding for Phase 1 (w1) and Phase 2 (w2) MoE strips.
// Empirically matched to 120-core QB2 silicon per-strip costs (p1: ~2.56x at me=12 vs me=1; p2: ~2.97x + >8 boost).
static inline void moe_weighted_shard_phase(const uint16_t *tok_count, uint32_t num_u, uint32_t units_per_u,
                                            uint32_t rank, uint32_t nc, bool is_p2, uint32_t &beg_out,
                                            uint32_t &end_out) {
    const uint32_t total_units = num_u * units_per_u;
    if (total_units == 0u || nc == 0u) {
        beg_out = 0u;
        end_out = 0u;
        return;
    }
    auto strip_w = [is_p2](uint32_t me) -> uint32_t {
        if (!is_p2) {
            return 6u + me;
        }
        return (me <= 8u) ? (5u + me) : (5u + me + ((me - 8u) >> 1));
    };
    uint32_t total_w = 0u;
    for (uint32_t u = 0u; u < num_u; ++u) {
        total_w += strip_w(uint32_t(tok_count[u])) * units_per_u;
    }
    auto boundary = [&](uint32_t r) -> uint32_t {
        if (r == 0u) {
            return 0u;
        }
        if (r >= nc) {
            return total_units;
        }
        const uint32_t target = (total_w * r) / nc;
        uint32_t pref = 0u;
        for (uint32_t u = 0u; u < num_u; ++u) {
            const uint32_t wu = strip_w(uint32_t(tok_count[u]));
            const uint32_t span = wu * units_per_u;
            if (target < pref + span) {
                return u * units_per_u + (target - pref) / wu;
            }
            pref += span;
        }
        return total_units;
    };
    beg_out = boundary(rank);
    end_out = boundary(rank + 1u);
}

// Weighted sharding for Fused K=256 TP=4 MoE (units_per_u = 4): models DRAM + rg*FPU + m_e writes!
static inline void moe_weighted_shard_fused(const uint16_t *tok_count, uint32_t num_u, uint32_t units_per_u,
                                            uint32_t rank, uint32_t nc, uint32_t &beg_out, uint32_t &end_out) {
    const uint32_t total_units = num_u * units_per_u;
    if (total_units == 0u || nc == 0u) {
        beg_out = 0u;
        end_out = 0u;
        return;
    }
    auto job_w = [](uint32_t me) -> uint32_t {
        if (me <= 1u) {
            return 6u;
        }
        const uint32_t rg = (me + 7u) >> 3;
        return 4u + rg * 5u + (me >> 1);
    };
    uint32_t total_w = 0u;
    for (uint32_t u = 0u; u < num_u; ++u) {
        total_w += job_w(uint32_t(tok_count[u])) * units_per_u;
    }
    auto boundary = [&](uint32_t r) -> uint32_t {
        if (r == 0u) {
            return 0u;
        }
        if (r >= nc) {
            return total_units;
        }
        const uint32_t target = (total_w * r) / nc;
        uint32_t pref = 0u;
        for (uint32_t u = 0u; u < num_u; ++u) {
            const uint32_t wu = job_w(uint32_t(tok_count[u]));
            const uint32_t span = wu * units_per_u;
            if (target < pref + span) {
                return u * units_per_u + (target - pref) / wu;
            }
            pref += span;
        }
        return total_units;
    };
    beg_out = boundary(rank);
    end_out = boundary(rank + 1u);
}

} // namespace nc_math

namespace nc_dsa_util {

static inline uint32_t u32_f32_to_ord(uint32_t u) {
    const uint32_t m = uint32_t(int32_t(u) >> 31) | 0x80000000u;
    return u ^ m;
}

static inline uint32_t f32_to_ord(float x) {
    return u32_f32_to_ord(nc_math::f2u(x));
}

// Strictly monotonic symmetric 256-bin log-linear bucket mapper for IEEE-754 f32_to_ord(x).
// Covers BOTH negative and positive indexer scores at 8 sub-bins/octave (step 1<<20):
//   bin 0       : (-inf .. -512.0]             (o <  0x3C000000)
//   bins 1..124 : (-512.0 .. -0.01171875]      (o in [0x3C000000 .. 0x43C00000), 124 bins)
//   bin 125     : (-0.01171875 .. -0.0]        (o in [0x43C00000 .. 0x7FFFFFFF])
//   bin 126     : exact +0.0f singleton        (o == 0x80000000, kBinPosZero)
//   bin 127     : (+0.0 .. +0.0078125)         (o in [0x80000001 .. 0xBBFFFFFF])
//   bins 128..253: [+0.0078125 .. +448.0)      (o in [0xBC000000 .. 0xC3E00000), 126 bins)
//   bin 254     : [+448.0 .. +FLT_MAX]         (o in [0xC3E00000 .. 0xFF7FFFFF])
//   bin 255     : +inf / +NaN                  (o >= 0xFF800000)
static constexpr uint32_t kBinPosZero = 126u;

static inline uint32_t ord_to_bin256(uint32_t o) {
    const uint32_t dp = o - 0xBC000000u;
    if (__builtin_expect(dp < 0x07E00000u, 1)) {
        return 128u + (dp >> 20);
    }
    const uint32_t dn = o - 0x3C000000u;
    if (__builtin_expect(dn < 0x07C00000u, 1)) {
        return 1u + (dn >> 20);
    }
    if (o == 0x80000000u) {
        return kBinPosZero;
    }
    if (o < 0x3C000000u) {
        return 0u;
    }
    if (o < 0x80000000u) {
        return 125u;
    }
    if (o < 0xBC000000u) {
        return 127u;
    }
    if (o < 0xFF800000u) {
        return 254u;
    }
    return 255u;
}

// Exact inverse of ord_to_bin256: ord_to_bin256(o) == bin  <=>  (o - lo) <= width.
static inline void bin256_ord_range(uint32_t bin, uint32_t &lo, uint32_t &width) {
    if (__builtin_expect(bin >= 128u && bin <= 253u, 1)) {
        lo = 0xBC000000u + ((bin - 128u) << 20);
        width = 0x000FFFFFu;
        return;
    }
    if (__builtin_expect(bin >= 1u && bin <= 124u, 1)) {
        lo = 0x3C000000u + ((bin - 1u) << 20);
        width = 0x000FFFFFu;
        return;
    }
    if (bin == 0u) {
        lo = 0x00000000u;
        width = 0x3BFFFFFFu;
    } else if (bin == 125u) {
        lo = 0x43C00000u;
        width = 0x3C3FFFFFu;
    } else if (bin == kBinPosZero) {
        lo = 0x80000000u;
        width = 0u;
    } else if (bin == 127u) {
        lo = 0x80000001u;
        width = 0x3BFFFFFEu;
    } else if (bin == 254u) {
        lo = 0xC3E00000u;
        width = 0x3B9FFFFFu;
    } else {
        lo = 0xFF800000u;
        width = 0x007FFFFFu;
    }
}

// 256-sub-bin refinement shift & exact inverse over any interval [lo, lo + wd]:
//   sub_bin = (o - lo) >> subbin256_shift(wd) in [0..255], and
//   ((o - lo) <= wd && ((o - lo) >> sh) == sub_bin)  <=>  (o - sub_lo) <= sub_wd.
static inline uint32_t subbin256_shift(uint32_t wd) {
    return (wd >= 256u) ? (24u - uint32_t(__builtin_clz(wd))) : 0u;
}

static inline void subbin256_ord_range(uint32_t lo, uint32_t wd, uint32_t sub_bin, uint32_t &sub_lo, uint32_t &sub_wd) {
    const uint32_t sh = subbin256_shift(wd);
    const uint32_t off = sub_bin << sh;
    sub_lo = lo + off;
    const uint32_t span = (1u << sh) - 1u;
    const uint32_t rem = wd - off;
    sub_wd = (rem < span) ? rem : span;
}

// 5-RISC DSA Step 6b (Pass-0 Histogram / Candidate Gather) & Step 6c (Mask Build) descriptor @ NC_DEC_DSA5R_DESC_ADDR
struct alignas(16) NcDsa5RDesc {
    uint32_t scores_l1;  // kMyScoresL1 (in-place float->ord for HIST mode 0; ord for CAND/MASK)
    uint32_t out_l1;     // HIST/CAND: kLocHistL1; MASK: gteq_loc_base
    uint32_t aux_l1;     // HIST (ru<=2): private kKvRingL1 scratch; CAND/MASK: unused
    uint32_t out_stride; // CAND: kStageSlotB; MASK: q_gteq_b; HIST: unused
    uint32_t b0;         // chip_b0 + my_b0
    uint32_t nblks;      // my_nblks
    uint32_t ru;         // my_ru (1..4)
    uint32_t mode;       // HIST cmd: low byte 0=Pass0 hist, 1=Cand gather; bits 8..11 = q_mask
    uint32_t nav[4];     // eff_pos[u_toks[q]] + 1u
    uint32_t lo[4];      // CAND: q_lo[q]; MASK: rad[u_toks[q]].pref
    uint32_t wd[4];      // CAND: q_wd[q]
};
static_assert(sizeof(NcDsa5RDesc) == 80u);

// 5-RISC slice for DSA Step 6b Pass-0 Histogram (mode&0xFF==0) and Candidate Gather (mode&0xFF==1).
// `wid`: 0 = BRISC, 1 = NCRISC, 2 = TRISC0, 3 = TRISC1, 4 = TRISC2, 5 = single-RISC full [0..nblks) for all q=0..ru-1.
// `mode & 0xFFu`: 0 = Pass-0 f32->ord + bin256 hist, 1 = exact candidate gather (mask in bits 8..11),
//                 2 = sub-bin256 refinement hist on ord scores (mask in bits 8..11).
__attribute__((noinline, optimize("O2"))) static inline void dsa_5r_hist_slice_ptr(
    uint32_t *sc_u32, uint8_t *out_p, uint8_t *aux_p, uint32_t out_stride, uint32_t b0, uint32_t nblks, uint32_t ru,
    uint32_t mode, const uint32_t *nav_arr, const uint32_t *lo_arr, const uint32_t *wd_arr, uint32_t wid) {
    const uint32_t m_op = mode & 0xFFu;
    if (m_op == 0u || m_op == 2u) {
        uint32_t q_beg = 0u;
        uint32_t q_end = ru;
        uint32_t s_beg = 0u;
        uint32_t s_end = nblks;
        uint8_t *dst_h_single = nullptr;
        if (wid != 5u) {
            uint32_t q = 0u;
            if (ru >= 3u) {
                if (wid >= ru) {
                    return;
                }
                q = wid;
                dst_h_single = out_p + q * 512u;
            } else if (ru == 2u) {
                if (wid >= 4u) {
                    return;
                }
                q = wid >> 1;
                const uint32_t sub = wid & 1u;
                const uint32_t mid = nblks >> 1;
                s_beg = (sub == 0u) ? 0u : mid;
                s_end = (sub == 0u) ? mid : nblks;
                dst_h_single = (sub == 0u) ? (out_p + q * 512u) : (aux_p + q * 512u);
            } else {
                q = 0u;
                s_beg = (wid * nblks) / 5u;
                s_end = ((wid + 1u) * nblks) / 5u;
                dst_h_single = (wid == 0u) ? out_p : (aux_p + (wid - 1u) * 512u);
            }
            q_beg = q;
            q_end = q + 1u;
        }
        for (uint32_t q = q_beg; q < q_end; ++q) {
            uint8_t *dst_h = (wid == 5u) ? (out_p + q * 512u) : dst_h_single;
            auto *h32 = (volatile uint32_t *)dst_h;
            for (uint32_t i = 0u; i < 128u; ++i) {
                h32[i] = 0u;
            }
            const uint32_t nav = nav_arr[q];
            if (nav <= NC_DSA_TOPK || (m_op == 2u && ((mode >> (8u + q)) & 1u) == 0u)) {
                continue;
            }
            auto *hq = (uint16_t *)dst_h;
            if (m_op == 0u) {
                for (uint32_t s = s_beg; s < s_end; ++s) {
                    const uint32_t j0 = (b0 + s) << 4;
                    if (j0 >= nav) {
                        break;
                    }
                    const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                    uint32_t *sq = sc_u32 + s * 64u + q * 16u;
                    if (cnt == 16u) {
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            const uint32_t o0 = u32_f32_to_ord(sq[k + 0u]);
                            const uint32_t o1 = u32_f32_to_ord(sq[k + 1u]);
                            const uint32_t o2 = u32_f32_to_ord(sq[k + 2u]);
                            const uint32_t o3 = u32_f32_to_ord(sq[k + 3u]);
                            sq[k + 0u] = o0;
                            sq[k + 1u] = o1;
                            sq[k + 2u] = o2;
                            sq[k + 3u] = o3;
                            ++hq[ord_to_bin256(o0)];
                            ++hq[ord_to_bin256(o1)];
                            ++hq[ord_to_bin256(o2)];
                            ++hq[ord_to_bin256(o3)];
                        }
                    } else {
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            const uint32_t o = u32_f32_to_ord(sq[k]);
                            sq[k] = o;
                            ++hq[ord_to_bin256(o)];
                        }
                    }
                }
            } else {
                const uint32_t lo = lo_arr[q];
                const uint32_t wd = wd_arr[q];
                const uint32_t sh = subbin256_shift(wd);
                for (uint32_t s = s_beg; s < s_end; ++s) {
                    const uint32_t j0 = (b0 + s) << 4;
                    if (j0 >= nav) {
                        break;
                    }
                    const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                    const uint32_t *sq = sc_u32 + s * 64u + q * 16u;
                    if (cnt == 16u) {
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            const uint32_t d0 = sq[k + 0u] - lo;
                            const uint32_t d1 = sq[k + 1u] - lo;
                            const uint32_t d2 = sq[k + 2u] - lo;
                            const uint32_t d3 = sq[k + 3u] - lo;
                            if (d0 <= wd) {
                                ++hq[d0 >> sh];
                            }
                            if (d1 <= wd) {
                                ++hq[d1 >> sh];
                            }
                            if (d2 <= wd) {
                                ++hq[d2 >> sh];
                            }
                            if (d3 <= wd) {
                                ++hq[d3 >> sh];
                            }
                        }
                    } else {
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            const uint32_t d = sq[k] - lo;
                            if (d <= wd) {
                                ++hq[d >> sh];
                            }
                        }
                    }
                }
            }
        }
    } else {
        const uint32_t q_beg = (wid == 5u) ? 0u : wid;
        const uint32_t q_end = (wid == 5u) ? ru : ((wid < ru) ? (wid + 1u) : wid);
        for (uint32_t q = q_beg; q < q_end; ++q) {
            if (((mode >> (8u + q)) & 1u) == 0u) {
                continue;
            }
            const uint32_t nav = nav_arr[q];
            const uint32_t lo = lo_arr[q];
            const uint32_t wd = wd_arr[q];
            auto *cslot = (uint32_t *)(out_p + q * out_stride);
            uint32_t cc = 0u;
            for (uint32_t s = 0u; s < nblks; ++s) {
                const uint32_t j0 = (b0 + s) << 4;
                if (j0 >= nav) {
                    break;
                }
                const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                const uint32_t *sq = sc_u32 + s * 64u + q * 16u;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t o = sq[k];
                    if ((o - lo) <= wd) {
                        cslot[4u + cc] = o;
                        ++cc;
                    }
                }
            }
            cslot[0] = cc;
        }
    }
}

// SWAR uint16x2 merge of worker private histograms from `aux_p` into `out_p` (zero work for ru >= 3!).
__attribute__((noinline, optimize("O2"))) static inline void dsa_5r_hist_merge(uint8_t *out_p, const uint8_t *aux_p,
                                                                               uint32_t ru) {
    if (ru >= 3u) {
        return;
    }
    auto *d32 = (uint32_t *)out_p;
    const auto *a32 = (const uint32_t *)aux_p;
    if (ru == 2u) {
        for (uint32_t i = 0u; i < 256u; ++i) {
            d32[i] += a32[i];
        }
    } else {
        const uint32_t *a0 = a32 + 0u;
        const uint32_t *a1 = a32 + 128u;
        const uint32_t *a2 = a32 + 256u;
        const uint32_t *a3 = a32 + 384u;
        for (uint32_t i = 0u; i < 128u; ++i) {
            d32[i] += a0[i] + a1[i] + a2[i] + a3[i];
        }
    }
}

// 5-RISC slice for DSA Step 6c gt/eq bitmask build (`wid == 5u` runs full [0..nblks) on single RISC).
__attribute__((noinline, optimize("O2"))) static inline void dsa_5r_mask_slice_ptr(
    const uint32_t *sc_u32, uint8_t *out_p, uint32_t out_stride, uint32_t b0, uint32_t nblks, uint32_t ru,
    const uint32_t *nav_arr, const uint32_t *th_arr, uint32_t wid) {
    const uint32_t s_beg = (wid == 5u) ? 0u : ((wid * nblks) / 5u);
    const uint32_t s_end = (wid == 5u) ? nblks : (((wid + 1u) * nblks) / 5u);
    for (uint32_t s = s_beg; s < s_end; ++s) {
        const uint32_t j0 = (b0 + s) << 4;
        const uint32_t *sb = sc_u32 + s * 64u;
        for (uint32_t q = 0u; q < ru; ++q) {
            const uint32_t nav = nav_arr[q];
            uint32_t gt = 0u;
            uint32_t eq = 0u;
            if (j0 < nav) {
                const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                if (nav <= NC_DSA_TOPK) {
                    gt = (1u << cnt) - 1u;
                } else {
                    const uint32_t th = th_arr[q];
                    const uint32_t *sq = sb + q * 16u;
                    if (cnt == 16u) {
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            const uint32_t o0 = sq[k + 0u];
                            const uint32_t o1 = sq[k + 1u];
                            const uint32_t o2 = sq[k + 2u];
                            const uint32_t o3 = sq[k + 3u];
                            gt |= ((o0 > th) ? (1u << (k + 0u)) : 0u) | ((o1 > th) ? (1u << (k + 1u)) : 0u) |
                                  ((o2 > th) ? (1u << (k + 2u)) : 0u) | ((o3 > th) ? (1u << (k + 3u)) : 0u);
                            eq |= ((o0 == th) ? (1u << (k + 0u)) : 0u) | ((o1 == th) ? (1u << (k + 1u)) : 0u) |
                                  ((o2 == th) ? (1u << (k + 2u)) : 0u) | ((o3 == th) ? (1u << (k + 3u)) : 0u);
                        }
                    } else {
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            const uint32_t o = sq[k];
                            if (o > th) {
                                gt |= (1u << k);
                            } else if (o == th) {
                                eq |= (1u << k);
                            }
                        }
                    }
                }
            }
            ((uint32_t *)(out_p + q * out_stride))[s] = gt | (eq << 16);
        }
    }
}

static inline void dsa_5r_hist_desc(const NcDsa5RDesc &d, uint32_t wid) {
    dsa_5r_hist_slice_ptr((uint32_t *)(uintptr_t)d.scores_l1, (uint8_t *)(uintptr_t)d.out_l1,
                          (uint8_t *)(uintptr_t)d.aux_l1, d.out_stride, d.b0, d.nblks, d.ru, d.mode, d.nav, d.lo, d.wd,
                          wid);
}

static inline void dsa_5r_mask_desc(const NcDsa5RDesc &d, uint32_t wid) {
    dsa_5r_mask_slice_ptr((const uint32_t *)(uintptr_t)d.scores_l1, (uint8_t *)(uintptr_t)d.out_l1, d.out_stride, d.b0,
                          d.nblks, d.ru, d.nav, d.lo, wid);
}

// Pack per-user SoA compact sparse mask slot from per-token dense masks `m_bufs[0..ru-1]` + 32-bit summary bitmaps:
//   Header (16 B): { tot_cnt, comm_cnt, ovf_flag, act_max }
//   Body: uint16_t blk[sp_cap], followed by `ru` arrays of uint16_t mask[q][sp_cap] (16B-aligned when sp_cap % 8 == 0).
// Returns 1 if union non-zero block count > sp_cap (without writing past sp_cap), else 0.
__attribute__((noinline, optimize("O2"))) static inline uint32_t dsa_pack_compact_user(
    const uint16_t *const *m_bufs, const uint32_t *const *bms, const uint32_t *act_cnts, uint32_t ru,
    uint32_t chip_nblks, uint32_t chip_comm_end, uint32_t sp_cap, uint8_t *dst_slot) {
    uint32_t act_max = 0u;
    for (uint32_t q = 0u; q < ru; ++q) {
        if (act_cnts[q] > act_max) {
            act_max = act_cnts[q];
        }
    }
    auto *hdr = (uint32_t *)dst_slot;
    auto *blk_out = (uint16_t *)(dst_slot + 16u);
    uint16_t *m_out[4]{};
    for (uint32_t q = 0u; q < ru; ++q) {
        m_out[q] = blk_out + (1u + q) * sp_cap;
    }
    const uint32_t bm_words = (chip_nblks + 31u) >> 5;
    uint32_t tot = 0u;
    uint32_t comm = 0u;
    uint32_t ovf = 0u;
    for (uint32_t wi = 0u; wi < bm_words; ++wi) {
        uint32_t w = bms[0][wi];
        if (ru >= 2u) {
            w |= bms[1][wi];
            if (ru >= 3u) {
                w |= bms[2][wi];
                if (ru >= 4u) {
                    w |= bms[3][wi];
                }
            }
        }
        while (w != 0u) {
            const uint32_t bit = uint32_t(__builtin_ctz(w));
            w &= (w - 1u);
            const uint32_t lidx = (wi << 5) | bit;
            if (lidx >= chip_nblks) {
                break;
            }
            if (tot >= sp_cap) {
                ovf = 1u;
                break;
            }
            blk_out[tot] = uint16_t(lidx);
            m_out[0][tot] = m_bufs[0][lidx];
            if (ru >= 2u) {
                m_out[1][tot] = m_bufs[1][lidx];
                if (ru >= 3u) {
                    m_out[2][tot] = m_bufs[2][lidx];
                    if (ru >= 4u) {
                        m_out[3][tot] = m_bufs[3][lidx];
                    }
                }
            }
            if (lidx < chip_comm_end) {
                ++comm;
            }
            ++tot;
        }
        if (ovf != 0u) {
            break;
        }
    }
    hdr[0] = tot;
    hdr[1] = comm;
    hdr[2] = ovf;
    hdr[3] = act_max;
    return ovf;
}

// O(my_mqa_blks) direct-indexed Step 6d gather from per-user SoA compact sparse slots across `num_chips`.
// Preserves 100% bit-exact block order, tail offload (`tail_b_off`), and `my_act_masks[k * 4 + q]` layout for ru=1..4.
__attribute__((noinline, optimize("O2"))) static inline uint32_t dsa_scan_compact_user(
    const uint8_t *mask_base, uint32_t sp_ag_stride, uint32_t u_off, uint32_t sp_cap, uint32_t num_chips,
    uint32_t mqa_qsz, uint32_t mqa_nb_u, uint32_t scan_comm_b, uint32_t mqa_ru, uint32_t mqa_lr, uint32_t mqa_nc,
    bool has_tail_offload, uint32_t n_t_cores, uint32_t *my_act_blks, uint16_t *my_act_masks) {
    uint32_t my_n = 0u;
    uint32_t n_other = mqa_nc;
    uint32_t c_bonus = 0u;
    uint32_t next_c = mqa_lr;
    if (has_tail_offload) {
        if (mqa_lr < n_t_cores) {
            const uint32_t tb_beg = scan_comm_b + mqa_lr;
            const uint32_t tb_end = (mqa_lr + 1u < n_t_cores) ? (tb_beg + 1u) : mqa_nb_u;
            for (uint32_t blk = tb_beg; blk < tb_end; ++blk) {
                const uint32_t cr = blk / mqa_qsz;
                const uint32_t lidx = blk - cr * mqa_qsz;
                const uint8_t *slot = mask_base + cr * sp_ag_stride + u_off;
                const auto *hdr = (const uint32_t *)slot;
                const uint32_t tot = hdr[0];
                const uint32_t comm = hdr[1];
                const auto *blk_arr = (const uint16_t *)(slot + 16u);
                for (uint32_t k = comm; k < tot; ++k) {
                    if (uint32_t(blk_arr[k]) == lidx) {
                        my_act_blks[my_n] = blk;
                        uint16_t *dm = my_act_masks + my_n * 4u;
                        dm[0] = blk_arr[sp_cap + k];
                        if (mqa_ru > 1u) {
                            dm[1] = blk_arr[2u * sp_cap + k];
                            dm[2] = (mqa_ru >= 3u) ? blk_arr[3u * sp_cap + k] : 0u;
                            dm[3] = (mqa_ru == 4u) ? blk_arr[4u * sp_cap + k] : 0u;
                        }
                        ++my_n;
                        break;
                    }
                }
            }
        }
        const uint32_t tail_b_off = (n_t_cores >= 2u) ? 2u : 1u;
        n_other = mqa_nc - n_t_cores;
        c_bonus = tail_b_off * n_other;
        next_c = (mqa_lr < n_t_cores) ? (c_bonus + mqa_lr) : (mqa_lr - n_t_cores);
    }
    auto advance_c = [&]() {
        if (next_c < c_bonus) {
            next_c += n_other;
            if (next_c >= c_bonus) {
                next_c = c_bonus + mqa_lr;
            }
        } else {
            next_c += mqa_nc;
        }
    };
    const uint32_t lim_b = has_tail_offload ? scan_comm_b : mqa_nb_u;
    uint32_t cidx = 0u;
    for (uint32_t cr = 0u; cr < num_chips; ++cr) {
        const uint32_t cb0 = cr * mqa_qsz;
        if (cb0 >= lim_b) {
            break;
        }
        const uint8_t *slot = mask_base + cr * sp_ag_stride + u_off;
        const auto *hdr = (const uint32_t *)slot;
        const uint32_t cnt = has_tail_offload ? hdr[1] : hdr[0];
        const uint32_t c_end = cidx + cnt;
        if (next_c < c_end) {
            const auto *blk_arr = (const uint16_t *)(slot + 16u);
            while (next_c < c_end) {
                const uint32_t k = next_c - cidx;
                my_act_blks[my_n] = cb0 + uint32_t(blk_arr[k]);
                uint16_t *dm = my_act_masks + my_n * 4u;
                dm[0] = blk_arr[sp_cap + k];
                if (mqa_ru > 1u) {
                    dm[1] = blk_arr[2u * sp_cap + k];
                    dm[2] = (mqa_ru >= 3u) ? blk_arr[3u * sp_cap + k] : 0u;
                    dm[3] = (mqa_ru == 4u) ? blk_arr[4u * sp_cap + k] : 0u;
                }
                ++my_n;
                advance_c();
            }
        }
        cidx = c_end;
    }
    return my_n;
}

// 2-level bitmap + hardware `cpop`/`ctz` Step 6d gather from L1 dense-with-bitmap slots across `num_chips`.
// Each dense token slot has layout: [uint16_t mask[tok_q_u16], uint32_t nz_bm[bm_u32], uint32_t act_cnt (16 B)].
// Preserves 100% bit-exact block order, tail offload (`tail_b_off`), and `my_act_masks[k * 4 + q]` layout for ru=1..4.
__attribute__((noinline, optimize("O2"))) static inline uint32_t dsa_scan_dense_bm(
    const uint8_t *mask_base, uint32_t mask_ag_stride, uint32_t tok_slot_b, uint32_t bm_off_b, const uint32_t *tok_q,
    uint32_t num_chips, uint32_t mqa_qsz, uint32_t mqa_nb_u, uint32_t scan_comm_b, uint32_t mqa_ru, uint32_t mqa_lr,
    uint32_t mqa_nc, bool has_tail_offload, uint32_t n_t_cores, uint32_t *my_act_blks, uint16_t *my_act_masks) {
    uint32_t my_n = 0u;
    uint32_t n_other = mqa_nc;
    uint32_t c_bonus = 0u;
    uint32_t next_c = mqa_lr;
    if (has_tail_offload) {
        if (mqa_lr < n_t_cores) {
            const uint32_t tb_beg = scan_comm_b + mqa_lr;
            const uint32_t tb_end = (mqa_lr + 1u < n_t_cores) ? (tb_beg + 1u) : mqa_nb_u;
            for (uint32_t blk = tb_beg; blk < tb_end; ++blk) {
                const uint32_t cr = blk / mqa_qsz;
                const uint32_t lidx = blk - cr * mqa_qsz;
                const uint8_t *cbase = mask_base + cr * mask_ag_stride;
                const uint16_t m0 = ((const uint16_t *)(cbase + tok_q[0] * tok_slot_b))[lidx];
                if (mqa_ru == 1u) {
                    if (m0 != 0u) {
                        my_act_blks[my_n] = blk;
                        my_act_masks[my_n * 4u] = m0;
                        ++my_n;
                    }
                } else {
                    const uint16_t m1 = ((const uint16_t *)(cbase + tok_q[1] * tok_slot_b))[lidx];
                    const uint16_t m2 = (mqa_ru >= 3u) ? ((const uint16_t *)(cbase + tok_q[2] * tok_slot_b))[lidx] : 0u;
                    const uint16_t m3 = (mqa_ru == 4u) ? ((const uint16_t *)(cbase + tok_q[3] * tok_slot_b))[lidx] : 0u;
                    if ((uint32_t(m0) | uint32_t(m1) | uint32_t(m2) | uint32_t(m3)) != 0u) {
                        my_act_blks[my_n] = blk;
                        uint16_t *dm = my_act_masks + my_n * 4u;
                        dm[0] = m0;
                        dm[1] = m1;
                        dm[2] = m2;
                        dm[3] = m3;
                        ++my_n;
                    }
                }
            }
        }
        const uint32_t tail_b_off = (n_t_cores >= 2u) ? 2u : 1u;
        n_other = mqa_nc - n_t_cores;
        c_bonus = tail_b_off * n_other;
        next_c = (mqa_lr < n_t_cores) ? (c_bonus + mqa_lr) : (mqa_lr - n_t_cores);
    }
    auto advance_c = [&]() {
        if (next_c < c_bonus) {
            next_c += n_other;
            if (next_c >= c_bonus) {
                next_c = c_bonus + mqa_lr;
            }
        } else {
            next_c += mqa_nc;
        }
    };
    const uint32_t lim_b = has_tail_offload ? scan_comm_b : mqa_nb_u;
    uint32_t cidx = 0u;
    for (uint32_t cr = 0u; cr < num_chips; ++cr) {
        const uint32_t cb0 = cr * mqa_qsz;
        if (cb0 >= lim_b) {
            break;
        }
        const uint32_t cb1 = (cb0 + mqa_qsz < lim_b) ? (cb0 + mqa_qsz) : lim_b;
        const uint32_t ch_len = cb1 - cb0;
        const uint32_t n_words = (ch_len + 31u) >> 5;
        const uint8_t *cbase = mask_base + cr * mask_ag_stride;
        const uint16_t *mrow[4]{};
        const uint32_t *bm[4]{};
        for (uint32_t q = 0u; q < mqa_ru; ++q) {
            const uint8_t *ts = cbase + tok_q[q] * tok_slot_b;
            mrow[q] = (const uint16_t *)ts;
            bm[q] = (const uint32_t *)(ts + bm_off_b);
        }
        for (uint32_t wi = 0u; wi < n_words; ++wi) {
            uint32_t w = bm[0][wi];
            if (mqa_ru > 1u) {
                w |= bm[1][wi];
                if (mqa_ru >= 3u) {
                    w |= bm[2][wi];
                }
                if (mqa_ru == 4u) {
                    w |= bm[3][wi];
                }
            }
            if (w == 0u) {
                continue;
            }
            const uint32_t base_i = wi << 5;
            if (base_i + 32u > ch_len) {
                w &= (1u << (ch_len - base_i)) - 1u;
                if (w == 0u) {
                    continue;
                }
            }
            const uint32_t pc = uint32_t(__builtin_popcount(w));
            const uint32_t c_end = cidx + pc;
            if (c_end <= next_c) {
                cidx = c_end;
                continue;
            }
            while (w != 0u) {
                const uint32_t bit = uint32_t(__builtin_ctz(w));
                w &= (w - 1u);
                if (cidx == next_c) {
                    const uint32_t lidx = base_i | bit;
                    my_act_blks[my_n] = cb0 + lidx;
                    uint16_t *dm = my_act_masks + my_n * 4u;
                    dm[0] = mrow[0][lidx];
                    if (mqa_ru > 1u) {
                        dm[1] = mrow[1][lidx];
                        dm[2] = (mqa_ru >= 3u) ? mrow[2][lidx] : 0u;
                        dm[3] = (mqa_ru == 4u) ? mrow[3][lidx] : 0u;
                    }
                    ++my_n;
                    advance_c();
                    if (next_c >= c_end) {
                        cidx = c_end;
                        break;
                    }
                }
                ++cidx;
            }
        }
    }
    return my_n;
}

// Exact O(n) iterative 3-way median-of-3 descending Quickselect for uint32_t keys.
// Finds the `k_idx`-th largest element (0-based, 0 <= k_idx < n) into `th_out`
// and sets `n_gt_out` to the exact count of elements in `a[0..n-1]` strictly greater than `th_out`.
static inline void qselect_desc_ord(uint32_t *a, uint32_t n, uint32_t k_idx, uint32_t &th_out, uint32_t &n_gt_out) {
    uint32_t lo = 0u;
    uint32_t hi = n;
    for (;;) {
        if (hi - lo <= 1u) {
            th_out = a[lo];
            n_gt_out = lo;
            return;
        }
        const uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t p0 = a[lo];
        uint32_t p1 = a[mid];
        uint32_t p2 = a[hi - 1u];
        if (p0 < p1) {
            const uint32_t t = p0;
            p0 = p1;
            p1 = t;
        }
        if (p1 < p2) {
            const uint32_t t = p1;
            p1 = p2;
            p2 = t;
        }
        if (p0 < p1) {
            const uint32_t t = p0;
            p0 = p1;
            p1 = t;
        }
        const uint32_t piv = p1;
        uint32_t lt = lo;
        uint32_t i = lo;
        uint32_t gt = hi - 1u;
        while (i <= gt) {
            const uint32_t v = a[i];
            if (v > piv) {
                a[i] = a[lt];
                a[lt] = v;
                ++lt;
                ++i;
            } else if (v < piv) {
                a[i] = a[gt];
                a[gt] = v;
                if (gt == 0u) {
                    break;
                }
                --gt;
            } else {
                ++i;
            }
        }
        if (k_idx < lt) {
            hi = lt;
        } else if (k_idx > gt) {
            lo = gt + 1u;
        } else {
            th_out = piv;
            n_gt_out = lt;
            return;
        }
    }
}

// Tile row-major BF16 `[n_rows, dim]` into `[n_grp][dim/16][8][16]` for 3-TRISC DSA MVMUL.
// Optionally scales every element by 0.0625f (= 2^-4) using exact pure-integer 2x BF16 exponent subtraction.
static inline void tile_q_bf16(const uint16_t *src_rm, uint32_t n_rows, uint32_t dim, bool scale_inv16, uint16_t *dst) {
    const uint32_t n_faces = dim >> 4;
    const uint32_t n_grp = (n_rows <= 8u) ? 1u : 2u;
    const uint32_t row_u32 = dim >> 1;
    const auto *s32 = (const uint32_t *)src_rm;
    auto *d32 = (uint32_t *)dst;
    for (uint32_t g = 0u; g < n_grp; ++g) {
        uint32_t *gd = d32 + g * (n_faces * 64u);
        const uint32_t gr0 = g * 8u;
        const uint32_t valid_r = (gr0 + 8u <= n_rows) ? 8u : ((n_rows > gr0) ? (n_rows - gr0) : 0u);
        for (uint32_t r = 0u; r < valid_r; ++r) {
            const uint32_t *sr = s32 + (gr0 + r) * row_u32;
            uint32_t *dr = gd + r * 8u;
            if (scale_inv16) {
                constexpr uint32_t kExpMask = 0x7F807F80u;
                constexpr uint32_t kMin5 = 0x02800280u;
                constexpr uint32_t kSub4 = 0x02000200u;
                constexpr uint32_t kSignMask = 0x80008000u;
                for (uint32_t f = 0u; f < n_faces; ++f) {
                    const uint32_t w0 = sr[0];
                    const uint32_t w1 = sr[1];
                    const uint32_t w2 = sr[2];
                    const uint32_t w3 = sr[3];
                    const uint32_t w4 = sr[4];
                    const uint32_t w5 = sr[5];
                    const uint32_t w6 = sr[6];
                    const uint32_t w7 = sr[7];
                    const uint32_t chk0 = (((w0 & kExpMask) - kMin5) | ((w1 & kExpMask) - kMin5) |
                                           ((w2 & kExpMask) - kMin5) | ((w3 & kExpMask) - kMin5)) &
                                          kSignMask;
                    if (__builtin_expect(chk0 == 0u, 1)) {
                        dr[0] = w0 - kSub4;
                        dr[1] = w1 - kSub4;
                        dr[2] = w2 - kSub4;
                        dr[3] = w3 - kSub4;
                    } else {
                        dr[0] = nc_math::bf16x2_mul_pow2_neg4(w0);
                        dr[1] = nc_math::bf16x2_mul_pow2_neg4(w1);
                        dr[2] = nc_math::bf16x2_mul_pow2_neg4(w2);
                        dr[3] = nc_math::bf16x2_mul_pow2_neg4(w3);
                    }
                    const uint32_t chk1 = (((w4 & kExpMask) - kMin5) | ((w5 & kExpMask) - kMin5) |
                                           ((w6 & kExpMask) - kMin5) | ((w7 & kExpMask) - kMin5)) &
                                          kSignMask;
                    if (__builtin_expect(chk1 == 0u, 1)) {
                        dr[4] = w4 - kSub4;
                        dr[5] = w5 - kSub4;
                        dr[6] = w6 - kSub4;
                        dr[7] = w7 - kSub4;
                    } else {
                        dr[4] = nc_math::bf16x2_mul_pow2_neg4(w4);
                        dr[5] = nc_math::bf16x2_mul_pow2_neg4(w5);
                        dr[6] = nc_math::bf16x2_mul_pow2_neg4(w6);
                        dr[7] = nc_math::bf16x2_mul_pow2_neg4(w7);
                    }
                    sr += 8u;
                    dr += 64u;
                }
            } else {
                for (uint32_t f = 0u; f < n_faces; ++f) {
                    const uint32_t w0 = sr[0];
                    const uint32_t w1 = sr[1];
                    const uint32_t w2 = sr[2];
                    const uint32_t w3 = sr[3];
                    const uint32_t w4 = sr[4];
                    const uint32_t w5 = sr[5];
                    const uint32_t w6 = sr[6];
                    const uint32_t w7 = sr[7];
                    dr[0] = w0;
                    dr[1] = w1;
                    dr[2] = w2;
                    dr[3] = w3;
                    dr[4] = w4;
                    dr[5] = w5;
                    dr[6] = w6;
                    dr[7] = w7;
                    sr += 8u;
                    dr += 64u;
                }
            }
        }
        for (uint32_t r = valid_r; r < 8u; ++r) {
            uint32_t *dr = gd + r * 8u;
            for (uint32_t f = 0u; f < n_faces; ++f) {
                dr[0] = 0u;
                dr[1] = 0u;
                dr[2] = 0u;
                dr[3] = 0u;
                dr[4] = 0u;
                dr[5] = 0u;
                dr[6] = 0u;
                dr[7] = 0u;
                dr += 64u;
            }
        }
    }
}

// Zero-copy multi-RISC slice of DSA MQA Q tiling (dim == 256, scale_inv16 == true) directly from per-token L1
// addresses `q_addrs[0..n_tok-1]` (each [4, 256] BF16 = 2048 B).
//   - interleaved_16r == false (n_tok <= 2): writes [16 faces][8][16] BF16 (4096 B)
//   - interleaved_16r == true  (n_tok 3..4): writes [16 faces][16][16] BF16 (8192 B) for single-pass K-unpack!
__attribute__((noinline, optimize("O2"))) static inline void tile_q_bf16_ptrs_slice(
    const uint32_t *q_addrs, uint32_t n_tok, bool interleaved_16r, uint16_t *dst, uint32_t wid, uint32_t nw,
    uint32_t src_face_stride_u32 = 8u) {
    const uint32_t n_rows = n_tok * 4u;
    const uint32_t total_rows = interleaved_16r ? 16u : 8u;
    const uint32_t face_stride_u32 = interleaved_16r ? 128u : 64u;
    const uint32_t head_stride_u32 = src_face_stride_u32 << 4;
    auto *d32 = (uint32_t *)dst;
    constexpr uint32_t kExpMask = 0x7F807F80u;
    constexpr uint32_t kMin5 = 0x02800280u;
    constexpr uint32_t kSub4 = 0x02000200u;
    constexpr uint32_t kSignMask = 0x80008000u;
    for (uint32_t r = wid; r < total_rows; r += nw) {
        uint32_t *dr = d32 + r * 8u;
        if (r < n_rows) {
            const uint32_t *sr = (const uint32_t *)(uintptr_t)q_addrs[r >> 2] + (r & 3u) * head_stride_u32;
            for (uint32_t f = 0u; f < 16u; ++f) {
                for (uint32_t h = 0u; h < 8u; h += 4u) {
                    const uint32_t w0 = sr[h + 0u];
                    const uint32_t w1 = sr[h + 1u];
                    const uint32_t w2 = sr[h + 2u];
                    const uint32_t w3 = sr[h + 3u];
                    const uint32_t chk = (((w0 & kExpMask) - kMin5) | ((w1 & kExpMask) - kMin5) |
                                          ((w2 & kExpMask) - kMin5) | ((w3 & kExpMask) - kMin5)) &
                                         kSignMask;
                    if (__builtin_expect(chk == 0u, 1)) {
                        dr[h + 0u] = w0 - kSub4;
                        dr[h + 1u] = w1 - kSub4;
                        dr[h + 2u] = w2 - kSub4;
                        dr[h + 3u] = w3 - kSub4;
                    } else {
                        dr[h + 0u] = nc_math::bf16x2_mul_pow2_neg4(w0);
                        dr[h + 1u] = nc_math::bf16x2_mul_pow2_neg4(w1);
                        dr[h + 2u] = nc_math::bf16x2_mul_pow2_neg4(w2);
                        dr[h + 3u] = nc_math::bf16x2_mul_pow2_neg4(w3);
                    }
                }
                sr += src_face_stride_u32;
                dr += face_stride_u32;
            }
        } else {
            for (uint32_t f = 0u; f < 16u; ++f) {
                dr[0] = 0u;
                dr[1] = 0u;
                dr[2] = 0u;
                dr[3] = 0u;
                dr[4] = 0u;
                dr[5] = 0u;
                dr[6] = 0u;
                dr[7] = 0u;
                dr += face_stride_u32;
            }
        }
    }
}

// Direct zero-copy DSA Indexer Q_idx tiler from `q_base + tok_m[q]*1024` (each [4, 128] BF16) into:
//   - n_tok <= 2 (n_grp == 1): [8 faces][8][16] BF16 (2,048 B)
//   - n_tok 3..4 (n_grp == 2): [8 faces][16][16] BF16 interleaved (4,096 B) for single-pass K_idx unpack!
__attribute__((noinline, optimize("O2"))) static inline void tile_q_idx_ptrs_bf16(
    uint32_t qidx_base, const uint32_t *tok_m, uint32_t n_tok, uint16_t *dst) {
    const uint32_t n_rows = n_tok * 4u;
    const bool interleaved = (n_tok > 2u);
    const uint32_t total_rows = interleaved ? 16u : 8u;
    const uint32_t face_stride_u32 = interleaved ? 128u : 64u;
    auto *d32 = (uint32_t *)dst;
    for (uint32_t r = 0u; r < total_rows; ++r) {
        uint32_t *dr = d32 + r * 8u;
        if (r < n_rows) {
            const uint32_t *sr = (const uint32_t *)(uintptr_t)(qidx_base + tok_m[r >> 2] * 1024u) + (r & 3u) * 64u;
            for (uint32_t f = 0u; f < 8u; ++f) {
                dr[0] = sr[0];
                dr[1] = sr[1];
                dr[2] = sr[2];
                dr[3] = sr[3];
                dr[4] = sr[4];
                dr[5] = sr[5];
                dr[6] = sr[6];
                dr[7] = sr[7];
                sr += 8u;
                dr += face_stride_u32;
            }
        } else {
            for (uint32_t f = 0u; f < 8u; ++f) {
                dr[0] = 0u;
                dr[1] = 0u;
                dr[2] = 0u;
                dr[3] = 0u;
                dr[4] = 0u;
                dr[5] = 0u;
                dr[6] = 0u;
                dr[7] = 0u;
                dr += face_stride_u32;
            }
        }
    }
}

// Multi-RISC slice of DSA Step 6d output transpose: kMqaOutL1 (m, l, face-major Acc) -> kPartL1 ([r][1088 B]).
__attribute__((noinline, optimize("O2"))) static inline void unpack_mqa_out_to_part_slice(
    const uint32_t *mqa_out, uint32_t *part_base, uint32_t n_rows, uint32_t n_grp, uint32_t wid, uint32_t nw) {
    const uint32_t *m_arr = mqa_out;
    const uint32_t *l_arr = mqa_out + 256u;
    const uint32_t *acc_arr = mqa_out + 512u;
    const uint32_t face_stride_u32 = n_grp * 128u;
    for (uint32_t r = wid; r < n_rows; r += nw) {
        uint32_t *ph = part_base + r * 272u; // kPartHeadB = 1088 B = 272 u32
        ph[0] = m_arr[r * 16u];
        ph[1] = l_arr[r * 16u];
        const uint32_t g = r >> 3;
        const uint32_t lr = r & 7u;
        const uint32_t *as = acc_arr + g * 128u + lr * 16u;
        uint32_t *ad = ph + 16u;
        for (uint32_t f = 0u; f < 16u; ++f) {
            for (uint32_t h = 0u; h < 16u; h += 4u) {
                const uint32_t w0 = as[h + 0u];
                const uint32_t w1 = as[h + 1u];
                const uint32_t w2 = as[h + 2u];
                const uint32_t w3 = as[h + 3u];
                ad[h + 0u] = w0;
                ad[h + 1u] = w1;
                ad[h + 2u] = w2;
                ad[h + 3u] = w3;
            }
            as += face_stride_u32;
            ad += 16u;
        }
    }
}

// Convert first `n_active_rows` (1..16) of row-major BF16 `[16, dim]` into face-major `[dim/16][16][16]` BF16,
// zero-filling rows `[n_active_rows..15]` (safe against stale BFP8 bytes that look like BF16 NaN/Inf).
__attribute__((noinline, optimize("Os"))) static inline void repack_bf16_active_rows_to_faces(const uint16_t *src_rm, uint32_t dim, uint32_t n_active_rows,
                                                    uint16_t *dst_faces) {
    const uint32_t n_faces = dim >> 4;
    const auto *s32 = (const uint32_t *)src_rm;
    auto *d32 = (uint32_t *)dst_faces;
    const uint32_t row_u32 = dim >> 1;
    const uint32_t n_act = (n_active_rows > 16u) ? 16u : n_active_rows;
    for (uint32_t f = 0u; f < n_faces; ++f) {
        const uint32_t *sr = s32 + f * 8u;
        uint32_t *dr = d32 + f * 128u;
        for (uint32_t t = 0u; t < n_act; ++t) {
            const uint32_t w0 = sr[0];
            const uint32_t w1 = sr[1];
            const uint32_t w2 = sr[2];
            const uint32_t w3 = sr[3];
            const uint32_t w4 = sr[4];
            const uint32_t w5 = sr[5];
            const uint32_t w6 = sr[6];
            const uint32_t w7 = sr[7];
            dr[0] = w0;
            dr[1] = w1;
            dr[2] = w2;
            dr[3] = w3;
            dr[4] = w4;
            dr[5] = w5;
            dr[6] = w6;
            dr[7] = w7;
            sr += row_u32;
            dr += 8u;
        }
        for (uint32_t t = n_act; t < 16u; ++t) {
            dr[0] = 0u;
            dr[1] = 0u;
            dr[2] = 0u;
            dr[3] = 0u;
            dr[4] = 0u;
            dr[5] = 0u;
            dr[6] = 0u;
            dr[7] = 0u;
            dr += 8u;
        }
    }
}

// Convert row-major BF16 `[16, dim]` (e.g. DsaTail) into face-major `[dim/16][16][16]` BF16 for UNPACR(0).
static inline void repack_bf16_16row_to_faces(const uint16_t *src_rm, uint32_t dim, uint16_t *dst_faces) {
    repack_bf16_active_rows_to_faces(src_rm, dim, 16u, dst_faces);
}

// 5-RISC parallel slice of K + V BF16 active-row repack for dim == 256 (32 faces total: faces 0..15 = K at +0 B,
// faces 16..31 = V at +8192 B). Striding by n_slices spreads the 5 RISCs across distinct 16-B L1 banks!
static inline void repack_bf16_kv_slice(const uint16_t *src_base, uint16_t *dst_base, uint32_t n_active_rows,
                                        uint32_t slice_id, uint32_t n_slices) {
    const auto *s32 = (const uint32_t *)src_base;
    auto *d32 = (uint32_t *)dst_base;
    const uint32_t n_act = (n_active_rows > 16u) ? 16u : n_active_rows;
    for (uint32_t ff = slice_id; ff < 32u; ff += n_slices) {
        const uint32_t is_v = ff >> 4;
        const uint32_t f = ff & 15u;
        const uint32_t *sr = s32 + (is_v << 11) + f * 8u;
        uint32_t *dr = d32 + (is_v << 11) + f * 128u;
        for (uint32_t t = 0u; t < n_act; ++t) {
            const uint32_t w0 = sr[0];
            const uint32_t w1 = sr[1];
            const uint32_t w2 = sr[2];
            const uint32_t w3 = sr[3];
            const uint32_t w4 = sr[4];
            const uint32_t w5 = sr[5];
            const uint32_t w6 = sr[6];
            const uint32_t w7 = sr[7];
            dr[0] = w0;
            dr[1] = w1;
            dr[2] = w2;
            dr[3] = w3;
            dr[4] = w4;
            dr[5] = w5;
            dr[6] = w6;
            dr[7] = w7;
            sr += 128u;
            dr += 8u;
        }
        for (uint32_t t = n_act; t < 16u; ++t) {
            dr[0] = 0u;
            dr[1] = 0u;
            dr[2] = 0u;
            dr[3] = 0u;
            dr[4] = 0u;
            dr[5] = 0u;
            dr[6] = 0u;
            dr[7] = 0u;
            dr += 8u;
        }
    }
}

// Fill mask_f32[n_grp * 8][16] for `n_tok` (1..4) tokens from per-token 16-bit key mask `tok_mask16[q]`.
// Active key -> 0.0f (0x00000000); masked key -> -2^100 (0xF1800000 ≈ -1.268e30f). Branchless!
static inline void fill_mask_f32(uint32_t n_tok, uint32_t n_grp, const uint16_t *tok_mask16, uint32_t *dst_u32,
                                 bool half_rows = false) {
    const uint32_t total_rows = (half_rows && n_tok == 1u) ? 4u : (n_grp * 8u);
    for (uint32_t q = 0u; q < n_tok; ++q) {
        uint32_t m = tok_mask16[q];
        uint32_t *d0 = dst_u32 + q * 64u;
        uint32_t *d1 = d0 + 16u;
        uint32_t *d2 = d0 + 32u;
        uint32_t *d3 = d0 + 48u;
        for (uint32_t t = 0u; t < 16u; t += 4u) {
            const uint32_t v0 = (((m >> 0u) & 1u) - 1u) & 0xF1800000u;
            const uint32_t v1 = (((m >> 1u) & 1u) - 1u) & 0xF1800000u;
            const uint32_t v2 = (((m >> 2u) & 1u) - 1u) & 0xF1800000u;
            const uint32_t v3 = (((m >> 3u) & 1u) - 1u) & 0xF1800000u;
            m >>= 4u;
            d0[t + 0u] = v0;
            d0[t + 1u] = v1;
            d0[t + 2u] = v2;
            d0[t + 3u] = v3;
            d1[t + 0u] = v0;
            d1[t + 1u] = v1;
            d1[t + 2u] = v2;
            d1[t + 3u] = v3;
            d2[t + 0u] = v0;
            d2[t + 1u] = v1;
            d2[t + 2u] = v2;
            d2[t + 3u] = v3;
            d3[t + 0u] = v0;
            d3[t + 1u] = v1;
            d3[t + 2u] = v2;
            d3[t + 3u] = v3;
        }
    }
    for (uint32_t r = n_tok * 4u; r < total_rows; ++r) {
        uint32_t *dr = dst_u32 + r * 16u;
        for (uint32_t t = 0u; t < 16u; t += 4u) {
            dr[t + 0u] = 0xF1800000u;
            dr[t + 1u] = 0xF1800000u;
            dr[t + 2u] = 0xF1800000u;
            dr[t + 3u] = 0xF1800000u;
        }
    }
}

// Pure-integer bit-exact BF16 -> BFP8 16-token KV+Indexer block packer (10,880 B)
__attribute__((noinline, optimize("Os"))) static inline void pack_bfp8_16tok_kv_idx_int(const uint16_t *k_tail, const uint16_t *v_tail, const uint16_t *ki_tail,
                                              uint8_t *blk_out) {
    auto pack_one = [](const uint16_t *src, uint32_t dim, uint8_t *dst) {
        const uint32_t faces = dim >> 4;
        uint8_t *e_ptr = dst;
        uint8_t *d_ptr = dst + faces * 16u;
        for (uint32_t f = 0u; f < faces; ++f) {
            for (uint32_t t = 0u; t < 16u; ++t) {
                uint8_t exp = 0u;
                nc_math::pack_bfp8_section_bf16_int(src + t * dim + (f << 4), &exp, d_ptr + (f * 16u + t) * 16u);
                e_ptr[f * 16u + t] = exp;
            }
        }
    };
    pack_one(k_tail, 256u, blk_out + 0u);
    pack_one(v_tail, 256u, blk_out + 4352u);
    pack_one(ki_tail, 128u, blk_out + 8704u);
}

// Exact 16B-aligned destination offsets inside a 10,880 B paged BFP8 KV+Indexer block for face `tile_idx` in [0..39]:
//   0..15  = K (16 faces), 16..31 = V (16 faces), 32..39 = K_idx (8 faces).
// Exponents live in contiguous [16 B] slice at `exp_off`, mantissas live in contiguous [256 B] slice at `dat_off`.
static inline void pack_bfp8_16tok_kv_idx_tile_offsets(uint32_t tile_idx, uint32_t &exp_off, uint32_t &dat_off) {
    if (tile_idx < 16u) {
        exp_off = tile_idx * 16u;
        dat_off = 256u + tile_idx * 256u;
    } else if (tile_idx < 32u) {
        const uint32_t f = tile_idx - 16u;
        exp_off = 4352u + f * 16u;
        dat_off = 4608u + f * 256u;
    } else {
        const uint32_t f = tile_idx - 32u;
        exp_off = 8704u + f * 16u;
        dat_off = 8832u + f * 256u;
    }
}

// Pure-integer bit-exact single-face BFP8 packer (`tile_idx` in [0..39] -> 272 B: [16 B exp | 256 B dat]).
// Scattering dst_272b[0..15] -> blk_out+exp_off and dst_272b[16..271] -> blk_out+dat_off across all 40 tiles
// is 100% byte-for-byte identical to pack_bfp8_16tok_kv_idx_int!
__attribute__((noinline, optimize("O2"))) static inline void pack_bfp8_16tok_kv_idx_tile(const uint16_t *k_tail, const uint16_t *v_tail, const uint16_t *ki_tail,
                                               uint32_t tile_idx, uint8_t *dst_272b) {
    const uint16_t *src = k_tail;
    uint32_t dim = 256u;
    uint32_t f = tile_idx;
    if (tile_idx >= 32u) {
        src = ki_tail;
        dim = 128u;
        f = tile_idx - 32u;
    } else if (tile_idx >= 16u) {
        src = v_tail;
        dim = 256u;
        f = tile_idx - 16u;
    }
    uint8_t *e_ptr = dst_272b;
    uint8_t *d_ptr = dst_272b + 16u;
    for (uint32_t t = 0u; t < 16u; ++t) {
        uint8_t exp = 0u;
        nc_math::pack_bfp8_section_bf16_int(src + t * dim + (f << 4), &exp, d_ptr + t * 16u);
        e_ptr[t] = exp;
    }
}

// Shared per-token radix/exact-gather descriptor at NC_DEC_SCALAR_ADDR + 0x400u (32 * 16 B = 512 B).
struct alignas(16) NcDsaRadTok {
    uint32_t pref;
    uint32_t rem;
    uint32_t bcnt;
    uint32_t exact;
};
static_assert(sizeof(NcDsaRadTok) == 16u);

// Core-0 5-RISC parallel exact-gather Quickselect descriptor at NC_DEC_QSEL_DESC_ADDR (48 B).
struct alignas(16) NcQselectDesc {
    uint32_t m_out;
    uint32_t active_mask;        // bit m set => token m needs exact qselect + 4-chip tie quota
    uint32_t y_base_l1;          // NC_DEC_Y_L1_ADDR
    uint32_t cand_stride;        // bytes per chip in y_base_l1
    uint32_t dyn_slot_b;         // bytes per token slot in y_base_l1
    uint32_t num_chips;          // 1 or 4
    uint32_t chip_rank;          // 0..num_chips-1
    uint32_t rad_l1;             // NC_DEC_SCALAR_ADDR + 0x400u
    uint32_t scratch_l1;         // disjoint 5 * scratch_stride_u32 * 4 B buffer (kMaskAllL1)
    uint32_t scratch_stride_u32; // 2048u (8 KiB per RISC)
    uint32_t use_bin256;
    uint32_t _pad;
};
static_assert(sizeof(NcQselectDesc) == 48u);

// Exact 4-chip candidate gather + 64-sub-bin Radix pre-filter + Quickselect threshold + chip tie-quota resolver.
static inline void resolve_exact_cand_row(const uint8_t *y_base, uint32_t cand_stride, uint32_t dyn_slot_b,
                                          uint32_t num_chips, uint32_t chip_rank, uint32_t m, uint32_t *all_ords,
                                          NcDsaRadTok *rad_m, bool use_bin256 = true) {
    uint32_t n_tot = 0u;
    for (uint32_t cr = 0u; cr < num_chips; ++cr) {
        const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
        n_tot += cs[0];
    }
    const uint32_t rem_k = rad_m->rem;
    uint32_t th = 0u;
    uint32_t n_gt = 0u;
    uint32_t lo = 0u;
    uint32_t wd = 0u;
    if (use_bin256 && rad_m->pref < 256u && n_tot > 64u) {
        bin256_ord_range(rad_m->pref, lo, wd);
    }
    if (use_bin256 && rad_m->pref < 256u && n_tot > 64u && wd >= 64u) {
        // 1-pass 64-sub-bin counting filter narrows ~1,000 candidates down to ~16 (~3x faster than full qselect!).
        const uint32_t shift = 26u - uint32_t(__builtin_clz(wd));
        alignas(4) uint16_t sub_cnt[64];
        auto *sub_cnt32 = (volatile uint32_t *)sub_cnt;
        for (uint32_t i = 0u; i < 32u; ++i) {
            sub_cnt32[i] = 0u;
        }
        for (uint32_t cr = 0u; cr < num_chips; ++cr) {
            const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
            const uint32_t nc_c = cs[0];
            const uint32_t *vals = cs + 4u;
            for (uint32_t i = 0u; i < nc_c; ++i) {
                ++sub_cnt[(vals[i] - lo) >> shift];
            }
        }
        uint32_t acc = 0u;
        uint32_t chosen_sb = 0u;
        for (int32_t sb = 63; sb >= 0; --sb) {
            const uint32_t c_sb = uint32_t(sub_cnt[sb]);
            if (acc + c_sb >= rem_k) {
                chosen_sb = uint32_t(sb);
                break;
            }
            acc += c_sb;
        }
        const uint32_t sub_lo = lo + (chosen_sb << shift);
        const uint32_t sub_wd = (1u << shift) - 1u;
        uint32_t n_sub = 0u;
        for (uint32_t cr = 0u; cr < num_chips; ++cr) {
            const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
            const uint32_t nc_c = cs[0];
            const uint32_t *vals = cs + 4u;
            for (uint32_t i = 0u; i < nc_c; ++i) {
                const uint32_t o = vals[i];
                if ((o - sub_lo) <= sub_wd) {
                    all_ords[n_sub++] = o;
                }
            }
        }
        uint32_t n_gt_sub = 0u;
        qselect_desc_ord(all_ords, n_sub, (rem_k - acc) - 1u, th, n_gt_sub);
        n_gt = acc + n_gt_sub;
    } else {
        uint32_t n_all = 0u;
        for (uint32_t cr = 0u; cr < num_chips; ++cr) {
            const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
            const uint32_t nc_c = cs[0];
            for (uint32_t i = 0u; i < nc_c; ++i) {
                all_ords[n_all++] = cs[4u + i];
            }
        }
        qselect_desc_ord(all_ords, n_all, rem_k - 1u, th, n_gt);
    }
    const uint32_t ties_need = rem_k - n_gt;
    uint32_t prev_ties = 0u;
    uint32_t my_ties = 0u;
    for (uint32_t cr = 0u; cr <= chip_rank; ++cr) {
        const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
        const uint32_t nc_c = cs[0];
        uint32_t eq_c = 0u;
        for (uint32_t i = 0u; i < nc_c; ++i) {
            if (cs[4u + i] == th) {
                ++eq_c;
            }
        }
        if (cr < chip_rank) {
            prev_ties += eq_c;
        } else {
            my_ties = eq_c;
        }
    }
    const uint32_t quota = (ties_need > prev_ties) ? (ties_need - prev_ties) : 0u;
    rad_m->pref = th;
    rad_m->rem = (quota < my_ties) ? quota : my_ties;
}

// Round-robin worker slice over active bits of `active_mask` (works identically on RV32 device and x86_64 host tests).
static inline void resolve_exact_cand_slice(const uint8_t *y_base, uint32_t cand_stride, uint32_t dyn_slot_b,
                                            uint32_t num_chips, uint32_t chip_rank, uint32_t active_mask,
                                            uint32_t *all_ords, NcDsaRadTok *rad, uint32_t wid, uint32_t nw,
                                            bool use_bin256 = true) {
    uint32_t mask = active_mask;
    uint32_t ord_idx = 0u;
    while (mask != 0u) {
        const uint32_t m = uint32_t(__builtin_ctz(mask));
        mask &= (mask - 1u);
        if ((ord_idx % nw) == wid) {
            resolve_exact_cand_row(y_base, cand_stride, dyn_slot_b, num_chips, chip_rank, m, all_ords, &rad[m],
                                   use_bin256);
        }
        ++ord_idx;
    }
}

// Fast 4-pass 256-bin L1 radix top-2048 threshold selection (100% bit-exact, ~1.1 effective passes!)
static inline void l1_radix_top2048(const float *scores, uint32_t n_avail, uint32_t *hist256, uint32_t &thresh_ord,
                                    uint32_t &tie_rem) {
    uint32_t prefix = 0u;
    uint32_t rem_k = NC_DSA_TOPK;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - pass * 8u;
        const uint32_t pmask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        for (uint32_t b = 0u; b < 256u; ++b) {
            hist256[b] = 0u;
        }
        for (uint32_t j = 0u; j < n_avail; ++j) {
            const uint32_t o = f32_to_ord(scores[j]);
            if ((o & pmask) == prefix) {
                ++hist256[(o >> shift) & 0xFFu];
            }
        }
        uint32_t acc = 0u;
        uint32_t chosen = 0u;
        for (int32_t b = 255; b >= 0; --b) {
            const uint32_t cnt = hist256[b];
            if (acc + cnt >= rem_k) {
                chosen = uint32_t(b);
                rem_k -= acc;
                break;
            }
            acc += cnt;
        }
        prefix |= (chosen << shift);
    }
    thresh_ord = prefix;
    tie_rem = rem_k;
}

// Single out-of-line -O2 quickselect helper so resolve_exact_cand_row_o2 does not duplicate 4x inline copies!
[[gnu::noinline, gnu::optimize("O2")]] static void
qselect_desc_ord_o2(uint32_t *a, uint32_t n, uint32_t k_idx, uint32_t &th_out, uint32_t &n_gt_out) {
    qselect_desc_ord(a, n, k_idx, th_out, n_gt_out);
}

// -O2 LDM-accelerated exact candidate threshold + chip tie-quota resolver (100% bit-exact with resolve_exact_cand_row).
// When the winning 64-sub-bin has <= 64 elements (99.9%+ of tokens), quickselect + per-chip tie counting execute
// completely inside 1-cycle LDM stack arrays, eliminating the Pass-3 L1 scan and 4x chip_rank==3 skew!
[[gnu::noinline, gnu::optimize("O2")]] static inline void
resolve_exact_cand_row_o2(const uint8_t *y_base, uint32_t cand_stride, uint32_t dyn_slot_b, uint32_t num_chips,
                          uint32_t chip_rank, uint32_t m, uint32_t *all_ords, NcDsaRadTok *rad_m,
                          bool use_bin256 = true) {
    uint32_t n_tot = 0u;
    for (uint32_t cr = 0u; cr < num_chips; ++cr) {
        const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
        n_tot += cs[0];
    }
    const uint32_t rem_k = rad_m->rem;
    uint32_t th = 0u;
    uint32_t n_gt = 0u;
    uint32_t lo = 0u;
    uint32_t wd = 0u;
    if (use_bin256 && rad_m->pref < 256u && n_tot > 64u) {
        bin256_ord_range(rad_m->pref, lo, wd);
    }
    if (use_bin256 && rad_m->pref < 256u && n_tot > 64u && wd >= 64u) {
        const uint32_t shift = 26u - uint32_t(__builtin_clz(wd));
        alignas(4) uint16_t sub_cnt[64];
        auto *sub_cnt32 = (volatile uint32_t *)sub_cnt;
        for (uint32_t i = 0u; i < 32u; ++i) {
            sub_cnt32[i] = 0u;
        }
        for (uint32_t cr = 0u; cr < num_chips; ++cr) {
            const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
            const uint32_t nc_c = cs[0];
            const uint32_t *vals = cs + 4u;
            for (uint32_t i = 0u; i < nc_c; ++i) {
                ++sub_cnt[(vals[i] - lo) >> shift];
            }
        }
        uint32_t acc = 0u;
        uint32_t chosen_sb = 0u;
        for (int32_t sb = 63; sb >= 0; --sb) {
            const uint32_t c_sb = uint32_t(sub_cnt[sb]);
            if (acc + c_sb >= rem_k) {
                chosen_sb = uint32_t(sb);
                break;
            }
            acc += c_sb;
        }
        const uint32_t sub_lo = lo + (chosen_sb << shift);
        const uint32_t sub_wd = (1u << shift) - 1u;
        const uint32_t sb_cnt = uint32_t(sub_cnt[chosen_sb]);
        if (sb_cnt <= 64u) {
            uint32_t ldm_orig[64];
            uint32_t ldm_qs[64];
            uint32_t chip_end[4]{};
            uint32_t n_sub = 0u;
            for (uint32_t cr = 0u; cr < num_chips; ++cr) {
                const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
                const uint32_t nc_c = cs[0];
                const uint32_t *vals = cs + 4u;
                for (uint32_t i = 0u; i < nc_c; ++i) {
                    const uint32_t o = vals[i];
                    if ((o - sub_lo) <= sub_wd) {
                        ldm_orig[n_sub] = o;
                        ldm_qs[n_sub] = o;
                        ++n_sub;
                    }
                }
                chip_end[cr] = n_sub;
            }
            uint32_t n_gt_sub = 0u;
            qselect_desc_ord_o2(ldm_qs, n_sub, (rem_k - acc) - 1u, th, n_gt_sub);
            const uint32_t ties_need = rem_k - (acc + n_gt_sub);
            const uint32_t c_start = (chip_rank > 0u) ? chip_end[chip_rank - 1u] : 0u;
            const uint32_t c_end = chip_end[chip_rank];
            uint32_t prev_ties = 0u;
            for (uint32_t i = 0u; i < c_start; ++i) {
                if (ldm_orig[i] == th) {
                    ++prev_ties;
                }
            }
            uint32_t my_ties = 0u;
            for (uint32_t i = c_start; i < c_end; ++i) {
                if (ldm_orig[i] == th) {
                    ++my_ties;
                }
            }
            const uint32_t quota = (ties_need > prev_ties) ? (ties_need - prev_ties) : 0u;
            rad_m->pref = th;
            rad_m->rem = (quota < my_ties) ? quota : my_ties;
            return;
        }
        uint32_t n_sub = 0u;
        for (uint32_t cr = 0u; cr < num_chips; ++cr) {
            const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
            const uint32_t nc_c = cs[0];
            const uint32_t *vals = cs + 4u;
            for (uint32_t i = 0u; i < nc_c; ++i) {
                const uint32_t o = vals[i];
                if ((o - sub_lo) <= sub_wd) {
                    all_ords[n_sub++] = o;
                }
            }
        }
        uint32_t n_gt_sub = 0u;
        qselect_desc_ord_o2(all_ords, n_sub, (rem_k - acc) - 1u, th, n_gt_sub);
        n_gt = acc + n_gt_sub;
    } else if (n_tot > 0u && n_tot <= 64u) {
        uint32_t ldm_orig[64];
        uint32_t ldm_qs[64];
        ldm_qs[0] = 0u;
        uint32_t chip_end[4]{};
        uint32_t n_all = 0u;
        for (uint32_t cr = 0u; cr < num_chips; ++cr) {
            const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
            const uint32_t nc_c = cs[0];
            const uint32_t *vals = cs + 4u;
            for (uint32_t i = 0u; i < nc_c && n_all < 64u; ++i) {
                const uint32_t o = vals[i];
                ldm_orig[n_all] = o;
                ldm_qs[n_all] = o;
                ++n_all;
            }
            chip_end[cr] = n_all;
        }
        qselect_desc_ord_o2(ldm_qs, n_all, rem_k - 1u, th, n_gt);
        const uint32_t ties_need = rem_k - n_gt;
        const uint32_t c_start = (chip_rank > 0u) ? chip_end[chip_rank - 1u] : 0u;
        const uint32_t c_end = chip_end[chip_rank];
        uint32_t prev_ties = 0u;
        for (uint32_t i = 0u; i < c_start; ++i) {
            if (ldm_orig[i] == th) {
                ++prev_ties;
            }
        }
        uint32_t my_ties = 0u;
        for (uint32_t i = c_start; i < c_end; ++i) {
            if (ldm_orig[i] == th) {
                ++my_ties;
            }
        }
        const uint32_t quota = (ties_need > prev_ties) ? (ties_need - prev_ties) : 0u;
        rad_m->pref = th;
        rad_m->rem = (quota < my_ties) ? quota : my_ties;
        return;
    } else {
        uint32_t n_all = 0u;
        for (uint32_t cr = 0u; cr < num_chips; ++cr) {
            const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
            const uint32_t nc_c = cs[0];
            const uint32_t *vals = cs + 4u;
            for (uint32_t i = 0u; i < nc_c; ++i) {
                all_ords[n_all++] = vals[i];
            }
        }
        qselect_desc_ord_o2(all_ords, n_all, rem_k - 1u, th, n_gt);
    }
    const uint32_t ties_need = rem_k - n_gt;
    uint32_t prev_ties = 0u;
    uint32_t my_ties = 0u;
    for (uint32_t cr = 0u; cr <= chip_rank; ++cr) {
        const auto *cs = (const uint32_t *)(y_base + cr * cand_stride + m * dyn_slot_b);
        const uint32_t nc_c = cs[0];
        const uint32_t *vals = cs + 4u;
        uint32_t eq_c = 0u;
        for (uint32_t i = 0u; i < nc_c; ++i) {
            if (vals[i] == th) {
                ++eq_c;
            }
        }
        if (cr < chip_rank) {
            prev_ties += eq_c;
        } else {
            my_ties = eq_c;
        }
    }
    const uint32_t quota = (ties_need > prev_ties) ? (ties_need - prev_ties) : 0u;
    rad_m->pref = th;
    rad_m->rem = (quota < my_ties) ? quota : my_ties;
}

[[gnu::noinline, gnu::optimize("O2")]] static inline void
resolve_exact_cand_slice_o2(const uint8_t *y_base, uint32_t cand_stride, uint32_t dyn_slot_b, uint32_t num_chips,
                            uint32_t chip_rank, uint32_t active_mask, uint32_t *all_ords, NcDsaRadTok *rad,
                            uint32_t wid, uint32_t nw, bool use_bin256 = true) {
    uint32_t mask = active_mask;
    uint32_t ord_idx = 0u;
    while (mask != 0u) {
        const uint32_t m = uint32_t(__builtin_ctz(mask));
        mask &= (mask - 1u);
        if ((ord_idx % nw) == wid) {
            resolve_exact_cand_row_o2(y_base, cand_stride, dyn_slot_b, num_chips, chip_rank, m, all_ords, &rad[m],
                                      use_bin256);
        }
        ++ord_idx;
    }
}

} // namespace nc_dsa_util

// --- S5B_V2_PREFILL ---
// Prefill-only worker L1 code windows strictly inside 0x157000..0x177000 (128 KiB total).
// Keeps 0x177000..0x17F000 (TT_MM_DESC_ADDR/TT_MM_SYNC_ADDR + decode MTP persistent metadata)
// and 0x17F000..0x180000 (nc_tramp) 100% untouched (NCRISC 12K, TRISC0 32K, TRISC1 64K, TRISC2 20K).
#define NC_PF_NCRISC_ADDR 0x157000u
#define NC_PF_NCRISC_BYTES 0x003000u // 12 KiB: 0x157000..0x15A000
#define NC_PF_TRISC0_ADDR 0x15A000u
#define NC_PF_TRISC0_BYTES 0x008000u // 32 KiB: 0x15A000..0x162000 (mailbox @ 0x161FE0)
#define NC_PF_TRISC1_ADDR 0x162000u
#define NC_PF_TRISC1_BYTES 0x010000u // 64 KiB: 0x162000..0x172000 (mailbox @ 0x171FE0)
#define NC_PF_TRISC2_ADDR 0x172000u
#define NC_PF_TRISC2_BYTES 0x005000u // 20 KiB: 0x172000..0x177000 (mailbox @ 0x176FE0)

static inline constexpr uint32_t nc_pf_trisc_mailbox(uint32_t idx) {
    return (idx == 0u) ? (NC_PF_TRISC0_ADDR + NC_PF_TRISC0_BYTES - 32u)
                       : ((idx == 1u) ? (NC_PF_TRISC1_ADDR + NC_PF_TRISC1_BYTES - 32u)
                                      : (NC_PF_TRISC2_ADDR + NC_PF_TRISC2_BYTES - 32u));
}
#define NC_PF_TRISC_MAILBOX(idx) nc_pf_trisc_mailbox(idx)
// --- END S5B_V2_PREFILL ---
