// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared ABI, L1 memory map, pf_scratch DRAM layout, and 3-TRISC descriptor structs for
// NemoChonk-Nano Stage 6 On-Device 30L Pixtral ViT (overlay_vision, NC_TRAMP_OVL_VISION = 3).
// Strictly isolated from decode/prefill headers so all 12 locked text/ERISC/tramp .bin files stay byte-identical.
#pragma once

#include <stdint.h>

#include "nc_fw_common.h"

// ============================================================================
// Vision Architecture Constants (Mistral5-NemoChonk-Preview 30L Pixtral ViT)
// ============================================================================
#define NC_VIS_NUM_LAYERS 30u
#define NC_VIS_DIM 2048u
#define NC_VIS_HEADS 16u
#define NC_VIS_HEAD_DIM 128u
#define NC_VIS_INTER 6144u
#define NC_VIS_PATCH_SIZE 14u
#define NC_VIS_MERGE_SIZE 2u
#define NC_VIS_MAX_IMG_SIZE 1540u
#define NC_VIS_MAX_GRID 110u // 1540 / 14
#define NC_VIS_PATCH_IN_DIM 588u
#define NC_VIS_PATCH_IN_PAD 640u // padded to 10 * 64 for 64x64 GEMM
#define NC_VIS_OUT_DIM 3072u
#define NC_VIS_NUM_NORMS 62u // ln_pre(0), 30*(attn_norm, ffn_norm)(1..60), pre_mm_norm(61)

// Boot handshake magic written to NcDecCmd::done on chip lead core after overlay_vision boots workers
#define NC_VIS_BOOT_MAGIC 0xB0077150u
#define NC_OP_VISION_ENCODE 30u

// Shared step_faces policy (MUST match host 64x64 vision weight packer in src/nc_runtime.cpp!)
static inline constexpr uint32_t vis_gemm64_step_faces(uint32_t k_blocks) {
    if ((k_blocks & 3u) == 0u) {
        return 16u;
    }
    if ((k_blocks & 1u) == 0u) {
        return 8u;
    }
    return 4u;
}

// Reserved TRISC commands for overlay_vision (90..99, disjoint from decode/prefill!)
#define NC_VIS_TRISC_SETUP 90u
#define NC_VIS_TRISC_FLASH_ATTN 91u
#define NC_VIS_TRISC_ROPE_BFP8 92u
#define NC_VIS_TRISC_RMSNORM 93u
#define NC_VIS_TRISC_SWIGLU_BLK 94u
#define NC_VIS_TRISC_AR_SUM 95u
#define NC_VIS_TRISC_RMSNORM_BLK_P1 96u
#define NC_VIS_TRISC_RMSNORM_BLK_INV 97u
#define NC_VIS_TRISC_RMSNORM_BLK_P2 98u

// Vision GEMM out_mode bits (compatible with TtMmDesc::out_mode)
#define NC_VIS_GEMM_OUT_OBLK 0u      // BF16 O_blk (ch = out_idx & 7)
#define NC_VIS_GEMM_OUT_ABLK 1u      // BF16 A_blk directly (ch = gm & 7, slot = (gm>>3)*n_blocks + gn)
#define NC_VIS_GEMM_OUT_FP32 2u      // FP32 O_blk (ch = out_idx & 7, 16,384 B/block)
#define NC_VIS_GEMM_OUT_FP32_ABLK 3u // FP32 A_blk directly (ch = gm & 7, 16,384 B/block)
#define NC_VIS_GEMM_OUT_GELU_ABLK 5u // bit0 (A_blk) | bit2 (fused SFPU GELU-tanh in Dst!)
#define NC_VIS_GEMM_OUT_FID_STEP2 8u // bit3 (experimental: 2-phase fid_inc=2 in run_math_mm)
#define NC_VIS_GEMM_IN_OBLK 16u      // bit4 (BRISC-only: read A in 8-channel O_blk striping!)

// FlashAttention KV slot sizing (8 faces = head_dim 128)
#define NC_VIS_KV_FACE8_BYTES 2176u // 8 * (16 exp + 256 man) B
#define NC_VIS_FA_SLOT_BYTES 4352u  // K_bfp8 (2176 B) + V_bfp8 (2176 B)

// Co-resident NCRISC mailbox (0x03D100..0x03D200, 256 B between NcVisCmd and NcVisCfg)
#define NC_VIS_NCRISC_MB_ADDR 0x03D100u
#define NC_VIS_NCRISC_BOOT_MAGIC 0x5649534Eu // "VISN"
#define NC_VIS_NC_OP_STOP 1u
#define NC_VIS_NC_OP_BUILD_CS 2u

// Vision runtime mode flags (NcVisCmd::flags)
#define NC_VIS_FLAG_EXACT_EXP (1u << 0)  // use 24-cyc Chebyshev exp for P (default: 7-cyc Schraudolph P + exact alpha)
#define NC_VIS_FLAG_HIFI2_GEMM (1u << 1) // use 2-phase HiFi2 on GEMMs (default: 3-phase HiFi3)
#define NC_VIS_FLAG_FID_STEP2 (1u << 2)  // experimental: 2-phase fid_inc=2 (fid=0,2)
#define NC_VIS_FLAG_HIFI2_FA (1u << 3)   // use 2-phase HiFi2 on FlashAttn (default: 3-phase HiFi3)
#define NC_VIS_FLAG_DUMP_STAGES (1u << 4)
#define NC_VIS_FLAG_BF16_RES (1u << 5)   // diagnostic: force BF16 residual (default: full FP32 residual)
#define NC_VIS_FLAG_HIFI4_FA (1u << 6)   // diagnostic: 4-phase HiFi4 + TF32 P on FlashAttn
#define NC_VIS_FLAG_FP32_DX (1u << 7)    // FP32 WO & W2 residual deltas on all 30 layers
#define NC_VIS_FLAG_LOFI_PV (1u << 8)    // 1-phase LoFi on FlashAttn P@V (keeps Q@K^T at HiFi2/HiFi3)
#define NC_VIS_FLAG_LOFI_FA (1u << 9)    // 1-phase LoFi on BOTH FlashAttn Q@K^T and P@V
#define NC_VIS_FLAG_PROF_FA (1u << 10)   // diagnostic: put TRISC1 FA phase cycles [A,B,Rescale,C] in prof[12..15]

// ============================================================================
// overlay_vision L1 Layout (reuses 0x38000..0x3D000 control & 0x50000..0x157000 data!)
//   0x03D000..0x03D100 (  256 B): NcVisCmd (host -> lead core -> mcast)
//   0x03D200..0x03E200 (4,096 B): NcVisCfg (30 layer DRAM addrs + metadata addrs)
//   0x03E200..0x03E400 (  512 B): NcVisTriscDesc (BRISC <-> TRISC0..2 op mailbox)
//   0x03E400..0x040400 (8,192 B): Active RMSNorm weight [2048] FP32
//   0x040400..0x04E000 (56,320 B): Resident 2D RoPE tables cs_h[110][64] + cs_w[110][64] FP32
//   0x04E000..0x04F000 (4,096 B): FlashAttn boundary mask_f32 [16][16] + aux scratch
//   0x050000..0x157000 (1,052 KiB): GEMM / FlashAttn KV ring / Mesh Transpose scratch
// ============================================================================
#define NC_VIS_CMD_ADDR 0x03D000u
#define NC_VIS_CFG_ADDR 0x03D200u
#define NC_VIS_OP_ADDR 0x03E200u
#define NC_VIS_NORM_ADDR 0x03E400u
#define NC_VIS_ROPE_ADDR 0x040400u
#define NC_VIS_ROPE_BYTES (2u * NC_VIS_MAX_GRID * 64u * 4u) // 56,320 B (0x040400..0x04E000)
#define NC_VIS_MASK_ADDR 0x04E000u                          // 1,024 B: [16][16] FP32 boundary mask
// 0x04F000..0x04F3FF: FA column sync / mcast staging; 0x04F400..0x04F5FF: async ERISC + row-RMSNorm sync flags
#define NC_VIS_ETH_READY_ADDR 0x04F400u                     // 16 B: async ERISC1 KV AllGather ready epoch
#define NC_VIS_ROW_ARR_ADDR 0x04F440u                       // 14 * 16 B = 224 B: row-local RMSNorm arrival flags
#define NC_VIS_ROW_GO_ADDR 0x04F540u                        // 16 B: row-local RMSNorm inv_rms ready flag
#define NC_VIS_ROW_SCR_ADDR 0x04F560u                       // 16 B: row-local sync write staging
#define NC_VIS_FA_PROF_ADDR 0x04F600u                       // 16 B: 4x uint32 TRISC1 FA phase cycles [A,B1,B23R,C]
#define NC_VIS_ALPHA_FLAG_ADDR 0x04F800u                    // 260 B: TRISC2->TRISC1 overlapped alpha==1.0 skip flag
#define NC_VIS_SEM_ALPHA (1u << 6)                          // Hardware Tensix semaphore 6 (FA alpha-flag handshake)
#define NC_VIS_DATA_ADDR 0x050000u
#define NC_VIS_DATA_LIMIT 0x157000u

static_assert(NC_VIS_ROPE_ADDR + NC_VIS_ROPE_BYTES == NC_VIS_MASK_ADDR, "RoPE table overlaps mask");
static_assert(NC_VIS_MASK_ADDR + 0x2000u <= NC_VIS_DATA_ADDR, "Vision control/RoPE overflows TT_MM_DATA_ADDR");

// ============================================================================
// pf_scratch (52 MiB/ch = 416 MiB/chip) Zero-Extra-GDDR6 Vision Scratch Map
// Verified for BOTH SP=4 (N_local<=3080, mb<=49) and TP=4 (N_local<=12100, mb<=190) @ 1540x1540!
// ============================================================================
#define NC_VIS_SCR_XRES 0x00000000u       // 12.00 MiB/ch: X_res FP32 [N_local, 2048] (ch=t&7, 8192 B/row)
#define NC_VIS_SCR_XRES_BYTES 0x00C00000u // 12.00 MiB/ch (TP=4 1540px: 1513 * 8192 = 11.82 MiB)

#define NC_VIS_SCR_ABLK 0x00C00000u       //  7.00 MiB/ch: A_blk BF16 (ch=gm&7, 8192 B/blk)
#define NC_VIS_SCR_ABLK_BYTES 0x00700000u //  7.00 MiB/ch (SP=4 w2: 5.25 MiB; TP=4: 6.00 MiB)

#define NC_VIS_SCR_OBLK 0x01300000u       // 12.00 MiB/ch: O_blk / QKV_ablk / W13_ablk / L29.w2 FP32
#define NC_VIS_SCR_OBLK_BYTES 0x00C00000u // 12.00 MiB/ch (SP=4 W13: 10.50 MiB; TP=4 L29 FP32: 11.88 MiB)

#define NC_VIS_SCR_AUX 0x01F00000u        // 21.00 MiB/ch: Disjoint phase buffers:
#define NC_VIS_SCR_AUX_BYTES 0x01500000u  //   - Patch input [N_local, 640] BF16 (<= 1.85 MiB)
                                          //   - Final output [N_m_local, 3072] BF16 (<= 2.22 MiB)
                                          //   - Attn Q_faces (<= 1.51 MiB) + KV_local (<= 1.60 MiB) + KV_stage (<= 6.40 MiB)
                                          //   - TP=4 ERISC AR: rm_part (<= 5.91 MiB) + ag_stage (<= 12.00 MiB chunked)

static_assert(NC_VIS_SCR_AUX + NC_VIS_SCR_AUX_BYTES == NC_PF_SCRATCH_CH_BYTES,
              "Vision pf_scratch layout must fit exactly within 52 MiB/ch");

// Sub-offsets inside NC_VIS_SCR_AUX (all 64B-aligned)
// Phase A (Attention):
#define NC_VIS_AUX_Q_OFF 0x00000000u      // 2.00 MiB/ch: Q_faces BF16 [H_local, n_tb, 4096 B] (ch=idx&7)
#define NC_VIS_AUX_KV_LOC 0x00200000u     // 2.00 MiB/ch: KV_local BFP8 [H_local, max_tb_chip, 4352 B] (ch=idx&7)
#define NC_VIS_AUX_KV_STAGE 0x00400000u   // 8.00 MiB/ch: 4x chip ERISC AG staging for SP=4 KV_full (4 * <= 1.60 MiB)
// Phase B (TP=4 ERISC AllReduce):
#define NC_VIS_AUX_AR_PART 0x00000000u    // 6.00 MiB/ch: Row-major BF16 partial [N_local, 2048] (or chunked FP32)
#define NC_VIS_AUX_AR_STAGE 0x00600000u   // 13.00 MiB/ch: 4x chip ERISC AG staging (chunked <= 3.00 MiB/chip)
// Phase C (Input / Output / Stage Snapshots):
#define NC_VIS_AUX_PATCH_IN 0x00000000u    // [N_local, 640] BF16 token-striped (ch=t&7, 1280 B/row)
#define NC_VIS_AUX_FINAL_OUT 0x00000000u   // [N_m_local, 3072] BF16 token-striped (ch=t&7, 6144 B/row)
#define NC_VIS_AUX_STAGE_DUMP 0x00C00000u  // 9.00 MiB/ch: FP32 stage diagnostic snapshot (ch=t&7)

// ============================================================================
// Vision Layer & Global Weight Config (uploaded ONCE to DRAM ch0, loaded into L1 @ NC_VIS_CFG_ADDR)
// ============================================================================
struct NcVisLayerDesc {
    uint32_t qkv_addr; // 8-ch 64x64 BFP8: SP=4 [6144,2048] (96 nb), TP=4 [1536,2048] (24 nb)
    uint32_t wo_addr;  // 8-ch 64x64 BFP8: SP=4 [2048,2048] (32 nb), TP=4 [2048, 512] (32 nb)
    uint32_t w13_addr; // 8-ch 64x64 BFP8: SP=4 [12288,2048] (192 nb), TP=4 [3072,2048] (48 nb)
    uint32_t w2_addr;  // 8-ch 64x64 BFP8 (or BF16 if w2_is_bf16): SP=4 [2048,6144], TP=4 [2048,1536]
    uint32_t attn_norm_addr; // ch0 FP32 [2048] (8,192 B)
    uint32_t ffn_norm_addr;  // ch0 FP32 [2048] (8,192 B)
    uint32_t w2_is_bf16;     // 0 = BFP8, 1 = BF16 (optional higher-precision L29.w2!)
    uint32_t pad;
};
static_assert(sizeof(NcVisLayerDesc) == 32u);

struct NcVisCfg {
    uint32_t magic;            // 0x56495343u ("VISC")
    uint32_t sp_mode;          // 1 = SP=4 (Tier 1b replicated weights), 0 = TP=4 (Tier 3 sharded)
    uint32_t patch_conv_addr;  // 8-ch 64x64 BF16 [2048, 640] (32 nb, k_blocks=10, sf=8)
    uint32_t ln_pre_norm_addr; // ch0 FP32 [2048]
    uint32_t pre_mm_norm_addr; // ch0 FP32 [2048]
    uint32_t merger_addr;      // 8-ch 64x64 BF16 [2048, 8192 (SP) or 2048 (TP)]
    uint32_t adapter_in_addr;  // 8-ch 64x64 BFP8 [3072 (SP) or 768 (TP), 2048]
    uint32_t adapter_out_addr; // 8-ch 64x64 BFP8 [3072, 3072 (SP) or 768 (TP)]
    uint32_t rope_dram_addr;   // ch0 FP32 cs_h[110][64] + cs_w[110][64] (56,320 B)
    uint32_t snap_dram_addr;   // ch0 optional stage snapshot buffer (uses base_cfg.snap_dram_addr if 0)
    uint32_t pad[6];
    NcVisLayerDesc layers[NC_VIS_NUM_LAYERS];
};
static_assert(sizeof(NcVisCfg) <= 0x1000u, "NcVisCfg must fit in 4 KiB L1 slot");

// Per-encode host command (written to Lead Core 0 at NC_VIS_CMD_ADDR before ringing NcDecCmd doorbell)
struct NcVisCmd {
    uint32_t go;
    uint32_t done;
    uint32_t h_p;           // total patch rows (even, <= 110)
    uint32_t w_p;           // total patch cols (even, <= 110)
    uint32_t flags;         // NC_VIS_FLAG_*
    uint32_t dump_stage_id; // 0 = none, 1..7 = snapshot stage into NC_VIS_AUX_STAGE_DUMP (FP32)
    uint32_t cycles_total;
    uint32_t cycles_patch;
    uint32_t cycles_qkv;
    uint32_t cycles_rope;
    uint32_t cycles_fa;
    uint32_t cycles_wo;
    uint32_t cycles_ffn;
    uint32_t cycles_elem;
    uint32_t cycles_proj;
    uint32_t cycles_eth;
    uint32_t prof[16]; // Fine-grained sub-bucket cycle/starvation counters
};
static_assert(sizeof(NcVisCmd) <= 0x100u, "NcVisCmd must fit in 256 B L1 slot");

// Shared 3-TRISC operation descriptor at NC_VIS_OP_ADDR
struct NcVisTriscDesc {
    uint32_t op;
    uint32_t sem_init_done;
    uint32_t mode;
    uint32_t p0; // num_blks / n_rows / etc.
    uint32_t p1; // has_q1 / phases / etc.
    uint32_t p2; // flags (exact_exp, hifi2_fa, etc.)
    uint32_t p3; // aux count / stride
    uint32_t addr0;
    uint32_t addr1;
    uint32_t addr2;
    uint32_t addr3;
    uint32_t addr4;
    uint32_t addr5;
    uint32_t pad0[3];
    // Streaming ring handshakes (16B-separated so 16B NOC mcast of w_ready NEVER clobbers w_free/out_ready!)
    uint32_t w_ready;
    uint32_t w_ready_pad[3];
    uint32_t w_free;
    uint32_t w_free_pad[3];
    uint32_t out_ready;
    uint32_t pad1[3];
    uint32_t slot_flags[16]; // 16-slot KV ring flags: 0 = full 16 valid toks, 1..15 = valid_k mask index
};
static_assert(sizeof(NcVisTriscDesc) <= 0x200u, "NcVisTriscDesc must fit in 512 B L1 slot");

struct NcVisNcriscMb {
    uint32_t go;
    uint32_t done;
    uint32_t op;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t addr0;
};
static_assert(sizeof(NcVisNcriscMb) <= 0x100u, "NcVisNcriscMb must fit in 256 B L1 slot");
