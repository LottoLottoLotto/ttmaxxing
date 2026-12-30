// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full 40-block NemoChonk-Nano-95B-A7B-Preview decode operations for overlay_decode:
// Wide Residual (3 streams), GDP (32 blocks, 96-core FP32), DSA Sparse MQA + UE8M0 FP8 Indexer (8 blocks, topk=2048),
// Dense Clamped-ReLU^2 FFN (4 blocks), and Latent Shortcut MoE (28 blocks, 512 experts, top-10, single-copy strips).
#pragma once

#include "nc_dec_noc.h"

namespace nc_dec {

// Persistent MTP L1 metadata cache across speculative rounds (zero overlap with code [0..0x2C000],
// workers [0x157000..0x177000], nc_tramp [0x17F000..0x180000], MoE [META+0..0x2800, +0xD000..], or DSA/LMH):
//   0x02C000..0x038000 (49,152 B): DSA qw/qb/wp (strictly above BRISC code <= 0x2C000 and below CFG 0x038000!)
//   0x177000..0x17EC00 (31,744 B contiguous): fin_norm, eh_norm, mh, latent_norm, router_bias, kn_w/b
//   META+0x3000..0xC000 (36,864 B contiguous): sc_norm, attn_norm, ffn_norm
//   STREAMS+0x1800..0x3000 (6,144 B): per-core row-major x_mixer[m, 3072] BF16 (untouched by MVMUL/DSA/MoE/LMH!)
static_assert(sizeof(NcBlockMetaHdr) <= 512u, "NcBlockMetaHdr must fit 512B MTP L1 cache slot");
constexpr uint32_t kMtpFinNormL1 = 0x177000u;                    // 12 KiB (0x177000..0x17A000)
constexpr uint32_t kMtpEhNormL1 = 0x17A000u;                     // 12 KiB (0x17A000..0x17D000)
constexpr uint32_t kMtpMhL1 = 0x17D000u;                         // 512 B  (0x17D000..0x17D200)
constexpr uint32_t kMtpLatNormL1 = 0x17D400u;                    // 3 KiB  (0x17D400..0x17E000)
constexpr uint32_t kMtpRBiasL1 = 0x17E000u;                      // 2 KiB  (0x17E000..0x17E800)
constexpr uint32_t kMtpKnL1 = 0x17E800u;                         // 1 KiB  (0x17E800..0x17EC00 < 0x17F000)
constexpr uint32_t kMtpHiSpan = (kMtpKnL1 + 1024u) - kMtpFinNormL1; // 31,744 B (16B-aligned)
constexpr uint32_t kMtpScNormL1 = NC_DEC_META_ADDR + 0x3000u;    // 12 KiB (+0x3000..+0x6000)
constexpr uint32_t kMtpAttnNormL1 = NC_DEC_META_ADDR + 0x6000u;  // 12 KiB (+0x6000..+0x9000)
constexpr uint32_t kMtpFfnNormL1 = NC_DEC_META_ADDR + 0x9000u;   // 12 KiB (+0x9000..+0xC000)
constexpr uint32_t kMtpQwpL1 = 0x02C000u;                        // 48 KiB (0x02C000..0x038000 < NC_DEC_CFG_ADDR)
constexpr uint32_t kMtpXMixerL1 = NC_DEC_STREAMS_ADDR + 0x1800u; //  6 KiB (0x03E800..0x040000)

// Target 1-core-per-row pipelined wide-residual streams & static pinned metadata (active on nc >= 32, m_rows <= 32!).
// Core m in [0..m_rows-1] owns ALL 3 full streams [3072] BF16 (18 KiB) -> 1-launch 3-TRISC SFPU fused
// [4-chip AR +] WW + next WR + RMSNorm with ZERO cross-core sum_sq reduction & continuous 8-row ERISC1 ping-pong!
// Strictly disjoint from persistent MTP regions (0x02C000..0x038000, META+0x3000..0xC000, 0x177000..0x17EC00),
// GDP pin (0x120000..0x138000), and MoE L1 staging (kMoeL1ZLat=+0xD000, kMoeL1Rh=+0x10000, kMoeL1T10=+0x11800,
// kMoeL1Shared=+0x12000..+0x13000).
constexpr uint32_t kDecMaxPinnedNorms = 104u;                        // 101 target norms (28*3 + 4*2 + 8*1 + 1)
constexpr uint32_t kRowStream0L1 = NC_DEC_META_ADDR + 0x13000u;      //  6 KiB (0x14B000..0x14C800, Cores 0..31)
constexpr uint32_t kRowStream1L1 = NC_DEC_META_ADDR + 0x14800u;      //  6 KiB (0x14C800..0x14E000, Cores 0..31)
constexpr uint32_t kRowStream2L1 = NC_DEC_META_ADDR + 0x16000u;      //  6 KiB (0x14E000..0x14F800, Cores 0..31)
constexpr uint32_t kMoePinRBiasL1 = NC_DEC_META_ADDR + 0x17800u;     //  2 KiB (0x14F800..0x150000, Cores bi w/ MoE)
constexpr uint32_t kMoePinLatNormL1 = NC_DEC_META_ADDR + 0x18000u;   //  3 KiB (0x150000..0x150C00, Cores bi w/ MoE)
constexpr uint32_t kDecPinMhL1 = NC_DEC_META_ADDR + 0x19900u;        //  7.6 KiB (0x151900..0x153740) 40 x 192 B + 64 B
constexpr uint32_t kDecPinMhStride = 192u;                           // 64B-aligned stride (>= sizeof(NcBlockMetaHdr)=160) for GDDR6 NOC0!
constexpr uint32_t kDecPinFinalRlOff = NC_NUM_BLOCKS * kDecPinMhStride;
constexpr uint32_t kRowNormWL1 = NC_DEC_META_ADDR;                   // 12 KiB (0x138000..0x13B000 < kMtpScNormL1) temp norm_w[3072] F32
constexpr uint32_t kRowAuxL1 = NC_DEC_META_ADDR + 0x1B800u;          //  1 KiB (0x153800..0x153C00) var_eps + NcFusedWwCfg
constexpr uint32_t kRowPinNormWL1 = NC_DEC_META_ADDR + 0x1BC00u;     // 12 KiB (0x153C00..0x156C00 < 0x157000) 1 pinned norm_w/core!
constexpr uint32_t kRowNormOutL1 = NC_DEC2_OUT_RING_ADDR + 0x2000u;  //  6 KiB (0x0BE000..0x0BF800) owner normalized output row
constexpr uint32_t kDecSumSqL1 = kRowPinNormWL1;                     // 12 KiB (0x153C00..0x156C00, Core 0 ONLY, disjoint from SCRATCH/kQLeadL1!)
// Hybrid 96-core dim-sharded wide-residual buffers (used for M = 9..32 on nc >= 96; strictly disjoint from kRowPinNormWL1!):
constexpr uint32_t kDecStream0L1 = NC_DEC_STREAMS_ADDR + 0x0000u;    //  2 KiB (0x03D000..0x03D800) [2, m_blk, 16] BF16
constexpr uint32_t kDecStream1L1 = NC_DEC_STREAMS_ADDR + 0x0800u;    //  2 KiB (0x03D800..0x03E000)
constexpr uint32_t kDecStream2L1 = NC_DEC_STREAMS_ADDR + 0x1000u;    //  2 KiB (0x03E000..0x03E800)
constexpr uint32_t kDecPinNormL1 = kRowStream0L1;                    // 13 KiB (0x14B000..0x14E400) 104 x 128 B norm_w slices
constexpr uint32_t kDecMixL1 = kDecPinNormL1 + kDecMaxPinnedNorms * 128u; // 2 KiB (0x14E400..0x14EC00)
constexpr uint32_t kDecAuxL1 = kDecMixL1 + 0x0800u;                  // 2.5 KiB (0x14EC00..0x14F600 < kMoePinRBiasL1)
constexpr uint32_t kDecInvRmsL1 = kRowAuxL1;                         // 768 B (0x153800..0x153B00 < kRowPinNormWL1)
static_assert(kRowStream2L1 + 6144u == kMoePinRBiasL1, "kRowStream2L1 overlaps kMoePinRBiasL1");
static_assert(kDecAuxL1 + 0xA00u <= kMoePinRBiasL1, "kDecAuxL1 overlaps kMoePinRBiasL1");
static_assert(kDecInvRmsL1 + 0x300u <= kRowPinNormWL1, "kDecInvRmsL1 overlaps kRowPinNormWL1");
static_assert(kDecStream2L1 + 0x800u <= kMtpXMixerL1, "kDecStream2L1 overlaps kMtpXMixerL1");
static_assert(kMoePinRBiasL1 + 2048u == kMoePinLatNormL1, "kMoePinRBiasL1 overlaps kMoePinLatNormL1");
static_assert(kMoePinLatNormL1 + 3072u <= kDecPinMhL1, "kMoePinLatNormL1 overlaps kDecPinMhL1");
static_assert(kDecPinMhStride >= sizeof(NcBlockMetaHdr) && (kDecPinMhStride & 63u) == 0u, "64B DRAM alignment");
static_assert(kDecPinMhL1 + kDecPinFinalRlOff + 64u <= kRowAuxL1, "kDecPinMhL1 overlaps kRowAuxL1");
static_assert(kRowAuxL1 + 0x400u == kRowPinNormWL1, "kRowAuxL1 overlaps kRowPinNormWL1");
static_assert(kRowPinNormWL1 + NC_DIM * 4u <= NC_DEC_NCRISC_ADDR, "kRowPinNormWL1 overlaps NCRISC");
static_assert(kDecSumSqL1 + 96u * 128u <= NC_DEC_NCRISC_ADDR && kDecSumSqL1 >= NC_DEC_META_ADDR,
              "kDecSumSqL1 must stay inside META (strictly disjoint from SCRATCH/kQLeadL1)");
static_assert(kRowNormWL1 + NC_DIM * 4u <= kMtpScNormL1, "kRowNormWL1 overlaps kMtpScNormL1");
static_assert(NC_DEC2_OUT_RING_ADDR + 32u * 64u <= kRowNormOutL1, "kRowNormOutL1 overlaps owner-pull stage_l1");
static_assert(kRowNormOutL1 + NC_DIM * 2u <= NC_DEC2_RECLAIM_RING_ADDR, "kRowNormOutL1 overlaps reclaimed ring");
static_assert(NC_DEC_W_RING_ADDR + 0x30000u <= NC_DEC_OUT_RING_ADDR, "Core 0 ag_buf[1] overlaps Core 0 pull_base");

// Exclusive static L1 pin region for 32L GDP metadata on non-Lead Cores rank 1..96 (0x120000..0x138000, 96 KiB/core):
//   Core 0 (rank == 0) is untouched (keeps kQkvLeadL1 / kQLeadL1 / kDecSumSqL1).
//   rank 1..96:  0x120000..0x130000 (64 KiB) = 2 x 32 KiB chunks of w_decay/w_beta (192 chunks = 32L x 2 strips x 3 thirds)
//   rank 1..66:  0x130000..0x138000 (32 KiB) = 32L x 1,024 B conv_w[cb = rank - 1]
//   rank 67..96: 0x130000..0x130800 ( 2 KiB) = 32L x 64 B precomputed -exp(a_log[0..5]) (64B GDDR6 aligned!)
//                0x130800..0x131000 ( 2 KiB) = 32L x 64 B dt_bias[0..5] (64B GDDR6 aligned!)
//                0x131000..0x133000 ( 8 KiB) = 32L x 256 B o_norm_w[h = (rank - 67) % 6]
constexpr uint32_t kGdpPinBaseL1 = NC_DEC_SCRATCH_ADDR + 0x3C000u; // 0x120000
constexpr uint32_t kGdpPinWdbL1 = kGdpPinBaseL1 + 0x00000u;        // 0x120000..0x130000 (64 KiB, rank 1..96)
constexpr uint32_t kGdpPinConvWL1 = kGdpPinBaseL1 + 0x10000u;      // 0x130000..0x138000 (32 KiB, rank 1..66)
constexpr uint32_t kGdpPinNegExpAL1 = kGdpPinBaseL1 + 0x10000u;    // 0x130000..0x130800 ( 2 KiB, rank 67..96)
constexpr uint32_t kGdpPinDtBiasL1 = kGdpPinBaseL1 + 0x10800u;     // 0x130800..0x131000 ( 2 KiB, rank 67..96)
constexpr uint32_t kGdpPinONormL1 = kGdpPinBaseL1 + 0x11000u;      // 0x131000..0x133000 ( 8 KiB, rank 67..96)
static_assert(kGdpPinBaseL1 == 0x120000u, "GDP pin base must be 0x120000");
static_assert(kGdpPinConvWL1 + 32u * 1024u == 0x138000u, "GDP pin conv_w fits 0x120000..0x138000");
static_assert(kGdpPinONormL1 + 32u * 256u <= 0x138000u, "GDP pin o_norm fits 0x120000..0x138000");

// 16B-aligned persistent/dec lock-free arrival flags in unused 0x03A900..0x03AD20 (strictly > NC_PROF_ADDR+256
// and < NC_DEC_SYNC_GO_ADDR, 100% disjoint from NC_DEC_SCALAR_ADDR GDP/DSA/MQA flags!). Every NOC1 write has
// (src & 15) == (dst & 15) == 0!
constexpr uint32_t kDecFlagOne = NC_PROF_ADDR + 0x100u;           //  16 B (0x03A900, initialized to 1u at boot)
constexpr uint32_t kDecFlagArr = NC_PROF_ADDR + 0x110u;           // 512 B (0x03A910..0x03AB10: 32 x 16B flags)
constexpr uint32_t kDecFlagArr2 = NC_PROF_ADDR + 0x310u;          // 512 B (0x03AB10..0x03AD10: 32 x 16B flags)
constexpr uint32_t kDecNwEpoch = NC_PROF_ADDR + 0x510u;           //  16 B (0x03AD10, monotonic norm_w mcast epoch)
constexpr uint32_t kDecRectEpoch = NC_PROF_ADDR + 0x520u;         //  16 B (0x03AD20, monotonic per-rect VC4 release)
constexpr uint32_t kDecRectAgDone = NC_PROF_ADDR + 0x530u;        //  16 B (0x03AD30, Lead->rect-leader AG done epoch)
constexpr uint32_t kDecRectGrpArr = NC_PROF_ADDR + 0x540u;        // 128 B (0x03AD40..0x03ADC0: 8 x 16B NOC1 atomic cnt)
constexpr uint32_t kDecMoeKsArr = NC_PROF_ADDR + 0x5C0u;          //  16 B (0x03ADC0: monotonic atomic, 60 ks=3 X_ACT done)
constexpr uint32_t kDecMoeZArr = NC_PROF_ADDR + 0x5D0u;           //  16 B (0x03ADD0: monotonic atomic, 20 kp==0 z_lat done)
constexpr uint32_t kDecMoeRtZArr = NC_PROF_ADDR + 0x5E0u;         //  16 B (0x03ADE0: monotonic atomic, pre-routed z_lat done)
constexpr uint32_t kDecMoeRtRhArr = NC_PROF_ADDR + 0x5F0u;        //  16 B (0x03ADF0: monotonic atomic, pre-routed rh done)
constexpr uint32_t kWwRmMcastL1 = NC_DEC_Y_L1_ADDR + 0x2A000u;    //  24 KiB (0x09A000..0x0A0000: M=2..4 row-major mcast)
static_assert((kDecFlagOne & 15u) == 0u && (kDecFlagArr & 15u) == 0u && (kDecFlagArr2 & 15u) == 0u &&
                  (kDecNwEpoch & 15u) == 0u && (kDecRectEpoch & 15u) == 0u && (kDecRectAgDone & 15u) == 0u &&
                  (kDecRectGrpArr & 15u) == 0u && (kDecMoeKsArr & 15u) == 0u && (kDecMoeZArr & 15u) == 0u &&
                  (kDecMoeRtZArr & 15u) == 0u && (kDecMoeRtRhArr & 15u) == 0u,
              "NOC1 flags/atomics must be 16B-aligned");
static_assert(kDecFlagOne >= NC_PROF_ADDR + 256u && kDecMoeRtRhArr + 16u <= NC_DEC_SYNC_GO_ADDR,
              "kDecFlag*/kDecRect* overlaps NC_PROF_ADDR or NC_DEC_SYNC_GO_ADDR");
static_assert(kWwRmMcastL1 + 4u * NC_DIM * 2u <= NC_DEC_W_RING_ADDR, "kWwRmMcastL1 overlaps W_RING");
static_assert(4u * 4u * NC_DIM * 2u <= 0x2A000u, "M<=4 4-chip AG in Y_L1 overlaps kWwRmMcastL1");

// Deferred MoE AllGather staging buffers on Core 0 (strictly disjoint from dim96 bufs[0..1], shared_w1, z_lat, rh, and W_RING):
constexpr uint32_t kMoeL1ZLat = NC_DEC_META_ADDR + 0x0D000u;         //  12 KiB (0x145000..0x148000)
constexpr uint32_t kMoeAgDstL1_Lo = NC_DEC_SCRATCH_ADDR + 0x20000u;  //  32 KiB (0x104000..0x10C000, Core 0, M=1..8)
constexpr uint32_t kMoeAgDstL1_Hi = NC_DEC_SCRATCH_ADDR + 0x10000u;  // 112 KiB (0x0F4000..0x110000, Core 0, M=9..32)
constexpr uint32_t kMoePrePackL1 = NC_DEC_SCRATCH_ADDR + 0x30000u;   //  28 KiB (0x114000..0x11B000, Core 0, M=9..32)
// Persistent GDP-overlapped 4-hub L1_QUAD MoE AG dst in unused upper reclaimed ring (100% untouched by GDP & ww!):
constexpr uint32_t kMoeQuadAgL1 = NC_DEC2_RECLAIM_RING_ADDR + 0x10000u; // 32 KiB (0x0D0000..0x0D8000: 4x8x896B)
static_assert(kMoeQuadAgL1 + 4u * 8u * 896u <= NC_DEC_SCRATCH_ADDR, "kMoeQuadAgL1 overlaps SCRATCH");
static_assert(kMoeAgDstL1_Lo + 4u * 7168u <= kGdpPinBaseL1, "kMoeAgDstL1_Lo overlaps kGdpPinBaseL1");
static_assert(NC_DEC_SCRATCH_ADDR + 4u * 64u * 256u <= kMoeAgDstL1_Hi, "shared_w1 X_ACT overlaps kMoeAgDstL1_Hi");
static_assert(kMoeAgDstL1_Hi + 4u * 28672u <= kMoePrePackL1, "kMoeAgDstL1_Hi overlaps kMoePrePackL1");
static_assert(kMoePrePackL1 + 28672u <= kGdpPinBaseL1, "kMoePrePackL1 overlaps kGdpPinBaseL1");
static_assert(NC_DEC_SCRATCH_ADDR + 4u * 8u * 6144u <= kMoePrePackL1, "L1_QUAD 4x48KiB SCRATCH overlaps kMoePrePackL1");

static inline bool dec_use_moe_ag_quad(uint32_t m_rows, uint32_t num_chips, uint32_t nc) {
    return (num_chips == 4u) && (nc >= 97u) && (m_rows == 4u || (m_rows >= 8u && m_rows <= 32u));
}

    // NcWringAsyncState + dec_prefetch_wring_slot0_{start,wait} live in nc_dec_noc.h (shared with dec_prefetch_wring_slot0).

static uint32_t g_nw_mcast_epoch = 0u;
static uint32_t g_ww_mcast_epoch = 0u;
static uint32_t g_rect_mcast_epoch = 0u;
static uint32_t g_rect_grp_target[8]{};
static uint32_t g_moe_pre_ks_epoch = 0u;
static uint32_t g_moe_pre_z_epoch = 0u;
static uint32_t g_moe_rt_z_epoch = 0u;
static uint32_t g_moe_rt_rh_epoch = 0u;
// Mode-invariant range hint: overlay_decode_b1 (-DNC_DEC_MODE_B1) strictly serves M in [1..4],
// and overlay_decode (-DNC_DEC_MODE_B8) strictly serves M in [5..32] for decode_step & mtp_step.
#ifdef NC_DEC_MODE_B1
static constexpr bool kDecModeB1 = true;
static constexpr bool kDecModeB8 = false;
#define NC_DEC_ASSUME_M(m)                                                                                             \
    do {                                                                                                               \
        if ((m) == 0u || (m) > 4u) {                                                                                   \
            __builtin_unreachable();                                                                                   \
        }                                                                                                              \
    } while (0)
#define NC_DEC_ASSUME_M_OUT(m) NC_DEC_ASSUME_M(m)
#else
static constexpr bool kDecModeB1 = false;
static constexpr bool kDecModeB8 = true;
#define NC_DEC_ASSUME_M(m)                                                                                             \
    do {                                                                                                               \
        if ((m) <= 4u || (m) > 32u) {                                                                                  \
            __builtin_unreachable();                                                                                   \
        }                                                                                                              \
    } while (0)
#define NC_DEC_ASSUME_M_OUT(m)                                                                                         \
    do {                                                                                                               \
        if ((m) < 2u || (m) > 32u) {                                                                                   \
            __builtin_unreachable();                                                                                   \
        }                                                                                                              \
    } while (0)
#endif

static uint32_t g_moe_early_ag_seq = 0u;
static uint32_t g_moe_early_ag_t0 = 0u;
static bool g_moe_early_ag_active = false;
static bool g_moe_pre_routed = false;
static uint32_t g_dec_pin_tag = 0u;
static uint32_t g_dec_pin_blocks = 0u;
static uint8_t g_dec_pin_mode = 0u; // 0 = unpinned, 1 = row32 (kRowPinNormWL1), 2 = dim96 (kDecPinNormL1)
static bool g_gdp_pin_valid = false;
static uint8_t g_dec_norm_idx[NC_NUM_BLOCKS * 3u + 1u]{};

[[gnu::noinline, gnu::optimize("O2")]] static void gdp_copy_u32(uint32_t dst_addr, uint32_t src_addr,
                                                                uint32_t n_words) {
    auto *d = (uint32_t *)dst_addr;
    const auto *s = (const uint32_t *)src_addr;
    uint32_t i = 0u;
    for (; i + 4u <= n_words; i += 4u) {
        const uint32_t v0 = s[i + 0u];
        const uint32_t v1 = s[i + 1u];
        const uint32_t v2 = s[i + 2u];
        const uint32_t v3 = s[i + 3u];
        d[i + 0u] = v0;
        d[i + 1u] = v1;
        d[i + 2u] = v2;
        d[i + 3u] = v3;
    }
    for (; i < n_words; ++i) {
        d[i] = s[i];
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_zero_u32(uint32_t dst_addr, uint32_t n_words) {
    auto *d = (uint32_t *)dst_addr;
    for (uint32_t i = 0u; i < n_words; ++i) {
        d[i] = 0u;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_wait_noc0(uint32_t rd_t, uint32_t id_mask) {
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0) {
    }
    for (uint32_t m = id_mask; m != 0u; m &= (m - 1u)) {
        const uint32_t id = uint32_t(__builtin_ctz(m));
        while (!noc_id_idle(kNoc0, id)) {
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_wait_noc1(uint32_t wr_t, uint32_t id_mask) {
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t) < 0) {
    }
    for (uint32_t m = id_mask; m != 0u; m &= (m - 1u)) {
        const uint32_t id = uint32_t(__builtin_ctz(m));
        while (!noc_id_idle(kNoc1, id)) {
        }
    }
}

// Scope: 0 = not loaded, 1 = valid on Core 0 only, 2 = valid on ALL cores.
static uint32_t g_mtp_meta_scope = 0u;
static uint32_t g_mtp_qwp_scope = 0u;
static uint32_t g_mtp_h_in_streams = 0u;
static uint8_t g_mtp_h_core_for_row[NC_MAX_M]{};

static inline void mtp_cache_reset() {
    // Persistent metadata (0x177000..0x17EC00, META+0x3000..0xC000) and DSA qw/qb/wp (0x02C000..0x038000)
    // survive across target decode_step and commit_spec rounds; only R in NC_DEC_STREAMS_ADDR is clobbered!
    g_mtp_h_in_streams = 0u;
}

// Each core owns a contiguous slice [dim_beg .. dim_end) of the 3072 hidden dimension (16-col strip aligned).
static inline void my_dim_slice(uint32_t rank, uint32_t nc, uint32_t &beg, uint32_t &len) {
    constexpr uint32_t kChunks = NC_DIM >> 5; // 96 chunks x 32 elems (64 B BF16 / 128 B FP32 -> 64B DRAM aligned!)
    const uint32_t s0 = (kChunks * rank) / nc;
    const uint32_t s1 = (kChunks * (rank + 1u)) / nc;
    beg = s0 << 5;
    len = (s1 - s0) << 5;
}

// ============================================================================
// 1. Wide Residual (3 streams) + RMSNorm + Broadcast into X_ACT_L1
// ============================================================================
// Streams live distributed in NC_DEC_STREAMS_ADDR: uint16_t R[3][stream_stride_u16]
// Each stream is padded to a multiple of 64 BF16 (128 B = 4 Dst rows) so TRISC2 4-row BF16 PACR never
// overlaps the next stream even when m_rows is odd and len == 32!
static inline uint32_t local_stream_stride_u16(uint32_t m_rows, uint32_t len) {
    return (m_rows * len + 63u) & ~63u;
}

static inline uint16_t *local_stream_ptr(uint32_t s, uint32_t m, uint32_t m_rows, uint32_t len) {
    return (uint16_t *)NC_DEC_STREAMS_ADDR + s * local_stream_stride_u16(m_rows, len) + m * len;
}

// Initialize wide-residual streams from arbitrary DRAM ch0 BF16 rows [m_rows, 3072] (optional row map + single-stream mode).
[[gnu::noinline, gnu::optimize("Os")]] static void init_streams_from_dram_rows(uint32_t dram_base, uint32_t m_rows,
                                                                               const uint8_t *src_row_map,
                                                                               bool single_stream) {
    const volatile NcDecCfg &c = cfg_ro();
    uint32_t beg = 0u, len = 0u;
    my_dim_slice(c.core_rank, c.num_cores, beg, len);
    if (len == 0u) {
        return;
    }
    auto *tmp = (uint16_t *)NC_DEC_SCRATCH_ADDR;
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const uint32_t src_m = (src_row_map != nullptr) ? uint32_t(src_row_map[m]) : m;
        noc0_read_sync(c.dram_noc0[0], dram_base + (src_m * NC_DIM + beg) * 2u, (uint32_t)(uintptr_t)tmp, len * 2u);
        for (uint32_t s = 0u; s < NC_STREAMS; ++s) {
            uint16_t *dst = local_stream_ptr(s, m, m_rows, len);
            if (!single_stream || s == 0u) {
                for (uint32_t i = 0u; i < len; ++i) {
                    dst[i] = tmp[i];
                }
            } else {
                for (uint32_t i = 0u; i < len; ++i) {
                    dst[i] = 0u;
                }
            }
        }
    }
}

// Initialize 3 wide-residual streams from host-staged BF16 embeddings at cfg.embed_in_dram_addr (ch 0).
[[gnu::noinline, gnu::optimize("Os")]] static void init_streams_from_embed(uint32_t m_rows) {
    init_streams_from_dram_rows(cfg_ro().embed_in_dram_addr, m_rows, nullptr, false);
}

// Optional: dump token `m_snap` (e.g. m_rows - 1) 3-stream wide residual [3, 3072] FP32 to cfg.snap_dram_addr!
[[gnu::noinline, gnu::optimize("Os")]] static void dump_stream_snap(uint32_t snap_idx, uint32_t m_snap,
                                                                    uint32_t m_rows) {
    const volatile NcDecCfg &c = cfg_ro();
    uint32_t beg = 0u, len = 0u;
    my_dim_slice(c.core_rank, c.num_cores, beg, len);
    if (len > 0u) {
        auto *buf = (float *)NC_DEC_SCRATCH_ADDR;
        const uint32_t base = c.snap_dram_addr + snap_idx * (NC_STREAMS * NC_DIM * 4u);
        for (uint32_t s = 0u; s < NC_STREAMS; ++s) {
            const uint16_t *src = local_stream_ptr(s, m_snap, m_rows, len);
            for (uint32_t i = 0u; i < len; ++i) {
                buf[i] = nc_math::bf16_to_f32(src[i]);
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], base + (s * NC_DIM + beg) * 4u, (uint32_t)(uintptr_t)buf, len * 4u,
                            c.core_rank & 3u);
        }
    }
    sync_chip();
}

// Read 3 wide-residual streams with read_logit[3], apply RMSNorm(norm_dram_addr, eps=1e-5) via TRISC1 SFPU,
// pack K-tiles locally in parallel directly into Lead Core NC_DEC_X_ACT_ADDR (zero Lead Core tile_x_to_l1!),
// multicast NC_DEC_X_ACT_ADDR to all cores, and optionally save row-major BF16 to DRAM ch0 `save_dram_addr`!
[[gnu::noinline, gnu::optimize("Os")]] static void wide_read_norm_to_xact(const float read_logit[3],
                                                                          uint32_t norm_dram_addr, uint32_t m_rows,
                                                                          uint32_t save_dram_addr = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    uint32_t beg = 0u, len = 0u;
    my_dim_slice(rank, nc, beg, len);

    float alpha[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(read_logit[s])));
    }

    auto *mix_bf = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x00000u);   // [m_rows, len] BF16 (<= 24 KiB on 8c)
    auto *out_bf16 = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x08000u); // [m_rows, len] BF16 (<= 24 KiB on 8c)
    auto *norm_w = (float *)(NC_DEC_SCRATCH_ADDR + 0x10000u);      // [len] FP32 (<= 12 KiB)
    auto *row_sq_buf = (float *)(NC_DEC_SCRATCH_ADDR + 0x18000u);  // [<=192, 16] FP32 (12 KiB)
    auto *loc_sq = (float *)(NC_DEC_SCALAR_ADDR + 0x000u);         // [32] FP32
    auto *inv_rms = (float *)(NC_DEC_SCALAR_ADDR + 0x100u);        // [32] FP32

    const uint32_t row_rows = len >> 4;
    const bool use_sfpu = (len > 0u) && ((row_rows == 2u) || ((row_rows & 3u) == 0u));

    if (len > 0u) {
        noc0_read_sync(c.dram_noc0[0], norm_dram_addr + beg * 4u, (uint32_t)(uintptr_t)norm_w, len * 4u);
        if (row_rows == 2u) {
            // Duplicate 32 floats -> 64 floats (256 B = 1 full 4-Dst-row block) for 2-token-per-block SFPU pass 2!
            for (uint32_t i = 0u; i < 32u; ++i) {
                norm_w[32u + i] = norm_w[i];
            }
            FENCE();
        }
    }

    if (use_sfpu) {
        const uint32_t b_max = 192u / row_rows; // 96 on 120c (1 call!), 8 on 8c ttsim, 1 on 1c
        uint32_t m0 = 0u;
        while (m0 < m_rows) {
            const uint32_t bm = ((m_rows - m0) > b_max) ? b_max : (m_rows - m0);
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 1u;
            vd.n_rows = bm * row_rows;
            vd.src0_l1 = (uint32_t)(uintptr_t)local_stream_ptr(0u, m0, m_rows, len);
            vd.src1_l1 = (uint32_t)(uintptr_t)local_stream_ptr(1u, m0, m_rows, len);
            vd.src2_l1 = (uint32_t)(uintptr_t)local_stream_ptr(2u, m0, m_rows, len);
            vd.out0_l1 = (uint32_t)(uintptr_t)(mix_bf + m0 * len);
            vd.out1_l1 = (uint32_t)(uintptr_t)row_sq_buf;
            vd.p0_bits = nc_math::f2u(alpha[0]);
            vd.p1_bits = nc_math::f2u(alpha[1]);
            vd.p2_bits = nc_math::f2u(alpha[2]);
            dec_run_vec_op(NC_WCMD_SFPU_WIDE_READ);

            for (uint32_t lm = 0u; lm < bm; ++lm) {
                float sq = 0.0f;
                const uint32_t r0 = lm * row_rows;
                for (uint32_t rr = 0u; rr < row_rows; ++rr) {
                    sq += row_sq_buf[(r0 + rr) * 16u];
                }
                loc_sq[m0 + lm] = sq;
            }
            m0 += bm;
        }
    } else {
        for (uint32_t m = 0u; m < m_rows; ++m) {
            float sq = 0.0f;
            if (len > 0u) {
                const uint16_t *r0 = local_stream_ptr(0u, m, m_rows, len);
                const uint16_t *r1 = local_stream_ptr(1u, m, m_rows, len);
                const uint16_t *r2 = local_stream_ptr(2u, m, m_rows, len);
                uint16_t *dst = mix_bf + m * len;
                for (uint32_t i = 0u; i < len; ++i) {
                    const float v_raw = alpha[0] * nc_math::bf16_to_f32(r0[i]) +
                                        alpha[1] * nc_math::bf16_to_f32(r1[i]) +
                                        alpha[2] * nc_math::bf16_to_f32(r2[i]);
                    const uint16_t b = nc_math::f32_to_bf16(v_raw);
                    dst[i] = b;
                    const float v = nc_math::bf16_to_f32(b);
                    sq += v * v;
                }
            }
            loc_sq[m] = sq;
        }
    }
    FENCE();

    // Write local sum_sq[0..m_rows-1] to Lead Core SCRATCH_L1 + 0x20000 + rank * 128
    if (rank != 0u) {
        noc1_write_sync(c.lead_noc1_coord, NC_DEC_SCRATCH_ADDR + 0x20000u + rank * 128u, (uint32_t)(uintptr_t)loc_sq,
                        128u, rank & 3u);
    } else {
        auto *own = (float *)(NC_DEC_SCRATCH_ADDR + 0x20000u);
        for (uint32_t m = 0u; m < m_rows; ++m) {
            own[m] = loc_sq[m];
        }
    }
    sync_chip();

    if (rank == 0u) {
        constexpr float kInvDim = 1.0f / float(NC_DIM);
        for (uint32_t m = 0u; m < NC_MAX_M; ++m) {
            inv_rms[m] = 0.0f;
        }
        for (uint32_t m = 0u; m < m_rows; ++m) {
            float tot = 0.0f;
            for (uint32_t r = 0u; r < nc; ++r) {
                tot += ((const float *)(NC_DEC_SCRATCH_ADDR + 0x20000u + r * 128u))[m];
            }
            inv_rms[m] = nc_math::fast_rsqrt(tot * kInvDim + 1e-5f);
        }
        FENCE();
        noc0_mcast_all(NC_DEC_SCALAR_ADDR + 0x100u, NC_DEC_SCALAR_ADDR + 0x100u, 128u);
    }
    sync_chip();

    // Pass 2: Normalize local slice via TRISC1 SFPU and pack K-tiles directly into Lead Core NC_DEC_X_ACT_ADDR!
    if (len > 0u) {
        if (use_sfpu) {
            const uint32_t b_max = 192u / row_rows;
            uint32_t m0 = 0u;
            while (m0 < m_rows) {
                const uint32_t bm = ((m_rows - m0) > b_max) ? b_max : (m_rows - m0);
                volatile NcVecOpDesc &vd = dec_vec_desc();
                vd.mode = 2u;
                vd.n_rows = bm * row_rows;
                vd.count = bm;
                vd.stride0 = row_rows;
                vd.src0_l1 = (uint32_t)(uintptr_t)(mix_bf + m0 * len);
                vd.src3_l1 = (uint32_t)(uintptr_t)norm_w;
                vd.aux_l1 = (uint32_t)(uintptr_t)(inv_rms + m0);
                vd.out0_l1 = (uint32_t)(uintptr_t)(out_bf16 + m0 * len);
                dec_run_vec_op(NC_WCMD_SFPU_WIDE_READ);
                m0 += bm;
            }
        } else {
            for (uint32_t m = 0u; m < m_rows; ++m) {
                const float ir = inv_rms[m];
                const uint16_t *src = mix_bf + m * len;
                uint16_t *dst = out_bf16 + m * len;
                for (uint32_t i = 0u; i < len; ++i) {
                    dst[i] = nc_math::f32_to_bf16(nc_math::bf16_to_f32(src[i]) * ir * norm_w[i]);
                }
            }
            FENCE();
        }

        // Pack our owned K-tiles [kt0 .. kt0+n_kt) directly into Lead Core NC_DEC_X_ACT_ADDR!
        if (m_rows == 1u) {
            if (rank == 0u) {
                const auto *s32 = (const uint32_t *)out_bf16;
                auto *d32 = (uint32_t *)(NC_DEC_X_ACT_ADDR + beg * 2u);
                for (uint32_t i = 0u; i < (len >> 1); ++i) {
                    d32[i] = s32[i];
                }
            } else {
                noc1_write_sync(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR + beg * 2u, (uint32_t)(uintptr_t)out_bf16,
                                len * 2u, rank & 3u);
            }
        } else {
            const uint32_t rg = (m_rows + 7u) >> 3;
            const uint32_t kt0 = beg >> 4;
            const uint32_t n_kt = len >> 4;
            constexpr uint32_t kGrpBytes = (NC_DIM >> 4) * 256u; // 192 * 256 = 49,152 B
            auto *tile_buf = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x14000u);
            for (uint32_t g = 0u; g < rg; ++g) {
                const uint32_t dst_addr = NC_DEC_X_ACT_ADDR + g * kGrpBytes + kt0 * 256u;
                uint16_t *gd = (rank == 0u) ? (uint16_t *)dst_addr : tile_buf;
                for (uint32_t lk = 0u; lk < n_kt; ++lk) {
                    const uint32_t k0 = lk << 4;
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint32_t mr = g * 8u + r;
                        auto *row_d = (uint32_t *)(gd + (lk * 8u + r) * 16u);
                        if (mr < m_rows) {
                            const auto *sr = (const uint32_t *)(out_bf16 + mr * len + k0);
                            for (uint32_t kc = 0u; kc < 8u; ++kc) {
                                row_d[kc] = sr[kc];
                            }
                        } else {
                            for (uint32_t kc = 0u; kc < 8u; ++kc) {
                                row_d[kc] = 0u;
                            }
                        }
                    }
                }
                FENCE();
                if (rank != 0u) {
                    noc1_write_sync(c.lead_noc1_coord, dst_addr, (uint32_t)(uintptr_t)tile_buf, n_kt * 256u,
                                    rank & 3u);
                }
            }
        }
    }
    sync_chip();

    // Lead Core immediately multicasts already-tiled NC_DEC_X_ACT_ADDR to all cores (ZERO scalar tile_x_to_l1!)
    if (rank == 0u) {
        const uint32_t x_bytes = (m_rows == 1u) ? (NC_DIM * 2u) : (((m_rows + 7u) >> 3) * (NC_DIM >> 4) * 256u);
        noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, x_bytes);
        if (save_dram_addr != 0u && m_rows == 1u) {
            noc1_write_sync(c.dram_noc1[0], save_dram_addr, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, 0u);
        }
    }
    sync_chip();

    // When save_dram_addr != 0 and m_rows > 1, untile & write 1 contiguous 6,144 B burst per row across cores!
    if (save_dram_addr != 0u && m_rows > 1u) {
        constexpr uint32_t kKTiles = NC_DIM >> 4;
        constexpr uint32_t kGrpU16 = kKTiles * 128u;
        const auto *x_act = (const uint16_t *)NC_DEC_X_ACT_ADDR;
        auto *row_rm = (uint16_t *)NC_DEC_SCRATCH_ADDR;
        for (uint32_t m = rank; m < m_rows; m += nc) {
            const uint32_t g = m >> 3;
            const uint32_t lr = m & 7u;
            const uint16_t *gd = x_act + g * kGrpU16;
            for (uint32_t kt = 0u; kt < kKTiles; ++kt) {
                const auto *sr = (const uint32_t *)(gd + (kt * 8u + lr) * 16u);
                auto *dr = (uint32_t *)(row_rm + (kt << 4));
                for (uint32_t kc = 0u; kc < 8u; ++kc) {
                    dr[kc] = sr[kc];
                }
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], save_dram_addr + m * (NC_DIM * 2u), (uint32_t)(uintptr_t)row_rm,
                            NC_DIM * 2u, rank & 3u);
        }
        sync_chip();
    }
}

// Update distributed 3-stream wide residual from Lead Core's row-major BF16 `update_l1_on_lead` [m_rows, 3072].
[[gnu::noinline, gnu::optimize("Os")]] static void wide_write_from_lead(const float write_logit[3],
                                                                        const float ret_logit[3],
                                                                        uint32_t update_l1_on_lead, uint32_t m_rows) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    uint32_t beg = 0u, len = 0u;
    my_dim_slice(rank, c.num_cores, beg, len);

    float w_f[3], r_f[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        w_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(2.0f * nc_math::fast_sigmoid(write_logit[s])));
        r_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(1.0f - 0.1f * nc_math::fast_sigmoid(-ret_logit[s])));
    }

    // 1 single multicast of [m_rows, 3072] BF16 instead of 96*m_rows unicast NOC0 reads from Lead Core!
    if (rank == 0u) {
        noc0_mcast_all(NC_DEC_Y_L1_ADDR, update_l1_on_lead, m_rows * NC_DIM * 2u, false);
    }
    sync_chip();

    // On small grids (e.g. 8c ttsim where len = 384) with m_rows > 16, upd_all extends past META + 0x3000
    // (kMtpScNormL1); invalidate g_mtp_meta_scope uniformly across all cores (never triggers on >= 32c grids!).
    const uint32_t max_len = (((NC_DIM >> 5) + c.num_cores - 1u) / c.num_cores) << 5;
    if (m_rows * max_len * 2u > 0x3000u) {
        g_mtp_meta_scope = 0u;
    }

    if (len > 0u) {
        const uint32_t upd_src_base = (rank == 0u) ? update_l1_on_lead : NC_DEC_Y_L1_ADDR;
        // Gather contiguous [m_rows, len] BF16 into NC_DEC_META_ADDR (124 KiB, never aliases SCRATCH!)
        auto *upd_all = (uint16_t *)NC_DEC_META_ADDR;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            const auto *s32 = (const uint32_t *)(upd_src_base + (m * NC_DIM + beg) * 2u);
            auto *d32 = (uint32_t *)(upd_all + m * len);
            for (uint32_t i = 0u; i < (len >> 1); ++i) {
                d32[i] = s32[i];
            }
        }
        FENCE();

        const uint32_t row_rows = len >> 4;
        const bool use_sfpu = (row_rows == 2u) || ((row_rows & 3u) == 0u);
        if (use_sfpu) {
            const uint32_t b_max = 192u / row_rows;
            uint32_t m0 = 0u;
            while (m0 < m_rows) {
                const uint32_t bm = ((m_rows - m0) > b_max) ? b_max : (m_rows - m0);
                volatile NcVecOpDesc &vd = dec_vec_desc();
                vd.mode = 0u;
                vd.n_rows = bm * row_rows;
                vd.src0_l1 = (uint32_t)(uintptr_t)(upd_all + m0 * len);
                vd.src1_l1 = (uint32_t)(uintptr_t)local_stream_ptr(0u, m0, m_rows, len);
                vd.src2_l1 = (uint32_t)(uintptr_t)local_stream_ptr(1u, m0, m_rows, len);
                vd.src3_l1 = (uint32_t)(uintptr_t)local_stream_ptr(2u, m0, m_rows, len);
                vd.p0_bits = nc_math::f2u(r_f[0]);
                vd.p1_bits = nc_math::f2u(w_f[0]);
                vd.p2_bits = nc_math::f2u(r_f[1]);
                vd.p3_bits = nc_math::f2u(w_f[1]);
                vd.p4_bits = nc_math::f2u(r_f[2]);
                vd.p5_bits = nc_math::f2u(w_f[2]);
                dec_run_vec_op(NC_WCMD_SFPU_WIDE_WRITE);
                m0 += bm;
            }
        } else {
            for (uint32_t m = 0u; m < m_rows; ++m) {
                const uint16_t *upd = upd_all + m * len;
                for (uint32_t s = 0u; s < 3u; ++s) {
                    uint16_t *dst = local_stream_ptr(s, m, m_rows, len);
                    for (uint32_t i = 0u; i < len; ++i) {
                        const float nv =
                            r_f[s] * nc_math::bf16_to_f32(dst[i]) + w_f[s] * nc_math::bf16_to_f32(upd[i]);
                        dst[i] = nc_math::f32_to_bf16(nv);
                    }
                }
            }
        }
    }
    sync_chip();
}

// Parallel 5-RISC local tiling of row-major BF16 `[m_rows, K]` ALREADY sitting in Lead Core `src_l1_on_lead`
// into tiled `NC_DEC_X_ACT_ADDR` on ALL cores: 1 mcast + 1 sync_chip() + 5-RISC local tile (ZERO gather, ZERO 2nd/3rd sync!).
[[gnu::noinline, gnu::optimize("Os")]] static void parallel_tile_lead_to_xact(uint32_t src_l1_on_lead, uint32_t m_rows,
                                                                               uint32_t K) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t k_tiles = K >> 4;
    if (m_rows == 1u) {
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, src_l1_on_lead, K * 2u, true);
        }
        sync_chip();
        return;
    }
    const uint32_t rm_bytes = m_rows * K * 2u;
    if (rm_bytes > 196608u) {
        if (rank == 0u) {
            tile_x_to_l1((const uint16_t *)src_l1_on_lead, m_rows, K);
            const uint32_t x_bytes = ((m_rows + 7u) >> 3) * k_tiles * 256u;
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, x_bytes);
        }
        sync_chip();
        return;
    }
    if (nc > 1u) {
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_Y_L1_ADDR, src_l1_on_lead, rm_bytes, false);
        }
        mcast_release();
    }
    const uint32_t rg = (m_rows + 7u) >> 3;
    const uint32_t x_bytes = rg * k_tiles * 256u;
    const uint32_t src_rm = (rank == 0u) ? src_l1_on_lead : NC_DEC_Y_L1_ADDR;
    if (m_rows >= 6u && nc >= 32u && (k_tiles >= 96u || rg >= 2u) && x_bytes <= 196608u) {
        // Multi-core sharded transpose (up to 96 cores, <= 3 k-tiles/core): eliminates 5-RISC L1-port contention
        // (~12 us @ B=8, ~48 us @ M=32) with ZERO scratch aliasing (uses NC_DEC_X_ACT_ADDR directly)!
        const uint32_t n_sh = (nc < 96u) ? nc : 96u;
        if (rank < n_sh) {
            nc_math::tile_x_slice_5r((const uint16_t *)src_rm, (uint16_t *)NC_DEC_X_ACT_ADDR, m_rows, k_tiles, rg, rank,
                                     n_sh);
            FENCE();
            if (rank != 0u) {
                const uint32_t kt0 = (k_tiles * rank) / n_sh;
                const uint32_t kt1 = (k_tiles * (rank + 1u)) / n_sh;
                const uint32_t slice_b = (kt1 - kt0) * 256u;
                if (slice_b > 0u) {
                    const uint32_t grp_b = k_tiles * 256u;
                    const uint32_t vc = rank & 3u;
                    const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + rg;
                    for (uint32_t g = 0u; g < rg; ++g) {
                        const uint32_t off = g * grp_b + kt0 * 256u;
                        noc1_write_async(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR + off, NC_DEC_X_ACT_ADDR + off, slice_b,
                                         g & 3u, vc);
                    }
                    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t) < 0) {
                    }
                    for (uint32_t g = 0u; g < rg; ++g) {
                        while (!noc_id_idle(kNoc1, g & 3u)) {
                        }
                    }
                }
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, x_bytes, false);
        }
        mcast_release();
        return;
    }
    volatile NcDecMailbox &m = mb();
    const uint32_t seq = ++g_worker_seq;
    m.x_l1_base = src_rm;
    m.m_rows = m_rows;
    m.k_tiles = k_tiles;
    m.row_groups = rg;
    m.act_mode = 0u;
    m.cmd = NC_WCMD_TILE_X;
    FENCE();
    m.go = seq;
    FENCE();
    // BRISC tiles slice 4/5 concurrently with NCRISC(0), TRISC0(1), TRISC1(2), TRISC2(3) (Tensix regs untouched!)
    nc_math::tile_x_slice_5r((const uint16_t *)src_rm, (uint16_t *)NC_DEC_X_ACT_ADDR, m_rows, k_tiles, rg, 4u, 5u);
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
}

// Fast zero-bounce 2-row BF16 -> X_ACT tiling (MVMUL/SFPU never cross-reads unused rows 2..7 -> ZERO memset!).
[[gnu::noinline, gnu::optimize("O2")]] static void tile_2rows_direct_to_xact(const uint16_t *r0_u16,
                                                                             const uint16_t *r1_u16, uint32_t k_tiles) {
    const auto *r0 = (const uint32_t *)r0_u16;
    const auto *r1 = (const uint32_t *)r1_u16;
    auto *d = (uint32_t *)NC_DEC_X_ACT_ADDR;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t a0 = r0[0], a1 = r0[1], a2 = r0[2], a3 = r0[3];
        const uint32_t a4 = r0[4], a5 = r0[5], a6 = r0[6], a7 = r0[7];
        const uint32_t b0 = r1[0], b1 = r1[1], b2 = r1[2], b3 = r1[3];
        const uint32_t b4 = r1[4], b5 = r1[5], b6 = r1[6], b7 = r1[7];
        d[0] = a0;
        d[1] = a1;
        d[2] = a2;
        d[3] = a3;
        d[4] = a4;
        d[5] = a5;
        d[6] = a6;
        d[7] = a7;
        d[8] = b0;
        d[9] = b1;
        d[10] = b2;
        d[11] = b3;
        d[12] = b4;
        d[13] = b5;
        d[14] = b6;
        d[15] = b7;
        r0 += 8u;
        r1 += 8u;
        d += 64u;
    }
    FENCE();
}

// Local barrier-free 5-RISC BF16 activation tiling on a single core (used by MoE Phase 1/2 when m_e >= 2).
[[gnu::noinline, gnu::optimize("Os")]] static void local_tile_x_5r(const uint16_t *src_rm, uint32_t m_rows, uint32_t K,
                                                                   bool nozero = false,
                                                                   const uint16_t *row_idx = nullptr) {
    if (m_rows == 1u) {
        tile_x_to_l1((row_idx != nullptr) ? (src_rm + uint32_t(row_idx[0]) * K) : src_rm, 1u, K);
        return;
    }
    const uint32_t k_tiles = K >> 4;
    const uint32_t rg = (m_rows + 7u) >> 3;
    volatile NcDecMailbox &m = mb();
    const uint32_t seq = ++g_worker_seq;
    m.x_l1_base = (uint32_t)(uintptr_t)src_rm;
    m.dst_dram_base = (uint32_t)(uintptr_t)row_idx;
    m.m_rows = m_rows;
    m.k_tiles = k_tiles;
    m.row_groups = rg;
    m.act_mode = (row_idx != nullptr) ? 2u : (nozero ? 1u : 0u);
    m.cmd = NC_WCMD_TILE_X;
    FENCE();
    m.go = seq;
    FENCE();
    if (row_idx != nullptr) {
        nc_math::tile_x_slice_5r_indexed(src_rm, row_idx, (uint16_t *)NC_DEC_X_ACT_ADDR, m_rows, k_tiles, rg, 4u, 5u);
    } else if (nozero) {
        nc_math::tile_x_slice_5r_nozero(src_rm, (uint16_t *)NC_DEC_X_ACT_ADDR, m_rows, k_tiles, rg, 4u, 5u);
    } else {
        nc_math::tile_x_slice_5r(src_rm, (uint16_t *)NC_DEC_X_ACT_ADDR, m_rows, k_tiles, rg, 4u, 5u);
    }
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
}

// Disjoint-rect leader helpers: wait for `delta` posted NOC1 atomic increments on `kDecRectGrpArr[grp_idx]`,
// then multicast `[dst_l1, bytes)` strictly inside physically X-disjoint `c.rects[my_ri]`.
[[gnu::noinline, gnu::optimize("Os")]] static void rect_leader_wait_and_mcast(uint32_t my_ri, uint32_t grp_idx,
                                                                              uint32_t delta, uint32_t dst_l1,
                                                                              uint32_t bytes) {
    g_rect_grp_target[grp_idx] += delta;
    const uint32_t target = g_rect_grp_target[grp_idx];
    while ((int32_t)(*(const volatile uint32_t *)(kDecRectGrpArr + grp_idx * 16u) - target) < 0) {
        FENCE();
    }
    FENCE();
    noc0_mcast_rect(my_ri, dst_l1, dst_l1, bytes, false);
}

// Release all non-leader cores in each disjoint rect via a 4B VC4 FIFO epoch write (ZERO sync_chip, ZERO mcast_release!).
[[gnu::noinline, gnu::optimize("Os")]] static void rect_epoch_release(bool is_ldr, uint32_t my_ri, uint32_t ep) {
    if (is_ldr) {
        *(volatile uint32_t *)kDecRectEpoch = ep;
        FENCE();
        noc0_mcast_rect(my_ri, kDecRectEpoch, kDecRectEpoch, 4u, false);
    } else {
        while ((int32_t)(*(const volatile uint32_t *)kDecRectEpoch - ep) < 0) {
            FENCE();
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_rect_mcast_12(uint32_t addr0, uint32_t bytes0,
                                                                     uint32_t addr1 = 0u, uint32_t bytes1 = 0u) {
    uint32_t ldr[4];
    bool is_ldr = false;
    const uint32_t my_ri = dec_rect_leaders(ldr, is_ldr);
    const uint32_t ep = ++g_rect_mcast_epoch;
    if (is_ldr) {
        noc0_mcast_rect(my_ri, addr0, addr0, bytes0, false);
        if (bytes1 > 0u) {
            noc0_mcast_rect(my_ri, addr1, addr1, bytes1, false);
        }
    }
    rect_epoch_release(is_ldr, my_ri, ep);
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_atomic_inc_rect_leaders(const uint32_t ldr[4], uint32_t nr,
                                                                               uint32_t arr_addr,
                                                                               bool skip_self = true) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        const uint32_t lr = ldr[ri];
        if (!skip_self || lr != rank) {
            noc1_atomic_inc(c.all_coords[lr], arr_addr);
        }
    }
}

// M = 2..4 1-barrier lock-free gather -> kWwRmMcastL1 (12..24 KiB) mcast -> mcast_release() -> 5-RISC nozero tile!
[[gnu::noinline, gnu::optimize("Os")]] static void row32_m24_gather_mcast_xact(uint32_t m_rows, uint32_t seq_moe,
                                                                               uint32_t t0_moe,
                                                                               const NcWringPrefDesc *wring_pref) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t vc = rank & 3u;
    if (rank < m_rows) {
        if (rank != 0u) {
            noc1_write_sync(c.lead_noc1_coord, kWwRmMcastL1 + rank * 6144u, kRowNormOutL1, 6144u, vc);
            noc1_write_sync(c.lead_noc1_coord, kDecFlagArr + rank * 16u, kDecFlagOne, 4u, vc);
            if (wring_pref != nullptr) {
                dec_prefetch_wring_slot0(*wring_pref);
            }
        } else {
            if (wring_pref != nullptr) {
                dec_prefetch_wring_slot0(*wring_pref);
            }
            for (uint32_t r = 1u; r < m_rows; ++r) {
                auto *fl = (volatile uint32_t *)(kDecFlagArr + r * 16u);
                while (*fl == 0u) {
                    FENCE();
                }
                *fl = 0u;
            }
            FENCE();
            if (seq_moe != 0u) {
                erisc_all_gather_lead_wait(seq_moe, t0_moe);
            }
            noc0_mcast_all(kWwRmMcastL1, kWwRmMcastL1, m_rows * 6144u, false);
        }
    } else if (wring_pref != nullptr) {
        dec_prefetch_wring_slot0(*wring_pref);
    }
    mcast_release();
    local_tile_x_5r((const uint16_t *)kWwRmMcastL1, m_rows, NC_DIM, /*nozero=*/true);
}

// Silicon-safe 48-worker Disjoint-Rect Group-Pipelined owner -> X_ACT distribution (M = 2..32, nc >= 96, K=3072/1536):
//   - Workers rank 48..95 (disjoint from owners 0..31 & row-0 rect leaders L_0..L_{nr-1}) pull 128B/64B stripes
//     group-by-group (g = 0..rg-1), transpose into OUT_RING+1024, write 1,024B/512B to each disjoint rect leader
//     L_ri on NOC1, drain write acks, then send posted NOC1 atomic +1 to kDecRectGrpArr[g]!
//   - Each rect leader L_ri immediately multicasts group g strictly inside its own physically X-disjoint
//     c.rects[ri] (cast_reserve=0 on silicon, 100% deadlock-free per INDEX.md:227,291) OVERLAPPED with workers
//     pulling+transposing group g+1, then emits a 4B VC4 FIFO kDecRectEpoch release word (ZERO sync_chip, ZERO mcast_release!).
[[gnu::noinline, gnu::optimize("O2")]] static void transpose_sub8_bf16(uint32_t stage_l1, uint32_t out_l1,
                                                                        uint32_t r_cnt, uint32_t kt_per,
                                                                        uint32_t row_stride = 128u) {
    auto *dst32 = (uint32_t *)out_l1;
    for (uint32_t i = 0u; i < r_cnt; ++i) {
        const auto *s = (const uint32_t *)(stage_l1 + i * row_stride);
        for (uint32_t lk = 0u; lk < kt_per; ++lk) {
            uint32_t *d = dst32 + lk * 64u + (i << 3);
            const uint32_t *sk = s + (lk << 3);
            const uint32_t v0 = sk[0];
            const uint32_t v1 = sk[1];
            const uint32_t v2 = sk[2];
            const uint32_t v3 = sk[3];
            const uint32_t v4 = sk[4];
            const uint32_t v5 = sk[5];
            const uint32_t v6 = sk[6];
            const uint32_t v7 = sk[7];
            d[0] = v0;
            d[1] = v1;
            d[2] = v2;
            d[3] = v3;
            d[4] = v4;
            d[5] = v5;
            d[6] = v6;
            d[7] = v7;
        }
    }
    for (uint32_t i = r_cnt; i < 8u; ++i) {
        for (uint32_t lk = 0u; lk < kt_per; ++lk) {
            uint32_t *d = dst32 + lk * 64u + (i << 3);
            d[0] = 0u;
            d[1] = 0u;
            d[2] = 0u;
            d[3] = 0u;
            d[4] = 0u;
            d[5] = 0u;
            d[6] = 0u;
            d[7] = 0u;
        }
    }
}

// Lock-free owner-ready barrier for `parallel_tile_from_owners_to_xact` (replaces 120-core sync_chip()!).
// All cores call in lockstep with identical `n_owners >= 2`:
//   - Owners `1 <= rank < n_owners` send posted NOC1 atomic +1 to Core 0 `kDecFlagArr + 0u` (boot-zeroed, unused).
//   - Core 0 waits for all `n_owners - 1` arrivals, optionally starts deferred MoE AG (`moe_src != 0`), then mcasts
//     a 4B `kDecNwEpoch` release word to wake workers `rank 48..95`.
//   - Non-worker cores proceed directly into `parallel_tile_from_owners_to_xact` (synchronized by `rect_epoch_release`).
[[gnu::noinline, gnu::optimize("Os")]] static void
dec_owner_ready_for_xact(uint32_t n_owners, uint32_t moe_src = 0u, uint32_t moe_dst = 0u, uint32_t moe_bytes = 0u,
                         uint32_t *seq_moe_out = nullptr, uint32_t *t0_moe_out = nullptr) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t own_ep = ++g_nw_mcast_epoch;
    if (rank == 0u) {
        if (n_owners > 1u) {
            g_ww_mcast_epoch += (n_owners - 1u);
            const uint32_t tgt = g_ww_mcast_epoch;
            while ((int32_t)(*(const volatile uint32_t *)(kDecFlagArr + 0u) - tgt) < 0) {
                FENCE();
            }
            FENCE();
        }
        if (moe_bytes > 0u && moe_src != 0u && seq_moe_out != nullptr && t0_moe_out != nullptr) {
            *seq_moe_out = erisc_all_gather_lead_src_start(moe_src, moe_dst, moe_bytes, moe_bytes, *t0_moe_out);
        }
        *(volatile uint32_t *)kDecNwEpoch = own_ep;
        FENCE();
        noc0_mcast_all(kDecNwEpoch, kDecNwEpoch, 4u, false);
    } else {
        if (rank < n_owners) {
            noc1_atomic_inc(c.lead_noc1_coord, kDecFlagArr + 0u);
        }
        if (rank >= 48u && rank < 96u) {
            while ((int32_t)(*(const volatile uint32_t *)kDecNwEpoch - own_ep) < 0) {
                FENCE();
            }
            FENCE();
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
parallel_tile_from_owners_to_xact(uint32_t owner_l1, uint32_t m_rows, uint32_t K,
                                  const uint8_t *owner_ranks = nullptr, uint32_t wait_ag_seq = 0u,
                                  uint32_t wait_ag_t0 = 0u, bool has_wait_ag = false, uint32_t wait_ag_cp_dst = 0u,
                                  uint32_t wait_ag_cp_src = 0u, uint32_t wait_ag_cp_bytes = 0u,
                                  NcWringAsyncState *wring_st = nullptr) {
    static_assert(NC_DEC2_OUT_RING_ADDR + 3072u <= kRowNormOutL1, "parallel_tile stage+out[2] overlaps kRowNormOutL1");
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t k_tiles = K >> 4;
    const uint32_t kt_per = k_tiles / 48u; // 4 for K=3072, 2 for K=1536
    const uint32_t rg = (m_rows + 7u) >> 3;
    const uint32_t grp_b = k_tiles * 256u;
    const uint32_t nr = c.num_rects;
    uint32_t leader_rank[4];
    bool is_leader = false;
    const uint32_t my_ri = dec_rect_leaders(leader_rank, is_leader);
    const uint32_t ep = ++g_rect_mcast_epoch;

    if (rank >= 48u && rank < 96u) {
        const uint32_t w = rank - 48u;
        const uint32_t kt0 = w * kt_per;
        const uint32_t row_bytes = kt_per * 32u; // 128 B (K=3072) or 64 B (K=1536)
        const uint32_t slice_b = kt_per * 256u;  // 1,024 B or 512 B
        const uint32_t src_off = owner_l1 + kt0 * 32u;
        const uint32_t stage_l1 = NC_DEC2_OUT_RING_ADDR;            // 8 * 128 B = 1,024 B
        const uint32_t out_l1_base = NC_DEC2_OUT_RING_ADDR + 1024u; // 2 * 1,024 B double-buffered (< kRowNormOutL1)
        const uint32_t vc = rank & 3u;
        auto issue_grp_reads = [&](uint32_t g, uint32_t &rd_t, uint32_t &n_rd) -> uint32_t {
            const uint32_t r_beg = g << 3;
            const uint32_t r_end = ((r_beg + 8u) < m_rows) ? (r_beg + 8u) : m_rows;
            const uint32_t r_cnt = r_end - r_beg;
            uint32_t lr = w;
            while (lr >= r_cnt) {
                lr -= r_cnt;
            }
            rd_t = PHYS_RD32(kNoc0RdResp);
            n_rd = 0u;
            for (uint32_t ri = 0u; ri < r_cnt; ++ri) {
                const uint32_t r = r_beg + lr;
                const uint32_t owner = (owner_ranks != nullptr) ? uint32_t(owner_ranks[r]) : r;
                const uint32_t dst_r = stage_l1 + (lr << 7);
                if (owner == rank) {
                    gdp_copy_u32(dst_r, src_off, row_bytes >> 2);
                } else {
                    // L1-to-L1 <= 8 small 128B reads: issue full burst back-to-back on IDs 0..7 (zero mid-burst stall!)
                    noc0_read_raw(c.all_coords[owner], src_off, dst_r, row_bytes, n_rd, vc);
                    ++n_rd;
                    ++rd_t;
                }
                if (++lr == r_cnt) {
                    lr = 0u;
                }
            }
            return r_cnt;
        };

        uint32_t cur_rd_t = 0u, cur_n_rd = 0u;
        uint32_t cur_r_cnt = issue_grp_reads(0u, cur_rd_t, cur_n_rd);
        for (uint32_t g = 0u; g < rg; ++g) {
            if (cur_n_rd > 0u) {
                dec_wait_noc0(cur_rd_t, (1u << cur_n_rd) - 1u);
            }
            FENCE();

            const uint32_t cur_out = out_l1_base + ((g & 1u) << 10);
            transpose_sub8_bf16(stage_l1, cur_out, cur_r_cnt, kt_per);
            FENCE();

            // Cross-polarized 2-half pipeline when nr == 2 (zero extra packets/atomics, halves startup bubble!):
            const uint32_t dst_off = NC_DEC_X_ACT_ADDR + g * grp_b + (kt0 << 8);
            const uint32_t sub = (nr == 2u && w >= 24u) ? 1u : 0u;
            const uint32_t wr_t0 = PHYS_RD32(kNoc1WrAck);
            if (nr == 2u) {
                noc1_write_async(c.all_coords[leader_rank[sub]], dst_off, cur_out, slice_b, 0u, vc);
                noc1_write_async(c.all_coords[leader_rank[sub ^ 1u]], dst_off, cur_out, slice_b, 1u, vc);
            } else {
                for (uint32_t i = 0u; i < nr; ++i) {
                    uint32_t ri = i + (w & 1u);
                    if (ri >= nr) {
                        ri -= nr;
                    }
                    noc1_write_async(c.all_coords[leader_rank[ri]], dst_off, cur_out, slice_b, ri, vc);
                }
            }
            if (g + 1u < rg) {
                cur_r_cnt = issue_grp_reads(g + 1u, cur_rd_t, cur_n_rd);
            }
            if (nr == 2u) {
                const uint32_t slot_addr = kDecRectGrpArr + (g * 2u + sub) * 16u;
                dec_wait_noc1(wr_t0 + 2u, 0x03u);
                noc1_atomic_inc(c.all_coords[leader_rank[sub]], slot_addr);
                noc1_atomic_inc(c.all_coords[leader_rank[sub ^ 1u]], slot_addr);
            } else {
                dec_wait_noc1(wr_t0 + nr, (1u << nr) - 1u);
                dec_atomic_inc_rect_leaders(leader_rank, nr, kDecRectGrpArr + g * 16u, false);
            }
        }
        rect_epoch_release(false, my_ri, ep);
    } else if (is_leader) {
        if (nr == 2u) {
            const uint32_t half_b = grp_b >> 1;
            for (uint32_t g = 0u; g < rg; ++g) {
                const uint32_t g_base = NC_DEC_X_ACT_ADDR + g * grp_b;
                for (uint32_t step = 0u; step < 2u; ++step) {
                    const uint32_t s = my_ri ^ step;
                    rect_leader_wait_and_mcast(my_ri, g * 2u + s, 24u, g_base + (s ? half_b : 0u), half_b);
                }
            }
        } else {
            for (uint32_t g = 0u; g < rg; ++g) {
                rect_leader_wait_and_mcast(my_ri, g, 48u, NC_DEC_X_ACT_ADDR + g * grp_b, grp_b);
            }
        }
        if (has_wait_ag) {
            if (rank == 0u) {
                if (wait_ag_cp_bytes > 0u) {
                    noc0_write_sync(c.lead_coord, wait_ag_cp_dst, wait_ag_cp_src, wait_ag_cp_bytes);
                }
                if (wait_ag_seq != 0u) {
                    erisc_all_gather_lead_wait(wait_ag_seq, wait_ag_t0);
                }
                *(volatile uint32_t *)kDecRectAgDone = ep;
                FENCE();
                for (uint32_t ri = 1u; ri < nr; ++ri) {
                    noc1_write_sync(c.all_coords[leader_rank[ri]], kDecRectAgDone, kDecRectAgDone, 4u, 0u);
                }
            } else {
                while ((int32_t)(*(const volatile uint32_t *)kDecRectAgDone - ep) < 0) {
                    FENCE();
                }
                FENCE();
            }
        }
        if (wring_st != nullptr) {
            dec_prefetch_wring_slot0_wait(*wring_st);
        }
        rect_epoch_release(true, my_ri, ep);
    } else {
        if (wring_st != nullptr) {
            dec_prefetch_wring_slot0_wait(*wring_st);
        }
        rect_epoch_release(false, my_ri, ep);
    }
}

// One-time static pinning of ALL 32L GDP small metadata into 0x120000..0x138000 on non-Lead Cores rank 1..96.
[[gnu::noinline, gnu::optimize("Os")]] static void pin_gdp_meta_all_layers(uint32_t max_blocks) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    if (nc < 97u) {
        g_gdp_pin_valid = false;
        return;
    }
    uint8_t gdp_bi[32u];
    for (uint32_t gi = 0u; gi < 32u; ++gi) {
        gdp_bi[gi] = 0xFFu;
    }
    for (uint32_t bi = 0u; bi < max_blocks && bi < NC_NUM_BLOCKS; ++bi) {
        if (layer_desc(bi).mixer_kind == NC_MIXER_GDP) {
            const uint32_t gi = layer_desc(bi).sub_idx;
            if (gi < 32u) {
                gdp_bi[gi] = uint8_t(bi);
            }
        }
    }
    if (rank >= 1u && rank <= 96u) {
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        // 1. Pin 2 x 32 KiB chunks of w_decay / w_beta (cid = (gi*2 + s)*3 + p -> owner = 1 + (cid % 96), slot = cid / 96)
        for (uint32_t slot = 0u; slot < 2u; ++slot) {
            const uint32_t cid = (rank - 1u) + slot * 96u;
            const uint32_t gi = cid / 6u;
            const uint32_t rem = cid - gi * 6u;
            const uint32_t s = (rem >= 3u) ? 1u : 0u;
            const uint32_t p = rem - s * 3u;
            if (gi < 32u && gdp_bi[gi] != 0xFFu) {
                const uint32_t bi = gdp_bi[gi];
                const auto &mhb = *(const NcBlockMetaHdr *)(kDecPinMhL1 + bi * kDecPinMhStride);
                const uint32_t w_off = (s == 0u) ? mhb.off_gdp_w_decay : mhb.off_gdp_w_beta;
                noc0_read_chunked(c.dram_noc0[0], layer_desc(bi).meta_dram_addr + w_off + p * 32768u,
                                  kGdpPinWdbL1 + slot * 32768u, 32768u, 8u, vc, rd_t);
            }
        }
        // 2. Pin 32L conv_w[cb] on rank 1..66, or 32L (neg_exp_a, dt_bias, o_norm[h]) on rank 67..96
        if (rank <= 66u) {
            const uint32_t cb = rank - 1u;
            for (uint32_t gi = 0u; gi < 32u; ++gi) {
                if (gdp_bi[gi] != 0xFFu) {
                    const uint32_t bi = gdp_bi[gi];
                    const auto &mhb = *(const NcBlockMetaHdr *)(kDecPinMhL1 + bi * kDecPinMhStride);
                    noc0_read_chunked(c.dram_noc0[0], layer_desc(bi).meta_dram_addr + mhb.off_gdp_conv_w + cb * 1024u,
                                      kGdpPinConvWL1 + gi * 1024u, 1024u, 8u, vc, rd_t);
                }
            }
            gdp_noc0_drain(rd_t);
        } else {
            const uint32_t my_h = (rank - 67u) % 6u;
            for (uint32_t gi = 0u; gi < 32u; ++gi) {
                if (gdp_bi[gi] != 0xFFu) {
                    const uint32_t bi = gdp_bi[gi];
                    const auto &mhb = *(const NcBlockMetaHdr *)(kDecPinMhL1 + bi * kDecPinMhStride);
                    const uint32_t maddr = layer_desc(bi).meta_dram_addr;
                    noc0_read_chunked(c.dram_noc0[0], maddr + mhb.off_gdp_a_log, kGdpPinNegExpAL1 + gi * 64u, 64u, 8u,
                                      vc, rd_t);
                    noc0_read_chunked(c.dram_noc0[0], maddr + mhb.off_gdp_dt_bias, kGdpPinDtBiasL1 + gi * 64u, 64u, 8u,
                                      vc, rd_t);
                    noc0_read_chunked(c.dram_noc0[0], maddr + mhb.off_gdp_o_norm + my_h * 256u,
                                      kGdpPinONormL1 + gi * 256u, 256u, 8u, vc, rd_t);
                }
            }
            gdp_noc0_drain(rd_t);
            for (uint32_t gi = 0u; gi < 32u; ++gi) {
                if (gdp_bi[gi] != 0xFFu) {
                    auto *af = (float *)(kGdpPinNegExpAL1 + gi * 64u);
                    for (uint32_t h = 0u; h < 6u; ++h) {
                        af[h] = -nc_math::fast_exp(af[h]);
                    }
                }
            }
            FENCE();
        }
    }
    g_gdp_pin_valid = true;
}

// ============================================================================
// 1a. Target 1-Core-Per-Row Pipelined Wide-Residual + Static Pinned Metadata (nc >= 32, m_rows <= 32)
// ============================================================================
// Core m in [0..m_rows-1] permanently owns ALL 3 full streams [3072] BF16 (18 KiB) at kRowStream0..2L1:
//   - 1-launch 3-TRISC SFPU fused [4-chip AR +] WW + next WR + RMSNorm (ZERO mix spill, ZERO cross-core sum_sq!)
//   - 101 full norm_w[3072] F32 vectors pinned 1/core at kRowPinNormWL1 (rank == nid; DRAM fallback if nid >= nc)
//   - 28 MoE router_bias (2 KiB) + latent_norm (3 KiB) pinned on Cores 0..27 (ZERO MoE metadata DRAM reads!)
//   - M == 1: 1 barrier total (Core 0 only + mcast_release); M == 9..32: continuous 8-row ERISC1 ping-pong
//     overlapped 100% with row SFPU + Way B X_ACT group tiling + X_ACT group mcast!
static uint32_t g_dec_norm_dram[kDecMaxPinnedNorms]{};
static uint32_t g_dec_n_norms = 0u;
static uint8_t g_dec_moe_owner[NC_NUM_BLOCKS]{};
static bool g_dec_moe_pinned = false;

[[gnu::noinline, gnu::optimize("Os")]] static void ensure_dec_meta_pinned(uint32_t max_blocks,
                                                                          bool want_dim96 = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t tag = c.final_meta_addr ^ layer_desc(0u).meta_dram_addr ^ (nc << 16);
    const uint8_t want_mode = want_dim96 ? 2u : 1u;
    if (g_dec_pin_tag == tag && g_dec_pin_blocks >= max_blocks && g_dec_pin_mode == want_mode) {
        return;
    }
    const bool need_full = (g_dec_pin_tag != tag || g_dec_pin_blocks < max_blocks);
    if (need_full) {
        if (rank == 0u) {
            for (uint32_t bi = 0u; bi < max_blocks; ++bi) {
                const uint32_t maddr = layer_desc(bi).meta_dram_addr;
                if (maddr != 0u) {
                    noc0_read_sync(c.dram_noc0[0], maddr, kDecPinMhL1 + bi * kDecPinMhStride, sizeof(NcBlockMetaHdr));
                }
            }
            if (c.final_meta_addr != 0u) {
                noc0_read_sync(c.dram_noc0[0], c.final_meta_addr, kDecPinMhL1 + kDecPinFinalRlOff, 64u);
            }
            FENCE();
            noc0_mcast_all(kDecPinMhL1, kDecPinMhL1, kDecPinFinalRlOff + 64u, false);
        }
        mcast_release();

        // Deterministically register all <= 101 target norms and all 28 MoE metadata owners across every core.
        uint32_t n_norms = 0u;
        uint32_t moe_cnt = 0u;
        auto reg_norm = [&](uint32_t key, uint32_t dram_addr) {
            const uint32_t idx = n_norms++;
            g_dec_norm_idx[key] = uint8_t(idx);
            g_dec_norm_dram[idx] = dram_addr;
        };
        for (uint32_t bi = 0u; bi < NC_NUM_BLOCKS; ++bi) {
            g_dec_moe_owner[bi] = 0xFFu;
        }
        for (uint32_t bi = 0u; bi < max_blocks; ++bi) {
            const uint32_t maddr = layer_desc(bi).meta_dram_addr;
            const uint32_t fk = layer_desc(bi).ffn_kind;
            const auto &mhb = *(const NcBlockMetaHdr *)(kDecPinMhL1 + bi * kDecPinMhStride);
            if (fk == NC_FFN_MOE) {
                reg_norm(bi * 3u + 0u, maddr + mhb.off_sc_norm);
                if (moe_cnt < nc) {
                    g_dec_moe_owner[bi] = uint8_t(moe_cnt);
                    if (maddr != 0u) {
                        for (uint32_t rr = moe_cnt; rr < nc; rr += 28u) {
                            if (rank == rr) {
                                noc0_read_sync(c.dram_noc0[0], maddr + mhb.off_router_bias, kMoePinRBiasL1, 2048u);
                                noc0_read_sync(c.dram_noc0[0], maddr + mhb.off_latent_norm, kMoePinLatNormL1, 768u * 4u);
                            }
                        }
                    }
                }
                ++moe_cnt;
            }
            reg_norm(bi * 3u + 1u, maddr + mhb.off_attn_norm);
            if (fk != NC_FFN_NONE) {
                reg_norm(bi * 3u + 2u, maddr + mhb.off_ffn_norm);
            }
        }
        if (c.final_meta_addr != 0u) {
            reg_norm(NC_NUM_BLOCKS * 3u, c.final_meta_addr + 64u);
        }
        g_dec_n_norms = n_norms;
        // Pin 1 full norm_w[3072] F32 vector per core at kRowPinNormWL1 (never clobbered by dim96!).
        if (rank < n_norms && g_dec_norm_dram[rank] != 0u) {
            noc0_read_sync(c.dram_noc0[0], g_dec_norm_dram[rank], kRowPinNormWL1, NC_DIM * 4u);
        }
        pin_gdp_meta_all_layers(max_blocks);
        g_dec_moe_pinned = (nc >= 28u);
        g_dec_pin_tag = tag;
        g_dec_pin_blocks = max_blocks;
    }

    if (!want_dim96 && g_dec_pin_mode == 2u) {
        // Restore Core 0's pinned norm_w[0] at kRowPinNormWL1 (reused by kDecSumSqL1 during dim96).
        if (rank == 0u && g_dec_n_norms > 0u && g_dec_norm_dram[0] != 0u) {
            noc0_read_sync(c.dram_noc0[0], g_dec_norm_dram[0], kRowPinNormWL1, NC_DIM * 4u);
        }
    } else if (want_dim96 && rank < 96u) {
        // Pin all <= 101 local 128 B norm_w slices [rank*32 .. rank*32+31] into kDecPinNormL1 (reuses kRowStream0..2L1).
        // Hard Law #1: throttle DRAM NOC0 reads to <= 4 in-flight per core!
        const uint32_t vc = rank & 3u;
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        for (uint32_t i = 0u; i < g_dec_n_norms; ++i) {
            if (g_dec_norm_dram[i] != 0u) {
                while ((int32_t)(rd_t - PHYS_RD32(kNoc0RdResp)) >= 4) {
                }
                noc0_read_chunked(c.dram_noc0[0], g_dec_norm_dram[i] + rank * 128u, kDecPinNormL1 + i * 128u, 128u,
                                  i & 3u, vc, rd_t);
            }
        }
        gdp_noc0_drain(rd_t);
        for (uint32_t id = 0u; id < 4u; ++id) {
            while (!noc_id_idle(kNoc0, id)) {
            }
        }
        if (rank == 0u) {
            auto *sq = (uint32_t *)kDecSumSqL1;
            for (uint32_t i = 0u; i < (96u * 32u); ++i) {
                sq[i] = 0u;
            }
            FENCE();
        }
    }
    sync_chip();
    g_dec_pin_mode = want_mode;
}

static inline const NcBlockMetaHdr &pinned_mh(uint32_t bi) {
    return *(const NcBlockMetaHdr *)(kDecPinMhL1 + bi * kDecPinMhStride);
}

static inline const float *pinned_final_rl() {
    return (const float *)(kDecPinMhL1 + kDecPinFinalRlOff);
}

// Issue async NOC0 fetch of full FP32 norm_w[3072] (12 KiB) from pinned owner L1 (or DRAM ch0 fallback if nid >= nc).
// Returns L1 addr holding norm_w once completed; sets `started = true` iff an async NOC0 read was issued on `id`.
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t row32_fetch_norm_w_async(uint32_t nid, uint32_t rank,
                                                                                 uint32_t nc, uint32_t vc, uint32_t id,
                                                                                 uint32_t &rd_t, bool &started) {
    const volatile NcDecCfg &c = cfg_ro();
    if (nid < nc) {
        if (nid == rank) {
            started = false;
            return kRowPinNormWL1;
        }
        noc0_read_chunked(c.all_coords[nid], kRowPinNormWL1, kRowNormWL1, NC_DIM * 4u, id, vc, rd_t);
        started = true;
        return kRowNormWL1;
    }
    noc0_read_chunked(c.dram_noc0[0], g_dec_norm_dram[nid], kRowNormWL1, NC_DIM * 4u, id, vc, rd_t);
    started = true;
    return kRowNormWL1;
}

[[gnu::noinline, gnu::optimize("Os")]] static uint32_t row32_fetch_norm_w_sync(uint32_t nid, uint32_t rank, uint32_t nc,
                                                                               uint32_t vc) {
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    bool started = false;
    const uint32_t nw_l1 = row32_fetch_norm_w_async(nid, rank, nc, vc, 4u, rd_t, started);
    if (started) {
        dec_wait_noc0(rd_t, 1u << 4);
        FENCE();
    }
    return nw_l1;
}

// Initialize 1-core-per-row 3-stream wide residuals [3072] BF16 on Cores 0..m_rows-1.
[[gnu::noinline, gnu::optimize("Os")]] static void init_streams_from_embed_row32(uint32_t m_rows) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    if (rank < m_rows) {
        noc0_read_sync(c.dram_noc0[0], c.embed_in_dram_addr + rank * NC_DIM * 2u, kRowStream0L1, NC_DIM * 2u);
        const auto *s0 = (const uint32_t *)kRowStream0L1;
        auto *s1 = (uint32_t *)kRowStream1L1;
        auto *s2 = (uint32_t *)kRowStream2L1;
        constexpr uint32_t kWords = (NC_DIM * 2u) >> 2;
        for (uint32_t i = 0u; i < kWords; ++i) {
            const uint32_t v = s0[i];
            s1[i] = v;
            s2[i] = v;
        }
        FENCE();
    }
    if (m_rows > 1u) {
        sync_chip();
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dump_stream_snap_row32(uint32_t snap_idx, uint32_t m_snap,
                                                                          uint32_t /*m_rows*/) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    if (rank == m_snap) {
        const uint32_t ptrs[3] = {kRowStream0L1, kRowStream1L1, kRowStream2L1};
        const uint32_t base = c.snap_dram_addr + snap_idx * (NC_STREAMS * NC_DIM * 4u);
        auto *buf = (float *)NC_DEC_SCRATCH_ADDR;
        for (uint32_t s = 0u; s < NC_STREAMS; ++s) {
            const auto *src = (const uint16_t *)ptrs[s];
            for (uint32_t i = 0u; i < NC_DIM; ++i) {
                buf[i] = nc_math::bf16_to_f32(src[i]);
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], base + s * NC_DIM * 4u, NC_DEC_SCRATCH_ADDR, NC_DIM * 4u, rank & 3u);
        }
    }
    sync_chip();
}

// Way B multi-core single-row-group (`g`) tiling directly from owner cores [8*g .. min(8*g+8, m_rows)) kRowNormOutL1
// into Core 0 `dst_base + g * 49152`.
// - disjoint_16_31 == false: 96 workers (rank 0..95, 2 K-tiles/core, 512 B write) on nc >= 96!
#ifndef NC_DEC_MODE_B1
// - tile_mode == 0u: ALL 96 cores (rank 0..95 -> 2 K-tiles/core, 512 B write)
// - tile_mode == 1u: avoids rank 16..31 (96c on 120c, 64c on 100c)
// - tile_mode == 2u: strictly avoids ALL rank 0..31 (rank 32..95 -> 64 workers, 3 K-tiles/core, 768 B write; 120c & 100c)
[[gnu::noinline, maybe_unused]] static void row32_tile_group_to_dst(uint32_t g, uint32_t m_rows, uint32_t dst_base,
                                                                    uint32_t tile_mode) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    uint32_t w = 0u;
    uint32_t kt_per = 2u;
    if (tile_mode == 0u) {
        if (rank >= 96u) {
            return;
        }
        w = rank;
    } else if (tile_mode == 2u) {
        kt_per = 3u;
        if (rank >= 32u && rank < 96u) {
            w = rank - 32u;
        } else {
            return;
        }
    } else if (nc >= 112u) {
        if (rank < 16u) {
            w = rank;
        } else if (rank >= 32u && rank < 112u) {
            w = rank - 16u;
        } else {
            return;
        }
    } else {
        kt_per = 3u;
        if (rank < 16u) {
            w = rank;
        } else if (rank >= 32u && rank < 80u) {
            w = rank - 16u;
        } else {
            return;
        }
    }
    const uint32_t r0 = g << 3;
    const uint32_t r1 = (r0 + 8u < m_rows) ? (r0 + 8u) : m_rows;
    const uint32_t rc = r1 - r0;
    const uint32_t kt0 = w * kt_per;
    const uint32_t row_bytes = kt_per * 32u;             // 64 B or 96 B (16B-aligned!)
    const uint32_t src_off = kRowNormOutL1 + (kt0 << 5); // 32B-aligned
    const uint32_t stage_l1 = NC_DEC2_OUT_RING_ADDR;     // 8 * 128 B = 1,024 B (strictly < kRowNormOutL1)
    const uint32_t vc = rank & 3u;
    uint32_t lr = w;
    while (lr >= rc) {
        lr -= rc;
    }
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    uint32_t n_rd = 0u;
    for (uint32_t ri = 0u; ri < rc; ++ri) {
        const uint32_t owner = r0 + lr;
        const uint32_t dst_r = stage_l1 + (lr << 7);
        if (owner == rank) {
            const auto *s = (const uint32_t *)src_off;
            auto *d = (uint32_t *)dst_r;
            const uint32_t nw = row_bytes >> 2;
            for (uint32_t k = 0u; k < nw; ++k) {
                d[k] = s[k];
            }
        } else {
            const uint32_t id = n_rd % 6u;
            if (n_rd >= 6u) {
                while (!noc_id_idle(kNoc0, id)) {
                }
            }
            noc0_read_raw(c.all_coords[owner], src_off, dst_r, row_bytes, id, vc);
            ++n_rd;
            ++rd_t;
        }
        if (++lr == rc) {
            lr = 0u;
        }
    }
    if (n_rd > 0u) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0) {
        }
        const uint32_t max_id = (n_rd < 6u) ? n_rd : 6u;
        for (uint32_t id = 0u; id < max_id; ++id) {
            while (!noc_id_idle(kNoc0, id)) {
            }
        }
    }
    FENCE();

    constexpr uint32_t kGrpB = 192u * 256u;
    const uint32_t dst_off = dst_base + g * kGrpB + (kt0 << 8);
    // Non-Lead workers stage into stage_l1 + 1024 B (<= 768 B in OUT_RING, strictly < kRowNormOutL1)
    // so tiling into Core 0's W_RING NEVER clobbers non-Lead workers' prefetched W_RING[0]!
    const uint32_t local_out = (rank == 0u) ? dst_off : (stage_l1 + 1024u);
    auto *dst32 = (uint32_t *)local_out;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (i < rc) {
            const auto *s = (const uint32_t *)(stage_l1 + (i << 7));
            for (uint32_t lk = 0u; lk < kt_per; ++lk) {
                uint32_t *d = dst32 + lk * 64u + (i << 3);
                const uint32_t *sk = s + (lk << 3);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    d[k] = sk[k];
                }
            }
        } else {
            for (uint32_t lk = 0u; lk < kt_per; ++lk) {
                uint32_t *d = dst32 + lk * 64u + (i << 3);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    d[k] = 0u;
                }
            }
        }
    }
    FENCE();
    if (rank != 0u) {
        noc1_write_sync(c.lead_noc1_coord, dst_off, local_out, kt_per * 256u, vc);
    }
}
#endif

// Helper: launch 1-core full-row Wide-Read + RMSNorm (WIDE_READ_V2) into `out_l1`.
// - When `wait_nw_ep != 0u`: overlaps Core 0's 12 KiB norm_w fetch + mcast behind S0/S1/S2 unpack+mix+rsqrt3!
// - When `async_nid != 0xFFFFFFFFu` (and `wait_nw_ep == 0u`): overlaps per-core norm_w NOC0 fetch with S0/S1/S2!
[[gnu::noinline, gnu::optimize("Os")]] static void
row32_launch_wide_read(const float read_logit[3], uint32_t nw_l1, uint32_t out_l1, uint32_t async_nid = 0xFFFFFFFFu,
                       uint32_t wait_nw_ep = 0u) {
    float alpha[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(read_logit[s])));
    }
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const bool mcast_nw = (wait_nw_ep != 0u);
    const bool self_pin = (async_nid != 0xFFFFFFFFu) && (async_nid < c.num_cores) && (async_nid == rank);
    const bool do_async = mcast_nw ? !self_pin : ((async_nid != 0xFFFFFFFFu) && !self_pin);
    const uint32_t eff_nw =
        mcast_nw ? (self_pin ? kRowPinNormWL1 : kRowNormWL1)
                 : ((async_nid != 0xFFFFFFFFu) ? (do_async ? kRowNormWL1 : kRowPinNormWL1) : nw_l1);
    volatile NcVecOpDesc &vd = dec_vec_desc();
    vd.mode = 0u;
    vd.n_rows = 192u;
    vd.count = do_async ? 0xA5A5u : 0u;
    vd.done_val = do_async ? 0u : 1u;
    vd.src0_l1 = kRowStream0L1;
    vd.src1_l1 = kRowStream1L1;
    vd.src2_l1 = kRowStream2L1;
    vd.src3_l1 = eff_nw;
    vd.out0_l1 = out_l1;
    vd.aux_l1 = kRowAuxL1;
    vd.p0_bits = nc_math::f2u(alpha[0]);
    vd.p1_bits = nc_math::f2u(alpha[1]);
    vd.p2_bits = nc_math::f2u(alpha[2]);
    vd.p3_bits = nc_math::f2u(1.0f / float(NC_DIM));
    vd.p4_bits = nc_math::f2u(1e-5f);
    if (mcast_nw) {
        const uint32_t rseq = dec_launch_vec_op(NC_WCMD_WIDE_READ_V2);
        if (rank == 0u) {
            const uint32_t nw_src = self_pin ? kRowPinNormWL1 : row32_fetch_norm_w_sync(async_nid, 0u, c.num_cores, 0u);
            if (do_async) {
                FENCE();
                vd.done_val = 1u;
                FENCE();
            }
            noc0_mcast_all(kRowNormWL1, nw_src, NC_DIM * 4u, false);
            *(volatile uint32_t *)kDecNwEpoch = wait_nw_ep;
            FENCE();
            noc0_mcast_all(kDecNwEpoch, kDecNwEpoch, 4u, false);
        } else if (do_async) {
            while ((int32_t)(*(const volatile uint32_t *)kDecNwEpoch - wait_nw_ep) < 0) {
            }
            FENCE();
            vd.done_val = 1u;
            FENCE();
        }
        dec_wait_vec_op(rseq);
        vd.count = 0u;
    } else if (do_async) {
        const uint32_t rseq = dec_launch_vec_op(NC_WCMD_WIDE_READ_V2);
        row32_fetch_norm_w_sync(async_nid, rank, c.num_cores, rank & 3u);
        FENCE();
        vd.done_val = 1u;
        FENCE();
        dec_wait_vec_op(rseq);
        vd.count = 0u;
    } else {
        dec_run_vec_op(NC_WCMD_WIDE_READ_V2);
    }
}

// Standalone 1-core-per-row Wide-Read + RMSNorm -> tiled X_ACT_L1!
// M == 1: Core 0 runs 1-launch WIDE_READ mode=0 -> X_ACT_L1 + mcast_release (1 BARRIER TOTAL!).
// M == 2..4: Gather kRowNormOutL1 -> Core 0 SCRATCH before sync_chip -> 12..24 KiB Y_L1 mcast + local_tile_x_5r!
[[gnu::noinline, gnu::optimize("Os")]] static void dec_wide_read_norm_row32(const float read_logit[3],
                                                                            uint32_t norm_key, uint32_t m_rows,
                                                                            uint32_t save_dram_addr, bool need_xact) {
    NC_DEC_ASSUME_M(m_rows);
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t nid = uint32_t(g_dec_norm_idx[norm_key]);

    if (kDecModeB1 && m_rows == 1u) {
        if (rank == 0u) {
            row32_launch_wide_read(read_logit, 0u, NC_DEC_X_ACT_ADDR, nid);
            if (save_dram_addr != 0u) {
                const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                noc1_write_async(c.dram_noc1[0], save_dram_addr, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, 0u, 0u);
                if (need_xact) {
                    noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, false);
                }
                dec_wait_noc1(wr_t, 0x01u);
            } else if (need_xact) {
                noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, false);
            }
        }
        mcast_release();
        return;
    }

    const bool mcast_nw = kDecModeB8 && (m_rows > 4u);
    if (mcast_nw) {
        if (rank == 0u) {
            const uint32_t nw_src = row32_fetch_norm_w_sync(nid, 0u, nc, 0u);
            noc0_mcast_all(kRowNormWL1, nw_src, NC_DIM * 4u, nw_src == kRowPinNormWL1);
        }
        mcast_release();
    }

    // M = 2..3 lock-free 1-barrier fast path: gather m_rows*6144 B (12..18 KiB) to Core 0 kWwRmMcastL1 ->
    // mcast ONLY 12..18 KiB -> ONE mcast_release() -> 5-RISC local_tile_x_5r(nozero=true)! (ZERO sync_chip!)
    // (For M >= 4, disjoint-rect parallel_tile_from_owners_to_xact wins by ~0.16 ms on silicon.)
    if (kDecModeB1 && m_rows <= 3u && need_xact) {
        if (rank < m_rows) {
            const uint32_t out_l1 = (rank == 0u) ? kWwRmMcastL1 : kRowNormOutL1;
            row32_launch_wide_read(read_logit, 0u, out_l1, nid);
            if (save_dram_addr != 0u) {
                noc1_write_sync(c.dram_noc1[0], save_dram_addr + rank * NC_DIM * 2u, out_l1, NC_DIM * 2u, vc);
            }
        }
        row32_m24_gather_mcast_xact(m_rows, 0u, 0u, nullptr);
        return;
    }

    const bool lead_gather = (nc < 96u);
    if (rank < m_rows) {
        if (mcast_nw) {
            row32_launch_wide_read(read_logit, kRowNormWL1, kRowNormOutL1);
        } else {
            row32_launch_wide_read(read_logit, 0u, kRowNormOutL1, nid);
        }
        if (save_dram_addr != 0u) {
            noc1_write_sync(c.dram_noc1[0], save_dram_addr + rank * NC_DIM * 2u, kRowNormOutL1, NC_DIM * 2u, vc);
        }
        if (need_xact && lead_gather) {
            if (rank == 0u) {
                gdp_copy_u32(NC_DEC_SCRATCH_ADDR, kRowNormOutL1, (NC_DIM * 2u) >> 2);
                FENCE();
            } else {
                noc1_write_sync(c.lead_noc1_coord, NC_DEC_SCRATCH_ADDR + rank * NC_DIM * 2u, kRowNormOutL1, NC_DIM * 2u,
                                vc);
            }
        }
    }
    sync_chip();

    if (need_xact) {
        if (lead_gather) {
            parallel_tile_lead_to_xact(NC_DEC_SCRATCH_ADDR, m_rows, NC_DIM);
        } else {
            parallel_tile_from_owners_to_xact(kRowNormOutL1, m_rows, NC_DIM);
        }
    }
}

// Forward declarations for pre-routed MoE overlap during GDP post-mixer WIDE_WRITE Step 0/1!
[[gnu::noinline, gnu::optimize("Os")]] static void
moe_run_router_core(const NcLayerDesc &ld, const NcBlockMetaHdr &mh, uint32_t m_rows, const uint32_t sh_ldr[4],
                    uint32_t sh_nr, bool use_moe_quad, uint32_t ag_src_base, uint32_t z_arr_addr, uint32_t rh_arr_addr,
                    bool rect_sh_fast);
[[gnu::noinline, gnu::optimize("Os")]] static void
moe_run_rh_builder_core(uint32_t m_rows, const uint32_t sh_ldr[4], uint32_t sh_nr, uint32_t rh_arr_addr);

// Fused 1-core-per-row [4-chip BF16 AR Sum +] WIDE_WRITE + NEXT WIDE_READ + RMSNorm -> tiled X_ACT_L1!
// - Input partial in Core 0 Y_L1 (ag_already_in_y_l1 == true) or SCRATCH (false) is row-major [m_rows, 3072] BF16!
// - Optional `moe_ag_pack_bytes > 0`: overlaps deferred Shortcut MoE ERISC1 AllGather (<= 28.7 KiB/chip) 100% with
//   WIDE_WRITE / X_ACT tiling so ERISC1 AG latency is 0.0 us on the critical path!
[[gnu::noinline, gnu::optimize("Os")]] static void
dec_ar_wide_write_read_norm_row32(const float write_logit[3], const float ret_logit[3], const float next_read_logit[3],
                                  uint32_t next_norm_key, uint32_t m_rows, bool ag_already_in_y_l1,
                                  uint32_t save_dram_addr, bool need_xact, uint32_t moe_ag_pack_bytes = 0u,
                                  const NcWringPrefDesc *wring_pref = nullptr, bool quad_in_scratch = false,
                                  const NcLayerDesc *moe_rt_ld = nullptr, const NcBlockMetaHdr *moe_rt_mh = nullptr) {
    NC_DEC_ASSUME_M(m_rows);
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t nid = uint32_t(g_dec_norm_idx[next_norm_key]);

    // Compute 9 fast_sigmoid coefficients ONLY on rank < m_rows (skip completely on rank >= m_rows!).
    float w_f[3], r_f[3], alpha[3];
    auto init_ww_coeffs = [&]() __attribute__((noinline, optimize("Os"))) {
        for (uint32_t s = 0u; s < 3u; ++s) {
            w_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(2.0f * nc_math::fast_sigmoid(write_logit[s])));
            r_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(1.0f - 0.1f * nc_math::fast_sigmoid(-ret_logit[s])));
            alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(next_read_logit[s])));
        }
    };

    auto launch_ww = [&](uint32_t mode, uint32_t src0_l1, const uint32_t ar_p[4], uint32_t nw_l1, uint32_t out_l1,
                         bool async_nw = false, uint32_t moe_cp_dst = 0u, uint32_t moe_cp_src = 0u,
                         uint32_t moe_cp_bytes = 0u, const NcWringPrefDesc *pref = nullptr,
                         uint32_t moe_prepack_bytes = 0u,
                         NcWringAsyncState *wring_st = nullptr) __attribute__((noinline, optimize("Os"))) {
        const bool do_async_nw = async_nw && !(nid < nc && nid == rank);
        const uint32_t eff_nw = async_nw ? (do_async_nw ? kRowNormWL1 : kRowPinNormWL1) : nw_l1;
        auto *cfg = (NcFusedWwCfg *)(kRowAuxL1 + 64u);
        for (uint32_t s = 0u; s < 3u; ++s) {
            cfg->r_bits[s] = nc_math::f2u(r_f[s]);
            cfg->w_bits[s] = nc_math::f2u(w_f[s]);
            cfg->a_bits[s] = nc_math::f2u(alpha[s]);
        }
        cfg->inv_dim_bits = nc_math::f2u(1.0f / float(NC_DIM));
        cfg->eps_bits = nc_math::f2u(1e-5f);
        cfg->norm_w_l1 = eff_nw;
        for (uint32_t w = 0u; w < 4u; ++w) {
            cfg->ar_ptr[w] = ar_p[w];
        }
        FENCE();
        volatile NcVecOpDesc &vd = dec_vec_desc();
        vd.mode = mode;
        vd.n_rows = 192u;
        vd.count = do_async_nw ? 0xA5A5u : 0u;
        vd.done_val = do_async_nw ? 0u : 3u;
        vd.src0_l1 = src0_l1;
        vd.src1_l1 = kRowStream0L1;
        vd.src2_l1 = kRowStream1L1;
        vd.src3_l1 = kRowStream2L1;
        vd.out0_l1 = out_l1;
        vd.aux_l1 = kRowAuxL1;
        if (do_async_nw || moe_cp_bytes > 0u || pref != nullptr || moe_prepack_bytes > 0u) {
            const uint32_t wseq = dec_launch_vec_op(NC_WCMD_WIDE_WRITE_V2);
            if (do_async_nw) {
                row32_fetch_norm_w_sync(nid, rank, nc, vc);
                FENCE();
                vd.done_val = 1u;
                FENCE();
            }
            if (moe_cp_bytes > 0u) {
                gdp_copy_u32(moe_cp_dst, moe_cp_src, moe_cp_bytes >> 2);
                FENCE();
            }
            if (moe_prepack_bytes > 0u) {
                if (rank == 0u) {
                    gdp_copy_u32(kMoePrePackL1, kMoeL1ZLat, 896u >> 2);
                    dec_zero_u32(kMoePrePackL1 + m_rows * 896u, (moe_prepack_bytes - m_rows * 896u) >> 2);
                    FENCE();
                } else {
                    noc1_write_sync(c.lead_noc1_coord, kMoePrePackL1 + rank * 896u, kMoeL1ZLat, 896u, vc);
                }
            }
            if (pref != nullptr) {
                if (wring_st != nullptr) {
                    dec_prefetch_wring_slot0_start(*pref, *wring_st);
                } else {
                    dec_prefetch_wring_slot0(*pref);
                }
            }
            dec_wait_vec_op(wseq);
            vd.count = 0u;
        } else {
            dec_run_vec_op(NC_WCMD_WIDE_WRITE_V2);
        }
    };

    // Fast path 1: M == 1 (4-chip AG already in Core 0 Y_L1 or 1-chip in SCRATCH) -> ONLY 1 BARRIER TOTAL!
    if (kDecModeB1 && m_rows == 1u) {
        if (rank == 0u) {
            init_ww_coeffs();
            uint32_t seq_moe = 0u, t0_moe = 0u;
            uint32_t cp_dst = 0u, cp_src = 0u, cp_b = 0u;
            if (moe_ag_pack_bytes > 0u) {
                if (c.num_chips > 1u) {
                    seq_moe = erisc_all_gather_lead_src_start(kMoeL1ZLat, kMoeAgDstL1_Lo, moe_ag_pack_bytes,
                                                              moe_ag_pack_bytes, t0_moe);
                }
                cp_dst = kMoeAgDstL1_Lo + c.chip_rank * moe_ag_pack_bytes;
                cp_src = kMoeL1ZLat;
                cp_b = moe_ag_pack_bytes;
            }
            if (ag_already_in_y_l1) {
                const uint32_t ar_p[4] = {NC_DEC_Y_L1_ADDR + 0u * 6144u, NC_DEC_Y_L1_ADDR + 1u * 6144u,
                                          NC_DEC_Y_L1_ADDR + 2u * 6144u, NC_DEC_Y_L1_ADDR + 3u * 6144u};
                launch_ww(4u, 0u, ar_p, 0u, NC_DEC_X_ACT_ADDR, /*async_nw=*/true, cp_dst, cp_src, cp_b, wring_pref);
            } else {
                const uint32_t ar_z[4] = {0u, 0u, 0u, 0u};
                launch_ww(3u, NC_DEC_SCRATCH_ADDR, ar_z, 0u, NC_DEC_X_ACT_ADDR, /*async_nw=*/true, cp_dst, cp_src, cp_b,
                          wring_pref);
            }
            if (save_dram_addr != 0u) {
                const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                noc1_write_async(c.dram_noc1[0], save_dram_addr, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, 0u, 0u);
                if (need_xact) {
                    noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, false);
                }
                dec_wait_noc1(wr_t, 0x01u);
            } else if (need_xact) {
                noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, false);
            }
            if (seq_moe != 0u) {
                erisc_all_gather_lead_wait(seq_moe, t0_moe);
            }
        } else if (wring_pref != nullptr) {
            dec_prefetch_wring_slot0(*wring_pref);
        }
        mcast_release();
        return;
    }

    // Fast path 2: 2 <= M <= 8, 4-chip AG already in Core 0 Y_L1 (overlap deferred MoE AG + norm_w + W_RING with WW!)
    if (ag_already_in_y_l1) {
        const uint32_t bytes_pad = m_rows * NC_DIM * 2u;
        const bool fast_m24 = (kDecModeB1 && m_rows <= 3u && need_xact);
        const bool lead_gather = (nc < 96u);
        uint32_t seq_moe = 0u, t0_moe = 0u;
        if (rank == 0u && moe_ag_pack_bytes > 0u) {
            seq_moe = erisc_all_gather_lead_src_start(kMoeL1ZLat, kMoeAgDstL1_Lo, moe_ag_pack_bytes, moe_ag_pack_bytes,
                                                      t0_moe);
        }
        if (rank < m_rows) {
            init_ww_coeffs();
            const uint32_t out_l1 = (fast_m24 && rank == 0u) ? kWwRmMcastL1 : kRowNormOutL1;
            const NcWringPrefDesc *ww_pref = fast_m24 ? nullptr : wring_pref;
            uint32_t ar_p[4];
            if (rank == 0u) {
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    ar_p[chp] = NC_DEC_Y_L1_ADDR + chp * bytes_pad;
                }
                const uint32_t cp_dst = (moe_ag_pack_bytes > 0u) ? (kMoeAgDstL1_Lo + c.chip_rank * moe_ag_pack_bytes) : 0u;
                launch_ww(4u, 0u, ar_p, 0u, out_l1, /*async_nw=*/true, cp_dst, kMoeL1ZLat, moe_ag_pack_bytes, ww_pref);
            } else {
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                bool nw_async = false;
                const uint32_t nw_l1 = row32_fetch_norm_w_async(nid, rank, nc, vc, 4u, rd_t, nw_async);
                for (uint32_t ci = 0u; ci < 4u; ++ci) {
                    const uint32_t chp = (ci + rank) & 3u;
                    ar_p[chp] = NC_DEC_SCRATCH_ADDR + chp * 0x2000u;
                    noc0_read_chunked(c.lead_coord, NC_DEC_Y_L1_ADDR + chp * bytes_pad + rank * 6144u, ar_p[chp], 6144u,
                                      chp, vc, rd_t);
                }
                dec_wait_noc0(rd_t, 0x0Fu | (nw_async ? 0x10u : 0u));
                FENCE();
                launch_ww(4u, 0u, ar_p, nw_l1, out_l1, false, 0u, 0u, 0u, ww_pref);
            }
            if (save_dram_addr != 0u) {
                noc1_write_sync(c.dram_noc1[0], save_dram_addr + rank * 6144u, out_l1, 6144u, vc);
            }
            if (!fast_m24 && need_xact && lead_gather) {
                if (rank == 0u) {
                    gdp_copy_u32(NC_DEC_SCRATCH_ADDR, kRowNormOutL1, (NC_DIM * 2u) >> 2);
                    FENCE();
                } else {
                    noc1_write_sync(c.lead_noc1_coord, NC_DEC_SCRATCH_ADDR + rank * 6144u, kRowNormOutL1, 6144u, vc);
                }
            }
        } else if (!fast_m24 && wring_pref != nullptr) {
            dec_prefetch_wring_slot0(*wring_pref);
        }
        if (fast_m24) {
            row32_m24_gather_mcast_xact(m_rows, seq_moe, t0_moe, wring_pref);
            return;
        }
        if (need_xact && !lead_gather) {
            dec_owner_ready_for_xact(m_rows);
            parallel_tile_from_owners_to_xact(kRowNormOutL1, m_rows, NC_DIM, nullptr, seq_moe, t0_moe,
                                              moe_ag_pack_bytes > 0u);
            return;
        }
        if (seq_moe != 0u && rank == 0u) {
            erisc_all_gather_lead_wait(seq_moe, t0_moe);
        }
        sync_chip();
        if (need_xact) {
            parallel_tile_lead_to_xact(NC_DEC_SCRATCH_ADDR, m_rows, NC_DIM);
        }
        return;
    }

    // Fast path 3: 1-chip (M = 2..32)
    if (c.num_chips <= 1u) {
        const uint32_t ar_z[4] = {0u, 0u, 0u, 0u};
        const bool mcast_nw = kDecModeB8 && (m_rows > 4u);
        if (mcast_nw) {
            if (rank == 0u) {
                const uint32_t nw_src = row32_fetch_norm_w_sync(nid, 0u, nc, 0u);
                noc0_mcast_all(kRowNormWL1, nw_src, NC_DIM * 4u, nw_src == kRowPinNormWL1);
            }
            mcast_release();
        }
        const bool fast_m24 = (kDecModeB1 && m_rows <= 3u && need_xact);
        const bool lead_gather = (nc < 96u);
        if (rank < m_rows) {
            init_ww_coeffs();
            const uint32_t out_l1 = (fast_m24 && rank == 0u) ? kWwRmMcastL1 : kRowNormOutL1;
            uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
            bool nw_async = false;
            const uint32_t nw_l1 =
                mcast_nw ? kRowNormWL1 : row32_fetch_norm_w_async(nid, rank, nc, vc, 4u, rd_t, nw_async);
            if (rank != 0u) {
                noc0_read_chunked(c.lead_coord, NC_DEC_SCRATCH_ADDR + rank * 6144u, NC_DEC_SCRATCH_ADDR, 6144u, 0u, vc,
                                  rd_t);
            }
            if (nw_async || rank != 0u) {
                dec_wait_noc0(rd_t, (nw_async ? 0x10u : 0u) | ((rank != 0u) ? 0x01u : 0u));
                FENCE();
            }
            launch_ww(3u, NC_DEC_SCRATCH_ADDR, ar_z, nw_l1, out_l1);
            if (save_dram_addr != 0u) {
                noc1_write_sync(c.dram_noc1[0], save_dram_addr + rank * 6144u, out_l1, 6144u, vc);
            }
            if (moe_ag_pack_bytes > 0u) {
                if (kDecModeB1 || m_rows <= 8u) {
                    if (rank == 0u) {
                        gdp_copy_u32(kMoeAgDstL1_Lo, kMoeL1ZLat, moe_ag_pack_bytes >> 2);
                        FENCE();
                    }
                } else if (rank == 0u) {
                    gdp_copy_u32(kMoeAgDstL1_Hi, kMoeL1ZLat, 896u >> 2);
                    FENCE();
                } else {
                    noc1_write_sync(c.lead_noc1_coord, kMoeAgDstL1_Hi + rank * 896u, kMoeL1ZLat, 896u, vc);
                }
            }
            if (!fast_m24 && need_xact && lead_gather) {
                if (rank == 0u) {
                    gdp_copy_u32(NC_DEC_Y_L1_ADDR, kRowNormOutL1, (NC_DIM * 2u) >> 2);
                    FENCE();
                } else {
                    noc1_write_sync(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + rank * 6144u, kRowNormOutL1, 6144u, vc);
                }
            }
        }
        if (fast_m24) {
            row32_m24_gather_mcast_xact(m_rows, 0u, 0u, nullptr);
            return;
        }
        sync_chip();
        if (need_xact) {
            if (lead_gather) {
                parallel_tile_lead_to_xact(NC_DEC_Y_L1_ADDR, m_rows, NC_DIM);
            } else {
                parallel_tile_from_owners_to_xact(kRowNormOutL1, m_rows, NC_DIM);
            }
        }
        return;
    }

    // Fast path 4: 4-chip M = 4 or 8..32 (defer_ar): SINGLE-SHOT 4-HUB ERISC1 L1_QUAD ALLGATHER!
    //   - Uses locked ERISC1's TT_ETH_FLAG_L1_QUAD mode: splits M rows across 4 quadrant hub cores
    //     hub[q] = q * q_rows (q_rows = ceil(M/4) <= 8, q_bytes <= 48 KiB, 4 * q_bytes <= 192 KiB == X_ACT!).
    //   - Step 0: overlaps norm_w mcast + init_ww_coeffs (rank < m_rows) + W_RING[0] prefetch (rank >= m_rows)
    //     behind ERISC1 L1_QUAD AG (ZERO cost on rank 0..m_rows-1!).
    //   - Step 1: launches WIDE_WRITE_V2 IMMEDIATELY; non-hubs stream ar_p in 3 chunks overlapped with TRISC0/1/2,
    //     then start async W_RING[0] prefetch on NOC0 id=4 overlapped with chunk 2 + rsqrt3 + parallel_tile!
    //   - Deferred MoE AG (`use_moe_quad`): fires 4-hub L1_QUAD straight into router hubs `64 + q*q_rows` right
    //     after Step 0 `mcast_release()`, overlapping 100% with BOTH WIDE_WRITE_V2 AND parallel_tile (ZERO prepack!).
    static_assert(NC_DEC_X_ACT_ADDR + 4u * 8u * 6144u <= NC_DEC_Y_L1_ADDR, "L1_QUAD 8-row quadrant fits X_ACT");
    {
        const uint32_t q_rows = kDecModeB1 ? 1u : ((m_rows + 3u) >> 2);
        const uint32_t q_bytes = q_rows * 6144u;
        const uint32_t hub_rank[4] = {0u, q_rows, q_rows * 2u, q_rows * 3u};
        const uint32_t hub_coord[4] = {c.all_coords[hub_rank[0]], c.all_coords[hub_rank[1]], c.all_coords[hub_rank[2]],
                                       c.all_coords[hub_rank[3]]};
        const bool use_moe_quad = (moe_ag_pack_bytes > 0u) && dec_use_moe_ag_quad(m_rows, c.num_chips, nc);
        const bool early_moe_rt = (quad_in_scratch && use_moe_quad && moe_rt_ld != nullptr && moe_rt_mh != nullptr &&
                                   g_moe_early_ag_active);
        if (early_moe_rt) {
            g_moe_early_ag_active = false;
            g_moe_pre_routed = true;
        }
        const uint32_t moe_rt_ep = early_moe_rt ? (++g_nw_mcast_epoch) : 0u;
        uint32_t rt_ldr[4] = {0u, 0u, 0u, 0u};
        bool rt_is_ldr = false;
        if (early_moe_rt) {
            dec_rect_leaders(rt_ldr, rt_is_ldr);
        }
        const uint32_t rt_nr = early_moe_rt ? c.num_rects : 1u;

        // Step 0: ONE single L1_QUAD ERISC1 AG across 4 quadrant hubs + pre-launch WIDE_WRITE_V2 hidden inside AG!
        const uint32_t hub_ag_base = quad_in_scratch ? NC_DEC_SCRATCH_ADDR : NC_DEC_X_ACT_ADDR;
        const uint32_t n_push = (kDecModeB8 && q_rows >= 3u) ? ((q_rows - 1u) >> 1) : 0u;
        uint32_t my_q = kDecModeB1 ? rank : 0u;
        uint32_t loc_r = kDecModeB1 ? 0u : rank;
        if (kDecModeB8 && rank < m_rows) {
            while (loc_r >= q_rows) {
                loc_r -= q_rows;
                ++my_q;
            }
        }
        uint32_t wseq = 0u;
        auto prelaunch_ww = [&]() __attribute__((noinline, optimize("Os"))) {
            init_ww_coeffs();
            auto *cfg = (NcFusedWwCfg *)(kRowAuxL1 + 64u);
            for (uint32_t s = 0u; s < 3u; ++s) {
                cfg->r_bits[s] = nc_math::f2u(r_f[s]);
                cfg->w_bits[s] = nc_math::f2u(w_f[s]);
                cfg->a_bits[s] = nc_math::f2u(alpha[s]);
            }
            cfg->inv_dim_bits = nc_math::f2u(1.0f / float(NC_DIM));
            cfg->eps_bits = nc_math::f2u(1e-5f);
            cfg->norm_w_l1 = kRowNormWL1;
            for (uint32_t chp = 0u; chp < 4u; ++chp) {
                cfg->ar_ptr[chp] = (loc_r == 0u) ? ((quad_in_scratch || chp != c.chip_rank)
                                                        ? (hub_ag_base + chp * q_bytes)
                                                        : NC_DEC_SCRATCH_ADDR)
                                                 : (NC_DEC_SCRATCH_ADDR + chp * 0x2000u);
            }
            if (loc_r == 0u && n_push > 0u) {
                for (uint32_t ci = 0u; ci < 3u; ++ci) {
                    *(volatile uint32_t *)(kRowAuxL1 + ci * 16u) = ci + 1u;
                }
            }
            FENCE();
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 4u;
            vd.n_rows = 192u;
            vd.count = 0x5A5Au;
            vd.done_val = 0u;
            vd.src0_l1 = 0u;
            vd.src1_l1 = kRowStream0L1;
            vd.src2_l1 = kRowStream1L1;
            vd.src3_l1 = kRowStream2L1;
            vd.out0_l1 = kRowNormOutL1;
            vd.aux_l1 = kRowAuxL1;
            wseq = dec_launch_vec_op(NC_WCMD_WIDE_WRITE_V2);
        };
        if (rank == 0u) {
            uint32_t t0_q = 0u, seq_q = 0u;
            if (early_moe_rt && g_moe_early_ag_seq != 0u) {
                // Drain pre-launched GDP-overlapped MoE L1_QUAD AG (wait-only timer avoids double-counting 28L GDP!)
                erisc_all_gather_lead_wait(g_moe_early_ag_seq, 0u, true);
                g_moe_early_ag_seq = 0u;
            }
            if (quad_in_scratch) {
                seq_q = erisc_all_gather_quad_start(NC_DEC_SCRATCH_ADDR + c.chip_rank * q_bytes, NC_DEC_SCRATCH_ADDR,
                                                    q_bytes, q_bytes, hub_coord, t0_q);
                if (early_moe_rt) {
                    // Release idle rank 64..64+m_rows-1 & Core 96 to run ENTIRE MoE router + rh behind seq_q + WW!
                    *(volatile uint32_t *)kDecNwEpoch = moe_rt_ep;
                    FENCE();
                    noc0_mcast_all(kDecNwEpoch, kDecNwEpoch, 4u, false);
                }
                const uint32_t nw_src = row32_fetch_norm_w_sync(nid, 0u, nc, 0u);
                noc0_mcast_all(kRowNormWL1, nw_src, NC_DIM * 4u, nw_src == kRowPinNormWL1);
            } else {
                const uint32_t nw_src = row32_fetch_norm_w_sync(nid, 0u, nc, 0u);
                for (uint32_t q = 1u; q < 4u; ++q) {
                    auto *fl = (volatile uint32_t *)(kDecFlagArr + q * 16u);
                    while (*fl == 0u) {
                    }
                    *fl = 0u;
                }
                FENCE();
                seq_q = erisc_all_gather_quad_start(NC_DEC_SCRATCH_ADDR, NC_DEC_X_ACT_ADDR, q_bytes, q_bytes, hub_coord,
                                                    t0_q);
                noc0_mcast_all(kRowNormWL1, nw_src, NC_DIM * 4u, nw_src == kRowPinNormWL1);
            }
            prelaunch_ww();
            erisc_all_gather_lead_wait(seq_q, t0_q);
        } else {
            if (!quad_in_scratch && (rank == hub_rank[1] || rank == hub_rank[2] || rank == hub_rank[3])) {
                const uint32_t q = (rank == hub_rank[1]) ? 1u : ((rank == hub_rank[2]) ? 2u : 3u);
                const uint32_t r0 = q * q_rows;
                const uint32_t rc = (r0 < m_rows) ? (((r0 + q_rows) <= m_rows) ? q_rows : (m_rows - r0)) : 0u;
                if (rc > 0u) {
                    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t ri = 0u; ri < rc; ++ri) {
                        const uint32_t id = ri & 3u;
                        if (ri >= 4u) {
                            while (!noc_id_idle(kNoc0, id)) {
                            }
                        }
                        noc0_read_chunked(c.lead_coord, NC_DEC_SCRATCH_ADDR + (r0 + ri) * 6144u,
                                          NC_DEC_SCRATCH_ADDR + ri * 6144u, 6144u, id, vc, rd_t);
                    }
                    dec_wait_noc0(rd_t, (1u << ((rc < 4u) ? rc : 4u)) - 1u);
                    FENCE();
                }
                noc1_write_sync(c.lead_noc1_coord, kDecFlagArr + q * 16u, kDecFlagOne, 4u, vc);
            }
            if (rank < m_rows) {
                prelaunch_ww();
            } else if (early_moe_rt && rank >= 64u && rank < 64u + m_rows) {
                while ((int32_t)(*(const volatile uint32_t *)kDecNwEpoch - moe_rt_ep) < 0) {
                    FENCE();
                }
                FENCE();
                moe_run_router_core(*moe_rt_ld, *moe_rt_mh, m_rows, rt_ldr, rt_nr, true, kMoeQuadAgL1, kDecMoeRtZArr,
                                    kDecMoeRtRhArr, true);
            } else if (early_moe_rt && rank == 96u) {
                while ((int32_t)(*(const volatile uint32_t *)kDecNwEpoch - moe_rt_ep) < 0) {
                    FENCE();
                }
                FENCE();
                moe_run_rh_builder_core(m_rows, rt_ldr, rt_nr, kDecMoeRtRhArr);
            } else if (wring_pref != nullptr && !dec_wring_skip(*wring_pref, rank, nc)) {
                dec_prefetch_wring_slot0(*wring_pref);
            }
        }
        mcast_release();

        // Step 1: Dual-NoC (NOC1 hub push + NOC0 non-hub pull) streaming fanout into pre-launched WIDE_WRITE_V2!
        uint32_t seq_moe = 0u, t0_moe = 0u;
        const uint32_t prepack_b = (kDecModeB8 && !use_moe_quad && m_rows > 8u) ? moe_ag_pack_bytes : 0u;
        const uint32_t moe_src = (kDecModeB1 || m_rows <= 8u) ? kMoeL1ZLat : kMoePrePackL1;
        const uint32_t moe_dst = (kDecModeB1 || m_rows <= 8u) ? kMoeAgDstL1_Lo : kMoeAgDstL1_Hi;
        NcWringAsyncState wring_st{};
        if (rank < m_rows) {
            volatile NcVecOpDesc &vd = dec_vec_desc();
            auto hub_src = [&](uint32_t chp, uint32_t row_i, uint32_t off) -> uint32_t {
                return (quad_in_scratch || chp != c.chip_rank) ? (hub_ag_base + chp * q_bytes + row_i * 6144u + off)
                                                               : (NC_DEC_SCRATCH_ADDR + row_i * 6144u + off);
            };
            if (kDecModeB1 || loc_r == 0u) {
                vd.done_val = 3u;
                FENCE();
                if (use_moe_quad && !early_moe_rt && rank == 0u) {
                    const uint32_t q_bytes_m = q_rows * 896u;
                    const uint32_t mhub_coord[4] = {c.all_coords[64u], c.all_coords[64u + q_rows],
                                                    c.all_coords[64u + q_rows * 2u], c.all_coords[64u + q_rows * 3u]};
                    seq_moe = erisc_all_gather_quad_start(kMoeL1ZLat, kMoeAgDstL1_Hi, q_bytes_m, q_bytes_m, mhub_coord,
                                                          t0_moe);
                }
                if (wring_pref != nullptr) {
                    dec_prefetch_wring_slot0_start(*wring_pref, wring_st);
                }
                if (kDecModeB8 && n_push > 0u) {
                    constexpr uint32_t kDoneOff = offsetof(NcVecOpDesc, done_val);
                    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                    uint32_t fl_mask = 0u;
                    for (uint32_t ci = 0u; ci < 3u; ++ci) {
                        const uint32_t off = ci << 11;
                        for (uint32_t lr = 1u; lr <= n_push && (rank + lr) < m_rows; ++lr) {
                            const uint32_t dst_c = c.all_coords[rank + lr];
                            for (uint32_t chp = 0u; chp < 4u; ++chp) {
                                noc1_write_async(dst_c, NC_DEC_SCRATCH_ADDR + chp * 0x2000u + off,
                                                 hub_src(chp, lr, off), 2048u, chp, vc);
                            }
                            wr_issued += 4u;
                            dec_wait_noc1(wr_issued, 0x0Fu);
                            const uint32_t fid = 4u + (lr - 1u);
                            noc_wait_id(kNoc1, fid);
                            noc1_write_async(dst_c, NC_VEC_OP_ADDR + kDoneOff, kRowAuxL1 + ci * 16u, 4u, fid, vc);
                            ++wr_issued;
                            fl_mask |= (1u << fid);
                        }
                    }
                    if (fl_mask != 0u) {
                        dec_wait_noc1(wr_issued, fl_mask);
                    }
                }
            } else if (loc_r > n_push) {
                const uint32_t my_hub = hub_coord[my_q];
                for (uint32_t ci = 0u; ci < 3u; ++ci) {
                    const uint32_t off = ci << 11;
                    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t chp = (k + rank) & 3u;
                        noc0_read_raw(my_hub, hub_src(chp, loc_r, off), NC_DEC_SCRATCH_ADDR + chp * 0x2000u + off,
                                      2048u, chp, vc);
                        ++rd_t;
                    }
                    dec_wait_noc0(rd_t, 0x0Fu);
                    FENCE();
                    vd.done_val = ci + 1u;
                    FENCE();
                }
            }
            if (kDecModeB8 && prepack_b > 0u) {
                noc1_write_sync(c.lead_noc1_coord, kMoePrePackL1 + rank * 896u, kMoeL1ZLat, 896u, vc);
            }
            if (kDecModeB8 && loc_r != 0u && wring_pref != nullptr) {
                dec_prefetch_wring_slot0_start(*wring_pref, wring_st);
            }
            dec_wait_vec_op(wseq);
            vd.count = 0u;
            if (save_dram_addr != 0u) {
                noc1_write_sync(c.dram_noc1[0], save_dram_addr + rank * 6144u, kRowNormOutL1, 6144u, vc);
            }
        }

        // Step 2: Lock-free owner arrival -> parallel owner->X_ACT tiling (drains async W_RING[0] + MoE AG!)
        if (need_xact && nc >= 96u) {
            dec_owner_ready_for_xact(m_rows, use_moe_quad ? 0u : moe_src, moe_dst,
                                     use_moe_quad ? 0u : moe_ag_pack_bytes, &seq_moe, &t0_moe);
            const uint32_t cp_dst =
                (!use_moe_quad && moe_ag_pack_bytes > 0u) ? (moe_dst + c.chip_rank * moe_ag_pack_bytes) : 0u;
            parallel_tile_from_owners_to_xact(kRowNormOutL1, m_rows, NC_DIM, nullptr, seq_moe, t0_moe,
                                              (moe_ag_pack_bytes > 0u) && !early_moe_rt, cp_dst, moe_src,
                                              use_moe_quad ? 0u : moe_ag_pack_bytes, &wring_st);
        } else {
            dec_prefetch_wring_slot0_wait(wring_st);
            sync_chip();
            if (!use_moe_quad && moe_ag_pack_bytes > 0u && rank == 0u) {
                seq_moe = erisc_all_gather_lead_src_start(moe_src, moe_dst, moe_ag_pack_bytes,
                                                          moe_ag_pack_bytes, t0_moe);
                noc0_write_sync(c.lead_coord, moe_dst + c.chip_rank * moe_ag_pack_bytes, moe_src,
                                moe_ag_pack_bytes);
            }
            if (need_xact) {
                if (rank < m_rows) {
                    if (rank == 0u) {
                        gdp_copy_u32(NC_DEC_SCRATCH_ADDR, kRowNormOutL1, (NC_DIM * 2u) >> 2);
                        FENCE();
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, NC_DEC_SCRATCH_ADDR + rank * 6144u, kRowNormOutL1, 6144u, vc);
                    }
                }
                sync_chip();
                parallel_tile_lead_to_xact(NC_DEC_SCRATCH_ADDR, m_rows, NC_DIM);
                if (rank == 0u && seq_moe != 0u) {
                    erisc_all_gather_lead_wait(seq_moe, t0_moe);
                }
                if (moe_ag_pack_bytes > 0u) {
                    mcast_release();
                }
            } else if (moe_ag_pack_bytes > 0u) {
                if (rank == 0u && seq_moe != 0u) {
                    erisc_all_gather_lead_wait(seq_moe, t0_moe);
                }
                mcast_release();
            }
        }
    }
}

// ============================================================================
// 1a-dim96. 96-Core Dim-Sharded Wide-Residual + Continuous 4-Chunk ERISC1 Ping-Pong (M = 9..32, nc >= 96)
// ============================================================================
static inline uint32_t dim96_m_blk(uint32_t m_rows) {
    return (m_rows + 3u) & ~3u;
}

static inline void dim96_pad_strip1(uint32_t buf_l1, uint32_t m_rows, uint32_t m_blk) {
    auto *w = (uint32_t *)buf_l1;
    for (int32_t m = int32_t(m_rows) - 1; m >= 0; --m) {
        const uint32_t src_o = (m_rows + uint32_t(m)) * 8u;
        const uint32_t dst_o = (m_blk + uint32_t(m)) * 8u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            w[dst_o + k] = w[src_o + k];
        }
    }
    for (uint32_t m = m_rows; m < m_blk; ++m) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            w[m * 8u + k] = 0u;
            w[(m_blk + m) * 8u + k] = 0u;
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void dim96_send_sum_sq(uint32_t rank, uint32_t m_rows, uint32_t vc) {
    const volatile NcDecCfg &c = cfg_ro();
    const auto *aux32 = (const uint32_t *)kDecAuxL1;
    const uint32_t psq_l1 = kDecAuxL1 + 0x900u; // L1 buffer (never stack 0xFFB0xxxx for NoC DMA!)
    auto *psq = (uint32_t *)psq_l1;
    const uint32_t mp = (m_rows + 3u) & ~3u;
    for (uint32_t m = 0u; m < m_rows; ++m) {
        psq[m] = aux32[m * 16u];
    }
    for (uint32_t m = m_rows; m < mp; ++m) {
        psq[m] = 0u;
    }
    FENCE();
    const uint32_t send_b = mp * 4u;
    const uint32_t dst_addr = kDecSumSqL1 + rank * 128u;
    if (rank == 0u) {
        auto *d32 = (uint32_t *)dst_addr;
        for (uint32_t i = 0u; i < mp; ++i) {
            d32[i] = psq[i];
        }
        FENCE();
    } else {
        noc1_write_sync(c.lead_noc1_coord, dst_addr, psq_l1, send_b, vc);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void init_streams_from_embed_dim96(uint32_t m_rows) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t bytes = m_rows * NC_DIM * 2u;
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], c.embed_in_dram_addr, NC_DEC_SCRATCH_ADDR, bytes);
        noc0_mcast_all(NC_DEC_SCRATCH_ADDR, NC_DEC_SCRATCH_ADDR, bytes, false);
    }
    mcast_release();
    if (rank < 96u) {
        const uint32_t m_blk = dim96_m_blk(m_rows);
        const auto *src32 = (const uint32_t *)NC_DEC_SCRATCH_ADDR;
        auto *s0 = (uint32_t *)kDecStream0L1;
        auto *s1 = (uint32_t *)kDecStream1L1;
        auto *s2 = (uint32_t *)kDecStream2L1;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            const uint32_t *row_p = src32 + m * (NC_DIM >> 1) + rank * 16u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t v0 = row_p[k];
                const uint32_t v1 = row_p[8u + k];
                s0[m * 8u + k] = v0;
                s1[m * 8u + k] = v0;
                s2[m * 8u + k] = v0;
                s0[(m_blk + m) * 8u + k] = v1;
                s1[(m_blk + m) * 8u + k] = v1;
                s2[(m_blk + m) * 8u + k] = v1;
            }
        }
        for (uint32_t m = m_rows; m < m_blk; ++m) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                s0[m * 8u + k] = 0u;
                s1[m * 8u + k] = 0u;
                s2[m * 8u + k] = 0u;
                s0[(m_blk + m) * 8u + k] = 0u;
                s1[(m_blk + m) * 8u + k] = 0u;
                s2[(m_blk + m) * 8u + k] = 0u;
            }
        }
        FENCE();
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dump_stream_snap_dim96(uint32_t snap_idx, uint32_t m_snap,
                                                                          uint32_t m_rows) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t vc = rank & 3u;
    const uint32_t m_blk = dim96_m_blk(m_rows);
    const uint32_t ptrs[3] = {kDecStream0L1, kDecStream1L1, kDecStream2L1};
    if (rank < 96u) {
        auto *pack32 = (uint32_t *)NC_DEC2_OUT_RING_ADDR; // L1 buffer (never stack 0xFFB0xxxx for NoC DMA!)
        for (uint32_t s = 0u; s < 3u; ++s) {
            const auto *src32 = (const uint32_t *)ptrs[s];
            for (uint32_t k = 0u; k < 8u; ++k) {
                pack32[s * 16u + k] = src32[m_snap * 8u + k];
                pack32[s * 16u + 8u + k] = src32[(m_blk + m_snap) * 8u + k];
            }
        }
        FENCE();
        if (rank == 0u) {
            for (uint32_t s = 0u; s < 3u; ++s) {
                auto *d32 = (uint32_t *)(NC_DEC_Y_L1_ADDR + s * NC_DIM * 2u);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    d32[k] = pack32[s * 16u + k];
                }
            }
        } else {
            for (uint32_t s = 0u; s < 3u; ++s) {
                noc1_write_sync(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + s * NC_DIM * 2u + rank * 64u,
                                NC_DEC2_OUT_RING_ADDR + s * 64u, 64u, vc);
            }
        }
    }
    sync_chip();
    if (rank == 0u) {
        auto *buf = (float *)NC_DEC_SCRATCH_ADDR;
        const uint32_t base = c.snap_dram_addr + snap_idx * (NC_STREAMS * NC_DIM * 4u);
        for (uint32_t s = 0u; s < NC_STREAMS; ++s) {
            const auto *src = (const uint16_t *)(NC_DEC_Y_L1_ADDR + s * NC_DIM * 2u);
            for (uint32_t i = 0u; i < NC_DIM; ++i) {
                buf[i] = nc_math::bf16_to_f32(src[i]);
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], base + s * NC_DIM * 4u, (uint32_t)(uintptr_t)buf, NC_DIM * 4u, 0u);
        }
    }
    sync_chip();
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_finish_norm_and_xact_dim96(uint32_t norm_key, uint32_t m_rows,
                                                                                  uint32_t save_dram_addr,
                                                                                  bool need_xact,
                                                                                  bool wait_moe_ag = false,
                                                                                  uint32_t seq_moe = 0u,
                                                                                  uint32_t t0_moe = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t vc = rank & 3u;
    const uint32_t m_blk = dim96_m_blk(m_rows);
    const uint32_t nr = 2u * m_blk;

    if (rank == 0u) {
        volatile NcVecOpDesc &vd = dec_vec_desc();
        vd.mode = 4u;
        vd.count = m_rows;
        vd.src0_l1 = kDecSumSqL1;
        vd.out0_l1 = kDecInvRmsL1;
        vd.aux_l1 = kDecInvRmsL1 + 0x100u;
        vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
        vd.p1_bits = nc_math::f2u(1e-5f);
        dec_run_vec_op(NC_WCMD_SFPU_WIDE_READ);
        noc0_mcast_all(kDecInvRmsL1, kDecInvRmsL1, 128u, false);
    }
    mcast_release();

    const uint32_t rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);
    constexpr uint32_t kGrpB = 192u * 256u;
    const bool write_xact = need_xact || (save_dram_addr != 0u);
    if (rank < 96u) {
        const uint32_t nw_l1 = kDecPinNormL1 + uint32_t(g_dec_norm_idx[norm_key]) * 128u;
        volatile NcVecOpDesc &vd = dec_vec_desc();
        vd.mode = 5u;
        vd.n_rows = nr;
        vd.count = m_rows;
        vd.stride0 = m_blk;
        vd.src0_l1 = kDecMixL1;
        vd.src1_l1 = nw_l1;
        vd.aux_l1 = kDecInvRmsL1;
        vd.out0_l1 = kDecMixL1;
        dec_run_vec_op(NC_WCMD_SFPU_WIDE_READ);

        if (write_xact) {
            if (m_rows == 1u) {
                const auto *s32 = (const uint32_t *)kDecMixL1;
                if (rank == 0u) {
                    auto *d32 = (uint32_t *)NC_DEC_X_ACT_ADDR;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        d32[k] = s32[k];
                        d32[8u + k] = s32[m_blk * 8u + k];
                    }
                    FENCE();
                } else {
                    auto *p32 = (uint32_t *)NC_DEC2_OUT_RING_ADDR;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        p32[k] = s32[k];
                        p32[8u + k] = s32[m_blk * 8u + k];
                    }
                    FENCE();
                    noc1_write_sync(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR + rank * 64u, NC_DEC2_OUT_RING_ADDR, 64u, vc);
                }
            } else if (m_rows == 8u) {
                // kDecMixL1 is ALREADY [8x16 strip0 (256B), 8x16 strip1 (256B)] = exact 512 B X_ACT tile!
                if (rank == 0u) {
                    const auto *s32 = (const uint32_t *)kDecMixL1;
                    auto *d32 = (uint32_t *)NC_DEC_X_ACT_ADDR;
                    for (uint32_t k = 0u; k < 128u; ++k) {
                        d32[k] = s32[k];
                    }
                    FENCE();
                } else {
                    noc1_write_sync(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR + rank * 512u, kDecMixL1, 512u, vc);
                }
            } else {
                const auto *s32 = (const uint32_t *)kDecMixL1;
                const uint32_t s1_w = m_blk * 8u;
                auto *pack32 = (uint32_t *)NC_DEC2_OUT_RING_ADDR; // <= 4 * 512 = 2 KiB
                for (uint32_t g = 0u; g < rg; ++g) {
                    uint32_t *dg0 = pack32 + g * 128u;
                    uint32_t *dg1 = dg0 + 64u;
                    const uint32_t r_base = g * 8u;
                    const uint32_t n_valid = (m_rows > r_base) ? ((m_rows - r_base > 8u) ? 8u : (m_rows - r_base)) : 0u;
                    const uint32_t vw = n_valid * 8u;
                    for (uint32_t k = 0u; k < vw; ++k) {
                        dg0[k] = s32[r_base * 8u + k];
                        dg1[k] = s32[s1_w + r_base * 8u + k];
                    }
                    for (uint32_t k = vw; k < 64u; ++k) {
                        dg0[k] = 0u;
                        dg1[k] = 0u;
                    }
                }
                FENCE();
                if (rank == 0u) {
                    for (uint32_t g = 0u; g < rg; ++g) {
                        const uint32_t *sg = pack32 + g * 128u;
                        auto *dg = (uint32_t *)(NC_DEC_X_ACT_ADDR + g * kGrpB);
                        for (uint32_t k = 0u; k < 128u; ++k) {
                            dg[k] = sg[k];
                        }
                    }
                    FENCE();
                } else if (rg == 1u) {
                    noc1_write_sync(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR + rank * 512u, NC_DEC2_OUT_RING_ADDR, 512u,
                                    vc);
                } else {
                    const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + rg;
                    for (uint32_t g = 0u; g < rg; ++g) {
                        noc1_write_async(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR + g * kGrpB + rank * 512u,
                                         NC_DEC2_OUT_RING_ADDR + g * 512u, 512u, g & 3u, vc);
                    }
                    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t) < 0) {
                    }
                    for (uint32_t g = 0u; g < rg; ++g) {
                        while (!noc_id_idle(kNoc1, g & 3u)) {
                        }
                    }
                }
            }
        }
    }

    if (write_xact) {
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, (m_rows == 1u) ? (NC_DIM * 2u) : (rg * kGrpB), false);
            if (wait_moe_ag && seq_moe != 0u) {
                erisc_all_gather_lead_wait(seq_moe, t0_moe);
            }
        }
        mcast_release();
    } else if (wait_moe_ag) {
        if (rank == 0u && seq_moe != 0u) {
            erisc_all_gather_lead_wait(seq_moe, t0_moe);
        }
        mcast_release();
    }

    if (save_dram_addr != 0u) {
        if (m_rows == 1u) {
            if (rank == 0u) {
                noc1_write_sync(c.dram_noc1[0], save_dram_addr, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, 0u);
            }
        } else if (rank < m_rows) {
            const uint32_t g = rank >> 3;
            const uint32_t lr = rank & 7u;
            const uint32_t g_base = NC_DEC_X_ACT_ADDR + g * kGrpB + lr * 32u;
            auto *d32 = (uint32_t *)NC_DEC_Y_L1_ADDR;
            for (uint32_t kt = 0u; kt < 192u; ++kt) {
                const auto *s32 = (const uint32_t *)(g_base + kt * 256u);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    d32[kt * 8u + k] = s32[k];
                }
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], save_dram_addr + rank * NC_DIM * 2u, NC_DEC_Y_L1_ADDR, NC_DIM * 2u, vc);
        }
        sync_chip();
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dim96_launch_wide_read_sum_sq(const float read_logit[3], uint32_t m_rows, uint32_t rank,
                                                 uint32_t vc) {
    const uint32_t m_blk = dim96_m_blk(m_rows);
    const uint32_t nr = 2u * m_blk;
    float alpha[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(read_logit[s])));
    }
    volatile NcVecOpDesc &vd = dec_vec_desc();
    vd.mode = 3u;
    vd.n_rows = nr;
    vd.count = m_rows;
    vd.stride0 = m_blk;
    vd.src0_l1 = kDecStream0L1;
    vd.src1_l1 = kDecStream1L1;
    vd.src2_l1 = kDecStream2L1;
    vd.out0_l1 = kDecMixL1;
    vd.aux_l1 = kDecAuxL1;
    vd.p0_bits = nc_math::f2u(alpha[0]);
    vd.p1_bits = nc_math::f2u(alpha[1]);
    vd.p2_bits = nc_math::f2u(alpha[2]);
    dec_run_vec_op(NC_WCMD_SFPU_WIDE_READ);
    dim96_send_sum_sq(rank, m_rows, vc);
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_wide_read_norm_dim96(const float read_logit[3],
                                                                            uint32_t norm_key, uint32_t m_rows,
                                                                            uint32_t save_dram_addr, bool need_xact) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t vc = rank & 3u;
    if (rank < 96u) {
        dim96_launch_wide_read_sum_sq(read_logit, m_rows, rank, vc);
    }
    sync_chip();
    dec_finish_norm_and_xact_dim96(norm_key, m_rows, save_dram_addr, need_xact);
}

[[gnu::noinline, gnu::optimize("Os")]] static void
dec_ar_wide_write_read_norm_dim96(const float write_logit[3], const float ret_logit[3], const float next_read_logit[3],
                                  uint32_t next_norm_key, uint32_t m_rows, bool ag_already_in_y_l1,
                                  uint32_t save_dram_addr, bool need_xact, uint32_t moe_ag_pack_bytes = 0u,
                                  const NcWringPrefDesc *wring_pref = nullptr) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t vc = rank & 3u;
    const uint32_t m_blk = dim96_m_blk(m_rows);
    const uint32_t nr = 2u * m_blk;
    const uint32_t col_b = m_rows * 64u; // [2 strips, m_rows, 16] BF16 bytes per core

    float w_f[3], r_f[3], alpha[3];
    for (uint32_t s = 0u; s < 3u; ++s) {
        w_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(2.0f * nc_math::fast_sigmoid(write_logit[s])));
        r_f[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(1.0f - 0.1f * nc_math::fast_sigmoid(-ret_logit[s])));
        alpha[s] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(nc_math::fast_sigmoid(next_read_logit[s])));
    }

    auto launch_ww_wr = [&](uint32_t mode, uint32_t src0_l1, const uint32_t ar_p[4]) {
        auto *cfg = (NcFusedWwCfg *)(kDecAuxL1 + 0x800u);
        for (uint32_t s = 0u; s < 3u; ++s) {
            cfg->r_bits[s] = nc_math::f2u(r_f[s]);
            cfg->w_bits[s] = nc_math::f2u(w_f[s]);
            cfg->a_bits[s] = nc_math::f2u(alpha[s]);
        }
        for (uint32_t w = 0u; w < 4u; ++w) {
            cfg->ar_ptr[w] = ar_p[w];
        }
        FENCE();
        volatile NcVecOpDesc &vd = dec_vec_desc();
        vd.mode = mode;
        vd.n_rows = nr;
        vd.count = m_rows;
        vd.stride0 = m_blk;
        vd.src0_l1 = src0_l1;
        vd.src1_l1 = kDecStream0L1;
        vd.src2_l1 = kDecStream1L1;
        vd.src3_l1 = kDecStream2L1;
        vd.out0_l1 = kDecMixL1;
        vd.aux_l1 = kDecAuxL1;
        dec_run_vec_op(NC_WCMD_SFPU_WIDE_WRITE);
        dim96_send_sum_sq(rank, m_rows, vc);
    };

    if (ag_already_in_y_l1) {
        // 4-chip m_rows <= 8: Core 0 Y_L1 ALREADY holds 4-chip AG (stride bytes_pad = m_rows * 6144)!
        // Overlap deferred MoE ERISC1 AG (kMoeL1ZLat -> kMoeAgDstL1_Lo) 100% with WW+WR+Norm!
        const uint32_t bytes_pad = m_rows * NC_DIM * 2u;
        uint32_t seq_moe = 0u, t0_moe = 0u;
        if (rank == 0u && moe_ag_pack_bytes > 0u) {
            seq_moe = erisc_all_gather_lead_src_start(kMoeL1ZLat, kMoeAgDstL1_Lo, moe_ag_pack_bytes, moe_ag_pack_bytes,
                                                      t0_moe);
            gdp_copy_u32(kMoeAgDstL1_Lo + c.chip_rank * moe_ag_pack_bytes, kMoeL1ZLat, moe_ag_pack_bytes >> 2);
            FENCE();
        }
        if (rank < 96u) {
            uint32_t ar_p[4];
            if (rank == 0u && m_blk == m_rows) {
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    ar_p[chp] = NC_DEC_Y_L1_ADDR + chp * bytes_pad;
                }
            } else {
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    ar_p[chp] = NC_DEC_SCRATCH_ADDR + chp * 0x1000u;
                    const uint32_t src_a = NC_DEC_Y_L1_ADDR + chp * bytes_pad + rank * col_b;
                    if (rank == 0u) {
                        const auto *s32 = (const uint32_t *)src_a;
                        auto *d32 = (uint32_t *)ar_p[chp];
                        for (uint32_t k = 0u; k < (col_b >> 2); ++k) {
                            d32[k] = s32[k];
                        }
                    } else {
                        noc0_read_raw(c.lead_coord, src_a, ar_p[chp], col_b, chp, vc);
                        ++rd_t;
                    }
                }
                if (rank != 0u) {
                    dec_wait_noc0(rd_t, 0x0Fu);
                }
                FENCE();
                if (m_blk > m_rows) {
                    for (uint32_t chp = 0u; chp < 4u; ++chp) {
                        dim96_pad_strip1(ar_p[chp], m_rows, m_blk);
                    }
                }
            }
            launch_ww_wr(2u, 0u, ar_p);
        } else if (wring_pref != nullptr) {
            dec_prefetch_wring_slot0(*wring_pref);
        }
        sync_chip();
        dec_finish_norm_and_xact_dim96(next_norm_key, m_rows, save_dram_addr, need_xact, moe_ag_pack_bytes > 0u,
                                       seq_moe, t0_moe);
        return;
    }

    if (c.num_chips <= 1u) {
        const uint32_t ar_zero[4] = {0u, 0u, 0u, 0u};
        if (moe_ag_pack_bytes > 0u) {
            if (m_rows <= 8u) {
                if (rank == 0u) {
                    gdp_copy_u32(kMoeAgDstL1_Lo, kMoeL1ZLat, moe_ag_pack_bytes >> 2);
                    FENCE();
                }
            } else if (rank < m_rows) {
                if (rank == 0u) {
                    gdp_copy_u32(kMoeAgDstL1_Hi, kMoeL1ZLat, 896u >> 2);
                    FENCE();
                } else {
                    noc1_write_sync(c.lead_noc1_coord, kMoeAgDstL1_Hi + rank * 896u, kMoeL1ZLat, 896u, vc);
                }
            }
        }
        if (rank < 96u) {
            uint32_t src0 = NC_DEC_SCRATCH_ADDR;
            if (rank != 0u) {
                noc0_read_sync(c.lead_coord, NC_DEC_SCRATCH_ADDR + rank * col_b, src0, col_b);
            } else if (m_blk > m_rows) {
                src0 = NC_DEC_Y_L1_ADDR;
                const auto *s32 = (const uint32_t *)NC_DEC_SCRATCH_ADDR;
                auto *d32 = (uint32_t *)src0;
                for (uint32_t k = 0u; k < (col_b >> 2); ++k) {
                    d32[k] = s32[k];
                }
                FENCE();
            }
            if (m_blk > m_rows) {
                dim96_pad_strip1(src0, m_rows, m_blk);
            }
            launch_ww_wr(1u, src0, ar_zero);
        }
        sync_chip();
        dec_finish_norm_and_xact_dim96(next_norm_key, m_rows, save_dram_addr, need_xact);
        return;
    }

    (void)ag_already_in_y_l1; // Always false for M = 9..32 (defer_ar == true).
    // Ultra-fast 1-chunk (M<=16, 96 KiB) / 2-chunk (M=17..32, 2x96 KiB) ERISC1 AllGather into dead Core 0
    // X_ACT + Y_L1 (0x040000..0x0A0000 = 384 KiB): halves ERISC1 launches vs 2/4-chunk and overlaps Chunk 1 AG
    // 100% with Chunk 0 SFPU WIDE_WRITE + split W_RING prefetch (zero stall on Chunk 0/1)!
    static_assert(NC_DEC_X_ACT_ADDR + 4u * 98304u <= NC_DEC_W_RING_ADDR, "dim96 96KiB AG fits X_ACT+Y_L1");
    static_assert(kDecFlagArr + 48u * 16u <= kDecNwEpoch, "dim96 chunk flags overlap kDecNwEpoch");

    auto pull_4chips_and_pad = [&](uint32_t ag_base, uint32_t ag_stride, uint32_t loc_c, uint32_t pull_base,
                                   uint32_t ar_p[4]) {
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            const uint32_t chp = (ci + rank) & 3u;
            ar_p[chp] = pull_base + chp * 0x1000u;
            const uint32_t src_a = (chp == c.chip_rank) ? (NC_DEC_SCRATCH_ADDR + rank * col_b)
                                                        : (ag_base + chp * ag_stride + loc_c * col_b);
            if (rank == 0u) {
                const auto *s32 = (const uint32_t *)src_a;
                auto *d32 = (uint32_t *)ar_p[chp];
                for (uint32_t k = 0u; k < (col_b >> 2); ++k) {
                    d32[k] = s32[k];
                }
            } else {
                noc0_read_raw(c.lead_coord, src_a, ar_p[chp], col_b, chp, vc);
                ++rd_t;
            }
        }
        if (rank != 0u) {
            dec_wait_noc0(rd_t, 0x0Fu);
        }
        FENCE();
        if (m_blk > m_rows) {
            for (uint32_t chp = 0u; chp < 4u; ++chp) {
                dim96_pad_strip1(ar_p[chp], m_rows, m_blk);
            }
        }
    };

    if (m_rows <= 16u) {
        // 1-CHUNK FAST PATH (M = 9..16): 1 single ERISC1 AG (<= 96 KiB/chip) -> ALL 96 cores pull + SFPU in 1 wave!
        const uint32_t total_b = 96u * col_b; // <= 98,304 B = 96 KiB (multiple of 256 B)
        if (rank == 0u) {
            erisc_all_gather_lead_src(NC_DEC_SCRATCH_ADDR, NC_DEC_X_ACT_ADDR, total_b, total_b);
            if (moe_ag_pack_bytes > 0u) {
                gdp_copy_u32(kMoePrePackL1, kMoeL1ZLat, 896u >> 2);
                dec_zero_u32(kMoePrePackL1 + m_rows * 896u, (moe_ag_pack_bytes - m_rows * 896u) >> 2);
                FENCE();
            }
        } else {
            if (moe_ag_pack_bytes > 0u && rank < m_rows) {
                noc1_write_sync(c.lead_noc1_coord, kMoePrePackL1 + rank * 896u, kMoeL1ZLat, 896u, vc);
            }
            if (wring_pref != nullptr && (rank >= 96u || wring_pref->n_strips <= 96u || wring_pref->n_strips == 0xFFFFFFFFu)) {
                dec_prefetch_wring_slot0(*wring_pref);
            }
        }
        mcast_release();

        if (rank < 96u) {
            uint32_t ar_p[4];
            if (rank == 0u && m_blk == m_rows) {
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    ar_p[chp] = (chp == c.chip_rank) ? NC_DEC_SCRATCH_ADDR : (NC_DEC_X_ACT_ADDR + chp * total_b);
                }
            } else {
                const uint32_t pull_base = (rank == 0u) ? NC_DEC_OUT_RING_ADDR : NC_DEC_SCRATCH_ADDR;
                pull_4chips_and_pad(NC_DEC_X_ACT_ADDR, total_b, rank, pull_base, ar_p);
            }
            launch_ww_wr(2u, 0u, ar_p);
        }
        sync_chip();

        uint32_t seq_moe = 0u, t0_moe = 0u;
        if (moe_ag_pack_bytes > 0u && rank == 0u) {
            seq_moe = erisc_all_gather_lead_src_start(kMoePrePackL1, kMoeAgDstL1_Hi, moe_ag_pack_bytes,
                                                      moe_ag_pack_bytes, t0_moe);
            gdp_copy_u32(kMoeAgDstL1_Hi + c.chip_rank * moe_ag_pack_bytes, kMoePrePackL1, moe_ag_pack_bytes >> 2);
            FENCE();
        }
        dec_finish_norm_and_xact_dim96(next_norm_key, m_rows, save_dram_addr, need_xact, moe_ag_pack_bytes > 0u,
                                       seq_moe, t0_moe);
        return;
    }

    // 2-CHUNK FAST PATH (M = 17..32): 2 x 48-core chunks (<= 96 KiB/chip) into Core 0 X_ACT + Y_L1!
    // Chunk 1 ERISC1 AG overlaps 100% with Chunk 0 SFPU WIDE_WRITE (0.0 us exposed Chunk 0 SFPU)!
    const uint32_t c_per = 48u;
    const uint32_t chunk_b = c_per * col_b; // <= 98,304 B = 96 KiB (multiple of 256 B)

    // Step 0: Chunk 0 ERISC1 AG (cores 0..47) + MoE pre-pack (cores 0..m_rows-1) + Chunk-1/idle W_RING prefetch!
    if (rank == 0u) {
        erisc_all_gather_lead_src(NC_DEC_SCRATCH_ADDR, NC_DEC_X_ACT_ADDR, chunk_b, chunk_b);
        if (moe_ag_pack_bytes > 0u) {
            gdp_copy_u32(kMoePrePackL1, kMoeL1ZLat, 896u >> 2);
            auto *zp = (uint32_t *)kMoePrePackL1;
            for (uint32_t i = ((m_rows * 896u) >> 2); i < (moe_ag_pack_bytes >> 2); ++i) {
                zp[i] = 0u;
            }
            FENCE();
        }
    } else {
        if (moe_ag_pack_bytes > 0u && rank < m_rows) {
            noc1_write_sync(c.lead_noc1_coord, kMoePrePackL1 + rank * 896u, kMoeL1ZLat, 896u, vc);
        }
        if (rank >= c_per && wring_pref != nullptr) {
            dec_prefetch_wring_slot0(*wring_pref);
        }
    }
    mcast_release();

    // Step 1: Chunk 0 pull -> pull-flag -> Chunk 1 AG overlapped with Chunk 0 SFPU + Chunk-0 W_RING prefetch!
    if (rank == 0u) {
        uint32_t ar_p[4];
        pull_4chips_and_pad(NC_DEC_X_ACT_ADDR, chunk_b, 0u, NC_DEC_OUT_RING_ADDR, ar_p);
        for (uint32_t i = 1u; i < c_per; ++i) {
            auto *fl = (volatile uint32_t *)(kDecFlagArr + i * 16u);
            while (*fl == 0u) {
            }
            *fl = 0u;
        }
        FENCE();
        uint32_t t0_1 = 0u;
        const uint32_t seq1 =
            erisc_all_gather_lead_src_start(NC_DEC_SCRATCH_ADDR + chunk_b, NC_DEC_X_ACT_ADDR, chunk_b, chunk_b, t0_1);
        launch_ww_wr(2u, 0u, ar_p);
        erisc_all_gather_lead_wait(seq1, t0_1);
    } else if (rank < c_per) {
        uint32_t ar_p[4];
        pull_4chips_and_pad(NC_DEC_X_ACT_ADDR, chunk_b, rank, NC_DEC_SCRATCH_ADDR, ar_p);
        noc1_write_sync(c.lead_noc1_coord, kDecFlagArr + rank * 16u, kDecFlagOne, 4u, vc);
        launch_ww_wr(2u, 0u, ar_p);
        if (wring_pref != nullptr) {
            dec_prefetch_wring_slot0(*wring_pref);
        }
    }
    mcast_release();

    // Step 2: Chunk 1 workers (cores 48..95) pull + SFPU WIDE_WRITE!
    if (rank >= c_per && rank < 96u) {
        uint32_t ar_p[4];
        pull_4chips_and_pad(NC_DEC_X_ACT_ADDR, chunk_b, rank - c_per, NC_DEC_SCRATCH_ADDR, ar_p);
        launch_ww_wr(2u, 0u, ar_p);
    }
    sync_chip();

    // Step 3: Deferred MoE ERISC1 AG overlapped 100% with dec_finish_norm_and_xact_dim96!
    uint32_t seq_moe = 0u, t0_moe = 0u;
    if (moe_ag_pack_bytes > 0u && rank == 0u) {
        seq_moe = erisc_all_gather_lead_src_start(kMoePrePackL1, kMoeAgDstL1_Hi, moe_ag_pack_bytes, moe_ag_pack_bytes,
                                                  t0_moe);
        gdp_copy_u32(kMoeAgDstL1_Hi + c.chip_rank * moe_ag_pack_bytes, kMoePrePackL1, moe_ag_pack_bytes >> 2);
        FENCE();
    }
    dec_finish_norm_and_xact_dim96(next_norm_key, m_rows, save_dram_addr, need_xact, moe_ag_pack_bytes > 0u, seq_moe,
                                   t0_moe);
}

static inline bool sel_map_all_distinct(const uint8_t *sel_map, uint32_t m) {
    if (sel_map == nullptr) {
        return true;
    }
    for (uint32_t i = 0u; i < m; ++i) {
        for (uint32_t j = i + 1u; j < m; ++j) {
            if (sel_map[i] == sel_map[j]) {
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// 1b. Fast Single-Stream MTP Residual + RMSNorm Primitives (1 core per row!)
//     Core `m` (rank == m < m_rows) owns full row R[m, 0..3071] (6,144 B) at
//     NC_DEC_STREAMS_ADDR (untouched by DSA, MoE, and LM head!).
//     All 5 MTP RMSNorm weights are pre-fetched ONCE into persistent L1 windows
//     (ZERO per-norm DRAM reads / mcasts / barriers across speculative rounds!).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static bool mtp_eh_proj_fast(uint32_t norm_l1, uint32_t m_rows,
                                                                    uint32_t wfmt_dense,
                                               uint32_t sc_norm_l1 = 0u, uint32_t sc_m_out = 0u,
                                               const uint8_t *sc_sel_map = nullptr) {
    NC_DEC_ASSUME_M(m_rows);
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t half_off_rows = (c.chip_rank & 1u) ? 96u : 0u; // 1536 cols = 96 Dst rows
    const bool use_way_b = (m_rows >= 2u && m_rows <= 32u && nc >= 96u);
    const bool fuse_sc =
        (sc_norm_l1 != 0u && sc_m_out >= 2u && sc_m_out <= 32u && nc >= 96u && sel_map_all_distinct(sc_sel_map, sc_m_out));
    constexpr uint32_t kScOutL1 = NC_DEC_SCRATCH_ADDR + 0x32000u;
    auto need_sc_norm = [&]() -> bool {
        if (!fuse_sc) {
            return false;
        }
        if (sc_sel_map == nullptr) {
            return (rank < sc_m_out);
        }
        for (uint32_t i = 0u; i < sc_m_out; ++i) {
            if (uint32_t(sc_sel_map[i]) == rank) {
                return true;
            }
        }
        return false;
    };
    auto maybe_run_sc_norm = [&]() {
        if (need_sc_norm()) {
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 2u;
            vd.n_rows = 192u;
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = sc_norm_l1;
            vd.out0_l1 = kScOutL1;
            vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x34000u;
            vd.stride0 = 0u;
            vd.stride1 = 192u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
        }
    };
    auto run_ar_and_maybe_sc_norm = [&](uint32_t ar_base, uint32_t ar_step) {
        volatile NcVecOpDesc &vd = dec_vec_desc();
        if (need_sc_norm()) {
            // Fused 1-launch 4-chip BF16 AR Sum -> NC_DEC_STREAMS_ADDR + RMSNorm -> kScOutL1!
            vd.mode = 6u;
            vd.n_rows = 192u;
            vd.src1_l1 = sc_norm_l1;
            vd.src2_l1 = ar_base;
            vd.src3_l1 = ar_step;
            vd.out0_l1 = kScOutL1;
            vd.out1_l1 = NC_DEC_STREAMS_ADDR;
            vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x34000u;
            vd.stride0 = 0u;
            vd.stride1 = 192u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
        } else {
            vd.mode = 0u;
            vd.n_rows = 192u;
            vd.src0_l1 = ar_base + 0u * ar_step;
            vd.src1_l1 = ar_base + 1u * ar_step;
            vd.src2_l1 = ar_base + 2u * ar_step;
            vd.src3_l1 = ar_base + 3u * ar_step;
            vd.out0_l1 = NC_DEC_STREAMS_ADDR;
            dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
        }
    };

    if (m_rows == 1u) {
        if (rank == 0u) {
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 2u;
            vd.n_rows = 192u;
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = norm_l1;
            vd.out0_l1 = NC_DEC_X_ACT_ADDR;
            vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x4000u;
            vd.stride0 = half_off_rows;
            vd.stride1 = 96u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, 3072u);
        }
        mcast_release();
    } else if (use_way_b) {
        // Way B: owners keep 1536-col normalized half locally -> 96-core direct pull tiling (ZERO Lead Y_L1 bounce!)
        constexpr uint32_t kEhOutL1 = NC_DEC_SCRATCH_ADDR + 0x32000u;
        if (rank < m_rows) {
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 2u;
            vd.n_rows = 192u;
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = norm_l1;
            vd.out0_l1 = kEhOutL1;
            vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x34000u;
            vd.stride0 = half_off_rows;
            vd.stride1 = 96u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
        }
        sync_chip();
        parallel_tile_from_owners_to_xact(kEhOutL1, m_rows, 1536u);
    } else {
        // Parallel m_rows-core 3-TRISC BF16 RMSNorm + 1536-col half slice -> Lead Core Y_L1 (zero-copy on Core 0!)
        if (rank < m_rows) {
            const uint32_t out_l1 = (rank == 0u) ? NC_DEC_Y_L1_ADDR : NC_DEC_SCRATCH_ADDR;
            const uint32_t aux_l1 = NC_DEC_SCRATCH_ADDR + 0x4000u;
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 2u;
            vd.n_rows = 192u; // 3072 elems
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = norm_l1;
            vd.out0_l1 = out_l1;
            vd.aux_l1 = aux_l1;
            vd.stride0 = half_off_rows;
            vd.stride1 = 96u; // 1536 cols
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            if (rank != 0u) {
                noc1_write_sync(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + rank * 3072u, out_l1, 3072u, vc);
            }
        }
        sync_chip();
        parallel_tile_lead_to_xact(NC_DEC_Y_L1_ADDR, m_rows, 1536u);
        // When parallel_tile_lead_to_xact used 5-RISC local tile (2..5 or nc < 32), ensure Lead Core finished
        // reading Y_L1 before m_rows <= 8 writes mvmul output directly into Lead Y_L1!
        if (m_rows <= 8u && (m_rows < 6u || nc < 32u)) {
            sync_chip();
        }
    }

    if (kDecModeB1 || m_rows <= 8u) {
        // Direct-to-Y_L1 + fused ERISC AG -> parallel SFPU_AR_SUM directly into each owner's NC_DEC_STREAMS_ADDR!
        // (ZERO 48 KiB copy on Lead Core, ZERO AR writeback to SCRATCH, ZERO SCRATCH->STREAMS readback!)
        const uint32_t bytes_pad = m_rows * NC_DIM * 2u; // exact multiple of 6,144 B (256B-aligned)
        run_mvmul_strips(c.mtp_linear_addr, 192u, 1536u >> 4, wfmt_dense, m_rows, 0u, OutSink::LeadL1Bf16,
                         NC_DEC_Y_L1_ADDR + c.chip_rank * bytes_pad, NC_DIM);
        sync_chip();
        if (c.num_chips > 1u) {
            if (rank == 0u) {
                erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, bytes_pad, bytes_pad);
            }
            if (m_rows == 1u) {
                if (rank == 0u) {
                    volatile NcVecOpDesc &vd = dec_vec_desc();
                    vd.mode = 0u;
                    vd.n_rows = 192u;
                    vd.src0_l1 = NC_DEC_Y_L1_ADDR + 0u * bytes_pad;
                    vd.src1_l1 = NC_DEC_Y_L1_ADDR + 1u * bytes_pad;
                    vd.src2_l1 = NC_DEC_Y_L1_ADDR + 2u * bytes_pad;
                    vd.src3_l1 = NC_DEC_Y_L1_ADDR + 3u * bytes_pad;
                    vd.out0_l1 = NC_DEC_STREAMS_ADDR;
                    dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
                }
                return false;
            }
            mcast_release();
            if (rank < m_rows) {
                if (rank == 0u) {
                    run_ar_and_maybe_sc_norm(NC_DEC_Y_L1_ADDR, bytes_pad);
                } else {
                    const uint32_t loc_in = NC_DEC_SCRATCH_ADDR; // 4 x 8 KiB = 32 KiB
                    const uint32_t row_off = rank * NC_DIM * 2u;
                    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        const uint32_t chp = (ci + rank) & 3u;
                        noc0_read_chunked(c.lead_coord, NC_DEC_Y_L1_ADDR + chp * bytes_pad + row_off,
                                          loc_in + chp * 0x2000u, NC_DIM * 2u, chp, vc, rd_t);
                    }
                    dec_wait_noc0(rd_t, 0x0Fu);
                    FENCE();
                    run_ar_and_maybe_sc_norm(loc_in, 0x2000u);
                }
            }
            sync_chip();
        } else {
            if (rank == 0u) {
                noc0_write_sync(g_my_noc0, NC_DEC_STREAMS_ADDR, NC_DEC_Y_L1_ADDR, NC_DIM * 2u);
                FENCE();
                maybe_run_sc_norm();
            } else if (rank < m_rows) {
                noc0_read_sync(c.lead_coord, NC_DEC_Y_L1_ADDR + rank * NC_DIM * 2u, NC_DEC_STREAMS_ADDR, NC_DIM * 2u);
                maybe_run_sc_norm();
            }
            if (m_rows > 1u) {
                sync_chip();
            }
        }
        if (fuse_sc) {
            parallel_tile_from_owners_to_xact(kScOutL1, sc_m_out, NC_DIM, sc_sel_map);
            return true;
        }
        return false;
    }

    // m_rows > 8 (step0 catchup!): NC_DEC_X_ACT_ADDR..NC_DEC_SCRATCH_ADDR (0x040000..0x0E4000 = 656 KiB) is dead
    // after mtp_linear finishes -> ZERO-COPY ERISC1 AllGather directly from NC_DEC_SCRATCH_ADDR into NC_DEC_X_ACT_ADDR
    // (1 AG per 27 rows, 4 * 27 * 6,144 = 663,552 B <= 671,744 B, ZERO 100..166 KiB pre-AG Lead-Core copy!),
    // then ALL m_rows cores in parallel run SFPU_AR_SUM DIRECTLY into NC_DEC_STREAMS_ADDR!
    run_mvmul_strips(c.mtp_linear_addr, 192u, 1536u >> 4, wfmt_dense, m_rows, 0u, OutSink::LeadL1Bf16,
                     NC_DEC_SCRATCH_ADDR, NC_DIM);
    sync_chip();

    if (c.num_chips > 1u) {
        constexpr uint32_t kMaxAgRows = 27u;
        for (uint32_t r0 = 0u; r0 < m_rows; r0 += kMaxAgRows) {
            const uint32_t nr = ((m_rows - r0) > kMaxAgRows) ? kMaxAgRows : (m_rows - r0);
            const uint32_t bytes_pad = nr * NC_DIM * 2u; // exact multiple of 6,144 B (256B-aligned)
            const uint32_t my_src_base = NC_DEC_SCRATCH_ADDR + r0 * NC_DIM * 2u;
            if (rank == 0u) {
                erisc_all_gather_lead_src(my_src_base, NC_DEC_X_ACT_ADDR, bytes_pad, bytes_pad);
            }
            mcast_release();
            if (rank >= r0 && rank < r0 + nr) {
                const uint32_t lr = rank - r0;
                const uint32_t row_off = lr * NC_DIM * 2u;
                if (rank == 0u) {
                    if (need_sc_norm()) {
                        // Only copy Core 0's single 6 KiB row 0 into its AG slot AFTER mcast_release (parallel with ranks 1..nr-1!).
                        noc0_write_sync(g_my_noc0, NC_DEC_X_ACT_ADDR + c.chip_rank * bytes_pad, my_src_base,
                                        NC_DIM * 2u);
                        FENCE();
                        run_ar_and_maybe_sc_norm(NC_DEC_X_ACT_ADDR, bytes_pad);
                    } else {
                        // ZERO bytes copied on Core 0: point chip_rank directly at my_src_base!
                        volatile NcVecOpDesc &vd = dec_vec_desc();
                        vd.mode = 0u;
                        vd.n_rows = 192u;
                        vd.src0_l1 = (c.chip_rank == 0u) ? my_src_base : (NC_DEC_X_ACT_ADDR + 0u * bytes_pad);
                        vd.src1_l1 = (c.chip_rank == 1u) ? my_src_base : (NC_DEC_X_ACT_ADDR + 1u * bytes_pad);
                        vd.src2_l1 = (c.chip_rank == 2u) ? my_src_base : (NC_DEC_X_ACT_ADDR + 2u * bytes_pad);
                        vd.src3_l1 = (c.chip_rank == 3u) ? my_src_base : (NC_DEC_X_ACT_ADDR + 3u * bytes_pad);
                        vd.out0_l1 = NC_DEC_STREAMS_ADDR;
                        dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
                    }
                } else {
                    const uint32_t loc_in = NC_DEC_SCRATCH_ADDR; // 4 x 8 KiB = 32 KiB (free on non-zero cores!)
                    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        const uint32_t chp = (ci + rank) & 3u;
                        const uint32_t src_l1 = (chp == c.chip_rank)
                                                    ? (my_src_base + row_off)
                                                    : (NC_DEC_X_ACT_ADDR + chp * bytes_pad + row_off);
                        noc0_read_chunked(c.lead_coord, src_l1, loc_in + chp * 0x2000u, NC_DIM * 2u, chp, vc, rd_t);
                    }
                    dec_wait_noc0(rd_t, 0x0Fu);
                    FENCE();
                    run_ar_and_maybe_sc_norm(loc_in, 0x2000u);
                }
            }
            sync_chip();
        }
    } else {
        if (rank == 0u) {
            noc0_write_sync(g_my_noc0, NC_DEC_STREAMS_ADDR, NC_DEC_SCRATCH_ADDR, NC_DIM * 2u);
            FENCE();
            maybe_run_sc_norm();
        } else if (rank < m_rows) {
            noc0_read_sync(c.lead_coord, NC_DEC_SCRATCH_ADDR + rank * NC_DIM * 2u, NC_DEC_STREAMS_ADDR, NC_DIM * 2u);
            maybe_run_sc_norm();
        }
        sync_chip();
    }
    if (fuse_sc) {
        parallel_tile_from_owners_to_xact(kScOutL1, sc_m_out, NC_DIM, sc_sel_map);
        return true;
    }
    return false;
}

// Fast 1-stream RMSNorm from Core `src_m` NC_DEC_STREAMS_ADDR using L1-resident `norm_l1` -> tiled X_ACT_L1!
// When `sel_map != nullptr`, output row `i` (0..m_out-1) reads R from Core `sel_map[i]`.
// When `save_to_streams_hi` is true (m_out > 1), each owner saves row-major x_mixer[m, 3072] in local kMtpXMixerL1!
[[gnu::noinline, gnu::optimize("Os")]] static void mtp_rmsnorm_to_xact_fast(uint32_t norm_l1, uint32_t m_out,
                                                                            const uint8_t *sel_map,
                                                       uint32_t save_dram, const uint8_t *save_dst_map,
                                                       bool save_to_streams_hi = false) {
    NC_DEC_ASSUME_M_OUT(m_out);
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;

    if (m_out == 1u && (sel_map == nullptr || sel_map[0] == 0u)) {
        if (rank == 0u) {
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 2u;
            vd.n_rows = 192u;
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = norm_l1;
            vd.out0_l1 = NC_DEC_X_ACT_ADDR;
            vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x4000u;
            vd.stride0 = 0u;
            vd.stride1 = 192u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            if (save_dram != 0u) {
                const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[0]) : 0u;
                const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, 0u,
                                 0u);
                noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
                dec_wait_noc1(wr_t, 0x01u);
            } else {
                noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
            }
        }
        sync_chip();
        return;
    }

    // Determine whether this core owns at least one requested output row (handles duplicate sel_map entries cleanly!)
    bool active = false;
    if (sel_map == nullptr) {
        active = (rank < m_out);
    } else {
        for (uint32_t i = 0u; i < m_out; ++i) {
            if (uint32_t(sel_map[i]) == rank) {
                active = true;
                break;
            }
        }
    }

    const bool use_way_b = (m_out >= 2u && m_out <= 32u && nc >= 96u && sel_map_all_distinct(sel_map, m_out));
    if (use_way_b) {
        const uint32_t out_l1 = save_to_streams_hi ? kMtpXMixerL1 : (NC_DEC_SCRATCH_ADDR + 0x32000u);
        if (active) {
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 2u;
            vd.n_rows = 192u;
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = norm_l1;
            vd.out0_l1 = out_l1;
            vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x34000u;
            vd.stride0 = 0u;
            vd.stride1 = 192u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            if (save_dram != 0u) {
                if (sel_map == nullptr) {
                    const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[rank]) : rank;
                    noc1_write_sync(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, vc);
                } else {
                    for (uint32_t i = 0u; i < m_out; ++i) {
                        if (uint32_t(sel_map[i]) == rank) {
                            const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[i]) : i;
                            noc1_write_sync(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, vc);
                        }
                    }
                }
            }
        }
        sync_chip();
        parallel_tile_from_owners_to_xact(out_l1, m_out, NC_DIM, sel_map);
        return;
    }

    if (active) {
        const bool direct_x = (m_out == 1u && rank == 0u);
        const bool direct_y0 = (!save_to_streams_hi && m_out > 1u && sel_map == nullptr && rank == 0u);
        const uint32_t out_l1 = direct_x ? NC_DEC_X_ACT_ADDR
                                         : (save_to_streams_hi ? kMtpXMixerL1
                                                               : (direct_y0 ? NC_DEC_Y_L1_ADDR : NC_DEC_SCRATCH_ADDR));
        const uint32_t aux_l1 = NC_DEC_SCRATCH_ADDR + 0x4000u;
        volatile NcVecOpDesc &vd = dec_vec_desc();
        vd.mode = 2u;
        vd.n_rows = 192u;
        vd.src0_l1 = NC_DEC_STREAMS_ADDR;
        vd.src1_l1 = norm_l1;
        vd.out0_l1 = out_l1;
        vd.aux_l1 = aux_l1;
        vd.stride0 = 0u;
        vd.stride1 = 192u;
        vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
        vd.p1_bits = nc_math::f2u(1e-5f);
        dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);

        const auto emit_row = [&](uint32_t out_i) {
            const bool wr_dram = (save_dram != 0u);
            const bool wr_l1 = (m_out == 1u) ? (rank != 0u) : (!direct_y0 && rank != 0u);
            if (wr_dram && wr_l1) {
                const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[out_i]) : out_i;
                const uint32_t l1_dst = (m_out == 1u) ? NC_DEC_X_ACT_ADDR : (NC_DEC_Y_L1_ADDR + out_i * NC_DIM * 2u);
                const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 2u;
                noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, 0u, vc);
                noc1_write_async(c.lead_noc1_coord, l1_dst, out_l1, NC_DIM * 2u, 1u, vc);
                dec_wait_noc1(wr_t, 0x03u);
            } else if (wr_dram && m_out > 1u && !direct_y0 && rank == 0u) {
                const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[out_i]) : out_i;
                const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, 0u, vc);
                noc0_write_sync(g_my_noc0, NC_DEC_Y_L1_ADDR + out_i * NC_DIM * 2u, out_l1, NC_DIM * 2u);
                dec_wait_noc1(wr_t, 0x01u);
            } else {
                if (wr_dram) {
                    const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[out_i]) : out_i;
                    noc1_write_sync(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, vc);
                }
                if (wr_l1) {
                    const uint32_t l1_dst =
                        (m_out == 1u) ? NC_DEC_X_ACT_ADDR : (NC_DEC_Y_L1_ADDR + out_i * NC_DIM * 2u);
                    noc1_write_sync(c.lead_noc1_coord, l1_dst, out_l1, NC_DIM * 2u, vc);
                } else if (m_out > 1u && !direct_y0 && rank == 0u) {
                    noc0_write_sync(g_my_noc0, NC_DEC_Y_L1_ADDR + out_i * NC_DIM * 2u, out_l1, NC_DIM * 2u);
                }
            }
        };
        if (sel_map == nullptr) {
            emit_row(rank);
        } else {
            for (uint32_t i = 0u; i < m_out; ++i) {
                if (uint32_t(sel_map[i]) == rank) {
                    emit_row(i);
                }
            }
        }
    }
    sync_chip();

    if (m_out == 1u) {
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
        }
        sync_chip();
    } else {
        parallel_tile_lead_to_xact(NC_DEC_Y_L1_ADDR, m_out, NC_DIM);
    }
}

// Fused 1-stream R[m] = bf16(R[src_m] + sub_l1_on_lead[m]) + RMSNorm(L1 norm_l1) -> tiled X_ACT_L1 (+ optional DRAM save)!
// When `src_sel_map != nullptr`, compacts R from Cores `src_sel_map[0..m_rows-1]` -> Cores `0..m_rows-1` in the same pass!
[[gnu::noinline, gnu::optimize("Os")]] static void mtp_res_add_and_norm_fast(uint32_t sub_l1_on_lead, uint32_t norm_l1,
                                                                             uint32_t m_rows,
                                                        uint32_t save_dram, const uint8_t *save_dst_map,
                                                        const uint8_t *src_sel_map = nullptr) {
    NC_DEC_ASSUME_M_OUT(m_rows);
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;

    if (m_rows == 1u) {
        const uint32_t src_r = (src_sel_map != nullptr) ? uint32_t(src_sel_map[0]) : 0u;
        if (src_r == 0u) {
            if (rank == 0u) {
                volatile NcVecOpDesc &vd = dec_vec_desc();
                vd.mode = 3u;
                vd.n_rows = 192u;
                vd.src0_l1 = NC_DEC_STREAMS_ADDR;
                vd.src1_l1 = norm_l1;
                vd.src2_l1 = sub_l1_on_lead;
                vd.out0_l1 = NC_DEC_X_ACT_ADDR;
                vd.out1_l1 = NC_DEC_STREAMS_ADDR;
                vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0xC000u;
                vd.stride0 = 0u;
                vd.stride1 = 192u;
                vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
                vd.p1_bits = nc_math::f2u(1e-5f);
                dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
                if (save_dram != 0u) {
                    const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[0]) : 0u;
                    const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                    noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, NC_DEC_X_ACT_ADDR, NC_DIM * 2u,
                                     0u, 0u);
                    noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
                    dec_wait_noc1(wr_t, 0x01u);
                } else {
                    noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
                }
            }
            sync_chip();
            return;
        }
        if (rank == src_r) {
            noc0_read_sync(c.lead_coord, sub_l1_on_lead, NC_DEC_SCRATCH_ADDR, NC_DIM * 2u);
            const uint32_t out_l1 = NC_DEC_SCRATCH_ADDR + 0x32000u;
            const uint32_t rnew_l1 = NC_DEC_SCRATCH_ADDR + 0x30000u;
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 3u;
            vd.n_rows = 192u;
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = norm_l1;
            vd.src2_l1 = NC_DEC_SCRATCH_ADDR;
            vd.out0_l1 = out_l1;
            vd.out1_l1 = rnew_l1;
            vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x34000u;
            vd.stride0 = 0u;
            vd.stride1 = 192u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + ((save_dram != 0u) ? 2u : 1u);
            noc1_write_async(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR, out_l1, NC_DIM * 2u, 0u, vc);
            if (save_dram != 0u) {
                const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[0]) : 0u;
                noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, 1u, vc);
            }
            noc0_write_sync(c.lead_coord, NC_DEC_STREAMS_ADDR, rnew_l1, NC_DIM * 2u);
            dec_wait_noc1(wr_t, 0x01u | ((save_dram != 0u) ? 0x02u : 0u));
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
        }
        sync_chip();
        return;
    }

    const bool use_way_b = (m_rows <= 8u && nc >= 96u && sel_map_all_distinct(src_sel_map, m_rows));
    constexpr uint32_t kNormOutL1 = NC_DEC_SCRATCH_ADDR + 0x32000u;

    if (src_sel_map == nullptr) {
        if (rank < m_rows) {
            uint32_t sub_src = sub_l1_on_lead;
            if (rank != 0u) {
                sub_src = NC_DEC_SCRATCH_ADDR;
                noc0_read_sync(c.lead_coord, sub_l1_on_lead + rank * NC_DIM * 2u, sub_src, NC_DIM * 2u);
            }
            const bool direct_y0 = (!use_way_b && rank == 0u && sub_l1_on_lead != NC_DEC_Y_L1_ADDR);
            const uint32_t out_l1 = direct_y0 ? NC_DEC_Y_L1_ADDR : kNormOutL1;
            const uint32_t aux_l1 = NC_DEC_SCRATCH_ADDR + 0x34000u;
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 3u;
            vd.n_rows = 192u;
            vd.src0_l1 = NC_DEC_STREAMS_ADDR;
            vd.src1_l1 = norm_l1;
            vd.src2_l1 = sub_src;
            vd.out0_l1 = out_l1;
            vd.out1_l1 = NC_DEC_STREAMS_ADDR;
            vd.aux_l1 = aux_l1;
            vd.stride0 = 0u;
            vd.stride1 = 192u;
            vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            if (use_way_b) {
                if (save_dram != 0u) {
                    const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[rank]) : rank;
                    noc1_write_sync(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, vc);
                }
            } else if (save_dram != 0u && rank != 0u) {
                const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[rank]) : rank;
                const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 2u;
                noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, 0u, vc);
                noc1_write_async(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + rank * NC_DIM * 2u, out_l1, NC_DIM * 2u, 1u, vc);
                dec_wait_noc1(wr_t, 0x03u);
            } else if (rank == 0u) {
                if (save_dram != 0u && !direct_y0) {
                    const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[0]) : 0u;
                    const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                    noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, 0u, vc);
                    noc0_write_sync(g_my_noc0, NC_DEC_Y_L1_ADDR, out_l1, NC_DIM * 2u);
                    dec_wait_noc1(wr_t, 0x01u);
                } else {
                    if (save_dram != 0u) {
                        const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[0]) : 0u;
                        noc1_write_sync(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, vc);
                    }
                    if (!direct_y0) {
                        noc0_write_sync(g_my_noc0, NC_DEC_Y_L1_ADDR, out_l1, NC_DIM * 2u);
                    }
                }
            } else {
                noc1_write_sync(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + rank * NC_DIM * 2u, out_l1, NC_DIM * 2u, vc);
            }
        }
        sync_chip();
        if (use_way_b) {
            parallel_tile_from_owners_to_xact(kNormOutL1, m_rows, NC_DIM);
        } else {
            parallel_tile_lead_to_xact(NC_DEC_Y_L1_ADDR, m_rows, NC_DIM);
        }
        return;
    }

    // Fused compaction path: Core `src_sel_map[i]` computes R_new[i] + RMSNorm(R_new[i]), leaves norm locally (Way B)
    // or writes -> Lead Y_L1[i], and stages R_new[i] -> Core i `kRNewStageL1` (NOC0) concurrently; ZERO extra barrier!
    constexpr uint32_t kRNewStageL1 = NC_DEC_SCRATCH_ADDR + 0x18000u; // 6 KiB (disjoint from SCRATCH+0..0x1800 & +0x30000+)
    for (uint32_t i = 0u; i < m_rows; ++i) {
        if (uint32_t(src_sel_map[i]) != rank) {
            continue;
        }
        const uint32_t sub_src = (rank == 0u) ? (sub_l1_on_lead + i * NC_DIM * 2u) : NC_DEC_SCRATCH_ADDR;
        if (rank != 0u) {
            noc0_read_sync(c.lead_coord, sub_l1_on_lead + i * NC_DIM * 2u, sub_src, NC_DIM * 2u);
        }
        const uint32_t rnew_l1 = NC_DEC_SCRATCH_ADDR + 0x30000u;
        volatile NcVecOpDesc &vd = dec_vec_desc();
        vd.mode = 3u;
        vd.n_rows = 192u;
        vd.src0_l1 = NC_DEC_STREAMS_ADDR;
        vd.src1_l1 = norm_l1;
        vd.src2_l1 = sub_src;
        vd.out0_l1 = kNormOutL1;
        vd.out1_l1 = rnew_l1;
        vd.aux_l1 = NC_DEC_SCRATCH_ADDR + 0x34000u;
        vd.stride0 = 0u;
        vd.stride1 = 192u;
        vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
        vd.p1_bits = nc_math::f2u(1e-5f);
        dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);

        uint32_t wr_cnt = 0u;
        const uint32_t wr_base = PHYS_RD32(kNoc1WrAck);
        if (save_dram != 0u) {
            const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[i]) : i;
            noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u, 0u, vc);
            ++wr_cnt;
        }
        if (!use_way_b) {
            if (rank != 0u) {
                noc1_write_async(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + i * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u, 1u, vc);
                ++wr_cnt;
            } else {
                noc0_write_sync(g_my_noc0, NC_DEC_Y_L1_ADDR + i * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u);
            }
        }
        noc0_write_sync((i == rank) ? g_my_noc0 : c.all_coords[i], kRNewStageL1, rnew_l1, NC_DIM * 2u);
        if (wr_cnt > 0u) {
            const uint32_t wr_t = wr_base + wr_cnt;
            dec_wait_noc1(wr_t, ((save_dram != 0u) ? 0x01u : 0u) | ((!use_way_b && rank != 0u) ? 0x02u : 0u));
        }
    }
    sync_chip();
    if (rank < m_rows) {
        noc0_write_sync(g_my_noc0, NC_DEC_STREAMS_ADDR, kRNewStageL1, NC_DIM * 2u);
        FENCE();
    }
    if (use_way_b) {
        parallel_tile_from_owners_to_xact(kNormOutL1, m_rows, NC_DIM, src_sel_map);
    } else {
        parallel_tile_lead_to_xact(NC_DEC_Y_L1_ADDR, m_rows, NC_DIM);
    }
}

// Fused ERISC AG (already in Lead Core NC_DEC_Y_L1_ADDR, stride = m_rows * 6144 B, m_rows <= 8) ->
// SFPU_AR_SUM (mode 0) + SFPU_REDUCE_NORM (mode 3: R_new = R + u, norm(R_new)) -> Way B X_ACT_L1!
// Eliminates Core 0 48 KiB AR writeback, Core 0 readback, Y_L1 mcast, and 2 full sync_chip() barriers!
[[gnu::noinline, gnu::optimize("Os")]] static void mtp_ar_res_add_and_norm_fast(uint32_t norm_l1, uint32_t m_rows,
                                                                                uint32_t save_dram,
                                                           const uint8_t *save_dst_map,
                                                           const uint8_t *src_sel_map = nullptr) {
    NC_DEC_ASSUME_M_OUT(m_rows);
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t bytes_pad = m_rows * NC_DIM * 2u;

    // Fused 1-launch helper:
    //   num_chips > 1: SFPU_REDUCE_NORM (mode 4u) = 4-chip BF16 AR Sum + R_new=RNE(R+u) -> out1 + RMSNorm -> out0!
    //   num_chips == 1: SFPU_REDUCE_NORM (mode 3u) = R_new=RNE(R+u) -> out1 + RMSNorm -> out0!
    auto run_fused_ar_res_norm = [&](uint32_t row_i, uint32_t out0_l1, uint32_t out1_l1, uint32_t aux_l1,
                                     uint32_t sub_tmp_l1) {
        const uint32_t row_off = row_i * NC_DIM * 2u;
        volatile NcVecOpDesc &vd = dec_vec_desc();
        vd.n_rows = 192u;
        vd.src0_l1 = NC_DEC_STREAMS_ADDR;
        vd.src1_l1 = norm_l1;
        vd.out0_l1 = out0_l1;
        vd.out1_l1 = out1_l1;
        vd.aux_l1 = aux_l1;
        vd.stride0 = 0u;
        vd.stride1 = 192u;
        vd.p0_bits = nc_math::f2u(1.0f / float(NC_DIM));
        vd.p1_bits = nc_math::f2u(1e-5f);
        if (c.num_chips > 1u) {
            vd.mode = 4u;
            if (rank == 0u) {
                vd.src2_l1 = NC_DEC_Y_L1_ADDR + row_off;
                vd.src3_l1 = bytes_pad;
            } else {
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                for (uint32_t ci = 0u; ci < 4u; ++ci) {
                    const uint32_t chp = (ci + rank) & 3u;
                    noc0_read_chunked(c.lead_coord, NC_DEC_Y_L1_ADDR + chp * bytes_pad + row_off,
                                      NC_DEC_SCRATCH_ADDR + chp * 0x2000u, NC_DIM * 2u, chp, vc, rd_t);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0) {
                }
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    while (!noc_id_idle(kNoc0, chp)) {
                    }
                }
                FENCE();
                vd.src2_l1 = NC_DEC_SCRATCH_ADDR;
                vd.src3_l1 = 0x2000u;
            }
        } else {
            vd.mode = 3u;
            if (rank == 0u) {
                vd.src2_l1 = NC_DEC_Y_L1_ADDR + row_off;
            } else {
                noc0_read_sync(c.lead_coord, NC_DEC_Y_L1_ADDR + row_off, sub_tmp_l1, NC_DIM * 2u);
                vd.src2_l1 = sub_tmp_l1;
            }
        }
        dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
    };

    if (m_rows == 1u) {
        const uint32_t src_r = (src_sel_map != nullptr) ? uint32_t(src_sel_map[0]) : 0u;
        if (src_r == 0u) {
            if (rank == 0u) {
                run_fused_ar_res_norm(0u, NC_DEC_X_ACT_ADDR, NC_DEC_STREAMS_ADDR, NC_DEC_SCRATCH_ADDR + 0xC000u,
                                      NC_DEC_SCRATCH_ADDR);
                if (save_dram != 0u) {
                    const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[0]) : 0u;
                    const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                    noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, NC_DEC_X_ACT_ADDR, NC_DIM * 2u,
                                     0u, 0u);
                    noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
                    dec_wait_noc1(wr_t, 0x01u);
                } else {
                    noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
                }
            }
            sync_chip();
            return;
        }
        if (rank == src_r) {
            constexpr uint32_t kSubOutL1 = NC_DEC_SCRATCH_ADDR + 0x8000u;
            const uint32_t out_l1 = NC_DEC_SCRATCH_ADDR + 0x32000u;
            const uint32_t rnew_l1 = NC_DEC_SCRATCH_ADDR + 0x30000u;
            run_fused_ar_res_norm(0u, out_l1, rnew_l1, NC_DEC_SCRATCH_ADDR + 0x34000u, kSubOutL1);
            const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + ((save_dram != 0u) ? 2u : 1u);
            noc1_write_async(c.lead_noc1_coord, NC_DEC_X_ACT_ADDR, out_l1, NC_DIM * 2u, 0u, vc);
            if (save_dram != 0u) {
                const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[0]) : 0u;
                noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, out_l1, NC_DIM * 2u, 1u, vc);
            }
            noc0_write_sync(c.lead_coord, NC_DEC_STREAMS_ADDR, rnew_l1, NC_DIM * 2u);
            dec_wait_noc1(wr_t, 0x01u | ((save_dram != 0u) ? 0x02u : 0u));
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u);
        }
        sync_chip();
        return;
    }

    const bool use_way_b = (nc >= 96u) && sel_map_all_distinct(src_sel_map, m_rows);
    constexpr uint32_t kSubOutL1 = NC_DEC_SCRATCH_ADDR + 0x08000u;     //  6 KiB (disjoint from 4-chip 0..0x8000)
    constexpr uint32_t kRNewStageL1 = NC_DEC_SCRATCH_ADDR + 0x18000u;  //  6 KiB (incoming compacted R_new)
    constexpr uint32_t kGatherLeadL1 = NC_DEC_SCRATCH_ADDR + 0x20000u; // 48 KiB (!use_way_b gather on Lead Core)
    constexpr uint32_t kRNewTmpL1 = NC_DEC_SCRATCH_ADDR + 0x30000u;    //  6 KiB
    constexpr uint32_t kNormOutL1 = NC_DEC_SCRATCH_ADDR + 0x32000u;    //  6 KiB
    constexpr uint32_t kAuxL1 = NC_DEC_SCRATCH_ADDR + 0x34000u;        // 256 B

    if (src_sel_map == nullptr) {
        if (rank < m_rows) {
            run_fused_ar_res_norm(rank, kNormOutL1, NC_DEC_STREAMS_ADDR, kAuxL1, kSubOutL1);

            if (use_way_b) {
                if (save_dram != 0u) {
                    const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[rank]) : rank;
                    noc1_write_sync(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u, vc);
                }
            } else {
                uint32_t wr_cnt = 0u;
                const uint32_t wr_base = PHYS_RD32(kNoc1WrAck);
                if (save_dram != 0u) {
                    const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[rank]) : rank;
                    noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u, 0u, vc);
                    ++wr_cnt;
                }
                if (rank != 0u) {
                    noc1_write_async(c.lead_noc1_coord, kGatherLeadL1 + rank * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u, 1u,
                                     vc);
                    ++wr_cnt;
                } else {
                    noc0_write_sync(g_my_noc0, kGatherLeadL1, kNormOutL1, NC_DIM * 2u);
                }
                if (wr_cnt > 0u) {
                    const uint32_t wr_t = wr_base + wr_cnt;
                    dec_wait_noc1(wr_t, ((save_dram != 0u) ? 0x01u : 0u) | ((rank != 0u) ? 0x02u : 0u));
                }
            }
        }
        sync_chip();
        if (use_way_b) {
            parallel_tile_from_owners_to_xact(kNormOutL1, m_rows, NC_DIM);
        } else {
            parallel_tile_lead_to_xact(kGatherLeadL1, m_rows, NC_DIM);
        }
        return;
    }

    // Compacted path (step0 w_wr: Core src_sel_map[i] owns R[src_m] -> compacts R_new into Core i!)
    for (uint32_t i = 0u; i < m_rows; ++i) {
        if (uint32_t(src_sel_map[i]) != rank) {
            continue;
        }
        run_fused_ar_res_norm(i, kNormOutL1, kRNewTmpL1, kAuxL1, kSubOutL1);

        uint32_t wr_cnt = 0u;
        const uint32_t wr_base = PHYS_RD32(kNoc1WrAck);
        if (save_dram != 0u) {
            const uint32_t dst_m = (save_dst_map != nullptr) ? uint32_t(save_dst_map[i]) : i;
            noc1_write_async(c.dram_noc1[0], save_dram + dst_m * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u, 0u, vc);
            ++wr_cnt;
        }
        if (!use_way_b) {
            if (rank != 0u) {
                noc1_write_async(c.lead_noc1_coord, kGatherLeadL1 + i * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u, 1u, vc);
                ++wr_cnt;
            } else {
                noc0_write_sync(g_my_noc0, kGatherLeadL1 + i * NC_DIM * 2u, kNormOutL1, NC_DIM * 2u);
            }
        }
        noc0_write_sync((i == rank) ? g_my_noc0 : c.all_coords[i], kRNewStageL1, kRNewTmpL1, NC_DIM * 2u);
        if (wr_cnt > 0u) {
            const uint32_t wr_t = wr_base + wr_cnt;
            dec_wait_noc1(wr_t, ((save_dram != 0u) ? 0x01u : 0u) | ((!use_way_b && rank != 0u) ? 0x02u : 0u));
        }
    }
    sync_chip();
    if (rank < m_rows) {
        noc0_write_sync(g_my_noc0, NC_DEC_STREAMS_ADDR, kRNewStageL1, NC_DIM * 2u);
        FENCE();
    }
    if (use_way_b) {
        parallel_tile_from_owners_to_xact(kNormOutL1, m_rows, NC_DIM, src_sel_map);
    } else {
        parallel_tile_lead_to_xact(kGatherLeadL1, m_rows, NC_DIM);
    }
}

// Broadcast a row-major BF16 matrix `[m_rows, K]` from Lead Core `src_l1` (or DRAM ch0 `src_dram` if `from_dram`)
// into tiled `NC_DEC_X_ACT_ADDR` on all cores.
[[gnu::noinline, gnu::optimize("Os")]] static void broadcast_x_to_all(uint32_t src_addr, bool from_dram, uint32_t m_rows,
                                                                      uint32_t K) {
    const volatile NcDecCfg &c = cfg_ro();
    if (from_dram) {
        if (c.core_rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], src_addr, NC_DEC_Y_L1_ADDR, m_rows * K * 2u);
        }
        sync_chip();
        parallel_tile_lead_to_xact(NC_DEC_Y_L1_ADDR, m_rows, K);
    } else {
        parallel_tile_lead_to_xact(src_addr, m_rows, K);
    }
}

// ============================================================================
// 2. GDP Mixer (32 blocks: 6 heads/chip, d_k=128, d_v=64, K_hh=3, conv_k=4)
//    L1-Resident 6-Stage Overhaul (nc >= 97): ZERO DRAM ch0 intermediate bounces,
//    statically pinned 32L metadata (0x120000..0x138000 on rank 1..96), 8-ch striped
//    conv1d state, overlapped DB+conv1d, and single-window SSM + exact commit replay!
// ============================================================================
constexpr uint32_t kGdpL1Raw = NC_DEC_Y_L1_ADDR + 0x00000u;      //  4 KiB (rank 1..66, Step 1 -> Step 3)
constexpr uint32_t kGdpL1Gate = NC_DEC_Y_L1_ADDR + 0x01000u;     //  4 KiB (rank 67..72, Step 1 -> Step 5)
constexpr uint32_t kGdpL1ConvV = NC_DEC_Y_L1_ADDR + 0x02000u;    //  4 KiB (rank 49..66, Step 3 -> Step 4b)
constexpr uint32_t kGdpL1Db = NC_DEC_Y_L1_ADDR + 0x03000u;       //  512 B (rank 67..78, Step 2 -> Step 4a)
constexpr uint32_t kGdpL1QkIn = NC_DEC_Y_L1_ADDR + 0x04000u;     // 16 KiB (rank 67..78, Step 3 -> Step 4a)
constexpr uint32_t kGdpL1Pkt = NC_DEC_Y_L1_ADDR + 0x08000u;      // 33.3 KiB (rank 67..78, Step 4a -> Step 4b)
constexpr uint32_t kGdpL1SsmO = NC_DEC_Y_L1_ADDR + 0x11000u;     // 16 KiB (o_norm cores, Step 4b -> Step 5)
constexpr uint32_t kGdpL1YRect = NC_DEC_Y_L1_ADDR + 0x20000u;    // 24 KiB (non-0 rect leaders: 0x090000..0x096000)
constexpr uint32_t kGdpL1YLead = NC_DEC_SCRATCH_ADDR + 0x40000u; // 24 KiB (Core 0 only: 0x124000..0x12A000)
constexpr uint32_t kDecScr8GdpConvMeta = 0x780000u;              // 64 B on DRAM ch0: verify full dst_slot[0..7]
constexpr uint32_t kGdpFullSlotL1 = NC_DEC_SCALAR_ADDR + 0x6C0u; // 64 B: mcasted full dst_slot[0..7] in COMMIT_SPEC
constexpr uint32_t kGdpFlagBase = NC_DEC_SCALAR_ADDR + 0x700u;   // 16B-aligned per-producer lock-free epoch flags
constexpr uint32_t kGdpFlagOne = kGdpFlagBase + 0x000u;          // 16 B: current gdp_ep source ((src&15)==(dst&15)==0!)
constexpr uint32_t kGdpFlagQkArr = kGdpFlagBase + 0x010u;        // 10 x 16 B: [0..7]=Q/K conv, [8]=DB s=0, [9]=DB s=1
constexpr uint32_t kGdpFlagQkDone = kGdpFlagBase + 0x0B0u;       //  1 x 16 B: DB/qknorm ready on SSM core
constexpr uint32_t kGdpFlagVDone = kGdpFlagBase + 0x0C0u;        //  3 x 16 B: V conv hh=0..2 ready on SSM core
constexpr uint32_t kGdpFlagSsmO = kGdpFlagBase + 0x0F0u;         // 16 x 16 B: SSM o slices ready on onorm core
constexpr uint32_t kGdpFlagRaw = kGdpFlagBase + 0x1F0u;          //  4 x 16 B: QKV raw (1..66) / Gate (67..72) ready
constexpr uint32_t kGdpFlagGateReady = kGdpFlagBase + 0x230u;    //  1 x 16 B: Gate landed -> ONORM core
constexpr uint32_t kGdpFlagDbArr = kGdpFlagBase + 0x240u;        //  2 x 16 B: DB p=1,2 partials -> rank 67, 70
constexpr uint32_t kGdpFlagDbHead = kGdpFlagBase + 0x260u;       //  2 x 16 B: [0]=of0 (67->68..72), [1]=of1 (70->71..72)
constexpr uint32_t kGdpFlagWoRow = kGdpFlagBase + 0x280u;        // 32 x 16 B: wo Stage-B row gather 1..31 -> Core 0
static_assert(kGdpL1SsmO + 0x4000u <= kGdpL1YRect, "kGdpL1SsmO overlaps kGdpL1YRect");
static_assert(kGdpL1YRect + 24576u <= kWwRmMcastL1, "kGdpL1YRect overlaps kWwRmMcastL1");
static_assert(kGdpL1SsmO + 0x4000u <= NC_DEC_W_RING_ADDR, "kGdpL1SsmO overlaps W_RING");
static_assert(kGdpL1YLead + 24576u <= kDecSumSqL1, "kGdpL1YLead overlaps kDecSumSqL1");
static_assert(kGdpFlagRaw == NC_DEC_SCALAR_ADDR + 0x8F0u, "kGdpFlagRaw must match worker_nc_dec.cpp");
static_assert(kGdpFlagWoRow + 32u * 16u <= NC_DEC_STREAMS_ADDR, "kGdpFlagWoRow overlaps STREAMS");
static uint32_t g_gdp_epoch = 0u;

// Fast static-VC NOC1 chunked write for GDP (< 6 in-flight, strictly < 8 Hard Law #1; drains via gdp_noc1_drain).
[[gnu::noinline, gnu::optimize("O2")]] static void gdp_noc1_write_fast(uint32_t dst_coord, uint32_t dst_addr,
                                                                       uint32_t src_l1, uint32_t bytes, uint32_t vc,
                                                                       uint32_t &wr_issued) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc1_active |= (1u << 14u);
    uint32_t off = 0u;
    while (off < bytes) {
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 5u) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        ++wr_issued;
        off += ch;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_write_to_rect_leaders(const uint32_t ldr[4], uint32_t nr,
                                                                             uint32_t dst0, uint32_t dst_non0,
                                                                             uint32_t src_a, uint32_t bytes,
                                                                             uint32_t vc, uint32_t &wr_i) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t ri0 = (nr > 1u) ? (rank % nr) : 0u;
    for (uint32_t i = 0u; i < nr; ++i) {
        uint32_t ri = ri0 + i;
        if (ri >= nr) {
            ri -= nr;
        }
        const uint32_t lr = ldr[ri];
        const uint32_t dst_a = (dst_non0 != 0u && lr != 0u) ? dst_non0 : dst0;
        if (lr == rank) {
            gdp_copy_u32(dst_a, src_a, bytes >> 2);
        } else {
            gdp_noc1_write_fast(c.all_coords[lr], dst_a, src_a, bytes, vc, wr_i);
        }
    }
}

static inline uint32_t gdp_onorm_rank(uint32_t au, uint32_t h, uint32_t nc) {
    if (au < 5u) {
        return 67u + au * 6u + h; // rank 67..96
    }
    const uint32_t hi_base = (nc >= 115u) ? 97u : 1u; // rank 97..114 (idle!) on 120c; rank 1..18 fallback on 100c
    return hi_base + (au - 5u) * 6u + h;
}

static inline uint32_t gdp_onorm_rank_ex(uint32_t au, uint32_t h, uint32_t nc, bool onorm_split_dual) {
    if (onorm_split_dual) {
        if (au < 4u) {
            return 73u + au * 6u + h; // rank 73..96 (pinned o_norm_w[h] + ran earliest SSM au=0..1!)
        }
        return 43u + (au - 4u) * 6u + h; // rank 43..66 (100% non-SSM cores -> pre-launch ONORM for au=4..7!)
    }
    return gdp_onorm_rank(au, h, nc);
}

// Unified 3-tier disjoint-first bijection over {0..nc-1} for gdp_lockfree SSM jobs:
//   - b1_early_ssm (B=1 on 120c, 48 jobs @ R=1..2 or 96 jobs @ R=3..4):
//       j=0..47  -> rank 1..48   (h=0..2: 2-strip QKV cores -> start SSM ~5 us BEFORE Pass 2 ends!)
//       j=48..94 -> rank 73..119 (h=3..5: zero Conv/DB/ONORM; keeps 49..66 V-conv & 67..72 DB/ONORM 100% free!)
//       j=95     -> rank 0       (h=5 sg=15: zero Conv/DB/ONORM!)
//   - Otherwise (B=2..8 & 100c): Tier 0 {73..nc-1, 0} (100% disjoint from Conv+DB -> au=0..3 on 120c!),
//     Tier 1 {67..72} (6 DB cores, finish ~4 us), Tier 2 {1..66} (Conv cores; 43..66 stay non-SSM at B=6..8 120c!).
static inline uint32_t gdp_ssm_rank_for_job(uint32_t j, uint32_t nc, bool b1_early_ssm) {
    if (b1_early_ssm) {
        if (j < 48u) {
            return 1u + j;
        }
        if (j < 95u) {
            return 73u + (j - 48u);
        }
        return 0u;
    }
    const uint32_t n_t0 = (nc > 73u) ? (nc - 73u) : 0u;
    if (j < n_t0) {
        return 73u + j;
    }
    if (j == n_t0) {
        return 0u;
    }
    if (j < n_t0 + 7u) {
        return 67u + (j - (n_t0 + 1u));
    }
    return 1u + (j - (n_t0 + 7u));
}

static inline uint32_t gdp_ssm_job_for_rank(uint32_t r, uint32_t nc, uint32_t total_jobs, bool b1_early_ssm) {
    if (b1_early_ssm) {
        uint32_t j = 0xFFFFFFFFu;
        if (r >= 1u && r <= 48u) {
            j = r - 1u;
        } else if (r >= 73u && r < 120u) {
            j = 48u + (r - 73u);
        } else if (r == 0u) {
            j = 95u;
        }
        return (j < total_jobs) ? j : 0xFFFFFFFFu;
    }
    const uint32_t n_t0 = (nc > 73u) ? (nc - 73u) : 0u;
    uint32_t j = 0u;
    if (r >= 73u) {
        j = r - 73u;
    } else if (r == 0u) {
        j = n_t0;
    } else if (r >= 67u) {
        j = n_t0 + 1u + (r - 67u);
    } else {
        j = n_t0 + 7u + (r - 1u);
    }
    return (j < total_jobs) ? j : 0xFFFFFFFFu;
}

// Lock-free overlapped QKV+Gate projection (288 strips, K=3072) on l1_fast (nc >= 97):
//   - On 120c: Pass 0 = {0..119} (hits W_RING[0] prefetch!), Pass 1 = {120..239} (ALL Q, ALL K, and 2/3 of V [h=0..3]!),
//     Pass 2 = {V 240..263, Gate 264..287} on {73..119, 0} ONLY -> 60 of 66 Conv cores (1..60) & ALL 6 DB cores (67..72)
//     exit after 2 strips and overlap Conv1D + DB (+ Tier-1/2 & B1 SSM!) behind Pass 2 with ZERO Step-1 sync_chip()!
//   - On 100c harvested: puts 2-strip cores on DB (67..72) + Conv (1..6) and uses exact epoch flags for every strip.
//   - Strip-0 priority DRAM read (eff_max_inf = 1 until Strip 0 lands) prevents Strip-1 chunks from stalling Strip-0 FPU start!
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_qkv_l1_fast(uint32_t w_dram_base, uint32_t wfmt,
                                                                       uint32_t m_rows, bool db_at_t0 = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t k_tiles = NC_DIM >> 4;
    const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);

    uint32_t my_s[3]{};
    uint32_t my_strips = 0u;
    if (nc == 120u && db_at_t0) {
        // DB-at-t=0 schedule (120c): rank 67..72 take 0 QKV strips and start gdp_run_db_l1 immediately at t=0
        // (100% hidden behind QKV+Conv1D!); all Q+K strips (0..191) land in Pass 0+1; all 113 non-0 QKV cores hit W_RING[0]!
        if (rank >= 67u && rank <= 72u) {
            my_strips = 0u;
        } else {
            my_s[0] = rank;
            my_s[1] = (rank >= 97u && rank <= 102u)   ? (67u + (rank - 97u))
                      : (rank >= 103u && rank <= 108u) ? (187u + (rank - 103u))
                                                       : (120u + rank);
            my_strips = 2u;
            if (rank >= 55u && rank <= 66u) {
                my_s[2] = 264u + (rank - 55u);
                my_strips = 3u;
            } else if (rank >= 73u && rank <= 96u) {
                my_s[2] = 240u + (rank - 73u);
                my_strips = 3u;
            } else if (rank >= 97u && rank <= 108u) {
                my_s[2] = 120u + rank;
                my_strips = 3u;
            } else if (rank >= 109u) {
                my_s[2] = 276u + (rank - 109u);
                my_strips = 3u;
            } else if (rank == 0u) {
                my_s[2] = 287u;
                my_strips = 3u;
            }
        }
    } else if (nc == 120u) {
        my_s[0] = rank;
        my_s[1] = 120u + rank;
        my_strips = 2u;
        if (rank >= 73u) {
            my_s[2] = 240u + (rank - 73u);
            my_strips = 3u;
        } else if (rank == 0u) {
            my_s[2] = 287u;
            my_strips = 3u;
        }
    } else {
        if (rank < 288u) {
            my_s[my_strips++] = rank;
        }
        if (rank + nc < 288u) {
            my_s[my_strips++] = rank + nc;
        }
        if (2u * nc < 288u) {
            const uint32_t n_rem = 288u - 2u * nc;
            const uint32_t n_two = nc - n_rem;
            if (n_two <= 72u) {
                const uint32_t n_skip_db = (n_two < 6u) ? n_two : 6u;
                const uint32_t n_skip_conv = n_two - n_skip_db;
                const bool is_two =
                    (rank >= 1u && rank < 1u + n_skip_conv) || (rank >= 67u && rank < 67u + n_skip_db);
                if (!is_two) {
                    uint32_t sb = 0u;
                    if (rank > 1u) {
                        sb += ((rank - 1u) < n_skip_conv) ? (rank - 1u) : n_skip_conv;
                    }
                    if (rank > 67u) {
                        sb += ((rank - 67u) < n_skip_db) ? (rank - 67u) : n_skip_db;
                    }
                    my_s[my_strips++] = 2u * nc + (rank - sb);
                }
            } else if (rank + 2u * nc < 288u) {
                my_s[my_strips++] = rank + 2u * nc;
            }
        }
    }
    if (my_strips == 0u) {
        g_wring_pref_base = 0u;
        return;
    }

    setup_mvmul_cfg(wfmt, m_rows);
    volatile NcDecMailbox &m = mb();
    m.cmd = NC_WCMD_MVMUL;
    m.num_strips = my_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.m_rows = m_rows;
    m.row_groups = rg;
    m.x_grp_bytes = k_tiles * 256u;
    m.out_mode = 5u; // OutSink::GdpOwnerL1 (NCRISC pushes strip + kGdpFlagRaw[sub] = gdp_ep!)
    m.act_mode = 3u;
    m.chip_vocab_base = 0u;
    m.top64_nc_done = 0u;
    m.dst_dram_base = kGdpL1Raw;
    m.dst_dram_stride = (m_rows == 1u) ? 64u : (rg * 512u);
    m.strip_id_base = 0xFFFFFFFFu;
    m.num_cores = nc;
    m.core_rank = rank;
    for (uint32_t i = 0u; i < my_strips; ++i) {
        m.strip_dst_idx[i] = my_s[i];
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        m.dram_noc1[ch] = c.dram_noc1[ch];
    }
    const uint32_t vc = rank & 3u;
    m.vc = vc;
    const bool pref_hit =
        (rank != 0u && g_wring_pref_base == w_dram_base && g_wring_pref_tag == my_s[0] && g_wring_pref_bytes == strip_b);
    g_wring_pref_base = 0u;

    m.rot = 0u;
    m.w_ready = pref_hit ? 1u : 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    FENCE();

    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    g_noc1_active |= (0xFu << 10u);

    uint32_t w_issued = pref_hit ? 1u : 0u;
    uint32_t w_landed = pref_hit ? 1u : 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    const uint32_t w_slots = nc_dec2_w_ring_slots(k_tiles, wfmt);
    const uint32_t w_mask = w_slots - 1u;
    const uint32_t w_stride = nc_dec2_w_ring_stride(k_tiles, wfmt);
    uint32_t slot_rd_target[4]{};
    while (w_landed < my_strips) {
        const uint32_t eff_max_inf = (w_landed == 0u) ? 1u : w_slots;
        while (w_issued < my_strips && (w_issued - w_landed) < eff_max_inf && (w_issued - m.w_free) < w_slots) {
            const uint32_t global_s = my_s[w_issued];
            const uint32_t ch = global_s & 7u;
            const uint32_t ch_slot = global_s >> 3;
            const uint32_t slot = w_issued & w_mask;
            noc0_read_chunked(c.dram_noc0[ch], w_dram_base + ch_slot * strip_b, NC_DEC2_W_RING_ADDR + slot * w_stride,
                              strip_b, slot, vc, rd_issued);
            slot_rd_target[slot] = rd_issued;
            ++w_issued;
        }
        while (w_landed < w_issued) {
            const uint32_t lslot = w_landed & w_mask;
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lslot]) < 0 || !noc_id_idle(kNoc0, lslot)) {
                break;
            }
            ++w_landed;
            m.w_ready = w_landed;
            FENCE();
        }
    }
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
}

// 2-Stage Row-Sharded Gather for GDP wo (192 strips, K=384, m_rows in [8..32], nc >= m_rows):
//   Stage A: Each strip scatters staggered 32B/row into Aggregator Core `mr` (0..m_rows-1; Core 0 writes directly into
//            wo_dst_addr!), overlapping Strip-0 scatter behind Strip-1 FPU -> 32x less NOC1 incast!
//   Stage B: After 1 sync_chip(), Cores 1..m_rows-1 push ONE contiguous 6,144 B burst + epoch flag to Core 0 (ZERO 2nd barrier!).
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_wo_row_gather(uint32_t w_dram_base, uint32_t wfmt,
                                                                         uint32_t m_rows, uint32_t wo_dst_addr,
                                                                         uint32_t gdp_ep, bool quad_hub_out = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t k_tiles = 384u >> 4; // 24
    const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t rg = (m_rows + 7u) >> 3;
    const uint32_t my_strips = (rank < 192u) ? (1u + (191u - rank) / nc) : 0u;
    const uint32_t q_rows = (m_rows + 3u) >> 2;
    const uint32_t q_bytes = q_rows * 6144u;
    const uint32_t q_slot = NC_DEC_SCRATCH_ADDR + c.chip_rank * q_bytes;
    g_wring_pref_base = 0u;

    if (my_strips > 0u) {
        setup_mvmul_cfg(wfmt, m_rows);
        volatile NcDecMailbox &m = mb();
        m.cmd = NC_WCMD_MVMUL;
        m.num_strips = my_strips;
        m.k_tiles = k_tiles;
        m.wfmt = wfmt;
        m.m_rows = m_rows;
        m.row_groups = rg;
        m.x_grp_bytes = k_tiles * 256u;
        m.out_mode = 0u;
        m.act_mode = 3u;
        m.chip_vocab_base = 0u;
        m.top64_nc_done = 0u;
        m.dst_dram_base = wo_dst_addr;
        m.dst_dram_stride = rg * 512u;
        m.strip_id_base = rank;
        m.num_cores = nc;
        m.core_rank = rank;
        m.vc = vc;
        m.rot = 0u;
        m.w_ready = 0u;
        m.w_free = 0u;
        m.out_ready = 0u;
        m.out_free = 0u;
        FENCE();

        const uint32_t seq = ++g_worker_seq;
        m.go = seq;
        FENCE();

        uint32_t w_issued = 0u;
        uint32_t w_landed = 0u;
        uint32_t out_done = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        const uint32_t w_slots = nc_dec2_w_ring_slots(k_tiles, wfmt); // 4
        const uint32_t w_mask = w_slots - 1u;
        const uint32_t w_stride = nc_dec2_w_ring_stride(k_tiles, wfmt);
        const uint32_t mr0 = rank % m_rows;
        uint32_t slot_rd_target[4]{};

        auto drain_wo_strip = [&]() {
            const uint32_t slot = out_done & (NC_DEC2_OUT_RING_SLOTS - 1u);
            const uint32_t out_base = NC_DEC2_OUT_RING_ADDR + slot * NC_DEC2_OUT_RING_STRIDE;
            const uint32_t global_s = rank + out_done * nc;
            const uint32_t col_off_b = global_s * 32u;
            if (quad_hub_out) {
                // Direct 4-hub scatter (eliminates Stage B 6KiB copy + 2-hop flag polling completely!)
                // Stagger inner quadrant loop across hubs + outer row loop so all 4 hubs stay 100% evenly loaded!
                uint32_t lr = rank % q_rows;
                for (uint32_t li = 0u; li < q_rows; ++li) {
                    const uint32_t lr_off = q_slot + lr * 6144u + col_off_b;
                    for (uint32_t qi = 0u; qi < 4u; ++qi) {
                        const uint32_t q = (qi + rank) & 3u;
                        const uint32_t hub_r = q * q_rows;
                        const uint32_t mr = hub_r + lr;
                        if (mr >= m_rows) {
                            continue;
                        }
                        if (hub_r == rank) {
                            gdp_copy_u32(lr_off, out_base + mr * 32u, 8u);
                        } else {
                            gdp_noc1_write_fast(c.all_coords[hub_r], lr_off, out_base + mr * 32u, 32u, vc, wr_issued);
                        }
                    }
                    if (++lr == q_rows) {
                        lr = 0u;
                    }
                }
            } else {
                uint32_t mr = mr0;
                for (uint32_t i = 0u; i < m_rows; ++i) {
                    const uint32_t dst_a = ((mr == 0u) ? wo_dst_addr : NC_DEC_SCRATCH_ADDR) + col_off_b;
                    if (mr == rank) {
                        gdp_copy_u32(dst_a, out_base + mr * 32u, 8u);
                    } else {
                        gdp_noc1_write_fast(c.all_coords[mr], dst_a, out_base + mr * 32u, 32u, vc, wr_issued);
                    }
                    if (++mr == m_rows) {
                        mr = 0u;
                    }
                }
            }
            ++out_done;
            // my_strips <= 2 < NC_DEC2_OUT_RING_SLOTS (4), so Slot 0 is never overwritten while writes are in flight!
            m.out_free = out_done;
            FENCE();
        };

        while (w_landed < my_strips || out_done < my_strips) {
            while (w_issued < my_strips && (w_issued - w_landed) < w_slots && (w_issued - m.w_free) < w_slots) {
                const uint32_t global_s = rank + w_issued * nc;
                const uint32_t ch = global_s & 7u;
                const uint32_t ch_slot = global_s >> 3;
                const uint32_t slot = w_issued & w_mask;
                noc0_read_chunked(c.dram_noc0[ch], w_dram_base + ch_slot * strip_b,
                                  NC_DEC2_W_RING_ADDR + slot * w_stride, strip_b, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
            }
            while (w_landed < w_issued) {
                const uint32_t lslot = w_landed & w_mask;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lslot]) < 0 || !noc_id_idle(kNoc0, lslot)) {
                    break;
                }
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                drain_wo_strip();
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) {
                FENCE();
            }
        }
        gdp_noc1_drain(wr_issued);
    }

    sync_chip();
    if (quad_hub_out) {
        return;
    }

    // Stage B (!quad_hub_out, e.g. M == 8 leave_ag_in_y_l1): contiguous 6,144 B bursts into Core 0 (ZERO 2nd sync_chip!).
    if (rank >= 1u && rank < m_rows) {
        uint32_t wr_b = PHYS_RD32(kNoc1WrAck);
        gdp_noc1_write_fast(c.lead_noc1_coord, wo_dst_addr + rank * 6144u, NC_DEC_SCRATCH_ADDR, 6144u, vc, wr_b);
        gdp_noc1_write_fast(c.lead_noc1_coord, kGdpFlagWoRow + rank * 16u, kGdpFlagOne, 4u, vc, wr_b);
        gdp_noc1_drain(wr_b);
    } else if (rank == 0u) {
        const volatile uint32_t *wf = (const volatile uint32_t *)kGdpFlagWoRow;
        for (uint32_t r = 1u; r < m_rows; ++r) {
            while (wf[r * 4u] != gdp_ep) {
                FENCE();
            }
        }
        FENCE();
    }
}

// Tiny -O2 hot helpers for GDP Conv1D, SSM, and ONORM (keeps run_gdp_mixer lean at -Os <= 0x2C000).
[[gnu::noinline, gnu::optimize("O2")]] static void gdp_conv_prep_win_o2(
    uint32_t slot_addr, uint32_t raw_base, bool l1_fast, uint32_t au_beg, uint32_t au_end, const uint32_t *u_cnt,
    const uint32_t *u_in_off, const uint8_t u_toks[NC_MAX_BATCH][32u]) {
    for (uint32_t au = au_beg; au < au_end; ++au) {
        const uint32_t r_u = u_cnt[au];
        const uint32_t u_dst = slot_addr + (u_in_off[au] + 3u) * 128u;
        for (uint32_t k = 0u; k < r_u; ++k) {
            const uint32_t m = u_toks[au][k];
            auto *dst = (uint32_t *)(u_dst + k * 128u);
            if (l1_fast) {
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const auto *src = (const uint32_t *)(raw_base + sub * 1024u + m * 32u);
                    uint32_t *d = dst + sub * 8u;
                    const uint32_t v0 = src[0];
                    const uint32_t v1 = src[1];
                    const uint32_t v2 = src[2];
                    const uint32_t v3 = src[3];
                    d[0] = v0;
                    d[1] = v1;
                    d[2] = v2;
                    d[3] = v3;
                    const uint32_t v4 = src[4];
                    const uint32_t v5 = src[5];
                    const uint32_t v6 = src[6];
                    const uint32_t v7 = src[7];
                    d[4] = v4;
                    d[5] = v5;
                    d[6] = v6;
                    d[7] = v7;
                }
            } else {
                const auto *src = (const uint32_t *)(raw_base + m * 128u);
                for (uint32_t w = 0u; w < 32u; w += 4u) {
                    const uint32_t v0 = src[w];
                    const uint32_t v1 = src[w + 1u];
                    const uint32_t v2 = src[w + 2u];
                    const uint32_t v3 = src[w + 3u];
                    dst[w] = v0;
                    dst[w + 1u] = v1;
                    dst[w + 2u] = v2;
                    dst[w + 3u] = v3;
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void gdp_unpack_ssm_o_o2(const uint16_t *op, uint16_t *odst,
                                                                       uint32_t wt_d, uint32_t nv) {
    const uint32_t o_u16_per_tok = (nv <= 8u) ? 64u : 128u;
    const uint32_t ng = nv >> 2;
    for (uint32_t t = 0u; t < wt_d; ++t) {
        const uint16_t *ot = op + t * o_u16_per_tok;
        uint16_t *dt = odst + t * nv;
        for (uint32_t g0 = 0u; g0 < ng; ++g0) {
            const uint16_t *rg = ot + (g0 >> 1) * 64u + (g0 & 1u);
            dt[g0 * 4u + 0u] = rg[0u];
            dt[g0 * 4u + 1u] = rg[16u];
            dt[g0 * 4u + 2u] = rg[32u];
            dt[g0 * 4u + 3u] = rg[48u];
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void gdp_swap_v_sub_o2(uint32_t l_in, uint32_t r_u) {
    for (uint32_t hh = 0u; hh < 3u; ++hh) {
        const uint32_t base_v = l_in + 0x8200u + hh * 2048u;
        for (uint32_t t = 0u; t < r_u; ++t) {
            auto *va = (uint32_t *)(base_v + t * 128u + 64u);
            auto *vb = (uint32_t *)(base_v + t * 128u + 96u);
            for (uint32_t w = 0u; w < 8u; w += 2u) {
                const uint32_t a0 = va[w];
                const uint32_t a1 = va[w + 1u];
                const uint32_t b0 = vb[w];
                const uint32_t b1 = vb[w + 1u];
                va[w] = b0;
                va[w + 1u] = b1;
                vb[w] = a0;
                vb[w + 1u] = a1;
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void gdp_onorm_gather_o_o2(uint32_t l_o, uint32_t slice_o_stride,
                                                                         uint32_t slices_per_head, uint32_t r_u,
                                                                         uint32_t nv_words) {
    const uint32_t nv_bytes = nv_words << 2;
    for (uint32_t sg = 0u; sg < slices_per_head; ++sg) {
        const uint32_t src_sg = kGdpL1SsmO + sg * slice_o_stride;
        for (uint32_t k = 0u; k < r_u; ++k) {
            const auto *src = (const uint32_t *)(src_sg + k * nv_bytes);
            auto *dst = (uint32_t *)(l_o + k * 128u + sg * nv_bytes);
            for (uint32_t w = 0u; w < nv_words; w += 2u) {
                const uint32_t v0 = src[w];
                const uint32_t v1 = src[w + 1u];
                dst[w] = v0;
                dst[w + 1u] = v1;
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void gdp_onorm_pack_run_o2(uint32_t pk, uint32_t l_y, uint32_t k0,
                                                                         uint32_t sub, uint32_t run) {
    for (uint32_t j = 0u; j < run; ++j) {
        const auto *src = (const uint32_t *)(l_y + (k0 + j) * 128u + sub * 32u);
        auto *dst = (uint32_t *)(pk + j * 32u);
        const uint32_t v0 = src[0];
        const uint32_t v1 = src[1];
        const uint32_t v2 = src[2];
        const uint32_t v3 = src[3];
        dst[0] = v0;
        dst[1] = v1;
        dst[2] = v2;
        dst[3] = v3;
        const uint32_t v4 = src[4];
        const uint32_t v5 = src[5];
        const uint32_t v6 = src[6];
        const uint32_t v7 = src[7];
        dst[4] = v4;
        dst[5] = v5;
        dst[6] = v6;
        dst[7] = v7;
    }
}

// Overlapped Step 2: 6-core K-split (rank 67..69 = w_decay [p=0..2], rank 70..72 = w_beta [p=0..2], 64 K-tiles/core!)
// When direct_ssm_db (fuse_qk_in_ssm): rank 67 & 70 share of0/of1 across ALL 6 cores (rank 67+h owns head h=0..5),
// run NC_WCMD_GDP_DB_ACT ONCE per head (eliminating redundant d/beta SFPU on 96 SSM cores!), and push 512 B directly!
[[gnu::noinline, gnu::optimize("Os")]] static void gdp_run_db_l1(
    uint32_t gi, uint32_t m_rows, uint32_t t_chunks, bool qk_per_user, uint32_t n_act, const uint32_t *u_cnt,
    const uint8_t u_toks[NC_MAX_BATCH][32u], uint32_t vc, bool gdp_lockfree, bool direct_ssm_db, bool use_dual_sub,
    bool b1_early_ssm, uint32_t slices_per_head, uint32_t n_slices, uint32_t gdp_ep) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t h_mine = rank - 67u; // 0..5
    const uint32_t s = (h_mine >= 3u) ? 1u : 0u;
    const uint32_t p = h_mine - s * 3u;
    const uint32_t lead_r = 67u + s * 3u; // 67 (w_decay) or 70 (w_beta)
    const bool row1 = (kDecModeB1 && m_rows == 1u);
    const uint32_t n_grp = row1 ? 1u : ((m_rows + 7u) >> 3);
    const uint32_t l_w = NC_DEC_SCRATCH_ADDR + 0x00000u;     // 32 KiB (64 K-tiles)
    const uint32_t l_o = NC_DEC_SCRATCH_ADDR + 0x18000u;     //  6 KiB (3 x 2 KiB partials)
    const uint32_t l_of0 = NC_DEC_SCRATCH_ADDR + 0x1A000u;   //  2 KiB (of0 copy on rank 68..72)
    const uint32_t l_of1 = NC_DEC_SCRATCH_ADDR + 0x1A800u;   //  2 KiB (of1 copy on rank 71..72)
    const uint32_t l_pkt_db = NC_DEC_SCRATCH_ADDR + 0x1B000u; // 8 x 512 B = 4 KiB (direct_ssm_db)
    const uint32_t l_pack = NC_DEC_SCRATCH_ADDR + 0x1A000u;  // 8 KiB (legacy !direct_ssm_db fallback)

    // Pull ONLY 1 x 32 KiB chunk from pinned peer L1 core (ZERO DRAM!)
    const uint32_t cid = (gi * 2u + s) * 3u + p;
    const uint32_t owner = 1u + (cid % 96u);
    const uint32_t src_addr = kGdpPinWdbL1 + ((cid >= 96u) ? 0x8000u : 0u);
    if (owner == rank) {
        gdp_copy_u32(l_w, src_addr, 8192u);
    } else {
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        noc0_read_chunked(c.all_coords[owner], src_addr, l_w, 32768u, 8u, vc, rd_t);
        gdp_noc0_drain(rd_t);
    }

    volatile NcGdpOpDesc &d = gdp_op_desc();
    d.p0 = ((p * 64u) << 16) | 64u;
    d.p1 = n_grp;
    d.p2 = row1 ? 1u : 0u;
    d.p3 = ((NC_DIM >> 4) << 16) | 1u;
    d.addr0 = l_w;
    d.addr1 = NC_DEC_X_ACT_ADDR;
    d.addr2 = l_o;
    dec_wait_gdp_op(dec_launch_gdp_op(NC_WCMD_GDP_DB));

    if (p != 0u) {
        const uint32_t part_b = n_grp * (row1 ? 64u : 512u);
        uint32_t wr_p = PHYS_RD32(kNoc1WrAck);
        gdp_noc1_write_fast(c.all_coords[lead_r], l_o + p * 0x800u, l_o, part_b, vc, wr_p);
        gdp_noc1_write_fast(c.all_coords[lead_r], kGdpFlagDbArr + (p - 1u) * 16u, kGdpFlagOne, 4u, vc, wr_p);
        gdp_noc1_drain(wr_p);
        if (!direct_ssm_db) {
            return;
        }
    } else {
        // Lead core (rank 67 or 70): wait for p=1,2 partials (static-VC FIFO), sum 3 partials!
        const volatile uint32_t *da = (const volatile uint32_t *)kGdpFlagDbArr;
        while (da[0] != gdp_ep || da[4] != gdp_ep) {
            FENCE();
        }
        FENCE();
        auto *of = (float *)l_o;
        const auto *p1 = (const float *)(l_o + 0x0800u);
        const auto *p2 = (const float *)(l_o + 0x1000u);
        const uint32_t n_f = m_rows * 16u;
        for (uint32_t i = 0u; i < n_f; ++i) {
            of[i] = of[i] + p1[i] + p2[i];
        }
        FENCE();
        if (direct_ssm_db) {
            const uint32_t of_b = m_rows * 64u;
            uint32_t wr_h = PHYS_RD32(kNoc1WrAck);
            if (s == 0u) {
                for (uint32_t dst_r = 68u; dst_r <= 72u; ++dst_r) {
                    gdp_noc1_write_fast(c.all_coords[dst_r], l_of0, l_o, of_b, vc, wr_h);
                    gdp_noc1_write_fast(c.all_coords[dst_r], kGdpFlagDbHead + 0u, kGdpFlagOne, 4u, vc, wr_h);
                }
            } else {
                for (uint32_t dst_r = 71u; dst_r <= 72u; ++dst_r) {
                    gdp_noc1_write_fast(c.all_coords[dst_r], l_of1, l_o, of_b, vc, wr_h);
                    gdp_noc1_write_fast(c.all_coords[dst_r], kGdpFlagDbHead + 16u, kGdpFlagOne, 4u, vc, wr_h);
                }
            }
            gdp_noc1_drain(wr_h);
        }
    }

    if (direct_ssm_db) {
        const volatile uint32_t *dh = (const volatile uint32_t *)kGdpFlagDbHead;
        if (h_mine != 0u) {
            while (dh[0] != gdp_ep) {
                FENCE();
            }
        }
        if (h_mine >= 4u) {
            while (dh[4] != gdp_ep) {
                FENCE();
            }
        }
        FENCE();
        const auto *of0 = (const float *)((h_mine == 0u) ? l_o : l_of0);
        const auto *of1 = (const float *)((h_mine == 3u) ? l_o : l_of1);
        const uint32_t neg_a_bits = *(const uint32_t *)(kGdpPinNegExpAL1 + gi * 64u + h_mine * 4u);
        const uint32_t dt_b_bits = *(const uint32_t *)(kGdpPinDtBiasL1 + gi * 64u + h_mine * 4u);

        // Pack all n_act users' raw [dec(16), 0(48), beta0..2(48), 0(16)] at 512 B stride and activate ONCE on 6 cores!
        for (uint32_t au = 0u; au < n_act; ++au) {
            const uint32_t r_u = u_cnt[au];
            const uint32_t pkt_a = l_pkt_db + au * 512u;
            auto *pf = (float *)pkt_a;
            auto *pu = (uint32_t *)pkt_a;
            for (uint32_t t = 0u; t < 16u; ++t) {
                pf[t] = (t < r_u) ? of0[uint32_t(u_toks[au][t]) * 16u + h_mine] : 0.0f;
            }
            for (uint32_t i = 16u; i < 64u; ++i) {
                pu[i] = 0u;
            }
            for (uint32_t hh = 0u; hh < 3u; ++hh) {
                const uint32_t gr = 6u + h_mine * 3u + hh;
                const float *sb = (gr < 16u) ? of0 : of1;
                const uint32_t lr = (gr < 16u) ? gr : (gr - 16u);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    pf[64u + hh * 16u + t] = (t < r_u) ? sb[uint32_t(u_toks[au][t]) * 16u + lr] : 0.0f;
                }
            }
            for (uint32_t i = 112u; i < 128u; ++i) {
                pu[i] = 0u;
            }
        }
        FENCE();
        d.p0 = n_act;
        d.p1 = neg_a_bits;
        d.p2 = dt_b_bits;
        d.addr0 = l_pkt_db;
        dec_wait_gdp_op(dec_launch_gdp_op(NC_WCMD_GDP_DB_ACT));
        FENCE();

        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        auto push_db_ssm = [&](uint32_t dst_r, uint32_t pkt_a) {
            if (dst_r == rank) {
                gdp_copy_u32(kGdpL1Pkt + 0x8000u, pkt_a, 128u);
                FENCE();
                *(volatile uint32_t *)kGdpFlagQkDone = gdp_ep;
            } else {
                gdp_noc1_write_fast(c.all_coords[dst_r], kGdpL1Pkt + 0x8000u, pkt_a, 512u, vc, wr_issued);
                gdp_noc1_write_fast(c.all_coords[dst_r], kGdpFlagQkDone, kGdpFlagOne, 4u, vc, wr_issued);
            }
        };
        for (uint32_t au = 0u; au < n_act; ++au) {
            const uint32_t pkt_a = l_pkt_db + au * 512u;
            if (use_dual_sub) {
                for (uint32_t dsub = 0u; dsub < 2u; ++dsub) {
                    push_db_ssm(gdp_ssm_rank_for_job(au * 12u + h_mine * 2u + dsub, nc, false), pkt_a);
                }
            } else {
                for (uint32_t sg = 0u; sg < slices_per_head; ++sg) {
                    push_db_ssm(gdp_ssm_rank_for_job(au * n_slices + h_mine * slices_per_head + sg, nc, b1_early_ssm),
                                pkt_a);
                }
            }
        }
        gdp_noc1_drain(wr_issued);
        return;
    }

    // Legacy !direct_ssm_db fallback (e.g., max_u_cnt > 4 or spec_verify_mode == 1)
    const auto *of = (const float *)l_o;
    const uint32_t n_rows_s = (s == 0u) ? 16u : 8u;
    const uint32_t h_beg = (s == 0u) ? 0u : 3u;
    const uint32_t db_flag_addr = kGdpFlagQkArr + (8u + s) * 16u;
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    if (qk_per_user) {
        for (uint32_t au = 0u; au < n_act; ++au) {
            const uint32_t r_u = u_cnt[au];
            for (uint32_t lr = 0u; lr < n_rows_s; ++lr) {
                const uint32_t gr = s * 16u + lr;
                uint32_t h = gr;
                uint32_t dst_off = 0u;
                if (gr >= 6u) {
                    const uint32_t bidx = gr - 6u;
                    h = bidx / 3u;
                    const uint32_t hh = bidx - h * 3u;
                    dst_off = 0x100u + hh * 64u;
                }
                const uint32_t slot_l1 = l_pack + (lr * n_act + au) * 64u;
                auto *rf = (float *)slot_l1;
                for (uint32_t t = 0u; t < 16u; ++t) {
                    rf[t] = (t < r_u) ? of[uint32_t(u_toks[au][t]) * 16u + lr] : 0.0f;
                }
                FENCE();
                const uint32_t qk_rank = gdp_onorm_rank(au, h, nc);
                if (qk_rank == rank) {
                    gdp_copy_u32(kGdpL1Db + dst_off, slot_l1, 16u);
                } else {
                    gdp_noc1_write_fast(c.all_coords[qk_rank], kGdpL1Db + dst_off, slot_l1, 64u, vc, wr_issued);
                }
            }
            if (gdp_lockfree) {
                for (uint32_t h = h_beg; h < 6u; ++h) {
                    const uint32_t qk_rank = gdp_onorm_rank(au, h, nc);
                    if (qk_rank == rank) {
                        FENCE();
                        *(volatile uint32_t *)db_flag_addr = gdp_ep;
                    } else {
                        gdp_noc1_write_fast(c.all_coords[qk_rank], db_flag_addr, kGdpFlagOne, 4u, vc, wr_issued);
                    }
                }
            }
        }
    } else {
        for (uint32_t lr = 0u; lr < n_rows_s; ++lr) {
            const uint32_t gr = s * 16u + lr;
            uint32_t h = gr;
            uint32_t dst_off = 0u;
            if (gr >= 6u) {
                const uint32_t bidx = gr - 6u;
                h = bidx / 3u;
                const uint32_t hh = bidx - h * 3u;
                dst_off = 0x100u + hh * 64u;
            }
            for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
                const uint32_t t0 = tc << 4;
                const uint32_t nt = (t0 + 16u <= m_rows) ? 16u : (m_rows - t0);
                const uint32_t slot_l1 = l_pack + (lr * 2u + tc) * 64u;
                auto *rf = (float *)slot_l1;
                for (uint32_t t = 0u; t < 16u; ++t) {
                    rf[t] = (t < nt) ? of[(t0 + t) * 16u + lr] : 0.0f;
                }
                FENCE();
                const uint32_t qk_rank = 67u + h * t_chunks + tc;
                if (qk_rank == rank) {
                    gdp_copy_u32(kGdpL1Db + dst_off, slot_l1, 16u);
                } else {
                    gdp_noc1_write_fast(c.all_coords[qk_rank], kGdpL1Db + dst_off, slot_l1, 64u, vc, wr_issued);
                }
            }
        }
        if (gdp_lockfree) {
            for (uint32_t h = h_beg; h < 6u; ++h) {
                const uint32_t qk_rank = 67u + h;
                if (qk_rank == rank) {
                    FENCE();
                    *(volatile uint32_t *)db_flag_addr = gdp_ep;
                } else {
                    gdp_noc1_write_fast(c.all_coords[qk_rank], db_flag_addr, kGdpFlagOne, 4u, vc, wr_issued);
                }
            }
        }
    }
    gdp_noc1_drain(wr_issued);
}

// On entry: x_mixer [m_rows, 3072] is ALREADY tiled in X_ACT_L1!
// On exit: Lead Core `NC_DEC_SCRATCH_ADDR` (or `NC_DEC_Y_L1_ADDR` if leave_ag_in_y_l1) holds u_mixer [m_rows, 3072] BF16!
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_mixer(const NcLayerDesc &ld, const NcBlockMetaHdr &mh,
                                                                 const NcDecCmd &cmd, bool leave_ag_in_y_l1 = false,
                                                                 bool defer_ar = false, bool /*strip_major_arg*/ = false,
                                                                 bool quad_hub_out = false) {
    constexpr bool strip_major = false;
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t m_rows = cmd.m_rows;
    NC_DEC_ASSUME_M(m_rows);
    const uint32_t scr_base = c.scratch_dram_addr;
    const uint32_t vc = rank & 3u;
    const uint32_t gi = ld.sub_idx;
#ifdef NC_DEC_MODE_B1
    const bool l1_fast = (nc >= 97u && m_rows <= 32u && g_gdp_pin_valid);
#else
    constexpr bool l1_fast = true;
#endif

    // Legacy DRAM ch0 scratch layout (used ONLY when !l1_fast, e.g. ttsim nc < 97):
    const uint32_t qkv_dram = scr_base + kScrBufB;
    const uint32_t conv_out_dram = scr_base + kScrTmpVec + 0x00000u;
    const uint32_t db_dram = scr_base + kScrTmpVec + 0x44000u;
    const uint32_t qknorm_dram = scr_base + kScrTmpVec + 0x48000u;
    const uint32_t ssm_o_dram = scr_base + kScrTmpVec + 0xAC000u;
    const uint32_t y_dram = scr_base + kScrTmpVec + 0xE0000u;

    // Build active user token lists FIRST (tiny L1-only scan) so Step 1 QKV knows gdp_lockfree & schedule!
    uint32_t n_act = 0u;
    uint32_t max_u_cnt = 0u;
    uint32_t act_u[NC_MAX_BATCH];
    uint32_t u_cnt[NC_MAX_BATCH];
    uint32_t u_off[NC_MAX_BATCH];
    uint8_t u_toks[NC_MAX_BATCH][32u];
    uint32_t cur_off = 0u;
    for (uint32_t u = 0u; u < cmd.batch_size; ++u) {
        uint32_t cnt = 0u;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            if (cmd.tok_user[m] == u) {
                u_toks[n_act][cnt++] = uint8_t(m);
            }
        }
        if (cnt > 0u) {
            act_u[n_act] = u;
            u_cnt[n_act] = cnt;
            u_off[n_act] = cur_off;
            cur_off += cnt;
            if (cnt > max_u_cnt) {
                max_u_cnt = cnt;
            }
            ++n_act;
        }
    }
    const uint32_t t_chunks = (m_rows + 15u) >> 4;
    const bool qk_per_user = (l1_fast && n_act > 1u && max_u_cnt <= 16u && cmd.spec_verify_mode != 1u);
    const bool single_contig = (n_act == 1u && u_cnt[0] == m_rows && m_rows <= 16u);
    const bool direct_all =
        (l1_fast && (qk_per_user || single_contig) && max_u_cnt <= 16u && cmd.spec_verify_mode != 1u);
#ifdef NC_DEC_MODE_B1
    if (n_act > 4u || max_u_cnt > 4u) {
        __builtin_unreachable();
    }
    const bool b1_fuse_ssm = (direct_all && single_contig && max_u_cnt <= 4u && nc >= 97u);
    const uint32_t nv = b1_fuse_ssm ? ((nc >= 120u && max_u_cnt >= 3u) ? 4u : ((nc >= 115u) ? 8u : 16u))
                                    : ((n_act <= 1u) ? 4u : ((n_act == 2u) ? 8u : 16u));
    const uint32_t slices_per_head = (nv == 4u) ? 16u : ((nv == 8u) ? 8u : 4u);
    const uint32_t n_slices = 6u * slices_per_head;
    const uint32_t slice_o_stride = nv * 64u;
    const uint32_t total_ssm_raw = n_act * n_slices;
    constexpr bool use_dual_sub = false;
    const uint32_t total_ssm_jobs = total_ssm_raw;
    const bool gdp_lockfree = (direct_all && n_act > 0u && total_ssm_jobs <= nc);
    const bool fuse_qk_in_ssm = (gdp_lockfree && max_u_cnt <= 4u && n_act <= 8u);
    const bool b1_early_ssm = (fuse_qk_in_ssm && b1_fuse_ssm && nc >= 120u);
    constexpr bool onorm_split_dual = false;
#else
    const uint32_t nv = (n_act <= 1u) ? 4u : ((n_act == 2u) ? 8u : 16u);
    const uint32_t slices_per_head = (nv == 4u) ? 16u : ((nv == 8u) ? 8u : 4u);
    const uint32_t n_slices = 6u * slices_per_head;
    const uint32_t slice_o_stride = nv * 64u;
    const uint32_t total_ssm_raw = n_act * n_slices;
    const bool use_dual_sub = (direct_all && nv == 16u && total_ssm_raw > nc && nc >= n_act * 12u);
    const uint32_t total_ssm_jobs = use_dual_sub ? (n_act * 12u) : total_ssm_raw;
    const bool gdp_lockfree = (direct_all && n_act > 0u && total_ssm_jobs <= nc);
    const bool fuse_qk_in_ssm = (gdp_lockfree && max_u_cnt <= 4u && n_act <= 8u);
    constexpr bool b1_early_ssm = false;
    const bool onorm_split_dual = (use_dual_sub && fuse_qk_in_ssm && nc >= 115u && n_act >= 6u);
#endif
    const uint32_t my_ssm_job =
        gdp_lockfree ? gdp_ssm_job_for_rank(rank, nc, total_ssm_jobs, b1_early_ssm) : 0xFFFFFFFFu;
    constexpr uint32_t kGdpL1SsmDb = kGdpL1Pkt + 0x8000u; // 528 B (512 B raw dec/beta + 8 B {neg_exp_a, dt_bias})

    // Monotonic unique-tag GDP epoch (0x6Dxxxxxx; disjoint from DSA/MQA epochs < 100!).
    // Cold-boot (or 16.7M-layer wrap) clears all GDP flags ONCE collectively; normal layers need ZERO flag clearing!
    uint32_t gdp_ep = 1u;
    if (l1_fast) {
        uint32_t ep_raw = g_gdp_epoch + 1u;
        if (g_gdp_epoch == 0u || (ep_raw & 0x00FFFFFFu) == 0u) {
            for (uint32_t i = 0u; i < 72u; ++i) {
                *(volatile uint32_t *)(kGdpFlagQkArr + i * 16u) = 0u;
            }
            FENCE();
            sync_chip();
            ep_raw = 1u;
        }
        g_gdp_epoch = ep_raw;
        gdp_ep = 0x6D000000u | ep_raw;
        *(volatile uint32_t *)kGdpFlagOne = gdp_ep;
        FENCE();
    }

    // Step 1: 5-RISC lockstep QKV+Gate projection (288 strips/chip = 4608 cols, K=3072)
    // On l1_fast && gdp_lockfree: ZERO Step-1 sync_chip()! On 120c, rank 1..72 exit after 2 strips and overlap
    // Conv1D + DB (+ B1 SSM!) directly behind Pass-2 V strips {216..263} on {73..119, 0}!
    const uint32_t t_g0 = wall_clock();
    const bool db_at_t0 = (l1_fast && gdp_lockfree && fuse_qk_in_ssm && nc == 120u && n_act > 0u);
    if (l1_fast) {
        run_gdp_qkv_l1_fast(ld.mixer_qkv_addr, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_QKV), m_rows, db_at_t0);
        if (!gdp_lockfree) {
            sync_chip();
        }
    } else {
        run_mvmul_strips(ld.mixer_qkv_addr, 288u, NC_DIM >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_QKV), m_rows, 0u,
                         OutSink::DramCh0Bf16, qkv_dram, 4608u);
    }
    nc_prof_add(rank, 0u, wall_clock() - t_g0);
    const uint32_t t_g1 = wall_clock();

    // Record per-user final verify dst_slot[r_u - 1] ONCE on gi==0 (Core 0 -> DRAM ch0 64 B!)
    // so run_commit_spec_gdp_replay can reconstruct exact conv_state for ANY slot layout (stride-8 ring or stride-1).
    if (cmd.spec_verify_mode == 2u && gi == 0u && rank == 0u && n_act > 0u) {
        auto *fmeta = (uint32_t *)(NC_DEC_SCRATCH_ADDR + 0x1FC00u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            fmeta[i] = 0xFFFFFFFFu;
        }
        for (uint32_t au = 0u; au < n_act; ++au) {
            const uint32_t u = act_u[au];
            const uint32_t r_u = u_cnt[au];
            if (r_u > 1u && r_u <= 4u) {
                fmeta[u] = (cmd.gdp_dst_slot[u][r_u - 1u] != 0u) ? (uint32_t(cmd.gdp_dst_slot[u][r_u - 1u]) - 1u)
                                                                 : (u + NC_MAX_BATCH);
            }
        }
        FENCE();
        noc1_write_sync(c.dram_noc1[0], c.pf_scratch_dram_addr + kDecScr8GdpConvMeta, NC_DEC_SCRATCH_ADDR + 0x1FC00u,
                        64u, vc);
    }

    // Step 2 + Step 3:
    //   l1_fast: 6-core K-split DB (direct 6-head push to SSM!) on rank 67..72 IN PARALLEL with 66-core conv1d on 1..66!
    //   legacy:  sequential DB -> sync_chip -> conv1d -> sync_chip
    if (!l1_fast) {
        const bool row1 = (kDecModeB1 && m_rows == 1u);
        const uint32_t n_grp = row1 ? 1u : ((m_rows + 7u) >> 3);
        const uint32_t l_w = NC_DEC_SCRATCH_ADDR + 0x00000u;
        const uint32_t l_o = NC_DEC_SCRATCH_ADDR + 0x20000u;
        const uint32_t l_res = NC_DEC_SCRATCH_ADDR + 0x22000u;
        for (uint32_t s = rank; s < 2u; s += nc) {
            const uint32_t w_off = (s == 0u) ? mh.off_gdp_w_decay : mh.off_gdp_w_beta;
            noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + w_off, l_w, (NC_DIM >> 4) * 512u);
            volatile NcGdpOpDesc &d = gdp_op_desc();
            d.p0 = NC_DIM >> 4;
            d.p1 = n_grp;
            d.p2 = row1 ? 1u : 0u;
            d.p3 = 1u;
            d.addr0 = l_w;
            d.addr1 = NC_DEC_X_ACT_ADDR;
            d.addr2 = l_o;
            dec_wait_gdp_op(dec_launch_gdp_op(NC_WCMD_GDP_DB));

            const uint32_t n_rows_s = (s == 0u) ? 16u : 8u;
            const auto *of = (const float *)l_o;
            auto *rf = (float *)l_res;
            for (uint32_t lr = 0u; lr < n_rows_s; ++lr) {
                float *dst_r = rf + lr * 32u;
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    dst_r[m] = of[m * 16u + lr];
                }
                for (uint32_t m = m_rows; m < 32u; ++m) {
                    dst_r[m] = 0.0f;
                }
            }
            FENCE();
            noc1_write_sync(c.dram_noc1[0], db_dram + s * 16u * 128u, l_res, n_rows_s * 128u, vc);
        }
        sync_chip();
    }

    auto read_ssm_state = [&](uint32_t h_s, uint32_t dv0_s, uint32_t slot_s, uint32_t dst_l1_s, uint32_t n_sl4,
                              uint32_t &rd_i) __attribute__((noinline, optimize("Os"))) {
        for (uint32_t k = 0u; k < n_sl4; ++k) {
            const uint32_t sl4 = h_s * 16u + (dv0_s >> 2) + k;
            noc0_read_chunked(c.dram_noc0[sl4 & 7u],
                              ld.state_primary_addr + slot_s * ld.state_primary_stride + (sl4 >> 3) * 2048u,
                              dst_l1_s + k * 2048u, 2048u, k & 3u, vc, rd_i);
        }
    };
    auto write_ssm_state = [&](uint32_t h_s, uint32_t dv0_s, uint32_t slot_s, uint32_t src_l1_s, uint32_t n_sl4,
                               uint32_t &wr_i) __attribute__((noinline, optimize("Os"))) {
        for (uint32_t k = 0u; k < n_sl4; ++k) {
            const uint32_t sl4 = h_s * 16u + (dv0_s >> 2) + k;
            gdp_noc1_write_fast(c.dram_noc1[sl4 & 7u],
                                ld.state_primary_addr + slot_s * ld.state_primary_stride + (sl4 >> 3) * 2048u,
                                src_l1_s + k * 2048u, 2048u, vc, wr_i);
        }
    };
    auto push_ssm_o = [&](uint32_t onorm_r_s, uint32_t o_dst_s, uint32_t l_ou_s, uint32_t o_wr_b_s,
                          uint32_t o_flag_s, uint32_t &wr_i) __attribute__((noinline, optimize("Os"))) {
        if (onorm_r_s == rank) {
            gdp_copy_u32(o_dst_s, l_ou_s, o_wr_b_s >> 2);
            FENCE();
            if (o_flag_s != 0u) {
                *(volatile uint32_t *)o_flag_s = gdp_ep;
            }
        } else {
            gdp_noc1_write_fast(c.all_coords[onorm_r_s], o_dst_s, l_ou_s, o_wr_b_s, vc, wr_i);
            if (o_flag_s != 0u) {
                gdp_noc1_write_fast(c.all_coords[onorm_r_s], o_flag_s, kGdpFlagOne, 4u, vc, wr_i);
            }
        }
    };
    auto launch_fused_ssm = [&](uint32_t nv_s, uint32_t r_u_s, uint32_t dv0_s, uint32_t l_st_s, uint32_t l_in_s,
                                uint32_t l_out_s, uint32_t l_st1_s, uint32_t p5_flags)
                                __attribute__((noinline, optimize("Os"))) -> uint32_t {
        volatile NcGdpOpDesc &d = gdp_op_desc();
        d.p0 = nv_s;
        d.p1 = 1u;
        d.p2 = 16u;
        d.p3 = r_u_s;
        d.p4 = 0xA000u;
        d.p5 = 0x1000u | p5_flags;
        d.p6 = dv0_s;
        d.addr0 = l_st_s;
        d.addr1 = l_in_s;
        d.addr2 = l_out_s;
        d.addr3 = l_st1_s;
        d.qk_l1 = kGdpL1QkIn;
        d.db_l1 = kGdpL1SsmDb;
        return dec_launch_gdp_op(NC_WCMD_GDP_SSM_V2);
    };

    bool s0_prefetched = false;
    uint32_t s0_pref_rd = 0u;
    uint32_t ssm_wr_issued = 0u;
    bool has_ssm_wr = false;
    if (n_act > 0u && l1_fast && rank >= 67u && rank <= 72u) {
        gdp_run_db_l1(gi, m_rows, t_chunks, qk_per_user, n_act, u_cnt, u_toks, vc, gdp_lockfree, fuse_qk_in_ssm,
                      use_dual_sub, b1_early_ssm, slices_per_head, n_slices, gdp_ep);
    } else if (n_act > 0u && (!l1_fast || (rank >= 1u && rank <= 66u))) {
        const uint32_t l_cw_leg = NC_DEC_SCRATCH_ADDR + 0x0000u;
        const uint32_t l_raw = NC_DEC_SCRATCH_ADDR + 0x1000u;
        const uint32_t l_in = NC_DEC_SCRATCH_ADDR + 0x4000u;   // 2 x 0x2000 B (Window 0 + Window 1, <= 4 users each)
        const uint32_t l_out = NC_DEC_SCRATCH_ADDR + 0x8000u;  // 4 KiB (!direct_y fallback only)
        const uint32_t l_y = l1_fast ? kGdpL1ConvV : (NC_DEC_SCRATCH_ADDR + 0xA000u);
        const uint32_t l_cst = NC_DEC_SCRATCH_ADDR + 0x28000u; // 8 x 2 KiB = 16 KiB (disjoint from SSM l_in/l_st_chk!)

        const uint32_t n_win = (kDecModeB8 && n_act > 4u) ? 2u : 1u;
        const uint32_t n_u0 = (kDecModeB1 || n_act < 4u) ? n_act : 4u;
        const uint32_t n_u1 = n_act - n_u0;
        uint32_t u_in_off[NC_MAX_BATCH];
        uint32_t win_in_toks[2] = {0u, 0u};
        uint32_t win_out_toks[2] = {0u, 0u};
        for (uint32_t wi = 0u; wi < n_win; ++wi) {
            const uint32_t ab = wi * 4u;
            const uint32_t ae = (wi == 0u) ? n_u0 : n_act;
            uint32_t ioff = 0u;
            uint32_t ooff = 0u;
            for (uint32_t au = ab; au < ae; ++au) {
                u_in_off[au] = ioff;
                ioff += 3u + u_cnt[au];
                ooff += u_cnt[au];
            }
            win_in_toks[wi] = ioff;
            win_out_toks[wi] = ooff;
        }
        const bool direct_y = (qk_per_user || single_contig);

        const uint32_t cb_beg = l1_fast ? (rank - 1u) : rank;
        const uint32_t cb_end = l1_fast ? rank : 66u;
        const uint32_t cb_step = l1_fast ? 66u : nc;
        for (uint32_t cb = cb_beg; cb < cb_end; cb += cb_step) {
            const uint32_t conv_ch = cb & 7u;
            const uint32_t conv_off = (cb >> 3) * 512u;
            uint32_t l_cw = kGdpPinConvWL1 + gi * 1024u;
            if (!l1_fast) {
                l_cw = l_cw_leg;
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_conv_w + cb * 1024u, l_cw, 1024u, 7u,
                                  vc, rd_issued);
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    noc0_read_chunked(c.dram_noc0[0], qkv_dram + (m * 4608u + cb * 64u) * 2u, l_raw + m * 128u, 128u,
                                      7u, vc, rd_issued);
                }
                gdp_noc0_drain(rd_issued);
            }

            // Launch 2-window zero-copy GDP_CONV_V2 FIRST so TRISC0 unpacks conv_w behind conv_state DRAM reads!
            volatile NcGdpOpDesc &d = gdp_op_desc();
            d.p0 = n_win;
            d.p1 = win_in_toks[0] | (win_in_toks[1] << 16);
            d.p2 = win_out_toks[0] | (win_out_toks[1] << 16);
            d.p3 = 0x2000u;
            d.p4 = win_out_toks[0] * 128u;
            d.p5 = n_u0 | (n_u1 << 8);
            for (uint32_t au = 0u; au < n_act; ++au) {
                d.win_nt[au] = uint8_t(u_cnt[au]);
            }
            d.addr0 = l_cw;
            d.addr1 = l_in;
            d.addr2 = direct_y ? l_y : l_out;
            const uint32_t seq = dec_launch_gdp_op(NC_WCMD_GDP_CONV_V2);

            // Read Window 0 conv_state (<= 4 txns < 8 Hard Law #1!) DIRECTLY into l_in (ZERO l_cst_in copy!).
            uint32_t cst_rd0 = PHYS_RD32(kNoc0RdResp);
            for (uint32_t au = 0u; au < n_u0; ++au) {
                const uint32_t u = act_u[au];
                const uint32_t src_slot = (cmd.gdp_src_slot[u] != 0u) ? (uint32_t(cmd.gdp_src_slot[u]) - 1u) : u;
                noc0_read_chunked(c.dram_noc0[conv_ch], ld.state_aux_addr + src_slot * ld.state_aux_stride + conv_off,
                                  l_in + u_in_off[au] * 128u, 512u, au & 3u, vc, cst_rd0);
            }

            // Precompute streaming Q/K/V push metadata BEFORE draining DRAM / raw QKV flags!
            const bool stream_conv_push = (l1_fast && (qk_per_user || single_contig) && gdp_lockfree);
            uint32_t conv_h = 0u;
            uint32_t conv_dst_qk = 0u;
            uint32_t conv_qk_flag_addr = 0u;
            uint32_t conv_v_flag_addr = 0u;
            if (l1_fast) {
                if (cb < 48u) {
                    uint32_t v = 0u;
                    conv_h = cb >> 1;
                    uint32_t qk_slot = cb & 1u; // 0..1 for Q, 2..7 for K[0..2]
                    if (cb >= 12u) {
                        const uint32_t k_idx = (cb - 12u) >> 1;
                        conv_h = k_idx / 3u;
                        const uint32_t hh = k_idx - conv_h * 3u;
                        v = 1u + hh;
                        qk_slot = 2u + hh * 2u + (cb & 1u);
                    }
                    conv_dst_qk = kGdpL1QkIn + v * 4096u + (cb & 1u) * 2048u;
                    conv_qk_flag_addr = kGdpFlagQkArr + qk_slot * 16u;
                } else {
                    const uint32_t v_idx = cb - 48u;
                    conv_h = v_idx / 3u;
                    const uint32_t hh = v_idx - conv_h * 3u;
                    conv_v_flag_addr = kGdpFlagVDone + hh * 16u;
                }
                if (gdp_lockfree) {
                    const volatile uint32_t *rf = (const volatile uint32_t *)kGdpFlagRaw;
                    while (rf[0] != gdp_ep || rf[4] != gdp_ep || rf[8] != gdp_ep || rf[12] != gdp_ep) {
                        FENCE();
                    }
                    FENCE();
                }
            }
            gdp_noc0_drain(cst_rd0);

            // Pipeline Window 1 conv_state reads (<= 4 txns) DIRECTLY into l_in + 0x2000 behind Window 0!
            uint32_t cst_rd1 = PHYS_RD32(kNoc0RdResp);
            if (n_win == 2u) {
                for (uint32_t au = 4u; au < n_act; ++au) {
                    const uint32_t u = act_u[au];
                    const uint32_t src_slot = (cmd.gdp_src_slot[u] != 0u) ? (uint32_t(cmd.gdp_src_slot[u]) - 1u) : u;
                    noc0_read_chunked(c.dram_noc0[conv_ch],
                                      ld.state_aux_addr + src_slot * ld.state_aux_stride + conv_off,
                                      l_in + 0x2000u + u_in_off[au] * 128u, 512u, au & 3u, vc, cst_rd1);
                }
            }

            // De-interleave Window 0 via -O2 helper and wake TRISC immediately!
            const uint32_t raw_src = l1_fast ? kGdpL1Raw : l_raw;
            gdp_conv_prep_win_o2(l_in, raw_src, l1_fast, 0u, n_u0, u_cnt, u_in_off, u_toks);
            FENCE();
            d.w_ready = 1u;
            FENCE();

            // Prep Window 1 behind TRISC Window 0 so TRISC transitions W0->W1 with zero bubble!
            if (n_win == 2u) {
                gdp_noc0_drain(cst_rd1);
                gdp_conv_prep_win_o2(l_in + 0x2000u, raw_src, l1_fast, 4u, n_act, u_cnt, u_in_off, u_toks);
                FENCE();
                d.w_ready = 2u;
                FENCE();
            }

            // Pre-issue S0 DRAM prefetch (<= 4 txns into unused l_st=+0x0000!) for Tier-2 / B1-early SSM cores!
            // Zero conv_state NOC0 reads remain in flight -> Hard Law #1 strictly <= 4 txns!
            if (l1_fast && fuse_qk_in_ssm && my_ssm_job != 0xFFFFFFFFu) {
                s0_pref_rd = PHYS_RD32(kNoc0RdResp);
                if (use_dual_sub) {
                    const uint32_t au_s = my_ssm_job / 12u;
                    const uint32_t sl2_s = my_ssm_job - au_s * 12u;
                    const uint32_t u_s = act_u[au_s];
                    const uint32_t h_s = sl2_s >> 1;
                    const uint32_t dv_a_s = ((sl2_s & 1u) != 0u) ? 48u : 0u;
                    const uint32_t src_slot_s =
                        (cmd.gdp_src_slot[u_s] != 0u) ? (uint32_t(cmd.gdp_src_slot[u_s]) - 1u) : u_s;
                    read_ssm_state(h_s, dv_a_s, src_slot_s, NC_DEC_SCRATCH_ADDR, 4u, s0_pref_rd);
                } else {
                    const uint32_t au_s = my_ssm_job / n_slices;
                    const uint32_t sl_s = my_ssm_job - au_s * n_slices;
                    const uint32_t u_s = act_u[au_s];
                    const uint32_t h_s = sl_s / slices_per_head;
                    const uint32_t sg_s = sl_s - h_s * slices_per_head;
                    const uint32_t src_slot_s =
                        (cmd.gdp_src_slot[u_s] != 0u) ? (uint32_t(cmd.gdp_src_slot[u_s]) - 1u) : u_s;
                    read_ssm_state(h_s, sg_s * nv, src_slot_s, NC_DEC_SCRATCH_ADDR, nv >> 2, s0_pref_rd);
                }
                s0_prefetched = true;
            }

            uint32_t conv_wr = PHYS_RD32(kNoc1WrAck);
            auto push_conv_qk_dst = [&](uint32_t dst_r, uint32_t src_u, uint32_t nb) {
                if (dst_r == rank) {
                    gdp_copy_u32(conv_dst_qk, src_u, nb >> 2);
                    FENCE();
                    *(volatile uint32_t *)conv_qk_flag_addr = gdp_ep;
                } else {
                    gdp_noc1_write_fast(c.all_coords[dst_r], conv_dst_qk, src_u, nb, vc, conv_wr);
                    gdp_noc1_write_fast(c.all_coords[dst_r], conv_qk_flag_addr, kGdpFlagOne, 4u, vc, conv_wr);
                }
            };
            auto finish_conv_win = [&](uint32_t wi) {
                const uint32_t ab = wi * 4u;
                const uint32_t ae = (wi == 0u) ? n_u0 : n_act;
                if (!direct_y) {
                    uint32_t tok_c = (wi == 0u) ? 0u : win_out_toks[0];
                    for (uint32_t au_d = ab; au_d < ae; ++au_d) {
                        const uint32_t r_d = u_cnt[au_d];
                        for (uint32_t k = 0u; k < r_d; ++k) {
                            gdp_copy_u32(l_y + uint32_t(u_toks[au_d][k]) * 128u, l_out + (tok_c + k) * 128u, 32u);
                        }
                        tok_c += r_d;
                    }
                }
                if (stream_conv_push) {
                    for (uint32_t au_d = ab; au_d < ae; ++au_d) {
                        const uint32_t r_d = u_cnt[au_d];
                        if (cb < 48u) {
                            const uint32_t src_u = l_y + u_off[au_d] * 128u;
                            const uint32_t nb = r_d * 128u;
                            if (fuse_qk_in_ssm) {
                                if (use_dual_sub) {
                                    for (uint32_t dsub = 0u; dsub < 2u; ++dsub) {
                                        push_conv_qk_dst(
                                            gdp_ssm_rank_for_job(au_d * 12u + conv_h * 2u + dsub, nc, false), src_u,
                                            nb);
                                    }
                                } else {
                                    for (uint32_t sg = 0u; sg < slices_per_head; ++sg) {
                                        push_conv_qk_dst(
                                            gdp_ssm_rank_for_job(au_d * n_slices + conv_h * slices_per_head + sg, nc,
                                                                 b1_early_ssm),
                                            src_u, nb);
                                    }
                                }
                            } else {
                                const uint32_t qk_rank =
                                    qk_per_user ? gdp_onorm_rank(au_d, conv_h, nc) : (67u + conv_h);
                                push_conv_qk_dst(qk_rank, src_u, nb);
                            }
                        } else if (use_dual_sub) {
                            for (uint32_t dsub = 0u; dsub < 2u; ++dsub) {
                                const uint32_t dst_r = gdp_ssm_rank_for_job(au_d * 12u + conv_h * 2u + dsub, nc, false);
                                if (dst_r == rank) {
                                    *(volatile uint32_t *)conv_v_flag_addr = gdp_ep;
                                } else {
                                    gdp_noc1_write_fast(c.all_coords[dst_r], conv_v_flag_addr, kGdpFlagOne, 4u, vc,
                                                        conv_wr);
                                }
                            }
                        } else {
                            for (uint32_t sg = 0u; sg < slices_per_head; ++sg) {
                                const uint32_t dst_r = gdp_ssm_rank_for_job(
                                    au_d * n_slices + conv_h * slices_per_head + sg, nc, b1_early_ssm);
                                if (dst_r == rank) {
                                    *(volatile uint32_t *)conv_v_flag_addr = gdp_ep;
                                } else {
                                    gdp_noc1_write_fast(c.all_coords[dst_r], conv_v_flag_addr, kGdpFlagOne, 4u, vc,
                                                        conv_wr);
                                }
                            }
                        }
                    }
                }
            };
            auto prep_conv_states = [&](uint32_t ab, uint32_t ae) __attribute__((noinline, optimize("Os"))) {
                auto stage_one = [](uint32_t dst_c, uint32_t src_c, uint32_t tail_src) {
                    gdp_copy_u32(dst_c, src_c, 96u);
                    if (tail_src != 0u) {
                        gdp_copy_u32(dst_c + 384u, tail_src, 32u);
                    } else {
                        dec_zero_u32(dst_c + 384u, 32u);
                    }
                };
                for (uint32_t au = ab; au < ae; ++au) {
                    const uint32_t r_u = u_cnt[au];
                    const uint32_t u_base = l_in + ((au >= 4u) ? 0x2000u : 0u) + u_in_off[au] * 128u;
                    const uint32_t l_cst_cur = l_cst + au * 2048u;
                    if (cmd.spec_verify_mode == 2u && r_u > 1u && r_u <= 4u) {
                        stage_one(l_cst_cur, u_base + r_u * 128u, (r_u == 4u) ? (u_base + 3u * 128u) : 0u);
                    } else if (cmd.spec_verify_mode != 0u && r_u <= 4u) {
                        for (uint32_t k = 0u; k < r_u; ++k) {
                            stage_one(l_cst_cur + k * 512u, u_base + (k + 1u) * 128u, 0u);
                        }
                    } else {
                        stage_one(l_cst_cur, u_base + r_u * 128u, 0u);
                    }
                }
                FENCE();
            };
            auto push_conv_states = [&](uint32_t ab, uint32_t ae) __attribute__((noinline, optimize("Os"))) {
                for (uint32_t au = ab; au < ae; ++au) {
                    const uint32_t u = act_u[au];
                    const uint32_t r_u = u_cnt[au];
                    const uint32_t src_slot = (cmd.gdp_src_slot[u] != 0u) ? (uint32_t(cmd.gdp_src_slot[u]) - 1u) : u;
                    const uint32_t l_cst_cur = l_cst + au * 2048u;
                    if (cmd.spec_verify_mode == 2u && r_u > 1u && r_u <= 4u) {
                        const uint32_t ds = (cmd.gdp_dst_slot[u][r_u - 1u] != 0u)
                                                ? (uint32_t(cmd.gdp_dst_slot[u][r_u - 1u]) - 1u)
                                                : (u + NC_MAX_BATCH);
                        gdp_noc1_write_fast(c.dram_noc1[conv_ch],
                                            ld.state_aux_addr + ds * ld.state_aux_stride + conv_off, l_cst_cur, 512u,
                                            vc, conv_wr);
                    } else if (cmd.spec_verify_mode != 0u && r_u <= 4u) {
                        for (uint32_t k = 0u; k < r_u; ++k) {
                            const uint32_t ds = (cmd.gdp_dst_slot[u][k] != 0u) ? (uint32_t(cmd.gdp_dst_slot[u][k]) - 1u)
                                                                               : (u + NC_MAX_BATCH);
                            gdp_noc1_write_fast(c.dram_noc1[conv_ch],
                                                ld.state_aux_addr + ds * ld.state_aux_stride + conv_off,
                                                l_cst_cur + k * 512u, 512u, vc, conv_wr);
                        }
                    } else {
                        const uint32_t dst_slot = cmd.user_commit_state[u] ? src_slot : (u + NC_MAX_BATCH);
                        gdp_noc1_write_fast(c.dram_noc1[conv_ch],
                                            ld.state_aux_addr + dst_slot * ld.state_aux_stride + conv_off, l_cst_cur,
                                            512u, vc, conv_wr);
                    }
                }
            };

            if (n_win == 2u) {
                // Stage ALL conv_state copies during idle Window-0 TRISC wait (zero NOC1 contention with W0 QKV push!),
                // then hide W0 DRAM writes behind W1 TRISC and W1 DRAM writes behind Tier-2 SSM_V2!
                prep_conv_states(0u, n_act);
                while (d.o_ready < 1u) {
                    FENCE();
                }
                FENCE();
                finish_conv_win(0u);
                push_conv_states(0u, n_u0);
                while (d.o_ready < 2u) {
                    FENCE();
                }
                FENCE();
                finish_conv_win(1u);
                push_conv_states(n_u0, n_act);
            } else {
                // n_win == 1: hide DRAM conv_state writes behind Window 0 TRISC!
                prep_conv_states(0u, n_act);
                push_conv_states(0u, n_act);
                while (d.o_ready < 1u) {
                    FENCE();
                }
                FENCE();
                finish_conv_win(0u);
            }
            dec_wait_gdp_op(seq);
            FENCE();

            if (l1_fast) {
                // Non-streaming fallback (always !gdp_lockfree: stream_conv_push handles all gdp_lockfree paths!)
                if (!stream_conv_push && cb < 48u) {
                    if (qk_per_user) {
                        for (uint32_t au = 0u; au < n_act; ++au) {
                            const uint32_t qk_rank = gdp_onorm_rank(au, conv_h, nc);
                            const uint32_t src_u = l_y + u_off[au] * 128u;
                            const uint32_t nb = u_cnt[au] * 128u;
                            if (qk_rank == rank) {
                                gdp_copy_u32(conv_dst_qk, src_u, nb >> 2);
                            } else {
                                gdp_noc1_write_fast(c.all_coords[qk_rank], conv_dst_qk, src_u, nb, vc, conv_wr);
                            }
                        }
                    } else {
                        for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
                            const uint32_t t0 = tc << 4;
                            const uint32_t nt = (t0 + 16u <= m_rows) ? 16u : (m_rows - t0);
                            const uint32_t qk_rank = 67u + conv_h * t_chunks + tc;
                            gdp_noc1_write_fast(c.all_coords[qk_rank], conv_dst_qk, l_y + t0 * 128u, nt * 128u, vc,
                                                conv_wr);
                        }
                    }
                }
                if (gdp_lockfree && fuse_qk_in_ssm) {
                    // Defer DRAM conv_state write drain into SSM_V2 / pre-Step-6 (l_cst=+0x28000 is 100% disjoint!)
                    ssm_wr_issued = conv_wr;
                    has_ssm_wr = true;
                } else {
                    gdp_noc1_drain(conv_wr);
                }
            } else {
                gdp_noc1_drain(conv_wr);
                noc1_write_sync(c.dram_noc1[0], conv_out_dram + cb * 4096u, l_y, m_rows * 128u, vc);
            }
        }
    }
    if (!gdp_lockfree) {
        sync_chip();
    }

    // Step 4a: Standalone 3-TRISC QKNORM (SKIPPED completely when fuse_qk_in_ssm: DB already pushed directly to SSM!)
    auto prep_onorm_gate_nw = [&](uint32_t au_o, uint32_t h_o, uint32_t r_o, uint32_t l_g_o, uint32_t l_gtmp_o,
                                  uint32_t l_nw_o) __attribute__((noinline, optimize("Os"))) -> uint32_t {
        uint32_t nw_a = kGdpPinONormL1 + gi * 256u;
        const bool has_pin_nw = (rank >= 67u && rank < 97u);
        if (rank == 67u + h_o) {
            for (uint32_t k = 0u; k < r_o; ++k) {
                const uint32_t m = u_toks[au_o][k];
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    gdp_copy_u32(l_g_o + k * 128u + sub * 32u, kGdpL1Gate + sub * 1024u + m * 32u, 8u);
                }
            }
        } else {
            uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
            if (!has_pin_nw) {
                nw_a = l_nw_o;
                noc0_read_chunked(c.all_coords[67u + h_o], kGdpPinONormL1 + gi * 256u, l_nw_o, 256u, 0u, vc, rd_t);
            }
            if (r_o == 1u) {
                const uint32_t m0 = u_toks[au_o][0];
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    noc0_read_chunked(c.all_coords[67u + h_o], kGdpL1Gate + sub * 1024u + m0 * 32u, l_g_o + sub * 32u,
                                      32u, (sub + 1u) & 3u, vc, rd_t);
                }
                gdp_noc0_drain(rd_t);
            } else {
                for (uint32_t k = 0u; k < r_o;) {
                    const uint32_t m0 = u_toks[au_o][k];
                    uint32_t run = 1u;
                    while (k + run < r_o && uint32_t(u_toks[au_o][k + run]) == (m0 + run)) {
                        ++run;
                    }
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        noc0_read_chunked(c.all_coords[67u + h_o], kGdpL1Gate + sub * 1024u + m0 * 32u,
                                          l_gtmp_o + sub * 1024u + k * 32u, run * 32u, (sub + 1u) & 3u, vc, rd_t);
                    }
                    k += run;
                }
                gdp_noc0_drain(rd_t);
                for (uint32_t k = 0u; k < r_o; ++k) {
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        gdp_copy_u32(l_g_o + k * 128u + sub * 32u, l_gtmp_o + sub * 1024u + k * 32u, 8u);
                    }
                }
            }
        }
        return nw_a;
    };
    if (!fuse_qk_in_ssm) {
        const uint32_t total_jobs = 6u * t_chunks;
        auto signal_ssm_qk_done = [&](uint32_t au_s, uint32_t h_s) {
            uint32_t qk_wr = PHYS_RD32(kNoc1WrAck);
            if (use_dual_sub) {
                for (uint32_t dsub = 0u; dsub < 2u; ++dsub) {
                    const uint32_t dst_r = gdp_ssm_rank_for_job(au_s * 12u + h_s * 2u + dsub, nc, false);
                    if (dst_r == rank) {
                        *(volatile uint32_t *)kGdpFlagQkDone = gdp_ep;
                    } else {
                        gdp_noc1_write_fast(c.all_coords[dst_r], kGdpFlagQkDone, kGdpFlagOne, 4u, vc, qk_wr);
                    }
                }
            } else {
                for (uint32_t sg = 0u; sg < slices_per_head; ++sg) {
                    const uint32_t dst_r =
                        gdp_ssm_rank_for_job(au_s * n_slices + h_s * slices_per_head + sg, nc, b1_early_ssm);
                    if (dst_r == rank) {
                        *(volatile uint32_t *)kGdpFlagQkDone = gdp_ep;
                    } else {
                        gdp_noc1_write_fast(c.all_coords[dst_r], kGdpFlagQkDone, kGdpFlagOne, 4u, vc, qk_wr);
                    }
                }
            }
            gdp_noc1_drain(qk_wr);
        };
        if (qk_per_user) {
            bool has_qk = false;
            uint32_t au = 0u;
            uint32_t h = 0u;
            const uint32_t hi_base = (nc >= 115u) ? 97u : 1u;
            if (rank >= 67u && rank < 97u && (rank - 67u) < n_act * 6u) {
                has_qk = true;
                const uint32_t j = rank - 67u;
                au = j / 6u;
                h = j - au * 6u;
            } else if (kDecModeB8 && n_act > 5u && rank >= hi_base && (rank - hi_base) < (n_act - 5u) * 6u) {
                has_qk = true;
                const uint32_t j = rank - hi_base;
                au = 5u + j / 6u;
                h = j - (au - 5u) * 6u;
            }
            if (has_qk) {
                float neg_exp_a = 0.0f;
                float dt_b_h = 0.0f;
                if (au < 5u) {
                    neg_exp_a = *(const float *)(kGdpPinNegExpAL1 + gi * 64u + h * 4u);
                    dt_b_h = *(const float *)(kGdpPinDtBiasL1 + gi * 64u + h * 4u);
                } else {
                    const uint32_t peer = 67u + (au - 5u) * 6u + h;
                    const uint32_t l_meta = NC_DEC_SCRATCH_ADDR + 0x0000u;
                    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                    noc0_read_chunked(c.all_coords[peer], kGdpPinNegExpAL1 + gi * 64u, l_meta, 64u, 7u, vc, rd_t);
                    noc0_read_chunked(c.all_coords[peer], kGdpPinDtBiasL1 + gi * 64u, l_meta + 64u, 64u, 7u, vc, rd_t);
                    gdp_noc0_drain(rd_t);
                    neg_exp_a = *(const float *)(l_meta + h * 4u);
                    dt_b_h = *(const float *)(l_meta + 64u + h * 4u);
                }
                dec_zero_u32(kGdpL1Db + 64u, 48u);
                dec_zero_u32(kGdpL1Db + 448u, 16u);
                const volatile uint32_t *qkf = (const volatile uint32_t *)kGdpFlagQkArr;
                if (gdp_lockfree) {
                    const uint32_t n_qk_wait = (h >= 3u) ? 10u : 9u;
                    for (uint32_t i = 0u; i < n_qk_wait; ++i) {
                        while (qkf[i * 4u] != gdp_ep) {
                            FENCE();
                        }
                    }
                }
                FENCE();
                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = u_cnt[au];
                d.p1 = nc_math::f2u(neg_exp_a);
                d.p2 = nc_math::f2u(dt_b_h);
                d.addr0 = kGdpL1QkIn;
                d.addr1 = kGdpL1Db;
                d.addr2 = kGdpL1Pkt;
                dec_wait_gdp_op(dec_launch_gdp_op(NC_WCMD_GDP_QKNORM));
                FENCE();
                if (gdp_lockfree) {
                    signal_ssm_qk_done(au, h);
                }
            }
        } else if (l1_fast) {
            if (rank >= 67u && rank < 67u + total_jobs) {
                const uint32_t qi = rank - 67u;
                const uint32_t h = qi / t_chunks;
                const uint32_t tc = qi - h * t_chunks;
                const uint32_t t0 = tc << 4;
                const uint32_t nt = (t0 + 16u <= m_rows) ? 16u : (m_rows - t0);
                dec_zero_u32(kGdpL1Db + 64u, 48u);
                dec_zero_u32(kGdpL1Db + 448u, 16u);
                const float neg_exp_a = *(const float *)(kGdpPinNegExpAL1 + gi * 64u + h * 4u);
                const float dt_b_h = *(const float *)(kGdpPinDtBiasL1 + gi * 64u + h * 4u);
                if (gdp_lockfree) {
                    const uint32_t n_qk_wait = (h >= 3u) ? 10u : 9u;
                    const volatile uint32_t *qkf = (const volatile uint32_t *)kGdpFlagQkArr;
                    for (uint32_t i = 0u; i < n_qk_wait; ++i) {
                        while (qkf[i * 4u] != gdp_ep) {
                            FENCE();
                        }
                    }
                }
                FENCE();
                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = nt;
                d.p1 = nc_math::f2u(neg_exp_a);
                d.p2 = nc_math::f2u(dt_b_h);
                d.addr0 = kGdpL1QkIn;
                d.addr1 = kGdpL1Db;
                d.addr2 = kGdpL1Pkt;
                dec_wait_gdp_op(dec_launch_gdp_op(NC_WCMD_GDP_QKNORM));
                FENCE();
                if (gdp_lockfree) {
                    signal_ssm_qk_done(0u, h);
                }
            }
        } else {
            auto *a_log = (float *)(NC_DEC_SCRATCH_ADDR + 0x0000u);
            auto *dt_b = (float *)(NC_DEC_SCRATCH_ADDR + 0x0040u);
            auto *db_all = (float *)(NC_DEC_SCRATCH_ADDR + 0x0100u);
            const uint32_t l_qk = NC_DEC_SCRATCH_ADDR + 0x2000u;
            const uint32_t l_db = NC_DEC_SCRATCH_ADDR + 0x6000u;
            const uint32_t l_pkt = NC_DEC_SCRATCH_ADDR + 0x7000u;
            if (rank < total_jobs) {
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_a_log, (uint32_t)(uintptr_t)a_log, 32u,
                                  7u, vc, rd_issued);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_dt_bias, (uint32_t)(uintptr_t)dt_b,
                                  32u, 7u, vc, rd_issued);
                noc0_read_chunked(c.dram_noc0[0], db_dram, (uint32_t)(uintptr_t)db_all, 24u * 128u, 7u, vc, rd_issued);
                gdp_noc0_drain(rd_issued);
            }
            auto *db_in = (float *)l_db;
            for (uint32_t i = 0u; i < 128u; ++i) {
                db_in[i] = 0.0f;
            }
            for (uint32_t job = rank; job < total_jobs; job += nc) {
                const uint32_t h = job / t_chunks;
                const uint32_t tc = job - h * t_chunks;
                const uint32_t t0 = tc << 4;
                const uint32_t nt = (t0 + 16u <= m_rows) ? 16u : (m_rows - t0);
                const uint32_t rd_b = nt * 128u;
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                const uint32_t q_cb = h * 2u;
                noc0_read_chunked(c.dram_noc0[0], conv_out_dram + q_cb * 4096u + t0 * 128u, l_qk + 0x0000u, rd_b, 7u,
                                  vc, rd_issued);
                noc0_read_chunked(c.dram_noc0[0], conv_out_dram + (q_cb + 1u) * 4096u + t0 * 128u, l_qk + 0x0800u, rd_b,
                                  7u, vc, rd_issued);
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const uint32_t k_cb = 12u + (h * 3u + hh) * 2u;
                    const uint32_t vbase = l_qk + (1u + hh) * 4096u;
                    noc0_read_chunked(c.dram_noc0[0], conv_out_dram + k_cb * 4096u + t0 * 128u, vbase, rd_b, 7u, vc,
                                      rd_issued);
                    noc0_read_chunked(c.dram_noc0[0], conv_out_dram + (k_cb + 1u) * 4096u + t0 * 128u, vbase + 0x0800u,
                                      rd_b, 7u, vc, rd_issued);
                }
                for (uint32_t k = 0u; k < 16u; ++k) {
                    db_in[k] = (k < nt) ? db_all[h * 32u + t0 + k] : 0.0f;
                }
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const float *brow = db_all + (6u + h * 3u + hh) * 32u + t0;
                    float *bdst = db_in + 64u + hh * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        bdst[k] = (k < nt) ? brow[k] : 0.0f;
                    }
                }
                gdp_noc0_drain(rd_issued);

                const float neg_exp_a = -nc_math::fast_exp(a_log[h]);
                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = nt;
                d.p1 = nc_math::f2u(neg_exp_a);
                d.p2 = nc_math::f2u(dt_b[h]);
                d.addr0 = l_qk;
                d.addr1 = l_db;
                d.addr2 = l_pkt;
                dec_wait_gdp_op(dec_launch_gdp_op(NC_WCMD_GDP_QKNORM));
                noc1_write_sync(c.dram_noc1[0], qknorm_dram + (h * 2u + tc) * 0x8400u, l_pkt, 0x8200u, vc);
            }
        }
    }
    if (!gdp_lockfree) {
        sync_chip();
    }

    // Step 4b: 3-TRISC Resident-Dst Pure-FP32 3-Step Householder SSM!
    // Optimal wave sizing: nv=4 (96 jobs @ B=1), nv=8 (96 jobs @ B=2), nv=16 (72..120 jobs @ B=3..5),
    // and 1-wave dual-sub (nv=32 = 2x nv=16 sharing 1 Q/K/V/d/beta load + overlapped S1 read/S0 write) @ B=6..8!
    bool gate_notified = false;
    auto try_notify_gate = [&](bool blocking, uint32_t &wr_i, bool &has_wr) {
        if (gate_notified || !gdp_lockfree || rank < 67u || rank > 72u) {
            return;
        }
        const volatile uint32_t *rf = (const volatile uint32_t *)kGdpFlagRaw;
        if (blocking) {
            while (rf[0] != gdp_ep || rf[4] != gdp_ep || rf[8] != gdp_ep || rf[12] != gdp_ep) {
                FENCE();
            }
        } else if (rf[0] != gdp_ep || rf[4] != gdp_ep || rf[8] != gdp_ep || rf[12] != gdp_ep) {
            return;
        }
        FENCE();
        if (!has_wr) {
            wr_i = PHYS_RD32(kNoc1WrAck);
            has_wr = true;
        }
        const uint32_t h_g = rank - 67u;
        for (uint32_t au_g = 0u; au_g < n_act; ++au_g) {
            const uint32_t onorm_r = gdp_onorm_rank_ex(au_g, h_g, nc, onorm_split_dual);
            if (onorm_r != rank) {
                gdp_noc1_write_fast(c.all_coords[onorm_r], kGdpFlagGateReady, kGdpFlagOne, 4u, vc, wr_i);
            }
        }
        gate_notified = true;
    };
    if (n_act > 0u) {
        const uint32_t total_jobs = total_ssm_raw;
        const uint32_t l_st = NC_DEC_SCRATCH_ADDR + 0x00000u;     // <= 8 KiB (S0[nv, 128] FP32)
        const uint32_t l_st1 = NC_DEC_SCRATCH_ADDR + 0x02000u;    // 8 KiB (S1[16, 128] FP32 for dual-sub!)
        const uint32_t l_in = NC_DEC_SCRATCH_ADDR + 0x04000u;     // 2 x 0xA000 B (80 KiB)
        const uint32_t l_out = NC_DEC_SCRATCH_ADDR + 0x18000u;    // 2 x 0x1000 B (8 KiB)
        const uint32_t l_ouser = NC_DEC_SCRATCH_ADDR + 0x1A000u;  // <= 1 KiB (o0[r_u][nv] BF16)
        const uint32_t l_ouser1 = NC_DEC_SCRATCH_ADDR + 0x1A400u; // <= 1 KiB (o1[r_u][16] BF16 for dual-sub!)
        const uint32_t l_vtmp = NC_DEC_SCRATCH_ADDR + 0x1B000u;   // 12 KiB (legacy only)
        const uint32_t l_dbtmp = NC_DEC_SCRATCH_ADDR + 0x1E000u;  // 1 KiB (2 x 512 B)
        const uint32_t l_st_chk = NC_DEC_SCRATCH_ADDR + 0x20000u; // 32 KiB (imm_chk) or 1,792 B (l_rpl_tail)
        const uint32_t nv_words = nv >> 1;

        auto unpack_ssm_o = [&](const uint16_t *op, uint16_t *odst, uint32_t wt_d) {
            gdp_unpack_ssm_o_o2(op, odst, wt_d, nv);
        };
        auto load_direct_pkt = [&](uint32_t au, uint32_t h, uint32_t r_u, uint32_t &rd_issued) {
            const uint32_t qk_rank = qk_per_user ? gdp_onorm_rank(au, h, nc) : (67u + h);
            const uint32_t qk_bytes = r_u * 512u;
            for (uint32_t v = 0u; v < 4u; ++v) {
                const uint32_t sa = kGdpL1Pkt + v * 0x2000u;
                const uint32_t da = l_in + v * 0x2000u;
                if (qk_rank == rank) {
                    gdp_copy_u32(da, sa, qk_bytes >> 2);
                } else {
                    noc0_read_chunked(c.all_coords[qk_rank], sa, da, qk_bytes, 7u, vc, rd_issued);
                }
            }
            if (qk_rank == rank) {
                gdp_copy_u32(l_in + 0x8000u, kGdpL1Pkt + 0x8000u, 128u);
            } else {
                noc0_read_chunked(c.all_coords[qk_rank], kGdpL1Pkt + 0x8000u, l_in + 0x8000u, 512u, 7u, vc, rd_issued);
            }
            const uint32_t v_off_b = qk_per_user ? (u_off[au] * 128u) : 0u;
            const uint32_t v_bytes = r_u * 128u;
            for (uint32_t hh = 0u; hh < 3u; ++hh) {
                const uint32_t v_rank = 49u + h * 3u + hh;
                const uint32_t sa = kGdpL1ConvV + v_off_b;
                const uint32_t da = l_in + 0x8200u + hh * 2048u;
                if (v_rank == rank) {
                    gdp_copy_u32(da, sa, v_bytes >> 2);
                } else {
                    noc0_read_chunked(c.all_coords[v_rank], sa, da, v_bytes, 7u, vc, rd_issued);
                }
            }
        };
        auto stream_fused_ssm_in = [&](uint32_t au, uint32_t h, uint32_t r_u, bool prefetch_s1, uint32_t dv_b,
                                       uint32_t src_slot, bool swap_sub, uint32_t &wr_i, bool &has_wr)
                                       __attribute__((noinline, optimize("Os"))) {
            volatile NcGdpOpDesc &d = gdp_op_desc();
            try_notify_gate(false, wr_i, has_wr);
            const volatile uint32_t *qkf = (const volatile uint32_t *)kGdpFlagQkArr;
            for (uint32_t i = 0u; i < 8u; ++i) {
                while (qkf[i * 4u] != gdp_ep) {
                    try_notify_gate(false, wr_i, has_wr);
                    FENCE();
                }
            }
            FENCE();
            d.w_ready = 1u;
            FENCE();

            const uint32_t v_off_b = qk_per_user ? (u_off[au] * 128u) : 0u;
            const uint32_t v_bytes = r_u * 128u;
            auto pull_v_all = [&](uint32_t &rd_t) {
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const uint32_t v_rank = 49u + h * 3u + hh;
                    const uint32_t sa = kGdpL1ConvV + v_off_b;
                    const uint32_t da = l_in + 0x8200u + hh * 2048u;
                    if (v_rank == rank) {
                        gdp_copy_u32(da, sa, v_bytes >> 2);
                    } else {
                        noc0_read_chunked(c.all_coords[v_rank], sa, da, v_bytes, 4u + hh, vc, rd_t);
                    }
                }
            };

            const bool v_ready_now = (*(const volatile uint32_t *)kGdpFlagQkDone == gdp_ep &&
                                      *(const volatile uint32_t *)(kGdpFlagVDone + 0u) == gdp_ep &&
                                      *(const volatile uint32_t *)(kGdpFlagVDone + 16u) == gdp_ep &&
                                      *(const volatile uint32_t *)(kGdpFlagVDone + 32u) == gdp_ep);
            if (prefetch_s1 && v_ready_now) {
                // Tier-1 / Tier-2 cores: V + DB already landed! Drain V (~0.3 us) -> wake Sub 0 (w_ready = 2)
                // IMMEDIATELY, then read S1 (4 x 2 KiB DRAM) 100% hidden behind Sub 0 -> w_ready = 3!
                FENCE();
                uint32_t rd_v = PHYS_RD32(kNoc0RdResp);
                pull_v_all(rd_v);
                gdp_noc0_drain(rd_v);
                if (swap_sub) {
                    gdp_swap_v_sub_o2(l_in, r_u);
                }
                FENCE();
                d.w_ready = 2u;
                FENCE();

                uint32_t rd_s1 = PHYS_RD32(kNoc0RdResp);
                read_ssm_state(h, dv_b, src_slot, l_st1, 4u, rd_s1);
                gdp_noc0_drain(rd_s1);
                FENCE();
                d.w_ready = 3u;
                FENCE();
                return;
            }

            // Tier-0 cores (waiting for Conv1D V) or !dual_sub: overlap S1 behind waiting for V!
            uint32_t rd_all = PHYS_RD32(kNoc0RdResp);
            if (prefetch_s1) {
                read_ssm_state(h, dv_b, src_slot, l_st1, 4u, rd_all);
            }
            while (*(const volatile uint32_t *)kGdpFlagQkDone != gdp_ep ||
                   *(const volatile uint32_t *)(kGdpFlagVDone + 0u) != gdp_ep ||
                   *(const volatile uint32_t *)(kGdpFlagVDone + 16u) != gdp_ep ||
                   *(const volatile uint32_t *)(kGdpFlagVDone + 32u) != gdp_ep) {
                try_notify_gate(false, wr_i, has_wr);
                FENCE();
            }
            FENCE();
            pull_v_all(rd_all);
            gdp_noc0_drain(rd_all);
            if (swap_sub) {
                gdp_swap_v_sub_o2(l_in, r_u);
            }
            FENCE();
            d.w_ready = prefetch_s1 ? 3u : 2u;
            FENCE();
        };
        auto issue_defer_replay = [&](uint32_t u, uint32_t h, uint32_t r_u, uint32_t sbase, uint32_t &wr_issued) {
            for (uint32_t hh = 0u; hh < 3u; ++hh) {
                gdp_copy_u32(l_st_chk + hh * 512u, sbase + 0x8200u + hh * 2048u, r_u * 32u);
            }
            const uint32_t db_src = fuse_qk_in_ssm ? kGdpL1SsmDb : (sbase + 0x8000u);
            gdp_copy_u32(l_st_chk + 0x600u, db_src + 0x000u, 16u); // d[16]
            gdp_copy_u32(l_st_chk + 0x640u, db_src + 0x100u, 48u); // beta[3][16]
            FENCE();
            const uint32_t pkt_id = (gi * 8u + u) * 6u + h;
            const uint32_t pkt_ch = pkt_id & 7u;
            const uint32_t pkt_dram = c.pf_scratch_dram_addr + kDecScr8GdpReplay + (pkt_id >> 3) * 8192u;
            const uint32_t k_bytes = r_u * 512u;
            gdp_noc1_write_fast(c.dram_noc1[pkt_ch], pkt_dram + 0x0000u, sbase + 0x2000u, k_bytes, vc, wr_issued);
            gdp_noc1_write_fast(c.dram_noc1[pkt_ch], pkt_dram + 0x0800u, sbase + 0x4000u, k_bytes, vc, wr_issued);
            gdp_noc1_write_fast(c.dram_noc1[pkt_ch], pkt_dram + 0x1000u, sbase + 0x6000u, k_bytes, vc, wr_issued);
            gdp_noc1_write_fast(c.dram_noc1[pkt_ch], pkt_dram + 0x1800u, l_st_chk, 1792u, vc, wr_issued);
        };

        if (use_dual_sub) {
            // 1-wave 96-job dual-sub (nv=32 = 2x nv=16) with 3-Tier Disjoint-First rank mapping + 8-ch S0/S1 balance!
            const uint32_t total_dual = n_act * 12u;
            const uint32_t job_start = gdp_lockfree ? my_ssm_job : rank;
            const uint32_t job_end = gdp_lockfree ? ((job_start < total_dual) ? (job_start + 1u) : 0u) : total_dual;
            for (uint32_t job = job_start; job < job_end; job += nc) {
                const uint32_t au = job / 12u;
                const uint32_t sl2 = job - au * 12u;
                const uint32_t u = act_u[au];
                const uint32_t r_u = u_cnt[au];
                const uint32_t h = sl2 >> 1;
                const uint32_t dsub = sl2 & 1u;
                const uint32_t sg0 = dsub << 1; // 0 or 2
                const uint32_t dv0 = sg0 * 16u; // 0 or 32
                const bool swap_sub = (fuse_qk_in_ssm && dsub != 0u);
                const uint32_t dv_a = swap_sub ? (dv0 + 16u) : dv0;
                const uint32_t dv_b = swap_sub ? dv0 : (dv0 + 16u);
                const uint32_t src_slot = (cmd.gdp_src_slot[u] != 0u) ? (uint32_t(cmd.gdp_src_slot[u]) - 1u) : u;
                const bool do_chk = (cmd.spec_verify_mode != 0u) && (r_u <= 4u);
                const bool defer_chk = do_chk && (cmd.spec_verify_mode == 2u) && (r_u > 1u);
                const uint32_t dst_slot = do_chk ? ((cmd.gdp_dst_slot[u][r_u - 1u] != 0u)
                                                        ? (uint32_t(cmd.gdp_dst_slot[u][r_u - 1u]) - 1u)
                                                        : (u + NC_MAX_BATCH))
                                                 : (cmd.user_commit_state[u] ? src_slot : (u + NC_MAX_BATCH));
                const uint32_t onorm_r = gdp_onorm_rank_ex(au, h, nc, onorm_split_dual);
                const uint32_t o_wr_b = ((r_u * 32u) + 15u) & ~15u;

                const uint32_t o_dst0 = kGdpL1SsmO + (swap_sub ? (sg0 + 1u) : sg0) * slice_o_stride;
                const uint32_t o_dst1 = kGdpL1SsmO + (swap_sub ? sg0 : (sg0 + 1u)) * slice_o_stride;
                const uint32_t o_flag_addr = kGdpFlagSsmO + dsub * 16u;
                uint32_t wr_issued = has_ssm_wr ? ssm_wr_issued : PHYS_RD32(kNoc1WrAck);
                bool has_wr = true;

                if (fuse_qk_in_ssm) {
                    if (s0_prefetched) {
                        gdp_noc0_drain(s0_pref_rd);
                        s0_prefetched = false;
                    } else {
                        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                        read_ssm_state(h, dv_a, src_slot, l_st, 4u, rd_issued);
                        gdp_noc0_drain(rd_issued);
                    }
                    const uint32_t seq = launch_fused_ssm(
                        16u, r_u, dv0, l_st, l_in, l_out, l_st1,
                        2u | ((defer_chk && sg0 == 0u) ? NC_GDP_SSM_SAVE_K_CHK : 0u));
                    stream_fused_ssm_in(au, h, r_u, true, dv_b, src_slot, swap_sub, wr_issued, has_wr);

                    // Push o0 + write S0 the instant Sub 0 finishes (d.o_ready >= 1) behind Sub 1!
                    volatile NcGdpOpDesc &d = gdp_op_desc();
                    while (d.o_ready < 1u) {
                        FENCE();
                    }
                    FENCE();
                    unpack_ssm_o((const uint16_t *)l_out, (uint16_t *)l_ouser, r_u);
                    push_ssm_o(onorm_r, o_dst0, l_ouser, o_wr_b, 0u, wr_issued);
                    write_ssm_state(h, dv_a, dst_slot, l_st, 4u, wr_issued);

                    // Early o1 release (d.o_ready >= 2): push o1 + flag to ONORM WHILE TRISC2 packs S1 + K0..K2!
                    while (d.o_ready < 2u) {
                        FENCE();
                    }
                    FENCE();
                    unpack_ssm_o((const uint16_t *)(l_out + 0x1000u), (uint16_t *)l_ouser1, r_u);
                    push_ssm_o(onorm_r, o_dst1, l_ouser1, o_wr_b, o_flag_addr, wr_issued);
                    dec_wait_gdp_op(seq);
                    FENCE();
                    write_ssm_state(h, dv_b, dst_slot, l_st1, 4u, wr_issued);
                    if (defer_chk && sg0 == 0u) {
                        issue_defer_replay(u, h, r_u, l_in, wr_issued);
                    }
                    ssm_wr_issued = wr_issued;
                    has_ssm_wr = true;
                    continue;
                }

                // Non-fused dual-sub fallback: prefetch S0 (8 KiB DRAM)
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                read_ssm_state(h, dv_a, src_slot, l_st, 4u, rd_issued);
                if (gdp_lockfree) {
                    while (*(const volatile uint32_t *)kGdpFlagQkDone != gdp_ep ||
                           *(const volatile uint32_t *)(kGdpFlagVDone + 0u) != gdp_ep ||
                           *(const volatile uint32_t *)(kGdpFlagVDone + 16u) != gdp_ep ||
                           *(const volatile uint32_t *)(kGdpFlagVDone + 32u) != gdp_ep) {
                        FENCE();
                    }
                    FENCE();
                }
                load_direct_pkt(au, h, r_u, rd_issued);
                gdp_noc0_drain(rd_issued);

                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = 16u;
                d.p1 = 1u;
                d.p2 = 16u;
                d.p3 = r_u;
                d.p4 = 0xA000u;
                d.p5 = 0x1000u;
                d.p6 = dv0;
                d.addr0 = l_st;
                d.addr1 = l_in;
                d.addr2 = l_out;
                d.addr3 = 0u;

                // Non-fused dual-sub fallback (only active when max_u_cnt > 4, i.e., r_u up to 16)
                const uint32_t seq0 = dec_launch_gdp_op(NC_WCMD_GDP_SSM);
                FENCE();
                d.w_ready = 1u;
                FENCE();

                uint32_t rd1 = PHYS_RD32(kNoc0RdResp);
                read_ssm_state(h, dv0 + 16u, src_slot, l_st1, 4u, rd1);
                if (defer_chk && sg0 == 0u) {
                    issue_defer_replay(u, h, r_u, l_in, wr_issued);
                }
                gdp_noc0_drain(rd1);
                dec_wait_gdp_op(seq0);
                FENCE();
                unpack_ssm_o((const uint16_t *)l_out, (uint16_t *)l_ouser, r_u);

                d.p6 = dv0 + 16u;
                d.addr0 = l_st1;
                const uint32_t seq1 = dec_launch_gdp_op(NC_WCMD_GDP_SSM);
                FENCE();
                d.w_ready = 1u;
                FENCE();

                push_ssm_o(onorm_r, o_dst0, l_ouser, o_wr_b, 0u, wr_issued);
                write_ssm_state(h, dv0, dst_slot, l_st, 4u, wr_issued);

                dec_wait_gdp_op(seq1);
                FENCE();
                unpack_ssm_o((const uint16_t *)l_out, (uint16_t *)l_ouser1, r_u);

                push_ssm_o(onorm_r, o_dst1, l_ouser1, o_wr_b, gdp_lockfree ? o_flag_addr : 0u, wr_issued);
                write_ssm_state(h, dv0 + 16u, dst_slot, l_st1, 4u, wr_issued);
                if (gdp_lockfree) {
                    ssm_wr_issued = wr_issued;
                    has_ssm_wr = true;
                } else {
                    gdp_noc1_drain(wr_issued);
                }
            }
        } else {
            const uint32_t job_start = gdp_lockfree ? my_ssm_job : rank;
            const uint32_t job_end = gdp_lockfree ? ((job_start < total_jobs) ? (job_start + 1u) : 0u) : total_jobs;
            for (uint32_t job = job_start; job < job_end; job += nc) {
                const uint32_t au = job / n_slices;
                const uint32_t sl = job - au * n_slices;
                const uint32_t u = act_u[au];
                const uint32_t r_u = u_cnt[au];
                const uint32_t h = sl / slices_per_head;
                const uint32_t sg = sl - h * slices_per_head;
                const uint32_t dv0 = sg * nv;
                const uint32_t src_slot = (cmd.gdp_src_slot[u] != 0u) ? (uint32_t(cmd.gdp_src_slot[u]) - 1u) : u;
                const bool do_chk = (cmd.spec_verify_mode != 0u) && (r_u <= 4u);
                const bool defer_chk = do_chk && (cmd.spec_verify_mode == 2u) && (r_u > 1u);
                const bool imm_chk = do_chk && !defer_chk && (r_u > 1u);

                if (fuse_qk_in_ssm) {
                    if (s0_prefetched) {
                        gdp_noc0_drain(s0_pref_rd);
                        s0_prefetched = false;
                    } else {
                        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                        read_ssm_state(h, dv0, src_slot, l_st, nv >> 2, rd_issued);
                        gdp_noc0_drain(rd_issued);
                    }
                    uint32_t wr_issued = has_ssm_wr ? ssm_wr_issued : PHYS_RD32(kNoc1WrAck);
                    bool has_wr = true;
                    const uint32_t seq = launch_fused_ssm(nv, r_u, dv0, l_st, l_in, l_out, 0u,
                                                          (defer_chk && sg == 0u) ? NC_GDP_SSM_SAVE_K_CHK : 0u);
                    stream_fused_ssm_in(au, h, r_u, false, 0u, 0u, false, wr_issued, has_wr);

                    // Early o release (d.o_ready >= 1): push o + flag to ONORM WHILE TRISC2 packs S + K0..K2!
                    volatile NcGdpOpDesc &d = gdp_op_desc();
                    while (d.o_ready < 1u) {
                        FENCE();
                    }
                    FENCE();
                    unpack_ssm_o((const uint16_t *)l_out, (uint16_t *)l_ouser, r_u);

                    const uint32_t o_wr_b = ((r_u * nv * 2u) + 15u) & ~15u;
                    const uint32_t onorm_r = gdp_onorm_rank_ex(au, h, nc, onorm_split_dual);
                    push_ssm_o(onorm_r, kGdpL1SsmO + sg * slice_o_stride, l_ouser, o_wr_b, kGdpFlagSsmO + sg * 16u,
                               wr_issued);
                    dec_wait_gdp_op(seq);
                    FENCE();
                    const uint32_t dst_slot = do_chk ? ((cmd.gdp_dst_slot[u][r_u - 1u] != 0u)
                                                            ? (uint32_t(cmd.gdp_dst_slot[u][r_u - 1u]) - 1u)
                                                            : (u + NC_MAX_BATCH))
                                                     : (cmd.user_commit_state[u] ? src_slot : (u + NC_MAX_BATCH));
                    write_ssm_state(h, dv0, dst_slot, l_st, nv >> 2, wr_issued);
                    if (defer_chk && sg == 0u) {
                        issue_defer_replay(u, h, r_u, l_in, wr_issued);
                    }
                    ssm_wr_issued = wr_issued;
                    has_ssm_wr = true;
                    continue;
                }

                if (direct_all && !imm_chk) {
                    // Prefetch S (DRAM) IMMEDIATELY — 100% overlapped with conv + qknorm on idle/non-qknorm cores!
                    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                    read_ssm_state(h, dv0, src_slot, l_st, nv >> 2, rd_issued);
                    if (gdp_lockfree) {
                        while (*(const volatile uint32_t *)kGdpFlagQkDone != gdp_ep ||
                               *(const volatile uint32_t *)(kGdpFlagVDone + 0u) != gdp_ep ||
                               *(const volatile uint32_t *)(kGdpFlagVDone + 16u) != gdp_ep ||
                               *(const volatile uint32_t *)(kGdpFlagVDone + 32u) != gdp_ep) {
                            FENCE();
                        }
                        FENCE();
                    }
                    load_direct_pkt(au, h, r_u, rd_issued);
                    gdp_noc0_drain(rd_issued);

                    volatile NcGdpOpDesc &d = gdp_op_desc();
                    d.p0 = nv;
                    d.p1 = 1u;
                    d.p2 = 16u;
                    d.p3 = r_u;
                    d.p4 = 0xA000u;
                    d.p5 = 0x1000u;
                    d.p6 = dv0;
                    d.addr0 = l_st;
                    d.addr1 = l_in;
                    d.addr2 = l_out;
                    d.addr3 = 0u;
                    const uint32_t seq = dec_launch_gdp_op(NC_WCMD_GDP_SSM);
                    FENCE();
                    d.w_ready = 1u;
                    FENCE();

                    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                    if (defer_chk && sg == 0u) {
                        issue_defer_replay(u, h, r_u, l_in, wr_issued);
                    }
                    dec_wait_gdp_op(seq);
                    FENCE();
                    unpack_ssm_o((const uint16_t *)l_out, (uint16_t *)l_ouser, r_u);

                    const uint32_t o_wr_b = ((r_u * nv * 2u) + 15u) & ~15u;
                    const uint32_t onorm_r = gdp_onorm_rank_ex(au, h, nc, onorm_split_dual);
                    push_ssm_o(onorm_r, kGdpL1SsmO + sg * slice_o_stride, l_ouser, o_wr_b,
                               gdp_lockfree ? (kGdpFlagSsmO + sg * 16u) : 0u, wr_issued);
                    const uint32_t dst_slot = do_chk ? ((cmd.gdp_dst_slot[u][r_u - 1u] != 0u)
                                                            ? (uint32_t(cmd.gdp_dst_slot[u][r_u - 1u]) - 1u)
                                                            : (u + NC_MAX_BATCH))
                                                     : (cmd.user_commit_state[u] ? src_slot : (u + NC_MAX_BATCH));
                    write_ssm_state(h, dv0, dst_slot, l_st, nv >> 2, wr_issued);
                    if (gdp_lockfree) {
                        ssm_wr_issued = wr_issued;
                        has_ssm_wr = true;
                    } else {
                        gdp_noc1_drain(wr_issued);
                    }
                    continue;
                }

                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                read_ssm_state(h, dv0, src_slot, l_st, nv >> 2, rd_issued);
                if (l1_fast) {
                    for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
                        const uint32_t qk_rank = 67u + h * t_chunks + tc;
                        if (qk_rank == rank) {
                            gdp_copy_u32(l_dbtmp + tc * 512u, kGdpL1Pkt + 0x8000u, 128u);
                        } else {
                            noc0_read_chunked(c.all_coords[qk_rank], kGdpL1Pkt + 0x8000u, l_dbtmp + tc * 512u, 512u, 7u,
                                              vc, rd_issued);
                        }
                    }
                } else {
                    for (uint32_t hh = 0u; hh < 3u; ++hh) {
                        const uint32_t v_cb = 48u + h * 3u + hh;
                        noc0_read_chunked(c.dram_noc0[0], conv_out_dram + v_cb * 4096u, l_vtmp + hh * 4096u,
                                          m_rows * 128u, 7u, vc, rd_issued);
                    }
                    for (uint32_t tc = 0u; tc < t_chunks; ++tc) {
                        noc0_read_chunked(c.dram_noc0[0], qknorm_dram + (h * 2u + tc) * 0x8400u + 0x8000u,
                                          l_dbtmp + tc * 512u, 512u, 7u, vc, rd_issued);
                    }
                }
                gdp_noc0_drain(rd_issued);

                const uint32_t win_sz = imm_chk ? 1u : 16u;
                const uint32_t n_win = imm_chk ? r_u : ((r_u + 15u) >> 4);
                const uint32_t last_wt = imm_chk ? 1u : (r_u - (n_win - 1u) * 16u);
                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = nv;
                d.p1 = n_win;
                d.p2 = win_sz;
                d.p3 = last_wt;
                d.p4 = 0xA000u;
                d.p5 = 0x1000u | (imm_chk ? 1u : 0u);
                d.p6 = dv0;
                d.addr0 = l_st;
                d.addr1 = l_in;
                d.addr2 = l_out;
                d.addr3 = imm_chk ? l_st_chk : 0u;
                const uint32_t seq = dec_launch_gdp_op(NC_WCMD_GDP_SSM);

                uint32_t drained = 0u;
                auto drain_ready_ssm = [&]() {
                    while (drained < d.o_ready) {
                        FENCE();
                        const uint32_t wt_d = (drained + 1u < n_win) ? win_sz : last_wt;
                        unpack_ssm_o((const uint16_t *)(l_out + (drained & 1u) * 0x1000u),
                                     (uint16_t *)l_ouser + (drained * win_sz) * nv, wt_d);
                        ++drained;
                        d.o_free = drained;
                        FENCE();
                    }
                };

                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                for (uint32_t wi = 0u; wi < n_win; ++wi) {
                    while (wi >= 2u && d.w_free <= (wi - 2u)) {
                        drain_ready_ssm();
                        FENCE();
                    }
                    const uint32_t wt = (wi + 1u < n_win) ? win_sz : last_wt;
                    const uint32_t k0 = wi * win_sz;
                    const uint32_t sbase = l_in + (wi & 1u) * 0xA000u;

                    uint32_t w_rd = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t k = 0u; k < wt;) {
                        const uint32_t m0 = u_toks[au][k0 + k];
                        const uint32_t tc = m0 >> 4;
                        const uint32_t tm0 = m0 & 15u;
                        uint32_t run = 1u;
                        while (k + run < wt && uint32_t(u_toks[au][k0 + k + run]) == (m0 + run) && (tm0 + run) < 16u) {
                            ++run;
                        }
                        const uint32_t nb = run * 512u;
                        if (l1_fast) {
                            const uint32_t qk_rank = 67u + h * t_chunks + tc;
                            for (uint32_t v = 0u; v < 4u; ++v) {
                                const uint32_t sa = kGdpL1Pkt + v * 0x2000u + tm0 * 512u;
                                const uint32_t da = sbase + v * 0x2000u + k * 512u;
                                if (qk_rank == rank) {
                                    gdp_copy_u32(da, sa, nb >> 2);
                                } else {
                                    noc0_read_chunked(c.all_coords[qk_rank], sa, da, nb, 7u, vc, w_rd);
                                }
                            }
                        } else {
                            const uint32_t pbase = qknorm_dram + (h * 2u + tc) * 0x8400u;
                            for (uint32_t v = 0u; v < 4u; ++v) {
                                noc0_read_chunked(c.dram_noc0[0], pbase + v * 0x2000u + tm0 * 512u,
                                                  sbase + v * 0x2000u + k * 512u, nb, 7u, vc, w_rd);
                            }
                        }
                        k += run;
                    }
                    if (l1_fast) {
                        for (uint32_t k = 0u; k < wt;) {
                            const uint32_t m0 = u_toks[au][k0 + k];
                            uint32_t run = 1u;
                            while (k + run < wt && uint32_t(u_toks[au][k0 + k + run]) == (m0 + run)) {
                                ++run;
                            }
                            for (uint32_t hh = 0u; hh < 3u; ++hh) {
                                const uint32_t v_rank = 49u + h * 3u + hh;
                                const uint32_t sa = kGdpL1ConvV + m0 * 128u;
                                const uint32_t da = sbase + 0x8200u + hh * 2048u + k * 128u;
                                if (v_rank == rank) {
                                    gdp_copy_u32(da, sa, run * 32u);
                                } else {
                                    noc0_read_chunked(c.all_coords[v_rank], sa, da, run * 128u, 7u, vc, w_rd);
                                }
                            }
                            k += run;
                        }
                    }
                    auto *d_dst = (float *)(sbase + 0x8000u);
                    auto *b_dst = (float *)(sbase + 0x8100u);
                    for (uint32_t k = 0u; k < wt; ++k) {
                        const uint32_t m = u_toks[au][k0 + k];
                        const auto *dbp = (const float *)(l_dbtmp + (m >> 4) * 512u);
                        const uint32_t tm = m & 15u;
                        d_dst[k] = dbp[tm];
                        b_dst[0u * 16u + k] = dbp[64u + 0u * 16u + tm];
                        b_dst[1u * 16u + k] = dbp[64u + 1u * 16u + tm];
                        b_dst[2u * 16u + k] = dbp[64u + 2u * 16u + tm];
                        if (!l1_fast) {
                            for (uint32_t hh = 0u; hh < 3u; ++hh) {
                                gdp_copy_u32(sbase + 0x8200u + hh * 2048u + k * 128u + dv0 * 2u,
                                             l_vtmp + hh * 4096u + m * 128u + dv0 * 2u, nv_words);
                            }
                        }
                    }
                    gdp_noc0_drain(w_rd);
                    d.w_ready = wi + 1u;
                    FENCE();

                    if (defer_chk && sg == 0u) {
                        if (l1_fast) {
                            issue_defer_replay(u, h, r_u, sbase, wr_issued);
                        } else {
                            for (uint32_t hh = 0u; hh < 3u; ++hh) {
                                for (uint32_t k = 0u; k < r_u; ++k) {
                                    gdp_copy_u32(l_st_chk + hh * 512u + k * 128u,
                                                 l_vtmp + hh * 4096u + uint32_t(u_toks[au][k]) * 128u, 32u);
                                }
                            }
                            gdp_copy_u32(l_st_chk + 0x600u, sbase + 0x8000u, 16u);
                            gdp_copy_u32(l_st_chk + 0x640u, sbase + 0x8100u, 48u);
                            FENCE();
                            const uint32_t pkt_id = (gi * 8u + u) * 6u + h;
                            const uint32_t pkt_ch = pkt_id & 7u;
                            const uint32_t pkt_dram =
                                c.pf_scratch_dram_addr + kDecScr8GdpReplay + (pkt_id >> 3) * 8192u;
                            const uint32_t k_bytes = r_u * 512u;
                            gdp_noc1_write_fast(c.dram_noc1[pkt_ch], pkt_dram + 0x0000u, sbase + 0x2000u, k_bytes, vc,
                                                wr_issued);
                            gdp_noc1_write_fast(c.dram_noc1[pkt_ch], pkt_dram + 0x0800u, sbase + 0x4000u, k_bytes, vc,
                                                wr_issued);
                            gdp_noc1_write_fast(c.dram_noc1[pkt_ch], pkt_dram + 0x1000u, sbase + 0x6000u, k_bytes, vc,
                                                wr_issued);
                            gdp_noc1_write_fast(c.dram_noc1[pkt_ch], pkt_dram + 0x1800u, l_st_chk, 1792u, vc,
                                                wr_issued);
                        }
                    }
                    drain_ready_ssm();
                }
                while (drained < n_win) {
                    drain_ready_ssm();
                    FENCE();
                }
                dec_wait_gdp_op(seq);

                if (l1_fast) {
                    const uint32_t o_wr_b = ((r_u * nv * 2u) + 15u) & ~15u;
                    const uint32_t onorm_r = gdp_onorm_rank_ex(au, h, nc, onorm_split_dual);
                    const uint32_t o_dst = kGdpL1SsmO + sg * slice_o_stride;
                    if (onorm_r == rank) {
                        gdp_copy_u32(o_dst, l_ouser, o_wr_b >> 2);
                        FENCE();
                    } else {
                        gdp_noc1_write_fast(c.all_coords[onorm_r], o_dst, l_ouser, o_wr_b, vc, wr_issued);
                    }
                } else {
                    const uint32_t o_wr_b = ((r_u * nv * 2u) + 63u) & ~63u;
                    gdp_noc1_write_fast(c.dram_noc1[0], ssm_o_dram + (u * n_slices + sl) * slice_o_stride, l_ouser,
                                        o_wr_b, vc, wr_issued);
                }
                if (imm_chk) {
                    for (uint32_t tk = 0u; tk < r_u; ++tk) {
                        const uint32_t ds = (cmd.gdp_dst_slot[u][tk] != 0u) ? (uint32_t(cmd.gdp_dst_slot[u][tk]) - 1u)
                                                                            : (u + NC_MAX_BATCH);
                        const uint32_t src_chk = l_st_chk + tk * nv * 512u;
                        for (uint32_t k = 0u; k < (nv >> 2); ++k) {
                            const uint32_t sl4 = h * 16u + (dv0 >> 2) + k;
                            gdp_noc1_write_fast(c.dram_noc1[sl4 & 7u],
                                                ld.state_primary_addr + ds * ld.state_primary_stride +
                                                    (sl4 >> 3) * 2048u,
                                                src_chk + k * 2048u, 2048u, vc, wr_issued);
                        }
                    }
                } else {
                    const uint32_t dst_slot = do_chk ? ((cmd.gdp_dst_slot[u][r_u - 1u] != 0u)
                                                            ? (uint32_t(cmd.gdp_dst_slot[u][r_u - 1u]) - 1u)
                                                            : (u + NC_MAX_BATCH))
                                                     : (cmd.user_commit_state[u] ? src_slot : (u + NC_MAX_BATCH));
                    for (uint32_t k = 0u; k < (nv >> 2); ++k) {
                        const uint32_t sl4 = h * 16u + (dv0 >> 2) + k;
                        gdp_noc1_write_fast(c.dram_noc1[sl4 & 7u],
                                            ld.state_primary_addr + dst_slot * ld.state_primary_stride +
                                                (sl4 >> 3) * 2048u,
                                            l_st + k * 2048u, 2048u, vc, wr_issued);
                    }
                }
                gdp_noc1_drain(wr_issued);
            }
        }
    }
    if (!gdp_lockfree) {
        sync_chip();
    }

    // Step 5: 3-TRISC Batched SFPU RMSNormGated(group_size=64, silu, eps=1e-5) -> direct tiled write to all rect
    // leaders (Core 0 kGdpL1YLead + non-0 leaders kGdpL1YRect) -> parallel disjoint-rect mcast (ZERO sync_chip!).
    uint32_t y_ldr[4]{};
    bool y_is_ldr = false;
    uint32_t y_my_ri = 0u;
    uint32_t y_nr = 1u;
    uint32_t y_ep = 0u;
    uint32_t my_y_l1 = kGdpL1YLead;
    bool has_onorm = false;
    const bool use_y_rect = (l1_fast && n_act > 0u);
    if (use_y_rect) {
        y_nr = c.num_rects;
        y_my_ri = dec_rect_leaders(y_ldr, y_is_ldr);
        y_ep = ++g_rect_mcast_epoch;
        my_y_l1 = (rank == 0u) ? kGdpL1YLead : kGdpL1YRect;
        // Zero unused padding rows in last X_ACT group on each rect leader (100% disjoint from ONORM row writes!)
        if (y_is_ldr && m_rows > 1u && (m_rows & 7u) != 0u) {
            const uint32_t g_last = (m_rows - 1u) >> 3;
            const uint32_t r_pad = m_rows & 7u;
            const uint32_t g_base = my_y_l1 + g_last * 6144u;
            for (uint32_t kt = 0u; kt < 24u; ++kt) {
                auto *zp = (uint32_t *)(g_base + kt * 256u + r_pad * 32u);
                const uint32_t nw = (8u - r_pad) * 8u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    zp[w] = 0u;
                }
            }
            FENCE();
        }
    }
    if (n_act > 0u) {
        const uint32_t nv_words = nv >> 1;
        if (l1_fast) {
            // Guaranteed fallback if Pass-2 Gate landed during Tier-1 SSM (otherwise already sent early in stream_fused_ssm_in!)
            try_notify_gate(true, ssm_wr_issued, has_ssm_wr);
            uint32_t au = 0u;
            uint32_t h = 0u;
            if (onorm_split_dual) {
                if (rank >= 73u && rank < 97u) {
                    has_onorm = true;
                    const uint32_t j = rank - 73u;
                    au = j / 6u;
                    h = j - au * 6u;
                } else if (rank >= 43u && rank < 43u + (n_act - 4u) * 6u) {
                    has_onorm = true;
                    const uint32_t j = rank - 43u;
                    au = 4u + j / 6u;
                    h = j - (au - 4u) * 6u;
                }
            } else {
                const uint32_t hi_base = (nc >= 115u) ? 97u : 1u;
                if (rank >= 67u && rank < 97u && (rank - 67u) < n_act * 6u) {
                    has_onorm = true;
                    const uint32_t j = rank - 67u;
                    au = j / 6u;
                    h = j - au * 6u;
                } else if (kDecModeB8 && n_act > 5u && rank >= hi_base && (rank - hi_base) < (n_act - 5u) * 6u) {
                    has_onorm = true;
                    const uint32_t j = rank - hi_base;
                    au = 5u + j / 6u;
                    h = j - (au - 5u) * 6u;
                }
            }
            if (has_onorm) {
                const uint32_t r_u = u_cnt[au];
                // Disjoint from l_st (+0x0000), l_st1 (+0x2000), and kGdpL1ConvV (+0x20000)!
                const uint32_t l_o = NC_DEC_SCRATCH_ADDR + 0x1B000u;    // <= 4 KiB
                const uint32_t l_g = NC_DEC_SCRATCH_ADDR + 0x1C000u;    // <= 4 KiB
                const uint32_t l_y = NC_DEC_SCRATCH_ADDR + 0x1D000u;    // <= 4 KiB
                const uint32_t l_gtmp = NC_DEC_SCRATCH_ADDR + 0x1E000u; // <= 4 KiB (reused for tiled y pack)
                const uint32_t l_nw = NC_DEC_SCRATCH_ADDR + 0x1FC00u;   // 256 B (non-pinned ranks only)

                if (gdp_lockfree && rank != 67u + h) {
                    while (*(const volatile uint32_t *)kGdpFlagGateReady != gdp_ep) {
                        FENCE();
                    }
                    FENCE();
                }
                const uint32_t nw_addr = prep_onorm_gate_nw(au, h, r_u, l_g, l_gtmp, l_nw);
                FENCE();

                const bool stream_onorm = (gdp_lockfree && fuse_qk_in_ssm && my_ssm_job == 0xFFFFFFFFu);
                uint32_t onorm_seq = 0u;
                if (stream_onorm) {
                    volatile NcGdpOpDesc &d = gdp_op_desc();
                    d.p0 = r_u | NC_GDP_ONORM_STREAM_O;
                    d.addr0 = nw_addr;
                    d.addr1 = l_o;
                    d.addr2 = l_g;
                    d.addr3 = l_y;
                    onorm_seq = dec_launch_gdp_op(NC_WCMD_GDP_ONORM);
                }

                if (gdp_lockfree) {
                    const uint32_t n_o_wait = use_dual_sub ? 2u : slices_per_head;
                    const volatile uint32_t *of = (const volatile uint32_t *)kGdpFlagSsmO;
                    for (uint32_t i = 0u; i < n_o_wait; ++i) {
                        while (of[i * 4u] != gdp_ep) {
                            FENCE();
                        }
                    }
                    FENCE();
                }
                gdp_onorm_gather_o_o2(l_o, slice_o_stride, slices_per_head, r_u, nv_words);
                FENCE();

                if (stream_onorm) {
                    gdp_op_desc().w_ready = 1u;
                    FENCE();
                    dec_wait_gdp_op(onorm_seq);
                } else {
                    volatile NcGdpOpDesc &d = gdp_op_desc();
                    d.p0 = r_u;
                    d.addr0 = nw_addr;
                    d.addr1 = l_o;
                    d.addr2 = l_g;
                    d.addr3 = l_y;
                    dec_wait_gdp_op(dec_launch_gdp_op(NC_WCMD_GDP_ONORM));
                }

                uint32_t wr_issued = has_ssm_wr ? ssm_wr_issued : PHYS_RD32(kNoc1WrAck);
                auto write_y_to_leaders = [&](uint32_t off_b, uint32_t src_a, uint32_t nb) {
                    dec_write_to_rect_leaders(y_ldr, y_nr, kGdpL1YLead + off_b, kGdpL1YRect + off_b, src_a, nb, vc,
                                              wr_issued);
                };
                if (m_rows == 1u) {
                    write_y_to_leaders(h * 128u, l_y, 128u);
                } else {
                    // Direct tiled write into ALL rect leaders ([g][kt][8][16] BF16) — DELETES local_tile_x_5r + sync_chip!
                    uint32_t pack_off = 0u;
                    for (uint32_t k = 0u; k < r_u;) {
                        const uint32_t m0 = u_toks[au][k];
                        const uint32_t g = m0 >> 3;
                        const uint32_t r0 = m0 & 7u;
                        uint32_t run = 1u;
                        while (k + run < r_u && uint32_t(u_toks[au][k + run]) == (m0 + run) && (r0 + run) < 8u) {
                            ++run;
                        }
                        const uint32_t off_g = g * 6144u + r0 * 32u;
                        const uint32_t run_b = run * 32u;
                        for (uint32_t sub = 0u; sub < 4u; ++sub) {
                            const uint32_t off_a = off_g + (h * 4u + sub) * 256u;
                            if (run == 1u) {
                                write_y_to_leaders(off_a, l_y + k * 128u + sub * 32u, 32u);
                            } else {
                                const uint32_t pk = l_gtmp + pack_off;
                                pack_off += run_b;
                                gdp_onorm_pack_run_o2(pk, l_y, k, sub, run);
                                FENCE();
                                write_y_to_leaders(off_a, pk, run_b);
                            }
                        }
                        k += run;
                    }
                }
                gdp_noc1_drain(wr_issued);
                FENCE();
                dec_atomic_inc_rect_leaders(y_ldr, y_nr, kDecRectGrpArr + 0u, true);
                has_ssm_wr = false;
            }
            if (has_ssm_wr) {
                gdp_noc1_drain(ssm_wr_issued);
                has_ssm_wr = false;
            }
            // Signal rect leaders that rank < m_rows has finished draining conv/SSM writes before Step 6 wo touches SCRATCH!
            if (rank < m_rows) {
                dec_atomic_inc_rect_leaders(y_ldr, y_nr, kDecRectGrpArr + 16u, true);
            }
        } else {
            const uint32_t total_jobs = n_act * 6u;
            const uint32_t l_onw = NC_DEC_SCRATCH_ADDR + 0x0000u;
            const uint32_t l_osrc = NC_DEC_SCRATCH_ADDR + 0x1000u;
            const uint32_t l_o = NC_DEC_SCRATCH_ADDR + 0x5000u;
            const uint32_t l_g = NC_DEC_SCRATCH_ADDR + 0x6000u;
            const uint32_t l_y = NC_DEC_SCRATCH_ADDR + 0x7000u;
            if (rank < total_jobs) {
                noc0_read_sync(c.dram_noc0[0], ld.meta_dram_addr + mh.off_gdp_o_norm, l_onw, 384u * 4u);
            }
            for (uint32_t job = rank; job < total_jobs; job += nc) {
                const uint32_t au = job / 6u;
                const uint32_t h = job - au * 6u;
                const uint32_t u = act_u[au];
                const uint32_t r_u = u_cnt[au];
                const uint32_t o_rd_b = ((r_u * nv * 2u) + 63u) & ~63u;
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                for (uint32_t sg = 0u; sg < slices_per_head; ++sg) {
                    const uint32_t sl = h * slices_per_head + sg;
                    noc0_read_chunked(c.dram_noc0[0], ssm_o_dram + (u * n_slices + sl) * slice_o_stride,
                                      l_osrc + sg * 1024u, o_rd_b, 8u, vc, rd_issued);
                }
                for (uint32_t k = 0u; k < r_u; ++k) {
                    const uint32_t m = u_toks[au][k];
                    noc0_read_chunked(c.dram_noc0[0], qkv_dram + (m * 4608u + 4224u + h * 64u) * 2u, l_g + k * 128u,
                                      128u, 8u, vc, rd_issued);
                }
                gdp_noc0_drain(rd_issued);
                for (uint32_t sg = 0u; sg < slices_per_head; ++sg) {
                    for (uint32_t k = 0u; k < r_u; ++k) {
                        gdp_copy_u32(l_o + k * 128u + sg * nv * 2u, l_osrc + sg * 1024u + k * nv * 2u, nv_words);
                    }
                }
                FENCE();
                volatile NcGdpOpDesc &d = gdp_op_desc();
                d.p0 = r_u;
                d.addr0 = l_onw + h * 256u;
                d.addr1 = l_o;
                d.addr2 = l_g;
                d.addr3 = l_y;
                dec_wait_gdp_op(dec_launch_gdp_op(NC_WCMD_GDP_ONORM));

                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                for (uint32_t k = 0u; k < r_u; ++k) {
                    const uint32_t m = u_toks[au][k];
                    gdp_noc1_write_fast(c.dram_noc1[0], y_dram + (m * 384u + h * 64u) * 2u, l_y + k * 128u, 128u, vc,
                                        wr_issued);
                }
                gdp_noc1_drain(wr_issued);
            }
        }
    }
    uint32_t t_g2 = 0u;
    if (use_y_rect) {
        const uint32_t mcast_b = (m_rows == 1u) ? 768u : (((m_rows + 7u) >> 3) * 6144u);
        if (y_is_ldr) {
            const uint32_t n_onorm_rem = n_act * 6u - (has_onorm ? 1u : 0u);
            if (n_onorm_rem > 0u) {
                g_rect_grp_target[0] += n_onorm_rem;
                const uint32_t tgt0 = g_rect_grp_target[0];
                while ((int32_t)(*(const volatile uint32_t *)(kDecRectGrpArr + 0u) - tgt0) < 0) {
                    FENCE();
                }
                FENCE();
            }
            nc_prof_add(rank, 1u, wall_clock() - t_g1);
            t_g2 = wall_clock();
            *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = my_y_l1;
            FENCE();
            noc0_mcast_rect(y_my_ri, NC_DEC_X_ACT_ADDR, my_y_l1, mcast_b, false);
            const uint32_t n_own_rem = m_rows - ((rank < m_rows) ? 1u : 0u);
            if (n_own_rem > 0u) {
                g_rect_grp_target[1] += n_own_rem;
                const uint32_t tgt1 = g_rect_grp_target[1];
                while ((int32_t)(*(const volatile uint32_t *)(kDecRectGrpArr + 16u) - tgt1) < 0) {
                    FENCE();
                }
                FENCE();
            }
            rect_epoch_release(true, y_my_ri, y_ep);
        } else {
            rect_epoch_release(false, y_my_ri, y_ep);
            nc_prof_add(rank, 1u, wall_clock() - t_g1);
            t_g2 = wall_clock();
        }
    } else {
        sync_chip();
        nc_prof_add(rank, 1u, wall_clock() - t_g1);
        t_g2 = wall_clock();
        if (!l1_fast) {
            broadcast_x_to_all(y_dram, true, m_rows, 384u);
        }
    }

    // Step 6: run wo (direct 4-hub scatter @ quad_hub_out!) -> AllReduce!
    const OutSink wo_sink = strip_major ? OutSink::LeadL1Bf16StripMajor : OutSink::LeadL1Bf16;
    const bool wo_row_gather = (kDecModeB8 && l1_fast && !strip_major && m_rows >= 8u && m_rows <= 32u && nc >= m_rows);
    if (leave_ag_in_y_l1 && (kDecModeB1 || m_rows <= 8u)) {
        const uint32_t bytes_pad = m_rows * NC_DIM * 2u;
        const uint32_t wo_dst = NC_DEC_Y_L1_ADDR + c.chip_rank * bytes_pad;
        if (wo_row_gather) {
            run_gdp_wo_row_gather(ld.mixer_wo_addr, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_WO), m_rows, wo_dst, gdp_ep);
        } else {
            run_mvmul_strips(ld.mixer_wo_addr, 192u, 384u >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_WO), m_rows, 0u,
                             wo_sink, wo_dst, NC_DIM);
            sync_chip();
        }
        if (use_y_rect && y_is_ldr) {
            *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
            FENCE();
        }
        nc_prof_add(rank, 0u, wall_clock() - t_g2);
        const uint32_t t_g3 = wall_clock();
        if (c.num_chips > 1u) {
            if (rank == 0u) {
                erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, bytes_pad, bytes_pad);
            }
            if (m_rows > 1u || strip_major) {
                mcast_release();
            }
        }
        nc_prof_add(rank, 2u, wall_clock() - t_g3);
        return;
    }
    if (wo_row_gather) {
        run_gdp_wo_row_gather(ld.mixer_wo_addr, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_WO), m_rows, NC_DEC_SCRATCH_ADDR,
                              gdp_ep, quad_hub_out);
    } else {
        const OutSink wo_sink_q = (quad_hub_out && !strip_major) ? OutSink::QuadHubBf16 : wo_sink;
        run_mvmul_strips(ld.mixer_wo_addr, 192u, 384u >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_WO), m_rows, 0u, wo_sink_q,
                         NC_DEC_SCRATCH_ADDR, NC_DIM);
        sync_chip();
    }
    if (use_y_rect && y_is_ldr) {
        *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
        FENCE();
    }
    nc_prof_add(rank, 0u, wall_clock() - t_g2);

    if (!defer_ar) {
        const uint32_t t_g3 = wall_clock();
        erisc_all_reduce_bf16_chip((uint16_t *)NC_DEC_SCRATCH_ADDR, m_rows * NC_DIM, NC_DEC_Y_L1_ADDR);
        nc_prof_add(rank, 2u, wall_clock() - t_g3);
    }
}

// ============================================================================
// 3. DSA Sparse MQA + UE8M0 FP8 Lightning Indexer (8 blocks, topk=2048)
// ============================================================================
// Flush a full 16-token DsaTail (K[16,256] BF16, V[16,256] BF16, K_idx[16,128] BF16) on Core 0
// into the unified 256-token paged BFP8 KV+Indexer block (10,880 B on DRAM channel `blk_in_page & 7`).
[[gnu::noinline, gnu::optimize("Os")]] static void flush_dsa_tail_to_page(const NcLayerDesc &ld, uint32_t tail_dram,
                                                                          uint32_t page_id,
                                                     uint32_t blk_in_page, uint32_t vc = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    auto *tail_buf = (uint16_t *)NC_DEC_SCRATCH_ADDR;           // 20,480 B
    auto *blk_out = (uint8_t *)(NC_DEC_SCRATCH_ADDR + 0x6000u); // 10,880 B
    const uint32_t rd_t = PHYS_RD32(kNoc0RdResp) + 2u;
    noc0_read_raw(c.dram_noc0[0], tail_dram, (uint32_t)(uintptr_t)tail_buf, 16384u, 0u, vc & 3u);
    noc0_read_raw(c.dram_noc0[0], tail_dram + 16384u, (uint32_t)(uintptr_t)tail_buf + 16384u, 4096u, 1u, vc & 3u);
    dec_wait_noc0(rd_t, 0x03u);
    FENCE();

    nc_dsa_util::pack_bfp8_16tok_kv_idx_int(tail_buf, tail_buf + 4096u, tail_buf + 8192u, blk_out);
    FENCE();

    const uint32_t ch = blk_in_page & 7u;
    const uint32_t ch_slot = blk_in_page >> 3;
    const uint32_t dst_addr = ld.state_primary_addr + page_id * ld.state_primary_stride + ch_slot * NC_DSA_BLK_BYTES;
    noc1_write_sync(c.dram_noc1[ch], dst_addr, (uint32_t)(uintptr_t)blk_out, NC_DSA_BLK_BYTES, vc & 3u);
}

// Static lazy-pinning of ALL 8 target DSA layers' 48 KiB (qw+qb+wp) + 1 KiB (kn) on free cores rank 104..111 (nc >= 112).
// Uses 0x120000..0x12C400 (49 KiB) on rank 104..111 ONLY (100% free: GDP pins on rank 1..96, Worktree A >= 0x14B000).
static constexpr uint32_t kDsaPinQwpL1 = 0x120000u; // 48 KiB: qw[12K] + qb[12K] + wp[24K]
static constexpr uint32_t kDsaPinKnL1 = 0x12C000u;  //  1 KiB: kn_w[512] + kn_b[512]

// 16B-aligned lock-free DSA arrival flags inside NC_DEC_SCALAR_ADDR + 0x700..0x15FF (< NC_DEC_STREAMS_ADDR).
// Temporally disjoint from Step 6e kMqaS1Flag (which runs after Step 6c mcast_release and resets before Step 6d sync).
static constexpr uint32_t kDsaFlagVal0 = NC_DEC_SCALAR_ADDR + 0x700u;  //  1 x 16 B: sender value slot 0
static constexpr uint32_t kDsaFlagVal1 = NC_DEC_SCALAR_ADDR + 0x710u;  //  1 x 16 B: sender value slot 1 (disjoint in Step 6b)
static constexpr uint32_t kDsaFlagVal2 = NC_DEC_SCALAR_ADDR + 0x720u;  //  1 x 16 B: sender value slot 2
static constexpr uint32_t kDsaKsFlag = NC_DEC_SCALAR_ADDR + 0x730u;    //  2 x 16 B: Step 4 ks=3 p=1,2 arrival flags
static constexpr uint32_t kDsaQidxFlag = NC_DEC_SCALAR_ADDR + 0x750u;  //  1 x 16 B: Step 4 fused direct qidx atomic
static constexpr uint32_t kDsaPreFlag = NC_DEC_SCALAR_ADDR + 0x760u;   //  1 x 16 B: Step 1 qwp-ready epoch
static constexpr uint32_t kDsaKidxArr = NC_DEC_SCALAR_ADDR + 0x770u;   //  1 x 16 B: Step 3->4 k_idx arrival atomic
static constexpr uint32_t kDsaHubArr = NC_DEC_SCALAR_ADDR + 0x800u;      // 1 x 16 B: Step 6b/6c tree hub arrival atomic
static constexpr uint32_t kDsaWrkArr = NC_DEC_SCALAR_ADDR + 0x810u;      // 1 x 16 B: Step 6b/6c worker/hub->collector
static constexpr uint32_t kDsaLeadHistArr = NC_DEC_SCALAR_ADDR + 0x820u; // 1 x 16 B: Step 6b hist collector->Core 0
static constexpr uint32_t kDsaLeadMetaArr = NC_DEC_SCALAR_ADDR + 0x830u; // 1 x 16 B: Step 6b user-lead meta->Core 0
static constexpr uint32_t kDsaLeadColArr = NC_DEC_SCALAR_ADDR + 0x840u;  // 1 x 16 B: Step 6b/6c cand/mask col->Core 0
static_assert((kDsaFlagVal0 & 15u) == 0u && (kDsaFlagVal1 & 15u) == 0u && (kDsaFlagVal2 & 15u) == 0u,
              "DSA flag sender slots must be 16B aligned");
static_assert((kDsaKsFlag & 15u) == 0u && (kDsaQidxFlag & 15u) == 0u && (kDsaPreFlag & 15u) == 0u &&
                  (kDsaKidxArr & 15u) == 0u && (kDsaHubArr & 15u) == 0u && (kDsaWrkArr & 15u) == 0u &&
                  (kDsaLeadHistArr & 15u) == 0u && (kDsaLeadMetaArr & 15u) == 0u && (kDsaLeadColArr & 15u) == 0u,
              "DSA arrival flags must be 16B aligned");
static_assert(kDsaKidxArr + 16u <= kDsaHubArr, "kDsaKidxArr overlaps kDsaHubArr");
static uint32_t g_dsa_pre_ep = 0u;
static_assert(kDsaLeadColArr + 16u <= NC_DEC_STREAMS_ADDR, "kDsaLeadColArr overlaps NC_DEC_STREAMS_ADDR");

// Shared deterministic DSA indexer/collector geometry helper (100% identical on workers and Core 0).
static inline void dsa_calc_idx_geom(uint32_t n_act_u, uint32_t unc, uint32_t ru, uint32_t chip_nblks,
                                     uint32_t &n_wrk_out, uint32_t &n_bc_out, uint32_t &n_hist_col_out,
                                     uint32_t &col_nc_out) {
    const uint32_t min_inc = (chip_nblks + 511u) >> 9;
    uint32_t inc = unc;
    if (n_act_u == 1u) {
        if (chip_nblks > 512u) {
            inc = 96u;
        } else if (chip_nblks > 192u) {
            inc = 64u;
        } else {
            inc = 32u;
        }
    } else if (inc > 64u) {
        inc = 64u;
    }
    if (inc < min_inc) {
        inc = min_inc;
    }
    if (inc > unc) {
        inc = unc;
    }
    n_wrk_out = (inc < chip_nblks) ? inc : chip_nblks;
    col_nc_out = (unc < ru) ? unc : ru;
    uint32_t n_bc = 1u;
    if (n_act_u == 1u && (ru == 1u || chip_nblks > 192u) && unc >= ru * 8u) {
        n_bc = 8u;
    } else if (unc >= ru * 4u) {
        n_bc = 4u;
    } else if (unc >= ru * 2u) {
        n_bc = 2u;
    }
    n_bc_out = n_bc;
    const uint32_t njobs = ru * n_bc;
    n_hist_col_out = (njobs < unc) ? njobs : unc;
}

// Local single-strip K-split 5-RISC MVMUL helper for DSA Step 4 (ks=3 idx_wq_b).
// k_start & k_tiles MUST be multiples of 4 within ONE 128-tile DRAM chunk ([0..128) or [128..192)). Resets m.k_start=0!
template <typename OnStripFn>
[[gnu::noinline, gnu::optimize("Os")]] static void
dsa_run_mvmul_ksplit(uint32_t w_dram_base, uint32_t global_s, uint32_t k_start, uint32_t k_tiles,
                     uint32_t k_total_tiles, uint32_t wfmt, uint32_t m_rows, OnStripFn &&on_strip) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t dat_b = (wfmt == NC_WFMT_BFP4) ? 128u : 256u;
    const uint32_t tile_b = 16u + dat_b;
    const uint32_t full_strip_b = k_total_tiles * tile_b;
    const uint32_t chunk0 = k_start & ~127u;
    const uint32_t ct_full = ((k_total_tiles - chunk0) < 128u) ? (k_total_tiles - chunk0) : 128u;
    const uint32_t loc_t = k_start - chunk0;
    const uint32_t rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);

    setup_mvmul_cfg(wfmt, m_rows);

    volatile NcDecMailbox &m = mb();
    m.cmd = NC_WCMD_MVMUL;
    m.num_strips = 1u;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.m_rows = m_rows;
    m.row_groups = rg;
    m.x_grp_bytes = k_total_tiles * 256u;
    m.out_mode = 0u;
    m.act_mode = 0u;
    m.k_start = k_start;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    FENCE();

    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();

    const uint32_t vc = rank & 3u;
    const uint32_t ch = global_s & 7u;
    const uint32_t ch_slot = global_s >> 3;
    const uint32_t chunk_dram = w_dram_base + ch_slot * full_strip_b + chunk0 * tile_b;
    const uint32_t exp_b = k_tiles * 16u;
    const uint32_t payload_b = k_tiles * dat_b;
    g_wring_pref_base = 0u;
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(c.dram_noc0[ch], chunk_dram + loc_t * 16u, NC_DEC2_W_RING_ADDR, exp_b, 0u, vc, rd_t);
    noc0_read_chunked(c.dram_noc0[ch], chunk_dram + ct_full * 16u + loc_t * dat_b, NC_DEC2_W_RING_ADDR + exp_b,
                      payload_b, 1u, vc, rd_t);
    dec_wait_noc0(rd_t, 0x03u);
    m.w_ready = 1u;
    FENCE();

    while (m.out_ready < 1u) {
        FENCE();
    }
    on_strip((const void *)NC_DEC2_OUT_RING_ADDR);
    m.out_free = 1u;
    FENCE();

    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    m.k_start = 0u;
    FENCE();
}
static uint32_t g_dsa_qwp_pin_tag = 0u;
static uint8_t g_dsa_qwp_pin_mask = 0u;

[[gnu::noinline, gnu::optimize("O2")]] static void dsa_untile_xm_row_o2(uint32_t src_m, uint32_t dst_l1) {
    const uint32_t g = src_m >> 3;
    const uint32_t lr = src_m & 7u;
    constexpr uint32_t kGrpB = 192u * 256u;
    const auto *base = (const uint32_t *)(NC_DEC_X_ACT_ADDR + g * kGrpB + lr * 32u);
    auto *dst32 = (uint32_t *)dst_l1;
    for (uint32_t s = 0u; s < 192u; ++s) {
        const uint32_t *s32 = base + s * 64u;
        const uint32_t v0 = s32[0];
        const uint32_t v1 = s32[1];
        const uint32_t v2 = s32[2];
        const uint32_t v3 = s32[3];
        const uint32_t v4 = s32[4];
        const uint32_t v5 = s32[5];
        const uint32_t v6 = s32[6];
        const uint32_t v7 = s32[7];
        dst32[0] = v0;
        dst32[1] = v1;
        dst32[2] = v2;
        dst32[3] = v3;
        dst32[4] = v4;
        dst32[5] = v5;
        dst32[6] = v6;
        dst32[7] = v7;
        dst32 += 8u;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dsa_kidx_ln_o2(const uint32_t *kr_src, const float *kn_w,
                                                                  const float *kn_b, float *kr, float *ln_f,
                                                                  uint16_t *ki_bf16) {
    float mean = 0.0f;
    for (uint32_t j = 0u; j < 128u; ++j) {
        const float v = nc_math::u2f(nc_math::f32_round_bf16_bits(kr_src[j]));
        kr[j] = v;
        mean += v;
    }
    mean *= (1.0f / 128.0f);
    float var = 0.0f;
    for (uint32_t j = 0u; j < 128u; ++j) {
        const float dv = kr[j] - mean;
        var += dv * dv;
    }
    const float inv_std = nc_math::fast_rsqrt(var * (1.0f / 128.0f) + 1e-6f);
    for (uint32_t j = 0u; j < 128u; ++j) {
        ln_f[j] = (kr[j] - mean) * inv_std * kn_w[j] + kn_b[j];
    }
    nc_math::ue8m0_quant_deq_128_to_bf16(ln_f, ki_bf16, true);
}

[[gnu::noinline, gnu::optimize("O2")]] static void dsa_ks3_sum_o2(float *sum_f, const float *p0, const float *p1,
                                                                  const float *p2, uint32_t n_el) {
    for (uint32_t k = 0u; k < n_el; k += 4u) {
        sum_f[k + 0u] = (p0[k + 0u] + p1[k + 0u]) + p2[k + 0u];
        sum_f[k + 1u] = (p0[k + 1u] + p1[k + 1u]) + p2[k + 1u];
        sum_f[k + 2u] = (p0[k + 2u] + p1[k + 2u]) + p2[k + 2u];
        sum_f[k + 3u] = (p0[k + 3u] + p1[k + 3u]) + p2[k + 3u];
    }
}

// Fused Step 4+5 q_idx scatter-gather + pure-integer UE8M0 quantization on Cores 0..31 -> rect leaders kQidxLeadL1.
// Eliminates Core 0 Y_L1 gather (32*m_out writes), Step 5 sync_chip(), and 64-core NOC0 pulls from Core 0!
[[gnu::noinline, gnu::optimize("Os")]] static void dsa_fuse_qidx_from_p0(uint32_t src_f_addr, uint32_t m_out,
                                                                         uint32_t qidx_lead_l1,
                                                                         const uint32_t qidx_ldr[4], uint32_t qidx_nr,
                                                                         uint32_t vc) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t head = rank >> 3;
    const uint32_t sub = rank & 7u;
    const uint32_t n_grp = (m_out < 8u) ? m_out : 8u;
    const uint32_t max_rows_g = (m_out + n_grp - 1u) / n_grp;
    const uint32_t slot_b = max_rows_g * 64u;
    constexpr uint32_t kGatherL1 = NC_DEC_SCRATCH_ADDR + 0x16000u;

    uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
    for (uint32_t g = 0u; g < n_grp; ++g) {
        const uint32_t r0 = (g * m_out) / n_grp;
        const uint32_t r1 = ((g + 1u) * m_out) / n_grp;
        const uint32_t rows_g = r1 - r0;
        const uint32_t dst_r = head * 8u + g;
        const uint32_t dst_off = kGatherL1 + sub * slot_b;
        const uint32_t src_off = src_f_addr + r0 * 64u;
        if (dst_r == rank) {
            gdp_copy_u32(dst_off, src_off, rows_g * 16u);
        } else {
            gdp_noc1_write_fast(c.all_coords[dst_r], dst_off, src_off, rows_g * 64u, vc, wr_i);
        }
    }
    gdp_noc1_drain(wr_i);
    FENCE();

    for (uint32_t g = 0u; g < n_grp; ++g) {
        const uint32_t dst_r = head * 8u + g;
        if (dst_r != rank) {
            noc1_atomic_inc(c.all_coords[dst_r], kDsaQidxFlag);
        }
    }

    if (sub < n_grp) {
        while (*(const volatile uint32_t *)kDsaQidxFlag < 7u) {
            FENCE();
        }
        FENCE();
        const uint32_t r0 = (sub * m_out) / n_grp;
        const uint32_t r1 = ((sub + 1u) * m_out) / n_grp;
        const uint32_t rows_g = r1 - r0;
        auto *qr_buf = (float *)(NC_DEC_SCRATCH_ADDR + 0x16800u);
        auto *qi_bf = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x16A00u);
        for (uint32_t rr = 0u; rr < rows_g; ++rr) {
            const float *qr_src = (const float *)kGatherL1;
            if (max_rows_g > 1u) {
                for (uint32_t sb = 0u; sb < 8u; ++sb) {
                    gdp_copy_u32((uint32_t)(uintptr_t)(qr_buf + sb * 16u), kGatherL1 + sb * slot_b + rr * 64u, 16u);
                }
                qr_src = qr_buf;
            }
            nc_math::ue8m0_quant_deq_128_to_bf16(qr_src, qi_bf + rr * 128u, true);
        }
        FENCE();
        uint32_t wr_q = PHYS_RD32(kNoc1WrAck);
        for (uint32_t rr = 0u; rr < rows_g; ++rr) {
            const uint32_t mh = (r0 + rr) * 4u + head;
            dec_write_to_rect_leaders(qidx_ldr, qidx_nr, qidx_lead_l1 + mh * 256u, 0u,
                                      (uint32_t)(uintptr_t)(qi_bf + rr * 128u), 256u, vc, wr_q);
        }
        gdp_noc1_drain(wr_q);
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void dsa_swar_hist_sum_o2(uint32_t *acc16, uint32_t recv_base,
                                                                        uint32_t self_src, uint32_t n_wrk,
                                                                        uint32_t my_lr, uint32_t bc_bytes,
                                                                        uint32_t n_u32) {
    for (uint32_t i = 0u; i < n_u32; ++i) {
        acc16[i] = 0u;
    }
    for (uint32_t w = 0u; w < n_wrk; ++w) {
        const auto *s32 = (const uint32_t *)((w == my_lr) ? self_src : (recv_base + w * bc_bytes));
        for (uint32_t i = 0u; i < n_u32; i += 4u) {
            acc16[i + 0u] += s32[i + 0u];
            acc16[i + 1u] += s32[i + 1u];
            acc16[i + 2u] += s32[i + 2u];
            acc16[i + 3u] += s32[i + 3u];
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void
dsa_scan_hist_4chip_swar_o2(const uint32_t *h0, const uint32_t *h1, const uint32_t *h2, const uint32_t *h3,
                            uint32_t rem_k, uint32_t chip_rank, uint32_t &chosen_out, uint32_t &cnt_out,
                            uint32_t &new_rem_out, uint32_t &chip_max_out, uint32_t &my_chip_out) {
    uint32_t acc = 0u;
    uint32_t chosen = 0u;
    uint32_t chosen_cnt = 0u;
    uint32_t new_rem = rem_k;
    uint32_t cmax = 0u;
    uint32_t my_c = 0u;
    for (int32_t wi = 127; wi >= 0; --wi) {
        const uint32_t w0 = h0[wi];
        const uint32_t w1 = h1[wi];
        const uint32_t w2 = h2[wi];
        const uint32_t w3 = h3[wi];
        if ((w0 | w1 | w2 | w3) == 0u) {
            continue;
        }
        const uint32_t hi0 = w0 >> 16, hi1 = w1 >> 16, hi2 = w2 >> 16, hi3 = w3 >> 16;
        const uint32_t cnt_hi = hi0 + hi1 + hi2 + hi3;
        if (acc + cnt_hi >= rem_k) {
            chosen = uint32_t(wi * 2 + 1);
            chosen_cnt = cnt_hi;
            new_rem = rem_k - acc;
            const uint32_t m01 = (hi0 > hi1) ? hi0 : hi1;
            const uint32_t m23 = (hi2 > hi3) ? hi2 : hi3;
            cmax = (m01 > m23) ? m01 : m23;
            my_c = (chip_rank == 0u) ? hi0 : ((chip_rank == 1u) ? hi1 : ((chip_rank == 2u) ? hi2 : hi3));
            break;
        }
        acc += cnt_hi;
        const uint32_t lo0 = w0 & 0xFFFFu, lo1 = w1 & 0xFFFFu, lo2 = w2 & 0xFFFFu, lo3 = w3 & 0xFFFFu;
        const uint32_t cnt_lo = lo0 + lo1 + lo2 + lo3;
        if (acc + cnt_lo >= rem_k) {
            chosen = uint32_t(wi * 2);
            chosen_cnt = cnt_lo;
            new_rem = rem_k - acc;
            const uint32_t m01 = (lo0 > lo1) ? lo0 : lo1;
            const uint32_t m23 = (lo2 > lo3) ? lo2 : lo3;
            cmax = (m01 > m23) ? m01 : m23;
            my_c = (chip_rank == 0u) ? lo0 : ((chip_rank == 1u) ? lo1 : ((chip_rank == 2u) ? lo2 : lo3));
            break;
        }
        acc += cnt_lo;
    }
    chosen_out = chosen;
    cnt_out = chosen_cnt;
    new_rem_out = new_rem;
    chip_max_out = cmax;
    my_chip_out = my_c;
}

[[gnu::noinline, gnu::optimize("Os")]] static bool dsa_merge_prep_weights_o2(uint32_t buf_l1, uint32_t cnt,
                                                                             bool final_bf16, uint32_t w_l1,
                                                                             float &gm_out, float &gl_out) {
    bool any_pos = false;
    float gm = -1e30f;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const auto *pin = (const float *)(buf_l1 + i * 1152u);
        if (pin[1] > 0.0f) {
            if (!any_pos || pin[0] > gm) {
                gm = pin[0];
                any_pos = true;
            }
        }
    }
    if (!any_pos) {
        gm_out = -1e30f;
        gl_out = 0.0f;
        return false;
    }
    auto *w_bits = (uint32_t *)w_l1;
    float gl = 0.0f;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const auto *pin = (const float *)(buf_l1 + i * 1152u);
        const float li = pin[1];
        if (li > 0.0f) {
            const float wi = (pin[0] == gm) ? 1.0f : nc_math::fast_exp(pin[0] - gm);
            w_bits[i] = nc_math::f2u(wi);
            gl += li * wi;
        } else {
            w_bits[i] = 0u;
        }
    }
    if (final_bf16) {
        const float inv_l = nc_math::fast_rcp(gl);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (w_bits[i] != 0u) {
                w_bits[i] = nc_math::f2u(nc_math::u2f(w_bits[i]) * inv_l);
            }
        }
    }
    gm_out = gm;
    gl_out = gl;
    return true;
}

// Dual-NoC pipelined ERISC1 AllGather + Own-Chip-Overlapped Disjoint-Rect Mcast!
//   - Core 0 starts ERISC1 AG (`ag_src -> ag_dst`, `stride` B/chip), overlaps mcasting own chip (`own_src` ->
//     `mcast_dst + my_cr * stride`, copy_self=false) + optional `extra` mcast behind ERISC1 AG!
//   - After AG finishes, for each remote chip `k = 0..num_chips-2`: Core 0 simultaneously pushes chip `cr` to
//     `L_1..L_{nr-1}` on NOC1 AND mcasts to Rect 0 on NOC0 -> atomic_inc(kDecRectGrpArr + k*16) -> `L_1..L_{nr-1}`
//     mcast chip `k` in parallel with Core 0's chip `k+1`!
//   - If `mcast_dst != ag_dst`, Core 0 self-copies `ag_dst -> mcast_dst` (`num_chips * stride` B) while `L_1` finishes
//     the final remote chip -> ends with `rect_epoch_release` (ZERO `mcast_release()`, ZERO `sync_chip()`!).
[[gnu::noinline, gnu::optimize("Os")]] static void
rect_pipelined_ag_chips(uint32_t ag_src, uint32_t ag_dst, uint32_t mcast_dst, uint32_t stride, uint32_t own_src,
                        uint32_t ob, uint32_t extra_dst, uint32_t extra_src, uint32_t extra_bytes, bool copy_own_to_ag,
                        uint32_t my_ri, const uint32_t ldr[4], bool is_ldr, bool skip_lead_extra_copy = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t my_cr = c.chip_rank;
    const uint32_t nch = c.num_chips;
    const uint32_t nr = c.num_rects;
    if (rank == 0u) {
        uint32_t t0 = 0u;
        const uint32_t seq = erisc_all_gather_lead_src_start(ag_src, ag_dst, stride, stride, t0);
        if (copy_own_to_ag) {
            noc0_write_sync(g_my_noc0, ag_dst + my_cr * stride, own_src, ob);
        }
        noc0_mcast_all(mcast_dst + my_cr * stride, own_src, ob, false);
        if (extra_bytes > 0u) {
            noc0_mcast_all(extra_dst, extra_src, extra_bytes, false);
        }
        erisc_all_gather_lead_wait(seq, t0);

        uint32_t k = 0u;
        for (uint32_t cr = 0u; cr < nch; ++cr) {
            if (cr == my_cr) {
                continue;
            }
            const uint32_t s_a = ag_dst + cr * stride;
            const uint32_t d_a = mcast_dst + cr * stride;
            uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
            for (uint32_t ri = 1u; ri < nr; ++ri) {
                gdp_noc1_write_fast(c.all_coords[ldr[ri]], d_a, s_a, stride, 0u, wr_i);
            }
            noc0_mcast_rect(0u, d_a, s_a, stride, false);
            gdp_noc1_drain(wr_i);
            const uint32_t inc_a = kDecRectGrpArr + k * 16u;
            for (uint32_t ri = 1u; ri < nr; ++ri) {
                noc1_atomic_inc(c.all_coords[ldr[ri]], inc_a);
            }
            ++k;
        }
        if (mcast_dst != ag_dst) {
            noc0_write_sync(g_my_noc0, mcast_dst, ag_dst, nch * stride);
        }
        if (extra_bytes > 0u && extra_dst != extra_src && !skip_lead_extra_copy) {
            noc0_write_sync(g_my_noc0, extra_dst, extra_src, extra_bytes);
            FENCE();
        }
    } else if (is_ldr) {
        uint32_t k = 0u;
        for (uint32_t cr = 0u; cr < nch; ++cr) {
            if (cr == my_cr) {
                continue;
            }
            rect_leader_wait_and_mcast(my_ri, k, 1u, mcast_dst + cr * stride, stride);
            ++k;
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
lead_ag_and_rect_mcast_chips(uint32_t ag_src, uint32_t ag_dst, uint32_t mcast_dst, uint32_t stride, uint32_t own_src,
                             uint32_t own_bytes = 0u, uint32_t extra_dst = 0u, uint32_t extra_src = 0u,
                             uint32_t extra_bytes = 0u, bool copy_own_to_ag = false,
                             bool skip_lead_extra_copy = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t ob = (own_bytes != 0u) ? own_bytes : stride;
    if (c.num_chips <= 1u) {
        if (c.core_rank == 0u) {
            noc0_mcast_all(mcast_dst, own_src, ob, false);
            if (mcast_dst != own_src) {
                gdp_copy_u32(mcast_dst, own_src, (ob + 3u) >> 2);
                FENCE();
            }
            if (extra_bytes > 0u) {
                noc0_mcast_all(extra_dst, extra_src, extra_bytes, !skip_lead_extra_copy && extra_dst != extra_src);
            }
        }
        mcast_release();
        return;
    }
    uint32_t ldr[4];
    bool is_ldr = false;
    const uint32_t my_ri = dec_rect_leaders(ldr, is_ldr);
    const uint32_t ep = ++g_rect_mcast_epoch;
    if (is_ldr) {
        rect_pipelined_ag_chips(ag_src, ag_dst, mcast_dst, stride, own_src, ob, extra_dst, extra_src, extra_bytes,
                                copy_own_to_ag, my_ri, ldr, true, skip_lead_extra_copy);
    }
    rect_epoch_release(is_ldr, my_ri, ep);
}

[[gnu::noinline, gnu::optimize("Os")]] static void dsa_read_pt_rows_dram(uint32_t pt_base, const uint32_t *u_list,
                                                                         uint32_t n_u, uint32_t pt_bytes,
                                                                         uint32_t dst_l1, uint32_t read_b,
                                                                         uint32_t vc) {
    const volatile NcDecCfg &c = cfg_ro();
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    uint32_t iss = 0u, dn = 0u;
    uint32_t tgt[4]{};
    while (dn < n_u) {
        while (iss < n_u && (iss - dn) < 4u) {
            const uint32_t sl = iss & 3u;
            noc0_read_chunked(c.dram_noc0[0], pt_base + u_list[iss] * pt_bytes, dst_l1 + iss * read_b, read_b, sl, vc,
                              rd_t);
            tgt[sl] = rd_t;
            ++iss;
        }
        const uint32_t ds = dn & 3u;
        dec_wait_noc0(tgt[ds], 1u << ds);
        ++dn;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dsa_read_q_from_dram(uint32_t qkv_dram, const uint8_t *eff_orig,
                                                                        uint32_t m_out, uint32_t dst_l1,
                                                                        uint32_t id_base) {
    const volatile NcDecCfg &c = cfg_ro();
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    uint32_t iss = 0u, dn = 0u;
    uint32_t tgt[4]{};
    while (dn < m_out) {
        while (iss < m_out && (iss - dn) < 4u) {
            const uint32_t sl = iss & 3u;
            const uint32_t om = uint32_t(eff_orig[iss]);
            noc0_read_chunked(c.dram_noc0[0], qkv_dram + om * 1536u * 2u, dst_l1 + iss * 2048u, 2048u, sl + id_base, 0u,
                              rd_t);
            tgt[sl] = rd_t;
            ++iss;
        }
        const uint32_t ds = dn & 3u;
        dec_wait_noc0(tgt[ds], 1u << (ds + id_base));
        ++dn;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mixer_ex(const NcLayerDesc &ld, const NcBlockMetaHdr &mh,
                                                                    const NcDecCmd &cmd,
                                               uint32_t m_out_req, const uint8_t *sel_map, bool is_mtp = false,
                                               bool x_mixer_in_y_l1 = false, bool x_mixer_in_streams = false,
                                               bool leave_ag_in_y_l1 = false, uint32_t x_mixer_l1_addr = kMtpXMixerL1,
                                               bool defer_ar = false, bool /*strip_major_arg*/ = false,
                                               bool quad_hub_out = false) {
    constexpr bool strip_major = false;
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t m_rows = cmd.m_rows;
    NC_DEC_ASSUME_M(m_rows);
    const bool compact = (sel_map != nullptr && m_out_req > 0u && m_out_req < m_rows);
    const uint32_t m_out = compact ? m_out_req : m_rows;
    NC_DEC_ASSUME_M_OUT(m_out);
    const uint32_t scr_base = c.scratch_dram_addr;
    // DRAM ch0 buffers:
    //   kScrBufA             : x_mixer [m_rows, 3072] BF16 (already saved unless x_mixer_in_y_l1)
    //   kScrBufB             : qkv [m_rows, 1536] BF16 ([1024 Q | 256 K | 256 V], only if !qkv_in_l1)
    //   kScrTmpVec + 0x60000 : q_in [m_out, 3072] BF16 (LayerNorm(x_mixer), only if m_out > 16)
    const uint32_t qkv_dram = scr_base + kScrBufB;
    const uint32_t q_in_dram = scr_base + kScrTmpVec + 0x60000u;

    // Step 1 + Step 2: 5-RISC QKV (96 strips) + Indexer K_raw (8 strips) from shared X_ACT_L1!
    // Core 0 L1 staging map inside SCRATCH (kMtpQwpL1 lives in persistent 0x02C000..0x038000, so SCRATCH has 336 KiB!):
    //   +0x20000..+0x24000 (16 KiB): kIdxRawL1   (alive Step 2 -> Step 3a)
    //   +0x24000..+0x26000 ( 8 KiB): kKidxLeadL1 (alive Step 3a -> Step 5)
    //   +0x26000..+0x26800 ( 2 KiB): kWidxLeadL1 (alive Step 3b -> Step 6a)
    //   +0x27000..+0x2F000 (32 KiB): kQidxLeadL1 (alive Step 5  -> Step 6a)
    //   +0x30000..+0x38000 (32 KiB): kPtStageL1  (alive Step 4  -> Step 6a when pt_in_stage!)
    //   Top of SCRATCH (ends at +0x54000): kQLeadL1 (alive Step 1 -> Step 6d, sized by m_out: 16/32/64 KiB) placed at
    //   +0x54000 - q_lead_b, and kKvLeadL1 (32 KiB, dead after Step 5!) right below it at kQLeadL1 - 0x8000 (>= +0x3C000).
    //   This maximizes kMaskAllL1 (+0x20000..kQLeadL1) to 192 KiB (m_out<=8), 176 KiB (<=16), 144 KiB (<=32)!
    constexpr uint32_t kIdxRawL1 = NC_DEC_SCRATCH_ADDR + 0x20000u;
    constexpr uint32_t kKidxLeadL1 = NC_DEC_SCRATCH_ADDR + 0x24000u;
    constexpr uint32_t kWidxLeadL1 = NC_DEC_SCRATCH_ADDR + 0x26000u;
    constexpr uint32_t kQidxLeadL1 = NC_DEC_SCRATCH_ADDR + 0x27000u;
    constexpr uint32_t kQkvLeadL1 = NC_DEC_SCRATCH_ADDR + 0x3C000u; // 96 KiB (+0x3C000..+0x54000, !split_qkv_l1)
    const uint32_t q_lead_b = kDecModeB1 ? 0x4000u : ((m_out <= 8u) ? 0x4000u : ((m_out <= 16u) ? 0x8000u : 0x10000u));
    const uint32_t kQLeadL1 = NC_DEC_SCRATCH_ADDR + 0x54000u - q_lead_b;
    const uint32_t kKvLeadL1 = kQLeadL1 - 0x8000u; // 32 KiB (always >= +0x3C000, dead after Step 5!)
    // 0x120000: worker cores pin GDP meta >= 0x120000 (Worktree A L1 contract)
    constexpr uint32_t kWorkerScratchLim = NC_DEC_SCRATCH_ADDR + 0x3C000u;
    static_assert(kWorkerScratchLim == 0x120000u, "kWorkerScratchLim must stay strictly below 0x120000");
    constexpr uint32_t kMaskL1Cap = kWorkerScratchLim - (NC_DEC_SCRATCH_ADDR + 0x20000u); // 0x1C000 (112 KiB)
    uint32_t max_pos_est = 0u;
    for (uint32_t m = 0u; m < m_rows; ++m) {
        if (cmd.tok_pos[m] > max_pos_est) {
            max_pos_est = cmd.tok_pos[m];
        }
    }
    const uint32_t est_qsz = (((max_pos_est >> 4) + 1u) + c.num_chips - 1u) / c.num_chips;
    const uint32_t est_tok_q_u16 = (est_qsz + 7u) & ~7u;
    const uint32_t est_bm_b = ((((est_tok_q_u16 + 31u) >> 5) * 4u) + 15u) & ~15u;
    const uint32_t est_mask_ag_stride = ((m_out * (est_tok_q_u16 * 2u + est_bm_b + 16u)) + 255u) & ~255u;
    const uint32_t mask_l1_cap = kMaskL1Cap;
    const bool qkv_in_l1 = (m_rows <= 32u) && ((c.num_chips * est_mask_ag_stride) <= mask_l1_cap);
    const bool split_qkv_l1 = (nc >= 104u && qkv_in_l1);
    const bool pin_dsa_qwp = (!is_mtp && split_qkv_l1 && nc >= 112u && ld.sub_idx < 8u);
    const bool prefetch_qwp = (!is_mtp && split_qkv_l1 && nc > 104u);
    const bool overlap_step4_kv = (nc >= 32u + cmd.batch_size);
    const bool use_ks3_idx = overlap_step4_kv && (nc >= 96u + cmd.batch_size + 1u);
    uint8_t tok_u_idx[NC_MAX_M]{};
    uint8_t u_tok_cnt[NC_MAX_BATCH]{};
    uint32_t max_toks_per_user = 0u;
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const uint32_t u = cmd.tok_user[m];
        const uint32_t loc = u_tok_cnt[u]++;
        tok_u_idx[m] = uint8_t(loc);
        if (loc + 1u > max_toks_per_user) {
            max_toks_per_user = loc + 1u;
        }
    }
    const bool direct_kv_user = split_qkv_l1 && use_ks3_idx && (max_toks_per_user <= 8u);
    const bool step1_pre_ln_wp_m1 =
        kDecModeB1 && split_qkv_l1 && m_out == 1u && m_rows == 1u &&
        (pin_dsa_qwp || (is_mtp && g_mtp_qwp_scope >= 2u && nc >= 106u));
    const bool step1_pre_ln_wp_m24 =
        kDecModeB1 && pin_dsa_qwp && direct_kv_user && nc >= 120u && m_out >= 2u && m_out <= 4u && m_rows == m_out &&
        x_mixer_in_streams && x_mixer_l1_addr == kRowNormOutL1;
    const bool split_ln_wp = (!step1_pre_ln_wp_m24 && m_out >= 2u && nc >= 2u * m_out);
    const bool prefetch_qwp_direct =
        (kDecModeB1 && prefetch_qwp && !step1_pre_ln_wp_m24 && m_out <= 4u && m_rows == m_out);
    if (++g_dsa_pre_ep == 0u) {
        g_dsa_pre_ep = 1u;
    }
    const uint32_t pre_ep = g_dsa_pre_ep;
    uint32_t qidx_ldr[4]{};
    bool qidx_is_ldr = false;
    const uint32_t qidx_my_ri = dec_rect_leaders(qidx_ldr, qidx_is_ldr);
    const uint32_t qidx_nr = c.num_rects;
    constexpr uint32_t kKvUserL1 = NC_DEC_SCRATCH_ADDR + 0x13000u;   // 8 KiB (0x0F7000..0x0F9000) on cores 96..96+B-1
    constexpr uint32_t kKidxUserL1 = NC_DEC_SCRATCH_ADDR + 0x15000u; // 2 KiB (0x0F9000..0x0F9800) on cores 96..96+B-1
    constexpr uint32_t kWeightsScaleBits = 0x3D3504F3u; // 128^-0.5 * 4^-0.5 = 0.04419417382f
    const uint32_t wf_qkv = nc_ld_wfmt_dense(ld, NC_WFMT_BIT_QKV);
    const uint32_t wf_idx = nc_ld_wfmt_dense(ld, NC_WFMT_BIT_IDX);
    const uint32_t strip_3072_b = (wf_idx == NC_WFMT_BFP4) ? (NC_DIM * 9u) : (NC_DIM * 17u);
    const uint32_t idx_wk_addr = ld.dsa_idx_proj_addr + 4u * strip_3072_b;
    const uint32_t t_d0 = wall_clock();
    if (split_qkv_l1) {
        // Fused 105-core parallel 5-RISC launch:
        //   Cores  0..63: Q  (BF16 strip-major -> Core 0 kQLeadL1, 1 single coalesced m_out*32 B packet per core!)
        //   Cores 64..95: KV (BF16 -> direct user KV-append core 96+u kKvUserL1, ZERO Core 0 incast & ZERO Step-4 pulls!)
        //   Cores 96..103: idx_wk (FP32 -> direct owner Core mr kIdxRawL1, ZERO Step-3 kIdxRawL1 mcast!)
        //   Core 104 + di (target DSA, nc >= 112): lazy-pinned 49 KiB qw/qb/wp/kn in local 0x120000 (ZERO DRAM ch0!)
        //     + overlapped push to consumer core(s) (+ overlapped WPROJ-ONLY for m_out==1!)
        const uint32_t vc = rank & 3u;
        const uint32_t qwp_src_rank = pin_dsa_qwp ? (104u + ld.sub_idx) : 104u;
        if (rank < 104u) {
            const bool is_idx = (rank >= 96u);
            run_local_dec_mvmul(is_idx ? idx_wk_addr : ld.mixer_qkv_addr, is_idx ? (rank - 96u) : rank, 1u,
                                NC_DIM >> 4, is_idx ? wf_idx : wf_qkv, m_rows, 0u, is_idx ? 0u : 3u, nullptr,
                                [&](uint32_t, uint32_t global_s, const void *out_ptr) {
                                    const uint32_t out_base = (uint32_t)(uintptr_t)out_ptr;
                                    if (rank < 64u) {
                                        uint32_t src_q = out_base;
                                        if (compact) {
                                            for (uint32_t i = 0u; i < m_out; ++i) {
                                                gdp_copy_u32(NC_DEC_SCRATCH_ADDR + i * 32u,
                                                             out_base + uint32_t(sel_map[i]) * 32u, 8u);
                                            }
                                            FENCE();
                                            src_q = NC_DEC_SCRATCH_ADDR;
                                        }
                                        const uint32_t q_bytes = m_out * 32u;
                                        const uint32_t dst_q = kQLeadL1 + global_s * q_bytes;
                                        if (rank == 0u) {
                                            gdp_copy_u32(dst_q, src_q, q_bytes >> 2);
                                        } else {
                                            noc1_write_sync(c.lead_noc1_coord, dst_q, src_q, q_bytes, vc);
                                        }
                                    } else if (rank < 96u) {
                                        const uint32_t kv_off = (global_s - 64u) * 32u;
                                        if (direct_kv_user) {
                                            uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                                            for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                                const uint32_t dst_r = 96u + cmd.tok_user[mr];
                                                const uint32_t dst_a =
                                                    kKvUserL1 + uint32_t(tok_u_idx[mr]) * 1024u + kv_off;
                                                gdp_noc1_write_fast(c.all_coords[dst_r], dst_a, out_base + mr * 32u,
                                                                    32u, vc, wr_i);
                                            }
                                            gdp_noc1_drain(wr_i);
                                        } else if (kDecModeB1 && m_rows == 1u) {
                                            noc1_write_sync(c.lead_noc1_coord, kKvLeadL1 + kv_off, out_base, 32u, vc);
                                        } else {
                                            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                                            for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                                while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
                                                }
                                                noc1_write_async(c.lead_noc1_coord, kKvLeadL1 + mr * 1024u + kv_off,
                                                                 out_base + mr * 32u, 32u, mr & 3u, vc);
                                                ++wr_issued;
                                            }
                                            while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                                            }
                                        }
                                    } else {
                                        const uint32_t col0 = global_s << 4;
                                        if (kDecModeB1 && m_rows == 1u) {
                                            noc1_write_sync(c.lead_noc1_coord, kIdxRawL1 + col0 * 4u, out_base, 64u,
                                                            vc);
                                        } else {
                                            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                                            for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                                while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
                                                }
                                                noc1_write_async(c.all_coords[mr],
                                                                 kIdxRawL1 + (mr * 128u + col0) * 4u,
                                                                 out_base + mr * 64u, 64u, mr & 3u, vc);
                                                ++wr_issued;
                                            }
                                            while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                                            }
                                        }
                                    }
                                });
        } else if (step1_pre_ln_wp_m1 && is_mtp && (rank == 104u || rank == 105u)) {
            const uint32_t wout_l1 = NC_DEC_SCRATCH_ADDR + 0x10000u;
            const uint32_t aux_l1 = NC_DEC_SCRATCH_ADDR + 0x10200u;
            const uint32_t qout_l1 = NC_DEC_SCRATCH_ADDR + 0x2000u;
            volatile NcTensixOpDesc &d = dsa_op_desc();
            d.ln_x_l1 = NC_DEC_X_ACT_ADDR;
            d.ln_w_l1 = (rank == 104u) ? kMtpQwpL1 : 0u;
            d.ln_b_l1 = (rank == 104u) ? (kMtpQwpL1 + 0x3000u) : 0u;
            d.ln_wp_l1 = (rank == 105u) ? (kMtpQwpL1 + 0x6000u) : 0u;
            d.ln_wout_l1 = wout_l1;
            d.aux_l1 = aux_l1;
            d.out_l1 = (rank == 104u) ? qout_l1 : 0u;
            d.ln_dim = NC_DIM;
            d.ln_scale_bits = kWeightsScaleBits;
            dec_wait_dsa_op(dec_launch_dsa_op(NC_WCMD_DSA_LN_WPROJ));
            FENCE();
            if (rank == 104u) {
                noc1_write_sync(c.lead_noc1_coord, qout_l1, qout_l1, NC_DIM * 2u, vc);
            } else {
                auto *wi_pack = (float *)(NC_DEC_SCRATCH_ADDR + 0x10400u);
                const auto *wout = (const float *)wout_l1;
                for (uint32_t h = 0u; h < 4u; ++h) {
                    wi_pack[h] = wout[h * 16u];
                }
                for (uint32_t h = 4u; h < 16u; ++h) {
                    wi_pack[h] = 0.0f;
                }
                FENCE();
                uint32_t wr_w = PHYS_RD32(kNoc1WrAck);
                dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kWidxLeadL1, 0u, (uint32_t)(uintptr_t)wi_pack, 64u, vc,
                                          wr_w);
                gdp_noc1_drain(wr_w);
            }
        } else if (step1_pre_ln_wp_m24 && ((rank >= 112u && rank < 112u + m_out) ||
                                           (rank >= 116u && rank < 116u + m_out))) {
            const bool is_ln = (rank < 116u);
            const uint32_t r = is_ln ? (rank - 112u) : (rank - 116u);
            const uint32_t xm_l1 = NC_DEC_SCRATCH_ADDR;
            const uint32_t qout_l1 = NC_DEC_SCRATCH_ADDR + 0x2000u;
            const uint32_t kQwpBase = NC_DEC_SCRATCH_ADDR + 0x4000u;
            const uint32_t wout_l1 = NC_DEC_SCRATCH_ADDR + 0x10000u;
            const uint32_t aux_l1 = NC_DEC_SCRATCH_ADDR + 0x10200u;
            noc0_read_sync(c.all_coords[r], kRowNormOutL1, xm_l1, NC_DIM * 2u);
            while (*(const volatile uint32_t *)kDsaPreFlag != pre_ep) {
                FENCE();
            }
            FENCE();
            volatile NcTensixOpDesc &d = dsa_op_desc();
            d.ln_x_l1 = xm_l1;
            d.ln_w_l1 = is_ln ? kQwpBase : 0u;
            d.ln_b_l1 = is_ln ? (kQwpBase + 0x3000u) : 0u;
            d.ln_wp_l1 = is_ln ? 0u : (kQwpBase + 0x6000u);
            d.ln_wout_l1 = wout_l1;
            d.aux_l1 = aux_l1;
            d.out_l1 = is_ln ? qout_l1 : 0u;
            d.ln_dim = NC_DIM;
            d.ln_scale_bits = kWeightsScaleBits;
            dec_wait_dsa_op(dec_launch_dsa_op(NC_WCMD_DSA_LN_WPROJ));
            FENCE();
            if (!is_ln) {
                auto *wi_pack = (float *)(NC_DEC_SCRATCH_ADDR + 0x10400u);
                const auto *wout = (const float *)wout_l1;
                for (uint32_t h = 0u; h < 4u; ++h) {
                    wi_pack[h] = wout[h * 16u];
                }
                for (uint32_t h = 4u; h < 16u; ++h) {
                    wi_pack[h] = 0.0f;
                }
                FENCE();
                uint32_t wr_w = PHYS_RD32(kNoc1WrAck);
                dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kWidxLeadL1 + r * 64u, 0u, (uint32_t)(uintptr_t)wi_pack,
                                          64u, vc, wr_w);
                gdp_noc1_drain(wr_w);
            }
        } else if (prefetch_qwp && rank == qwp_src_rank) {
            constexpr uint32_t kQwpBase = NC_DEC_SCRATCH_ADDR + 0x4000u;
            constexpr uint32_t kKnBase = NC_DEC_SCRATCH_ADDR + 0x10800u;
            uint32_t src_qwp = kQwpBase;
            uint32_t src_kn = kKnBase;
            bool need_dram_rd = true;
            if (pin_dsa_qwp) {
                src_qwp = kDsaPinQwpL1;
                src_kn = kDsaPinKnL1;
                const uint32_t pin_tag = c.final_meta_addr ^ layer_desc(0u).meta_dram_addr;
                if (g_dsa_qwp_pin_tag != pin_tag) {
                    g_dsa_qwp_pin_tag = pin_tag;
                    g_dsa_qwp_pin_mask = 0u;
                }
                const uint8_t bit = uint8_t(1u << ld.sub_idx);
                if ((g_dsa_qwp_pin_mask & bit) != 0u) {
                    need_dram_rd = false;
                } else {
                    g_dsa_qwp_pin_mask |= bit;
                }
            }
            if (need_dram_rd) {
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_q_in_w, src_qwp + 0x0000u,
                                  NC_DIM * 4u, 0u, vc, rd_t);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_q_in_b, src_qwp + 0x3000u,
                                  NC_DIM * 4u, 1u, vc, rd_t);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_w_proj, src_qwp + 0x6000u,
                                  4u * NC_DIM * 2u, 2u, vc, rd_t);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_k_norm_w, src_kn + 0u, 512u, 3u, vc,
                                  rd_t);
                noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_k_norm_b, src_kn + 512u, 512u, 4u, vc,
                                  rd_t);
                dec_wait_noc0(rd_t, 0x1Fu);
                FENCE();
            }
            if (step1_pre_ln_wp_m1) {
                // m_out == 1 target: run FULL LN+WPROJ right inside Step 1 -> push q_out + kn to Core 0, wi to leaders!
                const uint32_t qout_l1 = NC_DEC_SCRATCH_ADDR + 0x2000u;
                const uint32_t wout_l1 = NC_DEC_SCRATCH_ADDR + 0x10000u;
                const uint32_t aux_l1 = NC_DEC_SCRATCH_ADDR + 0x10200u;
                auto *wi_pack = (float *)(NC_DEC_SCRATCH_ADDR + 0x10400u);
                volatile NcTensixOpDesc &d = dsa_op_desc();
                d.ln_x_l1 = NC_DEC_X_ACT_ADDR;
                d.ln_w_l1 = src_qwp;
                d.ln_b_l1 = src_qwp + 0x3000u;
                d.ln_wp_l1 = src_qwp + 0x6000u;
                d.ln_wout_l1 = wout_l1;
                d.aux_l1 = aux_l1;
                d.out_l1 = qout_l1;
                d.ln_dim = NC_DIM;
                d.ln_scale_bits = kWeightsScaleBits;
                dec_wait_dsa_op(dec_launch_dsa_op(NC_WCMD_DSA_LN_WPROJ));
                FENCE();
                const auto *wout = (const float *)wout_l1;
                for (uint32_t h = 0u; h < 4u; ++h) {
                    wi_pack[h] = wout[h * 16u];
                }
                for (uint32_t h = 4u; h < 16u; ++h) {
                    wi_pack[h] = 0.0f;
                }
                FENCE();
                uint32_t wr_w = PHYS_RD32(kNoc1WrAck);
                gdp_noc1_write_fast(c.lead_noc1_coord, qout_l1, qout_l1, NC_DIM * 2u, vc, wr_w);
                gdp_noc1_write_fast(c.lead_noc1_coord, kKnBase, src_kn, 1024u, vc, wr_w);
                dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kWidxLeadL1, 0u, (uint32_t)(uintptr_t)wi_pack, 64u, vc,
                                          wr_w);
                gdp_noc1_drain(wr_w);
            } else if (step1_pre_ln_wp_m24) {
                // m_out = 2..4 target: push qw+qb -> 112..112+m_out-1, wp -> 116..116+m_out-1 (same static VC FIFO
                // wake!), and kn -> 0..m_out-1 so LN + WPROJ complete 100% hidden inside Step 1!
                *(volatile uint32_t *)kDsaFlagVal2 = pre_ep;
                FENCE();
                uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                for (uint32_t r = 0u; r < m_out; ++r) {
                    gdp_noc1_write_fast(c.all_coords[112u + r], kQwpBase, src_qwp, 24u * 1024u, vc, wr_i);
                    gdp_noc1_write_fast(c.all_coords[112u + r], kDsaPreFlag, kDsaFlagVal2, 4u, vc, wr_i);
                    gdp_noc1_write_fast(c.all_coords[116u + r], kQwpBase + 0x6000u, src_qwp + 0x6000u, 24u * 1024u, vc,
                                        wr_i);
                    gdp_noc1_write_fast(c.all_coords[116u + r], kDsaPreFlag, kDsaFlagVal2, 4u, vc, wr_i);
                    gdp_noc1_write_fast(c.all_coords[r], kKnBase, src_kn, 1024u, vc, wr_i);
                }
                gdp_noc1_drain(wr_i);
            } else if (prefetch_qwp_direct && split_ln_wp) {
                // m_out = 2..4: pipelined push of 24 KiB (qw+qb) + 1 KiB (kn) to 0..m_out-1, 24 KiB (wp) to m_out..2*m_out-1!
                uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                for (uint32_t r = 0u; r < m_out; ++r) {
                    gdp_noc1_write_fast(c.all_coords[r], kQwpBase, src_qwp, 24u * 1024u, vc, wr_i);
                    gdp_noc1_write_fast(c.all_coords[r], kKnBase, src_kn, 1024u, vc, wr_i);
                    gdp_noc1_write_fast(c.all_coords[m_out + r], kQwpBase + 0x6000u, src_qwp + 0x6000u, 24u * 1024u, vc,
                                        wr_i);
                }
                gdp_noc1_drain(wr_i);
            } else {
                if (!prefetch_qwp_direct && m_out > 1u && c.num_rects > 1u) {
                    uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                    dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kQwpBase, 0u, src_qwp, 48u * 1024u, vc, wr_i);
                    dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kKnBase, 0u, src_kn, 1024u, vc, wr_i);
                    gdp_noc1_drain(wr_i);
                } else {
                    const uint32_t n_dst = prefetch_qwp_direct ? m_out : 1u;
                    uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t r = 0u; r < n_dst; ++r) {
                        gdp_noc1_write_fast(c.all_coords[r], kQwpBase, src_qwp, 48u * 1024u, vc, wr_i);
                        gdp_noc1_write_fast(c.all_coords[r], kKnBase, src_kn, 1024u, vc, wr_i);
                    }
                    gdp_noc1_drain(wr_i);
                }
            }
        }
    } else {
        if (qkv_in_l1) {
            run_mvmul_strips(ld.mixer_qkv_addr, 96u, NC_DIM >> 4, wf_qkv, m_rows, 0u, OutSink::LeadL1Bf16,
                             kQkvLeadL1, 1536u);
        } else {
            run_mvmul_strips(ld.mixer_qkv_addr, 96u, NC_DIM >> 4, wf_qkv, m_rows, 0u, OutSink::DramCh0Bf16,
                             qkv_dram, 1536u, 0u, nullptr, x_mixer_in_y_l1 ? NC_DEC_SCRATCH_ADDR : 0u);
        }
        run_mvmul_strips(idx_wk_addr, 8u, NC_DIM >> 4, wf_idx, m_rows, 0u, OutSink::LeadL1F32, kIdxRawL1, 128u);
    }
    // Reset Step 4 ks=3 & fused direct qidx 16B-aligned atomic arrival counters BEFORE Step 1+2 sync_chip().
    *(volatile uint32_t *)kDsaFlagVal0 = 1u;
    if (rank < 32u) {
        *(volatile uint32_t *)kDsaKsFlag = 0u;
        *(volatile uint32_t *)kDsaQidxFlag = 0u;
    }
    if (step1_pre_ln_wp_m24 && rank >= 96u && rank < 96u + cmd.batch_size) {
        *(volatile uint32_t *)kDsaKidxArr = 0u;
    }
    FENCE();
    sync_chip();

    // Stage k_idx_raw + read/mcast LN/w_proj/kn weights ONCE on Core 0 (or reuse persistent MTP L1 cache!).
    const bool qin_in_l1 = (kDecModeB1 || m_out <= 16u);
    const bool qin_way_b = (m_out >= 2u && m_out <= 32u && nc >= 96u);
    {
        auto *xm = (uint16_t *)NC_DEC_SCRATCH_ADDR;                    // 6,144 B (0x0000..0x1800)
        auto *q_out = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x2000u);     // 6,144 B (0x2000..0x3800)
        const uint32_t qwp_base = is_mtp ? kMtpQwpL1 : (NC_DEC_SCRATCH_ADDR + 0x4000u);
        auto *qw = (float *)(qwp_base + 0x0000u);                      // 12,288 B
        auto *qb = (float *)(qwp_base + 0x3000u);                      // 12,288 B
        auto *wp = (uint16_t *)(qwp_base + 0x6000u);                   // 24,576 B
        auto *wout = (float *)(NC_DEC_SCRATCH_ADDR + 0x10000u);        // 256 B (4 heads at [0, 16, 32, 48])
        auto *aux_sc = (float *)(NC_DEC_SCRATCH_ADDR + 0x10200u);      // 256 B scalar scratch
        auto *wi_pack = (float *)(NC_DEC_SCRATCH_ADDR + 0x10400u);     // 64 B packed w_idx[4]
        auto *kn_w = (float *)(is_mtp ? kMtpKnL1 : (NC_DEC_SCRATCH_ADDR + 0x10800u));        // 512 B
        auto *kn_b = (float *)(is_mtp ? (kMtpKnL1 + 512u) : (NC_DEC_SCRATCH_ADDR + 0x10A00u)); // 512 B
        auto *kr = (float *)(NC_DEC_SCRATCH_ADDR + 0x10C00u);          // 512 B
        auto *ln_f = (float *)(NC_DEC_SCRATCH_ADDR + 0x10E00u);        // 512 B
        auto *deq_f = (float *)(NC_DEC_SCRATCH_ADDR + 0x11000u);       // 512 B
        auto *ki_bf16 = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x11200u);  // 256 B

        // Step 3a + 3b OVERLAPPED: BRISC computes k_idx[m, 128] LayerNorm + pure-integer UE8M0 E4M3FN -> BF16
        // directly to user KV-append core 96+u kKidxUserL1 (or Core 0 kKidxLeadL1) WHILE 3-TRISC SFPU runs LN/WPROJ!
        const auto do_kidx_ln = [&](uint32_t m) {
            dsa_kidx_ln_o2((const uint32_t *)(kIdxRawL1 + m * 512u), kn_w, kn_b, kr, ln_f, ki_bf16);
            FENCE();
            if (direct_kv_user) {
                const uint32_t dst_r = 96u + cmd.tok_user[m];
                const uint32_t dst_a = kKidxUserL1 + uint32_t(tok_u_idx[m]) * 256u;
                noc1_write_sync(c.all_coords[dst_r], dst_a, (uint32_t)(uintptr_t)ki_bf16, 256u, rank & 3u);
            } else if (rank == 0u) {
                gdp_copy_u32(kKidxLeadL1 + m * 256u, (uint32_t)(uintptr_t)ki_bf16, 64u);
            } else {
                noc1_write_sync(c.lead_noc1_coord, kKidxLeadL1 + m * 256u, (uint32_t)(uintptr_t)ki_bf16, 256u,
                                rank & 3u);
            }
        };
        (void)deq_f;

        if (step1_pre_ln_wp_m1) {
            // m_out == 1 target/MTP: BOTH LN and WPROJ already finished inside Step 1!
            if (rank == 0u) {
                do_kidx_ln(0u);
                noc0_mcast_all(NC_DEC_X_ACT_ADDR, (uint32_t)(uintptr_t)q_out, NC_DIM * 2u, true);
            }
        } else if (step1_pre_ln_wp_m24) {
            // m_out = 2..4 target: LN (112..112+m_out-1) & WPROJ (116..116+m_out-1) already finished inside Step 1!
            // Cores 0..m_out-1 compute k_idx LN (~0.9 us) in parallel with workers 48..95 tiling q_out -> X_ACT!
            if (rank < m_out) {
                do_kidx_ln(rank);
                noc1_atomic_inc(c.all_coords[96u + cmd.tok_user[rank]], kDsaKidxArr);
            }
        } else {
        const uint32_t qwp_need = (kDecModeB1 || m_out > 1u) ? 2u : 1u;
        if (is_mtp) {
            const bool need_idx_mcast = (!split_qkv_l1 && m_rows > 1u);
            const bool need_qwp_mcast = (g_mtp_qwp_scope < qwp_need && qwp_need == 2u);
            if (rank == 0u) {
                if (need_idx_mcast) {
                    noc0_mcast_all(kIdxRawL1, kIdxRawL1, m_rows * 512u, false);
                }
                if (g_mtp_qwp_scope == 0u) {
                    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                    noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_q_in_w, (uint32_t)(uintptr_t)qw,
                                      NC_DIM * 4u, 0u, 0u, rd_t);
                    noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_q_in_b, (uint32_t)(uintptr_t)qb,
                                      NC_DIM * 4u, 1u, 0u, rd_t);
                    noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_w_proj, (uint32_t)(uintptr_t)wp,
                                      4u * NC_DIM * 2u, 2u, 0u, rd_t);
                    dec_wait_noc0(rd_t, 0x07u);
                    if (qwp_need == 2u) {
                        noc0_mcast_all(kMtpQwpL1, kMtpQwpL1, 48u * 1024u, false);
                    }
                } else if (need_qwp_mcast) {
                    noc0_mcast_all(kMtpQwpL1, kMtpQwpL1, 48u * 1024u, false);
                }
            }
            if (g_mtp_qwp_scope < qwp_need) {
                g_mtp_qwp_scope = qwp_need;
            }
            if (need_idx_mcast || need_qwp_mcast) {
                mcast_release();
            }
        } else if (!prefetch_qwp_direct) {
            const bool need_mcast = (!split_qkv_l1 && m_rows > 1u) || (m_out > 1u) || (m_rows > 1u);
            if (prefetch_qwp && split_qkv_l1 && m_out > 1u && c.num_rects > 1u) {
                dec_rect_mcast_12((uint32_t)(uintptr_t)qw, 48u * 1024u, (uint32_t)(uintptr_t)kn_w, 1024u);
            } else {
                if (rank == 0u) {
                    if (!split_qkv_l1 && m_rows > 1u) {
                        noc0_mcast_all(kIdxRawL1, kIdxRawL1, m_rows * 512u, false);
                    }
                    if (!prefetch_qwp) {
                        // Pipeline all 5 metadata reads concurrently in 1 DRAM RTT!
                        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                        noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_q_in_w,
                                          (uint32_t)(uintptr_t)qw, NC_DIM * 4u, 0u, 0u, rd_t);
                        noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_q_in_b,
                                          (uint32_t)(uintptr_t)qb, NC_DIM * 4u, 1u, 0u, rd_t);
                        noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_w_proj,
                                          (uint32_t)(uintptr_t)wp, 4u * NC_DIM * 2u, 2u, 0u, rd_t);
                        noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_k_norm_w,
                                          (uint32_t)(uintptr_t)kn_w, 512u, 3u, 0u, rd_t);
                        noc0_read_chunked(c.dram_noc0[0], ld.meta_dram_addr + mh.off_dsa_k_norm_b,
                                          (uint32_t)(uintptr_t)kn_b, 512u, 4u, 0u, rd_t);
                        dec_wait_noc0(rd_t, 0x1Fu);
                    }
                    if (m_out > 1u) {
                        noc0_mcast_all((uint32_t)(uintptr_t)qw, (uint32_t)(uintptr_t)qw, 48u * 1024u, false);
                    }
                    if (m_rows > 1u) {
                        noc0_mcast_all((uint32_t)(uintptr_t)kn_w, (uint32_t)(uintptr_t)kn_w, 1024u, false);
                    }
                }
                if (need_mcast) {
                    mcast_release();
                }
            }
        }

        auto load_xm_row = [&](uint32_t src_m) -> uint32_t {
            uint32_t xm_l1 = (uint32_t)(uintptr_t)xm;
            if (m_rows == 1u) {
                xm_l1 = NC_DEC_X_ACT_ADDR;
            } else if (x_mixer_in_streams) {
                if (x_mixer_l1_addr == NC_DEC_X_ACT_ADDR) {
                    dsa_untile_xm_row_o2(src_m, xm_l1);
                } else if (src_m == rank) {
                    xm_l1 = x_mixer_l1_addr;
                } else {
                    noc0_read_sync(c.all_coords[src_m], x_mixer_l1_addr, xm_l1, NC_DIM * 2u);
                }
            } else if (x_mixer_in_y_l1) {
                xm_l1 = NC_DEC_Y_L1_ADDR + src_m * NC_DIM * 2u;
            } else {
                noc0_read_sync(c.dram_noc0[0], scr_base + kScrBufA + src_m * NC_DIM * 2u, xm_l1, NC_DIM * 2u);
            }
            return xm_l1;
        };

        const bool ln_only = split_ln_wp;
        for (uint32_t i = rank; i < m_out; i += nc) {
            const uint32_t src_m = compact ? uint32_t(sel_map[i]) : i;
            const uint32_t xm_l1 = load_xm_row(src_m);
            const uint32_t q_dst_l1 = (m_out == 1u && rank == 0u) ? NC_DEC_X_ACT_ADDR : (uint32_t)(uintptr_t)q_out;
            volatile NcTensixOpDesc &d = dsa_op_desc();
            d.ln_x_l1 = xm_l1;
            d.ln_w_l1 = (uint32_t)(uintptr_t)qw;
            d.ln_b_l1 = (uint32_t)(uintptr_t)qb;
            d.ln_wp_l1 = ln_only ? 0u : (uint32_t)(uintptr_t)wp;
            d.ln_wout_l1 = (uint32_t)(uintptr_t)wout;
            d.aux_l1 = (uint32_t)(uintptr_t)aux_sc;
            d.out_l1 = q_dst_l1;
            d.ln_dim = NC_DIM;
            d.ln_scale_bits = kWeightsScaleBits;
            const uint32_t seq = dec_launch_dsa_op(NC_WCMD_DSA_LN_WPROJ);
            do_kidx_ln(i);
            dec_wait_dsa_op(seq);
            FENCE();

            const uint32_t vc = rank & 3u;
            if (!ln_only) {
                for (uint32_t h = 0u; h < 4u; ++h) {
                    wi_pack[h] = wout[h * 16u];
                }
                for (uint32_t h = 4u; h < 16u; ++h) {
                    wi_pack[h] = 0.0f;
                }
                FENCE();
            }
            if (rank == 0u) {
                if (!ln_only) {
                    uint32_t wr_w = PHYS_RD32(kNoc1WrAck);
                    dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kWidxLeadL1 + i * 64u, 0u,
                                              (uint32_t)(uintptr_t)wi_pack, 64u, vc, wr_w);
                    gdp_noc1_drain(wr_w);
                    FENCE();
                }
                if (kDecModeB1 && m_out == 1u) {
                    noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, false);
                } else if (qin_way_b) {
                    // Way B: keep q_out locally at NC_DEC_SCRATCH_ADDR + 0x2000u (ZERO 48 KiB write to Lead Y_L1!)
                } else if (qin_in_l1) {
                    noc0_write_sync(g_my_noc0, NC_DEC_Y_L1_ADDR + 0x10000u + i * NC_DIM * 2u, q_dst_l1, NC_DIM * 2u);
                } else {
                    noc1_write_sync(c.dram_noc1[0], q_in_dram + i * NC_DIM * 2u, q_dst_l1, NC_DIM * 2u, vc);
                }
            } else if (qin_way_b) {
                if (!ln_only) {
                    uint32_t wr_w = PHYS_RD32(kNoc1WrAck);
                    dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kWidxLeadL1 + i * 64u, 0u,
                                              (uint32_t)(uintptr_t)wi_pack, 64u, vc, wr_w);
                    gdp_noc1_drain(wr_w);
                }
            } else if (ln_only) {
                if (qin_in_l1) {
                    noc1_write_sync(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + 0x10000u + i * NC_DIM * 2u, q_dst_l1,
                                    NC_DIM * 2u, vc);
                } else {
                    noc1_write_sync(c.dram_noc1[0], q_in_dram + i * NC_DIM * 2u, q_dst_l1, NC_DIM * 2u, vc);
                }
            } else {
                uint32_t wr_w = PHYS_RD32(kNoc1WrAck);
                if (qin_in_l1) {
                    gdp_noc1_write_fast(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + 0x10000u + i * NC_DIM * 2u, q_dst_l1,
                                        NC_DIM * 2u, vc, wr_w);
                } else {
                    gdp_noc1_write_fast(c.dram_noc1[0], q_in_dram + i * NC_DIM * 2u, q_dst_l1, NC_DIM * 2u, vc, wr_w);
                }
                dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kWidxLeadL1 + i * 64u, 0u, (uint32_t)(uintptr_t)wi_pack,
                                          64u, vc, wr_w);
                gdp_noc1_drain(wr_w);
            }
        }

        // Parallel WPROJ-ONLY on cores m_out .. 2*m_out-1 (2x faster Step 3 on B1R4, B8R1, B8R4!)
        if (split_ln_wp && rank >= m_out && rank < 2u * m_out) {
            const uint32_t i = rank - m_out;
            const uint32_t src_m = compact ? uint32_t(sel_map[i]) : i;
            const uint32_t xm_l1 = load_xm_row(src_m);
            volatile NcTensixOpDesc &d = dsa_op_desc();
            d.ln_x_l1 = xm_l1;
            d.ln_w_l1 = 0u; // WPROJ-ONLY mode!
            d.ln_b_l1 = 0u;
            d.ln_wp_l1 = (uint32_t)(uintptr_t)wp;
            d.ln_wout_l1 = (uint32_t)(uintptr_t)wout;
            d.aux_l1 = (uint32_t)(uintptr_t)aux_sc;
            d.out_l1 = 0u;
            d.ln_dim = NC_DIM;
            d.ln_scale_bits = kWeightsScaleBits;
            const uint32_t seq = dec_launch_dsa_op(NC_WCMD_DSA_LN_WPROJ);
            if (m_out < m_rows && rank < m_rows) {
                do_kidx_ln(rank);
            }
            dec_wait_dsa_op(seq);
            FENCE();
            for (uint32_t h = 0u; h < 4u; ++h) {
                wi_pack[h] = wout[h * 16u];
            }
            for (uint32_t h = 4u; h < 16u; ++h) {
                wi_pack[h] = 0.0f;
            }
            FENCE();
            uint32_t wr_w = PHYS_RD32(kNoc1WrAck);
            dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kWidxLeadL1 + i * 64u, 0u, (uint32_t)(uintptr_t)wi_pack, 64u,
                                      rank & 3u, wr_w);
            gdp_noc1_drain(wr_w);
        }

        // Compact mode (m_out < m_rows): finish remaining k_idx rows in parallel!
        if (m_out < m_rows) {
            const uint32_t kidx_done_lim = split_ln_wp ? (2u * m_out) : m_out;
            for (uint32_t m = rank; m < m_rows; m += nc) {
                if (m >= kidx_done_lim) {
                    do_kidx_ln(m);
                }
            }
        }
        }
    }
    if (step1_pre_ln_wp_m24) {
        // q_out[0..m_out-1] already ready on Cores 112..112+m_out-1 before Step 1 sync_chip() -> ZERO barrier!
        static constexpr uint8_t kPreLnOwners[4] = {112u, 113u, 114u, 115u};
        parallel_tile_from_owners_to_xact(NC_DEC_SCRATCH_ADDR + 0x2000u, m_out, NC_DIM, kPreLnOwners);
    } else {
        if (kDecModeB1 && m_out == 1u && m_rows == 1u) {
            mcast_release();
        } else if (qin_way_b && m_out > 1u && m_out == m_rows && nc >= 96u) {
            dec_owner_ready_for_xact(split_ln_wp ? (2u * m_out) : m_out);
        } else {
            sync_chip();
        }

        if (m_out > 1u) {
            if (qin_way_b) {
                parallel_tile_from_owners_to_xact(NC_DEC_SCRATCH_ADDR + 0x2000u, m_out, NC_DIM);
            } else if (qin_in_l1) {
                parallel_tile_lead_to_xact(NC_DEC_Y_L1_ADDR + 0x10000u, m_out, NC_DIM);
            } else {
                broadcast_x_to_all(q_in_dram, true, m_out, NC_DIM);
                sync_chip(); // Core 0 src_rm was Y_L1; drain before dsa_idx_proj writes Y_L1 (only m_out > 16)
            }
        }
    }

    bool pt_prefetched = false;
    bool qidx_on_leaders = false;
    {
        auto *committed_blks = (uint32_t *)(NC_DEC_SCALAR_ADDR + 0x300u); // 16B-aligned per user: committed_blks[u * 4]
        const uint32_t vc = rank & 3u;
        const uint32_t n_qheads = m_out * 4u;

        // Compute committed_blks + active-user page-table prefetch geometry locally on ALL cores (~30 ns)!
        for (uint32_t u = 0u; u < cmd.batch_size; ++u) {
            uint32_t max_pos = 0u;
            uint32_t min_pos = 0xFFFFFFFFu;
            bool any_u = false;
            for (uint32_t m = 0u; m < m_rows; ++m) {
                if (cmd.tok_user[m] == u) {
                    any_u = true;
                    if (cmd.tok_pos[m] >= max_pos) {
                        max_pos = cmd.tok_pos[m];
                    }
                    if (cmd.tok_pos[m] < min_pos) {
                        min_pos = cmd.tok_pos[m];
                    }
                }
            }
            uint32_t cb_u = 0u;
            if (any_u) {
                if (cmd.user_commit_state[u]) {
                    cb_u = max_pos >> 4;
                } else {
                    const bool explicit_spec =
                        (cmd.spec_verify_mode != 0u || cmd.tok_base_pos[u] != 0u || cmd.spec_init_stage[u] != 0u);
                    const uint32_t base_pos = explicit_spec ? cmd.tok_base_pos[u] : min_pos;
                    cb_u = base_pos >> 4;
                }
            }
            committed_blks[u * 4u] = cb_u;
        }

        uint32_t pre_n_act_u = 0u;
        uint32_t pre_act_u[NC_MAX_BATCH]{};
        uint32_t pre_max_u_nblks = 0u;
        for (uint32_t u = 0u; u < cmd.batch_size; ++u) {
            uint32_t cnt = 0u;
            uint32_t mp = 0u;
            for (uint32_t i = 0u; i < m_out; ++i) {
                const uint32_t om = compact ? uint32_t(sel_map[i]) : i;
                if (cmd.tok_user[om] == u) {
                    ++cnt;
                    if (cmd.tok_pos[om] > mp) {
                        mp = cmd.tok_pos[om];
                    }
                }
            }
            if (cnt > 0u) {
                pre_act_u[pre_n_act_u++] = u;
                const uint32_t nb = (mp >> 4) + 1u;
                if (nb > pre_max_u_nblks) {
                    pre_max_u_nblks = nb;
                }
            }
        }
        const uint32_t pre_pt_bytes = c.max_pages_per_user * 4u;
        const uint32_t pre_need_pages = (pre_max_u_nblks + 15u) >> 4;
        uint32_t pre_pt_read_b = ((pre_need_pages * 4u) + 63u) & ~63u;
        if (pre_pt_read_b < 64u) {
            pre_pt_read_b = 64u;
        }
        if (pre_pt_read_b > pre_pt_bytes) {
            pre_pt_read_b = pre_pt_bytes;
        }
        const bool do_pt_prefetch =
            overlap_step4_kv && (nc >= 33u + cmd.batch_size) && ((pre_n_act_u * pre_pt_read_b) <= 0x8000u);

        const auto do_qidx_head = [&](uint32_t mh) __attribute__((noinline, optimize("Os"))) {
            auto *qr_buf = (float *)(NC_DEC_SCRATCH_ADDR + 0x16000u);   // 512 B
            auto *qi_bf = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x16400u); // 256 B
            const float *qr_src = (const float *)(NC_DEC_Y_L1_ADDR + mh * 512u);
            if (rank != 0u) {
                noc0_read_sync(c.lead_coord, NC_DEC_Y_L1_ADDR + mh * 512u, (uint32_t)(uintptr_t)qr_buf, 512u);
                qr_src = qr_buf;
            }
            nc_math::ue8m0_quant_deq_128_to_bf16(qr_src, qi_bf, true);
            FENCE();
            uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
            dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kQidxLeadL1 + mh * 256u, 0u, (uint32_t)(uintptr_t)qi_bf,
                                      256u, vc, wr_i);
            gdp_noc1_drain(wr_i);
        };

        const auto append_commit_tok = [&](uint32_t m, uint32_t tail_dram, uint16_t *kv_tmp) {
            const uint32_t t_in_blk = cmd.tok_pos[m] & 15u;
            uint32_t k_src = (uint32_t)(uintptr_t)kv_tmp;
            uint32_t v_src = (uint32_t)(uintptr_t)(kv_tmp + 256u);
            uint32_t ki_src = (uint32_t)(uintptr_t)(kv_tmp + 512u);
            if (direct_kv_user) {
                const uint32_t loc = uint32_t(tok_u_idx[m]);
                k_src = kKvUserL1 + loc * 1024u;
                v_src = k_src + 512u;
                ki_src = kKidxUserL1 + loc * 256u;
            } else {
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                const bool local_kv = (qkv_in_l1 && rank == 0u);
                const uint32_t kv_l1_src = split_qkv_l1 ? (kKvLeadL1 + m * 1024u) : (kQkvLeadL1 + (m * 1536u + 1024u) * 2u);
                if (!local_kv) {
                    const uint32_t kv_coord = qkv_in_l1 ? c.lead_coord : c.dram_noc0[0];
                    const uint32_t kv_src = qkv_in_l1 ? kv_l1_src : (qkv_dram + (m * 1536u + 1024u) * 2u);
                    noc0_read_chunked(kv_coord, kv_src, k_src, 1024u, 0u, vc, rd_t);
                }
                if (rank != 0u) {
                    noc0_read_chunked(c.lead_coord, kKidxLeadL1 + m * 256u, ki_src, 256u, 1u, vc, rd_t);
                } else {
                    gdp_copy_u32(ki_src, kKidxLeadL1 + m * 256u, 64u);
                }
                if (local_kv) {
                    noc0_write_sync(g_my_noc0, k_src, kv_l1_src, 1024u);
                }
                if (!local_kv || rank != 0u) {
                    dec_wait_noc0(rd_t, ((!local_kv) ? 0x01u : 0u) | ((rank != 0u) ? 0x02u : 0u));
                }
                FENCE();
            }
            const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 3u;
            noc1_write_async(c.dram_noc1[0], tail_dram + t_in_blk * 512u, k_src, 512u, 0u, vc);
            noc1_write_async(c.dram_noc1[0], tail_dram + 8192u + t_in_blk * 512u, v_src, 512u, 1u, vc);
            noc1_write_async(c.dram_noc1[0], tail_dram + 16384u + t_in_blk * 256u, ki_src, 256u, 2u, vc);
            dec_wait_noc1(wr_t, 0x07u);
        };

        const auto do_user_kv_append = [&](uint32_t u) __attribute__((noinline, optimize("Os"))) {
            auto *kv_tmp = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x12000u);
            uint32_t min_pos = 0xFFFFFFFFu;
            bool any_u = false;
            for (uint32_t m = 0u; m < m_rows; ++m) {
                if (cmd.tok_user[m] == u) {
                    any_u = true;
                    if (cmd.tok_pos[m] < min_pos) {
                        min_pos = cmd.tok_pos[m];
                    }
                }
            }
            if (!any_u) {
                return;
            }
            if (step1_pre_ln_wp_m24) {
                while (*(const volatile uint32_t *)kDsaKidxArr < uint32_t(u_tok_cnt[u])) {
                    FENCE();
                }
                FENCE();
            }
            if (cmd.user_commit_state[u]) {
                const uint32_t tail_dram = ld.state_aux_addr + u * ld.state_aux_stride;
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    if (cmd.tok_user[m] != u) {
                        continue;
                    }
                    append_commit_tok(m, tail_dram, kv_tmp);
                    if ((cmd.tok_pos[m] & 15u) == 15u) {
                        break;
                    }
                }
            } else {
                const bool explicit_spec =
                    (cmd.spec_verify_mode != 0u || cmd.tok_base_pos[u] != 0u || cmd.spec_init_stage[u] != 0u);
                const uint32_t base_pos = explicit_spec ? cmd.tok_base_pos[u] : min_pos;
                const uint32_t blk0 = base_pos >> 4;
                const uint32_t tib = base_pos & 15u;
                const uint32_t stage0_dram = ld.state_aux_addr + (u + NC_MAX_BATCH) * ld.state_aux_stride;
                const uint32_t stage1_dram = ld.state_aux_addr + (u + 2u * NC_MAX_BATCH) * ld.state_aux_stride;
                if ((!explicit_spec || cmd.spec_init_stage[u] != 0u) && tib > 0u) {
                    // Exact tib-only copy: ONLY rows [0..tib-1] of K, V, K_idx are valid before base_pos!
                    const uint32_t live_dram = ld.state_aux_addr + u * ld.state_aux_stride;
                    const uint32_t kv_b = tib * 512u; // <= 7,680 B (64B aligned)
                    const uint32_t ki_b = tib * 256u; // <= 3,840 B (64B aligned)
                    const uint32_t rd_t = PHYS_RD32(kNoc0RdResp) + 3u;
                    noc0_read_raw(c.dram_noc0[0], live_dram + 0u, NC_DEC_SCRATCH_ADDR + 0u, kv_b, 0u, vc);
                    noc0_read_raw(c.dram_noc0[0], live_dram + 8192u, NC_DEC_SCRATCH_ADDR + 8192u, kv_b, 1u, vc);
                    noc0_read_raw(c.dram_noc0[0], live_dram + 16384u, NC_DEC_SCRATCH_ADDR + 16384u, ki_b, 2u, vc);
                    dec_wait_noc0(rd_t, 0x07u);
                    FENCE();
                    const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 3u;
                    noc1_write_async(c.dram_noc1[0], stage0_dram + 0u, NC_DEC_SCRATCH_ADDR + 0u, kv_b, 0u, vc);
                    noc1_write_async(c.dram_noc1[0], stage0_dram + 8192u, NC_DEC_SCRATCH_ADDR + 8192u, kv_b, 1u, vc);
                    noc1_write_async(c.dram_noc1[0], stage0_dram + 16384u, NC_DEC_SCRATCH_ADDR + 16384u, ki_b, 2u, vc);
                    dec_wait_noc1(wr_t, 0x07u);
                    FENCE();
                }
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    if (cmd.tok_user[m] != u) {
                        continue;
                    }
                    const uint32_t pos = cmd.tok_pos[m];
                    const uint32_t blk = pos >> 4;
                    const uint32_t dst_tail = (blk == blk0) ? stage0_dram : stage1_dram;
                    append_commit_tok(m, dst_tail, kv_tmp);
                }
            }
        };

        const auto reset_dsa_lf_flags = [&]() {
            *(volatile uint32_t *)kDsaHubArr = 0u;
            *(volatile uint32_t *)kDsaWrkArr = 0u;
            *(volatile uint32_t *)kDsaLeadHistArr = 0u;
            *(volatile uint32_t *)kDsaLeadMetaArr = 0u;
            *(volatile uint32_t *)kDsaLeadColArr = 0u;
            FENCE();
        };

        const auto run_pt_prefetch = [&]() {
            dsa_read_pt_rows_dram(c.page_table_addr, pre_act_u, pre_n_act_u, pre_pt_bytes, NC_DEC_SCRATCH_ADDR,
                                  pre_pt_read_b, vc);
            FENCE();
            constexpr uint32_t kPtRowL1Pre = NC_DEC_W_RING_ADDR + 0x24000u;
            uint32_t wr_p = PHYS_RD32(kNoc1WrAck);
            dec_write_to_rect_leaders(qidx_ldr, qidx_nr, kPtRowL1Pre, 0u, NC_DEC_SCRATCH_ADDR,
                                      pre_n_act_u * pre_pt_read_b, vc, wr_p);
            gdp_noc1_drain(wr_p);
        };

        if (use_ks3_idx) {
            if (rank < 96u) {
                const uint32_t s = rank & 31u;
                const uint32_t p = rank >> 5;
                const uint32_t k_start = p * 64u;
                const uint32_t part_b = m_out * 64u;
                dsa_run_mvmul_ksplit(ld.dsa_idx_proj_addr, s, k_start, 64u, NC_DIM >> 4, wf_idx, m_out,
                                     [&](const void *out_ptr) {
                                         const uint32_t out_base = (uint32_t)(uintptr_t)out_ptr;
                                         if (p != 0u) {
                                             const uint32_t dst_coord = c.all_coords[s];
                                             const uint32_t dst_part =
                                                 NC_DEC_SCRATCH_ADDR + 0x18000u + (p - 1u) * 0x800u;
                                             noc1_write_sync(dst_coord, dst_part, out_base, part_b, vc);
                                             noc1_atomic_inc(dst_coord, kDsaKsFlag);
                                         } else {
                                             while (*(const volatile uint32_t *)kDsaKsFlag < 2u) {
                                                 FENCE();
                                             }
                                             FENCE();
                                             const auto *p0 = (const float *)out_base;
                                             const auto *p1 = (const float *)(NC_DEC_SCRATCH_ADDR + 0x18000u);
                                             const auto *p2 = (const float *)(NC_DEC_SCRATCH_ADDR + 0x18800u);
                                             auto *sum_f = (float *)(NC_DEC_SCRATCH_ADDR + 0x19000u);
                                             dsa_ks3_sum_o2(sum_f, p0, p1, p2, m_out * 16u);
                                             FENCE();
                                         }
                                     });
                if (rank < 32u) {
                    dsa_fuse_qidx_from_p0(NC_DEC_SCRATCH_ADDR + 0x19000u, m_out, kQidxLeadL1, qidx_ldr, qidx_nr, vc);
                }
            } else if (rank < 96u + cmd.batch_size) {
                do_user_kv_append(rank - 96u);
            } else if (do_pt_prefetch && rank == 96u + cmd.batch_size) {
                run_pt_prefetch();
            }
            pt_prefetched = do_pt_prefetch;
            qidx_on_leaders = true;
            reset_dsa_lf_flags();
            sync_chip();
        } else if (overlap_step4_kv) {
            if (rank < 32u) {
                uint32_t qidx_src_l1 = NC_DEC2_OUT_RING_ADDR;
                run_local_dec_mvmul(ld.dsa_idx_proj_addr, rank, 1u, NC_DIM >> 4, wf_idx, m_out, 0u, 0u, nullptr,
                                    [&](uint32_t, uint32_t, const void *out_ptr) {
                                        qidx_src_l1 = (uint32_t)(uintptr_t)out_ptr;
                                    });
                dsa_fuse_qidx_from_p0(qidx_src_l1, m_out, kQidxLeadL1, qidx_ldr, qidx_nr, vc);
            } else if (rank < 32u + cmd.batch_size) {
                do_user_kv_append(rank - 32u);
            } else if (do_pt_prefetch && rank == 32u + cmd.batch_size) {
                run_pt_prefetch();
            }
            pt_prefetched = do_pt_prefetch;
            qidx_on_leaders = true;
            reset_dsa_lf_flags();
            sync_chip();
        } else {
            run_mvmul_strips(ld.dsa_idx_proj_addr, 32u, NC_DIM >> 4, wf_idx, m_out, 0u, OutSink::LeadL1F32,
                             NC_DEC_Y_L1_ADDR, 512u);
            sync_chip();

            const bool overlap_qidx = (nc > cmd.batch_size);
            if (rank < cmd.batch_size) {
                do_user_kv_append(rank);
            } else if (overlap_qidx) {
                const uint32_t q_workers = nc - cmd.batch_size;
                for (uint32_t mh = rank - cmd.batch_size; mh < n_qheads; mh += q_workers) {
                    do_qidx_head(mh);
                }
            }
            if (overlap_qidx) {
                reset_dsa_lf_flags();
            }
            sync_chip();

            if (!overlap_qidx) {
                for (uint32_t mh = rank; mh < n_qheads; mh += nc) {
                    do_qidx_head(mh);
                }
                reset_dsa_lf_flags();
                sync_chip();
            }
        }

        // Phase 5b: Parallel 40-core BFP8 KV+Idx block flush (ZERO overhead when no user crossed t_in_blk == 15!).
        // All buffers live in SCRATCH_ADDR + [0..0x0E240) << kMtpQwpL1 (SCRATCH+0x48000), preserving persistent MTP cache!
        uint32_t u_next_m[NC_MAX_BATCH]{};
        uint32_t flush_u[NC_MAX_BATCH]{};
        uint32_t flush_pos[NC_MAX_BATCH]{};
        uint32_t n_flush = 0u;
        for (uint32_t u = 0u; u < cmd.batch_size; ++u) {
            u_next_m[u] = m_rows;
            if (!cmd.user_commit_state[u]) {
                continue;
            }
            for (uint32_t m = 0u; m < m_rows; ++m) {
                if (cmd.tok_user[m] == u && (cmd.tok_pos[m] & 15u) == 15u) {
                    flush_u[n_flush] = u;
                    flush_pos[n_flush] = cmd.tok_pos[m];
                    ++n_flush;
                    u_next_m[u] = m + 1u;
                    break;
                }
            }
        }
        while (n_flush > 0u) {
            const uint32_t pt_bytes = c.max_pages_per_user * 4u;
            constexpr uint32_t kTailL1 = NC_DEC_SCRATCH_ADDR;             // 20,480 B (0x0E4000..0x0E9000)
            constexpr uint32_t kBlkOutA = NC_DEC_SCRATCH_ADDR + 0x06000u; // 10,880 B (0x0EA000..0x0ECA80)
            constexpr uint32_t kBlkOutB = NC_DEC_SCRATCH_ADDR + 0x0A000u; // 10,880 B (0x0EE000..0x0F0A80)
            constexpr uint32_t kTileTmp = NC_DEC_SCRATCH_ADDR + 0x0E000u; //    272 B (0x0F2000..0x0F2110)
            constexpr uint32_t kPtTmpL1 = NC_DEC_SCRATCH_ADDR + 0x0E200u; //     64 B (0x0F2200..0x0F2240)
            for (uint32_t fi = 0u; fi < n_flush; ++fi) {
                const uint32_t u = flush_u[fi];
                const uint32_t pos = flush_pos[fi];
                const uint32_t tail_dram = ld.state_aux_addr + u * ld.state_aux_stride;
                const uint32_t blk_out_l1 = (fi & 1u) ? kBlkOutB : kBlkOutA;
                uint32_t flush_page_id = 0u;
                if (rank == 0u) {
                    const uint32_t pt_byte_off = u * pt_bytes + (pos >> 8) * 4u;
                    const uint32_t pt_aligned = (c.page_table_addr + pt_byte_off) & ~63u;
                    const uint32_t pt_lane = ((c.page_table_addr + pt_byte_off) & 63u) >> 2;
                    const uint32_t rd_t = PHYS_RD32(kNoc0RdResp) + 3u;
                    noc0_read_raw(c.dram_noc0[0], tail_dram, kTailL1, 16384u, 0u, 0u);
                    noc0_read_raw(c.dram_noc0[0], tail_dram + 16384u, kTailL1 + 16384u, 4096u, 1u, 0u);
                    noc0_read_raw(c.dram_noc0[0], pt_aligned, kPtTmpL1, 64u, 2u, 0u);
                    dec_wait_noc0(rd_t, 0x07u);
                    FENCE();
                    flush_page_id = ((const uint32_t *)kPtTmpL1)[pt_lane];
                    noc0_mcast_all(kTailL1, kTailL1, 20480u, false);
                }
                sync_chip();

                const auto *tail_buf = (const uint16_t *)kTailL1;
                for (uint32_t tile_idx = rank; tile_idx < 40u; tile_idx += nc) {
                    uint32_t exp_off = 0u, dat_off = 0u;
                    nc_dsa_util::pack_bfp8_16tok_kv_idx_tile_offsets(tile_idx, exp_off, dat_off);
                    nc_dsa_util::pack_bfp8_16tok_kv_idx_tile(tail_buf, tail_buf + 4096u, tail_buf + 8192u, tile_idx,
                                                             (uint8_t *)kTileTmp);
                    FENCE();
                    if (rank == 0u) {
                        gdp_copy_u32(blk_out_l1 + exp_off, kTileTmp, 4u);
                        gdp_copy_u32(blk_out_l1 + dat_off, kTileTmp + 16u, 64u);
                    } else {
                        const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 2u;
                        noc1_write_async(c.lead_noc1_coord, blk_out_l1 + exp_off, kTileTmp, 16u, 0u, vc);
                        noc1_write_async(c.lead_noc1_coord, blk_out_l1 + dat_off, kTileTmp + 16u, 256u, 1u, vc);
                        dec_wait_noc1(wr_t, 0x03u);
                    }
                }
                sync_chip();

                if (rank == 0u) {
                    const uint32_t bip = (pos >> 4) & 15u;
                    const uint32_t ch = bip & 7u;
                    const uint32_t ch_slot = bip >> 3;
                    const uint32_t dst_addr =
                        ld.state_primary_addr + flush_page_id * ld.state_primary_stride + ch_slot * NC_DSA_BLK_BYTES;
                    if (fi + 1u < n_flush) {
                        noc1_write_async(c.dram_noc1[ch], dst_addr, blk_out_l1, NC_DSA_BLK_BYTES, 3u, 0u);
                    } else {
                        noc1_write_sync(c.dram_noc1[ch], dst_addr, blk_out_l1, NC_DSA_BLK_BYTES, 0u);
                    }
                }
            }
            bool any_more = false;
            for (uint32_t u = 0u; u < cmd.batch_size; ++u) {
                for (uint32_t m = u_next_m[u]; m < m_rows; ++m) {
                    if (cmd.tok_user[m] == u) {
                        any_more = true;
                        break;
                    }
                }
            }
            const uint32_t kv_base_rank = direct_kv_user ? 96u : 0u;
            if (any_more && rank >= kv_base_rank && rank < kv_base_rank + cmd.batch_size &&
                u_next_m[rank - kv_base_rank] < m_rows) {
                const uint32_t u = rank - kv_base_rank;
                const uint32_t tail_dram = ld.state_aux_addr + u * ld.state_aux_stride;
                auto *kv_tmp = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x12000u);
                for (uint32_t m = u_next_m[u]; m < m_rows; ++m) {
                    if (cmd.tok_user[m] != u) {
                        continue;
                    }
                    append_commit_tok(m, tail_dram, kv_tmp);
                    if ((cmd.tok_pos[m] & 15u) == 15u) {
                        break;
                    }
                }
            }
            sync_chip();

            n_flush = 0u;
            if (any_more) {
                for (uint32_t u = 0u; u < cmd.batch_size; ++u) {
                    const uint32_t start_m = u_next_m[u];
                    u_next_m[u] = m_rows;
                    if (!cmd.user_commit_state[u]) {
                        continue;
                    }
                    for (uint32_t m = start_m; m < m_rows; ++m) {
                        if (cmd.tok_user[m] == u && (cmd.tok_pos[m] & 15u) == 15u) {
                            flush_u[n_flush] = u;
                            flush_pos[n_flush] = cmd.tok_pos[m];
                            ++n_flush;
                            u_next_m[u] = m + 1u;
                            break;
                        }
                    }
                }
            }
        }
    }

    // Step 6: 4-Chip Sharded 3-TRISC Indexer + Batch-Parallel 120-Core Resident-Dst Sparse MQA ONLY on m_out live rows!
    nc_prof_add(rank, 3u, wall_clock() - t_d0);
    const uint32_t t_d1 = wall_clock();
    {
        const auto *committed_blks = (const uint32_t *)(NC_DEC_SCALAR_ADDR + 0x300u);

        uint16_t eff_user[NC_MAX_M]{};
        uint32_t eff_pos[NC_MAX_M]{};
        uint8_t eff_orig[NC_MAX_M]{};
        for (uint32_t i = 0u; i < m_out; ++i) {
            const uint32_t om = compact ? uint32_t(sel_map[i]) : i;
            eff_user[i] = cmd.tok_user[om];
            eff_pos[i] = cmd.tok_pos[om];
            eff_orig[i] = uint8_t(om);
        }

        // Group live tokens by active user (r_u <= 4 draft tokens share KV reads 4x!)
        uint32_t n_act_u = 0u;
        uint32_t act_u[NC_MAX_BATCH]{};
        uint32_t u_ntok[NC_MAX_BATCH]{};
        uint32_t u_toks[NC_MAX_BATCH][4]{};
        uint32_t u_nblks[NC_MAX_BATCH]{};
        uint32_t u_sparse[NC_MAX_BATCH]{};
        uint32_t u_c0[NC_MAX_BATCH]{};
        uint32_t u_c1[NC_MAX_BATCH]{};
        uint32_t u_qsz[NC_MAX_BATCH]{};
        uint32_t max_u_nblks = 0u;
        uint32_t max_qsz = 0u;
        bool any_sparse = false;

        for (uint32_t u = 0u; u < cmd.batch_size; ++u) {
            uint32_t cnt = 0u;
            uint32_t mp = 0u;
            for (uint32_t m = 0u; m < m_out; ++m) {
                if (eff_user[m] == u) {
                    u_toks[n_act_u][cnt++] = m;
                    if (eff_pos[m] > mp) {
                        mp = eff_pos[m];
                    }
                }
            }
            if (cnt > 0u) {
                act_u[n_act_u] = u;
                u_ntok[n_act_u] = cnt;
                const uint32_t nb = (mp >> 4) + 1u;
                u_nblks[n_act_u] = nb;
                const uint32_t qs = (nb + c.num_chips - 1u) / c.num_chips;
                u_qsz[n_act_u] = qs;
                if (nb > max_u_nblks) {
                    max_u_nblks = nb;
                }
                if (qs > max_qsz) {
                    max_qsz = qs;
                }
                if (mp + 1u > NC_DSA_TOPK) {
                    u_sparse[n_act_u] = 1u;
                    any_sparse = true;
                }
                ++n_act_u;
            }
        }
#ifdef NC_DEC_MODE_B1
        if (n_act_u == 0u || n_act_u > 4u) {
            __builtin_unreachable();
        }
#endif

        bool need_prop_cores = false;
        if (n_act_u > 1u && any_sparse) {
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                const uint32_t u_uni = ((au + 1u) * nc) / n_act_u - (au * nc) / n_act_u;
                const uint32_t min_c = u_sparse[au] ? ((u_qsz[au] + 511u) >> 9) : 1u;
                if (min_c > u_uni) {
                    need_prop_cores = true;
                    break;
                }
            }
        }
        uint32_t my_au = 0u;
        if (!need_prop_cores) {
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                u_c0[au] = (au * nc) / n_act_u;
                u_c1[au] = ((au + 1u) * nc) / n_act_u;
                if (rank >= u_c0[au] && rank < u_c1[au]) {
                    my_au = au;
                }
            }
        } else {
            uint32_t cnt[NC_MAX_BATCH]{};
            uint32_t sum_c = 0u;
            uint32_t sum_w = 0u;
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                uint32_t mc = u_sparse[au] ? ((u_qsz[au] + 511u) >> 9) : 1u;
                if (mc < 1u) {
                    mc = 1u;
                }
                cnt[au] = mc;
                sum_c += mc;
                sum_w += u_nblks[au];
            }
            if (sum_c < nc && sum_w > 0u) {
                const uint32_t extra = nc - sum_c;
                uint32_t given = 0u;
                for (uint32_t au = 0u; au < n_act_u; ++au) {
                    const uint32_t add = (extra * u_nblks[au]) / sum_w;
                    cnt[au] += add;
                    given += add;
                }
                uint32_t rem = extra - given;
                for (uint32_t au = 0u; au < n_act_u && rem > 0u; ++au) {
                    if (u_sparse[au]) {
                        ++cnt[au];
                        --rem;
                    }
                }
                for (uint32_t au = 0u; au < n_act_u && rem > 0u; ++au) {
                    ++cnt[au];
                    --rem;
                }
            } else if (sum_c > nc) {
                uint32_t assigned = 0u;
                for (uint32_t au = 0u; au < n_act_u; ++au) {
                    const uint32_t target = (au + 1u == n_act_u) ? (nc - assigned) : ((cnt[au] * nc) / sum_c);
                    cnt[au] = (target >= 1u) ? target : 1u;
                    assigned += cnt[au];
                }
                while (assigned > nc) {
                    uint32_t best = 0u;
                    for (uint32_t au = 1u; au < n_act_u; ++au) {
                        if (cnt[au] > cnt[best]) {
                            best = au;
                        }
                    }
                    --cnt[best];
                    --assigned;
                }
            }
            uint32_t cur_c = 0u;
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                u_c0[au] = cur_c;
                cur_c += cnt[au];
                u_c1[au] = cur_c;
                if (rank >= u_c0[au] && rank < u_c1[au]) {
                    my_au = au;
                }
            }
        }
        const uint32_t my_u = act_u[my_au];
        const uint32_t my_ru = u_ntok[my_au];
        const uint32_t my_unc = u_c1[my_au] - u_c0[my_au];
        const uint32_t my_lr = rank - u_c0[my_au];
        const uint32_t my_ngrp = (my_ru <= 2u) ? 1u : 2u;
        const uint32_t my_comm_b = committed_blks[my_u * 4u];
        const auto tail_dram_for_blk = [&](uint32_t blk) -> uint32_t {
            if (cmd.user_commit_state[my_u]) {
                return ld.state_aux_addr + my_u * ld.state_aux_stride;
            }
            const uint32_t slot = (blk == my_comm_b) ? (my_u + NC_MAX_BATCH) : (my_u + 2u * NC_MAX_BATCH);
            return ld.state_aux_addr + slot * ld.state_aux_stride;
        };

        // L1 layout during Step 6 (W_RING + OUT_RING + SCRATCH free!):
        constexpr uint32_t kKvRingL1 = NC_DEC_W_RING_ADDR;              // 0x0A0000: 4 x 18,432 B (73,728 B)
        constexpr uint32_t kQTiledL1 = NC_DEC_W_RING_ADDR + 0x13000u;   // 0x0B3000: 8,192 B
        constexpr uint32_t kAuxL1 = NC_DEC_W_RING_ADDR + 0x15000u;      // 0x0B5000: 1,024 B (w_idx / p_l1)
        constexpr uint32_t kMqaOutL1 = NC_DEC_W_RING_ADDR + 0x16000u;   // 0x0B6000: 18,432 B (m+l+Acc)
        constexpr uint32_t kTailTmpL1 = NC_DEC_W_RING_ADDR + 0x1C000u;  // 0x0BC000: 16,384 B (Step 6a-6d); expands in 6e
        constexpr uint32_t kPtRowL1 = NC_DEC_W_RING_ADDR + 0x24000u;    // 0x0C4000..0x0D4000: 64 KiB (all n_act_u page tables!)
        constexpr uint32_t kMyScoresL1 = NC_DEC_SCRATCH_ADDR;           // 0x0E4000: 128 KiB (up to 512 blks/core)
        constexpr uint32_t kMaskAllL1 = NC_DEC_SCRATCH_ADDR + 0x20000u; // 0x104000: raw 4-chip active masks (+ trailers)
        constexpr uint32_t kLocHistL1 = NC_DEC_OUT_RING_ADDR;           // 0x0D4000: 8,192 B (local hist / cands)
        constexpr uint32_t kHistOutL1 = NC_DEC_OUT_RING_ADDR + 0x2000u; // 0x0D6000: 1,024 B collector u32 hist out
        constexpr uint32_t kHistAcc16L1 = NC_DEC_OUT_RING_ADDR + 0x2400u; // 0x0D6400: 1,024 B SWAR u16x2 accum
        constexpr uint32_t kHistRecvL1 = NC_DEC_OUT_RING_ADDR + 0x2800u;  // 0x0D6800: 55,296 B worker-pushed hist slots
        constexpr uint32_t kCandRecvL1 = NC_DEC_OUT_RING_ADDR + 0x2000u;  // 0x0D6000: 57,344 B worker-pushed cand slots
        constexpr uint32_t kGtEqRecvL1 = NC_DEC_OUT_RING_ADDR;            // 0x0D4000: 65,536 B worker-pushed gt/eq slots
        constexpr uint32_t kRadMetaL1 = NC_DEC_SCRATCH_ADDR + 0x20000u;   // 0x104000: 512 B Lead rad summaries (Step 6b)
        constexpr uint32_t kCandStageL1 = NC_DEC_SCRATCH_ADDR + 0x21000u; // 0x105000: 92 KiB Lead cand stage (Step 6b)

        const uint32_t pt_bytes = c.max_pages_per_user * 4u;
        const uint32_t max_need_pages = (max_u_nblks + 15u) >> 4;
        uint32_t max_pt_read_b = ((max_need_pages * 4u) + 63u) & ~63u;
        if (max_pt_read_b < 64u) {
            max_pt_read_b = 64u;
        }
        if (max_pt_read_b > pt_bytes) {
            max_pt_read_b = pt_bytes;
        }
        const bool all_pt_in_l1 = (n_act_u * max_pt_read_b <= 65536u);
        // Rect leaders ALREADY hold prefetched kPtRowL1 + kWidxLeadL1 + kQidxLeadL1 -> 1-shot parallel rect mcast!
        if (pt_prefetched && qidx_on_leaders && c.num_rects > 1u) {
            const uint32_t ep = ++g_rect_mcast_epoch;
            if (qidx_is_ldr) {
                noc0_mcast_rect(qidx_my_ri, kPtRowL1, kPtRowL1, n_act_u * max_pt_read_b, false);
                if (any_sparse) {
                    noc0_mcast_rect(qidx_my_ri, kWidxLeadL1, kWidxLeadL1, m_out * 64u, false);
                    noc0_mcast_rect(qidx_my_ri, kQidxLeadL1, kQidxLeadL1, m_out * 1024u, false);
                }
            }
            rect_epoch_release(qidx_is_ldr, qidx_my_ri, ep);
        } else {
            if (rank == 0u) {
                if (pt_prefetched) {
                    noc0_mcast_all(kPtRowL1, kPtRowL1, n_act_u * max_pt_read_b, false);
                } else {
                    const uint32_t pt_stage_base = all_pt_in_l1 ? kPtRowL1 : NC_DEC_Y_L1_ADDR;
                    dsa_read_pt_rows_dram(c.page_table_addr, act_u, n_act_u, pt_bytes, pt_stage_base, max_pt_read_b,
                                          0u);
                    noc0_mcast_all(pt_stage_base, pt_stage_base, n_act_u * max_pt_read_b, false);
                }
                if (any_sparse) {
                    noc0_mcast_all(kWidxLeadL1, kWidxLeadL1, m_out * 64u, false);
                    noc0_mcast_all(kQidxLeadL1, kQidxLeadL1, m_out * 1024u, false);
                }
            }
            mcast_release();
        }
        auto *pt_row = (uint32_t *)(all_pt_in_l1 ? (kPtRowL1 + my_au * max_pt_read_b) : kPtRowL1);
        if (!all_pt_in_l1) {
            const auto *ps = (const uint32_t *)(NC_DEC_Y_L1_ADDR + my_au * max_pt_read_b);
            for (uint32_t i = 0u; i < (max_pt_read_b >> 2); ++i) {
                pt_row[i] = ps[i];
            }
            FENCE();
        }

        const uint32_t tok_q_u16 = (max_qsz + 7u) & ~7u; // 16B aligned per-token quarter mask stride in uint16_t
        const uint32_t bm_u32 = (tok_q_u16 + 31u) >> 5;
        const uint32_t bm_bytes = ((bm_u32 * 4u) + 15u) & ~15u;
        const uint32_t bm_off_b = tok_q_u16 * 2u;
        const uint32_t tr_off_b = bm_off_b + bm_bytes;
        const uint32_t tok_slot_b = (tr_off_b + 16u + 63u) & ~63u; // 64B-aligned for GDDR6 NOC0 reads (masks + bm + 16B)
        const uint32_t mask_ag_stride = ((m_out * tok_slot_b) + 255u) & ~255u;
        const uint32_t raw_mask_b = c.num_chips * mask_ag_stride;
        // Worktree A contract: kMaskAllL1 (0x104000) MUST stay below 0x120000 (kMaskL1Cap = 0x1C000) on ALL cores!
        const bool mask_in_l1 = (raw_mask_b <= kMaskL1Cap);
        const uint32_t mask_dram = c.pf_scratch_dram_addr + 0x100000u; // 7 MiB free on ch0 during decode (fits 1M B8R4)

        // Compact per-user SoA sparse mask exchange for long contexts (>= 64K: 64K, 128K, 256K, 1M):
        // Cuts ERISC AG + NOC0 mcast 2-3x @ 128K, keeps 1M B1R4 100% L1-resident, makes Step 6d O(my_mqa_blks) (<1 us)!
        const uint32_t sp_cap = (max_qsz >= 2048u) ? ((n_act_u == 1u) ? 768u : 512u) : 448u;
        uint32_t sp_u_off[NC_MAX_BATCH]{};
        uint32_t sp_off_cur = 0u;
        for (uint32_t au = 0u; au < n_act_u; ++au) {
            if (u_sparse[au]) {
                sp_u_off[au] = sp_off_cur;
                sp_off_cur += 16u + (1u + u_ntok[au]) * sp_cap * 2u;
            }
        }
        const uint32_t sp_ag_stride = (sp_off_cur + 255u) & ~255u;
        const uint32_t sp_total_b = c.num_chips * sp_ag_stride;
        const uint32_t local_dense_b = m_out * tok_slot_b;
        const uint32_t local_dense_pad = (local_dense_b + 255u) & ~255u;
        const bool try_compact = (any_sparse && !mask_in_l1 && max_qsz >= 1024u && max_qsz <= 65535u &&
                                  sp_off_cur > 0u && sp_total_b <= kMaskL1Cap &&
                                  (sp_total_b + local_dense_pad) <= 0x30000u);
        uint32_t mask_mode = mask_in_l1 ? 0u : 2u; // 0 = dense+bm L1, 1 = compact L1, 2 = DRAM spill

        // ----------------------------------------------------------------
        // Step 6a-6c: 4-Chip Sharded 3-TRISC Indexer + Worker-Push SWAR Radix Top-2048 + Zero-Stitch Raw 4-Chip Mask
        // ----------------------------------------------------------------
        if (any_sparse) {
            const uint32_t q_sz = u_qsz[my_au];
            const uint32_t nb_u = u_nblks[my_au];
            const uint32_t chip_b0 = (c.chip_rank * q_sz < nb_u) ? (c.chip_rank * q_sz) : nb_u;
            const uint32_t chip_b1 = (chip_b0 + q_sz < nb_u) ? (chip_b0 + q_sz) : nb_u;
            const uint32_t chip_nblks = chip_b1 - chip_b0;
            uint32_t n_wrk = 0u, n_bc = 1u, n_hist_col_my = 1u, col_nc = 1u;
            dsa_calc_idx_geom(n_act_u, my_unc, my_ru, chip_nblks, n_wrk, n_bc, n_hist_col_my, col_nc);
            // Contiguous block chunks [my_b0, my_b0 + my_nblks): stripes every worker across ALL 8 DRAM channels
            // AND keeps gt/eq in exact ascending block order (ZERO collector scatter/de-interleave in Step 6c!).
            const uint32_t q_blk = (n_wrk > 0u) ? (chip_nblks / n_wrk) : 0u;
            const uint32_t rem_blk = (n_wrk > 0u) ? (chip_nblks - q_blk * n_wrk) : 0u;
            const uint32_t my_b0 = (u_sparse[my_au] && my_lr < n_wrk)
                                       ? (my_lr * q_blk + ((my_lr < rem_blk) ? my_lr : rem_blk))
                                       : chip_nblks;
            const uint32_t my_nblks =
                (u_sparse[my_au] && my_lr < n_wrk) ? (q_blk + ((my_lr < rem_blk) ? 1u : 0u)) : 0u;

            // 6a: Run 3-TRISC NC_WCMD_DSA_IDX_V2 (single-pass K_idx reuse + 100% TTI_* SFPU!)
            //     Pre-issue initial BFP8 K_idx DRAM reads BEFORE zero-copy Q_idx tiling so DRAM RTT is hidden!
            if (my_nblks > 0u) {
                volatile NcTensixOpDesc &d = dsa_op_desc();
                const uint32_t vc = rank & 3u;
                uint32_t issued = 0u, landed = 0u;
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                uint32_t rd_tgt[4]{};
                while (issued < my_nblks && issued < 4u) {
                    const uint32_t blk = chip_b0 + my_b0 + issued;
                    if (blk >= my_comm_b) {
                        break;
                    }
                    const uint32_t slot = issued & 3u;
                    const uint32_t saddr = kKvRingL1 + slot * 4096u;
                    d.slot_flags[slot] = 0u; // BFP8
                    const uint32_t page_id = pt_row[blk >> 4];
                    const uint32_t bip = blk & 15u;
                    const uint32_t addr = ld.state_primary_addr + page_id * ld.state_primary_stride +
                                          (bip >> 3) * NC_DSA_BLK_BYTES + 8704u;
                    noc0_read_chunked(c.dram_noc0[bip & 7u], addr, saddr, 2176u, slot, vc, rd_issued);
                    rd_tgt[slot] = rd_issued;
                    ++issued;
                }

                auto *wi_bcast = (float *)kAuxL1; // [16, 16] = 1,024 B
                for (uint32_t i = 0u; i < 256u; ++i) {
                    wi_bcast[i] = 0.0f;
                }
                for (uint32_t q = 0u; q < my_ru; ++q) {
                    const uint32_t m = u_toks[my_au][q];
                    const auto *wi_tmp = (const float *)(kWidxLeadL1 + m * 64u);
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const float wh = wi_tmp[h];
                        float *wr = wi_bcast + (q * 4u + h) * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            wr[k] = wh;
                        }
                    }
                }
                nc_dsa_util::tile_q_idx_ptrs_bf16(kQidxLeadL1, u_toks[my_au], my_ru, (uint16_t *)kQTiledL1);
                FENCE();

                d.num_blks = my_nblks;
                d.n_grp = my_ngrp;
                d.q_l1 = kQTiledL1;
                d.aux_l1 = kAuxL1;
                d.ring_base = kKvRingL1;
                d.ring_stride = 4096u;
                d.out_l1 = kMyScoresL1;
                d.out_stride = 256u;
                const uint32_t seq = dec_launch_dsa_op(NC_WCMD_DSA_IDX_V2);

                while (landed < my_nblks) {
                    while (issued < my_nblks && (issued - landed) < 4u && (issued - d.w_free) < 4u) {
                        const uint32_t blk = chip_b0 + my_b0 + issued;
                        const uint32_t slot = issued & 3u;
                        const uint32_t saddr = kKvRingL1 + slot * 4096u;
                        if (blk < my_comm_b) {
                            d.slot_flags[slot] = 0u; // BFP8
                            const uint32_t page_id = pt_row[blk >> 4];
                            const uint32_t bip = blk & 15u;
                            const uint32_t addr = ld.state_primary_addr + page_id * ld.state_primary_stride +
                                                  (bip >> 3) * NC_DSA_BLK_BYTES + 8704u;
                            noc0_read_chunked(c.dram_noc0[bip & 7u], addr, saddr, 2176u, slot, vc, rd_issued);
                            rd_tgt[slot] = rd_issued;
                            ++issued;
                        } else {
                            while (landed < issued) {
                                const uint32_t ls = landed & 3u;
                                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[ls]) >= 0 && noc_id_idle(kNoc0, ls)) {
                                    ++landed;
                                    d.w_ready = landed;
                                    FENCE();
                                }
                            }
                            noc0_read_sync(c.dram_noc0[0], tail_dram_for_blk(blk) + 16384u, kTailTmpL1, 4096u);
                            rd_issued = PHYS_RD32(kNoc0RdResp);
                            nc_dsa_util::repack_bf16_16row_to_faces((const uint16_t *)kTailTmpL1, 128u,
                                                                    (uint16_t *)saddr);
                            d.slot_flags[slot] = 1u; // BF16
                            FENCE();
                            ++issued;
                            ++landed;
                            d.w_ready = landed;
                            FENCE();
                        }
                    }
                    while (landed < issued) {
                        const uint32_t ls = landed & 3u;
                        if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[ls]) < 0 || !noc_id_idle(kNoc0, ls)) {
                            break;
                        }
                        ++landed;
                        d.w_ready = landed;
                        FENCE();
                    }
                }
                dec_wait_dsa_op(seq);
                FENCE();
            }
            nc_prof_add(rank, 20u, wall_clock() - t_d1);
            const uint32_t t_d1b = wall_clock();

            // 6b: Worker-Push 4-Way/8-Way SWAR 1-Pass Symmetric Log-Linear 256-Bin Exact /
            //     1-Pass 256-Sub-Bin Refinement / 4-Pass Byte-Radix Top-2048!
            //     rad[m].exact bits:
            //       bit 0 (0x001): per-token needs exact gather
            //       bit 1 (0x002): per-token already resolved (singleton +0.0f / sub_wd==0 / full bin)
            //       bit 2 (0x004): per-token overflow (triggers 1-pass 256-sub-bin refinement)
            //       bit 8 (0x100, on rad[0]): global fast_ok
            //       bit 9 (0x200, on rad[0]): global any_need_gather
            //       bit 10 (0x400, on rad[0]): run 1-pass 256-sub-bin refinement before 4-pass byte-radix
            //       bits 16..31 (on rad[0]): max_chip_bcnt (per-chip max, 3-4x smaller than 4-chip sum!)
            auto *rad = (nc_dsa_util::NcDsaRadTok *)(NC_DEC_SCALAR_ADDR + 0x400u); // 32 * 16 B = 512 B

            const uint32_t q_per_col = (col_nc > 0u) ? ((my_ru + col_nc - 1u) / col_nc) : 1u;
            const uint32_t n_col_jobs = my_ru * n_bc;
            const uint32_t bins_per_bc = 256u / n_bc;
            const uint32_t bc_bytes = bins_per_bc * 2u; // 64..512 B (multiple of 64B!)
            const bool swar_u16 = (max_qsz < 4096u); // global across all active users: <= 65,520 elems -> zero carry!
            const uint32_t hist_row_b = swar_u16 ? 512u : 1024u;
            const uint32_t ag_stride = (m_out * hist_row_b + 255u) & ~255u;

            // Deterministic per-user indexer geometry for lock-free Core 0 polling across all sparse users.
            auto user_idx_params = [&](uint32_t au, uint32_t &n_wrk_a, uint32_t &n_hist_col_a, uint32_t &col_nc_a) {
                const uint32_t unc_a = u_c1[au] - u_c0[au];
                const uint32_t ru_a = u_ntok[au];
                const uint32_t qsz_a = u_qsz[au];
                const uint32_t nbu_a = u_nblks[au];
                const uint32_t cb0_a = (c.chip_rank * qsz_a < nbu_a) ? (c.chip_rank * qsz_a) : nbu_a;
                const uint32_t cb1_a = (cb0_a + qsz_a < nbu_a) ? (cb0_a + qsz_a) : nbu_a;
                uint32_t nbc_a = 1u;
                dsa_calc_idx_geom(n_act_u, unc_a, ru_a, cb1_a - cb0_a, n_wrk_a, nbc_a, n_hist_col_a, col_nc_a);
            };

            uint32_t max_u_nwrk = 0u;
            uint32_t exp_lead_hist_cols = 0u;
            uint32_t exp_lead_col_nc = 0u;
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                if (!u_sparse[au]) {
                    continue;
                }
                uint32_t nw_a = 0u, nhc_a = 0u, cnc_a = 0u;
                user_idx_params(au, nw_a, nhc_a, cnc_a);
                if (nw_a > max_u_nwrk) {
                    max_u_nwrk = nw_a;
                }
                if (nw_a > 0u && nhc_a > 0u) {
                    exp_lead_hist_cols += nhc_a - ((u_c0[au] == 0u) ? 1u : 0u);
                }
                if (cnc_a > 0u) {
                    exp_lead_col_nc += cnc_a - ((u_c0[au] == 0u) ? 1u : 0u);
                }
            }
            const bool dsa_lf = (nc <= 120u && max_u_nwrk <= 96u);
            const bool use_hist_tree =
                (dsa_lf && n_act_u == 1u && my_ru == 1u && n_wrk > 16u && n_hist_col_my <= 16u && swar_u16);

            // Per-chip candidate slot cap (fits kLocHistL1 [8 KiB / my_ru], kCandStageL1 [92 KiB], and Y_L1 [192 KiB]):
            const uint32_t kStageSlotB = kDecModeB1 ? 2048u : ((m_out <= 16u) ? 2048u : 1536u);
            const uint32_t max_chip_cand_cap = (kStageSlotB >> 2) - 4u; // 508 (m_out<=16) / 380 (m_out<=32)
            constexpr uint32_t kMaxTotalCandCap = 2048u;
            uint32_t recv_slot_b =
                (n_wrk > 0u) ? ((57344u / (q_per_col * n_wrk)) & ~63u) : kStageSlotB;
            if (recv_slot_b > kStageSlotB) {
                recv_slot_b = kStageSlotB;
            }
            if (recv_slot_b < 64u) {
                recv_slot_b = 64u;
            }
            const uint32_t recv_cap = (recv_slot_b >> 2) - 4u;

            // Worker-Push 4-in-flight staggered NOC1 histogram collection -> collector local SWAR sum (ZERO NOC0 pulls!).
            // For B=1 (n_act_u==1, n_wrk>16, swar_u16): 2-stage 16-hub hierarchical tree cuts NOC1 traffic 15x!
            // Single-word posted noc1_atomic_inc counters eliminate ALL 4B flag writes & multi-word poll loops!
            const auto push_and_collect_hist_to_lead = [&]() {
                const uint32_t vc = rank & 3u;
                constexpr uint32_t kHistRecv2L1 = kHistRecvL1 + 0x3000u; // disjoint from Stage-1 [0x0..0x2800)
                if (use_hist_tree) {
                    if (my_nblks > 0u && u_sparse[my_au]) {
                        if (my_lr >= 16u) {
                            const uint32_t h = my_lr & 15u;
                            const uint32_t sl = (my_lr >> 4) - 1u;
                            const uint32_t dst_coord = c.all_coords[u_c0[my_au] + h];
                            noc1_write_sync(dst_coord, kHistRecvL1 + sl * (my_ru * 512u), kLocHistL1, my_ru * 512u,
                                            vc);
                            noc1_atomic_inc(dst_coord, kDsaHubArr);
                        } else {
                            const uint32_t g_extra = (n_wrk - 1u - my_lr) >> 4;
                            if (g_extra > 0u) {
                                while (*(const volatile uint32_t *)kDsaHubArr < g_extra) {
                                    FENCE();
                                }
                                *(volatile uint32_t *)kDsaHubArr = 0u;
                                FENCE();
                                auto *lh32 = (uint32_t *)kLocHistL1;
                                const uint32_t n_w32 = my_ru * 128u;
                                for (uint32_t sl = 0u; sl < g_extra; ++sl) {
                                    const auto *sr32 = (const uint32_t *)(kHistRecvL1 + sl * (my_ru * 512u));
                                    for (uint32_t i = 0u; i < n_w32; i += 4u) {
                                        lh32[i + 0u] += sr32[i + 0u];
                                        lh32[i + 1u] += sr32[i + 1u];
                                        lh32[i + 2u] += sr32[i + 2u];
                                        lh32[i + 3u] += sr32[i + 3u];
                                    }
                                }
                                FENCE();
                            }
                            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                            uint32_t id_seq = 0u;
                            for (uint32_t step = 0u; step < n_hist_col_my; ++step) {
                                const uint32_t c_lr = (step + my_lr) % n_hist_col_my;
                                if (c_lr == my_lr) {
                                    continue;
                                }
                                const uint32_t dst_coord = c.all_coords[u_c0[my_au] + c_lr];
                                for (uint32_t job = c_lr; job < n_col_jobs; job += my_unc) {
                                    const uint32_t q = job / n_bc;
                                    const uint32_t bc = job - q * n_bc;
                                    const uint32_t j_idx = job / my_unc;
                                    const uint32_t src_off = kLocHistL1 + q * 512u + bc * bc_bytes;
                                    const uint32_t dst_off = kHistRecv2L1 + (j_idx * 16u + my_lr) * bc_bytes;
                                    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {}
                                    noc1_write_async(dst_coord, dst_off, src_off, bc_bytes, id_seq & 3u, vc);
                                    ++wr_issued;
                                    ++id_seq;
                                }
                            }
                            dec_wait_noc1(wr_issued, 0x0Fu);
                            for (uint32_t step = 0u; step < n_hist_col_my; ++step) {
                                const uint32_t c_lr = (step + my_lr) % n_hist_col_my;
                                if (c_lr != my_lr) {
                                    noc1_atomic_inc(c.all_coords[u_c0[my_au] + c_lr], kDsaWrkArr);
                                }
                            }
                        }
                    }
                } else if (my_nblks > 0u && u_sparse[my_au]) {
                    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                    uint32_t id_seq = 0u;
                    for (uint32_t step = 0u; step < n_hist_col_my; ++step) {
                        const uint32_t c_lr = (step + my_lr) % n_hist_col_my;
                        if (c_lr == my_lr) {
                            continue;
                        }
                        const uint32_t dst_coord = c.all_coords[u_c0[my_au] + c_lr];
                        for (uint32_t job = c_lr; job < n_col_jobs; job += my_unc) {
                            const uint32_t q = job / n_bc;
                            const uint32_t bc = job - q * n_bc;
                            const uint32_t j_idx = job / my_unc;
                            const uint32_t src_off = kLocHistL1 + q * 512u + bc * bc_bytes;
                            const uint32_t dst_off = kHistRecvL1 + (j_idx * n_wrk + my_lr) * bc_bytes;
                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {}
                            noc1_write_async(dst_coord, dst_off, src_off, bc_bytes, id_seq & 3u, vc);
                            ++wr_issued;
                            ++id_seq;
                        }
                    }
                    dec_wait_noc1(wr_issued, 0x0Fu);
                    if (dsa_lf) {
                        for (uint32_t step = 0u; step < n_hist_col_my; ++step) {
                            const uint32_t c_lr = (step + my_lr) % n_hist_col_my;
                            if (c_lr != my_lr) {
                                noc1_atomic_inc(c.all_coords[u_c0[my_au] + c_lr], kDsaWrkArr);
                            }
                        }
                    }
                }
                if (!dsa_lf) {
                    sync_chip();
                }

                if (my_lr < n_hist_col_my && u_sparse[my_au] && n_wrk > 0u) {
                    const uint32_t eff_n_wrk = use_hist_tree ? 16u : n_wrk;
                    const uint32_t recv_root = use_hist_tree ? kHistRecv2L1 : kHistRecvL1;
                    if (dsa_lf) {
                        const uint32_t exp_w = eff_n_wrk - ((my_lr < eff_n_wrk) ? 1u : 0u);
                        while (*(const volatile uint32_t *)kDsaWrkArr < exp_w) {
                            FENCE();
                        }
                        *(volatile uint32_t *)kDsaWrkArr = 0u;
                        FENCE();
                    }
                    auto *uh = (uint32_t *)kHistOutL1;
                    auto *acc16 = (uint32_t *)kHistAcc16L1;
                    const uint32_t n_u32 = bins_per_bc >> 1;
                    uint32_t col_wr = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t job = my_lr; job < n_col_jobs; job += my_unc) {
                        const uint32_t q = job / n_bc;
                        const uint32_t bc = job - q * n_bc;
                        const uint32_t j_idx = job / my_unc;
                        const uint32_t self_src = kLocHistL1 + q * 512u + bc * bc_bytes;
                        const uint32_t recv_base = recv_root + j_idx * eff_n_wrk * bc_bytes;
                        const uint32_t m = u_toks[my_au][q];
                        if (swar_u16) {
                            if (job != my_lr && rank != 0u) {
                                gdp_noc1_drain(col_wr);
                            }
                            dsa_swar_hist_sum_o2(acc16, recv_base, self_src, eff_n_wrk, my_lr, bc_bytes, n_u32);
                            FENCE();
                            const uint32_t dst_y =
                                NC_DEC_Y_L1_ADDR + c.chip_rank * ag_stride + m * 512u + bc * bc_bytes;
                            if (rank == 0u) {
                                gdp_copy_u32(dst_y, (uint32_t)(uintptr_t)acc16, n_u32);
                            } else {
                                gdp_noc1_write_fast(c.lead_noc1_coord, dst_y, (uint32_t)(uintptr_t)acc16, bc_bytes, vc,
                                                    col_wr);
                            }
                        } else {
                            if (job != my_lr && rank != 0u) {
                                gdp_noc1_drain(col_wr);
                            }
                            for (uint32_t i = 0u; i < bins_per_bc; ++i) {
                                uh[i] = 0u;
                            }
                            for (uint32_t w = 0u; w < eff_n_wrk; ++w) {
                                const auto *tmp16 =
                                    (const uint16_t *)((w == my_lr) ? self_src : (recv_base + w * bc_bytes));
                                for (uint32_t i = 0u; i < bins_per_bc; ++i) {
                                    uh[i] += uint32_t(tmp16[i]);
                                }
                            }
                            FENCE();
                            const uint32_t dst_y =
                                NC_DEC_Y_L1_ADDR + c.chip_rank * ag_stride + m * 1024u + bc * bins_per_bc * 4u;
                            if (rank == 0u) {
                                gdp_copy_u32(dst_y, (uint32_t)(uintptr_t)uh, bins_per_bc);
                            } else {
                                gdp_noc1_write_fast(c.lead_noc1_coord, dst_y, (uint32_t)(uintptr_t)uh, bins_per_bc * 4u,
                                                    vc, col_wr);
                            }
                        }
                    }
                    if (rank != 0u) {
                        gdp_noc1_drain(col_wr);
                        if (dsa_lf) {
                            noc1_atomic_inc(c.lead_noc1_coord, kDsaLeadHistArr);
                        }
                    }
                }
                if (dsa_lf) {
                    if (rank == 0u) {
                        while (*(const volatile uint32_t *)kDsaLeadHistArr < exp_lead_hist_cols) {
                            FENCE();
                        }
                        *(volatile uint32_t *)kDsaLeadHistArr = 0u;
                        FENCE();
                    }
                } else {
                    sync_chip();
                }
            };

            const auto read_hist_bin = [&](uint32_t cr, uint32_t m, uint32_t b) -> uint32_t {
                const uint32_t base = NC_DEC_Y_L1_ADDR + cr * ag_stride + m * hist_row_b;
                return swar_u16 ? uint32_t(((const uint16_t *)base)[b]) : ((const uint32_t *)base)[b];
            };

            const auto scan_hist_bin_ex = [&](uint32_t m, uint32_t rem_k, uint32_t &chosen_out, uint32_t &cnt_out,
                                              uint32_t &new_rem_out, uint32_t &chip_max_out, uint32_t &my_chip_out) {
                if (c.num_chips == 4u && swar_u16) {
                    const auto *h0 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + 0u * ag_stride + m * 512u);
                    const auto *h1 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + 1u * ag_stride + m * 512u);
                    const auto *h2 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + 2u * ag_stride + m * 512u);
                    const auto *h3 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + 3u * ag_stride + m * 512u);
                    dsa_scan_hist_4chip_swar_o2(h0, h1, h2, h3, rem_k, c.chip_rank, chosen_out, cnt_out, new_rem_out,
                                                chip_max_out, my_chip_out);
                    return;
                }
                uint32_t acc = 0u;
                uint32_t chosen = 0u;
                uint32_t chosen_cnt = 0u;
                uint32_t new_rem = rem_k;
                uint32_t cmax = 0u;
                uint32_t my_c = 0u;
                if (c.num_chips == 4u) {
                    const auto *h0 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + 0u * ag_stride + m * 1024u);
                    const auto *h1 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + 1u * ag_stride + m * 1024u);
                    const auto *h2 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + 2u * ag_stride + m * 1024u);
                    const auto *h3 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + 3u * ag_stride + m * 1024u);
                    for (int32_t b = 255; b >= 0; --b) {
                        const uint32_t v0 = h0[b];
                        const uint32_t v1 = h1[b];
                        const uint32_t v2 = h2[b];
                        const uint32_t v3 = h3[b];
                        const uint32_t cnt = v0 + v1 + v2 + v3;
                        if (acc + cnt >= rem_k) {
                            chosen = uint32_t(b);
                            chosen_cnt = cnt;
                            new_rem = rem_k - acc;
                            const uint32_t m01 = (v0 > v1) ? v0 : v1;
                            const uint32_t m23 = (v2 > v3) ? v2 : v3;
                            cmax = (m01 > m23) ? m01 : m23;
                            my_c = (c.chip_rank == 0u) ? v0
                                                       : ((c.chip_rank == 1u) ? v1 : ((c.chip_rank == 2u) ? v2 : v3));
                            break;
                        }
                        acc += cnt;
                    }
                } else {
                    for (int32_t b = 255; b >= 0; --b) {
                        uint32_t cnt = 0u;
                        uint32_t cm = 0u;
                        uint32_t mc = 0u;
                        for (uint32_t cr = 0u; cr < c.num_chips; ++cr) {
                            const uint32_t v = read_hist_bin(cr, m, uint32_t(b));
                            cnt += v;
                            if (v > cm) {
                                cm = v;
                            }
                            if (cr == c.chip_rank) {
                                mc = v;
                            }
                        }
                        if (acc + cnt >= rem_k) {
                            chosen = uint32_t(b);
                            chosen_cnt = cnt;
                            new_rem = rem_k - acc;
                            cmax = cm;
                            my_c = mc;
                            break;
                        }
                        acc += cnt;
                    }
                }
                chosen_out = chosen;
                cnt_out = chosen_cnt;
                new_rem_out = new_rem;
                chip_max_out = cmax;
                my_chip_out = my_c;
            };

            // Shared 5-RISC helper for NC_WCMD_DSA_HIST (Pass-0 hist & cand gather) and NC_WCMD_DSA_MASK (Step 6c gt/eq)
            const auto run_5r_dsa_cmd = [&](uint32_t wcmd, const nc_dsa_util::NcDsa5RDesc &desc, bool parallel,
                                            bool do_hist_merge = false) __attribute__((noinline, optimize("Os"))) {
                if (!parallel) {
                    if (wcmd == NC_WCMD_DSA_HIST) {
                        nc_dsa_util::dsa_5r_hist_desc(desc, 5u);
                    } else {
                        nc_dsa_util::dsa_5r_mask_desc(desc, 5u);
                    }
                    FENCE();
                    return;
                }
                auto *dst = (volatile uint32_t *)NC_DEC_DSA5R_DESC_ADDR;
                const auto *src = (const uint32_t *)&desc;
                for (uint32_t i = 0u; i < sizeof(nc_dsa_util::NcDsa5RDesc) / 4u; ++i) {
                    dst[i] = src[i];
                }
                FENCE();
                volatile NcDecMailbox &mbm = mb();
                const uint32_t seq = ++g_worker_seq;
                mbm.cmd = wcmd;
                FENCE();
                mbm.go = seq;
                FENCE();
                if (wcmd == NC_WCMD_DSA_HIST) {
                    nc_dsa_util::dsa_5r_hist_desc(desc, 0u);
                } else {
                    nc_dsa_util::dsa_5r_mask_desc(desc, 0u);
                }
                for (uint32_t r = 1u; r <= 4u; ++r) {
                    while (mbm.done[r] != seq) {
                        FENCE();
                    }
                }
                FENCE();
                if (do_hist_merge) {
                    nc_dsa_util::dsa_5r_hist_merge((uint8_t *)desc.out_l1, (const uint8_t *)desc.aux_l1, desc.ru);
                    FENCE();
                }
            };

            // Worker-push exact candidate gather + Core 0 AG + resolve:
            //   range_mode 0: Pass-0 bin256_ord_range(rad[m].pref)
            //   range_mode 1: 1-Pass 256-sub-bin refinement [rad[m].pref, rad[m].pref + rad[m].bcnt]
            //   range_mode 2: 4-Pass byte-radix pass-1 [rad[m].pref, rad[m].pref + 0xFFFF]
            const auto run_exact_gather_sync = [&](uint32_t range_mode, uint32_t max_chip_bcnt)
                                                   __attribute__((noinline, optimize("Os"))) {
                const bool use_bin256 = (range_mode == 0u);
                const uint32_t dyn_slot_b = ((16u + max_chip_bcnt * 4u) + 15u) & ~15u;
                const uint32_t vc = rank & 3u;
                if (my_nblks > 0u) {
                    uint8_t q_do[4]{};
                    uint32_t q_do_mask = 0u;
                    uint32_t q_do_cnt = 0u;
                    nc_dsa_util::NcDsa5RDesc dd{};
                    dd.scores_l1 = kMyScoresL1;
                    dd.out_l1 = kLocHistL1;
                    dd.out_stride = kStageSlotB;
                    dd.b0 = chip_b0 + my_b0;
                    dd.nblks = my_nblks;
                    dd.ru = my_ru;
                    for (uint32_t q = 0u; q < my_ru; ++q) {
                        auto *cslot = (uint32_t *)(kLocHistL1 + q * kStageSlotB);
                        cslot[0] = 0u;
                        const uint32_t m = u_toks[my_au][q];
                        dd.nav[q] = eff_pos[m] + 1u;
                        if (dd.nav[q] > NC_DSA_TOPK && (rad[m].exact & 1u) != 0u) {
                            q_do[q] = 1u;
                            q_do_mask |= (1u << q);
                            ++q_do_cnt;
                            if (range_mode == 0u) {
                                nc_dsa_util::bin256_ord_range(rad[m].pref, dd.lo[q], dd.wd[q]);
                            } else if (range_mode == 1u) {
                                dd.lo[q] = rad[m].pref;
                                dd.wd[q] = rad[m].bcnt;
                            } else {
                                dd.lo[q] = rad[m].pref;
                                dd.wd[q] = 0x0000FFFFu;
                            }
                        }
                    }
                    if (q_do_cnt > 0u) {
                        dd.mode = 1u | (q_do_mask << 8);
                        run_5r_dsa_cmd(NC_WCMD_DSA_HIST, dd, (q_do_cnt >= 2u && my_nblks >= 4u), false);
                    }
                    FENCE();
                    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                    uint32_t id_seq = 0u;
                    uint32_t active_c_mask = 0u;
                    for (uint32_t c_lr = 0u; c_lr < col_nc; ++c_lr) {
                        if (c_lr == my_lr) {
                            continue;
                        }
                        const uint32_t dst_coord = c.all_coords[u_c0[my_au] + c_lr];
                        for (uint32_t q = c_lr; q < my_ru; q += col_nc) {
                            if (q_do[q] == 0u) {
                                continue;
                            }
                            active_c_mask |= (1u << c_lr);
                            const uint32_t q_idx = q / col_nc;
                            const uint32_t src_addr = kLocHistL1 + q * kStageSlotB;
                            const uint32_t cc = *(const uint32_t *)src_addr;
                            uint32_t push_b = ((cc + 4u) * 4u + 15u) & ~15u;
                            if (push_b > recv_slot_b) {
                                push_b = recv_slot_b;
                            }
                            const uint32_t dst_addr = kCandRecvL1 + (q_idx * n_wrk + my_lr) * recv_slot_b;
                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {}
                            noc1_write_async(dst_coord, dst_addr, src_addr, push_b, id_seq & 3u, vc);
                            ++wr_issued;
                            ++id_seq;
                        }
                    }
                    dec_wait_noc1(wr_issued, 0x0Fu);
                    if (dsa_lf && active_c_mask != 0u) {
                        for (uint32_t c_lr = 0u; c_lr < col_nc; ++c_lr) {
                            if (((active_c_mask >> c_lr) & 1u) != 0u) {
                                noc1_atomic_inc(c.all_coords[u_c0[my_au] + c_lr], kDsaWrkArr);
                            }
                        }
                    }
                }
                if (!dsa_lf) {
                    sync_chip();
                }

                const uint32_t cand_stride = (m_out * dyn_slot_b + 255u) & ~255u;
                if (my_lr < col_nc && u_sparse[my_au] && n_wrk > 0u) {
                    bool col_has_q = false;
                    for (uint32_t q = my_lr; q < my_ru; q += col_nc) {
                        const uint32_t m = u_toks[my_au][q];
                        if (eff_pos[m] + 1u > NC_DSA_TOPK && (rad[m].exact & 1u) != 0u) {
                            col_has_q = true;
                        }
                    }
                    if (col_has_q) {
                        if (dsa_lf) {
                            const uint32_t exp_w = n_wrk - ((my_lr < n_wrk) ? 1u : 0u);
                            while (*(const volatile uint32_t *)kDsaWrkArr < exp_w) {
                                FENCE();
                            }
                            *(volatile uint32_t *)kDsaWrkArr = 0u;
                            FENCE();
                        }
                        auto *uc = (uint32_t *)kTailTmpL1;
                        for (uint32_t q = my_lr; q < my_ru; q += col_nc) {
                            const uint32_t m = u_toks[my_au][q];
                            if (eff_pos[m] + 1u <= NC_DSA_TOPK || (rad[m].exact & 1u) == 0u) {
                                continue;
                            }
                            const uint32_t q_idx = q / col_nc;
                            const uint32_t recv_base = kCandRecvL1 + q_idx * n_wrk * recv_slot_b;
                            uint32_t tot_c = 0u;
                            for (uint32_t w = 0u; w < n_wrk; ++w) {
                                const uint32_t *cs = (const uint32_t *)((w == my_lr) ? (kLocHistL1 + q * kStageSlotB)
                                                                                     : (recv_base + w * recv_slot_b));
                                const uint32_t nc_w = cs[0];
                                if (w != my_lr && nc_w > recv_cap) {
                                    const uint32_t n_in = recv_cap;
                                    for (uint32_t i = 0u; i < n_in; ++i) {
                                        uc[4u + tot_c + i] = cs[4u + i];
                                    }
                                    const uint32_t ovf_b = ((nc_w - n_in) * 4u + 15u) & ~15u;
                                    auto *ovf_buf = (uint32_t *)(kTailTmpL1 + 0x2000u);
                                    noc0_read_sync(c.all_coords[u_c0[my_au] + w],
                                                   kLocHistL1 + q * kStageSlotB + recv_slot_b,
                                                   (uint32_t)(uintptr_t)ovf_buf, ovf_b);
                                    for (uint32_t i = 0u; i < nc_w - n_in; ++i) {
                                        uc[4u + tot_c + n_in + i] = ovf_buf[i];
                                    }
                                } else {
                                    for (uint32_t i = 0u; i < nc_w; ++i) {
                                        uc[4u + tot_c + i] = cs[4u + i];
                                    }
                                }
                                tot_c += nc_w;
                            }
                            uc[0] = tot_c;
                            FENCE();
                            const uint32_t dst_y = NC_DEC_Y_L1_ADDR + c.chip_rank * cand_stride + m * dyn_slot_b;
                            if (rank == 0u) {
                                auto *d32 = (uint32_t *)dst_y;
                                const uint32_t nw = tot_c + 4u;
                                for (uint32_t i = 0u; i < nw; ++i) {
                                    d32[i] = uc[i];
                                }
                            } else {
                                uint32_t wr_b = ((tot_c + 4u) * 4u + 15u) & ~15u;
                                if (wr_b > dyn_slot_b) {
                                    wr_b = dyn_slot_b;
                                }
                                noc1_write_sync(c.lead_noc1_coord, dst_y, (uint32_t)(uintptr_t)uc, wr_b, vc);
                            }
                        }
                        if (dsa_lf && rank != 0u) {
                            noc1_atomic_inc(c.lead_noc1_coord, kDsaLeadColArr);
                        }
                    }
                }
                if (dsa_lf) {
                    if (rank == 0u) {
                        uint32_t exp_act_cols = 0u;
                        for (uint32_t au = 0u; au < n_act_u; ++au) {
                            if (!u_sparse[au]) {
                                continue;
                            }
                            uint32_t nw_a = 0u, nhc_a = 0u, cnc_a = 0u;
                            user_idx_params(au, nw_a, nhc_a, cnc_a);
                            if (nw_a == 0u) {
                                continue;
                            }
                            const uint32_t ru_a = u_ntok[au];
                            for (uint32_t lr = 0u; lr < cnc_a; ++lr) {
                                bool has_q = false;
                                for (uint32_t q = lr; q < ru_a; q += cnc_a) {
                                    const uint32_t m = u_toks[au][q];
                                    if (eff_pos[m] + 1u > NC_DSA_TOPK && (rad[m].exact & 1u) != 0u) {
                                        has_q = true;
                                    }
                                }
                                if (has_q && (u_c0[au] + lr) != 0u) {
                                    ++exp_act_cols;
                                }
                            }
                        }
                        while (*(const volatile uint32_t *)kDsaLeadColArr < exp_act_cols) {
                            FENCE();
                        }
                        *(volatile uint32_t *)kDsaLeadColArr = 0u;
                        FENCE();
                    }
                } else {
                    sync_chip();
                }

                if (rank == 0u) {
                    erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, cand_stride, cand_stride);
                    uint32_t active_mask = 0u;
                    uint32_t active_cnt = 0u;
                    for (uint32_t m = 0u; m < m_out; ++m) {
                        if (eff_pos[m] + 1u > NC_DSA_TOPK && (rad[m].exact & 1u) != 0u) {
                            active_mask |= (1u << m);
                            ++active_cnt;
                        }
                    }
                    if (active_cnt > 1u) {
                        auto *qd = (nc_dsa_util::NcQselectDesc *)NC_DEC_QSEL_DESC_ADDR;
                        qd->m_out = m_out;
                        qd->active_mask = active_mask;
                        qd->y_base_l1 = NC_DEC_Y_L1_ADDR;
                        qd->cand_stride = cand_stride;
                        qd->dyn_slot_b = dyn_slot_b;
                        qd->num_chips = c.num_chips;
                        qd->chip_rank = c.chip_rank;
                        qd->rad_l1 = NC_DEC_SCALAR_ADDR + 0x400u;
                        qd->scratch_l1 = kMaskAllL1;
                        qd->scratch_stride_u32 = 2048u;
                        qd->use_bin256 = use_bin256 ? 1u : 0u;
                        FENCE();
                        volatile NcDecMailbox &mbm = mb();
                        const uint32_t seq = ++g_worker_seq;
                        mbm.cmd = NC_WCMD_QSELECT;
                        FENCE();
                        mbm.go = seq;
                        FENCE();
                        nc_dsa_util::resolve_exact_cand_slice_o2((const uint8_t *)NC_DEC_Y_L1_ADDR, cand_stride, dyn_slot_b,
                                                                 c.num_chips, c.chip_rank, active_mask,
                                                                 (uint32_t *)kMaskAllL1 + 4u * 2048u, rad, 4u, 5u,
                                                                 use_bin256);
                        for (uint32_t r = 1u; r <= 4u; ++r) {
                            while (mbm.done[r] != seq) {
                                FENCE();
                            }
                        }
                    } else if (active_cnt == 1u) {
                        nc_dsa_util::resolve_exact_cand_slice_o2((const uint8_t *)NC_DEC_Y_L1_ADDR, cand_stride, dyn_slot_b,
                                                                 c.num_chips, c.chip_rank, active_mask,
                                                                 (uint32_t *)kTailTmpL1, rad, 0u, 1u, use_bin256);
                    }
                    FENCE();
                    noc0_mcast_all(NC_DEC_SCALAR_ADDR + 0x400u, NC_DEC_SCALAR_ADDR + 0x400u, m_out * 16u, false);
                }
                mcast_release();
            };

            // Pass 0: 5-RISC Parallel 1-Pass Symmetric Log-Linear 256-Bin Histogram (float -> ord in-place ONCE!)
            const uint32_t t_p0 = wall_clock();
            if (my_nblks > 0u) {
                nc_dsa_util::NcDsa5RDesc dd{};
                dd.scores_l1 = kMyScoresL1;
                dd.out_l1 = kLocHistL1;
                dd.aux_l1 = kKvRingL1; // 76 KiB 100% free between Step 6a and Step 6d!
                dd.out_stride = 512u;
                dd.b0 = chip_b0 + my_b0;
                dd.nblks = my_nblks;
                dd.ru = my_ru;
                dd.mode = 0u;
                for (uint32_t q = 0u; q < my_ru; ++q) {
                    dd.nav[q] = eff_pos[u_toks[my_au][q]] + 1u;
                }
                const bool par_p0 = (my_nblks >= 6u || (my_ru >= 3u && my_nblks >= 4u));
                run_5r_dsa_cmd(NC_WCMD_DSA_HIST, dd, par_p0, my_ru <= 2u);
            }
            push_and_collect_hist_to_lead();

            bool fused_qsel_pending = false;
            uint32_t fused_cand_stride = 0u;
            uint32_t fused_dyn_slot_b = 0u;

            if (n_act_u == 1u && m_out <= 4u) {
                // Single-user ultra-fast path (ALL B=1 R=1..4 Target & MTP!):
                // Core 0 runs ERISC AG (ZERO 8 KiB hist4 mcast!) -> scans <=4 tokens -> 16..64B rad[] mcast!
                // Exact gather uses Core-0 5-RISC QSELECT (ZERO cand mcast, ZERO 64/96-core QSELECT!).
                if (rank == 0u) {
                    erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, ag_stride, ag_stride);
                    bool fast_ok = true;
                    bool any_need_gather = false;
                    uint32_t max_chip_bcnt = 0u;
                    for (uint32_t m = 0u; m < m_out; ++m) {
                        if (eff_pos[m] + 1u <= NC_DSA_TOPK) {
                            rad[m] = {0u, NC_DSA_TOPK, 0u, 0u};
                            continue;
                        }
                        uint32_t chosen = 0u, chosen_cnt = 0u, new_rem = NC_DSA_TOPK, chip_max = 0u, my_chip = 0u;
                        scan_hist_bin_ex(m, NC_DSA_TOPK, chosen, chosen_cnt, new_rem, chip_max, my_chip);
                        if (chosen == nc_dsa_util::kBinPosZero) {
                            uint32_t prev_ties = 0u;
                            for (uint32_t cr = 0u; cr < c.chip_rank; ++cr) {
                                prev_ties += read_hist_bin(cr, m, nc_dsa_util::kBinPosZero);
                            }
                            const uint32_t quota = (new_rem > prev_ties) ? (new_rem - prev_ties) : 0u;
                            rad[m] = {0x80000000u, (quota < my_chip) ? quota : my_chip, 0u, 2u};
                        } else if (new_rem == chosen_cnt) {
                            uint32_t lo = 0u, wd = 0u;
                            nc_dsa_util::bin256_ord_range(chosen, lo, wd);
                            rad[m] = {lo, my_chip, 0u, 2u};
                        } else if (chosen_cnt <= kMaxTotalCandCap && chip_max <= max_chip_cand_cap) {
                            rad[m] = {chosen, new_rem, chip_max, 1u};
                            any_need_gather = true;
                            if (chip_max > max_chip_bcnt) {
                                max_chip_bcnt = chip_max;
                            }
                        } else {
                            rad[m] = {chosen, new_rem, chip_max, 4u};
                            fast_ok = false;
                        }
                    }
                    if (fast_ok) {
                        rad[0].exact |= 0x100u | (any_need_gather ? 0x200u : 0u) | (max_chip_bcnt << 16);
                    } else {
                        rad[0].exact = (rad[0].exact & 7u) | 0x400u;
                    }
                    FENCE();
                    noc0_mcast_all(NC_DEC_SCALAR_ADDR + 0x400u, NC_DEC_SCALAR_ADDR + 0x400u, m_out * 16u, false);
                }
                mcast_release();
                nc_prof_add(rank, 27u, wall_clock() - t_p0);

                if ((rad[0].exact & 0x100u) != 0u) {
                    const uint32_t t_ex = wall_clock();
                    nc_prof_add(rank, 29u, 1350u);
                    if ((rad[0].exact & 0x200u) != 0u) {
                        run_exact_gather_sync(0u, rad[0].exact >> 16);
                    }
                    nc_prof_add(rank, 28u, wall_clock() - t_ex);
                }
            } else {
                // Multi-user parallel path (B=2..8): own-chip-overlapped AG + dual-NoC pipelined rect mcast of hist4!
                lead_ag_and_rect_mcast_chips(NC_DEC_Y_L1_ADDR + c.chip_rank * ag_stride, NC_DEC_Y_L1_ADDR,
                                             NC_DEC_Y_L1_ADDR, ag_stride, NC_DEC_Y_L1_ADDR + c.chip_rank * ag_stride);
                nc_prof_add(rank, 27u, wall_clock() - t_p0);

                const uint32_t t_ex = wall_clock();
                const uint32_t vc = rank & 3u;
                nc_dsa_util::NcDsaRadTok my_rad[4]{};
                uint32_t q_lo[4]{};
                uint32_t q_wd[4]{};
                uint8_t q_do[4]{};
                bool any_q_do = false;
                if (u_sparse[my_au] && (my_nblks > 0u || my_lr < col_nc || my_lr == 0u)) {
                    for (uint32_t q = 0u; q < my_ru; ++q) {
                        const uint32_t m = u_toks[my_au][q];
                        if (eff_pos[m] + 1u <= NC_DSA_TOPK) {
                            my_rad[q] = {0u, NC_DSA_TOPK, 0u, 0u};
                            continue;
                        }
                        uint32_t chosen = 0u, chosen_cnt = 0u, new_rem = NC_DSA_TOPK, chip_max = 0u, my_chip = 0u;
                        scan_hist_bin_ex(m, NC_DSA_TOPK, chosen, chosen_cnt, new_rem, chip_max, my_chip);
                        if (chosen == nc_dsa_util::kBinPosZero) {
                            uint32_t prev_ties = 0u;
                            for (uint32_t cr = 0u; cr < c.chip_rank; ++cr) {
                                prev_ties += read_hist_bin(cr, m, nc_dsa_util::kBinPosZero);
                            }
                            const uint32_t quota = (new_rem > prev_ties) ? (new_rem - prev_ties) : 0u;
                            my_rad[q] = {0x80000000u, (quota < my_chip) ? quota : my_chip, 0u, 2u};
                        } else if (new_rem == chosen_cnt) {
                            uint32_t lo = 0u, wd = 0u;
                            nc_dsa_util::bin256_ord_range(chosen, lo, wd);
                            my_rad[q] = {lo, my_chip, 0u, 2u};
                        } else if (chosen_cnt <= kMaxTotalCandCap && chip_max <= max_chip_cand_cap) {
                            my_rad[q] = {chosen, new_rem, chip_max, 1u};
                            nc_dsa_util::bin256_ord_range(chosen, q_lo[q], q_wd[q]);
                            q_do[q] = 1u;
                            any_q_do = true;
                        } else {
                            my_rad[q] = {chosen, new_rem, chip_max, 4u}; // preserve Pass-0 bin for sub-bin refinement
                        }
                    }
                } else if (my_lr == 0u) {
                    for (uint32_t q = 0u; q < my_ru; ++q) {
                        my_rad[q] = {0u, NC_DSA_TOPK, 0u, 0u};
                    }
                }

                // Flush user-lead rad meta to Core 0 BEFORE cand gather so Core 0 overlaps rad[] scan with workers!
                if (my_lr == 0u) {
                    auto *meta_tmp = (nc_dsa_util::NcDsaRadTok *)(kTailTmpL1 + 0x3800u);
                    for (uint32_t q = 0u; q < my_ru; ++q) {
                        const uint32_t m = u_toks[my_au][q];
                        auto &dst_r = (rank == 0u) ? ((nc_dsa_util::NcDsaRadTok *)kRadMetaL1)[m] : meta_tmp[q];
                        dst_r.pref = my_rad[q].pref;
                        dst_r.rem = my_rad[q].rem;
                        dst_r.bcnt = my_rad[q].bcnt;
                        dst_r.exact = my_rad[q].exact;
                    }
                    FENCE();
                    if (rank != 0u) {
                        uint32_t m_wr = PHYS_RD32(kNoc1WrAck);
                        for (uint32_t q = 0u; q < my_ru; ++q) {
                            const uint32_t m = u_toks[my_au][q];
                            noc1_write_async(c.lead_noc1_coord, kRadMetaL1 + m * 16u,
                                             (uint32_t)(uintptr_t)(meta_tmp + q), 16u, q & 3u, vc);
                            ++m_wr;
                        }
                        dec_wait_noc1(m_wr, 0x0Fu);
                        if (dsa_lf) {
                            noc1_atomic_inc(c.lead_noc1_coord, kDsaLeadMetaArr);
                        }
                    }
                }

                if (my_nblks > 0u && any_q_do) {
                    uint32_t q_do_mask = 0u;
                    uint32_t q_do_cnt = 0u;
                    for (uint32_t q = 0u; q < my_ru; ++q) {
                        if (q_do[q] != 0u) {
                            *(uint32_t *)(kLocHistL1 + q * kStageSlotB) = 0u;
                            q_do_mask |= (1u << q);
                            ++q_do_cnt;
                        }
                    }
                    if (q_do_cnt > 0u) {
                        nc_dsa_util::NcDsa5RDesc dd{};
                        dd.scores_l1 = kMyScoresL1;
                        dd.out_l1 = kLocHistL1;
                        dd.out_stride = kStageSlotB;
                        dd.b0 = chip_b0 + my_b0;
                        dd.nblks = my_nblks;
                        dd.ru = my_ru;
                        dd.mode = 1u | (q_do_mask << 8);
                        for (uint32_t q = 0u; q < my_ru; ++q) {
                            dd.nav[q] = eff_pos[u_toks[my_au][q]] + 1u;
                            dd.lo[q] = q_lo[q];
                            dd.wd[q] = q_wd[q];
                        }
                        run_5r_dsa_cmd(NC_WCMD_DSA_HIST, dd, (q_do_cnt >= 2u && my_nblks >= 4u), false);
                    }
                    FENCE();
                    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                    uint32_t id_seq = 0u;
                    uint32_t active_c_mask = 0u;
                    for (uint32_t c_lr = 0u; c_lr < col_nc; ++c_lr) {
                        if (c_lr == my_lr) {
                            continue;
                        }
                        const uint32_t dst_coord = c.all_coords[u_c0[my_au] + c_lr];
                        for (uint32_t q = c_lr; q < my_ru; q += col_nc) {
                            if (q_do[q] == 0u) {
                                continue;
                            }
                            active_c_mask |= (1u << c_lr);
                            const uint32_t q_idx = q / col_nc;
                            const uint32_t src_addr = kLocHistL1 + q * kStageSlotB;
                            const uint32_t cc = *(const uint32_t *)src_addr;
                            uint32_t push_b = ((cc + 4u) * 4u + 15u) & ~15u;
                            if (push_b > recv_slot_b) {
                                push_b = recv_slot_b;
                            }
                            const uint32_t dst_addr = kCandRecvL1 + (q_idx * n_wrk + my_lr) * recv_slot_b;
                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {}
                            noc1_write_async(dst_coord, dst_addr, src_addr, push_b, id_seq & 3u, vc);
                            ++wr_issued;
                            ++id_seq;
                        }
                    }
                    dec_wait_noc1(wr_issued, 0x0Fu);
                    if (dsa_lf && active_c_mask != 0u) {
                        for (uint32_t c_lr = 0u; c_lr < col_nc; ++c_lr) {
                            if (((active_c_mask >> c_lr) & 1u) != 0u) {
                                noc1_atomic_inc(c.all_coords[u_c0[my_au] + c_lr], kDsaWrkArr);
                            }
                        }
                    }
                } else if (dsa_lf && u_sparse[my_au] && my_nblks > 0u && my_lr != 0u) {
                    // Signal c_lr == 0 so Core 0 is 100% sure all scan_hist_bin_ex readers finished Y_L1!
                    noc1_atomic_inc(c.all_coords[u_c0[my_au]], kDsaWrkArr);
                }
                if (!dsa_lf) {
                    sync_chip();
                }

                // Collectors pack local workers' cands -> Core 0 kCandStageL1 (reading private stack my_rad[], ZERO
                // race with Core 0 writing rad[]!). Single-word posted atomics eliminate BOTH sync_chip() barriers!
                if (my_lr < col_nc && u_sparse[my_au]) {
                    bool col_has_q = false;
                    for (uint32_t q = my_lr; q < my_ru; q += col_nc) {
                        if ((my_rad[q].exact & 1u) != 0u) {
                            col_has_q = true;
                        }
                    }
                    if (col_has_q && n_wrk > 0u) {
                        if (dsa_lf) {
                            const uint32_t exp_w = n_wrk - ((my_lr < n_wrk) ? 1u : 0u);
                            while (*(const volatile uint32_t *)kDsaWrkArr < exp_w) {
                                FENCE();
                            }
                            *(volatile uint32_t *)kDsaWrkArr = 0u;
                            FENCE();
                        }
                        auto *uc = (uint32_t *)kTailTmpL1;
                        uint32_t col_wr = PHYS_RD32(kNoc1WrAck);
                        bool first_q = true;
                        for (uint32_t q = my_lr; q < my_ru; q += col_nc) {
                            if ((my_rad[q].exact & 1u) == 0u) {
                                continue;
                            }
                            if (!first_q && rank != 0u) {
                                gdp_noc1_drain(col_wr);
                            }
                            first_q = false;
                            const uint32_t m = u_toks[my_au][q];
                            const uint32_t q_idx = q / col_nc;
                            const uint32_t recv_base = kCandRecvL1 + q_idx * n_wrk * recv_slot_b;
                            uint32_t tot_c = 0u;
                            for (uint32_t w = 0u; w < n_wrk; ++w) {
                                const uint32_t *cs = (const uint32_t *)((w == my_lr) ? (kLocHistL1 + q * kStageSlotB)
                                                                                     : (recv_base + w * recv_slot_b));
                                const uint32_t nc_w = cs[0];
                                if (w != my_lr && nc_w > recv_cap) {
                                    const uint32_t n_in = recv_cap;
                                    gdp_copy_u32((uint32_t)(uintptr_t)(uc + 4u + tot_c),
                                                 (uint32_t)(uintptr_t)(cs + 4u), n_in);
                                    const uint32_t ovf_b = ((nc_w - n_in) * 4u + 15u) & ~15u;
                                    auto *ovf_buf = (uint32_t *)(kTailTmpL1 + 0x2000u);
                                    noc0_read_sync(c.all_coords[u_c0[my_au] + w],
                                                   kLocHistL1 + q * kStageSlotB + recv_slot_b,
                                                   (uint32_t)(uintptr_t)ovf_buf, ovf_b);
                                    gdp_copy_u32((uint32_t)(uintptr_t)(uc + 4u + tot_c + n_in),
                                                 (uint32_t)(uintptr_t)ovf_buf, nc_w - n_in);
                                } else {
                                    gdp_copy_u32((uint32_t)(uintptr_t)(uc + 4u + tot_c),
                                                 (uint32_t)(uintptr_t)(cs + 4u), nc_w);
                                }
                                tot_c += nc_w;
                            }
                            uc[0] = tot_c;
                            FENCE();
                            const uint32_t dst_st = kCandStageL1 + m * kStageSlotB;
                            if (rank == 0u) {
                                gdp_copy_u32(dst_st, (uint32_t)(uintptr_t)uc, tot_c + 4u);
                            } else {
                                uint32_t wr_b = ((tot_c + 4u) * 4u + 15u) & ~15u;
                                if (wr_b > kStageSlotB) {
                                    wr_b = kStageSlotB;
                                }
                                gdp_noc1_write_fast(c.lead_noc1_coord, dst_st, (uint32_t)(uintptr_t)uc, wr_b, vc,
                                                    col_wr);
                            }
                        }
                        if (rank != 0u) {
                            gdp_noc1_drain(col_wr);
                            if (dsa_lf) {
                                noc1_atomic_inc(c.lead_noc1_coord, kDsaLeadColArr);
                            }
                        }
                    } else {
                        if (dsa_lf && !any_q_do && my_lr == 0u && n_wrk > 1u) {
                            while (*(const volatile uint32_t *)kDsaWrkArr < n_wrk - 1u) {
                                FENCE();
                            }
                            *(volatile uint32_t *)kDsaWrkArr = 0u;
                            FENCE();
                        }
                        if (dsa_lf && rank != 0u) {
                            noc1_atomic_inc(c.lead_noc1_coord, kDsaLeadColArr);
                        }
                    }
                }
                const bool use_cand_rect = (dsa_lf && c.num_chips > 1u);
                uint32_t cand_ldr[4]{};
                bool cand_is_ldr = false;
                uint32_t cand_my_ri = 0u;
                uint32_t cand_ep = 0u;
                if (use_cand_rect) {
                    cand_my_ri = dec_rect_leaders(cand_ldr, cand_is_ldr);
                    cand_ep = ++g_rect_mcast_epoch;
                }
                if (rank == 0u) {
                    if (dsa_lf) {
                        while (*(const volatile uint32_t *)kDsaLeadMetaArr < (n_act_u - 1u)) {
                            FENCE();
                        }
                        *(volatile uint32_t *)kDsaLeadMetaArr = 0u;
                        FENCE();
                    }
                    const auto *meta = (const nc_dsa_util::NcDsaRadTok *)kRadMetaL1;
                    bool fast_ok = true;
                    bool any_need_gather = false;
                    uint32_t max_chip_bcnt = 0u;
                    for (uint32_t m = 0u; m < m_out; ++m) {
                        rad[m].pref = meta[m].pref;
                        rad[m].rem = meta[m].rem;
                        rad[m].bcnt = meta[m].bcnt;
                        rad[m].exact = meta[m].exact;
                        if ((rad[m].exact & 4u) != 0u) {
                            fast_ok = false;
                        } else if ((rad[m].exact & 1u) != 0u) {
                            any_need_gather = true;
                            if (rad[m].bcnt > max_chip_bcnt) {
                                max_chip_bcnt = rad[m].bcnt;
                            }
                        }
                    }
                    if (fast_ok) {
                        rad[0].exact |= 0x100u | (any_need_gather ? 0x200u : 0u) | (max_chip_bcnt << 16);
                    } else {
                        // Preserve per-token Pass-0 bin/rem for 1-pass 256-sub-bin refinement!
                        rad[0].exact = (rad[0].exact & 7u) | 0x400u;
                    }
                    FENCE();
                    if (use_cand_rect) {
                        // Mcast rad[] then kDecRectAgDone on SAME NOC0 VC4 posted channel -> strictly FIFO ordered!
                        noc0_mcast_all(NC_DEC_SCALAR_ADDR + 0x400u, NC_DEC_SCALAR_ADDR + 0x400u, m_out * 16u, false);
                        *(volatile uint32_t *)kDecRectAgDone = cand_ep;
                        FENCE();
                        noc0_mcast_all(kDecRectAgDone, kDecRectAgDone, 4u, false);
                    }
                    if (dsa_lf) {
                        // Wait for all sparse users' collectors -> kCandStageL1 landed AND all Y_L1 reads done!
                        while (*(const volatile uint32_t *)kDsaLeadColArr < exp_lead_col_nc) {
                            FENCE();
                        }
                        *(volatile uint32_t *)kDsaLeadColArr = 0u;
                        FENCE();
                        if ((rad[0].exact & 0x300u) == 0x300u) {
                            const uint32_t dyn_slot_b = ((16u + max_chip_bcnt * 4u) + 15u) & ~15u;
                            const uint32_t cand_stride = (m_out * dyn_slot_b + 255u) & ~255u;
                            uint32_t cp_wr = PHYS_RD32(kNoc1WrAck);
                            for (uint32_t m = 0u; m < m_out; ++m) {
                                if ((rad[m].exact & 1u) == 0u) {
                                    continue;
                                }
                                const uint32_t src_addr = kCandStageL1 + m * kStageSlotB;
                                const uint32_t dst_y = NC_DEC_Y_L1_ADDR + c.chip_rank * cand_stride + m * dyn_slot_b;
                                const uint32_t nw = *(const uint32_t *)src_addr + 4u;
                                const uint32_t cp_b = ((nw * 4u) + 15u) & ~15u;
                                gdp_noc1_write_fast(c.lead_noc1_coord, dst_y, src_addr, cp_b, 0u, cp_wr);
                            }
                            gdp_noc1_drain(cp_wr);
                            FENCE();
                            if (use_cand_rect) {
                                const uint32_t my_s = NC_DEC_Y_L1_ADDR + c.chip_rank * cand_stride;
                                rect_pipelined_ag_chips(my_s, NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, cand_stride, my_s,
                                                        cand_stride, 0u, 0u, 0u, false, 0u, cand_ldr, true);
                            } else {
                                noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, cand_stride, false);
                            }
                        }
                    }
                    if (!use_cand_rect) {
                        noc0_mcast_all(NC_DEC_SCALAR_ADDR + 0x400u, NC_DEC_SCALAR_ADDR + 0x400u, m_out * 16u, false);
                    }
                }
                if (dsa_lf) {
                    if (use_cand_rect) {
                        if (rank != 0u && cand_is_ldr) {
                            while ((int32_t)(*(const volatile uint32_t *)kDecRectAgDone - cand_ep) < 0) {
                                FENCE();
                            }
                            FENCE();
                            if ((rad[0].exact & 0x300u) == 0x300u) {
                                const uint32_t max_cb = rad[0].exact >> 16;
                                const uint32_t d_sb = ((16u + max_cb * 4u) + 15u) & ~15u;
                                const uint32_t c_st = (m_out * d_sb + 255u) & ~255u;
                                rect_pipelined_ag_chips(0u, NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, c_st, 0u, c_st, 0u, 0u,
                                                        0u, false, cand_my_ri, cand_ldr, true);
                            }
                        }
                        rect_epoch_release(cand_is_ldr, cand_my_ri, cand_ep);
                    } else {
                        mcast_release();
                    }
                    if ((rad[0].exact & 0x100u) != 0u) {
                        nc_prof_add(rank, 29u, 1350u);
                        if ((rad[0].exact & 0x200u) != 0u) {
                            const uint32_t max_chip_bcnt = rad[0].exact >> 16;
                            fused_dyn_slot_b = ((16u + max_chip_bcnt * 4u) + 15u) & ~15u;
                            fused_cand_stride = (m_out * fused_dyn_slot_b + 255u) & ~255u;
                            fused_qsel_pending = true;
                        }
                        nc_prof_add(rank, 28u, wall_clock() - t_ex);
                    }
                } else {
                    sync_chip();

                    if ((rad[0].exact & 0x100u) != 0u) {
                        nc_prof_add(rank, 29u, 1350u);
                        if ((rad[0].exact & 0x200u) != 0u) {
                            const uint32_t max_chip_bcnt = rad[0].exact >> 16;
                            const uint32_t dyn_slot_b = ((16u + max_chip_bcnt * 4u) + 15u) & ~15u;
                            const uint32_t cand_stride = (m_out * dyn_slot_b + 255u) & ~255u;
                            if (rank == 0u) {
                                for (uint32_t m = 0u; m < m_out; ++m) {
                                    if ((rad[m].exact & 1u) == 0u) {
                                        continue;
                                    }
                                    const uint32_t src_addr = kCandStageL1 + m * kStageSlotB;
                                    const uint32_t dst_y =
                                        NC_DEC_Y_L1_ADDR + c.chip_rank * cand_stride + m * dyn_slot_b;
                                    const uint32_t nw = *(const uint32_t *)src_addr + 4u;
                                    const uint32_t cp_b = ((nw * 4u) + 15u) & ~15u;
                                    noc0_write_sync(g_my_noc0, dst_y, src_addr, cp_b);
                                }
                                FENCE();
                                erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, cand_stride, cand_stride);
                                noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, c.num_chips * cand_stride, false);
                            }
                            mcast_release();
                            fused_qsel_pending = true;
                            fused_cand_stride = cand_stride;
                            fused_dyn_slot_b = dyn_slot_b;
                        }
                        nc_prof_add(rank, 28u, wall_clock() - t_ex);
                    }
                }
            }

            // 1-Pass 256-Sub-Bin Refinement (5-RISC parallel mode==2; solves 128K+ bin overflows in 1 pass!)
            if ((rad[0].exact & 0x100u) == 0u && (rad[0].exact & 0x400u) != 0u) {
                auto run_subbin256_refine = [&]() __attribute__((noinline, optimize("Os"))) {
                    const uint32_t t_sub = wall_clock();
                    if (my_nblks > 0u) {
                        nc_dsa_util::NcDsa5RDesc dd{};
                        dd.scores_l1 = kMyScoresL1;
                        dd.out_l1 = kLocHistL1;
                        dd.aux_l1 = kKvRingL1;
                        dd.out_stride = 512u;
                        dd.b0 = chip_b0 + my_b0;
                        dd.nblks = my_nblks;
                        dd.ru = my_ru;
                        uint32_t q_ref_mask = 0u;
                        for (uint32_t q = 0u; q < my_ru; ++q) {
                            const uint32_t m = u_toks[my_au][q];
                            dd.nav[q] = eff_pos[m] + 1u;
                            if (dd.nav[q] > NC_DSA_TOPK && (rad[m].exact & (1u | 4u)) != 0u) {
                                nc_dsa_util::bin256_ord_range(rad[m].pref, dd.lo[q], dd.wd[q]);
                                q_ref_mask |= (1u << q);
                            }
                        }
                        dd.mode = 2u | (q_ref_mask << 8);
                        const bool par_sub = (q_ref_mask != 0u && (my_nblks >= 6u || (my_ru >= 3u && my_nblks >= 4u)));
                        run_5r_dsa_cmd(NC_WCMD_DSA_HIST, dd, par_sub, my_ru <= 2u);
                    }
                    push_and_collect_hist_to_lead();

                    if (rank == 0u) {
                        erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, ag_stride, ag_stride);
                        bool sub_ok = true;
                        bool any_need_gather = false;
                        uint32_t max_chip_bcnt = 0u;
                        for (uint32_t m = 0u; m < m_out; ++m) {
                            if (eff_pos[m] + 1u <= NC_DSA_TOPK || (rad[m].exact & (1u | 4u)) == 0u) {
                                continue;
                            }
                            uint32_t lo = 0u, wd = 0u;
                            nc_dsa_util::bin256_ord_range(rad[m].pref, lo, wd);
                            uint32_t chosen = 0u, chosen_cnt = 0u, new_rem = rad[m].rem, chip_max = 0u, my_chip = 0u;
                            scan_hist_bin_ex(m, rad[m].rem, chosen, chosen_cnt, new_rem, chip_max, my_chip);
                            uint32_t sub_lo = 0u, sub_wd = 0u;
                            nc_dsa_util::subbin256_ord_range(lo, wd, chosen, sub_lo, sub_wd);
                            if (sub_wd == 0u) {
                                uint32_t prev_ties = 0u;
                                for (uint32_t cr = 0u; cr < c.chip_rank; ++cr) {
                                    prev_ties += read_hist_bin(cr, m, chosen);
                                }
                                const uint32_t quota = (new_rem > prev_ties) ? (new_rem - prev_ties) : 0u;
                                rad[m] = {sub_lo, (quota < my_chip) ? quota : my_chip, 0u, 2u};
                            } else if (new_rem == chosen_cnt) {
                                rad[m] = {sub_lo, my_chip, 0u, 2u};
                            } else if (chosen_cnt <= kMaxTotalCandCap && chip_max <= max_chip_cand_cap) {
                                rad[m] = {sub_lo, new_rem, sub_wd, 1u};
                                any_need_gather = true;
                                if (chip_max > max_chip_bcnt) {
                                    max_chip_bcnt = chip_max;
                                }
                            } else {
                                sub_ok = false;
                            }
                        }
                        if (sub_ok) {
                            rad[0].exact = (rad[0].exact & 7u) | 0x100u | (any_need_gather ? 0x200u : 0u) |
                                           (max_chip_bcnt << 16);
                        } else {
                            for (uint32_t m = 0u; m < m_out; ++m) {
                                rad[m] = {0u, NC_DSA_TOPK, 0u, 0u};
                            }
                        }
                        FENCE();
                        noc0_mcast_all(NC_DEC_SCALAR_ADDR + 0x400u, NC_DEC_SCALAR_ADDR + 0x400u, m_out * 16u, false);
                    }
                    mcast_release();

                    if ((rad[0].exact & 0x100u) != 0u) {
                        nc_prof_add(rank, 29u, 1350u);
                        if ((rad[0].exact & 0x200u) != 0u) {
                            run_exact_gather_sync(1u, rad[0].exact >> 16);
                        }
                    }
                    nc_prof_add(rank, 28u, wall_clock() - t_sub);
                };
                run_subbin256_refine();
            }

            if ((rad[0].exact & 0x100u) == 0u) {
                // Seamless 100% bit-exact 4-pass byte-radix fallback (cold safety net for extreme tie clusters)
                auto run_4pass_byte_radix = [&]() __attribute__((noinline, optimize("Os"))) {
                    for (uint32_t pass = 0u; pass < 4u; ++pass) {
                        const uint32_t t_pass = wall_clock();
                        const uint32_t shift = 24u - pass * 8u;
                        const uint32_t pmask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
                        if (my_nblks > 0u) {
                            auto *lh32 = (uint32_t *)kLocHistL1;
                            for (uint32_t i = 0u; i < my_ru * 128u; ++i) {
                                lh32[i] = 0u;
                            }
                            auto *lh = (uint16_t *)kLocHistL1;
                            const auto *sc_u32 = (const uint32_t *)kMyScoresL1;
                            for (uint32_t s = 0u; s < my_nblks; ++s) {
                                const uint32_t blk = chip_b0 + my_b0 + s;
                                const uint32_t j0 = blk << 4;
                                const uint32_t *sb = sc_u32 + s * 64u;
                                for (uint32_t q = 0u; q < my_ru; ++q) {
                                    const uint32_t m = u_toks[my_au][q];
                                    const uint32_t nav = eff_pos[m] + 1u;
                                    if (nav <= NC_DSA_TOPK || j0 >= nav) {
                                        continue;
                                    }
                                    const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                                    uint16_t *hq = lh + q * 256u;
                                    const uint32_t *sq = sb + q * 16u;
                                    if (pass == 0u) {
                                        for (uint32_t k = 0u; k < cnt; ++k) {
                                            ++hq[sq[k] >> 24];
                                        }
                                    } else {
                                        const uint32_t pref = rad[m].pref;
                                        for (uint32_t k = 0u; k < cnt; ++k) {
                                            const uint32_t o = sq[k];
                                            if ((o & pmask) == pref) {
                                                ++hq[(o >> shift) & 0xFFu];
                                            }
                                        }
                                    }
                                }
                            }
                            FENCE();
                        }
                        push_and_collect_hist_to_lead();

                        if (rank == 0u) {
                            erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, ag_stride, ag_stride);
                            bool all_small = (pass == 1u);
                            uint32_t max_chip_bcnt = 0u;
                            for (uint32_t m = 0u; m < m_out; ++m) {
                                if (eff_pos[m] + 1u <= NC_DSA_TOPK) {
                                    continue;
                                }
                                uint32_t chosen = 0u, chosen_cnt = 0u, new_rem = rad[m].rem, chip_max = 0u,
                                         my_chip = 0u;
                                scan_hist_bin_ex(m, rad[m].rem, chosen, chosen_cnt, new_rem, chip_max, my_chip);
                                rad[m].pref |= (chosen << shift);
                                rad[m].bcnt = chosen_cnt;
                                if (pass == 1u) {
                                    if (chosen_cnt > kMaxTotalCandCap || chip_max > max_chip_cand_cap) {
                                        all_small = false;
                                    } else if (chip_max > max_chip_bcnt) {
                                        max_chip_bcnt = chip_max;
                                    }
                                }
                                if (pass < 3u) {
                                    rad[m].rem = new_rem;
                                } else {
                                    uint32_t prev_ties = 0u;
                                    for (uint32_t cr = 0u; cr < c.chip_rank; ++cr) {
                                        prev_ties += read_hist_bin(cr, m, chosen);
                                    }
                                    const uint32_t quota = (new_rem > prev_ties) ? (new_rem - prev_ties) : 0u;
                                    rad[m].rem = (quota < my_chip) ? quota : my_chip;
                                }
                            }
                            if (all_small) {
                                for (uint32_t m = 0u; m < m_out; ++m) {
                                    rad[m].exact = (eff_pos[m] + 1u > NC_DSA_TOPK) ? 1u : 0u;
                                }
                                rad[0].exact |= 0x100u | (max_chip_bcnt << 16);
                            }
                            FENCE();
                            noc0_mcast_all(NC_DEC_SCALAR_ADDR + 0x400u, NC_DEC_SCALAR_ADDR + 0x400u, m_out * 16u,
                                           false);
                        }
                        mcast_release();
                        nc_prof_add(rank, 28u, wall_clock() - t_pass);

                        if (pass == 1u && (rad[0].exact & 0x100u) != 0u) {
                            const uint32_t t_ex = wall_clock();
                            run_exact_gather_sync(2u, rad[0].exact >> 16);
                            nc_prof_add(rank, 28u, wall_clock() - t_ex);
                            break;
                        }
                    }
                };
                run_4pass_byte_radix();
            }
            nc_prof_add(rank, 21u, wall_clock() - t_d1b);
            const uint32_t t_d1c = wall_clock();

            // 6c: Fused local 5-RISC qselect (ZERO sync_chip / ZERO mcast for ALL my_ru = 1..4!) + worker-push gt/eq
            //     -> collector local tie-resolution + piggybacked act_cnt trailer -> ERISC AG + raw 4-chip mask mcast!
            if (fused_qsel_pending && u_sparse[my_au] && (my_nblks > 0u || my_lr < col_nc)) {
                uint32_t my_active_mask = 0u;
                uint32_t my_active_cnt = 0u;
                uint32_t last_m = 0u;
                for (uint32_t q = 0u; q < my_ru; ++q) {
                    const uint32_t m = u_toks[my_au][q];
                    if ((rad[m].exact & 1u) != 0u) {
                        my_active_mask |= (1u << m);
                        ++my_active_cnt;
                        last_m = m;
                    }
                }
                if (my_active_cnt == 1u) {
                    nc_dsa_util::resolve_exact_cand_row_o2((const uint8_t *)NC_DEC_Y_L1_ADDR, fused_cand_stride,
                                                           fused_dyn_slot_b, c.num_chips, c.chip_rank, last_m,
                                                           (uint32_t *)kTailTmpL1, &rad[last_m]);
                } else if (my_active_cnt > 1u) {
                    auto *qd = (nc_dsa_util::NcQselectDesc *)NC_DEC_QSEL_DESC_ADDR;
                    qd->m_out = m_out;
                    qd->active_mask = my_active_mask;
                    qd->y_base_l1 = NC_DEC_Y_L1_ADDR;
                    qd->cand_stride = fused_cand_stride;
                    qd->dyn_slot_b = fused_dyn_slot_b;
                    qd->num_chips = c.num_chips;
                    qd->chip_rank = c.chip_rank;
                    qd->rad_l1 = NC_DEC_SCALAR_ADDR + 0x400u;
                    qd->scratch_l1 = kKvRingL1; // 73.7 KiB free between Step 6a and Step 6d (5 * 8 KiB = 40 KiB)!
                    qd->scratch_stride_u32 = 2048u;
                    qd->use_bin256 = 1u;
                    FENCE();
                    volatile NcDecMailbox &mbm = mb();
                    const uint32_t seq = ++g_worker_seq;
                    mbm.cmd = NC_WCMD_QSELECT;
                    FENCE();
                    mbm.go = seq;
                    FENCE();
                    nc_dsa_util::resolve_exact_cand_slice_o2((const uint8_t *)NC_DEC_Y_L1_ADDR, fused_cand_stride,
                                                             fused_dyn_slot_b, c.num_chips, c.chip_rank, my_active_mask,
                                                             (uint32_t *)kKvRingL1 + 4u * 2048u, rad, 4u, 5u, true);
                    for (uint32_t r = 1u; r <= 4u; ++r) {
                        while (mbm.done[r] != seq) {
                            FENCE();
                        }
                    }
                    FENCE();
                }
            }

            const uint32_t core_blk_cap = (n_wrk > 0u) ? (q_blk + ((rem_blk != 0u) ? 1u : 0u)) : 0u;
            const uint32_t q_gteq_b = ((core_blk_cap * 4u) + 15u) & ~15u;
            const bool gteq_push_ok =
                (n_wrk > 0u) && (q_per_col * n_wrk * q_gteq_b <= 65536u) && (my_ru * q_gteq_b <= 16384u);
            const uint32_t gteq_loc_base = gteq_push_ok ? kTailTmpL1 : (NC_DEC_OUT_RING_ADDR + 0x2000u);
            bool all_gteq_push_ok = true;
            if (dsa_lf) {
                for (uint32_t au = 0u; au < n_act_u; ++au) {
                    if (!u_sparse[au]) {
                        continue;
                    }
                    uint32_t nw_a = 0u, nhc_a = 0u, cnc_a = 0u;
                    user_idx_params(au, nw_a, nhc_a, cnc_a);
                    const uint32_t qsz_a = u_qsz[au];
                    const uint32_t nbu_a = u_nblks[au];
                    const uint32_t cb0_a = (c.chip_rank * qsz_a < nbu_a) ? (c.chip_rank * qsz_a) : nbu_a;
                    const uint32_t cb1_a = (cb0_a + qsz_a < nbu_a) ? (cb0_a + qsz_a) : nbu_a;
                    const uint32_t cnb_a = cb1_a - cb0_a;
                    const uint32_t ru_a = u_ntok[au];
                    const uint32_t qpc_a = (cnc_a > 0u) ? ((ru_a + cnc_a - 1u) / cnc_a) : 1u;
                    const uint32_t cap_a = (nw_a > 0u) ? ((cnb_a + nw_a - 1u) / nw_a) : 0u;
                    const uint32_t gqb_a = ((cap_a * 4u) + 15u) & ~15u;
                    if (!(nw_a > 0u && qpc_a * nw_a * gqb_a <= 65536u && ru_a * gqb_a <= 16384u)) {
                        all_gteq_push_ok = false;
                    }
                }
            }
            const bool lf_6c_b1 = dsa_lf && all_gteq_push_ok;
            const uint32_t max_gw = (n_wrk + 15u) >> 4;
            const uint32_t hub_slot_b = ((max_gw * core_blk_cap * 4u) + 15u) & ~15u;
            const bool use_gteq_tree =
                (lf_6c_b1 && n_act_u == 1u && n_wrk > 24u && gteq_push_ok &&
                 (q_per_col * 16u * hub_slot_b <= 32768u) &&
                 ((max_gw - 1u) * my_ru * q_gteq_b <= 16384u) && (my_ru * hub_slot_b <= 16384u));
            uint32_t my_g_6c = 0u;
            uint32_t my_w0_6c = 0u;
            uint32_t my_w1_6c = 0u;
            if (use_gteq_tree && my_lr < n_wrk) {
                my_g_6c = (my_lr * 16u) / n_wrk;
                while (my_g_6c + 1u < 16u && (((my_g_6c + 1u) * n_wrk) >> 4) <= my_lr) {
                    ++my_g_6c;
                }
                my_w0_6c = (my_g_6c * n_wrk) >> 4;
                my_w1_6c = ((my_g_6c + 1u) * n_wrk) >> 4;
            }
            if (my_nblks > 0u) {
                nc_dsa_util::NcDsa5RDesc dd{};
                dd.scores_l1 = kMyScoresL1;
                dd.out_l1 = gteq_loc_base;
                dd.out_stride = q_gteq_b;
                dd.b0 = chip_b0 + my_b0;
                dd.nblks = my_nblks;
                dd.ru = my_ru;
                dd.mode = 0u;
                for (uint32_t q = 0u; q < my_ru; ++q) {
                    const uint32_t m = u_toks[my_au][q];
                    dd.nav[q] = eff_pos[m] + 1u;
                    dd.lo[q] = rad[m].pref;
                }
                run_5r_dsa_cmd(NC_WCMD_DSA_MASK, dd, (my_nblks * my_ru >= 8u), false);
                if (use_gteq_tree) {
                    const uint32_t vc = rank & 3u;
                    const uint32_t st1_stride = my_ru * q_gteq_b;
                    if (my_lr != my_w0_6c) {
                        const uint32_t hub_coord = c.all_coords[u_c0[my_au] + my_w0_6c];
                        const uint32_t dst_st1 = kGtEqRecvL1 + 0x8000u + (my_lr - my_w0_6c - 1u) * st1_stride;
                        noc1_write_sync(hub_coord, dst_st1, gteq_loc_base, st1_stride, vc);
                        noc1_atomic_inc(hub_coord, kDsaHubArr);
                    } else {
                        const uint32_t g_extra = (my_w1_6c - my_w0_6c) - 1u;
                        if (g_extra > 0u) {
                            while (*(const volatile uint32_t *)kDsaHubArr < g_extra) {
                                FENCE();
                            }
                            *(volatile uint32_t *)kDsaHubArr = 0u;
                            FENCE();
                        }
                        uint32_t hub_nb = 0u;
                        for (uint32_t q = 0u; q < my_ru; ++q) {
                            auto *dst = (uint32_t *)(kGtEqRecvL1 + 0xC000u + q * hub_slot_b);
                            uint32_t off = 0u;
                            for (uint32_t w = my_w0_6c; w < my_w1_6c; ++w) {
                                const uint32_t r_nb = q_blk + ((w < rem_blk) ? 1u : 0u);
                                const uint32_t src_a =
                                    (w == my_w0_6c)
                                        ? (gteq_loc_base + q * q_gteq_b)
                                        : (kGtEqRecvL1 + 0x8000u + (w - my_w0_6c - 1u) * st1_stride + q * q_gteq_b);
                                gdp_copy_u32((uint32_t)(uintptr_t)(dst + off), src_a, r_nb);
                                off += r_nb;
                            }
                            hub_nb = off;
                        }
                        FENCE();
                        const uint32_t push_b = ((hub_nb * 4u) + 15u) & ~15u;
                        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                        uint32_t id_seq = 0u;
                        for (uint32_t step = 0u; step < col_nc; ++step) {
                            const uint32_t c_lr = (step + my_g_6c) % col_nc;
                            if (c_lr == my_lr) {
                                continue;
                            }
                            const uint32_t dst_coord = c.all_coords[u_c0[my_au] + c_lr];
                            for (uint32_t q = c_lr; q < my_ru; q += col_nc) {
                                const uint32_t q_idx = q / col_nc;
                                const uint32_t dst_addr = kGtEqRecvL1 + (q_idx * 16u + my_g_6c) * hub_slot_b;
                                while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {}
                                noc1_write_async(dst_coord, dst_addr, kGtEqRecvL1 + 0xC000u + q * hub_slot_b, push_b,
                                                 id_seq & 3u, vc);
                                ++wr_issued;
                                ++id_seq;
                            }
                        }
                        dec_wait_noc1(wr_issued, 0x0Fu);
                        for (uint32_t step = 0u; step < col_nc; ++step) {
                            const uint32_t c_lr = (step + my_g_6c) % col_nc;
                            if (c_lr != my_lr) {
                                noc1_atomic_inc(c.all_coords[u_c0[my_au] + c_lr], kDsaWrkArr);
                            }
                        }
                    }
                } else if (gteq_push_ok) {
                    const uint32_t vc = rank & 3u;
                    const uint32_t push_b = ((my_nblks * 4u) + 15u) & ~15u;
                    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                    uint32_t id_seq = 0u;
                    // Stagger target collector by my_lr so all workers don't collide on Core 0 simultaneously!
                    for (uint32_t step = 0u; step < col_nc; ++step) {
                        const uint32_t c_lr = (step + my_lr) % col_nc;
                        if (c_lr == my_lr) {
                            continue;
                        }
                        const uint32_t dst_coord = c.all_coords[u_c0[my_au] + c_lr];
                        for (uint32_t q = c_lr; q < my_ru; q += col_nc) {
                            const uint32_t q_idx = q / col_nc;
                            const uint32_t dst_addr = kGtEqRecvL1 + (q_idx * n_wrk + my_lr) * q_gteq_b;
                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {}
                            noc1_write_async(dst_coord, dst_addr, gteq_loc_base + q * q_gteq_b, push_b, id_seq & 3u,
                                             vc);
                            ++wr_issued;
                            ++id_seq;
                        }
                    }
                    dec_wait_noc1(wr_issued, 0x0Fu);
                    if (lf_6c_b1) {
                        for (uint32_t step = 0u; step < col_nc; ++step) {
                            const uint32_t c_lr = (step + my_lr) % col_nc;
                            if (c_lr != my_lr) {
                                noc1_atomic_inc(c.all_coords[u_c0[my_au] + c_lr], kDsaWrkArr);
                            }
                        }
                    }
                }
            }
            // When fast_mask_rect is active, collectors write directly into kMaskAllL1 (0x104000, 100% disjoint from
            // NC_DEC_Y_L1_ADDR Step 6b candidates AND kKvRingL1/kTailTmpL1 QSelect scratch!) -> ZERO stage_6c_in_cand,
            // ZERO kCandStageL1->Y_L1 copy, ZERO Y_L1->kMaskAllL1 copy, ZERO dead q_src->Y_L1 copy on Core 0!
            const bool fast_mask_rect = (!try_compact && mask_in_l1 && qkv_in_l1);
            const bool stage_6c_in_cand =
                !fast_mask_rect && dsa_lf && (try_compact || mask_in_l1) && (mask_ag_stride <= 0x17000u) &&
                (local_dense_pad <= 0x17000u);
            if (!lf_6c_b1 ||
                (dsa_lf && !fast_mask_rect && (try_compact || mask_in_l1) && !stage_6c_in_cand && fused_qsel_pending)) {
                sync_chip();
            }

            // Contiguous-chunk direct tie resolution + in-flight 32-bit summary bitmap (nz_bm) build!
            if (my_lr < col_nc && u_sparse[my_au]) {
                if (lf_6c_b1 && n_wrk > 0u) {
                    const uint32_t exp_w =
                        use_gteq_tree ? (16u - ((my_lr == my_w0_6c) ? 1u : 0u))
                                      : (n_wrk - ((my_lr < n_wrk) ? 1u : 0u));
                    while (*(const volatile uint32_t *)kDsaWrkArr < exp_w) {
                        FENCE();
                    }
                    *(volatile uint32_t *)kDsaWrkArr = 0u;
                    FENCE();
                }
                const uint32_t vc = rank & 3u;
                const uint32_t bm_zwords = bm_bytes >> 2;
                uint32_t msk_wr = PHYS_RD32(kNoc1WrAck);
                bool first_q_6c = true;
                for (uint32_t q = my_lr; q < my_ru; q += col_nc) {
                    const uint32_t m = u_toks[my_au][q];
                    const bool zero_copy_lead = (rank == 0u && (try_compact || mask_in_l1));
                    if (!first_q_6c && !zero_copy_lead) {
                        gdp_noc1_drain(msk_wr);
                    }
                    first_q_6c = false;
                    const uint32_t dst_y = fast_mask_rect
                                               ? (kMaskAllL1 + c.chip_rank * mask_ag_stride + m * tok_slot_b)
                                               : (stage_6c_in_cand
                                                      ? (kCandStageL1 + m * tok_slot_b)
                                                      : (try_compact
                                                             ? (NC_DEC_Y_L1_ADDR + sp_total_b + m * tok_slot_b)
                                                             : (NC_DEC_Y_L1_ADDR + c.chip_rank * mask_ag_stride +
                                                                m * tok_slot_b)));
                    auto *m_out_buf = (uint16_t *)(zero_copy_lead ? dst_y : (kMyScoresL1 + 0x10000u));
                    auto *nz_bm = (uint32_t *)((uint8_t *)m_out_buf + bm_off_b);
                    uint32_t tq = rad[m].rem;
                    uint32_t act_cnt = 0u;
                    uint32_t blk_i = 0u;
                    dec_zero_u32((uint32_t)(uintptr_t)nz_bm, bm_zwords);
                    auto consume_ge_slice = [&](const uint32_t *ge32, uint32_t r_nb)
                                                __attribute__((noinline, optimize("O2"))) {
                        uint32_t s = 0u;
                        if ((blk_i & 1u) != 0u && s < r_nb) {
                            uint32_t mk = ge32[s] & 0xFFFFu;
                            uint32_t eq = ge32[s] >> 16;
                            while (eq != 0u && tq > 0u) {
                                const uint32_t lsb = eq & (~eq + 1u);
                                mk |= lsb;
                                eq ^= lsb;
                                --tq;
                            }
                            m_out_buf[blk_i] = uint16_t(mk);
                            if (mk != 0u) {
                                nz_bm[blk_i >> 5] |= (1u << (blk_i & 31u));
                                ++act_cnt;
                            }
                            ++blk_i;
                            ++s;
                        }
                        for (; s + 3u < r_nb; s += 4u) {
                            const uint32_t g0 = ge32[s + 0u];
                            const uint32_t g1 = ge32[s + 1u];
                            const uint32_t g2 = ge32[s + 2u];
                            const uint32_t g3 = ge32[s + 3u];
                            const uint32_t ored = g0 | g1 | g2 | g3;
                            if (__builtin_expect(ored == 0u, 1)) {
                                auto *d32 = (uint32_t *)(m_out_buf + blk_i);
                                d32[0] = 0u;
                                d32[1] = 0u;
                                if (s + 7u < r_nb &&
                                    (ge32[s + 4u] | ge32[s + 5u] | ge32[s + 6u] | ge32[s + 7u]) == 0u) {
                                    d32[2] = 0u;
                                    d32[3] = 0u;
                                    blk_i += 8u;
                                    s += 4u;
                                } else {
                                    blk_i += 4u;
                                }
                                continue;
                            }
                            if (__builtin_expect(((ored >> 16) == 0u) || tq == 0u, 1)) {
                                const uint32_t m0 = g0 & 0xFFFFu;
                                const uint32_t m1 = g1 & 0xFFFFu;
                                const uint32_t m2 = g2 & 0xFFFFu;
                                const uint32_t m3 = g3 & 0xFFFFu;
                                auto *d32 = (uint32_t *)(m_out_buf + blk_i);
                                d32[0] = m0 | (m1 << 16);
                                d32[1] = m2 | (m3 << 16);
                                const uint32_t nz = (uint32_t(m0 != 0u) << 0u) | (uint32_t(m1 != 0u) << 1u) |
                                                    (uint32_t(m2 != 0u) << 2u) | (uint32_t(m3 != 0u) << 3u);
                                if (__builtin_expect(nz != 0u, 1)) {
                                    const uint32_t wi = blk_i >> 5;
                                    const uint32_t sh = blk_i & 31u;
                                    nz_bm[wi] |= (nz << sh);
                                    if (sh > 28u) {
                                        nz_bm[wi + 1u] |= (nz >> (32u - sh));
                                    }
                                    act_cnt += uint32_t(__builtin_popcount(nz));
                                }
                                blk_i += 4u;
                                continue;
                            }
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                uint32_t mk = ge32[s + k] & 0xFFFFu;
                                uint32_t eq = ge32[s + k] >> 16;
                                while (eq != 0u && tq > 0u) {
                                    const uint32_t lsb = eq & (~eq + 1u);
                                    mk |= lsb;
                                    eq ^= lsb;
                                    --tq;
                                }
                                m_out_buf[blk_i] = uint16_t(mk);
                                if (mk != 0u) {
                                    nz_bm[blk_i >> 5] |= (1u << (blk_i & 31u));
                                    ++act_cnt;
                                }
                                ++blk_i;
                            }
                        }
                        for (; s < r_nb; ++s) {
                            uint32_t mk = ge32[s] & 0xFFFFu;
                            uint32_t eq = ge32[s] >> 16;
                            while (eq != 0u && tq > 0u) {
                                const uint32_t lsb = eq & (~eq + 1u);
                                mk |= lsb;
                                eq ^= lsb;
                                --tq;
                            }
                            m_out_buf[blk_i] = uint16_t(mk);
                            if (mk != 0u) {
                                nz_bm[blk_i >> 5] |= (1u << (blk_i & 31u));
                                ++act_cnt;
                            }
                            ++blk_i;
                        }
                    };
                    if (use_gteq_tree) {
                        const uint32_t q_idx = q / col_nc;
                        for (uint32_t g = 0u; g < 16u; ++g) {
                            const uint32_t gw0 = (g * n_wrk) >> 4;
                            const uint32_t gw1 = ((g + 1u) * n_wrk) >> 4;
                            const uint32_t extra =
                                (gw1 <= rem_blk) ? (gw1 - gw0) : ((gw0 < rem_blk) ? (rem_blk - gw0) : 0u);
                            const uint32_t hub_nb = (gw1 - gw0) * q_blk + extra;
                            const auto *ge32 =
                                (const uint32_t *)((gw0 == my_lr) ? (kGtEqRecvL1 + 0xC000u + q * hub_slot_b)
                                                                  : (kGtEqRecvL1 + (q_idx * 16u + g) * hub_slot_b));
                            consume_ge_slice(ge32, hub_nb);
                        }
                    } else if (gteq_push_ok) {
                        const uint32_t q_idx = q / col_nc;
                        const uint32_t recv_base = kGtEqRecvL1 + q_idx * n_wrk * q_gteq_b;
                        for (uint32_t w = 0u; w < n_wrk; ++w) {
                            const auto *ge32 = (const uint32_t *)((w == my_lr) ? (gteq_loc_base + q * q_gteq_b)
                                                                               : (recv_base + w * q_gteq_b));
                            const uint32_t r_nb = q_blk + ((w < rem_blk) ? 1u : 0u);
                            consume_ge_slice(ge32, r_nb);
                        }
                    } else {
                        const uint32_t max_flt = (q_gteq_b <= 4096u) ? 4u : 1u;
                        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                        uint32_t iss = 0u, dn = 0u;
                        uint32_t tgt[4]{};
                        uint8_t is_noc[4]{};
                        while (dn < n_wrk) {
                            while (iss < n_wrk && (iss - dn) < max_flt) {
                                const uint32_t r = u_c0[my_au] + iss;
                                const uint32_t sl = iss & 3u;
                                if (r != rank) {
                                    noc0_read_chunked(c.all_coords[r], gteq_loc_base + q * q_gteq_b,
                                                      kTailTmpL1 + sl * q_gteq_b, q_gteq_b, sl, vc, rd_t);
                                    tgt[sl] = rd_t;
                                    is_noc[sl] = 1u;
                                } else {
                                    is_noc[sl] = 0u;
                                }
                                ++iss;
                            }
                            const uint32_t ds = dn & 3u;
                            const uint32_t *ge32;
                            if (is_noc[ds]) {
                                dec_wait_noc0(tgt[ds], 1u << ds);
                                ge32 = (const uint32_t *)(kTailTmpL1 + ds * q_gteq_b);
                            } else {
                                ge32 = (const uint32_t *)(gteq_loc_base + q * q_gteq_b);
                            }
                            const uint32_t r_nb = q_blk + ((dn < rem_blk) ? 1u : 0u);
                            consume_ge_slice(ge32, r_nb);
                            ++dn;
                        }
                    }
                    for (uint32_t i = chip_nblks; i < tok_q_u16; ++i) {
                        m_out_buf[i] = 0u;
                    }
                    auto *tr = (uint32_t *)((uint8_t *)m_out_buf + tr_off_b);
                    tr[0] = act_cnt;
                    tr[1] = 0u;
                    tr[2] = 0u;
                    tr[3] = 0u;
                    FENCE();
                    if (try_compact || mask_in_l1) {
                        if (!zero_copy_lead) {
                            gdp_noc1_write_fast(c.lead_noc1_coord, dst_y, (uint32_t)(uintptr_t)m_out_buf, tok_slot_b,
                                                vc, msk_wr);
                        }
                    } else {
                        gdp_noc1_write_fast(c.dram_noc1[0], mask_dram + c.chip_rank * mask_ag_stride + m * tok_slot_b,
                                            (uint32_t)(uintptr_t)m_out_buf, tok_slot_b, vc, msk_wr);
                    }
                }
                gdp_noc1_drain(msk_wr);
                if (dsa_lf && rank != 0u) {
                    noc1_atomic_inc(c.lead_noc1_coord, kDsaLeadColArr);
                }
            }
            if (dsa_lf) {
                if (rank == 0u) {
                    while (*(const volatile uint32_t *)kDsaLeadColArr < exp_lead_col_nc) {
                        FENCE();
                    }
                    *(volatile uint32_t *)kDsaLeadColArr = 0u;
                    FENCE();
                }
            } else {
                sync_chip();
            }

            // Direct-to-kMaskAllL1 ERISC AG + rect mcast (ZERO copy_own_to_ag, ZERO Y_L1->kMaskAllL1, ZERO dead Q copy!).
            if (fast_mask_rect) {
                const uint32_t m_ag_src = kMaskAllL1 + c.chip_rank * mask_ag_stride;
                const uint32_t q_src = split_qkv_l1 ? kQLeadL1 : kQkvLeadL1;
                const uint32_t q_b = split_qkv_l1 ? (m_out * 2048u) : (m_rows * 3072u);
                lead_ag_and_rect_mcast_chips(m_ag_src, kMaskAllL1, kMaskAllL1, mask_ag_stride, m_ag_src, local_dense_b,
                                             NC_DEC_Y_L1_ADDR, q_src, q_b, false, true);
            } else {
                if (rank == 0u) {
                auto mcast_q_after_mask = [&]() __attribute__((noinline, optimize("Os"))) {
                    if (split_qkv_l1) {
                        noc0_mcast_all(NC_DEC_Y_L1_ADDR, kQLeadL1, m_out * 2048u, false);
                    } else if (qkv_in_l1) {
                        noc0_mcast_all(NC_DEC_Y_L1_ADDR, kQkvLeadL1, m_rows * 3072u, false);
                    } else {
                        const uint32_t q_stage_l1 = (kDecModeB1 || m_out <= 8u) ? kTailTmpL1 : kKvRingL1;
                        dsa_read_q_from_dram(qkv_dram, eff_orig, m_out, q_stage_l1, 4u);
                        FENCE();
                        noc0_mcast_all(NC_DEC_Y_L1_ADDR, q_stage_l1, m_out * 2048u, true);
                    }
                };

                auto spill_mask_dram = [&](bool q_done) __attribute__((noinline, optimize("Os"))) {
                    auto *act_tbl = (uint32_t *)kMaskAllL1; // 4 * 32 * 4 = 512 B
                    dec_zero_u32(kMaskAllL1, 128u);
                    constexpr uint32_t kAgChunk = 0xC000u; // 48 KiB/chip -> 4 * 48 = 192 KiB <= NC_DEC_Y_L1_ADDR
                    for (uint32_t off = 0u; off < mask_ag_stride; off += kAgChunk) {
                        const uint32_t cb =
                            ((mask_ag_stride - off) > kAgChunk) ? kAgChunk : (mask_ag_stride - off);
                        noc0_read_sync(c.dram_noc0[0], mask_dram + c.chip_rank * mask_ag_stride + off,
                                       NC_DEC_Y_L1_ADDR + c.chip_rank * cb, cb);
                        erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, cb, cb);
                        for (uint32_t cr = 0u; cr < c.num_chips; ++cr) {
                            if (cr != c.chip_rank) {
                                noc1_write_sync(c.dram_noc1[0], mask_dram + cr * mask_ag_stride + off,
                                                NC_DEC_Y_L1_ADDR + cr * cb, cb, 0u);
                            }
                            for (uint32_t m = 0u; m < m_out; ++m) {
                                const uint32_t tr_off = m * tok_slot_b + tr_off_b;
                                if (tr_off >= off && tr_off < off + cb) {
                                    act_tbl[cr * 32u + m] =
                                        *(const uint32_t *)(NC_DEC_Y_L1_ADDR + cr * cb + (tr_off - off));
                                }
                            }
                        }
                    }
                    FENCE();
                    noc0_mcast_all(kMaskAllL1, kMaskAllL1, 512u, false);
                    if (!q_done) {
                        mcast_q_after_mask();
                    }
                };

                if (try_compact) {
                    const uint32_t dense_stage = stage_6c_in_cand ? kCandStageL1 : (NC_DEC_Y_L1_ADDR + sp_total_b);
                    for (uint32_t au = 0u; au < n_act_u; ++au) {
                        if (!u_sparse[au]) {
                            continue;
                        }
                        const uint32_t ru_a = u_ntok[au];
                        const uint16_t *m_bufs[4]{};
                        const uint32_t *bms[4]{};
                        uint32_t act_cnts[4]{};
                        for (uint32_t q = 0u; q < ru_a; ++q) {
                            const uint32_t m = u_toks[au][q];
                            const uint8_t *slot = (const uint8_t *)(dense_stage + m * tok_slot_b);
                            m_bufs[q] = (const uint16_t *)slot;
                            bms[q] = (const uint32_t *)(slot + bm_off_b);
                            act_cnts[q] = *(const uint32_t *)(slot + tr_off_b);
                        }
                        const uint32_t q_sz_a = u_qsz[au];
                        const uint32_t nb_a = u_nblks[au];
                        const uint32_t cb0_a = (c.chip_rank * q_sz_a < nb_a) ? (c.chip_rank * q_sz_a) : nb_a;
                        const uint32_t cb1_a = (cb0_a + q_sz_a < nb_a) ? (cb0_a + q_sz_a) : nb_a;
                        const uint32_t cnb_a = cb1_a - cb0_a;
                        const uint32_t sc_b_a =
                            (committed_blks[act_u[au] * 4u] < nb_a) ? committed_blks[act_u[au] * 4u] : nb_a;
                        const uint32_t c_comm_a =
                            (sc_b_a <= cb0_a) ? 0u : ((sc_b_a - cb0_a < cnb_a) ? (sc_b_a - cb0_a) : cnb_a);
                        nc_dsa_util::dsa_pack_compact_user(
                            m_bufs, bms, act_cnts, ru_a, cnb_a, c_comm_a, sp_cap,
                            (uint8_t *)(NC_DEC_Y_L1_ADDR + c.chip_rank * sp_ag_stride + sp_u_off[au]));
                    }
                    FENCE();
                    bool q_mcast_done = false;
                    if (split_qkv_l1 && c.num_chips > 1u) {
                        uint32_t t0_m = 0u;
                        const uint32_t seq_m = erisc_all_gather_lead_src_start(
                            NC_DEC_Y_L1_ADDR + c.chip_rank * sp_ag_stride, NC_DEC_Y_L1_ADDR, sp_ag_stride,
                            sp_ag_stride, t0_m);
                        noc0_mcast_all(NC_DEC_Y_L1_ADDR, kQLeadL1, m_out * 2048u, false);
                        erisc_all_gather_lead_wait(seq_m, t0_m);
                        q_mcast_done = true;
                    } else {
                        erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, sp_ag_stride, sp_ag_stride);
                    }
                    bool any_ovf = false;
                    for (uint32_t cr = 0u; cr < c.num_chips && !any_ovf; ++cr) {
                        for (uint32_t au = 0u; au < n_act_u; ++au) {
                            if (u_sparse[au] &&
                                *(const uint32_t *)(NC_DEC_Y_L1_ADDR + cr * sp_ag_stride + sp_u_off[au] + 8u) != 0u) {
                                any_ovf = true;
                                break;
                            }
                        }
                    }
                    if (!any_ovf) {
                        *(volatile uint32_t *)NC_DEC_DSA_MASK_MODE_ADDR = 1u;
                        FENCE();
                        noc0_mcast_all(kMaskAllL1, NC_DEC_Y_L1_ADDR, sp_total_b, true);
                        noc0_mcast_all(NC_DEC_DSA_MASK_MODE_ADDR, NC_DEC_DSA_MASK_MODE_ADDR, 16u, false);
                        if (!q_mcast_done) {
                            mcast_q_after_mask();
                        }
                    } else if (mask_in_l1) {
                        // Overflow fallback (L1 dense+bm): preserve dense_stage via kMaskAllL1 scratch -> AG -> mcast!
                        const uint32_t nw = local_dense_b >> 2;
                        gdp_copy_u32(kMaskAllL1, dense_stage, nw);
                        gdp_copy_u32(NC_DEC_Y_L1_ADDR + c.chip_rank * mask_ag_stride, kMaskAllL1, nw);
                        FENCE();
                        erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, mask_ag_stride, mask_ag_stride);
                        *(volatile uint32_t *)NC_DEC_DSA_MASK_MODE_ADDR = 0u;
                        FENCE();
                        noc0_mcast_all(kMaskAllL1, NC_DEC_Y_L1_ADDR, raw_mask_b, true);
                        noc0_mcast_all(NC_DEC_DSA_MASK_MODE_ADDR, NC_DEC_DSA_MASK_MODE_ADDR, 16u, false);
                        if (!q_mcast_done) {
                            mcast_q_after_mask();
                        }
                    } else {
                        // Overflow fallback (DRAM spill): write dense_stage -> DRAM ch0 -> spill_mask_dram()!
                        noc1_write_sync(c.dram_noc1[0], mask_dram + c.chip_rank * mask_ag_stride, dense_stage,
                                        local_dense_b, 0u);
                        *(volatile uint32_t *)NC_DEC_DSA_MASK_MODE_ADDR = 2u;
                        FENCE();
                        noc0_mcast_all(NC_DEC_DSA_MASK_MODE_ADDR, NC_DEC_DSA_MASK_MODE_ADDR, 16u, false);
                        spill_mask_dram(q_mcast_done);
                    }
                } else if (mask_in_l1) {
                    // Only reachable when !qkv_in_l1 (large-context DRAM QKV fallback).
                    if (stage_6c_in_cand) {
                        if (c.num_chips > 1u) {
                            uint32_t t0_m = 0u;
                            const uint32_t seq_m = erisc_all_gather_lead_src_start(
                                kCandStageL1, NC_DEC_Y_L1_ADDR, mask_ag_stride, mask_ag_stride, t0_m);
                            noc0_write_sync(g_my_noc0, NC_DEC_Y_L1_ADDR + c.chip_rank * mask_ag_stride, kCandStageL1,
                                            local_dense_b);
                            erisc_all_gather_lead_wait(seq_m, t0_m);
                        } else {
                            noc0_write_sync(g_my_noc0, NC_DEC_Y_L1_ADDR, kCandStageL1, local_dense_b);
                        }
                    } else {
                        erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, mask_ag_stride, mask_ag_stride);
                    }
                    noc0_mcast_all(kMaskAllL1, NC_DEC_Y_L1_ADDR, raw_mask_b, true);
                    mcast_q_after_mask();
                } else {
                    spill_mask_dram(false);
                }
                }
                mcast_release();
            }
            if (try_compact) {
                mask_mode = *(const volatile uint32_t *)NC_DEC_DSA_MASK_MODE_ADDR;
            }
            nc_prof_add(rank, 22u, wall_clock() - t_d1c);
        } else {
            if (rank == 0u) {
                if (split_qkv_l1) {
                    noc0_mcast_all(NC_DEC_Y_L1_ADDR, kQLeadL1, m_out * 2048u, false);
                } else if (qkv_in_l1) {
                    noc0_mcast_all(NC_DEC_Y_L1_ADDR, kQkvLeadL1, m_rows * 3072u, false);
                } else {
                    dsa_read_q_from_dram(qkv_dram, eff_orig, m_out, NC_DEC_Y_L1_ADDR, 0u);
                    noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, m_out * 2048u, false);
                }
            }
            sync_chip();
        }

        // ----------------------------------------------------------------
        // Step 6d: Zero-Barrier Proportional Water-Filling Resident-Dst Sparse MQA + Pre-Issued KV Pipeline!
        nc_prof_add(rank, 4u, wall_clock() - t_d1);
        const uint32_t t_d2 = wall_clock();
        const bool prof_6d = (cmd.op == NC_OP_MTP_STEP);
        // ----------------------------------------------------------------
        // Compute active block count per user from piggybacked 4-chip mask headers/trailers (ZERO extra sync!).
        const bool used_compact = (any_sparse && mask_mode == 1u);
        const bool used_l1_dense = (any_sparse && mask_mode == 0u);
        uint32_t u_act_blks[NC_MAX_BATCH]{};
        for (uint32_t au = 0u; au < n_act_u; ++au) {
            if (any_sparse && u_sparse[au]) {
                uint32_t sum_a = 0u;
                const uint32_t ntok_a = u_ntok[au];
                for (uint32_t cr = 0u; cr < c.num_chips; ++cr) {
                    uint32_t c_cnt = 0u;
                    if (used_compact) {
                        c_cnt = *(const uint32_t *)(kMaskAllL1 + cr * sp_ag_stride + sp_u_off[au] + 12u);
                    } else if (n_act_u > 1u && used_l1_dense && ntok_a > 1u) {
                        const uint32_t bm_w = (u_qsz[au] + 31u) >> 5;
                        bool all_sp_a = (bm_w <= 32u);
                        for (uint32_t q = 0u; q < ntok_a && all_sp_a; ++q) {
                            if (eff_pos[u_toks[au][q]] + 1u <= NC_DSA_TOPK) {
                                all_sp_a = false;
                            }
                        }
                        if (all_sp_a) {
                            const uint32_t chip_base = kMaskAllL1 + cr * mask_ag_stride;
                            const uint32_t *bm_p[4]{};
                            for (uint32_t q = 0u; q < ntok_a; ++q) {
                                bm_p[q] = (const uint32_t *)(chip_base + u_toks[au][q] * tok_slot_b + bm_off_b);
                            }
                            for (uint32_t wi = 0u; wi < bm_w; ++wi) {
                                uint32_t u_w = bm_p[0][wi] | bm_p[1][wi];
                                if (ntok_a >= 3u) {
                                    u_w |= bm_p[2][wi];
                                }
                                if (ntok_a >= 4u) {
                                    u_w |= bm_p[3][wi];
                                }
                                c_cnt += uint32_t(__builtin_popcount(u_w));
                            }
                        } else {
                            c_cnt = u_qsz[au];
                        }
                    } else {
                        for (uint32_t q = 0u; q < ntok_a; ++q) {
                            const uint32_t m = u_toks[au][q];
                            const uint32_t v =
                                used_l1_dense
                                    ? *(const uint32_t *)(kMaskAllL1 + cr * mask_ag_stride + m * tok_slot_b + tr_off_b)
                                    : *(const uint32_t *)(kMaskAllL1 + (cr * 32u + m) * 4u);
                            if (v > c_cnt) {
                                c_cnt = v;
                            }
                        }
                    }
                    sum_a += c_cnt;
                }
                u_act_blks[au] = (sum_a > 0u) ? sum_a : 1u;
            } else {
                u_act_blks[au] = (u_nblks[au] > 0u) ? u_nblks[au] : 1u;
            }
        }

        // O(n_act_u) proportional water-filling core allocation for n_act_u > 1 (~1 us vs 24 us greedy 112-div loop!),
        // weighting BF16 tail blocks by +3 effective BFP8 units, capped at <= 32/user for Step 6e sfpu_merge_range!
        uint32_t mqa_nc_u[NC_MAX_BATCH]{};
        uint32_t mqa_c0[NC_MAX_BATCH]{};
        if (n_act_u > 1u && all_pt_in_l1 && nc >= n_act_u) {
            uint32_t u_wt[NC_MAX_BATCH]{};
            uint32_t sum_wt = 0u;
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                const uint32_t cb_au = committed_blks[act_u[au] * 4u];
                const uint32_t tail_toks =
                    (cb_au < u_nblks[au]) ? ((eff_pos[u_toks[au][0]] + 1u) - (cb_au << 4)) : 0u;
                const uint32_t tail_bonus = (tail_toks > 0u) ? (1u + (tail_toks >> 3)) : 0u;
                u_wt[au] = u_act_blks[au] + tail_bonus;
                sum_wt += u_wt[au];
            }
            uint32_t assigned = 0u;
            uint32_t cur_load[NC_MAX_BATCH]{};
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                uint32_t g = (u_wt[au] * nc) / sum_wt;
                if (g < 1u) {
                    g = 1u;
                }
                if (g > 32u) {
                    g = 32u;
                }
                if (g > u_act_blks[au]) {
                    g = u_act_blks[au];
                }
                mqa_nc_u[au] = g;
                cur_load[au] = (u_wt[au] + g - 1u) / g;
                assigned += g;
            }
            while (assigned > nc) {
                uint32_t best_au = NC_MAX_BATCH;
                uint32_t best_load = 0xFFFFFFFFu;
                for (uint32_t au = 0u; au < n_act_u; ++au) {
                    if (mqa_nc_u[au] <= 1u) {
                        continue;
                    }
                    const uint32_t next_l = (u_wt[au] + mqa_nc_u[au] - 2u) / (mqa_nc_u[au] - 1u);
                    if (next_l < best_load) {
                        best_load = next_l;
                        best_au = au;
                    }
                }
                if (best_au >= n_act_u) {
                    break;
                }
                --mqa_nc_u[best_au];
                cur_load[best_au] = best_load;
                --assigned;
            }
            while (assigned < nc) {
                uint32_t best_au = NC_MAX_BATCH;
                uint32_t best_load = 0u;
                for (uint32_t au = 0u; au < n_act_u; ++au) {
                    if (mqa_nc_u[au] >= 32u || mqa_nc_u[au] >= u_act_blks[au] || cur_load[au] <= 1u) {
                        continue;
                    }
                    if (cur_load[au] > best_load ||
                        (cur_load[au] == best_load && best_au < NC_MAX_BATCH && u_wt[au] > u_wt[best_au])) {
                        best_load = cur_load[au];
                        best_au = au;
                    }
                }
                if (best_au >= n_act_u) {
                    break;
                }
                ++mqa_nc_u[best_au];
                cur_load[best_au] = (u_wt[best_au] + mqa_nc_u[best_au] - 1u) / mqa_nc_u[best_au];
                ++assigned;
            }
            uint32_t off = 0u;
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                mqa_c0[au] = off;
                off += mqa_nc_u[au];
            }
        } else {
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                uint32_t cap = (n_act_u == 1u) ? nc : 16u;
                if (cap > u_nblks[au]) {
                    cap = u_nblks[au];
                }
                if (cap == 0u) {
                    cap = 1u;
                }
                const uint32_t unc = u_c1[au] - u_c0[au];
                mqa_nc_u[au] = (unc > cap) ? cap : unc;
                mqa_c0[au] = u_c0[au];
            }
        }

        uint32_t mqa_au = 0u;
        uint32_t mqa_lr = 0u;
        bool mqa_active = false;
        for (uint32_t au = 0u; au < n_act_u; ++au) {
            if (rank >= mqa_c0[au] && rank < mqa_c0[au] + mqa_nc_u[au]) {
                mqa_au = au;
                mqa_lr = rank - mqa_c0[au];
                mqa_active = true;
                break;
            }
        }

        constexpr uint32_t kPartHeadB = 1088u;                       // 64B header (m, l) + 1024B Acc[256]
        constexpr uint32_t kPartL1 = NC_DEC_SCRATCH_ADDR;            // 0x0E4000: <= 16 * 1088 B = 17,408 B
        constexpr uint32_t kPart2L1 = NC_DEC_SCRATCH_ADDR + 0x8000u; // 0x0EC000: Stage-1 reduced partial (1,088 B)

        if (mqa_active) {
            const uint32_t mqa_u = act_u[mqa_au];
            const uint32_t mqa_ru = u_ntok[mqa_au];
            const uint32_t mqa_nc = mqa_nc_u[mqa_au];
            const uint32_t mqa_ngrp = (mqa_ru <= 2u) ? 1u : 2u;
            const uint32_t mqa_comm_b = committed_blks[mqa_u * 4u];
            const uint32_t mqa_nb_u = u_nblks[mqa_au];
            const uint32_t mqa_qsz = u_qsz[mqa_au];
            const uint32_t scan_comm_b = (mqa_comm_b < mqa_nb_u) ? mqa_comm_b : mqa_nb_u;
            if (!all_pt_in_l1 && mqa_au != my_au) {
                dsa_read_pt_rows_dram(c.page_table_addr, &mqa_u, 1u, pt_bytes, kPtRowL1, max_pt_read_b, rank & 3u);
                FENCE();
            }
            const auto *mqa_pt_row =
                (const uint32_t *)(all_pt_in_l1 ? (kPtRowL1 + mqa_au * max_pt_read_b) : (uintptr_t)pt_row);
            const auto mqa_tail_dram_for_blk = [&](uint32_t blk) -> uint32_t {
                if (cmd.user_commit_state[mqa_u]) {
                    return ld.state_aux_addr + mqa_u * ld.state_aux_stride;
                }
                const uint32_t slot = (blk == mqa_comm_b) ? (mqa_u + NC_MAX_BATCH) : (mqa_u + 2u * NC_MAX_BATCH);
                return ld.state_aux_addr + slot * ld.state_aux_stride;
            };
            const auto q_src_addr_for_m = [&](uint32_t m) -> uint32_t {
                if (split_qkv_l1) {
                    return ((rank == 0u) ? kQLeadL1 : NC_DEC_Y_L1_ADDR) + m * 32u;
                }
                if (qkv_in_l1) {
                    return ((rank == 0u) ? kQkvLeadL1 : NC_DEC_Y_L1_ADDR) + uint32_t(eff_orig[m]) * 3072u;
                }
                return NC_DEC_Y_L1_ADDR + m * 2048u;
            };
            const uint32_t q_src_stride_u32 = split_qkv_l1 ? (m_out * 8u) : 8u;
            const auto raw_mask_at = [&](uint32_t m, uint32_t blk) -> uint16_t {
                const uint32_t cr = blk / mqa_qsz;
                const uint32_t lidx = blk - cr * mqa_qsz;
                const uint32_t aligned_off = (lidx & ~31u) * 2u;
                noc0_read_sync(c.dram_noc0[0], mask_dram + cr * mask_ag_stride + m * tok_slot_b + aligned_off,
                               kMaskAllL1, 64u);
                return ((const uint16_t *)kMaskAllL1)[lidx & 31u];
            };

            // Fast 4-chip mask gather:
            //   - Compact L1 (mask_mode==1, >=64K ctx): O(my_mqa_blks) direct-indexed (< 0.5 us @ 128K!)
            //   - Dense+Bitmap L1 (mask_mode==0): 2-level bitmap + hardware Zbb cpop/ctz (< 0.3 us @ 8K, < 1.9 us @ 128K!)
            //   - Dense O(1) arithmetic when nav <= NC_DSA_TOPK; chunked DRAM fallback ONLY on cold mask_mode==2!
            constexpr uint32_t kMaskChunkBlks = 8192u;
            auto *my_act_blks = (uint32_t *)kMyScoresL1;
            auto *my_act_masks = (uint16_t *)(kMyScoresL1 + 0x10000u);
            uint32_t my_mqa_blks = 0u;

            if (mqa_ru == 1u) {
                const uint32_t m = u_toks[mqa_au][0];
                const uint32_t nav = eff_pos[m] + 1u;
                const bool is_sp = (nav > NC_DSA_TOPK);
                const bool has_tail_offload =
                    ((is_sp || (is_mtp && n_act_u > 1u)) && mqa_nc >= 2u && scan_comm_b < mqa_nb_u);
                const uint32_t n_tail = has_tail_offload ? (mqa_nb_u - scan_comm_b) : 0u;
                const uint32_t n_t_cores = (n_tail >= 2u && mqa_nc >= 3u) ? 2u : 1u;

                if (is_sp && (used_compact || used_l1_dense)) {
                    if (used_compact) {
                        my_mqa_blks = nc_dsa_util::dsa_scan_compact_user(
                            (const uint8_t *)kMaskAllL1, sp_ag_stride, sp_u_off[mqa_au], sp_cap, c.num_chips, mqa_qsz,
                            mqa_nb_u, scan_comm_b, 1u, mqa_lr, mqa_nc, has_tail_offload, n_t_cores, my_act_blks,
                            my_act_masks);
                    } else {
                        const uint32_t tok_q0[1] = {m};
                        my_mqa_blks = nc_dsa_util::dsa_scan_dense_bm(
                            (const uint8_t *)kMaskAllL1, mask_ag_stride, tok_slot_b, bm_off_b, tok_q0, c.num_chips,
                            mqa_qsz, mqa_nb_u, scan_comm_b, 1u, mqa_lr, mqa_nc, has_tail_offload, n_t_cores,
                            my_act_blks, my_act_masks);
                    }
                } else {
                    uint32_t n_other = mqa_nc;
                    uint32_t c_bonus = 0u;
                    uint32_t next_c = mqa_lr;
                    uint32_t cidx = 0u;
                    if (has_tail_offload) {
                        if (mqa_lr < n_t_cores) {
                            const uint32_t tb_beg = scan_comm_b + mqa_lr;
                            const uint32_t tb_end = (mqa_lr + 1u < n_t_cores) ? (tb_beg + 1u) : mqa_nb_u;
                            for (uint32_t blk = tb_beg; blk < tb_end; ++blk) {
                                uint16_t mk = 0u;
                                const uint32_t j0 = blk << 4;
                                if (j0 < nav) {
                                    if (is_sp) {
                                        mk = raw_mask_at(m, blk);
                                    } else {
                                        const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                                        mk = uint16_t((1u << cnt) - 1u);
                                    }
                                }
                                if (mk != 0u) {
                                    my_act_blks[my_mqa_blks] = blk;
                                    my_act_masks[my_mqa_blks * 4u] = mk;
                                    ++my_mqa_blks;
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
                    if (is_sp) {
                        // Cold DRAM-spill fallback (mask_mode == 2)
                        auto scan_dram_r1 = [&]() __attribute__((noinline, optimize("Os"))) {
                            for (uint32_t cr = 0u; cr < c.num_chips; ++cr) {
                                const uint32_t cb0 = cr * mqa_qsz;
                                if (cb0 >= scan_comm_b) {
                                    break;
                                }
                                const uint32_t cb1 = (cb0 + mqa_qsz < scan_comm_b) ? (cb0 + mqa_qsz) : scan_comm_b;
                                for (uint32_t off = 0u; off < (cb1 - cb0); off += kMaskChunkBlks) {
                                    const uint32_t b0 = cb0 + off;
                                    const uint32_t ch_len = ((cb1 - b0) < kMaskChunkBlks) ? (cb1 - b0) : kMaskChunkBlks;
                                    const uint32_t rb = ((ch_len * 2u) + 15u) & ~15u;
                                    noc0_read_sync(c.dram_noc0[0],
                                                   mask_dram + cr * mask_ag_stride + m * tok_slot_b + off * 2u,
                                                   kMaskAllL1, rb);
                                    const auto *mrow = (const uint16_t *)kMaskAllL1;
                                    for (uint32_t i = 0u; i < ch_len; ++i) {
                                        const uint16_t mk = mrow[i];
                                        if (mk != 0u) {
                                            if (cidx == next_c) {
                                                my_act_blks[my_mqa_blks] = b0 + i;
                                                my_act_masks[my_mqa_blks * 4u] = mk;
                                                ++my_mqa_blks;
                                                advance_c();
                                            }
                                            ++cidx;
                                        }
                                    }
                                }
                            }
                        };
                        scan_dram_r1();
                    } else {
                        const uint32_t full_comm = ((nav >> 4) < scan_comm_b) ? (nav >> 4) : scan_comm_b;
                        while (next_c < full_comm) {
                            my_act_blks[my_mqa_blks] = next_c;
                            my_act_masks[my_mqa_blks * 4u] = 0xFFFFu;
                            ++my_mqa_blks;
                            advance_c();
                        }
                        cidx = full_comm;
                        const uint32_t rem_t = nav & 15u;
                        if (full_comm < scan_comm_b && rem_t != 0u) {
                            if (cidx == next_c) {
                                my_act_blks[my_mqa_blks] = full_comm;
                                my_act_masks[my_mqa_blks * 4u] = uint16_t((1u << rem_t) - 1u);
                                ++my_mqa_blks;
                                advance_c();
                            }
                            ++cidx;
                        }
                    }
                    if (!has_tail_offload) {
                        for (uint32_t blk = scan_comm_b; blk < mqa_nb_u; ++blk) {
                            uint16_t mk = 0u;
                            const uint32_t j0 = blk << 4;
                            if (j0 < nav) {
                                if (is_sp) {
                                    mk = raw_mask_at(m, blk);
                                } else {
                                    const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                                    mk = uint16_t((1u << cnt) - 1u);
                                }
                            }
                            if (mk != 0u) {
                                if (cidx == next_c) {
                                    my_act_blks[my_mqa_blks] = blk;
                                    my_act_masks[my_mqa_blks * 4u] = mk;
                                    ++my_mqa_blks;
                                    advance_c();
                                }
                                ++cidx;
                            }
                        }
                    }
                }
            } else {
                uint32_t nav_q[4]{};
                uint32_t tok_q[4]{};
                for (uint32_t q = 0u; q < mqa_ru; ++q) {
                    const uint32_t m = u_toks[mqa_au][q];
                    tok_q[q] = m;
                    nav_q[q] = eff_pos[m] + 1u;
                }
                uint32_t min_nav = nav_q[0];
                uint32_t max_nav = nav_q[0];
                for (uint32_t q = 1u; q < mqa_ru; ++q) {
                    if (nav_q[q] < min_nav) {
                        min_nav = nav_q[q];
                    }
                    if (nav_q[q] > max_nav) {
                        max_nav = nav_q[q];
                    }
                }
                const bool all_sparse = (min_nav > NC_DSA_TOPK);
                const bool all_dense = (max_nav <= NC_DSA_TOPK);
                const uint32_t fast_comm_b = ((min_nav >> 4) < scan_comm_b) ? (min_nav >> 4) : scan_comm_b;
                const bool has_tail_offload = (all_sparse && mqa_nc >= 2u && scan_comm_b < mqa_nb_u);
                const uint32_t n_tail = has_tail_offload ? (mqa_nb_u - scan_comm_b) : 0u;
                const uint32_t n_t_cores = (n_tail >= 2u && mqa_nc >= 3u) ? 2u : 1u;

                if (!all_dense && (used_compact || used_l1_dense)) {
                    if (used_compact) {
                        my_mqa_blks = nc_dsa_util::dsa_scan_compact_user(
                            (const uint8_t *)kMaskAllL1, sp_ag_stride, sp_u_off[mqa_au], sp_cap, c.num_chips, mqa_qsz,
                            mqa_nb_u, scan_comm_b, mqa_ru, mqa_lr, mqa_nc, has_tail_offload, n_t_cores, my_act_blks,
                            my_act_masks);
                    } else {
                        my_mqa_blks = nc_dsa_util::dsa_scan_dense_bm(
                            (const uint8_t *)kMaskAllL1, mask_ag_stride, tok_slot_b, bm_off_b, tok_q, c.num_chips,
                            mqa_qsz, mqa_nb_u, scan_comm_b, mqa_ru, mqa_lr, mqa_nc, has_tail_offload, n_t_cores,
                            my_act_blks, my_act_masks);
                    }
                } else {
                    uint32_t n_other = mqa_nc;
                    uint32_t c_bonus = 0u;
                    uint32_t next_c = mqa_lr;
                    uint32_t cidx = 0u;
                    if (has_tail_offload) {
                        if (mqa_lr < n_t_cores) {
                            const uint32_t tb_beg = scan_comm_b + mqa_lr;
                            const uint32_t tb_end = (mqa_lr + 1u < n_t_cores) ? (tb_beg + 1u) : mqa_nb_u;
                            for (uint32_t blk = tb_beg; blk < tb_end; ++blk) {
                                const uint32_t j0 = blk << 4;
                                uint16_t bm[4]{0u, 0u, 0u, 0u};
                                uint32_t any_bit = 0u;
                                for (uint32_t q = 0u; q < mqa_ru; ++q) {
                                    if (j0 < nav_q[q]) {
                                        const uint16_t mk = raw_mask_at(tok_q[q], blk);
                                        bm[q] = mk;
                                        any_bit |= mk;
                                    }
                                }
                                if (any_bit != 0u) {
                                    my_act_blks[my_mqa_blks] = blk;
                                    uint16_t *dm = my_act_masks + my_mqa_blks * 4u;
                                    dm[0] = bm[0];
                                    dm[1] = bm[1];
                                    dm[2] = bm[2];
                                    dm[3] = bm[3];
                                    ++my_mqa_blks;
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
                    if (all_dense) {
                        const uint16_t m2 = (mqa_ru >= 3u) ? 0xFFFFu : 0u;
                        const uint16_t m3 = (mqa_ru == 4u) ? 0xFFFFu : 0u;
                        while (next_c < fast_comm_b) {
                            my_act_blks[my_mqa_blks] = next_c;
                            uint16_t *dm = my_act_masks + my_mqa_blks * 4u;
                            dm[0] = 0xFFFFu;
                            dm[1] = 0xFFFFu;
                            dm[2] = m2;
                            dm[3] = m3;
                            ++my_mqa_blks;
                            advance_c();
                        }
                        cidx = fast_comm_b;
                    } else {
                        // Cold DRAM-spill fallback (mask_mode == 2, sparse or mixed dense+sparse)
                        auto scan_dram_rm = [&]() __attribute__((noinline, optimize("Os"))) {
                            for (uint32_t cr = 0u; cr < c.num_chips; ++cr) {
                                const uint32_t cb0 = cr * mqa_qsz;
                                if (cb0 >= fast_comm_b) {
                                    break;
                                }
                                const uint32_t cb1 = (cb0 + mqa_qsz < fast_comm_b) ? (cb0 + mqa_qsz) : fast_comm_b;
                                for (uint32_t off = 0u; off < (cb1 - cb0); off += kMaskChunkBlks) {
                                    const uint32_t b0 = cb0 + off;
                                    const uint32_t ch_len = ((cb1 - b0) < kMaskChunkBlks) ? (cb1 - b0) : kMaskChunkBlks;
                                    const uint16_t *mrow_p[4]{};
                                    const uint32_t ch_b = ((ch_len * 2u) + 63u) & ~63u;
                                    for (uint32_t q = 0u; q < mqa_ru; ++q) {
                                        if (nav_q[q] <= NC_DSA_TOPK) {
                                            continue;
                                        }
                                        const uint32_t dst_l1 = kMaskAllL1 + q * ch_b;
                                        noc0_read_sync(c.dram_noc0[0],
                                                       mask_dram + cr * mask_ag_stride + tok_q[q] * tok_slot_b +
                                                           off * 2u,
                                                       dst_l1, ch_b);
                                        mrow_p[q] = (const uint16_t *)dst_l1;
                                    }
                                    for (uint32_t i = 0u; i < ch_len; ++i) {
                                        uint16_t bm[4]{0u, 0u, 0u, 0u};
                                        uint32_t any_bit = 0u;
                                        for (uint32_t q = 0u; q < mqa_ru; ++q) {
                                            const uint16_t mk = (nav_q[q] > NC_DSA_TOPK) ? mrow_p[q][i] : 0xFFFFu;
                                            bm[q] = mk;
                                            any_bit |= mk;
                                        }
                                        if (any_bit != 0u) {
                                            if (cidx == next_c) {
                                                my_act_blks[my_mqa_blks] = b0 + i;
                                                uint16_t *dm = my_act_masks + my_mqa_blks * 4u;
                                                dm[0] = bm[0];
                                                dm[1] = bm[1];
                                                dm[2] = bm[2];
                                                dm[3] = bm[3];
                                                ++my_mqa_blks;
                                                advance_c();
                                            }
                                            ++cidx;
                                        }
                                    }
                                }
                            }
                        };
                        scan_dram_rm();
                    }

                    // Remaining committed partial blocks [fast_comm_b .. scan_comm_b) + tail blocks (if !has_tail_offload)
                    const uint32_t rem_end = has_tail_offload ? scan_comm_b : mqa_nb_u;
                    for (uint32_t blk = fast_comm_b; blk < rem_end; ++blk) {
                        const uint32_t j0 = blk << 4;
                        uint16_t bm[4]{0u, 0u, 0u, 0u};
                        uint32_t any_bit = 0u;
                        for (uint32_t q = 0u; q < mqa_ru; ++q) {
                            const uint32_t nav = nav_q[q];
                            uint16_t mk = 0u;
                            if (j0 < nav) {
                                if (nav > NC_DSA_TOPK) {
                                    mk = raw_mask_at(tok_q[q], blk);
                                } else {
                                    const uint32_t cnt = (j0 + 16u <= nav) ? 16u : (nav - j0);
                                    mk = uint16_t((1u << cnt) - 1u);
                                }
                            }
                            bm[q] = mk;
                            any_bit |= mk;
                        }
                        if (any_bit != 0u) {
                            if (cidx == next_c) {
                                my_act_blks[my_mqa_blks] = blk;
                                uint16_t *dm = my_act_masks + my_mqa_blks * 4u;
                                dm[0] = bm[0];
                                dm[1] = bm[1];
                                dm[2] = bm[2];
                                dm[3] = bm[3];
                                ++my_mqa_blks;
                                advance_c();
                            }
                            ++cidx;
                        }
                    }
                }
            }

            const uint32_t t_6d_sc = wall_clock();
            if (prof_6d) {
                nc_prof_add(rank, 0u, t_6d_sc - t_d2);
            }

            if (my_mqa_blks > 0u) {
                uint32_t q_addrs[4]{};
                for (uint32_t q = 0u; q < mqa_ru; ++q) {
                    q_addrs[q] = q_src_addr_for_m(u_toks[mqa_au][q]);
                }

                const bool half_rows = (mqa_ngrp == 1u && mqa_ru == 1u);
                const bool q_interleaved = (mqa_ngrp == 2u);
                volatile NcTensixOpDesc &d = dsa_op_desc();
                const uint32_t vc = rank & 3u;
                uint32_t issued = 0u, landed = 0u;
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                uint32_t rd_tgt[4]{};
                bool pre_tail = false;
                uint32_t pre_tail_trd = 0u;
                uint32_t pre_tail_n_act_rows = 16u;

                auto run_tile_q = [&]() __attribute__((noinline, optimize("Os"))) {
                    if (mqa_ru >= 2u) {
                        auto &td = *(nc_dsa_util::NcDsa5RDesc *)NC_DEC_DSA5R_DESC_ADDR;
                        for (uint32_t q = 0u; q < mqa_ru; ++q) {
                            td.lo[q] = q_addrs[q];
                        }
                        td.ru = mqa_ru;
                        td.mode = (q_interleaved ? 1u : 0u) | (q_src_stride_u32 << 1);
                        td.out_l1 = kQTiledL1;
                        FENCE();
                        volatile NcDecMailbox &tm = mb();
                        const uint32_t tseq = ++g_worker_seq;
                        tm.cmd = NC_WCMD_DSA_TILE_Q;
                        FENCE();
                        tm.go = tseq;
                        FENCE();
                        nc_dsa_util::tile_q_bf16_ptrs_slice(q_addrs, mqa_ru, q_interleaved, (uint16_t *)kQTiledL1, 3u,
                                                            4u, q_src_stride_u32);
                        for (uint32_t r = 1u; r <= 4u; ++r) {
                            while (tm.done[r] != tseq) {
                                FENCE();
                            }
                        }
                    } else {
                        nc_dsa_util::tile_q_bf16_ptrs_slice(q_addrs, 1u, false, (uint16_t *)kQTiledL1, 0u, 1u,
                                                            q_src_stride_u32);
                    }
                };
                auto write_v2_mask_and_flags = [&](uint32_t slot, const uint16_t *bm, uint32_t is_bf16) {
                    bool all_full = true;
                    for (uint32_t q = 0u; q < mqa_ru; ++q) {
                        if (bm[q] != 0xFFFFu) {
                            all_full = false;
                        }
                    }
                    uint32_t rg_mask = 0u;
                    const uint32_t m0 = uint32_t(bm[0]);
                    const uint32_t m1 = (mqa_ru > 1u) ? uint32_t(bm[1]) : 0u;
                    const uint32_t m2 = (mqa_ru > 2u) ? uint32_t(bm[2]) : 0u;
                    const uint32_t m3 = (mqa_ru > 3u) ? uint32_t(bm[3]) : 0u;
                    if ((m0 | m1) != 0u) {
                        rg_mask |= 1u;
                    }
                    if (mqa_ngrp == 2u && (m2 | m3) != 0u) {
                        rg_mask |= 2u;
                    }
                    if (!all_full) {
                        auto *mp = (uint32_t *)(kKvRingL1 + slot * 18432u + 16384u);
                        mp[0] = m0 | (m1 << 16);
                        mp[1] = m2 | (m3 << 16);
                    }
                    d.slot_flags[slot] = is_bf16 | (all_full ? 0u : 2u) | (rg_mask << 2);
                };
                auto fill_slot_mask = [&](uint32_t p) { write_v2_mask_and_flags(p & 3u, my_act_masks + p * 4u, 0u); };

                auto issue_bfp8_slot = [&](uint32_t idx) __attribute__((noinline, optimize("Os"))) {
                    const uint32_t blk = my_act_blks[idx];
                    const uint32_t slot = idx & 3u;
                    const uint32_t saddr = kKvRingL1 + slot * 18432u;
                    const uint32_t page_id = mqa_pt_row[blk >> 4];
                    const uint32_t bip = blk & 15u;
                    const uint32_t addr =
                        ld.state_primary_addr + page_id * ld.state_primary_stride + (bip >> 3) * NC_DSA_BLK_BYTES;
                    noc0_read_chunked(c.dram_noc0[bip & 7u], addr, saddr, 8704u, slot, vc, rd_issued);
                    rd_tgt[slot] = rd_issued;
                };

                // Pre-issue initial async NOC0 KV reads BEFORE zero-copy 4-RISC tile_q (safe for ALL mqa_ru since
                // kTailTmpL1 is untouched by tile_q!) so tile_q is 100% hidden behind DRAM RTT!
                if (my_act_blks[0] < mqa_comm_b) {
                    const uint32_t pre_n = (my_mqa_blks < 4u) ? my_mqa_blks : 4u;
                    while (issued < pre_n && my_act_blks[issued] < mqa_comm_b) {
                        issue_bfp8_slot(issued++);
                    }
                    run_tile_q();
                    fill_slot_mask(0u);
                } else {
                    const uint32_t blk = my_act_blks[0];
                    uint32_t any_bm = 0u;
                    for (uint32_t q = 0u; q < mqa_ru; ++q) {
                        any_bm |= my_act_masks[q];
                    }
                    pre_tail_n_act_rows = (any_bm != 0u) ? (32u - uint32_t(__builtin_clz(any_bm))) : 16u;
                    const uint32_t tdram = mqa_tail_dram_for_blk(blk);
                    const uint32_t kv_bytes = pre_tail_n_act_rows * 512u;
                    pre_tail_trd = PHYS_RD32(kNoc0RdResp);
                    noc0_read_chunked(c.dram_noc0[0], tdram, kTailTmpL1, kv_bytes, 4u, vc, pre_tail_trd);
                    noc0_read_chunked(c.dram_noc0[0], tdram + 8192u, kTailTmpL1 + 8192u, kv_bytes, 5u, vc,
                                      pre_tail_trd);
                    run_tile_q();
                    pre_tail = true;
                }

                FENCE();
                const uint32_t t_6d_q = wall_clock();
                if (prof_6d) {
                    nc_prof_add(rank, 1u, t_6d_q - t_6d_sc);
                }

                if (pre_tail) {
                    dec_wait_noc0(pre_tail_trd, 0x30u);
                    FENCE();
                    rd_issued = PHYS_RD32(kNoc0RdResp);
                    // 5-RISC parallel BF16 K+V repack while all 4 worker RISCs are 100% idle BEFORE MQA launch!
                    volatile NcDecMailbox &rm = mb();
                    const uint32_t rseq = ++g_worker_seq;
                    rm.cmd = NC_WCMD_REPACK_TAIL_BF16;
                    rm.x_l1_base = kTailTmpL1;
                    rm.dst_dram_base = kKvRingL1;
                    rm.m_rows = pre_tail_n_act_rows;
                    FENCE();
                    rm.go = rseq;
                    FENCE();
                    nc_dsa_util::repack_bf16_kv_slice((const uint16_t *)kTailTmpL1, (uint16_t *)kKvRingL1,
                                                      pre_tail_n_act_rows, 4u, 5u);
                    for (uint32_t r = 1u; r <= 4u; ++r) {
                        while (rm.done[r] != rseq) {
                            FENCE();
                        }
                    }
                    write_v2_mask_and_flags(0u, my_act_masks, 1u);
                    FENCE();
                    issued = 1u;
                    landed = 1u;
                    // Pre-issue BFP8 blocks 1..3 BEFORE launching MQA so DRAM RTT hides behind block 0!
                    const uint32_t pre_n = (my_mqa_blks < 4u) ? my_mqa_blks : 4u;
                    while (issued < pre_n && my_act_blks[issued] < mqa_comm_b) {
                        issue_bfp8_slot(issued++);
                    }
                }

                d.num_blks = my_mqa_blks;
                d.n_grp = mqa_ngrp;
                d.normalize_bf16 = (half_rows ? 2u : 0u) | (q_interleaved ? 4u : 0u) | 8u | (mqa_ru << 4);
                d.q_l1 = kQTiledL1;
                d.aux_l1 = kAuxL1;
                d.ring_base = kKvRingL1;
                d.ring_stride = 18432u;
                d.mask_off = 16384u;
                d.out_l1 = kMqaOutL1;
                d.part_l1 = kPartL1;
                d.part_rows = mqa_ru * 4u;
                const uint32_t seq = dec_launch_dsa_op(NC_WCMD_DSA_MQA_V2, pre_tail ? 1u : 0u);

                // Fill 2-word bitmasks for pre-issued BFP8 slots 1..issued-1 AFTER MQA launch!
                for (uint32_t p = 1u; p < issued; ++p) {
                    fill_slot_mask(p);
                }
                FENCE();

                while (landed < my_mqa_blks) {
                    while (issued < my_mqa_blks && (issued - landed) < 4u && (issued - d.w_free) < 4u) {
                        const uint32_t blk = my_act_blks[issued];
                        const uint16_t *bm = my_act_masks + issued * 4u;
                        const uint32_t slot = issued & 3u;
                        const uint32_t saddr = kKvRingL1 + slot * 18432u;
                        if (blk < mqa_comm_b) {
                            write_v2_mask_and_flags(slot, bm, 0u); // BFP8
                            issue_bfp8_slot(issued++);
                        } else {
                            uint32_t any_bm = 0u;
                            for (uint32_t q = 0u; q < mqa_ru; ++q) {
                                any_bm |= bm[q];
                            }
                            while (landed < issued) {
                                const uint32_t ls = landed & 3u;
                                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[ls]) >= 0 && noc_id_idle(kNoc0, ls)) {
                                    ++landed;
                                    d.w_ready = landed;
                                    FENCE();
                                }
                            }
                            const uint32_t n_act_rows =
                                (any_bm != 0u) ? (32u - uint32_t(__builtin_clz(any_bm))) : 16u;
                            const uint32_t tdram = mqa_tail_dram_for_blk(blk);
                            const uint32_t kv_bytes = n_act_rows * 512u;
                            uint32_t trd = PHYS_RD32(kNoc0RdResp);
                            noc0_read_chunked(c.dram_noc0[0], tdram, kTailTmpL1, kv_bytes, 4u, vc, trd);
                            noc0_read_chunked(c.dram_noc0[0], tdram + 8192u, kTailTmpL1 + 8192u, kv_bytes, 5u, vc, trd);
                            dec_wait_noc0(trd, 0x30u);
                            FENCE();
                            rd_issued = PHYS_RD32(kNoc0RdResp);
                            nc_dsa_util::repack_bf16_active_rows_to_faces((const uint16_t *)kTailTmpL1, 256u,
                                                                          n_act_rows, (uint16_t *)saddr);
                            nc_dsa_util::repack_bf16_active_rows_to_faces((const uint16_t *)(kTailTmpL1 + 8192u), 256u,
                                                                          n_act_rows, (uint16_t *)(saddr + 8192u));
                            write_v2_mask_and_flags(slot, bm, 1u); // BF16
                            FENCE();
                            ++issued;
                            ++landed;
                            d.w_ready = landed;
                            FENCE();
                        }
                    }
                    while (landed < issued) {
                        const uint32_t ls = landed & 3u;
                        if ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[ls]) < 0 || !noc_id_idle(kNoc0, ls)) {
                            break;
                        }
                        ++landed;
                        d.w_ready = landed;
                        FENCE();
                    }
                }
                // 4-RISC (NCRISC+TRISC0+TRISC2+BRISC) parallel transpose kMqaOutL1 -> kPartL1 as soon as TRISC2 packs!
                const uint32_t op_seq = d.op;
                while (d.pack_done != op_seq) {
                    FENCE();
                }
                FENCE();
                nc_dsa_util::unpack_mqa_out_to_part_slice((const uint32_t *)kMqaOutL1, (uint32_t *)kPartL1,
                                                          mqa_ru * 4u, mqa_ngrp, 3u, 4u);
                dec_wait_dsa_op(seq);
                FENCE();
                if (prof_6d) {
                    nc_prof_add(rank, 2u, wall_clock() - t_6d_q);
                }
            } else {
                // Zero active blocks on this core: mark l = 0 and zero Acc (NaN-free for 3-TRISC weighted SFPU merge!)
                auto *part_base = (uint32_t *)kPartL1;
                const uint32_t neg_big = nc_math::f2u(-1e30f);
                for (uint32_t r = 0u; r < mqa_ru * 4u; ++r) {
                    uint32_t *ph = part_base + r * (kPartHeadB >> 2);
                    ph[0] = neg_big;
                    ph[1] = 0u;
                    dec_zero_u32((uint32_t)(uintptr_t)(ph + 16u), 256u);
                }
                FENCE();
            }
        }
        constexpr uint32_t kMqaS1Flag = NC_DEC_SCALAR_ADDR + 0x700u;  // 16 x 16 B: 16B-aligned Stage-1 arrival flags
        constexpr uint32_t kMqaFlagOne = NC_DEC_SCALAR_ADDR + 0x800u; // 16 B: constant 1u source ((src&15)==(dst&15)==0!)
        static_assert((kMqaS1Flag & 15u) == 0u && (kMqaFlagOne & 15u) == 0u &&
                          kMqaFlagOne + 16u <= NC_DEC_STREAMS_ADDR,
                      "kMqaS1Flag/kMqaFlagOne must be 16B aligned and < NC_DEC_STREAMS_ADDR");
        uint32_t ao_ldr[4]{};
        bool ao_is_ldr = false;
        const uint32_t ao_my_ri = dec_rect_leaders(ao_ldr, ao_is_ldr);
        const uint32_t ao_nr = c.num_rects;
        {
            for (uint32_t i = 0u; i < 16u; ++i) {
                *(volatile uint32_t *)(kMqaS1Flag + i * 16u) = 0u;
            }
            *(volatile uint32_t *)kMqaFlagOne = 1u;
            if (ao_is_ldr && m_out > 1u && (m_out & 7u) != 0u) {
                // Pre-zero padding rows in last 8-row group of NC_DEC_X_ACT_ADDR while waiting for Step 6d stragglers!
                const uint32_t last_g = (m_out - 1u) >> 3;
                const uint32_t r0_pad = m_out & 7u;
                const uint32_t g_base = NC_DEC_X_ACT_ADDR + last_g * 16384u;
                for (uint32_t s = 0u; s < 64u; ++s) {
                    dec_zero_u32(g_base + s * 256u + r0_pad * 32u, (8u - r0_pad) * 8u);
                }
            }
            FENCE();
        }
        const uint32_t t_6d_sy = wall_clock();
        sync_chip();
        const uint32_t t_6d_end = wall_clock();
        if (prof_6d) {
            nc_prof_add(rank, 11u, t_6d_end - t_6d_sy);
        }
        nc_prof_add(rank, 30u, t_6d_end - t_d2);
        const uint32_t t_d2e = wall_clock();

        // ----------------------------------------------------------------
        // Step 6e: 2-Stage Lock-Free 3-TRISC SFPU Weighted FP32 FlashAttention Merge
        //          -> Direct pre-tiled write into ALL `ao_nr` rect leaders' `NC_DEC_X_ACT_ADDR`
        //          -> Atomic arrival + parallel `noc0_mcast_rect` + `rect_epoch_release`
        //          (DELETES `sync_chip()`, `kAttnOLeadL1`, `local_tile_x_5r`, `parallel_tile_lead_to_xact`!)
        // ----------------------------------------------------------------
        const uint32_t ao_ep = ++g_rect_mcast_epoch;
        {
            const uint32_t total_heads = m_out * 4u;
            const uint32_t n_senders = (total_heads < nc) ? total_heads : nc;
            const uint32_t vc = rank & 3u;
            constexpr uint32_t kMergeW0 = kTailTmpL1 + 0xA000u;   // 0x0C6000: 256 B w_bits[0]
            constexpr uint32_t kMergeW1 = kTailTmpL1 + 0xA100u;   // 0x0C6100: 256 B w_bits[1]
            constexpr uint32_t kMergeObf0 = kTailTmpL1 + 0xA400u; // 0x0C6400: 512 B BF16[256] out[0]
            constexpr uint32_t kMergeObf1 = kTailTmpL1 + 0xA600u; // 0x0C6600: 512 B BF16[256] out[1]
            constexpr uint32_t kPipeBuf0 = kKvRingL1;             // 0x0A0000..0x0C6000 (155 KiB, <=135 partials)
            constexpr uint32_t kPipeBuf1 = kTailTmpL1 + 0xB000u;  // 0x0C7000..0x0E4000 (118 KiB, <=103 partials)
            static_assert(kMergeObf1 + 512u <= kPipeBuf1 && kPipeBuf1 + 100u * 1152u <= kPartL1,
                          "Step 6e 2-buf merge buffers must fit below kPartL1");

            const auto launch_sfpu_merge_l1_buf = [&](uint32_t buf_l1, uint32_t cnt, bool final_bf16, uint32_t w_l1,
                                                      uint32_t out_acc_l1, float &gm_out, float &gl_out,
                                                      bool &launched) -> uint32_t {
                if (!dsa_merge_prep_weights_o2(buf_l1, cnt, final_bf16, w_l1, gm_out, gl_out)) {
                    dec_zero_u32(out_acc_l1, final_bf16 ? 128u : 256u);
                    FENCE();
                    launched = false;
                    return 0u;
                }
                volatile NcVecOpDesc &vd = dec_vec_desc();
                vd.mode = final_bf16 ? 4u : 3u;
                vd.n_rows = 16u; // 256 FP32 elements = 4 SFPU blocks!
                vd.count = cnt;
                vd.src0_l1 = buf_l1 + 64u;
                vd.stride0 = 1152u;
                vd.aux_l1 = w_l1;
                vd.out0_l1 = out_acc_l1;
                launched = true;
                return dec_launch_vec_op(NC_WCMD_SFPU_AR_SUM);
            };

            const auto sfpu_merge_l1_buf = [&](uint32_t buf_l1, uint32_t cnt, bool final_bf16, uint32_t out_acc_l1,
                                               float &gm_out, float &gl_out) {
                bool launched = false;
                const uint32_t seq = launch_sfpu_merge_l1_buf(buf_l1, cnt, final_bf16, kMergeW0, out_acc_l1, gm_out,
                                                              gl_out, launched);
                if (launched) {
                    dec_wait_vec_op(seq);
                    FENCE();
                }
            };

            // Read `cnt` L1 partials from `r_base + idx` at `src_off` into contiguous `dst_buf + idx * 1152`
            // with 8-in-flight inter-L1 NOC0 reads (staggered by `rank % cnt`, written in canonical order!).
            const auto pull_partial_range = [&](uint32_t cnt, uint32_t r_base, uint32_t src_off, uint32_t dst_buf)
                                                __attribute__((noinline, optimize("Os"))) {
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                uint32_t iss = 0u, dn = 0u;
                uint32_t iss_off = (cnt > 1u) ? (rank % cnt) : 0u;
                uint32_t tgt[8]{};
                uint8_t is_noc[8]{};
                while (dn < cnt) {
                    while (iss < cnt && (iss - dn) < 8u) {
                        const uint32_t idx = iss_off;
                        if (++iss_off == cnt) {
                            iss_off = 0u;
                        }
                        const uint32_t pr = r_base + idx;
                        const uint32_t sl = iss & 7u;
                        const uint32_t dst_slot = dst_buf + idx * 1152u;
                        if (pr != rank) {
                            noc0_read_chunked(c.all_coords[pr], src_off, dst_slot, kPartHeadB, sl, vc, rd_t);
                            tgt[sl] = rd_t;
                            is_noc[sl] = 1u;
                        } else {
                            gdp_copy_u32(dst_slot, src_off, kPartHeadB >> 2);
                            is_noc[sl] = 0u;
                        }
                        ++iss;
                    }
                    const uint32_t ds = dn & 7u;
                    if (is_noc[ds]) {
                        dec_wait_noc0(tgt[ds], 1u << ds);
                    }
                    ++dn;
                }
            };

            const auto sfpu_merge_range = [&](uint32_t cnt, uint32_t r_base, uint32_t src_off, bool final_bf16,
                                              uint32_t out_acc_l1, float &gm_out, float &gl_out) {
                pull_partial_range(cnt, r_base, src_off, kTailTmpL1);
                sfpu_merge_l1_buf(kTailTmpL1, cnt, final_bf16, out_acc_l1, gm_out, gl_out);
            };

            // Write head (m, h) BF16[256] from `obf_l1` directly in X_ACT tiled layout into ALL `ao_nr` rect leaders!
            const auto write_head_to_leaders = [&](uint32_t m, uint32_t h, uint32_t obf_l1, uint32_t &wr_i)
                                                   __attribute__((noinline, optimize("Os"))) {
                if (kDecModeB1 && m_out == 1u) {
                    dec_write_to_rect_leaders(ao_ldr, ao_nr, NC_DEC_X_ACT_ADDR + h * 512u, 0u, obf_l1, 512u, vc, wr_i);
                } else {
                    const uint32_t grp_base = NC_DEC_X_ACT_ADDR + (m >> 3) * 16384u + (m & 7u) * 32u;
                    const uint32_t h_strip0 = h * 16u;
                    for (uint32_t si_i = 0u; si_i < 16u; ++si_i) {
                        const uint32_t si = (si_i + rank) & 15u;
                        dec_write_to_rect_leaders(ao_ldr, ao_nr, grp_base + (h_strip0 + si) * 256u, 0u,
                                                  obf_l1 + si * 32u, 32u, vc, wr_i);
                    }
                }
            };

            const auto find_job_src = [&](uint32_t job, uint32_t &jau_out, uint32_t &src_off_out)
                                          __attribute__((noinline, optimize("Os"))) {
                const uint32_t m = job >> 2;
                const uint32_t h = job & 3u;
                uint32_t jau = 0u, jq = 0u;
                for (uint32_t au = 0u; au < n_act_u; ++au) {
                    if (act_u[au] == eff_user[m]) {
                        jau = au;
                        for (uint32_t q = 0u; q < u_ntok[au]; ++q) {
                            if (u_toks[au][q] == m) {
                                jq = q;
                                break;
                            }
                        }
                        break;
                    }
                }
                jau_out = jau;
                src_off_out = kPartL1 + (jq * 4u + h) * kPartHeadB;
            };

            uint32_t max_mqa_nc = 1u;
            for (uint32_t au = 0u; au < n_act_u; ++au) {
                if (mqa_nc_u[au] > max_mqa_nc) {
                    max_mqa_nc = mqa_nc_u[au];
                }
            }
            // Pick merge fan-in n_mg independent of R=1..4 for B=1 (n_mg=7 on >=112c, 6 on >=96c -> 100% bit-exact!).
            // For B>1 with <=16 workers/user (e.g. B=8 on 120c -> ~15 workers/user), 1-stage n_mg=1 eliminates
            // Stage 1 SFPU launch + kPart2L1 writeback (~5 us faster!).
            uint32_t n_mg = 1u;
            if (max_mqa_nc > 4u && nc >= total_heads * 2u && (n_act_u == 1u || max_mqa_nc > 16u)) {
                if (n_act_u == 1u && nc >= 112u && max_mqa_nc >= 48u) {
                    n_mg = 7u;
                } else if (n_act_u == 1u && nc >= 96u) {
                    n_mg = 6u;
                } else if (n_act_u == 1u && nc >= total_heads * 4u) {
                    n_mg = 4u;
                } else {
                    n_mg = nc / total_heads;
                    if (n_mg > 4u) {
                        n_mg = 4u;
                    }
                }
                if (n_mg > (max_mqa_nc >> 1)) {
                    n_mg = max_mqa_nc >> 1;
                }
                if (n_mg < 1u) {
                    n_mg = 1u;
                }
            }

            uint32_t ao_wr = PHYS_RD32(kNoc1WrAck);
            if (n_mg > 1u) {
                // Stage 1 (de-serialized in-place mg==0 + cluster-local mg>=1 mapping):
                const bool local_s1 = (n_act_u == 1u && (mqa_nc_u[0] / n_mg) >= total_heads);
                bool run_s1 = false;
                uint32_t head_job = 0u;
                uint32_t mg = 0u;
                if (local_s1) {
                    const uint32_t nc0 = mqa_nc_u[0];
                    for (uint32_t mgi = 0u; mgi < n_mg; ++mgi) {
                        const uint32_t cr0 = (mgi * nc0) / n_mg;
                        if (rank >= cr0 && rank < cr0 + total_heads) {
                            run_s1 = true;
                            mg = mgi;
                            head_job = rank - cr0;
                            break;
                        }
                    }
                } else if (rank < total_heads * n_mg) {
                    run_s1 = true;
                    head_job = (rank < total_heads) ? rank : ((rank - total_heads) / (n_mg - 1u));
                    mg = (rank < total_heads) ? 0u : (1u + (rank - total_heads) - head_job * (n_mg - 1u));
                }
                if (run_s1) {
                    uint32_t jau = 0u, src_off = 0u;
                    find_job_src(head_job, jau, src_off);
                    const uint32_t jau_mqa_nc = mqa_nc_u[jau];
                    const uint32_t r0 = (mg * jau_mqa_nc) / n_mg;
                    const uint32_t r1 = ((mg + 1u) * jau_mqa_nc) / n_mg;
                    const uint32_t cnt = r1 - r0;
                    const uint32_t out_part_l1 = (mg == 0u) ? kKvRingL1 : kPart2L1;
                    float gm = -1e30f, gl = 0.0f;
                    if (cnt > 0u) {
                        sfpu_merge_range(cnt, mqa_c0[jau] + r0, src_off, false, out_part_l1 + 64u, gm, gl);
                    } else {
                        dec_zero_u32(out_part_l1 + 64u, 256u);
                    }
                    auto *p2 = (uint32_t *)out_part_l1;
                    p2[0] = nc_math::f2u(gm);
                    p2[1] = nc_math::f2u(gl);
                    FENCE();
                    if (mg > 0u) {
                        const uint32_t dst_slot = kKvRingL1 + mg * 1152u;
                        const uint32_t flag_dst = kMqaS1Flag + mg * 16u;
                        uint32_t s1_wr = PHYS_RD32(kNoc1WrAck);
                        gdp_noc1_write_fast(c.all_coords[head_job], dst_slot, kPart2L1, kPartHeadB, vc, s1_wr);
                        gdp_noc1_write_fast(c.all_coords[head_job], flag_dst, kMqaFlagOne, 4u, vc, s1_wr);
                        gdp_noc1_drain(s1_wr);
                    }
                }

                // Stage 2: total_heads cores poll mg=1..n_mg-1 Stage-1 flags (mg=0 already local!) -> merge local!
                if (rank < total_heads) {
                    const uint32_t m = rank >> 2;
                    const uint32_t h = rank & 3u;
                    const volatile uint32_t *s1f = (const volatile uint32_t *)kMqaS1Flag;
                    for (uint32_t mg = 1u; mg < n_mg; ++mg) {
                        while (s1f[mg * 4u] == 0u) {
                            FENCE();
                        }
                    }
                    FENCE();
                    float gm = -1e30f, gl = 0.0f;
                    sfpu_merge_l1_buf(kKvRingL1, n_mg, true, kMergeObf0, gm, gl);
                    FENCE();
                    ao_wr = PHYS_RD32(kNoc1WrAck);
                    write_head_to_leaders(m, h, kMergeObf0, ao_wr);
                }
            } else if (rank < total_heads) {
                // Single-stage 2-buffer async pipeline when max_mqa_nc <= 100 (all B8/B4/8c workloads!):
                // overlaps job (ji+1) NOC0 pull AND job (ji-1) NOC1 write behind job (ji) 3-TRISC SFPU merge!
                const bool pipe2 = (max_mqa_nc <= 100u);
                const uint32_t p_buf[2] = {kPipeBuf0, pipe2 ? kPipeBuf1 : kPipeBuf0};
                const uint32_t p_w[2] = {kMergeW0, kMergeW1};
                const uint32_t p_obf[2] = {kMergeObf0, kMergeObf1};
                uint32_t cur_jau = 0u, cur_src = 0u;
                find_job_src(rank, cur_jau, cur_src);
                pull_partial_range(mqa_nc_u[cur_jau], mqa_c0[cur_jau], cur_src, p_buf[0]);
                uint32_t prev_m = 0u, prev_h = 0u, prev_obf = 0u;
                bool has_prev = false;
                for (uint32_t ji = 0u, job = rank; job < total_heads; ++ji, job += nc) {
                    const uint32_t cur = ji & 1u;
                    if (ji >= 2u) {
                        gdp_noc1_drain(ao_wr);
                    }
                    float gm = -1e30f, gl = 0.0f;
                    bool launched = false;
                    const uint32_t seq = launch_sfpu_merge_l1_buf(p_buf[cur], mqa_nc_u[cur_jau], true, p_w[cur],
                                                                  p_obf[cur], gm, gl, launched);
                    if (has_prev) {
                        write_head_to_leaders(prev_m, prev_h, prev_obf, ao_wr);
                    }
                    const uint32_t next_job = job + nc;
                    if (pipe2 && next_job < total_heads) {
                        find_job_src(next_job, cur_jau, cur_src);
                        pull_partial_range(mqa_nc_u[cur_jau], mqa_c0[cur_jau], cur_src, p_buf[cur ^ 1u]);
                    }
                    if (launched) {
                        dec_wait_vec_op(seq);
                        FENCE();
                    }
                    if (!pipe2 && next_job < total_heads) {
                        find_job_src(next_job, cur_jau, cur_src);
                        pull_partial_range(mqa_nc_u[cur_jau], mqa_c0[cur_jau], cur_src, p_buf[cur ^ 1u]);
                    }
                    prev_m = job >> 2;
                    prev_h = job & 3u;
                    prev_obf = p_obf[cur];
                    has_prev = true;
                }
                if (has_prev) {
                    write_head_to_leaders(prev_m, prev_h, prev_obf, ao_wr);
                }
            }
            if (rank < n_senders) {
                gdp_noc1_drain(ao_wr);
                FENCE();
                dec_atomic_inc_rect_leaders(ao_ldr, ao_nr, kDecRectGrpArr + 0u, true);
            }
            if (ao_is_ldr) {
                const uint32_t exp_arr = n_senders - ((rank < n_senders) ? 1u : 0u);
                const uint32_t x_b = (m_out == 1u) ? 2048u : (((m_out + 7u) >> 3) * 16384u);
                rect_leader_wait_and_mcast(ao_my_ri, 0u, exp_arr, NC_DEC_X_ACT_ADDR, x_b);
            }
            rect_epoch_release(ao_is_ldr, ao_my_ri, ao_ep);
        }
        nc_prof_add(rank, 31u, wall_clock() - t_d2e);
        nc_prof_add(rank, 5u, wall_clock() - t_d2);
    }

    // Step 7: NC_DEC_X_ACT_ADDR is ALREADY pre-tiled & mcasted across all cores by Step 6e! Run wo -> AR!
    const uint32_t t_d3 = wall_clock();
    const uint32_t wf_wo = nc_ld_wfmt_dense(ld, NC_WFMT_BIT_WO);
    const OutSink wo_sink = strip_major ? OutSink::LeadL1Bf16StripMajor : OutSink::LeadL1Bf16;
    if (leave_ag_in_y_l1 && (kDecModeB1 || m_out <= 8u)) {
        // Track B fused exit for MTP/Decode: wo writes directly into Lead Y_L1 + chip_rank * bytes_pad -> ERISC1 AG ->
        // return immediately (ZERO 48 KiB copy, ZERO AR writeback, ZERO extra sync)!
        const uint32_t bytes_pad = m_out * NC_DIM * 2u;
        run_mvmul_strips(ld.mixer_wo_addr, 192u, 1024u >> 4, wf_wo, m_out, 0u, wo_sink,
                         NC_DEC_Y_L1_ADDR + c.chip_rank * bytes_pad, NC_DIM);
        sync_chip();
        if (c.num_chips > 1u) {
            if (rank == 0u) {
                erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, bytes_pad, bytes_pad);
            }
            if (m_out > 1u || compact || strip_major) {
                mcast_release();
            }
        }
        nc_prof_add(rank, 14u, wall_clock() - t_d3);
        return;
    }
    const OutSink wo_sink_q = (quad_hub_out && !strip_major) ? OutSink::QuadHubBf16 : wo_sink;
    run_mvmul_strips(ld.mixer_wo_addr, 192u, 1024u >> 4, wf_wo, m_out, 0u, wo_sink_q, NC_DEC_SCRATCH_ADDR, NC_DIM);
    sync_chip();

    if (!defer_ar) {
        erisc_all_reduce_bf16_chip((uint16_t *)NC_DEC_SCRATCH_ADDR, m_out * NC_DIM, NC_DEC_Y_L1_ADDR);
    }
    nc_prof_add(rank, 14u, wall_clock() - t_d3);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_mixer(const NcLayerDesc &ld, const NcBlockMetaHdr &mh, const NcDecCmd &cmd) {
    run_dsa_mixer_ex(ld, mh, cmd, cmd.m_rows, nullptr);
}

// ============================================================================
// 4. Dense Clamped-ReLU^2 FFN (4 blocks: inter=12288 -> 3072/chip)
// ============================================================================
// On entry: x_ffn is ALREADY tiled in X_ACT_L1!
// On exit: Lead Core NC_DEC_SCRATCH_ADDR holds AllReduced u_ffn [m_rows, 3072] BF16!
[[gnu::noinline, gnu::optimize("Os")]] static void run_dense_ffn(const NcLayerDesc &ld, uint32_t m_rows,
                                                                 bool leave_ag_in_y_l1 = false, bool defer_ar = false,
                                                                 bool /*strip_major_arg*/ = false, bool quad_hub_out = false) {
    constexpr bool strip_major = false;
    NC_DEC_ASSUME_M(m_rows);
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const OutSink w2_sink = strip_major ? OutSink::LeadL1Bf16StripMajor : OutSink::LeadL1Bf16;
    // w1 (192 strips = 3072 cols/chip, K=3072) with fused clamped_relu2 -> direct X_ACT tiled layout in all rect leaders!
    // Use Y_L1 when w2 writes SCRATCH (M=9..32/1-chip), SCRATCH when w2 writes Y_L1 (M<=8 AG) -> 100% disjoint!
    if (m_rows <= 32u) {
        const uint32_t w1_dst = (leave_ag_in_y_l1 && m_rows <= 8u) ? NC_DEC_SCRATCH_ADDR : NC_DEC_Y_L1_ADDR;
        static_assert(NC_DEC_SCRATCH_ADDR + 4u * 192u * 256u <= kGdpPinBaseL1, "dense_w1 X_ACT overlaps kGdpPinBaseL1");
        static_assert(NC_DEC_Y_L1_ADDR + 4u * 192u * 256u <= NC_DEC2_W_RING_ADDR, "dense_w1 Y_L1 overlaps W_RING");
        run_mvmul_strips(ld.ffn_w1_addr, 192u, NC_DIM >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W1), m_rows, 0u,
                         OutSink::RectLeadersXActRelu2, w1_dst, 3072u);
        sync_chip();
        const uint32_t x_bytes = (m_rows == 1u) ? 6144u : (((m_rows + 7u) >> 3) * 192u * 256u);
        uint32_t leader_rank[4];
        bool is_leader = false;
        const uint32_t my_ri = dec_rect_leaders(leader_rank, is_leader);
        const uint32_t ep = ++g_rect_mcast_epoch;
        if (is_leader) {
            noc0_mcast_rect(my_ri, NC_DEC_X_ACT_ADDR, w1_dst, x_bytes, true);
        }
        rect_epoch_release(is_leader, my_ri, ep);
    } else {
        const uint32_t h1_dram = c.scratch_dram_addr + kScrBufB;
        run_mvmul_strips(ld.ffn_w1_addr, 192u, NC_DIM >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W1), m_rows, 0u,
                         OutSink::DramCh0Bf16Relu2, h1_dram, 3072u);
        sync_chip();
        broadcast_x_to_all(h1_dram, true, m_rows, 3072u);
    }
    // w2 (192 strips = 3072 cols, K=3072) -> 4 quadrant hubs (quad_hub_out) or Lead Core SCRATCH_L1/Y_L1 -> AllReduce!
    if (leave_ag_in_y_l1 && m_rows <= 8u) {
        const uint32_t bytes_pad = m_rows * NC_DIM * 2u;
        run_mvmul_strips(ld.ffn_w2_addr, 192u, 3072u >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W2), m_rows, 0u,
                         w2_sink, NC_DEC_Y_L1_ADDR + c.chip_rank * bytes_pad, NC_DIM);
        sync_chip();
        if (c.num_chips > 1u) {
            if (rank == 0u) {
                erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, bytes_pad, bytes_pad);
            }
            if (m_rows > 1u || strip_major) {
                mcast_release();
            }
        }
        return;
    }
    const OutSink w2_sink_q = (quad_hub_out && !strip_major) ? OutSink::QuadHubBf16 : w2_sink;
    run_mvmul_strips(ld.ffn_w2_addr, 192u, 3072u >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W2), m_rows, 0u, w2_sink_q,
                     NC_DEC_SCRATCH_ADDR, NC_DIM);
    sync_chip();
    if (!defer_ar) {
        erisc_all_reduce_bf16_chip((uint16_t *)NC_DEC_SCRATCH_ADDR, m_rows * NC_DIM, NC_DEC_Y_L1_ADDR);
    }
}

// ============================================================================
// 5. Latent Shortcut MoE (28 blocks: 512 MXFP4->BFP8 experts, top-10, latent=768)
// ============================================================================
// Phase A (Pre-mixer): x_sc is ALREADY tiled in X_ACT_L1! Computes K-split sharded gate[m,128] FP32 +
// down_proj[m,192] BF16 across ALL nc cores, executes ONE fused ERISC1 AllGather, runs parallel m_rows-core Top-10
// router, and keeps z_lat + route table 100% L1-resident for ALL M = 1..32!
struct alignas(16) NcMoeRouteHdr {
    uint32_t num_unique;
    uint32_t _pad[3];
    uint16_t expert_id[320]; // up to 32 * 10 = 320 unique experts
    uint16_t tok_count[320];
    uint16_t tok_off[320];
    uint16_t tok_idx[320];  // flat list of token indices per unique expert
    uint16_t tok_slot[320]; // deterministic top-k slot index k in 0..9 per route entry!
    float tok_wt[320];      // corresponding normalized sigmoid weight * 3.16
};

struct alignas(16) NcMoeTokTop10 {
    uint16_t chosen[NC_TOP_K];
    uint16_t pad[2];
    float wt[NC_TOP_K]; // 24 + 40 = 64 B exact
};
static_assert(sizeof(NcMoeTokTop10) == 64u, "NcMoeTokTop10 must be 64 B");

// L1-resident MoE staging inside NC_DEC_META_ADDR (+0x0D000..0x13000, strictly < kRowStream0L1 = +0x13000!):
//   M <= 8  : Lead Core kMoeL1ZLat holds all m_rows * 1,536 B (<= 12 KiB)
//   M = 9..32: Owner Core m in [0..m_rows-1] holds its own z_lat[m] (1,536 B) in local kMoeL1ZLat!
//   M = 1..32: Lead Core kMoeL1Rh holds NcMoeRouteHdr (~4.5 KiB <= 6 KiB); Core 64 kMoeL1T10 holds <= 32 * 64 B (2 KiB)
//   M = 1..32 (fuse_sh_up on nc >= 48): local kMoeL1Shared holds <= 4 strips * 32 rows * 32 B = 4 KiB (< kRowStream0L1!)
// kMoeL1ZLat = NC_DEC_META_ADDR + 0x0D000u (12 KiB, 0x145000..0x148000, declared above with deferred MoE AG buffers!)
constexpr uint32_t kMoeL1Rh = NC_DEC_META_ADDR + 0x10000u;     //  6 KiB (0x148000..0x149800)
constexpr uint32_t kMoeL1T10 = kMoeL1Rh + 0x1800u;             //  2 KiB (0x149800..0x14A000 = 32 * 64 B on Core 64)
constexpr uint32_t kMoeL1Shared = NC_DEC_META_ADDR + 0x12000u; //  4 KiB (0x14A000..0x14B000 < kRowStream0L1!)
static_assert(sizeof(NcMoeRouteHdr) <= 0x1800u, "NcMoeRouteHdr overlaps kMoeL1T10");
static_assert(kMoeL1T10 + NC_MAX_M * sizeof(NcMoeTokTop10) <= kMoeL1Shared, "kMoeL1T10 overlaps kMoeL1Shared");
static_assert(kMoeL1Shared + 4096u <= kRowStream0L1, "kMoeL1Shared fuse_sh_up overlaps kRowStream0L1");

// Local single-strip K-split 5-RISC MVMUL helper (k_start & k_tiles MUST be multiples of 4 and lie strictly within
// ONE 128-tile DRAM chunk: [0..128) or [128..k_total_tiles), preserving 64-byte GDDR6 read alignment for both the
// separate exponent header and data payload of Blackhole chunked BFP8/BFP4 strips!). Resets m.k_start = 0 before return!
template <typename OnStripFn>
[[gnu::noinline, gnu::optimize("Os")]] static void
run_local_dec_mvmul_ksplit(uint32_t w_dram_base, uint32_t global_s, uint32_t k_start, uint32_t k_tiles,
                                       uint32_t k_total_tiles, uint32_t wfmt, uint32_t m_rows, uint32_t rot,
                                       uint32_t act_mode, OnStripFn &&on_strip) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t dat_b = (wfmt == NC_WFMT_BFP4) ? 128u : 256u;
    const uint32_t tile_b = 16u + dat_b;
    const uint32_t full_strip_b = k_total_tiles * tile_b;
    const uint32_t chunk0 = k_start & ~127u;
    const uint32_t ct_full = ((k_total_tiles - chunk0) < 128u) ? (k_total_tiles - chunk0) : 128u;
    const uint32_t loc_t = k_start - chunk0;
    const uint32_t rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);

    setup_mvmul_cfg(wfmt, m_rows);

    volatile NcDecMailbox &m = mb();
    m.cmd = NC_WCMD_MVMUL;
    m.num_strips = 1u;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.m_rows = m_rows;
    m.row_groups = rg;
    m.x_grp_bytes = k_total_tiles * 256u;
    m.out_mode = 0u;
    m.act_mode = act_mode;
    m.k_start = k_start;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    FENCE();

    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();

    const uint32_t vc = rank & 3u;
    const uint32_t ch = (global_s + rot) & 7u;
    const uint32_t ch_slot = global_s >> 3;
    const uint32_t chunk_dram = w_dram_base + ch_slot * full_strip_b + chunk0 * tile_b;
    const uint32_t exp_b = k_tiles * 16u;
    const uint32_t payload_b = k_tiles * dat_b;
    const uint32_t expected_tag = 0x80000000u | (global_s << 16) | k_start;
    const bool pref_hit = (rot == 0u && g_wring_pref_base == w_dram_base && g_wring_pref_tag == expected_tag &&
                           g_wring_pref_bytes == (exp_b + payload_b));
    g_wring_pref_base = 0u;
    if (!pref_hit) {
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        noc0_read_chunked(c.dram_noc0[ch], chunk_dram + loc_t * 16u, NC_DEC2_W_RING_ADDR, exp_b, 0u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], chunk_dram + ct_full * 16u + loc_t * dat_b, NC_DEC2_W_RING_ADDR + exp_b,
                          payload_b, 1u, vc, rd_t);
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u)) {
        }
    }
    m.w_ready = 1u;
    FENCE();

    while (m.out_ready < 1u) {
        FENCE();
    }
    on_strip((const void *)NC_DEC2_OUT_RING_ADDR);
    m.out_free = 1u;
    FENCE();

    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    m.k_start = 0u;
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void build_moe_route_hdr(const NcMoeTokTop10 *t_all, uint32_t m_rows,
                                                                       NcMoeRouteHdr *rh, uint16_t *exp_to_u) {
    rh->num_unique = 0u;
    auto *e32 = (uint32_t *)exp_to_u;
    for (uint32_t i = 0u; i < 256u; ++i) {
        e32[i] = 0xFFFFFFFFu;
    }
    for (uint32_t m = 0u; m < m_rows; ++m) {
        for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
            const uint32_t e = t_all[m].chosen[k];
            if (exp_to_u[e] == 0xFFFFu) {
                const uint32_t u_id = rh->num_unique++;
                exp_to_u[e] = uint16_t(u_id);
                rh->expert_id[u_id] = uint16_t(e);
                rh->tok_count[u_id] = 0u;
            }
            rh->tok_count[exp_to_u[e]]++;
        }
    }
    uint32_t cur_off = 0u;
    for (uint32_t u_id = 0u; u_id < rh->num_unique; ++u_id) {
        rh->tok_off[u_id] = uint16_t(cur_off);
        cur_off += rh->tok_count[u_id];
        rh->tok_count[u_id] = 0u;
    }
    for (uint32_t m = 0u; m < m_rows; ++m) {
        for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
            const uint32_t u_id = exp_to_u[t_all[m].chosen[k]];
            const uint32_t dst_i = rh->tok_off[u_id] + rh->tok_count[u_id]++;
            rh->tok_idx[dst_i] = uint16_t(m);
            rh->tok_slot[dst_i] = uint16_t(k);
            rh->tok_wt[dst_i] = t_all[m].wt[k];
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void moe_fill_rh_m1(const uint16_t chosen[NC_TOP_K],
                                                                  const float wt[NC_TOP_K], NcMoeRouteHdr *rh) {
    uint32_t n_uniq = 0u;
    for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
        const uint16_t e = chosen[k];
        uint32_t u = 0u;
        while (u < n_uniq && rh->expert_id[u] != e) {
            ++u;
        }
        if (u == n_uniq) {
            rh->expert_id[u] = e;
            rh->tok_count[u] = 1u;
            ++n_uniq;
        } else {
            rh->tok_count[u]++;
        }
    }
    rh->num_unique = n_uniq;
    if (n_uniq == NC_TOP_K) {
        for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
            rh->tok_off[k] = uint16_t(k);
            rh->tok_idx[k] = 0u;
            rh->tok_slot[k] = uint16_t(k);
            rh->tok_wt[k] = wt[k];
        }
    } else {
        uint32_t cur_off = 0u;
        for (uint32_t u_id = 0u; u_id < n_uniq; ++u_id) {
            rh->tok_off[u_id] = uint16_t(cur_off);
            cur_off += rh->tok_count[u_id];
            rh->tok_count[u_id] = 0u;
        }
        for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
            const uint16_t e = chosen[k];
            uint32_t u_id = 0u;
            while (rh->expert_id[u_id] != e) {
                ++u_id;
            }
            const uint32_t dst_i = rh->tok_off[u_id] + rh->tok_count[u_id]++;
            rh->tok_idx[dst_i] = 0u;
            rh->tok_slot[dst_i] = uint16_t(k);
            rh->tok_wt[dst_i] = wt[k];
        }
    }
}

// Exact 1-pass O(N) pure-integer Top-10 selection (IEEE-754 order-preserving uint32 keys -> ZERO soft-float compares,
// matches strict `>` ascending expert tie-breaking of 10-pass scan bit-for-bit!).
// 4x unrolled with back-to-back L1 loads + Zbb maxu fast-filter to eliminate 6-cycle BRISC L1 load-use stalls!
[[gnu::noinline, gnu::optimize("O2")]] static void moe_select_top10_fast(const float *keys, uint32_t n_exp,
                                                                         uint16_t *chosen_out);

[[gnu::noinline, gnu::optimize("Os")]] static void moe_top10_norm(const float *keys, const float *scores,
                                                                  uint32_t n_exp, uint16_t chosen[NC_TOP_K],
                                                                  float wt[NC_TOP_K]) {
    moe_select_top10_fast(keys, n_exp, chosen);
    float sum_s = 0.0f;
    for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
        sum_s += scores[chosen[k]];
    }
    const float inv_sum = 3.16f * nc_math::fast_rcp(sum_s);
    for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
        wt[k] = scores[chosen[k]] * inv_sum;
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void moe_select_top10_fast(const float *keys, uint32_t n_exp,
                                                                         uint16_t *chosen_out) {
    const auto raw_ord = [](uint32_t u) -> uint32_t {
        return u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u);
    };
    const uint32_t kMinOrd = raw_ord(nc_math::f2u(-1e30f));
    uint32_t top_v[NC_TOP_K];
    uint16_t top_i[NC_TOP_K];
    for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
        top_v[k] = kMinOrd;
        top_i[k] = 0u;
    }
    uint32_t min_v = kMinOrd;
    auto maybe_insert = [&](uint32_t kv, uint32_t idx) {
        if (kv == 0x7FFFFFFFu) {
            kv = 0x80000000u;
        }
        if (kv > min_v) {
            uint32_t pos = NC_TOP_K - 1u;
            while (pos > 0u && kv > top_v[pos - 1u]) {
                top_v[pos] = top_v[pos - 1u];
                top_i[pos] = top_i[pos - 1u];
                --pos;
            }
            top_v[pos] = kv;
            top_i[pos] = uint16_t(idx);
            min_v = top_v[NC_TOP_K - 1u];
        }
    };
    const auto *ku = (const uint32_t *)keys;
    uint32_t e = 0u;
    for (; e + 3u < n_exp; e += 4u) {
        const uint32_t u0 = ku[e + 0u];
        const uint32_t u1 = ku[e + 1u];
        const uint32_t u2 = ku[e + 2u];
        const uint32_t u3 = ku[e + 3u];
        const uint32_t kv0 = raw_ord(u0);
        const uint32_t kv1 = raw_ord(u1);
        const uint32_t kv2 = raw_ord(u2);
        const uint32_t kv3 = raw_ord(u3);
        const uint32_t m01 = (kv0 > kv1) ? kv0 : kv1;
        const uint32_t m23 = (kv2 > kv3) ? kv2 : kv3;
        const uint32_t m4 = (m01 > m23) ? m01 : m23;
        if (__builtin_expect(m4 > min_v, 0)) {
            maybe_insert(kv0, e + 0u);
            maybe_insert(kv1, e + 1u);
            maybe_insert(kv2, e + 2u);
            maybe_insert(kv3, e + 3u);
        }
    }
    for (; e < n_exp; ++e) {
        const uint32_t kv = raw_ord(ku[e]);
        if (__builtin_expect(kv > min_v, 0)) {
            maybe_insert(kv, e);
        }
    }
    for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
        chosen_out[k] = top_i[k];
    }
}

[[gnu::noinline, gnu::optimize("O3")]] static void ksplit3_reduce_f32(uint32_t recv_l1, uint32_t n_f) {
    const auto *p0 = (const float *)(recv_l1 + 0u);
    const auto *p1 = (const float *)(recv_l1 + 2048u);
    const auto *p2 = (const float *)(recv_l1 + 4096u);
    auto *out_f = (float *)recv_l1;
    for (uint32_t i = 0u; i < n_f; ++i) {
        out_f[i] = (p0[i] + p1[i]) + p2[i];
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("O3")]] static void ksplit3_reduce_bf16(uint32_t recv_l1, uint32_t out_l1,
                                                                       uint32_t n_f) {
    const auto *p0 = (const float *)(recv_l1 + 0u);
    const auto *p1 = (const float *)(recv_l1 + 2048u);
    const auto *p2 = (const float *)(recv_l1 + 4096u);
    auto *out32 = (uint32_t *)out_l1;
    const uint32_t pairs = n_f >> 1;
    for (uint32_t i = 0u; i < pairs; ++i) {
        const float s0 = (p0[2u * i + 0u] + p1[2u * i + 0u]) + p2[2u * i + 0u];
        const float s1 = (p0[2u * i + 1u] + p1[2u * i + 1u]) + p2[2u * i + 1u];
        const uint32_t b0 = nc_math::f2u(s0);
        const uint32_t b1 = nc_math::f2u(s1);
        const uint32_t h0 = (b0 + 0x7FFFu + ((b0 >> 16) & 1u)) >> 16;
        const uint32_t h1 = (b1 + 0x7FFFu + ((b1 >> 16) & 1u)) >> 16;
        out32[i] = h0 | (h1 << 16);
    }
    FENCE();
}

// Disjoint 48-core (120c) / 32-core (100c) group-pipelined owner -> rect-leaders' NC_DEC_X_ACT_ADDR tiling!
//   - Writes directly into rect leaders' NC_DEC_X_ACT_ADDR (rect leaders are Row-0 cores < 14, NEVER ks=3 cores!),
//     overlapped 100% with ks=3 moe_gate+down MVMUL! Eliminates Y_L1 staging, sync_chip(), and 192 KiB Y_L1 copy!
//   - Reuses `transpose_sub8_bf16` (compact -Os, fits stage_l1 + double-buffered out_l1 <= 4,608 B < kRowNormOutL1).
[[gnu::noinline, gnu::optimize("Os")]] static void
moe_pre_tile_owners_to_leaders(uint32_t owner_l1, uint32_t m_rows, uint32_t n_tile, const uint32_t leader_rank[4],
                               uint32_t nr, bool is_leader, uint32_t my_ri, uint32_t ks_tgt) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    if (rank >= n_tile) {
        return;
    }
    constexpr uint32_t kTiles = NC_DIM >> 4; // 192
    constexpr uint32_t kGrpB = kTiles * 256u;
    const uint32_t kt_per = (n_tile == 48u) ? 4u : 6u; // 192 / 48 = 4, 192 / 32 = 6
    const uint32_t kt0 = rank * kt_per;
    const uint32_t row_bytes = kt_per * 32u; // 128 B (48c) or 192 B (32c)
    const uint32_t slice_b = kt_per * 256u;  // 1,024 B (48c) or 1,536 B (32c)
    const uint32_t rg = (m_rows + 7u) >> 3;
    const uint32_t src_off = owner_l1 + kt0 * 32u;
    const uint32_t stage_l1 = NC_DEC2_OUT_RING_ADDR;            // <= 8 * 192 B = 1,536 B
    const uint32_t out_l1_base = NC_DEC2_OUT_RING_ADDR + 1536u; // 2 * <= 1,536 B = 3,072 B (total 4,608 B < 8,192 B!)
    const uint32_t vc = rank & 3u;

    auto issue_grp_reads = [&](uint32_t g, uint32_t &rd_t, uint32_t &n_rd) -> uint32_t {
        const uint32_t r_beg = g << 3;
        const uint32_t r_end = ((r_beg + 8u) < m_rows) ? (r_beg + 8u) : m_rows;
        const uint32_t r_cnt = r_end - r_beg;
        uint32_t lr = rank;
        while (lr >= r_cnt) {
            lr -= r_cnt;
        }
        rd_t = PHYS_RD32(kNoc0RdResp);
        n_rd = 0u;
        for (uint32_t ri = 0u; ri < r_cnt; ++ri) {
            const uint32_t r = r_beg + lr;
            const uint32_t dst_r = stage_l1 + lr * row_bytes;
            if (r == rank) {
                gdp_copy_u32(dst_r, src_off, row_bytes >> 2);
            } else {
                noc0_read_raw(c.all_coords[r], src_off, dst_r, row_bytes, n_rd, vc);
                ++n_rd;
                ++rd_t;
            }
            if (++lr == r_cnt) {
                lr = 0u;
            }
        }
        return r_cnt;
    };

    uint32_t cur_rd_t = 0u, cur_n_rd = 0u;
    uint32_t cur_r_cnt = issue_grp_reads(0u, cur_rd_t, cur_n_rd);
    for (uint32_t g = 0u; g < rg; ++g) {
        if (cur_n_rd > 0u) {
            dec_wait_noc0(cur_rd_t, (1u << cur_n_rd) - 1u);
        }
        FENCE();

        const uint32_t dst_off = NC_DEC_X_ACT_ADDR + g * kGrpB + (kt0 << 8);
        const uint32_t cur_out = is_leader ? dst_off : (out_l1_base + ((g & 1u) ? slice_b : 0u));
        transpose_sub8_bf16(stage_l1, cur_out, cur_r_cnt, kt_per, row_bytes);
        FENCE();

        uint32_t wr_t = PHYS_RD32(kNoc1WrAck);
        uint32_t wr_cnt = 0u;
        for (uint32_t i = 0u; i < nr; ++i) {
            uint32_t ri = i + (rank & 1u);
            if (ri >= nr) {
                ri -= nr;
            }
            const uint32_t ldr = leader_rank[ri];
            if (rank != ldr) {
                noc1_write_async(c.all_coords[ldr], dst_off, cur_out, slice_b, wr_cnt, vc);
                ++wr_t;
                ++wr_cnt;
            }
        }
        if (!is_leader && g + 1u < rg) {
            cur_r_cnt = issue_grp_reads(g + 1u, cur_rd_t, cur_n_rd);
        }
        if (wr_cnt > 0u) {
            dec_wait_noc1(wr_t, (1u << wr_cnt) - 1u);
        }
        dec_atomic_inc_rect_leaders(leader_rank, nr, kDecRectGrpArr + g * 16u, true);
        if (is_leader) {
            // Pipeline group-g NOC0 mcast immediately while 46 non-leader workers write group g+1 on NOC1!
            if (g == 0u) {
                while ((int32_t)(*(const volatile uint32_t *)kDecMoeKsArr - ks_tgt) < 0) {
                    FENCE();
                }
                FENCE();
            }
            rect_leader_wait_and_mcast(my_ri, g, n_tile - 1u, NC_DEC_X_ACT_ADDR + g * kGrpB, kGrpB);
            if (g + 1u < rg) {
                cur_r_cnt = issue_grp_reads(g + 1u, cur_rd_t, cur_n_rd);
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
run_moe_pre_mixer(const NcLayerDesc &ld, const NcBlockMetaHdr &mh, uint32_t m_rows, bool is_mtp = false,
                  bool skip_end_sync = false, const float *attn_rl = nullptr, uint32_t attn_norm_key = 0u,
                  bool defer_moe_ag = false, bool /*use_dim96_arg*/ = false) {
    constexpr bool use_dim96 = false;
    NC_DEC_ASSUME_M_OUT(m_rows);
    if (!is_mtp) {
        NC_DEC_ASSUME_M(m_rows);
    }
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t moe_base = c.scratch_dram_addr + kScrMoeWork;
    const bool moe_in_l1 = (kDecModeB1 || m_rows <= 8u);
    const bool z_to_owner_l1 = (kDecModeB8 && !moe_in_l1 && nc >= m_rows && m_rows <= 32u);
    const bool rh_in_l1 = (moe_in_l1 || z_to_owner_l1);
    const uint32_t g_bytes = m_rows * 512u;
    const uint32_t d_bytes = m_rows * 384u;
    const uint32_t pack_bytes = (g_bytes + d_bytes + 255u) & ~255u;
    const uint32_t slot_addr = NC_DEC_Y_L1_ADDR + c.chip_rank * pack_bytes;
    // Direct-to-Y_L1 on >= 20 cores (4 * pack_bytes <= 112 KiB <= 192 KiB for all m_rows <= 32!):
    // Eliminates both Lead Core NOC0 pack copies before ERISC1 AllGather.
    const bool direct_y = (nc >= 20u) && (!is_mtp || m_rows == 1u || m_rows >= 6u || nc >= 96u);
    const uint32_t g_dst_base = direct_y ? slot_addr : NC_DEC_SCRATCH_ADDR;
    const uint32_t d_dst_base = direct_y ? (slot_addr + g_bytes) : (NC_DEC_SCRATCH_ADDR + 0x8000u);
    const bool use_defer_ag = defer_moe_ag && (attn_rl != nullptr) && (nc >= 97u) && (m_rows <= 32u) && !is_mtp;
    const bool use_moe_quad = use_defer_ag && !use_dim96 && dec_use_moe_ag_quad(m_rows, c.num_chips, nc);
    const bool fuse_attn = (attn_rl != nullptr && nc >= 52u && m_rows <= 32u);
    const uint32_t attn_nid = fuse_attn ? uint32_t(g_dec_norm_idx[attn_norm_key]) : 0u;
    uint32_t attn_nw_src = kRowNormWL1;
    const uint32_t nw_ep = (use_defer_ag && kDecModeB8 && m_rows > 4u) ? (++g_nw_mcast_epoch) : 0u;
    const bool early_attn_tile = (use_defer_ag && !use_dim96 && (kDecModeB8 || m_rows >= 2u) && nc >= 96u);
    const uint32_t tile_ep = early_attn_tile ? (++g_nw_mcast_epoch) : 0u;
    const uint32_t n_tile = (nc >= 108u) ? 48u : 32u;
    uint32_t pre_ldr[4] = {0u, 0u, 0u, 0u};
    bool pre_is_ldr = false;
    const uint32_t pre_my_ri = early_attn_tile ? dec_rect_leaders(pre_ldr, pre_is_ldr) : 0u;
    const uint32_t pre_nr = early_attn_tile ? c.num_rects : 1u;
    const uint32_t ks_tgt = early_attn_tile ? (g_moe_pre_ks_epoch += 60u) : 0u;
    const uint32_t z_tgt = early_attn_tile ? (g_moe_pre_z_epoch += 20u) : 0u;
    // Reclaim 100% idle GDDR6 BW in moe.pre tail to prefetch GDP QKV W_RING[0] on non-leader cores!
    const bool pre_gdp_qkv = early_attn_tile && !pre_is_ldr && (ld.mixer_kind == NC_MIXER_GDP);
    NcWringPrefDesc pre_qkv_pf{};
    if (pre_gdp_qkv) {
        pre_qkv_pf.w_dram_base = ld.mixer_qkv_addr;
        pre_qkv_pf.n_strips = 288u;
        pre_qkv_pf.k_tiles = NC_DIM >> 4;
        pre_qkv_pf.wfmt = nc_ld_wfmt_dense(ld, NC_WFMT_BIT_QKV);
    }
    NcWringAsyncState pre_wring_st{};

    // Fixed ks=3 K-split on nc >= 92 (60 cores: rank [nc-60..nc-1], disjoint from rank 0..31 on BOTH 120c & 100c!):
    //   - Chunks [0..64), [64..128), [128..192) -> 100% 64B GDDR6 aligned & reduction-order invariant across ALL
    //     M = 1..32 (B=1/8 R=1..4) AND 120c/100c harvested!
    //   - Lock-free 16B-aligned flags to each strip's part-0 owner (ZERO intermediate sync_chip!).
    //   - When use_moe_quad == true: scatters unified 896 B/row directly into 4 router hubs `64 + q*q_rows`
    //     kMoeL1ZLat -> ZERO kMoePrePackL1, ZERO Core 0 copy, 4-hub L1_QUAD ERISC1 AG!
    //   - When early_attn_tile == true: ZERO sync_chip() & ZERO Y_L1 copy! Rect leaders blast X_ACT mcast the
    //     instant all 60 ks=3 cores finish reading X_ACT (overlapped with ks=3 reduction + z_lat scatter!).
    if (nc >= 92u) {
        const uint32_t moe_base_rank = nc - 60u;
        if (rank >= moe_base_rank && rank < moe_base_rank + 60u) {
            const uint32_t loc = rank - moe_base_rank;
            uint32_t s_idx = 0u, kp = loc;
            while (kp >= 3u) {
                kp -= 3u;
                ++s_idx;
            }
            const uint32_t owner = moe_base_rank + s_idx * 3u;
            const uint32_t kt0 = kp << 6;
            const bool is_down = (s_idx >= 8u);
            const uint32_t global_s = is_down ? (s_idx - 8u) : s_idx;
            const uint32_t w_addr = is_down ? ld.moe_down_addr : ld.moe_gate_addr;
            const uint32_t wfmt = is_down ? nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_DOWN) : NC_WFMT_BFP8;
            constexpr uint32_t kKsplitRecvL1 = NC_DEC_SCRATCH_ADDR + 0x20000u; // 3 * 2 KiB + 1 KiB (< kGdpPinBaseL1)
            run_local_dec_mvmul_ksplit(
                w_addr, global_s, kt0, 64u, NC_DIM >> 4, wfmt, m_rows, 0u, /*act_mode=*/0u, [&](const void *out_ptr) {
                    const uint32_t out_base = (uint32_t)(uintptr_t)out_ptr;
                    const uint32_t bytes = m_rows * 64u;
                    if (kp == 0u) {
                        gdp_copy_u32(kKsplitRecvL1, out_base, bytes >> 2);
                        FENCE();
                    } else {
                        noc1_write_sync(c.all_coords[owner], kKsplitRecvL1 + kp * 2048u, out_base, bytes, vc);
                        noc1_write_sync(c.all_coords[owner], kDecFlagArr + kp * 16u, kDecFlagOne, 4u, vc);
                    }
                });
            if (early_attn_tile) {
                // Done reading X_ACT! Release rect leaders to mcast new X_ACT in parallel with reduction & z_lat scatter!
                dec_atomic_inc_rect_leaders(pre_ldr, pre_nr, kDecMoeKsArr, false);
                if (kp != 0u && pre_gdp_qkv) {
                    dec_prefetch_wring_slot0_start(pre_qkv_pf, pre_wring_st);
                }
            }
            if (kp == 0u) {
                auto *fl1 = (volatile uint32_t *)(kDecFlagArr + 16u);
                auto *fl2 = (volatile uint32_t *)(kDecFlagArr + 32u);
                while (*fl1 == 0u || *fl2 == 0u) {
                }
                *fl1 = 0u;
                *fl2 = 0u;
                FENCE();
                const uint32_t n_f = m_rows * 16u;
                uint32_t src_l1 = kKsplitRecvL1;
                uint32_t strip_off = 0u;
                uint32_t strip_b = 64u;
                if (!is_down) {
                    ksplit3_reduce_f32(kKsplitRecvL1, n_f);
                    strip_off = (global_s << 4) * 4u;
                } else {
                    src_l1 = kKsplitRecvL1 + 0x1800u; // 1 KiB (32 * 32 B)
                    ksplit3_reduce_bf16(kKsplitRecvL1, src_l1, n_f);
                    strip_off = 512u + (global_s << 4) * 2u;
                    strip_b = 32u;
                }
                if (use_defer_ag) {
                    if (use_moe_quad) {
                        const uint32_t q_rows = (m_rows + 3u) >> 2;
                        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                        uint32_t n_wr = 0u;
                        uint32_t mr = s_idx;
                        while (mr >= m_rows) {
                            mr -= m_rows;
                        }
                        for (uint32_t mi = 0u; mi < m_rows; ++mi) {
                            uint32_t mq = 0u, lr = mr;
                            while (lr >= q_rows) {
                                lr -= q_rows;
                                ++mq;
                            }
                            const uint32_t mhub = 64u + mq * q_rows;
                            const uint32_t dst_a = kMoeL1ZLat + lr * 896u + strip_off;
                            if (mhub == rank) {
                                gdp_copy_u32(dst_a, src_l1 + mr * strip_b, strip_b >> 2);
                            } else {
                                while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 7u) {
                                }
                                noc1_write_async(c.all_coords[mhub], dst_a, src_l1 + mr * strip_b, strip_b, n_wr & 7u,
                                                 vc);
                                ++wr_issued;
                                ++n_wr;
                            }
                            if (++mr == m_rows) {
                                mr = 0u;
                            }
                        }
                        if (n_wr > 0u) {
                            const uint32_t mid = (n_wr < 8u) ? n_wr : 8u;
                            dec_wait_noc1(wr_issued, (1u << mid) - 1u);
                        }
                        FENCE();
                    } else if (kDecModeB1 && m_rows == 1u) {
                        noc1_write_sync(c.lead_noc1_coord, kMoeL1ZLat + strip_off, src_l1, strip_b, vc);
                    } else if (kDecModeB1 || m_rows <= 8u) {
                        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                        for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 7u) {
                            }
                            noc1_write_async(c.lead_noc1_coord, kMoeL1ZLat + mr * 896u + strip_off,
                                             src_l1 + mr * strip_b, strip_b, mr & 7u, vc);
                            ++wr_issued;
                        }
                        const uint32_t mid = (m_rows < 8u) ? m_rows : 8u;
                        dec_wait_noc1(wr_issued, (1u << mid) - 1u);
                    } else {
                        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                        uint32_t mr = s_idx;
                        while (mr >= m_rows) {
                            mr -= m_rows;
                        }
                        for (uint32_t mi = 0u; mi < m_rows; ++mi) {
                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 7u) {
                            }
                            noc1_write_async(c.all_coords[mr], kMoeL1ZLat + strip_off, src_l1 + mr * strip_b, strip_b,
                                             mi & 7u, vc);
                            ++wr_issued;
                            if (++mr == m_rows) {
                                mr = 0u;
                            }
                        }
                        dec_wait_noc1(wr_issued, 0xFFu);
                    }
                } else if (m_rows == 1u) {
                    const uint32_t dst_b = is_down ? (d_dst_base + (global_s << 4) * 2u) : (g_dst_base + strip_off);
                    noc1_write_sync(c.lead_noc1_coord, dst_b, src_l1, strip_b, vc);
                } else {
                    const uint32_t col0 = global_s << 4;
                    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
                        }
                        const uint32_t dst_a = is_down ? (d_dst_base + (mr * 192u + col0) * 2u)
                                                       : (g_dst_base + (mr * 128u + col0) * 4u);
                        noc1_write_async(c.lead_noc1_coord, dst_a, src_l1 + mr * strip_b, strip_b, mr & 3u, vc);
                        ++wr_issued;
                    }
                    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                    }
                }
                if (early_attn_tile) {
                    dec_atomic_inc_rect_leaders(pre_ldr, pre_nr, kDecMoeZArr, false);
                    if (pre_gdp_qkv) {
                        dec_prefetch_wring_slot0_start(pre_qkv_pf, pre_wring_st);
                    }
                } else if (use_defer_ag && kDecModeB1 && m_rows == 1u && !use_dim96) {
                    noc1_write_sync(c.lead_noc1_coord, kDecFlagArr2 + s_idx * 16u, kDecFlagOne, 4u, vc);
                }
            }
            if (use_dim96 && fuse_attn && rank < 96u) {
                dim96_launch_wide_read_sum_sq(attn_rl, m_rows, rank, vc);
            }
        } else if (fuse_attn) {
            if (use_dim96) {
                if (rank < 96u) {
                    dim96_launch_wide_read_sum_sq(attn_rl, m_rows, rank, vc);
                }
            } else if (kDecModeB1 && m_rows == 1u) {
                if (rank == 0u) {
                    row32_launch_wide_read(attn_rl, 0u, NC_DEC_X_ACT_ADDR, attn_nid);
                }
            } else if (early_attn_tile) {
                // M = 2..32 deferred path: ALL m_rows cores launch WIDE_READ_V2 at t=0 (overlapping norm_w mcast!),
                // signal Core 0 via lock-free atomic -> disjoint 48c/32c tile directly into rect leaders' X_ACT!
                if (rank < m_rows) {
                    row32_launch_wide_read(attn_rl, 0u, kRowNormOutL1, attn_nid, (m_rows > 4u) ? nw_ep : 0u);
                    if (rank != 0u) {
                        noc1_atomic_inc(c.lead_noc1_coord, kDecFlagArr + 0u);
                    }
                }
                if (rank == 0u) {
                    g_ww_mcast_epoch += (m_rows - 1u);
                    const uint32_t tgt = g_ww_mcast_epoch;
                    while ((int32_t)(*(const volatile uint32_t *)(kDecFlagArr + 0u) - tgt) < 0) {
                        FENCE();
                    }
                    FENCE();
                    *(volatile uint32_t *)kDecNwEpoch = tile_ep;
                    FENCE();
                    noc0_mcast_all(kDecNwEpoch, kDecNwEpoch, 4u, false);
                } else if (rank < n_tile || pre_gdp_qkv) {
                    while ((int32_t)(*(const volatile uint32_t *)kDecNwEpoch - tile_ep) < 0) {
                        FENCE();
                    }
                    FENCE();
                }
                if (rank < n_tile) {
                    moe_pre_tile_owners_to_leaders(kRowNormOutL1, m_rows, n_tile, pre_ldr, pre_nr, pre_is_ldr,
                                                   pre_my_ri, ks_tgt);
                }
                if (pre_gdp_qkv) {
                    dec_prefetch_wring_slot0_start(pre_qkv_pf, pre_wring_st);
                }
            } else if (kDecModeB1 || m_rows <= 8u) {
                if (rank < m_rows) {
                    row32_launch_wide_read(attn_rl, 0u, kRowNormOutL1, attn_nid);
                }
            } else if (rank == 0u) {
                attn_nw_src = row32_fetch_norm_w_sync(attn_nid, 0u, nc, 0u);
            }
        }
        if (use_defer_ag) {
            if (!use_dim96 && kDecModeB1 && m_rows == 1u) {
                if (rank == 0u) {
                    // Wait for all 20 ks=3 owners to finish reading X_ACT & writing kMoeL1ZLat, then mcast attn_norm!
                    for (uint32_t s = 0u; s < 20u; ++s) {
                        auto *fl = (volatile uint32_t *)(kDecFlagArr2 + s * 16u);
                        while (*fl == 0u) {
                        }
                        *fl = 0u;
                    }
                    auto *zp = (uint32_t *)kMoeL1ZLat;
                    for (uint32_t i = (896u >> 2); i < (pack_bytes >> 2); ++i) {
                        zp[i] = 0u;
                    }
                    FENCE();
                    noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, false);
                }
                mcast_release();
                return;
            }
            if (early_attn_tile) {
                const bool start_early_moe_ag = use_moe_quad && !use_dim96 && (ld.mixer_kind == NC_MIXER_GDP);
                if (start_early_moe_ag) {
                    g_moe_early_ag_active = true;
                }
                const uint32_t ep = ++g_rect_mcast_epoch;
                if (pre_is_ldr) {
                    while ((int32_t)(*(const volatile uint32_t *)kDecMoeZArr - z_tgt) < 0) {
                        FENCE();
                    }
                    FENCE();
                    if (start_early_moe_ag && rank == 0u) {
                        // Launch 4-hub L1_QUAD MoE AG into kMoeQuadAgL1 (0x0D0000) 100% overlapped behind GDP!
                        const uint32_t q_rows = (m_rows + 3u) >> 2;
                        const uint32_t q_bytes_m = q_rows * 896u;
                        const uint32_t mhub_coord[4] = {c.all_coords[64u], c.all_coords[64u + q_rows],
                                                        c.all_coords[64u + q_rows * 2u],
                                                        c.all_coords[64u + q_rows * 3u]};
                        g_moe_early_ag_seq = erisc_all_gather_quad_start(kMoeL1ZLat, kMoeQuadAgL1, q_bytes_m,
                                                                         q_bytes_m, mhub_coord, g_moe_early_ag_t0);
                    } else if (!use_moe_quad && m_rows <= 8u && rank == 0u) {
                        auto *zp = (uint32_t *)kMoeL1ZLat;
                        for (uint32_t i = ((m_rows * 896u) >> 2); i < (pack_bytes >> 2); ++i) {
                            zp[i] = 0u;
                        }
                        FENCE();
                    }
                    rect_epoch_release(true, pre_my_ri, ep);
                } else {
                    rect_epoch_release(false, pre_my_ri, ep);
                    dec_prefetch_wring_slot0_wait(pre_wring_st);
                }
                return;
            }
            sync_chip();
            if (m_rows <= 8u && rank == 0u) {
                auto *zp = (uint32_t *)kMoeL1ZLat;
                for (uint32_t i = ((m_rows * 896u) >> 2); i < (pack_bytes >> 2); ++i) {
                    zp[i] = 0u;
                }
                FENCE();
            }
            if (use_dim96) {
                dec_finish_norm_and_xact_dim96(attn_norm_key, m_rows, 0u, true);
            } else {
                parallel_tile_from_owners_to_xact(kRowNormOutL1, m_rows, NC_DIM);
            }
            return;
        }
    } else if (nc >= 20u) {
        const uint32_t moe_base_rank = (nc >= 52u) ? (nc - 20u) : 0u;
        if (rank >= moe_base_rank && rank < moe_base_rank + 8u) {
            run_local_dec_mvmul(ld.moe_gate_addr, rank - moe_base_rank, 1u, NC_DIM >> 4, NC_WFMT_BFP8, m_rows, 0u,
                                /*act_mode=*/0u, nullptr,
                                [&](uint32_t /*loc_s*/, uint32_t global_s, const void *out_ptr) {
                                    const uint32_t out_base = (uint32_t)(uintptr_t)out_ptr;
                                    const uint32_t col0 = global_s << 4;
                                    if (rank == 0u) {
                                        for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                            const auto *s32 = (const uint32_t *)(out_base + mr * 64u);
                                            auto *d32 = (uint32_t *)(g_dst_base + (mr * 128u + col0) * 4u);
                                            for (uint32_t k = 0u; k < 16u; ++k) {
                                                d32[k] = s32[k];
                                            }
                                        }
                                    } else if (m_rows == 1u) {
                                        noc1_write_sync(c.lead_noc1_coord, g_dst_base + col0 * 4u, out_base, 64u, vc);
                                    } else {
                                        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                                        for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
                                            }
                                            noc1_write_async(c.lead_noc1_coord, g_dst_base + (mr * 128u + col0) * 4u,
                                                             out_base + mr * 64u, 64u, mr & 3u, vc);
                                            ++wr_issued;
                                        }
                                        while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                                        }
                                    }
                                });
        } else if (rank >= moe_base_rank + 8u && rank < moe_base_rank + 20u) {
            run_local_dec_mvmul(ld.moe_down_addr, rank - (moe_base_rank + 8u), 1u, NC_DIM >> 4,
                                nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_DOWN), m_rows, 0u,
                                /*act_mode=*/3u, nullptr,
                                [&](uint32_t /*loc_s*/, uint32_t global_s, const void *out_ptr) {
                                    const uint32_t out_base = (uint32_t)(uintptr_t)out_ptr;
                                    const uint32_t col0 = global_s << 4;
                                    if (m_rows == 1u) {
                                        noc1_write_sync(c.lead_noc1_coord, d_dst_base + col0 * 2u, out_base, 32u, vc);
                                    } else {
                                        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                                        for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
                                            }
                                            noc1_write_async(c.lead_noc1_coord, d_dst_base + (mr * 192u + col0) * 2u,
                                                             out_base + mr * 32u, 32u, mr & 3u, vc);
                                            ++wr_issued;
                                        }
                                        while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                                        }
                                    }
                                });
        } else if (fuse_attn) {
            // Overlap attn_read (WIDE_READ mode=0 for M<=8, or Core 0 norm_w fetch for M=9..32) with moe_gate+down!
            if (kDecModeB1 && m_rows == 1u) {
                if (rank == 0u) {
                    const uint32_t nw_l1 = row32_fetch_norm_w_sync(attn_nid, 0u, nc, 0u);
                    row32_launch_wide_read(attn_rl, nw_l1, NC_DEC_X_ACT_ADDR);
                }
            } else if (kDecModeB1 || m_rows <= 8u) {
                if (rank < m_rows) {
                    const uint32_t nw_l1 = row32_fetch_norm_w_sync(attn_nid, rank, nc, vc);
                    row32_launch_wide_read(attn_rl, nw_l1, kRowNormOutL1);
                }
            } else if (rank == 0u) {
                attn_nw_src = row32_fetch_norm_w_sync(attn_nid, 0u, nc, 0u);
            }
        }
    } else {
        // Fallback for small grids (< 20 cores, e.g. 8c ttsim)
        run_mvmul_strips(ld.moe_gate_addr, 8u, NC_DIM >> 4, NC_WFMT_BFP8, m_rows, 0u, OutSink::LeadL1F32,
                         NC_DEC_SCRATCH_ADDR, 128u);
        run_mvmul_strips(ld.moe_down_addr, 12u, NC_DIM >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_DOWN), m_rows, 0u,
                         OutSink::LeadL1Bf16, NC_DEC_SCRATCH_ADDR + 0x8000u, 192u);
    }
    sync_chip();

    const uint32_t nchips = c.num_chips;
    const bool par_route = (m_rows >= 2u && nc >= 4u);
    const bool defer_rh = (rh_in_l1 && par_route && nc >= 65u);
    const bool rbias_cached = is_mtp && (g_mtp_meta_scope >= (par_route ? 2u : 1u));
    const bool rbias_pinned =
        (!is_mtp && g_dec_moe_pinned && ld.block_idx < NC_NUM_BLOCKS && g_dec_moe_owner[ld.block_idx] < nc);
    const uint32_t rbias_owner = rbias_pinned ? uint32_t(g_dec_moe_owner[ld.block_idx]) : 0xFFu;
    // When fuse_attn && m_rows > 8, kRowNormWL1 occupies NC_DEC_META_ADDR -> place rbias at SCRATCH + 0x14000 (2 KiB,
    // strictly disjoint from par_route SCRATCH+0x10000..0x13100 and kGdpPinBaseL1 SCRATCH+0x3C000)!
    const bool fuse_attn_late = (kDecModeB8 && fuse_attn && m_rows > 8u);
    const uint32_t rbias_l1 = rbias_cached
                                  ? kMtpRBiasL1
                                  : (fuse_attn_late ? (NC_DEC_SCRATCH_ADDR + 0x14000u)
                                                    : ((!par_route && rbias_owner == 0u) ? kMoePinRBiasL1
                                                                                         : NC_DEC_META_ADDR));

    if (rank == 0u) {
        // Overlap router_bias (2 KiB) NOC0 L1/DRAM read with ERISC1 AllGather!
        const bool rbias_need_rd = !rbias_cached && (rbias_owner != 0u);
        if (rbias_need_rd) {
            if (rbias_pinned) {
                noc0_read_raw(c.all_coords[rbias_owner], kMoePinRBiasL1, rbias_l1, 2048u, 7u, 0u);
            } else {
                noc0_read_raw(c.dram_noc0[0], ld.meta_dram_addr + mh.off_router_bias, rbias_l1, 2048u, 7u, 0u);
            }
        }
        if (!direct_y) {
            noc0_write_sync(c.lead_coord, slot_addr, NC_DEC_SCRATCH_ADDR, g_bytes);
            noc0_write_sync(c.lead_coord, slot_addr + g_bytes, NC_DEC_SCRATCH_ADDR + 0x8000u, d_bytes);
        }
        auto *slot_my = (uint32_t *)slot_addr;
        for (uint32_t i = (g_bytes + d_bytes) >> 2; i < (pack_bytes >> 2); ++i) {
            slot_my[i] = 0u;
        }
        FENCE();
        erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, pack_bytes, pack_bytes);
        if (rbias_need_rd) {
            noc_wait_id(kNoc0, 7u);
            FENCE();
        }
        if (par_route) {
            noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, nchips * pack_bytes, false);
            if (!rbias_cached) {
                const uint32_t rb_src = (rbias_owner == 0u) ? kMoePinRBiasL1 : rbias_l1;
                noc0_mcast_all(rbias_l1, rb_src, 2048u, rb_src != rbias_l1);
            }
            if (fuse_attn_late) {
                noc0_mcast_all(kRowNormWL1, attn_nw_src, NC_DIM * 4u, attn_nw_src != kRowNormWL1);
            }
        } else if (fuse_attn && kDecModeB1 && m_rows == 1u) {
            // M == 1 fused attn_read: Core 0 ALREADY holds attn_norm in X_ACT_L1 -> broadcast now, release via mcast!
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, NC_DIM * 2u, false);
        }
    }
    if (par_route) {
        mcast_release();
    }

    // Disjoint gather buffer for M = 2..4 (or 5..8 on nc < 96) fused attn_read: 0x0E5000..0x0F1000 (< 0x0F4000 par_route)
    constexpr uint32_t kAttnGatherL1 = NC_DEC_SCRATCH_ADDR + 0x1000u;
    const bool attn_gather_early = (fuse_attn && m_rows >= 2u && m_rows <= 8u && nc < 96u);
    const uint32_t n_exp = nchips * 128u;
    if (par_route) {
        // ALL m_rows tokens routed & written to z_lat (Lead L1 when <= 8, Owner Core m local kMoeL1ZLat when 9..32!)
        // Overlap 3-TRISC SFPU_MOE_ROUTER execution with copying & async NOC1 writing z_m (1,536 B)!
        auto *z_m = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x10000u);      // 1,536 B
        auto *logits_all = (float *)(NC_DEC_SCRATCH_ADDR + 0x11000u);  // 2,048 B
        auto *scores = (float *)(NC_DEC_SCRATCH_ADDR + 0x12000u);      // 2,048 B
        auto *keys = (float *)(NC_DEC_SCRATCH_ADDR + 0x12800u);        // 2,048 B
        auto *t10 = (NcMoeTokTop10 *)(NC_DEC_SCRATCH_ADDR + 0x13000u); // 64 B
        for (uint32_t m = rank; m < m_rows; m += nc) {
            for (uint32_t chp = 0u; chp < nchips; ++chp) {
                const auto *gl = (const uint32_t *)(NC_DEC_Y_L1_ADDR + chp * pack_bytes + m * 512u);
                auto *dl = (uint32_t *)(logits_all + chp * 128u);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    dl[j] = gl[j];
                }
            }
            for (uint32_t e = n_exp; e < 512u; ++e) {
                logits_all[e] = -80.0f;
            }
            FENCE();

            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 0u;
            vd.n_rows = 32u;
            vd.src0_l1 = (uint32_t)(uintptr_t)logits_all;
            vd.src1_l1 = rbias_l1;
            vd.out0_l1 = (uint32_t)(uintptr_t)scores;
            vd.out1_l1 = (uint32_t)(uintptr_t)keys;
            const uint32_t rseq = dec_launch_vec_op(NC_WCMD_SFPU_MOE_ROUTER);

            auto *z_dst = z_to_owner_l1 ? (uint16_t *)kMoeL1ZLat : z_m;
            for (uint32_t chp = 0u; chp < nchips; ++chp) {
                const auto *sp = (const uint32_t *)(NC_DEC_Y_L1_ADDR + chp * pack_bytes + g_bytes + m * 384u);
                auto *dp = (uint32_t *)(z_dst + chp * 192u);
                for (uint32_t i = 0u; i < 96u; ++i) {
                    dp[i] = sp[i];
                }
            }
            FENCE();
            uint32_t z_wr_t = 0u;
            bool z_async = false;
            if (moe_in_l1) {
                if (rank == 0u) {
                    gdp_copy_u32(kMoeL1ZLat + m * 1536u, (uint32_t)(uintptr_t)z_m, 384u);
                } else {
                    z_wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                    noc1_write_async(c.lead_noc1_coord, kMoeL1ZLat + m * 1536u, (uint32_t)(uintptr_t)z_m, 1536u, 0u,
                                     vc);
                    z_async = true;
                }
            } else if (!z_to_owner_l1) {
                z_wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                noc1_write_async(c.dram_noc1[0], moe_base + m * 1536u, (uint32_t)(uintptr_t)z_m, 1536u, 0u, vc);
                z_async = true;
            }

            dec_wait_vec_op(rseq);
            if (z_async) {
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - z_wr_t) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
            }

            moe_top10_norm(keys, scores, n_exp, t10->chosen, t10->wt);
            FENCE();
            if (defer_rh) {
                // Stage 64 B t10 directly on idle Core 64 so NcMoeRouteHdr is built in 0.0 us during shared_w1!
                noc0_write_sync(c.all_coords[64], kMoeL1T10 + m * 64u, (uint32_t)(uintptr_t)t10, 64u);
            } else if (rank == 0u) {
                auto *dst_t = (NcMoeTokTop10 *)(NC_DEC_SCRATCH_ADDR + m * 64u);
                *dst_t = *t10;
            } else {
                noc1_write_sync(c.lead_noc1_coord, NC_DEC_SCRATCH_ADDR + m * 64u, (uint32_t)(uintptr_t)t10, 64u, vc);
            }
            if (attn_gather_early) {
                if (rank == 0u) {
                    gdp_copy_u32(kAttnGatherL1, kRowNormOutL1, (NC_DIM * 2u) >> 2);
                    FENCE();
                } else {
                    noc1_write_sync(c.lead_noc1_coord, kAttnGatherL1 + rank * 6144u, kRowNormOutL1, 6144u, vc);
                }
            } else if (fuse_attn_late) {
                row32_launch_wide_read(attn_rl, kRowNormWL1, kRowNormOutL1);
            }
        }
        if (!defer_rh) {
            sync_chip();

            if (rank == 0u) {
                auto *rh = (NcMoeRouteHdr *)(rh_in_l1 ? kMoeL1Rh : (NC_DEC_SCRATCH_ADDR + 0x21000u));
                auto *exp_to_u = (uint16_t *)(NC_DEC_META_ADDR + 0x1C00u); // 512 * 2 = 1 KB
                build_moe_route_hdr((const NcMoeTokTop10 *)NC_DEC_SCRATCH_ADDR, m_rows, rh, exp_to_u);
                FENCE();
                if (!rh_in_l1) {
                    noc1_write_sync(c.dram_noc1[0], moe_base + 0x10000u, (uint32_t)(uintptr_t)rh,
                                    (sizeof(NcMoeRouteHdr) + 63u) & ~63u, 0u);
                }
            }
        }
        if (fuse_attn) {
            if (attn_gather_early) {
                sync_chip();
                parallel_tile_lead_to_xact(kAttnGatherL1, m_rows, NC_DIM);
            } else if (kDecModeB1 || m_rows <= 8u) {
                // M = 5..8 on nc >= 96 (defer_rh == true): kRowNormOutL1 was ALREADY ready at sync_chip() #1!
                // Overlap 96-core X_ACT tiling directly with par_route's tail (ZERO extra sync_chip()!).
                parallel_tile_from_owners_to_xact(kRowNormOutL1, m_rows, NC_DIM);
            } else {
                sync_chip();
                if (nc >= 96u) {
                    parallel_tile_from_owners_to_xact(kRowNormOutL1, m_rows, NC_DIM);
                } else {
                    if (rank < m_rows) {
                        if (rank == 0u) {
                            gdp_copy_u32(NC_DEC_Y_L1_ADDR, kRowNormOutL1, (NC_DIM * 2u) >> 2);
                            FENCE();
                        } else {
                            noc1_write_sync(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + rank * 6144u, kRowNormOutL1, 6144u,
                                            vc);
                        }
                    }
                    sync_chip();
                    parallel_tile_lead_to_xact(NC_DEC_Y_L1_ADDR, m_rows, NC_DIM);
                }
            }
            return;
        }
    } else if (rank == 0u) {
        // Fast single-core path for B1R1/m_rows <= 3 (ZERO DRAM writes, keeps z_lat + rh hot in Lead L1!)
        auto *z_full = (uint16_t *)kMoeL1ZLat;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            for (uint32_t chp = 0u; chp < nchips; ++chp) {
                const auto *sp = (const uint32_t *)(NC_DEC_Y_L1_ADDR + chp * pack_bytes + g_bytes + m * 384u);
                auto *dp = (uint32_t *)(z_full + m * 768u + chp * 192u);
                for (uint32_t i = 0u; i < 96u; ++i) {
                    dp[i] = sp[i];
                }
            }
        }

        auto *rh = (NcMoeRouteHdr *)kMoeL1Rh;
        rh->num_unique = 0u;
        auto *logits_all = (float *)(NC_DEC_SCRATCH_ADDR + 0x23000u);
        auto *scores = (float *)(NC_DEC_META_ADDR + 0x0800u);
        auto *keys = (float *)(NC_DEC_META_ADDR + 0x1000u);
        auto *t10_arr = (NcMoeTokTop10 *)(NC_DEC_META_ADDR + 0x1800u);
        auto *exp_to_u = (uint16_t *)(NC_DEC_META_ADDR + 0x2400u);

        for (uint32_t m = 0u; m < m_rows; ++m) {
            for (uint32_t chp = 0u; chp < nchips; ++chp) {
                const auto *gl = (const uint32_t *)(NC_DEC_Y_L1_ADDR + chp * pack_bytes + m * 512u);
                auto *dl = (uint32_t *)(logits_all + chp * 128u);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    dl[j] = gl[j];
                }
            }
            for (uint32_t e = n_exp; e < 512u; ++e) {
                logits_all[e] = -80.0f;
            }
            FENCE();

            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 0u;
            vd.n_rows = 32u;
            vd.src0_l1 = (uint32_t)(uintptr_t)logits_all;
            vd.src1_l1 = rbias_l1;
            vd.out0_l1 = (uint32_t)(uintptr_t)scores;
            vd.out1_l1 = (uint32_t)(uintptr_t)keys;
            dec_run_vec_op(NC_WCMD_SFPU_MOE_ROUTER);

            moe_top10_norm(keys, scores, n_exp, t10_arr[m].chosen, t10_arr[m].wt);
        }
        if (m_rows == 1u) {
            moe_fill_rh_m1(t10_arr[0].chosen, t10_arr[0].wt, rh);
        } else {
            build_moe_route_hdr(t10_arr, m_rows, rh, exp_to_u);
        }
        FENCE();
    }
    if (fuse_attn && kDecModeB1 && m_rows == 1u) {
        mcast_release();
        return;
    }
    if (!(skip_end_sync && defer_rh)) {
        sync_chip();
    }
}

// Phase B (Post-mixer): Barrier-free 120-core batched 5-RISC MoE (ONLY 2 barriers for ALL U routed experts!):
//   - Phase 1: Contiguous global sharding of U * 32 w1 strip-pairs (64B DRAM-aligned!) + fused SFPU clamped_relu2 ->
//   BF16
//   - sync_chip() #1
//   - Phase 2: Contiguous global sharding of U * 48 w2 strips (64B DRAM-aligned!) + fused SFPU row_scale -> FP32
//   - sync_chip() #2
//   - Phase 3: Parallel deterministic k=0..9 SFPU reduction -> FP32 AR -> SFPU routed_expert_norm -> up_proj -> SFPU
//   sum+AR
// On entry: x_ffn (from post-mixer R) is ALREADY tiled in X_ACT_L1!
// On exit: Lead Core NC_DEC_SCRATCH_ADDR holds AllReduced u_ffn [m_rows, 3072] BF16!
[[gnu::noinline, gnu::optimize("O2", "no-tree-loop-distribute-patterns")]] static void
stream_build_moe_route_hdr(const NcMoeTokTop10 *t_all, uint32_t m_rows, NcMoeRouteHdr *rh_loc) {
    // All working tables live on BRISC's 1-cycle 8 KiB LDM stack (~3.0 KiB; callers <= 1.4 KiB).
    union {
        uint32_t w[256];
        uint16_t h[512];
    } exp_map;
    uint16_t ldm_cnt[320];
    uint16_t ldm_off[320];
    uint16_t tok_uid[320];

    uint32_t *e32 = exp_map.w;
    for (uint32_t i = 0u; i < 64u; ++i) {
        e32[0] = 0xFFFFFFFFu;
        e32[1] = 0xFFFFFFFFu;
        e32[2] = 0xFFFFFFFFu;
        e32[3] = 0xFFFFFFFFu;
        e32 += 4u;
    }

    uint32_t n_uniq = 0u;
    uint32_t base_k = 0u;
    auto push_exp = [&](uint32_t e, uint32_t slot_idx) {
        uint32_t u_id = exp_map.h[e];
        if (u_id == 0xFFFFu) {
            u_id = n_uniq++;
            exp_map.h[e] = uint16_t(u_id);
            rh_loc->expert_id[u_id] = uint16_t(e);
            ldm_cnt[u_id] = 1u;
        } else {
            ldm_cnt[u_id] = uint16_t(ldm_cnt[u_id] + 1u);
        }
        tok_uid[slot_idx] = uint16_t(u_id);
    };
    for (uint32_t m = 0u; m < m_rows; ++m) {
        auto *fl = (volatile uint32_t *)(kDecFlagArr2 + m * 16u);
        while (*fl == 0u) {
        }
        *fl = 0u;
        FENCE();
        const auto *ch_src = (const volatile uint32_t *)(const void *)t_all[m].chosen;
        const uint32_t c0 = ch_src[0];
        const uint32_t c1 = ch_src[1];
        const uint32_t c2 = ch_src[2];
        const uint32_t c3 = ch_src[3];
        const uint32_t c4 = ch_src[4];
        uint32_t ch_w[5] = {c0, c1, c2, c3, c4};
        for (uint32_t p = 0u; p < 5u; ++p) {
            const uint32_t w = ch_w[p];
            push_exp(w & 0xFFFFu, base_k + 2u * p);
            push_exp(w >> 16, base_k + 2u * p + 1u);
        }
        base_k += NC_TOP_K;
    }
    rh_loc->num_unique = n_uniq;

    uint32_t cur_off = 0u;
    for (uint32_t u_id = 0u; u_id < n_uniq; ++u_id) {
        const uint32_t cnt = ldm_cnt[u_id];
        ldm_off[u_id] = uint16_t(cur_off);
        rh_loc->tok_off[u_id] = uint16_t(cur_off);
        rh_loc->tok_count[u_id] = uint16_t(cnt);
        cur_off += cnt;
    }

    base_k = 0u;
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const auto *wt_src = (const volatile uint32_t *)(const void *)t_all[m].wt;
        const uint32_t w0 = wt_src[0];
        const uint32_t w1 = wt_src[1];
        const uint32_t w2 = wt_src[2];
        const uint32_t w3 = wt_src[3];
        const uint32_t w4 = wt_src[4];
        const uint32_t w5 = wt_src[5];
        const uint32_t w6 = wt_src[6];
        const uint32_t w7 = wt_src[7];
        const uint32_t w8 = wt_src[8];
        const uint32_t w9 = wt_src[9];
        uint32_t wt_loc[NC_TOP_K] = {w0, w1, w2, w3, w4, w5, w6, w7, w8, w9};
        for (uint32_t k = 0u; k < NC_TOP_K; ++k) {
            const uint32_t u_id = tok_uid[base_k + k];
            const uint32_t dst_i = ldm_off[u_id];
            ldm_off[u_id] = uint16_t(dst_i + 1u);
            rh_loc->tok_idx[dst_i] = uint16_t(m);
            rh_loc->tok_slot[dst_i] = uint16_t(k);
            rh_loc->tok_wt[dst_i] = nc_math::u2f(wt_loc[k]);
        }
        base_k += NC_TOP_K;
    }
}

constexpr uint32_t kRhOffY = 0x0C000u; // +48 KiB inside 192 KiB Y_L1

// Shared per-token MoE router worker (rank 64..64+m_rows-1): runs either overlapped in GDP post-mixer
// WIDE_WRITE Step 0/1 (0.0 us critical path!) or inside run_moe_post_mixer (DSA+MoE / M<=3).
// Uses 64B/cyc NOC0 loopback self-read on quadrant hubs (eliminates ~2.2 us RV32I gdp_copy_u32 stall!).
[[gnu::noinline, gnu::optimize("Os")]] static void
moe_run_router_core(const NcLayerDesc &ld, const NcBlockMetaHdr &mh, uint32_t m_rows, const uint32_t sh_ldr[4],
                    uint32_t sh_nr, bool use_moe_quad, uint32_t ag_src_base, uint32_t z_arr_addr, uint32_t rh_arr_addr,
                    bool rect_sh_fast) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t nchips = c.num_chips;
    const uint32_t n_exp = nchips * 128u;
    const uint32_t pack_bytes = (m_rows * 896u + 255u) & ~255u;
    const uint32_t q_rows = (m_rows + 3u) >> 2;
    const uint32_t q_bytes_m = q_rows * 896u;
    const uint32_t rh_bytes = (sizeof(NcMoeRouteHdr) + 63u) & ~63u;
    const uint32_t m = rank - 64u;
    const bool rbias_pinned =
        (g_dec_moe_pinned && ld.block_idx < NC_NUM_BLOCKS && g_dec_moe_owner[ld.block_idx] < nc);
    const uint32_t rbias_base = rbias_pinned ? uint32_t(g_dec_moe_owner[ld.block_idx]) : 0xFFu;
    const uint32_t n_rb_rep = rbias_pinned ? (((nc - 1u - rbias_base) / 28u) + 1u) : 1u;
    const uint32_t rbias_owner = rbias_pinned ? (rbias_base + (m % n_rb_rep) * 28u) : 0xFFu;
    const bool rbias_self = rbias_pinned && (rbias_owner == rank);
    uint32_t my_q = 0u, loc_r = m;
    if (use_moe_quad) {
        while (loc_r >= q_rows) {
            loc_r -= q_rows;
            ++my_q;
        }
    }
    const uint32_t mhub = 64u + my_q * q_rows;
    const bool ag_self = use_moe_quad && (loc_r == 0u);
    const uint32_t ag_coord = use_moe_quad ? c.all_coords[mhub] : c.lead_coord;
    const uint32_t ag_stride = use_moe_quad ? q_bytes_m : pack_bytes;
    const uint32_t ag_row_off = (use_moe_quad ? loc_r : m) * 896u;
    const uint32_t rbias_loc = NC_DEC_SCRATCH_ADDR + 0x2000u;     // 2 KiB
    auto *logits_all = (float *)(NC_DEC_SCRATCH_ADDR + 0x3000u);  // 2 KiB
    auto *scores = (float *)(NC_DEC_SCRATCH_ADDR + 0x3800u);      // 2 KiB
    auto *keys = (float *)(NC_DEC_SCRATCH_ADDR + 0x4000u);        // 2 KiB
    auto *z_m = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x4800u);      // 1,536 B
    auto *t10 = (NcMoeTokTop10 *)(NC_DEC_SCRATCH_ADDR + 0x5000u); // 64 B

    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    uint32_t rd_mask = 0u;
    if (!rbias_self) {
        noc0_read_raw(rbias_pinned ? c.all_coords[rbias_owner] : c.dram_noc0[0],
                      rbias_pinned ? kMoePinRBiasL1 : (ld.meta_dram_addr + mh.off_router_bias), rbias_loc, 2048u, 4u,
                      vc);
        ++rd_t;
        rd_mask |= 0x10u;
    }
    for (uint32_t ci = 0u; ci < nchips; ++ci) {
        const uint32_t chp = (nchips > 1u) ? ((ci + m) & 3u) : 0u;
        const uint32_t src_a = (use_moe_quad && chp == c.chip_rank) ? (kMoeL1ZLat + ag_row_off)
                                                                    : (ag_src_base + chp * ag_stride + ag_row_off);
        const uint32_t dst_a = (uint32_t)(uintptr_t)(logits_all + chp * 128u);
        if (ag_self) {
            noc0_write_sync(g_my_noc0, dst_a, src_a, 512u);
        } else {
            noc0_read_raw(ag_coord, src_a, dst_a, 512u, ci, vc);
            ++rd_t;
            rd_mask |= (1u << ci);
        }
    }
    if (rd_mask != 0u) {
        dec_wait_noc0(rd_t, rd_mask);
    }
    for (uint32_t e = n_exp; e < 512u; ++e) {
        logits_all[e] = -80.0f;
    }
    FENCE();

    volatile NcVecOpDesc &vd = dec_vec_desc();
    vd.mode = 0u;
    vd.n_rows = 32u;
    vd.src0_l1 = (uint32_t)(uintptr_t)logits_all;
    vd.src1_l1 = rbias_self ? kMoePinRBiasL1 : rbias_loc;
    vd.out0_l1 = (uint32_t)(uintptr_t)scores;
    vd.out1_l1 = (uint32_t)(uintptr_t)keys;
    const uint32_t rseq = dec_launch_vec_op(NC_WCMD_SFPU_MOE_ROUTER);

    uint32_t z_rd_t = PHYS_RD32(kNoc0RdResp);
    for (uint32_t ci = 0u; ci < nchips; ++ci) {
        const uint32_t chp = (nchips > 1u) ? ((ci + m) & 3u) : 0u;
        const uint32_t src_a = (use_moe_quad && chp == c.chip_rank) ? (kMoeL1ZLat + ag_row_off)
                                                                    : (ag_src_base + chp * ag_stride + ag_row_off);
        const uint32_t dst_a = (uint32_t)(uintptr_t)(z_m + chp * 192u);
        if (ag_self) {
            noc0_write_sync(g_my_noc0, dst_a, src_a + 512u, 384u);
        } else {
            noc0_read_raw(ag_coord, src_a + 512u, dst_a, 384u, ci, vc);
            ++z_rd_t;
        }
    }
    if (!ag_self) {
        dec_wait_noc0(z_rd_t, (1u << nchips) - 1u);
    }
    for (uint32_t i = nchips * 192u; i < 768u; ++i) {
        z_m[i] = 0u;
    }
    FENCE();
    const uint32_t z_wr_t = PHYS_RD32(kNoc1WrAck) + sh_nr;
    for (uint32_t i = 0u; i < sh_nr; ++i) {
        const uint32_t ri = (sh_nr > 1u) ? ((i + m) % sh_nr) : 0u;
        noc1_write_async(c.all_coords[sh_ldr[ri]], NC_DEC_Y_L1_ADDR + m * 1536u, (uint32_t)(uintptr_t)z_m, 1536u, i,
                         vc);
    }

    dec_wait_vec_op(rseq);
    dec_wait_noc1(z_wr_t, (1u << sh_nr) - 1u);
    if (rect_sh_fast) {
        dec_atomic_inc_rect_leaders(sh_ldr, sh_nr, z_arr_addr, false);
    }
    moe_top10_norm(keys, scores, n_exp, t10->chosen, t10->wt);
    FENCE();

    if (m_rows == 1u) {
        auto *rh_loc = (NcMoeRouteHdr *)kMoeL1Rh;
        moe_fill_rh_m1(t10->chosen, t10->wt, rh_loc);
        FENCE();
        noc1_write_to_leaders(sh_ldr, sh_nr, NC_DEC_Y_L1_ADDR + kRhOffY, kMoeL1Rh, rh_bytes, vc,
                              rect_sh_fast ? rh_arr_addr : 0u);
    } else {
        noc1_write_sync(c.all_coords[96u], kMoeL1T10 + m * 64u, (uint32_t)(uintptr_t)t10, 64u, vc);
        noc1_write_sync(c.all_coords[96u], kDecFlagArr2 + m * 16u, kDecFlagOne, 4u, vc);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void
moe_run_rh_builder_core(uint32_t m_rows, const uint32_t sh_ldr[4], uint32_t sh_nr, uint32_t rh_arr_addr) {
    const uint32_t vc = cfg_ro().core_rank & 3u;
    const uint32_t rh_bytes = (sizeof(NcMoeRouteHdr) + 63u) & ~63u;
    auto *rh_loc = (NcMoeRouteHdr *)kMoeL1Rh;
    stream_build_moe_route_hdr((const NcMoeTokTop10 *)kMoeL1T10, m_rows, rh_loc);
    FENCE();
    noc1_write_to_leaders(sh_ldr, sh_nr, NC_DEC_Y_L1_ADDR + kRhOffY, kMoeL1Rh, rh_bytes, vc, rh_arr_addr);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_moe_post_mixer(const NcLayerDesc &ld, const NcBlockMetaHdr &mh,
                                                                      uint32_t m_rows, bool is_mtp = false,
                                                                      bool leave_ag_in_y_l1 = false,
                                                                      bool defer_ar = false, bool /*strip_major_arg*/ = false,
                                                                      bool deferred_moe_route = false,
                                                                      bool quad_hub_out = false) {
    constexpr bool strip_major = false;
    NC_DEC_ASSUME_M_OUT(m_rows);
    if (!is_mtp) {
        NC_DEC_ASSUME_M(m_rows);
    }
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t moe_base = c.scratch_dram_addr + kScrMoeWork;
    const uint32_t h1_dram_base = c.pf_scratch_dram_addr + kDecScr8MoeH1;
    const uint32_t expout_dram_base = c.pf_scratch_dram_addr + kDecScr8MoeExpOut;
    const bool moe_in_l1 = (kDecModeB1 || m_rows <= 8u);
    const bool z_to_owner_l1 = (kDecModeB8 && !moe_in_l1 && nc >= m_rows && m_rows <= 32u);
    const bool rh_in_l1 = (moe_in_l1 || z_to_owner_l1);
    // Fuse shared_w2 + up_proj locally in kMoeL1Shared (<= 4 KiB < kRowStream0L1) for ALL M = 1..32 on nc >= 48!
    const bool fuse_sh_up = ((nc >= 48u && !strip_major) || (strip_major && nc >= 96u));
    const bool shared_in_l1_lead = (moe_in_l1 && nc < 32u);
    const bool use_def_route = deferred_moe_route && (nc >= 97u) && !is_mtp && (m_rows <= 32u);
    // Wave A2/A3: overlap shared_w2 on ALL rank m_rows..nc-1 (104c at B8R2, 112c at B8R1, 119c at B1R1 -> 1..2 strips/core,
    // ZERO 3-strip tail!). At B8R4 (M=32, nc>=112), rank 32..nc-1 take exactly 2 strips (176) overlapped with Phase 3a+3b,
    // and 16 non-hub cores in 1..31 (skipping hubs 0,8,16,24) run 1 strip of shared_w2 + 1 strip of up_proj right after mcast!
    const bool overlap_sh2 =
        fuse_sh_up && !strip_major && (nc >= 96u) && (m_rows <= 32u) && (moe_in_l1 || use_def_route || z_to_owner_l1);
    const bool split_m32_tail = kDecModeB8 && overlap_sh2 && (m_rows == 32u) && (nc >= 112u);
    const uint32_t sh_base = m_rows;
    const uint32_t sh_nc = (nc > sh_base) ? (nc - sh_base) : 1u;
    uint32_t sh_s0 = 192u, sh_s1 = 192u;
    if (split_m32_tail) {
        const uint32_t hi_cores = nc - 32u;
        const uint32_t hi_strips = (hi_cores * 2u < 192u) ? (hi_cores * 2u) : 192u;
        const uint32_t rem_strips = 192u - hi_strips;
        if (rank >= 32u) {
            const uint32_t s = (rank - 32u) * 2u;
            if (s < 192u) {
                sh_s0 = s;
                sh_s1 = (s + 2u <= 192u) ? (s + 2u) : 192u;
            }
        } else if ((rank & 7u) != 0u) {
            const uint32_t nh_idx = rank - 1u - (rank >> 3);
            if (nh_idx < rem_strips) {
                sh_s0 = hi_strips + nh_idx;
                sh_s1 = sh_s0 + 1u;
            }
        }
    } else if (overlap_sh2) {
        if (rank >= sh_base) {
            sh_s0 = (192u * (rank - sh_base)) / sh_nc;
            sh_s1 = (192u * (rank - sh_base + 1u)) / sh_nc;
        }
    } else if (strip_major) {
        sh_s0 = rank * 2u;
        sh_s1 = (rank < 96u) ? (rank * 2u + 2u) : 192u;
    } else {
        sh_s0 = (192u * rank) / nc;
        sh_s1 = (192u * (rank + 1u)) / nc;
    }
    const uint32_t sh_ns = (sh_s1 > sh_s0) ? (sh_s1 - sh_s0) : 0u;
    const uint32_t sh_rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);
    const bool fuse_up_mvmul = kDecModeB8 && fuse_sh_up && !strip_major && (m_rows >= 8u) && (sh_ns * sh_rg <= 16u);
    const uint32_t sh_copy_nw = fuse_up_mvmul ? (sh_rg * 64u) : (m_rows * 8u);
    const uint32_t rh_bytes = (sizeof(NcMoeRouteHdr) + 63u) & ~63u;
    const bool defer_rh = (!use_def_route && rh_in_l1 && m_rows >= 2u && nc >= 65u);
    const bool pre_routed = g_moe_pre_routed && !is_mtp;
    if (!is_mtp) {
        g_moe_pre_routed = false;
    }

    // 1. Shared expert FIRST (while x_ffn is ALREADY sitting hot in X_ACT_L1!):
    //    shared_w1 (64 strips = 1024 cols/chip, K=3072) on 64 non-leader cores (when rect_sh_fast, rect leaders 0/6
    //    remap onto idle 97/98 so leaders mcast z_lat + rh 100% OVERLAPPED with shared_w1!).
    const uint32_t wf_sh1 = nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W1);
    const uint32_t wf_sh2 = nc_ld_wfmt_dense(ld, NC_WFMT_BIT_FFN_W2);
    auto run_sh2_to_l1 = [&](bool use_reclaim) __attribute__((noinline, optimize("Os"))) {
        if (use_reclaim) {
            *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = NC_DEC2_RECLAIM_RING_ADDR;
            FENCE();
        }
        auto *sh_loc = (uint32_t *)kMoeL1Shared; // strip-major [sh_ns, sh_copy_nw] <= 4 KiB
        const uint32_t nw = sh_copy_nw;
        run_local_dec_mvmul(ld.ffn_w2_addr, sh_s0, sh_ns, 1024u >> 4, wf_sh2, m_rows, 0u, 3u, nullptr,
                            [&](uint32_t loc_s, uint32_t, const void *out_ptr) {
                                gdp_copy_u32((uint32_t)(uintptr_t)(sh_loc + loc_s * nw), (uint32_t)(uintptr_t)out_ptr,
                                             nw);
                            });
        if (use_reclaim) {
            *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
            FENCE();
        }
    };
    const uint32_t tm_sh = wall_clock();
    const bool rect_sh_fast = overlap_sh2 && use_def_route;
    uint32_t sh_ldr[4] = {0u, 0u, 0u, 0u};
    bool sh_is_ldr = false;
    const uint32_t sh_my_ri = rect_sh_fast ? dec_rect_leaders(sh_ldr, sh_is_ldr) : 0u;
    const uint32_t sh_nr = rect_sh_fast ? c.num_rects : 1u;
    const uint32_t sh_ep = rect_sh_fast ? (++g_rect_mcast_epoch) : 0u;
    const uint32_t z_bytes = m_rows * 768u * 2u;
    const uint32_t sh1_x_bytes = (m_rows == 1u) ? 2048u : (((m_rows + 7u) >> 3) * 64u * 256u);
    static_assert(NC_DEC_SCRATCH_ADDR + 4u * 64u * 256u <= kMoeAgDstL1_Lo, "shared_w1 X_ACT overlaps kMoeAgDstL1_Lo");
    const uint32_t sh1_remap = rect_sh_fast ? dec_sh1_remap_strip(rank, nc) : 0xFFFFFFFFu;
    const bool sh1_remapped = rect_sh_fast && (nc >= 97u + sh_nr) && (sh_nr > 0u && sh_nr <= 2u) &&
                              (sh_ldr[0] < 64u) && (sh_nr < 2u || sh_ldr[1] < 64u);
    const uint32_t sh1_eff_rank = (sh1_remap != 0xFFFFFFFFu) ? sh1_remap : rank;
    auto mcast_pre_routed = [&]() {
        g_moe_rt_z_epoch += m_rows;
        g_moe_rt_rh_epoch += 1u;
        const uint32_t zt = g_moe_rt_z_epoch;
        while ((int32_t)(*(const volatile uint32_t *)kDecMoeRtZArr - zt) < 0) {
            FENCE();
        }
        FENCE();
        noc0_mcast_rect(sh_my_ri, NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, z_bytes, false);
        const uint32_t rht = g_moe_rt_rh_epoch;
        while ((int32_t)(*(const volatile uint32_t *)kDecMoeRtRhArr - rht) < 0) {
            FENCE();
        }
        FENCE();
        noc0_mcast_rect(sh_my_ri, NC_DEC_Y_L1_ADDR + kRhOffY, NC_DEC_Y_L1_ADDR + kRhOffY, rh_bytes, false);
    };
    if (rect_sh_fast && pre_routed && sh1_remapped && sh_is_ldr) {
        // Leaders run 0 shared_w1 strips -> mcast pre-routed z_lat + rh IMMEDIATELY overlapped with shared_w1!
        mcast_pre_routed();
    }
    run_mvmul_strips(ld.ffn_w1_addr, 64u, NC_DIM >> 4, wf_sh1, m_rows, 0u,
                     rect_sh_fast ? OutSink::RectLeadersXActRelu2 : OutSink::LeadL1XActRelu2,
                     rect_sh_fast ? NC_DEC2_RECLAIM_RING_ADDR : NC_DEC_SCRATCH_ADDR, 1024u, 0u, nullptr, 0u, sh1_remap);
    if (rect_sh_fast && sh1_eff_rank < 64u) {
        for (uint32_t i = 0u; i < sh_nr; ++i) {
            const uint32_t ri = (sh_nr > 1u) ? ((i + rank) % sh_nr) : 0u;
            const uint32_t ldr = sh_ldr[ri];
            if (rank != ldr) {
                noc1_atomic_inc(c.all_coords[ldr], kDecRectGrpArr + 0u);
            }
        }
    }
    if (use_def_route && !pre_routed) {
        const bool use_moe_quad = !strip_major && dec_use_moe_ag_quad(m_rows, c.num_chips, nc);
        const uint32_t ag_src_base = (use_moe_quad || !moe_in_l1) ? kMoeAgDstL1_Hi : kMoeAgDstL1_Lo;
        if (rank >= 64u && rank < 64u + m_rows) {
            moe_run_router_core(ld, mh, m_rows, sh_ldr, sh_nr, use_moe_quad, ag_src_base, kDecRectGrpArr + 16u,
                                kDecRectGrpArr + 32u, rect_sh_fast);
        } else if (m_rows >= 2u && rank == 96u) {
            moe_run_rh_builder_core(m_rows, sh_ldr, sh_nr, rect_sh_fast ? (kDecRectGrpArr + 32u) : 0u);
        }
    } else if (defer_rh && rank == 64u) {
        auto *rh_loc = (NcMoeRouteHdr *)kMoeL1Rh;
        auto *exp_to_u = (uint16_t *)(NC_DEC_META_ADDR + 0x1C00u); // 512 * 2 = 1 KiB
        build_moe_route_hdr((const NcMoeTokTop10 *)kMoeL1T10, m_rows, rh_loc, exp_to_u);
        FENCE();
        noc1_write_sync(c.lead_noc1_coord, kMoeL1Rh, kMoeL1Rh, rh_bytes, vc);
    }
    if (fuse_sh_up && z_to_owner_l1 && !use_def_route) {
        // Overlap M = 9..32 z_lat gather (1,536 B/owner -> Core 0 Y_L1) with shared_w1 tail / defer_rh!
        if (rank == 0u) {
            gdp_copy_u32(NC_DEC_Y_L1_ADDR, kMoeL1ZLat, 384u);
            FENCE();
        } else if (rank < m_rows) {
            noc1_write_sync(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + rank * 1536u, kMoeL1ZLat, 1536u, vc);
        }
    }
    auto *z_lat = (uint16_t *)NC_DEC_Y_L1_ADDR;
    auto *rh = (NcMoeRouteHdr *)(NC_DEC_Y_L1_ADDR + kRhOffY);
    uint32_t tm_p1 = 0u;
    if (rect_sh_fast) {
        // 3-stage overlapped disjoint-rect parallel mcast (ZERO sync_chip, ZERO mcast_release!):
        if (sh_is_ldr) {
            const uint32_t sh1_expect = sh1_remapped ? 64u : 63u;
            if (pre_routed) {
                if (!sh1_remapped) {
                    mcast_pre_routed();
                }
                rect_leader_wait_and_mcast(sh_my_ri, 0u, sh1_expect, NC_DEC2_RECLAIM_RING_ADDR, sh1_x_bytes);
            } else if (sh1_remapped) {
                // Non-pre-routed (DSA+MoE / M<=3): overlap z_lat mcast behind shared_w1 tail!
                rect_leader_wait_and_mcast(sh_my_ri, 1u, m_rows, NC_DEC_Y_L1_ADDR, z_bytes);
                rect_leader_wait_and_mcast(sh_my_ri, 0u, sh1_expect, NC_DEC2_RECLAIM_RING_ADDR, sh1_x_bytes);
                rect_leader_wait_and_mcast(sh_my_ri, 2u, 1u, NC_DEC_Y_L1_ADDR + kRhOffY, rh_bytes);
            } else {
                rect_leader_wait_and_mcast(sh_my_ri, 0u, sh1_expect, NC_DEC2_RECLAIM_RING_ADDR, sh1_x_bytes);
                rect_leader_wait_and_mcast(sh_my_ri, 1u, m_rows, NC_DEC_Y_L1_ADDR, z_bytes);
                rect_leader_wait_and_mcast(sh_my_ri, 2u, 1u, NC_DEC_Y_L1_ADDR + kRhOffY, rh_bytes);
            }
        }
        rect_epoch_release(sh_is_ldr, sh_my_ri, sh_ep);
        nc_prof_add(rank, 7u, wall_clock() - tm_sh);
        tm_p1 = wall_clock();
    } else {
        sync_chip();
        if (fuse_sh_up && (moe_in_l1 || use_def_route || z_to_owner_l1)) {
        // Ultra-fast ZERO-BARRIER, ZERO-TRANSPOSE shared_w2 -> Phase 1 path for ALL M = 1..32 (row32 & dim96)!
        // Core 0 SCRATCH ALREADY holds tiled X_ACT [rg][64][8][16] -> single mcast_release() wave with z_lat & rh!
        // When overlap_sh2: mcast sh1_x into reclaimed 0x0C0000..0x0D0000 and run shared_w2 on rank 32..95
        // overlapped with Phase 3a/3b (0.000 ms critical path)!
        const uint32_t sh1_dst_l1 = overlap_sh2 ? NC_DEC2_RECLAIM_RING_ADDR : NC_DEC_X_ACT_ADDR;
        if (rank == 0u) {
            noc0_mcast_all(sh1_dst_l1, NC_DEC_SCRATCH_ADDR, sh1_x_bytes, true);
            if (use_def_route) {
                noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, z_bytes, false);
                noc0_mcast_all(NC_DEC_Y_L1_ADDR + kRhOffY, NC_DEC_Y_L1_ADDR + kRhOffY, rh_bytes, false);
            } else if (z_to_owner_l1) {
                noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, z_bytes, false);
                noc0_mcast_all(NC_DEC_Y_L1_ADDR + kRhOffY, kMoeL1Rh, rh_bytes, true);
            } else {
                noc0_mcast_all(NC_DEC_Y_L1_ADDR, kMoeL1ZLat, z_bytes, true);
                noc0_mcast_all(NC_DEC_Y_L1_ADDR + kRhOffY, kMoeL1Rh, rh_bytes, true);
            }
        }
        mcast_release();
        if (!overlap_sh2 && sh_ns > 0u) {
            run_sh2_to_l1(false);
        }
        nc_prof_add(rank, 7u, wall_clock() - tm_sh);
        tm_p1 = wall_clock();
    } else if (fuse_sh_up) {
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_SCRATCH_ADDR, sh1_x_bytes, true);
        }
        mcast_release();
        if (sh_ns > 0u) {
            run_sh2_to_l1(false);
        }
        sync_chip();
        nc_prof_add(rank, 7u, wall_clock() - tm_sh);
        tm_p1 = wall_clock();
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], moe_base, NC_DEC_Y_L1_ADDR, z_bytes);
            noc0_read_sync(c.dram_noc0[0], moe_base + 0x10000u, NC_DEC_Y_L1_ADDR + kRhOffY, rh_bytes);
            noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, z_bytes);
            noc0_mcast_all(NC_DEC_Y_L1_ADDR + kRhOffY, NC_DEC_Y_L1_ADDR + kRhOffY, rh_bytes);
        }
        sync_chip();
    } else if (shared_in_l1_lead) {
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_SCRATCH_ADDR, sh1_x_bytes, true);
        }
        mcast_release();
        run_mvmul_strips(ld.ffn_w2_addr, 192u, 1024u >> 4, wf_sh2, m_rows, 0u, OutSink::LeadL1Bf16, kMoeL1Shared,
                         NC_DIM);
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_Y_L1_ADDR, kMoeL1ZLat, z_bytes, true);
            noc0_mcast_all(NC_DEC_Y_L1_ADDR + kRhOffY, kMoeL1Rh, rh_bytes, true);
        }
        sync_chip();
        nc_prof_add(rank, 7u, wall_clock() - tm_sh);
        tm_p1 = wall_clock();
    } else {
        if (rank == 0u) {
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_SCRATCH_ADDR, sh1_x_bytes, true);
        }
        mcast_release();
        run_mvmul_strips(ld.ffn_w2_addr, 192u, 1024u >> 4, wf_sh2, m_rows, 0u, OutSink::DramCh0Bf16,
                         moe_base + 0x60000u, NC_DIM);
        if (z_to_owner_l1) {
            if (rank == 0u) {
                gdp_copy_u32(NC_DEC_Y_L1_ADDR, kMoeL1ZLat, 384u);
                FENCE();
            } else if (rank < m_rows) {
                noc1_write_sync(c.lead_noc1_coord, NC_DEC_Y_L1_ADDR + rank * 1536u, kMoeL1ZLat, 1536u, vc);
            }
        }
        sync_chip();
        nc_prof_add(rank, 7u, wall_clock() - tm_sh);
        tm_p1 = wall_clock();
        if (rank == 0u) {
            if (moe_in_l1) {
                noc0_mcast_all(NC_DEC_Y_L1_ADDR, kMoeL1ZLat, z_bytes, true);
                noc0_mcast_all(NC_DEC_Y_L1_ADDR + kRhOffY, kMoeL1Rh, rh_bytes, true);
            } else if (z_to_owner_l1) {
                noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, z_bytes, false);
                noc0_mcast_all(NC_DEC_Y_L1_ADDR + kRhOffY, kMoeL1Rh, rh_bytes, true);
            } else {
                noc0_read_sync(c.dram_noc0[0], moe_base, NC_DEC_Y_L1_ADDR, z_bytes);
                noc0_read_sync(c.dram_noc0[0], moe_base + 0x10000u, NC_DEC_Y_L1_ADDR + kRhOffY, rh_bytes);
                noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, z_bytes);
                noc0_mcast_all(NC_DEC_Y_L1_ADDR + kRhOffY, NC_DEC_Y_L1_ADDR + kRhOffY, rh_bytes);
            }
        }
        mcast_release();
    }
    }

    const uint32_t num_u = rh->num_unique;
    nc_prof_add(rank, 15u, num_u);
    const uint32_t wf_exp1 = nc_ld_wfmt_expert(ld, NC_WFMT_BIT_EXP_W1);
    const uint32_t wf_exp2 = nc_ld_wfmt_expert(ld, NC_WFMT_BIT_EXP_W2);
    const uint32_t w1_exp_ch_b = 8u * ((wf_exp1 == NC_WFMT_BFP4) ? (768u * 9u) : (768u * 17u));
    const uint32_t w2_exp_ch_b = 6u * ((wf_exp2 == NC_WFMT_BFP4) ? (1024u * 9u) : (1024u * 17u));

#ifdef NC_DEC_MODE_B1
    const bool expout_in_l1 = (m_rows == 1u);
#else
    constexpr bool expout_in_l1 = false;
#endif
    const bool expout_to_owner_l1 = (nc >= m_rows && m_rows <= 32u);
    constexpr uint32_t kH1StripeL1 = NC_DEC_SCRATCH_ADDR + 0x38000u; // 16 KiB = 8 slots x 2 KiB (0x11C000..0x120000!)
    static_assert(kH1StripeL1 + 8u * 2048u <= kGdpPinBaseL1, "kH1StripeL1 overlaps GDP pin region");
    constexpr uint32_t kExpOutL1 = NC_DEC_SCRATCH_ADDR + 0x30000u; // 30 KiB (0x114000..0x11B800 < kH1StripeL1!)
    static_assert(kExpOutL1 + NC_TOP_K * 3072u <= kH1StripeL1, "kExpOutL1 overlaps kH1StripeL1");

    // ========================================================================
    // Phase 1: Load-weighted global sharding of U * 64 single w1 strips when h1_in_l1 (ALL M = 1..32 on nc >= 40!),
    //          or U * 32 strip-pairs (64B DRAM aligned) on small grids (< 40 cores & M > 6).
    //          Fused TRISC1 SFPU clamped_relu2 -> RNE BF16 -> Core (ridx % nc) slot (ridx / nc) L1 (ZERO DRAM!)
    // ========================================================================
    const bool h1_in_l1 = (m_rows * NC_TOP_K <= nc * 8u);
    auto h1_owner_slot = [&](uint32_t ridx, uint32_t &owner_out, uint32_t &slot_out) {
        uint32_t o = ridx;
        uint32_t s = 0u;
        while (o >= nc) {
            o -= nc;
            ++s;
        }
        owner_out = o;
        slot_out = s;
    };
    {
        const uint32_t units_per_u = h1_in_l1 ? 64u : 32u;
        uint32_t p_beg = 0u, p_end = 0u;
        if (kDecModeB1 && m_rows == 1u) {
            const uint32_t total_u = num_u * units_per_u;
            p_beg = (total_u * rank) / nc;
            p_end = (total_u * (rank + 1u)) / nc;
        } else {
            nc_math::moe_weighted_shard_phase(rh->tok_count, num_u, units_per_u, rank, nc, false, p_beg, p_end);
        }
        if (kDecModeB1 && m_rows == 1u && p_beg < p_end) {
            // B1R1: z_lat[0, 0..767] is identical for every expert — tile ONCE!
            tile_x_to_l1(z_lat, 1u, 768u);
        }
        uint16_t *h1_buf[2] = {(uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x10000u),
                               (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x20000u)}; // 2 x 64 KiB (< kExpOutL1!)
        uint32_t p1_wr_issued = PHYS_RD32(kNoc1WrAck);
        uint32_t p1_buf_tgt[2] = {0u, 0u};
        bool p1_buf_pend[2] = {false, false};
        uint32_t p1_buf = 0u;
        bool p1_xbase = false;

        auto drain_p1_buf = [&](uint32_t b) {
            if (p1_buf_pend[b]) {
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - p1_buf_tgt[b]) < 0) {
                }
                const uint32_t id0 = b << 2;
                for (uint32_t id = id0; id < id0 + 4u; ++id) {
                    while (!noc_id_idle(kNoc1, id)) {
                    }
                }
                p1_buf_pend[b] = false;
            }
        };

        uint32_t p = p_beg;
        while (p < p_end) {
            const uint32_t u_id = h1_in_l1 ? (p >> 6) : (p >> 5);
            const uint32_t u_lo = h1_in_l1 ? (p & 63u) : (p & 31u);
            const uint32_t u_end = h1_in_l1 ? ((u_id + 1u) << 6) : ((u_id + 1u) << 5);
            const uint32_t u_hi = ((p_end < u_end) ? p_end : u_end) - (h1_in_l1 ? (u_id << 6) : (u_id << 5));
            const uint32_t n_u = u_hi - u_lo;
            const uint32_t s_lo = h1_in_l1 ? u_lo : (u_lo << 1);
            const uint32_t n_strips = h1_in_l1 ? n_u : (n_u << 1);
            const uint32_t e = rh->expert_id[u_id];
            const uint32_t m_e = rh->tok_count[u_id];
            const uint32_t off = rh->tok_off[u_id];

            if (kDecModeB8 || m_rows > 1u) {
                if (m_e == 1u) {
                    // Zero-copy m_e == 1 via NC_DEC2_X_BASE_ADDR directly into z_lat[tok] (ZERO copy/NOC0)!
                    *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR =
                        (uint32_t)(uintptr_t)(z_lat + rh->tok_idx[off] * 768u);
                    p1_xbase = true;
                    FENCE();
                } else {
                    if (p1_xbase) {
                        *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
                        p1_xbase = false;
                        FENCE();
                    }
                    if (m_e == 2u) {
                        tile_2rows_direct_to_xact(z_lat + rh->tok_idx[off + 0u] * 768u,
                                                  z_lat + rh->tok_idx[off + 1u] * 768u, 48u);
                    } else {
                        local_tile_x_5r(z_lat, m_e, 768u, /*nozero=*/true, &rh->tok_idx[off]);
                    }
                }
            }

            drain_p1_buf(p1_buf);
            uint16_t *h1_stage = h1_buf[p1_buf];
            const uint32_t id0 = p1_buf << 2;
            const uint32_t row_stride_u16 = n_strips * 16u;
            run_local_dec_mvmul(ld.moe_exp_w1_addr + e * w1_exp_ch_b, s_lo, n_strips, 48u, wf_exp1, m_e, e & 7u,
                                /*act_mode=*/1u, nullptr,
                                [&](uint32_t loc_s, uint32_t /*global_s*/, const void *out_ptr) {
                                    const auto *src_u8 = (const uint8_t *)out_ptr;
                                    for (uint32_t j = 0u; j < m_e; ++j) {
                                        const auto *s32 = (const uint32_t *)(src_u8 + j * 32u);
                                        auto *d32 = (uint32_t *)(h1_stage + j * row_stride_u16 + loc_s * 16u);
                                        for (uint32_t k = 0u; k < 8u; ++k) {
                                            d32[k] = s32[k];
                                        }
                                    }
                                });
            FENCE();

            const uint32_t wr_bytes = n_strips * 32u;
            bool issued_any = false;
            if (h1_in_l1) {
                for (uint32_t j = 0u; j < m_e; ++j) {
                    uint32_t owner = 0u, slot = 0u;
                    h1_owner_slot(off + j, owner, slot);
                    const uint32_t dst_off = kH1StripeL1 + slot * 2048u + s_lo * 32u;
                    const uint32_t src_addr = (uint32_t)(uintptr_t)(h1_stage + j * row_stride_u16);
                    if (owner == rank) {
                        gdp_copy_u32(dst_off, src_addr, wr_bytes >> 2);
                    } else {
                        while ((uint32_t)(p1_wr_issued - PHYS_RD32(kNoc1WrAck)) >= 6u) {
                        }
                        const uint32_t id = id0 + (j & 3u);
                        if (j >= 4u) {
                            while (!noc_id_idle(kNoc1, id)) {
                            }
                        }
                        noc1_write_async(c.all_coords[owner], dst_off, src_addr, wr_bytes, id, vc);
                        ++p1_wr_issued;
                        issued_any = true;
                    }
                }
            } else {
                for (uint32_t j = 0u; j < m_e; ++j) {
                    while ((uint32_t)(p1_wr_issued - PHYS_RD32(kNoc1WrAck)) >= 3u) {
                    }
                    const uint32_t id = id0 + (j & 3u);
                    if (j >= 4u) {
                        while (!noc_id_idle(kNoc1, id)) {
                        }
                    }
                    const uint32_t ridx = off + j;
                    const uint32_t dram_addr = h1_dram_base + (ridx >> 3) * 2048u + s_lo * 32u;
                    noc1_write_async(c.dram_noc1[ridx & 7u], dram_addr,
                                     (uint32_t)(uintptr_t)(h1_stage + j * row_stride_u16), wr_bytes, id, vc);
                    ++p1_wr_issued;
                    issued_any = true;
                }
            }
            if (issued_any) {
                p1_buf_tgt[p1_buf] = p1_wr_issued;
                p1_buf_pend[p1_buf] = true;
            }
            p1_buf ^= 1u;
            p += n_u;
        }
        drain_p1_buf(0u);
        drain_p1_buf(1u);
        if (p1_xbase) {
            *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
            FENCE();
        }
    }
    sync_chip(); // Barrier #1: all H1 strips landed!
    nc_prof_add(rank, 8u, wall_clock() - tm_p1);

    // ========================================================================
    // Phase 2: Global contiguous sharding of U * 48 w2 strips (64 B each!)
    //          Fused TRISC1 SFPU row_scale -> FP32 -> Owner Core L1 (ALL M = 1..32 on nc >= m_rows, ZERO DRAM!)
    // ========================================================================
    const uint32_t tm_p2 = wall_clock();
    {
        uint32_t g_beg = 0u, g_end = 0u;
        if (m_rows == 1u) {
            const uint32_t total_w2 = num_u * 48u;
            g_beg = (total_w2 * rank) / nc;
            g_end = (total_w2 * (rank + 1u)) / nc;
        } else {
            nc_math::moe_weighted_shard_phase(rh->tok_count, num_u, 48u, rank, nc, true, g_beg, g_end);
        }
        auto *h1_e = (uint16_t *)NC_DEC_SCRATCH_ADDR; // <= 64 KiB (0x0E4000..0x0F4000)
        float *y_buf[2] = {(float *)(NC_DEC_SCRATCH_ADDR + 0x10000u),
                           (float *)(NC_DEC_SCRATCH_ADDR + 0x20000u)}; // 2 x 64 KiB (< kExpOutL1!)
        uint32_t p2_wr_issued = PHYS_RD32(kNoc1WrAck);
        uint32_t p2_buf_tgt[2] = {0u, 0u};
        bool p2_buf_pend[2] = {false, false};
        uint32_t p2_buf = 0u;
        bool p2_xbase = false;

        auto drain_p2_buf = [&](uint32_t b) {
            if (p2_buf_pend[b]) {
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - p2_buf_tgt[b]) < 0) {
                }
                const uint32_t id0 = b << 2;
                for (uint32_t id = id0; id < id0 + 4u; ++id) {
                    while (!noc_id_idle(kNoc1, id)) {
                    }
                }
                p2_buf_pend[b] = false;
            }
        };

        uint32_t p2_prev_uid = 0xFFFFFFFFu;
        uint32_t g = g_beg;
        while (g < g_end) {
            const uint32_t u_id = g / 48u;
            const uint32_t s_lo = g - u_id * 48u;
            const uint32_t u_end = (u_id + 1u) * 48u;
            const uint32_t s_hi = ((g_end < u_end) ? g_end : u_end) - u_id * 48u;
            const uint32_t e = rh->expert_id[u_id];
            const uint32_t m_e = rh->tok_count[u_id];
            const uint32_t off = rh->tok_off[u_id];
            const uint32_t max_ns = 1024u / m_e; // Guarantee m_e * n_s * 64 B <= 64 KiB (fits double-buffered y_buf!)
            const uint32_t n_s = ((s_hi - s_lo) <= max_ns) ? (s_hi - s_lo) : max_ns;

            // Zero-dispatch m_e == 1 fast path; skip redundant h1_e read+tile when a hot expert splits across n_s!
            if (u_id != p2_prev_uid) {
                p2_prev_uid = u_id;
                if (m_e == 1u) {
                    const uint32_t ridx = off;
                    if (h1_in_l1) {
                        uint32_t owner = 0u, slot = 0u;
                        h1_owner_slot(ridx, owner, slot);
                        const uint32_t src_h1 = kH1StripeL1 + slot * 2048u;
                        if (owner == rank) {
                            *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = src_h1;
                            p2_xbase = true;
                            FENCE();
                        } else {
                            if (p2_xbase) {
                                *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
                                p2_xbase = false;
                                FENCE();
                            }
                            noc0_read_sync(c.all_coords[owner], src_h1, NC_DEC_X_ACT_ADDR, 2048u);
                            FENCE();
                        }
                    } else {
                        if (p2_xbase) {
                            *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
                            p2_xbase = false;
                            FENCE();
                        }
                        noc0_read_sync(c.dram_noc0[ridx & 7u], h1_dram_base + (ridx >> 3) * 2048u, NC_DEC_X_ACT_ADDR,
                                       2048u);
                        FENCE();
                    }
                } else {
                    if (p2_xbase) {
                        *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
                        p2_xbase = false;
                        FENCE();
                    }
                    // Pipelined NOC0 read of h1_e[0..m_e-1, 1024] BF16 (6-in-flight L1 / 4-in-flight DRAM)!
                    const uint32_t max_rd = h1_in_l1 ? 6u : 4u;
                    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                    uint32_t issued = 0u, done = 0u;
                    uint32_t tgt[8]{};
                    uint8_t is_noc[8]{};
                    while (done < m_e) {
                        while (issued < m_e && (issued - done) < max_rd) {
                            const uint32_t ridx = off + issued;
                            const uint32_t sl = issued & 7u;
                            const uint32_t dst_h1 = (uint32_t)(uintptr_t)(h1_e + issued * 1024u);
                            if (h1_in_l1) {
                                uint32_t owner = 0u, slot = 0u;
                                h1_owner_slot(ridx, owner, slot);
                                const uint32_t src_h1 = kH1StripeL1 + slot * 2048u;
                                if (owner == rank) {
                                    gdp_copy_u32(dst_h1, src_h1, 512u);
                                    is_noc[sl] = 0u;
                                } else {
                                    noc0_read_chunked(c.all_coords[owner], src_h1, dst_h1, 2048u, sl, vc, rd_t);
                                    tgt[sl] = rd_t;
                                    is_noc[sl] = 1u;
                                }
                            } else {
                                noc0_read_chunked(c.dram_noc0[ridx & 7u], h1_dram_base + (ridx >> 3) * 2048u, dst_h1,
                                                  2048u, sl, vc, rd_t);
                                tgt[sl] = rd_t;
                                is_noc[sl] = 1u;
                            }
                            ++issued;
                        }
                        const uint32_t ds = done & 7u;
                        if (is_noc[ds]) {
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt[ds]) < 0 || !noc_id_idle(kNoc0, ds)) {
                            }
                        }
                        ++done;
                    }
                    if (m_e == 2u) {
                        tile_2rows_direct_to_xact(h1_e, h1_e + 1024u, 64u);
                    } else {
                        local_tile_x_5r(h1_e, m_e, 1024u, /*nozero=*/true);
                    }
                }
            }

            drain_p2_buf(p2_buf);
            float *y_stage = y_buf[p2_buf];
            const uint32_t id0 = p2_buf << 2;
            const uint32_t row_stride_f = n_s * 16u; // multiple of 16 floats = 64 B!
            run_local_dec_mvmul(ld.moe_exp_w2_addr + e * w2_exp_ch_b, s_lo, n_s, 64u, wf_exp2, m_e, e & 7u,
                                /*act_mode=*/2u, &rh->tok_wt[off],
                                [&](uint32_t loc_s, uint32_t /*global_s*/, const void *out_ptr) {
                                    const auto *src_u8 = (const uint8_t *)out_ptr;
                                    for (uint32_t j = 0u; j < m_e; ++j) {
                                        const auto *s32 = (const uint32_t *)(src_u8 + j * 64u);
                                        auto *d32 = (uint32_t *)(y_stage + j * row_stride_f + loc_s * 16u);
                                        for (uint32_t k = 0u; k < 16u; ++k) {
                                            d32[k] = s32[k];
                                        }
                                    }
                                });
            FENCE();

            const uint32_t wr_bytes = n_s * 64u;
            bool issued_any = false;
            if (expout_to_owner_l1) {
                for (uint32_t j = 0u; j < m_e; ++j) {
                    const uint32_t tok = rh->tok_idx[off + j];
                    const uint32_t slot = rh->tok_slot[off + j];
                    const uint32_t dst_l1 = kExpOutL1 + slot * 3072u + s_lo * 64u;
                    const uint32_t src_addr = (uint32_t)(uintptr_t)(y_stage + j * row_stride_f);
                    if (tok == rank) {
                        gdp_copy_u32(dst_l1, src_addr, n_s * 16u);
                    } else {
                        while ((uint32_t)(p2_wr_issued - PHYS_RD32(kNoc1WrAck)) >= 6u) {
                        }
                        const uint32_t id = id0 + (j & 3u);
                        if (j >= 4u) {
                            while (!noc_id_idle(kNoc1, id)) {
                            }
                        }
                        noc1_write_async(c.all_coords[tok], dst_l1, src_addr, wr_bytes, id, vc);
                        ++p2_wr_issued;
                        issued_any = true;
                    }
                }
            } else {
                for (uint32_t j = 0u; j < m_e; ++j) {
                    while ((uint32_t)(p2_wr_issued - PHYS_RD32(kNoc1WrAck)) >= 3u) {
                    }
                    const uint32_t id = id0 + (j & 3u);
                    if (j >= 4u) {
                        while (!noc_id_idle(kNoc1, id)) {
                        }
                    }
                    const uint32_t slot_id = rh->tok_idx[off + j] * NC_TOP_K + rh->tok_slot[off + j];
                    const uint32_t dram_addr = expout_dram_base + (slot_id >> 3) * 3072u + s_lo * 64u;
                    noc1_write_async(c.dram_noc1[slot_id & 7u], dram_addr,
                                     (uint32_t)(uintptr_t)(y_stage + j * row_stride_f), wr_bytes, id, vc);
                    ++p2_wr_issued;
                    issued_any = true;
                }
            }
            if (issued_any) {
                p2_buf_tgt[p2_buf] = p2_wr_issued;
                p2_buf_pend[p2_buf] = true;
            }
            p2_buf ^= 1u;
            g += n_s;
        }
        drain_p2_buf(0u);
        drain_p2_buf(1u);
        if (p2_xbase) {
            *(volatile uint32_t *)NC_DEC2_X_BASE_ADDR = 0u;
            FENCE();
        }
    }
    sync_chip(); // Barrier #2: all ExpOut[tok, k, 768] FP32 landed!
    nc_prof_add(rank, 9u, wall_clock() - tm_p2);

    // ========================================================================
    // Phase 3: Parallel deterministic k=0..9 SFPU FP32 reduction -> FP32 AR -> RMSNorm -> broadcast X_ACT!
    // ========================================================================
    const uint32_t tm_p3 = wall_clock();
    const bool ln_pinned =
        (!is_mtp && g_dec_moe_pinned && ld.block_idx < NC_NUM_BLOCKS && g_dec_moe_owner[ld.block_idx] < nc);
    const uint32_t ln_owner = ln_pinned ? uint32_t(g_dec_moe_owner[ld.block_idx]) : 0xFFu;
    constexpr uint32_t kSliceL1 = NC_DEC_SCRATCH_ADDR + 0x20000u; // 12 KiB (0x104000..0x107000 < kExpOutL1!)
    constexpr uint32_t kP3AuxL1 = NC_DEC_SCRATCH_ADDR + 0x24000u; // 64 B   (0x108000 < kExpOutL1!)
    auto *routed_acc = (float *)(NC_DEC_SCRATCH_ADDR + 0x10000u); // Lead Core [m_rows, 768] FP32 (DRAM fallback only)
    auto run_overlapped_shared_w2 = [&]() __attribute__((noinline, optimize("Os"))) {
        run_sh2_to_l1(true);
    };
    if (expout_in_l1) {
        // B=1 ultra-fast path: ZERO DRAM ExpOut read, ZERO copy (mode=0 -> Y_L1 directly),
        // 1-launch fused 4-chip FP32 AR + RNE_BF16 + in-SFPU rsqrt Latent RMSNorm (MOE_P3_V2 -> X_ACT directly!).
        if (rank == 0u) {
            const uint32_t slot0 = NC_DEC_Y_L1_ADDR + c.chip_rank * 3072u;
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 0u;
            vd.n_rows = 48u;
            vd.count = NC_TOP_K;
            vd.src0_l1 = kExpOutL1;
            vd.stride0 = 3072u;
            vd.out0_l1 = slot0;
            dec_run_vec_op(NC_WCMD_MOE_P3_V2);

            const bool ln_cached = is_mtp && (g_mtp_meta_scope >= 1u);
            const bool ln_need_rd = !ln_cached && (ln_owner != 0u);
            const uint32_t ln_l1 =
                ln_cached ? kMtpLatNormL1 : ((ln_owner == 0u) ? kMoePinLatNormL1 : (NC_DEC_SCRATCH_ADDR + 0x28000u));
            if (ln_need_rd) {
                if (ln_pinned) {
                    noc0_read_raw(c.all_coords[ln_owner], kMoePinLatNormL1, ln_l1, 768u * 4u, 7u, 0u);
                } else {
                    noc0_read_raw(c.dram_noc0[0], ld.meta_dram_addr + mh.off_latent_norm, ln_l1, 768u * 4u, 7u, 0u);
                }
            }
            if (c.num_chips > 1u) {
                erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, 3072u, 3072u);
            }
            if (ln_need_rd) {
                noc_wait_id(kNoc0, 7u);
                FENCE();
            }

            vd.mode = 1u;
            vd.n_rows = 48u;
            vd.count = 0u;
            vd.src0_l1 = (c.num_chips > 1u) ? NC_DEC_Y_L1_ADDR : slot0;
            vd.src1_l1 = ln_l1;
            vd.src2_l1 = 3072u;
            vd.out0_l1 = NC_DEC_X_ACT_ADDR;
            vd.aux_l1 = kP3AuxL1;
            vd.stride0 = c.chip_rank * 12u;
            vd.stride1 = 12u;
            vd.p0_bits = nc_math::f2u(1.0f / 768.0f);
            vd.p1_bits = nc_math::f2u(1e-5f);
            dec_run_vec_op((c.num_chips > 1u) ? NC_WCMD_MOE_P3_V2 : NC_WCMD_SFPU_REDUCE_NORM);
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, 192u * 2u, false);
        } else if (overlap_sh2 && sh_ns > 0u) {
            run_overlapped_shared_w2();
        }
        mcast_release();
    } else if (expout_to_owner_l1) {
        // Fused lock-free Step 3 for ALL 2 <= m_rows <= 32 (ONLY 1 mcast_release() total!):
        //   - 3a uses batched 7+3 REPLAY MOE_P3_V2 mode=0; split_m32_tail runs 1-strip shared_w2 hidden inside AG!
        //   - 3b uses 4x-replicated kMoePinLatNormL1 + pre-launched streaming MOE_P3_V2 mode=1 (in-SFPU rsqrt!).
        static_assert(NC_DEC_X_ACT_ADDR + 4u * 32u * 3072u <= NC_DEC_W_RING_ADDR, "p3 AG fits X_ACT+Y_L1");
        const uint32_t bytes = m_rows * 3072u; // <= 98,304 B (4 * bytes <= 384 KiB == X_ACT + Y_L1!)
        const uint32_t ag_base = NC_DEC_X_ACT_ADDR;
        const bool use_p3_quad = kDecModeB1 ? (c.num_chips > 1u && m_rows == 4u)
                                            : (c.num_chips > 1u && m_rows >= 4u && 3u * ((m_rows + 3u) >> 2) < m_rows);
        const uint32_t q_rows = kDecModeB1 ? 1u : ((m_rows + 3u) >> 2);
        const uint32_t q_bytes = q_rows * 3072u; // <= 24 KiB (4 * q_bytes <= 96 KiB <= X_ACT!)
        const uint32_t hub_coord[4] = {c.all_coords[0u], c.all_coords[q_rows], c.all_coords[q_rows * 2u],
                                       c.all_coords[q_rows * 3u]};
        const uint32_t slot0 = ag_base + c.chip_rank * (use_p3_quad ? q_bytes : bytes);
        const uint32_t p3a_ep = ++g_nw_mcast_epoch;
        const bool ln_cached = is_mtp && (g_mtp_meta_scope >= 2u);
        if (rank < m_rows) {
            uint32_t my_q = 0u;
            uint32_t loc_r = rank;
            if (use_p3_quad) {
                while (loc_r >= q_rows) {
                    loc_r -= q_rows;
                    ++my_q;
                }
            }
            const bool is_hub = use_p3_quad ? (loc_r == 0u) : (rank == 0u);
            const uint32_t sum_tmp = NC_DEC_SCRATCH_ADDR + 0x8000u; // 3,072 B
            const uint32_t out_l1 = is_hub ? slot0 : sum_tmp;
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 0u;
            vd.n_rows = 48u; // 768 floats
            vd.count = NC_TOP_K;
            vd.src0_l1 = kExpOutL1;
            vd.stride0 = 3072u;
            vd.out0_l1 = out_l1;
            dec_run_vec_op(NC_WCMD_MOE_P3_V2);

            const uint32_t n_ln_rep = ln_pinned ? (((nc - 1u - ln_owner) / 28u) + 1u) : 1u;
            const uint32_t my_ln_owner = ln_pinned ? (ln_owner + (rank % n_ln_rep) * 28u) : 0xFFu;
            const uint32_t my_ln_l1 =
                ln_cached ? kMtpLatNormL1 : ((ln_pinned && my_ln_owner == rank) ? kMoePinLatNormL1 : NC_DEC_META_ADDR);
            const uint32_t norm_out = (rank == 0u) ? kSliceL1 : (NC_DEC_SCRATCH_ADDR + 0xA000u);
            const uint32_t hub_stride = use_p3_quad ? q_bytes : bytes;
            auto launch_p3b_v2 = [&]() __attribute__((noinline, optimize("Os"))) -> uint32_t {
                vd.mode = 1u;
                vd.n_rows = 48u;
                vd.count = 0x5A5Au;
                vd.done_val = 0u;
                vd.src0_l1 = is_hub ? ag_base : NC_DEC_SCRATCH_ADDR;
                vd.src1_l1 = my_ln_l1;
                vd.src2_l1 = is_hub ? hub_stride : 3072u;
                vd.out0_l1 = norm_out;
                vd.aux_l1 = kP3AuxL1;
                vd.stride0 = c.chip_rank * 12u;
                vd.stride1 = 12u;
                vd.p0_bits = nc_math::f2u(1.0f / 768.0f);
                vd.p1_bits = nc_math::f2u(1e-5f);
                vd.p2_bits = is_hub ? 0u : rank;
                return dec_launch_vec_op(NC_WCMD_MOE_P3_V2);
            };

            uint32_t p3b_seq = 0u;
            if (rank > 0u) {
                if (!is_hub) {
                    const uint32_t dst_c = use_p3_quad ? hub_coord[my_q] : c.lead_noc1_coord;
                    const uint32_t dst_r = use_p3_quad ? loc_r : rank;
                    noc1_write_sync(dst_c, slot0 + dst_r * 3072u, out_l1, 3072u, vc);
                }
                noc1_write_sync(c.lead_noc1_coord, kDecFlagArr + rank * 16u, kDecFlagOne, 4u, vc);
                if (split_m32_tail && sh_ns > 0u) {
                    // Overlap 16 non-hub cores' 1-strip shared_w2 100% inside Phase 3a ERISC1 AG!
                    run_overlapped_shared_w2();
                }
                if (c.num_chips > 1u && (ln_cached || ln_pinned)) {
                    if (ln_pinned && my_ln_owner != rank) {
                        noc0_read_sync(c.all_coords[my_ln_owner], kMoePinLatNormL1, NC_DEC_META_ADDR, 768u * 4u);
                    }
                    p3b_seq = launch_p3b_v2();
                }
                while ((int32_t)(*(const volatile uint32_t *)kDecNwEpoch - p3a_ep) < 0) {
                }
                FENCE();
            } else {
                const bool ln_need_rd = !ln_cached && (ln_owner != 0u);
                if (ln_need_rd) {
                    if (ln_pinned) {
                        noc0_read_raw(c.all_coords[ln_owner], kMoePinLatNormL1, NC_DEC_META_ADDR, 768u * 4u, 7u, 0u);
                    } else {
                        noc0_read_raw(c.dram_noc0[0], ld.meta_dram_addr + mh.off_latent_norm, NC_DEC_META_ADDR,
                                      768u * 4u, 7u, 0u);
                    }
                }
                for (uint32_t r = 1u; r < m_rows; ++r) {
                    auto *fl = (volatile uint32_t *)(kDecFlagArr + r * 16u);
                    while (*fl == 0u) {
                    }
                    *fl = 0u;
                }
                FENCE();
                uint32_t seq_p3 = 0u, t0_p3 = 0u;
                if (use_p3_quad) {
                    seq_p3 = erisc_all_gather_quad_start(slot0, ag_base, q_bytes, q_bytes, hub_coord, t0_p3);
                } else if (c.num_chips > 1u) {
                    seq_p3 = erisc_all_gather_lead_src_start(slot0, ag_base, bytes, bytes, t0_p3);
                }
                if (ln_need_rd) {
                    noc_wait_id(kNoc0, 7u);
                    FENCE();
                }
                if (!ln_cached && !ln_pinned) {
                    noc0_mcast_all(NC_DEC_META_ADDR, NC_DEC_META_ADDR, 768u * 4u, false);
                }
                if (c.num_chips > 1u) {
                    p3b_seq = launch_p3b_v2();
                }
                if (seq_p3 != 0u) {
                    erisc_all_gather_lead_wait(seq_p3, t0_p3);
                }
                *(volatile uint32_t *)kDecNwEpoch = p3a_ep;
                FENCE();
                noc0_mcast_all(kDecNwEpoch, kDecNwEpoch, 4u, false);
            }

            if (c.num_chips > 1u) {
                if (p3b_seq == 0u) {
                    p3b_seq = launch_p3b_v2();
                }
                if (is_hub) {
                    vd.done_val = 4u;
                    FENCE();
                } else {
                    const uint32_t in_base = NC_DEC_SCRATCH_ADDR; // 4 * 3,072 B = 12 KiB
                    const uint32_t src_c = use_p3_quad ? hub_coord[my_q] : c.lead_coord;
                    const uint32_t src_r = use_p3_quad ? loc_r : rank;
                    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        const uint32_t chp = (ci + rank) & 3u;
                        noc0_read_raw(src_c, ag_base + chp * hub_stride + src_r * 3072u, in_base + chp * 3072u, 3072u,
                                      chp, vc);
                        ++rd_t;
                    }
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        const uint32_t chp = (ci + rank) & 3u;
                        noc_wait_id(kNoc0, chp);
                        if (ci == 3u) {
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0) {
                            }
                        }
                        FENCE();
                        vd.done_val = ci + 1u;
                        FENCE();
                    }
                }
                dec_wait_vec_op(p3b_seq);
                vd.count = 0u;
            } else {
                const uint32_t ar_out = NC_DEC_SCRATCH_ADDR + 0x8000u;
                vd.mode = 1u;
                vd.n_rows = 48u;
                vd.src1_l1 = my_ln_l1;
                vd.out0_l1 = norm_out;
                vd.aux_l1 = kP3AuxL1;
                vd.stride0 = c.chip_rank * 12u;
                vd.stride1 = 12u;
                vd.p0_bits = nc_math::f2u(1.0f / 768.0f);
                vd.p1_bits = nc_math::f2u(1e-5f);
                if (rank == 0u) {
                    vd.src0_l1 = ag_base;
                } else {
                    noc0_read_sync(c.lead_coord, ag_base + rank * 3072u, ar_out, 3072u);
                    vd.src0_l1 = ar_out;
                }
                dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            }
            if (rank != 0u) {
                noc1_write_sync(c.lead_noc1_coord, kSliceL1 + rank * 384u, norm_out, 384u, vc);
                noc1_write_sync(c.lead_noc1_coord, kDecFlagArr2 + rank * 16u, kDecFlagOne, 4u, vc);
            } else {
                for (uint32_t r = 1u; r < m_rows; ++r) {
                    auto *fl = (volatile uint32_t *)(kDecFlagArr2 + r * 16u);
                    while (*fl == 0u) {
                    }
                    *fl = 0u;
                }
                FENCE();
                local_tile_x_5r((const uint16_t *)kSliceL1, m_rows, 192u, /*nozero=*/true);
                const uint32_t xb = ((m_rows + 7u) >> 3) * 12u * 256u;
                noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, xb, false);
            }
        } else if (overlap_sh2 && sh_ns > 0u) {
            run_overlapped_shared_w2();
        }
        mcast_release();
    } else {
        {
            auto *slots_l1 = (float *)NC_DEC_SCRATCH_ADDR;            // 10 * 3,072 B = 30 KiB (0x0E4000..0x0EB800)
            auto *sum_tmp = (float *)(NC_DEC_SCRATCH_ADDR + 0x8000u); // 3,072 B (0x0EC000..0x0ECC00)
            for (uint32_t m = rank; m < m_rows; m += nc) {
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                uint32_t issued = 0u, done = 0u;
                uint32_t tgt[4]{};
                while (done < NC_TOP_K) {
                    while (issued < NC_TOP_K && (issued - done) < 4u) {
                        const uint32_t slot_id = m * NC_TOP_K + issued;
                        const uint32_t sl = issued & 3u;
                        noc0_read_chunked(c.dram_noc0[slot_id & 7u], expout_dram_base + (slot_id >> 3) * 3072u,
                                          (uint32_t)(uintptr_t)(slots_l1 + issued * 768u), 3072u, sl, vc, rd_t);
                        tgt[sl] = rd_t;
                        ++issued;
                    }
                    const uint32_t ds = done & 3u;
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt[ds]) < 0 || !noc_id_idle(kNoc0, ds)) {
                    }
                    ++done;
                }
                const uint32_t out_l1 =
                    (rank == 0u) ? (uint32_t)(uintptr_t)(routed_acc + m * 768u) : (uint32_t)(uintptr_t)sum_tmp;
                volatile NcVecOpDesc &vd = dec_vec_desc();
                vd.mode = 0u;
                vd.n_rows = 48u; // 768 floats
                vd.count = NC_TOP_K;
                vd.src0_l1 = (uint32_t)(uintptr_t)slots_l1;
                vd.stride0 = 3072u;
                vd.out0_l1 = out_l1;
                dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
                if (rank != 0u) {
                    noc1_write_sync(c.lead_noc1_coord, (uint32_t)(uintptr_t)(routed_acc + m * 768u), out_l1, 3072u, vc);
                }
            }
        }
        sync_chip();

        // 3. ERISC1 AllReduce routed_acc [m_rows, 768] FP32 -> SFPU RMSNorm -> broadcast to X_ACT_L1!
        //    (nc < m_rows fallback: only executes on 1c/8c ttsim, never on 100c/120c silicon!)
        const bool ln_cached = is_mtp && (g_mtp_meta_scope >= 1u);
        const uint32_t ln_l1 = ln_cached ? kMtpLatNormL1 : (NC_DEC_SCRATCH_ADDR + 0x30000u);
        if (rank == 0u && !ln_cached) {
            noc0_read_raw(c.dram_noc0[0], ld.meta_dram_addr + mh.off_latent_norm, ln_l1, 768u * 4u, 7u, 0u);
        }
        erisc_all_reduce_f32_chip(routed_acc, m_rows * 768u, NC_DEC_Y_L1_ADDR);
        if (rank == 0u) {
            if (!ln_cached) {
                noc_wait_id(kNoc0, 7u);
                FENCE();
            }

            auto *slice_bf16 = (uint16_t *)(NC_DEC_SCRATCH_ADDR + 0x32000u); // [m_rows, 192] <= 12 KiB
            const uint32_t aux_l1 = NC_DEC_SCRATCH_ADDR + 0x36000u;          // 64 B scratch
            for (uint32_t m = 0u; m < m_rows; ++m) {
                volatile NcVecOpDesc &vd = dec_vec_desc();
                vd.mode = 1u;
                vd.n_rows = 48u;
                vd.src0_l1 = (uint32_t)(uintptr_t)(routed_acc + m * 768u);
                vd.src1_l1 = ln_l1;
                vd.out0_l1 = (uint32_t)(uintptr_t)(slice_bf16 + m * 192u);
                vd.aux_l1 = aux_l1;
                vd.stride0 = c.chip_rank * 12u; // 192 cols = 12 Dst rows per chip
                vd.stride1 = 12u;
                vd.p0_bits = nc_math::f2u(1.0f / 768.0f);
                vd.p1_bits = nc_math::f2u(1e-5f);
                dec_run_vec_op(NC_WCMD_SFPU_REDUCE_NORM);
            }
            tile_x_to_l1(slice_bf16, m_rows, 192u);
            const uint32_t xb = (((m_rows + 7u) >> 3) * 12u * 256u);
            noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, xb, false);
        }
        sync_chip();
    }

    // 4. RowParallel up_proj (192 strips = 3072 cols, K=192) with fused SFPU RNE BF16 + kMoeL1Shared add!
    if (fuse_sh_up) {
        // Zero-copy fused exit:
        //   - M >= 8: 3-TRISC hardware SFPU_AR_SUM mode 2 (exact FP32 add + RNE BF16) + 1 contiguous NOC1 write/core!
        //   - M <  8: inline RV32F exact RNE BF16 pairs (zero SFPU launch overhead, keeps MVMUL cfg warm for B=1!).
        const uint32_t bytes_pad = m_rows * NC_DIM * 2u;
        const uint32_t dst_base =
            (leave_ag_in_y_l1 && m_rows <= 8u) ? (NC_DEC_Y_L1_ADDR + c.chip_rank * bytes_pad) : NC_DEC_SCRATCH_ADDR;
        if (sh_ns > 0u) {
            constexpr uint32_t kRtLocL1 = NC_DEC_SCRATCH_ADDR + 0x30000u;  // 4 KiB (0x114000..0x115000, >= 32*6144!)
            constexpr uint32_t kSumLocL1 = NC_DEC_SCRATCH_ADDR + 0x31000u; // 4 KiB (0x115000..0x116000 < kGdpPinBaseL1!)
            static_assert(NC_DEC_SCRATCH_ADDR + NC_MAX_M * NC_DIM * 2u <= kRtLocL1, "dst_base overlaps kRtLocL1");
            static_assert(kSumLocL1 + 4096u <= kGdpPinBaseL1, "kSumLocL1 overlaps kGdpPinBaseL1");
            const uint32_t strip_w32 = m_rows * 8u;
            if (fuse_up_mvmul) {
                // Zero-SFPU-launch fused up_proj + RNE_BF16(shared_w2) inside MVMUL (act_mode == 4u)!
                // Overlaps Strip 0..sh_ns-2 transpose with Strip+1 FPU & fires staggered 4-hub NOC1 writes on final strip!
                const bool use_up_quad = quad_hub_out && overlap_sh2 && !leave_ag_in_y_l1 && c.num_chips > 1u;
                const uint32_t q_rows = (m_rows + 3u) >> 2;
                const uint32_t q_bytes = q_rows * 6144u;
                const uint32_t q_slot_base = NC_DEC_SCRATCH_ADDR + c.chip_rank * q_bytes;
                const uint32_t hub_c[4] = {c.all_coords[0u], c.all_coords[q_rows], c.all_coords[q_rows * 2u],
                                           c.all_coords[q_rows * 3u]};
                const uint32_t col0_b = (sh_s0 << 4) * 2u;
                const uint32_t row_w32 = sh_ns * 8u;
                const uint32_t chunk_b = sh_ns * 32u;
                uint32_t mr0 = rank;
                while (mr0 >= m_rows) {
                    mr0 -= m_rows;
                }
                uint32_t up_wr_issued = PHYS_RD32(kNoc1WrAck);
                bool up_wr_any = false;
                auto *rm32 = (uint32_t *)kRtLocL1;
                mb().x_l1_base = kMoeL1Shared;
                FENCE();
                run_local_dec_mvmul(ld.moe_up_addr, sh_s0, sh_ns, 192u >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_UP),
                                    m_rows, 0u, /*act_mode=*/4u, nullptr,
                                    [&](uint32_t loc_s, uint32_t, const void *out_ptr) __attribute__((optimize("Os"))) {
                                        const auto *s32 = (const uint32_t *)out_ptr;
                                        if (rank == 0u && !use_up_quad) {
                                            const uint32_t col_b = (sh_s0 + loc_s) << 5;
                                            for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                                gdp_copy_u32(dst_base + mr * NC_DIM * 2u + col_b,
                                                             (uint32_t)(uintptr_t)(s32 + mr * 8u), 8u);
                                            }
                                            return;
                                        }
                                        if (sh_ns > 1u) {
                                            for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                                gdp_copy_u32((uint32_t)(uintptr_t)(rm32 + mr * row_w32 + loc_s * 8u),
                                                             (uint32_t)(uintptr_t)(s32 + mr * 8u), 8u);
                                            }
                                        }
                                        if (loc_s + 1u == sh_ns) {
                                            FENCE();
                                            const uint32_t src_base =
                                                (sh_ns == 1u) ? (uint32_t)(uintptr_t)out_ptr : kRtLocL1;
                                            for (uint32_t mi = 0u; mi < m_rows; ++mi) {
                                                uint32_t mr = mr0 + mi;
                                                if (mr >= m_rows) {
                                                    mr -= m_rows;
                                                }
                                                uint32_t dst_c = c.lead_noc1_coord;
                                                uint32_t dst_a = dst_base + mr * NC_DIM * 2u + col0_b;
                                                if (use_up_quad) {
                                                    uint32_t mq = 0u, lr = mr;
                                                    while (lr >= q_rows) {
                                                        lr -= q_rows;
                                                        ++mq;
                                                    }
                                                    dst_c = hub_c[mq];
                                                    dst_a = q_slot_base + lr * 6144u + col0_b;
                                                }
                                                while ((uint32_t)(up_wr_issued - PHYS_RD32(kNoc1WrAck)) >= 7u) {
                                                }
                                                noc1_write_async(dst_c, dst_a, src_base + mr * chunk_b, chunk_b,
                                                                 mi & 7u, vc);
                                                ++up_wr_issued;
                                            }
                                            up_wr_any = true;
                                        }
                                    });
                if (up_wr_any) {
                    dec_wait_noc1(up_wr_issued, (1u << ((m_rows < 8u) ? m_rows : 8u)) - 1u);
                } else {
                    FENCE();
                }
            } else {
                const auto *sh_base = (const uint32_t *)kMoeL1Shared;
                auto *sum_loc = (uint32_t *)kSumLocL1;
                const uint32_t row_w32 = sh_ns * 8u;
                auto add_bf16_pair = [](uint32_t pa, uint32_t pb) -> uint32_t {
                    const float lo = nc_math::u2f(pa << 16) + nc_math::u2f(pb << 16);
                    const float hi = nc_math::u2f(pa & 0xFFFF0000u) + nc_math::u2f(pb & 0xFFFF0000u);
                    uint32_t ulo = nc_math::f2u(lo);
                    ulo += 0x7FFFu + ((ulo >> 16) & 1u);
                    uint32_t uhi = nc_math::f2u(hi);
                    uhi += 0x7FFFu + ((uhi >> 16) & 1u);
                    return (ulo >> 16) | (uhi & 0xFFFF0000u);
                };
#ifdef NC_DEC_MODE_B1
                const bool use_up_quad_s =
                    !strip_major && quad_hub_out && overlap_sh2 && !leave_ag_in_y_l1 && c.num_chips > 1u && m_rows == 4u;
#else
                constexpr bool use_up_quad_s = false;
#endif
                uint32_t sm_wr_issued = PHYS_RD32(kNoc1WrAck);
                run_local_dec_mvmul(ld.moe_up_addr, sh_s0, sh_ns, 192u >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_UP),
                                    m_rows, 0u, 3u, nullptr,
                                    [&](uint32_t loc_s, uint32_t, const void *out_ptr) __attribute__((optimize("Os"))) {
                                        const auto *s32 = (const uint32_t *)out_ptr;
                                        const auto *sh32 = sh_base + loc_s * strip_w32;
                                        if (strip_major) {
                                            uint32_t *d32 = (rank == 0u) ? (uint32_t *)(dst_base + loc_s * strip_w32 * 4u)
                                                                         : (sum_loc + loc_s * strip_w32);
                                            for (uint32_t k = 0u; k < strip_w32; ++k) {
                                                d32[k] = add_bf16_pair(s32[k], sh32[k]);
                                            }
                                            if (rank != 0u) {
                                                FENCE();
                                                noc1_write_async(c.lead_noc1_coord,
                                                                 dst_base + (rank * 2u + loc_s) * strip_w32 * 4u,
                                                                 kSumLocL1 + loc_s * strip_w32 * 4u, strip_w32 * 4u,
                                                                 loc_s & 3u, vc);
                                                ++sm_wr_issued;
                                            }
                                        } else {
                                            const bool lead_direct = (rank == 0u && !use_up_quad_s);
                                            const uint32_t stride32 = lead_direct ? (NC_DIM >> 1) : row_w32;
                                            uint32_t *d_base =
                                                lead_direct ? (uint32_t *)(dst_base + ((sh_s0 + loc_s) << 5))
                                                            : (sum_loc + loc_s * 8u);
                                            for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                                                uint32_t *d32 = d_base + mr * stride32;
                                                const uint32_t *sr = s32 + mr * 8u;
                                                const uint32_t *shr = sh32 + mr * 8u;
                                                for (uint32_t k = 0u; k < 8u; ++k) {
                                                    d32[k] = add_bf16_pair(sr[k], shr[k]);
                                                }
                                            }
                                        }
                                    });
                FENCE();
                if (strip_major) {
                    if (rank != 0u) {
                        while (PHYS_RD32(kNoc1WrAck) != sm_wr_issued) {
                        }
                    }
                } else if (rank != 0u || use_up_quad_s) {
                    const uint32_t col0_b = (sh_s0 << 4) * 2u;
                    const uint32_t chunk_b = sh_ns * 32u;
                    if (m_rows == 1u) {
                        noc1_write_sync(c.lead_noc1_coord, dst_base + col0_b, kSumLocL1, chunk_b, vc);
                    } else {
                        const uint32_t q_slot_s = NC_DEC_SCRATCH_ADDR + c.chip_rank * 6144u;
                        uint32_t mr0 = rank;
                        while (mr0 >= m_rows) {
                            mr0 -= m_rows;
                        }
                        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                        for (uint32_t mi = 0u; mi < m_rows; ++mi) {
                            uint32_t mr = mr0 + mi;
                            if (mr >= m_rows) {
                                mr -= m_rows;
                            }
                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
                            }
                            const uint32_t dst_c = use_up_quad_s ? c.all_coords[mr] : c.lead_noc1_coord;
                            const uint32_t dst_a =
                                use_up_quad_s ? (q_slot_s + col0_b) : (dst_base + mr * NC_DIM * 2u + col0_b);
                            noc1_write_async(dst_c, dst_a, kSumLocL1 + mr * chunk_b, chunk_b, mi & 3u, vc);
                            ++wr_issued;
                        }
                        while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                        }
                        const uint32_t max_id = (m_rows < 4u) ? m_rows : 4u;
                        for (uint32_t id = 0u; id < max_id; ++id) {
                            while (!noc_id_idle(kNoc1, id)) {
                            }
                        }
                    }
                }
            }
        }
        sync_chip();
        if (leave_ag_in_y_l1 && (kDecModeB1 || m_rows <= 8u)) {
            if (c.num_chips > 1u) {
                if (rank == 0u) {
                    erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, bytes_pad, bytes_pad);
                }
                if (m_rows > 1u || strip_major) {
                    mcast_release();
                }
            }
        } else if (!defer_ar) {
            erisc_all_reduce_bf16_chip((uint16_t *)NC_DEC_SCRATCH_ADDR, m_rows * NC_DIM, NC_DEC_Y_L1_ADDR);
        }
        nc_prof_add(rank, 10u, wall_clock() - tm_p3);
        return;
    }

    run_mvmul_strips(ld.moe_up_addr, 192u, 192u >> 4, nc_ld_wfmt_dense(ld, NC_WFMT_BIT_MOE_UP), m_rows, 0u,
                     OutSink::LeadL1Bf16, NC_DEC_SCRATCH_ADDR, NC_DIM);
    sync_chip();

    // 5. Fallback for nc < 48 (1c/8c ttsim only): sum u_routed + u_shared via SFPU_AR_SUM + optional AG/AR!
    const uint32_t tot = m_rows * NC_DIM;
    const uint32_t tot_rows = tot >> 4;
    if (rank == 0u) {
        auto *u_r = (uint16_t *)NC_DEC_SCRATCH_ADDR; // [m_rows, 3072] <= 192 KB
        const uint32_t sh_src = shared_in_l1_lead ? kMoeL1Shared : NC_DEC_Y_L1_ADDR;
        if (!shared_in_l1_lead) {
            noc0_read_sync(c.dram_noc0[0], moe_base + 0x60000u, NC_DEC_Y_L1_ADDR, m_rows * NC_DIM * 2u);
        }
        const bool direct_ag = leave_ag_in_y_l1 && (kDecModeB1 || m_rows <= 8u) && c.num_chips > 1u;
        const uint32_t bytes_pad = m_rows * NC_DIM * 2u;
        const uint32_t my_slot = NC_DEC_Y_L1_ADDR + c.chip_rank * bytes_pad;
        volatile NcVecOpDesc &vd = dec_vec_desc();
        vd.mode = 2u;
        vd.n_rows = tot_rows;
        vd.src0_l1 = NC_DEC_SCRATCH_ADDR;
        vd.src1_l1 = sh_src;
        vd.out0_l1 = (direct_ag && shared_in_l1_lead) ? my_slot : NC_DEC_SCRATCH_ADDR;
        dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
        if (direct_ag) {
            if (!shared_in_l1_lead) {
                gdp_copy_u32(my_slot, NC_DEC_SCRATCH_ADDR, bytes_pad >> 2);
                FENCE();
            }
            erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, bytes_pad, bytes_pad);
        } else if (!defer_ar) {
            erisc_all_reduce_bf16_lead(u_r, tot, NC_DEC_Y_L1_ADDR);
        }
    }
    sync_chip();
    nc_prof_add(rank, 10u, wall_clock() - tm_p3);
}

// Exact parallel 32-layer GDP SSM + conv_state rollback replay (runs ONLY for users with 0 < commit_gdp_k[u] < commit_gdp_r[u]!).
// Replays `k_acc = acc + 1` tokens of NC_WCMD_GDP_SSM (nv=16) and reconstructs exact 3-tap conv_state from src_slot +
// final verify dst_slot[r_u - 1] (which stashes x[0] in bytes 384..511 at r_u == 4) -> 100% BIT-EXACT to verify!
[[gnu::noinline, gnu::optimize("Os")]] static void run_commit_spec_gdp_replay(const NcDecCmd &cmd) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t mask = cmd.commit_user_mask;

    uint32_t rb_u[NC_MAX_BATCH];
    uint32_t n_rb = 0u;
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        if ((mask & (1u << u)) != 0u && cmd.commit_gdp_k[u] > 0u && cmd.commit_gdp_k[u] < cmd.commit_gdp_r[u]) {
            rb_u[n_rb++] = u;
        }
    }
    if (n_rb == 0u) {
        return;
    }

    // Broadcast recorded verify full dst_slot[0..7] from DRAM ch0 (64 B; run_commit_spec just called sync_chip()!)
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], c.pf_scratch_dram_addr + kDecScr8GdpConvMeta, kGdpFullSlotL1, 64u);
        FENCE();
        noc0_mcast_all(kGdpFullSlotL1, kGdpFullSlotL1, 64u, false);
    }
    mcast_release();

    uint32_t gdp_bis[32u];
    uint32_t n_gdp = 0u;
    for (uint32_t bi = 0u; bi < NC_NUM_BLOCKS; ++bi) {
        if (layer_desc(bi).mixer_kind == NC_MIXER_GDP && n_gdp < 32u) {
            gdp_bis[n_gdp++] = bi;
        }
    }
    const uint32_t l_st[3] = {
        NC_DEC_SCRATCH_ADDR + 0x00000u, // 8 KiB (rotating S[16, 128] FP32 buf 0)
        NC_DEC_SCRATCH_ADDR + 0x02000u, // 8 KiB (rotating S[16, 128] FP32 buf 1)
        NC_DEC_SCRATCH_ADDR + 0x14000u, // 8 KiB (rotating S[16, 128] FP32 buf 2)
    };
    const uint32_t l_in = NC_DEC_SCRATCH_ADDR + 0x04000u;  // 40 KiB (SSM window 0)
    const uint32_t l_out = NC_DEC_SCRATCH_ADDR + 0x10000u; // 4 KiB (dummy o, ignored)
    const uint32_t l_pkt = NC_DEC_SCRATCH_ADDR + 0x12000u; // 8 KiB (compact replay packet)
    static_assert(NC_DEC_SCRATCH_ADDR + 0x16000u <= kGdpPinBaseL1, "commit GDP replay overlaps pinned GDP L1");

    // Zero Q[4][128] FP32 ONCE at l_in + 0x0000 (Step 4 o = S @ q never modifies S!)
    auto *zq = (uint32_t *)l_in;
    for (uint32_t i = 0u; i < 512u; ++i) {
        zq[i] = 0u;
    }
    FENCE();

    // Head-grouped 4-slice pipelined replay: 6 jobs/user/layer (192+ jobs even at n_rb=1 -> full grid!).
    // Reads l_pkt ONCE per head (4x less replay-packet DRAM traffic) and 3-buffer overlaps S reads + writes behind TRISC!
    const uint32_t per_user_jobs = 6u;
    const uint32_t total_jobs = n_gdp * n_rb * per_user_jobs;
    for (uint32_t job = rank; job < total_jobs; job += nc) {
        const uint32_t gi_i = job / (n_rb * per_user_jobs);
        const uint32_t rem0 = job - gi_i * (n_rb * per_user_jobs);
        const uint32_t rb_i = rem0 / per_user_jobs;
        const uint32_t h = rem0 - rb_i * per_user_jobs;
        const uint32_t u = rb_u[rb_i];
        const uint32_t k_acc = cmd.commit_gdp_k[u];
        const uint32_t src_slot = (cmd.gdp_src_slot[u] != 0u) ? (uint32_t(cmd.gdp_src_slot[u]) - 1u) : u;
        const uint32_t dst_slot =
            (cmd.gdp_dst_slot[u][0] != 0u) ? (uint32_t(cmd.gdp_dst_slot[u][0]) - 1u) : (u + NC_MAX_BATCH);

        const volatile NcLayerDesc &ld = layer_desc(gdp_bis[gi_i]);
        const uint32_t gi = ld.sub_idx;
        const uint32_t st_base = ld.state_primary_addr;
        const uint32_t st_stride = ld.state_primary_stride;

        auto issue_read_sg = [&](uint32_t sg, uint32_t dst_l1, uint32_t &rd_i) {
            const uint32_t sl0 = h * 16u + (sg << 2);
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t sl4 = sl0 + k;
                noc0_read_chunked(c.dram_noc0[sl4 & 7u], st_base + src_slot * st_stride + (sl4 >> 3) * 2048u,
                                  dst_l1 + k * 2048u, 2048u, 8u, vc, rd_i);
            }
        };
        auto issue_write_sg = [&](uint32_t sg, uint32_t src_l1, uint32_t &wr_i) {
            const uint32_t sl0 = h * 16u + (sg << 2);
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t sl4 = sl0 + k;
                gdp_noc1_write_chunked(c.dram_noc1[sl4 & 7u], st_base + dst_slot * st_stride + (sl4 >> 3) * 2048u,
                                       src_l1 + k * 2048u, 2048u, vc, wr_i);
            }
        };

        // 1. Read compact replay packet ONCE per head, then overlap S[sg=0] DRAM read behind l_in unpack!
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        const uint32_t pkt_id = (gi * 8u + u) * 6u + h;
        const uint32_t pkt_dram = c.pf_scratch_dram_addr + kDecScr8GdpReplay + (pkt_id >> 3) * 8192u;
        noc0_read_chunked(c.dram_noc0[pkt_id & 7u], pkt_dram, l_pkt, 8192u, 8u, vc, rd_issued);
        gdp_noc0_drain(rd_issued);

        rd_issued = PHYS_RD32(kNoc0RdResp);
        issue_read_sg(0u, l_st[0], rd_issued);

        const uint32_t k_words = k_acc * 128u;
        gdp_copy_u32(l_in + 0x2000u, l_pkt + 0x0000u, k_words);
        gdp_copy_u32(l_in + 0x4000u, l_pkt + 0x0800u, k_words);
        gdp_copy_u32(l_in + 0x6000u, l_pkt + 0x1000u, k_words);
        for (uint32_t hh = 0u; hh < 3u; ++hh) {
            gdp_copy_u32(l_in + 0x8200u + hh * 2048u, l_pkt + 0x1800u + hh * 512u, k_acc * 32u);
        }
        gdp_copy_u32(l_in + 0x8000u, l_pkt + 0x1E00u, 16u);
        gdp_copy_u32(l_in + 0x8100u, l_pkt + 0x1E40u, 48u);
        gdp_noc0_drain(rd_issued);
        FENCE();

        // 2. Run all 4 slices (sg=0..3) with 3-buffer TRISC + NOC0(sg+1) + NOC1(sg-1) full overlap!
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t sg = 0u; sg < 4u; ++sg) {
            const uint32_t cur_b = sg % 3u;
            volatile NcGdpOpDesc &d = gdp_op_desc();
            d.p0 = 16u;
            d.p1 = 1u;
            d.p2 = 16u;
            d.p3 = k_acc;
            d.p4 = 0xA000u;
            d.p5 = 0x1000u;
            d.p6 = sg << 4;
            d.addr0 = l_st[cur_b];
            d.addr1 = l_in;
            d.addr2 = l_out;
            d.addr3 = 0u;
            const uint32_t seq = dec_launch_gdp_op(NC_WCMD_GDP_SSM);
            FENCE();
            d.w_ready = 1u;
            FENCE();

            if (sg > 0u) {
                issue_write_sg(sg - 1u, l_st[(sg - 1u) % 3u], wr_issued);
            }
            if (sg + 1u < 4u) {
                rd_issued = PHYS_RD32(kNoc0RdResp);
                issue_read_sg(sg + 1u, l_st[(sg + 1u) % 3u], rd_issued);
            }
            dec_wait_gdp_op(seq);
            if (sg > 0u) {
                gdp_noc1_drain(wr_issued);
            }
            if (sg + 1u < 4u) {
                gdp_noc0_drain(rd_issued);
            }
            FENCE();
        }
        issue_write_sg(3u, l_st[0], wr_issued);
        gdp_noc1_drain(wr_issued);
    }

    // Channel-batched parallel conv_state reconstruction (ping-pong l_cdst overlaps NOC1 writes behind next job's NOC0 reads!)
    const auto *full_slots = (const uint32_t *)kGdpFullSlotL1;
    const uint32_t l_csrc = NC_DEC_SCRATCH_ADDR + 0x00000u;  // <= 4,608 B
    const uint32_t l_cfull = NC_DEC_SCRATCH_ADDR + 0x02000u; // <= 4,608 B
    const uint32_t l_cdst[2] = {
        NC_DEC_SCRATCH_ADDR + 0x04000u, // <= 4,608 B (ping)
        NC_DEC_SCRATCH_ADDR + 0x06000u, // <= 4,608 B (pong)
    };
    const uint32_t conv_jobs = n_gdp * n_rb * 8u;
    uint32_t conv_wr_issued = PHYS_RD32(kNoc1WrAck);
    bool has_conv_wr = false;
    uint32_t conv_buf_idx = 0u;
    for (uint32_t job = rank; job < conv_jobs; job += nc) {
        const uint32_t gi_i = job / (n_rb * 8u);
        const uint32_t rem0 = job - gi_i * (n_rb * 8u);
        const uint32_t rb_i = rem0 >> 3;
        const uint32_t ch = rem0 & 7u;
        const uint32_t u = rb_u[rb_i];
        const uint32_t k_acc = cmd.commit_gdp_k[u];
        const uint32_t r_u = cmd.commit_gdp_r[u];
        const uint32_t full_slot = full_slots[u];
        const uint32_t src_slot = (cmd.gdp_src_slot[u] != 0u) ? (uint32_t(cmd.gdp_src_slot[u]) - 1u) : u;
        const uint32_t dst_slot =
            (cmd.gdp_dst_slot[u][0] != 0u) ? (uint32_t(cmd.gdp_dst_slot[u][0]) - 1u) : (u + NC_MAX_BATCH);
        if (r_u <= 1u || r_u > 4u || full_slot >= NC_GDP_TOTAL_SLOTS || full_slot == dst_slot) {
            continue;
        }
        const volatile NcLayerDesc &ld = layer_desc(gdp_bis[gi_i]);
        const uint32_t aux_base = ld.state_aux_addr;
        const uint32_t aux_stride = ld.state_aux_stride;
        const uint32_t n_cb_ch = (ch < 2u) ? 9u : 8u;
        const uint32_t bytes_ch = n_cb_ch * 512u;

        uint32_t rd_c = PHYS_RD32(kNoc0RdResp);
        if (k_acc < 3u) {
            noc0_read_chunked(c.dram_noc0[ch], aux_base + src_slot * aux_stride, l_csrc, bytes_ch, 8u, vc, rd_c);
        }
        noc0_read_chunked(c.dram_noc0[ch], aux_base + full_slot * aux_stride, l_cfull, bytes_ch, 8u, vc, rd_c);
        gdp_noc0_drain(rd_c);
        if (has_conv_wr) {
            gdp_noc1_drain(conv_wr_issued);
            has_conv_wr = false;
        }

        const uint32_t dst_l1 = l_cdst[conv_buf_idx & 1u];
        ++conv_buf_idx;
        const int32_t full_base_t = int32_t(r_u) - 3; // -1 (r=2), 0 (r=3), +1 (r=4)
        for (uint32_t s = 0u; s < n_cb_ch; ++s) {
            const uint32_t sb = l_csrc + s * 512u;
            const uint32_t fb = l_cfull + s * 512u;
            const uint32_t db = dst_l1 + s * 512u;
            for (uint32_t tap = 0u; tap < 3u; ++tap) {
                const int32_t t = int32_t(k_acc) - 3 + int32_t(tap); // in [-2, +2]
                const uint32_t src_tap =
                    (t < 0) ? (sb + uint32_t(t + 3) * 128u)
                            : ((r_u == 4u && t == 0) ? (fb + 384u) : (fb + uint32_t(t - full_base_t) * 128u));
                gdp_copy_u32(db + tap * 128u, src_tap, 32u);
            }
            auto *zp = (uint32_t *)(db + 384u);
            for (uint32_t w = 0u; w < 32u; ++w) {
                zp[w] = 0u;
            }
        }
        FENCE();

        gdp_noc1_write_chunked(c.dram_noc1[ch], aux_base + dst_slot * aux_stride, dst_l1, bytes_ch, vc,
                               conv_wr_issued);
        has_conv_wr = true;
    }
    if (has_conv_wr) {
        gdp_noc1_drain(conv_wr_issued);
    }
    sync_chip();
}

// ============================================================================
// 6. Speculative Verify Atomic Commit (NC_OP_COMMIT_SPEC, 8 target DSA layers + deferred GDP rollback)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_commit_spec(const NcDecCmd &cmd) {
    mtp_cache_reset();
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t mask = cmd.commit_user_mask;
    if (mask == 0u) {
        return;
    }

    uint32_t dsa_bis[NC_NUM_DSA_BLOCKS];
    uint32_t n_dsa = 0u;
    for (uint32_t bi = 0u; bi < NC_NUM_BLOCKS; ++bi) {
        if (layer_desc(bi).mixer_kind == NC_MIXER_DSA && n_dsa < NC_NUM_DSA_BLOCKS) {
            dsa_bis[n_dsa++] = bi;
        }
    }
    uint32_t act_u[NC_MAX_BATCH];
    uint32_t n_u = 0u;
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        if ((mask & (1u << u)) != 0u) {
            act_u[n_u++] = u;
        }
    }
    struct CommitCopyJob {
        uint8_t d_i;
        uint8_t u;
        uint8_t stage;
        uint8_t t_valid;
    };
    struct CommitFlushJob {
        uint8_t d_i;
        uint8_t u;
        uint8_t stage;
        uint8_t _pad;
        uint32_t blk;
    };
    CommitCopyJob copy_jobs[NC_NUM_DSA_BLOCKS * NC_MAX_BATCH];
    CommitFlushJob flush_jobs[NC_NUM_DSA_BLOCKS * NC_MAX_BATCH * 2u];
    uint32_t n_copy = 0u;
    uint32_t n_flush = 0u;
    for (uint32_t d_i = 0u; d_i < n_dsa; ++d_i) {
        for (uint32_t ui = 0u; ui < n_u; ++ui) {
            const uint32_t u = act_u[ui];
            const uint32_t first_pos = cmd.commit_first_pos[u];
            const uint32_t last_pos = cmd.commit_last_pos[u];
            const uint32_t blk0 = first_pos >> 4;
            const uint32_t blk_last = last_pos >> 4;
            const uint8_t t_valid = uint8_t((last_pos & 15u) + 1u);
            if (blk_last > blk0) {
                flush_jobs[n_flush++] = {uint8_t(d_i), uint8_t(u), 1u, 0u, blk0};
                if ((last_pos & 15u) == 15u) {
                    flush_jobs[n_flush++] = {uint8_t(d_i), uint8_t(u), 2u, 0u, blk_last};
                } else {
                    copy_jobs[n_copy++] = {uint8_t(d_i), uint8_t(u), 2u, t_valid};
                }
            } else {
                if ((last_pos & 15u) == 15u) {
                    flush_jobs[n_flush++] = {uint8_t(d_i), uint8_t(u), 1u, 0u, blk0};
                } else {
                    copy_jobs[n_copy++] = {uint8_t(d_i), uint8_t(u), 1u, t_valid};
                }
            }
        }
    }

    auto load_dsa_ld = [&](uint32_t d_i, NcLayerDesc &ld) {
        const auto *src = (const volatile uint32_t *)&layer_desc(dsa_bis[d_i]);
        auto *dst = (uint32_t *)&ld;
        for (uint32_t i = 0u; i < sizeof(NcLayerDesc) / 4u; ++i) {
            dst[i] = src[i];
        }
    };

    // Phase 1: Parallel valid-rows-only DSA tail copies (stage -> live, 3 NOC0 reads + 3 NOC1 writes; cuts ch0 BW 2x!)
    constexpr uint32_t kTailL1 = NC_DEC_SCRATCH_ADDR + 0x00000u; // 20,480 B
    for (uint32_t job = rank; job < n_copy; job += nc) {
        const CommitCopyJob &cj = copy_jobs[job];
        NcLayerDesc ld;
        load_dsa_ld(cj.d_i, ld);
        const uint32_t u = cj.u;
        const uint32_t src_dram = ld.state_aux_addr + (u + uint32_t(cj.stage) * NC_MAX_BATCH) * ld.state_aux_stride;
        const uint32_t dst_dram = ld.state_aux_addr + u * ld.state_aux_stride;
        const uint32_t kv_b = uint32_t(cj.t_valid) * 512u;
        const uint32_t ki_b = uint32_t(cj.t_valid) * 256u;
        const uint32_t rd_t = PHYS_RD32(kNoc0RdResp) + 3u;
        noc0_read_raw(c.dram_noc0[0], src_dram + 0u, kTailL1 + 0u, kv_b, 0u, vc);
        noc0_read_raw(c.dram_noc0[0], src_dram + 8192u, kTailL1 + 8192u, kv_b, 1u, vc);
        noc0_read_raw(c.dram_noc0[0], src_dram + 16384u, kTailL1 + 16384u, ki_b, 2u, vc);
        dec_wait_noc0(rd_t, 0x07u);
        FENCE();
        const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 3u;
        noc1_write_async(c.dram_noc1[0], dst_dram + 0u, kTailL1 + 0u, kv_b, 0u, vc);
        noc1_write_async(c.dram_noc1[0], dst_dram + 8192u, kTailL1 + 8192u, kv_b, 1u, vc);
        noc1_write_async(c.dram_noc1[0], dst_dram + 16384u, kTailL1 + 16384u, ki_b, 2u, vc);
        dec_wait_noc1(wr_t, 0x07u);
        FENCE();
    }

    // Phase 2: 10-core-per-flush parallel BFP8 KV+Idx page flushes (4 faces/core -> ~16 us for all 8 layers vs ~250 us!)
    if (n_flush > 0u) {
        const uint32_t pt_bytes = c.max_pages_per_user * 4u;
        constexpr uint32_t kBlkOutL1 = NC_DEC_SCRATCH_ADDR + 0x06000u; // 10,880 B
        constexpr uint32_t kTileExpL1 = NC_DEC_SCRATCH_ADDR + 0x0A000u; // 64 B (4 contiguous face exps)
        constexpr uint32_t kTileDatL1 = NC_DEC_SCRATCH_ADDR + 0x0A040u; // 1,024 B (4 contiguous face dats)
        constexpr uint32_t kTileTmpL1 = NC_DEC_SCRATCH_ADDR + 0x0A440u; // 272 B (single-tile tmp)
        constexpr uint32_t kPtTmpL1 = NC_DEC_SCRATCH_ADDR + 0x0B000u;   // 64 B (64B-aligned pt_page)
        if (nc >= 10u) {
            if (n_copy > 0u) {
                sync_chip(); // Ensure Phase 1 finishes using kTailL1 before Phase 2 scatters into kTailL1
            }
            constexpr uint32_t kGrp = 10u;
            const uint32_t w_max = nc / kGrp; // 12 on 120c, 10 on 100c (all 8 layers of 1 user finish in 1 wave!)
            for (uint32_t base = 0u; base < n_flush; base += w_max) {
                const uint32_t w_cnt = ((n_flush - base) < w_max) ? (n_flush - base) : w_max;
                const uint32_t wi = rank / kGrp;
                const uint32_t lane = rank - wi * kGrp;
                const bool active = (wi < w_cnt);
                const uint32_t owner_r = wi * kGrp;
                uint32_t owner_page_id = 0u;
                NcLayerDesc owner_ld{};
                uint32_t owner_bip = 0u;

                if (active && lane == 0u) {
                    const CommitFlushJob &fj = flush_jobs[base + wi];
                    load_dsa_ld(fj.d_i, owner_ld);
                    owner_bip = fj.blk & 15u;
                    const uint32_t src_dram =
                        owner_ld.state_aux_addr + (uint32_t(fj.u) + uint32_t(fj.stage) * NC_MAX_BATCH) *
                                                      owner_ld.state_aux_stride;
                    const uint32_t pt_byte_addr = c.page_table_addr + uint32_t(fj.u) * pt_bytes + (fj.blk >> 4) * 4u;
                    const uint32_t pt_aligned = pt_byte_addr & ~63u;
                    const uint32_t rd_t = PHYS_RD32(kNoc0RdResp) + 3u;
                    noc0_read_raw(c.dram_noc0[0], src_dram, kTailL1, 16384u, 0u, vc);
                    noc0_read_raw(c.dram_noc0[0], src_dram + 16384u, kTailL1 + 16384u, 4096u, 1u, vc);
                    noc0_read_raw(c.dram_noc0[0], pt_aligned, kPtTmpL1, 64u, 2u, vc);
                    dec_wait_noc0(rd_t, 0x07u);
                    FENCE();
                    owner_page_id = ((const uint32_t *)kPtTmpL1)[(pt_byte_addr - pt_aligned) >> 2];

                    // Scatter ONLY each helper's needed tensor slice (K=8K -> lanes 1..3, V=8K -> 4..7, Ki=4K -> 8..9)!
                    uint32_t sc_wr = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t hl = 1u; hl < kGrp; ++hl) {
                        const uint32_t off = (hl < 4u) ? 0u : ((hl < 8u) ? 8192u : 16384u);
                        const uint32_t nb = (hl < 8u) ? 8192u : 4096u;
                        gdp_noc1_write_chunked(c.all_coords[owner_r + hl], kTailL1 + off, kTailL1 + off, nb, vc, sc_wr);
                    }
                    gdp_noc1_drain(sc_wr);
                }
                sync_chip();

                if (active) {
                    const auto *tail_buf = (const uint16_t *)kTailL1;
                    const uint32_t ti0 = lane * 4u;
                    uint32_t exp_off0 = 0u, dat_off0 = 0u;
                    nc_dsa_util::pack_bfp8_16tok_kv_idx_tile_offsets(ti0, exp_off0, dat_off0);
                    auto *e_dst = (lane == 0u) ? (uint8_t *)(kBlkOutL1 + exp_off0) : (uint8_t *)kTileExpL1;
                    auto *d_dst = (lane == 0u) ? (uint8_t *)(kBlkOutL1 + dat_off0) : (uint8_t *)kTileDatL1;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        nc_dsa_util::pack_bfp8_16tok_kv_idx_tile(tail_buf, tail_buf + 4096u, tail_buf + 8192u, ti0 + k,
                                                                 (uint8_t *)kTileTmpL1);
                        gdp_copy_u32((uint32_t)(uintptr_t)(e_dst + k * 16u), kTileTmpL1, 4u);
                        gdp_copy_u32((uint32_t)(uintptr_t)(d_dst + k * 256u), kTileTmpL1 + 16u, 64u);
                    }
                    FENCE();
                    if (lane != 0u) {
                        const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 2u;
                        noc1_write_async(c.all_coords[owner_r], kBlkOutL1 + exp_off0, kTileExpL1, 64u, 0u, vc);
                        noc1_write_async(c.all_coords[owner_r], kBlkOutL1 + dat_off0, kTileDatL1, 1024u, 1u, vc);
                        dec_wait_noc1(wr_t, 0x03u);
                    }
                }
                sync_chip();

                if (active && lane == 0u) {
                    const uint32_t ch = owner_bip & 7u;
                    const uint32_t ch_slot = owner_bip >> 3;
                    const uint32_t dst_addr =
                        owner_ld.state_primary_addr + owner_page_id * owner_ld.state_primary_stride +
                        ch_slot * NC_DSA_BLK_BYTES;
                    noc1_write_sync(c.dram_noc1[ch], dst_addr, kBlkOutL1, NC_DSA_BLK_BYTES, vc);
                }
            }
        } else {
            // Fallback for ttsim 1c/8c grids (< 10 cores)
            for (uint32_t job = rank; job < n_flush; job += nc) {
                const CommitFlushJob &fj = flush_jobs[job];
                NcLayerDesc ld;
                load_dsa_ld(fj.d_i, ld);
                const uint32_t src_dram =
                    ld.state_aux_addr + (uint32_t(fj.u) + uint32_t(fj.stage) * NC_MAX_BATCH) * ld.state_aux_stride;
                const uint32_t pt_byte_addr = c.page_table_addr + uint32_t(fj.u) * pt_bytes + (fj.blk >> 4) * 4u;
                const uint32_t pt_aligned = pt_byte_addr & ~63u;
                noc0_read_sync(c.dram_noc0[0], pt_aligned, kPtTmpL1, 64u);
                const uint32_t page_id = ((const uint32_t *)kPtTmpL1)[(pt_byte_addr - pt_aligned) >> 2];
                flush_dsa_tail_to_page(ld, src_dram, page_id, fj.blk & 15u, vc);
            }
        }
    }
    sync_chip();
    run_commit_spec_gdp_replay(cmd);
}

// ============================================================================
// 7. Helper: Broadcast Selected Rows [lm_rows, 3072] to X_ACT_L1
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void broadcast_x_selected_rows_to_all(uint32_t src_dram, uint32_t lm_rows,
                                                               const uint8_t *row_idx, uint32_t K) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.core_rank == 0u) {
        auto *buf = (uint16_t *)NC_DEC_SCRATCH_ADDR;
        for (uint32_t i = 0u; i < lm_rows; ++i) {
            const uint32_t src_m = uint32_t(row_idx[i]);
            noc0_read_sync(c.dram_noc0[0], src_dram + src_m * K * 2u, (uint32_t)(uintptr_t)(buf + i * K), K * 2u);
        }
        tile_x_to_l1(buf, lm_rows, K);
        const uint32_t x_bytes = (lm_rows == 1u) ? (K * 2u) : (((lm_rows + 7u) >> 3) * (K >> 4) * 256u);
        noc0_mcast_all(NC_DEC_X_ACT_ADDR, NC_DEC_X_ACT_ADDR, x_bytes);
    }
    sync_chip();
}

// ============================================================================
// 8. Exact On-Device 4-Chip Global Top-64 Reduction + Selective-Row LM Head
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void reduce_top64_and_write(uint32_t lm_rows) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t row_bytes = lm_rows * 512u;

    // Caller (run_lm_head_common) already ran sync_chip() after run_mvmul_strips!
    // On entry: NC_DEC_SCRATCH_ADDR[m*512 .. m*512+511] is ALREADY sorted descending on every core
    // (via 1-cycle LDM-stack top64_quicksort_64_desc on NCRISC for m_rows==1 or 5-RISC NC_WCMD_SORT_TOP64 for m_rows>1!).
    const uint32_t t_t0 = wall_clock();

    // 3-stage balanced ping-pong reduction tree (handles 120c, 100c harvested, 8c ttsim, and lm_rows = 1..32):
    //   lm_rows == 1, nc >= 60 : Stage 1 = 30 grps (4c/grp), Stage 2 = 6 grps (5 inputs), Stage 3 = 1c (6 inputs) -> 12 merges!
    //   lm_rows >  1, n_s1 >= 8: Stage 1 = n_s1 grps/row (15 on B=8/120c, 12 on B=8/100c), Stage 2 = 4..6 sub-grps/row,
    //                            Stage 3 = lm_rows cores — ALL using 1-cycle stack LDM sorted 2-way merges!
    uint32_t n_s1 = 1u;
    uint32_t n_s2 = 0u;
    if (lm_rows == 1u) {
        if (nc >= 60u) {
            n_s1 = 30u;
            n_s2 = 6u;
        } else if (nc >= 12u) {
            n_s1 = 12u;
        } else if (nc >= 8u) {
            n_s1 = 8u;
        }
    } else if (nc >= lm_rows * 2u) {
        n_s1 = nc / lm_rows;
        if (n_s1 > 30u) {
            n_s1 = 30u;
        }
        if (n_s1 >= 8u && nc >= lm_rows * 4u) {
            n_s2 = (n_s1 >= 24u && nc >= lm_rows * 6u) ? 6u : 4u;
        }
    }

    auto *st1_buf = (uint32_t *)(NC_DEC_SCRATCH_ADDR + 0x10000u); // 512 B Stage-1 output (read by Stage-2 peers)
    auto *st2_buf = (uint32_t *)(NC_DEC_SCRATCH_ADDR + 0x10200u); // 512 B Stage-2 output (read by Stage-3 peers)
    auto *st3_buf = (uint32_t *)(NC_DEC_SCRATCH_ADDR + 0x10400u); // 512 B Stage-3 NOC1 staging buffer
    auto *in_ring = (uint32_t *)(NC_DEC_SCRATCH_ADDR + 0x10800u); // 4 x 512 B = 2 KiB pipelined peer-L1 read ring

    // 1-cycle stack LDM ping-pong sorted 2-way merge + staggered NOC0 reads (zero L1 ping-pong, zero incast!).
    auto reduce_peers_ldm = [&](uint32_t *dst, uint32_t peer_base, uint32_t peer_l1_addr, uint32_t cnt,
                                uint32_t stagger) {
        uint32_t ldm_a[128];
        uint32_t ldm_b[128];
        uint32_t *cur = ldm_a;
        uint32_t *nxt = ldm_b;
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        uint32_t iss = 0u;
        uint32_t dn = 0u;
        uint32_t iss_off = (cnt > 1u) ? (stagger % cnt) : 0u;
        uint32_t tgt[4]{};
        uint8_t is_noc[4]{};
        while (dn < cnt) {
            while (iss < cnt && (iss - dn) < 4u) {
                const uint32_t r = peer_base + iss_off;
                if (++iss_off == cnt) {
                    iss_off = 0u;
                }
                const uint32_t sl = iss & 3u;
                if (r != rank) {
                    noc0_read_chunked(c.all_coords[r], peer_l1_addr, (uint32_t)(uintptr_t)(in_ring + sl * 128u), 512u,
                                      sl, vc, rd_t);
                    tgt[sl] = rd_t;
                    is_noc[sl] = 1u;
                } else {
                    is_noc[sl] = 0u;
                }
                ++iss;
            }
            const uint32_t ds = dn & 3u;
            const uint32_t *ib;
            if (is_noc[ds]) {
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - tgt[ds]) < 0 || !noc_id_idle(kNoc0, ds)) {
                }
                ib = in_ring + ds * 128u;
            } else {
                ib = (const uint32_t *)peer_l1_addr;
            }
            if (dn == 0u) {
                nc_math::top64_copy_128(cur, ib);
            } else if (nc_math::top64_merge_sorted_out(nxt, nxt + 64u, cur, cur + 64u, ib, ib + 64u)) {
                uint32_t *tmp = cur;
                cur = nxt;
                nxt = tmp;
            }
            ++dn;
        }
        nc_math::top64_copy_128(dst, cur);
    };

    const uint32_t total_s1jobs = lm_rows * n_s1;
    for (uint32_t job = rank; job < total_s1jobs; job += nc) {
        const uint32_t m = job / n_s1;
        const uint32_t g = job - m * n_s1;
        const uint32_t r0 = (g * nc) / n_s1;
        const uint32_t r1 = ((g + 1u) * nc) / n_s1;
        if (n_s1 == 1u) {
            const uint32_t dst_y = NC_DEC_Y_L1_ADDR + c.chip_rank * row_bytes + m * 512u;
            uint32_t *dst = (rank == 0u) ? (uint32_t *)dst_y : st1_buf;
            reduce_peers_ldm(dst, r0, NC_DEC_SCRATCH_ADDR + m * 512u, r1 - r0, m);
            FENCE();
            if (rank != 0u) {
                noc1_write_sync(c.lead_noc1_coord, dst_y, (uint32_t)(uintptr_t)st1_buf, 512u, vc);
            }
        } else {
            reduce_peers_ldm(st1_buf, r0, NC_DEC_SCRATCH_ADDR + m * 512u, r1 - r0, m);
            FENCE();
        }
    }
    sync_chip();
    const uint32_t t_t1 = wall_clock();
    nc_prof_add(rank, 23u, t_t1 - t_t0);

    if (n_s2 > 0u) {
        const uint32_t total_s2jobs = lm_rows * n_s2; // guaranteed <= nc!
        if (rank < total_s2jobs) {
            const uint32_t m = rank / n_s2;
            const uint32_t g2 = rank - m * n_s2;
            const uint32_t s0 = (g2 * n_s1) / n_s2;
            const uint32_t s1 = ((g2 + 1u) * n_s1) / n_s2;
            reduce_peers_ldm(st2_buf, m * n_s1 + s0, (uint32_t)(uintptr_t)st1_buf, s1 - s0, g2);
            FENCE();
        }
        sync_chip();
    }

    if (n_s1 > 1u) {
        const uint32_t fan_in = (n_s2 > 0u) ? n_s2 : n_s1;
        const uint32_t src_addr = (n_s2 > 0u) ? (uint32_t)(uintptr_t)st2_buf : (uint32_t)(uintptr_t)st1_buf;
        for (uint32_t m = rank; m < lm_rows; m += nc) {
            const uint32_t dst_y = NC_DEC_Y_L1_ADDR + c.chip_rank * row_bytes + m * 512u;
            uint32_t *dst = (rank == 0u) ? (uint32_t *)dst_y : st3_buf;
            reduce_peers_ldm(dst, m * fan_in, src_addr, fan_in, m);
            FENCE();
            if (rank != 0u) {
                noc1_write_sync(c.lead_noc1_coord, dst_y, (uint32_t)(uintptr_t)st3_buf, 512u, vc);
            }
        }
        if (lm_rows > 1u) {
            sync_chip();
        }
    }
    const uint32_t t_t2 = wall_clock();
    nc_prof_add(rank, 24u, t_t2 - t_t1);

    // Stage 4: ERISC AllGather + mcast_release (lm_rows > 1) + 8-core parallel LDM merge & DRAM ch0 write!
    // NO trailing sync_chip(): all callers (run_decode_step, run_mtp_step, run_lmh_only) return immediately to
    // brisc_main which executes sync_chip() before signaling host done!
    const uint32_t n_chips = (c.num_chips > 1u) ? c.num_chips : 1u;
    if (rank == 0u && n_chips > 1u) {
        erisc_all_gather_lead(NC_DEC_Y_L1_ADDR, row_bytes, row_bytes);
    }
    if (c.chip_rank != 0u) {
        // Host only reads top64_out_dram_addr from Chip 0; Chips 1..3 return immediately so poll_decode_done sees
        // them done before Chip 0 finishes its DRAM ch0 write!
        nc_prof_add(rank, 25u, wall_clock() - t_t2);
        return;
    }
    if (rank == 0u && lm_rows > 1u) {
        noc0_mcast_all(NC_DEC_Y_L1_ADDR, NC_DEC_Y_L1_ADDR, n_chips * row_bytes, false);
    }
    if (lm_rows > 1u) {
        mcast_release();
    }
    const uint32_t t_t3 = wall_clock();
    nc_prof_add(rank, 25u, t_t3 - t_t2);

    auto *out_head = (NcTop64Head *)(NC_DEC_SCRATCH_ADDR + 0x11000u);
    auto *out_tail = (NcTop64Tail *)(NC_DEC_SCRATCH_ADDR + 0x11040u);
    for (uint32_t m = rank; m < lm_rows; m += nc) {
        if (n_chips > 1u) {
            uint32_t ldm_a[128];
            uint32_t ldm_b[128];
            uint32_t *cur = ldm_a;
            uint32_t *nxt = ldm_b;
            nc_math::top64_copy_128(cur, (const uint32_t *)(NC_DEC_Y_L1_ADDR + m * 512u));
            for (uint32_t cr = 1u; cr < n_chips; ++cr) {
                const auto *ib = (const uint32_t *)(NC_DEC_Y_L1_ADDR + cr * row_bytes + m * 512u);
                if (nc_math::top64_merge_sorted_out(nxt, nxt + 64u, cur, cur + 64u, ib, ib + 64u)) {
                    uint32_t *tmp = cur;
                    cur = nxt;
                    nxt = tmp;
                }
            }
            nc_math::top64_sorted_to_split(cur, cur + 64u, out_head, out_tail);
        } else {
            const auto *s0 = (const uint32_t *)(NC_DEC_Y_L1_ADDR + m * 512u);
            nc_math::top64_sorted_to_split(s0, s0 + 64u, out_head, out_tail);
        }
        FENCE();
        const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 2u;
        noc1_write_async(c.dram_noc1[0], c.top64_out_dram_addr + NC_TOP64_BAND0_OFF + m * uint32_t(sizeof(NcTop64Head)),
                         (uint32_t)(uintptr_t)out_head, uint32_t(sizeof(NcTop64Head)), 0u, vc);
        noc1_write_async(c.dram_noc1[0], c.top64_out_dram_addr + NC_TOP64_BAND1_OFF + m * NC_TOP64_BAND1_STRIDE,
                         (uint32_t)(uintptr_t)out_tail, uint32_t(sizeof(NcTop64Tail)), 1u, vc);
        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t) < 0 || !noc_id_idle(kNoc1, 0u) || !noc_id_idle(kNoc1, 1u)) {
        }
    }
    nc_prof_add(rank, 26u, wall_clock() - t_t3);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_lm_head_common(const NcDecCmd &cmd, uint32_t h_dram_addr, uint32_t logits_dst_dram,
                                                 bool x_already_in_l1 = false) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t m_rows = cmd.m_rows;
    const bool select_rows = (cmd.lmh_flags & NC_LMH_FLAG_SELECT_ROWS) != 0u;
    const bool do_top64 = (cmd.lmh_flags & NC_LMH_FLAG_TOP64) != 0u;
    const bool skip_dram = do_top64 && ((cmd.lmh_flags & NC_LMH_FLAG_SKIP_DRAM_LOGITS) != 0u);
    const bool use_draft = ((cmd.lmh_flags & NC_LMH_FLAG_USE_DRAFT) != 0u) && (c.draft_lm_head_addr != 0u);
    const uint32_t lm_addr = use_draft ? c.draft_lm_head_addr : c.lm_head_addr;
    const uint32_t lm_wfmt = use_draft ? c.draft_wfmt_lmhead : c.wfmt_lmhead;

    uint32_t lm_rows = m_rows;
    if (select_rows) {
        lm_rows = (cmd.lmh_row_cnt > 0u && cmd.lmh_row_cnt <= m_rows) ? cmd.lmh_row_cnt : m_rows;
        if (!x_already_in_l1) {
            broadcast_x_selected_rows_to_all(h_dram_addr, lm_rows, cmd.lmh_row_idx, NC_DIM);
        }
    } else {
        const uint32_t lm_start = (cmd.lm_head_start < m_rows) ? cmd.lm_head_start : 0u;
        lm_rows = m_rows - lm_start;
        if (lm_start > 0u && !x_already_in_l1) {
            broadcast_x_to_all(h_dram_addr + lm_start * NC_DIM * 2u, true, lm_rows, NC_DIM);
        }
    }

    const uint32_t gmask_bits =
        (do_top64 && (cmd.lmh_flags & NC_LMH_FLAG_GRAMMAR_MASK) != 0u && c.grammar_mask_dram_addr != 0u)
            ? cmd.grammar_row_mask
            : 0u;
    if (gmask_bits != 0u) {
        if (c.core_rank == 0u) {
            for (uint32_t mr = 0u; mr < lm_rows && mr < 24u; ++mr) {
                if (((gmask_bits >> mr) & 1u) != 0u) {
                    const uint32_t dst_l1 = NC_DEC_Y_L1_ADDR + mr * 8192u;
                    noc0_read_sync(c.dram_noc0[0], c.grammar_mask_dram_addr + mr * 8192u, dst_l1, 8192u);
                    noc0_mcast_all(dst_l1, dst_l1, 8192u, false);
                }
            }
        }
        sync_chip();
    }

    const uint32_t t_lg = wall_clock();
    const OutSink sink = do_top64 ? (skip_dram ? OutSink::Top64OnlyF32 : OutSink::DramStripedF32Top64)
                                  : OutSink::DramStripedF32;
    run_mvmul_strips(lm_addr, c.lm_head_strips_chip, NC_DIM >> 4, lm_wfmt, lm_rows, 0u, sink, logits_dst_dram, 0u, 0u,
                     nullptr, 0u, 0xFFFFFFFFu, gmask_bits);
    sync_chip();
    nc_prof_add(c.core_rank, 17u, wall_clock() - t_lg);

    if (do_top64) {
        const uint32_t t_lt = wall_clock();
        reduce_top64_and_write(lm_rows);
        nc_prof_add(c.core_rank, 18u, wall_clock() - t_lt);
    }
}

} // namespace nc_dec
